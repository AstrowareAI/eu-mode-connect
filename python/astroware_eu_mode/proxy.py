"""EU Mode Local: a proxy the customer runs next to their agent. Point the agent's model address at it; it checks each step with EU Mode and calls the
customer's own model with the customer's own key. The model key never leaves the customer's side: it goes from the agent, through this proxy, to the
model provider only. EU Mode receives only the text it checks, with the EU Mode key.

    agent --> this proxy --(text to check)--> EU Mode API
                  |
                  +--(masked conversation, the agent's own key)--> the model provider

Checked: POST /v1/chat/completions (OpenAI shape, any OpenAI-compatible provider) and POST /v1/messages (Anthropic shape). Every other call goes
through unchanged. A streamed call is answered as a stream, but the model's answer is fetched whole first, so it can be checked before anyone sees it.
Standard library only. Nothing is written to disk; the log carries stages, decisions and check names, never text.
"""
from __future__ import annotations

import argparse
import http.client
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_FAILED = (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException)

from .client import EuMode
from .guard import Finished, Guard, MaskMemory, Prepared, Settings, Stop, _map_strings, _with_text, put_back, text_of

log = logging.getLogger("eu-mode-local")
HOP = {"host", "content-length", "connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade", "accept-encoding",
       "proxy-authorization", "proxy-authenticate"}
MAX_BODY = 64 * 1024 * 1024
UPSTREAM_TIMEOUT = 600


# ==================================================================== Anthropic Messages <-> the guard's OpenAI shape

def _tool_result_text(block: dict) -> str:
    c = block.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b["text"] for b in c if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
    return ""


def anthropic_to_openai(messages: list) -> tuple[list, list]:
    """The conversation in the guard's shape, and where each message came from: (anthropic index, kind, block index). A user message's tool results
    become `tool` messages; its own text comes first, so text added next to tool results is checked as the person's words."""
    out, refs = [], []
    for k, m in enumerate(messages if isinstance(messages, list) else []):
        if not isinstance(m, dict):
            continue
        role, content = m.get("role"), m.get("content")
        if role == "user":
            if isinstance(content, str):
                out.append({"role": "user", "content": content})
                refs.append((k, "text", None))
                continue
            blocks = content if isinstance(content, list) else []
            texts = [b.get("text") for b in blocks if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)]
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
                refs.append((k, "text", None))
            for bi, b in enumerate(blocks):
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    out.append({"role": "tool", "tool_call_id": str(b.get("tool_use_id") or ""), "content": _tool_result_text(b)})
                    refs.append((k, "tool_result", bi))
        elif role == "assistant":
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content if isinstance(content, list) else []
            text = "\n".join(b["text"] for b in blocks if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
            calls = [{"id": str(b.get("id") or ""), "type": "function", "function": {"name": b.get("name"), "arguments": json.dumps(b.get("input") or {})}}
                     for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
            msg = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            refs.append((k, "assistant", None))
    return out, refs


def _blocks_with_text(blocks: list, text: str) -> list:
    """Text blocks of a block list replaced by one text block holding `text`, where the first one was; other blocks stay. A prompt-cache mark on any
    text block is kept on the joined one."""
    cache = next((b["cache_control"] for b in reversed(blocks) if isinstance(b, dict) and b.get("type") == "text" and b.get("cache_control")), None)
    out = _with_text(blocks, text)
    if cache is not None:
        for b in out:
            if isinstance(b, dict) and b.get("type") == "text":
                b["cache_control"] = cache
                break
    return out


def apply_to_anthropic(messages: list, original: list, refs: list, masked: list) -> list:
    """Write the guard's masked messages back into the Anthropic conversation. Only text changes; blocks, ids, images and thinking stay as they are."""
    out = json.loads(json.dumps(messages))
    for (k, kind, bi), before, after in zip(refs, original, masked):
        if before == after:
            continue
        m = out[k]
        if kind == "text":
            t = text_of(after.get("content"))
            m["content"] = t if isinstance(m.get("content"), str) else _blocks_with_text(m["content"], t)
        elif kind == "tool_result":
            b = m["content"][bi]
            t = text_of(after.get("content"))
            b["content"] = t if not isinstance(b.get("content"), list) else _blocks_with_text(b["content"], t)
        elif kind == "assistant":
            t = text_of(after.get("content"))
            if isinstance(m.get("content"), str):
                m["content"] = t
                continue
            if t != text_of(before.get("content")):
                m["content"] = _blocks_with_text(m["content"], t)
            by_id = {tc.get("id"): tc for tc in after.get("tool_calls") or []}
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id") in by_id:
                    try:
                        b["input"] = json.loads(by_id[b["id"]]["function"]["arguments"])
                    except (KeyError, TypeError, ValueError):
                        pass
    return out


def anthropic_answer_as_openai(msg: dict) -> dict:
    blocks = msg.get("content") if isinstance(msg.get("content"), list) else []
    text = "\n".join(b["text"] for b in blocks if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
    calls = [{"id": str(b.get("id") or ""), "type": "function", "function": {"name": b.get("name"), "arguments": json.dumps(b.get("input") or {})}}
             for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
    out = {"role": "assistant", "content": text or None}
    if calls:
        out["tool_calls"] = calls
    return out


# ==================================================================== answers in each shape

def openai_stopped(body: dict, stop: Stop) -> dict:
    return {"id": f"chatcmpl-eumode-{uuid.uuid4().hex[:24]}", "object": "chat.completion", "created": int(time.time()), "model": body.get("model") or "",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": stop.text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


def anthropic_stopped(body: dict, stop: Stop) -> dict:
    return {"id": f"msg_eumode_{uuid.uuid4().hex[:24]}", "type": "message", "role": "assistant", "model": body.get("model") or "",
            "content": [{"type": "text", "text": stop.text}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0}}


def sse_openai(resp: dict, include_usage: bool) -> bytes:
    base = {"id": resp.get("id"), "object": "chat.completion.chunk", "created": resp.get("created") or int(time.time()), "model": resp.get("model")}
    if resp.get("system_fingerprint"):
        base["system_fingerprint"] = resp["system_fingerprint"]
    lines = []

    def emit(choices, **extra):
        lines.append("data: " + json.dumps({**base, "choices": choices, **extra}, ensure_ascii=False) + "\n\n")

    for ch in resp.get("choices") or []:
        i, msg = ch.get("index", 0), ch.get("message") or {}
        emit([{"index": i, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
        if msg.get("content"):
            emit([{"index": i, "delta": {"content": text_of(msg["content"])}, "finish_reason": None}])
        if msg.get("refusal"):
            emit([{"index": i, "delta": {"refusal": msg["refusal"]}, "finish_reason": None}])
        for n, tc in enumerate(msg.get("tool_calls") or []):
            emit([{"index": i, "delta": {"tool_calls": [{"index": n, "id": tc.get("id"), "type": "function", "function": tc.get("function")}]},
                   "finish_reason": None}])
        emit([{"index": i, "delta": {}, "finish_reason": ch.get("finish_reason") or "stop"}])
    if include_usage:
        emit([], usage=resp.get("usage"))
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def sse_anthropic(msg: dict) -> bytes:
    out = []

    def ev(name, data):
        out.append(f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n")

    usage = dict(msg.get("usage") or {})
    start = {k: v for k, v in msg.items() if k != "content"}
    start.update({"content": [], "stop_reason": None, "stop_sequence": None, "usage": {**usage, "output_tokens": 0}})
    ev("message_start", {"type": "message_start", "message": start})
    for i, b in enumerate(msg.get("content") or []):
        t = b.get("type") if isinstance(b, dict) else None
        if t == "text":
            ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": b.get("text", "")}})
        elif t == "tool_use":
            ev("content_block_start", {"type": "content_block_start", "index": i,
                                       "content_block": {"type": "tool_use", "id": b.get("id"), "name": b.get("name"), "input": {}}})
            ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                       "delta": {"type": "input_json_delta", "partial_json": json.dumps(b.get("input") or {}, ensure_ascii=False)}})
        elif t == "thinking":
            ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "thinking", "thinking": ""}})
            ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": b.get("thinking", "")}})
            if b.get("signature"):
                ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "signature_delta", "signature": b["signature"]}})
        else:
            ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": b})
        ev("content_block_stop", {"type": "content_block_stop", "index": i})
    ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": msg.get("stop_reason"), "stop_sequence": msg.get("stop_sequence")},
                         "usage": {"output_tokens": usage.get("output_tokens", 0)}})
    ev("message_stop", {"type": "message_stop"})
    return "".join(out).encode()


# ==================================================================== the server

class Proxy:
    def __init__(self, guard: Guard, openai_upstream: str, anthropic_upstream: str):
        self.guard = guard
        self.openai = openai_upstream.rstrip("/")
        self.anthropic = anthropic_upstream.rstrip("/")

    def upstream_for(self, path: str, headers) -> str:
        p = path.split("?", 1)[0]
        if p.startswith("/v1/messages") or p.startswith("/v1/complete") or headers.get("anthropic-version"):
            return self.anthropic
        return self.openai


def _summary(answers: list) -> str:
    return "; ".join(f"{stage}={a.decision if a is not None else 'no-answer'}" for stage, a in answers) or "none"


class Handler(BaseHTTPRequestHandler):
    proxy: Proxy = None          # set by serve()
    protocol_version = "HTTP/1.1"
    server_version = "eu-mode-local/0.1"

    def log_message(self, fmt, *args):      # the default log prints request lines with query strings; ours prints decisions only
        pass

    # ------------------------------------------------------------ plumbing
    def _read_body(self) -> bytes:
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            out = bytearray()
            while True:
                line = self.rfile.readline(1024)
                size = int(line.split(b";", 1)[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline(1024) not in (b"\r\n", b"\n", b""):     # trailers
                        pass
                    return bytes(out)
                if len(out) + size > MAX_BODY:
                    raise ValueError("request body too large")
                out += self.rfile.read(size)
                self.rfile.readline(1024)                                        # the line break after each chunk
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("request body too large")
        return self.rfile.read(n) if n else b""

    def _json_body(self) -> tuple[bytes, dict]:
        raw = self._read_body()
        body = json.loads(raw or b"{}")
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        return raw, body

    def _send(self, status: int, body: bytes, ctype: str = "application/json", extra: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if ctype.startswith("text/event-stream"):
            self.send_header("Cache-Control", "no-cache")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj: dict, extra: dict | None = None):
        self._send(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json", extra)

    def _upstream(self, method: str, url: str, body: bytes | None) -> tuple[int, dict, bytes]:
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        req = urllib.request.Request(url, data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT) as r:
                return r.status, dict(r.headers.items()), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers.items()), e.read()

    def _passthrough(self, method: str):
        body = self._read_body() if method in ("POST", "PUT", "PATCH", "DELETE") else None
        base = self.proxy.upstream_for(self.path, self.headers)
        try:
            status, hdrs, data = self._upstream(method, base + _strip_v1(self.path), body)
        except UPSTREAM_FAILED as e:
            return self._json(502, {"error": {"message": f"model provider did not answer ({type(e).__name__})", "type": "eu_mode_local"}})
        keep = {k: v for k, v in hdrs.items() if k.lower() not in HOP | {"content-type", "content-encoding", "date", "server"}}
        self._send(status, data, _ctype(hdrs), keep)

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/eu-mode/health":
            return self._json(200, {"ok": True})
        self._passthrough("GET")

    def do_DELETE(self):
        self._passthrough("DELETE")

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            if path.endswith("/chat/completions"):
                return self._chat()
            if path.rstrip("/") == "/v1/messages":
                return self._messages()
            return self._passthrough("POST")
        except ValueError as e:
            return self._json(400, {"error": {"message": str(e), "type": "eu_mode_local"}})

    # ------------------------------------------------------------ OpenAI chat completions
    def _chat(self):
        raw, body = self._json_body()
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("`messages` must be a non-empty list; nothing was sent to the model")
        streamed = bool(body.get("stream"))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        g = self.proxy.guard
        prep = g.prepare(messages)
        if prep.stop:
            log.info("chat %s | stopped at %s (%s %s)", _summary(prep.answers), prep.stop.stage, prep.stop.decision, ",".join(prep.stop.checks))
            return self._reply_openai(openai_stopped(body, prep.stop), streamed, include_usage, prep, None)
        out = {**body, "messages": prep.messages, "stream": False}
        out.pop("stream_options", None)
        try:
            status, hdrs, data = self._upstream("POST", self.proxy.openai + _strip_v1(self.path), json.dumps(out).encode())
        except UPSTREAM_FAILED as e:
            return self._json(502, {"error": {"message": f"model provider did not answer ({type(e).__name__})", "type": "eu_mode_local"}})
        if status != 200:
            return self._send(status, data, _ctype(hdrs))
        try:
            resp = json.loads(data)
        except ValueError:
            return self._json(502, {"error": {"message": "the model provider's answer was not JSON; nothing was passed on", "type": "eu_mode_local"}})
        answers = list(prep.answers)
        stops = []
        for ch in resp.get("choices") or []:
            fin = g.finish(prep, ch.get("message") or {})
            answers += fin.answers
            ch["message"] = fin.message
            if fin.stop:
                stops.append(fin.stop)
                ch["finish_reason"] = "stop"
        log.info("chat %s%s", _summary(answers), "".join(f" | stopped at {s.stage} ({s.decision} {','.join(s.checks)})" for s in stops))
        self._reply_openai(resp, streamed, include_usage, prep, stops[0] if stops else None, answers)

    def _reply_openai(self, resp: dict, streamed: bool, include_usage: bool, prep: Prepared, stop: Stop | None, answers: list | None = None):
        extra = _headers(answers if answers is not None else prep.answers, stop or prep.stop)
        if streamed:
            return self._send(200, sse_openai(resp, include_usage), "text/event-stream; charset=utf-8", extra)
        self._json(200, resp, extra)

    # ------------------------------------------------------------ Anthropic messages
    def _messages(self):
        raw, body = self._json_body()
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("`messages` must be a non-empty list; nothing was sent to the model")
        streamed = bool(body.get("stream"))
        g = self.proxy.guard
        oa, refs = anthropic_to_openai(messages)
        prep = g.prepare(oa)
        if prep.stop:
            log.info("messages %s | stopped at %s (%s %s)", _summary(prep.answers), prep.stop.stage, prep.stop.decision, ",".join(prep.stop.checks))
            return self._reply_anthropic(anthropic_stopped(body, prep.stop), streamed, prep.answers, prep.stop)
        out = {**body, "messages": apply_to_anthropic(messages, oa, refs, prep.messages), "stream": False}
        try:
            status, hdrs, data = self._upstream("POST", self.proxy.anthropic + _strip_v1(self.path), json.dumps(out).encode())
        except UPSTREAM_FAILED as e:
            return self._json(502, {"type": "error", "error": {"type": "api_error", "message": f"model provider did not answer ({type(e).__name__})"}})
        if status != 200:
            return self._send(status, data, _ctype(hdrs))
        try:
            resp = json.loads(data)
        except ValueError:
            return self._json(502, {"type": "error", "error": {"type": "api_error", "message": "the model provider's answer was not JSON; nothing was passed on"}})
        fin: Finished = g.finish(prep, anthropic_answer_as_openai(resp))
        answers = list(prep.answers) + fin.answers
        if fin.stop:
            resp["content"] = [{"type": "text", "text": fin.stop.text}]
            resp["stop_reason"] = "end_turn"
            resp["stop_sequence"] = None
        else:
            for b in resp.get("content") or []:
                if isinstance(b, dict) and b.get("type") == "text":
                    b["text"] = put_back(b.get("text", ""), prep.mapping)
                elif isinstance(b, dict) and b.get("type") == "tool_use":
                    b["input"] = _map_strings(b.get("input") or {}, lambda s: put_back(s, prep.mapping))
        log.info("messages %s%s", _summary(answers), f" | stopped at {fin.stop.stage} ({fin.stop.decision} {','.join(fin.stop.checks)})" if fin.stop else "")
        self._reply_anthropic(resp, streamed, answers, fin.stop)

    def _reply_anthropic(self, msg: dict, streamed: bool, answers: list, stop: Stop | None):
        extra = _headers(answers, stop)
        if streamed:
            return self._send(200, sse_anthropic(msg), "text/event-stream; charset=utf-8", extra)
        self._json(200, msg, extra)


def _ctype(hdrs: dict) -> str:
    return next((v for k, v in hdrs.items() if k.lower() == "content-type"), "application/json")


def _strip_v1(path: str) -> str:
    return path[3:] if path.startswith("/v1/") else path


def _headers(answers: list, stop: Stop | None) -> dict:
    h = {"X-EU-Mode": _summary(answers)}
    if stop:
        h["X-EU-Mode-Stop"] = f"{stop.stage} {stop.decision} {','.join(stop.checks) or '-'}"
    return h


def serve(host: str, port: int, proxy: Proxy) -> ThreadingHTTPServer:
    Handler.proxy = proxy
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="eu-mode-local", description="EU Mode Local: check every agent step with EU Mode; your model key stays with you.")
    ap.add_argument("--host", default=os.environ.get("EU_MODE_LOCAL_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("EU_MODE_LOCAL_PORT", "8787")))
    ap.add_argument("--openai-upstream", default=os.environ.get("EU_MODE_OPENAI_UPSTREAM", "https://api.openai.com/v1"),
                    help="where OpenAI-shaped calls go (any OpenAI-compatible provider)")
    ap.add_argument("--anthropic-upstream", default=os.environ.get("EU_MODE_ANTHROPIC_UPSTREAM", "https://api.anthropic.com/v1"))
    ap.add_argument("--on-escalate", choices=("block", "allow"), default=os.environ.get("EU_MODE_ON_ESCALATE", "block"),
                    help="what to do when EU Mode holds a step for a person (default: block)")
    ap.add_argument("--on-error", choices=("block", "allow"), default=os.environ.get("EU_MODE_ON_ERROR", "block"),
                    help="what to do when EU Mode does not answer (default: block)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", stream=sys.stderr)
    try:
        client = EuMode()
    except ValueError as e:
        print(f"eu-mode-local: {e}", file=sys.stderr)
        return 2
    guard = Guard(client, Settings(on_escalate=a.on_escalate, on_error=a.on_error), MaskMemory())
    srv = serve(a.host, a.port, Proxy(guard, a.openai_upstream, a.anthropic_upstream))
    log.info("listening on http://%s:%d (OpenAI calls to %s, Anthropic calls to %s; held steps %s)", a.host, a.port, a.openai_upstream,
             a.anthropic_upstream, "stop" if a.on_escalate == "block" else "go on")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
