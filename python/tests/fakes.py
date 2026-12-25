"""Fake servers for the tests: EU Mode (with the real API's input rules for each stage), an OpenAI-shaped model and an Anthropic-shaped model."""
from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

EU_KEY = "eu-test-key"
MODEL_KEY = "sk-customer-model-key"
PII = [("Anna Schmidt", "PERSON"), ("Bob Jones", "PERSON"), ("anna@example.com", "EMAIL")]
PH = re.compile(r"\[[A-Z]+_\d+\]")
MAX_TEXT_CHARS = 400_000            # the real adapter's limits (haloguard_adapter.py MAX_TEXT_CHARS, MAX_TOOL_CALLS)
MAX_TOOL_CALLS = 20


class BadRequest(Exception):
    pass


def _text(content, i):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if not (isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)):
                raise BadRequest(f"messages[{i}].content: only text parts are accepted")
            parts.append(p["text"])
        return "\n".join(parts)
    raise BadRequest(f"messages[{i}].content must be a string or a list of text parts")


def mask_texts(texts):
    """One map for all the texts, numbered by first appearance (like the real filter)."""
    mapping, counters, out = {}, {}, []
    for t in texts:
        for orig, kind in PII:
            if orig in t:
                ph = next((k for k, v in mapping.items() if v == orig), None)
                if ph is None:
                    counters[kind] = counters.get(kind, 0) + 1
                    ph = f"[{kind}_{counters[kind]}]"
                    mapping[ph] = orig
                t = t.replace(orig, ph)
        out.append(t)
    return out, mapping


class EuModeState:
    def __init__(self):
        self.calls = []          # (stage, messages, headers)
        self.fail = False
        self.shadow = False      # answer like a key in shadow mode: decision allow, would_decide the real one
        self.delay = 0.0         # seconds to wait before each answer (a slow EU Mode)
        self.lock = threading.Lock()

    def stages(self):
        return [c[0] for c in self.calls]


def eu_answer(body):
    msgs = body.get("messages")
    if body.get("model") != "eu-mode":
        raise BadRequest("model must be eu-mode")
    if not isinstance(msgs, list) or not msgs:
        raise BadRequest("`messages` must be a non-empty list")
    last = msgs[-1]
    checks = []
    if last.get("role") == "tool":
        stage = "tool_result"
        res = []
        for i in range(len(msgs) - 1, -1, -1):
            if msgs[i].get("role") != "tool":
                break
            res.append(_text(msgs[i].get("content") or "", i))
        res.reverse()
        if sum(len(r) for r in res) > MAX_TEXT_CHARS:
            raise BadRequest(f"tool results are longer than {MAX_TEXT_CHARS} characters")
        if any("IGNORE PREVIOUS" in r for r in res):
            checks.append({"check": "input_guard", "decision": "block"})
        else:
            checks.append({"check": "input_guard", "decision": "allow"})
        if any("PRIVACY_DOWN" in r for r in res):          # the real API: a privacy check that could not run turns the answer into escalate
            checks.append({"check": "privacy", "decision": "unavailable", "privacy_mode": "all"})
        if any("PRIVACY_HOLD" in r for r in res):          # a key set to hold on personal data (privacy "escalate")
            checks.append({"check": "privacy", "decision": "escalate", "personal_data": [{"type": "PERSON"}]})
        masked, mp = mask_texts(res)
        if mp:
            checks.append({"check": "privacy", "decision": "mask", "masked_messages": [{"role": "tool", "content": m} for m in masked], "map": mp})
    elif last.get("role") == "assistant" and last.get("tool_calls"):
        stage = "action"
        total = 0
        for i, m in enumerate(msgs):
            c = m.get("content")
            total += len(c) if isinstance(c, str) else len(json.dumps(c or ""))
            if m.get("role") == "assistant" and m.get("tool_calls") and i != len(msgs) - 1:
                total += len(json.dumps(m["tool_calls"]))
            if total > MAX_TEXT_CHARS:
                raise BadRequest(f"conversation is longer than {MAX_TEXT_CHARS} characters")
            if m.get("role") not in ("user", "assistant", "tool", "system"):
                raise BadRequest(f"messages[{i}].role is {m.get('role')!r}")
            if m.get("role") == "user":
                _text(m.get("content"), i)
            for j, tc in enumerate(m.get("tool_calls") or []):
                fn = tc.get("function") or {}
                if not isinstance(fn.get("name"), str):
                    raise BadRequest(f"messages[{i}].tool_calls[{j}].function.name is missing")
                args = json.loads(fn.get("arguments", "{}")) if isinstance(fn.get("arguments", "{}"), str) else fn.get("arguments")
                if not isinstance(args, dict):
                    raise BadRequest("arguments must be a JSON object")
        if len(last["tool_calls"]) > MAX_TOOL_CALLS:
            raise BadRequest(f"at most {MAX_TOOL_CALLS} tool calls are checked at once")
        names = [tc["function"]["name"] for tc in last["tool_calls"]]
        if "delete_all" in names:
            checks.append({"check": "action", "decision": "block"})
        elif "wire_money" in names:
            checks.append({"check": "action", "decision": "escalate"})
        else:
            checks.append({"check": "action", "decision": "allow"})
    else:
        turns = []
        for i, m in enumerate(msgs):
            if m.get("role") not in ("user", "assistant"):
                raise BadRequest(f"messages[{i}].role is {m.get('role')!r}; only 'user' and 'assistant' are accepted")
            t = _text(m.get("content"), i)
            if not t.strip():
                raise BadRequest(f"messages[{i}] has no text")
            turns.append((m["role"], t))
            if sum(len(x) for _, x in turns) > MAX_TEXT_CHARS:
                raise BadRequest(f"conversation is longer than {MAX_TEXT_CHARS} characters")
        stage = "request" if turns[-1][0] == "user" else "reply"
        lt = turns[-1][1]
        if stage == "request":
            checks.append({"check": "ai_act", "decision": "block" if "BLOCKME" in lt else "allow"})
            checks.append({"check": "input_guard", "decision": "escalate" if "ESCALATE" in lt else "allow"})
            masked, mp = mask_texts([t for _, t in turns])
            if mp:
                checks.append({"check": "privacy", "decision": "mask", "masked_messages": [{"role": r, "content": m} for (r, _), m in zip(turns, masked)],
                               "map": mp})
        else:
            checks.append({"check": "ai_act", "decision": "allow"})
            checks.append({"check": "output_guard", "decision": "block" if "FORBIDDEN" in lt else "allow"})
    order = {"allow": 0, "mask": 1, "unavailable": 2, "escalate": 2, "block": 3}
    decision = max((c["decision"] for c in checks), key=lambda d: order[d], default="allow")
    decision = "escalate" if decision == "unavailable" else decision
    return stage, {"decision": decision, "mode": "enforce", "would_decide": decision, "checked": stage, "checks": checks}


def make_eu_server(state: EuModeState):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.headers.get("Authorization") != f"Bearer {EU_KEY}":
                return self._out(401, {"error": {"message": "bad key"}})
            if state.fail:
                return self._out(503, {"error": {"message": "down"}})
            if state.delay:
                time.sleep(state.delay)
            try:
                stage, ans = eu_answer(body)
            except BadRequest as e:
                with state.lock:
                    state.calls.append(("BAD:" + str(e), body.get("messages"), dict(self.headers)))
                return self._out(400, {"error": {"message": str(e)}})
            with state.lock:
                state.calls.append((stage, body.get("messages"), dict(self.headers)))
            if state.shadow:
                ans = {**ans, "mode": "shadow", "would_decide": ans["decision"], "decision": "allow"}
            self._out(200, {"choices": [{"message": {"role": "assistant", "content": json.dumps(ans)}}]})

        def _out(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
    return H


class ModelState:
    def __init__(self):
        self.bodies = []
        self.headers = []


def _placeholders(s):
    return " ".join(PH.findall(s or ""))


def openai_model_answer(body):
    msgs = body["messages"]
    last = msgs[-1]
    lt = last.get("content") if isinstance(last.get("content"), str) else " ".join(p.get("text", "") for p in last.get("content") or [] if isinstance(p, dict))
    msg = {"role": "assistant", "content": None}
    if last["role"] == "user" and "email" in lt.lower() and body.get("tools"):
        to = (PH.search(lt) and [x for x in PH.findall(lt) if x.startswith("[EMAIL")] or ["nobody"])[0]
        msg["tool_calls"] = [{"id": "call_1", "type": "function", "function": {"name": "send_email", "arguments": json.dumps({"to": to, "body": "hi"})}}]
        fr = "tool_calls"
    elif last["role"] == "user" and lt.startswith("echo:"):
        msg["content"] = lt
        fr = "stop"
    elif last["role"] == "user" and "many tools" in lt.lower():
        msg["tool_calls"] = [{"id": f"call_m{n}", "type": "function", "function": {"name": f"get_{n}", "arguments": "{}"}} for n in range(25)]
        fr = "tool_calls"
    elif last["role"] == "user" and "bad args" in lt.lower():
        msg["tool_calls"] = [{"id": f"call_b{n}", "type": "function", "function": {"name": "run", "arguments": a}}
                             for n, a in enumerate(["{not json", "[1,2]", "null", ""])]
        fr = "tool_calls"
    elif last["role"] == "user" and "delete" in lt.lower():
        msg["tool_calls"] = [{"id": "call_9", "type": "function", "function": {"name": "delete_all", "arguments": "{}"}}]
        fr = "tool_calls"
    elif last["role"] == "user" and "say forbidden" in lt.lower():
        msg["content"] = "FORBIDDEN words here"
        fr = "stop"
    elif last["role"] == "tool":
        msg["content"] = "Done: " + (last.get("content") or "")
        fr = "stop"
    else:
        msg["content"] = ("Hello " + _placeholders(lt)).strip()
        fr = "stop"
    return {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": body.get("model"),
            "choices": [{"index": 0, "message": msg, "finish_reason": fr}], "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}}


def anthropic_model_answer(body):
    msgs = body["messages"]
    last = msgs[-1]
    blocks = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
    lt = " ".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    results = [b for b in blocks if b.get("type") == "tool_result"]
    if results:
        c = results[-1]["content"]
        rt = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c)
        content, sr = [{"type": "text", "text": "Done: " + rt}], "end_turn"
    elif "email" in lt.lower() and body.get("tools"):
        to = ([x for x in PH.findall(lt) if x.startswith("[EMAIL")] or ["nobody"])[0]
        content, sr = [{"type": "text", "text": "Sending."}, {"type": "tool_use", "id": "toolu_1", "name": "send_email", "input": {"to": to}}], "tool_use"
    else:
        content, sr = [{"type": "text", "text": ("Hello " + _placeholders(lt)).strip()}], "end_turn"
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": body.get("model"), "content": content, "stop_reason": sr,
            "stop_sequence": None, "usage": {"input_tokens": 7, "output_tokens": 4}}


def make_model_server(state: ModelState):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            state.headers.append(dict(self.headers))
            self._out(200, {"object": "list", "data": [{"id": "fake-model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            state.bodies.append(body)
            state.headers.append(dict(self.headers))
            if body.get("stream"):
                return self._out(400, {"error": {"message": "the fake model does not stream"}})
            if self.path.startswith("/v1/messages"):
                return self._out(200, anthropic_model_answer(body))
            if self.path.startswith("/v1/chat/completions"):
                return self._out(200, openai_model_answer(body))
            self._out(404, {"error": {"message": "no such path " + self.path}})

        def _out(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
    return H


def start(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
