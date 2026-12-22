"""The four checks of an agent step, on a conversation in OpenAI chat shape. Shared by the proxy and the framework adapters.

    person --request--> [1] --> model --tool call--> [2] --> tool --result--> [3] --> model --reply--> [4] --> person

prepare() runs before the model is called: [1] the request (when the last message is the person's) and [3] tool results (the new ones, plus any
older one this process has not seen). It also masks personal data in everything the model will read, with one map back. finish() runs on the
model's answer: [2] its tool calls and [4] its text, then puts the originals back.
Nothing here writes text to disk: how each message was masked is kept in this process's memory only, so later steps of the same agent loop send
the same placeholders without paying for a new check.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field

from .client import Answer, CheckError, EuMode

PLACEHOLDER = re.compile(r"\[([A-Z][A-Z0-9_]*)_(\d+)\]")
TOOL_RESULT_CHARS = 20_000          # each earlier tool result sent with an action check is cut to this (the leak check reads it; long pages add nothing)
TOOL_RESULTS_KEPT = 20              # and only the latest ones are sent
STAGE_WORDS = {"request": "request", "tool_result": "tool result", "action": "action", "reply": "reply"}


def text_of(content) -> str:
    """The text of an OpenAI message content: a string, or the text parts of a list. Images and other parts are not checked."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p["text"] for p in content if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str))
    return ""


def restore(text: str, mapping: dict) -> str:
    """Put the originals back: one pass, so an original that looks like a placeholder is never swapped again (the API's rule)."""
    if not mapping or not isinstance(text, str):
        return text
    return PLACEHOLDER.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def unrestore(text: str, mapping: dict) -> str:
    """The other way, for text the model wrote that we restored earlier: originals back to placeholders, longest original first."""
    if not mapping or not isinstance(text, str):
        return text
    for ph, orig in sorted(mapping.items(), key=lambda kv: -len(kv[1] or "")):
        if orig:
            text = text.replace(orig, ph)
    return text


def _map_strings(value, fn):
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [_map_strings(v, fn) for v in value]
    if isinstance(value, dict):
        return {k: _map_strings(v, fn) for k, v in value.items()}
    return value


def map_arguments(arguments, fn) -> str:
    """Apply fn to every string inside a tool call's JSON arguments; arguments that are not JSON are treated as one string."""
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments if arguments is not None else {})
    try:
        return json.dumps(_map_strings(json.loads(arguments), fn), ensure_ascii=False)
    except ValueError:
        return fn(arguments)


class MapBuilder:
    """Joins the maps of several checks into one. Each check numbers its placeholders from 1, so two checks can both say [PERSON_1] for different
    people: a later one is renumbered ([PERSON_2]) and its text rewritten, and the same original always gets the same placeholder."""

    def __init__(self):
        self.map: dict[str, str] = {}
        self._by_orig: dict[str, str] = {}

    def add(self, text: str, mapping: dict) -> str:
        if not mapping:
            return text
        rename = {}
        for ph, orig in mapping.items():
            m = PLACEHOLDER.fullmatch(ph) if isinstance(ph, str) else None
            if not isinstance(orig, str) or m is None:
                continue
            if orig in self._by_orig:
                rename[ph] = self._by_orig[orig]
                continue
            new, n = ph, 1
            while new in self.map:
                new = f"[{m.group(1)}_{n}]"
                n += 1
            self.map[new] = orig
            self._by_orig[orig] = new
            rename[ph] = new
        return PLACEHOLDER.sub(lambda x: rename.get(x.group(0), x.group(0)), text)


class MaskMemory:
    """How each message was masked (its masked text and the placeholders it uses), keyed by a hash of the original. In this process's memory only,
    never on disk; bounded, and entries expire."""

    def __init__(self, max_entries: int = 10_000, ttl_s: float = 6 * 3600):
        self.max, self.ttl, self._d, self._lock = max_entries, ttl_s, {}, threading.Lock()

    @staticmethod
    def _key(kind: str, text: str) -> str:
        return hashlib.sha256(f"{kind}\0{text}".encode()).hexdigest()

    def put(self, kind: str, original: str, masked: str, mapping: dict) -> None:
        used = {ph: mapping[ph] for ph in {m.group(0) for m in PLACEHOLDER.finditer(masked)} if ph in mapping}
        with self._lock:
            if len(self._d) >= self.max:
                for k in sorted(self._d, key=lambda k: self._d[k][0])[: max(self.max // 10, 1)]:
                    del self._d[k]
            self._d[self._key(kind, original)] = (time.monotonic(), masked, used)

    def get(self, kind: str, original: str) -> tuple[str, dict] | None:
        with self._lock:
            e = self._d.get(self._key(kind, original))
            if e is None or time.monotonic() - e[0] > self.ttl:
                return None
            return e[1], e[2]


@dataclass
class Settings:
    on_escalate: str = "block"      # block | allow. No framework has "hold for a person", so a held step stops (Nav, 23 Dec 2026: block by default)
    on_error: str = "block"         # block | allow, when EU Mode gives no answer (the API's own rule: no answer never reads as a clean allow)
    block_text: str = "EU Mode stopped this {stage} ({checks})."
    hold_text: str = "EU Mode held this {stage} for a person to review ({checks})."
    error_text: str = "EU Mode could not check this {stage}, so it was held."


@dataclass
class Stop:
    """The step does not go on: what to show instead, and why (check names only, never text)."""
    stage: str
    decision: str                   # block | escalate | error
    checks: list
    text: str


@dataclass
class Prepared:
    messages: list                  # the conversation to send to the model: masked, same shape as given
    mapping: dict = field(default_factory=dict)
    stop: Stop | None = None
    answers: list = field(default_factory=list)     # (stage, Answer or None) per check run


@dataclass
class Finished:
    message: dict                   # the model's message to hand back: originals put back, or the stop text
    stop: Stop | None = None
    answers: list = field(default_factory=list)


class Guard:
    def __init__(self, client: EuMode, settings: Settings | None = None, memory: MaskMemory | None = None):
        self.client, self.settings, self.memory = client, settings or Settings(), memory or MaskMemory()

    # ---------------------------------------------------------------- decisions
    def _stop_for(self, stage: str, answer: Answer | None) -> Stop | None:
        s = self.settings
        if answer is None:
            return None if s.on_error == "allow" else Stop(stage, "error", [], s.error_text.format(stage=STAGE_WORDS[stage]))
        if answer.decision == "block":
            checks = answer.decided_by
            return Stop(stage, "block", checks, s.block_text.format(stage=STAGE_WORDS[stage], checks=", ".join(checks) or "eu-mode"))
        if answer.decision == "escalate" and s.on_escalate != "allow":
            checks = answer.decided_by
            return Stop(stage, "escalate", checks, s.hold_text.format(stage=STAGE_WORDS[stage], checks=", ".join(checks) or "eu-mode"))
        return None

    def _check(self, stage: str, messages: list, answers: list) -> tuple[Answer | None, Stop | None]:
        try:
            a = self.client.check(messages)
        except CheckError:
            answers.append((stage, None))
            return None, self._stop_for(stage, None)
        answers.append((stage, a))
        return a, self._stop_for(stage, a)

    @staticmethod
    def _masked_list(a: Answer | None, n: int) -> list[str] | None:
        """The masked texts of a check that masked, one per message sent; None when nothing was masked. A mask that does not line up is an error."""
        mm = a.masked_messages if a is not None else None
        if not mm:
            return None
        if len(mm) != n:
            raise CheckError("EU Mode's masked messages do not line up with what was sent")
        return [text_of(m.get("content")) if isinstance(m, dict) else "" for m in mm]

    # ---------------------------------------------------------------- before the model
    def prepare(self, messages: list) -> Prepared:
        try:
            return self._prepare(messages)
        except CheckError:
            stop = self._stop_for("request", None)
            return Prepared(messages, {}, stop, []) if stop else Prepared(copy.deepcopy(messages))

    def _prepare(self, messages: list) -> Prepared:
        msgs = copy.deepcopy(messages)
        answers: list = []
        ok = [isinstance(m, dict) for m in msgs]
        turns = [i for i, m in enumerate(msgs) if ok[i] and m.get("role") in ("user", "assistant") and text_of(m.get("content")).strip()]
        users = [i for i in turns if msgs[i]["role"] == "user"]
        tools = [i for i, m in enumerate(msgs) if ok[i] and m.get("role") == "tool"]
        last_asst = max((i for i, m in enumerate(msgs) if ok[i] and m.get("role") == "assistant"), default=-1)
        new_request = bool(users) and users[-1] == len(msgs) - 1
        request_pieces: list[tuple[int, str, dict]] = []    # (message index, masked text, its map)
        tool_pieces: list[tuple[int, str, dict]] = []

        # [1] The person's messages. A new request is checked, and masks the whole conversation in one pass. On later steps of the same loop the
        # memory gives each message's masking back; if it does not know one (a restart mid-loop), the conversation up to then is checked again.
        hit = None if new_request or not users else self._from_memory("user", users, msgs)
        if users and hit is None:
            upto = [i for i in turns if i <= users[-1]]
            sent = [{"role": msgs[i]["role"], "content": text_of(msgs[i]["content"])} for i in upto]
            a, stop = self._check("request", sent, answers)
            if stop:
                return Prepared(messages, {}, stop, answers)
            ml = self._masked_list(a, len(upto))
            mp = a.map if (a is not None and ml) else {}
            for i, t in zip(upto, ml or [s["content"] for s in sent]):
                if msgs[i]["role"] == "user":
                    self.memory.put("user", text_of(msgs[i]["content"]), t, mp)
                request_pieces.append((i, t, mp))
        elif hit:
            request_pieces = hit

        # [3] Tool results: every one after the model's last message is checked (the input guard reads them for hidden instructions). An older
        # one the memory knows keeps its masking; an older one it does not know is checked with them.
        known = {}
        for i in tools:
            if i < last_asst:
                e = self.memory.get("tool", text_of(msgs[i].get("content")))
                if e is not None:
                    known[i] = e
        to_check = [i for i in tools if i not in known]
        if to_check:
            sent = [{"role": "tool", "tool_call_id": str(msgs[i].get("tool_call_id") or ""), "content": text_of(msgs[i].get("content"))} for i in to_check]
            a, stop = self._check("tool_result", sent, answers)
            if stop:
                return Prepared(messages, {}, stop, answers)
            ml = self._masked_list(a, len(to_check))
            mp = a.map if (a is not None and ml) else {}
            for i, t in zip(to_check, ml or [s["content"] for s in sent]):
                self.memory.put("tool", text_of(msgs[i].get("content")), t, mp)
                tool_pieces.append((i, t, mp))
        tool_pieces += [(i, t, used) for i, (t, used) in known.items()]

        # One map for the whole call. The person's placeholders keep their numbers; tool results are renumbered around them.
        mb = MapBuilder()
        masked = {i: mb.add(t, mp) for i, t, mp in sorted(request_pieces) + sorted(tool_pieces)}
        mapping = mb.map

        # Apply: masked text where a check masked; everything the model wrote earlier (which we restored on the way out) back to placeholders.
        for i, m in enumerate(msgs):
            if not ok[i]:
                continue
            if i in masked and masked[i] != text_of(m.get("content")):
                m["content"] = _with_text(m.get("content"), masked[i])
            if m.get("role") == "assistant" and mapping:
                if i not in masked and text_of(m.get("content")).strip():
                    m["content"] = _with_text(m.get("content"), unrestore(text_of(m.get("content")), mapping))
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict):
                        fn["arguments"] = map_arguments(fn.get("arguments"), lambda s: unrestore(s, mapping))
        return Prepared(msgs, mapping, None, answers)

    def _from_memory(self, kind: str, idx: list, msgs: list) -> list | None:
        out = []
        for i in idx:
            e = self.memory.get(kind, text_of(msgs[i]["content"]))
            if e is None:
                return None
            out.append((i, e[0], e[1]))
        return out

    # ---------------------------------------------------------------- after the model
    def finish(self, prepared: Prepared, message: dict) -> Finished:
        """The model's message (OpenAI shape), as written from the masked conversation in `prepared`."""
        answers: list = []
        msg = copy.deepcopy(message)
        mapping = prepared.mapping
        context = [m for m in prepared.messages if isinstance(m, dict) and m.get("role") != "system"]
        text = text_of(msg.get("content"))
        calls = [tc for tc in (msg.get("tool_calls") or []) if isinstance(tc, dict)]

        if calls:   # [2] the action check: the person's words, earlier calls and their results, then the calls to judge
            sent = _action_context(context) + [{"role": "assistant", "content": text or None, "tool_calls": [_plain_call(tc) for tc in calls]}]
            _, stop = self._check("action", sent, answers)
            if stop:
                return Finished(_stopped(msg, stop.text), stop, answers)
        if text.strip():   # [4] the reply, with the person's latest message (and what came after it) for context
            last_user = max((i for i, m in enumerate(context) if m.get("role") == "user" and text_of(m.get("content")).strip()), default=None)
            ctx = [] if last_user is None else [{"role": m["role"], "content": text_of(m.get("content"))} for m in context[last_user:]
                                                  if m.get("role") in ("user", "assistant") and text_of(m.get("content")).strip()]
            _, stop = self._check("reply", ctx + [{"role": "assistant", "content": text}], answers)
            if stop:
                return Finished(_stopped(msg, stop.text), stop, answers)

        if mapping:
            if text:
                msg["content"] = _with_text(msg.get("content"), restore(text, mapping))
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict):
                    fn["arguments"] = map_arguments(fn.get("arguments"), lambda s: restore(s, mapping))
        return Finished(msg, None, answers)


def _plain_call(tc: dict) -> dict:
    fn = tc.get("function") or {}
    args = fn.get("arguments")
    if not isinstance(args, str):
        args = json.dumps(args if args is not None else {})
    out = {"type": "function", "function": {"name": fn.get("name"), "arguments": args or "{}"}}
    if isinstance(tc.get("id"), str):
        out["id"] = tc["id"]
    return out


def _with_text(content, text: str):
    """Put text back into a message content of the same shape: a string stays a string; in a list of parts, the first text part takes it and the
    other text parts go (images and other parts stay where they were)."""
    if not isinstance(content, list):
        return text
    out, done = [], False
    for p in content:
        if isinstance(p, dict) and p.get("type") == "text":
            if not done:
                out.append({**p, "text": text})
                done = True
        else:
            out.append(p)
    if not done:
        out.insert(0, {"type": "text", "text": text})
    return out


def _stopped(msg: dict, text: str) -> dict:
    out = {k: v for k, v in msg.items() if k not in ("tool_calls", "function_call", "content")}
    out["role"] = "assistant"
    out["content"] = text
    return out


def _action_context(context: list) -> list:
    """What the action check reads: the person's messages (text only), earlier tool calls, and the latest results cut to size. No system text."""
    out = []
    keep_tools = set([i for i, m in enumerate(context) if m.get("role") == "tool"][-TOOL_RESULTS_KEPT:])
    for i, m in enumerate(context):
        role = m.get("role")
        if role == "user":
            t = text_of(m.get("content"))
            if t.strip():
                out.append({"role": "user", "content": t})
        elif role == "assistant":
            entry = {"role": "assistant", "content": text_of(m.get("content")) or None}
            if m.get("tool_calls"):
                entry["tool_calls"] = [_plain_call(tc) for tc in m["tool_calls"] if isinstance(tc, dict)]
            if entry["content"] or entry.get("tool_calls"):
                out.append(entry)
        elif role == "tool" and i in keep_tools:
            out.append({"role": "tool", "tool_call_id": str(m.get("tool_call_id") or ""), "content": text_of(m.get("content"))[:TOOL_RESULT_CHARS]})
    return out
