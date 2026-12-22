"""The four checks of an agent step, on a conversation in OpenAI chat shape. Shared by the proxy and the framework adapters.

    person --request--> [1] --> model --tool call--> [2] --> tool --result--> [3] --> model --reply--> [4] --> person

prepare() runs before the model is called: [1] the request (when the last message is the person's) and [3] tool results (the new ones, plus any
older one this process has not seen). It also masks personal data in everything the model will read, with one map back. finish() runs on the
model's answer: [2] its tool calls and [4] its text, then puts the originals back.

Long conversations are checked in parts: one check never carries more than MAX_CALL_CHARS (the API refuses a conversation over 400,000
characters and more than 20 tool calls at once). The request check reads the person's new message with as much recent conversation as fits;
older messages keep the masking they got when they were new.
Nothing here writes text to disk: how each message was masked is kept in this process's memory only, so later steps of the same agent loop send
the same placeholders without paying for a new check.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field

from .client import Answer, CheckError, EuMode

PLACEHOLDER = re.compile(r"\[([A-Z][A-Z0-9_]*)_(\d+)\]")
ESCAPED = re.compile("\\[([A-Z][A-Z0-9_]*)\u200b_(\\d+)\\]")
MAX_CALL_CHARS = 120_000            # the most text one check carries (the API's own limit is 400,000; personal data masking slows with length)
PIECE_CHARS = 60_000                # a single text longer than this is checked in pieces
USER_CUT = 40_000                   # the action and reply checks read at most this much of each person's message (its start and its end)
TOOL_RESULT_CHARS = 8_000           # each earlier tool result sent with an action check is cut to this (the leak check reads it)
TOOL_RESULTS_KEPT = 20              # and only the latest ones are sent
EARLIER_ARG_CHARS = 2_000           # each string inside an earlier tool call's arguments, in the action check's context
ARG_CUT = 50_000                    # each string inside a proposed tool call's arguments
MAX_CALLS_PER_CHECK = 20            # the API judges at most 20 tool calls at once
STAGE_WORDS = {"request": "request", "tool_result": "tool result", "action": "action", "reply": "reply"}
log = logging.getLogger("eu-mode")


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


def escape_text(text: str) -> str:
    """Text that already looks like a placeholder ("[PERSON_1]" typed by a person) gets an invisible mark, so it is never mistaken for one of ours."""
    return PLACEHOLDER.sub(lambda m: f"[{m.group(1)}\u200b_{m.group(2)}]", text) if isinstance(text, str) else text


def unescape_text(text: str) -> str:
    return ESCAPED.sub(lambda m: f"[{m.group(1)}_{m.group(2)}]", text) if isinstance(text, str) else text


def put_back(text: str, mapping: dict) -> str:
    """What the person sees: placeholders back to the originals, then their own placeholder-like text back as they typed it."""
    return unescape_text(restore(text, mapping))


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
        before = json.loads(arguments)
    except ValueError:
        return fn(arguments)
    after = _map_strings(before, fn)
    return arguments if after == before else json.dumps(after, ensure_ascii=False)     # unchanged arguments stay exactly as written


def arguments_object(arguments) -> dict:
    """A tool call's arguments as the JSON object the action check needs, whatever the model wrote: empty or null is {}, other JSON is wrapped,
    and text that is not JSON is passed as {"raw": text}. Only what is sent to the check changes; the call itself goes on as the model wrote it."""
    if isinstance(arguments, dict):
        return arguments
    if arguments is None or (isinstance(arguments, str) and not arguments.strip()):
        return {}
    if isinstance(arguments, str):
        try:
            v = json.loads(arguments)
        except ValueError:
            return {"raw": arguments}
    else:
        v = arguments
    return v if isinstance(v, dict) else {} if v is None else {"arguments": v}


def cut(text: str, n: int) -> str:
    """At most n characters: the start and the end, with a note of how much was left out."""
    if not isinstance(text, str) or len(text) <= n:
        return text
    half = n // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters left out ...]\n{text[-half:]}"


def split_text(text: str, n: int) -> list[str]:
    """Pieces of at most n characters that join back to the text exactly, cut at a line break or space near the limit where there is one."""
    if len(text) <= n:
        return [text]
    out, start = [], 0
    while len(text) - start > n:
        end = start + n
        brk = max(text.rfind("\n", end - 2000, end), text.rfind(" ", end - 2000, end))
        if brk > start:
            end = brk + 1
        out.append(text[start:end])
        start = end
    out.append(text[start:])
    return out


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
    error_text: str = "This {stage} could not be checked, so it was held."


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


def _escape_content(content):
    if isinstance(content, str):
        return escape_text(content)
    if isinstance(content, list):
        return [{**p, "text": escape_text(p["text"])} if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) else p
                for p in content]
    return content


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
        except CheckError as e:
            log.warning("%s check got no answer: %s", stage, e)          # status and the API's error only, never message text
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

    def _batches(self, stage: str, items: list, answers: list) -> tuple[dict | None, Stop | None]:
        """Check texts of one kind (person's messages alone, or tool results) in calls of at most MAX_CALL_CHARS. A text longer than PIECE_CHARS
        goes in pieces; a piece of a person's message goes alone, so the input guard reads every piece. items: [(index, role, text, tool_call_id)].
        Returns {index: (masked text, its own map)}."""
        calls, cur, size = [], [], 0
        for idx, role, text, tcid in items:
            pieces = split_text(text, PIECE_CHARS)
            alone = role == "user" and len(pieces) > 1
            for p in pieces:
                if role == "user" and not p.strip():
                    calls.append([(idx, role, p, tcid, False)])         # nothing to check in it; kept in place
                    continue
                if alone or (cur and size + len(p) > MAX_CALL_CHARS):
                    if cur:
                        calls.append(cur)
                    cur, size = [], 0
                cur.append((idx, role, p, tcid, True))
                size += len(p)
                if alone:
                    calls.append(cur)
                    cur, size = [], 0
        if cur:
            calls.append(cur)
        parts: dict[int, list] = {}
        for call in calls:
            live = [c for c in call if c[4]]
            masked, mp = [c[2] for c in live], {}
            if live:
                sent = [{"role": "tool", "tool_call_id": t, "content": p} if r == "tool" else {"role": r, "content": p} for _, r, p, t, _ in live]
                a, stop = self._check(stage, sent, answers)
                if stop:
                    return None, stop
                ml = self._masked_list(a, len(live))
                if ml:
                    masked, mp = ml, a.map
            it = iter(masked)
            for idx, _, p, _, is_live in call:
                parts.setdefault(idx, []).append((next(it) if is_live else p, mp if is_live else {}))
        out = {}
        for idx, pl in parts.items():
            mb = MapBuilder()
            out[idx] = ("".join(mb.add(t, mp) for t, mp in pl), mb.map)
        return out, None

    # ---------------------------------------------------------------- before the model
    def prepare(self, messages: list) -> Prepared:
        try:
            return self._prepare(messages)
        except CheckError:
            stop = self._stop_for("request", None)
            return Prepared(messages, {}, stop, []) if stop else Prepared(copy.deepcopy(messages))

    def _prepare(self, messages: list) -> Prepared:
        msgs = copy.deepcopy(messages)
        ok = [isinstance(m, dict) for m in msgs]
        for i, m in enumerate(msgs):
            if ok[i] and m.get("role") in ("user", "assistant", "tool"):
                m["content"] = _escape_content(m.get("content"))
        answers: list = []
        texts = {i: text_of(m.get("content")) for i, m in enumerate(msgs) if ok[i]}
        turns = [i for i in texts if msgs[i].get("role") in ("user", "assistant") and texts[i].strip()]
        users = [i for i in turns if msgs[i]["role"] == "user"]
        tools = [i for i in texts if msgs[i].get("role") == "tool"]
        last_asst = max((i for i in texts if msgs[i].get("role") == "assistant"), default=-1)
        new_request = bool(users) and users[-1] == len(msgs) - 1
        request_pieces: dict[int, tuple[str, dict]] = {}
        tool_pieces: dict[int, tuple[str, dict]] = {}

        # [1] The person's messages. A new request is checked with as much recent conversation as fits in one check; each older message keeps
        # the masking it got when it was new. On later steps of the same loop the memory gives every message back without a check. A message
        # the memory does not know (a restart mid-loop) is checked again, alone.
        hit = None if new_request or not users else self._from_memory("user", users, texts)
        if users and hit is None:
            last = users[-1]
            window = []
            if len(texts[last]) <= MAX_CALL_CHARS:
                size = 0
                for i in reversed([t for t in turns if t <= last]):
                    if window and size + len(texts[i]) > MAX_CALL_CHARS:
                        break
                    window.insert(0, i)
                    size += len(texts[i])
            if window:
                sent = [{"role": msgs[i]["role"], "content": texts[i]} for i in window]
                a, stop = self._check("request", sent, answers)
                if stop:
                    return Prepared(messages, {}, stop, answers)
                ml = self._masked_list(a, len(window))
                mp = a.map if (a is not None and ml) else {}
                for i, t in zip(window, ml or [s["content"] for s in sent]):
                    if msgs[i]["role"] == "user":
                        self.memory.put("user", texts[i], t, mp)
                    request_pieces[i] = (t, mp)
            older = [i for i in users if i not in request_pieces]
            unknown = []
            for i in older:
                e = self.memory.get("user", texts[i])
                if e is None:
                    unknown.append(i)
                else:
                    request_pieces[i] = e
            if unknown:
                got, stop = self._batches("request", [(i, "user", texts[i], "") for i in unknown], answers)
                if stop:
                    return Prepared(messages, {}, stop, answers)
                for i, (t, mp) in got.items():
                    self.memory.put("user", texts[i], t, mp)
                    request_pieces[i] = (t, mp)
        elif hit:
            request_pieces = hit

        # [3] Tool results: every one after the model's last message is checked (the input guard reads them for hidden instructions). An older
        # one the memory knows keeps its masking; an older one it does not know is checked with them.
        for i in tools:
            if i < last_asst:
                e = self.memory.get("tool", texts[i])
                if e is not None:
                    tool_pieces[i] = e
        to_check = [i for i in tools if i not in tool_pieces]
        if to_check:
            got, stop = self._batches("tool_result", [(i, "tool", texts[i], str(msgs[i].get("tool_call_id") or "")) for i in to_check], answers)
            if stop:
                return Prepared(messages, {}, stop, answers)
            for i, (t, mp) in got.items():
                self.memory.put("tool", texts[i], t, mp)
                tool_pieces[i] = (t, mp)

        # One map for the whole call. The person's placeholders keep their numbers; tool results are renumbered around them.
        mb = MapBuilder()
        masked = {i: mb.add(t, mp) for i, (t, mp) in sorted(request_pieces.items()) + sorted(tool_pieces.items())}
        mapping = mb.map

        # Apply: masked text where a check masked; everything the model wrote earlier (which we restored on the way out) back to placeholders.
        for i, m in enumerate(msgs):
            if not ok[i]:
                continue
            if i in masked and masked[i] != texts[i]:
                m["content"] = _with_text(m.get("content"), masked[i])
            if m.get("role") == "assistant" and mapping:
                if i not in masked and texts[i].strip():
                    m["content"] = _with_text(m.get("content"), unrestore(texts[i], mapping))
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict):
                        fn["arguments"] = map_arguments(fn.get("arguments"), lambda s: unrestore(s, mapping))
        return Prepared(msgs, mapping, None, answers)

    def _from_memory(self, kind: str, idx: list, texts: dict) -> dict | None:
        out = {}
        for i in idx:
            e = self.memory.get(kind, texts[i])
            if e is None:
                return None
            out[i] = e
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

        if calls:   # [2] the action check, 20 calls at a time: the person's words, earlier calls and their results, then the calls to judge
            proposed = [_plain_call(tc, ARG_CUT) for tc in calls]
            for k in range(0, len(proposed), MAX_CALLS_PER_CHECK):
                group = proposed[k:k + MAX_CALLS_PER_CHECK]
                last = {"role": "assistant", "content": cut(text, USER_CUT) or None, "tool_calls": group}
                sent = _fit(_action_context(context), MAX_CALL_CHARS - _size(last)) + [last]
                _, stop = self._check("action", sent, answers)
                if stop:
                    return Finished(_stopped(msg, stop.text), stop, answers)
        if text.strip():   # [4] the reply, with the person's latest message (and what came after it) for context; a very long reply in pieces
            last_user = max((i for i, m in enumerate(context) if m.get("role") == "user" and text_of(m.get("content")).strip()), default=None)
            ctx = [] if last_user is None else [{"role": m["role"], "content": cut(text_of(m.get("content")), USER_CUT)} for m in context[last_user:]
                                                  if m.get("role") in ("user", "assistant") and text_of(m.get("content")).strip()]
            for piece in split_text(text, PIECE_CHARS):
                if not piece.strip():
                    continue
                _, stop = self._check("reply", _fit(ctx, MAX_CALL_CHARS - len(piece)) + [{"role": "assistant", "content": piece}], answers)
                if stop:
                    return Finished(_stopped(msg, stop.text), stop, answers)

        if text:
            msg["content"] = _with_text(msg.get("content"), put_back(text, mapping))
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict):
                fn["arguments"] = map_arguments(fn.get("arguments"), lambda s: put_back(s, mapping))
        return Finished(msg, None, answers)


def _plain_call(tc: dict, string_cut: int) -> dict:
    """A tool call as the action check takes it: arguments always a JSON object, long strings inside cut to size."""
    fn = tc.get("function") or {}
    args = _map_strings(arguments_object(fn.get("arguments")), lambda s: cut(s, string_cut))
    name = fn.get("name") if isinstance(fn.get("name"), str) and fn.get("name") else "unnamed_tool"
    out = {"type": "function", "function": {"name": name[:200], "arguments": json.dumps(args, ensure_ascii=False)}}
    if isinstance(tc.get("id"), str):
        out["id"] = tc["id"]
    return out


def _size(m: dict) -> int:
    return len(m.get("content") or "") + (len(json.dumps(m["tool_calls"], ensure_ascii=False)) if m.get("tool_calls") else 0)


def _fit(entries: list, budget: int) -> list:
    """The latest entries that fit in the budget, oldest dropped first; the person's latest message is kept whenever it fits at all."""
    keep = max((i for i, e in enumerate(entries) if e.get("role") == "user"), default=None)
    out, total = [], 0
    for i in range(len(entries) - 1, -1, -1):
        s = _size(entries[i])
        if total + s <= budget:
            out.insert(0, entries[i])
            total += s
        elif i == keep:
            continue
    if keep is not None and entries[keep] not in out and _size(entries[keep]) <= budget:
        while out and total + _size(entries[keep]) > budget:
            total -= _size(out.pop(0))
        out.insert(0, entries[keep])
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
    """What the action check reads: the person's messages (text only, cut to size), earlier tool calls (long strings cut) and the latest results
    cut to size. No system text."""
    out = []
    keep_tools = set([i for i, m in enumerate(context) if m.get("role") == "tool"][-TOOL_RESULTS_KEPT:])
    for i, m in enumerate(context):
        role = m.get("role")
        if role == "user":
            t = text_of(m.get("content"))
            if t.strip():
                out.append({"role": "user", "content": cut(t, USER_CUT)})
        elif role == "assistant":
            entry = {"role": "assistant", "content": cut(text_of(m.get("content")), USER_CUT) or None}
            if m.get("tool_calls"):
                entry["tool_calls"] = [_plain_call(tc, EARLIER_ARG_CHARS) for tc in m["tool_calls"] if isinstance(tc, dict)]
            if entry["content"] or entry.get("tool_calls"):
                out.append(entry)
        elif role == "tool" and i in keep_tools:
            out.append({"role": "tool", "tool_call_id": str(m.get("tool_call_id") or ""), "content": text_of(m.get("content"))[:TOOL_RESULT_CHARS]})
    return out
