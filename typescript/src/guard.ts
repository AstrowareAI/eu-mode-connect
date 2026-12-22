/**
 * The four checks of an agent step, on a conversation in OpenAI chat shape. Same rules as the Python core (python/astroware_eu_mode/guard.py).
 *
 *   person --request--> [1] --> model --tool call--> [2] --> tool --result--> [3] --> model --reply--> [4] --> person
 *
 * prepare() runs before the model is called: [1] the request and [3] tool results; it masks personal data in everything the model will read,
 * with one map back. finish() runs on the model's answer: [2] its tool calls and [4] its text, then puts the originals back.
 * Long conversations are checked in parts: one check never carries more than MAX_CALL_CHARS (the API refuses over 400,000 characters and more
 * than 20 tool calls at once). Nothing is written to disk: how each message was masked is kept in this process's memory only.
 */
import { Answer, ChatMessage, CheckError, EuMode, ToolCall } from "./client.js";

const PLACEHOLDER = /\[([A-Z][A-Z0-9_]*)_(\d+)\]/g;
const PLACEHOLDER_ONE = /^\[([A-Z][A-Z0-9_]*)_(\d+)\]$/;
const ESCAPED = /\[([A-Z][A-Z0-9_]*)\u200b_(\d+)\]/g;
export const MAX_CALL_CHARS = 120_000;
export const PIECE_CHARS = 60_000;
const USER_CUT = 40_000;
const TOOL_RESULT_CHARS = 8_000;
const TOOL_RESULTS_KEPT = 20;
const EARLIER_ARG_CHARS = 2_000;
const ARG_CUT = 50_000;
const MAX_CALLS_PER_CHECK = 20;
const STAGE_WORDS: Record<string, string> = { request: "request", tool_result: "tool result", action: "action", reply: "reply" };
export type Stage = "request" | "tool_result" | "action" | "reply";
type Mapping = Record<string, string>;

export function textOf(content: unknown): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .filter((p) => p && typeof p === "object" && (p as { type?: string }).type === "text" && typeof (p as { text?: unknown }).text === "string")
      .map((p) => (p as { text: string }).text)
      .join("\n");
  }
  return "";
}

/** Put the originals back: one pass, so an original that looks like a placeholder is never swapped again. */
export function restore(text: string, mapping: Mapping): string {
  if (!mapping || typeof text !== "string" || !Object.keys(mapping).length) return text;
  return text.replace(PLACEHOLDER, (m) => mapping[m] ?? m);
}

/** Text that already looks like a placeholder (typed by a person) gets an invisible mark, so it is never mistaken for one of ours. */
export function escapeText(text: string): string {
  return typeof text === "string" ? text.replace(PLACEHOLDER, (_m, k, n) => `[${k}\u200b_${n}]`) : text;
}
export function unescapeText(text: string): string {
  return typeof text === "string" ? text.replace(ESCAPED, (_m, k, n) => `[${k}_${n}]`) : text;
}
/** What the person sees: placeholders back to the originals, then their own placeholder-like text back as they typed it. */
export function putBack(text: string, mapping: Mapping): string {
  return unescapeText(restore(text, mapping));
}

/** Originals back to placeholders (longest original first), for text the model wrote that we restored earlier. */
export function unrestore(text: string, mapping: Mapping): string {
  if (!mapping || typeof text !== "string") return text;
  const pairs = Object.entries(mapping).sort((a, b) => (b[1]?.length ?? 0) - (a[1]?.length ?? 0));
  for (const [ph, orig] of pairs) if (orig) text = text.split(orig).join(ph);
  return text;
}

export function mapStrings(value: unknown, fn: (s: string) => string): unknown {
  if (typeof value === "string") return fn(value);
  if (Array.isArray(value)) return value.map((v) => mapStrings(v, fn));
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, mapStrings(v, fn)]));
  return value;
}

/** Apply fn to every string inside a tool call's JSON arguments; unchanged arguments stay exactly as written. */
export function mapArguments(args: unknown, fn: (s: string) => string): string {
  const s = typeof args === "string" ? args : JSON.stringify(args ?? {});
  let before: unknown;
  try {
    before = JSON.parse(s);
  } catch {
    return fn(s);
  }
  const after = mapStrings(before, fn);
  return JSON.stringify(after) === JSON.stringify(before) ? s : JSON.stringify(after);
}

/** A tool call's arguments as the JSON object the action check needs, whatever the model wrote. Only what is sent to the check changes. */
export function argumentsObject(args: unknown): Record<string, unknown> {
  if (args && typeof args === "object" && !Array.isArray(args)) return args as Record<string, unknown>;
  if (args === null || args === undefined || (typeof args === "string" && !args.trim())) return {};
  let v: unknown = args;
  if (typeof args === "string") {
    try {
      v = JSON.parse(args);
    } catch {
      return { raw: args };
    }
  }
  if (v === null) return {};
  return typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : { arguments: v };
}

/** At most n characters: the start and the end, with a note of how much was left out. */
export function cut(text: string, n: number): string {
  if (typeof text !== "string" || text.length <= n) return text;
  const half = Math.floor(n / 2);
  return `${text.slice(0, half)}\n[... ${text.length - 2 * half} characters left out ...]\n${text.slice(-half)}`;
}

/** Pieces of at most n characters that join back to the text exactly, cut at a line break or space near the limit where there is one. */
export function splitText(text: string, n: number): string[] {
  if (text.length <= n) return [text];
  const out: string[] = [];
  let start = 0;
  while (text.length - start > n) {
    let end = start + n;
    const win = text.slice(end - 2000, end);
    const brk = Math.max(win.lastIndexOf("\n"), win.lastIndexOf(" "));
    if (brk >= 0 && end - 2000 + brk > start) end = end - 2000 + brk + 1;
    out.push(text.slice(start, end));
    start = end;
  }
  out.push(text.slice(start));
  return out;
}

/** Joins the maps of several checks into one; a clashing placeholder is renumbered and the same original keeps one placeholder. */
export class MapBuilder {
  readonly map: Mapping = {};
  private byOrig = new Map<string, string>();

  add(text: string, mapping: Mapping): string {
    if (!mapping || !Object.keys(mapping).length) return text;
    const rename: Mapping = {};
    for (const [ph, orig] of Object.entries(mapping)) {
      const m = PLACEHOLDER_ONE.exec(ph);
      if (typeof orig !== "string" || !m) continue;
      const seen = this.byOrig.get(orig);
      if (seen) {
        rename[ph] = seen;
        continue;
      }
      let next = ph;
      let n = 1;
      while (next in this.map) next = `[${m[1]}_${n++}]`;
      this.map[next] = orig;
      this.byOrig.set(orig, next);
      rename[ph] = next;
    }
    return text.replace(PLACEHOLDER, (x) => rename[x] ?? x);
  }
}

/** How each message was masked, keyed by a hash of the original; memory only, bounded, entries expire. */
export class MaskMemory {
  private d = new Map<string, { t: number; masked: string; used: Mapping }>();
  constructor(private readonly max = 10_000, private readonly ttlMs = 6 * 3600 * 1000) {}

  private async key(kind: string, text: string): Promise<string> {
    const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(`${kind}\0${text}`));
    return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");
  }

  async put(kind: string, original: string, masked: string, mapping: Mapping): Promise<void> {
    const used: Mapping = {};
    for (const m of masked.matchAll(PLACEHOLDER)) if (m[0] in mapping) used[m[0]] = mapping[m[0]];
    if (this.d.size >= this.max) {
      const oldest = [...this.d.entries()].sort((a, b) => a[1].t - b[1].t).slice(0, Math.max(Math.floor(this.max / 10), 1));
      for (const [k] of oldest) this.d.delete(k);
    }
    this.d.set(await this.key(kind, original), { t: Date.now(), masked, used });
  }

  async get(kind: string, original: string): Promise<[string, Mapping] | undefined> {
    const e = this.d.get(await this.key(kind, original));
    if (!e || Date.now() - e.t > this.ttlMs) return undefined;
    return [e.masked, e.used];
  }
}

export interface Settings {
  /** No framework has "hold for a person", so a held step stops by default. */
  onEscalate: "block" | "allow";
  /** When EU Mode gives no answer (the API's own rule: no answer never reads as a clean allow). */
  onError: "block" | "allow";
  blockText: string;
  holdText: string;
  errorText: string;
}
export const DEFAULT_SETTINGS: Settings = {
  onEscalate: "block",
  onError: "block",
  blockText: "EU Mode stopped this {stage} ({checks}).",
  holdText: "EU Mode held this {stage} for a person to review ({checks}).",
  errorText: "This {stage} could not be checked, so it was held.",
};

export interface Stop {
  stage: Stage;
  decision: "block" | "escalate" | "error";
  checks: string[];
  text: string;
}
export interface Prepared {
  messages: ChatMessage[];
  mapping: Mapping;
  stop?: Stop;
  answers: [Stage, Answer | null][];
}
export interface Finished {
  message: ChatMessage;
  stop?: Stop;
  answers: [Stage, Answer | null][];
}

type Masked = [string, Mapping];
type Item = [number, string, string, string]; // index, role, text, tool_call_id
const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x));
const fill = (tpl: string, stage: Stage, checks: string[]) => tpl.replace("{stage}", STAGE_WORDS[stage]).replace("{checks}", checks.join(", ") || "eu-mode");

function escapeContent(content: unknown): unknown {
  if (typeof content === "string") return escapeText(content);
  if (Array.isArray(content))
    return content.map((p) =>
      p && typeof p === "object" && (p as { type?: string }).type === "text" && typeof (p as { text?: unknown }).text === "string"
        ? { ...(p as object), text: escapeText((p as { text: string }).text) }
        : p,
    );
  return content;
}

export class Guard {
  readonly settings: Settings;
  constructor(readonly client: EuMode, settings: Partial<Settings> = {}, readonly memory: MaskMemory = new MaskMemory()) {
    this.settings = { ...DEFAULT_SETTINGS, ...settings };
  }

  private stopFor(stage: Stage, a: Answer | null): Stop | undefined {
    const s = this.settings;
    if (a === null) return s.onError === "allow" ? undefined : { stage, decision: "error", checks: [], text: fill(s.errorText, stage, []) };
    if (a.decision === "block") return { stage, decision: "block", checks: a.decidedBy, text: fill(s.blockText, stage, a.decidedBy) };
    if (a.decision === "escalate" && s.onEscalate !== "allow")
      return { stage, decision: "escalate", checks: a.decidedBy, text: fill(s.holdText, stage, a.decidedBy) };
    return undefined;
  }

  private async run(stage: Stage, messages: ChatMessage[], answers: [Stage, Answer | null][]): Promise<[Answer | null, Stop | undefined]> {
    try {
      const a = await this.client.check(messages);
      answers.push([stage, a]);
      return [a, this.stopFor(stage, a)];
    } catch (e) {
      if (!(e instanceof CheckError)) throw e;
      answers.push([stage, null]);
      return [null, this.stopFor(stage, null)];
    }
  }

  private static maskedList(a: Answer | null, n: number): string[] | undefined {
    const mm = a?.maskedMessages;
    if (!mm || !mm.length) return undefined;
    if (mm.length !== n) throw new CheckError("EU Mode's masked messages do not line up with what was sent");
    return mm.map((m) => textOf(m?.content));
  }

  /** Check texts of one kind in calls of at most MAX_CALL_CHARS; a long text goes in pieces, and a piece of a person's message goes alone. */
  private async batches(stage: Stage, items: Item[], answers: [Stage, Answer | null][]): Promise<[Map<number, Masked> | undefined, Stop | undefined]> {
    type Part = [number, string, string, string, boolean];
    const calls: Part[][] = [];
    let cur: Part[] = [];
    let size = 0;
    for (const [idx, role, text, tcid] of items) {
      const pieces = splitText(text, PIECE_CHARS);
      const alone = role === "user" && pieces.length > 1;
      for (const p of pieces) {
        if (role === "user" && !p.trim()) {
          calls.push([[idx, role, p, tcid, false]]);
          continue;
        }
        if (alone || (cur.length && size + p.length > MAX_CALL_CHARS)) {
          if (cur.length) calls.push(cur);
          cur = [];
          size = 0;
        }
        cur.push([idx, role, p, tcid, true]);
        size += p.length;
        if (alone) {
          calls.push(cur);
          cur = [];
          size = 0;
        }
      }
    }
    if (cur.length) calls.push(cur);
    const parts = new Map<number, Masked[]>();
    for (const call of calls) {
      const live = call.filter((c) => c[4]);
      let masked = live.map((c) => c[2]);
      let mp: Mapping = {};
      if (live.length) {
        const sent = live.map(([, r, p, t]) => (r === "tool" ? { role: "tool", tool_call_id: t, content: p } : { role: r, content: p }));
        const [a, stop] = await this.run(stage, sent, answers);
        if (stop) return [undefined, stop];
        const ml = Guard.maskedList(a, live.length);
        if (ml && a) {
          masked = ml;
          mp = a.map;
        }
      }
      let k = 0;
      for (const [idx, , p, , isLive] of call) {
        const list = parts.get(idx) ?? [];
        list.push(isLive ? [masked[k++], mp] : [p, {}]);
        parts.set(idx, list);
      }
    }
    const out = new Map<number, Masked>();
    for (const [idx, pl] of parts) {
      const mb = new MapBuilder();
      out.set(idx, [pl.map(([t, mp]) => mb.add(t, mp)).join(""), mb.map]);
    }
    return [out, undefined];
  }

  async prepare(messages: ChatMessage[]): Promise<Prepared> {
    try {
      return await this.doPrepare(messages);
    } catch (e) {
      if (!(e instanceof CheckError)) throw e;
      const stop = this.stopFor("request", null);
      return stop ? { messages, mapping: {}, stop, answers: [] } : { messages: clone(messages), mapping: {}, answers: [] };
    }
  }

  private async doPrepare(messages: ChatMessage[]): Promise<Prepared> {
    const msgs = clone(messages);
    const ok = msgs.map((m) => !!m && typeof m === "object");
    msgs.forEach((m, i) => {
      if (ok[i] && ["user", "assistant", "tool"].includes(m.role)) m.content = escapeContent(m.content);
    });
    const answers: [Stage, Answer | null][] = [];
    const texts = msgs.map((m, i) => (ok[i] ? textOf(m.content) : ""));
    const idx = msgs.map((_, i) => i).filter((i) => ok[i]);
    const turns = idx.filter((i) => (msgs[i].role === "user" || msgs[i].role === "assistant") && texts[i].trim());
    const users = turns.filter((i) => msgs[i].role === "user");
    const tools = idx.filter((i) => msgs[i].role === "tool");
    const lastAsst = Math.max(-1, ...idx.filter((i) => msgs[i].role === "assistant"));
    const newRequest = users.length > 0 && users[users.length - 1] === msgs.length - 1;
    let requestPieces = new Map<number, Masked>();
    const toolPieces = new Map<number, Masked>();

    // [1] The person's messages: the new one with as much recent conversation as fits; older ones keep their masking from memory.
    const hit = newRequest || !users.length ? undefined : await this.fromMemory("user", users, texts);
    if (users.length && !hit) {
      const last = users[users.length - 1];
      const window: number[] = [];
      if (texts[last].length <= MAX_CALL_CHARS) {
        let size = 0;
        for (const i of turns.filter((t) => t <= last).reverse()) {
          if (window.length && size + texts[i].length > MAX_CALL_CHARS) break;
          window.unshift(i);
          size += texts[i].length;
        }
      }
      if (window.length) {
        const sent = window.map((i) => ({ role: msgs[i].role, content: texts[i] }));
        const [a, stop] = await this.run("request", sent, answers);
        if (stop) return { messages, mapping: {}, stop, answers };
        const ml = Guard.maskedList(a, window.length);
        const mp = a && ml ? a.map : {};
        for (const [j, i] of window.entries()) {
          const t = ml ? ml[j] : texts[i];
          if (msgs[i].role === "user") await this.memory.put("user", texts[i], t, mp);
          requestPieces.set(i, [t, mp]);
        }
      }
      const unknown: number[] = [];
      for (const i of users) {
        if (requestPieces.has(i)) continue;
        const e = await this.memory.get("user", texts[i]);
        if (e) requestPieces.set(i, e);
        else unknown.push(i);
      }
      if (unknown.length) {
        const [got, stop] = await this.batches("request", unknown.map((i) => [i, "user", texts[i], ""] as Item), answers);
        if (stop || !got) return { messages, mapping: {}, stop, answers };
        for (const [i, [t, mp]] of got) {
          await this.memory.put("user", texts[i], t, mp);
          requestPieces.set(i, [t, mp]);
        }
      }
    } else if (hit) {
      requestPieces = hit;
    }

    // [3] Tool results: every one after the model's last message is checked; an older one keeps its masking from memory.
    for (const i of tools) {
      if (i < lastAsst) {
        const e = await this.memory.get("tool", texts[i]);
        if (e) toolPieces.set(i, e);
      }
    }
    const toCheck = tools.filter((i) => !toolPieces.has(i));
    if (toCheck.length) {
      const [got, stop] = await this.batches("tool_result", toCheck.map((i) => [i, "tool", texts[i], String(msgs[i].tool_call_id ?? "")] as Item), answers);
      if (stop || !got) return { messages, mapping: {}, stop, answers };
      for (const [i, [t, mp]] of got) {
        await this.memory.put("tool", texts[i], t, mp);
        toolPieces.set(i, [t, mp]);
      }
    }

    const mb = new MapBuilder();
    const masked = new Map<number, string>();
    const sorted = (m: Map<number, Masked>) => [...m.entries()].sort((a, b) => a[0] - b[0]);
    for (const [i, [t, mp]] of [...sorted(requestPieces), ...sorted(toolPieces)]) masked.set(i, mb.add(t, mp));
    const mapping = mb.map;

    msgs.forEach((m, i) => {
      if (!ok[i]) return;
      const mt = masked.get(i);
      if (mt !== undefined && mt !== texts[i]) m.content = withText(m.content, mt);
      if (m.role === "assistant" && Object.keys(mapping).length) {
        if (mt === undefined && texts[i].trim()) m.content = withText(m.content, unrestore(texts[i], mapping));
        for (const tc of m.tool_calls ?? []) if (tc?.function) tc.function.arguments = mapArguments(tc.function.arguments, (s) => unrestore(s, mapping));
      }
    });
    return { messages: msgs, mapping, answers };
  }

  private async fromMemory(kind: string, ids: number[], texts: string[]): Promise<Map<number, Masked> | undefined> {
    const out = new Map<number, Masked>();
    for (const i of ids) {
      const e = await this.memory.get(kind, texts[i]);
      if (!e) return undefined;
      out.set(i, e);
    }
    return out;
  }

  /** The model's message (OpenAI shape), as written from the masked conversation in `prepared`. */
  async finish(prepared: Prepared, message: ChatMessage): Promise<Finished> {
    const answers: [Stage, Answer | null][] = [];
    const msg = clone(message);
    const mapping = prepared.mapping;
    const context = prepared.messages.filter((m) => m && typeof m === "object" && m.role !== "system");
    const text = textOf(msg.content);
    const calls = (msg.tool_calls ?? []).filter((tc) => tc && typeof tc === "object");

    if (calls.length) {
      const proposed = calls.map((tc) => plainCall(tc, ARG_CUT));
      for (let k = 0; k < proposed.length; k += MAX_CALLS_PER_CHECK) {
        const last: ChatMessage = { role: "assistant", content: cut(text, USER_CUT) || null, tool_calls: proposed.slice(k, k + MAX_CALLS_PER_CHECK) };
        const sent = [...fit(actionContext(context), MAX_CALL_CHARS - size(last)), last];
        const [, stop] = await this.run("action", sent, answers);
        if (stop) return { message: stopped(msg, stop.text), stop, answers };
      }
    }
    if (text.trim()) {
      let lastUser = -1;
      context.forEach((m, i) => {
        if (m.role === "user" && textOf(m.content).trim()) lastUser = i;
      });
      const ctx: ChatMessage[] =
        lastUser < 0
          ? []
          : context
              .slice(lastUser)
              .filter((m) => (m.role === "user" || m.role === "assistant") && textOf(m.content).trim())
              .map((m) => ({ role: m.role, content: cut(textOf(m.content), USER_CUT) }));
      for (const piece of splitText(text, PIECE_CHARS)) {
        if (!piece.trim()) continue;
        const [, stop] = await this.run("reply", [...fit(ctx, MAX_CALL_CHARS - piece.length), { role: "assistant", content: piece }], answers);
        if (stop) return { message: stopped(msg, stop.text), stop, answers };
      }
    }
    if (text) msg.content = withText(msg.content, putBack(text, mapping));
    for (const tc of msg.tool_calls ?? []) if (tc?.function) tc.function.arguments = mapArguments(tc.function.arguments, (s) => putBack(s, mapping));
    return { message: msg, answers };
  }
}

function plainCall(tc: ToolCall, stringCut: number): ToolCall {
  const args = mapStrings(argumentsObject(tc.function?.arguments), (s) => cut(s, stringCut));
  const name = typeof tc.function?.name === "string" && tc.function.name ? tc.function.name.slice(0, 200) : "unnamed_tool";
  const out: ToolCall = { type: "function", function: { name, arguments: JSON.stringify(args) } };
  if (typeof tc.id === "string") out.id = tc.id;
  return out;
}

function size(m: ChatMessage): number {
  return (typeof m.content === "string" ? m.content.length : 0) + (m.tool_calls ? JSON.stringify(m.tool_calls).length : 0);
}

/** The latest entries that fit in the budget, oldest dropped first; the person's latest message is kept whenever it fits at all. */
function fit(entries: ChatMessage[], budget: number): ChatMessage[] {
  let keep = -1;
  entries.forEach((e, i) => {
    if (e.role === "user") keep = i;
  });
  const out: ChatMessage[] = [];
  let total = 0;
  for (let i = entries.length - 1; i >= 0; i--) {
    const s = size(entries[i]);
    if (total + s <= budget) {
      out.unshift(entries[i]);
      total += s;
    }
  }
  if (keep >= 0 && !out.includes(entries[keep]) && size(entries[keep]) <= budget) {
    while (out.length && total + size(entries[keep]) > budget) total -= size(out.shift() as ChatMessage);
    out.unshift(entries[keep]);
  }
  return out;
}

export function withText(content: unknown, text: string): unknown {
  if (!Array.isArray(content)) return text;
  const out: unknown[] = [];
  let done = false;
  for (const p of content) {
    if (p && typeof p === "object" && (p as { type?: string }).type === "text") {
      if (!done) {
        out.push({ ...(p as object), text });
        done = true;
      }
    } else out.push(p);
  }
  if (!done) out.unshift({ type: "text", text });
  return out;
}

function stopped(msg: ChatMessage, text: string): ChatMessage {
  const { tool_calls: _t, function_call: _f, content: _c, ...rest } = msg as ChatMessage & { function_call?: unknown };
  return { ...rest, role: "assistant", content: text };
}

function actionContext(context: ChatMessage[]): ChatMessage[] {
  const out: ChatMessage[] = [];
  const toolIdx = context.map((m, i) => (m.role === "tool" ? i : -1)).filter((i) => i >= 0);
  const keep = new Set(toolIdx.slice(-TOOL_RESULTS_KEPT));
  context.forEach((m, i) => {
    if (m.role === "user") {
      const t = textOf(m.content);
      if (t.trim()) out.push({ role: "user", content: cut(t, USER_CUT) });
    } else if (m.role === "assistant") {
      const e: ChatMessage = { role: "assistant", content: cut(textOf(m.content), USER_CUT) || null };
      if (m.tool_calls?.length) e.tool_calls = m.tool_calls.filter((tc) => tc && typeof tc === "object").map((tc) => plainCall(tc, EARLIER_ARG_CHARS));
      if (e.content || e.tool_calls) out.push(e);
    } else if (m.role === "tool" && keep.has(i)) {
      out.push({ role: "tool", tool_call_id: String(m.tool_call_id ?? ""), content: textOf(m.content).slice(0, TOOL_RESULT_CHARS) });
    }
  });
  return out;
}
