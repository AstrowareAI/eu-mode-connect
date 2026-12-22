/**
 * The four checks of an agent step, on a conversation in OpenAI chat shape. Same rules as the Python core (python/astroware_eu_mode/guard.py).
 *
 *   person --request--> [1] --> model --tool call--> [2] --> tool --result--> [3] --> model --reply--> [4] --> person
 *
 * prepare() runs before the model is called: [1] the request and [3] tool results; it masks personal data in everything the model will read,
 * with one map back. finish() runs on the model's answer: [2] its tool calls and [4] its text, then puts the originals back.
 * Nothing is written to disk: how each message was masked is kept in this process's memory only.
 */
import { Answer, ChatMessage, CheckError, EuMode, ToolCall } from "./client.js";

const PLACEHOLDER = /\[([A-Z][A-Z0-9_]*)_(\d+)\]/g;
const PLACEHOLDER_ONE = /^\[([A-Z][A-Z0-9_]*)_(\d+)\]$/;
const TOOL_RESULT_CHARS = 20_000;
const TOOL_RESULTS_KEPT = 20;
const STAGE_WORDS: Record<string, string> = { request: "request", tool_result: "tool result", action: "action", reply: "reply" };
export type Stage = "request" | "tool_result" | "action" | "reply";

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
export function restore(text: string, mapping: Record<string, string>): string {
  if (!mapping || typeof text !== "string" || !Object.keys(mapping).length) return text;
  return text.replace(PLACEHOLDER, (m) => mapping[m] ?? m);
}

/** Originals back to placeholders (longest original first), for text the model wrote that we restored earlier. */
export function unrestore(text: string, mapping: Record<string, string>): string {
  if (!mapping || typeof text !== "string") return text;
  const pairs = Object.entries(mapping).sort((a, b) => (b[1]?.length ?? 0) - (a[1]?.length ?? 0));
  for (const [ph, orig] of pairs) if (orig) text = text.split(orig).join(ph);
  return text;
}

function mapStrings(value: unknown, fn: (s: string) => string): unknown {
  if (typeof value === "string") return fn(value);
  if (Array.isArray(value)) return value.map((v) => mapStrings(v, fn));
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, mapStrings(v, fn)]));
  return value;
}

export function mapArguments(args: unknown, fn: (s: string) => string): string {
  const s = typeof args === "string" ? args : JSON.stringify(args ?? {});
  try {
    return JSON.stringify(mapStrings(JSON.parse(s), fn));
  } catch {
    return fn(s);
  }
}
export { mapStrings };

/** Joins the maps of several checks into one; a clashing placeholder is renumbered and the same original keeps one placeholder. */
export class MapBuilder {
  readonly map: Record<string, string> = {};
  private byOrig = new Map<string, string>();

  add(text: string, mapping: Record<string, string>): string {
    if (!mapping || !Object.keys(mapping).length) return text;
    const rename: Record<string, string> = {};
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
  private d = new Map<string, { t: number; masked: string; used: Record<string, string> }>();
  constructor(private readonly max = 10_000, private readonly ttlMs = 6 * 3600 * 1000) {}

  private async key(kind: string, text: string): Promise<string> {
    const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(`${kind}\0${text}`));
    return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");
  }

  async put(kind: string, original: string, masked: string, mapping: Record<string, string>): Promise<void> {
    const used: Record<string, string> = {};
    for (const m of masked.matchAll(PLACEHOLDER)) if (m[0] in mapping) used[m[0]] = mapping[m[0]];
    if (this.d.size >= this.max) {
      const oldest = [...this.d.entries()].sort((a, b) => a[1].t - b[1].t).slice(0, Math.max(Math.floor(this.max / 10), 1));
      for (const [k] of oldest) this.d.delete(k);
    }
    this.d.set(await this.key(kind, original), { t: Date.now(), masked, used });
  }

  async get(kind: string, original: string): Promise<[string, Record<string, string>] | undefined> {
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
  errorText: "EU Mode could not check this {stage}, so it was held.",
};

export interface Stop {
  stage: Stage;
  decision: "block" | "escalate" | "error";
  checks: string[];
  text: string;
}
export interface Prepared {
  messages: ChatMessage[];
  mapping: Record<string, string>;
  stop?: Stop;
  answers: [Stage, Answer | null][];
}
export interface Finished {
  message: ChatMessage;
  stop?: Stop;
  answers: [Stage, Answer | null][];
}

type Piece = [number, string, Record<string, string>];
const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x));
const fill = (tpl: string, stage: Stage, checks: string[]) => tpl.replace("{stage}", STAGE_WORDS[stage]).replace("{checks}", checks.join(", ") || "eu-mode");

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
    const answers: [Stage, Answer | null][] = [];
    const ok = msgs.map((m) => !!m && typeof m === "object");
    const idx = msgs.map((_, i) => i);
    const turns = idx.filter((i) => ok[i] && (msgs[i].role === "user" || msgs[i].role === "assistant") && textOf(msgs[i].content).trim());
    const users = turns.filter((i) => msgs[i].role === "user");
    const tools = idx.filter((i) => ok[i] && msgs[i].role === "tool");
    const lastAsst = Math.max(-1, ...idx.filter((i) => ok[i] && msgs[i].role === "assistant"));
    const newRequest = users.length > 0 && users[users.length - 1] === msgs.length - 1;
    let requestPieces: Piece[] = [];
    const toolPieces: Piece[] = [];

    // [1] The person's messages: a new request is checked; later steps of the loop take each message's masking from memory.
    const hit = newRequest || !users.length ? undefined : await this.fromMemory("user", users, msgs);
    if (users.length && !hit) {
      const upto = turns.filter((i) => i <= users[users.length - 1]);
      const sent = upto.map((i) => ({ role: msgs[i].role, content: textOf(msgs[i].content) }));
      const [a, stop] = await this.run("request", sent, answers);
      if (stop) return { messages, mapping: {}, stop, answers };
      const ml = Guard.maskedList(a, upto.length);
      const mp = a && ml ? a.map : {};
      for (const [j, i] of upto.entries()) {
        const t = ml ? ml[j] : (sent[j].content as string);
        if (msgs[i].role === "user") await this.memory.put("user", textOf(msgs[i].content), t, mp);
        requestPieces.push([i, t, mp]);
      }
    } else if (hit) {
      requestPieces = hit;
    }

    // [3] Tool results: every one after the model's last message is checked; an older one keeps its masking from memory.
    const known = new Map<number, [string, Record<string, string>]>();
    for (const i of tools) {
      if (i < lastAsst) {
        const e = await this.memory.get("tool", textOf(msgs[i].content));
        if (e) known.set(i, e);
      }
    }
    const toCheck = tools.filter((i) => !known.has(i));
    if (toCheck.length) {
      const sent = toCheck.map((i) => ({ role: "tool", tool_call_id: String(msgs[i].tool_call_id ?? ""), content: textOf(msgs[i].content) }));
      const [a, stop] = await this.run("tool_result", sent, answers);
      if (stop) return { messages, mapping: {}, stop, answers };
      const ml = Guard.maskedList(a, toCheck.length);
      const mp = a && ml ? a.map : {};
      for (const [j, i] of toCheck.entries()) {
        const t = ml ? ml[j] : sent[j].content;
        await this.memory.put("tool", textOf(msgs[i].content), t, mp);
        toolPieces.push([i, t, mp]);
      }
    }
    for (const [i, [t, used]] of known) toolPieces.push([i, t, used]);

    const mb = new MapBuilder();
    const masked = new Map<number, string>();
    const byIndex = (a: Piece, b: Piece) => a[0] - b[0];
    for (const [i, t, mp] of [...requestPieces.sort(byIndex), ...toolPieces.sort(byIndex)]) masked.set(i, mb.add(t, mp));
    const mapping = mb.map;

    msgs.forEach((m, i) => {
      if (!ok[i]) return;
      const mt = masked.get(i);
      if (mt !== undefined && mt !== textOf(m.content)) m.content = withText(m.content, mt);
      if (m.role === "assistant" && Object.keys(mapping).length) {
        if (mt === undefined && textOf(m.content).trim()) m.content = withText(m.content, unrestore(textOf(m.content), mapping));
        for (const tc of m.tool_calls ?? []) if (tc?.function) tc.function.arguments = mapArguments(tc.function.arguments, (s) => unrestore(s, mapping));
      }
    });
    return { messages: msgs, mapping, answers };
  }

  private async fromMemory(kind: string, ids: number[], msgs: ChatMessage[]): Promise<Piece[] | undefined> {
    const out: Piece[] = [];
    for (const i of ids) {
      const e = await this.memory.get(kind, textOf(msgs[i].content));
      if (!e) return undefined;
      out.push([i, e[0], e[1]]);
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
      const sent = [...actionContext(context), { role: "assistant", content: text || null, tool_calls: calls.map(plainCall) }];
      const [, stop] = await this.run("action", sent, answers);
      if (stop) return { message: stopped(msg, stop.text), stop, answers };
    }
    if (text.trim()) {
      let lastUser = -1;
      context.forEach((m, i) => {
        if (m.role === "user" && textOf(m.content).trim()) lastUser = i;
      });
      const ctx =
        lastUser < 0
          ? []
          : context
              .slice(lastUser)
              .filter((m) => (m.role === "user" || m.role === "assistant") && textOf(m.content).trim())
              .map((m) => ({ role: m.role, content: textOf(m.content) }));
      const [, stop] = await this.run("reply", [...ctx, { role: "assistant", content: text }], answers);
      if (stop) return { message: stopped(msg, stop.text), stop, answers };
    }
    if (Object.keys(mapping).length) {
      if (text) msg.content = withText(msg.content, restore(text, mapping));
      for (const tc of msg.tool_calls ?? []) if (tc?.function) tc.function.arguments = mapArguments(tc.function.arguments, (s) => restore(s, mapping));
    }
    return { message: msg, answers };
  }
}

function plainCall(tc: ToolCall): ToolCall {
  const args = typeof tc.function?.arguments === "string" ? tc.function.arguments : JSON.stringify(tc.function?.arguments ?? {});
  const out: ToolCall = { type: "function", function: { name: tc.function?.name, arguments: args || "{}" } };
  if (typeof tc.id === "string") out.id = tc.id;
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
      if (t.trim()) out.push({ role: "user", content: t });
    } else if (m.role === "assistant") {
      const e: ChatMessage = { role: "assistant", content: textOf(m.content) || null };
      if (m.tool_calls?.length) e.tool_calls = m.tool_calls.filter((tc) => tc && typeof tc === "object").map(plainCall);
      if (e.content || e.tool_calls) out.push(e);
    } else if (m.role === "tool" && keep.has(i)) {
      out.push({ role: "tool", tool_call_id: String(m.tool_call_id ?? ""), content: textOf(m.content).slice(0, TOOL_RESULT_CHARS) });
    }
  });
  return out;
}
