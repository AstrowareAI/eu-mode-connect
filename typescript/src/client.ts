/**
 * The EU Mode check API, as a small client. No dependencies (uses the platform's fetch).
 *
 * One call per check: send the messages to check, get back one decision (allow, mask, escalate, block) and each check's answer.
 * The caller's model key never comes here: this client only talks to the EU Mode API, with the EU Mode key.
 */

export const DEFAULT_URL = "https://api.astroware.ai/v1";
export const DEFAULT_MODEL = "eu-mode";
export type Decision = "allow" | "mask" | "escalate" | "block";
const DECISIONS: Decision[] = ["allow", "mask", "escalate", "block"];
const RETRY_STATUS = [429, 502, 503, 504]; // busy or rate-limited: tried again after a short wait
const RETRY_WAITS_MS = [1000, 3000];

export interface ChatMessage {
  role: string;
  content?: unknown;
  tool_calls?: ToolCall[];
  tool_call_id?: string;
  [k: string]: unknown;
}
export interface ToolCall {
  id?: string;
  type?: string;
  function: { name: string; arguments: string | Record<string, unknown> };
  [k: string]: unknown;
}
export interface Check {
  check: string;
  decision: string;
  masked_messages?: { role: string; content: unknown }[];
  map?: Record<string, string>;
  [k: string]: unknown;
}

/** The check did not give an answer: network failure, timeout, or an error status. Never carries message text. */
export class CheckError extends Error {
  constructor(message: string, readonly status?: number, readonly retryAfterMs?: number) {
    super(message);
    this.name = "CheckError";
  }
}

export class Answer {
  constructor(
    readonly decision: Decision,
    readonly checked: string,
    readonly checks: Check[],
    readonly mode?: string,
    readonly wouldDecide?: string,
    readonly raw: Record<string, unknown> = {},
  ) {}

  check(name: string): Check | undefined {
    return this.checks.find((c) => c && c.check === name);
  }

  get maskedMessages(): { role: string; content: unknown }[] | undefined {
    const m = this.check("privacy")?.masked_messages;
    return Array.isArray(m) ? m : undefined;
  }

  get map(): Record<string, string> {
    const m = this.check("privacy")?.map;
    return m && typeof m === "object" ? m : {};
  }

  /** The checks whose answer set the decision (a check that could not answer counts as escalate, as on the API). */
  get decidedBy(): string[] {
    if (this.decision === "allow" || this.decision === "mask") return [];
    return this.checks
      .filter((c) => c && (c.decision === "unavailable" ? "escalate" : c.decision) === this.decision && typeof c.check === "string")
      .map((c) => c.check);
  }
}

export interface EuModeOptions {
  apiKey?: string;
  baseUrl?: string;
  model?: string;
  timeoutMs?: number;
  /** Merged into every check's body, e.g. workflow variables. */
  extra?: Record<string, unknown>;
  fetch?: typeof fetch;
  /** Waits before each retry of a busy or rate-limited answer. */
  retryWaitsMs?: number[];
}

function env(name: string): string | undefined {
  const p = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  return p?.env?.[name];
}

export class EuMode {
  readonly url: string;
  readonly model: string;
  private readonly apiKey: string;
  private readonly timeoutMs: number;
  private readonly extra: Record<string, unknown>;
  private readonly doFetch: typeof fetch;
  private readonly retryWaitsMs: number[];

  constructor(opts: EuModeOptions = {}) {
    this.apiKey = opts.apiKey ?? env("EU_MODE_API_KEY") ?? env("HALOGUARD_API_KEY") ?? "";
    if (!this.apiKey) throw new Error("no EU Mode key: set EU_MODE_API_KEY (or pass apiKey)");
    this.url = (opts.baseUrl ?? env("EU_MODE_URL") ?? DEFAULT_URL).replace(/\/+$/, "") + "/chat/completions";
    this.model = opts.model ?? env("EU_MODE_MODEL") ?? DEFAULT_MODEL;
    this.timeoutMs = opts.timeoutMs ?? 120_000;
    this.extra = { ...(opts.extra ?? {}) };
    this.doFetch = opts.fetch ?? fetch;
    this.retryWaitsMs = opts.retryWaitsMs ?? RETRY_WAITS_MS;
  }

  async check(messages: ChatMessage[]): Promise<Answer> {
    const body = JSON.stringify({ ...this.extra, model: this.model, messages, stream: false });
    for (let attempt = 0; ; attempt++) {
      try {
        return await this.once(body);
      } catch (e) {
        if (!(e instanceof CheckError) || !RETRY_STATUS.includes(e.status ?? 0) || attempt >= this.retryWaitsMs.length) throw e;
        const wait = e.retryAfterMs !== undefined ? Math.min(e.retryAfterMs, 20_000) : this.retryWaitsMs[attempt];
        await new Promise((r) => setTimeout(r, wait));
      }
    }
  }

  private async once(body: string): Promise<Answer> {
    let res: Response;
    try {
      res = await this.doFetch(this.url, {
        method: "POST",
        headers: { Authorization: `Bearer ${this.apiKey}`, "Content-Type": "application/json", Accept: "application/json" },
        body,
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (e) {
      throw new CheckError(`EU Mode did not answer (${(e as Error)?.name ?? "error"})`);
    }
    if (!res.ok) {
      let msg = res.statusText;
      try {
        const d = (await res.json()) as { error?: { message?: string } | string };
        msg = (typeof d.error === "string" ? d.error : d.error?.message) ?? msg;
      } catch {
        /* the status is what matters */
      }
      const ra = Number(res.headers.get("Retry-After"));
      throw new CheckError(`EU Mode answered ${res.status}: ${String(msg).slice(0, 200)}`, res.status, Number.isFinite(ra) && ra >= 0 && res.headers.get("Retry-After") ? ra * 1000 : undefined);
    }
    let content: Record<string, unknown>;
    try {
      const data = (await res.json()) as { choices: { message: { content: string } }[] };
      content = JSON.parse(data.choices[0].message.content);
    } catch {
      throw new CheckError("EU Mode's answer had no decision");
    }
    const decision = content.decision as Decision;
    if (!DECISIONS.includes(decision)) throw new CheckError("EU Mode's answer had no decision");
    return new Answer(
      decision,
      String(content.checked ?? ""),
      Array.isArray(content.checks) ? (content.checks as Check[]) : [],
      content.mode as string | undefined,
      content.would_decide as string | undefined,
      content,
    );
  }
}
