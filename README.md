# EU Mode connectors

Check every step of an AI agent with [EU Mode](https://astroware.ai): the EU AI Act check, personal data masking, prompt injection in tool results, and risky tool calls. Your model key stays with you.

```
 agent --> EU Mode Local (on your machine) --(text to check)--> EU Mode API
                 |
                 +--(masked conversation, your own model key)--> your model provider
```

This repository holds:

| Part | What it is | Status |
|---|---|---|
| `python/` | EU Mode Local, a proxy you run next to your agent, and the Python core it is built on | slice 1 |
| `typescript/` | The same core for JavaScript and TypeScript agents | slice 1 |
| `python/astroware_eu_mode/hooks.py`, `hooks/`, `.claude-plugin/` | EU Mode for coding agents: tool hooks for Claude Code (also a plugin), Codex, Grok Build, GitHub Copilot and Gemini CLI | slice 2 |

No dependencies: the Python part uses the standard library only; the TypeScript part uses the platform's `fetch`.

## EU Mode Local (the proxy)

Install it from GitHub, run it, then point your agent's model address at it. Nothing else changes in your code.

```bash
pip install "git+https://github.com/AstrowareAI/eu-mode-connect#subdirectory=python"
export EU_MODE_API_KEY=...        # your EU Mode key from the console
eu-mode-local
```

From a clone of this repository, `cd python && python3 -m astroware_eu_mode` does the same.

It listens on `http://127.0.0.1:8787`.

| Your agent uses | Set |
|---|---|
| The OpenAI SDK, or any framework with an OpenAI-compatible model setting | `base_url="http://127.0.0.1:8787/v1"` |
| Claude Code, the Claude Agent SDK, or the Anthropic SDK | `ANTHROPIC_BASE_URL=http://127.0.0.1:8787` |
| Another OpenAI-compatible provider | start the proxy with `--openai-upstream https://your-provider/v1` |

Your agent keeps sending its own model key. The proxy passes it to your model provider and never to Astroware.

### What it checks

| When | Check | If it finds something |
|---|---|---|
| A person's message goes in | AI Act, input guard, personal data, your Custom Policies | personal data is replaced with placeholders such as `[PERSON_1]` before your model reads it |
| A tool returns a result | input guard (instructions hidden in the result); personal data when the key masks tool results (off by default, set in the console) | the step is stopped, or the result is masked the same way |
| The model asks to run a tool | Auto Mode | the call is stopped before your agent runs it |
| The model answers | AI Act, output guard, your Custom Policies | the answer is replaced by a short notice |

When the model's answer or tool call uses placeholders, the proxy puts the originals back before your agent sees it.

Each decision from EU Mode:

| Decision | What the proxy does |
|---|---|
| allow | carries on |
| mask | sends the masked text to your model, puts the originals back in its answer |
| escalate | stops the step, because agent frameworks have no "hold for a person" (change with `--on-escalate allow`) |
| block | stops the step and says which check stopped it |

A stopped step comes back as a normal answer from the model, so your agent shows the notice and carries on. The response header `X-EU-Mode` lists each check and its decision; `X-EU-Mode-Stop` says which step stopped and why.

Shadow mode, enforce mode and which checks run are set per key in the console. The proxy follows what EU Mode answers; no setting in the proxy changes that.

### Settings

| Flag | Environment | Default |
|---|---|---|
| `--port` | `EU_MODE_LOCAL_PORT` | `8787` |
| `--host` | `EU_MODE_LOCAL_HOST` | `127.0.0.1` |
| `--openai-upstream` | `EU_MODE_OPENAI_UPSTREAM` | `https://api.openai.com/v1` |
| `--anthropic-upstream` | `EU_MODE_ANTHROPIC_UPSTREAM` | `https://api.anthropic.com/v1` |
| `--on-escalate block\|allow` | `EU_MODE_ON_ESCALATE` | `block` |
| `--on-error block\|allow` (a step could not be checked) | `EU_MODE_ON_ERROR` | `block` |

### Good to know

- Only chat calls are checked: `POST /v1/chat/completions` and `POST /v1/messages`. Every other call (model lists, token counts, embeddings) goes to your provider unchanged.
- A streamed call is answered as a stream, but the model's answer is fetched whole first, so it is checked before anyone sees it. Text arrives in one piece.
- Your system prompt is not checked or masked. Images and files are not checked.
- How each message was masked is kept in the proxy's memory, so later steps of the same agent loop reuse the same placeholders without a new check. Nothing is written to disk. The log carries stages, decisions and check names, never text.
- Long conversations are checked in parts: one check carries at most 120,000 characters. A person's new message is checked with as much recent conversation as fits; older messages keep the masking they got when they were new. The first call of a long conversation the proxy has not seen before checks the older messages too, in parts.
- More than 20 tool calls in one answer are checked 20 at a time. Very long strings inside tool call arguments are shortened for the check only; the call itself goes on as the model wrote it.
- If the model writes tool call arguments that are not a JSON object, the check still reads them (wrapped as `{"raw": ...}`), and the call goes on to your agent unchanged.
- Text a person types that looks like a placeholder, such as `[PERSON_1]`, gets an invisible mark on the way to the model and comes back exactly as typed.
- If EU Mode is busy or your key's rate limit is reached, a check is tried again twice after a short wait before the step is held.
- Each check is billed on your EU Mode key as usual (input tokens).

## EU Mode for coding agents (hooks)

Before a coding agent runs a tool, Auto Mode checks the call. After the tool runs, the input guard checks what came back for instructions hidden in it.

| When | Check | If it finds something |
|---|---|---|
| The agent is about to run a tool | Auto Mode, which reads the call with the person's last prompts and the session's last tool calls and results | the call is stopped and the agent is told why |
| A tool returned a result | input guard | the result is withheld and the agent reads a short notice instead (see the table below for each agent) |

When EU Mode allows a call, the hook stays silent: the agent's own permission prompts work exactly as before. The hook never approves a call on the agent's behalf.

Your EU Mode key: `export EU_MODE_API_KEY=...` where the agent runs, or put the key alone in `~/.eu-mode/key`.

### Claude Code

Try it for one session, from a copy of this repository:

```bash
git clone https://github.com/AstrowareAI/eu-mode-connect
claude --plugin-dir eu-mode-connect
```

For every session, install the package and paste its settings into `~/.claude/settings.json` (or `.claude/settings.json` for one project):

```bash
pip install "git+https://github.com/AstrowareAI/eu-mode-connect#subdirectory=python"
eu-mode-hook config claude-code
```

### Other agents

`eu-mode-hook config <agent>` prints the settings and says which file they go in. Agents: `codex`, `grok-build` (was Cursor), `copilot`, `gemini`.

| Agent | Stops a tool call | Hands a held call to the person | Withholds a flagged result | If the hook cannot start at all | Status |
|---|---|---|---|---|---|
| Claude Code | yes | yes, with `EU_MODE_ON_ESCALATE=ask` | yes | the call is held (`onFailure: block` in the settings) | tested with Claude Code |
| Codex | yes | no, it stops the call | yes | the call runs | built to Codex's hook docs, not yet tested with Codex |
| Grok Build (was Cursor) | yes | no, it stops the call | no: a warning goes next to the result | the call is held (`failClosed` in the settings) | built to the docs, not yet tested |
| GitHub Copilot | yes | yes, in the interactive CLI | yes | the call is held | built to the docs, not yet tested |
| Gemini CLI | yes | no, it stops the call | yes | the call runs | built to the docs, not yet tested |

"Cannot start at all" means Python or the hook file is missing. Once the hook runs, it always answers in time by itself (see `EU_MODE_HOOK_BUDGET`) and holds what it could not check, on every agent.

### Hook settings

| Environment | Default | What it does |
|---|---|---|
| `EU_MODE_ON_ESCALATE` | `block` | a held call: `block` stops it, `ask` hands it to the person where the agent can, `allow` lets it run |
| `EU_MODE_ON_ERROR` | `block` | a call or result that could not be checked: `block` holds it, `allow` lets it through |
| `EU_MODE_HOOK_STATE` | `~/.eu-mode/hooks` | where the hook keeps each session's context; `off` keeps nothing |
| `EU_MODE_HOOK_TIMEOUT` | `20` | seconds to wait for one check |
| `EU_MODE_HOOK_BUDGET` | `60` | seconds for the whole hook call; what is not checked by then is held. Keep it below the timeout in the agent's settings (90 in the printed settings), because past that some agents let the call run |
| `EU_MODE_API_KEY_FILE` | `~/.eu-mode/key` | a file holding the key, read when `EU_MODE_API_KEY` is not set |

### Good to know

- In shadow mode EU Mode allows every call and result it could check, so the hooks stay silent. The console's shadow report shows what would have been stopped.
- To judge a call, Auto Mode needs to know what the person asked. The hook keeps the person's last 3 prompts and the session's last 12 tool calls with their results (cut to 8,000 characters each) in plain text in `~/.eu-mode/hooks`, readable only by you, deleted after 24 hours. That includes anything a tool printed, such as a secret read from a file. The agent's own history already holds the same text. With `EU_MODE_HOOK_STATE=off` nothing is kept, and each call is judged without the person's words.
- Each agent session gets its own file. An agent that sends no session id gets one file per conversation transcript or project folder, and one shared file if it sends neither.
- Hooks cannot change the prompt the model reads, so personal data masking needs EU Mode Local (the proxy above). In the hooks, a result EU Mode would mask passes unchanged, and a privacy check that could not run stops nothing. If your key is set to hold on personal data, the hooks hold.
- A long tool result is checked in parts, 4 at a time. A result too long to check within the budget is withheld, never let through unchecked. Checks still running when the budget ends may still be billed.
- A typo in the agent or event name in your settings holds every call, with the reason, instead of letting calls run unchecked.
- Python 3.10 or later. Each check is billed on your EU Mode key as usual (input tokens).

## The core, in your own code

Python:

```python
from astroware_eu_mode import EuMode, Guard

guard = Guard(EuMode())                      # reads EU_MODE_API_KEY
prepared = guard.prepare(messages)           # OpenAI-shaped messages
if prepared.stop:
    show(prepared.stop.text)
else:
    answer = call_your_model(prepared.messages)
    finished = guard.finish(prepared, answer)   # the model's message
    show(finished.message)                   # originals put back, or the stop notice
```

TypeScript (the npm package comes later; until then, build it from a clone and install the folder):

```bash
git clone https://github.com/AstrowareAI/eu-mode-connect
cd eu-mode-connect/typescript && npm install && npm run build
cd your-project && npm install /path/to/eu-mode-connect/typescript
```

```ts
import { EuMode, Guard } from "@astroware/eu-mode";

const guard = new Guard(new EuMode());
const prepared = await guard.prepare(messages);
const finished = prepared.stop ? null : await guard.finish(prepared, await callYourModel(prepared.messages));
```

## Tests

```bash
cd python && python3 -m unittest tests.test_proxy tests.test_hooks
cd typescript && npm install && npm test
```

`python/tests/live_check.py` runs the proxy against the real EU Mode API with a fake model, so no model key is needed.

## Licence

Apache-2.0
