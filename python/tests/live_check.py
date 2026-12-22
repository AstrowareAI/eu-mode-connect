"""Live check: the proxy against the REAL EU Mode API, with the fake model from fakes.py (no model key needed).

    EU_MODE_API_KEY_FILE=~/.keys/eu-mode.key python3 tests/live_check.py

It confirms that the API accepts every shape the proxy sends, at all four stages, in both formats, and that masking reaches the model.
Prints stages and decisions only, never text or keys. Each run makes about 20 checks, one of them a long conversation of about 600,000 characters (billed as usual on the key).
"""
import json
import os
import sys
import threading
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from astroware_eu_mode.client import EuMode                      # noqa: E402
from astroware_eu_mode.guard import Guard, MaskMemory, Settings   # noqa: E402
from astroware_eu_mode.proxy import Proxy, serve                  # noqa: E402
import fakes                                                      # noqa: E402

key_file = os.path.expanduser(os.environ.get("EU_MODE_API_KEY_FILE", ""))
key = open(key_file).read().strip() if key_file else os.environ.get("EU_MODE_API_KEY", "")
if not key:
    sys.exit("set EU_MODE_API_KEY_FILE (or EU_MODE_API_KEY)")

model = fakes.ModelState()
m_srv, m_url = fakes.start(fakes.make_model_server(model))
guard = Guard(EuMode(api_key=key, base_url=os.environ.get("EU_MODE_URL")), Settings(on_escalate="allow"), MaskMemory())
p_srv = serve("127.0.0.1", 0, Proxy(guard, m_url + "/v1", m_url + "/v1"))
threading.Thread(target=p_srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{p_srv.server_address[1]}"
TOOLS = [{"type": "function", "function": {"name": "send_email", "parameters": {"type": "object", "properties": {"to": {"type": "string"}}}}}]
problems = []


def post(path, body, headers=None):
    h = {"Content-Type": "application/json", "Authorization": "Bearer not-a-real-model-key"}
    h.update(headers or {})
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers=h, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read()), r.headers.get("X-EU-Mode", ""), r.headers.get("X-EU-Mode-Stop", "")


def step(name, path, body, expect_stages, headers=None):
    resp, summary, stop = post(path, body, headers)
    stages = [s.split("=")[0] for s in summary.split("; ")]
    ok = stages == expect_stages and "no-answer" not in summary
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {summary}{'  STOP ' + stop if stop else ''}")
    if not ok:
        problems.append(name)
    return resp


# OpenAI shape: request with personal data, then a tool loop.
conv = [{"role": "user", "content": "Hi, I am Anna Schmidt (anna@example.com). Please email me the meeting notes."}]
r = step("openai request + action", "/v1/chat/completions", {"model": "m", "messages": conv, "tools": TOOLS}, ["request", "action"])
seen = json.dumps(model.bodies[-1])
masked_ok = "Anna Schmidt" not in seen and "anna@example.com" not in seen
print(f"{'PASS' if masked_ok else 'FAIL'}  the model saw placeholders only: {masked_ok}")
if not masked_ok:
    problems.append("masking")
msg = r["choices"][0]["message"]
if msg.get("tool_calls"):
    restored = json.loads(msg["tool_calls"][0]["function"]["arguments"]).get("to")
    print(f"{'PASS' if restored == 'anna@example.com' else 'FAIL'}  the tool call came back with the original address")
    if restored != "anna@example.com":
        problems.append("put-back")
    conv += [msg, {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": "Sent to anna@example.com. Bob Jones was copied."}]
    step("openai tool result + reply", "/v1/chat/completions", {"model": "m", "messages": conv, "tools": TOOLS}, ["tool_result", "reply"])
    conv += [{"role": "assistant", "content": "Done."}, {"role": "user", "content": "Thanks. What is the capital of France?"}]
    step("openai next request (older tool result from memory)", "/v1/chat/completions", {"model": "m", "messages": conv}, ["request", "reply"])
    # Tool results are masked only when the key's tool-result privacy setting is on (the API's default is off).
    tool_masked = "Bob Jones" not in json.dumps(model.bodies[-1])
    print(f"{'PASS' if tool_masked else 'INFO'}  the older tool result stayed masked: {tool_masked}"
          f"{'' if tool_masked else ' (expected only when the key masks tool results; the default is off)'}")

# Streamed OpenAI call.
req = urllib.request.Request(url + "/v1/chat/completions", method="POST", headers={"Content-Type": "application/json"},
                             data=json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "Hello there"}]}).encode())
with urllib.request.urlopen(req, timeout=300) as r2:
    body = r2.read().decode()
print(f"{'PASS' if body.rstrip().endswith('data: [DONE]') else 'FAIL'}  openai stream: {r2.headers.get('X-EU-Mode')}")

# Anthropic shape: blocks, tool_use, tool_result.
ah = {"x-api-key": "not-a-real-model-key", "anthropic-version": "2023-06-01"}
aconv = [{"role": "user", "content": [{"type": "text", "text": "Please email anna@example.com the agenda."}]}]
ar = step("anthropic request + action + reply", "/v1/messages", {"model": "c", "max_tokens": 50, "messages": aconv,
                                                               "tools": [{"name": "send_email", "input_schema": {"type": "object"}}]},
          ["request", "action", "reply"], ah)
aconv += [{"role": "assistant", "content": ar["content"]},
          {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sent. Bob Jones replied."}]}]
step("anthropic tool result + reply", "/v1/messages", {"model": "c", "max_tokens": 50, "messages": aconv}, ["tool_result", "reply"], ah)

# Tool call arguments that are not a JSON object: the check gets them wrapped ({"raw": ...}, {"arguments": ...}, {}), and must accept that.
step("malformed tool arguments", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "bad args please"}]},
     ["request", "action"])

# A long conversation the proxy has never seen (about 600,000 characters): every check must fit the API's 400,000 limit.
long_conv = []
for n in range(15):
    long_conv += [{"role": "user", "content": f"Part {n} of my notes. " + "The weather was fine and the meeting ran long. " * 850},
                  {"role": "assistant", "content": f"Noted part {n}."}]
long_conv.append({"role": "user", "content": "Thanks. Please summarise in one line."})
lr, ls, lstop = post("/v1/chat/completions", {"model": "m", "messages": long_conv})
lok = "no-answer" not in ls and not lstop and set(s.split("=")[0] for s in ls.split("; ")) <= {"request", "reply"}
print(f"{'PASS' if lok else 'FAIL'}  long conversation ({sum(len(m['content']) for m in long_conv):,} characters): {ls.count('request=')} request checks, "
      f"{ls.count('reply=')} reply checks{'  STOP ' + lstop if lstop else ''}")
if not lok:
    problems.append("long conversation")

p_srv.shutdown()
m_srv.shutdown()
print("\nRESULT:", "all passed" if not problems else f"{len(problems)} failed: {', '.join(problems)}")
sys.exit(1 if problems else 0)
