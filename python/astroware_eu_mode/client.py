"""The EU Mode check API, as a small client. Standard library only.

One call per check: send the messages to check, get back one decision (allow, mask, escalate, block) and each check's answer.
The caller's model key never comes here: this client only talks to the EU Mode API, with the EU Mode key.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

DEFAULT_URL = "https://api.astroware.ai/v1"
DEFAULT_MODEL = "eu-mode"
USER_AGENT = "eu-mode-connect/0.1"
DECISIONS = ("allow", "mask", "escalate", "block")
RETRY_STATUS = (429, 502, 503, 504)     # busy or rate-limited: tried again after a short wait
RETRY_WAITS = (1.0, 3.0)
SEVERITY = {"allow": 0, "mask": 1, "escalate": 2, "block": 3}


class CheckError(Exception):
    """The check did not give an answer: network failure, timeout, or an error status from the API. Never carries message text."""

    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


@dataclass
class Answer:
    """One check's answer, as the API sent it (choices[0].message.content parsed)."""
    decision: str
    checked: str
    mode: str | None = None
    would_decide: str | None = None
    checks: list = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    def check(self, name: str) -> dict | None:
        return next((c for c in self.checks if isinstance(c, dict) and c.get("check") == name), None)

    @property
    def masked_messages(self) -> list | None:
        p = self.check("privacy")
        m = p.get("masked_messages") if p else None
        return m if isinstance(m, list) else None

    @property
    def map(self) -> dict:
        p = self.check("privacy")
        m = p.get("map") if p else None
        return m if isinstance(m, dict) else {}

    @property
    def decided_by(self) -> list[str]:
        """The checks whose answer set the decision (a check that could not answer counts as escalate, as on the API)."""
        if self.decision in ("allow", "mask"):
            return []
        out = []
        for c in self.checks:
            if not isinstance(c, dict):
                continue
            d = "escalate" if c.get("decision") == "unavailable" else c.get("decision")
            if d == self.decision and isinstance(c.get("check"), str):
                out.append(c["check"])
        return out


class EuMode:
    """Client for the EU Mode check API (`model: eu-mode` on api.astroware.ai)."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str | None = None, timeout: float = 120.0,
                 extra: dict | None = None, retry_waits: tuple = RETRY_WAITS):
        self.api_key = api_key or os.environ.get("EU_MODE_API_KEY") or os.environ.get("HALOGUARD_API_KEY") or ""
        if not self.api_key:
            raise ValueError("no EU Mode key: set EU_MODE_API_KEY (or HALOGUARD_API_KEY)")
        self.url = (base_url or os.environ.get("EU_MODE_URL") or DEFAULT_URL).rstrip("/") + "/chat/completions"
        self.model = model or os.environ.get("EU_MODE_MODEL") or DEFAULT_MODEL
        self.timeout = timeout
        self.extra = dict(extra or {})          # e.g. workflow variables; merged into every check's body
        self.retry_waits = tuple(retry_waits)

    def check(self, messages: list[dict]) -> Answer:
        body = json.dumps({**self.extra, "model": self.model, "messages": messages, "stream": False}).encode()
        for attempt in range(len(self.retry_waits) + 1):
            try:
                data = self._post(body)
                break
            except CheckError as e:
                if e.status not in RETRY_STATUS or attempt == len(self.retry_waits):
                    raise
                time.sleep(min(e.retry_after, 20.0) if e.retry_after else self.retry_waits[attempt])
        try:
            content = json.loads(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError):
            raise CheckError("EU Mode's answer had no decision") from None
        decision = content.get("decision")
        if decision not in DECISIONS:
            raise CheckError("EU Mode's answer had no decision")
        return Answer(decision=decision, checked=str(content.get("checked") or ""), mode=content.get("mode"),
                      would_decide=content.get("would_decide"), checks=content.get("checks") or [], raw=content)

    def _post(self, body: bytes) -> dict:
        req = urllib.request.Request(self.url, data=body, method="POST", headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "Accept": "application/json", "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg, wait = _error_text(e), _retry_after(e)
            e.close()
            raise CheckError(f"EU Mode answered {e.code}: {msg}", e.code, wait) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise CheckError(f"EU Mode did not answer ({type(e).__name__})") from None
        except ValueError:
            raise CheckError("EU Mode's answer was not JSON") from None


def _retry_after(e: urllib.error.HTTPError) -> float | None:
    try:
        v = float(e.headers.get("Retry-After") or "")
        return v if v >= 0 else None
    except ValueError:
        return None


def _error_text(e: urllib.error.HTTPError) -> str:
    try:
        d = json.loads(e.read() or b"{}")
        msg = d.get("error", {}).get("message") if isinstance(d.get("error"), dict) else d.get("error")
        return str(msg or e.reason)[:200]
    except Exception:                       # noqa: BLE001  the status is what matters
        return str(e.reason)[:200]
