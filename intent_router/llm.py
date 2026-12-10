"""The expensive tier: an LLM behind any OpenAI-compatible endpoint (OpenRouter by default, or a local Ollama).

The LLM is not shown all 150 intents. It gets the cheap tier's top-K candidates plus "oos", so the prompt stays
small (cost) and the answer space is closed (an answer outside it is counted as invalid, never accepted).
The key is read from the environment variable you name; it is never written anywhere.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .data import OOS

SYSTEM = ("You route customer requests for a virtual assistant to exactly one intent. Reply with JSON only: "
          '{"intent": "<one of the options>"}. If none of the options fits the request, answer "oos".')


def messages(text: str, candidates: list) -> list:
    options = ", ".join([c for c in candidates if c != OOS] + [OOS])
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Request: {text}\nOptions: {options}"}]


def estimate_tokens(text: str, candidates: list) -> int:
    """Rough (4 characters per token) prompt size, used only for cost estimates before any call is made."""
    return sum(len(m["content"]) for m in messages(text, candidates)) // 4 + 8


def parse(reply: str, candidates: list) -> tuple:
    """(intent, valid). Anything that isn't one of the options is invalid, and invalid is scored as wrong."""
    m = re.search(r"\{.*?\}", reply or "", re.S)
    try:
        intent = json.loads(m.group(0)).get("intent", "") if m else ""
    except (json.JSONDecodeError, AttributeError):
        intent = ""
    intent = str(intent).strip().lower()
    allowed = set(candidates) | {OOS}
    return (intent, True) if intent in allowed else (intent, False)


@dataclass
class Reply:
    text: str
    in_tokens: int
    out_tokens: int


class OpenAICompatible:
    def __init__(self, model: str, base_url: str, api_key_env: str, timeout: float = 60):
        self.model, self.url, self.timeout = model, base_url.rstrip("/") + "/chat/completions", timeout
        self._headers = {"Content-Type": "application/json"}
        if api_key_env != "none":  # "none": a local server (Ollama) that needs no key
            key = os.environ.get(api_key_env)
            if not key:
                raise SystemExit(f"set {api_key_env} in your environment first")
            self._headers["Authorization"] = f"Bearer {key}"

    def chat(self, msgs: list) -> Reply:
        body = json.dumps({"model": self.model, "messages": msgs, "temperature": 0, "max_tokens": 40}).encode()
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url, body, self._headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    d = json.loads(r.read())
                u = d.get("usage") or {}
                return Reply(d["choices"][0]["message"].get("content") or "", int(u.get("prompt_tokens", 0)),
                             int(u.get("completion_tokens", 0)))
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503) or attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")


class Scripted:
    """For tests: answers from a function of the request text."""

    def __init__(self, answer):
        self.answer = answer

    def chat(self, msgs: list) -> Reply:
        text = msgs[-1]["content"].split("\n")[0].removeprefix("Request: ")
        return Reply(self.answer(text), 50, 5)


def classify(client, text: str, candidates: list, usd_in: float = 0.0, usd_out: float = 0.0) -> dict:
    start = time.perf_counter()
    r = client.chat(messages(text, candidates))
    intent, valid = parse(r.text, candidates)
    return {"intent": intent if valid else None, "valid": valid, "raw": r.text[:200],
            "in_tokens": r.in_tokens, "out_tokens": r.out_tokens,
            "usd": (r.in_tokens * usd_in + r.out_tokens * usd_out) / 1e6,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1)}
