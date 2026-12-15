"""A local model (Ollama) for the abstract-scoring step only.

    client = HybridClient()            # Claude Code for everything, except...
    model  = "ollama:gemma4"           # ...a request whose model starts with "ollama:" goes to Ollama

Scoring abstracts is the high-volume step: thousands of short reads that only rank papers for Claude to read
next. That is the step worth running for free on this Mac. Reading papers in full, writing the strategy code and
every test verdict stay with Claude and the Python test battery, so a weaker local score can only change which
papers get read first; it can never make a result look better than it is.

Every score the local model writes is tagged in triage_note as "[local:<model>] ..." so it can be told apart
from a Claude score and re-scored later (compare_triage.py measures how well the two agree).
"""
import json
import os
import urllib.error
import urllib.request

from .extract import ClaudeCodeCLI

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA


def ollama_models(timeout: float = 5) -> list[str]:
    """Models pulled on this Mac, or [] if Ollama is not running."""
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"{OLLAMA}/api/tags", timeout=timeout) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except (OSError, ValueError, urllib.error.URLError):
        return []


def pick_model(prefer: str = "gemma4") -> str | None:
    """The preferred family if it is pulled (largest tag name wins ties), else None."""
    names = ollama_models()
    if prefer in names:
        return prefer
    fam = sorted(n for n in names if n.split(":")[0] == prefer.split(":")[0])
    return fam[-1] if fam else None


class LocalModelError(RuntimeError):
    pass


NUM_CTX = int(os.environ.get("EDGEHUNT_LOCAL_CTX", "8192"))     # 5 abstracts fit; bigger windows swap on a laptop


def ollama_ask(model: str, prompt: str, system: str | None, schema: dict | None, timeout: int = 600) -> dict:
    body = {"model": model, "stream": False, "format": schema or "json", "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": NUM_CTX},
            "messages": ([{"role": "system", "content": system}] if system else []) +
                        [{"role": "user", "content": prompt + "\n\nAnswer with JSON only, matching the schema."}]}
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # localhost: never via a proxy
    try:
        with opener.open(req, timeout=timeout) as r:
            out = json.load(r)
    except (OSError, urllib.error.URLError) as e:
        why = "too slow (no answer in %d s): try a smaller batch or a smaller model" % timeout if "timed out" in str(e) \
            else f"not reachable at {OLLAMA}: {e}"
        raise LocalModelError(f"Ollama {why}") from None
    text = (out.get("message") or {}).get("content", "")
    try:
        return json.loads(text)
    except ValueError:
        raise LocalModelError(f"{model} did not return JSON: {text[:200]}") from None


USAGE_LOG = "usage_log.csv"
USAGE_FIELDS = ["when", "market", "stage", "model", "input_tokens", "output_tokens", "cache_read", "cache_write",
                "cost_usd", "seconds", "ok"]


class HybridClient(ClaudeCodeCLI):
    """Claude Code for every request except those whose model starts with 'ollama:'.

    Subclasses ClaudeCodeCLI so edgehunt's call_claude() routes through ask() unchanged. Every Claude call is
    metered: the tokens and the notional cost that `claude -p` reports go to usage_log.csv, one row per call.
    On a Claude plan nothing is billed; the cost is the API price of the same call, which tracks how much of
    the plan's allowance a call uses. `spent` totals it for this run so night.py can stop at a budget."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.market = ""
        self.spent = 0.0
        self.calls = 0
        self.limit_hit = False

    def _log(self, row: dict):
        import csv
        from pathlib import Path
        new = not Path(USAGE_LOG).exists()
        with open(USAGE_LOG, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=USAGE_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)

    def _claude(self, prompt: str, model: str, system: str | None, schema: dict | None) -> dict:
        import datetime as dt
        import subprocess
        import tempfile
        import time
        from .extract import SCHEMA, SYSTEM
        alias = {"claude-sonnet-5-5": "sonnet", "claude-haiku-5-5": "haiku", "claude-opus-5-5": "opus"}.get(model, model)
        cmd = [self.exe, "-p", "--output-format", "json", "--json-schema", json.dumps(schema or SCHEMA),
               "--system-prompt", system or SYSTEM, "--model", alias, "--tools", "",
               "--strict-mcp-config", "--no-session-persistence"]
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}      # use the plan login
        props = set(((schema or SCHEMA).get("properties") or {}).keys())
        stage = "score" if "scores" in props else "code" if {"code", "source", "files"} & props else "read"
        t0 = time.time()
        with tempfile.TemporaryDirectory() as empty:
            try:
                r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout, cwd=empty, env=env)
            except FileNotFoundError:
                raise RuntimeError("Claude Code not found. Install it and run `claude` once to sign in.") from None
        try:
            out = json.loads(r.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"claude -p failed (exit {r.returncode}): {(r.stderr or r.stdout).strip()[:300]}") from None
        u = out.get("usage") or {}
        cost = float(out.get("total_cost_usd") or 0)
        ok = not out.get("is_error") and "structured_output" in out
        self.spent += cost
        self.calls += 1
        self._log({"when": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "market": self.market, "stage": stage,
                   "model": alias, "input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
                   "cache_read": u.get("cache_read_input_tokens", 0), "cache_write": u.get("cache_creation_input_tokens", 0),
                   "cost_usd": round(cost, 5), "seconds": round(time.time() - t0, 1), "ok": int(ok)})
        if not ok and "limit" in str(out.get("result", "")).lower():
            self.limit_hit = True              # reading swallows errors per paper; night.py checks this flag
        if not ok:
            raise RuntimeError(f"claude -p gave no structured answer: {str(out.get('result'))[:300]}")
        return out["structured_output"]

    def ask(self, prompt: str, model: str, system: str | None = None, schema: dict | None = None) -> dict:
        if not str(model).startswith("ollama:"):
            return self._claude(prompt, model, system, schema)
        name = model.split(":", 1)[1]
        out = ollama_ask(name, prompt, system, schema)
        if isinstance(out, dict) and isinstance(out.get("scores"), list):      # the triage answer shape
            for sc in out["scores"]:
                if isinstance(sc, dict):
                    sc["why"] = f"[local:{name}] " + str(sc.get("why", ""))[:300]
                    try:
                        sc["score"] = int(round(float(sc.get("score", 0))))
                        sc["id"] = int(sc.get("id"))
                    except (TypeError, ValueError):
                        sc["score"], sc["id"] = 0, -1
        return out
