"""Shared helpers for the Armenian study: config, .env, JSONL IO, cached API client.

Every API call is cached on disk as <sha256 of request>.json, so re-running a script
never pays for the same call twice (same idea as src/judge/run_judges.py).
Base URLs and key names come from configs/armenian.yaml (providers), keys from .env.
Every run of an API script appends one line to logs/armenian_runs.jsonl: date, git commit,
model IDs, new/cached calls, tokens and wall-clock time.
"""
import datetime as dt
import subprocess
import sys
import threading
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "armenian.yaml"
DATA_DIR = ROOT / "data" / "armenian"
RESULTS_DIR = ROOT / "results" / "armenian"
PLOTS_DIR = ROOT / "results" / "plots"
CACHE_DIR = ROOT / "logs" / "armenian_cache"
PROMPTS_DIR = ROOT / "prompts"

RUN_LOG = ROOT / "logs" / "armenian_runs.jsonl"


def now_utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def provider_endpoint(provider, cfg=None):
    """(chat completions URL, API key env var name) for a provider in the config."""
    p = (cfg or load_config())["providers"][provider]
    base = os.getenv(f"{provider.upper()}_BASE_URL") or p["base_url"]
    return base.rstrip("/") + "/chat/completions", p["api_key_env"]


def load_env(path=ROOT / ".env"):
    """Minimal .env reader (KEY=value lines). Does not override variables already set."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_config():
    return yaml.safe_load(CONFIG_PATH.read_text())


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def fill(template, **values):
    for k, v in values.items():
        template = template.replace("{{" + k + "}}", v)
    if "{{" in template:
        raise ValueError("Unreplaced placeholder in prompt")
    return template


class Budget:
    """Caps the number of NEW (uncached) API calls in one run and counts their cost."""

    def __init__(self, max_new_calls):
        self.left = max_new_calls
        self.used = 0
        self.cached = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.api_latency_s = 0.0
        self.lock = threading.Lock()  # judge.py sends calls from several threads


def _git_commit():
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class RunLog:
    """Context manager: records one experiment run (date, models, calls, tokens, wall-clock)."""

    def __init__(self, script, models, budget, execute):
        self.row = {"script": script, "started_at": now_utc(), "git_commit": _git_commit(),
                    "argv": sys.argv[1:], "execute": execute, "models": models}
        self.budget = budget

    def __enter__(self):
        self.t0 = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb):
        b = self.budget
        self.row.update({
            "finished_at": now_utc(), "wall_clock_s": round(time.monotonic() - self.t0, 2),
            "new_calls": b.used, "cached_calls": b.cached,
            "new_prompt_tokens": b.prompt_tokens, "new_completion_tokens": b.completion_tokens,
            "api_latency_s": round(b.api_latency_s, 2),
            "status": "ok" if exc_type is None else exc_type.__name__,
        })
        if self.row["execute"] or b.cached:
            append_jsonl(RUN_LOG, self.row)
        print(f"Run: {b.used} new calls, {b.cached} cached, {b.prompt_tokens}+{b.completion_tokens} new tokens, "
              f"{self.row['wall_clock_s']} s wall-clock (logged to {RUN_LOG.relative_to(ROOT)})")
        return False


class BudgetExhausted(Exception):
    pass


class ApiError(Exception):
    """A call still failed after all retries; scripts skip that item and go on (re-run to retry it)."""


def usage_tokens(response):
    """(prompt_tokens, completion_tokens). Google AI Studio leaves Gemma's thought tokens out of
    completion_tokens but counts them in total_tokens, so completion = total - prompt when larger."""
    u = response.get("usage") or {}
    pt, ct, tot = u.get("prompt_tokens"), u.get("completion_tokens"), u.get("total_tokens")
    if pt is not None and tot is not None and tot - pt > (ct or 0):
        ct = tot - pt
    return pt, ct


def _post(url, key, payload, timeout):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def cached_chat(provider, model_id, prompt, gen, budget, execute, extra=None):
    """Return {"content", "prompt_tokens", "completion_tokens", "latency_s", "called_at", "cached",
    "request_hash"}.

    Without execute=True only cached answers are returned; uncached ones return None.
    `extra` holds model-specific payload fields from the config (e.g. turning reasoning off).
    """
    url, key_name = provider_endpoint(provider)
    payload = {
        "model": model_id,
        "temperature": gen.get("temperature", 0),
        "max_tokens": gen.get("max_tokens", 512),
        "messages": [{"role": "user", "content": prompt}],
        **(extra or {}),
    }
    digest = hashlib.sha256(
        json.dumps({"provider": provider, "url": url, "payload": payload}, sort_keys=True).encode()
    ).hexdigest()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{digest}.json"

    if cache_file.exists():
        raw = json.loads(cache_file.read_text())
        with budget.lock:
            budget.cached += 1
        was_cached = True
    else:
        if not execute:
            return None
        if model_id.startswith("TODO"):
            raise SystemExit(f"Pin the model ID in {CONFIG_PATH} first (found {model_id})")
        with budget.lock:  # reserve one call of the budget
            if budget.left <= 0:
                raise BudgetExhausted
            budget.left -= 1
        key = os.getenv(key_name)
        if not key:
            raise SystemExit(f"Missing {key_name} in .env; no API calls made")
        retries = gen.get("retries", 5)
        for attempt in range(retries + 1):
            start = time.monotonic()
            try:
                response = _post(url, key, payload, gen.get("timeout_s", 120))
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                    wait = min(60, 2 ** attempt) + random.random()
                    print(f"  HTTP {exc.code}, retrying in {wait:.1f}s")
                    time.sleep(wait)
                    continue
                body = exc.read().decode("utf-8", "replace")[:300]
                raise ApiError(f"{provider} HTTP {exc.code}: {body[:150]}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < retries:
                    time.sleep(min(60, 2 ** attempt) + random.random())
                    continue
                raise ApiError(f"Network error: {exc}") from exc
        raw = {"response": response, "latency_s": time.monotonic() - start, "called_at": now_utc()}
        cache_file.write_text(json.dumps(raw, ensure_ascii=False))
        pt, ct = usage_tokens(response)
        with budget.lock:
            budget.used += 1
            budget.prompt_tokens += pt or 0
            budget.completion_tokens += ct or 0
            budget.api_latency_s += raw["latency_s"]
        was_cached = False
        time.sleep(gen.get("sleep_between_s", 0))

    resp = raw["response"]
    pt, ct = usage_tokens(resp)
    content = resp["choices"][0]["message"].get("content") or ""
    return {
        "content": content,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "latency_s": raw["latency_s"],
        "called_at": raw.get("called_at"),
        "finish_reason": resp["choices"][0].get("finish_reason"),
        "cached": was_cached,
        "request_hash": digest,
    }
