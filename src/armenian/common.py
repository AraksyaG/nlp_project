"""Shared helpers for the Armenian study: config, .env, JSONL IO, cached API client.

Every API call is cached on disk as <sha256 of request>.json, so re-running a script
never pays for the same call twice (same idea as src/judge/run_judges.py).
"""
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

PROVIDERS = {
    "nvidia": ("https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}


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
    """Caps the number of NEW (uncached) API calls in one run."""

    def __init__(self, max_new_calls):
        self.left = max_new_calls
        self.used = 0
        self.cached = 0


class BudgetExhausted(Exception):
    pass


def _post(url, key, payload, timeout):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def cached_chat(provider, model_id, prompt, gen, budget, execute):
    """Return {"content", "prompt_tokens", "completion_tokens", "latency_s", "cached", "request_hash"}.

    Without execute=True only cached answers are returned; uncached ones return None.
    """
    url, key_name = PROVIDERS[provider]
    payload = {
        "model": model_id,
        "temperature": gen.get("temperature", 0),
        "max_tokens": gen.get("max_tokens", 512),
        "messages": [{"role": "user", "content": prompt}],
    }
    digest = hashlib.sha256(
        json.dumps({"provider": provider, "url": url, "payload": payload}, sort_keys=True).encode()
    ).hexdigest()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{digest}.json"

    if cache_file.exists():
        raw = json.loads(cache_file.read_text())
        budget.cached += 1
        was_cached = True
    else:
        if not execute:
            return None
        if model_id.startswith("TODO"):
            raise SystemExit(f"Pin the model ID in {CONFIG_PATH} first (found {model_id})")
        if budget.left <= 0:
            raise BudgetExhausted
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
                raise SystemExit(f"{provider} returned HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < retries:
                    time.sleep(min(60, 2 ** attempt))
                    continue
                raise SystemExit(f"Network error: {exc}") from exc
        raw = {"response": response, "latency_s": time.monotonic() - start}
        cache_file.write_text(json.dumps(raw, ensure_ascii=False))
        budget.left -= 1
        budget.used += 1
        was_cached = False
        time.sleep(gen.get("sleep_between_s", 0))

    resp = raw["response"]
    usage = resp.get("usage") or {}
    content = resp["choices"][0]["message"].get("content") or ""
    return {
        "content": content,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "latency_s": raw["latency_s"],
        "cached": was_cached,
        "request_hash": digest,
    }
