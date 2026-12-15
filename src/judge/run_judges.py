import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

PROVIDERS = {
    "google": (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "GEMINI_API_KEY",
    ),
    "nvidia": (
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "NVIDIA_API_KEY",
    ),
    "openrouter": (
        "https://openrouter.ai/api/v1/chat/completions",
        "OPENROUTER_API_KEY",
    ),
}


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def parse_judgment(content, mode):
    text = content.strip()

    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    import re
    text = re.sub(
        r"^\s*<thought>.*?</thought>\s*",
        "", text, flags=re.DOTALL
    ).strip()

    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        text, flags=re.DOTALL | re.IGNORECASE
    )
    if fenced:
        text = fenced.group(1).strip()

    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        # Repair malformed backslash escapes in model-generated JSON.
        def repair(match):
            token = match.group()
            if token == "\\":
                return "\\\\"
            if token == r"\b" and text[match.end():].startswith("oxed"):
                return r"\\b"
            return token

        repaired = re.sub(
            r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\',
            repair,
            text
        )
        result = json.loads(repaired)
    valid = {"A", "B", "TIE"} if mode == "pairwise" else {"PASS", "FAIL"}

    if result.get("verdict") not in valid:
        raise ValueError("Invalid judge verdict")

    confidence = result.get("confidence")
    if type(confidence) not in (int, float) or not 0 <= confidence <= 100:
        raise ValueError("Invalid judge confidence")

    if not isinstance(result.get("reason"), str):
        raise ValueError("Missing judgment reason")

    return result


def call_model(url, key, payload):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read().decode("utf-8"))



_call_model_once = call_model

def call_model(url, key, payload):
    import fcntl

    for attempt in range(5):
        with open("/tmp/nlp_api_rate.lock", "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            lock.seek(0)
            last = float(lock.read().strip() or 0)
            time.sleep(max(0, 5 - (time.monotonic() - last)))
            lock.seek(0)
            lock.truncate()
            lock.write(str(time.monotonic()))
            lock.flush()
            fcntl.flock(lock, fcntl.LOCK_UN)

        try:
            return _call_model_once(url, key, payload)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise

        delay = 10 * (2 ** attempt)
        print(f"Temporary API error. Retrying in {delay}s", flush=True)
        time.sleep(delay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/tmp/judge_jobs.jsonl")
    parser.add_argument("--output", default="/tmp/judge_results.jsonl")
    parser.add_argument("--provider", choices=PROVIDERS, default="nvidia")
    parser.add_argument("--model", default="DRY_RUN_ONLY")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-new-calls", type=int, default=1)
    parser.add_argument("--cache-dir", default="logs/judge_cache")
    args = parser.parse_args()

    if args.max_new_calls < 0:
        parser.error("--max-new-calls cannot be negative")

    jobs = read_jsonl(args.input)
    if not jobs:
        raise SystemExit("No judge jobs found")

    for job in jobs:
        if (
            not job.get("traj_id")
            or not job.get("prompt")
            or job.get("mode") not in {
                "pointwise", "rubric", "pairwise", "final_only", "confidence_neutral", "confident_wrong"
            }
        ):
            raise ValueError("Incomplete judge job")

        if any(x in job["prompt"] for x in (
            "{{TASK}}", "{{RULES}}",
            "{{TRAJECTORY}}", "{{TRAJECTORY_A}}",
            "{{TRAJECTORY_B}}"
        )):
            raise ValueError("Unreplaced prompt placeholder")

    print(f"Loaded {len(jobs)} judge jobs")

    if not args.execute:
        print("DRY RUN: No API requests will be made")
        for job in jobs[:5]:
            print(
                job["traj_id"],
                job["mode"],
                len(job["prompt"]),
                "characters",
            )
        return

    if args.model == "DRY_RUN_ONLY":
        raise SystemExit("Specify the exact model ID before executing")

    url, key_name = PROVIDERS[args.provider]
    key = os.getenv(key_name)
    if not key:
        raise SystemExit(f"Missing {key_name}; no API calls made")

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    existing = read_jsonl(output)
    completed = {
        (r["request_hash"], r["traj_id"], r["mode"], r.get("order"))
        for r in existing
    }

    calls = 0
    cached = 0
    saved = 0

    for job in jobs:
        payload = {
            "model": args.model,
            "temperature": 0,
            "messages": [
                {"role": "user", "content": job["prompt"]}
            ],
        }

        request_data = {
            "provider": args.provider,
            "url": url,
            "payload": payload,
        }
        digest = hashlib.sha256(
            json.dumps(request_data, sort_keys=True).encode()
        ).hexdigest()

        record_key = (
            digest, job["traj_id"], job["mode"], job.get("order")
        )
        if record_key in completed:
            continue

        cache_file = cache_dir / f"{digest}.json"

        if cache_file.exists():
            raw = json.loads(cache_file.read_text())
            cached += 1
        else:
            if calls >= args.max_new_calls:
                break

            start = time.monotonic()
            try:
                try:
                    response = call_model(url, key, payload)
                except urllib.error.HTTPError as e:
                    if e.code not in (429, 500, 502, 503, 504):
                        raise
                    print(f"SKIPPED: {job['traj_id']} | {job['mode']} | HTTP {e.code}", flush=True)
                    continue
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"SKIPPED: {job['traj_id']} | {job['mode']} | {type(e).__name__}", flush=True)
                    continue
            except urllib.error.HTTPError as exc:
                raise SystemExit(
                    f"Provider returned HTTP {exc.code}"
                ) from exc

            raw = {
                "response": response,
                "latency_s": time.monotonic() - start,
            }
            cache_file.write_text(json.dumps(raw))
            calls += 1

        response = raw["response"]
        try:
            content = response["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Empty model response")
            judgment = parse_judgment(content, job["mode"])
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            archive = cache_file.with_name(
                f"{digest}.invalid-{time.time_ns()}.json"
            )
            cache_file.rename(archive)
            print(f"INVALID RESPONSE: {job['traj_id']} | {job['mode']} - retry in next run", flush=True)
            continue
        usage = response.get("usage") or {}

        result = {
            **{
                k: job[k]
                for k in (
                    "traj_id", "mode", "pair_id", "order",
                    "traj_a_id", "traj_b_id"
                )
                if k in job
            },
            "judge_model": args.model,
            "provider": args.provider,
            "request_hash": digest,
            "verdict": judgment["verdict"],
            "confidence": judgment["confidence"],
            "reason": judgment["reason"],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "latency_s": raw["latency_s"],
        }

        with output.open("a") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

        completed.add(record_key)
        saved += 1
        print(f"Progress: {saved} new judgments saved", flush=True)

    print(f"New API calls: {calls}")
    print(f"Cached responses reused: {cached}")
    print(f"Judgments saved: {saved}")
    print(f"Results file: {output}")


if __name__ == "__main__":
    main()
