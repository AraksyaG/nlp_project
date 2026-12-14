"""Step 4: the 3 judges rate every translation 1-5 (900 calls in total, all cached).

  python src/armenian/judge.py                                  # dry run
  python src/armenian/judge.py --execute --max-new-calls 100
  python src/armenian/judge.py --execute --judges gemma-4-31b --max-new-calls 300
Writes results/armenian/judge_scores.jsonl:
  {trans_id, sent_id, model, judge_model, judge_size, mode, verdict(1-5), confidence, reason,
   prompt_tokens, completion_tokens, latency_s, called_at, parse_ok}
"""
import argparse
import json
import re

from common import (DATA_DIR, PROMPTS_DIR, RESULTS_DIR, Budget, BudgetExhausted, cached_chat,
                    RunLog, fill, load_config, load_env, read_jsonl, write_jsonl)

THINK = re.compile(r"<think>.*?</think>", re.S)


def parse(content):
    text = THINK.sub("", content).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        v = int(obj["verdict"])
        c = int(obj.get("confidence", -1))
    except (ValueError, KeyError, TypeError):
        return None
    if not 1 <= v <= 5:
        return None
    return {"verdict": v, "confidence": c if 0 <= c <= 100 else None, "reason": str(obj.get("reason", ""))}


def main():
    load_env()
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--max-new-calls", type=int, default=10)
    ap.add_argument("--judges", nargs="*")
    args = ap.parse_args()

    sources = {s["sent_id"]: s["src"] for s in read_jsonl(DATA_DIR / "flores_sample.jsonl")}
    trans = read_jsonl(DATA_DIR / "translations.jsonl")
    if not trans:
        raise SystemExit("Run translate.py first")
    template = (PROMPTS_DIR / "translation_judge.txt").read_text(encoding="utf-8")
    judges = cfg["judges"]
    names = args.judges or list(judges)
    budget = Budget(args.max_new_calls)

    out_path = RESULTS_DIR / "judge_scores.jsonl"
    rows = {(r["trans_id"], r["judge_model"]): r for r in read_jsonl(out_path)}
    todo = 0
    models = {n: judges[n]["model_id"] for n in names}
    with RunLog("judge.py", models, budget, args.execute):
        try:
            for jn in names:
                j = judges[jn]
                for t in trans:
                    prompt = fill(template, SOURCE=sources[t["sent_id"]], TRANSLATION=t["hyp"] or "(empty)")
                    r = cached_chat(j["provider"], j["model_id"], prompt,
                                    {**cfg["generation"], **j.get("generation", {})}, budget, args.execute,
                                    j.get("extra"))
                    if r is None:
                        todo += 1
                        if todo == 1:
                            print(f"[dry run] {t['trans_id']} judged by {jn}\n{prompt}\n")
                        continue
                    p = parse(r["content"])
                    rows[(t["trans_id"], jn)] = {
                        "trans_id": t["trans_id"], "sent_id": t["sent_id"], "model": t["model"],
                        "judge_model": jn, "judge_model_id": j["model_id"], "judge_size": j.get("size"), "mode": "translation_1to5",
                        "verdict": p["verdict"] if p else None,
                        "confidence": p["confidence"] if p else None,
                        "reason": p["reason"] if p else r["content"][:500],
                        "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                        "latency_s": r["latency_s"], "called_at": r["called_at"], "parse_ok": p is not None,
                    }
        except BudgetExhausted:
            print("Reached --max-new-calls; re-run to continue.")
        finally:
            write_jsonl(out_path, sorted(rows.values(), key=lambda r: (r["judge_model"], r["trans_id"])))

    bad = sum(1 for r in rows.values() if not r["parse_ok"])
    print(f"New calls: {budget.used}, cached: {budget.cached}, saved: {len(rows)}/{len(names) * len(trans)}")
    if not args.execute:
        print(f"DRY RUN: {todo} judgments still to do. Add --execute to call the API.")
    if bad:
        print(f"WARNING {bad} judgments could not be parsed (verdict=None); look at their 'reason' field.")


if __name__ == "__main__":
    main()
