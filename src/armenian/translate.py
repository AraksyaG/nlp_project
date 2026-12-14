"""Step 2: translate the 100 sentences with each of the 3 agent models (300 translations).

Dry run (no API calls, shows what would be sent):
  python src/armenian/translate.py
Real run, capped (safe to re-run: cached calls are free and skipped):
  python src/armenian/translate.py --execute --max-new-calls 50
  python src/armenian/translate.py --execute --models gemma-4-26b --max-new-calls 100
Writes data/armenian/translations.jsonl:
  {trans_id, sent_id, model, model_id, hyp, raw_output, prompt_tokens, completion_tokens, latency_s, called_at}
"""
import argparse
import re

from common import (DATA_DIR, PROMPTS_DIR, Budget, BudgetExhausted, cached_chat,
                    RunLog, fill, load_config, load_env, read_jsonl, write_jsonl)

THINK = re.compile(r"<think>.*?</think>", re.S)
LABEL = re.compile(r"^(armenian( translation)?|translation|հայերեն)\s*[:：]\s*", re.I)


def clean(text):
    text = THINK.sub("", text).strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return ""
    text = LABEL.sub("", lines[0])
    return text.strip().strip('"«»“”').strip()


def main():
    load_env()
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--max-new-calls", type=int, default=10)
    ap.add_argument("--models", nargs="*", help="subset of translator names")
    ap.add_argument("--limit", type=int, help="only the first N sentences (quick test)")
    args = ap.parse_args()

    sents = read_jsonl(DATA_DIR / "flores_sample.jsonl")
    if not sents:
        raise SystemExit("Run get_flores.py first")
    sents = sents[:args.limit] if args.limit else sents
    template = (PROMPTS_DIR / "translation_agent.txt").read_text(encoding="utf-8")
    translators = cfg["translators"]
    names = args.models or list(translators)
    budget = Budget(args.max_new_calls)

    out_path = DATA_DIR / "translations.jsonl"
    rows = {r["trans_id"]: r for r in read_jsonl(out_path)}
    missing = 0
    models = {n: translators[n]["model_id"] for n in names}
    with RunLog("translate.py", models, budget, args.execute):
        try:
            for name in names:
                t = translators[name]
                for s in sents:
                    tid = f"{s['sent_id']}_{name}"
                    prompt = fill(template, SOURCE=s["src"])
                    if not args.execute and tid not in rows:
                        missing += 1
                        if missing <= 2:
                            print(f"[dry run] {tid} via {t['provider']}:{t['model_id']}\n{prompt}\n")
                        continue
                    r = cached_chat(t["provider"], t["model_id"], prompt,
                                    {**cfg["generation"], **t.get("generation", {})}, budget, args.execute,
                                    t.get("extra"))
                    if r is None:
                        missing += 1
                        continue
                    rows[tid] = {
                        "trans_id": tid, "sent_id": s["sent_id"], "model": name,
                        "model_id": t["model_id"], "hyp": clean(r["content"]),
                        "raw_output": r["content"], "prompt_tokens": r["prompt_tokens"],
                        "completion_tokens": r["completion_tokens"], "latency_s": r["latency_s"], "called_at": r["called_at"],
                    }
        except BudgetExhausted:
            print("Reached --max-new-calls; re-run to continue.")
        finally:
            order = {n: i for i, n in enumerate(translators)}
            write_jsonl(out_path, sorted(rows.values(), key=lambda r: (order.get(r["model"], 99), r["sent_id"])))

    empty = [r["trans_id"] for r in rows.values() if not r["hyp"]]
    print(f"New calls: {budget.used}, cached: {budget.cached}, saved rows: {len(rows)}/{len(names) * len(sents)}")
    if not args.execute:
        print(f"DRY RUN: {missing} translations still to do. Add --execute to call the API.")
    if empty:
        print(f"WARNING {len(empty)} empty translations, check raw_output: {empty[:5]}")


if __name__ == "__main__":
    main()
