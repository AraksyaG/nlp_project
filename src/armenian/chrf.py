"""Step 3: chrF of every translation against the FLORES Armenian reference.

  python src/armenian/chrf.py
Writes results/armenian/chrf.jsonl (sentence-level) and results/armenian/chrf_by_model.csv (corpus-level).
chrF = character n-gram F-score (n<=6, beta=2, recall weighted 2x), sacrebleu defaults.
hit_token_limit = the model's answer was cut at max_tokens (finish_reason "length"; usually a repetition loop
in the answer or, for Gemma, in its thinking, which then leaves an empty translation);
reported per sentence and as a count and rate per model.
"""
import csv

from sacrebleu.metrics import CHRF

from common import DATA_DIR, RESULTS_DIR, load_config, read_jsonl, write_jsonl


def main():
    refs = {s["sent_id"]: s["ref"] for s in read_jsonl(DATA_DIR / "flores_sample.jsonl")}
    trans = read_jsonl(DATA_DIR / "translations.jsonl")
    if not trans:
        raise SystemExit("Run translate.py first")
    cfg = load_config()

    def hit_limit(t):
        if t.get("finish_reason"):
            return t["finish_reason"] == "length"
        gen = {**cfg["generation"], **cfg["translators"].get(t["model"], {}).get("generation", {})}
        return (t.get("completion_tokens") or 0) >= gen["max_tokens"]

    chrf = CHRF()
    rows = []
    for t in trans:
        score = chrf.sentence_score(t["hyp"], [refs[t["sent_id"]]]).score
        rows.append({"trans_id": t["trans_id"], "sent_id": t["sent_id"], "model": t["model"], "chrf": score,
                     "hit_token_limit": hit_limit(t)})
    write_jsonl(RESULTS_DIR / "chrf.jsonl", rows)

    by_model = {}
    for t in trans:
        by_model.setdefault(t["model"], ([], []))
        by_model[t["model"]][0].append(t["hyp"])
        by_model[t["model"]][1].append(refs[t["sent_id"]])
    out = RESULTS_DIR / "chrf_by_model.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n", "corpus_chrf", "mean_sentence_chrf", "hit_token_limit", "hit_token_limit_rate"])
        for m, (hyps, rs) in by_model.items():
            corpus = chrf.corpus_score(hyps, [rs]).score
            mean_s = sum(r["chrf"] for r in rows if r["model"] == m) / len(hyps)
            hits = sum(r["hit_token_limit"] for r in rows if r["model"] == m)
            w.writerow([m, len(hyps), f"{corpus:.2f}", f"{mean_s:.2f}", hits, f"{hits / len(hyps):.3f}"])
            print(f"{m:28s} n={len(hyps):3d} corpus chrF={corpus:.2f} mean sentence chrF={mean_s:.2f} "
                  f"hit token limit={hits}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
