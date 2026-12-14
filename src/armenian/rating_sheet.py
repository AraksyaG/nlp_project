"""Step 5: export blind rating sheets for the native-speaker raters.

  python src/armenian/rating_sheet.py              # uses human_rating.raters from config
  python src/armenian/rating_sheet.py --raters 4
150 items = 50 sentences x all 3 models (seed 0). Model names are hidden and order is shuffled.
- 2 raters: both rate all 150 items.
- 4 raters: two pairs; pair 1 (rater_1, rater_2) rates 75 items, pair 2 (rater_3, rater_4) the other 75.
  Every item still gets exactly 2 ratings, so agreement is computed within each pair.
Writes data/armenian/human/rater_N.csv (to fill in: column "score" 1-5, optional "comment")
and data/armenian/human/key.csv (item_id -> trans_id, never send this to raters).
"""
import argparse
import csv
import random

from common import DATA_DIR, load_config, read_jsonl

INSTRUCTIONS = """RATING INSTRUCTIONS (English -> Armenian translation)
For each row read the English sentence and the Armenian translation, then put a score 1-5 in the "score" column:
5 = Perfect: accurate meaning, fluent natural Armenian, correct grammar and spelling
4 = Good: meaning fully preserved, minor fluency or word-choice issues
3 = Acceptable: main meaning preserved, noticeable errors or awkward phrasing
2 = Poor: important meaning lost or distorted, or many grammar errors
1 = Unusable: wrong meaning, not Armenian, untranslated, or empty
Judge meaning first, then fluency. Work alone: do not discuss scores with the other rater. Do not use MT tools.
"""


def main():
    cfg = load_config()["human_rating"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--raters", type=int, default=cfg["raters"], choices=[2, 4])
    ap.add_argument("--n-items", type=int, default=cfg["n_items"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sents = {s["sent_id"]: s for s in read_jsonl(DATA_DIR / "flores_sample.jsonl")}
    trans = read_jsonl(DATA_DIR / "translations.jsonl")
    models = sorted({t["model"] for t in trans})
    by_sent = {}
    for t in trans:
        by_sent.setdefault(t["sent_id"], []).append(t)
    complete = sorted(s for s, ts in by_sent.items() if len(ts) == len(models))
    n_sent = args.n_items // len(models)
    if len(complete) < n_sent:
        raise SystemExit(f"Only {len(complete)} sentences have all {len(models)} translations; need {n_sent}")

    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(complete, n_sent))
    # split by sentence so each pair sees all 3 models of its sentences
    halves = [chosen] if args.raters == 2 else [chosen[: n_sent // 2], chosen[n_sent // 2:]]

    out_dir = DATA_DIR / "human"
    out_dir.mkdir(parents=True, exist_ok=True)
    key_rows, item_no = [], 0
    for pair_idx, sent_ids in enumerate(halves):
        items = [t for s in sent_ids for t in by_sent[s]]
        rng.shuffle(items)
        sheet = []
        for t in items:
            item_no += 1
            iid = f"item_{item_no:03d}"
            key_rows.append({"item_id": iid, "trans_id": t["trans_id"], "sent_id": t["sent_id"],
                             "model": t["model"], "pair": pair_idx + 1})
            sheet.append({"item_id": iid, "english": sents[t["sent_id"]]["src"],
                          "armenian_translation": t["hyp"], "score": "", "comment": ""})
        for r in (1, 2):
            rater = pair_idx * 2 + r
            path = out_dir / f"rater_{rater}.csv"
            with path.open("w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel shows Armenian
                w = csv.DictWriter(f, fieldnames=list(sheet[0]))
                w.writeheader()
                w.writerows(sheet)
            print(f"Wrote {path} ({len(sheet)} items)")

    with (out_dir / "key.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0]))
        w.writeheader()
        w.writerows(key_rows)
    (out_dir / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    print(f"Wrote key.csv ({len(key_rows)} items) and INSTRUCTIONS.txt in {out_dir}")
    print("Send each rater ONLY their rater_N.csv + INSTRUCTIONS.txt. Save filled sheets back under the same name.")


if __name__ == "__main__":
    main()
