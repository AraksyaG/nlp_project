"""Step 4: export blind rating sheets for the native-speaker raters.

  python src/armenian/rating_sheet.py                   # settings from config human_rating
  python src/armenian/rating_sheet.py --raters 3 --n-items 300
  python src/armenian/rating_sheet.py --raters 4     # later: adds rater_4.csv, keeps rater_1..3
Existing rater sheets are never overwritten (they may already hold scores), so raising --raters later
only adds new sheets with the same items, each in its own order. --overwrite regenerates all of them.
Items are stratified: n_items/3 sentences (seed 0), each with all 3 models' translations.
Model names are hidden and every rater gets their own shuffled order.
- design "shared" (default): every rater rates every item (any number of raters >= 2).
- design "pairs" (4 raters only): pair 1 (rater_1, rater_2) rates half the items, pair 2 the other half,
  so every item gets exactly 2 ratings.
Writes data/armenian/human/rater_N.csv (to fill in: column "score" 1-5, optional "comment"; the first
rows are the 1-5 guide), INSTRUCTIONS.txt, and key.csv (item_id -> trans_id, never send it to raters).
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
Judge meaning first, then fluency. Work alone: do not discuss scores with the other raters.
Do not use machine translation tools. Leave the GUIDE rows at the top as they are.
"""

GUIDE = [
    "5 = Perfect: accurate meaning, fluent natural Armenian, correct grammar and spelling",
    "4 = Good: meaning fully preserved, minor fluency or word-choice issues",
    "3 = Acceptable: main meaning preserved, noticeable errors or awkward phrasing",
    "2 = Poor: important meaning lost or distorted, or many grammar errors",
    "1 = Unusable: wrong meaning, not Armenian, untranslated, or empty",
    "Judge meaning first, then fluency. Work alone, no MT tools. Put your score in the 'score' column.",
]


def write_sheet(path, rows):
    fields = ["item_id", "english", "armenian_translation", "score", "comment"]
    guide = [{"item_id": "GUIDE", "english": g, "armenian_translation": "", "score": "", "comment": ""}
             for g in GUIDE]
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel shows Armenian
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(guide + rows)


def main():
    cfg = load_config()["human_rating"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--raters", type=int, default=cfg["raters"])
    ap.add_argument("--design", choices=["shared", "pairs"], default=cfg.get("design", "shared"))
    ap.add_argument("--n-items", type=int, default=cfg["n_items"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="regenerate existing sheets (loses their scores)")
    args = ap.parse_args()
    if args.raters < 2:
        raise SystemExit("Need at least 2 raters for agreement")
    if args.design == "pairs" and args.raters != 4:
        raise SystemExit("design 'pairs' needs exactly 4 raters")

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
    # groups of raters and the sentences they rate (pairs: split by sentence, so a pair sees all models)
    if args.design == "shared":
        groups = [(list(range(1, args.raters + 1)), chosen)]
    else:
        groups = [([1, 2], chosen[: n_sent // 2]), ([3, 4], chosen[n_sent // 2:])]

    out_dir = DATA_DIR / "human"
    out_dir.mkdir(parents=True, exist_ok=True)
    key_rows, item_no = [], 0
    for g_idx, (raters, sent_ids) in enumerate(groups):
        items = [t for s in sent_ids for t in by_sent[s]]
        rng.shuffle(items)  # item ids carry no model or sentence order
        sheet = []
        for t in items:
            item_no += 1
            iid = f"item_{item_no:03d}"
            key_rows.append({"item_id": iid, "trans_id": t["trans_id"], "sent_id": t["sent_id"],
                             "model": t["model"], "group": g_idx + 1, "raters": " ".join(map(str, raters))})
            sheet.append({"item_id": iid, "english": sents[t["sent_id"]]["src"],
                          "armenian_translation": t["hyp"], "score": "", "comment": ""})
        for rater in raters:
            path = out_dir / f"rater_{rater}.csv"
            if path.exists() and not args.overwrite:
                print(f"Kept existing {path.name}")
                continue
            own = sheet[:]
            random.Random(f"{args.seed}-rater-{rater}").shuffle(own)  # own order per rater
            write_sheet(path, own)
            print(f"Wrote {path} ({len(own)} items)")

    counts = {m: sum(r["model"] == m for r in key_rows) for m in models}
    key_path = out_dir / "key.csv"
    if key_path.exists() and not args.overwrite:
        old = {r["item_id"]: r["trans_id"] for r in csv.DictReader(key_path.open(encoding="utf-8"))}
        if old != {r["item_id"]: r["trans_id"] for r in key_rows}:
            raise SystemExit("key.csv differs from these settings (items or design changed). New sheets would "
                             "not match the old ones; use the original --n-items/--design, or --overwrite.")
    with key_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0]))
        w.writeheader()
        w.writerows(key_rows)
    (out_dir / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    print(f"Wrote key.csv ({len(key_rows)} items, per model: {counts}) and INSTRUCTIONS.txt in {out_dir}")
    print("Send each rater ONLY their rater_N.csv + INSTRUCTIONS.txt. Save filled sheets back under the same name.")


if __name__ == "__main__":
    main()
