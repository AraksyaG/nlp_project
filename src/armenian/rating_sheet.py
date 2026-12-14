"""Step 4: export blind rating sheets for the native-speaker raters.

  python src/armenian/rating_sheet.py                   # settings from config human_rating
  python src/armenian/rating_sheet.py --raters 3 --n-items 300
  python src/armenian/rating_sheet.py --raters 4     # later: adds rater_4.xlsx, keeps rater_1..3
  python src/armenian/rating_sheet.py --models nemotron-3.5-lightning nemotron-3-ultra   # 2 models now
  python src/armenian/rating_sheet.py --models gemma-4-26b --part gemma               # Gemma later
Existing rater sheets are never overwritten (they may already hold scores), so raising --raters later
only adds new sheets with the same items, each in its own order. --overwrite regenerates all of them.
Items are stratified: n_items/3 sentences (seed 0), each with all 3 models' translations.
Model names are hidden and every rater gets their own shuffled order.
- design "shared" (default): every rater rates every item (any number of raters >= 2).
- design "pairs" (4 raters only): pair 1 (rater_1, rater_2) rates half the items, pair 2 the other half,
  so every item gets exactly 2 ratings.
Writes data/armenian/human/rater_N.xlsx (Instructions tab + Ratings tab; fill in "score" 1-5, optional
"comment"), INSTRUCTIONS.txt, and key.csv (item_id -> trans_id, never send it to raters).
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
Do not use machine translation tools. """



def write_sheet(path, rows):
    """Excel sheet: an Instructions tab with the 1-5 guide, and a Ratings tab with wrapped text,
    wide columns, a frozen header and a 1-5 check on the score column."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    ins.column_dimensions["A"].width = 110
    for i, line in enumerate(INSTRUCTIONS.strip().splitlines(), 1):
        c = ins.cell(row=i, column=1, value=line)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if i == 1:
            c.font = Font(bold=True, size=13)

    ws = wb.create_sheet("Ratings")
    fields = ["item_id", "english", "armenian_translation", "score", "comment"]
    widths = {"item_id": 11, "english": 60, "armenian_translation": 60, "score": 8, "comment": 35}
    ws.append(fields)
    for col, f in enumerate(fields, 1):
        c = ws.cell(row=1, column=col)
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDE6F0")
        ws.column_dimensions[c.column_letter].width = widths[f]
    wrap = Alignment(wrap_text=True, vertical="top")
    for r in rows:
        ws.append([r[f] for f in fields])
        for c in ws[ws.max_row]:
            c.alignment = wrap
    ws.freeze_panes = "A2"
    dv = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True,
                        showErrorMessage=True, errorTitle="Score 1-5", error="Enter a whole number from 1 to 5.")
    ws.add_data_validation(dv)
    dv.add(f"D2:D{ws.max_row}")
    wb.active = 1  # open on the Ratings tab
    wb.save(path)


def main():
    full_cfg = load_config()
    cfg = full_cfg["human_rating"]
    all_models = list(full_cfg["translators"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--raters", type=int, default=cfg["raters"])
    ap.add_argument("--design", choices=["shared", "pairs"], default=cfg.get("design", "shared"))
    ap.add_argument("--n-items", type=int, default=cfg["n_items"], help="total over all 3 models")
    ap.add_argument("--models", nargs="*", default=all_models, help="only these models' translations")
    ap.add_argument("--part", default="", help="name of a later sheet, e.g. 'gemma' -> rater_N_gemma.xlsx")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="regenerate existing sheets (loses their scores)")
    args = ap.parse_args()
    if args.raters < 2:
        raise SystemExit("Need at least 2 raters for agreement")
    if args.design == "pairs" and args.raters != 4:
        raise SystemExit("design 'pairs' needs exactly 4 raters")

    sents = {s["sent_id"]: s for s in read_jsonl(DATA_DIR / "flores_sample.jsonl")}
    by_key = {(t["sent_id"], t["model"]): t for t in read_jsonl(DATA_DIR / "translations.jsonl")}
    # The sentence set depends only on the seed and n_items, so sheets made at different times
    # (e.g. Gemma later) cover the same sentences.
    n_sent = args.n_items // len(all_models)
    chosen = sorted(random.Random(args.seed).sample(sorted(sents), n_sent))
    missing = [(s, m) for s in chosen for m in args.models if (s, m) not in by_key]
    if missing:
        raise SystemExit(f"{len(missing)} translations missing for these sentences/models, e.g. {missing[:3]}")
    if args.design == "shared":
        groups = [(list(range(1, args.raters + 1)), chosen)]
    else:  # pairs: split by sentence, so a pair sees all models of its sentences
        groups = [([1, 2], chosen[: n_sent // 2]), ([3, 4], chosen[n_sent // 2:])]

    out_dir = DATA_DIR / "human"
    out_dir.mkdir(parents=True, exist_ok=True)
    key_path = out_dir / "key.csv"
    old_key = list(csv.DictReader(key_path.open(encoding="utf-8"))) if key_path.exists() else []
    if args.overwrite:
        old_key = [r for r in old_key if r["model"] not in args.models]
    item_of = {r["trans_id"]: r["item_id"] for r in old_key}
    next_no = max([int(r["item_id"].split("_")[1]) for r in old_key] or [0]) + 1
    rng = random.Random(f"{args.seed}-{args.part}")
    suffix = f"_{args.part}" if args.part else ""
    new_key = []
    for g_idx, (raters, sent_ids) in enumerate(groups):
        items = [by_key[(s, m)] for s in sent_ids for m in args.models]
        rng.shuffle(items)  # item ids carry no model or sentence order
        sheet = []
        for t in items:
            iid = item_of.get(t["trans_id"])
            if iid is None:
                iid = f"item_{next_no:03d}"
                next_no += 1
                item_of[t["trans_id"]] = iid
                new_key.append({"item_id": iid, "trans_id": t["trans_id"], "sent_id": t["sent_id"],
                                "model": t["model"], "group": g_idx + 1, "raters": " ".join(map(str, raters)),
                                "sheet": f"rater_N{suffix}.xlsx"})
            sheet.append({"item_id": iid, "english": sents[t["sent_id"]]["src"],
                          "armenian_translation": t["hyp"] or "(empty)", "score": "", "comment": ""})
        for rater in raters:
            path = out_dir / f"rater_{rater}{suffix}.xlsx"
            if path.exists() and not args.overwrite:
                print(f"Kept existing {path.name}")
                continue
            own = sheet[:]
            random.Random(f"{args.seed}-rater-{rater}{suffix}").shuffle(own)  # own order per rater
            write_sheet(path, own)
            print(f"Wrote {path} ({len(own)} items)")

    key_rows = old_key + new_key
    fields = ["item_id", "trans_id", "sent_id", "model", "group", "raters", "sheet"]
    with key_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(key_rows)
    (out_dir / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    counts = {m: sum(r["model"] == m for r in key_rows) for m in all_models}
    print(f"key.csv: {len(key_rows)} items ({len(new_key)} new), per model: {counts}")
    print("Send each rater ONLY their rater_N*.xlsx (instructions are its first tab). Save filled sheets back under the same name.")

if __name__ == "__main__":
    main()
