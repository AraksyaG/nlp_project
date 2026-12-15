# Anonymized human ratings (Armenian translation study)

Exported 2026-12-15 from the rating sheets in `data/armenian/human/` (that folder stays gitignored:
it holds the key and the raters' original files). Only the columns below are kept; rater names and
file metadata are dropped. Raters are numbered `rater_1` to `rater_4`.

Columns (one file per rater, `rater_N.csv`):
- `item_id`: `item_001` to `item_150`. Items 001-100 are the Nemotron translations (ultra and lightning,
  50 each); items 101-150 are the Gemma 4 26B translations of the same 50 sentences (rated on a second sheet).
  Which model made which item is in the gitignored `key.csv`.
- `score`: 1-5 (1 = unusable, 5 = perfect). Empty = the rater left it blank.
- `comment`: the rater's free-text comment, if any (some are corrected Armenian translations).

Notes:
- 150 items per rater, 4 raters, same items for everyone, each rater in their own shuffle, blind to the model.
- Blanks: rater_1 item_053, rater_2 item_098, and rater_1's three empty Gemma items.
- rater_1's Gemma sheet (items 101-150) gives every non-empty item a 5 (zero variance). The main analysis
  excludes it (`human_rating.exclude_sheets` in `configs/armenian.yaml`); `analyze.py --include-all` keeps it.
