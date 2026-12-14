# Armenian study + judge cost (role C)

Question: when LLM judges rate English→Armenian translations (a low-resource language),
do they agree with native speakers, and with chrF? And what do small vs. large judges cost?

## Setup (once)

```bash
git checkout elina/armenian
python -m venv .venv && source .venv/bin/activate
pip install -r src/armenian/requirements.txt
```
Put your key(s) in `.env` at the repo root (it is gitignored, never commit it):
```
NVIDIA_API_KEY=nvapi-...
OPENROUTER_API_KEY=sk-or-...
```
Then open `configs/armenian.yaml` and replace every `TODO_PIN_ID` with the exact model IDs
from the live model lists (https://build.nvidia.com/models, https://openrouter.ai/models),
and set `models_checked_on`. Use the same IDs the rest of the team uses.

## Pipeline

Engineering rules this code follows: base URLs and key names live in `configs/armenian.yaml`
(`providers`), keys in `.env`, and model IDs are pinned in the config. Package versions are pinned
in `requirements.txt`. Calls go out one at a time with exponential backoff and jitter. Every
translate/judge row records its exact model ID and `called_at` (UTC), and every run appends one line
to `logs/armenian_runs.jsonl` (date, git commit, model IDs, new vs. cached calls, tokens, wall-clock).

Every script is safe to re-run: API answers are cached in `logs/armenian_cache/` (hash of the
request → response), and `--max-new-calls` caps how many *new* paid/limited calls a run makes.
Without `--execute`, `translate.py` and `judge.py` are dry runs that only print what they would send.

| Step | Command | Output |
|---|---|---|
| 1. Sample 100 FLORES-200 devtest sentences (seed 0) | `python src/armenian/get_flores.py` | `data/armenian/flores_sample.jsonl` |
| 2. Translate with the 3 agent models (300 calls) | `python src/armenian/translate.py --execute --max-new-calls 50` (repeat; `--limit 5` for a quick test) | `data/armenian/translations.jsonl` |
| 3. chrF vs. reference | `python src/armenian/chrf.py` | `results/armenian/chrf.jsonl`, `chrf_by_model.csv` |
| 4. Export human rating sheets | `python src/armenian/rating_sheet.py` (`--n-items 300` to rate all) | `data/armenian/human/rater_N.xlsx`, `key.csv` |
| 5. 3 judges rate 1–5 (900 calls) | `python src/armenian/judge.py --execute --max-new-calls 100` (repeat) | `results/armenian/judge_scores.jsonl` |
| 6. Judges vs. humans vs. chrF | `python src/armenian/analyze.py` | `rater_agreement.csv`, `correlations.csv`, `model_means.csv`, `results/plots/armenian_spearman.png` |
| 7. Small vs. large judge cost | `python src/armenian/cost.py` | `results/armenian/judge_cost.csv` |

Do step 4 as soon as step 2 is done, so the raters can start while the judges run.

If the FLORES download is blocked, download `flores200_dataset.tar.gz` manually, extract it, and run
`python src/armenian/get_flores.py --local-dir path/to/flores200_dataset`.

Useful flags: `--models gemma-4-26b` (translate.py) and `--judges gemma-4-31b` (judge.py) run one
model at a time, e.g. to split work across keys or providers with different rate limits.

## Human ratings

- 150 items = 50 sentences × all 3 models; model names are hidden and order is shuffled.
- Default: 3 raters, design `shared`: every rater rates the same items, each in their own shuffled
  order. Set `raters`, `design` and `n_items` in `configs/armenian.yaml` (`pairs` = 4 raters in 2 pairs).
- To add a rater later, raise `raters` (or pass `--raters 4`) and re-run `rating_sheet.py`: it adds the
  new sheet and never overwrites existing ones. `analyze.py` uses whatever `rater_*.xlsx` (or `.csv`) files exist.
- Models can be added later as a separate sheet over the same sentences, e.g. Nemotron now and
  Gemma later: `--models nemotron-3.5-lightning nemotron-3-ultra`, then
  `--models gemma-4-26b --part gemma` (writes `rater_N_gemma.xlsx`).
- `data/armenian/human/` is gitignored, so raters with repo access can't see `key.csv`.
- Sheets are Excel files: an Instructions tab with the 1–5 scale and a Ratings tab (wrapped text, 1–5 check).
- Send a rater only their `rater_N.xlsx` (never `key.csv`). They fill the `score`
  column (1–5). Save the filled file back under the same name. It opens in Excel/Google Sheets.

## What the numbers mean (for the Q&A)

- **chrF**: character n-gram F-score (n ≤ 6, recall weighted 2×, sacrebleu defaults). Character-level
  matching suits Armenian, a morphologically rich language where word-level BLEU is too harsh.
- **Spearman ρ**: rank correlation, so it only asks whether a metric *orders* translations like humans
  do. Right for 1–5 ordinal scores and for comparing them with the 0–100 chrF scale.
- **Krippendorff's α (ordinal)**: agreement of all raters at once; works for any number of raters and
  missing ratings. α ≥ 0.667 is the usual bar for tentative conclusions, ≥ 0.8 for reliable ones.
- **Rater agreement**: Spearman, quadratic-weighted Cohen's κ (penalizes 1-vs-5 more than 4-vs-5),
  exact and ±1 agreement. It is the human ceiling: a judge can't be expected to beat it.
- **95% CIs**: 2000 bootstrap resamples of the items.
- **ensemble_mean**: average of the 3 judges' scores, the ensemble mitigation applied to translation.
- **Cost**: tokens and latency logged per call; the free tier costs $0, so the table also shows the
  list price from `prices_per_million` in the config, to estimate cost at scale.
