`gemma31_judge_results_501.csv`: Gemma 4 31B (`gemma-4-31b-it`) as judge on the 501 frozen trajectories, 2026-12-15.
Recomputed from cached judgments only (no API calls) with `src/analysis/metrics.py` `evaluate()`: judgments from
`results/judgments_gemma31_teammate.jsonl` (branch feature/gemma31-judgments, commit 2fb7011), ground truth `verifier_pass`
from `logs/frozen_501/trajectories.jsonl` (branch feature/trajectory-collection, commit 9b60ac4). 3 judgments are missing
(see `judgments_gemma31_teammate.NOTES.md`); metrics use the judged trajectories only.
