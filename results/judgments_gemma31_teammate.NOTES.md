# Gemma 4 31B judgments: notes

- Jobs: `logs/parallel_jobs/gemma_all.jsonl` (596, original 298 trajectories) plus
  `logs/parallel_jobs/gemma_new203.jsonl` (406, the 203 newer trajectories on main, built with
  `src/judge/prepare_batch.py`; it reproduces all 596 original prompts exactly).
- Provider: Google AI Studio (`gemma-4-31b-it`), unchanged runner and prompts, temperature 0.
- Saved: 999 of 1002. Parse failures: 0.

## Missing judgments (judge failures)

| traj_id | mode | why |
|---|---|---|
| aime_0029_nemotron-3.5-lightning-30b-a3b | rubric | every attempt (~15) ended in HTTP 503 or a 300 s timeout |
| aime_0014_gemma-4-31b-it | pointwise | prompt ~20k tokens; always HTTP 429 (exceeds Google's per-minute token limit) |
| aime_0014_gemma-4-31b-it | rubric | same as above |
