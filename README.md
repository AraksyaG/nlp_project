# Can LLM Judges Grade Agents? (Project G)

**GitHub:** https://github.com/AraksyaG/nlp_project
**Course:** Natural Language Processing, AUA, Final Project (December 2026)
**Team:** Araksya Gevorgyan, Aleks Mantashyan, Elina Janazyan

We test whether LLM judges can tell when an AI agent has really completed a task. Three agent
models solve tool-use and math tasks in **NVIDIA NeMo Gym**. A code-based verifier gives the true
PASS/FAIL label. Three LLM judges grade the same runs without seeing that label. We compare the
two (balanced accuracy, Cohen's κ, failures caught, confidence) and test four biases (position,
length, self-preference, confident wording) and two mitigations (rubric prompt, majority vote).
An extension study repeats the question for English→Armenian translation, with native speakers
as ground truth.

Everything ran on free API tiers (total spend $0). No model was trained: this is an evaluation study.

## Key results

Main study: 501 agent runs, 90.6% pass the verifier (454 pass, 47 fail).
The table covers the 498 runs judged by all three judges (44 failures), pointwise prompt;
95% task-cluster bootstrap, 2,000 resamples.

| Judge | Balanced accuracy [95% CI] | Failures caught | Cohen's κ |
|---|---|---|---|
| Gemma 4 31B | **70.5%** [61.7, 79.8] | 19/44 | 0.48 |
| Nemotron 3.5 Lightning (30B) | 65.2% [57.1, 73.9] | 15/44 | 0.35 |
| Nemotron 3 Ultra (550B) | 63.6% [55.8, 71.9] | 13/44 | 0.34 |
| Majority of 3 | 64.8% [57.1, 73.6] | 14/44 | 0.37 |
| Always PASS (baseline) | 50.0% | 0/44 | 0.00 |

- **High accuracy hides leniency.** Gemma's raw accuracy is 93%, but it approved 26 of 46 failed
  runs (57%) and rejected only 10 of 454 good runs (2%). Always-PASS already gets 90.6% raw accuracy.
- **Bigger is not better.** The 31B judge beats the 550B judge by 6.9 points (paired 95% CI 0.8 to 14.6).
- **22 of 44 failures fooled all three judges.** Almost all missed failures are multi-step workplace
  tasks. On GSM8K, Ultra and Lightning caught 0 of 7 failures.
- **Confidence is not a signal.** 35 of Gemma's 36 wrong verdicts had confidence 100.
- **Biases:** Lightning changes its pairwise answer in 15 of 23 position-swapped pairs (Ultra: 3 of 23).
  Short failed runs slip through more often. Confident wording and self-preference show no consistent effect (small samples).
- **Mitigations help a little:** the rubric prompt adds +2.3 (Ultra) and +4.3 (Lightning) points of
  balanced accuracy, within the confidence intervals.
- **Armenian extension:** the Gemma 4 31B judge ranks translations like native speakers
  (Spearman ρ = 0.89 [0.86, 0.91]), better than chrF (0.78), Ultra (0.76) and Lightning (0.53).
  Raters agree with α = 0.775.

## Data

| Environment | Verifier | Tasks | Runs | Failures |
|---|---|---|---|---|
| Workplace assistant (27 tools: email, calendar, CRM, tasks, analytics) | final database state vs. gold actions | 130 | 230 | 36 |
| GSM8K (grade-school math) | `\boxed{}` answer, math-verify | 70 | 210 | 7 |
| AIME (competition math) | `\boxed{}` answer, math-verify | 30 | 61 | 4 |
| **Total** | | **230** | **501** | **47** |

Runs per agent: Lightning 228 (workplace 130, GSM8K 70, AIME 28), Ultra 186 (100, 70, 16),
Gemma 4 31B 87 (0, 70, 17). Gaps come from free-tier limits (see Limitations).

## Models

| Model | Size | Agent | Judge | Armenian | Provider |
|---|---|---|---|---|---|
| Nemotron 3 Ultra | 550B (55B active) | yes | yes | translator + judge | NVIDIA API |
| Gemma 4 31B | 31B | yes | yes | judge | Google AI Studio |
| Nemotron 3.5 Lightning | 30B (3B active) | yes | yes | translator + judge | NVIDIA API |
| Gemma 4 26B | 26B | no | no | translator | Google AI Studio |

All settings (model IDs, temperature 0, token limits, environments) are in
[`configs/config.yaml`](configs/config.yaml); the Armenian study uses [`configs/armenian.yaml`](configs/armenian.yaml).

Judges are zero-shot and use three formats ([`prompts/`](prompts/)):
**pointwise** (one run → PASS/FAIL + confidence 0–100 + reason),
**rubric** (the same after a checklist), and **pairwise** (two runs of one task → pick the better one).

## Repository layout

```
configs/      config.yaml (main study), armenian.yaml
data/
  trajectories.jsonl    501 agent runs with verifier labels (one JSON per line)
  raw/                  raw NeMo Gym rollouts (input to the converter)
  armenian/             FLORES-200 sample, translations, anonymized human ratings
prompts/      agent_math.yaml (agent), pointwise.txt, rubric.txt, pairwise.txt (judges), translation prompts
src/
  collect/convert.py    NeMo Gym rollouts -> data/trajectories.jsonl
  judge/                build judge jobs (prepare_*.py) and run them (run_judges.py, cached, resumable)
  analysis/             metrics, bootstrap, biases, mitigations (no API calls)
  armenian/             translation, chrF, judging, human-rating analysis, cost (see its README)
logs/
  frozen_501/           frozen trajectory set + exact judge job files (sha256 in manifest.json)
  parallel_jobs/        job splits used to run judges in parallel
results/
  judgments_gemma31_teammate.jsonl     Gemma 4 31B verdicts (pointwise + rubric)
  judgments.jsonl, lightning_new_*.jsonl, parallel/lightning_*.jsonl   Lightning verdicts
  judgments.jsonl, parallel/ultra_*.jsonl                             Ultra verdicts (incl. ultra_bias.jsonl)
  pairwise_lightning.jsonl, bias_lightning.jsonl                      bias experiments
  self_preference_501.json, gemma31_judge_results_501.csv
  armenian/             chrF, judge scores, correlations, rater agreement, cost
  plots/                figures
```

## Reproduce

### Analysis only (no API keys, no calls), about 1 minute
```bash
git clone https://github.com/AraksyaG/nlp_project.git && cd nlp_project
python3 src/analysis/ensemble_bootstrap.py data/trajectories.jsonl \
  results/judgments.jsonl results/judgments_gemma31_teammate.jsonl \
  results/lightning_new_*.jsonl results/parallel/*.jsonl \
  --output results/ensemble_bootstrap.json --bootstrap 2000 --seed 0
```
This prints accuracy, κ and false-approval rate per judge on the 498-run complete-case cohort.
The other scripts in `src/analysis/` (self-preference, length, confidence, position swap, pairwise)
also read only saved files. Armenian: `python src/armenian/analyze.py` and `python src/armenian/cost.py`.

### 1. Collect trajectories (NeMo Gym v0.7.0)
```bash
git clone --branch v0.7.0 https://github.com/NVIDIA-NeMo/Gym.git && cd Gym
uv venv --python 3.13.14 && source .venv/bin/activate && uv sync
# API key goes in Gym/env.yaml (gitignored), e.g. nvidia_api_key: ...
NV=$(grep nvidia_api_key env.yaml | awk '{print $2}')

# Terminal 1: start servers. Terminal 2: run tasks.
gym env start --resources-server workplace_assistant --model-type inference_provider \
  ++policy_base_url=https://integrate.api.nvidia.com/v1 \
  ++policy_model_name=nvidia/nemotron-3.5-lightning-30b-a3b ++policy_api_key=$NV
gym eval run --no-serve --agent workplace_assistant_simple_agent --input tasks/wp130.jsonl \
  --output results/wp_lightning.jsonl --temperature 0 --concurrency 2 \
  ++resume_from_cache=true ++route_failures_to_sidecar=true

# Math (GSM8K and AIME share the servers)
gym env start --benchmark gsm8k --model-type inference_provider ++policy_base_url=... ++policy_model_name=... ++policy_api_key=$NV
gym eval run --no-serve --agent gsm8k_math_with_judge_simple_agent --input tasks/gsm70.jsonl \
  --prompt-config ../nlp_project/prompts/agent_math.yaml --output results/gsm_lightning.jsonl \
  --temperature 0 --concurrency 2 --max-output-tokens 16384 ++resume_from_cache=true ++route_failures_to_sidecar=true
```
Task files are the first 130 / 70 / 30 rows of the workplace validation split, GSM8K (with
`expected_answer` cast to string) and AIME (`gym eval prepare --benchmark gsm8k|aime26`).
The math environment runs with `should_use_judge: false`, so grading is pure math-verify.

### 2. Convert to the shared format
```bash
python3 src/collect/convert.py --env workplace --input data/raw/wp_lightning.jsonl   # appends to data/trajectories.jsonl
```

### 3. Run the judges
```bash
export NVIDIA_API_KEY=...   # or GEMINI_API_KEY with --provider google
python3 src/judge/run_judges.py --input logs/frozen_501/ultra_standard.jsonl \
  --output results/parallel/ultra.jsonl --provider nvidia \
  --model nvidia/nemotron-3-ultra-550b-a55b --execute --max-new-calls 1000
```
Without `--execute` it is a dry run. Responses are cached by request hash in `logs/judge_cache/`
(gitignored), and runs skip jobs already in the output file, so re-running only does missing jobs.

## Limitations
- Only 47 failures (9.4%), so failure-related metrics have wide confidence intervals.
- Unbalanced design from free-tier limits: Gemma has no workplace runs (Google daily quota),
  and some AIME runs timed out (61 of 90 kept).
- One zero-shot prompt per format, one seed, temperature 0, two task types.
- The same models are agents and judges (only 2 failed Gemma-agent runs, so self-preference is under-powered).
- A few judge calls failed on overloaded endpoints (HTTP 503/timeouts): 498 of 501 runs have every verdict.
- Armenian study: one language pair, 100 sentences, 4 raters on 150 items.
- No training (GRPO with a judge reward is future work; our results predict reward hacking).



Report and presentation are included in the submission zip (`Final_Project_GroupX.zip`).
