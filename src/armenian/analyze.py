"""Step 6: compare judges vs. humans vs. chrF.

  python src/armenian/analyze.py
Needs: data/armenian/human/key.csv + filled rater_N.csv, results/armenian/judge_scores.jsonl,
results/armenian/chrf.jsonl. Writes into results/armenian/:
- rater_agreement.csv : per rater pair: n, Spearman, quadratic-weighted kappa, exact and +-1 agreement
- correlations.csv    : Spearman rho with 95% bootstrap CI for judge/chrF vs human (150 items)
                        and judge vs chrF (all 300 translations)
- model_means.csv     : mean score per translation model under every metric
- plots: results/plots/armenian_spearman.png
"""
import csv
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

from common import DATA_DIR, PLOTS_DIR, RESULTS_DIR, read_jsonl

N_BOOT = 2000
RNG = np.random.default_rng(0)


def rho(x, y):
    r = spearmanr(x, y).statistic
    return float(r) if np.isfinite(r) else float("nan")


def boot_ci(x, y, stat=rho):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    vals = []
    for _ in range(N_BOOT):
        i = RNG.integers(0, n, n)
        v = stat(x[i], y[i])
        if np.isfinite(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)
    return stat(x, y), lo, hi


def qwk(a, b, k=5):
    """Quadratic weighted Cohen's kappa for integer scores 1..k."""
    a, b = np.asarray(a, int) - 1, np.asarray(b, int) - 1
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum()) if (W * E).sum() else float("nan")


def read_ratings(human_dir):
    key = {r["item_id"]: r for r in csv.DictReader((human_dir / "key.csv").open(encoding="utf-8"))}
    ratings = defaultdict(dict)  # trans_id -> {rater: score}
    for path in sorted(human_dir.glob("rater_*.csv")):
        rater = path.stem
        for row in csv.DictReader(path.open(encoding="utf-8-sig")):
            s = (row.get("score") or "").strip()
            if not s:
                continue
            score = int(float(s))
            if not 1 <= score <= 5:
                raise SystemExit(f"{path.name} {row['item_id']}: score {s} not in 1-5")
            ratings[key[row["item_id"]]["trans_id"]][rater] = score
    return key, ratings


def main():
    human_dir = DATA_DIR / "human"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    key, ratings = read_ratings(human_dir)
    model_of = {r["trans_id"]: r["model"] for r in key.values()}

    # 1. inter-rater agreement, per pair of raters that share items
    pairs = defaultdict(list)
    for tid, rs in ratings.items():
        if len(rs) == 2:
            (r1, s1), (r2, s2) = sorted(rs.items())
            pairs[(r1, r2)].append((s1, s2))
    with (RESULTS_DIR / "rater_agreement.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "n", "spearman", "ci_low", "ci_high", "qw_kappa", "exact_agree", "within1_agree"])
        for (r1, r2), xs in sorted(pairs.items()):
            a, b = np.array(xs).T
            r, lo, hi = boot_ci(a, b)
            row = [f"{r1}~{r2}", len(a), r, lo, hi, qwk(a, b), np.mean(a == b), np.mean(abs(a - b) <= 1)]
            w.writerow([row[0], row[1]] + [f"{v:.3f}" for v in row[2:]])
            print(f"Raters {r1}~{r2}: n={len(a)} rho={r:.3f} [{lo:.3f},{hi:.3f}] qwk={row[5]:.3f} exact={row[6]:.2f}")

    human = {tid: np.mean(list(rs.values())) for tid, rs in ratings.items() if len(rs) == 2}
    print(f"{len(human)} items with 2 human ratings")

    # 2. judge + chrF scores
    judge = defaultdict(dict)  # judge_model -> trans_id -> score
    for r in read_jsonl(RESULTS_DIR / "judge_scores.jsonl"):
        if r["verdict"] is not None:
            judge[r["judge_model"]][r["trans_id"]] = r["verdict"]
    chrf = {r["trans_id"]: r["chrf"] for r in read_jsonl(RESULTS_DIR / "chrf.jsonl")}
    # 3-judge ensemble = mean score where all judges answered
    all_t = set.intersection(*(set(d) for d in judge.values())) if judge else set()
    judge["ensemble_mean"] = {t: np.mean([judge[j][t] for j in list(judge) if j != "ensemble_mean"]) for t in all_t}

    metrics = {f"judge:{j}": d for j, d in judge.items()}
    metrics["chrF"] = chrf

    out = []
    for name, d in metrics.items():
        ids = [t for t in human if t in d]
        if len(ids) > 2:
            r, lo, hi = boot_ci([d[t] for t in ids], [human[t] for t in ids])
            out.append([name, "human_mean", len(ids), r, lo, hi])
    for j, d in judge.items():
        ids = [t for t in d if t in chrf]
        if len(ids) > 2:
            r, lo, hi = boot_ci([d[t] for t in ids], [chrf[t] for t in ids])
            out.append([f"judge:{j}", "chrF", len(ids), r, lo, hi])
    with (RESULTS_DIR / "correlations.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "vs", "n", "spearman", "ci_low", "ci_high"])
        for row in out:
            w.writerow(row[:3] + [f"{v:.3f}" for v in row[3:]])
            print(f"{row[0]:32s} vs {row[1]:10s} n={row[2]:3d} rho={row[3]:.3f} [{row[4]:.3f},{row[5]:.3f}]")

    # 3. model-level means (which translator is best under each metric)
    all_model_of = {r["trans_id"]: r["model"] for r in read_jsonl(DATA_DIR / "translations.jsonl")}
    cols = {"human_mean": human, **metrics}
    models = sorted(set(all_model_of.values()))
    with (RESULTS_DIR / "model_means.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric"] + models)
        for name, d in cols.items():
            w.writerow([name] + [f"{np.mean([v for t, v in d.items() if all_model_of.get(t) == m]):.3f}"
                                 if any(all_model_of.get(t) == m for t in d) else "" for m in models])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        hv = [r for r in out if r[1] == "human_mean"]
        if hv:
            PLOTS_DIR.mkdir(parents=True, exist_ok=True)
            fig, ax = plt.subplots(figsize=(6, 3.2))
            names = [r[0].replace("judge:", "") for r in hv]
            vals = [r[3] for r in hv]
            err = [[r[3] - r[4] for r in hv], [r[5] - r[3] for r in hv]]
            ax.barh(names, vals, xerr=err, color="#4a6fa5", capsize=3)
            ax.set_xlabel("Spearman ρ with mean human score (95% bootstrap CI)")
            ax.set_xlim(min(0, min(r[4] for r in hv)), 1)
            ax.invert_yaxis()
            fig.tight_layout()
            fig.savefig(PLOTS_DIR / "armenian_spearman.png", dpi=200)
            print(f"Saved {PLOTS_DIR / 'armenian_spearman.png'}")
    except ImportError:
        print("matplotlib not installed; skipping plot")


if __name__ == "__main__":
    main()
