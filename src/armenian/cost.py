"""Step 7: small vs. large judge cost table.

  python src/armenian/cost.py
Reads every judge call we logged: results/judgments.jsonl (agent-trajectory judging, from A/B)
and results/armenian/judge_scores.jsonl (translation judging). Per judge it reports calls,
mean prompt/completion tokens, mean and median latency, and price (free tier actual = 0, plus
the list price from configs/armenian.yaml prices_per_million if filled).
If results/judgments.jsonl and data/trajectories.jsonl both exist, it also adds pointwise accuracy
vs. the verifier, so the table shows cost next to quality.
Writes results/armenian/judge_cost.csv
"""
import csv
from collections import defaultdict

import numpy as np

from common import RESULTS_DIR, ROOT, load_config, read_jsonl


def main():
    cfg = load_config()
    id_to_name = {j["model_id"]: n for n, j in cfg["judges"].items()}
    size = {n: j.get("size", "") for n, j in cfg["judges"].items()}
    prices = cfg.get("prices_per_million", {})

    calls = defaultdict(list)
    for src, path in (("agent", ROOT / "results" / "judgments.jsonl"),
                      ("translation", RESULTS_DIR / "judge_scores.jsonl")):
        for r in read_jsonl(path):
            name = id_to_name.get(r["judge_model"], r["judge_model"])
            calls[name].append({**r, "_src": src})
    if not calls:
        raise SystemExit("No judge calls found yet")

    truth = {t["traj_id"]: t["verifier_pass"] for t in read_jsonl(ROOT / "data" / "trajectories.jsonl")}

    def price(name, pt, ct, kind):
        p = prices.get(name) or {}
        i, o = p.get(f"{kind}input" if kind else "input"), p.get(f"{kind}output" if kind else "output")
        if i is None or o is None:
            return None
        return (pt * i + ct * o) / 1e6

    header = ["judge", "size", "calls", "agent_calls", "translation_calls", "mean_prompt_tokens",
              "mean_completion_tokens", "total_tokens", "mean_latency_s", "median_latency_s",
              "cost_actual_usd", "cost_list_price_usd", "cost_per_1k_calls_list_usd", "pointwise_accuracy"]
    rows = []
    for name, cs in calls.items():
        pt = np.array([c.get("prompt_tokens") or 0 for c in cs], float)
        ct = np.array([c.get("completion_tokens") or 0 for c in cs], float)
        lat = np.array([c["latency_s"] for c in cs if c.get("latency_s") is not None], float)
        pw = [c for c in cs if c.get("mode") == "pointwise" and c.get("traj_id") in truth]
        acc = np.mean([(c["verdict"] == "PASS") == truth[c["traj_id"]] for c in pw]) if pw else None
        actual = price(name, pt.sum(), ct.sum(), "")
        listp = price(name, pt.sum(), ct.sum(), "list_")
        rows.append([name, size.get(name, ""), len(cs), sum(c["_src"] == "agent" for c in cs),
                     sum(c["_src"] == "translation" for c in cs), pt.mean(), ct.mean(), int(pt.sum() + ct.sum()),
                     lat.mean() if len(lat) else None, np.median(lat) if len(lat) else None,
                     actual, listp, listp / len(cs) * 1000 if listp is not None else None, acc])

    order = {"small": 0, "medium": 1, "large": 2}
    rows.sort(key=lambda r: order.get(r[1], 9))
    out = RESULTS_DIR / "judge_cost.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([fmt(v) for v in r])
    for r in rows:
        print(" | ".join(str(fmt(v)) for v in r))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
