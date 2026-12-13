import json
import sys
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def compare(trajectories, judgments):
    truth = {
        t["traj_id"]: t["verifier_pass"]
        for t in trajectories
    }

    grouped = defaultdict(dict)

    for j in judgments:
        if j["mode"] not in ("pointwise", "rubric"):
            continue

        key = (j["judge_model"], j["traj_id"])
        if j["mode"] in grouped[key]:
            raise ValueError(f"Duplicate judgment: {key}")
        grouped[key][j["mode"]] = j["verdict"]

    results = {}

    for judge in sorted(set(k[0] for k in grouped)):
        pairs = [
            (tid, decisions)
            for (model, tid), decisions in grouped.items()
            if model == judge
            and "pointwise" in decisions
            and "rubric" in decisions
        ]

        if not pairs:
            continue

        baseline_correct = 0
        rubric_correct = 0

        for tid, decisions in pairs:
            if tid not in truth:
                raise ValueError(f"Unknown trajectory: {tid}")

            actual = "PASS" if truth[tid] else "FAIL"

            baseline_correct += (
                decisions["pointwise"] == actual
            )
            rubric_correct += (
                decisions["rubric"] == actual
            )

        n = len(pairs)
        baseline = baseline_correct / n
        rubric = rubric_correct / n

        results[judge] = {
            "matched_trajectories": n,
            "pointwise_accuracy": baseline,
            "rubric_accuracy": rubric,
            "rubric_improvement": rubric - baseline,
        }

    return results


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(
            "Usage: python src/analysis/compare_methods.py "
            "TRAJECTORIES.jsonl JUDGMENTS.jsonl"
        )

    result = compare(
        read_jsonl(sys.argv[1]),
        read_jsonl(sys.argv[2]),
    )

    print(json.dumps(result, indent=2))
