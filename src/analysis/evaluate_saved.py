import json
import sys
from collections import defaultdict
from pathlib import Path

from metrics import evaluate


def read_jsonl(filename):
    return [
        json.loads(line)
        for line in Path(filename).read_text().splitlines()
        if line.strip()
    ]


def main():
    if len(sys.argv) != 3:
        sys.exit(
            "Usage: python src/analysis/evaluate_saved.py "
            "TRAJECTORIES.jsonl JUDGMENTS.jsonl"
        )

    trajectories = read_jsonl(sys.argv[1])
    judgments = read_jsonl(sys.argv[2])

    # Map each trajectory ID to its actual verifier outcome.
    truth = {}
    for t in trajectories:
        tid = t["traj_id"]
        if tid in truth:
            raise ValueError(f"Duplicate trajectory ID: {tid}")
        label = t["verifier_pass"]
        if not isinstance(label, bool):
            raise ValueError(f"Invalid verifier_pass for {tid}")
        truth[tid] = "PASS" if label else "FAIL"

    # Organize judge decisions by model and judging method.
    groups = defaultdict(lambda: ([], [], []))
    seen = set()

    for j in judgments:
        mode = j["mode"]

        # Pairwise comparisons need separate evaluation logic.
        if mode == "pairwise":
            continue

        tid = j["traj_id"]
        judge = j["judge_model"]
        key = (tid, judge, mode)

        if tid not in truth:
            raise ValueError(f"Unknown trajectory ID: {tid}")
        if key in seen:
            raise ValueError(f"Duplicate judgment: {key}")
        seen.add(key)

        actual, predicted, confidences = groups[(judge, mode)]
        actual.append(truth[tid])
        predicted.append(j["verdict"])
        confidences.append(float(j["confidence"]))

    if not groups:
        raise ValueError("No pointwise-style judgments found")

    for (judge, mode), (actual, predicted, conf) in sorted(groups.items()):
        result = evaluate(actual, predicted, conf)
        print(f"\nJudge: {judge} | Method: {mode}")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
