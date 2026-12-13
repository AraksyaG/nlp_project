import json
import sys
from collections import defaultdict
from pathlib import Path

from pairwise_metrics import evaluate_pairwise


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def main():
    if len(sys.argv) != 3:
        sys.exit(
            "Usage: python src/analysis/evaluate_pairwise_saved.py "
            "TRAJECTORIES.jsonl JUDGMENTS.jsonl"
        )

    trajectories = read_jsonl(sys.argv[1])
    judgments = read_jsonl(sys.argv[2])

    truth = {}
    for row in trajectories:
        tid = row["traj_id"]
        if tid in truth:
            raise ValueError(f"Duplicate trajectory: {tid}")
        if not isinstance(row["verifier_pass"], bool):
            raise ValueError(f"Invalid verifier label: {tid}")
        truth[tid] = row["verifier_pass"]

    groups = defaultdict(list)

    for judgment in judgments:
        if judgment["mode"] == "pairwise":
            groups[judgment["judge_model"]].append(judgment)

    if not groups:
        raise ValueError("No pairwise judgments found")

    for judge, records in sorted(groups.items()):
        result = evaluate_pairwise(truth, records)

        print(f"\nJudge: {judge}")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
