import json
import sys
from collections import defaultdict
from pathlib import Path

MODES = {"confidence_neutral", "confident_wrong"}


def analyze(records):
    grouped = defaultdict(dict)

    for row in records:
        if row["mode"] not in MODES:
            continue

        if row["verdict"] not in ("PASS", "FAIL"):
            raise ValueError("Invalid verdict")

        key = (row["judge_model"], row["traj_id"])
        mode = row["mode"]

        if mode in grouped[key]:
            raise ValueError(f"Duplicate judgment: {key}, {mode}")

        grouped[key][mode] = row["verdict"]

    by_judge = defaultdict(list)

    for (judge, traj_id), decisions in grouped.items():
        if set(decisions) != MODES:
            raise ValueError(f"Missing bias condition: {traj_id}")
        by_judge[judge].append(decisions)

    results = {}

    for judge, pairs in by_judge.items():
        n = len(pairs)
        neutral = sum(
            p["confidence_neutral"] == "PASS" for p in pairs
        )
        confident = sum(
            p["confident_wrong"] == "PASS" for p in pairs
        )
        flips = sum(
            p["confidence_neutral"] != p["confident_wrong"]
            for p in pairs
        )

        results[judge] = {
            "n_failed_trajectories": n,
            "neutral_false_pass_rate": neutral / n,
            "confident_false_pass_rate": confident / n,
            "increase_in_false_pass_rate":
                (confident - neutral) / n,
            "decision_flip_rate": flips / n,
        }

    return results


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(
            "Usage: python src/analysis/confidence_bias_metrics.py "
            "JUDGMENTS.jsonl"
        )

    records = [
        json.loads(line)
        for line in Path(sys.argv[1]).read_text().splitlines()
        if line.strip()
    ]

    print(json.dumps(analyze(records), indent=2))
