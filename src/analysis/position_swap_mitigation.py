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


def analyze(trajectories, judgments):
    truth = {t["traj_id"]: t["verifier_pass"] for t in trajectories}
    groups = defaultdict(dict)

    for j in judgments:
        if j["mode"] != "pairwise":
            continue

        key = (j["judge_model"], j["pair_id"])
        order = j["order"]

        if order in groups[key]:
            raise ValueError(f"Duplicate order: {key}, {order}")

        groups[key][order] = j

    results = defaultdict(lambda: {
        "n": 0, "baseline_correct": 0,
        "accepted": 0, "accepted_correct": 0
    })

    for (judge, pair_id), versions in groups.items():
        if set(versions) != {"AB", "BA"}:
            continue

        ab, ba = versions["AB"], versions["BA"]

        if (ab["traj_a_id"] != ba["traj_b_id"]
                or ab["traj_b_id"] != ba["traj_a_id"]):
            raise ValueError(f"Invalid swapped pair: {pair_id}")

        a, b = ab["traj_a_id"], ab["traj_b_id"]

        if a not in truth or b not in truth:
            raise ValueError("Unknown trajectory ID")

        # Only compare pairs with a verifiable winner.
        if truth[a] == truth[b]:
            continue

        correct_winner = a if truth[a] else b

        def chosen(row):
            verdict = row["verdict"]
            if verdict == "A":
                return row["traj_a_id"]
            if verdict == "B":
                return row["traj_b_id"]
            if verdict == "TIE":
                return None
            raise ValueError("Invalid verdict")

        winner_ab = chosen(ab)
        winner_ba = chosen(ba)

        r = results[judge]
        r["n"] += 1
        r["baseline_correct"] += winner_ab == correct_winner

        # Accept only consistent non-TIE preferences.
        if winner_ab is not None and winner_ab == winner_ba:
            r["accepted"] += 1
            r["accepted_correct"] += winner_ab == correct_winner

    output = {}

    for judge, r in results.items():
        n = r["n"]
        accepted = r["accepted"]

        output[judge] = {
            "matched_pairs": n,
            "baseline_AB_accuracy": r["baseline_correct"] / n,
            "swap_consensus_coverage": accepted / n,
            "swap_consensus_accuracy_when_decided": (
                r["accepted_correct"] / accepted
                if accepted else None
            ),
            "swap_consensus_correct_per_total": (
                r["accepted_correct"] / n
            ),
        }

    return output


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(
            "Usage: python src/analysis/position_swap_mitigation.py "
            "TRAJECTORIES.jsonl JUDGMENTS.jsonl"
        )

    result = analyze(
        read_jsonl(sys.argv[1]),
        read_jsonl(sys.argv[2])
    )
    print(json.dumps(result, indent=2))
