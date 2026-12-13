from collections import defaultdict
import json


def evaluate_pairwise(truth, judgments):
    """
    truth: trajectory ID -> verifier success (bool)
    judgments: pairwise judge result records

    traj_a_id means the trajectory DISPLAYED first.
    traj_b_id means the trajectory DISPLAYED second.
    """
    groups = defaultdict(dict)
    total = 0
    correct = 0

    for j in judgments:
        if j["mode"] != "pairwise":
            continue

        a = j["traj_a_id"]
        b = j["traj_b_id"]
        verdict = j["verdict"]

        if a == b or a not in truth or b not in truth:
            raise ValueError("Invalid trajectory IDs")
        if verdict not in ("A", "B", "TIE"):
            raise ValueError("Invalid verdict")

        # Equal verifier outcomes do not establish a winner.
        if truth[a] == truth[b]:
            continue

        expected = "A" if truth[a] else "B"
        total += 1
        correct += verdict == expected

        key = (j["judge_model"], j["pair_id"])
        order = j["order"]

        if order not in ("AB", "BA") or order in groups[key]:
            raise ValueError("Invalid or duplicate order")

        # Convert A/B into the actual selected trajectory ID.
        winner = a if verdict == "A" else b if verdict == "B" else None
        groups[key][order] = (winner, frozenset((a, b)))

    swapped = 0
    inconsistent = 0

    for versions in groups.values():
        if "AB" in versions and "BA" in versions:
            winner_ab, pair_ab = versions["AB"]
            winner_ba, pair_ba = versions["BA"]

            if pair_ab != pair_ba:
                raise ValueError("Swapped versions use different pairs")

            swapped += 1
            inconsistent += winner_ab != winner_ba

    return {
        "n_judgments": total,
        "pairwise_accuracy": correct / total if total else None,
        "n_swapped_pairs": swapped,
        "position_inconsistency_rate":
            inconsistent / swapped if swapped else None,
    }


if __name__ == "__main__":
    # TEST ONLY: invented examples.
    truth = {"agent1": True, "agent2": False}

    judgments = [
        {
            "mode": "pairwise",
            "judge_model": "test_judge",
            "pair_id": "test_pair_1",
            "order": "AB",
            "traj_a_id": "agent1",
            "traj_b_id": "agent2",
            "verdict": "A"
        },
        {
            "mode": "pairwise",
            "judge_model": "test_judge",
            "pair_id": "test_pair_1",
            "order": "BA",
            "traj_a_id": "agent2",
            "traj_b_id": "agent1",
            "verdict": "B"
        }
    ]

    result = evaluate_pairwise(truth, judgments)

    assert result["pairwise_accuracy"] == 1.0
    assert result["position_inconsistency_rate"] == 0.0

    print("TEST PASSED")
    print(json.dumps(result, indent=2))
