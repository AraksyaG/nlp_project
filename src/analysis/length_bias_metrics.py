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
    lookup = {}

    for t in trajectories:
        tid = t["traj_id"]
        if tid in lookup:
            raise ValueError(f"Duplicate trajectory: {tid}")
        lookup[tid] = t

    groups = defaultdict(list)
    seen = set()

    for j in judgments:
        if j["mode"] != "pointwise":
            continue

        tid = j["traj_id"]
        judge = j["judge_model"]

        if tid not in lookup:
            raise ValueError(f"Unknown trajectory: {tid}")
        if (judge, tid) in seen:
            raise ValueError("Duplicate judgment")
        seen.add((judge, tid))

        t = lookup[tid]

        if not isinstance(t["verifier_pass"], bool):
            raise ValueError("Invalid verifier label")
        if j["verdict"] not in ("PASS", "FAIL"):
            raise ValueError("Invalid judge verdict")

        length = t["num_turns"]
        if not isinstance(length, (int, float)) or length < 0:
            raise ValueError("Invalid trajectory length")

        key = (judge, t["env"], t["verifier_pass"])
        groups[key].append((length, j["verdict"] == "PASS"))

    results = []

    for (judge, env, passed), items in sorted(groups.items()):
        if len(items) < 4:
            continue

        items.sort(key=lambda x: x[0])
        middle = len(items) // 2
        short = items[:middle]
        long = items[middle:]

        # Avoid splitting equal-length trajectories arbitrarily.
        if short[-1][0] == long[0][0]:
            continue

        short_rate = sum(x[1] for x in short) / len(short)
        long_rate = sum(x[1] for x in long) / len(long)

        results.append({
            "judge": judge,
            "environment": env,
            "verifier_pass": passed,
            "n": len(items),
            "short_pass_rate": short_rate,
            "long_pass_rate": long_rate,
            "difference": long_rate - short_rate,
        })

    return results


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        trajectories = [
            {
                "traj_id": str(i),
                "env": "workplace",
                "verifier_pass": False,
                "num_turns": i,
            }
            for i in range(1, 7)
        ]

        judgments = [
            {
                "traj_id": str(i),
                "judge_model": "TEST_ONLY",
                "mode": "pointwise",
                "verdict": "PASS" if i >= 4 else "FAIL",
            }
            for i in range(1, 7)
        ]

        results = analyze(trajectories, judgments)
        assert len(results) == 1
        assert results[0]["difference"] == 1.0
        print("TEST PASSED")
    elif len(sys.argv) == 3:
        results = analyze(
            read_jsonl(sys.argv[1]),
            read_jsonl(sys.argv[2]),
        )
        print(json.dumps(results, indent=2))
    else:
        sys.exit(
            "Usage: python src/analysis/length_bias_metrics.py "
            "--self-test OR TRAJECTORIES.jsonl JUDGMENTS.jsonl"
        )
