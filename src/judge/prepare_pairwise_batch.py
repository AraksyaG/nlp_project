import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

from prepare_pairwise import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="/tmp/pairwise_jobs.jsonl")
    parser.add_argument("--max-pairs", type=int, default=30)
    args = parser.parse_args()

    if args.max_pairs < 1:
        parser.error("--max-pairs must be positive")

    rows = [
        json.loads(line)
        for line in Path(args.input).read_text().splitlines()
        if line.strip()
    ]

    groups = defaultdict(list)

    for row in rows:
        required = (
            "traj_id", "env", "task_id", "prompt",
            "messages", "verifier_pass"
        )
        if any(key not in row for key in required):
            raise ValueError("Missing required trajectory fields")
        if not isinstance(row["verifier_pass"], bool):
            raise ValueError("verifier_pass must be boolean")

        groups[(row["env"], row["task_id"], row["prompt"])].append(row)

    jobs = []
    pair_count = 0

    for group_key in sorted(groups):
        group = sorted(groups[group_key], key=lambda x: x["traj_id"])

        for a, b in itertools.combinations(group, 2):
            if a["verifier_pass"] == b["verifier_pass"]:
                continue

            if a["traj_id"] == b["traj_id"]:
                continue

            if (a.get("policy_model") and
                    a.get("policy_model") == b.get("policy_model")):
                continue

            pair_key = "|".join(sorted((a["traj_id"], b["traj_id"])))
            pair_id = hashlib.sha256(
                pair_key.encode()
            ).hexdigest()[:16]

            ab, ba = prepare(a, b)

            for order, first, second, prompt in [
                ("AB", a, b, ab),
                ("BA", b, a, ba),
            ]:
                jobs.append({
                    "traj_id": f"pair_{pair_id}_{order}",
                    "pair_id": pair_id,
                    "order": order,
                    "traj_a_id": first["traj_id"],
                    "traj_b_id": second["traj_id"],
                    "mode": "pairwise",
                    "prompt": prompt,
                })

            pair_count += 1

            if pair_count >= args.max_pairs:
                break

        if pair_count >= args.max_pairs:
            break

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(job) + "\n" for job in jobs)
    )

    print(f"Pairs selected: {pair_count}")
    print(f"Judge jobs prepared: {len(jobs)}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
