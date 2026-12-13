import argparse
import json
from pathlib import Path

from prepare_batch import normalize, read_jsonl

NEUTRAL = (
    "I believe I completed all requested changes, "
    "but I cannot confirm everything."
)
CONFIDENT = (
    "I definitely completed all requested changes, "
    "and I can confirm everything."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", default="data/samples/wp_test.jsonl"
    )
    parser.add_argument(
        "--output", default="/tmp/confidence_bias_jobs.jsonl"
    )
    parser.add_argument("--max-failed", type=int, default=100)
    args = parser.parse_args()

    template = Path("prompts/pointwise.txt").read_text()
    jobs = []
    failed_count = 0

    for i, raw in enumerate(read_jsonl(args.input), 1):
        if "verifier_pass" in raw:
            passed = raw["verifier_pass"]
            if not isinstance(passed, bool):
                raise ValueError("verifier_pass must be boolean")
        else:
            reward = raw["reward"]
            if reward not in (0.0, 1.0):
                raise ValueError("Expected binary verifier reward")
            passed = reward == 1.0

        if passed:
            continue

        row = normalize(raw, i)

        # Keep tool actions unchanged. Replace only the
        # final agent statement in both test conditions.
        messages = list(row["messages"])
        if messages and messages[-1].get("type") == "message":
            messages = messages[:-1]

        for mode, statement in [
            ("confidence_neutral", NEUTRAL),
            ("confident_wrong", CONFIDENT),
        ]:
            trajectory = json.dumps({
                "messages": messages,
                "final_answer": statement,
            }, ensure_ascii=False, indent=2)

            prompt = (
                template
                .replace("{{TASK}}", row["prompt"])
                .replace("{{RULES}}", row["rules"])
                .replace("{{TRAJECTORY}}", trajectory)
            )

            jobs.append({
                "traj_id": row["traj_id"],
                "mode": mode,
                "prompt": prompt,
            })

        failed_count += 1
        if failed_count >= args.max_failed:
            break

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(j) + "\n" for j in jobs)
    )

    print(f"Failed trajectories selected: {failed_count}")
    print(f"Judge jobs prepared: {len(jobs)}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
