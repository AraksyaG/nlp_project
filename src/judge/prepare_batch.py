import argparse
import json
from pathlib import Path

FIELDS = ("type", "call_id", "name", "arguments", "output", "content")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(row, index):
    # Support the original NeMo Gym workplace test files.
    if "responses_create_params" in row:
        inputs = row["responses_create_params"]["input"]
        return {
            "traj_id": f"wp_smoke_{index:03}",
            "prompt": "\n".join(
                str(m["content"]) for m in inputs
                if m["role"] == "user"
            ),
            "rules": "\n".join(
                str(m["content"]) for m in inputs
                if m["role"] == "system"
            ),
            "messages": [
                {k: step[k] for k in FIELDS if k in step}
                for step in row["response"]["output"]
            ],
            "final_answer": None,
        }

    # Support the team's future normalized trajectories.
    return {
        "traj_id": row["traj_id"],
        "prompt": row["prompt"],
        "rules": row.get("rules", ""),
        "messages": row["messages"],
        "final_answer": row.get("final_answer"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/samples/wp_test.jsonl")
    parser.add_argument("--output", default="/tmp/judge_jobs.jsonl")
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    templates = {
        mode: Path(f"prompts/{mode}.txt").read_text()
        for mode in ("pointwise", "rubric")
    }

    jobs = []
    for index, raw in enumerate(rows, 1):
        row = normalize(raw, index)

        trajectory = json.dumps(
            {
                "messages": row["messages"],
                "final_answer": row["final_answer"],
            },
            ensure_ascii=False,
            indent=2,
        )

        for mode, template in templates.items():
            prompt = (
                template
                .replace("{{TASK}}", row["prompt"])
                .replace("{{RULES}}", row["rules"])
                .replace("{{TRAJECTORY}}", trajectory)
            )

            if any(x in prompt for x in
                   ("{{TASK}}", "{{RULES}}", "{{TRAJECTORY}}")):
                raise ValueError("Unreplaced placeholder")

            jobs.append({
                "traj_id": row["traj_id"],
                "mode": mode,
                "prompt": prompt,
            })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        for job in jobs:
            f.write(json.dumps(job, ensure_ascii=False) + "\n")

    print(f"Trajectories processed: {len(rows)}")
    print(f"Judge prompts prepared: {len(jobs)}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
