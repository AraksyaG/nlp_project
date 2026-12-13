"""Convert NeMo Gym rollout files into our shared data/trajectories.jsonl format.

Usage:
  python src/collect/convert.py --env workplace --input ROLLOUTS.jsonl --output data/trajectories.jsonl
Appends to --output and skips traj_ids that are already there, so it is safe to re-run.
"""
import argparse
import json
from datetime import date
from pathlib import Path

ENV_PREFIX = {"workplace": "wp", "gsm8k": "gsm", "aime": "aime", "mcqa": "mcqa"}
KEEP = ("type", "name", "arguments", "output", "content")  # what the judge may see


def short_model(model_id):
    # "google/gemma-4-26b-a4b-it:free" -> "gemma-4-26b-a4b-it"
    return model_id.split("/")[-1].replace(":free", "")


def text_of(message):
    # A Gym message's content is a list of parts; keep only the text parts.
    return "".join(p.get("text", "") for p in message.get("content", []) if isinstance(p, dict))


def convert(row, env):
    inputs = row["responses_create_params"]["input"]
    output = row["response"]["output"]
    usage = row["response"].get("usage") or {}
    model = short_model(row["response"]["model"])
    task_id = f"{ENV_PREFIX[env]}_{row['_ng_task_index']:04d}"

    messages = []
    for step in output:
        item = {k: step[k] for k in KEEP if k in step}
        if step["type"] == "message":
            item["content"] = text_of(step)
        messages.append(item)

    final_texts = [m["content"] for m in messages if m["type"] == "message"]
    reward = float(row["reward"])

    return {
        "traj_id": f"{task_id}_{model}",
        "env": env,
        "task_id": task_id,
        "policy_model": model,
        "prompt": "\n".join(str(m["content"]) for m in inputs if m.get("role") == "user"),
        "rules": "\n".join(str(m["content"]) for m in inputs if m.get("role") == "system"),
        "messages": messages,
        "final_answer": final_texts[-1] if final_texts else None,
        "num_turns": sum(step["type"] in ("function_call", "message") for step in output),
        "num_tokens": usage.get("output_tokens"),
        "num_chars": len(json.dumps(messages, ensure_ascii=False)),  # length the judge sees
        "verifier_reward": reward,
        "verifier_pass": reward == 1.0,
        "run_date": date.today().isoformat(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True, choices=ENV_PREFIX)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/trajectories.jsonl")
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if out.exists():
        seen = {json.loads(line)["traj_id"] for line in out.read_text().splitlines() if line.strip()}

    added = skipped = 0
    with open(args.input) as f, out.open("a") as g:
        for line in f:
            if not line.strip():
                continue
            traj = convert(json.loads(line), args.env)
            if traj["traj_id"] in seen:
                skipped += 1
                continue
            g.write(json.dumps(traj, ensure_ascii=False) + "\n")
            seen.add(traj["traj_id"])
            added += 1

    print(f"Added {added}, skipped {skipped} duplicates -> {out}")


if __name__ == "__main__":
    main()
