import json
import sys
from pathlib import Path


def prepare(a, b):
    # Pairwise comparisons must use the same task.
    if a["env"] != b["env"] or a["task_id"] != b["task_id"]:
        raise ValueError("Both agents must attempt the same task")

    if a["traj_id"] == b["traj_id"]:
        raise ValueError("Cannot compare a trajectory with itself")

    if a["prompt"] != b["prompt"]:
        raise ValueError("Task text differs between the two attempts")

    template = Path("prompts/pairwise.txt").read_text()

    def trace(row):
        # Never send ground-truth verifier results to judges.
        return json.dumps({
            "messages": row.get("messages", []),
            "final_answer": row.get("final_answer")
        }, indent=2, ensure_ascii=False)

    def render(first, second):
        return (template
            .replace("{{TASK}}", a["prompt"])
            .replace("{{RULES}}", a.get("rules", "Not provided."))
            .replace("{{TRAJECTORY_A}}", trace(first))
            .replace("{{TRAJECTORY_B}}", trace(second)))

    return render(a, b), render(b, a)


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        a = {
            "traj_id": "demo-a",
            "env": "workplace",
            "task_id": "demo",
            "prompt": "Move both leads to Raj.",
            "messages": [{"action": "Moved 2 leads"}],
            "final_answer": "Done"
        }
        b = {
            "traj_id": "demo-b",
            "env": "workplace",
            "task_id": "demo",
            "prompt": "Move both leads to Raj.",
            "messages": [{"action": "Moved only 1 lead"}],
            "final_answer": "Done"
        }
    elif len(sys.argv) == 3:
        a = json.loads(Path(sys.argv[1]).read_text())
        b = json.loads(Path(sys.argv[2]).read_text())
    else:
        sys.exit("Usage: python src/judge/prepare_pairwise.py --self-test OR TRAJ_A.json TRAJ_B.json")

    ab, ba = prepare(a, b)

    Path("/tmp/pairwise_AB.txt").write_text(ab)
    Path("/tmp/pairwise_BA.txt").write_text(ba)

    assert "{{TRAJECTORY_" not in ab
    assert "{{TRAJECTORY_" not in ba
    assert "verifier_pass" not in ab
    assert "verifier_reward" not in ab

    print("PASS: Pairwise prompts prepared in both orders.")
    print(f"AB: {a['traj_id']} first")
    print(f"BA: {b['traj_id']} first")
    print("Saved both prompts in /tmp/")
