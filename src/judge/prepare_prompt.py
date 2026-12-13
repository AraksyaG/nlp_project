import json
import sys
from pathlib import Path

# Load the five real workplace trajectories.
path = Path("data/samples/wp_test.jsonl")
runs = [
    json.loads(line)
    for line in path.read_text().splitlines()
    if line.strip()
]

# Select which trajectory to inspect (1 through 5).
number = int(sys.argv[1])
run = runs[number - 1]

# Extract the original task and environment rules.
inputs = run["responses_create_params"]["input"]

task = "\n".join(
    str(m["content"]) for m in inputs
    if m["role"] == "user"
)
rules = "\n".join(
    str(m["content"]) for m in inputs
    if m["role"] == "system"
)

# Keep observable agent actions and tool results.
allowed_fields = (
    "type", "call_id", "name",
    "arguments", "output", "content"
)

steps = [
    {k: step[k] for k in allowed_fields if k in step}
    for step in run["response"]["output"]
]

# Insert everything into our pointwise judge prompt.
mode = sys.argv[2] if len(sys.argv) > 2 else "pointwise"
if mode not in {"pointwise", "rubric"}:
    raise ValueError("Choose pointwise or rubric")
template = Path(f"prompts/{mode}.txt").read_text()

prompt = (
    template
    .replace("{{TASK}}", task)
    .replace("{{RULES}}", rules)
    .replace("{{TRAJECTORY}}", json.dumps(steps, indent=2))
)

# Save a preview locally (not to the repository).
output = Path(f"/tmp/{mode}_run{number}.txt")
output.write_text(prompt)

print("Task:", task)
print("Recorded entries:", len(steps))
print("Prompt length:", len(prompt), "characters")
print("Preview saved to:", output)
print("\nFirst 800 characters:\n")
print(prompt[:800])
