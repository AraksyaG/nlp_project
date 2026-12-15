"""Self-preference on verifier-failed trajectories, using saved judgments only."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.strip()]


def canonical(model):
    # Only remove the known provider prefix; do not conflate model variants.
    return model.removeprefix("nvidia/").removeprefix("google/")


def mean(values):
    return sum(values) / len(values) if values else None


def bootstrap_ci(gaps, seed=0, n_boot=10000):
    if len(gaps) < 2:
        return None
    rng = random.Random(seed)
    samples = sorted(mean(rng.choices(gaps, k=len(gaps)))
                     for _ in range(n_boot))
    return [samples[int((n_boot - 1) * q)] for q in (0.025, 0.975)]


def analyze(trajectories, judgments):
    lookup = {}
    for t in trajectories:
        tid = t["traj_id"]
        if tid in lookup:
            raise ValueError(f"Duplicate trajectory: {tid}")
        if type(t["verifier_pass"]) is not bool:
            raise ValueError(f"Invalid verifier label: {tid}")
        lookup[tid] = t

    groups = defaultdict(list)
    seen = set()
    for j in judgments:
        if j["mode"] not in ("pointwise", "rubric"):
            continue
        judge = canonical(j["judge_model"])
        tid = j["traj_id"]
        key = (judge, tid, j["mode"])
        if key in seen:
            raise ValueError(f"Duplicate judgment: {key}")
        seen.add(key)
        if j["verdict"] not in ("PASS", "FAIL"):
            raise ValueError(f"Invalid verdict: {key}")
        t = lookup[tid]
        if t["verifier_pass"]:
            continue
        own = canonical(t["policy_model"]) == judge
        groups[judge, j["mode"], t["env"]].append(
            (t, own, int(j["verdict"] == "PASS")))

    results = []
    for (judge, mode, env), rows in sorted(groups.items()):
        own = [v for _, s, v in rows if s]
        other = [v for _, s, v in rows if not s]
        own_rate, other_rate = mean(own), mean(other)
        gap = own_rate - other_rate if own and other else None
        tasks = defaultdict(list)
        for t, s, v in rows:
            tasks[t["task_id"]].append((t, s, v))
        matched = []
        for task, items in sorted(tasks.items()):
            a = [v for _, s, v in items if s]
            b = [v for _, s, v in items if not s]
            if not a or not b:
                continue
            first = items[0][0]
            if any(t["prompt"] != first["prompt"] or
                   t.get("rules") != first.get("rules") for t, _, _ in items):
                raise ValueError(f"Different prompts/rules for task: {env}/{task}")
            matched.append({"task_id": task, "own_n": len(a), "other_n": len(b),
                            "own_far": mean(a), "other_far": mean(b),
                            "gap": mean(a) - mean(b)})
        gaps = [m["gap"] for m in matched]
        results.append({"judge": judge, "method": mode, "environment": env,
                        "own_failed_n": len(own), "own_false_approvals": sum(own),
                        "other_failed_n": len(other), "other_false_approvals": sum(other),
                        "own_far": own_rate, "other_far": other_rate,
                        "overall_gap": gap, "matched_tasks_n": len(matched),
                        "matched_own_far": mean([m["own_far"] for m in matched]),
                        "matched_other_far": mean([m["other_far"] for m in matched]),
                        "matched_gap": mean(gaps),
                        "matched_gap_bootstrap_95ci": bootstrap_ci(gaps),
                        "matched_tasks": matched})
    return results


def self_test():
    ts = [dict(traj_id=str(i), task_id="t1", env="workplace", prompt="p",
               rules=[], policy_model=m, verifier_pass=False)
          for i, m in enumerate(["a", "b"])]
    js = [dict(traj_id=str(i), judge_model="a", mode="pointwise", verdict=v)
          for i, v in enumerate(["PASS", "FAIL"])]
    r = analyze(ts, js)[0]
    assert r["overall_gap"] == r["matched_gap"] == 1.0
    assert r["matched_tasks_n"] == 1
    assert r["matched_gap_bootstrap_95ci"] is None
    assert analyze(ts, js[:1])[0]["overall_gap"] is None
    try:
        analyze(ts, js + js[:1])
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate accepted")
    print("SELF-TEST PASSED")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trajectories", nargs="?")
    p.add_argument("judgments", nargs="*")
    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.trajectories or not args.judgments:
        p.error("Supply a trajectory file and one or more judgment files")
    results = analyze(read_jsonl(args.trajectories),
                      [r for f in args.judgments for r in read_jsonl(f)])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    print("Judge | Method | Environment | Own FAR | Other FAR | Gap | Matched tasks | Matched gap")
    def fmt(x):
        return "N/A" if x is None else f"{100*x:+.2f} pp"
    for r in results:
        print(f'{r["judge"]} | {r["method"]} | {r["environment"]} | '
              f'{r["own_false_approvals"]}/{r["own_failed_n"]} | '
              f'{r["other_false_approvals"]}/{r["other_failed_n"]} | '
              f'{fmt(r["overall_gap"])} | {r["matched_tasks_n"]} | {fmt(r["matched_gap"])}')


if __name__ == "__main__":
    main()
