import json
from collections import Counter
from pathlib import Path


def evaluate(truth, verdicts, confidence):
    if not (len(truth) == len(verdicts) == len(confidence)) or not truth:
        raise ValueError("Nonempty, equally sized inputs required")
    if any(x not in {"PASS", "FAIL"} for x in truth + verdicts):
        raise ValueError("Labels must be PASS or FAIL")
    if any(not 0 <= c <= 100 for c in confidence):
        raise ValueError("Confidence must be between 0 and 100")

    n = len(truth)
    correct = [int(a == b) for a, b in zip(truth, verdicts)]
    accuracy = sum(correct) / n

    true_counts = Counter(truth)
    pred_counts = Counter(verdicts)
    expected_agreement = sum(
        (true_counts[label] / n) * (pred_counts[label] / n)
        for label in ("PASS", "FAIL")
    )
    kappa = (
        (accuracy - expected_agreement) / (1 - expected_agreement)
        if expected_agreement < 1 else None
    )

    failed = sum(label == "FAIL" for label in truth)
    false_approvals = sum(
        a == "FAIL" and b == "PASS"
        for a, b in zip(truth, verdicts)
    )
    false_approval_rate = false_approvals / failed if failed else None

    ece = 0.0
    for bucket in range(10):
        indices = [
            i for i, c in enumerate(confidence)
            if min(int(c // 10), 9) == bucket
        ]
        if indices:
            avg_confidence = sum(
                confidence[i] / 100 for i in indices
            ) / len(indices)
            bucket_accuracy = sum(
                correct[i] for i in indices
            ) / len(indices)
            ece += (
                len(indices) / n
                * abs(bucket_accuracy - avg_confidence)
            )

    return {
        "n": n,
        "accuracy": accuracy,
        "cohen_kappa": kappa,
        "false_approval_rate": false_approval_rate,
        "ece": ece,
    }


if __name__ == "__main__":
    source = Path("data/samples/wp_test.jsonl")
    runs = [
        json.loads(line)
        for line in source.read_text().splitlines()
        if line.strip()
    ]

    truth = [
        "PASS" if run["reward"] == 1.0 else "FAIL"
        for run in runs
    ]

    # TEST ONLY: invented judge predictions.
    # These are NOT actual LLM results.
    dummy_verdicts = ["PASS", "PASS", "FAIL", "PASS", "FAIL"]
    dummy_confidence = [90, 80, 70, 60, 90]

    result = evaluate(truth, dummy_verdicts, dummy_confidence)

    assert result["n"] == 5
    assert abs(result["accuracy"] - 0.60) < 1e-9
    assert abs(result["false_approval_rate"] - 0.50) < 1e-9

    print("TEST ONLY - invented judge predictions:")
    print(json.dumps(result, indent=2))
