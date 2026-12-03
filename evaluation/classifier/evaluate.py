"""Reproducible evaluation for the PLE-AgentX engineering classifier."""

import argparse
import json
import sys
from pathlib import Path

# Resolve the repository root when this file is executed directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.classifier import classify_task


DOMAINS = (
    "structural",
    "civil",
    "electrical",
    "mechanical",
    "fluid",
    "thermodynamics",
)

PRIMARY_LABELS = (*DOMAINS, "multi-disciplinary", "unknown")


def load_cases(path):
    cases = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark must contain a non-empty JSON list.")

    seen = set()

    for case in cases:
        required = {
            "id", "category", "instruction",
            "expected_domains", "expected_primary",
        }

        if not required.issubset(case):
            raise ValueError(f"Missing fields in case: {case}")

        if case["id"] in seen:
            raise ValueError(f"Duplicate case ID: {case['id']}")

        seen.add(case["id"])

        expected = set(case["expected_domains"])

        if not expected.issubset(DOMAINS):
            raise ValueError(f"Invalid domain label: {case['id']}")

        if len(expected) == 0:
            derived_primary = "unknown"
        elif len(expected) == 1:
            derived_primary = next(iter(expected))
        else:
            derived_primary = "multi-disciplinary"

        if case["expected_primary"] != derived_primary:
            raise ValueError(
                f"Inconsistent labels for {case['id']}: "
                f"expected_primary={case['expected_primary']}, "
                f"derived={derived_primary}"
            )

    return cases


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def domain_metrics(expected_sets, predicted_sets):
    results = {}

    totals = {"tp": 0, "fp": 0, "fn": 0}

    for domain in DOMAINS:
        tp = sum(
            domain in actual and domain in predicted
            for actual, predicted in zip(expected_sets, predicted_sets)
        )
        fp = sum(
            domain not in actual and domain in predicted
            for actual, predicted in zip(expected_sets, predicted_sets)
        )
        fn = sum(
            domain in actual and domain not in predicted
            for actual, predicted in zip(expected_sets, predicted_sets)
        )

        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2 * precision * recall, precision + recall)

        results[domain] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn

    precision = safe_divide(
        totals["tp"], totals["tp"] + totals["fp"]
    )
    recall = safe_divide(
        totals["tp"], totals["tp"] + totals["fn"]
    )
    micro_f1 = safe_divide(
        2 * precision * recall, precision + recall
    )

    results["micro_average"] = {
        **totals,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(micro_f1, 4),
    }

    results["macro_average"] = {
        "precision": round(
            sum(results[d]["precision"] for d in DOMAINS) / len(DOMAINS),
            4,
        ),
        "recall": round(
            sum(results[d]["recall"] for d in DOMAINS) / len(DOMAINS),
            4,
        ),
        "f1": round(
            sum(results[d]["f1"] for d in DOMAINS) / len(DOMAINS),
            4,
        ),
    }

    return results


def evaluate(cases):
    predictions = []
    expected_sets = []
    predicted_sets = []
    expected_primary = []
    predicted_primary = []

    for case in cases:
        result = classify_task(case["instruction"])

        actual = set(case["expected_domains"])
        predicted = set(result.domains)

        expected_sets.append(actual)
        predicted_sets.append(predicted)
        expected_primary.append(case["expected_primary"])
        predicted_primary.append(result.primary_domain)

        predictions.append({
            "id": case["id"],
            "category": case["category"],
            "instruction": case["instruction"],
            "expected_primary": case["expected_primary"],
            "predicted_primary": result.primary_domain,
            "expected_domains": sorted(actual),
            "predicted_domains": sorted(predicted),
            "confidence": result.confidence,
            "matched_keywords": {
                key: list(value)
                for key, value in result.matched_keywords.items()
            },
            "primary_correct": (
                result.primary_domain == case["expected_primary"]
            ),
            "domain_set_correct": actual == predicted,
        })

    total = len(cases)
    primary_correct = sum(
        p["primary_correct"] for p in predictions
    )
    domain_set_correct = sum(
        p["domain_set_correct"] for p in predictions
    )

    confusion = {
        actual: {predicted: 0 for predicted in PRIMARY_LABELS}
        for actual in PRIMARY_LABELS
    }

    for actual, predicted in zip(expected_primary, predicted_primary):
        confusion[actual][predicted] += 1

    category_metrics = {}

    for category in sorted({case["category"] for case in cases}):
        selected = [
            p for p in predictions if p["category"] == category
        ]
        category_metrics[category] = {
            "cases": len(selected),
            "primary_correct": sum(
                p["primary_correct"] for p in selected
            ),
            "primary_accuracy": round(
                safe_divide(
                    sum(p["primary_correct"] for p in selected),
                    len(selected),
                ),
                4,
            ),
        }

    correct_confidence = [
        p["confidence"] for p in predictions if p["primary_correct"]
    ]
    incorrect_confidence = [
        p["confidence"] for p in predictions if not p["primary_correct"]
    ]

    def mean(values):
        return round(sum(values) / len(values), 4) if values else None

    return {
        "summary": {
            "total_cases": total,
            "primary_correct": primary_correct,
            "primary_accuracy": round(
                safe_divide(primary_correct, total), 4
            ),
            "exact_domain_set_correct": domain_set_correct,
            "exact_domain_set_accuracy": round(
                safe_divide(domain_set_correct, total), 4
            ),
        },
        "category_metrics": category_metrics,
        "domain_metrics": domain_metrics(
            expected_sets, predicted_sets
        ),
        "primary_confusion_matrix": confusion,
        "confidence_diagnostics": {
            "mean_confidence_correct_primary": mean(correct_confidence),
            "mean_confidence_incorrect_primary": mean(
                incorrect_confidence
            ),
            "correct_case_count": len(correct_confidence),
            "incorrect_case_count": len(incorrect_confidence),
            "interpretation": (
                "Heuristic scores, not calibrated probabilities."
            ),
        },
        "errors": [
            p for p in predictions
            if not p["primary_correct"] or not p["domain_set_correct"]
        ],
        "predictions": predictions,
    }


def print_report(report):
    summary = report["summary"]

    print("\n========== CLASSIFIER EVALUATION ==========")
    print("Cases:", summary["total_cases"])
    print(
        f"Primary accuracy: "
        f"{summary['primary_correct']}/{summary['total_cases']} "
        f"({summary['primary_accuracy']:.2%})"
    )
    print(
        f"Exact domain-set accuracy: "
        f"{summary['exact_domain_set_correct']}/"
        f"{summary['total_cases']} "
        f"({summary['exact_domain_set_accuracy']:.2%})"
    )

    print("\n========== CATEGORY RESULTS ==========")
    for category, metrics in report["category_metrics"].items():
        print(
            f"{category:12} "
            f"{metrics['primary_correct']}/{metrics['cases']} "
            f"({metrics['primary_accuracy']:.2%})"
        )

    print("\n========== DOMAIN METRICS ==========")
    print(
        f"{'Domain':18} {'Precision':>10} "
        f"{'Recall':>10} {'F1':>10}"
    )

    for domain in (*DOMAINS, "micro_average", "macro_average"):
        metrics = report["domain_metrics"][domain]
        print(
            f"{domain:18} "
            f"{metrics['precision']:>10.4f} "
            f"{metrics['recall']:>10.4f} "
            f"{metrics['f1']:>10.4f}"
        )

    print("\n========== PRIMARY CONFUSION MATRIX ==========")
    labels = PRIMARY_LABELS
    print(f"{'Actual / Predicted':22}", *[
        f"{label[:10]:>12}" for label in labels
    ])

    for actual in labels:
        values = report["primary_confusion_matrix"][actual]
        print(
            f"{actual:22}",
            *[f"{values[predicted]:>12}" for predicted in labels]
        )

    print("\n========== CONFIDENCE DIAGNOSTICS ==========")
    for key, value in report["confidence_diagnostics"].items():
        print(f"{key}: {value}")

    print("\n========== MISCLASSIFIED / PARTIAL CASES ==========")
    errors = report["errors"]

    if not errors:
        print("No classification errors.")
    else:
        for error in errors:
            print(
                f"\n{error['id']} | {error['category']}"
                f"\n  Expected: {error['expected_primary']}"
                f" {error['expected_domains']}"
                f"\n  Predicted: {error['predicted_primary']}"
                f" {error['predicted_domains']}"
                f"\n  Confidence: {error['confidence']}"
                f"\n  Keywords: {error['matched_keywords']}"
                f"\n  Task: {error['instruction']}"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the PLE-AgentX engineering classifier."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("evaluation/classifier/cases.json"),
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    cases = load_cases(args.cases)
    report = evaluate(cases)

    print_report(report)

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
        print(f"\nJSON report written to: {args.json_output}")


if __name__ == "__main__":
    main()
