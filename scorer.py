"""
Local evaluation scorer.

Modes:
    --mode full         Full public-split accuracy with confusion matrix and
                        top error pairs.
    --mode cv           Grouped k-fold CV by patient_id.
    --mode robustness   Light text-perturbation accuracy check.
    --mode all          Run all three modes sequentially.

The scorer talks directly to ``RuleEngine`` (not the cached predictor),
which makes it easy to A/B configs by passing alternate paths to
``--config``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from app.config import load_config
from app.description_parser import extract_body_regions, extract_modality
from app.rule_engine import RuleEngine


def load_eval_data(path: str | Path | None = None) -> dict[str, Any]:
    """Load the public evaluation JSON from a path or a small candidate list."""
    if path is None:
        candidates = [
            Path(__file__).parent.parent / "relevant_priors_public.json",
            Path(__file__).parent / "relevant_priors_public.json",
            Path("relevant_priors_public.json"),
        ]
        for p in candidates:
            if p.exists():
                path = p
                break
        else:
            raise FileNotFoundError(
                "Cannot find relevant_priors_public.json. "
                "Pass --data path/to/file.json"
            )

    with open(path) as f:
        return json.load(f)


def build_truth_lookup(data: dict) -> dict[tuple[str, str], bool]:
    """Build (case_id, study_id) -> is_relevant_to_current lookup."""
    return {
        (t["case_id"], t["study_id"]): t["is_relevant_to_current"]
        for t in data["truth"]
    }


def _audit_truth_coverage(
    data: dict, truth: dict[tuple[str, str], bool]
) -> list[tuple[str, str]]:
    """Return (case_id, study_id) pairs that have no truth row.

    Any non-empty result is a denominator-integrity bug: either the data
    file is missing labels, or the truth array doesn't match the cases.
    Surfacing it explicitly keeps the reported accuracy honest.
    """
    missing: list[tuple[str, str]] = []
    for case in data["cases"]:
        for prior in case["prior_studies"]:
            key = (case["case_id"], prior["study_id"])
            if key not in truth:
                missing.append(key)
    return missing


def run_full_eval(
    engine: RuleEngine,
    data: dict,
    truth: dict[tuple[str, str], bool],
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Run predictions on the full public split and return detailed results.

    By default this is *strict*: if any (case_id, study_id) prior in
    ``data["cases"]`` has no truth row, we raise ``ValueError`` immediately
    rather than silently dropping it from the denominator. That keeps the
    reported accuracy comparable across config changes.

    Pass ``strict=False`` only if you have a deliberate reason to evaluate
    on a subset (e.g. debugging a partial labels file). The number of
    skipped priors is then reported in the ``missing_truth`` field.
    """
    missing_truth = _audit_truth_coverage(data, truth)
    if missing_truth and strict:
        sample = ", ".join(f"{c}/{s}" for c, s in missing_truth[:5])
        raise ValueError(
            f"Truth file is missing labels for {len(missing_truth)} priors "
            f"out of {sum(len(c['prior_studies']) for c in data['cases'])} "
            f"in the cases array. Examples: {sample}. "
            "Pass strict=False to evaluate on the labelled subset only."
        )

    skipped = 0
    correct = incorrect = tp = fp = tn = fn = 0
    false_positives: list[tuple[str, str, str, str]] = []
    false_negatives: list[tuple[str, str, str, str]] = []

    for case in data["cases"]:
        cur = case["current_study"]
        for prior in case["prior_studies"]:
            predicted = engine.predict(
                cur["study_description"], prior["study_description"]
            )
            actual = truth.get((case["case_id"], prior["study_id"]))
            if actual is None:
                # Only reachable in non-strict mode (we returned above
                # otherwise). Counted explicitly so the caller can verify
                # the denominator.
                skipped += 1
                continue

            if predicted == actual:
                correct += 1
                if predicted:
                    tp += 1
                else:
                    tn += 1
            else:
                incorrect += 1
                bucket = false_positives if predicted else false_negatives
                bucket.append((
                    case["case_id"],
                    cur["study_description"],
                    prior["study_description"],
                    prior["study_id"],
                ))
                if predicted:
                    fp += 1
                else:
                    fn += 1

    total = correct + incorrect
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "incorrect": incorrect,
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "skipped_no_truth": skipped,
        "missing_truth_count": len(missing_truth),
    }


def run_coverage_audit(
    data: dict, body_regions: dict, modality_rules: list
) -> dict[str, Any]:
    """Report descriptions that don't map to any body region."""
    seen: set[str] = set()
    for case in data["cases"]:
        seen.add(case["current_study"]["study_description"])
        for p in case["prior_studies"]:
            seen.add(p["study_description"])

    unrecognized: Counter[str] = Counter()
    for desc in seen:
        if not extract_body_regions(desc, body_regions):
            unrecognized[desc] += 1

    return {
        "total_unique": len(seen),
        "unrecognized_count": len(unrecognized),
        "unrecognized_examples": unrecognized.most_common(15),
        "modality_lookup": lambda d: extract_modality(d, modality_rules),
    }


def print_full_report(results: dict[str, Any], coverage: dict[str, Any]) -> None:
    """Print a detailed accuracy report."""
    print("=" * 70)
    print("FULL PUBLIC SPLIT EVALUATION")
    print("=" * 70)
    print(f"Accuracy:   {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"Correct:    {results['correct']:,} / {results['total']:,}")
    print(f"Incorrect:  {results['incorrect']:,}")
    if results.get("skipped_no_truth"):
        # Only reachable in non-strict mode. Strict mode raises before
        # we ever get here, so seeing this means the user opted in.
        print(
            f"Skipped:    {results['skipped_no_truth']:,} priors had no truth row "
            f"(missing in truth file: {results['missing_truth_count']:,})"
        )
    print()
    print("Confusion Matrix:")
    print(f"  TP (predicted relevant, actually relevant):     {results['tp']:,}")
    print(f"  FP (predicted relevant, actually NOT relevant): {results['fp']:,}")
    print(f"  TN (predicted NOT relevant, actually NOT):      {results['tn']:,}")
    print(f"  FN (predicted NOT relevant, actually relevant): {results['fn']:,}")
    print()
    print(f"Precision:  {results['precision']:.4f}")
    print(f"Recall:     {results['recall']:.4f}")
    print()

    fp_counter: Counter = Counter()
    for _, curr, prev, _ in results["false_positives"]:
        fp_counter[(curr[:55], prev[:55])] += 1

    fn_counter: Counter = Counter()
    for _, curr, prev, _ in results["false_negatives"]:
        fn_counter[(curr[:55], prev[:55])] += 1

    print(f"--- Top 20 False Positives ({results['fp']} total) ---")
    for (curr, prev), count in fp_counter.most_common(20):
        print(f"  [{count:>3}] curr: {curr}")
        print(f"        prev: {prev}")

    print()
    print(f"--- Top 20 False Negatives ({results['fn']} total) ---")
    for (curr, prev), count in fn_counter.most_common(20):
        print(f"  [{count:>3}] curr: {curr}")
        print(f"        prev: {prev}")

    print()
    print("--- Coverage Audit ---")
    print(f"Unique descriptions: {coverage['total_unique']}")
    pct = coverage["unrecognized_count"] / coverage["total_unique"] * 100
    print(
        f"Unrecognized (zero body regions): "
        f"{coverage['unrecognized_count']} ({pct:.1f}%)"
    )
    if coverage["unrecognized_examples"]:
        print("Top unrecognized:")
        mod_lookup = coverage["modality_lookup"]
        for desc, _ in coverage["unrecognized_examples"]:
            print(f"  [{mod_lookup(desc):>8}] {desc}")


def run_grouped_cv(
    config: dict,
    data: dict,
    truth: dict[tuple[str, str], bool],
    n_folds: int = 5,
    seed: int = 42,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Run grouped k-fold CV with patients held out by ``patient_id``.

    Patients are partitioned into ``n_folds`` disjoint groups; each fold's
    accuracy is computed on its held-out patients only. This guarantees no
    single patient appears in both rule-tuning and validation sides.

    Like :func:`run_full_eval`, this is *strict* by default: missing truth
    rows raise ``ValueError`` rather than getting silently skipped.
    """
    missing_truth = _audit_truth_coverage(data, truth)
    if missing_truth and strict:
        raise ValueError(
            f"Truth file is missing labels for {len(missing_truth)} priors. "
            "CV results would silently drop them; pass strict=False to "
            "score the labelled subset only."
        )

    patient_cases: defaultdict[str, list] = defaultdict(list)
    for case in data["cases"]:
        patient_cases[case["patient_id"]].append(case)

    patients = sorted(patient_cases.keys())
    rng = random.Random(seed)
    rng.shuffle(patients)

    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for i, patient in enumerate(patients):
        folds[i % n_folds].append(patient)

    engine = RuleEngine(config)
    fold_accuracies: list[float] = []

    for fold_idx in range(n_folds):
        val_patients = set(folds[fold_idx])

        val_correct = val_total = 0
        for case in data["cases"]:
            if case["patient_id"] not in val_patients:
                continue
            cur = case["current_study"]
            for prior in case["prior_studies"]:
                predicted = engine.predict(
                    cur["study_description"], prior["study_description"]
                )
                actual = truth.get((case["case_id"], prior["study_id"]))
                if actual is None:
                    continue
                val_total += 1
                if predicted == actual:
                    val_correct += 1

        fold_acc = val_correct / val_total if val_total else 0.0
        fold_accuracies.append(fold_acc)
        print(
            f"  Fold {fold_idx + 1}/{n_folds}: "
            f"accuracy={fold_acc:.4f} ({fold_acc*100:.2f}%) "
            f"[{val_correct}/{val_total} correct, "
            f"{len(val_patients)} patients]"
        )

    mean_acc = sum(fold_accuracies) / len(fold_accuracies)
    std_acc = (
        sum((a - mean_acc) ** 2 for a in fold_accuracies) / len(fold_accuracies)
    ) ** 0.5

    return {
        "fold_accuracies": fold_accuracies,
        "mean": mean_acc,
        "std": std_acc,
        "worst_fold": min(fold_accuracies),
    }


def print_cv_report(cv_results: dict[str, Any]) -> None:
    print()
    print("=" * 70)
    print("GROUPED K-FOLD CROSS-VALIDATION (by patient_id)")
    print("=" * 70)
    print(f"Mean accuracy:   {cv_results['mean']:.4f} ({cv_results['mean']*100:.2f}%)")
    print(f"Std deviation:   {cv_results['std']:.4f} ({cv_results['std']*100:.2f}%)")
    print(
        f"Worst fold:      {cv_results['worst_fold']:.4f} "
        f"({cv_results['worst_fold']*100:.2f}%)"
    )


def run_robustness(
    config: dict,
    data: dict,
    truth: dict[tuple[str, str], bool],
    n_perturbations: int = 3,
    seed: int = 42,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Light perturbation test: rephrasings/abbreviation swaps.

    The goal is not to model the private split, but to surface rules that
    are unduly sensitive to trivial vocabulary variation (e.g. ``WO`` vs
    ``WITHOUT``).

    Like :func:`run_full_eval`, this is *strict* by default: missing truth
    rows raise ``ValueError`` rather than getting silently skipped.
    """
    missing_truth = _audit_truth_coverage(data, truth)
    if missing_truth and strict:
        raise ValueError(
            f"Truth file is missing labels for {len(missing_truth)} priors. "
            "Robustness results would silently drop them; pass strict=False "
            "to evaluate the labelled subset only."
        )

    rng = random.Random(seed)
    engine = RuleEngine(config)

    perturbations = [
        (r"\bWITH\b", "W"),
        (r"\bWITHOUT\b", "WO"),
        (r"\bCONTRAST\b", "CON"),
        (r"\bCNTRST\b", "CONTRAST"),
        (r"\bWO\b", "WITHOUT"),
        (r"\bW\b", "WITH"),
        (r"/", "_"),
        (r"_", "/"),
    ]

    def perturb(desc: str) -> str:
        d = desc
        n = rng.randint(1, 2)
        for pattern, replacement in rng.sample(perturbations, min(n, len(perturbations))):
            if rng.random() < 0.3:
                d = re.sub(pattern, replacement, d, count=1, flags=re.IGNORECASE)
        if rng.random() < 0.2:
            d = d.lower()
        if rng.random() < 0.2:
            d = d.upper()
        if rng.random() < 0.1:
            d = d + "  "
        return d

    accs: list[float] = []
    for trial in range(n_perturbations):
        correct = total = 0
        for case in data["cases"]:
            cur = case["current_study"]
            for prior in case["prior_studies"]:
                predicted = engine.predict(
                    perturb(cur["study_description"]),
                    perturb(prior["study_description"]),
                )
                actual = truth.get((case["case_id"], prior["study_id"]))
                if actual is None:
                    continue
                total += 1
                if predicted == actual:
                    correct += 1

        acc = correct / total if total else 0.0
        accs.append(acc)
        print(f"  Trial {trial + 1}: accuracy={acc:.4f} ({acc*100:.2f}%)")

    return {"trial_accuracies": accs, "mean": sum(accs) / len(accs)}


def print_robustness_report(results: dict[str, Any]) -> None:
    print()
    print("=" * 70)
    print("ROBUSTNESS (light perturbation test)")
    print("=" * 70)
    print(
        f"Mean perturbed accuracy: {results['mean']:.4f} "
        f"({results['mean']*100:.2f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Relevant Priors local scorer")
    parser.add_argument(
        "--mode",
        choices=["full", "cv", "robustness", "all"],
        default="full",
        help="Evaluation mode",
    )
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--data", type=str, default=None, help="Path to eval JSON")
    parser.add_argument("--config", type=str, default=None, help="Path to rules.yaml")
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help=(
            "Allow priors with no truth row to be silently skipped "
            "(default: fail loudly if any are missing)."
        ),
    )
    args = parser.parse_args()

    strict = not args.no_strict

    config_path = Path(args.config) if args.config else None
    config = load_config(config_path)

    data = load_eval_data(args.data)
    truth = build_truth_lookup(data)
    total_priors = sum(len(c["prior_studies"]) for c in data["cases"])
    print(
        f"Loaded {len(data['cases'])} cases, {total_priors} priors, "
        f"{len(truth)} truth rows"
    )

    if args.mode in ("full", "all"):
        engine = RuleEngine(config)
        results = run_full_eval(engine, data, truth, strict=strict)
        coverage = run_coverage_audit(data, config["body_regions"], config["modality_rules"])
        print_full_report(results, coverage)

    if args.mode in ("cv", "all"):
        print()
        print("Running grouped k-fold CV...")
        cv_results = run_grouped_cv(
            config, data, truth, n_folds=args.folds, strict=strict
        )
        print_cv_report(cv_results)

    if args.mode in ("robustness", "all"):
        print()
        print("Running robustness tests...")
        rob_results = run_robustness(config, data, truth, strict=strict)
        print_robustness_report(rob_results)


if __name__ == "__main__":
    main()
