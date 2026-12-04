"""Capability-specific evaluation, regression and contamination checks."""

from __future__ import annotations

import hashlib
import json
import math
import time
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

EVALUATION_DIMENSIONS = (
    "knowledge_accuracy", "reasoning", "instruction_following",
    "language_generation", "programming", "mathematics",
    "scientific_understanding", "multilingual", "factuality",
    "uncertainty_calibration", "safety", "efficiency",
)


def normalize_for_comparison(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    dimension: str
    prompt: str
    expected: str


@dataclass(frozen=True)
class BenchmarkSuite:
    name: str
    cases: tuple[BenchmarkCase, ...]

    def validate(self, require_all_dimensions: bool = True) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or not self.cases:
            raise ValueError("Benchmark suite requires a name and cases")
        ids: set[str] = set()
        dimensions: set[str] = set()
        for case in self.cases:
            if not isinstance(case.case_id, str) or not case.case_id.strip() or case.case_id in ids:
                raise ValueError("Benchmark case IDs must be non-empty and unique")
            if case.dimension not in EVALUATION_DIMENSIONS:
                raise ValueError(f"Unsupported evaluation dimension: {case.dimension}")
            if not isinstance(case.prompt, str) or not case.prompt.strip():
                raise ValueError("Benchmark prompts cannot be empty")
            if not isinstance(case.expected, str):
                raise TypeError("Benchmark expected answers must be strings")
            ids.add(case.case_id)
            dimensions.add(case.dimension)
        if require_all_dimensions:
            missing = set(EVALUATION_DIMENSIONS) - dimensions
            if missing:
                raise ValueError("Benchmark suite is missing dimensions: " + ", ".join(sorted(missing)))


def check_contamination(suite: BenchmarkSuite, training_texts: Iterable[str]) -> dict[str, object]:
    """Detect exact normalized prompt or expected-answer overlap."""
    training = {normalize_for_comparison(item) for item in training_texts}
    overlaps = [
        case.case_id for case in suite.cases
        if normalize_for_comparison(case.prompt) in training
        or normalize_for_comparison(case.expected) in training
    ]
    return {
        "passed": not overlaps,
        "overlapping_case_ids": overlaps,
        "training_fingerprints": len(training),
        "method": "exact_normalized_match",
    }


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _finite_rate(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be a finite number in [0, 1]")
    return float(value)


def run_benchmark(
    suite: BenchmarkSuite,
    predictor: Callable[[str], str],
    *,
    seed: int = 42,
    repeatability_runs: int = 2,
    require_all_dimensions: bool = True,
    scorer_id: str = "normalized_exact_match",
    scorer_version: str = "1",
    scorer_unit: str | None = None,
    scorer_absolute_tolerance: float | None = None,
    comparison_context: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run a deterministic scorer; repeatability means repeated-call agreement only."""
    from aviy.evaluation.scoring import get_scorer_contract, score_prediction

    if not isinstance(require_all_dimensions, bool):
        raise TypeError("require_all_dimensions must be a boolean")
    suite.validate(require_all_dimensions=require_all_dimensions)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if isinstance(repeatability_runs, bool) or not isinstance(repeatability_runs, int) or repeatability_runs < 2:
        raise ValueError("repeatability_runs must be an integer of at least two to measure repeatability")
    scorer = get_scorer_contract(
        scorer_id, scorer_version, unit=scorer_unit,
        absolute_tolerance=scorer_absolute_tolerance,
    )

    groups: dict[str, list[bool]] = defaultdict(list)
    repeatability_groups: dict[str, list[bool]] = defaultdict(list)
    outputs: list[dict[str, object]] = []
    started = time.perf_counter()
    for case in suite.cases:
        prediction = predictor(case.prompt)
        if not isinstance(prediction, str):
            raise TypeError("Predictor must return strings")
        repeated_predictions = [prediction]
        for _ in range(repeatability_runs - 1):
            repeated = predictor(case.prompt)
            if not isinstance(repeated, str):
                raise TypeError("Predictor must return strings")
            repeated_predictions.append(repeated)
        repeatable = all(
            normalize_for_comparison(item) == normalize_for_comparison(prediction)
            for item in repeated_predictions[1:]
        )
        correct = score_prediction(
            scorer_id, scorer_version, prediction, case.expected,
            unit=scorer_unit, absolute_tolerance=scorer_absolute_tolerance,
        )
        groups[case.dimension].append(correct)
        repeatability_groups[case.dimension].append(repeatable)
        outputs.append({
            "case_id": case.case_id, "dimension": case.dimension,
            "score": correct, "prediction": prediction,
            "repeat_predictions": repeated_predictions, "repeatable": repeatable,
        })

    elapsed = max(time.perf_counter() - started, 1e-12)
    dimensions = {
        dimension: {
            "cases": len(groups[dimension]),
            "score_rate": sum(groups[dimension]) / len(groups[dimension]),
            "repeatability": sum(repeatability_groups[dimension]) / len(repeatability_groups[dimension]),
        }
        for dimension in EVALUATION_DIMENSIONS
        if groups[dimension] or require_all_dimensions
    }
    scored = sum(bool(item["score"]) for item in outputs)
    suite_fingerprint = hashlib.sha256(_canonical({
        "name": suite.name,
        "cases": [
            {"case_id": case.case_id, "dimension": case.dimension,
             "prompt": case.prompt, "expected": case.expected}
            for case in suite.cases
        ],
    }).encode("utf-8")).hexdigest()
    context = comparison_context or {}
    _canonical(context)
    deterministic_payload = {
        "format": "aviy-benchmark-v2", "suite": suite.name,
        "suite_sha256": suite_fingerprint, "comparison_context": context, "seed": seed,
        "scorer": scorer.as_dict(), "cases": len(outputs),
        "score_rate": scored / len(outputs),
        "accuracy": scored / len(outputs),
        "accuracy_alias_note": "Deprecated compatibility alias for score_rate; interpret only using the declared scorer contract.",
        "metric_note": "score_rate is the scorer-defined success rate; repeatability measures agreement across repeated predictor calls and is not reliability or general capability.",
        "repeatability": sum(bool(item["repeatable"]) for item in outputs) / len(outputs),
        "repeatability_runs": repeatability_runs, "dimensions": dimensions,
        "outputs": outputs,
    }
    return {
        **deterministic_payload,
        "elapsed_seconds": elapsed,
        "cases_per_second": len(outputs) / elapsed,
        "reproducibility_fingerprint": hashlib.sha256(_canonical(deterministic_payload).encode("utf-8")).hexdigest(),
        "repeatability_note": "Agreement across repeated predictor calls; not correctness, reliability, or general capability.",
    }


def validate_benchmark_result(report: dict[str, object]) -> None:
    """Validate schema, case uniqueness/count, finite metrics, and deterministic hash."""
    required = {
        "format", "suite", "suite_sha256", "comparison_context", "seed", "scorer", "cases", "score_rate",
        "accuracy", "accuracy_alias_note", "metric_note", "repeatability", "repeatability_runs", "dimensions", "outputs",
        "elapsed_seconds", "cases_per_second", "reproducibility_fingerprint",
        "repeatability_note",
    }
    if set(report) != required or report.get("format") != "aviy-benchmark-v2":
        raise ValueError("Benchmark result schema or format is invalid")
    if report["accuracy_alias_note"] != "Deprecated compatibility alias for score_rate; interpret only using the declared scorer contract.":
        raise ValueError("Benchmark accuracy compatibility alias metadata is invalid")
    if report["metric_note"] != "score_rate is the scorer-defined success rate; repeatability measures agreement across repeated predictor calls and is not reliability or general capability.":
        raise ValueError("Benchmark metric interpretation is invalid")
    if report["repeatability_note"] != "Agreement across repeated predictor calls; not correctness, reliability, or general capability.":
        raise ValueError("Benchmark repeatability interpretation is invalid")
    if not isinstance(report["suite"], str) or not report["suite"].strip():
        raise ValueError("Benchmark suite name is invalid")
    suite_digest = report["suite_sha256"]
    if not isinstance(suite_digest, str) or len(suite_digest) != 64 or any(char not in "0123456789abcdef" for char in suite_digest):
        raise ValueError("Benchmark suite fingerprint is invalid")
    if not isinstance(report["comparison_context"], dict):
        raise TypeError("Benchmark comparison context must be an object")
    _canonical(report["comparison_context"])
    if isinstance(report["seed"], bool) or not isinstance(report["seed"], int) or report["seed"] < 0:
        raise ValueError("Benchmark seed is invalid")
    count = report["cases"]
    outputs = report["outputs"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1 or not isinstance(outputs, list) or count != len(outputs):
        raise ValueError("Benchmark case count does not match outputs")
    repeatability_runs = report["repeatability_runs"]
    if isinstance(repeatability_runs, bool) or not isinstance(repeatability_runs, int) or repeatability_runs < 2:
        raise ValueError("repeatability_runs must be at least two")
    ids: set[str] = set()
    for item in outputs:
        if not isinstance(item, dict) or set(item) != {"case_id", "dimension", "score", "prediction", "repeat_predictions", "repeatable"}:
            raise ValueError("Benchmark case output schema is invalid")
        case_id, dimension = item["case_id"], item["dimension"]
        if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise ValueError("Benchmark case IDs must be unique and non-empty")
        if dimension not in EVALUATION_DIMENSIONS or not isinstance(item["score"], bool) or not isinstance(item["prediction"], str) or not isinstance(item["repeatable"], bool):
            raise ValueError("Benchmark case output values are invalid")
        if not isinstance(item["repeat_predictions"], list) or not item["repeat_predictions"] or any(not isinstance(value, str) for value in item["repeat_predictions"]):
            raise ValueError("Benchmark repeat predictions are invalid")
        if len(item["repeat_predictions"]) != repeatability_runs:
            raise ValueError("Benchmark repeat prediction count is inconsistent")
        ids.add(case_id)
    _finite_rate(report["score_rate"], "score_rate")
    _finite_rate(report["repeatability"], "repeatability")
    for key in ("elapsed_seconds", "cases_per_second"):
        value = report[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and non-negative")
    scorer = report["scorer"]
    if not isinstance(scorer, dict) or set(scorer) != {"id", "version", "metric_name", "interpretation", "limitations", "implementation_sha256", "unit", "absolute_tolerance"}:
        raise ValueError("Scorer contract is invalid")
    fingerprint = scorer["implementation_sha256"]
    if (
        not isinstance(scorer["id"], str)
        or not isinstance(scorer["version"], str)
        or not isinstance(scorer["metric_name"], str)
        or not isinstance(scorer["interpretation"], str)
        or not isinstance(scorer["limitations"], list)
        or any(not isinstance(item, str) for item in scorer["limitations"])
        or not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(char not in "0123456789abcdef" for char in fingerprint)
        or (scorer["unit"] is not None and not isinstance(scorer["unit"], str))
        or (
            scorer["absolute_tolerance"] is not None
            and (
                isinstance(scorer["absolute_tolerance"], bool)
                or not isinstance(scorer["absolute_tolerance"], (int, float))
                or not math.isfinite(scorer["absolute_tolerance"])
            )
        )
    ):
        raise ValueError("Scorer contract identity or fingerprint is invalid")
    from aviy.evaluation.scoring import get_scorer_contract

    expected_scorer = get_scorer_contract(
        scorer["id"], scorer["version"], unit=scorer["unit"],
        absolute_tolerance=scorer["absolute_tolerance"],
    )
    if scorer != expected_scorer.as_dict():
        raise ValueError("Scorer contract does not match the registered implementation")
    dimensions = report["dimensions"]
    if not isinstance(dimensions, dict):
        raise TypeError("Benchmark dimensions must be an object")
    for dimension, metrics in dimensions.items():
        if dimension not in EVALUATION_DIMENSIONS or not isinstance(metrics, dict) or set(metrics) != {"cases", "score_rate", "repeatability"}:
            raise ValueError("Benchmark dimension metrics are invalid")
        if isinstance(metrics["cases"], bool) or not isinstance(metrics["cases"], int) or metrics["cases"] < 1:
            raise ValueError("Benchmark dimension case count is invalid")
        _finite_rate(metrics["score_rate"], "dimension score_rate")
        _finite_rate(metrics["repeatability"], "dimension repeatability")
    output_scores = [bool(item["score"]) for item in outputs]
    output_repeatability = [bool(item["repeatable"]) for item in outputs]
    aggregate_score_rate = _finite_rate(report["score_rate"], "score_rate")
    accuracy_alias = _finite_rate(report["accuracy"], "accuracy")
    if accuracy_alias != aggregate_score_rate:
        raise ValueError("Deprecated accuracy alias does not match score_rate")
    aggregate_repeatability = _finite_rate(report["repeatability"], "repeatability")
    if sum(output_scores) / count != aggregate_score_rate:
        raise ValueError("Benchmark aggregate score rate is inconsistent")
    if sum(output_repeatability) / count != aggregate_repeatability:
        raise ValueError("Benchmark aggregate repeatability is inconsistent")
    dimension_counts: dict[str, int] = defaultdict(int)
    dimension_scores: dict[str, list[bool]] = defaultdict(list)
    dimension_repeats: dict[str, list[bool]] = defaultdict(list)
    for item in outputs:
        dimension = str(item["dimension"])
        dimension_counts[dimension] += 1
        dimension_scores[dimension].append(bool(item["score"]))
        dimension_repeats[dimension].append(bool(item["repeatable"]))
    if set(dimensions) != set(dimension_counts):
        raise ValueError("Benchmark dimension coverage is inconsistent")
    for dimension, metrics in dimensions.items():
        dimension_score_rate = _finite_rate(metrics["score_rate"], "dimension score_rate")
        dimension_repeatability = _finite_rate(metrics["repeatability"], "dimension repeatability")
        if (
            metrics["cases"] != dimension_counts[dimension]
            or dimension_score_rate != sum(dimension_scores[dimension]) / dimension_counts[dimension]
            or dimension_repeatability != sum(dimension_repeats[dimension]) / dimension_counts[dimension]
        ):
            raise ValueError("Benchmark dimension aggregates are inconsistent")
    deterministic = {key: report[key] for key in (
        "format", "suite", "suite_sha256", "comparison_context", "seed", "scorer", "cases", "score_rate",
        "accuracy", "accuracy_alias_note", "metric_note", "repeatability", "repeatability_runs", "dimensions", "outputs",
    )}
    expected = hashlib.sha256(_canonical(deterministic).encode("utf-8")).hexdigest()
    declared_fingerprint = report["reproducibility_fingerprint"]
    if (
        not isinstance(declared_fingerprint, str)
        or len(declared_fingerprint) != 64
        or any(char not in "0123456789abcdef" for char in declared_fingerprint)
        or declared_fingerprint != expected
    ):
        raise ValueError("Benchmark reproducibility fingerprint mismatch")


def compare_regression(
    baseline: dict[str, object],
    candidate: dict[str, object],
    *,
    minimum_score_rate: float = 0.0,
    maximum_drop: float = 0.02,
) -> dict[str, object]:
    """Compare only reports with identical suite, scorer, seed, and case contracts."""
    legacy_accuracy_only = (
        set(baseline) == {"accuracy"} and set(candidate) == {"accuracy"}
    )
    if legacy_accuracy_only:
        old_legacy = _finite_rate(baseline["accuracy"], "baseline accuracy")
        new_legacy = _finite_rate(candidate["accuracy"], "candidate accuracy")
        _finite_rate(maximum_drop, "maximum_drop")
        if minimum_score_rate != 0.0:
            _finite_rate(minimum_score_rate, "minimum_score_rate")
        drop_legacy = old_legacy - new_legacy
        return {
            "passed": new_legacy >= minimum_score_rate and drop_legacy <= maximum_drop,
            "baseline_accuracy": old_legacy,
            "candidate_accuracy": new_legacy,
            "accuracy_drop": drop_legacy,
            "compatibility_mode": "legacy_accuracy_only_no_contract_validation",
        }
    validate_benchmark_result(baseline)
    validate_benchmark_result(candidate)
    for value in (minimum_score_rate, maximum_drop):
        _finite_rate(value, "Regression threshold")
    contract_keys = ("suite", "suite_sha256", "comparison_context", "seed", "scorer", "cases")
    if any(baseline[key] != candidate[key] for key in contract_keys):
        raise ValueError("Baseline and candidate benchmark contracts are incompatible")
    old = _finite_rate(baseline["score_rate"], "baseline score_rate")
    new = _finite_rate(candidate["score_rate"], "candidate score_rate")
    old_dimensions = baseline["dimensions"]
    new_dimensions = candidate["dimensions"]
    if not isinstance(old_dimensions, dict) or not isinstance(new_dimensions, dict) or set(old_dimensions) != set(new_dimensions):
        raise ValueError("Baseline and candidate dimensions are incompatible")
    dimension_changes: dict[str, float] = {}
    for dimension in old_dimensions:
        old_metrics, new_metrics = old_dimensions[dimension], new_dimensions[dimension]
        if not isinstance(old_metrics, dict) or not isinstance(new_metrics, dict) or old_metrics["cases"] != new_metrics["cases"]:
            raise ValueError("Baseline and candidate dimension case counts are incompatible")
        old_dimension_rate = _finite_rate(old_metrics["score_rate"], "baseline dimension score_rate")
        new_dimension_rate = _finite_rate(new_metrics["score_rate"], "candidate dimension score_rate")
        dimension_changes[str(dimension)] = new_dimension_rate - old_dimension_rate
    drop = old - new
    return {
        "passed": new >= minimum_score_rate and drop <= maximum_drop,
        "baseline_score_rate": old, "candidate_score_rate": new,
        "score_rate_change": new - old, "dimension_score_rate_changes": dimension_changes,
        "significance_claimed": False,
    }


def write_benchmark_report(report: dict[str, object], path: str | Path) -> None:
    """Validate and write a deterministic benchmark result."""
    validate_benchmark_result(report)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
