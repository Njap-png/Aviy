"""Deterministic paired statistical analysis for compatible benchmark reports.

This module provides case-level paired bootstrap intervals and paired sign-flip
randomization tests. It does not turn synthetic fixtures into capability evidence.
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import json
import math
import random
from typing import cast

from aviy.evaluation.benchmarks import validate_benchmark_result

STATISTICAL_REPORT_FORMAT = "aviy-statistical-analysis-v1"
STATISTICAL_METHOD_VERSION = "paired_case_bootstrap_signflip_v1"
_ANALYSIS_IMPLEMENTATION = "paired-case-bootstrap-percentile-and-signflip-holm-v1"


def _canonical(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    )


def _sha256(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _finite_float(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite numeric value")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite numeric value")
    return result


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _bootstrap_interval(
    differences: list[float],
    *,
    seed: int,
    resamples: int,
    confidence_level: float,
) -> tuple[float, float]:
    rng = random.Random(seed)
    count = len(differences)
    means = [
        sum(differences[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(resamples)
    ]
    tail = (1.0 - confidence_level) / 2.0
    return _quantile(means, tail), _quantile(means, 1.0 - tail)


def _sign_flip_p_value(
    differences: list[float], *, seed: int, permutations: int
) -> tuple[float, str, int]:
    """Two-sided paired sign-flip test under the sharp-null exchangeability assumption."""
    observed = abs(sum(differences) / len(differences))
    count = len(differences)
    if count <= 16:
        extreme = 0
        total = 1 << count
        for signs in itertools.product((-1.0, 1.0), repeat=count):
            statistic = abs(
                sum(value * sign for value, sign in zip(differences, signs, strict=True))
                / count
            )
            if statistic >= observed - 1e-15:
                extreme += 1
        return extreme / total, "exact_sign_flip", total

    rng = random.Random(seed)
    extreme = 0
    for _ in range(permutations):
        statistic = abs(
            sum(value * (1.0 if rng.getrandbits(1) else -1.0) for value in differences)
            / count
        )
        if statistic >= observed - 1e-15:
            extreme += 1
    return (extreme + 1) / (permutations + 1), "monte_carlo_sign_flip", permutations


def _holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for index, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (total - index) * value))
        adjusted[name] = running
    return adjusted


def _implementation_fingerprint() -> str:
    source = "\\n".join(
        inspect.getsource(function)
        for function in (
            _quantile,
            _bootstrap_interval,
            _sign_flip_p_value,
            _holm_adjust,
            _case_rows,
            _validate_compatible_reports,
            _analysis_payload,
        )
    )
    return hashlib.sha256(
        (_ANALYSIS_IMPLEMENTATION + "\\n" + source).encode("utf-8")
    ).hexdigest()


def _case_rows(report: dict[str, object]) -> dict[str, tuple[str, float]]:
    outputs = report["outputs"]
    assert isinstance(outputs, list)
    rows: dict[str, tuple[str, float]] = {}
    for item in outputs:
        assert isinstance(item, dict)
        rows[str(item["case_id"])] = (
            str(item["dimension"]), 1.0 if item["score"] is True else 0.0
        )
    return rows


def _validate_compatible_reports(
    baseline: dict[str, object], candidate: dict[str, object]
) -> tuple[dict[str, tuple[str, float]], dict[str, tuple[str, float]]]:
    validate_benchmark_result(baseline)
    validate_benchmark_result(candidate)
    contract_keys = ("suite", "suite_sha256", "comparison_context", "seed", "scorer", "repeatability_runs")
    if any(baseline[key] != candidate[key] for key in contract_keys):
        raise ValueError("Statistical analysis requires compatible benchmark contracts")
    old_rows = _case_rows(baseline)
    new_rows = _case_rows(candidate)
    if set(old_rows) != set(new_rows):
        raise ValueError("Statistical analysis requires complete paired case IDs")
    if any(old_rows[key][0] != new_rows[key][0] for key in old_rows):
        raise ValueError("Statistical analysis requires matching case dimensions")
    return old_rows, new_rows


def _analysis_payload(
    baseline: dict[str, object],
    candidate: dict[str, object],
    *,
    seed: int,
    bootstrap_resamples: int,
    confidence_level: float,
    minimum_cases: int,
    minimum_dimension_cases: int,
    alpha: float,
    practical_threshold: float,
    permutations: int,
) -> dict[str, object]:
    old_rows, new_rows = _validate_compatible_reports(baseline, candidate)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if isinstance(bootstrap_resamples, bool) or not isinstance(bootstrap_resamples, int) or bootstrap_resamples < 100:
        raise ValueError("bootstrap_resamples must be an integer of at least 100")
    if isinstance(permutations, bool) or not isinstance(permutations, int) or permutations < 100:
        raise ValueError("permutations must be an integer of at least 100")
    if (
        isinstance(confidence_level, bool)
        or not math.isfinite(confidence_level)
        or not 0.0 < confidence_level < 1.0
    ):
        raise ValueError("confidence_level must be finite and between zero and one")
    if isinstance(minimum_cases, bool) or not isinstance(minimum_cases, int) or minimum_cases < 2:
        raise ValueError("minimum_cases must be an integer of at least two")
    if isinstance(minimum_dimension_cases, bool) or not isinstance(minimum_dimension_cases, int) or minimum_dimension_cases < 2:
        raise ValueError("minimum_dimension_cases must be an integer of at least two")
    if isinstance(alpha, bool) or not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be finite and between zero and one")
    if isinstance(practical_threshold, bool) or not math.isfinite(practical_threshold) or practical_threshold < 0.0:
        raise ValueError("practical_threshold must be finite and non-negative")

    differences_by_dimension: dict[str, list[float]] = {}
    case_differences: list[dict[str, object]] = []
    for case_id in sorted(old_rows):
        dimension, old_score = old_rows[case_id]
        difference = new_rows[case_id][1] - old_score
        differences_by_dimension.setdefault(dimension, []).append(difference)
        case_differences.append({
            "case_id": case_id, "dimension": dimension, "score_rate_change": difference,
        })
    all_differences = [
        _finite_float(item["score_rate_change"], field="score_rate_change")
        for item in case_differences
    ]
    if len(all_differences) < minimum_cases:
        raise ValueError("Operational minimum case floor not met")

    dimensions: dict[str, dict[str, object]] = {}
    raw_p_values: dict[str, float] = {}
    for dimension in sorted(differences_by_dimension):
        differences = differences_by_dimension[dimension]
        if len(differences) < minimum_dimension_cases:
            raise ValueError(
                f"Operational minimum case floor not met for dimension: {dimension}"
            )
        dimension_seed = seed + int(hashlib.sha256(dimension.encode("utf-8")).hexdigest()[:8], 16)
        low, high = _bootstrap_interval(
            differences, seed=dimension_seed, resamples=bootstrap_resamples,
            confidence_level=confidence_level,
        )
        p_value, test_method, test_count = _sign_flip_p_value(
            differences, seed=dimension_seed, permutations=permutations,
        )
        raw_p_values[dimension] = p_value
        dimensions[dimension] = {
            "cases": len(differences),
            "score_rate_change": sum(differences) / len(differences),
            "confidence_interval": [low, high],
            "p_value": p_value,
            "test_method": test_method,
            "test_iterations": test_count,
        }

    overall_low, overall_high = _bootstrap_interval(
        all_differences, seed=seed, resamples=bootstrap_resamples,
        confidence_level=confidence_level,
    )
    overall_p, overall_method, overall_iterations = _sign_flip_p_value(
        all_differences, seed=seed, permutations=permutations,
    )
    adjusted = _holm_adjust(raw_p_values)
    for dimension, metrics in dimensions.items():
        adjusted_p = adjusted[dimension]
        metrics["holm_adjusted_p_value"] = adjusted_p
        metrics["statistically_significant"] = adjusted_p <= alpha
        metrics["practically_meaningful"] = (
            abs(_finite_float(
                metrics["score_rate_change"], field="score_rate_change"
            )) >= practical_threshold
        )
    return {
        "format": STATISTICAL_REPORT_FORMAT,
        "method_version": STATISTICAL_METHOD_VERSION,
        "implementation_sha256": _implementation_fingerprint(),
        "baseline_fingerprint": str(baseline["reproducibility_fingerprint"]),
        "candidate_fingerprint": str(candidate["reproducibility_fingerprint"]),
        "analysis_config": {
            "seed": seed, "bootstrap_resamples": bootstrap_resamples,
            "confidence_level": confidence_level, "minimum_cases": minimum_cases,
            "minimum_dimension_cases": minimum_dimension_cases, "alpha": alpha,
            "practical_threshold": practical_threshold, "permutations": permutations,
            "hypothesis_family": sorted(differences_by_dimension),
            "multiple_comparison_method": "holm",
        },
        "cases": len(all_differences),
        "case_differences": case_differences,
        "overall": {
            "score_rate_change": sum(all_differences) / len(all_differences),
            "confidence_interval": [overall_low, overall_high],
            "p_value": overall_p, "test_method": overall_method,
            "test_iterations": overall_iterations,
        },
        "dimensions": dimensions,
        "interpretation": {
            "interval": "Percentile paired-case bootstrap interval; repeated calls are not independent cases.",
            "test": "Two-sided paired sign-flip randomization test under the sharp-null exchangeability assumption.",
            "multiplicity": "Holm family-wise error adjustment across the predeclared dimensions in this report.",
            "practical_importance": "Evaluated separately using the declared absolute score-rate threshold.",
            "limitations": "Statistical results do not establish model capability, correctness, causal attribution, or practical value.",
            "synthetic_data": "Synthetic fixtures are software tests only and are not Aviy model results.",
        },
    }


def analyze_regression(
    baseline: dict[str, object],
    candidate: dict[str, object],
    *,
    seed: int = 42,
    bootstrap_resamples: int = 10000,
    confidence_level: float = 0.95,
    minimum_cases: int = 20,
    minimum_dimension_cases: int = 10,
    alpha: float = 0.05,
    practical_threshold: float = 0.01,
    permutations: int = 20000,
) -> dict[str, object]:
    """Create a deterministic inferential report from compatible paired reports.

    Minimum case counts are explicit operational floors, not guarantees of power.
    """
    payload = _analysis_payload(
        baseline, candidate, seed=seed, bootstrap_resamples=bootstrap_resamples,
        confidence_level=confidence_level, minimum_cases=minimum_cases,
        minimum_dimension_cases=minimum_dimension_cases, alpha=alpha,
        practical_threshold=practical_threshold, permutations=permutations,
    )
    return {
        **payload,
        "report_sha256": _sha256(payload),
    }


def validate_statistical_report(
    report: dict[str, object],
    baseline: dict[str, object],
    candidate: dict[str, object],
) -> None:
    """Recompute analysis from the exact source reports and reject tampering."""
    if not isinstance(report, dict) or "analysis_config" not in report:
        raise ValueError("Statistical report schema is invalid")
    config = report["analysis_config"]
    if not isinstance(config, dict) or set(config) != {
        "seed", "bootstrap_resamples", "confidence_level", "minimum_cases",
        "minimum_dimension_cases", "alpha", "practical_threshold", "permutations",
        "hypothesis_family", "multiple_comparison_method",
    }:
        raise ValueError("Statistical report analysis configuration is invalid")
    if config["multiple_comparison_method"] != "holm":
        raise ValueError("Unsupported multiple-comparison method")
    expected = analyze_regression(
        baseline, candidate,
        seed=cast(int, config["seed"]), bootstrap_resamples=cast(int, config["bootstrap_resamples"]),
        confidence_level=cast(float, config["confidence_level"]), minimum_cases=cast(int, config["minimum_cases"]),
        minimum_dimension_cases=cast(int, config["minimum_dimension_cases"]), alpha=cast(float, config["alpha"]),
        practical_threshold=cast(float, config["practical_threshold"]), permutations=cast(int, config["permutations"]),
    )
    if report != expected:
        raise ValueError("Statistical report content or fingerprint mismatch")
