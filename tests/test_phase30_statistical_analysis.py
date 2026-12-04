from __future__ import annotations

import copy

import pytest

from aviy.evaluation.benchmarks import BenchmarkCase, BenchmarkSuite, run_benchmark
from aviy.evaluation.statistics import (
    _holm_adjust,
    analyze_regression,
    validate_statistical_report,
)


def _reports() -> tuple[dict[str, object], dict[str, object]]:
    cases = tuple(
        BenchmarkCase(
            f"case-{index:02d}",
            "mathematics" if index < 10 else "knowledge_accuracy",
            f"Synthetic prompt {index}",
            "expected",
        )
        for index in range(20)
    )
    suite = BenchmarkSuite("synthetic-statistics-fixture", cases)
    baseline = run_benchmark(
        suite, lambda prompt: "expected",
        require_all_dimensions=False, repeatability_runs=2,
    )
    candidate = run_benchmark(
        suite,
        lambda prompt: "expected" if int(prompt.rsplit(" ", 1)[1]) % 4 else "different",
        require_all_dimensions=False, repeatability_runs=2,
    )
    return baseline, candidate


def test_paired_analysis_is_deterministic_and_validates_against_inputs() -> None:
    baseline, candidate = _reports()
    report = analyze_regression(
        baseline, candidate, seed=19, bootstrap_resamples=500,
        minimum_cases=20, minimum_dimension_cases=10, permutations=500,
    )
    repeated = analyze_regression(
        baseline, candidate, seed=19, bootstrap_resamples=500,
        minimum_cases=20, minimum_dimension_cases=10, permutations=500,
    )

    assert report == repeated
    assert report["format"] == "aviy-statistical-analysis-v1"
    overall = report["overall"]
    assert isinstance(overall, dict)
    assert overall["score_rate_change"] == -0.25
    dimensions = report["dimensions"]
    assert isinstance(dimensions, dict)
    assert set(dimensions) == {"knowledge_accuracy", "mathematics"}
    validate_statistical_report(report, baseline, candidate)


def test_statistical_report_rejects_tampering() -> None:
    baseline, candidate = _reports()
    report = analyze_regression(
        baseline, candidate, bootstrap_resamples=200,
        minimum_cases=20, minimum_dimension_cases=10, permutations=200,
    )
    tampered = copy.deepcopy(report)
    overall = tampered["overall"]
    assert isinstance(overall, dict)
    overall["score_rate_change"] = 0.0
    with pytest.raises(ValueError, match="mismatch"):
        validate_statistical_report(tampered, baseline, candidate)


def test_analysis_rejects_incompatible_case_sets_and_insufficient_floors() -> None:
    baseline, candidate = _reports()
    too_small = run_benchmark(
        BenchmarkSuite(
            "synthetic-statistics-fixture",
            (BenchmarkCase("other", "mathematics", "Prompt", "expected"),),
        ),
        lambda prompt: "expected",
        require_all_dimensions=False, repeatability_runs=2,
    )
    with pytest.raises(ValueError, match="compatible benchmark contracts"):
        analyze_regression(
            baseline, too_small, minimum_cases=2, minimum_dimension_cases=2,
            bootstrap_resamples=100, permutations=100,
        )
    with pytest.raises(ValueError, match="operational minimum"):
        analyze_regression(
            baseline, candidate, minimum_cases=21, minimum_dimension_cases=10,
            bootstrap_resamples=100, permutations=100,
        )


def test_analysis_rejects_invalid_statistical_settings() -> None:
    baseline, candidate = _reports()
    with pytest.raises(ValueError, match="confidence_level"):
        analyze_regression(
            baseline, candidate, confidence_level=1.0,
            bootstrap_resamples=100, permutations=100,
        )


def test_holm_adjustment_is_monotone_and_bounded() -> None:
    adjusted = _holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted["a"] == pytest.approx(0.03)
    assert adjusted["c"] == pytest.approx(0.06)
    assert adjusted["b"] == pytest.approx(0.06)
    assert all(0.0 <= value <= 1.0 for value in adjusted.values())
