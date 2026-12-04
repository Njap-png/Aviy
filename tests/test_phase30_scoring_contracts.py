from __future__ import annotations

import copy

import pytest

from aviy.evaluation.benchmarks import (
    BenchmarkCase,
    BenchmarkSuite,
    compare_regression,
    run_benchmark,
    validate_benchmark_result,
)
from aviy.evaluation.scoring import get_scorer_contract, score_prediction


def _suite() -> BenchmarkSuite:
    return BenchmarkSuite(
        "scoring-contract-fixture",
        (
            BenchmarkCase("case-a", "mathematics", "Compute A", "4"),
            BenchmarkCase("case-b", "knowledge_accuracy", "Compute B", "5"),
        ),
    )


def test_exact_match_contract_is_explicit_and_narrow() -> None:
    contract = get_scorer_contract()
    assert contract.scorer_id == "normalized_exact_match"
    assert contract.version == "1"
    assert contract.metric_name == "normalized_exact_match_rate"
    assert any("string agreement only" in item for item in contract.limitations)
    assert len(contract.implementation_sha256) == 64


def test_unknown_scorer_and_version_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported scorer"):
        get_scorer_contract("unknown")
    with pytest.raises(ValueError, match="Unsupported scorer"):
        get_scorer_contract("normalized_exact_match", "2")


def test_numeric_scorer_requires_explicit_matching_unit_and_tolerance() -> None:
    assert score_prediction(
        "numeric_absolute_tolerance", "1", "4.01 kg", "4 kg",
        unit="kg", absolute_tolerance=0.02,
    )
    assert not score_prediction(
        "numeric_absolute_tolerance", "1", "4.1 kg", "4 kg",
        unit="kg", absolute_tolerance=0.02,
    )
    with pytest.raises(ValueError, match="explicit unit"):
        get_scorer_contract("numeric_absolute_tolerance", "1")
    with pytest.raises(ValueError, match="exact unit"):
        score_prediction(
            "numeric_absolute_tolerance", "1", "4 g", "4 kg",
            unit="kg", absolute_tolerance=0.1,
        )
    with pytest.raises(ValueError, match="unambiguous number"):
        score_prediction(
            "numeric_absolute_tolerance", "1", "about 4 kg", "4 kg",
            unit="kg", absolute_tolerance=0.1,
        )
    with pytest.raises(ValueError, match="non-finite"):
        score_prediction(
            "numeric_absolute_tolerance", "1", "1e999 kg", "4 kg",
            unit="kg", absolute_tolerance=0.1,
        )


def test_benchmark_result_is_reproducible_and_excludes_timing() -> None:
    suite = _suite()
    first = run_benchmark(
        suite, lambda prompt: "4" if prompt.endswith("A") else "5",
        require_all_dimensions=False, repeatability_runs=2,
    )
    second = run_benchmark(
        suite, lambda prompt: "4" if prompt.endswith("A") else "5",
        require_all_dimensions=False, repeatability_runs=2,
    )
    validate_benchmark_result(first)
    assert first["reproducibility_fingerprint"] == second["reproducibility_fingerprint"]
    assert "reliability" not in first
    scorer = first["scorer"]
    assert isinstance(scorer, dict)
    assert scorer["id"] == "normalized_exact_match"


def test_result_validator_rejects_tampering_duplicate_ids_and_nonfinite_values() -> None:
    report = run_benchmark(
        _suite(), lambda prompt: "4",
        require_all_dimensions=False, repeatability_runs=2,
    )
    tampered = copy.deepcopy(report)
    tampered_outputs = tampered["outputs"]
    assert isinstance(tampered_outputs, list)
    first_tampered_output = tampered_outputs[0]
    assert isinstance(first_tampered_output, dict)
    first_tampered_output["prediction"] = "changed"
    with pytest.raises(ValueError, match="fingerprint"):
        validate_benchmark_result(tampered)

    duplicate = copy.deepcopy(report)
    duplicate_outputs = duplicate["outputs"]
    assert isinstance(duplicate_outputs, list)
    first_duplicate_output = duplicate_outputs[0]
    second_duplicate_output = duplicate_outputs[1]
    assert isinstance(first_duplicate_output, dict)
    assert isinstance(second_duplicate_output, dict)
    second_duplicate_output["case_id"] = first_duplicate_output["case_id"]
    with pytest.raises(ValueError, match="unique"):
        validate_benchmark_result(duplicate)

    nonfinite = copy.deepcopy(report)
    nonfinite["elapsed_seconds"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_benchmark_result(nonfinite)


def test_regression_requires_compatible_contracts_and_reports_dimensions() -> None:
    suite = _suite()
    baseline = run_benchmark(
        suite, lambda prompt: "4" if prompt.endswith("A") else "5",
        require_all_dimensions=False, repeatability_runs=2,
    )
    candidate = run_benchmark(
        suite, lambda prompt: "4" if prompt.endswith("A") else "wrong",
        require_all_dimensions=False, repeatability_runs=2,
    )
    result = compare_regression(baseline, candidate)
    changes = result["dimension_score_rate_changes"]
    assert isinstance(changes, dict)
    assert changes["knowledge_accuracy"] == -1.0
    assert result["significance_claimed"] is False

    incompatible = run_benchmark(
        BenchmarkSuite("different-suite", suite.cases),
        lambda prompt: "4",
        require_all_dimensions=False, repeatability_runs=2,
    )
    with pytest.raises(ValueError, match="incompatible"):
        compare_regression(baseline, incompatible)


def test_regression_rejects_changed_runtime_context() -> None:
    suite = _suite()
    baseline = run_benchmark(
        suite, lambda prompt: "4",
        require_all_dimensions=False, repeatability_runs=2,
        comparison_context={"model": "model-a"},
    )
    candidate = run_benchmark(
        suite, lambda prompt: "4",
        require_all_dimensions=False, repeatability_runs=2,
        comparison_context={"model": "model-b"},
    )
    with pytest.raises(ValueError, match="incompatible"):
        compare_regression(baseline, candidate)



def test_repeatability_requires_multiple_predictor_calls() -> None:
    with pytest.raises(ValueError, match="at least two"):
        run_benchmark(
            _suite(), lambda prompt: "4",
            require_all_dimensions=False, repeatability_runs=1,
        )
