from __future__ import annotations

import copy
from typing import Any

import pytest

from aviy.evaluation.measurement_report import (
    create_measurement_report,
    validate_measurement_report,
)
from aviy.evaluation.scoring import get_scorer_contract
from aviy.evaluation.suite_manifest import create_suite_manifest
from aviy.evaluation.task_blueprint import create_task_blueprint


def _blueprint_fields() -> dict[str, Any]:
    return {
        "format": "aviy-evaluation-task-blueprint-v1",
        "version": 1,
        "task_id": "synthetic-report-task",
        "revision": 1,
        "status": "eligible_for_external_review",
        "dimension": "mathematics",
        "construct": "Exact arithmetic result for one synthetic expression.",
        "language": "en",
        "population_scope": {
            "target_population": "Synthetic arithmetic cases",
            "exclusions": ["External benchmark material"],
        },
        "task_family": "closed_form_arithmetic",
        "input_contract": {"prompt_type": "plain_text"},
        "response_contract": {"response_type": "plain_text"},
        "unit_of_analysis": "One independent arithmetic case.",
        "sampling_plan": {
            "sampling_frame": "Synthetic test fixture",
            "strata": ["single_step"],
            "inclusion_criteria": ["Finite integer operands"],
            "exclusion_criteria": ["External source material"],
            "target_count": 1,
            "rationale": "Validate the report contract only.",
        },
        "scoring_contract": {
            "kind": "deterministic",
            "scorer_id": "normalized_exact_match",
            "scorer_version": "1",
            "unit": None,
            "absolute_tolerance": None,
        },
        "failure_policy": {
            "missing": "count_as_failure",
            "malformed": "hold",
            "refused": "count_as_failure",
            "timed_out": "count_as_failure",
            "unparseable": "hold",
        },
        "contamination_plan": {
            "exposure_risks": ["Synthetic fixture only"],
            "overlap_checks": ["No external corpus consulted"],
            "access_controls": ["Fixture remains in test code"],
        },
        "rights_packet_ref": "synthetic://rights",
        "privacy_review_ref": "synthetic://privacy",
        "authorship_record_ref": "synthetic://authorship",
        "limitations": ["Does not establish task validity."],
        "supported_claims": ["The synthetic report contract validates."],
        "prohibited_claims": ["No real model capability claim."],
        "created_at": "2026-12-04T00:00:00Z",
        "updated_at": "2026-12-04T00:00:00Z",
    }


def _suite() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    blueprint = create_task_blueprint(_blueprint_fields())
    scorer = get_scorer_contract("normalized_exact_match", "1")
    fields = {
        "format": "aviy-evaluation-suite-manifest-v1",
        "version": 1,
        "suite_id": "synthetic-report-suite",
        "revision": 1,
        "status": "draft",
        "language": "en",
        "tasks": [{
            "task_id": blueprint["task_id"],
            "revision": 1,
            "dimension": "mathematics",
            "stratum": "single_step",
            "blueprint_sha256": blueprint["blueprint_sha256"],
        }],
        "cases": [{
            "case_id": "synthetic-report-case-001",
            "task_id": blueprint["task_id"],
            "task_revision": 1,
            "dimension": "mathematics",
            "stratum": "single_step",
            "content_sha256": "1" * 64,
        }],
        "measurement_contracts": [{
            "task_id": blueprint["task_id"],
            "task_revision": 1,
            "kind": "deterministic",
            "contract_id": scorer.scorer_id,
            "contract_version": scorer.version,
            "contract_sha256": scorer.implementation_sha256,
        }],
        "sampling_plan": {
            "sampling_frame": "Synthetic fixture",
            "strata": ["single_step"],
            "inclusion_criteria": ["Synthetic arithmetic case"],
            "exclusion_criteria": ["External material"],
            "rationale": "Software contract validation only.",
        },
        "contamination_review": {
            "reference": "synthetic://contamination",
            "status": "pending",
        },
        "rights_review": {"reference": "synthetic://rights-review", "status": "pending"},
        "provenance_review": {"reference": "synthetic://provenance", "status": "pending"},
        "authorship_review": {"reference": "synthetic://authorship-review", "status": "pending"},
        "privacy_review": {"reference": "synthetic://privacy-review", "status": "pending"},
        "created_at": "2026-12-04T00:00:00Z",
        "operator_metadata": {
            "operator_ref": "synthetic://operator",
            "environment": "synthetic-test",
        },
    }
    return create_suite_manifest(fields, [blueprint]), [blueprint]


def _report_fields(
    manifest: dict[str, Any], *, outcome: str = "scored", score: bool | None = True
) -> dict[str, Any]:
    blueprint = manifest["tasks"][0]
    scorer = manifest["measurement_contracts"][0]
    counts = {
        "scored": 0, "refused": 0, "malformed": 0, "timeout": 0,
        "execution_error": 0, "missing": 0, "human_review_pending": 0,
        "human_review_unresolved": 0, "excluded_predeclared": 0,
    }
    counts[outcome] = 1
    metrics: list[dict[str, Any]] = []
    if outcome == "scored":
        contract = get_scorer_contract("normalized_exact_match", "1")
        metrics = [{
            "dimension": "mathematics",
            "name": contract.metric_name,
            "value": float(bool(score)),
            "unit": "proportion",
            "denominator": 1,
            "aggregation": "arithmetic_mean_of_boolean_case_results",
            "scorer_id": scorer["contract_id"],
            "scorer_version": scorer["contract_version"],
            "scorer_sha256": scorer["contract_sha256"],
            "scoring_unit": None,
            "absolute_tolerance": None,
            "uncertainty_method": "not_computed",
            "limitations": [
                "Deterministic scorer result only; not semantic correctness or general capability."
            ],
        }]
    return {
        "format": "aviy-measurement-report-v1",
        "version": 1,
        "run_id": "synthetic-run-001",
        "created_at": "2026-12-04T00:00:00Z",
        "run_status": "completed" if outcome == "scored" else "blocked" if outcome == "missing" else "incomplete",
        "synthetic": True,
        "suite_manifest_sha256": manifest["manifest_sha256"],
        "suite_id": manifest["suite_id"],
        "suite_revision": manifest["revision"],
        "task_blueprints": [{
            "task_id": blueprint["task_id"],
            "revision": blueprint["revision"],
            "blueprint_sha256": blueprint["blueprint_sha256"],
        }],
        "run_contract_sha256": "2" * 64,
        "model_evidence": {
            "artifact_ref": None,
            "tokenizer_ref": None,
            "configuration_ref": None,
            "training_evidence_ref": None,
        },
        "generation_boundary": {
            "generation_settings_ref": "synthetic://generation",
            "runtime_ref": "synthetic://runtime",
            "hardware_ref": "synthetic://hardware",
            "measurement_boundary": "Synthetic fixture; no generation occurred.",
        },
        "cases": [{
            "case_id": "synthetic-report-case-001",
            "task_id": blueprint["task_id"],
            "task_revision": 1,
            "dimension": "mathematics",
            "stratum": "single_step",
            "outcome": outcome,
            "scorer_contract": {
                "kind": scorer["kind"],
                "id": scorer["contract_id"],
                "version": scorer["contract_version"],
                "sha256": scorer["contract_sha256"],
            },
            "score": score,
            "output_ref": None,
            "error_category": "preflight_blocked" if outcome == "missing" else None,
        }],
        "outcome_counts": counts,
        "coverage": {
            "by_dimension": [{
                "dimension": "mathematics", "manifest_cases": 1,
                "scored_cases": counts["scored"],
            }],
            "by_stratum": [{
                "stratum": "single_step", "manifest_cases": 1,
                "scored_cases": counts["scored"],
            }],
        },
        "denominator": {
            "definition": "all_manifest_cases",
            "manifest_cases": 1,
            "scored_cases": counts["scored"],
            "missing_data_policy": (
                "All manifest cases retained; only scored outcomes enter deterministic metric denominators."
            ),
        },
        "metrics": metrics,
        "human_review": {
            "assigned": 0, "completed": 0, "abstained": 0,
            "invalid": 0, "adjudicated": 0, "unresolved": 0,
        },
        "limitations": ["Synthetic contract test; no model run or capability measurement."],
        "supported_claims": ["The synthetic report contract validates."] if outcome == "scored" else [],
        "prohibited_claims": ["No real model capability claim."],
        "blockers": ["synthetic_preflight_blocked"] if outcome == "missing" else [],
    }


def test_valid_synthetic_completed_report_recomputes_metrics_and_hashes() -> None:
    manifest, blueprints = _suite()
    report = create_measurement_report(_report_fields(manifest), manifest, blueprints)

    validate_measurement_report(report, manifest, blueprints)

    assert report["format"] == "aviy-measurement-report-v1"
    assert report["outcome_counts"]["scored"] == 1
    assert report["metrics"][0]["value"] == 1.0
    assert len(report["report_sha256"]) == 64
    assert len(report["cases"][0]["case_sha256"]) == 64


def test_blocked_report_has_no_scores_or_metrics() -> None:
    manifest, blueprints = _suite()
    fields = _report_fields(manifest, outcome="missing", score=None)
    report = create_measurement_report(fields, manifest, blueprints)

    assert report["run_status"] == "blocked"
    assert report["metrics"] == []
    assert report["cases"][0]["score"] is None


def test_tampered_report_and_case_rows_are_rejected() -> None:
    manifest, blueprints = _suite()
    report = create_measurement_report(_report_fields(manifest), manifest, blueprints)
    tampered = copy.deepcopy(report)
    tampered["metrics"][0]["value"] = 0.0

    with pytest.raises(ValueError, match="Aggregate metrics"):
        validate_measurement_report(tampered, manifest, blueprints)

    tampered = copy.deepcopy(report)
    tampered["cases"][0]["score"] = False
    with pytest.raises(ValueError, match="Case result fingerprint"):
        validate_measurement_report(tampered, manifest, blueprints)


def test_missing_extra_and_duplicate_case_rows_are_rejected() -> None:
    manifest, blueprints = _suite()
    fields = _report_fields(manifest)
    fields["cases"] = []
    with pytest.raises(ValueError, match="exactly one row"):
        create_measurement_report(fields, manifest, blueprints)

    fields = _report_fields(manifest)
    fields["cases"].append(copy.deepcopy(fields["cases"][0]))
    with pytest.raises(ValueError, match="exactly one row"):
        create_measurement_report(fields, manifest, blueprints)


def test_scores_on_failure_outcomes_and_blocked_metrics_are_rejected() -> None:
    manifest, blueprints = _suite()
    fields = _report_fields(manifest, outcome="missing", score=True)
    with pytest.raises(ValueError, match="score cannot be attached"):
        create_measurement_report(fields, manifest, blueprints)


def test_synthetic_report_cannot_claim_real_model_evidence() -> None:
    manifest, blueprints = _suite()
    fields = _report_fields(manifest)
    fields["model_evidence"]["artifact_ref"] = "artifact://real-model"
    with pytest.raises(ValueError, match="Synthetic reports"):
        create_measurement_report(fields, manifest, blueprints)


def test_report_cannot_claim_beyond_blueprint_supported_claims() -> None:
    manifest, blueprints = _suite()
    fields = _report_fields(manifest)
    fields["supported_claims"] = ["Aviy is safe and reliable."]
    with pytest.raises(ValueError, match="broader"):
        create_measurement_report(fields, manifest, blueprints)


def test_unknown_fields_non_finite_metrics_and_bad_timestamps_are_rejected() -> None:
    manifest, blueprints = _suite()
    fields = _report_fields(manifest)
    fields["unrecognized"] = True
    with pytest.raises(ValueError, match="unknown"):
        create_measurement_report(fields, manifest, blueprints)

    fields = _report_fields(manifest)
    fields["metrics"][0]["value"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        create_measurement_report(fields, manifest, blueprints)

    fields = _report_fields(manifest)
    fields["created_at"] = "2026-02-30T00:00:00Z"
    with pytest.raises(ValueError, match="valid UTC"):
        create_measurement_report(fields, manifest, blueprints)


def test_completed_report_cannot_contain_pending_outcomes() -> None:
    manifest, blueprints = _suite()
    fields = _report_fields(manifest, outcome="human_review_pending", score=None)
    fields["run_status"] = "completed"
    fields["blockers"] = []
    with pytest.raises(ValueError, match="Completed reports"):
        create_measurement_report(fields, manifest, blueprints)
