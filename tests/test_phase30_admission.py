from __future__ import annotations

from typing import Any

import pytest

from aviy.evaluation.admission import (
    create_measurement_admission,
    validate_measurement_admission,
)
from aviy.evaluation.measurement_report import create_measurement_report
from aviy.evaluation.scoring import get_scorer_contract
from aviy.evaluation.suite_manifest import create_suite_manifest
from aviy.evaluation.task_blueprint import create_task_blueprint


def _blueprint() -> dict[str, Any]:
    return create_task_blueprint({
        "format": "aviy-evaluation-task-blueprint-v1",
        "version": 1,
        "task_id": "admission-task",
        "revision": 1,
        "status": "eligible_for_external_review",
        "dimension": "mathematics",
        "construct": "Exact result for one synthetic arithmetic expression.",
        "language": "en",
        "population_scope": {
            "target_population": "Synthetic arithmetic cases",
            "exclusions": ["External material"],
        },
        "task_family": "closed_form_arithmetic",
        "input_contract": {"prompt_type": "plain_text"},
        "response_contract": {"response_type": "plain_text"},
        "unit_of_analysis": "One synthetic arithmetic case.",
        "sampling_plan": {
            "sampling_frame": "Synthetic test fixture",
            "strata": ["single_step"],
            "inclusion_criteria": ["Finite integer operands"],
            "exclusion_criteria": ["External material"],
            "target_count": 1,
            "rationale": "Software contract test only.",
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
        "supported_claims": ["Synthetic schema validation only."],
        "prohibited_claims": ["No real capability claim."],
        "created_at": "2026-12-04T00:00:00Z",
        "updated_at": "2026-12-04T00:00:00Z",
    })


def _inputs(*, synthetic: bool = True, outcome: str = "scored"):
    blueprint = _blueprint()
    scorer = get_scorer_contract("normalized_exact_match", "1")
    manifest = create_suite_manifest({
        "format": "aviy-evaluation-suite-manifest-v1",
        "version": 1,
        "suite_id": "admission-suite",
        "revision": 1,
        "status": "eligible_for_external_review",
        "language": "en",
        "tasks": [{
            "task_id": blueprint["task_id"],
            "revision": 1,
            "dimension": "mathematics",
            "stratum": "single_step",
            "blueprint_sha256": blueprint["blueprint_sha256"],
        }],
        "cases": [{
            "case_id": "admission-case-001",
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
            "inclusion_criteria": ["One synthetic case"],
            "exclusion_criteria": ["External material"],
            "rationale": "Contract validation only.",
        },
        "contamination_review": {"reference": "synthetic://contamination", "status": "pending"},
        "rights_review": {"reference": "synthetic://rights", "status": "pending"},
        "provenance_review": {"reference": "synthetic://provenance", "status": "pending"},
        "authorship_review": {"reference": "synthetic://authorship", "status": "pending"},
        "privacy_review": {"reference": "synthetic://privacy", "status": "pending"},
        "created_at": "2026-12-04T00:00:00Z",
        "operator_metadata": {
            "operator_ref": "synthetic://operator",
            "environment": "synthetic-test",
        },
    }, [blueprint])
    score = True if outcome == "scored" else None
    counts = {
        "scored": int(outcome == "scored"),
        "refused": 0,
        "malformed": 0,
        "timeout": 0,
        "execution_error": 0,
        "missing": int(outcome == "missing"),
        "human_review_pending": int(outcome == "human_review_pending"),
        "human_review_unresolved": 0,
        "excluded_predeclared": 0,
    }
    metrics = []
    if outcome == "scored":
        metrics = [{
            "dimension": "mathematics",
            "name": scorer.metric_name,
            "value": 1.0,
            "unit": "proportion",
            "denominator": 1,
            "aggregation": "arithmetic_mean_of_boolean_case_results",
            "scorer_id": scorer.scorer_id,
            "scorer_version": scorer.version,
            "scorer_sha256": scorer.implementation_sha256,
            "scoring_unit": None,
            "absolute_tolerance": None,
            "uncertainty_method": "not_computed",
            "limitations": [
                "Deterministic scorer result only; not semantic correctness or general capability."
            ],
        }]
    report = create_measurement_report({
        "format": "aviy-measurement-report-v1",
        "version": 1,
        "run_id": "admission-run",
        "created_at": "2026-12-04T00:00:00Z",
        "run_status": (
            "completed" if outcome == "scored"
            else "blocked" if outcome == "missing"
            else "incomplete"
        ),
        "synthetic": synthetic,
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
            "artifact_ref": None if synthetic else "artifact://sha256/aaa",
            "tokenizer_ref": None if synthetic else "tokenizer://sha256/bbb",
            "configuration_ref": None if synthetic else "config://sha256/ccc",
            "training_evidence_ref": None if synthetic else "evidence://training",
        },
        "generation_boundary": {
            "generation_settings_ref": "synthetic://generation",
            "runtime_ref": "synthetic://runtime",
            "hardware_ref": "synthetic://hardware",
            "measurement_boundary": "Synthetic contract fixture only.",
        },
        "cases": [{
            "case_id": "admission-case-001",
            "task_id": blueprint["task_id"],
            "task_revision": 1,
            "dimension": "mathematics",
            "stratum": "single_step",
            "outcome": outcome,
            "scorer_contract": {
                "kind": "deterministic",
                "id": scorer.scorer_id,
                "version": scorer.version,
                "sha256": scorer.implementation_sha256,
            },
            "score": score,
            "output_ref": None,
            "error_category": (
                "preflight_blocked" if outcome == "missing" else None
            ),
        }],
        "outcome_counts": counts,
        "coverage": {
            "by_dimension": [{
                "dimension": "mathematics",
                "manifest_cases": 1,
                "scored_cases": counts["scored"],
            }],
            "by_stratum": [{
                "stratum": "single_step",
                "manifest_cases": 1,
                "scored_cases": counts["scored"],
            }],
        },
        "denominator": {
            "definition": "all_manifest_cases",
            "manifest_cases": 1,
            "scored_cases": counts["scored"],
            "missing_data_policy": (
                "All manifest cases retained; only scored outcomes enter "
                "deterministic metric denominators."
            ),
        },
        "metrics": metrics,
        "human_review": {
            "assigned": 0, "completed": 0, "abstained": 0,
            "invalid": 0, "adjudicated": 0, "unresolved": 0,
        },
        "limitations": ["Synthetic admission contract test only."],
        "supported_claims": ["Synthetic schema validation only."] if outcome == "scored" else [],
        "prohibited_claims": ["No real capability claim."],
        "blockers": ["synthetic_preflight_blocked"] if outcome == "missing" else [],
    }, manifest, [blueprint])
    return manifest, [blueprint], report


def _legacy_report(manifest: dict[str, Any]) -> dict[str, object]:
    scorer = get_scorer_contract("normalized_exact_match", "1").as_dict()
    return {
        "format": "aviy-capability-benchmark-report-v2",
        "synthetic": False,
        "claim_type": "observed_model_output_not_general_capability_proof",
        "contract": {
            "contract_sha256": "2" * 64,
            "evaluation_dataset": {
                "suite": manifest["suite_id"],
                "case_count": 1,
                "measurement_suite_manifest_sha256": manifest["manifest_sha256"],
            },
            "scorer": scorer,
            "training_provenance": {"evidence_sha256": "c" * 64},
            "evaluation_dataset_verification": {
                "evidence_sha256": "d" * 64,
                "suite_manifest_sha256": manifest["manifest_sha256"],
            },
        },
        "contract_sha256": "2" * 64,
        "results": {
            "outputs": [{
                "case_id": "admission-case-001",
                "dimension": "mathematics",
                "score": True,
            }],
        },
        "report_sha256": "e" * 64,
    }


def _evidence_context() -> dict[str, object]:
    return {
        "trust_roots_path": "C:/synthetic/trust-roots.json",
        "repository_root": "C:/synthetic/repository",
        "training_evidence_path": "C:/synthetic/training.json",
        "evaluation_evidence_path": "C:/synthetic/evaluation.json",
        "training_approval": object(),
        "training_scope": object(),
        "tokenizer_approval": object(),
        "tokenizer_scope": object(),
    }


def test_synthetic_report_is_held_without_batch7_handoff() -> None:
    manifest, blueprints, report = _inputs(synthetic=True)

    admission = create_measurement_admission(report, manifest, blueprints)

    assert admission["status"] == "HOLD"
    assert admission["blockers"] == ["synthetic_report_not_admissible"]
    assert admission["batch7_handoff"] == "none"
    validate_measurement_admission(admission)


def test_blocked_or_incomplete_report_is_held() -> None:
    for outcome in ("missing", "human_review_pending"):
        manifest, blueprints, report = _inputs(synthetic=False, outcome=outcome)

        admission = create_measurement_admission(report, manifest, blueprints)

        assert admission["status"] == "HOLD"
        assert admission["batch7_handoff"] == "none"


def test_missing_legacy_report_or_evidence_context_stays_on_hold() -> None:
    manifest, blueprints, report = _inputs(synthetic=False)

    without_report = create_measurement_admission(report, manifest, blueprints)
    without_context = create_measurement_admission(
        report, manifest, blueprints, capability_report=_legacy_report(manifest)
    )

    assert without_report["status"] == "HOLD"
    assert without_context["status"] == "HOLD"


def test_matching_legacy_report_reuses_batch7_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aviy.evaluation import capability
    from aviy.research import roadmap

    manifest, blueprints, report = _inputs(synthetic=False)
    legacy = _legacy_report(manifest)
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(capability, "validate_capability_report", lambda value: None)
    monkeypatch.setattr(
        roadmap, "_execution_verified",
        lambda value, context: calls.append({"report": value, "context": context}),
    )

    admission = create_measurement_admission(
        report,
        manifest,
        blueprints,
        capability_report=legacy,
        evidence_context=_evidence_context(),
    )

    assert admission["status"] == "eligible_for_external_review"
    assert admission["verified_evidence_sha256"] == ["c" * 64, "d" * 64]
    assert len(calls) == 1
    validate_measurement_admission(admission)


def test_mismatched_legacy_case_outcome_remains_on_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aviy.evaluation import capability
    from aviy.research import roadmap

    manifest, blueprints, report = _inputs(synthetic=False)
    legacy = _legacy_report(manifest)
    legacy["results"]["outputs"][0]["score"] = False  # type: ignore[index]
    monkeypatch.setattr(capability, "validate_capability_report", lambda value: None)
    monkeypatch.setattr(roadmap, "_execution_verified", lambda value, context: None)

    admission = create_measurement_admission(
        report,
        manifest,
        blueprints,
        capability_report=legacy,
        evidence_context=_evidence_context(),
    )

    assert admission["status"] == "HOLD"
    assert admission["blockers"] == [
        "batch7_cross_binding_or_evidence_verification_failed"
    ]


def test_admission_hash_tampering_and_approved_status_are_rejected() -> None:
    manifest, blueprints, report = _inputs(synthetic=True)
    admission = create_measurement_admission(report, manifest, blueprints)
    tampered = dict(admission)
    tampered["status"] = "approved"

    with pytest.raises(ValueError, match="status"):
        validate_measurement_admission(tampered)

    tampered = dict(admission)
    tampered["blockers"] = ["different"]
    with pytest.raises(ValueError, match="fingerprint"):
        validate_measurement_admission(tampered)
