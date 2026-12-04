from __future__ import annotations

import copy
import hashlib
from typing import Any

import pytest

from aviy.evaluation.bundle import (
    create_evaluation_bundle,
    validate_evaluation_bundle,
)
from aviy.evaluation.review_contracts import (
    create_adjudication,
    create_review_protocol,
    create_review_record,
    create_rubric,
)
from aviy.evaluation.suite_manifest import create_suite_manifest
from aviy.evaluation.task_blueprint import canonical_json, create_task_blueprint


def _rehash(document: dict[str, Any], field: str) -> None:
    payload = {key: value for key, value in document.items() if key != field}
    document[field] = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _blueprint() -> dict[str, Any]:
    return create_task_blueprint({
        "format": "aviy-evaluation-task-blueprint-v1",
        "version": 1,
        "task_id": "bundle-writing-task",
        "revision": 1,
        "status": "eligible_for_external_review",
        "dimension": "language_generation",
        "construct": "Assess clarity of a short synthetic explanation.",
        "language": "en",
        "population_scope": {
            "target_population": "Synthetic writing examples",
            "exclusions": ["External benchmark material"],
        },
        "task_family": "bounded_explanation",
        "input_contract": {"prompt_type": "synthetic_plain_text"},
        "response_contract": {"response_type": "plain_text"},
        "unit_of_analysis": "One independently authored synthetic response.",
        "sampling_plan": {
            "sampling_frame": "Synthetic test fixture",
            "strata": ["short_explanation"],
            "inclusion_criteria": ["Harmless synthetic content"],
            "exclusion_criteria": ["External source material"],
            "target_count": 1,
            "rationale": "Validate bundle cross-bindings only.",
        },
        "scoring_contract": {
            "kind": "human_rubric",
            "rubric_ref": "bundle-writing-rubric",
        },
        "failure_policy": {
            "missing": "hold",
            "malformed": "hold",
            "refused": "hold",
            "timed_out": "hold",
            "unparseable": "hold",
        },
        "contamination_plan": {
            "exposure_risks": ["Synthetic fixture only"],
            "overlap_checks": ["No external content consulted"],
            "access_controls": ["Fixture remains in test code"],
        },
        "rights_packet_ref": "synthetic://rights",
        "privacy_review_ref": "synthetic://privacy",
        "authorship_record_ref": "synthetic://authorship",
        "limitations": ["Does not establish writing quality."],
        "supported_claims": ["Synthetic contract validation only."],
        "prohibited_claims": ["No real model capability claim."],
        "created_at": "2026-12-04T00:00:00Z",
        "updated_at": "2026-12-04T00:00:00Z",
    })


def _rubric() -> dict[str, Any]:
    return create_rubric({
        "format": "aviy-evaluation-rubric-v1",
        "version": 1,
        "rubric_id": "bundle-writing-rubric",
        "revision": 1,
        "status": "eligible_for_external_review",
        "scoring_mode": "weighted",
        "weight_tolerance": 0.000001,
        "criteria": [{
            "criterion_id": "clarity",
            "name": "Clarity",
            "construct": "Whether the explanation is understandable.",
            "weight": 1.0,
            "scale_min": 0,
            "scale_max": 1,
            "anchors": [
                {"score": 0, "description": "Not understandable."},
                {"score": 1, "description": "Understandable."},
            ],
            "critical_failure": False,
            "evidence_required": True,
            "not_applicable_policy": {"allowed": False, "reporting": "not_permitted"},
        }],
        "created_at": "2026-12-04T00:00:00Z",
        "updated_at": "2026-12-04T00:00:00Z",
    })


def _protocol() -> dict[str, Any]:
    return create_review_protocol({
        "format": "aviy-evaluation-review-protocol-v1",
        "version": 1,
        "protocol_id": "bundle-review-protocol",
        "revision": 1,
        "minimum_independent_reviewers": 2,
        "assignment_seed": 19,
        "disagreement_rule": "Adjudicate differing criterion scores.",
        "adjudicator_scope_ref": "synthetic://adjudicator-scope",
        "agreement_statistic": "raw_agreement",
        "agreement_assumptions": "Synthetic contract fixture only.",
        "missing_rating_policy": "retain_missing_and_report",
        "blind_break_policy": "Retain the original assignment and event reference.",
        "created_at": "2026-12-04T00:00:00Z",
        "updated_at": "2026-12-04T00:00:00Z",
    })


def _review(record_id: str, reviewer: str, score: int) -> dict[str, Any]:
    rubric = _rubric()
    return create_review_record({
        "format": "aviy-evaluation-review-record-v1",
        "version": 1,
        "record_id": record_id,
        "task_id": "bundle-writing-task",
        "task_revision": 1,
        "case_id": "bundle-case-001",
        "rubric_id": rubric["rubric_id"],
        "rubric_revision": rubric["revision"],
        "reviewer_pseudonym_ref": f"synthetic://reviewer/{reviewer}",
        "reviewer_identity_evidence_ref": f"synthetic://identity/{reviewer}",
        "reviewer_scope_ref": f"synthetic://scope/{reviewer}",
        "assigned_at": "2026-12-04T00:00:00Z",
        "completed_at": "2026-12-04T00:05:00Z",
        "blind_status": "blinded",
        "blind_break_event_ref": None,
        "criterion_ratings": [{
            "criterion_id": "clarity",
            "score": score,
            "not_applicable": False,
            "evidence_ref": f"synthetic://evidence/{reviewer}",
        }],
        "conflict_status": "declared_clear",
        "conflict_evidence_ref": None,
        "completion_state": "complete",
    }, rubric)


def _bundle_fields() -> dict[str, Any]:
    blueprint = _blueprint()
    rubric = _rubric()
    protocol = _protocol()
    manifest = create_suite_manifest({
        "format": "aviy-evaluation-suite-manifest-v1",
        "version": 1,
        "suite_id": "bundle-suite",
        "revision": 1,
        "status": "review_required",
        "language": "en",
        "tasks": [{
            "task_id": blueprint["task_id"],
            "revision": blueprint["revision"],
            "dimension": blueprint["dimension"],
            "stratum": "short_explanation",
            "blueprint_sha256": blueprint["blueprint_sha256"],
        }],
        "cases": [{
            "case_id": "bundle-case-001",
            "task_id": blueprint["task_id"],
            "task_revision": blueprint["revision"],
            "dimension": blueprint["dimension"],
            "stratum": "short_explanation",
            "content_sha256": "1" * 64,
        }],
        "measurement_contracts": [{
            "task_id": blueprint["task_id"],
            "task_revision": blueprint["revision"],
            "kind": "human_rubric",
            "contract_id": rubric["rubric_id"],
            "contract_version": str(rubric["revision"]),
            "contract_sha256": rubric["rubric_sha256"],
        }],
        "sampling_plan": {
            "sampling_frame": "Synthetic bundle fixture",
            "strata": ["short_explanation"],
            "inclusion_criteria": ["Synthetic text only"],
            "exclusion_criteria": ["External content"],
            "rationale": "Cross-binding test only.",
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
    records = [
        _review("bundle-review-001", "reviewer-01", 0),
        _review("bundle-review-002", "reviewer-02", 1),
    ]
    adjudication = create_adjudication({
        "format": "aviy-evaluation-adjudication-v1",
        "version": 1,
        "adjudication_id": "bundle-adjudication-001",
        "task_id": blueprint["task_id"],
        "task_revision": blueprint["revision"],
        "case_id": "bundle-case-001",
        "rubric_id": rubric["rubric_id"],
        "rubric_revision": rubric["revision"],
        "independent_review_refs": [item["record_id"] for item in records],
        "task_author_pseudonym_ref": "synthetic://author/01",
        "adjudicator_pseudonym_ref": "synthetic://adjudicator/01",
        "adjudicator_identity_evidence_ref": "synthetic://identity/adjudicator",
        "adjudicator_scope_ref": "synthetic://scope/adjudicator",
        "rationale_ref": "synthetic://adjudication-rationale",
        "resolution": "resolved",
        "adjudicated_ratings": [{"criterion_id": "clarity", "score": 1}],
        "created_at": "2026-12-04T00:10:00Z",
    }, rubric)
    return {
        "suite_manifest": manifest,
        "task_blueprints": [blueprint],
        "rubrics": [rubric],
        "review_protocol_bindings": [{
            "task_id": blueprint["task_id"],
            "task_revision": blueprint["revision"],
            "protocol_id": protocol["protocol_id"],
            "protocol_revision": protocol["revision"],
            "protocol_sha256": protocol["protocol_sha256"],
        }],
        "review_protocols": [protocol],
        "review_records": records,
        "adjudications": [adjudication],
        "measurement_report": None,
        "admission": None,
    }


def test_bundle_binds_manifest_rubric_protocol_reviews_and_adjudication() -> None:
    bundle = create_evaluation_bundle(_bundle_fields())

    validate_evaluation_bundle(bundle)

    assert bundle["format"] == "aviy-evaluation-suite-bundle-v1"
    assert len(bundle["bundle_sha256"]) == 64
    assert len(bundle["review_records"]) == 2
    assert bundle["adjudications"][0]["independent_review_refs"] == [
        "bundle-review-001",
        "bundle-review-002",
    ]


def test_bundle_rejects_rubric_fingerprint_mismatch() -> None:
    fields = _bundle_fields()
    fields["suite_manifest"]["measurement_contracts"][0]["contract_sha256"] = "f" * 64
    _rehash(fields["suite_manifest"], "manifest_sha256")

    with pytest.raises(ValueError, match="exact rubric revision and fingerprint"):
        create_evaluation_bundle(fields)


def test_bundle_rejects_review_record_from_another_case() -> None:
    fields = _bundle_fields()
    fields["review_records"][0]["case_id"] = "unlisted-case"
    _rehash(fields["review_records"][0], "record_sha256")

    with pytest.raises(ValueError, match="exact manifest task and case"):
        create_evaluation_bundle(fields)


def test_bundle_rejects_adjudication_that_does_not_preserve_source_reviews() -> None:
    fields = _bundle_fields()
    fields["adjudications"][0]["independent_review_refs"] = [
        "bundle-review-001",
        "external://missing-review",
    ]
    _rehash(fields["adjudications"][0], "adjudication_sha256")

    with pytest.raises(ValueError, match="preserve and reference included independent reviews"):
        create_evaluation_bundle(fields)


def test_bundle_rejects_case_stratum_mismatch_with_task_revision() -> None:
    fields = _bundle_fields()
    fields["suite_manifest"]["cases"][0]["stratum"] = "different_stratum"
    _rehash(fields["suite_manifest"], "manifest_sha256")

    with pytest.raises(ValueError, match="dimension/stratum"):
        create_evaluation_bundle(fields)


def test_bundle_rejects_missing_review_protocol_binding() -> None:
    fields = _bundle_fields()
    fields["review_protocol_bindings"] = []

    with pytest.raises(ValueError, match="requires a review protocol binding"):
        create_evaluation_bundle(fields)


def test_bundle_rejects_tampered_bundle_fingerprint() -> None:
    bundle = create_evaluation_bundle(_bundle_fields())
    tampered = copy.deepcopy(bundle)
    tampered["suite_manifest"]["status"] = "eligible_for_external_review"

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_evaluation_bundle(tampered)


def test_bundle_requires_report_before_admission() -> None:
    fields = _bundle_fields()
    fields["admission"] = {"status": "HOLD"}

    with pytest.raises(ValueError, match="without a measurement report"):
        create_evaluation_bundle(fields)
