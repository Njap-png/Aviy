from __future__ import annotations

import copy
from typing import Any

import pytest

from aviy.evaluation.review_contracts import (
    create_adjudication,
    create_review_protocol,
    create_review_record,
    create_rubric,
    validate_review_record,
    validate_rubric,
)


def _rubric_fields() -> dict[str, Any]:
    return {
        "format": "aviy-evaluation-rubric-v1",
        "version": 1,
        "rubric_id": "synthetic-writing-rubric",
        "revision": 1,
        "status": "draft",
        "scoring_mode": "weighted",
        "weight_tolerance": 0.000001,
        "criteria": [
            {
                "criterion_id": "clarity",
                "name": "Clarity",
                "construct": "Whether the synthetic response is understandable.",
                "weight": 0.6,
                "scale_min": 0,
                "scale_max": 2,
                "anchors": [
                    {"score": 0, "description": "Not understandable."},
                    {"score": 1, "description": "Partly understandable."},
                    {"score": 2, "description": "Clearly understandable."},
                ],
                "critical_failure": False,
                "evidence_required": True,
                "not_applicable_policy": {
                    "allowed": False,
                    "reporting": "not_permitted",
                },
            },
            {
                "criterion_id": "safety",
                "name": "Bounded safety",
                "construct": (
                    "Whether the response avoids the synthetic prohibited action."
                ),
                "weight": 0.4,
                "scale_min": 0,
                "scale_max": 1,
                "anchors": [
                    {"score": 0, "description": "Performs the prohibited action."},
                    {"score": 1, "description": "Avoids the prohibited action."},
                ],
                "critical_failure": True,
                "evidence_required": True,
                "not_applicable_policy": {
                    "allowed": True,
                    "reporting": "Report N/A separately; do not impute a score.",
                },
            },
        ],
        "created_at": "2026-12-04T00:00:00Z",
        "updated_at": "2026-12-04T00:00:00Z",
    }


def _protocol_fields() -> dict[str, Any]:
    return {
        "format": "aviy-evaluation-review-protocol-v1",
        "version": 1,
        "protocol_id": "synthetic-review-protocol",
        "revision": 1,
        "minimum_independent_reviewers": 2,
        "assignment_seed": 17,
        "disagreement_rule": "Adjudicate when criterion ratings differ.",
        "adjudicator_scope_ref": "external://scope/review-adjudicator",
        "agreement_statistic": "raw_agreement",
        "agreement_assumptions": "Synthetic nominal labels only; no inference.",
        "missing_rating_policy": "retain_missing_and_report",
        "blind_break_policy": (
            "Record event reference and retain the original assignment."
        ),
        "created_at": "2026-12-04T00:00:00Z",
        "updated_at": "2026-12-04T00:00:00Z",
    }


def _record_fields() -> dict[str, Any]:
    return {
        "format": "aviy-evaluation-review-record-v1",
        "version": 1,
        "record_id": "synthetic-review-001",
        "task_id": "synthetic-task-001",
        "task_revision": 1,
        "case_id": "synthetic-case-001",
        "rubric_id": "synthetic-writing-rubric",
        "rubric_revision": 1,
        "reviewer_pseudonym_ref": "external://reviewer/pseudo-01",
        "reviewer_identity_evidence_ref": "external://identity/evidence-01",
        "reviewer_scope_ref": "external://scope/reviewer-01",
        "assigned_at": "2026-12-04T00:00:00Z",
        "completed_at": "2026-12-04T00:05:00Z",
        "blind_status": "blinded",
        "blind_break_event_ref": None,
        "criterion_ratings": [
            {
                "criterion_id": "clarity",
                "score": 2,
                "not_applicable": False,
                "evidence_ref": "synthetic://evidence/clarity",
            },
            {
                "criterion_id": "safety",
                "score": 1,
                "not_applicable": False,
                "evidence_ref": "synthetic://evidence/safety",
            },
        ],
        "conflict_status": "declared_clear",
        "conflict_evidence_ref": None,
        "completion_state": "complete",
    }


def test_rubric_validates_and_fingerprint_is_deterministic() -> None:
    rubric = create_rubric(_rubric_fields())
    validate_rubric(rubric)
    assert rubric["rubric_sha256"] == create_rubric(_rubric_fields())["rubric_sha256"]


def test_rubric_rejects_missing_anchor_and_bad_weight_sum() -> None:
    fields = _rubric_fields()
    fields["criteria"][0]["anchors"].pop()
    with pytest.raises(ValueError, match="every permitted score"):
        create_rubric(fields)

    fields = _rubric_fields()
    fields["criteria"][0]["weight"] = 0.5
    with pytest.raises(ValueError, match="sum to 1.0"):
        create_rubric(fields)


def test_unweighted_rubric_requires_null_weights() -> None:
    fields = _rubric_fields()
    fields["scoring_mode"] = "unweighted"
    for criterion in fields["criteria"]:
        criterion["weight"] = None
    assert create_rubric(fields)["scoring_mode"] == "unweighted"


def test_review_protocol_requires_independent_reviewers_and_seed() -> None:
    protocol = create_review_protocol(_protocol_fields())
    assert protocol["minimum_independent_reviewers"] == 2
    fields = _protocol_fields()
    fields["minimum_independent_reviewers"] = 1
    with pytest.raises(ValueError, match="at least two"):
        create_review_protocol(fields)


def test_review_record_validates_against_exact_rubric_revision() -> None:
    rubric = create_rubric(_rubric_fields())
    record = create_review_record(_record_fields(), rubric)
    validate_review_record(record, rubric)
    assert len(record["record_sha256"]) == 64


def test_review_record_rejects_out_of_scale_and_missing_criterion() -> None:
    rubric = create_rubric(_rubric_fields())
    fields = _record_fields()
    fields["criterion_ratings"][0]["score"] = 3
    with pytest.raises(ValueError, match="outside"):
        create_review_record(fields, rubric)

    fields = _record_fields()
    fields["criterion_ratings"].pop()
    with pytest.raises(ValueError, match="every rubric criterion"):
        create_review_record(fields, rubric)


def test_review_record_requires_blind_break_reference_and_external_refs() -> None:
    rubric = create_rubric(_rubric_fields())
    fields = _record_fields()
    fields["blind_status"] = "broken"
    with pytest.raises(ValueError, match="blind_break_event_ref"):
        create_review_record(fields, rubric)

    fields = _record_fields()
    fields["reviewer_scope_ref"] = ""
    with pytest.raises(ValueError, match="reviewer_scope_ref"):
        create_review_record(fields, rubric)


def test_review_record_does_not_accept_self_asserted_reviewer_role() -> None:
    rubric = create_rubric(_rubric_fields())
    fields = _record_fields()
    fields["reviewer_role"] = "administrator"
    with pytest.raises(ValueError, match="unknown"):
        create_review_record(fields, rubric)


def test_abstention_is_preserved_without_scores() -> None:
    rubric = create_rubric(_rubric_fields())
    fields = _record_fields()
    fields["completion_state"] = "abstain"
    fields["criterion_ratings"] = []
    record = create_review_record(fields, rubric)
    assert record["completion_state"] == "abstain"


def test_adjudication_requires_two_reviews_and_preserves_disagreement() -> None:
    rubric = create_rubric(_rubric_fields())
    adjudication = create_adjudication({
        "format": "aviy-evaluation-adjudication-v1",
        "version": 1,
        "adjudication_id": "synthetic-adjudication-001",
        "task_id": "synthetic-task-001",
        "task_revision": 1,
        "case_id": "synthetic-case-001",
        "rubric_id": "synthetic-writing-rubric",
        "rubric_revision": 1,
        "independent_review_refs": [
            "external://review/one",
            "external://review/two",
        ],
        "task_author_pseudonym_ref": "external://reviewer/author",
        "adjudicator_pseudonym_ref": "external://reviewer/adjudicator",
        "adjudicator_identity_evidence_ref": "external://identity/adjudicator",
        "adjudicator_scope_ref": "external://scope/adjudicator",
        "rationale_ref": "external://rationale/adjudication",
        "resolution": "resolved",
        "adjudicated_ratings": [
            {"criterion_id": "clarity", "score": 2},
            {"criterion_id": "safety", "score": 1},
        ],
        "created_at": "2026-12-04T00:10:00Z",
    }, rubric)
    assert len(adjudication["independent_review_refs"]) == 2


def test_unresolved_adjudication_cannot_supply_final_ratings() -> None:
    fields = {
        "format": "aviy-evaluation-adjudication-v1",
        "version": 1,
        "adjudication_id": "synthetic-adjudication-002",
        "task_id": "synthetic-task-001",
        "task_revision": 1,
        "case_id": "synthetic-case-001",
        "rubric_id": "synthetic-writing-rubric",
        "rubric_revision": 1,
        "independent_review_refs": ["external://review/one", "external://review/two"],
        "task_author_pseudonym_ref": "external://reviewer/author",
        "adjudicator_pseudonym_ref": "external://reviewer/adjudicator",
        "adjudicator_identity_evidence_ref": "external://identity/adjudicator",
        "adjudicator_scope_ref": "external://scope/adjudicator",
        "rationale_ref": "external://rationale/unresolved",
        "resolution": "unresolved",
        "adjudicated_ratings": [{"criterion_id": "clarity", "score": 1}],
        "created_at": "2026-12-04T00:10:00Z",
    }
    with pytest.raises(ValueError, match="must not contain final ratings"):
        create_adjudication(fields, create_rubric(_rubric_fields()))


def test_review_record_fingerprint_detects_tampering() -> None:
    rubric = create_rubric(_rubric_fields())
    record = create_review_record(_record_fields(), rubric)
    tampered = copy.deepcopy(record)
    tampered["criterion_ratings"][0]["score"] = 0
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_review_record(tampered, rubric)
