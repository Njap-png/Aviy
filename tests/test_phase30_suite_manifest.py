from __future__ import annotations

import copy
from typing import Any

import pytest

from aviy.evaluation.scoring import get_scorer_contract
from aviy.evaluation.suite_manifest import (
    create_suite_manifest,
    validate_suite_manifest,
)
from aviy.evaluation.task_blueprint import create_task_blueprint


def _blueprint_fields() -> dict[str, Any]:
    return {
        "format": "aviy-evaluation-task-blueprint-v1",
        "version": 1,
        "task_id": "synthetic-suite-task",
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
            "rationale": "Validate the manifest contract only.",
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
        "supported_claims": ["The schema accepts this synthetic task."],
        "prohibited_claims": ["No model capability claim."],
        "created_at": "2026-12-04T00:00:00Z",
        "updated_at": "2026-12-04T00:00:00Z",
    }


def _fields() -> dict[str, Any]:
    scorer = get_scorer_contract("normalized_exact_match", "1")
    return {
        "format": "aviy-evaluation-suite-manifest-v1",
        "version": 1,
        "suite_id": "synthetic-suite",
        "revision": 1,
        "status": "draft",
        "language": "en",
        "tasks": [
            {
                "task_id": "synthetic-suite-task",
                "revision": 1,
                "dimension": "mathematics",
                "stratum": "single_step",
                "blueprint_sha256": "0" * 64,
            }
        ],
        "cases": [
            {
                "case_id": "synthetic-case-001",
                "task_id": "synthetic-suite-task",
                "task_revision": 1,
                "dimension": "mathematics",
                "stratum": "single_step",
                "content_sha256": "1" * 64,
            }
        ],
        "measurement_contracts": [
            {
                "task_id": "synthetic-suite-task",
                "task_revision": 1,
                "kind": "deterministic",
                "contract_id": scorer.scorer_id,
                "contract_version": scorer.version,
                "contract_sha256": scorer.implementation_sha256,
            }
        ],
        "sampling_plan": {
            "sampling_frame": "Synthetic fixture cases authored in test code",
            "strata": ["single_step"],
            "inclusion_criteria": ["One synthetic arithmetic case"],
            "exclusion_criteria": ["External content"],
            "rationale": "Software contract validation only.",
        },
        "contamination_review": {
            "reference": "synthetic://contamination-review",
            "status": "pending",
        },
        "rights_review": {
            "reference": "synthetic://rights-review",
            "status": "pending",
        },
        "provenance_review": {
            "reference": "synthetic://provenance-review",
            "status": "pending",
        },
        "authorship_review": {
            "reference": "synthetic://authorship-review",
            "status": "pending",
        },
        "privacy_review": {
            "reference": "synthetic://privacy-review",
            "status": "pending",
        },
        "created_at": "2026-12-04T00:00:00Z",
        "operator_metadata": {
            "operator_ref": "synthetic://operator",
            "environment": "synthetic-test",
        },
    }


def _create() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    blueprint = create_task_blueprint(_blueprint_fields())
    fields = _fields()
    fields["tasks"][0]["blueprint_sha256"] = blueprint["blueprint_sha256"]
    return create_suite_manifest(fields, [blueprint]), [blueprint]


def test_valid_manifest_binds_exact_blueprint_and_scorer() -> None:
    manifest, blueprints = _create()

    validate_suite_manifest(manifest, blueprints)

    assert manifest["format"] == "aviy-evaluation-suite-manifest-v1"
    assert len(manifest["manifest_sha256"]) == 64
    assert manifest["cases"][0]["case_id"] == "synthetic-case-001"


def test_manifest_fingerprint_is_deterministic() -> None:
    first, _ = _create()
    second, _ = _create()

    assert first["manifest_sha256"] == second["manifest_sha256"]


def test_tampered_manifest_is_rejected() -> None:
    manifest, blueprints = _create()
    tampered = copy.deepcopy(manifest)
    tampered["status"] = "eligible_for_external_review"

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_suite_manifest(tampered, blueprints)


def test_unknown_fields_and_non_english_language_are_rejected() -> None:
    manifest, blueprints = _create()
    unknown = copy.deepcopy(manifest)
    unknown["unexpected"] = True
    with pytest.raises(ValueError, match="unknown"):
        validate_suite_manifest(unknown, blueprints)

    non_english = copy.deepcopy(manifest)
    non_english["language"] = "sw"
    non_english["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Only English"):
        validate_suite_manifest(non_english, blueprints)


def test_manifest_rejects_non_reviewable_task_blueprint() -> None:
    fields = _blueprint_fields()
    fields["status"] = "HOLD"
    blueprint = create_task_blueprint(fields)
    manifest_fields = _fields()
    manifest_fields["tasks"][0]["blueprint_sha256"] = blueprint["blueprint_sha256"]

    with pytest.raises(ValueError, match="eligible_for_external_review"):
        create_suite_manifest(manifest_fields, [blueprint])


def test_task_revision_and_fingerprint_must_match_blueprint() -> None:
    manifest, blueprints = _create()
    tampered = copy.deepcopy(manifest)
    tampered["tasks"][0]["blueprint_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        create_suite_manifest(
            {key: value for key, value in tampered.items() if key != "manifest_sha256"},
            blueprints,
        )


def test_duplicate_and_unbound_case_ids_are_rejected() -> None:
    manifest, blueprints = _create()
    fields = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    fields["cases"].append(copy.deepcopy(fields["cases"][0]))
    with pytest.raises(ValueError, match="duplicate case_id"):
        create_suite_manifest(fields, blueprints)

    fields = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    fields["cases"][0]["task_revision"] = 2
    with pytest.raises(ValueError, match="outside the manifest"):
        create_suite_manifest(fields, blueprints)


def test_manifest_rejects_wrong_scorer_implementation_fingerprint() -> None:
    manifest, blueprints = _create()
    fields = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    fields["measurement_contracts"][0]["contract_sha256"] = "f" * 64

    with pytest.raises(ValueError, match="scorer contract identity mismatch"):
        create_suite_manifest(fields, blueprints)


def test_manifest_rejects_embedded_prompt_or_answer_content() -> None:
    manifest, blueprints = _create()
    fields = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    fields["cases"][0]["prompt"] = "Synthetic prompt text"

    with pytest.raises(ValueError, match="must not embed protected content"):
        create_suite_manifest(fields, blueprints)


def test_external_review_references_are_required_and_cannot_claim_approval() -> None:
    manifest, blueprints = _create()
    fields = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    fields["rights_review"] = {"reference": "", "status": "pending"}

    with pytest.raises(ValueError, match="rights_review.reference"):
        create_suite_manifest(fields, blueprints)

    fields = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    fields["privacy_review"]["status"] = "approved"
    with pytest.raises(ValueError, match="status"):
        create_suite_manifest(fields, blueprints)
