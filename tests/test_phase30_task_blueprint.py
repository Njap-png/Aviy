from __future__ import annotations

import copy
from typing import Any

import pytest

from aviy.evaluation.task_blueprint import (
    compute_blueprint_sha256,
    create_task_blueprint,
    validate_task_blueprint,
    validate_task_blueprint_collection,
)


def _fields() -> dict[str, Any]:
    return {
        "format": "aviy-evaluation-task-blueprint-v1",
        "version": 1,
        "task_id": "synthetic-math-basic",
        "revision": 1,
        "status": "draft",
        "dimension": "mathematics",
        "construct": "Exact arithmetic result for a bounded expression.",
        "language": "en",
        "population_scope": {
            "target_population": "Synthetic arithmetic prompts",
            "exclusions": ["Real benchmark content"],
        },
        "task_family": "closed_form_arithmetic",
        "input_contract": {
            "prompt_type": "plain_text",
            "required_context": [],
            "allowed_materials": ["prompt"],
        },
        "response_contract": {
            "response_type": "plain_text",
            "required_format": "single numeric answer",
            "allowed_forms": ["integer"],
        },
        "unit_of_analysis": "one independently authored arithmetic case",
        "sampling_plan": {
            "sampling_frame": "Synthetic fixture cases authored in test code",
            "strata": ["single_step"],
            "inclusion_criteria": ["Finite integer operands"],
            "exclusion_criteria": ["External source material"],
            "target_count": 1,
            "rationale": "Exercise schema validation only.",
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
            "exposure_risks": ["Synthetic test fixture only"],
            "overlap_checks": ["No external corpus is consulted"],
            "access_controls": ["Fixture remains in test code"],
        },
        "rights_packet_ref": "synthetic://rights-fixture",
        "privacy_review_ref": "synthetic://privacy-fixture",
        "authorship_record_ref": "synthetic://authorship-fixture",
        "limitations": ["Does not establish task validity."],
        "supported_claims": ["The schema accepts this synthetic fixture."],
        "prohibited_claims": ["No model capability claim."],
        "created_at": "2026-12-04T00:00:00Z",
        "updated_at": "2026-12-04T00:00:00Z",
    }


def test_valid_synthetic_blueprint_is_fingerprinted_and_validates() -> None:
    blueprint = create_task_blueprint(_fields())

    validate_task_blueprint(blueprint)

    assert blueprint["format"] == "aviy-evaluation-task-blueprint-v1"
    assert isinstance(blueprint["blueprint_sha256"], str)
    assert len(blueprint["blueprint_sha256"]) == 64


def test_canonical_fingerprint_is_deterministic() -> None:
    first = create_task_blueprint(_fields())
    second = create_task_blueprint(_fields())

    assert first["blueprint_sha256"] == second["blueprint_sha256"]
    assert compute_blueprint_sha256(first) == first["blueprint_sha256"]


def test_semantic_change_changes_fingerprint() -> None:
    original = create_task_blueprint(_fields())
    changed_fields = _fields()
    changed_fields["construct"] = "A materially different synthetic construct."
    changed = create_task_blueprint(changed_fields)

    assert original["blueprint_sha256"] != changed["blueprint_sha256"]


def test_unknown_and_missing_top_level_fields_are_rejected() -> None:
    fields = _fields()
    del fields["construct"]
    with pytest.raises(ValueError, match="missing"):
        create_task_blueprint(fields)

    fields = _fields()
    fields["unexpected"] = "not permitted"
    with pytest.raises(ValueError, match="unknown"):
        create_task_blueprint(fields)


def test_non_english_and_disabled_multilingual_dimension_are_rejected() -> None:
    fields = _fields()
    fields["language"] = "sw"
    with pytest.raises(ValueError, match="English"):
        create_task_blueprint(fields)

    fields = _fields()
    fields["dimension"] = "multilingual"
    with pytest.raises(ValueError, match="disabled"):
        create_task_blueprint(fields)


def test_invalid_revision_status_and_identifiers_are_rejected() -> None:
    for field, value in (
        ("revision", 0),
        ("revision", True),
        ("status", "approved"),
        ("task_id", "contains spaces"),
    ):
        fields = _fields()
        fields[field] = value
        with pytest.raises((TypeError, ValueError)):
            create_task_blueprint(fields)


def test_nested_contracts_are_strict_and_scorer_is_registered() -> None:
    fields = _fields()
    fields["sampling_plan"] = {
        **fields["sampling_plan"],
        "unrecognized": "not permitted",
    }
    with pytest.raises(ValueError, match="sampling_plan schema"):
        create_task_blueprint(fields)

    fields = _fields()
    fields["scoring_contract"] = {
        "kind": "deterministic",
        "scorer_id": "unregistered_scorer",
        "scorer_version": "1",
        "unit": None,
        "absolute_tolerance": None,
    }
    with pytest.raises(ValueError, match="Unsupported scorer"):
        create_task_blueprint(fields)


def test_human_rubric_is_reference_only_in_this_increment() -> None:
    fields = _fields()
    fields["scoring_contract"] = {
        "kind": "human_rubric",
        "rubric_ref": "synthetic://rubric-fixture",
    }

    blueprint = create_task_blueprint(fields)

    scoring_contract = blueprint["scoring_contract"]
    assert isinstance(scoring_contract, dict)
    assert scoring_contract["kind"] == "human_rubric"


def test_non_finite_values_and_invalid_timestamps_are_rejected() -> None:
    fields = _fields()
    fields["input_contract"] = {"tolerance": float("nan")}
    with pytest.raises(ValueError, match="non-finite"):
        create_task_blueprint(fields)

    fields = _fields()
    fields["created_at"] = "2026-02-30T00:00:00Z"
    with pytest.raises(ValueError, match="valid UTC timestamp"):
        create_task_blueprint(fields)


def test_fingerprint_detects_attempt_to_change_hold_status() -> None:
    fields = _fields()
    fields["status"] = "HOLD"
    blueprint = create_task_blueprint(fields)
    tampered = copy.deepcopy(blueprint)
    tampered["status"] = "eligible_for_external_review"

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_task_blueprint(tampered)


def test_creation_does_not_accept_caller_supplied_fingerprint() -> None:
    fields = _fields()
    fields["blueprint_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="Do not supply"):
        create_task_blueprint(fields)



def test_collection_rejects_duplicate_task_ids() -> None:
    first = create_task_blueprint(_fields())
    second_fields = _fields()
    second_fields["revision"] = 2
    second = create_task_blueprint(second_fields)

    with pytest.raises(ValueError, match="Duplicate task_id"):
        validate_task_blueprint_collection([first, second])
