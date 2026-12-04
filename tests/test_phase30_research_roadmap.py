"""Synthetic software-contract tests; fixtures are never capability evidence."""
from __future__ import annotations

import copy
import hashlib
from typing import Any

import pytest

from aviy.research import roadmap

_REAL_EXECUTION_VERIFIED = roadmap._execution_verified


def _fixture_report(
    report_id: str, *, dimensions: dict[str, dict[str, object]] | None = None
) -> dict[str, Any]:
    fingerprint = hashlib.sha256(report_id.encode()).hexdigest()
    return {
        "report_sha256": fingerprint,
        "synthetic": True,
        "contract": {
            "training_provenance": {
                "status": "verified",
                "capability_execution_permitted": True,
                "m7_training_approval_verified": True,
                "m7_tokenizer_approval_verified": True,
                "evidence_sha256": "c" * 64,
                "signer_key_id": "fixture-training-signer",
                "training_run_id": "fixture-training-run",
                "training_approval_id": "fixture-training-approval",
                "tokenizer_approval_id": "fixture-tokenizer-approval",
            },
            "evaluation_dataset_verification": {
                "status": "verified",
                "capability_execution_permitted": True,
                "evidence_sha256": "d" * 64,
                "signer_key_id": "fixture-rights-signer",
                "case_count": 10,
            },
            "model": {"model_sha256": "a" * 64},
        },
        "results": {
            "cases": 10,
            "suite": "fixture-suite",
            "scorer": {"id": "fixture-scorer"},
            "dimensions": dimensions or {
                "mathematics": {"cases": 10, "score_rate": 0.4}
            },
            "reproducibility_fingerprint": "b" * 64,
        },
    }


def _allow_fixture_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    # The builder receives explicitly synthetic fixtures only in these unit tests.
    monkeypatch.setattr(roadmap, "validate_capability_report", lambda report: None)
    monkeypatch.setattr(roadmap, "validate_statistical_report", lambda *args: None)
    monkeypatch.setattr(roadmap, "_execution_verified", lambda report, context: None)


def _first_finding_id(register: dict[str, object]) -> str:
    findings = register.get("findings")
    if not isinstance(findings, list) or not findings or not isinstance(findings[0], dict):
        raise AssertionError("Expected at least one finding object")
    identifier = findings[0].get("id")
    if not isinstance(identifier, str):
        raise TypeError("Finding identifier must be a string")
    return identifier


def _proposal() -> dict[str, Any]:
    return {
        "program_id": "math-reasoning-study",
        "finding_ids": ["gap-" + "a" * 12 + "-mathematics"],
        "objective": "Investigate the measured mathematics score gap.",
        "hypothesis": "A bounded reasoning intervention may improve this measured score.",
        "prerequisites": ["A separately approved evaluation plan."],
        "method": "Run a preregistered, isolated comparison after approval.",
        "success_criteria": "Candidate exceeds the declared threshold on the same suite.",
        "failure_criteria": "Candidate does not meet the declared threshold.",
        "risk": "A narrow suite may not represent broader mathematical ability.",
        "effort": "medium",
        "stop_conditions": ["Stop if evaluation rights or provenance become uncertain."],
    }


def test_gap_register_is_deterministic_and_thresholds_are_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_fixture_validation(monkeypatch)
    report = _fixture_report("fixture-a")
    register = roadmap.build_capability_gap_register(
        [report], minimum_score_rates={"mathematics": 0.7}
    )
    repeated = roadmap.build_capability_gap_register(
        [report], minimum_score_rates={"mathematics": 0.7}
    )

    assert register == repeated
    findings = register["findings"]
    assert isinstance(findings, list)
    first_finding = findings[0]
    assert isinstance(first_finding, dict)
    assert first_finding["status"] == "observed_gap"
    assert first_finding["minimum_score_rate"] == 0.7
    roadmap.validate_capability_gap_register(register)


def test_no_detected_gap_is_scoped_and_not_generalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_fixture_validation(monkeypatch)
    report = _fixture_report(
        "fixture-b",
        dimensions={"mathematics": {"cases": 10, "score_rate": 0.8}},
    )
    register = roadmap.build_capability_gap_register(
        [report], minimum_score_rates={"mathematics": 0.7}
    )

    findings = register["findings"]
    assert isinstance(findings, list)
    finding = findings[0]
    assert isinstance(finding, dict)
    assert finding["status"] == "no_detected_gap_within_measured_scope"
    assert "exact measured scope" in finding["scope_limit"]


def test_report_dimensions_without_thresholds_are_marked_not_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_fixture_validation(monkeypatch)
    report = _fixture_report("missing-threshold")
    register = roadmap.build_capability_gap_register(
        [report], minimum_score_rates={"coding": 0.7}
    )
    findings = register["findings"]
    assert isinstance(findings, list)
    statuses = {
        item["dimension"]: item["status"]
        for item in findings
        if isinstance(item, dict)
    }
    assert statuses["mathematics"] == "not_measured"
    assert statuses["coding"] == "not_measured"


def test_missing_evidence_is_insufficient_and_unmeasured_is_not_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_fixture_validation(monkeypatch)
    register = roadmap.build_capability_gap_register(
        [], minimum_score_rates={"mathematics": 0.7},
        unmeasured_dimensions={"coding": "No verified coding suite is available."},
        infrastructure_blockers=["No independently verified inference artifact."],
    )

    findings = register["findings"]
    assert isinstance(findings, list)
    statuses = {
        item["dimension"]: item["status"]
        for item in findings
        if isinstance(item, dict)
    }
    assert statuses["coding"] == "not_measured"
    assert statuses["overall"] == "insufficient_evidence"
    assert register["infrastructure_blockers"] == [
        "No independently verified inference artifact."
    ]


def test_research_programs_must_cover_infrastructure_blockers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_fixture_validation(monkeypatch)
    register = roadmap.build_capability_gap_register(
        [], minimum_score_rates={"mathematics": 0.7},
        infrastructure_blockers=["No verified inference artifact is available."],
    )
    findings = register["findings"]
    assert isinstance(findings, list)
    blocker = next(
        item for item in findings
        if isinstance(item, dict) and item["dimension"] == "infrastructure"
    )
    proposal = _proposal()
    proposal["finding_ids"] = [blocker["id"]]
    programs = roadmap.build_research_program_set(register, [proposal])
    roadmap.validate_research_program_set(programs, register)

    uncovered = _proposal()
    uncovered["finding_ids"] = ["insufficient-evidence"]
    with pytest.raises(ValueError, match="every observed gap and infrastructure blocker"):
        roadmap.build_research_program_set(register, [uncovered])


def test_rejects_duplicate_reports_and_requires_real_evidence_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_fixture_validation(monkeypatch)
    report = _fixture_report("duplicate")
    with pytest.raises(ValueError, match="Duplicate"):
        roadmap.build_capability_gap_register(
            [report, report], minimum_score_rates={"mathematics": 0.7}
        )

    blocked = _fixture_report("blocked")
    blocked["contract"]["training_provenance"]["capability_execution_permitted"] = False
    with pytest.raises(PermissionError, match="context is incomplete"):
        _REAL_EXECUTION_VERIFIED(blocked, {})


def test_gap_register_rejects_tampering_and_invalid_numeric_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_fixture_validation(monkeypatch)
    report = _fixture_report("tamper")
    register = roadmap.build_capability_gap_register(
        [report], minimum_score_rates={"mathematics": 0.7}
    )
    tampered = copy.deepcopy(register)
    findings = tampered["findings"]
    assert isinstance(findings, list)
    first_finding = findings[0]
    assert isinstance(first_finding, dict)
    first_finding["suite"] = "tampered-suite"
    with pytest.raises(ValueError, match="fingerprint"):
        roadmap.validate_capability_gap_register(tampered)

    for invalid in (True, float("nan"), float("inf"), -0.1, 1.1):
        with pytest.raises((TypeError, ValueError)):
            roadmap.build_capability_gap_register(
                [report], minimum_score_rates={"mathematics": invalid}  # type: ignore[dict-item]
            )


def test_research_programs_bind_findings_and_require_falsifiable_criteria(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_fixture_validation(monkeypatch)
    report = _fixture_report("programs")
    register = roadmap.build_capability_gap_register(
        [report], minimum_score_rates={"mathematics": 0.7}
    )
    proposal = _proposal()
    proposal["finding_ids"] = [_first_finding_id(register)]
    programs = roadmap.build_research_program_set(register, [proposal])
    roadmap.validate_research_program_set(programs, register)

    stale = copy.deepcopy(programs)
    stale["gap_register_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="stale"):
        roadmap.validate_research_program_set(stale, register)

    invalid = dict(proposal)
    invalid["unsupported_claim"] = "measured improvement"
    with pytest.raises(ValueError, match="schema"):
        roadmap.build_research_program_set(register, [invalid])


def test_roadmap_is_deterministic_dependency_ordered_and_unapproved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_fixture_validation(monkeypatch)
    report = _fixture_report("roadmap")
    register = roadmap.build_capability_gap_register(
        [report], minimum_score_rates={"mathematics": 0.7}
    )
    proposal = _proposal()
    proposal["finding_ids"] = [_first_finding_id(register)]
    first = dict(proposal)
    first["program_id"] = "first-research-step"
    second = dict(proposal)
    second["program_id"] = "second-research-step"
    programs = roadmap.build_research_program_set(register, [second, first])
    dependencies = {"second-research-step": ["first-research-step"]}

    result = roadmap.build_roadmap_proposal(
        register, programs, dependencies=dependencies,
        deferred_items=["Broad general-reasoning claims pending evidence."],
    )
    repeated = roadmap.build_roadmap_proposal(
        register, programs, dependencies=dependencies,
        deferred_items=["Broad general-reasoning claims pending evidence."],
    )

    assert result == repeated
    sequence = result["sequence"]
    assert isinstance(sequence, list)
    assert [
        item["program_id"] for item in sequence if isinstance(item, dict)
    ] == ["first-research-step", "second-research-step"]
    assert result["approval_status"] == "unapproved"
    assert result["adoption_status"] == "not_adopted"
    roadmap.validate_roadmap_proposal(result, register, programs)


def test_roadmap_rejects_cycles_unknown_dependencies_and_tampering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_fixture_validation(monkeypatch)
    report = _fixture_report("roadmap-invalid")
    register = roadmap.build_capability_gap_register(
        [report], minimum_score_rates={"mathematics": 0.7}
    )
    proposal = _proposal()
    proposal["finding_ids"] = [_first_finding_id(register)]
    first = dict(proposal)
    first["program_id"] = "first-research-step"
    second = dict(proposal)
    second["program_id"] = "second-research-step"
    programs = roadmap.build_research_program_set(register, [first, second])

    with pytest.raises(ValueError, match="cycle"):
        roadmap.build_roadmap_proposal(
            register, programs,
            dependencies={
                "first-research-step": ["second-research-step"],
                "second-research-step": ["first-research-step"],
            },
        )
    with pytest.raises(ValueError, match="unknown"):
        roadmap.build_roadmap_proposal(
            register, programs, dependencies={"first-research-step": ["missing-program"]}
        )

    result = roadmap.build_roadmap_proposal(register, programs)
    tampered = copy.deepcopy(result)
    tampered["approval_status"] = "approved"
    with pytest.raises(ValueError, match="content or fingerprint"):
        roadmap.validate_roadmap_proposal(tampered, register, programs)



def test_batch7_reverification_binds_optional_batch8_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_training = {"status": "verified", "evidence_sha256": "c" * 64}
    expected_evaluation = {
        "status": "verified",
        "evidence_sha256": "d" * 64,
        "suite_manifest_sha256": "e" * 64,
    }
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(roadmap, "load_operator_trust_roots", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        roadmap, "verify_training_evidence",
        lambda *args, **kwargs: expected_training,
    )

    def verify_evaluation(*args, **kwargs):
        calls.append(kwargs)
        return expected_evaluation

    monkeypatch.setattr(roadmap, "verify_evaluation_evidence", verify_evaluation)
    report: dict[str, object] = {
        "contract": {
            "model": {
                "artifact_manifest_sha256": "a" * 64,
                "model_config_sha256": "b" * 64,
                "model_sha256": "c" * 64,
                "tokenizer_sha256": "d" * 64,
            },
            "training_provenance": expected_training,
            "evaluation_dataset_verification": expected_evaluation,
            "evaluation_dataset": {
                "suite_content_sha256": "1" * 64,
                "measurement_suite_manifest_sha256": "e" * 64,
            },
        },
        "results": {"outputs": [{"case_id": "case-1"}]},
    }
    context: dict[str, object] = {
        "trust_roots_path": "C:/synthetic/trust-roots.json",
        "repository_root": "C:/synthetic/repository",
        "training_evidence_path": "C:/synthetic/training.json",
        "evaluation_evidence_path": "C:/synthetic/evaluation.json",
        "training_approval": object(),
        "training_scope": object(),
        "tokenizer_approval": object(),
        "tokenizer_scope": object(),
    }

    roadmap._execution_verified(report, context)

    assert calls[0]["suite_manifest_sha256"] == "e" * 64
