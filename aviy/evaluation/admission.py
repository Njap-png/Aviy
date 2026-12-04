"""Fail-closed adapter from Batch 8 measurement reports to Batch 7 evidence review.

The adapter never creates approvals or execution permission. It binds a Batch 8
report to an existing Batch 7 capability report and asks the existing Batch 7
evidence verifier to re-check signed evidence and live M7 approvals.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from aviy.evaluation.measurement_report import validate_measurement_report

ADMISSION_FORMAT = "aviy-measurement-admission-v1"
_ADMISSION_STATUSES = frozenset({"HOLD", "eligible_for_external_review"})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_EVIDENCE_CONTEXT_FIELDS = frozenset({
    "trust_roots_path",
    "repository_root",
    "training_evidence_path",
    "evaluation_evidence_path",
    "training_approval",
    "training_scope",
    "tokenizer_approval",
    "tokenizer_scope",
})


def _canonical(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    )


def _digest(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _object(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{field} must be an object")
    return value


def _hold(
    report: dict[str, Any],
    manifest: dict[str, Any],
    blockers: list[str],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "format": ADMISSION_FORMAT,
        "version": 1,
        "status": "HOLD",
        "measurement_report_sha256": report["report_sha256"],
        "suite_manifest_sha256": manifest["manifest_sha256"],
        "run_contract_sha256": report["run_contract_sha256"],
        "capability_report_sha256": None,
        "verified_evidence_sha256": [],
        "blockers": sorted(set(blockers)),
        "limitations": [
            "HOLD is not approval, admission, or execution authorization.",
            "No capability evidence is handed to Batch 7 by this result.",
        ],
        "batch7_handoff": "none",
    }
    payload["admission_sha256"] = hashlib.sha256(
        _canonical(payload).encode("utf-8")
    ).hexdigest()
    return payload


def _cross_bind_reports(
    measurement_report: dict[str, Any],
    manifest: dict[str, Any],
    capability_report: dict[str, Any],
) -> None:
    contract = _object(capability_report.get("contract"), "capability report contract")
    dataset = _object(contract.get("evaluation_dataset"), "capability evaluation dataset")
    results = _object(capability_report.get("results"), "capability benchmark results")
    scorer = _object(contract.get("scorer"), "capability scorer contract")
    outputs = results.get("outputs")
    rows = measurement_report["cases"]
    manifest_cases = manifest["cases"]

    if measurement_report["run_contract_sha256"] != capability_report.get("contract_sha256"):
        raise PermissionError("Batch 8 report is not bound to the supplied Batch 7 run contract")
    if dataset.get("suite") != manifest.get("suite_id"):
        raise PermissionError("Batch 7 suite identity does not match Batch 8 manifest")
    if dataset.get("measurement_suite_manifest_sha256") != manifest.get("manifest_sha256"):
        raise PermissionError("Signed Batch 7 evidence is not bound to the exact Batch 8 manifest")
    if dataset.get("case_count") != len(manifest_cases):
        raise PermissionError("Batch 7 case count does not match Batch 8 manifest")
    if not isinstance(outputs, list) or len(outputs) != len(rows):
        raise PermissionError("Batch 7 output rows do not match Batch 8 case rows")

    for index, (row_value, output_value, manifest_case) in enumerate(
        zip(rows, outputs, manifest_cases, strict=True)
    ):
        row = _object(row_value, f"measurement cases[{index}]")
        output = _object(output_value, f"capability outputs[{index}]")
        if row["outcome"] != "scored" or not isinstance(row["score"], bool):
            raise PermissionError(
                "Batch 7 compatibility requires a deterministic score for every case"
            )
        if (
            row["case_id"] != manifest_case["case_id"]
            or output.get("case_id") != row["case_id"]
            or output.get("dimension") != row["dimension"]
            or output.get("score") is not row["score"]
        ):
            raise PermissionError("Batch 7 outputs do not match ordered Batch 8 case outcomes")
        case_scorer = _object(
            row.get("scorer_contract"),
            f"measurement cases[{index}].scorer_contract",
        )
        if (
            case_scorer.get("kind") != "deterministic"
            or case_scorer.get("id") != scorer.get("id")
            or case_scorer.get("version") != scorer.get("version")
            or case_scorer.get("sha256") != scorer.get("implementation_sha256")
        ):
            raise PermissionError("Batch 7 and Batch 8 scorer contracts do not match")


def create_measurement_admission(
    measurement_report: dict[str, Any],
    manifest: dict[str, Any],
    task_blueprints: list[dict[str, Any]],
    *,
    capability_report: dict[str, object] | None = None,
    evidence_context: dict[str, object] | None = None,
) -> dict[str, Any]:
    """Bind a completed Batch 8 report to Batch 7 and reverify its evidence.

    Only completed, non-synthetic reports with one deterministic score per case
    can reach eligible_for_external_review. That status is not approval and does
    not grant execution permission. Batch 7 must independently validate and
    reverify the original capability report when it is consumed.
    """
    validate_measurement_report(measurement_report, manifest, task_blueprints)

    blockers: list[str] = []
    if measurement_report["synthetic"]:
        blockers.append("synthetic_report_not_admissible")
    if measurement_report["run_status"] != "completed":
        blockers.append("measurement_run_not_completed")
    if manifest.get("status") != "eligible_for_external_review":
        blockers.append("suite_manifest_not_eligible_for_external_review")
    review_fields = (
        "contamination_review", "rights_review", "provenance_review",
        "authorship_review", "privacy_review",
    )
    if any(
        isinstance(manifest.get(field), dict)
        and manifest[field].get("status") == "HOLD"
        for field in review_fields
    ):
        blockers.append("suite_review_has_hold_disposition")
    if any(row["outcome"] != "scored" for row in measurement_report["cases"]):
        blockers.append("batch7_legacy_contract_cannot_represent_all_case_outcomes")
    if blockers:
        return _hold(measurement_report, manifest, blockers)
    if capability_report is None:
        return _hold(
            measurement_report, manifest, ["batch7_capability_report_not_supplied"]
        )
    if evidence_context is None or set(evidence_context) != _EVIDENCE_CONTEXT_FIELDS:
        return _hold(
            measurement_report, manifest, ["independent_evidence_context_incomplete"]
        )

    from aviy.evaluation.capability import validate_capability_report
    from aviy.research.roadmap import _execution_verified

    validate_capability_report(capability_report)
    try:
        _cross_bind_reports(measurement_report, manifest, capability_report)
        # Reuse Batch 7's existing verifier: it reloads operator trust roots,
        # verifies signed training/evaluation evidence, and rechecks live M7 scopes.
        _execution_verified(capability_report, evidence_context)
    except (PermissionError, TypeError, ValueError):
        return _hold(
            measurement_report,
            manifest,
            ["batch7_cross_binding_or_evidence_verification_failed"],
        )

    contract = _object(capability_report["contract"], "capability report contract")
    training = _object(contract["training_provenance"], "training provenance")
    evaluation = _object(
        contract["evaluation_dataset_verification"], "evaluation evidence"
    )
    evidence_hashes = sorted({
        _digest(training.get("evidence_sha256"), "training evidence fingerprint"),
        _digest(evaluation.get("evidence_sha256"), "evaluation evidence fingerprint"),
    })
    payload: dict[str, Any] = {
        "format": ADMISSION_FORMAT,
        "version": 1,
        "status": "eligible_for_external_review",
        "measurement_report_sha256": _digest(
            measurement_report["report_sha256"], "measurement report fingerprint"
        ),
        "suite_manifest_sha256": _digest(
            manifest["manifest_sha256"], "suite manifest fingerprint"
        ),
        "run_contract_sha256": _digest(
            measurement_report["run_contract_sha256"], "run contract fingerprint"
        ),
        "capability_report_sha256": _digest(
            capability_report.get("report_sha256"), "capability report fingerprint"
        ),
        "verified_evidence_sha256": evidence_hashes,
        "blockers": [],
        "limitations": [
            "Eligible for external review is not approval or admission.",
            "This adapter does not authorize benchmark execution or model inference.",
            "Batch 7 must independently validate and reverify its capability report.",
            "Only fully scored deterministic cases fit the Batch 7 v2 report.",
        ],
        "batch7_handoff": "existing_capability_report_with_independent_reverification_required",
    }
    payload["admission_sha256"] = hashlib.sha256(
        _canonical(payload).encode("utf-8")
    ).hexdigest()
    validate_measurement_admission(payload)
    return payload


def validate_measurement_admission(admission: dict[str, Any]) -> None:
    """Validate admission-record structure and hash; does not authenticate evidence."""
    required = {
        "format", "version", "status", "measurement_report_sha256",
        "suite_manifest_sha256", "run_contract_sha256", "capability_report_sha256",
        "verified_evidence_sha256", "blockers", "limitations", "batch7_handoff",
        "admission_sha256",
    }
    if not isinstance(admission, dict) or set(admission) != required:
        raise ValueError("Measurement admission schema is invalid")
    if (
        admission["format"] != ADMISSION_FORMAT
        or isinstance(admission["version"], bool)
        or admission["version"] != 1
    ):
        raise ValueError("Measurement admission format or version is unsupported")
    status = admission["status"]
    if status not in _ADMISSION_STATUSES:
        raise ValueError("Measurement admission status is unsupported")
    _digest(admission["measurement_report_sha256"], "measurement report fingerprint")
    _digest(admission["suite_manifest_sha256"], "suite manifest fingerprint")
    _digest(admission["run_contract_sha256"], "run contract fingerprint")
    capability_digest = admission["capability_report_sha256"]
    if status == "HOLD":
        if capability_digest is not None or admission["batch7_handoff"] != "none":
            raise ValueError("HOLD admission cannot carry a Batch 7 handoff")
        if not isinstance(admission["blockers"], list) or not admission["blockers"]:
            raise ValueError("HOLD admission requires blockers")
        if admission["verified_evidence_sha256"] != []:
            raise ValueError("HOLD admission cannot claim verified evidence")
    else:
        _digest(capability_digest, "capability report fingerprint")
        if admission["batch7_handoff"] != (
            "existing_capability_report_with_independent_reverification_required"
        ):
            raise ValueError("Eligible admission handoff is invalid")
        if admission["blockers"] != []:
            raise ValueError("Eligible admission cannot contain blockers")
        evidence = admission["verified_evidence_sha256"]
        if (
            not isinstance(evidence, list)
            or len(evidence) != 2
            or len(set(evidence)) != 2
        ):
            raise ValueError("Eligible admission requires both distinct evidence fingerprints")
        for item in evidence:
            _digest(item, "verified evidence fingerprint")
    if not admission["limitations"]:
        raise ValueError("Measurement admission requires explicit limitations")
    for field in ("blockers", "limitations"):
        values = admission[field]
        if not isinstance(values, list) or any(
            not isinstance(item, str) or not item.strip() for item in values
        ):
            raise ValueError(f"{field} must be a list of non-empty strings")
    _digest(admission["admission_sha256"], "admission fingerprint")
    payload = {key: value for key, value in admission.items() if key != "admission_sha256"}
    expected = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
    if admission["admission_sha256"] != expected:
        raise ValueError("Measurement admission fingerprint mismatch")
