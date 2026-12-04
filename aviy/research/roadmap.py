"""Evidence-backed capability-gap registers and unapproved roadmap proposals.

This module is metadata-only. It never runs inference, acquires data, trains models,
or approves/adopts research plans.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, cast

from aviy.evaluation.capability import validate_capability_report
from aviy.evaluation.operator_trust import load_operator_trust_roots
from aviy.evaluation.statistics import validate_statistical_report
from aviy.evaluation.trusted_evidence import (
    verify_evaluation_evidence,
    verify_training_evidence,
)
from aviy.training.authorization import TrainingApprovalHandle, TrainingApprovalScope

GAP_REGISTER_FORMAT = "aviy-capability-gap-register-v1"
RESEARCH_PROGRAM_FORMAT = "aviy-research-program-set-v1"
ROADMAP_FORMAT = "aviy-research-roadmap-proposal-v1"
_STATUSES = {
    "observed_gap",
    "no_detected_gap_within_measured_scope",
    "insufficient_evidence",
    "not_measured",
}
_EFFORT = {"small", "medium", "large", "unknown"}
_ID = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _canonical(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    )


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _object(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{field} must be an object")
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _identifier(value: object, field: str) -> str:
    result = _text(value, field)
    if not _ID.fullmatch(result):
        raise ValueError(f"{field} must be a lowercase stable identifier")
    return result


def _string_list(value: object, field: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or (not allow_empty and not value):
        raise ValueError(f"{field} must be a {'possibly empty ' if allow_empty else ''}list")
    result = [_text(item, field) for item in value]
    if len(set(result)) != len(result):
        raise ValueError(f"{field} must not contain duplicates")
    return result


def _finite_rate(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{field} must be finite and between zero and one")
    return result


def _execution_verified(
    report: dict[str, object],
    context: dict[str, object],
) -> None:
    """Reverify signed receipts and live approvals for this exact report."""
    required = {
        "trust_roots_path", "repository_root", "training_evidence_path",
        "evaluation_evidence_path", "training_approval", "training_scope",
        "tokenizer_approval", "tokenizer_scope",
    }
    if set(context) != required:
        raise PermissionError("Independent evidence-verification context is incomplete")
    for key in (
        "trust_roots_path", "repository_root", "training_evidence_path",
        "evaluation_evidence_path",
    ):
        value = context[key]
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise PermissionError(f"Evidence-verification path {key} is invalid")
    roots = load_operator_trust_roots(
        cast(str | Path, context["trust_roots_path"]),
        repository_root=cast(str | Path, context["repository_root"]),
    )
    contract = _object(report.get("contract"), "capability report contract")
    model = _object(contract.get("model"), "model provenance")
    results = _object(report.get("results"), "benchmark results")
    dataset = _object(contract.get("evaluation_dataset"), "evaluation dataset")
    artifact = {
        "artifact_manifest_sha256": model.get("artifact_manifest_sha256"),
        "model_config_sha256": model.get("model_config_sha256"),
        "file_sha256": {
            "model.pt": model.get("model_sha256"),
            "tokenizer.json": model.get("tokenizer_sha256"),
        },
    }
    training = verify_training_evidence(
        cast(str | Path, context["training_evidence_path"]),
        trust_roots=roots,
        artifact=artifact,
        training_approval=cast(TrainingApprovalHandle, context["training_approval"]),
        training_scope=cast(TrainingApprovalScope, context["training_scope"]),
        tokenizer_approval=cast(TrainingApprovalHandle, context["tokenizer_approval"]),
        tokenizer_scope=cast(TrainingApprovalScope, context["tokenizer_scope"]),
    )
    outputs = results.get("outputs")
    if not isinstance(outputs, list):
        raise PermissionError("Capability benchmark case outputs are missing")
    case_ids: list[str] = []
    for output in outputs:
        item = _object(output, "benchmark case output")
        case_ids.append(_text(item.get("case_id"), "benchmark case id"))
    measurement_manifest_sha256 = dataset.get("measurement_suite_manifest_sha256")
    if measurement_manifest_sha256 is not None:
        measurement_manifest_sha256 = _text(
            measurement_manifest_sha256, "measurement suite manifest fingerprint"
        )
        if not _SHA256.fullmatch(measurement_manifest_sha256):
            raise PermissionError("Measurement suite manifest fingerprint is invalid")
    evaluation = verify_evaluation_evidence(
        cast(str | Path, context["evaluation_evidence_path"]),
        trust_roots=roots,
        suite_content_sha256=_text(
            dataset.get("suite_content_sha256"), "suite content fingerprint"
        ),
        case_ids=case_ids,
        suite_manifest_sha256=cast(str | None, measurement_manifest_sha256),
    )
    if (
        contract.get("training_provenance") != training
        or contract.get("evaluation_dataset_verification") != evaluation
    ):
        raise PermissionError(
            "Capability report provenance summaries do not match independently "
            "verified signed evidence and live approvals"
        )


def _report_identity(report: dict[str, object]) -> str:
    fingerprint = report.get("report_sha256")
    if not isinstance(fingerprint, str) or not _SHA256.fullmatch(fingerprint):
        raise ValueError("Capability report fingerprint is invalid")
    return fingerprint


def build_capability_gap_register(
    capability_reports: list[dict[str, object]],
    *,
    minimum_score_rates: dict[str, float],
    evidence_contexts: dict[str, dict[str, object]] | None = None,
    unmeasured_dimensions: dict[str, str] | None = None,
    infrastructure_blockers: list[str] | None = None,
    statistical_comparisons: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Build a deterministic gap register from validated, independently evidenced runs.

    Thresholds are explicit assessment criteria supplied by the operator; they are
    not inferred from scores. Missing dimensions remain unmeasured.
    """
    if not isinstance(capability_reports, list):
        raise TypeError("capability_reports must be a list")
    if not isinstance(minimum_score_rates, dict) or not minimum_score_rates:
        raise ValueError("minimum_score_rates must be a non-empty object")
    thresholds = {
        _text(key, "dimension"): _finite_rate(value, f"threshold for {key}")
        for key, value in minimum_score_rates.items()
    }
    if unmeasured_dimensions is not None and not isinstance(unmeasured_dimensions, dict):
        raise TypeError("unmeasured_dimensions must be an object")
    unmeasured = dict(unmeasured_dimensions or {})
    blockers = _string_list(
        [] if infrastructure_blockers is None else infrastructure_blockers,
        "infrastructure_blockers",
        allow_empty=True,
    )
    comparisons = [] if statistical_comparisons is None else statistical_comparisons
    if not isinstance(comparisons, list):
        raise TypeError("statistical_comparisons must be a list")

    contexts = {} if evidence_contexts is None else evidence_contexts
    if not isinstance(contexts, dict):
        raise TypeError("evidence_contexts must be an object keyed by report fingerprint")
    reports_by_fingerprint: dict[str, dict[str, object]] = {}
    for report in capability_reports:
        if not isinstance(report, dict):
            raise TypeError("Each capability report must be an object")
        validate_capability_report(report)
        fingerprint = _report_identity(report)
        if fingerprint in reports_by_fingerprint:
            raise ValueError("Duplicate capability report fingerprint")
        context = contexts.get(fingerprint, {})
        if not isinstance(context, dict):
            raise TypeError("Evidence-verification context must be an object")
        _execution_verified(report, context)
        reports_by_fingerprint[fingerprint] = report

    comparison_records: list[dict[str, object]] = []
    for comparison in comparisons:
        item = _object(comparison, "statistical comparison")
        if set(item) != {"baseline", "candidate", "report"}:
            raise ValueError("Statistical comparison schema is invalid")
        baseline = _object(item["baseline"], "baseline capability report")
        candidate = _object(item["candidate"], "candidate capability report")
        statistical = _object(item["report"], "statistical report")
        validate_capability_report(baseline)
        validate_capability_report(candidate)
        validate_statistical_report(
            statistical,
            _object(baseline.get("results"), "baseline results"),
            _object(candidate.get("results"), "candidate results"),
        )
        baseline_id = _report_identity(baseline)
        candidate_id = _report_identity(candidate)
        if baseline_id not in reports_by_fingerprint or candidate_id not in reports_by_fingerprint:
            raise ValueError("Statistical comparison reports must also be in capability_reports")
        comparison_records.append({
            "baseline_report_sha256": baseline_id,
            "candidate_report_sha256": candidate_id,
            "statistical_report_sha256": _text(
                statistical.get("report_sha256"), "statistical report fingerprint"
            ),
            "baseline_fingerprint": statistical["baseline_fingerprint"],
            "candidate_fingerprint": statistical["candidate_fingerprint"],
            "overall": statistical["overall"],
            "dimensions": statistical["dimensions"],
            "interpretation": "Paired statistical evidence only; not causal or general capability proof.",
        })

    findings: list[dict[str, object]] = []
    covered_dimensions: set[str] = set()
    for fingerprint, report in sorted(reports_by_fingerprint.items()):
        contract = _object(report["contract"], "capability contract")
        results = _object(report["results"], "benchmark results")
        dimensions = _object(results["dimensions"], "benchmark dimensions")
        suite = _text(results["suite"], "benchmark suite")
        scorer = _object(results["scorer"], "scorer contract")
        for dimension, metrics_value in sorted(dimensions.items()):
            if dimension not in thresholds:
                unmeasured.setdefault(
                    dimension,
                    "A benchmark dimension exists, but no operator-declared minimum score threshold was supplied.",
                )
                continue
            metrics = _object(metrics_value, f"metrics for {dimension}")
            score = _finite_rate(metrics.get("score_rate"), f"{dimension} score_rate")
            threshold = thresholds[dimension]
            status = "observed_gap" if score < threshold else "no_detected_gap_within_measured_scope"
            gap_id = f"gap-{fingerprint[:12]}-{dimension}"
            if not _ID.fullmatch(gap_id):
                gap_id = f"gap-{fingerprint[:12]}-{hashlib.sha256(dimension.encode()).hexdigest()[:8]}"
            model = _object(contract.get("model"), "model provenance")
            findings.append({
                "id": gap_id,
                "dimension": dimension,
                "status": status,
                "suite": suite,
                "cases": metrics["cases"],
                "score_rate": score,
                "minimum_score_rate": threshold,
                "report_sha256": fingerprint,
                "benchmark_fingerprint": results["reproducibility_fingerprint"],
                "scorer": scorer,
                "model_fingerprints": {
                    key: model[key] for key in sorted(model)
                    if key.endswith("_sha256") and isinstance(model[key], str)
                },
                "scope_limit": "Finding applies only to the exact measured scope: this suite, scorer, model artifact, and measured cases.",
            })
            covered_dimensions.add(dimension)

    for dimension in thresholds:
        if dimension not in covered_dimensions:
            unmeasured.setdefault(
                dimension,
                "No validated capability report measured this dimension.",
            )

    for dimension, reason in sorted(unmeasured.items()):
        dimension_name = _text(dimension, "unmeasured dimension")
        reason_text = _text(reason, f"reason for {dimension_name}")
        if dimension_name in covered_dimensions:
            raise ValueError(f"Dimension {dimension_name} cannot be both measured and unmeasured")
        findings.append({
            "id": f"unmeasured-{hashlib.sha256(dimension_name.encode()).hexdigest()[:16]}",
            "dimension": dimension_name,
            "status": "not_measured",
            "reason": reason_text,
        })

    for blocker in blockers:
        findings.append({
            "id": f"blocker-{hashlib.sha256(blocker.encode()).hexdigest()[:16]}",
            "dimension": "infrastructure",
            "status": "insufficient_evidence",
            "reason": blocker,
        })

    if not reports_by_fingerprint:
        findings.append({
            "id": "insufficient-evidence",
            "dimension": "overall",
            "status": "insufficient_evidence",
            "reason": "No independently verified capability benchmark reports were supplied.",
        })
    elif not findings:
        findings.append({
            "id": "insufficient-evidence",
            "dimension": "overall",
            "status": "insufficient_evidence",
            "reason": "No benchmark dimensions matched the declared assessment criteria.",
        })

    payload: dict[str, object] = {
        "format": GAP_REGISTER_FORMAT,
        "version": 1,
        "findings": sorted(findings, key=lambda item: str(item["id"])),
        "infrastructure_blockers": blockers,
        "threshold_policy": {
            "minimum_score_rates": dict(sorted(thresholds.items())),
            "meaning": "Operator-declared acceptance thresholds; not inferred or universal.",
        },
        "capability_report_sha256": sorted(reports_by_fingerprint),
        "statistical_comparisons": sorted(
            comparison_records,
            key=lambda item: str(item["candidate_report_sha256"]),
        ),
        "limitations": [
            "A no-detected-gap finding is limited to the exact measured scope.",
            "Statistical significance does not establish practical value, causality, or general capability.",
            "Unmeasured dimensions are not evidence of success or failure.",
            "Infrastructure blockers are not model-performance findings.",
        ],
    }
    return {**payload, "register_sha256": _digest(payload)}


def validate_capability_gap_register(register: dict[str, object]) -> None:
    """Validate strict schema, identifiers, and canonical content hash."""
    required = {
        "format", "version", "findings", "infrastructure_blockers",
        "threshold_policy", "capability_report_sha256",
        "statistical_comparisons", "limitations", "register_sha256",
    }
    if not isinstance(register, dict) or set(register) != required:
        raise ValueError("Capability gap register schema is invalid")
    if register["format"] != GAP_REGISTER_FORMAT or register["version"] != 1:
        raise ValueError("Capability gap register version is unsupported")

    report_fingerprints = _string_list(
        register["capability_report_sha256"],
        "capability_report_sha256",
        allow_empty=True,
    )
    if any(not _SHA256.fullmatch(value) for value in report_fingerprints):
        raise ValueError("Capability report fingerprint list is invalid")
    blocker_values = _string_list(
        register["infrastructure_blockers"], "infrastructure_blockers", allow_empty=True
    )
    _string_list(register["limitations"], "limitations")
    threshold_policy = _object(register["threshold_policy"], "threshold policy")
    if set(threshold_policy) != {"minimum_score_rates", "meaning"}:
        raise ValueError("Threshold policy schema is invalid")
    _text(threshold_policy["meaning"], "threshold policy meaning")
    declared_thresholds = _object(
        threshold_policy["minimum_score_rates"], "minimum score rates"
    )
    for dimension, value in declared_thresholds.items():
        _text(dimension, "threshold dimension")
        _finite_rate(value, f"threshold for {dimension}")

    findings = register["findings"]
    if not isinstance(findings, list) or not findings:
        raise ValueError("Capability gap register findings are invalid")
    identifiers: set[str] = set()
    for finding_value in findings:
        finding = _object(finding_value, "finding")
        identifier = _identifier(finding.get("id"), "finding id")
        if identifier in identifiers:
            raise ValueError("Duplicate finding id")
        identifiers.add(identifier)
        status = finding.get("status")
        if status not in _STATUSES:
            raise ValueError("Finding status is unsupported")
        if status in {"observed_gap", "no_detected_gap_within_measured_scope"}:
            expected_fields = {
                "id", "dimension", "status", "suite", "cases", "score_rate",
                "minimum_score_rate", "report_sha256", "benchmark_fingerprint",
                "scorer", "model_fingerprints", "scope_limit",
            }
            if set(finding) != expected_fields:
                raise ValueError("Measured finding schema is invalid")
            _text(finding["dimension"], "finding dimension")
            _text(finding["suite"], "finding suite")
            _text(finding["scope_limit"], "finding scope_limit")
            if (
                isinstance(finding["cases"], bool)
                or not isinstance(finding["cases"], int)
                or finding["cases"] < 1
            ):
                raise ValueError("Finding case count is invalid")
            score = _finite_rate(finding["score_rate"], "finding score_rate")
            threshold = _finite_rate(
                finding["minimum_score_rate"], "finding minimum_score_rate"
            )
            for key in ("report_sha256", "benchmark_fingerprint"):
                if not isinstance(finding[key], str) or not _SHA256.fullmatch(finding[key]):
                    raise ValueError(f"Finding {key} is invalid")
            dimension = str(finding["dimension"])
            if dimension not in declared_thresholds:
                raise ValueError("Measured finding has no declared threshold")
            if threshold != declared_thresholds[dimension]:
                raise ValueError("Measured finding threshold does not match policy")
            expected_status = (
                "observed_gap" if score < threshold
                else "no_detected_gap_within_measured_scope"
            )
            if status != expected_status:
                raise ValueError("Measured finding status contradicts its declared threshold")
            if finding["report_sha256"] not in report_fingerprints:
                raise ValueError("Measured finding references an unknown capability report")
            _object(finding["scorer"], "finding scorer")
            model_hashes = _object(finding["model_fingerprints"], "model fingerprints")
            if not model_hashes or any(
                not isinstance(value, str) or not _SHA256.fullmatch(value)
                for value in model_hashes.values()
            ):
                raise ValueError("Finding model fingerprints are invalid")
        else:
            if set(finding) != {"id", "dimension", "status", "reason"}:
                raise ValueError("Non-measured finding schema is invalid")
            _text(finding["dimension"], "finding dimension")
            _text(finding["reason"], "finding reason")

    finding_by_id = {
        str(item["id"]): item for item in findings if isinstance(item, dict)
    }
    for blocker in blocker_values:
        blocker_id = f"blocker-{hashlib.sha256(blocker.encode()).hexdigest()[:16]}"
        blocker_finding = finding_by_id.get(blocker_id)
        if (
            blocker_finding is None
            or blocker_finding.get("dimension") != "infrastructure"
            or blocker_finding.get("status") != "insufficient_evidence"
            or blocker_finding.get("reason") != blocker
        ):
            raise ValueError("Infrastructure blocker finding does not match its source")

    statistical_comparisons = register["statistical_comparisons"]
    if not isinstance(statistical_comparisons, list):
        raise TypeError("Statistical comparisons must be a list")
    for comparison_value in statistical_comparisons:
        comparison = _object(comparison_value, "statistical comparison record")
        expected_comparison_fields = {
            "baseline_report_sha256", "candidate_report_sha256",
            "statistical_report_sha256", "baseline_fingerprint",
            "candidate_fingerprint", "overall", "dimensions", "interpretation",
        }
        if set(comparison) != expected_comparison_fields:
            raise ValueError("Statistical comparison record schema is invalid")
        for key in (
            "baseline_report_sha256", "candidate_report_sha256",
            "statistical_report_sha256", "baseline_fingerprint", "candidate_fingerprint",
        ):
            if not isinstance(comparison[key], str) or not _SHA256.fullmatch(comparison[key]):
                raise ValueError(f"Statistical comparison {key} is invalid")
        if (
            comparison["baseline_report_sha256"] not in report_fingerprints
            or comparison["candidate_report_sha256"] not in report_fingerprints
        ):
            raise ValueError("Statistical comparison references an unknown capability report")
        _object(comparison["overall"], "statistical overall result")
        _object(comparison["dimensions"], "statistical dimension results")
        _text(comparison["interpretation"], "statistical interpretation")

    register_hash = register["register_sha256"]
    if not isinstance(register_hash, str) or not _SHA256.fullmatch(register_hash):
        raise ValueError("Capability gap register fingerprint is invalid")
    payload = {key: value for key, value in register.items() if key != "register_sha256"}
    if register_hash != _digest(payload):
        raise ValueError("Capability gap register fingerprint mismatch")


def build_research_program_set(
    gap_register: dict[str, object],
    proposals: list[dict[str, object]],
) -> dict[str, object]:
    """Bind falsifiable research proposals to exact gap-register finding IDs."""
    validate_capability_gap_register(gap_register)
    if not isinstance(proposals, list) or not proposals:
        raise ValueError("At least one research proposal is required")
    finding_items = gap_register.get("findings")
    if not isinstance(finding_items, list):
        raise TypeError("Gap register findings are invalid")
    findings = {
        str(item["id"]): item for item in finding_items
        if isinstance(item, dict)
    }
    required_findings = {
        str(item["id"])
        for item in findings.values()
        if item.get("status") == "observed_gap"
        or item.get("dimension") == "infrastructure"
    }
    normalized: list[dict[str, object]] = []
    covered_findings: set[str] = set()
    identifiers: set[str] = set()
    required = {
        "program_id", "finding_ids", "objective", "hypothesis", "prerequisites",
        "method", "success_criteria", "failure_criteria", "risk", "effort",
        "stop_conditions",
    }
    for proposal_value in proposals:
        proposal = _object(proposal_value, "research proposal")
        if set(proposal) != required:
            raise ValueError("Research proposal schema is invalid")
        program_id = _identifier(proposal["program_id"], "program_id")
        if program_id in identifiers:
            raise ValueError("Duplicate research program id")
        identifiers.add(program_id)
        finding_ids = _string_list(proposal["finding_ids"], "finding_ids")
        if any(item not in findings for item in finding_ids):
            raise ValueError("Research proposal references an unknown finding")
        covered_findings.update(finding_ids)
        effort = proposal["effort"]
        if effort not in _EFFORT:
            raise ValueError("Research effort category is unsupported")
        normalized.append({
            "program_id": program_id,
            "finding_ids": sorted(finding_ids),
            "objective": _text(proposal["objective"], "objective"),
            "hypothesis": _text(proposal["hypothesis"], "hypothesis"),
            "prerequisites": _string_list(proposal["prerequisites"], "prerequisites", allow_empty=True),
            "method": _text(proposal["method"], "method"),
            "success_criteria": _text(proposal["success_criteria"], "success_criteria"),
            "failure_criteria": _text(proposal["failure_criteria"], "failure_criteria"),
            "risk": _text(proposal["risk"], "risk"),
            "effort": effort,
            "stop_conditions": _string_list(proposal["stop_conditions"], "stop_conditions"),
            "measured_outcome": None,
        })
    missing_findings = required_findings - covered_findings
    if missing_findings:
        raise ValueError(
            "Research proposals must address every observed gap and infrastructure blocker"
        )
    payload: dict[str, object] = {
        "format": RESEARCH_PROGRAM_FORMAT,
        "version": 1,
        "gap_register_sha256": gap_register["register_sha256"],
        "programs": sorted(normalized, key=lambda item: str(item["program_id"])),
        "approval_status": "unapproved",
        "adoption_status": "not_adopted",
    }
    return {**payload, "program_set_sha256": _digest(payload)}


def validate_research_program_set(
    program_set: dict[str, object],
    gap_register: dict[str, object],
) -> None:
    """Rebuild the program set from its explicit content and source register."""
    validate_capability_gap_register(gap_register)
    if not isinstance(program_set, dict):
        raise TypeError("Research program set must be an object")
    if program_set.get("gap_register_sha256") != gap_register["register_sha256"]:
        raise ValueError("Research program set references a stale gap register")
    programs = program_set.get("programs")
    if not isinstance(programs, list):
        raise TypeError("Research program list is invalid")
    proposals = []
    for item_value in programs:
        item = _object(item_value, "research program")
        proposals.append({
            key: item[key] for key in (
                "program_id", "finding_ids", "objective", "hypothesis",
                "prerequisites", "method", "success_criteria", "failure_criteria",
                "risk", "effort", "stop_conditions",
            )
        })
        if item.get("measured_outcome") is not None:
            raise ValueError("Proposals cannot contain measured outcomes")
    expected = build_research_program_set(gap_register, proposals)
    if program_set != expected:
        raise ValueError("Research program set content or fingerprint mismatch")


def build_roadmap_proposal(
    gap_register: dict[str, object],
    program_set: dict[str, object],
    *,
    dependencies: dict[str, list[str]] | None = None,
    deferred_items: list[str] | None = None,
) -> dict[str, object]:
    """Create a deterministic dependency-ordered proposal; never approve or adopt it."""
    validate_research_program_set(program_set, gap_register)
    program_items = program_set.get("programs")
    if not isinstance(program_items, list):
        raise TypeError("Research program list is invalid")
    programs = {
        str(item["program_id"]): item for item in program_items
        if isinstance(item, dict)
    }
    graph = {} if dependencies is None else dependencies
    if not isinstance(graph, dict) or set(graph) - set(programs):
        raise ValueError("Roadmap dependencies reference unknown programs")
    normalized_graph: dict[str, list[str]] = {}
    for program_id, required in graph.items():
        values = _string_list(required, f"dependencies for {program_id}", allow_empty=True)
        if any(value not in programs for value in values):
            raise ValueError("Roadmap dependency references an unknown program")
        if program_id in values:
            raise ValueError("A research program cannot depend on itself")
        normalized_graph[program_id] = sorted(values)

    ordered: list[str] = []
    temporary: set[str] = set()
    permanent: set[str] = set()

    def visit(program_id: str) -> None:
        if program_id in permanent:
            return
        if program_id in temporary:
            raise ValueError("Roadmap dependencies contain a cycle")
        temporary.add(program_id)
        for dependency in normalized_graph.get(program_id, []):
            visit(dependency)
        temporary.remove(program_id)
        permanent.add(program_id)
        ordered.append(program_id)

    for program_id in sorted(programs):
        visit(program_id)

    deferred = _string_list(
        [] if deferred_items is None else deferred_items,
        "deferred_items",
        allow_empty=True,
    )
    payload: dict[str, object] = {
        "format": ROADMAP_FORMAT,
        "version": 1,
        "gap_register_sha256": gap_register["register_sha256"],
        "program_set_sha256": program_set["program_set_sha256"],
        "sequence": [
            {
                "position": index + 1,
                "program_id": program_id,
                "depends_on": normalized_graph.get(program_id, []),
                "decision_gate": "external_review_required",
            }
            for index, program_id in enumerate(ordered)
        ],
        "deferred_items": deferred,
        "approval_status": "unapproved",
        "adoption_status": "not_adopted",
        "limitations": [
            "This is a proposal, not an approved or adopted roadmap.",
            "Program hypotheses and success criteria are not measured outcomes.",
        ],
    }
    return {**payload, "roadmap_sha256": _digest(payload)}


def validate_roadmap_proposal(
    roadmap: dict[str, object],
    gap_register: dict[str, object],
    program_set: dict[str, object],
) -> None:
    """Recompute proposal and reject tampering or stale source fingerprints."""
    if not isinstance(roadmap, dict):
        raise TypeError("Roadmap proposal must be an object")
    if roadmap.get("gap_register_sha256") != gap_register.get("register_sha256"):
        raise ValueError("Roadmap references a stale gap register")
    if roadmap.get("program_set_sha256") != program_set.get("program_set_sha256"):
        raise ValueError("Roadmap references a stale research program set")
    dependencies: dict[str, list[str]] = {}
    sequence = roadmap.get("sequence")
    if not isinstance(sequence, list):
        raise TypeError("Roadmap sequence is invalid")
    for item_value in sequence:
        item = _object(item_value, "roadmap sequence item")
        if set(item) != {"position", "program_id", "depends_on", "decision_gate"}:
            raise ValueError("Roadmap sequence item schema is invalid")
        if item["decision_gate"] != "external_review_required":
            raise ValueError("Roadmap decision gate is invalid")
        dependencies[_text(item["program_id"], "program_id")] = _string_list(
            item["depends_on"], "depends_on", allow_empty=True
        )
    deferred_value = roadmap.get("deferred_items")
    if not isinstance(deferred_value, list):
        raise TypeError("Roadmap deferred items are invalid")
    deferred = _string_list(deferred_value, "deferred_items", allow_empty=True)
    expected = build_roadmap_proposal(
        gap_register, program_set, dependencies=dependencies,
        deferred_items=deferred,
    )
    if roadmap != expected:
        raise ValueError("Roadmap proposal content or fingerprint mismatch")
