"""Strict, deterministic Phase 30 measurement-report contracts.

Reports bind case outcomes to a validated suite manifest. Fingerprints establish
content integrity only; they are not signatures, rights decisions, approvals,
reviewer authentication, model provenance, or capability evidence. This module
performs no I/O, model loading, inference, network access, or execution.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any

from aviy.evaluation.scoring import get_scorer_contract
from aviy.evaluation.suite_manifest import validate_suite_manifest
from aviy.evaluation.task_blueprint import canonical_json

MEASUREMENT_REPORT_FORMAT = "aviy-measurement-report-v1"
MEASUREMENT_REPORT_VERSION = 1
RUN_STATUSES = frozenset({"blocked", "completed", "incomplete"})
CASE_OUTCOMES = frozenset({
    "scored", "refused", "malformed", "timeout", "execution_error", "missing",
    "human_review_pending", "human_review_unresolved", "excluded_predeclared",
})
_OUTCOME_ORDER = (
    "scored", "refused", "malformed", "timeout", "execution_error", "missing",
    "human_review_pending", "human_review_unresolved", "excluded_predeclared",
)
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")
_REQUIRED_FIELDS = frozenset({
    "format", "version", "run_id", "created_at", "run_status", "synthetic",
    "suite_manifest_sha256", "suite_id", "suite_revision", "task_blueprints",
    "run_contract_sha256", "model_evidence", "generation_boundary", "cases",
    "outcome_counts", "coverage", "denominator", "metrics", "human_review", "limitations",
    "supported_claims", "prohibited_claims", "blockers", "report_sha256",
})
_TERMINAL_PENDING = frozenset({
    "missing", "human_review_pending", "human_review_unresolved",
})


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _identifier(value: object, field: str) -> str:
    result = _text(value, field)
    if _ID.fullmatch(result) is None:
        raise ValueError(f"{field} must be a stable identifier")
    return result


def _digest(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _timestamp(value: object, field: str) -> datetime:
    result = _text(value, field)
    if _UTC.fullmatch(result) is None:
        raise ValueError(f"{field} must be a UTC RFC 3339 timestamp ending in Z")
    try:
        return datetime.fromisoformat(result)
    except ValueError as exc:
        raise ValueError(f"{field} is not a valid UTC timestamp") from exc


def _object(value: object, fields: frozenset[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{field} must be an object")
    canonical_json(value)
    if set(value) != fields:
        raise ValueError(
            f"{field} schema is invalid (missing={sorted(fields - set(value))}, "
            f"unknown={sorted(set(value) - fields)})"
        )
    return value


def _string_list(value: object, field: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"{field} must be a list of non-empty strings")
    return value


def _count(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _fingerprint(document: dict[str, Any], field: str) -> str:
    payload = {key: value for key, value in document.items() if key != field}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def compute_case_result_sha256(case_result: dict[str, Any]) -> str:
    if not isinstance(case_result, dict):
        raise TypeError("Case result must be an object")
    return _fingerprint(case_result, "case_sha256")


def compute_report_sha256(report: dict[str, Any]) -> str:
    if not isinstance(report, dict):
        raise TypeError("Measurement report must be an object")
    return _fingerprint(report, "report_sha256")


def _manifest_indexes(
    manifest: dict[str, Any], blueprints: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    validate_suite_manifest(manifest, blueprints)
    tasks = {
        item["task_id"]: item for item in manifest["tasks"]
    }
    blueprint_map = {
        item["task_id"]: item for item in blueprints
    }
    cases = {item["case_id"]: item for item in manifest["cases"]}
    contracts = {
        item["task_id"]: item for item in manifest["measurement_contracts"]
    }
    for task_id, blueprint in blueprint_map.items():
        task = tasks.get(task_id)
        if task is None or task["revision"] != blueprint["revision"]:
            raise ValueError("Report blueprint set does not match manifest task revisions")
        if task["blueprint_sha256"] != blueprint["blueprint_sha256"]:
            raise ValueError("Report blueprint fingerprint does not match manifest")
    return cases, blueprint_map, contracts


def _expected_outcome_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {outcome: 0 for outcome in _OUTCOME_ORDER}
    for row in rows:
        counts[row["outcome"]] += 1
    return counts


def _expected_coverage(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    dimensions: dict[str, list[int]] = {}
    strata: dict[str, list[int]] = {}
    for row in rows:
        for key, label in ((dimensions, row["dimension"]), (strata, row["stratum"])):
            counts = key.setdefault(label, [0, 0])
            counts[0] += 1
            counts[1] += int(row["outcome"] == "scored")
    return {
        "by_dimension": [
            {"dimension": key, "manifest_cases": value[0], "scored_cases": value[1]}
            for key, value in sorted(dimensions.items())
        ],
        "by_stratum": [
            {"stratum": key, "manifest_cases": value[0], "scored_cases": value[1]}
            for key, value in sorted(strata.items())
        ],
    }


def _expected_metrics(
    rows: list[dict[str, Any]],
    contracts: dict[str, dict[str, Any]],
    blueprints: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[bool]] = {}
    for row in rows:
        if row["outcome"] != "scored":
            continue
        contract = contracts[row["task_id"]]
        if contract["kind"] != "deterministic":
            continue
        key = (
            row["dimension"], contract["contract_id"], contract["contract_version"],
            contract["contract_sha256"],
        )
        groups.setdefault(key, []).append(row["score"])
    metrics: list[dict[str, Any]] = []
    for (dimension, scorer_id, version, digest), values in sorted(groups.items()):
        task_id = next(
            row["task_id"] for row in rows
            if row["dimension"] == dimension
            and contracts[row["task_id"]]["contract_id"] == scorer_id
            and contracts[row["task_id"]]["contract_version"] == version
            and contracts[row["task_id"]]["contract_sha256"] == digest
        )
        scoring = blueprints[task_id]["scoring_contract"]
        scorer = get_scorer_contract(
            scorer_id, version, unit=scoring.get("unit"),
            absolute_tolerance=scoring.get("absolute_tolerance"),
        )
        metric_name = scorer.metric_name
        metrics.append({
            "dimension": dimension,
            "name": metric_name,
            "value": sum(values) / len(values),
            "unit": "proportion",
            "denominator": len(values),
            "aggregation": "arithmetic_mean_of_boolean_case_results",
            "scorer_id": scorer_id,
            "scorer_version": version,
            "scorer_sha256": digest,
            "scoring_unit": scorer.unit,
            "absolute_tolerance": scorer.absolute_tolerance,
            "uncertainty_method": "not_computed",
            "limitations": [
                "Deterministic scorer result only; not semantic correctness or general capability."
            ],
        })
    return metrics


def _validate_case_rows(
    rows: object,
    manifest_cases: dict[str, dict[str, Any]],
    blueprints: dict[str, dict[str, Any]],
    contracts: dict[str, dict[str, Any]],
    *,
    run_status: str,
) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        raise TypeError("cases must be an ordered list")
    if len(rows) != len(manifest_cases):
        raise ValueError("Report must contain exactly one row for every manifest case")
    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    fields = frozenset({
        "case_id", "task_id", "task_revision", "dimension", "stratum",
        "outcome", "scorer_contract", "score", "output_ref", "error_category",
        "case_sha256",
    })
    scorer_fields = frozenset({"kind", "id", "version", "sha256"})
    for index, raw in enumerate(rows):
        row = _object(raw, fields, f"cases[{index}]")
        case_id = _identifier(row["case_id"], f"cases[{index}].case_id")
        if case_id in seen:
            raise ValueError("Duplicate case_id in measurement report")
        seen.add(case_id)
        expected = manifest_cases.get(case_id)
        if expected is None:
            raise ValueError("Report contains a case absent from the manifest")
        task_id = row["task_id"]
        if (
            task_id != expected["task_id"]
            or row["task_revision"] != expected["task_revision"]
            or row["dimension"] != expected["dimension"]
            or row["stratum"] != expected["stratum"]
        ):
            raise ValueError("Case task revision, dimension, or stratum does not match manifest")
        blueprint = blueprints[task_id]
        if expected["dimension"] != blueprint["dimension"]:
            raise ValueError("Manifest case dimension does not match task blueprint")
        if (
            isinstance(row["task_revision"], bool)
            or not isinstance(row["task_revision"], int)
        ):
            raise TypeError("Case task_revision must be an integer")
        contract = contracts[task_id]
        scorer = _object(row["scorer_contract"], scorer_fields, f"cases[{index}].scorer_contract")
        if (
            scorer["kind"] != contract["kind"]
            or scorer["id"] != contract["contract_id"]
            or scorer["version"] != contract["contract_version"]
            or scorer["sha256"] != contract["contract_sha256"]
        ):
            raise ValueError("Case scorer/rubric contract does not match manifest")
        outcome = row["outcome"]
        if outcome not in CASE_OUTCOMES:
            raise ValueError(f"Unsupported case outcome: {outcome}")
        score = row["score"]
        if outcome == "scored":
            if contract["kind"] != "deterministic":
                raise ValueError("Human-rubric scored outcomes are not admitted by report v1")
            if not isinstance(score, bool):
                raise ValueError("Deterministic scored outcomes require a boolean score")
        elif score is not None:
            raise ValueError("A score cannot be attached to an unscored terminal outcome")
        if run_status == "blocked" and (score is not None or outcome != "missing"):
            raise ValueError("Blocked reports must contain missing outcomes and no scores")
        if row["output_ref"] is not None:
            _text(row["output_ref"], f"cases[{index}].output_ref")
        if row["error_category"] is not None:
            _identifier(row["error_category"], f"cases[{index}].error_category")
        if (
            outcome in {
                "malformed", "timeout", "execution_error", "missing",
                "human_review_pending", "human_review_unresolved", "excluded_predeclared",
            }
            and row["error_category"] is None
            and outcome not in {"human_review_pending", "human_review_unresolved"}
        ):
            raise ValueError("Failure outcomes require a bounded error_category")
        if outcome == "scored" and row["error_category"] is not None:
            raise ValueError("Scored outcomes cannot carry an error_category")
        digest = _digest(row["case_sha256"], f"cases[{index}].case_sha256")
        if digest != compute_case_result_sha256(row):
            raise ValueError("Case result fingerprint mismatch")
        validated.append(row)
    if seen != set(manifest_cases):
        raise ValueError("Report is missing manifest case IDs")
    if [row["case_id"] for row in validated] != list(manifest_cases):
        raise ValueError("Report case order does not match manifest order")
    return validated


def validate_measurement_report(
    report: dict[str, Any],
    manifest: dict[str, Any],
    task_blueprints: list[dict[str, Any]],
) -> None:
    """Validate report structure, exact manifest binding, aggregates and hashes."""
    if not isinstance(report, dict):
        raise TypeError("Measurement report must be an object")
    canonical_json(report)
    if set(report) != _REQUIRED_FIELDS:
        raise ValueError(
            f"Measurement report schema is invalid (missing={sorted(_REQUIRED_FIELDS - set(report))}, "
            f"unknown={sorted(set(report) - _REQUIRED_FIELDS)})"
        )
    if (
        report["format"] != MEASUREMENT_REPORT_FORMAT
        or isinstance(report["version"], bool)
        or not isinstance(report["version"], int)
        or report["version"] != MEASUREMENT_REPORT_VERSION
    ):
        raise ValueError("Unsupported measurement report format or version")
    _identifier(report["run_id"], "run_id")
    _timestamp(report["created_at"], "created_at")
    status = report["run_status"]
    if status not in RUN_STATUSES:
        raise ValueError("Unsupported run_status")
    if not isinstance(report["synthetic"], bool):
        raise TypeError("synthetic must be a boolean")
    _digest(report["suite_manifest_sha256"], "suite_manifest_sha256")
    if report["suite_manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("Suite manifest fingerprint mismatch")
    if (
        report["suite_id"] != manifest["suite_id"]
        or isinstance(report["suite_revision"], bool)
        or not isinstance(report["suite_revision"], int)
        or report["suite_revision"] != manifest["revision"]
    ):
        raise ValueError("Report suite identity does not match manifest")
    _digest(report["run_contract_sha256"], "run_contract_sha256")
    cases, blueprints, contracts = _manifest_indexes(manifest, task_blueprints)
    declared_tasks = report["task_blueprints"]
    expected_tasks = [
        {"task_id": item["task_id"], "revision": item["revision"],
         "blueprint_sha256": item["blueprint_sha256"]}
        for item in manifest["tasks"]
    ]
    if declared_tasks != expected_tasks:
        raise ValueError("Report task blueprint bindings do not match manifest")
    evidence = _object(
        report["model_evidence"],
        frozenset({"artifact_ref", "tokenizer_ref", "configuration_ref", "training_evidence_ref"}),
        "model_evidence",
    )
    boundary = _object(
        report["generation_boundary"],
        frozenset({"generation_settings_ref", "runtime_ref", "hardware_ref", "measurement_boundary"}),
        "generation_boundary",
    )
    if report["synthetic"]:
        if any(value is not None for value in evidence.values()):
            raise ValueError("Synthetic reports cannot claim real model evidence references")
    else:
        for field, value in evidence.items():
            _text(value, f"model_evidence.{field}")
    for field, value in boundary.items():
        _text(value, f"generation_boundary.{field}")
    rows = _validate_case_rows(
        report["cases"], cases, blueprints, contracts, run_status=status
    )
    counts = _expected_outcome_counts(rows)
    declared_counts = _object(report["outcome_counts"], frozenset(_OUTCOME_ORDER), "outcome_counts")
    for outcome in _OUTCOME_ORDER:
        if _count(declared_counts[outcome], f"outcome_counts.{outcome}") != counts[outcome]:
            raise ValueError("Outcome counts do not match case rows")
    coverage = _object(
        report["coverage"], frozenset({"by_dimension", "by_stratum"}), "coverage"
    )
    expected_coverage = _expected_coverage(rows)
    for group_name, label_name in (
        ("by_dimension", "dimension"), ("by_stratum", "stratum")
    ):
        entries = coverage[group_name]
        if not isinstance(entries, list):
            raise TypeError(f"coverage.{group_name} must be a list")
        for index, entry in enumerate(entries):
            item = _object(
                entry,
                frozenset({label_name, "manifest_cases", "scored_cases"}),
                f"coverage.{group_name}[{index}]",
            )
            _text(item[label_name], f"coverage.{group_name}[{index}].{label_name}")
            _count(item["manifest_cases"], f"coverage.{group_name}[{index}].manifest_cases")
            _count(item["scored_cases"], f"coverage.{group_name}[{index}].scored_cases")
    if coverage != expected_coverage:
        raise ValueError("Dimension/stratum coverage does not match case outcomes")
    denominator = _object(
        report["denominator"],
        frozenset({"definition", "manifest_cases", "scored_cases", "missing_data_policy"}),
        "denominator",
    )
    scored_count = counts["scored"]
    if (
        denominator["definition"] != "all_manifest_cases"
        or _count(denominator["manifest_cases"], "denominator.manifest_cases") != len(cases)
        or _count(denominator["scored_cases"], "denominator.scored_cases") != scored_count
        or denominator["missing_data_policy"] !=
        "All manifest cases retained; only scored outcomes enter deterministic metric denominators."
    ):
        raise ValueError("Denominator declaration does not match case outcomes")
    expected_metrics = _expected_metrics(rows, contracts, blueprints)
    if report["metrics"] != expected_metrics:
        raise ValueError("Aggregate metrics do not match case-level recomputation")
    review = _object(
        report["human_review"],
        frozenset({"assigned", "completed", "abstained", "invalid", "adjudicated", "unresolved"}),
        "human_review",
    )
    for field, value in review.items():
        _count(value, f"human_review.{field}")
    if report["synthetic"] and any(review.values()):
        raise ValueError("Synthetic reports cannot claim completed human review activity")
    if review["completed"] + review["abstained"] + review["invalid"] > review["assigned"]:
        raise ValueError("Human review counts exceed assigned reviews")
    if review["adjudicated"] > review["completed"] or review["unresolved"] > review["assigned"]:
        raise ValueError("Human adjudication counts are inconsistent")
    limitations = _string_list(report["limitations"], "limitations")
    supported = _string_list(report["supported_claims"], "supported_claims")
    prohibited = _string_list(report["prohibited_claims"], "prohibited_claims")
    blockers = _string_list(report["blockers"], "blockers")
    allowed_claims = {
        claim for blueprint in blueprints.values() for claim in blueprint["supported_claims"]
    }
    if not set(supported).issubset(allowed_claims):
        raise ValueError("Report contains a claim broader than task blueprint supported claims")
    if set(supported).intersection(prohibited):
        raise ValueError("A claim cannot be both supported and prohibited")
    if status == "blocked":
        if not blockers or report["metrics"] or scored_count:
            raise ValueError("Blocked reports require blockers and cannot contain scores or metrics")
    elif blockers:
        raise ValueError("Only blocked reports may declare run blockers")
    if status == "completed" and any(counts[item] for item in _TERMINAL_PENDING):
        raise ValueError("Completed reports cannot contain missing or pending outcomes")
    if status == "incomplete" and not any(counts[item] for item in _TERMINAL_PENDING):
        raise ValueError("Incomplete reports require at least one missing or pending outcome")
    if not limitations:
        raise ValueError("Reports must state explicit limitations")
    if report["synthetic"] and not report["prohibited_claims"]:
        raise ValueError("Synthetic reports must prohibit real capability claims")
    digest = _digest(report["report_sha256"], "report_sha256")
    if digest != compute_report_sha256(report):
        raise ValueError("Measurement report fingerprint mismatch")


def create_measurement_report(
    fields: dict[str, Any],
    manifest: dict[str, Any],
    task_blueprints: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fingerprint case rows and the report, then validate against the manifest.

    The caller supplies case rows without case_sha256 and a report without
    report_sha256. Aggregate counts and metrics remain explicit caller inputs and
    are recomputed by validation rather than silently corrected.
    """
    if not isinstance(fields, dict):
        raise TypeError("Measurement report fields must be an object")
    if "report_sha256" in fields:
        raise ValueError("Do not supply report_sha256 when creating a report")
    report = dict(fields)
    raw_cases = report.get("cases")
    if not isinstance(raw_cases, list):
        raise TypeError("cases must be an ordered list")
    case_rows: list[dict[str, Any]] = []
    for raw in raw_cases:
        if not isinstance(raw, dict):
            raise TypeError("Each case result must be an object")
        if "case_sha256" in raw:
            raise ValueError("Do not supply case_sha256 when creating a case result")
        row = dict(raw)
        row["case_sha256"] = compute_case_result_sha256(row)
        case_rows.append(row)
    report["cases"] = case_rows
    report["report_sha256"] = compute_report_sha256(report)
    validate_measurement_report(report, manifest, task_blueprints)
    return report
