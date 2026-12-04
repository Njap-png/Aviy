"""Strict, deterministic task-blueprint contracts for Phase 30 evaluation.

Blueprint validation is structural only. A SHA-256 fingerprint binds content; it
is not a signature, approval, rights decision, reviewer identity, or execution
authorization. This module performs no I/O, model loading, or inference.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from typing import Any

from aviy.evaluation.benchmarks import EVALUATION_DIMENSIONS
from aviy.evaluation.scoring import get_scorer_contract

TASK_BLUEPRINT_FORMAT = "aviy-evaluation-task-blueprint-v1"
TASK_BLUEPRINT_VERSION = 1
TASK_BLUEPRINT_STATUSES = frozenset(
    {"draft", "review_required", "HOLD", "eligible_for_external_review"}
)
_DISABLED_DIMENSIONS = frozenset({"multilingual"})
_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_UTC_TIMESTAMP_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$"
)

_REQUIRED_FIELDS = frozenset(
    {
        "format",
        "version",
        "task_id",
        "revision",
        "status",
        "dimension",
        "construct",
        "language",
        "population_scope",
        "task_family",
        "input_contract",
        "response_contract",
        "unit_of_analysis",
        "sampling_plan",
        "scoring_contract",
        "failure_policy",
        "contamination_plan",
        "rights_packet_ref",
        "privacy_review_ref",
        "authorship_record_ref",
        "limitations",
        "supported_claims",
        "prohibited_claims",
        "created_at",
        "updated_at",
        "blueprint_sha256",
    }
)

_FAILURE_OUTCOMES = frozenset(
    {"count_as_failure", "exclude_predeclared", "hold"}
)


def _validate_json_value(value: object, field: str = "value") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field} must not contain non-finite numbers")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{field}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{field} object keys must be strings")
            _validate_json_value(item, f"{field}.{key}")
        return
    raise ValueError(f"{field} contains a value that is not valid JSON")


def canonical_json(value: object) -> str:
    """Serialize JSON-compatible values using the Phase 30 canonical form."""
    _validate_json_value(value)
    try:
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Blueprint contains a non-canonical JSON value") from exc


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _require_identifier(value: object, field: str) -> str:
    text = _require_text(value, field)
    if _ID_PATTERN.fullmatch(text) is None:
        raise ValueError(f"{field} must be a stable identifier")
    return text


def _require_string_list(value: object, field: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"{field} must be a list of non-empty strings")
    return [item for item in value if isinstance(item, str)]


def _require_object(
    value: object,
    field: str,
    required_keys: frozenset[str],
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{field} must be an object")
    canonical_json(value)
    if set(value) != required_keys:
        missing = sorted(required_keys - set(value))
        unknown = sorted(set(value) - required_keys)
        raise ValueError(
            f"{field} schema is invalid (missing={missing}, unknown={unknown})"
        )
    return value


def _validate_timestamp(value: object, field: str) -> datetime:
    timestamp = _require_text(value, field)
    if _UTC_TIMESTAMP_PATTERN.fullmatch(timestamp) is None:
        raise ValueError(f"{field} must be a UTC RFC 3339 timestamp ending in Z")
    try:
        return datetime.fromisoformat(timestamp[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError(f"{field} is not a valid UTC timestamp") from exc


def _validate_scoring_contract(value: object) -> None:
    if not isinstance(value, dict):
        raise TypeError("scoring_contract must be an object")
    kind = value.get("kind")
    if kind == "deterministic":
        required = frozenset(
            {"kind", "scorer_id", "scorer_version", "unit", "absolute_tolerance"}
        )
        if set(value) != required:
            raise ValueError("Deterministic scoring_contract schema is invalid")
        scorer_id = _require_text(value["scorer_id"], "scoring_contract.scorer_id")
        version = _require_text(
            value["scorer_version"], "scoring_contract.scorer_version"
        )
        unit = value["unit"]
        tolerance = value["absolute_tolerance"]
        if unit is not None and not isinstance(unit, str):
            raise TypeError("scoring_contract.unit must be a string or null")
        if tolerance is not None and (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance)
        ):
            raise ValueError("scoring_contract.absolute_tolerance must be finite")
        get_scorer_contract(
            scorer_id,
            version,
            unit=unit,
            absolute_tolerance=tolerance,
        )
        return
    if kind == "human_rubric":
        if set(value) != {"kind", "rubric_ref"}:
            raise ValueError("Human-rubric scoring_contract schema is invalid")
        _require_text(value["rubric_ref"], "scoring_contract.rubric_ref")
        return
    raise ValueError("scoring_contract.kind must be deterministic or human_rubric")


def _validate_nested_contracts(blueprint: dict[str, Any]) -> None:
    population = _require_object(
        blueprint["population_scope"],
        "population_scope",
        frozenset({"target_population", "exclusions"}),
    )
    _require_text(population["target_population"], "population_scope.target_population")
    _require_string_list(population["exclusions"], "population_scope.exclusions")

    for field in ("input_contract", "response_contract"):
        value = blueprint[field]
        if not isinstance(value, dict) or not value:
            raise ValueError(f"{field} must be a non-empty object")
        canonical_json(value)

    sampling = _require_object(
        blueprint["sampling_plan"],
        "sampling_plan",
        frozenset(
            {
                "sampling_frame",
                "strata",
                "inclusion_criteria",
                "exclusion_criteria",
                "target_count",
                "rationale",
            }
        ),
    )
    _require_text(sampling["sampling_frame"], "sampling_plan.sampling_frame")
    _require_string_list(sampling["strata"], "sampling_plan.strata")
    _require_string_list(
        sampling["inclusion_criteria"], "sampling_plan.inclusion_criteria"
    )
    _require_string_list(
        sampling["exclusion_criteria"], "sampling_plan.exclusion_criteria"
    )
    target_count = sampling["target_count"]
    if (
        isinstance(target_count, bool)
        or not isinstance(target_count, int)
        or target_count < 1
    ):
        raise ValueError("sampling_plan.target_count must be a positive integer")
    _require_text(sampling["rationale"], "sampling_plan.rationale")

    _validate_scoring_contract(blueprint["scoring_contract"])

    failure = _require_object(
        blueprint["failure_policy"],
        "failure_policy",
        frozenset({"missing", "malformed", "refused", "timed_out", "unparseable"}),
    )
    for outcome, policy in failure.items():
        if not isinstance(policy, str) or policy not in _FAILURE_OUTCOMES:
            raise ValueError(f"failure_policy.{outcome} has an unsupported policy")

    contamination = _require_object(
        blueprint["contamination_plan"],
        "contamination_plan",
        frozenset({"exposure_risks", "overlap_checks", "access_controls"}),
    )
    for field in ("exposure_risks", "overlap_checks", "access_controls"):
        _require_string_list(contamination[field], f"contamination_plan.{field}")


def _fingerprint_payload(blueprint: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in blueprint.items() if key != "blueprint_sha256"
    }


def compute_blueprint_sha256(blueprint: dict[str, Any]) -> str:
    """Fingerprint blueprint content, excluding its declared fingerprint."""
    if not isinstance(blueprint, dict):
        raise TypeError("Blueprint must be an object")
    payload = _fingerprint_payload(blueprint)
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def validate_task_blueprint(blueprint: dict[str, Any]) -> None:
    """Validate a complete blueprint and its content fingerprint.

    This validates structure and content integrity only. It does not verify
    external references, legal rights, privacy, authorship, approvals, or
    execution authorization.
    """
    if not isinstance(blueprint, dict):
        raise TypeError("Task blueprint must be an object")
    canonical_json(blueprint)
    if set(blueprint) != _REQUIRED_FIELDS:
        missing = sorted(_REQUIRED_FIELDS - set(blueprint))
        unknown = sorted(set(blueprint) - _REQUIRED_FIELDS)
        raise ValueError(
            f"Task blueprint schema is invalid (missing={missing}, unknown={unknown})"
        )
    if blueprint["format"] != TASK_BLUEPRINT_FORMAT:
        raise ValueError("Unsupported task blueprint format")
    if (
        isinstance(blueprint["version"], bool)
        or not isinstance(blueprint["version"], int)
        or blueprint["version"] != TASK_BLUEPRINT_VERSION
    ):
        raise ValueError("Unsupported task blueprint version")
    _require_identifier(blueprint["task_id"], "task_id")
    revision = blueprint["revision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise ValueError("revision must be a positive integer")
    status = blueprint["status"]
    if not isinstance(status, str) or status not in TASK_BLUEPRINT_STATUSES:
        raise ValueError("Unsupported task blueprint status")
    dimension = blueprint["dimension"]
    if (
        not isinstance(dimension, str)
        or dimension not in EVALUATION_DIMENSIONS
        or dimension in _DISABLED_DIMENSIONS
    ):
        raise ValueError(f"Unsupported or disabled evaluation dimension: {dimension}")
    _require_text(blueprint["construct"], "construct")
    _require_identifier(blueprint["task_family"], "task_family")
    _require_text(blueprint["unit_of_analysis"], "unit_of_analysis")
    if blueprint["language"] != "en":
        raise ValueError("Only English task blueprints are supported")
    _validate_nested_contracts(blueprint)
    for field in (
        "rights_packet_ref",
        "privacy_review_ref",
        "authorship_record_ref",
    ):
        _require_text(blueprint[field], field)
    for field in ("limitations", "supported_claims", "prohibited_claims"):
        _require_string_list(blueprint[field], field)
    created_at = _validate_timestamp(blueprint["created_at"], "created_at")
    updated_at = _validate_timestamp(blueprint["updated_at"], "updated_at")
    if updated_at < created_at:
        raise ValueError("updated_at cannot precede created_at")
    declared = blueprint["blueprint_sha256"]
    if not isinstance(declared, str) or _SHA256_PATTERN.fullmatch(declared) is None:
        raise ValueError("blueprint_sha256 must be a lowercase SHA-256 digest")
    actual = compute_blueprint_sha256(blueprint)
    if declared != actual:
        raise ValueError("Task blueprint fingerprint mismatch")


def create_task_blueprint(fields: dict[str, Any]) -> dict[str, Any]:
    """Create and validate a fingerprinted blueprint from fields without a hash."""
    if not isinstance(fields, dict):
        raise TypeError("Task blueprint fields must be an object")
    if "blueprint_sha256" in fields:
        raise ValueError("Do not supply blueprint_sha256 when creating a blueprint")
    blueprint = dict(fields)
    blueprint["blueprint_sha256"] = compute_blueprint_sha256(blueprint)
    validate_task_blueprint(blueprint)
    return blueprint



def validate_task_blueprint_collection(
    blueprints: list[dict[str, Any]],
) -> None:
    """Validate a collection and enforce task-ID uniqueness within it."""
    if not isinstance(blueprints, list) or not blueprints:
        raise ValueError("Task blueprint collection must be a non-empty list")
    task_ids: set[str] = set()
    for blueprint in blueprints:
        validate_task_blueprint(blueprint)
        task_id = blueprint["task_id"]
        if task_id in task_ids:
            raise ValueError(f"Duplicate task_id in collection: {task_id}")
        task_ids.add(task_id)
