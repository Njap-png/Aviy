"""Canonical, fail-closed Phase 30 evaluation suite manifests.

Manifest fingerprints bind ordered identifiers and external references. They are
not signatures, rights decisions, reviewer authentication, approvals, or execution
authorization. This module performs no I/O, model loading, or inference.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime
from typing import Any

from aviy.evaluation.scoring import get_scorer_contract
from aviy.evaluation.task_blueprint import (
    TASK_BLUEPRINT_STATUSES,
    canonical_json,
    validate_task_blueprint,
)

SUITE_MANIFEST_FORMAT = "aviy-evaluation-suite-manifest-v1"
SUITE_MANIFEST_VERSION = 1
MANIFEST_STATUSES = frozenset(
    {"draft", "review_required", "HOLD", "eligible_for_external_review"}
)
_EXTERNAL_REVIEW_STATES = frozenset({"not_started", "pending", "HOLD"})
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_UTC = re.compile(r"^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}(?:\\.\\d+)?Z$")
_REQUIRED_FIELDS = frozenset(
    {
        "format", "version", "suite_id", "revision", "status", "language",
        "tasks", "cases", "measurement_contracts", "sampling_plan",
        "contamination_review", "rights_review", "provenance_review",
        "authorship_review", "privacy_review", "created_at",
        "operator_metadata", "manifest_sha256",
    }
)
_FORBIDDEN_KEYS = frozenset(
    {
        "prompt", "prompts", "answer", "answers", "expected", "expected_answer",
        "hidden_test", "hidden_tests", "reviewer_identity", "reviewer_name",
        "secret", "private_evidence", "raw_record", "source_record",
    }
)


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _identifier(value: object, field: str) -> str:
    result = _text(value, field)
    if _ID.fullmatch(result) is None:
        raise ValueError(f"{field} must be a stable identifier")
    return result


def _timestamp(value: object, field: str) -> datetime:
    result = _text(value, field)
    if _UTC.fullmatch(result) is None:
        raise ValueError(f"{field} must be a UTC RFC 3339 timestamp ending in Z")
    try:
        return datetime.fromisoformat(result)
    except ValueError as exc:
        raise ValueError(f"{field} is not a valid UTC timestamp") from exc


def _object(value: object, fields: frozenset[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    canonical_json(value)
    if set(value) != fields:
        missing = sorted(fields - set(value))
        unknown = sorted(set(value) - fields)
        raise ValueError(f"{name} schema is invalid (missing={missing}, unknown={unknown})")
    return value


def _check_private_keys(value: object, field: str = "manifest") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and key.casefold() in _FORBIDDEN_KEYS:
                raise ValueError(f"{field} must not embed protected content field: {key}")
            _check_private_keys(item, f"{field}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_private_keys(item, f"{field}[{index}]")


def _fingerprint(document: dict[str, Any]) -> str:
    payload = {key: value for key, value in document.items() if key != "manifest_sha256"}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def compute_manifest_sha256(manifest: dict[str, Any]) -> str:
    if not isinstance(manifest, dict):
        raise TypeError("Manifest must be an object")
    return _fingerprint(manifest)


def _validate_external_review(value: object, field: str) -> None:
    item = _object(value, frozenset({"reference", "status"}), field)
    _text(item["reference"], f"{field}.reference")
    if item["status"] not in _EXTERNAL_REVIEW_STATES:
        raise ValueError(f"{field}.status must be not_started, pending, or HOLD")


def _validate_sampling_plan(value: object) -> None:
    item = _object(
        value,
        frozenset(
            {"sampling_frame", "strata", "inclusion_criteria", "exclusion_criteria", "rationale"}
        ),
        "sampling_plan",
    )
    for field in ("sampling_frame", "rationale"):
        _text(item[field], f"sampling_plan.{field}")
    for field in ("strata", "inclusion_criteria", "exclusion_criteria"):
        entries = item[field]
        if not isinstance(entries, list) or any(
            not isinstance(entry, str) or not entry.strip() for entry in entries
        ):
            raise ValueError(f"sampling_plan.{field} must be a list of non-empty strings")


def _validate_operator_metadata(value: object) -> None:
    item = _object(
        value, frozenset({"operator_ref", "environment"}), "operator_metadata"
    )
    _text(item["operator_ref"], "operator_metadata.operator_ref")
    _text(item["environment"], "operator_metadata.environment")


def _validate_task_entries(
    entries: object, blueprints: dict[tuple[str, int], dict[str, Any]]
) -> None:
    if not isinstance(entries, list) or not entries:
        raise ValueError("tasks must be a non-empty ordered list")
    seen: set[tuple[str, int]] = set()
    for index, raw in enumerate(entries):
        item = _object(
            raw,
            frozenset({"task_id", "revision", "dimension", "stratum", "blueprint_sha256"}),
            f"tasks[{index}]",
        )
        task_id = _identifier(item["task_id"], f"tasks[{index}].task_id")
        revision = item["revision"]
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
            raise ValueError(f"tasks[{index}].revision must be a positive integer")
        key = (task_id, revision)
        if key in seen:
            raise ValueError("duplicate task revision in manifest")
        seen.add(key)
        blueprint = blueprints.get(key)
        if blueprint is None:
            raise ValueError("manifest task does not match a supplied task blueprint")
        if blueprint["status"] != "eligible_for_external_review":
            raise ValueError("manifest tasks must be eligible_for_external_review")
        if (
            item["dimension"] != blueprint["dimension"]
            or item["blueprint_sha256"] != blueprint["blueprint_sha256"]
        ):
            raise ValueError("manifest task dimension or blueprint fingerprint mismatch")
        _text(item["stratum"], f"tasks[{index}].stratum")


def _validate_cases(cases: object, tasks: set[tuple[str, int]]) -> None:
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty ordered list")
    seen: set[str] = set()
    for index, raw in enumerate(cases):
        item = _object(
            raw,
            frozenset(
                {"case_id", "task_id", "task_revision", "dimension", "stratum", "content_sha256"}
            ),
            f"cases[{index}]",
        )
        case_id = _identifier(item["case_id"], f"cases[{index}].case_id")
        if case_id in seen:
            raise ValueError(f"duplicate case_id: {case_id}")
        seen.add(case_id)
        task_id = _identifier(item["task_id"], f"cases[{index}].task_id")
        revision = item["task_revision"]
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
            raise ValueError(f"cases[{index}].task_revision must be positive")
        if (task_id, revision) not in tasks:
            raise ValueError(f"case {case_id} references a task revision outside the manifest")
        _text(item["dimension"], f"cases[{index}].dimension")
        _text(item["stratum"], f"cases[{index}].stratum")
        digest = item["content_sha256"]
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError(f"cases[{index}].content_sha256 must be a SHA-256 digest")


def _validate_measurement_contracts(
    contracts: object, blueprints: dict[tuple[str, int], dict[str, Any]]
) -> None:
    if not isinstance(contracts, list) or not contracts:
        raise ValueError("measurement_contracts must be a non-empty ordered list")
    seen: set[tuple[str, int]] = set()
    for index, raw in enumerate(contracts):
        item = _object(
            raw,
            frozenset(
                {
                    "task_id", "task_revision", "kind", "contract_id",
                    "contract_version", "contract_sha256",
                }
            ),
            f"measurement_contracts[{index}]",
        )
        task_id = _identifier(item["task_id"], f"measurement_contracts[{index}].task_id")
        revision = item["task_revision"]
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
            raise ValueError("measurement contract task_revision must be positive")
        key = (task_id, revision)
        if key in seen or key not in blueprints:
            raise ValueError("measurement contract task is duplicated or absent")
        seen.add(key)
        blueprint = blueprints[key]
        scoring = blueprint["scoring_contract"]
        kind = item["kind"]
        if kind != scoring["kind"]:
            raise ValueError("measurement contract kind does not match task blueprint")
        _identifier(item["contract_id"], "contract_id")
        _text(item["contract_version"], "contract_version")
        digest = item["contract_sha256"]
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError("contract_sha256 must be a SHA-256 digest")
        if kind == "deterministic":
            scorer = get_scorer_contract(
                scoring["scorer_id"],
                scoring["scorer_version"],
                unit=scoring["unit"],
                absolute_tolerance=scoring["absolute_tolerance"],
            )
            if (
                item["contract_id"] != scorer.scorer_id
                or item["contract_version"] != scorer.version
                or digest != scorer.implementation_sha256
            ):
                raise ValueError("deterministic scorer contract identity mismatch")
        elif kind == "human_rubric":
            if item["contract_id"] != scoring["rubric_ref"]:
                raise ValueError("human rubric reference mismatch")
        else:
            raise ValueError("unsupported measurement contract kind")
    if seen != set(blueprints):
        raise ValueError("every manifest task requires exactly one measurement contract")


def validate_suite_manifest(
    manifest: dict[str, Any],
    task_blueprints: list[dict[str, Any]],
) -> None:
    """Validate a manifest against the exact supplied blueprint revisions."""
    if not isinstance(manifest, dict):
        raise TypeError("Manifest must be an object")
    canonical_json(manifest)
    _check_private_keys(manifest)
    if set(manifest) != _REQUIRED_FIELDS:
        missing = sorted(_REQUIRED_FIELDS - set(manifest))
        unknown = sorted(set(manifest) - _REQUIRED_FIELDS)
        raise ValueError(f"Manifest schema is invalid (missing={missing}, unknown={unknown})")
    if manifest["format"] != SUITE_MANIFEST_FORMAT:
        raise ValueError("Unsupported suite manifest format")
    version = manifest["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != SUITE_MANIFEST_VERSION:
        raise ValueError("Unsupported suite manifest version")
    _identifier(manifest["suite_id"], "suite_id")
    revision = manifest["revision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise ValueError("revision must be a positive integer")
    if manifest["status"] not in MANIFEST_STATUSES:
        raise ValueError("Unsupported suite manifest status")
    if manifest["language"] != "en":
        raise ValueError("Only English suite manifests are supported")
    if not isinstance(task_blueprints, list) or not task_blueprints:
        raise ValueError("task_blueprints must be a non-empty list")
    blueprint_map: dict[tuple[str, int], dict[str, Any]] = {}
    for blueprint in task_blueprints:
        validate_task_blueprint(blueprint)
        key = (blueprint["task_id"], blueprint["revision"])
        if key in blueprint_map:
            raise ValueError("duplicate supplied task blueprint revision")
        blueprint_map[key] = blueprint
    _validate_task_entries(manifest["tasks"], blueprint_map)
    task_keys = {
        (item["task_id"], item["revision"]) for item in manifest["tasks"]
    }
    _validate_cases(manifest["cases"], task_keys)
    _validate_measurement_contracts(manifest["measurement_contracts"], blueprint_map)
    _validate_sampling_plan(manifest["sampling_plan"])
    for field in (
        "contamination_review", "rights_review", "provenance_review",
        "authorship_review", "privacy_review",
    ):
        _validate_external_review(manifest[field], field)
    _validate_operator_metadata(manifest["operator_metadata"])
    _timestamp(manifest["created_at"], "created_at")
    digest = manifest["manifest_sha256"]
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")
    if digest != compute_manifest_sha256(manifest):
        raise ValueError("Suite manifest fingerprint mismatch")


def create_suite_manifest(
    fields: dict[str, Any],
    task_blueprints: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create and validate a manifest; caller-supplied hashes are rejected."""
    if not isinstance(fields, dict):
        raise TypeError("Manifest fields must be an object")
    if "manifest_sha256" in fields:
        raise ValueError("Do not supply manifest_sha256 when creating a manifest")
    manifest = dict(fields)
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    validate_suite_manifest(manifest, task_blueprints)
    return manifest
