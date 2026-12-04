"""Pure, fail-closed rubric, reviewer, and adjudication contracts.

These validators establish structural integrity only. External identity, role,
rights, privacy, and review evidence must be verified by operator-controlled
systems; references and fingerprints are not authentication or approval.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime
from typing import Any

from aviy.evaluation.task_blueprint import canonical_json

RUBRIC_FORMAT = "aviy-evaluation-rubric-v1"
REVIEW_PROTOCOL_FORMAT = "aviy-evaluation-review-protocol-v1"
REVIEW_RECORD_FORMAT = "aviy-evaluation-review-record-v1"
ADJUDICATION_FORMAT = "aviy-evaluation-adjudication-v1"
_VERSION = 1
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _id(value: object, field: str) -> str:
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
        raise ValueError(f"{field} is not a valid timestamp") from exc


def _object(value: object, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    canonical_json(value)
    if set(value) != fields:
        raise ValueError(
            f"{name} schema is invalid (missing={sorted(fields - set(value))}, "
            f"unknown={sorted(set(value) - fields)})"
        )
    return value


def _fingerprint(document: dict[str, Any], field: str) -> str:
    payload = {key: value for key, value in document.items() if key != field}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _validate_fingerprint(document: dict[str, Any], field: str) -> None:
    declared = document[field]
    if not isinstance(declared, str) or _SHA256.fullmatch(declared) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    if declared != _fingerprint(document, field):
        raise ValueError(f"{field} fingerprint mismatch")


def create_rubric(fields: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(fields, dict):
        raise TypeError("Rubric fields must be an object")
    if "rubric_sha256" in fields:
        raise ValueError("Do not supply rubric_sha256 when creating a rubric")
    rubric = dict(fields)
    rubric["rubric_sha256"] = _fingerprint(rubric, "rubric_sha256")
    validate_rubric(rubric)
    return rubric


def validate_rubric(rubric: dict[str, Any]) -> None:
    fields = {
        "format", "version", "rubric_id", "revision", "status", "scoring_mode",
        "weight_tolerance", "criteria", "created_at", "updated_at", "rubric_sha256",
    }
    _object(rubric, fields, "rubric")
    if rubric["format"] != RUBRIC_FORMAT or rubric["version"] != _VERSION:
        raise ValueError("Unsupported rubric format or version")
    _id(rubric["rubric_id"], "rubric_id")
    revision = rubric["revision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise ValueError("rubric revision must be a positive integer")
    if rubric["status"] not in {"draft", "review_required", "HOLD",
                                "eligible_for_external_review"}:
        raise ValueError("Unsupported rubric status")
    mode = rubric["scoring_mode"]
    if mode not in {"weighted", "unweighted"}:
        raise ValueError("scoring_mode must be weighted or unweighted")
    tolerance = rubric["weight_tolerance"]
    if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance) or tolerance < 0 or tolerance > 0.01):
        raise ValueError("weight_tolerance must be finite and between 0 and 0.01")
    criteria = rubric["criteria"]
    if not isinstance(criteria, list) or not criteria:
        raise ValueError("rubric criteria must be a non-empty list")
    ids: set[str] = set()
    weights: list[float] = []
    for index, raw in enumerate(criteria):
        item = _object(raw, {
            "criterion_id", "name", "construct", "weight", "scale_min",
            "scale_max", "anchors", "critical_failure", "evidence_required",
            "not_applicable_policy",
        }, f"criteria[{index}]")
        criterion_id = _id(item["criterion_id"], "criterion_id")
        if criterion_id in ids:
            raise ValueError("rubric criterion IDs must be unique")
        ids.add(criterion_id)
        _text(item["name"], "criterion name")
        _text(item["construct"], "criterion construct")
        minimum, maximum = item["scale_min"], item["scale_max"]
        if (isinstance(minimum, bool) or not isinstance(minimum, int)
                or isinstance(maximum, bool) or not isinstance(maximum, int)
                or minimum > maximum or maximum - minimum > 20):
            raise ValueError(
                "criterion scale must be an integer range of at most 21 points"
            )
        anchors = item["anchors"]
        if not isinstance(anchors, list):
            raise TypeError("criterion anchors must be a list")
        anchor_scores: list[int] = []
        for anchor in anchors:
            anchor = _object(anchor, {"score", "description"}, "criterion anchor")
            score = anchor["score"]
            if isinstance(score, bool) or not isinstance(score, int):
                raise ValueError("anchor score must be an integer")
            _text(anchor["description"], "anchor description")
            anchor_scores.append(score)
        if anchor_scores != list(range(minimum, maximum + 1)):
            raise ValueError(
                "anchors must define every permitted score in ascending order"
            )
        if not isinstance(item["critical_failure"], bool):
            raise TypeError("critical_failure must be a boolean")
        if not isinstance(item["evidence_required"], bool):
            raise TypeError("evidence_required must be a boolean")
        policy = _object(item["not_applicable_policy"], {"allowed", "reporting"},
                         "not_applicable_policy")
        if not isinstance(policy["allowed"], bool):
            raise TypeError("not_applicable_policy.allowed must be a boolean")
        if policy["allowed"]:
            _text(policy["reporting"], "not_applicable_policy.reporting")
        elif policy["reporting"] != "not_permitted":
            raise ValueError("disallowed N/A policy must say not_permitted")
        weight = item["weight"]
        if mode == "weighted":
            if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                    or not math.isfinite(weight) or weight < 0):
                raise ValueError(
                    "weighted rubric criteria require finite non-negative weights"
                )
            weights.append(float(weight))
        elif weight is not None:
            raise ValueError("unweighted rubric criteria must use null weights")
    if mode == "weighted" and abs(sum(weights) - 1.0) > tolerance:
        raise ValueError("weighted rubric criterion weights must sum to 1.0")
    created = _timestamp(rubric["created_at"], "created_at")
    updated = _timestamp(rubric["updated_at"], "updated_at")
    if updated < created:
        raise ValueError("updated_at cannot precede created_at")
    _validate_fingerprint(rubric, "rubric_sha256")


def create_review_protocol(fields: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(fields, dict):
        raise TypeError("Review protocol fields must be an object")
    if "protocol_sha256" in fields:
        raise ValueError("Do not supply protocol_sha256 when creating a protocol")
    protocol = dict(fields)
    protocol["protocol_sha256"] = _fingerprint(protocol, "protocol_sha256")
    validate_review_protocol(protocol)
    return protocol


def validate_review_protocol(protocol: dict[str, Any]) -> None:
    fields = {
        "format", "version", "protocol_id", "revision", "minimum_independent_reviewers",
        "assignment_seed", "disagreement_rule", "adjudicator_scope_ref",
        "agreement_statistic", "agreement_assumptions", "missing_rating_policy",
        "blind_break_policy", "created_at", "updated_at", "protocol_sha256",
    }
    _object(protocol, fields, "review protocol")
    if protocol["format"] != REVIEW_PROTOCOL_FORMAT or protocol["version"] != _VERSION:
        raise ValueError("Unsupported review protocol format or version")
    _id(protocol["protocol_id"], "protocol_id")
    revision = protocol["revision"]
    minimum = protocol["minimum_independent_reviewers"]
    seed = protocol["assignment_seed"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise ValueError("protocol revision must be positive")
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 2:
        raise ValueError("at least two independent reviewers are required")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("assignment_seed must be a non-negative integer")
    for field in (
        "disagreement_rule", "agreement_statistic", "agreement_assumptions",
        "missing_rating_policy", "blind_break_policy", "adjudicator_scope_ref",
    ):
        _text(protocol[field], field)
    if protocol["missing_rating_policy"] not in {
        "retain_missing_and_report", "hold_case", "predeclared_exclusion"
    }:
        raise ValueError("Unsupported missing-rating policy")
    created = _timestamp(protocol["created_at"], "created_at")
    updated = _timestamp(protocol["updated_at"], "updated_at")
    if updated < created:
        raise ValueError("updated_at cannot precede created_at")
    _validate_fingerprint(protocol, "protocol_sha256")


def create_review_record(
    fields: dict[str, Any], rubric: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(fields, dict):
        raise TypeError("Review record fields must be an object")
    if "record_sha256" in fields:
        raise ValueError("Do not supply record_sha256 when creating a review record")
    record = dict(fields)
    record["record_sha256"] = _fingerprint(record, "record_sha256")
    validate_review_record(record, rubric)
    return record


def validate_review_record(record: dict[str, Any], rubric: dict[str, Any]) -> None:
    validate_rubric(rubric)
    fields = {
        "format", "version", "record_id", "task_id", "task_revision", "case_id",
        "rubric_id", "rubric_revision", "reviewer_pseudonym_ref",
        "reviewer_identity_evidence_ref", "reviewer_scope_ref", "assigned_at",
        "completed_at", "blind_status", "blind_break_event_ref",
        "criterion_ratings", "conflict_status", "conflict_evidence_ref",
        "completion_state", "record_sha256",
    }
    _object(record, fields, "review record")
    if record["format"] != REVIEW_RECORD_FORMAT or record["version"] != _VERSION:
        raise ValueError("Unsupported review record format or version")
    for field in ("record_id", "task_id", "case_id", "rubric_id"):
        _id(record[field], field)
    for field in ("task_revision", "rubric_revision"):
        value = record[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{field} must be a positive integer")
    if (
        record["rubric_id"] != rubric["rubric_id"]
        or record["rubric_revision"] != rubric["revision"]
    ):
        raise ValueError("review record rubric identity does not match supplied rubric")
    for field in ("reviewer_pseudonym_ref", "reviewer_identity_evidence_ref",
                  "reviewer_scope_ref"):
        _text(record[field], field)
    assigned = _timestamp(record["assigned_at"], "assigned_at")
    completed = _timestamp(record["completed_at"], "completed_at")
    if completed < assigned:
        raise ValueError("completed_at cannot precede assigned_at")
    blind = record["blind_status"]
    if blind not in {"blinded", "unblinded", "broken"}:
        raise ValueError("Unsupported blind status")
    if blind == "broken":
        _text(record["blind_break_event_ref"], "blind_break_event_ref")
    elif record["blind_break_event_ref"] is not None:
        raise ValueError("blind_break_event_ref is only valid when blinding was broken")
    conflict = record["conflict_status"]
    if conflict not in {"declared_clear", "conflict_declared", "unresolved"}:
        raise ValueError("Unsupported conflict status")
    if conflict == "declared_clear" and record["conflict_evidence_ref"] is not None:
        raise ValueError(
            "clear conflict status must not carry a conflict evidence reference"
        )
    if conflict != "declared_clear":
        _text(record["conflict_evidence_ref"], "conflict_evidence_ref")
    state = record["completion_state"]
    if state not in {"complete", "abstain", "invalid"}:
        raise ValueError("Unsupported review completion state")
    ratings = record["criterion_ratings"]
    if not isinstance(ratings, list):
        raise TypeError("criterion_ratings must be a list")
    rubric_criteria = {item["criterion_id"]: item for item in rubric["criteria"]}
    seen: set[str] = set()
    for rating in ratings:
        rating = _object(rating, {"criterion_id", "score", "not_applicable",
                                  "evidence_ref"}, "criterion rating")
        criterion_id = _id(rating["criterion_id"], "rating criterion_id")
        if criterion_id not in rubric_criteria or criterion_id in seen:
            raise ValueError("rating criterion is unknown or duplicated")
        seen.add(criterion_id)
        criterion = rubric_criteria[criterion_id]
        score, not_applicable = rating["score"], rating["not_applicable"]
        if not isinstance(not_applicable, bool):
            raise TypeError("not_applicable must be a boolean")
        if not_applicable:
            if score is not None or not criterion["not_applicable_policy"]["allowed"]:
                raise ValueError("N/A rating is not permitted by the rubric")
        elif (isinstance(score, bool) or not isinstance(score, int)
              or score < criterion["scale_min"] or score > criterion["scale_max"]):
            raise ValueError("criterion score is outside the rubric scale")
        _text(rating["evidence_ref"], "rating evidence_ref")
    if state == "complete" and seen != set(rubric_criteria):
        raise ValueError("complete review must rate every rubric criterion")
    if state != "complete" and ratings:
        raise ValueError("abstain or invalid review must not contain criterion ratings")
    _validate_fingerprint(record, "record_sha256")


def create_adjudication(
    fields: dict[str, Any], rubric: dict[str, Any] | None = None
) -> dict[str, Any]:
    if not isinstance(fields, dict):
        raise TypeError("Adjudication fields must be an object")
    if "adjudication_sha256" in fields:
        raise ValueError("Do not supply adjudication_sha256 when creating adjudication")
    result = dict(fields)
    result["adjudication_sha256"] = _fingerprint(result, "adjudication_sha256")
    validate_adjudication(result, rubric)
    return result


def validate_adjudication(
    adjudication: dict[str, Any], rubric: dict[str, Any] | None = None
) -> None:
    fields = {
        "format", "version", "adjudication_id", "task_id", "task_revision", "case_id",
        "rubric_id", "rubric_revision", "independent_review_refs",
        "task_author_pseudonym_ref", "adjudicator_pseudonym_ref",
        "adjudicator_identity_evidence_ref", "adjudicator_scope_ref",
        "rationale_ref", "resolution",
        "adjudicated_ratings", "created_at", "adjudication_sha256",
    }
    _object(adjudication, fields, "adjudication")
    if (
        adjudication["format"] != ADJUDICATION_FORMAT
        or adjudication["version"] != _VERSION
    ):
        raise ValueError("Unsupported adjudication format or version")
    for field in ("adjudication_id", "task_id", "case_id", "rubric_id"):
        _id(adjudication[field], field)
    for field in ("task_revision", "rubric_revision"):
        value = adjudication[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{field} must be a positive integer")
    reviews = adjudication["independent_review_refs"]
    if (not isinstance(reviews, list) or len(reviews) < 2
            or any(not isinstance(ref, str) or not ref.strip() for ref in reviews)
            or len(set(reviews)) != len(reviews)):
        raise ValueError(
            "adjudication requires at least two unique independent review references"
        )
    for field in ("task_author_pseudonym_ref", "adjudicator_pseudonym_ref",
                  "adjudicator_identity_evidence_ref", "adjudicator_scope_ref",
                  "rationale_ref"):
        _text(adjudication[field], field)
    if (
        adjudication["task_author_pseudonym_ref"]
        == adjudication["adjudicator_pseudonym_ref"]
    ):
        raise ValueError("task author cannot adjudicate their own disputed task")
    resolution = adjudication["resolution"]
    if resolution not in {"resolved", "unresolved", "returned_to_hold"}:
        raise ValueError("Unsupported adjudication resolution")
    ratings = adjudication["adjudicated_ratings"]
    if not isinstance(ratings, list):
        raise TypeError("adjudicated_ratings must be a list")
    if resolution == "resolved" and not ratings:
        raise ValueError("resolved adjudication requires adjudicated ratings")
    if resolution != "resolved" and ratings:
        raise ValueError(
            "unresolved or HOLD adjudication must not contain final ratings"
        )
    seen: set[str] = set()
    for rating in ratings:
        rating = _object(rating, {"criterion_id", "score"}, "adjudicated rating")
        criterion_id = _id(rating["criterion_id"], "criterion_id")
        if criterion_id in seen:
            raise ValueError("adjudicated criterion IDs must be unique")
        seen.add(criterion_id)
        score = rating["score"]
        if isinstance(score, bool) or not isinstance(score, int):
            raise ValueError("adjudicated score must be an integer")
    if rubric is not None:
        validate_rubric(rubric)
        if (adjudication["rubric_id"] != rubric["rubric_id"]
                or adjudication["rubric_revision"] != rubric["revision"]):
            raise ValueError(
                "adjudication rubric identity does not match supplied rubric"
            )
        rubric_criteria = {item["criterion_id"]: item for item in rubric["criteria"]}
        if resolution == "resolved" and seen != set(rubric_criteria):
            raise ValueError("resolved adjudication must rate every rubric criterion")
        for rating in ratings:
            criterion = rubric_criteria.get(rating["criterion_id"])
            if criterion is None:
                raise ValueError("adjudicated criterion is not present in the rubric")
            if not criterion["scale_min"] <= rating["score"] <= criterion["scale_max"]:
                raise ValueError("adjudicated score is outside the rubric scale")
    _timestamp(adjudication["created_at"], "created_at")
    _validate_fingerprint(adjudication, "adjudication_sha256")
