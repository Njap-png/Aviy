"""Deterministic, fail-closed policy screening for autonomous ingestion.

This layer can automate technical eligibility checks against administrator-
configured trust boundaries. It is not a legal opinion, privacy clearance,
source registration, record approval, or training authorization.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

from aviy.corpus_governance.engine import (
    REQUIRED_RIGHTS_EVIDENCE_GATES,
    content_hash,
    privacy_issues,
)


@dataclass(frozen=True)
class AutonomousIngestionPolicy:
    """Immutable trust boundary supplied by an administrator."""

    policy_id: str
    version: str
    allowed_source_ids: tuple[str, ...]
    allowed_public_domain_jurisdictions: tuple[str, ...]
    required_language: str = "en"
    minimum_characters: int = 80
    maximum_characters: int = 100_000

    def __post_init__(self) -> None:
        if not self.policy_id.strip() or not self.version.strip():
            raise ValueError("Policy identity and version are required.")
        if not self.allowed_source_ids:
            raise ValueError("At least one administrator-approved source is required.")
        if len(set(self.allowed_source_ids)) != len(self.allowed_source_ids):
            raise ValueError("Policy source IDs must be unique.")
        if any(not item.strip() for item in self.allowed_source_ids):
            raise ValueError("Policy source IDs cannot be blank.")
        if not self.allowed_public_domain_jurisdictions:
            raise ValueError("At least one permitted jurisdiction is required.")
        if self.minimum_characters < 1 or self.maximum_characters < self.minimum_characters:
            raise ValueError("Policy text length bounds are invalid.")
        if self.required_language != "en":
            raise ValueError("Current Aviy autonomous ingestion policy is English-only.")

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            asdict(self), sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ScreeningDecision:
    """Non-authoritative technical screening result."""

    decision: str
    policy_id: str
    policy_version: str
    policy_fingerprint: str
    source_id: str
    record_id: str
    reasons: tuple[str, ...]
    legal_clearance_granted: bool = False
    privacy_clearance_granted: bool = False
    record_approval_granted: bool = False
    training_authorized: bool = False


def _verified_evidence(source: dict[str, Any], gate: str) -> bool:
    evidence = source.get("public_domain_evidence")
    item = evidence.get(gate) if isinstance(evidence, dict) else None
    if not isinstance(item, dict) or item.get("status") != "verified":
        return False
    if any(
        not isinstance(item.get(field), str) or not item[field].strip()
        for field in ("evidence_reference", "reviewer", "reviewed_at")
    ):
        return False
    try:
        timestamp = datetime.fromisoformat(item["reviewed_at"])
    except ValueError:
        return False
    return timestamp.tzinfo is not None and timestamp.utcoffset() is not None


def _reviewer_is_independent(source: dict[str, Any], gate: str) -> bool:
    evidence = source.get("public_domain_evidence")
    item = evidence.get(gate) if isinstance(evidence, dict) else None
    reviewer = item.get("reviewer") if isinstance(item, dict) else None
    approver = source.get("reviewer")
    return (
        isinstance(reviewer, str)
        and bool(reviewer.strip())
        and isinstance(approver, str)
        and bool(approver.strip())
        and reviewer.strip().casefold() != approver.strip().casefold()
    )


def _valid_public_uri(value: object) -> bool:
    if not isinstance(value, str) or not value or value != value.strip():
        return False
    try:
        parsed = urlsplit(value)
        return (
            parsed.scheme == "https"
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and not parsed.fragment
        )
    except ValueError:
        return False


def screen_candidate(
    candidate: dict[str, Any],
    source: dict[str, Any] | None,
    policy: AutonomousIngestionPolicy,
) -> ScreeningDecision:
    """Screen one record without creating any approval or authorization.

    Unknown, malformed, conflicting, or incomplete evidence always quarantines.
    Passing means only that the record may proceed to the separate governance
    workflow, where legal, privacy, and training gates remain authoritative.
    """
    if not isinstance(candidate, dict):
        raise TypeError("candidate must be a JSON object.")
    if not isinstance(policy, AutonomousIngestionPolicy):
        raise TypeError("policy must be AutonomousIngestionPolicy.")

    source_id = candidate.get("source_id")
    record_id = candidate.get("record_id")
    source_id = source_id if isinstance(source_id, str) else ""
    record_id = record_id if isinstance(record_id, str) else ""
    reasons: list[str] = []

    if not record_id.strip():
        reasons.append("missing_record_id")
    if source is None or not isinstance(source, dict):
        reasons.append("source_not_registered")
    else:
        if source_id not in policy.allowed_source_ids:
            reasons.append("source_not_in_administrator_allowlist")
        if source.get("source_id") != source_id:
            reasons.append("source_identity_mismatch")
        if source.get("approval_status") != "approved":
            reasons.append("source_approval_missing")
        if source.get("license_status") != "approved":
            reasons.append("license_approval_missing")
        if source.get("training_allowed") is not True:
            reasons.append("source_training_not_allowed")
        if str(source.get("license_id", "")).casefold() != "public-domain":
            reasons.append("not_public_domain")
        if source.get("public_domain_status") != "verified":
            reasons.append("public_domain_status_unverified")
        jurisdiction = source.get("public_domain_jurisdiction")
        if jurisdiction not in policy.allowed_public_domain_jurisdictions:
            reasons.append("jurisdiction_not_in_policy")
        if not isinstance(source.get("public_domain_basis"), str) or not source["public_domain_basis"].strip():
            reasons.append("public_domain_basis_missing")
        for gate in REQUIRED_RIGHTS_EVIDENCE_GATES:
            item = source.get("rights_evidence")
            evidence_item = item.get(gate) if isinstance(item, dict) else None
            if (
                not isinstance(evidence_item, dict)
                or evidence_item.get("status") != "verified"
                or any(
                    not isinstance(evidence_item.get(field), str)
                    or not evidence_item[field].strip()
                    for field in ("evidence_reference", "reviewer", "reviewed_at")
                )
            ):
                reasons.append("rights_evidence_incomplete:" + gate)
        for gate in ("underlying_content_rights", "jurisdiction_legal_basis", "collection_scope"):
            if not _verified_evidence(source, gate):
                reasons.append("public_domain_evidence_incomplete:" + gate)
        if any(
            not _reviewer_is_independent(source, gate)
            for gate in (
                "underlying_content_rights",
                "jurisdiction_legal_basis",
                "collection_scope",
            )
        ):
            reasons.append("public_domain_reviewer_not_independent")

    text = candidate.get("text")
    if not isinstance(text, str) or not text.strip():
        reasons.append("empty_or_invalid_text")
    else:
        if len(text) < policy.minimum_characters:
            reasons.append("text_below_minimum_length")
        if len(text) > policy.maximum_characters:
            reasons.append("text_exceeds_maximum_length")
        if candidate.get("language") != policy.required_language:
            reasons.append("language_not_allowed")
        if privacy_issues(text):
            reasons.append("privacy_screen_flag")
        supplied_hash = candidate.get("content_sha256")
        if supplied_hash != content_hash(text):
            reasons.append("content_hash_mismatch")

    if source is not None and isinstance(source, dict):
        if candidate.get("source_uri") != source.get("source_uri"):
            reasons.append("source_uri_mismatch")
        if candidate.get("source_revision") != source.get("revision"):
            reasons.append("source_revision_mismatch")
        if candidate.get("license_id") != source.get("license_id"):
            reasons.append("license_id_mismatch")
        if not _valid_public_uri(candidate.get("source_uri")):
            reasons.append("source_uri_not_https")

    unique_reasons = tuple(dict.fromkeys(reasons))
    return ScreeningDecision(
        decision="QUARANTINE" if unique_reasons else "PASS_TECHNICAL_SCREENING",
        policy_id=policy.policy_id,
        policy_version=policy.version,
        policy_fingerprint=policy.fingerprint,
        source_id=source_id,
        record_id=record_id,
        reasons=unique_reasons,
    )
