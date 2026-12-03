"""Record-level rights evidence bound to candidate and source fingerprints.

This module records evidence for human review only. It never approves corpus
records, verifies legal conclusions, authorizes training, or starts jobs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from aviy.data_ingestion.review_service import (
    CANDIDATE_FILES,
    _canonical_json,
    _load_package,
    _normalize_id,
    _read_events,
    _sha256_bytes,
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MAX_EVIDENCE_ITEM_BYTES = 5 * 1024 * 1024
_MAX_EVIDENCE_TOTAL_BYTES = 20 * 1024 * 1024
_MAX_EVIDENCE_ITEMS = 16
_RIGHTS_DECISIONS = {"APPROVE_SCOPE", "HOLD", "REJECT", "CONFLICT"}
_RIGHTS_BASES = {"PUBLIC_DOMAIN_CLAIM", "OPEN_LICENSE_CLAIM"}
_TRAINING_STAGES = {"tokenizer_training", "base_pretraining", "supervised_finetuning"}
_FALSE_AUTHORITY_FIELDS = (
    "formal_record_approval_performed",
    "legal_rights_independently_verified",
    "tokenizer_training_authorized",
    "pretraining_authorized",
    "training_started",
)


class RecordRightsError(ValueError):
    """Invalid or incomplete record-level rights evidence."""


def _valid_evidence_uri(value: object) -> bool:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        return False
    try:
        parsed = urlsplit(value)
        return (
            parsed.scheme == "https"
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and parsed.fragment == ""
            and parsed.port in (None, 443)
        )
    except ValueError:
        return False


def _is_english_record(record: dict[str, Any]) -> bool:
    language = record.get("language")
    if not isinstance(language, str):
        return False
    normalized = language.strip().casefold().replace("_", "-")
    return (
        normalized in {"en", "eng", "english"}
        or normalized.startswith("en-")
    )


def _candidate_map(
    candidates: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for filename in CANDIDATE_FILES[:2]:
        for record in candidates[filename]:
            record_id = record.get("record_id")
            if not isinstance(record_id, str) or not record_id.strip():
                raise RecordRightsError("Candidate record has no stable ID.")
            if record_id in result:
                raise RecordRightsError("Candidate record IDs are not unique.")
            result[record_id] = record
    return result


def _source_context(
    report: dict[str, Any], record: dict[str, Any]
) -> dict[str, str]:
    provenance = report.get("url_retrieval_provenance")
    if not isinstance(provenance, dict):
        raise RecordRightsError(
            "Record rights review requires M7 source-registry retrieval provenance."
        )
    if provenance.get("rights_review_decision") != "APPROVE_SCOPE":
        raise RecordRightsError(
            "Source-level rights scope must be approved before record review."
        )
    rights_basis = provenance.get("rights_review_basis")
    source_pd_state = provenance.get("public_domain_status")
    source_legal_verification = provenance.get("legal_rights_independently_verified")
    source_pd_state_is_valid = (
        source_pd_state == "UNVERIFIED" and source_legal_verification is False
    ) or (
        source_pd_state == "VERIFIED"
        and source_legal_verification is True
        and rights_basis == "PUBLIC_DOMAIN_CLAIM"
    )
    if provenance.get("rights_review_human_only") is not True or not source_pd_state_is_valid:
        raise RecordRightsError("Source provenance contains an invalid rights authority state.")
    metadata_fingerprint = provenance.get("source_registry_metadata_fingerprint")
    record_fingerprint = provenance.get("source_registry_record_fingerprint")
    if not isinstance(metadata_fingerprint, str) or not _SHA256.fullmatch(metadata_fingerprint):
        raise RecordRightsError("Source metadata fingerprint is missing or invalid.")
    if not isinstance(record_fingerprint, str) or not _SHA256.fullmatch(record_fingerprint):
        raise RecordRightsError("Source registry record fingerprint is missing or invalid.")
    source_id = report.get("source_id")
    source_uri = report.get("source_uri")
    revision = report.get("source_revision")
    license_id = report.get("declared_license_id")
    expected_values = {
        "source_id": source_id,
        "source_uri": source_uri,
        "source_revision": revision,
        "license_id": license_id,
    }
    for field, value in expected_values.items():
        if not isinstance(value, str) or not value.strip():
            raise RecordRightsError(f"Candidate report is missing {field}.")
        if record.get(field) != value:
            raise RecordRightsError(
                f"Candidate record {field} differs from its source report."
            )
    expected: dict[str, str] = {
        field: str(value) for field, value in expected_values.items()
    }
    if not isinstance(rights_basis, str) or rights_basis not in _RIGHTS_BASES:
        raise RecordRightsError("Source registry rights basis is not eligible.")
    return {
        **expected,
        "rights_basis": rights_basis,
        "source_registry_metadata_fingerprint": metadata_fingerprint,
        "source_registry_record_fingerprint": record_fingerprint,
        "source_rights_review_decision": "APPROVE_SCOPE",
    }


def _evidence_root(package: Path) -> Path:
    root = package / "rights_evidence"
    if root.is_symlink():
        raise RecordRightsError("Record rights evidence root cannot be a symlink.")
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _store_evidence(
    package: Path,
    snapshots: dict[str, bytes],
    expected_sha256: dict[str, str],
) -> list[dict[str, Any]]:
    if (
        not isinstance(snapshots, dict)
        or not isinstance(expected_sha256, dict)
        or not snapshots
        or len(snapshots) > _MAX_EVIDENCE_ITEMS
        or set(snapshots) != set(expected_sha256)
    ):
        raise RecordRightsError(
            "Provide 1-16 evidence snapshots with exactly matching expected hashes."
        )
    if any(not _valid_evidence_uri(uri) for uri in snapshots):
        raise RecordRightsError("Evidence keys must be credential-free HTTPS URLs.")
    if any(
        not isinstance(data, bytes)
        or not data
        or len(data) > _MAX_EVIDENCE_ITEM_BYTES
        for data in snapshots.values()
    ):
        raise RecordRightsError("Each evidence snapshot must be 1 byte to 5 MiB.")
    if sum(len(data) for data in snapshots.values()) > _MAX_EVIDENCE_TOTAL_BYTES:
        raise RecordRightsError("Combined rights evidence exceeds 20 MiB.")

    validated: list[tuple[str, bytes, str]] = []
    for uri, data in sorted(snapshots.items()):
        digest = hashlib.sha256(data).hexdigest()
        supplied = expected_sha256.get(uri)
        if not isinstance(supplied, str) or not _SHA256.fullmatch(supplied) or supplied != digest:
            raise RecordRightsError("Rights evidence SHA-256 mismatch.")
        validated.append((uri, data, digest))

    root = _evidence_root(package)
    references: list[dict[str, Any]] = []
    for uri, data, digest in validated:
        parent = root / digest[:2]
        if parent.is_symlink():
            raise RecordRightsError("Rights evidence shard cannot be a symlink.")
        parent.mkdir(parents=True, exist_ok=True)
        target = parent / f"{digest}.evidence"
        if target.is_symlink():
            raise RecordRightsError("Rights evidence snapshot cannot be a symlink.")
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise RecordRightsError("Stored rights evidence failed integrity verification.")
        else:
            temporary: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb", dir=parent, prefix=f".{target.name}.",
                    suffix=".tmp", delete=False,
                ) as stream:
                    temporary = stream.name
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, target)
            finally:
                if temporary and os.path.exists(temporary):
                    os.unlink(temporary)
        references.append({
            "uri": uri,
            "sha256": digest,
            "bytes": len(data),
            "snapshot": str(target.relative_to(package)).replace("\\", "/"),
        })
    return references


def _verify_evidence(package: Path, references: object) -> None:
    if not isinstance(references, list) or not 1 <= len(references) <= _MAX_EVIDENCE_ITEMS:
        raise RecordRightsError("Record rights evidence index is invalid.")
    root = (package / "rights_evidence").resolve()
    if (package / "rights_evidence").is_symlink():
        raise RecordRightsError("Record rights evidence root cannot be a symlink.")
    total = 0
    for item in references:
        if not isinstance(item, dict):
            raise RecordRightsError("Record rights evidence reference is invalid.")
        uri = item.get("uri")
        digest = item.get("sha256")
        size = item.get("bytes")
        relative = item.get("snapshot")
        if (
            not _valid_evidence_uri(uri)
            or not isinstance(digest, str)
            or not _SHA256.fullmatch(digest)
            or type(size) is not int
            or not 1 <= size <= _MAX_EVIDENCE_ITEM_BYTES
            or not isinstance(relative, str)
            or relative != f"rights_evidence/{digest[:2]}/{digest}.evidence"
        ):
            raise RecordRightsError("Record rights evidence metadata is invalid.")
        path = package / relative
        if path.is_symlink() or path.parent.is_symlink():
            raise RecordRightsError("Record rights evidence path cannot contain symlinks.")
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(root)
            content = resolved.read_bytes()
        except (OSError, ValueError) as exc:
            raise RecordRightsError("Record rights evidence snapshot is missing or unsafe.") from exc
        if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
            raise RecordRightsError("Record rights evidence snapshot integrity failure.")
        total += size
    if total > _MAX_EVIDENCE_TOTAL_BYTES:
        raise RecordRightsError("Record rights evidence exceeds its aggregate limit.")


def _read_rights_events(package: Path) -> list[dict[str, Any]]:
    audit_dir = package / "rights_review_audit"
    path = audit_dir / "events.jsonl"
    if audit_dir.is_symlink() or path.is_symlink():
        raise RecordRightsError("Record rights audit paths cannot be symlinks.")
    if not path.exists():
        return []
    required = {
        "schema_version", "event_id", "sequence", "previous_event_sha256",
        "created_at_utc", "ingestion_id", "record_id",
        "candidate_content_sha256", "candidate_report_sha256",
        "source_id", "source_uri", "source_revision", "license_id",
        "source_registry_metadata_fingerprint",
        "source_registry_record_fingerprint", "source_rights_review_decision", "decision",
        "rights_basis", "permitted_uses", "jurisdiction", "underlying_works_scope", "rationale",
        "reviewer", "content_review_event_sha256", "privacy_review_event_sha256",
        "evidence", "authority", "public_domain_status",
        "formal_record_approval_performed", "legal_rights_independently_verified",
        "tokenizer_training_authorized", "pretraining_authorized",
        "training_started", "event_sha256",
    }
    events: list[dict[str, Any]] = []
    previous_hash = ""
    event_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RecordRightsError(f"Invalid rights audit JSON on line {line_number}.") from exc
        if not isinstance(event, dict) or set(event) != required:
            raise RecordRightsError(f"Rights audit schema mismatch on line {line_number}.")
        if event.get("schema_version") != "1.0":
            raise RecordRightsError("Unsupported record rights audit schema.")
        event_id = event.get("event_id")
        try:
            canonical_id = str(uuid.UUID(event_id)) if isinstance(event_id, str) else ""
        except ValueError:
            canonical_id = ""
        if canonical_id != event_id or event_id in event_ids:
            raise RecordRightsError("Invalid or duplicate record rights event ID.")
        if type(event.get("sequence")) is not int or event["sequence"] != len(events) + 1:
            raise RecordRightsError("Record rights audit sequence mismatch.")
        if event.get("previous_event_sha256") != previous_hash:
            raise RecordRightsError("Record rights audit chain mismatch.")
        timestamp = event.get("created_at_utc")
        try:
            parsed = datetime.fromisoformat(timestamp) if isinstance(timestamp, str) else None
        except ValueError:
            parsed = None
        if parsed is None or parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(None):
            raise RecordRightsError("Record rights audit timestamp is invalid.")
        if event.get("ingestion_id") != _normalize_id(str(event.get("ingestion_id", ""))):
            raise RecordRightsError("Record rights audit ingestion identity mismatch.")
        for field in (
            "candidate_content_sha256", "candidate_report_sha256",
            "source_registry_metadata_fingerprint",
            "source_registry_record_fingerprint",
            "content_review_event_sha256", "privacy_review_event_sha256",
        ):
            if not isinstance(event.get(field), str) or not _SHA256.fullmatch(event[field]):
                raise RecordRightsError(f"Invalid rights audit fingerprint: {field}.")
        raw_permitted_uses = event.get("permitted_uses")
        permitted_uses: list[str] | None = None
        if isinstance(raw_permitted_uses, list) and all(
            isinstance(stage, str) for stage in raw_permitted_uses
        ):
            permitted_uses = [
                stage for stage in raw_permitted_uses if isinstance(stage, str)
            ]
        permitted_uses_valid = (
            permitted_uses is not None
            and bool(permitted_uses)
            and all(stage in _TRAINING_STAGES for stage in permitted_uses)
        )
        invalid_fields: list[str] = []
        checks = {
            "record_id": isinstance(event.get("record_id"), str) and bool(event["record_id"].strip()),
            "reviewer": isinstance(event.get("reviewer"), str) and bool(event["reviewer"].strip()),
            "source_rights_review_decision": event.get("source_rights_review_decision") == "APPROVE_SCOPE",
            "decision": event.get("decision") in _RIGHTS_DECISIONS,
            "rights_basis": event.get("rights_basis") in _RIGHTS_BASES,
            "permitted_uses": (
                permitted_uses is not None
                and bool(permitted_uses)
                and all(stage in _TRAINING_STAGES for stage in permitted_uses)
                and permitted_uses == sorted(set(permitted_uses))
            ),
            "base_pretraining_basis": not (
                permitted_uses is not None
                and "base_pretraining" in permitted_uses
                and event.get("rights_basis") != "PUBLIC_DOMAIN_CLAIM"
            ),
            "source_metadata": all(
                isinstance(event.get(field), str) and bool(event[field].strip())
                for field in (
                    "source_id", "source_uri", "source_revision", "license_id",
                    "jurisdiction", "underlying_works_scope", "rationale",
                )
            ),
            "authority": event.get("authority") == "RECORD_RIGHTS_EVIDENCE_ONLY_NOT_TRAINING_APPROVAL",
            "public_domain_status": event.get("public_domain_status") == "UNVERIFIED",
            "authority_flags": all(event.get(field) is False for field in _FALSE_AUTHORITY_FIELDS),
            "event_sha256": (
                isinstance(event.get("event_sha256"), str)
                and bool(_SHA256.fullmatch(event["event_sha256"]))
            ),
        }
        invalid_fields = [name for name, valid in checks.items() if not valid]
        if invalid_fields:
            raise RecordRightsError(
                "Record rights audit event contains invalid or forbidden values: "
                + ", ".join(invalid_fields)
                + "."
            )
        _verify_evidence(package, event.get("evidence"))
        payload = {key: value for key, value in event.items() if key != "event_sha256"}
        if _sha256_bytes(_canonical_json(payload)) != event["event_sha256"]:
            raise RecordRightsError("Record rights audit event hash mismatch.")
        event_ids.add(canonical_id)
        previous_hash = event["event_sha256"]
        events.append(event)
    return events


def record_candidate_rights_review(
    ingestion_id: str,
    record_id: str,
    *,
    decision: str,
    reviewer: str,
    rights_basis: str,
    permitted_uses: list[str],
    jurisdiction: str,
    underlying_works_scope: str,
    rationale: str,
    evidence_snapshots: dict[str, bytes],
    expected_sha256: dict[str, str],
    candidate_root: str | Path = Path("data/candidate_reviews"),
) -> dict[str, Any]:
    """Append record-scoped rights evidence; no approval or training authority is granted."""
    if decision not in _RIGHTS_DECISIONS:
        raise RecordRightsError("Invalid rights decision.")
    if rights_basis not in _RIGHTS_BASES:
        raise RecordRightsError("rights_basis must be PUBLIC_DOMAIN_CLAIM or OPEN_LICENSE_CLAIM.")
    if (
        not isinstance(permitted_uses, list)
        or not permitted_uses
        or any(not isinstance(stage, str) or stage not in _TRAINING_STAGES for stage in permitted_uses)
        or len(permitted_uses) != len(set(permitted_uses))
    ):
        raise RecordRightsError("permitted_uses must be a non-empty unique list of supported training stages.")
    if "base_pretraining" in permitted_uses and rights_basis != "PUBLIC_DOMAIN_CLAIM":
        raise RecordRightsError("Base pretraining use requires a public-domain rights claim.")
    for field, value, maximum in (
        ("reviewer", reviewer, 256),
        ("jurisdiction", jurisdiction, 256),
        ("underlying_works_scope", underlying_works_scope, 4000),
        ("rationale", rationale, 8000),
    ):
        if not isinstance(value, str) or not value.strip() or len(value) > maximum:
            raise RecordRightsError(f"{field} is required and exceeds or violates its limit.")
    if len(rationale.strip()) < 20:
        raise RecordRightsError("Rights rationale must contain at least 20 characters.")

    package, report, candidates = _load_package(ingestion_id, candidate_root)
    records = _candidate_map(candidates)
    target = records.get(record_id)
    if target is None:
        raise RecordRightsError("Record is not in an eligible candidate queue.")
    source = _source_context(report, target)
    if source["rights_basis"] != rights_basis:
        raise RecordRightsError("Record rights basis cannot exceed the source-level reviewed scope.")
    if not isinstance(target.get("candidate_content_sha256"), str) or not _SHA256.fullmatch(target["candidate_content_sha256"]):
        raise RecordRightsError("Candidate content fingerprint is missing or invalid.")

    from aviy.data_ingestion.review_service import _latest_decisions

    review_events = _read_events(package)
    latest = _latest_decisions(review_events)
    content = latest.get(f"{record_id}:content")
    privacy = latest.get(f"{record_id}:privacy")
    if content is None or content.get("decision") != "approve":
        raise RecordRightsError("Current content approval is required before rights review.")
    if privacy is None or privacy.get("decision") != "clear" or privacy.get("sequence", 0) <= content.get("sequence", 0):
        raise RecordRightsError("Current independent privacy clearance is required before rights review.")
    if content.get("reviewer", "").strip().casefold() == reviewer.strip().casefold():
        raise RecordRightsError("Rights reviewer must be independent from the content reviewer.")
    if privacy.get("reviewer", "").strip().casefold() == reviewer.strip().casefold():
        raise RecordRightsError("Rights reviewer must be independent from the privacy reviewer.")

    references = _store_evidence(package, evidence_snapshots, expected_sha256)
    audit_dir = package / "rights_review_audit"
    if audit_dir.is_symlink():
        raise RecordRightsError("Rights audit directory cannot be a symlink.")
    audit_dir.mkdir(parents=True, exist_ok=True)
    path = audit_dir / "events.jsonl"
    lock = audit_dir / "events.jsonl.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError("Record rights audit is locked; inspect the lock before retrying.") from exc
    try:
        os.close(descriptor)
        rights_events = _read_rights_events(package)
        current_report_hash = hashlib.sha256(
            (package / "candidate_preparation_report.json").read_bytes()
        ).hexdigest()
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "event_id": str(uuid.uuid4()),
            "sequence": len(rights_events) + 1,
            "previous_event_sha256": rights_events[-1]["event_sha256"] if rights_events else "",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "ingestion_id": _normalize_id(ingestion_id),
            "record_id": record_id,
            "candidate_content_sha256": target["candidate_content_sha256"],
            "candidate_report_sha256": current_report_hash,
            **source,
            "decision": decision,
            "rights_basis": rights_basis,
            "permitted_uses": sorted(permitted_uses),
            "jurisdiction": jurisdiction.strip(),
            "underlying_works_scope": underlying_works_scope.strip(),
            "rationale": rationale.strip(),
            "reviewer": reviewer.strip(),
            "content_review_event_sha256": content["event_sha256"],
            "privacy_review_event_sha256": privacy["event_sha256"],
            "evidence": references,
            "authority": "RECORD_RIGHTS_EVIDENCE_ONLY_NOT_TRAINING_APPROVAL",
            "public_domain_status": "UNVERIFIED",
            "formal_record_approval_performed": False,
            "legal_rights_independently_verified": False,
            "tokenizer_training_authorized": False,
            "pretraining_authorized": False,
            "training_started": False,
        }
        payload["event_sha256"] = _sha256_bytes(_canonical_json(payload))
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        lock.unlink(missing_ok=True)
    return {
        "status": "RECORD_RIGHTS_EVIDENCE_RECORDED",
        "event": payload,
        "formal_record_approval_performed": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "training_started": False,
    }


def inspect_record_rights_reviews(
    ingestion_id: str,
    *,
    candidate_root: str | Path = Path("data/candidate_reviews"),
) -> dict[str, dict[str, Any]]:
    """Return only rights decisions still bound to current candidate and review state."""
    package, report, candidates = _load_package(ingestion_id, candidate_root)
    records = _candidate_map(candidates)
    review_events = _read_events(package)
    from aviy.data_ingestion.review_service import _latest_decisions

    latest = _latest_decisions(review_events)
    report_hash = hashlib.sha256(
        (package / "candidate_preparation_report.json").read_bytes()
    ).hexdigest()
    rights_events = _read_rights_events(package)
    latest_rights: dict[str, dict[str, Any]] = {}
    for event in rights_events:
        latest_rights[event["record_id"]] = event

    result: dict[str, dict[str, Any]] = {}
    for record_id, event in latest_rights.items():
        target = records.get(record_id)
        if target is None:
            continue
        content = latest.get(f"{record_id}:content")
        privacy = latest.get(f"{record_id}:privacy")
        current = (
            event.get("candidate_content_sha256") == target.get("candidate_content_sha256")
            and event.get("candidate_report_sha256") == report_hash
            and content is not None and content.get("decision") == "approve"
            and privacy is not None and privacy.get("decision") == "clear"
            and privacy.get("sequence", 0) > content.get("sequence", 0)
            and event.get("content_review_event_sha256") == content.get("event_sha256")
            and event.get("privacy_review_event_sha256") == privacy.get("event_sha256")
        )
        try:
            source = _source_context(report, target)
        except RecordRightsError:
            current = False
        else:
            current = current and all(
                event.get(field) == source.get(field)
                for field in (
                    "source_id", "source_uri", "source_revision", "license_id",
                    "source_registry_metadata_fingerprint",
                    "source_registry_record_fingerprint",
                    "source_rights_review_decision",
                )
            ) and event.get("rights_basis") == source.get("rights_basis")
        result[record_id] = {
            "decision": event["decision"] if current else "PENDING",
            "review_status": "CURRENT" if current else "STALE_OR_BLOCKED",
            "reviewer": event["reviewer"] if current else None,
            "rights_basis": event["rights_basis"] if current else None,
            "permitted_uses": event["permitted_uses"] if current else [],
            "jurisdiction": event["jurisdiction"] if current else None,
            "source_registry_record_fingerprint": (
                event["source_registry_record_fingerprint"] if current else None
            ),
            "evidence": event["evidence"] if current else [],
            "public_domain_status": "UNVERIFIED",
            "legal_rights_independently_verified": False,
        }
    for record_id in records:
        result.setdefault(record_id, {
            "decision": "PENDING",
            "review_status": "PENDING",
            "reviewer": None,
            "rights_basis": None,
            "permitted_uses": [],
            "jurisdiction": None,
            "source_registry_record_fingerprint": None,
            "evidence": [],
            "public_domain_status": "UNVERIFIED",
            "legal_rights_independently_verified": False,
        })
    return result


def read_candidate_rights_audit(
    ingestion_id: str,
    *,
    candidate_root: str | Path = Path("data/candidate_reviews"),
) -> dict[str, Any]:
    """Verify and return the record-level rights evidence chain."""
    package, _report, _candidates = _load_package(ingestion_id, candidate_root)
    events = _read_rights_events(package)
    return {
        "status": "RIGHTS_AUDIT_CHAIN_VALID",
        "ingestion_id": _normalize_id(ingestion_id),
        "event_count": len(events),
        "events": events,
        "formal_record_approval_performed": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "training_started": False,
    }


def assess_candidate_dataset_readiness(
    ingestion_id: str,
    *,
    stage: str,
    candidate_root: str | Path = Path("data/candidate_reviews"),
) -> dict[str, Any]:
    """Assess record-level pre-authorization gates without issuing approval."""
    if stage not in {"tokenizer_training", "base_pretraining", "supervised_finetuning"}:
        raise RecordRightsError("Unsupported training stage.")
    package, report, candidates = _load_package(ingestion_id, candidate_root)
    records = _candidate_map(candidates)
    from aviy.data_ingestion.review_service import _latest_decisions

    review_events = _read_events(package)
    latest = _latest_decisions(review_events)
    rights = inspect_record_rights_reviews(ingestion_id, candidate_root=candidate_root)
    provenance = report.get("url_retrieval_provenance")
    provenance = provenance if isinstance(provenance, dict) else {}
    source_scope_approved = provenance.get("rights_review_decision") == "APPROVE_SCOPE"
    source_basis = provenance.get("rights_review_basis")
    source_pd_verified = (
        provenance.get("public_domain_status") == "VERIFIED"
        and provenance.get("legal_rights_independently_verified") is True
    )
    assessments: list[dict[str, Any]] = []
    for record_id, record in sorted(records.items()):
        content = latest.get(f"{record_id}:content")
        privacy = latest.get(f"{record_id}:privacy")
        privacy_current = (
            content is not None and content.get("decision") == "approve"
            and privacy is not None and privacy.get("decision") == "clear"
            and privacy.get("sequence", 0) > content.get("sequence", 0)
        )
        rights_review = rights[record_id]
        rights_current = rights_review["review_status"] == "CURRENT" and rights_review["decision"] == "APPROVE_SCOPE"
        source_bound = (
            source_scope_approved
            and rights_review.get("source_registry_record_fingerprint")
            == provenance.get("source_registry_record_fingerprint")
            and rights_review.get("rights_basis") == source_basis
        )
        checks = {
            "english_only_dataset_scope": _is_english_record(record),
            "source_rights_scope_approved": source_scope_approved,
            "record_rights_scope_includes_stage": stage in rights_review.get("permitted_uses", []),
            "record_rights_evidence_approved": rights_current and source_bound,
            "content_review_approved": content is not None and content.get("decision") == "approve",
            "independent_privacy_review_clear": privacy_current,
        }
        if stage == "base_pretraining":
            checks["source_public_domain_independently_verified"] = (
                source_pd_verified and source_basis == "PUBLIC_DOMAIN_CLAIM"
            )
            checks["record_public_domain_basis_reviewed"] = (
                rights_review.get("rights_basis") == "PUBLIC_DOMAIN_CLAIM"
                and rights_review.get("public_domain_status") == "VERIFIED"
                and rights_review.get("legal_rights_independently_verified") is True
                and rights_current and source_bound
            )
        passed = all(checks.values())
        assessments.append({
            "record_id": record_id,
            "candidate_content_sha256": record.get("candidate_content_sha256"),
            "checks": checks,
            "pre_authorization_gates_passed": passed,
            "training_authorized": False,
        })
    all_passed = bool(assessments) and all(item["pre_authorization_gates_passed"] for item in assessments)
    requirements = {
        "tokenizer_training": [
            "Separate tokenizer-use reviewer and durable tokenizer_training approval",
        ],
        "base_pretraining": [
            "Jurisdiction-specific independent public-domain verification",
            "Separate legal/source/privacy reviewers and durable base_pretraining approval",
        ],
        "supervised_finetuning": [
            "Separate attribution/share-alike/source/privacy reviews and durable supervised_finetuning approval",
        ],
    }[stage]
    return {
        "status": "PRE_AUTHORIZATION_READINESS_ASSESSMENT_ONLY",
        "ingestion_id": report["ingestion_id"],
        "stage": stage,
        "record_count": len(assessments),
        "records": assessments,
        "all_record_pre_authorization_gates_passed": all_passed,
        "separate_training_authority_required": True,
        "remaining_stage_requirements": requirements,
        "public_domain_status": "UNVERIFIED",
        "formal_record_approval_performed": False,
        "records_approved_for_training": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "training_started": False,
    }
