"""Auditable human review evidence for prepared ingestion candidates.

Review decisions are evidence only. This module never registers sources,
approves CorpusRecord objects, authorizes tokenizer/pretraining, or starts jobs.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aviy.corpus_governance.engine import (
    REQUIRED_RIGHTS_EVIDENCE_GATES,
    SourceRegistry,
    privacy_issues,
)

CANDIDATE_FILES = (
    "english_candidates.jsonl",
    "non_english_candidates.jsonl",
    "quarantined.jsonl",
)
PUBLIC_DOMAIN_GATES = (
    "underlying_content_rights",
    "jurisdiction_legal_basis",
    "collection_scope",
)


def _canonical_json(value: dict[str, Any]) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_id(ingestion_id: str) -> str:
    try:
        normalized = str(uuid.UUID(ingestion_id))
    except (ValueError, AttributeError) as exc:
        raise ValueError("ingestion_id must be a valid UUID") from exc
    if normalized != ingestion_id.casefold():
        raise ValueError("ingestion_id must use canonical UUID formatting")
    return normalized


def _load_package(
    ingestion_id: str,
    candidate_root: str | Path,
) -> tuple[Path, dict[str, Any], dict[str, list[dict[str, Any]]]]:
    normalized_id = _normalize_id(ingestion_id)
    root = Path(candidate_root).expanduser().resolve()
    package = (root / normalized_id).resolve()
    if package.parent != root or not package.is_dir():
        raise FileNotFoundError(f"Candidate package not found: {normalized_id}")

    report_path = package / "candidate_preparation_report.json"
    if not report_path.is_file():
        raise FileNotFoundError("Candidate preparation report is missing")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("ingestion_id") != normalized_id:
        raise ValueError("Candidate preparation report identity mismatch")

    expected_hashes = report.get("output_sha256")
    if not isinstance(expected_hashes, dict):
        raise TypeError("Candidate report has no output hash inventory")

    loaded: dict[str, list[dict[str, Any]]] = {}
    for filename in CANDIDATE_FILES:
        path = package / filename
        if not path.is_file():
            raise FileNotFoundError(f"Candidate output is missing: {filename}")
        expected = expected_hashes.get(filename)
        if not isinstance(expected, str) or _sha256_file(path) != expected:
            raise ValueError(f"Candidate output hash mismatch: {filename}")
        items: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise TypeError(
                        f"{filename}:{line_number} is not a JSON object"
                    )
                items.append(value)
        loaded[filename] = items
    return package, report, loaded


def _load_registry(path: str | Path) -> SourceRegistry:
    registry_path = Path(path).expanduser().resolve()
    if not registry_path.is_file():
        return SourceRegistry()
    value = json.loads(registry_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("Source registry must be a JSON object")
    return SourceRegistry.from_dict(value)


def _evidence_status(evidence: Any, gates: tuple[str, ...]) -> dict[str, str]:
    result: dict[str, str] = {}
    for gate in gates:
        item = evidence.get(gate) if isinstance(evidence, dict) else None
        complete = (
            isinstance(item, dict)
            and item.get("status") == "verified"
            and all(
                isinstance(item.get(field), str) and item[field].strip()
                for field in ("evidence_reference", "reviewer", "reviewed_at")
            )
        )
        result[gate] = "verified_evidence_present" if complete else "missing_or_unverified"
    return result


def _read_events(package: Path) -> list[dict[str, Any]]:
    path = package / "review_audit" / "events.jsonl"
    if not path.exists():
        return []

    required_fields = {
        "schema_version",
        "event_id",
        "sequence",
        "previous_event_sha256",
        "created_at_utc",
        "ingestion_id",
        "record_id",
        "candidate_content_sha256",
        "review_type",
        "decision",
        "reviewer",
        "notes",
        "authority",
        "formal_record_approval_performed",
        "tokenizer_training_authorized",
        "pretraining_authorized",
        "training_started",
        "event_sha256",
    }
    false_only_fields = (
        "formal_record_approval_performed",
        "tokenizer_training_authorized",
        "pretraining_authorized",
        "training_started",
    )

    def valid_digest(value: object) -> bool:
        return (
            isinstance(value, str)
            and len(value) == 64
            and all(character in "0123456789abcdef" for character in value)
        )

    events: list[dict[str, Any]] = []
    event_ids: set[str] = set()
    previous_hash = ""
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise TypeError(f"Invalid audit event on line {line_number}")
            if set(event) != required_fields:
                raise ValueError(f"Audit event schema fields mismatch on line {line_number}")
            if event.get("schema_version") != "1.0":
                raise ValueError(f"Unsupported audit schema version on line {line_number}")

            event_id = event.get("event_id")
            if not isinstance(event_id, str):
                raise TypeError(f"Invalid audit event_id on line {line_number}")
            try:
                canonical_event_id = str(uuid.UUID(event_id))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid audit event_id on line {line_number}"
                ) from exc
            if canonical_event_id != event_id or event_id in event_ids:
                raise ValueError(f"Invalid or duplicate audit event_id on line {line_number}")

            sequence = event.get("sequence")
            if type(sequence) is not int or sequence != len(events) + 1:
                raise ValueError(f"Audit sequence mismatch on line {line_number}")

            previous = event.get("previous_event_sha256")
            if not isinstance(previous, str) or (
                previous != "" and not valid_digest(previous)
            ):
                raise ValueError(f"Invalid previous audit hash on line {line_number}")
            if previous != previous_hash:
                raise ValueError(f"Audit chain mismatch on line {line_number}")

            timestamp = event.get("created_at_utc")
            try:
                parsed_timestamp = (
                    datetime.fromisoformat(timestamp)
                    if isinstance(timestamp, str) else None
                )
            except ValueError:
                parsed_timestamp = None
            if (
                parsed_timestamp is None
                or parsed_timestamp.tzinfo is None
                or parsed_timestamp.utcoffset() != UTC.utcoffset(None)
            ):
                raise ValueError(f"Invalid audit timestamp on line {line_number}")

            ingestion_id = event.get("ingestion_id")
            try:
                if not isinstance(ingestion_id, str) or _normalize_id(ingestion_id) != ingestion_id:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"Invalid audit ingestion_id on line {line_number}") from exc

            record_id = event.get("record_id")
            reviewer = event.get("reviewer")
            if not isinstance(record_id, str) or not record_id.strip():
                raise ValueError(f"Invalid audit record_id on line {line_number}")
            if not isinstance(reviewer, str) or not reviewer.strip():
                raise ValueError(f"Invalid audit reviewer on line {line_number}")
            if not valid_digest(event.get("candidate_content_sha256")):
                raise ValueError(f"Invalid candidate content hash on line {line_number}")
            if not isinstance(event.get("notes"), str):
                raise TypeError(f"Invalid audit notes on line {line_number}")

            review_type = event.get("review_type")
            decision = event.get("decision")
            allowed_decisions = {
                "content": {"approve", "reject", "needs_review"},
                "privacy": {"clear", "flag"},
            }
            if (
                review_type not in allowed_decisions
                or decision not in allowed_decisions.get(review_type, set())
            ):
                raise ValueError(f"Invalid audit review decision on line {line_number}")
            if event.get("authority") != "REVIEW_EVIDENCE_ONLY_NOT_CORPUS_APPROVAL":
                raise ValueError(f"Invalid audit authority on line {line_number}")
            if any(event.get(field) is not False for field in false_only_fields):
                raise ValueError(f"Audit event contains a forbidden authorization flag on line {line_number}")

            supplied_hash = event.get("event_sha256")
            if not valid_digest(supplied_hash):
                raise ValueError(f"Invalid audit event hash on line {line_number}")
            payload = {
                key: value for key, value in event.items()
                if key != "event_sha256"
            }
            expected_hash = _sha256_bytes(_canonical_json(payload))
            if supplied_hash != expected_hash:
                raise ValueError(f"Audit event hash mismatch on line {line_number}")

            event_ids.add(event_id)
            previous_hash = supplied_hash
            events.append(event)
    return events


def _latest_decisions(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for event in events:
        key = f"{event['record_id']}:{event['review_type']}"
        latest[key] = event
    return latest


def inspect_candidate_review_queue(
    ingestion_id: str,
    *,
    candidate_root: str | Path = Path("data/candidate_reviews"),
    registry_path: str | Path = Path(
        "data/aviy_corpus/manifests/source_registry.json"
    ),
) -> dict[str, Any]:
    """Inspect queues and source evidence without changing any files."""
    package, report, candidates = _load_package(ingestion_id, candidate_root)
    registry = _load_registry(registry_path)
    source_id_value = report.get("source_id")
    source_id = source_id_value if isinstance(source_id_value, str) else None
    source = registry.get(source_id) if source_id is not None else None
    events = _read_events(package)
    latest = _latest_decisions(events)
    from aviy.data_ingestion.record_rights import inspect_record_rights_reviews

    rights_reviews = inspect_record_rights_reviews(
        ingestion_id, candidate_root=candidate_root
    )

    queue: list[dict[str, Any]] = []
    for filename in CANDIDATE_FILES[:2]:
        for record in candidates[filename]:
            record_id = record.get("record_id")
            if not isinstance(record_id, str) or not record_id.strip():
                raise ValueError(f"Candidate in {filename} has no valid record_id")
            content = latest.get(f"{record_id}:content")
            privacy = latest.get(f"{record_id}:privacy")
            privacy_is_current = (
                content is not None
                and content.get("decision") == "approve"
                and privacy is not None
                and privacy.get("sequence", 0) > content.get("sequence", 0)
            )
            if not privacy_is_current:
                privacy = None
            queue.append({
                "record_id": record_id,
                "queue": filename,
                "language": record.get("language"),
                "candidate_content_sha256": record.get(
                    "candidate_content_sha256"
                ),
                "content_decision": content.get("decision") if content else "PENDING",
                "content_reviewer": content.get("reviewer") if content else None,
                "privacy_decision": privacy.get("decision") if privacy else "PENDING",
                "privacy_reviewer": privacy.get("reviewer") if privacy else None,
                "rights_decision": rights_reviews[record_id]["decision"],
                "rights_review_status": rights_reviews[record_id]["review_status"],
                "rights_reviewer": rights_reviews[record_id]["reviewer"],
                "rights_basis": rights_reviews[record_id]["rights_basis"],
                "rights_permitted_uses": rights_reviews[record_id]["permitted_uses"],
                "rights_jurisdiction": rights_reviews[record_id]["jurisdiction"],
                "rights_evidence": rights_reviews[record_id]["evidence"],
                "public_domain_status": "UNVERIFIED",
                "candidate_approved_for_training": False,
            })

    rights = source.rights_evidence if source is not None else {}
    public_domain_evidence = (
        source.public_domain_evidence if source is not None else {}
    )
    return {
        "status": "REVIEW_EVIDENCE_ONLY",
        "ingestion_id": report["ingestion_id"],
        "source": {
            "source_id": source_id,
            "registered": source is not None,
            "declared_license_id": report.get("declared_license_id"),
            "registry_license_id": source.license_id if source else None,
            "training_approved": (
                registry.is_training_approved(source_id)
                if source is not None and source_id is not None else False
            ),
            "public_domain_approved": (
                registry.is_public_domain_approved(source_id)
                if source is not None and source_id is not None else False
            ),
            "rights_evidence": _evidence_status(
                rights, REQUIRED_RIGHTS_EVIDENCE_GATES
            ),
            "public_domain_evidence": _evidence_status(
                public_domain_evidence, PUBLIC_DOMAIN_GATES
            ),
        },
        "candidate_counts": {
            "english": len(candidates["english_candidates.jsonl"]),
            "non_english": len(candidates["non_english_candidates.jsonl"]),
            "quarantined": len(candidates["quarantined.jsonl"]),
        },
        "review_event_count": len(events),
        "records": queue,
        "formal_source_approval_performed": False,
        "formal_record_approval_performed": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "training_started": False,
    }


def record_candidate_review_decision(
    ingestion_id: str,
    record_id: str,
    *,
    review_type: str,
    decision: str,
    reviewer: str,
    notes: str = "",
    candidate_root: str | Path = Path("data/candidate_reviews"),
) -> dict[str, Any]:
    """Append human review evidence without granting formal corpus approval."""
    if review_type not in {"content", "privacy"}:
        raise ValueError("review_type must be 'content' or 'privacy'")
    allowed = (
        {"approve", "reject", "needs_review"}
        if review_type == "content" else {"clear", "flag"}
    )
    if decision not in allowed:
        raise ValueError(
            f"Invalid {review_type} decision; expected one of {sorted(allowed)}"
        )
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("A reviewer identity is required")
    if not isinstance(notes, str):
        raise TypeError("notes must be a string")
    if review_type == "privacy" and decision == "flag" and not notes.strip():
        raise ValueError("A reason is required for a flagged privacy decision")

    package, _report, candidates = _load_package(ingestion_id, candidate_root)
    target: dict[str, Any] | None = None
    for filename in CANDIDATE_FILES[:2]:
        for record in candidates[filename]:
            if record.get("record_id") == record_id:
                if target is not None:
                    raise ValueError("Duplicate candidate record_id")
                target = record
    if target is None:
        raise ValueError("Record is not in an eligible candidate review queue")

    audit_dir = package / "review_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    events_path = audit_dir / "events.jsonl"
    lock_path = audit_dir / "events.jsonl.lock"
    try:
        descriptor = os.open(
            lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
        )
    except FileExistsError as exc:
        raise RuntimeError(
            "Review audit is locked; inspect the lock file before retrying"
        ) from exc

    try:
        os.close(descriptor)
        events = _read_events(package)
        if review_type == "privacy":
            content_events = [
                event for event in events
                if event.get("record_id") == record_id
                and event.get("review_type") == "content"
            ]
            if not content_events or content_events[-1].get("decision") != "approve":
                raise ValueError(
                    "A recorded content approve decision is required before privacy review"
                )
            if content_events[-1].get("reviewer", "").strip().casefold() == (
                reviewer.strip().casefold()
            ):
                raise ValueError(
                    "Privacy reviewer must be independent from the content reviewer"
                )
            if decision == "clear" and privacy_issues(str(target.get("text", ""))):
                raise ValueError(
                    "Privacy screening flags prevent a clear privacy decision"
                )

        previous_hash = events[-1]["event_sha256"] if events else ""
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "event_id": str(uuid.uuid4()),
            "sequence": len(events) + 1,
            "previous_event_sha256": previous_hash,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "ingestion_id": _normalize_id(ingestion_id),
            "record_id": record_id,
            "candidate_content_sha256": target.get(
                "candidate_content_sha256"
            ),
            "review_type": review_type,
            "decision": decision,
            "reviewer": reviewer.strip(),
            "notes": notes.strip(),
            "authority": "REVIEW_EVIDENCE_ONLY_NOT_CORPUS_APPROVAL",
            "formal_record_approval_performed": False,
            "tokenizer_training_authorized": False,
            "pretraining_authorized": False,
            "training_started": False,
        }
        payload["event_sha256"] = _sha256_bytes(_canonical_json(payload))
        with events_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        lock_path.unlink(missing_ok=True)

    return {
        "status": "REVIEW_DECISION_RECORDED",
        "event": payload,
        "formal_record_approval_performed": False,
        "training_authorized": False,
    }


def read_candidate_review_audit(
    ingestion_id: str,
    *,
    candidate_root: str | Path = Path("data/candidate_reviews"),
) -> dict[str, Any]:
    """Verify and return the append-only review event history."""
    package, _report, _candidates = _load_package(ingestion_id, candidate_root)
    events = _read_events(package)
    return {
        "status": "AUDIT_CHAIN_VALID",
        "ingestion_id": _normalize_id(ingestion_id),
        "event_count": len(events),
        "events": events,
        "formal_record_approval_performed": False,
        "training_authorized": False,
    }
