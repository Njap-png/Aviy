"""Stage-specific verification of signed M7 corpus manifests at approval boundaries."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from aviy.data_ingestion.corpus_preparation import (
    CorpusPreparationError,
    verify_signed_corpus_manifest,
)
from aviy.data_ingestion.record_rights import _read_rights_events
from aviy.data_ingestion.review_service import _load_package
from aviy.data_ingestion.source_registry import SourceRegistryStore

_STAGES = {"tokenizer_training", "base_pretraining", "supervised_finetuning"}
_PD_GATES = ("underlying_content_rights", "jurisdiction_legal_basis", "collection_scope")


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def verify_training_manifest(
    manifest_path: str | Path,
    *,
    stage: str,
    candidate_root: str | Path,
    source_registry_store_root: str | Path,
    authentication: Any,
) -> dict[str, Any]:
    """Recompute all live M7 evidence and bind it to the requested training stage.

    This function never trusts caller-supplied readiness summaries. It returns a
    fingerprint suitable for inclusion in TrainingApprovalScope only after every
    record and its live source-registry record have been revalidated.
    """
    if stage not in _STAGES:
        raise PermissionError("Unsupported training stage for M7 manifest verification.")
    path = Path(manifest_path).expanduser().resolve()
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PermissionError("Signed M7 corpus manifest is missing or invalid.") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != "aviy-prepared-corpus-manifest-v1":
        raise PermissionError("Unsupported M7 corpus manifest schema.")
    ingestion_id = manifest.get("ingestion_id")
    if not isinstance(ingestion_id, str) or not ingestion_id:
        raise PermissionError("M7 manifest ingestion identity is missing.")
    try:
        verified = verify_signed_corpus_manifest(
            path, ingestion_id=ingestion_id, candidate_root=candidate_root
        )
    except (CorpusPreparationError, OSError, ValueError, TypeError) as exc:
        raise PermissionError("M7 manifest or current candidate/rights evidence failed verification.") from exc
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise PermissionError("M7 manifest has no approved records.")
    package, report, _ = _load_package(ingestion_id, candidate_root)
    rights_events = _read_rights_events(package)
    events_by_id = {event.get("event_id"): event for event in rights_events}
    source_id = report.get("source_id")
    if not isinstance(source_id, str) or not source_id:
        raise PermissionError("Candidate report has no source identity.")
    try:
        store = SourceRegistryStore(source_registry_store_root, authentication)
        source = store.get_source(source_id)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise PermissionError("Live source-registry record or its evidence is invalid.") from exc
    provenance = report.get("url_retrieval_provenance")
    if not isinstance(provenance, dict):
        raise PermissionError("Candidate report source-registry provenance is missing.")
    if (
        source.get("metadata_fingerprint")
        != provenance.get("source_registry_metadata_fingerprint")
        or source.get("record_fingerprint")
        != provenance.get("source_registry_record_fingerprint")
    ):
        raise PermissionError("Live source-registry fingerprints differ from the candidate provenance.")
    metadata = source.get("metadata")
    if not isinstance(metadata, dict) or any(
        metadata.get(field) != report.get(report_field)
        for field, report_field in (
            ("source_id", "source_id"),
            ("source_uri", "source_uri"),
            ("revision", "source_revision"),
            ("license_id", "declared_license_id"),
        )
    ):
        raise PermissionError("Live source metadata differs from the candidate report.")
    source_review = source.get("rights_review")
    if not isinstance(source_review, dict) or source_review.get("decision") != "APPROVE_SCOPE":
        raise PermissionError("Live source-level rights review is not currently approved.")
    bound_events: list[dict[str, str]] = []
    for record in records:
        if not isinstance(record, dict):
            raise PermissionError("M7 manifest contains a malformed record.")
        permitted = record.get("permitted_uses")
        if not isinstance(permitted, list) or stage not in permitted:
            raise PermissionError(f"Record rights do not permit requested stage: {stage}.")
        if record.get("language") != "en":
            raise PermissionError("M7 production manifest is restricted to English records.")
        event_id = record.get("record_rights_event_id")
        event_hash = record.get("record_rights_event_sha256")
        event = events_by_id.get(event_id)
        if (
            not isinstance(event_id, str)
            or not isinstance(event_hash, str)
            or not isinstance(event, dict)
            or event.get("event_sha256") != event_hash
            or event.get("decision") != "APPROVE_SCOPE"
            or event.get("source_id") != source_id
            or event.get("record_id") != record.get("record_id")
            or event.get("candidate_content_sha256") != record.get("content_sha256")
            or stage not in event.get("permitted_uses", [])
        ):
            raise PermissionError("Record-rights event is stale, missing, or outside the requested stage.")
        if stage == "base_pretraining":
            evidence = event.get("public_domain_evidence")
            if (
                event.get("rights_basis") != "PUBLIC_DOMAIN_CLAIM"
                or event.get("public_domain_status") != "VERIFIED"
                or not isinstance(evidence, dict)
                or any(
                    not isinstance(evidence.get(gate), dict)
                    or evidence[gate].get("status") != "verified"
                    or not all(
                        isinstance(evidence[gate].get(field), str)
                        and evidence[gate][field].strip()
                        for field in ("evidence_reference", "reviewer", "reviewed_at")
                    )
                    for gate in _PD_GATES
                )
            ):
                raise PermissionError(
                    "Base pretraining is blocked: independent jurisdiction-specific public-domain evidence is missing at record level."
                )
        bound_events.append({"event_id": event_id, "event_sha256": event_hash})
    manifest_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    source_registry_digest = hashlib.sha256(
        _canonical({
            "source_id": source_id,
            "metadata_fingerprint": source["metadata_fingerprint"],
            "record_fingerprint": source["record_fingerprint"],
        })
    ).hexdigest()
    rights_audit_state: list[dict[str, str]] = []
    for audit_event in rights_events:
        audit_event_id = audit_event.get("event_id")
        audit_event_hash = audit_event.get("event_sha256")
        if not isinstance(audit_event_id, str) or not isinstance(audit_event_hash, str):
            raise PermissionError("Record-rights audit contains an event without a valid identity or hash.")
        rights_audit_state.append(
            {"event_id": audit_event_id, "event_sha256": audit_event_hash}
        )
    rights_audit_digest = hashlib.sha256(_canonical(rights_audit_state)).hexdigest()
    rights_audit_head = (
        rights_audit_state[-1]["event_sha256"] if rights_audit_state else ""
    )
    authority_fingerprint = hashlib.sha256(_canonical({
        "manifest_sha256": manifest_digest,
        "source_registry_fingerprint": source_registry_digest,
        "rights_audit_fingerprint": rights_audit_digest,
        "rights_audit_head": rights_audit_head,
        "rights_audit_event_count": len(rights_audit_state),
        "stage": stage,
    })).hexdigest()
    return {
        "status": "M7_TRAINING_MANIFEST_VERIFIED",
        "stage": stage,
        "manifest_sha256": manifest_digest,
        "source_registry_fingerprint": source_registry_digest,
        "rights_audit_fingerprint": rights_audit_digest,
        "rights_audit_head": rights_audit_head,
        "rights_audit_event_count": len(rights_audit_state),
        "authority_fingerprint": authority_fingerprint,
        "record_count": len(records),
        "training_authorized": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "training_started": False,
        "signature_status": verified["status"],
    }


def inspect_training_readiness(
    manifest_path: str | Path,
    *,
    candidate_root: str | Path,
    source_registry_store_root: str | Path,
    authentication: Any,
) -> dict[str, Any]:
    """Read-only stage-specific readiness report; never issues approval."""
    stages: dict[str, dict[str, Any]] = {}
    for stage in sorted(_STAGES):
        try:
            verified = verify_training_manifest(
                manifest_path,
                stage=stage,
                candidate_root=candidate_root,
                source_registry_store_root=source_registry_store_root,
                authentication=authentication,
            )
            stages[stage] = {"status": "evidence_verified", "record_count": verified["record_count"], "blockers": []}
        except (PermissionError, OSError, ValueError, TypeError) as exc:
            stages[stage] = {"status": "blocked", "record_count": 0, "blockers": [str(exc)]}
    return {
        "status": "READ_ONLY_TRAINING_READINESS",
        "stages": stages,
        "source": {"status": "revalidated_within_each_stage"},
        "privacy": {"status": "revalidated_from_append_only_review_audit"},
        "manifest": {"status": "signature_and_live_payload_recomputed"},
        "split": {"status": "manifest_bound", "test_split_training_allowed": False},
        "tokenizer": {"status": stages["tokenizer_training"]["status"]},
        "base_pretraining": {"status": stages["base_pretraining"]["status"]},
        "supervised_finetuning": {"status": stages["supervised_finetuning"]["status"]},
        "training_approval_authority": {"status": "not_issued_by_readiness_report"},
        "training_authorized": False,
        "training_started": False,
    }
