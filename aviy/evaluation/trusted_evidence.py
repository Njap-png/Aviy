"""Verify signed Phase 30 evidence using trust roots configured outside the evidence.

The signatures prove who issued an evidence statement and that it was not changed.
They do not make a legal decision or replace the human review behind that statement.
"""
from __future__ import annotations

import base64
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

EVIDENCE_FORMAT = "aviy-phase30-signed-evidence-v1"


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_evidence(path: str | Path) -> dict[str, Any]:
    try:
        raw = Path(path).read_bytes()
        if len(raw) > 2_000_000:
            raise ValueError("evidence_file_too_large")
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PermissionError("evidence_file_missing_or_invalid") from exc
    if not isinstance(value, dict) or value.get("format") != EVIDENCE_FORMAT:
        raise PermissionError("unsupported_evidence_format")
    return value


def _verify_envelope(
    evidence: dict[str, Any], *, trust_roots: dict[str, dict[str, str]], required_role: str
) -> dict[str, Any]:
    key_id = evidence.get("key_id")
    signature_text = evidence.get("signature")
    payload = evidence.get("payload")
    if not isinstance(key_id, str) or not isinstance(signature_text, str):
        raise PermissionError("evidence_signature_missing")
    if not isinstance(payload, dict):
        raise PermissionError("evidence_payload_invalid")
    trusted = trust_roots.get(key_id)
    if not isinstance(trusted, dict) or trusted.get("role") != required_role:
        raise PermissionError("evidence_signer_not_trusted_for_role")
    public_text = trusted.get("public_key")
    if not isinstance(public_text, str):
        raise PermissionError("trusted_public_key_missing")
    try:
        public_key = Ed25519PublicKey.from_public_bytes(base64.b64decode(public_text, validate=True))
        signature = base64.b64decode(signature_text, validate=True)
        public_key.verify(signature, canonical_json(payload))
    except (ValueError, InvalidSignature) as exc:
        raise PermissionError("evidence_signature_invalid") from exc
    expires_at = payload.get("expires_at")
    if not isinstance(expires_at, str):
        raise PermissionError("evidence_expiry_missing")
    try:
        expiry = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PermissionError("evidence_expiry_invalid") from exc
    if expiry.tzinfo is None or expiry <= datetime.now(UTC):
        raise PermissionError("evidence_expired_or_timezone_missing")
    return payload


def verify_training_evidence(
    evidence_path: str | Path,
    *,
    trust_roots: dict[str, dict[str, str]],
    artifact: dict[str, Any],
) -> dict[str, Any]:
    """Verify a trusted, signed completion statement for this exact model artifact."""
    payload = _verify_envelope(
        _read_evidence(evidence_path), trust_roots=trust_roots, required_role="training_auditor"
    )
    model = payload.get("model")
    expected = {
        "artifact_manifest_sha256": artifact.get("artifact_manifest_sha256"),
        "model_sha256": (artifact.get("file_sha256") or {}).get("model.pt"),
        "tokenizer_sha256": (artifact.get("file_sha256") or {}).get("tokenizer.json"),
        "model_config_sha256": artifact.get("model_config_sha256"),
    }
    if payload.get("status") != "completed" or payload.get("training_approval_verified") is not True:
        raise PermissionError("training_not_verified_as_completed_and_approved")
    if not isinstance(model, dict) or any(model.get(k) != v for k, v in expected.items()):
        raise PermissionError("training_evidence_does_not_match_model_artifact")
    if not all(isinstance(payload.get(k), str) and payload[k].strip() for k in (
        "training_run_id", "training_manifest_sha256", "tokenizer_approval_id"
    )):
        raise PermissionError("training_evidence_missing_required_lineage")
    return {
        "status": "verified",
        "evidence_sha256": sha256_file(evidence_path),
        "signer_key_id": _read_evidence(evidence_path)["key_id"],
        "training_run_id": payload["training_run_id"],
        "capability_execution_permitted": True,
    }


def verify_evaluation_evidence(
    evidence_path: str | Path,
    *,
    trust_roots: dict[str, dict[str, str]],
    suite_content_sha256: str,
    case_ids: list[str],
) -> dict[str, Any]:
    """Verify signed rights/provenance decisions for this exact evaluation suite."""
    payload = _verify_envelope(
        _read_evidence(evidence_path), trust_roots=trust_roots, required_role="dataset_rights_reviewer"
    )
    cases = payload.get("cases")
    if (
        payload.get("suite_content_sha256") != suite_content_sha256
        or not isinstance(cases, list)
        or [item.get("case_id") for item in cases if isinstance(item, dict)] != case_ids
    ):
        raise PermissionError("evaluation_evidence_does_not_match_complete_suite")
    if payload.get("source_rights_verified") is not True:
        raise PermissionError("evaluation_source_rights_not_verified")
    for item in cases:
        if not isinstance(item, dict):
            raise PermissionError("evaluation_case_evidence_invalid")
        if (
            item.get("record_rights_verified") is not True
            or item.get("provenance_complete") is not True
            or item.get("eligible") is not True
            or not isinstance(item.get("evidence_reference"), str)
            or not item["evidence_reference"].strip()
        ):
            raise PermissionError("evaluation_case_rights_or_provenance_not_verified")
    return {
        "status": "verified",
        "evidence_sha256": sha256_file(evidence_path),
        "signer_key_id": _read_evidence(evidence_path)["key_id"],
        "case_count": len(cases),
        "capability_execution_permitted": True,
    }
