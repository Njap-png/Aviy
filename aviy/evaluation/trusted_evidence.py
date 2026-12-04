"""Verify signed Phase 30 evidence and the live M7 training approval ledger.

A signed completion receipt is not itself training authorization. The M7
TrainingApprovalAuthority must independently verify both the Base and tokenizer
approval handles against their exact scopes on every benchmark preflight.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import stat
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from aviy.training.authorization import TrainingApprovalHandle, TrainingApprovalScope

EVIDENCE_FORMAT = "aviy-phase30-signed-evidence-v1"
MAX_EVIDENCE_BYTES = 2_000_000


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


def _read_evidence(path: str | Path) -> tuple[dict[str, Any], str]:
    evidence_path = Path(path)
    try:
        if evidence_path.is_symlink():
            raise PermissionError("evidence_path_symlink_rejected")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(evidence_path, flags)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise PermissionError("evidence_path_not_regular_file")
            raw = stream.read(MAX_EVIDENCE_BYTES + 1)
        if len(raw) > MAX_EVIDENCE_BYTES:
            raise PermissionError("evidence_file_too_large")
        value = json.loads(raw.decode("utf-8"))
    except PermissionError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PermissionError("evidence_file_missing_or_invalid") from exc
    if not isinstance(value, dict) or value.get("format") != EVIDENCE_FORMAT:
        raise PermissionError("unsupported_evidence_format")
    return value, hashlib.sha256(raw).hexdigest()


def _verify_envelope(
    evidence: dict[str, Any], *, trust_roots: Mapping[str, Mapping[str, str]], required_role: str
) -> dict[str, Any]:
    key_id = evidence.get("key_id")
    signature_text = evidence.get("signature")
    payload = evidence.get("payload")
    if not isinstance(key_id, str) or not isinstance(signature_text, str):
        raise PermissionError("evidence_signature_missing")
    if not isinstance(payload, dict):
        raise PermissionError("evidence_payload_invalid")
    trusted = trust_roots.get(key_id)
    if not isinstance(trusted, Mapping) or trusted.get("role") != required_role:
        raise PermissionError("evidence_signer_not_trusted_for_role")
    public_text = trusted.get("public_key")
    if not isinstance(public_text, str):
        raise PermissionError("trusted_public_key_missing")
    try:
        public_key = Ed25519PublicKey.from_public_bytes(base64.b64decode(public_text, validate=True))
        signature = base64.b64decode(signature_text, validate=True)
        public_key.verify(signature, canonical_json(payload))
    except (ValueError, binascii.Error, InvalidSignature) as exc:
        raise PermissionError("evidence_signature_invalid") from exc
    expires_at = payload.get("expires_at")
    if not isinstance(expires_at, str):
        raise PermissionError("evidence_expiry_missing")
    try:
        expiry = datetime.fromisoformat(expires_at)
    except ValueError as exc:
        raise PermissionError("evidence_expiry_invalid") from exc
    if expiry.tzinfo is None or expiry <= datetime.now(UTC):
        raise PermissionError("evidence_expired_or_timezone_missing")
    return payload


def _verify_live_m7_approvals(
    *,
    training_approval: TrainingApprovalHandle,
    training_scope: TrainingApprovalScope,
    tokenizer_approval: TrainingApprovalHandle,
    tokenizer_scope: TrainingApprovalScope,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(training_approval, TrainingApprovalHandle):
        raise PermissionError("live_m7_training_approval_handle_required")
    if not isinstance(tokenizer_approval, TrainingApprovalHandle):
        raise PermissionError("live_m7_tokenizer_approval_handle_required")
    if not isinstance(training_scope, TrainingApprovalScope) or not isinstance(
        tokenizer_scope, TrainingApprovalScope
    ):
        raise PermissionError("live_m7_approval_scopes_required")
    if training_approval.authority is not tokenizer_approval.authority:
        raise PermissionError("training_and_tokenizer_approvals_must_share_authority")
    if training_scope.stage != "base_pretraining":
        raise PermissionError("base_model_requires_base_pretraining_approval")
    if tokenizer_scope.stage != "tokenizer_training":
        raise PermissionError("base_model_requires_separate_tokenizer_approval")
    # These calls recheck the HMAC ledger, exact scopes, expiry, revocation,
    # evidence files, and current source registry / corpus manifest.
    training_record = training_approval.verify(training_scope)
    tokenizer_record = tokenizer_approval.verify(tokenizer_scope)
    if training_record.get("approval_id") != training_approval.approval_id:
        raise PermissionError("m7_training_approval_identity_mismatch")
    if tokenizer_record.get("approval_id") != tokenizer_approval.approval_id:
        raise PermissionError("m7_tokenizer_approval_identity_mismatch")
    return training_record, tokenizer_record


def verify_training_evidence(
    evidence_path: str | Path,
    *,
    trust_roots: Mapping[str, Mapping[str, str]],
    artifact: dict[str, Any],
    training_approval: TrainingApprovalHandle,
    training_scope: TrainingApprovalScope,
    tokenizer_approval: TrainingApprovalHandle,
    tokenizer_scope: TrainingApprovalScope,
) -> dict[str, Any]:
    """Verify completion receipt plus active, scope-bound M7 Base/tokenizer approvals."""
    envelope, evidence_hash = _read_evidence(evidence_path)
    payload = _verify_envelope(
        envelope, trust_roots=trust_roots, required_role="training_auditor"
    )
    training_record, tokenizer_record = _verify_live_m7_approvals(
        training_approval=training_approval,
        training_scope=training_scope,
        tokenizer_approval=tokenizer_approval,
        tokenizer_scope=tokenizer_scope,
    )
    model = payload.get("model")
    hashes = artifact.get("file_sha256")
    expected = {
        "artifact_manifest_sha256": artifact.get("artifact_manifest_sha256"),
        "model_sha256": hashes.get("model.pt") if isinstance(hashes, dict) else None,
        "tokenizer_sha256": hashes.get("tokenizer.json") if isinstance(hashes, dict) else None,
        "model_config_sha256": artifact.get("model_config_sha256"),
    }
    if payload.get("status") != "completed":
        raise PermissionError("training_not_verified_as_completed")
    if payload.get("training_approval_id") != training_approval.approval_id:
        raise PermissionError("training_receipt_m7_approval_id_mismatch")
    if payload.get("tokenizer_approval_id") != tokenizer_approval.approval_id:
        raise PermissionError("training_receipt_m7_tokenizer_approval_id_mismatch")
    if payload.get("training_authority_fingerprint") != training_scope.corpus_manifest_fingerprint:
        raise PermissionError("training_receipt_m7_manifest_fingerprint_mismatch")
    if payload.get("tokenizer_authority_fingerprint") != tokenizer_scope.corpus_manifest_fingerprint:
        raise PermissionError("tokenizer_receipt_m7_manifest_fingerprint_mismatch")
    if not isinstance(model, dict) or any(model.get(key) != value for key, value in expected.items()):
        raise PermissionError("training_evidence_does_not_match_model_artifact")
    if not isinstance(payload.get("training_run_id"), str) or not payload["training_run_id"].strip():
        raise PermissionError("training_evidence_missing_training_run_id")
    if training_record.get("scope") != asdict(training_scope):
        raise PermissionError("m7_training_approval_scope_mismatch")
    if tokenizer_record.get("scope") != asdict(tokenizer_scope):
        raise PermissionError("m7_tokenizer_approval_scope_mismatch")
    return {
        "status": "verified",
        "evidence_sha256": evidence_hash,
        "signer_key_id": envelope["key_id"],
        "training_run_id": payload["training_run_id"],
        "training_approval_id": training_approval.approval_id,
        "tokenizer_approval_id": tokenizer_approval.approval_id,
        "m7_training_approval_verified": True,
        "m7_tokenizer_approval_verified": True,
        "capability_execution_permitted": True,
    }


def verify_evaluation_evidence(
    evidence_path: str | Path,
    *,
    trust_roots: Mapping[str, Mapping[str, str]],
    suite_content_sha256: str,
    case_ids: list[str],
    suite_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify signed rights/provenance decisions for this exact evaluation suite."""
    envelope, evidence_hash = _read_evidence(evidence_path)
    payload = _verify_envelope(
        envelope, trust_roots=trust_roots, required_role="dataset_rights_reviewer"
    )
    if suite_manifest_sha256 is not None and (
        not isinstance(suite_manifest_sha256, str)
        or len(suite_manifest_sha256) != 64
        or suite_manifest_sha256 != suite_manifest_sha256.lower()
        or any(char not in "0123456789abcdef" for char in suite_manifest_sha256)
    ):
        raise ValueError("suite_manifest_sha256 must be a lowercase SHA-256 digest")
    cases = payload.get("cases")
    if (
        payload.get("suite_content_sha256") != suite_content_sha256
        or (
            suite_manifest_sha256 is not None
            and payload.get("suite_manifest_sha256") != suite_manifest_sha256
        )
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
    verification = {
        "status": "verified",
        "evidence_sha256": evidence_hash,
        "signer_key_id": envelope["key_id"],
        "case_count": len(cases),
        "capability_execution_permitted": True,
    }
    if suite_manifest_sha256 is not None:
        verification["suite_manifest_sha256"] = suite_manifest_sha256
    return verification
