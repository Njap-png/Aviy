"""Synthetic tests for signed Phase 30 evidence verification.

Keys and statements in this file are test-only and are not production approvals.
"""
from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from aviy.evaluation.trusted_evidence import (
    EVIDENCE_FORMAT,
    canonical_json,
    verify_evaluation_evidence,
    verify_training_evidence,
)


def _signed_file(path: Path, payload: Mapping[str, object], key: Ed25519PrivateKey) -> str:
    public = key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    envelope = {
        "format": EVIDENCE_FORMAT,
        "key_id": "synthetic-test-key",
        "payload": payload,
        "signature": base64.b64encode(key.sign(canonical_json(payload))).decode("ascii"),
    }
    path.write_text(json.dumps(envelope), encoding="utf-8")
    return base64.b64encode(public).decode("ascii")


def _expiry() -> str:
    return (datetime.now(UTC) + timedelta(days=1)).isoformat()


def test_training_evidence_must_match_exact_artifact(tmp_path: Path) -> None:
    key = Ed25519PrivateKey.generate()
    artifact = {
        "artifact_manifest_sha256": "a" * 64,
        "model_config_sha256": "b" * 64,
        "file_sha256": {"model.pt": "c" * 64, "tokenizer.json": "d" * 64},
    }
    payload = {
        "status": "completed",
        "training_approval_verified": True,
        "model": {
            "artifact_manifest_sha256": "a" * 64,
            "model_sha256": "c" * 64,
            "tokenizer_sha256": "d" * 64,
            "model_config_sha256": "b" * 64,
        },
        "training_run_id": "synthetic-run",
        "training_manifest_sha256": "e" * 64,
        "tokenizer_approval_id": "synthetic-tokenizer-approval",
        "expires_at": _expiry(),
    }
    evidence = tmp_path / "training.json"
    public_key = _signed_file(evidence, payload, key)
    roots = {"synthetic-test-key": {"role": "training_auditor", "public_key": public_key}}
    result = verify_training_evidence(evidence, trust_roots=roots, artifact=artifact)
    assert result["status"] == "verified"
    assert result["capability_execution_permitted"] is True

    artifact["file_sha256"]["model.pt"] = "f" * 64
    with pytest.raises(PermissionError, match="does_not_match_model_artifact"):
        verify_training_evidence(evidence, trust_roots=roots, artifact=artifact)


def test_training_evidence_rejects_untrusted_role(tmp_path: Path) -> None:
    key = Ed25519PrivateKey.generate()
    payload = {
        "status": "completed",
        "training_approval_verified": True,
        "model": {},
        "training_run_id": "run",
        "training_manifest_sha256": "a" * 64,
        "tokenizer_approval_id": "approval",
        "expires_at": _expiry(),
    }
    evidence = tmp_path / "training.json"
    public_key = _signed_file(evidence, payload, key)
    roots = {"synthetic-test-key": {"role": "dataset_rights_reviewer", "public_key": public_key}}
    with pytest.raises(PermissionError, match="not_trusted_for_role"):
        verify_training_evidence(evidence, trust_roots=roots, artifact={})


def test_evaluation_evidence_binds_complete_suite(tmp_path: Path) -> None:
    key = Ed25519PrivateKey.generate()
    payload = {
        "suite_content_sha256": "1" * 64,
        "source_rights_verified": True,
        "cases": [
            {"case_id": "case-1", "record_rights_verified": True, "provenance_complete": True, "eligible": True, "evidence_reference": "synthetic://rights/1"},
            {"case_id": "case-2", "record_rights_verified": True, "provenance_complete": True, "eligible": True, "evidence_reference": "synthetic://rights/2"},
        ],
        "expires_at": _expiry(),
    }
    evidence = tmp_path / "evaluation.json"
    public_key = _signed_file(evidence, payload, key)
    roots = {"synthetic-test-key": {"role": "dataset_rights_reviewer", "public_key": public_key}}
    result = verify_evaluation_evidence(
        evidence, trust_roots=roots, suite_content_sha256="1" * 64, case_ids=["case-1", "case-2"]
    )
    assert result["status"] == "verified"
    with pytest.raises(PermissionError, match="does_not_match_complete_suite"):
        verify_evaluation_evidence(
            evidence, trust_roots=roots, suite_content_sha256="2" * 64, case_ids=["case-1", "case-2"]
        )


def test_evaluation_evidence_rejects_case_without_rights(tmp_path: Path) -> None:
    key = Ed25519PrivateKey.generate()
    payload = {
        "suite_content_sha256": "1" * 64,
        "source_rights_verified": True,
        "cases": [
            {"case_id": "case-1", "record_rights_verified": False, "provenance_complete": True, "eligible": True, "evidence_reference": "synthetic://rights/1"}
        ],
        "expires_at": _expiry(),
    }
    evidence = tmp_path / "evaluation.json"
    public_key = _signed_file(evidence, payload, key)
    roots = {"synthetic-test-key": {"role": "dataset_rights_reviewer", "public_key": public_key}}
    with pytest.raises(PermissionError, match="case_rights_or_provenance"):
        verify_evaluation_evidence(
            evidence, trust_roots=roots, suite_content_sha256="1" * 64, case_ids=["case-1"]
        )


def test_signature_tampering_is_rejected(tmp_path: Path) -> None:
    key = Ed25519PrivateKey.generate()
    payload = {"status": "completed", "expires_at": _expiry()}
    evidence = tmp_path / "tampered.json"
    public_key = _signed_file(evidence, payload, key)
    envelope = json.loads(evidence.read_text(encoding="utf-8"))
    envelope["payload"]["status"] = "not-completed"
    evidence.write_text(json.dumps(envelope), encoding="utf-8")
    roots = {"synthetic-test-key": {"role": "training_auditor", "public_key": public_key}}
    with pytest.raises(PermissionError, match="signature_invalid"):
        verify_training_evidence(evidence, trust_roots=roots, artifact={})
