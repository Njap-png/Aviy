"""Synthetic tests for Phase 30 evidence and live M7 approval integration."""
from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from dataclasses import asdict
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
from aviy.training.authorization import TrainingApprovalHandle, TrainingApprovalScope


class SyntheticApprovalAuthority:
    """Only a test double; production uses the durable M7 SQLite authority."""

    def __init__(self) -> None:
        self.revoked: set[str] = set()
        self.expired: set[str] = set()
        self.scopes: dict[str, TrainingApprovalScope] = {}

    def verify(self, approval_id: str, *, expected_scope: TrainingApprovalScope) -> dict[str, object]:
        if approval_id in self.revoked:
            raise PermissionError("Training approval has been revoked.")
        if approval_id in self.expired:
            raise PermissionError("Training approval is expired.")
        actual = self.scopes.get(approval_id)
        if actual is None or actual != expected_scope:
            raise PermissionError("Training approval scope does not match.")
        return {"approval_id": approval_id, "scope": asdict(actual)}


def _scopes() -> tuple[TrainingApprovalScope, TrainingApprovalScope]:
    base = TrainingApprovalScope(
        stage="base_pretraining",
        dataset_fingerprint="1" * 64,
        source_registry_fingerprint="2" * 64,
        corpus_manifest_fingerprint="3" * 64,
        tokenizer_fingerprint="4" * 64,
        training_configuration_fingerprint="5" * 64,
    )
    tokenizer = TrainingApprovalScope(
        stage="tokenizer_training",
        dataset_fingerprint="6" * 64,
        source_registry_fingerprint="7" * 64,
        corpus_manifest_fingerprint="8" * 64,
        tokenizer_fingerprint=None,
        training_configuration_fingerprint="9" * 64,
    )
    return base, tokenizer


def _approval_handles(
    authority: SyntheticApprovalAuthority,
) -> tuple[TrainingApprovalHandle, TrainingApprovalScope, TrainingApprovalHandle, TrainingApprovalScope]:
    base_scope, tokenizer_scope = _scopes()
    authority.scopes.update({"base-approval": base_scope, "tokenizer-approval": tokenizer_scope})
    return (
        TrainingApprovalHandle(authority=authority, approval_id="base-approval"),  # type: ignore[arg-type]
        base_scope,
        TrainingApprovalHandle(authority=authority, approval_id="tokenizer-approval"),  # type: ignore[arg-type]
        tokenizer_scope,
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


def _training_payload() -> dict[str, object]:
    base_scope, tokenizer_scope = _scopes()
    return {
        "status": "completed",
        "training_approval_id": "base-approval",
        "tokenizer_approval_id": "tokenizer-approval",
        "training_authority_fingerprint": base_scope.corpus_manifest_fingerprint,
        "tokenizer_authority_fingerprint": tokenizer_scope.corpus_manifest_fingerprint,
        "model": {
            "artifact_manifest_sha256": "a" * 64,
            "model_sha256": "c" * 64,
            "tokenizer_sha256": "d" * 64,
            "model_config_sha256": "b" * 64,
        },
        "training_run_id": "synthetic-run",
        "expires_at": _expiry(),
    }


def test_training_evidence_requires_live_m7_approvals_and_exact_artifact(tmp_path: Path) -> None:
    key = Ed25519PrivateKey.generate()
    payload = _training_payload()
    evidence = tmp_path / "training.json"
    public_key = _signed_file(evidence, payload, key)
    roots = {"synthetic-test-key": {"role": "training_auditor", "public_key": public_key}}
    authority = SyntheticApprovalAuthority()
    base, base_scope, tokenizer, tokenizer_scope = _approval_handles(authority)
    artifact = {
        "artifact_manifest_sha256": "a" * 64,
        "model_config_sha256": "b" * 64,
        "file_sha256": {"model.pt": "c" * 64, "tokenizer.json": "d" * 64},
    }

    result = verify_training_evidence(
        evidence, trust_roots=roots, artifact=artifact,
        training_approval=base, training_scope=base_scope,
        tokenizer_approval=tokenizer, tokenizer_scope=tokenizer_scope,
    )
    assert result["status"] == "verified"
    assert result["m7_training_approval_verified"] is True
    assert result["m7_tokenizer_approval_verified"] is True

    artifact["file_sha256"]["model.pt"] = "f" * 64
    with pytest.raises(PermissionError, match="does_not_match_model_artifact"):
        verify_training_evidence(
            evidence, trust_roots=roots, artifact=artifact,
            training_approval=base, training_scope=base_scope,
            tokenizer_approval=tokenizer, tokenizer_scope=tokenizer_scope,
        )


@pytest.mark.parametrize("state", ["revoked", "expired"])
def test_training_evidence_rejects_revoked_or_expired_m7_approval(
    tmp_path: Path, state: str
) -> None:
    key = Ed25519PrivateKey.generate()
    payload = _training_payload()
    evidence = tmp_path / "training.json"
    public_key = _signed_file(evidence, payload, key)
    roots = {"synthetic-test-key": {"role": "training_auditor", "public_key": public_key}}
    authority = SyntheticApprovalAuthority()
    base, base_scope, tokenizer, tokenizer_scope = _approval_handles(authority)
    getattr(authority, state).add(base.approval_id)

    with pytest.raises(PermissionError, match="revoked|expired"):
        verify_training_evidence(
            evidence, trust_roots=roots, artifact={
                "artifact_manifest_sha256": "a" * 64,
                "model_config_sha256": "b" * 64,
                "file_sha256": {"model.pt": "c" * 64, "tokenizer.json": "d" * 64},
            },
            training_approval=base, training_scope=base_scope,
            tokenizer_approval=tokenizer, tokenizer_scope=tokenizer_scope,
        )


def test_training_evidence_rejects_mismatched_m7_scope(tmp_path: Path) -> None:
    key = Ed25519PrivateKey.generate()
    evidence = tmp_path / "training.json"
    public_key = _signed_file(evidence, _training_payload(), key)
    roots = {"synthetic-test-key": {"role": "training_auditor", "public_key": public_key}}
    authority = SyntheticApprovalAuthority()
    base, base_scope, tokenizer, tokenizer_scope = _approval_handles(authority)
    changed_scope = TrainingApprovalScope(
        stage=base_scope.stage,
        dataset_fingerprint="f" * 64,
        source_registry_fingerprint=base_scope.source_registry_fingerprint,
        corpus_manifest_fingerprint=base_scope.corpus_manifest_fingerprint,
        tokenizer_fingerprint=base_scope.tokenizer_fingerprint,
        training_configuration_fingerprint=base_scope.training_configuration_fingerprint,
    )

    with pytest.raises(PermissionError, match="scope"):
        verify_training_evidence(
            evidence, trust_roots=roots, artifact={
                "artifact_manifest_sha256": "a" * 64,
                "model_config_sha256": "b" * 64,
                "file_sha256": {"model.pt": "c" * 64, "tokenizer.json": "d" * 64},
            },
            training_approval=base, training_scope=changed_scope,
            tokenizer_approval=tokenizer, tokenizer_scope=tokenizer_scope,
        )


def test_training_evidence_rejects_untrusted_role(tmp_path: Path) -> None:
    key = Ed25519PrivateKey.generate()
    payload = _training_payload()
    evidence = tmp_path / "training.json"
    public_key = _signed_file(evidence, payload, key)
    roots = {"synthetic-test-key": {"role": "dataset_rights_reviewer", "public_key": public_key}}
    authority = SyntheticApprovalAuthority()
    base, base_scope, tokenizer, tokenizer_scope = _approval_handles(authority)

    with pytest.raises(PermissionError, match="not_trusted_for_role"):
        verify_training_evidence(
            evidence, trust_roots=roots, artifact={},
            training_approval=base, training_scope=base_scope,
            tokenizer_approval=tokenizer, tokenizer_scope=tokenizer_scope,
        )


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


def test_evidence_file_size_is_bounded_before_full_read(tmp_path: Path) -> None:
    evidence = tmp_path / "oversized.json"
    evidence.write_bytes(b" " * 2_000_001)
    with pytest.raises(PermissionError, match="too_large"):
        verify_evaluation_evidence(
            evidence, trust_roots={}, suite_content_sha256="0" * 64, case_ids=[]
        )


def test_evidence_symlink_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text("{}", encoding="utf-8")
    link = tmp_path / "link.json"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is not available on this platform")
    with pytest.raises(PermissionError, match="symlink"):
        verify_evaluation_evidence(
            link, trust_roots={}, suite_content_sha256="0" * 64, case_ids=[]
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
        from aviy.evaluation.trusted_evidence import _verify_envelope
        envelope, _ = __import__("aviy.evaluation.trusted_evidence", fromlist=["_read_evidence"])._read_evidence(evidence)
        _verify_envelope(envelope, trust_roots=roots, required_role="training_auditor")



def test_evaluation_evidence_optionally_binds_measurement_manifest(
    tmp_path: Path,
) -> None:
    key = Ed25519PrivateKey.generate()
    payload = {
        "suite_content_sha256": "1" * 64,
        "suite_manifest_sha256": "2" * 64,
        "source_rights_verified": True,
        "cases": [{
            "case_id": "case-1",
            "record_rights_verified": True,
            "provenance_complete": True,
            "eligible": True,
            "evidence_reference": "synthetic://rights/1",
        }],
        "expires_at": _expiry(),
    }
    evidence = tmp_path / "evaluation-manifest-bound.json"
    public_key = _signed_file(evidence, payload, key)
    roots = {
        "synthetic-test-key": {
            "role": "dataset_rights_reviewer",
            "public_key": public_key,
        }
    }

    result = verify_evaluation_evidence(
        evidence,
        trust_roots=roots,
        suite_content_sha256="1" * 64,
        case_ids=["case-1"],
        suite_manifest_sha256="2" * 64,
    )
    assert result["suite_manifest_sha256"] == "2" * 64

    with pytest.raises(PermissionError, match="does_not_match_complete_suite"):
        verify_evaluation_evidence(
            evidence,
            trust_roots=roots,
            suite_content_sha256="1" * 64,
            case_ids=["case-1"],
            suite_manifest_sha256="3" * 64,
        )
