"""Adversarial tests for the durable training approval authority.

All identities, rights evidence, datasets, and signing keys here are synthetic.
Nothing in this module grants approval for production training data.
"""
from __future__ import annotations

import json
import os
import secrets
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

import pytest

from aviy.data.pipeline import DatasetRecord, prepare_dataset
from aviy.training.authorization import (
    APPROVAL_KEY_ENV,
    TrainingApprovalAuthority,
    TrainingApprovalHandle,
)
from tests.training_approval_helpers import make_approval


def _dataset(license_id: str = "CC-BY-4.0"):
    rows = [
        DatasetRecord(
            text=f"Synthetic authorization sentence {i}",
            source_id="synthetic-authorization-fixture",
            license=license_id,
            approved_for_training=True,
            source_uri="https://example.invalid/synthetic-authorization",
            record_id=f"synthetic-auth-{i}",
        )
        for i in range(12)
    ]
    return prepare_dataset(rows, allowed_licenses=[license_id], seed=7)


def _approval(tmp_path: Path, *, stage: str = "supervised_finetuning", ttl: int = 3600):
    license_id = "public-domain" if stage == "base_pretraining" else "CC-BY-4.0"
    dataset = _dataset(license_id)
    config = {"optimizer": "synthetic-adamw", "learning_rate": 0.0001, "batch": 2}
    tokenizer_fp = None if stage == "tokenizer_training" else "1" * 64
    return dataset, make_approval(
        tmp_path, dataset, stage, config, tokenizer_fp, expires_in_seconds=ttl
    )


def test_valid_synthetic_approval_verifies_and_records_audit(tmp_path):
    _, (handle, authority, scope, _, _) = _approval(tmp_path)
    assert isinstance(handle, TrainingApprovalHandle)
    receipt = handle.verify(scope)
    assert receipt["approval_id"] == handle.approval_id
    assert receipt["approver"]["role"] == "sft_approver"
    assert receipt["evidence_references"]
    assert [event["event"] for event in authority.audit_history()] == [
        "issued", "verified"
    ]


def test_forged_approval_id_is_rejected(tmp_path):
    _, (handle, _, scope, _, _) = _approval(tmp_path)
    with pytest.raises(PermissionError, match="does not exist"):
        handle.authority.verify("0" * 32, expected_scope=scope)


def test_invalid_hmac_signature_is_rejected(tmp_path):
    _, (handle, authority, scope, _, _) = _approval(tmp_path)
    with authority._connect() as db:
        db.execute(
            "UPDATE training_approvals SET signature = ? WHERE approval_id = ?",
            ("0" * 64, handle.approval_id),
        )
    with pytest.raises(PermissionError, match="signature"):
        handle.verify(scope)


def test_missing_approval_signing_key_fails_closed(tmp_path, monkeypatch):
    _, (_, authority, _, _, _) = _approval(tmp_path)
    monkeypatch.delenv(APPROVAL_KEY_ENV, raising=False)
    with pytest.raises(PermissionError, match=APPROVAL_KEY_ENV):
        TrainingApprovalAuthority(
            tmp_path / "no-key.sqlite3",
            authentication=authority.authentication,
            trusted_approvers=authority.trusted_approvers,
            source_registry=authority.source_registry,
            corpus_manifest=authority.corpus_manifest,
            evidence_root=authority.evidence_root,
            audit_head=tmp_path / "missing-key-audit" / "head.json",
        )


def test_untrusted_identity_cannot_approve_even_if_auth_role_is_self_assigned(tmp_path):
    _, (handle, authority, scope, _, context) = _approval(tmp_path)
    authentication = context["authentication"]
    authentication.register("ordinary-user", "synthetic-test-password-123", ["sft_approver"])
    token = authentication.authenticate("ordinary-user", "synthetic-test-password-123")
    with pytest.raises(PermissionError, match="trusted holder"):
        authority.issue(
            scope, approver_token=token, reviewer_tokens={}, evidence_references=[]
        )
    assert handle.verify(scope)["approval_id"] == handle.approval_id


def test_approver_cannot_self_approve_as_reviewer(tmp_path):
    _, (handle, authority, scope, _, context) = _approval(tmp_path)
    identity = "synthetic-approver"
    roles = ["sft_approver", "source_reviewer", "attribution_reviewer",
             "privacy_reviewer", "rights_reviewer"]
    context["authentication"].set_roles(identity, roles)
    authority.trusted_approvers[identity] = frozenset(roles)
    token = context["authentication"].authenticate(
        identity, "synthetic-test-password-123"
    )
    with pytest.raises(PermissionError, match="distinct"):
        authority.issue(
            scope,
            approver_token=token,
            reviewer_tokens={role: token for role in roles[1:]},
            evidence_references=[],
        )
    assert handle.verify(scope)["approval_id"] == handle.approval_id


def test_expired_approval_is_rejected(tmp_path):
    _, (handle, _, scope, _, _) = _approval(tmp_path, ttl=1)
    time.sleep(1.1)
    with pytest.raises(PermissionError, match="expired"):
        handle.verify(scope)


def test_revoked_approval_is_rejected_and_audited(tmp_path):
    _, (handle, authority, scope, revoker, _) = _approval(tmp_path)
    authority.revoke(handle.approval_id, actor_token=revoker)
    with pytest.raises(PermissionError, match="revoked"):
        handle.verify(scope)
    assert [event["event"] for event in authority.audit_history()] == ["issued", "revoked"]


def test_modified_approval_ledger_is_rejected(tmp_path):
    _, (handle, authority, scope, _, _) = _approval(tmp_path)
    with authority._connect() as db:
        db.execute(
            "UPDATE training_approvals SET payload_json = ? WHERE approval_id = ?",
            ("{}", handle.approval_id),
        )
    with pytest.raises(PermissionError, match="signature"):
        handle.verify(scope)


def test_modified_audit_history_is_rejected(tmp_path):
    _, (handle, authority, scope, _, _) = _approval(tmp_path)
    with sqlite3.connect(authority.database) as db:
        db.execute(
            "UPDATE training_approval_events SET event_json = ? WHERE sequence = 1",
            ('{"event":"deleted-history"}',),
        )
    with pytest.raises(PermissionError, match="audit history"):
        handle.verify(scope)


def test_restored_database_cannot_erase_a_revocation_behind_the_audit_anchor(tmp_path):
    _, (handle, authority, scope, revoker, _) = _approval(tmp_path)
    authority.revoke(handle.approval_id, actor_token=revoker)
    with sqlite3.connect(authority.database) as db:
        db.execute("DELETE FROM training_approval_events WHERE sequence = (SELECT MAX(sequence) FROM training_approval_events)")
    with pytest.raises(PermissionError, match="protected audit head"):
        handle.verify(scope)


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset_fingerprint", "2" * 64),
        ("source_registry_fingerprint", "2" * 64),
        ("corpus_manifest_fingerprint", "2" * 64),
        ("training_configuration_fingerprint", "2" * 64),
        ("tokenizer_fingerprint", "2" * 64),
        ("stage", "base_pretraining"),
    ],
)
def test_scope_mismatches_are_rejected(tmp_path, field, value):
    _, (handle, _, scope, _, _) = _approval(tmp_path)
    with pytest.raises(PermissionError, match="scope"):
        handle.verify(replace(scope, **{field: value}))


@pytest.mark.parametrize("document", ["registry", "manifest"])
def test_changed_live_registry_or_manifest_is_rejected(tmp_path, document):
    _, (handle, authority, scope, _, _) = _approval(tmp_path)
    path = authority.source_registry if document == "registry" else authority.corpus_manifest
    content = json.loads(path.read_text(encoding="utf-8"))
    content["tampered"] = True
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(PermissionError, match="changed"):
        handle.verify(scope)


def test_missing_evidence_and_modified_evidence_are_rejected(tmp_path):
    _, (handle, authority, scope, _, context) = _approval(tmp_path)
    first = context["evidence_references"][0]
    (authority.evidence_root / first["path"]).write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError, match="[Ee]vidence"):
        handle.verify(scope)


def test_base_pretraining_requires_every_rights_review_evidence_item(tmp_path):
    _, (handle, authority, scope, _, context) = _approval(
        tmp_path, stage="base_pretraining"
    )
    with pytest.raises(PermissionError, match="incomplete"):
        authority.issue(
            scope,
            approver_token=context["approver_token"],
            reviewer_tokens=context["reviewer_tokens"],
            evidence_references=[],
        )
    assert handle.verify(scope)["approval_id"] == handle.approval_id


def test_approval_signed_by_test_key_is_rejected_by_an_independent_runtime_key(
    tmp_path, monkeypatch
):
    _, (_, authority, _, _, _) = _approval(tmp_path)
    monkeypatch.setenv(APPROVAL_KEY_ENV, secrets.token_hex(32))
    with pytest.raises(PermissionError, match="audit head signature"):
        TrainingApprovalAuthority(
            authority.database,
            authentication=authority.authentication,
            trusted_approvers=authority.trusted_approvers,
            source_registry=authority.source_registry,
            corpus_manifest=authority.corpus_manifest,
            evidence_root=authority.evidence_root,
            audit_head=authority.audit_head,
        )


def test_empty_or_missing_production_governance_inputs_fail_closed(tmp_path):
    registry = tmp_path / "empty-registry.json"
    manifest = tmp_path / "empty-manifest.json"
    registry.write_text('{"schema_version":"1.0","sources": []}', encoding="utf-8")
    manifest.write_text('{"schema_version":"1.0","record_count":0,"records": []}', encoding="utf-8")
    from aviy.security.authentication import AuthenticationService

    auth = AuthenticationService(tmp_path / "auth.sqlite3", secrets.token_bytes(32))
    key_before = os.environ.get(APPROVAL_KEY_ENV)
    os.environ[APPROVAL_KEY_ENV] = secrets.token_hex(32)
    try:
        authority = TrainingApprovalAuthority(
            tmp_path / "empty-approvals.sqlite3", authentication=auth,
            trusted_approvers={}, source_registry=registry,
            corpus_manifest=manifest, evidence_root=tmp_path / "evidence",
            audit_head=tmp_path / "empty-audit" / "head.json",
        )
    finally:
        if key_before is None:
            os.environ.pop(APPROVAL_KEY_ENV, None)
        else:
            os.environ[APPROVAL_KEY_ENV] = key_before
    with pytest.raises(PermissionError, match="non-empty"):
        authority.build_scope(
            stage="supervised_finetuning", dataset_fingerprint="a" * 64,
            tokenizer_fingerprint="b" * 64, training_configuration={"x": 1},
        )
