"""Synthetic policy-authorized machine screening and training authorization."""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import replace
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from aviy.data.pipeline import DatasetRecord, prepare_dataset
from aviy.tokenizer.bpe import ByteBPETokenizer
from aviy.training.authorization import (
    APPROVAL_KEY_ENV,
    TrainingApprovalAuthority,
    build_training_scope,
    fingerprint_prepared_dataset,
    require_training_authorization,
)
from aviy.training.autonomous import (
    EVIDENCE_KEY_ENV,
    POLICY_KEY_ENV,
    POLICY_SCHEMA,
    AutonomousTrainingAuthority,
    evidence_attestation_signature,
    policy_signature,
)


class _NoHumanAuth:
    def authorize(self, token, required_roles):
        if list(required_roles) == ["training_authorization_revoker"]:
            return SimpleNamespace(
                username="synthetic-revoker",
                roles=("training_authorization_revoker",),
            )
        raise AssertionError("Machine authorization must not impersonate a human.")


def _policy():
    base = {
        "allowed_licenses": ["CC-BY-4.0"],
        "allowed_rights_statuses": ["verified"],
        "languages": ["en"],
        "content_rules": {
            "minimum_characters": 1,
            "maximum_characters": 200,
            "allowed_categories": ["reference"],
        },
        "privacy_rules": {"blocked_terms": ["confidential"], "require_builtin_screen": True},
        "training_configuration": {
            "optimizer": ["synthetic"],
            "steps": [1],
            "vocabulary_size": [32],
        },
        "max_records": 20,
        "max_text_bytes": 4000,
    }
    tokenizer = {
        **base,
        "training_configuration": {
            "vocabulary_size": [256],
            "minimum_pair_frequency": [2],
            "tokenizer_format": ["aviy-byte-bpe-v1"],
            "normalization": ["NFC"],
        },
    }
    return {
        "schema": POLICY_SCHEMA,
        "policy_id": "synthetic-policy",
        "version": "1",
        "permitted_source_categories": ["public_reference"],
        "allowed_jurisdictions": ["US"],
        "allowed_download_hosts": ["example.org"],
        "required_evidence": ["license", "underlying_rights"],
        "stages": {
            "base_pretraining": {**base, "allowed_licenses": ["public-domain"]},
            "tokenizer_training": tokenizer,
            "supervised_finetuning": base,
        },
    }


def _source():
    return {
        "source_id": "synthetic-policy-source",
        "source_category": "public_reference",
        "jurisdiction": "US",
        "license_id": "CC-BY-4.0",
        "source_uri": "https://example.org/dataset/revision-1",
        "revision": "revision-1",
        "language": "en",
        "rights_status": "verified",
        "restrictions": [],
    }


def _registered_source(source=None):
    return {
        **(_source() if source is None else source),
        "approval_status": "approved",
        "license_status": "approved",
        "training_allowed": True,
    }


def _evidence(key, evidence_root):
    source = _source()
    result = {}
    for name in ("license", "underlying_rights"):
        content = f"synthetic evidence for {name}".encode()
        evidence_root.mkdir(parents=True, exist_ok=True)
        artifact_path = f"{name}.proof"
        (evidence_root / artifact_path).write_bytes(content)
        result[name] = {
            "status": "verified",
            "reference": f"https://example.org/evidence/{name}",
            "sha256": hashlib.sha256(content).hexdigest(),
            "machine_verifiable": True,
            "source_id": source["source_id"],
            "revision": source["revision"],
            "artifact_path": artifact_path,
        }
    for name, item in result.items():
        item["attestation"] = evidence_attestation_signature(name, item, key)
    return result


def _dataset(text="Synthetic public reference text.", stage="supervised_finetuning"):
    rows = [
        DatasetRecord(
            text=text,
            source_id="synthetic-policy-source",
            license="CC-BY-4.0",
            approved_for_training=False,
            source_uri="https://example.org/dataset/revision-1",
            record_id=f"machine-record-{index}",
            dataset_revision="revision-1",
            language="en",
            content_category="reference",
            training_stage=stage,
        )
        for index in range(6)
    ]
    return prepare_dataset(
        rows,
        allowed_licenses=["CC-BY-4.0"],
        seed=7,
        allow_unapproved_records=True,
    )


def _authority(tmp_path, monkeypatch, policy_override=None):
    monkeypatch.setenv(APPROVAL_KEY_ENV, secrets.token_hex(32))
    policy_private = secrets.token_hex(32)
    evidence_key = secrets.token_hex(32)
    policy_public = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex(policy_private)
    ).public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()
    evidence_public = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex(evidence_key)
    ).public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()
    monkeypatch.setenv(POLICY_KEY_ENV, policy_public)
    monkeypatch.setenv(EVIDENCE_KEY_ENV, evidence_public)
    policy = _policy() if policy_override is None else policy_override
    policy_path = tmp_path / "trusted-policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps({"schema_version": "1.0", "sources": [_registered_source()]}),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"schema_version":"1.0","records":[],"record_count":0}', encoding="utf-8")
    training_authority = TrainingApprovalAuthority(
        tmp_path / "approval-ledger.sqlite3",
        authentication=_NoHumanAuth(),
        trusted_approvers={
            "synthetic-revoker": {"training_authorization_revoker"}
        },
        source_registry=registry,
        corpus_manifest=manifest,
        evidence_root=tmp_path / "evidence",
        audit_head=tmp_path / "protected-audit" / "head.json",
    )
    machine = AutonomousTrainingAuthority(
        policy_path,
        policy_signature(policy, policy_private),
        approval_authority=training_authority,
    )
    return machine, training_authority, evidence_key


def test_signed_policy_can_issue_machine_authorization_without_human_approval(
    tmp_path, monkeypatch
):
    machine, ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    evidence = _evidence(evidence_key, machine.evidence_root)
    decision = machine.evaluate_source(source, evidence, stage="supervised_finetuning")
    assert decision.eligible
    assert decision.human_approval == "not_granted"
    dataset = _dataset(stage="supervised_finetuning")
    configuration = {"optimizer": "synthetic", "steps": 1, "vocabulary_size": 32}
    authorization = machine.issue(
        decision=decision,
        source=source,
        evidence=evidence,
        dataset=dataset,
        stage="supervised_finetuning",
        tokenizer_fingerprint="1" * 64,
        training_configuration=configuration,
    )
    scope = build_training_scope(
        authorization,
        stage="supervised_finetuning",
        dataset_fingerprint=fingerprint_prepared_dataset(dataset),
        tokenizer_fingerprint="1" * 64,
        training_configuration=configuration,
    )
    receipt = require_training_authorization(authorization, expected_scope=scope)
    assert machine.validate_machine_dataset(dataset, authorization)["authorization_kind"] == "machine"
    assert receipt["authorization_kind"] == "machine"
    assert receipt["principal"] == "aviy-autonomous-engine"
    assert "approver" not in receipt
    events = [event["event"] for event in ledger.audit_history()]
    assert events.count("machine_decision") == 5
    assert events.count("machine_issued") == 1
    assert events.count("machine_verified") == 2


@pytest.mark.parametrize(
    ("first_record_id", "second_record_id"),
    [("", "machine-record-1"), ("machine-record-0", "machine-record-0")],
)
def test_machine_authorization_rejects_missing_or_duplicate_record_ids(
    tmp_path, monkeypatch, first_record_id, second_record_id
):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    evidence = _evidence(evidence_key, machine.evidence_root)
    decision = machine.evaluate_source(
        source, evidence, stage="supervised_finetuning"
    )
    dataset = _dataset(stage="supervised_finetuning")
    records = list(dataset.records)
    records[0] = replace(records[0], record_id=first_record_id)
    if second_record_id == first_record_id:
        # Use distinct text so prepare_dataset does not deduplicate the rows.
        records.append(
            replace(
                records[0],
                text=f"{records[0].text} A distinct second record.",
                record_id=second_record_id,
            )
        )
    invalid_dataset = prepare_dataset(
        records,
        allowed_licenses=["CC-BY-4.0"],
        seed=7,
        allow_unapproved_records=True,
    )
    if not first_record_id:
        # prepare_dataset supplies a content-derived fallback ID for legacy
        # records; restore the source-level missing ID to exercise the
        # machine-authorization boundary itself.
        invalid_dataset = replace(
            invalid_dataset,
            records=(
                replace(invalid_dataset.records[0], record_id=""),
                *invalid_dataset.records[1:],
            ),
        )

    with pytest.raises(PermissionError, match="record IDs"):
        machine.issue(
            decision=decision,
            source=source,
            evidence=evidence,
            dataset=invalid_dataset,
            stage="supervised_finetuning",
            tokenizer_fingerprint="1" * 64,
            training_configuration={
                "optimizer": "synthetic",
                "steps": 1,
                "vocabulary_size": 32,
            },
        )


def test_uncertain_or_missing_rights_evidence_is_quarantined(tmp_path, monkeypatch):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    evidence = _evidence(evidence_key, machine.evidence_root)
    evidence["underlying_rights"]["status"] = "uncertain"
    decision = machine.evaluate_source(source, evidence, stage="supervised_finetuning")
    assert decision.status == "quarantined"
    assert "evidence_unverified:underlying_rights" in decision.reasons
    with pytest.raises(PermissionError, match="eligible decision"):
        machine.issue(
            decision=decision,
            source=source,
            evidence=evidence,
            dataset=_dataset(stage="supervised_finetuning"),
            stage="supervised_finetuning",
            tokenizer_fingerprint="1" * 64,
            training_configuration={"optimizer": "synthetic", "steps": 1, "vocabulary_size": 32},
        )


def test_policy_blocks_unauthorized_category_and_objective_privacy_match(
    tmp_path, monkeypatch
):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = {**_source(), "source_category": "unlisted"}
    evidence = _evidence(evidence_key, machine.evidence_root)
    decision = machine.evaluate_source(source, evidence, stage="tokenizer_training")
    assert not decision.eligible
    assert "source_category_not_permitted" in decision.reasons
    good_decision = machine.evaluate_source(
        _source(), evidence, stage="tokenizer_training"
    )
    with pytest.raises(PermissionError, match="privacy exclusion"):
        tokenizer_configuration = {
            "vocabulary_size": 256,
            "minimum_pair_frequency": 2,
            "tokenizer_format": "aviy-byte-bpe-v1",
            "normalization": "NFC",
        }
        machine.issue(
            decision=good_decision,
            source=_source(),
            evidence=evidence,
            dataset=_dataset("Confidential synthetic fixture.", stage="tokenizer_training"),
            stage="tokenizer_training",
            tokenizer_fingerprint=None,
            training_configuration=tokenizer_configuration,
        )


def test_base_pretraining_policy_cannot_allow_open_licenses(tmp_path, monkeypatch):
    policy = _policy()
    policy["stages"]["base_pretraining"]["allowed_licenses"] = ["CC-BY-4.0"]
    with pytest.raises(PermissionError, match="only verified public-domain"):
        _authority(tmp_path, monkeypatch, policy_override=policy)


def test_machine_authorization_cannot_replace_base_pretraining_legal_review(
    tmp_path, monkeypatch
):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    evidence = _evidence(evidence_key, machine.evidence_root)
    with pytest.raises(PermissionError, match="human legal review"):
        machine.issue(
            decision=machine.evaluate_source(
                _source(), evidence, stage="base_pretraining"
            ),
            source=_source(),
            evidence=evidence,
            dataset=_dataset(stage="base_pretraining"),
            stage="base_pretraining",
            tokenizer_fingerprint="1" * 64,
            training_configuration={
                "optimizer": "synthetic", "steps": 1, "vocabulary_size": 32
            },
        )


def test_base_pretraining_rejects_cc_by_source_even_when_other_stages_allow_it(
    tmp_path, monkeypatch
):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    evidence = _evidence(evidence_key, machine.evidence_root)
    decision = machine.evaluate_source(
        _source(), evidence, stage="base_pretraining"
    )
    assert not decision.eligible
    assert "base_pretraining_requires_verified_public_domain" in decision.reasons
    assert "license_not_permitted_or_missing" in decision.reasons


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("language", "fr"),
        ("jurisdiction", "GB"),
        ("source_category", "unlisted"),
        ("rights_status", "uncertain"),
        ("restrictions", ["noncommercial"]),
        ("source_uri", "https://example.org/other"),
        ("revision", "revision-2"),
        ("license_id", "CC0-1.0"),
    ],
)
def test_registry_rejects_caller_mutated_source_metadata(
    tmp_path, monkeypatch, field, replacement
):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = {**_source(), field: replacement}
    evidence = _evidence(evidence_key, machine.evidence_root)

    decision = machine.evaluate_source(
        source, evidence, stage="supervised_finetuning"
    )

    assert not decision.eligible
    assert "source_registry_conflict" in decision.reasons


def test_registry_rejects_missing_required_source_metadata(
    tmp_path, monkeypatch
):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    del source["jurisdiction"]
    evidence = _evidence(evidence_key, machine.evidence_root)

    decision = machine.evaluate_source(
        source, evidence, stage="supervised_finetuning"
    )

    assert not decision.eligible
    assert "source_registry_metadata_incomplete" in decision.reasons


def test_discovery_rejects_candidate_batches_above_hard_limit(
    tmp_path, monkeypatch
):
    machine, _ledger, _evidence_key = _authority(tmp_path, monkeypatch)
    discoverer = SimpleNamespace(discover=lambda: [{}] * 501)

    with pytest.raises(ValueError, match="candidate limits"):
        machine.discover_and_prepare(
            (discoverer,),
            evidence_collector=lambda _source: {},
            stage="supervised_finetuning",
            ingestion_root=tmp_path / "ingestion",
            candidate_root=tmp_path / "candidates",
        )


def test_pending_registry_entry_cannot_be_machine_authorized(tmp_path, monkeypatch):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    evidence = _evidence(evidence_key, machine.evidence_root)
    machine.source_registry.write_text(
        json.dumps({
            "schema_version": "1.0",
            "sources": [{**_registered_source(), "approval_status": "pending"}],
        }),
        encoding="utf-8",
    )
    decision = machine.evaluate_source(
        _source(), evidence, stage="supervised_finetuning"
    )
    assert not decision.eligible
    assert "source_registry_not_approved_for_training" in decision.reasons


def test_machine_authorization_is_scope_bound_revocable_and_policy_bound(
    tmp_path, monkeypatch
):
    machine, ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    evidence = _evidence(evidence_key, machine.evidence_root)
    decision = machine.evaluate_source(source, evidence, stage="supervised_finetuning")
    dataset = _dataset(stage="supervised_finetuning")
    configuration = {"optimizer": "synthetic", "steps": 1, "vocabulary_size": 32}
    authorization = machine.issue(
        decision=decision,
        source=source,
        evidence=evidence,
        dataset=dataset,
        stage="supervised_finetuning",
        tokenizer_fingerprint="1" * 64,
        training_configuration=configuration,
    )
    wrong_scope = machine.build_scope_for_authorization(
        authorization,
        stage="supervised_finetuning",
        dataset_fingerprint="2" * 64,
        tokenizer_fingerprint="1" * 64,
        training_configuration=configuration,
    )
    with pytest.raises(PermissionError, match="scope"):
        authorization.verify(wrong_scope)
    ledger.revoke(authorization.authorization_id, actor_token="synthetic-revoker")
    with pytest.raises(PermissionError, match="revoked"):
        authorization.verify(machine._scope_for(authorization))


def test_unresolved_source_and_policy_mutation_fail_closed(tmp_path, monkeypatch):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    evidence = _evidence(evidence_key, machine.evidence_root)
    unresolved = {**_source(), "source_name": "FineWeb English"}
    decision = machine.evaluate_source(
        unresolved, evidence, stage="supervised_finetuning"
    )
    assert not decision.eligible
    assert "source_is_explicitly_unresolved" in decision.reasons

    authorized_decision = machine.evaluate_source(
        _source(), evidence, stage="supervised_finetuning"
    )
    dataset = _dataset(stage="supervised_finetuning")
    configuration = {"optimizer": "synthetic", "steps": 1, "vocabulary_size": 32}
    authorization = machine.issue(
        decision=authorized_decision,
        source=_source(),
        evidence=evidence,
        dataset=dataset,
        stage="supervised_finetuning",
        tokenizer_fingerprint="1" * 64,
        training_configuration=configuration,
    )
    policy_value = json.loads(machine.policy_path.read_text(encoding="utf-8"))
    policy_value["version"] = "2"
    machine.policy_path.write_text(json.dumps(policy_value), encoding="utf-8")
    with pytest.raises(PermissionError, match="policy signature"):
        authorization.verify(machine._scope_for(authorization))


def test_tokenizer_interface_accepts_machine_authorization_on_synthetic_data(
    tmp_path, monkeypatch
):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    evidence = _evidence(evidence_key, machine.evidence_root)
    decision = machine.evaluate_source(source, evidence, stage="tokenizer_training")
    dataset = _dataset(stage="tokenizer_training")
    configuration = {
        "vocabulary_size": 256,
        "minimum_pair_frequency": 2,
        "tokenizer_format": "aviy-byte-bpe-v1",
        "normalization": "NFC",
    }
    authorization = machine.issue(
        decision=decision,
        source=source,
        evidence=evidence,
        dataset=dataset,
        stage="tokenizer_training",
        tokenizer_fingerprint=None,
        training_configuration=configuration,
    )
    tokenizer = ByteBPETokenizer.train_from_prepared_dataset(
        dataset,
        vocabulary_size=256,
        minimum_pair_frequency=2,
        authorization=authorization,
    )
    assert tokenizer.vocabulary_size >= 256


def test_registry_conflict_and_changed_evidence_block_machine_authorization(
    tmp_path, monkeypatch
):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    evidence = _evidence(evidence_key, machine.evidence_root)
    registry_entry = {
        **_source(),
        "approval_status": "pending",
        "license_id": "MIT",
    }
    machine.source_registry.write_text(
        json.dumps({"schema_version": "1.0", "sources": [registry_entry]}),
        encoding="utf-8",
    )
    conflicting = machine.evaluate_source(
        _source(), evidence, stage="supervised_finetuning"
    )
    assert not conflicting.eligible
    assert "source_registry_conflict" in conflicting.reasons

    machine.source_registry.write_text(
        '{"schema_version":"1.0","sources":[]}', encoding="utf-8"
    )
    missing_registration = machine.evaluate_source(
        _source(), evidence, stage="supervised_finetuning"
    )
    assert not missing_registration.eligible
    assert "source_registry_not_registered" in missing_registration.reasons
    machine.source_registry.write_text(
        json.dumps({"schema_version": "1.0", "sources": [_registered_source()]}),
        encoding="utf-8",
    )
    decision = machine.evaluate_source(
        _source(), evidence, stage="supervised_finetuning"
    )
    dataset = _dataset(stage="supervised_finetuning")
    configuration = {"optimizer": "synthetic", "steps": 1, "vocabulary_size": 32}
    authorization = machine.issue(
        decision=decision,
        source=_source(),
        evidence=evidence,
        dataset=dataset,
        stage="supervised_finetuning",
        tokenizer_fingerprint="1" * 64,
        training_configuration=configuration,
    )
    machine.source_registry.write_text(
        json.dumps({
            "schema_version": "1.0",
            "sources": [{"source_id": "unrelated-registered-source"}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(PermissionError, match="source registry changed"):
        authorization.verify(machine._scope_for(authorization))
    machine.source_registry.write_text(
        json.dumps({"schema_version": "1.0", "sources": [_registered_source()]}),
        encoding="utf-8",
    )
    (machine.evidence_root / "license.proof").write_bytes(b"changed evidence bytes")
    with pytest.raises(PermissionError, match="eligibility evidence"):
        authorization.verify(machine._scope_for(authorization))

