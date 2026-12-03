from __future__ import annotations

import json
from pathlib import Path

import pytest

from aviy.data_ingestion.training_manifest import (
    inspect_training_readiness,
    verify_training_manifest,
)


def test_base_pretraining_manifest_verification_fails_closed_without_record_level_public_domain_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = {
        "schema": "aviy-prepared-corpus-manifest-v1",
        "ingestion_id": "00000000-0000-0000-0000-000000000001",
        "records": [],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PermissionError, match="no approved records|manifest"):
        verify_training_manifest(
            path,
            stage="base_pretraining",
            candidate_root=tmp_path / "candidates",
            source_registry_store_root=tmp_path / "registry",
            authentication=object(),
        )


def test_readiness_report_is_read_only_and_keeps_authorization_false(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"
    report = inspect_training_readiness(
        path,
        candidate_root=tmp_path / "candidates",
        source_registry_store_root=tmp_path / "registry",
        authentication=object(),
    )
    assert report["status"] == "READ_ONLY_TRAINING_READINESS"
    assert set(report["stages"]) == {
        "base_pretraining", "supervised_finetuning", "tokenizer_training"
    }
    assert all(item["status"] == "blocked" for item in report["stages"].values())
    assert report["training_authorized"] is False
    assert report["training_started"] is False


def _patch_live_verification(monkeypatch, tmp_path, *, permitted_uses=None, event_overrides=None):
    from aviy.data_ingestion import training_manifest as module

    source_id = "synthetic-source"
    content_hash = "a" * 64
    event = {
        "event_id": "synthetic-rights-event",
        "event_sha256": "b" * 64,
        "decision": "APPROVE_SCOPE",
        "source_id": source_id,
        "record_id": "synthetic-record",
        "candidate_content_sha256": content_hash,
        "permitted_uses": permitted_uses or ["supervised_finetuning"],
        "rights_basis": "OPEN_LICENSE_CLAIM",
        "public_domain_status": "UNVERIFIED",
    }
    if event_overrides:
        event.update(event_overrides)
    report = {
        "source_id": source_id,
        "source_uri": "https://example.invalid/source",
        "source_revision": "r1",
        "declared_license_id": "CC-BY-4.0",
        "url_retrieval_provenance": {
            "source_registry_metadata_fingerprint": "c" * 64,
            "source_registry_record_fingerprint": "d" * 64,
        },
    }
    record = {
        "record_id": "synthetic-record",
        "content_sha256": content_hash,
        "language": "en",
        "permitted_uses": event["permitted_uses"],
        "record_rights_event_id": event["event_id"],
        "record_rights_event_sha256": event["event_sha256"],
    }
    manifest_path = tmp_path / "signed.json"
    manifest_path.write_text(
        json.dumps({
            "schema": "aviy-prepared-corpus-manifest-v1",
            "ingestion_id": "00000000-0000-0000-0000-000000000001",
            "records": [record],
        }),
        encoding="utf-8",
    )

    class FakeStore:
        def __init__(self, root, authentication):
            assert root == tmp_path / "registry"

        def get_source(self, requested_source_id):
            assert requested_source_id == source_id
            return {
                "metadata_fingerprint": "c" * 64,
                "record_fingerprint": "d" * 64,
                "metadata": {
                    "source_id": source_id,
                    "source_uri": report["source_uri"],
                    "revision": report["source_revision"],
                    "license_id": report["declared_license_id"],
                },
                "rights_review": {"decision": "APPROVE_SCOPE"},
            }

    monkeypatch.setattr(module, "verify_signed_corpus_manifest", lambda *a, **k: {
        "status": "SIGNED_CORPUS_MANIFEST_VERIFIED"
    })
    monkeypatch.setattr(module, "_load_package", lambda *a, **k: (tmp_path, report, {}))
    monkeypatch.setattr(module, "_read_rights_events", lambda *a, **k: [event])
    monkeypatch.setattr(module, "SourceRegistryStore", FakeStore)
    return manifest_path


def test_stage_verification_binds_current_rights_and_live_source_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aviy.data_ingestion.training_manifest import verify_training_manifest

    path = _patch_live_verification(monkeypatch, tmp_path)
    result = verify_training_manifest(
        path,
        stage="supervised_finetuning",
        candidate_root=tmp_path / "candidates",
        source_registry_store_root=tmp_path / "registry",
        authentication=object(),
    )
    assert result["status"] == "M7_TRAINING_MANIFEST_VERIFIED"
    assert result["authority_fingerprint"]
    assert result["rights_audit_fingerprint"]
    assert result["training_authorized"] is False


def test_stage_verification_rejects_rights_scope_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aviy.data_ingestion.training_manifest import verify_training_manifest

    path = _patch_live_verification(monkeypatch, tmp_path, permitted_uses=["tokenizer_training"])
    with pytest.raises(PermissionError, match="do not permit requested stage"):
        verify_training_manifest(
            path,
            stage="supervised_finetuning",
            candidate_root=tmp_path / "candidates",
            source_registry_store_root=tmp_path / "registry",
            authentication=object(),
        )


def test_base_pretraining_rejects_batch4_public_domain_declaration_without_legal_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aviy.data_ingestion.training_manifest import verify_training_manifest

    path = _patch_live_verification(
        monkeypatch,
        tmp_path,
        permitted_uses=["base_pretraining"],
        event_overrides={
            "rights_basis": "PUBLIC_DOMAIN_CLAIM",
            "permitted_uses": ["base_pretraining"],
        },
    )
    with pytest.raises(PermissionError, match="independent jurisdiction-specific"):
        verify_training_manifest(
            path,
            stage="base_pretraining",
            candidate_root=tmp_path / "candidates",
            source_registry_store_root=tmp_path / "registry",
            authentication=object(),
        )
