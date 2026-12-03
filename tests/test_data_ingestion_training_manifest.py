from __future__ import annotations

import json
from pathlib import Path

import pytest

from aviy.data_ingestion.training_manifest import inspect_training_readiness, verify_training_manifest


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
