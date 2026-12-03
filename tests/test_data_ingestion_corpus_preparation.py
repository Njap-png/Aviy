from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from aviy.data_ingestion import corpus_preparation as preparation


def _payload() -> dict[str, Any]:
    return {
        "schema": "aviy-prepared-corpus-manifest-v1",
        "ingestion_id": "00000000-0000-0000-0000-000000000001",
        "records": [{"record_id": "r1", "split": "train"}],
        "record_count": 1,
        "training_authorized": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "supervised_finetuning_authorized": False,
        "training_started": False,
        "test_split_training_allowed": False,
        "preparation": {
            "seed": 42,
            "split_ratios": {"train": 0.9, "validation": 0.05, "test": 0.05},
        },
    }


def test_split_is_deterministic_and_group_stable() -> None:
    first = preparation._split("document-1", 42, (0.9, 0.05, 0.05))
    second = preparation._split("document-1", 42, (0.9, 0.05, 0.05))
    assert first == second


def test_split_configuration_rejects_invalid_ratios() -> None:
    with pytest.raises(preparation.CorpusPreparationError):
        preparation._validate_split_config(42, 0.8, 0.1, 0.2)


def test_signing_key_requires_strong_key_and_key_id() -> None:
    with pytest.raises(preparation.CorpusPreparationError):
        preparation._signing_material(b"too short", "test-key")
    with pytest.raises(preparation.CorpusPreparationError):
        preparation._signing_material(b"x" * 32, "")


def test_signed_manifest_round_trip_revalidates_current_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _payload()
    monkeypatch.setattr(preparation, "_prepare_payload", lambda *args, **kwargs: payload)
    destination = tmp_path / "prepared.manifest.json"
    key = b"k" * 32

    built = preparation.build_signed_corpus_manifest(
        payload["ingestion_id"],
        output_path=destination,
        signing_key=key,
        key_id="test-key-1",
    )
    verified = preparation.verify_signed_corpus_manifest(
        destination,
        ingestion_id=payload["ingestion_id"],
        signing_key=key,
        trusted_key_id="test-key-1",
    )

    assert built["signature"]
    assert verified["status"] == "SIGNED_CORPUS_MANIFEST_VERIFIED"
    assert verified["training_authorized"] is False
    assert verified["tokenizer_training_authorized"] is False
    assert verified["pretraining_authorized"] is False
    assert verified["training_started"] is False


def test_signed_manifest_rejects_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _payload()
    monkeypatch.setattr(preparation, "_prepare_payload", lambda *args, **kwargs: payload)
    destination = tmp_path / "prepared.manifest.json"
    key = b"k" * 32
    preparation.build_signed_corpus_manifest(
        payload["ingestion_id"],
        output_path=destination,
        signing_key=key,
        key_id="test-key-1",
    )
    document = json.loads(destination.read_text(encoding="utf-8"))
    document["records"][0]["split"] = "test"
    destination.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(preparation.CorpusPreparationError):
        preparation.verify_signed_corpus_manifest(
            destination,
            ingestion_id=payload["ingestion_id"],
            signing_key=key,
            trusted_key_id="test-key-1",
        )


def test_signed_manifest_rejects_unknown_key_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _payload()
    monkeypatch.setattr(preparation, "_prepare_payload", lambda *args, **kwargs: payload)
    destination = tmp_path / "prepared.manifest.json"
    preparation.build_signed_corpus_manifest(
        payload["ingestion_id"],
        output_path=destination,
        signing_key=b"k" * 32,
        key_id="trusted-key",
    )

    with pytest.raises(preparation.CorpusPreparationError):
        preparation.verify_signed_corpus_manifest(
            destination,
            ingestion_id=payload["ingestion_id"],
            signing_key=b"k" * 32,
            trusted_key_id="different-key",
        )
