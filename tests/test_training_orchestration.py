"""Regression tests for governed candidate-to-authorization orchestration."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

import pytest

from aviy.training.orchestration import (
    discover_prepare_and_authorize,
    load_governed_training_authorization,
    load_governed_training_dataset,
    prepare_governed_training_package,
)
from tests.test_autonomous_training import _authority, _evidence, _source


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
        newline="\n",
    )


def _candidate_package(tmp_path: Path, source: dict[str, object], count: int = 20):
    ingestion_id = str(uuid.uuid4())
    ingestion_root = tmp_path / "ingestion"
    run_root = ingestion_root / "runs" / ingestion_id
    input_root = run_root / "input"
    input_root.mkdir(parents=True)
    package_root = tmp_path / "candidate-package"
    package_root.mkdir()

    originals = [
        {
            "record_id": f"candidate-{index}",
            "text": f"Synthetic public reference passage number {index} for Aviy testing.",
            "language": "en",
            "script": "Latn",
            "source_id": source["source_id"],
            "source_uri": source["source_uri"],
            "source_revision": source["revision"],
            "license_id": source["license_id"],
            "content_category": "reference",
        }
        for index in range(count)
    ]
    original_records_path = input_root / "normalized_records.jsonl"
    _write_jsonl(original_records_path, originals)
    metadata = {
        "source_id": source["source_id"],
        "source_uri": source["source_uri"],
        "revision": source["revision"],
        "license_id": source["license_id"],
        "language": "en",
        "script": "Latn",
    }
    metadata_path = input_root / "source_metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    original_file = input_root / "source.jsonl"
    original_bytes = "".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in originals
    ).encode("utf-8")
    original_file.write_bytes(original_bytes)
    provenance = {
        "schema_version": "1.0",
        "original_url": source["source_uri"],
        "final_url": source["source_uri"],
        "allowed_hosts": ["example.org"],
        "retrieved_at": "2026-12-02T08:00:00+00:00",
        "content_type": "application/x-ndjson",
        "bytes": len(original_bytes),
        "sha256": hashlib.sha256(original_bytes).hexdigest(),
        "legal_rights_independently_verified": False,
        "public_domain_status": "UNVERIFIED",
        "records_approved_for_training": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "training_started": False,
    }
    (run_root / "url_retrieval_provenance.json").write_text(
        json.dumps(provenance), encoding="utf-8"
    )
    (run_root / "ingestion_report.json").write_text(
        json.dumps({
            "ingestion_id": ingestion_id,
            "status": "INGESTED",
            "original_file_preserved": True,
            "production_source_registry_changed": False,
            "records_approved_for_training": False,
            "tokenizer_training_authorized": False,
            "pretraining_authorized": False,
            "training_started": False,
            "original_filename": "source.jsonl",
            "input_format": "jsonl",
            "input_sha256": hashlib.sha256(original_bytes).hexdigest(),
            "normalized_records_sha256": hashlib.sha256(original_records_path.read_bytes()).hexdigest(),
        }),
        encoding="utf-8",
    )

    candidates = []
    for item in originals:
        text = str(item["text"])
        candidates.append(
            {
                **item,
                "source_id": source["source_id"],
                "source_uri": source["source_uri"],
                "source_revision": source["revision"],
                "license_id": source["license_id"],
                "content_category": "reference",
                "candidate_content_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "candidate_preparation_status": "PENDING_HUMAN_REVIEW",
                "rights_review_status": "PENDING",
                "content_review_status": "PENDING",
                "privacy_review_status": "PENDING",
                "approved_for_training": False,
                "records_approved_for_training": False,
                "tokenizer_training_authorized": False,
                "pretraining_authorized": False,
                "training_started": False,
            }
        )
    candidates_path = package_root / "english_candidates.jsonl"
    _write_jsonl(candidates_path, candidates)
    report = {
        "schema_version": "1.0",
        "status": "CANDIDATES_PREPARED_PENDING_HUMAN_AND_RIGHTS_REVIEW",
        "ingestion_id": ingestion_id,
        "source_id": source["source_id"],
        "source_uri": source["source_uri"],
        "source_revision": source["revision"],
        "declared_license_id": source["license_id"],
        "input_records_sha256": hashlib.sha256(original_records_path.read_bytes()).hexdigest(),
        "source_metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        "url_retrieval_provenance_present": True,
        "url_retrieval_provenance": provenance,
        "counts": {"english_candidates": count},
        "outputs": {"english_candidates": "english_candidates.jsonl"},
        "output_sha256": {
            "english_candidates.jsonl": hashlib.sha256(candidates_path.read_bytes()).hexdigest()
        },
        "approval_gates": {
            "public_domain_status": "UNVERIFIED",
            "underlying_content_rights": "PENDING_LEGAL_VERIFICATION",
            "jurisdiction_legal_signoff": "PENDING",
            "source_registry_approval": False,
            "human_content_review": "PENDING",
            "independent_privacy_review": "PENDING",
            "tokenizer_training_authorized": False,
            "pretraining_authorized": False,
            "training_started": False,
        },
        "production_source_registry_changed": False,
        "original_ingestion_files_modified": False,
    }
    (package_root / "candidate_preparation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return package_root, ingestion_root, candidates_path


def _run(tmp_path, monkeypatch):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    evidence = _evidence(evidence_key, machine.evidence_root)
    candidate_package, ingestion_root, _ = _candidate_package(tmp_path, source)
    result = prepare_governed_training_package(
        candidate_package,
        authority=machine,
        source=source,
        evidence=evidence,
        stage="supervised_finetuning",
        tokenizer_fingerprint="1" * 64,
        training_configuration={
            "optimizer": "synthetic",
            "steps": 1,
            "vocabulary_size": 32,
        },
        output_root=tmp_path / "prepared",
        ingestion_root=ingestion_root,
    )
    return result, machine


def test_candidate_package_becomes_governed_machine_authorized_package(
    tmp_path, monkeypatch
):
    result, machine = _run(tmp_path, monkeypatch)

    assert result.status == "authorized_not_started"
    assert result.eligibility.eligible
    assert result.prepared_dataset.audit.passed
    assert result.prepared_dataset.records
    assert all(record.approved_for_training is False for record in result.prepared_dataset.records)
    assert result.authorization.authorization_id
    assert result.dataset_path.is_file()
    assert result.audit_path.is_file()
    receipt = json.loads(result.receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "AUTHORIZED_NOT_STARTED"
    assert receipt["human_approval_granted"] is False
    assert receipt["training_started"] is False
    assert machine.validate_machine_dataset(
        result.prepared_dataset, result.authorization
    )["authorization_kind"] == "machine"

    reloaded_dataset = load_governed_training_dataset(result.dataset_path.parent)
    assert reloaded_dataset.records == result.prepared_dataset.records
    assert reloaded_dataset.audit == result.prepared_dataset.audit
    reloaded_authorization = load_governed_training_authorization(
        result.receipt_path, authority=machine
    )
    assert machine.validate_machine_dataset(
        reloaded_dataset, reloaded_authorization
    )["authorization_kind"] == "machine"


def test_discovery_to_authorization_handoff_never_starts_training(
    tmp_path, monkeypatch
):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    evidence = _evidence(evidence_key, machine.evidence_root)
    candidate_package, ingestion_root, _ = _candidate_package(tmp_path, source)

    def fake_discovery(*args, **kwargs):
        return ({
            "status": "prepared_for_governance_review",
            "candidate_package": {"output_directory": str(candidate_package)},
            "source_metadata": source,
            "verified_evidence": evidence,
        },)

    monkeypatch.setattr(machine, "discover_and_prepare", fake_discovery)
    results = discover_prepare_and_authorize(
        (),
        authority=machine,
        evidence_collector=lambda _source: evidence,
        stage="supervised_finetuning",
        ingestion_root=ingestion_root,
        candidate_root=tmp_path / "candidates",
        output_root=tmp_path / "prepared",
        tokenizer_fingerprint="1" * 64,
        training_configuration={
            "optimizer": "synthetic",
            "steps": 1,
            "vocabulary_size": 32,
        },
    )

    assert len(results) == 1
    assert results[0]["status"] == "authorized_not_started"
    package = results[0]["package"]
    assert package.authorization.authorization_id
    receipt = json.loads(package.receipt_path.read_text(encoding="utf-8"))
    assert receipt["training_started"] is False
    assert receipt["human_approval_granted"] is False


def test_base_pretraining_is_never_machine_orchestrated(tmp_path):
    with pytest.raises(PermissionError, match="human legal-review"):
        prepare_governed_training_package(
            tmp_path,
            authority=None,  # type: ignore[arg-type]
            source={},
            evidence={},
            stage="base_pretraining",
            tokenizer_fingerprint=None,
            training_configuration={},
            output_root=tmp_path / "out",
        )


def test_candidate_package_hash_tampering_is_rejected(tmp_path, monkeypatch):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    evidence = _evidence(evidence_key, machine.evidence_root)
    package, ingestion_root, candidates_path = _candidate_package(tmp_path, source)
    candidates_path.write_text(
        candidates_path.read_text(encoding="utf-8").replace("passage", "altered"),
        encoding="utf-8",
    )
    with pytest.raises(PermissionError, match="output hash"):
        prepare_governed_training_package(
            package,
            authority=machine,
            source=source,
            evidence=evidence,
            stage="supervised_finetuning",
            tokenizer_fingerprint="1" * 64,
            training_configuration={
                "optimizer": "synthetic",
                "steps": 1,
                "vocabulary_size": 32,
            },
            output_root=tmp_path / "prepared",
            ingestion_root=ingestion_root,
        )


def test_candidate_must_match_original_ingestion_even_if_package_hash_is_updated(
    tmp_path, monkeypatch
):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    evidence = _evidence(evidence_key, machine.evidence_root)
    package, ingestion_root, candidates_path = _candidate_package(tmp_path, source)
    rows = [
        json.loads(line)
        for line in candidates_path.read_text(encoding="utf-8").splitlines()
    ]
    rows[0]["text"] = "A modified passage that was not present in original ingestion."
    rows[0]["candidate_content_sha256"] = hashlib.sha256(
        rows[0]["text"].encode()
    ).hexdigest()
    _write_jsonl(candidates_path, rows)
    report_path = package / "candidate_preparation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["output_sha256"]["english_candidates.jsonl"] = hashlib.sha256(
        candidates_path.read_bytes()
    ).hexdigest()
    report_path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(PermissionError, match="original ingested record"):
        prepare_governed_training_package(
            package,
            authority=machine,
            source=source,
            evidence=evidence,
            stage="supervised_finetuning",
            tokenizer_fingerprint="1" * 64,
            training_configuration={
                "optimizer": "synthetic",
                "steps": 1,
                "vocabulary_size": 32,
            },
            output_root=tmp_path / "prepared",
            ingestion_root=ingestion_root,
        )


def test_candidate_approval_flags_cannot_be_promoted_by_orchestrator(
    tmp_path, monkeypatch
):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    evidence = _evidence(evidence_key, machine.evidence_root)
    package, ingestion_root, candidates_path = _candidate_package(tmp_path, source)
    rows = [
        json.loads(line)
        for line in candidates_path.read_text(encoding="utf-8").splitlines()
    ]
    rows[0]["approved_for_training"] = True
    _write_jsonl(candidates_path, rows)
    report_path = package / "candidate_preparation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["output_sha256"]["english_candidates.jsonl"] = hashlib.sha256(
        candidates_path.read_bytes()
    ).hexdigest()
    report_path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(PermissionError, match="approval state"):
        prepare_governed_training_package(
            package,
            authority=machine,
            source=source,
            evidence=evidence,
            stage="supervised_finetuning",
            tokenizer_fingerprint="1" * 64,
            training_configuration={
                "optimizer": "synthetic",
                "steps": 1,
                "vocabulary_size": 32,
            },
            output_root=tmp_path / "prepared",
            ingestion_root=ingestion_root,
        )


def test_original_ingestion_change_is_rejected(tmp_path, monkeypatch):
    machine, _ledger, evidence_key = _authority(tmp_path, monkeypatch)
    source = _source()
    evidence = _evidence(evidence_key, machine.evidence_root)
    package, ingestion_root, _ = _candidate_package(tmp_path, source)
    records_path = next(ingestion_root.glob("runs/*/input/normalized_records.jsonl"))
    records_path.write_text(records_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(PermissionError, match="Original ingestion inputs"):
        prepare_governed_training_package(
            package,
            authority=machine,
            source=source,
            evidence=evidence,
            stage="supervised_finetuning",
            tokenizer_fingerprint="1" * 64,
            training_configuration={
                "optimizer": "synthetic",
                "steps": 1,
                "vocabulary_size": 32,
            },
            output_root=tmp_path / "prepared",
            ingestion_root=ingestion_root,
        )
