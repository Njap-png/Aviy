import json
import uuid

import pytest

from aviy.data_ingestion.candidate_service import prepare_ingestion_candidates
from aviy.data_ingestion.service import intake_bytes

METADATA = {
    "source_id": "candidate_test_source",
    "source_name": "Synthetic candidate test source",
    "source_uri": "https://example.org/candidates/",
    "revision": "test-v1",
    "license_id": "CC0-1.0",
    "license_evidence_uri": "https://example.org/candidates/license",
    "terms_uri": "https://example.org/candidates/terms",
    "attribution_text": "Synthetic test content.",
    "rights_scope": "dataset_and_contents",
    "underlying_rights_status": "covered",
    "language": "en",
    "script": "Latn",
}

ENGLISH = (
    "This synthetic educational passage explains mathematics and software "
    "engineering concepts for automated Aviy candidate preparation tests."
)


def _ingest(tmp_path, records):
    storage = tmp_path / "ingestion"
    content = "".join(json.dumps(item) + "\n" for item in records).encode()
    result = intake_bytes(
        "records.jsonl",
        content,
        METADATA,
        storage_root=storage,
        file_format="jsonl",
    )
    return storage, result["ingestion_id"]


def test_prepares_english_and_preserves_non_english_candidates(tmp_path):
    records = [
        {"record_id": "en-1", "text": ENGLISH, "language": "en"},
        {
            "record_id": "sw-1",
            "text": "Haya ni maandishi ya mfano yanayohifadhiwa kwa ukaguzi wa baadaye.",
            "language": "sw",
        },
    ]
    storage, ingestion_id = _ingest(tmp_path, records)
    result = prepare_ingestion_candidates(
        ingestion_id,
        ingestion_root=storage,
        output_root=tmp_path / "reviews",
    )
    output = Path(result["output_directory"])
    english = [
        json.loads(line)
        for line in (output / "english_candidates.jsonl").read_text().splitlines()
    ]
    non_english = [
        json.loads(line)
        for line in (output / "non_english_candidates.jsonl").read_text().splitlines()
    ]
    assert len(english) == 1
    assert english[0]["approved_for_training"] is False
    assert english[0]["rights_review_status"] == "PENDING"
    assert len(non_english) == 1
    assert non_english[0]["language"] == "sw"
    assert result["approval_gates"]["pretraining_authorized"] is False


def test_quarantines_english_record_with_non_latin_script(tmp_path):
    records = [
        {
            "record_id": "en-cyrl",
            "text": ENGLISH,
            "language": "en",
            "script": "Cyrl",
        }
    ]
    storage, ingestion_id = _ingest(tmp_path, records)
    result = prepare_ingestion_candidates(
        ingestion_id,
        ingestion_root=storage,
        output_root=tmp_path / "reviews",
    )

    output = Path(result["output_directory"])
    english = (output / "english_candidates.jsonl").read_text().splitlines()
    non_english = (output / "non_english_candidates.jsonl").read_text().splitlines()
    quarantined = [
        json.loads(line)
        for line in (output / "quarantined.jsonl").read_text().splitlines()
    ]

    assert english == []
    assert non_english == []
    assert len(quarantined) == 1
    assert "script_not_latin" in quarantined[0]["issues"]
    assert result["counts"]["non_latin_script"] == 1


def test_quarantines_duplicate_and_privacy_flagged_records(tmp_path):
    records = [
        {"record_id": "one", "text": ENGLISH, "language": "en"},
        {"record_id": "two", "text": ENGLISH, "language": "en"},
        {
            "record_id": "three",
            "text": ENGLISH + " Contact person@example.org for details.",
            "language": "en",
        },
    ]
    storage, ingestion_id = _ingest(tmp_path, records)
    result = prepare_ingestion_candidates(
        ingestion_id,
        ingestion_root=storage,
        output_root=tmp_path / "reviews",
    )
    output = Path(result["output_directory"])
    quarantined = [
        json.loads(line)
        for line in (output / "quarantined.jsonl").read_text().splitlines()
    ]
    assert result["counts"]["duplicate_texts"] == 1
    assert result["counts"]["privacy_flagged"] == 1
    assert len(quarantined) == 2


def test_does_not_modify_original_ingestion_files(tmp_path):
    storage, ingestion_id = _ingest(
        tmp_path, [{"record_id": "one", "text": ENGLISH, "language": "en"}]
    )
    run_dir = storage / "runs" / ingestion_id
    records_path = run_dir / "input" / "normalized_records.jsonl"
    before = records_path.read_bytes()
    prepare_ingestion_candidates(
        ingestion_id,
        ingestion_root=storage,
        output_root=tmp_path / "reviews",
    )
    assert records_path.read_bytes() == before
    report = json.loads((run_dir / "ingestion_report.json").read_text())
    assert report["training_started"] is False


def test_refuses_to_overwrite_candidate_review_package(tmp_path):
    storage, ingestion_id = _ingest(
        tmp_path, [{"record_id": "one", "text": ENGLISH, "language": "en"}]
    )
    output_root = tmp_path / "reviews"
    prepare_ingestion_candidates(
        ingestion_id, ingestion_root=storage, output_root=output_root
    )
    with pytest.raises(FileExistsError, match="already exists"):
        prepare_ingestion_candidates(
            ingestion_id, ingestion_root=storage, output_root=output_root
        )


def test_quarantines_candidate_without_a_stable_record_id(tmp_path):
    storage, ingestion_id = _ingest(
        tmp_path, [{"record_id": "", "text": ENGLISH, "language": "en"}]
    )
    result = prepare_ingestion_candidates(
        ingestion_id,
        ingestion_root=storage,
        output_root=tmp_path / "reviews",
    )
    output = Path(result["output_directory"])
    quarantined = [
        json.loads(line)
        for line in (output / "quarantined.jsonl").read_text().splitlines()
    ]

    assert result["counts"]["english_candidates"] == 0
    assert result["counts"]["quarantined"] == 1
    assert "missing_or_invalid_record_id" in quarantined[0]["issues"]


def test_rejects_invalid_ingestion_id(tmp_path):
    with pytest.raises(ValueError, match="valid UUID"):
        prepare_ingestion_candidates(
            "not-an-id",
            ingestion_root=tmp_path / "ingestion",
            output_root=tmp_path / "reviews",
        )


def test_rejects_missing_ingestion_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="Ingestion run not found"):
        prepare_ingestion_candidates(
            str(uuid.uuid4()),
            ingestion_root=tmp_path / "ingestion",
            output_root=tmp_path / "reviews",
        )


def test_missing_record_language_uses_source_metadata(tmp_path):
    records = [{"record_id": "one", "text": ENGLISH}]
    storage, ingestion_id = _ingest(tmp_path, records)
    result = prepare_ingestion_candidates(
        ingestion_id,
        ingestion_root=storage,
        output_root=tmp_path / "reviews",
    )
    assert result["counts"]["english_candidates"] == 1
    assert result["counts"]["quarantined"] == 0
    assert result["counts"]["missing_language"] == 0


from pathlib import Path

