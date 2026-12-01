import json
from pathlib import Path

import pytest

from aviy.data_ingestion.candidate_service import prepare_ingestion_candidates
from aviy.data_ingestion.review_service import (
    inspect_candidate_review_queue,
    read_candidate_review_audit,
    record_candidate_review_decision,
)
from aviy.data_ingestion.service import intake_bytes

METADATA = {
    "source_id": "review_test_source",
    "source_name": "Synthetic review source",
    "source_uri": "https://example.org/review/",
    "revision": "test-v1",
    "license_id": "CC0-1.0",
    "language": "en",
    "script": "Latn",
}
TEXT = (
    "This synthetic educational passage explains mathematics and software "
    "engineering concepts for Aviy review workflow tests."
)


def _package(tmp_path, records):
    ingestion_root = tmp_path / "ingestion"
    content = "".join(json.dumps(item) + "\n" for item in records).encode()
    result = intake_bytes(
        "records.jsonl",
        content,
        METADATA,
        storage_root=ingestion_root,
        file_format="jsonl",
    )
    prepared = prepare_ingestion_candidates(
        result["ingestion_id"],
        ingestion_root=ingestion_root,
        output_root=tmp_path / "candidates",
    )
    return result["ingestion_id"], Path(prepared["output_directory"])


def test_queue_reports_unregistered_source_and_unverified_rights(tmp_path):
    ingestion_id, _ = _package(
        tmp_path, [{"record_id": "r1", "text": TEXT, "language": "en"}]
    )
    result = inspect_candidate_review_queue(
        ingestion_id, candidate_root=tmp_path / "candidates",
        registry_path=tmp_path / "missing_registry.json",
    )
    assert result["source"]["registered"] is False
    assert result["source"]["public_domain_approved"] is False
    assert result["records"][0]["content_decision"] == "PENDING"
    assert result["tokenizer_training_authorized"] is False
    assert result["training_started"] is False


def test_content_and_independent_privacy_decisions_are_audited(tmp_path):
    ingestion_id, package = _package(
        tmp_path, [{"record_id": "r1", "text": TEXT, "language": "en"}]
    )
    before = (package / "english_candidates.jsonl").read_bytes()

    record_candidate_review_decision(
        ingestion_id, "r1", review_type="content", decision="approve",
        reviewer="content-reviewer", candidate_root=tmp_path / "candidates",
    )
    record_candidate_review_decision(
        ingestion_id, "r1", review_type="privacy", decision="clear",
        reviewer="independent-reviewer", candidate_root=tmp_path / "candidates",
    )

    audit = read_candidate_review_audit(
        ingestion_id, candidate_root=tmp_path / "candidates"
    )
    assert audit["status"] == "AUDIT_CHAIN_VALID"
    assert audit["event_count"] == 2
    assert all(
        event["formal_record_approval_performed"] is False
        for event in audit["events"]
    )
    assert (package / "english_candidates.jsonl").read_bytes() == before

    queue = inspect_candidate_review_queue(
        ingestion_id, candidate_root=tmp_path / "candidates",
        registry_path=tmp_path / "missing_registry.json",
    )
    assert queue["records"][0]["content_decision"] == "approve"
    assert queue["records"][0]["privacy_decision"] == "clear"


def test_privacy_review_requires_a_different_reviewer(tmp_path):
    ingestion_id, _ = _package(
        tmp_path, [{"record_id": "r1", "text": TEXT, "language": "en"}]
    )
    record_candidate_review_decision(
        ingestion_id, "r1", review_type="content", decision="approve",
        reviewer="same-person", candidate_root=tmp_path / "candidates",
    )
    with pytest.raises(ValueError, match="independent"):
        record_candidate_review_decision(
            ingestion_id, "r1", review_type="privacy", decision="clear",
            reviewer="same-person", candidate_root=tmp_path / "candidates",
        )


def test_privacy_clear_is_blocked_when_screening_finds_email(tmp_path):
    ingestion_id, _ = _package(
        tmp_path,
        [{
            "record_id": "r1",
            "text": TEXT + " Contact person@example.org for details.",
            "language": "en",
        }],
    )
    record_candidate_review_decision(
        ingestion_id, "r1", review_type="content", decision="approve",
        reviewer="content-reviewer", candidate_root=tmp_path / "candidates",
    )
    with pytest.raises(ValueError, match="screening flags"):
        record_candidate_review_decision(
            ingestion_id, "r1", review_type="privacy", decision="clear",
            reviewer="privacy-reviewer", candidate_root=tmp_path / "candidates",
        )


def test_privacy_review_requires_content_decision_first(tmp_path):
    ingestion_id, _ = _package(
        tmp_path, [{"record_id": "r1", "text": TEXT, "language": "en"}]
    )
    with pytest.raises(ValueError, match="content approve"):
        record_candidate_review_decision(
            ingestion_id, "r1", review_type="privacy", decision="clear",
            reviewer="privacy-reviewer", candidate_root=tmp_path / "candidates",
        )


def test_quarantined_records_cannot_be_reviewed_as_candidates(tmp_path):
    ingestion_id, _ = _package(
        tmp_path,
        [{
            "record_id": "r1",
            "text": "Short",
            "language": "en",
        }],
    )
    with pytest.raises(ValueError, match="eligible candidate"):
        record_candidate_review_decision(
            ingestion_id, "r1", review_type="content", decision="approve",
            reviewer="reviewer", candidate_root=tmp_path / "candidates",
        )


def test_audit_tampering_is_detected(tmp_path):
    ingestion_id, package = _package(
        tmp_path, [{"record_id": "r1", "text": TEXT, "language": "en"}]
    )
    record_candidate_review_decision(
        ingestion_id, "r1", review_type="content", decision="approve",
        reviewer="reviewer", candidate_root=tmp_path / "candidates",
    )
    audit_path = package / "review_audit" / "events.jsonl"
    event = json.loads(audit_path.read_text(encoding="utf-8"))
    event["decision"] = "reject"
    audit_path.write_text(json.dumps(event) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        read_candidate_review_audit(
            ingestion_id, candidate_root=tmp_path / "candidates"
        )


def test_review_does_not_modify_source_registry(tmp_path):
    ingestion_id, _ = _package(
        tmp_path, [{"record_id": "r1", "text": TEXT, "language": "en"}]
    )
    registry = tmp_path / "source_registry.json"
    original = json.dumps({"schema_version": "1.0", "sources": []})
    registry.write_text(original, encoding="utf-8")
    record_candidate_review_decision(
        ingestion_id, "r1", review_type="content", decision="approve",
        reviewer="reviewer", candidate_root=tmp_path / "candidates",
    )
    inspect_candidate_review_queue(
        ingestion_id, candidate_root=tmp_path / "candidates",
        registry_path=registry,
    )
    assert registry.read_text(encoding="utf-8") == original
