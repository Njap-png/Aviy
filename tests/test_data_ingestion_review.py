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
    "license_evidence_uri": "https://example.org/review-test/license",
    "terms_uri": "https://example.org/review-test/terms",
    "attribution_text": "Synthetic test data only; no third-party content.",
    "rights_scope": "original_data",
    "underlying_rights_status": "not_applicable",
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


def test_privacy_clear_is_blocked_when_screening_finds_email(
    tmp_path, monkeypatch
):
    ingestion_id, _ = _package(
        tmp_path, [{"record_id": "r1", "text": TEXT, "language": "en"}]
    )
    monkeypatch.setattr(
        "aviy.data_ingestion.review_service.privacy_issues",
        lambda _text: ["possible_email"],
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

def test_later_content_decision_invalidates_previous_privacy_decision(tmp_path):
    ingestion_id, _ = _package(
        tmp_path, [{"record_id": "r1", "text": TEXT, "language": "en"}]
    )
    root = tmp_path / "candidates"

    def queue_record():
        result = inspect_candidate_review_queue(
            ingestion_id,
            candidate_root=root,
            registry_path=tmp_path / "missing_registry.json",
        )
        return result["records"][0]

    record_candidate_review_decision(
        ingestion_id, "r1", review_type="content", decision="approve",
        reviewer="content-reviewer-1", candidate_root=root,
    )
    record_candidate_review_decision(
        ingestion_id, "r1", review_type="privacy", decision="clear",
        reviewer="privacy-reviewer-1", candidate_root=root,
    )
    assert queue_record()["privacy_decision"] == "clear"

    record_candidate_review_decision(
        ingestion_id, "r1", review_type="content", decision="needs_review",
        reviewer="content-reviewer-2", candidate_root=root,
    )
    stale = queue_record()
    assert stale["content_decision"] == "needs_review"
    assert stale["privacy_decision"] == "PENDING"
    assert stale["privacy_reviewer"] is None

    record_candidate_review_decision(
        ingestion_id, "r1", review_type="content", decision="approve",
        reviewer="content-reviewer-3", candidate_root=root,
    )
    assert queue_record()["privacy_decision"] == "PENDING"

    record_candidate_review_decision(
        ingestion_id, "r1", review_type="privacy", decision="clear",
        reviewer="privacy-reviewer-2", candidate_root=root,
    )
    assert queue_record()["privacy_decision"] == "clear"


def test_audit_reader_rejects_invalid_event_schema_and_authority(tmp_path):
    ingestion_id, package = _package(
        tmp_path, [{"record_id": "r1", "text": TEXT, "language": "en"}]
    )
    record_candidate_review_decision(
        ingestion_id, "r1", review_type="content", decision="approve",
        reviewer="reviewer", candidate_root=tmp_path / "candidates",
    )
    audit_path = package / "review_audit" / "events.jsonl"
    original = json.loads(audit_path.read_text(encoding="utf-8"))

    invalid_events = []
    bad_version = dict(original)
    bad_version["schema_version"] = "2.0"
    invalid_events.append((bad_version, "schema version"))

    bad_decision = dict(original)
    bad_decision["decision"] = "clear"
    invalid_events.append((bad_decision, "review decision"))

    bad_authority = dict(original)
    bad_authority["training_started"] = True
    invalid_events.append((bad_authority, "authorization flag"))

    for event, message in invalid_events:
        audit_path.write_text(json.dumps(event) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            read_candidate_review_audit(
                ingestion_id, candidate_root=tmp_path / "candidates"
            )

    audit_path.write_text(json.dumps(original) + "\n", encoding="utf-8")
    assert read_candidate_review_audit(
        ingestion_id, candidate_root=tmp_path / "candidates"
    )["status"] == "AUDIT_CHAIN_VALID"
