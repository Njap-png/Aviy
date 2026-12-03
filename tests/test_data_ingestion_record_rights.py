import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from aviy.data_ingestion.candidate_service import prepare_ingestion_candidates
from aviy.data_ingestion.record_rights import (
    RecordRightsError,
    assess_candidate_dataset_readiness,
    inspect_record_rights_reviews,
    read_candidate_rights_audit,
    record_candidate_rights_review,
)
from aviy.data_ingestion.review_service import (
    inspect_candidate_review_queue,
    record_candidate_review_decision,
)
from aviy.data_ingestion.service import intake_bytes

METADATA = {
    "source_id": "record_rights_test_source",
    "source_name": "Synthetic record rights source",
    "source_uri": "https://example.org/record-rights/",
    "revision": "test-revision-1",
    "license_id": "CC-BY-4.0",
    "license_evidence_uri": "https://example.org/record-rights/license",
    "terms_uri": "https://example.org/record-rights/terms",
    "attribution_text": "Synthetic test source attribution.",
    "rights_scope": "dataset_and_contents",
    "underlying_rights_status": "covered",
    "language": "en",
    "script": "Latn",
}
TEXT = (
    "This synthetic educational passage explains mathematics and software "
    "engineering concepts for record-level rights governance tests."
)
LICENSE_URI = "https://example.org/record-rights/record-license"
WORK_URI = "https://example.org/record-rights/underlying-work"


def _package(
    tmp_path: Path, *, with_provenance: bool = True, language: str = "en"
):
    ingestion_root = tmp_path / "ingestion"
    content = json.dumps(
        {"record_id": "record-1", "text": TEXT, "language": language}
    ).encode("utf-8") + b"\n"
    result = intake_bytes(
        "records.jsonl",
        content,
        METADATA,
        storage_root=ingestion_root,
        file_format="jsonl",
    )
    if with_provenance:
        provenance = {
            "schema_version": "1.0",
            "original_url": METADATA["source_uri"] + "records.jsonl",
            "rights_review_decision": "APPROVE_SCOPE",
            "rights_review_basis": "OPEN_LICENSE_CLAIM",
            "rights_review_human_only": True,
            "source_registry_metadata_fingerprint": "a" * 64,
            "source_registry_record_fingerprint": "b" * 64,
            "public_domain_status": "UNVERIFIED",
            "legal_rights_independently_verified": False,
            "records_approved_for_training": False,
            "tokenizer_training_authorized": False,
            "pretraining_authorized": False,
            "training_started": False,
        }
        run = ingestion_root / "runs" / result["ingestion_id"]
        (run / "url_retrieval_provenance.json").write_text(
            json.dumps(provenance), encoding="utf-8"
        )
    prepared = prepare_ingestion_candidates(
        result["ingestion_id"],
        ingestion_root=ingestion_root,
        output_root=tmp_path / "candidates",
    )
    return result["ingestion_id"], Path(prepared["output_directory"])


def _content_and_privacy_reviews(ingestion_id: str, root: Path):
    record_candidate_review_decision(
        ingestion_id,
        "record-1",
        review_type="content",
        decision="approve",
        reviewer="content-reviewer",
        candidate_root=root,
    )
    record_candidate_review_decision(
        ingestion_id,
        "record-1",
        review_type="privacy",
        decision="clear",
        reviewer="privacy-reviewer",
        candidate_root=root,
    )


def _record_rights(ingestion_id: str, root: Path, **overrides: Any):
    snapshots = {
        LICENSE_URI: b"Synthetic record-specific license evidence.",
        WORK_URI: b"Synthetic underlying work and rights evidence.",
    }
    arguments: dict[str, Any] = {
        "decision": "APPROVE_SCOPE",
        "reviewer": "rights-reviewer",
        "rights_basis": "OPEN_LICENSE_CLAIM",
        "permitted_uses": ["tokenizer_training", "supervised_finetuning"],
        "jurisdiction": "Synthetic test jurisdiction",
        "underlying_works_scope": "Only the synthetic work represented by record-1.",
        "rationale": (
            "Synthetic evidence reviewed for this record only; this is not a "
            "legal conclusion or public-domain determination."
        ),
        "evidence_snapshots": snapshots,
        "expected_sha256": {
            uri: hashlib.sha256(data).hexdigest()
            for uri, data in snapshots.items()
        },
        "candidate_root": root,
    }
    arguments.update(overrides)
    return record_candidate_rights_review(
        ingestion_id, "record-1", **arguments
    )


def test_record_rights_review_binds_content_source_and_evidence(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)

    result = _record_rights(ingestion_id, root)
    event = result["event"]
    assert event["candidate_content_sha256"]
    assert event["source_id"] == METADATA["source_id"]
    assert event["source_uri"] == METADATA["source_uri"]
    assert event["source_revision"] == METADATA["revision"]
    assert event["source_registry_record_fingerprint"] == "b" * 64
    assert event["source_registry_metadata_fingerprint"] == "a" * 64
    assert event["rights_basis"] == "OPEN_LICENSE_CLAIM"
    assert event["permitted_uses"] == ["supervised_finetuning", "tokenizer_training"]
    assert len(event["evidence"]) == 2
    assert result["formal_record_approval_performed"] is False
    assert result["tokenizer_training_authorized"] is False
    assert result["pretraining_authorized"] is False
    assert result["training_started"] is False

    audit = read_candidate_rights_audit(
        ingestion_id, candidate_root=root
    )
    assert audit["status"] == "RIGHTS_AUDIT_CHAIN_VALID"
    assert audit["event_count"] == 1


def test_rights_review_requires_source_registry_provenance(tmp_path):
    ingestion_id, _ = _package(tmp_path, with_provenance=False)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    with pytest.raises(RecordRightsError, match="source-registry retrieval provenance"):
        _record_rights(ingestion_id, root)


def test_rights_review_requires_source_level_approval(tmp_path):
    ingestion_id, package = _package(tmp_path)
    root = tmp_path / "candidates"
    report_path = package / "candidate_preparation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["url_retrieval_provenance"]["rights_review_decision"] = "HOLD"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    _content_and_privacy_reviews(ingestion_id, root)
    with pytest.raises(RecordRightsError, match="Source-level rights scope"):
        _record_rights(ingestion_id, root)


def test_rights_reviewer_must_be_independent_from_content_and_privacy(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    with pytest.raises(RecordRightsError, match="content reviewer"):
        _record_rights(ingestion_id, root, reviewer="content-reviewer")
    with pytest.raises(RecordRightsError, match="privacy reviewer"):
        _record_rights(ingestion_id, root, reviewer="privacy-reviewer")


def test_rights_review_requires_current_privacy_clearance(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    record_candidate_review_decision(
        ingestion_id, "record-1", review_type="content", decision="approve",
        reviewer="content-reviewer", candidate_root=root,
    )
    with pytest.raises(RecordRightsError, match="privacy clearance"):
        _record_rights(ingestion_id, root)


def test_record_rights_cannot_expand_source_review_basis(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    with pytest.raises(RecordRightsError, match="cannot exceed"):
        _record_rights(
            ingestion_id, root, rights_basis="PUBLIC_DOMAIN_CLAIM"
        )


def test_evidence_digest_mismatch_is_rejected_without_audit_event(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    with pytest.raises(RecordRightsError, match="SHA-256 mismatch"):
        _record_rights(
            ingestion_id, root,
            expected_sha256={LICENSE_URI: "0" * 64, WORK_URI: "1" * 64},
        )
    audit = read_candidate_rights_audit(ingestion_id, candidate_root=root)
    assert audit["event_count"] == 0


def test_rights_evidence_tampering_is_detected(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    event = _record_rights(ingestion_id, root)["event"]
    snapshot = root / ingestion_id / event["evidence"][0]["snapshot"]
    snapshot.write_bytes(b"tampered evidence")
    with pytest.raises(RecordRightsError, match="integrity failure"):
        read_candidate_rights_audit(ingestion_id, candidate_root=root)


def test_later_content_review_invalidates_record_rights_decision(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    _record_rights(ingestion_id, root)
    assert inspect_record_rights_reviews(
        ingestion_id, candidate_root=root
    )["record-1"]["review_status"] == "CURRENT"

    record_candidate_review_decision(
        ingestion_id, "record-1", review_type="content",
        decision="needs_review", reviewer="second-content-reviewer",
        candidate_root=root,
    )
    status = inspect_record_rights_reviews(
        ingestion_id, candidate_root=root
    )["record-1"]
    assert status["review_status"] == "STALE_OR_BLOCKED"
    assert status["decision"] == "PENDING"


def test_review_queue_exposes_record_rights_status_without_approval(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    _record_rights(ingestion_id, root)
    queue = inspect_candidate_review_queue(
        ingestion_id, candidate_root=root,
        registry_path=tmp_path / "no-corpus-registry.json",
    )
    record = queue["records"][0]
    assert record["rights_decision"] == "APPROVE_SCOPE"
    assert record["rights_review_status"] == "CURRENT"
    assert record["public_domain_status"] == "UNVERIFIED"
    assert record["candidate_approved_for_training"] is False
    assert queue["tokenizer_training_authorized"] is False
    assert queue["pretraining_authorized"] is False


def test_tokenizer_readiness_is_only_pre_authorization_assessment(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    _record_rights(ingestion_id, root)
    result = assess_candidate_dataset_readiness(
        ingestion_id, stage="tokenizer_training", candidate_root=root
    )
    assert result["all_record_pre_authorization_gates_passed"] is True
    assert result["separate_training_authority_required"] is True
    assert result["records"][0]["pre_authorization_gates_passed"] is True
    assert result["records_approved_for_training"] is False
    assert result["tokenizer_training_authorized"] is False
    assert result["training_started"] is False


def test_base_pretraining_readiness_stays_blocked_until_independent_pd_verification(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    _record_rights(ingestion_id, root)
    result = assess_candidate_dataset_readiness(
        ingestion_id, stage="base_pretraining", candidate_root=root
    )
    assert result["all_record_pre_authorization_gates_passed"] is False
    assert result["records"][0]["checks"]["source_public_domain_independently_verified"] is False
    assert result["public_domain_status"] == "UNVERIFIED"
    assert result["pretraining_authorized"] is False
    assert result["training_started"] is False


def test_rights_evidence_url_must_be_credential_free_https(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    snapshots = {
        "https://user:password@example.org/license": b"evidence",
    }
    with pytest.raises(RecordRightsError, match="HTTPS"):
        _record_rights(
            ingestion_id, root,
            evidence_snapshots=snapshots,
            expected_sha256={
                "https://user:password@example.org/license":
                    hashlib.sha256(b"evidence").hexdigest()
            },
        )


def test_hold_decision_is_audited_but_does_not_pass_readiness(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    _record_rights(ingestion_id, root, decision="HOLD")
    status = inspect_record_rights_reviews(
        ingestion_id, candidate_root=root
    )["record-1"]
    assert status["review_status"] == "CURRENT"
    assert status["decision"] == "HOLD"
    result = assess_candidate_dataset_readiness(
        ingestion_id, stage="tokenizer_training", candidate_root=root
    )
    assert result["all_record_pre_authorization_gates_passed"] is False
    assert result["tokenizer_training_authorized"] is False


def test_later_privacy_decision_invalidates_record_rights_decision(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    _record_rights(ingestion_id, root)
    record_candidate_review_decision(
        ingestion_id, "record-1", review_type="privacy",
        decision="flag", reviewer="second-privacy-reviewer",
        notes="New review requires follow-up.",
        candidate_root=root,
    )
    status = inspect_record_rights_reviews(
        ingestion_id, candidate_root=root
    )["record-1"]
    assert status["review_status"] == "STALE_OR_BLOCKED"
    assert status["decision"] == "PENDING"


def test_record_rights_scope_must_explicitly_include_training_stage(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    _record_rights(
        ingestion_id, root, permitted_uses=["supervised_finetuning"]
    )
    result = assess_candidate_dataset_readiness(
        ingestion_id, stage="tokenizer_training", candidate_root=root
    )
    assert result["all_record_pre_authorization_gates_passed"] is False
    assert result["records"][0]["checks"]["record_rights_scope_includes_stage"] is False
    assert result["tokenizer_training_authorized"] is False


def test_base_pretraining_cannot_be_in_record_scope_without_pd_claim(tmp_path):
    ingestion_id, _ = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    with pytest.raises(RecordRightsError, match="public-domain rights claim"):
        _record_rights(
            ingestion_id, root,
            permitted_uses=["base_pretraining", "tokenizer_training"],
        )


def test_non_english_candidate_cannot_pass_english_only_readiness(tmp_path):
    ingestion_id, _ = _package(tmp_path, language="sw")
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    _record_rights(ingestion_id, root)
    result = assess_candidate_dataset_readiness(
        ingestion_id, stage="tokenizer_training", candidate_root=root
    )
    assert result["all_record_pre_authorization_gates_passed"] is False
    assert result["records"][0]["checks"]["english_only_dataset_scope"] is False
    assert result["tokenizer_training_authorized"] is False


def test_candidate_report_change_invalidates_record_rights_decision(tmp_path):
    ingestion_id, package = _package(tmp_path)
    root = tmp_path / "candidates"
    _content_and_privacy_reviews(ingestion_id, root)
    _record_rights(ingestion_id, root)
    report_path = package / "candidate_preparation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["operator_note"] = "Changed after rights review."
    report_path.write_text(json.dumps(report), encoding="utf-8")
    status = inspect_record_rights_reviews(
        ingestion_id, candidate_root=root
    )["record-1"]
    assert status["review_status"] == "STALE_OR_BLOCKED"
    assert status["decision"] == "PENDING"
