from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from aviy.data_ingestion.candidate_service import prepare_ingestion_candidates
from aviy.data_ingestion.corpus_preparation import build_signed_corpus_manifest
from aviy.data_ingestion.record_rights import record_candidate_rights_review
from aviy.data_ingestion.review_service import record_candidate_review_decision
from aviy.data_ingestion.service import intake_bytes
from aviy.data_ingestion.source_registry import SourceRegistryStore
from aviy.data_ingestion.training_manifest import (
    inspect_training_readiness,
    verify_training_manifest,
)
from aviy.security.authentication import AuthenticationService
from aviy.training.authorization import (
    APPROVAL_KEY_ENV,
    TrainingApprovalAuthority,
)

_SOURCE = {
    "source_id": "m7_b7_synthetic_source",
    "source_name": "M7 B7 synthetic integration source",
    "source_uri": "https://datasets.example.org/m7-b7/release.jsonl",
    "revision": "synthetic-release-1",
    "license_id": "CC0-1.0",
    "license_evidence_uri": "https://datasets.example.org/m7-b7/license",
    "terms_uri": "https://datasets.example.org/m7-b7/terms",
    "attribution_text": "Synthetic test fixture; not a real source.",
    "rights_scope": "dataset_and_contents",
    "underlying_rights_status": "covered",
    "language": "en",
    "script": "Latn",
}
_RECORD_TEXT = (
    "This synthetic educational record describes deterministic software "
    "verification and provenance tracking for an isolated integration test."
)
_RECORD_LICENSE_URI = "https://datasets.example.org/m7-b7/record-license"
_UNDERLYING_WORK_URI = "https://datasets.example.org/m7-b7/underlying-work"


@pytest.fixture
def m7_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Build a real temporary M7 evidence chain; all evidence is synthetic."""
    authentication = AuthenticationService(
        tmp_path / "identity" / "auth.sqlite3",
        b"m7-b7-authentication-test-key-at-least-32-bytes",
    )
    authentication.register("source-registrant", "Synthetic-password-123!", ["admin"])
    authentication.register("source-reviewer", "Synthetic-password-456!", ["admin"])
    tokens = {
        name: authentication.authenticate(name, password)
        for name, password in (
            ("source-registrant", "Synthetic-password-123!"),
            ("source-reviewer", "Synthetic-password-456!"),
        )
    }
    store_root = tmp_path / "source-registry"
    store = SourceRegistryStore(store_root, authentication)
    store.register_source(_SOURCE, tokens["source-registrant"])

    source_snapshots = {
        _SOURCE["license_evidence_uri"]: b"Synthetic source license snapshot.",
        _SOURCE["terms_uri"]: b"Synthetic source terms snapshot.",
    }
    store.record_rights_review(
        _SOURCE["source_id"],
        token=tokens["source-reviewer"],
        decision="APPROVE_SCOPE",
        rights_basis="OPEN_LICENSE_CLAIM",
        jurisdiction="Synthetic test jurisdiction",
        underlying_works_scope="Synthetic fixture only; no real works are represented.",
        rationale=(
            "Synthetic integration fixture review. This is not legal advice, "
            "a legal determination, or a public-domain verification."
        ),
        evidence=source_snapshots,
        expected_sha256={
            uri: hashlib.sha256(data).hexdigest()
            for uri, data in source_snapshots.items()
        },
    )
    source = store.get_source(_SOURCE["source_id"])
    provenance = {
        "schema_version": "1.0",
        "original_url": _SOURCE["source_uri"],
        "rights_review_decision": "APPROVE_SCOPE",
        "rights_review_basis": "OPEN_LICENSE_CLAIM",
        "rights_review_human_only": True,
        "source_registry_metadata_fingerprint": source["metadata_fingerprint"],
        "source_registry_record_fingerprint": source["record_fingerprint"],
        "public_domain_status": "UNVERIFIED",
        "legal_rights_independently_verified": False,
        "records_approved_for_training": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "training_started": False,
    }

    ingestion_root = tmp_path / "ingestion"
    intake = intake_bytes(
        "synthetic.jsonl",
        (
            json.dumps({
                "record_id": "m7-b7-record-1",
                "text": _RECORD_TEXT,
                "language": "en",
            }) + "\n"
        ).encode("utf-8"),
        _SOURCE,
        storage_root=ingestion_root,
        file_format="jsonl",
        retrieval_provenance=provenance,
    )
    ingestion_id = intake["ingestion_id"]
    candidate_root = tmp_path / "candidate-reviews"
    prepare_ingestion_candidates(
        ingestion_id,
        ingestion_root=ingestion_root,
        output_root=candidate_root,
    )
    record_candidate_review_decision(
        ingestion_id,
        "m7-b7-record-1",
        review_type="content",
        decision="approve",
        reviewer="content-reviewer",
        candidate_root=candidate_root,
    )
    record_candidate_review_decision(
        ingestion_id,
        "m7-b7-record-1",
        review_type="privacy",
        decision="clear",
        reviewer="privacy-reviewer",
        candidate_root=candidate_root,
    )

    record_snapshots = {
        _RECORD_LICENSE_URI: b"Synthetic record license snapshot.",
        _UNDERLYING_WORK_URI: b"Synthetic underlying-work snapshot.",
    }
    record_candidate_rights_review(
        ingestion_id,
        "m7-b7-record-1",
        decision="APPROVE_SCOPE",
        reviewer="record-rights-reviewer",
        rights_basis="OPEN_LICENSE_CLAIM",
        permitted_uses=["tokenizer_training", "supervised_finetuning"],
        jurisdiction="Synthetic test jurisdiction",
        underlying_works_scope="Only this synthetic test record.",
        rationale=(
            "Synthetic record-level rights evidence for integration testing; "
            "not a legal conclusion or public-domain determination."
        ),
        evidence_snapshots=record_snapshots,
        expected_sha256={
            uri: hashlib.sha256(data).hexdigest()
            for uri, data in record_snapshots.items()
        },
        candidate_root=candidate_root,
    )

    manifest_key = b"m7-b7-manifest-signing-key-32-bytes-minimum"
    manifest_key_id = "m7-b7-synthetic-test-key"
    monkeypatch.setenv("AVIY_CORPUS_MANIFEST_SIGNING_KEY", manifest_key.hex())
    monkeypatch.setenv("AVIY_CORPUS_MANIFEST_SIGNING_KEY_ID", manifest_key_id)
    manifest_path = tmp_path / "prepared-corpus.manifest.json"
    build_signed_corpus_manifest(
        ingestion_id,
        output_path=manifest_path,
        candidate_root=candidate_root,
        signing_key=manifest_key,
        key_id=manifest_key_id,
    )

    authority_registry = tmp_path / "training-source-registry.json"
    authority_registry.write_text(
        json.dumps({
            "schema_version": "1.0",
            "sources": [{
                "source_id": _SOURCE["source_id"],
                "source_name": _SOURCE["source_name"],
                "source_uri": _SOURCE["source_uri"],
                "revision": _SOURCE["revision"],
                "license_id": _SOURCE["license_id"],
                "approval_status": "approved",
                "license_status": "approved",
                "training_allowed": True,
            }],
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv(APPROVAL_KEY_ENV, (b"m7-b7-approval-signing-key-32-bytes").hex())
    authority = TrainingApprovalAuthority(
        tmp_path / "approvals" / "approvals.sqlite3",
        authentication=authentication,
        trusted_approvers={"synthetic-approver": ["sft_approver"]},
        source_registry=authority_registry,
        corpus_manifest=manifest_path,
        evidence_root=tmp_path / "approval-evidence",
        audit_head=tmp_path / "protected-audit" / "head.json",
        candidate_root=candidate_root,
        source_registry_store_root=store_root,
    )
    return {
        "authentication": authentication,
        "store_root": store_root,
        "candidate_root": candidate_root,
        "manifest_path": manifest_path,
        "authority": authority,
        "package": candidate_root / ingestion_id,
    }


def test_real_signed_package_verifies_for_permitted_stages(
    m7_package: dict[str, Any],
) -> None:
    for stage in ("tokenizer_training", "supervised_finetuning"):
        verified = verify_training_manifest(
            m7_package["manifest_path"],
            stage=stage,
            candidate_root=m7_package["candidate_root"],
            source_registry_store_root=m7_package["store_root"],
            authentication=m7_package["authentication"],
        )
        assert verified["status"] == "M7_TRAINING_MANIFEST_VERIFIED"
        assert verified["record_count"] == 1
        assert verified["stage"] == stage
        assert verified["training_authorized"] is False
        assert verified["training_started"] is False


def test_real_training_authority_builds_stage_bound_m7_scope(
    m7_package: dict[str, Any],
) -> None:
    scope = m7_package["authority"].build_scope(
        stage="supervised_finetuning",
        dataset_fingerprint="a" * 64,
        tokenizer_fingerprint="b" * 64,
        training_configuration={"optimizer": "synthetic", "batch_size": 1},
    )
    assert scope.stage == "supervised_finetuning"
    assert scope.corpus_manifest_fingerprint
    assert scope.source_registry_fingerprint


def test_live_source_registry_tampering_blocks_real_authority_scope(
    m7_package: dict[str, Any],
) -> None:
    source_path = (
        m7_package["store_root"] / "sources" / "m7_b7_synthetic_source.json"
    )
    document = json.loads(source_path.read_text(encoding="utf-8"))
    document["metadata"]["license_id"] = "ALTERED"
    source_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(PermissionError, match="source-registry record|fingerprint"):
        m7_package["authority"].build_scope(
            stage="supervised_finetuning",
            dataset_fingerprint="a" * 64,
            tokenizer_fingerprint="b" * 64,
            training_configuration={"optimizer": "synthetic"},
        )


def test_candidate_artifact_tampering_invalidates_signed_manifest(
    m7_package: dict[str, Any],
) -> None:
    candidate = m7_package["package"] / "english_candidates.jsonl"
    candidate.write_text(candidate.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="manifest|candidate|evidence"):
        verify_training_manifest(
            m7_package["manifest_path"],
            stage="supervised_finetuning",
            candidate_root=m7_package["candidate_root"],
            source_registry_store_root=m7_package["store_root"],
            authentication=m7_package["authentication"],
        )


def test_record_rights_evidence_snapshot_tampering_fails_closed(
    m7_package: dict[str, Any],
) -> None:
    audit = m7_package["package"] / "rights_review_audit" / "events.jsonl"
    event = json.loads(audit.read_text(encoding="utf-8").splitlines()[0])
    snapshot = m7_package["package"] / event["evidence"][0]["snapshot"]
    snapshot.write_bytes(b"tampered synthetic evidence")
    with pytest.raises(PermissionError, match="manifest|rights|evidence"):
        verify_training_manifest(
            m7_package["manifest_path"],
            stage="supervised_finetuning",
            candidate_root=m7_package["candidate_root"],
            source_registry_store_root=m7_package["store_root"],
            authentication=m7_package["authentication"],
        )


def test_stage_mismatch_keeps_base_blocked(
    m7_package: dict[str, Any],
) -> None:
    with pytest.raises(PermissionError, match="do not permit requested stage"):
        verify_training_manifest(
            m7_package["manifest_path"],
            stage="base_pretraining",
            candidate_root=m7_package["candidate_root"],
            source_registry_store_root=m7_package["store_root"],
            authentication=m7_package["authentication"],
        )


def test_readiness_is_read_only_for_real_evidence_package(
    m7_package: dict[str, Any],
) -> None:
    manifest_before = m7_package["manifest_path"].read_bytes()
    source_before = (
        m7_package["store_root"] / "sources" / "m7_b7_synthetic_source.json"
    ).read_bytes()
    audit_before = (
        m7_package["package"] / "rights_review_audit" / "events.jsonl"
    ).read_bytes()
    approval_events_before = m7_package["authority"].audit_history()
    report = inspect_training_readiness(
        m7_package["manifest_path"],
        candidate_root=m7_package["candidate_root"],
        source_registry_store_root=m7_package["store_root"],
        authentication=m7_package["authentication"],
    )
    assert report["training_authorized"] is False
    assert report["training_started"] is False
    assert report["training_approval_authority"]["status"] == "not_issued_by_readiness_report"
    assert report["stages"]["base_pretraining"]["status"] == "blocked"
    assert m7_package["manifest_path"].read_bytes() == manifest_before
    assert (
        m7_package["store_root"] / "sources" / "m7_b7_synthetic_source.json"
    ).read_bytes() == source_before
    assert (
        m7_package["package"] / "rights_review_audit" / "events.jsonl"
    ).read_bytes() == audit_before
    assert m7_package["authority"].audit_history() == approval_events_before


def test_source_registry_evidence_snapshot_tampering_blocks_scope(
    m7_package: dict[str, Any],
) -> None:
    source_path = (
        m7_package["store_root"] / "sources" / "m7_b7_synthetic_source.json"
    )
    document = json.loads(source_path.read_text(encoding="utf-8"))
    snapshot = m7_package["store_root"] / document["rights_review"]["evidence"][0]["snapshot"]
    snapshot.write_bytes(b"tampered source evidence")
    with pytest.raises(PermissionError, match="evidence|snapshot"):
        m7_package["authority"].build_scope(
            stage="supervised_finetuning",
            dataset_fingerprint="a" * 64,
            tokenizer_fingerprint="b" * 64,
            training_configuration={"optimizer": "synthetic"},
        )


def test_manifest_signature_tampering_fails_closed(
    m7_package: dict[str, Any],
) -> None:
    document = json.loads(m7_package["manifest_path"].read_text(encoding="utf-8"))
    document["signature"] = "0" * 64
    m7_package["manifest_path"].write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(PermissionError, match="signature|manifest"):
        verify_training_manifest(
            m7_package["manifest_path"],
            stage="supervised_finetuning",
            candidate_root=m7_package["candidate_root"],
            source_registry_store_root=m7_package["store_root"],
            authentication=m7_package["authentication"],
        )
