import hashlib
import json

import pytest

from aviy.data_ingestion.source_registry import SourceRegistryError, SourceRegistryStore
from aviy.security.authentication import AuthenticationService, AuthorizationError


@pytest.fixture
def registry_state(tmp_path):
    auth = AuthenticationService(tmp_path / "auth.sqlite3", b"source-registry-test-signing-key-at-least-32-bytes")
    for username in ("registrant", "reviewer"):
        auth.register(username, "Strong-test-password-123", ["admin"])
    auth.register("reader", "Strong-test-password-123", ["user"])
    tokens = {
        username: auth.authenticate(username, "Strong-test-password-123")
        for username in ("registrant", "reviewer", "reader")
    }
    return SourceRegistryStore(tmp_path / "registry", auth), tokens


def metadata():
    return {
        "source_id": "sample-source",
        "source_name": "Synthetic source registry fixture",
        "source_uri": "https://datasets.example.org/releases/v1/data.jsonl",
        "revision": "release-v1",
        "license_id": "CC0-1.0",
        "license_evidence_uri": "https://datasets.example.org/license",
        "terms_uri": "https://datasets.example.org/terms",
        "attribution_text": "Synthetic fixture.",
        "rights_scope": "dataset_and_contents",
        "underlying_rights_status": "covered",
        "language": "en",
        "script": "Latn",
    }


def evidence_for(source_metadata=None):
    source_metadata = source_metadata or metadata()
    return {
        source_metadata["license_evidence_uri"]: b"synthetic license document snapshot",
        source_metadata["terms_uri"]: b"synthetic terms document snapshot",
    }


def review(registry, tokens, *, decision="APPROVE_SCOPE", evidence=None):
    snapshots = evidence or evidence_for()
    return registry.record_rights_review(
        "sample-source",
        token=tokens["reviewer"],
        decision=decision,
        rights_basis="OPEN_LICENSE_CLAIM",
        jurisdiction="Kenya",
        underlying_works_scope="Dataset and underlying content as described by the source evidence.",
        rationale="Human reviewer inspected the retained license and terms snapshots for the stated scope.",
        evidence=snapshots,
        expected_sha256={uri: hashlib.sha256(data).hexdigest() for uri, data in snapshots.items()},
    )


def test_registration_is_admin_only_and_immutable(registry_state):
    registry, tokens = registry_state
    with pytest.raises(AuthorizationError):
        registry.register_source(metadata(), tokens["reader"])
    created = registry.register_source(metadata(), tokens["registrant"])
    assert created["registry_status"] == "UNREVIEWED"
    assert registry.register_source(metadata(), tokens["registrant"])["metadata_fingerprint"] == created["metadata_fingerprint"]
    changed = metadata()
    changed["revision"] = "release-v2"
    with pytest.raises(SourceRegistryError, match="immutable"):
        registry.register_source(changed, tokens["registrant"])



def test_rights_review_is_admin_only(registry_state):
    registry, tokens = registry_state
    registry.register_source(metadata(), tokens["registrant"])
    snapshots = evidence_for()
    with pytest.raises(AuthorizationError):
        registry.record_rights_review(
            "sample-source",
            token=tokens["reader"],
            decision="APPROVE_SCOPE",
            rights_basis="OPEN_LICENSE_CLAIM",
            jurisdiction="Kenya",
            underlying_works_scope="Dataset and underlying content.",
            rationale="Human review rationale with enough detail.",
            evidence=snapshots,
            expected_sha256={uri: hashlib.sha256(data).hexdigest() for uri, data in snapshots.items()},
        )


def test_review_requires_independent_reviewer_and_both_evidence_snapshots(registry_state):
    registry, tokens = registry_state
    registry.register_source(metadata(), tokens["registrant"])
    snapshots = evidence_for()
    with pytest.raises(SourceRegistryError, match="different"):
        registry.record_rights_review(
            "sample-source",
            token=tokens["registrant"],
            decision="APPROVE_SCOPE",
            rights_basis="OPEN_LICENSE_CLAIM",
            jurisdiction="Kenya",
            underlying_works_scope="Dataset and underlying content.",
            rationale="Human review rationale with enough detail.",
            evidence=snapshots,
            expected_sha256={uri: hashlib.sha256(data).hexdigest() for uri, data in snapshots.items()},
        )
    with pytest.raises(SourceRegistryError, match="both"):
        registry.record_rights_review(
            "sample-source",
            token=tokens["reviewer"],
            decision="APPROVE_SCOPE",
            rights_basis="OPEN_LICENSE_CLAIM",
            jurisdiction="Kenya",
            underlying_works_scope="Dataset and underlying content.",
            rationale="Human review rationale with enough detail.",
            evidence={next(iter(snapshots)): next(iter(snapshots.values()))},
            expected_sha256={next(iter(snapshots)): hashlib.sha256(next(iter(snapshots.values()))).hexdigest()},
        )


def test_evidence_hash_mismatch_is_rejected(registry_state):
    registry, tokens = registry_state
    registry.register_source(metadata(), tokens["registrant"])
    snapshots = evidence_for()
    with pytest.raises(SourceRegistryError, match="SHA-256 mismatch"):
        registry.record_rights_review(
            "sample-source",
            token=tokens["reviewer"],
            decision="APPROVE_SCOPE",
            rights_basis="OPEN_LICENSE_CLAIM",
            jurisdiction="Kenya",
            underlying_works_scope="Dataset and underlying content.",
            rationale="Human review rationale with enough detail.",
            evidence=snapshots,
            expected_sha256={uri: "0" * 64 for uri in snapshots},
        )


@pytest.mark.parametrize(("decision", "expected_status"), [
    ("HOLD", "HOLD"),
    ("REJECT", "REJECTED"),
    ("CONFLICT", "CONFLICT"),
])
def test_unresolved_or_conflicting_rights_never_resolve_for_acquisition(registry_state, decision, expected_status):
    registry, tokens = registry_state
    registry.register_source(metadata(), tokens["registrant"])
    reviewed = review(registry, tokens, decision=decision)
    assert reviewed["registry_status"] == expected_status
    with pytest.raises(SourceRegistryError, match="held"):
        registry.resolve_for_acquisition(
            "sample-source",
            source_uri=metadata()["source_uri"],
            revision=metadata()["revision"],
        )


def test_approved_scope_requires_exact_manifest_identity_and_keeps_training_closed(registry_state, tmp_path):
    registry, tokens = registry_state
    registry.register_source(metadata(), tokens["registrant"])
    reviewed = review(registry, tokens)
    assert reviewed["registry_status"] == "RIGHTS_SCOPE_REVIEWED"
    assert reviewed["rights_review"]["legal_rights_independently_verified"] is False
    assert reviewed["rights_review"]["public_domain_status"] == "UNVERIFIED"
    assert all(value is False for value in reviewed["training_authorizations"].values())
    resolved = registry.resolve_for_acquisition(
        "sample-source",
        source_uri=metadata()["source_uri"],
        revision=metadata()["revision"],
    )
    assert resolved == metadata()
    with pytest.raises(SourceRegistryError, match="does not match"):
        registry.resolve_for_acquisition(
            "sample-source",
            source_uri=metadata()["source_uri"],
            revision="unregistered-revision",
        )
    evidence_files = list((tmp_path / "registry" / "evidence").rglob("*.evidence"))
    assert len(evidence_files) == 2
    for path in evidence_files:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == path.stem


def test_registry_detects_metadata_tampering(registry_state):
    registry, tokens = registry_state
    registry.register_source(metadata(), tokens["registrant"])
    path = registry.sources_dir / "sample-source.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["metadata"]["license_id"] = "CC-BY-4.0"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(SourceRegistryError, match="fingerprint"):
        registry.get_source("sample-source")


def test_rights_review_record_tampering_is_detected(registry_state):
    registry, tokens = registry_state
    registry.register_source(metadata(), tokens["registrant"])
    review(registry, tokens)
    path = registry.sources_dir / "sample-source.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["rights_review"]["decision"] = "CONFLICT"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(SourceRegistryError, match="record fingerprint"):
        registry.get_source("sample-source")




def test_retained_evidence_snapshot_tampering_is_detected(registry_state):
    registry, tokens = registry_state
    registry.register_source(metadata(), tokens["registrant"])
    review(registry, tokens)
    path = registry.sources_dir / "sample-source.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    snapshot = registry.root / document["rights_review"]["evidence"][0]["snapshot"]
    snapshot.write_bytes(b"altered evidence content")
    with pytest.raises(SourceRegistryError, match="snapshot integrity"):
        registry.get_source("sample-source")


def test_rights_review_history_preserves_decisions(registry_state):
    registry, tokens = registry_state
    registry.register_source(metadata(), tokens["registrant"])
    review(registry, tokens, decision="APPROVE_SCOPE")
    held = review(registry, tokens, decision="HOLD")
    assert len(held["rights_review_history"]) == 2
    assert held["rights_review_history"][0]["decision"] == "APPROVE_SCOPE"
    assert held["rights_review_history"][1]["decision"] == "HOLD"
    assert held["rights_review"] == held["rights_review_history"][-1]
    with pytest.raises(SourceRegistryError, match="held"):
        registry.resolve_for_acquisition(
            "sample-source",
            source_uri=metadata()["source_uri"],
            revision=metadata()["revision"],
        )


def test_review_rejects_path_traversal_source_id(registry_state):
    registry, tokens = registry_state
    with pytest.raises(SourceRegistryError, match="Invalid source ID"):
        registry.record_rights_review(
            "../outside",
            token=tokens["reviewer"],
            decision="HOLD",
            rights_basis="OPEN_LICENSE_CLAIM",
            jurisdiction="Kenya",
            underlying_works_scope="Dataset and underlying content.",
            rationale="Human review rationale with enough detail.",
            evidence={},
            expected_sha256={},
        )
