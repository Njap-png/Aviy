import hashlib
import json

import pytest

from aviy.data_ingestion import acquisition_control
from aviy.data_ingestion.acquisition_control import (
    AcquisitionControlStore,
    AcquisitionError,
    AcquisitionLimits,
    AcquisitionManifest,
    AcquisitionPolicy,
    ManifestEntry,
)
from aviy.data_ingestion.source_registry import SourceRegistryStore
from aviy.security.authentication import AuthenticationService, AuthorizationError


@pytest.fixture
def state(tmp_path):
    auth = AuthenticationService(tmp_path / "auth.sqlite3", b"acquisition-test-signing-key-at-least-32-bytes")
    auth.register("admin", "Strong-test-password-123", ["admin"])
    auth.register("reader", "Strong-test-password-123", ["user"])
    admin = auth.authenticate("admin", "Strong-test-password-123")
    reader = auth.authenticate("reader", "Strong-test-password-123")
    return AcquisitionControlStore(tmp_path / "state", auth), admin, reader


def policy(version="1", sources=("source-one", "source-two")):
    return AcquisitionPolicy("aviy-acquisition", version, sources, ("datasets.example.org",), AcquisitionLimits(1024, 2048, 2, 100))


def entry(source="source-one", url="https://datasets.example.org/one.jsonl"):
    payload = b'{"text":"synthetic fixture"}\n'
    return ManifestEntry(source, url, "revision-abc123", hashlib.sha256(payload).hexdigest(), len(payload), "jsonl", 1)


def test_policy_is_admin_only_and_durable(state):
    store, admin, reader = state
    with pytest.raises(AuthorizationError):
        store.save_policy(policy(), reader)
    saved = store.save_policy(policy(), admin)
    assert store.load_policy()["fingerprint"] == saved["fingerprint"]


def test_policy_mutation_requires_version_bump(state):
    store, admin, _ = state
    store.save_policy(policy(), admin)
    with pytest.raises(AcquisitionError, match="incremented version"):
        store.save_policy(policy(sources=("source-one",)), admin)


def test_manifest_enforces_allowlist_and_persists_fingerprint(state):
    store, admin, _ = state
    policy_doc = store.save_policy(policy(), admin)
    with pytest.raises(AcquisitionError, match="outside"):
        store.save_manifest(AcquisitionManifest("bad", "1", (entry("unknown"),)), admin)
    manifest = AcquisitionManifest("good", "1", (entry(),))
    saved = store.save_manifest(manifest, admin)
    assert saved["fingerprint"] == manifest.fingerprint
    assert saved["policy_fingerprint"] == policy_doc["fingerprint"]


@pytest.mark.parametrize("url", [
    "http://datasets.example.org/a.jsonl",
    "https://user:pass@datasets.example.org/a.jsonl",
    "https://datasets.example.org/a.jsonl#fragment",
])
def test_manifest_rejects_unsafe_urls(url):
    with pytest.raises(AcquisitionError):
        ManifestEntry("source-one", url, "rev", "a" * 64, 20, "jsonl", 1)


def test_run_resumes_and_mismatch_is_durable_failure(state):
    store, admin, _ = state
    store.save_policy(policy(), admin)
    item = entry()
    store.save_manifest(AcquisitionManifest("manifest", "1", (item,)), admin)
    run = store.create_run("manifest", "1", admin)
    assert store.create_run("manifest", "1", admin)["run_id"] == run["run_id"]
    with pytest.raises(AcquisitionError, match="mismatched"):
        store.update_item(run["run_id"], 0, actual_sha256="0" * 64, actual_bytes=item.expected_bytes, token=admin)
    failed = store.get_run(run["run_id"])
    assert failed["status"] == "FAILED"
    assert failed["training_started"] is False


def test_completed_item_is_idempotent_and_terminal(state):
    store, admin, _ = state
    store.save_policy(policy(), admin)
    item = entry()
    store.save_manifest(AcquisitionManifest("manifest", "1", (item,)), admin)
    run = store.create_run("manifest", "1", admin)
    completed = store.update_item(run["run_id"], 0, actual_sha256=item.expected_sha256, actual_bytes=item.expected_bytes, token=admin)
    assert completed["status"] == "COMPLETED"
    assert store.update_item(run["run_id"], 0, actual_sha256=item.expected_sha256, actual_bytes=item.expected_bytes, token=admin)["status"] == "COMPLETED"
    with pytest.raises(AcquisitionError, match="Terminal"):
        store.update_item(run["run_id"], 0, actual_sha256="f" * 64, actual_bytes=item.expected_bytes, token=admin)


def test_policy_fingerprint_detects_tampering(state):
    store, admin, _ = state
    store.save_policy(policy(), admin)
    document = store.load_policy()
    document["policy"]["allowed_source_ids"] = ["attacker"]
    store.policy_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(AcquisitionError, match="fingerprint"):
        store.load_policy()


def _execution_metadata(url):
    return {
        "source_id": "source-one",
        "source_name": "Synthetic manifest execution",
        "source_uri": url,
        "revision": "revision-abc123",
        "license_id": "CC0-1.0",
        "license_evidence_uri": "https://datasets.example.org/license",
        "terms_uri": "https://datasets.example.org/terms",
        "attribution_text": "Synthetic test fixture.",
        "rights_scope": "dataset_and_contents",
        "underlying_rights_status": "covered",
        "language": "en",
        "script": "Latn",
    }


def _approved_registry(tmp_path, store, admin, url):
    auth = store.authentication
    auth.register("rights-reviewer", "Strong-review-password-456", ["admin"])
    reviewer = auth.authenticate("rights-reviewer", "Strong-review-password-456")
    registry = SourceRegistryStore(tmp_path / "source-registry", auth)
    metadata = _execution_metadata(url)
    registry.register_source(metadata, admin)
    evidence = {
        metadata["license_evidence_uri"]: b"synthetic license evidence snapshot",
        metadata["terms_uri"]: b"synthetic terms evidence snapshot",
    }
    registry.record_rights_review(
        "source-one",
        token=reviewer,
        decision="APPROVE_SCOPE",
        rights_basis="OPEN_LICENSE_CLAIM",
        jurisdiction="Kenya",
        underlying_works_scope="Synthetic test fixture; dataset and underlying content.",
        rationale="Synthetic evidence fixtures reviewed for registry integration tests only.",
        evidence=evidence,
        expected_sha256={uri: hashlib.sha256(data).hexdigest() for uri, data in evidence.items()},
    )
    return registry


def test_execute_run_verifies_manifest_before_intake(tmp_path, monkeypatch, state):
    from aviy.data_ingestion import service

    store, admin, _ = state
    url = "https://datasets.example.org/one.jsonl"
    payload = (
        json.dumps({
            "text": (
                "Synthetic educational text used to test manifest retrieval "
                "verification before the Aviy intake pipeline is invoked."
            )
        }) + "\n"
    ).encode()
    item = ManifestEntry(
        "source-one",
        url,
        "revision-abc123",
        hashlib.sha256(payload).hexdigest(),
        len(payload),
        "jsonl",
        1,
    )
    store.save_policy(policy(), admin)
    store.save_manifest(AcquisitionManifest("execute", "1", (item,)), admin)
    run = store.create_run("execute", "1", admin)
    registry = _approved_registry(tmp_path, store, admin, url)
    monkeypatch.setattr(
        acquisition_control,
        "_download",
        lambda requested_url, allowed_hosts, timeout: (
            payload,
            requested_url,
            "application/x-ndjson",
        ),
    )
    monkeypatch.setattr(
        service,
        "run_batch",
        lambda *args, **kwargs: {"status": "COMPLETED"},
    )

    result = store.execute_run(
        run["run_id"],
        source_registry=registry,
        token=admin,
        storage_root=tmp_path / "ingestion",
    )

    assert result["status"] == "COMPLETED"
    assert result["items"][0]["status"] == "COMPLETED"
    assert result["items"][0]["ingestion_id"]
    provenance_path = (
        tmp_path
        / "ingestion"
        / "runs"
        / result["items"][0]["ingestion_id"]
        / "url_retrieval_provenance.json"
    )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert provenance["sha256"] == item.expected_sha256
    assert provenance["declared_source_revision"] == item.revision
    assert provenance["source_revision_independently_verified"] is False
    assert provenance["public_domain_status"] == "UNVERIFIED"
    assert provenance["rights_review_decision"] == "APPROVE_SCOPE"
    assert provenance["rights_reviewed_by"] == "rights-reviewer"
    assert len(provenance["rights_evidence"]) == 2
    assert len(provenance["rights_review_history"]) == 1
    assert provenance["records_approved_for_training"] is False
    assert provenance["tokenizer_training_authorized"] is False
    assert provenance["pretraining_authorized"] is False
    assert provenance["training_started"] is False


def test_execute_run_hash_mismatch_never_calls_intake(tmp_path, monkeypatch, state):
    store, admin, _ = state
    url = "https://datasets.example.org/one.jsonl"
    expected = b'{"text":"expected fixture"}\\n'
    received = b'{"text":"different fixture"}\\n'
    item = ManifestEntry(
        "source-one",
        url,
        "revision-abc123",
        hashlib.sha256(expected).hexdigest(),
        len(expected),
        "jsonl",
        1,
    )
    store.save_policy(policy(), admin)
    store.save_manifest(AcquisitionManifest("mismatch", "1", (item,)), admin)
    run = store.create_run("mismatch", "1", admin)
    registry = _approved_registry(tmp_path, store, admin, url)
    monkeypatch.setattr(
        acquisition_control,
        "_download",
        lambda requested_url, allowed_hosts, timeout: (
            received,
            requested_url,
            "application/x-ndjson",
        ),
    )

    def intake_must_not_run(*args, **kwargs):
        raise AssertionError("intake must not run for a hash mismatch")

    monkeypatch.setattr(acquisition_control, "intake_bytes", intake_must_not_run)
    with pytest.raises(AcquisitionError, match="mismatched manifest"):
        store.execute_run(
            run["run_id"],
            source_registry=registry,
            token=admin,
            storage_root=tmp_path / "ingestion",
        )

    failed = store.get_run(run["run_id"])
    assert failed["status"] == "FAILED"
    assert failed["items"][0]["status"] == "FAILED"
    assert not (tmp_path / "ingestion").exists()


def test_execute_run_holds_unreviewed_registry_source_before_download(tmp_path, monkeypatch, state):
    store, admin, _ = state
    url = "https://datasets.example.org/one.jsonl"
    item = entry()
    store.save_policy(policy(), admin)
    store.save_manifest(AcquisitionManifest("unreviewed", "1", (item,)), admin)
    run = store.create_run("unreviewed", "1", admin)
    registry = SourceRegistryStore(tmp_path / "source-registry", store.authentication)
    registry.register_source(_execution_metadata(url), admin)

    def download_must_not_run(*args, **kwargs):
        raise AssertionError("download must not run for an unreviewed source")

    monkeypatch.setattr(acquisition_control, "_download", download_must_not_run)
    with pytest.raises(AcquisitionError, match="rights review blocked"):
        store.execute_run(
            run["run_id"],
            source_registry=registry,
            token=admin,
            storage_root=tmp_path / "ingestion",
        )

    failed = store.get_run(run["run_id"])
    assert failed["status"] == "FAILED"
    assert failed["items"][0]["status"] == "FAILED"
    assert not (tmp_path / "ingestion").exists()


def test_execute_run_rechecks_rights_review_before_intake(tmp_path, monkeypatch, state):
    store, admin, _ = state
    url = "https://datasets.example.org/one.jsonl"
    payload = (
        json.dumps({
            "text": (
                "Synthetic educational text used to test source rights review "
                "revalidation immediately before Aviy ingestion."
            )
        }) + "\n"
    ).encode()
    item = ManifestEntry(
        "source-one",
        url,
        "revision-abc123",
        hashlib.sha256(payload).hexdigest(),
        len(payload),
        "jsonl",
        1,
    )
    store.save_policy(policy(), admin)
    store.save_manifest(AcquisitionManifest("review-change", "1", (item,)), admin)
    run = store.create_run("review-change", "1", admin)
    registry = _approved_registry(tmp_path, store, admin, url)
    reviewer = store.authentication.authenticate(
        "rights-reviewer", "Strong-review-password-456"
    )

    def download_then_hold(requested_url, allowed_hosts, timeout):
        metadata = _execution_metadata(url)
        evidence = {
            metadata["license_evidence_uri"]: b"synthetic license evidence snapshot",
            metadata["terms_uri"]: b"synthetic terms evidence snapshot",
        }
        registry.record_rights_review(
            "source-one",
            token=reviewer,
            decision="HOLD",
            rights_basis="OPEN_LICENSE_CLAIM",
            jurisdiction="Kenya",
            underlying_works_scope="Synthetic test fixture; dataset and underlying content.",
            rationale="The reviewer identified a conflict requiring further evidence review.",
            evidence=evidence,
            expected_sha256={uri: hashlib.sha256(data).hexdigest() for uri, data in evidence.items()},
        )
        return payload, requested_url, "application/x-ndjson"

    monkeypatch.setattr(acquisition_control, "_download", download_then_hold)
    with pytest.raises(AcquisitionError, match="rights review changed"):
        store.execute_run(
            run["run_id"],
            source_registry=registry,
            token=admin,
            storage_root=tmp_path / "ingestion",
        )
    failed = store.get_run(run["run_id"])
    assert failed["status"] == "FAILED"
    assert not (tmp_path / "ingestion").exists()


def test_create_run_rejects_tampered_manifest(state):
    store, admin, _ = state
    store.save_policy(policy(), admin)
    store.save_manifest(
        AcquisitionManifest("tampered", "1", (entry(),)),
        admin,
    )
    manifest_path = store.manifest_dir / "tampered-1.json"
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    document["entries"][0]["url"] = "https://datasets.example.org/other.jsonl"
    manifest_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(AcquisitionError, match="Manifest fingerprint"):
        store.create_run("tampered", "1", admin)
