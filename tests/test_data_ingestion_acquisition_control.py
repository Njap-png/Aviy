import hashlib
import json

import pytest

from aviy.data_ingestion.acquisition_control import (
    AcquisitionControlStore,
    AcquisitionError,
    AcquisitionLimits,
    AcquisitionManifest,
    AcquisitionPolicy,
    ManifestEntry,
)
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
