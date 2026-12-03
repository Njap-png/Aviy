"""Durable administrator-controlled acquisition manifests and resumable runs."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from aviy.security.authentication import AuthenticationService

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_FORMATS = {"jsonl", "json", "csv", "txt"}
_SPLITS = {"unspecified", "train", "validation", "test"}
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


class AcquisitionError(ValueError):
    """Invalid or unsafe acquisition configuration/state."""


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _fingerprint(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _lock(path: Path) -> threading.RLock:
    key = os.path.normcase(str(path.resolve()))
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = stream.name
            json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


@dataclass(frozen=True)
class AcquisitionLimits:
    max_source_bytes: int = 50 * 1024 * 1024
    max_run_bytes: int = 200 * 1024 * 1024
    max_sources_per_run: int = 8
    max_records_per_run: int = 1_000_000

    def __post_init__(self) -> None:
        if any(type(value) is not int or value <= 0 for value in asdict(self).values()):
            raise AcquisitionError("Acquisition limits must be positive integers.")
        if self.max_source_bytes > 50 * 1024 * 1024:
            raise AcquisitionError("Per-source limit exceeds the downloader's 50 MiB cap.")
        if self.max_run_bytes < self.max_source_bytes:
            raise AcquisitionError("Run byte limit cannot be below per-source limit.")


@dataclass(frozen=True)
class AcquisitionPolicy:
    policy_id: str
    version: str
    allowed_source_ids: tuple[str, ...]
    allowed_hosts: tuple[str, ...]
    limits: AcquisitionLimits = AcquisitionLimits()

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.policy_id) or not _IDENTIFIER.fullmatch(self.version):
            raise AcquisitionError("Invalid policy identity or version.")
        if not self.allowed_source_ids or len(set(self.allowed_source_ids)) != len(self.allowed_source_ids):
            raise AcquisitionError("Policy requires unique source IDs.")
        if any(not _IDENTIFIER.fullmatch(item) for item in self.allowed_source_ids):
            raise AcquisitionError("Invalid source ID in policy.")
        if not self.allowed_hosts or len(set(self.allowed_hosts)) != len(self.allowed_hosts):
            raise AcquisitionError("Policy requires unique exact hosts.")
        for host in self.allowed_hosts:
            if not isinstance(host, str) or not host or host != host.strip() or "/" in host or "@" in host:
                raise AcquisitionError("Invalid host allowlist entry.")
            try:
                normalized = host.encode("idna").decode("ascii").lower().rstrip(".")
            except UnicodeError as exc:
                raise AcquisitionError("Invalid IDNA hostname.") from exc
            if normalized != host.lower().rstrip("."):
                raise AcquisitionError("Host entries must be normalized IDNA hostnames.")

    @property
    def fingerprint(self) -> str:
        return _fingerprint(asdict(self))


@dataclass(frozen=True)
class ManifestEntry:
    source_id: str
    url: str
    revision: str
    expected_sha256: str
    expected_bytes: int
    file_format: str
    expected_records: int
    split: str = "unspecified"

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.source_id):
            raise AcquisitionError("Invalid manifest source ID.")
        if not isinstance(self.url, str) or self.url != self.url.strip():
            raise AcquisitionError("Manifest URL must be exact non-empty text.")
        try:
            parsed = urlsplit(self.url)
            port = parsed.port
        except ValueError as exc:
            raise AcquisitionError("Malformed manifest URL.") from exc
        if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None or parsed.password is not None or parsed.fragment or port not in (None, 443):
            raise AcquisitionError("Manifest URLs must be credential-free HTTPS on port 443.")
        if not isinstance(self.revision, str) or not self.revision.strip():
            raise AcquisitionError("Pinned source revision is required.")
        if not _SHA256.fullmatch(self.expected_sha256):
            raise AcquisitionError("Expected SHA-256 must be 64 lowercase hex characters.")
        if type(self.expected_bytes) is not int or self.expected_bytes <= 0:
            raise AcquisitionError("Expected byte length must be positive.")
        if self.file_format not in _FORMATS:
            raise AcquisitionError("Unsupported manifest format.")
        if type(self.expected_records) is not int or self.expected_records <= 0:
            raise AcquisitionError("Expected record count must be positive.")
        if self.split not in _SPLITS:
            raise AcquisitionError("Invalid split label.")


@dataclass(frozen=True)
class AcquisitionManifest:
    manifest_id: str
    version: str
    entries: tuple[ManifestEntry, ...]

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.manifest_id) or not _IDENTIFIER.fullmatch(self.version):
            raise AcquisitionError("Invalid manifest identity or version.")
        if not self.entries or len({entry.url for entry in self.entries}) != len(self.entries):
            raise AcquisitionError("Manifest must contain unique URL entries.")

    @property
    def fingerprint(self) -> str:
        return _fingerprint({"manifest_id": self.manifest_id, "version": self.version, "entries": [asdict(item) for item in self.entries]})


class AcquisitionControlStore:
    """Persist acquisition policy and run state; every mutation requires admin."""

    def __init__(self, root: str | Path, authentication: AuthenticationService) -> None:
        if not isinstance(authentication, AuthenticationService):
            raise TypeError("A real AuthenticationService is required.")
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.authentication = authentication
        self._lock = _lock(self.root / ".acquisition.lock")
        self.policy_path = self.root / "policy.json"
        self.manifest_dir = self.root / "manifests"
        self.run_dir = self.root / "runs"

    def _admin(self, token: str) -> str:
        return self.authentication.authorize(token, ("admin",)).username

    def save_policy(self, policy: AcquisitionPolicy, token: str) -> dict[str, Any]:
        actor = self._admin(token)
        if not isinstance(policy, AcquisitionPolicy):
            raise TypeError("policy must be AcquisitionPolicy.")
        document = {"schema_version": "1.0", "policy": asdict(policy), "fingerprint": policy.fingerprint, "updated_by": actor, "updated_at": datetime.now(UTC).isoformat()}
        with self._lock:
            if self.policy_path.exists():
                previous = self.load_policy()
                if previous["policy"]["policy_id"] != policy.policy_id:
                    raise AcquisitionError("Policy identity cannot be silently replaced.")
                if previous["fingerprint"] == policy.fingerprint:
                    return previous
                if previous["policy"]["version"] == policy.version:
                    raise AcquisitionError("Policy changes require an incremented version.")
            _atomic_json(self.policy_path, document)
        return document

    def load_policy(self) -> dict[str, Any]:
        with self._lock:
            try:
                document = json.loads(self.policy_path.read_text(encoding="utf-8"))
                raw = document["policy"]
                limits = AcquisitionLimits(**raw["limits"])
                policy = AcquisitionPolicy(raw["policy_id"], raw["version"], tuple(raw["allowed_source_ids"]), tuple(raw["allowed_hosts"]), limits)
            except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise AcquisitionError("Acquisition policy is missing, malformed, or corrupt.") from exc
            if document.get("schema_version") != "1.0" or document.get("fingerprint") != policy.fingerprint:
                raise AcquisitionError("Acquisition policy fingerprint mismatch.")
            return document

    def save_manifest(self, manifest: AcquisitionManifest, token: str) -> dict[str, Any]:
        actor = self._admin(token)
        if not isinstance(manifest, AcquisitionManifest):
            raise TypeError("manifest must be AcquisitionManifest.")
        policy_document = self.load_policy()
        policy = policy_document["policy"]
        limits = AcquisitionLimits(**policy["limits"])
        if len(manifest.entries) > limits.max_sources_per_run:
            raise AcquisitionError("Manifest exceeds source-count budget.")
        total_bytes = total_records = 0
        for entry in manifest.entries:
            if entry.source_id not in policy["allowed_source_ids"]:
                raise AcquisitionError("Manifest source is outside administrator allowlist.")
            if urlsplit(entry.url).hostname not in policy["allowed_hosts"]:
                raise AcquisitionError("Manifest URL host is not administrator-allowlisted.")
            if entry.expected_bytes > limits.max_source_bytes:
                raise AcquisitionError("Manifest entry exceeds per-source byte budget.")
            total_bytes += entry.expected_bytes
            total_records += entry.expected_records
        if total_bytes > limits.max_run_bytes:
            raise AcquisitionError("Manifest exceeds aggregate byte budget.")
        if total_records > limits.max_records_per_run:
            raise AcquisitionError("Manifest exceeds aggregate record budget.")
        document = {"schema_version": "1.0", "manifest_id": manifest.manifest_id, "version": manifest.version, "entries": [asdict(item) for item in manifest.entries], "fingerprint": manifest.fingerprint, "policy_fingerprint": policy_document["fingerprint"], "budgets": {"sources": len(manifest.entries), "bytes": total_bytes, "records": total_records}, "created_by": actor, "created_at": datetime.now(UTC).isoformat()}
        path = self.manifest_dir / f"{manifest.manifest_id}-{manifest.version}.json"
        with self._lock:
            if path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
                if existing.get("fingerprint") != manifest.fingerprint:
                    raise AcquisitionError("Manifest version already exists with different content.")
                return existing
            _atomic_json(path, document)
        return document

    def create_run(self, manifest_id: str, version: str, token: str) -> dict[str, Any]:
        actor = self._admin(token)
        if not _IDENTIFIER.fullmatch(manifest_id) or not _IDENTIFIER.fullmatch(version):
            raise AcquisitionError("Invalid manifest reference.")
        with self._lock:
            try:
                manifest = json.loads((self.manifest_dir / f"{manifest_id}-{version}.json").read_text(encoding="utf-8"))
                policy = self.load_policy()
            except (OSError, json.JSONDecodeError) as exc:
                raise AcquisitionError("Manifest or active policy is missing or corrupt.") from exc
            if manifest.get("policy_fingerprint") != policy.get("fingerprint"):
                raise AcquisitionError("Manifest was created under a different policy.")
            run_id = hashlib.sha256(f"{manifest_id}:{version}:{manifest['fingerprint']}".encode()).hexdigest()[:32]
            path = self.run_dir / f"{run_id}.json"
            if path.exists():
                return self._read_run(path)
            now = datetime.now(UTC).isoformat()
            run = {"schema_version": "1.0", "run_id": run_id, "manifest_id": manifest_id, "manifest_version": version, "manifest_fingerprint": manifest["fingerprint"], "policy_fingerprint": policy["fingerprint"], "status": "PENDING", "created_by": actor, "created_at": now, "updated_at": now, "items": [{"source_id": entry["source_id"], "url": entry["url"], "revision": entry["revision"], "expected_sha256": entry["expected_sha256"], "expected_bytes": entry["expected_bytes"], "status": "PENDING", "actual_sha256": None, "actual_bytes": None} for entry in manifest["entries"]], "training_started": False, "records_approved_for_training": False, "tokenizer_training_authorized": False, "pretraining_authorized": False}
            _atomic_json(path, run)
            return run

    @staticmethod
    def _read_run(path: Path) -> dict[str, Any]:
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AcquisitionError("Run state is missing or corrupt.") from exc
        if not isinstance(run, dict) or run.get("schema_version") != "1.0" or not isinstance(run.get("items"), list):
            raise AcquisitionError("Invalid run state.")
        return run

    def update_item(self, run_id: str, item_index: int, *, actual_sha256: str, actual_bytes: int, token: str) -> dict[str, Any]:
        actor = self._admin(token)
        if not re.fullmatch(r"[0-9a-f]{32}", run_id) or type(item_index) is not int or item_index < 0:
            raise AcquisitionError("Invalid run identity or item index.")
        if not _SHA256.fullmatch(actual_sha256) or type(actual_bytes) is not int or actual_bytes <= 0:
            raise AcquisitionError("Invalid retrieved content evidence.")
        path = self.run_dir / f"{run_id}.json"
        with self._lock:
            run = self._read_run(path)
            try:
                item = run["items"][item_index]
            except IndexError as exc:
                raise AcquisitionError("Run item index is out of range.") from exc
            if item["status"] == "COMPLETED":
                if item["actual_sha256"] == actual_sha256 and item["actual_bytes"] == actual_bytes:
                    return run
                raise AcquisitionError("Terminal completed item cannot be replaced.")
            if run["status"] in {"FAILED", "COMPLETED"}:
                raise AcquisitionError("Terminal run cannot be modified.")
            mismatch = actual_sha256 != item["expected_sha256"] or actual_bytes != item["expected_bytes"]
            if mismatch:
                item["status"] = "FAILED"
                run["status"] = "FAILED"
                run["failure"] = "retrieved_content_does_not_match_manifest"
            else:
                item["status"] = "COMPLETED"
                item["actual_sha256"] = actual_sha256
                item["actual_bytes"] = actual_bytes
                run["status"] = "COMPLETED" if all(x["status"] == "COMPLETED" for x in run["items"]) else "IN_PROGRESS"
            run["updated_by"] = actor
            run["updated_at"] = datetime.now(UTC).isoformat()
            _atomic_json(path, run)
            if mismatch:
                raise AcquisitionError("Retrieved content mismatched pinned manifest; run failed closed.")
            return run

    def get_run(self, run_id: str) -> dict[str, Any]:
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise AcquisitionError("Invalid run ID.")
        with self._lock:
            return self._read_run(self.run_dir / f"{run_id}.json")
