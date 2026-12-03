"""Administrator-controlled source registry and evidence-backed rights reviews.

Rights decisions are human review records, not automated legal conclusions.
They never authorize record, tokenizer, or model training.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from aviy.corpus_governance.dataset_evaluator import evaluate_source_metadata
from aviy.security.authentication import AuthenticationService

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_MAX_EVIDENCE_BYTES = 5 * 1024 * 1024
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


class SourceRegistryError(ValueError):
    """Invalid, missing, or unsafe source registry state."""


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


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


def _valid_evidence_uri(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = urlsplit(value)
        return parsed.scheme == "https" and bool(parsed.hostname) and parsed.username is None and parsed.password is None and parsed.fragment == "" and parsed.port in (None, 443)
    except ValueError:
        return False


class SourceRegistryStore:
    """Durable registry; mutations require admin and reviews require a second person."""

    def __init__(self, root: str | Path, authentication: AuthenticationService) -> None:
        if not isinstance(authentication, AuthenticationService):
            raise TypeError("A real AuthenticationService is required.")
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.authentication = authentication
        key = os.path.normcase(str(self.root))
        with _LOCKS_GUARD:
            self._lock = _LOCKS.setdefault(key, threading.RLock())
        self.sources_dir = self.root / "sources"
        self.evidence_dir = self.root / "evidence"
        if self.sources_dir.is_symlink() or self.evidence_dir.is_symlink():
            raise SourceRegistryError("Registry and evidence directories cannot be symlinks.")

    def _admin(self, token: str) -> str:
        return self.authentication.authorize(token, ("admin",)).username

    def register_source(self, metadata: dict[str, Any], token: str) -> dict[str, Any]:
        actor = self._admin(token)
        if not isinstance(metadata, dict):
            raise SourceRegistryError("Source metadata must be an object.")
        checked = dict(metadata)
        try:
            encoded_metadata = _canonical(checked)
        except (TypeError, ValueError) as exc:
            raise SourceRegistryError("Source metadata must be finite JSON-compatible data.") from exc
        if len(encoded_metadata) > 64 * 1024:
            raise SourceRegistryError("Source metadata exceeds the 64 KiB registry limit.")
        issues = evaluate_source_metadata(checked)
        if issues:
            raise SourceRegistryError("Source metadata validation failed: " + "; ".join(issues))
        source_id = checked["source_id"]
        if not _SOURCE_ID.fullmatch(source_id):
            raise SourceRegistryError("Invalid source ID.")
        for field in ("license_evidence_uri", "terms_uri"):
            if not _valid_evidence_uri(checked[field]):
                raise SourceRegistryError(f"{field} must be a credential-free HTTPS evidence URL.")
        document = {
            "schema_version": "1.0",
            "source_id": source_id,
            "metadata": checked,
            "metadata_fingerprint": _digest(checked),
            "registry_status": "UNREVIEWED",
            "created_by": actor,
            "created_at": datetime.now(UTC).isoformat(),
            "rights_review": None,
            "rights_review_history": [],
            "training_authorizations": {
                "records_approved_for_training": False,
                "tokenizer_training_authorized": False,
                "pretraining_authorized": False,
                "training_started": False,
            },
        }
        document["record_fingerprint"] = _digest(document)
        path = self.sources_dir / f"{source_id}.json"
        with self._lock:
            if path.exists():
                existing = self._read(path)
                if existing["metadata_fingerprint"] != document["metadata_fingerprint"]:
                    raise SourceRegistryError("Source IDs are immutable; register changed source metadata under a new ID.")
                return existing
            _atomic_json(path, document)
        return document

    def _read(self, path: Path) -> dict[str, Any]:
        if self.sources_dir.is_symlink() or self.evidence_dir.is_symlink():
            raise SourceRegistryError("Registry and evidence directories cannot be symlinks.")
        if path.is_symlink():
            raise SourceRegistryError("Source registry entries cannot be symlinks.")
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SourceRegistryError("Source registry entry is missing or corrupt.") from exc
        if not isinstance(document, dict) or document.get("schema_version") != "1.0":
            raise SourceRegistryError("Invalid source registry schema.")
        metadata = document.get("metadata")
        if not isinstance(metadata, dict) or document.get("metadata_fingerprint") != _digest(metadata):
            raise SourceRegistryError("Source metadata fingerprint mismatch.")
        if document.get("source_id") != metadata.get("source_id"):
            raise SourceRegistryError("Source registry identity mismatch.")
        fingerprint = document.get("record_fingerprint")
        unsigned = {key: value for key, value in document.items() if key != "record_fingerprint"}
        if not isinstance(fingerprint, str) or fingerprint != _digest(unsigned):
            raise SourceRegistryError("Source registry record fingerprint mismatch.")
        review = document.get("rights_review")
        history = document.get("rights_review_history")
        if not isinstance(history, list) or (history and review != history[-1]) or (not history and review is not None):
            raise SourceRegistryError("Source rights review history is corrupt.")
        evidence_root = self.evidence_dir.resolve()
        for historical_review in history:
            if not isinstance(historical_review, dict) or not isinstance(historical_review.get("evidence"), list):
                raise SourceRegistryError("Source rights review evidence index is corrupt.")
            for reference in historical_review["evidence"]:
                if not isinstance(reference, dict):
                    raise SourceRegistryError("Source rights review evidence reference is corrupt.")
                relative = reference.get("snapshot")
                digest = reference.get("sha256")
                size = reference.get("bytes")
                if not isinstance(relative, str) or not isinstance(digest, str) or not _SHA256.fullmatch(digest) or type(size) is not int or size <= 0:
                    raise SourceRegistryError("Source rights review evidence metadata is invalid.")
                candidate = self.root / relative
                if candidate.is_symlink():
                    raise SourceRegistryError("Evidence snapshot cannot be a symlink.")
                try:
                    target = candidate.resolve(strict=True)
                    target.relative_to(evidence_root)
                    content = target.read_bytes()
                except (OSError, ValueError) as exc:
                    raise SourceRegistryError("Evidence snapshot is missing or outside the evidence store.") from exc
                if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
                    raise SourceRegistryError("Evidence snapshot integrity verification failed.")
        return document

    def get_source(self, source_id: str) -> dict[str, Any]:
        if not isinstance(source_id, str) or not _SOURCE_ID.fullmatch(source_id):
            raise SourceRegistryError("Invalid source ID.")
        with self._lock:
            return self._read(self.sources_dir / f"{source_id}.json")

    def record_rights_review(
        self,
        source_id: str,
        *,
        token: str,
        decision: str,
        rights_basis: str,
        jurisdiction: str,
        underlying_works_scope: str,
        rationale: str,
        evidence: dict[str, bytes],
        expected_sha256: dict[str, str],
    ) -> dict[str, Any]:
        """Record an independent human review with locally retained evidence snapshots."""
        reviewer = self._admin(token)
        if not isinstance(source_id, str) or not _SOURCE_ID.fullmatch(source_id):
            raise SourceRegistryError("Invalid source ID.")
        if decision not in {"APPROVE_SCOPE", "HOLD", "REJECT", "CONFLICT"}:
            raise SourceRegistryError("Invalid rights review decision.")
        if rights_basis not in {"PUBLIC_DOMAIN_CLAIM", "OPEN_LICENSE_CLAIM"}:
            raise SourceRegistryError("Invalid rights basis.")
        if not isinstance(jurisdiction, str) or not jurisdiction.strip() or len(jurisdiction) > 256:
            raise SourceRegistryError("A specific review jurisdiction is required.")
        if not isinstance(underlying_works_scope, str) or not underlying_works_scope.strip() or len(underlying_works_scope) > 2000:
            raise SourceRegistryError("Underlying works scope must be described.")
        if not isinstance(rationale, str) or len(rationale.strip()) < 20 or len(rationale) > 8000:
            raise SourceRegistryError("Review rationale must contain 20-8000 characters.")
        if not isinstance(evidence, dict) or not isinstance(expected_sha256, dict):
            raise SourceRegistryError("Evidence snapshots and expected hashes must be mappings.")
        if not evidence or len(evidence) > 16 or set(evidence) != set(expected_sha256):
            raise SourceRegistryError("Provide 1-16 evidence snapshots, each with exactly one expected SHA-256.")
        if sum(len(data) for data in evidence.values() if isinstance(data, bytes)) > 20 * 1024 * 1024:
            raise SourceRegistryError("Combined evidence snapshots exceed the 20 MiB review limit.")
        if any(not _valid_evidence_uri(uri) for uri in evidence):
            raise SourceRegistryError("Evidence keys must be credential-free HTTPS URLs.")
        if any(not isinstance(data, bytes) or not data or len(data) > _MAX_EVIDENCE_BYTES for data in evidence.values()):
            raise SourceRegistryError("Each evidence snapshot must be 1 byte to 5 MiB.")
        hashes = {uri: hashlib.sha256(data).hexdigest() for uri, data in evidence.items()}
        if any(not isinstance(expected_sha256.get(uri), str) or not _SHA256.fullmatch(expected_sha256[uri]) or expected_sha256[uri] != hashes[uri] for uri in evidence):
            raise SourceRegistryError("Evidence snapshot SHA-256 mismatch.")

        with self._lock:
            path = self.sources_dir / f"{source_id}.json"
            document = self._read(path)
            if reviewer == document["created_by"]:
                raise SourceRegistryError("Rights reviewer must be different from the source registrant.")
            metadata = document["metadata"]
            required_evidence = {metadata["license_evidence_uri"], metadata["terms_uri"]}
            if not required_evidence.issubset(evidence):
                raise SourceRegistryError("Review must snapshot both the declared license evidence and terms.")
            evidence_refs = []
            for uri, data in sorted(evidence.items()):
                digest = hashes[uri]
                target = self.evidence_dir / digest[:2] / f"{digest}.evidence"
                if self.evidence_dir.is_symlink() or target.parent.is_symlink():
                    raise SourceRegistryError("Evidence directories cannot be symlinks.")
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_symlink():
                    raise SourceRegistryError("Evidence snapshot path cannot be a symlink.")
                if target.exists():
                    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                        raise SourceRegistryError("Stored evidence snapshot failed integrity verification.")
                else:
                    temporary: str | None = None
                    try:
                        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as stream:
                            temporary = stream.name
                            stream.write(data)
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(temporary, target)
                    finally:
                        if temporary and os.path.exists(temporary):
                            os.unlink(temporary)
                evidence_refs.append({"uri": uri, "sha256": digest, "bytes": len(data), "snapshot": str(target.relative_to(self.root))})
            review = {
                "decision": decision,
                "rights_basis": rights_basis,
                "jurisdiction": jurisdiction.strip(),
                "underlying_works_scope": underlying_works_scope.strip(),
                "rationale": rationale.strip(),
                "reviewed_by": reviewer,
                "reviewed_at": datetime.now(UTC).isoformat(),
                "evidence": evidence_refs,
                "human_review_only": True,
                "legal_rights_independently_verified": False,
                "public_domain_status": "UNVERIFIED",
            }
            history = document.get("rights_review_history")
            if not isinstance(history, list):
                raise SourceRegistryError("Source rights review history is corrupt.")
            if len(history) >= 1000:
                raise SourceRegistryError("Rights review history reached the 1000-decision limit.")
            history.append(review)
            document["rights_review_history"] = history
            document["rights_review"] = review
            document["registry_status"] = {
                "APPROVE_SCOPE": "RIGHTS_SCOPE_REVIEWED",
                "HOLD": "HOLD",
                "REJECT": "REJECTED",
                "CONFLICT": "CONFLICT",
            }[decision]
            document["record_fingerprint"] = _digest({key: value for key, value in document.items() if key != "record_fingerprint"})
            _atomic_json(path, document)
            return document

    def resolve_entry_for_acquisition(self, source_id: str, *, source_uri: str, revision: str) -> dict[str, Any]:
        """Return a reviewed registry entry matching the exact manifest identity."""
        document = self.get_source(source_id)
        if document["registry_status"] != "RIGHTS_SCOPE_REVIEWED":
            raise SourceRegistryError("Source is held: an independent rights-scope review has not approved it.")
        metadata = document["metadata"]
        if metadata.get("source_uri") != source_uri or metadata.get("revision") != revision:
            raise SourceRegistryError("Manifest source URI or revision does not match the registered source.")
        review = document.get("rights_review")
        if not isinstance(review, dict) or review.get("decision") != "APPROVE_SCOPE":
            raise SourceRegistryError("Source rights review is missing or not approved.")
        return document

    def resolve_for_acquisition(self, source_id: str, *, source_uri: str, revision: str) -> dict[str, Any]:
        """Return metadata only after the source registry's review gate passes."""
        return dict(self.resolve_entry_for_acquisition(source_id, source_uri=source_uri, revision=revision)["metadata"])

    def list_sources(self) -> list[dict[str, Any]]:
        with self._lock:
            if self.sources_dir.is_symlink():
                raise SourceRegistryError("Source registry directory cannot be a symlink.")
            if not self.sources_dir.exists():
                return []
            return [self._read(path) for path in sorted(self.sources_dir.glob("*.json"))]
