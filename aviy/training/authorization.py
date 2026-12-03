"""Durable, authenticated, scope-bound training approvals.

Issuance requires an authenticated identity, a deployment-controlled approver
roster, independent reviewers, and hashed evidence files. Verification reads
the signed SQLite ledger and rechecks evidence plus live corpus fingerprints.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import tempfile
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

TrainingStage = Literal[
    "tokenizer_training", "supervised_finetuning", "base_pretraining"
]
APPROVAL_KEY_ENV = "AVIY_TRAINING_APPROVAL_SIGNING_KEY"
POLICY_VERSIONS: dict[str, str] = {
    "base_pretraining": "aviy-base-public-domain-v1",
    "tokenizer_training": "aviy-tokenizer-independent-review-v1",
    "supervised_finetuning": "aviy-sft-source-review-v1",
}
MAX_APPROVAL_TTL_SECONDS = 365 * 24 * 60 * 60
ZERO_HASH = "0" * 64

_STAGE_APPROVER_ROLE = {
    "base_pretraining": "base_pretraining_approver",
    "tokenizer_training": "tokenizer_training_approver",
    "supervised_finetuning": "sft_approver",
}
_REVIEWER_ROLES: dict[str, dict[str, str]] = {
    "base_pretraining": {
        "public_domain_rights": "legal_reviewer",
        "jurisdiction_basis": "legal_reviewer",
        "independent_human_review": "source_reviewer",
        "privacy_review": "privacy_reviewer",
    },
    "tokenizer_training": {
        "source_eligibility": "source_reviewer",
        "privacy_review": "privacy_reviewer",
        "tokenizer_use_review": "tokenizer_reviewer",
    },
    "supervised_finetuning": {
        "source_eligibility": "source_reviewer",
        "attribution_review": "attribution_reviewer",
        "privacy_review": "privacy_reviewer",
        "share_alike_review": "rights_reviewer",
    },
}
_PROHIBITED_SOURCE_MARKERS = (
    "fineweb",
    "dolly",
    "openwebmath",
    "the stack",
    "common corpus",
)


class AuthenticationBackend(Protocol):
    def authorize(self, token: str, required_roles: Iterable[str]) -> Any: ...


@dataclass(frozen=True)
class TrainingApprovalScope:
    stage: TrainingStage
    dataset_fingerprint: str
    source_registry_fingerprint: str
    corpus_manifest_fingerprint: str
    tokenizer_fingerprint: str | None
    training_configuration_fingerprint: str


@dataclass(frozen=True)
class TrainingApprovalHandle:
    """A locator only; possession is insufficient without ledger verification."""

    authority: TrainingApprovalAuthority
    approval_id: str

    def verify(self, expected_scope: TrainingApprovalScope) -> dict[str, Any]:
        return self.authority.verify(self.approval_id, expected_scope=expected_scope)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _require_digest(value: object, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 hex digest.")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a SHA-256 hex digest.") from exc
    if value != value.lower():
        raise ValueError(f"{field} must be lowercase hexadecimal.")
    return value


def training_configuration_fingerprint(configuration: object) -> str:
    if not isinstance(configuration, dict) or not configuration:
        raise TypeError("Training configuration must be a non-empty mapping.")
    try:
        encoded = _canonical(configuration)
    except (TypeError, ValueError) as exc:
        raise ValueError("Training configuration must be canonical JSON data.") from exc
    return hashlib.sha256(encoded).hexdigest()


def fingerprint_prepared_dataset(dataset: object) -> str:
    """Fingerprint all prepared dataset records and audit metadata."""
    records = getattr(dataset, "records", None)
    audit = getattr(dataset, "audit", None)
    if records is None or audit is None:
        raise TypeError("Expected a prepared dataset with records and audit metadata")
    try:
        payload = {
            "records": [asdict(record) for record in records],
            "audit": asdict(audit),
        }
        encoded = _canonical(payload)
    except (TypeError, ValueError) as exc:
        raise ValueError("Prepared dataset cannot be fingerprinted") from exc
    return hashlib.sha256(encoded).hexdigest()


def _read_json_document(path: Path, label: str) -> tuple[dict[str, Any], str]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PermissionError(f"{label} is missing or invalid.") from exc
    if not isinstance(value, dict):
        raise PermissionError(f"{label} must be a JSON object.")
    return value, hashlib.sha256(raw).hexdigest()


def fingerprint_source_registry(path: str | Path, stage: TrainingStage) -> str:
    registry, digest = _read_json_document(Path(path), "Source registry")
    if registry.get("schema_version") != "1.0":
        raise PermissionError("Source registry schema version is unsupported.")
    sources = registry.get("sources")
    if not isinstance(sources, list) or not sources:
        raise PermissionError("Training requires a non-empty production source registry.")
    for source in sources:
        if not isinstance(source, dict):
            raise PermissionError("Source registry contains an invalid entry.")
        searchable = " ".join(
            str(source.get(key, ""))
            for key in ("source_id", "source_name", "source_uri", "source_type")
        ).casefold()
        if any(marker in searchable for marker in _PROHIBITED_SOURCE_MARKERS):
            raise PermissionError("A prohibited or unresolved source is not approvable.")
        if (
            source.get("approval_status") != "approved"
            or source.get("license_status") != "approved"
            or source.get("training_allowed") is not True
            or not isinstance(source.get("source_id"), str)
            or not str(source.get("source_id", "")).strip()
            or not isinstance(source.get("source_uri"), str)
            or not source.get("source_uri", "").strip()
            or not isinstance(source.get("revision"), str)
            or not source.get("revision", "").strip()
            or not isinstance(source.get("license_id"), str)
            or not source.get("license_id", "").strip()
        ):
            raise PermissionError("Every registry source must be approved for training.")
        if stage == "base_pretraining":
            if (
                str(source.get("license_id", "")).strip().casefold()
                != "public-domain"
                or source.get("public_domain_status") != "verified"
                or not source.get("public_domain_jurisdiction")
                or not source.get("public_domain_basis")
            ):
                raise PermissionError(
                    "Base pretraining requires jurisdiction-specific verified public-domain evidence."
                )
            evidence = source.get("public_domain_evidence")
            for name in (
                "underlying_content_rights",
                "jurisdiction_legal_basis",
                "collection_scope",
            ):
                record = evidence.get(name) if isinstance(evidence, dict) else None
                if (
                    not isinstance(record, dict)
                    or record.get("status") != "verified"
                    or not record.get("evidence_reference")
                    or not record.get("reviewer")
                    or not record.get("reviewed_at")
                ):
                    raise PermissionError(
                        "Base pretraining public-domain evidence is incomplete."
                    )
    return digest


def fingerprint_corpus_manifest(
    path: str | Path,
    *,
    source_registry: Mapping[str, Any],
    stage: TrainingStage | None = None,
    candidate_root: str | Path = Path("data/candidate_reviews"),
    source_registry_store_root: str | Path | None = None,
    authentication: AuthenticationBackend | None = None,
) -> str:
    manifest, digest = _read_json_document(Path(path), "Corpus manifest")
    if manifest.get("schema") == "aviy-prepared-corpus-manifest-v1":
        if stage is None or source_registry_store_root is None or authentication is None:
            raise PermissionError(
                "Signed M7 corpus manifests require a requested stage, candidate root, "
                "live source-registry store, and authentication backend."
            )
        from aviy.data_ingestion.training_manifest import verify_training_manifest

        verified = verify_training_manifest(
            path,
            stage=stage,
            candidate_root=candidate_root,
            source_registry_store_root=source_registry_store_root,
            authentication=authentication,
        )
        return verified["authority_fingerprint"]
    records = manifest.get("records")
    if (
        manifest.get("schema_version") != "1.0"
        or manifest.get("training_authorized") is not False
        or manifest.get("test_split_training_allowed") is not False
        or not isinstance(records, list)
        or not records
        or manifest.get("record_count") != len(records)
    ):
        raise PermissionError("Training requires a non-empty reviewed corpus manifest.")
    sources = source_registry.get("sources")
    source_ids = {
        source.get("source_id")
        for source in sources
        if isinstance(source, dict) and isinstance(source.get("source_id"), str)
    } if isinstance(sources, list) else set()
    seen_ids: set[str] = set()
    for record in records:
        if (
            not isinstance(record, dict)
            or record.get("source_id") not in source_ids
            or not isinstance(record.get("record_id"), str)
            or not record.get("record_id")
            or record.get("record_id") in seen_ids
            or record.get("split") not in {"train", "validation", "test"}
        ):
            raise PermissionError("Corpus manifest contains an unreviewed record.")
        try:
            _require_digest(record.get("content_sha256"), "manifest content_sha256")
        except ValueError as exc:
            raise PermissionError("Corpus manifest contains an invalid content fingerprint.") from exc
        seen_ids.add(record["record_id"])
    return digest


def validate_prepared_dataset_sources(
    dataset: object,
    source_registry_path: str | Path,
    corpus_manifest_path: str | Path | None = None,
) -> None:
    """Require prepared rows to match both the source registry and reviewed manifest."""
    registry, _ = _read_json_document(Path(source_registry_path), "Source registry")
    source_items = registry.get("sources")
    if not isinstance(source_items, list):
        raise PermissionError("Source registry schema is invalid.")
    sources = {
        item.get("source_id"): item
        for item in source_items
        if isinstance(item, dict) and isinstance(item.get("source_id"), str)
    }
    records = getattr(dataset, "records", None)
    if not isinstance(records, (list, tuple)) or not records:
        raise PermissionError("Training dataset records are missing.")
    for record in records:
        source = sources.get(getattr(record, "source_id", None))
        if source is None:
            raise PermissionError("Prepared data references an unregistered source.")
        if (
            getattr(record, "license", None) != source.get("license_id")
            or getattr(record, "source_uri", None) != source.get("source_uri")
            or getattr(record, "dataset_revision", "") not in {"", source.get("revision")}
        ):
            raise PermissionError("Prepared data provenance differs from its source registry.")
    if corpus_manifest_path is not None:
        manifest, _ = _read_json_document(Path(corpus_manifest_path), "Corpus manifest")
        manifest_records = manifest.get("records")
        if not isinstance(manifest_records, list):
            raise PermissionError("Corpus manifest schema is invalid.")
        reviewed = {
            item.get("record_id"): item
            for item in manifest_records
            if isinstance(item, dict) and isinstance(item.get("record_id"), str)
        }
        for record in records:
            record_id = getattr(record, "record_id", None)
            source_id = getattr(record, "source_id", None)
            manifest_record = reviewed.get(record_id)
            if (
                manifest_record is None
                or manifest_record.get("source_id") != source_id
            ):
                raise PermissionError("Prepared record is not individually approved in the corpus manifest.")


def require_training_authorization(
    authorization: object | None,
    *,
    expected_scope: TrainingApprovalScope,
) -> dict[str, Any]:
    """Verify a ledger-backed handle at the training boundary."""
    if isinstance(authorization, TrainingApprovalHandle):
        return authorization.verify(expected_scope)
    from aviy.training.autonomous import MachineTrainingAuthorization

    if not isinstance(authorization, MachineTrainingAuthorization):
        raise PermissionError("A durable, verified training authorization is required.")
    return authorization.verify(expected_scope)


def is_training_authorization_handle(value: object) -> bool:
    if isinstance(value, TrainingApprovalHandle):
        return True
    from aviy.training.autonomous import MachineTrainingAuthorization

    return isinstance(value, MachineTrainingAuthorization)


def validate_training_dataset(dataset: object, authorization: object) -> None:
    """Use the applicable human or machine review contract at the boundary."""
    if isinstance(authorization, TrainingApprovalHandle):
        validate_prepared_dataset_sources(
            dataset,
            authorization.authority.source_registry,
            authorization.authority.corpus_manifest,
        )
        return
    from aviy.training.autonomous import MachineTrainingAuthorization

    if isinstance(authorization, MachineTrainingAuthorization):
        authorization.authority.validate_machine_dataset(dataset, authorization)
        return
    raise PermissionError("A durable, verified training authorization is required.")


def build_training_scope(
    authorization: object,
    *,
    stage: TrainingStage,
    dataset_fingerprint: str,
    tokenizer_fingerprint: str | None,
    training_configuration: dict[str, Any],
) -> TrainingApprovalScope:
    if isinstance(authorization, TrainingApprovalHandle):
        return authorization.authority.build_scope(
            stage=stage,
            dataset_fingerprint=dataset_fingerprint,
            tokenizer_fingerprint=tokenizer_fingerprint,
            training_configuration=training_configuration,
        )
    from aviy.training.autonomous import MachineTrainingAuthorization

    if isinstance(authorization, MachineTrainingAuthorization):
        return authorization.authority.build_scope_for_authorization(
            authorization,
            stage=stage,
            dataset_fingerprint=dataset_fingerprint,
            tokenizer_fingerprint=tokenizer_fingerprint,
            training_configuration=training_configuration,
        )
    raise PermissionError("A durable, verified training authorization is required.")


class TrainingApprovalAuthority:
    """HMAC-authenticated SQLite approval ledger with scoped revocation."""

    def __init__(
        self,
        database: str | Path,
        *,
        authentication: AuthenticationBackend,
        trusted_approvers: Mapping[str, Iterable[str]],
        source_registry: str | Path,
        corpus_manifest: str | Path,
        evidence_root: str | Path,
        audit_head: str | Path,
        candidate_root: str | Path = Path("data/candidate_reviews"),
        source_registry_store_root: str | Path | None = None,
    ) -> None:
        secret = os.environ.get(APPROVAL_KEY_ENV)
        if not secret:
            raise PermissionError(
                f"Set {APPROVAL_KEY_ENV} to a protected random hex key before approval use."
            )
        try:
            self._key = bytes.fromhex(secret)
        except ValueError as exc:
            raise ValueError(f"{APPROVAL_KEY_ENV} must be hexadecimal.") from exc
        if len(self._key) < 32:
            raise ValueError(f"{APPROVAL_KEY_ENV} must contain at least 32 bytes.")
        if not callable(getattr(authentication, "authorize", None)):
            raise TypeError("An authenticated authorization backend is required.")
        self.authentication = authentication
        if any(
            not isinstance(name, str)
            or not isinstance(roles, Iterable)
            or isinstance(roles, (str, bytes))
            for name, roles in trusted_approvers.items()
        ):
            raise TypeError("Trusted roster must map identities to role collections.")
        self.trusted_approvers = {
            name.strip().casefold(): frozenset(roles)
            for name, roles in trusted_approvers.items()
        }
        if any(not all(isinstance(role, str) and role for role in roles)
               for roles in self.trusted_approvers.values()):
            raise TypeError("Trusted roster roles must be non-empty strings.")
        if any(not name or not roles for name, roles in self.trusted_approvers.items()):
            raise ValueError("Trusted approver roster entries must include roles.")
        self.database = Path(database).expanduser().absolute()
        self.source_registry = Path(source_registry).expanduser().resolve()
        self.corpus_manifest = Path(corpus_manifest).expanduser().resolve()
        self.evidence_root = Path(evidence_root).expanduser().resolve()
        self.candidate_root = Path(candidate_root).expanduser().resolve()
        self.source_registry_store_root = (
            Path(source_registry_store_root).expanduser().resolve()
            if source_registry_store_root is not None else None
        )
        self.audit_head = Path(audit_head).expanduser().absolute()
        if self.audit_head == self.database:
            raise ValueError("Audit head must be stored separately from the approval database.")
        self.audit_head.parent.mkdir(parents=True, exist_ok=True)
        if self.audit_head.parent.resolve() == self.database.parent.resolve():
            raise ValueError("Audit head must use a separately protected directory.")
        if self.audit_head.exists() and self.audit_head.is_symlink():
            raise ValueError("Approval audit head cannot be a symlink.")
        self._anchor_ready = False
        self.database.parent.mkdir(parents=True, exist_ok=True)
        if self.database.exists() and self.database.is_symlink():
            raise ValueError("Approval database cannot be a symlink.")
        self._initialize()
        self._initialize_audit_head()
        self._anchor_ready = True

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(str(self.database), timeout=10)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 10000")
            with connection:
                yield connection
                if self._anchor_ready:
                    self._advance_audit_head(connection)
        finally:
            connection.close()

    def _head_signature(self, payload: Mapping[str, Any]) -> str:
        return hmac.new(self._key, _canonical(payload), hashlib.sha256).hexdigest()

    def _read_audit_head(self) -> dict[str, Any]:
        try:
            value = json.loads(self.audit_head.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PermissionError("Approval audit head is missing or malformed.") from exc
        if not isinstance(value, dict):
            raise PermissionError("Approval audit head is malformed.")
        signature = value.get("signature")
        payload = {key: item for key, item in value.items() if key != "signature"}
        if (
            value.get("schema") != "aviy-training-audit-head-v1"
            or type(value.get("sequence")) is not int
            or value.get("sequence", -1) < 0
            or not isinstance(value.get("head_hash"), str)
            or not isinstance(signature, str)
            or not hmac.compare_digest(signature, self._head_signature(payload))
        ):
            raise PermissionError("Approval audit head signature is invalid.")
        return payload

    def _write_audit_head(self, sequence: int, head_hash: str) -> None:
        payload = {
            "schema": "aviy-training-audit-head-v1",
            "sequence": sequence,
            "head_hash": head_hash,
        }
        document = {**payload, "signature": self._head_signature(payload)}
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self.audit_head.parent, prefix=".approval-head-",
                suffix=".tmp", delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                stream.write(_canonical(document))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, self.audit_head)
            try:
                os.chmod(self.audit_head, 0o600)
            except OSError:
                pass
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def _initialize_audit_head(self) -> None:
        if self.audit_head.exists():
            if self.audit_head.is_symlink():
                raise ValueError("Approval audit head cannot be a symlink.")
            self._read_audit_head()
            return
        db = sqlite3.connect(str(self.database))
        try:
            event_count = db.execute(
                "SELECT COUNT(*) FROM training_approval_events"
            ).fetchone()[0]
            approval_count = db.execute(
                "SELECT COUNT(*) FROM training_approvals"
            ).fetchone()[0]
        finally:
            db.close()
        if event_count or approval_count:
            raise PermissionError(
                "Approval ledger exists without its separately protected audit head."
            )
        self._write_audit_head(0, ZERO_HASH)

    def _advance_audit_head(self, db: sqlite3.Connection) -> None:
        self._verified_events(db)
        row = db.execute(
            "SELECT sequence, event_json, signature FROM training_approval_events "
            "ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return
        anchored = self._read_audit_head()
        if row["sequence"] > anchored["sequence"]:
            head_hash = hashlib.sha256(
                (row["event_json"] + row["signature"]).encode()
            ).hexdigest()
            self._write_audit_head(row["sequence"], head_hash)

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS training_approvals (
                    approval_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    signature TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS training_approval_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_json TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    signature TEXT NOT NULL
                )
            """)
        try:
            os.chmod(self.database, 0o600)
        except OSError:
            # Windows ACLs must be configured by the deployment administrator.
            pass

    def build_scope(
        self,
        *,
        stage: TrainingStage,
        dataset_fingerprint: str,
        tokenizer_fingerprint: str | None,
        training_configuration: dict[str, Any],
    ) -> TrainingApprovalScope:
        if stage not in POLICY_VERSIONS:
            raise ValueError("Unsupported training stage.")
        _require_digest(dataset_fingerprint, "dataset_fingerprint")
        if tokenizer_fingerprint is not None:
            _require_digest(tokenizer_fingerprint, "tokenizer_fingerprint")
        if stage in {"base_pretraining", "supervised_finetuning"} and not tokenizer_fingerprint:
            raise ValueError(f"{stage} approval requires a tokenizer fingerprint.")
        registry, _ = _read_json_document(self.source_registry, "Source registry")
        source_fingerprint = fingerprint_source_registry(self.source_registry, stage)
        manifest_fingerprint = fingerprint_corpus_manifest(
            self.corpus_manifest,
            source_registry=registry,
            stage=stage,
            candidate_root=self.candidate_root,
            source_registry_store_root=self.source_registry_store_root,
            authentication=self.authentication,
        )
        return TrainingApprovalScope(
            stage=stage,
            dataset_fingerprint=dataset_fingerprint,
            source_registry_fingerprint=source_fingerprint,
            corpus_manifest_fingerprint=manifest_fingerprint,
            tokenizer_fingerprint=tokenizer_fingerprint,
            training_configuration_fingerprint=training_configuration_fingerprint(
                training_configuration
            ),
        )

    def _authenticate(self, token: str, role: str):
        identity = self.authentication.authorize(token, [role])
        username = getattr(identity, "username", None)
        roles = getattr(identity, "roles", ())
        if (
            not isinstance(username, str)
            or role not in roles
            or role not in self.trusted_approvers.get(username.casefold(), frozenset())
        ):
            raise PermissionError("Identity is not a trusted holder of the required role.")
        return identity

    def _resolve_evidence(self, reference: Mapping[str, Any], expected_role: str,
                          reviewer_name: str) -> dict[str, str]:
        kind = reference.get("kind")
        relative = reference.get("path")
        try:
            digest = _require_digest(reference.get("sha256"), "evidence sha256")
        except ValueError as exc:
            raise PermissionError("Evidence reference digest is invalid.") from exc
        reviewer_role = reference.get("reviewer_role")
        if not isinstance(kind, str) or reviewer_role != expected_role:
            raise PermissionError("Evidence reference has an invalid policy role.")
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise PermissionError("Evidence reference must be relative to the evidence root.")
        resolved = (self.evidence_root / relative).resolve()
        try:
            resolved.relative_to(self.evidence_root)
        except ValueError as exc:
            raise PermissionError("Evidence reference escapes the evidence root.") from exc
        try:
            raw = resolved.read_bytes()
            document = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PermissionError("Evidence document is missing or invalid.") from exc
        if (
            hashlib.sha256(raw).hexdigest() != digest
            or not isinstance(document, dict)
            or document.get("kind") != kind
            or document.get("status") != "verified"
            or str(document.get("reviewer", "")).casefold() != reviewer_name.casefold()
            or document.get("reviewer_role") != expected_role
        ):
            raise PermissionError("Evidence integrity, status, or reviewer does not verify.")
        return {"kind": kind, "path": relative, "sha256": digest,
                "reviewer_role": expected_role, "reviewer": reviewer_name}

    def issue(
        self,
        scope: TrainingApprovalScope,
        *,
        approver_token: str,
        reviewer_tokens: Mapping[str, str],
        evidence_references: Iterable[Mapping[str, Any]],
        expires_in_seconds: int = 30 * 24 * 60 * 60,
    ) -> TrainingApprovalHandle:
        if not isinstance(scope, TrainingApprovalScope):
            raise TypeError("A training approval scope is required.")
        if (
            isinstance(expires_in_seconds, bool)
            or not isinstance(expires_in_seconds, int)
            or not 1 <= expires_in_seconds <= MAX_APPROVAL_TTL_SECONDS
        ):
            raise ValueError("Approval expiry must be between 1 second and 365 days.")
        _require_digest(scope.dataset_fingerprint, "dataset_fingerprint")
        _require_digest(scope.source_registry_fingerprint, "source_registry_fingerprint")
        _require_digest(scope.corpus_manifest_fingerprint, "corpus_manifest_fingerprint")
        _require_digest(
            scope.training_configuration_fingerprint,
            "training_configuration_fingerprint",
        )
        if scope.tokenizer_fingerprint is not None:
            _require_digest(scope.tokenizer_fingerprint, "tokenizer_fingerprint")
        if scope.stage not in POLICY_VERSIONS:
            raise ValueError("Unsupported training stage.")
        registry, _ = _read_json_document(self.source_registry, "Source registry")
        current_source_fp = fingerprint_source_registry(self.source_registry, scope.stage)
        current_manifest_fp = fingerprint_corpus_manifest(
            self.corpus_manifest,
            source_registry=registry,
            stage=scope.stage,
            candidate_root=self.candidate_root,
            source_registry_store_root=self.source_registry_store_root,
            authentication=self.authentication,
        )
        if (
            current_source_fp != scope.source_registry_fingerprint
            or current_manifest_fp != scope.corpus_manifest_fingerprint
        ):
            raise PermissionError("Approval scope does not match live registry/manifest.")
        approver_role = _STAGE_APPROVER_ROLE[scope.stage]
        approver = self._authenticate(approver_token, approver_role)
        required_reviewers = set(_REVIEWER_ROLES[scope.stage].values())
        if set(reviewer_tokens) != required_reviewers:
            raise PermissionError("Required independent reviewer identities are missing.")
        reviewers: dict[str, str] = {}
        for role, token in reviewer_tokens.items():
            identity = self._authenticate(token, role)
            reviewers[role] = identity.username
        all_people = [approver.username.casefold(), *(name.casefold() for name in reviewers.values())]
        if len(set(all_people)) != len(all_people):
            raise PermissionError("Approver and independent reviewers must be distinct.")

        evidence_by_kind: dict[str, dict[str, str]] = {}
        for reference in evidence_references:
            if not isinstance(reference, Mapping):
                raise TypeError("Evidence references must be mappings.")
            kind = reference.get("kind")
            if not isinstance(kind, str):
                raise PermissionError("Evidence kind is not required or is duplicated.")
            expected_role = _REVIEWER_ROLES[scope.stage].get(kind)
            if expected_role is None or kind in evidence_by_kind:
                raise PermissionError("Evidence kind is not required or is duplicated.")
            evidence_by_kind[kind] = self._resolve_evidence(
                reference, expected_role, reviewers[expected_role]
            )
        if set(evidence_by_kind) != set(_REVIEWER_ROLES[scope.stage]):
            raise PermissionError("Required stage-specific evidence is incomplete.")

        now = datetime.now(UTC)
        payload = {
            "schema": "aviy-training-approval-v1",
            "approval_id": secrets.token_hex(16),
            "scope": asdict(scope),
            "approver": {"identity": approver.username, "role": approver_role},
            "reviewers": {role: {"identity": name, "role": role}
                          for role, name in sorted(reviewers.items())},
            "approved_at": now.isoformat(),
            "expires_at": (now + timedelta(seconds=expires_in_seconds)).isoformat(),
            "evidence_references": [evidence_by_kind[kind]
                                    for kind in sorted(evidence_by_kind)],
            "policy_version": POLICY_VERSIONS[scope.stage],
        }
        signature = hmac.new(self._key, _canonical(payload), hashlib.sha256).hexdigest()
        with self._connect() as db:
            db.execute(
                "INSERT INTO training_approvals (approval_id, payload_json, signature) VALUES (?, ?, ?)",
                (payload["approval_id"], _canonical(payload).decode("utf-8"), signature),
            )
            self._append_event(db, {
                "event": "issued", "approval_id": payload["approval_id"],
                "actor": approver.username, "timestamp": now.isoformat(),
            })
        return TrainingApprovalHandle(self, payload["approval_id"])

    def issue_machine_authorization(
        self,
        scope: TrainingApprovalScope,
        *,
        policy_id: str,
        policy_digest: str,
        decision_digest: str,
        policy_signature: str,
        decision: Any,
        source: Mapping[str, Any],
        evidence: Mapping[str, Mapping[str, Any]],
        dataset: object,
        machine_manifest: Mapping[str, Any],
        expires_in_seconds: int,
        machine_authority: Any,
    ) -> Any:
        """Issue a machine record only for a currently trusted signed policy."""
        from aviy.training.autonomous import (
            AutonomousTrainingAuthority,
            MachineTrainingAuthorization,
        )

        if not isinstance(scope, TrainingApprovalScope):
            raise TypeError("Machine authorization scope is invalid.")
        _require_digest(policy_digest, "policy_digest")
        _require_digest(decision_digest, "decision_digest")
        if not isinstance(machine_manifest, Mapping):
            raise TypeError("Machine corpus manifest is invalid.")
        if not isinstance(machine_authority, AutonomousTrainingAuthority):
            raise PermissionError("A trusted autonomous authority is required.")
        manifest_digest = hashlib.sha256(_canonical(machine_manifest)).hexdigest()
        if manifest_digest != scope.corpus_manifest_fingerprint:
            raise PermissionError("Machine corpus manifest does not match its scope.")
        if not isinstance(policy_id, str) or not policy_id:
            raise ValueError("Machine authorization policy identity is required.")
        if not 1 <= expires_in_seconds <= 7 * 24 * 60 * 60:
            raise ValueError("Machine authorization expiry is invalid.")
        policy, current_digest = machine_authority._load_policy()
        if (
            current_digest != policy_digest
            or policy.get("policy_id") != policy_id
            or machine_authority._policy_signature != policy_signature
        ):
            raise PermissionError("Machine authorization policy is not trusted.")
        machine_authority.validate_issuance_payload(
            scope=scope,
            decision=decision,
            source=source,
            evidence=evidence,
            dataset=dataset,
            manifest=machine_manifest,
        )
        now = datetime.now(UTC)
        approval_id = secrets.token_hex(16)
        payload = {
            "schema": "aviy-machine-training-authorization-v1",
            "authorization_kind": "machine",
            "authorization_id": approval_id,
            "principal": "aviy-autonomous-engine",
            "policy_id": policy_id,
            "policy_digest": policy_digest,
            "decision_digest": decision_digest,
            "machine_corpus_manifest": dict(machine_manifest),
            "manifest_digest": manifest_digest,
            "scope": asdict(scope),
            "issued_at": now.isoformat(),
            "expires_at": (now + timedelta(seconds=expires_in_seconds)).isoformat(),
        }
        raw = _canonical(payload).decode("utf-8")
        signature = hmac.new(self._key, raw.encode(), hashlib.sha256).hexdigest()
        with self._connect() as db:
            events = self._verified_events(db)
            if any(
                event.get("event") == "machine_revoked"
                and event.get("authorization_id") == approval_id
                for event in events
            ):
                raise PermissionError("Machine authorization ID was already revoked.")
            db.execute(
                "INSERT INTO training_approvals (approval_id, payload_json, signature) VALUES (?, ?, ?)",
                (approval_id, raw, signature),
            )
            self._append_event(db, {
                "event": "machine_issued",
                "approval_id": approval_id,
                "authorization_id": approval_id,
                "policy_id": policy_id,
                "policy_digest": policy_digest,
                "decision_digest": decision_digest,
                "manifest_digest": manifest_digest,
                "actor": "aviy-autonomous-engine",
                "timestamp": now.isoformat(),
            })
        return MachineTrainingAuthorization(
            authority=machine_authority,
            authorization_id=approval_id,
            policy_id=policy_id,
            policy_digest=policy_digest,
            decision_digest=decision_digest,
            manifest_digest=manifest_digest,
        )

    def record_machine_decision(
        self,
        *,
        policy_id: str,
        policy_digest: str,
        decision_digest: str,
        decision_status: str,
        source_id: str,
        stage: str,
        reasons: Iterable[str],
    ) -> None:
        """Append a machine decision without representing a human review."""
        if decision_status not in {"eligible", "quarantined"}:
            raise ValueError("Machine decision status is invalid.")
        for name, value in (
            ("policy_digest", policy_digest),
            ("decision_digest", decision_digest),
        ):
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{name} is invalid.")
            try:
                bytes.fromhex(value)
            except ValueError as exc:
                raise ValueError(f"{name} is invalid.") from exc
        normalized_reasons = tuple(reasons)
        if any(not isinstance(reason, str) or not reason for reason in normalized_reasons):
            raise ValueError("Machine decision reasons are invalid.")
        with self._connect() as db:
            self._append_event(db, {
                "event": "machine_decision",
                "policy_id": policy_id,
                "policy_digest": policy_digest,
                "decision_digest": decision_digest,
                "decision_status": decision_status,
                "source_id": source_id,
                "stage": stage,
                "reasons": list(normalized_reasons),
                "actor": "aviy-autonomous-engine",
                "timestamp": datetime.now(UTC).isoformat(),
            })

    def load_machine_authorization(self, authorization: Any) -> dict[str, Any]:
        from aviy.training.autonomous import MachineTrainingAuthorization

        if not isinstance(authorization, MachineTrainingAuthorization):
            raise PermissionError("Machine authorization handle is invalid.")
        with self._connect() as db:
            self._verified_events(db)
            row = db.execute(
                "SELECT payload_json, signature FROM training_approvals WHERE approval_id = ?",
                (authorization.authorization_id,),
            ).fetchone()
            if row is None:
                raise PermissionError("Machine authorization does not exist.")
        raw = row["payload_json"]
        signature = row["signature"]
        expected_signature = hmac.new(
            self._key, raw.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(signature, expected_signature):
            raise PermissionError("Machine authorization signature is invalid.")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise PermissionError("Machine authorization record is malformed.") from exc
        if (
            not isinstance(payload, dict)
            or payload.get("schema") != "aviy-machine-training-authorization-v1"
            or payload.get("authorization_kind") != "machine"
            or payload.get("authorization_id") != authorization.authorization_id
            or payload.get("principal") != "aviy-autonomous-engine"
            or payload.get("policy_id") != authorization.policy_id
            or payload.get("policy_digest") != authorization.policy_digest
            or payload.get("decision_digest") != authorization.decision_digest
            or payload.get("manifest_digest") != authorization.manifest_digest
            or not isinstance(payload.get("scope"), dict)
        ):
            raise PermissionError("Machine authorization identity is invalid.")
        manifest = payload.get("machine_corpus_manifest")
        if (
            not isinstance(manifest, dict)
            or hashlib.sha256(_canonical(manifest)).hexdigest()
            != authorization.manifest_digest
            or payload.get("scope", {}).get("corpus_manifest_fingerprint")
            != authorization.manifest_digest
        ):
            raise PermissionError("Machine corpus manifest integrity is invalid.")
        return payload

    def verify_machine_authorization(
        self,
        authorization: Any,
        *,
        expected_scope: TrainingApprovalScope,
        current_policy_digest: str,
    ) -> dict[str, Any]:
        payload = self.load_machine_authorization(authorization)
        if payload.get("scope") != asdict(expected_scope):
            raise PermissionError("Machine authorization scope does not match.")
        if payload.get("policy_digest") != current_policy_digest:
            raise PermissionError("Machine authorization policy has changed.")
        try:
            issued = datetime.fromisoformat(payload["issued_at"])
            expires = datetime.fromisoformat(payload["expires_at"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PermissionError("Machine authorization timestamps are invalid.") from exc
        now = datetime.now(UTC)
        if (
            issued.tzinfo is None or expires.tzinfo is None
            or issued > now + timedelta(minutes=5) or expires <= now or expires <= issued
        ):
            raise PermissionError("Machine authorization is expired or invalid.")
        with self._connect() as db:
            events = self._verified_events(db)
            if not any(
                event.get("event") == "machine_issued"
                and event.get("authorization_id") == authorization.authorization_id
                and event.get("policy_digest") == current_policy_digest
                for event in events
            ):
                raise PermissionError("Machine authorization has no valid issuance event.")
            if any(
                event.get("event") in {"revoked", "machine_revoked"}
                and event.get("authorization_id", event.get("approval_id"))
                == authorization.authorization_id
                for event in events
            ):
                raise PermissionError("Machine authorization has been revoked.")
            self._append_event(db, {
                "event": "machine_verified",
                "authorization_id": authorization.authorization_id,
                "policy_id": authorization.policy_id,
                "policy_digest": current_policy_digest,
                "actor": "training-runtime",
                "timestamp": now.isoformat(),
            })
        return {**payload, "signature": hmac.new(
            self._key,
            _canonical(payload).decode("utf-8").encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()}

    def _append_event(self, db: sqlite3.Connection, event: dict[str, Any]) -> None:
        self._verified_events(db)
        row = db.execute(
            "SELECT event_json, signature FROM training_approval_events "
            "ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        previous = (
            hashlib.sha256((row["event_json"] + row["signature"]).encode()).hexdigest()
            if row else ZERO_HASH
        )
        event_json = _canonical({**event, "previous_hash": previous}).decode("utf-8")
        signature = hmac.new(self._key, event_json.encode(), hashlib.sha256).hexdigest()
        db.execute(
            "INSERT INTO training_approval_events (event_json, previous_hash, signature) VALUES (?, ?, ?)",
            (event_json, previous, signature),
        )

    def _verified_events(self, db: sqlite3.Connection) -> list[dict[str, Any]]:
        rows = db.execute(
            "SELECT event_json, previous_hash, signature FROM training_approval_events "
            "ORDER BY sequence"
        ).fetchall()
        previous = ZERO_HASH
        events = []
        for row in rows:
            event_json = row["event_json"]
            signature = row["signature"]
            expected = hmac.new(self._key, event_json.encode(), hashlib.sha256).hexdigest()
            try:
                event = json.loads(event_json)
            except json.JSONDecodeError as exc:
                raise PermissionError("Approval audit history is malformed.") from exc
            if (
                not isinstance(event, dict)
                or not hmac.compare_digest(signature, expected)
                or row["previous_hash"] != previous
                or event.get("previous_hash") != previous
            ):
                raise PermissionError("Approval audit history integrity verification failed.")
            previous = hashlib.sha256((event_json + signature).encode()).hexdigest()
            events.append(event)
        self._assert_audit_head(db)
        return events

    def _assert_audit_head(self, db: sqlite3.Connection) -> None:
        anchored = self._read_audit_head()
        sequence = anchored["sequence"]
        if sequence == 0:
            expected_hash = ZERO_HASH
        else:
            row = db.execute(
                "SELECT event_json, signature FROM training_approval_events WHERE sequence = ?",
                (sequence,),
            ).fetchone()
            if row is None:
                raise PermissionError("Approval ledger is older than its protected audit head.")
            expected_hash = hashlib.sha256(
                (row["event_json"] + row["signature"]).encode()
            ).hexdigest()
        if not hmac.compare_digest(str(anchored["head_hash"]), expected_hash):
            raise PermissionError("Approval ledger does not match its protected audit head.")

    def verify(
        self,
        approval_id: str,
        *,
        expected_scope: TrainingApprovalScope,
    ) -> dict[str, Any]:
        if not isinstance(approval_id, str) or not approval_id:
            raise PermissionError("Training approval ID is required.")
        if not isinstance(expected_scope, TrainingApprovalScope):
            raise TypeError("Expected training approval scope is invalid.")
        with self._connect() as db:
            events = self._verified_events(db)
            row = db.execute(
                "SELECT payload_json, signature FROM training_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                raise PermissionError("Training approval does not exist.")
            raw = row["payload_json"]
            signature = row["signature"]
            expected_signature = hmac.new(
                self._key, raw.encode("utf-8"), hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(signature, expected_signature):
                raise PermissionError("Training approval signature is invalid.")
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise PermissionError("Training approval record is malformed.") from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("scope"), dict):
                raise PermissionError("Training approval record is malformed.")
            if (
                payload.get("schema") != "aviy-training-approval-v1"
                or payload.get("approval_id") != approval_id
                or payload.get("policy_version") != POLICY_VERSIONS.get(
                    payload.get("scope", {}).get("stage")
                )
                or payload.get("scope") != asdict(expected_scope)
            ):
                raise PermissionError("Training approval scope or policy does not match.")
            if not any(
                event.get("event") == "issued"
                and event.get("approval_id") == approval_id
                for event in events
            ):
                raise PermissionError("Approval ledger has no valid issuance event.")
            try:
                expires_at = datetime.fromisoformat(payload["expires_at"])
                approved_at = datetime.fromisoformat(payload["approved_at"])
            except (KeyError, TypeError, ValueError) as exc:
                raise PermissionError("Training approval timestamps are invalid.") from exc
            if expires_at.tzinfo is None or approved_at.tzinfo is None:
                raise PermissionError("Training approval timestamps require timezones.")
            now = datetime.now(UTC)
            if (
                approved_at > now + timedelta(minutes=5)
                or expires_at <= now
                or expires_at <= approved_at
            ):
                raise PermissionError("Training approval timestamps are invalid or expired.")
            if any(
                event.get("event") == "revoked"
                and event.get("approval_id") == approval_id
                for event in events
            ):
                raise PermissionError("Training approval has been revoked.")
            registry, _ = _read_json_document(self.source_registry, "Source registry")
            if (
                fingerprint_source_registry(self.source_registry, expected_scope.stage)
                != expected_scope.source_registry_fingerprint
                or fingerprint_corpus_manifest(
                    self.corpus_manifest,
                    source_registry=registry,
                    stage=expected_scope.stage,
                    candidate_root=self.candidate_root,
                    source_registry_store_root=self.source_registry_store_root,
                    authentication=self.authentication,
                ) != expected_scope.corpus_manifest_fingerprint
            ):
                raise PermissionError("Source registry or corpus manifest has changed.")
            evidence = payload.get("evidence_references")
            reviewers = payload.get("reviewers")
            if not isinstance(evidence, list) or not isinstance(reviewers, dict):
                raise PermissionError("Training approval evidence metadata is invalid.")
            for reference in evidence:
                if not isinstance(reference, dict):
                    raise PermissionError("Training approval evidence metadata is invalid.")
                role = reference.get("reviewer_role")
                if not isinstance(role, str):
                    raise PermissionError("Training approval reviewer is invalid.")
                reviewer_record = reviewers.get(role)
                if not isinstance(reviewer_record, dict):
                    raise PermissionError("Training approval reviewer is invalid.")
                reviewer = reviewer_record.get("identity")
                if not isinstance(reviewer, str):
                    raise PermissionError("Training approval reviewer is invalid.")
                self._resolve_evidence(reference, role, reviewer)
            self._append_event(db, {
                "event": "verified", "approval_id": approval_id,
                "actor": "training-runtime", "timestamp": datetime.now(UTC).isoformat(),
            })
        return {**payload, "signature": signature}

    def revoke(self, approval_id: str, *, actor_token: str) -> None:
        identity = self._authenticate(actor_token, "training_authorization_revoker")
        with self._connect() as db:
            events = self._verified_events(db)
            if not db.execute(
                "SELECT 1 FROM training_approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone():
                raise KeyError("Training approval does not exist.")
            if any(
                event.get("event") == "revoked"
                and event.get("approval_id") == approval_id
                for event in events
            ):
                raise ValueError("Training approval is already revoked.")
            self._append_event(db, {
                "event": "revoked", "approval_id": approval_id,
                "actor": identity.username, "timestamp": datetime.now(UTC).isoformat(),
            })

    def audit_history(self) -> tuple[dict[str, Any], ...]:
        with self._connect() as db:
            return tuple(self._verified_events(db))
