"""Policy-bound autonomous source screening and machine authorization.

This module makes deterministic decisions from administrator-signed policy and
captured evidence. It never interprets model-generated explanations as
evidence, and it reports eligibility separately from human approval.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlsplit

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from aviy.corpus_governance.engine import privacy_issues
from aviy.training.authorization import (
    TrainingApprovalAuthority,
    TrainingApprovalScope,
    TrainingStage,
    fingerprint_prepared_dataset,
    fingerprint_source_registry,
    training_configuration_fingerprint,
)

POLICY_KEY_ENV = "AVIY_AUTONOMOUS_POLICY_VERIFY_KEY"
EVIDENCE_KEY_ENV = "AVIY_AUTONOMOUS_EVIDENCE_VERIFY_KEY"
POLICY_SCHEMA = "aviy-autonomous-policy-v1"
MAX_AUTHORIZATION_TTL_SECONDS = 7 * 24 * 60 * 60
_STAGES = {"base_pretraining", "tokenizer_training", "supervised_finetuning"}
_UNRESOLVED_SOURCE_MARKERS = (
    "fineweb", "dolly", "openwebmath", "the stack", "common corpus"
)
MAX_SOURCE_DISCOVERERS = 16
MAX_CANDIDATES_PER_DISCOVERER = 500
MAX_DISCOVERED_CANDIDATES = 1000
_SOURCE_REGISTRY_FIELDS = (
    "source_id", "source_name", "source_type", "source_category",
    "source_uri", "revision", "language", "jurisdiction", "license_id",
    "rights_status", "restrictions", "public_domain_status",
    "public_domain_jurisdiction", "public_domain_basis",
)
_REQUIRED_SOURCE_REGISTRY_FIELDS = (
    "source_id", "source_category", "source_uri", "revision",
    "language", "jurisdiction", "license_id", "rights_status", "restrictions",
)
_ALLOWED_TOP_LEVEL = {
    "schema", "policy_id", "version", "permitted_source_categories",
    "allowed_jurisdictions", "allowed_download_hosts", "required_evidence", "stages",
}


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _digest(value: object, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _require_unique_record_ids(records: object) -> None:
    """Require stable, unique record identities before machine authorization."""
    if not isinstance(records, (tuple, list)) or not records:
        raise PermissionError("Machine authorization requires dataset records.")
    seen: set[str] = set()
    for record in records:
        record_id = getattr(record, "record_id", None)
        if (
            not isinstance(record_id, str)
            or not record_id
            or record_id != record_id.strip()
        ):
            raise PermissionError(
                "Machine authorization requires non-empty canonical record IDs."
            )
        if record_id in seen:
            raise PermissionError(
                "Machine authorization requires unique record IDs."
            )
        seen.add(record_id)


def policy_signature(policy: Mapping[str, Any], key: str) -> str:
    """Administrative provisioning helper; keep the private key offline."""
    try:
        private_key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(key))
    except (TypeError, ValueError) as exc:
        raise ValueError("Policy signing key must be 32-byte Ed25519 private key hex") from exc
    return private_key.sign(_canonical(policy)).hex()


def evidence_attestation_signature(
    evidence_type: str,
    evidence: Mapping[str, Any],
    key: str,
) -> str:
    """Create a test or provisioning attestation; keep the private key offline."""
    try:
        private_key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(key))
    except (TypeError, ValueError) as exc:
        raise ValueError("Evidence signing key must be 32-byte Ed25519 private key hex") from exc
    payload = {
        "evidence_type": evidence_type,
        "source_id": evidence.get("source_id"),
        "revision": evidence.get("revision"),
        "status": evidence.get("status"),
        "reference": evidence.get("reference"),
        "sha256": evidence.get("sha256"),
        "artifact_path": evidence.get("artifact_path"),
        "jurisdiction": evidence.get("jurisdiction"),
        "authority": evidence.get("authority"),
        "legal_basis": evidence.get("legal_basis"),
    }
    return private_key.sign(_canonical(payload)).hex()


@dataclass(frozen=True)
class EligibilityDecision:
    status: str
    policy_id: str
    policy_version: str
    source_id: str
    stage: str
    reasons: tuple[str, ...]
    evidence_digest: str
    human_approval: str = "not_granted"

    @property
    def eligible(self) -> bool:
        return self.status == "eligible"


@dataclass(frozen=True)
class MachineTrainingAuthorization:
    """Machine-issued scope handle. It cannot be presented as human approval."""

    authority: AutonomousTrainingAuthority
    authorization_id: str
    policy_id: str
    policy_digest: str
    decision_digest: str
    manifest_digest: str

    def verify(self, expected_scope: TrainingApprovalScope) -> dict[str, Any]:
        return self.authority.verify(self, expected_scope)


class AutonomousTrainingAuthority:
    """Deterministic evaluator over immutable, administrator-signed policy."""

    def __init__(
        self,
        policy_path: str | Path,
        policy_signature_value: str,
        *,
        approval_authority: TrainingApprovalAuthority,
    ) -> None:
        self.policy_path = Path(policy_path).expanduser().resolve()
        self.approval_authority = approval_authority
        self.source_registry = approval_authority.source_registry
        self.corpus_manifest = approval_authority.corpus_manifest
        self.evidence_root = approval_authority.evidence_root
        try:
            self._policy_key = Ed25519PublicKey.from_public_bytes(
                bytes.fromhex(os.environ.get(POLICY_KEY_ENV, ""))
            )
            self._evidence_key = Ed25519PublicKey.from_public_bytes(
                bytes.fromhex(os.environ.get(EVIDENCE_KEY_ENV, ""))
            )
        except (ValueError, TypeError) as exc:
            raise PermissionError(
                "Autonomous policy and evidence verification public keys must be configured."
            ) from exc
        self._policy_signature = policy_signature_value
        self._policy, self.policy_digest = self._load_policy()

    def _load_policy(self) -> tuple[dict[str, Any], str]:
        try:
            raw = self.policy_path.read_bytes()
            policy = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PermissionError("Trusted autonomous policy is missing or invalid.") from exc
        if not isinstance(policy, dict) or set(policy) != _ALLOWED_TOP_LEVEL:
            raise PermissionError("Trusted autonomous policy has an unsupported schema.")
        if policy.get("schema") != POLICY_SCHEMA:
            raise PermissionError("Trusted autonomous policy schema is unsupported.")
        try:
            self._policy_key.verify(bytes.fromhex(self._policy_signature), _canonical(policy))
        except (InvalidSignature, ValueError, TypeError):
            raise PermissionError("Trusted autonomous policy signature is invalid.")
        if not isinstance(policy.get("policy_id"), str) or not policy["policy_id"]:
            raise PermissionError("Trusted autonomous policy identity is invalid.")
        if not isinstance(policy.get("version"), str) or not policy["version"]:
            raise PermissionError("Trusted autonomous policy version is invalid.")
        categories = policy.get("permitted_source_categories")
        jurisdictions = policy.get("allowed_jurisdictions")
        requirements = policy.get("required_evidence")
        hosts = policy.get("allowed_download_hosts")
        stages = policy.get("stages")
        if (
            not isinstance(categories, list) or not categories
            or any(not isinstance(item, str) or not item for item in categories)
            or not isinstance(jurisdictions, list) or not jurisdictions
            or any(not isinstance(item, str) or not item for item in jurisdictions)
            or not isinstance(requirements, list) or not requirements
            or any(not isinstance(item, str) or not item for item in requirements)
            or not isinstance(hosts, list) or not hosts
            or any(not isinstance(item, str) or not item for item in hosts)
            or not isinstance(stages, dict) or set(stages) != _STAGES
        ):
            raise PermissionError("Trusted autonomous policy is incomplete.")
        if any(host != host.casefold() or "." not in host or "*" in host for host in hosts):
            raise PermissionError("Policy download hosts must be exact lowercase hostnames.")
        for stage, constraints in stages.items():
            if not isinstance(constraints, dict) or set(constraints) != {
                "allowed_licenses", "allowed_rights_statuses", "languages", "content_rules",
                "privacy_rules", "training_configuration", "max_records", "max_text_bytes",
            }:
                raise PermissionError(f"Policy constraints for {stage} are invalid.")
            if (
                not isinstance(constraints["allowed_licenses"], list)
                or not constraints["allowed_licenses"]
                or not isinstance(constraints["allowed_rights_statuses"], list)
                or not constraints["allowed_rights_statuses"]
                or any(
                    not isinstance(value, str) or not value
                    for value in constraints["allowed_licenses"]
                    + constraints["allowed_rights_statuses"]
                )
                or not isinstance(constraints["languages"], list)
                or not constraints["languages"]
                or any(not isinstance(value, str) or not value for value in constraints["languages"])
                or not isinstance(constraints["content_rules"], dict)
                or set(constraints["content_rules"]) != {
                    "minimum_characters", "maximum_characters", "allowed_categories"
                }
                or type(constraints["content_rules"].get("minimum_characters")) is not int
                or type(constraints["content_rules"].get("maximum_characters")) is not int
                or constraints["content_rules"]["minimum_characters"] < 1
                or constraints["content_rules"]["maximum_characters"] < constraints["content_rules"]["minimum_characters"]
                or not isinstance(constraints["content_rules"].get("allowed_categories"), list)
                or any(
                    not isinstance(value, str) or not value
                    for value in constraints["content_rules"].get("allowed_categories", [])
                )
                or not isinstance(constraints["privacy_rules"], dict)
                or set(constraints["privacy_rules"]) != {"blocked_terms", "require_builtin_screen"}
                or not isinstance(constraints["privacy_rules"].get("blocked_terms"), list)
                or any(not isinstance(term, str) or not term for term in constraints["privacy_rules"]["blocked_terms"])
                or constraints["privacy_rules"].get("require_builtin_screen") is not True
                or not isinstance(constraints["training_configuration"], dict)
                or not constraints["training_configuration"]
                or any(
                    not isinstance(key, str)
                    or not isinstance(values, list)
                    or not values
                    for key, values in constraints["training_configuration"].items()
                )
                or type(constraints["max_records"]) is not int
                or constraints["max_records"] <= 0
                or type(constraints["max_text_bytes"]) is not int
                or constraints["max_text_bytes"] <= 0
            ):
                raise PermissionError(f"Policy constraints for {stage} are incomplete.")
        base_constraints = stages["base_pretraining"]
        if (
            base_constraints["allowed_licenses"] != ["public-domain"]
            or base_constraints["allowed_rights_statuses"] != ["verified"]
        ):
            raise PermissionError(
                "Base pretraining policy must permit only verified public-domain material."
            )
        return policy, hashlib.sha256(raw).hexdigest()

    def _load_source_registry(self) -> tuple[dict[str, Any], str]:
        try:
            raw = self.source_registry.read_bytes()
            registry = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PermissionError("Production source registry is missing or invalid.") from exc
        if (
            not isinstance(registry, dict)
            or registry.get("schema_version") != "1.0"
            or not isinstance(registry.get("sources"), list)
        ):
            raise PermissionError("Production source registry schema is invalid.")
        return registry, hashlib.sha256(raw).hexdigest()

    def _source_registry_fingerprint(self) -> str:
        _registry, registry_digest = self._load_source_registry()
        return hashlib.sha256(_canonical({
            "policy_digest": self.policy_digest,
            "source_registry_digest": registry_digest,
        })).hexdigest()

    def discover_and_prepare(
        self,
        discoverers: tuple[Any, ...],
        *,
        evidence_collector: Any,
        stage: TrainingStage,
        ingestion_root: str | Path,
        candidate_root: str | Path,
    ) -> tuple[dict[str, Any], ...]:
        """Discover through configured providers and use governed URL intake.

        Providers and the evidence collector are deployment supplied. The
        signed policy controls allowed hosts, while intake and candidate
        preparation remain delegated to their existing services.
        """
        if (
            not isinstance(discoverers, tuple)
            or not discoverers
            or len(discoverers) > MAX_SOURCE_DISCOVERERS
        ):
            raise ValueError(
                f"Provide between 1 and {MAX_SOURCE_DISCOVERERS} configured source discoverers."
            )
        if not callable(evidence_collector):
            raise TypeError("A configured evidence collector is required.")
        from aviy.data_ingestion.candidate_service import prepare_ingestion_candidates
        from aviy.data_ingestion.url_service import download_and_intake

        results: list[dict[str, Any]] = []
        for discoverer in discoverers:
            discover = getattr(discoverer, "discover", None)
            if not callable(discover):
                raise TypeError("Every source discoverer must provide discover().")
            candidates = discover()
            if (
                not isinstance(candidates, (tuple, list))
                or len(candidates) > MAX_CANDIDATES_PER_DISCOVERER
                or len(results) + len(candidates) > MAX_DISCOVERED_CANDIDATES
            ):
                raise ValueError("Source discovery exceeded the configured candidate limits.")
            for candidate in candidates:
                if not isinstance(candidate, Mapping):
                    results.append({"status": "quarantined", "reason": "invalid_candidate"})
                    continue
                source = candidate.get("source")
                metadata = candidate.get("metadata")
                if not isinstance(source, Mapping) or not isinstance(metadata, dict):
                    results.append({"status": "quarantined", "reason": "missing_source_metadata"})
                    continue
                try:
                    evidence = evidence_collector(source)
                    if not isinstance(evidence, Mapping):
                        raise TypeError("Evidence collector returned an invalid result.")
                    decision = self.evaluate_source(source, evidence, stage=stage)
                    if not decision.eligible:
                        results.append({"decision": decision, "status": "quarantined"})
                        continue
                    url = candidate.get("url")
                    metadata_bindings = {
                        "source_id": source.get("source_id"),
                        "source_uri": source.get("source_uri"),
                        "revision": source.get("revision"),
                        "license_id": source.get("license_id"),
                        "language": source.get("language"),
                    }
                    if (
                        not isinstance(url, str)
                        or any(metadata.get(key) != value for key, value in metadata_bindings.items())
                        or metadata.get("source_uri") != url
                    ):
                        results.append({
                            "decision": decision,
                            "status": "quarantined",
                            "reason": "source_metadata_mismatch",
                        })
                        continue
                    intake = download_and_intake(
                        url,
                        metadata,
                        allowed_hosts=list(self._policy["allowed_download_hosts"]),
                        storage_root=ingestion_root,
                    )
                    package = prepare_ingestion_candidates(
                        intake["ingestion"]["ingestion_id"],
                        ingestion_root=ingestion_root,
                        output_root=candidate_root,
                    )
                    results.append({
                        "decision": decision,
                        "status": "prepared_for_governance_review",
                        "ingestion": intake["ingestion"],
                        "candidate_package": package,
                        "source_metadata": dict(source),
                        "verified_evidence": {
                            name: dict(item) for name, item in evidence.items()
                            if isinstance(item, Mapping)
                        },
                        "stage": stage,
                    })
                except (OSError, ValueError, TypeError, TimeoutError, URLError) as exc:
                    results.append({
                        "status": "quarantined",
                        "reason": f"source_processing_failed:{type(exc).__name__}",
                    })
        return tuple(results)

    def evaluate_source(
        self,
        source: Mapping[str, Any],
        evidence: Mapping[str, Mapping[str, Any]],
        *,
        stage: TrainingStage,
    ) -> EligibilityDecision:
        """Evaluate exact, independently collected evidence; uncertainty quarantines."""
        if stage not in _STAGES:
            raise ValueError("Unknown training stage")
        if not isinstance(source, Mapping) or not isinstance(evidence, Mapping):
            raise TypeError("Source and collected evidence must be mappings.")
        if any(not isinstance(name, str) or not name for name in evidence):
            raise TypeError("Evidence identifiers must be non-empty strings.")
        reasons: list[str] = []
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            source_id = "unknown"
            reasons.append("missing_source_id")
        source_identity = " ".join(
            str(source.get(field, ""))
            for field in ("source_id", "source_name", "source_uri", "source_type")
        ).casefold()
        if any(marker in source_identity for marker in _UNRESOLVED_SOURCE_MARKERS):
            reasons.append("source_is_explicitly_unresolved")
        source_uri = source.get("source_uri")
        try:
            parsed_uri = urlsplit(source_uri) if isinstance(source_uri, str) else None
            uri_valid = bool(
                parsed_uri
                and parsed_uri.scheme in {"http", "https"}
                and parsed_uri.hostname
                and parsed_uri.hostname.casefold() in self._policy["allowed_download_hosts"]
                and parsed_uri.username is None
                and parsed_uri.password is None
                and (
                    parsed_uri.port is None
                    or parsed_uri.scheme == "http" and parsed_uri.port == 80
                    or parsed_uri.scheme == "https" and parsed_uri.port == 443
                )
                and not parsed_uri.fragment
            )
        except ValueError:
            uri_valid = False
        if not uri_valid:
            reasons.append("source_uri_not_allowlisted")
        reasons.extend(self._source_registry_conflicts(source, stage))
        constraints = self._policy["stages"][stage]
        if source.get("language") not in constraints["languages"]:
            reasons.append("source_language_not_permitted_or_missing")
        if source.get("source_category") not in self._policy["permitted_source_categories"]:
            reasons.append("source_category_not_permitted")
        if source.get("jurisdiction") not in self._policy["allowed_jurisdictions"]:
            reasons.append("jurisdiction_not_permitted_or_missing")
        if source.get("license_id") not in constraints["allowed_licenses"]:
            reasons.append("license_not_permitted_or_missing")
        if source.get("rights_status") not in constraints["allowed_rights_statuses"]:
            reasons.append("rights_status_not_verified_or_permitted")
        if source.get("restrictions") != []:
            reasons.append("restrictions_present_or_unknown")
        if source.get("license_id") == "public-domain" and (
            source.get("public_domain_status") != "verified"
            or source.get("public_domain_basis") is None
        ):
            reasons.append("public_domain_basis_not_verified")
        if stage == "base_pretraining" and (
            source.get("license_id") != "public-domain"
            or source.get("rights_status") != "verified"
            or source.get("public_domain_status") != "verified"
            or source.get("public_domain_jurisdiction") != source.get("jurisdiction")
            or not isinstance(source.get("public_domain_basis"), str)
            or not source.get("public_domain_basis", "").strip()
        ):
            reasons.append("base_pretraining_requires_verified_public_domain")
        required = set(self._policy["required_evidence"])
        if stage == "base_pretraining":
            required.update({
                "underlying_content_rights", "jurisdiction_legal_basis", "collection_scope"
            })
        if not required.issubset(evidence):
            reasons.append("required_evidence_missing")
        for name in sorted(evidence):
            item = evidence[name]
            if not isinstance(item, Mapping):
                reasons.append(f"evidence_invalid:{name}")
                continue
            reference = item.get("reference")
            digest = item.get("sha256")
            if (
                item.get("status") != "verified"
                or not isinstance(reference, str) or not reference.strip()
                or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or item.get("machine_verifiable") is not True
                or item.get("source_id") != source_id
                or item.get("revision") != source.get("revision")
                or not self._verify_evidence_signature(name, item)
                or not self._verify_evidence_artifact(item)
            ):
                reasons.append(f"evidence_unverified:{name}")
        if stage == "base_pretraining":
            for name in (
                "underlying_content_rights", "jurisdiction_legal_basis", "collection_scope"
            ):
                item = evidence.get(name)
                if (
                    not isinstance(item, Mapping)
                    or item.get("status") != "verified"
                    or not isinstance(item.get("reference"), str)
                    or not item.get("reference")
                    or not isinstance(item.get("sha256"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
                    or item.get("machine_verifiable") is not True
                    or item.get("source_id") != source_id
                    or item.get("revision") != source.get("revision")
                    or item.get("jurisdiction") != source.get("public_domain_jurisdiction")
                    or not isinstance(item.get("authority"), str)
                    or not item.get("authority", "").strip()
                    or not isinstance(item.get("legal_basis"), str)
                    or not item.get("legal_basis", "").strip()
                    or not self._verify_evidence_signature(name, item)
                    or not self._verify_evidence_artifact(item)
                ):
                    reasons.append(f"base_public_domain_evidence_missing:{name}")
        try:
            evidence_bytes = _canonical(evidence)
        except (TypeError, ValueError):
            evidence_bytes = b"invalid"
            reasons.append("evidence_not_canonical")
        evidence_digest = hashlib.sha256(evidence_bytes).hexdigest()
        status = "eligible" if not reasons else "quarantined"
        decision = EligibilityDecision(
            status=status,
            policy_id=self._policy["policy_id"],
            policy_version=self._policy["version"],
            source_id=source_id,
            stage=stage,
            reasons=tuple(reasons),
            evidence_digest=evidence_digest,
        )
        self.approval_authority.record_machine_decision(
            policy_id=decision.policy_id,
            policy_digest=self.policy_digest,
            decision_digest=hashlib.sha256(_canonical(decision.__dict__)).hexdigest(),
            decision_status=status,
            source_id=decision.source_id,
            stage=decision.stage,
            reasons=decision.reasons,
        )
        return decision

    def _source_registry_conflicts(
        self, source: Mapping[str, Any], stage: TrainingStage
    ) -> list[str]:
        try:
            registry, _digest_value = self._load_source_registry()
        except PermissionError:
            return ["source_registry_missing_or_invalid"]
        if any(not isinstance(item, dict) for item in registry["sources"]):
            return ["source_registry_entry_invalid"]
        matches = [
            item for item in registry["sources"]
            if item.get("source_id") == source.get("source_id")
        ]
        if not matches:
            return ["source_registry_not_registered"]
        if len(matches) != 1:
            return ["source_registry_duplicate_entries"]
        registration = matches[0]
        if any(
            field not in registration or field not in source
            for field in _REQUIRED_SOURCE_REGISTRY_FIELDS
        ):
            return ["source_registry_metadata_incomplete"]
        if any(
            registration.get(field) != source.get(field)
            for field in _SOURCE_REGISTRY_FIELDS
        ):
            return ["source_registry_conflict"]
        if registration.get("approval_status") in {"rejected", "blocked"}:
            return ["source_registry_rejects_source"]
        if (
            registration.get("approval_status") != "approved"
            or registration.get("license_status") != "approved"
            or registration.get("training_allowed") is not True
        ):
            return ["source_registry_not_approved_for_training"]
        try:
            fingerprint_source_registry(self.source_registry, stage)
        except PermissionError:
            return ["source_registry_not_approved_for_stage"]
        return []

    def _verify_evidence_signature(self, evidence_type: str, item: Mapping[str, Any]) -> bool:
        payload = {
            "evidence_type": evidence_type,
            "source_id": item.get("source_id"),
            "revision": item.get("revision"),
            "status": item.get("status"),
            "reference": item.get("reference"),
            "sha256": item.get("sha256"),
            "artifact_path": item.get("artifact_path"),
            "jurisdiction": item.get("jurisdiction"),
            "authority": item.get("authority"),
            "legal_basis": item.get("legal_basis"),
        }
        try:
            self._evidence_key.verify(
                bytes.fromhex(str(item.get("attestation", ""))), _canonical(payload)
            )
        except (InvalidSignature, ValueError, TypeError):
            return False
        return True

    def _verify_evidence_artifact(self, item: Mapping[str, Any]) -> bool:
        relative = item.get("artifact_path")
        digest = item.get("sha256")
        if not isinstance(relative, str) or not relative or not isinstance(digest, str):
            return False
        try:
            root = self.evidence_root.resolve(strict=True)
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                return False
            observed = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return False
        return hmac.compare_digest(observed, digest)

    def validate_machine_dataset(
        self,
        dataset: object,
        authorization: MachineTrainingAuthorization,
    ) -> dict[str, Any]:
        if not isinstance(authorization, MachineTrainingAuthorization):
            raise PermissionError("Machine authorization handle is invalid.")
        if authorization.authority._scope_for(authorization).stage == "base_pretraining":
            raise PermissionError(
                "Base pretraining requires the existing human legal-review approval path."
            )
        records = getattr(dataset, "records", None)
        _require_unique_record_ids(records)
        if fingerprint_prepared_dataset(dataset) != authorization.authority._dataset_digest(
            authorization
        ):
            raise PermissionError("Prepared dataset does not match machine authorization.")
        audit = getattr(dataset, "audit", None)
        if audit is None or getattr(audit, "accepted", 0) <= 0 or any(
            getattr(audit, name, False) is not True
            for name in (
                "provenance_complete", "privacy_scan_passed", "split_integrity_passed"
            )
        ):
            raise PermissionError("Prepared dataset failed required governance screens.")
        return self.verify(authorization, authorization.authority._scope_for(authorization))

    def _dataset_digest(self, authorization: MachineTrainingAuthorization) -> str:
        return self._load_authorization(authorization)["scope"]["dataset_fingerprint"]

    def _scope_for(self, authorization: MachineTrainingAuthorization) -> TrainingApprovalScope:
        payload = self._load_authorization(authorization)
        raw = payload["scope"]
        return TrainingApprovalScope(
            stage=raw["stage"],
            dataset_fingerprint=raw["dataset_fingerprint"],
            source_registry_fingerprint=raw["source_registry_fingerprint"],
            corpus_manifest_fingerprint=raw["corpus_manifest_fingerprint"],
            tokenizer_fingerprint=raw["tokenizer_fingerprint"],
            training_configuration_fingerprint=raw["training_configuration_fingerprint"],
        )

    def build_scope(
        self,
        *,
        stage: TrainingStage,
        dataset_fingerprint: str,
        tokenizer_fingerprint: str | None,
        training_configuration: dict[str, Any],
        manifest_digest: str,
    ) -> TrainingApprovalScope:
        return TrainingApprovalScope(
            stage=stage,
            dataset_fingerprint=_digest(dataset_fingerprint, "dataset_fingerprint"),
            source_registry_fingerprint=self._source_registry_fingerprint(),
            corpus_manifest_fingerprint=_digest(manifest_digest, "manifest_digest"),
            tokenizer_fingerprint=tokenizer_fingerprint,
            training_configuration_fingerprint=training_configuration_fingerprint(
                training_configuration
            ),
        )

    def build_scope_for_authorization(
        self,
        authorization: MachineTrainingAuthorization,
        *,
        stage: TrainingStage,
        dataset_fingerprint: str,
        tokenizer_fingerprint: str | None,
        training_configuration: dict[str, Any],
    ) -> TrainingApprovalScope:
        if authorization.authority is not self:
            raise PermissionError("Machine authorization belongs to another authority.")
        return self.build_scope(
            stage=stage,
            dataset_fingerprint=dataset_fingerprint,
            tokenizer_fingerprint=tokenizer_fingerprint,
            training_configuration=training_configuration,
            manifest_digest=authorization.manifest_digest,
        )

    def issue(
        self,
        *,
        decision: EligibilityDecision,
        source: Mapping[str, Any],
        evidence: Mapping[str, Mapping[str, Any]],
        dataset: object,
        stage: TrainingStage,
        tokenizer_fingerprint: str | None,
        training_configuration: dict[str, Any],
        expires_in_seconds: int = 3600,
    ) -> MachineTrainingAuthorization:
        if stage == "base_pretraining":
            raise PermissionError(
                "Machine authorization cannot replace required human legal review for base pretraining."
            )
        recomputed = self.evaluate_source(source, evidence, stage=stage)
        if (
            not decision.eligible
            or decision != recomputed
            or decision.policy_id != self._policy["policy_id"]
            or decision.evidence_digest != hashlib.sha256(_canonical(evidence)).hexdigest()
        ):
            raise PermissionError("Only an eligible decision under this policy can authorize training.")
        if decision.stage != stage:
            raise PermissionError("Machine eligibility decision has the wrong training stage.")
        records = getattr(dataset, "records", None)
        if not isinstance(records, (tuple, list)) or not records:
            raise PermissionError("Machine authorization requires a non-empty prepared dataset.")
        _require_unique_record_ids(records)
        if not any(getattr(record, "split", None) == "train" for record in records):
            raise PermissionError("Machine authorization requires a training split.")
        constraints = self._policy["stages"][stage]
        permitted_configuration = constraints["training_configuration"]
        if (
            not isinstance(training_configuration, dict)
            or set(training_configuration) != set(permitted_configuration)
            or any(
                training_configuration[key] not in permitted_configuration[key]
                for key in permitted_configuration
            )
        ):
            raise PermissionError("Training configuration is outside the trusted stage policy.")
        rules = constraints["content_rules"]
        privacy = constraints["privacy_rules"]
        if len(records) > constraints["max_records"]:
            raise PermissionError("Prepared dataset exceeds the trusted policy record limit.")
        total_bytes = 0
        for record in records:
            text = getattr(record, "text", None)
            if text is None and isinstance(getattr(record, "prompt", None), str):
                text = f"{record.prompt}\n{getattr(record, 'response', '')}"
            record_source = getattr(record, "source_id", None)
            if not isinstance(text, str) or record_source != decision.source_id:
                raise PermissionError("Prepared records do not match the eligible source.")
            if (
                getattr(record, "source_uri", None) != source.get("source_uri")
                or getattr(record, "dataset_revision", None) != source.get("revision")
                or getattr(record, "language", None) != source.get("language")
            ):
                raise PermissionError("Prepared record provenance does not match verified source evidence.")
            if len(text) < rules["minimum_characters"] or len(text) > rules["maximum_characters"]:
                raise PermissionError("Prepared record violates trusted content length criteria.")
            total_bytes += len(text.encode("utf-8"))
            if privacy_issues(text):
                raise PermissionError("Prepared record failed built-in privacy screening.")
            folded = text.casefold()
            if any(term.casefold() in folded for term in privacy["blocked_terms"]):
                raise PermissionError("Prepared record matches a trusted privacy exclusion rule.")
            record_category = getattr(
                record, "content_category", getattr(record, "category", None)
            )
            if rules["allowed_categories"] and record_category not in rules["allowed_categories"]:
                raise PermissionError("Prepared record category is not permitted by policy.")
            language = getattr(record, "language", None)
            if language not in constraints["languages"]:
                raise PermissionError("Prepared record language is not permitted by policy.")
            if getattr(record, "license", None) not in constraints["allowed_licenses"]:
                raise PermissionError("Prepared record license is not permitted by policy.")
            record_stage = getattr(record, "training_stage", None)
            if record_stage != stage:
                raise PermissionError("Prepared record is not explicitly bound to this training stage.")
        if total_bytes > constraints["max_text_bytes"]:
            raise PermissionError("Prepared dataset exceeds the trusted policy byte limit.")
        if type(expires_in_seconds) is not int or not 1 <= expires_in_seconds <= MAX_AUTHORIZATION_TTL_SECONDS:
            raise ValueError("Machine authorization expiry is invalid.")
        fingerprint = fingerprint_prepared_dataset(dataset)
        scope = self.build_scope(
            stage=stage,
            dataset_fingerprint=fingerprint,
            tokenizer_fingerprint=tokenizer_fingerprint,
            training_configuration=training_configuration,
            manifest_digest=hashlib.sha256(_canonical({
                "schema": "aviy-machine-corpus-manifest-v1",
                "policy_digest": self.policy_digest,
                "decision_digest": hashlib.sha256(_canonical(decision.__dict__)).hexdigest(),
                "source_id": decision.source_id,
                "source_uri": source.get("source_uri"),
                "revision": source.get("revision"),
                "stage": stage,
                "dataset_fingerprint": fingerprint,
                "evidence_digest": decision.evidence_digest,
                "records": [
                    {
                        "record_id": getattr(record, "record_id", ""),
                        "source_id": getattr(record, "source_id", ""),
                        "content_sha256": hashlib.sha256((
                            getattr(record, "text", None)
                            or f"{getattr(record, 'prompt', '')}\n{getattr(record, 'response', '')}"
                        ).encode("utf-8")).hexdigest(),
                        "license": getattr(record, "license", ""),
                        "split": getattr(record, "split", ""),
                    }
                    for record in records
                ],
            })).hexdigest(),
        )
        manifest = {
            "schema": "aviy-machine-corpus-manifest-v1",
            "policy_digest": self.policy_digest,
            "decision_digest": hashlib.sha256(_canonical(decision.__dict__)).hexdigest(),
            "eligibility_decision": decision.__dict__,
            "source_evidence": dict(source),
            "evidence": {name: dict(item) for name, item in evidence.items()},
            "source_id": decision.source_id,
            "source_uri": source.get("source_uri"),
            "revision": source.get("revision"),
            "stage": stage,
            "dataset_fingerprint": fingerprint,
            "evidence_digest": decision.evidence_digest,
            "records": [
                {
                    "record_id": getattr(record, "record_id", ""),
                    "source_id": getattr(record, "source_id", ""),
                    "content_sha256": hashlib.sha256((
                        getattr(record, "text", None)
                        or f"{getattr(record, 'prompt', '')}\n{getattr(record, 'response', '')}"
                    ).encode("utf-8")).hexdigest(),
                    "license": getattr(record, "license", ""),
                    "split": getattr(record, "split", ""),
                }
                for record in records
            ],
        }
        scope = self.build_scope(
            stage=stage,
            dataset_fingerprint=fingerprint,
            tokenizer_fingerprint=tokenizer_fingerprint,
            training_configuration=training_configuration,
            manifest_digest=hashlib.sha256(_canonical(manifest)).hexdigest(),
        )
        if hashlib.sha256(_canonical(manifest)).hexdigest() != scope.corpus_manifest_fingerprint:
            raise PermissionError("Machine corpus manifest fingerprint is inconsistent.")
        return self.approval_authority.issue_machine_authorization(
            scope,
            policy_id=decision.policy_id,
            policy_digest=self.policy_digest,
            decision_digest=hashlib.sha256(_canonical(decision.__dict__)).hexdigest(),
            policy_signature=self._policy_signature,
            decision=decision,
            source=source,
            evidence=evidence,
            dataset=dataset,
            machine_manifest=manifest,
            expires_in_seconds=expires_in_seconds,
            machine_authority=self,
        )

    def _load_authorization(self, authorization: MachineTrainingAuthorization) -> dict[str, Any]:
        return self.approval_authority.load_machine_authorization(authorization)

    def validate_issuance_payload(
        self,
        *,
        scope: TrainingApprovalScope,
        decision: EligibilityDecision,
        source: Mapping[str, Any],
        evidence: Mapping[str, Mapping[str, Any]],
        dataset: object,
        manifest: Mapping[str, Any],
    ) -> None:
        """Recheck machine gates at the only point that writes an authorization."""
        if scope.stage == "base_pretraining":
            raise PermissionError(
                "Base pretraining requires the existing human legal-review approval path."
            )
        recomputed = self.evaluate_source(source, evidence, stage=scope.stage)
        fingerprint = fingerprint_prepared_dataset(dataset)
        if (
            not decision.eligible
            or decision != recomputed
            or decision.stage != scope.stage
            or decision.policy_id != self._policy["policy_id"]
            or fingerprint != scope.dataset_fingerprint
            or scope.source_registry_fingerprint != self._source_registry_fingerprint()
            or manifest.get("dataset_fingerprint") != fingerprint
            or manifest.get("policy_digest") != self.policy_digest
            or manifest.get("decision_digest")
            != hashlib.sha256(_canonical(decision.__dict__)).hexdigest()
            or manifest.get("eligibility_decision") != decision.__dict__
            or manifest.get("source_evidence") != dict(source)
            or manifest.get("evidence") != {name: dict(item) for name, item in evidence.items()}
            or manifest.get("evidence_digest") != decision.evidence_digest
            or manifest.get("source_id") != decision.source_id
            or manifest.get("source_uri") != source.get("source_uri")
            or manifest.get("revision") != source.get("revision")
            or manifest.get("stage") != scope.stage
        ):
            raise PermissionError("Machine issuance evidence or dataset does not satisfy policy.")
        records = getattr(dataset, "records", None)
        _require_unique_record_ids(records)
        audit = getattr(dataset, "audit", None)
        constraints = self._policy["stages"][scope.stage]
        if (
            not isinstance(records, (tuple, list)) or not records
            or audit is None or getattr(audit, "accepted", 0) <= 0
            or any(getattr(audit, field, False) is not True for field in (
                "provenance_complete", "privacy_scan_passed", "split_integrity_passed"
            ))
            or not any(getattr(record, "split", None) == "train" for record in records)
        ):
            raise PermissionError("Machine issuance dataset failed required preparation gates.")
        expected_records = []
        total_bytes = 0
        rules = constraints["content_rules"]
        privacy = constraints["privacy_rules"]
        for record in records:
            text = getattr(record, "text", None)
            if text is None and isinstance(getattr(record, "prompt", None), str):
                text = f"{record.prompt}\n{getattr(record, 'response', '')}"
            if not isinstance(text, str):
                raise PermissionError("Machine issuance record content is invalid.")
            content_digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            expected_records.append({
                "record_id": getattr(record, "record_id", ""),
                "source_id": getattr(record, "source_id", ""),
                "content_sha256": content_digest,
                "license": getattr(record, "license", ""),
                "split": getattr(record, "split", ""),
            })
            total_bytes += len(text.encode("utf-8"))
            category = getattr(record, "content_category", "")
            if (
                getattr(record, "source_id", None) != decision.source_id
                or getattr(record, "source_uri", None) != source.get("source_uri")
                or getattr(record, "dataset_revision", None) != source.get("revision")
                or getattr(record, "language", None) not in constraints["languages"]
                or getattr(record, "license", None) not in constraints["allowed_licenses"]
                or getattr(record, "training_stage", None) != scope.stage
                or (rules["allowed_categories"] and category not in rules["allowed_categories"])
                or not rules["minimum_characters"] <= len(text) <= rules["maximum_characters"]
                or privacy_issues(text)
                or any(term.casefold() in text.casefold() for term in privacy["blocked_terms"])
            ):
                raise PermissionError("Machine issuance record violates trusted policy criteria.")
        if (
            len(records) > constraints["max_records"]
            or total_bytes > constraints["max_text_bytes"]
            or manifest.get("records") != expected_records
        ):
            raise PermissionError("Machine corpus manifest does not match eligible records.")

    def verify(
        self,
        authorization: MachineTrainingAuthorization,
        expected_scope: TrainingApprovalScope,
    ) -> dict[str, Any]:
        if expected_scope.stage == "base_pretraining":
            raise PermissionError(
                "Machine authorization cannot replace required human legal review for base pretraining."
            )
        _policy, current_digest = self._load_policy()
        if current_digest != authorization.policy_digest:
            raise PermissionError("Administrator policy changed after machine authorization.")
        if expected_scope.source_registry_fingerprint != self._source_registry_fingerprint():
            raise PermissionError("Production source registry changed after machine authorization.")
        payload = self._load_authorization(authorization)
        if payload.get("scope") != asdict(expected_scope):
            raise PermissionError("Machine authorization scope does not match.")
        manifest = payload.get("machine_corpus_manifest")
        if not isinstance(manifest, dict):
            raise PermissionError("Machine authorization evidence manifest is invalid.")
        source = manifest.get("source_evidence")
        evidence = manifest.get("evidence")
        if not isinstance(source, dict) or not isinstance(evidence, dict):
            raise PermissionError("Machine authorization evidence manifest is invalid.")
        decision = self.evaluate_source(source, evidence, stage=expected_scope.stage)
        if (
            not decision.eligible
            or _canonical(decision.__dict__)
            != _canonical(manifest.get("eligibility_decision"))
            or hashlib.sha256(_canonical(decision.__dict__)).hexdigest()
            != authorization.decision_digest
        ):
            raise PermissionError("Machine eligibility evidence no longer verifies.")
        return self.approval_authority.verify_machine_authorization(
            authorization, expected_scope=expected_scope,
            current_policy_digest=current_digest,
        )


def verify_source_evidence_file(path: str | Path, expected_sha256: str) -> bytes:
    """Read and hash evidence bytes; no semantic/legal inference is performed."""
    expected = _digest(expected_sha256, "expected_sha256")
    try:
        payload = Path(path).read_bytes()
    except OSError as exc:
        raise PermissionError("Evidence file is missing or unreadable.") from exc
    if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), expected):
        raise PermissionError("Evidence file does not match its captured digest.")
    return payload

