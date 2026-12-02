"""Turn an existing technical candidate package into a governed training package.

This module deliberately stops before training. It verifies candidate-package
integrity and provenance, prepares a deterministic dataset, and delegates all
eligibility and authorization decisions to the signed autonomous authority.
It never grants human approval or authorizes base pretraining.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from aviy.data.pipeline import (
    DatasetAudit,
    DatasetRecord,
    PreparedDataset,
    normalize_text,
    prepare_dataset,
    read_jsonl,
    write_jsonl,
)
from aviy.training.authorization import TrainingStage, fingerprint_prepared_dataset
from aviy.training.autonomous import (
    AutonomousTrainingAuthority,
    EligibilityDecision,
    MachineTrainingAuthorization,
)


@dataclass(frozen=True)
class GovernedTrainingPackage:
    """Prepared data and machine authorization; no training process is started."""

    status: str
    package_id: str
    stage: str
    source_id: str
    dataset_fingerprint: str
    candidate_report_sha256: str
    dataset_path: Path
    audit_path: Path
    receipt_path: Path
    prepared_dataset: PreparedDataset
    eligibility: EligibilityDecision
    authorization: MachineTrainingAuthorization


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise PermissionError(f"{label} is missing or invalid.") from exc
    if not isinstance(value, dict):
        raise PermissionError(f"{label} must be a JSON object.")
    return value


def _candidate_file(package_root: Path, filename: str) -> Path:
    path = (package_root / filename).resolve(strict=True)
    if not path.is_relative_to(package_root) or not path.is_file():
        raise PermissionError("Candidate package output escapes its package directory.")
    return path


def _load_candidates(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except (json.JSONDecodeError, RecursionError) as exc:
                    raise PermissionError(
                        f"Candidate JSONL is invalid at line {line_number}."
                    ) from exc
                if not isinstance(value, dict):
                    raise PermissionError(
                        f"Candidate at line {line_number} is not an object."
                    )
                records.append(value)
    except OSError as exc:
        raise PermissionError("Candidate records are unavailable.") from exc
    return records


def _verify_candidate_report(
    package_root: Path,
    source: Mapping[str, Any],
) -> tuple[dict[str, Any], Path, str]:
    report_path = _candidate_file(package_root, "candidate_preparation_report.json")
    report = _read_json(report_path, "Candidate preparation report")
    if (
        report.get("schema_version") != "1.0"
        or report.get("status")
        != "CANDIDATES_PREPARED_PENDING_HUMAN_AND_RIGHTS_REVIEW"
    ):
        raise PermissionError("Candidate package is not in the expected pending-review state.")
    try:
        ingestion_id = str(uuid.UUID(report.get("ingestion_id", "")))
    except (ValueError, AttributeError, TypeError) as exc:
        raise PermissionError("Candidate package ingestion identity is invalid.") from exc
    if ingestion_id != report.get("ingestion_id", "").casefold():
        raise PermissionError("Candidate package ingestion identity is not canonical.")

    expected_source = {
        "source_id": source.get("source_id"),
        "source_uri": source.get("source_uri"),
        "source_revision": source.get("revision"),
        "declared_license_id": source.get("license_id"),
    }
    if any(report.get(key) != value for key, value in expected_source.items()):
        raise PermissionError("Candidate package provenance conflicts with verified source.")

    gates = report.get("approval_gates")
    if not isinstance(gates, dict) or any(
        (
            gates.get("public_domain_status") != "UNVERIFIED",
            gates.get("underlying_content_rights") != "PENDING_LEGAL_VERIFICATION",
            gates.get("jurisdiction_legal_signoff") != "PENDING",
            gates.get("source_registry_approval") is not False,
            gates.get("tokenizer_training_authorized") is not False,
            gates.get("pretraining_authorized") is not False,
            gates.get("training_started") is not False,
            gates.get("human_content_review") != "PENDING",
            gates.get("independent_privacy_review") != "PENDING",
        )
    ):
        raise PermissionError("Candidate package approval state is not safely pending.")
    if (
        report.get("production_source_registry_changed") is not False
        or report.get("original_ingestion_files_modified") is not False
    ):
        raise PermissionError("Candidate package reports an unexpected source mutation.")

    outputs = report.get("outputs")
    hashes = report.get("output_sha256")
    if not isinstance(outputs, dict) or not isinstance(hashes, dict):
        raise PermissionError("Candidate package output metadata is incomplete.")
    if outputs.get("english_candidates") != "english_candidates.jsonl":
        raise PermissionError("Candidate package English output path is unsupported.")
    candidate_path = _candidate_file(package_root, "english_candidates.jsonl")
    observed = _sha256_bytes(candidate_path.read_bytes())
    if hashes.get("english_candidates.jsonl") != observed:
        raise PermissionError("Candidate package English output hash does not match.")
    report_digest = _sha256_bytes(report_path.read_bytes())
    return report, candidate_path, report_digest


def _verify_ingestion_origin(
    report: Mapping[str, Any],
    candidates: list[dict[str, Any]],
    *,
    source: Mapping[str, Any],
    ingestion_root: str | Path,
    authority: AutonomousTrainingAuthority,
) -> None:
    """Bind candidate records to the local ingestion artifacts and provenance."""
    ingestion_id = report.get("ingestion_id")
    root = Path(ingestion_root).expanduser().resolve(strict=True)
    run_dir = (root / "runs" / str(ingestion_id)).resolve(strict=True)
    if not run_dir.is_relative_to(root) or run_dir.parent != (root / "runs").resolve():
        raise PermissionError("Ingestion run escapes the configured ingestion root.")
    input_dir = (run_dir / "input").resolve(strict=True)
    records_path = (input_dir / "normalized_records.jsonl").resolve(strict=True)
    metadata_path = (input_dir / "source_metadata.json").resolve(strict=True)
    if (
        not input_dir.is_relative_to(run_dir)
        or not records_path.is_relative_to(input_dir)
        or not metadata_path.is_relative_to(input_dir)
    ):
        raise PermissionError("Ingestion input escapes its run directory.")

    ingestion_report = _read_json(run_dir / "ingestion_report.json", "Original ingestion report")
    if (
        ingestion_report.get("ingestion_id") != ingestion_id
        or ingestion_report.get("status") == "INGESTED_EVALUATION_FAILED"
        or ingestion_report.get("original_file_preserved") is not True
        or ingestion_report.get("production_source_registry_changed") is not False
        or ingestion_report.get("records_approved_for_training") is not False
        or ingestion_report.get("tokenizer_training_authorized") is not False
        or ingestion_report.get("pretraining_authorized") is not False
        or ingestion_report.get("training_started") is not False
    ):
        raise PermissionError("Original ingestion report is invalid or not safely pending.")

    records_bytes = records_path.read_bytes()
    metadata_bytes = metadata_path.read_bytes()
    if (
        _sha256_bytes(records_bytes) != report.get("input_records_sha256")
        or _sha256_bytes(records_bytes) != ingestion_report.get("normalized_records_sha256")
        or _sha256_bytes(metadata_bytes) != report.get("source_metadata_sha256")
    ):
        raise PermissionError("Original ingestion inputs no longer match candidate provenance.")

    original_filename = ingestion_report.get("original_filename")
    if (
        not isinstance(original_filename, str)
        or not original_filename
        or Path(original_filename).name != original_filename
    ):
        raise PermissionError("Original ingestion filename is invalid.")
    original_file = (input_dir / original_filename).resolve(strict=True)
    if not original_file.is_relative_to(input_dir):
        raise PermissionError("Original source file escapes the ingestion input directory.")
    source_bytes = original_file.read_bytes()
    source_digest = _sha256_bytes(source_bytes)
    if source_digest != ingestion_report.get("input_sha256"):
        raise PermissionError("Original downloaded source bytes no longer match ingestion.")

    authority_policy_hosts = set(authority._policy["allowed_download_hosts"])
    provenance_path = (run_dir / "url_retrieval_provenance.json").resolve()
    provenance_present = report.get("url_retrieval_provenance_present")
    source_uri = source.get("source_uri")
    try:
        source_scheme = urlsplit(source_uri).scheme if isinstance(source_uri, str) else ""
    except ValueError:
        source_scheme = ""
    if source_scheme in {"http", "https"} and provenance_present is not True:
        raise PermissionError("Remote source ingestion requires URL retrieval provenance.")
    if provenance_present is True:
        if not provenance_path.is_file() or not provenance_path.is_relative_to(run_dir):
            raise PermissionError("URL retrieval provenance is missing or outside the run.")
        provenance = _read_json(provenance_path, "URL retrieval provenance")
        try:
            final_url = urlsplit(provenance.get("final_url", ""))
            final_host = (
                final_url.hostname.rstrip(".").encode("idna").decode("ascii").casefold()
                if final_url.hostname else ""
            )
            final_port = final_url.port
            original_url = urlsplit(provenance.get("original_url", ""))
        except (AttributeError, TypeError, UnicodeError, ValueError):
            final_url = None
            final_host = ""
            final_port = None
            original_url = None
        if (
            provenance != report.get("url_retrieval_provenance")
            or provenance.get("schema_version") != "1.0"
            or provenance.get("sha256") != source_digest
            or provenance.get("bytes") != len(source_bytes)
            or provenance.get("original_url") != source_uri
            or original_url is None
            or original_url.scheme not in {"http", "https"}
            or final_url is None
            or final_url.scheme not in {"http", "https"}
            or final_url.username is not None
            or final_url.password is not None
            or final_url.fragment
            or (
                final_port is not None
                and not (
                    final_url.scheme == "http" and final_port == 80
                    or final_url.scheme == "https" and final_port == 443
                )
            )
            or not final_host
            or final_host not in authority_policy_hosts
            or provenance.get("allowed_hosts") != sorted(authority_policy_hosts)
            or provenance.get("content_type") not in {
                "application/octet-stream", "application/json", "application/x-ndjson",
                "application/ndjson", "text/plain", "text/csv", "application/csv",
            }
            or type(provenance.get("bytes")) is not int
            or not 1 <= provenance.get("bytes", 0) <= 50 * 1024 * 1024
            or provenance.get("public_domain_status") != "UNVERIFIED"
            or provenance.get("legal_rights_independently_verified") is not False
            or provenance.get("records_approved_for_training") is not False
            or provenance.get("tokenizer_training_authorized") is not False
            or provenance.get("pretraining_authorized") is not False
            or provenance.get("training_started") is not False
        ):
            raise PermissionError("URL retrieval provenance does not match original source bytes.")
    elif (
        provenance_present is not False
        or report.get("url_retrieval_provenance") is not None
        or provenance_path.exists()
    ):
        raise PermissionError("Candidate package URL provenance state is inconsistent.")

    metadata = _read_json(metadata_path, "Original ingestion source metadata")
    for field, expected in (
        ("source_id", source.get("source_id")),
        ("source_uri", source.get("source_uri")),
        ("revision", source.get("revision")),
        ("license_id", source.get("license_id")),
    ):
        if metadata.get(field) != expected:
            raise PermissionError("Original ingestion metadata conflicts with verified source.")

    input_format = ingestion_report.get("input_format")
    if not isinstance(input_format, str):
        raise PermissionError("Original ingestion format is missing.")
    from aviy.data_ingestion.service import _normalize_records, _parse_records

    try:
        parsed_records = _parse_records(source_bytes, input_format)
        normalized_records = _normalize_records(
            parsed_records, metadata, source_digest
        )
        expected_normalized = "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in normalized_records
        ).encode("utf-8")
    except (KeyError, ValueError, TypeError, UnicodeDecodeError, RecursionError) as exc:
        raise PermissionError("Original source bytes cannot reproduce normalized records.") from exc
    if expected_normalized != records_bytes:
        raise PermissionError("Normalized records do not reproduce from original source bytes.")

    originals: dict[str, dict[str, Any]] = {}
    try:
        with records_path.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise PermissionError("Original ingestion record is not an object.")
                record_id = item.get("record_id")
                text = item.get("text")
                if (
                    not isinstance(record_id, str)
                    or not record_id
                    or record_id != record_id.strip()
                    or record_id in originals
                    or not isinstance(text, str)
                    or item.get("source_id") != source.get("source_id")
                    or item.get("source_uri") != source.get("source_uri")
                    or item.get("source_revision") != source.get("revision")
                    or item.get("license_id") != source.get("license_id")
                    or item.get("language") != source.get("language")
                    or item.get("script") != "Latn"
                ):
                    raise PermissionError(
                        f"Original ingestion record provenance/content is invalid at line {line_number}."
                    )
                originals[record_id] = {
                    "text": normalize_text(text),
                    "record": item,
                }
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise PermissionError("Original ingestion records are missing or invalid.") from exc
    for candidate in candidates:
        record_id = candidate.get("record_id")
        text = candidate.get("text")
        original = originals.get(record_id) if isinstance(record_id, str) else None
        if original is None or text != original["text"]:
            raise PermissionError("Candidate record does not match its original ingested record.")
        item = original["record"]
        for candidate_field, original_field in (
            ("source_id", "source_id"),
            ("source_uri", "source_uri"),
            ("source_revision", "source_revision"),
            ("license_id", "license_id"),
            ("language", "language"),
        ):
            if candidate.get(candidate_field) != item.get(original_field):
                raise PermissionError("Candidate record provenance changed after ingestion.")
        if candidate.get("script") != "Latn":
            raise PermissionError("Candidate record script is not approved English Latin script.")


def _to_dataset_records(
    candidates: list[dict[str, Any]],
    *,
    source: Mapping[str, Any],
    stage: TrainingStage,
    allowed_categories: list[str],
) -> list[DatasetRecord]:
    if not candidates:
        raise PermissionError("Candidate package contains no English training candidates.")
    records: list[DatasetRecord] = []
    seen_ids: set[str] = set()
    source_id = source.get("source_id")
    source_uri = source.get("source_uri")
    revision = source.get("revision")
    license_id = source.get("license_id")
    language = source.get("language")
    for candidate in candidates:
        record_id = candidate.get("record_id")
        text = candidate.get("text")
        candidate_source = candidate.get("source_id", source_id)
        candidate_uri = candidate.get("source_uri", source_uri)
        candidate_revision = candidate.get("source_revision", candidate.get("dataset_revision", revision))
        candidate_license = candidate.get("license_id", candidate.get("license", license_id))
        candidate_language = candidate.get("language")
        category = candidate.get("content_category", candidate.get("category"))
        digest = candidate.get("candidate_content_sha256")
        if (
            not isinstance(record_id, str)
            or not record_id
            or record_id != record_id.strip()
            or record_id in seen_ids
        ):
            raise PermissionError("Candidate records require unique canonical record IDs.")
        seen_ids.add(record_id)
        if not isinstance(text, str) or not text.strip():
            raise PermissionError("Candidate record text is missing or invalid.")
        if _sha256_bytes(text.encode("utf-8")) != digest:
            raise PermissionError("Candidate record content hash does not match.")
        if (
            candidate_source != source_id
            or candidate_uri != source_uri
            or candidate_revision != revision
            or candidate_license != license_id
            or candidate_language != language
        ):
            raise PermissionError("Candidate record provenance conflicts with verified source.")
        if not isinstance(category, str) or (
            allowed_categories and category not in allowed_categories
        ):
            raise PermissionError("Candidate record category is missing or not permitted.")
        if (
            candidate.get("candidate_preparation_status") != "PENDING_HUMAN_REVIEW"
            or candidate.get("rights_review_status") != "PENDING"
            or candidate.get("content_review_status") != "PENDING"
            or candidate.get("privacy_review_status") != "PENDING"
            or candidate.get("approved_for_training") is not False
            or candidate.get("records_approved_for_training") is not False
            or candidate.get("tokenizer_training_authorized") is not False
            or candidate.get("pretraining_authorized") is not False
            or candidate.get("training_started") is not False
        ):
            raise PermissionError("Candidate record approval state is not safely pending.")
        records.append(
            DatasetRecord(
                text=text,
                source_id=str(source_id),
                license=str(license_id),
                approved_for_training=False,
                source_uri=str(source_uri),
                record_id=record_id,
                dataset_revision=str(revision),
                license_uri=str(source.get("license_uri", "")),
                language=str(language),
                language_script=str(candidate.get("script", "")),
                retrieved_at=str(candidate.get("retrieved_at", "")),
                training_stage=stage,
                content_category=category,
                processing_history=("candidate_package_integrity_verified",),
                privacy_screening="candidate_technical_screen_passed",
                duplicate_screening="candidate_duplicate_screen_passed",
            )
        )
    return records


def load_governed_training_dataset(package_root: str | Path) -> PreparedDataset:
    """Reload the persisted dataset and recheck its receipt-bound fingerprint."""
    root = Path(package_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise PermissionError("Governed training package must be a directory.")
    receipt = _read_json(root / "authorization_receipt.json", "Authorization receipt")
    if (
        receipt.get("schema") != "aviy-governed-training-package-v1"
        or receipt.get("status") != "AUTHORIZED_NOT_STARTED"
        or receipt.get("training_started") is not False
        or receipt.get("human_approval_granted") is not False
    ):
        raise PermissionError("Governed training package receipt is invalid.")
    records = read_jsonl(root / "prepared_dataset.jsonl")
    audit_payload = _read_json(root / "dataset_audit.json", "Dataset audit")
    audit_fields = {item.name for item in fields(DatasetAudit)}
    if not audit_fields.issubset(audit_payload):
        raise PermissionError("Persisted dataset audit is incomplete.")
    audit = DatasetAudit(**{name: audit_payload[name] for name in audit_fields})
    prepared = PreparedDataset(records=tuple(records), audit=audit)
    if (
        not audit.passed
        or fingerprint_prepared_dataset(prepared) != receipt.get("dataset_fingerprint")
    ):
        raise PermissionError("Persisted dataset does not match its authorization receipt.")
    return prepared


def load_governed_training_authorization(
    receipt_path: str | Path,
    *,
    authority: AutonomousTrainingAuthority,
) -> MachineTrainingAuthorization:
    """Rehydrate a signed machine handle from its receipt and protected ledger."""
    receipt = _read_json(
        Path(receipt_path).expanduser().resolve(strict=True),
        "Authorization receipt",
    )
    if (
        receipt.get("schema") != "aviy-governed-training-package-v1"
        or receipt.get("status") != "AUTHORIZED_NOT_STARTED"
        or receipt.get("authorization_kind") != "machine"
        or receipt.get("training_started") is not False
        or receipt.get("human_approval_granted") is not False
    ):
        raise PermissionError("Receipt does not describe a pending machine authorization.")
    authorization = MachineTrainingAuthorization(
        authority=authority,
        authorization_id=str(receipt.get("machine_authorization_id", "")),
        policy_id=str(receipt.get("policy_id", "")),
        policy_digest=str(receipt.get("policy_digest", "")),
        decision_digest=str(receipt.get("decision_digest", "")),
        manifest_digest=str(receipt.get("manifest_digest", "")),
    )
    authority._load_authorization(authorization)
    return authorization


def discover_prepare_and_authorize(
    discoverers: tuple[Any, ...],
    *,
    authority: AutonomousTrainingAuthority,
    evidence_collector: Any,
    stage: TrainingStage,
    ingestion_root: str | Path,
    candidate_root: str | Path,
    output_root: str | Path,
    tokenizer_fingerprint: str | None,
    training_configuration: dict[str, Any],
    seed: int = 42,
    expires_in_seconds: int = 3600,
) -> tuple[dict[str, Any], ...]:
    """Run discovery through machine authorization without launching training."""
    if stage == "base_pretraining":
        raise PermissionError(
            "Base pretraining requires the existing human legal-review approval path."
        )
    if stage not in {"tokenizer_training", "supervised_finetuning"}:
        raise ValueError("Unsupported autonomous training stage.")
    discovered = authority.discover_and_prepare(
        discoverers,
        evidence_collector=evidence_collector,
        stage=stage,
        ingestion_root=ingestion_root,
        candidate_root=candidate_root,
    )
    results: list[dict[str, Any]] = []
    for item in discovered:
        if item.get("status") != "prepared_for_governance_review":
            results.append(item)
            continue
        source = item.get("source_metadata")
        evidence = item.get("verified_evidence")
        candidate_package = item.get("candidate_package")
        output_directory = (
            candidate_package.get("output_directory")
            if isinstance(candidate_package, dict)
            else None
        )
        try:
            if not isinstance(source, Mapping) or not isinstance(evidence, Mapping):
                raise PermissionError("Discovery result is missing verified source evidence.")
            if not isinstance(output_directory, str) or not output_directory:
                raise PermissionError("Discovery result is missing its candidate package path.")
            package = prepare_governed_training_package(
                output_directory,
                authority=authority,
                source=source,
                evidence=evidence,
                stage=stage,
                tokenizer_fingerprint=tokenizer_fingerprint,
                training_configuration=training_configuration,
                output_root=output_root,
                ingestion_root=ingestion_root,
                seed=seed,
                expires_in_seconds=expires_in_seconds,
            )
            results.append({
                "status": package.status,
                "stage": stage,
                "source_id": package.source_id,
                "package": package,
            })
        except (OSError, ValueError, TypeError, PermissionError, RuntimeError) as exc:
            results.append({
                "status": "quarantined",
                "stage": stage,
                "source_id": source.get("source_id") if isinstance(source, Mapping) else None,
                "reason": f"dataset_authorization_failed:{type(exc).__name__}",
            })
    return tuple(results)


def prepare_governed_training_package(
    candidate_package: str | Path,
    *,
    authority: AutonomousTrainingAuthority,
    source: Mapping[str, Any],
    evidence: Mapping[str, Mapping[str, Any]],
    stage: TrainingStage,
    tokenizer_fingerprint: str | None,
    training_configuration: dict[str, Any],
    output_root: str | Path,
    ingestion_root: str | Path = "data/ingestion",
    seed: int = 42,
    expires_in_seconds: int = 3600,
) -> GovernedTrainingPackage:
    """Prepare, authorize, and persist a governed package without starting training.

    Machine authorization is limited to tokenizer training and supervised
    fine-tuning. Base pretraining always remains on the separate human legal
    approval path. Candidate review flags are checked, never changed to approved.
    """
    if stage == "base_pretraining":
        raise PermissionError(
            "Base pretraining requires the existing human legal-review approval path."
        )
    if stage not in {"tokenizer_training", "supervised_finetuning"}:
        raise ValueError("Unsupported autonomous training stage.")
    if not isinstance(authority, AutonomousTrainingAuthority):
        raise TypeError("A trusted AutonomousTrainingAuthority is required.")
    if not isinstance(source, Mapping) or not isinstance(evidence, Mapping):
        raise TypeError("Verified source metadata and evidence mappings are required.")
    if not isinstance(training_configuration, dict):
        raise TypeError("Training configuration must be a dictionary.")

    package_root = Path(candidate_package).expanduser().resolve(strict=True)
    if not package_root.is_dir():
        raise PermissionError("Candidate package must be a directory.")
    report, candidate_path, report_digest = _verify_candidate_report(package_root, source)
    stage_policy = authority._policy["stages"][stage]
    candidates = _load_candidates(candidate_path)
    _verify_ingestion_origin(
        report, candidates, source=source, ingestion_root=ingestion_root,
        authority=authority,
    )
    counts = report.get("counts")
    if not isinstance(counts, dict) or counts.get("english_candidates") != len(candidates):
        raise PermissionError("Candidate package record count does not match its report.")
    dataset_records = _to_dataset_records(
        candidates,
        source=source,
        stage=stage,
        allowed_categories=stage_policy["content_rules"]["allowed_categories"],
    )
    prepared = prepare_dataset(
        dataset_records,
        allowed_licenses=stage_policy["allowed_licenses"],
        seed=seed,
        minimum_characters=stage_policy["content_rules"]["minimum_characters"],
        maximum_characters=stage_policy["content_rules"]["maximum_characters"],
        allow_unapproved_records=True,
    )
    if (
        not prepared.audit.passed
        or prepared.audit.accepted != len(dataset_records)
        or any(record.approved_for_training is not False for record in prepared.records)
    ):
        raise PermissionError("Prepared candidate dataset failed integrity or governance checks.")

    decision = authority.evaluate_source(source, evidence, stage=stage)
    if not decision.eligible:
        raise PermissionError(
            "Source is not eligible under the signed policy: " + ", ".join(decision.reasons)
        )
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    package_id = str(uuid.uuid4())
    destination = root / package_id
    temporary = Path(tempfile.mkdtemp(prefix=f".{package_id}.", dir=root))
    try:
        dataset_path = temporary / "prepared_dataset.jsonl"
        audit_path = temporary / "dataset_audit.json"
        receipt_path = temporary / "authorization_receipt.json"
        write_jsonl(prepared.records, dataset_path)
        audit_path.write_text(
            json.dumps(prepared.audit.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        authorization = authority.issue(
            decision=decision,
            source=source,
            evidence=evidence,
            dataset=prepared,
            stage=stage,
            tokenizer_fingerprint=tokenizer_fingerprint,
            training_configuration=training_configuration,
            expires_in_seconds=expires_in_seconds,
        )
        receipt = {
            "schema": "aviy-governed-training-package-v1",
            "status": "AUTHORIZED_NOT_STARTED",
            "package_id": package_id,
            "stage": stage,
            "source_id": decision.source_id,
            "policy_id": decision.policy_id,
            "policy_version": decision.policy_version,
            "policy_digest": authority.policy_digest,
            "candidate_report_sha256": report_digest,
            "dataset_fingerprint": fingerprint_prepared_dataset(prepared),
            "machine_authorization_id": authorization.authorization_id,
            "decision_digest": authorization.decision_digest,
            "manifest_digest": authorization.manifest_digest,
            "authorization_kind": "machine",
            "human_approval_granted": False,
            "training_started": False,
        }
        receipt_path.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        if destination.exists():
            raise FileExistsError("Governed package destination already exists.")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)

    return GovernedTrainingPackage(
        status="authorized_not_started",
        package_id=package_id,
        stage=stage,
        source_id=decision.source_id,
        dataset_fingerprint=fingerprint_prepared_dataset(prepared),
        candidate_report_sha256=report_digest,
        dataset_path=destination / "prepared_dataset.jsonl",
        audit_path=destination / "dataset_audit.json",
        receipt_path=destination / "authorization_receipt.json",
        prepared_dataset=prepared,
        eligibility=decision,
        authorization=authorization,
    )
