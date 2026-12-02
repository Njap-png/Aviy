"""Prepare technically screened dataset candidates without granting approval."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
SECRET_RE = re.compile(
    r"(?:api[_-]?key|password|secret|access[_-]?token)\s*[:=]\s*\S+",
    re.IGNORECASE,
)
PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")
ENGLISH_CODES = {"en", "eng", "english"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def _privacy_issues(value: str) -> list[str]:
    issues: list[str] = []
    if EMAIL_RE.search(value):
        issues.append("possible_email")
    for match in PHONE_RE.finditer(value):
        candidate = match.group(0)
        digits = sum(character.isdigit() for character in candidate)
        formatted = candidate.startswith("+") or any(
            character in " ()-." for character in candidate
        )
        if 8 <= digits <= 15 and formatted:
            issues.append("possible_phone_number")
            break
    if SECRET_RE.search(value):
        issues.append("possible_secret")
    if PRIVATE_KEY_RE.search(value):
        issues.append("private_key_marker")
    return issues


def _is_english(language: str) -> bool:
    normalized = language.strip().casefold().replace("_", "-")
    return normalized in ENGLISH_CODES or normalized.startswith("en-")


def _is_latin_script(script: str) -> bool:
    return script.strip().casefold() == "latn"


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def prepare_ingestion_candidates(
    ingestion_id: str,
    *,
    ingestion_root: str | Path = Path("data/ingestion"),
    output_root: str | Path = Path("data/candidate_reviews"),
    minimum_characters: int = 40,
    maximum_characters: int = 100_000,
) -> dict[str, Any]:
    """Create a separate technical-review package for one ingestion run.

    This function never approves rights, content, privacy, or training use.
    Original ingestion files and the production source registry are read-only.
    """
    try:
        normalized_id = str(uuid.UUID(ingestion_id))
    except (ValueError, AttributeError) as exc:
        raise ValueError("ingestion_id must be a valid UUID.") from exc

    if normalized_id != ingestion_id.casefold():
        raise ValueError("ingestion_id must use canonical UUID formatting.")
    if minimum_characters < 1:
        raise ValueError("minimum_characters must be positive.")
    if maximum_characters < minimum_characters:
        raise ValueError("maximum_characters must be at least minimum_characters.")

    root = Path(ingestion_root).expanduser().resolve()
    run_dir = (root / "runs" / normalized_id).resolve()
    if run_dir.parent != (root / "runs").resolve() or not run_dir.is_dir():
        raise FileNotFoundError(f"Ingestion run not found: {normalized_id}")

    records_path = run_dir / "input" / "normalized_records.jsonl"
    metadata_path = run_dir / "input" / "source_metadata.json"
    report_path = run_dir / "ingestion_report.json"
    provenance_path = run_dir / "url_retrieval_provenance.json"

    for required in (records_path, metadata_path, report_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required ingestion artifact missing: {required}")

    ingestion_report = json.loads(report_path.read_text(encoding="utf-8"))
    if ingestion_report.get("ingestion_id") != normalized_id:
        raise ValueError("Ingestion report ID does not match requested run.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise TypeError("Ingestion source metadata must be a JSON object.")

    output_base = Path(output_root).expanduser().resolve()
    output_base.mkdir(parents=True, exist_ok=True)
    destination = output_base / normalized_id
    if destination.exists():
        raise FileExistsError(
            f"Candidate review package already exists; refusing overwrite: {destination}"
        )

    english: list[dict[str, Any]] = []
    non_english: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()
    counts = {
        "records_total": 0,
        "english_candidates": 0,
        "non_english_candidates": 0,
        "quarantined": 0,
        "duplicate_texts": 0,
        "privacy_flagged": 0,
        "missing_language": 0,
        "missing_script": 0,
        "non_latin_script": 0,
        "invalid_records": 0,
    }

    with records_path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            counts["records_total"] += 1
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, RecursionError):
                quarantined.append({
                    "line_number": line_number,
                    "issues": ["invalid_json"],
                })
                counts["invalid_records"] += 1
                continue

            if not isinstance(record, dict):
                quarantined.append({
                    "line_number": line_number,
                    "issues": ["record_not_object"],
                })
                counts["invalid_records"] += 1
                continue

            candidate = dict(record)
            issues: list[str] = []
            text = candidate.get("text")
            if not isinstance(text, str):
                issues.append("text_missing_or_not_string")
                normalized = ""
            else:
                normalized = _normalize_text(text)
                if len(normalized) < minimum_characters:
                    issues.append("text_below_minimum_length")
                if len(normalized) > maximum_characters:
                    issues.append("text_above_maximum_length")
                if any(
                    unicodedata.category(character) == "Cc"
                    and character not in "\t\n\r"
                    for character in normalized
                ):
                    issues.append("disallowed_control_character")

            record_id = candidate.get("record_id")
            if not isinstance(record_id, str) or not record_id.strip():
                issues.append("missing_or_invalid_record_id")
            elif record_id != record_id.strip():
                issues.append("noncanonical_record_id")
            elif record_id in seen_ids:
                issues.append("duplicate_record_id")
            else:
                seen_ids.add(record_id)

            if normalized:
                content_hash = hashlib.sha256(
                    normalized.encode("utf-8")
                ).hexdigest()
                candidate["candidate_content_sha256"] = content_hash
                if content_hash in seen_hashes:
                    issues.append("duplicate_normalized_text")
                    counts["duplicate_texts"] += 1
                else:
                    seen_hashes.add(content_hash)
                privacy = _privacy_issues(normalized)
                if privacy:
                    issues.extend(privacy)
                    counts["privacy_flagged"] += 1

            language_value = candidate.get("language", metadata.get("language"))
            if not isinstance(language_value, str) or not language_value.strip():
                issues.append("language_missing")
                counts["missing_language"] += 1
                language = ""
            else:
                language = language_value.strip()

            script_value = candidate.get("script") or metadata.get("script")
            if _is_english(language):
                if not isinstance(script_value, str) or not script_value.strip():
                    issues.append("script_missing")
                    counts["missing_script"] += 1
                elif not _is_latin_script(script_value):
                    issues.append("script_not_latin")
                    counts["non_latin_script"] += 1
                else:
                    candidate["script"] = script_value.strip()

            if issues:
                quarantined.append({
                    "line_number": line_number,
                    "record_id": record_id if isinstance(record_id, str) else None,
                    "issues": sorted(set(issues)),
                    "record": candidate,
                })
                continue

            candidate["text"] = normalized
            candidate["language"] = language
            candidate["candidate_preparation_status"] = "PENDING_HUMAN_REVIEW"
            candidate["rights_review_status"] = "PENDING"
            candidate["content_review_status"] = "PENDING"
            candidate["privacy_review_status"] = "PENDING"
            candidate["approved_for_training"] = False
            candidate["records_approved_for_training"] = False
            candidate["tokenizer_training_authorized"] = False
            candidate["pretraining_authorized"] = False
            candidate["training_started"] = False

            if _is_english(language):
                english.append(candidate)
                counts["english_candidates"] += 1
            else:
                non_english.append(candidate)
                counts["non_english_candidates"] += 1

    counts["quarantined"] = len(quarantined)
    source_digest = _sha256(metadata_path)
    input_digest = _sha256(records_path)
    provenance = None
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if not isinstance(provenance, dict):
            raise ValueError("URL retrieval provenance must be a JSON object.")

    report = {
        "schema_version": "1.0",
        "status": "CANDIDATES_PREPARED_PENDING_HUMAN_AND_RIGHTS_REVIEW",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "ingestion_id": normalized_id,
        "source_id": metadata.get("source_id"),
        "source_name": metadata.get("source_name"),
        "source_uri": metadata.get("source_uri"),
        "source_revision": metadata.get("revision"),
        "declared_license_id": metadata.get("license_id"),
        "input_records_sha256": input_digest,
        "source_metadata_sha256": source_digest,
        "url_retrieval_provenance_present": provenance is not None,
        "url_retrieval_provenance": provenance,
        "minimum_characters": minimum_characters,
        "maximum_characters": maximum_characters,
        "counts": counts,
        "outputs": {
            "english_candidates": "english_candidates.jsonl",
            "non_english_candidates": "non_english_candidates.jsonl",
            "quarantined": "quarantined.jsonl",
        },
        "approval_gates": {
            "public_domain_status": "UNVERIFIED",
            "underlying_content_rights": "PENDING_LEGAL_VERIFICATION",
            "jurisdiction_legal_signoff": "PENDING",
            "source_registry_approval": False,
            "human_content_review": "PENDING",
            "independent_privacy_review": "PENDING",
            "tokenizer_training_authorized": False,
            "pretraining_authorized": False,
            "training_started": False,
        },
        "production_source_registry_changed": False,
        "original_ingestion_files_modified": False,
        "note": (
            "Technical candidate screening is not legal clearance, source "
            "approval, record approval, privacy clearance, or training authorization."
        ),
    }

    temporary = Path(tempfile.mkdtemp(prefix=f".{normalized_id}.", dir=output_base))
    try:
        _write_jsonl(temporary / "english_candidates.jsonl", english)
        _write_jsonl(temporary / "non_english_candidates.jsonl", non_english)
        _write_jsonl(temporary / "quarantined.jsonl", quarantined)
        report["output_sha256"] = {
            name: _sha256(temporary / name)
            for name in (
                "english_candidates.jsonl",
                "non_english_candidates.jsonl",
                "quarantined.jsonl",
            )
        }
        with (temporary / "candidate_preparation_report.json").open(
            "x", encoding="utf-8", newline="\n"
        ) as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        if destination.exists():
            raise FileExistsError(
                f"Candidate review package already exists: {destination}"
            )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)

    report["output_directory"] = str(destination)
    return report

