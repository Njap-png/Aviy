"""Deterministic, evidence-bound corpus preparation and signed manifests.

This module prepares a metadata-only corpus manifest from the M7 ingestion review
package. It never grants training approval or starts a tokenizer/model job.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

from aviy.data_ingestion.record_rights import (
    _read_rights_events,
    _verify_evidence,
)
from aviy.data_ingestion.review_service import (
    _load_package,
    _read_events,
)

SIGNING_KEY_ENV = "AVIY_CORPUS_MANIFEST_SIGNING_KEY"
SIGNING_KEY_ID_ENV = "AVIY_CORPUS_MANIFEST_SIGNING_KEY_ID"
_SCHEMA = "aviy-prepared-corpus-manifest-v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_STAGES = {"tokenizer_training", "base_pretraining", "supervised_finetuning"}


class CorpusPreparationError(ValueError):
    """Corpus preparation failed a provenance, rights, or integrity gate."""


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CorpusPreparationError("Manifest data must be canonical JSON.") from exc


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def _is_english(value: object) -> bool:
    if not isinstance(value, str):
        return False
    language = value.strip().casefold().replace("_", "-")
    return language in {"en", "eng", "english"} or language.startswith("en-")


def _split(group_id: str, seed: int, ratios: tuple[float, float, float]) -> str:
    digest = hashlib.sha256(f"{seed}:{group_id}".encode()).hexdigest()
    fraction = int(digest, 16) / (1 << 256)
    if fraction < ratios[0]:
        return "train"
    if fraction < ratios[0] + ratios[1]:
        return "validation"
    return "test"


def _signing_material(
    signing_key: str | bytes | None, key_id: str | None
) -> tuple[bytes, str]:
    raw_key: str | bytes | None = signing_key
    if raw_key is None:
        raw_key = os.environ.get(SIGNING_KEY_ENV)
    selected_id = key_id or os.environ.get(SIGNING_KEY_ID_ENV)
    if isinstance(raw_key, str):
        try:
            key = bytes.fromhex(raw_key)
        except ValueError as exc:
            raise CorpusPreparationError(
                f"{SIGNING_KEY_ENV} must contain hexadecimal key material."
            ) from exc
    elif isinstance(raw_key, bytes):
        key = raw_key
    else:
        key = b""
    if len(key) < 32:
        raise CorpusPreparationError(
            "A dedicated corpus-manifest signing key of at least 32 bytes is required."
        )
    if (
        not isinstance(selected_id, str)
        or not selected_id.strip()
        or len(selected_id) > 128
        or selected_id != selected_id.strip()
    ):
        raise CorpusPreparationError(
            f"A non-empty {SIGNING_KEY_ID_ENV} is required."
        )
    return key, selected_id


def _safe_package_files(package: Path) -> None:
    for name in (
        "candidate_preparation_report.json",
        "english_candidates.jsonl",
        "non_english_candidates.jsonl",
        "quarantined.jsonl",
    ):
        path = package / name
        if path.is_symlink() or not path.is_file():
            raise CorpusPreparationError(f"Candidate artifact is missing or unsafe: {name}")


def _prepare_payload(
    ingestion_id: str,
    *,
    candidate_root: str | Path,
    seed: int,
    ratios: tuple[float, float, float],
) -> dict[str, Any]:
    package, report, candidates = _load_package(ingestion_id, candidate_root)
    _safe_package_files(package)
    report_path = package / "candidate_preparation_report.json"
    report_bytes = report_path.read_bytes()
    report_sha = hashlib.sha256(report_bytes).hexdigest()
    provenance = report.get("url_retrieval_provenance")
    if not isinstance(provenance, dict):
        raise CorpusPreparationError("M7 source-registry retrieval provenance is required.")
    if provenance.get("rights_review_decision") != "APPROVE_SCOPE":
        raise CorpusPreparationError("Source-level rights scope is not approved.")
    for field in (
        "source_registry_metadata_fingerprint",
        "source_registry_record_fingerprint",
    ):
        if not isinstance(provenance.get(field), str) or not _SHA256.fullmatch(provenance[field]):
            raise CorpusPreparationError(f"Missing or invalid {field}.")
    if provenance.get("rights_review_human_only") is not True:
        raise CorpusPreparationError("Source rights evidence must remain human-review evidence.")

    review_events = _read_events(package)
    rights_events = _read_rights_events(package)
    latest_review: dict[str, dict[str, dict[str, Any]]] = {}
    for event in review_events:
        latest_review.setdefault(event["record_id"], {})[event["review_type"]] = event
    latest_rights: dict[str, dict[str, Any]] = {}
    for event in rights_events:
        latest_rights[event["record_id"]] = event

    source_id = report.get("source_id")
    source_uri = report.get("source_uri")
    source_revision = report.get("source_revision")
    license_id = report.get("declared_license_id")
    if not all(isinstance(v, str) and v.strip() for v in (
        source_id, source_uri, source_revision, license_id
    )):
        raise CorpusPreparationError("Candidate report source identity is incomplete.")

    candidate_rows = candidates["english_candidates.jsonl"]
    seen_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    group_splits: dict[str, str] = {}
    accepted: list[dict[str, Any]] = []
    quarantined: list[dict[str, str]] = []

    for item in candidates["quarantined.jsonl"]:
        record_id = item.get("record_id")
        if isinstance(record_id, str) and record_id.strip():
            reason = ",".join(sorted(item.get("issues", [])))
            quarantined.append({
                "record_id": record_id,
                "reason": f"candidate_preparation_quarantine:{reason or 'unspecified'}",
            })
        else:
            line_number = item.get("line_number", "unknown")
            quarantined.append({
                "record_id": f"quarantined-line-{line_number}",
                "reason": "candidate_preparation_quarantine:invalid_or_missing_record_id",
            })

    for record in candidates["non_english_candidates.jsonl"]:
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise CorpusPreparationError("Non-English candidate record has no stable ID.")
        if record_id in seen_ids:
            raise CorpusPreparationError("Candidate record IDs must be unique across language queues.")
        seen_ids.add(record_id)
        quarantined.append({"record_id": record_id, "reason": "non_english_dataset_scope"})

    for record in candidate_rows:
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip() or record_id in seen_ids:
            raise CorpusPreparationError("Candidate record IDs must be unique and non-empty.")
        seen_ids.add(record_id)
        text = record.get("text")
        if not isinstance(text, str):
            quarantined.append({"record_id": record_id, "reason": "invalid_text"})
            continue
        normalized = _normalize_text(text)
        content_sha = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if (
            not normalized
            or record.get("candidate_content_sha256") != content_sha
            or not _is_english(record.get("language"))
            or record.get("source_id") != source_id
            or record.get("source_uri") != source_uri
            or record.get("source_revision") != source_revision
            or record.get("license_id") != license_id
        ):
            quarantined.append({"record_id": record_id, "reason": "candidate_or_provenance_mismatch"})
            continue
        review = latest_review.get(record_id, {})
        content_event = review.get("content")
        privacy_event = review.get("privacy")
        if (
            content_event is None
            or content_event.get("decision") != "approve"
            or privacy_event is None
            or privacy_event.get("decision") != "clear"
            or privacy_event.get("sequence", 0) <= content_event.get("sequence", 0)
        ):
            quarantined.append({"record_id": record_id, "reason": "missing_or_stale_content_privacy_review"})
            continue

        rights_event = latest_rights.get(record_id)
        if rights_event is None or rights_event.get("decision") != "APPROVE_SCOPE":
            quarantined.append({"record_id": record_id, "reason": "missing_or_non_approving_record_rights"})
            continue
        expected_rights = {
            "candidate_content_sha256": content_sha,
            "candidate_report_sha256": report_sha,
            "source_id": source_id,
            "source_uri": source_uri,
            "source_revision": source_revision,
            "license_id": license_id,
            "source_registry_metadata_fingerprint": provenance["source_registry_metadata_fingerprint"],
            "source_registry_record_fingerprint": provenance["source_registry_record_fingerprint"],
            "source_rights_review_decision": "APPROVE_SCOPE",
            "content_review_event_sha256": content_event["event_sha256"],
            "privacy_review_event_sha256": privacy_event["event_sha256"],
        }
        if any(rights_event.get(key) != value for key, value in expected_rights.items()):
            quarantined.append({"record_id": record_id, "reason": "stale_or_mismatched_record_rights"})
            continue
        permitted = rights_event.get("permitted_uses")
        if (
            not isinstance(permitted, list)
            or not permitted
            or permitted != sorted(set(permitted))
            or any(stage not in _STAGES for stage in permitted)
            or rights_event.get("authority") != "RECORD_RIGHTS_EVIDENCE_ONLY_NOT_TRAINING_APPROVAL"
            or any(rights_event.get(flag) is not False for flag in (
                "formal_record_approval_performed",
                "legal_rights_independently_verified",
                "tokenizer_training_authorized",
                "pretraining_authorized",
                "training_started",
            ))
        ):
            quarantined.append({"record_id": record_id, "reason": "invalid_record_rights_scope_or_authority"})
            continue
        _verify_evidence(package, rights_event.get("evidence"))

        previous = seen_hashes.get(content_sha)
        if previous is not None:
            quarantined.append({"record_id": record_id, "reason": f"duplicate_content_of:{previous}"})
            continue
        seen_hashes[content_sha] = record_id

        group_id = record.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            group_id = record_id
        group_id = group_id.strip()
        split = _split(group_id, seed, ratios)
        previous_split = group_splits.setdefault(group_id, split)
        if previous_split != split:
            raise CorpusPreparationError("Related records crossed deterministic splits.")
        accepted.append({
            "record_id": record_id,
            "content_sha256": content_sha,
            "source_id": source_id,
            "source_uri": source_uri,
            "source_revision": source_revision,
            "license_id": license_id,
            "language": "en",
            "group_id": group_id,
            "split": split,
            "content_review_event_id": content_event["event_id"],
            "content_review_event_sha256": content_event["event_sha256"],
            "privacy_review_event_id": privacy_event["event_id"],
            "privacy_review_event_sha256": privacy_event["event_sha256"],
            "record_rights_event_id": rights_event["event_id"],
            "record_rights_event_sha256": rights_event["event_sha256"],
            "permitted_uses": permitted,
        })

    if not accepted:
        raise CorpusPreparationError("No candidates passed all current evidence gates.")
    accepted.sort(key=lambda item: item["record_id"])
    split_counts = {
        split: sum(item["split"] == split for item in accepted)
        for split in ("train", "validation", "test")
    }
    candidate_hashes = {
        name: hashlib.sha256((package / name).read_bytes()).hexdigest()
        for name in (
            "english_candidates.jsonl",
            "non_english_candidates.jsonl",
            "quarantined.jsonl",
        )
    }
    return {
        "schema": _SCHEMA,
        "ingestion_id": report["ingestion_id"],
        "candidate_report_sha256": report_sha,
        "candidate_artifact_sha256": candidate_hashes,
        "source": {
            "source_id": source_id,
            "source_uri": source_uri,
            "source_revision": source_revision,
            "license_id": license_id,
            "source_registry_metadata_fingerprint": provenance["source_registry_metadata_fingerprint"],
            "source_registry_record_fingerprint": provenance["source_registry_record_fingerprint"],
        },
        "preparation": {
            "normalization": "unicode-nfc-whitespace-collapse-v1",
            "seed": seed,
            "split_ratios": {
                "train": ratios[0],
                "validation": ratios[1],
                "test": ratios[2],
            },
        },
        "record_count": len(accepted),
        "split_counts": split_counts,
        "records": accepted,
        "quarantined": sorted(quarantined, key=lambda item: (item["record_id"], item["reason"])),
        "training_authorized": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "supervised_finetuning_authorized": False,
        "training_started": False,
        "test_split_training_allowed": False,
    }


def _validate_split_config(
    seed: int, train_ratio: float, validation_ratio: float, test_ratio: float
) -> tuple[float, float, float]:
    ratios = (train_ratio, validation_ratio, test_ratio)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise CorpusPreparationError("seed must be a non-negative integer.")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 1
        for value in ratios
    ) or abs(sum(ratios) - 1.0) > 1e-9:
        raise CorpusPreparationError("Split ratios must be in [0,1] and sum to 1.")
    return tuple(float(value) for value in ratios)  # type: ignore[return-value]


def _seal(payload: dict[str, Any], key: bytes, key_id: str) -> dict[str, Any]:
    body = {**payload, "key_id": key_id, "signature_algorithm": "HMAC-SHA256"}
    manifest_sha = _digest(body)
    signed = {**body, "manifest_sha256": manifest_sha}
    signature = hmac.new(key, _canonical(signed), hashlib.sha256).hexdigest()
    return {**signed, "signature": signature}


def build_signed_corpus_manifest(
    ingestion_id: str,
    *,
    output_path: str | Path,
    candidate_root: str | Path = Path("data/candidate_reviews"),
    signing_key: str | bytes | None = None,
    key_id: str | None = None,
    seed: int = 42,
    train_ratio: float = 0.90,
    validation_ratio: float = 0.05,
    test_ratio: float = 0.05,
) -> dict[str, Any]:
    """Build a deterministic, signed manifest; never authorizes training."""
    key, selected_key_id = _signing_material(signing_key, key_id)
    ratios = _validate_split_config(seed, train_ratio, validation_ratio, test_ratio)
    payload = _prepare_payload(
        ingestion_id, candidate_root=candidate_root, seed=seed, ratios=ratios
    )
    manifest = _seal(payload, key, selected_key_id)
    destination = Path(output_path).expanduser().absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise CorpusPreparationError("Manifest destination cannot be a symlink.")
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            dir=destination.parent, prefix=f".{destination.name}.",
            suffix=".tmp", delete=False,
        ) as stream:
            temporary = stream.name
            json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return manifest


def verify_signed_corpus_manifest(
    manifest_path: str | Path,
    *,
    ingestion_id: str,
    candidate_root: str | Path = Path("data/candidate_reviews"),
    signing_key: str | bytes | None = None,
    trusted_key_id: str | None = None,
) -> dict[str, Any]:
    """Verify signature and recompute every live candidate/review/rights dependency."""
    key, configured_key_id = _signing_material(signing_key, trusted_key_id)
    candidate_path = Path(manifest_path).expanduser().absolute()
    if candidate_path.is_symlink():
        raise CorpusPreparationError("Manifest file cannot be a symlink.")
    path = candidate_path.resolve()
    if not path.is_file():
        raise CorpusPreparationError("Manifest file is missing or unsafe.")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorpusPreparationError("Manifest file is missing or invalid.") from exc
    if not isinstance(manifest, dict):
        raise CorpusPreparationError("Manifest must be a JSON object.")
    signature = manifest.get("signature")
    manifest_sha = manifest.get("manifest_sha256")
    key_id = manifest.get("key_id")
    if (
        manifest.get("schema") != _SCHEMA
        or manifest.get("signature_algorithm") != "HMAC-SHA256"
        or key_id != configured_key_id
        or not isinstance(signature, str)
        or not _SHA256.fullmatch(signature)
        or not isinstance(manifest_sha, str)
        or not _SHA256.fullmatch(manifest_sha)
    ):
        raise CorpusPreparationError("Manifest signature metadata or trusted key ID is invalid.")
    signed = {name: value for name, value in manifest.items() if name != "signature"}
    body = {name: value for name, value in signed.items() if name != "manifest_sha256"}
    if _digest(body) != manifest_sha:
        raise CorpusPreparationError("Manifest fingerprint mismatch.")
    expected_signature = hmac.new(key, _canonical(signed), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected_signature):
        raise CorpusPreparationError("Manifest signature verification failed.")

    preparation = manifest.get("preparation")
    if not isinstance(preparation, dict) or not isinstance(preparation.get("split_ratios"), dict):
        raise CorpusPreparationError("Manifest preparation configuration is invalid.")
    ratios_doc = preparation["split_ratios"]
    seed_value = preparation.get("seed")
    if isinstance(seed_value, bool) or not isinstance(seed_value, int):
        raise CorpusPreparationError("Manifest seed must be a non-negative integer.")
    ratios = _validate_split_config(
        seed_value,
        ratios_doc.get("train"),
        ratios_doc.get("validation"),
        ratios_doc.get("test"),
    )
    current = _prepare_payload(
        ingestion_id, candidate_root=candidate_root,
        seed=seed_value, ratios=ratios,
    )
    payload_body = {name: value for name, value in body.items() if name not in {"key_id", "signature_algorithm"}}
    if _canonical(current) != _canonical(payload_body):
        raise CorpusPreparationError("Manifest is stale or no longer matches current evidence.")
    return {
        "status": "SIGNED_CORPUS_MANIFEST_VERIFIED",
        "manifest_sha256": manifest_sha,
        "record_count": current["record_count"],
        "training_authorized": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "supervised_finetuning_authorized": False,
        "training_started": False,
    }
