from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "data/corpus_pilots/common_voice_en_cc0_f14632113254/full_candidate.jsonl"
OUTPUT = ROOT / "data/corpus_pilots/common_voice_en_cc0_f14632113254/provenance_investigation"
MANIFEST = OUTPUT / "record_integrity_exclusion_manifest.json"
REPORT = OUTPUT / "record_integrity_screening_report.json"
EXPECTED_REVISION = "f14632113254ae3d562e0464f0e23721a273ba36"


def strings(value: object, path: str = "$") -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, Mapping):
        for key, child in value.items():
            yield from strings(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from strings(child, f"{path}[{index}]")


def find_source_line(value: object) -> int | None:
    if isinstance(value, Mapping):
        for key in ("source_line", "source_line_number", "line_number", "line"):
            candidate = value.get(key)
            if isinstance(candidate, int) and not isinstance(candidate, bool):
                return candidate
        for child in value.values():
            result = find_source_line(child)
            if result is not None:
                return result
    elif isinstance(value, list):
        for child in value:
            result = find_source_line(child)
            if result is not None:
                return result
    return None


def find_revision(value: object) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in ("source_revision", "revision", "commit"):
                if isinstance(child, str):
                    found.add(child)
            found.update(find_revision(child))
    elif isinstance(value, list):
        for child in value:
            found.update(find_revision(child))
    return found


def main() -> int:
    if not CANDIDATE.is_file():
        raise SystemExit(f"Candidate not found: {CANDIDATE}")

    total = 0
    malformed: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []
    revision_mismatches = 0
    record_review_counts: dict[str, int] = {}

    with CANDIDATE.open("rb") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                continue
            total += 1
            digest = hashlib.sha256(raw_line.rstrip(b"\r\n")).hexdigest()
            try:
                record = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                malformed.append({
                    "candidate_record": total,
                    "physical_line": line_number,
                    "error": str(exc),
                    "sha256": digest,
                })
                continue

            revisions = find_revision(record)
            if revisions and revisions != {EXPECTED_REVISION}:
                revision_mismatches += 1

            if isinstance(record, Mapping):
                status = record.get("review_status", record.get("review", "unspecified"))
                status_text = str(status)
                record_review_counts[status_text] = record_review_counts.get(status_text, 0) + 1

            control_findings: list[dict[str, str]] = []
            for field_path, text_value in strings(record):
                for offset, character in enumerate(text_value):
                    codepoint = ord(character)
                    if codepoint < 32 and character not in ("\t", "\n", "\r"):
                        control_findings.append({
                            "field": field_path,
                            "character_offset": str(offset),
                            "codepoint": f"U+{codepoint:04X}",
                        })

            if control_findings:
                flagged.append({
                    "candidate_record": total,
                    "source_line": find_source_line(record),
                    "sha256_raw_jsonl_record": digest,
                    "findings": control_findings,
                    "disposition": "EXCLUDE_FROM_DOWNSTREAM_DERIVATIVES_PENDING_REVIEW",
                    "training_eligible": False,
                })

    if total == 0:
        raise SystemExit("Candidate contains no records.")
    if malformed:
        raise SystemExit(
            f"Found {len(malformed)} malformed JSONL records; outputs not authorized."
        )

    timestamp = datetime.now(UTC).isoformat()
    manifest = {
        "schema": "aviy-record-integrity-exclusion-manifest-v1",
        "created_at_utc": timestamp,
        "source_revision": EXPECTED_REVISION,
        "candidate": str(CANDIDATE.relative_to(ROOT)),
        "candidate_record_count": total,
        "flagged_record_count": len(flagged),
        "records": flagged,
        "important": (
            "This sidecar does not alter the candidate. Flagged records are excluded "
            "from downstream derivatives; this is not a rights, privacy, or content "
            "approval decision."
        ),
    }
    report = {
        "schema": "aviy-record-integrity-screening-report-v1",
        "created_at_utc": timestamp,
        "source_revision_expected": EXPECTED_REVISION,
        "candidate_record_count": total,
        "malformed_jsonl_records": len(malformed),
        "revision_mismatch_records": revision_mismatches,
        "control_character_records": len(flagged),
        "control_character_findings": sum(len(item["findings"]) for item in flagged),
        "review_status_counts": record_review_counts,
        "malformed_records": malformed,
        "authorization": {
            "source_approved": False,
            "privacy_cleared": False,
            "worldwide_rights_cleared": False,
            "tokenizer_training_authorized": False,
            "pretraining_authorized": False,
            "sft_authorized": False,
        },
        "corpus_disposition": "QUARANTINED_PENDING_SOURCE_AND_RECORD_REVIEW",
        "candidate_modified": False,
        "limitations": [
            "Text integrity screening is not legal rights clearance.",
            "No per-record origin URL, author, or rights evidence is inferred.",
            "Unreviewed records are not promoted to human-approved status.",
            "Control-character findings are isolated in a sidecar manifest only.",
        ],
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Candidate records: {total}")
    print(f"Malformed records: {len(malformed)}")
    print(f"Revision mismatches: {revision_mismatches}")
    print(f"Records with control characters: {len(flagged)}")
    print(f"Control-character findings: {sum(len(item['findings']) for item in flagged)}")
    print(f"Manifest: {MANIFEST}")
    print(f"Report: {REPORT}")
    print("Candidate unchanged; all authorization flags remain false.")

    if malformed or revision_mismatches:
        raise SystemExit("Integrity screening found blocking structural inconsistencies.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
