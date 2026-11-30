from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/corpus_pilots/common_voice_en_cc0_f14632113254"
CANDIDATE = DATA / "full_candidate.jsonl"
LICENSE = DATA / "source_LICENSE.txt"
INVESTIGATION = DATA / "provenance_investigation"
EVIDENCE = INVESTIGATION / "upstream_evidence"
REPORT = INVESTIGATION / "automated_screening_report.json"
DOC = ROOT / "docs/COMMON_VOICE_ENGLISH_CANDIDATE_AUDIT.md"

EXPECTED_LICENSE_BLOB = "4594fb738451be2147f68c09954732d7a306727e"
EXPECTED_REVISION = "f14632113254ae3d562e0464f0e23721a273ba36"
EXPECTED_COUNT = 58652
EXPECTED_REVIEWED = 50

EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)


def fail(message: str) -> None:
    raise SystemExit(f"FAIL: {message}")


def git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def main() -> None:
    for required in (CANDIDATE, LICENSE, INVESTIGATION):
        if not required.exists():
            fail(f"Required input missing: {required}")

    if REPORT.exists() or DOC.exists():
        fail("Refusing to overwrite an existing screening report or audit document.")

    license_bytes = LICENSE.read_bytes()
    license_text = license_bytes.decode("utf-8", errors="replace")
    license_blob = git_blob_sha1(license_bytes)
    license_declared_cc0 = (
        "CC0 1.0" in license_text
        or "CC0 1.0 Universal" in license_text
    )
    license_hash_matches = license_blob == EXPECTED_LICENSE_BLOB

    evidence_files = [
        "common_voice_readme_pinned.md",
        "common_voice_bulk_guidelines_pinned.md",
        "sentence_collector_archived_readme.md",
        "sentence_guidelines.html",
    ]
    evidence_status = {
        name: (EVIDENCE / name).is_file()
        for name in evidence_files
    }

    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = {}
    seen_text: set[str] = set()
    seen_hashes: set[str] = set()
    seen_lines: set[int] = set()
    schema_fields: Counter[str] = Counter()
    record_count = 0
    hash_mismatches = 0
    revision_mismatches = 0
    line_number_invalid = 0
    authorization_violations = 0
    text_duplicates = 0
    hash_duplicates = 0

    def flag(name: str, record_index: int, record: dict[str, Any]) -> None:
        counts[name] += 1
        if len(examples.setdefault(name, [])) < 5:
            examples[name].append({
                "candidate_record": record_index,
                "source_line": record.get("source_line"),
                "text_preview": str(record.get("text", ""))[:180],
            })

    with CANDIDATE.open("r", encoding="utf-8") as stream:
        for record_index, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"Invalid JSON at candidate line {record_index}: {exc}")

            if not isinstance(record, dict):
                fail(f"Record {record_index} is not a JSON object.")

            record_count += 1
            schema_fields.update(record.keys())
            text = record.get("text")

            if not isinstance(text, str) or not text.strip():
                flag("missing_or_blank_text", record_index, record)
                continue

            normalized = " ".join(text.split()).casefold()
            if normalized in seen_text:
                text_duplicates += 1
                flag("duplicate_normalized_text", record_index, record)
            seen_text.add(normalized)

            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if record.get("record_sha256") != digest:
                hash_mismatches += 1
                flag("record_hash_mismatch", record_index, record)

            stored_hash = record.get("record_sha256")
            if isinstance(stored_hash, str):
                if stored_hash in seen_hashes:
                    hash_duplicates += 1
                    flag("duplicate_record_hash", record_index, record)
                seen_hashes.add(stored_hash)

            if record.get("source_revision") != EXPECTED_REVISION:
                revision_mismatches += 1
                flag("source_revision_mismatch", record_index, record)

            source_line = record.get("source_line")
            if (
                not isinstance(source_line, int)
                or source_line < 1
                or source_line > 61514
                or source_line in seen_lines
            ):
                line_number_invalid += 1
                flag("invalid_or_duplicate_source_line", record_index, record)
            elif isinstance(source_line, int):
                seen_lines.add(source_line)

            if (
                record.get("tokenizer_training_authorized") is not False
                or record.get("pretraining_authorized") is not False
            ):
                authorization_violations += 1
                flag("authorization_flag_not_false", record_index, record)

            if len(text) < 20 or len(text) > 500:
                flag("length_outside_pilot_filter", record_index, record)

            if len(WORD_RE.findall(text)) >= 15:
                flag("word_count_at_or_above_pilot_limit", record_index, record)

            if CONTROL_RE.search(text):
                flag("control_characters", record_index, record)

            if EMAIL_RE.search(text):
                flag("email_pattern", record_index, record)

            if URL_RE.search(text):
                flag("url_pattern", record_index, record)

            if PHONE_RE.search(text):
                flag("possible_phone_pattern", record_index, record)

            if record.get("content_suitability_review") == "human_approved_sample":
                counts["human_content_suitability_approved"] += 1
            elif record.get("content_suitability_review") == "pending_human_review":
                counts["content_suitability_pending"] += 1
            else:
                flag("unexpected_content_review_status", record_index, record)

            if record.get("privacy_review") != "pending":
                flag("privacy_status_not_pending", record_index, record)
            if record.get("rights_review") != "source_level_review_pending":
                flag("rights_status_not_pending", record_index, record)

    if record_count != EXPECTED_COUNT:
        fail(f"Expected {EXPECTED_COUNT} records; found {record_count}.")
    if counts["human_content_suitability_approved"] != EXPECTED_REVIEWED:
        fail("The expected 50 previously reviewed sample records were not preserved.")
    if counts["content_suitability_pending"] != EXPECTED_COUNT - EXPECTED_REVIEWED:
        fail("Unexpected pending-review count.")
    if not license_declared_cc0:
        fail("Preserved license file does not contain the expected CC0 declaration.")
    if not license_hash_matches:
        fail("Preserved license Git blob hash does not match the pinned source.")
    if authorization_violations:
        fail("At least one record has a training authorization flag set to true.")

    findings = {
        "candidate_records": record_count,
        "unique_normalized_texts": len(seen_text),
        "unique_record_hashes": len(seen_hashes),
        "duplicate_normalized_text_records": text_duplicates,
        "duplicate_hash_records": hash_duplicates,
        "record_hash_mismatches": hash_mismatches,
        "source_revision_mismatches": revision_mismatches,
        "invalid_or_duplicate_source_lines": line_number_invalid,
        "authorization_flag_violations": authorization_violations,
        "human_content_suitability_approved": counts["human_content_suitability_approved"],
        "content_suitability_pending": counts["content_suitability_pending"],
        "screening_flags": dict(counts),
        "flag_examples": examples,
    }

    report: dict[str, Any] = {
        "schema": "aviy-common-voice-automated-screening-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_revision": EXPECTED_REVISION,
        "source_file": "server/data/en/sentence-collector.txt",
        "license": {
            "declaration_found": license_declared_cc0,
            "preserved_license_git_blob_sha1": license_blob,
            "expected_git_blob_sha1": EXPECTED_LICENSE_BLOB,
            "pinned_blob_hash_matches": license_hash_matches,
        },
        "upstream_evidence_files_present": evidence_status,
        "automated_findings": findings,
        "limitations": [
            "Pattern screening is not a privacy clearance or guarantee that personal data is absent.",
            "A zero-match pattern result does not prove that records contain no personal information.",
            "The candidate contains no per-record citation, author, or originating URL.",
            "A repository-level CC0 declaration does not independently establish rights to every underlying sentence.",
            "The 50 human-reviewed records have content-suitability approval only.",
            "The remaining records have not received individual human content review.",
            "This speech-oriented sentence collection is supplementary and is not a general-purpose pretraining corpus.",
        ],
        "governance": {
            "candidate_status": "QUARANTINED_PENDING_SOURCE_AND_RECORD_REVIEW",
            "source_approved": False,
            "privacy_cleared": False,
            "corpus_training_authorized": False,
            "corpus_tokenizer_training_authorized": False,
            "tokenizer_production_training_authorized": False,
            "training_pretraining_authorized": False,
        },
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    f = findings
    doc = f"""# Common Voice English Candidate: Automated Audit

**Audit date:** {report["created_at"]}
**Pinned revision:** `{EXPECTED_REVISION}`
**Candidate:** `data/corpus_pilots/common_voice_en_cc0_f14632113254/full_candidate.jsonl`

## Result

The automated screening completed against all **{record_count:,}** candidate records.

| Measure | Result |
|---|---:|
| Candidate records | {record_count:,} |
| Previously human-reviewed for content suitability | {f["human_content_suitability_approved"]:,} |
| Remaining records not individually reviewed | {f["content_suitability_pending"]:,} |
| Unique normalized text values | {f["unique_normalized_texts"]:,} |
| Duplicate normalized text records | {text_duplicates:,} |
| Record hash mismatches | {hash_mismatches:,} |
| Source revision mismatches | {revision_mismatches:,} |
| Invalid or duplicate source line references | {line_number_invalid:,} |
| Authorization flag violations | {authorization_violations:,} |

## Pattern-screening findings

The audit checks record hashes, source revision and line references, review-state metadata, control characters, and simple email, URL, and phone-number patterns.

Detailed counters and up to five examples for each finding are retained in the local machine-readable report:

`data/corpus_pilots/common_voice_en_cc0_f14632113254/provenance_investigation/automated_screening_report.json`

These patterns are triage signals only. They do not establish that records are safe, appropriate, or free of personal information.

## License and provenance

The preserved upstream license file contains a CC0 1.0 declaration: **{license_declared_cc0}**.

Its Git blob hash matches the pinned source license blob: **{license_hash_matches}**.

The pinned upstream documentation files present locally are recorded in the machine-readable report.

The candidate records identify a source repository, revision, filename, line number, and text hash. They do not contain individual citations, authors, or originating URLs. Therefore, the origin and rights of every underlying sentence have not been established.

A repository license declaration is not, by itself, proof that every underlying sentence is cleared for worldwide AI training.

## Review decision and limitations

- The 50 previously reviewed records retain content-suitability approval only.
- The other {f["content_suitability_pending"]:,} records remain unreviewed individually, as requested.
- No additional human review was performed.
- Automated screening does not substitute for individual review, source provenance, or privacy clearance.
- This sentence collection is speech-oriented and supplementary, not a general-purpose pretraining corpus.

## Governance

**Status: `QUARANTINED_PENDING_SOURCE_AND_RECORD_REVIEW`**

The source is not approved. Privacy clearance has not been established. The following authorization flags remain false:

- `corpus_training_authorized`
- `corpus_tokenizer_training_authorized`
- `tokenizer.production_training_authorized`
- `training.pretraining_authorized`

No tokenizer training or Base pretraining is authorized by this audit.

## Reproducibility

Reusable audit implementation: `scripts/audit_common_voice_candidate.py`

Local detailed output: `data/corpus_pilots/common_voice_en_cc0_f14632113254/provenance_investigation/automated_screening_report.json`
"""
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(doc, encoding="utf-8")

    print("\n=== AUTOMATED COMMON VOICE SCREENING ===")
    print(json.dumps(findings, indent=2))
    print("\n=== LICENSE CHECK ===")
    print(f"CC0 declaration found: {license_declared_cc0}")
    print(f"Pinned license blob matches: {license_hash_matches}")
    print("\n=== UPSTREAM EVIDENCE ===")
    print(json.dumps(evidence_status, indent=2))
    print("\n=== GOVERNANCE ===")
    print("QUARANTINED_PENDING_SOURCE_AND_RECORD_REVIEW")
    print("All tokenizer and pretraining authorization flags remain FALSE.")
    print(f"\nDetailed report: {REPORT}")
    print(f"Governance document: {DOC}")


if __name__ == "__main__":
    main()
