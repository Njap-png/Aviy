from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data/corpus_pilots/fineweb_sw_inspection_20261126"
OUTPUT = PILOT / "metadata_integrity_audit_20261127_verified"

SOURCES = {
    "fineweb_english": {
        "file": "fineweb_english.jsonl",
        "expected_sha256": "620916fd42bf84472ecd7e07c0a913ffb0348c7e5e924f7fd4b58b4db0c9de2c",
        "expected_language": "en",
    },
    "fineweb2_swahili": {
        "file": "fineweb2_swahili.jsonl",
        "expected_sha256": "1c5b4452b541d967b4a658897ef288d228ab444cc4ed02efbaafd7ebb07d9d50",
        "expected_language": "swh",
    },
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def valid_http_url(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = urlsplit(value.strip())
        if parsed.scheme.lower() not in {"http", "https"}:
            return False
        if not parsed.hostname:
            return False
        if parsed.username is not None or parsed.password is not None:
            return False
        return parsed.port != 0
    except (ValueError, UnicodeError):
        return False


def host_from_url(value: object) -> str | None:
    if not valid_http_url(value):
        return None
    return (urlsplit(str(value).strip()).hostname or "").lower()


def run_self_checks() -> None:
    assert len(sha256_text("aviy")) == 64
    assert valid_http_url("https://example.org/page")
    assert valid_http_url("http://example.org")
    assert not valid_http_url("")
    assert not valid_http_url("javascript:alert(1)")
    assert not valid_http_url("https:///missing-host")
    assert not valid_http_url("https://user:pass@example.org/")
    assert host_from_url("https://Example.org/page") == "example.org"


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(
                    f"{path.name}: line {line_number} is not a JSON object"
                )
            records.append(value)
    return records


def audit_source(source_id: str, config: dict) -> dict:
    path = PILOT / config["file"]
    raw_bytes = path.read_bytes()
    actual_file_hash = sha256_bytes(raw_bytes)

    if actual_file_hash != config["expected_sha256"]:
        raise ValueError(
            f"{config['file']}: SHA-256 differs from the previously verified "
            "inspection sample. No report was written."
        )

    records = load_jsonl(path)
    if len(records) != 50:
        raise ValueError(
            f"{config['file']}: expected 50 records, found {len(records)}"
        )

    language_counts = Counter()
    script_counts = Counter()
    host_counts = Counter()
    record_results = []

    counts = Counter()
    for number, record in enumerate(records, 1):
        text = record.get("text")
        if not isinstance(text, str):
            counts["invalid_text_type"] += 1
            text = ""

        uri = record.get("source_uri")
        host = host_from_url(uri)
        uri_valid = valid_http_url(uri)

        source_id_present = (
            isinstance(record.get("source_id"), str)
            and bool(record["source_id"].strip())
        )
        language = record.get("language")
        script = record.get("language_script")

        language_counts[str(language or "missing")] += 1
        script_counts[str(script or "missing")] += 1

        if uri_valid:
            counts["source_uri_valid"] += 1
            host_counts[host or "unknown"] += 1
        else:
            counts["source_uri_invalid_or_missing"] += 1

        if source_id_present:
            counts["source_id_present"] += 1
        else:
            counts["source_id_missing"] += 1

        if record.get("inspection_only") is True:
            counts["inspection_only_true"] += 1
        else:
            counts["inspection_only_not_true"] += 1

        if record.get("approved_for_training") is False:
            counts["approved_for_training_false"] += 1
        else:
            counts["approved_for_training_not_false"] += 1

        if language == config["expected_language"]:
            counts["expected_language_match"] += 1
        else:
            counts["expected_language_mismatch"] += 1

        record_results.append({
            "record_number": number,
            "text_sha256": sha256_text(text),
            "source_uri_present": isinstance(uri, str) and bool(uri.strip()),
            "source_uri_valid_http": uri_valid,
            "source_host": host,
            "source_id_present": source_id_present,
            "language_matches_expected": language == config["expected_language"],
            "inspection_only": record.get("inspection_only") is True,
            "approved_for_training_false": (
                record.get("approved_for_training") is False
            ),
        })

    return {
        "source_id": source_id,
        "input_file": config["file"],
        "input_file_sha256": actual_file_hash,
        "record_count": len(records),
        "expected_language": config["expected_language"],
        "counts": dict(counts),
        "language_counts": dict(language_counts),
        "script_counts": dict(script_counts),
        "source_host_counts": dict(host_counts.most_common()),
        "records": record_results,
    }


def main() -> None:
    run_self_checks()

    manifest_path = PILOT / "inspection_manifest.json"
    manifest_hash = sha256_bytes(manifest_path.read_bytes())

    results = [
        audit_source(source_id, config)
        for source_id, config in SOURCES.items()
    ]

    total_records = sum(item["record_count"] for item in results)
    if total_records != 100:
        raise ValueError(f"Expected 100 total records, found {total_records}")

    # These are inspection-only samples. Any unexpected authorization state
    # is reported, but this tool never grants authorization.
    unexpected_authorization = sum(
        item["counts"].get("approved_for_training_not_false", 0)
        for item in results
    )
    if unexpected_authorization:
        raise ValueError(
            "Unexpected training-approval field detected; refusing to write "
            "the report pending manual review."
        )

    report = {
        "project": "Aviy",
        "created_utc": datetime.now(UTC).isoformat(),
        "purpose": (
            "Reproducible metadata-integrity audit of existing inspection "
            "samples; not a training corpus approval."
        ),
        "input_manifest": "inspection_manifest.json",
        "input_manifest_sha256": manifest_hash,
        "record_level_source_text_included": False,
        "source_uri_values_included": False,
        "total_records": total_records,
        "training_approved": False,
        "tokenizer_training_approved": False,
        "pretraining_authorized": False,
        "test_split_used": False,
        "legal_rights_cleared": False,
        "human_record_approval_granted": False,
        "sources": results,
        "limitations": [
            ("URL validation checks syntax only; it does not establish ownership, "
             "license, permission, or continued availability."),
            "A populated source URI does not establish rights to the linked page.",
            ("Language metadata is checked against the expected label, not "
             "independently human-verified."),
            ("Text hashes establish reproducibility for this audit input; they "
             "do not establish content quality or legal eligibility."),
            "This report does not approve or reject any record for training.",
            "No training, tokenizer training, or test-split use is authorized.",
        ],
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)
    json_path = OUTPUT / "metadata_integrity_audit.json"
    md_path = OUTPUT / "metadata_integrity_audit.md"

    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Aviy Pilot Metadata Integrity Audit",
        "",
        f"- Created (UTC): {report['created_utc']}",
        f"- Total records: {total_records}",
        f"- Manifest SHA-256: `{manifest_hash}`",
        "- Training approved: **false**",
        "- Tokenizer training approved: **false**",
        "- Pretraining authorized: **false**",
        "- Test split used: **false**",
        "",
        "## Source summaries",
        "",
    ]

    for item in results:
        counts = item["counts"]
        lines.extend([
            f"### {item['source_id']}",
            "",
            f"- Input: `{item['input_file']}`",
            f"- Records: {item['record_count']}",
            f"- Input SHA-256: `{item['input_file_sha256']}`",
            (f"- Valid HTTP(S) source URIs: "
             f"{counts.get('source_uri_valid', 0)}"),
            (f"- Missing or invalid source URIs: "
             f"{counts.get('source_uri_invalid_or_missing', 0)}"),
            f"- Source IDs present: {counts.get('source_id_present', 0)}",
            (f"- Expected-language matches: "
             f"{counts.get('expected_language_match', 0)}"),
            f"- Inspection-only true: {counts.get('inspection_only_true', 0)}",
            (f"- Training approval explicitly false: "
             f"{counts.get('approved_for_training_false', 0)}"),
            "",
            "Source host counts:",
            "",
        ])
        if item["source_host_counts"]:
            lines.extend(
                f"- `{host}`: {count}"
                for host, count in item["source_host_counts"].items()
            )
        else:
            lines.append("- None recorded")
        lines.append("")

    lines.extend([
        "## Limitations",
        "",
        *[f"- {value}" for value in report["limitations"]],
        "",
        "## Per-record integrity details",
        "",
        ("Per-record SHA-256 values and metadata-presence indicators are in "
         "`metadata_integrity_audit.json`. Source URL values and source text "
         "are deliberately excluded."),
        "",
    ])

    md_path.write_text("\n".join(lines), encoding="utf-8")

    # Re-read generated JSON and validate the safety contract.
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["total_records"] == 100
    assert saved["training_approved"] is False
    assert saved["tokenizer_training_approved"] is False
    assert saved["pretraining_authorized"] is False
    assert saved["test_split_used"] is False
    assert all(
        source["record_count"] == 50
        for source in saved["sources"]
    )
    assert json_path.is_file() and md_path.is_file()

    print("=== BATCH 7: METADATA INTEGRITY AUDIT ===")
    print("Built-in validation checks: PASS")
    print("Original sample SHA-256 checks: PASS")
    print("Total records audited:", total_records)

    for item in results:
        counts = item["counts"]
        print(f"\n{item['source_id']}:")
        print("  Records:", item["record_count"])
        print("  Valid source URIs:", counts.get("source_uri_valid", 0))
        print("  Missing/invalid source URIs:",
              counts.get("source_uri_invalid_or_missing", 0))
        print("  Source IDs present:", counts.get("source_id_present", 0))
        print("  Expected language matches:",
              counts.get("expected_language_match", 0))
        print("  Inspection-only true:", counts.get("inspection_only_true", 0))
        print("  Training approval explicitly false:",
              counts.get("approved_for_training_false", 0))
        print("  Distinct source hosts:", len(item["source_host_counts"]))

    print("\nGenerated files:")
    print(json_path.relative_to(ROOT))
    print(md_path.relative_to(ROOT))
    print("\nSafety:")
    print("  Training approved: false")
    print("  Tokenizer training approved: false")
    print("  Pretraining authorized: false")
    print("  Test split used: false")
    print("  Original samples and historical audit preserved.")
    print("  No protected files accessed.")
    print("  No Git staging, commit, or push performed.")


if __name__ == "__main__":
    main()
