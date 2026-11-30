from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path.cwd()
SAMPLE = ROOT / "data/corpus_pilots/fineweb_sw_inspection_20261126/fineweb_english.jsonl"
MANIFEST = ROOT / "data/corpus_pilots/fineweb_sw_inspection_20261126/inspection_manifest.json"
METADATA_AUDIT = (
    ROOT
    / "data/corpus_pilots/fineweb_sw_inspection_20261126/"
    / "metadata_integrity_audit_20261127_verified/metadata_integrity_audit.json"
)
PRODUCTION_REGISTRY = ROOT / "data/aviy_corpus/manifests/source_registry.json"
CANDIDATE_REGISTER = ROOT / "data/aviy_corpus/manifests/source_review_register.json"
REPORT_DIR = ROOT / "reports/fineweb_english_source_eligibility_20261127"

EXPECTED_SHA256 = (
    "620916fd42bf84472ecd7e07c0a913ffb0348c7e5e924f7fd4b58b4db0c9de2c"
)
EXPECTED_SOURCE_ID = "HuggingFaceFW/fineweb"
EXPECTED_REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def valid_http_uri(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value)
        return (
            parsed.scheme in {"http", "https"}
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and parsed.port != 0
        )
    except ValueError:
        return False


def main() -> int:
    required_paths = [SAMPLE, MANIFEST, PRODUCTION_REGISTRY]
    missing = [str(path.relative_to(ROOT)) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required review inputs missing: " + ", ".join(missing))

    sample_bytes = SAMPLE.read_bytes()
    sample_sha256 = hashlib.sha256(sample_bytes).hexdigest()
    registry = read_json(PRODUCTION_REGISTRY)

    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(sample_bytes.splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise TypeError(f"Sample line {line_number} is not a JSON object.")
        records.append(value)

    source_uris = [record.get("source_uri") for record in records]
    source_ids = [record.get("source_id") for record in records]
    revisions = [record.get("dataset_revision") for record in records]
    hosts: set[str] = set()
    for uri in source_uris:
        if isinstance(uri, str) and valid_http_uri(uri):
            hostname = urlsplit(uri).hostname
            if hostname is not None:
                hosts.add(hostname)

    registry_sources = registry.get("sources", []) if isinstance(registry, dict) else None
    registry_is_empty = isinstance(registry_sources, list) and not registry_sources

    candidate_register_exists = CANDIDATE_REGISTER.is_file()
    candidate_register_mentions_source = False
    if candidate_register_exists:
        candidate_text = CANDIDATE_REGISTER.read_text(encoding="utf-8").casefold()
        candidate_register_mentions_source = (
            EXPECTED_SOURCE_ID.casefold() in candidate_text
        )

    checks = {
        "sample_sha256_matches_manifested_inspection_artifact": (
            sample_sha256 == EXPECTED_SHA256
        ),
        "exactly_50_records": len(records) == 50,
        "all_source_uris_valid_http_or_https": (
            len(source_uris) == 50
            and all(valid_http_uri(uri) for uri in source_uris)
        ),
        "all_source_ids_match_fineweb": (
            len(source_ids) == 50
            and all(value == EXPECTED_SOURCE_ID for value in source_ids)
        ),
        "all_revisions_match_pinned_revision": (
            len(revisions) == 50
            and all(value == EXPECTED_REVISION for value in revisions)
        ),
        "all_records_marked_inspection_only": all(
            record.get("inspection_only") is True for record in records
        ),
        "no_record_marked_training_approved": all(
            record.get("approved_for_training") is False for record in records
        ),
        "production_source_registry_empty": registry_is_empty,
        "candidate_register_exists": candidate_register_exists,
        "candidate_register_mentions_fineweb": candidate_register_mentions_source,
        "previous_metadata_integrity_report_exists": METADATA_AUDIT.is_file(),
    }

    blockers = [
        {
            "area": "Publisher dataset license",
            "finding": (
                "The FineWeb dataset card declares ODC-By 1.0. This is evidence "
                "of the publisher's dataset-level license statement, not proof "
                "that every underlying webpage or third-party work is licensed "
                "for every intended use."
            ),
            "status": "publisher_declaration_found_underlying_scope_unresolved",
        },
        {
            "area": "Common Crawl terms",
            "finding": (
                "Common Crawl terms state that crawled content may be subject "
                "to separate terms from content owners and require users to "
                "respect third-party rights. The terms also place responsibility "
                "for evaluating content lawfulness on the user."
            ),
            "status": "review_required",
        },
        {
            "area": "Underlying webpage rights",
            "finding": (
                "The inspection sample contains source URLs, but this review "
                "does not establish the copyright, license, permissions, or "
                "terms applicable to each originating webpage."
            ),
            "status": "unresolved",
        },
        {
            "area": "Attribution and notices",
            "finding": (
                "ODC-By requires attribution. Aviy must preserve the applicable "
                "dataset attribution and license notice and determine how "
                "attribution, provenance, and any source-specific notices can "
                "be retained in downstream records and distributions."
            ),
            "status": "implementation_and_legal_review_required",
        },
        {
            "area": "Privacy and personal information",
            "finding": (
                "Automated inspection and URL presence do not establish privacy "
                "clearance. Record-level privacy review, applicable removal "
                "procedures, and safeguards remain separate requirements."
            ),
            "status": "unresolved",
        },
        {
            "area": "Immutable provenance",
            "finding": (
                "The pilot pins a dataset revision and sample hash. Before "
                "eligibility, retain the exact source revision, configuration, "
                "split, retrieval details, source URL provenance, processing "
                "history, and evidence version."
            ),
            "status": "partially_documented_further_review_required",
        },
        {
            "area": "Legal review",
            "finding": (
                "This is a technical and documentary review, not legal advice "
                "or a legal determination that the dataset is safe to use."
            ),
            "status": "not_completed",
        },
    ]

    all_technical_checks_pass = all(checks.values())

    result = {
        "project": "Aviy",
        "review": "FineWeb English source eligibility",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "purpose": "Read-only source-level eligibility review",
        "decision": "HOLD_NOT_APPROVED",
        "source": {
            "repository": EXPECTED_SOURCE_ID,
            "revision": EXPECTED_REVISION,
            "configuration": "sample-10BT",
            "split": "train",
            "publisher_declared_license": "ODC-By 1.0",
            "sample_path": str(SAMPLE.relative_to(ROOT)),
            "sample_records": len(records),
            "sample_sha256": sample_sha256,
            "valid_source_uri_count": sum(
                valid_http_uri(uri) for uri in source_uris
            ),
            "distinct_source_host_count": len(hosts),
            "source_hostnames": sorted(hosts),
        },
        "local_governance_evidence": {
            "production_registry_path": str(PRODUCTION_REGISTRY.relative_to(ROOT)),
            "production_registry_empty": registry_is_empty,
            "candidate_register_path": str(CANDIDATE_REGISTER.relative_to(ROOT)),
            "candidate_register_exists": candidate_register_exists,
            "candidate_register_mentions_fineweb": candidate_register_mentions_source,
            "prior_metadata_integrity_report_exists": METADATA_AUDIT.is_file(),
        },
        "technical_integrity_checks": checks,
        "all_technical_integrity_checks_pass": all_technical_checks_pass,
        "eligibility_blockers": blockers,
        "authorization": {
            "source_approved": False,
            "records_approved": False,
            "tokenizer_training_authorized": False,
            "pretraining_authorized": False,
            "training_started": False,
            "test_split_used": False,
            "production_registry_modified": False,
        },
        "external_evidence": [
            {
                "title": "Hugging Face FineWeb dataset card",
                "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb",
                "relevance": (
                    "Publisher description, source origin, processing summary, "
                    "dataset license declaration and configuration metadata."
                ),
            },
            {
                "title": "Common Crawl Terms of Use",
                "url": "https://www.commoncrawl.org/terms-of-use",
                "relevance": (
                    "Crawled content may be subject to separate content-owner "
                    "terms and third-party rights."
                ),
            },
            {
                "title": "Open Data Commons Attribution License 1.0",
                "url": "https://opendatacommons.org/licenses/by/1.0/",
                "relevance": (
                    "License text and attribution requirements for the "
                    "publisher-declared database license."
                ),
            },
        ],
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / "fineweb_english_source_eligibility.json"
    markdown_path = REPORT_DIR / "fineweb_english_source_eligibility.md"

    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# FineWeb English Source Eligibility Review",
        "",
        f"- Review date (UTC): {result['created_at_utc']}",
        "- Decision: **HOLD — NOT APPROVED**",
        "- Purpose: read-only source-level eligibility review",
        "",
        "## Pinned source and inspection sample",
        "",
        f"- Repository: `{EXPECTED_SOURCE_ID}`",
        f"- Revision: `{EXPECTED_REVISION}`",
        "- Configuration: `sample-10BT`",
        "- Split: `train`",
        "- Publisher-declared license: ODC-By 1.0",
        f"- Records: {len(records)}",
        f"- Sample SHA-256: `{sample_sha256}`",
        f"- Valid source URIs: {result['source']['valid_source_uri_count']}",
        f"- Distinct source hosts: {len(hosts)}",
        "",
        "## Technical integrity checks",
        "",
    ]

    for name, passed in checks.items():
        lines.append(f"- [{'x' if passed else ' '}] {name}")

    lines.extend(
        [
            "",
            "## Source eligibility findings",
            "",
        ]
    )

    for blocker in blockers:
        lines.extend(
            [
                f"### {blocker['area']}",
                "",
                blocker["finding"],
                "",
                f"Status: `{blocker['status']}`",
                "",
            ]
        )

    lines.extend(
        [
            "## External evidence",
            "",
            "- [FineWeb dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb)",
            "- [Common Crawl Terms of Use](https://www.commoncrawl.org/terms-of-use)",
            "- [ODC-By 1.0 license](https://opendatacommons.org/licenses/by/1.0/)",
            "",
            "## Authorization state",
            "",
            "- Source approval: **false**",
            "- Record approval: **false**",
            "- Tokenizer training authorization: **false**",
            "- Pretraining authorization: **false**",
            "- Training started: **false**",
            "- Test split used: **false**",
            "- Production source registry modified: **false**",
            "",
            "## Conclusion",
            "",
            (
                "The inspection sample has verifiable technical metadata, but the "
                "source remains on HOLD. The publisher's ODC-By declaration does "
                "not resolve underlying webpage rights, separate content-owner "
                "terms, privacy, attribution implementation, provenance, or legal "
                "review. No records or source are approved for tokenizer training "
                "or pretraining."
            ),
            "",
        ]
    )

    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    print("Decision:", result["decision"])
    print("Sample records:", len(records))
    print("Sample SHA-256 matches expected:", sample_sha256 == EXPECTED_SHA256)
    print("Valid source URIs:", result["source"]["valid_source_uri_count"])
    print("Distinct source hosts:", len(hosts))
    print("Production registry empty:", registry_is_empty)
    print("Candidate register exists:", candidate_register_exists)
    print("Candidate register mentions FineWeb:", candidate_register_mentions_source)
    print("All technical integrity checks pass:", all_technical_checks_pass)
    print("JSON report:", json_path)
    print("Markdown report:", markdown_path)

    return 0 if all_technical_checks_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
