from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DATASET = "PleIAs/common_corpus"
HUB_API = "https://huggingface.co/api/datasets"
VIEWER_API = "https://datasets-server.huggingface.co"
SAMPLE_WINDOWS = 10
WINDOW_SIZE = 100

EMAIL_RE = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE
)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")


def get_json(url: str) -> dict[str, Any]:
    request = Request(
        url,
        headers={"User-Agent": "Aviy-Corpus-Audit/1.0"},
    )
    try:
        with urlopen(request, timeout=90) as response:
            value = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"HTTP {exc.code} from {url}\nResponse body: {body[:4000]}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"Network error for {url}: {exc}") from exc

    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object from {url}.")
    return value


def get_text(url: str) -> str:
    request = Request(
        url,
        headers={"User-Agent": "Aviy-Corpus-Audit/1.0"},
    )
    try:
        with urlopen(request, timeout=90) as response:
            return response.read().decode("utf-8")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"HTTP {exc.code} retrieving README: {body[:2000]}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"Network error retrieving README: {exc}") from exc


def current_revision() -> str:
    url = f"{HUB_API}/{DATASET}/revision/main"
    result = get_json(url)
    sha = result.get("sha")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError("Hugging Face did not return a valid 40-character revision SHA.")
    return sha


def get_splits() -> list[dict[str, Any]]:
    url = f"{VIEWER_API}/splits?{urlencode({'dataset': DATASET})}"
    result = get_json(url)
    splits = result.get("splits")
    if not isinstance(splits, list) or not splits:
        raise RuntimeError(
            f"No usable dataset splits returned. Response: "
            f"{json.dumps(result)[:3000]}"
        )

    valid = [item for item in splits if isinstance(item, dict)]
    if not valid:
        raise RuntimeError("The dataset viewer returned malformed split metadata.")

    preferred = next(
        (
            item
            for item in valid
            if item.get("config") == "default" and item.get("split") == "train"
        ),
        None,
    )
    if preferred is not None:
        return [preferred]

    valid.sort(key=lambda item: (str(item.get("config")), str(item.get("split"))))
    return [valid[0]]


def rows_at(config: str, split: str, offset: int, length: int) -> dict[str, Any]:
    parameters = {
        "dataset": DATASET,
        "config": config,
        "split": split,
        "offset": str(offset),
        "length": str(length),
    }
    url = f"{VIEWER_API}/rows?{urlencode(parameters)}"
    return get_json(url)


def normalized_hash(text: str) -> str:
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def main() -> None:
    print("Resolving current Common Corpus revision...")
    revision_before = current_revision()
    print(f"Observed revision before sampling: {revision_before}")

    split_info = get_splits()[0]
    config = split_info.get("config")
    split = split_info.get("split")
    if not isinstance(config, str) or not isinstance(split, str):
        raise TypeError("Selected split is missing config or split names.")

    print(f"Selected config={config!r}, split={split!r}")

    first_page = rows_at(config, split, 0, 1)
    total_rows = first_page.get("num_rows_total")
    if not isinstance(total_rows, int) or total_rows < 1:
        raise RuntimeError(
            "Dataset viewer did not return a positive num_rows_total. "
            f"Response: {json.dumps(first_page)[:3000]}"
        )

    maximum_offset = max(0, total_rows - WINDOW_SIZE)
    offsets = sorted(
        {
            round(index * maximum_offset / (SAMPLE_WINDOWS - 1))
            for index in range(SAMPLE_WINDOWS)
        }
    ) if SAMPLE_WINDOWS > 1 else [0]

    sampled_rows: list[dict[str, Any]] = []
    for offset in offsets:
        page = rows_at(config, split, offset, WINDOW_SIZE)
        entries = page.get("rows")
        if not isinstance(entries, list):
            raise TypeError(f"Invalid row response at offset {offset}.")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("row"), dict):
                raise TypeError("Malformed row returned by dataset viewer.")
            sampled_rows.append(entry)

        print(f"Fetched offset {offset}: {len(entries)} rows")

    revision_after = current_revision()
    revision_stable = revision_before == revision_after

    if not revision_stable:
        raise RuntimeError(
            "The dataset main revision changed during sampling. "
            f"Before={revision_before}; after={revision_after}. "
            "Discard this sample and rerun against a stable revision."
        )

    if not sampled_rows:
        raise RuntimeError("The dataset viewer returned no sample rows.")

    licenses: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    collections: Counter[str] = Counter()
    open_types: Counter[str] = Counter()
    hashes: Counter[str] = Counter()

    missing_identifier = 0
    missing_license = 0
    missing_language = 0
    missing_creator = 0
    missing_text = 0
    email_findings = 0
    url_findings = 0
    phone_findings = 0
    control_character_findings = 0
    english_rows = 0
    text_lengths: list[int] = []
    metadata_records: list[dict[str, Any]] = []

    for entry in sampled_rows:
        row = entry["row"]
        text = row.get("text")
        text_value = text if isinstance(text, str) else ""

        if not text_value:
            missing_text += 1
        else:
            text_lengths.append(len(text_value))
            hashes[normalized_hash(text_value)] += 1
            email_findings += bool(EMAIL_RE.search(text_value))
            url_findings += bool(URL_RE.search(text_value))
            phone_findings += bool(PHONE_RE.search(text_value))
            control_character_findings += any(
                ord(character) < 32 and character not in "\n\r\t"
                for character in text_value
            )

        identifier = row.get("identifier")
        license_value = row.get("license")
        language = row.get("language")
        creator = row.get("creator")
        collection = row.get("collection")
        open_type = row.get("open_type")

        missing_identifier += not bool(identifier)
        missing_license += not bool(license_value)
        missing_language += not bool(language)
        missing_creator += not bool(creator)

        if isinstance(language, str):
            languages[language] += 1
            if language.casefold().startswith("en"):
                english_rows += 1
        if isinstance(license_value, str):
            licenses[license_value] += 1
        if isinstance(collection, str):
            collections[collection] += 1
        if isinstance(open_type, str):
            open_types[open_type] += 1

        metadata_records.append(
            {
                "row_index": entry.get("row_idx"),
                "identifier": identifier,
                "collection": collection,
                "open_type": open_type,
                "license": license_value,
                "date": row.get("date"),
                "title": row.get("title"),
                "creator": creator,
                "language": language,
                "word_count": row.get("word_count"),
                "token_count": row.get("token_count"),
                "text_sha256_normalized": (
                    normalized_hash(text_value) if text_value else None
                ),
                "text_character_count": len(text_value),
                "text_saved": False,
            }
        )

    duplicate_text_groups = sum(count > 1 for count in hashes.values())
    duplicate_extra_rows = sum(count - 1 for count in hashes.values() if count > 1)

    output_dir = (
        ROOT
        / "data"
        / "corpus_pilots"
        / f"common_corpus_candidate_{revision_before[:12]}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    readme_url = (
        f"https://huggingface.co/datasets/{DATASET}/resolve/"
        f"{revision_before}/README.md"
    )
    readme = get_text(readme_url)
    readme_path = output_dir / "README_pinned.md"
    readme_path.write_text(readme, encoding="utf-8")

    sample_path = output_dir / "metadata_sample.jsonl"
    with sample_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in metadata_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    report: dict[str, Any] = {
        "schema": "aviy-common-corpus-candidate-audit-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset": DATASET,
        "dataset_revision_before": revision_before,
        "dataset_revision_after": revision_after,
        "revision_stable_during_sampling": revision_stable,
        "revision_limitation": (
            "The official dataset viewer /rows endpoint does not accept a revision "
            "parameter. The Hub main SHA was checked before and after sampling; "
            "this detects observed branch movement but is not an atomic snapshot "
            "guarantee."
        ),
        "config": config,
        "split": split,
        "reported_total_rows": total_rows,
        "sample_windows_requested": SAMPLE_WINDOWS,
        "sample_window_size_requested": WINDOW_SIZE,
        "sampled_rows": len(sampled_rows),
        "sampled_english_rows": english_rows,
        "sampled_non_english_or_unclassified_rows": len(sampled_rows) - english_rows,
        "license_labels_sampled": dict(licenses.most_common()),
        "language_labels_sampled": dict(languages.most_common()),
        "collection_labels_sampled": dict(collections.most_common()),
        "open_type_labels_sampled": dict(open_types.most_common()),
        "missing_metadata_counts": {
            "identifier": missing_identifier,
            "license": missing_license,
            "language": missing_language,
            "creator": missing_creator,
            "text": missing_text,
        },
        "duplicate_normalized_text_groups": duplicate_text_groups,
        "duplicate_extra_rows": duplicate_extra_rows,
        "pattern_screening": {
            "email_pattern_rows": email_findings,
            "url_pattern_rows": url_findings,
            "phone_pattern_rows": phone_findings,
            "control_character_rows": control_character_findings,
            "limitation": (
                "Pattern screening is not comprehensive PII detection, privacy "
                "review, or legal clearance."
            ),
        },
        "text_length_characters": {
            "minimum": min(text_lengths) if text_lengths else None,
            "maximum": max(text_lengths) if text_lengths else None,
            "average": (
                round(sum(text_lengths) / len(text_lengths), 2)
                if text_lengths
                else None
            ),
        },
        "readme_url": readme_url,
        "readme_sha256": hashlib.sha256(readme.encode("utf-8")).hexdigest(),
        "metadata_sample_file": sample_path.relative_to(ROOT).as_posix(),
        "sample_contains_full_text": False,
        "human_review": "NOT_PERFORMED",
        "source_rights_review": "PENDING",
        "record_level_rights_review": "PENDING",
        "privacy_review": "PENDING",
        "production_source_registration": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "disposition": "QUARANTINED_PENDING_SOURCE_AND_RECORD_REVIEW",
        "decision": (
            "Candidate investigation only. This sample does not establish "
            "worldwide rights, rightsholder authority, record-level provenance, "
            "privacy clearance, or training permission. No training authorization "
            "is granted."
        ),
    }

    report_path = output_dir / "audit_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    doc_lines = [
        "# Common Corpus Candidate Audit",
        "",
        f"- Dataset: `{DATASET}`",
        f"- Observed Hub revision: `{revision_before}`",
        f"- Config: `{config}`",
        f"- Split: `{split}`",
        f"- Reported rows in split: {total_rows:,}",
        f"- Rows sampled: {len(sampled_rows):,}",
        f"- English-labelled sample rows: {english_rows:,}",
        "- Full text retained in sample: no",
        "",
        "## Revision consistency",
        "",
        "The Hub revision was checked before and after sampling and did not change.",
        "The official `/rows` API does not accept a revision parameter. The two",
        "checks detect observed movement of `main`, but do not provide an atomic",
        "snapshot guarantee.",
        "",
        "## Sample observations",
        "",
        f"- License labels: `{json.dumps(dict(licenses.most_common()), ensure_ascii=False)}`",
        f"- Language labels: `{json.dumps(dict(languages.most_common()), ensure_ascii=False)}`",
        f"- Missing identifiers: {missing_identifier}",
        f"- Missing license labels: {missing_license}",
        f"- Missing language labels: {missing_language}",
        f"- Missing creator fields: {missing_creator}",
        f"- Missing text fields: {missing_text}",
        f"- Duplicate normalized-text groups: {duplicate_text_groups}",
        f"- Email-pattern findings: {email_findings}",
        f"- URL-pattern findings: {url_findings}",
        f"- Phone-pattern findings: {phone_findings}",
        f"- Control-character findings: {control_character_findings}",
        "",
        "## Decision",
        "",
        "The dataset remains a candidate, not an approved training source.",
        "A sample of rows and publisher-level statements do not establish the",
        "rights and privacy status of every underlying work or record.",
        "",
        "## Required work before any training use",
        "",
        "1. Review the pinned technical documentation and source-level provenance.",
        "2. Establish exact license versions and rightsholder authority for each source group.",
        "3. Resolve worldwide scope, TDM/ML, derivative, redistribution, and commercial-use terms.",
        "4. Establish record-level provenance, attribution, share-alike obligations, and removal handling.",
        "5. Complete privacy and prohibited-content review beyond automated pattern checks.",
        "6. Complete Aviy source registration and the required human governance review.",
        "7. Create dataset-bound authorization only after all applicable gates pass.",
        "",
        "## Authorization",
        "",
        "- Source approval: pending",
        "- Record approval: pending",
        "- Tokenizer training authorization: false",
        "- Base pretraining authorization: false",
        "- Human sample review: not performed",
        "",
        "The machine-readable report and metadata-only sample are stored under:",
        f"`{output_dir.relative_to(ROOT).as_posix()}`",
        "",
    ]

    doc_path = ROOT / "docs" / "COMMON_CORPUS_CANDIDATE_AUDIT.md"
    doc_path.write_text("\n".join(doc_lines), encoding="utf-8")

    print("\nAUDIT COMPLETED")
    print(f"Rows sampled: {len(sampled_rows)}")
    print(f"English-labelled rows: {english_rows}")
    print(f"Revision stable before/after: {revision_stable}")
    print(f"Report: {report_path}")
    print(f"Documentation: {doc_path}")
    print("Disposition: QUARANTINED_PENDING_SOURCE_AND_RECORD_REVIEW")
    print("Training authorization: FALSE")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"COMMON CORPUS AUDIT FAILED: {exc}", file=sys.stderr)
        raise
