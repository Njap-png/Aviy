from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

ROOT = Path(__file__).resolve().parents[1]
DATASET = "PleIAs/common_corpus"
ARXIV_ID = "2410.22587"
ARXIV_TITLE = "Toxicity of the Commons: Curating Open-Source Pre-Training Data"
ICLR_PAPER_PDF_URL = "https://openreview.net/attachment?id=0wSlFpMsGb&name=pdf"
HUB_API = "https://huggingface.co/api"
USER_AGENT = "Aviy-Common-Corpus-Provenance-Investigator/1.0"


def fetch_bytes(url: str, timeout: int = 180) -> tuple[bytes, str]:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None

    for attempt in range(5):
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read(), response.geturl()
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code not in {408, 425, 429, 500, 502, 503, 504}:
                raise RuntimeError(
                    f"HTTP {exc.code} retrieving {url}: {body[:2500]}"
                ) from exc
            last_error = exc
        except TimeoutError as exc:
            last_error = exc
        except URLError as exc:
            if not isinstance(exc.reason, (TimeoutError, ConnectionError)):
                raise TypeError(
                    f"Unsupported network error reason retrieving {url}: {exc.reason!r}"
                ) from exc
            last_error = exc

        if attempt < 4:
            delay = min(2 ** (attempt + 1), 16)
            print(
                f"Transient network failure retrieving {url}; "
                f"retrying in {delay}s (attempt {attempt + 2}/5)..."
            )
            time.sleep(delay)

    raise RuntimeError(
        f"Could not retrieve {url} after 5 attempts: {last_error}"
    ) from last_error

def fetch_json(url: str) -> Any:
    raw, final_url = fetch_bytes(url)
    try:
        return json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from {final_url}: {raw[:1000]!r}") from exc


def fetch_text(url: str) -> tuple[str, str]:
    raw, final_url = fetch_bytes(url)
    return raw.decode("utf-8", errors="replace"), final_url


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value)
    return cleaned[:120] or "evidence"


def main() -> None:
    print("1/7 Resolving Common Corpus repository metadata...")
    metadata_url = f"{HUB_API}/datasets/{DATASET}"
    metadata = fetch_json(metadata_url)

    if not isinstance(metadata, dict):
        raise TypeError("Hugging Face dataset metadata is not a JSON object.")

    sha = metadata.get("sha")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError("Could not establish the current 40-character dataset revision.")

    print(f"Current repository revision: {sha}")

    output_dir = (
        ROOT / "data" / "corpus_pilots" /
        f"common_corpus_provenance_{sha[:12]}"
    )
    evidence_dir = output_dir / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    print("2/7 Retrieving README from the pinned revision...")
    readme_url = (
        f"https://huggingface.co/datasets/{DATASET}/resolve/{sha}/README.md"
    )
    readme, readme_final_url = fetch_text(readme_url)
    readme_path = evidence_dir / "README_pinned.md"
    readme_path.write_text(readme, encoding="utf-8")

    print("3/7 Retrieving repository file inventory...")

    normalized_files: list[dict[str, Any]] = []
    tree_error: str | None = None

    try:
        api = HfApi()
        entries = api.list_repo_tree(
            repo_id=DATASET,
            repo_type="dataset",
            revision=sha,
            recursive=True,
            expand=False,
        )
        for entry in entries:
            path_value = getattr(entry, "path", None)
            if not isinstance(path_value, str):
                continue

            size = getattr(entry, "size", None)
            lfs = getattr(entry, "lfs", None)
            lfs_info = lfs if isinstance(lfs, dict) else {}

            normalized_files.append({
                "path": path_value,
                "type": "file" if isinstance(size, int) else "directory",
                "size_bytes": size,
                "blob_id": getattr(entry, "blob_id", None),
                "lfs_size_bytes": lfs_info.get("size"),
                "lfs_sha256": lfs_info.get("sha256"),
            })
    except (HfHubHTTPError, OSError, RuntimeError, ValueError) as exc:
        tree_error = str(exc)
        raise RuntimeError(
            "Could not retrieve the complete paginated repository inventory: "
            + tree_error
        ) from exc

    normalized_files.sort(key=lambda item: item["path"])
    if not normalized_files:
        raise RuntimeError("The paginated repository inventory was empty.")

    inventory_path = evidence_dir / "repository_file_inventory.json"
    inventory_path.write_text(
        json.dumps(normalized_files, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Repository inventory entries: {len(normalized_files)}")

    print("4/7 Retrieving available research-paper metadata...")
    arxiv_url = (
        "https://export.arxiv.org/api/query?"
        + urlencode({"id_list": ARXIV_ID})
    )

    arxiv_text: str | None = None
    arxiv_error: str | None = None
    try:
        arxiv_text, _ = fetch_text(arxiv_url)
        (evidence_dir / "arxiv_metadata.xml").write_text(
            arxiv_text, encoding="utf-8"
        )
    except (RuntimeError, OSError, ValueError) as exc:
        arxiv_error = str(exc)
        print(f"ArXiv metadata unavailable: {arxiv_error[:500]}")

    print("5/7 Retrieving official ICLR paper-page metadata...")
    iclr_url = "https://iclr.cc/virtual/2026/poster/10011885"
    iclr_text: str | None = None
    iclr_error: str | None = None
    try:
        iclr_text, iclr_final_url = fetch_text(iclr_url)
        (evidence_dir / "iclr_paper_page.html").write_text(
            iclr_text, encoding="utf-8"
        )
    except (RuntimeError, OSError, ValueError) as exc:
        iclr_final_url = iclr_url
        iclr_error = str(exc)
        print(f"ICLR page unavailable: {iclr_error[:500]}")

    print("6/7 Classifying files and extracting source descriptions...")
    paths = [item["path"] for item in normalized_files]

    parquet_files = [
        item for item in normalized_files
        if item["path"].lower().endswith(".parquet")
    ]
    documentation_files = [
        item for item in normalized_files
        if any(word in item["path"].lower() for word in (
            "readme", "license", "licence", "technical", "report",
            "source", "provenance", "citation", "notice",
        ))
    ]

    source_descriptions = [
        {
            "collection": "OpenCulture",
            "description": "Cultural heritage books and newspapers.",
            "named_sources_in_dataset_card": [
                "Wikisource", "Project Gutenberg", "cultural heritage repositories",
            ],
        },
        {
            "collection": "OpenGovernment",
            "description": "Financial, legal and administrative documents.",
            "named_sources_in_dataset_card": [
                "Finance Commons", "SEC", "WTO", "Europarl",
                "Caselaw Access Project", "Chinese Case Law",
            ],
        },
        {
            "collection": "OpenSource",
            "description": "Open-source code.",
            "named_sources_in_dataset_card": ["GitHub"],
        },
        {
            "collection": "OpenScience",
            "description": "Academic and scientific content.",
            "named_sources_in_dataset_card": ["OpenAlex", "other open-science repositories"],
        },
        {
            "collection": "OpenWeb",
            "description": "Web-derived text.",
            "named_sources_in_dataset_card": [
                "Wikipedia", "YouTube Commons", "MOSEL",
                "Stack Exchange", "CCCC",
            ],
        },
        {
            "collection": "OpenSemantic",
            "description": "Structured semantic data converted to natural language.",
            "named_sources_in_dataset_card": ["Wikidata", "Wikimedia"],
        },
    ]

    # These are discovery terms, not a substitute for examining each source's
    # governing license and underlying rights.
    license_terms = sorted(set(re.findall(
        r"\b(?:CC0|CC-BY(?:-SA)?(?:-\d\.\d)?|MIT|Apache-2\.0|"
        r"GPL(?:-\d(?:\.\d)?)?|BSD(?:-\d-Clause)?|"
        r"Licence ouverte|Public Domain|US federal public domain)\b",
        readme,
        flags=re.IGNORECASE,
    )))

    # Preserve a copy of the source README and a local integrity manifest.
    evidence_manifest = []
    for path in sorted(evidence_dir.iterdir()):
        if path.is_file():
            content = path.read_bytes()
            evidence_manifest.append({
                "path": path.name,
                "size_bytes": len(content),
                "sha256": sha256(content),
            })

    manifest_path = output_dir / "evidence_manifest.json"
    manifest_path.write_text(
        json.dumps(evidence_manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    report: dict[str, Any] = {
        "schema": "aviy-common-corpus-provenance-investigation-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset": DATASET,
        "revision": sha,
        "metadata_api_url": metadata_url,
        "readme_url": readme_final_url,
        "readme_sha256": sha256(readme.encode("utf-8")),
        "repository_inventory": {
            "entry_count": len(normalized_files),
            "parquet_file_count": len(parquet_files),
            "parquet_total_bytes": sum(
                item["size_bytes"]
                for item in parquet_files
                if isinstance(item["size_bytes"], int)
            ),
            "parquet_files": parquet_files,
            "documentation_like_files": documentation_files,
            "tree_endpoint_error": tree_error,
            "paths": paths,
        },
        "paper_references": {
            "huggingface_arxiv_metadata_id": ARXIV_ID,
            "huggingface_arxiv_metadata_title": ARXIV_TITLE,
            "arxiv_metadata_scope_note": (
                "The dataset card's ArXiv metadata points to this related "
                "data-curation paper; it is not the ICLR 2026 Common Corpus paper."
            ),
            "arxiv_metadata_retrieved": arxiv_text is not None,
            "arxiv_error": arxiv_error,
            "iclr_2026_common_corpus_paper_page": iclr_final_url,
            "iclr_2026_common_corpus_paper_pdf": ICLR_PAPER_PDF_URL,
            "iclr_page_retrieved": iclr_text is not None,
            "iclr_error": iclr_error,
            "openreview_pdf_independently_verified": False,
            "openreview_pdf_retrieved_by_local_script": False,
        },
        "dataset_card_source_groups": source_descriptions,
        "license_terms_detected_in_readme": license_terms,
        "claims_requiring_independent_verification": [
            "Publisher's general claim that all documents are uncopyrighted or freely licensed.",
            "Publisher's general claim that commercial and non-commercial use is permitted.",
            "Record-level rightsholder authority and exact license version.",
            "Worldwide scope and any territorial or statutory exceptions.",
            "TDM and machine-learning rights for each underlying source.",
            "Derivative, redistribution, attribution, notice and share-alike obligations.",
            "Whether each source's license covers the actual text and not merely its hosting or metadata.",
            "Record-level provenance completeness and source removal mechanisms.",
            "Privacy and PII screening effectiveness across languages and indirect identifiers.",
        ],
        "important_limitations": [
            "No Parquet files or corpus text were downloaded.",
            "Repository inventory metadata does not establish the rights of individual records.",
            "Dataset-card descriptions are publisher statements, not independent legal verification.",
            "Some document identifiers may be source URLs, but not every record necessarily has a complete origin trail.",
            "The dataset card acknowledges multiple source groups and prior community datasets; each requires separate rights analysis.",
            "No record-level sampling, text quality assessment, or human content review was performed.",
            "A missing file in the visible repository inventory does not prove that no external documentation exists.",
        ],
        "aviy_decision": {
            "disposition": "QUARANTINED_PENDING_SOURCE_AND_RECORD_REVIEW",
            "source_approved": False,
            "records_approved": False,
            "tokenizer_training_authorized": False,
            "pretraining_authorized": False,
            "human_review_performed": False,
            "production_source_registration": False,
        },
        "output_directory": output_dir.relative_to(ROOT).as_posix(),
    }

    report_path = output_dir / "provenance_investigation_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("7/7 Writing investigation document...")
    doc = [
        "# Common Corpus Provenance Investigation",
        "",
        f"- Dataset: `{DATASET}`",
        f"- Repository revision: `{sha}`",
        f"- README SHA-256: `{report['readme_sha256']}`",
        f"- Repository inventory entries: {len(normalized_files)}",
        f"- Parquet files listed: {len(parquet_files)}",
        f"- Total listed Parquet bytes: {report['repository_inventory']['parquet_total_bytes']:,}",
        f"- Documentation-like files: {len(documentation_files)}",
        f"- Hugging Face ArXiv metadata ID: `{ARXIV_ID}`",
        f"- ArXiv metadata title: {ARXIV_TITLE}",
        "- Scope note: this ArXiv entry is related curation research, not the ICLR 2026 Common Corpus paper.",
        f"- ArXiv metadata retrieved by local script: {arxiv_text is not None}",
        f"- ICLR 2026 Common Corpus paper page: {iclr_final_url}",
        f"- ICLR 2026 Common Corpus paper PDF: {ICLR_PAPER_PDF_URL}",
        "- OpenReview PDF independently verified: no; it was not downloaded or checked by this local script.",
        f"- ICLR paper page retrieved by local script: {iclr_text is not None}",
        "",
        "## Collection groups described by the publisher",
        "",
    ]

    for source in source_descriptions:
        doc.extend([
            f"### {source['collection']}",
            source["description"],
            "",
            "Named sources: " + ", ".join(source["named_sources_in_dataset_card"]),
            "",
        ])

    doc.extend([
        "## Repository documentation inventory",
        "",
    ])

    if documentation_files:
        for item in documentation_files:
            doc.append(f"- `{item['path']}`")
    else:
        doc.append("- No additional documentation-like repository files were identified.")

    doc.extend([
        "",
        "## License references detected in the dataset card",
        "",
        ", ".join(license_terms) if license_terms else "No matching license labels detected.",
        "",
        "These are discovery terms only. They are not a license clearance or an exhaustive list of record-level licenses.",
        "",
        "## Rights and provenance questions still open",
        "",
    ])

    for question in report["claims_requiring_independent_verification"]:
        doc.append(f"- [ ] {question}")

    doc.extend([
        "",
        "## Technical limitations",
        "",
    ])

    for limitation in report["important_limitations"]:
        doc.append(f"- {limitation}")

    doc.extend([
        "",
        "## Aviy disposition",
        "",
        "**QUARANTINED_PENDING_SOURCE_AND_RECORD_REVIEW**",
        "",
        "- Source approved: false",
        "- Records approved: false",
        "- Tokenizer training authorized: false",
        "- Base pretraining authorized: false",
        "- Human review performed: false",
        "",
        "No corpus text was downloaded and no training authorization was changed.",
        "",
        "## Local evidence",
        "",
        f"Evidence directory: `{evidence_dir.relative_to(ROOT).as_posix()}`",
        f"Machine-readable report: `{report_path.relative_to(ROOT).as_posix()}`",
        f"Evidence manifest: `{manifest_path.relative_to(ROOT).as_posix()}`",
        "",
    ])

    doc_path = ROOT / "docs" / "COMMON_CORPUS_PROVENANCE_INVESTIGATION.md"
    doc_path.write_text("\n".join(doc) + "\n", encoding="utf-8")

    print("\nINVESTIGATION COMPLETED")
    print(f"Revision: {sha}")
    print(f"Inventory entries: {len(normalized_files)}")
    print(f"Parquet files: {len(parquet_files)}")
    print(f"Documentation-like files: {len(documentation_files)}")
    print(f"Report: {report_path}")
    print(f"Document: {doc_path}")
    print("Disposition: QUARANTINED_PENDING_SOURCE_AND_RECORD_REVIEW")


if __name__ == "__main__":
    main()