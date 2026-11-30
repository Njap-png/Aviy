from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

PILOT = ROOT / "data/corpus_pilots/fineweb_sw_inspection_20261126"
ELIGIBILITY = ROOT / "reports/fineweb_english_source_eligibility_20261127/fineweb_english_source_eligibility.json"
METADATA_AUDIT = PILOT / "metadata_integrity_audit_20261127_verified/metadata_integrity_audit.json"
MANIFEST = PILOT / "inspection_manifest.json"
REGISTRY = ROOT / "data/aviy_corpus/manifests/source_registry.json"
CANDIDATE_REGISTER = ROOT / "data/aviy_corpus/manifests/source_review_register.json"

OUTPUT_DIR = ROOT / "reports/fineweb_english_rights_assessment_20261127"
JSON_OUTPUT = OUTPUT_DIR / "rights_assessment.json"
MD_OUTPUT = OUTPUT_DIR / "rights_assessment.md"

SOURCE_URLS = {
    "fineweb_dataset_card": "https://huggingface.co/datasets/HuggingFaceFW/fineweb",
    "common_crawl_terms": "https://www.commoncrawl.org/terms-of-use",
    "odc_by_license": "https://opendatacommons.org/licenses/by/1-0/",
    "odc_by_license_guidance": "https://opendatacommons.org/licenses/by/",
}

def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)

def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    required_files = [
        ELIGIBILITY,
        METADATA_AUDIT,
        MANIFEST,
        REGISTRY,
        CANDIDATE_REGISTER,
    ]

    missing_files = [
        str(path.relative_to(ROOT))
        for path in required_files
        if not path.is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required Batch 4–8 evidence is missing: " + ", ".join(missing_files)
        )

    eligibility = read_json(ELIGIBILITY)
    metadata_audit = read_json(METADATA_AUDIT)
    manifest = read_json(MANIFEST)
    registry = read_json(REGISTRY)
    candidate_text = CANDIDATE_REGISTER.read_text(encoding="utf-8")

    registry_empty = (
        isinstance(registry, dict)
        and registry.get("sources") == []
    )

    candidate_mentions_fineweb = "fineweb" in candidate_text.lower()

    previous_review_hold = (
        isinstance(eligibility, dict)
        and eligibility.get("decision") == "HOLD_NOT_APPROVED"
    )

    technical_checks = (
        eligibility.get("technical_integrity_checks", {})
        if isinstance(eligibility, dict)
        else {}
    )
    sample_sha_matches = (
        isinstance(eligibility, dict)
        and isinstance(technical_checks, dict)
        and technical_checks.get(
            "sample_sha256_matches_manifested_inspection_artifact"
        ) is True
        and eligibility.get("all_technical_integrity_checks_pass") is True
    )

    # These are evidence gaps, not legal conclusions.
    gates: list[dict[str, Any]] = [
        {
            "id": "database_license_scope",
            "requirement": "Confirm the scope and authority of the FineWeb ODC-By 1.0 database license.",
            "current_status": "PARTIALLY_DOCUMENTED",
            "known_evidence": (
                "The FineWeb dataset card declares ODC-By 1.0. "
                "The ODC-By license text distinguishes database rights "
                "from rights in individual contents."
            ),
            "required_before_approval": (
                "Qualified legal review of the licensor's authority and "
                "the exact rights granted for the pinned dataset revision."
            ),
        },
        {
            "id": "underlying_webpage_rights",
            "requirement": "Establish a lawful basis for each included webpage's content.",
            "current_status": "BLOCKED",
            "known_evidence": (
                "FineWeb is derived from Common Crawl webpages. "
                "Common Crawl says crawled content may be subject to "
                "separate terms from content owners."
            ),
            "required_before_approval": (
                "A documented record-level rights policy and evidence, "
                "including exclusion or quarantine of records without "
                "a defensible basis for use."
            ),
        },
        {
            "id": "common_crawl_terms_and_ai_risk",
            "requirement": "Review Common Crawl Terms of Use, including AI/ML provisions.",
            "current_status": "LEGAL_REVIEW_REQUIRED",
            "known_evidence": (
                "The published terms address AI and machine-learning use, "
                "including development, training and deployment, and contain "
                "indemnification provisions for specified third-party claims."
            ),
            "required_before_approval": (
                "Qualified counsel must assess the applicable terms, "
                "indemnification exposure, third-party rights, and whether "
                "the intended Aviy use is acceptable."
            ),
        },
        {
            "id": "odc_by_attribution",
            "requirement": "Implement and verify applicable ODC-By attribution and notice obligations.",
            "current_status": "NOT_VERIFIED",
            "known_evidence": (
                "ODC-By sections 4.2 and 4.3 describe notices for publicly "
                "conveyed databases or derivative databases and notices "
                "associated with publicly used Produced Works."
            ),
            "required_before_approval": (
                "Preserve required notices, include the license copy or URI "
                "where applicable, identify the source database, document "
                "modifications, and obtain legal review of how the obligations "
                "apply to Aviy datasets, checkpoints, weights, and outputs."
            ),
        },
        {
            "id": "privacy_and_personal_data",
            "requirement": "Establish privacy safeguards beyond automated pattern screening.",
            "current_status": "BLOCKED",
            "known_evidence": (
                "The earlier pilot audits are technical screens only. "
                "They do not establish absence of personal data or a lawful "
                "basis for processing it."
            ),
            "required_before_approval": (
                "Document data minimization, privacy review, lawful basis, "
                "sensitive-data exclusions, retention rules, and procedures "
                "for handling complaints and data-subject requests."
            ),
        },
        {
            "id": "removal_and_opt_out",
            "requirement": "Create an operational source and record removal process.",
            "current_status": "NOT_VERIFIED",
            "known_evidence": (
                "The reviewed pilot evidence does not demonstrate an end-to-end "
                "removal process across source records and derived artifacts."
            ),
            "required_before_approval": (
                "Define intake, identity verification, source matching, "
                "quarantine, deletion or exclusion, audit logging, and "
                "reprocessing procedures. Define how affected derived "
                "datasets and future training runs are handled."
            ),
        },
        {
            "id": "record_level_provenance",
            "requirement": "Preserve reproducible provenance and rights evidence for every accepted record.",
            "current_status": "PARTIALLY_DOCUMENTED",
            "known_evidence": (
                "The inspection sample contains source identifiers and URIs, "
                "and the pinned dataset revision and sample integrity were "
                "checked in the previous technical review."
            ),
            "required_before_approval": (
                "Retain immutable source revision, configuration, split, "
                "record identifier, source URI, retrieval metadata, content "
                "hash, processing history, rights decision, reviewer, and "
                "removal status for every accepted record."
            ),
        },
        {
            "id": "jurisdiction_and_legal_signoff",
            "requirement": "Obtain legal review for relevant jurisdictions and intended use.",
            "current_status": "NOT_COMPLETED",
            "known_evidence": (
                "The public terms contain governing-law provisions, but "
                "this technical assessment does not determine applicable "
                "copyright, privacy, database, or AI laws."
            ),
            "required_before_approval": (
                "Obtain written advice from suitably qualified counsel "
                "covering relevant jurisdictions, intended training and "
                "deployment, retention, redistribution, and risk controls."
            ),
        },
    ]

    preflight = {
        "required_evidence_files_present": not missing_files,
        "previous_eligibility_decision_is_hold": previous_review_hold,
        "previous_sample_hash_check_passed": sample_sha_matches,
        "production_registry_empty": registry_empty,
        "candidate_register_mentions_fineweb": candidate_mentions_fineweb,
        "manifest_is_json_object": isinstance(manifest, dict),
        "metadata_audit_is_json_object": isinstance(metadata_audit, dict),
    }

    preflight_passed = all(preflight.values())

    assessment = {
        "project": "Aviy",
        "assessment": "FineWeb English source rights and safeguards",
        "created_utc": datetime.now(UTC).isoformat(),
        "source": {
            "repository": "HuggingFaceFW/fineweb",
            "revision": "9bb295ddab0e05d785b879661af7260fed5140fc",
            "configuration": "sample-10BT",
            "split": "train",
            "language": "English",
            "sample_path": (
                "data/corpus_pilots/fineweb_sw_inspection_20261126/"
                "fineweb_english.jsonl"
            ),
            "expected_sample_sha256": (
                "620916fd42bf84472ecd7e07c0a913ffb0348c7e5e924f7fd4b58b4db0c9de2c"
            ),
        },
        "external_evidence": {
            "fineweb_dataset_card": {
                "url": SOURCE_URLS["fineweb_dataset_card"],
                "observation": (
                    "The dataset card declares ODC-By 1.0 and says use is "
                    "also subject to Common Crawl Terms of Use."
                ),
            },
            "common_crawl_terms": {
                "url": SOURCE_URLS["common_crawl_terms"],
                "last_updated_on_page": "2024-03-07",
                "relevant_sections": [2, 3, 5, 9],
                "observation": (
                    "The terms state crawled content may be subject to "
                    "separate owner terms, require respect for third-party "
                    "rights, and address AI/ML use and indemnification."
                ),
            },
            "odc_by_full_license": {
                "url": SOURCE_URLS["odc_by_license"],
                "relevant_sections": ["Preamble", "2.4", "4.2", "4.3"],
                "observation": (
                    "ODC-By governs database rights and does not itself "
                    "license rights in individual contents. It also specifies "
                    "notice requirements in defined circumstances."
                ),
            },
            "odc_by_guidance": {
                "url": SOURCE_URLS["odc_by_license_guidance"],
                "observation": (
                    "The Open Data Commons guidance recommends a prominent "
                    "license statement and notes that database contents may "
                    "need their own license."
                ),
            },
        },
        "technical_preflight": preflight,
        "technical_preflight_passed": preflight_passed,
        "gates": gates,
        "decision": "HOLD_NOT_APPROVED",
        "decision_reason": (
            "Technical sample integrity does not resolve underlying webpage "
            "rights, Common Crawl AI/ML terms and indemnification exposure, "
            "attribution implementation, privacy, removal safeguards, or "
            "legal review."
        ),
        "authorization": {
            "source_approved": False,
            "records_approved": False,
            "tokenizer_training_authorized": False,
            "pretraining_authorized": False,
            "training_started": False,
            "test_split_used": False,
            "production_registry_modified": False,
        },
        "explicit_non_actions": [
            "No source records read or modified by this assessment.",
            "No source records approved or rejected.",
            "No production source registry changes.",
            "No candidate register changes.",
            "No tokenizer training or pretraining.",
            "No checklist changes.",
            "No Git staging, commit, or push.",
            "No legal opinion or legal clearance is provided.",
        ],
        "external_source_urls": SOURCE_URLS,
    }

    JSON_OUTPUT.write_text(
        json.dumps(assessment, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# FineWeb English Rights and Safeguards Assessment",
        "",
        f"- Created: {assessment['created_utc']}",
        "- Decision: **HOLD_NOT_APPROVED**",
        "- Scope: FineWeb English, pinned revision and inspection sample only",
        "",
        "## Executive assessment",
        "",
        assessment["decision_reason"],
        "",
        "This is a governance assessment, not legal advice or source approval.",
        "",
        "## Technical preflight",
        "",
    ]

    for key, value in preflight.items():
        lines.append(f"- {'PASS' if value else 'FAIL'} — {key}")

    lines.extend([
        "",
        f"Technical preflight passed: **{preflight_passed}**",
        "",
        "## Outstanding gates",
        "",
        "| Gate | Status | Requirement |",
        "|---|---|---|",
    ])

    for gate in gates:
        lines.append(
            f"| {gate['id']} | {gate['current_status']} | "
            f"{gate['requirement']} |"
        )

    for gate in gates:
        lines.extend([
            "",
            f"### {gate['id']}",
            "",
            f"**Requirement:** {gate['requirement']}",
            "",
            f"**Current status:** {gate['current_status']}",
            "",
            f"**Known evidence:** {gate['known_evidence']}",
            "",
            f"**Required before approval:** {gate['required_before_approval']}",
        ])

    lines.extend([
        "",
        "## External references",
        "",
        f"- FineWeb dataset card: {SOURCE_URLS['fineweb_dataset_card']}",
        f"- Common Crawl Terms of Use: {SOURCE_URLS['common_crawl_terms']}",
        f"- ODC-By 1.0 full license: {SOURCE_URLS['odc_by_license']}",
        f"- ODC-By guidance: {SOURCE_URLS['odc_by_license_guidance']}",
        "",
        "## Authorization state",
        "",
        "- Source approval: **false**",
        "- Record approval: **false**",
        "- Tokenizer training authorization: **false**",
        "- Pretraining authorization: **false**",
        "- Training started: **false**",
        "- Test split used: **false**",
        "- Production registry modified: **false**",
        "",
        "## Non-actions",
        "",
    ])

    for item in assessment["explicit_non_actions"]:
        lines.append(f"- {item}")

    lines.extend([
        "",
        "## Required next decision",
        "",
        (
            "Do not add FineWeb to the production source registry or use it for "
            "tokenizer training or pretraining until each applicable gate has "
            "documented evidence, review, and explicit authorization."
        ),
        "",
    ])

    MD_OUTPUT.write_text("\n".join(lines), encoding="utf-8")

    print("Decision: HOLD_NOT_APPROVED")
    print(f"Technical preflight passed: {preflight_passed}")
    print(f"Production registry empty: {registry_empty}")
    print(f"Candidate register mentions FineWeb: {candidate_mentions_fineweb}")
    print(f"Outstanding gates: {len(gates)}")
    print(f"JSON report: {JSON_OUTPUT}")
    print(f"Markdown report: {MD_OUTPUT}")

    return 0 if preflight_passed else 1

if __name__ == "__main__":
    raise SystemExit(main())
