"""Synthetic-only approval authority fixtures; never import from production."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path
from typing import Any, cast

from aviy.security.authentication import AuthenticationService
from aviy.training.authorization import TrainingApprovalAuthority, TrainingStage

POLICIES = {
    "base_pretraining": {
        "approver": "base_pretraining_approver",
        "reviewers": {
            "public_domain_rights": "legal_reviewer",
            "jurisdiction_basis": "legal_reviewer",
            "independent_human_review": "source_reviewer",
            "privacy_review": "privacy_reviewer",
        },
    },
    "tokenizer_training": {
        "approver": "tokenizer_training_approver",
        "reviewers": {
            "source_eligibility": "source_reviewer",
            "privacy_review": "privacy_reviewer",
            "tokenizer_use_review": "tokenizer_reviewer",
        },
    },
    "supervised_finetuning": {
        "approver": "sft_approver",
        "reviewers": {
            "source_eligibility": "source_reviewer",
            "attribution_review": "attribution_reviewer",
            "privacy_review": "privacy_reviewer",
            "share_alike_review": "rights_reviewer",
        },
    },
}


def make_approval(tmp_path: Path, dataset: Any, stage: str, configuration: dict[str, Any],
                  tokenizer_fingerprint: str | None = None, *, expires_in_seconds: int = 3600):
    """Create a local synthetic approval from clearly marked fake evidence."""
    from aviy.training.authorization import fingerprint_prepared_dataset

    policy = POLICIES[stage]
    tmp_path.mkdir(parents=True, exist_ok=True)
    records = dataset.records
    source = {
        "source_id": records[0].source_id,
        "source_name": f"synthetic-test-{stage}",
        "source_uri": records[0].source_uri,
        "revision": "synthetic-test-revision",
        "license_id": records[0].license,
        "approval_status": "approved",
        "license_status": "approved",
        "training_allowed": True,
    }
    if stage == "base_pretraining":
        source.update({
            "license_id": "public-domain", "public_domain_status": "verified",
            "public_domain_jurisdiction": "synthetic-test-only",
            "public_domain_basis": "synthetic-test-only",
            "public_domain_evidence": {
                key: {"status": "verified", "evidence_reference": "synthetic-test-only",
                      "reviewer": "synthetic-test", "reviewed_at": "synthetic-test"}
                for key in ("underlying_content_rights", "jurisdiction_legal_basis", "collection_scope")
            },
        })
    registry_path = tmp_path / f"{stage}-registry.json"
    manifest_path = tmp_path / f"{stage}-manifest.json"
    evidence_root = tmp_path / f"{stage}-evidence"
    evidence_root.mkdir()
    registry_path.write_text(json.dumps({"schema_version": "1.0", "sources": [source]}), encoding="utf-8")
    manifest_records = []
    for index, record in enumerate(records):
        record_text = getattr(record, "text", None)
        if record_text is None:
            record_text = json.dumps({
                "prompt": getattr(record, "prompt", ""),
                "response": getattr(record, "response", ""),
            }, sort_keys=True)
        manifest_records.append({
            "record_id": str(getattr(record, "record_id", f"synthetic-{index}")),
            "source_id": source["source_id"],
            "content_sha256": hashlib.sha256(str(record_text).encode()).hexdigest(),
            "split": "train",
        })
    manifest_path.write_text(json.dumps({
        "schema_version": "1.0", "record_count": len(manifest_records),
        "training_authorized": False, "test_split_training_allowed": False,
        "records": manifest_records,
    }), encoding="utf-8")

    auth_db = tmp_path / f"{stage}-auth.sqlite3"
    auth = AuthenticationService(auth_db, secrets.token_bytes(32))
    roster: dict[str, list[str]] = {}
    def identity(name: str, role: str) -> str:
        auth.register(name, "synthetic-test-password-123", [role])
        roster[name] = [role]
        return auth.authenticate(name, "synthetic-test-password-123")

    approver = identity("synthetic-approver", policy["approver"])
    reviewer_tokens: dict[str, str] = {}
    refs = []
    # A reviewer may produce multiple distinct evidence items for the same policy role.
    role_tokens: dict[str, str] = {}
    for kind, role in policy["reviewers"].items():
        if role not in role_tokens:
            role_tokens[role] = identity(f"synthetic-{role}", role)
            reviewer_tokens[role] = role_tokens[role]
        reviewer_name = f"synthetic-{role}"
        relative = f"{kind}.json"
        raw = json.dumps({"kind": kind, "status": "verified", "reviewer": reviewer_name,
                          "reviewer_role": role, "statement": "synthetic test evidence only"},
                         sort_keys=True).encode()
        (evidence_root / relative).write_bytes(raw)
        refs.append({"kind": kind, "path": relative, "sha256": hashlib.sha256(raw).hexdigest(),
                     "reviewer_role": role})
    revoker_token = identity("synthetic-revoker", "training_authorization_revoker")
    previous_key = os.environ.get("AVIY_TRAINING_APPROVAL_SIGNING_KEY")
    os.environ["AVIY_TRAINING_APPROVAL_SIGNING_KEY"] = secrets.token_hex(32)
    try:
        authority = TrainingApprovalAuthority(
            tmp_path / f"{stage}-approvals.sqlite3", authentication=auth,
            trusted_approvers=roster, source_registry=registry_path,
            corpus_manifest=manifest_path, evidence_root=evidence_root,
            audit_head=tmp_path / f"{stage}-audit-head" / "head.json",
        )
    finally:
        if previous_key is None:
            os.environ.pop("AVIY_TRAINING_APPROVAL_SIGNING_KEY", None)
        else:
            os.environ["AVIY_TRAINING_APPROVAL_SIGNING_KEY"] = previous_key
    scope = authority.build_scope(
        stage=cast(TrainingStage, stage), dataset_fingerprint=fingerprint_prepared_dataset(dataset),
        tokenizer_fingerprint=tokenizer_fingerprint, training_configuration=configuration,
    )
    handle = authority.issue(
        scope, approver_token=approver, reviewer_tokens=reviewer_tokens,
        evidence_references=refs, expires_in_seconds=expires_in_seconds,
    )
    context = {
        "approver_token": approver,
        "reviewer_tokens": reviewer_tokens,
        "evidence_references": refs,
        "authentication": auth,
        "roster": roster,
    }
    return handle, authority, scope, revoker_token, context
