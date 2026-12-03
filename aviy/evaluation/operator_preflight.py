"""Operator-controlled trust-root loading and fail-closed Phase 30 preflight.

This module never creates keys, grants approvals, loads model weights, or runs
inference. Trust-root files are operator-managed and must live outside the
repository checkout.
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import stat
from pathlib import Path
from typing import Any

import typer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from aviy.evaluation.capability import inspect_inference_artifact

TRUST_ROOTS_FORMAT = "aviy-operator-trust-roots-v1"
TRUST_ROOTS_VERSION = 1
MAX_TRUST_ROOTS_BYTES = 64_000
ALLOWED_ROLES = frozenset({"training_auditor", "dataset_rights_reviewer"})

app = typer.Typer(name="evaluation", help="Read-only model evaluation operations.")


def _reject_reparse_or_symlink(path: Path) -> None:
    """Reject symlink/reparse components instead of following them."""
    absolute = Path(os.path.abspath(path))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        try:
            metadata = current.lstat()
        except OSError as exc:
            raise PermissionError("trust_roots_path_unavailable") from exc
        attributes = getattr(metadata, "st_file_attributes", 0)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        if stat.S_ISLNK(metadata.st_mode) or attributes & reparse_flag:
            raise PermissionError("trust_roots_path_reparse_point_rejected")


def load_operator_trust_roots(
    config_path: str | Path, *, repository_root: str | Path
) -> dict[str, dict[str, str]]:
    """Load strict Ed25519 public trust roots from outside the repository."""
    supplied = Path(config_path)
    repository = Path(repository_root).resolve(strict=True)
    if not supplied.is_absolute():
        raise PermissionError("trust_roots_path_must_be_absolute")
    _reject_reparse_or_symlink(supplied)
    try:
        resolved = supplied.resolve(strict=True)
        resolved.relative_to(repository)
    except ValueError:
        pass
    except OSError as exc:
        raise PermissionError("trust_roots_path_unavailable") from exc
    else:
        raise PermissionError("trust_roots_must_be_outside_repository")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(supplied, flags)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise PermissionError("trust_roots_not_regular_file")
            raw = stream.read(MAX_TRUST_ROOTS_BYTES + 1)
    except PermissionError:
        raise
    except OSError as exc:
        raise PermissionError("trust_roots_unreadable") from exc
    if len(raw) > MAX_TRUST_ROOTS_BYTES:
        raise PermissionError("trust_roots_file_too_large")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PermissionError("trust_roots_invalid_json") from exc
    if not isinstance(payload, dict) or set(payload) != {"format", "version", "keys"}:
        raise PermissionError("trust_roots_schema_invalid")
    if payload.get("format") != TRUST_ROOTS_FORMAT or payload.get("version") != TRUST_ROOTS_VERSION:
        raise PermissionError("trust_roots_version_unsupported")
    entries = payload.get("keys")
    if not isinstance(entries, list) or not entries:
        raise PermissionError("trust_roots_keys_missing")

    roots: dict[str, dict[str, str]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"key_id", "role", "public_key"}:
            raise PermissionError("trust_roots_key_entry_invalid")
        key_id, role, public_text = (
            entry.get("key_id"), entry.get("role"), entry.get("public_key")
        )
        if (
            not isinstance(key_id, str)
            or not key_id
            or len(key_id) > 128
            or key_id.strip() != key_id
            or any(ord(char) < 33 for char in key_id)
        ):
            raise PermissionError("trust_roots_key_id_invalid")
        if key_id in roots:
            raise PermissionError("trust_roots_duplicate_key_id")
        if not isinstance(role, str) or role not in ALLOWED_ROLES:
            raise PermissionError("trust_roots_role_invalid")
        if not isinstance(public_text, str):
            raise PermissionError("trust_roots_public_key_invalid")
        try:
            decoded = base64.b64decode(public_text, validate=True)
            if len(decoded) != 32:
                raise ValueError("invalid Ed25519 public key length")
            Ed25519PublicKey.from_public_bytes(decoded)
        except (ValueError, binascii.Error) as exc:
            raise PermissionError("trust_roots_public_key_invalid") from exc
        roots[key_id] = {"role": role, "public_key": public_text}
    if {item["role"] for item in roots.values()} != ALLOWED_ROLES:
        raise PermissionError("trust_roots_required_roles_missing")
    return roots


def build_operator_preflight(
    *,
    artifact_directory: str | Path,
    trust_roots_path: str | Path,
    repository_root: str | Path,
    training_evidence_path: str | Path | None = None,
    evaluation_evidence_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return a redacted readiness summary; never claims evidence is verified."""
    blockers: list[str] = []
    artifact = inspect_inference_artifact(artifact_directory)
    artifact_ready = artifact.get("ready") is True
    if not artifact_ready:
        raw_blockers = artifact.get("blockers")
        blockers.extend(
            item for item in raw_blockers if isinstance(item, str)
        ) if isinstance(raw_blockers, list) else blockers.append("artifact_preflight_failed")

    trust_roots_status = "invalid"
    trust_root_count = 0
    try:
        roots = load_operator_trust_roots(
            trust_roots_path, repository_root=repository_root
        )
        trust_roots_status = "configuration_valid"
        trust_root_count = len(roots)
    except (OSError, PermissionError, ValueError, TypeError):
        blockers.append("operator_trust_roots_unavailable_or_invalid")

    training_status = "not_supplied"
    if training_evidence_path is not None:
        training_status = "present_not_verified" if Path(training_evidence_path).is_file() else "missing"
    evaluation_status = "not_supplied"
    if evaluation_evidence_path is not None:
        evaluation_status = "present_not_verified" if Path(evaluation_evidence_path).is_file() else "missing"

    # This read-only CLI has no live M7 approval handles or benchmark suite
    # object, so it deliberately cannot authorize execution.
    blockers.extend([
        "live_m7_base_and_tokenizer_approval_handles_not_checked",
        "training_completion_receipt_not_cryptographically_verified",
        "evaluation_rights_evidence_not_bound_to_loaded_suite",
        "capability_execution_not_authorized_by_read_only_preflight",
    ])
    return {
        "format": "aviy-phase30-operator-preflight-v1",
        "status": "blocked",
        "artifact": {
            "ready": artifact_ready,
            "blockers": artifact.get("blockers", []),
        },
        "operator_trust_roots": {
            "status": trust_roots_status,
            "key_count": trust_root_count,
            "key_material_exposed": False,
        },
        "training_evidence": {
            "status": training_status,
            "verification_claimed": False,
        },
        "evaluation_evidence": {
            "status": evaluation_status,
            "verification_claimed": False,
        },
        "blockers": list(dict.fromkeys(blockers)),
        "capability_execution_permitted": False,
        "weights_loaded": False,
        "inference_run": False,
        "training_started": False,
    }


@app.command("preflight")
def preflight_command(
    artifact_directory: Path = typer.Option(..., "--artifact", exists=False),
    trust_roots_path: Path = typer.Option(..., "--trust-roots", exists=False),
    repository_root: Path = typer.Option(Path.cwd(), "--repository-root"),
    training_evidence_path: Path | None = typer.Option(None, "--training-evidence"),
    evaluation_evidence_path: Path | None = typer.Option(None, "--evaluation-evidence"),
) -> None:
    """Report artifact/config/evidence readiness without authorizing execution."""
    report = build_operator_preflight(
        artifact_directory=artifact_directory,
        trust_roots_path=trust_roots_path,
        repository_root=repository_root,
        training_evidence_path=training_evidence_path,
        evaluation_evidence_path=evaluation_evidence_path,
    )
    typer.echo(json.dumps(report, sort_keys=True, indent=2))
    raise typer.Exit(code=2)
