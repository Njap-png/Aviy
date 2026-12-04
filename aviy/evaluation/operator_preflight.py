"""Operator-controlled trust-root loading and fail-closed Phase 30 preflight.

This module never creates keys, grants approvals, loads model weights, or runs
inference. Trust-root files are operator-managed and must live outside the
repository checkout.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from aviy.evaluation.operator_trust import load_operator_trust_roots

app = typer.Typer(name="evaluation", help="Read-only model evaluation operations.")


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
    from aviy.evaluation.capability import inspect_inference_artifact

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
    artifact_directory: Path = typer.Option(..., "--artifact", exists=False),  # noqa: B008
    trust_roots_path: Path = typer.Option(..., "--trust-roots", exists=False),  # noqa: B008
    repository_root: Path = typer.Option(Path.cwd(), "--repository-root"),  # noqa: B008
    training_evidence_path: Path | None = typer.Option(None, "--training-evidence"),  # noqa: B008
    evaluation_evidence_path: Path | None = typer.Option(None, "--evaluation-evidence"),  # noqa: B008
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
