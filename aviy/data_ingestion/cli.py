from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from aviy.data_ingestion.candidate_service import prepare_ingestion_candidates
from aviy.data_ingestion.service import intake_file, read_history
from aviy.data_ingestion.url_service import download_and_intake
from aviy.data_ingestion.review_service import (
    inspect_candidate_review_queue,
    read_candidate_review_audit,
    record_candidate_review_decision,
)

FILE_OPTION = typer.Option(..., "--file", exists=True, dir_okay=False)
METADATA_OPTION = typer.Option(..., "--metadata", exists=True, dir_okay=False)
NAME_OPTION = typer.Option(None, "--name")
FORMAT_OPTION = typer.Option(None, "--format")

ingestion_app = typer.Typer(
    name="ingest",
    help="Import local datasets through Aviy's governed evaluator.",
    no_args_is_help=True,
)


@ingestion_app.command("file")
def ingest_file_command(
    file: Path = FILE_OPTION,
    metadata: Path = METADATA_OPTION,
    name: str | None = NAME_OPTION,
    format: str | None = FORMAT_OPTION,
):
    """Ingest one local JSONL, JSON, CSV, or TXT dataset."""
    try:
        details = json.loads(metadata.read_text(encoding="utf-8-sig"))
        result = intake_file(file, details, name=name, file_format=format)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"Ingestion failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
    if result["status"] == "INGESTED_EVALUATION_FAILED":
        raise typer.Exit(code=1)


@ingestion_app.command("history")
def history_command():
    """Display local ingestion history."""
    typer.echo(json.dumps(read_history(), indent=2, ensure_ascii=False))


@ingestion_app.command("url")
def ingest_url_command(
    url: Annotated[str, typer.Option("--url")],
    metadata: Annotated[
        Path, typer.Option("--metadata", exists=True, dir_okay=False)
    ],
    allowed_host: Annotated[
        list[str],
        typer.Option(
            "--allowed-host",
            help="Exact permitted hostname. Repeat for approved redirect hosts.",
        ),
    ],
    storage_root: Annotated[Path, typer.Option("--storage-root")] = Path(
        "data/ingestion"
    ),
    timeout: Annotated[int, typer.Option("--timeout", min=1, max=120)] = 30,
):
    """Download one allowlisted HTTP(S) dataset URL and ingest its bytes."""
    try:
        details = json.loads(metadata.read_text(encoding="utf-8-sig"))
        result = download_and_intake(
            url,
            details,
            allowed_hosts=allowed_host,
            storage_root=storage_root,
            timeout=timeout,
        )
    except (OSError, ValueError, TypeError) as exc:
        typer.echo(f"URL ingestion failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
    if result["ingestion"]["status"] == "INGESTED_EVALUATION_FAILED":
        raise typer.Exit(code=1)


@ingestion_app.command("prepare-candidates")
def prepare_candidates_command(
    ingestion_id: Annotated[str, typer.Option("--ingestion-id")],
    ingestion_root: Annotated[Path, typer.Option("--ingestion-root")] = Path(
        "data/ingestion"
    ),
    output_root: Annotated[Path, typer.Option("--output-root")] = Path(
        "data/candidate_reviews"
    ),
    minimum_characters: Annotated[
        int, typer.Option("--minimum-characters", min=1)
    ] = 40,
    maximum_characters: Annotated[
        int, typer.Option("--maximum-characters", min=40)
    ] = 100_000,
):
    """Prepare a separate technical-review package without approving records."""
    try:
        result = prepare_ingestion_candidates(
            ingestion_id,
            ingestion_root=ingestion_root,
            output_root=output_root,
            minimum_characters=minimum_characters,
            maximum_characters=maximum_characters,
        )
    except (OSError, ValueError, TypeError) as exc:
        typer.echo(f"Candidate preparation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@ingestion_app.command("review-queue")
def review_queue_command(
    ingestion_id: Annotated[str, typer.Option("--ingestion-id")],
    candidate_root: Annotated[Path, typer.Option("--candidate-root")] = Path(
        "data/candidate_reviews"
    ),
    registry: Annotated[Path, typer.Option("--registry")] = Path(
        "data/aviy_corpus/manifests/source_registry.json"
    ),
):
    """Inspect candidate queues and source-rights evidence without changing them."""
    try:
        result = inspect_candidate_review_queue(
            ingestion_id, candidate_root=candidate_root, registry_path=registry
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        typer.echo(f"Review queue failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@ingestion_app.command("review-content")
def review_content_command(
    ingestion_id: Annotated[str, typer.Option("--ingestion-id")],
    record_id: Annotated[str, typer.Option("--record-id")],
    reviewer: Annotated[str, typer.Option("--reviewer")],
    decision: Annotated[str, typer.Option("--decision")],
    notes: Annotated[str, typer.Option("--notes")] = "",
    candidate_root: Annotated[Path, typer.Option("--candidate-root")] = Path(
        "data/candidate_reviews"
    ),
):
    """Append a human content-review decision; this is not corpus approval."""
    try:
        result = record_candidate_review_decision(
            ingestion_id, record_id, review_type="content", decision=decision,
            reviewer=reviewer, notes=notes, candidate_root=candidate_root,
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        typer.echo(f"Content review failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@ingestion_app.command("review-privacy")
def review_privacy_command(
    ingestion_id: Annotated[str, typer.Option("--ingestion-id")],
    record_id: Annotated[str, typer.Option("--record-id")],
    reviewer: Annotated[str, typer.Option("--reviewer")],
    decision: Annotated[str, typer.Option("--decision")],
    notes: Annotated[str, typer.Option("--notes")] = "",
    candidate_root: Annotated[Path, typer.Option("--candidate-root")] = Path(
        "data/candidate_reviews"
    ),
):
    """Append an independent privacy-review decision; this is not clearance."""
    try:
        result = record_candidate_review_decision(
            ingestion_id, record_id, review_type="privacy", decision=decision,
            reviewer=reviewer, notes=notes, candidate_root=candidate_root,
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        typer.echo(f"Privacy review failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@ingestion_app.command("review-audit")
def review_audit_command(
    ingestion_id: Annotated[str, typer.Option("--ingestion-id")],
    candidate_root: Annotated[Path, typer.Option("--candidate-root")] = Path(
        "data/candidate_reviews"
    ),
):
    """Verify and display the append-only candidate review audit history."""
    try:
        result = read_candidate_review_audit(
            ingestion_id, candidate_root=candidate_root
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        typer.echo(f"Review audit failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
