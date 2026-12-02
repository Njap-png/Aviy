from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import typer

if TYPE_CHECKING:
    from aviy.training.execution import TrainingJobRegistry

lifecycle_app = typer.Typer(
    name="model",
    help="Aviy model initialization and lifecycle operations.",
)



def _training_job_registry() -> TrainingJobRegistry:
    from aviy.training.execution import TrainingJobRegistry

    database = Path(
        os.environ.get("AVIY_TRAINING_JOB_DB", "data/aviy_training_jobs.sqlite3")
    )
    return TrainingJobRegistry(database)


@lifecycle_app.command("jobs")
def list_training_jobs(
    limit: int = typer.Option(100, "--limit", min=1, max=1000),
) -> None:
    """List recent governed training jobs without changing their state."""
    try:
        records = _training_job_registry().list_jobs(limit=limit)
        typer.echo(json.dumps([asdict(record) for record in records], indent=2))
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        typer.echo(f"Training job listing failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@lifecycle_app.command("stale")
def list_stale_training_jobs(
    stale_before: str = typer.Option(..., "--stale-before"),
    limit: int = typer.Option(100, "--limit", min=1, max=1000),
) -> None:
    """Assess old non-terminal jobs; this never infers process death or mutates state."""
    try:
        cutoff = datetime.fromisoformat(stale_before.replace("Z", "+00:00"))
        records = _training_job_registry().list_stale_job_assessments(
            stale_before=cutoff,
            limit=limit,
        )
        typer.echo(json.dumps([asdict(record) for record in records], indent=2))
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"Stale-job assessment failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@lifecycle_app.command("pause-job")
def pause_training_job(
    job_id: str = typer.Argument(...),
    expected_state: str = typer.Option(..., "--expected-state"),
    confirm_process_stopped: bool = typer.Option(
        False, "--confirm-process-stopped"
    ),
) -> None:
    """Operator-pause a job only after confirming its process is no longer running."""
    if expected_state not in {"running", "checkpointing"}:
        typer.echo("Expected state must be running or checkpointing.", err=True)
        raise typer.Exit(code=2)
    if confirm_process_stopped is not True:
        typer.echo(
            "Refusing to pause: pass --confirm-process-stopped only after "
            "independently confirming the training process has stopped.",
            err=True,
        )
        raise typer.Exit(code=2)
    try:
        record = _training_job_registry().pause_for_operator(
            job_id,
            expected_state=cast(Literal["running", "checkpointing"], expected_state),
            confirmed_process_stopped=confirm_process_stopped,
        )
        typer.echo(json.dumps(asdict(record), indent=2))
    except (ValueError, PermissionError, OSError, RuntimeError, sqlite3.Error) as exc:
        typer.echo(f"Operator pause rejected: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@lifecycle_app.command("initialize")
def initialize(
    output: Path = typer.Option(..., "--output"),  # noqa: B008
    seed: int = typer.Option(42, "--seed", min=0),
    model_config_path: Path | None = typer.Option(  # noqa: B008
        None, "--model-config", exists=True, dir_okay=False
    ),
) -> None:
    """Create a fresh, reproducible Aviy Base random initialization."""
    from aviy.models.base_model import AviyBaseLM, BaseModelConfig
    from aviy.training.initialization import (
        FORMAT,
        save_random_initialization,
        seed_model_initialization,
    )

    try:
        config_data = {}
        if model_config_path is not None:
            config_data = json.loads(model_config_path.read_text(encoding="utf-8"))
            if not isinstance(config_data, dict):
                raise ValueError("Model configuration must be a JSON object")
        config = BaseModelConfig(**config_data)
        if config.pretrained_weights is not False:
            raise ValueError("Aviy Base initialization requires pretrained_weights=false")

        seed_model_initialization(seed)
        model = AviyBaseLM(config)
        digest = save_random_initialization(model, output, seed)
        typer.echo(json.dumps({
            "status": "created",
            "format": FORMAT,
            "path": str(output),
            "sha256": digest,
            "seed": seed,
            "pretrained_weights": False,
        }, indent=2))
    except (ValueError, TypeError, PermissionError, OSError, KeyError) as exc:
        typer.echo(f"Initialization rejected: {exc}", err=True)
        raise typer.Exit(code=1) from exc
