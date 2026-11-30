from __future__ import annotations

import json
from pathlib import Path

import typer

lifecycle_app = typer.Typer(
    name="model",
    help="Aviy model initialization and lifecycle operations.",
)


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
