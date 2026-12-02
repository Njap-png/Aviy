from __future__ import annotations

import hashlib
import json

from typer.testing import CliRunner

from aviy.training import execution
from aviy.training.lifecycle_cli import lifecycle_app


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _running_job(registry: execution.TrainingJobRegistry, job_id: str) -> None:
    contract = execution.TrainingJobContract(
        job_id,
        "tokenizer_training",
        _digest("dataset"),
        _digest("configuration"),
    )
    registry.register(contract)
    registry.transition(
        job_id,
        expected_state="authorized_not_started",
        new_state="validating",
    )
    registry.transition(
        job_id,
        expected_state="validating",
        new_state="queued",
    )
    registry.transition(
        job_id,
        expected_state="queued",
        new_state="running",
    )


def test_jobs_command_lists_registry_records(tmp_path, monkeypatch) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "cli-jobs.sqlite3")
    _running_job(registry, "cli-job")
    monkeypatch.setattr(
        "aviy.training.lifecycle_cli._training_job_registry",
        lambda: registry,
    )

    result = CliRunner().invoke(lifecycle_app, ["jobs", "--limit", "10"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert len(payload) == 1
    assert payload[0]["job_id"] == "cli-job"
    assert payload[0]["state"] == "running"


def test_pause_job_command_requires_explicit_confirmation(
    tmp_path, monkeypatch
) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "cli-pause.sqlite3")
    _running_job(registry, "cli-pause-job")
    monkeypatch.setattr(
        "aviy.training.lifecycle_cli._training_job_registry",
        lambda: registry,
    )

    runner = CliRunner()
    rejected = runner.invoke(
        lifecycle_app,
        ["pause-job", "cli-pause-job", "--expected-state", "running"],
    )
    assert rejected.exit_code == 2
    current = registry.get("cli-pause-job")
    assert current is not None
    assert current.state == "running"

    accepted = runner.invoke(
        lifecycle_app,
        [
            "pause-job",
            "cli-pause-job",
            "--expected-state",
            "running",
            "--confirm-process-stopped",
        ],
    )
    assert accepted.exit_code == 0, accepted.output
    paused = registry.get("cli-pause-job")
    assert paused is not None
    assert paused.state == "paused"


def test_stale_command_requires_timezone_aware_cutoff(
    tmp_path, monkeypatch
) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "cli-stale.sqlite3")
    monkeypatch.setattr(
        "aviy.training.lifecycle_cli._training_job_registry",
        lambda: registry,
    )

    result = CliRunner().invoke(
        lifecycle_app,
        ["stale", "--stale-before", "2026-12-01T00:00:00"],
    )

    assert result.exit_code == 1
    assert "timezone-aware" in result.output
