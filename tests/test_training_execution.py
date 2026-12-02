from __future__ import annotations

import hashlib
from typing import cast

import pytest

from aviy.training import execution


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def test_job_contract_rejects_invalid_stage_and_fingerprints() -> None:
    with pytest.raises(ValueError, match="Unsupported training stage"):
        execution.TrainingJobContract(
            "job-1", cast(execution.TrainingStage, "unknown"), _digest("data"), _digest("config")
        )

    with pytest.raises(ValueError, match="SHA-256"):
        execution.TrainingJobContract("job-1", "supervised_finetuning", "bad", _digest("config"))


def test_registry_registers_and_transitions_atomically(tmp_path) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "jobs.sqlite3")
    contract = execution.TrainingJobContract(
        "job-1", "supervised_finetuning", _digest("data"), _digest("config")
    )

    record = registry.register(contract)
    assert record.state == "authorized_not_started"
    assert record.contract_fingerprint == contract.fingerprint

    validating = registry.transition(
        "job-1", expected_state="authorized_not_started", new_state="validating"
    )
    assert validating.state == "validating"

    queued = registry.transition(
        "job-1", expected_state="validating", new_state="queued"
    )
    assert queued.state == "queued"

    running = registry.transition(
        "job-1", expected_state="queued", new_state="running"
    )
    assert running.state == "running"

    with pytest.raises(ValueError, match="already registered"):
        registry.register(contract)


def test_registry_rejects_illegal_or_stale_transitions(tmp_path) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "jobs.sqlite3")
    registry.register(
        execution.TrainingJobContract(
            "job-2", "tokenizer_training", _digest("data"), _digest("config")
        )
    )

    with pytest.raises(ValueError, match="Illegal"):
        registry.transition(
            "job-2", expected_state="authorized_not_started", new_state="running"
        )

    registry.transition(
        "job-2", expected_state="authorized_not_started", new_state="validating"
    )
    with pytest.raises(ValueError, match="missing or its state changed"):
        registry.transition(
            "job-2", expected_state="authorized_not_started", new_state="validating"
        )


def test_failed_state_requires_a_reason(tmp_path) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "jobs.sqlite3")
    registry.register(
        execution.TrainingJobContract(
            "job-3", "tokenizer_training", _digest("data"), _digest("config")
        )
    )
    registry.transition(
        "job-3", expected_state="authorized_not_started", new_state="validating"
    )
    with pytest.raises(ValueError, match="failure reason is required"):
        registry.transition(
            "job-3", expected_state="validating", new_state="failed"
        )

    failed = registry.transition(
        "job-3",
        expected_state="validating",
        new_state="failed",
        failure_reason="authorization check failed",
    )
    assert failed.state == "failed"
    assert failed.failure_reason == "authorization check failed"


def test_execution_guard_rechecks_authorization_each_time(monkeypatch) -> None:
    calls = {"dataset": 0, "authorization": 0, "fingerprint": 0}

    monkeypatch.setattr(execution, "is_training_authorization_handle", lambda value: True)
    monkeypatch.setattr(
        execution,
        "fingerprint_prepared_dataset",
        lambda dataset: _digest("data"),
    )

    def validate(dataset, authorization):
        calls["dataset"] += 1

    def verify(authorization, *, expected_scope):
        calls["authorization"] += 1
        return {"approval_id": "approval-1", "status": "valid"}

    monkeypatch.setattr(execution, "validate_training_dataset", validate)
    monkeypatch.setattr(execution, "require_training_authorization", verify)

    contract = execution.TrainingJobContract(
        "job-4", "supervised_finetuning", _digest("data"), _digest("config"), _digest("tokenizer")
    )
    scope = execution.TrainingApprovalScope(
        stage="supervised_finetuning",
        dataset_fingerprint=_digest("data"),
        source_registry_fingerprint=_digest("registry"),
        corpus_manifest_fingerprint=_digest("manifest"),
        tokenizer_fingerprint=_digest("tokenizer"),
        training_configuration_fingerprint=_digest("config"),
    )
    guard = execution.TrainingExecutionGuard(
        contract=contract,
        dataset=object(),
        authorization=object(),
        expected_scope=scope,
    )

    assert guard.verify()["status"] == "valid"
    assert guard.verify()["status"] == "valid"
    assert calls == {"dataset": 2, "authorization": 2, "fingerprint": 0}


def test_execution_guard_rejects_changed_dataset(monkeypatch) -> None:
    monkeypatch.setattr(execution, "is_training_authorization_handle", lambda value: True)
    monkeypatch.setattr(execution, "fingerprint_prepared_dataset", lambda dataset: _digest("changed"))

    contract = execution.TrainingJobContract(
        "job-5", "supervised_finetuning", _digest("original"), _digest("config")
    )
    scope = execution.TrainingApprovalScope(
        stage="supervised_finetuning",
        dataset_fingerprint=_digest("original"),
        source_registry_fingerprint=_digest("registry"),
        corpus_manifest_fingerprint=_digest("manifest"),
        tokenizer_fingerprint=None,
        training_configuration_fingerprint=_digest("config"),
    )

    with pytest.raises(PermissionError, match="fingerprint does not match"):
        execution.TrainingExecutionGuard(
            contract=contract,
            dataset=object(),
            authorization=object(),
            expected_scope=scope,
        )



def _coordinator_guard(
    contract: execution.TrainingJobContract,
    *,
    fail_on: int | None = None,
) -> tuple[execution.TrainingExecutionGuard, dict[str, int]]:
    calls = {"verify": 0}

    class GuardDouble:
        def __init__(self) -> None:
            self.contract = contract

        def verify(self) -> dict[str, str]:
            calls["verify"] += 1
            if calls["verify"] == fail_on:
                raise PermissionError("authorization revoked")
            return {"status": "valid"}

    return cast(execution.TrainingExecutionGuard, GuardDouble()), calls


def test_job_coordinator_executes_and_persists_completed_lifecycle(tmp_path) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "coordinator.sqlite3")
    coordinator = execution.TrainingJobCoordinator(registry)
    contract = execution.TrainingJobContract(
        "coordinated-job",
        "supervised_finetuning",
        _digest("data"),
        _digest("config"),
        _digest("tokenizer"),
    )
    guard, calls = _coordinator_guard(contract)

    result = coordinator.execute(guard, lambda: {"trained_steps": 3})

    assert result == {"trained_steps": 3}
    assert calls["verify"] == 4
    record = registry.get(contract.job_id)
    assert record is not None
    assert record.state == "completed"
    assert record.failure_reason is None


def test_job_coordinator_records_operation_failure_without_leaking_message(
    tmp_path,
) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "failed-job.sqlite3")
    coordinator = execution.TrainingJobCoordinator(registry)
    contract = execution.TrainingJobContract(
        "failing-job", "tokenizer_training", _digest("data"), _digest("config")
    )
    guard, _ = _coordinator_guard(contract)

    def fail() -> None:
        raise RuntimeError("sensitive path or credential must not be persisted")

    with pytest.raises(RuntimeError, match="sensitive path"):
        coordinator.execute(guard, fail)

    record = registry.get(contract.job_id)
    assert record is not None
    assert record.state == "failed"
    assert record.failure_reason == "RuntimeError: governed execution failed"
    assert "sensitive path" not in record.failure_reason


def test_job_coordinator_fails_closed_before_running_when_authorization_revoked(
    tmp_path,
) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "revoked-job.sqlite3")
    coordinator = execution.TrainingJobCoordinator(registry)
    contract = execution.TrainingJobContract(
        "revoked-job", "base_pretraining", _digest("data"), _digest("config")
    )
    guard, calls = _coordinator_guard(contract, fail_on=3)
    operation_called = False

    def operation() -> None:
        nonlocal operation_called
        operation_called = True

    with pytest.raises(PermissionError, match="authorization revoked"):
        coordinator.execute(guard, operation)

    assert calls["verify"] == 3
    assert operation_called is False
    record = registry.get(contract.job_id)
    assert record is not None
    assert record.state == "failed"



def test_job_coordinator_does_not_register_without_initial_authorization(
    tmp_path,
) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "unapproved-job.sqlite3")
    coordinator = execution.TrainingJobCoordinator(registry)
    contract = execution.TrainingJobContract(
        "unapproved-job",
        "supervised_finetuning",
        _digest("data"),
        _digest("config"),
    )
    guard, calls = _coordinator_guard(contract, fail_on=1)

    with pytest.raises(PermissionError, match="authorization revoked"):
        coordinator.execute(guard, lambda: pytest.fail("operation must not run"))

    assert calls["verify"] == 1
    assert registry.get(contract.job_id) is None
