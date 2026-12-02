from __future__ import annotations

import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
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


def test_registry_lists_jobs_in_deterministic_bounded_order(tmp_path) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "listed-jobs.sqlite3")
    for job_id in ("job-c", "job-a", "job-b"):
        registry.register(
            execution.TrainingJobContract(
                job_id, "tokenizer_training", _digest("data"), _digest("config")
            )
        )

    with sqlite3.connect(registry.database) as connection:
        connection.execute(
            "UPDATE training_jobs SET updated_at = ?",
            ("2026-01-01T00:00:00+00:00",),
        )

    records = registry.list_jobs()
    assert [record.job_id for record in records] == ["job-a", "job-b", "job-c"]
    assert len(registry.list_jobs(limit=2)) == 2
    assert registry.list_jobs(limit=2) == records[:2]


@pytest.mark.parametrize("limit", [0, -1, 1001, True, 1.5])
def test_registry_list_jobs_rejects_invalid_limits(tmp_path, limit) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "invalid-list-limit.sqlite3")
    with pytest.raises(ValueError, match="between 1 and 1000"):
        registry.list_jobs(limit=limit)


@pytest.mark.parametrize("interruption", [KeyboardInterrupt(), SystemExit(2)])
def test_job_coordinator_persists_python_interruptions_and_reraises(
    tmp_path, interruption
) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "interrupted-job.sqlite3")
    coordinator = execution.TrainingJobCoordinator(registry)
    contract = execution.TrainingJobContract(
        "interrupted-job", "tokenizer_training", _digest("data"), _digest("config")
    )
    guard, _ = _coordinator_guard(contract)

    def interrupt() -> None:
        raise interruption

    with pytest.raises(type(interruption)):
        coordinator.execute(guard, interrupt)

    record = registry.get(contract.job_id)
    assert record is not None
    assert record.state == "failed"
    assert record.failure_reason == (
        f"{type(interruption).__name__}: governed execution interrupted"
    )


def test_job_coordinator_preserves_original_error_if_registry_finalization_fails(
    tmp_path, monkeypatch
) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "finalization-failure.sqlite3")
    coordinator = execution.TrainingJobCoordinator(registry)
    contract = execution.TrainingJobContract(
        "finalization-failure-job",
        "tokenizer_training",
        _digest("data"),
        _digest("config"),
    )
    guard, _ = _coordinator_guard(contract)
    original_transition = registry.transition

    def fail_terminal_transition(
        job_id, *, expected_state, new_state, failure_reason=None
    ):
        if new_state == "failed":
            raise OSError("registry unavailable")
        return original_transition(
            job_id,
            expected_state=expected_state,
            new_state=new_state,
            failure_reason=failure_reason,
        )

    monkeypatch.setattr(registry, "transition", fail_terminal_transition)

    def fail_operation() -> None:
        raise RuntimeError("original operation failure")

    with pytest.raises(RuntimeError, match="original operation failure"):
        coordinator.execute(guard, fail_operation)

    record = registry.get(contract.job_id)
    assert record is not None
    assert record.state == "running"



def test_registry_events_track_registration_and_successful_transitions_atomically(
    tmp_path,
) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "job-events.sqlite3")
    contract = execution.TrainingJobContract(
        "event-job", "tokenizer_training", _digest("data"), _digest("config")
    )

    registry.register(contract)
    registry.transition(
        contract.job_id,
        expected_state="authorized_not_started",
        new_state="validating",
    )
    with pytest.raises(ValueError, match="missing or its state changed"):
        registry.transition(
            contract.job_id,
            expected_state="authorized_not_started",
            new_state="validating",
        )
    registry.transition(
        contract.job_id, expected_state="validating", new_state="queued"
    )

    events = registry.list_events(contract.job_id)
    assert [event.event_type for event in events] == [
        "job_registered",
        "state_transition",
        "state_transition",
    ]
    assert [(event.from_state, event.to_state) for event in events] == [
        (None, "authorized_not_started"),
        ("authorized_not_started", "validating"),
        ("validating", "queued"),
    ]
    assert [event.event_id for event in events] == sorted(
        event.event_id for event in events
    )
    assert registry.list_events(contract.job_id, limit=2) == events[:2]


@pytest.mark.parametrize("limit", [0, -1, 1001, True, 1.5])
def test_registry_list_events_rejects_invalid_limits(tmp_path, limit) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "invalid-event-limit.sqlite3")
    with pytest.raises(ValueError, match="between 1 and 1000"):
        registry.list_events("job-id", limit=limit)


def test_registry_list_events_rejects_empty_job_id(tmp_path) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "empty-event-job.sqlite3")
    with pytest.raises(ValueError, match="job_id must be a non-empty string"):
        registry.list_events(" ")


def test_concurrent_state_transition_creates_exactly_one_event(tmp_path) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "concurrent-events.sqlite3")
    contract = execution.TrainingJobContract(
        "concurrent-event-job",
        "tokenizer_training",
        _digest("data"),
        _digest("config"),
    )
    registry.register(contract)

    def transition() -> str:
        try:
            registry.transition(
                contract.job_id,
                expected_state="authorized_not_started",
                new_state="validating",
            )
            return "committed"
        except ValueError:
            return "stale"

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(lambda _: transition(), range(2)))

    assert sorted(outcomes) == ["committed", "stale"]
    events = registry.list_events(contract.job_id)
    assert len(events) == 2
    assert events[-1].from_state == "authorized_not_started"
    assert events[-1].to_state == "validating"


def test_transition_and_event_roll_back_together_when_event_insert_fails(
    tmp_path, monkeypatch
) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "event-rollback.sqlite3")
    contract = execution.TrainingJobContract(
        "event-rollback-job",
        "tokenizer_training",
        _digest("data"),
        _digest("config"),
    )
    registry.register(contract)
    original_events = registry.list_events(contract.job_id)

    def fail_event_insert(*args, **kwargs) -> None:
        raise sqlite3.OperationalError("simulated event storage failure")

    monkeypatch.setattr(registry, "_insert_event", fail_event_insert)
    with pytest.raises(sqlite3.OperationalError, match="simulated event storage failure"):
        registry.transition(
            contract.job_id,
            expected_state="authorized_not_started",
            new_state="validating",
        )

    record = registry.get(contract.job_id)
    assert record is not None
    assert record.state == "authorized_not_started"
    assert registry.list_events(contract.job_id) == original_events


def test_legacy_registry_migration_does_not_invent_historical_events(tmp_path) -> None:
    database = tmp_path / "legacy-jobs.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE training_jobs (
                job_id TEXT PRIMARY KEY,
                stage TEXT NOT NULL,
                dataset_fingerprint TEXT NOT NULL,
                training_configuration_fingerprint TEXT NOT NULL,
                tokenizer_fingerprint TEXT,
                contract_fingerprint TEXT NOT NULL,
                state TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                failure_reason TEXT,
                checkpoint_digest TEXT,
                checkpoint_step INTEGER,
                checkpoint_contract_fingerprint TEXT
            )
            """
        )
        connection.execute(
            """
            INSERT INTO training_jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-job",
                "tokenizer_training",
                _digest("data"),
                _digest("config"),
                None,
                _digest("contract"),
                "paused",
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                None,
                None,
                None,
                None,
            ),
        )

    registry = execution.TrainingJobRegistry(database)
    legacy = registry.get("legacy-job")
    assert legacy is not None
    assert legacy.state == "paused"
    assert registry.list_events("legacy-job") == ()

    new_contract = execution.TrainingJobContract(
        "new-job", "tokenizer_training", _digest("data"), _digest("config")
    )
    registry.register(new_contract)
    assert [event.event_type for event in registry.list_events("new-job")] == [
        "job_registered"
    ]


def test_stale_job_assessment_is_read_only_and_classifies_recovery_paths(
    tmp_path,
) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "stale-assessments.sqlite3")

    def create_job(job_id: str, final_state: str) -> execution.TrainingJobContract:
        contract = execution.TrainingJobContract(
            job_id, "tokenizer_training", _digest("data"), _digest("config")
        )
        registry.register(contract)
        if final_state == "authorized_not_started":
            return contract
        registry.transition(
            job_id, expected_state="authorized_not_started", new_state="validating"
        )
        if final_state == "validating":
            return contract
        registry.transition(job_id, expected_state="validating", new_state="queued")
        if final_state == "queued":
            return contract
        registry.transition(job_id, expected_state="queued", new_state="running")
        if final_state == "running":
            return contract
        registry.transition(job_id, expected_state="running", new_state="checkpointing")
        if final_state == "checkpointing":
            return contract
        registry.transition(
            job_id, expected_state="checkpointing", new_state="paused"
        )
        return contract

    running = create_job("old-running", "running")
    paused_ready = create_job("old-paused-ready", "paused")
    paused_missing = create_job("old-paused-missing", "paused")
    fresh = create_job("fresh-running", "running")
    terminal = create_job("old-terminal", "running")
    registry.transition(
        terminal.job_id, expected_state="running", new_state="evaluating"
    )
    registry.transition(
        terminal.job_id, expected_state="evaluating", new_state="completed"
    )

    with sqlite3.connect(registry.database) as connection:
        connection.execute(
            "UPDATE training_jobs SET updated_at = ? WHERE job_id != ?",
            ("2025-12-01T00:00:00.000000+00:00", fresh.job_id),
        )
        connection.execute(
            "UPDATE training_jobs SET updated_at = ? WHERE job_id = ?",
            ("2026-02-01T00:00:00.000000+00:00", fresh.job_id),
        )
        connection.execute(
            """
            UPDATE training_jobs
            SET checkpoint_path = ?, checkpoint_digest = ?, checkpoint_step = ?,
                checkpoint_contract_fingerprint = ?
            WHERE job_id = ?
            """,
            (
                "checkpoint.pt",
                _digest("checkpoint"),
                17,
                paused_ready.fingerprint,
                paused_ready.job_id,
            ),
        )

    before_states = {
        record.job_id: record.state for record in registry.list_jobs(limit=100)
    }
    before_events = {
        job_id: registry.list_events(job_id)
        for job_id in (
            running.job_id,
            paused_ready.job_id,
            paused_missing.job_id,
            fresh.job_id,
            terminal.job_id,
        )
    }

    assessments = registry.list_stale_job_assessments(
        stale_before=datetime(2026, 1, 1, tzinfo=UTC)
    )
    by_id = {item.job_id: item for item in assessments}

    assert [item.job_id for item in assessments] == [
        "old-paused-missing",
        "old-paused-ready",
        "old-running",
    ]
    assert set(by_id) == {
        running.job_id,
        paused_ready.job_id,
        paused_missing.job_id,
    }
    assert by_id[running.job_id].recovery_status == "operator_review_required"
    assert by_id[paused_ready.job_id].checkpoint_registered is True
    assert (
        by_id[paused_ready.job_id].recovery_status
        == "paused_checkpoint_requires_verification"
    )
    assert by_id[paused_missing.job_id].checkpoint_registered is False
    assert (
        by_id[paused_missing.job_id].recovery_status
        == "paused_checkpoint_missing"
    )
    assert by_id[running.job_id].latest_event_type == "state_transition"
    assert registry.list_stale_job_assessments(
        stale_before=datetime(2026, 1, 1, tzinfo=UTC), limit=2
    ) == assessments[:2]

    after_states = {
        record.job_id: record.state for record in registry.list_jobs(limit=100)
    }
    after_events = {
        job_id: registry.list_events(job_id)
        for job_id in before_events
    }
    assert after_states == before_states
    assert after_events == before_events
    terminal_record = registry.get(terminal.job_id)
    assert terminal_record is not None
    assert terminal_record.state == "completed"


def test_stale_job_assessment_rejects_naive_cutoff_and_invalid_limit(tmp_path) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "stale-validation.sqlite3")
    with pytest.raises(ValueError, match="timezone-aware"):
        registry.list_stale_job_assessments(
            stale_before=datetime(2026, 1, 1)
        )
    with pytest.raises(ValueError, match="between 1 and 1000"):
        registry.list_stale_job_assessments(
            stale_before=datetime(2026, 1, 1, tzinfo=UTC), limit=True
        )



def test_operator_pause_requires_explicit_process_stopped_confirmation(tmp_path) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "operator-pause.sqlite3")
    contract = execution.TrainingJobContract(
        "operator-pause-job",
        "tokenizer_training",
        _digest("pause-data"),
        _digest("pause-config"),
    )
    registry.register(contract)
    registry.transition(
        contract.job_id,
        expected_state="authorized_not_started",
        new_state="validating",
    )
    registry.transition(
        contract.job_id, expected_state="validating", new_state="queued"
    )
    registry.transition(
        contract.job_id, expected_state="queued", new_state="running"
    )

    with pytest.raises(PermissionError, match="confirmation is required"):
        registry.pause_for_operator(
            contract.job_id,
            expected_state="running",
            confirmed_process_stopped=False,
        )

    paused = registry.pause_for_operator(
        contract.job_id,
        expected_state="running",
        confirmed_process_stopped=True,
    )
    assert paused.state == "paused"
    events = registry.list_events(contract.job_id)
    assert events[-1].from_state == "running"
    assert events[-1].to_state == "paused"


def test_operator_pause_uses_expected_state_to_reject_races(tmp_path) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "operator-pause-race.sqlite3")
    contract = execution.TrainingJobContract(
        "operator-pause-race-job",
        "tokenizer_training",
        _digest("pause-race-data"),
        _digest("pause-race-config"),
    )
    registry.register(contract)
    registry.transition(
        contract.job_id,
        expected_state="authorized_not_started",
        new_state="validating",
    )
    with pytest.raises(ValueError, match="state changed concurrently"):
        registry.pause_for_operator(
            contract.job_id,
            expected_state="running",
            confirmed_process_stopped=True,
        )
