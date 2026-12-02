from __future__ import annotations

import hashlib
from pathlib import Path
from typing import cast

import pytest
import torch
from torch import nn

from aviy.training import execution
from aviy.training.engine import load_checkpoint, save_checkpoint, train_steps


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _contract(job_id: str = "checkpoint-job") -> execution.TrainingJobContract:
    return execution.TrainingJobContract(
        job_id,
        "supervised_finetuning",
        _digest("dataset"),
        _digest("configuration"),
        _digest("tokenizer"),
    )


def _guard(
    contract: execution.TrainingJobContract,
    *,
    revoked: bool = False,
) -> execution.TrainingExecutionGuard:
    class GuardDouble:
        def __init__(self) -> None:
            self.contract = contract

        def verify(self) -> dict[str, str]:
            if revoked:
                raise PermissionError("authorization revoked")
            return {"status": "valid"}

    return cast(execution.TrainingExecutionGuard, GuardDouble())


def _model_and_optimizer() -> tuple[nn.Linear, torch.optim.AdamW]:
    model = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    return model, optimizer


def test_governed_checkpoint_restores_only_for_exact_job_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AVIY_CHECKPOINT_SIGNING_KEY", "ab" * 32)
    contract = _contract()
    guard = _guard(contract)
    source, source_optimizer = _model_and_optimizer()
    with torch.no_grad():
        source.weight.fill_(0.75)
        source.bias.fill_(0.25)
    checkpoint = tmp_path / "governed.pt"

    digest = save_checkpoint(
        checkpoint,
        model=source,
        optimizer=source_optimizer,
        step=7,
        seed=42,
        metadata={"workflow": {"kind": "test"}},
        execution_guard=guard,
    )
    assert len(digest) == 64

    target, target_optimizer = _model_and_optimizer()
    restored = load_checkpoint(
        checkpoint,
        model=target,
        optimizer=target_optimizer,
        execution_guard=guard,
    )
    assert restored["step"] == 7
    assert torch.equal(target.weight, source.weight)
    assert torch.equal(target.bias, source.bias)


def test_contract_mismatch_is_rejected_before_any_state_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AVIY_CHECKPOINT_SIGNING_KEY", "cd" * 32)
    contract = _contract()
    source, source_optimizer = _model_and_optimizer()
    checkpoint = tmp_path / "bound.pt"
    save_checkpoint(
        checkpoint,
        model=source,
        optimizer=source_optimizer,
        step=3,
        seed=42,
        execution_guard=_guard(contract),
    )

    target, target_optimizer = _model_and_optimizer()
    before = {name: value.detach().clone() for name, value in target.state_dict().items()}
    other_contract = execution.TrainingJobContract(
        contract.job_id,
        contract.stage,
        _digest("different-dataset"),
        contract.training_configuration_fingerprint,
        contract.tokenizer_fingerprint,
    )
    with pytest.raises(PermissionError, match="identity does not match"):
        load_checkpoint(
            checkpoint,
            model=target,
            optimizer=target_optimizer,
            execution_guard=_guard(other_contract),
        )
    assert all(torch.equal(target.state_dict()[key], value) for key, value in before.items())


def test_governed_checkpoint_cannot_be_loaded_without_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AVIY_CHECKPOINT_SIGNING_KEY", "ef" * 32)
    model, optimizer = _model_and_optimizer()
    checkpoint = tmp_path / "guard-required.pt"
    save_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        step=1,
        seed=42,
        execution_guard=_guard(_contract()),
    )

    target, target_optimizer = _model_and_optimizer()
    with pytest.raises(PermissionError, match="requires its execution guard"):
        load_checkpoint(checkpoint, model=target, optimizer=target_optimizer)


def test_resume_rejects_paused_job_without_registered_checkpoint(
    tmp_path: Path,
) -> None:
    registry = execution.TrainingJobRegistry(tmp_path / "missing-checkpoint.sqlite3")
    contract = _contract("missing-checkpoint-job")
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
    registry.transition(
        contract.job_id, expected_state="running", new_state="paused"
    )

    with pytest.raises(ValueError, match="no matching registered checkpoint"):
        registry.verify_resume_checkpoint(
            contract,
            checkpoint_path=tmp_path / "does-not-exist.pt",
            guard=_guard(contract),
        )


def test_registry_requires_authenticated_checkpoint_for_paused_job_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AVIY_CHECKPOINT_SIGNING_KEY", "12" * 32)
    registry = execution.TrainingJobRegistry(tmp_path / "jobs.sqlite3")
    contract = _contract("recoverable-job")
    guard = _guard(contract)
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
    registry.transition(
        contract.job_id, expected_state="running", new_state="checkpointing"
    )

    model, optimizer = _model_and_optimizer()
    checkpoint = tmp_path / "recovery.pt"
    save_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        step=11,
        seed=42,
        execution_guard=guard,
    )
    recorded = registry.record_checkpoint(
        contract, checkpoint_path=checkpoint, guard=guard
    )
    assert recorded.checkpoint_step == 11
    assert recorded.checkpoint_contract_fingerprint == contract.fingerprint
    checkpoint_events = registry.list_events(contract.job_id)
    assert checkpoint_events[-1].event_type == "checkpoint_recorded"
    assert checkpoint_events[-1].checkpoint_digest == recorded.checkpoint_digest
    assert checkpoint_events[-1].checkpoint_step == 11

    registry.transition(
        contract.job_id, expected_state="checkpointing", new_state="paused"
    )
    changed_contract = execution.TrainingJobContract(
        contract.job_id,
        contract.stage,
        contract.dataset_fingerprint,
        _digest("different-configuration"),
        contract.tokenizer_fingerprint,
    )
    with pytest.raises(ValueError, match="no matching registered checkpoint"):
        registry.verify_resume_checkpoint(
            changed_contract,
            checkpoint_path=checkpoint,
            guard=_guard(changed_contract),
        )

    copied_checkpoint = tmp_path / "copied-recovery.pt"
    copied_checkpoint.write_bytes(checkpoint.read_bytes())
    with pytest.raises(PermissionError, match="path does not match"):
        registry.verify_resume_checkpoint(
            contract, checkpoint_path=copied_checkpoint, guard=guard
        )

    revoked_guard = _guard(contract, revoked=True)
    with pytest.raises(PermissionError, match="authorization revoked"):
        registry.verify_resume_checkpoint(
            contract, checkpoint_path=checkpoint, guard=revoked_guard
        )

    original_checkpoint_bytes = checkpoint.read_bytes()
    checkpoint.write_bytes(original_checkpoint_bytes + b"tamper")
    with pytest.raises(PermissionError, match="authentication failed"):
        registry.verify_resume_checkpoint(
            contract, checkpoint_path=checkpoint, guard=guard
        )
    checkpoint.write_bytes(original_checkpoint_bytes)

    payload = registry.verify_resume_checkpoint(
        contract, checkpoint_path=checkpoint, guard=guard
    )
    assert payload["step"] == 11
    resumed_record = registry.get(contract.job_id)
    assert resumed_record is not None
    assert resumed_record.state == "validating"
    assert resumed_record.checkpoint_digest is not None
    resume_events = registry.list_events(contract.job_id)
    assert resume_events[-1].event_type == "resume_reserved"
    assert resume_events[-1].from_state == "paused"
    assert resume_events[-1].to_state == "validating"
    assert resume_events[-1].checkpoint_digest == resumed_record.checkpoint_digest
    assert resume_events[-1].checkpoint_step == 11

    restore_model, restore_optimizer = _model_and_optimizer()
    restored = load_checkpoint(
        checkpoint,
        model=restore_model,
        optimizer=restore_optimizer,
        execution_guard=guard,
        expected_checkpoint_digest=resumed_record.checkpoint_digest,
    )
    assert restored["step"] == 11

    with pytest.raises(PermissionError, match="digest does not match"):
        load_checkpoint(
            checkpoint,
            model=restore_model,
            optimizer=restore_optimizer,
            execution_guard=guard,
            expected_checkpoint_digest=_digest("wrong-checkpoint"),
        )



def test_coordinator_resumes_only_registered_paused_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AVIY_CHECKPOINT_SIGNING_KEY", "34" * 32)
    registry = execution.TrainingJobRegistry(tmp_path / "resume-coordinator.sqlite3")
    contract = _contract("coordinated-resume-job")
    guard = _guard(contract)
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
    registry.transition(
        contract.job_id, expected_state="running", new_state="checkpointing"
    )

    source, source_optimizer = _model_and_optimizer()
    with torch.no_grad():
        source.weight.fill_(0.5)
        source.bias.fill_(0.125)
    checkpoint = tmp_path / "coordinated-resume.pt"
    save_checkpoint(
        checkpoint,
        model=source,
        optimizer=source_optimizer,
        step=13,
        seed=19,
        execution_guard=guard,
    )
    recorded = registry.record_checkpoint(
        contract, checkpoint_path=checkpoint, guard=guard
    )
    registry.transition(
        contract.job_id, expected_state="checkpointing", new_state="paused"
    )

    target, target_optimizer = _model_and_optimizer()

    def restore(expected_digest: str) -> int:
        payload = load_checkpoint(
            checkpoint,
            model=target,
            optimizer=target_optimizer,
            execution_guard=guard,
            expected_checkpoint_digest=expected_digest,
        )
        return int(payload["step"])

    result = execution.TrainingJobCoordinator(registry).execute_resume(
        guard,
        checkpoint_path=checkpoint,
        operation=restore,
    )
    assert result == 13
    completed = registry.get(contract.job_id)
    assert completed is not None
    assert completed.state == "completed"
    assert completed.checkpoint_digest == recorded.checkpoint_digest
    assert torch.equal(target.weight, source.weight)
    assert torch.equal(target.bias, source.bias)
    events = registry.list_events(contract.job_id)
    assert any(event.event_type == "resume_reserved" for event in events)
    assert events[-1].to_state == "completed"


def test_coordinator_and_training_engine_record_checkpoint_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AVIY_CHECKPOINT_SIGNING_KEY", "56" * 32)
    registry = execution.TrainingJobRegistry(tmp_path / "engine-registry.sqlite3")
    contract = _contract("engine-registry-job")
    guard = _guard(contract)
    model = nn.Sequential(nn.Embedding(8, 4), nn.Linear(4, 8))
    batch = (
        torch.tensor([[1, 2]], dtype=torch.long),
        torch.tensor([[2, 3]], dtype=torch.long),
    )
    checkpoint = tmp_path / "engine-registry.pt"

    report = execution.TrainingJobCoordinator(registry).execute(
        guard,
        lambda: train_steps(
            model,
            [batch],
            steps=3,
            learning_rate=0.001,
            device_name="cpu",
            precision="fp32",
            checkpoint_path=checkpoint,
            checkpoint_interval=1,
            execution_guard=guard,
            job_registry=registry,
        ),
    )

    record = registry.get(contract.job_id)
    assert report["global_step"] == 3
    assert record is not None
    assert record.state == "completed"
    assert record.checkpoint_digest is not None
    assert record.checkpoint_step == 3
    assert record.checkpoint_path is not None
    assert Path(record.checkpoint_path).exists()
    assert Path(record.checkpoint_path) != checkpoint
    assert record.checkpoint_contract_fingerprint == contract.fingerprint
    events = registry.list_events(contract.job_id)
    assert any(event.to_state == "checkpointing" for event in events)
    assert sum(event.event_type == "checkpoint_recorded" for event in events) == 3



def test_checkpoint_registration_failure_fails_job_without_accepting_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AVIY_CHECKPOINT_SIGNING_KEY", "78" * 32)
    registry = execution.TrainingJobRegistry(tmp_path / "failed-checkpoint.sqlite3")
    contract = _contract("failed-checkpoint-job")
    guard = _guard(contract)
    model = nn.Sequential(nn.Embedding(8, 4), nn.Linear(4, 8))
    batch = (
        torch.tensor([[1, 2]], dtype=torch.long),
        torch.tensor([[2, 3]], dtype=torch.long),
    )
    checkpoint = tmp_path / "unregistered-checkpoint.pt"

    original_record_checkpoint = registry.record_checkpoint
    registration_calls = 0

    def fail_second_registration(*args, **kwargs):
        nonlocal registration_calls
        registration_calls += 1
        if registration_calls == 2:
            raise OSError("simulated registry failure")
        return original_record_checkpoint(*args, **kwargs)

    monkeypatch.setattr(registry, "record_checkpoint", fail_second_registration)
    with pytest.raises(OSError, match="simulated registry failure"):
        execution.TrainingJobCoordinator(registry).execute(
            guard,
            lambda: train_steps(
                model,
                [batch],
                steps=2,
                learning_rate=0.001,
                device_name="cpu",
                precision="fp32",
                checkpoint_path=checkpoint,
                checkpoint_interval=1,
                execution_guard=guard,
                job_registry=registry,
            ),
        )

    record = registry.get(contract.job_id)
    assert record is not None
    assert record.state == "failed"
    assert record.checkpoint_path is not None
    assert Path(record.checkpoint_path).exists()
    assert record.checkpoint_digest is not None
    assert record.checkpoint_step == 1
    assert record.failure_reason == "OSError: governed execution failed"
    assert len(list(tmp_path.glob("unregistered-checkpoint.step-*.pt"))) == 2



def test_caught_interrupt_pauses_only_when_registered_checkpoint_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AVIY_CHECKPOINT_SIGNING_KEY", "90" * 32)
    registry = execution.TrainingJobRegistry(tmp_path / "interrupt-checkpoint.sqlite3")
    contract = _contract("interrupt-with-checkpoint")
    guard = _guard(contract)
    model, optimizer = _model_and_optimizer()
    checkpoint = tmp_path / "interrupt-checkpoint.pt"

    def interrupt_after_checkpoint() -> None:
        registry.transition(
            contract.job_id,
            expected_state="running",
            new_state="checkpointing",
        )
        save_checkpoint(
            checkpoint,
            model=model,
            optimizer=optimizer,
            step=5,
            seed=42,
            execution_guard=guard,
        )
        registry.record_checkpoint(
            contract,
            checkpoint_path=checkpoint,
            guard=guard,
        )
        registry.transition(
            contract.job_id,
            expected_state="checkpointing",
            new_state="running",
        )
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        execution.TrainingJobCoordinator(registry).execute(
            guard,
            interrupt_after_checkpoint,
        )

    record = registry.get(contract.job_id)
    assert record is not None
    assert record.state == "paused"
    assert record.checkpoint_step == 5
    assert record.checkpoint_digest is not None
    assert record.failure_reason is None
