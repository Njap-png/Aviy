"""Reproducible causal language-model training engine for CPU and CUDA."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import random
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from aviy.math.reproducibility import get_device, set_seed
from aviy.training.checkpoints import (
    atomic_save_checkpoint,
    load_legacy_checkpoint,
    load_verified_checkpoint,
    versioned_checkpoint_path,
)
from aviy.training.execution import TrainingExecutionGuard, TrainingJobRegistry
from aviy.training.schedules import warmup_cosine_scheduler


def resource_report(device: torch.device) -> dict[str, object]:
    report: dict[str, object] = {
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        report["cuda_name"] = torch.cuda.get_device_name(device)
        report["cuda_allocated_bytes"] = torch.cuda.memory_allocated(device)
        report["cuda_reserved_bytes"] = torch.cuda.memory_reserved(device)
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    return report


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    seed: int,
    scaler: Any = None,
    metadata: dict[str, Any] | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    execution_guard: TrainingExecutionGuard | None = None,
) -> str:
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("Checkpoint step cannot be negative.")

    checkpoint_metadata = dict(metadata) if metadata is not None else {}
    if execution_guard is None and "aviy_execution" in checkpoint_metadata:
        raise ValueError("Governed checkpoint metadata requires an execution guard")
    if execution_guard is not None:
        execution_guard.verify()
        if "aviy_execution" in checkpoint_metadata:
            raise ValueError("Checkpoint metadata cannot override the governed job binding")
        contract = execution_guard.contract
        checkpoint_metadata["aviy_execution"] = {
            "job_id": contract.job_id,
            "stage": contract.stage,
            "dataset_fingerprint": contract.dataset_fingerprint,
            "training_configuration_fingerprint": (
                contract.training_configuration_fingerprint
            ),
            "tokenizer_fingerprint": contract.tokenizer_fingerprint,
            "contract_fingerprint": contract.fingerprint,
        }

    payload = {
        "format": "aviy-checkpoint-v2",
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else {},
        "scheduler": scheduler.state_dict() if scheduler is not None else {},
        "step": step,
        "seed": seed,
        "metadata": checkpoint_metadata,
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None,
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "model_config": (
            dataclasses.asdict(model.config)  # type: ignore[arg-type]
            if dataclasses.is_dataclass(getattr(model, "config", None))
            else dict(vars(model.config))
            if getattr(model, "config", None) is not None
            and hasattr(model.config, "__dict__")
            else {}
        ),
        "optimizer_class": (
            f"{type(optimizer).__module__}.{type(optimizer).__qualname__}"
        ),
    }
    digest = atomic_save_checkpoint(path, payload)
    if execution_guard is not None:
        # A revocation during serialization leaves an authenticated but
        # unusable artifact; it is never returned as an accepted checkpoint.
        execution_guard.verify()
    return digest


def migrate_legacy_checkpoint(
    source: str | Path,
    destination: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    trust_legacy_checkpoint: bool = False,
) -> None:
    """Migrate a locally verified v1 checkpoint after explicit operator trust.

    Historical files are loaded with weights-only deserialization. Their old
    colocated digest is checked for corruption, never treated as authenticity.
    """
    legacy = load_legacy_checkpoint(
        source, trust_legacy_checkpoint=trust_legacy_checkpoint
    )
    if type(optimizer) is not torch.optim.AdamW:
        raise ValueError("Legacy Aviy checkpoints can only migrate into AdamW.")
    expected_state = model.state_dict()
    legacy_state = legacy["model"]
    if legacy_state.keys() != expected_state.keys():
        raise ValueError("Legacy checkpoint tensor names do not match the model.")
    for name, expected in expected_state.items():
        value = legacy_state[name]
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"Legacy checkpoint tensor is incompatible: {name}.")

    legacy_groups = legacy["optimizer"]["param_groups"]
    active_groups = optimizer.param_groups
    if len(legacy_groups) != len(active_groups):
        raise ValueError("Legacy optimizer parameter groups are incompatible.")
    for old_group, active_group in zip(legacy_groups, active_groups, strict=True):
        if (
            not isinstance(old_group, dict)
            or not isinstance(old_group.get("params"), list)
            or len(old_group["params"]) != len(active_group["params"])
        ):
            raise ValueError("Legacy optimizer parameter layout is incompatible.")

    config = getattr(model, "config", None)
    if dataclasses.is_dataclass(config):
        model_config = dataclasses.asdict(config)  # type: ignore[arg-type]
    elif config is not None and hasattr(config, "__dict__"):
        model_config = dict(vars(config))
    else:
        model_config = {}
    migrated = dict(legacy)
    migrated.update(
        {
            "format": "aviy-checkpoint-v2",
            "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
            "model_config": model_config,
            "optimizer_class": (
                f"{type(optimizer).__module__}.{type(optimizer).__qualname__}"
            ),
        }
    )
    atomic_save_checkpoint(destination, migrated)


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any = None,
    map_location: str | torch.device = "cpu",
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    expected_precision: str | None = None,
    expected_metadata: dict[str, Any] | None = None,
    execution_guard: TrainingExecutionGuard | None = None,
    expected_checkpoint_digest: str | None = None,
) -> dict[str, Any]:
    payload = load_verified_checkpoint(
        path,
        map_location=map_location,
        expected_digest=expected_checkpoint_digest,
    )
    checkpoint_metadata = payload.get("metadata")
    if not isinstance(checkpoint_metadata, dict):
        raise TypeError("Checkpoint metadata must be a dictionary.")
    governed_binding = checkpoint_metadata.get("aviy_execution")
    if execution_guard is None:
        if governed_binding is not None:
            raise PermissionError("A governed checkpoint requires its execution guard")
    else:
        contract = execution_guard.contract
        expected_binding = {
            "job_id": contract.job_id,
            "stage": contract.stage,
            "dataset_fingerprint": contract.dataset_fingerprint,
            "training_configuration_fingerprint": (
                contract.training_configuration_fingerprint
            ),
            "tokenizer_fingerprint": contract.tokenizer_fingerprint,
            "contract_fingerprint": contract.fingerprint,
        }
        if governed_binding != expected_binding:
            raise PermissionError("Checkpoint job-contract identity does not match")
        # Authentication and immutable identity are checked before live
        # authorization, and all three precede any state_dict restoration.
        execution_guard.verify()

    expected_model_class = f"{type(model).__module__}.{type(model).__qualname__}"
    if payload["model_class"] != expected_model_class:
        raise ValueError("Checkpoint model type does not match the active model.")
    config = getattr(model, "config", None)
    expected_config = (
        dataclasses.asdict(config)  # type: ignore[arg-type]
        if dataclasses.is_dataclass(config)
        else dict(vars(config)) if config is not None and hasattr(config, "__dict__") else {}
    )
    if payload["model_config"] != expected_config:
        raise ValueError("Checkpoint model configuration is incompatible.")
    expected_optimizer = (
        f"{type(optimizer).__module__}.{type(optimizer).__qualname__}"
    )
    if payload["optimizer_class"] != expected_optimizer:
        raise ValueError("Checkpoint optimizer type is incompatible.")

    model_state = payload["model"]
    expected_state = model.state_dict()
    if model_state.keys() != expected_state.keys():
        raise ValueError("Checkpoint tensor names do not match the model.")
    for name, expected in expected_state.items():
        value = model_state[name]
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"Checkpoint tensor is incompatible: {name}.")

    saved_optimizer = payload["optimizer"]
    current_optimizer = optimizer.state_dict()
    saved_groups = saved_optimizer["param_groups"]
    if len(saved_groups) != len(current_optimizer["param_groups"]):
        raise ValueError("Checkpoint optimizer parameter groups are incompatible.")
    saved_ids: set[int] = set()
    for saved_group, current_group, active_group in zip(
        saved_groups, current_optimizer["param_groups"], optimizer.param_groups, strict=True
    ):
        identifiers = saved_group.get("params") if isinstance(saved_group, dict) else None
        active_parameters = active_group["params"]
        if (
            not isinstance(identifiers, list)
            or len(identifiers) != len(active_parameters)
            or any(isinstance(item, bool) or not isinstance(item, int) for item in identifiers)
            or saved_ids.intersection(identifiers)
        ):
            raise ValueError("Checkpoint optimizer parameter IDs are invalid.")
        saved_ids.update(identifiers)
    if not set(saved_optimizer["state"]).issubset(saved_ids):
        raise ValueError("Checkpoint optimizer state refers to unknown parameters.")
    for group, active_group in zip(saved_groups, optimizer.param_groups, strict=True):
        for identifier, parameter in zip(group["params"], active_group["params"], strict=True):
            state = saved_optimizer["state"].get(identifier, {})
            if not isinstance(state, dict):
                raise TypeError("Checkpoint optimizer slot state is invalid.")
            for slot in state.values():
                if isinstance(slot, torch.Tensor) and slot.numel() != 1 and slot.shape != parameter.shape:
                    raise ValueError("Checkpoint optimizer tensor shape is incompatible.")

    if expected_precision is not None:
        checkpoint_metadata = payload.get("metadata", {})
        if not isinstance(checkpoint_metadata, dict):
            raise ValueError("Checkpoint metadata is invalid.")
        if (
            "precision" in checkpoint_metadata
            and checkpoint_metadata["precision"] != expected_precision
        ):
            raise ValueError(
                "Checkpoint precision does not match requested precision: "
                f"{checkpoint_metadata['precision']!r} != {expected_precision!r}."
            )

    if expected_metadata is not None:
        def matches(actual: object, expected: object) -> bool:
            if isinstance(expected, dict):
                return isinstance(actual, dict) and all(
                    key in actual and matches(actual[key], value)
                    for key, value in expected.items()
                )
            return actual == expected

        if not matches(payload["metadata"], expected_metadata):
            raise ValueError("Checkpoint workflow or training settings are incompatible.")

    scheduler_state = payload["scheduler"]
    if scheduler is not None and not scheduler_state:
        raise ValueError("Checkpoint does not contain scheduler state.")
    if scheduler is None and scheduler_state:
        raise ValueError("Checkpoint contains scheduler state but none is configured.")

    before_model = {name: value.detach().clone() for name, value in expected_state.items()}
    before_optimizer = copy.deepcopy(current_optimizer)
    before_scaler = copy.deepcopy(scaler.state_dict()) if scaler is not None else None
    before_scheduler = copy.deepcopy(scheduler.state_dict()) if scheduler is not None else None
    before_python_rng = random.getstate()
    before_torch_rng = torch.get_rng_state()
    before_cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        model.load_state_dict(model_state, strict=True)
        optimizer.load_state_dict(saved_optimizer)
        if scaler is not None and payload["scaler"]:
            scaler.load_state_dict(payload["scaler"])
        if scheduler is not None:
            scheduler.load_state_dict(scheduler_state)
        random.setstate(payload["python_rng"])
        torch.set_rng_state(payload["torch_rng"].cpu())
        cuda_rng = payload["cuda_rng"]
        if cuda_rng is not None and torch.cuda.is_available():
            if len(cuda_rng) != torch.cuda.device_count():
                raise ValueError("Checkpoint CUDA RNG device count is incompatible.")
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng])
    except Exception as restore_error:
        rollback_errors: list[Exception] = []

        def rollback(action: Any) -> None:
            try:
                action()
            except Exception as exc:  # noqa: BLE001 - continue best-effort rollback.
                rollback_errors.append(exc)

        rollback(lambda: model.load_state_dict(before_model, strict=True))
        rollback(lambda: optimizer.load_state_dict(before_optimizer))
        if scaler is not None and before_scaler is not None:
            rollback(lambda: scaler.load_state_dict(before_scaler))
        if scheduler is not None and before_scheduler is not None:
            rollback(lambda: scheduler.load_state_dict(before_scheduler))
        rollback(lambda: random.setstate(before_python_rng))
        rollback(lambda: torch.set_rng_state(before_torch_rng))
        if before_cuda_rng is not None and torch.cuda.is_available():
            rollback(lambda: torch.cuda.set_rng_state_all(before_cuda_rng))
        if rollback_errors:
            raise RuntimeError(
                "Checkpoint restoration failed and rollback was incomplete."
            ) from restore_error
        raise

    return payload


def train_steps(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    steps: int,
    learning_rate: float = 1e-4,
    device_name: str = "auto",
    seed: int = 42,
    precision: str = "auto",
    checkpoint_path: str | Path | None = None,
    resume_from_checkpoint: str | Path | None = None,
    scheduler_total_steps: int | None = None,
    scheduler_warmup_steps: int = 0,
    minimum_learning_rate_ratio: float = 0.0,
    checkpoint_metadata: dict[str, Any] | None = None,
    execution_guard: TrainingExecutionGuard | None = None,
    job_registry: TrainingJobRegistry | None = None,
    expected_checkpoint_digest: str | None = None,
    checkpoint_interval: int | None = None,
) -> dict[str, object]:
    if job_registry is not None and execution_guard is None:
        raise ValueError("A job registry requires a governed execution guard")
    if job_registry is not None and checkpoint_path is None:
        raise ValueError("A registered training job requires a checkpoint path")
    if checkpoint_interval is not None and (
        isinstance(checkpoint_interval, bool)
        or not isinstance(checkpoint_interval, int)
        or checkpoint_interval < 1
    ):
        raise ValueError("checkpoint_interval must be a positive integer")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be finite and positive")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if precision not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError("Unsupported precision")

    if (
        isinstance(scheduler_warmup_steps, bool)
        or not isinstance(scheduler_warmup_steps, int)
        or scheduler_warmup_steps < 0
    ):
        raise ValueError("scheduler_warmup_steps must be a non-negative integer")
    if scheduler_total_steps is None:
        if scheduler_warmup_steps != 0 or minimum_learning_rate_ratio != 0.0:
            raise ValueError("Scheduler options require scheduler_total_steps")
    elif (
        isinstance(scheduler_total_steps, bool)
        or not isinstance(scheduler_total_steps, int)
        or scheduler_total_steps <= scheduler_warmup_steps
    ):
        raise ValueError("scheduler_total_steps must exceed warmup steps")
    if (
        isinstance(minimum_learning_rate_ratio, bool)
        or not isinstance(minimum_learning_rate_ratio, (int, float))
        or not math.isfinite(minimum_learning_rate_ratio)
        or not 0.0 <= minimum_learning_rate_ratio <= 1.0
    ):
        raise ValueError("minimum_learning_rate_ratio must be in [0, 1]")

    device = get_device(device_name)
    if (
        device.type == "cuda"
        and precision == "bf16"
        and not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("BF16 precision was requested but this CUDA device does not support BF16.")

    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = (
        warmup_cosine_scheduler(
            optimizer,
            warmup_steps=scheduler_warmup_steps,
            total_steps=scheduler_total_steps,
            minimum_ratio=minimum_learning_rate_ratio,
        )
        if scheduler_total_steps is not None
        else None
    )

    use_amp = precision != "fp32" and device.type == "cuda"
    amp_dtype = torch.float16 if precision in {"auto", "fp16"} else torch.bfloat16

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp and amp_dtype == torch.float16,
    )

    # Keep indexable sequences lazy; retain legacy support for one-shot iterables.
    batch_cache: Sequence[tuple[torch.Tensor, torch.Tensor]] = (
        batches if isinstance(batches, Sequence) else list(batches)
    )
    if not batch_cache:
        raise ValueError("Training batches are empty")
    for index, batch in enumerate(batch_cache):
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise TypeError(f"Batch {index} must contain inputs and targets")
        inputs, targets = batch
        if not isinstance(inputs, torch.Tensor) or not isinstance(targets, torch.Tensor):
            raise TypeError(f"Batch {index} inputs and targets must be tensors")
        if inputs.dtype != torch.long or targets.dtype != torch.long:
            raise TypeError(f"Batch {index} tensors must use torch.long")
        if inputs.ndim != 2 or targets.shape != inputs.shape or inputs.numel() == 0:
            raise ValueError(f"Batch {index} must have matching non-empty [batch, sequence] shapes")
        if torch.any(inputs < 0) or torch.any((targets < 0) & (targets != -100)):
            raise ValueError(f"Batch {index} contains negative token IDs")

    start_step = 0
    batch_position = 0
    engine_settings = {
        "learning_rate": float(learning_rate),
        "precision": precision,
        "scheduler_total_steps": scheduler_total_steps,
        "scheduler_warmup_steps": scheduler_warmup_steps,
        "minimum_learning_rate_ratio": float(minimum_learning_rate_ratio),
        "checkpoint_interval": checkpoint_interval,
    }

    if resume_from_checkpoint is None:
        set_seed(seed)
    else:
        if execution_guard is not None:
            execution_guard.verify()
        restored = load_checkpoint(
            resume_from_checkpoint,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            expected_precision=precision,
            expected_metadata={
                "engine_settings": engine_settings,
                "workflow": checkpoint_metadata or {},
            },
            execution_guard=execution_guard,
            expected_checkpoint_digest=expected_checkpoint_digest,
        )
        start_step = restored["step"]
        seed = restored["seed"]
        restored_metadata = restored.get("metadata", {})
        if not isinstance(restored_metadata, dict):
            raise ValueError("Checkpoint metadata is invalid.")
        batch_position = restored_metadata.get("batch_position", 0)
        if (
            isinstance(batch_position, bool)
            or not isinstance(batch_position, int)
            or not 0 <= batch_position < len(batch_cache)
        ):
            raise ValueError("Checkpoint batch position is invalid.")

    model.train()
    losses: list[float] = []
    latest_checkpoint_path: Path | None = None
    started = time.perf_counter()

    for offset in range(steps):
        batch_index = (batch_position + offset) % len(batch_cache)
        inputs, targets = batch_cache[batch_index]
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            logits = model(inputs)
            if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
                raise ValueError("Model output must have [batch, sequence, vocabulary] shape")
            if logits.shape[:2] != targets.shape:
                raise ValueError("Model output and target batch/sequence shapes differ")
            if logits.shape[-1] < 1 or not logits.is_floating_point():
                raise ValueError("Model output must contain floating-point vocabulary logits")
            if torch.any(targets >= logits.shape[-1]):
                raise ValueError("Target token ID exceeds model vocabulary size")
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
            )

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("Non-finite gradient norm")
        if execution_guard is not None:
            execution_guard.verify()
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        losses.append(float(loss.detach().cpu()))

        current_step = start_step + offset + 1
        interval_reached = (
            checkpoint_interval is not None
            and (offset + 1) % checkpoint_interval == 0
        )
        should_checkpoint = checkpoint_path is not None and (
            interval_reached or offset == steps - 1
        )
        if should_checkpoint and checkpoint_path is not None:
            target_checkpoint_path = (
                versioned_checkpoint_path(checkpoint_path, current_step)
                if job_registry is not None
                else Path(checkpoint_path)
            )
            latest_checkpoint_path = target_checkpoint_path
            if execution_guard is not None:
                execution_guard.verify()
            if job_registry is not None and execution_guard is not None:
                job_registry.transition(
                    execution_guard.contract.job_id,
                    expected_state="running",
                    new_state="checkpointing",
                )
            save_checkpoint(
                target_checkpoint_path,
                model=model,
                optimizer=optimizer,
                step=current_step,
                seed=seed,
                scaler=scaler,
                scheduler=scheduler,
                metadata={
                    "precision": precision,
                    "batch_position": (batch_position + offset + 1) % len(batch_cache),
                    "workflow": checkpoint_metadata or {},
                    "engine_settings": engine_settings,
                },
                execution_guard=execution_guard,
            )
            if job_registry is not None and execution_guard is not None:
                job_registry.record_checkpoint(
                    execution_guard.contract,
                    checkpoint_path=target_checkpoint_path,
                    guard=execution_guard,
                )
                job_registry.transition(
                    execution_guard.contract.job_id,
                    expected_state="checkpointing",
                    new_state="running",
                )

    global_step = start_step + steps
    next_batch_position = (batch_position + steps) % len(batch_cache)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - started
    return {
        "steps": steps,
        "global_step": global_step,
        "resumed_from_step": start_step,
        "seed": seed,
        "learning_rate": learning_rate,
        "final_learning_rate": optimizer.param_groups[0]["lr"],
        "scheduler_enabled": scheduler is not None,
        "precision": precision,
        "losses": losses,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "elapsed_seconds": elapsed,
        "resources": resource_report(device),
        "checkpoint": str(latest_checkpoint_path or checkpoint_path) if checkpoint_path else None,
        "checkpoint_base": str(checkpoint_path) if checkpoint_path else None,
        "next_batch_position": next_batch_position,
    }


def write_training_report(report: dict[str, object], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
