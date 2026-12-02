from __future__ import annotations

import hashlib
import hmac
import io
import os
from pathlib import Path

import pytest
import torch

from aviy.models.base_model import AviyBaseLM, BaseModelConfig
from aviy.training.checkpoints import MAGIC, load_verified_checkpoint
from aviy.training.engine import (
    load_checkpoint,
    migrate_legacy_checkpoint,
    save_checkpoint,
)


def _model(width: int = 16) -> AviyBaseLM:
    return AviyBaseLM(
        BaseModelConfig(
            vocab_size=64,
            context_length=8,
            d_model=width,
            n_layers=1,
            n_heads=2,
            d_ff=32,
        )
    )


def _seal_payload(path: Path, payload: dict[str, object], key: bytes) -> None:
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    body = buffer.getvalue()
    signed = MAGIC + hmac.new(key, body, hashlib.sha256).digest() + body
    path.write_bytes(signed)
    path.with_suffix(path.suffix + ".sha256").write_text(
        hashlib.sha256(signed).hexdigest() + "\n", encoding="ascii"
    )


def _write_checkpoint(path: Path, *, model: AviyBaseLM | None = None) -> AviyBaseLM:
    saved_model = model or _model()
    optimizer = torch.optim.AdamW(saved_model.parameters(), lr=1e-3)
    (saved_model(torch.ones((1, 2), dtype=torch.long)).sum()).backward()
    optimizer.step()
    save_checkpoint(
        path,
        model=saved_model,
        optimizer=optimizer,
        step=1,
        seed=17,
        metadata={"workflow": {"dataset_fingerprint": "a" * 64}},
    )
    return saved_model


def _key(monkeypatch: pytest.MonkeyPatch) -> bytes:
    value = os.environ["AVIY_CHECKPOINT_SIGNING_KEY"]
    monkeypatch.setenv("AVIY_CHECKPOINT_SIGNING_KEY", value)
    return bytes.fromhex(value)


def test_unsigned_checkpoint_rejected_without_configured_trust_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "unsigned.pt"
    torch.save({"format": "aviy-checkpoint-v1"}, path)
    monkeypatch.delenv("AVIY_CHECKPOINT_SIGNING_KEY")
    with pytest.raises(PermissionError, match="AVIY_CHECKPOINT_SIGNING_KEY"):
        load_verified_checkpoint(path)


def test_unsigned_checkpoint_rejected_with_configured_trust_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _key(monkeypatch)
    path = tmp_path / "unsigned-configured.pt"
    torch.save({"format": "aviy-checkpoint-v1"}, path)
    with pytest.raises(ValueError, match="unsigned"):
        load_verified_checkpoint(path)


def test_corrupted_payload_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _key(monkeypatch)
    path = tmp_path / "corrupted.pt"
    _write_checkpoint(path)
    with path.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(PermissionError, match="authentication"):
        load_verified_checkpoint(path)


def test_modified_digest_sidecar_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _key(monkeypatch)
    path = tmp_path / "sidecar.pt"
    _write_checkpoint(path)
    path.with_suffix(".pt.sha256").write_text("0" * 64, encoding="ascii")
    with pytest.raises(ValueError, match="sidecar"):
        load_verified_checkpoint(path)


def test_replaced_payload_and_digest_sidecar_fail_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _key(monkeypatch)
    path = tmp_path / "replaced.pt"
    _write_checkpoint(path)
    replaced = path.read_bytes()[:-1] + bytes([path.read_bytes()[-1] ^ 1])
    path.write_bytes(replaced)
    path.with_suffix(".pt.sha256").write_text(
        hashlib.sha256(replaced).hexdigest(), encoding="ascii"
    )
    with pytest.raises(PermissionError, match="authentication"):
        load_verified_checkpoint(path)
    assert len(key) >= 32


def test_invalid_checkpoint_schema_rejected_even_when_signed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _key(monkeypatch)
    path = tmp_path / "schema.pt"
    _write_checkpoint(path)
    payload = load_verified_checkpoint(path)
    payload.pop("optimizer_class")
    _seal_payload(path, payload, key)
    with pytest.raises(ValueError, match="schema fields"):
        load_verified_checkpoint(path)


@pytest.mark.parametrize("mutation", ["unexpected_key", "wrong_shape"])
def test_unexpected_or_incompatible_model_tensors_rejected_before_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    key = _key(monkeypatch)
    path = tmp_path / "tensor.pt"
    saved_model = _write_checkpoint(path)
    payload = load_verified_checkpoint(path)
    if mutation == "unexpected_key":
        payload["model"]["unexpected.weight"] = torch.zeros(1)
    else:
        first_name = next(iter(payload["model"]))
        payload["model"][first_name] = torch.zeros(1)
    _seal_payload(path, payload, key)

    active_model = _model()
    before_model = {name: value.clone() for name, value in active_model.state_dict().items()}
    optimizer = torch.optim.AdamW(active_model.parameters(), lr=1e-3)
    before_optimizer = optimizer.state_dict()
    with pytest.raises(ValueError, match="tensor names|tensor is incompatible"):
        load_checkpoint(path, model=active_model, optimizer=optimizer)
    assert all(torch.equal(before_model[name], value) for name, value in active_model.state_dict().items())
    assert optimizer.state_dict() == before_optimizer
    assert saved_model is not active_model


def test_incompatible_model_configuration_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _key(monkeypatch)
    path = tmp_path / "config.pt"
    _write_checkpoint(path)
    active_model = _model(width=32)
    optimizer = torch.optim.AdamW(active_model.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(path, model=active_model, optimizer=optimizer)


@pytest.mark.parametrize("field", ["dataset_fingerprint", "tokenizer_fingerprint"])
def test_dataset_or_tokenizer_fingerprint_mismatch_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    _key(monkeypatch)
    path = tmp_path / "fingerprint.pt"
    _write_checkpoint(path)
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    expected = {"workflow": {field: "b" * 64}}
    with pytest.raises(ValueError, match="workflow or training settings"):
        load_checkpoint(path, model=model, optimizer=optimizer, expected_metadata=expected)


def test_missing_or_wrong_signing_key_rejects_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _key(monkeypatch)
    path = tmp_path / "trusted.pt"
    _write_checkpoint(path)
    monkeypatch.setenv("AVIY_CHECKPOINT_SIGNING_KEY", (b"x" * 32).hex())
    assert bytes.fromhex(os.environ["AVIY_CHECKPOINT_SIGNING_KEY"]) != key
    with pytest.raises(PermissionError, match="authentication"):
        load_verified_checkpoint(path)


def test_valid_trusted_checkpoint_restores_model_and_optimizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _key(monkeypatch)
    path = tmp_path / "valid.pt"
    saved_model = _write_checkpoint(path)
    active_model = _model()
    optimizer = torch.optim.AdamW(active_model.parameters(), lr=1e-3)
    restored = load_checkpoint(
        path,
        model=active_model,
        optimizer=optimizer,
        expected_metadata={"workflow": {"dataset_fingerprint": "a" * 64}},
    )
    assert restored["step"] == 1
    assert all(
        torch.equal(saved, active_model.state_dict()[name])
        for name, saved in saved_model.state_dict().items()
    )
    assert optimizer.state


def test_checkpoint_resume_keeps_deterministic_training_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _key(monkeypatch)
    path = tmp_path / "resume.pt"
    saved_model = _write_checkpoint(path)
    active_model = _model()
    optimizer = torch.optim.AdamW(active_model.parameters(), lr=1e-3)
    restored = load_checkpoint(path, model=active_model, optimizer=optimizer)
    assert restored["step"] == 1
    assert all(
        torch.equal(saved, active_model.state_dict()[name])
        for name, saved in saved_model.state_dict().items()
    )


def test_failed_restore_rolls_back_model_and_optimizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _key(monkeypatch)

    class FailOnceScaler:
        def __init__(self) -> None:
            self.calls = 0
            self.value = {"scale": 1.0}

        def state_dict(self) -> dict[str, float]:
            return dict(self.value)

        def load_state_dict(self, state: dict[str, float]) -> None:
            self.calls += 1
            if self.calls == 1:
                raise ValueError("injected scaler restore failure")
            self.value = dict(state)

    path = tmp_path / "rollback.pt"
    saved_model = _model()
    saved_optimizer = torch.optim.AdamW(saved_model.parameters(), lr=1e-3)
    (saved_model(torch.ones((1, 2), dtype=torch.long)).sum()).backward()
    saved_optimizer.step()
    save_checkpoint(
        path,
        model=saved_model,
        optimizer=saved_optimizer,
        scaler=FailOnceScaler(),
        step=1,
        seed=17,
    )

    active_model = _model()
    optimizer = torch.optim.AdamW(active_model.parameters(), lr=1e-3)
    (active_model(torch.zeros((1, 2), dtype=torch.long)).sum()).backward()
    optimizer.step()
    before_model = {name: value.clone() for name, value in active_model.state_dict().items()}
    before_optimizer = optimizer.state_dict()
    with pytest.raises(ValueError, match="injected scaler"):
        load_checkpoint(
            path,
            model=active_model,
            optimizer=optimizer,
            scaler=FailOnceScaler(),
        )
    assert all(torch.equal(before_model[name], value) for name, value in active_model.state_dict().items())
    assert optimizer.state_dict()["param_groups"] == before_optimizer["param_groups"]
    assert optimizer.state_dict()["state"].keys() == before_optimizer["state"].keys()
    for parameter_id, slots in before_optimizer["state"].items():
        for slot_name, before in slots.items():
            after = optimizer.state_dict()["state"][parameter_id][slot_name]
            assert torch.equal(before, after) if isinstance(before, torch.Tensor) else before == after


def test_legacy_checkpoint_requires_explicit_trust_and_migrates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _key(monkeypatch)
    source = tmp_path / "legacy-v1.pt"
    destination = tmp_path / "migrated-v2.pt"
    model = _write_checkpoint(source)
    legacy = load_verified_checkpoint(source)
    for field in ("model_class", "model_config", "optimizer_class"):
        legacy.pop(field)
    legacy["format"] = "aviy-checkpoint-v1"
    torch.save(legacy, source)
    source.with_suffix(".pt.sha256").write_text(
        hashlib.sha256(source.read_bytes()).hexdigest(), encoding="ascii"
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    with pytest.raises(PermissionError, match="explicit operator trust"):
        migrate_legacy_checkpoint(
            source, destination, model=model, optimizer=optimizer
        )
    migrate_legacy_checkpoint(
        source,
        destination,
        model=model,
        optimizer=optimizer,
        trust_legacy_checkpoint=True,
    )
    active_model = _model()
    active_optimizer = torch.optim.AdamW(active_model.parameters(), lr=1e-3)
    migrated = load_checkpoint(
        destination, model=active_model, optimizer=active_optimizer
    )
    assert migrated["format"] == "aviy-checkpoint-v2"
    assert migrated["step"] == 1
