from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from torch import nn

from aviy.training.initialization import (
    load_random_initialization,
    save_random_initialization,
    seed_model_initialization,
)


@dataclass
class TinyConfig:
    pretrained_weights: bool = False
    width: int = 4


class TinyModel(nn.Module):
    def __init__(self, config: TinyConfig | None = None) -> None:
        super().__init__()
        self.config = config or TinyConfig()
        self.linear = nn.Linear(self.config.width, self.config.width)


def test_seeded_initialization_is_reproducible() -> None:
    seed_model_initialization(123)
    first = TinyModel()
    seed_model_initialization(123)
    second = TinyModel()
    for key, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[key])


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    seed_model_initialization(9)
    source = TinyModel()
    artifact = tmp_path / "initialization.pt"
    digest = save_random_initialization(source, artifact, 9)
    assert len(digest) == 64
    assert artifact.is_file()
    assert artifact.with_suffix(".pt.sha256").is_file()

    target = TinyModel()
    loaded_seed = load_random_initialization(target, artifact)
    assert loaded_seed == 9
    for key, value in source.state_dict().items():
        assert torch.equal(value, target.state_dict()[key])


def test_checksum_tampering_is_rejected(tmp_path: Path) -> None:
    artifact = tmp_path / "initialization.pt"
    save_random_initialization(TinyModel(), artifact, 4)
    with artifact.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        load_random_initialization(TinyModel(), artifact)


def test_configuration_mismatch_is_rejected(tmp_path: Path) -> None:
    artifact = tmp_path / "initialization.pt"
    save_random_initialization(TinyModel(), artifact, 4)
    with pytest.raises(ValueError, match="configuration"):
        load_random_initialization(TinyModel(TinyConfig(width=8)), artifact)


def test_existing_artifact_is_never_overwritten(tmp_path: Path) -> None:
    artifact = tmp_path / "initialization.pt"
    save_random_initialization(TinyModel(), artifact, 4)
    original = artifact.read_bytes()
    with pytest.raises(FileExistsError):
        save_random_initialization(TinyModel(), artifact, 5)
    assert artifact.read_bytes() == original


def test_pretrained_weights_are_rejected(tmp_path: Path) -> None:
    model = TinyModel(TinyConfig(pretrained_weights=True))
    with pytest.raises(ValueError, match="pretrained_weights"):
        save_random_initialization(model, tmp_path / "bad.pt", 1)

def test_training_preserves_loaded_initialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aviy.training.engine as training_engine

    class TinyLanguageModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = TinyConfig()
            self.embedding = nn.Embedding(8, 4)
            self.projection = nn.Linear(4, 8)

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            return self.projection(self.embedding(tokens))

    seed_model_initialization(13)
    source = TinyLanguageModel()
    artifact = tmp_path / "training-initialization.pt"
    save_random_initialization(source, artifact, 13)

    seed_model_initialization(99)
    target = TinyLanguageModel()
    loaded_seed = load_random_initialization(target, artifact)
    assert loaded_seed == 13

    expected_state = {
        key: value.detach().clone()
        for key, value in target.state_dict().items()
    }

    original_set_seed = training_engine.set_seed
    observed_seed = False

    def verify_initialization_survives_seed_reset(seed: int) -> None:
        nonlocal observed_seed
        for key, value in target.state_dict().items():
            assert torch.equal(value, expected_state[key]), (
                f"Training changed initialized parameter before the first "
                f"optimizer update: {key}"
            )
        observed_seed = True
        original_set_seed(seed)

    monkeypatch.setattr(
        training_engine,
        "set_seed",
        verify_initialization_survives_seed_reset,
    )

    inputs = torch.tensor([[1, 2]], dtype=torch.long)
    targets = torch.tensor([[2, 3]], dtype=torch.long)

    report = training_engine.train_steps(
        target,
        [(inputs, targets)],
        steps=1,
        device_name="cpu",
        seed=42,
        precision="fp32",
    )

    assert observed_seed
    assert report["steps"] == 1
    assert report["global_step"] == 1
    assert report["seed"] == 42
    losses = report["losses"]
    assert isinstance(losses, list)
    assert len(losses) == 1
