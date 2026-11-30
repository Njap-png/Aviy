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
