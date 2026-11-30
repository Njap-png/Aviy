from __future__ import annotations

import hashlib
import hmac
import os
import random
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn

FORMAT = "aviy-random-initialization-v1"


def seed_model_initialization(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random generators."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configuration(model: nn.Module) -> dict[str, Any]:
    config = getattr(model, "config", None)
    if config is None or not is_dataclass(config):
        raise TypeError("Model must expose a dataclass configuration")
    result = asdict(cast(Any, config))
    if result.get("pretrained_weights") is not False:
        raise ValueError("Aviy initialization requires pretrained_weights=False")
    return result


def _sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")


def save_random_initialization(
    model: nn.Module,
    path: Path,
    seed: int,
) -> str:
    """Save a reproducible random initialization without overwriting artifacts."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    path = Path(path)
    checksum_path = _sidecar(path)
    if path.exists() or checksum_path.exists():
        raise FileExistsError(f"Refusing to overwrite initialization artifact: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "seed": seed,
        "model_config": _configuration(model),
        "pretrained_weights": False,
        "state_dict": model.state_dict(),
    }

    temporary: str | None = None
    checksum_temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".tmp", prefix=".aviy-init-",
            dir=path.parent, delete=False,
        ) as handle:
            temporary = handle.name

        torch.save(payload, temporary)
        digest = hashlib.sha256(Path(temporary).read_bytes()).hexdigest()

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="ascii", newline="\n",
            suffix=".tmp", prefix=".aviy-checksum-",
            dir=path.parent, delete=False,
        ) as handle:
            checksum_temporary = handle.name
            handle.write(digest + "\n")

        os.replace(temporary, path)
        temporary = None
        os.replace(checksum_temporary, checksum_path)
        checksum_temporary = None
        return digest
    except Exception:
        path.unlink(missing_ok=True)
        checksum_path.unlink(missing_ok=True)
        raise
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
        if checksum_temporary is not None:
            Path(checksum_temporary).unlink(missing_ok=True)


def load_random_initialization(model: nn.Module, path: Path) -> int:
    """Verify and strictly load an Aviy random-initialization artifact."""
    path = Path(path)
    checksum_path = _sidecar(path)
    if not path.is_file() or not checksum_path.is_file():
        raise FileNotFoundError("Initialization file and its .sha256 sidecar are both required")

    expected = checksum_path.read_text(encoding="ascii").strip()
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(expected) != 64 or not hmac.compare_digest(expected, actual):
        raise ValueError("Initialization checksum verification failed")

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError("Unsupported initialization artifact format")
    if payload.get("pretrained_weights") is not False:
        raise ValueError("Artifact violates Aviy's no-pretrained-weights policy")
    if payload.get("model_config") != _configuration(model):
        raise ValueError("Initialization model configuration does not match the target model")

    seed = payload.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Invalid initialization seed")

    state = payload.get("state_dict")
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise ValueError("Invalid model state dictionary")

    model.load_state_dict(state, strict=True)
    return seed
