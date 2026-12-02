"""Authenticated, atomic checkpoint persistence with safe PyTorch loading.

Checkpoint HMAC keys are supplied by the deployment environment. A colocated
SHA-256 file is an accidental-corruption check only and is never an authority
for accepting a checkpoint.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any

import torch

MAGIC = b"AVIYCP2\n"
SIGNATURE_SIZE = hashlib.sha256().digest_size
SIGNING_KEY_ENV = "AVIY_CHECKPOINT_SIGNING_KEY"
FORMAT = "aviy-checkpoint-v2"
MAX_METADATA_DEPTH = 24


def versioned_checkpoint_path(path: str | Path, step: int) -> Path:
    """Return an immutable step-specific artifact path beside a checkpoint base path."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("Checkpoint step must be a non-negative integer")
    base = Path(path).expanduser()
    suffix = base.suffix or ".pt"
    return base.with_name(f"{base.stem}.step-{step:012d}{suffix}")



def _checkpoint_key() -> bytes:
    """Return the configured 256-bit-or-stronger key; there is no fallback."""
    value = os.environ.get(SIGNING_KEY_ENV)
    if not value:
        raise PermissionError(
            f"Set {SIGNING_KEY_ENV} to a protected, randomly generated hex key "
            "of at least 32 bytes before saving or restoring checkpoints."
        )
    try:
        key = bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError(f"{SIGNING_KEY_ENV} must be hexadecimal.") from exc
    if len(key) < 32:
        raise ValueError(f"{SIGNING_KEY_ENV} must contain at least 32 bytes.")
    return key


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_safe_tree(value: object, *, depth: int = 0) -> None:
    """Allow only tensors and built-in containers/scalars in weights-only data."""
    if depth > MAX_METADATA_DEPTH:
        raise ValueError("Checkpoint contains excessively nested data.")
    if type(value) is float and not math.isfinite(value):
        raise ValueError("Checkpoint numeric values must be finite.")
    if value is None or type(value) in (bool, int, float, str, bytes):
        return
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.is_quantized:
            raise TypeError("Checkpoint tensors must be dense and non-quantized.")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if type(key) not in (bool, int, float, str):
                raise TypeError("Checkpoint dictionary keys must be primitive.")
            _validate_safe_tree(item, depth=depth + 1)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _validate_safe_tree(item, depth=depth + 1)
        return
    raise TypeError(f"Unsupported checkpoint value type: {type(value).__name__}.")


def _validate_payload(payload: object) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TypeError("Invalid checkpoint payload.")
    required = {
        "format", "model", "optimizer", "scaler", "scheduler", "step",
        "seed", "metadata", "python_rng", "torch_rng", "cuda_rng",
        "model_class", "model_config", "optimizer_class",
    }
    if set(payload) != required:
        raise ValueError("Checkpoint schema fields do not match the supported schema.")
    if payload.get("format") != FORMAT:
        raise ValueError("Unsupported checkpoint format.")
    for name in ("model_class", "optimizer_class"):
        if not isinstance(payload.get(name), str) or not payload[name]:
            raise TypeError(f"Checkpoint {name} is invalid.")
    if not isinstance(payload.get("model_config"), dict):
        raise TypeError("Checkpoint model configuration is missing.")
    _validate_json_tree(payload["model_config"])
    if not isinstance(payload.get("model"), dict) or not payload["model"]:
        raise TypeError("Checkpoint model state is missing.")
    for name, tensor in payload["model"].items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("Checkpoint model state must map names to tensors.")
    optimizer = payload.get("optimizer")
    if (
        not isinstance(optimizer, dict)
        or set(optimizer) != {"state", "param_groups"}
        or not isinstance(optimizer["state"], dict)
        or not isinstance(optimizer["param_groups"], list)
    ):
        raise TypeError("Checkpoint optimizer state has an invalid schema.")
    parameter_ids: set[int] = set()
    for group in optimizer["param_groups"]:
        if (
            not isinstance(group, dict)
            or not isinstance(group.get("params"), list)
            or any(
                isinstance(identifier, bool) or not isinstance(identifier, int)
                for identifier in group["params"]
            )
        ):
            raise TypeError("Checkpoint optimizer parameter group is invalid.")
        identifiers = group["params"]
        if parameter_ids.intersection(identifiers):
            raise ValueError("Checkpoint optimizer parameter IDs are duplicated.")
        parameter_ids.update(identifiers)
    for identifier, state in optimizer["state"].items():
        if (
            isinstance(identifier, bool)
            or not isinstance(identifier, int)
            or identifier not in parameter_ids
            or not isinstance(state, dict)
        ):
            raise ValueError("Checkpoint optimizer slot mapping is invalid.")
    for name in ("scaler", "scheduler", "metadata"):
        if not isinstance(payload.get(name), dict):
            raise TypeError(f"Checkpoint {name} must be a dictionary.")
    _validate_json_tree(payload["metadata"])
    for name in ("step", "seed"):
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Checkpoint {name} is invalid.")
    python_rng = payload.get("python_rng")
    if not isinstance(python_rng, tuple):
        raise TypeError("Checkpoint Python RNG state is invalid.")
    try:
        random.Random().setstate(python_rng)
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpoint Python RNG state is invalid.") from exc
    torch_rng = payload.get("torch_rng")
    if (
        not isinstance(torch_rng, torch.Tensor)
        or torch_rng.dtype != torch.uint8
        or torch_rng.ndim != 1
    ):
        raise ValueError("Checkpoint Torch RNG state is invalid.")
    try:
        torch.Generator(device="cpu").set_state(torch_rng.cpu())
    except RuntimeError as exc:
        raise ValueError("Checkpoint Torch RNG state is invalid.") from exc
    cuda_rng = payload.get("cuda_rng")
    if cuda_rng is not None and (
        not isinstance(cuda_rng, list)
        or any(
            not isinstance(state, torch.Tensor) or state.dtype != torch.uint8
            for state in cuda_rng
        )
    ):
        raise ValueError("Checkpoint CUDA RNG state is invalid.")
    _validate_safe_tree(payload)
    return payload


def _validate_json_tree(value: object, *, depth: int = 0) -> None:
    if depth > MAX_METADATA_DEPTH:
        raise ValueError("Checkpoint metadata is excessively nested.")
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Checkpoint metadata numbers must be finite.")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_tree(item, depth=depth + 1)
        return
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Checkpoint metadata keys must be strings.")
        for item in value.values():
            _validate_json_tree(item, depth=depth + 1)
        return
    raise TypeError("Checkpoint metadata/configuration must be JSON-compatible.")


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_save_checkpoint(path: str | Path, payload: dict[str, Any]) -> str:
    """Atomically save an HMAC-authenticated, weights-only checkpoint."""
    key = _checkpoint_key()
    _validate_payload(payload)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    sidecar = destination.with_suffix(destination.suffix + ".sha256")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(MAGIC)
            stream.write(b"\0" * SIGNATURE_SIZE)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())

        with temporary.open("r+b") as stream:
            stream.seek(len(MAGIC) + SIGNATURE_SIZE)
            digest = hmac.new(key, digestmod=hashlib.sha256)
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            stream.seek(len(MAGIC))
            stream.write(digest.digest())
            stream.flush()
            os.fsync(stream.fileno())

        # Remove any old digest before publishing so a crash never leaves an
        # old sidecar paired with newly published bytes. The embedded HMAC is
        # the authenticity check and remains sufficient during recovery.
        sidecar.unlink(missing_ok=True)
        os.replace(temporary, destination)
        _atomic_text(sidecar, _sha256(destination) + "\n")
        return _sha256(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _verify_open_checkpoint(stream: Any, source: Path) -> str:
    key = _checkpoint_key()
    stream.seek(0)
    if stream.read(len(MAGIC)) != MAGIC:
        raise ValueError("Checkpoint is unsigned or has an unsupported envelope.")
    supplied = stream.read(SIGNATURE_SIZE)
    if len(supplied) != SIGNATURE_SIZE:
        raise ValueError("Checkpoint authentication header is incomplete.")
    signature = hmac.new(key, digestmod=hashlib.sha256)
    checksum = hashlib.sha256()
    checksum.update(MAGIC + supplied)
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(chunk)
        signature.update(chunk)
    if not hmac.compare_digest(supplied, signature.digest()):
        raise PermissionError("Checkpoint authentication failed.")

    actual = checksum.hexdigest()
    sidecar = source.with_suffix(source.suffix + ".sha256")
    if sidecar.exists():
        expected = sidecar.read_text(encoding="ascii").strip()
        if len(expected) != 64 or not hmac.compare_digest(expected, actual):
            raise ValueError("Checkpoint SHA-256 sidecar does not match the payload.")
    stream.seek(len(MAGIC) + SIGNATURE_SIZE)
    return actual


def verify_checkpoint(path: str | Path) -> str:
    """Verify HMAC authenticity and any optional accidental-corruption digest."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source}")
    with source.open("rb") as stream:
        return _verify_open_checkpoint(stream, source)


def load_verified_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    expected_digest: str | None = None,
) -> dict[str, Any]:
    """Authenticate bytes and an optional registry digest before safe deserialization."""
    source = Path(path)
    with source.open("rb") as stream:
        actual_digest = _verify_open_checkpoint(stream, source)
        if expected_digest is not None:
            if (
                not isinstance(expected_digest, str)
                or len(expected_digest) != 64
                or expected_digest != expected_digest.lower()
            ):
                raise ValueError("Expected checkpoint digest is invalid")
            try:
                bytes.fromhex(expected_digest)
            except ValueError as exc:
                raise ValueError("Expected checkpoint digest is invalid") from exc
            if not hmac.compare_digest(actual_digest, expected_digest):
                raise PermissionError(
                    "Checkpoint digest does not match the registered job"
                )
        stream.seek(len(MAGIC) + SIGNATURE_SIZE)
        try:
            payload = torch.load(
                stream, map_location=map_location, weights_only=True
            )
        except Exception as exc:
            raise ValueError("Checkpoint payload could not be safely loaded.") from exc
    return _validate_payload(payload)


def load_legacy_checkpoint(
    path: str | Path,
    *,
    trust_legacy_checkpoint: bool,
) -> dict[str, Any]:
    """Safely read v1 only for an explicit, operator-attested migration.

    A colocated legacy digest is checked for accidental corruption, but it is
    not treated as authentication. The caller's explicit trust assertion is
    the boundary for migrating a locally verified historical artifact.
    """
    if trust_legacy_checkpoint is not True:
        raise PermissionError(
            "Legacy checkpoint migration requires explicit operator trust."
        )
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Legacy checkpoint not found: {source}")
    sidecar = source.with_suffix(source.suffix + ".sha256")
    if not sidecar.is_file():
        raise ValueError("Legacy checkpoint integrity sidecar is missing.")
    expected = sidecar.read_text(encoding="ascii").strip()
    actual = _sha256(source)
    if len(expected) != 64 or not hmac.compare_digest(expected, actual):
        raise ValueError("Legacy checkpoint SHA-256 integrity check failed.")
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("Legacy checkpoint could not be safely loaded.") from exc
    if not isinstance(payload, dict) or payload.get("format") != "aviy-checkpoint-v1":
        raise ValueError("Unsupported legacy checkpoint format.")
    expected_fields = {
        "format", "model", "optimizer", "scaler", "scheduler", "step", "seed",
        "metadata", "python_rng", "torch_rng", "cuda_rng",
    }
    if set(payload) != expected_fields:
        raise ValueError("Legacy checkpoint schema fields are invalid.")
    _validate_safe_tree(payload)
    for name in ("step", "seed"):
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Legacy checkpoint {name} is invalid.")
    if (
        not isinstance(payload["model"], dict)
        or not all(
            isinstance(name, str) and isinstance(tensor, torch.Tensor)
            for name, tensor in payload["model"].items()
        )
        or not isinstance(payload["optimizer"], dict)
        or set(payload["optimizer"]) != {"state", "param_groups"}
        or not isinstance(payload["metadata"], dict)
        or not isinstance(payload["scaler"], dict)
        or not isinstance(payload["scheduler"], dict)
    ):
        raise ValueError("Legacy checkpoint state is invalid.")
    return payload
