"""Strict loading of operator-managed Ed25519 public trust roots."""
from __future__ import annotations

import base64
import binascii
import json
import os
import stat
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

TRUST_ROOTS_FORMAT = "aviy-operator-trust-roots-v1"
TRUST_ROOTS_VERSION = 1
MAX_TRUST_ROOTS_BYTES = 64_000
ALLOWED_ROLES = frozenset({"training_auditor", "dataset_rights_reviewer"})


def _reject_reparse_or_symlink(path: Path) -> None:
    """Reject symlink/reparse components instead of following them."""
    absolute = Path(os.path.abspath(path))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        try:
            metadata = current.lstat()
        except OSError as exc:
            raise PermissionError("trust_roots_path_unavailable") from exc
        attributes = getattr(metadata, "st_file_attributes", 0)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        if stat.S_ISLNK(metadata.st_mode) or attributes & reparse_flag:
            raise PermissionError("trust_roots_path_reparse_point_rejected")


def load_operator_trust_roots(
    config_path: str | Path, *, repository_root: str | Path
) -> dict[str, dict[str, str]]:
    """Load strict Ed25519 public trust roots from outside the repository."""
    supplied = Path(config_path)
    repository = Path(repository_root).resolve(strict=True)
    if not supplied.is_absolute():
        raise PermissionError("trust_roots_path_must_be_absolute")
    _reject_reparse_or_symlink(supplied)
    try:
        resolved = supplied.resolve(strict=True)
        resolved.relative_to(repository)
    except ValueError:
        pass
    except OSError as exc:
        raise PermissionError("trust_roots_path_unavailable") from exc
    else:
        raise PermissionError("trust_roots_must_be_outside_repository")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(supplied, flags)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise PermissionError("trust_roots_not_regular_file")
            raw = stream.read(MAX_TRUST_ROOTS_BYTES + 1)
    except PermissionError:
        raise
    except OSError as exc:
        raise PermissionError("trust_roots_unreadable") from exc
    if len(raw) > MAX_TRUST_ROOTS_BYTES:
        raise PermissionError("trust_roots_file_too_large")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PermissionError("trust_roots_invalid_json") from exc
    if not isinstance(payload, dict) or set(payload) != {"format", "version", "keys"}:
        raise PermissionError("trust_roots_schema_invalid")
    if payload.get("format") != TRUST_ROOTS_FORMAT or payload.get("version") != TRUST_ROOTS_VERSION:
        raise PermissionError("trust_roots_version_unsupported")
    entries = payload.get("keys")
    if not isinstance(entries, list) or not entries:
        raise PermissionError("trust_roots_keys_missing")

    roots: dict[str, dict[str, str]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"key_id", "role", "public_key"}:
            raise PermissionError("trust_roots_key_entry_invalid")
        key_id, role, public_text = (
            entry.get("key_id"), entry.get("role"), entry.get("public_key")
        )
        if (
            not isinstance(key_id, str)
            or not key_id
            or len(key_id) > 128
            or key_id.strip() != key_id
            or any(ord(char) < 33 for char in key_id)
        ):
            raise PermissionError("trust_roots_key_id_invalid")
        if key_id in roots:
            raise PermissionError("trust_roots_duplicate_key_id")
        if not isinstance(role, str) or role not in ALLOWED_ROLES:
            raise PermissionError("trust_roots_role_invalid")
        if not isinstance(public_text, str):
            raise PermissionError("trust_roots_public_key_invalid")
        try:
            decoded = base64.b64decode(public_text, validate=True)
            if len(decoded) != 32:
                raise ValueError("invalid Ed25519 public key length")
            Ed25519PublicKey.from_public_bytes(decoded)
        except (ValueError, binascii.Error) as exc:
            raise PermissionError("trust_roots_public_key_invalid") from exc
        roots[key_id] = {"role": role, "public_key": public_text}
    if {item["role"] for item in roots.values()} != ALLOWED_ROLES:
        raise PermissionError("trust_roots_required_roles_missing")
    return roots
