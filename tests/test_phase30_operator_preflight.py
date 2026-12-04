"""Synthetic-only tests for operator trust-root loading and preflight."""
from __future__ import annotations

import base64
import inspect
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from aviy.evaluation.capability import (
    build_benchmark_run_contract,
    run_inference_benchmark,
)
from aviy.evaluation.operator_preflight import build_operator_preflight
from aviy.evaluation.operator_trust import (
    MAX_TRUST_ROOTS_BYTES,
    TRUST_ROOTS_FORMAT,
    TRUST_ROOTS_VERSION,
    load_operator_trust_roots,
)


def _public_key() -> str:
    key = Ed25519PrivateKey.generate().public_key()
    raw = key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return base64.b64encode(raw).decode("ascii")


def _payload() -> dict[str, object]:
    return {
        "format": TRUST_ROOTS_FORMAT,
        "version": TRUST_ROOTS_VERSION,
        "keys": [
            {
                "key_id": "test-training-auditor",
                "role": "training_auditor",
                "public_key": _public_key(),
            },
            {
                "key_id": "test-rights-reviewer",
                "role": "dataset_rights_reviewer",
                "public_key": _public_key(),
            },
        ],
    }


def _write_config(path: Path, payload: object | None = None) -> Path:
    path.write_text(
        json.dumps(_payload() if payload is None else payload),
        encoding="utf-8",
    )
    return path


def test_loads_only_valid_operator_roots_outside_repository(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    external = tmp_path / "operator-config"
    external.mkdir()
    config = _write_config(external / "trust-roots.json")

    roots = load_operator_trust_roots(config, repository_root=repository)

    assert set(roots) == {"test-training-auditor", "test-rights-reviewer"}
    assert roots["test-training-auditor"]["role"] == "training_auditor"
    assert roots["test-rights-reviewer"]["role"] == "dataset_rights_reviewer"
    assert all("private" not in item for item in roots.values())


def test_rejects_relative_trust_root_path(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    with pytest.raises(PermissionError, match="must_be_absolute"):
        load_operator_trust_roots("trust-roots.json", repository_root=repository)


def test_rejects_trust_roots_inside_repository(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    config = _write_config(repository / "trust-roots.json")
    with pytest.raises(PermissionError, match="outside_repository"):
        load_operator_trust_roots(config, repository_root=repository)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda value: value.update(version=99), "version_unsupported"),
        (lambda value: value.update(extra="not-allowed"), "schema_invalid"),
        (lambda value: value.update(keys=[]), "keys_missing"),
        (
            lambda value: value["keys"][1].update(key_id=value["keys"][0]["key_id"]),
            "duplicate_key_id",
        ),
        (
            lambda value: value["keys"][0].update(role="unknown"),
            "role_invalid",
        ),
        (
            lambda value: value["keys"][0].update(public_key="not-base64"),
            "public_key_invalid",
        ),
        (
            lambda value: value["keys"][0].update(private_key="secret"),
            "key_entry_invalid",
        ),
    ],
)
def test_rejects_invalid_schema_keys_and_roles(
    tmp_path: Path, mutate: object, message: str
) -> None:
    payload = _payload()
    assert callable(mutate)
    mutate(payload)  # type: ignore[operator]
    repository = tmp_path / "repository"
    repository.mkdir()
    external = tmp_path / "operator-config"
    external.mkdir()
    config = _write_config(external / "invalid.json", payload)
    with pytest.raises(PermissionError, match=message):
        load_operator_trust_roots(config, repository_root=repository)


def test_rejects_missing_required_role(tmp_path: Path) -> None:
    payload = _payload()
    payload["keys"] = payload["keys"][:1]  # type: ignore[index]
    repository = tmp_path / "repository"
    repository.mkdir()
    external = tmp_path / "operator-config"
    external.mkdir()
    config = _write_config(external / "missing-role.json", payload)
    with pytest.raises(PermissionError, match="required_roles_missing"):
        load_operator_trust_roots(config, repository_root=repository)


def test_rejects_oversized_config(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    external = tmp_path / "oversized.json"
    external.write_bytes(b" " * (MAX_TRUST_ROOTS_BYTES + 1))
    with pytest.raises(PermissionError, match="too_large"):
        load_operator_trust_roots(external, repository_root=repository)


def test_rejects_symlinked_config(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    target = _write_config(tmp_path / "target.json")
    link = tmp_path / "link.json"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable on this platform")
    with pytest.raises(PermissionError, match="reparse_point"):
        load_operator_trust_roots(link, repository_root=repository)


def test_preflight_never_claims_evidence_verification_or_execution(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    external = tmp_path / "operator"
    external.mkdir()
    config = _write_config(external / "trust-roots.json")
    training = external / "training-receipt.json"
    evaluation = external / "evaluation-rights.json"
    training.write_text('{"private":"do-not-print"}', encoding="utf-8")
    evaluation.write_text('{"prompt":"do-not-print"}', encoding="utf-8")

    report = build_operator_preflight(
        artifact_directory=repository / "missing-artifact",
        trust_roots_path=config,
        repository_root=repository,
        training_evidence_path=training,
        evaluation_evidence_path=evaluation,
    )

    serialized = json.dumps(report)
    assert report["status"] == "blocked"
    assert report["operator_trust_roots"]["status"] == "configuration_valid"
    assert report["training_evidence"]["status"] == "present_not_verified"
    assert report["evaluation_evidence"]["status"] == "present_not_verified"
    assert report["capability_execution_permitted"] is False
    assert report["weights_loaded"] is False
    assert report["inference_run"] is False
    assert "do-not-print" not in serialized


def test_benchmark_entry_points_do_not_accept_caller_trust_mappings() -> None:
    for entry_point in (build_benchmark_run_contract, run_inference_benchmark):
        parameters = inspect.signature(entry_point).parameters
        assert "trust_roots" not in parameters
        assert "trust_roots_path" in parameters
        assert "repository_root" in parameters
