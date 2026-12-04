from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from aviy.training.authorization import TrainingStage
from aviy.evaluation.operator_benchmark import (
    SCOPE_FORMAT,
    SUITE_FORMAT,
    _write_report_atomically,
    load_approval_scope,
    load_benchmark_suite,
)


def _write_external(tmp_path: Path, name: str, value: dict[str, object]) -> Path:
    operator = tmp_path / "operator"
    operator.mkdir(exist_ok=True)
    path = operator / name
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _suite_document() -> dict[str, object]:
    return {
        "format": SUITE_FORMAT,
        "version": 1,
        "name": "synthetic-smoke",
        "language": "en",
        "cases": [{
            "case_id": "case-1",
            "dimension": "knowledge_accuracy",
            "prompt": "Synthetic prompt",
            "expected": "Synthetic answer",
        }],
    }


def _add_unknown_field(document: dict[str, object]) -> None:
    document["unexpected"] = True


def _change_version(document: dict[str, object]) -> None:
    document["version"] = 2


def _change_language(document: dict[str, object]) -> None:
    document["language"] = "sw"


def _empty_cases(document: dict[str, object]) -> None:
    document["cases"] = []


def _duplicate_case(document: dict[str, object]) -> None:
    cases = document["cases"]
    assert isinstance(cases, list)
    cases.append(dict(cases[0]))


def _scope_document(stage: TrainingStage) -> dict[str, object]:
    digest = "a" * 64
    return {
        "format": SCOPE_FORMAT,
        "version": 1,
        "scope": {
            "stage": stage,
            "dataset_fingerprint": digest,
            "source_registry_fingerprint": digest,
            "corpus_manifest_fingerprint": digest,
            "tokenizer_fingerprint": digest if stage == "base_pretraining" else None,
            "training_configuration_fingerprint": digest,
        },
    }


def test_load_benchmark_suite_accepts_external_english_focused_suite(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    path = _write_external(tmp_path, "suite.json", _suite_document())

    suite = load_benchmark_suite(path, repository_root=repository)

    assert suite.name == "synthetic-smoke"
    assert len(suite.cases) == 1
    assert suite.cases[0].case_id == "case-1"


@pytest.mark.parametrize(
    "mutation",
    [
        _add_unknown_field,
        _change_version,
        _change_language,
        _empty_cases,
        _duplicate_case,
    ],
)
def test_load_benchmark_suite_rejects_invalid_or_unsupported_documents(
    tmp_path: Path, mutation: Callable[[dict[str, object]], None]
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    document = _suite_document()
    mutation(document)
    path = _write_external(tmp_path, "suite.json", document)

    with pytest.raises((ValueError, PermissionError)):
        load_benchmark_suite(path, repository_root=repository)


def test_load_benchmark_suite_rejects_repository_local_file(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    path = repository / "suite.json"
    path.write_text(json.dumps(_suite_document()), encoding="utf-8")

    with pytest.raises(PermissionError, match="outside the repository"):
        load_benchmark_suite(path, repository_root=repository)


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("base_pretraining", "base_pretraining"),
        ("tokenizer_training", "tokenizer_training"),
    ],
)
def test_load_approval_scope_requires_exact_stage_and_digests(
    tmp_path: Path, stage: TrainingStage, expected: TrainingStage
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    path = _write_external(tmp_path, "scope.json", _scope_document(stage))

    scope = load_approval_scope(
        path, expected_stage=expected, repository_root=repository
    )

    assert scope.stage == expected


def test_load_approval_scope_rejects_wrong_stage_and_bad_digest(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    wrong_stage = _write_external(
        tmp_path, "wrong-stage.json", _scope_document("tokenizer_training")
    )
    with pytest.raises(PermissionError, match="stage"):
        load_approval_scope(
            wrong_stage, expected_stage="base_pretraining", repository_root=repository
        )

    invalid = _scope_document("base_pretraining")
    invalid_scope = invalid["scope"]
    assert isinstance(invalid_scope, dict)
    invalid_scope["dataset_fingerprint"] = "not-a-digest"
    bad_digest = _write_external(tmp_path, "bad-digest.json", invalid)
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        load_approval_scope(
            bad_digest, expected_stage="base_pretraining", repository_root=repository
        )


def test_write_report_atomically_refuses_overwrite_and_serializes_stably(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "report.json"
    report = {"format": "synthetic-test-only", "value": 1}

    _write_report_atomically(report, destination)

    assert json.loads(destination.read_text(encoding="utf-8")) == report
    with pytest.raises(FileExistsError):
        _write_report_atomically(report, destination)



def test_benchmark_command_rejects_repository_output_before_authority_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aviy.evaluation.operator_benchmark as operator_benchmark
    import typer

    repository = tmp_path / "repo"
    repository.mkdir()
    artifact = tmp_path / "artifact"
    artifact.mkdir()

    def authority_must_not_be_loaded(*args: object, **kwargs: object) -> None:
        pytest.fail("Live authority must not be loaded for an invalid report destination")

    monkeypatch.setattr(
        operator_benchmark, "_make_live_authority", authority_must_not_be_loaded
    )
    with pytest.raises(typer.Exit):
        operator_benchmark.benchmark_command(
            artifact=artifact,
            suite_path=tmp_path / "suite.json",
            suite_manifest=tmp_path / "suite-manifest.json",
            trust_roots=tmp_path / "trust-roots.json",
            training_evidence=tmp_path / "training-evidence.json",
            evaluation_evidence=tmp_path / "evaluation-evidence.json",
            training_approval_id="synthetic-only",
            tokenizer_approval_id="synthetic-only",
            training_scope_path=tmp_path / "training-scope.json",
            tokenizer_scope_path=tmp_path / "tokenizer-scope.json",
            source_registry=tmp_path / "source-registry.json",
            corpus_manifest=tmp_path / "corpus-manifest.json",
            output=repository / "report.json",
            repository_root=repository,
            device="cpu",
            seed=42,
            repeatability_runs=1,
        )
