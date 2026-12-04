"""Operator-facing, fail-closed capability benchmark execution."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import tempfile
from pathlib import Path
from typing import Any, cast

import typer

from aviy.evaluation.benchmarks import BenchmarkCase, BenchmarkSuite
from aviy.evaluation.operator_preflight import app
from aviy.training.authorization import (
    TrainingApprovalHandle,
    TrainingApprovalScope,
    TrainingStage,
)

SUITE_FORMAT = "aviy-benchmark-suite-cases-v1"
SCOPE_FORMAT = "aviy-training-approval-scope-v1"
MAX_OPERATOR_DOCUMENT_BYTES = 1_000_000


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _is_link_component(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    if callable(is_junction) and is_junction():
        return True
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except OSError:
        return False
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_flag)


def _read_external_json(
    path: str | Path, *, repository_root: Path, description: str,
    max_bytes: int = MAX_OPERATOR_DOCUMENT_BYTES,
) -> dict[str, Any]:
    source = Path(path).expanduser()
    if not source.is_absolute():
        raise PermissionError(f"{description} path must be absolute")
    if any(_is_link_component(part) for part in (source, *source.parents)):
        raise PermissionError(f"{description} symlink path rejected")
    resolved = source.resolve(strict=True)
    if _inside(resolved, repository_root.resolve()):
        raise PermissionError(f"{description} must be stored outside the repository")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(resolved, flags)
    with os.fdopen(descriptor, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            raise PermissionError(f"{description} must be a regular file")
        if metadata.st_size > max_bytes:
            raise PermissionError(f"{description} exceeds the size limit")
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise PermissionError(f"{description} exceeds the size limit")
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{description} must be valid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise TypeError(f"{description} must be a JSON object")
    return value


def load_benchmark_suite(path: str | Path, *, repository_root: Path) -> BenchmarkSuite:
    document = _read_external_json(
        path, repository_root=repository_root, description="Benchmark suite"
    )
    if set(document) != {"format", "version", "name", "language", "cases"}:
        raise ValueError("Benchmark suite fields are invalid")
    if document.get("format") != SUITE_FORMAT or document.get("version") != 1:
        raise ValueError("Benchmark suite format or version is unsupported")
    if document.get("language") != "en":
        raise PermissionError("Only English benchmark suites are currently supported")
    raw_cases = document.get("cases")
    if not isinstance(raw_cases, list):
        raise TypeError("Benchmark suite cases must be a list")
    cases: list[BenchmarkCase] = []
    for item in raw_cases:
        if not isinstance(item, dict) or set(item) != {
            "case_id", "dimension", "prompt", "expected"
        }:
            raise ValueError("Benchmark suite case fields are invalid")
        if any(not isinstance(item[key], str) for key in (
            "case_id", "dimension", "prompt", "expected"
        )):
            raise TypeError("Benchmark suite case values must be strings")
        cases.append(BenchmarkCase(
            case_id=cast(str, item["case_id"]),
            dimension=cast(str, item["dimension"]),
            prompt=cast(str, item["prompt"]),
            expected=cast(str, item["expected"]),
        ))
    name = document.get("name")
    if not isinstance(name, str):
        raise TypeError("Benchmark suite name must be a string")
    suite = BenchmarkSuite(name=name, cases=tuple(cases))
    suite.validate(require_all_dimensions=False)
    return suite


def load_approval_scope(
    path: str | Path, *, expected_stage: TrainingStage, repository_root: Path
) -> TrainingApprovalScope:
    document = _read_external_json(
        path, repository_root=repository_root, description="Training approval scope"
    )
    if set(document) != {"format", "version", "scope"}:
        raise ValueError("Training approval scope fields are invalid")
    if document.get("format") != SCOPE_FORMAT or document.get("version") != 1:
        raise ValueError("Training approval scope format or version is unsupported")
    raw = document.get("scope")
    required = {
        "stage", "dataset_fingerprint", "source_registry_fingerprint",
        "corpus_manifest_fingerprint", "tokenizer_fingerprint",
        "training_configuration_fingerprint",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise ValueError("Training approval scope fields are invalid")
    if raw.get("stage") != expected_stage:
        raise PermissionError("Training approval scope stage does not match")
    for key in (
        "dataset_fingerprint", "source_registry_fingerprint",
        "corpus_manifest_fingerprint", "training_configuration_fingerprint",
    ):
        value = raw.get(key)
        if (
            not isinstance(value, str) or len(value) != 64
            or value != value.lower()
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise ValueError(f"Training approval scope {key} is invalid")
    tokenizer_fingerprint = raw.get("tokenizer_fingerprint")
    if tokenizer_fingerprint is not None and (
        not isinstance(tokenizer_fingerprint, str)
        or len(tokenizer_fingerprint) != 64
        or tokenizer_fingerprint != tokenizer_fingerprint.lower()
        or any(char not in "0123456789abcdef" for char in tokenizer_fingerprint)
    ):
        raise ValueError("Training approval scope tokenizer_fingerprint is invalid")
    if expected_stage == "base_pretraining" and tokenizer_fingerprint is None:
        raise ValueError("Base pretraining scope requires a tokenizer fingerprint")
    return TrainingApprovalScope(
        stage=cast(TrainingStage, raw["stage"]),
        dataset_fingerprint=cast(str, raw["dataset_fingerprint"]),
        source_registry_fingerprint=cast(str, raw["source_registry_fingerprint"]),
        corpus_manifest_fingerprint=cast(str, raw["corpus_manifest_fingerprint"]),
        tokenizer_fingerprint=cast(str | None, raw["tokenizer_fingerprint"]),
        training_configuration_fingerprint=cast(
            str, raw["training_configuration_fingerprint"]
        ),
    )


def _existing_path_from_env(name: str, default: str | None = None) -> Path:
    raw = os.environ.get(name, default)
    if not raw:
        raise PermissionError(f"Required operator setting {name} is missing")
    path = Path(raw).expanduser().absolute()
    if (
        not path.exists()
        or any(_is_link_component(part) for part in (path, *path.parents))
    ):
        raise PermissionError(f"Required operator setting {name} is unavailable")
    return path.resolve(strict=True)


def _make_live_authority(
    source_registry: Path, corpus_manifest: Path, repository_root: Path
) -> Any:
    from aviy.security.authentication import AuthenticationService
    from aviy.training.authorization import TrainingApprovalAuthority

    auth_key = os.environ.get("AVIY_TOKEN_SIGNING_KEY")
    if not auth_key or len(auth_key.encode("utf-8")) < 32:
        raise PermissionError("AVIY_TOKEN_SIGNING_KEY is not configured")
    if not os.environ.get("AVIY_TRAINING_APPROVAL_SIGNING_KEY"):
        raise PermissionError("AVIY_TRAINING_APPROVAL_SIGNING_KEY is not configured")
    for description, configured_path in (
        ("Source registry", source_registry),
        ("Corpus manifest", corpus_manifest),
    ):
        if (
            not configured_path.is_absolute()
            or any(_is_link_component(part) for part in (configured_path, *configured_path.parents))
            or not configured_path.is_file()
        ):
            raise PermissionError(f"{description} must be an existing regular file")
    source_registry = source_registry.resolve(strict=True)
    corpus_manifest = corpus_manifest.resolve(strict=True)
    roster_path = _existing_path_from_env("AVIY_TRAINING_APPROVER_ROSTER")
    evidence_root = _existing_path_from_env("AVIY_TRAINING_EVIDENCE_ROOT")
    audit_head = _existing_path_from_env("AVIY_TRAINING_APPROVAL_AUDIT_HEAD")
    auth_db = _existing_path_from_env("AVIY_AUTH_DB", "data/aviy_auth.sqlite3")
    approval_db = _existing_path_from_env(
        "AVIY_TRAINING_APPROVAL_DB", "data/aviy_training_approvals.sqlite3"
    )
    candidate_root = _existing_path_from_env(
        "AVIY_TRAINING_CANDIDATE_ROOT", "data/candidate_reviews"
    )
    if (
        not roster_path.is_file()
        or not evidence_root.is_dir()
        or not audit_head.is_file()
        or not auth_db.is_file()
        or not approval_db.is_file()
        or not candidate_root.is_dir()
    ):
        raise PermissionError("Existing operator files, databases, and directories are required")
    for description, operator_path in (
        ("Approver roster", roster_path),
        ("Training evidence root", evidence_root),
        ("Training approval audit head", audit_head),
    ):
        if _inside(operator_path.resolve(strict=True), repository_root.resolve()):
            raise PermissionError(f"{description} must be stored outside the repository")
    try:
        roster = json.loads(roster_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PermissionError("Training approver roster is missing or invalid") from exc
    if not isinstance(roster, dict):
        raise TypeError("Training approver roster must be a JSON object")
    source_store_root = None
    if os.environ.get("AVIY_SOURCE_REGISTRY_STORE_ROOT"):
        source_store_root = _existing_path_from_env("AVIY_SOURCE_REGISTRY_STORE_ROOT")
        if not source_store_root.is_dir():
            raise PermissionError("Source registry store root must be an existing directory")
    authentication = AuthenticationService(
        database=auth_db, signing_key=auth_key.encode("utf-8")
    )
    return TrainingApprovalAuthority(
        database=approval_db,
        authentication=authentication,
        trusted_approvers=roster,
        source_registry=source_registry,
        corpus_manifest=corpus_manifest,
        evidence_root=evidence_root,
        audit_head=audit_head,
        candidate_root=candidate_root,
        source_registry_store_root=source_store_root,
    )


def _write_report_atomically(report: dict[str, object], destination: Path) -> None:
    if any(_is_link_component(part) for part in (destination, *destination.parents)):
        raise PermissionError("Benchmark report symlink or reparse-point path rejected")
    if destination.exists() or _is_link_component(destination):
        raise FileExistsError("Benchmark report destination already exists")
    if not destination.parent.is_dir():
        raise FileNotFoundError("Benchmark report parent directory must already exist")
    payload = json.dumps(
        report, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            dir=destination.parent, prefix=".aviy-benchmark-", suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # Hard-link publication is atomic and refuses to overwrite an existing report.
        os.link(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


@app.command("benchmark")
def benchmark_command(
    artifact: Path = typer.Option(..., "--artifact"),  # noqa: B008
    suite_path: Path = typer.Option(..., "--suite"),  # noqa: B008
    suite_manifest: Path = typer.Option(..., "--suite-manifest"),  # noqa: B008
    trust_roots: Path = typer.Option(..., "--trust-roots"),  # noqa: B008
    training_evidence: Path = typer.Option(..., "--training-evidence"),  # noqa: B008
    evaluation_evidence: Path = typer.Option(..., "--evaluation-evidence"),  # noqa: B008
    training_approval_id: str = typer.Option(..., "--training-approval-id"),
    tokenizer_approval_id: str = typer.Option(..., "--tokenizer-approval-id"),
    training_scope_path: Path = typer.Option(..., "--training-scope"),  # noqa: B008
    tokenizer_scope_path: Path = typer.Option(..., "--tokenizer-scope"),  # noqa: B008
    source_registry: Path = typer.Option(..., "--source-registry"),  # noqa: B008
    corpus_manifest: Path = typer.Option(..., "--corpus-manifest"),  # noqa: B008
    output: Path = typer.Option(..., "--output"),  # noqa: B008
    repository_root: Path = typer.Option(Path.cwd(), "--repository-root"),  # noqa: B008
    device: str = typer.Option("cpu", "--device"),
    seed: int = typer.Option(42, "--seed", min=0),
    repeatability_runs: int = typer.Option(2, "--repeatability-runs", min=2),
    scorer_id: str = typer.Option("normalized_exact_match", "--scorer"),
    scorer_version: str = typer.Option("1", "--scorer-version"),
    scorer_unit: str | None = typer.Option(None, "--scorer-unit"),
    scorer_absolute_tolerance: float | None = typer.Option(None, "--scorer-absolute-tolerance", min=0.0),
) -> None:
    """Run a benchmark only after every independent evidence and approval gate verifies."""
    try:
        root = repository_root.expanduser().resolve(strict=True)
        artifact_path = artifact.expanduser()
        if not artifact_path.is_absolute():
            raise PermissionError("Inference artifact path must be absolute")
        if any(part.is_symlink() for part in (artifact_path, *artifact_path.parents)):
            raise PermissionError("Inference artifact symlink path rejected")
        artifact_path = artifact_path.resolve(strict=True)
        if not artifact_path.is_dir() or _inside(artifact_path, root):
            raise PermissionError("Inference artifact must be a directory outside the repository")
        destination = output.expanduser().absolute()
        if any(_is_link_component(part) for part in (destination, *destination.parents)):
            raise PermissionError("Benchmark report symlink or reparse-point path rejected")
        if _inside(destination.resolve().parent, root):
            raise PermissionError("Benchmark reports must be written outside the repository")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Benchmark report destination already exists")
        if not destination.parent.is_dir():
            raise FileNotFoundError("Benchmark report parent directory must already exist")
        suite = load_benchmark_suite(suite_path, repository_root=root)
        from aviy.evaluation.scoring import get_scorer_contract

        get_scorer_contract(
            scorer_id, scorer_version, unit=scorer_unit,
            absolute_tolerance=scorer_absolute_tolerance,
        )
        training_scope = load_approval_scope(
            training_scope_path, expected_stage="base_pretraining",
            repository_root=root,
        )
        tokenizer_scope = load_approval_scope(
            tokenizer_scope_path, expected_stage="tokenizer_training",
            repository_root=root,
        )
        _read_external_json(
            suite_manifest, repository_root=root, description="Suite manifest",
            max_bytes=2_000_000,
        )
        _read_external_json(
            training_evidence, repository_root=root, description="Training evidence",
            max_bytes=2_000_000,
        )
        _read_external_json(
            evaluation_evidence, repository_root=root, description="Evaluation evidence",
            max_bytes=2_000_000,
        )
        authority = _make_live_authority(source_registry, corpus_manifest, root)
        training_handle = TrainingApprovalHandle(authority, training_approval_id)
        tokenizer_handle = TrainingApprovalHandle(authority, tokenizer_approval_id)
        from aviy.evaluation.capability import (
            run_inference_benchmark,
            validate_capability_report,
        )

        report = run_inference_benchmark(
            artifact_path,
            suite,
            suite_manifest,
            device=device,
            seed=seed,
            repeatability_runs=repeatability_runs,
            scorer_id=scorer_id,
            scorer_version=scorer_version,
            scorer_unit=scorer_unit,
            scorer_absolute_tolerance=scorer_absolute_tolerance,
            training_evidence_path=training_evidence,
            evaluation_evidence_path=evaluation_evidence,
            trust_roots_path=trust_roots,
            repository_root=root,
            training_approval=training_handle,
            training_scope=training_scope,
            tokenizer_approval=tokenizer_handle,
            tokenizer_scope=tokenizer_scope,
        )
        validate_capability_report(report)
        _write_report_atomically(report, destination)
        results = report.get("results")
        case_count = results.get("cases") if isinstance(results, dict) else None
        typer.echo(json.dumps({
            "status": "completed",
            "report_path": str(destination),
            "report_sha256": report.get("report_sha256"),
            "case_count": case_count,
            "synthetic": False,
        }, sort_keys=True))
    except (
        OSError, ValueError, TypeError, PermissionError, RuntimeError,
        KeyError, sqlite3.Error,
    ) as exc:
        typer.echo(f"Benchmark rejected: {exc}", err=True)
        raise typer.Exit(code=1) from exc
