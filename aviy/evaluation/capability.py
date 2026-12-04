"""Verified artifact preflight and provenance-bound model benchmark runs.

This module deliberately separates software readiness from model capability:
preflight never generates text, loads weights, or starts training.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from aviy.evaluation.benchmarks import (
    BenchmarkSuite,
    run_benchmark,
    validate_benchmark_result,
)
from aviy.evaluation.operator_trust import load_operator_trust_roots
from aviy.evaluation.scoring import get_scorer_contract
from aviy.evaluation.trusted_evidence import (
    verify_evaluation_evidence,
    verify_training_evidence,
)
from aviy.inference.generation import GenerationConfig
from aviy.inference.runtime import (
    MANIFEST_FILE,
    MODEL_FILE,
    TOKENIZER_FILE,
    InferenceEngine,
)
from aviy.models.base_model import BaseModelConfig
from aviy.training.authorization import TrainingApprovalHandle, TrainingApprovalScope

BENCHMARK_CONTRACT_FORMAT = "aviy-capability-benchmark-contract-v2"
SUITE_MANIFEST_FORMAT = "aviy-benchmark-suite-v1"
SCORER_ID = "normalized_exact_match"
SCORER_VERSION = "1"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{description} is missing or invalid JSON") from exc
    if not isinstance(value, dict):
        raise TypeError(f"{description} must be a JSON object")
    return value


def inspect_inference_artifact(directory: str | Path) -> dict[str, object]:
    """Read-only validation of the exported artifact's manifest and file hashes.

    This does not deserialize model weights or run inference. It is therefore
    suitable for an operator preflight before a separately approved evaluation.
    """
    root = Path(directory)
    blockers: list[str] = []
    if not root.is_dir():
        return {
            "ready": False,
            "artifact_directory": str(root),
            "blockers": ["artifact_directory_missing"],
        }

    manifest_path = root / MANIFEST_FILE
    if not manifest_path.is_file():
        return {
            "ready": False,
            "artifact_directory": str(root),
            "blockers": ["artifact_manifest_missing"],
        }

    try:
        manifest = _read_json_object(manifest_path, "Inference artifact manifest")
    except (TypeError, ValueError):
        return {
            "ready": False,
            "artifact_directory": str(root),
            "blockers": ["artifact_manifest_invalid"],
        }

    if manifest.get("format") != "aviy-inference-artifact-v1":
        blockers.append("unsupported_artifact_format")
    if manifest.get("model_type") != "AviyBaseLM":
        blockers.append("unsupported_model_type")
    if manifest.get("tokenizer_format") != "aviy-byte-bpe-v1":
        blockers.append("unsupported_tokenizer_format")
    if manifest.get("model_initialization") != "random":
        blockers.append("model_initialization_not_random")
    if manifest.get("pretrained_weights") is not False:
        blockers.append("pretrained_weights_policy_violation")

    raw_config = manifest.get("model_config")
    config_hash: str | None = None
    if not isinstance(raw_config, dict):
        blockers.append("model_config_missing_or_invalid")
    else:
        try:
            config = BaseModelConfig(**raw_config)
            config.validate()
            config_hash = _sha256_bytes(_canonical_json(raw_config).encode("utf-8"))
            if config.initialization != "random" or config.pretrained_weights:
                blockers.append("model_config_initialization_policy_violation")
        except (TypeError, ValueError):
            blockers.append("model_config_invalid")

    declared_files = manifest.get("files")
    file_hashes: dict[str, str] = {}
    if not isinstance(declared_files, dict):
        blockers.append("artifact_file_hash_map_invalid")
    else:
        for filename in (MODEL_FILE, TOKENIZER_FILE):
            expected = declared_files.get(filename)
            if (
                not isinstance(expected, str)
                or len(expected) != 64
                or any(char not in "0123456789abcdef" for char in expected)
            ):
                blockers.append(f"{filename}_hash_missing_or_invalid")
                continue
            file_path = root / filename
            if not file_path.is_file():
                blockers.append(f"{filename}_missing")
                continue
            actual = _sha256_file(file_path)
            if actual != expected:
                blockers.append(f"{filename}_hash_mismatch")
            else:
                file_hashes[filename] = actual

    return {
        "ready": not blockers,
        "artifact_directory": str(root.resolve()),
        "artifact_manifest_sha256": _sha256_file(manifest_path),
        "model_config_sha256": config_hash,
        "file_sha256": file_hashes,
        "model_config": raw_config if isinstance(raw_config, dict) else None,
        "blockers": blockers,
        "preflight_loads_weights": False,
        "preflight_runs_inference": False,
    }


def _validate_suite_manifest(
    path: str | Path,
    suite: BenchmarkSuite,
) -> tuple[dict[str, Any], str]:
    manifest_path = Path(path)
    manifest = _read_json_object(manifest_path, "Benchmark suite manifest")
    if manifest.get("format") != SUITE_MANIFEST_FORMAT:
        raise ValueError("Unsupported benchmark suite manifest format")
    if manifest.get("suite") != suite.name:
        raise ValueError("Suite manifest name does not match the supplied suite")
    expected_ids = [case.case_id for case in suite.cases]
    if manifest.get("case_ids") != expected_ids:
        raise ValueError("Suite manifest case IDs do not match the supplied suite")
    if manifest.get("language") != "en":
        raise ValueError("Only English evaluation suites are currently admitted")
    if manifest.get("dataset_status") != "approved":
        raise PermissionError("Evaluation dataset is not approved")
    if manifest.get("rights_review_status") != "verified":
        raise PermissionError("Evaluation dataset rights review is not verified")
    if manifest.get("provenance_complete") is not True:
        raise PermissionError("Evaluation dataset provenance is incomplete")
    evidence = manifest.get("rights_evidence_reference")
    reviewer = manifest.get("rights_reviewer")
    reviewed_at = manifest.get("rights_reviewed_at")
    if not all(isinstance(item, str) and item.strip() for item in (evidence, reviewer, reviewed_at)):
        raise PermissionError("Evaluation dataset rights evidence is incomplete")
    return manifest, _sha256_file(manifest_path)


def build_benchmark_run_contract(
    artifact_directory: str | Path,
    suite: BenchmarkSuite,
    suite_manifest_path: str | Path,
    *,
    generation: GenerationConfig | None = None,
    seed: int = 42,
    device: str = "cpu",
    scorer_id: str = SCORER_ID,
    scorer_version: str = SCORER_VERSION,
    scorer_unit: str | None = None,
    scorer_absolute_tolerance: float | None = None,
    measurement_suite_manifest_sha256: str | None = None,
    training_evidence_path: str | Path | None = None,
    evaluation_evidence_path: str | Path | None = None,
    trust_roots_path: str | Path | None = None,
    repository_root: str | Path | None = None,
    training_approval: TrainingApprovalHandle | None = None,
    training_scope: TrainingApprovalScope | None = None,
    tokenizer_approval: TrainingApprovalHandle | None = None,
    tokenizer_scope: TrainingApprovalScope | None = None,
) -> dict[str, object]:
    """Build a hash-bound contract without loading model weights or generating."""
    suite.validate(require_all_dimensions=False)
    if measurement_suite_manifest_sha256 is not None and (
        not isinstance(measurement_suite_manifest_sha256, str)
        or len(measurement_suite_manifest_sha256) != 64
        or measurement_suite_manifest_sha256 != measurement_suite_manifest_sha256.lower()
        or any(char not in "0123456789abcdef" for char in measurement_suite_manifest_sha256)
    ):
        raise ValueError("measurement_suite_manifest_sha256 must be a lowercase SHA-256 digest")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string")
    scorer_contract = get_scorer_contract(
        scorer_id, scorer_version, unit=scorer_unit,
        absolute_tolerance=scorer_absolute_tolerance,
    )

    readiness = inspect_inference_artifact(artifact_directory)
    if readiness.get("ready") is not True:
        blockers = readiness.get("blockers")
        raise PermissionError(f"Inference artifact is not ready: {blockers}")

    suite_manifest, suite_hash = _validate_suite_manifest(suite_manifest_path, suite)
    suite_content = {
        "name": suite.name,
        "cases": [
            {
                "case_id": case.case_id,
                "dimension": case.dimension,
                "prompt": case.prompt,
                "expected": case.expected,
            }
            for case in suite.cases
        ],
    }
    suite_content_hash = _sha256_bytes(
        _canonical_json(suite_content).encode("utf-8")
    )
    settings = generation or GenerationConfig()
    settings.validate()
    training_verification: dict[str, Any] = {
        "status": "blocked",
        "capability_execution_permitted": False,
        "blocker": "trusted_training_evidence_not_supplied",
    }
    dataset_verification: dict[str, Any] = {
        "status": "blocked",
        "capability_execution_permitted": False,
        "blocker": "trusted_evaluation_evidence_not_supplied",
    }
    evidence_inputs_supplied = all(value is not None for value in (
        training_evidence_path, evaluation_evidence_path,
        training_approval, training_scope, tokenizer_approval, tokenizer_scope,
    ))
    if evidence_inputs_supplied:
        if trust_roots_path is None or repository_root is None:
            training_verification["blocker"] = "operator_trust_roots_not_supplied"
        else:
            assert training_evidence_path is not None
            assert evaluation_evidence_path is not None
            assert training_approval is not None
            assert training_scope is not None
            assert tokenizer_approval is not None
            assert tokenizer_scope is not None
            operator_roots = load_operator_trust_roots(
                trust_roots_path, repository_root=repository_root
            )
            training_verification = verify_training_evidence(
                training_evidence_path,
                trust_roots=operator_roots,
                artifact=readiness,
                training_approval=training_approval,
                training_scope=training_scope,
                tokenizer_approval=tokenizer_approval,
                tokenizer_scope=tokenizer_scope,
            )
            dataset_verification = verify_evaluation_evidence(
                evaluation_evidence_path,
                trust_roots=operator_roots,
                suite_content_sha256=suite_content_hash,
                case_ids=[case.case_id for case in suite.cases],
                suite_manifest_sha256=measurement_suite_manifest_sha256,
            )
    artifact_hashes = readiness.get("file_sha256")
    model_config_hash = readiness.get("model_config_sha256")
    if not isinstance(artifact_hashes, dict) or not isinstance(model_config_hash, str):
        raise TypeError("Verified artifact fingerprints have invalid types")

    evaluation_dataset: dict[str, object] = {
        "suite": suite.name,
        "suite_manifest_sha256": suite_hash,
        "suite_content_sha256": suite_content_hash,
        "case_count": len(suite.cases),
        "language": suite_manifest["language"],
        "rights_review_status": "declared_not_independently_validated",
        "provenance_status": "declared_not_independently_validated",
        "rights_evidence_reference": suite_manifest["rights_evidence_reference"],
    }
    if measurement_suite_manifest_sha256 is not None:
        evaluation_dataset["measurement_suite_manifest_sha256"] = (
            measurement_suite_manifest_sha256
        )

    contract: dict[str, object] = {
        "format": BENCHMARK_CONTRACT_FORMAT,
        "claim_type": "preflight_with_independent_signed_evidence_checks",
        "training_provenance": training_verification,
        "model": {
            "artifact_manifest_sha256": readiness["artifact_manifest_sha256"],
            "model_sha256": artifact_hashes[MODEL_FILE],
            "tokenizer_sha256": artifact_hashes[TOKENIZER_FILE],
            "model_config_sha256": model_config_hash,
            "model_type": "AviyBaseLM",
        },
        "evaluation_dataset": evaluation_dataset,
        "evaluation_dataset_verification": dataset_verification,
        "scorer": scorer_contract.as_dict(),
        "generation": asdict(settings),
        "seed": seed,
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "requested_device": device,
            "cuda_available": torch.cuda.is_available(),
        },
    }
    contract["contract_sha256"] = _sha256_bytes(
        _canonical_json(contract).encode("utf-8")
    )
    return contract


def run_inference_benchmark(
    artifact_directory: str | Path,
    suite: BenchmarkSuite,
    suite_manifest_path: str | Path,
    *,
    generation: GenerationConfig | None = None,
    seed: int = 42,
    device: str = "cpu",
    repeatability_runs: int = 2,
    scorer_id: str = SCORER_ID,
    scorer_version: str = SCORER_VERSION,
    scorer_unit: str | None = None,
    scorer_absolute_tolerance: float | None = None,
    measurement_suite_manifest_sha256: str | None = None,
    training_evidence_path: str | Path | None = None,
    evaluation_evidence_path: str | Path | None = None,
    trust_roots_path: str | Path | None = None,
    repository_root: str | Path | None = None,
    training_approval: TrainingApprovalHandle | None = None,
    training_scope: TrainingApprovalScope | None = None,
    tokenizer_approval: TrainingApprovalHandle | None = None,
    tokenizer_scope: TrainingApprovalScope | None = None,
) -> dict[str, object]:
    """Run a focused English suite against a verified exported Aviy model.

    The only built-in scorer is normalized exact match. Results must not be
    interpreted as broad reasoning, factuality, safety, or alignment scores.
    """
    settings = generation or GenerationConfig()
    contract = build_benchmark_run_contract(
        artifact_directory,
        suite,
        suite_manifest_path,
        generation=settings,
        seed=seed,
        device=device,
        scorer_id=scorer_id,
        scorer_version=scorer_version,
        scorer_unit=scorer_unit,
        scorer_absolute_tolerance=scorer_absolute_tolerance,
        measurement_suite_manifest_sha256=measurement_suite_manifest_sha256,
        training_evidence_path=training_evidence_path,
        evaluation_evidence_path=evaluation_evidence_path,
        trust_roots_path=trust_roots_path,
        repository_root=repository_root,
        training_approval=training_approval,
        training_scope=training_scope,
        tokenizer_approval=tokenizer_approval,
        tokenizer_scope=tokenizer_scope,
    )
    training_state = contract.get("training_provenance")
    dataset_state = contract.get("evaluation_dataset_verification")
    if (
        not isinstance(training_state, dict)
        or training_state.get("capability_execution_permitted") is not True
        or not isinstance(dataset_state, dict)
        or dataset_state.get("capability_execution_permitted") is not True
    ):
        raise PermissionError(
            "Capability scoring is blocked: trusted verification of completed "
            "training provenance and evaluation-dataset rights/provenance is missing."
        )
    engine = InferenceEngine.from_artifact(artifact_directory, device=device)
    result = run_benchmark(
        suite,
        lambda prompt: engine.generate(prompt, settings),
        seed=seed,
        repeatability_runs=repeatability_runs,
        require_all_dimensions=False,
        scorer_id=scorer_id,
        scorer_version=scorer_version,
        scorer_unit=scorer_unit,
        scorer_absolute_tolerance=scorer_absolute_tolerance,
        comparison_context={
            "model": contract["model"],
            "generation": contract["generation"],
            "runtime": contract["runtime"],
        },
    )
    validate_benchmark_result(result)
    report: dict[str, object] = {
        "format": "aviy-capability-benchmark-report-v2",
        "synthetic": False,
        "claim_type": "observed_model_output_not_general_capability_proof",
        "contract": contract,
        "contract_sha256": contract["contract_sha256"],
        "scoring_limitations": list(get_scorer_contract(
            scorer_id, scorer_version, unit=scorer_unit,
            absolute_tolerance=scorer_absolute_tolerance,
        ).limitations),
        "results": result,
    }
    report["report_sha256"] = _sha256_bytes(
        _canonical_json(report).encode("utf-8")
    )
    return report


def validate_capability_report(report: dict[str, object]) -> None:
    """Reject malformed, tampered, or unsupported capability reports."""
    required = {
        "format", "synthetic", "claim_type", "contract", "contract_sha256",
        "scoring_limitations", "results", "report_sha256",
    }
    if set(report) != required or report.get("format") != "aviy-capability-benchmark-report-v2":
        raise ValueError("Capability report schema or format is invalid")
    contract = report["contract"]
    results = report["results"]
    if not isinstance(contract, dict) or not isinstance(results, dict):
        raise TypeError("Capability report contract and results must be objects")
    if contract.get("format") != BENCHMARK_CONTRACT_FORMAT:
        raise ValueError("Capability report run contract format is unsupported")
    if report["synthetic"] is not False or report["claim_type"] != "observed_model_output_not_general_capability_proof":
        raise ValueError("Capability report claim metadata is invalid")
    limitations = report["scoring_limitations"]
    if not isinstance(limitations, list) or any(not isinstance(item, str) for item in limitations):
        raise ValueError("Capability report scoring limitations are invalid")
    contract_scorer = contract.get("scorer")
    result_scorer = results.get("scorer")
    if not isinstance(contract_scorer, dict) or contract_scorer != result_scorer:
        raise ValueError("Capability report scorer contract does not match benchmark results")
    if limitations != contract_scorer.get("limitations"):
        raise ValueError("Capability report scoring limitations do not match scorer contract")
    declared_contract_hash = report["contract_sha256"]
    if not isinstance(declared_contract_hash, str) or contract.get("contract_sha256") != declared_contract_hash:
        raise ValueError("Capability report contract fingerprint mismatch")
    contract_payload = {key: value for key, value in contract.items() if key != "contract_sha256"}
    actual_contract_hash = _sha256_bytes(_canonical_json(contract_payload).encode("utf-8"))
    if actual_contract_hash != declared_contract_hash:
        raise ValueError("Capability report contract fingerprint mismatch")
    validate_benchmark_result(results)
    payload = {key: value for key, value in report.items() if key != "report_sha256"}
    actual_report_hash = _sha256_bytes(_canonical_json(payload).encode("utf-8"))
    if report["report_sha256"] != actual_report_hash:
        raise ValueError("Capability report fingerprint mismatch")


def save_capability_report(report: dict[str, object], destination: str | Path) -> None:
    """Validate and write a capability report using deterministic key ordering."""
    validate_capability_report(report)
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\\n",
        encoding="utf-8",
    )
