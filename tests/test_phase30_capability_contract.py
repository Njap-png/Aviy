from __future__ import annotations

import json

import pytest

from aviy.evaluation.benchmarks import BenchmarkCase, BenchmarkSuite, run_benchmark
from aviy.evaluation.capability import (
    build_benchmark_run_contract,
    inspect_inference_artifact,
    run_inference_benchmark,
    validate_capability_report,
)
from aviy.inference.runtime import save_inference_artifact
from aviy.models.base_model import AviyBaseLM, BaseModelConfig
from aviy.tokenizer.bpe import ByteBPETokenizer


def make_artifact(tmp_path):
    model = AviyBaseLM(
        BaseModelConfig(
            vocab_size=256,
            context_length=32,
            d_model=16,
            n_layers=1,
            n_heads=2,
            d_ff=32,
        )
    )
    tokenizer = ByteBPETokenizer()
    artifact = tmp_path / "artifact"
    save_inference_artifact(model, tokenizer, artifact)
    return artifact


def make_suite() -> BenchmarkSuite:
    return BenchmarkSuite(
        "english-smoke",
        (
            BenchmarkCase(
                case_id="case-001",
                dimension="language_generation",
                prompt="Write a short greeting.",
                expected="Hello.",
            ),
            BenchmarkCase(
                case_id="case-002",
                dimension="mathematics",
                prompt="What is two plus two?",
                expected="4",
            ),
        ),
    )


def write_suite_manifest(tmp_path, suite: BenchmarkSuite):
    path = tmp_path / "suite-manifest.json"
    path.write_text(
        json.dumps(
            {
                "format": "aviy-benchmark-suite-v1",
                "suite": suite.name,
                "case_ids": [case.case_id for case in suite.cases],
                "language": "en",
                "dataset_status": "approved",
                "rights_review_status": "verified",
                "provenance_complete": True,
                "rights_evidence_reference": "synthetic-test-evidence-only",
                "rights_reviewer": "synthetic-test-fixture",
                "rights_reviewed_at": "2026-12-03T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    return path


def test_preflight_verifies_artifact_without_loading_weights(tmp_path, monkeypatch):
    artifact = make_artifact(tmp_path)

    def forbidden_load(*args, **kwargs):
        raise AssertionError("preflight must not deserialize model weights")

    monkeypatch.setattr("torch.load", forbidden_load)
    report = inspect_inference_artifact(artifact)

    assert report["ready"] is True
    assert report["preflight_loads_weights"] is False
    assert report["preflight_runs_inference"] is False
    assert report["blockers"] == []


def test_preflight_fails_closed_for_missing_artifact(tmp_path):
    report = inspect_inference_artifact(tmp_path / "missing")
    assert report["ready"] is False
    assert report["blockers"] == ["artifact_directory_missing"]


def test_preflight_detects_weight_tampering(tmp_path):
    artifact = make_artifact(tmp_path)
    weights = artifact / "model.pt"
    weights.write_bytes(weights.read_bytes() + b"tampered")

    report = inspect_inference_artifact(artifact)
    assert report["ready"] is False
    assert report["blockers"] == ["model.pt_hash_mismatch"]


def test_focused_suite_validation_does_not_require_all_dimensions():
    suite = make_suite()
    suite.validate(require_all_dimensions=False)

    with pytest.raises(ValueError, match="missing dimensions"):
        suite.validate()


def test_focused_benchmark_reports_only_present_dimensions():
    suite = make_suite()
    report = run_benchmark(
        suite,
        lambda prompt: "Hello." if "greeting" in prompt else "4",
        require_all_dimensions=False,
        repeatability_runs=2,
    )

    assert report["cases"] == 2
    dimensions = report["dimensions"]
    assert isinstance(dimensions, dict)
    assert set(dimensions) == {"language_generation", "mathematics"}
    assert report["score_rate"] == 1.0


def test_contract_binds_artifact_suite_scorer_and_generation(tmp_path):
    artifact = make_artifact(tmp_path)
    suite = make_suite()
    manifest = write_suite_manifest(tmp_path, suite)

    contract = build_benchmark_run_contract(
        artifact,
        suite,
        manifest,
        seed=17,
    )

    assert contract["format"] == "aviy-capability-benchmark-contract-v2"
    contract_hash = contract["contract_sha256"]
    assert isinstance(contract_hash, str)
    assert len(contract_hash) == 64
    model = contract["model"]
    dataset = contract["evaluation_dataset"]
    scorer = contract["scorer"]
    assert isinstance(model, dict)
    assert isinstance(dataset, dict)
    assert isinstance(scorer, dict)
    assert model["model_sha256"]
    assert model["tokenizer_sha256"]
    assert model["model_config_sha256"]
    assert dataset["suite_manifest_sha256"]
    assert len(dataset["suite_content_sha256"]) == 64
    assert scorer["id"] == "normalized_exact_match"
    assert contract["seed"] == 17
    training_provenance = contract["training_provenance"]
    assert isinstance(training_provenance, dict)
    assert training_provenance["capability_execution_permitted"] is False


def test_contract_rejects_suite_manifest_case_id_mismatch(tmp_path):
    artifact = make_artifact(tmp_path)
    suite = make_suite()
    manifest = write_suite_manifest(tmp_path, suite)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    value["case_ids"] = ["different-case"]
    manifest.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="case IDs"):
        build_benchmark_run_contract(artifact, suite, manifest)


def test_contract_rejects_unverified_evaluation_rights(tmp_path):
    artifact = make_artifact(tmp_path)
    suite = make_suite()
    manifest = write_suite_manifest(tmp_path, suite)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    value["rights_review_status"] = "unverified"
    manifest.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(PermissionError, match="rights review"):
        build_benchmark_run_contract(artifact, suite, manifest)


def test_capability_execution_is_blocked_without_training_provenance(tmp_path):
    artifact = make_artifact(tmp_path)
    suite = make_suite()
    manifest = write_suite_manifest(tmp_path, suite)

    with pytest.raises(PermissionError, match="training provenance"):
        run_inference_benchmark(artifact, suite, manifest)


def test_contract_fingerprint_changes_when_case_content_changes(tmp_path):
    artifact = make_artifact(tmp_path)
    suite = make_suite()
    manifest = write_suite_manifest(tmp_path, suite)
    original = build_benchmark_run_contract(artifact, suite, manifest)

    changed_case = BenchmarkCase(
        case_id="case-001",
        dimension="language_generation",
        prompt="A materially different prompt.",
        expected="A different expected answer.",
    )
    changed_suite = BenchmarkSuite(
        suite.name,
        (changed_case, suite.cases[1]),
    )
    changed = build_benchmark_run_contract(artifact, changed_suite, manifest)

    original_dataset = original["evaluation_dataset"]
    changed_dataset = changed["evaluation_dataset"]
    assert isinstance(original_dataset, dict)
    assert isinstance(changed_dataset, dict)
    assert original_dataset["suite_manifest_sha256"] == changed_dataset["suite_manifest_sha256"]
    assert original_dataset["suite_content_sha256"] != changed_dataset["suite_content_sha256"]


def test_preflight_fails_closed_for_non_object_manifest(tmp_path):
    artifact = make_artifact(tmp_path)
    (artifact / "manifest.json").write_text("[]", encoding="utf-8")

    report = inspect_inference_artifact(artifact)

    assert report["ready"] is False
    assert report["blockers"] == ["artifact_manifest_invalid"]



def test_capability_report_binds_contract_scorer_and_results(tmp_path):
    import hashlib

    artifact = make_artifact(tmp_path)
    suite = make_suite()
    manifest = write_suite_manifest(tmp_path, suite)
    contract = build_benchmark_run_contract(artifact, suite, manifest)
    results = run_benchmark(
        suite,
        lambda prompt: "Hello." if "greeting" in prompt else "4",
        require_all_dimensions=False,
        repeatability_runs=2,
    )
    scorer = contract["scorer"]
    assert isinstance(scorer, dict)
    report = {
        "format": "aviy-capability-benchmark-report-v2",
        "synthetic": False,
        "claim_type": "observed_model_output_not_general_capability_proof",
        "contract": contract,
        "contract_sha256": contract["contract_sha256"],
        "scoring_limitations": scorer["limitations"],
        "results": results,
    }
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    report["report_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    validate_capability_report(report)

    tampered = dict(report)
    tampered["synthetic"] = True
    with pytest.raises(ValueError, match="claim metadata"):
        validate_capability_report(tampered)



def test_contract_can_bind_a_batch8_measurement_manifest(tmp_path):
    artifact = make_artifact(tmp_path)
    suite = make_suite()
    manifest = write_suite_manifest(tmp_path, suite)

    contract = build_benchmark_run_contract(
        artifact,
        suite,
        manifest,
        measurement_suite_manifest_sha256="f" * 64,
    )

    dataset = contract["evaluation_dataset"]
    assert isinstance(dataset, dict)
    assert dataset["measurement_suite_manifest_sha256"] == "f" * 64


def test_contract_rejects_invalid_batch8_manifest_fingerprint(tmp_path):
    artifact = make_artifact(tmp_path)
    suite = make_suite()
    manifest = write_suite_manifest(tmp_path, suite)

    with pytest.raises(ValueError, match="measurement_suite_manifest_sha256"):
        build_benchmark_run_contract(
            artifact,
            suite,
            manifest,
            measurement_suite_manifest_sha256="not-a-digest",
        )
