# Phase 30 Batch 1 — Capability Benchmark Contract

## Purpose

Batch 1 introduces a read-only preflight and a provenance-bound contract for future Aviy Base capability evaluations. It does not claim that Aviy has achieved any capability score.

## What is implemented

- `inspect_inference_artifact` checks the exported artifact format, model type, tokenizer format, random-initialization policy, model configuration, and SHA-256 hashes of the model and tokenizer files.
- Preflight does not deserialize weights, execute inference, download data, or start training.
- `BenchmarkSuite.validate(require_all_dimensions=False)` supports focused suites while preserving the existing all-dimensions default.
- `run_benchmark(..., require_all_dimensions=False)` reports only dimensions represented by the supplied cases.
- `build_benchmark_run_contract` binds the model artifact manifest, model weights, tokenizer, model configuration, evaluation-suite manifest, the canonical hash of every case ID/dimension/prompt/expected answer, complete exact-match normalization and scoring implementation, generation settings, seed, and runtime environment. The suite-content hash prevents changing benchmark prompts or expected answers while reusing the same case IDs and manifest.
- Evaluation suite manifests must identify an English suite, matching case IDs, and declare provenance and rights-review metadata. These declarations are not treated as independent verification.
- The only scorer currently supplied is normalized exact match. It is not a general measure of reasoning, factuality, calibration, safety, or instruction-following quality.

## Explicit execution blocker

The current inference artifact format and runtime do not independently verify completed training provenance. The inference runtime itself reports training status as unverified. A hash-valid artifact can therefore still contain randomly initialized weights.

The suite-manifest fields are also declarations only: Batch 1 has no trusted verifier for evaluation-dataset rights or provenance. The Batch 1 contract therefore records both training and evaluation-data verification as unverified, with execution disabled.

For that reason, `run_inference_benchmark` fails closed until trusted verifiers bind the exported weights to a completed, authorized training run and independently validate the evaluation dataset's rights and provenance. This is intentional: Batch 1 must not produce plausible-looking scores from an untrained random model.

## Synthetic tests

The tests create tiny model/tokenizer artifacts and suite manifests under pytest temporary directories. These fixtures test software integrity and rejection behavior only. They are synthetic, do not represent an approved evaluation dataset, and must never be reported as Aviy model capability results.

## Not included

- No dataset downloads or dataset approval.
- No legal/public-domain determinations.
- No tokenizer training, Base pretraining, SFT, or other training.
- No model checkpoint or corpus committed.
- No changes to the protected `data/instruction/dolly_15k/source_records.jsonl`.

## Next required engineering step

Implement a trusted, read-only training-provenance verifier that checks the actual training completion record, signed stage-specific approval, dataset fingerprint, tokenizer fingerprint, model configuration, and exported weight fingerprint. Only after that verifier passes should a real benchmark run be permitted.

Even after that gate, capability reports must clearly identify the dataset, scorer, test coverage, hardware, generation settings, and limitations. Statistical significance must not be claimed without an appropriate repeated-sample design.
