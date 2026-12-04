# Phase 30 Batch 4 — gated operator benchmark execution

## Purpose

Batch 4 adds the operator-facing benchmark path. The command requires the same independent checks already enforced by the Python benchmark runner: an integrity-valid artifact, external trust roots, a signed training-completion receipt, live M7 Base and tokenizer approvals, and signed rights/provenance evidence bound to the complete English suite.

The command does not create approvals, train a model, download datasets, or make legal judgments. It does not bypass the read-only preflight; that command remains blocked by design.

## External suite document

Store the suite JSON outside the repository. The strict format is:

```json
{
  "format": "aviy-benchmark-suite-cases-v1",
  "version": 1,
  "name": "english-smoke",
  "language": "en",
  "cases": [
    {
      "case_id": "case-001",
      "dimension": "knowledge_accuracy",
      "prompt": "A prompt from an independently reviewed evaluation set",
      "expected": "The expected answer"
    }
  ]
}
```

Only English suites are currently accepted. Case IDs must be unique and each dimension must be one of Aviy's declared evaluation dimensions. The signed evaluation-rights evidence must bind the hash of the complete suite content and each case's record-level review.

## External M7 scope documents

The operator must supply the exact scopes already approved in the live M7 ledger. The CLI does not invent or issue these scopes. Each scope file is an external UTF-8 JSON object with format `aviy-training-approval-scope-v1`, version `1`, and a `scope` object containing all six fields:

- `stage`
- `dataset_fingerprint`
- `source_registry_fingerprint`
- `corpus_manifest_fingerprint`
- `tokenizer_fingerprint`
- `training_configuration_fingerprint`

The Base scope stage must be `base_pretraining` and include a tokenizer fingerprint. The separate tokenizer scope stage must be `tokenizer_training`. Every supplied fingerprint is checked as a SHA-256 digest, then the exact scope is revalidated against the live M7 approval ledger, including expiry, revocation, evidence files, source registry, corpus manifest, and protected audit head.

## Live operator services

The benchmark command uses existing operator-managed services. Configure these settings before invocation:

- `AVIY_TOKEN_SIGNING_KEY`: protected authentication signing key, at least 32 bytes.
- `AVIY_TRAINING_APPROVAL_SIGNING_KEY`: protected M7 approval-ledger HMAC key.
- `AVIY_TRAINING_APPROVER_ROSTER`: external approver roster JSON.
- `AVIY_TRAINING_EVIDENCE_ROOT`: existing evidence directory.
- `AVIY_TRAINING_APPROVAL_AUDIT_HEAD`: existing separately protected audit-head file.
- `AVIY_AUTH_DB`: existing authentication database; defaults to `data/aviy_auth.sqlite3`.
- `AVIY_TRAINING_APPROVAL_DB`: existing approval database; defaults to `data/aviy_training_approvals.sqlite3`.
- `AVIY_TRAINING_CANDIDATE_ROOT`: existing M7 candidate-review directory; defaults to `data/candidate_reviews`.
- `AVIY_SOURCE_REGISTRY_STORE_ROOT`: optional source-registry store root when the deployment uses one.

The command refuses missing databases, roster, evidence directory, candidate directory, or audit head. It does not bootstrap a production ledger or create production keys. The source registry and corpus manifest are supplied explicitly and rechecked by the live M7 authority.

## Run a benchmark

From the repository root, provide absolute paths. All suite, scope, trust-root, and signed-evidence documents must be outside the repository. The output directory must already exist and be outside the repository. The report destination must not already exist.

```powershell
aviy evaluation benchmark `
  --artifact "C:\Aviy-Operator\exported-artifact" `
  --suite "C:\Aviy-Operator\english-suite.json" `
  --suite-manifest "C:\Aviy-Operator\english-suite-manifest.json" `
  --trust-roots "C:\Aviy-Operator\trust-roots.json" `
  --training-evidence "C:\Aviy-Operator\training-receipt.json" `
  --evaluation-evidence "C:\Aviy-Operator\evaluation-rights.json" `
  --training-approval-id "<live-base-approval-id>" `
  --tokenizer-approval-id "<live-tokenizer-approval-id>" `
  --training-scope "C:\Aviy-Operator\base-scope.json" `
  --tokenizer-scope "C:\Aviy-Operator\tokenizer-scope.json" `
  --source-registry "C:\Aviy-Operator\source_registry.json" `
  --corpus-manifest "C:\Aviy-Operator\corpus_manifest.json" `
  --output "C:\Aviy-Operator\reports\benchmark-report.json" `
  --repository-root "C:\Users\ADMIN\Documents\Aviy"
```

The command first validates the suite and scope documents, reconstructs the existing live M7 authority, and calls the fail-closed benchmark runner. That runner verifies the artifact, trust roots, signed evidence, both approval handles and exact scopes, and suite-bound evaluation rights before loading model weights. Only then can inference begin.

The report is written atomically without overwriting an existing file. Standard output contains only completion status, report path, report hash, case count, and the non-synthetic report marker; prompts, expected answers, private keys, evidence payloads, and approval secrets are not printed.

## Current production limitation

The repository currently has no production trust roots, signed real training/evaluation evidence, active production approvals, or exported trained-model artifact. Therefore the new command is expected to reject the current environment. Synthetic fixtures test the orchestration and parsers only; they are not an Aviy capability benchmark.

The only built-in scorer remains normalized exact match. Its result is not a general reasoning, factuality, safety, calibration, or instruction-following score. No production benchmark, dataset acquisition, tokenizer training, or model training is performed by this batch.
