# Phase 30 Batch 2 — signed evidence checks

## In plain words

Batch 1 checks that the model files and benchmark files have not changed.
Batch 2 adds two more checks before Aviy is allowed to score a model:

1. **Training proof:** a trusted training auditor signs a completion receipt for the exact model. The receipt is not an approval: the benchmark also verifies the actual M7 Base-pretraining approval and separate tokenizer approval from the live ledger.
2. **Dataset proof:** a trusted rights reviewer signs a statement covering the exact benchmark and every test case. The statement must say that source rights, each record's rights, and each record's origin were checked.

Both statements use Ed25519 digital signatures. The public keys must come from a trusted operator-controlled configuration, not from the evidence file. Evidence expires and is tied to hashes, so changing a model or benchmark makes the old proof unusable.

## What this does not prove

A valid signature proves that the trusted key signed the statement and that the statement has not changed. It does **not** prove that the reviewer was correct, that a legal conclusion is correct, or that the underlying review really happened. People responsible for the trusted keys must check those things before adding a key to the trusted configuration.

The verifier does not make legal decisions or approve datasets. It calls the real M7 `TrainingApprovalHandle.verify()` for both the Base and tokenizer approvals on every preflight. M7 rechecks the HMAC ledger, exact scope, expiry, revocation history, evidence files, and current source-registry and corpus-manifest fingerprints. A signed boolean such as `training_approval_verified: true` is not accepted.

## Evidence envelope

Each evidence file is a JSON object with:
- `format`: `aviy-phase30-signed-evidence-v1`
- `key_id`: key name found in the operator's trusted-key configuration
- `payload`: the signed evidence details
- `signature`: Base64 Ed25519 signature over canonical JSON for `payload`

Trusted keys are supplied separately to the verification call. Roles are separate:
- `training_auditor`
- `dataset_rights_reviewer`

The evidence file cannot add its own trusted key.

## Training proof contents

The payload must say training is `completed` and include the exact M7 Base approval ID, tokenizer approval ID, their current corpus-authority fingerprints, and:
- exact artifact manifest hash;
- exact model weights hash;
- exact tokenizer hash;
- exact model configuration hash;
- training run ID;
- training manifest hash;
- tokenizer approval ID;
- expiry timestamp with timezone.

Any mismatch blocks the run.

## Evaluation proof contents

The payload must include:
- hash of the complete benchmark suite content (case IDs, dimensions, prompts and expected answers);
- source-level rights verification;
- a separate entry for every case;
- record-level rights verification, complete origin/provenance, eligibility and an evidence reference for each case;
- expiry timestamp with timezone.

Missing, extra, reordered, or changed cases block the run. Source approval does not replace record approval.

## Operator use and limits

Pass the two evidence file paths, trusted-key configuration, M7 Base approval handle and exact scope, and separate tokenizer approval handle and exact scope to `build_benchmark_run_contract` or `run_inference_benchmark`. Both handles must come from the same deployment-configured `TrainingApprovalAuthority`. Keep trusted public keys in deployment-controlled configuration outside the evidence files and repository. Do not use test keys for real work.

The repository does not currently contain production evidence files, trusted production keys, or real approval handles. Production callers must construct `TrainingApprovalAuthority` using deployment-protected signing keys, trusted approver roster, audit-head location, and live M7 candidate/source-registry stores. Never accept caller-created approval JSON as a substitute. The training receipt must be produced only after those checks have actually been completed and independently reviewed.

Evidence reads are bounded to 2 MB and reject symlinks and non-regular files. Tests create temporary keys and synthetic approval-authority doubles only. They are software tests, not legal evidence, training approvals, or model results. The M7 authority's own tests remain the proof for its real SQLite expiry, revocation, live-manifest, and scope checks. No download, training, tokenizer training, or benchmark inference is performed by these tests.

The protected `data/instruction/dolly_15k/source_records.jsonl` file must not be accessed.
