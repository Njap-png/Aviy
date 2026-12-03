# Phase 30 Batch 3 — operator trust roots and safe preflight

## Purpose

This batch adds a strict loader for operator-managed Ed25519 public trust roots and a read-only preflight command. It does not create trust keys, make legal determinations, grant training approvals, load model weights, or run inference.

## Trust-root file

The operator supplies an absolute path to a UTF-8 JSON file stored outside the Aviy repository. The file is configuration, not evidence. It contains public keys only:

```json
{
  "format": "aviy-operator-trust-roots-v1",
  "version": 1,
  "keys": [
    {
      "key_id": "operator-training-auditor-2026",
      "role": "training_auditor",
      "public_key": "<base64-encoded 32-byte Ed25519 public key>"
    },
    {
      "key_id": "operator-rights-reviewer-2026",
      "role": "dataset_rights_reviewer",
      "public_key": "<base64-encoded 32-byte Ed25519 public key>"
    }
  ]
}
```

The schema is intentionally strict. Unknown fields, unsupported versions, duplicate key IDs, unsupported roles, malformed Ed25519 keys, missing roles, symlink/reparse-point paths, non-regular files, files larger than 64 KB, and paths inside the repository are rejected. Private-key fields are not accepted.

The operator is responsible for independently verifying reviewer identity, authority, key custody, revocation procedures, and the underlying review process before placing public keys in this file. A valid signature proves only that a configured private key signed the statement and that the signed bytes have not changed. It does not prove the legal review was correct.

## Read-only preflight

From the repository root, run:

```powershell
aviy evaluation preflight `
  --artifact "C:\path\to\exported-artifact" `
  --trust-roots "C:\Aviy-Operator\trust-roots.json" `
  --repository-root "C:\Users\ADMIN\Documents\Aviy" `
  --training-evidence "C:\Aviy-Operator\training-receipt.json" `
  --evaluation-evidence "C:\Aviy-Operator\evaluation-rights.json"
```

The command emits a redacted JSON summary and exits with code 2 because this read-only preflight does not have the live M7 Base/tokenizer approval handles or the loaded benchmark suite needed to complete independent verification. Evidence files are reported only as present or missing; their contents are never printed and their signatures are not claimed to have been verified by this command.

The report always says `capability_execution_permitted: false`. This is deliberate. A valid trust-root configuration is only one input to the later, separately gated benchmark workflow.

## Security boundaries

- No network access or dataset acquisition.
- No training, tokenizer training, weight loading, or inference.
- No legal or privacy judgments are automated.
- No production keys or signed production evidence are stored in the repository.
- Synthetic test keys are generated only in temporary test fixtures.
- Base pretraining, tokenizer training, evaluation rights, source rights, and record rights remain separate approval gates.
- Unknown or conflicting rights evidence remains blocked.
- The protected Dolly source-record file is not accessed by this batch.

## Verification

The focused tests cover valid external configuration, absolute-path enforcement, repository-path rejection, schema/version failures, duplicate IDs, role and key validation, missing required roles, bounded reads, symlink rejection where supported, output redaction, and the invariant that preflight never authorizes capability execution.

## Benchmark API trust-root boundary

The public capability contract and inference-benchmark entry points no longer accept an arbitrary trust-root mapping from the caller. When the complete evidence and live M7 approval inputs are supplied, they require both an explicit trust-root configuration path and repository root, then load the roots through the strict operator loader above. If those paths are omitted, training verification remains blocked. The lower-level signed-evidence verifier still accepts a mapping as a verification primitive; production benchmark entry points do not expose that injection point.

