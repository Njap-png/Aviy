# M7 Batch 6 — Record-rights integration at training authority

## Production manifest verification

Batch 6 extends the durable training authority to recognize the signed M7 Batch 5
manifest schema. Legacy schema-v1 corpus manifests retain their existing validation
path. A signed M7 manifest is accepted only when the authority is configured with:

- `candidate_root`: the live M7 candidate-review package root;
- `source_registry_store_root`: the live M7 source-registry store containing
  per-source records and evidence snapshots;
- the existing authenticated identity backend.

The authority verifies the manifest signature and recomputes the candidate report,
candidate artifacts, content/privacy review chain, record-rights chain, and evidence
snapshots on scope construction, approval issuance, and approval verification.
It also reloads the live B3 source record and checks its metadata and record
fingerprints against the provenance captured by the candidate report. Each record
must explicitly permit the requested stage. The resulting authority fingerprint
binds the exact manifest bytes, live source record fingerprints, record-rights
event IDs/hashes, and requested stage into the existing signed approval scope.

A caller-supplied readiness result is never consumed by the approval authority.

## Public-domain restriction

Batch 4 record-rights events deliberately report public-domain status as
`UNVERIFIED`. A reviewer declaration or `PUBLIC_DOMAIN_CLAIM` is not legal
verification. Consequently, Base pretraining remains blocked unless every record
has independently verified jurisdiction-specific public-domain evidence in the
record-rights event, in addition to the existing source-level Base gates.
This is intentionally fail-closed; Batch 6 does not create legal determinations.

## Readiness

`inspect_training_readiness` produces a read-only report for tokenizer, Base,
and SFT stages. It does not issue approvals, change evidence, or start jobs.
All authorization and training flags remain false in the report.

## Runtime configuration

Pass `candidate_root` and `source_registry_store_root` when constructing
`TrainingApprovalAuthority` for a signed M7 manifest. Omitting either causes
signed M7 manifests to fail closed. Existing legacy manifest users remain
compatible.

No corpus text, generated manifest, evidence snapshot, signing key, checkpoint,
or runtime artifact belongs in source control. The protected Dolly source file
must not be accessed.
