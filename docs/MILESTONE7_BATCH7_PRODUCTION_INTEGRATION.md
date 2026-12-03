# M7 Batch 7 — Production evidence integration verification

## Purpose

Batch 7 adds integration coverage using real Aviy ingestion, candidate preparation,
human-review audit, record-rights audit, source-registry storage, signed-manifest
generation, stage-specific manifest verification, and training-approval scope
construction. The fixture is created entirely inside pytest temporary directories.

## What the integration tests establish

- A synthetic source is registered and receives a source-level review through the
  real SourceRegistryStore; the resulting live fingerprints are bound into ingestion
  provenance.
- The actual ingestion and candidate-preparation APIs produce the candidate package.
- Content and privacy reviews are recorded through the review service.
- Record-level rights evidence is retained and appended to the real rights audit.
- The signed corpus manifest is built and revalidated using the real signing and
  payload-recomputation code.
- Tokenizer and SFT stages are independently verified when explicitly permitted.
- The actual TrainingApprovalAuthority.build_scope path consumes the M7 manifest
  and live source-registry store.
- Candidate artifact, source-registry, and rights-evidence tampering fail closed.
- Stage mismatch and unverified Base public-domain status remain blocked.
- Readiness inspection does not mutate the manifest, source record, rights audit,
  or approval audit history.

## Synthetic evidence and legal limitations

All evidence bytes, identities, source metadata, URLs, and review records created
by these tests are synthetic fixtures. They exist only to test software behavior.
They are not legal evidence, do not establish a real license, do not verify
public-domain status, and must never be copied into a production source registry.

The fixture deliberately uses OPEN_LICENSE_CLAIM and UNVERIFIED public-domain
status. Base pretraining remains blocked. No real corpus is approved by this batch.

## Approval lifecycle coverage

The existing tests/test_training_authorization.py suite continues to cover the
durable approval ledger's authenticated issuance, independent reviewer roles,
scope mismatch, expiry, revocation, HMAC integrity, evidence integrity, and audit
anchoring. Batch 7 adds the missing integration bridge from a real M7 evidence
package into TrainingApprovalAuthority.build_scope; it does not create production
approval identities or issue a training approval.

## Explicit non-goals

- No dataset downloads or network access
- No training, tokenizer training, or model initialization
- No real legal/public-domain verification
- No production secrets, keys, corpus text, or evidence snapshots committed
- No access to data/instruction/dolly_15k/source_records.jsonl

## Verification

Windows verification must run the focused Batch 7 and existing governance tests,
then Ruff, Pyright, the complete pytest suite, and git diff --check. The integration
fixture uses temporary storage and test-only signing keys. A passing suite
demonstrates software integration only, not legal clearance or training
authorization.
