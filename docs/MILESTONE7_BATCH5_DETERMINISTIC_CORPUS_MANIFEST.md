# M7 Batch 5 — Deterministic corpus preparation and signed manifests

## Scope

Batch 5 prepares a metadata-only production corpus manifest from an existing M7
candidate-review package. It consumes the existing candidate preparation report,
content/privacy audit, source-registry retrieval provenance, and append-only
record-rights audit. It does not infer legal status, perform human review, or
authorize training.

Only English candidates are considered. A candidate is included only when its
normalized content hash, current content approval, later independent privacy
clearance, current source-registry fingerprints, current record-rights event,
and evidence snapshots all validate. Missing, stale, rejected, held, conflicting,
duplicate, or mismatched records are excluded and listed in the manifest's
quarantine summary. The manifest contains identifiers and hashes, not corpus
text.

## Signing configuration

Use a dedicated random secret of at least 32 bytes, encoded as hexadecimal, and
a deployment-controlled key identifier:

- `AVIY_CORPUS_MANIFEST_SIGNING_KEY`
- `AVIY_CORPUS_MANIFEST_SIGNING_KEY_ID`

This key is separate from `AVIY_TRAINING_APPROVAL_SIGNING_KEY`. Keep it outside
the repository and protect it as a production secret. The key identifier is
not secret; it identifies the trusted key selected by the verifier. Unknown key
IDs and absent/weak keys fail closed. The current implementation uses HMAC-SHA256
and supports one configured trusted key ID per verification invocation.

## API

```python
from aviy.data_ingestion import (
    build_signed_corpus_manifest,
    verify_signed_corpus_manifest,
)

manifest = build_signed_corpus_manifest(
    ingestion_id,
    output_path="data/aviy_corpus/manifests/prepared-corpus.json",
    candidate_root="data/candidate_reviews",
    seed=42,
    train_ratio=0.90,
    validation_ratio=0.05,
    test_ratio=0.05,
)

verification = verify_signed_corpus_manifest(
    "data/aviy_corpus/manifests/prepared-corpus.json",
    ingestion_id=ingestion_id,
    candidate_root="data/candidate_reviews",
)
```

The functions can also receive `signing_key` and `key_id` explicitly. The
verifier requires the trusted key identifier and recomputes the manifest from
current candidate files and review/rights audit state. A valid signature alone
does not make a stale manifest acceptable.

## Determinism and invalidation

Record ordering is by stable record ID. Text normalization is Unicode NFC plus
whitespace collapse. Split assignment hashes the configured seed and group ID,
so related records remain in the same partition. The manifest binds the source
metadata/record fingerprints, candidate report and artifact hashes, content and
privacy event IDs/hashes, record-rights event IDs/hashes, permitted-use scope,
split configuration, and quarantine reasons.

Any change to candidate content, candidate artifacts, source registry
fingerprints, report, review audit, rights audit, or evidence snapshots causes
verification to fail or the affected record to be quarantined. Rebuilding after
a review change produces a new manifest fingerprint.

## Non-authorization guarantees

Every manifest explicitly sets training, tokenizer, Base pretraining, SFT, and
training-started flags to false. The manifest is not a training approval and
does not replace `TrainingApprovalAuthority`. A public-domain claim remains
unverified at the M7-B4 record-rights layer; Base pretraining remains blocked.
Tokenizer and SFT approvals remain separate. No tokenizer/model job is started.

Generated corpus data and manifests belong under ignored runtime data locations;
do not commit real corpus data, evidence snapshots, signing keys, reports,
checkpoints, or generated manifests. Tests should use synthetic fixtures only.
