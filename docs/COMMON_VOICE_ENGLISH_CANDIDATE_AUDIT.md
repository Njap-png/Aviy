# Common Voice English Candidate: Automated Audit

**Audit date:** 2026-11-30T10:07:37.294618+00:00
**Pinned revision:** `f14632113254ae3d562e0464f0e23721a273ba36`
**Candidate:** `data/corpus_pilots/common_voice_en_cc0_f14632113254/full_candidate.jsonl`

## Result

The automated screening completed against all **58,652** candidate records.

| Measure | Result |
|---|---:|
| Candidate records | 58,652 |
| Previously human-reviewed for content suitability | 50 |
| Remaining records not individually reviewed | 58,602 |
| Unique normalized text values | 58,652 |
| Duplicate normalized text records | 0 |
| Record hash mismatches | 0 |
| Source revision mismatches | 0 |
| Invalid or duplicate source line references | 0 |
| Authorization flag violations | 0 |

## Pattern-screening findings

The audit checks record hashes, source revision and line references, review-state metadata, control characters, and simple email, URL, and phone-number patterns.

Detailed counters and up to five examples for each finding are retained in the local machine-readable report:

`data/corpus_pilots/common_voice_en_cc0_f14632113254/provenance_investigation/automated_screening_report.json`

These patterns are triage signals only. They do not establish that records are safe, appropriate, or free of personal information.

## License and provenance

The preserved upstream license file contains a CC0 1.0 declaration: **True**.

Its Git blob hash matches the pinned source license blob: **True**.

The pinned upstream documentation files present locally are recorded in the machine-readable report.

The candidate records identify a source repository, revision, filename, line number, and text hash. They do not contain individual citations, authors, or originating URLs. Therefore, the origin and rights of every underlying sentence have not been established.

A repository license declaration is not, by itself, proof that every underlying sentence is cleared for worldwide AI training.

## Review decision and limitations

- The 50 previously reviewed records retain content-suitability approval only.
- The other 58,602 records remain unreviewed individually, as requested.
- No additional human review was performed.
- Automated screening does not substitute for individual review, source provenance, or privacy clearance.
- This sentence collection is speech-oriented and supplementary, not a general-purpose pretraining corpus.

## Governance

**Status: `QUARANTINED_PENDING_SOURCE_AND_RECORD_REVIEW`**

The source is not approved. Privacy clearance has not been established. The following authorization flags remain false:

- `corpus_training_authorized`
- `corpus_tokenizer_training_authorized`
- `tokenizer.production_training_authorized`
- `training.pretraining_authorized`

No tokenizer training or Base pretraining is authorized by this audit.

## Reproducibility

Reusable audit implementation: `scripts/audit_common_voice_candidate.py`

Local detailed output: `data/corpus_pilots/common_voice_en_cc0_f14632113254/provenance_investigation/automated_screening_report.json`
