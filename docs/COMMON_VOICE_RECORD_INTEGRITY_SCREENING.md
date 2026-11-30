# Common Voice English — Record Integrity Screening

## Purpose

This screening creates a reproducible sidecar exclusion manifest for records
containing unexpected control characters. It does not rewrite or delete source
candidate records.

## Inputs and outputs

- Input: `data/corpus_pilots/common_voice_en_cc0_f14632113254/full_candidate.jsonl`
- Scanner: `scripts/screen_common_voice_record_integrity.py`
- Manifest: `data/corpus_pilots/common_voice_en_cc0_f14632113254/provenance_investigation/record_integrity_exclusion_manifest.json`
- Report: `data/corpus_pilots/common_voice_en_cc0_f14632113254/provenance_investigation/record_integrity_screening_report.json`

Each flagged record is identified by its candidate record number and SHA-256
of its original JSONL line. The manifest marks it excluded from downstream
derivatives pending review. The original candidate is not modified.

## Governance status

The Common Voice candidate remains:

`QUARANTINED_PENDING_SOURCE_AND_RECORD_REVIEW`

This automated check is not a substitute for individual content review,
privacy clearance, source-level rights assessment, or per-record provenance.
The absence of per-record citations, author identities, and origin URLs means
those rights and provenance questions remain unresolved.

The 50 previously reviewed records retain content-suitability approval only.
The remaining records are not promoted to human-approved status.

All source, privacy, worldwide-rights, tokenizer-training, pretraining, and
SFT authorization flags remain false. This screening does not authorize
training or production corpus registration.
