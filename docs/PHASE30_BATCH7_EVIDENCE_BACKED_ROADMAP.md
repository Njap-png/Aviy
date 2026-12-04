# Phase 30 Batch 7 — evidence-backed capability gaps and roadmap proposals

## Scope

This batch adds metadata-only research contracts. It does not execute model inference,
download datasets, train a tokenizer, run SFT or Base pretraining, create approvals, or
approve/adopt a roadmap.

The public library entry points are in `aviy.research.roadmap`:

- `build_capability_gap_register` and `validate_capability_gap_register`
- `build_research_program_set` and `validate_research_program_set`
- `build_roadmap_proposal` and `validate_roadmap_proposal`

## Evidence admission

A capability report is accepted only after the existing
`validate_capability_report` contract succeeds. That validator checks the report,
contract, benchmark result, scorer implementation, and content fingerprints. Batch 7
additionally requires both training provenance and evaluation-dataset verification
to set `capability_execution_permitted=true`. Preflight-only, blocked, malformed,
or synthetic reports cannot support capability findings.

Each capability assessment must supply an explicit per-dimension minimum score rate.
The threshold is an operator-declared assessment criterion, not a universal truth and
not something inferred from benchmark data. Scores below the threshold are recorded as
`observed_gap`; scores meeting it are recorded only as
`no_detected_gap_within_measured_scope`. The latter is not a general capability claim.
Dimensions absent from reports can be recorded as `not_measured`; an empty evidence
set produces `insufficient_evidence`. Infrastructure blockers are stored separately
from model-performance findings.

Optional paired comparisons must include baseline and candidate capability reports
already present in the same register input, plus a Batch 6 statistical report. The
statistical report is recomputed and validated against the exact benchmark result
objects. Its interpretation remains bounded by Batch 6's paired-case, sharp-null
exchangeability, multiplicity, and operational-floor assumptions. Statistical
significance does not establish causality, practical value, correctness, or general
capability.

## Research programs

Every proposal references one or more exact finding IDs and supplies an objective,
hypothesis, prerequisites, method, falsifiable success and failure criteria, risk,
effort category, and stop conditions. Hypotheses are not measured outcomes. The
contract explicitly stores `measured_outcome=null`; it rejects attempts to replace
that field with an unsupported result.

## Roadmap proposals

Roadmap construction binds the proposal to the exact gap-register and research-program
fingerprints. Dependencies are validated and topologically ordered deterministically;
unknown dependencies, self-dependencies, and cycles are rejected. Every sequence item
requires external review. The generated artifact is always marked
`approval_status=unapproved` and `adoption_status=not_adopted`.

SHA-256 fingerprints detect content changes relative to the supplied artifacts. They
are integrity checks, not digital signatures, identity proofs, legal approvals, or
independent evidence of truth.

## Safe use

The module performs no network access and does not read dataset contents. It operates
only on caller-supplied report objects. Keep raw evidence and reports under their
existing access controls; do not embed secrets, private keys, or sensitive source
records in proposals.

Synthetic fixtures in `tests/test_phase30_research_roadmap.py` exercise software
contracts only. They are not capability evidence and must never be promoted into a
real gap register.
