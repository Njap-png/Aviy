# Phase 30 Batch 7 — evidence-backed capability gaps and roadmap proposals

## Scope

This batch adds metadata-only research contracts. It does not execute model inference,
download datasets, train a tokenizer, run SFT or Base pretraining, create approvals, or
approve/adopt a roadmap.

The public library entry points are in `aviy.research.roadmap`. When capability
reports are supplied, callers must also supply `evidence_contexts`, keyed by each
exact report SHA-256. Each context carries the trust-root path, repository root,
training/evaluation receipt paths, and live training/tokenizer approval handles and
scopes. With no evidence reports, callers can still generate an explicit
insufficient-evidence register without an evidence context.

- `build_capability_gap_register` and `validate_capability_gap_register`
- `build_research_program_set` and `validate_research_program_set`
- `build_roadmap_proposal` and `validate_roadmap_proposal`

## Evidence admission

A capability report is accepted only after the existing
`validate_capability_report` contract succeeds. That validator checks the report,
contract, benchmark result, scorer implementation, and content fingerprints. A
report's embedded provenance summary is not treated as proof by itself: every report
must have an `evidence_contexts` entry keyed by its exact `report_sha256`. Batch 7
uses the existing operator trust-root loader, signed training-evidence verifier,
signed evaluation-evidence verifier, and live M7 approval handles/scopes to reverify
the original evidence files. The independently verified results must exactly match
the summaries bound into the capability report. Missing context, stale approvals,
wrong artifacts, mismatched suite cases, or invalid signatures fail closed.
Preflight-only, blocked, malformed, or synthetic reports cannot support capability
findings.

Each evidence context supplies the absolute trust-roots path outside the repository,
repository root, training and evaluation evidence paths, and the training/tokenizer
approval handles and scopes required by the existing M7 authorization APIs. Use a
separate context for each report fingerprint, especially when comparing different
model artifacts. This is an operator-side verification input, not a new approval
mechanism. The current project state has no approved real training/evaluation evidence,
so the expected current assessment is insufficient evidence plus explicit
infrastructure blockers; synthetic test fixtures cannot be used to bypass that state.

Each capability assessment must supply an explicit per-dimension minimum score rate.
The threshold is an operator-declared assessment criterion, not a universal truth and
not something inferred from benchmark data. Scores below the threshold are recorded as
`observed_gap`; scores meeting it are recorded only as
`no_detected_gap_within_measured_scope`. The latter is not a general capability claim.
Dimensions absent from reports or lacking a declared threshold are recorded as
`not_measured`; an empty evidence set produces `insufficient_evidence`. Every
infrastructure blocker is also represented as an `insufficient_evidence` finding
with a stable ID, separately from model-performance findings. Research proposals must
cover every `observed_gap` and every infrastructure-blocker finding.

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
are integrity checks, not digital signatures or identity proofs. Signature and live
approval verification is performed separately through the existing trusted-evidence
and authorization services before a report is admitted. This batch creates no legal,
privacy, training, evaluation, or production approval.

## Safe use

The module performs no network access and does not read dataset contents. It operates
only on caller-supplied report objects. Keep raw evidence and reports under their
existing access controls; do not embed secrets, private keys, or sensitive source
records in proposals.

Synthetic fixtures in `tests/test_phase30_research_roadmap.py` exercise software
contracts only. They are not capability evidence and must never be promoted into a
real gap register.
