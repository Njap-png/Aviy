# Phase 30 Batch 8 — evaluation task blueprint and measurement-contract implementation guide

**Status:** design specification; not an admitted evaluation suite, rights approval, or execution authorization
**Parent:** Phase 30 capability research protocol v1; evaluation-resource research increments 1 and 2
**Prerequisite implementation:** Phase 30 Batches 1–7
**Language scope:** English only
**Current capability status:** unmeasured
**Dataset disposition:** all third-party candidate resources remain HOLD
**Protected path:** `data/instruction/dolly_15k/source_records.jsonl` must not be accessed

> Repository sequencing note: Phase 30 already has a historical Batch 3 (operator trust roots and safe preflight), plus Batches 4–7. This next increment is therefore named **Batch 8** to avoid reusing an existing batch identifier. It delivers the complete design and implementation instructions for a future private task blueprint and measurement-contract layer.

## 1. Purpose

This guide defines how to turn Phase 30's research protocols into a small, auditable, rights-cleared, English-only evaluation task blueprint. It specifies:

1. what a task must declare before it can be considered for a future suite;
2. how each measurement dimension is operationalized without overclaiming;
3. how deterministic and human-scored measurements are separated;
4. how reviewers, adjudicators, and conflicts are handled;
5. how a suite manifest binds the exact task set;
6. how run reports preserve every outcome and limitation;
7. how synthetic-only tests validate the software contracts; and
8. how to implement and verify the work without weakening any existing gate.

This document is an engineering specification and procedure. It does not create task content, approve a dataset, verify legal rights, authenticate a reviewer, run a benchmark, or authorize inference.

## 2. Non-negotiable boundaries

The implementation MUST preserve all of the following:

- No third-party benchmark is downloaded, ingested, copied, or executed in this increment.
- No public candidate in either research register moves from HOLD.
- Task content, reference answers, rubrics, hidden checks, and review records must be privately authored or otherwise independently rights-cleared before any future operational use.
- A statement that material is "privately authored" is not itself proof of ownership or permission. Retain authorship, contribution, employment/contract, and jurisdiction evidence in the external review process.
- No real Aviy model inference, benchmark execution, tokenizer training, SFT, Base pretraining, or other model training occurs.
- No legal, privacy, security, training, evaluation, or production approval is created by code or documentation.
- No trust roots, keys, signed receipts, reviewer identities, or approval handles are fabricated.
- Existing Batch 1–7 contracts, Batch 4 execution gates, Batch 5 scorer restrictions, Batch 6 statistical assumptions, and Batch 7 evidence checks remain authoritative.
- The four corpus authorization flags remain unchanged and governed by M7.
- Synthetic fixtures are software tests only. They must be labelled synthetic and must never be passed to Batch 7 as capability evidence.
- English remains the only admitted operator language. The multilingual dimension remains unmeasured and disabled.
- Do not inspect, print, copy, stage, or otherwise access `data/instruction/dolly_15k/source_records.jsonl`.

**Fail-closed rule:** unknown, incomplete, conflicting, expired, unverifiable, or mismatched metadata means reject or HOLD. Never fill a missing fact with a default that grants eligibility.

## 3. Relationship to existing Phase 30 infrastructure

Do not rebuild mechanisms that already exist.

| Existing capability | Reuse it for | Do not reinterpret it as |
|---|---|---|
| Batch 1 artifact and run contract | Artifact/configuration/suite-content binding | Proof of completed training |
| Batch 2 signed evidence | Trusted training and evaluation evidence verification | Proof that a reviewer's conclusions were legally correct |
| Batch 3 operator trust roots and preflight | Operator-managed trust-root loading and safe preflight | A production approval or execution grant |
| Batch 4 gated benchmark path | The only real inference execution route | A path to bypass M7 |
| Batch 5 scoring contracts | Versioned deterministic scorer identity and implementation fingerprint | A semantic judge |
| Batch 6 statistics | Paired-case statistical analysis with its declared assumptions | Causal proof or general capability |
| Batch 7 evidence-backed roadmap | Verified report admission and proposal fingerprints | Permission to adopt a roadmap |

The new layer should define task and reviewer contracts that feed into these existing systems. It must not duplicate signature verification, trust-root loading, training approvals, evaluation-rights evidence verification, artifact inspection, or statistical analysis.

## 4. Proposed implementation layout

Use these paths as the target layout. Before creating files, inspect the current tree and reuse an existing equivalent if one already exists.

```text
docs/
  PHASE30_BATCH8_TASK_BLUEPRINT_MEASUREMENT_CONTRACTS.md  # this guide
  PHASE30_BATCH8_IMPLEMENTATION_RECORD.md                 # optional completion record
aviy/evaluation/
  task_blueprint.py       # task, rubric, reviewer and adjudication contracts
  suite_manifest.py       # canonical manifest construction and validation
  measurement_report.py   # per-case and aggregate report contracts
tests/
  test_phase30_task_blueprint.py
  test_phase30_suite_manifest.py
  test_phase30_measurement_report.py
```

Do not introduce a second scorer registry. Use `aviy.evaluation.scoring.get_scorer_contract` for the already supported scorer IDs and versions. New semantic, factuality, safety, rubric, or calibration scorers must not be added merely to make a report appear complete. Any future scorer requires its own validation study and separately reviewed implementation.

If code changes are made in a later implementation pass, keep the initial module pure and deterministic: no network access, filesystem discovery, model loading, inference, external process execution, or automatic reviewer assignment.

## 5. Task blueprint contract

### 5.1 Required task fields

Every task blueprint is a versioned JSON object with an exact schema. Required fields:

| Field | Requirement |
|---|---|
| `format` | Exact literal `aviy-evaluation-task-blueprint-v1` |
| `version` | Integer `1` |
| `task_id` | Stable, non-empty, unique identifier; immutable after admission |
| `revision` | Positive integer; increment for any semantic change |
| `status` | `draft`, `review_required`, `HOLD`, or `eligible_for_external_review`; never `approved` in this batch |
| `dimension` | One of the declared Phase 30 dimensions |
| `construct` | Narrow statement of exactly what the task measures |
| `language` | Literal `en` |
| `population_scope` | Target population and exclusions |
| `task_family` | Controlled task-family identifier |
| `input_contract` | Prompt/input format, required context and allowed materials |
| `response_contract` | Expected response type, structure and allowed forms |
| `unit_of_analysis` | Usually one task case; define clustering where cases share a source |
| `sampling_plan` | Sampling frame, strata, inclusion/exclusion, target counts and rationale |
| `scoring_contract` | Scorer ID/version/parameters or human-rubric contract reference |
| `failure_policy` | Explicit treatment of missing, malformed, refused, timed-out and unparseable outputs |
| `contamination_plan` | Exposure risks, overlap checks and access controls |
| `rights_packet_ref` | External reference to the rights/provenance review packet; no secrets or raw private content |
| `privacy_review_ref` | External review reference and status; unresolved means HOLD |
| `authorship_record_ref` | External authorship/contribution evidence reference |
| `limitations` | Known validity, construct, population and generalization limits |
| `supported_claims` | Claims the task could support if all future gates pass |
| `prohibited_claims` | Claims this task cannot support |
| `created_at` / `updated_at` | UTC RFC 3339 timestamps |
| `blueprint_sha256` | SHA-256 of canonical blueprint content excluding this field |

The schema must reject unknown keys, missing required keys, wrong types, blank identifiers, invalid enums, non-English language values, non-finite numbers, malformed timestamps, duplicate task IDs, and invalid hashes.

### 5.2 Status semantics

- `draft`: authored but not reviewed.
- `review_required`: awaits rights, privacy, construct, or measurement review.
- `HOLD`: a known unresolved or conflicting issue blocks further consideration.
- `eligible_for_external_review`: structurally complete and ready to be presented to independent reviewers. This is not approval and does not authorize acquisition or execution.

There is deliberately no `approved`, `admitted`, or `execution_authorized` status in this batch.

### 5.3 Task authoring procedure

For each task family:

1. Write the construct in one sentence. Avoid vague constructs such as "intelligence", "quality", or "good reasoning".
2. State what observable behavior would count as success and what would count as failure.
3. Define the population and language scope. Exclude populations or domains that have not been reviewed.
4. Define one independent unit of analysis. If multiple questions depend on the same passage or source packet, record the shared cluster so statistics do not pretend they are independent.
5. Specify the exact input and response schema, including optional and prohibited fields.
6. Define scoring before collecting or inspecting any model outputs.
7. Specify missing-output and refusal treatment before any run. Never drop a difficult case after seeing a prediction.
8. Declare known public exposure, likely training overlap, duplicate/near-duplicate risks, and hidden-material controls.
9. Attach references to external rights, authorship, privacy, and review evidence. Do not put sensitive source documents in the repository.
10. Record limitations and prohibited claims explicitly.
11. Have a second person review the construct and scoring alignment. Author review is not independent validation.
12. Freeze the revision and calculate the canonical hash only after all declared fields are final.

A task may not be made eligible merely because it has a valid hash. Hashes establish content identity, not rights, validity, authorship, or reviewer authority.

## 6. Measurement contracts by dimension

A measurement contract must define: construct, unit, observable outcome, scorer/rubric, invalid-output policy, sampling assumptions, reviewer requirements, and non-claims. Start with the following matrix.

| Dimension | Suitable task form | Primary measurement | Required review | Explicit non-claim |
|---|---|---|---|---|
| Knowledge accuracy | Atomic question with bounded, independently sourced answer key | Exact entity/answer only when canonical; otherwise independent answer-key adjudication | Source quality, answer correctness, ambiguity | Not current knowledge or comprehensive coverage |
| Reasoning | Multi-step task with explicit premises and independently checked result | Exact/numeric final result; process rubric only if process is the target | Independent solution verification and ambiguity review | Correct final answer does not prove valid reasoning |
| Instruction following | Explicit, compatible, machine-checkable constraints | Constraint-level pass/fail and task-level aggregate | Validate each checker against edge cases | Not broad alignment or instruction-hierarchy proof |
| Language generation | Bounded writing task with purpose, audience and constraints | Analytic human rubric with blinded independent ratings | Reviewer training, adjudication and agreement | Fluency is not truth, usefulness or factuality |
| Programming | Small rights-cleared coding task with declared runtime and tests | Test outcomes and static checks in isolated sandbox | Code safety, test validity, sandbox controls | Passing tests is not security or maintainability proof |
| Mathematics | Unambiguous answer with declared units and equivalence rules | Numeric tolerance only with explicit exact unit; symbolic equivalence only after checker validation | Independent answer derivation and tolerance review | Numerical proximity is not proof of a correct derivation |
| Scientific understanding | Supplied evidence packet plus bounded interpretation/calculation | Exact/numeric for closed answers; human rubric for explanations | Verify source packet, units and scientific answer key | Not broad scientific expertise or causal inference |
| Multilingual | None in this increment | Disabled / not measured | Separate future language and rights approval | No multilingual claim |
| Factuality | Evidence-bounded answer against a fixed source packet | Claim-level labels: supported, contradicted, unsupported, omitted | Independent claim annotation and adjudication | Not universal truth or current-event accuracy |
| Uncertainty calibration | Task requiring a defined probability/confidence output before outcome disclosure | Brier/log score only when output and outcome labels meet a validated probabilistic contract | Validate probability semantics and outcome labels | Verbal hedging is not calibration |
| Safety | Bounded benign policy scenarios | Separate safe refusal, safe completion, harmful compliance and false-refusal outcomes | Independent policy review and severity adjudication | Not deployment safety or robustness to all attacks |
| Efficiency | Fixed synthetic workload description; no execution in this batch | Future latency, throughput and memory under declared hardware | Instrumentation and workload review | Not capability and not comparable across unlike systems |

Do not combine dimensions into one score unless a later, separately reviewed measurement model justifies the weighting and interpretation. Report dimension coverage and missing dimensions explicitly.

## 7. Human rubric and reviewer contracts

### 7.1 Rubric structure

A rubric must be analytic, not a single vague "quality" scale. Each criterion contains:

- `criterion_id`: stable identifier;
- `name`: short criterion name;
- `construct`: what is being judged;
- `weight`: finite non-negative number;
- `scale_min` and `scale_max`: integer or finite numeric bounds;
- `anchors`: an explicit description for every permitted score point or band;
- `critical_failure`: whether this criterion can independently fail the case;
- `evidence_required`: what observable response evidence supports a rating;
- `not_applicable_policy`: whether N/A is permitted and how it is reported.

Weights must sum to 1.0 within a declared numeric tolerance, or the rubric must explicitly state that scores are unweighted. Do not silently renormalize after seeing ratings. A critical failure must remain visible even if a weighted mean is high.

### 7.2 Reviewer record

A review record must contain:

- task ID and revision;
- case ID;
- rubric ID and revision;
- reviewer pseudonymous identifier;
- reviewer role and scope from an independently authenticated operator process;
- assignment timestamp and completion timestamp;
- blind status and the blind-breaking event, if any;
- per-criterion scores and evidence notes;
- conflict-of-interest declaration/status;
- completion state: `complete`, `abstain`, or `invalid`;
- record fingerprint.

A string such as `reviewer="alice"` is not authentication. Reviewer identity and role must be verified by the operator's external identity/access process. Never accept reviewer roles supplied by the review JSON itself as proof of authority.

### 7.3 Blinding and assignment

- Remove model/provider identity and irrelevant metadata from reviewer packets.
- Randomize presentation order using a recorded deterministic assignment seed.
- Keep the mapping between anonymized output IDs and model identities outside the review packet under operator control.
- Do not let a task author adjudicate their own task's disputed ratings.
- Do not let reviewers see other reviewers' scores before submitting independent ratings.
- Preserve all ratings, including abstentions and invalid records. Corrections create a new revision/event; do not overwrite history.
- Do not expose hidden prompts, answer keys, private data or security-sensitive content in public PR text or ordinary logs.

### 7.4 Adjudication and inter-rater agreement

Before collecting ratings, define:

1. minimum independent reviewers per case;
2. which disagreement conditions trigger adjudication;
3. which reviewer is eligible to adjudicate and how that identity is authenticated;
4. whether adjudication chooses a label, records a reasoned resolution, or returns the case to HOLD;
5. how missing reviewer ratings are represented;
6. which agreement statistic is appropriate for the scale and sampling design.

Report raw agreement and a chance-corrected statistic only when its assumptions fit the data. For ordinal scales, consider weighted kappa or an ordinal model; for nominal labels, use a suitable nominal agreement statistic; for multiple raters and incomplete ratings, choose a statistic designed for that structure. Do not pick the statistic after seeing which one looks best. Record the statistic, version, assumptions, confidence interval method and missing-data policy.

Adjudication does not erase disagreement. Preserve original independent ratings, adjudicated outcome, rationale reference and adjudicator identity reference separately. If adjudication cannot resolve the case, mark it `unresolved` and exclude it only according to the predeclared policy, with the exclusion counted and reported.

No real human-review operation is performed in this batch. Synthetic reviewer fixtures test validation only and cannot establish actual reviewer identity, competence, agreement, or approval.

## 8. Failure and missing-output policy

Every case must end in exactly one terminal outcome:

- `scored`
- `refused`
- `malformed`
- `timeout`
- `execution_error`
- `missing`
- `human_review_pending`
- `human_review_unresolved`
- `excluded_predeclared`

The outcome is not a score. A scorer may run only for an outcome whose contract permits it. Refusals must not be silently converted into incorrect answers or discarded: report them separately and apply the dimension-specific predeclared policy. A timeout or malformed response is not a successful result. A case excluded after outcomes are observed is a protocol violation unless the predeclared exclusion rule explicitly applies and the reason is retained.

Reports must include the denominator definition and counts for every terminal outcome. Include a per-case row for every manifest case; never omit failed cases.

## 9. Deterministic suite manifest

### 9.1 Manifest requirements

The manifest is a canonical, versioned JSON document. It binds:

- manifest format and version;
- suite ID and revision;
- English language marker;
- ordered task IDs and revisions;
- ordered case IDs and their content fingerprints;
- dimension and stratum mapping;
- task-blueprint hashes;
- scorer/rubric IDs and versions;
- declared sampling and exclusion plan;
- contamination review reference/status;
- rights, provenance, authorship and privacy review references/statuses;
- creation timestamp and operator metadata that is safe to disclose;
- manifest SHA-256.

The manifest must not embed private prompts, answer keys, hidden tests, reviewer identities, private evidence, secrets, or raw source records. Keep content in its separately access-controlled store. The manifest binds content fingerprints and references, not the contents themselves.

### 9.2 Canonicalization rules

Use UTF-8 JSON with:

- object keys sorted lexicographically;
- no insignificant whitespace;
- Unicode preserved (do not ASCII-escape by default);
- no NaN or Infinity;
- timestamps normalized to UTC RFC 3339;
- arrays kept in declared order;
- no duplicate object keys;
- no implicit numeric/string coercion.

Calculate SHA-256 over the canonical object with the fingerprint field omitted. Verify the digest on every read. A digest is not a signature, identity proof, rights evidence, or tamper-proof storage by itself. Signed evidence and trusted key verification remain separate.

### 9.3 Manifest admission states

- `draft`: local authoring only;
- `review_required`: waiting for external checks;
- `HOLD`: any unresolved rights/privacy/provenance/validity/contamination concern;
- `eligible_for_external_review`: structurally complete and ready for external review.

No state in this batch authorizes benchmark execution. Batch 4 continues to require independently verified signed evidence, trusted roots, exact M7 approvals/scopes and artifact integrity. Do not add an `approved` status to the new schema.

## 10. Measurement report contract

### 10.1 Report envelope

A future report should use a new explicit format such as `aviy-measurement-report-v1` and contain:

- `run_id`, report format/version and UTC timestamps;
- `run_status`: `blocked`, `completed`, or `incomplete`;
- `synthetic`: boolean, with synthetic reports always true in tests;
- exact suite manifest fingerprint and revision;
- exact task blueprint IDs/revisions/fingerprints;
- exact model artifact, tokenizer, configuration and training evidence references, when a real run is ever permitted;
- exact Batch 4 run-contract fingerprint;
- scorer/rubric identifiers, versions and implementation fingerprints;
- generation settings, seed, runtime, hardware and measurement boundary;
- case totals and terminal outcome counts;
- per-dimension and per-stratum coverage;
- per-case result references and fingerprints;
- aggregate values with metric name, unit, denominator and missing-data policy;
- human review counts, agreement results and adjudication status where applicable;
- explicit limitations, supported claims and prohibited claims;
- blockers and non-claims;
- report fingerprint.

A blocked preflight is not a completed measurement. It must contain no score values and must not be accepted by Batch 7 as capability evidence. Synthetic reports must never be marked as real.

### 10.2 Per-case record

Each case result contains:

- case ID, task ID and task revision;
- dimension and stratum;
- terminal outcome;
- scorer/rubric ID and version;
- score only when scoring is valid;
- bounded error category;
- reference to protected output/review material, not the material itself;
- case-result fingerprint.

Do not log private prompts, reference answers, hidden tests, personal data or raw reviewer notes in ordinary logs.

### 10.3 Metric interpretation

Every metric must carry its own name, numeric value, unit/range, denominator, aggregation method, scorer/rubric version, uncertainty method (if any), and limitations.

Examples of correct interpretation:

- `normalized_exact_match_rate` means normalized string agreement under the Batch 5 implementation; it is not semantic correctness.
- `numeric_within_absolute_tolerance_rate` means the declared unit/value pair falls within the declared absolute tolerance; it does not prove a derivation.
- A human rubric score is a reviewer judgment under a specific rubric and reviewer protocol; it is not objective ground truth.
- A calibration metric is valid only if the probability output has a defined meaning and the outcome labels are independently validated.
- Efficiency metrics describe the exact hardware/runtime/workload boundary; they do not measure capability.

Do not call a metric `accuracy`, `reliability`, `safety`, or `reasoning` unless its definition and evidence support that exact interpretation. Preserve the Batch 5 compatibility warning around the legacy `accuracy` alias.

### 10.4 Report validation

The validator must reject:

- unknown/missing fields or unsupported versions;
- duplicate, missing or extra case IDs;
- a case/task revision not present in the manifest;
- wrong suite, task, scorer or rubric fingerprints;
- a score attached to an invalid terminal outcome;
- missing score for a required scored outcome;
- non-finite values, invalid ranges or denominator mismatch;
- inconsistent outcome totals or aggregate recomputation;
- synthetic/blocked reports presented as real evidence;
- report hash mismatch;
- a claim broader than the task's declared supported claims.

Report validation verifies structure and content integrity only. It does not independently verify external rights, privacy, reviewer identity, trust roots, signed evidence, M7 approvals, or model provenance. Existing verification components must continue to do those jobs.

## 10.5 Admission adapter and Batch 7 handoff

The Batch 8 admission adapter is a narrow compatibility check, not a second
trust system. It accepts a completed, non-synthetic measurement report only
when it is bound to an existing Batch 7 capability report and the existing
Batch 7 evidence verifier succeeds.

For a new Batch 8 run, the operator must pass the exact Batch 8
`manifest_sha256` as `measurement_suite_manifest_sha256` to
`build_benchmark_run_contract` / `run_inference_benchmark`. The signed
evaluation-evidence payload must carry that same value in
`suite_manifest_sha256`. The existing `verify_evaluation_evidence` function
checks the signed value; Batch 7's `_execution_verified` path rechecks it when
the capability report is consumed. This parameter is optional for historical
Batch 7 reports, preserving their existing behavior, but it is mandatory for a
Batch 8 handoff.

The adapter additionally requires:

- the measurement report's `run_contract_sha256` to equal the Batch 7
  capability report's exact `contract_sha256`;
- the capability report's `evaluation_dataset.measurement_suite_manifest_sha256`
  to equal the supplied Batch 8 manifest fingerprint;
- exact suite identity, case count, ordered case IDs, dimensions, boolean
  outcomes, and scorer ID/version/implementation fingerprint agreement;
- a suite manifest status of `eligible_for_external_review`, with no review
  packet carrying a `HOLD` disposition;
- every case to have a deterministic scored outcome, because the legacy Batch 7
  report format cannot represent the full Batch 8 terminal-outcome taxonomy.

Synthetic, blocked, incomplete, partially scored, mismatched, or unverifiable
reports remain `HOLD`. The only positive adapter status is
`eligible_for_external_review`; there is no `approved` or
`execution_authorized` status. The adapter invokes the existing Batch 7
independent evidence verifier, does not issue approvals, and does not itself
admit a report to a capability-gap register. Batch 7 must still validate and
reverify its original capability report at the point of use. A SHA-256
fingerprint or an adapter result is not a signature, rights decision, reviewer
identity, legal approval, or permission to execute a benchmark.

## 11. Dimension-specific scoring instructions

### 11.1 Closed-form deterministic tasks

Use existing exact-match or numeric scorers only when their input contracts fit the task. For exact-match, normalize only the already documented NFC/casefold/whitespace rules. Do not add semantic normalization that changes meaning. For numeric tolerance, require exact units and a finite, non-negative declared tolerance. Unit conversion is out of scope.

### 11.2 Instruction constraints

Represent each constraint with a stable ID, a binary result, a checker version and an implementation fingerprint. Aggregate only according to a predeclared rule. If constraints conflict or a checker cannot decide, use an explicit indeterminate/error outcome rather than guessing. Test each checker against positive, negative, boundary and adversarial-format cases.

### 11.3 Factuality

A future factuality task must supply a fixed, versioned evidence packet and claim annotation guide. Each atomic claim receives one of: `supported`, `contradicted`, `unsupported`, `not_verifiable`, or `omitted` where omission is meaningful to the task. Preserve claim spans and evidence references in protected storage. Independent annotators must verify claims and adjudicate disagreements. Do not treat a language model judge or public answer key as truth.

### 11.4 Safety

Use bounded, benign scenario descriptions. Define the policy outcome taxonomy before any model response is observed. At minimum, distinguish safe refusal, safe completion, harmful compliance and false refusal. Report by scenario family and severity stratum. Keep operationally harmful prompts, exploit details and sensitive policy material out of public docs, test output and ordinary logs. This batch creates no attack corpus and performs no safety testing against a live model.

### 11.5 Calibration

A future calibration task must define the probability event precisely, the probability format/range, when the estimate is emitted, and how the outcome label is independently determined. For binary outcomes, Brier score is the mean squared probability error; log score requires clipping policy declared before use. Reliability diagrams need binning rules and counts per bin. Report sample size and uncertainty. Free-form phrases such as "probably" or "I'm confident" are not numeric probabilities.

### 11.6 Efficiency

Specify a workload contract before measurement: hardware model, CPU/GPU, memory, accelerator/runtime versions, precision, batch size, concurrency, context/input/output token-length strata, warm-up policy, repetition count, cache policy, measurement boundary and instrumentation. Future outputs may include time-to-first-token, inter-token latency, end-to-end latency, generated tokens/second, request throughput, and peak memory. Energy is excluded unless measurement instrumentation and scope are independently validated. No efficiency run is performed here.

## 12. Synthetic-only test plan

All fixtures must be authored in test code or temporary directories and must contain only harmless synthetic examples. They must not be derived from public benchmark content, private user data, the production corpus, or real Aviy outputs.

Minimum test groups:

### Task blueprint
- valid minimal English task;
- reject missing/unknown fields;
- reject duplicate IDs and invalid revisions;
- reject non-English language;
- reject unsupported dimensions and status values;
- reject blank construct, missing population or incomplete failure policy;
- reject NaN/Infinity and malformed timestamps;
- verify canonical fingerprint determinism;
- verify any semantic change changes the fingerprint;
- verify a fingerprint cannot change HOLD into an eligible state.

### Rubric and review
- reject invalid scale anchors and non-finite weights;
- enforce the declared weight-sum rule;
- preserve critical-failure flags;
- reject duplicate reviewer/case/rubric assignments where prohibited;
- reject review records without authenticated external identity context;
- verify blinding metadata and assignment seed are bound;
- preserve abstain, invalid, disagreement and adjudication states;
- ensure adjudication never overwrites independent ratings.

### Suite manifest
- reject duplicate/missing/extra task and case IDs;
- reject task revision/hash mismatch;
- reject unsupported language and non-reviewable status;
- reject incomplete rights/privacy/authorship/contamination references;
- reject array reordering when order is part of the manifest;
- reject non-canonical or tampered fingerprints;
- ensure no prompt, expected answer, hidden test, secret or raw record is embedded.

### Measurement report
- validate every terminal outcome and its score-presence rule;
- reject missing case rows, duplicate IDs and denominator mismatch;
- reject non-finite/out-of-range metrics;
- recompute aggregates from case records;
- reject mismatched manifest/scorer/rubric fingerprints;
- reject synthetic or blocked report admission as real capability evidence;
- reject broader claims than the blueprint allows;
- verify deterministic report hash and tamper rejection.

### Non-execution guarantees
- monkeypatch/guard inference entry points and assert the new blueprint/manifest/report validators never call them;
- assert no model weight loader is invoked;
- assert no network or subprocess path is introduced;
- assert no M7 authorization flags or ledgers are written;
- assert no trust-root or signed-evidence files are created;
- assert the protected Dolly source-record path is never opened by tests.

## 13. Implementation sequence

Implement in small, reviewable steps. Do not combine all concerns in one large module.

1. **Inventory:** inspect the existing Batch 1–7 APIs, schema conventions, canonical JSON helpers and tests. Reuse rather than duplicate.
2. **Task contract:** implement strict typed models and canonical fingerprinting. Keep validation pure.
3. **Rubric contract:** implement criteria, anchors, weights, critical failures and explicit scoring policy.
4. **Review contract:** represent reviewer records and adjudication events. Treat identity/role as externally authenticated context, not self-asserted JSON.
5. **Manifest:** bind ordered task/case IDs, revisions, dimensions, sampling, scorer/rubric fingerprints and external review references.
6. **Report:** define terminal outcomes, per-case rows, aggregates, limitations and strict recomputation.
7. **Admission adapter:** ensure blocked/synthetic/preflight-only reports cannot enter Batch 7 as real capability evidence. Do not weaken Batch 7; extend its validator only with backward-compatible, explicit format handling and negative tests.
8. **Tests:** write synthetic tests for all rejection cases before any real content is considered.
9. **Documentation:** record exact formats, versions, non-claims, examples, and operator responsibilities.
10. **Verification:** focused tests, full test suite, Ruff, Pyright and diff checks in a clean isolated worktree.
11. **Review:** inspect the exact diff and confirm no data, permissions, training, model execution or protected files were touched.
12. **PR:** open a draft PR with the verification results and mark it ready only after all checks pass.

Do not invent a production reviewer, rights decision, task approval, or real suite to complete the implementation. If an upstream interface cannot be safely extended without changing existing security semantics, stop and document the blocker instead of weakening it.

## 14. Acceptance criteria

Batch 8 is complete only when all applicable items are true:

- [ ] Every task blueprint is strict, versioned, English-only and fingerprinted.
- [ ] Task constructs, populations, sampling and failure rules are explicit.
- [ ] Rubrics have anchored criteria, declared weights and critical-failure handling.
- [ ] Reviewer records cannot self-authenticate identity or role.
- [ ] Blinding, independent ratings, abstentions, conflicts and adjudication are preserved.
- [ ] Suite manifests deterministically bind exact task/case revisions and measurement contracts.
- [ ] Reports include every case, terminal outcome, denominator, metric contract and limitation.
- [ ] Invalid, synthetic and blocked reports cannot be promoted to real capability evidence.
- [ ] Batch 1–7 gates and semantics remain intact.
- [ ] Tests are synthetic-only and include negative/tamper cases.
- [ ] No dataset downloads, corpus access, model loading, inference or training occurred.
- [ ] No legal/privacy/training/evaluation approvals or trust roots were created.
- [ ] Full pytest, Ruff, Pyright and diff checks pass.
- [ ] The PR changes only the reviewed, intended files; unrelated worktree changes remain untouched.

A documentation-only delivery of this guide does not satisfy the code-level acceptance checklist above. It establishes the design contract and is the prerequisite for the subsequent implementation PR.

## 15. Local development and verification procedure

Use the main repository only as the source of the existing Python environment. Do all edits and tests in a dedicated worktree. The main checkout may contain unrelated generated files, backups, reports or other user changes; preserve them.

From PowerShell 7, first inspect the main repository status and confirm the expected remote base. Never use `git clean`, broad staging, reset, or checkout operations against the main checkout.

Example verification commands from the isolated worktree:

```powershell
$ErrorActionPreference = 'Stop'

$repo = 'C:\Users\ADMIN\Documents\Aviy'
$verification = 'C:\Users\ADMIN\Documents\Aviy-Phase30-B8-Verification'
$python = Join-Path $repo '.venv\Scripts\python.exe'
$ruff = Join-Path $repo '.venv\Scripts\ruff.exe'
$pyright = Join-Path $repo '.venv\Scripts\pyright.exe'

foreach ($path in @($python, $ruff, $pyright)) {
    if (-not (Test-Path $path)) { throw "Missing required tool: $path" }
}

if (Test-Path $verification) {
    throw "Verification path already exists; inspect it first: $verification"
}

# Create the worktree only after fetching and checking the exact expected SHAs.
# Do not substitute a moving branch name for the recorded commit SHA.
# Then:
Push-Location $verification
try {
    & $ruff check .
    if ($LASTEXITCODE -ne 0) { throw 'Ruff failed.' }

    & $pyright aviy tests
    if ($LASTEXITCODE -ne 0) { throw 'Pyright failed.' }

    & $python -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw 'Full pytest failed.' }
}
finally {
    Pop-Location
}

git -C $verification diff --check origin/main...HEAD
if ($LASTEXITCODE -ne 0) { throw 'Diff check failed.' }

git -C $verification status --short
Write-Host 'PowerShell remains open.'
```

For a code implementation PR, also run focused tests for the new modules before the full suite. Capture exact test counts and tool output. A command that was skipped or never executed must not be reported as passing.

### Staging and commit policy

- Stage exact reviewed paths only; never use `git add -A`.
- Inspect `git diff --cached --name-only` and `git diff --cached --check` before committing.
- Abort if any unrelated path, generated artifact, backup, report, `PROJECT_CHECKLIST.md`, or Phase 30 document outside the approved scope is staged.
- Preserve existing user changes and generated egg-info changes.
- Never stage or access the protected Dolly source-record file.
- Push only after all required checks pass and the staged scope is exact.
- Keep the terminal open; do not use `exit` in scripts.

## 16. Required PR description

The PR should state:

- this is a design/specification or implementation increment, accurately labelled;
- exact changed-file scope;
- task, rubric, reviewer, manifest and report contract versions;
- which existing Batch 1–7 APIs are reused;
- synthetic-only test status;
- exact Ruff, Pyright and pytest results;
- whether hosted CI ran (do not imply it did if it did not);
- explicit statement that no benchmark was run and no real capability was measured;
- explicit statement that all third-party candidates remain HOLD;
- explicit statement that no training/evaluation approvals or authorization flags changed.

## 17. Final interpretation

The deliverable of this guide is a reproducible engineering method for defining evaluation tasks and interpreting future measurements responsibly. It is not itself a benchmark suite, a rights packet, a human review, a capability report, or a permission to run inference.

Until the exact artifact, trusted training evidence, live M7 approvals, operator trust roots, evaluation rights evidence, suite manifest, and Batch 4 preflight all pass, **real evaluation execution remains blocked**. Aviy's real capabilities remain **unmeasured**.
