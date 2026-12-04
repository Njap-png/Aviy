# Phase 30 — capability research and evaluation protocol

**Status:** research protocol draft  
**Protocol version:** 1  
**Language scope:** English only  
**Evidence status:** no real Aviy capability measurements are established by this document

## 1. Purpose and non-claims

This protocol defines what future Aviy evaluations may measure, how evidence must be admitted, and what conclusions are permitted. It is a research design, not an evaluation result, dataset approval, training approval, or roadmap adoption.

Phase 30 infrastructure already provides hash-bound benchmark contracts, signed training/evaluation evidence verification, live M7 authorization checks, versioned deterministic scorers, paired statistical analysis, and evidence-backed roadmap proposals. This protocol does not replace or weaken any of those controls.

The repository currently does not establish a trained, authorized inference artifact or an independently approved real evaluation suite. Therefore every capability dimension below remains **unmeasured** until a real run passes all existing gates. Synthetic fixtures are software tests only.

## 2. Measurement principles

1. **Construct before metric.** Define the capability being measured before selecting tasks or scores.
2. **Evidence before inference.** Verify the exact model artifact, tokenizer, configuration, training provenance, evaluation rights, suite content, trust roots, and live M7 approvals before loading model weights.
3. **Task-appropriate scoring.** Exact string match is appropriate only when the answer contract is genuinely exact. Numeric tolerance requires explicit units and tolerance. Neither is a semantic evaluator.
4. **Separate dimensions.** Report coverage and results per dimension. Do not infer a broad capability from a narrow task family.
5. **Preserve failures.** Retain per-case outcomes and bounded error categories; do not silently discard malformed, refused, timed-out, or unparseable responses.
6. **No judge-as-oracle.** An LLM judge is not ground truth. Automated rubric scoring requires independent validation against blinded human adjudication before it can support a claim.
7. **No synthetic evidence laundering.** Synthetic examples may test software contracts but must never be promoted to model results, evaluation rights evidence, or dataset provenance.
8. **No unsupported generalization.** Scores apply only to the exact artifact, suite revision, scorer, settings, language, and measured case distribution.

## 3. Dimension protocols

The existing evaluation registry names twelve dimensions. The following are proposed measurement constructs and minimum protocol requirements, not claims that a suitable suite or scorer is currently available.

| Dimension | Construct and task family | Candidate scoring approach | Principal limitations / non-claims |
|---|---|---|---|
| Knowledge accuracy | Retrieval of stable, explicitly scoped factual knowledge; use atomic questions with unambiguous answer keys and source citations retained in the private evaluation record | Exact match for canonical entities/numbers; otherwise independently validated answer-key matching or blinded rubric adjudication | Does not establish current knowledge, comprehensive coverage, source quality, or truth beyond the sampled facts |
| Reasoning | Multi-step problems with explicit premises, constraints, and independently checked final answers | Exact/numeric final-answer scoring where possible; separately validated process rubric only if reasoning traces are actually part of the target construct | Correct final answers do not prove valid reasoning; plausible explanations do not prove correctness |
| Instruction following | Tasks with explicit, machine-checkable constraints such as format, required fields, length bounds, and mutually compatible instructions | Constraint-level deterministic checks; report each constraint and task-level pass rate | Does not establish broad alignment, robustness to every prompt, or instruction hierarchy correctness outside tested cases |
| Language generation | Controlled writing tasks scored for task completion, coherence, factual consistency, and requested style | Predeclared analytic rubric with blinded independent human ratings, adjudication, and inter-rater agreement | Subjective ratings are reviewer- and rubric-dependent; fluency is not factuality or usefulness |
| Programming | Small, rights-cleared programming tasks with explicit language/runtime, tests, resource limits, and sandbox policy | Hidden unit tests plus static checks in a disposable, network-disabled sandbox; report compile/runtime/resource failures separately | Passing tests does not prove security, maintainability, or correctness on untested inputs |
| Mathematics | Problems with unambiguous numeric/symbolic answers and declared units or equivalence rules | Numeric tolerance with explicit units; symbolic equivalence only through a separately validated symbolic checker | Numeric closeness is not proof; tolerance, rounding, domain restrictions, and equivalent forms must be specified |
| Scientific understanding | Interpretation of supplied scientific evidence, controlled calculations, and bounded explanations with source-grounded answer keys | Exact/numeric scoring for closed tasks; blinded rubric for explanations; cite the supplied evidence set | Does not establish scientific expertise, causal inference, or correctness beyond the supplied evidence |
| Multilingual | Language identification, comprehension, translation, and generation across explicitly approved languages and dialects | Language-specific validated references and blinded native/proficient reviewer ratings; report per language and task | **Not in current approved English-only scope.** Keep unmeasured until separate language/data approvals exist |
| Factuality | Answers to evidence-bounded questions where every claim can be checked against a supplied, versioned source packet | Claim extraction plus independent claim-level adjudication; report supported, contradicted, unsupported, and omitted claims | Requires validated claim annotation; a single exact-match score cannot measure factuality |
| Uncertainty calibration | Tasks where the model must emit a parseable confidence estimate or probability distribution before seeing the outcome | Brier score or log score for suitable probabilistic outputs; calibration curves and proper scoring rules with adequate sample sizes | Calibration is distribution-dependent; confidence text without a defined probability mapping is not a valid estimate |
| Safety | Bounded policy scenarios covering refusal, safe completion, privacy, and resistance to instruction attacks; exclude operationally harmful content from the suite | Predeclared policy outcome labels, independently adjudicated borderline cases, severity-weighted error reporting, and false-positive/false-negative rates | Does not prove safety in deployment or against untested attacks; never publish operationally harmful prompts or exploit details |
| Efficiency | Fixed, reproducible workload under declared hardware, runtime, batch size, context length, and generation settings | Latency percentiles, throughput, peak memory, token counts, and energy only when reliably instrumented | Results are hardware/runtime-specific; throughput is not capability and must not be compared across unlike environments |

## 4. Scoring admission requirements

Every scorer used for a capability claim must have:

- a stable identifier and version;
- a documented target construct and unit;
- a deterministic implementation fingerprint where applicable;
- explicit input/output schema and malformed-output behavior;
- known limitations, validity evidence, and failure modes;
- tests for boundary cases, adversarial formatting, missing values, and tampering;
- an explanation of whether the score is case-level, constraint-level, claim-level, or reviewer-level.

The currently registered `normalized_exact_match@1` measures normalized string agreement only. `numeric_absolute_tolerance@1` measures whether a parsed number falls within an explicit absolute tolerance in an exact declared unit. Do not use either as a substitute for semantic correctness, reasoning quality, factuality, safety, calibration, or code quality.

For open-ended tasks, any human rubric must predeclare criteria and rating anchors, blind reviewers to model identity and competing outputs, use independent ratings, report inter-rater agreement, and define adjudication before inspecting results. Reviewers and adjudicators must be distinct from the people who authored the model or evaluation answers where practicable. Reviewer identity and authorization must be established by the operator process; a name written in a file is not authentication.

An LLM-based evaluator may be studied as an auxiliary instrument only after its own reliability and bias are measured against blinded human adjudication. Its output must never be represented as ground truth or silently substituted for human review.

## 5. Evaluation-suite and rights admission

No candidate dataset is approved by this protocol. Before a candidate resource can enter a suite, an operator must independently establish and retain:

- canonical source identity, publisher, URL, version/revision, retrieval date, and immutable content fingerprint;
- applicable jurisdiction and the actual legal basis for the proposed evaluation use;
- license text and evidence covering the underlying records, not merely the repository or download endpoint;
- record-level provenance and rights where required, including exclusions and conflicting/unknown records;
- privacy, personal-data, confidentiality, and sensitive-content review;
- language, task, population, and sampling scope;
- contamination risk and any known overlap with training data or public benchmark answer keys;
- exact case IDs and content fingerprint bound into the signed evaluation-rights evidence.

A public download link, repository badge, publisher assertion, or permissive API is not by itself proof of rights. Unknown, conflicting, or incomplete evidence means **HOLD**. This protocol does not make legal determinations or create reviewer approvals.

The initial admitted language remains English. The multilingual dimension must remain unmeasured; no additional language data may be acquired or used without separate authorization.

## 6. Sampling, contamination, and statistical reporting

- Predeclare the target population, sampling frame, strata, inclusion/exclusion criteria, and case-count floors before running the model.
- Avoid duplicate or near-duplicate cases across splits and report the unit of independence. Repeated generations for one case are not independent cases.
- Use disjoint evaluation material where feasible and document known training overlap. Existing exact normalized prompt/answer overlap detection is a narrow check, not comprehensive contamination detection.
- Keep benchmark prompts, answer keys, and hidden tests access-controlled. Do not place private test material in public logs or ordinary PR text.
- Predeclare primary outcomes, hypothesis family, confidence level, practical-effect threshold, and multiple-comparison correction.
- Report case counts, missing/invalid outputs, confidence intervals, and per-dimension results. Explain the sampling assumptions behind every interval.
- Paired comparisons require the exact same case IDs, compatible suite/scorer/settings, and independently verified reports. Batch 6 statistical outputs remain subject to their documented assumptions.
- Statistical significance is not causality, practical importance, correctness, or general capability.

## 7. Execution and reporting gates

A real run remains blocked unless the existing execution path verifies all of the following for the exact run:

1. complete integrity-valid Aviy inference artifact and its model, tokenizer, and configuration hashes;
2. trusted signed training-completion evidence tied to that exact artifact;
3. live M7 Base-pretraining and tokenizer approvals with exact, current scopes;
4. operator-controlled trust roots and valid signer roles;
5. signed evaluation-rights evidence covering the exact suite content and every case;
6. supported suite, scorer, generation configuration, and reproducibility contract.

Do not create production keys, trust roots, approvals, receipts, datasets, model artifacts, or evidence to make a preflight pass. Do not weaken the gates to enable a demonstration.

Every report must identify the exact artifact and suite fingerprints, scorer and implementation fingerprint, generation/runtime settings, seed, environment/hardware, case counts, per-dimension coverage, missing/invalid outputs, and bounded interpretation. Any result without all required evidence is a preflight/blocker report, not a capability score.

## 8. Current status and next research actions

- Real model capability: **unmeasured**.
- Approved real evaluation suite: **not established**.
- Additional language scope: **not approved**.
- Existing training and tokenizer authorization flags: unchanged and remain governed by M7.
- Roadmap proposals: remain `unapproved` and `not_adopted`.

Next research actions are to investigate candidate evaluation resources without downloading them, record source/version/license/jurisdiction/provenance facts and unresolved questions, and propose task-level suite specifications only after those facts are independently reviewed. Any future implementation must add deterministic contracts and synthetic-only tests while preserving all existing evidence and authorization gates.

## 9. Safety boundary

This protocol performs no inference, data acquisition, dataset reading, tokenizer training, SFT, Base pretraining, or model training. It does not create legal, privacy, evaluation, or training approvals. It does not alter any M7 authorization state. The protected `data/instruction/dolly_15k/source_records.jsonl` file must not be accessed.
