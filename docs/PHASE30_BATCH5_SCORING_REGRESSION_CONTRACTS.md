# Phase 30 Batch 5 — scoring and regression contracts

## Scope and safety boundary

Batch 5 makes benchmark metrics explicit, versioned, reproducible, and auditable. It does not change Batch 4's independent evidence and approval gates. The operator path still requires an integrity-valid artifact, external trust roots, signed training-completion evidence, live M7 Base and tokenizer approvals, and signed evaluation-rights/provenance evidence bound to the exact English suite. Invalid evidence must fail before weights are loaded or a predictor is called.

This batch performs no dataset acquisition, ingestion, tokenizer training, SFT, Base pretraining, or model training. Tests use synthetic fixtures only. No real model benchmark or production approval is created. English remains the only admitted operator suite language.

## Versioned scorer contracts

Scorers are resolved by exact identifier and version. Unknown identifiers and versions are rejected.

| Scorer | Version | Metric | Interpretation |
|---|---:|---|---|
| `normalized_exact_match` | `1` | `normalized_exact_match_rate` | NFC-normalized, case-folded, whitespace-normalized string agreement |
| `numeric_absolute_tolerance` | `1` | `numeric_within_absolute_tolerance_rate` | Numeric agreement within a declared absolute tolerance and exact declared unit |

Every contract carries an implementation SHA-256 fingerprint, metric name, interpretation, and limitations. Numeric scoring requires a non-empty explicit unit and a finite non-negative absolute tolerance. Both prediction and expected value must contain exactly one finite numeric value followed by that exact unit. It does not convert units, infer units, parse prose, or make semantic judgments.

The operator CLI accepts `--scorer`, `--scorer-version`, `--scorer-unit`, and `--scorer-absolute-tolerance`. For example, `--scorer numeric_absolute_tolerance --scorer-version 1 --scorer-unit kg --scorer-absolute-tolerance 0.01` is valid only when every expected and predicted answer is one number followed by the exact unit `kg`. The selected scorer and its parameters are bound into the run contract and report. Unsupported scorer configurations are rejected before live operator authority is initialized.

Exact match is deliberately narrow. It is not a reasoning, factuality, safety, calibration, or instruction-following score. The former duplicate `reliability` field is removed. For source compatibility with earlier callers, reports also carry a deprecated `accuracy` alias equal to `score_rate`; it is explicitly labelled as an alias, included in the deterministic fingerprint, and must never be interpreted without the declared scorer contract. Reports retain a `metric_note` compatibility field that defines `score_rate` as the scorer-defined success rate and repeatability as repeated-call agreement, explicitly not reliability or general capability. The legacy `compare_regression` path accepts only two accuracy-only dictionaries and labels its result as having no contract validation; new callers must use complete v2 reports. Repeatability means agreement among repeated calls for the same case; it is not correctness, reliability, or general capability. At least two predictor calls per case are required before a repeatability metric is emitted.

## Reproducible result reports

Benchmark result format is `aviy-benchmark-v2`. Its deterministic fingerprint binds:

- suite name and full case-content SHA-256;
- seed and complete scorer contract, including implementation fingerprint;
- case IDs, dimensions, predictions, repeated predictions, and per-case scores;
- aggregate and per-dimension score and repeatability metrics;
- optional model, generation, and runtime comparison context.

Elapsed time and throughput are observational fields and are deliberately excluded from deterministic fingerprints. Report validation rejects unknown/missing fields, duplicate case IDs, case-count mismatches, inconsistent aggregates, non-finite metrics, malformed scorer contracts, and fingerprint mismatches. The run contract is versioned as `aviy-capability-benchmark-contract-v2`, and the capability report envelope is versioned as `aviy-capability-benchmark-report-v2` and separately binds its run contract and report content.

A SHA-256 fingerprint detects accidental or unauthorized content changes when compared with a trusted recorded digest; it is not a digital signature and does not establish who produced a report.

## Regression comparisons

Regression comparison first validates both reports, then requires exact compatibility of suite content, scorer contract, seed, case count, and model/generation/runtime comparison context. Dimension coverage and case counts must match. The output reports aggregate score-rate change and each dimension's change. No statistical-significance claim is made.

A change in model artifact, tokenizer, generation configuration, runtime, suite content, or scorer contract requires a new compatible baseline; reports from different contracts are not compared.

## Verification

The tests cover exact-match scope, unknown scorer versions, numeric tolerance and unit rejection, non-finite values, report tampering, duplicate IDs, deterministic fingerprints, and incompatible regression contexts. All benchmark and report fixtures are synthetic. Batch 4 trust-root, evidence, rights, M7 approval, artifact-integrity, and exact-scope gates remain in place.
