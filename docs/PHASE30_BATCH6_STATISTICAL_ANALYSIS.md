# Phase 30 Batch 6 — statistical validity and reproducible experiment analysis

## Scope and safety boundary

Batch 6 adds statistical analysis to compatible Batch 5 benchmark reports. It does not weaken Batch 4's trust-root, signed training evidence, evaluation-rights evidence, live M7 approval, artifact-integrity, or exact-suite gates. No real benchmark, model-weight load, or predictor invocation is part of this batch. Tests use synthetic fixtures only.

No dataset acquisition/ingestion, tokenizer training, SFT, Base pretraining, model training, legal approval, production evidence, or training approval is created. English remains the only admitted operator suite language.

## Paired case-level analysis

`aviy.evaluation.statistics.analyze_regression` validates both `aviy-benchmark-v2` reports and requires compatible suite content, comparison context, seed, scorer contract, and exact case IDs/dimensions. It computes candidate-minus-baseline binary score differences by case. Repeated predictor calls remain metadata about repeatability; they are not counted as additional independent cases.

The analysis provides:
- deterministic percentile paired-case bootstrap confidence intervals;
- a two-sided paired sign-flip randomization test under the sharp-null exchangeability assumption;
- exact sign enumeration for at most 16 paired cases and seeded Monte Carlo sign flips above that size;
- Holm family-wise error adjustment across the dimensions present in the report;
- separately reported absolute effect size and configurable practical-importance threshold.

## Policy inputs and interpretation

The defaults are operational safeguards, not universal statistical power guarantees:
- at least 20 paired cases overall;
- at least 10 paired cases in every included dimension;
- 10,000 bootstrap resamples;
- 20,000 Monte Carlo sign flips when exact enumeration is not used;
- 95% confidence level and 0.05 family-wise alpha.

Callers may change these explicit settings. Reports bind the seed, counts, confidence level, operational floors, alpha, practical threshold, predeclared dimension family, method version, implementation fingerprint, and both source report fingerprints.

A confidence interval describes uncertainty under the paired-case resampling design. The sign-flip test assumes sign exchangeability under its sharp null. Holm controls family-wise error across the declared dimension family when the individual tests are valid. Statistical significance does not establish practical value, causal attribution, model capability, or correctness. The operational case floors are not a power analysis.

## Report integrity

The statistical report is canonically serialized and SHA-256 bound. `validate_statistical_report(report, baseline, candidate)` recomputes the analysis from both validated source reports and the recorded settings, rejecting changed inputs, derived values, or fingerprints. SHA-256 detects content changes relative to the supplied inputs; it is not a digital signature and does not establish author identity.

Synthetic test results are software fixtures only and must never be represented as Aviy model capability.
