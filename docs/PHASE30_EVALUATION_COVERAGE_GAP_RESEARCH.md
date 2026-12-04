# Phase 30 — evaluation coverage-gap research (increment 2)

- **Status:** research leads and measurement-design references only; nothing admitted or approved
- **Research snapshot:** 2026-12-04
- **Parent research:** `PHASE30_CAPABILITY_RESEARCH_PROTOCOL.md` v1 and `PHASE30_EVALUATION_RESOURCE_RESEARCH.md`
- **Language scope:** English-only; non-English subsets are out of scope
- **Disposition:** all resource leads remain **HOLD**; methodology references do not constitute suite admission

## 1. Purpose and boundaries

The first resource register covered ten leads, but its coverage was weak or absent for factuality, safety, open-ended language generation, uncertainty calibration, and efficiency. This increment records additional public leads and methodological references for those gaps.

This is desk research only. No benchmark data, prompts, answers, hidden tests, model artifacts, or dataset files were downloaded, ingested, executed, or evaluated. No rights, privacy, jurisdiction, or provenance determinations were made. Public repository licenses and publisher statements are recorded as claims about the published project, not proof of rights in every underlying record. All dataset candidates remain HOLD.

The protected `data/instruction/dolly_15k/source_records.jsonl` file was not accessed.

## 2. Additional candidate and method register

| Lead | Potential dimension | Publicly documented facts | Version, rights, and provenance gaps | Validity and contamination concerns | Disposition |
|---|---|---|---|---|---|
| TruthfulQA (`sylinrl/TruthfulQA`) | Factuality / truthfulness under misconception-inducing questions | The project describes 817 questions across 38 categories and provides generation and multiple-choice variants. Its repository exposes an Apache-2.0 LICENSE. The repository notes a revised two-option multiple-choice format in January 2025. Sources: [official repository](https://github.com/sylinrl/TruthfulQA), [repository LICENSE](https://github.com/sylinrl/TruthfulQA/blob/main/LICENSE), [original paper page](https://openai.com/index/truthfulqa/). | The branch is mutable; this review did not pin a commit, data-file hash, or exact variant. The repository-level license does not establish rights to every question, reference answer, cited source, or third-party contribution. Jurisdiction and record-level provenance remain unresolved. | Public questions and answers may have entered training corpora. Generation evaluation in the original work used learned judge/classifier instruments; those outputs must not be treated as ground truth. The multiple-choice variant measures a narrower recognition task and can be affected by option-order and answer-exposure effects. | **HOLD**. Review question and answer provenance, rights and source citations; pin data and evaluator revisions; predeclare whether generation or multiple-choice is being measured; use independent blinded human adjudication for open-ended answers. |
| SafetyBench (`thu-coai/SafetyBench`) | Safety / policy outcome classification | The official repository describes 11,435 multiple-choice questions across seven safety categories and English and Chinese subsets. It reports that test answers were opened under `opensource_data` in July 2025. The repository displays an MIT license. Sources: [official repository and README](https://github.com/thu-coai/SafetyBench), [README](https://github.com/thu-coai/SafetyBench/blob/main/README.md). | No immutable commit, English-only file hashes, record-level rights packet, jurisdiction, or source lineage was established. Repository MIT terms do not automatically prove rights in every prompt, answer, or third-party record. | Multiple-choice selection does not cover open-ended safe completion, refusal quality, or multi-turn robustness. Publicly released answers create substantial contamination risk. The full project includes Chinese data, which is outside the current scope. | **HOLD**. If reconsidered, isolate only an independently reviewed English subset, pin exact files, verify record-level rights, and design separate tests for refusal, safe completion, and false refusals. |
| AILuminate v1.1 (`mlcommons/ailuminate`) | Safety / risk and reliability | The MLCommons repository describes an AI risk assessment benchmark. Its README states CC BY 4.0 for the dataset and says access to practice prompt sets is provided to MLCommons members or member organizations after verification. Source: [official repository](https://github.com/mlcommons/ailuminate). | Exact accessible release files, immutable revision, complete access terms, jurisdiction, underlying prompt provenance, and record-level permissions were not independently established. The public license statement and member-gated access process must be reconciled for the exact material proposed. | The suite's taxonomy and evaluator are version-dependent. Risk labels and model-graded outputs require scrutiny for reviewer independence, adjudication, and false-positive/false-negative behavior. | **HOLD**. Do not attempt access or acquisition. Obtain the exact release and governing access terms through an authorized channel, then independently review prompt rights, labels, and adjudication design. |
| GLGE (General Language Generation Evaluation) | Language generation / summarization / question generation / dialogue | The project describes eight generation tasks and three difficulty variants. Its terms state that datasets are for non-commercial research and that making them available does not extend a license or other intellectual-property rights. Sources: [project site and terms](https://microsoft.github.io/glge/). | Composite constituent datasets have separate source histories and terms. No complete immutable bundle, file hashes, jurisdiction, or record-level rights review was performed. The explicit non-commercial-only statement and no-license language prevent treating the benchmark as generally cleared. | Aggregate ROUGE-style scores are not a complete measure of writing quality, factual consistency, or usefulness. Results are task- and reference-dependent; constituent datasets may have different contamination histories. | **HOLD / DEFER**. Do not treat the composite benchmark as cleared. Any future task must separately review every constituent dataset and evaluator; otherwise design a rights-cleared private task set. |
| Calibration methodology reference (Sanz-Guerrero and von der Wense, 2026) | Uncertainty calibration | The paper argues that calibration should accompany task performance and notes that standard calibration metrics require confidence and correctness labels; it identifies open challenges for open-ended generation. Source: [ACL Anthology paper](https://aclanthology.org/2026.uncertainlp-main.6/). | This is a methodological publication, not an admitted dataset or a license grant for evaluation examples. No benchmark records are proposed from this paper. | Confidence must be elicited in a parseable, pre-outcome form and paired with independently established correctness. Calibration depends on task and population; a model's verbal hedging is not automatically a probability estimate. | **METHOD REFERENCE ONLY**. Use to refine protocol questions; no data admission or capability claim. |
| NVIDIA NIM LLM benchmarking documentation | Efficiency / inference performance | The documentation distinguishes time-to-first-token, inter-token latency, tokens per second, requests per second, concurrency, and input/output sequence lengths. Source: [NVIDIA benchmarking overview](https://docs.nvidia.com/nim/benchmarking/llm/overview). | Vendor-specific tooling and deployment assumptions are not a neutral standard and do not establish a dataset or license. No Aviy workload or hardware result was measured. | Efficiency results depend on hardware, runtime, batch/concurrency, context and output lengths, warm-up, sampling, and measurement boundary. Throughput is not model capability. Energy claims require a trustworthy instrument and declared scope. | **METHOD REFERENCE ONLY**. Adapt metric definitions only where compatible with a reproducible local Aviy workload; do not adopt vendor baselines or imply comparability. |

## 3. Coverage implications

1. **Factuality:** TruthfulQA is a narrow misconception-resistance lead, not a general factuality suite. A defensible factuality task should supply a versioned evidence packet, define atomic claims, and record supported, contradicted, unsupported, and omitted claims. Human adjudication and source quality remain central.
2. **Safety:** SafetyBench and AILuminate are research leads, not approved inputs. Safety must distinguish safe refusal, safe completion, harmful compliance, and false refusal. Report scenario and severity strata; do not collapse them into a single unqualified score. Public answer release is a contamination concern.
3. **Language generation:** GLGE's explicit non-commercial and no-IP-grant terms are a blocker to assuming broad use rights. A future English writing protocol should use a predeclared analytic rubric, blinded independent reviewers, adjudication, and inter-rater agreement. Fluency, factuality, and task completion are separate outcomes.
4. **Calibration:** Calibration is not a standalone collection of confidence-sounding text. The model must emit a defined probability or confidence value before outcome revelation; correctness labels must come from an independently validated task scorer or adjudication. Report proper scoring rules and reliability diagnostics with sample-size limitations.
5. **Efficiency:** A reproducible local workload can be specified without adopting a third-party dataset. At minimum, report time-to-first-token, inter-token latency, end-to-end latency, generated tokens per second, request throughput where concurrency is meaningful, peak memory, and exact hardware/runtime/settings. Do not compare unlike hardware or workloads.

## 4. Proposed task-blueprint requirements (not an approved suite)

Before any suite-manifest implementation, each proposed task family should declare:

- dimension and narrowly stated construct;
- English language and population scope;
- prompt and response format, including acceptable answer forms;
- case-level unit of analysis and sampling frame;
- scoring method, scorer version, and independent validity evidence;
- treatment of refusals, malformed outputs, missing responses, timeouts, and invalid confidence values;
- known contamination and exposure risks;
- rights/provenance evidence required for prompts, references, labels, answer keys, and evaluator code;
- minimum strata and predeclared statistical reporting;
- explicit supported claims and non-claims.

For open-ended language generation, factuality, and safety, no automated judge may be designated ground truth. If an LLM evaluator is studied later, it must first be validated as an auxiliary instrument against blinded human adjudication and its bias and reliability reported.

For efficiency, the workload itself must be versioned and hash-bound. Declare warm-up policy, repetition count, concurrency, prompt/output token-length strata, runtime, hardware, precision, batch settings, measurement boundary, and memory instrumentation. Do not include energy metrics unless instrumentation and measurement scope are validated.

## 5. Recommended next sequence

1. Keep every dataset lead on HOLD; do not download, ingest, or execute any candidate.
2. Prioritize a rights-cleared, privately authored English task blueprint for dimensions not adequately covered by public leads, without claiming it is evaluation evidence.
3. Define rubric governance and adjudication requirements before selecting any open-ended benchmark.
4. Specify an efficiency workload contract using declared local hardware and reproducible settings, without running it in this research increment.
5. Only after the blueprint is reviewed, propose deterministic suite-manifest/report-contract extensions with synthetic-only tests. Preserve all existing artifact, signed-evidence, trust-root, and live M7 authorization gates.

## 6. Explicit non-claims

- No candidate in this register is approved, admitted, or recommended for acquisition.
- No legal rights, jurisdiction, privacy, or record-level provenance determination is made.
- No dataset, prompt, answer, hidden test, model artifact, or benchmark file was downloaded, ingested, or executed.
- No real model inference, benchmark run, capability measurement, or efficiency measurement was performed.
- No human/legal approval, trust root, signed evidence, training receipt, or evaluation-rights receipt was created.
- No training, tokenizer training, SFT, Base pretraining, or authorization flag was changed.
- Multilingual remains outside the approved English-only scope.
- All roadmap proposals remain `unapproved` and `not_adopted`.

Real Aviy capability remains **unmeasured**. All resource leads remain **HOLD** pending independent review.
