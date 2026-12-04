# Phase 30 — candidate evaluation-resource research register

**Status:** research leads only; no resource approved  
**Research snapshot:** 2026-12-04  
**Protocol:** `PHASE30_CAPABILITY_RESEARCH_PROTOCOL.md`, version 1  
**Language scope:** English-only research; no additional language scope is proposed  
**Disposition:** every candidate below remains **HOLD** pending independent rights, provenance, revision, and contamination review

## 1. Purpose and limits

This register records public evaluation-resource leads for possible future study. It is not a dataset manifest, an admission decision, legal advice, a license verification, or authorization to download, ingest, execute, or evaluate any resource.

The review was limited to publicly visible source pages and dataset/repository documentation. No dataset files, archives, model artifacts, benchmark prompts, answer keys, hidden tests, or corpus records were downloaded or ingested. No benchmark was executed. The protected `data/instruction/dolly_15k/source_records.jsonl` file was not accessed.

A repository or dataset-card license label is recorded only as a **publisher/platform statement**. It does not independently establish copyright ownership, rights in third-party material, record-level provenance, jurisdiction, privacy permissions, or Aviy's intended use rights. Every entry therefore remains HOLD.

## 2. Candidate register

| Candidate | Potential dimension / task | Public source statement observed | Version / revision status | Jurisdiction and record provenance | Contamination / validity concerns | Required disposition |
|---|---|---|---|---|---|---|
| MMLU (`cais/mmlu`) | Knowledge accuracy; multiple-choice subject questions | Hugging Face dataset card labels the dataset MIT and describes the MMLU benchmark. [Source](https://huggingface.co/datasets/cais/mmlu) | Repository page is mutable; immutable commit SHA and exact split/configuration snapshot were not established in this review. | Jurisdiction, original record-level rights, and underlying source permissions not independently established. The card cites both MMLU and ETHICS work; provenance of each item needs review. | Public test answers and broad benchmark exposure create substantial contamination risk. The card's bias and limitation sections are incomplete. | **HOLD**. Obtain immutable revision, inspect upstream source and record provenance, establish rights for all records and answer keys, then assess leakage and split policy. |
| GSM8K (`openai/gsm8k`) | Mathematics; grade-school multi-step word problems | Dataset card states MIT; it describes 8.5K questions and notes crowdsourced collection and re-solving/verification by workers. [Source](https://huggingface.co/datasets/openai/gsm8k) | Mutable `main`; exact commit SHA and intended split/configuration were not pinned. | Card's crowdsourcing description is useful provenance context, but worker agreements, jurisdiction, underlying rights, and record-level permissions remain unverified. | Publicly released questions/solutions may have appeared in training corpora. The card itself notes residual ambiguity/error estimates and incomplete curator/limitations information. | **HOLD**. Verify rights in prompts, solutions, annotations, and answer keys; pin revision; quantify known leakage and validate answer correctness. |
| IFEval (`google/IFEval`) | Instruction following; mechanically verifiable constraints | Dataset card states Apache-2.0 and describes approximately 500 verifiable-instruction prompts (541 in the listed split). [Source](https://huggingface.co/datasets/google/IFEval) | Mutable dataset reference; exact commit SHA and protocol/scorer version were not pinned. | Jurisdiction and underlying prompt authorship/rights have not been independently established from the card. | The public prompt set is a single listed split, not a private holdout. Heuristic checks cover only the encoded instruction families and can be brittle to formatting or interpretation. | **HOLD**. Establish prompt and scorer rights, pin both dataset and evaluator revisions, audit instruction coverage, and design a non-public holdout if justified. |
| HumanEval (`openai/openai_humaneval`) | Programming; Python function synthesis against unit tests | Dataset card states MIT and describes 164 hand-written Python problems with tests. It warns that generated code must run in a safe environment. [Source](https://huggingface.co/datasets/openai/openai_humaneval) | Mutable dataset reference; exact commit SHA, test harness version, and runtime image were not pinned. | Card identifies OpenAI engineers/researchers as authors, but jurisdiction, contributor agreements, and rights in all embedded test material need independent confirmation. | The card explicitly warns that public release makes later inclusion in code dumps likely. Only 164 tasks; test-passing is not security or maintainability evidence. Running generated code creates execution risk. | **HOLD**. Verify task/test rights, freeze harness and runtime, use disposable network-disabled sandboxing with resource limits, and treat public contamination as material. |
| WinoGrande (`allenai/winogrande`) | Reasoning / commonsense; adversarial pronoun-resolution multiple choice | README identifies version 1.1 and states codebase Apache-2.0 while dataset is CC-BY. [Source](https://github.com/allenai/winogrande) | README says version 1.1; exact source commit and exact dataset file hashes still need pinning. | Dataset-level CC-BY statement is not record-level proof. Source origins, attribution chain, jurisdiction, and third-party text rights require review. | Public train and evaluation materials can contaminate model training; adversarial construction does not make it representative of general reasoning. | **HOLD**. Preserve attribution chain, verify every record's rights and required notices, pin files and split, and audit overlap. |
| BoolQ (`google/boolq`) | Knowledge / reading comprehension; yes/no questions with supporting passages | Dataset card states Creative Commons Attribution-ShareAlike 3.0 and describes naturally occurring questions paired with passages. [Source](https://huggingface.co/datasets/google/boolq) | Mutable dataset reference; immutable revision and exact split hashes not established. | The source page does not independently settle rights in the underlying passages, question generation, or all third-party source material; jurisdiction is unknown. | Public question/passage pairs may occur in pretraining corpora. Passage-supported yes/no performance is not open-domain factuality. | **HOLD**. Verify passage-level rights and attribution/share-alike implications, provenance, immutable snapshot, and contamination. |
| SciQ (`allenai/sciq`) | Scientific understanding; crowdsourced science exam questions with support text | Dataset card states CC-BY-NC-3.0 and describes 13,679 crowdsourced questions. [Source](https://huggingface.co/datasets/allenai/sciq) | Mutable dataset reference; exact revision and split hashes not pinned. | Jurisdiction, contributor terms, support-text origins, and record-level rights are unverified. | The stated NonCommercial condition may be incompatible with some intended uses; do not assume compatibility. Crowdsourced question quality and answer validity need independent checks. | **HOLD**. Legal review must resolve non-commercial scope and all record/support-text rights before any proposed use. |
| AI2 ARC (`allenai/ai2_arc`) | Scientific understanding / knowledge; grade-school multiple-choice science | Hugging Face metadata labels CC-BY-SA-4.0, but the card's own “Licensing Information” section says “More Information Needed.” [Source](https://huggingface.co/datasets/allenai/ai2_arc) | Mutable `main`; immutable revision and exact selected subset/split hashes not pinned. | Conflicting license signals prevent a reliable rights conclusion. Jurisdiction and provenance for source questions and the accompanying science corpus are not established. | Public train/test splits and related science corpus may create overlap/leakage. The benchmark is grade-school science, not broad scientific expertise. | **HOLD — conflicting license evidence**. Resolve the discrepancy with authoritative rights documentation and independently review all underlying materials before reconsideration. |
| HellaSwag (`Rowan/hellaswag`) | Reasoning / commonsense completion; multiple-choice sentence continuation | Dataset card identifies MIT and links to a repository license. [Source](https://huggingface.co/datasets/Rowan/hellaswag) | Mutable dataset reference; exact repository and dataset revisions plus split hashes not pinned. | Jurisdiction and provenance/rights of source-derived contexts and endings require review; a repository license alone is insufficient. | Public benchmark exposure and likely training-corpus overlap; adversarial filtering and dataset-specific artifacts may affect interpretation. | **HOLD**. Verify the complete source chain and underlying text rights, pin exact revisions, and assess contamination and representativeness. |
| Natural Questions (`google-research-datasets/natural-questions`) | Knowledge / factuality / reading comprehension; real search questions with Wikipedia-derived answers | Repository describes Google search questions and Wikipedia-annotated answers and contains a LICENSE file, but the reviewed README does not establish dataset terms. [Source](https://github.com/google-research-datasets/natural-questions) | Repository is archived; exact commit, dataset release, and evaluation split snapshot still need pinning. | The presence of a repository LICENSE file is not enough to establish rights in user search queries, Wikipedia content, annotations, or all records. Jurisdiction and privacy review are essential. | Search queries may contain personal or sensitive information. Wikipedia-derived answers and public questions present substantial leakage and memorization risk. | **HOLD — rights/privacy review required**. Do not acquire until authoritative dataset terms, query privacy assessment, record provenance, and intended-use permissions are established. |

## 3. Cross-candidate findings

1. **No candidate is admitted.** All ten resources remain HOLD. The research did not verify legal rights, jurisdiction, privacy permissions, or record-level provenance.
2. **No immutable suite snapshot exists.** Dataset pages that point to mutable branches such as `main` are not sufficient identifiers. A future proposal must record an immutable commit/release, exact files, split/configuration, content hashes, and retrieval date before any acquisition.
3. **License statements differ in evidentiary strength.** Some cards state a license; some point to a repository license; ARC has conflicting metadata and card text; Natural Questions' README does not settle dataset terms. None of these observations is a legal determination.
4. **License compatibility is purpose-specific.** CC-BY, CC-BY-SA, CC-BY-NC, MIT, and Apache-2.0 have different obligations. Evaluation-only use, redistribution of prompts/answers, internal storage, public reporting, and any future training use are distinct questions requiring separate review. This register does not authorize training use.
5. **Public benchmarks are not uncontaminated by default.** Public release, mirrors, derivative conversions, benchmark papers, answer keys, and code repositories can all contribute to training leakage. Exact normalized overlap detection remains only a narrow signal.
6. **Coverage is incomplete.** These leads mainly cover knowledge, mathematics, instruction following, programming, commonsense reasoning, and selected science/reading-comprehension tasks. They do not supply a validated protocol for language generation quality, factuality, calibration, safety, or efficiency. Multilingual remains outside the approved English-only scope.
7. **Small or narrow suites cannot justify broad claims.** Results would need per-task and per-stratum reporting, case-count floors, confidence intervals, missing-output accounting, and predeclared multiple-comparison handling. A benchmark score is not a general capability claim.

## 4. Admission evidence required for any future candidate

Before a resource can move beyond HOLD, the responsible operator must provide a reviewable evidence packet containing at minimum:

- canonical publisher/source identity and authoritative terms;
- immutable source revision/release, retrieval timestamp, exact file list, and cryptographic content fingerprints;
- applicable jurisdictions and the legal basis for the precise proposed evaluation activity;
- license text and evidence covering underlying records, answer keys, passages, code/tests, annotations, and third-party content;
- record-level provenance or a justified, documented exclusion process for records with incomplete or conflicting rights;
- privacy, personal-data, confidentiality, and sensitive-content review;
- exact language, task, population, split, and sampling scope;
- contamination assessment, known overlap disclosures, and access controls for hidden material;
- signed evaluation-rights evidence bound to the exact suite content and case identifiers, verified by the existing trust-root and execution path.

A publisher's statement, repository badge, public download, API access, or this research register cannot substitute for that evidence.

## 5. Recommended next research sequence

1. Prioritize authoritative rights/provenance clarification for the most relevant candidate leads; do not download any candidate while questions remain unresolved.
2. Exclude or defer resources whose terms are incompatible, conflicting, privacy-sensitive, or impossible to substantiate.
3. Define a small, stratified task blueprint only after source and rights review; do not select a suite solely because it is popular or easy to download.
4. Design private holdout material and contamination controls where lawful and feasible; retain exact source/suite/scorer fingerprints.
5. Only after review, propose deterministic suite-manifest and report-contract extensions with synthetic-only tests. Preserve all existing signed evidence, trust-root, and live M7 authorization gates.

## 6. Explicit non-claims and safety boundary

- This register does not approve or recommend use of any listed dataset.
- It does not establish public-domain status for any resource.
- It does not establish that any resource is suitable for Aviy training, tokenizer training, SFT, or Base pretraining.
- It does not create evaluation-rights evidence, approvals, trusted identities, keys, or receipts.
- It does not authorize real inference or produce capability measurements.
- It does not alter training/tokenizer/production/pretraining authorization flags or roadmap adoption state.
- No datasets were downloaded, ingested, or executed.
- The protected `data/instruction/dolly_15k/source_records.jsonl` file was not accessed.

Real Aviy capability remains **unmeasured**. All roadmap proposals remain **unapproved** and **not_adopted**.
