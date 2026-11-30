# Aviy Pretraining Corpus Plan

**Status:** Draft ? source selection and licensing approval pending

**Purpose:** Define a traceable, manageable English-only initial corpus for Aviy Base pretraining, while keeping specialist and instruction-tuning stages separate.

## 1. Project principles

- Use only sources whose terms permit the intended use.
- Do not assume that public download availability establishes rights to every underlying record.
- Preserve source identity, immutable revision, record identifiers, provenance, license evidence, and processing history.
- Keep Base pretraining, specialist data, instruction tuning, and evaluation datasets separate.
- Do not train on provider evaluation/test splits.
- Apply deterministic Aviy splits only after source eligibility and governance checks.
- Run privacy, quality, provenance, duplication, and contamination checks.
- Preserve manifests, attribution, hashes, and audit reports.
- Do not begin tokenizer training or model training without explicit authorization.

## 2. Initial candidate sources

### 2.1 General English ? FineWeb

- Dataset: HuggingFaceFW/fineweb
- Project page: https://huggingface.co/datasets/HuggingFaceFW/fineweb
- Intended role: General English language pretraining.
- Stated dataset license: ODC-BY 1.0.
- Additional concern: Common Crawl terms and underlying content rights require review.
- Status: Candidate only; current source eligibility decision is `HOLD_NOT_APPROVED`.
- A bounded inspection sample has been technically checked, but technical integrity does not establish legal rights or production eligibility.
- Required before approval: immutable revision, exact configuration and split, rights and attribution review, privacy and quality assessment, provenance, and explicit human approval.

### 2.2 Swahili ? deferred

- Dataset: HuggingFaceFW/fineweb-2
- Project page: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2
- Status: Deferred and excluded from the current English-only corpus scope.
- Existing Swahili inspection material is historical research evidence only.
- Do not include Swahili records in the current tokenizer-training or Base-training corpus.
- Any future multilingual expansion requires a separate project decision, source-rights review, quality assessment, and explicit authorization.

### 2.3 Mathematics ? OpenWebMath

- Dataset: OpenWebMath
- Project page: https://huggingface.co/datasets/open-web-math/open-web-math
- Intended role: A separately identified mathematics-focused source.
- Stated dataset license: ODC-BY 1.0.
- Status: Candidate only; rights, provenance, attribution, quality, and source revision must be reviewed before use.
- Preserve mathematics records as a distinct content category.

### 2.4 Defensive cybersecurity ? OWASP Cheat Sheet Series

- Project: OWASP Cheat Sheet Series
- Project page: https://cheatsheetseries.owasp.org/
- Source repository: https://github.com/OWASP/CheatSheetSeries
- Stated project license: CC BY-SA 4.0.
- Status: Conditional candidate.
- Pin the exact revision and preserve document titles, URLs, authorship, and license notices.
- Review attribution, share-alike, redistribution, and adaptation obligations before use.
- Restrict material to approved defensive-security content.

### 2.5 Programming and code ? deferred

- Candidate: The Stack v2
- Project page: https://huggingface.co/datasets/bigcode/the-stack-v2
- Status: Deferred.
- Do not ingest until per-file licensing, attribution, opt-out handling, and removal management can be enforced.

### 2.6 Instruction tuning ? Dolly 15K

- Dataset: databricks/databricks-dolly-15k
- Project page: https://huggingface.co/datasets/databricks/databricks-dolly-15k
- Intended role: Separate supervised instruction-tuning stage, never general Base pretraining.
- Stated license: CC BY-SA 3.0.
- Current readiness assessment is not approval. Provenance, split, rights, privacy, and approval gaps remain unresolved.
- Do not use the raw source export or begin Dolly training.
- Reconcile prepared-data discrepancies, establish rights and attribution, and obtain explicit SFT authorization before reconsideration.

## 3. Initial language scope

- English is the only language in the current initial corpus scope.
- Swahili and all other languages are deferred and are not authorized by this plan.
- Any future language expansion requires a revised configuration, source review, quality assessment, and explicit approval.
- The tokenizer architecture may remain multilingual-ready; this does not authorize multilingual data ingestion or training.
- Do not claim language competence based only on dataset language counts. Measure actual language distribution and quality.

## 4. Initial pilot limits

These are proposed ceilings for bounded inspection, not download or training authorization.

| Source | Initial pilot ceiling |
|---|---:|
| FineWeb English | 500 MB |
| FineWeb-2 Swahili | 0 MB ? deferred |
| OpenWebMath | 250 MB |
| OWASP curated documents | 25 MB |
| The Stack v2 | 0 MB ? deferred |
| Dolly | Existing prepared data only; not currently approved |

Begin with smaller inspection samples. Measure and bound all downloads. Do not download entire datasets or run unbounded streams.

## 5. Dataset governance requirements

Every accepted record must preserve, where available:

- Dataset name and immutable revision.
- Source record identifier.
- Original source URL or document location.
- Source license and applicable terms.
- Retrieval timestamp.
- Language and script identification.
- Content category and intended training stage.
- Processing and filtering history.
- Privacy-screening result.
- Duplicate-screening result.
- Final Aviy split assignment.

A dataset-level license label is insufficient when underlying records have different or unknown rights.

Records with missing or ambiguous provenance, unresolved usage rights, or unacceptable privacy risks must be rejected or quarantined.

## 6. Split and contamination policy

- Preserve source-provided split information.
- Never use a provider's test split for training.
- Create deterministic Aviy train, validation, and test splits only from eligible records.
- Prevent near-duplicate documents from leaking across splits.
- Keep held-out evaluation material separate from training.
- Record random seeds and split manifests.
- Do not tune against the final test set.

## 7. Training-stage separation

| Stage | Data |
|---|---|
| Base pretraining | Approved English general-language corpus |
| Mathematics specialization | Separately approved mathematics material |
| Defensive cybersecurity specialization | Separately approved defensive-security material |
| Instruction tuning | Separately approved instruction datasets |
| Evaluation | Held-out datasets never used for training |

No source is approved merely by appearing in this plan.

## 8. Technical preparation requirements

Before a production corpus run:

1. Resolve immutable source revisions.
2. Confirm license scope and attribution requirements.
3. Inspect configurations, splits, and storage sizes.
4. Download only bounded samples.
5. Preserve raw source files separately from processed records.
6. Normalize text without destroying code or mathematical notation.
7. Preserve required provenance in the data schema.
8. Run privacy, quality, duplicate, and split-integrity audits.
9. Generate SHA-256 manifests and reproducible reports.
10. Benchmark tokenizer training on representative approved samples.
11. Verify training-loader padding and ignored-target behavior.
12. Run a small controlled experiment only after all authorization gates pass.

## 9. Explicit approval gates

No source is approved for model training merely because it appears in this document.

Approval requires:

- Exact source revision and configuration.
- Rights and terms review.
- Attribution plan.
- Sample inspection.
- Passing Aviy data-governance audit.
- Recorded hashes and reproducible preparation steps.
- Explicit human approval recorded in the appropriate governance register.

Share-alike materials require particular care before distributing adapted datasets or model-related artifacts.

## 10. Current project status

- Corpus research: preliminary candidate research completed.
- Initial language scope: English only; multilingual expansion deferred.
- FineWeb English: technical inspection and integrity checks exist; source approval remains `HOLD_NOT_APPROVED`.
- FineWeb-2 Swahili: deferred and excluded from the current corpus scope.
- Other candidate sources: require their own revision, rights, attribution, privacy, and quality reviews.
- The Verdict: test fixture only; underlying source rights and transcription provenance remain unresolved. It is not approved for tokenizer training or model training.
- Dolly 15K: separate SFT candidate; readiness is not approval and training is not authorized.
- Production source registry: no source approval is implied by this plan.
- Production tokenizer training: not authorized.
- Base pretraining: production-corpus pretraining has not started.
- Model quality claims: not established.

This document is an engineering plan, not legal advice. All tokenizer, Base pretraining, and instruction-tuning authorization flags remain false until required evidence and explicit human approvals are recorded.
