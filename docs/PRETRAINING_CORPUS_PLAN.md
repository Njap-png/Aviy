# Aviy Pretraining Corpus Plan

**Status:** Draft — source selection and licensing approval pending  
**Purpose:** Define a traceable, manageable, multilingual corpus for Aviy base-model pretraining and separate specialist training stages.

## 1. Project principles

- Use openly accessible datasets and documentation where their terms permit the intended use.
- Do not assume that a dataset being downloadable means every underlying record is unrestricted.
- Preserve the original source, dataset revision, record identifier, source URL when available, license information, and retrieval metadata.
- Never silently combine datasets intended for different training purposes.
- Do not train on source evaluation/test splits.
- Apply Aviy's own deterministic train, validation, and test splitting after source selection and governance checks.
- Run privacy, quality, provenance, duplication, and contamination checks before training.
- Keep dataset manifests, attribution, hashes, and processing reports.
- Do not begin large downloads or training until the corpus has passed the project governance checks.

## 2. Initial candidate sources

### 2.1 General English — FineWeb

- Dataset: HuggingFaceFW/fineweb
- Project page: https://huggingface.co/datasets/HuggingFaceFW/fineweb
- Intended role: General English language pretraining.
- Stated dataset license: ODC-BY 1.0.
- Additional condition: Common Crawl terms and underlying content rights must be reviewed.
- Selection: Candidate for a bounded, version-pinned sample.
- Before use:
  - Resolve and record an immutable dataset revision.
  - Confirm the selected configuration and split.
  - Inspect a small sample for quality, language, privacy, and harmful content.
  - Record attribution and source metadata.
  - Confirm the intended use is compatible with applicable terms.

### 2.2 General Swahili — FineWeb-2

- Dataset: HuggingFaceFW/fineweb-2
- Project page: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2
- Intended role: Multilingual pretraining, with Swahili as an initial priority.
- Stated dataset license: ODC-BY 1.0.
- Additional condition: Common Crawl terms and underlying content rights must be reviewed.
- Selection: Candidate for a bounded Swahili-only sample.
- Before use:
  - Resolve and record an immutable dataset revision.
  - Identify the exact Swahili language/script configuration.
  - Confirm the selected split and filtering variant.
  - Do not use the dataset's source test split for training.
  - Inspect actual records for language accuracy, quality, privacy, and duplication.
  - Record attribution and source metadata.
- Note: A dataset containing many languages does not guarantee equal quality or sufficient coverage for every language.

### 2.3 Mathematics — OpenWebMath

- Dataset: OpenWebMath
- Project page: https://huggingface.co/datasets/open-web-math/open-web-math
- Intended role: A separate mathematics-focused pretraining mixture.
- Stated dataset license: ODC-BY 1.0.
- Additional condition: Common Crawl terms and underlying content rights must be reviewed.
- Selection: Candidate for a small, quality-inspected sample.
- Before use:
  - Resolve and record an immutable revision.
  - Inspect mathematical correctness, formatting, and LaTeX quality.
  - Remove malformed, duplicated, or unusable records.
  - Keep its records identifiable as mathematics data.

### 2.4 Defensive cybersecurity — OWASP Cheat Sheet Series

- Project: OWASP Cheat Sheet Series
- Project page: https://cheatsheetseries.owasp.org/
- Source repository: https://github.com/OWASP/CheatSheetSeries
- Intended role: A small curated defensive-security knowledge collection.
- Stated project license: CC BY-SA 4.0.
- Selection: Conditional candidate; do not ingest until attribution and share-alike implications have been reviewed.
- Before use:
  - Pin the exact repository revision.
  - Preserve individual document titles, URLs, authorship information when available, and license notices.
  - Exclude material outside the approved defensive-security scope.
  - Keep the source separate from general web-text pretraining.
  - Review redistribution and adaptation obligations before publishing derived material.

### 2.5 Programming and code

- Candidate: The Stack v2.
- Project page: https://huggingface.co/datasets/bigcode/the-stack-v2
- Status: Deferred.
- Reason: Access conditions, per-file licensing, attribution requirements, opt-out handling, and scale make it unsuitable for the first small corpus.
- Do not download or use it until a practical per-file license and removal-management process exists.
- Investigate smaller documentation or code sources individually before adding them.

### 2.6 Instruction-following — Dolly 15K

- Dataset: databricks/databricks-dolly-15k
- Project page: https://huggingface.co/datasets/databricks/databricks-dolly-15k
- Intended role: A separate supervised instruction-tuning stage, not general base pretraining.
- Stated license: CC BY-SA 3.0.
- Use only the already audited clean prepared version after confirming its exact source revision, hashes, attribution, and share-alike implications.
- Do not use the failed privacy-audit version.
- Do not train directly from the raw source export.
- Do not merge Dolly records into the general-language corpus.

## 3. Initial language priorities

1. English — primary general-language source.
2. Swahili — priority multilingual source.
3. Other languages — defer until source quality, representation, and licensing are evaluated.

Do not claim multilingual competence based only on dataset language counts. Measure actual language distribution and quality.

## 4. Initial pilot limits

These are proposed upper bounds for the first inspection and preparation experiment, not commitments to download the full datasets.

| Source | Initial pilot ceiling |
|---|---:|
| FineWeb English | 500 MB |
| FineWeb-2 Swahili | 250 MB |
| OpenWebMath | 250 MB |
| OWASP curated documents | 25 MB |
| The Stack v2 | 0 MB — deferred |
| Dolly | Existing prepared data only |

The first stage should use smaller inspection samples before approaching these ceilings. Actual downloads must be bounded and measured. Do not download an entire dataset or an unbounded stream.

## 5. Dataset governance requirements

Every accepted record must have, where available:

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

A dataset-level license label alone is not sufficient when underlying records have different or unknown rights.

Records with missing or ambiguous provenance, unacceptable privacy risks, or unresolved usage rights must be rejected or quarantined rather than silently approved.

## 6. Split and contamination policy

- Preserve source-provided split information.
- Never use a provider's test split for training.
- Create deterministic Aviy train, validation, and test splits from eligible source records.
- Prevent near-duplicate documents from leaking across splits.
- Keep held-out evaluation material separate from training.
- Record random seeds and split manifests.
- Do not tune the model against the final test set.

## 7. Training-stage separation

| Stage | Data |
|---|---|
| Base pretraining | Approved general-language corpus |
| Multilingual augmentation | Approved language-specific corpus |
| Mathematics specialization | Approved mathematics corpus |
| Defensive cybersecurity specialization | Approved curated defensive-security material |
| Instruction tuning | Separately approved instruction datasets such as clean Dolly |
| Evaluation | Held-out datasets never used for training |

## 8. Technical preparation requirements

Before a real corpus run:

1. Resolve immutable source revisions.
2. Confirm license and attribution requirements.
3. Inspect dataset configurations, splits, and actual storage sizes.
4. Download only bounded samples.
5. Preserve raw source files separately from processed records.
6. Normalize text without destroying code, mathematics, or language-specific characters.
7. Extend the data schema if it cannot preserve required provenance.
8. Run privacy, quality, duplicate, and split-integrity audits.
9. Generate SHA256 manifests and dataset reports.
10. Benchmark tokenizer training performance on representative samples.
11. Verify the training loader handles padding and ignored targets correctly.
12. Run a small controlled experiment before scaling.

## 9. Explicit approval gates

No source is approved for model training merely because it appears in this document.

Approval requires:
- Exact source revision and configuration.
- License and terms review.
- Attribution plan.
- Sample inspection.
- Passing Aviy data-governance audit.
- Recorded hashes and reproducible preparation steps.

CC BY-SA and other share-alike materials require particular care before distributing adapted datasets or model-related artifacts. This document is an engineering plan, not legal advice.

## 10. Current project status

- Corpus research: preliminary candidate research completed.
- Corpus plan: draft.
- Immutable source revisions: not yet pinned.
- Licensing approval: pending.
- Corpus downloads: not started.
- Production tokenizer: not yet trained.
- Pretraining data loader: not yet implemented.
- Actual base-model pretraining: not started.
- Model quality claims: not established.
