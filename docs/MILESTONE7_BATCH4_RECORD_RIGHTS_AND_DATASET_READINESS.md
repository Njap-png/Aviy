# M7 Batch 4 — Record-level rights evidence and dataset readiness

## Purpose

M7-B3 established source-level registration and a human rights-scope review. That decision permits governed acquisition only; it does not establish that every record in the source is covered. M7-B4 adds a separate record-level evidence event bound to the candidate's normalized content hash and the exact source identity/revision and registry fingerprints carried in retrieval provenance.

The record-rights workflow is evidence collection and readiness assessment only. It does not create a `CorpusRecord` approval, authorize tokenizer use, authorize Base pretraining, or start training.

## Required review order

For each eligible candidate record:

1. Technical candidate preparation must place the record in an eligible candidate queue. Quarantined records are not reviewable through this API.
2. A human content reviewer records `approve`.
3. A different human privacy reviewer records `clear`; the existing privacy screen must have no flags.
4. A third, distinct rights reviewer records `APPROVE_SCOPE`, `HOLD`, `REJECT`, or `CONFLICT`.
5. Rights approval requires M7 source-registry retrieval provenance with source decision `APPROVE_SCOPE`, valid source metadata and record fingerprints, and a record-level rights basis no broader than the source review basis.
6. The rights reviewer explicitly lists permitted stages (`tokenizer_training`, `supervised_finetuning`, and/or `base_pretraining`). Base pretraining use is rejected unless the record rights basis is `PUBLIC_DOMAIN_CLAIM`; the separate public-domain verification gate still applies.
7. The rights reviewer supplies 1–16 HTTPS evidence references and exact byte snapshots. Each snapshot is limited to 5 MiB and the combined set to 20 MiB. The supplied SHA-256 values are checked before snapshots are retained.

The record event binds:

- ingestion ID, record ID, normalized candidate content SHA-256, and candidate report SHA-256;
- source ID, source URI, declared revision, and declared license;
- source-registry metadata and record fingerprints;
- source-level review decision and rights basis;
- content and privacy review event hashes;
- rights decision, reviewer, permitted training stages, jurisdiction, underlying-works scope, rationale, and evidence snapshot hashes.

## Integrity and revocation

Rights events use a separate append-only, hash-linked audit file. Evidence is stored content-addressed under the candidate package. Audit reads recheck the event chain, evidence paths, byte lengths, and SHA-256 digests. Symlinked audit/evidence paths are rejected.

A rights decision is considered current only while:
- the candidate content and candidate report hashes remain unchanged;
- the source identity and registry fingerprints still match the candidate report;
- the latest content decision remains `approve`;
- the latest privacy decision remains an independent `clear`; and
- the content/privacy event hashes are the same events referenced by the rights decision.

A later content or privacy decision invalidates the previous rights decision. A later rights event supersedes the earlier rights decision. `HOLD`, `REJECT`, and `CONFLICT` are recorded but never pass the readiness gate.

## Dataset readiness assessment

`assess_candidate_dataset_readiness` supports `tokenizer_training`, `base_pretraining`, and `supervised_finetuning`. It reports per-record pre-authorization checks; it is not an approval issuer.

- All stages require an English-language candidate, approved source rights scope, current record-level rights evidence, content approval, and independent privacy clearance. Non-English candidate records remain outside the current dataset direction even though tokenizer architecture remains multilingual-ready.
- Tokenizer training still requires its separate tokenizer-use reviewer and durable `TrainingApprovalAuthority` approval.
- Base pretraining additionally requires independent, jurisdiction-specific public-domain verification at both source and record scope. Record review never changes `public_domain_status=UNVERIFIED`; M7-B3 provenance also retains `legal_rights_independently_verified=false`. Therefore this milestone does not make Base records ready.
- SFT still requires its separate attribution/share-alike/source/privacy reviews and durable SFT approval.

The report always sets `records_approved_for_training=false`, `tokenizer_training_authorized=false`, `pretraining_authorized=false`, and `training_started=false`. A passing pre-authorization assessment is not a training permit. The existing signed, fingerprint-bound training authority remains mandatory at the training boundary.

**Integration boundary:** this candidate-package assessment is not yet consumed automatically by `TrainingApprovalAuthority` or embedded into the production corpus manifest. Do not treat it as formal training authorization or use a passing result to bypass the existing authority. A subsequent integration milestone must carry the exact record-rights event references into the corpus manifest and verify those events at the training boundary before this evidence can participate in a formal training approval.

## Security and legal limits

Evidence bytes are supplied by the operator. The code verifies the retained snapshot against the supplied digest; it does not fetch or authenticate the evidence URL, determine the legal effect of a document, identify every underlying work, or decide whether the reviewer's legal conclusion is correct. Reviewer names in this evidence-only workflow are declarations, not authenticated identities. Use qualified independent reviewers and protect candidate packages with restrictive host ACLs.

The audit hash chain is tamper-evident against accidental edits but is not a signed external audit log. The candidate report is pinned by its digest at review time; operators must verify the current M7 source registry and the evidence itself before approving. Source revision remains a declared value unless separately verified by the provider.

No dataset is approved by this milestone. No downloads, tokenizer training, SFT, Base pretraining, or model training are started.
