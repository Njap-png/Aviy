# Milestone 5 — governed candidate-to-authorization orchestration

## Purpose

Milestone 5 connects the existing ingestion and candidate-review package to Aviy's signed, policy-bound machine authorization service. It automates the technical handoff:

1. Verify the candidate-preparation report and the English candidate file.
2. Recheck their SHA-256 values.
3. Reopen the original ingestion inputs and verify their hashes and source metadata against the independently verified source mapping.
4. Bind each candidate record to its original ingested record, source ID, URI, immutable revision, license, language, category, and record ID.
5. Reject candidates whose rights/content/privacy review state has been changed from its explicit pending state.
6. Prepare and deduplicate a deterministic PreparedDataset without changing approved_for_training=False.
7. Re-evaluate the signed source policy and evidence, then request a scoped machine authorization for tokenizer training or supervised fine-tuning.
8. Persist the prepared dataset, audit summary, and a receipt that can be used to recover the machine authorization from the protected ledger.

The orchestration function never starts a training process.

## Usage

Call this only after discover_and_prepare has returned a prepared_for_governance_review result and the deployment has independently collected the signed source evidence. The source mapping must be the same complete metadata mapping evaluated by AutonomousTrainingAuthority; it must match exactly one approved live source-registry entry.

```python
from aviy.training.orchestration import (
    prepare_governed_training_package,
    load_governed_training_dataset,
    load_governed_training_authorization,
)

package = prepare_governed_training_package(
    candidate_package_result["candidate_package"]["output_directory"],
    authority=autonomous_authority,
    source=verified_source_metadata,
    evidence=verified_evidence,
    stage="supervised_finetuning",
    tokenizer_fingerprint=approved_tokenizer_fingerprint,
    training_configuration=trusted_training_configuration,
    output_root="data/prepared_training",
    ingestion_root="data/ingestion",
)

# A later process can recover the persisted artifacts and signed handle.
dataset = load_governed_training_dataset(package.dataset_path.parent)
authorization = load_governed_training_authorization(
    package.receipt_path,
    authority=autonomous_authority,
)
receipt = autonomous_authority.validate_machine_dataset(dataset, authorization)
```

The receipt returned by the runtime is a machine authorization receipt. It is not a human approval and must never be represented as one. The package status is AUTHORIZED_NOT_STARTED; the receipt explicitly records human_approval_granted=false and training_started=false.

For a single-call discovery-to-authorization run, use
`discover_prepare_and_authorize`. It calls the configured discoverers, evidence
collector, URL intake, candidate preparation, dataset preparation, and machine
authorization in sequence. Every successful result remains
`authorized_not_started`; it does not invoke a tokenizer or model trainer.

```python
from aviy.training.orchestration import discover_prepare_and_authorize

results = discover_prepare_and_authorize(
    configured_discoverers,
    authority=autonomous_authority,
    evidence_collector=evidence_collector,
    stage="supervised_finetuning",
    ingestion_root="data/ingestion",
    candidate_root="data/candidate_reviews",
    output_root="data/prepared_training",
    tokenizer_fingerprint=approved_tokenizer_fingerprint,
    training_configuration=trusted_training_configuration,
)
```

## Hard boundaries

- base_pretraining is rejected by this machine orchestration function. It continues to require the separate Milestone 3 human legal-review approval path and verified public-domain evidence for the relevant jurisdiction and underlying content.
- Only tokenizer_training and supervised_finetuning can use this machine handoff, and only when the signed administrator policy, evidence attestations, live source registry, dataset, manifest, and exact training configuration all pass the existing authorization checks.
- Candidate records remain approved_for_training=False. The function does not approve sources, rights, privacy, records, tokenizer use, or training.
- Human content, rights, privacy, attribution, and share-alike requirements are not waived. Machine processing may satisfy only explicitly configured, objectively verifiable policy gates. Unknown or conflicting inputs fail closed.
- Candidate hashes detect accidental or uncoordinated changes; they do not establish legal truth or authenticate a human reviewer. The trusted policy and evidence signing keys must remain deployment-controlled.
- The original ingestion inputs and production source registry are read-only. Prepared artifacts are written to a separate output directory.
- No model training is launched by discovery, ingestion, candidate preparation, dataset preparation, authorization issuance, or package recovery.

## Recovery and execution boundary

The prepared dataset is persisted as prepared_dataset.jsonl; its audit is persisted as dataset_audit.json; the machine authorization ID and scope digests are persisted in authorization_receipt.json. The loader checks the dataset fingerprint against the receipt and checks the machine handle against the protected HMAC ledger. The normal training runtime must still revalidate the live policy, registry, manifest, expiry, revocation state, and checkpoint scope immediately before training and on resume.

A package is not proof that the production environment is configured correctly. Do not run real-corpus training until source eligibility, legal rights, privacy, attribution, and stage-specific approvals are independently verified and the deployment trust roots are provisioned.
