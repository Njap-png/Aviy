# M7 Batch 3 — Source registry and rights-evidence review

M7-B3 replaces caller-supplied acquisition metadata with an administrator-controlled source registry. Acquisition now requires a `SourceRegistryStore` and resolves source ID, source URI, revision, and metadata from the persisted registry. A manifest cannot supply or override those fields at execution time.

## Registration and review

- Source registration requires an authenticated Aviy administrator.
- Source IDs are immutable. Changed metadata must be registered as a new source identity rather than silently replacing a prior declaration.
- Metadata is checked against the existing source metadata schema and explicit license identifier allowlist. This is a syntax and policy screen, not legal verification.
- New sources begin `UNREVIEWED` and cannot be used by governed acquisition.
- A separate administrator identity must review a source; the registrant cannot approve their own registration.
- An approval review must retain byte snapshots for both the declared license-evidence URI and terms URI. The caller supplies those bytes; the registry verifies their SHA-256 against the supplied expected digests and stores content-addressed snapshots.
- Review decisions are `APPROVE_SCOPE`, `HOLD`, `REJECT`, or `CONFLICT`. Only `APPROVE_SCOPE` enables acquisition. Every decision is retained in review history; a later hold, rejection, or conflict revokes acquisition eligibility. Missing review or mismatched source URI/revision also fails closed.
- Registry metadata and the complete review history have canonical SHA-256 fingerprints for corruption detection. Retained evidence snapshots are rehashed on every registry read. Protect registry and evidence directories with restrictive host ACLs; these hashes are not a substitute for an external signed audit log.

## Rights and training boundaries

A review is a human administrative decision about a stated license/rights scope and jurisdiction. Aviy does not fetch or independently authenticate the evidence URL, determine the legal effect of the document, resolve third-party rights, or verify that the snapshot is complete. Review evidence and rationale must therefore be independently checked by the human reviewer before approval.

Even an `APPROVE_SCOPE` result does **not** establish public-domain status. Provenance records preserve the review decision, reviewer, evidence URIs, hashes, and snapshot references while keeping `public_domain_status=UNVERIFIED` and `legal_rights_independently_verified=false`. The existing requirement for verified public-domain material for Base pretraining remains a separate gate. Record approval, tokenizer authorization, pretraining authorization, and training execution remain false.

## Acquisition integration

`AcquisitionControlStore.execute_item` and `execute_run` now accept a trusted `SourceRegistryStore`, not a dictionary of source metadata. Registry resolution occurs before download. The exact registered source URI and revision must match the manifest. Registry/review failures mark the acquisition item/run failed and prevent download or intake. Retrieval provenance carries registry fingerprints and the human rights-review evidence references.

## Operational limits

The registry uses atomic file replacement and process-local locking, consistent with the current acquisition controller's single-process deployment model. It does not provide multi-process writer coordination. The caller remains responsible for obtaining trustworthy evidence snapshots and ensuring the reviewer has actually inspected them. No dataset is approved for training by this milestone, and no tokenizer or model training is started.
