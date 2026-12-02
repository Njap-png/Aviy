# Autonomous data workflow runbook

This runbook covers controlled source intake and machine policy authorization.
For the complete candidate-to-authorized-package handoff, see [Milestone 5 governed orchestration](MILESTONE5_GOVERNED_ORCHESTRATION.md).
It does not approve a source just because it is public or downloadable. The
autonomous workflow quarantines missing, conflicting, changed, or unverified
evidence. Do not use it to train from an unresolved source.

## 1. Install Aviy

From the repository root in Windows CMD:

```cmd
.venv\Scripts\python.exe -m pip install -e .
```

The autonomous verifier needs the Ed25519 public keys described below. Keep
their private signing keys offline and outside the repository. Do not put
private keys, source records, or downloaded datasets in commits.

## 2. Configure an administrator policy

An administrator creates a JSON policy following the strict schema validated
by `AutonomousTrainingAuthority`. It specifies:

- policy ID and version;
- permitted source categories, exact jurisdictions, and download hostnames;
- required evidence types;
- independent rules for base pretraining, tokenizer training, and SFT;
- eligible licenses and rights states, languages, objective content criteria,
  privacy exclusions, dataset limits, and exact allowed training settings.

The administrator signs the canonical policy JSON with an Ed25519 private key
using `policy_signature`. The runtime receives only the corresponding public
key in `AVIY_AUTONOMOUS_POLICY_VERIFY_KEY`. The independent evidence service
signs evidence attestations with its own Ed25519 key; the runtime receives that
public key in `AVIY_AUTONOMOUS_EVIDENCE_VERIFY_KEY`. Evidence files must be
stored below the configured evidence root. The verifier hashes the files and
checks their attestations again when a machine authorization is used.

The existing training authority also needs its Milestone 3 configuration:
`AVIY_TRAINING_APPROVAL_SIGNING_KEY`, the independent authentication signing
key, the trusted human roster, and an audit-head file in a separately protected
directory. See [Training approval authority](TRAINING_APPROVAL_AUTHORITY.md).
The autonomous engine cannot create or change those trust roots.

## 3. Ingest a source through the existing URL service

Prepare source metadata that names the exact URL, immutable revision, license
claim, language, and source provenance. Claims are inputs to verification, not
proof. Run the existing host-allowlisted ingestion command from Windows CMD:

```cmd
.venv\Scripts\python.exe -m aviy ingest url --url https://datasets.example.org/releases/sample.jsonl --metadata configs\sample-source.json --allowed-host datasets.example.org
```

Only add redirect hosts after they have been reviewed and included in the
trusted policy. The URL service applies its existing URL, host, content-type,
and download-size checks, records retrieval provenance, and passes the bytes
to the existing ingestion evaluator.

Prepare a separate technical candidate package using the ingestion ID returned
by the command:

```cmd
.venv\Scripts\python.exe -m aviy ingest prepare-candidates --ingestion-id INGESTION_ID
```

This writes a review package below the configured candidate-review directory.
It does not approve records, change the production source registry, or grant
training permission.

## 4. Run configured discovery and evidence collection

Applications provide source discoverers with a `discover()` method.
The engine accepts at most 16 discoverers, at most 500 candidates from any one
discoverer, and at most 1,000 candidates in one run. A discoverer must return
a concrete tuple or list; generators and unbounded iterables are rejected.
Exceeding any limit aborts the run before processing candidates from that
batch. Each candidate contains `source`, `url`, and `metadata`.

The deployment also provides an evidence collector that returns evidence
artifacts signed by the trusted evidence service. The engine checks the
administrator policy and the complete policy-relevant source metadata against
exactly one approved source-registry entry before downloading, then uses the
existing URL intake and candidate-preparation services:

```python
results = autonomous_authority.discover_and_prepare(
    configured_discoverers,
    evidence_collector=evidence_collector,
    stage="tokenizer_training",
    ingestion_root="data/ingestion",
    candidate_root="data/candidate_reviews",
)
```

Inspect the returned statuses and audit events. Anything not eligible remains
quarantined. The operation prepares candidates; it does not start training.

## 5. Prepare and authorize a policy-screened dataset

Convert an eligible candidate package into `DatasetRecord` values with source
ID, exact source URI and revision, license, language, content category,
training stage, and a record ID. Keep `approved_for_training=False` when no
human record approval was performed. Use the opt-in preparation flag to retain
those records for the machine policy checks:

```python
prepared = prepare_dataset(
    candidate_records,
    allowed_licenses=stage_policy["allowed_licenses"],
    allow_unapproved_records=True,
)
```

Then evaluate the source and request an authorization bound to that prepared
dataset and the exact stage settings:

```python
decision = autonomous_authority.evaluate_source(
    source_metadata,
    verified_evidence,
    stage="tokenizer_training",
)
machine_authorization = autonomous_authority.issue(
    decision=decision,
    source=source_metadata,
    evidence=verified_evidence,
    dataset=prepared,
    stage="tokenizer_training",
    tokenizer_fingerprint=None,
    training_configuration=tokenizer_configuration,
)
```

Issuance fails closed unless source evidence, exactly one matching and
already-approved live source-registry entry, record-level provenance,
objective content and privacy checks, corpus manifest, dataset fingerprint,
and the stage's exact training configuration satisfy the signed policy. The
base-pretraining stage is hard-limited by code to verified public-domain
material, independent of administrator-supplied license lists. Its registry
entry must contain the jurisdiction-specific human-reviewed rights evidence
required by the existing approval authority. A signature authenticates an
attestation and artifact bytes; it does not establish the legal truth of the
underlying claim. The signed receipt identifies `aviy-autonomous-engine`; it is
not a human approval. The human approval route remains available for work that
does not meet the machine policy.

## 6. Training boundaries

The existing tokenizer, base-pretraining, and SFT entry points verify either a
human approval handle or a machine authorization handle at the training
boundary. The handle binds the policy, live source registry, machine corpus
manifest, dataset, stage, tokenizer where applicable, and exact settings.
Expiry, revocation, the HMAC audit head, and checkpoint/resume verification
continue to apply.

Discovery, ingestion, candidate preparation, and authorization issuance never
start training by themselves. During Milestone 4, do not launch real-data
training. First complete rights review and evidence validation for the source,
and verify the dataset and authorization using synthetic tests or a separately
approved environment.

FineWeb, FineWeb-2, Dolly, OpenWebMath, The Stack, Common Corpus, and other
unresolved sources remain blocked. A machine policy cannot convert an
unverified rights claim into legal certainty. Human content or privacy review
is still required wherever the administrator has not specified explicit,
objective, testable machine criteria.
