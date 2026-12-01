# Training approval authority

Training authorization is represented by an approval ID backed by the durable
`TrainingApprovalAuthority` SQLite ledger. A caller-created dataclass or JSON
claim is not an approval. The authority authenticates the approver token,
checks the identity's role against both the authentication service and a
deployment-controlled trusted approver roster, verifies independent reviewer
tokens, and signs a canonical record with HMAC-SHA-256.

Set `AVIY_TRAINING_APPROVAL_SIGNING_KEY` to a randomly generated hexadecimal
secret of at least 32 bytes, stored outside the repository. The auth service
also requires its independently provisioned `AVIY_TOKEN_SIGNING_KEY`. There
are no fallback keys. Operators configure a protected JSON roster mapping
identities to permitted approval roles; a role claimed in the account database
alone does not establish trusted approver status.

Configure `AVIY_TRAINING_APPROVAL_AUDIT_HEAD` to a file in a separately
protected directory, distinct from the SQLite approval database directory.
The authority stores a signed sequence and hash there and checks it against the
ledger on every operation. Restoring an older database after a revocation,
editing audit events, or removing the anchor fails closed. Back up the anchor,
ledger, signing key, and source manifests together; the anchor directory must
remain protected independently from the writable database directory.

Each approval binds the stage, prepared-dataset fingerprint, live source
registry fingerprint, corpus-manifest fingerprint, tokenizer fingerprint when
applicable, training-configuration fingerprint, approver and reviewer
identities/roles, evidence references and hashes, policy version, issue time,
expiry, and unique ID. Verification checks the signature, current evidence
files, current registry/manifest, exact requested scope, expiry, and signed
revocation history. Issuance, successful verification, and revocation are
recorded in an HMAC-protected, hash-linked audit history whose latest sequence
is anchored separately from the approval database.

## Separate stage policy

- **Base pretraining:** The source registry must contain only approved
  public-domain sources with jurisdiction and legal-basis evidence. Independent
  legal, source, and privacy reviewer records are required. Registry and
  record-level review status must be complete.
- **Tokenizer training:** Requires its own source-eligibility, privacy, and
  tokenizer-use reviews. A Base pretraining approval cannot be reused.
- **SFT:** Requires source-eligibility, attribution, privacy, and share-alike
  review. A Base or tokenizer approval cannot be reused.

FineWeb, FineWeb-2, Dolly, OpenWebMath, The Stack, Common Corpus, and other
unresolved sources are explicitly rejected by the registry fingerprint check.
The checked-in production source registry is currently empty, and there is no
production corpus manifest. Consequently, real training cannot receive a
valid approval from the current repository state. This implementation does
not create approvals or legal evidence.

## Checkpoints and limits

Training and resume boundaries verify the current approval before restoring or
running. The signed approval receipt is recorded in checkpoint metadata, and
resume requires that same active approval. Revocation therefore blocks a later
resume even when the checkpoint itself remains cryptographically valid.

The service uses a shared HMAC key; anyone who obtains it can forge approval
records and audit anchors. Keep the key, approver roster, audit-head directory,
and deployment account provisioning protected. The HMAC anchor detects a
database rollback only while the separate anchor remains current. This design
does not provide public-key nonrepudiation,
external timestamping, multi-party key custody, or automatic legal validation
of evidence meaning. Human reviewers remain responsible for the conclusions
they sign. Test fixtures use synthetic identities and synthetic evidence only
and are not approval artifacts for real sources.
