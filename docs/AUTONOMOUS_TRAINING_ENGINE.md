# Autonomous data and training engine

The autonomous workflow adds a deterministic machine decision path around
Aviy's existing URL ingestion, candidate preparation, training authorization,
tokenizer, base pretraining, and SFT interfaces. It does not replace the human
approval path.

## Trusted configuration

An administrator provisions a read-only JSON policy signed with Ed25519. The
deployment provides the Ed25519 public keys in
`AVIY_AUTONOMOUS_POLICY_VERIFY_KEY` and `AVIY_AUTONOMOUS_EVIDENCE_VERIFY_KEY`,
`AVIY_TRAINING_APPROVAL_SIGNING_KEY`, and the existing separate audit-head
configuration. The engine has no policy-writing or trust-root-management API.
Policy changes require external administrator action and invalidate existing
machine authorizations because verification rechecks the policy digest and
signature.

Policies enumerate permitted source categories, exact jurisdictions, allowed
download hosts, required evidence, and independent constraints for
`base_pretraining`, `tokenizer_training`, and `supervised_finetuning`. Each
stage specifies rights states, licenses, languages, objective content limits,
privacy exclusions, bounded dataset size, and an exact set of permitted
training configuration values. Evidence attestations bind an evidence type,
source ID, immutable revision, status, reference, and content digest. Missing,
conflicting, unverified, or out-of-scope evidence is quarantined. The signed
evidence artifact must also exist under the configured evidence root and match
its digest; machine authorization verification rechecks those artifacts.

The policy signature and evidence attestations authenticate configured
statements and bytes. They do not establish that a legal conclusion is correct.
The engine does not infer rights from public downloadability, accept
model-generated explanations as evidence, or claim legal certainty.

## Decisions and training

Machine source decisions are recorded as `machine_decision` events. A passing
source decision alone does not approve records or authorize training. Issuing a
machine training authorization also requires a prepared dataset whose source,
revision, URI, language, stage, license, content category, size, built-in
privacy screen, and policy-defined objective checks match the signed policy.
The authorization binds the dataset and training configuration fingerprints,
policy, decision, and machine corpus manifest digests, expiry, and stage. It is
HMAC-signed and stored in
the existing SQLite approval ledger and protected audit-head chain. Existing
revocation applies.

Machine records identify `aviy-autonomous-engine` as principal and carry
`authorization_kind: machine`; they never contain a human approver identity.
Human approvals remain distinct. Machine review may replace individual human
content or privacy decisions only where the trusted policy provides explicit,
testable criteria and the built-in privacy screen passes. Otherwise that
review remains a human gate.

The shared training entry points accept either the existing human handle or a
machine handle. The machine path verifies the signed receipt and exact dataset
at the tokenizer, pretraining, and SFT boundary; checkpoint verification and
resume continue to require the active scope-bound receipt. No training starts
as a side effect of discovery, ingestion, or authorization issuance.

## Source discovery and ingestion

Deployment-provided source discoverers return bounded candidate metadata and
URLs. The engine evaluates required evidence before download, then calls the
existing host-allowlisted URL intake and candidate-preparation services. These
services preserve retrieval provenance and keep original ingestion artifacts
read-only. Results remain candidate packages until policy checks and the
applicable record screens pass.

FineWeb, FineWeb-2, Dolly, OpenWebMath, The Stack, and Common Corpus are
explicitly blocked by name while unresolved. The engine does not update the
production source registry or corpus manifest. Machine authorization requires
exactly one matching source-registry entry approved for training and binds the
live registry digest. Missing, duplicate, conflicting, pending, blocked, or
stage-ineligible registrations are quarantined. Base-pretraining policy is
hard-limited in code to verified public-domain material, regardless of the
administrator-supplied license list. Its registry entry must also contain the
jurisdiction-specific human-reviewed rights evidence required by the existing
approval authority. Machine-issued authorizations are explicitly prohibited for
base pretraining; that stage must use the existing human legal-review approval
path, which is rechecked at the training and checkpoint-resume boundaries.
No real-data training was performed as part of this implementation.
