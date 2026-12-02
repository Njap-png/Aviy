# Milestone 6 — Batch 4: Governed Checkpoint Identity and Recovery

## Scope

Batch 4 binds authenticated checkpoints to the exact M6 training job contract and adds registry-backed checkpoint progress verification. It does not start a training worker or launch a training run.

A governed checkpoint carries a reserved `aviy_execution` metadata record containing:

- Job ID and training stage
- Prepared dataset fingerprint
- Training configuration fingerprint
- Tokenizer fingerprint, when applicable
- Canonical training job contract fingerprint

The binding is inserted by the guarded checkpoint writer. Callers cannot supply or override it. A governed checkpoint cannot be restored through the generic unguarded loader.

## Save and restore boundaries

- The checkpoint HMAC is verified before deserialization is trusted.
- The exact contract binding is compared with the active execution guard before any model, optimizer, scaler, scheduler, or RNG state is restored.
- Live authorization and dataset validation are rechecked before restoration.
- Save operations verify the guard before and after checkpoint serialization. If authorization is revoked during serialization, the resulting artifact is not accepted by the caller.
- Existing model/optimizer compatibility checks and rollback behavior remain in place.

## Registry-backed pause and recovery

The SQLite job registry records the authenticated checkpoint SHA-256 digest, optimization step, and contract fingerprint. These fields are nullable for existing jobs and are added through an additive schema migration.

The explicit lifecycle is:

1. `running -> checkpointing`
2. Write an HMAC-authenticated checkpoint bound to the job contract.
3. Registry verifies the checkpoint HMAC, binding, step, and live guard before recording progress.
4. `checkpointing -> paused`
5. On recovery, require the same paused job, exact contract, registered digest and step; verify HMAC, binding, and current authorization before any state restoration.
6. Successful verification atomically reserves the job by moving `paused -> validating`, preventing concurrent resume attempts.
7. The caller then performs the guarded restore with the registry's exact `expected_checkpoint_digest`; the loader checks that digest in the same authenticated file stream before restoring state.

The filesystem checkpoint and SQLite registry are separate durable resources, not one atomic transaction. A crash before the registry records the checkpoint leaves an orphan artifact that is not eligible for recovery. A job left in `checkpointing` is not automatically resumed. A crash after resume reservation leaves the job in `validating`; no automatic retry or lease recovery is claimed.

## Fail-closed cases

Recovery is rejected for missing registry records, non-paused jobs, absent checkpoint registration, changed job contracts, changed checkpoint bytes, invalid HMAC/sidecar, mismatched embedded identity, inconsistent step, or revoked/invalid authorization.

The registry is operational state, not an authenticity authority. HMAC authentication remains authoritative for checkpoint bytes.

## Limitations

- No background workers, automatic retries, distributed leases, or automatic crash recovery.
- No real corpus training or production launch.
- No source eligibility, legal review, approval, tokenizer authorization, or governance policy changes.
- Generic non-governed checkpoint workflows remain compatible; governed checkpoints require their guard.
- Registry verification is an explicit pre-restore step. It does not itself restore model state or claim end-to-end worker recovery.

## Acceptance criteria

- [ ] Governed checkpoint metadata binds the exact immutable job contract.
- [ ] HMAC and job identity are verified before any state restoration.
- [ ] Generic unguarded restore rejects governed checkpoints.
- [ ] Registry stores checkpoint digest, step, and contract identity.
- [ ] Resume verification requires a paused job and revalidates checkpoint bytes, identity, progress, and live authorization.
- [ ] Regression tests cover valid recovery, contract mismatch, missing guard, tampering, and revocation.
- [ ] Full pytest, Ruff, and Pyright gates pass locally.
