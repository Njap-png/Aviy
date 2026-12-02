# Milestone 6 — Batch 6: Atomic Operational Job Event History

## Scope

Batch 6 adds an append-only-at-the-application-layer SQLite event history for governed training jobs. Events are written in the same transaction as the registry mutation they describe.

## Event types

- `job_registered`: initial registration into `authorized_not_started`.
- `state_transition`: each successful compare-and-set lifecycle transition.
- `checkpoint_recorded`: checkpoint digest and step accepted by the registry while the job is `checkpointing`.
- `resume_reserved`: successful atomic reservation from `paused` to `validating`.

Events contain only operational identifiers, state names, timestamps, and checkpoint digest/step metadata. They do not contain authorization receipts, approval secrets, exception messages, dataset content, source records, or credentials.

## Query contract

- `TrainingJobRegistry.list_events(job_id, limit=100)` returns an immutable tuple ordered by monotonically allocated event ID.
- Limits are integers from 1 through 1000; booleans and other numeric types are rejected.
- A missing or legacy job with no recorded events returns an empty tuple.
- The API is read-only and bounded.

## Atomicity and migration

- Registration, state transitions, checkpoint registration, and resume reservation insert their event in the same `BEGIN IMMEDIATE` transaction as the corresponding registry mutation.
- If the event insert fails, the associated registry mutation rolls back.
- The event table and index are created additively when a registry is opened.
- Existing job rows are preserved. Historical events are not fabricated for pre-Batch-6 jobs because their transition history cannot be reliably reconstructed.
- SQLite event IDs provide deterministic ordering, not cryptographic tamper evidence.

## Security boundaries and limitations

- Operational events are not an authorization ledger and do not replace the M3 HMAC-signed governance ledger.
- Events do not grant, infer, or expand training authorization.
- Application code does not expose an event mutation or deletion API, but this is not a claim of cryptographic immutability against direct database modification.
- No worker, scheduler, retry, lease, automatic recovery, training launch, source approval, dataset approval, or legal-policy change is introduced.

## Acceptance criteria

- [x] Every successful registration, lifecycle transition, checkpoint registration, and resume reservation has exactly one matching event.
- [x] Registry updates and event inserts are atomic; event-write failure rolls back the registry mutation.
- [x] Stale or failed transitions do not create success events.
- [x] Checkpoint and resume events match persisted checkpoint identity and progress.
- [x] Event listing is bounded, deterministic, read-only, and rejects invalid arguments.
- [x] Existing registry databases migrate without data loss or fabricated historical events.
- [x] Full pytest (830 passed, 6 skipped), Ruff, and Pyright pass in the user's Windows verification checkout.
