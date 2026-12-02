# Milestone 6 — Batch 3: registry-backed synchronous orchestration

## Scope

Batch 3 adds a synchronous coordinator that connects the durable training-job
registry to a guarded execution callback. It does not add a background worker,
automatically schedule jobs, or launch any real training run.

## Execution contract

- Verify the authoritative execution guard before registering a job.
- Persist the lifecycle transitions:
  `authorized_not_started -> validating -> queued -> running -> evaluating -> completed`.
- Recheck the guard during validation, immediately before entering `running`,
  and before marking the job complete.
- On an exception after registration, attempt to transition the current
  non-terminal state to `failed`.
- Persist only the exception class and a generic failure description, not the
  exception message, because messages may contain sensitive paths or values.
- Return the operation result only after the final authorization check and
  successful completion transition.

The signed authorization ledger remains authoritative. Registry state,
contract identity, and successful callback execution are never substitutes
for a valid authorization receipt.

## Deliberate limitations

- The coordinator is synchronous and executes the supplied callback in the
  calling process. There is no queue consumer, background worker, distributed
  lease, heartbeat, automatic retry, or crash-recovery claim.
- The coordinator does not itself create approvals or modify source eligibility.
- The callback must still use the guarded training entry point; the coordinator
  adds lifecycle tracking and boundary checks but does not replace optimizer,
  checkpoint, evaluation, or resume checks.
- No real corpus or training run is authorized by this batch. Tests use
  synthetic contracts and guard doubles only.

## Acceptance criteria

- [x] Guard verification occurs before job registration.
- [x] Successful callbacks persist the complete lifecycle and return their result.
- [x] Authorization failure before running prevents callback execution and marks
  the registered job failed.
- [x] Callback exceptions mark the job failed without persisting exception text.
- [x] Duplicate job identities cannot overwrite an existing registry record.
- [x] Windows targeted/full tests, Ruff, and Pyright pass.
