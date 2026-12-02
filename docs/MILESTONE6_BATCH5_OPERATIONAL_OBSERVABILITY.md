# Milestone 6 — Batch 5: Operational Job Inspection and Interruption Handling

## Scope

Batch 5 improves visibility into the durable synchronous job registry and makes the coordinator best-effort finalize Python-level interruptions. It does not introduce a worker, scheduler, retry loop, process supervisor, or automatic crash-recovery mechanism.

## Bounded registry inspection

- `TrainingJobRegistry.list_jobs(limit=100)` returns an immutable tuple of job records.
- Results are ordered by most recently updated first, with job ID as a deterministic tie-breaker.
- The limit must be an integer from 1 through 1000; booleans and other numeric types are rejected.
- The API exposes persisted operational records only. It does not grant, infer, or modify training authorization.

## Coordinator interruption behavior

- The synchronous coordinator catches `BaseException` around its registered lifecycle so Python-level signals such as `KeyboardInterrupt` and `SystemExit` trigger best-effort transition to `failed`, where that transition is legal.
- The original exception is always re-raised.
- Persisted failure reasons contain only the exception class and a fixed safe description; exception messages are not stored.
- If registry lookup or failure finalization itself fails, that secondary error is suppressed so it cannot replace the original operation exception. The last durable registry state may therefore remain non-terminal and must be treated as unresolved.
- Initial authorization verification remains outside registration: a job is not registered if the first guard check fails.

## Explicit limitations

- Python exception handling cannot catch forced process termination, interpreter crashes, machine shutdown, or power loss.
- A non-terminal job record is not proof that its process is still active or that it was interrupted.
- No automatic stale-job inference, timeout, lease, worker heartbeat, retry, restart, or process supervision is implemented.
- Recovery remains explicit and requires the Batch 4 paused-job checkpoint verification and current authorization checks.
- No training is launched; no source, dataset, tokenizer, approval, or legal eligibility policy changes are made.

## Acceptance criteria

- [x] Registry exposes a bounded, deterministic, read-only job listing.
- [x] Invalid listing limits are rejected.
- [x] KeyboardInterrupt and SystemExit are persisted as safe failed outcomes where possible and are re-raised.
- [x] Registry-finalization failure does not mask the original operation exception.
- [x] Tests, Ruff, and Pyright pass in the user's Windows verification checkout (820 passed, 6 skipped; Ruff passed; Pyright 0 errors/warnings/informations).
