# Milestone 6 — Batch 7: Stale-Job Reconciliation and Recovery Readiness

## Scope

Batch 7 adds a bounded, read-only assessment of old non-terminal training jobs. It helps an operator identify records that warrant investigation and distinguishes paused jobs with registered checkpoint metadata from jobs that cannot use the existing explicit recovery path.

The API is:

`TrainingJobRegistry.list_stale_job_assessments(stale_before, limit=100)`

The caller supplies a timezone-aware cutoff. The registry returns non-terminal jobs whose last update is earlier than that cutoff, ordered oldest first with job ID as a deterministic tie-breaker.

## Assessment results

Each immutable `TrainingJobRecoveryAssessment` includes the job ID, current state, last update, supplied cutoff, latest operational event when available, whether checkpoint identity metadata is registered, and a recovery status:

- `paused_checkpoint_requires_verification`: the paused job has a registered immutable checkpoint path, digest, step, and matching contract fingerprint. This is only a readiness hint; the existing Batch 4 resume API must still authenticate the checkpoint bytes, verify exact contract identity and progress, and revalidate live authorization before restoration.
- `paused_checkpoint_missing`: the paused job lacks a complete registered checkpoint identity and cannot use the existing checkpoint recovery path.
- `operator_review_required`: every other non-terminal state. No automatic state transition or recovery is attempted.

Terminal jobs are excluded. Results are immutable, bounded, and read-only.

## Safety boundaries

- The cutoff is an age filter, not evidence that a process is dead, stopped, or interrupted.
- A non-terminal job may still be active. This API does not inspect process IDs, host liveness, locks, heartbeats, leases, or external supervisors.
- The method does not change job rows, timestamps, lifecycle events, checkpoints, authorization receipts, or governance state.
- A registered checkpoint is not treated as authenticated merely because its digest and step are present in SQLite. Batch 4 verification remains mandatory.
- No stale job is automatically failed, paused, resumed, retried, or restarted.
- No background worker, scheduler, process supervisor, lease, heartbeat, automatic crash recovery, training launch, source approval, dataset approval, or legal-policy change is introduced.
- The operational event history remains distinct from the M3 HMAC-signed governance ledger.

## Acceptance criteria

- [x] Stale assessments include only non-terminal records older than the caller-supplied timezone-aware cutoff.
- [x] Results are bounded and deterministic, and invalid cutoffs or limits are rejected.
- [x] Paused jobs are classified according to completeness of registered checkpoint identity metadata without claiming the checkpoint is verified.
- [x] Other non-terminal jobs are flagged for operator review without inferring process death.
- [x] Assessment is read-only: job state, timestamps, and event history remain unchanged.
- [x] Tests cover stale/fresh/terminal filtering, checkpoint readiness classification, ordering, bounds, validation, and no-mutation behavior.
- [x] Full pytest, Ruff, and Pyright pass in the user's Windows verification checkout.

## Verification record

- Full test suite on implementation commit `90db9d0`: **832 passed, 6 skipped**.
- After the import-order-only correction in `6b646b6`: targeted execution/checkpoint tests **36 passed**; Ruff passed; Pyright reported **0 errors, 0 warnings, 0 informations**.
- Verification checkout fast-forwarded to `6b646b6`; working tree clean and synchronized with `origin/codex/milestone-6-governed-execution`.
- The import-order correction changed no runtime behavior; the full suite was not rerun after that test-import-only change.

