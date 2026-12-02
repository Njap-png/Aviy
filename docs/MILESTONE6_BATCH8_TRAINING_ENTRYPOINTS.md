# Milestone 6 — Batch 8: Training Entry-Point Integration

## Purpose

Connect the M6 governed execution primitives to the actual tokenizer, base-pretraining, and supervised-fine-tuning APIs before the next Windows verification pass.

This batch does not launch training, approve any data, change source eligibility, or relax M3/M5 governance.

## Implemented scope

- Tokenizer training can optionally execute through `TrainingJobCoordinator` and a durable `TrainingJobRegistry`.
- Base pretraining can execute through the coordinator and registry. Registry-backed pretraining and SFT require a checkpoint path so a registered job always has a recovery artifact. The pretraining CLI supplies the registry at `AVIY_TRAINING_JOB_DB`, defaulting to `data/aviy_training_jobs.sqlite3`.
- SFT accepts an optional registry and uses the same coordinator lifecycle.
- Checkpoint creation in base pretraining and SFT writes immutable step-specific artifacts when a registry is enabled, moves the registered job through `running -> checkpointing -> running`, and registers the artifact path, digest, step, and contract. The event is appended atomically with registry metadata. A failed registry write cannot overwrite the previous registered recovery artifact.
- Base pretraining supports periodic checkpointing through `checkpoint_interval`; the CLI default is 50 optimizer steps. The final step is checkpointed even when it is not an interval boundary.
- Step count and checkpoint cadence are included in the pretraining configuration fingerprint. SFT epoch target is included in its training configuration fingerprint.
- Explicit resume is available through `TrainingJobCoordinator.execute_resume`. The supplied artifact path must match the path recorded for the paused job, in addition to matching its digest and contract. Caught Python-level interruptions preserve a registered recovery point as `paused`; interruptions without one fail closed. It requires an existing paused job, the exact contract, a registered checkpoint digest and step, successful checkpoint authentication, and fresh live authorization before model/optimizer restoration. The digest is checked again at the actual checkpoint load.
- An operator can pause a job only by explicitly confirming that its process has stopped. The registry itself does not inspect process liveness.
- The `aviy model jobs`, `aviy model stale`, and `aviy model pause-job` commands expose bounded inspection and explicit operator pause. Job records include the immutable checkpoint artifact path, digest, step, and contract fingerprint. Training reports include the governed job ID and final registry state. These commands use the same `AVIY_TRAINING_JOB_DB` path as pretraining.

## Operational commands

- `aviy model jobs --limit 100`: list recent job records.
- `aviy model stale --stale-before 2026-12-01T00:00:00+03:00`: read-only stale-job assessment. The cutoff must include a timezone.
- `aviy model pause-job JOB_ID --expected-state running --confirm-process-stopped`: operator assertion that the process has independently been confirmed stopped. Use `checkpointing` as the expected state only when that is the actual registered state.
- `aviy pretrain ... --checkpoint-interval 50`: save periodic checkpoints. The existing approval, corpus, source registry, and manifest gates remain mandatory.
- `--resume-from` on pretraining requires a matching paused registry job and its registered authenticated checkpoint; it does not accept an arbitrary checkpoint as an operational recovery.

## Safety boundaries

- No automatic stale-job state changes, process-death inference, worker, scheduler, lease, heartbeat, retry, or automatic restart is introduced.
- A caught Python-level interruption (such as Ctrl+C) is marked `paused` only when a checkpoint digest, step, and contract binding are already registered; without that recovery point it is marked `failed`. An OS kill, interpreter crash, or power loss cannot be caught and leaves the last persisted state for read-only assessment. For such jobs, an operator must independently establish that the process is stopped before using the pause command.
- A checkpoint is not resumable merely because a file exists. It must be registered to the exact job contract and pass path binding, HMAC authentication, digest, step, and live-authorization checks. Legacy registry rows without a recorded checkpoint path are not eligible for resume; the system does not guess one.
- Duplicate job IDs are rejected by SQLite. The deterministic contract-derived job IDs intentionally prevent an accidental second execution of the same stage/data/configuration.
- The operational registry remains separate from the M3 signed governance ledger.
- Base pretraining remains subject to the verified public-domain source and corpus authorization gates. No real corpus or tokenizer approval is created by this batch.

## Acceptance criteria

- [x] Tokenizer, base-pretraining, and SFT execution paths are connected to the optional coordinator/registry.
- [x] Training engine periodically writes immutable step-specific artifacts and registers each path/digest/step/contract before returning to the running state.
- [x] Explicit operator pause requires a positive process-stopped assertion and an expected-state update.
- [x] Resume reserves a paused job once, verifies the exact registered artifact path, checkpoint identity and digest, rechecks authorization, and only then restores state.
- [x] A caught Python-level interruption preserves a paused recovery point only when a complete checkpoint registration exists; otherwise it fails closed.
- [x] Duplicate execution, concurrent resume, revocation, tampering, path substitution, caught interruption, and interrupted checkpoint registration are covered by regression tests.
- [x] CLI job inspection, stale assessment, and explicit pause commands are covered by tests.
- [x] Full Windows pytest suite, Ruff, and Pyright pass.
- [x] Dedicated Windows verification checkout is clean and synchronized to the final Batch 8 code commit.

## Verification status

Batch 8 implementation is committed to `codex/milestone-6-batch-8-training-entrypoints` and passed the user's dedicated Windows verification checkout at code commit `4abcde81a83e5dfa152b4af07325e374c4d46e78`.

- Full pytest suite: **841 passed, 6 skipped** in 309.71 seconds.
- Ruff: **All checks passed** (`ruff check aviy tests scripts`).
- Pyright: **0 errors, 0 warnings, 0 informations**.
- Git working tree: clean after verification.
- Local branch and origin branch: synchronized at the expected code commit.

Batch 8 is technically verified. This verification does not authorize or launch training, approve datasets or tokenizer use, create legal clearance, or merge the branch. The branch remains unmerged pending separate review and authorization.
ed to the final Batch 8 commit.

## Verification status

Implementation is committed to `codex/milestone-6-batch-8-training-entrypoints`. Windows verification has not yet been requested or performed. Acceptance boxes remain unchecked until the user's Windows gates pass.
