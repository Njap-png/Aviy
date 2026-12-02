# Milestone 6 — Batch 1: execution contracts and authorization guard

## Scope

Batch 1 introduces the shared contracts required by later training execution
adapters. It does not start a tokenizer, SFT, or base-pretraining run.

## Components

- `TrainingJobContract` binds a unique job identifier to one training stage,
  prepared-dataset fingerprint, and training-configuration fingerprint.
- `TrainingExecutionGuard` checks the live prepared dataset and revalidates
  source eligibility and the durable authorization receipt whenever
  `verify()` is called. The caller must invoke it immediately before execution
  and again at later security boundaries.
- `TrainingJobRegistry` stores lifecycle state in SQLite. Registration uses a
  unique job ID, and state transitions use an immediate transaction plus an
  expected-state predicate to reject duplicate or concurrent transitions.

## Lifecycle

The initial state is `authorized_not_started`. Legal transitions are:

| Current | Allowed next states |
|---|---|
| authorized_not_started | validating, cancelled |
| validating | queued, failed, cancelled |
| queued | running, failed, cancelled |
| running | checkpointing, paused, evaluating, failed, cancelled |
| checkpointing | running, paused, failed |
| paused | validating, cancelled |
| evaluating | completed, failed |
| completed, failed, cancelled | none |

A failed transition requires a non-empty failure reason. Terminal states cannot
be reopened. A retry or recovery operation must create a new job identity or
use a separately reviewed recovery contract in a later batch.

## Security requirements for later batches

- Call the execution guard immediately before entering `running`.
- Recheck authorization at optimizer-step boundaries and before checkpoint
  creation, checkpoint loading, evaluation, and resume.
- Never infer approval from a registry state or a job identifier.
- Treat the signed authorization ledger as the authority; the SQLite lifecycle
  registry is operational metadata, not an approval ledger.
- Base pretraining remains subject to its existing human legal-review pathway.
- No real corpus is authorized by this batch; synthetic fixtures are for tests
  only.

## Verification

The accompanying tests cover contract validation, duplicate job IDs, atomic
expected-state transitions, illegal transitions, failure reasons, repeated
authorization verification, and dataset fingerprint mismatch.

Batch 1 is complete only after the full test suite, Ruff, and Pyright pass.
