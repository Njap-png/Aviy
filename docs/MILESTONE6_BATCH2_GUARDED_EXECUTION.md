# Milestone 6 — Batch 2: Guarded execution boundaries

## Scope

Batch 2 connects the reusable Batch 1 `TrainingExecutionGuard` to the existing training entry points. The guard rechecks the durable authorization, exact dataset fingerprint, source eligibility and approval scope at execution boundaries.

## Enforced boundaries

- Generic optimizer engine: immediately before every optimizer update.
- Base pretraining: passes the scoped guard into the optimizer engine; resume restoration and final checkpoint publication are rechecked by the engine.
- Supervised fine-tuning: checks before every optimizer update, before validation evaluation, before checkpoint publication, and before checkpoint restoration.
- Tokenizer training: checks before starting BPE construction and again after construction. If authorization is revoked or the dataset/scope changes during the build, the tokenizer result is not returned.

## Fail-closed behavior

A failed authorization check raises and stops the operation before the next optimizer update, checkpoint restore, checkpoint publication, or validation boundary. The existing signed approval and machine authorization policies remain authoritative. This batch does not create approvals, alter trusted rosters, change source eligibility, or authorize any corpus.

## Deliberate limitations

- Batch 2 does not introduce a background worker or automatically launch jobs.
- Batch 2 does not claim to interrupt a currently executing GPU kernel or Python operation mid-instruction; it checks at defined boundaries and prevents the next protected action.
- Tokenizer construction is a CPU operation without optimizer steps. It is checked before and after construction; revocation during the operation causes its result to be discarded.
- Lifecycle persistence and orchestration across queued/running/paused/completed states remain separate work.
- No real dataset training was launched as part of implementation or tests. Tests use synthetic fixtures only.

## Acceptance criteria

- [x] Recheck authorization immediately before each optimizer update in the generic engine.
- [x] Wire the guard into base pretraining and SFT.
- [x] Recheck before resume restoration, evaluation and checkpoint publication.
- [x] Recheck tokenizer authorization before and after tokenizer construction.
- [x] Add regression tests proving revocation prevents the next optimizer update.
- [x] Windows targeted/full tests, Ruff and Pyright pass before Batch 2 is accepted.
