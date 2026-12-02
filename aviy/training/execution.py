"""Authorization-bound contracts and durable lifecycle registry for training jobs.

This module deliberately does not launch training. It supplies the identity,
authorization guard, and state transitions used by later execution adapters.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

from aviy.training.authorization import (
    TrainingApprovalScope,
    TrainingStage,
    build_training_scope,
    fingerprint_prepared_dataset,
    is_training_authorization_handle,
    require_training_authorization,
    training_configuration_fingerprint,
    validate_training_dataset,
)
from aviy.training.checkpoints import load_verified_checkpoint, verify_checkpoint

TrainingJobState = Literal[
    "authorized_not_started",
    "validating",
    "queued",
    "running",
    "checkpointing",
    "paused",
    "evaluating",
    "completed",
    "failed",
    "cancelled",
]

TrainingJobRecoveryStatus = Literal[
    "paused_checkpoint_requires_verification",
    "paused_checkpoint_missing",
    "operator_review_required",
]

TERMINAL_STATES = frozenset({"completed", "failed", "cancelled"})
_ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "authorized_not_started": frozenset({"validating", "cancelled"}),
    "validating": frozenset({"queued", "failed", "cancelled"}),
    "queued": frozenset({"running", "failed", "cancelled"}),
    "running": frozenset(
        {"checkpointing", "paused", "evaluating", "failed", "cancelled"}
    ),
    "checkpointing": frozenset({"running", "paused", "failed"}),
    "paused": frozenset({"validating", "cancelled"}),
    "evaluating": frozenset({"completed", "failed"}),
    "completed": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _checkpoint_binding(contract: TrainingJobContract) -> dict[str, Any]:
    """Return the reserved, exact job identity embedded in governed checkpoints."""
    return {
        "job_id": contract.job_id,
        "stage": contract.stage,
        "dataset_fingerprint": contract.dataset_fingerprint,
        "training_configuration_fingerprint": (
            contract.training_configuration_fingerprint
        ),
        "tokenizer_fingerprint": contract.tokenizer_fingerprint,
        "contract_fingerprint": contract.fingerprint,
    }


@dataclass(frozen=True)
class TrainingJobContract:
    """Immutable binding between one job, dataset, stage, and configuration."""

    job_id: str
    stage: TrainingStage
    dataset_fingerprint: str
    training_configuration_fingerprint: str
    tokenizer_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id.strip():
            raise ValueError("job_id must be a non-empty string")
        if self.stage not in {
            "tokenizer_training",
            "supervised_finetuning",
            "base_pretraining",
        }:
            raise ValueError("Unsupported training stage")
        for field_name, value in (
            ("dataset_fingerprint", self.dataset_fingerprint),
            ("training_configuration_fingerprint", self.training_configuration_fingerprint),
        ):
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{field_name} must be a SHA-256 digest")
            try:
                bytes.fromhex(value)
            except ValueError as exc:
                raise ValueError(f"{field_name} must be a SHA-256 digest") from exc
            if value != value.lower():
                raise ValueError(f"{field_name} must use lowercase hexadecimal")
        if self.tokenizer_fingerprint is not None:
            value = self.tokenizer_fingerprint
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(
                    "tokenizer_fingerprint must be a SHA-256 digest"
                )
            try:
                bytes.fromhex(value)
            except ValueError as exc:
                raise ValueError(
                    "tokenizer_fingerprint must be a SHA-256 digest"
                ) from exc
            if value != value.lower():
                raise ValueError("tokenizer_fingerprint must use lowercase hexadecimal")

    @property
    def fingerprint(self) -> str:
        return _canonical_digest(asdict(self))


class TrainingExecutionGuard:
    """Revalidate live authorization and immutable job inputs at each boundary."""

    def __init__(
        self,
        *,
        contract: TrainingJobContract,
        dataset: object,
        authorization: object,
        expected_scope: TrainingApprovalScope,
    ) -> None:
        if not is_training_authorization_handle(authorization):
            raise PermissionError("A durable training authorization is required")
        if expected_scope.stage != contract.stage:
            raise PermissionError("Authorization stage does not match the job")
        if expected_scope.dataset_fingerprint != contract.dataset_fingerprint:
            raise PermissionError("Authorization dataset scope does not match the job")
        if (
            expected_scope.training_configuration_fingerprint
            != contract.training_configuration_fingerprint
        ):
            raise PermissionError(
                "Authorization configuration scope does not match the job"
            )
        if expected_scope.tokenizer_fingerprint != contract.tokenizer_fingerprint:
            raise PermissionError("Authorization tokenizer scope does not match the job")
        if fingerprint_prepared_dataset(dataset) != contract.dataset_fingerprint:
            raise PermissionError("Prepared dataset fingerprint does not match the job")
        self.contract = contract
        self.dataset = dataset
        self.authorization = authorization
        self.expected_scope = expected_scope

    @classmethod
    def create(
        cls,
        *,
        job_id: str,
        stage: TrainingStage,
        dataset: object,
        authorization: object,
        training_configuration: dict[str, Any],
        tokenizer_fingerprint: str | None,
    ) -> TrainingExecutionGuard:
        dataset_fingerprint = fingerprint_prepared_dataset(dataset)
        configuration_fingerprint = training_configuration_fingerprint(
            training_configuration
        )
        scope = build_training_scope(
            authorization,
            stage=stage,
            dataset_fingerprint=dataset_fingerprint,
            tokenizer_fingerprint=tokenizer_fingerprint,
            training_configuration=training_configuration,
        )
        contract = TrainingJobContract(
            job_id=job_id,
            stage=stage,
            dataset_fingerprint=dataset_fingerprint,
            training_configuration_fingerprint=configuration_fingerprint,
            tokenizer_fingerprint=tokenizer_fingerprint,
        )
        return cls(
            contract=contract,
            dataset=dataset,
            authorization=authorization,
            expected_scope=scope,
        )

    def verify(self) -> dict[str, Any]:
        """Fail closed if data, source eligibility, expiry, revocation, or ledger changes."""
        if fingerprint_prepared_dataset(self.dataset) != self.contract.dataset_fingerprint:
            raise PermissionError("Prepared dataset changed after job validation")
        validate_training_dataset(self.dataset, self.authorization)
        receipt = require_training_authorization(
            self.authorization, expected_scope=self.expected_scope
        )
        if not isinstance(receipt, dict) or not receipt:
            raise PermissionError("Authorization verifier returned an invalid receipt")
        return receipt


@dataclass(frozen=True)
class TrainingJobRecord:
    job_id: str
    stage: str
    dataset_fingerprint: str
    training_configuration_fingerprint: str
    tokenizer_fingerprint: str | None
    contract_fingerprint: str
    state: TrainingJobState
    created_at: str
    updated_at: str
    failure_reason: str | None = None
    checkpoint_path: str | None = None
    checkpoint_digest: str | None = None
    checkpoint_step: int | None = None
    checkpoint_contract_fingerprint: str | None = None


@dataclass(frozen=True)
class TrainingJobEvent:
    """Safe operational event; it is not a cryptographic audit record."""

    event_id: int
    job_id: str
    event_type: str
    from_state: str | None
    to_state: str | None
    occurred_at: str
    checkpoint_digest: str | None = None
    checkpoint_step: int | None = None


@dataclass(frozen=True)
class TrainingJobRecoveryAssessment:
    """Read-only stale-job assessment; it never proves process termination."""

    job_id: str
    state: TrainingJobState
    updated_at: str
    stale_before: str
    latest_event_type: str | None
    latest_event_at: str | None
    checkpoint_registered: bool
    recovery_status: TrainingJobRecoveryStatus


class TrainingJobRegistry:
    """SQLite-backed lifecycle registry with atomic transitions and duplicate protection."""

    def __init__(self, database: str | Path) -> None:
        self.database = Path(database).expanduser().absolute()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        if self.database.exists() and self.database.is_symlink():
            raise ValueError("Training job registry cannot be a symlink")
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(
            str(self.database), timeout=10, isolation_level=None
        )
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout = 10000")
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS training_jobs (
                    job_id TEXT PRIMARY KEY,
                    stage TEXT NOT NULL,
                    dataset_fingerprint TEXT NOT NULL,
                    training_configuration_fingerprint TEXT NOT NULL,
                    tokenizer_fingerprint TEXT,
                    contract_fingerprint TEXT NOT NULL,
                    state TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    failure_reason TEXT,
                    checkpoint_path TEXT,
                    checkpoint_digest TEXT,
                    checkpoint_step INTEGER,
                    checkpoint_contract_fingerprint TEXT
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(training_jobs)")
            }
            for name, declaration in (
                ("checkpoint_path", "TEXT"),
                ("checkpoint_digest", "TEXT"),
                ("checkpoint_step", "INTEGER"),
                ("checkpoint_contract_fingerprint", "TEXT"),
            ):
                if name not in columns:
                    connection.execute(
                        f"ALTER TABLE training_jobs ADD COLUMN {name} {declaration}"
                    )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS training_job_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES training_jobs(job_id),
                    event_type TEXT NOT NULL,
                    from_state TEXT,
                    to_state TEXT,
                    occurred_at TEXT NOT NULL,
                    checkpoint_digest TEXT,
                    checkpoint_step INTEGER
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_training_job_events_job_id_event_id
                ON training_job_events(job_id, event_id)
                """
            )

    @staticmethod
    def _insert_event(
        connection: sqlite3.Connection,
        *,
        job_id: str,
        event_type: str,
        from_state: str | None,
        to_state: str | None,
        occurred_at: str,
        checkpoint_digest: str | None = None,
        checkpoint_step: int | None = None,
    ) -> None:
        """Append one allowlisted operational event in the caller's transaction."""
        if event_type not in {
            "job_registered",
            "state_transition",
            "checkpoint_recorded",
            "resume_reserved",
        }:
            raise ValueError("Unsupported training job event type")
        connection.execute(
            """
            INSERT INTO training_job_events (
                job_id, event_type, from_state, to_state, occurred_at,
                checkpoint_digest, checkpoint_step
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                event_type,
                from_state,
                to_state,
                occurred_at,
                checkpoint_digest,
                checkpoint_step,
            ),
        )

    def register(self, contract: TrainingJobContract) -> TrainingJobRecord:
        now = _utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    """
                    INSERT INTO training_jobs (
                        job_id, stage, dataset_fingerprint,
                        training_configuration_fingerprint, tokenizer_fingerprint,
                        contract_fingerprint, state, created_at, updated_at, failure_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, 'authorized_not_started', ?, ?, NULL)
                    """,
                    (
                        contract.job_id,
                        contract.stage,
                        contract.dataset_fingerprint,
                        contract.training_configuration_fingerprint,
                        contract.tokenizer_fingerprint,
                        contract.fingerprint,
                        now,
                        now,
                    ),
                )
                self._insert_event(
                    connection,
                    job_id=contract.job_id,
                    event_type="job_registered",
                    from_state=None,
                    to_state="authorized_not_started",
                    occurred_at=now,
                )
                connection.commit()
            except sqlite3.IntegrityError as exc:
                connection.rollback()
                raise ValueError("Training job ID is already registered") from exc
            except Exception:
                connection.rollback()
                raise
        record = self.get(contract.job_id)
        if record is None:
            raise RuntimeError("Registered training job could not be read back")
        return record

    def get(self, job_id: str) -> TrainingJobRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM training_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return self._record(row) if row is not None else None

    def list_jobs(self, *, limit: int = 100) -> tuple[TrainingJobRecord, ...]:
        """Return a bounded, deterministic snapshot of recently updated jobs."""
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 1000
        ):
            raise ValueError("limit must be an integer between 1 and 1000")
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM training_jobs
                ORDER BY updated_at DESC, job_id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return tuple(self._record(row) for row in rows)

    def list_stale_job_assessments(
        self, *, stale_before: datetime, limit: int = 100
    ) -> tuple[TrainingJobRecoveryAssessment, ...]:
        """List old non-terminal jobs for review without inferring process death.

        The cutoff is an operator-supplied age threshold, not a liveness signal.
        This method is read-only: it does not alter jobs, events, checkpoints,
        or authorization state.
        """
        if (
            not isinstance(stale_before, datetime)
            or stale_before.tzinfo is None
            or stale_before.utcoffset() is None
        ):
            raise ValueError("stale_before must be a timezone-aware datetime")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 1000
        ):
            raise ValueError("limit must be an integer between 1 and 1000")
        cutoff = stale_before.astimezone(UTC).isoformat(timespec="microseconds")
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT j.*,
                       e.event_type AS latest_event_type,
                       e.occurred_at AS latest_event_at
                FROM training_jobs AS j
                LEFT JOIN training_job_events AS e
                  ON e.event_id = (
                      SELECT MAX(event_id)
                      FROM training_job_events
                      WHERE job_id = j.job_id
                  )
                WHERE j.state NOT IN ('completed', 'failed', 'cancelled')
                  AND j.updated_at < ?
                ORDER BY j.updated_at ASC, j.job_id ASC
                LIMIT ?
                """,
                (cutoff, limit),
            ).fetchall()

        assessments: list[TrainingJobRecoveryAssessment] = []
        for row in rows:
            checkpoint_registered = (
                row["checkpoint_path"] is not None
                and row["checkpoint_digest"] is not None
                and row["checkpoint_step"] is not None
                and row["checkpoint_contract_fingerprint"]
                == row["contract_fingerprint"]
            )
            state = row["state"]
            if state == "paused" and checkpoint_registered:
                recovery_status: TrainingJobRecoveryStatus = (
                    "paused_checkpoint_requires_verification"
                )
            elif state == "paused":
                recovery_status = "paused_checkpoint_missing"
            else:
                recovery_status = "operator_review_required"
            assessments.append(
                TrainingJobRecoveryAssessment(
                    job_id=row["job_id"],
                    state=state,
                    updated_at=row["updated_at"],
                    stale_before=cutoff,
                    latest_event_type=row["latest_event_type"],
                    latest_event_at=row["latest_event_at"],
                    checkpoint_registered=checkpoint_registered,
                    recovery_status=recovery_status,
                )
            )
        return tuple(assessments)

    def list_events(
        self, job_id: str, *, limit: int = 100
    ) -> tuple[TrainingJobEvent, ...]:
        """Return a bounded chronological snapshot of one job's operational events."""
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must be a non-empty string")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 1000
        ):
            raise ValueError("limit must be an integer between 1 and 1000")
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT event_id, job_id, event_type, from_state, to_state,
                       occurred_at, checkpoint_digest, checkpoint_step
                FROM training_job_events
                WHERE job_id = ?
                ORDER BY event_id ASC
                LIMIT ?
                """,
                (job_id, limit),
            ).fetchall()
        return tuple(
            TrainingJobEvent(
                event_id=row["event_id"],
                job_id=row["job_id"],
                event_type=row["event_type"],
                from_state=row["from_state"],
                to_state=row["to_state"],
                occurred_at=row["occurred_at"],
                checkpoint_digest=row["checkpoint_digest"],
                checkpoint_step=row["checkpoint_step"],
            )
            for row in rows
        )

    def record_checkpoint(
        self,
        contract: TrainingJobContract,
        *,
        checkpoint_path: str | Path,
        guard: TrainingExecutionGuard,
    ) -> TrainingJobRecord:
        """Authenticate and bind a checkpoint to a checkpointing registered job."""
        if guard.contract.fingerprint != contract.fingerprint:
            raise PermissionError("Checkpoint guard does not match the registered job")
        checkpoint_digest = verify_checkpoint(checkpoint_path)
        payload = load_verified_checkpoint(
            checkpoint_path,
            map_location="cpu",
            expected_digest=checkpoint_digest,
        )
        metadata = payload.get("metadata")
        if (
            not isinstance(metadata, dict)
            or metadata.get("aviy_execution") != _checkpoint_binding(contract)
        ):
            raise PermissionError("Checkpoint job-contract identity does not match")
        step = payload.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("Checkpoint step is invalid")
        guard.verify()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.execute(
                    """
                    UPDATE training_jobs
                    SET checkpoint_path = ?, checkpoint_digest = ?, checkpoint_step = ?,
                        checkpoint_contract_fingerprint = ?, updated_at = ?
                    WHERE job_id = ? AND state = 'checkpointing'
                      AND contract_fingerprint = ?
                    """,
                    (
                        str(Path(checkpoint_path).expanduser().absolute()),
                        checkpoint_digest,
                        step,
                        contract.fingerprint,
                        _utc_now(),
                        contract.job_id,
                        contract.fingerprint,
                    ),
                )
                if cursor.rowcount != 1:
                    raise ValueError(
                        "Checkpoint does not match a checkpointing registered job"
                    )
                self._insert_event(
                    connection,
                    job_id=contract.job_id,
                    event_type="checkpoint_recorded",
                    from_state="checkpointing",
                    to_state="checkpointing",
                    occurred_at=_utc_now(),
                    checkpoint_digest=checkpoint_digest,
                    checkpoint_step=step,
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        record = self.get(contract.job_id)
        if record is None:
            raise RuntimeError("Training job disappeared after checkpoint recording")
        return record

    def verify_resume_checkpoint(
        self,
        contract: TrainingJobContract,
        *,
        checkpoint_path: str | Path,
        guard: TrainingExecutionGuard,
    ) -> dict[str, Any]:
        """Authenticate and bind a paused job's checkpoint before state restoration."""
        record = self.get(contract.job_id)
        if record is None or record.state != "paused":
            raise ValueError("Only a paused registered job can be resumed")
        if (
            record.contract_fingerprint != contract.fingerprint
            or record.checkpoint_contract_fingerprint != contract.fingerprint
            or record.checkpoint_path is None
            or record.checkpoint_digest is None
            or record.checkpoint_step is None
        ):
            raise ValueError("Paused job has no matching registered checkpoint")
        if guard.contract.fingerprint != contract.fingerprint:
            raise PermissionError("Resume guard does not match the registered job")
        supplied_path = str(Path(checkpoint_path).expanduser().absolute())
        if supplied_path != record.checkpoint_path:
            raise PermissionError("Resume checkpoint path does not match the registered artifact")
        payload = load_verified_checkpoint(
            checkpoint_path,
            map_location="cpu",
            expected_digest=record.checkpoint_digest,
        )
        metadata = payload.get("metadata")
        if (
            not isinstance(metadata, dict)
            or metadata.get("aviy_execution") != _checkpoint_binding(contract)
        ):
            raise PermissionError("Checkpoint job-contract identity does not match")
        if payload.get("step") != record.checkpoint_step:
            raise ValueError("Checkpoint progress does not match the paused job")
        guard.verify()
        # Atomically reserve this paused job for one recovery attempt. A
        # concurrent resume cannot validate the same checkpoint twice.
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.execute(
                    """
                    UPDATE training_jobs
                    SET state = 'validating', updated_at = ?
                    WHERE job_id = ? AND state = 'paused'
                      AND contract_fingerprint = ?
                      AND checkpoint_digest = ? AND checkpoint_step = ?
                    """,
                    (
                        _utc_now(),
                        contract.job_id,
                        contract.fingerprint,
                        record.checkpoint_digest,
                        record.checkpoint_step,
                    ),
                )
                if cursor.rowcount != 1:
                    raise ValueError("Paused job state changed during resume validation")
                self._insert_event(
                    connection,
                    job_id=contract.job_id,
                    event_type="resume_reserved",
                    from_state="paused",
                    to_state="validating",
                    occurred_at=_utc_now(),
                    checkpoint_digest=record.checkpoint_digest,
                    checkpoint_step=record.checkpoint_step,
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return payload

    def pause_for_operator(
        self,
        job_id: str,
        *,
        expected_state: Literal["running", "checkpointing"],
        confirmed_process_stopped: bool,
    ) -> TrainingJobRecord:
        """Pause a job only after an operator explicitly confirms its process stopped.

        The registry does not inspect process liveness. This assertion is an
        operator responsibility and is protected by an expected-state update.
        """
        if confirmed_process_stopped is not True:
            raise PermissionError("Explicit process-stopped confirmation is required")
        return self.transition(
            job_id,
            expected_state=expected_state,
            new_state="paused",
        )

    def transition(
        self,
        job_id: str,
        *,
        expected_state: TrainingJobState,
        new_state: TrainingJobState,
        failure_reason: str | None = None,
    ) -> TrainingJobRecord:
        if new_state not in _ALLOWED_TRANSITIONS.get(expected_state, frozenset()):
            raise ValueError(
                f"Illegal training lifecycle transition: {expected_state} -> {new_state}"
            )
        if new_state == "failed":
            if not isinstance(failure_reason, str) or not failure_reason.strip():
                raise ValueError("failure reason is required when failing a training job")
        elif failure_reason is not None:
            raise ValueError("failure_reason is only valid for the failed state")

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.execute(
                    """
                    UPDATE training_jobs
                    SET state = ?, updated_at = ?, failure_reason = ?
                    WHERE job_id = ? AND state = ?
                    """,
                    (new_state, _utc_now(), failure_reason, job_id, expected_state),
                )
                if cursor.rowcount != 1:
                    raise ValueError("Training job is missing or its state changed concurrently")
                self._insert_event(
                    connection,
                    job_id=job_id,
                    event_type="state_transition",
                    from_state=expected_state,
                    to_state=new_state,
                    occurred_at=_utc_now(),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        record = self.get(job_id)
        if record is None:
            raise RuntimeError("Training job disappeared after transition")
        return record

    @staticmethod
    def _record(row: sqlite3.Row) -> TrainingJobRecord:
        return TrainingJobRecord(
            job_id=row["job_id"],
            stage=row["stage"],
            dataset_fingerprint=row["dataset_fingerprint"],
            training_configuration_fingerprint=row["training_configuration_fingerprint"],
            tokenizer_fingerprint=row["tokenizer_fingerprint"],
            contract_fingerprint=row["contract_fingerprint"],
            state=row["state"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            failure_reason=row["failure_reason"],
            checkpoint_path=row["checkpoint_path"],
            checkpoint_digest=row["checkpoint_digest"],
            checkpoint_step=row["checkpoint_step"],
            checkpoint_contract_fingerprint=row["checkpoint_contract_fingerprint"],
        )


_ResultT = TypeVar("_ResultT")


class TrainingJobCoordinator:
    """Run one synchronous operation under a persisted, guarded job lifecycle.

    The registry records operational state only. The execution guard remains
    the sole authority for dataset eligibility and training authorization.
    """

    def __init__(self, registry: TrainingJobRegistry) -> None:
        self.registry = registry

    def execute(
        self,
        guard: TrainingExecutionGuard,
        operation: Callable[[], _ResultT],
    ) -> _ResultT:
        """Verify, register, execute, and finalize one guarded training job."""
        contract = guard.contract
        # Do not create a job record until the authoritative approval is valid.
        guard.verify()
        self.registry.register(contract)

        try:
            self.registry.transition(
                contract.job_id,
                expected_state="authorized_not_started",
                new_state="validating",
            )
            guard.verify()
            self.registry.transition(
                contract.job_id,
                expected_state="validating",
                new_state="queued",
            )
            # Recheck immediately before the job enters the running state.
            guard.verify()
            self.registry.transition(
                contract.job_id,
                expected_state="queued",
                new_state="running",
            )

            result = operation()

            self.registry.transition(
                contract.job_id,
                expected_state="running",
                new_state="evaluating",
            )
            guard.verify()
            self.registry.transition(
                contract.job_id,
                expected_state="evaluating",
                new_state="completed",
            )
            return result
        except BaseException as exc:
            # Include Python-level interruption signals (for example,
            # KeyboardInterrupt) in best-effort lifecycle finalization. An OS
            # process kill or power loss cannot be caught here.
            # Preserve the original operation/interruption exception if
            # registry finalization itself is unavailable or races.
            with suppress(Exception):
                record = self.registry.get(contract.job_id)
                if record is not None:
                    recoverable_interrupt = (
                        not isinstance(exc, Exception)
                        and record.checkpoint_digest is not None
                        and record.checkpoint_step is not None
                        and record.checkpoint_contract_fingerprint == contract.fingerprint
                        and "paused" in _ALLOWED_TRANSITIONS.get(record.state, frozenset())
                    )
                    target_state: TrainingJobState = (
                        "paused"
                        if recoverable_interrupt
                        else "failed"
                    )
                    if target_state in _ALLOWED_TRANSITIONS.get(record.state, frozenset()):
                        reason = (
                            None
                            if recoverable_interrupt
                            else (
                                f"{type(exc).__name__}: governed execution interrupted"
                                if not isinstance(exc, Exception)
                                else f"{type(exc).__name__}: governed execution failed"
                            )
                        )
                        self.registry.transition(
                            contract.job_id,
                            expected_state=record.state,
                            new_state=target_state,
                            # Never persist exception messages, which may contain
                            # paths, credentials, or other sensitive values.
                            failure_reason=reason,
                        )
            raise


    def execute_resume(
        self,
        guard: TrainingExecutionGuard,
        *,
        checkpoint_path: str | Path,
        operation: Callable[[str], _ResultT],
    ) -> _ResultT:
        """Resume one explicitly paused job from its registered verified checkpoint.

        Checkpoint authentication, exact contract identity, progress binding, and
        live authorization are checked before the operation can restore state.
        The callback receives the registered digest for a second check at load.
        """
        contract = guard.contract
        guard.verify()
        try:
            payload = self.registry.verify_resume_checkpoint(
                contract,
                checkpoint_path=checkpoint_path,
                guard=guard,
            )
            record = self.registry.get(contract.job_id)
            if record is None or record.checkpoint_digest is None:
                raise RuntimeError("Resume reservation lost its checkpoint registration")
            if payload.get("step") != record.checkpoint_step:
                raise ValueError("Verified resume checkpoint progress changed")
            self.registry.transition(
                contract.job_id,
                expected_state="validating",
                new_state="queued",
            )
            guard.verify()
            self.registry.transition(
                contract.job_id,
                expected_state="queued",
                new_state="running",
            )
            result = operation(record.checkpoint_digest)
            self.registry.transition(
                contract.job_id,
                expected_state="running",
                new_state="evaluating",
            )
            guard.verify()
            self.registry.transition(
                contract.job_id,
                expected_state="evaluating",
                new_state="completed",
            )
            return result
        except BaseException as exc:
            with suppress(Exception):
                current = self.registry.get(contract.job_id)
                if current is not None:
                    recoverable_interrupt = (
                        not isinstance(exc, Exception)
                        and current.checkpoint_digest is not None
                        and current.checkpoint_step is not None
                        and current.checkpoint_contract_fingerprint == contract.fingerprint
                        and "paused" in _ALLOWED_TRANSITIONS.get(current.state, frozenset())
                    )
                    target_state: TrainingJobState = (
                        "paused"
                        if recoverable_interrupt
                        else "failed"
                    )
                    if target_state in _ALLOWED_TRANSITIONS.get(current.state, frozenset()):
                        reason = (
                            None
                            if recoverable_interrupt
                            else (
                                f"{type(exc).__name__}: governed resume interrupted"
                                if not isinstance(exc, Exception)
                                else f"{type(exc).__name__}: governed resume failed"
                            )
                        )
                        self.registry.transition(
                            contract.job_id,
                            expected_state=current.state,
                            new_state=target_state,
                            failure_reason=reason,
                        )
            raise
