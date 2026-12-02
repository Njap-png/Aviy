"""Public training utilities."""

from aviy.training.authorization import (
    TrainingApprovalAuthority,
    TrainingApprovalHandle,
    TrainingApprovalScope,
    fingerprint_prepared_dataset,
    training_configuration_fingerprint,
)
from aviy.training.autonomous import (
    AutonomousTrainingAuthority,
    EligibilityDecision,
    MachineTrainingAuthorization,
)
from aviy.training.checkpoints import (
    atomic_save_checkpoint,
    load_verified_checkpoint,
    verify_checkpoint,
)
from aviy.training.engine import (
    load_checkpoint,
    migrate_legacy_checkpoint,
    resource_report,
    save_checkpoint,
    train_steps,
    write_training_report,
)
from aviy.training.execution import (
    TrainingExecutionGuard,
    TrainingJobContract,
    TrainingJobCoordinator,
    TrainingJobEvent,
    TrainingJobRecord,
    TrainingJobRecoveryAssessment,
    TrainingJobRegistry,
)
from aviy.training.experiments import ExperimentTracker
from aviy.training.losses import causal_language_model_loss, l2_regularization
from aviy.training.optimizers import build_optimizer, clip_gradients
from aviy.training.pretraining import pretrain_base_model
from aviy.training.schedules import warmup_cosine_scheduler

__all__ = [
    "AutonomousTrainingAuthority",
    "EligibilityDecision",
    "ExperimentTracker",
    "MachineTrainingAuthorization",
    "TrainingApprovalAuthority",
    "TrainingApprovalHandle",
    "TrainingApprovalScope",
    "TrainingExecutionGuard",
    "TrainingJobContract",
    "TrainingJobCoordinator",
    "TrainingJobEvent",
    "TrainingJobRecord",
    "TrainingJobRecoveryAssessment",
    "TrainingJobRegistry",
    "atomic_save_checkpoint",
    "build_optimizer",
    "causal_language_model_loss",
    "clip_gradients",
    "fingerprint_prepared_dataset",
    "l2_regularization",
    "load_checkpoint",
    "load_verified_checkpoint",
    "migrate_legacy_checkpoint",
    "pretrain_base_model",
    "resource_report",
    "save_checkpoint",
    "train_steps",
    "training_configuration_fingerprint",
    "verify_checkpoint",
    "warmup_cosine_scheduler",
    "write_training_report",
]
