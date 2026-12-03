"""Governed local dataset intake for Aviy."""

from aviy.data_ingestion.corpus_preparation import (
    CorpusPreparationError,
    build_signed_corpus_manifest,
    verify_signed_corpus_manifest,
)
from aviy.data_ingestion.record_rights import (
    RecordRightsError,
    assess_candidate_dataset_readiness,
    inspect_record_rights_reviews,
    read_candidate_rights_audit,
    record_candidate_rights_review,
)
from aviy.data_ingestion.service import intake_bytes, intake_file, read_history
from aviy.data_ingestion.source_registry import SourceRegistryError, SourceRegistryStore
from aviy.data_ingestion.training_manifest import (
    inspect_training_readiness,
    verify_training_manifest,
)

__all__ = [
    "CorpusPreparationError",
    "RecordRightsError",
    "SourceRegistryError",
    "SourceRegistryStore",
    "assess_candidate_dataset_readiness",
    "build_signed_corpus_manifest",
    "inspect_record_rights_reviews",
    "inspect_training_readiness",
    "intake_bytes",
    "intake_file",
    "read_candidate_rights_audit",
    "read_history",
    "record_candidate_rights_review",
    "verify_signed_corpus_manifest",
    "verify_training_manifest",
]
