from __future__ import annotations

import hashlib
import json
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

from aviy.tokenizer.bpe import ByteBPETokenizer
from aviy.training.pretraining import _PretrainingBatches

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "corpus_pilots"
FIXTURE_PATH = FIXTURE_DIR / "the_verdict.txt"
METADATA_PATH = FIXTURE_DIR / "the_verdict.metadata.json"

EXPECTED_SOURCE_SHA256 = (
    "2ec50966e77f225e67eb0a1f4c52413f9759cdb6b24314a6ae3497f4b58f163a"
)
EXPECTED_FIXTURE_SHA256 = (
    "f6c2dd85dffabdf60cf63c13614acd436ae2086dbc14510dac99759f129b65b2"
)


def load_fixture() -> tuple[str, dict[str, object]]:
    raw = FIXTURE_PATH.read_bytes()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    text = raw.decode("utf-8")
    return text, metadata


def test_verdict_fixture_is_byte_identical_and_test_only() -> None:
    raw = FIXTURE_PATH.read_bytes()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    digest = hashlib.sha256(raw).hexdigest()

    assert digest == EXPECTED_FIXTURE_SHA256
    assert metadata["fixture_sha256"] == digest
    assert metadata["source_sha256"] == EXPECTED_SOURCE_SHA256
    assert metadata["source_byte_count"] == 20479
    assert metadata["fixture_byte_count"] == len(raw)
    assert metadata["test_only"] is True
    assert metadata["production_eligible"] is False
    assert metadata["tokenizer_training_authorized"] is False
    assert metadata["base_pretraining_authorized"] is False
    assert metadata["instruction_tuning_authorized"] is False
    assert metadata["training_authorized"] is False
    assert metadata["training_performed"] is False
    assert metadata["source_revision"] == (
        "f03d8e8feab1afdd9ac303e3e5c4a9d0dd6397ee"
    )


def test_verdict_fixture_loads_as_utf8_text() -> None:
    text, _ = load_fixture()

    assert len(text) > 10_000
    assert text.startswith("I HAD always thought Jack Gisburn")
    assert text.endswith("\n")
    assert "\ufffd" not in text


def test_verdict_fixture_tokenizes_and_round_trips_without_training() -> None:
    text, _ = load_fixture()
    tokenizer = ByteBPETokenizer()

    normalized = tokenizer.normalize(text)
    token_ids = tokenizer.encode(text)

    assert token_ids
    assert all(0 <= token_id < tokenizer.vocabulary_size for token_id in token_ids)
    assert tokenizer.decode(token_ids) == normalized


def test_verdict_fixture_prepares_document_windows_without_training() -> None:
    text, _ = load_fixture()
    tokenizer = ByteBPETokenizer()
    context_length = 128

    records = [SimpleNamespace(text=text)]
    batches = _PretrainingBatches(
        records,
        tokenizer,
        batch_size=2,
        context_length=context_length,
    )

    token_ids = tokenizer.encode(text)
    expected_pairs = list(pairwise(token_ids))
    observed_pairs: list[tuple[int, int]] = []

    for batch_index in range(len(batches)):
        inputs, targets = batches[batch_index]
        assert inputs.shape == targets.shape

        for row in range(inputs.shape[0]):
            valid = targets[row] != -100
            observed_pairs.extend(
                zip(
                    inputs[row][valid].tolist(),
                    targets[row][valid].tolist(),
                )
            )

    assert observed_pairs == expected_pairs
    assert len(batches) > 1
