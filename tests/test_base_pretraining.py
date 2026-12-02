"""Synthetic-only tests for governed Aviy Base pretraining."""

from itertools import pairwise

import pytest
import torch

from aviy.data.pipeline import DatasetRecord, PreparedDataset, prepare_dataset
from aviy.models.base_model import AviyBaseLM, BaseModelConfig
from aviy.tokenizer.bpe import ByteBPETokenizer
from aviy.training import execution as execution_module
from aviy.training.pretraining import (
    pretrain_base_model,
    pretraining_training_configuration,
)
from tests.training_approval_helpers import make_approval


def make_dataset(language: str = "en") -> PreparedDataset:
    records = [
        DatasetRecord(
            text=f"This is a synthetic English training sentence number {index}.",
            source_id="synthetic-test-fixture",
            license="public-domain",
            approved_for_training=True,
            source_uri="https://example.invalid/synthetic-pretraining",
            record_id=f"synthetic-{index}",
            language=language,
        )
        for index in range(40)
    ]
    return prepare_dataset(
        records,
        allowed_licenses=["public-domain"],
        seed=42,
    )


def make_model() -> AviyBaseLM:
    return AviyBaseLM(
        BaseModelConfig(
            vocab_size=256,
            context_length=16,
            d_model=16,
            n_layers=1,
            n_heads=2,
            d_ff=32,
            dropout=0.0,
        )
    )


def make_authorization(dataset: PreparedDataset, tmp_path, *, batch_size=2):
    model, tokenizer = make_model(), ByteBPETokenizer()
    settings = pretraining_training_configuration(
        model, tokenizer, batch_size=batch_size, learning_rate=1e-4, seed=42,
        precision="fp32", device_name="cpu", scheduler_total_steps=None,
        scheduler_warmup_steps=0, minimum_learning_rate_ratio=0.0,
    )
    from aviy.training.pretraining import _tokenizer_fingerprint
    return make_approval(tmp_path / f"approval-{batch_size}", dataset, "base_pretraining", settings,
                         _tokenizer_fingerprint(tokenizer))[0]


def test_synthetic_pretraining_updates_model_and_saves_checkpoint(tmp_path):
    dataset = make_dataset()
    model = make_model()
    tokenizer = ByteBPETokenizer()
    before = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }
    checkpoint = tmp_path / "base-pretraining.pt"

    report = pretrain_base_model(
        model,
        tokenizer,
        dataset,
        steps=2,
        batch_size=2,
        device_name="cpu",
        precision="fp32",
        checkpoint_path=checkpoint,
        authorization=make_authorization(dataset, tmp_path),
    )

    assert report["training_stage"] == "base_pretraining"
    assert report["global_step"] == 2
    assert report["random_initialization"] is True
    assert report["pretrained_weights_loaded"] is False
    assert report["capability_score_claimed"] is False
    assert checkpoint.is_file()
    assert checkpoint.with_suffix(".pt.sha256").is_file()
    assert all(torch.isfinite(torch.tensor(report["losses"])))
    assert any(
        not torch.equal(before[name], value)
        for name, value in model.state_dict().items()
    )


def test_pretraining_rejects_missing_or_wrong_stage_authorization(tmp_path):
    dataset = make_dataset()
    with pytest.raises(PermissionError):
        pretrain_base_model(
            make_model(),
            ByteBPETokenizer(),
            dataset,
            steps=1,
            device_name="cpu",
        )

    wrong_stage = make_approval(
        tmp_path, dataset, "tokenizer_training",
        {"vocabulary_size": 256, "minimum_pair_frequency": 2,
         "tokenizer_format": "aviy-byte-bpe-v1", "normalization": "NFC"},
    )[0]
    with pytest.raises(PermissionError):
        pretrain_base_model(
            make_model(),
            ByteBPETokenizer(),
            dataset,
            steps=1,
            device_name="cpu",
            authorization=wrong_stage,
        )


def test_pretraining_rejects_non_english_metadata(tmp_path):
    dataset = make_dataset(language="sw")
    with pytest.raises(ValueError, match="English metadata"):
        pretrain_base_model(
            make_model(),
            ByteBPETokenizer(),
            dataset,
            steps=1,
            device_name="cpu",
            authorization=make_authorization(dataset, tmp_path),
        )


def test_pretraining_checkpoint_resume_and_configuration_binding(tmp_path):
    dataset = make_dataset()
    tokenizer = ByteBPETokenizer()
    checkpoint = tmp_path / "resume.pt"
    authorization = make_authorization(dataset, tmp_path)

    first = pretrain_base_model(
        make_model(),
        tokenizer,
        dataset,
        steps=2,
        batch_size=2,
        device_name="cpu",
        precision="fp32",
        checkpoint_path=checkpoint,
        authorization=authorization,
    )
    resumed_model = make_model()
    resumed = pretrain_base_model(
        resumed_model,
        tokenizer,
        dataset,
        steps=1,
        batch_size=2,
        device_name="cpu",
        precision="fp32",
        checkpoint_path=checkpoint,
        resume_from_checkpoint=checkpoint,
        authorization=authorization,
    )

    assert first["global_step"] == 2
    assert resumed["resumed_from_step"] == 2
    assert resumed["global_step"] == 3

    with pytest.raises(ValueError, match="does not match"):
        pretrain_base_model(
            make_model(),
            tokenizer,
            dataset,
            steps=1,
            batch_size=3,
            device_name="cpu",
            precision="fp32",
            checkpoint_path=checkpoint,
            resume_from_checkpoint=checkpoint,
            authorization=make_authorization(dataset, tmp_path, batch_size=3),
        )



def test_document_windows_cover_all_next_token_pairs():
    from types import SimpleNamespace

    from aviy.training.pretraining import _PretrainingBatches

    tokenizer = ByteBPETokenizer()
    context = 4
    texts = ["abc", "abcdefgh", "abcdefghijklmnopqrst"]
    records = [SimpleNamespace(text=text) for text in texts]

    batches = _PretrainingBatches(
        records,
        tokenizer,
        batch_size=1,
        context_length=context,
    )

    expected_windows = sum(
        (len(tokenizer.encode(text)) - 1 + context - 1) // context
        for text in texts
    )
    assert len(batches._windows) == expected_windows

    for record_index, text in enumerate(texts):
        token_ids = tokenizer.encode(text)
        expected_pairs = list(pairwise(token_ids))
        observed_pairs = []

        for window_index, (selected_record, offset) in enumerate(
            batches._windows
        ):
            if selected_record != record_index:
                continue
            batch_index = window_index
            inputs, targets = batches[batch_index]
            valid = targets[0] != -100
            observed_pairs.extend(
                zip(
                    inputs[0][valid].tolist(),
                    targets[0][valid].tolist(),
                )
            )

        assert observed_pairs == expected_pairs


def test_document_windows_do_not_cross_document_boundaries():
    from types import SimpleNamespace

    from aviy.training.pretraining import _PretrainingBatches

    tokenizer = ByteBPETokenizer()
    records = [
        SimpleNamespace(text="aaaa"),
        SimpleNamespace(text="zzzz"),
    ]
    batches = _PretrainingBatches(
        records,
        tokenizer,
        batch_size=1,
        context_length=16,
    )

    assert len(batches) == 2
    first_inputs, first_targets = batches[0]
    second_inputs, second_targets = batches[1]

    assert first_targets[0][first_targets[0] != -100].tolist() == (
        tokenizer.encode("aaaa")[1:]
    )
    assert second_targets[0][second_targets[0] != -100].tolist() == (
        tokenizer.encode("zzzz")[1:]
    )
    assert first_inputs.shape[0] == second_inputs.shape[0] == 1


def test_document_windows_pad_targets_with_ignore_index():
    from types import SimpleNamespace

    from aviy.training.pretraining import _PretrainingBatches

    tokenizer = ByteBPETokenizer()
    records = [
        SimpleNamespace(text="abcdefgh"),
        SimpleNamespace(text="xy"),
    ]
    batches = _PretrainingBatches(
        records,
        tokenizer,
        batch_size=2,
        context_length=16,
    )

    inputs, targets = batches[0]
    assert inputs.shape == targets.shape
    assert targets[1, 1:].eq(-100).all()
    assert targets[0].ne(-100).all()


def test_document_windows_reject_empty_or_single_token_documents():
    from types import SimpleNamespace

    from aviy.training.pretraining import _PretrainingBatches

    tokenizer = ByteBPETokenizer()
    with pytest.raises(ValueError, match="empty text"):
        _PretrainingBatches(
            [SimpleNamespace(text="   ")],
            tokenizer,
            batch_size=1,
            context_length=8,
        )

def test_pretraining_rechecks_authorization_before_each_optimizer_step(
    tmp_path, monkeypatch
) -> None:
    dataset = make_dataset()
    authorization = make_authorization(dataset, tmp_path)
    model = make_model()
    checkpoint = tmp_path / "must-not-be-written.pt"
    original_verify = execution_module.require_training_authorization
    calls = 0

    def revoke_before_second_step(
        handle: object, *, expected_scope: execution_module.TrainingApprovalScope
    ) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise PermissionError("authorization revoked during execution")
        return original_verify(handle, expected_scope=expected_scope)

    monkeypatch.setattr(
        execution_module, "require_training_authorization", revoke_before_second_step
    )

    with pytest.raises(PermissionError, match="revoked during execution"):
        pretrain_base_model(
            model,
            ByteBPETokenizer(),
            dataset,
            steps=2,
            batch_size=2,
            device_name="cpu",
            precision="fp32",
            checkpoint_path=checkpoint,
            authorization=authorization,
        )

    assert calls == 2
    assert not checkpoint.exists()
    assert not checkpoint.with_suffix(".pt.sha256").exists()

