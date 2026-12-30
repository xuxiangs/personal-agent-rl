import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from pa_rl.training.distributed import (
    RankBatchSampler,
    TrainingContext,
    ZeroLossPadding,
)
from pa_rl.training.sft import model_loss_sum
from pa_rl.training.sft_data import collate_targets
from pa_rl.training.token_cache import LengthBucketSampler


def _gradient_worker(rank, directory):
    import torch.distributed as dist
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=(Path(directory) / "store").as_uri(),
        rank=rank,
        world_size=2,
    )
    try:
        torch.manual_seed(42)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=16,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                attention_dropout=0.0,
            )
        ).eval()
        rows = [
            {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            {"input_ids": [1, 4, 5, 6], "labels": [-100, -100, -100, 6]},
            {"input_ids": [1, 7, 8, 9], "labels": [-100, 7, 8, 9]},
            {"input_ids": [1, 3, 2], "labels": [-100, -100, 2]},
        ]
        numerator, count = model_loss_sum(model, collate_targets(rows, 0))
        (numerator / count).backward()
        expected = {name: p.grad.clone() for name, p in model.named_parameters()}
        model.zero_grad()
        context = TrainingContext("cpu")
        wrapped = context.wrap(model)
        batches = [collate_targets([row], 0) for row in rows[rank::2]]
        tokens = context.reduce([sum(b["num_target_tokens"] for b in batches)])[0]
        for i, batch in enumerate(batches):
            with context.sync_context(wrapped, i == len(batches) - 1):
                numerator, _ = model_loss_sum(wrapped, batch)
                (numerator * context.world_size / tokens).backward()
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(
                expected[name], parameter.grad, atol=1e-6, rtol=1e-4
            )
        model.zero_grad()
        numerator, count = model_loss_sum(model, collate_targets(rows[:3], 0))
        (numerator / count).backward()
        expected = {name: p.grad.clone() for name, p in model.named_parameters()}
        model.zero_grad()
        padded = ZeroLossPadding(rows)
        batches = [
            collate_targets([padded[i] for i in batch], 0)
            for batch in RankBatchSampler([[0, 1], [2]], rank, 2)
        ]
        assert [b["num_target_tokens"] for b in batches] == (
            [2, 3] if rank == 0 else [1, 0]
        )
        tokens = context.reduce([sum(b["num_target_tokens"] for b in batches)])[0]
        assert tokens == count.item() == 6
        for i, batch in enumerate(batches):
            with context.sync_context(wrapped, i == len(batches) - 1):
                numerator, _ = model_loss_sum(wrapped, batch)
                (numerator * context.world_size / tokens).backward()
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(
                expected[name], parameter.grad, atol=1e-6, rtol=1e-4
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
def test_real_two_process_gradients_match_global_token_loss_with_and_without_tail_padding(
    tmp_path,
):
    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_gloo_available()
    ):
        pytest.skip("Gloo is required for the distributed CPU acceptance")
    torch.multiprocessing.spawn(
        _gradient_worker, args=(str(tmp_path),), nprocs=2, join=True
    )


def test_rank_sampler_has_equal_steps_and_pads_the_tail_with_zero_loss_rows():
    sampler = LengthBucketSampler(
        list(range(1, 20)), batch_size=8, seed=42, bucket_size=16
    )
    ranks = [list(RankBatchSampler(sampler, rank, 4)) for rank in range(4)]
    assert all(len(batches) == 3 for batches in ranks)
    assert all(
        len({len(ranks[rank][step]) for rank in range(4)}) == 1 for step in range(3)
    )
    indices = [i for batches in ranks for batch in batches for i in batch]
    assert sorted(i for i in indices if i >= 0) == list(range(19))
    padding = [i for i in indices if i < 0]
    assert len(padding) == 1 and 0 <= ~padding[0] < 19
    assert [list(RankBatchSampler([[5]], rank, 3)) for rank in range(3)] == [
        [[5]],
        [[~5]],
        [[~5]],
    ]


def test_zero_loss_rows_keep_their_inputs_and_supervise_nothing():
    rows = ZeroLossPadding(
        [
            {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            {"input_ids": [1, 4], "labels": [-100, 4]},
        ]
    )
    assert len(rows) == 2 and rows[1] == {"input_ids": [1, 4], "labels": [-100, 4]}
    batch = collate_targets([rows[0], rows[~1]], 0)
    assert batch["input_ids"].tolist() == [[1, 2, 3], [1, 4, 0]]
    assert batch["labels"].tolist() == [[-100, 2, 3], [-100, -100, -100]]
    assert batch["num_target_tokens"] == 2 and batch["num_input_tokens"] == 5
    empty = collate_targets([rows[~0]], 0)
    assert empty["num_target_tokens"] == 0 and empty["logit_positions"].numel() == 0
    with pytest.raises(ValueError, match="empty supervised target"):
        collate_targets([{"input_ids": [1, 2], "labels": [-100, -100]}], 0)
    with pytest.raises(ValueError, match="empty supervised target"):
        collate_targets([{"input_ids": [1, 2], "labels": [-100], "zero_loss": True}], 0)


@pytest.mark.slow
def test_two_process_training_matches_single_process_on_a_non_divisible_tail(tmp_path):
    import json
    from copy import deepcopy

    from safetensors.torch import load_file

    from pa_rl.training.distributed_acceptance import _worker
    from pa_rl.training.sft import run_training
    from support import write_tiny_training_files

    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_gloo_available()
    ):
        pytest.skip("Gloo is required for the distributed CPU acceptance")
    threads = torch.get_num_threads()
    config, dataset = write_tiny_training_files(
        tmp_path,
        [
            {"input_ids": [1, 2, 3, 9], "labels": [-100, -100, 3, 9]},
            {"input_ids": [1, 4, 5, 6, 7, 9], "labels": [-100, 4, 5, 6, 7, 9]},
            {"input_ids": [1, 8, 9], "labels": [-100, -100, 9]},
        ],
    )
    config.update(
        epochs=2, gradient_accumulation_steps=1, eval_steps=0, warmup_ratio=0.0
    )
    single, distributed = deepcopy(config), deepcopy(config)
    single.update(micro_batch_size=4, expected_world_size=1)
    distributed.update(micro_batch_size=2, expected_world_size=2)
    try:
        torch.set_num_threads(2)
        baseline = run_training(single, dataset, tmp_path / "single", max_steps=2)
        torch.multiprocessing.spawn(
            _worker,
            args=(
                distributed,
                str(dataset),
                str(tmp_path / "distributed"),
                str(tmp_path / "process-store"),
            ),
            nprocs=2,
            join=True,
        )
    finally:
        torch.set_num_threads(threads)
    result = json.loads(
        (tmp_path / "distributed/result.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (tmp_path / "distributed/run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["zero_loss_tail_windows_per_epoch"] == 1
    assert baseline["steps"] == result["steps"] == 2
    assert baseline["supervised_tokens"] == result["supervised_tokens"] == 16
    expected = load_file(tmp_path / "single/adapter/adapter_model.safetensors")
    observed = load_file(tmp_path / "distributed/adapter/adapter_model.safetensors")
    assert expected.keys() == observed.keys()
    for name in expected:
        torch.testing.assert_close(expected[name], observed[name], atol=1e-5, rtol=1e-4)


@pytest.mark.slow
def test_two_process_resume_matches_uninterrupted_two_process_training(tmp_path):
    import json

    from safetensors.torch import load_file

    from pa_rl.training.distributed_acceptance import _worker
    from support import write_tiny_training_files

    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_gloo_available()
    ):
        pytest.skip("Gloo is required for the distributed CPU acceptance")
    config, dataset = write_tiny_training_files(
        tmp_path,
        [
            {"input_ids": [1, 2, 3, 9], "labels": [-100, -100, 3, 9]},
            {"input_ids": [1, 4, 5, 6, 7, 9], "labels": [-100, 4, 5, 6, 7, 9]},
            {"input_ids": [1, 8, 9], "labels": [-100, -100, 9]},
        ],
    )
    config.update(
        epochs=4,
        micro_batch_size=1,
        gradient_accumulation_steps=1,
        eval_steps=0,
        save_steps=1,
        warmup_ratio=0.0,
        expected_world_size=2,
        lora={**config["lora"], "lora_dropout": 0.1},
    )
    checkpoint = tmp_path / "full/checkpoint-000003"
    torch.multiprocessing.spawn(
        _worker,
        args=(
            config,
            str(dataset),
            str(tmp_path / "full"),
            str(tmp_path / "process-store"),
            8,
            3,
        ),
        nprocs=2,
        join=True,
    )
    assert {path.name for path in checkpoint.glob("*.pt")} == {
        "rank-000.pt",
        "rank-001.pt",
        "training_state.pt",
    }
    expected = load_file(tmp_path / "full/adapter/adapter_model.safetensors")
    observed = load_file(tmp_path / "full-resumed/adapter/adapter_model.safetensors")
    assert expected.keys() == observed.keys()
    assert all(torch.equal(expected[name], observed[name]) for name in expected)
    full, resumed = (
        [
            json.loads(line)
            for line in (tmp_path / name / "metrics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        for name in ("full", "full-resumed")
    )
    assert len(full) == 8 and resumed == full[3:]
