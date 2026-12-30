import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from pa_rl.training.sft import masked_causal_loss_sum, model_loss_sum
from pa_rl.training.sft_data import AlignmentError, assistant_targets, collate_targets


def test_verified_split_preserves_unicode_separators(tmp_path):
    import json
    from hashlib import sha256

    from pa_rl.training.sft_data import read_verified_split

    row = {"text": "\u0085\u2028\u2029"}
    raw = (json.dumps(row, ensure_ascii=False) + "\r\n").encode()
    (tmp_path / "train.jsonl").write_bytes(raw)
    manifest = {"files": {"train.jsonl": sha256(raw).hexdigest()}}
    assert read_verified_split(tmp_path, "train", manifest) == [row]


def test_source_selection_is_checked_for_tokenized_and_cached_inputs(
    tiny_training_files, tmp_path
):
    import json

    from pa_rl.training.settings import sft_settings
    from pa_rl.training.sft import read_dataset_contract
    from pa_rl.training.sft_data import source_selection
    from pa_rl.training.token_cache import build_cache

    config, dataset = tiny_training_files
    settings = sft_settings({**config, "train_source_limits": {"source": 2}})
    path = dataset / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["source_selection"] = source_selection(settings)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    cache = tmp_path / "cache"
    build_cache(dataset, cache)
    for root in (dataset, cache):
        read_dataset_contract(settings, root)
        with pytest.raises(ValueError, match="source selection"):
            read_dataset_contract(
                {**settings, "train_source_limits": {"source": 1}}, root
            )


def test_cpu_acceptance_requires_both_tool_coverage_examples():
    from types import SimpleNamespace

    from pa_rl.training.acceptance import select_acceptance_examples

    tokenizer = SimpleNamespace(decode=lambda ids: "".join(chr(int(i)) for i in ids))

    def sample(name, prompt, target):
        return {
            "id": name,
            "input_ids": list(map(ord, prompt + target)),
            "prompt_tokens": len(prompt),
            "labels": [-100] * len(prompt) + list(map(ord, target)),
        }

    call = sample("call", "question", "<tool_call>read</tool_call>")
    observed = sample("observed", "<tool_response>result</tool_response>", "answer")
    ordinary = sample("ordinary", "question", "answer")
    assert select_acceptance_examples([ordinary, observed, call], tokenizer) == [
        call,
        observed,
    ]
    with pytest.raises(ValueError, match="tool-call example"):
        select_acceptance_examples([ordinary, observed], tokenizer)
    with pytest.raises(ValueError, match="distinct example"):
        select_acceptance_examples([ordinary, call], tokenizer)


def test_legacy_source_limits_use_conversations_per_source(tmp_path):
    import json

    from pa_rl.training.sft import verify_source_selection

    rows = [
        {"source": "a", "conversation_id": "x"},
        {"source": "b", "conversation_id": "y"},
    ]
    manifest = {
        "format": "assistant_target_cache_v1",
        "splits": {"train": {"selected_conversations": 2}},
    }
    settings = {"train_source_limits": {"a": 1, "b": 1}, "validation_source_limits": {}}
    (tmp_path / "train.index.json").write_text(
        json.dumps(rows + rows), encoding="utf-8"
    )
    verify_source_selection(settings, manifest, tmp_path)
    with pytest.raises(ValueError, match="source selection"):
        verify_source_selection(
            {**settings, "train_source_limits": {"a": 2, "b": 0}}, manifest, tmp_path
        )


class TokenizerFixture:
    eos_token = "!"
    eos_token_id = ord("!")

    def apply_chat_template(self, messages, add_generation_prompt, **kwargs):
        text = "".join(f"<{m['role']}>{m['content']}!" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def encode(self, text, **kwargs):
        return list(map(ord, text))


def test_target_mask_includes_eos_and_keeps_history_context():
    row = {
        "id": "demo",
        "source": {"dataset": "fixture"},
        "tools": [],
        "group_id": "g",
        "messages": [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "call"},
            {"role": "tool", "content": "result"},
            {"role": "assistant", "content": "answer"},
        ],
    }
    examples = list(assistant_targets(row, TokenizerFixture(), 1000, {}))
    assert len(examples) == 2 and all(reason is None for _, reason in examples)
    sample = examples[-1][0]
    assert "".join(chr(x) for x in sample["labels"] if x != -100) == "answer!"
    assert "result" in "".join(map(chr, sample["input_ids"]))
    assert all(
        reason == "over_length"
        for _, reason in assistant_targets(row, TokenizerFixture(), 2, {})
    )


def test_user_turn_grouping_preserves_causal_loss_and_all_assistant_targets():
    from transformers import LlamaConfig, LlamaForCausalLM

    from pa_rl.training.sft_data import user_turn_targets

    row = {
        "id": "demo",
        "source": {"dataset": "fixture"},
        "tools": [],
        "group_id": "g",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "call"},
            {"role": "tool", "content": "result"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": "reply"},
        ],
    }
    separate = [
        sample
        for sample, reason in assistant_targets(row, TokenizerFixture(), 1000, {})
        if not reason
    ]
    grouped = [
        sample
        for sample, reason in user_turn_targets(row, TokenizerFixture(), 1000, {})
        if not reason
    ]
    assert len(separate) == 3 and len(grouped) == 2
    assert sum(s["target_tokens"] for s in separate) == sum(
        s["target_tokens"] for s in grouped
    )
    assert sum(len(s["input_ids"]) for s in grouped) < sum(
        len(s["input_ids"]) for s in separate
    )
    for sample in grouped:
        for span in sample["assistant_spans"]:
            original = next(s for s in separate if s["id"] == span["assistant_id"])
            assert sample["input_ids"][: span["end"]] == original["input_ids"]
    torch.manual_seed(3)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            attention_dropout=0.0,
        )
    ).eval()

    def loss(samples):
        return sum(
            model_loss_sum(model, collate_targets([sample], 0))[0] for sample in samples
        )

    torch.testing.assert_close(loss(separate), loss(grouped), atol=1e-5, rtol=1e-5)
    loss(separate).backward()
    grads = {
        name: parameter.grad.clone() for name, parameter in model.named_parameters()
    }
    model.zero_grad()
    loss(grouped).backward()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(grads[name], parameter.grad, atol=1e-5, rtol=1e-4)


def test_unstable_generation_prefix_is_rejected():
    class Broken(TokenizerFixture):
        def apply_chat_template(self, messages, add_generation_prompt, **kwargs):
            return super().apply_chat_template(
                messages, add_generation_prompt, **kwargs
            ) + ("broken" if add_generation_prompt else "")

    row = {
        "id": "demo",
        "source": {"dataset": "fixture"},
        "tools": [],
        "group_id": "g",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ],
    }
    with pytest.raises(AlignmentError):
        list(assistant_targets(row, Broken(), 1000, {}))


def test_padding_mask_handles_pad_id_equal_to_eos():
    batch = collate_targets(
        [
            {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            {"input_ids": [1, 3], "labels": [-100, 3]},
        ],
        3,
    )
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch["labels"].tolist() == [[-100, 2, 3], [-100, 3, -100]]


def test_causal_mask_gradient_and_empty_target():
    logits = torch.randn(1, 5, 8, requires_grad=True)
    labels = torch.tensor([[-100, -100, 4, -100, 7]])
    loss, count = masked_causal_loss_sum(logits, labels)
    (loss / count).backward()
    assert count.item() == 2
    assert logits.grad[0, [0, 2, 4]].abs().sum().item() == 0
    assert logits.grad[0, [1, 3]].abs().sum().item() > 0
    with pytest.raises(ValueError, match="No supervised"):
        masked_causal_loss_sum(logits, torch.full_like(labels, -100))


def test_selected_logits_and_token_weighted_accumulation_match_full_batch():
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(3)
    model = get_peft_model(
        LlamaForCausalLM(
            LlamaConfig(
                vocab_size=16,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                attention_dropout=0.0,
            )
        ),
        LoraConfig(
            task_type="CAUSAL_LM",
            r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
        ),
    )
    model.eval()
    rows = [
        {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
        {"input_ids": [1, 5, 6], "labels": [-100, -100, 6]},
    ]
    batch = collate_targets(rows, 0)
    full = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    ).logits
    reference, count = masked_causal_loss_sum(full, batch["labels"])
    selected, selected_count = model_loss_sum(model, batch)
    torch.testing.assert_close(reference, selected)
    assert count == selected_count == 3
    (selected / count).backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    model.zero_grad()
    for row in rows:
        numerator, _ = model_loss_sum(model, collate_targets([row], 0))
        (numerator / 3).backward()
    for n, p in model.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(grads[n], p.grad, atol=1e-6, rtol=1e-4)
        else:
            assert p.grad is None


@pytest.mark.slow
def test_sft_step_cap_stops_epoch_iteration_and_preserves_schedule(
    tiny_training_files, tmp_path, monkeypatch
):
    import json

    from pa_rl.training import sft

    epochs = []
    original = sft.LengthBucketSampler

    class ObservedSampler(original):
        def __iter__(self):
            epochs.append(self.epoch)
            return super().__iter__()

    monkeypatch.setattr(sft, "LengthBucketSampler", ObservedSampler)
    config, dataset = tiny_training_files
    config["data_workers"] = 1
    result = sft.run_training(config, dataset, tmp_path / "run", max_steps=3)
    assert result["steps"] == 3 and epochs == [0, 1]
    metrics = [
        json.loads(line)
        for line in (tmp_path / "run/metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [m["epoch"] for m in metrics] == [0, 0, 1]
    assert [m["next_learning_rate"] for m in metrics] == pytest.approx(
        [0.02, 0.02, 0.0]
    )
    assert (
        result["frozen_parameters_unchanged"]
        and result["checkpoint_reload_max_abs_diff"] == 0
    )


def test_periodic_validation_uses_existing_ce_metric(tiny_training_files, tmp_path):
    import json

    from pa_rl.training.sft import run_training

    config, dataset = tiny_training_files
    run_training(config, dataset, tmp_path / "run", max_steps=3)
    metrics = [
        json.loads(line)
        for line in (tmp_path / "run/metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [m["step"] for m in metrics if "validation_ce" in m] == [2]
    assert metrics[1]["validation_ce"] > 0
    from safetensors.torch import load_file

    run_training(
        {**config, "eval_steps": 0}, dataset, tmp_path / "control", max_steps=3
    )
    actual = load_file(tmp_path / "run/adapter/adapter_model.safetensors")
    control = load_file(tmp_path / "control/adapter/adapter_model.safetensors")
    assert all(torch.equal(actual[key], control[key]) for key in actual)


@pytest.mark.parametrize("value", [True, 2.5, -1])
def test_token_json_rejects_lossy_integer_casts(tiny_training_files, value):
    import json
    from hashlib import sha256

    from pa_rl.training.sft import load_sft_splits

    _, dataset = tiny_training_files
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    path = dataset / "train.jsonl"
    row = {
        "id": "bad",
        "group_id": "train",
        "input_ids": [1, value, 9],
        "labels": [-100, value, 9],
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    manifest["files"][path.name] = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Token ID|integer"):
        load_sft_splits(dataset, manifest)


def test_tokenization_rejects_failed_source_before_reading(tmp_path):
    from pa_rl.training.sft_data import tokenize_dataset

    (tmp_path / "FAILED").write_text("incomplete", encoding="utf-8")
    with pytest.raises(ValueError, match="completed"):
        tokenize_dataset(
            {"max_length": 10}, tmp_path, tmp_path / "out", TokenizerFixture()
        )


def test_export_records_absolute_tokenizer_path(
    tiny_training_files, tmp_path, monkeypatch
):
    import json
    import os
    from pathlib import Path

    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    from pa_rl.runtime.vllm_server import read_export_manifest
    from pa_rl.training.export import export_adapter
    from pa_rl.training.lora import load_base_model

    config, dataset = tiny_training_files
    adapter = tmp_path / "adapter"
    model = get_peft_model(
        load_base_model(config["model"], torch.float32, "eager"),
        LoraConfig(task_type="CAUSAL_LM", **config["lora"]),
    )
    model.save_pretrained(adapter)
    AutoTokenizer.from_pretrained(
        dataset / "tokenizer", local_files_only=True
    ).save_pretrained(adapter)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRITON_F32_DEFAULT", "tf32")
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    try:
        report = export_adapter(config, adapter, Path("export"))
        strict = (
            not torch.backends.cuda.matmul.allow_tf32
            and not torch.backends.cudnn.allow_tf32
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = (
            previous
        )
    client = json.loads(Path("export/client.json").read_text(encoding="utf-8"))
    assert Path(client["tokenizer"]["name"]).is_absolute()
    assert (
        read_export_manifest(Path("export"))["policy_version"]
        == report["policy_version"]
    )
    assert report["merge_probe_max_abs_diff"] <= report["merge_probe_tolerance"]
    assert report["merge_probe_float32_precision"] == "ieee"
    assert strict and os.environ["TRITON_F32_DEFAULT"] == "ieee"


def test_failed_export_is_marked_unusable(tiny_training_files, tmp_path, monkeypatch):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    from pa_rl.runtime.vllm_server import read_export_manifest
    from pa_rl.training.export import export_adapter
    from pa_rl.training.lora import load_base_model

    config, dataset = tiny_training_files
    adapter, output = tmp_path / "adapter", tmp_path / "export"
    model = get_peft_model(
        load_base_model(config["model"], torch.float32, "eager"),
        LoraConfig(task_type="CAUSAL_LM", **config["lora"]),
    )
    model.save_pretrained(adapter)
    tokenizer = AutoTokenizer.from_pretrained(
        dataset / "tokenizer", local_files_only=True
    )
    tokenizer.save_pretrained(adapter)

    def fail_save(*args, **kwargs):
        raise OSError("fixture interrupted save")

    monkeypatch.setattr(tokenizer, "save_pretrained", fail_save)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    with pytest.raises(OSError, match="interrupted"):
        export_adapter(config, adapter, output)
    assert (output / "FAILED").exists()
    with pytest.raises(ValueError, match="Incomplete"):
        read_export_manifest(output)


RESUME_ROWS = [
    {"input_ids": [1, 2, 3, 9], "labels": [-100, -100, 3, 9]},
    {"input_ids": [1, 4, 5, 6, 7, 9], "labels": [-100, -100, 5, 6, 7, 9]},
    {"input_ids": [1, 2, 8, 3, 9], "labels": [-100, -100, -100, 3, 9]},
    {
        "input_ids": [1, 10, 11, 12, 13, 14, 9],
        "labels": [-100, 10, 11, -100, 13, 14, 9],
    },
    {"input_ids": [1, 5, 9], "labels": [-100, 5, 9]},
]
RESUME_TIMING = (
    "elapsed_seconds",
    "train_wall_seconds",
    "input_tokens_per_second",
    "supervised_tokens_per_second",
)


@pytest.fixture
def resumable_run(tmp_path):
    from pa_rl.training.sft import run_training
    from support import write_tiny_training_files

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    config, dataset = write_tiny_training_files(tmp_path, RESUME_ROWS)
    config.update(
        micro_batch_size=2,
        gradient_accumulation_steps=2,
        epochs=3,
        eval_steps=1,
        save_steps=1,
        length_bucket_size=2,
        warmup_ratio=0.25,
        weight_decay=0.01,
        lora={**config["lora"], "lora_dropout": 0.1},
    )
    result = run_training(config, dataset, tmp_path / "full")
    yield config, dataset, tmp_path, result
    torch.set_num_threads(previous_threads)


def read_run(path):
    import json

    from safetensors.torch import load_file

    return (
        load_file(path / "adapter/adapter_model.safetensors"),
        [
            json.loads(line)
            for line in (path / "metrics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ],
        json.loads((path / "run_manifest.json").read_text(encoding="utf-8")),
    )


def test_resume_reproduces_uninterrupted_training_within_and_across_epochs(
    resumable_run,
):
    from pa_rl.training.sft import run_training

    config, dataset, root, full = resumable_run
    expected, reference, manifest = read_run(root / "full")
    assert full["steps"] == 6 and [m["epoch"] for m in reference] == [0, 0, 1, 1, 2, 2]
    assert manifest["resumed_from"] is None
    for step in (1, 2, 5):
        output = root / f"resumed-{step}"
        checkpoint = root / f"full/checkpoint-{step:06d}"
        result = run_training(config, dataset, output, resume_from=checkpoint)
        observed, metrics, manifest = read_run(output)
        assert all(torch.equal(expected[key], observed[key]) for key in expected)
        assert metrics == reference[step:]
        assert manifest["resumed_from"] == {"checkpoint": checkpoint.name, "step": step}
        assert {k: v for k, v in result.items() if k not in RESUME_TIMING} == {
            k: v for k, v in full.items() if k not in RESUME_TIMING
        }


def test_resume_accepts_neutral_settings_and_rejects_changed_training(resumable_run):
    from pa_rl.training.sft import run_training

    config, dataset, root, _ = resumable_run
    expected = read_run(root / "full")[0]
    checkpoint = root / "full/checkpoint-000003"
    run_training(
        {**config, "eval_steps": 0, "save_steps": 10},
        dataset,
        root / "neutral",
        resume_from=checkpoint,
    )
    observed = read_run(root / "neutral")[0]
    assert all(torch.equal(expected[key], observed[key]) for key in expected)
    with pytest.raises(ValueError, match=r"config\.learning_rate"):
        run_training(
            {**config, "learning_rate": 0.01},
            dataset,
            root / "changed-rate",
            resume_from=checkpoint,
        )
    with pytest.raises(ValueError, match="'steps'"):
        run_training(
            config, dataset, root / "changed-steps", max_steps=5, resume_from=checkpoint
        )
    with pytest.raises(ValueError, match="saved checkpoint directory"):
        run_training(config, dataset, root / "missing", resume_from=root / "absent")
    (checkpoint / "training_state.pt").unlink()
    with pytest.raises(ValueError, match="complete resume state"):
        run_training(config, dataset, root / "incomplete", resume_from=checkpoint)
    assert not any(
        (root / name).exists()
        for name in ("changed-rate", "changed-steps", "missing", "incomplete")
    )


def test_training_rejects_a_dataset_without_the_configured_benchmark_exclusion(
    tiny_training_files, tmp_path
):
    from pa_rl.training.sft import run_training

    config, dataset = tiny_training_files
    config["benchmark_exclusion"] = {
        "report": "unused.json",
        "benchmark_splits": ["test"],
        "level": "write_exact",
    }
    with pytest.raises(ValueError, match="Benchmark exclusion differs"):
        run_training(config, dataset, tmp_path / "run")
    assert not (tmp_path / "run").exists()
