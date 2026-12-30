import json
from hashlib import sha256


def write_tiny_training_files(tmp_path, train_rows=None):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from pa_rl.training.sft_data import tokenizer_fingerprint

    base, dataset = tmp_path / "base", tmp_path / "tokens"
    dataset.mkdir()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(
                {"[UNK]": 0, **{f"t{i}": i for i in range(1, 16)}}, unk_token="[UNK]"
            )
        ),
        unk_token="[UNK]",
        pad_token="t1",
        eos_token="t9",
    )
    tokenizer.save_pretrained(dataset / "tokenizer")
    tokenizer.save_pretrained(base)
    torch.manual_seed(42)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            attention_dropout=0.0,
            eos_token_id=9,
            pad_token_id=1,
        )
    ).save_pretrained(base)
    config = {
        "model": {"name": str(base), "revision": None},
        "test_fixture": True,
        "device": "cpu",
        "dtype": "float32",
        "attention_implementation": "eager",
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "epochs": 5,
        "eval_samples": 1,
        "save_steps": 10,
        "eval_steps": 2,
        "learning_rate": 0.02,
        "max_grad_norm": 1.0,
        "weight_decay": 0.0,
        "warmup_ratio": 0.67,
        "max_length": 16,
        "template_kwargs": {},
        "gradient_checkpointing": False,
        "lora": {
            "r": 2,
            "lora_alpha": 4,
            "lora_dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
        },
    }
    manifest = {
        "format": "assistant_target_tokens_v1",
        "max_length": 16,
        "eos_token_id": 9,
        "pad_token_id": 1,
        "files": {},
        "model": config["model"],
        "template_kwargs": {},
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
    }
    default = [{"input_ids": [1, 2, 3, 9], "labels": [-100, -100, 3, 9]}]
    for split, examples in (
        ("train", train_rows or default * 3),
        ("validation", default),
    ):
        rows = [
            {"id": f"{split}-{i}", "group_id": split, **example}
            for i, example in enumerate(examples)
        ]
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (dataset / f"{split}.jsonl").write_bytes(raw)
        manifest["files"][f"{split}.jsonl"] = sha256(raw).hexdigest()
    (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return config, dataset
