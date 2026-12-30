from __future__ import annotations

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from ..harness.tokenizer import load_tokenizer
from .settings import with_sft_defaults
from .sft import load_sft_splits, run_training
from .sft_data import source_selection
from .token_cache import TokenCacheDataset


def select_acceptance_examples(rows, tokenizer):
    lengths = (
        [r["length"] for r in rows.records]
        if isinstance(rows, TokenCacheDataset)
        else [len(r["input_ids"]) for r in rows]
    )
    order = sorted(range(len(rows)), key=lengths.__getitem__)
    call = None
    for i in order:
        row = rows[i]
        target = tokenizer.decode([int(x) for x in row["labels"] if x != -100])
        if "<tool_call>" in target:
            call = row
            break
    if call is None:
        raise ValueError("CPU acceptance requires a supervised tool-call example")
    for i in order:
        row = rows[i]
        prompt = tokenizer.decode(row["input_ids"][: row["prompt_tokens"]])
        if row["id"] != call["id"] and "<tool_response>" in prompt:
            return [call, row]
    raise ValueError(
        "CPU acceptance requires a distinct example with a tool observation in its prompt"
    )


def run_cpu_acceptance(config: dict, dataset: Path, output: Path) -> dict:
    import torch
    from transformers import (
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        set_seed,
    )

    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    set_seed(42)
    source = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(dataset / "tokenizer", trust_remote_code=False)
    fixture = output / "fixture"
    fixture.mkdir(parents=True)
    tiny_model = {"name": str((output / "tiny-base").resolve()), "revision": None}
    smoke = deepcopy(config)
    smoke.update(train_source_limits={}, validation_source_limits={})
    report = deepcopy(source)
    report["model"] = tiny_model
    report["source_selection"] = source_selection(with_sft_defaults(smoke))
    report["files"] = {}
    selected = {}
    source_rows = load_sft_splits(dataset, source)
    for split in ("train", "validation"):
        rows = select_acceptance_examples(source_rows[split], tokenizer)
        rows = [
            {
                **r,
                "input_ids": list(map(int, r["input_ids"])),
                "labels": list(map(int, r["labels"])),
            }
            for r in rows
        ]
        path = fixture / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        report["files"][path.name] = sha256(path.read_bytes()).hexdigest()
        report["splits"][split] = {"targets": len(rows)}
        selected[split] = [
            {
                "id": r["id"],
                "input_tokens": len(r["input_ids"]),
                "target_tokens": r["target_tokens"],
            }
            for r in rows
        ]
    tokenizer.save_pretrained(fixture / "tokenizer")
    report["format"] = "assistant_target_tokens_v1"
    (fixture / "manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    tiny = Qwen3_5Config(
        text_config={
            "vocab_size": len(tokenizer),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 16384,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [1, 1, 0],
                "mrope_interleaved": True,
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        tie_word_embeddings=True,
    )
    model = Qwen3_5ForConditionalGeneration(tiny)
    model.save_pretrained(output / "tiny-base")
    del model
    smoke.update(
        {
            "test_fixture": True,
            "expected_world_size": 1,
            "model": tiny_model,
            "device": "cpu",
            "dtype": "float32",
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "gradient_checkpointing": True,
            "epochs": 1,
            "eval_samples": 2,
            "save_steps": 2,
            "data_workers": 0,
        }
    )
    smoke["lora"].update({"r": 2, "lora_alpha": 4, "lora_dropout": 0.0})
    (output / "config.json").write_text(
        json.dumps(smoke, indent=2) + "\n", encoding="utf-8"
    )
    result = run_training(smoke, fixture, output / "run", max_steps=2)
    result["selected_public_examples"] = selected
    result["scope"] = (
        "tiny random Qwen3.5; official tokenizer; public examples; CPU LoRA update/reload"
    )
    (output / "acceptance.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate CPU LoRA updates and reloads with public examples."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            run_cpu_acceptance(
                json.loads(args.config.read_text(encoding="utf-8-sig")),
                args.dataset,
                args.output,
            ),
            indent=2,
        )
    )
