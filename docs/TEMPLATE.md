[English](TEMPLATE.md) | [Chinese](TEMPLATE.zh-CN.md)

# Templates, per-turn SFT, and online sampling

SFT pins [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) at revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. We save the official tokenizer alongside chat_template.jinja and explicitly pass enable_thinking=false. Any other Router or Worker model goes through the same check at its own pinned revision.

## Pinned template behavior

| Segment | Current Qwen3.5 rendering | Assistant-target treatment |
| --- | --- | --- |
| Tool definitions | tools JSON block inside the system message | Context only, labels=-100 |
| Tool calls | tool_call / function / parameter XML | Generated assistant calls are supervised |
| Tool observations | tool_response inside user messages; consecutive replies merge | Context only, labels=-100 |
| Generation prefix | Assistant header plus empty reasoning block | Fixed prefix, labels=-100 |
| Current assistant terminator | im_end | Supervised, with trailing newline stripped |
| Historical assistants | Reasoning blocks dropped before the latest user message | Context for the current example |

One subtle quirk of this template drives our window packing: because earlier assistant turns drop their reasoning blocks once a newer user turn arrives, the rendered prefix shifts across user turns. To stay exact, SFT first builds and validates each assistant generation prefix individually, then groups only the targets that share the same user turn—verifying that every grouped target keeps its original token prefix intact. Every retained assistant output is supervised once, while earlier user turns' assistant replies serve strictly as context.

## Implemented SFT checks

For every target, training/sft_data.py checks five invariants:

- The completed text begins with that turn's generation prefix, and the tokenized prefix matches token for token.
- The supervised output includes EOS, with labels aligned position by position to input_ids.
- User turns, tool observations, assistant replies from earlier user turns, and padding all carry -100 so they never receive direct loss.
- Any target exceeding the max length is logged with full provenance and skipped whole, keeping only targets that fit cleanly.
- Entire source conversations and related task groups stay together inside one split.

The initial public subset passed official-tokenizer checks, yielding 9,327 training targets and 832 validation targets packed into 5,336 and 496 windows. The codebase also includes a reference prefix checker for contrasting stable versus shifting templates; entry points live in the [run skill](../.agents/skills/run-personal-agent-rl/SKILL.md), while SFT commands and CPU/GPU acceptance live in the [SFT workflow](../.agents/skills/run-personal-agent-rl/references/sft-h800.md).

## Online RL sampling contract

In online RL, the adapter saves each turn's actual prompt tokens, generated tokens, sampled logprobs, template parameters, and policy_version. Tool parsing leaves the raw text and tokens untouched while extracting structured tool names and arguments on the side for execution. When it is time to update, the trainer evaluates action probabilities on that exact recorded context and checks that training and sampling inputs agree.

Re-rendering structured message history from scratch is notoriously fragile—JSON number formatting, whitespace, argument key order, and reasoning prefixes can all shift the token IDs silently. Keeping per-turn prompt and response tokens catches any drift immediately. Generated tokens, tool observations, fixed hints, and stop boundaries stay tagged separately alongside sampling settings and finish reasons.

The async client feeds exact prompt IDs straight into vLLM and keeps the returned token IDs, logprobs, EOS markers, sampling settings, and frozen policy_version. Inside the Harness, raw generations are stored next to structured messages, and broken XML triggers format repair. CPU tests cover the HTTP protocol and version-change checks, and the GPU runs sampled with the same client. In short, SFT trains on teacher-forced tokens from publisher demonstrations, whereas online RL trains strictly on the tokens sampled by the active policy.
