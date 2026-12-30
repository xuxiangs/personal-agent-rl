[English](ARCHITECTURE.md) | [Chinese](ARCHITECTURE.zh-CN.md)

# System architecture and data contracts

This project trains a small Router model for a personal assistant. For each request, the Router looks through the user's email, calendar, orders, and memory with tools, then decides whether to ignore the request, handle it itself, or escalate it to a more capable Worker model. The Worker stays fixed within an experiment; only the Router learns. This document explains how the code is divided into modules, how data and trajectories move between them, and which contracts verification, rewards, and metrics rely on.

## Overall flow

Formal training starts from published datasets. data/sft.py converts the public conversations and splits them by group, training/sft_data.py renders each assistant target with the official chat template and builds its loss mask, and the SFT runner trains a LoRA adapter on the cached tokens. training/export.py then merges and exports the model, and the exported files determine its policy_version.

On the sampling side, vLLM serves that export. run_async runs many tasks concurrently, records the tokens and logprobs actually sampled in every turn, computes rewards and group advantages, and writes training samples. training/grpo.py updates the adapter only from turns sampled by that exact policy_version, and the next export receives a new version. Evaluation runs the same episodes on fixed data and computes metrics. Local fixture users built by data/build.py serve regression tests and snapshot checks.

```mermaid
flowchart TB
    subgraph PREP ["Data preparation"]
        RAW["Published datasets<br/>pinned source revisions"] --> CONV["data/sft.py<br/>conversion and grouped splits"]
        FIX["data/build.py<br/>local fixture users"]
    end
    subgraph TRAIN ["Training"]
        TOK["training/sft_data.py<br/>template targets and loss masks"] --> CACHE["training/token_cache.py<br/>memory-mapped token cache"]
        CACHE --> SFT["training/sft.py<br/>LoRA SFT on one device or DDP"]
        SFT --> EXP["training/export.py<br/>merged export with policy_version"]
        GRPO["training/grpo.py<br/>GRPO update"] --> EXP
    end
    subgraph SAMPLE ["Sampling and evaluation"]
        VLLM["runtime/vllm_server.py<br/>vLLM service"]
        RUN["runtime/async_runner.py<br/>concurrent episodes"]
        EP["episode.py<br/>one task"]
        EVAL["eval/<br/>metrics on fixed data"]
    end
    CONV --> TOK
    EXP --> VLLM
    VLLM <-->|"token requests"| RUN
    RUN --> EP
    FIX --> EP
    EP --> EVAL
    RUN -->|"token turns, rewards, advantages"| GRPO
```

## Module responsibilities

| Module | Responsibility | Boundary |
| --- | --- | --- |
| [data/build.py](../src/pa_rl/data/build.py) | Builds local fixture users with user splits, seed ranges, and content hashes | Runs on CPU; the output directory must be new or empty |
| [data/sft.py](../src/pa_rl/data/sft.py) | Converts public conversations, schemas, and tool names and arguments, pairs calls with responses, and splits by group | Raw inputs stay versioned by source; rejection reasons and original row numbers are recorded |
| [training/sft_data.py](../src/pa_rl/training/sft_data.py) | Builds per-assistant targets with the official template, token prefixes, masks, and length filtering | All targets from one conversation stay in the same split |
| [training/sft.py](../src/pa_rl/training/sft.py), [distributed.py](../src/pa_rl/training/distributed.py) | Trains LoRA on one device or with DDP, normalizes by global token count, evaluates, saves, and reloads | The global batch stays the same across layouts; two CPU processes match one process exactly |
| [training/token_cache.py](../src/pa_rl/training/token_cache.py), [export.py](../src/pa_rl/training/export.py) | Memory-maps token caches, buckets by length, and exports merged models | Dataset hashes are checked; the exported files determine policy_version |
| [training/grpo.py](../src/pa_rl/training/grpo.py) | Updates the LoRA policy with GRPO from rollout token turns | Rejects turns from another policy_version or with modified sampling settings |
| [harness/async_llm.py](../src/pa_rl/harness/async_llm.py) | Sends async chat and vLLM token requests | Keeps the actual prompt and response IDs, logprobs, finish reasons, and versions |
| [runtime/async_runner.py](../src/pa_rl/runtime/async_runner.py), [concurrency.py](../src/pa_rl/runtime/concurrency.py) | Runs bounded concurrent tasks, bridges to the model, and handles cancellation | Each SQLite snapshot completes its whole lifecycle on one thread |
| [runtime/vllm_server.py](../src/pa_rl/runtime/vllm_server.py) | Launches the vLLM service for an exported model | The served model name must match the export identity |
| [env/tasks.py](../src/pa_rl/env/tasks.py) | Defines and serializes tasks | The old verify import still works; the implementation lives in verification.py |
| [env/verification.py](../src/pa_rl/env/verification.py) | Checks exact answers, target state, allowed final-field changes, and failure reasons | Uses deterministic rules and a fixed target state |
| [env/store.py](../src/pa_rl/env/store.py), [synth.py](../src/pa_rl/env/synth.py), [tools.py](../src/pa_rl/env/tools.py) | Provides fixture worlds, snapshots, tools, and injected pre-execution failures | There is no general budget or permission transaction layer |
| [harness/trajectory.py](../src/pa_rl/harness/trajectory.py) | Records messages, trainable flags, tool events, raw generations, and failures | Keeps the actual context of every generation |
| [harness/loop.py](../src/pa_rl/harness/loop.py) | Runs the model-tool loop with retries and stopping rules | The verifier decides success, and rl/ computes rewards |
| [agents/](../src/pa_rl/agents) | Defines the Router and Worker roles and prompts | Each role receives the task request, tool definitions, and only the observations it may see |
| [episode.py](../src/pa_rl/episode.py) | Isolates snapshots, composes roles, runs verification, and assembles results | Parameter updates belong to the training adapter |
| [rl/](../src/pa_rl/rl) | Computes rewards, grouped sampling, advantages, and reference losses | Uses fixed task and verifier versions |
| [eval/](../src/pa_rl/eval) | Executes fixed data and computes metrics | Prompt selection uses the validation split |
| [runtime/resources.py](../src/pa_rl/runtime/resources.py) | Statically checks GPU placement, parallelism, batch size, and topology | Checks a plan only and starts no process |

Scripts stay thin: they only parse CLI arguments and hand off to these modules.

## One task from start to finish

Every task executes inside its own Store snapshot, so concurrent episodes never step on each other's writes. episode.py always invokes the Router first. If the Router chooses ignore or self, we go straight to verification. If it decides to escalate, the Worker opens its own Harness on the very same snapshot, starting from the task brief and evidence package the Router assembled. Once execution wraps up, the verifier inspects both the final answer and the ending state, and the reward module turns that verdict into a training signal.

For comparison baselines, all_cloud and oracle bypass the Router and hand the task straight to the Worker—all_cloud with the full toolset, and oracle with reference evidence already prepared.

```mermaid
flowchart TD
    TASK["Task"] --> SNAP["Store.fork<br/>isolated snapshot"]
    SNAP --> ROUTER["Router Harness"]
    ROUTER -->|"ignore, self, or invalid output"| VERIFY["verify<br/>answer, target state, field scope"]
    ROUTER -->|"escalate with brief and evidence"| WORKER["Worker Harness<br/>same snapshot"]
    WORKER --> VERIFY
    VERIFY --> RESULT["EpisodeResult"]
    RESULT --> REWARD["rl/reward.py<br/>reward for eligible episodes"]
```

## Harness and agent loop

The Harness owns the tools, observations, and stopping rules. In short, the model chooses each move while Python executes it and enforces the guardrails. Each step unfolds in four parts:

1. llm.chat takes the message history and tool schemas and produces an assistant turn.
2. When that turn includes tool calls, the Harness validates each tool name, JSON payload, and function signature in order, runs the call, logs latency and errors, and appends the returned observation to the history.
3. On the next turn, the model reads those observations and decides whether to keep acting or wrap up.
4. Returning valid final JSON ends that role's loop. The loop also halts if the model runs out of call budget, hits the repeated-call cap, or exhausts its format retries.

```mermaid
flowchart TD
    START["Message history and tool schemas"] --> GEN["llm.chat generates an assistant turn"]
    GEN --> KIND{"What did the model return?"}
    KIND -->|"final JSON"| FINAL["Stop: final"]
    KIND -->|"no valid final JSON"| FORMAT{"Format retries left?"}
    FORMAT -->|"yes, add a format hint"| BUDGET{"Model calls left?"}
    FORMAT -->|"no"| FORMATERR["Stop: format_error"]
    KIND -->|"tool calls"| REPEAT{"Same call over the repeat limit?"}
    REPEAT -->|"yes"| CANCEL["Cancel the rest of the batch<br/>Stop: loop_detected"]
    REPEAT -->|"no"| EXEC["Check name, JSON arguments, and signature<br/>execute, record latency and errors"]
    EXEC --> OBS["Append the observation"]
    OBS --> MORE{"More calls in this batch?"}
    MORE -->|"yes"| REPEAT
    MORE -->|"no"| BUDGET
    BUDGET -->|"yes"| GEN
    BUDGET -->|"no"| MAXSTEPS["Stop: max_steps"]
```

By default, both the Router and the Worker get up to 10 model calls, the exact same tool call with identical arguments can run at most 3 times, and malformed output gets up to 2 format retries. Calls inside a single task stay sequential so dependencies hold, while run_async overlaps model requests and tool execution across independent tasks.

PersonalEnv checks string, integer, pagination, and timestamp arguments right at the tool boundary. Invalid input raises ToolError, which counts against the model rather than the environment, so the episode stays eligible for reward. Meanwhile, the Harness still binds arguments against the Python signature and treats unexpected internal exceptions as environment failures. In the read_record schema, max_chars spans 1 to 1200 and offset must be nonnegative. Direct calls and MCP calls go through this exact same tool boundary; the Harness itself runs no general JSON Schema validation.

If the repeated-call limit cuts a trajectory short, any remaining unexecuted calls in that batch receive a cancelled tool reply and a matching event. Cancellation does not inflate executed-call counts or environment failures, and the raw assistant generation stays intact. Known pre-execution timeouts do not burn through the repeat limit—so retries after them are bounded only by max_steps—whereas failures with unknown outcomes still count toward the cap.

Public SFT consumes publisher conversations rendered with the official model template, while the local Harness runs our personal-assistant protocol and regression fixtures. The τ²-bench adapter mirrors official interaction, scoring, and termination semantics; CPU tests cover it, and the official evaluations in [RESULTS.md](RESULTS.md) ran through it. Personal-assistant final JSON, public-environment actions, and terminal states each live behind their own protocol adapter.

## Task results and verification

Date answers take a single YYYY-MM-DD string, and event-set answers take an array of unique IDs—written explicitly as [] when empty. The legacy answer_contains type is retired and now raises an error; any task still using it must be migrated explicitly to answer_exact or answer_date in a new dataset version. Historical evaluations retain the verifier_version that scored them.

Every task undergoes a final-state check. Read-only and routing-label tasks must leave the store untouched, while state-changing tasks may only alter the records and fields declared in expect (an already-satisfied target counts as idempotent completion). Verification inspects the structured state exposed by Store.dump, so write tools change only structured state, and Markdown memory files are read-only to the model. Every tool call is also recorded as an event.

Verification outputs success, decision_ok, check_ok, state_ok, scope_ok, failure_reasons, check_type, and verifier_version, with reports breaking out wrong_answer, target_not_met, unauthorized_state_change, and invalid_decision individually.

For decision_only tasks, the check verifies both that the routing label matches and that no writes occurred. Because allowed_decisions and missed currently come from task annotations, experiment reports always note that supervision source explicitly.

## Tool failures and reward validity

Every tool invocation records its call_id, tool name, raw arguments, status, latency, error type, and whether the outcome is unknown. Crucially, env_failures tracks the full history of faults—even if the model recovers later, the count is never wiped out.

```mermaid
flowchart TD
    CALL["Tool call fails"] --> WHERE{"Failure type"}
    WHERE -->|"unknown tool, invalid JSON, signature mismatch, ToolError"| MODEL["Model error<br/>counted in tool_errors<br/>episode stays reward-eligible"]
    WHERE -->|"injected pre-execution timeout"| KNOWN["Known not executed<br/>counted in env_failures<br/>episode stays reward-eligible"]
    WHERE -->|"general timeout or internal exception"| UNKNOWN["Outcome unknown<br/>counted in env_failures<br/>reward_valid becomes false"]
    KNOWN --> RETRY{"Same tool and arguments later succeed<br/>in the same role trajectory?"}
    RETRY -->|"yes"| RECOVERED["Recovered"]
    RETRY -->|"no"| UNRECOVERED["Counted in unrecovered_env_failures"]
```

- Because an injected pre-execution timeout is known never to have touched the underlying state, the episode outcome remains determinate and reward-eligible regardless of what the model tries next. Separately, unrecovered_env_failures tracks how many of these faults were never recovered by a later identical successful call within the same role trajectory.
- A general timeout leaves the outcome unknown by default. Whenever a write might have gone through, the unresolved marker remains until an idempotency key or a state query settles what happened.
- Unknown internal exceptions stay on the record; solving the task via a workaround does not erase the earlier ambiguity.
- Recovery across the Router and Worker would require explicit correlation, so we never infer it implicitly.

EpisodeResult.reward_valid controls whether an episode qualifies for training reward, whereas env_failure merely notes that a fault happened—only unknown-outcome failures flip reward_valid to false. Legacy records lacking reward_valid fall back to excluding any episode with an environment fault, and filtering successful trajectories for SFT drops reward-invalid episodes as well.

The fixtures do not simulate a committed write whose receipt is lost, confirmation after a fault through a state query, or idempotency keys.

## Data and run artifacts

The local fixture builder writes a manifest.json capturing the split, seed, template variant, and per-user file hashes. Changing any file requires a fresh dataset manifest, and evaluation runs are archived alongside their verifier version. Each fixture user carries both SQLite and Markdown state for snapshot tests. Formal training draws from published releases whose import manifests lock down the source revision, original split, license, and file hashes; see [data preparation](../.agents/skills/run-personal-agent-rl/references/data-preparation.md) for the exact steps.

Every run gets an isolated runs/<run-id>/ folder holding configs, versions, resource checks, per-episode logs, metrics, and checkpoints. SFT automatically emits run_manifest.json, metrics.jsonl, and result.json; concurrent sampling saves raw generations and policy versions, and both server launches and exports write their own manifests.

The RL training adapter hands raw sampled tokens, tool observations, loss masks, and policy_version over to the trainer while episode.py remains strictly focused on executing tasks. Each model sees only the messages and tool observations its role is permitted to view; gold answers and checks stay strictly on the evaluator side.

## Evidence citations

Citation auditing checks what the Router actually saw—not what merely existed in the database. Every cited ID must exist and appear in full inside the prefix of tool results visible to the Router, covering id fields, reference fields like source_id, and Markdown links. IDs cut off by truncation, IDs that show up only inside tool-call arguments, and observations seen only by the Worker do not count. Oracle evidence is explicitly treated as trusted store evidence, and n_fake tallies any citation that fails this test.

For a grounded ID, any nonempty quote must come verbatim from a source field, the record's canonical rendering, or the exact visible tool-result fragment that displayed that ID—checked against either the initial state or the state when the Router finished. Each entry in a list result counts as its own fragment, preventing a quote lifted from a neighboring search hit from sneaking in under the wrong ID. Matching collapses whitespace and trims leading or trailing ellipses, while keeping casing and wording exact. Failed quotes are counted separately in n_bad_quotes, and empty quotes are allowed. This audit verifies literal text grounding. It does not judge semantic relevance or track intermediate edits to a record.

## Metric interpretation

We keep success_rate as the top-line figure for continuity with earlier runs, while breaking down execution_success_rate (tasks with answer or state verification) and routing_label_success_rate (pure routing labels) separately. Under routing, the two failure modes of arbitration stay distinct: unwarranted_intervention_rate measures how often the Router acted or escalated when it should have ignored a request, and miss_rate measures how often it ignored something it should have handled, with should_ignore_episodes and should_act_episodes giving their exact denominators. Meanwhile, scope_violation_rate captures the share of verified episodes that touched fields outside the task's allowed scope.

On the reliability side, env_failure_rate tracks how many episodes hit any environment fault, and recovered_env_failure_rate tracks reward-eligible episodes where every fault was recovered by an identical successful retry—both using all episodes as the denominator. eligible_success_rate measures success across episodes with determinate outcomes and is always reported alongside end-to-end success over all attempts.

For evidence quality, fake_id_rate remains the share of episodes with n_fake above 0. Because citation rules evolved, reward_versions flags which scoring rules produced a given set of logs, and bad_quote_rate only spans records with quote auditing enabled. evidence_recall and evidence_precision look at declared IDs, whereas grounded_evidence_recall and grounded_evidence_precision require actually observed IDs. Legacy answer_contains logs still count under execution tasks in historical metrics, even though the current verifier rejects that check type.

Costs are estimated from configured token rates. A price of 0 marks usage that is unpriced or excluded, and GPU hours and tool fees are not included. pass^k asks whether every repeated attempt succeeds, whereas pass@k asks whether at least one does. In the legacy synchronous run_eval, --seeds varies only environment-fault seeds; run_async also passes the model sampling seed and pins each episode to a fixed replica. These metrics are point estimates; [RESULTS.md](RESULTS.md) reports intervals for the GPU comparisons.
