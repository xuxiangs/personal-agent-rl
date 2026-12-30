from __future__ import annotations

import argparse
import ast
import json
import math
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from .public_inventory import parse_apigen_call


def digest(value) -> str:
    return sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


class Rejected(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def normalize_schema(value):
    if isinstance(value, list):
        return [normalize_schema(x) for x in value]
    if not isinstance(value, dict):
        return value
    result = {k: normalize_schema(v) for k, v in value.items()}
    aliases = {
        "dict": "object",
        "list": "array",
        "int": "integer",
        "float": "number",
        "bool": "boolean",
        "str": "string",
    }
    if isinstance(result.get("type"), str):
        result["type"] = aliases.get(result["type"], result["type"])
    if result.get("required", []) is None:
        result.pop("required")
    return result


def normalize_tools(raw: list) -> tuple[list, dict]:
    from jsonschema import Draft7Validator, SchemaError

    if not isinstance(raw, list):
        raise Rejected("invalid_tool_schema_container")
    tools, aliases = [], {}
    for item in raw:
        fn = item.get("function", item)
        name = fn.get("name")
        if not isinstance(name, str) or not name or name in aliases:
            raise Rejected("invalid_or_duplicate_tool_name")
        alias = (
            name
            if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,63}", name)
            else "tool_" + digest(name)[:16]
        )
        aliases[name] = alias
        parameters = normalize_schema(
            fn.get("parameters", {"type": "object", "properties": {}})
        )
        try:
            Draft7Validator.check_schema(parameters)
        except SchemaError as exc:
            raise Rejected("invalid_tool_schema") from exc
        if parameters.get("type") != "object":
            raise Rejected("non_object_tool_parameters")
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": alias,
                    "description": fn.get("description", ""),
                    "parameters": parameters,
                },
            }
        )
    if len(set(aliases.values())) != len(aliases):
        raise Rejected("tool_alias_collision")
    return tools, aliases


def _literal(node):
    if isinstance(node, ast.Constant) and isinstance(
        node.value, (str, int, float, bool, type(None))
    ):
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise Rejected("nonfinite_toolace_argument")
        return node.value
    if isinstance(node, ast.Name) and node.id in ("true", "false", "null"):
        return {"true": True, "false": False, "null": None}[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_literal(x) for x in node.elts]
    if isinstance(node, ast.Dict):
        keys: list[str] = []
        for key in node.keys:
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                raise Rejected("non_literal_toolace_argument")
            keys.append(key.value)
        if len(set(keys)) != len(keys):
            raise Rejected("duplicate_toolace_literal_key")
        return {k: _literal(v) for k, v in zip(keys, node.values, strict=True)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _literal(node.operand)
        if type(value) in (int, float):
            return -value if isinstance(node.op, ast.USub) else value
    raise Rejected("non_literal_toolace_argument")


def parse_toolace_calls(text: str, names: list[str]) -> list[tuple[str, dict]]:
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise Rejected("unsupported_toolace_call_format")
    body, calls = text[1:-1].strip(), []
    while body:
        name = next(
            (
                n
                for n in sorted(names, key=len, reverse=True)
                if body.startswith(n) and body[len(n) :].lstrip().startswith("(")
            ),
            None,
        )
        if name is None:
            raise Rejected("unknown_or_unparsed_toolace_call")
        tail = body[len(name) :].lstrip()
        depth, quote, escaped, end = 0, None, False, None
        for i, char in enumerate(tail):
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            elif char in ("'", '"'):
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            raise Rejected("unbalanced_toolace_call")
        try:
            tree = ast.parse("call" + tail[:end], mode="eval").body
        except SyntaxError as exc:
            raise Rejected("invalid_toolace_argument_syntax") from exc
        if (
            not isinstance(tree, ast.Call)
            or tree.args
            or any(k.arg is None for k in tree.keywords)
        ):
            raise Rejected("non_keyword_toolace_arguments")
        if len({k.arg for k in tree.keywords}) != len(tree.keywords):
            raise Rejected("duplicate_toolace_argument")
        calls.append((name, {k.arg: _literal(k.value) for k in tree.keywords}))
        body = tail[end:].strip()
        if body:
            if not body.startswith(","):
                raise Rejected("unexpected_toolace_call_suffix")
            body = body[1:].strip()
    if not calls:
        raise Rejected("empty_toolace_calls")
    return calls


def toolace_system(system: str) -> tuple[str, list]:
    start = system.find("[")
    if start < 0:
        raise Rejected("missing_toolace_schema")
    try:
        tools, _ = json.JSONDecoder().raw_decode(system[start:])
    except ValueError as exc:
        raise Rejected("invalid_toolace_schema_json") from exc
    prefix = system[:start]
    for marker in (
        "Here is a list of functions in JSON format that you can invoke:",
        "\u4ee5\u4e0b\u662f\u53ef\u4ee5\u8c03\u7528\u7684\u5de5\u5177\u7684JSON\u683c\u5f0f\u5217\u8868:",
    ):
        prefix = prefix.replace(marker, "")
    return prefix.strip(), tools


def convert_row(row: dict, source: str, row_number: int, revision: str) -> dict:
    from jsonschema import Draft7Validator

    apigen = source == "Salesforce/APIGen-MT-5k"
    if apigen:
        system, raw_tools = row["system"], json.loads(row["tools"])
    elif source == "Team-ACE/ToolACE":
        system, raw_tools = toolace_system(row["system"])
    else:
        raise Rejected("unsupported_source")
    tools, aliases = normalize_tools(raw_tools)
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    validators = {name: Draft7Validator(schema) for name, schema in schemas.items()}
    messages: list[dict] = [{"role": "system", "content": system}]
    pending: list[tuple] = []
    entities = set()
    call_index = 0

    def add_calls(calls):
        nonlocal call_index
        if pending:
            raise Rejected("missing_tool_observation")
        message: dict
        if (
            apigen
            and messages[-1]["role"] == "assistant"
            and not messages[-1].get("tool_calls")
        ):
            message = messages[-1]
        else:
            message = {"role": "assistant", "content": ""}
            messages.append(message)
        message["tool_calls"] = []
        for name, args in calls:
            if name not in aliases:
                raise Rejected("unknown_tool")
            alias = aliases[name]
            if any(validators[alias].iter_errors(args)):
                raise Rejected("argument_schema_violation")
            schema = schemas[alias]
            if (
                schema.get("properties")
                and set(args) - schema["properties"].keys()
                and schema.get("additionalProperties") is not True
            ):
                raise Rejected("undeclared_argument")
            call_id = f"call_{call_index}"
            call_index += 1
            message["tool_calls"].append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": alias, "arguments": args},
                }
            )
            pending.append((call_id, name, alias))
            for key in ("user_id", "order_id", "reservation_id"):
                if isinstance(args.get(key), str):
                    entities.add(f"{source}:{key}:{args[key]}")

    for item in row["conversations"]:
        role, value = item["from"], item["value"]
        if not isinstance(value, str) or not value.strip():
            raise Rejected("empty_" + role)
        if role in ("human", "user"):
            if pending:
                raise Rejected("missing_tool_observation")
            if messages[-1]["role"] not in ("system", "assistant"):
                raise Rejected("unexpected_user_order")
            messages.append({"role": "user", "content": value})
        elif role == "function_call" and apigen:
            name, args, _ = parse_apigen_call(value)
            add_calls([(name, args)])
        elif role == "assistant" and not apigen and value.lstrip().startswith("["):
            add_calls(parse_toolace_calls(value, list(aliases)))
        elif role in ("gpt", "assistant"):
            if pending:
                raise Rejected("missing_tool_observation")
            if messages[-1]["role"] not in ("user", "tool"):
                raise Rejected("unexpected_assistant_order")
            messages.append({"role": "assistant", "content": value})
        elif role in ("observation", "tool"):
            if not pending:
                raise Rejected("orphan_tool_observation")
            if apigen:
                call_id, _, alias = pending.pop(0)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": alias,
                        "content": value,
                    }
                )
            else:
                try:
                    observations = json.loads(value)
                except ValueError as exc:
                    raise Rejected("invalid_toolace_observation_json") from exc
                if not isinstance(observations, list) or len(observations) != len(
                    pending
                ):
                    raise Rejected("tool_observation_count_mismatch")
                for observation in observations:
                    matches = [
                        i
                        for i, (_, n, _) in enumerate(pending)
                        if n == observation.get("name")
                    ]
                    if len(matches) != 1 or "results" not in observation:
                        raise Rejected("ambiguous_tool_observation")
                    call_id, _, alias = pending.pop(matches[0])
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": alias,
                            "content": json.dumps(
                                observation["results"], ensure_ascii=False
                            ),
                        }
                    )
        else:
            raise Rejected("unknown_message_role")
    if (
        len(messages) < 3
        or messages[1]["role"] != "user"
        or messages[-1]["role"] != "assistant"
    ):
        raise Rejected("incomplete_conversation")
    if pending:
        raise Rejected("missing_tool_observation")
    payload = {"messages": messages, "tools": tools}
    return {
        "format": "tool_conversation_v1",
        "id": f"{source}:{revision}:{row_number}",
        **payload,
        "content_hash": digest(payload),
        "entities": sorted(entities),
        "source": {
            "dataset": source,
            "revision": revision,
            "row": row_number,
            "raw_record_sha256": digest(row),
            "original_system_sha256": digest(row["system"]),
            "tool_name_map": aliases,
        },
    }


def prompt_words(row: dict) -> set[str]:
    prompt = row["messages"][1]["content"].casefold()
    return set(re.findall(r"\w+", re.sub(r"\b\d+\b", " NUMBER ", prompt)))


def assign_groups(rows: list[dict], seed: int, validation_fraction: float) -> dict:
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(a, b):
        parents[root(max(a, b))] = root(min(a, b))

    owners: dict[str, int] = {}
    bands: defaultdict[tuple, list[int]] = defaultdict(list)
    word_sets = []
    for i, row in enumerate(rows):
        words = prompt_words(row)
        word_sets.append(words)
        for key in row["entities"] + ["prompt:" + digest(sorted(words))]:
            if key in owners:
                union(i, owners[key])
            else:
                owners[key] = i
        if len(words) >= 5:
            hashes = [int(sha256(w.encode()).hexdigest()[:16], 16) for w in words]
            prime = (1 << 61) - 1
            coefficients = [
                (
                    int(digest(["a", k])[:16], 16) % (prime - 1) + 1,
                    int(digest(["b", k])[:16], 16) % prime,
                )
                for k in range(32)
            ]
            signature = [
                min((a * h + b) % prime for h in hashes) for a, b in coefficients
            ]
            candidates = set()
            for band in range(8):
                key = (band, tuple(signature[band * 4 : (band + 1) * 4]))
                candidates.update(bands[key])
                bands[key].append(i)
            for j in candidates:
                other = word_sets[j]
                if len(words & other) / len(words | other) >= 0.85:
                    union(i, j)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    source_totals = Counter(r["source"]["dataset"] for r in rows)
    target_counts = {s: n * validation_fraction for s, n in source_totals.items()}
    validation_counts: Counter[str] = Counter()
    ordered_groups = sorted(
        groups.values(),
        key=lambda members: digest([seed, sorted(r["content_hash"] for r in members)]),
    )
    for members in ordered_groups:
        group = digest(sorted(r["content_hash"] for r in members))
        counts = Counter(r["source"]["dataset"] for r in members)
        old_error = sum(
            abs(validation_counts[s] - target_counts[s]) / max(1, target_counts[s])
            for s in counts
        )
        new_error = sum(
            abs(validation_counts[s] + counts[s] - target_counts[s])
            / max(1, target_counts[s])
            for s in counts
        )
        validation = new_error < old_error
        if validation:
            validation_counts.update(counts)
        for row in members:
            row["group_id"] = group
            row["split"] = "validation" if validation else "train"
    return {
        "groups": len(groups),
        "largest_group": max(map(len, groups.values()), default=0),
        "method": "shared task entity; exact initial-request word set; MinHash candidate + Jaccard >= 0.85",
        "benchmark_overlap_audit": "pending",
    }


def prepare(config: dict, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    fraction = config.get("validation_fraction", 0.1)
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    seen: dict[str, str] = {}
    rows, rejected, sources = [], [], []
    for source in config["sources"]:
        manifest_path = Path(source["manifest"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if (
            manifest["revision"] != source["revision"]
            or manifest["source"] != source["dataset"]
        ):
            raise ValueError("Source manifest revision/dataset mismatch")
        raw = (manifest_path.parent / "raw" / source["filename"]).read_bytes()
        if (
            len(raw) != manifest["bytes"]
            or sha256(raw).hexdigest() != manifest["sha256"]
        ):
            raise ValueError("Source file hash/size mismatch")
        records = json.loads(raw.decode("utf-8-sig"))
        sources.append({**manifest, "raw_rows": len(records)})
        for i, record in enumerate(records, start=1):
            provenance = {
                "dataset": source["dataset"],
                "revision": source["revision"],
                "row": i,
            }
            try:
                row = convert_row(record, source["dataset"], i, source["revision"])
            except (Rejected, ValueError, KeyError, TypeError, AttributeError) as exc:
                rejected.append(
                    {
                        **provenance,
                        "reason": exc.reason
                        if isinstance(exc, Rejected)
                        else "invalid_source_structure",
                    }
                )
                continue
            if row["content_hash"] in seen:
                rejected.append(
                    {
                        **provenance,
                        "reason": "exact_duplicate",
                        "first_id": seen[row["content_hash"]],
                    }
                )
                continue
            seen[row["content_hash"]] = row["id"]
            rows.append(row)
    grouping = assign_groups(rows, config.get("seed", 42), fraction)
    splits = {
        name: [r for r in rows if r["split"] == name]
        for name in ("train", "validation")
    }
    if any(not split for split in splits.values()):
        raise ValueError("Both train and validation require at least one task group")
    output.mkdir(parents=True)
    files = {}
    for name, records in {**splits, "rejected": rejected}.items():
        path = output / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in records:
                stream.write(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                )
        files[path.name] = sha256(path.read_bytes()).hexdigest()
    report = {
        "format": "public_sft_manifest_v1",
        "config": config,
        "sources": sources,
        "grouping": grouping,
        "raw_rows": sum(s["raw_rows"] for s in sources),
        "accepted_rows": len(rows),
        "rejected_rows": len(rejected),
        "rejection_reasons": dict(Counter(r["reason"] for r in rejected)),
        "splits": {
            k: {
                "rows": len(v),
                "sources": dict(Counter(r["source"]["dataset"] for r in v)),
            }
            for k, v in splits.items()
        },
        "files": files,
    }
    (output / "manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert public demonstrations into grouped tool conversations."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = prepare(
        json.loads(args.config.read_text(encoding="utf-8-sig")), args.output
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "raw_rows",
                    "accepted_rows",
                    "rejected_rows",
                    "rejection_reasons",
                    "splits",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
