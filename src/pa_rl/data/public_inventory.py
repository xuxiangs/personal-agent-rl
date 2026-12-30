from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import date
from hashlib import sha256
from pathlib import Path
from statistics import median

SOURCE_FILES = {
    "Salesforce/APIGen-MT-5k": "apigen-mt_5k.json",
    "Team-ACE/ToolACE": "data.json",
}


def distribution(values: list[int]) -> dict:
    if not values:
        return {"min": None, "median": None, "p95": None, "max": None, "sum": 0}
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.95
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return {
        "min": ordered[0],
        "median": median(ordered),
        "p95": ordered[low] + (ordered[high] - ordered[low]) * (position - low),
        "max": ordered[-1],
        "sum": sum(ordered),
    }


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON numbers must be finite")
    return number


def _call_json(value):
    return json.loads(
        value,
        object_pairs_hook=_unique_object,
        parse_float=_finite_number,
        parse_constant=_finite_number,
    )


def parse_apigen_call(value: str) -> tuple[str, dict, str]:
    call = _call_json(value)
    if (
        not isinstance(call, dict)
        or not isinstance(call.get("name"), str)
        or not call["name"]
    ):
        raise ValueError("Expected a named call object")
    arguments = call.get("arguments")
    encoding = "json_string" if isinstance(arguments, str) else "object"
    if encoding == "json_string":
        arguments = _call_json(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("Expected argument object")
    return call["name"], arguments, encoding


def profile_rows(rows: list, source: str) -> dict:
    if source not in SOURCE_FILES:
        raise ValueError(f"Unsupported source: {source}")
    if not isinstance(rows, list):
        raise ValueError("Expected a JSON array of conversations")
    fields, roles, empty_roles, domains, encodings, call_names = (
        Counter[str]() for _ in range(6)
    )
    message_lengths, user_lengths, observation_lengths, char_lengths = [], [], [], []
    first_seen: dict[str, int] = {}
    duplicates, malformed, call_errors = [], [], []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            malformed.append(index)
            continue
        fields.update(row.keys())
        payload = {key: row.get(key) for key in ("system", "tools", "conversations")}
        canonical = json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        digest = sha256(canonical.encode("utf-8")).hexdigest()
        if digest in first_seen:
            duplicates.append({"row": index, "first_row": first_seen[digest]})
        else:
            first_seen[digest] = index
        char_lengths.append(
            len(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        )
        conversation = row.get("conversations")
        if (
            not isinstance(conversation, list)
            or not conversation
            or any(
                not isinstance(message, dict)
                or not isinstance(message.get("from"), str)
                or not isinstance(message.get("value"), str)
                for message in conversation
            )
        ):
            malformed.append(index)
            continue
        message_lengths.append(len(conversation))
        user_lengths.append(sum(m["from"] in ("human", "user") for m in conversation))
        observation_lengths.append(
            sum(m["from"] in ("observation", "tool") for m in conversation)
        )
        if source == "Salesforce/APIGen-MT-5k":
            system = str(row.get("system", "")).casefold()
            domains[
                "retail"
                if "retail agent policy" in system
                else "airline"
                if "airline agent policy" in system
                else "other"
            ] += 1
        for message_index, message in enumerate(conversation, start=1):
            role, value = message["from"], message["value"]
            roles[role] += 1
            if not value.strip():
                empty_roles[role] += 1
            if source == "Salesforce/APIGen-MT-5k" and role == "function_call":
                try:
                    name, _, encoding = parse_apigen_call(value)
                except (ValueError, TypeError):
                    call_errors.append({"row": index, "message": message_index})
                else:
                    encodings[encoding] += 1
                    call_names[name] += 1
    return {
        "raw_rows": len(rows),
        "unique_exact_rows": len(first_seen),
        "exact_duplicate_rows": duplicates,
        "exact_duplicate_key": "canonical system, tools and conversations; one-based row indices",
        "malformed_conversation_rows": malformed,
        "field_presence": dict(fields),
        "role_counts": dict(roles),
        "empty_message_values_by_role": dict(empty_roles),
        "messages_per_row": distribution(message_lengths),
        "user_messages_per_row": distribution(user_lengths),
        "rows_with_multiple_user_messages": sum(n > 1 for n in user_lengths),
        "rows_with_tool_observations": sum(n > 0 for n in observation_lengths),
        "tool_observations_per_row": distribution(observation_lengths),
        "serialized_unicode_characters_per_row": distribution(char_lengths),
        "explicit_function_call_argument_encodings": dict(encodings),
        "explicit_function_calls_parseable": sum(encodings.values()),
        "explicit_function_call_parse_errors": call_errors,
        "explicit_function_names": dict(call_names),
        "domain_counts": dict(domains),
        "usable_sft_rows": None,
        "remaining_checks": [
            "tool schema and observation alignment",
            "ToolACE call parser",
            "evaluation-task overlap",
            "near-duplicate grouping",
            "real-tokenizer sequence lengths",
        ],
    }


def build_inventory(data_root: Path, checked_on: str) -> dict:
    sources, seen = [], set()
    manifests = sorted(data_root.glob("*/*/source-manifest.json"))
    if not manifests:
        raise ValueError(f"No source manifests under {data_root}")
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        source = manifest["source"]
        if source not in SOURCE_FILES:
            raise ValueError(f"Unsupported source: {source}")
        if source in seen:
            raise ValueError(f"Select one revision per source: {source}")
        seen.add(source)
        raw_path = manifest_path.parent / "raw" / SOURCE_FILES[source]
        raw = raw_path.read_bytes()
        if (
            len(raw) != manifest["bytes"]
            or sha256(raw).hexdigest() != manifest["sha256"]
        ):
            raise ValueError(f"Raw file differs from source manifest: {raw_path}")
        rows = json.loads(raw.decode("utf-8-sig"))
        sources.append(
            {
                **manifest,
                "path": raw_path.as_posix(),
                "hash_verified": True,
                **profile_rows(rows, source),
            }
        )
    return {
        "inventory_version": 2,
        "checked_on": checked_on,
        "sources": sources,
        "total_raw_sft_rows": sum(s["raw_rows"] for s in sources),
        "total_within_source_exact_unique_rows": sum(
            s["unique_exact_rows"] for s in sources
        ),
        "total_bytes": sum(s["bytes"] for s in sources),
        "usable_sft_rows": None,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Profile pinned public SFT files and verify source hashes."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/public"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checked-on", default=date.today().isoformat())
    args = parser.parse_args(argv)
    report = build_inventory(args.data_root, args.checked_on)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "report": str(args.output),
                "raw_rows": report["total_raw_sft_rows"],
                "within_source_exact_unique_rows": report[
                    "total_within_source_exact_unique_rows"
                ],
            }
        )
    )
