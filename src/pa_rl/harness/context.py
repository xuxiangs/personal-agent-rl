from __future__ import annotations

import json
import re

_RECORD_ID = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]+_[0-9]+(?![A-Za-z0-9_])")


def _rendered(result) -> str:
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


def observed_fragments(result, max_chars: int) -> list[tuple[int, int, set[str]]]:
    if isinstance(result, list):
        parts, start = [json.dumps(item, ensure_ascii=False) for item in result], 1
    else:
        parts, start = [_rendered(result)], 0
    fragments = []
    for part in parts:
        ids = {
            match.group()
            for match in _RECORD_ID.finditer(part)
            if start + match.end() <= max_chars
        }
        if ids:
            fragments.append((start, min(start + len(part), max_chars), ids))
        start += len(part) + 2
    return fragments


def observed_record_ids(result, max_chars: int) -> set[str]:
    return {rid for _, _, ids in observed_fragments(result, max_chars) for rid in ids}


def render_tool_result(result, max_chars: int) -> str:
    text = _rendered(result)
    if len(text) <= max_chars:
        return text
    return (
        text[:max_chars]
        + f"...[Truncated: showing the first {max_chars} of {len(text)} characters. Use read_record(id, offset) to continue reading.]"
    )
