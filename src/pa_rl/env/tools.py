from __future__ import annotations

import random
import re
from collections.abc import Callable
from datetime import datetime
from functools import wraps

from ..errors import ToolError, ToolTimeout
from .store import Store, table_of

ROUTER_TOOLS = [
    "search_emails",
    "search_events",
    "search_messages",
    "grep_notes",
    "search_orders",
    "read_record",
    "list_memory",
    "read_memory",
    "update_event",
]
WORKER_TOOLS = ["read_record", "update_event"]
ALL_TOOLS = list(ROUTER_TOOLS)

_SPLIT = re.compile(r"[\s,\uff0c\u3002\u3001\uff1b;:\uff1a?\uff1f!\uff01]+")
_TS_FMT = "%Y-%m-%dT%H:%M"
_TS_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}")


def _score(text: str, query: str) -> int:
    score = 0
    for term in filter(None, _SPLIT.split(query or "")):
        if term in text:
            score += 2 * len(term)
        else:
            score += sum(1 for i in range(len(term) - 1) if term[i : i + 2] in text)
    return score


def _rank(
    rows: list[dict], query: str, fields: tuple[str, ...], ts_field: str = "ts"
) -> list[dict]:
    if not (query or "").strip():
        return sorted(rows, key=lambda r: r.get(ts_field) or "", reverse=True)
    scored = []
    for r in rows:
        s = _score(" ".join(str(r.get(f) or "") for f in fields), query)
        if s > 0:
            scored.append((s, r.get(ts_field) or "", r))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [r for _, _, r in scored]


def _integer(value, name, minimum, maximum=None) -> int:
    if (
        type(value) is not int
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        bound = (
            f"between {minimum} and {maximum}"
            if maximum is not None
            else f"at least {minimum}"
        )
        raise ToolError(f"{name} must be an integer {bound}")
    return value


def _limit(value: int) -> int:
    return _integer(value, "limit", 1, 50)


def _string(value, name) -> str:
    if not isinstance(value, str) or "\x00" in value:
        raise ToolError(f"{name} must be a string without null characters")
    return value


def _bound(value, end: bool = False) -> str | None:
    if value is None:
        return None
    value = _string(value, "end" if end else "start")
    date_only = len(value) == 10
    if date_only:
        value += "T00:00"
    try:
        if not _TS_PATTERN.fullmatch(value):
            raise ValueError("Noncanonical timestamp")
        datetime.strptime(value, _TS_FMT)
    except ValueError:
        raise ToolError(
            f"Expected YYYY-MM-DD or YYYY-MM-DDTHH:MM; received {value}"
        ) from None
    return value[:10] + "T24:00" if date_only and end else value


def _snip(text, n: int = 80) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + "\u2026"


class PersonalEnv:
    def __init__(self, store: Store, fault_rate: float = 0.0, seed: int = 0):
        self.store = store
        self.fault_rate = fault_rate
        self.rng = random.Random(seed)

    def search_emails(self, query: str = "", limit: int = 5) -> list[dict]:
        query, limit = _string(query, "query"), _limit(limit)
        rows = self.store.query(
            "SELECT e.*, c.name AS sender_name FROM emails e LEFT JOIN contacts c ON e.sender_id = c.id"
        )
        hits = _rank(rows, query, ("subject", "body", "sender_name"))[:limit]
        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "from": r["sender_name"] or "System notification",
                "subject": r["subject"],
                "snippet": _snip(r["body"]),
            }
            for r in hits
        ]

    def search_events(
        self,
        query: str = "",
        start: str | None = None,
        end: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        query, limit = _string(query, "query"), _limit(limit)
        lo, hi = _bound(start), _bound(end, end=True)
        if lo is not None and hi is not None and hi <= lo:
            raise ToolError("end must be later than start")
        rows = self.store.query("SELECT * FROM events")
        if lo:
            rows = [r for r in rows if r["end_ts"] > lo]
        if hi:
            rows = [r for r in rows if r["start_ts"] < hi]
        if (query or "").strip():
            rows = _rank(rows, query, ("title", "location"), ts_field="start_ts")
        else:
            rows = sorted(rows, key=lambda r: r["start_ts"])
        keys = ("id", "title", "start_ts", "end_ts", "location")
        return [{k: r[k] for k in keys} for r in rows[:limit]]

    def search_messages(self, query: str, limit: int = 5) -> list[dict]:
        query, limit = _string(query, "query"), _limit(limit)
        rows = self.store.query(
            "SELECT m.*, c.name AS sender_name FROM messages m LEFT JOIN contacts c ON m.sender_id = c.id"
        )
        hits = _rank(rows, query, ("text", "sender_name", "chat"))[:limit]
        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "chat": r["chat"],
                "from": r["sender_name"],
                "text": r["text"],
            }
            for r in hits
        ]

    def grep_notes(self, pattern: str, limit: int = 5) -> list[dict]:
        pattern, limit = _string(pattern, "pattern"), _limit(limit)
        rows = self.store.query("SELECT * FROM notes")
        hits = _rank(rows, pattern, ("title", "body"))[:limit]
        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "title": r["title"],
                "snippet": _snip(r["body"]),
            }
            for r in hits
        ]

    def search_orders(self, query: str, limit: int = 5) -> list[dict]:
        query, limit = _string(query, "query"), _limit(limit)
        rows = self.store.query("SELECT * FROM orders")
        return _rank(rows, query, ("item", "merchant"))[:limit]

    def read_record(self, id: str, offset: int = 0, max_chars: int = 1200) -> dict:
        id = _string(id, "id")
        offset = _integer(offset, "offset", 0)
        max_chars = _integer(max_chars, "max_chars", 1, 1200)
        row = self.store.get(id)
        if row is None:
            raise ToolError(f"Record not found: {id}")
        row = dict(row)
        key = "body" if "body" in row else ("text" if "text" in row else None)
        if key and row[key]:
            text = row[key]
            row[key] = text[offset : offset + max_chars]
            if offset + max_chars < len(text):
                row["next_offset"] = offset + max_chars
        return row

    def list_memory(self) -> list[str]:
        root = self.store.memory_dir
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.md"))

    def read_memory(self, path: str) -> str:
        path = _string(path, "path")
        root = self.store.memory_dir.resolve()
        target = (root / path).resolve()
        if root not in target.parents:
            raise ToolError(f"Path is outside the memory directory: {path}")
        if not target.is_file():
            raise ToolError(f"Memory file not found: {path}")
        return target.read_text(encoding="utf-8")

    def update_event(self, id: str, start_ts: str, end_ts: str) -> dict:
        id = _string(id, "id")
        start_ts, end_ts = _string(start_ts, "start_ts"), _string(end_ts, "end_ts")
        if table_of(id) != "events" or self.store.get(id) is None:
            raise ToolError(f"Calendar event not found: {id}")
        for v in (start_ts, end_ts):
            try:
                if not _TS_PATTERN.fullmatch(v):
                    raise ValueError("Noncanonical timestamp")
                datetime.strptime(v, _TS_FMT)
            except ValueError:
                raise ToolError(f"Expected YYYY-MM-DDTHH:MM; received {v}") from None
        if end_ts <= start_ts:
            raise ToolError("end_ts must be later than start_ts")
        self.store.conn.execute(
            "UPDATE events SET start_ts = ?, end_ts = ? WHERE id = ?",
            (start_ts, end_ts, id),
        )
        self.store.commit()
        return {"ok": True, "id": id, "start_ts": start_ts, "end_ts": end_ts}

    def as_tools(self, names: list[str]) -> dict[str, Callable]:
        return {name: self._with_faults(name, getattr(self, name)) for name in names}

    def _with_faults(self, name: str, fn: Callable) -> Callable:
        @wraps(fn)
        def call(**kwargs):
            if self.fault_rate and self.rng.random() < self.fault_rate:
                raise ToolTimeout(
                    f"Simulated timeout before executing {name}", outcome_unknown=False
                )
            return fn(**kwargs)

        return call

    @staticmethod
    def tool_specs(names: list[str]) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": n,
                    "description": SPECS[n][0],
                    "parameters": SPECS[n][1],
                },
            }
            for n in names
        ]


def _obj(props: dict, required=()) -> dict:
    return {
        "type": "object",
        "properties": props,
        "required": list(required),
        "additionalProperties": False,
    }


_S = {"type": "string"}
_I = {"type": "integer"}
_LIMIT = {**_I, "minimum": 1, "maximum": 50}
_TIME = {"type": ["string", "null"], "description": "YYYY-MM-DD or YYYY-MM-DDTHH:MM"}

SPECS = {
    "search_emails": (
        "Search email by keywords and return IDs, timestamps, senders, subjects, and snippets.",
        _obj(
            {
                "query": {**_S, "description": "Keywords separated by spaces"},
                "limit": _LIMIT,
            }
        ),
    ),
    "search_events": (
        "Search calendar events by keywords or an overlapping time range.",
        _obj({"query": _S, "start": _TIME, "end": _TIME, "limit": _LIMIT}),
    ),
    "search_messages": (
        "Search group-chat messages by keywords.",
        _obj({"query": _S, "limit": _LIMIT}, ["query"]),
    ),
    "grep_notes": (
        "Search note titles and bodies by keywords.",
        _obj({"pattern": _S, "limit": _LIMIT}, ["pattern"]),
    ),
    "search_orders": (
        "Search orders by product or merchant.",
        _obj({"query": _S, "limit": _LIMIT}, ["query"]),
    ),
    "read_record": (
        "Read an email, event, note, order, message, or contact by ID. Use offset to continue reading a long body.",
        _obj(
            {
                "id": _S,
                "offset": {**_I, "minimum": 0},
                "max_chars": {**_I, "minimum": 1, "maximum": 1200},
            },
            ["id"],
        ),
    ),
    "list_memory": ("List Markdown files in the memory directory.", _obj({})),
    "read_memory": (
        "Read a memory file using a path relative to the memory directory, such as entities/ct_0001.md.",
        _obj({"path": _S}, ["path"]),
    ),
    "update_event": (
        "Update a calendar event's start and end timestamps using YYYY-MM-DDTHH:MM.",
        _obj({"id": _S, "start_ts": _S, "end_ts": _S}, ["id", "start_ts", "end_ts"]),
    ),
}
