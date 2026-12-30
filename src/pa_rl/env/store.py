from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from typing import Self

SCHEMA = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
TABLES = ("contacts", "emails", "events", "notes", "orders", "messages")
ID_PREFIX = {
    "ct": "contacts",
    "mail": "emails",
    "evt": "events",
    "note": "notes",
    "ord": "orders",
    "msg": "messages",
}


def table_of(record_id) -> str | None:
    prefix, sep, _ = str(record_id).partition("_")
    return ID_PREFIX.get(prefix) if sep else None


class Store:
    def __init__(self, root, *, _create: bool = False):
        self.root = Path(root)
        self.db_path = self.root / "store.sqlite"
        self.memory_dir = self.root / "memory"
        if not _create and not self.db_path.exists():
            raise FileNotFoundError(f"User data was not found: {self.db_path}")
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

    @classmethod
    def create(cls, root) -> Store:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        (root / "memory").mkdir(exist_ok=True)
        db = root / "store.sqlite"
        if db.exists():
            db.unlink()
        store = cls(root, _create=True)
        store.conn.executescript(SCHEMA)
        store.conn.commit()
        return store

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def insert(self, table: str, row: dict) -> None:
        if table not in TABLES:
            raise ValueError(f"Unknown table: {table}")
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        values = [
            json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
            for v in row.values()
        ]
        self.conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", values)

    def commit(self) -> None:
        self.conn.commit()

    def query(self, sql: str, params=()) -> list[dict]:
        return [dict(r) for r in self.conn.execute(sql, params)]

    def get(self, record_id) -> dict | None:
        table = table_of(record_id)
        if table is None:
            return None
        rows = self.query(f"SELECT * FROM {table} WHERE id = ?", (str(record_id),))
        return rows[0] if rows else None

    def exists(self, record_id) -> bool:
        return self.get(record_id) is not None

    def dump(self) -> dict[str, dict[str, dict]]:
        return {
            t: {r["id"]: r for r in self.query(f"SELECT * FROM {t}")} for t in TABLES
        }

    def fork(self, dest) -> Store:
        self.conn.commit()
        dest = Path(dest)
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        target = sqlite3.connect(dest / "store.sqlite")
        try:
            self.conn.backup(target)
        finally:
            target.close()
        if self.memory_dir.exists():
            shutil.copytree(self.memory_dir, dest / "memory")
        else:
            (dest / "memory").mkdir()
        return Store(dest)


def diff_state(before: dict, after: dict) -> dict:
    out = {}
    for t in TABLES:
        b, a = before.get(t, {}), after.get(t, {})
        added = sorted(set(a) - set(b))
        removed = sorted(set(b) - set(a))
        changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])
        if added or removed or changed:
            out[t] = {"added": added, "removed": removed, "changed": changed}
    return out
