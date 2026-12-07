"""Simple user-scoped persistent memory backed by SQLite."""

from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3


def _tokens(text: str) -> set[str]:
    return {
        token.casefold()
        for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", text)
        if len(token) > 1
    }


class SQLiteMemory:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS memories_user_id ON memories(user_id)"
        )
        self.connection.commit()

    def save(self, user_id: str, content: str) -> int:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cursor = self.connection.execute(
            "INSERT INTO memories(user_id, content, created_at) VALUES (?, ?, ?)",
            (user_id, content, timestamp),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def search(self, user_id: str, query: str, limit: int = 5) -> list[tuple[str, str]]:
        rows = self.connection.execute(
            """
            SELECT content, created_at
            FROM memories
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 500
            """,
            (user_id,),
        ).fetchall()
        query_tokens = _tokens(query)
        if not query_tokens:
            return []
        ranked = []
        for content, created_at in rows:
            overlap = len(query_tokens.intersection(_tokens(content)))
            if overlap:
                ranked.append((overlap, content, created_at))
        ranked.sort(key=lambda item: (item[0], item[2]), reverse=True)
        return [(content, created_at) for _, content, created_at in ranked[:limit]]

    def delete_user(self, user_id: str) -> int:
        cursor = self.connection.execute(
            "DELETE FROM memories WHERE user_id = ?", (user_id,)
        )
        self.connection.commit()
        return cursor.rowcount

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "SQLiteMemory":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
