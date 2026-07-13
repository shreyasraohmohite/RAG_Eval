from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import DB_PATH


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RAGDatabase:
    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS queries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    contexts TEXT NOT NULL,
                    sources TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    estimated_cost_usd REAL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id INTEGER NOT NULL,
                    faithfulness REAL NOT NULL,
                    context_relevance REAL NOT NULL,
                    answer_relevance REAL NOT NULL,
                    context_precision REAL NOT NULL,
                    overall_score REAL NOT NULL,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(query_id) REFERENCES queries(id)
                );
                """
            )

    def add_document(self, filename: str, chunk_count: int) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO documents(filename, chunk_count, created_at) VALUES (?, ?, ?)",
                (filename, chunk_count, utc_now()),
            )
            return int(cur.lastrowid)

    def add_query(self, payload: dict[str, Any]) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO queries(
                    question, answer, contexts, sources, latency_ms,
                    prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["question"],
                    payload["answer"],
                    json.dumps(payload.get("contexts", [])),
                    json.dumps(payload.get("sources", [])),
                    payload.get("latency_ms", 0),
                    payload.get("prompt_tokens", 0),
                    payload.get("completion_tokens", 0),
                    payload.get("total_tokens", 0),
                    payload.get("estimated_cost_usd", 0),
                    utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def add_evaluation(self, query_id: int, scores: dict[str, float], notes: str = "") -> int:
        overall = sum(scores.values()) / max(len(scores), 1)
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO evaluations(
                    query_id, faithfulness, context_relevance, answer_relevance,
                    context_precision, overall_score, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_id,
                    scores.get("faithfulness", 0),
                    scores.get("context_relevance", 0),
                    scores.get("answer_relevance", 0),
                    scores.get("context_precision", 0),
                    overall,
                    notes,
                    utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def table(self, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]
