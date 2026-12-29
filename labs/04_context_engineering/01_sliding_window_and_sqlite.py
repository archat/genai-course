"""
Module 04 - Lab 01: SQLite-Persisted Conversation Manager with Sliding Window & Pinned Facts
============================================================================================
Demonstrates:
1. Persisting multi-turn chat history to a local SQLite database so state survives
   process restarts (unlike in-memory SDK chat wrappers).
2. Bounding context length with a sliding window while preserving critical early
   constraints inside a Pinned Facts block.

Run:
    python labs/04_context_engineering/01_sliding_window_and_sqlite.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


DB_PATH = Path(__file__).resolve().parent / "demo_chat_history.sqlite3"


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL
        )
        """
    )
    conn.commit()


def save_msg(conn: sqlite3.Connection, session_id: str, role: str, content: str) -> None:
    conn.execute(
        "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
        (session_id, role, content),
    )
    conn.commit()


def load_window(conn: sqlite3.Connection, session_id: str, max_messages: int = 4) -> list[types.Content]:
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
        (session_id, max_messages),
    ).fetchall()
    rows.reverse()
    # Ensure window starts cleanly on a 'user' turn
    while rows and rows[0][0] != "user":
        rows.pop(0)
    return [
        types.Content(role=role, parts=[types.Part.from_text(text=content)])
        for role, content in rows
    ]


def main() -> None:
    client = get_client()
    model = get_fast_model()
    session_id = "demo-session-01"

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    pinned_facts = [
        "Target Cloud: GCP",
        "Primary DB: PostgreSQL",
        "Strict Policy: Zero Data Retention required",
    ]
    system_instruction = (
        "You are a concise cloud architect. Answer in at most 2 sentences.\n\n"
        "<pinned_facts>\n" + "\n".join(f"- {f}" for f in pinned_facts) + "\n</pinned_facts>"
    )

    prompts = [
        "We are starting a new Python microservice.",
        "Which container platform fits our target cloud?",
        "What caching layer pairs well with it?",
        "Given our pinned database and compliance policy, how should we store embeddings?",
    ]

    for idx, user_text in enumerate(prompts, start=1):
        save_msg(conn, session_id, "user", user_text)
        window = load_window(conn, session_id, max_messages=4)
        resp = client.models.generate_content(
            model=model,
            contents=window,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
            ),
        )
        reply = (resp.text or "").strip()
        save_msg(conn, session_id, "model", reply)
        in_toks = resp.usage_metadata.prompt_token_count if resp.usage_metadata else 0
        print(f"[Turn {idx}] Window sent: {len(window)} msgs | Input tokens: {in_toks}")
        print(f"  User : {user_text}")
        print(f"  Model: {reply}\n")

    total_saved = conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)).fetchone()[0]
    conn.close()
    print(f"Total turns persisted in SQLite ({DB_PATH.name}): {total_saved} messages.")


if __name__ == "__main__":
    main()
