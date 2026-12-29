"""
Module 02 - Lab 03: Proving Stateless APIs vs. Client-Side Chat Wrappers
========================================================================
Demonstrates:
1. Running a 3-turn conversation with `client.chats.create()` (SDK chat wrapper).
2. Inspecting `chat.get_history()` AND `usage_metadata.prompt_token_count` on every
   turn—proving that input tokens grow each turn because the wrapper resends the
   accumulated conversation array to the stateless API!

Run:
    python labs/02_messages_api/03_stateless_vs_chat_wrapper.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


def main() -> None:
    client = get_client()
    model = get_fast_model()

    chat = client.chats.create(
        model=model,
        config=types.GenerateContentConfig(
            system_instruction="Answer each question in 1 concise sentence.",
            temperature=0.2,
        ),
    )

    turns = [
        "Hi! Remember the project codename 'Orion' and target region 'ap-south-1'.",
        "What is the project codename I mentioned?",
        "And which cloud region did we pick for it?",
    ]

    print(f"{'Turn':<6} {'Input Tokens':>14} {'Output Tokens':>14}  Model Reply")
    print("-" * 80)

    for idx, user_text in enumerate(turns, start=1):
        resp = chat.send_message(user_text)
        u = resp.usage_metadata
        in_tok = (u.prompt_token_count or 0) if u else 0
        out_tok = (u.candidates_token_count or 0) if u else 0
        reply = (resp.text or "").strip().replace("\n", " ")
        print(f"{idx:<6} {in_tok:>14} {out_tok:>14}  {reply}")

    history = chat.get_history()
    print("\n" + "=" * 80)
    print(f"Messages stored locally in Python RAM (chat.get_history()): {len(history)}")
    for i, msg in enumerate(history, start=1):
        text_preview = (msg.parts[0].text or "").strip()[:70] if msg.parts else ""
        print(f"  [{i}] role={msg.role:<6} | {text_preview}")
    print("=" * 80)
    print("Takeaway: Notice Input Tokens increasing every turn—client.chats is a convenient")
    print("local list wrapper over a stateless API. If this Python process exits, history is gone!")


if __name__ == "__main__":
    main()
