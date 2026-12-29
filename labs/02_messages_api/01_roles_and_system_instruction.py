"""
Module 02 - Lab 01: System Instructions & Message Roles
=======================================================
Demonstrates:
1. How `system_instruction` steers persona, format, and constraints consistently
   without polluting the user's question.
2. Sending an explicit structured message array with `role="user"` and `role="model"`.

Run:
    python labs/02_messages_api/01_roles_and_system_instruction.py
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
    question = "My service keeps getting HTTP 429 from an external API. What should I do?"

    print("=" * 72)
    print("PART 1: Same User Prompt, Different System Instructions")
    print("=" * 72)

    personas = {
        "Beginner Coach": (
            "Explain concepts to a complete beginner using a simple everyday analogy. "
            "Keep the answer under 3 sentences."
        ),
        "Principal SRE": (
            "You are a Principal Site Reliability Engineer. "
            "Reply with exactly 3 concise, numbered production action items under 18 words each."
        ),
    }

    for label, sys_prompt in personas.items():
        resp = client.models.generate_content(
            model=model,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=sys_prompt,
                temperature=0.2,
            ),
        )
        print(f"\n--- System Role: {label} ---")
        print((resp.text or "").strip())

    print("\n" + "=" * 72)
    print("PART 2: Explicit Multi-Turn Roles (Stateless Message Array)")
    print("=" * 72)

    history = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text="We run Python microservices backed by PostgreSQL on GCP.")],
        ),
        types.Content(
            role="model",
            parts=[types.Part.from_text(text="Got it—Python microservices with PostgreSQL on Google Cloud.")],
        ),
        types.Content(
            role="user",
            parts=[types.Part.from_text(text="Suggest one vector extension for our existing DB in 1 sentence.")],
        ),
    ]

    resp = client.models.generate_content(model=model, contents=history)
    print("Model reply:", (resp.text or "").strip())
    if resp.usage_metadata:
        print(
            f"Tokens -> input={resp.usage_metadata.prompt_token_count}, "
            f"output={resp.usage_metadata.candidates_token_count}"
        )


if __name__ == "__main__":
    main()
