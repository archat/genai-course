"""
Module 04 - Lab 03: Prompt Caching & Cache-Friendly Prefix Ordering
===================================================================
Demonstrates:
1. Placing a large static reference block at the VERY START of the prompt
   (cache-friendly layout) and inspecting `cached_content_token_count` across
   repeated queries.
2. Contrasting that with the classic cache-busting anti-pattern (putting a
   per-request UUID/timestamp at token 1).

Run:
    python labs/04_context_engineering/03_prompt_caching_demo.py
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


def main() -> None:
    client = get_client()
    model = get_fast_model()

    # Build a static prefix large enough (>2,048 tokens) to qualify for implicit prefix caching
    static_handbook = (
        "ACME ENTERPRISE ENGINEERING HANDBOOK (VERSION 4.2)\n"
        + "\n".join(
            f"Policy {i:03d}: All production Python microservices must emit OpenTelemetry traces, "
            f"enforce mTLS between internal nodes, validate external JSON schemas via Pydantic, "
            f"and route non-urgent batch jobs to asynchronous queues."
            for i in range(1, 140)
        )
    )

    prefix_tokens = client.models.count_tokens(model=model, contents=static_handbook).total_tokens or 0
    print(f"Static handbook prefix size: {prefix_tokens:,} tokens\n")

    questions = [
        "What tracing standard must production microservices emit?",
        "What transport encryption is mandated between internal nodes?",
        "How should non-urgent batch jobs be routed?",
    ]

    print("=== PART 1: Cache-Friendly Ordering (Static Prefix First) ===")
    for idx, q in enumerate(questions, start=1):
        resp = client.models.generate_content(
            model=model,
            contents=[static_handbook, f"Answer in 1 concise sentence: {q}"],
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=80),
        )
        u = resp.usage_metadata
        cached = getattr(u, "cached_content_token_count", 0) or 0
        print(f"  Call {idx}: prompt={u.prompt_token_count:,} | cached_read={cached:,} | {(resp.text or '').strip()}")

    print("\n=== PART 2: Cache-Busting Anti-Pattern (Random ID at Token 1) ===")
    for idx, q in enumerate(questions[:2], start=1):
        busted_prefix = f"[request_id={uuid.uuid4()}]\n{static_handbook}"
        resp = client.models.generate_content(
            model=model,
            contents=[busted_prefix, f"Answer in 1 concise sentence: {q}"],
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=80),
        )
        u = resp.usage_metadata
        cached = getattr(u, "cached_content_token_count", 0) or 0
        print(f"  Call {idx}: prompt={u.prompt_token_count:,} | cached_read={cached:,} (busted by changing token 1!)")


if __name__ == "__main__":
    main()
