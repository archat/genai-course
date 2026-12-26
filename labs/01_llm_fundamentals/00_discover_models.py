"""
Module 01 - Lab 00: Dynamic Model Discovery
===========================================
Lists active Gemini models accessible with your Google AI Studio API key,
along with their input/output token limits.

Why this matters for Architects:
Model version strings evolve and deprecate frequently. Always verify active
models dynamically and externalize model IDs via environment configuration.

Run:
    python labs/01_llm_fundamentals/00_discover_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model, get_reasoning_model


def main() -> None:
    client = get_client()

    print("=== Configured Logical Models (.env) ===")
    print(f"  GEMINI_FAST_MODEL      = {get_fast_model()}")
    print(f"  GEMINI_REASONING_MODEL = {get_reasoning_model()}\n")

    print("=== Active Models Supporting generateContent ===")
    header = f"{'Model ID':<42} {'Input Limit':>14} {'Output Limit':>14}"
    print(header)
    print("-" * len(header))

    count = 0
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        name = getattr(model, "name", "")
        if "generateContent" in actions and "gemini" in name.lower():
            short_name = name.removeprefix("models/")
            in_lim = getattr(model, "input_token_limit", None)
            out_lim = getattr(model, "output_token_limit", None)
            in_str = f"{in_lim:,}" if isinstance(in_lim, int) else "n/a"
            out_str = f"{out_lim:,}" if isinstance(out_lim, int) else "n/a"
            print(f"{short_name:<42} {in_str:>14} {out_str:>14}")
            count += 1

    print(f"\nTotal Gemini generateContent models found: {count}")
    print("Tip: Pick a Flash/Lite model for GEMINI_FAST_MODEL and a Pro model for GEMINI_REASONING_MODEL in .env.")


if __name__ == "__main__":
    main()
