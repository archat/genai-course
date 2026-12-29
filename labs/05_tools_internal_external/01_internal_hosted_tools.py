"""
Module 05 - Lab 01: Internal (Provider-Hosted) Tools — Google Search & Code Execution
=====================================================================================
Demonstrates:
1. Enabling Gemini's built-in Google Search grounding tool for live web facts.
2. Enabling Gemini's built-in sandboxed Code Execution tool for exact math
   (inspecting the generated Python code & execution result parts).

Run:
    python labs/05_tools_internal_external/01_internal_hosted_tools.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


def demo_google_search(client, model: str) -> None:
    print("=" * 72)
    print("PART 1: Internal Hosted Tool — Google Search Grounding")
    print("=" * 72)

    resp = client.models.generate_content(
        model=model,
        contents="What is the latest stable Python 3 release version? Answer in 2 concise sentences.",
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
        ),
    )
    print((resp.text or "").strip())

    # Inspect grounding citations if present
    meta = getattr(resp.candidates[0], "grounding_metadata", None) if resp.candidates else None
    chunks = getattr(meta, "grounding_chunks", None) or []
    if chunks:
        print("\nSources cited:")
        for c in chunks[:4]:
            web = getattr(c, "web", None)
            if web:
                print(f"  - {getattr(web, 'title', 'source')}: {getattr(web, 'uri', '')}")
    print()


def demo_code_execution(client, model: str) -> None:
    print("=" * 72)
    print("PART 2: Internal Hosted Tool — Sandboxed Python Code Execution")
    print("=" * 72)

    resp = client.models.generate_content(
        model=model,
        contents=(
            "Using Python code execution, compute the exact final balance of $12,500 invested "
            "at 7.35% annual interest compounded monthly for 9 years, rounded to 2 decimal places."
        ),
        config=types.GenerateContentConfig(
            tools=[types.Tool(code_execution=types.ToolCodeExecution())],
        ),
    )

    for part in resp.candidates[0].content.parts:
        if getattr(part, "executable_code", None):
            print("[Sandbox Executed Code]:\n" + part.executable_code.code.strip())
        elif getattr(part, "code_execution_result", None):
            print("[Sandbox Output]:", part.code_execution_result.output.strip())
        elif getattr(part, "text", None):
            print("[Model Answer]:", part.text.strip())


def main() -> None:
    client = get_client()
    model = get_fast_model()
    demo_google_search(client, model)
    demo_code_execution(client, model)


if __name__ == "__main__":
    main()
