"""
Module 01 - Lab 02: Sampling Controls, finish_reason & Thinking Budgets
=======================================================================
Demonstrates:
1. Temperature variance: temperature=0.0 vs. temperature=1.2 across repeated calls.
2. Detecting silent truncation via finish_reason (MAX_TOKENS vs. STOP).
3. Controlling test-time reasoning with ThinkingConfig (thinking_budget=0 vs. enabled)
   and inspecting thinking tokens vs. latency & accuracy.

Run:
    python labs/01_llm_fundamentals/02_sampling_and_thinking.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


def demo_temperature(client, model: str) -> None:
    print("=" * 72)
    print("EXPERIMENT A: Temperature 0.0 (Focused) vs. 1.2 (Creative)")
    print("=" * 72)
    prompt = "Invent a 3-word codename for an enterprise AI security gateway. Reply with ONLY the codename."

    for temp in (0.0, 1.2):
        outputs = []
        for _ in range(3):
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temp,
                    max_output_tokens=20,
                ),
            )
            outputs.append((resp.text or "").strip())
        print(f"  temperature={temp:<3} -> {outputs}")
    print()


def demo_truncation_detection(client, model: str) -> None:
    print("=" * 72)
    print("EXPERIMENT B: Catching Silent Truncation (finish_reason == MAX_TOKENS)")
    print("=" * 72)
    prompt = (
        "Return a valid JSON object listing 5 cloud providers (Google, AWS, Azure, Anthropic, OpenAI) "
        "with each provider's flagship model family and managed agent platform."
    )

    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=60,  # Intentionally too small to trigger truncation
        ),
    )

    candidate = resp.candidates[0]
    finish_reason = candidate.finish_reason
    print(f"  finish_reason : {finish_reason}")
    print(f"  raw output    : {(resp.text or '').strip()!r}")

    if str(finish_reason).endswith("MAX_TOKENS"):
        print("  [GUARD TRIGGERED] Output was truncated! Never pass this to json.loads().")
    else:
        print("  Output completed normally.")
    print()


def demo_thinking_budget(client, model: str) -> None:
    print("=" * 72)
    print("EXPERIMENT C: Thinking Budget Trade-Off (Latency & Tokens vs. Accuracy)")
    print("=" * 72)

    puzzle = (
        "A microservices pipeline has 3 sequential stages: A (40ms), B (120ms), and C (60ms). "
        "Stage B makes 2 parallel LLM calls of 120ms each; we cache 1 of them to 10ms, while "
        "the other remains 120ms. What is the new end-to-end latency of A -> B -> C? "
        "Give a 2-sentence explanation and the final number in ms."
    )
    # Correct answer: 40 + max(10, 120) + 60 = 220ms (parallel stage B is still bottlenecked by 120ms!)

    for label, budget in (("Thinking Disabled (budget=0)", 0), ("Thinking Enabled (budget=1024)", 1024)):
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(
                model=model,
                contents=puzzle,
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_budget=budget),
                ),
            )
            elapsed = time.perf_counter() - t0
            usage = resp.usage_metadata
            think_toks = getattr(usage, "thoughts_token_count", 0) or 0 if usage else 0
            out_toks = (usage.candidates_token_count or 0) if usage else 0
            print(f"\n--- {label} ---")
            print(f"  Latency: {elapsed:.2f}s | Thinking tokens: {think_toks} | Output tokens: {out_toks}")
            print(f"  Answer : {(resp.text or '').strip()}")
        except Exception as exc:
            print(f"\n--- {label} ---")
            print(f"  Note: Current model '{model}' returned: {exc}")
            print("  (Some models use thinking_level or fixed thinking; check 00_discover_models.py)")


def main() -> None:
    client = get_client()
    model = get_fast_model()
    print(f"Running Module 01 Lab 02 with model: {model}\n")
    demo_temperature(client, model)
    demo_truncation_detection(client, model)
    demo_thinking_budget(client, model)


if __name__ == "__main__":
    main()
