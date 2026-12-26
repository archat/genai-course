"""
Module 01 - Lab 01: Tokenization, Streaming & TTFT / TPOT Latency Benchmark
===========================================================================
Demonstrates:
1. Counting tokens across English prose, pretty vs. compact JSON, Python code,
   and non-English text using client.models.count_tokens().
2. Measuring Blocking latency vs. Streaming TTFT (Time-to-First-Token) and
   TPOT (Time-Per-Output-Token).
3. Reading exact token usage_metadata (input, thinking/thoughts, output).

Run:
    python labs/01_llm_fundamentals/01_tokens_and_latency.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


def demo_token_counting(client, model: str) -> None:
    print("=" * 72)
    print("PART 1: Tokenization Economics Across Input Formats")
    print("=" * 72)

    sample_record = {
        "order_id": "ORD-2026-994812",
        "customer_tier": "enterprise",
        "items": [
            {"sku": "GPU-A100", "qty": 4, "unit_price_usd": 1250.50},
            {"sku": "NET-400G", "qty": 2, "unit_price_usd": 420.00},
        ],
        "expedited_shipping": True,
    }

    samples = {
        "English prose": (
            "Large language models process subword tokens in two distinct GPU phases: "
            "a parallel prefill stage and a serial autoregressive decode stage."
        ),
        "Pretty JSON (indented)": json.dumps(sample_record, indent=4),
        "Compact JSON (minified)": json.dumps(sample_record, separators=(",", ":")),
        "Python code": (
            "def compute_tpot_ms(total_s: float, ttft_s: float, out_tokens: int) -> float:\n"
            "    return ((total_s - ttft_s) / max(out_tokens, 1)) * 1000.0\n"
        ),
        "Multilingual (Hindi)": (
            "बड़े भाषा मॉडल टेक्स्ट को टोकन में विभाजित करते हैं और अगले टोकन की भविष्यवाणी करते हैं।"
        ),
    }

    print(f"{'Format':<28} {'Chars':>8} {'Tokens':>8} {'Chars/Token':>13}")
    print("-" * 62)
    for label, text in samples.items():
        res = client.models.count_tokens(model=model, contents=text)
        toks = res.total_tokens or 0
        ratio = len(text) / toks if toks else 0.0
        print(f"{label:<28} {len(text):>8} {toks:>8} {ratio:>13.2f}")
    print()


def demo_blocking_vs_streaming(client, model: str) -> None:
    prompt = (
        "Explain the difference between Prefill (TTFT) and Decode (TPOT) in LLM inference "
        "in 5 concise bullet points for a backend engineer."
    )

    print("=" * 72)
    print(f"PART 2: Blocking vs. Streaming Latency (model={model})")
    print("=" * 72)

    # 1. Blocking call
    t0 = time.perf_counter()
    resp = client.models.generate_content(model=model, contents=prompt)
    blocking_total = time.perf_counter() - t0
    usage = resp.usage_metadata
    print(f"[Blocking ] Wait until user sees anything (TTFT == Total): {blocking_total:.2f}s")
    if usage:
        print(
            f"            Tokens -> input={usage.prompt_token_count}, "
            f"thinking={getattr(usage, 'thoughts_token_count', 0) or 0}, "
            f"output={usage.candidates_token_count}"
        )

    # 2. Streaming call
    print("\n[Streaming] Receiving chunks live:\n")
    t0 = time.perf_counter()
    ttft: float | None = None
    last_usage = None

    for chunk in client.models.generate_content_stream(model=model, contents=prompt):
        if chunk.text:
            if ttft is None:
                ttft = time.perf_counter() - t0
            print(chunk.text, end="", flush=True)
        if chunk.usage_metadata:
            last_usage = chunk.usage_metadata

    stream_total = time.perf_counter() - t0
    print("\n")

    ttft = ttft or stream_total
    out_tokens = (last_usage.candidates_token_count or 0) if last_usage else 0
    think_tokens = (getattr(last_usage, "thoughts_token_count", 0) or 0) if last_usage else 0
    in_tokens = (last_usage.prompt_token_count or 0) if last_usage else 0
    decode_time = max(stream_total - ttft, 0.001)
    tpot_ms = (decode_time / out_tokens * 1000.0) if out_tokens else 0.0
    tps = (out_tokens / decode_time) if out_tokens else 0.0

    print("-" * 72)
    print(f"  TTFT (Time-to-First-Token) : {ttft:.2f}s")
    print(f"  Total Stream Latency       : {stream_total:.2f}s")
    print(f"  Input Tokens               : {in_tokens}")
    print(f"  Thinking Tokens            : {think_tokens}")
    print(f"  Visible Output Tokens      : {out_tokens}")
    print(f"  Effective TPOT             : {tpot_ms:.1f} ms/token ({tps:.1f} tokens/sec)")
    print("-" * 72)


def main() -> None:
    client = get_client()
    model = get_fast_model()
    demo_token_counting(client, model)
    demo_blocking_vs_streaming(client, model)


if __name__ == "__main__":
    main()
