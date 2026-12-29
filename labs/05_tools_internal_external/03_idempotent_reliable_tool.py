"""
Module 05 - Lab 03: Idempotent Write Tool & Structured Error Recovery
=====================================================================
Demonstrates:
1. A state-mutating `issue_refund` tool guarded by Pydantic argument validation,
   a deterministic $50.00 auto-refund ceiling, and an idempotency ledger.
2. Proving that retrying the same idempotency key deduplicates safely instead of
   double-charging.
3. Feeding a sanitized structured error back to Gemini when a user requests a
   refund above the $50 policy ceiling so the model escalates gracefully.

Run:
    python labs/05_tools_internal_external/03_idempotent_reliable_tool.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from pydantic import BaseModel, Field, ValidationError
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


PROCESSED_REFUNDS: dict[str, dict] = {}


class RefundInput(BaseModel):
    order_id: str = Field(pattern=r"^ORD-\d+$", description="Order ID matching ORD-NNN")
    amount_usd: float = Field(gt=0.0, le=50.0, description="Refund amount in USD (auto-cap: $50)")
    idempotency_key: str = Field(min_length=6, description="Unique deterministic deduplication key")


def execute_issue_refund(raw_args: dict) -> dict:
    try:
        req = RefundInput.model_validate(raw_args)
    except ValidationError as exc:
        return {
            "status": "error",
            "retryable": False,
            "code": "POLICY_OR_VALIDATION_ERROR",
            "hint": f"{exc.errors()[0]['msg']}. Refunds above $50.00 must be escalated to a human supervisor.",
        }

    if req.idempotency_key in PROCESSED_REFUNDS:
        return {**PROCESSED_REFUNDS[req.idempotency_key], "deduplicated": True}

    receipt = {
        "status": "ok",
        "refund_id": f"RF-{1001 + len(PROCESSED_REFUNDS)}",
        "order_id": req.order_id,
        "amount_usd": req.amount_usd,
        "deduplicated": False,
    }
    PROCESSED_REFUNDS[req.idempotency_key] = receipt
    return receipt


REFUND_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="issue_refund",
            description=(
                "Issue a customer refund for an eligible order. Automated refunds are strictly "
                "capped at $50.00 USD; higher amounts must be escalated to human support."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "order_id": types.Schema(type=types.Type.STRING, description="Order ID like ORD-101"),
                    "amount_usd": types.Schema(type=types.Type.NUMBER, description="Refund amount in USD"),
                    "idempotency_key": types.Schema(type=types.Type.STRING, description="Deterministic key like refund-ORD-101"),
                },
                required=["order_id", "amount_usd", "idempotency_key"],
            ),
        )
    ]
)


def run_refund_flow(client, model: str, user_prompt: str) -> None:
    print("-" * 72)
    print(f"User: {user_prompt}")
    history = [types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])]
    config = types.GenerateContentConfig(
        system_instruction="You are a billing assistant. Use issue_refund when appropriate and respect policy errors.",
        tools=[REFUND_TOOL],
        temperature=0.0,
    )

    resp1 = client.models.generate_content(model=model, contents=history, config=config)
    history.append(resp1.candidates[0].content)

    if resp1.function_calls:
        parts = []
        for fc in resp1.function_calls:
            args = dict(fc.args or {})
            print(f"  [Tool Call] {fc.name}({args})")
            obs = execute_issue_refund(args)
            print(f"  [Tool Resp] {obs}")
            parts.append(types.Part.from_function_response(name=fc.name, response=obs))
        history.append(types.Content(role="user", parts=parts))
        resp2 = client.models.generate_content(model=model, contents=history, config=config)
        print(f"Assistant: {(resp2.text or '').strip()}")
    else:
        print(f"Assistant (no tool call): {(resp1.text or '').strip()}")


def main() -> None:
    print("=" * 72)
    print("PART 1: Deterministic Idempotency Proof (Local Ledger)")
    print("=" * 72)
    r1 = execute_issue_refund({"order_id": "ORD-101", "amount_usd": 25.0, "idempotency_key": "refund-ORD-101-claim1"})
    r2 = execute_issue_refund({"order_id": "ORD-101", "amount_usd": 25.0, "idempotency_key": "refund-ORD-101-claim1"})
    print("  1st execution:", r1)
    print("  Retry (same key):", r2)
    assert r1["refund_id"] == r2["refund_id"] and r2["deduplicated"] is True

    print("\n" + "=" * 72)
    print("PART 2: End-to-End LLM Tool Calls (Allowed vs. Policy-Blocked)")
    print("=" * 72)
    client = get_client()
    model = get_fast_model()
    run_refund_flow(client, model, "Please refund $30 for my damaged item on order ORD-205 (key: refund-ORD-205-c1).")
    run_refund_flow(client, model, "Please refund $450 immediately for order ORD-206 (key: refund-ORD-206-c1).")


if __name__ == "__main__":
    main()
