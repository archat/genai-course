"""
Module 05 - Lab 02: External (Custom) Tools — Manual Round-Trip & Parallel Tool Calls
=====================================================================================
Demonstrates:
1. Explicit manual tool declarations and execution (no opaque auto-execution).
2. Handling PARALLEL tool calls in a single turn (checking two orders at once).
3. Controlling tool invocation via FunctionCallingConfigMode (AUTO vs. NONE).

Run:
    python labs/05_tools_internal_external/02_external_custom_tools_manual.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


ORDERS_DB = {
    "ORD-101": {"status": "shipped", "carrier": "BlueDart", "eta": "2026-12-31"},
    "ORD-102": {"status": "processing", "carrier": None, "eta": "2027-01-03"},
}


def get_order_status(order_id: str) -> dict:
    key = order_id.strip().upper()
    row = ORDERS_DB.get(key)
    if not row:
        return {"status": "error", "retryable": False, "code": "ORDER_NOT_FOUND", "hint": f"Unknown order '{key}'."}
    return {"status": "ok", "order_id": key, **row}


ORDER_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_order_status",
            description=(
                "Look up live shipping status, carrier, and ETA for one customer order. "
                "Requires an exact order_id formatted like ORD-101."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "order_id": types.Schema(type=types.Type.STRING, description="Exact order ID (e.g., ORD-101)")
                },
                required=["order_id"],
            ),
        )
    ]
)


def main() -> None:
    client = get_client()
    model = get_fast_model()

    print("=" * 72)
    print("PART 1: Explicit Parallel Tool Calling Round-Trip")
    print("=" * 72)

    history = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text="Compare the status and ETA of both ORD-101 and ORD-102.")],
        )
    ]
    config = types.GenerateContentConfig(
        system_instruction="Use tools for live order lookups. Never guess order statuses.",
        tools=[ORDER_TOOL],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.AUTO)
        ),
        temperature=0.0,
    )

    resp1 = client.models.generate_content(model=model, contents=history, config=config)
    history.append(resp1.candidates[0].content)

    calls = resp1.function_calls or []
    print(f"Model requested {len(calls)} tool call(s) in Turn 1:")
    if calls:
        response_parts = []
        for fc in calls:
            args = dict(fc.args or {})
            print(f"  -> Executing locally: {fc.name}({args})")
            obs = get_order_status(**args)
            print(f"     Observation      : {obs}")
            response_parts.append(types.Part.from_function_response(name=fc.name, response=obs))

        history.append(types.Content(role="user", parts=response_parts))
        resp2 = client.models.generate_content(model=model, contents=history, config=config)
        print("\nFinal Grounded Answer:")
        print((resp2.text or "").strip())

    print("\n" + "=" * 72)
    print("PART 2: Forbidding Tools on a Turn (mode=NONE)")
    print("=" * 72)
    no_tool_cfg = types.GenerateContentConfig(
        tools=[ORDER_TOOL],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.NONE)
        ),
        temperature=0.0,
    )
    resp_none = client.models.generate_content(
        model=model,
        contents="Can you check ORD-999 right now?",
        config=no_tool_cfg,
    )
    print("Tool calls emitted:", resp_none.function_calls)
    print("Model reply       :", (resp_none.text or "").strip())


if __name__ == "__main__":
    main()
