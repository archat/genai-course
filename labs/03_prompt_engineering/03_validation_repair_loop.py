"""
Module 03 - Lab 03: Semantic Post-Validation & Bounded Repair Retry Loop
========================================================================
Demonstrates:
1. A Pydantic `@model_validator` enforcing a cross-field business rule
   (`subtotal + tax == total`) that JSON Schema grammar alone cannot check.
2. A bounded repair loop (max 2 attempts) that feeds the exact validation error
   back to the model.
3. Clean escalation to a Human Review fallback when the source document itself
   contains an irreconcilable math discrepancy.

Run:
    python labs/03_prompt_engineering/03_validation_repair_loop.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from pydantic import BaseModel, ValidationError, model_validator
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


class ReconciledInvoice(BaseModel):
    vendor_name: str
    subtotal: float
    tax: float
    total: float

    @model_validator(mode="after")
    def verify_math(self) -> "ReconciledInvoice":
        expected = round(self.subtotal + self.tax, 2)
        if abs(expected - round(self.total, 2)) > 0.01:
            raise ValueError(
                f"Arithmetic mismatch: subtotal ({self.subtotal}) + tax ({self.tax}) = "
                f"{expected}, but total is {self.total}."
            )
        return self


def extract_with_bounded_repair(client, model: str, raw_doc: str, max_attempts: int = 2) -> ReconciledInvoice | None:
    history = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=f"Extract vendor_name, subtotal, tax, and total:\n<doc>\n{raw_doc}\n</doc>")],
        )
    ]
    config = types.GenerateContentConfig(
        system_instruction=(
            "Extract exact numbers stated in <doc>. Never invent numbers to force math to match; "
            "only correct genuine extraction mistakes if you misread the text."
        ),
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=ReconciledInvoice,
    )

    for attempt in range(1, max_attempts + 1):
        resp = client.models.generate_content(model=model, contents=history, config=config)
        try:
            return ReconciledInvoice.model_validate_json(resp.text)
        except ValidationError as exc:
            msg = exc.errors()[0]["msg"]
            print(f"  [Attempt {attempt}/{max_attempts}] Semantic validation failed: {msg}")
            if attempt < max_attempts:
                history.append(resp.candidates[0].content)
                history.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=f"Validation failed: {msg}. Re-check <doc> carefully for any misread digit."
                            )
                        ],
                    )
                )

    print("  [ESCALATE] Exhausted repair attempts -> routing document to Human Review Queue.")
    return None


def main() -> None:
    client = get_client()
    model = get_fast_model()

    samples = {
        "Clean Invoice (Should Pass)": (
            "Vendor: Nimbus Labs | Subtotal: $200.00 | Tax: $18.00 | Total Due: $218.00"
        ),
        "Source Document Has Real Math Error (Should Escalate Safely)": (
            "Vendor: Glitchy Supplies | Subtotal: $200.00 | Tax: $18.00 | Total Due: $250.00"
        ),
    }

    for title, doc in samples.items():
        print("=" * 72)
        print(title)
        print("=" * 72)
        result = extract_with_bounded_repair(client, model, doc, max_attempts=2)
        if result:
            print("  [PASS]", result.model_dump_json())
        print()


if __name__ == "__main__":
    main()
