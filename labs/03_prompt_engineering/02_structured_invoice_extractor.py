"""
Module 03 - Lab 02: Strict Pydantic Structured Invoice Extractor
================================================================
Demonstrates:
1. Schema-constrained decoding via `response_mime_type="application/json"` +
   `response_schema=InvoiceExtraction`.
2. Using Optional (nullable) fields so missing fields become `null` instead of
   hallucinated placeholder strings.
3. Checking `finish_reason` before parsing and running deterministic Python
   reconciliation on extracted amounts.

Run:
    python labs/03_prompt_engineering/02_structured_invoice_extractor.py
"""

from __future__ import annotations

import sys
from enum import Enum
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


class Currency(str, Enum):
    USD = "USD"
    EUR = "EUR"
    INR = "INR"
    UNKNOWN = "UNKNOWN"


class LineItem(BaseModel):
    description: str
    quantity: int
    unit_price: float


class InvoiceExtraction(BaseModel):
    vendor_name: str
    invoice_number: Optional[str] = Field(default=None, description="Null if not stated.")
    po_number: Optional[str] = Field(default=None, description="Purchase order number, or null if absent.")
    due_date: Optional[str] = Field(default=None, description="ISO YYYY-MM-DD, or null if absent.")
    currency: Currency
    items: list[LineItem]
    subtotal: float
    tax: float
    total: float
    evidence_quote: str = Field(description="Exact short quote from source showing the total.")
    needs_human_review: bool = Field(description="True if any key field is missing or ambiguous.")


def reconcile_invoice(inv: InvoiceExtraction) -> list[str]:
    """Deterministic business-rule checks that JSON Schema alone cannot enforce."""
    warnings: list[str] = []
    items_sum = round(sum(item.quantity * item.unit_price for item in inv.items), 2)
    if abs(items_sum - round(inv.subtotal, 2)) > 0.01:
        warnings.append(f"Line items sum ({items_sum}) != subtotal ({inv.subtotal})")
    expected_total = round(inv.subtotal + inv.tax, 2)
    if abs(expected_total - round(inv.total, 2)) > 0.01:
        warnings.append(f"subtotal + tax ({expected_total}) != total ({inv.total})")
    if inv.po_number is None:
        warnings.append("Missing PO number -> route to manual approval before payment")
    if inv.due_date is None:
        warnings.append("Missing due date -> confirm payment terms")
    return warnings


def main() -> None:
    client = get_client()
    model = get_fast_model()

    raw_invoice = """
    ACME CLOUD SERVICES — Billing Notice
    Invoice #: ACME-2026-441
    Line Items:
      - 2x Managed Vector DB Node @ $120.00 each
      - 1x Enterprise Support Add-on @ $60.00
    Subtotal: $300.00 | Tax (9%): $27.00 | Grand Total: $327.00 USD
    Note: Due date and PO reference were not provided on this draft notice.
    """

    resp = client.models.generate_content(
        model=model,
        contents=f"Extract structured invoice data from:\n<invoice>\n{raw_invoice}\n</invoice>",
        config=types.GenerateContentConfig(
            system_instruction=(
                "Extract ONLY explicitly stated facts from <invoice>. "
                "Return null for any optional field not stated—never fabricate values."
            ),
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=InvoiceExtraction,
        ),
    )

    finish = resp.candidates[0].finish_reason
    if str(finish).endswith("MAX_TOKENS"):
        print("[ERROR] Response truncated by MAX_TOKENS!", file=sys.stderr)
        sys.exit(1)

    invoice = InvoiceExtraction.model_validate_json(resp.text)
    print("=== Validated Pydantic Extraction ===")
    print(invoice.model_dump_json(indent=2))

    print("\n=== Deterministic Business-Rule Audit ===")
    findings = reconcile_invoice(invoice)
    if not findings:
        print("  [OK] All arithmetic and required business checks passed.")
    else:
        for item in findings:
            print(f"  [FLAG] {item}")


if __name__ == "__main__":
    main()
