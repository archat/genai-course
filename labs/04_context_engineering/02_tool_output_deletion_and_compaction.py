"""
Module 04 - Lab 02: Stale Tool-Output Deletion & Invariant-Preserving Compaction
================================================================================
Demonstrates:
1. Measuring token bloat caused by bulky stale tool outputs using count_tokens().
2. Recovering tokens immediately via Targeted Deletion (zero extra LLM calls).
3. Running Invariant-Preserving Compaction to condense older turns while keeping
   exact constraints, file paths, and ticket IDs intact.

Run:
    python labs/04_context_engineering/02_tool_output_deletion_and_compaction.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


COMPACTION_SYSTEM = """Compact the older conversation transcript into a concise <compacted_state> block.
You MUST preserve these invariants verbatim:
1. User Goals & Hard Constraints (never drop 'do not modify' rules)
2. Confirmed Decisions
3. Exact Identifiers (file paths, ticket IDs, table names, parameters)
4. Unresolved Errors / Open TODOs
Drop filler chatter and raw log noise."""


def prune_stale_tool_outputs(history: list[dict], keep_last_n: int = 1) -> list[dict]:
    tool_idxs = [i for i, m in enumerate(history) if m["role"] == "tool" and len(m["content"]) > 500]
    to_prune = set(tool_idxs[:-keep_last_n]) if keep_last_n > 0 else set(tool_idxs)
    out = []
    for i, m in enumerate(history):
        if i in to_prune:
            out.append({
                **m,
                "content": f"[CLEARED {len(m['content']):,} chars from tool '{m.get('name', 'tool')}'; conclusions preserved in assistant turn.]",
            })
        else:
            out.append(m)
    return out


def main() -> None:
    client = get_client()
    model = get_fast_model()

    bulky_log = "\n".join(
        f"2026-12-29T10:{i // 60:02d}:{i % 60:02d}Z ERROR payment-api TimeoutError batch=5000 trace=tr-{1000+i}"
        for i in range(180)
    )

    raw_history = [
        {"role": "user", "content": "We are fixing JIRA-4412 in /srv/billing/worker.py. Hard rule: NEVER alter table invoices_v1."},
        {"role": "assistant", "content": "Understood: /srv/billing/worker.py only, and invoices_v1 remains untouched."},
        {"role": "tool", "name": "fetch_error_logs", "content": bulky_log},
        {"role": "assistant", "content": "Logs show 180 TimeoutError failures at batch_size=5000 on payment-api."},
        {"role": "user", "content": "Let's reduce batch_size to 500 and add jittered retries."},
        {"role": "assistant", "content": "Confirmed plan: batch_size=500 + jittered backoff in /srv/billing/worker.py."},
    ]

    raw_text = json.dumps(raw_history)
    pruned_history = prune_stale_tool_outputs(raw_history, keep_last_n=0)
    pruned_text = json.dumps(pruned_history)

    t_raw = client.models.count_tokens(model=model, contents=raw_text).total_tokens or 0
    t_pruned = client.models.count_tokens(model=model, contents=pruned_text).total_tokens or 0

    print("=" * 72)
    print("STEP 1: Targeted Deletion (Stale Tool-Output Clearing)")
    print("=" * 72)
    print(f"  Raw history tokens   : {t_raw:,}")
    print(f"  After tool clearing  : {t_pruned:,} (saved {t_raw - t_pruned:,} tokens with ZERO extra LLM calls!)\n")

    print("=" * 72)
    print("STEP 2: Invariant-Preserving Context Compaction")
    print("=" * 72)
    transcript = "\n".join(f"[{m['role'].upper()}]: {m['content']}" for m in pruned_history)
    resp = client.models.generate_content(
        model=model,
        contents=f"<transcript>\n{transcript}\n</transcript>",
        config=types.GenerateContentConfig(
            system_instruction=COMPACTION_SYSTEM,
            temperature=0.0,
            max_output_tokens=500,
        ),
    )
    compacted = (resp.text or "").strip()
    t_compact = client.models.count_tokens(model=model, contents=compacted).total_tokens or 0
    print(compacted)
    print(f"\n  Compacted state tokens: {t_compact:,}")
    for invariant in ("JIRA-4412", "/srv/billing/worker.py", "invoices_v1", "500"):
        present = invariant in compacted
        print(f"  Invariant check '{invariant}': {'PRESERVED' if present else 'MISSING!'}")


if __name__ == "__main__":
    main()
