# Module 04: Context Window Engineering — History, Compaction, Deletion & Caching

> [!NOTE]
> **Track:** Track 1 (Beginner) | **Journey:** Plain-English Intuition → Hands-On Development → Architecture & Production Thinking  
> **Official Certification Alignment:** Anthropic CCAR-F Domain 5 (*Context Management & Reliability*, 15%) · Anthropic CCAR-P v1.1 Domain 2 (*Claude Models, Prompting, and Context Engineering*, 13%) · AWS AIP-C01 Domain 4 (*Operational Efficiency and Optimization*, 12%) · Google Cloud Generative AI Leader Domain 3  
> **Companion Scripts:** `labs/04_context_engineering/` (plus complete copy-paste-and-run examples directly below)

## What You Will Learn

Modern industry engineering has shifted from *prompt engineering* (writing one good prompt) to **Context Engineering**: curating the exact set of tokens inside the model's context window on every single turn of a multi-turn conversation or long-running agent.

This module takes you step-by-step through three progressive stages:

1. **[Stage 1 — Plain-English Intuition](#stage-1-plain-english-intuition):** Why chat history grows quadratically in cost, what **Context Rot** (attention budget decay) is, and the five core techniques—**Sliding-Window Deletion**, **Stale Tool-Output Clearing**, **Invariant-Preserving Compaction**, **Progressive Disclosure**, and **Prompt Caching**.
2. **[Stage 2 — Hands-On Development](#stage-2-hands-on-development):** Copy-paste-and-run Python examples across **Google GenAI (Gemini)**, **Anthropic (Claude)**, **OpenAI**, and **LangChain** implementing token-budgeted history with pinned facts, stale tool-output deletion, invariant-preserving compaction, and Prompt Caching.
3. **[Stage 3 — Architecture & Production Thinking](#stage-3-architecture-and-production-thinking):** Cache-friendly context ordering, cross-vendor Prompt Caching mechanics & cost trade-offs, choosing Deletion vs. Compaction vs. Caching vs. RAG, and 3 Architect certification scenarios.

---

:::stage 1 | Plain-English Intuition
Understand why blindly appending every message to chat history eventually breaks both your budget and your model's accuracy—and learn the five levers used to keep context clean.
:::

## 1. Why Multi-Turn History Becomes Expensive & Noisy

Remember from Module 02 that on every turn of a conversation, the model must process the accumulated history again during Prefill:
- **Turn 1:** sends `1,000` tokens
- **Turn 2:** sends `1,000 + 1,000 = 2,000` tokens
- **Turn 3:** sends `3,000` tokens
- **Turn 20:** sends `20,000` tokens — and your **cumulative input tokens** across 20 turns are `1k + 2k + ... + 20k = 210,000` tokens (quadratic growth: roughly $\frac{N(N+1)}{2} \times \text{tokens per turn}$)!

Even worse, cost is only half the problem.

### Attention Budget & Context Rot
Think of the context window as a finite **attention budget**:
- **Context Rot:** As irrelevant debugging chatter, 5,000-line log dumps, superseded drafts, and stale tool JSON pile up, the signal-to-noise ratio drops. Even models with 200K–1M+ advertised context windows show measurably weaker recall and instruction adherence when key facts are buried in the middle of massive noisy prompts ("lost-in-the-middle" effect).
- **Long-Context Pricing Tiers:** On several commercial models, crossing a threshold (for example, >128K or >200K input tokens in a single call) triggers a **higher per-token price tier** for the entire request!

### The Five Core Context Engineering Levers

| Technique | What It Does | Strengths | Risks / Trade-Offs |
| :--- | :--- | :--- | :--- |
| **1. Hard Deletion (Sliding Window)** | Drops the oldest turns once history exceeds a token or turn limit (e.g., keep last 10 turns). | Zero extra LLM calls, instant, predictable latency. | Silently drops early user goals/constraints unless you maintain a **Pinned Facts Block**. |
| **2. Targeted Deletion (Stale Tool / Thinking Clearing)** | Replaces bulky *old* tool outputs (e.g., 15 KB raw API JSON or stack traces) with short placeholders once the assistant has already summarized them. | **Huge token savings** in agent loops without losing conversational continuity. | If the user later asks for a raw field that was cleared, the agent must re-call the tool. |
| **3. Context Compaction (Lossy Summarization)** | Uses an LLM call to condense older turns into a compact structured checkpoint before context rot sets in. | Preserves long-horizon narrative & decisions across 50–200+ turns. | **Lossy!** Naive summaries drop file paths, exact IDs, or constraints unless you enforce an **invariant-preservation checklist**. |
| **4. Progressive Disclosure (Just-in-Time Loading)** | Starts with a lightweight table of contents / index instead of dumping 50 docs upfront; loads full content only when needed. | Keeps baseline prompt small, fast, and focused (the core pattern behind Agent Skills & Code Agents). | Requires tool calls (1 extra round-trip) when deep details are needed. |
| **5. Prompt Caching (KV-Cache Prefix Reuse)** | Reuses precomputed Prefill KV states across requests that share an exact identical prefix. | Large input-read discounts (commonly ~50%–90% on cache hits) and lower TTFT. | Requires exact byte-identical prefix above minimum token threshold; dynamic values at the top bust the cache! |

### Quick Knowledge Check (Beginner Checkpoint)

Test your intuition before writing context-management code:

**1. Why does a 20-turn chatbot conversation cost far more than 20× a single-turn call?**
<details>
<summary>Check Answer & Explanation</summary>

Because on each turn, the model re-reads the entire accumulated conversation history during Prefill (`1 + 2 + 3 + ... + 20`), so total input tokens grow **quadratically** with the number of turns unless you bound history with deletion/compaction and reuse prefixes with Prompt Caching.

</details>

**2. Your agent called a database tool on Turn 2 that returned 20 KB of raw JSON rows, and the assistant already summarized the answer on Turn 2. By Turn 8, what is usually the safest first step to shrink the context window?**
<details>
<summary>Check Answer & Explanation</summary>

**Targeted Deletion (Stale Tool-Output Clearing).** Replace the bulky 20 KB raw JSON from Turn 2 with a concise stub (e.g., `"[Cleared 20 KB raw query output; key findings preserved in assistant turn 2]"`). You recover thousands of tokens immediately with zero extra LLM calls and without erasing the user's early goals or the assistant's conclusions.

</details>

**3. A developer puts `Current time: {datetime.now().isoformat()}` on line 1 of the system prompt and enables Prompt Caching. Why is their cache hit rate 0%?**
<details>
<summary>Check Answer & Explanation</summary>

Prompt Caching relies on **exact prefix matching** from the very first token of the request. Changing even a single timestamp character on line 1 alters the prefix hash on every single request, invalidating the entire cached KV prefix! Always put static rules, tool schemas, and reference docs first, and place per-request timestamps or dynamic metadata at the *end* (in the latest user turn).

</details>

---

:::stage 2 | Hands-On Development
Build practical context managers in Python: sliding-window deletion with pinned facts, stale tool-output clearing, invariant-preserving compaction, and Prompt Caching. All examples load keys via `python-dotenv`.
:::

## 2. Token-Budgeted Sliding Window + Pinned Facts Block

Never use a blind sliding window that forgets critical constraints from Turn 1. Keep a **Pinned Facts Block** separate from the rolling turn window so deleting old turns never erases core user requirements.

:::tabs
@tab Google GenAI (Gemini)
**Install:** `pip install google-genai python-dotenv`

```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()
model_id = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash")

class WindowedChatManager:
    def __init__(self, system_policy: str, pinned_facts: list[str], max_recent_messages: int = 6):
        self.system_policy = system_policy
        self.pinned_facts = pinned_facts
        self.max_recent_messages = max_recent_messages
        self.history: list[types.Content] = []

    def _build_system_instruction(self) -> str:
        facts_block = "\n".join(f"- {f}" for f in self.pinned_facts)
        return f"{self.system_policy}\n\n<pinned_facts>\n{facts_block}\n</pinned_facts>"

    def _trim_history(self) -> None:
        # Keep only the most recent N messages (always starting on a 'user' turn)
        if len(self.history) > self.max_recent_messages:
            self.history = self.history[-self.max_recent_messages:]
            while self.history and self.history[0].role != "user":
                self.history.pop(0)

    def send(self, user_text: str) -> str:
        self.history.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text)]))
        self._trim_history()
        resp = client.models.generate_content(
            model=model_id,
            contents=self.history,
            config=types.GenerateContentConfig(
                system_instruction=self._build_system_instruction(),
                temperature=0.2,
            ),
        )
        self.history.append(resp.candidates[0].content)
        return (resp.text or "").strip()

mgr = WindowedChatManager(
    system_policy="You are a concise cloud architect. Answer in 2 sentences.",
    pinned_facts=["Target cloud: GCP", "Database: PostgreSQL", "Strict rule: Zero Data Retention required"],
    max_recent_messages=4,
)
print("Turn 1:", mgr.send("Suggest a managed container runtime for our Python API."))
print("Turn 2:", mgr.send("Remember our strict compliance rule—what DB vector option fits best?"))
```

@tab Anthropic (Claude)
```python
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
model_id = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")

pinned_facts = "- Target cloud: GCP\n- Database: PostgreSQL\n- Strict rule: Zero Data Retention required"
system_prompt = f"You are a concise cloud architect (2 sentences max).\n\n<pinned_facts>\n{pinned_facts}\n</pinned_facts>"

messages: list[dict] = []
MAX_RECENT = 4

def send(user_text: str) -> str:
    global messages
    messages.append({"role": "user", "content": user_text})
    if len(messages) > MAX_RECENT:
        messages = messages[-MAX_RECENT:]
        # Anthropic requires messages to begin with a 'user' turn
        while messages and messages[0]["role"] != "user":
            messages.pop(0)

    resp = client.messages.create(
        model=model_id, max_tokens=200, temperature=0.2, system=system_prompt, messages=messages
    )
    reply = resp.content[0].text.strip()
    messages.append({"role": "assistant", "content": reply})
    return reply

print("Turn 1:", send("Suggest a managed container runtime for our Python API."))
print("Turn 2:", send("What DB vector option fits our stack?"))
```

@tab OpenAI
```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
model_id = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

pinned_facts = "- Target cloud: GCP\n- Database: PostgreSQL\n- Strict rule: Zero Data Retention required"
instructions = f"You are a concise cloud architect (2 sentences max).\n\n<pinned_facts>\n{pinned_facts}\n</pinned_facts>"

history: list[dict] = []
MAX_RECENT = 4

def send(user_text: str) -> str:
    global history
    history.append({"role": "user", "content": user_text})
    if len(history) > MAX_RECENT:
        history = history[-MAX_RECENT:]
        while history and history[0]["role"] != "user":
            history.pop(0)

    resp = client.responses.create(
        model=model_id, instructions=instructions, input=history, store=False, temperature=0.2
    )
    reply = resp.output_text.strip()
    history.append({"role": "assistant", "content": reply})
    return reply

print("Turn 1:", send("Suggest a managed container runtime for our Python API."))
print("Turn 2:", send("What DB vector option fits our stack?"))
```

@tab LangChain
```python
import os
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.2,
)

system_msg = SystemMessage(
    content=(
        "You are a concise cloud architect (2 sentences max).\n\n"
        "<pinned_facts>\n- Target cloud: GCP\n- Database: PostgreSQL\n</pinned_facts>"
    )
)

history = [
    system_msg,
    HumanMessage(content="Old turn 1"),
    AIMessage(content="Old reply 1"),
    HumanMessage(content="Old turn 2"),
    AIMessage(content="Old reply 2"),
    HumanMessage(content="What vector extension fits our PostgreSQL DB?"),
]

# Built-in LangChain trimmer keeps the SystemMessage and trims oldest turns cleanly
trimmed = trim_messages(
    history,
    max_tokens=4,
    token_counter=len,  # Count by messages here (or pass a real token counter function)
    strategy="last",
    include_system=True,
    start_on="human",
)

print("Kept messages:", len(trimmed))
print("Reply:", llm.invoke(trimmed).content.strip())
```
:::

---

## 3. Targeted Deletion: Clearing Stale Bulky Tool Outputs

In tool-calling workflows, **70%–90% of context bloat** usually comes from huge old tool responses (database dumps, HTML scrapes, build logs). Deleting stale payloads—while keeping the most recent tool outputs and the assistant's conclusions—dramatically extends context life with **zero extra LLM calls**.

```python
# Provider-agnostic pure-Python utility (works before sending history to ANY SDK!)
def prune_stale_tool_outputs(
    messages: list[dict],
    keep_last_n_tool_results: int = 2,
    max_chars_before_prune: int = 800,
) -> list[dict]:
    """Replace old, bulky tool outputs with compact stubs while keeping recent ones intact."""
    tool_indices = [
        idx for idx, msg in enumerate(messages)
        if msg.get("role") == "tool" and len(str(msg.get("content", ""))) > max_chars_before_prune
    ]
    to_prune = set(tool_indices[:-keep_last_n_tool_results]) if keep_last_n_tool_results > 0 else set(tool_indices)

    cleaned: list[dict] = []
    for idx, msg in enumerate(messages):
        if idx in to_prune:
            raw_len = len(str(msg.get("content", "")))
            tool_name = msg.get("name", "tool")
            cleaned.append({
                **msg,
                "content": (
                    f"[CLEARED STALE OUTPUT: {raw_len:,} chars from '{tool_name}'. "
                    "Key conclusions remain in subsequent assistant turns; re-call tool if raw rows are needed.]"
                ),
            })
        else:
            cleaned.append(msg)
    return cleaned

# Quick standalone test you can run immediately (no API key needed!):
sample_history = [
    {"role": "user", "content": "Fetch all error logs from yesterday."},
    {"role": "tool", "name": "fetch_logs", "content": "ERROR line...\n" * 400},  # ~5,600 chars
    {"role": "assistant", "content": "Found 3 timeout spikes on payment-api at 14:05 UTC."},
    {"role": "user", "content": "Now check current CPU usage."},
    {"role": "tool", "name": "get_metrics", "content": '{"cpu_pct": 42.1, "mem_pct": 61.0}'},
    {"role": "assistant", "content": "CPU is healthy at 42.1%."},
]

pruned = prune_stale_tool_outputs(sample_history, keep_last_n_tool_results=0)
print("Before chars:", sum(len(m["content"]) for m in sample_history))
print("After  chars:", sum(len(m["content"]) for m in pruned))
print("Pruned stub :", pruned[1]["content"])
```

> [!TIP]
> **Native Server-Side Context Editing:** Some providers (such as Anthropic's context-editing features in the Messages API / Agent SDK) also offer built-in server-side clearing of stale tool results and old thinking blocks. Whether executed client-side in your harness or server-side, the principle is identical: **delete bulky raw observations once distilled, never blindly delete user constraints**.

---

## 4. Invariant-Preserving Context Compaction

When conversations run for 30–100+ turns, deletion alone isn't enough—you need **Compaction**: summarizing older turns into a dense `<compacted_state>` block **using an explicit invariant checklist** so critical facts are never lost.

:::tabs
@tab Google GenAI (Gemini)
```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()
model_id = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash")

COMPACTION_PROMPT = """Compact the older conversation transcript below into a concise structured state block.
You MUST preserve these invariants verbatim (do not drop or paraphrase IDs/paths):
1. User Goals & Hard Constraints (e.g., forbidden actions, compliance rules)
2. Confirmed Decisions & Architecture Choices
3. Exact Identifiers (file paths, ticket IDs, order numbers, model IDs)
4. Unresolved Errors or Open TODOs

Drop chit-chat, dead-end debugging steps, and redundant explanations.
Output valid Markdown under <compacted_state>...</compacted_state>."""

def compact_turns(older_turns: list[dict]) -> str:
    transcript = "\n".join(f"[{m['role'].upper()}]: {m['content']}" for m in older_turns)
    resp = client.models.generate_content(
        model=model_id,
        contents=f"<transcript>\n{transcript}\n</transcript>",
        config=types.GenerateContentConfig(
            system_instruction=COMPACTION_PROMPT,
            temperature=0.0,
            max_output_tokens=600,
        ),
    )
    return (resp.text or "").strip()

old_chat = [
    {"role": "user", "content": "We are migrating service billing-api (repo: /srv/billing). Never alter table invoices_v1 directly."},
    {"role": "assistant", "content": "Understood—we will keep invoices_v1 read-only and create a migration view."},
    {"role": "user", "content": "Ticket JIRA-4412 failed with TimeoutError on batch size 5000. Let's test batch size 500 next."},
    {"role": "assistant", "content": "Agreed: drop batch size to 500 and add exponential backoff for JIRA-4412."},
]

print(compact_turns(old_chat))
```

@tab Anthropic (Claude)
```python
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
model_id = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")

COMPACTION_PROMPT = """Compact the older conversation transcript into a concise <compacted_state> block.
You MUST preserve verbatim:
1. User Goals & Hard Constraints
2. Confirmed Decisions
3. Exact Identifiers (file paths, ticket IDs, table names)
4. Open Errors / TODOs
Drop chit-chat and dead-end debugging steps."""

old_chat = [
    {"role": "user", "content": "We are migrating billing-api (/srv/billing). Never alter table invoices_v1 directly."},
    {"role": "assistant", "content": "Understood—invoices_v1 stays read-only."},
    {"role": "user", "content": "Ticket JIRA-4412 failed with TimeoutError at batch size 5000. Let's try 500 next."},
]

transcript = "\n".join(f"[{m['role'].upper()}]: {m['content']}" for m in old_chat)
resp = client.messages.create(
    model=model_id,
    max_tokens=600,
    temperature=0.0,
    system=COMPACTION_PROMPT,
    messages=[{"role": "user", "content": f"<transcript>\n{transcript}\n</transcript>"}],
)
print(resp.content[0].text.strip())
```

@tab OpenAI
```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
model_id = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

COMPACTION_PROMPT = """Compact the older conversation transcript into a concise <compacted_state> block.
You MUST preserve verbatim:
1. User Goals & Hard Constraints
2. Confirmed Decisions
3. Exact Identifiers (file paths, ticket IDs, table names)
4. Open Errors / TODOs
Drop chit-chat and dead-end debugging steps."""

old_chat = [
    {"role": "user", "content": "We are migrating billing-api (/srv/billing). Never alter table invoices_v1 directly."},
    {"role": "assistant", "content": "Understood—invoices_v1 stays read-only."},
    {"role": "user", "content": "Ticket JIRA-4412 failed with TimeoutError at batch size 5000. Let's try 500 next."},
]

transcript = "\n".join(f"[{m['role'].upper()}]: {m['content']}" for m in old_chat)
resp = client.responses.create(
    model=model_id,
    temperature=0.0,
    max_output_tokens=600,
    instructions=COMPACTION_PROMPT,
    input=f"<transcript>\n{transcript}\n</transcript>",
)
print(resp.output_text.strip())
```

@tab LangChain
```python
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.0,
)

compaction_rules = (
    "Compact the transcript into <compacted_state>. Preserve verbatim: "
    "(1) Hard constraints, (2) Decisions, (3) Exact IDs/paths/table names, (4) Open TODOs."
)
transcript = (
    "[USER]: Migrating /srv/billing. Never alter table invoices_v1.\n"
    "[USER]: JIRA-4412 timed out at batch=5000; test batch=500 next."
)

summary = llm.invoke([
    SystemMessage(content=compaction_rules),
    HumanMessage(content=f"<transcript>\n{transcript}\n</transcript>"),
])
print(summary.content.strip())
```
:::

---

## 5. Prompt Caching in Practice (Implicit vs. Explicit)

Prompt Caching stores the prefilled KV states of your **static prefix** (system rules + tools + large docs) so follow-up calls reuse them at heavily discounted cache-read rates and lower TTFT.

:::tabs
@tab Google GenAI (Gemini)
```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()
model_id = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash")

# Gemini supports BOTH:
# 1) Implicit Caching (automatic on supported Gemini 2.5+ models when identical prefixes
#    exceed the model's minimum threshold, e.g., 1,024-2,048+ tokens—put static content FIRST!)
# 2) Explicit Context Caching via client.caches.create() for guaranteed reuse over a TTL
#    (note: explicit caching incurs storage fees per token-hour, so use it when traffic justifies it).

large_static_handbook = (
    "ACME ARCHITECTURE HANDBOOK\n"
    + "\n".join(f"Rule {i}: All services must emit OpenTelemetry traces and enforce mTLS." for i in range(1, 180))
)

for question in ("What telemetry standard is required?", "What transport security is required?"):
    resp = client.models.generate_content(
        model=model_id,
        contents=[large_static_handbook, f"Answer in 1 sentence: {question}"],
        config=types.GenerateContentConfig(temperature=0.0),
    )
    u = resp.usage_metadata
    cached = getattr(u, "cached_content_token_count", 0) or 0
    print(f"Q: {question}")
    print(f"A: {(resp.text or '').strip()}")
    print(f"Tokens -> prompt={u.prompt_token_count}, cached_read={cached}, output={u.candidates_token_count}\n")
```

@tab Anthropic (Claude)
```python
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
model_id = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")

large_static_handbook = (
    "ACME ARCHITECTURE HANDBOOK\n"
    + "\n".join(f"Rule {i}: All services must emit OpenTelemetry traces and enforce mTLS." for i in range(1, 180))
)

# Anthropic uses explicit `cache_control` breakpoints on static prefix blocks.
# Note: Cache creation carries a write premium (~1.25x for 5m TTL), while cache hits read at ~0.1x!
for question in ("What telemetry standard is required?", "What transport security is required?"):
    resp = client.messages.create(
        model=model_id,
        max_tokens=120,
        temperature=0.0,
        system=[
            {
                "type": "text",
                "text": large_static_handbook,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": f"Answer in 1 sentence: {question}"}],
    )
    u = resp.usage
    print(f"Q: {question}")
    print(f"A: {resp.content[0].text.strip()}")
    print(
        f"Tokens -> input={u.input_tokens}, cache_write={getattr(u, 'cache_creation_input_tokens', 0)}, "
        f"cache_read={getattr(u, 'cache_read_input_tokens', 0)}\n"
    )
```

@tab OpenAI
```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
model_id = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

# OpenAI performs automatic prefix caching for prompts >= 1,024 tokens (in 128-token increments).
# No extra cache-write fee; keep static instructions/docs strictly at the start!
large_static_handbook = (
    "ACME ARCHITECTURE HANDBOOK\n"
    + "\n".join(f"Rule {i}: All services must emit OpenTelemetry traces and enforce mTLS." for i in range(1, 180))
)

for question in ("What telemetry standard is required?", "What transport security is required?"):
    resp = client.responses.create(
        model=model_id,
        instructions=large_static_handbook,
        input=f"Answer in 1 sentence: {question}",
        temperature=0.0,
    )
    cached = getattr(getattr(resp.usage, "input_tokens_details", None), "cached_tokens", 0) or 0
    print(f"Q: {question}")
    print(f"A: {resp.output_text.strip()}")
    print(f"Tokens -> input={resp.usage.input_tokens}, cached_read={cached}, output={resp.usage.output_tokens}\n")
```

@tab LangChain
```python
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.0,
)

# Keep large static system context identical across calls to maximize implicit prefix caching
large_static_handbook = (
    "ACME ARCHITECTURE HANDBOOK\n"
    + "\n".join(f"Rule {i}: All services must emit OpenTelemetry traces and enforce mTLS." for i in range(1, 180))
)

for q in ("What telemetry standard is required?", "What transport security is required?"):
    resp = llm.invoke([SystemMessage(content=large_static_handbook), HumanMessage(content=q)])
    print(f"Q: {q} -> {resp.content.strip()}")
    print("Usage metadata:", resp.usage_metadata, "\n")
```
:::

---

:::stage 3 | Architecture & Production Thinking
Architect context pipelines for high cache hit rates, long-horizon reliability, and predictable token budgets across Google, Anthropic, OpenAI, and AWS Bedrock.
:::

## 6. Architect's View: Context Layout, Caching Economics & Strategy Selection

![Context Window Engineering: Cache-Friendly Layout & Compression Levers](../assets/svg/context-window-management.svg)

### Cross-Vendor Prompt Caching Mechanics

| Dimension | Google Gemini (AI Studio / Vertex AI) | Anthropic Claude | OpenAI | AWS Bedrock |
| :--- | :--- | :--- | :--- | :--- |
| **Caching Mode** | **Implicit** (automatic) AND **Explicit** (`client.caches.create()`) | **Explicit** (`cache_control` breakpoints) | **Automatic** (implicit prefix caching) | **Explicit** (`cachePoint` blocks in `Converse` API) |
| **Minimum Prefix Threshold** | Model-dependent (commonly ~1,024–4,096+ tokens) | Model-dependent (commonly 1,024–4,096 tokens) | 1,024 tokens (cached in 128-token increments) | Model-dependent (commonly 1,024–2,048+ tokens) |
| **Cache Write / Storage Fees** | Implicit: none; Explicit: token-hour storage fee | Cache write premium (e.g., ~1.25× for 5-min TTL; higher for 1-hr TTL) | No write/storage fee | Follows underlying model cache-write pricing |
| **Cache Read Discount** | Significant input-read discount on hits (verify current model pricing) | Deep discount (~90% off cached reads on hits) | Discounted cached reads (commonly ~50%–90% depending on model) | Deep cached-read discount (model-dependent) |
| **Best When** | Repeated large docs/repos/system prompts across many queries within TTL | Multi-turn agents & repeated large prefixes where hits ≥ 2+ within TTL | Automatic win whenever prompts keep static prefixes stable | Multi-turn enterprise Bedrock agents with stable rules/tools |

> [!WARNING]
> **Cache ROI Math:** With explicit caching (Anthropic write premiums or Gemini explicit storage fees), caching a 5,000-token document that is only queried **once** actually *increases* your bill! Only place explicit cache breakpoints on prefixes that are genuinely reused multiple times within the TTL window.

### Choosing the Right Context Strategy

```mermaid
flowchart TD
    Grow["Context Growing Across Turns or Docs"] --> Q1{"Static knowledge base<br/>exceeds effective context<br/>or spans 100s of docs?"}
    Q1 -- "Yes" --> RAG["Use RAG / Progressive Disclosure<br/>(Module 07 + Just-in-Time Tools)"]
    Q1 -- "No" --> Q2{"Large static prefix reused<br/>across many requests?"}
    Q2 -- "Yes" --> Cache["Order Static Prefix First<br/>+ Enable Prompt Caching"]
    Q2 -- "No" --> Q3{"Are bulky old tool outputs<br/>causing most token bloat?"}
    Cache --> Q3
    Q3 -- "Yes" --> Clear["1st: Clear Stale Tool Outputs<br/>(Zero extra LLM calls)"]
    Q3 -- "No" --> Q4{"Need long-horizon memory<br/>beyond recent turns?"}
    Clear --> Q4
    Q4 -- "No" --> Slide["Use Sliding Window +<br/>Pinned Facts Block"]
    Q4 -- "Yes" --> Compact["Trigger Invariant-Preserving<br/>Compaction at 60%-75% Budget"]
```

---

## 7. Architect's Scenario Checks

### Scenario 1: The Mysterious 0% Prompt Cache Hit Rate
> An engineering team enables Prompt Caching on a 25,000-token system prompt + codebase policy to cut costs on their support agent. One week later, telemetry shows **0% cache reads** and higher bills (due to cache write premiums!). Checking the prompt builder reveals:
> `system = f"[Request {uuid4()} | {datetime.utcnow()}]\n" + STATIC_25K_POLICY`
> What went wrong, and how do you fix it?

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Cause:**
**Prefix Invalidation at Token 1.** Prompt caching works strictly by matching identical token prefixes from the beginning of the prompt. Putting a unique `uuid4()` and `datetime.utcnow()` before `STATIC_25K_POLICY` guarantees that every single request has a different prefix starting at token 1—producing 100% cache misses and paying cache-write fees on every turn for zero cache reads!

**Fix:**
1. Move all per-request dynamic metadata (request ID, timestamp, user name, dynamic RAG snippets) to the **end** of the prompt (inside the dynamic user turn).
2. Keep `[Static System Policy → Static Tool Schemas → Static Few-Shot/Docs]` strictly byte-identical at the start of every call.
3. Monitor `cache_read_input_tokens / total_input_tokens` in observability dashboards (Module 13) and alert if hit ratio drops unexpectedly.

</details>

### Scenario 2: Agent Violates a Critical Rule Right After Compaction
> A long-running developer assistant compacts its conversation history every 15 turns using the prompt: *"Summarize our conversation so far in 5 bullet points."* On Turn 1, the user explicitly instructed: *"Never modify files under `/payments/`."* On Turn 18—right after compaction—the agent edits `/payments/ledger.py`. Why?

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Cause:**
**Lossy Compaction Without Invariant Preservation.** A generic *"summarize in 5 bullets"* prompt prioritizes recent activity and frequently drops early negative constraints, file paths, or exact IDs.

**Fix:**
1. **Separate Immutable Constraints from Compactable History:** Keep hard rules and active user constraints in a **Pinned Facts / Invariants Block** (never subject to lossy summarization).
2. **Structured Compaction Prompt:** Explicitly instruct the compactor to preserve verbatim lists of: *hard constraints, modified file paths, active test commands, and unresolved errors*.
3. **Deterministic Guardrail (Defense-in-Depth):** Enforce forbidden paths like `/payments/` in a deterministic **`PreToolUse` hook** (Module 09)—never rely solely on context memory for safety boundaries!

</details>

### Scenario 3: The Turn-12 Price Spike in a Tool-Using Agent
> A data-analysis agent runs SQL queries via a tool. By Turn 12, each user turn costs 8× more than Turn 1 and latency spikes above 15 seconds. Inspection shows the user's messages are tiny, yet input tokens hit **215,000 tokens**—crossing the model's higher long-context pricing tier!

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Cause:**
**Accumulated Raw Tool Payloads.** Six earlier SQL tool calls returned 25K–35K tokens of raw JSON rows each, and the harness blindly kept all 6 full payloads in conversation history forever—causing both Context Rot and a jump into the >200K long-context pricing tier.

**Fix:**
1. **Immediate Truncation / Distillation at Tool Return (`PostToolUse` hook, Module 09):** Cap raw tool outputs before they ever enter context (e.g., return row count + top 20 rows + summary stats, storing full CSV in scratch storage).
2. **Stale Tool-Output Clearing:** Once the assistant has analyzed a tool result and moved on, replace old raw tool outputs in history with compact stubs.
3. **Proactive Token Budget Guard:** Measure input tokens before every turn (`count_tokens`) and prune/compact well before crossing long-context pricing thresholds or attention-budget limits.

</details>

---

## 8. Key Takeaways & Companion Lab Scripts

- **Manage Your Attention Budget:** Bigger advertised context windows do not eliminate Context Rot, quadratic multi-turn input growth, or long-context pricing tiers.
- **Layer Your Compression Levers:** Start with **Stale Tool-Output Clearing** (cheapest, highest ROI), keep a **Pinned Facts Block** alongside **Sliding-Window Deletion**, and trigger **Invariant-Preserving Compaction** proactively at 60%–75% of your target budget.
- **Design for Prompt Caching:** Strictly order `Static System → Tools → Static Docs` *before* dynamic history, timestamps, and user queries—and verify explicit caching ROI against your reuse rate.

### Ready-to-Run Companion Files in `labs/04_context_engineering/`
- `labs/04_context_engineering/01_sliding_window_and_sqlite.py` — Stateful SQLite-persisted conversation manager with sliding window + pinned facts block.
- `labs/04_context_engineering/02_tool_output_deletion_and_compaction.py` — Compares raw token counts vs. stale tool-output deletion vs. invariant-preserving compaction.
- `labs/04_context_engineering/03_prompt_caching_demo.py` — Demonstrates cache-friendly prefix ordering vs. a cache-busting timestamp anti-pattern and prints `cached_content_token_count`.

---

**Next Up:** In **Module 05**, we explore **Tools: Internal (Built-in) vs. External & Reliable Tool Design**—how function calling actually executes, provider-hosted tools (Google Search, Code Execution), `tool_choice` controls, parallel tool calls, idempotency keys, and structured error recovery.
