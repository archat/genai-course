# Module 01: LLM Internals, Model Families & Selection Strategy

> [!NOTE]
> **Track:** Track 1 (Beginner) | **Journey:** Plain-English Intuition → Hands-On Development → Architecture & Production Thinking  
> **Official Certification Alignment:** Anthropic CCAR-P v1.1 Domain 2 (*Claude Models, Prompting, and Context Engineering*) · AWS AIP-C01 Domain 1 (*Foundation-Model Integration, Data Management, and Compliance*) · Google Cloud Generative AI Leader Domain 1 & Domain 2 (*Fundamentals & Google Cloud GenAI Offerings*)  
> **Companion Scripts:** `labs/01_llm_fundamentals/` (plus full copy-paste-and-run examples directly below)

## What You Will Learn

Whether you have never called an AI API before or you are preparing to design enterprise AI systems, this module takes you step-by-step through three progressive stages on a single page:

1. **[Stage 1 — Plain-English Intuition](#stage-1-plain-english-intuition):** What a Large Language Model (LLM) is in everyday terms, how assistant models are typically trained, and when *not* to use an LLM.
2. **[Stage 2 — Hands-On Development](#stage-2-hands-on-development):** Copy-paste-and-run Python examples across **Google GenAI (Gemini)**, **Anthropic (Claude)**, **OpenAI**, and **LangChain**—covering your first call, token counting, streaming (TTFT/TPOT), sampling & truncation guards, and reasoning ("thinking") budgets.
3. **[Stage 3 — Architecture & Production Thinking](#stage-3-architecture-and-production-thinking):** Cross-vendor model tiers, routing decisions, real-world model portability trade-offs, dynamic model discovery, and realistic production troubleshooting scenarios.

---

:::stage 1 | Plain-English Intuition
Build clear mental models before touching infrastructure or tuning parameters. No prior AI or machine-learning math required.
:::

## 1. Starting from Zero: What Is an LLM in Plain English?

If you are brand new to Generative AI, set the buzzwords aside for a moment.

Think of a **Large Language Model (LLM)** as an extraordinarily capable **next-token prediction engine**. When you send it text (a **prompt**), it predicts the most plausible continuation—one tiny chunk (**token**) at a time—until it reaches a stopping condition.

```text
Your Input Prompt  ──▶  [ LLM ]  ──▶  Predicted Next Tokens (One by One)
```

### How Assistant LLMs Are Typically Trained
While exact training pipelines vary by lab and model family, **most modern chat/assistant LLMs** follow a broad three-phase pattern before you call their API (often combined with provider-specific stages such as mid-training for long-context extension or distillation from larger teacher models):

1. **Pre-training (Learning Language, Code & World Knowledge):** The model practices predicting the next token across vast corpora of text, code, and (for multimodal models) images, audio, or video. Base/completion models stop here, with knowledge bounded by their **training cutoff date**.
2. **Supervised Fine-Tuning / Instruction Tuning (SFT):** Curated instruction–response datasets teach the model to behave like an assistant—answering questions, following constraints, and formatting structured responses rather than merely continuing raw text.
3. **Post-Training Alignment & Reasoning Optimization:** Depending on the vendor, models are refined using techniques such as **RLHF** (Reinforcement Learning from Human Feedback), **DPO** (Direct Preference Optimization), **RLAIF / Constitutional AI** to improve helpfulness and safety—and, specifically for **reasoning ("thinking") models**, **RLVR** (Reinforcement Learning with Verifiable Rewards on math, logic, and code) so the model learns to reason step-by-step before answering.

### Three Beginner-Critical Facts (That Also Catch Senior Engineers Off Guard)

1. **An LLM has ZERO built-in memory between stateless API calls:**
   Think of an LLM like a brilliant consultant with no persistent memory between meetings. The *only* reason a chat interface "remembers" what you said 3 messages ago is because the application (or a stateful API wrapper managing history for you) passes prior turns back into the request context. (You will build this explicitly in Module 04.)
2. **An LLM is probabilistic, not a deterministic calculator:**
   In standard Python, `2 + 2` always evaluates identically. An LLM samples from probability distributions over tokens, so identical prompts can produce slightly different wording unless tightly constrained.
3. **An LLM can sound confident even when factually wrong (Hallucination):**
   When asked about private company records or live events after its knowledge cutoff without grounding data or tools, an LLM does not return `404 Not Found`—it predicts a plausible-sounding continuation.

### When Should You Use an LLM — and When Should You Use Normal Code?

| Task | Use an LLM? | Better Choice & Why |
| :--- | :---: | :--- |
| Summarize messy customer emails, PDFs, or meeting transcripts | **Yes** | Unstructured language is where LLMs excel. |
| Extract fields from invoices or classify support tickets | **Yes (Fast/Lite model)** | Brittle regex rules break whenever layouts or phrasing vary. |
| Draft code, explain errors, brainstorm architecture trade-offs | **Yes (Workhorse/Reasoning)** | Handles ambiguous intent and synthesizes broad context. |
| Calculate taxes, invoice totals, or enforce access permissions | **No** | Use deterministic Python/SQL—exact, instant, and auditable. |
| Look up live inventory, order status, or today's weather | **Not alone** | Connect your database or REST API as a **Tool** (Module 05). |
| Score millions of tabular rows for credit fraud or forecasting | **No** | Classical ML (e.g., XGBoost/LightGBM) is typically orders of magnitude faster, cheaper, and better calibrated on structured numerical features. |

> [!IMPORTANT]
> **Golden Rule for Beginners and Architects Alike:** Use the LLM for *language, ambiguity, and judgment*. Use deterministic code and databases for *exact math, security checks, and live ground truth*.

---

:::stage 2 | Hands-On Development
Move from mental models to runnable Python code. Every section below includes complete copy-paste examples with synced multi-SDK tabs.
:::

## 2. Your First Runnable AI Call (Copy, Paste & Run!)

Let's get a working program running right now.

### One-Time `.env` Setup (Using `python-dotenv`)
Instead of pasting secret API keys into Python files (or setting terminal variables over and over), create a file named **`.env`** in your project folder:

```ini
# .env  (never commit this file to Git!)
GEMINI_API_KEY=your_google_ai_studio_api_key_here
GEMINI_FAST_MODEL=gemini-2.5-flash
GEMINI_REASONING_MODEL=gemini-2.5-pro

# Optional if trying other SDK tabs:
# ANTHROPIC_API_KEY=your_anthropic_api_key_here
# CLAUDE_MODEL=claude-sonnet-4-5
# OPENAI_API_KEY=your_openai_api_key_here
# OPENAI_MODEL=gpt-4.1-mini
# OPENAI_REASONING_MODEL=o4-mini
```

Every example below calls `load_dotenv()` from the **`python-dotenv`** package (`pip install python-dotenv`), which automatically loads your `.env` file into Python's environment.

> [!TIP]
> **Multi-SDK Tabs & Model IDs:** Every code example below offers tabs for **Google GenAI (Gemini)**, **Anthropic (Claude)**, **OpenAI**, and **LangChain**—clicking any tab syncs all examples across the course. Model IDs shown in `.env` are **illustrative defaults**; run the Dynamic Model Discovery script in Stage 3 to inspect the exact active models enabled on your API key.

:::tabs
@tab Google GenAI (Gemini)
**Install:** `pip install google-genai python-dotenv` &nbsp;|&nbsp; **`.env` key:** `GEMINI_API_KEY` ([Google AI Studio](https://aistudio.google.com/apikey))

```python
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()  # Loads GEMINI_API_KEY and GEMINI_FAST_MODEL from your .env file

client = genai.Client()  # Automatically reads GEMINI_API_KEY from environment
model_id = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash")

response = client.models.generate_content(
    model=model_id,
    contents="Explain what an API is to a complete beginner in 3 short sentences.",
)

print(response.text)
```

@tab Anthropic (Claude)
**Install:** `pip install anthropic python-dotenv` &nbsp;|&nbsp; **`.env` key:** `ANTHROPIC_API_KEY` ([Anthropic Console](https://console.anthropic.com/))

```python
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()  # Loads ANTHROPIC_API_KEY and CLAUDE_MODEL from your .env file

client = anthropic.Anthropic()  # Automatically reads ANTHROPIC_API_KEY
model_id = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")

response = client.messages.create(
    model=model_id,
    max_tokens=256,
    messages=[
        {
            "role": "user",
            "content": "Explain what an API is to a complete beginner in 3 short sentences.",
        }
    ],
)

print(response.content[0].text)
```

@tab OpenAI
**Install:** `pip install openai python-dotenv` &nbsp;|&nbsp; **`.env` key:** `OPENAI_API_KEY` ([OpenAI Platform](https://platform.openai.com/api-keys))

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # Loads OPENAI_API_KEY and OPENAI_MODEL from your .env file

client = OpenAI()  # Automatically reads OPENAI_API_KEY
model_id = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

# Modern OpenAI Responses API
response = client.responses.create(
    model=model_id,
    input="Explain what an API is to a complete beginner in 3 short sentences.",
)

print(response.output_text)
```

@tab LangChain
**Install:** `pip install langchain langchain-google-genai python-dotenv` &nbsp;|&nbsp; **`.env` key:** `GEMINI_API_KEY`

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # Loads GEMINI_API_KEY and GEMINI_FAST_MODEL from your .env file

# LangChain provides a shared .invoke() interface for basic calls across providers.
# (Production migrations still require adjusting prompts, caching, and tools—see Stage 3.)
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

response = llm.invoke(
    "Explain what an API is to a complete beginner in 3 short sentences."
)

print(response.content)
```
:::

Notice the shared request–response pattern for basic generation: every SDK sends your prompt over HTTPS to a hosted model and returns generated text. *(For simple text prompts, switching SDKs is quick—though as we cover in Stage 3, migrating a full production system across vendors requires much more care.)*

---

## 3. Under the Hood: Tokens, Prefill & Decode

Now let's peel back the curtain on *what actually happens* between calling `generate_content()` and seeing text on your screen.

![Inside a Single LLM Inference Request](../assets/svg/llm-request-lifecycle.svg)

### A. What Is a Token? (The Currency of GenAI)
Standard LLMs operate on integer **token IDs** produced by a subword tokenizer (typically **Byte-Pair Encoding / byte-level BPE** or **SentencePiece**):
- Frequent whole words are often a single token (e.g., `"apple"` → 1 token).
- Less common or compound words split into subwords (e.g., `"tokenization"` → `["token", "ization"]`).
- Rare symbols, emojis, or unseen Unicode sequences fall back to individual UTF-8 bytes/characters, and whitespace, punctuation, and JSON indentation all consume tokens.

**Quick Mental Rules (Always Measure Rather Than Guess):**
- **English prose:** Roughly `1 token ≈ 4 characters ≈ 0.75 words` (`1,000 tokens ≈ 750 words`).
- **JSON & Code:** Pretty-printed JSON with indentation and repeated keys consumes more tokens than compact minified JSON.
- **Non-English scripts** (Hindi, Tamil, Arabic, Japanese, etc.): Often require **1.5× to 3× more tokens** for the same semantic meaning, depending on the tokenizer's vocabulary coverage.
- **Images, PDFs, Audio & Video:** Multimodal models encode non-text inputs into modality-specific token budgets (visual patches/tiles, document pages, audio/video frames). Exact token counts depend heavily on the provider, image resolution, and tiling mode.
- **Why LLMs struggle with character-level tasks:** Because subword tokenizers group characters into chunks (for example, splitting `"strawberry"` into a few subword tokens rather than indexed individual letters), character counting or string reversals are error-prone unless the model uses reasoning or a code-execution tool.

#### Copy-Paste & Run: Count Tokens Across Formats

:::tabs
@tab Google GenAI (Gemini)
```python
import json
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()
model_id = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash")

record = {
    "order_id": "ORD-2026-994812",
    "tier": "enterprise",
    "items": [{"sku": "GPU-A100", "qty": 4, "price": 1250.50}],
}

samples = {
    "English prose": "Large language models convert text into subword tokens before processing.",
    "Pretty JSON": json.dumps(record, indent=4),
    "Compact JSON": json.dumps(record, separators=(",", ":")),
    "Python code": "def add(a: int, b: int) -> int:\n    return a + b\n",
    "Hindi text": "बड़े भाषा मॉडल टेक्स्ट को टोकन में विभाजित करते हैं।",
}

print(f"{'Format':<18} {'Chars':>8} {'Tokens':>8} {'Chars/Token':>13}")
print("-" * 52)
for label, text in samples.items():
    res = client.models.count_tokens(model=model_id, contents=text)
    toks = res.total_tokens or 0
    print(f"{label:<18} {len(text):>8} {toks:>8} {len(text) / max(toks, 1):>13.2f}")
```

@tab Anthropic (Claude)
```python
import json
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
model_id = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")

record = {
    "order_id": "ORD-2026-994812",
    "tier": "enterprise",
    "items": [{"sku": "GPU-A100", "qty": 4, "price": 1250.50}],
}

samples = {
    "English prose": "Large language models convert text into subword tokens before processing.",
    "Pretty JSON": json.dumps(record, indent=4),
    "Compact JSON": json.dumps(record, separators=(",", ":")),
    "Python code": "def add(a: int, b: int) -> int:\n    return a + b\n",
    "Hindi text": "बड़े भाषा मॉडल टेक्स्ट को टोकन में विभाजित करते हैं।",
}

print(f"{'Format':<18} {'Chars':>8} {'Tokens':>8}")
print("-" * 38)
for label, text in samples.items():
    # Anthropic provides a token-counting endpoint (subject to API rate limits)
    res = client.messages.count_tokens(
        model=model_id,
        messages=[{"role": "user", "content": text}],
    )
    print(f"{label:<18} {len(text):>8} {res.input_tokens:>8}")
```

@tab OpenAI
```python
# Install: pip install tiktoken
import json
import os
from dotenv import load_dotenv
import tiktoken

load_dotenv()
model_id = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

# Prefer encoding_for_model() with a fallback, as newer models may update encodings
try:
    enc = tiktoken.encoding_for_model(model_id)
except KeyError:
    enc = tiktoken.get_encoding("o200k_base")

record = {
    "order_id": "ORD-2026-994812",
    "tier": "enterprise",
    "items": [{"sku": "GPU-A100", "qty": 4, "price": 1250.50}],
}

samples = {
    "English prose": "Large language models convert text into subword tokens before processing.",
    "Pretty JSON": json.dumps(record, indent=4),
    "Compact JSON": json.dumps(record, separators=(",", ":")),
    "Python code": "def add(a: int, b: int) -> int:\n    return a + b\n",
    "Hindi text": "बड़े भाषा मॉडल टेक्स्ट को टोकन में विभाजित करते हैं।",
}

print(f"{'Format':<18} {'Chars':>8} {'Tokens':>8} {'Chars/Token':>13}")
print("-" * 52)
for label, text in samples.items():
    toks = len(enc.encode(text))
    print(f"{label:<18} {len(text):>8} {toks:>8} {len(text) / max(toks, 1):>13.2f}")
```

@tab LangChain
```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

# Inspect exact usage_metadata returned after any .invoke() call
response = llm.invoke("List 3 reasons why token counts matter in production AI apps.")
print(response.content)
print("\nUsage metadata:", response.usage_metadata)
# Prints: {'input_tokens': ..., 'output_tokens': ..., 'total_tokens': ...}
```
:::

---

### B. Prefill vs. Decode — Understanding Latency, Caching & Pricing

Every inference call runs in **two distinct GPU phases**:

1. **Prefill Phase (Reading Your Prompt — Parallel, Compute-Bound):**
   The GPU processes *all* of your input tokens simultaneously to compute the **KV (Key–Value) Cache**.
   - **Metric driven:** **Model TTFT (Time-to-First-Token)** — network overhead + queue wait + prefill time before the model can emit its first token.
   - **How Prompt Caching fits in:** When repeated requests share an **exact, byte-identical prefix** (such as a large system prompt, tool definitions, or static reference documents) that exceeds the provider's **minimum cacheable token threshold** (typically 1,024–4,096+ tokens depending on the model) within a **cache TTL window**, the provider can reuse the precomputed KV Cache. On cache hits, this reduces prefill latency and significantly discounts cached input read costs—though **explicit caching** can carry cache-write premiums or storage fees, so caching only pays off when prefixes are actually reused.

2. **Decode Phase (Generating Tokens — Serial, Memory-Bandwidth-Bound):**
   The GPU generates **one token at a time** autoregressively—including both internal **thinking tokens** (when reasoning is enabled) and visible **output tokens**.
   - **Metric driven:** **TPOT (Time-Per-Output-Token)** (ms/token, or inverted as **tokens/second**).
   - **Why output tokens cost significantly more than input tokens:** Because Decode runs serially and streams model weights from GPU memory for every single generated token, output tokens consume far more GPU-seconds per token than parallel Prefill. Across commercial APIs, output tokens typically cost **several times more** than input tokens (commonly ~2×–8× depending on the model), and many models also charge **higher long-context tier rates** once a request crosses a threshold (e.g., >128K or >200K input tokens).

### Latency & Cost Formulas

Notice the important distinction between **Model TTFT** (end of Prefill) and **User-Visible TTFT** (when the user first sees visible answer text if thinking tokens are generated first):

```text
Model TTFT          =  Network + Queue + Prefill(Input Tokens)
User-Visible TTFT   =  Model TTFT + (Thinking Tokens × TPOT)
Total Latency       =  Model TTFT + ((Thinking Tokens + Visible Output Tokens) × TPOT)

Total Request Cost  =  (Uncached Input Tokens × Price_in)
                     + (Cached Input Reads    × Price_cache_read)
                     + (Cache Write / Storage Fees, if explicit caching is used)
                     + ((Thinking Tokens + Visible Output Tokens) × Price_out)
```

### Why Streaming Improves User Experience
Without streaming, your application blocks until the entire Decode phase finishes before displaying anything. With **streaming**, tokens render as soon as Prefill (and any initial non-streamed thinking phase) completes. Total end-to-end latency stays essentially the same, and actual TTFT still depends on prompt size, model size, load, and thinking tokens—but perceived responsiveness in interactive UIs improves dramatically.

#### Copy-Paste & Run: Streaming & Measuring User-Visible TTFT / TPOT

:::tabs
@tab Google GenAI (Gemini)
```python
import os
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()
model_id = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash")
prompt = "Explain Prefill vs Decode in LLM inference in 4 crisp bullet points."

t0 = time.perf_counter()
ttft = None
last_usage = None

for chunk in client.models.generate_content_stream(model=model_id, contents=prompt):
    if chunk.text:
        if ttft is None:
            ttft = time.perf_counter() - t0
        print(chunk.text, end="", flush=True)
    if chunk.usage_metadata:
        last_usage = chunk.usage_metadata

total_s = time.perf_counter() - t0
out_toks = (last_usage.candidates_token_count or 0) if last_usage else 0
think_toks = (getattr(last_usage, "thoughts_token_count", 0) or 0) if last_usage else 0
in_toks = (last_usage.prompt_token_count or 0) if last_usage else 0
tpot_ms = ((total_s - (ttft or total_s)) / max(out_toks, 1)) * 1000

print(f"\n\n--- Metrics ---")
print(f"Visible TTFT: {ttft:.2f}s | Total: {total_s:.2f}s | Visible TPOT: {tpot_ms:.1f} ms/tok")
print(f"Tokens -> input: {in_toks}, thinking: {think_toks}, visible output: {out_toks}")
```

@tab Anthropic (Claude)
```python
import os
import time
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
model_id = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")
prompt = "Explain Prefill vs Decode in LLM inference in 4 crisp bullet points."

t0 = time.perf_counter()
ttft = None

with client.messages.stream(
    model=model_id,
    max_tokens=400,
    messages=[{"role": "user", "content": prompt}],
) as stream:
    for text in stream.text_stream:
        if ttft is None:
            ttft = time.perf_counter() - t0
        print(text, end="", flush=True)
    final_msg = stream.get_final_message()

total_s = time.perf_counter() - t0
out_toks = final_msg.usage.output_tokens
tpot_ms = ((total_s - (ttft or total_s)) / max(out_toks, 1)) * 1000

print(f"\n\n--- Metrics ---")
print(f"Visible TTFT: {ttft:.2f}s | Total: {total_s:.2f}s | Visible TPOT: {tpot_ms:.1f} ms/tok")
print(f"Tokens -> input: {final_msg.usage.input_tokens}, output: {out_toks}")
```

@tab OpenAI
```python
import os
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
model_id = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
prompt = "Explain Prefill vs Decode in LLM inference in 4 crisp bullet points."

t0 = time.perf_counter()
ttft = None
usage = None

with client.responses.stream(model=model_id, input=prompt) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            if ttft is None:
                ttft = time.perf_counter() - t0
            print(event.delta, end="", flush=True)
    final = stream.get_final_response()
    usage = final.usage

total_s = time.perf_counter() - t0
out_toks = usage.output_tokens if usage else 0
tpot_ms = ((total_s - (ttft or total_s)) / max(out_toks, 1)) * 1000

print(f"\n\n--- Metrics ---")
print(f"Visible TTFT: {ttft:.2f}s | Total: {total_s:.2f}s | Visible TPOT: {tpot_ms:.1f} ms/tok")
if usage:
    print(f"Tokens -> input: {usage.input_tokens}, output: {out_toks}")
```

@tab LangChain
```python
import os
import time
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

prompt = "Explain Prefill vs Decode in LLM inference in 4 crisp bullet points."
t0 = time.perf_counter()
ttft = None

for chunk in llm.stream(prompt):
    if chunk.content:
        if ttft is None:
            ttft = time.perf_counter() - t0
        print(chunk.content, end="", flush=True)

total_s = time.perf_counter() - t0
print(f"\n\n--- Metrics ---")
print(f"Visible TTFT: {ttft:.2f}s | Total: {total_s:.2f}s")
```
:::

---

## 4. Controlling Outputs: Sampling, `max_output_tokens` & `finish_reason`

At every decode step, the model computes raw scores (**logits**) and turns them into probabilities over its vocabulary (e.g., `"Paris": 92%`, `"Lyon": 4%`, `"London": 1%`). **Sampling controls** govern how the next token is selected:

| Control | Plain-English Meaning | Low Value | High Value |
| :--- | :--- | :--- | :--- |
| **`temperature`** | Scales the sharpness of the probability distribution. **Range varies by vendor:** `0.0–1.0` on Anthropic Claude; `0.0–2.0` on Gemini & OpenAI. | `0.0` = **greedy decoding** (selects the argmax highest-logit token). Focused & repeatable. | Higher values flatten probabilities, increasing diversity and risk of off-topic drift. |
| **`top_p`** (Nucleus) | Keeps only the smallest top set of tokens whose cumulative probability ≥ `p`. | `0.2` = drops low-probability tail tokens completely. | `0.95–1.0` = considers nearly the full probability tail. |
| **`top_k`** | Hard cap keeping only the top `k` candidate tokens (supported by Gemini & Claude; not OpenAI). | `k = 1` behaves like greedy decoding. | `k = 40–64` permits moderate variation. |
| **`max_output_tokens`** | Hard cap on generated tokens. On reasoning models, **thinking tokens share this budget** (details in Section 6). | Caps cost and forces concise answers. | Required for long code generation or deep analysis. |
| **`stop_sequences`** | Exact strings that immediately halt generation when produced. | Useful to prevent trailing chatter after a delimiter. | Keep short (usually ≤ 5 sequences). |

### Practical Tuning Cheat Sheet

| What You Are Building | Recommended `temperature` | Notes |
| :--- | :---: | :--- |
| JSON extraction, SQL generation, classification, tool calling | **`0.0` – `0.2`** | Pair with strict schema validation (Module 03). |
| Q&A, customer support, RAG answers, summaries | **`0.2` – `0.5`** | Clear prose without erratic leaps. |
| Brainstorming, ad copy, creative writing | **`0.7` – `1.0`** | Adjust `temperature` OR `top_p`, rarely both aggressively. |
| Reasoning / Thinking models | **Provider default** | Anthropic extended thinking **requires** `temperature=1` (and disallows `top_k`); OpenAI reasoning models ignore/reject `temperature`; Gemini thinking models recommend keeping default `1.0` so reasoning chains don't loop or degrade. |

> [!WARNING]
> **Common Myth:** "`temperature = 0` makes hosted LLMs 100% bitwise deterministic."  
> Even greedy decoding (`temperature = 0`) is only *near*-deterministic on hosted APIs: floating-point non-associativity under dynamic server-side batching and Sparse Mixture-of-Experts (MoE) routing can still break close logit ties differently across runs. Always validate outputs in code.

### Always Check `finish_reason` / `stop_reason`!
HTTP `200 OK` only confirms the API request succeeded—**not** that the model finished its thought. Always inspect why generation stopped:
- **`STOP` / `end_turn` / `completed`**: Normal completion.
- **`MAX_TOKENS` / `max_tokens` / `incomplete`**: **Silent truncation!** Your JSON may be cut mid-string and crash `json.loads()`.
- **`SAFETY` / `refusal`**: Blocked by safety filters—return a graceful fallback.
- **`TOOL_CALL` / `tool_use`**: The model paused so your code can execute a tool (Module 05).

#### Copy-Paste & Run: Temperature Experiment + Catching Silent Truncation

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

# 1. Compare temperature 0.0 vs 1.2
prompt = "Invent a 3-word codename for an AI firewall. Reply with ONLY the codename."
for temp in (0.0, 1.2):
    runs = []
    for _ in range(3):
        r = client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temp, max_output_tokens=20),
        )
        runs.append((r.text or "").strip())
    print(f"temperature={temp} -> {runs}")

# 2. Intentionally trigger MAX_TOKENS truncation and catch it cleanly
resp = client.models.generate_content(
    model=model_id,
    contents="Return a JSON object listing 5 cloud AI providers and their main services.",
    config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=45),
)

finish = resp.candidates[0].finish_reason
print("\nfinish_reason:", finish)
print("raw output   :", repr((resp.text or "").strip()))
if str(finish).endswith("MAX_TOKENS"):
    print("[GUARD] Output was truncated! Retry with higher max_output_tokens before json.loads().")
```

@tab Anthropic (Claude)
```python
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
model_id = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")

# 1. Compare temperature 0.0 vs 1.0 (Anthropic temperature range is 0.0 to 1.0)
prompt = "Invent a 3-word codename for an AI firewall. Reply with ONLY the codename."
for temp in (0.0, 1.0):
    runs = []
    for _ in range(3):
        r = client.messages.create(
            model=model_id,
            max_tokens=20,
            temperature=temp,
            messages=[{"role": "user", "content": prompt}],
        )
        runs.append(r.content[0].text.strip())
    print(f"temperature={temp} -> {runs}")

# 2. Catch silent truncation via stop_reason
resp = client.messages.create(
    model=model_id,
    max_tokens=45,
    temperature=0.0,
    messages=[{"role": "user", "content": "Return a JSON object listing 5 cloud AI providers and their main services."}],
)

print("\nstop_reason:", resp.stop_reason)
print("raw output :", repr(resp.content[0].text.strip()))
if resp.stop_reason == "max_tokens":
    print("[GUARD] Output was truncated! Do not parse as complete JSON.")
```

@tab OpenAI
```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
model_id = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

# 1. Compare temperature 0.0 vs 1.2
prompt = "Invent a 3-word codename for an AI firewall. Reply with ONLY the codename."
for temp in (0.0, 1.2):
    runs = []
    for _ in range(3):
        r = client.responses.create(
            model=model_id,
            input=prompt,
            temperature=temp,
            max_output_tokens=20,
        )
        runs.append(r.output_text.strip())
    print(f"temperature={temp} -> {runs}")

# 2. Catch truncation via status == "incomplete"
resp = client.responses.create(
    model=model_id,
    input="Return a JSON object listing 5 cloud AI providers and their main services.",
    temperature=0.0,
    max_output_tokens=45,
)

print("\nstatus            :", resp.status)
print("incomplete_details:", resp.incomplete_details)
print("raw output        :", repr(resp.output_text.strip()))
if resp.status == "incomplete":
    print("[GUARD] Output was truncated! Increase max_output_tokens.")
```

@tab LangChain
```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
model_id = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash")
api_key = os.getenv("GEMINI_API_KEY")

# 1. Compare temperature 0.0 vs 1.2
prompt = "Invent a 3-word codename for an AI firewall. Reply with ONLY the codename."
for temp in (0.0, 1.2):
    llm = ChatGoogleGenerativeAI(model=model_id, google_api_key=api_key, temperature=temp, max_output_tokens=20)
    runs = [llm.invoke(prompt).content.strip() for _ in range(3)]
    print(f"temperature={temp} -> {runs}")

# 2. Catch truncation via response_metadata
short_llm = ChatGoogleGenerativeAI(model=model_id, google_api_key=api_key, temperature=0.0, max_output_tokens=45)
resp = short_llm.invoke("Return a JSON object listing 5 cloud AI providers and their main services.")
finish_reason = resp.response_metadata.get("finish_reason")
print("\nfinish_reason:", finish_reason)
print("raw output   :", repr(resp.content.strip()))
if str(finish_reason).endswith("MAX_TOKENS"):
    print("[GUARD] Output was truncated!")
```
:::

---

## 5. Context Window vs. Effective Context (Preview)

Think of the **Context Window** as the size of the model's **working desk** (measured in tokens: e.g., 128K, 200K, 1M, or 2M tokens). Everything the model sees on a request—instructions, chat history, documents, tool outputs, and its reply—must fit inside that window.

Every developer should distinguish two very different limits:
- **Advertised Context Window:** The maximum token count the API accepts before returning a context-length error.
- **Effective Context Window (Attention Budget):** The volume of context over which the model maintains sharp recall and instruction adherence. Stuffing noisy logs and stale tool outputs into a giant window triggers **Context Rot** (degraded recall, higher latency, and higher bills—including long-context pricing tiers).

In **Module 04**, we will engineer systematic solutions: **turn truncation, stale tool-output deletion, invariant-preserving compaction, progressive disclosure, and prompt caching**.

---

## 6. Standard Models vs. Reasoning ("Thinking") Models

Imagine two very different questions:
1. *"What is the capital of France?"* → Instant recall. No scratchpad needed.
2. *"A pipeline has 3 sequential stages A (40ms), B (120ms), C (60ms). Stage B runs 2 parallel calls of 120ms each, and we cache only ONE of them down to 10ms. What is the new total latency?"* → Blurting out an answer often subtracts 110ms by mistake. Pausing on a scratchpad shows that parallel stage B still waits for the slower 120ms call (`max(10, 120) = 120ms`), so total latency stays `220ms`.

**Reasoning ("Thinking") Models** use **test-time compute**: during the Decode phase, they generate internal **thinking/reasoning tokens** to plan, check constraints, and catch errors before emitting the visible answer.

### How Thinking Budgets & Billing Work Across Vendors
- **Billing & Latency:** Across major vendors, thinking/reasoning tokens are billed at **output-token rates** and execute serially before the first visible answer token streams (increasing User-Visible TTFT).
- **Budget & `max_output_tokens` Accounting:**
  - **Google Gemini (`google-genai`):** Hybrid thinking models (such as `gemini-2.5-flash`) accept `ThinkingConfig(thinking_budget=0)` to disable thinking or a positive token cap; always-on thinking models (such as `gemini-2.5-pro`) do not allow disabling thinking completely, and newer Gemini 3 models also expose `thinking_level`. Thinking tokens are reported in `usage_metadata.thoughts_token_count` and share the `max_output_tokens` limit.
  - **Anthropic Claude:** Uses `thinking={"type": "enabled", "budget_tokens": N}` (or adaptive effort on newer models) where `budget_tokens` must be strictly less than `max_tokens` (`max_tokens` covers both thinking + visible output) and `temperature` must remain `1`.
  - **OpenAI Responses API:** Uses `reasoning={"effort": "low" | "medium" | "high"}` on reasoning models; reasoning tokens appear in `usage.output_tokens_details` and count toward `max_output_tokens`.

> [!CAUTION]
> **Cost & Latency Trap:** Never leave unconstrained thinking enabled on simple classification, routing, or FAQ lookups—burning 1,500 thinking tokens on a yes/no classification inflates both latency and output-token spend for zero accuracy benefit.

#### Copy-Paste & Run: Controlling Thinking / Reasoning Budgets

:::tabs
@tab Google GenAI (Gemini)
```python
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()
# Note: thinking_budget=0 works on hybrid models (e.g., gemini-2.5-flash);
# always-on thinking models (e.g., gemini-2.5-pro) require a positive budget.
model_id = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash")

puzzle = (
    "A pipeline has 3 sequential stages: A (40ms), B (120ms), C (60ms). "
    "Stage B makes 2 parallel API calls of 120ms each. We cache ONE of them to 10ms "
    "while the other stays 120ms. What is the new total latency of A -> B -> C? "
    "Give the final number in ms and a 2-sentence explanation."
)
# Correct answer: 40 + max(10, 120) + 60 = 220ms

for label, budget in (("Thinking OFF (budget=0)", 0), ("Thinking ON (budget=1024)", 1024)):
    t0 = time.perf_counter()
    resp = client.models.generate_content(
        model=model_id,
        contents=puzzle,
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=budget),
        ),
    )
    elapsed = time.perf_counter() - t0
    u = resp.usage_metadata
    think_toks = getattr(u, "thoughts_token_count", 0) or 0
    print(f"\n=== {label} ===")
    print(f"Latency: {elapsed:.2f}s | Thinking tokens: {think_toks} | Visible output tokens: {u.candidates_token_count}")
    print(resp.text.strip())
```

@tab Anthropic (Claude)
```python
import os
import time
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
model_id = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")

puzzle = (
    "A pipeline has 3 sequential stages: A (40ms), B (120ms), C (60ms). "
    "Stage B makes 2 parallel API calls of 120ms each. We cache ONE of them to 10ms "
    "while the other stays 120ms. What is the new total latency of A -> B -> C? "
    "Give the final number in ms and a 2-sentence explanation."
)

# Extended thinking requires max_tokens > budget_tokens and default temperature=1
t0 = time.perf_counter()
resp = client.messages.create(
    model=model_id,
    max_tokens=2048,
    thinking={"type": "enabled", "budget_tokens": 1024},
    messages=[{"role": "user", "content": puzzle}],
)
elapsed = time.perf_counter() - t0

for block in resp.content:
    if block.type == "thinking":
        print(f"[Internal Thinking Preview]: {block.thinking[:180]}...")
    elif block.type == "text":
        print(f"\n[Final Answer ({elapsed:.2f}s)]:\n{block.text.strip()}")
print(f"Total output tokens (includes thinking): {resp.usage.output_tokens}")
```

@tab OpenAI
```python
import os
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
# Use a reasoning-capable model (e.g., o4-mini or GPT-5 family)
model_id = os.getenv("OPENAI_REASONING_MODEL", "o4-mini")

puzzle = (
    "A pipeline has 3 sequential stages: A (40ms), B (120ms), C (60ms). "
    "Stage B makes 2 parallel API calls of 120ms each. We cache ONE of them to 10ms "
    "while the other stays 120ms. What is the new total latency of A -> B -> C? "
    "Give the final number in ms and a 2-sentence explanation."
)

for effort in ("low", "medium"):
    t0 = time.perf_counter()
    resp = client.responses.create(
        model=model_id,
        input=puzzle,
        reasoning={"effort": effort},
    )
    elapsed = time.perf_counter() - t0
    print(f"\n=== reasoning.effort = '{effort}' ({elapsed:.2f}s) ===")
    print(resp.output_text.strip())
    if resp.usage:
        print("Usage:", resp.usage)
```

@tab LangChain
```python
import os
import time
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
puzzle = (
    "A pipeline has 3 sequential stages: A (40ms), B (120ms), C (60ms). "
    "Stage B makes 2 parallel API calls of 120ms each. We cache ONE of them to 10ms "
    "while the other stays 120ms. What is the new total latency of A -> B -> C? "
    "Give the final number in ms and a 2-sentence explanation."
)

for label, budget in (("Thinking OFF", 0), ("Thinking ON", 1024)):
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash"),
        google_api_key=os.getenv("GEMINI_API_KEY"),
        thinking_budget=budget,
    )
    t0 = time.perf_counter()
    resp = llm.invoke(puzzle)
    print(f"\n=== {label} ({time.perf_counter() - t0:.2f}s) ===")
    print(resp.content)
    print("Usage:", resp.usage_metadata)
```
:::

---

:::stage 3 | Architecture & Production Thinking
Step into the Architect's seat: cross-vendor model selection, routing flows, real portability trade-offs, lifecycle hygiene, and incident troubleshooting.
:::

## 7. Architect's View: Model Families, Routing & Lifecycle

Point-release model names evolve across providers, so architects organize models into **three universal capability tiers** rather than memorizing a static list:

| Capability Tier | Best For | Google (AI Studio / Vertex AI) | Anthropic (Claude) | OpenAI | AWS Bedrock (Multi-Model) | Microsoft Foundry (Multi-Model) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier A: Lite / Mini** *(Cheapest & Fastest)* | Routing, classification, PII scrubbing, high-volume extraction, low-latency UX | Gemini Flash-Lite (`gemini-*-flash-lite`) | Claude Haiku family | GPT Mini / Nano family | Amazon Nova Micro/Lite, Claude Haiku, Llama 8B | Phi family, GPT Mini/Nano, Mistral Small |
| **Tier B: Workhorse** *(Best Value Default)* | General chat, RAG synthesis, everyday coding, most production agents | Gemini Flash (`gemini-*-flash`) | Claude Sonnet family | GPT flagship (standard) | Claude Sonnet, Amazon Nova Pro, Llama 70B+ | GPT flagship, Claude Sonnet, DeepSeek |
| **Tier C: Frontier / Deep Reasoning** *(Max Intelligence)* | Complex architecture, hard debugging, autonomous long-horizon agents | Gemini Pro (`gemini-*-pro`) | Claude Opus family | Frontier Pro / High-Reasoning models | Claude Opus, DeepSeek-R1, Nova Premier | Frontier GPT/o-series, DeepSeek-R1 |

### Open-Weight Models & Self-Hosting vs. Managed APIs
Open-weight families (**Google Gemma**, **Meta Llama**, **Qwen**, **DeepSeek**, **Mistral**) can run either on serverless cloud endpoints (Vertex AI Model Garden, AWS Bedrock, Microsoft Foundry) or on self-hosted GPUs (vLLM / Ollama).
- **Default to Managed APIs:** Zero GPU operations, instant access to frontier capabilities, elastic pay-per-token billing.
- **Self-host Open-Weight Models when:** Strict air-gapped or on-prem data residency prohibits external APIs, predictable 24/7 high utilization makes reserved GPU clusters cheaper than per-token APIs, or you require heavy custom weight fine-tuning.

### Model Routing Decision Flow

```mermaid
flowchart TD
    Req["Incoming User / System Task"] --> Q1{"Can normal Python/SQL<br/>solve this deterministically?"}
    Q1 -- "Yes" --> Code["Use Deterministic Code<br/>(Zero LLM cost/hallucination)"]
    Q1 -- "No" --> Q2{"Simple classification, extraction,<br/>or strict low-latency required?"}
    Q2 -- "Yes" --> Lite["Tier A: Lite / Flash-Lite<br/>(Thinking OFF, low temp)"]
    Q2 -- "No" --> Q3{"Deep multi-step reasoning,<br/>hard code, or high-stakes?"}
    Q3 -- "No" --> Workhorse["Tier B: Workhorse / Flash / Sonnet<br/>(Low/Medium thinking)"]
    Q3 -- "Yes" --> Frontier["Tier C: Frontier / Pro / Opus<br/>(Reasoning ON + Eval Guardrails)"]
```

### The Reality of Model Portability (Why Production Switching Is Not "5 Minutes")
While a wrapper library (such as LangChain or LiteLLM) lets you swap a basic "Hello World" call in minutes, **migrating a production GenAI system between vendors is a real engineering effort**, not a one-line config change:
- **Prompt & Formatting Sensitivity:** Prompts tuned for one model family (e.g., XML tags on Claude vs. Markdown sections on Gemini/GPT) frequently behave differently on another.
- **Tool Calling & Structured Output Semantics:** JSON Schema feature support, strict mode coverage, and parallel tool-calling behavior differ across providers.
- **Caching & Reasoning APIs:** Prompt caching thresholds, TTLs, and explicit vs. implicit caching—as well as thinking-budget controls—do not map 1:1.
- **Safety Filters, Quotas & Evals:** Refusal thresholds, rate limits, and edge-case failure modes shift, requiring a full **golden evaluation suite** (Module 13) before switching production traffic.

### Model Lifecycle & Dynamic Discovery
Providers offer three classes of model IDs, with deprecation timelines that vary significantly by tier (preview snapshots may retire within months, while stable enterprise GA releases on Vertex AI, Bedrock, or Foundry often carry 12–24+ month support windows):
1. **Pinned Stable Versions:** Best for production reproducibility—behavior does not silently shift, *provided* you monitor vendor deprecation notices.
2. **Preview / Experimental IDs (`*-preview-*`):** Great for early evaluation; never deploy unguarded to critical production without fallback routing.
3. **Rolling Aliases (`*-latest`):** Convenient for quick prototyping, risky in production because silent underlying upgrades can alter output formatting.

Store model IDs in `.env` / configuration by *logical role* (`FAST_MODEL`, `WORKHORSE_MODEL`, `REASONING_MODEL`) and verify active IDs dynamically:

:::tabs
@tab Google GenAI (Gemini)
```python
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

print(f"{'Model ID':<40} {'Input Limit':>14} {'Output Limit':>14}")
print("-" * 70)
for m in client.models.list():
    actions = getattr(m, "supported_actions", None) or []
    if "generateContent" in actions and "gemini" in (m.name or "").lower():
        name = m.name.removeprefix("models/")
        print(f"{name:<40} {m.input_token_limit or 0:>14,} {m.output_token_limit or 0:>14,}")
```

@tab Anthropic (Claude)
```python
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()

print(f"{'Model ID':<38} {'Display Name'}")
print("-" * 68)
for m in client.models.list().data:
    print(f"{m.id:<38} {m.display_name}")
```

@tab OpenAI
```python
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

models = sorted(m.id for m in client.models.list().data if m.id.startswith(("gpt-", "o")))
for mid in models[:25]:
    print(mid)
```
:::

---

## 8. Architect's Scenario Checks

Practice thinking like a GenAI Architect! Read each production incident, decide your diagnosis and fix, then expand the analysis.

### Scenario 1: The "Frozen" Customer Support UI
> Your team upgraded a customer support chatbot from a fast standard model to a flagship reasoning model. Accuracy improved slightly, but users now complain that the screen stays completely blank for **9–14 seconds** even on simple questions like *"What are your support hours?"*.

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Causes:**
1. **No Model Routing:** Simple FAQ queries are hitting a slow Tier C reasoning model instead of a Tier A Lite/Flash model (or a static FAQ lookup).
2. **Unbounded Thinking Tokens:** The reasoning model generates hundreds or thousands of serial thinking tokens *before* emitting the first visible word, inflating User-Visible TTFT to 9–14s.
3. **Missing Streaming:** If using a blocking call instead of streaming, users wait for the entire Decode phase before seeing any text.

**Fix:**
- Add a lightweight intent router so simple FAQs resolve quickly via a Tier A model with thinking disabled (or a deterministic FAQ lookup).
- Stream all user-facing responses (`generate_content_stream` / `messages.stream`).
- Reserve reasoning models—with an explicit thinking budget cap—strictly for escalated multi-step troubleshooting intents.

</details>

### Scenario 2: The 6× Monthly Bill Surprise
> A team built an overnight job classifying 500,000 support tickets into 8 categories. They used a Tier C frontier model, sent a 1,500-token rubric on every call, and asked the model to *"explain its reasoning in detail before choosing the category"*. Their first monthly bill was 6× over budget.

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Causes:**
1. **Output Token Bloat:** Asking for detailed explanations generated ~250 output tokens × 500,000 = 125M output tokens—and output tokens typically cost several times more than input tokens.
2. **Over-provisioned Model Tier:** 8-class ticket classification is a classic Tier A (Lite/Flash-Lite) task, not a frontier reasoning task.
3. **Missed Caching & Batch Pricing:** Re-sending the same 1,500-token rubric 500,000 times without caching re-billed 750M identical input tokens, and synchronous real-time calls missed asynchronous **Batch API** discounts (commonly ~50% lower pricing in exchange for up to ~24-hour turnaround SLAs).

**Fix:**
- Validate a Tier A Lite/Flash model on a labeled golden dataset (e.g., 200+ representative tickets).
- Output compact JSON (`{"category": "billing", "confidence": 0.94}`) → drops output from ~250 tokens to ~15 tokens.
- Use the provider's **Batch API** for overnight processing, and enable **Prompt Caching** on the shared rubric *provided the static prefix meets the target model's minimum cacheable token threshold* (commonly 1,024–4,096+ tokens; if a 1,500-token prefix falls below a model's threshold, batching + tier downgrade + compact output still deliver major savings). Combined, these optimizations typically cut costs dramatically (often 80%+ depending on exact vendor pricing tiers and cache hit rates).

</details>

### Scenario 3: The Silent JSON Parser Outage
> A contract-extraction microservice parses 20-page PDFs into JSON using `max_output_tokens=1024`. It works on 98% of files, but crashes on 2% of dense contracts with `json.JSONDecodeError: Unterminated string`. API logs show HTTP `200 OK`.

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Cause:**
HTTP `200 OK` only confirms the API call succeeded—not that generation completed. Dense contracts exceeded `1024` output tokens (or shared thinking tokens consumed part of that cap), halting mid-string with `finish_reason = MAX_TOKENS` (`stop_reason = max_tokens` in Claude, `status = incomplete` in OpenAI).

**Fix:**
1. **Always check `finish_reason` / `stop_reason` / `status` before parsing.** Treat truncation as a recoverable error, never valid JSON.
2. Size `max_output_tokens` for P99 document complexity (accounting for any thinking tokens).
3. For very large documents, extract section-by-section instead of forcing one massive JSON payload, paired with strict structured output schemas (Module 03).

</details>

---

## 9. Key Takeaways & Companion Lab Scripts

- **Start Simple:** An LLM is a stateless, probabilistic next-token predictor—use it for language & judgment, and keep exact math, live lookups, and permissions in deterministic code/tools.
- **Tokens Drive Cost & Capacity:** Measure with `count_tokens()` across prose, JSON, code, non-English scripts, and media rather than guessing.
- **Prefill vs. Decode:** Parallel Prefill drives **Model TTFT** (and enables Prompt Caching when prefixes exceed model thresholds); serial Decode (both thinking + visible output tokens) drives **TPOT**, **User-Visible TTFT**, and most of your bill.
- **Guard Your Outputs:** Respect vendor temperature ranges (`0.0–1.0` on Claude vs. `0.0–2.0` on Gemini/OpenAI), bound thinking budgets, and **always** check `finish_reason` to catch `MAX_TOKENS` truncation.
- **Architect for Change:** Externalize logical model tiers (`FAST`, `WORKHORSE`, `REASONING`) in `.env`, discover active models via API, and treat production cross-vendor migration as a full eval-backed engineering change.

### Ready-to-Run Companion Files in `labs/01_llm_fundamentals/`
If you prefer running pre-saved scripts instead of copy-pasting from above:
- `labs/01_llm_fundamentals/00_discover_models.py` — List active Gemini models & limits on your key
- `labs/01_llm_fundamentals/01_tokens_and_latency.py` — Tokenization table + Blocking vs. Streaming TTFT/TPOT benchmark
- `labs/01_llm_fundamentals/02_sampling_and_thinking.py` — Temperature variance + `MAX_TOKENS` guard + Thinking budget trade-off

---

**Next Up:** In **Module 02**, we explore the **Messages API**, roles (`system`, `user`, `model`, `tool`), multimodal payloads (images & PDFs), and **Stateless vs. Stateful APIs** across Google, Claude, OpenAI, AWS Bedrock, and LangChain.
