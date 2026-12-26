# Module 01: LLM Internals, Model Families & Selection Strategy

> [!NOTE]
> **Track:** Track 1 (Beginner) | **Journey:** Complete Beginner → Developer → Architect  
> **Architect Domains:** CCAR-P Domain 6 (Models, Prompting & Context) · AWS AIP-C01 Domain 1 · GCP GenAI Architect  
> **Companion Scripts:** `labs/01_llm_fundamentals/` (plus full copy-paste-and-run examples directly below)

## What You Will Learn

Whether you have never called an AI API before or you are preparing to design enterprise AI systems, this module takes you step-by-step through:
1. **Beginner Intuition:** What a Large Language Model (LLM) actually is in plain English—and when *not* to use one.
2. **Your First Runnable AI Call:** Copy, paste, and run a working Python script in 60 seconds using **Google GenAI (Gemini)**, **Anthropic (Claude)**, **OpenAI**, or **LangChain**.
3. **Under the Hood:** How text and media become **tokens**, and why **Prefill (TTFT)** vs. **Decode (TPOT)** controls speed and cost.
4. **Controlling Outputs:** How to tune `temperature`, `max_output_tokens`, streaming, and **Reasoning ("Thinking") models**—and how to catch silent truncation bugs.
5. **Architect's Model Selection:** How to choose across **Google, Anthropic, OpenAI, AWS Bedrock, and Microsoft Foundry** without getting hit by model deprecation outages.

---

## 1. Starting from Zero: What Is an LLM in Plain English?

If you are brand new to Generative AI, forget the buzzwords for a moment.

Think of a **Large Language Model (LLM)** as an extraordinarily smart **next-piece-of-text predictor**. When you send it text (a **prompt**), it predicts the most helpful next piece of text, one tiny chunk (**token**) at a time, until it finishes answering.

```text
Your Input Prompt  ──▶  [ LLM ]  ──▶  Predicted Next Tokens (One by One)
```

### How Does It Become Smart Enough to Write Code & Reason?
Every modern LLM goes through three training stages before you ever call its API:
1. **Pre-training (Reading the Internet & Code):** The model practices predicting the next token across trillions of words of books, articles, websites, and code. This teaches it language, facts, and programming syntax—**up to a fixed cutoff date**.
2. **Supervised Fine-Tuning (Learning to Follow Instructions):** Humans and curated datasets teach it *how to act like an assistant* (answering questions, following rules, formatting JSON) instead of just completing sentences randomly.
3. **Alignment & Reasoning Training (RLHF / RLVR):** The model is rewarded for being helpful, honest, and safe—and modern "thinking" models are trained with verifiable rewards on math and coding puzzles so they learn to double-check their own work before replying.

### Three Beginner-Critical Facts (That Also Catch Senior Engineers Off Guard)

1. **An LLM has ZERO memory between API calls (Stateless):**
   Think of an LLM like a brilliant consultant with amnesia who resets after every single message. The *only* reason ChatGPT or Gemini "remembers" what you said 3 messages ago is because the app secretly sends your entire previous conversation back to the model on every turn! (You will build this yourself in Module 04.)
2. **An LLM is probabilistic, not like a calculator:**
   In normal Python, `2 + 2` always returns `4` in the exact same way. An LLM rolls weighted probabilities when picking words, so asking the same question twice can produce slightly different phrasing.
3. **An LLM can sound 100% confident even when wrong (Hallucination):**
   If you ask an LLM about your private company database or today's stock price without giving it live data or tools, it won't throw an error—it will politely invent a plausible-sounding answer.

### When Should You Use an LLM — and When Should You Use Normal Code?

| Task | Use an LLM? | Better Choice & Why |
| :--- | :---: | :--- |
| Summarize messy customer emails, PDFs, or meeting transcripts | **Yes** | Unstructured language is where LLMs shine. |
| Extract fields from invoices or classify support tickets | **Yes (Fast/Lite model)** | Regex breaks whenever layouts or phrasing vary. |
| Draft code, explain errors, brainstorm architecture trade-offs | **Yes (Workhorse/Reasoning)** | Handles ambiguous intent and synthesizes context. |
| Calculate taxes, totals, or enforce user permissions | **No** | Use deterministic Python/SQL—100% exact, instant, auditable. |
| Look up live inventory, order status, or today's weather | **Not alone** | Connect your database/API as a **Tool** (Module 05). |
| Score 10 million tabular rows for credit fraud | **No** | Classical ML (XGBoost/LightGBM) is 1,000× faster and cheaper. |

> [!IMPORTANT]
> **Golden Rule for Both Beginners and Architects:** Use the LLM for *language, ambiguity, and judgment*. Use normal code and databases for *exact math, security checks, and live facts*.

---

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

Every example below calls `load_dotenv()` from the **`python-dotenv`** package (`pip install python-dotenv`), which automatically reads your `.env` file into Python's environment!

> [!TIP]
> **Multi-SDK Tabs:** Every code example in this course includes tabs for **Google GenAI (Gemini)**, **Anthropic (Claude)**, **OpenAI**, and **LangChain**. Clicking any tab automatically switches all examples on the page to your chosen SDK!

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

# LangChain gives a unified .invoke() interface across providers.
# Swap ChatGoogleGenerativeAI -> ChatAnthropic or ChatOpenAI to switch vendors.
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

Notice something crucial: **all four SDKs do the exact same conceptual thing**—send text over HTTPS to a hosted model and return generated text. Once you understand the underlying concepts, switching between Google, Claude, OpenAI, or LangChain takes minutes.

---

## 3. Under the Hood: Tokens, Prefill & Decode

Now let's peel back the curtain on *what actually happens* between calling `generate_content()` and seeing text on your screen.

![Inside a Single LLM Inference Request](../assets/svg/llm-request-lifecycle.svg)

### A. What Is a Token? (The Currency of GenAI)
An LLM never reads raw letters or whole words. First, a **Tokenizer** chops your input into numbered pieces called **tokens** (subwords):
- Common English words are 1 token: `"apple"` → `[18942]`
- Rare or long words split into multiple tokens: `"tokenization"` → `["token", "ization"]`
- Punctuation, spaces, JSON brackets, and indentation all cost tokens!

**Quick Mental Rules:**
- **English text:** `1 token ≈ 4 characters ≈ 0.75 words` (`1,000 tokens ≈ 750 words`).
- **JSON & Code:** Pretty-printed JSON with lots of spaces/newlines uses more tokens than minified JSON.
- **Non-English languages** (Hindi, Tamil, Arabic, Japanese, etc.): Often require **1.5× to 3× more tokens** for the same sentence.
- **Images, PDFs, Audio & Video:** Multimodal models like Gemini convert images, PDF pages, and audio/video seconds into token counts too!
- **Why LLMs struggle with spelling/character counts:** Because the model sees `"strawberry"` as 2–3 subword IDs instead of 10 individual letters, asking *"How many R's are in strawberry?"* is surprisingly hard without reasoning or a Python code tool.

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
    # Anthropic provides a free token-counting endpoint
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
import tiktoken

# OpenAI modern models use the o200k_base tokenizer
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

### B. Prefill vs. Decode — Why Speed & Pricing Work the Way They Do

Every inference call runs in **two very different GPU phases**:

1. **Prefill Phase (Reading Your Prompt — Parallel):**
   The GPU reads *all* of your input tokens at once in parallel and builds an internal memory structure called the **KV (Key–Value) Cache**.
   - **Metric you feel:** **TTFT (Time-to-First-Token)** — how long you wait before the *first* word starts appearing.
   - **Bonus:** Because Prefill processes prefixes identically every time, providers can save and reuse the KV Cache for repeated system prompts or documents. That is how **Prompt Caching** (Module 04) cuts input cost and TTFT by 50%–90%!

2. **Decode Phase (Writing the Answer — Serial, One Token at a Time):**
   The GPU generates **1 token**, feeds it back into itself, generates the next token, and repeats until finished.
   - **Metric you feel:** **TPOT (Time-Per-Output-Token)** (in ms/token, or inverted as **tokens/second**).
   - **Why output tokens cost 3×–10× more than input tokens:** Generating 1,000 tokens one-by-one ties up GPU memory bandwidth far longer than reading 1,000 tokens in parallel.

### The Architect's Latency & Cost Formulas

```text
Total Latency  =  TTFT (Network + Prefill + Thinking)
                + (Visible Output Tokens × TPOT)

Total Cost     =  (Uncached Input Tokens × Price_in)
                + (Cached Input Tokens   × Price_cached)
                + ((Thinking Tokens + Visible Output Tokens) × Price_out)
```

### Why Streaming Matters for User Experience
Without streaming, your app waits for the **entire** answer to finish before printing a single word. With **streaming**, tokens print the instant Prefill finishes—cutting perceived wait time from 6+ seconds down to ~0.5 seconds!

#### Copy-Paste & Run: Streaming & Measuring TTFT / TPOT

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
in_toks = (last_usage.prompt_token_count or 0) if last_usage else 0
tpot_ms = ((total_s - (ttft or total_s)) / max(out_toks, 1)) * 1000

print(f"\n\n--- Metrics ---")
print(f"TTFT: {ttft:.2f}s | Total: {total_s:.2f}s | TPOT: {tpot_ms:.1f} ms/tok")
print(f"Tokens -> input: {in_toks}, output: {out_toks}")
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
print(f"TTFT: {ttft:.2f}s | Total: {total_s:.2f}s | TPOT: {tpot_ms:.1f} ms/tok")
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
print(f"TTFT: {ttft:.2f}s | Total: {total_s:.2f}s | TPOT: {tpot_ms:.1f} ms/tok")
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
print(f"TTFT: {ttft:.2f}s | Total: {total_s:.2f}s")
```
:::

---

## 4. Controlling Outputs: Sampling, `max_output_tokens` & `finish_reason`

At every decode step, the model assigns a probability to every word/token in its vocabulary (e.g., `"Paris": 92%`, `"Lyon": 4%`, `"London": 1%`). **Sampling controls** let you dial how strictly or creatively it picks from those probabilities.

| Control | Plain-English Meaning | Low Value | High Value |
| :--- | :--- | :--- | :--- |
| **`temperature`** | The "creativity / randomness dial" (`0.0` to `2.0`). | `0.0` = almost always picks the #1 most likely token. Consistent & factual. | `1.0–1.4` = takes more creative risks. Diverse, higher chance of drifting off-topic. |
| **`top_p`** (Nucleus) | Only consider the top tokens whose combined probability reaches `p`. | `0.2` = ignores rare/unusual words completely. | `0.95–1.0` = keeps almost the entire vocabulary tail. |
| **`top_k`** | Only consider the top `k` candidate tokens (Gemini & Claude; not OpenAI). | `k = 1` = always pick the single top token. | `k = 40–64` = moderate variety. |
| **`max_output_tokens`** | Hard ceiling on how many tokens the model may generate. | Prevents runaway bills or essays when you want a short answer. | Necessary for long code or detailed analysis. |
| **`stop_sequences`** | Exact text strings that immediately stop generation when hit. | Great for stopping before unwanted trailing sections. | Keep short (usually ≤ 5 sequences). |

### Practical Tuning Cheat Sheet

| What You Are Building | Recommended `temperature` | Tip |
| :--- | :---: | :--- |
| JSON extraction, SQL generation, classification, tool calling | **`0.0` – `0.2`** | Keep focused and predictable. |
| Q&A, customer support, RAG answers, summaries | **`0.2` – `0.5`** | Natural prose without wild invention. |
| Brainstorming, ad copy, creative stories | **`0.7` – `1.0`** | Tweak `temperature` OR `top_p`, not both aggressively. |
| Reasoning / Thinking models | **Provider default** | Keep default (`1.0`) when thinking is active; some models reject custom temperature with thinking enabled. |

> [!WARNING]
> **Common Myth:** "`temperature = 0` makes outputs 100% identical forever."  
> In reality, it makes outputs *near*-deterministic. GPU floating-point batching and Mixture-of-Experts (MoE) routing can still cause tiny variations on near-ties. Never rely on `temperature=0` alone for strict JSON or security guarantees—always validate in Python.

### Always Check `finish_reason` / `stop_reason`!
When an API call returns HTTP `200 OK`, it only means the network succeeded—**not** that the model finished its sentence! Always inspect *why* it stopped:
- **`STOP` / `end_turn` / `completed`**: Normal completion.
- **`MAX_TOKENS` / `max_tokens` / `incomplete`**: **Silent truncation!** Your JSON is cut in half and `json.loads()` will crash unless you check this first.
- **`SAFETY` / `refusal`**: Blocked by safety filters—display a safe fallback message.
- **`TOOL_CALL` / `tool_use`**: The model paused to ask your code to run a tool (Module 05).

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

# 1. Compare temperature 0.0 vs 1.0 (Claude temperature range is 0.0 to 1.0)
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

Think of the **Context Window** as the size of the model's **working desk** (measured in tokens: e.g., 128K, 200K, 1M, or 2M tokens). Everything the model can see on this request—your instructions, chat history, documents, tool outputs, and its own reply—must fit on that desk.

Here is the crucial distinction beginners learn early and architects design around every day:
- **Advertised Context Window:** The maximum pile of paper the desk can hold before the API throws an error (`400 Context Length Exceeded`).
- **Effective Context Window (Attention Budget):** How much information the model can actually track with sharp accuracy. Just like a human working at a cluttered desk buried under 500 sticky notes, stuffing irrelevant logs and old tool outputs into the prompt causes **Context Rot** (missed instructions, higher latency, and wasted money).

In **Module 04**, we will build full engineering strategies for managing this desk: **turn deletion, stale tool-output clearing, invariant-preserving compaction, progressive disclosure, and prompt caching**.

---

## 6. Standard Models vs. Reasoning ("Thinking") Models

Imagine asking someone two very different questions:
1. *"What is the capital of France?"* → Instant recall. No scratchpad needed.
2. *"A pipeline has 3 sequential stages A (40ms), B (120ms), C (60ms). Stage B runs 2 parallel calls of 120ms each, and we cache only ONE of them down to 10ms. What is the new total latency?"* → If you blurt out an answer immediately, it is easy to subtract 110ms by mistake! If you pause and sketch it on a scratchpad, you realize the parallel stage still waits for the slower 120ms call (`max(10, 120) = 120ms`), so the total stays `220ms`.

**Reasoning ("Thinking") Models** work the exact same way: before printing their answer, they generate private **thinking tokens** (an internal scratchpad) to plan, verify constraints, and catch mistakes.

> [!CAUTION]
> **The Hidden Cost & Latency Rule:** Thinking tokens are **billed as output tokens** and run *before* the user sees the first word (increasing TTFT). Turn thinking **OFF or LOW** for simple classification/extraction/FAQs, and turn it **ON** (with a budget cap!) for multi-step debugging, architecture, math, and complex agent planning.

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
    print(f"Latency: {elapsed:.2f}s | Thinking tokens: {think_toks} | Output tokens: {u.candidates_token_count}")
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

# Extended thinking requires max_tokens > budget_tokens (and default temperature=1)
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

## 7. Architect's View: Model Families, Routing & Lifecycle

Now let's step into the **Architect's seat**. Model version numbers change every few months, so never memorize a static list—learn the **three universal tiers** shared by every major AI vendor and cloud platform:

| Capability Tier | Best For | Google (AI Studio / Vertex AI) | Anthropic (Claude) | OpenAI | AWS Bedrock (Multi-Model) | Microsoft Foundry (Multi-Model) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier A: Lite / Mini** *(Cheapest & Fastest)* | Routing, classification, PII scrubbing, high-volume extraction, sub-second UX | Gemini Flash-Lite (`gemini-*-flash-lite`) | Claude Haiku family | GPT Mini / Nano family | Amazon Nova Micro/Lite, Claude Haiku, Llama 8B | Phi family, GPT Mini/Nano, Mistral Small |
| **Tier B: Workhorse** *(Best Value Default)* | General chat, RAG synthesis, everyday coding, most production agents | Gemini Flash (`gemini-*-flash`) | Claude Sonnet family | GPT flagship (standard) | Claude Sonnet, Amazon Nova Pro, Llama 70B+ | GPT flagship, Claude Sonnet, DeepSeek |
| **Tier C: Frontier / Deep Reasoning** *(Max Intelligence)* | Complex architecture, hard debugging, autonomous long-horizon agents | Gemini Pro (`gemini-*-pro`) | Claude Opus family | Frontier Pro / High-Reasoning models | Claude Opus, DeepSeek-R1, Nova Premier | Frontier GPT/o-series, DeepSeek-R1 |

### Open-Weight Models & Self-Hosting vs. Managed APIs
Open-weight families (**Google Gemma**, **Meta Llama**, **Qwen**, **DeepSeek**, **Mistral**) can run either on serverless cloud endpoints (Vertex AI Model Garden, Bedrock, Foundry) or on your own GPUs (vLLM / Ollama).
- **Start with Managed APIs:** Zero GPU operations, instant access to frontier models, pay only for tokens used.
- **Self-host Open-Weight Models only when:** Strict air-gapped/on-prem rules forbid external APIs, you have steady 24/7 high traffic where reserved GPUs beat per-token billing, or you need deep custom fine-tuning.

### Model Routing Decision Flow

```mermaid
flowchart TD
    Req["Incoming User / System Task"] --> Q1{"Can normal Python/SQL<br/>solve this deterministically?"}
    Q1 -- "Yes" --> Code["Use Deterministic Code<br/>(Zero LLM cost/hallucination)"]
    Q1 -- "No" --> Q2{"Simple classification, extraction,<br/>or latency < 1s required?"}
    Q2 -- "Yes" --> Lite["Tier A: Lite / Flash-Lite<br/>(Thinking OFF, temp ~0)"]
    Q2 -- "No" --> Q3{"Deep multi-step reasoning,<br/>hard code, or high-stakes?"}
    Q3 -- "No" --> Workhorse["Tier B: Workhorse / Flash / Sonnet<br/>(Low/Medium thinking)"]
    Q3 -- "Yes" --> Frontier["Tier C: Frontier / Pro / Opus<br/>(Reasoning ON + Eval Guardrails)"]
```

### Never Hardcode Model Strings — Discover Active Models Dynamically
Providers ship three ID types: **Pinned Stable** (reproducible, track deprecation dates), **Preview** (`*-preview-*`, fast-moving, never leave unguarded in critical prod), and **Rolling Aliases** (convenient in dev, can silently shift behavior in prod).

Always store model IDs in `.env` / config by *logical role* (`FAST_MODEL`, `REASONING_MODEL`) and run this quick discovery script whenever checking what models your API key supports:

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

Practice thinking like a GenAI Architect! Read each real-world scenario, decide what you would do, then click to reveal the analysis.

### Scenario 1: The "Frozen" Customer Support UI
> Your team upgraded a customer support chatbot from a fast standard model to a flagship reasoning model. Accuracy improved slightly, but users now complain that the screen stays completely blank for **9–14 seconds** even on simple questions like *"What are your support hours?"*.

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Causes:**
1. **No Model Routing:** Simple FAQ queries are hitting a slow Tier C reasoning model instead of a Tier A Lite/Flash model (or a static FAQ lookup).
2. **Unbounded Thinking Tokens:** The reasoning model generates hundreds/thousands of hidden thinking tokens *before* emitting the first visible word, ballooning TTFT to 9–14s.
3. **Missing Streaming:** If using a blocking call instead of streaming, users wait for the entire decode phase before seeing anything.

**Fix:**
- Add a lightweight intent router so simple FAQs resolve in `< 500ms` via a Tier A model with thinking disabled (`thinking_budget=0`).
- Stream all user-facing responses (`generate_content_stream` / `messages.stream`).
- Reserve reasoning models—with a bounded thinking budget—strictly for escalated troubleshooting intents.

</details>

### Scenario 2: The 6× Monthly Bill Surprise
> A team built an overnight job classifying 500,000 support tickets into 8 categories. They used a Tier C frontier model, sent a 1,500-token rubric on every call, and asked the model to *"explain its reasoning in detail before choosing the category"*. Their first monthly bill was 6× over budget.

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Causes:**
1. **Output Token Bloat:** Asking for detailed explanations generated ~250 output tokens × 500,000 = 125M output tokens—and output tokens cost 3×–10× more than input tokens.
2. **Over-provisioned Model Tier:** 8-class ticket classification is a classic Tier A (Lite/Flash-Lite) task, not a frontier reasoning task.
3. **No Caching & No Batch API:** Re-sending the same 1,500-token rubric 500,000 times without Prompt Caching re-billed 750M identical input tokens, and synchronous calls missed ~50% Batch API discounts.

**Fix:**
- Validate a Tier A Lite/Flash model on 200 labeled tickets.
- Output compact JSON (`{"category": "billing", "confidence": 0.94}`) → drops output from ~250 tokens to ~15 tokens.
- Enable **Prompt Caching** on the shared rubric and use the provider's **Batch API** for overnight jobs (85%–95% cost reduction).

</details>

### Scenario 3: The Silent JSON Parser Outage
> A contract-extraction microservice parses 20-page PDFs into JSON using `max_output_tokens=1024`. It works on 98% of files, but crashes on 2% of dense contracts with `json.JSONDecodeError: Unterminated string`. API logs show HTTP `200 OK`.

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Cause:**
HTTP `200 OK` only confirms the request succeeded—not that generation completed. Dense contracts exceeded `1024` output tokens, halting mid-string with `finish_reason = MAX_TOKENS` (`stop_reason = max_tokens` in Claude, `status = incomplete` in OpenAI).

**Fix:**
1. **Always check `finish_reason` / `stop_reason` before parsing.** Treat truncation as a recoverable error, never valid JSON.
2. Size `max_output_tokens` for P99 complexity (accounting for any thinking tokens).
3. For huge documents, extract section-by-section instead of forcing one massive JSON blob (paired with strict schemas in Module 03).

</details>

---

## 9. Key Takeaways & Companion Lab Scripts

- **Start Simple:** An LLM is a stateless, probabilistic next-token predictor—use it for language & judgment, and keep exact math/rules in Python & SQL.
- **Tokens Drive Everything:** English ≈ 4 chars/token; JSON, code, non-English scripts, and media consume tokens differently—measure with `count_tokens()`.
- **Prefill vs. Decode:** Input tokens drive **TTFT** (parallel, cacheable); output + thinking tokens drive **TPOT** and most of your **cost**. Always stream user-facing chat!
- **Guard Your Outputs:** Tune `temperature` to the task, bound thinking budgets, and **always** check `finish_reason` to catch silent `MAX_TOKENS` truncation.
- **Think in Tiers, Not Hardcoded Names:** Abstract models into `FAST`, `WORKHORSE`, and `REASONING` tiers in `.env`.

### Ready-to-Run Companion Files in `labs/01_llm_fundamentals/`
If you prefer running pre-saved scripts instead of copy-pasting from above:
- `labs/01_llm_fundamentals/00_discover_models.py` — List active Gemini models & limits on your key
- `labs/01_llm_fundamentals/01_tokens_and_latency.py` — Tokenization table + Blocking vs. Streaming TTFT/TPOT benchmark
- `labs/01_llm_fundamentals/02_sampling_and_thinking.py` — Temperature variance + `MAX_TOKENS` guard + Thinking budget trade-off

---

**Next Up:** In **Module 02**, we explore the **Messages API**, roles (`system`, `user`, `model`, `tool`), multimodal payloads (images & PDFs), and **Stateless vs. Stateful APIs** across Google, Claude, OpenAI, AWS Bedrock, and LangChain.
