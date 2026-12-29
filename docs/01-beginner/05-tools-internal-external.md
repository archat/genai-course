# Module 05: Tools — Internal vs. External & Reliable Tool Design

> [!NOTE]
> **Track:** Track 1 (Beginner — Final Track 1 Module) | **Journey:** Plain-English Intuition → Hands-On Development → Architecture & Production Thinking  
> **Official Certification Alignment:** Anthropic CCAR-F Domain 2 (*Tool Design & MCP Integration*, 18%) · Anthropic CCAR-P v1.1 Domain 3 (*Integration*, 21%) · AWS AIP-C01 Domain 2 (*Implementation and Integration*, 26%) · Google Cloud Generative AI Leader Domain 2  
> **Companion Scripts:** `labs/05_tools_internal_external/` (plus complete copy-paste-and-run examples directly below)

## What You Will Learn

Without tools, an LLM is trapped inside its training cutoff—it cannot check live order status, run exact Python math, search today's news, or update a ticket. **Tools (Function Calling)** are the bridge that turns a text generator into an actionable software system and sets the foundation for Track 2's Agent Loops and MCP servers.

This module takes you step-by-step through three progressive stages:

1. **[Stage 1 — Plain-English Intuition](#stage-1-plain-english-intuition):** The #1 rule of tool calling (the LLM *requests* tool calls; **your code** executes them), the difference between **Internal (Provider-Hosted)** tools and **External (Custom)** tools, and how to write crisp, non-overlapping tool descriptions.
2. **[Stage 2 — Hands-On Development](#stage-2-hands-on-development):** Copy-paste-and-run Python examples across **Google GenAI (Gemini)**, **Anthropic (Claude)**, **OpenAI**, **AWS Bedrock Converse**, and **LangChain**—covering built-in hosted tools (Google Search & Code Execution), explicit manual custom tool round-trips, `tool_choice` modes & parallel calls, and idempotent write tools with structured error recovery.
3. **[Stage 3 — Architecture & Production Thinking](#stage-3-architecture-and-production-thinking):** Full two-path tool architecture, cross-vendor tool-calling nuances, automatic vs. manual execution trade-offs, idempotency & error sanitization, and 3 Architect certification scenarios.

---

:::stage 1 | Plain-English Intuition
Master how tool calling actually works under the hood so you never confuse model reasoning with code execution.
:::

## 1. The #1 Mental Model: The LLM Never Runs Your Private Code

Beginners often assume that giving an LLM a Python function means the LLM runs that function inside Google's or OpenAI's datacenter. **For External (Custom) Tools, that is false!**

Here is the actual 4-step handshake for a custom tool:
1. **Declare:** Your app sends the prompt *plus* a menu of JSON tool definitions (name, description, parameter schema).
2. **Request:** Instead of answering in plain text, the LLM pauses and emits a structured JSON **tool call** (e.g., `get_order_status(order_id="ORD-441")`).
3. **Execute:** **Your Python application** validates the arguments, checks permissions, runs the actual DB/API query, and captures the result.
4. **Observe & Answer:** Your app sends that tool result back to the LLM in a follow-up request, and the LLM turns the live data into a grounded answer.

### Internal (Provider-Hosted) Tools vs. External (Custom) Tools

| Dimension | Internal / Provider-Hosted Tools | External / Custom Tools |
| :--- | :--- | :--- |
| **Where Code Runs** | Inside the **AI provider's managed cloud sandbox** | Inside **your own Python process, VPC, backend, or MCP server** |
| **Examples** | Google Search Grounding, Gemini Code Execution, URL Context; OpenAI Web Search, File Search, Code Interpreter; Anthropic Web Search / Code Execution; AWS Bedrock AgentCore Code Interpreter / Browser | SQL database queries, internal ERP/CRM REST APIs, payment/refund endpoints, Jira/Slack actions, local file system tools |
| **Network Round-Trips** | Provider executes the tool internally before returning the final grounded answer (often 1 API call from your app). | Requires **at least 2 API calls** (Call 1 emits `tool_call` → your app executes → Call 2 sends `tool_result`). |
| **Access to Private Data** | Public web or files uploaded to the provider's sandbox (no direct access to your private VPC DB). | **Full controlled access** to private internal databases, secrets, and enterprise systems. |
| **Setup & Maintenance** | Toggle a config flag—zero sandbox infrastructure to maintain. | You own schemas, auth/IAM, validation, idempotency, timeouts, and observability. |

### Tool Descriptions Are the UI for the LLM
An LLM decides *which* tool to call and *what* arguments to pass strictly by reading your **tool name, description, and parameter schema**.

| Weak Tool Design (Causes Wrong Calls) | Strong Tool Design (High Accuracy) |
| :--- | :--- |
| Name: `get_data` · Description: `"Gets info"` | Name: `get_order_status` · Description: `"Look up live fulfillment status and tracking ID for a single customer order. Use ONLY when you have an exact order_id (e.g., ORD-1234). Do NOT use for billing invoices."` |
| Parameter: `date: str` | Parameter: `start_date: str` (`"ISO-8601 date YYYY-MM-DD in UTC"`) |
| 30 overlapping tools (`fetch_user`, `get_customer`, `lookup_acct_v2`) | Small, sharply scoped set of distinct tools with non-overlapping responsibilities |

### Quick Knowledge Check (Beginner Checkpoint)

Test your understanding before moving into Stage 2 code:

**1. When you define a custom `query_postgres_orders(order_id)` tool and call the Gemini or Claude API, where does the SQL query actually execute?**
<details>
<summary>Check Answer & Explanation</summary>

**Inside your own application / infrastructure—never on the LLM provider's servers.** The LLM only returns a structured JSON request saying *"please call `query_postgres_orders` with `order_id='ORD-441'`"*. Your application executes the SQL query using your credentials and sends only the sanitized result back to the model.

</details>

**2. When should you prefer an Internal (Provider-Hosted) tool like Gemini Code Execution over a custom local tool?**
<details>
<summary>Check Answer & Explanation</summary>

When the task needs general public web search or isolated sandboxed Python computation (e.g., crunching math, parsing an uploaded CSV, running statistical calculations) **without** needing access to your private VPC databases or internal APIs—saving you from building and securing your own code-execution sandbox.

</details>

**3. Why is giving an LLM 35 tiny, overlapping tools with vague descriptions an architectural anti-pattern?**
<details>
<summary>Check Answer & Explanation</summary>

First, every tool schema consumes input tokens on every turn. Second, overlapping names and vague descriptions cause **tool-selection confusion** (the model picks the wrong tool or invents arguments). Consolidate related operations, write crystal-clear "when to use / when NOT to use" descriptions, and keep active tool sets small and focused.

</details>

---

:::stage 2 | Hands-On Development
Build real Internal (Hosted) tool calls, explicit External (Custom) tool round-trips, `tool_choice` controls, parallel calls, and idempotent write tools with structured error recovery. All examples load keys via `python-dotenv`.
:::

## 2. Internal (Provider-Hosted) Tools: Live Web Grounding & Code Execution

Enable built-in capabilities with zero local tool execution code.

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

# 1. Built-in Google Search Grounding (live public web facts + citations)
search_resp = client.models.generate_content(
    model=model_id,
    contents="What is the latest stable Python 3 release version? Answer in 1 sentence.",
    config=types.GenerateContentConfig(
        tools=[types.Tool(google_search=types.GoogleSearch())],
    ),
)
print("=== Google Search Grounding ===")
print((search_resp.text or "").strip())

# 2. Built-in Sandboxed Code Execution (exact math & data computation—no LLM mental math!)
code_resp = client.models.generate_content(
    model=model_id,
    contents="Calculate the exact compound interest on $12,500 at 7.35% compounded monthly for 9 years.",
    config=types.GenerateContentConfig(
        tools=[types.Tool(code_execution=types.ToolCodeExecution())],
    ),
)
print("\n=== Gemini Code Execution ===")
print((code_resp.text or "").strip())
```

@tab Anthropic (Claude)
**Install:** `pip install anthropic python-dotenv`

```python
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
model_id = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")

# Anthropic server-side Web Search tool (availability depends on org/account settings)
response = client.messages.create(
    model=model_id,
    max_tokens=400,
    tools=[
        {
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": 3,
        }
    ],
    messages=[
        {"role": "user", "content": "What is the latest stable Python 3 release version? Answer in 1 sentence."}
    ],
)

for block in response.content:
    if block.type == "text":
        print(block.text)
```

@tab OpenAI
**Install:** `pip install openai python-dotenv`

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
model_id = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

# OpenAI Responses API native hosted web_search tool
response = client.responses.create(
    model=model_id,
    tools=[{"type": "web_search"}],
    input="What is the latest stable Python 3 release version? Answer in 1 sentence.",
)

print(response.output_text)
```

@tab LangChain
**Install:** `pip install langchain langchain-google-genai python-dotenv`

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

# Pass provider-native hosted tool definitions via .bind_tools()
search_llm = llm.bind_tools([{"google_search": {}}])
resp = search_llm.invoke("What is the latest stable Python 3 release version? Answer in 1 sentence.")
print(resp.content)
```
:::

---

## 3. External (Custom) Tool Calling: Explicit 2-Step Round-Trip

Notice how we handle tool execution **explicitly in our own Python code** instead of hiding it inside automatic SDK magic. *(Tip: `google-genai` can auto-execute raw Python functions if you pass a callable directly, **but** in production you should keep execution explicit so you can enforce auth checks, argument validation, idempotency keys, and Pre/Post-Tool hooks!)*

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

# 1. Local backend function (pretend this queries PostgreSQL / an internal API)
ORDERS_DB = {
    "ORD-101": {"status": "shipped", "carrier": "BlueDart", "eta": "2026-12-31"},
    "ORD-102": {"status": "processing", "carrier": None, "eta": "2027-01-03"},
}

def get_order_status(order_id: str) -> dict:
    order = ORDERS_DB.get(order_id.upper())
    if not order:
        return {"status": "error", "code": "NOT_FOUND", "hint": f"No order matching '{order_id}'."}
    return {"status": "ok", "order_id": order_id.upper(), **order}

# 2. Explicit tool declaration (manual execution—safe for production!)
order_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_order_status",
            description="Look up live shipping status and ETA for a single order_id (format ORD-XXX).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"order_id": types.Schema(type=types.Type.STRING, description="Exact order ID, e.g., ORD-101")},
                required=["order_id"],
            ),
        )
    ]
)

history = [types.Content(role="user", parts=[types.Part.from_text(text="Where is my order ORD-101?")])]
config = types.GenerateContentConfig(tools=[order_tool], temperature=0.0)

# Call 1: Model emits function_call request
resp1 = client.models.generate_content(model=model_id, contents=history, config=config)
history.append(resp1.candidates[0].content)

if resp1.function_calls:
    tool_response_parts = []
    for fc in resp1.function_calls:
        print(f"[App Executing] {fc.name}({dict(fc.args)})")
        result = get_order_status(**dict(fc.args))
        tool_response_parts.append(types.Part.from_function_response(name=fc.name, response=result))

    # Call 2: Send tool observation back -> Model produces grounded reply
    history.append(types.Content(role="user", parts=tool_response_parts))
    resp2 = client.models.generate_content(model=model_id, contents=history, config=config)
    print("Final Answer:", (resp2.text or "").strip())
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

ORDERS_DB = {"ORD-101": {"status": "shipped", "carrier": "BlueDart", "eta": "2026-12-31"}}

tools = [
    {
        "name": "get_order_status",
        "description": "Look up live shipping status and ETA for a single order_id (format ORD-XXX).",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "Exact order ID, e.g., ORD-101"}},
            "required": ["order_id"],
        },
    }
]

messages = [{"role": "user", "content": "Where is my order ORD-101?"}]
resp1 = client.messages.create(model=model_id, max_tokens=300, temperature=0.0, tools=tools, messages=messages)

if resp1.stop_reason == "tool_use":
    messages.append({"role": "assistant", "content": resp1.content})
    tool_results = []
    for block in resp1.content:
        if block.type == "tool_use":
            print(f"[App Executing] {block.name}({block.input})")
            res = ORDERS_DB.get(block.input["order_id"], {"status": "error", "code": "NOT_FOUND"})
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(res),
            })
    messages.append({"role": "user", "content": tool_results})
    resp2 = client.messages.create(model=model_id, max_tokens=300, temperature=0.0, tools=tools, messages=messages)
    print("Final Answer:", resp2.content[0].text.strip())
```

@tab OpenAI
```python
import json
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
model_id = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

ORDERS_DB = {"ORD-101": {"status": "shipped", "carrier": "BlueDart", "eta": "2026-12-31"}}

tools = [
    {
        "type": "function",
        "name": "get_order_status",
        "description": "Look up live shipping status and ETA for a single order_id (format ORD-XXX).",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
        "strict": True,
    }
]

items = [{"role": "user", "content": "Where is my order ORD-101?"}]
resp1 = client.responses.create(model=model_id, temperature=0.0, tools=tools, input=items, store=False)
items.extend(resp1.output)

for item in resp1.output:
    if item.type == "function_call":
        args = json.loads(item.arguments)
        print(f"[App Executing] {item.name}({args})")
        res = ORDERS_DB.get(args["order_id"], {"status": "error", "code": "NOT_FOUND"})
        # OpenAI Responses API uses top-level `function_call_output` items matched by `call_id`
        items.append({
            "type": "function_call_output",
            "call_id": item.call_id,
            "output": json.dumps(res),
        })

resp2 = client.responses.create(model=model_id, temperature=0.0, tools=tools, input=items, store=False)
print("Final Answer:", resp2.output_text.strip())
```

@tab AWS Bedrock Converse
```python
import os
from dotenv import load_dotenv
import boto3

load_dotenv()
bedrock = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
model_id = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-20250514-v1:0")

ORDERS_DB = {"ORD-101": {"status": "shipped", "carrier": "BlueDart", "eta": "2026-12-31"}}

tool_config = {
    "tools": [
        {
            "toolSpec": {
                "name": "get_order_status",
                "description": "Look up live shipping status and ETA for a single order_id.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {"order_id": {"type": "string"}},
                        "required": ["order_id"],
                    }
                },
            }
        }
    ]
}

messages = [{"role": "user", "content": [{"text": "Where is my order ORD-101?"}]}]
resp1 = bedrock.converse(modelId=model_id, messages=messages, toolConfig=tool_config)

if resp1["stopReason"] == "tool_use":
    assistant_msg = resp1["output"]["message"]
    messages.append(assistant_msg)
    tool_results = []
    for block in assistant_msg["content"]:
        if "toolUse" in block:
            tu = block["toolUse"]
            res = ORDERS_DB.get(tu["input"]["order_id"], {"status": "error", "code": "NOT_FOUND"})
            tool_results.append({
                "toolResult": {"toolUseId": tu["toolUseId"], "content": [{"json": res}]}
            })
    messages.append({"role": "user", "content": tool_results})
    resp2 = bedrock.converse(modelId=model_id, messages=messages, toolConfig=tool_config)
    print("Final Answer:", resp2["output"]["message"]["content"][0]["text"])
```

@tab LangChain
```python
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
ORDERS_DB = {"ORD-101": {"status": "shipped", "carrier": "BlueDart", "eta": "2026-12-31"}}

@tool
def get_order_status(order_id: str) -> dict:
    """Look up live shipping status and ETA for a single order_id (format ORD-XXX)."""
    return ORDERS_DB.get(order_id.upper(), {"status": "error", "code": "NOT_FOUND"})

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.0,
).bind_tools([get_order_status])

msgs = [HumanMessage(content="Where is my order ORD-101?")]
ai_msg = llm.invoke(msgs)
msgs.append(ai_msg)

for call in ai_msg.tool_calls:
    print(f"[App Executing] {call['name']}({call['args']})")
    result = get_order_status.invoke(call["args"])
    msgs.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

final_msg = llm.invoke(msgs)
print("Final Answer:", final_msg.content)
```
:::

---

## 4. Controlling Tool Selection (`tool_choice`) & Parallel Tool Calls

Modern LLMs can emit **multiple parallel tool calls in a single turn** (e.g., checking *both* `ORD-101` and `ORD-102` simultaneously!)—so always iterate over **all** tool call blocks in the response, never just `calls[0]`.

You can also govern *whether* the model may call tools using **`tool_choice` / `FunctionCallingConfigMode`**:

| Mode | Behavior | Google GenAI | Anthropic | OpenAI |
| :--- | :--- | :--- | :--- | :--- |
| **Auto (Default)** | Model decides whether to reply in text or call 1+ tools | `mode="AUTO"` | `{"type": "auto"}` | `"auto"` |
| **Required / Any** | Model *must* call at least one declared tool | `mode="ANY"` | `{"type": "any"}` | `"required"` |
| **Specific Tool** | Force one exact tool by name | `mode="ANY", allowed_function_names=[...]` | `{"type": "tool", "name": "..."}` | `{"type": "function", "name": "..."}` |
| **Disabled / None** | Keep tool history visible, forbid calling tools on this turn | `mode="NONE"` | `{"type": "none"}` | `"none"` |

> [!WARNING]
> **Provider Nuance (Anthropic Extended Thinking):** On Anthropic Claude, forced tool selection (`"any"` or `"tool"`) is **incompatible with Extended Thinking enabled**—only `"auto"` and `"none"` work alongside extended thinking. Always check vendor constraints before combining reasoning + forced tools!

---

## 5. Reliable Tool Engineering: Idempotency Keys & Structured Error Recovery

Read-only tools (`get_order_status`) are safe to retry. **State-mutating write tools** (`issue_refund`, `create_invoice`, `send_email`, `delete_record`) are dangerous if retried without **Idempotency Keys**—a single network timeout can trigger a duplicate payout!

Pair every mutating tool with:
1. **Strict Argument Validation** (Pydantic / schema checks before touching any DB or payment API).
2. **An Idempotency Key** (deduplicating repeated requests for the same logical action).
3. **Structured, Sanitized Error Envelopes** (`{"status": "error", "retryable": false, "code": "...", "hint": "..."}`) — never dump raw stack traces or database hostnames back into the LLM context!

```python
from pydantic import BaseModel, Field, ValidationError

# Simulated ledger storing processed idempotency keys (use Redis/PostgreSQL unique constraint in prod!)
PROCESSED_REFUNDS: dict[str, dict] = {}

class RefundRequest(BaseModel):
    order_id: str = Field(pattern=r"^ORD-\d+$")
    amount_usd: float = Field(gt=0, le=50.0, description="Auto-refund hard ceiling: $50.00")
    idempotency_key: str = Field(min_length=6)

def issue_refund_tool(raw_args: dict) -> dict:
    """Production-safe mutating tool with validation, policy cap, and idempotency."""
    try:
        req = RefundRequest.model_validate(raw_args)
    except ValidationError as exc:
        # Return a sanitized, actionable error so the LLM can self-correct or escalate cleanly
        return {
            "status": "error",
            "retryable": False,
            "code": "VALIDATION_OR_POLICY_ERROR",
            "hint": exc.errors()[0]["msg"] + " (Orders over $50 require human escalation.)",
        }

    # Idempotency check: if already processed, return original receipt instead of double-paying!
    if req.idempotency_key in PROCESSED_REFUNDS:
        return {**PROCESSED_REFUNDS[req.idempotency_key], "deduplicated": True}

    receipt = {
        "status": "ok",
        "refund_id": f"RF-{len(PROCESSED_REFUNDS) + 1001}",
        "order_id": req.order_id,
        "amount_usd": req.amount_usd,
        "deduplicated": False,
    }
    PROCESSED_REFUNDS[req.idempotency_key] = receipt
    return receipt

# Quick standalone verification (runs with zero API calls!):
print("1st call :", issue_refund_tool({"order_id": "ORD-101", "amount_usd": 25.0, "idempotency_key": "ref-ord101-v1"}))
print("Retry    :", issue_refund_tool({"order_id": "ORD-101", "amount_usd": 25.0, "idempotency_key": "ref-ord101-v1"}))
print("Over cap :", issue_refund_tool({"order_id": "ORD-101", "amount_usd": 500.0, "idempotency_key": "ref-ord101-v2"}))
```

---

:::stage 3 | Architecture & Production Thinking
Design secure, fault-tolerant tool boundaries across cloud & local runtimes before stepping into Track 2's autonomous Agent Loops and MCP servers.
:::

## 6. Architect's View: Two-Path Tool Architecture & Decision Guide

![How Tool Calling Actually Works: Internal vs External Tools](../assets/svg/tool-calling-architecture.svg)

### Deciding Between Internal Hosted Tools, Custom External Tools & MCP

```mermaid
flowchart TD
    Need["LLM Needs Live Data or Action"] --> Q1{"Public web search or<br/>isolated Python math/charts?"}
    Q1 -- "Yes" --> Hosted["Use Internal / Provider-Hosted Tool<br/>(Zero sandbox ops to maintain)"]
    Q1 -- "No" --> Q2{"Tool reused across multiple<br/>agents, teams, or IDEs?"}
    Q2 -- "Yes" --> MCP["Expose via MCP Server<br/>(Standardized protocol — Module 08)"]
    Q2 -- "No" --> Custom["Build Direct External Tool<br/>(Explicit Execution + Validation Gate)"]
    Custom --> Q3{"Does this tool mutate state<br/>(write DB, pay, send email)?"}
    MCP --> Q3
    Q3 -- "Yes" --> Safe["Require Idempotency Key +<br/>Auth Scope + HITL / PreToolUse Gate"]
    Q3 -- "No" --> Read["Enforce Read-Only Auth +<br/>Timeout + Output Size Cap"]
```

### Architect's Tool Reliability Checklist
- **Explicit Execution in Production:** Avoid opaque SDK auto-execution for anything beyond local prototypes; explicit tool dispatch lets you plug in logging, RBAC, timeouts, and Pre/Post-Tool hooks (Module 09).
- **Idempotency on All Writes:** Every state-mutating tool must accept a deterministic idempotency key (backed by a database `UNIQUE` constraint) so retries never cause duplicate charges or duplicate records.
- **Timeouts & Circuit Breakers:** Wrap every external HTTP/DB tool call in strict connect/read timeouts; a hung upstream service should return a structured `retryable: true` timeout error, never freeze your worker pool.
- **Sanitize Errors & Cap Output Size:** Never return raw stack traces, internal SQL strings, or 50 KB JSON dumps straight into the model context—sanitize errors and bound payload sizes to prevent security leaks and Context Rot.

---

## 7. Architect's Scenario Checks

### Scenario 1: Duplicate Refund Payouts During Retries
> An autonomous customer support assistant calls `process_refund(order_id, amount)` when a user reports a damaged item. During a brief payment-gateway slowdown, the tool request times out at the HTTP client layer after the payment gateway actually processed it. The LLM receives `"Connection timed out"`, retries `process_refund`, and customers receive **duplicate refunds**. How do you fix this architecturally?

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Cause:**
**Non-Idempotent State-Mutating Tool + Unbounded Retry Semantics.** When a network timeout occurs on a write operation, the caller cannot know whether the downstream write succeeded or failed. Re-issuing `process_refund(order_id, amount)` without an idempotency key executes a brand-new financial transaction.

**Fix:**
1. **Enforce Deterministic Idempotency Keys:** Generate a deterministic key (e.g., `refund:{order_id}:{claim_id}`) in the application harness—not randomly invented by the LLM on each retry—and pass it to the payment gateway / DB `UNIQUE` constraint so retries safely return the original receipt.
2. **Return Clear Structured Statuses:** On uncertain timeout of a write tool, return `{"status": "unknown_pending_verification", "retryable": false, "next_action": "call get_refund_status(order_id)"}` instead of a generic timeout error.
3. **Human-in-the-Loop / PreToolUse Cap:** Enforce refund ceilings and approval gates in deterministic backend code (Module 09).

</details>

### Scenario 2: Chronic Wrong Tool Selection Across 38 Micro-Tools
> An enterprise IT assistant is registered with 38 tools mirrored 1:1 from internal REST microservices (`get_emp`, `fetch_employee_v2`, `search_staff_dir`, `lookup_user_profile`, etc.). Evaluation shows the agent chooses the wrong tool or passes malformed parameters on 28% of queries, and input token bills are high even for simple greetings.

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Cause:**
**1:1 REST API Dumping ("Tool Sprawl").** Mirroring raw legacy endpoints directly as LLM tools creates overlapping responsibilities, ambiguous names, bloated prompt schemas (paid on every turn!), and poor tool-selection accuracy.

**Fix:**
1. **Consolidate Into Task-Oriented Facades:** Merge redundant endpoints into a small set of clean, non-overlapping tools (e.g., one `lookup_employee(query, fields)` facade that handles backend routing deterministically in Python).
2. **Write Sharp Descriptions & Bounded Enums:** Explicitly document *when to use* AND *when NOT to use* each tool, with exact parameter formats and strict JSON Schema enums.
3. **Progressive Tool Discovery / Specialist Subagents:** For large enterprise catalogs, load only the relevant tool group per intent or delegate to specialized subagents (Module 08 & Module 10).

</details>

### Scenario 3: Stack Trace Leakage & Infinite Tool Retry Loop
> When an internal inventory SQL query fails due to a typo in a SKU filter (`"SKU 99"` instead of `"SKU-0099"`), the Python wrapper catches `Exception as e` and returns `traceback.format_exc()` directly as the `tool_result`. The model sees a 45-line Python + PostgreSQL stack trace, retries the exact same malformed call 5 times, and accidentally repeats an internal DB hostname in its apology to the customer.

<details>
<summary>Reveal Architect's Analysis</summary>

**Root Cause:**
1. **Unsanitized Error Leakage:** Returning raw tracebacks exposes internal file paths, SQL queries, and hostnames into the LLM context (which can leak straight to end users).
2. **Missing Actionable Structured Error:** The LLM had no structured signal telling it *why* the input failed (`INVALID_SKU_FORMAT`) or whether retrying unchanged arguments makes sense (`retryable: false`).

**Fix:**
- Log full tracebacks strictly to your **internal observability backend** (never to `tool_result`).
- Return a compact, sanitized structured error envelope to the LLM:
  `{"status": "error", "code": "INVALID_SKU_FORMAT", "retryable": true, "hint": "SKU must match pattern SKU-XXXX (e.g., SKU-0099)."}`
- Add a **max-retry / loop guard** in your agent loop (Module 06) so repeated identical failing tool calls terminate cleanly.

</details>

---

## 8. Key Takeaways & Companion Lab Scripts (Track 1 Complete!)

- **Model Requests, App Executes:** For custom tools, the LLM only emits structured JSON tool calls; your code validates, authorizes, executes, and returns observations.
- **Know Internal vs. External:** Use provider-hosted tools for web search and sandboxed code math; build external tools (or MCP servers) for private DBs and enterprise actions.
- **Design Tools for Both LLMs and Reliability:** Small non-overlapping tool sets, sharp descriptions, parallel-call loops, **idempotency keys** on writes, strict timeouts, and sanitized structured error envelopes.

### Ready-to-Run Companion Files in `labs/05_tools_internal_external/`
- `labs/05_tools_internal_external/01_internal_hosted_tools.py` — Runs Gemini's built-in Google Search grounding and sandboxed Code Execution tools.
- `labs/05_tools_internal_external/02_external_custom_tools_manual.py` — Full explicit manual tool-calling round-trip supporting parallel tool calls and demonstrating `AUTO` vs. `NONE` modes.
- `labs/05_tools_internal_external/03_idempotent_reliable_tool.py` — End-to-end Gemini tool call against an idempotent refund ledger with Pydantic validation, policy caps, and sanitized error recovery.

---

**Congratulations on completing Track 1 (Beginner: Modules 01–05)!**  
**Next Up (Track 2 — Intermediate):** In **Module 06**, we connect everything you learned in Track 1 into a full **Agent Loop from scratch** (`Thought → Tool Call → Observe → Stop Condition`)—comparing deterministic workflows vs. autonomous agents with multi-SDK tabs including **Google GenAI**, **Anthropic**, **OpenAI**, and **LangGraph**.
