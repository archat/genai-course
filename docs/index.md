# GenAI: From Complete Beginner to Developer & Architect

Welcome! This course is built for **anyone starting from zero in Generative AI** who wants to grow step-by-step into a **confident GenAI Developer** and ultimately a **production-ready GenAI Architect**.

You do **not** need prior AI, machine learning, or deep-learning math to start. As long as you can read basic Python, every lesson walks you up a clear **3-stage ladder**:

1. **Stage 1 — Plain-English Intuition (Beginner):** Simple analogies and clear mental models—no unexplained buzzwords.
2. **Stage 2 — Copy-Paste & Run Code (Developer):** Complete, self-contained Python examples embedded directly in the page with **interactive multi-SDK tabs** (**Google GenAI / Gemini**, **Anthropic / Claude**, **OpenAI**, and **LangChain / LangGraph**). Click your preferred tab once and the entire course syncs to it!
3. **Stage 3 — Systems, Trade-Offs & Scenarios (Architect):** Under-the-hood mechanics, SVG & Mermaid diagrams, latency/cost formulas, cloud comparisons (GCP, AWS, Azure), and realistic production troubleshooting scenarios.

> [!TIP]
> **Start free with Google AI Studio:** Every code example defaults to the **Google GenAI (Gemini)** tab so you can run everything locally with just a Google AI Studio API key—while also seeing the exact equivalent in **Claude**, **OpenAI**, and **LangChain/LangGraph**.

---

## Quick Setup (Run Your First AI Call in 2 Minutes)

### Step 1: Install Your Preferred SDK + `python-dotenv`
We use the **`python-dotenv`** package (`from dotenv import load_dotenv`) in every example so your API keys load automatically from a single `.env` file without re-typing terminal commands every session.

:::tabs
@tab Google GenAI (Gemini)
```bash
pip install google-genai python-dotenv
```
Add to your `.env` file (get your key from [Google AI Studio](https://aistudio.google.com/apikey)):
```ini
GEMINI_API_KEY=your_google_ai_studio_api_key_here
GEMINI_FAST_MODEL=gemini-2.5-flash
GEMINI_REASONING_MODEL=gemini-2.5-pro
```

@tab Anthropic (Claude)
```bash
pip install anthropic python-dotenv
```
Add to your `.env` file (get your key from [Anthropic Console](https://console.anthropic.com/)):
```ini
ANTHROPIC_API_KEY=your_anthropic_api_key_here
CLAUDE_MODEL=claude-sonnet-4-5
```

@tab OpenAI
```bash
pip install openai python-dotenv
```
Add to your `.env` file (get your key from [OpenAI Platform](https://platform.openai.com/api-keys)):
```ini
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4.1-mini
OPENAI_REASONING_MODEL=o4-mini
```

@tab LangChain
```bash
# LangChain with Google Gemini (swap langchain-google-genai for langchain-anthropic or langchain-openai anytime)
pip install langchain langchain-google-genai python-dotenv
```
Add to your `.env` file:
```ini
GEMINI_API_KEY=your_google_ai_studio_api_key_here
GEMINI_FAST_MODEL=gemini-2.5-flash
```
:::

> [!WARNING]
> **Security Habit from Day 1:** Always keep `.env` in your `.gitignore` file so you never accidentally push your API keys to GitHub. Every script in this course loads keys safely via `load_dotenv()`.
>
> **Note on Model IDs:** Model identifiers shown in `.env` snippets are illustrative defaults. Active model IDs evolve over time—use the dynamic model-discovery snippet in Module 01 to check the exact models enabled for your API key.

---

## The Big Picture: The 4 Execution Tiers of GenAI

As you progress through the course, you will learn how modern AI systems fit into four clear tiers—from calling a raw model API all the way to autonomous coding agents and enterprise cloud platforms:

![The 4 Execution Tiers of Modern GenAI Systems](assets/svg/four-execution-tiers.svg)

---

## Certification & Industry Benchmark Alignment

By the time you finish Track 3, your knowledge maps cleanly to official industry certifications and vendor architecture frameworks:
- **Anthropic — Claude Certified Architect: Foundations (CCAR-F, Domains 1–5)** & **Professional (CCAR-P v1.1, Domains 1–7)**
- **AWS — Certified Generative AI Developer – Professional (AIP-C01, Domains 1–5)**
- **Google Cloud — Generative AI Leader (Domains 1–4)** & **Professional Machine Learning Engineer** *(plus Vertex AI & Google ADK documentation)*

| Track | Who It Is For | Modules | What You Will Build & Master |
| :--- | :--- | :--- | :--- |
| **Track 1: Beginner** | Starting from scratch in GenAI | Modules 01 – 05 | First LLM calls, Messages API, Prompting, Structured JSON, Context Windows (Compaction/Deletion/Caching) & Tools |
| **Track 2: Intermediate** | Becoming a GenAI Developer | Modules 06 – 10 | Custom Agent Loops, Hybrid & Agentic RAG, MCP Servers, Pre/Post-Tool Hooks, Local SDK Agents & Multi-Agent Systems |
| **Track 3: Advanced** | Growing into an AI Architect | Modules 11 – 15 | Code Agent Internals, Cloud Managed Agents (GCP/AWS/Azure), Evals & FinOps, Security/Guardrails, Enterprise Delivery |

---

## Complete Course Roadmap

### Track 1: Beginner — Foundations, APIs, Prompting, Context & Tools
1. **[Module 01: LLM Internals, Model Families & Selection](01-beginner/01-llm-fundamentals.md)** — Plain-English LLM intuition, your first runnable call, tokens, Prefill vs. Decode (TTFT/TPOT), sampling, thinking models, and cross-vendor selection.
2. **[Module 02: Messages API & Stateful vs. Stateless Paradigms](01-beginner/02-messages-api.md)** — System instructions, message roles, multi-part multimodal payloads (images & PDFs), streaming events, Batch APIs, and Stateless vs. Client Chat Wrappers vs. Server-Side Stateful APIs.
3. **[Module 03: Prompt Engineering & Deterministic Structured Outputs](01-beginner/03-prompt-engineering-structured-output.md)** — Prompt structure, XML/Markdown delimiters, few-shot exemplars, refusal calibration, CoT vs. thinking models, Pydantic constrained decoding, and semantic validation repair loops.
4. **[Module 04: Context Window Engineering — History, Compaction, Deletion & Caching](01-beginner/04-context-window-engineering.md)** — Quadratic token growth, attention budgets & context rot, sliding-window deletion, stale tool-output clearing, invariant-preserving compaction, progressive disclosure, and Prompt Caching.
5. **[Module 05: Tools — Internal vs. External & Reliable Tool Design](01-beginner/05-tools-internal-external.md)** — How function calling really executes, provider-hosted tools (Google Search, Code Execution) vs. custom external tools, `tool_choice` modes, parallel calls, idempotency keys & structured error recovery.

### Track 2: Intermediate — Agent Loops, RAG, MCP, Hooks & Local SDKs
6. **Module 06: Workflows vs. Agents & Building the Agent Loop** *(Next)* — Deterministic workflows vs. dynamic ReAct loops built from scratch + LangGraph / ADK comparisons.
7. **Module 07: RAG, Hybrid Retrieval & Agentic RAG** *(Planned)* — Chunking, embeddings, hybrid search, reranking, Agentic RAG, and Long-Context vs. RAG decisions.
8. **Module 08: MCP (Model Context Protocol) Deep Dive** *(Planned)* — Host/Client/Server architecture, Tools/Resources/Prompts, stdio vs. Streamable HTTP, building a Python `FastMCP` server.
9. **Module 09: Pre-Tool / Post-Tool Hooks & Local SDK Agents** *(Planned)* — Deterministic interceptors (`PreToolUse`, `PostToolUse`, `PreCompact`), Google ADK callbacks, Claude Agent SDK hooks, OpenAI Guardrails.
10. **Module 10: Autonomous Agents, Memory & Multi-Agent Patterns** *(Planned)* — Working/session/long-term memory, subagent context isolation, handoffs, HITL escalation, A2A protocol.

### Track 3: Advanced — Code Agents, Cloud Runtimes, Evals, Security & Lifecycle
11. **Module 11: Inside Code & IDE Agents** *(Planned)* — Antigravity IDE, Claude Code, Gemini CLI, Codex; harnesses, `SKILL.md`, repo navigation, sandboxing, building a mini code agent.
12. **Module 12: Cloud & Managed Agent Architectures** *(Planned)* — Vertex AI Agent Engine, AWS Bedrock AgentCore, Microsoft Foundry Agent Service, containerizing & deploying agents.
13. **Module 13: Evaluation, Testing, Observability & FinOps** *(Planned)* — Golden datasets, LLM-as-a-Judge, trajectory evals, OpenTelemetry traces, model routing & cost math.
14. **Module 14: Governance, Security, Guardrails & Compliance** *(Planned)* — OWASP LLM/Agentic Top 10, prompt injection defense, MCP tool poisoning, PII redaction, GDPR/HIPAA/SOC 2.
15. **Module 15: Enterprise Discovery, Stakeholders & AI Lifecycle** *(Planned)* — When *not* to use GenAI, SLAs, ADRs, phased rollouts (Prototype → Shadow → HITL → Autonomous), drift lifecycle.

---

Ready to start from zero? Jump straight into **[Module 01: LLM Internals, Model Families & Selection](01-beginner/01-llm-fundamentals.md)**!
