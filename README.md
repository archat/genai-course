# GenAI Zero-to-Architect Course

A step-by-step learning course designed to take you from **complete beginner (zero GenAI experience)** → **hands-on GenAI Developer** → **Enterprise AI Architect**.

Every lesson combines **three progressive layers**:
1. **Plain-English Intuition (Beginner / Noobie)** — Everyday analogies, zero unexplained jargon, and simple copy-paste examples you can run in minutes.
2. **Hands-On Development (Multi-SDK Code Tabs)** — Complete, self-contained, copy-paste-and-run Python examples with interactive tabs for **Google GenAI (Gemini)**, **Anthropic (Claude)**, **OpenAI**, and **LangChain / LangGraph** so you can learn with Google AI Studio *and* adapt to any stack in industry.
3. **Architecture & Production Thinking (Architect)** — Internals, SVG & Mermaid diagrams, latency/cost math, cloud platform comparisons (GCP, AWS, Azure), and realistic production troubleshooting scenarios.

---

## Quick Start

### 1. Build & Open the HTML Course Website
Zero `pip install` needed to build the HTML site (pure Python standard library):

```powershell
# Using Anaconda Python (or any Python 3.10+)
C:\ProgramData\anaconda3\python.exe scripts\build_html.py

# Or if python is on your PATH
python scripts/build_html.py
```

Open `dist/index.html` directly in your browser (works offline via `file://` including multi-SDK code tabs, instant search, dark/light mode, and SVG zoom).

### 2. Set Up Python to Copy-Paste & Run Examples

**Using `uv` (recommended):**
```powershell
uv venv .venv
.\.venv\Scripts\python.exe -m ensurepip
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

**Or using `pip` / `conda`:**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure Your Google AI Studio API Key
1. Generate a free or paid API key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Run your first discovery script:
   ```powershell
   .\.venv\Scripts\python.exe labs\01_llm_fundamentals\00_discover_models.py
   ```
