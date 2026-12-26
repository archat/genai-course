"""Shared configuration & client helper for all course labs."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from google import genai


COURSE_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_FILE = COURSE_ROOT / ".env"

# Load .env from the course root if present
load_dotenv(dotenv_path=ENV_FILE)


def get_client() -> genai.Client:
    """Return an authenticated Google GenAI SDK client using GEMINI_API_KEY."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_google_ai_studio_api_key_here":
        print(
            "\n[ERROR] GEMINI_API_KEY is not configured.\n"
            f"1. Copy {COURSE_ROOT / '.env.example'} to {ENV_FILE}\n"
            "2. Get an API key from https://aistudio.google.com/apikey\n"
            "3. Set GEMINI_API_KEY=<your-key> inside .env\n",
            file=sys.stderr,
        )
        sys.exit(1)
    return genai.Client(api_key=api_key)


def get_fast_model() -> str:
    """Logical Tier A/B model configured via .env (never hardcoded in app logic)."""
    return os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash").strip()


def get_reasoning_model() -> str:
    """Logical Tier C reasoning model configured via .env."""
    return os.getenv("GEMINI_REASONING_MODEL", "gemini-2.5-pro").strip()
