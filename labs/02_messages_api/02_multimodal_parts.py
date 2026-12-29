"""
Module 02 - Lab 02: Multi-Part Multimodal Messages (Text + Image/PDF)
=====================================================================
Demonstrates sending a media Part alongside a text Part in a single user turn.

- Run with no arguments: generates a tiny 64x64 two-color PNG in memory
  (using pure Python stdlib—zero extra packages or downloads needed!) and asks
  Gemini to inspect its colors and layout.
- Or pass any local image/PDF path:
      python labs/02_messages_api/02_multimodal_parts.py path/to/diagram.png
      python labs/02_messages_api/02_multimodal_parts.py path/to/sample.pdf
"""

from __future__ import annotations

import mimetypes
import struct
import sys
import zlib
from pathlib import Path
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import get_client, get_fast_model


def make_demo_png_bytes(width: int = 64, height: int = 64) -> bytes:
    """Create a valid RGB PNG (top half blue, bottom half yellow) using stdlib only."""
    def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + chunk_type + data + struct.pack("!I", crc)

    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type 0 (None)
        rgb = (37, 99, 235) if y < height // 2 else (250, 204, 21)
        raw_rows.extend(bytes(rgb) * width)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", zlib.compress(bytes(raw_rows)))
        + png_chunk(b"IEND", b"")
    )


def main() -> None:
    client = get_client()
    model = get_fast_model()

    if len(sys.argv) > 1:
        file_path = Path(sys.argv[1])
        if not file_path.exists():
            print(f"[ERROR] File not found: {file_path}", file=sys.stderr)
            sys.exit(1)
        mime_type, _ = mimetypes.guess_type(file_path.name)
        mime_type = mime_type or "application/octet-stream"
        media_bytes = file_path.read_bytes()
        prompt = "Describe the key information or visual elements in this attached file in 3 concise bullet points."
        print(f"Sending local file: {file_path} ({len(media_bytes):,} bytes, {mime_type})")
    else:
        media_bytes = make_demo_png_bytes()
        mime_type = "image/png"
        prompt = "What two colors appear in this image, and how are they arranged vertically?"
        print(f"Sending auto-generated 64x64 demo PNG ({len(media_bytes):,} bytes, {mime_type})")

    # A single user message containing BOTH a media Part and a text Part
    media_part = types.Part.from_bytes(data=media_bytes, mime_type=mime_type)
    response = client.models.generate_content(
        model=model,
        contents=[media_part, prompt],
    )

    print("\n=== Model Response ===")
    print((response.text or "").strip())
    if response.usage_metadata:
        print(
            f"\nTokens -> input={response.usage_metadata.prompt_token_count} "
            f"(includes media tokens!), output={response.usage_metadata.candidates_token_count}"
        )


if __name__ == "__main__":
    main()
