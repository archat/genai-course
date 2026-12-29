#!/usr/bin/env python3
"""
Zero-dependency Static HTML Course Generator (Option A).

Converts Markdown lessons in docs/ (with Mermaid diagrams, custom SVGs, GFM tables,
GitHub-style alert callouts, collapsible <details> blocks, and syntax-highlighted code)
into a self-contained, navigable HTML course website in dist/.

Features:
- Driven by course.json (add, reorder, or rename modules anytime)
- Works directly from file:// (double-click dist/index.html) AND static web hosts
- Collapsible sidebar grouped by Beginner / Intermediate / Advanced
- Instant client-side search across all published lessons
- Right-hand "On This Page" table of contents with scroll spy
- Prev / Next lesson navigation
- Dark / Light theme toggle persisted in localStorage
- Click-to-copy code blocks & click-to-zoom SVG lightbox
"""

from __future__ import annotations

import html
import json
import posixpath
import re
import shutil
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "course.json"
DOCS_DIR = ROOT / "docs"
DIST_DIR = ROOT / "dist"


# ---------------------------------------------------------------------------
# Markdown -> HTML Renderer (Pure Python Standard Library)
# ---------------------------------------------------------------------------

ALERT_META = {
    "NOTE": ("Note", "alert-note", "&#8505;"),
    "TIP": ("Tip", "alert-tip", "&#9733;"),
    "IMPORTANT": ("Important", "alert-important", "&#9889;"),
    "WARNING": ("Warning", "alert-warning", "&#9888;"),
    "CAUTION": ("Caution", "alert-caution", "&#9940;"),
}


def slugify(text: str, used: dict[str, int]) -> str:
    clean = re.sub(r"<[^>]+>", "", text)
    clean = re.sub(r"`([^`]+)`", r"\1", clean)
    slug = re.sub(r"[^a-zA-Z0-9\s-]", "", clean).strip().lower()
    slug = re.sub(r"[\s-]+", "-", slug) or "section"
    count = used.get(slug, 0)
    used[slug] = count + 1
    return slug if count == 0 else f"{slug}-{count}"


def strip_markdown(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"^:::(?:stage\s+\d+\s*\|\s*|tabs)?", " ", text, flags=re.M)
    text = re.sub(r"^@tab\s+", "", text, flags=re.M)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[#>*_~|`-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class MarkdownRenderer:
    def __init__(self, current_output_rel: str) -> None:
        self.current_output_rel = current_output_rel
        self.headings: list[dict[str, Any]] = []
        self._used_slugs: dict[str, int] = {}

    def _rewrite_link(self, url: str) -> str:
        if re.match(r"^(https?://|mailto:|#|data:)", url):
            return url
        if ".md" in url:
            path_part, _, frag = url.partition("#")
            if path_part.endswith(".md"):
                path_part = path_part[:-3] + ".html"
                return f"{path_part}#{frag}" if frag else path_part
        return url

    def render_inline(self, text: str) -> str:
        placeholders: list[str] = []

        def stash(raw_html: str) -> str:
            idx = len(placeholders)
            placeholders.append(raw_html)
            return f"\x00PH{idx}\x00"

        # Inline code first so contents are never parsed as markdown
        def repl_code(m: re.Match[str]) -> str:
            return stash(f"<code>{html.escape(m.group(1))}</code>")

        text = re.sub(r"`([^`\n]+)`", repl_code, text)

        # Images: ![alt](src)
        def repl_img(m: re.Match[str]) -> str:
            alt = html.escape(m.group(1))
            src = html.escape(m.group(2).strip())
            is_svg = src.lower().endswith(".svg")
            cls = "diagram-img zoomable" if is_svg else "content-img zoomable"
            fig = (
                f'<figure class="media-figure">'
                f'<img src="{src}" alt="{alt}" class="{cls}" loading="lazy" />'
                + (f"<figcaption>{alt}</figcaption>" if alt else "")
                + "</figure>"
            )
            return stash(fig)

        text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl_img, text)

        # Links: [label](url)
        def repl_link(m: re.Match[str]) -> str:
            label_raw = m.group(1)
            href = self._rewrite_link(m.group(2).strip())
            external = href.startswith("http://") or href.startswith("https://")
            attrs = ' target="_blank" rel="noopener noreferrer"' if external else ""
            # Render emphasis inside link label safely
            label_html = self._format_emphasis(html.escape(label_raw))
            return stash(f'<a href="{html.escape(href)}"{attrs}>{label_html}</a>')

        text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

        # Escape remaining HTML except safe inline tags like <br>, <sup>, <sub>, <kbd>
        safe_inline: list[str] = []

        def stash_safe_tag(m: re.Match[str]) -> str:
            idx = len(safe_inline)
            safe_inline.append(m.group(0))
            return f"\x00TG{idx}\x00"

        text = re.sub(r"</?(?:br|sup|sub|kbd|mark)\s*/?>", stash_safe_tag, text, flags=re.I)
        text = html.escape(text)
        text = self._format_emphasis(text)

        for idx, tag in enumerate(safe_inline):
            text = text.replace(f"\x00TG{idx}\x00", tag)
        for idx, val in enumerate(placeholders):
            text = text.replace(f"\x00PH{idx}\x00", val)
        return text

    @staticmethod
    def _format_emphasis(text: str) -> str:
        text = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"__(.+?)__", r"<strong>\1</strong>", text)
        text = re.sub(r"~~(.+?)~~", r"<del>\1</del>", text)
        text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", text)
        text = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"<em>\1</em>", text)
        return text

    @staticmethod
    def _is_table_divider(line: str) -> bool:
        s = line.strip()
        if "|" not in s:
            return False
        cells = [c.strip() for c in s.strip("|").split("|")]
        return bool(cells) and all(bool(re.match(r"^:?-{3,}:?$", c)) for c in cells)

    @staticmethod
    def _split_table_row(line: str) -> list[str]:
        s = line.strip().strip("|")
        # Split on unescaped pipes
        parts = re.split(r"(?<!\\)\|", s)
        return [p.replace(r"\|", "|").strip() for p in parts]

    def render(self, md: str) -> str:
        lines = md.replace("\r\n", "\n").split("\n")
        return self._render_blocks(lines)

    def _render_blocks(self, lines: list[str]) -> str:
        out: list[str] = []
        i = 0
        n = len(lines)

        while i < n:
            line = lines[i]
            stripped = line.strip()

            # Blank line
            if not stripped:
                i += 1
                continue

            # Fenced code block (``` or ````)
            fence_m = re.match(r"^(`{3,}|~{3,})\s*([a-zA-Z0-9_+-]*)\s*$", stripped)
            if fence_m:
                fence = fence_m.group(1)
                lang = fence_m.group(2).lower()
                i += 1
                code_lines: list[str] = []
                while i < n and not lines[i].strip().startswith(fence):
                    code_lines.append(lines[i])
                    i += 1
                if i < n:
                    i += 1  # consume closing fence
                code_body = "\n".join(code_lines)
                if lang == "mermaid":
                    out.append(
                        '<div class="mermaid-wrapper">'
                        f'<pre class="mermaid">{html.escape(code_body)}</pre>'
                        "</div>"
                    )
                else:
                    lang_label = html.escape(lang.upper() if lang else "TEXT")
                    lang_cls = f"language-{html.escape(lang)}" if lang else "language-plaintext"
                    out.append(
                        '<div class="code-block">'
                        '<div class="code-header">'
                        f'<span class="code-lang">{lang_label}</span>'
                        '<button type="button" class="copy-btn" onclick="copyCode(this)">Copy</button>'
                        "</div>"
                        f'<pre><code class="{lang_cls}">{html.escape(code_body)}</code></pre>'
                        "</div>"
                    )
                continue

            # Learning stage banner (:::stage <num> | <Title> ... :::)
            stage_m = re.match(r"^:::stage\s+(\d+)\s*\|\s*(.+)$", stripped)
            if stage_m:
                stage_num = stage_m.group(1).strip()
                stage_title = stage_m.group(2).strip()
                i += 1
                desc_lines: list[str] = []
                while i < n and lines[i].strip() != ":::":
                    if lines[i].strip():
                        desc_lines.append(lines[i].strip())
                    i += 1
                if i < n and lines[i].strip() == ":::":
                    i += 1  # consume closing :::
                slug_source = f"Stage {stage_num} {stage_title.replace('&', 'and')}"
                slug = slugify(slug_source, self._used_slugs)
                toc_label = f"Stage {stage_num}: {strip_markdown(stage_title)}"
                self.headings.append({"level": 2, "id": slug, "text": toc_label})
                desc_html = self.render_inline(" ".join(desc_lines)) if desc_lines else ""
                stage_cls = f"stage-banner stage-{stage_num}"
                out.append(
                    f'<section id="{slug}" class="{stage_cls}" aria-label="{html.escape(toc_label)}">'
                    f'<div class="stage-kicker">Stage {html.escape(stage_num)}</div>'
                    f'<div class="stage-title">{self.render_inline(stage_title)}'
                    f'<a class="anchor-link" href="#{slug}" aria-label="Link to stage">#</a></div>'
                    + (f'<p class="stage-desc">{desc_html}</p>' if desc_html else "")
                    + "</section>"
                )
                continue

            # Interactive multi-tab block (:::tabs ... @tab Label ... :::)
            if stripped == ":::tabs":
                i += 1
                tabs: list[tuple[str, list[str]]] = []
                cur_label: str | None = None
                cur_lines: list[str] = []
                while i < n and lines[i].strip() != ":::":
                    t_stripped = lines[i].strip()
                    if t_stripped.startswith("@tab "):
                        if cur_label is not None:
                            tabs.append((cur_label, cur_lines))
                        cur_label = t_stripped[5:].strip()
                        cur_lines = []
                    else:
                        cur_lines.append(lines[i])
                    i += 1
                if cur_label is not None:
                    tabs.append((cur_label, cur_lines))
                if i < n and lines[i].strip() == ":::":
                    i += 1  # consume closing :::
                if tabs:
                    btns: list[str] = []
                    panels: list[str] = []
                    for idx_t, (lbl, t_lines) in enumerate(tabs):
                        active_cls = " active" if idx_t == 0 else ""
                        tab_key = re.sub(r"[^a-z0-9]+", "-", lbl.lower()).strip("-")
                        btns.append(
                            f'<button type="button" class="tab-btn{active_cls}" '
                            f'data-tab-key="{html.escape(tab_key)}" '
                            f'onclick="selectTab(this)">{html.escape(lbl)}</button>'
                        )
                        panel_html = self._render_blocks(t_lines)
                        panels.append(
                            f'<div class="tab-panel{active_cls}" data-tab-key="{html.escape(tab_key)}">'
                            f"{panel_html}</div>"
                        )
                    out.append(
                        '<div class="code-tabs">'
                        f'<div class="tab-bar" role="tablist">{"".join(btns)}</div>'
                        f'<div class="tab-panels">{"".join(panels)}</div>'
                        "</div>"
                    )
                continue

            # Collapsible HTML <details> block (supports nested markdown inside!)
            if stripped.lower().startswith("<details"):
                detail_lines = [line]
                i += 1
                while i < n and "</details>" not in lines[i].lower():
                    detail_lines.append(lines[i])
                    i += 1
                if i < n:
                    detail_lines.append(lines[i])
                    i += 1
                raw_block = "\n".join(detail_lines)
                sum_m = re.search(
                    r"<details[^>]*>\s*<summary[^>]*>([\s\S]*?)</summary>([\s\S]*?)</details>",
                    raw_block,
                    flags=re.I,
                )
                if sum_m:
                    summary_html = self.render_inline(sum_m.group(1).strip())
                    inner_html = self._render_blocks(sum_m.group(2).strip().split("\n"))
                    out.append(
                        '<details class="scenario-details">'
                        f"<summary>{summary_html}</summary>"
                        f'<div class="details-body">{inner_html}</div>'
                        "</details>"
                    )
                else:
                    out.append(raw_block)
                continue

            # Standalone raw HTML block (e.g., <div ...> or <!-- comment -->)
            if stripped.startswith("<!--"):
                while i < n and "-->" not in lines[i]:
                    i += 1
                i += 1
                continue

            # Horizontal rule
            if re.match(r"^(-{3,}|\*{3,}|_{3,})$", stripped):
                out.append("<hr />")
                i += 1
                continue

            # Headings (# to ######)
            head_m = re.match(r"^(#{1,6})\s+(.+?)\s*#*$", stripped)
            if head_m:
                level = len(head_m.group(1))
                raw_title = head_m.group(2).strip()
                slug = slugify(raw_title, self._used_slugs)
                if level in (2, 3):
                    self.headings.append(
                        {
                            "level": level,
                            "id": slug,
                            "text": strip_markdown(raw_title),
                        }
                    )
                title_html = self.render_inline(raw_title)
                out.append(
                    f'<h{level} id="{slug}">{title_html}'
                    f'<a class="anchor-link" href="#{slug}" aria-label="Link to section">#</a>'
                    f"</h{level}>"
                )
                i += 1
                continue

            # Blockquote or GitHub Alert (> [!NOTE], > [!TIP], ...)
            if stripped.startswith(">"):
                quote_lines: list[str] = []
                while i < n and lines[i].strip().startswith(">"):
                    q = re.sub(r"^\s*>\s?", "", lines[i])
                    quote_lines.append(q)
                    i += 1
                first_line = quote_lines[0].strip() if quote_lines else ""
                alert_m = re.match(r"^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(.*)$", first_line, flags=re.I)
                if alert_m:
                    kind = alert_m.group(1).upper()
                    label, css_cls, icon = ALERT_META[kind]
                    rest = []
                    if alert_m.group(2).strip():
                        rest.append(alert_m.group(2).strip())
                    rest.extend(quote_lines[1:])
                    body_html = self._render_blocks(rest)
                    out.append(
                        f'<div class="alert {css_cls}">'
                        f'<div class="alert-title"><span class="alert-icon">{icon}</span> {label}</div>'
                        f'<div class="alert-body">{body_html}</div>'
                        "</div>"
                    )
                else:
                    body_html = self._render_blocks(quote_lines)
                    out.append(f"<blockquote>{body_html}</blockquote>")
                continue

            # GFM Table
            if "|" in stripped and i + 1 < n and self._is_table_divider(lines[i + 1]):
                headers = self._split_table_row(lines[i])
                dividers = self._split_table_row(lines[i + 1])
                aligns: list[str] = []
                for d in dividers:
                    if d.startswith(":") and d.endswith(":"):
                        aligns.append("center")
                    elif d.endswith(":"):
                        aligns.append("right")
                    else:
                        aligns.append("left")
                i += 2
                rows: list[list[str]] = []
                while i < n and lines[i].strip() and "|" in lines[i]:
                    rows.append(self._split_table_row(lines[i]))
                    i += 1
                thead = "".join(
                    f'<th style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">'
                    f"{self.render_inline(h)}</th>"
                    for idx, h in enumerate(headers)
                )
                tbody_rows = []
                for row in rows:
                    tds = "".join(
                        f'<td style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">'
                        f"{self.render_inline(cell)}</td>"
                        for idx, cell in enumerate(row)
                    )
                    tbody_rows.append(f"<tr>{tds}</tr>")
                out.append(
                    '<div class="table-wrap"><table>'
                    f"<thead><tr>{thead}</tr></thead>"
                    f"<tbody>{''.join(tbody_rows)}</tbody>"
                    "</table></div>"
                )
                continue

            # Lists (unordered or ordered, supporting 1 level of nesting cleanly)
            if re.match(r"^\s*([-*+]|\d+\.)\s+", line):
                list_html, i = self._parse_list(lines, i)
                out.append(list_html)
                continue

            # Paragraph (accumulate until blank line or block starter)
            para_lines = [stripped]
            i += 1
            while i < n:
                nxt = lines[i]
                ns = nxt.strip()
                if (
                    not ns
                    or re.match(r"^(#{1,6}\s|```|~~~|>|(-{3,}|\*{3,}|_{3,})$|<details|:::tabs|:::stage)", ns, flags=re.I)
                    or re.match(r"^\s*([-*+]|\d+\.)\s+", nxt)
                    or ("|" in ns and i + 1 < n and self._is_table_divider(lines[i + 1]))
                ):
                    break
                para_lines.append(ns)
                i += 1
            joined = " ".join(para_lines)
            rendered = self.render_inline(joined)
            # Avoid wrapping standalone figure in <p>
            if rendered.startswith('<figure class="media-figure">') and rendered.endswith("</figure>"):
                out.append(rendered)
            else:
                out.append(f"<p>{rendered}</p>")

        return "\n".join(out)

    def _parse_list(self, lines: list[str], start: int) -> tuple[str, int]:
        def list_match(ln: str) -> tuple[int, str, str] | None:
            m = re.match(r"^(\s*)([-*+]|\d+\.)\s+(.*)$", ln)
            if not m:
                return None
            indent = len(m.group(1).replace("\t", "    "))
            kind = "ol" if m.group(2)[0].isdigit() else "ul"
            return indent, kind, m.group(3)

        first = list_match(lines[start])
        assert first is not None
        base_indent, base_kind, _ = first
        items: list[str] = []
        i = start
        n = len(lines)

        while i < n:
            if not lines[i].strip():
                # Look ahead: if next non-blank line continues same list at same/deeper indent, keep going
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                if j < n:
                    lm = list_match(lines[j])
                    if lm and lm[0] >= base_indent and (lm[0] > base_indent or lm[1] == base_kind):
                        i = j
                        continue
                break

            lm = list_match(lines[i])
            if not lm or lm[0] < base_indent:
                break
            if lm[0] == base_indent and lm[1] != base_kind:
                break

            if lm[0] > base_indent:
                nested_html, i = self._parse_list(lines, i)
                if items:
                    items[-1] = items[-1][:-5] + nested_html + "</li>"
                continue

            item_text_parts = [lm[2]]
            i += 1
            # Continuation lines indented beneath this list item
            while i < n and lines[i].strip():
                nxt_lm = list_match(lines[i])
                if nxt_lm:
                    break
                nxt_indent = len(lines[i]) - len(lines[i].lstrip(" "))
                if nxt_indent > base_indent:
                    item_text_parts.append(lines[i].strip())
                    i += 1
                else:
                    break

            item_html = self.render_inline(" ".join(item_text_parts))
            # Handle nested sub-list immediately following this item
            if i < n:
                nxt_lm = list_match(lines[i])
                if nxt_lm and nxt_lm[0] > base_indent:
                    nested_html, i = self._parse_list(lines, i)
                    items.append(f"<li>{item_html}{nested_html}</li>")
                    continue

            items.append(f"<li>{item_html}</li>")

        return f"<{base_kind}>\n" + "\n".join(items) + f"\n</{base_kind}>", i


# ---------------------------------------------------------------------------
# Site Assets (CSS & JS)
# ---------------------------------------------------------------------------

STYLES_CSS = r"""
:root {
  --bg: #ffffff;
  --bg-elevated: #f8fafc;
  --bg-sidebar: #f1f5f9;
  --bg-code: #0f172a;
  --text: #0f172a;
  --text-muted: #475569;
  --text-subtle: #64748b;
  --border: #e2e8f0;
  --accent: #2563eb;
  --accent-soft: #dbeafe;
  --accent-text: #1d4ed8;
  --badge-beg-bg: #dcfce7; --badge-beg-fg: #166534;
  --badge-int-bg: #fef3c7; --badge-int-fg: #92400e;
  --badge-adv-bg: #ede9fe; --badge-adv-fg: #5b21b6;
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
  --sidebar-w: 300px;
  --toc-w: 240px;
  --header-h: 58px;
}

[data-theme="dark"] {
  --bg: #0b1120;
  --bg-elevated: #111827;
  --bg-sidebar: #0f172a;
  --bg-code: #020617;
  --text: #e2e8f0;
  --text-muted: #94a3b8;
  --text-subtle: #64748b;
  --border: #1e293b;
  --accent: #60a5fa;
  --accent-soft: rgba(96, 165, 250, 0.14);
  --accent-text: #93c5fd;
  --badge-beg-bg: rgba(34, 197, 94, 0.16); --badge-beg-fg: #86efac;
  --badge-int-bg: rgba(245, 158, 11, 0.16); --badge-int-fg: #fcd34d;
  --badge-adv-bg: rgba(167, 139, 250, 0.18); --badge-adv-fg: #c4b5fd;
  --shadow: 0 1px 3px rgba(0, 0, 0, 0.4);
}

* { box-sizing: border-box; }

html {
  scroll-behavior: smooth;
  scroll-padding-top: calc(var(--header-h) + 20px);
}

body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Oxygen, Ubuntu, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.7;
  font-size: 16px;
}

/* Top Header */
.topbar {
  position: fixed;
  top: 0; left: 0; right: 0;
  height: var(--header-h);
  background: var(--bg-elevated);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 20px;
  z-index: 100;
  gap: 16px;
}

.topbar-left {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.brand {
  text-decoration: none;
  color: var(--text);
  font-weight: 700;
  font-size: 1rem;
  display: flex;
  align-items: center;
  gap: 8px;
  white-space: nowrap;
}

.brand-mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px; height: 28px;
  border-radius: 7px;
  background: linear-gradient(135deg, #2563eb, #7c3aed);
  color: #fff;
  font-size: 0.85rem;
  font-weight: 800;
}

.menu-btn, .theme-btn {
  background: transparent;
  border: 1px solid var(--border);
  color: var(--text);
  border-radius: 8px;
  padding: 6px 10px;
  cursor: pointer;
  font-size: 0.9rem;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.menu-btn { display: none; }
.menu-btn:hover, .theme-btn:hover { background: var(--accent-soft); border-color: var(--accent); }

/* Search */
.search-box {
  position: relative;
  flex: 1;
  max-width: 380px;
}

.search-input {
  width: 100%;
  padding: 7px 12px 7px 32px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--text);
  font-size: 0.9rem;
  outline: none;
}

.search-input:focus { border-color: var(--accent); }

.search-icon {
  position: absolute;
  left: 10px; top: 50%;
  transform: translateY(-50%);
  color: var(--text-subtle);
  font-size: 0.85rem;
  pointer-events: none;
}

.search-results {
  position: absolute;
  top: calc(100% + 6px);
  left: 0; right: 0;
  background: var(--bg-elevated);
  border: 1px solid var(--border);
  border-radius: 10px;
  box-shadow: 0 12px 30px rgba(0,0,0,0.18);
  max-height: 360px;
  overflow-y: auto;
  display: none;
  z-index: 200;
}

.search-results.open { display: block; }
.search-item {
  display: block;
  padding: 10px 14px;
  text-decoration: none;
  color: var(--text);
  border-bottom: 1px solid var(--border);
}
.search-item:last-child { border-bottom: none; }
.search-item:hover { background: var(--accent-soft); }
.search-item-title { font-weight: 600; font-size: 0.9rem; }
.search-item-snippet { font-size: 0.8rem; color: var(--text-muted); margin-top: 2px; }
.search-empty { padding: 14px; color: var(--text-muted); font-size: 0.88rem; }

/* Main Shell Layout */
.layout {
  display: flex;
  padding-top: var(--header-h);
  min-height: 100vh;
}

/* Left Sidebar */
.sidebar {
  position: fixed;
  top: var(--header-h);
  bottom: 0; left: 0;
  width: var(--sidebar-w);
  background: var(--bg-sidebar);
  border-right: 1px solid var(--border);
  overflow-y: auto;
  padding: 18px 14px 40px;
  z-index: 90;
}

.nav-home {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 10px;
  border-radius: 8px;
  text-decoration: none;
  color: var(--text);
  font-weight: 600;
  font-size: 0.92rem;
  margin-bottom: 14px;
}
.nav-home:hover, .nav-home.active { background: var(--accent-soft); color: var(--accent-text); }

.track-group { margin-bottom: 18px; }

.track-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-subtle);
  padding: 6px 10px;
  margin-bottom: 4px;
}

.track-badge {
  font-size: 0.68rem;
  padding: 2px 7px;
  border-radius: 999px;
  font-weight: 700;
}
.badge-beginner { background: var(--badge-beg-bg); color: var(--badge-beg-fg); }
.badge-intermediate { background: var(--badge-int-bg); color: var(--badge-int-fg); }
.badge-advanced { background: var(--badge-adv-bg); color: var(--badge-adv-fg); }

.nav-link {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 7px 10px;
  border-radius: 8px;
  text-decoration: none;
  color: var(--text-muted);
  font-size: 0.87rem;
  line-height: 1.35;
  margin-bottom: 2px;
}
.nav-link:hover { background: var(--accent-soft); color: var(--text); }
.nav-link.active {
  background: var(--accent-soft);
  color: var(--accent-text);
  font-weight: 600;
}
.nav-link.planned {
  opacity: 0.52;
  cursor: default;
  pointer-events: none;
}
.nav-num {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.78rem;
  color: var(--text-subtle);
  min-width: 22px;
  padding-top: 1px;
}
.planned-tag {
  margin-left: auto;
  font-size: 0.66rem;
  padding: 1px 6px;
  border-radius: 999px;
  border: 1px solid var(--border);
  color: var(--text-subtle);
  white-space: nowrap;
}

/* Main Content */
.content-wrap {
  flex: 1;
  margin-left: var(--sidebar-w);
  margin-right: var(--toc-w);
  min-width: 0;
  display: flex;
  justify-content: center;
}

.article {
  width: 100%;
  max-width: 860px;
  padding: 36px 40px 80px;
}

.meta-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 14px;
}

.domain-chip {
  font-size: 0.75rem;
  font-weight: 600;
  padding: 3px 9px;
  border-radius: 999px;
  background: var(--bg-elevated);
  border: 1px solid var(--border);
  color: var(--text-muted);
}

/* Typography */
.article h1 { font-size: 2.05rem; line-height: 1.22; margin: 0 0 18px; letter-spacing: -0.02em; }
.article h2 {
  font-size: 1.45rem; line-height: 1.3;
  margin: 42px 0 14px;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--border);
}
.article h3 { font-size: 1.15rem; margin: 28px 0 10px; }
.article h4 { font-size: 1rem; margin: 20px 0 8px; color: var(--text-muted); }

.anchor-link {
  margin-left: 8px;
  opacity: 0;
  text-decoration: none;
  color: var(--text-subtle);
  font-weight: 400;
  font-size: 0.85em;
}
.article h1:hover .anchor-link,
.article h2:hover .anchor-link,
.article h3:hover .anchor-link { opacity: 1; }

.article p { margin: 0 0 16px; }
.article ul, .article ol { margin: 0 0 18px; padding-left: 24px; }
.article li { margin-bottom: 6px; }
.article a { color: var(--accent); text-decoration: none; }
.article a:hover { text-decoration: underline; }
.article hr { border: none; border-top: 1px solid var(--border); margin: 32px 0; }

.article code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
  font-size: 0.88em;
  background: var(--bg-elevated);
  border: 1px solid var(--border);
  padding: 1px 5px;
  border-radius: 5px;
}

/* Code Blocks */
.code-block {
  margin: 18px 0 24px;
  border-radius: 10px;
  overflow: hidden;
  border: 1px solid var(--border);
  background: var(--bg-code);
  box-shadow: var(--shadow);
}
.code-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 7px 14px;
  background: rgba(255,255,255,0.04);
  border-bottom: 1px solid rgba(255,255,255,0.08);
}
.code-lang {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.72rem;
  font-weight: 700;
  color: #94a3b8;
  letter-spacing: 0.05em;
}
.copy-btn {
  background: rgba(255,255,255,0.08);
  color: #e2e8f0;
  border: 1px solid rgba(255,255,255,0.14);
  border-radius: 6px;
  padding: 3px 10px;
  font-size: 0.76rem;
  cursor: pointer;
}
.copy-btn:hover { background: rgba(255,255,255,0.18); }
.code-block pre {
  margin: 0;
  padding: 16px;
  overflow-x: auto;
  color: #e2e8f0;
  font-size: 0.87rem;
  line-height: 1.55;
}
.code-block pre code {
  background: transparent;
  border: none;
  padding: 0;
  color: inherit;
  font-size: inherit;
}

/* Tables */
.table-wrap {
  overflow-x: auto;
  margin: 18px 0 24px;
  border: 1px solid var(--border);
  border-radius: 10px;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.91rem;
}
th, td {
  padding: 10px 14px;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}
th {
  background: var(--bg-elevated);
  font-weight: 600;
  color: var(--text);
}
tr:last-child td { border-bottom: none; }

/* Alerts & Blockquotes */
blockquote {
  margin: 18px 0;
  padding: 12px 18px;
  border-left: 4px solid var(--accent);
  background: var(--bg-elevated);
  border-radius: 0 8px 8px 0;
  color: var(--text-muted);
}
blockquote p:last-child { margin-bottom: 0; }

.alert {
  margin: 20px 0;
  padding: 14px 18px;
  border-radius: 10px;
  border-left: 4px solid;
  background: var(--bg-elevated);
}
.alert-title {
  font-weight: 700;
  font-size: 0.9rem;
  margin-bottom: 6px;
  display: flex;
  align-items: center;
  gap: 6px;
}
.alert-body p:last-child { margin-bottom: 0; }
.alert-note { border-color: #3b82f6; } .alert-note .alert-title { color: #2563eb; }
.alert-tip { border-color: #10b981; } .alert-tip .alert-title { color: #059669; }
.alert-important { border-color: #8b5cf6; } .alert-important .alert-title { color: #7c3aed; }
.alert-warning { border-color: #f59e0b; } .alert-warning .alert-title { color: #d97706; }
.alert-caution { border-color: #ef4444; } .alert-caution .alert-title { color: #dc2626; }

[data-theme="dark"] .alert-note .alert-title { color: #60a5fa; }
[data-theme="dark"] .alert-tip .alert-title { color: #34d399; }
[data-theme="dark"] .alert-important .alert-title { color: #a78bfa; }
[data-theme="dark"] .alert-warning .alert-title { color: #fbbf24; }
[data-theme="dark"] .alert-caution .alert-title { color: #f87171; }

/* Media, SVG & Mermaid */
.media-figure {
  margin: 24px 0;
  padding: 16px;
  background: #ffffff;
  border: 1px solid var(--border);
  border-radius: 12px;
  text-align: center;
  box-shadow: var(--shadow);
}
.media-figure img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
}
.zoomable { cursor: zoom-in; }
.media-figure figcaption {
  margin-top: 10px;
  font-size: 0.85rem;
  color: #475569;
  font-style: italic;
}

.mermaid-wrapper {
  margin: 22px 0;
  padding: 18px;
  background: var(--bg-elevated);
  border: 1px solid var(--border);
  border-radius: 12px;
  overflow-x: auto;
  text-align: center;
}
.mermaid-wrapper pre.mermaid {
  margin: 0;
  background: transparent;
  font-family: inherit;
}

/* Multi-Tab Code Blocks */
.code-tabs {
  margin: 20px 0 26px;
  border: 1px solid var(--border);
  border-radius: 12px;
  overflow: hidden;
  background: var(--bg-elevated);
  box-shadow: var(--shadow);
}
.tab-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  padding: 8px 10px 0;
  background: var(--bg-sidebar);
  border-bottom: 1px solid var(--border);
}
.tab-btn {
  background: transparent;
  border: 1px solid transparent;
  border-bottom: none;
  border-radius: 8px 8px 0 0;
  padding: 7px 14px;
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--text-muted);
  cursor: pointer;
  margin-bottom: -1px;
  transition: background 0.15s ease, color 0.15s ease;
}
.tab-btn:hover {
  color: var(--text);
  background: var(--accent-soft);
}
.tab-btn.active {
  background: var(--bg-elevated);
  color: var(--accent-text);
  border-color: var(--border);
  border-bottom: 1px solid var(--bg-elevated);
}
.tab-panels {
  padding: 12px 14px 4px;
}
.tab-panel { display: none; }
.tab-panel.active { display: block; }
.tab-panel .code-block { margin: 6px 0 12px; }
.tab-panel p:first-child { margin-top: 2px; font-size: 0.9rem; color: var(--text-muted); }

/* Learning Stage Banners (3-Stage Visual Separation) */
.stage-banner {
  margin: 34px 0 20px;
  padding: 16px 20px;
  border-radius: 12px;
  border: 1px solid var(--border);
  border-left: 5px solid var(--accent);
  background: var(--bg-elevated);
  box-shadow: var(--shadow);
}
.stage-banner.stage-1 { border-left-color: #16a34a; }
.stage-banner.stage-2 { border-left-color: #2563eb; }
.stage-banner.stage-3 { border-left-color: #7c3aed; }
.stage-kicker {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  padding: 2px 8px;
  border-radius: 999px;
  margin-bottom: 6px;
}
.stage-banner.stage-1 .stage-kicker { background: var(--badge-beg-bg); color: var(--badge-beg-fg); }
.stage-banner.stage-2 .stage-kicker { background: var(--accent-soft); color: var(--accent-text); }
.stage-banner.stage-3 .stage-kicker { background: var(--badge-adv-bg); color: var(--badge-adv-fg); }
.stage-title {
  font-size: 1.32rem;
  font-weight: 700;
  line-height: 1.25;
  color: var(--text);
}
.stage-title:hover .anchor-link { opacity: 1; }
.stage-desc {
  margin: 6px 0 0 !important;
  font-size: 0.93rem;
  color: var(--text-muted);
}

/* Scenario Collapsibles */
.scenario-details {
  margin: 14px 0 22px;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--bg-elevated);
  overflow: hidden;
}
.scenario-details summary {
  padding: 12px 16px;
  font-weight: 600;
  cursor: pointer;
  color: var(--accent-text);
  list-style: none;
  display: flex;
  align-items: center;
  gap: 8px;
}
.scenario-details summary::before {
  content: "▸";
  display: inline-block;
  transition: transform 0.15s ease;
}
.scenario-details[open] summary::before { transform: rotate(90deg); }
.details-body {
  padding: 4px 18px 16px;
  border-top: 1px solid var(--border);
}

/* Right TOC */
.toc {
  position: fixed;
  top: var(--header-h);
  right: 0; bottom: 0;
  width: var(--toc-w);
  padding: 24px 16px;
  overflow-y: auto;
  border-left: 1px solid var(--border);
  font-size: 0.83rem;
}
.toc-title {
  font-size: 0.74rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-subtle);
  margin-bottom: 10px;
}
.toc a {
  display: block;
  padding: 4px 0;
  color: var(--text-muted);
  text-decoration: none;
  line-height: 1.35;
}
.toc a:hover, .toc a.active { color: var(--accent); font-weight: 600; }
.toc a.toc-h3 { padding-left: 12px; font-size: 0.8rem; }

/* Prev / Next Footer */
.pager {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  margin-top: 48px;
  padding-top: 24px;
  border-top: 1px solid var(--border);
}
.pager-card {
  flex: 1;
  max-width: 48%;
  padding: 14px 16px;
  border: 1px solid var(--border);
  border-radius: 10px;
  text-decoration: none;
  color: var(--text);
  background: var(--bg-elevated);
}
.pager-card:hover { border-color: var(--accent); background: var(--accent-soft); }
.pager-card.next { text-align: right; margin-left: auto; }
.pager-dir { font-size: 0.75rem; text-transform: uppercase; color: var(--text-subtle); font-weight: 700; }
.pager-title { font-weight: 600; font-size: 0.94rem; margin-top: 4px; color: var(--accent-text); }

/* Lightbox */
.lightbox {
  position: fixed;
  inset: 0;
  background: rgba(2, 6, 23, 0.86);
  display: none;
  align-items: center;
  justify-content: center;
  z-index: 500;
  padding: 24px;
  cursor: zoom-out;
}
.lightbox.open { display: flex; }
.lightbox img {
  max-width: 94vw;
  max-height: 90vh;
  background: #ffffff;
  border-radius: 12px;
  padding: 16px;
}

/* Responsive */
@media (max-width: 1200px) {
  .toc { display: none; }
  .content-wrap { margin-right: 0; }
}
@media (max-width: 860px) {
  .menu-btn { display: inline-flex; }
  .sidebar { transform: translateX(-100%); transition: transform 0.2s ease; }
  .sidebar.open { transform: translateX(0); box-shadow: 4px 0 24px rgba(0,0,0,0.25); }
  .content-wrap { margin-left: 0; }
  .article { padding: 24px 18px 60px; }
  .pager { flex-direction: column; }
  .pager-card { max-width: 100%; }
}
"""

APP_JS = r"""
(function () {
  // Theme initialization
  const savedTheme = localStorage.getItem("genai-course-theme") || "light";
  document.documentElement.setAttribute("data-theme", savedTheme);

  window.toggleTheme = function () {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("genai-course-theme", next);
    updateThemeBtn();
  };

  function updateThemeBtn() {
    const btn = document.getElementById("themeBtn");
    if (!btn) return;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    btn.textContent = isDark ? "☀ Light" : "☾ Dark";
  }

  window.toggleSidebar = function () {
    const sb = document.getElementById("sidebar");
    if (sb) sb.classList.toggle("open");
  };

  window.selectTab = function (btn) {
    const key = btn.getAttribute("data-tab-key");
    if (!key) return;
    // Activate clicked tab group
    const group = btn.closest(".code-tabs");
    if (group) activateTabInGroup(group, key);
    // Sync all other tab groups on the page that contain this SDK/variant
    document.querySelectorAll(".code-tabs").forEach(function (g) {
      if (g !== group && g.querySelector('.tab-btn[data-tab-key="' + key + '"]')) {
        activateTabInGroup(g, key);
      }
    });
    try { localStorage.setItem("genai-course-preferred-sdk", key); } catch (e) {}
  };

  function activateTabInGroup(group, key) {
    group.querySelectorAll(".tab-btn").forEach(function (b) {
      b.classList.toggle("active", b.getAttribute("data-tab-key") === key);
    });
    group.querySelectorAll(".tab-panel").forEach(function (p) {
      p.classList.toggle("active", p.getAttribute("data-tab-key") === key);
    });
  }

  window.copyCode = function (btn) {
    const pre = btn.closest(".code-block").querySelector("pre code");
    if (!pre) return;
    navigator.clipboard.writeText(pre.innerText).then(function () {
      const old = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(function () { btn.textContent = old; }, 1400);
    });
  };

  document.addEventListener("DOMContentLoaded", function () {
    updateThemeBtn();

    // Restore preferred SDK tab across pages if available
    try {
      const prefSdk = localStorage.getItem("genai-course-preferred-sdk");
      if (prefSdk) {
        document.querySelectorAll(".code-tabs").forEach(function (g) {
          if (g.querySelector('.tab-btn[data-tab-key="' + prefSdk + '"]')) {
            activateTabInGroup(g, prefSdk);
          }
        });
      }
    } catch (e) {}

    // Syntax highlighting if highlight.js loaded
    if (window.hljs) {
      document.querySelectorAll(".code-block pre code").forEach(function (el) {
        window.hljs.highlightElement(el);
      });
    }

    // Mermaid rendering if mermaid.js loaded
    if (window.mermaid) {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      window.mermaid.initialize({
        startOnLoad: true,
        theme: isDark ? "dark" : "default",
        securityLevel: "loose"
      });
    }

    // Image / SVG lightbox zoom
    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lightboxImg");
    document.querySelectorAll(".zoomable").forEach(function (img) {
      img.addEventListener("click", function () {
        if (!lb || !lbImg) return;
        lbImg.src = img.src;
        lbImg.alt = img.alt;
        lb.classList.add("open");
      });
    });
    if (lb) {
      lb.addEventListener("click", function () { lb.classList.remove("open"); });
    }

    // Client-side instant search (works offline via file://)
    const input = document.getElementById("searchInput");
    const box = document.getElementById("searchResults");
    const rootRel = document.body.getAttribute("data-root") || "";
    const docs = window.__COURSE_SEARCH__ || [];

    if (input && box) {
      input.addEventListener("input", function () {
        const q = input.value.trim().toLowerCase();
        if (q.length < 2) {
          box.classList.remove("open");
          box.innerHTML = "";
          return;
        }
        const matches = docs
          .filter(function (d) {
            return d.title.toLowerCase().includes(q) || d.text.toLowerCase().includes(q);
          })
          .slice(0, 8);

        if (!matches.length) {
          box.innerHTML = '<div class="search-empty">No matching topics found.</div>';
        } else {
          box.innerHTML = matches.map(function (d) {
            const idx = d.text.toLowerCase().indexOf(q);
            const start = Math.max(0, idx - 45);
            const snippet = idx >= 0
              ? (start > 0 ? "..." : "") + d.text.slice(start, start + 130) + "..."
              : d.text.slice(0, 120) + "...";
            return (
              '<a class="search-item" href="' + rootRel + d.url + '">' +
              '<div class="search-item-title">' + d.title + "</div>" +
              '<div class="search-item-snippet">' + snippet.replace(/</g, "&lt;") + "</div>" +
              "</a>"
            );
          }).join("");
        }
        box.classList.add("open");
      });

      document.addEventListener("click", function (e) {
        if (!e.target.closest(".search-box")) {
          box.classList.remove("open");
        }
      });
    }

    // Scroll spy for right TOC
    const tocLinks = Array.from(document.querySelectorAll(".toc a"));
    if (tocLinks.length) {
      const targets = tocLinks.map(function (a) {
        return document.getElementById(a.getAttribute("href").slice(1));
      }).filter(Boolean);

      window.addEventListener("scroll", function () {
        let current = targets[0];
        for (const el of targets) {
          if (el.getBoundingClientRect().top <= 110) current = el;
        }
        tocLinks.forEach(function (a) {
          a.classList.toggle("active", current && a.getAttribute("href") === "#" + current.id);
        });
      }, { passive: true });
    }
  });
})();
"""


# ---------------------------------------------------------------------------
# HTML Template Assembly
# ---------------------------------------------------------------------------

def rel_prefix(output_rel: str) -> str:
    depth = len(Path(output_rel).parts) - 1
    return "../" * depth


def build_sidebar(manifest: dict[str, Any], current_output: str, existing_outputs: set[str]) -> str:
    prefix = rel_prefix(current_output)
    home = manifest["home"]
    home_active = " active" if current_output == home["output"] else ""
    parts = [
        f'<a class="nav-home{home_active}" href="{prefix}{home["output"]}">'
        f'<span>&#127968;</span> {html.escape(home["title"])}</a>'
    ]

    for track in manifest["tracks"]:
        badge_cls = f'badge-{track["id"]}'
        parts.append('<div class="track-group">')
        parts.append(
            f'<div class="track-header">'
            f'<span>{html.escape(track["title"])}</span>'
            f'<span class="track-badge {badge_cls}">{html.escape(track["badge"])}</span>'
            f"</div>"
        )
        for mod in track["modules"]:
            is_ready = mod["output"] in existing_outputs
            is_active = current_output == mod["output"]
            cls = "nav-link"
            if is_active:
                cls += " active"
            if not is_ready:
                cls += " planned"
            href = f'{prefix}{mod["output"]}' if is_ready else "#"
            planned_tag = '' if is_ready else '<span class="planned-tag">Soon</span>'
            parts.append(
                f'<a class="{cls}" href="{href}">'
                f'<span class="nav-num">{html.escape(mod["number"])}</span>'
                f'<span>{html.escape(mod["title"])}</span>'
                f"{planned_tag}</a>"
            )
        parts.append("</div>")

    return "\n".join(parts)


def build_toc(headings: list[dict[str, Any]]) -> str:
    if not headings:
        return ""
    links = [
        f'<a class="toc-h{h["level"]}" href="#{h["id"]}">{html.escape(h["text"])}</a>'
        for h in headings
    ]
    return '<aside class="toc"><div class="toc-title">On This Page</div>' + "\n".join(links) + "</aside>"


def build_pager(prev_page: dict[str, Any] | None, next_page: dict[str, Any] | None, current_output: str) -> str:
    if not prev_page and not next_page:
        return ""
    prefix = rel_prefix(current_output)
    cards: list[str] = []
    if prev_page:
        cards.append(
            f'<a class="pager-card prev" href="{prefix}{prev_page["output"]}">'
            f'<div class="pager-dir">&larr; Previous</div>'
            f'<div class="pager-title">{html.escape(prev_page["title"])}</div>'
            f"</a>"
        )
    if next_page:
        cards.append(
            f'<a class="pager-card next" href="{prefix}{next_page["output"]}">'
            f'<div class="pager-dir">Next &rarr;</div>'
            f'<div class="pager-title">{html.escape(next_page["title"])}</div>'
            f"</a>"
        )
    return '<nav class="pager">' + "\n".join(cards) + "</nav>"


def render_page_html(
    manifest: dict[str, Any],
    page: dict[str, Any],
    body_html: str,
    headings: list[dict[str, Any]],
    sidebar_html: str,
    pager_html: str,
) -> str:
    prefix = rel_prefix(page["output"])
    domains = page.get("domains", [])
    meta_chips = ""
    if domains:
        chips = "".join(f'<span class="domain-chip">{html.escape(d)}</span>' for d in domains)
        track_label = page.get("track_badge", "")
        track_id = page.get("track_id", "")
        track_chip = (
            f'<span class="track-badge badge-{track_id}">{html.escape(track_label)}</span>'
            if track_label
            else ""
        )
        meta_chips = f'<div class="meta-bar">{track_chip}{chips}</div>'

    toc_html = build_toc(headings)
    title_full = f'{page["title"]} | {manifest["title"]}'

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title_full)}</title>
  <link rel="stylesheet" href="{prefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/styles/tokyo-night-dark.min.css" />
</head>
<body data-root="{prefix}">
  <header class="topbar">
    <div class="topbar-left">
      <button type="button" class="menu-btn" onclick="toggleSidebar()" aria-label="Toggle Menu">&#9776;</button>
      <a class="brand" href="{prefix}{manifest['home']['output']}">
        <span class="brand-mark">AI</span>
        <span>{html.escape(manifest['title'])}</span>
      </a>
    </div>
    <div class="search-box">
      <span class="search-icon">&#128269;</span>
      <input id="searchInput" class="search-input" type="search" placeholder="Search lessons, concepts, tools..." autocomplete="off" />
      <div id="searchResults" class="search-results"></div>
    </div>
    <button id="themeBtn" type="button" class="theme-btn" onclick="toggleTheme()">&#9790; Dark</button>
  </header>

  <div class="layout">
    <aside id="sidebar" class="sidebar">
      {sidebar_html}
    </aside>

    <div class="content-wrap">
      <main class="article">
        {meta_chips}
        {body_html}
        {pager_html}
      </main>
    </div>

    {toc_html}
  </div>

  <div id="lightbox" class="lightbox" title="Click anywhere to close">
    <img id="lightboxImg" src="" alt="" />
  </div>

  <script src="{prefix}assets/search-data.js"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/highlight.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
  <script src="{prefix}assets/app.js"></script>
</body>
</html>
"""


def build() -> None:
    if not MANIFEST_PATH.exists():
        print(f"Error: {MANIFEST_PATH} not found.", file=sys.stderr)
        sys.exit(1)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # Collect ordered pages to build; fail loudly if a published source is missing
    all_pages: list[dict[str, Any]] = []
    missing_published: list[str] = []

    home = dict(manifest["home"])
    home_src = ROOT / home["source"]
    if home_src.exists():
        all_pages.append(home)
    else:
        missing_published.append(f"home ({home['id']}): {home['source']}")

    for track in manifest["tracks"]:
        for mod in track["modules"]:
            src = ROOT / mod["source"]
            status = mod.get("status", "planned")
            if src.exists():
                entry = dict(mod)
                entry["track_id"] = track["id"]
                entry["track_badge"] = track["badge"]
                all_pages.append(entry)
            elif status == "published":
                missing_published.append(f"module {mod['id']}: {mod['source']}")

    if missing_published:
        print("Error: Missing published Markdown source file(s):", file=sys.stderr)
        for item in missing_published:
            print(f"  - {item}", file=sys.stderr)
        sys.exit(1)

    existing_outputs = {p["output"] for p in all_pages}

    # Prepare dist/
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    (DIST_DIR / "assets").mkdir(parents=True, exist_ok=True)

    # Copy docs/assets/* -> dist/assets/*
    docs_assets = DOCS_DIR / "assets"
    if docs_assets.exists():
        for item in docs_assets.rglob("*"):
            if item.is_file():
                rel = item.relative_to(docs_assets)
                dest = DIST_DIR / "assets" / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest)

    # Write static CSS & JS
    (DIST_DIR / "assets" / "styles.css").write_text(STYLES_CSS.strip() + "\n", encoding="utf-8")
    (DIST_DIR / "assets" / "app.js").write_text(APP_JS.strip() + "\n", encoding="utf-8")

    # Build pages + search index
    search_index: list[dict[str, str]] = []

    for idx, page in enumerate(all_pages):
        md_text = (ROOT / page["source"]).read_text(encoding="utf-8")
        renderer = MarkdownRenderer(page["output"])
        body_html = renderer.render(md_text)

        sidebar_html = build_sidebar(manifest, page["output"], existing_outputs)
        prev_page = all_pages[idx - 1] if idx > 0 else None
        next_page = all_pages[idx + 1] if idx + 1 < len(all_pages) else None
        pager_html = build_pager(prev_page, next_page, page["output"])

        full_html = render_page_html(
            manifest=manifest,
            page=page,
            body_html=body_html,
            headings=renderer.headings,
            sidebar_html=sidebar_html,
            pager_html=pager_html,
        )

        out_file = DIST_DIR / page["output"]
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(full_html, encoding="utf-8")

        search_index.append(
            {
                "title": page["title"],
                "url": page["output"],
                "text": strip_markdown(md_text)[:4000],
            }
        )
        print(f"  Built: dist/{page['output']}")

    # Write offline-compatible search JS
    search_js = "window.__COURSE_SEARCH__ = " + json.dumps(search_index, ensure_ascii=False) + ";\n"
    (DIST_DIR / "assets" / "search-data.js").write_text(search_js, encoding="utf-8")

    # Disable Jekyll processing on GitHub Pages
    (DIST_DIR / ".nojekyll").write_text("", encoding="utf-8")

    print(f"\nDone! Built {len(all_pages)} page(s) into: {DIST_DIR}")
    print(f"Open: {DIST_DIR / 'index.html'}")


if __name__ == "__main__":
    build()
