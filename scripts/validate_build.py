#!/usr/bin/env python3
"""
Automated Build & Content Validation Script (Pure Python Standard Library).

Checks performed:
1. Python syntax across all .py files in scripts/ and labs/
2. Manifest integrity in course.json:
   - Missing published Markdown sources
   - Duplicate module identifiers (id and number)
   - Duplicate output paths
3. Generated HTML integrity in dist/:
   - Broken generated internal links (file targets & #fragment anchors)
   - Missing local assets (<img>, <script>, <link>, valid SVG XML)
   - Missing local image references in published Markdown files

Exits with status code 0 if all checks pass, or 1 with clear error diagnostics.
"""

from __future__ import annotations

import argparse
import ast
import json
import posixpath
import re
import sys
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit


DEFAULT_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_SCHEMES = ("http://", "https://", "mailto:", "tel:", "javascript:", "data:")


class HtmlAuditParser(HTMLParser):
    """Collect element IDs, anchor links, and local asset references from an HTML file."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.links: list[dict[str, str]] = []
        self.assets: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        el_id = attr_map.get("id", "").strip()
        if el_id:
            self.ids.add(el_id)

        tag_l = tag.lower()
        if tag_l == "a" and "href" in attr_map:
            self.links.append(
                {
                    "href": attr_map["href"].strip(),
                    "class": attr_map.get("class", ""),
                }
            )
        elif tag_l == "img" and "src" in attr_map:
            # Skip runtime-populated lightbox <img> placeholder with empty src
            if el_id == "lightboxImg" and attr_map["src"].strip() == "":
                return
            self.assets.append({"tag": "img", "attr": "src", "url": attr_map["src"].strip()})
        elif tag_l == "script" and "src" in attr_map:
            self.assets.append({"tag": "script", "attr": "src", "url": attr_map["src"].strip()})
        elif tag_l == "link" and "href" in attr_map:
            self.assets.append({"tag": "link", "attr": "href", "url": attr_map["href"].strip()})


def is_external(url: str) -> bool:
    return url.lower().startswith(EXTERNAL_SCHEMES)


def normalize_output_path(path_str: str) -> str:
    norm = posixpath.normpath(path_str.replace("\\", "/").lstrip("/"))
    return norm.lower()


def check_python_syntax(root: Path) -> list[str]:
    errors: list[str] = []
    scan_dirs = [root / "scripts", root / "labs"]
    py_files: list[Path] = []
    for base in scan_dirs:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            if any(part in {".venv", "venv", "__pycache__"} for part in p.parts):
                continue
            py_files.append(p)

    if not py_files:
        errors.append("No Python files found under scripts/ or labs/ to syntax-check.")
        return errors

    for py_file in py_files:
        try:
            source = py_file.read_text(encoding="utf-8")
            ast.parse(source, filename=str(py_file))
        except SyntaxError as exc:
            rel = py_file.relative_to(root).as_posix()
            errors.append(f"Python syntax error in {rel}:{exc.lineno}: {exc.msg}")
        except Exception as exc:
            rel = py_file.relative_to(root).as_posix()
            errors.append(f"Failed to read/parse {rel}: {exc}")

    return errors


def check_manifest(root: Path) -> tuple[list[str], list[dict[str, Any]]]:
    errors: list[str] = []
    published_pages: list[dict[str, Any]] = []
    manifest_path = root / "course.json"

    if not manifest_path.exists():
        return [f"Missing course manifest: {manifest_path}"], []

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"Invalid JSON in course.json: {exc}"], []

    seen_ids: dict[str, str] = {}
    seen_numbers: dict[str, str] = {}
    seen_outputs: dict[str, str] = {}

    def register_entry(entry: dict[str, Any], label: str, is_home: bool = False) -> None:
        entry_id = str(entry.get("id", "")).strip()
        output = str(entry.get("output", "")).strip()
        source = str(entry.get("source", "")).strip()
        status = str(entry.get("status", "published" if is_home else "planned")).strip().lower()

        if not entry_id:
            errors.append(f"Missing 'id' on {label}.")
        elif entry_id in seen_ids:
            errors.append(f"Duplicate module identifier '{entry_id}' (first in {seen_ids[entry_id]}, again in {label}).")
        else:
            seen_ids[entry_id] = label

        if not is_home:
            num = str(entry.get("number", "")).strip()
            if num:
                if num in seen_numbers:
                    errors.append(f"Duplicate module number '{num}' (first in {seen_numbers[num]}, again in {label}).")
                else:
                    seen_numbers[num] = label

        if not output:
            errors.append(f"Missing 'output' path on {label}.")
        else:
            norm_out = normalize_output_path(output)
            if norm_out in seen_outputs:
                errors.append(f"Duplicate output path '{output}' (first in {seen_outputs[norm_out]}, again in {label}).")
            else:
                seen_outputs[norm_out] = label

        if not source:
            errors.append(f"Missing 'source' path on {label}.")
            return

        src_path = root / source
        if status == "published":
            if not src_path.exists():
                errors.append(f"Missing published Markdown source for {label}: {source}")
            elif src_path.stat().st_size == 0:
                errors.append(f"Published Markdown source is empty for {label}: {source}")
            else:
                published_pages.append(entry)
                dist_out = root / "dist" / output
                if not dist_out.exists():
                    errors.append(f"Missing generated HTML output for published {label}: dist/{output}")
        elif src_path.exists():
            # Source exists even if marked planned; still audit its generated output
            published_pages.append(entry)

    home = manifest.get("home")
    if not isinstance(home, dict):
        errors.append("course.json is missing required 'home' object.")
    else:
        register_entry(home, "home", is_home=True)

    tracks = manifest.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        errors.append("course.json is missing non-empty 'tracks' list.")
    else:
        seen_track_ids: set[str] = set()
        for t_idx, track in enumerate(tracks):
            t_id = str(track.get("id", f"track-{t_idx}")).strip()
            if t_id in seen_track_ids:
                errors.append(f"Duplicate track identifier '{t_id}' in course.json.")
            seen_track_ids.add(t_id)
            for m_idx, mod in enumerate(track.get("modules", [])):
                m_label = f"track '{t_id}' module[{m_idx}] ({mod.get('id', 'unknown')})"
                register_entry(mod, m_label, is_home=False)

    return errors, published_pages


def check_markdown_local_assets(root: Path, published_pages: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    img_re = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")

    for page in published_pages:
        src_rel = page["source"]
        src_path = root / src_rel
        if not src_path.exists():
            continue
        md_text = src_path.read_text(encoding="utf-8")
        # Strip fenced code blocks so sample markdown syntax in code doesn't trigger false positives
        md_no_code = re.sub(r"```[\s\S]*?```", "", md_text)
        for match in img_re.finditer(md_no_code):
            raw_url = match.group(1).strip()
            if not raw_url or is_external(raw_url):
                continue
            path_part = unquote(urlsplit(raw_url).path)
            target = (src_path.parent / path_part).resolve()
            if not target.exists():
                errors.append(f"Missing local asset referenced in {src_rel}: '{raw_url}'")

    return errors


def check_generated_links_and_assets(root: Path) -> tuple[list[str], list[str]]:
    link_errors: list[str] = []
    asset_errors: list[str] = []
    dist_dir = (root / "dist").resolve()

    if not dist_dir.exists():
        return [f"Missing generated output directory: {dist_dir}"], []

    html_files = sorted(dist_dir.rglob("*.html"))
    if not html_files:
        return ["No generated HTML files found in dist/."], []

    parsed_pages: dict[Path, HtmlAuditParser] = {}
    for html_file in html_files:
        parser = HtmlAuditParser()
        parser.feed(html_file.read_text(encoding="utf-8"))
        parsed_pages[html_file.resolve()] = parser

    checked_svgs: set[Path] = set()

    for html_file, parser in parsed_pages.items():
        rel_html = html_file.relative_to(dist_dir).as_posix()

        # 1. Check all internal links & fragment anchors
        for link in parser.links:
            href = link["href"]
            css_cls = link["class"].split()
            if not href or is_external(href):
                continue
            if href == "#" and "planned" in css_cls:
                continue
            if href == "#":
                link_errors.append(f"Empty '#' link in dist/{rel_html}")
                continue

            parts = urlsplit(href)
            path_part = unquote(parts.path)
            frag = unquote(parts.fragment)

            if not path_part:
                # Same-page fragment anchor
                if frag and frag not in parser.ids:
                    link_errors.append(f"Broken same-page anchor '#{frag}' in dist/{rel_html}")
                continue

            target = (html_file.parent / path_part).resolve()
            try:
                target.relative_to(dist_dir)
            except ValueError:
                link_errors.append(f"Internal link escapes dist/ in dist/{rel_html}: '{href}'")
                continue

            if not target.exists():
                link_errors.append(f"Broken internal link in dist/{rel_html}: '{href}' -> missing {target.relative_to(dist_dir).as_posix()}")
                continue

            if frag and target in parsed_pages:
                if frag not in parsed_pages[target].ids:
                    link_errors.append(
                        f"Broken fragment anchor in dist/{rel_html}: '{href}' (missing id='{frag}' in {target.relative_to(dist_dir).as_posix()})"
                    )

        # 2. Check all local assets (<img src>, <script src>, <link href>)
        for asset in parser.assets:
            url = asset["url"]
            if not url:
                asset_errors.append(f"Empty {asset['tag']} {asset['attr']} attribute in dist/{rel_html}")
                continue
            if is_external(url):
                continue

            path_part = unquote(urlsplit(url).path)
            target = (html_file.parent / path_part).resolve()
            try:
                target.relative_to(dist_dir)
            except ValueError:
                asset_errors.append(f"Local asset escapes dist/ in dist/{rel_html}: '{url}'")
                continue

            if not target.exists():
                asset_errors.append(
                    f"Missing local asset in dist/{rel_html} (<{asset['tag']} {asset['attr']}=\"{url}\">)"
                )
                continue

            if target.suffix.lower() == ".svg" and target not in checked_svgs:
                checked_svgs.add(target)
                try:
                    ET.parse(target)
                except ET.ParseError as exc:
                    asset_errors.append(f"Invalid SVG XML in dist/{target.relative_to(dist_dir).as_posix()}: {exc}")

    return link_errors, asset_errors


def validate(root: Path) -> int:
    print(f"Validating GenAI Course build at: {root}\n")

    syntax_errors = check_python_syntax(root)
    manifest_errors, published_pages = check_manifest(root)
    md_asset_errors = check_markdown_local_assets(root, published_pages)
    link_errors, html_asset_errors = check_generated_links_and_assets(root)
    all_asset_errors = md_asset_errors + html_asset_errors

    checks = [
        ("Python syntax (scripts/ & labs/)", syntax_errors),
        ("Manifest integrity (published sources, duplicate IDs/outputs)", manifest_errors),
        ("Generated internal links & fragment anchors", link_errors),
        ("Local assets & SVG XML validity", all_asset_errors),
    ]

    total_errors = 0
    for name, errs in checks:
        if errs:
            print(f"[FAIL] {name} ({len(errs)} issue(s))")
            for err in errs:
                print(f"       - {err}")
            total_errors += len(errs)
        else:
            print(f"[PASS] {name}")

    print()
    if total_errors:
        print(f"VALIDATION FAILED with {total_errors} error(s).", file=sys.stderr)
        return 1

    print(f"VALIDATION PASSED ({len(published_pages)} published page(s) verified).")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate GenAI course sources, scripts, and dist/ output.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Course repository root path.")
    args = parser.parse_args()
    sys.exit(validate(args.root.resolve()))


if __name__ == "__main__":
    main()
