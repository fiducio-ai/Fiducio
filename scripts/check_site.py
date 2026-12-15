"""Check the built paper page, its relative assets and byte-for-byte copy."""

from __future__ import annotations

import argparse
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if value and key in {"src", "href"}:
                self.refs.append(value)


def _resolve(base: Path, ref: str) -> Path | None:
    url = urlsplit(ref.strip())
    if url.scheme or url.netloc or not url.path:
        return None
    path = unquote(url.path)
    if path.startswith("/"):
        raise ValueError(f"root-relative reference breaks subpath deployment: {ref}")
    return base / path


def check(source: Path, site: Path) -> None:
    page = site / "paper/index.html"
    if not page.is_file():
        raise ValueError("built paper page is missing")
    parser = References()
    parser.feed(page.read_text())
    for ref in parser.refs:
        target = _resolve(page.parent, ref)
        if target is not None and not target.exists():
            raise ValueError(f"missing built page resource: {ref}")
    css_path = site / "paper/assets/page.css"
    if not css_path.is_file():
        raise ValueError("built stylesheet is missing")
    css = css_path.read_text()
    for match in re.finditer(r"url\(([^)]*)\)", css, flags=re.IGNORECASE):
        ref = match.group(1).strip().strip("'\"")
        target = _resolve(css_path.parent, ref)
        if target is not None and not target.exists():
            raise ValueError(f"missing stylesheet resource: {ref}")
    source_files = {path.relative_to(source) for path in source.rglob("*") if path.is_file()}
    for relative in source_files:
        path = source / relative
        built = site / "paper" / relative
        if not built.is_file() or path.read_bytes() != built.read_bytes():
            raise ValueError(f"paper asset differs or is missing: {path}")
    for built in (site / "paper").rglob("*"):
        if built.is_file() and built.relative_to(site / "paper") not in source_files:
            raise ValueError(f"unexpected built paper asset: {built}")
    if not (site / "index.html").is_file():
        raise ValueError("documentation homepage is missing")
    print("Paper page, assets and documentation links verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("docs/paper"))
    parser.add_argument("--site", type=Path, default=Path("site"))
    args = parser.parse_args()
    check(args.source, args.site)
