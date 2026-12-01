"""Fast checks for the landing site in site/.

Every script of the site must parse, and every local file that a page or a module names must exist. Run from the
repository root: python3 scripts/check_site.py, after python3 site/build_examples.py has generated the examples page.
The Site workflow runs both on each pull request that touches site/.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
# Vendored libraries are checked by their authors; templates are inputs to site/build_examples.py.
SKIP = {"vendor", "templates", "__pycache__"}
IMPORT = re.compile(r"""(?:\bfrom\s+|\bimport\s*\(\s*)['"](\.{1,2}/[^'"]+)['"]""")
SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)


class References(HTMLParser):
    """Collects the src and href values of a page."""

    def __init__(self) -> None:
        super().__init__()
        self.values: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.values += [value for name, value in attrs if name in ("src", "href") and value]


def local_path(value: str) -> str | None:
    """The file part of a relative reference, or None for an external, anchor or root-absolute one."""
    if SCHEME.match(value) or value.startswith(("#", "/")):
        return None
    return value.split("#", 1)[0].split("?", 1)[0] or None


def site_files(pattern: str) -> list[Path]:
    return sorted(p for p in SITE.rglob(pattern) if not SKIP & set(p.relative_to(SITE).parts))


def main() -> int:
    errors: list[str] = []
    for page in site_files("*.html"):
        refs = References()
        refs.feed(page.read_text(encoding="utf-8"))
        for value in refs.values:
            path = local_path(value)
            if path is None:
                continue
            target = (page.parent / path).resolve()
            # The deploy adds the docs site at docs/, and the Docs workflow checks its links.
            if target.is_relative_to(SITE.resolve() / "docs"):
                continue
            if path.endswith("/"):
                target = target / "index.html"
            if not target.exists():
                errors.append(f"{page.relative_to(ROOT)}: no file for {value}")

    node = shutil.which("node")
    if node is None:
        errors.append("node is not on PATH, so the scripts were not parsed")
    with tempfile.TemporaryDirectory() as tmp:
        for script in site_files("*.js"):
            text = script.read_text(encoding="utf-8")
            for value in IMPORT.findall(text):
                if not (script.parent / value.split("?", 1)[0]).exists():
                    errors.append(f"{script.relative_to(ROOT)}: no file for import {value}")
            if node is None:
                continue
            # Parsed as a module, as the page loads most of them; a classic script parses the same way.
            copy = Path(tmp) / f"{script.stem}.mjs"
            copy.write_text(text, encoding="utf-8")
            result = subprocess.run([node, "--check", str(copy)], capture_output=True, text=True)
            if result.returncode:
                lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
                named = [line for line in lines if "Error" in line]
                errors.append(f"{script.relative_to(ROOT)}: {(named or lines or ['does not parse'])[0]}")

    for error in errors:
        print(error, file=sys.stderr)
    checked = len(site_files("*.html")) + len(site_files("*.js"))
    print(f"check_site: {checked} files, {len(errors)} problems")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
