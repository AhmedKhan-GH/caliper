"""Opens the landing page in headless Chrome and fails on an uncaught page error.

It serves site/ on a free local port, loads index.html, scrolls through the page so that every section starts its
scripts and loads its data, and reports any uncaught exception. Run from the repository root:
python3 scripts/smoke_site.py. The Site workflow runs it with the Chrome that the runner image provides.
"""
from __future__ import annotations

import functools
import http.server
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parent.parent / "site"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    """Serves site/ without a log line per request."""

    def log_message(self, format: str, *args: object) -> None:
        pass


def main() -> int:
    handler = functools.partial(QuietHandler, directory=str(SITE))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    errors: list[str] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome")
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda e: errors.append(str(e).splitlines()[0]))
            page.goto(url, wait_until="load", timeout=60000)
            height = int(page.evaluate("document.documentElement.scrollHeight - innerHeight"))
            for y in range(0, height + 1, 600):
                page.evaluate(f"window.scrollTo(0, {y})")
                page.wait_for_timeout(40)
            page.wait_for_timeout(2000)
            browser.close()
    finally:
        server.shutdown()
    for error in errors:
        print(f"page error: {error}", file=sys.stderr)
    print(f"smoke_site: {len(errors)} page errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
