"""Emits static HTML redirect pages for moved documentation URLs."""
from __future__ import annotations

import html
import json
import posixpath

from mkdocs.structure.files import File

# (old_page_slug, new_page_slug, target_title)
REDIRECTS: tuple[tuple[str, str, str], ...] = (
    ("web/program-embedding", "embed/program-embedding", "Program Embedding"),
    ("web/embedding-api", "embed/embedding-api", "Caliper C++ View Part Reference"),
)


def _render_redirect(target_href: str, canonical_href: str, title: str) -> str:
    esc_target = html.escape(target_href, quote=True)
    esc_canonical = html.escape(canonical_href, quote=True)
    esc_title = html.escape(title)
    js_target = json.dumps(target_href)
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        f"  <title>{esc_title}</title>\n"
        f'  <link rel="canonical" href="{esc_canonical}">\n'
        f'  <meta http-equiv="refresh" content="0; url={esc_target}">\n'
        '  <meta name="robots" content="noindex">\n'
        "  <script>\n"
        f"    window.location.replace({js_target} + window.location.search + window.location.hash);\n"
        "  </script>\n"
        "</head>\n"
        "<body>\n"
        f'  <p>This page moved to <a href="{esc_target}">{esc_title}</a>.</p>\n'
        "</body>\n"
        "</html>\n"
    )


def on_files(files, config, **kwargs):
    use_dir_urls = bool(config.get("use_directory_urls", True))
    site_url = (config.get("site_url") or "").rstrip("/")

    for old_slug, new_slug, title in REDIRECTS:
        target_src = f"{new_slug}.md"
        if files.get_file_from_path(target_src) is None:
            raise FileNotFoundError(
                f"redirects: target page {target_src!r} does not exist for redirect from {old_slug!r}"
            )
        if use_dir_urls:
            src_uri = f"{old_slug}/index.html"
            rel_target = posixpath.relpath(new_slug, old_slug) + "/"
            canonical = f"{site_url}/{new_slug}/" if site_url else rel_target
        else:
            src_uri = f"{old_slug}.html"
            rel_target = posixpath.relpath(f"{new_slug}.html", posixpath.dirname(old_slug))
            canonical = f"{site_url}/{new_slug}.html" if site_url else rel_target

        if files.get_file_from_path(src_uri) is not None:
            raise ValueError(f"redirects: {src_uri!r} collides with an existing site file")

        files.append(
            File.generated(
                config,
                src_uri,
                content=_render_redirect(rel_target, canonical, title),
            )
        )
    return files
