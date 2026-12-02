"""Emits static HTML redirect pages for moved documentation URLs."""
from __future__ import annotations

import html
import json
import posixpath

from mkdocs.structure.files import File

# (old_page_slug, new_page_slug, target_title)
REDIRECTS: tuple[tuple[str, str, str], ...] = (
    ("web/program-embedding", "cpp/program-embedding", "Program Embedding"),
    ("web/embedding-api", "cpp/embedding-api", "Caliper C++ View Part Reference"),
    ("embed/index", "cpp/index", "Caliper C++"),
    ("embed/program-embedding", "cpp/program-embedding", "Program Embedding"),
    ("embed/linking", "cpp/linking", "Package Linking"),
    ("embed/frame-loop", "cpp/frame-loop", "Core Frame Loop"),
    ("embed/windowless-mode", "cpp/windowless-mode", "Windowless Mode"),
    ("embed/host-services", "cpp/host-services", "Host Services"),
    ("embed/embedding-api", "cpp/embedding-api", "Caliper C++ View Part Reference"),
    ("introduction/index", "index", "Overview"),
)


def _dir_slug(slug: str) -> str:
    if slug == "index":
        return ""
    if slug.endswith("/index"):
        return slug[: -len("/index")]
    return slug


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
            old_dir = _dir_slug(old_slug)
            new_dir = _dir_slug(new_slug)
            src_uri = f"{old_dir}/index.html" if old_dir else "index.html"
            rel = posixpath.relpath(new_dir or ".", old_dir or ".")
            rel_target = "./" if rel == "." else f"{rel}/"
            if site_url:
                canonical = f"{site_url}/{new_dir}/" if new_dir else f"{site_url}/"
            else:
                canonical = rel_target
        else:
            src_uri = f"{old_slug}.html"
            rel_target = posixpath.relpath(f"{new_slug}.html", posixpath.dirname(old_slug) or ".")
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
