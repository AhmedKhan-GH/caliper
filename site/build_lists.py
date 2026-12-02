#!/usr/bin/env python3
"""Generate site/interfaces/index.html, site/offerings/index.html, site/contact/index.html, and site/index.html nav menus."""

from __future__ import annotations

import argparse
import html
import pathlib
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

SITE_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SITE_DIR.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from registry_demos import DEMOS_TOML_REL, validate_demos
from registry_examples import load_examples
from registry_offerings import load_interfaces, load_offerings

NAV_MENUS_PLACEHOLDER = "<!-- CALIPER_NAV_MENUS -->"
NAV_MENUS_BEGIN_MARKER = "<!-- BEGIN CALIPER_NAV_MENUS -->"
NAV_MENUS_END_MARKER = "<!-- END CALIPER_NAV_MENUS -->"

INTERFACES_INTRO_PLACEHOLDER = "<!-- INTERFACES_INTRO -->"
INTERFACES_ROWS_PLACEHOLDER = "<!-- INTERFACES_ROWS -->"
OFFERINGS_INTRO_PLACEHOLDER = "<!-- OFFERINGS_INTRO -->"
OFFERINGS_ROWS_PLACEHOLDER = "<!-- OFFERINGS_ROWS -->"

DEFAULT_INTERFACES_TEMPLATE_REL = pathlib.Path("site") / "templates" / "interfaces.html"
DEFAULT_OFFERINGS_TEMPLATE_REL = pathlib.Path("site") / "templates" / "offerings.html"
DEFAULT_INTERFACES_OUTPUT_REL = pathlib.Path("site") / "interfaces" / "index.html"
DEFAULT_OFFERINGS_OUTPUT_REL = pathlib.Path("site") / "offerings" / "index.html"
DEFAULT_CONTACT_OUTPUT_REL = pathlib.Path("site") / "contact" / "index.html"
DEFAULT_CONTACT_TEMPLATE_REL = pathlib.Path("site") / "templates" / "contact.html"
DEFAULT_INDEX_REL = pathlib.Path("site") / "index.html"

VALID_PAGES: frozenset[str] = frozenset({"home", "interfaces", "offerings", "examples", "contact"})
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")


def _esc(value: str) -> str:
    return html.escape(value, quote=True)


def format_inline_code(text: str) -> str:
    """HTML-escape prose and convert single-backtick spans into <code>...</code>."""
    parts: list[str] = []
    pos = 0
    for match in _INLINE_CODE_RE.finditer(text):
        start, end = match.span()
        if start > pos:
            parts.append(_esc(text[pos:start]))
        parts.append(f"<code>{_esc(match.group(1))}</code>")
        pos = end
    if pos < len(text):
        parts.append(_esc(text[pos:]))
    return "".join(parts)


def doc_path_to_url(doc_rel: str, *, docs_prefix: str = "../docs/") -> str:
    """Convert a repository docs/.../*.md path into a relative MkDocs directory URL."""
    if not doc_rel.startswith("docs/") or not doc_rel.endswith(".md"):
        raise ValueError(f"expected docs/.../*.md path, got {doc_rel!r}")
    inner = doc_rel.removeprefix("docs/").removesuffix(".md")
    if inner == "index":
        return docs_prefix
    if inner.endswith("/index"):
        inner = inner.removesuffix("/index")
    return f"{docs_prefix}{inner}/"


def load_example_menu(root: pathlib.Path) -> list[dict[str, str]]:
    """Return the Examples menu items for the active demos in registry/demos.toml.

    A built-in demo links to its page under docs/examples/. An external demo with an
    example_id links to its card on the Examples page, and any other external demo
    links to its repository. Each item records its target as a (kind, path) pair.
    """
    root_path = pathlib.Path(root)
    path = root_path / DEMOS_TOML_REL
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    # Schema only: scripts/registry.py --check validates the demo paths and cross-checks.
    validate_demos(data)
    card_slugs: dict[str, str] | None = None

    items: list[dict[str, str]] = []
    for entry in data["entries"].values():
        if entry["status"] != "active":
            continue
        demo_id = str(entry["id"])
        if "menu_summary" not in entry:
            raise ValueError(f"{DEMOS_TOML_REL}: active demo {demo_id!r} needs a menu_summary")
        if entry["kind"] == "built in":
            doc_rel = f"docs/examples/{demo_id}.md"
            if not (root_path / doc_rel).is_file():
                raise ValueError(f"{DEMOS_TOML_REL}: built-in demo {demo_id!r} needs {doc_rel}")
            target_kind, target = "docs", doc_path_to_url(doc_rel, docs_prefix="")
        elif entry.get("example_id"):
            if card_slugs is None:
                card_slugs = {str(ex["id"]): str(ex["slug"]) for ex in load_examples(root_path)}
            slug = card_slugs.get(str(entry["example_id"]))
            if slug is None:
                raise ValueError(
                    f"{DEMOS_TOML_REL}: demo {demo_id!r} names example_id "
                    f"{entry['example_id']!r}, which has no active Examples card"
                )
            target_kind, target = "card", f"example-{slug}"
        else:
            target_kind, target = "external", str(entry["repository"])
        items.append(
            {
                "id": demo_id,
                "title": str(entry["title"]),
                "menu_summary": str(entry["menu_summary"]),
                "target_kind": target_kind,
                "target": target,
            }
        )
    return items


def _example_menu_href(item: Mapping[str, str], *, page: str) -> str:
    """Resolve an Examples menu item's link relative to the given site page."""
    site_root = "" if page == "home" else "../"
    kind, target = item["target_kind"], item["target"]
    if kind == "docs":
        return f"{site_root}docs/{target}"
    if kind == "card":
        if page == "examples":
            return f"#{target}"
        return f"{site_root}examples/#{target}"
    return target


def _entry_status_label(entry: Mapping[str, Any]) -> str:
    if "status_label" in entry:
        return str(entry["status_label"] or "")
    raw = entry.get("status", "")
    if raw == "planned":
        return "Planned"
    if raw in ("available", "active", "", None):
        return ""
    return str(raw)


def _render_nav_group(
    entries: Sequence[Mapping[str, Any]],
    *,
    label: str,
    item_href_prefix: str,
    all_href: str,
    all_label: str,
    columns: int | None = None,
    is_current: bool = False,
) -> list[str]:
    attrs = [f'label="{_esc(label)}"']
    if columns is not None:
        attrs.append(f'columns="{columns}"')
    if is_current:
        attrs.append('aria-current="page"')
    lines = [f'  <nav-group {" ".join(attrs)}>']
    for entry in entries:
        href = str(entry["href"]) if "href" in entry else f'{item_href_prefix}{entry["id"]}'
        summary = _esc(str(entry["menu_summary"]))
        title = _esc(str(entry["title"]))
        status = _entry_status_label(entry)
        status_attr = f' data-status="{_esc(status)}"' if status else ""
        lines.append(
            f'    <a href="{_esc(href)}" data-summary="{summary}"{status_attr}>{title}</a>'
        )
    lines.append(f'    <a href="{_esc(all_href)}" data-all>{_esc(all_label)}</a>')
    lines.append("  </nav-group>")
    return lines


def render_nav_menus(
    interfaces: Sequence[Mapping[str, Any]],
    offerings: Sequence[Mapping[str, Any]],
    examples: Sequence[Mapping[str, str]],
    *,
    page: str,
) -> str:
    """Render the Interfaces, Offerings and Examples <nav-group> elements for a site page."""
    if page not in VALID_PAGES:
        allowed = ", ".join(sorted(VALID_PAGES))
        raise ValueError(f"page must be one of {allowed}, got {page!r}")

    if page == "home":
        iface_prefix, iface_all, iface_current = "interfaces/#", "interfaces/", False
        off_prefix, off_all, off_current = "offerings/#", "offerings/", False
    elif page == "interfaces":
        iface_prefix, iface_all, iface_current = "#", "./", True
        off_prefix, off_all, off_current = "../offerings/#", "../offerings/", False
    elif page == "offerings":
        iface_prefix, iface_all, iface_current = "../interfaces/#", "../interfaces/", False
        off_prefix, off_all, off_current = "#", "./", True
    else:  # examples and contact
        iface_prefix, iface_all, iface_current = "../interfaces/#", "../interfaces/", False
        off_prefix, off_all, off_current = "../offerings/#", "../offerings/", False

    lines: list[str] = []
    lines.extend(
        _render_nav_group(
            interfaces,
            label="Interfaces",
            item_href_prefix=iface_prefix,
            all_href=iface_all,
            all_label="All interfaces →",
            columns=2,
            is_current=iface_current,
        )
    )
    lines.extend(
        _render_nav_group(
            offerings,
            label="Offerings",
            item_href_prefix=off_prefix,
            all_href=off_all,
            all_label="All offerings →",
            is_current=off_current,
        )
    )
    examples_all = {"home": "examples/", "examples": "./"}.get(page, "../examples/")
    lines.extend(
        _render_nav_group(
            [{**item, "href": _example_menu_href(item, page=page)} for item in examples],
            label="Examples",
            item_href_prefix="",
            all_href=examples_all,
            all_label="All examples →",
            is_current=page == "examples",
        )
    )
    return "\n".join(lines)


def render_entry_row(
    entry: Mapping[str, Any],
    *,
    docs_prefix: str = "../docs/",
    heading: str = "h2",
) -> str:
    """Render one Interfaces or Offerings catalog row as HTML, with its code name when it has one."""
    anchor_id = _esc(str(entry["id"]))
    title_html = _esc(str(entry["title"]))
    summary_html = format_inline_code(str(entry["summary"]))
    status_label = _entry_status_label(entry)
    doc_rel = str(entry.get("doc", "") or "")
    docs_href = doc_path_to_url(doc_rel, docs_prefix=docs_prefix) if doc_rel else ""

    meta_lines: list[str] = []
    if status_label:
        meta_lines.append(f'            <span class="entry-status">{_esc(status_label)}</span>')
    if docs_href:
        meta_lines.append(
            f'            <a class="entry-link" href="{_esc(docs_href)}">Docs →</a>'
        )

    lines = [
        f'        <div class="entry-row" id="{anchor_id}">',
        f'          <{heading} class="entry-name">{title_html}</{heading}>',
    ]
    code = str(entry.get("code", "") or "")
    if code:
        lines.append(f'          <p class="entry-code"><code>{_esc(code)}</code></p>')
    lines.append(f'          <p class="entry-summary">{summary_html}</p>')
    if meta_lines:
        lines.append('          <div class="entry-meta">')
        lines.extend(meta_lines)
        lines.append("          </div>")
    else:
        lines.append('          <div class="entry-meta"></div>')
    install_command = str(entry.get("install_command", "") or "")
    if install_command:
        lines.append(
            f'          <div class="entry-cmd"><code>{_esc(install_command)}</code>'
            '<button type="button" class="entry-copy" data-copy>Copy</button></div>'
        )
    facts = entry.get("facts") or ()
    if facts:
        lines.append('          <ul class="entry-facts">')
        for fact in facts:
            lines.append(f"            <li>{format_inline_code(str(fact))}</li>")
        lines.append("          </ul>")
    lines.append("        </div>")
    return "\n".join(lines)


def render_interface_group(group: Mapping[str, Any], entries: Sequence[Mapping[str, Any]]) -> str:
    """Render one labeled group of the Interfaces page, with its rows in registry order."""
    by_key = {str(entry["key"]): entry for entry in entries if "key" in entry}
    members = [by_key[key] for key in group["keys"] if key in by_key]
    title = str(group["title"])
    group_id = "group-" + re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    lines = [
        f'      <section class="entry-group" aria-labelledby="{group_id}">',
        f'        <h2 class="group-name" id="{group_id}">{_esc(title)}</h2>',
        '        <div class="entry-list">',
        *(render_entry_row(entry, heading="h3") for entry in members),
        "        </div>",
        "      </section>",
    ]
    return "\n".join(lines)


def _require_placeholder(template_html: str, placeholder: str) -> None:
    if placeholder not in template_html:
        raise ValueError(f"template is missing placeholder {placeholder!r}")


def render_interfaces_page(
    template_html: str,
    interfaces_data: Mapping[str, Any],
    offerings_entries: Sequence[Mapping[str, Any]],
    example_menu: Sequence[Mapping[str, str]],
) -> str:
    """Render the complete site/interfaces/index.html document."""
    _require_placeholder(template_html, NAV_MENUS_PLACEHOLDER)
    _require_placeholder(template_html, INTERFACES_INTRO_PLACEHOLDER)
    _require_placeholder(template_html, INTERFACES_ROWS_PLACEHOLDER)

    entries = interfaces_data["entries"]
    nav_html = render_nav_menus(entries, offerings_entries, example_menu, page="interfaces")
    intro_html = format_inline_code(str(interfaces_data["intro"]))
    groups = interfaces_data.get("groups") or []
    if entries and groups:
        rows_html = "\n".join(render_interface_group(group, entries) for group in groups)
    elif entries:
        rows_html = "\n".join(
            ['      <div class="entry-list">', *(render_entry_row(entry) for entry in entries), "      </div>"]
        )
    else:
        rows_html = '      <p class="empty-note">No interfaces appear in the registry.</p>'

    rendered = template_html.replace(NAV_MENUS_PLACEHOLDER, nav_html, 1)
    rendered = rendered.replace(INTERFACES_INTRO_PLACEHOLDER, intro_html, 1)
    return rendered.replace(INTERFACES_ROWS_PLACEHOLDER, rows_html, 1)


def render_offerings_page(
    template_html: str,
    offerings_data: Mapping[str, Any],
    interfaces_entries: Sequence[Mapping[str, Any]],
    example_menu: Sequence[Mapping[str, str]],
) -> str:
    """Render the complete site/offerings/index.html document."""
    _require_placeholder(template_html, NAV_MENUS_PLACEHOLDER)
    _require_placeholder(template_html, OFFERINGS_INTRO_PLACEHOLDER)
    _require_placeholder(template_html, OFFERINGS_ROWS_PLACEHOLDER)

    entries = offerings_data["entries"]
    nav_html = render_nav_menus(interfaces_entries, entries, example_menu, page="offerings")
    intro_html = format_inline_code(str(offerings_data["intro"]))
    if entries:
        rows_html = "\n".join(render_entry_row(entry) for entry in entries)
    else:
        rows_html = '        <p class="empty-note">No active offerings appear in the registry.</p>'

    rendered = template_html.replace(NAV_MENUS_PLACEHOLDER, nav_html, 1)
    rendered = rendered.replace(OFFERINGS_INTRO_PLACEHOLDER, intro_html, 1)
    return rendered.replace(OFFERINGS_ROWS_PLACEHOLDER, rows_html, 1)


def render_contact_page(
    template_html: str,
    interfaces_entries: Sequence[Mapping[str, Any]],
    offerings_entries: Sequence[Mapping[str, Any]],
    example_menu: Sequence[Mapping[str, str]],
) -> str:
    """Render the complete site/contact/index.html document."""
    _require_placeholder(template_html, NAV_MENUS_PLACEHOLDER)
    nav_html = render_nav_menus(interfaces_entries, offerings_entries, example_menu, page="contact")
    return template_html.replace(NAV_MENUS_PLACEHOLDER, nav_html, 1)


def replace_index_nav_block(
    existing: str,
    rendered_nav: str,
    rel: str = "site/index.html",
) -> str:
    """Replace the content between CALIPER_NAV_MENUS markers in site/index.html."""
    begin_count = existing.count(NAV_MENUS_BEGIN_MARKER)
    end_count = existing.count(NAV_MENUS_END_MARKER)
    if begin_count == 0 or end_count == 0:
        raise ValueError(
            f"{rel} is missing markers {NAV_MENUS_BEGIN_MARKER!r} ... {NAV_MENUS_END_MARKER!r}"
        )
    if begin_count > 1 or end_count > 1:
        raise ValueError(
            f"{rel} has duplicated markers {NAV_MENUS_BEGIN_MARKER!r} ... {NAV_MENUS_END_MARKER!r}"
        )

    begin_idx = existing.index(NAV_MENUS_BEGIN_MARKER)
    end_idx = existing.index(NAV_MENUS_END_MARKER)
    if end_idx < begin_idx:
        raise ValueError(
            f"{rel} has markers out of order {NAV_MENUS_BEGIN_MARKER!r} ... {NAV_MENUS_END_MARKER!r}"
        )

    after_begin_marker = begin_idx + len(NAV_MENUS_BEGIN_MARKER)
    nl_idx = existing.find("\n", after_begin_marker)
    if nl_idx == -1 or nl_idx >= end_idx or existing[after_begin_marker:nl_idx].strip():
        raise ValueError(
            f"{rel} requires a newline immediately after {NAV_MENUS_BEGIN_MARKER!r}"
        )
    body_start = nl_idx + 1

    end_line_start = existing.rfind("\n", 0, end_idx) + 1
    if existing[end_line_start:end_idx].strip():
        raise ValueError(
            f"{rel} requires {NAV_MENUS_END_MARKER!r} to start its own line"
        )
    if end_line_start < body_start:
        raise ValueError(
            f"{rel} requires a newline before {NAV_MENUS_END_MARKER!r}"
        )

    return existing[:body_start] + rendered_nav + "\n" + existing[end_line_start:]


def _resolve_template_path(
    root: pathlib.Path,
    template: pathlib.Path | None,
    default_rel: pathlib.Path,
) -> pathlib.Path:
    if template is not None:
        return pathlib.Path(template)
    candidate = root / default_rel
    if candidate.is_file():
        return candidate
    return SITE_DIR / "templates" / default_rel.name


def build_lists(
    *,
    root: pathlib.Path = REPO_ROOT,
    interfaces_output: pathlib.Path | None = None,
    offerings_output: pathlib.Path | None = None,
    interfaces_template: pathlib.Path | None = None,
    offerings_template: pathlib.Path | None = None,
    index: pathlib.Path | None = None,
    check_index: bool = False,
    check_only: bool = False,
) -> tuple[pathlib.Path, pathlib.Path, list[str]]:
    """Build Interfaces and Offerings pages and update or verify site/index.html nav menus.

    Returns (interfaces_output_path, offerings_output_path, drift_issues).
    """
    root_path = pathlib.Path(root)
    iface_out = (
        pathlib.Path(interfaces_output)
        if interfaces_output is not None
        else root_path / DEFAULT_INTERFACES_OUTPUT_REL
    )
    off_out = (
        pathlib.Path(offerings_output)
        if offerings_output is not None
        else root_path / DEFAULT_OFFERINGS_OUTPUT_REL
    )
    iface_tpl_path = _resolve_template_path(
        root_path, interfaces_template, DEFAULT_INTERFACES_TEMPLATE_REL
    )
    off_tpl_path = _resolve_template_path(
        root_path, offerings_template, DEFAULT_OFFERINGS_TEMPLATE_REL
    )

    interfaces_data = load_interfaces(root_path)
    offerings_data = load_offerings(root_path)
    example_menu = load_example_menu(root_path)

    rendered_interfaces = render_interfaces_page(
        iface_tpl_path.read_text(encoding="utf-8"),
        interfaces_data,
        offerings_data["entries"],
        example_menu,
    )
    rendered_offerings = render_offerings_page(
        off_tpl_path.read_text(encoding="utf-8"),
        offerings_data,
        interfaces_data["entries"],
        example_menu,
    )
    home_nav = render_nav_menus(
        interfaces_data["entries"],
        offerings_data["entries"],
        example_menu,
        page="home",
    )

    if not check_only:
        iface_out.parent.mkdir(parents=True, exist_ok=True)
        iface_out.write_text(rendered_interfaces, encoding="utf-8", newline="\n")
        off_out.parent.mkdir(parents=True, exist_ok=True)
        off_out.write_text(rendered_offerings, encoding="utf-8", newline="\n")
        contact_tpl = _resolve_template_path(root_path, None, DEFAULT_CONTACT_TEMPLATE_REL)
        if contact_tpl.is_file():
            contact_out = root_path / DEFAULT_CONTACT_OUTPUT_REL
            contact_out.parent.mkdir(parents=True, exist_ok=True)
            contact_out.write_text(
                render_contact_page(
                    contact_tpl.read_text(encoding="utf-8"),
                    interfaces_data["entries"],
                    offerings_data["entries"],
                    example_menu,
                ),
                encoding="utf-8",
                newline="\n",
            )

    index_explicit = index is not None
    index_path = pathlib.Path(index) if index is not None else root_path / DEFAULT_INDEX_REL
    index_rel = (
        index_path.relative_to(root_path).as_posix()
        if index_path.is_relative_to(root_path)
        else str(index_path)
    )

    issues: list[str] = []
    must_check = check_index or check_only
    if must_check:
        if not index_path.is_file():
            issues.append(f"{index_rel}: file is missing")
        else:
            existing = index_path.read_text(encoding="utf-8")
            try:
                expected = replace_index_nav_block(existing, home_nav, rel=index_rel)
            except ValueError as exc:
                issues.append(str(exc))
            else:
                if existing != expected:
                    issues.append(
                        f"{index_rel}: CALIPER_NAV_MENUS block drifted from registry/names.toml, registry/offerings.toml and registry/demos.toml"
                    )
    elif index_explicit or index_path.is_file():
        if not index_path.is_file():
            raise FileNotFoundError(f"missing index file: {index_path}")
        existing = index_path.read_text(encoding="utf-8")
        updated = replace_index_nav_block(existing, home_nav, rel=index_rel)
        if updated != existing:
            index_path.write_text(updated, encoding="utf-8", newline="\n")

    return iface_out, off_out, issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the static Interfaces and Offerings pages and sync or check the "
            "header nav menus in site/index.html."
        )
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root containing registry/names.toml and registry/offerings.toml.",
    )
    parser.add_argument(
        "--interfaces-output",
        type=pathlib.Path,
        default=None,
        help="Output HTML path for Interfaces (defaults to <root>/site/interfaces/index.html).",
    )
    parser.add_argument(
        "--offerings-output",
        type=pathlib.Path,
        default=None,
        help="Output HTML path for Offerings (defaults to <root>/site/offerings/index.html).",
    )
    parser.add_argument(
        "--interfaces-template",
        type=pathlib.Path,
        default=None,
        help="Optional HTML template override for Interfaces.",
    )
    parser.add_argument(
        "--offerings-template",
        type=pathlib.Path,
        default=None,
        help="Optional HTML template override for Offerings.",
    )
    parser.add_argument(
        "--index",
        type=pathlib.Path,
        default=None,
        help="Optional path to site/index.html (defaults to <root>/site/index.html).",
    )
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument(
        "--check-index",
        action="store_true",
        help="Build Interfaces and Offerings pages and fail if site/index.html nav menus drifted.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Validate registries, templates, and site/index.html nav menus without writing files.",
    )
    args = parser.parse_args(argv)
    _, _, issues = build_lists(
        root=args.root,
        interfaces_output=args.interfaces_output,
        offerings_output=args.offerings_output,
        interfaces_template=args.interfaces_template,
        offerings_template=args.offerings_template,
        index=args.index,
        check_index=args.check_index,
        check_only=args.check,
    )
    if issues:
        for issue in issues:
            print(f"build_lists: {issue}", file=sys.stderr)
        print(
            "Run `python3 site/build_lists.py` to update the nav menus in site/index.html.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
