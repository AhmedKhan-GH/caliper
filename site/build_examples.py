#!/usr/bin/env python3
"""Generate site/examples/index.html from registry/examples.toml and the built-in demos in registry/demos.toml."""

from __future__ import annotations

import argparse
import html
import pathlib
import shutil
import sys
import tomllib
from typing import Any

SITE_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SITE_DIR.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(SITE_DIR) not in sys.path:
    sys.path.insert(0, str(SITE_DIR))

from build_lists import NAV_MENUS_PLACEHOLDER, load_example_menu, render_nav_menus
from registry_demos import DEMOS_TOML_REL, validate_demos
from registry_examples import load_examples
from registry_offerings import load_interfaces, load_offerings

CARDS_PLACEHOLDER = "<!-- EXAMPLES_CARDS -->"
DEFAULT_TEMPLATE_REL = pathlib.Path("site") / "templates" / "examples.html"
DEFAULT_OUTPUT_REL = pathlib.Path("site") / "examples" / "index.html"

GITHUB_ICON_SVG = (
    '<svg class="gh" viewBox="0 0 16 16" aria-hidden="true">'
    '<path fill="currentColor" d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 '
    "7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 "
    "1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 "
    "0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2"
    "-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 "
    "3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83"
    "-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 "
    '.67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z"/>'
    "</svg>"
)


def _esc(value: str) -> str:
    return html.escape(value, quote=True)


def resolve_poster(
    root: pathlib.Path,
    output_dir: pathlib.Path,
    slug: str,
    poster_rel: str,
) -> str:
    """Resolve an entry poster path relative to the generated examples page."""
    if poster_rel.startswith("site/"):
        return "../" + poster_rel.removeprefix("site/")

    src = root / poster_rel
    media_dir = output_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    dest_name = f"{slug}{src.suffix}"
    shutil.copy2(src, media_dir / dest_name)
    return f"media/{dest_name}"


def render_card(
    entry: dict[str, Any],
    *,
    index: int,
    poster_src: str,
) -> str:
    """Render one example card as HTML."""
    slug = entry["slug"]
    title = entry["title"]
    entry_id = entry["id"]
    question = entry["question"]
    summary = entry["summary"]
    commit = entry["commit"]
    short_sha = commit[:7]
    docs_href = f"../docs/examples/{slug}/"
    repo_href = f"{entry['repository']}/tree/{commit}"
    loading = "eager" if index == 1 else "lazy"
    alt_text = f"{title} window screenshot"

    req_items = "\n".join(
        f"                <li>{_esc(req)}</li>" for req in entry["requirements"]
    )

    return "\n".join(
        [
            f'        <article class="example-card" id="example-{_esc(slug)}">',
            '          <div class="card-stage">',
            f'            <a class="card-media" href="{_esc(docs_href)}">',
            (
                f'              <img src="{_esc(poster_src)}" alt="{_esc(alt_text)}" '
                f'loading="{loading}" decoding="async">'
            ),
            "            </a>",
            "          </div>",
            '          <div class="card-body">',
            '            <div class="card-main">',
            '              <div class="card-meta">',
            f'                <span class="card-index">{index:02d}</span>',
            '                <span class="card-sep" aria-hidden="true">·</span>',
            f'                <code class="card-id">{_esc(entry_id)}</code>',
            (
                f'                <span class="card-badge" '
                f'title="Pinned commit {_esc(commit)}">{_esc(short_sha)}</span>'
            ),
            "              </div>",
            f'              <h2><a href="{_esc(docs_href)}">{_esc(title)}</a></h2>',
            f'              <p class="card-question">{_esc(question)}</p>',
            f'              <p class="card-summary">{_esc(summary)}</p>',
            '              <div class="card-actions">',
            f'                <a class="btn btn-ghost" href="{_esc(docs_href)}">Documentation</a>',
            (
                f'                <a class="btn btn-ghost gh-btn" href="{_esc(repo_href)}">'
                f"{GITHUB_ICON_SVG}Repository</a>"
            ),
            "              </div>",
            "            </div>",
            '            <div class="card-aside">',
            "              <h3>Requirements</h3>",
            '              <ul class="card-reqs">',
            req_items,
            "              </ul>",
            "            </div>",
            "          </div>",
            "        </article>",
        ]
    )


def load_builtin_demos(root: pathlib.Path) -> list[dict[str, Any]]:
    """Return the active built-in demos in registry/demos.toml that name a site_poster, in registry order."""
    path = pathlib.Path(root) / DEMOS_TOML_REL
    if not path.is_file():
        return []
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    validate_demos(data)
    return [
        entry
        for entry in data["entries"].values()
        if entry["status"] == "active" and entry["kind"] == "built in" and entry.get("site_poster")
    ]


def _approximate_size(num_bytes: int) -> str:
    if num_bytes >= 1_000_000_000:
        return f"{num_bytes / 1_000_000_000:.1f} GB"
    return f"{round(num_bytes / 1_000_000)} MB"


MNIST_SHOTS: tuple[dict[str, str], ...] = (
    {
        "instrument": "Class Separation",
        "caption": "Class 2 axis drag.",
        "alt": (
            "Class Separation in Caliper App at step 400 of MNIST training, caught mid-rotation "
            "of the Grand Tour while dragging the Class 2 axis handle with Digit 259\u2019s step "
            "trail enabled beside the Test Digit Inspector, confusion matrix, and batch accuracy curve."
        ),
    },
    {
        "poster": "site/assets/examples/mnist-stroke-evidence.jpg",
        "instrument": "Stroke Evidence",
        "caption": "Digit 7 mid-draw.",
        "alt": (
            "Stroke Evidence in Caliper App at step 400 of MNIST training, caught mid-draw on a "
            "partial stroke of digit 7 with the brush ring at the pen tip, live 95.2 percent "
            "prediction, layer activation maps, and 23-by-23 occlusion evidence."
        ),
    },
    {
        "poster": "site/assets/examples/mnist-decision-boundary.jpg",
        "instrument": "Decision Boundary",
        "caption": "4 \u2192 9 at \u03b1* = 0.54.",
        "alt": (
            "Decision Boundary in Caliper App at step 400 of MNIST training, with the blend slider "
            "held at 0.5487 near the 0.5385 flip point where the prediction crosses from digit 4 "
            "to digit 9."
        ),
    },
    {
        "poster": "site/assets/examples/mnist-spatial-robustness.jpg",
        "instrument": "Spatial Robustness",
        "caption": "+22\u00b0, +1.5 px.",
        "alt": (
            "Spatial Robustness in Caliper App at step 400 of MNIST training, with the rotation "
            "ring handle dragged to +22 degrees and a +1.5 pixel horizontal shift selected on "
            "the cross-entropy loss landscape."
        ),
    },
    {
        "poster": "site/assets/examples/mnist-digit-occlusion.jpg",
        "instrument": "Digit Occlusion",
        "caption": "6 px cover on 7.",
        "alt": (
            "Digit Occlusion in Caliper App at step 400 of MNIST training, with a 6-pixel grey "
            "cover dragged onto the upper corner of digit 7 beside the 529-position "
            "correct-class probability map."
        ),
    },
)


def render_builtin_card(demo: dict[str, Any], *, index: int) -> str:
    """Render one card for a demo that ships with Caliper App, after the layout of render_card."""
    demo_id = str(demo["id"])
    title = str(demo["title"])
    docs_href = f"../docs/examples/{demo_id}/"
    poster_src = "../" + str(demo["site_poster"]).removeprefix("site/")
    loading = "eager" if index == 1 else "lazy"
    reqs = [f"Bundled with Caliper App in {demo['bundled_path']}"]
    reqs += [f"Caliper Py feature: {feature}" for feature in demo.get("python_features", [])]
    reqs += [
        f"Download: {dl['title']}, about {_approximate_size(int(dl['approximate_bytes']))} ({dl['license']})"
        for dl in demo.get("downloads", [])
    ]
    req_items = "\n".join(f"                <li>{_esc(req)}</li>" for req in reqs)
    if demo_id == "mnist":
        card_class = "example-card example-card-wide"
        shot_lines = [
            f'            <a class="card-shots" href="{_esc(docs_href)}" '
            f'aria-label="{_esc(title)} documentation">'
        ]
        for shot_idx, shot in enumerate(MNIST_SHOTS):
            shot_src = poster_src if shot_idx == 0 else "../" + shot["poster"].removeprefix("site/")
            shot_loading = loading if shot_idx == 0 else "lazy"
            shot_lines.extend(
                [
                    '              <figure class="card-shot">',
                    (
                        f'                <img src="{_esc(shot_src)}" width="1600" height="1000" '
                        f'alt="{_esc(shot["alt"])}" loading="{shot_loading}" decoding="async">'
                    ),
                    (
                        f'                <figcaption class="card-cap"><b>{_esc(shot["instrument"])}</b>'
                        f" \u00b7 {_esc(shot['caption'])}</figcaption>"
                    ),
                    "              </figure>",
                ]
            )
        shot_lines.append("            </a>")
        stage_inner = "\n".join(shot_lines)
    else:
        card_class = "example-card"
        stage_inner = "\n".join(
            [
                f'            <a class="card-media" href="{_esc(docs_href)}">',
                (
                    f'              <img src="{_esc(poster_src)}" alt="{_esc(title)} window screenshot" '
                    f'loading="{loading}" decoding="async">'
                ),
                "            </a>",
            ]
        )
    return "\n".join(
        [
            f'        <article class="{card_class}" id="example-{_esc(demo_id)}">',
            '          <div class="card-stage">',
            stage_inner,
            "          </div>",
            '          <div class="card-body">',
            '            <div class="card-main">',
            '              <div class="card-meta">',
            f'                <span class="card-index">{index:02d}</span>',
            '                <span class="card-sep" aria-hidden="true">·</span>',
            f'                <code class="card-id">{_esc(demo_id)}</code>',
            '                <span class="card-badge">Built in</span>',
            "              </div>",
            f'              <h2><a href="{_esc(docs_href)}">{_esc(title)}</a></h2>',
            f'              <p class="card-summary">{_esc(str(demo["summary"]))}</p>',
            '              <div class="card-actions">',
            f'                <a class="btn btn-ghost" href="{_esc(docs_href)}">Documentation</a>',
            "              </div>",
            "            </div>",
            '            <div class="card-aside">',
            "              <h3>Requirements</h3>",
            '              <ul class="card-reqs">',
            req_items,
            "              </ul>",
            "            </div>",
            "          </div>",
            "        </article>",
        ]
    )


def _resolve_nav_root(root: pathlib.Path) -> pathlib.Path:
    if (root / "registry" / "names.toml").is_file() and (
        root / "registry" / "offerings.toml"
    ).is_file():
        return root
    return REPO_ROOT


def render_examples_page(
    template_html: str,
    entries: list[dict[str, Any]],
    *,
    root: pathlib.Path,
    output_dir: pathlib.Path,
    nav_menus_html: str | None = None,
    builtin_demos: list[dict[str, Any]] | None = None,
) -> str:
    """Render the complete examples gallery HTML document: built-in demos first, then external examples."""
    if CARDS_PLACEHOLDER not in template_html:
        raise ValueError(f"template is missing placeholder {CARDS_PLACEHOLDER!r}")

    builtin_demos = builtin_demos or []
    builtin_cards = [render_builtin_card(demo, index=idx) for idx, demo in enumerate(builtin_demos, start=1)]
    if entries or builtin_cards:
        rendered_cards = "\n".join(builtin_cards + [
            render_card(
                entry,
                index=idx,
                poster_src=resolve_poster(
                    root,
                    output_dir,
                    entry["slug"],
                    entry["media"]["poster"],
                ),
            )
            for idx, entry in enumerate(entries, start=len(builtin_cards) + 1)
        ])
    else:
        rendered_cards = (
            '        <p class="empty-note">No active examples appear in the registry.</p>'
        )

    rendered = template_html.replace(CARDS_PLACEHOLDER, rendered_cards, 1)
    if NAV_MENUS_PLACEHOLDER in rendered:
        if nav_menus_html is None:
            nav_root = _resolve_nav_root(root)
            interfaces = load_interfaces(nav_root)["entries"]
            offerings = load_offerings(nav_root)["entries"]
            example_menu = load_example_menu(nav_root)
            nav_menus_html = render_nav_menus(interfaces, offerings, example_menu, page="examples")
        rendered = rendered.replace(NAV_MENUS_PLACEHOLDER, nav_menus_html, 1)
    return rendered


def _resolve_template_path(
    root: pathlib.Path,
    template: pathlib.Path | None,
) -> pathlib.Path:
    if template is not None:
        return template
    candidate = root / DEFAULT_TEMPLATE_REL
    if candidate.is_file():
        return candidate
    return SITE_DIR / "templates" / "examples.html"


def build_examples(
    *,
    root: pathlib.Path = REPO_ROOT,
    output: pathlib.Path | None = None,
    template: pathlib.Path | None = None,
) -> pathlib.Path:
    """Load registry/examples.toml and write the generated HTML page."""
    root_path = pathlib.Path(root)
    output_path = pathlib.Path(output) if output is not None else root_path / DEFAULT_OUTPUT_REL
    template_path = _resolve_template_path(root_path, template)

    entries = load_examples(root_path)
    template_html = template_path.read_text(encoding="utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = render_examples_page(
        template_html,
        entries,
        root=root_path,
        output_dir=output_path.parent,
        builtin_demos=load_builtin_demos(root_path),
    )
    output_path.write_text(rendered, encoding="utf-8", newline="\n")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the static Examples page from registry/examples.toml."
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root containing registry/examples.toml.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Output HTML path (defaults to <root>/site/examples/index.html).",
    )
    parser.add_argument(
        "--template",
        type=pathlib.Path,
        default=None,
        help="Optional HTML template override path.",
    )
    args = parser.parse_args(argv)
    build_examples(root=args.root, output=args.output, template=args.template)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
