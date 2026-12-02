"""Unit tests for site/build_lists.py, site/build_examples.py nav menus, and list templates."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import subprocess
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import registry_offerings

ALLOWED_ORG_TOKEN = "AhmedKhan-GH"
OWNER_PREFIX = ALLOWED_ORG_TOKEN[:5]
EMAIL_SCHEME_RE = re.compile(r"mail" + r"to:", re.IGNORECASE)
EMAIL_ADDR_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _load_site_module(name: str, filename: str):
    script_path = REPO_ROOT / "site" / filename
    spec = importlib.util.spec_from_file_location(name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load module spec from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_lists_mod = _load_site_module("site_build_lists", "build_lists.py")
build_examples_mod = _load_site_module("site_build_examples_lists", "build_examples.py")


class _NavAndRowParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.nav_groups: list[dict[str, Any]] = []
        self.rows: list[str] = []
        self.links: list[str] = []
        self._current_group: dict[str, Any] | None = None
        self._current_link: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "nav-group":
            self._current_group = {"attrs": attr_map, "links": []}
            self.nav_groups.append(self._current_group)
        elif tag == "a":
            href = attr_map.get("href")
            if href is not None:
                self.links.append(href)
            if self._current_group is not None:
                self._current_link = {"attrs": attr_map, "text": ""}
                self._current_group["links"].append(self._current_link)
        elif tag == "div" and attr_map.get("class") == "entry-row" and attr_map.get("id"):
            self.rows.append(attr_map["id"])

    def handle_data(self, data: str) -> None:
        if self._current_link is not None:
            self._current_link["text"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._current_link = None
        elif tag == "nav-group":
            self._current_group = None


MINIMAL_INTERFACES_TEMPLATE = """\
<!doctype html>
<html>
<body>
<sternbild-product-header>
<!-- CALIPER_NAV_MENUS -->
</sternbild-product-header>
<p class="lede"><!-- INTERFACES_INTRO --></p>
<div class="entry-list">
<!-- INTERFACES_ROWS -->
</div>
</body>
</html>
"""

MINIMAL_OFFERINGS_TEMPLATE = """\
<!doctype html>
<html>
<body>
<sternbild-product-header>
<!-- CALIPER_NAV_MENUS -->
</sternbild-product-header>
<p class="lede"><!-- OFFERINGS_INTRO --></p>
<div class="entry-list">
<!-- OFFERINGS_ROWS -->
</div>
</body>
</html>
"""

MINIMAL_INDEX_HTML = """\
<!doctype html>
<html>
<body>
<sternbild-product-header>
  <!-- BEGIN CALIPER_NAV_MENUS -->
  <!-- END CALIPER_NAV_MENUS -->
  <a href="docs/">Docs</a>
</sternbild-product-header>
<main>Keep untouched</main>
</body>
</html>
"""

SYNTHETIC_DEMOS_TOML = """\
schema_version = 1

[entries.digits]
id = "digits"
title = "Digits & <Tour>"
kind = "built in"
summary = "Built-in digit demo."
menu_summary = "Digit training"
source = "Synthetic test entry."
status = "active"
bundled_path = "examples/digits"
license = "Apache-2.0"
python_features = ["examples"]
downloads = []

[entries.remote]
id = "remote"
title = "Remote"
kind = "external"
summary = "External demo without an Examples card."
menu_summary = "Remote demo"
source = "Synthetic test entry."
status = "active"
repository = "https://github.com/example/remote"
commit = "0123456789abcdef0123456789abcdef01234567"
caliper_min = "0.6.0"
python_version = "3.12"
install_args = ["-e", "."]
license = "Apache-2.0"
python_features = []
downloads = []
"""

SYNTHETIC_NAMES_TOML = """\
schema_version = 1

[interfaces]
intro = 'Intro with <tags> & `caliper`.'

[products.app]
title = 'Caliper <App> & "Desktop"'
code_names = ["caliper"]
summary = "Desktop app."
source = "CMakeLists.txt."
status = "active"
site_order = 1
site_id = "caliper-app"
site_summary = 'Run `caliper <cmd>` & inspect "live" views.'
menu_summary = 'Desktop <app> & "runs"'
site_doc = "docs/introduction/installation.md"
copies = []

[products.cpp]
title = "Caliper C++"
code_names = ["caliper/embed.h"]
summary = "C++ library."
source = "include/caliper/embed.h."
status = "active"
site_order = 2
site_summary = "Stream from C++ programs."
menu_summary = "Stream in C++ and C"
site_doc = "docs/embed/index.md"
site_status = "In progress"
copies = []

[kinds.dot_hierarchy]
title = "Dot Hierarchy"
separator = "."
pattern = '^[a-z]+\\.[a-z]+$'
examples = ["app.info"]
summary = "Dot separated."
source = "Test."
status = "active"
copies = []

[fixed.id_prefix]
category = "prefix"
value = "ai.caliperapp."
summary = "Prefix."
source = "Test."
status = "active"
copies = [{ file = "src/id.h", pattern = 'kId = "(?P<value>[^"]+)"' }]

[retired.applet]
term = "applet"
retired_on = "2026-11-28"
case_sensitive = false
allowed_paths = []
summary = "Old term."
source = "Test."
status = "retired"
replaced_by = "instrument"
copies = []
"""

SYNTHETIC_OFFERINGS_TOML = """\
schema_version = 1

intro = "Offerings intro with & ampersand."

[entries.local]
id = "caliper-local"
order = 1
title = "Caliper Local"
summary = "Runs on your own machine."
menu_summary = "On your own machine"
status = "available"
doc = "docs/introduction/installation.md"

[entries.compute]
id = "caliper-compute"
order = 2
title = "Caliper Compute"
summary = "Hosted GPUs with `caliper` & <compute>."
menu_summary = "Sessions on Sternbild's GPUs"
status = "planned"

[entries.retired_one]
id = "caliper-old"
title = "Caliper Old"
summary = "Should never appear."
menu_summary = "Hidden"
status = "retired"
replaced_by = "compute"
"""


class SiteListsGeneratorTest(unittest.TestCase):
    def _assert_clean_public_text(self, content: str, label: str) -> None:
        scrubbed = content.replace(ALLOWED_ORG_TOKEN, "")
        self.assertNotIn(
            OWNER_PREFIX.lower(),
            scrubbed.lower(),
            f"{label} contains disallowed owner name outside exact {ALLOWED_ORG_TOKEN}",
        )
        self.assertIsNone(
            EMAIL_SCHEME_RE.search(content),
            f"{label} must not contain email links",
        )
        self.assertIsNone(
            EMAIL_ADDR_RE.search(content),
            f"{label} must not contain email addresses",
        )
        self.assertNotIn("\u00a9", content, f"{label} must not contain personal copyright line")

    def _stage_synthetic_repo(self, root: Path) -> None:
        (root / "registry").mkdir(parents=True, exist_ok=True)
        (root / "docs" / "introduction").mkdir(parents=True, exist_ok=True)
        (root / "docs" / "embed").mkdir(parents=True, exist_ok=True)
        (root / "site" / "templates").mkdir(parents=True, exist_ok=True)

        (root / "registry" / "names.toml").write_text(
            SYNTHETIC_NAMES_TOML, encoding="utf-8", newline="\n"
        )
        (root / "registry" / "offerings.toml").write_text(
            SYNTHETIC_OFFERINGS_TOML, encoding="utf-8", newline="\n"
        )
        (root / "registry" / "demos.toml").write_text(
            SYNTHETIC_DEMOS_TOML, encoding="utf-8", newline="\n"
        )
        (root / "docs" / "examples").mkdir(parents=True, exist_ok=True)
        (root / "docs" / "examples" / "digits.md").write_text(
            "# Digits\n", encoding="utf-8", newline="\n"
        )
        (root / "docs" / "introduction" / "installation.md").write_text(
            "# Installation\n", encoding="utf-8", newline="\n"
        )
        (root / "docs" / "embed" / "index.md").write_text(
            "# Caliper C++\n", encoding="utf-8", newline="\n"
        )
        (root / "site" / "templates" / "interfaces.html").write_text(
            MINIMAL_INTERFACES_TEMPLATE, encoding="utf-8", newline="\n"
        )
        (root / "site" / "templates" / "offerings.html").write_text(
            MINIMAL_OFFERINGS_TEMPLATE, encoding="utf-8", newline="\n"
        )
        (root / "site" / "index.html").write_text(
            MINIMAL_INDEX_HTML, encoding="utf-8", newline="\n"
        )

    def test_doc_path_to_url(self) -> None:
        cases = (
            ("docs/index.md", "../docs/"),
            ("docs/python/index.md", "../docs/python/"),
            ("docs/embed/index.md", "../docs/embed/"),
            ("docs/web/index.md", "../docs/web/"),
            ("docs/introduction/installation.md", "../docs/introduction/installation/"),
            ("docs/reference/wire-protocol.md", "../docs/reference/wire-protocol/"),
            ("docs/contents.md", "../docs/contents/"),
        )
        for doc_rel, expected in cases:
            with self.subTest(doc_rel=doc_rel):
                self.assertEqual(build_lists_mod.doc_path_to_url(doc_rel), expected)

        self.assertEqual(
            build_lists_mod.doc_path_to_url("docs/python/index.md", docs_prefix="docs/"),
            "docs/python/",
        )
        for bad in ("README.md", "docs/index.html", "index.md"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_lists_mod.doc_path_to_url(bad)

    def test_interface_groups_must_list_each_interface_once_in_order(self) -> None:
        import tomllib

        data = tomllib.loads((REPO_ROOT / "registry" / "names.toml").read_text(encoding="utf-8"))
        registry_offerings.validate_names_interfaces(data)
        groups = data["interfaces"]["groups"]
        first, rest = groups[0]["products"], groups[1:]
        for label, bad in (
            ("missing", [{"title": "Apps", "products": first[1:]}, *rest]),
            ("reordered", [{"title": "Apps", "products": first[::-1]}, *rest]),
            ("repeated", [{"title": "Apps", "products": [*first, first[0]]}, *rest]),
            ("untitled", [{"products": first}, *rest]),
        ):
            data["interfaces"]["groups"] = bad
            with self.subTest(label), self.assertRaises(ValueError):
                registry_offerings.validate_names_interfaces(data)

    def test_format_inline_code_and_escaping(self) -> None:
        self.assertEqual(
            build_lists_mod.format_inline_code("The `caliper` command-line commands."),
            "The <code>caliper</code> command-line commands.",
        )
        self.assertEqual(
            build_lists_mod.format_inline_code('Use `<caliper-view>` & `a < b` with <script> & "q".'),
            "Use <code>&lt;caliper-view&gt;</code> &amp; <code>a &lt; b</code> with &lt;script&gt; &amp; &quot;q&quot;.",
        )
        self.assertEqual(
            build_lists_mod.format_inline_code("A lone ` backtick stays escaped <x>."),
            "A lone ` backtick stays escaped &lt;x&gt;.",
        )

    def test_render_nav_menus_prefixes_and_aria_current_across_all_pages(self) -> None:
        interfaces = [
            {
                "id": "caliper-app",
                "title": "Caliper App",
                "menu_summary": "Desktop app",
                "status_label": "",
            },
            {
                "id": "caliper-cpp",
                "title": "Caliper C++",
                "menu_summary": "C++ and C",
                "status_label": "In progress",
            },
        ]
        offerings = [
            {
                "id": "caliper-local",
                "title": "Caliper Local",
                "menu_summary": "Own machine",
                "status_label": "",
            },
            {
                "id": "caliper-compute",
                "title": "Caliper Compute",
                "menu_summary": "Hosted GPUs",
                "status_label": "Planned",
            },
        ]

        examples = [
            {"id": "mnist", "title": "MNIST", "menu_summary": "Digits",
             "target_kind": "docs", "target": "examples/mnist/"},
            {"id": "circuit-trace", "title": "Circuit Trace", "menu_summary": "Gemma",
             "target_kind": "card", "target": "example-circuit-trace"},
            {"id": "remote", "title": "Remote", "menu_summary": "Elsewhere",
             "target_kind": "external", "target": "https://github.com/example/remote"},
        ]
        expected_examples = {
            "home": (["docs/examples/mnist/", "examples/#example-circuit-trace"], "examples/", None),
            "interfaces": (["../docs/examples/mnist/", "../examples/#example-circuit-trace"], "../examples/", None),
            "offerings": (["../docs/examples/mnist/", "../examples/#example-circuit-trace"], "../examples/", None),
            "examples": (["../docs/examples/mnist/", "#example-circuit-trace"], "./", "page"),
        }

        expected_by_page = {
            "home": ("interfaces/#", "interfaces/", None, "offerings/#", "offerings/", None),
            "interfaces": ("#", "./", "page", "../offerings/#", "../offerings/", None),
            "offerings": ("../interfaces/#", "../interfaces/", None, "#", "./", "page"),
            "examples": (
                "../interfaces/#",
                "../interfaces/",
                None,
                "../offerings/#",
                "../offerings/",
                None,
            ),
        }

        for page, (i_pref, i_all, i_cur, o_pref, o_all, o_cur) in expected_by_page.items():
            with self.subTest(page=page):
                rendered = build_lists_mod.render_nav_menus(interfaces, offerings, examples, page=page)
                parser = _NavAndRowParser()
                parser.feed(rendered)
                self.assertEqual(len(parser.nav_groups), 3)

                ig, og, eg = parser.nav_groups
                e_links, e_all, e_cur = expected_examples[page]
                self.assertEqual(eg["attrs"].get("label"), "Examples")
                self.assertEqual(eg["attrs"].get("aria-current"), e_cur)
                self.assertEqual(
                    [lnk["attrs"]["href"] for lnk in eg["links"]],
                    [*e_links, "https://github.com/example/remote", e_all],
                )
                self.assertEqual(eg["links"][0]["attrs"].get("data-summary"), "Digits")
                self.assertEqual(eg["links"][3]["text"], "All examples →")
                self.assertEqual(ig["attrs"].get("label"), "Interfaces")
                self.assertEqual(ig["attrs"].get("columns"), "2")
                self.assertEqual(ig["attrs"].get("aria-current"), i_cur)
                self.assertEqual(
                    [lnk["attrs"]["href"] for lnk in ig["links"]],
                    [f"{i_pref}caliper-app", f"{i_pref}caliper-cpp", i_all],
                )
                self.assertNotIn("data-status", ig["links"][0]["attrs"])
                self.assertEqual(ig["links"][1]["attrs"].get("data-status"), "In progress")
                self.assertIn("data-all", ig["links"][2]["attrs"])
                self.assertEqual(ig["links"][2]["text"], "All interfaces →")

                self.assertEqual(og["attrs"].get("label"), "Offerings")
                self.assertNotIn("columns", og["attrs"])
                self.assertEqual(og["attrs"].get("aria-current"), o_cur)
                self.assertEqual(
                    [lnk["attrs"]["href"] for lnk in og["links"]],
                    [f"{o_pref}caliper-local", f"{o_pref}caliper-compute", o_all],
                )
                self.assertNotIn("data-status", og["links"][0]["attrs"])
                self.assertEqual(og["links"][1]["attrs"].get("data-status"), "Planned")
                self.assertIn("data-all", og["links"][2]["attrs"])
                self.assertEqual(og["links"][2]["text"], "All offerings →")

        with self.assertRaises(ValueError):
            build_lists_mod.render_nav_menus(interfaces, offerings, examples, page="unknown")

    def test_render_entry_row_variants(self) -> None:
        # Both status and doc.
        both = build_lists_mod.render_entry_row(
            {
                "id": "caliper-cpp",
                "title": "Caliper C++",
                "summary": "Stream from C++.",
                "status_label": "In progress",
                "doc": "docs/embed/index.md",
            }
        )
        self.assertIn('<div class="entry-row" id="caliper-cpp">', both)
        self.assertIn('<span class="entry-status">In progress</span>', both)
        self.assertIn('<a class="entry-link" href="../docs/embed/">Docs →</a>', both)

        # Doc only, inline code in summary.
        doc_only = build_lists_mod.render_entry_row(
            {
                "id": "caliper-cli",
                "title": "Caliper CLI",
                "summary": "The `caliper` command-line commands.",
                "status_label": "",
                "doc": "docs/reference/cli.md",
            }
        )
        self.assertNotIn("entry-status", doc_only)
        self.assertIn('<p class="entry-summary">The <code>caliper</code> command-line commands.</p>', doc_only)
        self.assertIn('<a class="entry-link" href="../docs/reference/cli/">Docs →</a>', doc_only)

        # Status only.
        status_only = build_lists_mod.render_entry_row(
            {
                "id": "caliper-compute",
                "title": "Caliper Compute",
                "summary": "Hosted GPUs.",
                "status_label": "Planned",
                "doc": "",
            }
        )
        self.assertIn('<span class="entry-status">Planned</span>', status_only)
        self.assertNotIn("entry-link", status_only)

        # Neither status nor doc -> empty entry-meta element.
        neither = build_lists_mod.render_entry_row(
            {
                "id": "caliper-bare",
                "title": "Caliper Bare",
                "summary": "Plain row.",
                "status_label": "",
                "doc": "",
            }
        )
        self.assertIn('<div class="entry-meta"></div>', neither)

        # Install command and platform facts render escaped command bar and facts list.
        with_install = build_lists_mod.render_entry_row(
            {
                "id": "caliper-local",
                "title": "Caliper Local",
                "summary": "Runs locally.",
                "status_label": "",
                "doc": "docs/introduction/installation.md",
                "install_command": "curl -fsSL https://example.com/install.sh?a=1&b=2 | sh",
                "facts": ["Apple Silicon", "Uses `caliper` CLI"],
            }
        )
        self.assertIn(
            '<div class="entry-cmd"><code>curl -fsSL https://example.com/install.sh?a=1&amp;b=2 | sh</code>'
            '<button type="button" class="entry-copy" data-copy>Copy</button></div>',
            with_install,
        )
        self.assertIn('<ul class="entry-facts">', with_install)
        self.assertIn("<li>Apple Silicon</li>", with_install)
        self.assertIn("<li>Uses <code>caliper</code> CLI</li>", with_install)

    def test_synthetic_build_escaping_retired_skip_and_index_drift_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "repo"
            self._stage_synthetic_repo(root)

            # Before first sync, --check and --check-index report drift without modifying site/index.html.
            original_index = (root / "site" / "index.html").read_text(encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = build_lists_mod.main(["--root", str(root), "--check"])
            self.assertEqual(rc, 1)
            self.assertIn("drifted", stderr.getvalue())
            self.assertFalse((root / "site" / "interfaces" / "index.html").exists())
            self.assertFalse((root / "site" / "offerings" / "index.html").exists())
            self.assertEqual((root / "site" / "index.html").read_text(encoding="utf-8"), original_index)

            # Default mode generates pages and updates site/index.html bounded block cleanly.
            rc = build_lists_mod.main(["--root", str(root)])
            self.assertEqual(rc, 0)

            iface_html = (root / "site" / "interfaces" / "index.html").read_text(encoding="utf-8")
            off_html = (root / "site" / "offerings" / "index.html").read_text(encoding="utf-8")
            index_html = (root / "site" / "index.html").read_text(encoding="utf-8")

            self.assertIn("Intro with &lt;tags&gt; &amp; <code>caliper</code>.", iface_html)
            self.assertIn("Caliper &lt;App&gt; &amp; &quot;Desktop&quot;", iface_html)
            self.assertIn(
                "Run <code>caliper &lt;cmd&gt;</code> &amp; inspect &quot;live&quot; views.",
                iface_html,
            )
            self.assertIn('data-summary="Desktop &lt;app&gt; &amp; &quot;runs&quot;"', iface_html)
            self.assertIn('<a class="entry-link" href="../docs/embed/">Docs →</a>', iface_html)
            self.assertIn('<span class="entry-status">In progress</span>', iface_html)

            self.assertIn("Offerings intro with &amp; ampersand.", off_html)
            self.assertIn("Hosted GPUs with <code>caliper</code> &amp; &lt;compute&gt;.", off_html)
            self.assertNotIn("Caliper Old", off_html)
            self.assertNotIn("caliper-old", off_html)
            self.assertNotIn("caliper-old", index_html)

            self.assertIn('<nav-group label="Examples">', index_html)
            self.assertIn('href="docs/examples/digits/"', index_html)
            self.assertIn("Digits &amp; &lt;Tour&gt;", index_html)
            self.assertIn('href="https://github.com/example/remote"', index_html)

            # Surrounding index.html content stays untouched.
            self.assertIn("<main>Keep untouched</main>", index_html)
            self.assertIn('<a href="docs/">Docs</a>', index_html)
            self.assertIn("<!-- BEGIN CALIPER_NAV_MENUS -->", index_html)
            self.assertIn("<!-- END CALIPER_NAV_MENUS -->", index_html)

            # Both --check-index and --check now pass with exit 0.
            self.assertEqual(build_lists_mod.main(["--root", str(root), "--check-index"]), 0)
            self.assertEqual(build_lists_mod.main(["--root", str(root), "--check"]), 0)

            # Tampering with site/index.html causes --check-index to exit 1 without rewriting index.html.
            tampered = index_html.replace("Caliper Compute", "Caliper Tampered")
            (root / "site" / "index.html").write_text(tampered, encoding="utf-8", newline="\n")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = build_lists_mod.main(["--root", str(root), "--check-index"])
            self.assertEqual(rc, 1)
            self.assertIn("drifted", stderr.getvalue())
            self.assertEqual((root / "site" / "index.html").read_text(encoding="utf-8"), tampered)

    def test_load_example_menu_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "repo"
            self._stage_synthetic_repo(root)
            (root / "docs" / "examples" / "digits.md").unlink()
            with self.assertRaisesRegex(ValueError, "needs docs/examples/digits.md"):
                build_lists_mod.load_example_menu(root)

            self._stage_synthetic_repo(root)
            demos = root / "registry" / "demos.toml"
            demos.write_text(
                demos.read_text(encoding="utf-8").replace('menu_summary = "Remote demo"\n', ""),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "needs a menu_summary"):
                build_lists_mod.load_example_menu(root)

    def test_replace_index_nav_block_errors(self) -> None:
        begin = build_lists_mod.NAV_MENUS_BEGIN_MARKER
        end = build_lists_mod.NAV_MENUS_END_MARKER
        bad_inputs = (
            "no markers\n",
            f"{begin}\nonly begin\n",
            f"{begin}\n{begin}\n{end}\n",
            f"{begin}\n{end}\n{end}\n",
            f"{end}\n{begin}\n",
            f"{begin}{end}\n",
            f"{begin} trailing\n{end}\n",
            f"{begin}\nprefix {end}\n",
        )
        for text in bad_inputs:
            with self.subTest(text=text), self.assertRaises(ValueError):
                build_lists_mod.replace_index_nav_block(text, "  <nav-group></nav-group>")

    def test_missing_template_placeholders_raise_value_error(self) -> None:
        interfaces_data = {"intro": "Intro.", "entries": []}
        offerings_data = {"intro": "Intro.", "entries": []}
        for drop in (
            build_lists_mod.NAV_MENUS_PLACEHOLDER,
            build_lists_mod.INTERFACES_INTRO_PLACEHOLDER,
            build_lists_mod.INTERFACES_ROWS_PLACEHOLDER,
        ):
            with self.subTest(interfaces_missing=drop), self.assertRaises(ValueError):
                build_lists_mod.render_interfaces_page(
                    MINIMAL_INTERFACES_TEMPLATE.replace(drop, ""),
                    interfaces_data,
                    [],
                    [],
                )
        for drop in (
            build_lists_mod.NAV_MENUS_PLACEHOLDER,
            build_lists_mod.OFFERINGS_INTRO_PLACEHOLDER,
            build_lists_mod.OFFERINGS_ROWS_PLACEHOLDER,
        ):
            with self.subTest(offerings_missing=drop), self.assertRaises(ValueError):
                build_lists_mod.render_offerings_page(
                    MINIMAL_OFFERINGS_TEMPLATE.replace(drop, ""),
                    offerings_data,
                    [],
                    [],
                )

    def test_live_repo_build_url_casing_privacy_and_content(self) -> None:
        interfaces = registry_offerings.load_interfaces(REPO_ROOT)["entries"]
        offerings = registry_offerings.load_offerings(REPO_ROOT)["entries"]

        for tpl_rel in (
            "site/templates/interfaces.html",
            "site/templates/offerings.html",
            "site/templates/examples.html",
            "site/templates/contact.html",
        ):
            tpl_text = (REPO_ROOT / tpl_rel).read_text(encoding="utf-8")
            self._assert_clean_public_text(tpl_text, tpl_rel)
            self.assertIn(f"https://{ALLOWED_ORG_TOKEN}.github.io/organization/", tpl_text)
            self.assertIn(f"https://{ALLOWED_ORG_TOKEN}.github.io/caliper/docs/", tpl_text)

        with tempfile.TemporaryDirectory() as tmpdir:
            iface_out = Path(tmpdir) / "interfaces" / "index.html"
            off_out = Path(tmpdir) / "offerings" / "index.html"
            rc = build_lists_mod.main(
                [
                    "--root",
                    str(REPO_ROOT),
                    "--interfaces-output",
                    str(iface_out),
                    "--offerings-output",
                    str(off_out),
                    "--check-index",
                ]
            )
            self.assertEqual(rc, 0)

            iface_bytes = iface_out.read_bytes()
            off_bytes = off_out.read_bytes()
            self.assertNotIn(b"\r\n", iface_bytes)
            self.assertNotIn(b"\r\n", off_bytes)
            iface_html = iface_bytes.decode("utf-8")
            off_html = off_bytes.decode("utf-8")

        self._assert_clean_public_text(iface_html, "generated site/interfaces/index.html")
        self._assert_clean_public_text(off_html, "generated site/offerings/index.html")

        for placeholder in (
            build_lists_mod.NAV_MENUS_PLACEHOLDER,
            build_lists_mod.INTERFACES_INTRO_PLACEHOLDER,
            build_lists_mod.INTERFACES_ROWS_PLACEHOLDER,
            build_lists_mod.OFFERINGS_INTRO_PLACEHOLDER,
            build_lists_mod.OFFERINGS_ROWS_PLACEHOLDER,
        ):
            self.assertNotIn(placeholder, iface_html)
            self.assertNotIn(placeholder, off_html)

        iface_parser = _NavAndRowParser()
        iface_parser.feed(iface_html)
        self.assertEqual(iface_parser.rows, [item["id"] for item in interfaces])
        self.assertEqual(len(iface_parser.rows), 11)
        self.assertIn("../docs/reference/wire-protocol/", iface_parser.links)
        self.assertIn("../docs/cpp/", iface_parser.links)
        self.assertIn("../docs/reference/cli/", iface_parser.links)
        self.assertIn("The <code>caliper</code> command-line commands.", iface_html)
        self.assertIn("../docs/examples/mnist/", iface_parser.links)
        self.assertIn("../examples/#example-circuit-trace", iface_parser.links)
        self.assertIn("../examples/", iface_parser.links)
        self.assertNotIn('<span class="entry-status">', iface_html)
        # The interfaces sit in the registry's groups, each row under its group's heading.
        self.assertEqual(
            re.findall(r'<h2 class="group-name" id="[^"]+">([^<]+)</h2>', iface_html),
            ["Apps", "Libraries", "Agents and Tools", "Instrument SDK"],
        )
        self.assertIn('<p class="entry-code"><code>import caliper</code></p>', iface_html)

        off_parser = _NavAndRowParser()
        off_parser.feed(off_html)
        self.assertEqual(off_parser.rows, [item["id"] for item in offerings])
        self.assertEqual(len(off_parser.rows), 11)
        self.assertIn("../docs/introduction/installation/", off_parser.links)
        self.assertEqual(off_html.count('<span class="entry-status">Planned</span>'), 10)
        self.assertEqual(off_html.count("Docs →"), 1)
        self.assertIn(
            '<div class="entry-cmd"><code>curl -fsSL '
            "https://github.com/AhmedKhan-GH/caliper/releases/latest/download/install.sh | sh</code>"
            '<button type="button" class="entry-copy" data-copy>Copy</button></div>',
            off_html,
        )
        self.assertIn('<ul class="entry-facts">', off_html)
        self.assertIn("<li>Apple Silicon with macOS 14 Sonoma or later</li>", off_html)
        self.assertIn("<li>Apache 2.0 license</li>", off_html)

        contact_html = (REPO_ROOT / build_lists_mod.DEFAULT_CONTACT_OUTPUT_REL).read_text(encoding="utf-8")
        self._assert_clean_public_text(contact_html, "generated site/contact/index.html")
        self.assertNotIn(build_lists_mod.NAV_MENUS_PLACEHOLDER, contact_html)
        self.assertIn('href="../site.css?', contact_html)
        self.assertIn('src="../site.js?', contact_html)
        self.assertIn('property="og:title" content="Caliper Contact Sales"', contact_html)
        self.assertIn('href="./" data-style="outline" aria-current="page">Contact Sales</a>', contact_html)

    def test_build_examples_substitutes_nav_menus_from_synthetic_root_and_allows_absent_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "repo"
            self._stage_synthetic_repo(root)
            rendered = build_examples_mod.render_examples_page(
                "<header>\n<!-- CALIPER_NAV_MENUS -->\n</header>\n<div><!-- EXAMPLES_CARDS --></div>",
                [],
                root=root,
                output_dir=root / "site" / "examples",
            )
            self.assertNotIn(build_lists_mod.NAV_MENUS_PLACEHOLDER, rendered)
            self.assertIn('href="../interfaces/#caliper-app"', rendered)
            self.assertIn('href="../offerings/#caliper-compute"', rendered)
            self.assertEqual(rendered.count('aria-current="page"'), 1)
            self.assertIn('<nav-group label="Examples" aria-current="page">', rendered)
            self.assertIn('href="../docs/examples/digits/"', rendered)

            # Template without CALIPER_NAV_MENUS placeholder stays supported.
            minimal = build_examples_mod.render_examples_page(
                "<div><!-- EXAMPLES_CARDS --></div>",
                [],
                root=root,
                output_dir=root / "site" / "examples",
            )
            self.assertIn("No active examples appear in the registry.", minimal)

    def test_cli_entrypoint_check_index_runs_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            iface_out = Path(tmpdir) / "interfaces" / "index.html"
            off_out = Path(tmpdir) / "offerings" / "index.html"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "site" / "build_lists.py"),
                    "--root",
                    str(REPO_ROOT),
                    "--interfaces-output",
                    str(iface_out),
                    "--offerings-output",
                    str(off_out),
                    "--check-index",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(iface_out.is_file())
            self.assertTrue(off_out.is_file())


if __name__ == "__main__":
    unittest.main()
