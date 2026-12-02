"""Unit tests for scripts/registry_offerings.py, offerings.toml, and names.toml site interfaces."""

from __future__ import annotations

import contextlib
import copy
import io
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import registry_offerings

import registry


def _sample_offering(
    *,
    entry_id: str = "caliper-local",
    order: int = 1,
    title: str = "Caliper Local",
    summary: str = "Caliper on your own machine and GPU.",
    menu_summary: str = "On your own machine and GPU",
    status: str = "available",
    doc: str | None = "docs/introduction/installation.md",
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": entry_id,
        "order": order,
        "title": title,
        "summary": summary,
        "menu_summary": menu_summary,
        "status": status,
    }
    if doc is not None:
        entry["doc"] = doc
    return entry


SAMPLE_OFFERINGS_TOML = """\
schema_version = 1

intro = "Caliper Local runs on your own machine. Other offerings are planned."

[entries.local]
id = "caliper-local"
order = 1
title = "Caliper Local"
summary = "Caliper on your own machine and GPU."
menu_summary = "On your own machine and GPU"
status = "available"
doc = "docs/introduction/installation.md"

[entries.compute]
id = "caliper-compute"
order = 2
title = "Caliper Compute"
summary = "Caliper sessions on hosted GPUs."
menu_summary = "Sessions on hosted GPUs"
status = "planned"

[entries.legacy_tier]
id = "caliper-legacy"
title = "Caliper Legacy"
summary = "Retired preview tier."
menu_summary = "Retired preview tier"
status = "retired"
replaced_by = "compute"
"""


def _sample_names_doc(
    *,
    include_interfaces_section: bool = True,
    product_entries: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if product_entries is None:
        product_entries = {
            "app": {
                "title": "Caliper App",
                "code_names": ["caliper"],
                "summary": "Native desktop app.",
                "source": "CMakeLists.txt.",
                "status": "active",
                "site_order": 1,
                "site_id": "caliper-app",
                "site_summary": "The native desktop app.",
                "menu_summary": "Desktop app for live runs",
                "site_doc": "docs/introduction/installation.md",
                "copies": [],
            },
            "cpp": {
                "title": "Caliper C++",
                "code_names": ["caliper/embed.h"],
                "summary": "C++ library.",
                "source": "include/caliper/embed.h.",
                "status": "active",
                "site_order": 2,
                "site_summary": "Stream from C++ programs.",
                "menu_summary": "Stream in C++ and C",
                "site_doc": "docs/embed/index.md",
                "site_status": "In progress",
                "copies": [],
            },
            "viewer": {
                "title": "Caliper Viewer",
                "code_names": ["caliper-viewer"],
                "summary": "Standalone viewer.",
                "source": "CMakeLists.txt.",
                "status": "active",
                "copies": [],
            },
        }
    doc: dict[str, Any] = {
        "schema_version": 1,
        "products": product_entries,
        "kinds": {
            "dot_hierarchy": {
                "title": "Dot Hierarchy",
                "separator": ".",
                "pattern": r"^[a-z]+\.[a-z]+$",
                "examples": ["app.info"],
                "summary": "Dot separated.",
                "source": "Test.",
                "status": "active",
                "copies": [],
            }
        },
        "fixed": {
            "id_prefix": {
                "category": "prefix",
                "value": "ai.caliperapp.",
                "summary": "Manifest prefix.",
                "source": "Test.",
                "status": "active",
                "copies": [{"file": "src/id.h", "pattern": 'kId = "(?P<value>[^"]+)"'}],
            }
        },
        "retired": {
            "applet": {
                "term": "applet",
                "retired_on": "2026-11-28",
                "case_sensitive": False,
                "allowed_paths": [],
                "summary": "Old name.",
                "source": "Test.",
                "status": "retired",
                "replaced_by": "instrument",
                "copies": [],
            }
        },
    }
    if include_interfaces_section:
        doc["interfaces"] = {"intro": "These are the ways to use Caliper."}
    return doc


class OfferingsRegistryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._stage_repo(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, root: Path, rel: str, text: str) -> Path:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        return path

    def _run_main(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = registry.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def _stage_repo(self, root: Path, toml_text: str = SAMPLE_OFFERINGS_TOML) -> None:
        self._write(root, "registry/offerings.toml", toml_text)
        self._write(root, "docs/introduction/installation.md", "# Installation\n")

    def test_valid_offerings_pass_loaders_cli_and_registries_index(self):
        data = registry.load_registry(self.root, "offerings")
        self.assertIn("local", data["entries"])

        loaded = registry_offerings.load_offerings(self.root)
        self.assertEqual(
            loaded["intro"],
            "Caliper Local runs on your own machine. Other offerings are planned.",
        )
        entries = loaded["entries"]
        self.assertEqual([item["key"] for item in entries], ["local", "compute"])
        self.assertEqual(entries[0]["id"], "caliper-local")
        self.assertEqual(entries[0]["status"], "available")
        self.assertEqual(entries[0]["status_label"], "")
        self.assertEqual(entries[0]["doc"], "docs/introduction/installation.md")
        self.assertEqual(entries[1]["id"], "caliper-compute")
        self.assertEqual(entries[1]["status"], "planned")
        self.assertEqual(entries[1]["status_label"], "Planned")
        self.assertEqual(entries[1]["doc"], "")

        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "offerings"])
        self.assertEqual(code, 0, stderr)

        code, stdout, stderr = self._run_main(["--root", str(self.root), "--write"])
        self.assertEqual(code, 0, stderr)
        self.assertIn(registry.REGISTRIES_INDEX_REL, stdout)

        index_text = (self.root / registry.REGISTRIES_INDEX_REL).read_text(encoding="utf-8")
        self.assertIn(
            "| Offerings | [`registry/offerings.toml`]"
            "(https://github.com/AhmedKhan-GH/caliper/blob/main/registry/offerings.toml) |",
            index_text,
        )
        self.assertIn(
            "Caliper offerings, summaries, availability status, order, and documentation paths.",
            index_text,
        )
        self.assertIn(
            "Edit `registry/offerings.toml`. "
            "The Site and Pages builds generate the site page and header menu.",
            index_text,
        )

        code, _, stderr = self._run_main(["--root", str(self.root), "--check"])
        self.assertEqual(code, 0, stderr)

    def test_live_repository_offerings_registry_loads_and_matches_spec(self):
        data = registry.load_registry(REPO_ROOT, "offerings")
        self.assertEqual(len(data["entries"]), 11)

        loaded = registry_offerings.load_offerings(REPO_ROOT)
        self.assertTrue(loaded["intro"].startswith("Caliper Local is free and open source"))
        entries = loaded["entries"]
        self.assertEqual(
            [item["id"] for item in entries],
            [
                "caliper-local",
                "caliper-compute",
                "caliper-cloud",
                "caliper-bench",
                "caliper-lab",
                "caliper-fab",
                "caliper-quant",
                "caliper-cyber",
                "caliper-hub",
                "caliper-node",
                "caliper-router",
            ],
        )
        self.assertEqual([item["order"] for item in entries], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        self.assertEqual(entries[0]["status"], "available")
        self.assertEqual(entries[0]["status_label"], "")
        self.assertEqual(entries[0]["doc"], "docs/introduction/installation.md")
        self.assertTrue((REPO_ROOT / entries[0]["doc"]).is_file())
        self.assertTrue(entries[0]["install_command"].startswith("curl -fsSL "))
        self.assertEqual(len(entries[0]["facts"]), 4)
        for planned in entries[1:]:
            self.assertEqual(planned["status"], "planned")
            self.assertEqual(planned["status_label"], "Planned")
            self.assertEqual(planned["doc"], "")
            self.assertNotIn("install_command", planned)
            self.assertNotIn("facts", planned)
            self.assertLessEqual(len(planned["menu_summary"]), 60)

    def test_missing_required_and_top_level_errors(self):
        bad_docs: list[tuple[str, Any]] = [
            ("non_dict", []),
            ("wrong_sv", {"schema_version": 2, "intro": "Hi.", "entries": {"a": _sample_offering()}}),
            ("bool_sv", {"schema_version": True, "intro": "Hi.", "entries": {"a": _sample_offering()}}),
            ("missing_intro", {"schema_version": 1, "entries": {"a": _sample_offering()}}),
            ("empty_intro", {"schema_version": 1, "intro": "   ", "entries": {"a": _sample_offering()}}),
            ("padded_intro", {"schema_version": 1, "intro": " Hi.", "entries": {"a": _sample_offering()}}),
            (
                "unknown_top",
                {"schema_version": 1, "intro": "Hi.", "entries": {"a": _sample_offering()}, "extra": 1},
            ),
            ("empty_entries", {"schema_version": 1, "intro": "Hi.", "entries": {}}),
            ("non_dict_entries", {"schema_version": 1, "intro": "Hi.", "entries": []}),
            ("non_dict_entry", {"schema_version": 1, "intro": "Hi.", "entries": {"a": "bad"}}),
        ]
        for label, doc in bad_docs:
            with self.subTest(case=label), self.assertRaises(ValueError):
                registry_offerings.validate_offerings(doc)

        for field in ("id", "order", "title", "summary", "menu_summary", "status"):
            with self.subTest(missing=field):
                entry = _sample_offering()
                del entry[field]
                with self.assertRaises(ValueError):
                    registry_offerings.validate_offerings(
                        {"schema_version": 1, "intro": "Hi.", "entries": {"local": entry}}
                    )

        with self.subTest(case="unknown_entry_key"):
            entry = _sample_offering()
            entry["unexpected"] = True
            with self.assertRaisesRegex(ValueError, "unknown key"):
                registry_offerings.validate_offerings(
                    {"schema_version": 1, "intro": "Hi.", "entries": {"local": entry}}
                )

    def test_order_id_status_menu_summary_and_doc_validation(self):
        # Duplicate id across non-retired and retired is rejected.
        e1 = _sample_offering(entry_id="caliper-local", order=1)
        e2 = _sample_offering(entry_id="caliper-local", order=2, status="retired", doc=None)
        e2["replaced_by"] = "local"
        with self.assertRaisesRegex(ValueError, "duplicates"):
            registry_offerings.validate_offerings(
                {"schema_version": 1, "intro": "Hi.", "entries": {"local": e1, "old": e2}}
            )

        # Duplicate order is rejected.
        c1 = _sample_offering(entry_id="caliper-local", order=1)
        c2 = _sample_offering(entry_id="caliper-compute", order=1, status="planned", doc=None)
        with self.assertRaisesRegex(ValueError, "duplicates"):
            registry_offerings.validate_offerings(
                {"schema_version": 1, "intro": "Hi.", "entries": {"local": c1, "compute": c2}}
            )

        # Non-contiguous order is rejected.
        g1 = _sample_offering(entry_id="caliper-local", order=1)
        g2 = _sample_offering(entry_id="caliper-compute", order=3, status="planned", doc=None)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            registry_offerings.validate_offerings(
                {"schema_version": 1, "intro": "Hi.", "entries": {"local": g1, "compute": g2}}
            )

        # Bool or zero order is rejected.
        for bad_order in (0, -1, True, "1"):
            with self.subTest(order=bad_order):
                entry = _sample_offering()
                entry["order"] = bad_order
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    registry_offerings.validate_offerings(
                        {"schema_version": 1, "intro": "Hi.", "entries": {"local": entry}}
                    )

        # Invalid anchor ids.
        for bad_id in ("local", "caliper", "caliper-", "caliper_local", "Caliper-Local", "caliper--a"):
            with self.subTest(offering_id=bad_id):
                entry = _sample_offering(entry_id=bad_id)
                with self.assertRaisesRegex(ValueError, r"\.id"):
                    registry_offerings.validate_offerings(
                        {"schema_version": 1, "intro": "Hi.", "entries": {"local": entry}}
                    )

        # Status and replaced_by rules.
        with self.subTest(status="invalid"):
            entry = _sample_offering(status="beta")
            with self.assertRaisesRegex(ValueError, "status"):
                registry_offerings.validate_offerings(
                    {"schema_version": 1, "intro": "Hi.", "entries": {"local": entry}}
                )

        with self.subTest(status="retired_missing_replaced_by"):
            entry = _sample_offering(status="retired")
            with self.assertRaisesRegex(ValueError, "replaced_by"):
                registry_offerings.validate_offerings(
                    {"schema_version": 1, "intro": "Hi.", "entries": {"local": entry}}
                )

        with self.subTest(status="available_with_replaced_by"):
            entry = _sample_offering(status="available")
            entry["replaced_by"] = "compute"
            with self.assertRaisesRegex(ValueError, "replaced_by"):
                registry_offerings.validate_offerings(
                    {"schema_version": 1, "intro": "Hi.", "entries": {"local": entry}}
                )

        # Menu summary length limit.
        with self.subTest(menu_summary="too_long"):
            entry = _sample_offering(menu_summary="x" * 61)
            with self.assertRaisesRegex(ValueError, "at most 60"):
                registry_offerings.validate_offerings(
                    {"schema_version": 1, "intro": "Hi.", "entries": {"local": entry}}
                )

        # Bad doc paths.
        for bad_doc in (
            "   ",
            "README.md",
            "docs/intro/install.txt",
            "docs/.md",
            "docs/../README.md",
            "/docs/index.md",
            "docs\\index.md",
            "docs/index.md/",
            123,
        ):
            with self.subTest(doc=bad_doc):
                entry = _sample_offering(doc=bad_doc)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    registry_offerings.validate_offerings(
                        {"schema_version": 1, "intro": "Hi.", "entries": {"local": entry}}
                    )

        # Missing doc file on disk fails validation and CLI exits 2.
        (self.root / "docs/introduction/installation.md").unlink()
        with self.assertRaisesRegex(ValueError, "doc file does not exist"):
            registry_offerings.load_offerings(self.root)
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "offerings"])
        self.assertEqual(code, 2)
        self.assertIn("doc file does not exist", stderr)

        # Malformed TOML adds note and exits 2.
        self._write(self.root, "registry/offerings.toml", "schema_version = [broken\n")
        with self.assertRaises(tomllib.TOMLDecodeError) as cm:
            registry_offerings.load_offerings(self.root)
        self.assertIn("registry/offerings.toml", getattr(cm.exception, "__notes__", ()))
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "offerings"])
        self.assertEqual(code, 2)
        self.assertIn("registry/offerings.toml", stderr)

        # Missing file raises FileNotFoundError.
        (self.root / "registry/offerings.toml").unlink()
        with self.assertRaises(FileNotFoundError):
            registry_offerings.load_offerings(self.root)

    def test_install_command_and_facts_validation(self):
        entry = _sample_offering()
        entry["install_command"] = "curl -fsSL https://example.com/install.sh | sh"
        entry["facts"] = ["Apple Silicon", "Apache 2.0 license"]
        registry_offerings.validate_offerings(
            {"schema_version": 1, "intro": "Hi.", "entries": {"local": entry}}
        )

        for bad_cmd in ("", "   ", " curl ", 123):
            with self.subTest(install_command=bad_cmd):
                bad = _sample_offering()
                bad["install_command"] = bad_cmd
                with self.assertRaisesRegex(ValueError, "install_command"):
                    registry_offerings.validate_offerings(
                        {"schema_version": 1, "intro": "Hi.", "entries": {"local": bad}}
                    )

        for bad_facts in ([], "not a list", [""], [" padded "], [123]):
            with self.subTest(facts=bad_facts):
                bad = _sample_offering()
                bad["facts"] = bad_facts
                with self.assertRaisesRegex(ValueError, "facts"):
                    registry_offerings.validate_offerings(
                        {"schema_version": 1, "intro": "Hi.", "entries": {"local": bad}}
                    )

        for field, value in (("install_command", "echo hi"), ("facts", ["Fact"])):
            with self.subTest(planned_field=field):
                bad = _sample_offering(entry_id="caliper-cloud", status="planned", doc=None)
                bad[field] = value
                with self.assertRaisesRegex(ValueError, "available"):
                    registry_offerings.validate_offerings(
                        {"schema_version": 1, "intro": "Hi.", "entries": {"cloud": bad}}
                    )


class NamesInterfacesRegistryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._write(self.root, "docs/introduction/installation.md", "# Installation\n")
        self._write(self.root, "docs/embed/index.md", "# Caliper C++\n")

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, root: Path, rel: str, text: str) -> Path:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        return path

    def test_derive_site_id_handles_cpp_and_standard_titles(self):
        cases = (
            ("Caliper App", "caliper-app"),
            ("Caliper Web", "caliper-web"),
            ("Caliper Py", "caliper-py"),
            ("Caliper C++", "caliper-cpp"),
            ("Caliper JS", "caliper-js"),
            ("Caliper AI", "caliper-ai"),
            ("Caliper MCP", "caliper-mcp"),
            ("Caliper API", "caliper-api"),
            ("Caliper Net", "caliper-net"),
            ("Caliper CLI", "caliper-cli"),
            ("Caliper SDK", "caliper-sdk"),
        )
        for title, expected in cases:
            with self.subTest(title=title):
                self.assertEqual(registry_offerings.derive_site_id(title), expected)

    def test_live_repository_names_interfaces_load_and_docs_exist(self):
        loaded = registry_offerings.load_interfaces(REPO_ROOT)
        self.assertTrue(loaded["intro"].startswith("These are the ways to use Caliper:"))
        entries = loaded["entries"]
        self.assertEqual(len(entries), 11)
        self.assertEqual([item["order"] for item in entries], list(range(1, 12)))
        self.assertEqual(
            [item["id"] for item in entries],
            [
                "caliper-app",
                "caliper-web",
                "caliper-py",
                "caliper-cpp",
                "caliper-js",
                "caliper-ai",
                "caliper-mcp",
                "caliper-api",
                "caliper-net",
                "caliper-cli",
                "caliper-sdk",
            ],
        )
        keys = [item["key"] for item in entries]
        self.assertNotIn("instrument_abi", keys)
        self.assertNotIn("viewer", keys)

        by_key = {item["key"]: item for item in entries}
        for key, item in by_key.items():
            self.assertEqual(item["status_label"], "")
            self.assertLessEqual(len(item["menu_summary"]), 60)
            self.assertTrue((REPO_ROOT / item["doc"]).is_file(), f"missing {item['doc']}")
        self.assertEqual(by_key["wire_protocol"]["doc"], "docs/reference/wire-protocol.md")
        self.assertIn("`caliper`", by_key["cli"]["summary"])

    def test_validate_names_with_and_without_site_interface_fields(self):
        # Valid doc with explicit and derived site_id passes both validate_names and path check.
        doc = _sample_names_doc()
        registry.validate_names(doc)
        registry_offerings.validate_names_interface_paths(self.root, doc)

        # Synthetic minimal names.toml without [interfaces] or site_* fields still passes validate_names.
        minimal = _sample_names_doc(
            include_interfaces_section=False,
            product_entries={
                "app": {
                    "title": "Caliper App",
                    "code_names": ["caliper"],
                    "summary": "Desktop app.",
                    "source": "CMakeLists.txt.",
                    "status": "active",
                    "copies": [],
                }
            },
        )
        registry.validate_names(minimal)
        with self.assertRaisesRegex(ValueError, r"\[interfaces\]"):
            registry_offerings.validate_names_interfaces(minimal, require_interfaces=True)

    def test_names_interface_validation_failures(self):
        # Products have site_* fields, but [interfaces] is missing.
        with self.subTest(case="missing_interfaces_section"):
            doc = _sample_names_doc(include_interfaces_section=False)
            with self.assertRaisesRegex(ValueError, r"\[interfaces\]"):
                registry.validate_names(doc)

        # [interfaces] is present, but no product has site_* fields.
        with self.subTest(case="interfaces_section_without_products"):
            doc = _sample_names_doc(
                include_interfaces_section=True,
                product_entries={
                    "viewer": {
                        "title": "Caliper Viewer",
                        "code_names": ["caliper-viewer"],
                        "summary": "Standalone viewer.",
                        "source": "CMakeLists.txt.",
                        "status": "active",
                        "copies": [],
                    }
                },
            )
            with self.assertRaisesRegex(ValueError, "no \\[products\\.\\*\\]"):
                registry.validate_names(doc)

        # Partial site_* fields fail.
        for drop_key in ("site_order", "site_summary", "menu_summary", "site_doc"):
            with self.subTest(case=f"missing_{drop_key}"):
                doc = _sample_names_doc()
                del doc["products"]["app"][drop_key]
                with self.assertRaisesRegex(ValueError, drop_key):
                    registry.validate_names(doc)

        # Setting only site_status on a non-interface product fails.
        with self.subTest(case="only_site_status"):
            doc = _sample_names_doc()
            doc["products"]["viewer"]["site_status"] = "Planned"
            with self.assertRaisesRegex(ValueError, "missing required key"):
                registry.validate_names(doc)

        # Duplicate site_order fails.
        with self.subTest(case="duplicate_site_order"):
            doc = _sample_names_doc()
            doc["products"]["cpp"]["site_order"] = 1
            with self.assertRaisesRegex(ValueError, "duplicates"):
                registry.validate_names(doc)

        # Non-contiguous site_order fails.
        with self.subTest(case="gap_site_order"):
            doc = _sample_names_doc()
            doc["products"]["cpp"]["site_order"] = 3
            with self.assertRaisesRegex(ValueError, "contiguous"):
                registry.validate_names(doc)

        # Duplicate anchor id (explicit colliding with derived) fails.
        with self.subTest(case="duplicate_site_id"):
            doc = _sample_names_doc()
            doc["products"]["app"]["site_id"] = "caliper-cpp"
            with self.assertRaisesRegex(ValueError, "duplicates"):
                registry.validate_names(doc)

        # Invalid site_status fails; "Planned" passes.
        with self.subTest(case="valid_planned_status"):
            doc = _sample_names_doc()
            doc["products"]["cpp"]["site_status"] = "Planned"
            registry.validate_names(doc)

        with self.subTest(case="invalid_site_status"):
            doc = _sample_names_doc()
            doc["products"]["cpp"]["site_status"] = "Beta"
            with self.assertRaisesRegex(ValueError, "site_status"):
                registry.validate_names(doc)

        # menu_summary > 60 chars fails.
        with self.subTest(case="long_menu_summary"):
            doc = _sample_names_doc()
            doc["products"]["app"]["menu_summary"] = "a" * 61
            with self.assertRaisesRegex(ValueError, "at most 60"):
                registry.validate_names(doc)

        # Invalid site_doc path fails.
        with self.subTest(case="bad_site_doc"):
            doc = _sample_names_doc()
            doc["products"]["app"]["site_doc"] = "site/index.html"
            with self.assertRaisesRegex(ValueError, "docs/"):
                registry.validate_names(doc)

        # Missing site_doc on disk fails path check.
        with self.subTest(case="missing_site_doc_file"):
            doc = copy.deepcopy(_sample_names_doc())
            doc["products"]["app"]["site_doc"] = "docs/introduction/missing.md"
            registry.validate_names(doc)
            with self.assertRaisesRegex(ValueError, "site_doc file does not exist"):
                registry_offerings.validate_names_interface_paths(self.root, doc)

        # [interfaces] unknown key fails.
        with self.subTest(case="unknown_interfaces_key"):
            doc = _sample_names_doc()
            doc["interfaces"]["extra"] = "nope"
            with self.assertRaisesRegex(ValueError, "unknown key"):
                registry.validate_names(doc)


if __name__ == "__main__":
    unittest.main()
