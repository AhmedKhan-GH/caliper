"""Unit tests for scripts/check_doc_references.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_doc_references as chk


class CheckDocReferencesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._write(
            "mkdocs.yml",
            "site_name: Test\nexclude_docs: |\n  ignored.md\nmarkdown_extensions:\n  - pymdownx.superfences:\n      custom_fences:\n        - format: !!python/name:pymdownx.superfences.fence_code_format\n",
        )
        self._write("src/host/host_cli.h", 'if (arg == "dev") {} else if (arg == "list") {}\n')
        self._write("src/host/real.cpp", "int x = 0;\n")
        self._write(
            "src/builder/commands/command_table.json",
            json.dumps({"version": 0, "commands": [{"name": "panel.create"}]}),
        )
        self._write(
            "python/caliper/__init__.py",
            '__all__ = ["show"]\ndef show(t):\n    """Show."""\n',
        )
        self._write(
            "python/caliper/interp/__init__.py",
            '__all__ = ["publish"]\ndef publish(n, t):\n    """Publish."""\n',
        )
        self._write("python/caliper/examples/__init__.py", "")
        self._write("python/caliper/examples/mnist.py", "def main():\n    pass\n")
        self._write("python/caliper/agent/__init__.py", "")
        self._write("python/caliper/agent/cli.py", "def main():\n    pass\n")
        self._write("docs/target.md", "# Target Page\n\n## Details\n\nText.\n")
        self._write(
            "docs/guide.md",
            "# Guide\n\nSee [Target](target.md#details), `src/host/real.cpp`, "
            "`panel.create`, `caliper list`, `caliper.show`, `caliper.interp.publish`, "
            "`caliper.examples`, `caliper.examples.mnist`, `caliper.agent`, and `caliper.agent.cli`.\n",
        )
        self._write("docs/ignored.md", "# Ignored\n\n`src/host/does_not_exist.cpp`\n")

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, rel: str, text: str) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def test_valid_references_pass(self):
        self.assertEqual(chk.check(self.root), [])

    def test_broken_relative_link_fails(self):
        self._write("docs/guide.md", "# Guide\n\nSee [Missing](missing.md).\n")
        problems = chk.check(self.root)
        self.assertTrue(any("broken link `missing.md`" in p for p in problems), problems)

    def test_broken_anchor_fails(self):
        self._write("docs/guide.md", "# Guide\n\nSee [Target](target.md#wrong-anchor).\n")
        problems = chk.check(self.root)
        self.assertTrue(any("broken anchor `#wrong-anchor`" in p for p in problems), problems)

    def test_stale_repo_path_fails(self):
        self._write("docs/guide.md", "# Guide\n\nChanged `src/host/deleted.cpp`.\n")
        problems = chk.check(self.root)
        self.assertTrue(any("stale path `src/host/deleted.cpp`" in p for p in problems), problems)

    def test_unknown_command_fails(self):
        self._write("docs/guide.md", "# Guide\n\nRun `panel.nonexistent`.\n")
        problems = chk.check(self.root)
        self.assertTrue(any("unknown command or code `panel.nonexistent`" in p for p in problems), problems)

    def test_unknown_cli_subcommand_fails(self):
        self._write("docs/guide.md", "# Guide\n\nRun `caliper vanish`.\n")
        problems = chk.check(self.root)
        self.assertTrue(any("unknown CLI subcommand `caliper vanish`" in p for p in problems), problems)

    def test_unknown_python_symbol_fails(self):
        self._write("docs/guide.md", "# Guide\n\nCall `caliper.nonexistent`.\n")
        problems = chk.check(self.root)
        self.assertTrue(any("unknown Python symbol `caliper.nonexistent`" in p for p in problems), problems)

    def test_unknown_subpackage_symbol_fails(self):
        self._write(
            "docs/guide.md",
            "# Guide\n\nRun `caliper.examples.missing` and `caliper.agent.missing`.\n",
        )
        problems = chk.check(self.root)
        self.assertTrue(any("unknown Python symbol `caliper.examples.missing`" in p for p in problems), problems)
        self.assertTrue(any("unknown Python symbol `caliper.agent.missing`" in p for p in problems), problems)

    def test_canonical_agent_and_names_gen_symbols_pass(self):
        self._write("docs/guide.md", "# Guide\n\nUse `caliper.agent` and `caliper._names_gen`.\n")
        self.assertEqual(chk.check(self.root), [])

    def test_build_time_packages_page_link_passes(self):
        self._write(
            "docs/guide.md",
            "# Guide\n\nSee [Packages and Dependencies](reference/packages-and-dependencies.md).\n",
        )
        self.assertEqual(chk.check(self.root), [])

    def test_build_time_examples_pages_and_anchors(self):
        self._write(
            "site/assets/examples/circuit-trace.jpg",
            "jpg-stub",
        )
        self._write(
            "site/assets/examples/retired-demo.jpg",
            "jpg-stub",
        )
        self._write(
            "registry/examples.toml",
            """\
schema_version = 1

[entries.circuit_trace]
id = "ai.caliperapp.circuit-trace"
title = "Circuit Trace"
question = "How does the model route facts?"
summary = "Circuit Trace inspects attribution graphs."
repository = "https://example.org/org/circuit-trace"
commit = "58fd56a64525b9ad1090a434e7dd3aea162b885a"
caliper_min = "d1665162"
requirements = ["Python 3.12"]
run_steps = [
    { summary = "Run the trace.", command = "circuit-trace --show" },
]
media = { poster = "site/assets/examples/circuit-trace.jpg", video = "" }
playback = ""

[entries.retired_demo]
id = "ai.caliperapp.retired-demo"
title = "Retired Demo"
question = "Legacy question?"
summary = "Retired entry."
repository = "https://example.org/org/retired-demo"
commit = "1111111111111111111111111111111111111111"
caliper_min = "0.1.0"
status = "retired"
replaced_by = "ai.caliperapp.circuit-trace"
requirements = ["Python 3.12"]
run_steps = [
    { summary = "Legacy.", command = "legacy" },
]
media = { poster = "site/assets/examples/retired-demo.jpg", video = "" }
playback = ""
""",
        )
        self._write(
            "docs/guide.md",
            "# Guide\n\nSee [Examples](examples/index.md), "
            "[Circuit Trace](examples/circuit-trace.md), "
            "and [Execution Steps](examples/circuit-trace.md#execution-steps).\n",
        )
        self.assertEqual(chk.check(self.root), [])

        self._write(
            "docs/guide.md",
            "# Guide\n\nSee [Bad Anchor](examples/circuit-trace.md#missing-anchor).\n",
        )
        problems = chk.check(self.root)
        self.assertTrue(
            any("broken anchor `#missing-anchor` on `docs/examples/circuit-trace.md`" in p for p in problems),
            problems,
        )

        self._write(
            "docs/guide.md",
            "# Guide\n\nSee [Retired](examples/retired-demo.md).\n",
        )
        problems = chk.check(self.root)
        self.assertTrue(
            any("broken link `examples/retired-demo.md`" in p for p in problems),
            problems,
        )

    def test_codes_registry_active_and_retired_codes_pass(self):
        self._write(
            "registry/codes.toml",
            """\
schema_version = 1

[prefixes.panel]
title = "Panel Operations"
summary = "Panel refusal codes."
source = "src/host/real.cpp"
status = "active"
copies = []

[prefixes.caliper]
title = "Caliper Transport"
summary = "Caliper transport codes."
source = "src/host/real.cpp"
status = "active"
copies = []

[entries."panel.not_closable"]
summary = "Panel cannot close."
source = "src/host/real.cpp"
status = "active"
copies = []

[entries."panel.retired_layout"]
summary = "Retired panel code no longer emitted in source."
source = "src/host/real.cpp"
status = "retired"
replaced_by = "panel.not_closable"
copies = []

[entries."caliper.retired_timeout"]
summary = "Retired caliper transport code no longer in Python source."
source = "src/host/real.cpp"
status = "retired"
replaced_by = "panel.not_closable"
copies = []
""",
        )
        self._write(
            "docs/guide.md",
            "# Guide\n\nSee `panel.not_closable`, `panel.retired_layout`, and `caliper.retired_timeout`.\n",
        )
        self.assertEqual(chk.check(self.root), [])

        self._write(
            "docs/guide.md",
            "# Guide\n\nSee `panel.still_unknown` and `caliper.still_unknown`.\n",
        )
        problems = chk.check(self.root)
        self.assertTrue(
            any("unknown command or code `panel.still_unknown`" in p for p in problems),
            problems,
        )
        self.assertTrue(
            any("unknown Python symbol `caliper.still_unknown`" in p for p in problems),
            problems,
        )


if __name__ == "__main__":
    unittest.main()
