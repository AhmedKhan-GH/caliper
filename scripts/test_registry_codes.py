"""Unit tests for scripts/registry_codes.py and the codes handler in scripts/registry.py."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import registry  # noqa: E402
import registry_codes  # noqa: E402

SAMPLE_CODES_TOML = """\
schema_version = 1

[prefixes.blueprint]
title = "Blueprint Format and Validation"
summary = "Blueprint parse, schema, and binding validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [
    { file = "src/builder/blueprint/validate.cpp", pattern = 'kBlueprintPrefix = "(?P<value>blueprint)"' },
]

[prefixes.agent]
title = "Widget Agent Runtime"
summary = "Widget agent startup and session codes."
source = "python/caliper/agent/session.py"
status = "active"
copies = []

[prefixes.legacy]
title = "Legacy Subsystem"
summary = "Retired prefix replaced by blueprint validation."
source = "src/builder/blueprint/validate.cpp"
status = "retired"
replaced_by = "blueprint"
copies = []

[false_positives]
"blueprint.title" = "Field path in a blueprint document, not a refusal code."
"agent." = "Prefix string for dynamic checks."
"agent.unused_fp" = "Unused allow-listed non-code literal."

[entries."blueprint.bad_binding"]
summary = "A panel binding names a missing source or column."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [
    { file = "src/builder/blueprint/validate.cpp", pattern = '"(?P<value>blueprint\\.bad_binding)"' },
]

[entries."blueprint.unknown_key"]
summary = "A blueprint table contains an unrecognized key."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [
    { file = "src/builder/blueprint/validate.cpp", pattern = '"(?P<value>blueprint\\.unknown_key)"' },
]

[entries."blueprint.unsupported_control"]
summary = "Retired refusal code from an earlier control schema."
source = "src/builder/blueprint/validate.cpp"
status = "retired"
replaced_by = "blueprint.unknown_key"
copies = []

[entries."agent.offline"]
summary = "The widget agent runs without a configured provider."
source = "python/caliper/agent/session.py"
status = "active"
copies = [
    { file = "python/caliper/agent/session.py", pattern = '"(?P<value>agent\\.offline)"' },
]

[entries."legacy.old_format"]
summary = "Retired refusal code from the legacy format."
source = "src/builder/blueprint/validate.cpp"
status = "retired"
replaced_by = "blueprint.bad_binding"
copies = []
"""


class CodesRegistryTest(unittest.TestCase):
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

    def _stage_repo(self, root: Path, codes_toml: str = SAMPLE_CODES_TOML) -> None:
        self._write(root, "registry/codes.toml", codes_toml)
        self._write(
            root,
            "src/builder/blueprint/validate.cpp",
            'inline constexpr const char* kBlueprintPrefix = "blueprint";\n'
            'inline constexpr const char* kBadBinding = "blueprint.bad_binding";\n'
            'inline constexpr const char* kUnknownKey = "blueprint.unknown_key";\n',
        )
        self._write(
            root,
            "python/caliper/agent/session.py",
            'OFFLINE_CODE = "agent.offline"\n',
        )

    def test_write_then_check_round_trip_and_default_mode(self):
        all_targets = (
            registry_codes.CODES_HEADER_REL,
            registry_codes.CODES_PYTHON_REL,
            registry_codes.CODES_TS_REL,
            registry_codes.CODES_DOC_REL,
        )

        # Before --write, all four generated targets are missing -> exit 1.
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
        self.assertEqual(code, 1)
        for rel in all_targets:
            self.assertIn(f"{rel}: generated file is missing", stderr)

        # --write generates bindings and docs/reference/refusal-codes.md and exits 0.
        code, stdout, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stderr, "")
        for rel in all_targets:
            self.assertIn(rel, stdout)
            self.assertTrue((self.root / rel).is_file())

        # Second --write is idempotent.
        code, stdout, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
        self.assertEqual(code, 0, stderr)
        self.assertIn("already up to date", stdout)

        # Targeted --check and default mode pass.
        for argv in (
            ["--root", str(self.root), "--check", "codes"],
            ["--root", str(self.root), "codes"],
        ):
            code, _, stderr = self._run_main(argv)
            self.assertEqual(code, 0, stderr)
            self.assertEqual(stderr, "")

        # Full --write updates docs/reference/registries.md with the Refusal Codes link and bindings.
        code, stdout, stderr = self._run_main(["--root", str(self.root), "--write"])
        self.assertEqual(code, 0, stderr)
        self.assertIn(registry.REGISTRIES_INDEX_REL, stdout)
        index = (self.root / registry.REGISTRIES_INDEX_REL).read_text(encoding="utf-8")
        self.assertIn("[Refusal Codes](refusal-codes.md)", index)
        self.assertIn(
            f"- From `registry/codes.toml`, `scripts/registry.py` generates "
            f"`{registry_codes.CODES_HEADER_REL}`, `{registry_codes.CODES_PYTHON_REL}`, "
            f"and `{registry_codes.CODES_TS_REL}`.",
            index,
        )

        code, _, stderr = self._run_main(["--root", str(self.root), "--check"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stderr, "")

        # Direct subprocess invocation exercises __main__ script execution.
        proc = subprocess.run(
            [sys.executable, str(HERE / "registry.py"), "--root", str(self.root), "--check", "codes"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_binding_renderers_emit_active_prefixes_and_entries_in_order_and_omit_retired(self):
        data = tomllib.loads(SAMPLE_CODES_TOML)

        # 1. C++ header
        header = registry_codes.render_codes_header(data)
        expected_header = """\
// caliper_codes.gen.h: canonical refusal, error, and diagnostic code constants.
// Generated by scripts/registry.py from registry/codes.toml; do not edit by hand.
#pragma once

namespace caliper_codes {

inline constexpr char kPrefixBlueprint[] = "blueprint.";
inline constexpr char kPrefixAgent[] = "agent.";

inline constexpr char kBlueprintBadBinding[] = "blueprint.bad_binding";
inline constexpr char kBlueprintUnknownKey[] = "blueprint.unknown_key";
inline constexpr char kAgentOffline[] = "agent.offline";

}  // namespace caliper_codes
"""
        self.assertEqual(header, expected_header)
        self.assertNotIn("legacy", header)
        self.assertNotIn("unsupported_control", header)

        # 2. Python module
        py_src = registry_codes.render_codes_python(data)
        expected_py = '''\
"""Canonical refusal, error, and diagnostic codes. Generated by scripts/registry.py from registry/codes.toml; do not edit by hand."""

from __future__ import annotations

CODES: dict[str, str] = {
    "blueprint.bad_binding": "blueprint.bad_binding",
    "blueprint.unknown_key": "blueprint.unknown_key",
    "agent.offline": "agent.offline",
}

PREFIX_BLUEPRINT = "blueprint."
PREFIX_AGENT = "agent."

BLUEPRINT_BAD_BINDING = "blueprint.bad_binding"
BLUEPRINT_UNKNOWN_KEY = "blueprint.unknown_key"
AGENT_OFFLINE = "agent.offline"
'''
        self.assertEqual(py_src, expected_py)
        self.assertNotIn("LEGACY", py_src)
        self.assertNotIn("UNSUPPORTED_CONTROL", py_src)

        ns: dict[str, object] = {}
        exec(compile(py_src, registry_codes.CODES_PYTHON_REL, "exec"), ns)  # noqa: S102
        self.assertEqual(
            list(ns["CODES"].keys()),
            ["blueprint.bad_binding", "blueprint.unknown_key", "agent.offline"],
        )
        self.assertEqual(ns["PREFIX_BLUEPRINT"], "blueprint.")
        self.assertEqual(ns["PREFIX_AGENT"], "agent.")
        self.assertEqual(ns["BLUEPRINT_BAD_BINDING"], "blueprint.bad_binding")
        self.assertEqual(ns["BLUEPRINT_UNKNOWN_KEY"], "blueprint.unknown_key")
        self.assertEqual(ns["AGENT_OFFLINE"], "agent.offline")
        self.assertNotIn("PREFIX_LEGACY", ns)
        self.assertNotIn("LEGACY_OLD_FORMAT", ns)
        self.assertNotIn("BLUEPRINT_UNSUPPORTED_CONTROL", ns)

        # 3. TypeScript module
        ts_src = registry_codes.render_codes_ts(data)
        expected_ts = """\
// Generated by scripts/registry.py from registry/codes.toml; do not edit by hand.

export const CODES = {
  "blueprint.bad_binding": "blueprint.bad_binding",
  "blueprint.unknown_key": "blueprint.unknown_key",
  "agent.offline": "agent.offline",
} as const satisfies Readonly<Record<string, string>>;

export const PREFIX_BLUEPRINT = "blueprint.";
export const PREFIX_AGENT = "agent.";

export const BLUEPRINT_BAD_BINDING = "blueprint.bad_binding";
export const BLUEPRINT_UNKNOWN_KEY = "blueprint.unknown_key";
export const AGENT_OFFLINE = "agent.offline";
"""
        self.assertEqual(ts_src, expected_ts)
        self.assertNotIn("LEGACY", ts_src)
        self.assertNotIn("UNSUPPORTED_CONTROL", ts_src)

    def test_binding_renderers_handle_zero_active_entries(self):
        retired_only = {
            "schema_version": 1,
            "prefixes": {
                "legacy": {
                    "title": "Legacy Domain",
                    "summary": "Retired prefix.",
                    "source": "src/builder/blueprint/validate.cpp",
                    "status": "retired",
                    "replaced_by": "blueprint",
                    "copies": [],
                },
            },
            "entries": {
                "legacy.old_format": {
                    "summary": "Retired code.",
                    "source": "src/builder/blueprint/validate.cpp",
                    "status": "retired",
                    "replaced_by": "blueprint.bad_binding",
                    "copies": [],
                },
            },
        }
        expected_header = """\
// caliper_codes.gen.h: canonical refusal, error, and diagnostic code constants.
// Generated by scripts/registry.py from registry/codes.toml; do not edit by hand.
#pragma once

namespace caliper_codes {

}  // namespace caliper_codes
"""
        expected_py = '''\
"""Canonical refusal, error, and diagnostic codes. Generated by scripts/registry.py from registry/codes.toml; do not edit by hand."""

from __future__ import annotations

CODES: dict[str, str] = {}
'''
        expected_ts = """\
// Generated by scripts/registry.py from registry/codes.toml; do not edit by hand.

export const CODES = {} as const satisfies Readonly<Record<string, string>>;
"""
        self.assertEqual(registry_codes.render_codes_header(retired_only), expected_header)
        py_out = registry_codes.render_codes_python(retired_only)
        self.assertEqual(py_out, expected_py)
        ns: dict[str, object] = {}
        exec(compile(py_out, registry_codes.CODES_PYTHON_REL, "exec"), ns)  # noqa: S102
        self.assertEqual(ns["CODES"], {})
        self.assertEqual(registry_codes.render_codes_ts(retired_only), expected_ts)

    def test_rendered_codes_doc_structure_headings_retired_and_clean_prose(self):
        code, _, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
        self.assertEqual(code, 0, stderr)

        doc = (self.root / registry_codes.CODES_DOC_REL).read_text(encoding="utf-8")
        self.assertTrue(
            doc.startswith(
                f"<!-- {registry.gen_banner('codes')} -->\n"
                "# Refusal Codes\n"
            )
        )
        self.assertIn("[Refusal Messages](refusal-messages.md)", doc)
        self.assertIn("[Registries](registries.md)", doc)

        # Verify section ordering: Domain Prefixes -> Code Catalog -> active prefix H3s -> Retired Codes.
        headings = [
            "## Domain Prefixes\n",
            "## Code Catalog\n",
            "### Blueprint Format and Validation\n",
            "### Widget Agent Runtime\n",
            "## Retired Codes\n",
        ]
        positions = [doc.index(h) for h in headings]
        self.assertEqual(positions, sorted(positions))

        # Retired prefix is omitted from Domain Prefixes and Code Catalog.
        self.assertNotIn("`legacy.*`", doc)
        self.assertNotIn("### Legacy Subsystem", doc)

        # Prefix table rows and code catalog rows match schema formatting.
        self.assertIn(
            "| `blueprint.*` | Blueprint Format and Validation | "
            "`src/builder/blueprint/validate.cpp` | "
            "Blueprint parse, schema, and binding validation codes. |",
            doc,
        )
        self.assertIn(
            "| `agent.*` | Widget Agent Runtime | "
            "`python/caliper/agent/session.py` | "
            "Widget agent startup and session codes. |",
            doc,
        )
        self.assertIn(
            "Codes under `blueprint.*` originate from `src/builder/blueprint/validate.cpp`.",
            doc,
        )
        self.assertIn(
            "| `blueprint.bad_binding` | `src/builder/blueprint/validate.cpp` | "
            "A panel binding names a missing source or column. |",
            doc,
        )
        self.assertIn(
            "| `agent.offline` | `python/caliper/agent/session.py` | "
            "The widget agent runs without a configured provider. |",
            doc,
        )

        # Retired entries appear only under Retired Codes, not in active prefix sections.
        retired_start = doc.index("## Retired Codes\n")
        active_part = doc[:retired_start]
        retired_part = doc[retired_start:]
        self.assertNotIn("blueprint.unsupported_control", active_part)
        self.assertNotIn("legacy.old_format", active_part)
        self.assertIn(
            "| `blueprint.unsupported_control` | `blueprint.unknown_key` | "
            "`src/builder/blueprint/validate.cpp` | "
            "Retired refusal code from an earlier control schema. |",
            retired_part,
        )
        self.assertIn(
            "| `legacy.old_format` | `blueprint.bad_binding` | "
            "`src/builder/blueprint/validate.cpp` | "
            "Retired refusal code from the legacy format. |",
            retired_part,
        )

        # Zero retired product terms appear anywhere in the generated Markdown.
        for term, case_sensitive in (
            ("the host", False),
            ("Caliper LIB", True),
            ("applet", False),
            ("spec", False),
            ("Browser View", False),
            ("dev.caliper.", False),
        ):
            rx = registry._compile_retired_term_regex(term, case_sensitive=case_sensitive)
            for line in doc.splitlines():
                prose = line if term.endswith(".") else registry._strip_md_inline_code(line)
                self.assertIsNone(rx.search(prose), f"retired term {term!r} found in {line!r}")

        # Verify all H1-H3 headings pass sternbild-docs when available.
        try:
            from sternbild_docs.headings import judge as judge_heading
        except ImportError:
            judge_heading = None
        if judge_heading is not None:
            for line in doc.splitlines():
                if line.startswith(("# ", "## ", "### ")):
                    raw_heading = line.split(" ", 1)[1]
                    self.assertIsNone(
                        judge_heading(raw_heading),
                        f"heading {line!r} failed sternbild-docs: {judge_heading(raw_heading)}",
                    )

        # When there are no retired entries, ## Retired Codes is omitted.
        active_only = """\
schema_version = 1

[prefixes.blueprint]
title = "Blueprint Validation"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []

[entries."blueprint.bad_binding"]
summary = "Bad binding."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [
    { file = "src/builder/blueprint/validate.cpp", pattern = '"(?P<value>blueprint\\.bad_binding)"' },
]
"""
        rendered = registry_codes.render_codes_doc(tomllib.loads(active_only))
        self.assertNotIn("## Retired Codes", rendered)

    def test_drift_detection_and_recovery_for_doc_sources_and_copies(self):
        code, _, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
        self.assertEqual(code, 0, stderr)

        # 1. Missing and drifted generated binding files and refusal-codes.md.
        generated_targets = (
            registry_codes.CODES_HEADER_REL,
            registry_codes.CODES_PYTHON_REL,
            registry_codes.CODES_TS_REL,
            registry_codes.CODES_DOC_REL,
        )
        for rel in generated_targets:
            target_path = self.root / rel
            original = target_path.read_text(encoding="utf-8")

            with self.subTest(missing=rel):
                target_path.unlink()
                code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
                self.assertEqual(code, 1)
                self.assertIn(f"{rel}: generated file is missing", stderr)

                code, stdout, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
                self.assertEqual(code, 0, stderr)
                self.assertIn(rel, stdout)
                self.assertEqual(target_path.read_text(encoding="utf-8"), original)

                code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
                self.assertEqual(code, 0, stderr)

            with self.subTest(drifted=rel):
                target_path.write_text(
                    original.replace("blueprint.bad_binding", "blueprint.drifted"),
                    encoding="utf-8",
                )
                code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
                self.assertEqual(code, 1)
                self.assertIn(f"{rel}: drifted from registry/codes.toml", stderr)

                code, stdout, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
                self.assertEqual(code, 0, stderr)
                self.assertIn(rel, stdout)
                self.assertEqual(target_path.read_text(encoding="utf-8"), original)

                code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
                self.assertEqual(code, 0, stderr)

        # 2. Copy drift (unmatched entry copy).
        val_cpp = self.root / "src/builder/blueprint/validate.cpp"
        original_cpp = val_cpp.read_text(encoding="utf-8")
        try:
            val_cpp.write_text(
                original_cpp.replace("blueprint.unknown_key", "blueprint.other_key"),
                encoding="utf-8",
            )
            code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
            self.assertEqual(code, 1)
            self.assertIn("src/builder/blueprint/validate.cpp: copy pattern", stderr)
            self.assertIn("blueprint.unknown_key", stderr)
        finally:
            val_cpp.write_text(original_cpp, encoding="utf-8")

        # 3. Copy drift on a prefix copy capture group (value mismatch).
        prefix_val_toml = SAMPLE_CODES_TOML.replace(
            'pattern = \'kBlueprintPrefix = "(?P<value>blueprint)"\'',
            'pattern = \'kBlueprintPrefix = "(?P<value>[^"]+)"\'',
        )
        self._write(self.root, "registry/codes.toml", prefix_val_toml)
        try:
            val_cpp.write_text(
                original_cpp.replace('kBlueprintPrefix = "blueprint"', 'kBlueprintPrefix = "other"'),
                encoding="utf-8",
            )
            code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
            self.assertEqual(code, 1)
            self.assertIn(
                "src/builder/blueprint/validate.cpp: blueprint (value) is 'other', "
                "expected 'blueprint' from registry/codes.toml",
                stderr,
            )
        finally:
            val_cpp.write_text(original_cpp, encoding="utf-8")
            self._write(self.root, "registry/codes.toml", SAMPLE_CODES_TOML)

        # 4. Missing entry source file.
        missing_source_toml = SAMPLE_CODES_TOML.replace(
            'source = "python/caliper/agent/session.py"',
            'source = "python/caliper/agent/missing_file.py"',
        )
        self._write(self.root, "registry/codes.toml", missing_source_toml)
        code, _, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
        self.assertEqual(code, 0, stderr)
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
        self.assertEqual(code, 1)
        self.assertIn(
            "python/caliper/agent/missing_file.py: source file is missing",
            stderr,
        )

    def test_scanner_unregistered_literals_across_all_scan_dirs(self):
        code, _, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
        self.assertEqual(code, 0, stderr)

        cases = (
            ("src/new_err.cpp", 'const char* e = "blueprint.unregistered_cpp";\n', "blueprint", "blueprint.unregistered_cpp"),
            ("src/raw_err.cpp", 'const char* e = R"(blueprint.unregistered_raw)";\n', "blueprint", "blueprint.unregistered_raw"),
            ("python/caliper/new_err.py", 'CODE = "agent.unregistered_py"\n', "agent", "agent.unregistered_py"),
            ("python/src/binding_err.cpp", 'const char* e = "blueprint.unregistered_pysrc";\n', "blueprint", "blueprint.unregistered_pysrc"),
            ("web/src/new_err.ts", "export const ERR = 'blueprint.unregistered_ts';\n", "blueprint", "blueprint.unregistered_ts"),
            ("web/src/tpl_err.ts", "export const ERR = `agent.unregistered_tpl`;\n", "agent", "agent.unregistered_tpl"),
            ("web/wasm/src/wasm_err.cpp", 'const char* e = "blueprint.unregistered_wasm";\n', "blueprint", "blueprint.unregistered_wasm"),
        )
        for rel_path, content, prefix, code_lit in cases:
            with self.subTest(file=rel_path):
                target = self._write(self.root, rel_path, content)
                try:
                    code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
                    self.assertEqual(code, 1)
                    self.assertIn(
                        f"{rel_path}: unregistered code literal {code_lit!r} "
                        f"under prefix '{prefix}.*' "
                        "(add an entry or false_positives reason in registry/codes.toml)",
                        stderr,
                    )
                finally:
                    target.unlink()

    def test_scanner_exemptions_comments_tests_extensions_commands_and_false_positives(self):
        code, _, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
        self.assertEqual(code, 0, stderr)

        # Command table exempts command names sharing a registered prefix.
        self._write(
            self.root,
            "src/builder/commands/command_table.json",
            json.dumps(
                {
                    "version": 1,
                    "commands": [
                        {"name": "blueprint.apply"},
                        {"name": "agent.ping"},
                    ],
                }
            ),
        )

        # Comments, unknown prefixes, file extensions, commands, and non-matching literals are ignored.
        self._write(
            self.root,
            "src/clean.cpp",
            """\
// "blueprint.in_line_comment"
/* "blueprint.in_block_comment" */
const char* cmd = "blueprint.apply";
const char* ext1 = "blueprint.json";
const char* ext2 = "blueprint.toml";
const char* ext3 = "blueprint.cpp";
const char* ext4 = "blueprint.cmake";
const char* ext5 = "agent.wgsl";
const char* unknown_pfx = "other.not_a_prefix";
const char* three_part = "blueprint.a.b";
const char* trailing_dot = "blueprint.";
const char* uppercase = "blueprint.BadCase";
""",
        )
        self._write(
            self.root,
            "python/caliper/clean.py",
            '''\
"""Docstring mentioning "agent.in_docstring" is ignored."""
# "agent.in_comment"
CMD = "agent.ping"
EXT = "agent.parquet"
''',
        )
        self._write(
            self.root,
            "web/src/clean.ts",
            """\
// 'blueprint.ts_comment'
/* 'agent.ts_block_comment' */
export const EXT = 'blueprint.ts';
export const FILE = 'agent.png';
""",
        )

        # Skipped directories and files must not be scanned.
        self._write(self.root, "src/builder/blueprint/tests/test_validate.cpp", 'const char* x = "blueprint.test_only";\n')
        self._write(self.root, "python/caliper/tests/test_agent.py", 'X = "agent.test_only"\n')
        self._write(self.root, "python/tests/test_outside.py", 'X = "agent.outside_scan_dir"\n')
        self._write(self.root, "python/caliper/__pycache__/cached.py", 'X = "agent.pycache_ignored"\n')
        self._write(self.root, "web/src/node_modules/pkg/index.js", 'const x = "blueprint.nm_ignored";\n')
        self._write(self.root, "python/caliper/_web/bundle.js", 'const x = "blueprint.web_bundle_ignored";\n')
        self._write(self.root, "src/generated.inc", 'const char* x = "blueprint.inc_ignored";\n')
        self._write(self.root, "src/host/names_gen.h", 'const char* x = "blueprint.names_gen_ignored";\n')
        self._write(self.root, "src/host/env_gen.h", 'const char* x = "blueprint.env_gen_ignored";\n')
        self._write(self.root, "python/caliper/_env_gen.py", 'X = "agent.env_gen_ignored"\n')
        self._write(self.root, "web/src/env.gen.ts", 'export const X = "blueprint.env_gen_ignored";\n')

        code, stdout, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stderr, "")
        self.assertNotIn("allow-listed non-code literal", stdout)

        # Allow-listed false_positives literal passes --check and prints summary to stdout.
        self._write(
            self.root,
            "src/field_paths.cpp",
            'const char* p1 = "blueprint.title";\n'
            'const char* p2 = "blueprint.title";\n',
        )
        code, stdout, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
        self.assertEqual(code, 0, stderr)
        self.assertNotIn("allow-listed non-code literal", stdout)

        code, stdout, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stderr, "")
        self.assertIn(
            "codes: reported 1 allow-listed non-code literal(s): blueprint.title",
            stdout,
        )

    def test_scanner_rejects_unbound_raw_code_literals_and_allows_value_captured_copies(self):
        code, _, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
        self.assertEqual(code, 0, stderr)

        expected_hint = (
            f"should use generated constant from {registry_codes.CODES_HEADER_REL}, "
            f"{registry_codes.CODES_PYTHON_REL}, or {registry_codes.CODES_TS_REL}"
        )

        # 1. Raw active or retired registered code literals in unlisted production files fail.
        unlisted_cases = (
            ("src/unbound_cpp.cpp", 'const char* c = "blueprint.bad_binding";\n', "blueprint.bad_binding"),
            ("src/unbound_retired.cpp", 'const char* c = "blueprint.unsupported_control";\n', "blueprint.unsupported_control"),
            ("src/unbound_legacy.cpp", 'const char* c = "legacy.old_format";\n', "legacy.old_format"),
            ("python/caliper/unbound_py.py", 'CODE = "agent.offline"\n', "agent.offline"),
            ("web/src/unbound_ts.ts", "export const CODE = 'blueprint.unknown_key';\n", "blueprint.unknown_key"),
        )
        for rel_path, content, code_lit in unlisted_cases:
            with self.subTest(unlisted=rel_path):
                target = self._write(self.root, rel_path, content)
                try:
                    code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
                    self.assertEqual(code, 1)
                    self.assertIn(
                        f"{rel_path}: raw code literal {code_lit!r} {expected_hint}",
                        stderr,
                    )
                finally:
                    target.unlink()

        # Raw registered literals in tests/ directories stay exempted.
        test_only = self._write(
            self.root,
            "src/builder/blueprint/tests/test_codes_usage.cpp",
            'const char* ok = "blueprint.bad_binding";\n'
            'const char* retired_ok = "blueprint.unsupported_control";\n',
        )
        try:
            code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
            self.assertEqual(code, 0, stderr)
        finally:
            test_only.unlink()

        # 2. Bound presence-only copies pass with constants and reject raw literals in the same file.
        bound_toml = r"""schema_version = 1

[prefixes.blueprint]
title = "Blueprint Validation"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [
    { file = "src/builder/blueprint/validate.cpp", pattern = '\bcaliper_codes::kPrefixBlueprint\b' },
]

[prefixes.agent]
title = "Widget Agent Runtime"
summary = "Widget agent codes."
source = "python/caliper/agent/session.py"
status = "active"
copies = []

[entries."blueprint.bad_binding"]
summary = "Bad binding."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [
    { file = "src/builder/blueprint/validate.cpp", pattern = '\bcaliper_codes::kBlueprintBadBinding\b' },
    { file = "web/src/page.ts", pattern = '\bBLUEPRINT_BAD_BINDING\b' },
]

[entries."blueprint.unknown_key"]
summary = "Unknown key verified in place via unnamed capture group."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [
    { file = "src/builder/blueprint/validate.cpp", pattern = '"(blueprint\.unknown_key)"' },
]

[entries."agent.offline"]
summary = "Agent offline."
source = "python/caliper/agent/session.py"
status = "active"
copies = [
    { file = "python/caliper/agent/session.py", pattern = '\bAGENT_OFFLINE\b' },
]
"""
        self._write(self.root, "registry/codes.toml", bound_toml)
        self._write(
            self.root,
            "src/builder/blueprint/validate.cpp",
            'const char* pfx = caliper_codes::kPrefixBlueprint;\n'
            'const char* a = caliper_codes::kBlueprintBadBinding;\n'
            'const char* b = "blueprint.unknown_key";\n',
        )
        self._write(
            self.root,
            "python/caliper/agent/session.py",
            "from caliper._codes_gen import AGENT_OFFLINE\nCODE = AGENT_OFFLINE\n",
        )
        self._write(
            self.root,
            "web/src/page.ts",
            "import { BLUEPRINT_BAD_BINDING } from './codes.gen.js';\nexport const C = BLUEPRINT_BAD_BINDING;\n",
        )
        code, _, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
        self.assertEqual(code, 0, stderr)
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
        self.assertEqual(code, 0, stderr)

        # Reintroducing a raw literal in a presence-only bound file fails check_codes.
        presence_violations = (
            (
                "src/builder/blueprint/validate.cpp",
                'const char* pfx = caliper_codes::kPrefixBlueprint;\n'
                'const char* a = caliper_codes::kBlueprintBadBinding;\n'
                'const char* leaked = "blueprint.bad_binding";\n'
                'const char* b = "blueprint.unknown_key";\n',
                "blueprint.bad_binding",
            ),
            (
                "python/caliper/agent/session.py",
                'from caliper._codes_gen import AGENT_OFFLINE\nCODE = AGENT_OFFLINE\nLEAK = "agent.offline"\n',
                "agent.offline",
            ),
            (
                "web/src/page.ts",
                "import { BLUEPRINT_BAD_BINDING } from './codes.gen.js';\n"
                "export const C = BLUEPRINT_BAD_BINDING;\n"
                "export const LEAK = 'blueprint.bad_binding';\n",
                "blueprint.bad_binding",
            ),
        )
        for rel_path, leaky_content, code_lit in presence_violations:
            with self.subTest(presence_file=rel_path):
                path = self.root / rel_path
                original = path.read_text(encoding="utf-8")
                try:
                    path.write_text(leaky_content, encoding="utf-8")
                    code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
                    self.assertEqual(code, 1)
                    self.assertIn(
                        f"{rel_path}: raw code literal {code_lit!r} {expected_hint}",
                        stderr,
                    )
                finally:
                    path.write_text(original, encoding="utf-8")

        # Unnamed capture group exempts validate.cpp, but NOT another unlisted file.
        other_unknown = self._write(
            self.root,
            "src/builder/blueprint/other.cpp",
            'const char* c = "blueprint.unknown_key";\n',
        )
        try:
            code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
            self.assertEqual(code, 1)
            self.assertIn(
                f"src/builder/blueprint/other.cpp: raw code literal 'blueprint.unknown_key' {expected_hint}",
                stderr,
            )
        finally:
            other_unknown.unlink()

        # Partial capture (only major, no minor) does not count as full value capture.
        self.assertFalse(registry_codes._copy_captures_value(r'(?P<major>blueprint)\.bad_binding'))
        self.assertTrue(registry_codes._copy_captures_value(r'"(?P<value>blueprint\.bad_binding)"'))
        self.assertTrue(registry_codes._copy_captures_value(r'"(blueprint\.bad_binding)"'))
        self.assertFalse(registry_codes._copy_captures_value(r'\bcaliper_codes::kBlueprintBadBinding\b'))

    def test_validate_codes_bad_input_exits_two(self):
        def _build_toml(
            *,
            schema_version: str = "1",
            extra_top: str = "",
            prefixes_section: str | None = None,
            entries_section: str | None = None,
        ) -> str:
            prefixes = (
                prefixes_section
                if prefixes_section is not None
                else """\
[prefixes.blueprint]
title = "Blueprint Validation"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
"""
            )
            entries = (
                entries_section
                if entries_section is not None
                else """\
[entries."blueprint.bad_binding"]
summary = "Bad binding."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [
    { file = "src/builder/blueprint/validate.cpp", pattern = '"(?P<value>blueprint\\.bad_binding)"' },
]
"""
            )
            return f"schema_version = {schema_version}\n{extra_top}\n{prefixes}\n{entries}"

        bad_cases = {
            "wrong_schema_version": _build_toml(schema_version="2"),
            "bool_schema_version": _build_toml(schema_version="true"),
            "unknown_top_level_key": _build_toml(extra_top='extra = "bad"\n'),
            "missing_prefixes": _build_toml(prefixes_section=""),
            "empty_prefixes": _build_toml(prefixes_section="[prefixes]\n"),
            "non_table_prefixes": _build_toml(prefixes_section='prefixes = ["blueprint"]\n'),
            "missing_entries": _build_toml(entries_section=""),
            "empty_entries": _build_toml(entries_section="[entries]\n"),
            "non_table_entries": _build_toml(entries_section='entries = ["blueprint.bad_binding"]\n'),
            "non_table_false_positives": _build_toml(extra_top='false_positives = ["blueprint.title"]\n'),
            "bad_fp_key_no_dot": _build_toml(extra_top='[false_positives]\n"blueprint" = "No dot."\n'),
            "bad_fp_key_uppercase": _build_toml(extra_top='[false_positives]\n"Blueprint.title" = "Upper."\n'),
            "bad_fp_key_three_parts": _build_toml(extra_top='[false_positives]\n"blueprint.a.b" = "Three parts."\n'),
            "empty_fp_reason": _build_toml(extra_top='[false_positives]\n"blueprint.title" = "   "\n'),
            "non_string_fp_reason": _build_toml(extra_top='[false_positives]\n"blueprint.title" = 42\n'),
            "overlap_entries_and_false_positives": _build_toml(
                extra_top='[false_positives]\n"blueprint.bad_binding" = "Duplicate."\n'
            ),
            "bad_prefix_key_uppercase": _build_toml(
                prefixes_section="""\
[prefixes.Blueprint]
title = "Blueprint Validation"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
"""
            ),
            "bad_prefix_key_dot": _build_toml(
                prefixes_section="""\
[prefixes."blueprint.sub"]
title = "Blueprint Validation"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
"""
            ),
            "unknown_prefix_key": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "Blueprint Validation"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
typo = "bad"
"""
            ),
            "prefix_empty_title": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "   "
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
"""
            ),
            "prefix_multiline_title": _build_toml(
                prefixes_section='''\
[prefixes.blueprint]
title = """Line One
Line Two"""
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
'''
            ),
            "prefix_colon_title": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "Blueprint: Validation"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
"""
            ),
            "prefix_question_title": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "Blueprint Validation?"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
"""
            ),
            "prefix_leading_a": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "A Blueprint Domain"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
"""
            ),
            "prefix_leading_an": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "An Error Domain"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
"""
            ),
            "prefix_leading_the": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "The Blueprint Domain"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
"""
            ),
            "prefix_leading_your": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "Your Blueprint Domain"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
"""
            ),
            "prefix_bad_source_traversal": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "Blueprint Validation"
summary = "Blueprint validation codes."
source = "../outside.cpp"
status = "active"
copies = []
"""
            ),
            "prefix_bad_source_absolute": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "Blueprint Validation"
summary = "Blueprint validation codes."
source = "/etc/passwd"
status = "active"
copies = []
"""
            ),
            "prefix_retired_without_replaced_by": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "Blueprint Validation"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []

[prefixes.old]
title = "Old Domain"
summary = "Old codes."
source = "src/builder/blueprint/validate.cpp"
status = "retired"
copies = []
"""
            ),
            "prefix_active_without_active_entries": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "Blueprint Validation"
summary = "Blueprint validation codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []

[prefixes.orphan]
title = "Orphan Domain"
summary = "Has no active entries."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
""",
                entries_section="""\
[entries."blueprint.bad_binding"]
summary = "Bad binding."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [
    { file = "src/builder/blueprint/validate.cpp", pattern = '"(?P<value>blueprint\\.bad_binding)"' },
]

[entries."orphan.retired_only"]
summary = "Retired entry does not keep orphan active."
source = "src/builder/blueprint/validate.cpp"
status = "retired"
replaced_by = "blueprint.bad_binding"
copies = []
""",
            ),
            "bad_entry_key_no_dot": _build_toml(
                entries_section="""\
[entries.blueprint_bad]
summary = "Missing dot."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
"""
            ),
            "bad_entry_key_three_parts": _build_toml(
                entries_section="""\
[entries."blueprint.a.b"]
summary = "Three parts."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
"""
            ),
            "bad_entry_key_uppercase": _build_toml(
                entries_section="""\
[entries."blueprint.BadKey"]
summary = "Uppercase reason."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
"""
            ),
            "bad_entry_key_digit_reason": _build_toml(
                entries_section="""\
[entries."blueprint.404"]
summary = "Numeric reason."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
"""
            ),
            "unknown_entry_key": _build_toml(
                entries_section="""\
[entries."blueprint.bad_binding"]
summary = "Bad binding."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
extra_field = "oops"
"""
            ),
            "entry_undeclared_prefix": _build_toml(
                entries_section="""\
[entries."undeclared.bad_binding"]
summary = "Prefix missing from [prefixes]."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
"""
            ),
            "active_entry_under_retired_prefix": _build_toml(
                prefixes_section="""\
[prefixes.blueprint]
title = "Blueprint Validation"
summary = "Retired prefix."
source = "src/builder/blueprint/validate.cpp"
status = "retired"
replaced_by = "other"
copies = []
"""
            ),
            "entry_bad_source_traversal": _build_toml(
                entries_section="""\
[entries."blueprint.bad_binding"]
summary = "Bad binding."
source = "../outside.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
"""
            ),
            "active_entry_empty_copies": _build_toml(
                entries_section="""\
[entries."blueprint.bad_binding"]
summary = "Bad binding."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
"""
            ),
            "retired_entry_without_replaced_by": _build_toml(
                entries_section="""\
[entries."blueprint.bad_binding"]
summary = "Bad binding."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]

[entries."blueprint.old_code"]
summary = "Old code."
source = "src/builder/blueprint/validate.cpp"
status = "retired"
copies = []
"""
            ),
            "active_entry_with_replaced_by": _build_toml(
                entries_section="""\
[entries."blueprint.bad_binding"]
summary = "Bad binding."
source = "src/builder/blueprint/validate.cpp"
status = "active"
replaced_by = "blueprint.other"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
"""
            ),
            "entry_cpp_const_collision_boundary": _build_toml(
                prefixes_section="""\
[prefixes.foo]
title = "Foo Domain"
summary = "Foo codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []

[prefixes.foo_bar]
title = "Foo Bar Domain"
summary = "Foo bar codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
""",
                entries_section="""\
[entries."foo.bar_baz"]
summary = "First code."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]

[entries."foo_bar.baz"]
summary = "Collides in kFooBarBaz and FOO_BAR_BAZ."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
""",
            ),
            "entry_cpp_const_collision_digits": _build_toml(
                entries_section="""\
[entries."blueprint.a_1"]
summary = "First code with underscore before digit."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]

[entries."blueprint.a1"]
summary = "Collides in C++ constant kBlueprintA1."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
"""
            ),
            "entry_upper_const_collision": _build_toml(
                entries_section="""\
[entries."blueprint.a_b"]
summary = "First code."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]

[entries."blueprint.a__b"]
summary = "Collides in constant name."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
"""
            ),
            "prefix_cpp_const_collision_digits": _build_toml(
                prefixes_section="""\
[prefixes.a_1]
title = "Alpha One Domain"
summary = "First prefix."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []

[prefixes.a1]
title = "Alpha One Compact Domain"
summary = "Collides in C++ constant kPrefixA1."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
""",
                entries_section="""\
[entries."a_1.err"]
summary = "First code."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]

[entries."a1.err"]
summary = "Second code."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
""",
            ),
            "prefix_upper_const_collision": _build_toml(
                prefixes_section="""\
[prefixes.a_b]
title = "Alpha Beta Domain"
summary = "First prefix."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []

[prefixes.a__b]
title = "Alpha Double Beta Domain"
summary = "Collides in kPrefixAB and PREFIX_A_B."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
""",
                entries_section="""\
[entries."a_b.err"]
summary = "First code."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]

[entries."a__b.err"]
summary = "Second code."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
""",
            ),
            "prefix_entry_cpp_and_upper_collision": _build_toml(
                prefixes_section="""\
[prefixes.acp]
title = "ACP Transport"
summary = "ACP codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []

[prefixes.prefix]
title = "Prefix Domain"
summary = "Prefix codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
""",
                entries_section="""\
[entries."acp.failed"]
summary = "ACP failure."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]

[entries."prefix.acp"]
summary = "Collides with active prefix acp in kPrefixAcp and PREFIX_ACP."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
""",
            ),
            "prefix_entry_cpp_only_collision": _build_toml(
                prefixes_section="""\
[prefixes.a_1]
title = "Alpha One Domain"
summary = "Alpha one codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []

[prefixes.prefix]
title = "Prefix Domain"
summary = "Prefix codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []
""",
                entries_section="""\
[entries."a_1.failed"]
summary = "Alpha one failure."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]

[entries."prefix.a1"]
summary = "Collides with active prefix a_1 in C++ constant kPrefixA1."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
""",
            ),
        }

        for case_name, toml_text in bad_cases.items():
            with self.subTest(case=case_name):
                self._write(self.root, "registry/codes.toml", toml_text)
                code, _, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
                self.assertEqual(
                    code,
                    2,
                    f"{case_name}: expected exit 2, got {code}; stderr={stderr!r}",
                )
                self.assertIn("registry: ", stderr)

    def test_codes_skip_rel_files_excludes_generated_files_from_scanners(self):
        targets = (
            registry_codes.CODES_HEADER_REL,
            registry_codes.CODES_PYTHON_REL,
            registry_codes.CODES_TS_REL,
        )
        for rel in targets:
            self.assertIn(rel, registry.ENV_SKIP_REL_FILES)

        # Seed generated code file paths with unregistered code literals, allow-listed false
        # positives, and unregistered env vars to confirm every scanner ignores them.
        self._write(
            self.root,
            registry_codes.CODES_HEADER_REL,
            'inline constexpr char kBad[] = "blueprint.unregistered_gen";\n'
            'inline constexpr char kFp[] = "blueprint.title";\n'
            'inline constexpr char kEnv[] = "CALIPER_UNREGISTERED_GEN";\n',
        )
        self._write(
            self.root,
            registry_codes.CODES_PYTHON_REL,
            'BAD = "agent.unregistered_gen"\n'
            'FP = "blueprint.title"\n'
            'ENV = "CALIPER_UNREGISTERED_GEN"\n',
        )
        self._write(
            self.root,
            registry_codes.CODES_TS_REL,
            'export const BAD = "blueprint.unregistered_gen";\n'
            'export const FP = "blueprint.title";\n'
            'export const ENV = "CALIPER_UNREGISTERED_GEN";\n',
        )

        scanned_codes_rels = {rel for _, rel in registry_codes._iter_codes_scan_files(self.root)}
        scanned_env_rels = {rel for _, rel in registry._iter_env_scan_files(self.root)}
        scanned_retired_rels = {rel for _, rel in registry._iter_retired_code_files(self.root)}
        for rel in targets:
            self.assertNotIn(rel, scanned_codes_rels)
            self.assertNotIn(rel, scanned_env_rels)
            self.assertNotIn(rel, scanned_retired_rels)

        scanned_literals = dict(registry_codes._scan_code_literals(self.root))
        for rel in targets:
            self.assertNotIn(rel, scanned_literals)

        data = registry.load_registry(self.root, "codes")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            issues = registry_codes.check_codes(self.root, data)
        self.assertEqual(issues, [])
        self.assertEqual(stdout.getvalue(), "")

        # Regenerate real files and verify --check codes stays clean with zero FP noise.
        code, _, stderr = self._run_main(["--root", str(self.root), "--write", "codes"])
        self.assertEqual(code, 0, stderr)
        code, stdout_text, stderr = self._run_main(["--root", str(self.root), "--check", "codes"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stderr, "")
        self.assertNotIn("allow-listed non-code literal", stdout_text)

    def test_retired_entry_does_not_collide_with_active_const_names(self):
        retired_dup_toml = """\
schema_version = 1

[prefixes.foo]
title = "Foo Domain"
summary = "Foo codes."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []

[prefixes.foo_bar]
title = "Foo Bar Domain"
summary = "Retired domain."
source = "src/builder/blueprint/validate.cpp"
status = "retired"
replaced_by = "foo"
copies = []

[prefixes.prefix]
title = "Prefix Domain"
summary = "Active domain whose entry matches retired prefix name."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = []

[entries."foo.bar_baz"]
summary = "Active code."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]

[entries."foo_bar.baz"]
summary = "Retired alias that is not emitted as an active constant."
source = "src/builder/blueprint/validate.cpp"
status = "retired"
replaced_by = "foo.bar_baz"
copies = []

[entries."prefix.foo_bar"]
summary = "Active entry allowed because foo_bar prefix is retired."
source = "src/builder/blueprint/validate.cpp"
status = "active"
copies = [{ file = "src/builder/blueprint/validate.cpp", pattern = "blueprint" }]
"""
        registry_codes.validate_codes(tomllib.loads(retired_dup_toml))


if __name__ == "__main__":
    unittest.main()
