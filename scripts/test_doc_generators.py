"""Unit tests for generate_mcp_reference.py, generate_piece_reference.py, generate_packages_reference.py, and generate_examples_docs.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_examples_docs as gen_examples
import generate_mcp_reference as gen_mcp
import generate_packages_reference as gen_pkgs
import generate_piece_reference as gen_piece
import registry_examples


class McpGeneratorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        table = {
            "version": 0,
            "commands": [
                {
                    "name": "app.info",
                    "agents": True,
                    "effect": "read",
                    "mutates": False,
                    "destructive": False,
                    "frame_thread": False,
                    "args": {"type": "object", "properties": {}, "required": []},
                    "result": {"type": "object", "properties": {"host": {"type": "string"}}},
                    "summary": "Return host info.",
                },
                {
                    "name": "history.undo",
                    "agents": False,
                    "effect": "edit",
                    "mutates": True,
                    "destructive": False,
                    "frame_thread": False,
                    "args": {"type": "object", "properties": {}, "required": []},
                    "result": {"type": "object", "properties": {}},
                    "summary": "Undo last step.",
                },
            ],
        }
        p = self.root / gen_mcp.TABLE_REL
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(table), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_write_and_check_passes(self):
        problems, rendered = gen_mcp.run(self.root, write=True)
        self.assertEqual(problems, [])
        self.assertIn("`app_info`", rendered)
        self.assertIn("`history.undo`", rendered)
        self.assertIn("caliper-builder-command-table --write", rendered)
        self.assertIn("[Caliper MCP](../agents/mcp-server.md)", rendered)
        self.assertIn("[Caliper API](../agents/http-api.md)", rendered)
        self.assertNotIn("the host", gen_mcp.GROUP_INFO["events"][1])
        problems, _ = gen_mcp.run(self.root, write=False)
        self.assertEqual(problems, [])

    def test_drift_fails(self):
        gen_mcp.run(self.root, write=True)
        out = self.root / gen_mcp.OUTPUT_REL
        out.write_text("changed\n", encoding="utf-8")
        problems, _ = gen_mcp.run(self.root, write=False)
        self.assertTrue(any("out of date" in p for p in problems), problems)


class PieceGeneratorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._write(
            gen_piece.PIECE_H_REL,
            """\
namespace piece_limits {
inline constexpr std::size_t kInputs = 8; // max inputs
}
inline constexpr std::array<const char*, 3> kPieceFiles{"common.wgsl", "derive.wgsl", "draw.wgsl"};
inline constexpr std::array<const char*, 2> kTensorDtypes{"f32", "i32"};
inline constexpr std::array<const char*, 1> kTextureFormats{"rgba8unorm"};
enum class InputKind { tensor, buffer };
""",
        )
        self._write(
            gen_piece.PIECES_H_REL,
            """\
inline constexpr const char* kPieceBadManifest = "piece.bad_manifest"; // invalid manifest
// ---- bind groups of a composed module
inline constexpr std::uint32_t kPreludeVersion = 1; // prelude version
""",
        )
        self._write(
            gen_piece.CHECKS_CPP_REL,
            'Verdict f() { return fail(kPieceBadManifest, "bad"); }\n',
        )
        defs = {k: {"type": "object", "required": [], "properties": {}} for k, _, _ in gen_piece.SCHEMA_SECTIONS}
        self._write(gen_piece.SCHEMA_REL, json.dumps({"$defs": defs}))
        self._write(gen_piece.UI_DEFS_REL, "declare canvas: {\n    drag: (id: string) -> (),\n}\n")

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, rel: str, text: str) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def test_write_and_check_passes(self):
        problems, rendered = gen_piece.run(self.root, write=True)
        self.assertEqual(problems, [])
        self.assertIn("`piece.bad_manifest`", rendered)
        self.assertIn("caliper-blueprint-v4.schema.json", rendered)
        problems, _ = gen_piece.run(self.root, write=False)
        self.assertEqual(problems, [])

    def test_call_card_overloads_furniture_and_drift(self):
        self._write(gen_piece.UI_DEFS_REL, """export type AxisModule = {
    read draw_x: (lo: number, hi: number) -> (),
}
declare canvas: {
    image: ((source: string) -> ())
        & ((values: { number }) -> ()),
}
declare axis: AxisModule
""")
        problems, _ = gen_piece.run(self.root, write=True)
        self.assertEqual(problems, [])
        card = (self.root / gen_piece.CALL_CARD_REL).read_text()
        self.assertIn("`canvas.image()`", card)
        self.assertIn("& ((values: { number }) -> ())", card)
        self.assertIn("`axis.draw_x()`", card)
        self._write(gen_piece.UI_DEFS_REL, "declare canvas: {\n    new_call: () -> (),\n}\n")
        problems, _ = gen_piece.run(self.root, write=False)
        self.assertTrue(any(gen_piece.CALL_CARD_REL in problem for problem in problems), problems)

    def test_undocumented_check_code_fails(self):
        self._write(gen_piece.CHECKS_CPP_REL, 'Verdict f() { return fail(kPieceMystery, "bad"); }\n')
        problems, _ = gen_piece.run(self.root, write=True)
        self.assertTrue(any("kPieceMystery" in p for p in problems), problems)

    def test_parse_pieces_h_resolves_caliper_codes_bindings(self):
        codes_h_text = """\
// caliper_codes.gen.h: canonical refusal, error, and diagnostic code constants.
#pragma once

namespace caliper_codes {

inline constexpr char kPrefixPiece[] = "piece.";
inline constexpr char kPrefixProgram[] = "program.";

inline constexpr char kPieceBadManifest[] = "piece.bad_manifest";
inline constexpr char kProgramDrawTimeout[] = "program.draw_timeout";

}  // namespace caliper_codes
"""
        pieces_h_text = """\
// Invalid manifest entry.
inline constexpr const char* kPieceBadManifest = caliper_codes::kPieceBadManifest;
inline constexpr const char* kProgramDrawTimeout = ::caliper_codes::kProgramDrawTimeout; // frame timed out
inline constexpr const char* kPieceLiteral = "piece.literal_ok"; // literal fallback
// ---- bind groups of a composed module
inline constexpr std::uint32_t kPreludeVersion = 1; // prelude version
"""
        codes_map = gen_piece.parse_codes_gen_h(codes_h_text)
        codes, bindings = gen_piece.parse_pieces_h(pieces_h_text, codes_map=codes_map)
        self.assertEqual(
            codes,
            [
                ("kPieceBadManifest", "piece.bad_manifest", "Invalid manifest entry."),
                ("kProgramDrawTimeout", "program.draw_timeout", "frame timed out"),
                ("kPieceLiteral", "piece.literal_ok", "literal fallback"),
            ],
        )
        self.assertEqual(bindings, [("kPreludeVersion", "1", "prelude version")])

        # End-to-end run() resolves caliper_codes::k* from src/caliper_codes.gen.h.
        self._write(gen_piece.CODES_H_REL, codes_h_text)
        self._write(gen_piece.PIECES_H_REL, pieces_h_text)
        problems, rendered = gen_piece.run(self.root, write=True)
        self.assertEqual(problems, [])
        self.assertIn("| `piece.bad_manifest` | `kPieceBadManifest` | Manifest check | Invalid manifest entry. |", rendered)
        self.assertIn("| `program.draw_timeout` | `kProgramDrawTimeout` | Host runtime | frame timed out |", rendered)
        self.assertIn("| `piece.literal_ok` | `kPieceLiteral` | Composer and reflection | literal fallback |", rendered)

        # Offscreen text layout lint codes classify separately from static UI checks.
        self._write(
            gen_piece.PIECES_H_REL,
            """\
inline constexpr const char* kPieceBadManifest = "piece.bad_manifest"; // invalid manifest
inline constexpr const char* kPieceUiLintEmptyPanel = "piece.ui_lint_empty_panel"; // empty panel
inline constexpr const char* kPieceUiLintTextClipped = "piece.ui_lint_text_clipped"; // clipped text
inline constexpr const char* kPieceUiLintTextOverlap = "piece.ui_lint_text_overlap"; // overlapping text
// ---- bind groups of a composed module
inline constexpr std::uint32_t kPreludeVersion = 1; // prelude version
""",
        )
        problems, rendered = gen_piece.run(self.root, write=True)
        self.assertEqual(problems, [])
        self.assertIn("| `piece.ui_lint_empty_panel` | `kPieceUiLintEmptyPanel` | UI static check | empty panel |", rendered)
        self.assertIn(
            "| `piece.ui_lint_text_clipped` | `kPieceUiLintTextClipped` | UI offscreen layout check | clipped text |",
            rendered,
        )
        self.assertIn(
            "| `piece.ui_lint_text_overlap` | `kPieceUiLintTextOverlap` | UI offscreen layout check | overlapping text |",
            rendered,
        )

        # Unresolved caliper_codes::k* constant fails cleanly in parse_pieces_h and run().
        self._write(
            gen_piece.PIECES_H_REL,
            "inline constexpr const char* kPieceBadManifest = caliper_codes::kPieceMissing;\n",
        )
        with self.assertRaisesRegex(ValueError, "caliper_codes::kPieceMissing"):
            gen_piece.parse_pieces_h(
                "inline constexpr const char* kPieceBadManifest = caliper_codes::kPieceMissing;\n",
                codes_map=codes_map,
            )
        problems, _ = gen_piece.run(self.root, write=False)
        self.assertTrue(any("caliper_codes::kPieceMissing" in p for p in problems), problems)


class PackagesGeneratorTest(unittest.TestCase):
    GLFW_SHA = "3d89365fdb7449487993515156cf81011dc6121c"
    DUCKDB_SHA = "069cc9f9b5be802405797faecc284961b07c70ef"
    TOKENS_SHA = "2ee7639ff8fb3cd0e0d7a846826f92e58e90fb99"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._write(
            gen_pkgs.PYPROJECT_REL,
            """\
[build-system]
requires = ["scikit-build-core>=0.10", "nanobind>=2"]

[project]
name = "caliper"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["numpy", "websockets", "Pillow"]

[project.optional-dependencies]
torch = ["torch"]
examples = ["torch", "torchvision"]
notebook = ["anywidget"]
interp = ["transformer-lens==3.9.0", "circuit-tracer @ git+https://github.com/decoderesearch/circuit-tracer.git@82996f144b3371ae858ea5713590d004c218f0c2"]
agent = ["pydantic-ai-slim[anthropic]>=2.68,<3"]
test = ["pytest>=8"]
docs = ["mkdocs==1.6.1"]

[project.scripts]
caliper-agent = "caliper.agent.cli:main"
""",
        )
        self._write(
            gen_pkgs.GITMODULES_REL,
            """\
[submodule "third_party/glfw"]
\tpath = third_party/glfw
\turl = https://github.com/glfw/glfw.git

[submodule "third_party/duckdb"]
\tpath = third_party/duckdb
\turl = https://github.com/duckdb/duckdb.git
\tbranch = v1.5-variegata
""",
        )
        self._write(
            gen_pkgs.CMAKE_DEPS_REL,
            f"""\
set(CALIPER_TOMLPLUSPLUS_TAG v3.4.0)
set(CALIPER_NLOHMANN_JSON_VERSION 3.11.3)
set(CALIPER_NLOHMANN_JSON_SHA256 d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d)
set(CALIPER_DOCTEST_TAG v2.4.11)
set(STERNBILD_TOKENS_REPOSITORY https://github.com/AhmedKhan-GH/organization.git)
set(STERNBILD_TOKENS_TAG design-v2.1.0)
set(STERNBILD_TOKENS_COMMIT {self.TOKENS_SHA})

FetchContent_Declare(tomlplusplus
    GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
    GIT_TAG ${{CALIPER_TOMLPLUSPLUS_TAG}})
FetchContent_Declare(nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v${{CALIPER_NLOHMANN_JSON_VERSION}}/json.tar.xz
    URL_HASH SHA256=${{CALIPER_NLOHMANN_JSON_SHA256}})
FetchContent_Declare(doctest
    GIT_REPOSITORY https://github.com/doctest/doctest.git
    GIT_TAG ${{CALIPER_DOCTEST_TAG}})
FetchContent_Declare(sternbild_tokens
    GIT_REPOSITORY ${{STERNBILD_TOKENS_REPOSITORY}}
    GIT_TAG ${{STERNBILD_TOKENS_COMMIT}}
    SOURCE_SUBDIR packages/sternbild-tokens-c)
set(_VK_TAG "vulkan-sdk-1.3.290.0")
FetchContent_Declare(zlib
    URL https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz)
FetchContent_Declare(curl
    URL https://github.com/curl/curl/releases/download/curl-8_11_1/curl-8.11.1.tar.gz)
FetchContent_Declare(vulkan-headers
    URL https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/${{_VK_TAG}}.tar.gz)

set(PYTORCH_VARIANT "cu124")
set(PYTORCH_VARIANT "cpu")
set(PYTORCH_VERSION "2.5.1")
set(PYTORCH_URL "https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-${{PYTORCH_VERSION}}.zip")
set(PYTORCH_URL "https://download.pytorch.org/libtorch/${{PYTORCH_VARIANT}}/libtorch-win-shared-with-deps-${{PYTORCH_VERSION}}%2B${{PYTORCH_VARIANT}}.zip")
""",
        )
        self._write(
            gen_pkgs.WEB_PACKAGE_REL,
            json.dumps(
                {
                    "name": "@caliper/view",
                    "version": "0.1.0",
                    "devDependencies": {
                        "@playwright/test": "1.65.0",
                        "typescript": "7.0.2",
                    },
                }
            ),
        )
        self._write(gen_pkgs.EMSCRIPTEN_VERSION_REL, "6.0.13\n")
        self._write(
            gen_pkgs.VERSIONS_REL,
            """\
schema_version = 1

[entries.cpp_package]
title = "Caliper C++"
value = "0.1.0"
""",
        )
        self._init_git_with_uninitialized_submodules()

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, rel: str, text: str) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def _init_git_with_uninitialized_submodules(self) -> None:
        subprocess.run(["git", "-C", str(self.root), "init", "-q"], check=True)
        # Register gitlinks in the index with empty working directories, matching CI actions/checkout.
        for path, sha in (
            ("third_party/glfw", self.GLFW_SHA),
            ("third_party/duckdb", self.DUCKDB_SHA),
        ):
            (self.root / path).mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(self.root),
                    "update-index",
                    "--add",
                    "--cacheinfo",
                    f"160000,{sha},{path}",
                ],
                check=True,
            )

    def test_generate_on_uninitialized_submodules(self):
        problems, rendered = gen_pkgs.generate(self.root)
        self.assertEqual(problems, [])
        self.assertIn(
            "<!-- Generated at MkDocs build time by scripts/generate_packages_reference.py. -->",
            rendered,
        )
        self.assertIn("## Shipped Packages", rendered)
        self.assertIn("## External Dependencies", rendered)
        self.assertIn("`caliper[examples]` | Users", rendered)
        self.assertIn("`caliper[test]` | **Contributors only**", rendered)
        self.assertIn("`caliper[docs]` | **Contributors only**", rendered)
        self.assertIn("| Caliper App | `caliper`, `caliper-mcp`", rendered)
        self.assertIn("| Caliper JS |", rendered)
        self.assertIn(
            "| Caliper C++ | `Caliper` (`libcaliper_cpp`, `--component cpp`), `caliper-embed` (`libcaliper_embed`, `--component embed`) | `0.1.0` (`Caliper`), ABI v2 (`caliper-embed`) |",
            rendered,
        )
        self.assertIn("`Caliper::Caliper`, `Caliper::Embed`, `caliper::embed` (`include/caliper/embed.h`)", rendered)
        self.assertIn("| Caliper SDK | `caliper-sdk`", rendered)
        self.assertIn("[Caliper Py Reference](../python/caliper-lib-api.md)", rendered)
        self.assertIn("[Caliper Viewer](../python/viewer.md)", rendered)
        self.assertIn("[Caliper JS Elements](../web/browser-elements.md)", rendered)
        self.assertIn("[Caliper C++](../cpp/index.md)", rendered)
        self.assertIn("[Program Embedding](../cpp/program-embedding.md)", rendered)
        self.assertIn("[Caliper SDK Package](../instruments/sdk-package.md)", rendered)
        self.assertIn("`caliper_add_instrument()`", rendered)
        self.assertIn("`caliper-agent` (`caliper.agent.cli:main`)", rendered)
        self.assertIn("`python -m caliper.examples.mnist`", rendered)
        self.assertNotIn("caliper_agent", rendered)
        self.assertNotIn("examples/mnist/train.py", rendered)
        self.assertIn(f"`{self.GLFW_SHA}`", rendered)
        self.assertIn(f"`{self.DUCKDB_SHA}` (branch `v1.5-variegata`)", rendered)
        self.assertIn("`design-v2.1.0` (commit `%s`)" % self.TOKENS_SHA, rendered)
        self.assertIn("`v3.11.3` (`SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d`)", rendered)
        self.assertIn("`8.11.1` (tag `curl-8_11_1`)", rendered)
        self.assertIn("`vulkan-sdk-1.3.290.0`", rendered)
        self.assertIn("libtorch-macos-arm64-2.5.1.zip", rendered)
        self.assertIn("`@playwright/test`", rendered)
        self.assertIn("`6.0.13`", rendered)
        self.assertFalse((self.root / "docs" / gen_pkgs.PAGE_REL).exists())

    def test_cli_validates_and_prints_stdout(self):
        proc = subprocess.run(
            [sys.executable, str(HERE / "generate_packages_reference.py"), "--root", str(self.root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        proc_out = subprocess.run(
            [sys.executable, str(HERE / "generate_packages_reference.py"), "--root", str(self.root), "--stdout"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_out.returncode, 0, proc_out.stderr)
        self.assertIn("# Packages and Dependencies", proc_out.stdout)

    def test_unresolved_cmake_pin_fails(self):
        self._write(
            gen_pkgs.CMAKE_DEPS_REL,
            """\
FetchContent_Declare(tomlplusplus
    GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
    GIT_TAG ${MISSING_TAG_VAR})
set(PYTORCH_VERSION "2.5.1")
set(PYTORCH_URL "https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-${PYTORCH_VERSION}.zip")
""",
        )
        problems, _ = gen_pkgs.generate(self.root)
        self.assertTrue(any("unresolved CMake variable" in p for p in problems), problems)

    def test_unparseable_url_pin_and_missing_pytorch_version_fail(self):
        self._write(
            gen_pkgs.CMAKE_DEPS_REL,
            """\
FetchContent_Declare(mystery
    URL https://example.com/download/latest.tar.gz)
""",
        )
        problems, _ = gen_pkgs.generate(self.root)
        self.assertTrue(any("cannot parse version or tag pin" in p for p in problems), problems)
        self.assertTrue(any("PYTORCH_VERSION not found" in p for p in problems), problems)

    def test_missing_submodule_commit_fails(self):
        # Create a non-git directory where no gitlink or .git exists for submodules.
        with tempfile.TemporaryDirectory() as plain_tmp:
            plain = Path(plain_tmp)
            for rel in (
                gen_pkgs.PYPROJECT_REL,
                gen_pkgs.GITMODULES_REL,
                gen_pkgs.CMAKE_DEPS_REL,
                gen_pkgs.WEB_PACKAGE_REL,
                gen_pkgs.EMSCRIPTEN_VERSION_REL,
                gen_pkgs.VERSIONS_REL,
            ):
                dst = plain / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text((self.root / rel).read_text(encoding="utf-8"), encoding="utf-8")
            problems, _ = gen_pkgs.generate(plain)
            self.assertTrue(any("cannot resolve 40-char pinned commit" in p for p in problems), problems)

            # Fallback via local .git/HEAD works when not in a parent Git repo.
            for sub_path, sha in (
                ("third_party/glfw", self.GLFW_SHA),
                ("third_party/duckdb", self.DUCKDB_SHA),
            ):
                head_file = plain / sub_path / ".git" / "HEAD"
                head_file.parent.mkdir(parents=True, exist_ok=True)
                head_file.write_text(sha + "\n", encoding="utf-8")
            problems, rendered = gen_pkgs.generate(plain)
            self.assertEqual(problems, [])
            self.assertIn(f"`{self.GLFW_SHA}`", rendered)

    def test_invalid_emscripten_version_fails(self):
        self._write(gen_pkgs.EMSCRIPTEN_VERSION_REL, "not-a-version\n")
        problems, _ = gen_pkgs.generate(self.root)
        self.assertTrue(any("invalid Emscripten version" in p for p in problems), problems)

    def test_dynamic_cpp_package_version_from_versions_toml(self):
        self._write(
            gen_pkgs.VERSIONS_REL,
            """\
schema_version = 1

[entries.cpp_package]
title = "Caliper C++"
value = "0.2.3"
""",
        )
        problems, rendered = gen_pkgs.generate(self.root)
        self.assertEqual(problems, [])
        self.assertIn("`Caliper` CMake package (`0.2.3`, `--component cpp`)", rendered)
        self.assertIn("`0.2.3` (`Caliper`), ABI v2 (`caliper-embed`)", rendered)

        self._write(gen_pkgs.VERSIONS_REL, "schema_version = 1\n[entries]\n")
        problems, _ = gen_pkgs.generate(self.root)
        self.assertTrue(any("entries.cpp_package.value" in p for p in problems), problems)

    def test_dynamic_version_from_scikit_build_regex(self):
        self._write(
            gen_pkgs.PYPROJECT_REL,
            """\
[build-system]
requires = ["scikit-build-core>=0.10", "nanobind>=2"]

[project]
name = "caliper"
dynamic = ["version"]
requires-python = ">=3.12"
dependencies = ["numpy", "websockets", "Pillow"]

[project.optional-dependencies]
torch = ["torch"]
examples = ["torch", "torchvision"]
notebook = ["anywidget"]
interp = ["transformer-lens==3.9.0", "circuit-tracer @ git+https://github.com/decoderesearch/circuit-tracer.git@82996f144b3371ae858ea5713590d004c218f0c2"]
agent = ["pydantic-ai-slim[anthropic]>=2.68,<3"]
test = ["pytest>=8"]
docs = ["mkdocs==1.6.1"]

[project.scripts]
caliper-agent = "caliper_agent.cli:main"

[tool.scikit-build.metadata.version]
provider = "scikit_build_core.metadata.regex"
input = "python/caliper/_versions_gen.py"
regex = '^PYTHON_PACKAGE = "(?P<value>[^"]+)"$'
""",
        )

        # Missing input file fails cleanly.
        problems, _ = gen_pkgs.generate(self.root)
        self.assertTrue(any("does not exist" in p for p in problems), problems)

        # Input file without a matching line fails cleanly.
        self._write("python/caliper/_versions_gen.py", "ABI_EPOCH = 4\n")
        problems, _ = gen_pkgs.generate(self.root)
        self.assertTrue(any("did not match" in p for p in problems), problems)

        # Valid input file resolves the version cleanly.
        self._write(
            "python/caliper/_versions_gen.py",
            '# Generated\nPYTHON_PACKAGE = "0.2.5"\n',
        )
        problems, rendered = gen_pkgs.generate(self.root)
        self.assertEqual(problems, [])
        self.assertIn("`caliper` `0.2.5`", rendered)


class ExamplesDocsGeneratorTest(unittest.TestCase):
    COMMIT_A = "1111111111111111111111111111111111111111"
    COMMIT_B = "2222222222222222222222222222222222222222"
    COMMIT_C = "3333333333333333333333333333333333333333"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_text(self, rel: str, text: str) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def _write_bytes(self, rel: str, payload: bytes) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(payload)

    def test_live_repo_generates_index_and_circuit_trace(self):
        repo_root = HERE.parent
        entries = registry_examples.load_examples(repo_root)
        circuit = next(entry for entry in entries if entry["slug"] == "circuit-trace")

        problems, rendered_files, binary_assets = gen_examples.generate(repo_root)
        self.assertEqual(problems, [])
        self.assertIn(gen_examples.NAV_REL, rendered_files)
        self.assertIn(gen_examples.INDEX_REL, rendered_files)
        self.assertIn("examples/circuit-trace.md", rendered_files)

        poster_key = "examples/assets/circuit-trace.jpg"
        self.assertIn(poster_key, binary_assets)
        self.assertEqual(binary_assets[poster_key], (repo_root / circuit["media"]["poster"]).resolve())
        self.assertTrue(binary_assets[poster_key].is_file())

        nav_yml = rendered_files[gen_examples.NAV_REL]
        nav_lines = nav_yml.splitlines()
        self.assertEqual(
            nav_lines[1:5],
            [
                "nav:",
                "  - index.md",
                "  - MNIST: mnist.md",
                "  - Circuit Trace: circuit-trace.md",
            ],
        )

        index_md = rendered_files[gen_examples.INDEX_REL]
        self.assertTrue(index_md.startswith("---\nkind: index\n---\n"))
        self.assertIn("# Examples", index_md)
        self.assertIn("## Example Catalog", index_md)
        self.assertIn("[Installation](../introduction/installation.md)", index_md)
        self.assertIn("[MNIST Example](../instruments/mnist-example.md)", index_md)
        self.assertNotIn("### Grand Tour of MNIST", index_md)
        self.assertIn("Grand Tour of MNIST", index_md)
        self.assertLess(
            index_md.index("[MNIST](mnist.md)"),
            index_md.index("[Circuit Trace](circuit-trace.md)"),
        )
        self.assertIn(circuit["question"], index_md)
        self.assertIn(circuit["summary"], index_md)
        expected_tree_url = f"{circuit['repository']}/tree/{circuit['commit']}"
        expected_repo_link = f"[caliper-circuit-trace@{circuit['commit'][:8]}]({expected_tree_url})"
        self.assertIn(expected_repo_link, index_md)

        page_md = rendered_files["examples/circuit-trace.md"]
        self.assertIn("# Circuit Trace", page_md)
        self.assertIn("## Research Question", page_md)
        self.assertIn("## System Requirements", page_md)
        self.assertIn("## Execution Steps", page_md)
        self.assertIn(circuit["question"], page_md)
        self.assertIn(circuit["summary"], page_md)
        self.assertIn(f"`{circuit['id']}`", page_md)
        self.assertIn(f"`{circuit['commit']}`", page_md)
        self.assertIn(f"`{circuit['caliper_min']}`", page_md)
        self.assertIn(expected_repo_link, page_md)
        self.assertIn("[Installation](../introduction/installation.md)", page_md)
        self.assertIn("![Circuit Trace](assets/circuit-trace.jpg)", page_md)
        for req in circuit["requirements"]:
            self.assertIn(f"- {req}", page_md)
        for step in circuit["run_steps"]:
            self.assertIn(step["summary"], page_md)
            indented_cmd = "\n".join(f"    {ln}" for ln in step["command"].splitlines())
            self.assertIn(indented_cmd, page_md)

        try:
            from sternbild_docs import headings as sb_headings
        except ModuleNotFoundError:
            sb_headings = None
        if sb_headings is not None:
            for rel, content in rendered_files.items():
                if not rel.endswith(".md"):
                    continue
                tmp_md = self.root / rel
                tmp_md.parent.mkdir(parents=True, exist_ok=True)
                tmp_md.write_text(content, encoding="utf-8")
                for _, _, heading_text in sb_headings.headings(tmp_md):
                    self.assertIsNone(
                        sb_headings.judge(heading_text),
                        f"{rel}: heading {heading_text!r} broke Sternbild heading rule",
                    )

    def test_fixture_preserves_order_and_handles_optional_media(self):
        self._write_bytes("site/assets/examples/zeta.jpg", b"jpg-zeta")
        self._write_bytes("site/assets/examples/zeta.mp4", b"mp4-zeta")
        self._write_bytes("site/assets/examples/zeta.calrec", b"calrec-zeta")
        self._write_bytes("site/assets/examples/retired.png", b"png-retired")
        self._write_bytes("site/assets/examples/alpha.png", b"png-alpha")
        self._write_bytes("site/assets/examples/alpha.json", b"{}")
        self._write_text(
            registry_examples.EXAMPLES_TOML_REL,
            f"""\
schema_version = 1

[entries.zeta_demo]
id = "ai.caliperapp.zeta-demo"
title = "Zeta Demo"
question = "How does Zeta behave under intervention?"
summary = "Zeta traces layer projections during live runs."
repository = "https://example.org/org/zeta-demo"
commit = "{self.COMMIT_A}"
caliper_min = "0.2.0"
requirements = ["Python 3.12", "Caliper 0.2.0 or later"]
run_steps = [
    {{ summary = "Run Zeta.", command = "zeta --show" }},
]
media = {{ poster = "site/assets/examples/zeta.jpg", video = "site/assets/examples/zeta.mp4" }}
playback = "site/assets/examples/zeta.calrec"

[entries.retired_old]
id = "ai.caliperapp.retired-old"
title = "Retired Old"
question = "Legacy question?"
summary = "Retired entry."
repository = "https://example.org/org/retired-old"
commit = "{self.COMMIT_B}"
caliper_min = "0.1.0"
status = "retired"
replaced_by = "ai.caliperapp.alpha-demo"
requirements = ["Python 3.12"]
run_steps = [
    {{ summary = "Legacy.", command = "legacy" }},
]
media = {{ poster = "site/assets/examples/retired.png", video = "" }}

[entries.alpha_demo]
id = "ai.caliperapp.alpha-demo"
title = "Alpha Demo"
question = "How does Alpha separate clusters?"
summary = "Alpha projects embeddings into 3-D."
repository = "https://example.org/org/alpha-demo"
commit = "{self.COMMIT_C}"
caliper_min = "abcdef12"
requirements = ["Python 3.12"]
run_steps = [
    {{ summary = "Clone Alpha.", command = "git clone https://example.org/org/alpha-demo.git" }},
    {{ summary = "Run Alpha.", command = "alpha --run" }},
]
media = {{ poster = "site/assets/examples/alpha.png", video = "" }}
playback = "site/assets/examples/alpha.json"
""",
        )

        problems, rendered_files, binary_assets = gen_examples.generate(self.root)
        self.assertEqual(problems, [])
        self.assertEqual(
            set(rendered_files.keys()),
            {"examples/.nav.yml", "examples/index.md", "examples/zeta-demo.md", "examples/alpha-demo.md"},
        )
        self.assertEqual(
            set(binary_assets.keys()),
            {
                "examples/assets/zeta-demo.jpg",
                "examples/assets/zeta-demo-video.mp4",
                "examples/assets/zeta-demo.calrec",
                "examples/assets/alpha-demo.png",
                "examples/assets/alpha-demo.json",
            },
        )

        nav_yml = rendered_files[gen_examples.NAV_REL]
        self.assertNotIn("retired-old", nav_yml)
        self.assertLess(nav_yml.index("MNIST: mnist.md"), nav_yml.index("Zeta Demo: zeta-demo.md"))
        self.assertLess(nav_yml.index("Zeta Demo: zeta-demo.md"), nav_yml.index("Alpha Demo: alpha-demo.md"))

        index_md = rendered_files[gen_examples.INDEX_REL]
        self.assertNotIn("Retired Old", index_md)
        self.assertLess(index_md.index("[MNIST](mnist.md)"), index_md.index("[Zeta Demo](zeta-demo.md)"))
        self.assertLess(index_md.index("[Zeta Demo](zeta-demo.md)"), index_md.index("[Alpha Demo](alpha-demo.md)"))

        zeta_md = rendered_files["examples/zeta-demo.md"]
        self.assertIn("Caliper version `0.2.0` or later", zeta_md)
        self.assertIn("![Zeta Demo](assets/zeta-demo.jpg)", zeta_md)
        self.assertIn('<video controls preload="metadata" poster="../assets/zeta-demo.jpg">', zeta_md)
        self.assertIn('<source src="../assets/zeta-demo-video.mp4">', zeta_md)
        self.assertIn("## Recorded Playback", zeta_md)
        self.assertIn("[zeta-demo.calrec](assets/zeta-demo.calrec)", zeta_md)
        self.assertIn("<caliper-replay", zeta_md)
        self.assertIn('src="../assets/zeta-demo.calrec"', zeta_md)

        alpha_md = rendered_files["examples/alpha-demo.md"]
        self.assertIn("Caliper commit `abcdef12` or later", alpha_md)
        self.assertIn("![Alpha Demo](assets/alpha-demo.png)", alpha_md)
        self.assertNotIn("<video", alpha_md)
        self.assertNotIn("<caliper-replay", alpha_md)
        self.assertIn("[alpha-demo.json](assets/alpha-demo.json)", alpha_md)

        proc = subprocess.run(
            [sys.executable, str(HERE / "generate_examples_docs.py"), "--root", str(self.root), "--stdout"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("=== examples/zeta-demo.md ===", proc.stdout)

    def test_fixture_reports_validation_errors(self):
        # Missing registry file.
        problems, files, assets = gen_examples.generate(self.root)
        self.assertTrue(problems)
        self.assertEqual(files, {})
        self.assertEqual(assets, {})

        # Invalid TOML syntax.
        self._write_text(registry_examples.EXAMPLES_TOML_REL, "schema_version = [\n")
        problems, files, assets = gen_examples.generate(self.root)
        self.assertTrue(problems)
        self.assertEqual(files, {})
        self.assertEqual(assets, {})

        # Missing poster file on disk.
        self._write_text(
            registry_examples.EXAMPLES_TOML_REL,
            f"""\
schema_version = 1

[entries.broken_demo]
id = "ai.caliperapp.broken-demo"
title = "Broken Demo"
question = "Does missing media fail?"
summary = "Broken media test."
repository = "https://example.org/org/broken-demo"
commit = "{self.COMMIT_A}"
caliper_min = "0.1.0"
requirements = ["Python 3.12"]
run_steps = [
    {{ summary = "Run.", command = "broken" }},
]
media = {{ poster = "site/assets/examples/missing.jpg", video = "" }}
""",
        )
        problems, files, assets = gen_examples.generate(self.root)
        self.assertTrue(any("media.poster" in p for p in problems), problems)
        self.assertEqual(files, {})
        self.assertEqual(assets, {})

        proc = subprocess.run(
            [sys.executable, str(HERE / "generate_examples_docs.py"), "--root", str(self.root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 1)


if __name__ == "__main__":
    unittest.main()
