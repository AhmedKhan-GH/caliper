"""Unit tests for scripts/registry_demos.py, demos registry wiring, and bundle staging."""

from __future__ import annotations

import contextlib
import io
import json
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

import package_macos
import registry
import registry_demos

SAMPLE_COMMIT = "58fd56a64525b9ad1090a434e7dd3aea162b885a"
SECOND_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _sample_download(dl_id: str = "mnist-idx") -> dict[str, Any]:
    return {
        "id": dl_id,
        "title": "MNIST Handwritten Digits Dataset",
        "kind": "torchvision",
        "source_repo": "torchvision.datasets.MNIST",
        "approximate_bytes": 66568192,
        "estimate": False,
        "size_source": "Measured uncompressed IDX and raw cache size from torchvision.datasets.MNIST (65,008 KiB).",
        "license": "CC-BY-SA-3.0",
        "gated": False,
    }


def _sample_builtin(entry_id: str = "mnist") -> dict[str, Any]:
    return {
        "id": entry_id,
        "title": "MNIST",
        "kind": "built in",
        "summary": "Built-in handwritten digit training and live inspection demo shipped with Caliper App.",
        "source": "Shipped in examples/mnist/.",
        "status": "active",
        "copies": [],
        "bundled_path": "examples/mnist",
        "license": "Apache-2.0",
        "python_features": ["examples"],
        "downloads": [_sample_download()],
    }


def _sample_external(
    entry_id: str = "circuit-trace",
    *,
    example_id: str | None = "ai.caliperapp.circuit-trace",
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": entry_id,
        "title": "Circuit Trace",
        "kind": "external",
        "summary": "Attribution graphs and live feature interventions on Gemma 2 2B.",
        "source": f"Published repository at commit {SAMPLE_COMMIT}.",
        "status": "active",
        "copies": [],
        "repository": "https://github.com/AhmedKhan-GH/caliper-circuit-trace",
        "commit": SAMPLE_COMMIT,
        "caliper_min": "d1665162",
        "python_version": "3.12",
        "install_args": ["-e", "."],
        "license": "Apache-2.0",
        "python_features": ["interp"],
        "downloads": [
            {
                "id": "gemma-2-2b",
                "title": "Gemma 2 2B",
                "kind": "huggingface",
                "source_repo": "google/gemma-2-2b",
                "approximate_bytes": 5000000000,
                "estimate": True,
                "size_source": "Estimated bf16 safetensors snapshot size for google/gemma-2-2b.",
                "license": "Gemma Terms of Use",
                "gated": True,
            },
        ],
    }
    if example_id is not None:
        entry["example_id"] = example_id
    return entry


SAMPLE_DEMOS_TOML = f"""\
schema_version = 1

[entries.mnist]
id = "mnist"
title = "MNIST"
kind = "built in"
summary = "Built-in handwritten digit training and live inspection demo shipped with Caliper App."
source = "Shipped in examples/mnist/."
status = "active"
copies = []
bundled_path = "examples/mnist"
license = "Apache-2.0"
python_features = ["examples"]
downloads = [
    {{ id = "mnist-idx", title = "MNIST Handwritten Digits Dataset", kind = "torchvision", source_repo = "torchvision.datasets.MNIST", approximate_bytes = 66568192, estimate = false, size_source = "Measured uncompressed IDX and raw cache size from torchvision.datasets.MNIST (65,008 KiB).", license = "CC-BY-SA-3.0", gated = false }},
]

[entries.circuit_trace]
id = "circuit-trace"
example_id = "ai.caliperapp.circuit-trace"
title = "Circuit Trace"
kind = "external"
summary = "Attribution graphs and live feature interventions on Gemma 2 2B."
source = "Published repository at commit {SAMPLE_COMMIT}."
status = "active"
copies = []
repository = "https://github.com/AhmedKhan-GH/caliper-circuit-trace"
commit = "{SAMPLE_COMMIT}"
caliper_min = "d1665162"
python_version = "3.12"
install_args = ["-e", "."]
license = "Apache-2.0"
python_features = ["interp"]
downloads = [
    {{ id = "gemma-2-2b", title = "Gemma 2 2B", kind = "huggingface", source_repo = "google/gemma-2-2b", approximate_bytes = 5000000000, estimate = true, size_source = "Estimated bf16 safetensors snapshot size for google/gemma-2-2b.", license = "Gemma Terms of Use", gated = true }},
]

[entries.retired_demo]
id = "retired-demo"
title = "Retired Demo"
kind = "external"
summary = "Archived demo kept for history."
source = "Retired in favor of circuit-trace."
status = "retired"
replaced_by = "circuit_trace"
copies = []
repository = "https://github.com/AhmedKhan-GH/caliper-retired-demo"
commit = "{SECOND_COMMIT}"
caliper_min = "0.3.0"
python_version = "3.12"
install_args = ["."]
license = "Apache-2.0"
python_features = []
downloads = []
"""

SAMPLE_EXAMPLES_TOML = f"""\
schema_version = 1

[entries.circuit_trace]
id = "ai.caliperapp.circuit-trace"
title = "Circuit Trace"
question = "How does a model trace features?"
summary = "Circuit Trace attribution graphs."
repository = "https://github.com/AhmedKhan-GH/caliper-circuit-trace"
commit = "{SAMPLE_COMMIT}"
caliper_min = "d1665162"
requirements = ["Python 3.12"]
run_steps = [
    {{ summary = "Run demo.", command = "python run.py" }},
]
media = {{ poster = "site/assets/examples/circuit-trace.jpg", video = "" }}
playback = ""

[entries.legacy_probe]
id = "ai.caliperapp.legacy-probe"
title = "Legacy Probe"
question = "Archived question?"
summary = "Archived probe."
repository = "https://github.com/AhmedKhan-GH/caliper-legacy-probe"
commit = "{SECOND_COMMIT}"
caliper_min = "0.3.0"
status = "retired"
replaced_by = "circuit_trace"
requirements = ["Python 3.12"]
run_steps = [
    {{ summary = "Run archived probe.", command = "python old.py" }},
]
media = {{ poster = "site/assets/examples/legacy-probe.jpg", video = "" }}
"""


class DemosRegistryTest(unittest.TestCase):
    def test_instrument_runs_validate_bindings_and_fork_schedule(self):
        entry = _sample_external()
        entry["default_instrument"] = "model"
        entry["runs"] = [{
            "id": "capture", "script": "scripts/capture.py", "instruments": ["model", "words"],
            "args": ["--with-daam"], "params": {}, "fork_id": "fork", "fork_step": 100,
            "fork_params": {"lr": 0.001},
        }]
        data = {"schema_version": 1, "entries": {"demo": entry}}
        registry_demos.validate_demos(data)
        payload = json.loads(registry_demos.render_demos_json(data))["demos"][0]
        self.assertEqual(payload["default_instrument"], "model")
        self.assertEqual(payload["runs"][0]["fork_params"], {"lr": 0.001})
        entry["default_instrument"] = "missing"
        with self.assertRaisesRegex(ValueError, "default_instrument"):
            registry_demos.validate_demos(data)
        entry["default_instrument"] = "model"
        entry["runs"][0]["script"] = "../capture.py"
        with self.assertRaises(ValueError):
            registry_demos.validate_demos(data)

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

    def _stage_repo(
        self,
        root: Path,
        demos_toml: str = SAMPLE_DEMOS_TOML,
        *,
        include_examples: bool = True,
    ) -> None:
        (root / "examples/mnist").mkdir(parents=True, exist_ok=True)
        self._write(root, "registry/demos.toml", demos_toml)
        if include_examples:
            self._write(root, "registry/examples.toml", SAMPLE_EXAMPLES_TOML)
            self._write(root, "site/assets/examples/circuit-trace.jpg", "jpg")
            self._write(root, "site/assets/examples/legacy-probe.jpg", "jpg")

    def test_write_check_outputs_and_retired_filtering(self):
        # Before --write, generated targets are missing -> exit 1.
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "demos"])
        self.assertEqual(code, 1)
        for rel in (
            registry_demos.DEMOS_HEADER_REL,
            registry_demos.DEMOS_JSON_REL,
            registry_demos.DEMOS_PYTHON_REL,
        ):
            self.assertIn(f"{rel}: generated file is missing", stderr)

        # Full --write writes all 3 generated targets plus docs/reference/registries.md.
        code, stdout, stderr = self._run_main(["--root", str(self.root), "--write"])
        self.assertEqual(code, 0, stderr)
        for rel in (
            registry_demos.DEMOS_HEADER_REL,
            registry_demos.DEMOS_JSON_REL,
            registry_demos.DEMOS_PYTHON_REL,
            registry.REGISTRIES_INDEX_REL,
        ):
            self.assertIn(rel, stdout)
            self.assertTrue((self.root / rel).is_file())

        # Second --write is idempotent, and --check passes.
        code, stdout, stderr = self._run_main(["--root", str(self.root), "--write"])
        self.assertEqual(code, 0, stderr)
        self.assertIn("already up to date", stdout)
        code, _, stderr = self._run_main(["--root", str(self.root), "--check"])
        self.assertEqual(code, 0, stderr)

        # Verify JSON output and retired exclusion.
        json_text = (self.root / registry_demos.DEMOS_JSON_REL).read_text(encoding="utf-8")
        self.assertTrue(json_text.endswith("\n"))
        payload = json.loads(json_text)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual([d["id"] for d in payload["demos"]], ["mnist", "circuit-trace"])
        self.assertEqual(payload["demos"][0]["kind"], "built in")
        self.assertEqual(payload["demos"][0]["bundled_path"], "examples/mnist")
        self.assertEqual(payload["demos"][0]["install_args"], [])
        self.assertEqual(payload["demos"][1]["kind"], "external")
        self.assertEqual(payload["demos"][1]["example_id"], "ai.caliperapp.circuit-trace")
        self.assertEqual(payload["demos"][1]["install_args"], ["-e", "."])

        # Verify generated Python module evaluates cleanly and matches JSON demos.
        py_text = (self.root / registry_demos.DEMOS_PYTHON_REL).read_text(encoding="utf-8")
        ns: dict[str, Any] = {}
        exec(compile(py_text, registry_demos.DEMOS_PYTHON_REL, "exec"), ns)
        self.assertIsInstance(ns["DEMOS"], tuple)
        self.assertEqual(list(ns["DEMOS"]), payload["demos"])

        # Verify C++ header contract and no retired entry.
        hdr_text = (self.root / registry_demos.DEMOS_HEADER_REL).read_text(encoding="utf-8")
        self.assertIn("namespace caliper_demos {", hdr_text)
        self.assertIn("struct DemoDownloadDef {", hdr_text)
        self.assertIn("struct DemoDef {", hdr_text)
        self.assertIn("inline constexpr DemoDef kDemos[] = {", hdr_text)
        self.assertIn("inline constexpr std::size_t kDemosCount = 2;", hdr_text)
        self.assertIn("66568192ULL,", hdr_text)
        self.assertIn("5000000000ULL,", hdr_text)
        self.assertNotIn("retired-demo", hdr_text)

        # Verify registries index lists demos.toml and generated targets.
        index_text = (self.root / registry.REGISTRIES_INDEX_REL).read_text(encoding="utf-8")
        self.assertIn("`registry/demos.toml`", index_text)
        self.assertIn(f"`{registry_demos.DEMOS_HEADER_REL}`", index_text)
        self.assertIn(f"`{registry_demos.DEMOS_JSON_REL}`", index_text)
        self.assertIn(f"`{registry_demos.DEMOS_PYTHON_REL}`", index_text)

    def test_drift_detection_on_all_generated_targets(self):
        code, _, stderr = self._run_main(["--root", str(self.root), "--write", "demos"])
        self.assertEqual(code, 0, stderr)

        targets = (
            registry_demos.DEMOS_HEADER_REL,
            registry_demos.DEMOS_JSON_REL,
            registry_demos.DEMOS_PYTHON_REL,
        )
        for rel in targets:
            with self.subTest(tampered=rel):
                self._write(self.root, rel, "drifted content\n")
                code, _, stderr = self._run_main(["--root", str(self.root), "--check", "demos"])
                self.assertEqual(code, 1)
                self.assertIn(f"{rel}: drifted from registry/demos.toml", stderr)
                code, _, stderr = self._run_main(["--root", str(self.root), "--write", "demos"])
                self.assertEqual(code, 0, stderr)
                code, _, stderr = self._run_main(["--root", str(self.root), "--check", "demos"])
                self.assertEqual(code, 0, stderr)

            with self.subTest(missing=rel):
                (self.root / rel).unlink()
                code, _, stderr = self._run_main(["--root", str(self.root), "--check", "demos"])
                self.assertEqual(code, 1)
                self.assertIn(f"{rel}: generated file is missing", stderr)
                code, _, stderr = self._run_main(["--root", str(self.root), "--write", "demos"])
                self.assertEqual(code, 0, stderr)

    def test_live_repository_demos_registry_and_skip_files(self):
        data = registry.load_registry(REPO_ROOT, "demos")
        self.assertIn("mnist", data["entries"])
        self.assertIn("circuit_trace", data["entries"])
        self.assertIn("stable_diffusion", data["entries"])

        code, _, stderr = self._run_main(["--root", str(REPO_ROOT), "--check", "demos"])
        self.assertEqual(code, 0, stderr)

        json_payload = json.loads(
            (REPO_ROOT / registry_demos.DEMOS_JSON_REL).read_text(encoding="utf-8")
        )
        by_id = {d["id"]: d for d in json_payload["demos"]}
        self.assertEqual(by_id["mnist"]["kind"], "built in")
        self.assertEqual(by_id["mnist"]["downloads"][0]["approximate_bytes"], 66568192)
        self.assertEqual(by_id["circuit-trace"]["kind"], "external")
        self.assertEqual(len(by_id["circuit-trace"]["downloads"]), 2)
        self.assertEqual(by_id["stable-diffusion"]["kind"], "external")
        self.assertEqual(
            by_id["stable-diffusion"]["repository"],
            "https://github.com/AhmedKhan-GH/caliper-stable-diffusion",
        )
        self.assertEqual(len(by_id["stable-diffusion"]["downloads"]), 1)
        self.assertEqual(by_id["stable-diffusion"]["downloads"][0]["kind"], "diffusers")
        self.assertEqual(
            by_id["stable-diffusion"]["downloads"][0]["license"],
            "CreativeML OpenRAIL-M",
        )
        self.assertNotIn("fork", by_id["stable-diffusion"]["summary"].lower())
        for demo in json_payload["demos"]:
            for run in demo.get("runs", []):
                self.assertNotIn("fork_id", run)
                self.assertNotIn("fork_step", run)
                self.assertNotIn("fork_params", run)

        py_ns: dict[str, Any] = {}
        py_src = (REPO_ROOT / registry_demos.DEMOS_PYTHON_REL).read_text(encoding="utf-8")
        exec(compile(py_src, str(REPO_ROOT / registry_demos.DEMOS_PYTHON_REL), "exec"), py_ns)
        self.assertEqual(list(py_ns["DEMOS"]), json_payload["demos"])

        self.assertIn(registry_demos.DEMOS_HEADER_REL, registry.ENV_SKIP_REL_FILES)
        self.assertIn(registry_demos.DEMOS_PYTHON_REL, registry.ENV_SKIP_REL_FILES)

    def test_diffusers_download_kind_validation_and_rendering(self):
        ext = _sample_external("stable-diffusion", example_id=None)
        ext["title"] = "Stable Diffusion"
        ext["repository"] = "https://github.com/AhmedKhan-GH/caliper-stable-diffusion"
        ext["caliper_min"] = "0.6.0"
        ext["python_features"] = ["torch"]
        ext["downloads"] = [
            {
                "id": "sd-v1-5-fp16",
                "title": "Stable Diffusion 1.5 (fp16)",
                "kind": "diffusers",
                "source_repo": "stable-diffusion-v1-5/stable-diffusion-v1-5",
                "approximate_bytes": 2743164928,
                "estimate": False,
                "size_source": "Measured fp16 safetensors cache size.",
                "license": "CreativeML OpenRAIL-M",
                "gated": False,
            }
        ]
        doc = {"schema_version": 1, "entries": {"stable_diffusion": ext}}
        registry_demos.validate_demos(doc)
        payload = json.loads(registry_demos.render_demos_json(doc))
        self.assertEqual(payload["demos"][0]["downloads"][0]["kind"], "diffusers")
        hdr = registry_demos.render_demos_header(doc)
        self.assertIn('"diffusers",', hdr)
        self.assertIn("2743164928ULL,", hdr)
        py_ns: dict[str, Any] = {}
        exec(compile(registry_demos.render_demos_python(doc), "demos.py", "exec"), py_ns)
        self.assertEqual(py_ns["DEMOS"][0]["downloads"][0]["kind"], "diffusers")

    def test_empty_arrays_and_zero_active_entries_avoid_zero_length_cpp_arrays(self):
        minimal = _sample_builtin()
        minimal["python_features"] = []
        minimal["downloads"] = []
        hdr = registry_demos.render_demos_header({"schema_version": 1, "entries": {"mnist": minimal}})
        self.assertNotIn("namespace detail", hdr)
        self.assertNotIn("[] = {\n};", hdr)
        self.assertIn("nullptr,\n        0,\n        nullptr,\n        0,\n        nullptr,\n        0,", hdr)

        retired = _sample_external()
        retired["status"] = "retired"
        retired["replaced_by"] = "other"
        empty_data = {"schema_version": 1, "entries": {"old": retired}}
        empty_hdr = registry_demos.render_demos_header(empty_data)
        self.assertIn("inline constexpr const DemoDef* kDemos = nullptr;", empty_hdr)
        self.assertIn("inline constexpr std::size_t kDemosCount = 0;", empty_hdr)
        self.assertEqual(json.loads(registry_demos.render_demos_json(empty_data))["demos"], [])
        self.assertIn("DEMOS: tuple[dict[str, object], ...] = ()", registry_demos.render_demos_python(empty_data))

    def test_examples_toml_cross_check_drift_detection(self):
        # 1. Active example missing from demos.toml -> fails validation (exit 2).
        only_mnist = "\n".join(
            SAMPLE_DEMOS_TOML.splitlines()[:17]
        ) + "\n"
        self._write(self.root, "registry/demos.toml", only_mnist)
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "demos"])
        self.assertEqual(code, 2)
        self.assertIn("ai.caliperapp.circuit-trace", stderr)

        # 2. Matching demo marked retired -> fails cross-check.
        retired_ct = SAMPLE_DEMOS_TOML.replace(
            '[entries.circuit_trace]\nid = "circuit-trace"\nexample_id = "ai.caliperapp.circuit-trace"\ntitle = "Circuit Trace"\nkind = "external"\nsummary = "Attribution graphs and live feature interventions on Gemma 2 2B."\nsource = "Published repository at commit ' + SAMPLE_COMMIT + '."\nstatus = "active"',
            '[entries.circuit_trace]\nid = "circuit-trace"\nexample_id = "ai.caliperapp.circuit-trace"\ntitle = "Circuit Trace"\nkind = "external"\nsummary = "Attribution graphs and live feature interventions on Gemma 2 2B."\nsource = "Published repository at commit ' + SAMPLE_COMMIT + '."\nstatus = "retired"\nreplaced_by = "other"',
        )
        self._write(self.root, "registry/demos.toml", retired_ct)
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "demos"])
        self.assertEqual(code, 2)
        self.assertIn("no matching active", stderr)

        # 3. Field drift on title, repository, commit, caliper_min -> each fails cross-check.
        drift_cases = (
            ("title", 'title = "Circuit Trace"', 'title = "Circuit Trace Renamed"'),
            (
                "repository",
                'repository = "https://github.com/AhmedKhan-GH/caliper-circuit-trace"',
                'repository = "https://github.com/AhmedKhan-GH/other-repo"',
            ),
            ("commit", f'commit = "{SAMPLE_COMMIT}"', f'commit = "{SECOND_COMMIT}"'),
            ("caliper_min", 'caliper_min = "d1665162"', 'caliper_min = "0.9.0"'),
        )
        for field, old_text, new_text in drift_cases:
            with self.subTest(drifted_field=field):
                self._write(
                    self.root,
                    "registry/demos.toml",
                    SAMPLE_DEMOS_TOML.replace(old_text, new_text, 1),
                )
                code, _, stderr = self._run_main(["--root", str(self.root), "--check", "demos"])
                self.assertEqual(code, 2)
                self.assertIn(field, stderr)

        # 4. Without registry/examples.toml, external demo without example_id validates cleanly.
        (self.root / "registry/examples.toml").unlink()
        ext_no_ex_id = _sample_external(example_id=None)
        registry_demos.validate_demos(
            {"schema_version": 1, "entries": {"standalone": ext_no_ex_id}},
            root=self.root,
        )

    def test_builtin_vs_external_rules_and_bundled_path(self):
        # Built-in missing bundled_path fails.
        entry = _sample_builtin()
        del entry["bundled_path"]
        with self.assertRaisesRegex(ValueError, "bundled_path"):
            registry_demos.validate_demos({"schema_version": 1, "entries": {"mnist": entry}})

        # Built-in with missing directory on disk fails when root is provided.
        entry = _sample_builtin()
        entry["bundled_path"] = "examples/missing"
        registry_demos.validate_demos({"schema_version": 1, "entries": {"mnist": entry}})
        with self.assertRaisesRegex(ValueError, "bundled_path directory does not exist"):
            registry_demos.validate_demos(
                {"schema_version": 1, "entries": {"mnist": entry}},
                root=self.root,
            )

        # Built-in pointing to a regular file instead of directory fails.
        self._write(self.root, "examples/not_a_dir.txt", "file")
        entry = _sample_builtin()
        entry["bundled_path"] = "examples/not_a_dir.txt"
        with self.assertRaisesRegex(ValueError, "bundled_path directory does not exist"):
            registry_demos.validate_demos(
                {"schema_version": 1, "entries": {"mnist": entry}},
                root=self.root,
            )

        # Bad relative POSIX paths for bundled_path.
        for bad_path in ("/examples/mnist", "examples/mnist/", "../mnist", "examples\\mnist", "examples/./mnist", ""):
            with self.subTest(bad_bundled_path=bad_path):
                entry = _sample_builtin()
                entry["bundled_path"] = bad_path
                with self.assertRaisesRegex(ValueError, "bundled_path"):
                    registry_demos.validate_demos({"schema_version": 1, "entries": {"mnist": entry}})

        # Built-in forbids all external-only fields.
        forbidden_builtin = {
            "repository": "https://github.com/AhmedKhan-GH/caliper-circuit-trace",
            "commit": SAMPLE_COMMIT,
            "caliper_min": "d1665162",
            "python_version": "3.12",
            "install_args": ["-e", "."],
            "example_id": "ai.caliperapp.mnist",
        }
        for field, val in forbidden_builtin.items():
            with self.subTest(builtin_forbids=field):
                entry = _sample_builtin()
                entry[field] = val
                with self.assertRaisesRegex(ValueError, field):
                    registry_demos.validate_demos({"schema_version": 1, "entries": {"mnist": entry}})

        # External forbids bundled_path.
        ext = _sample_external()
        ext["bundled_path"] = "examples/mnist"
        with self.assertRaisesRegex(ValueError, "bundled_path"):
            registry_demos.validate_demos({"schema_version": 1, "entries": {"ct": ext}})

        # External requires valid repository, commit, caliper_min, python_version, install_args.
        bad_external_cases: list[tuple[str, str, Any]] = [
            ("bad_repo_http", "repository", "http://github.com/org/repo"),
            ("bad_repo_trailing_slash", "repository", "https://github.com/org/repo/"),
            ("bad_repo_space", "repository", "https://github.com/org/my repo"),
            ("bad_commit_short", "commit", "d1665162"),
            ("bad_commit_upper", "commit", SAMPLE_COMMIT.upper()),
            ("bad_caliper_min", "caliper_min", "v1.0.0"),
            ("bad_python_version_patch", "python_version", "3.12.1"),
            ("bad_python_version_text", "python_version", "py312"),
            ("empty_install_args", "install_args", []),
            ("blank_install_arg", "install_args", ["   "]),
            ("bad_example_id", "example_id", "single"),
        ]
        for label, field, val in bad_external_cases:
            with self.subTest(case=label):
                ext = _sample_external()
                ext[field] = val
                with self.assertRaises(ValueError):
                    registry_demos.validate_demos({"schema_version": 1, "entries": {"ct": ext}})

        # External missing required fields.
        for req_field in ("repository", "commit", "caliper_min", "python_version", "install_args"):
            with self.subTest(external_missing=req_field):
                ext = _sample_external()
                del ext[req_field]
                with self.assertRaises(ValueError):
                    registry_demos.validate_demos({"schema_version": 1, "entries": {"ct": ext}})

    def test_common_schema_features_and_download_validation_errors(self):
        # Top-level errors.
        for doc in (
            [],
            {"schema_version": 2, "entries": {"mnist": _sample_builtin()}},
            {"schema_version": True, "entries": {"mnist": _sample_builtin()}},
            {"schema_version": 1, "entries": {}},
            {"schema_version": 1, "entries": {"mnist": _sample_builtin()}, "extra": 1},
        ):
            with self.assertRaises(ValueError):
                registry_demos.validate_demos(doc)

        # Duplicate demo id across entries.
        with self.assertRaisesRegex(ValueError, "duplicates"):
            registry_demos.validate_demos(
                {
                    "schema_version": 1,
                    "entries": {
                        "first": _sample_builtin("same-id"),
                        "second": _sample_external("same-id"),
                    },
                }
            )

        # Entry-level errors.
        entry_cases: list[tuple[str, dict[str, Any]]] = []

        e = _sample_builtin()
        e["id"] = "BadID"
        entry_cases.append(("bad_id", e))

        e = _sample_builtin()
        e["kind"] = "bundled"
        entry_cases.append(("bad_kind", e))

        e = _sample_builtin()
        e["license"] = "   "
        entry_cases.append(("empty_license", e))

        e = _sample_builtin()
        e["python_features"] = ["unknown"]
        entry_cases.append(("bad_python_feature", e))

        e = _sample_builtin()
        e["python_features"] = ["examples", "examples"]
        entry_cases.append(("duplicate_python_feature", e))

        e = _sample_builtin()
        e["summary"] = ""
        entry_cases.append(("empty_summary", e))

        e = _sample_builtin()
        e["source"] = ""
        entry_cases.append(("empty_source", e))

        e = _sample_builtin()
        e["menu_summary"] = "x" * 61
        entry_cases.append(("long_menu_summary", e))

        e = _sample_builtin()
        e["menu_summary"] = "Two\nlines"
        entry_cases.append(("multiline_menu_summary", e))

        e = _sample_builtin()
        e["status"] = "retired"
        entry_cases.append(("retired_without_replaced_by", e))

        e = _sample_builtin()
        e["replaced_by"] = "other"
        entry_cases.append(("active_with_replaced_by", e))

        e = _sample_builtin()
        e["unexpected"] = "nope"
        entry_cases.append(("unknown_entry_key", e))

        for label, bad_entry in entry_cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    registry_demos.validate_demos({"schema_version": 1, "entries": {"a": bad_entry}})

        # Download-level errors.
        dl_mutations: list[tuple[str, Any]] = [
            ("not_a_table", "bad"),
            ("bad_id", {**_sample_download(), "id": "Bad_ID"}),
            ("bad_kind", {**_sample_download(), "kind": "s3"}),
            ("negative_bytes", {**_sample_download(), "approximate_bytes": -1}),
            ("bool_bytes", {**_sample_download(), "approximate_bytes": True}),
            ("non_bool_estimate", {**_sample_download(), "estimate": "yes"}),
            ("empty_size_source", {**_sample_download(), "size_source": "  "}),
            ("empty_license", {**_sample_download(), "license": ""}),
            ("non_bool_gated", {**_sample_download(), "gated": 0}),
            ("extra_key", {**_sample_download(), "extra": 1}),
            ("missing_key", {k: v for k, v in _sample_download().items() if k != "source_repo"}),
        ]
        for label, bad_dl in dl_mutations:
            with self.subTest(download_case=label):
                e = _sample_builtin()
                e["downloads"] = [bad_dl]
                with self.assertRaises(ValueError):
                    registry_demos.validate_demos({"schema_version": 1, "entries": {"a": e}})

        # Duplicate download ids within one entry.
        e = _sample_builtin()
        e["downloads"] = [_sample_download("dup"), _sample_download("dup")]
        with self.assertRaisesRegex(ValueError, "duplicates"):
            registry_demos.validate_demos({"schema_version": 1, "entries": {"a": e}})

        # Malformed TOML exits 2.
        self._write(self.root, "registry/demos.toml", "schema_version = [broken\n")
        with self.assertRaises(tomllib.TOMLDecodeError):
            registry.load_registry(self.root, "demos")
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "demos"])
        self.assertEqual(code, 2)
        self.assertIn("registry/demos.toml", stderr)

    def test_stage_bundle_copies_demos_json(self):
        fake_app = self.root / "in" / "Caliper.app"
        (fake_app / "Contents" / "MacOS").mkdir(parents=True)
        (fake_app / "Contents" / "Resources").mkdir(parents=True)
        (fake_app / "Contents" / "Info.plist").write_text("<plist/>", encoding="utf-8")
        (fake_app / "Contents" / "MacOS" / "caliper").write_text("#!/bin/sh\n", encoding="utf-8")

        fake_wheel = self.root / "in" / "caliper-0.1.0-cp312-cp312-macosx_14_0_arm64.whl"
        fake_wheel.write_bytes(b"PK")
        stage_dir = self.root / "stage"

        staged_app = package_macos.stage_bundle(fake_app, fake_wheel, stage_dir)
        bundled_demos = staged_app / "Contents" / "Resources" / "demos.json"
        self.assertTrue(bundled_demos.is_file())
        payload = json.loads(bundled_demos.read_text(encoding="utf-8"))
        by_id = {d["id"]: d for d in payload["demos"]}
        self.assertEqual(by_id["mnist"]["kind"], "built in")
        self.assertEqual(by_id["circuit-trace"]["kind"], "external")
        self.assertEqual(by_id["stable-diffusion"]["kind"], "external")
        self.assertTrue((staged_app / "Contents" / "Resources" / "examples" / "mnist" / "demo.toml").is_file())
        self.assertFalse((staged_app / "Contents" / "Resources" / "examples" / "circuit_trace").exists())
        self.assertFalse((staged_app / "Contents" / "Resources" / "examples" / "stable_diffusion").exists())


if __name__ == "__main__":
    unittest.main()
