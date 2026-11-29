"""Unit tests for scripts/registry_examples.py and examples registry wiring."""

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

import registry  # noqa: E402
import registry_binding  # noqa: E402
import registry_examples  # noqa: E402

SAMPLE_COMMIT = "58fd56a64525b9ad1090a434e7dd3aea162b885a"
SECOND_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _sample_entry(
    *,
    entry_id: str = "ai.caliperapp.circuit-trace",
    poster: str = "site/assets/examples/circuit-trace.jpg",
    video: str = "",
    playback: str = "",
) -> dict[str, Any]:
    return {
        "id": entry_id,
        "title": "Circuit Trace",
        "question": "How does a small model route state and capital signals?",
        "summary": "Circuit Trace builds a Caliper instrument that traces model attribution graphs.",
        "repository": "https://github.com/AhmedKhan-GH/caliper-circuit-trace",
        "commit": SAMPLE_COMMIT,
        "caliper_min": "d1665162",
        "requirements": ["Mac with Apple silicon and Metal", "Python 3.12"],
        "run_steps": [
            {
                "summary": "Clone the repository and check out the pinned commit.",
                "command": "git clone https://github.com/AhmedKhan-GH/caliper-circuit-trace.git",
            },
        ],
        "media": {
            "poster": poster,
            "video": video,
        },
        "playback": playback,
    }


SAMPLE_EXAMPLES_TOML = f"""\
schema_version = 1

[entries.circuit_trace]
id = "ai.caliperapp.circuit-trace"
title = "Circuit Trace"
question = "How does a small model route state and capital signals?"
summary = "Circuit Trace builds a Caliper instrument that traces model attribution graphs."
repository = "https://github.com/AhmedKhan-GH/caliper-circuit-trace"
commit = "{SAMPLE_COMMIT}"
caliper_min = "d1665162"
requirements = [
    "Mac with Apple silicon and Metal",
    "Python 3.12",
]
run_steps = [
    {{ summary = "Clone the repository and check out the pinned commit.", command = "git clone https://github.com/AhmedKhan-GH/caliper-circuit-trace.git" }},
]
media = {{ poster = "site/assets/examples/circuit-trace.jpg", video = "site/assets/examples/circuit-trace.mp4" }}
playback = "site/assets/examples/circuit-trace.playback.json"

[entries.legacy_probe]
id = "ai.caliperapp.legacy-probe"
title = "Legacy Probe"
question = "How did the archived prototype inspect hidden states?"
summary = "Archived example kept for redirect provenance."
repository = "https://github.com/AhmedKhan-GH/caliper-legacy-probe"
commit = "{SECOND_COMMIT}"
caliper_min = "0.3.0"
status = "retired"
replaced_by = "circuit_trace"
requirements = ["Python 3.12"]
run_steps = [
    {{ summary = "Run the archived probe.", command = "python -m legacy_probe" }},
]
media = {{ poster = "site/assets/examples/legacy-probe.jpg" }}
"""


class ExamplesRegistryTest(unittest.TestCase):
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

    def _write_bytes(self, root: Path, rel: str, payload: bytes) -> Path:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def _run_main(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = registry.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def _stage_repo(self, root: Path, toml_text: str = SAMPLE_EXAMPLES_TOML) -> None:
        self._write(root, "registry/examples.toml", toml_text)
        self._write_bytes(root, "site/assets/examples/circuit-trace.jpg", b"\xff\xd8\xff\xd9")
        self._write_bytes(root, "site/assets/examples/circuit-trace.mp4", b"ftypmp42")
        self._write(root, "site/assets/examples/circuit-trace.playback.json", "{}\n")
        self._write_bytes(root, "site/assets/examples/legacy-probe.jpg", b"\xff\xd8\xff\xd9")

    def test_example_slug(self):
        self.assertEqual(registry_examples.example_slug("circuit_trace"), "circuit-trace")
        self.assertEqual(registry_examples.example_slug("simple"), "simple")
        self.assertEqual(registry_examples.example_slug("layer_20_probe"), "layer-20-probe")

    def test_valid_examples_pass_loaders_cli_and_virtual_index_generation(self):
        data = registry.load_registry(self.root, "examples")
        self.assertIn("circuit_trace", data["entries"])

        records = registry_examples.load_examples(self.root)
        self.assertEqual([rec["key"] for rec in records], ["circuit_trace"])
        rec = records[0]
        self.assertEqual(rec["slug"], "circuit-trace")
        self.assertEqual(rec["id"], "ai.caliperapp.circuit-trace")
        self.assertEqual(rec["title"], "Circuit Trace")
        self.assertEqual(rec["commit"], SAMPLE_COMMIT)
        self.assertEqual(rec["caliper_min"], "d1665162")
        self.assertEqual(rec["status"], "active")
        self.assertEqual(
            rec["media"],
            {
                "poster": "site/assets/examples/circuit-trace.jpg",
                "video": "site/assets/examples/circuit-trace.mp4",
            },
        )
        self.assertEqual(rec["playback"], "site/assets/examples/circuit-trace.playback.json")

        # Targeted check passes without requiring docs/examples/index.md on disk.
        self.assertFalse((self.root / "docs/examples/index.md").exists())
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "examples"])
        self.assertEqual(code, 0, stderr)

        # Full --write builds docs/reference/registries.md cleanly with virtual Examples link.
        code, stdout, stderr = self._run_main(["--root", str(self.root), "--write"])
        self.assertEqual(code, 0, stderr)
        self.assertIn(registry.REGISTRIES_INDEX_REL, stdout)

        index_text = (self.root / registry.REGISTRIES_INDEX_REL).read_text(encoding="utf-8")
        self.assertIn(
            "| Examples | [`registry/examples.toml`]"
            "(https://github.com/AhmedKhan-GH/caliper/blob/main/registry/examples.toml) |",
            index_text,
        )
        self.assertIn("| [Examples](../examples/index.md) |", index_text)
        self.assertIn(
            "Edit `registry/examples.toml`. "
            "The MkDocs and Pages builds generate the docs and site pages.",
            index_text,
        )
        self.assertEqual(
            registry_binding._doc_page_label(self.root, "docs/examples/index.md", None),
            "Examples",
        )

        # Full --check now passes cleanly.
        code, _, stderr = self._run_main(["--root", str(self.root), "--check"])
        self.assertEqual(code, 0, stderr)

    def test_live_repository_examples_registry_loads_and_media_exists(self):
        data = registry.load_registry(REPO_ROOT, "examples")
        self.assertIn("circuit_trace", data["entries"])

        records = registry_examples.load_examples(REPO_ROOT)
        self.assertGreaterEqual(len(records), 1)
        by_key = {rec["key"]: rec for rec in records}
        self.assertIn("circuit_trace", by_key)

        ct = by_key["circuit_trace"]
        self.assertEqual(ct["slug"], "circuit-trace")
        self.assertEqual(ct["id"], "ai.caliperapp.circuit-trace")
        self.assertEqual(ct["title"], "Circuit Trace")
        self.assertEqual(
            ct["question"],
            "How does Gemma 2 2B work out that the capital of the state containing Dallas is Austin?",
        )
        self.assertEqual(ct["repository"], "https://github.com/AhmedKhan-GH/caliper-circuit-trace")
        self.assertEqual(ct["commit"], SAMPLE_COMMIT)
        self.assertEqual(ct["caliper_min"], "d1665162")
        self.assertEqual(ct["media"]["poster"], "site/assets/examples/circuit-trace.jpg")
        self.assertTrue((REPO_ROOT / ct["media"]["poster"]).is_file())

    def test_missing_each_required_field_fails_validation(self):
        required_fields = (
            "id",
            "title",
            "question",
            "summary",
            "repository",
            "commit",
            "caliper_min",
            "requirements",
            "run_steps",
            "media",
        )
        for field in required_fields:
            with self.subTest(missing=field):
                entry = _sample_entry()
                del entry[field]
                data = {"schema_version": 1, "entries": {"circuit_trace": entry}}
                with self.assertRaises(ValueError):
                    registry_examples.validate_examples(data, root=self.root)

        # Missing media.poster also fails validation.
        with self.subTest(missing="media.poster"):
            entry = _sample_entry()
            del entry["media"]["poster"]
            data = {"schema_version": 1, "entries": {"circuit_trace": entry}}
            with self.assertRaises(ValueError):
                registry_examples.validate_examples(data, root=self.root)

        # Missing required field fails CLI with exit status 2.
        toml_missing_summary = "\n".join(
            line for line in SAMPLE_EXAMPLES_TOML.splitlines() if not line.startswith("summary = ")
        ) + "\n"
        self._write(self.root, "registry/examples.toml", toml_missing_summary)
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "examples"])
        self.assertEqual(code, 2)
        self.assertIn("summary", stderr)

    def test_top_level_and_unknown_key_errors(self):
        bad_docs: list[tuple[str, Any]] = [
            ("non_dict", []),
            ("wrong_schema_version", {"schema_version": 2, "entries": {"a": _sample_entry()}}),
            ("bool_schema_version", {"schema_version": True, "entries": {"a": _sample_entry()}}),
            ("missing_schema_version", {"entries": {"a": _sample_entry()}}),
            (
                "unknown_top_key",
                {"schema_version": 1, "entries": {"a": _sample_entry()}, "extra": {}},
            ),
            ("empty_entries", {"schema_version": 1, "entries": {}}),
            ("non_dict_entries", {"schema_version": 1, "entries": []}),
            ("non_dict_entry", {"schema_version": 1, "entries": {"a": "bad"}}),
        ]
        for label, doc in bad_docs:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    registry_examples.validate_examples(doc)

        with self.subTest(case="unknown_entry_key"):
            entry = _sample_entry()
            entry["unexpected"] = "nope"
            with self.assertRaisesRegex(ValueError, "unknown key"):
                registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

        with self.subTest(case="unknown_media_key"):
            entry = _sample_entry()
            entry["media"]["thumbnail"] = "site/assets/examples/circuit-trace.jpg"
            with self.assertRaisesRegex(ValueError, "unknown key"):
                registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

    def test_invalid_commit_fails_validation(self):
        bad_commits = (
            "",
            "d1665162",
            "a" * 39,
            "a" * 41,
            SAMPLE_COMMIT.upper(),
            "g" + "0" * 39,
            SAMPLE_COMMIT + "\n",
            12345,
        )
        for bad in bad_commits:
            with self.subTest(commit=bad):
                entry = _sample_entry()
                entry["commit"] = bad
                data = {"schema_version": 1, "entries": {"circuit_trace": entry}}
                with self.assertRaisesRegex(ValueError, "commit"):
                    registry_examples.validate_examples(data)

    def test_duplicate_id_fails_validation(self):
        first = _sample_entry(entry_id="ai.caliperapp.circuit-trace")
        second = _sample_entry(entry_id="ai.caliperapp.circuit-trace")
        data = {
            "schema_version": 1,
            "entries": {
                "circuit_trace": first,
                "circuit_trace_alt": second,
            },
        }
        with self.assertRaisesRegex(ValueError, "duplicates"):
            registry_examples.validate_examples(data, root=self.root)

        # Duplicate id across an active and retired entry is also rejected.
        second_retired = copy.deepcopy(second)
        second_retired["status"] = "retired"
        second_retired["replaced_by"] = "circuit_trace"
        data_retired = {
            "schema_version": 1,
            "entries": {
                "circuit_trace": first,
                "circuit_trace_old": second_retired,
            },
        }
        with self.assertRaisesRegex(ValueError, "duplicates"):
            registry_examples.validate_examples(data_retired, root=self.root)

        # CLI check exits 2 on duplicate id.
        dup_toml = SAMPLE_EXAMPLES_TOML.replace(
            'id = "ai.caliperapp.legacy-probe"',
            'id = "ai.caliperapp.circuit-trace"',
        )
        self._write(self.root, "registry/examples.toml", dup_toml)
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "examples"])
        self.assertEqual(code, 2)
        self.assertIn("duplicates", stderr)

    def test_missing_media_and_playback_files_and_bad_paths_fail(self):
        # Missing poster file fails load_registry, load_examples, and CLI (exit 2).
        (self.root / "site/assets/examples/circuit-trace.jpg").unlink()
        with self.assertRaisesRegex(ValueError, "media.poster file does not exist"):
            registry.load_registry(self.root, "examples")
        with self.assertRaisesRegex(ValueError, "media.poster file does not exist"):
            registry_examples.load_examples(self.root)
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "examples"])
        self.assertEqual(code, 2)
        self.assertIn("media.poster file does not exist", stderr)

        # Restore poster, remove video -> fails with exit 2.
        self._write_bytes(self.root, "site/assets/examples/circuit-trace.jpg", b"\xff\xd8\xff\xd9")
        (self.root / "site/assets/examples/circuit-trace.mp4").unlink()
        with self.assertRaisesRegex(ValueError, "media.video file does not exist"):
            registry.load_registry(self.root, "examples")
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "examples"])
        self.assertEqual(code, 2)
        self.assertIn("media.video file does not exist", stderr)

        # Restore video, remove playback -> fails with exit 2.
        self._write_bytes(self.root, "site/assets/examples/circuit-trace.mp4", b"ftypmp42")
        (self.root / "site/assets/examples/circuit-trace.playback.json").unlink()
        with self.assertRaisesRegex(ValueError, "playback file does not exist"):
            registry.load_registry(self.root, "examples")
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "examples"])
        self.assertEqual(code, 2)
        self.assertIn("playback file does not exist", stderr)

        # Bad relative POSIX path syntax rejected for poster, video, and playback.
        bad_paths = (
            "/abs/examples/circuit-trace.jpg",
            "site\\assets\\examples\\circuit-trace.jpg",
            "../circuit-trace.jpg",
            "site/assets/../circuit-trace.jpg",
            "./site/assets/examples/circuit-trace.jpg",
            "site/./assets/examples/circuit-trace.jpg",
            "site/assets//circuit-trace.jpg",
            "site/assets/examples/",
            "C:site/assets/examples/circuit-trace.jpg",
            "site/assets/examples/circuit-trace.jpg\x00",
            "  site/assets/examples/circuit-trace.jpg",
        )
        for bad in bad_paths:
            with self.subTest(field="poster", path=bad):
                entry = _sample_entry(poster=bad)
                with self.assertRaises(ValueError):
                    registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})
            with self.subTest(field="video", path=bad):
                entry = _sample_entry(video=bad)
                with self.assertRaises(ValueError):
                    registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})
            with self.subTest(field="playback", path=bad):
                entry = _sample_entry(playback=bad)
                with self.assertRaises(ValueError):
                    registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

        # Whitespace-only optional video/playback is rejected; non-string is rejected.
        for bad_opt in ("   ", 123, None):
            with self.subTest(video=bad_opt):
                entry = _sample_entry()
                entry["media"]["video"] = bad_opt
                with self.assertRaises(ValueError):
                    registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})
            with self.subTest(playback=bad_opt):
                entry = _sample_entry()
                entry["playback"] = bad_opt
                with self.assertRaises(ValueError):
                    registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

    def test_invalid_entry_keys_ids_caliper_min_repository_and_status(self):
        for bad_key in ("mnist", "index", "Circuit_Trace", "circuit-trace", "1probe", "_probe", "a\n"):
            with self.subTest(entry_key=bad_key):
                data = {"schema_version": 1, "entries": {bad_key: _sample_entry()}}
                with self.assertRaises(ValueError):
                    registry_examples.validate_examples(data)

        for bad_id in ("single", "ai.Caliper.trace", "1a.trace", "ai..trace", "ai.caliperapp.trace ", 42):
            with self.subTest(example_id=bad_id):
                entry = _sample_entry()
                entry["id"] = bad_id
                with self.assertRaisesRegex(ValueError, r"\.id"):
                    registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

        for good_min in ("0.3.0", "1.2.3-rc.1", "d166516", "d1665162", SAMPLE_COMMIT):
            with self.subTest(good_caliper_min=good_min):
                entry = _sample_entry()
                entry["caliper_min"] = good_min
                registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

        for bad_min in ("", "0.3", "v0.3.0", "d16651", "D1665162", "a" * 41, "g1234567", 123):
            with self.subTest(bad_caliper_min=bad_min):
                entry = _sample_entry()
                entry["caliper_min"] = bad_min
                with self.assertRaisesRegex(ValueError, "caliper_min"):
                    registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

        for bad_repo in (
            "http://github.com/AhmedKhan-GH/caliper-circuit-trace",
            "https://github.com/AhmedKhan-GH/caliper-circuit-trace/",
            "https://github.com/AhmedKhan-GH/caliper circuit trace",
            "https://",
            "https:///path",
            "",
            123,
        ):
            with self.subTest(repository=bad_repo):
                entry = _sample_entry()
                entry["repository"] = bad_repo
                with self.assertRaisesRegex(ValueError, "repository"):
                    registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

        # Status and replaced_by rules.
        with self.subTest(status="invalid"):
            entry = _sample_entry()
            entry["status"] = "draft"
            with self.assertRaisesRegex(ValueError, "status"):
                registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

        with self.subTest(status="retired_missing_replaced_by"):
            entry = _sample_entry()
            entry["status"] = "retired"
            with self.assertRaisesRegex(ValueError, "replaced_by"):
                registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

        with self.subTest(status="active_with_replaced_by"):
            entry = _sample_entry()
            entry["status"] = "active"
            entry["replaced_by"] = "other"
            with self.assertRaisesRegex(ValueError, "replaced_by"):
                registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

        with self.subTest(status="default_active_with_replaced_by"):
            entry = _sample_entry()
            entry["replaced_by"] = "other"
            with self.assertRaisesRegex(ValueError, "replaced_by"):
                registry_examples.validate_examples({"schema_version": 1, "entries": {"a": entry}})

    def test_invalid_strings_requirements_run_steps_and_file_errors(self):
        for field in ("title", "question", "summary"):
            for bad_val in ("", "   ", " leading", "trailing ", 7):
                with self.subTest(field=field, value=bad_val):
                    entry = _sample_entry()
                    entry[field] = bad_val
                    with self.assertRaises(ValueError):
                        registry_examples.validate_examples(
                            {"schema_version": 1, "entries": {"a": entry}}
                        )

        for bad_reqs in ([], "not a list", [""], ["  padded"], [123]):
            with self.subTest(requirements=bad_reqs):
                entry = _sample_entry()
                entry["requirements"] = bad_reqs
                with self.assertRaises(ValueError):
                    registry_examples.validate_examples(
                        {"schema_version": 1, "entries": {"a": entry}}
                    )

        bad_steps: list[Any] = [
            [],
            "not a list",
            ["not a dict"],
            [{"summary": "Only summary."}],
            [{"command": "echo hi"}],
            [{"summary": "Extra.", "command": "echo hi", "note": "bad"}],
            [{"summary": "", "command": "echo hi"}],
            [{"summary": "Padded ", "command": "echo hi"}],
            [{"summary": "Ok.", "command": "   "}],
            [{"summary": "Ok.", "command": 42}],
        ]
        for steps in bad_steps:
            with self.subTest(run_steps=steps):
                entry = _sample_entry()
                entry["run_steps"] = steps
                with self.assertRaises(ValueError):
                    registry_examples.validate_examples(
                        {"schema_version": 1, "entries": {"a": entry}}
                    )

        # Malformed TOML adds note and exits 2.
        self._write(self.root, "registry/examples.toml", "schema_version = [broken\n")
        with self.assertRaises(tomllib.TOMLDecodeError) as cm:
            registry_examples.load_examples(self.root)
        self.assertIn("registry/examples.toml", getattr(cm.exception, "__notes__", ()))
        code, _, stderr = self._run_main(["--root", str(self.root), "--check", "examples"])
        self.assertEqual(code, 2)
        self.assertIn("registry/examples.toml", stderr)

        # Missing registry/examples.toml raises FileNotFoundError.
        (self.root / "registry/examples.toml").unlink()
        with self.assertRaises(FileNotFoundError):
            registry_examples.load_examples(self.root)


if __name__ == "__main__":
    unittest.main()
