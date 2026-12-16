#!/usr/bin/env python3
"""Verify the structure, metadata, signing, and relocatability of Caliper.app."""

from __future__ import annotations

import argparse
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK_MACOS_MIN = REPO_ROOT / "scripts" / "check_macos_min.py"

FORBIDDEN_BUILD_PATHS = (b"/" + b"Users/", b"." + b"worktrees", b"cmake-build")
GPU_UNAVAILABLE_MARKERS = (
    "no Metal device",
    "no Metal command queue",
    "the Metal renderer could not start",
    "GLFW init failed",
    "GLFW could not create a window",
)
FONT_ERROR_MARKERS = (
    "using ImGui's built-in font",
    "Caliper Display not found",
    "Sternbild Display not found",
    "IBMPlexSansCondensed-Regular.ttf not found",
    "SourceCodePro-Regular.ttf not found",
)


def _format_cmd_failure(cmd: list[str], proc: subprocess.CompletedProcess[str]) -> str:
    return (
        f"command exited {proc.returncode}: {' '.join(cmd)}\n"
        f"--- stdout ---\n{proc.stdout}\n"
        f"--- stderr ---\n{proc.stderr}"
    )


def _extract_rpaths(otool_output: str) -> list[str]:
    rpaths: list[str] = []
    in_rpath = False
    for line in otool_output.splitlines():
        stripped = line.strip()
        if stripped.startswith("cmd "):
            in_rpath = stripped == "cmd LC_RPATH"
            continue
        if in_rpath and stripped.startswith("path "):
            match = re.match(r"^path\s+(.+?)\s+\(offset\s+\d+\)$", stripped)
            rpaths.append(match.group(1) if match else stripped[5:])
            in_rpath = False
    return rpaths


def _context_snippet(data: bytes, index: int, radius: int = 48) -> str:
    start = max(0, index - radius)
    end = min(len(data), index + radius)
    chunk = data[start:end]
    return "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)


class AppBundleTest(unittest.TestCase):
    bundle_path: Path = Path()
    strict_no_build_paths: bool = False
    require_gpu: bool = False

    _tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    _tmp_root: Path = Path()
    _relocated_bundle: Path = Path()
    _relocated_symlink: Path = Path()
    _relocated_data: Path = Path()
    _relocated_home: Path = Path()

    @classmethod
    def setUpClass(cls) -> None:
        if not cls.bundle_path or not cls.bundle_path.is_dir():
            raise AssertionError(f"bundle directory does not exist: {cls.bundle_path}")

        cls._tmp_ctx = tempfile.TemporaryDirectory(prefix="caliper-bundle-test-")
        cls._tmp_root = Path(cls._tmp_ctx.name)
        moved_root = cls._tmp_root / "moved space"
        apps_dir = moved_root / "Apps"
        bin_dir = moved_root / "bin"
        cls._relocated_data = cls._tmp_root / "data"
        cls._relocated_home = cls._tmp_root / "home"

        apps_dir.mkdir(parents=True, exist_ok=True)
        bin_dir.mkdir(parents=True, exist_ok=True)
        cls._relocated_data.mkdir(parents=True, exist_ok=True)
        cls._relocated_home.mkdir(parents=True, exist_ok=True)

        cls._relocated_bundle = apps_dir / "Caliper.app"
        shutil.copytree(cls.bundle_path, cls._relocated_bundle, symlinks=True)

        cls._relocated_symlink = bin_dir / "caliper"
        cls._relocated_symlink.symlink_to(
            Path("..") / "Apps" / "Caliper.app" / "Contents" / "MacOS" / "caliper"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_ctx is not None:
            cls._tmp_ctx.cleanup()
            cls._tmp_ctx = None

    def _isolated_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self._relocated_home),
            "TMPDIR": str(self._tmp_root),
            "CALIPER_DATA_DIR": str(self._relocated_data),
        }
        if extra:
            env.update(extra)
        return env

    def test_bundle_layout(self) -> None:
        contents = self.bundle_path / "Contents"

        required_files = [
            contents / "Info.plist",
            contents / "PkgInfo",
            contents / "MacOS" / "caliper",
            contents / "MacOS" / "caliper-mcp",
            contents / "MacOS" / "caliper-instrument-host",
            contents / "Resources" / "Caliper.icns",
            contents / "Resources" / "install.sh",
            contents / "Resources" / "demos.json",
            contents / "Resources" / "fonts" / "IBMPlexSansCondensed-Regular.ttf",
            contents / "Resources" / "fonts" / "SourceCodePro-Regular.ttf",
            contents / "Resources" / "fonts" / "CaliperDisplay-Regular.otf",
            contents / "Resources" / "fonts" / "COPYRIGHT-caliperdisplay.txt",
            contents / "Resources" / "icons" / "caliper-icon-minerals-256.png",
            contents / "Resources" / "examples" / "mnist" / "demo.toml",
            contents / "Resources" / "examples" / "mnist" / "mnist.py",
            contents / "Resources" / "examples" / "mnist" / "instruments" / "class_separation" / "class_separation.caliper.toml",
            contents / "Resources" / "examples" / "mnist" / "instruments" / "class_separation" / "class_separation.blueprint.toml",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "1" / "piece.toml",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "1" / "ui.luau",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "3" / "piece.toml",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "3" / "ui.luau",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "4" / "piece.toml",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "4" / "ui.luau",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "5" / "piece.toml",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "5" / "ui.luau",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "7" / "piece.toml",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "7" / "ui.luau",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "8" / "piece.toml",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_class_axes" / "8" / "ui.luau",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_digit_inspector" / "1" / "piece.toml",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_digit_inspector" / "1" / "ui.luau",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_digit_inspector" / "3" / "piece.toml",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_digit_inspector" / "3" / "ui.luau",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_digit_inspector" / "4" / "piece.toml",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_digit_inspector" / "4" / "ui.luau",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_digit_inspector" / "5" / "piece.toml",
            contents / "Resources" / "examples" / "mnist" / "pieces" / "mnist_digit_inspector" / "5" / "ui.luau",
        ]
        for path in required_files:
            self.assertTrue(path.is_file(), f"missing bundle file: {path}")
            self.assertGreater(path.stat().st_size, 0, f"empty bundle file: {path}")

        for exe_name in ("caliper", "caliper-mcp", "caliper-instrument-host"):
            exe_path = contents / "MacOS" / exe_name
            self.assertTrue(
                os.access(exe_path, os.X_OK),
                f"bundle executable is not executable: {exe_path}",
            )

        bundled_installer = contents / "Resources" / "install.sh"
        self.assertTrue(
            os.access(bundled_installer, os.X_OK),
            f"bundled installer script is not executable: {bundled_installer}",
        )

        pkginfo = (contents / "PkgInfo").read_bytes()
        self.assertEqual(pkginfo, b"APPL????", f"unexpected PkgInfo bytes: {pkginfo!r}")

        icns_path = contents / "Resources" / "Caliper.icns"
        icns_bytes = icns_path.read_bytes()
        self.assertGreater(
            len(icns_bytes),
            1024,
            f"Caliper.icns is unexpectedly small ({len(icns_bytes)} bytes)",
        )
        self.assertTrue(
            icns_bytes.startswith(b"icns"),
            f"Caliper.icns does not start with 'icns' magic: {icns_bytes[:4]!r}",
        )

        for rel_dir in ("PlugIns", "Frameworks"):
            dir_path = contents / rel_dir
            self.assertTrue(dir_path.is_dir(), f"missing bundle directory: {dir_path}")

    def test_info_plist(self) -> None:
        plist_path = self.bundle_path / "Contents" / "Info.plist"
        with plist_path.open("rb") as fh:
            info = plistlib.load(fh)

        self.assertEqual(info.get("CFBundleIdentifier"), "ai.caliperapp.caliper")
        self.assertEqual(info.get("CFBundleExecutable"), "caliper")
        self.assertEqual(info.get("CFBundleName"), "Caliper")
        self.assertEqual(info.get("CFBundleDisplayName"), "Caliper")
        self.assertEqual(info.get("CFBundleIconFile"), "Caliper")
        self.assertEqual(info.get("CFBundlePackageType"), "APPL")
        self.assertEqual(info.get("LSMinimumSystemVersion"), "14.0")
        self.assertIs(info.get("NSHighResolutionCapable"), True)
        self.assertIs(info.get("NSSupportsAutomaticGraphicsSwitching"), True)

        for key in ("CFBundleShortVersionString", "CFBundleVersion"):
            value = info.get(key)
            self.assertIsInstance(value, str, f"{key} must be a string")
            self.assertTrue(value and "@" not in value, f"invalid {key}: {value!r}")

        # The bundle shows the release version from registry/versions.toml, not
        # the host compatibility version that an instrument's min_host checks.
        registry = tomllib.loads((REPO_ROOT / "registry" / "versions.toml").read_text(encoding="utf-8"))
        product = registry["entries"]["product"]["value"]
        self.assertEqual(info.get("CFBundleShortVersionString"), product)
        self.assertEqual(info.get("CFBundleVersion"), product)

    def test_demos_catalog(self) -> None:
        demos_path = self.bundle_path / "Contents" / "Resources" / "demos.json"
        self.assertTrue(demos_path.is_file(), f"missing demo catalog: {demos_path}")
        payload = json.loads(demos_path.read_text(encoding="utf-8"))
        self.assertIsInstance(payload, dict)
        self.assertEqual(payload.get("schema_version"), 1)
        demos = payload.get("demos")
        self.assertIsInstance(demos, list)

        by_id = {
            entry["id"]: entry
            for entry in demos
            if isinstance(entry, dict) and isinstance(entry.get("id"), str)
        }
        self.assertIn("mnist", by_id)
        self.assertEqual(by_id["mnist"].get("kind"), "built in")
        self.assertIn("circuit-trace", by_id)
        self.assertEqual(by_id["circuit-trace"].get("kind"), "external")
        self.assertIn("stable-diffusion", by_id)
        self.assertEqual(by_id["stable-diffusion"].get("kind"), "external")

    def test_codesign_verify(self) -> None:
        cmd = ["/usr/bin/codesign", "--verify", "--deep", "--strict", str(self.bundle_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, _format_cmd_failure(cmd, proc))

    def test_macos_min_version(self) -> None:
        self.assertTrue(CHECK_MACOS_MIN.is_file(), f"missing helper script: {CHECK_MACOS_MIN}")
        caliper_bin = self.bundle_path / "Contents" / "MacOS" / "caliper"
        mcp_bin = self.bundle_path / "Contents" / "MacOS" / "caliper-mcp"
        cmd = [sys.executable, str(CHECK_MACOS_MIN), "14.0", str(caliper_bin), str(mcp_bin)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, _format_cmd_failure(cmd, proc))

    def test_relocated_cli_and_mcp(self) -> None:
        self.assertTrue(self._relocated_symlink.is_symlink())
        self.assertEqual(
            self._relocated_symlink.resolve(),
            (self._relocated_bundle / "Contents" / "MacOS" / "caliper").resolve(),
        )

        env = self._isolated_env()

        info_cmd = [str(self._relocated_symlink), "info"]
        info_proc = subprocess.run(
            info_cmd,
            cwd=str(self._tmp_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(info_proc.returncode, 0, _format_cmd_failure(info_cmd, info_proc))
        self.assertIn("caliper", info_proc.stdout.lower(), _format_cmd_failure(info_cmd, info_proc))
        self.assertIn("host ", info_proc.stdout, _format_cmd_failure(info_cmd, info_proc))

        list_cmd = [str(self._relocated_symlink), "list"]
        list_proc = subprocess.run(
            list_cmd,
            cwd=str(self._tmp_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(list_proc.returncode, 0, _format_cmd_failure(list_cmd, list_proc))

        mcp_bin = self._relocated_bundle / "Contents" / "MacOS" / "caliper-mcp"
        mcp_cmd = [str(mcp_bin), "--version"]
        mcp_proc = subprocess.run(
            mcp_cmd,
            cwd=str(self._tmp_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(mcp_proc.returncode, 0, _format_cmd_failure(mcp_cmd, mcp_proc))
        self.assertIn("caliper-mcp", mcp_proc.stdout, _format_cmd_failure(mcp_cmd, mcp_proc))

    def test_relocated_hidden_app_launch(self) -> None:
        cmd = [str(self._relocated_symlink), "--hidden"]
        env = self._isolated_env(
            {
                "CALIPER_EXIT_AFTER": "0.25",
                "CALIPER_AGENT_OFFLINE": "1",
            }
        )
        proc = subprocess.run(
            cmd,
            cwd=str(self._tmp_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        combined = f"{proc.stdout}\n{proc.stderr}"

        if proc.returncode != 0:
            if (
                any(marker in combined for marker in GPU_UNAVAILABLE_MARKERS)
                and not self.require_gpu
            ):
                self.skipTest("hidden app run skipped: Metal GPU unavailable in this environment")
            self.fail(_format_cmd_failure(cmd, proc))

        self.assertIn("Caliper", proc.stdout, _format_cmd_failure(cmd, proc))
        for marker in FONT_ERROR_MARKERS:
            self.assertNotIn(
                marker,
                proc.stderr,
                f"house fonts failed to load from relocated bundle ({marker!r}):\n"
                + _format_cmd_failure(cmd, proc),
            )

    def test_strict_no_build_paths(self) -> None:
        if not self.strict_no_build_paths:
            self.skipTest("--strict-no-build-paths not enabled")

        binaries = [
            self.bundle_path / "Contents" / "MacOS" / "caliper",
            self.bundle_path / "Contents" / "MacOS" / "caliper-mcp",
            self.bundle_path / "Contents" / "MacOS" / "caliper-instrument-host",
        ]
        for binary in binaries:
            otool_cmd = ["/usr/bin/otool", "-l", str(binary)]
            proc = subprocess.run(otool_cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, _format_cmd_failure(otool_cmd, proc))

            for rpath in _extract_rpaths(proc.stdout):
                rpath_bytes = rpath.encode("utf-8", errors="replace")
                for forbidden in FORBIDDEN_BUILD_PATHS:
                    self.assertNotIn(
                        forbidden,
                        rpath_bytes,
                        f"{binary} has LC_RPATH containing {forbidden.decode()!r}: {rpath!r}",
                    )

            raw_bytes = binary.read_bytes()
            for forbidden in FORBIDDEN_BUILD_PATHS:
                idx = raw_bytes.find(forbidden)
                if idx != -1:
                    snippet = _context_snippet(raw_bytes, idx)
                    self.fail(
                        f"{binary} contains forbidden build path bytes {forbidden.decode()!r} "
                        f"at offset {idx}: {snippet!r}"
                    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify layout, Info.plist, codesign, min macOS, and relocatability of Caliper.app."
    )
    parser.add_argument(
        "--bundle",
        required=True,
        help="Path to Caliper.app bundle to verify.",
    )
    parser.add_argument(
        "--strict-no-build-paths",
        action="store_true",
        help="Assert no home, worktree, or cmake-build paths appear in LC_RPATH or binary bytes.",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail instead of skipping when Metal GPU is unavailable.",
    )
    args, remaining = parser.parse_known_args(argv)

    AppBundleTest.bundle_path = Path(args.bundle).resolve()
    AppBundleTest.strict_no_build_paths = bool(args.strict_no_build_paths)
    AppBundleTest.require_gpu = bool(args.require_gpu)

    suite_argv = [sys.argv[0], *remaining]
    program = unittest.main(module=__name__, argv=suite_argv, exit=False)
    return 0 if program.result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
