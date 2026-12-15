#!/usr/bin/env python3
"""Self-contained offline unit tests for scripts/install.sh."""

from __future__ import annotations

import hashlib
import os
import plistlib
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SCRIPT = REPO_ROOT / "scripts" / "install.sh"
MINIMAL_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"
ARCHIVE_NAME = "Caliper-macos-arm64.tar.gz"
WHEEL_NAME = "caliper-0.1.0-py3-none-any.whl"
PROFILE_BEGIN = "# >>> caliper initialize >>>"
PROFILE_END = "# <<< caliper initialize <<<"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_stub_wheel(dest: Path) -> None:
    metadata = (
        "Metadata-Version: 2.1\n"
        "Name: caliper\n"
        "Version: 0.1.0\n"
        "Summary: Synthetic wheel for installer tests\n"
    )
    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: test_install_script\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    )
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("caliper/__init__.py", '__version__ = "0.1.0"\n')
        zf.writestr("caliper-0.1.0.dist-info/METADATA", metadata)
        zf.writestr("caliper-0.1.0.dist-info/WHEEL", wheel_meta)
        zf.writestr(
            "caliper-0.1.0.dist-info/RECORD",
            "caliper/__init__.py,,\n"
            "caliper-0.1.0.dist-info/METADATA,,\n"
            "caliper-0.1.0.dist-info/WHEEL,,\n"
            "caliper-0.1.0.dist-info/RECORD,,\n",
        )


def _build_synthetic_bundle(bundle_dir: Path) -> None:
    contents = bundle_dir / "Contents"
    macos_dir = contents / "MacOS"
    py_dir = contents / "Resources" / "python"
    macos_dir.mkdir(parents=True, exist_ok=True)
    py_dir.mkdir(parents=True, exist_ok=True)

    plist = {
        "CFBundleIdentifier": "ai.caliperapp.caliper",
        "CFBundleExecutable": "caliper",
        "CFBundleName": "Caliper",
        "CFBundleDisplayName": "Caliper",
        "CFBundleShortVersionString": "0.1.0",
        "CFBundleVersion": "0.1.0",
        "CFBundlePackageType": "APPL",
        "LSMinimumSystemVersion": "14.0",
    }
    with (contents / "Info.plist").open("wb") as fh:
        plistlib.dump(plist, fh)

    caliper_stub = macos_dir / "caliper"
    caliper_stub.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        'cmd="${1:-}"\n'
        'case "$cmd" in\n'
        "  info)\n"
        '    printf "caliper 0.1.0 synthetic\\n"\n'
        "    ;;\n"
        "  setup)\n"
        "    shift\n"
        '    if [ -n "${CALIPER_DATA_DIR:-}" ]; then\n'
        '      mkdir -p "$CALIPER_DATA_DIR"\n'
        '      printf "setup:%s\\n" "$*" >> "$CALIPER_DATA_DIR/setup-calls.log"\n'
        "    fi\n"
        '    printf "setup ok: %s\\n" "$*"\n'
        "    ;;\n"
        "  demo)\n"
        "    shift\n"
        '    if [ -n "${CALIPER_DATA_DIR:-}" ]; then\n'
        '      mkdir -p "$CALIPER_DATA_DIR"\n'
        '      printf "demo:%s\\n" "$*" >> "$CALIPER_DATA_DIR/demo-calls.log"\n'
        "    fi\n"
        '    if [ "${CALIPER_STUB_DEMO_FAIL:-0}" = "1" ] || [ "${2:-}" = "broken-demo" ]; then\n'
        '      printf "caliper: demo install failed: %s\\n" "$*" >&2\n'
        "      exit 1\n"
        "    fi\n"
        '    printf "demo ok: %s\\n" "$*"\n'
        "    ;;\n"
        "  *)\n"
        '    printf "unexpected command: %s\\n" "$*" >&2\n'
        "    exit 2\n"
        "    ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    caliper_stub.chmod(0o755)

    _build_stub_wheel(py_dir / WHEEL_NAME)
    (py_dir / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (py_dir / "requirements.lock").write_text(
        "# synthetic lockfile\n"
        "synthetic-dep==1.0.0 --hash=sha256:" + ("0" * 64) + "\n",
        encoding="utf-8",
    )

    bundled_install = contents / "Resources" / "install.sh"
    shutil.copy2(INSTALL_SCRIPT, bundled_install)
    bundled_install.chmod(0o755)


def _create_mock_uv(path: Path) -> None:
    path.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        'if [ -n "${UV_MOCK_LOG:-}" ]; then\n'
        '  printf "ARGS=%s|PYDIR=%s|CACHEDIR=%s\\n" "$*" "${UV_PYTHON_INSTALL_DIR:-}" "${UV_CACHE_DIR:-}" >> "$UV_MOCK_LOG"\n'
        "fi\n"
        'if [ -n "${UV_CACHE_DIR:-}" ]; then\n'
        '  mkdir -p "$UV_CACHE_DIR"\n'
        '  printf "cache\\n" > "$UV_CACHE_DIR/marker"\n'
        "fi\n"
        'sub="${1:-}"\n'
        'case "$sub" in\n'
        "  venv)\n"
        "    shift\n"
        '    venv_dir=""\n'
        '    while [ "$#" -gt 0 ]; do\n'
        '      case "$1" in\n'
        "        --python)\n"
        "          shift 2\n"
        "          ;;\n"
        "        -*)\n"
        "          shift\n"
        "          ;;\n"
        "        *)\n"
        '          venv_dir="$1"\n'
        "          shift\n"
        "          ;;\n"
        "      esac\n"
        "    done\n"
        '    [ -n "$venv_dir" ] || exit 2\n'
        '    mkdir -p "$venv_dir/bin"\n'
        '    cat > "$venv_dir/bin/python" <<\'PYEOF\'\n'
        "#!/bin/sh\n"
        'printf "Python 3.12.0 (mock)\\n"\n'
        'printf "%s %s\\n" "$0" "$*"\n'
        'printf "PYDIR=%s|CACHEDIR=%s\\n" "${UV_PYTHON_INSTALL_DIR:-}" "${UV_CACHE_DIR:-}"\n'
        'test -z "$(ls -A "$TMPDIR")"\n'
        "PYEOF\n"
        '    chmod 0755 "$venv_dir/bin/python"\n'
        "    ;;\n"
        "  build)\n"
        "    shift\n"
        '    out_dir=""\n'
        '    while [ "$#" -gt 0 ]; do\n'
        '      case "$1" in\n'
        '        --out-dir) out_dir="$2"; shift 2 ;;\n'
        '        *) shift ;;\n'
        "      esac\n"
        "    done\n"
        '    [ -n "$out_dir" ] || exit 2\n'
        '    mkdir -p "$out_dir"\n'
        '    touch "$out_dir/caliper-0.1.0-cp312-cp312-linux_aarch64.whl"\n'
        "    ;;\n"
        "  pip)\n"
        '    [ "${2:-}" = "install" ] || exit 2\n'
        "    shift 2\n"
        '    py_bin=""\n'
        '    compiled=""\n'
        '    while [ "$#" -gt 0 ]; do\n'
        '      case "$1" in\n'
        "        --python)\n"
        '          py_bin="$2"\n'
        '          [ -x "$py_bin" ] || exit 3\n'
        "          shift 2\n"
        "          ;;\n"
        "        -r)\n"
        '          [ -f "$2" ] || exit 4\n'
        "          shift 2\n"
        "          ;;\n"
        "        --reinstall-package|--find-links|--index-url|--link-mode)\n"
        "          shift 2\n"
        "          ;;\n"
        "        --compile-bytecode)\n"
        '          compiled=1\n'
        "          shift\n"
        "          ;;\n"
        "        --require-hashes|--no-deps|torch==*|torchvision==*)\n"
        "          shift\n"
        "          ;;\n"
        "        *)\n"
        '          [ -f "$1" ] || exit 5\n'
        '          [ "${UV_MOCK_FAIL_WHEEL:-0}" != "1" ] || exit 8\n'
        "          shift\n"
        "          ;;\n"
        "      esac\n"
        "    done\n"
        '    [ -n "$py_bin" ] || exit 6\n'
        '    [ -n "$compiled" ] || exit 7\n'
        "    ;;\n"
        "  *)\n"
        '    printf "mock uv unexpected subcommand: %s\\n" "$*" >&2\n'
        "    exit 2\n"
        "    ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def _create_release_dir(dist_dir: Path, bundle_dir: Path) -> Path:
    dist_dir.mkdir(parents=True, exist_ok=True)
    archive = dist_dir / ARCHIVE_NAME
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(bundle_dir, arcname="Caliper.app")
    sums = dist_dir / "SHA256SUMS"
    sums.write_text(f"{_sha256_file(archive)}  {ARCHIVE_NAME}\n", encoding="utf-8")
    return archive


class InstallScriptTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="caliper-install-test-")
        self.root = Path(self._tmp.name)
        self.bundle_src = self.root / "fixture" / "Caliper.app"
        _build_synthetic_bundle(self.bundle_src)

        self.dist_dir = self.root / "dist"
        self.archive_path = _create_release_dir(self.dist_dir, self.bundle_src)

        self.mock_uv = self.root / "mock-uv"
        _create_mock_uv(self.mock_uv)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _base_env(
        self,
        home: Path,
        *,
        uv_log: Path | None = None,
        extra: dict[str, str] | None = None,
    ) -> dict[str, str]:
        env = {
            "PATH": MINIMAL_PATH,
            "HOME": str(home),
            "TMPDIR": str(self.root / "tmp"),
            "UV_BIN": str(self.mock_uv),
        }
        (self.root / "tmp").mkdir(parents=True, exist_ok=True)
        if uv_log is not None:
            env["UV_MOCK_LOG"] = str(uv_log)
        if extra:
            env.update(extra)
        return env

    def _run_install(
        self,
        args: list[str],
        env: dict[str, str],
        *,
        via_stdin: bool = False,
        script_path: Path = INSTALL_SCRIPT,
    ) -> subprocess.CompletedProcess[str]:
        if via_stdin:
            script_text = script_path.read_text(encoding="utf-8")
            cmd = ["/bin/sh", "-s", "--", *args]
            return subprocess.run(
                cmd,
                input=script_text,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        cmd = ["/bin/sh", str(script_path), *args]
        return subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def test_help_and_unsupported_arch_refusal(self) -> None:
        home = self.root / "home-help"
        home.mkdir()

        help_proc = self._run_install(["--help"], self._base_env(home))
        self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
        self.assertIn("--prefix", help_proc.stdout)
        self.assertIn("--from", help_proc.stdout)
        self.assertIn("--app-dir", help_proc.stdout)
        self.assertIn("--cli-only", help_proc.stdout)
        self.assertIn("--runtime-only", help_proc.stdout)
        self.assertIn("--features", help_proc.stdout)
        self.assertIn("--demos", help_proc.stdout)
        self.assertIn("--accept-license", help_proc.stdout)
        self.assertIn("--no-models", help_proc.stdout)
        self.assertIn("--uninstall", help_proc.stdout)
        self.assertIn("--purge", help_proc.stdout)
        self.assertIn("--linux-producer", help_proc.stdout)

        fake_bin = self.root / "fake-bin-x86"
        fake_bin.mkdir()
        fake_uname = fake_bin / "uname"
        fake_uname.write_text(
            "#!/bin/sh\n"
            'if [ "${1:-}" = "-s" ]; then echo Darwin; else echo x86_64; fi\n',
            encoding="utf-8",
        )
        fake_uname.chmod(0o755)

        bad_arch_env = self._base_env(
            home,
            extra={"PATH": f"{fake_bin}:{MINIMAL_PATH}"},
        )
        bad_arch = self._run_install([], bad_arch_env)
        self.assertEqual(bad_arch.returncode, 1)
        self.assertIn("x86_64", bad_arch.stderr)
        self.assertIn("Windows", bad_arch.stderr)

        fake_uname.write_text(
            "#!/bin/sh\n"
            'if [ "${1:-}" = "-s" ]; then echo Linux; else echo aarch64; fi\n',
            encoding="utf-8",
        )
        bad_os = self._run_install([], bad_arch_env)
        self.assertEqual(bad_os.returncode, 1)
        self.assertIn("Linux", bad_os.stderr)

    def test_linux_producer_source_install(self) -> None:
        home = self.root / "linux-home"
        home.mkdir()
        prefix = home / "private producer"
        checkout = self.root / "source checkout"
        script = checkout / "scripts" / "install.sh"
        script.parent.mkdir(parents=True)
        shutil.copy2(INSTALL_SCRIPT, script)
        (checkout / "pyproject.toml").touch()
        glfw = checkout / "third_party" / "glfw"
        glfw.mkdir(parents=True)
        (glfw / "CMakeLists.txt").touch()

        fake_bin = self.root / "fake-bin-linux"
        fake_bin.mkdir()
        fake_uname = fake_bin / "uname"
        fake_uname.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "-s" ]; then echo Linux; else echo aarch64; fi\n',
            encoding="utf-8",
        )
        fake_uname.chmod(0o755)
        uv_log = self.root / "linux-uv.log"
        env = self._base_env(home, uv_log=uv_log, extra={"PATH": f"{fake_bin}:{MINIMAL_PATH}"})

        args = ["--linux-producer", "--prefix", str(prefix)]
        demo = [*args, "--demos", "mnist"]
        env.update(UV_PYTHON_INSTALL_DIR=str(home / "python"), UV_CACHE_DIR=str(home / "cache"))
        proc = self._run_install(demo, env, script_path=script)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        runtime = prefix / "share" / "caliper"
        python = runtime / "venv" / "bin" / "python"
        self.assertTrue(os.access(python, os.X_OK))
        self.assertIn(f"{python} -I -m caliper.examples.mnist --mode app --device cuda", proc.stdout)
        self.assertIn(f"PYDIR={env['UV_PYTHON_INSTALL_DIR']}|CACHEDIR={env['UV_CACHE_DIR']}", proc.stdout)
        venv, build, cuda, install = uv_log.read_text(encoding="utf-8").splitlines()
        self.assertIn("ARGS=venv --managed-python --python 3.12", venv)
        self.assertIn(f"PYDIR={runtime / 'python'}", venv)
        self.assertIn(f"ARGS=build --wheel --python {python}", build)
        self.assertIn(f" {checkout.resolve()}|", build)
        self.assertIn(f"ARGS=pip install --python {python}", cuda)
        self.assertIn("--index-url https://download.pytorch.org/whl/cu132", cuda)
        self.assertIn("torch==2.15.0+cu132 torchvision==0.29.1+cu132", cuda)
        self.assertIn(f"ARGS=pip install --python {python}", install)
        self.assertIn("caliper-0.1.0-cp312-cp312-linux_aarch64.whl", install)
        self.assertFalse((prefix / "Applications").exists())
        self.assertFalse((home / ".zprofile").exists())
        self.assertEqual(list(Path(env["TMPDIR"]).iterdir()), [])

        install_only = self._run_install(args, env, script_path=script)
        self.assertEqual(install_only.returncode, 0, install_only.stderr)
        self.assertIn(str(prefix.resolve() / "share/caliper/venv/bin/python"), install_only.stdout)
        self.assertNotIn("Python 3.12.0 (mock)", install_only.stdout)

        # A failed wheel update must not start the previously installed demo.
        env["UV_MOCK_FAIL_WHEEL"] = "1"
        failed = self._run_install(demo, env, script_path=script)
        self.assertEqual(failed.returncode, 8, failed.stderr)
        self.assertNotIn("Python 3.12.0 (mock)", failed.stdout)
        self.assertEqual(list(Path(env["TMPDIR"]).iterdir()), [])

    def test_checksum_verification_and_dist_dir_install(self) -> None:
        home = self.root / "home-dist"
        home.mkdir()
        prefix = self.root / "prefix dist"
        uv_log = self.root / "uv-dist.log"

        tampered_dir = self.root / "tampered-dist"
        shutil.copytree(self.dist_dir, tampered_dir)
        with (tampered_dir / ARCHIVE_NAME).open("ab") as fh:
            fh.write(b"tampered")

        bad_proc = self._run_install(
            ["--from", str(tampered_dir), "--prefix", str(prefix)],
            self._base_env(home, uv_log=uv_log),
        )
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertIn("SHA-256 mismatch", bad_proc.stderr)
        self.assertFalse(prefix.exists())

        ok_proc = self._run_install(
            ["--from", str(self.dist_dir), "--prefix", str(prefix)],
            self._base_env(home, uv_log=uv_log),
        )
        self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)

        app_bundle = prefix / "Applications" / "Caliper.app"
        cli_link = prefix / "bin" / "caliper"
        runtime_dir = prefix / "share" / "caliper"

        self.assertTrue((app_bundle / "Contents" / "Info.plist").is_file())
        self.assertTrue(cli_link.is_symlink())
        self.assertEqual(
            os.readlink(cli_link),
            "../Applications/Caliper.app/Contents/MacOS/caliper",
        )
        self.assertTrue((runtime_dir / "bin" / "uv").is_file())
        self.assertTrue(os.access(runtime_dir / "bin" / "uv", os.X_OK))
        self.assertTrue((runtime_dir / "venv" / "bin" / "python").is_file())
        self.assertFalse((runtime_dir / ".uv-cache").exists())
        self.assertFalse((home / ".cache").exists())

        info_proc = subprocess.run(
            [str(cli_link), "info"],
            env={"PATH": MINIMAL_PATH, "HOME": str(home)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(info_proc.returncode, 0, info_proc.stderr)
        self.assertIn("caliper 0.1.0 synthetic", info_proc.stdout)

        uv_calls = uv_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(uv_calls), 3, uv_calls)
        self.assertIn(f"ARGS=venv --python 3.12 {runtime_dir / 'venv'}|", uv_calls[0])
        self.assertIn(f"PYDIR={runtime_dir / 'python'}|", uv_calls[0])
        self.assertIn(f"CACHEDIR={runtime_dir / '.uv-cache'}", uv_calls[0])
        self.assertIn("--require-hashes -r", uv_calls[1])
        self.assertIn("requirements.lock", uv_calls[1])
        self.assertIn("--reinstall-package caliper --no-deps", uv_calls[2])
        self.assertIn(WHEEL_NAME, uv_calls[2])

        zprofile = (home / ".zprofile").read_text(encoding="utf-8")
        self.assertEqual(zprofile.count(PROFILE_BEGIN), 1)
        self.assertEqual(zprofile.count(PROFILE_END), 1)
        self.assertIn(str(prefix / "bin"), zprofile)

    def test_idempotent_reinstall(self) -> None:
        home = self.root / "home-idem"
        home.mkdir()
        prefix = self.root / "prefix-idem"
        uv_log = self.root / "uv-idem.log"
        env = self._base_env(home, uv_log=uv_log)

        first = self._run_install(
            ["--from", str(self.dist_dir), "--prefix", str(prefix)],
            env,
        )
        self.assertEqual(first.returncode, 0, first.stderr)

        second = self._run_install(
            ["--from", str(self.dist_dir), "--prefix", str(prefix)],
            env,
        )
        self.assertEqual(second.returncode, 0, second.stderr)

        cli_link = prefix / "bin" / "caliper"
        self.assertTrue(cli_link.is_symlink())
        self.assertTrue((prefix / "Applications" / "Caliper.app" / "Contents" / "Info.plist").is_file())

        zprofile = (home / ".zprofile").read_text(encoding="utf-8")
        self.assertEqual(zprofile.count(PROFILE_BEGIN), 1)
        self.assertEqual(zprofile.count(PROFILE_END), 1)

        uv_calls = uv_log.read_text(encoding="utf-8").splitlines()
        venv_calls = [line for line in uv_calls if "ARGS=venv " in line]
        self.assertEqual(len(venv_calls), 1, uv_calls)

    def test_zprofile_preservation_and_clean_uninstall(self) -> None:
        # Case 1: Fresh HOME without .zprofile -> uninstall leaves prefix & HOME empty.
        fresh_home = self.root / "home-fresh"
        fresh_home.mkdir()
        fresh_prefix = self.root / "prefix-fresh"
        fresh_env = self._base_env(fresh_home)

        inst = self._run_install(
            ["--from", str(self.dist_dir), "--prefix", str(fresh_prefix)],
            fresh_env,
        )
        self.assertEqual(inst.returncode, 0, inst.stderr)
        self.assertTrue((fresh_home / ".zprofile").is_file())

        uninst = self._run_install(
            ["--uninstall", "--prefix", str(fresh_prefix)],
            fresh_env,
        )
        self.assertEqual(uninst.returncode, 0, uninst.stderr)
        self.assertFalse(fresh_prefix.exists())
        self.assertFalse((fresh_home / ".zprofile").exists())
        self.assertEqual(list(fresh_home.iterdir()), [])

        # Case 2: Pre-existing lines in .zprofile are preserved across install and uninstall.
        existing_home = self.root / "home-existing"
        existing_home.mkdir()
        existing_prefix = self.root / "prefix-existing"
        zprofile_path = existing_home / ".zprofile"
        original_lines = "# user setup\nexport MY_CUSTOM_TOOL=/opt/custom\n"
        zprofile_path.write_text(original_lines, encoding="utf-8")

        existing_env = self._base_env(existing_home)
        inst2 = self._run_install(
            ["--from", str(self.dist_dir), "--prefix", str(existing_prefix)],
            existing_env,
        )
        self.assertEqual(inst2.returncode, 0, inst2.stderr)
        after_install = zprofile_path.read_text(encoding="utf-8")
        self.assertIn("# user setup\n", after_install)
        self.assertIn("export MY_CUSTOM_TOOL=/opt/custom\n", after_install)
        self.assertEqual(after_install.count(PROFILE_BEGIN), 1)

        uninst2 = self._run_install(
            ["--uninstall", "--prefix", str(existing_prefix)],
            existing_env,
        )
        self.assertEqual(uninst2.returncode, 0, uninst2.stderr)
        self.assertFalse(existing_prefix.exists())
        self.assertTrue(zprofile_path.is_file())
        self.assertEqual(zprofile_path.read_text(encoding="utf-8"), original_lines)

        # Case 3: --no-modify-path does not touch .zprofile.
        nomod_home = self.root / "home-nomod"
        nomod_home.mkdir()
        nomod_prefix = self.root / "prefix-nomod"
        inst3 = self._run_install(
            [
                "--from",
                str(self.dist_dir),
                "--prefix",
                str(nomod_prefix),
                "--no-modify-path",
            ],
            self._base_env(nomod_home),
        )
        self.assertEqual(inst3.returncode, 0, inst3.stderr)
        self.assertFalse((nomod_home / ".zprofile").exists())

    def test_features_forwarding(self) -> None:
        home = self.root / "home-features"
        home.mkdir()
        prefix = self.root / "prefix-features"

        proc = self._run_install(
            [
                "--from",
                str(self.dist_dir),
                "--prefix",
                str(prefix),
                "--features",
                "torch,interp",
            ],
            self._base_env(home),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        setup_log = prefix / "share" / "caliper" / "setup-calls.log"
        self.assertTrue(setup_log.is_file(), proc.stdout + proc.stderr)
        self.assertEqual(setup_log.read_text(encoding="utf-8").strip(), "setup:torch interp")

    def test_archive_bundle_skip_lock_and_stdin_modes(self) -> None:
        # Install directly from .tar.gz archive via piped stdin with CALIPER_INSTALL_SKIP_LOCK=1.
        home_tar = self.root / "home-tar"
        home_tar.mkdir()
        prefix_tar = self.root / "prefix-tar"
        uv_log_tar = self.root / "uv-tar.log"
        proc_tar = self._run_install(
            ["--from", str(self.archive_path), "--prefix", str(prefix_tar)],
            self._base_env(
                home_tar,
                uv_log=uv_log_tar,
                extra={"CALIPER_INSTALL_SKIP_LOCK": "1"},
            ),
            via_stdin=True,
        )
        self.assertEqual(proc_tar.returncode, 0, proc_tar.stderr)
        uv_calls_tar = uv_log_tar.read_text(encoding="utf-8")
        self.assertNotIn("--require-hashes", uv_calls_tar)
        self.assertIn("--reinstall-package caliper --no-deps", uv_calls_tar)

        # Install directly from a Caliper.app bundle directory with UV_FIND_LINKS + skip lock.
        home_app = self.root / "home-app"
        home_app.mkdir()
        prefix_app = self.root / "prefix-app"
        uv_log_app = self.root / "uv-app.log"
        wheelhouse = self.root / "wheelhouse"
        wheelhouse.mkdir()
        proc_app = self._run_install(
            ["--from", str(self.bundle_src), "--prefix", str(prefix_app)],
            self._base_env(
                home_app,
                uv_log=uv_log_app,
                extra={
                    "CALIPER_INSTALL_SKIP_LOCK": "1",
                    "UV_FIND_LINKS": str(wheelhouse),
                },
            ),
        )
        self.assertEqual(proc_app.returncode, 0, proc_app.stderr)
        self.assertTrue((prefix_app / "Applications" / "Caliper.app" / "Contents" / "Info.plist").is_file())
        self.assertTrue(stat.S_ISLNK((prefix_app / "bin" / "caliper").lstat().st_mode))
        uv_calls_app = uv_log_app.read_text(encoding="utf-8")
        self.assertIn(f"--find-links {wheelhouse}", uv_calls_app)
        self.assertNotIn("--no-deps", uv_calls_app)

    def test_uninstall_preserves_user_data_and_purge_removes_caliper_data(self) -> None:
        home = self.root / "home-userdata"
        home.mkdir()
        prefix = self.root / "prefix-userdata"
        app_data = home / "Library" / "Application Support" / "Caliper"
        cache_dir = home / "Library" / "Caches" / "Caliper"

        # Seed user data before initial install and reinstall to verify install/upgrade never deletes it.
        (app_data / "workspace").mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        ws_file = app_data / "workspace" / "experiment.blueprint.toml"
        db_file = app_data / "metrics.duckdb"
        settings_file = app_data / "widget-agent.json"
        cache_file = cache_dir / "shader.cache"

        ws_bytes = b'caliper_blueprint = 4\n[blueprint]\ntitle = "Experiment"\n'
        db_bytes = b"DUCKDB-USER-DATA\x00\x01\x02"
        settings_bytes = b'{"preset": "ollama"}\n'
        ws_file.write_bytes(ws_bytes)
        db_file.write_bytes(db_bytes)
        settings_file.write_bytes(settings_bytes)
        cache_file.write_bytes(b"cached")

        shared_env = self._base_env(home, extra={"CALIPER_DATA_DIR": str(app_data)})
        inst1 = self._run_install(
            ["--from", str(self.dist_dir), "--prefix", str(prefix)],
            shared_env,
        )
        self.assertEqual(inst1.returncode, 0, inst1.stderr)
        inst2 = self._run_install(
            ["--from", str(self.dist_dir), "--prefix", str(prefix)],
            shared_env,
        )
        self.assertEqual(inst2.returncode, 0, inst2.stderr)

        # Runtime files and user files coexist in app_data; user files are untouched.
        self.assertTrue((app_data / "bin" / "uv").is_file())
        self.assertTrue((app_data / "venv" / "bin" / "python").is_file())
        self.assertTrue((app_data / "wheels" / WHEEL_NAME).is_file())
        self.assertEqual(ws_file.read_bytes(), ws_bytes)
        self.assertEqual(db_file.read_bytes(), db_bytes)
        self.assertEqual(settings_file.read_bytes(), settings_bytes)

        # --purge without --uninstall is rejected.
        bad_purge = self._run_install(["--purge"], self._base_env(home))
        self.assertNotEqual(bad_purge.returncode, 0)
        self.assertIn("--purge requires --uninstall", bad_purge.stderr)

        # --uninstall removes installer runtime, app, CLI link, cache, and profile block, keeping user data.
        uninst = self._run_install(
            ["--uninstall", "--prefix", str(prefix)],
            self._base_env(home),
        )
        self.assertEqual(uninst.returncode, 0, uninst.stderr)
        self.assertFalse(prefix.exists())
        self.assertFalse(cache_dir.exists())
        self.assertFalse((home / ".zprofile").exists())
        self.assertFalse((app_data / "bin").exists())
        self.assertFalse((app_data / "python").exists())
        self.assertFalse((app_data / "venv").exists())
        self.assertFalse((app_data / "wheels").exists())

        remaining = sorted(str(p.relative_to(app_data)) for p in app_data.rglob("*"))
        self.assertEqual(
            remaining,
            ["metrics.duckdb", "widget-agent.json", "workspace", "workspace/experiment.blueprint.toml"],
        )
        self.assertEqual(ws_file.read_bytes(), ws_bytes)
        self.assertEqual(db_file.read_bytes(), db_bytes)
        self.assertEqual(settings_file.read_bytes(), settings_bytes)

        # Output names what was kept, where, and the --uninstall --purge command.
        self.assertIn(str(app_data), uninst.stdout)
        self.assertIn("metrics.duckdb", uninst.stdout)
        self.assertIn("widget-agent.json", uninst.stdout)
        self.assertIn("workspace/", uninst.stdout)
        self.assertIn("--uninstall --purge", uninst.stdout)

        # --uninstall --purge removes the Caliper app-data folder completely.
        purge_proc = self._run_install(
            ["--uninstall", "--purge", "--prefix", str(prefix)],
            self._base_env(home),
        )
        self.assertEqual(purge_proc.returncode, 0, purge_proc.stderr)
        self.assertFalse(app_data.exists())
        self.assertEqual(list(home.iterdir()), [])

    def test_purge_refuses_unrecognized_or_unsafe_directories(self) -> None:
        home = self.root / "home-guard"
        home.mkdir()
        (home / ".zshrc").write_text("# user shell\n", encoding="utf-8")
        prefix = self.root / "prefix-guard"
        unrelated = self.root / "my-documents"
        unrelated.mkdir()
        note = unrelated / "notes.txt"
        note.write_text("do not delete\n", encoding="utf-8")

        bad_custom = self._run_install(
            ["--uninstall", "--purge", "--prefix", str(prefix)],
            self._base_env(home, extra={"CALIPER_DATA_DIR": str(unrelated)}),
        )
        self.assertNotEqual(bad_custom.returncode, 0)
        self.assertIn("cannot be identified as Caliper's", bad_custom.stderr)
        self.assertTrue(note.is_file())

        bad_home = self._run_install(
            ["--uninstall", "--purge", "--prefix", str(prefix)],
            self._base_env(home, extra={"CALIPER_DATA_DIR": str(home)}),
        )
        self.assertNotEqual(bad_home.returncode, 0)
        self.assertIn("cannot be identified as Caliper's", bad_home.stderr)
        self.assertTrue((home / ".zshrc").is_file())

    def test_dmg_bundled_install_cli_runtime_and_uninstall(self) -> None:
        home = self.root / "home-dmg"
        home.mkdir()
        scratch_apps = self.root / "scratch-apps"
        scratch_apps.mkdir()
        installed_app = scratch_apps / "Caliper.app"
        shutil.copytree(self.bundle_src, installed_app, symlinks=True)

        bundled_script = installed_app / "Contents" / "Resources" / "install.sh"
        self.assertTrue(bundled_script.is_file())
        self.assertTrue(os.access(bundled_script, os.X_OK))

        sentinel = installed_app / "Contents" / "Resources" / "sentinel.txt"
        sentinel.write_text("do-not-overwrite\n", encoding="utf-8")

        uv_log = self.root / "uv-dmg.log"
        env = self._base_env(home, uv_log=uv_log)
        app_data = home / "Library" / "Application Support" / "Caliper"
        cache_dir = home / "Library" / "Caches" / "Caliper"
        cli_link = home / ".local" / "bin" / "caliper"
        zprofile_path = home / ".zprofile"

        # Step 1: --cli-only links CLI and updates .zprofile without touching runtime or Caliper.app.
        cli_proc = self._run_install(["--cli-only"], env, script_path=bundled_script)
        self.assertEqual(cli_proc.returncode, 0, cli_proc.stderr)
        self.assertTrue(cli_link.is_symlink())
        self.assertEqual(
            os.readlink(cli_link),
            str((installed_app / "Contents" / "MacOS" / "caliper").resolve()),
        )
        self.assertTrue(sentinel.is_file())
        self.assertFalse((app_data / "venv").exists())
        self.assertFalse(app_data.exists())
        self.assertFalse(uv_log.exists())

        info_proc = subprocess.run(
            [str(cli_link), "info"],
            env={"PATH": MINIMAL_PATH, "HOME": str(home)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(info_proc.returncode, 0, info_proc.stderr)
        self.assertIn("caliper 0.1.0 synthetic", info_proc.stdout)

        zprofile_after_cli = zprofile_path.read_text(encoding="utf-8")
        self.assertEqual(zprofile_after_cli.count(PROFILE_BEGIN), 1)
        self.assertEqual(zprofile_after_cli.count(PROFILE_END), 1)
        self.assertIn(str(home / ".local" / "bin"), zprofile_after_cli)

        # Step 2: --runtime-only sets up private runtime without altering Caliper.app or .zprofile.
        rt_proc = self._run_install(["--runtime-only"], env, script_path=bundled_script)
        self.assertEqual(rt_proc.returncode, 0, rt_proc.stderr)
        self.assertTrue(sentinel.is_file())
        self.assertTrue((app_data / "bin" / "uv").is_file())
        self.assertTrue(os.access(app_data / "bin" / "uv", os.X_OK))
        self.assertTrue((app_data / "venv" / "bin" / "python").is_file())
        self.assertTrue((app_data / "wheels" / WHEEL_NAME).is_file())
        self.assertFalse((app_data / ".uv-cache").exists())
        self.assertEqual(zprofile_path.read_text(encoding="utf-8"), zprofile_after_cli)

        uv_calls = uv_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(uv_calls), 3, uv_calls)
        self.assertIn(f"ARGS=venv --python 3.12 {app_data / 'venv'}|", uv_calls[0])
        self.assertIn("--require-hashes -r", uv_calls[1])
        self.assertIn(WHEEL_NAME, uv_calls[2])

        # Step 3: Seed user data and cache.
        (app_data / "workspace").mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        ws_file = app_data / "workspace" / "saved.blueprint.toml"
        db_file = app_data / "metrics.duckdb"
        settings_file = app_data / "widget-agent.json"
        (cache_dir / "shader.cache").write_bytes(b"cached")

        ws_bytes = b'caliper_blueprint = 4\n[blueprint]\ntitle = "Saved"\n'
        db_bytes = b"DUCKDB-DMG-DATA\x00\x01"
        settings_bytes = b'{"preset": "local"}\n'
        ws_file.write_bytes(ws_bytes)
        db_file.write_bytes(db_bytes)
        settings_file.write_bytes(settings_bytes)

        # Step 4: Self-bundle --uninstall removes Caliper.app, CLI, .zprofile, cache, and runtime;
        # preserves user data and prints purge instructions.
        uninst_proc = self._run_install(["--uninstall"], env, script_path=bundled_script)
        self.assertEqual(uninst_proc.returncode, 0, uninst_proc.stderr)
        self.assertFalse(installed_app.exists())
        self.assertFalse(cli_link.exists())
        self.assertFalse(zprofile_path.exists())
        self.assertFalse(cache_dir.exists())
        self.assertFalse((app_data / "bin").exists())
        self.assertFalse((app_data / "python").exists())
        self.assertFalse((app_data / "venv").exists())
        self.assertFalse((app_data / "wheels").exists())

        remaining = sorted(str(p.relative_to(app_data)) for p in app_data.rglob("*"))
        self.assertEqual(
            remaining,
            ["metrics.duckdb", "widget-agent.json", "workspace", "workspace/saved.blueprint.toml"],
        )
        self.assertEqual(ws_file.read_bytes(), ws_bytes)
        self.assertEqual(db_file.read_bytes(), db_bytes)
        self.assertEqual(settings_file.read_bytes(), settings_bytes)

        self.assertIn(str(app_data), uninst_proc.stdout)
        self.assertIn("metrics.duckdb", uninst_proc.stdout)
        self.assertIn("widget-agent.json", uninst_proc.stdout)
        self.assertIn("workspace/", uninst_proc.stdout)
        self.assertIn("--uninstall --purge", uninst_proc.stdout)
        self.assertIn("curl -fsSL", uninst_proc.stdout)

        # Step 5: External install.sh --uninstall --purge --app-dir removes kept user data.
        purge_proc = self._run_install(
            ["--uninstall", "--purge", "--app-dir", str(scratch_apps)],
            env,
        )
        self.assertEqual(purge_proc.returncode, 0, purge_proc.stderr)
        self.assertFalse(app_data.exists())
        self.assertEqual(list(home.iterdir()), [])

    def test_runtime_only_from_bundle_and_linked_bundle_uninstall(self) -> None:
        home = self.root / "home-linked"
        home.mkdir()
        scratch_apps = self.root / "linked-apps"
        scratch_apps.mkdir()
        empty_apps = self.root / "other-empty-apps"
        empty_apps.mkdir()
        installed_app = scratch_apps / "Caliper.app"
        shutil.copytree(self.bundle_src, installed_app, symlinks=True)

        env = self._base_env(home)
        app_data = home / "Library" / "Application Support" / "Caliper"
        cli_link = home / ".local" / "bin" / "caliper"

        # --runtime-only --from <bundle> --features runs setup without creating CLI symlink or .zprofile.
        rt_proc = self._run_install(
            ["--runtime-only", "--from", str(installed_app), "--features", "torch,interp"],
            env,
        )
        self.assertEqual(rt_proc.returncode, 0, rt_proc.stderr)
        self.assertTrue((app_data / "venv" / "bin" / "python").is_file())
        self.assertEqual(
            (app_data / "setup-calls.log").read_text(encoding="utf-8").strip(),
            "setup:torch interp",
        )
        self.assertFalse(cli_link.exists())
        self.assertFalse((home / ".zprofile").exists())

        # --cli-only --app-dir <scratch-apps> --no-modify-path links CLI without touching .zprofile.
        cli_proc = self._run_install(
            ["--cli-only", "--app-dir", str(scratch_apps), "--no-modify-path"],
            env,
        )
        self.assertEqual(cli_proc.returncode, 0, cli_proc.stderr)
        self.assertTrue(cli_link.is_symlink())
        self.assertFalse((home / ".zprofile").exists())

        # External --uninstall follows $CLI_LINK to remove linked Caliper.app safely even when
        # --app-dir points elsewhere.
        uninst_proc = self._run_install(
            ["--uninstall", "--purge", "--app-dir", str(empty_apps)],
            env,
        )
        self.assertEqual(uninst_proc.returncode, 0, uninst_proc.stderr)
        self.assertFalse(installed_app.exists())
        self.assertFalse(cli_link.exists())
        self.assertFalse(app_data.exists())

    def test_incompatible_flag_combinations(self) -> None:
        home = self.root / "home-flags"
        home.mkdir()
        env = self._base_env(home)

        cases = [
            (["--cli-only", "--runtime-only"], "--cli-only and --runtime-only cannot be used together"),
            (["--cli-only", "--demos", "circuit-trace"], "--cli-only cannot be combined with --demos"),
            (["--cli-only", "--accept-license"], "--cli-only cannot be combined with --accept-license"),
            (["--cli-only", "--no-models"], "--cli-only cannot be combined with --no-models"),
            (["--uninstall", "--cli-only"], "--uninstall cannot be combined with --cli-only"),
            (["--uninstall", "--runtime-only"], "--uninstall cannot be combined with --runtime-only"),
            (["--uninstall", "--from", str(self.bundle_src)], "--uninstall cannot be combined with --from"),
            (["--uninstall", "--features", "torch"], "--uninstall cannot be combined with --features"),
            (["--uninstall", "--demos", "circuit-trace"], "--uninstall cannot be combined with --demos"),
            (["--uninstall", "--accept-license"], "--uninstall cannot be combined with --accept-license"),
            (["--uninstall", "--no-models"], "--uninstall cannot be combined with --no-models"),
            (["--demos"], "--demos requires a demo list"),
            (["--demos="], "--demos requires a non-empty demo list"),
            (["--demos", ""], "--demos requires a non-empty demo list"),
            (["--demos", " , "], "--demos requires a non-empty demo list"),
            (
                ["--prefix", str(self.root / "p"), "--app-dir", str(self.root / "a")],
                "--prefix and --app-dir cannot be combined",
            ),
        ]
        for args, expected_err in cases:
            with self.subTest(args=args):
                proc = self._run_install(args, env)
                self.assertEqual(proc.returncode, 1)
                self.assertIn(expected_err, proc.stderr)

    def test_demos_forwarding_and_builtin_mnist_mapping(self) -> None:
        # Case 1: Single external demo via --demos <id> with --prefix.
        home1 = self.root / "home-demo-single"
        home1.mkdir()
        prefix1 = self.root / "prefix-demo-single"
        proc1 = self._run_install(
            [
                "--from",
                str(self.dist_dir),
                "--prefix",
                str(prefix1),
                "--demos",
                "circuit-trace",
            ],
            self._base_env(home1),
        )
        self.assertEqual(proc1.returncode, 0, proc1.stderr)
        rt1 = prefix1 / "share" / "caliper"
        self.assertEqual(
            (rt1 / "demo-calls.log").read_text(encoding="utf-8").splitlines(),
            ["demo:install circuit-trace"],
        )
        self.assertFalse((rt1 / "setup-calls.log").exists())

        # Case 2: Comma-separated list with built-in mnist + external demo, plus --accept-license and --no-models.
        home2 = self.root / "home-demo-comma"
        home2.mkdir()
        prefix2 = self.root / "prefix-demo-comma"
        proc2 = self._run_install(
            [
                "--from",
                str(self.dist_dir),
                "--prefix",
                str(prefix2),
                "--demos",
                "mnist,circuit-trace",
                "--accept-license",
                "--no-models",
            ],
            self._base_env(home2),
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        rt2 = prefix2 / "share" / "caliper"
        self.assertEqual(
            (rt2 / "setup-calls.log").read_text(encoding="utf-8").splitlines(),
            ["setup:examples"],
        )
        self.assertEqual(
            (rt2 / "demo-calls.log").read_text(encoding="utf-8").splitlines(),
            ["demo:install circuit-trace --accept-license --no-models"],
        )

        # Case 3: Repeated --demos, --demos= syntax, space-separated list, and ai.caliperapp.mnist alias
        # under --runtime-only with an explicit CALIPER_DATA_DIR override.
        home3 = self.root / "home-demo-repeat"
        home3.mkdir()
        custom_data = self.root / "custom-demo-data"
        installed_app = self.root / "demo-apps" / "Caliper.app"
        shutil.copytree(self.bundle_src, installed_app, symlinks=True)
        proc3 = self._run_install(
            [
                "--runtime-only",
                "--from",
                str(installed_app),
                "--demos=ai.caliperapp.mnist",
                "--demos",
                "alpha beta",
                "--demos=gamma",
                "--accept-license",
            ],
            self._base_env(home3, extra={"CALIPER_DATA_DIR": str(custom_data)}),
        )
        self.assertEqual(proc3.returncode, 0, proc3.stderr)
        self.assertEqual(
            (custom_data / "setup-calls.log").read_text(encoding="utf-8").splitlines(),
            ["setup:examples"],
        )
        self.assertEqual(
            (custom_data / "demo-calls.log").read_text(encoding="utf-8").splitlines(),
            [
                "demo:install alpha --accept-license",
                "demo:install beta --accept-license",
                "demo:install gamma --accept-license",
            ],
        )

        # Case 4: --no-models alone without --accept-license.
        home4 = self.root / "home-demo-nomodels"
        home4.mkdir()
        prefix4 = self.root / "prefix-demo-nomodels"
        proc4 = self._run_install(
            [
                "--from",
                str(self.dist_dir),
                "--prefix",
                str(prefix4),
                "--demos=circuit-trace",
                "--no-models",
            ],
            self._base_env(home4),
        )
        self.assertEqual(proc4.returncode, 0, proc4.stderr)
        self.assertEqual(
            (prefix4 / "share" / "caliper" / "demo-calls.log").read_text(encoding="utf-8").splitlines(),
            ["demo:install circuit-trace --no-models"],
        )

    def test_demos_install_failure_exits_nonzero(self) -> None:
        home = self.root / "home-demo-fail"
        home.mkdir()
        prefix = self.root / "prefix-demo-fail"
        proc = self._run_install(
            [
                "--from",
                str(self.dist_dir),
                "--prefix",
                str(prefix),
                "--demos",
                "broken-demo",
                "--accept-license",
            ],
            self._base_env(home),
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("demo install failed", proc.stderr)

    def test_purge_recognizes_installed_demos_marker(self) -> None:
        home = self.root / "home-demo-purge"
        home.mkdir()
        prefix = self.root / "prefix-demo-purge"

        # Custom-named data folder holding only an installed demo receipt is recognized and purged.
        demo_data = self.root / "custom-data-with-demos"
        receipt = demo_data / "demos" / "fixture-demo" / "demo.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text('{"id": "fixture-demo"}\n', encoding="utf-8")

        purge_ok = self._run_install(
            ["--uninstall", "--purge", "--prefix", str(prefix)],
            self._base_env(home, extra={"CALIPER_DATA_DIR": str(demo_data)}),
        )
        self.assertEqual(purge_ok.returncode, 0, purge_ok.stderr)
        self.assertFalse(demo_data.exists())

        # An unrelated custom folder with a plain demos/ directory (no demo.json) is still refused.
        unrelated_demos = self.root / "my-unrelated-demos"
        (unrelated_demos / "demos").mkdir(parents=True, exist_ok=True)
        keep_file = unrelated_demos / "demos" / "readme.txt"
        keep_file.write_text("keep me\n", encoding="utf-8")

        purge_refused = self._run_install(
            ["--uninstall", "--purge", "--prefix", str(prefix)],
            self._base_env(home, extra={"CALIPER_DATA_DIR": str(unrelated_demos)}),
        )
        self.assertEqual(purge_refused.returncode, 1)
        self.assertIn("cannot be identified as Caliper's", purge_refused.stderr)
        self.assertTrue(keep_file.is_file())


if __name__ == "__main__":
    unittest.main()
