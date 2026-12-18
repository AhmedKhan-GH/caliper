"""Tests for M27 launch-stage TSV emission and behavioral macOS PyTorch scan detection."""

from __future__ import annotations

import builtins
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "caliper" / "_launch_stages.py"


def _load_launch_stages_standalone():
    """Load _launch_stages.py directly without executing caliper/__init__.py."""
    spec = importlib.util.spec_from_file_location("_launch_stages_standalone", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_m27_tsv(path: Path) -> list[dict[str, object]]:
    """Parse and strictly validate M27 7-column TSV rows (matching bench_load.py)."""
    raw = path.read_bytes()
    assert raw.endswith(b"\n"), "TSV log must end with newline"
    rows: list[dict[str, object]] = []
    for idx, line in enumerate(raw.splitlines()):
        text = line.decode("utf-8")
        parts = text.split("\t")
        assert len(parts) == 7, f"Line {idx} must have 7 tab-separated columns, got {len(parts)}: {text!r}"
        stage, item, start_s, end_s, step_s, pid_s, tid_s = parts
        assert stage, f"Line {idx} has empty stage"
        start_ns = int(start_s)
        end_ns = int(end_s)
        step = int(step_s)
        pid = int(pid_s)
        tid = int(tid_s)
        assert start_ns > 0, f"Line {idx} start_ns must be positive: {start_ns}"
        assert end_ns >= start_ns, f"Line {idx} end_ns < start_ns ({end_ns} < {start_ns})"
        assert pid > 0, f"Line {idx} pid must be positive: {pid}"
        assert tid != 0, f"Line {idx} tid must be non-zero"
        rows.append(
            {
                "stage": stage,
                "item": item,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "step": step,
                "pid": pid,
                "tid": tid,
            }
        )
    return rows


def _make_fake_torch_package(root: Path, binary_payload: bytes = b"fake-macho-v1") -> Path:
    """Create a synthetic torch package with a fake lib/libtorch_cpu.dylib binary."""
    pkg = root / "torch"
    lib_dir = pkg / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    dylib = lib_dir / "libtorch_cpu.dylib"
    dylib.write_bytes(binary_payload)
    (pkg / "__init__.py").write_text(
        '"""Synthetic torch stub for launch-stage tests."""\n'
        "FAKE_TORCH = True\n",
        encoding="utf-8",
    )
    return dylib


def _run_subprocess_import(
    fake_site: Path,
    data_dir: Path,
    log_path: Path,
    platform_override: str,
) -> list[dict[str, object]]:
    """Run a clean Python subprocess that installs the hook and imports fake torch."""
    script = (
        "import importlib.util, sys\n"
        f"sys.path.insert(0, {str(fake_site)!r})\n"
        f"spec = importlib.util.spec_from_file_location('_ls', {str(MODULE_PATH)!r})\n"
        "ls = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ls)\n"
        "orig = __builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__\n"
        f"ls.install_torch_import_hook(platform_override={platform_override!r})\n"
        "import torch\n"
        "assert getattr(torch, 'FAKE_TORCH', False) is True\n"
        "cur = __builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__\n"
        "assert cur is orig, 'builtins.__import__ was not restored after import torch'\n"
    )
    env = os.environ.copy()
    env["CALIPER_DATA_DIR"] = str(data_dir)
    env["CALIPER_LOAD_LOG"] = str(log_path)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return _parse_m27_tsv(log_path)


def test_standalone_import_uses_stdlib_only():
    """Importing _launch_stages.py directly must never pull in torch or heavy packages."""
    script = (
        "import importlib.util, sys\n"
        "before = set(sys.modules)\n"
        f"spec = importlib.util.spec_from_file_location('_ls', {str(MODULE_PATH)!r})\n"
        "ls = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ls)\n"
        "added = set(sys.modules) - before\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'caliper' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Standalone import check failed:\n{proc.stderr}"


def test_apfs_inode_first_launch_lifecycle_darwin(tmp_path: Path):
    """First import on darwin sets first_launch=1, second sets 0, replaced inode resets to 1."""
    fake_site = tmp_path / "site"
    data_dir = tmp_path / "data"
    dylib = _make_fake_torch_package(fake_site, b"fake-macho-build-1")
    first_stat = os.stat(dylib)

    # Launch 1: no verification stamp yet -> first_launch=1.
    log1 = tmp_path / "launch1.tsv"
    rows1 = _run_subprocess_import(fake_site, data_dir, log1, platform_override="darwin")
    assert [r["stage"] for r in rows1] == ["launch.torch_import.begin", "launch.torch_import"]
    assert rows1[0]["item"] == "first_launch=1"
    assert rows1[0]["start_ns"] == rows1[0]["end_ns"]
    assert rows1[1]["item"] == "first_launch=1"
    assert rows1[1]["start_ns"] == rows1[0]["start_ns"]
    assert rows1[1]["end_ns"] >= rows1[1]["start_ns"]

    stamp_file = data_dir / "torch-verified.json"
    assert stamp_file.exists()
    stamp_data = json.loads(stamp_file.read_text(encoding="utf-8"))
    entry = stamp_data["entries"][sys.prefix]
    assert entry["ino"] == first_stat.st_ino
    assert entry["size"] == first_stat.st_size
    assert entry["mtime_ns"] == first_stat.st_mtime_ns
    assert entry["dev"] == first_stat.st_dev

    # Launch 2: identical binary inode -> first_launch=0 (zero time thresholds).
    log2 = tmp_path / "launch2.tsv"
    rows2 = _run_subprocess_import(fake_site, data_dir, log2, platform_override="darwin")
    assert [r["stage"] for r in rows2] == ["launch.torch_import.begin", "launch.torch_import"]
    assert rows2[0]["item"] == "first_launch=0"
    assert rows2[1]["item"] == "first_launch=0"

    # Replace binary via atomic rename of a newly created file -> new inode -> first_launch=1 again.
    replacement = dylib.parent / "libtorch_cpu.dylib.new"
    replacement.write_bytes(b"fake-macho-build-2-reinstalled")
    os.replace(replacement, dylib)
    second_stat = os.stat(dylib)
    assert (
        second_stat.st_ino != first_stat.st_ino
        or second_stat.st_size != first_stat.st_size
        or second_stat.st_mtime_ns != first_stat.st_mtime_ns
    )

    log3 = tmp_path / "launch3.tsv"
    rows3 = _run_subprocess_import(fake_site, data_dir, log3, platform_override="darwin")
    assert [r["stage"] for r in rows3] == ["launch.torch_import.begin", "launch.torch_import"]
    assert rows3[0]["item"] == "first_launch=1"
    assert rows3[1]["item"] == "first_launch=1"

    # Launch 4 after the new inode was stamped -> back to first_launch=0.
    log4 = tmp_path / "launch4.tsv"
    rows4 = _run_subprocess_import(fake_site, data_dir, log4, platform_override="darwin")
    assert [r["stage"] for r in rows4] == ["launch.torch_import.begin", "launch.torch_import"]
    assert rows4[0]["item"] == "first_launch=0"
    assert rows4[1]["item"] == "first_launch=0"


def test_non_darwin_always_reports_first_launch_zero(tmp_path: Path):
    """Non-macOS platforms never trigger the macOS PyTorch verification banner."""
    fake_site = tmp_path / "site"
    data_dir = tmp_path / "data"
    _make_fake_torch_package(fake_site, b"fake-elf-libtorch")

    log_linux = tmp_path / "linux.tsv"
    rows = _run_subprocess_import(fake_site, data_dir, log_linux, platform_override="linux")
    assert [r["stage"] for r in rows] == ["launch.torch_import.begin", "launch.torch_import"]
    assert rows[0]["item"] == "first_launch=0"
    assert rows[1]["item"] == "first_launch=0"
    assert not (data_dir / "torch-verified.json").exists()


def test_all_stage_emitters_and_m27_tsv_format(tmp_path: Path):
    """Every stage emitter writes valid 7-column M27 TSV rows with end_ns >= start_ns."""
    fake_site = tmp_path / "site"
    _make_fake_torch_package(fake_site, b"fake-macho-all-stages")
    data_dir = tmp_path / "data"
    log_path = tmp_path / "load.tsv"

    script = (
        "import builtins, importlib.util, os, sys, time\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, os.environ['ALIVE_TEST_FAKE_SITE'])\n"
        "spec = importlib.util.spec_from_file_location('_ls', os.environ['ALIVE_TEST_MODULE_PATH'])\n"
        "ls = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ls)\n"
        "orig_import = builtins.__import__\n"
        "spawn_ns = time.monotonic_ns()\n"
        "recorder = ls.LaunchStageRecorder(\n"
        "    log_path=Path(os.environ['CALIPER_LOAD_LOG']),\n"
        "    stamp_path=Path(os.environ['CALIPER_DATA_DIR']) / 'torch-verified.json',\n"
        "    platform_override='darwin',\n"
        "    spawn_ns=spawn_ns,\n"
        ")\n"
        "py_ready_ns = recorder.record_python_ready()\n"
        "assert py_ready_ns >= spawn_ns\n"
        "assert recorder.install_torch_import_hook() is True\n"
        "assert recorder.install_torch_import_hook() is False\n"
        "import torch\n"
        "assert getattr(torch, 'FAKE_TORCH', False) is True\n"
        "assert builtins.__import__ is orig_import\n"
        "with recorder.device_warmup('mps'):\n"
        "    pass\n"
        "prog_start = time.monotonic_ns()\n"
        "recorder.record_gpu_programs_installed(count=4, start_ns=prog_start)\n"
        "step_start = time.monotonic_ns()\n"
        "recorder.record_first_step(step=1, start_ns=step_start)\n"
        "recorder.record_first_step(step=2, start_ns=step_start)\n"
    )
    env = os.environ.copy()
    env["CALIPER_DATA_DIR"] = str(data_dir)
    env["CALIPER_LOAD_LOG"] = str(log_path)
    env["ALIVE_TEST_FAKE_SITE"] = str(fake_site)
    env["ALIVE_TEST_MODULE_PATH"] = str(MODULE_PATH)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    rows = _parse_m27_tsv(log_path)
    stages = [r["stage"] for r in rows]
    assert stages == [
        "launch.python",
        "launch.torch_import.begin",
        "launch.torch_import",
        "launch.device_warmup.begin",
        "launch.device_warmup",
        "launch.gpu_programs",
        "launch.first_step",
    ]

    assert rows[0]["item"] == "ready"
    assert rows[0]["step"] == -1
    assert rows[1]["item"] == "first_launch=1"
    assert rows[1]["start_ns"] == rows[1]["end_ns"]
    assert rows[2]["item"] == "first_launch=1"
    assert rows[3]["item"] == "mps"
    assert rows[3]["start_ns"] == rows[3]["end_ns"]
    assert rows[4]["item"] == "mps"
    assert rows[5]["item"] == "count=4"
    assert rows[6]["item"] == "step=1"
    assert rows[6]["step"] == 1


def test_torch_import_hook_restores_on_failure(tmp_path: Path):
    """A failing import torch must restore builtins.__import__ and must not write a stamp."""
    fake_site = tmp_path / "broken_site"
    pkg = fake_site / "torch"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("raise RuntimeError('broken torch binary')\n", encoding="utf-8")

    stamp_path = tmp_path / "torch-verified.json"
    log_path = tmp_path / "fail.tsv"

    script = (
        "import builtins, importlib.util, os, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, os.environ['ALIVE_TEST_FAKE_SITE'])\n"
        "spec = importlib.util.spec_from_file_location('_ls', os.environ['ALIVE_TEST_MODULE_PATH'])\n"
        "ls = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ls)\n"
        "orig_import = builtins.__import__\n"
        "assert ls.install_torch_import_hook(\n"
        "    log_path=Path(os.environ['CALIPER_LOAD_LOG']),\n"
        "    stamp_path=Path(os.environ['ALIVE_TEST_STAMP']),\n"
        "    platform_override='darwin',\n"
        ") is True\n"
        "raised = False\n"
        "try:\n"
        "    import torch\n"
        "except RuntimeError as exc:\n"
        "    assert 'broken torch binary' in str(exc)\n"
        "    raised = True\n"
        "assert raised\n"
        "assert builtins.__import__ is orig_import\n"
        "assert ls._ACTIVE_HOOK is None\n"
    )
    env = os.environ.copy()
    env["CALIPER_LOAD_LOG"] = str(log_path)
    env["ALIVE_TEST_FAKE_SITE"] = str(fake_site)
    env["ALIVE_TEST_STAMP"] = str(stamp_path)
    env["ALIVE_TEST_MODULE_PATH"] = str(MODULE_PATH)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    assert not stamp_path.exists()
    rows = _parse_m27_tsv(log_path)
    assert [r["stage"] for r in rows] == ["launch.torch_import.begin", "launch.torch_import.failed"]
    assert rows[1]["item"] == "RuntimeError"


def test_torch_import_hook_restores_when_find_spec_raises(tmp_path: Path):
    """An unexpected exception inside find_spec during _hooked_import must restore builtins.__import__."""
    fake_site = tmp_path / "finder_site"
    _make_fake_torch_package(fake_site, b"fake-macho-finder")
    stamp_path = tmp_path / "torch-verified.json"
    log_path = tmp_path / "finder_error.tsv"

    script = (
        "import builtins, importlib.util, os, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, os.environ['ALIVE_TEST_FAKE_SITE'])\n"
        "spec = importlib.util.spec_from_file_location('_ls', os.environ['ALIVE_TEST_MODULE_PATH'])\n"
        "ls = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ls)\n"
        "orig_import = builtins.__import__\n"
        "def exploding_find_spec(name, package=None):\n"
        "    raise RuntimeError('custom meta_path finder failure')\n"
        "importlib.util.find_spec = exploding_find_spec\n"
        "assert ls.install_torch_import_hook(\n"
        "    log_path=Path(os.environ['CALIPER_LOAD_LOG']),\n"
        "    stamp_path=Path(os.environ['ALIVE_TEST_STAMP']),\n"
        "    platform_override='darwin',\n"
        ") is True\n"
        "raised = False\n"
        "try:\n"
        "    import torch\n"
        "except RuntimeError as exc:\n"
        "    assert 'custom meta_path finder failure' in str(exc)\n"
        "    raised = True\n"
        "assert raised, 'expected RuntimeError from exploding find_spec'\n"
        "assert builtins.__import__ is orig_import, 'builtins.__import__ stayed wrapped after find_spec error'\n"
        "assert ls._ACTIVE_HOOK is None, '_ACTIVE_HOOK was not cleared after find_spec error'\n"
        "import json\n"
        "assert json is not None\n"
    )
    env = os.environ.copy()
    env["CALIPER_LOAD_LOG"] = str(log_path)
    env["ALIVE_TEST_FAKE_SITE"] = str(fake_site)
    env["ALIVE_TEST_STAMP"] = str(stamp_path)
    env["ALIVE_TEST_MODULE_PATH"] = str(MODULE_PATH)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert not stamp_path.exists()
    assert not log_path.exists()


def test_pre_imported_torch_skips_bogus_span(tmp_path: Path):
    """Pre-imported torch skips hook install and avoids emitting bogus spans on torch.nn imports."""
    fake_site = tmp_path / "preloaded_site"
    pkg = fake_site / "torch"
    (pkg / "lib").mkdir(parents=True)
    (pkg / "lib" / "libtorch_cpu.dylib").write_bytes(b"fake-macho-preloaded")
    (pkg / "nn.py").write_text("SUBMOD = True\n", encoding="utf-8")
    (pkg / "__init__.py").write_text("PRELOADED = True\n", encoding="utf-8")

    stamp_path = tmp_path / "torch-verified.json"
    log_path = tmp_path / "preloaded.tsv"

    # Case 1: torch already in sys.modules before install_torch_import_hook().
    script1 = (
        "import builtins, importlib.util, os, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, os.environ['ALIVE_TEST_FAKE_SITE'])\n"
        "import torch\n"
        "spec = importlib.util.spec_from_file_location('_ls', os.environ['ALIVE_TEST_MODULE_PATH'])\n"
        "ls = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ls)\n"
        "orig_import = builtins.__import__\n"
        "installed = ls.install_torch_import_hook(\n"
        "    log_path=Path(os.environ['CALIPER_LOAD_LOG']),\n"
        "    stamp_path=Path(os.environ['ALIVE_TEST_STAMP']),\n"
        "    platform_override='darwin',\n"
        ")\n"
        "assert installed is False\n"
        "assert builtins.__import__ is orig_import\n"
        "import torch.nn\n"
        "assert torch.nn.SUBMOD is True\n"
    )
    env = os.environ.copy()
    env["CALIPER_LOAD_LOG"] = str(log_path)
    env["ALIVE_TEST_FAKE_SITE"] = str(fake_site)
    env["ALIVE_TEST_STAMP"] = str(stamp_path)
    env["ALIVE_TEST_MODULE_PATH"] = str(MODULE_PATH)
    proc1 = subprocess.run([sys.executable, "-c", script1], env=env, capture_output=True, text=True, check=False)
    assert proc1.returncode == 0, f"Case 1 failed:\nSTDOUT:\n{proc1.stdout}\nSTDERR:\n{proc1.stderr}"
    assert not log_path.exists()
    assert not stamp_path.exists()

    # Case 2: torch populated in sys.modules after hook install before importing torch.nn.
    script2 = (
        "import builtins, importlib.util, os, sys, types\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, os.environ['ALIVE_TEST_FAKE_SITE'])\n"
        "spec = importlib.util.spec_from_file_location('_ls', os.environ['ALIVE_TEST_MODULE_PATH'])\n"
        "ls = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ls)\n"
        "orig_import = builtins.__import__\n"
        "assert ls.install_torch_import_hook(\n"
        "    log_path=Path(os.environ['CALIPER_LOAD_LOG']),\n"
        "    stamp_path=Path(os.environ['ALIVE_TEST_STAMP']),\n"
        "    platform_override='darwin',\n"
        ") is True\n"
        "stub_pkg = types.ModuleType('torch')\n"
        "stub_pkg.__path__ = [str(Path(os.environ['ALIVE_TEST_FAKE_SITE']) / 'torch')]\n"
        "sys.modules['torch'] = stub_pkg\n"
        "import torch.nn\n"
        "assert torch.nn.SUBMOD is True\n"
        "assert builtins.__import__ is orig_import\n"
        "assert ls._ACTIVE_HOOK is None\n"
    )
    proc2 = subprocess.run([sys.executable, "-c", script2], env=env, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, f"Case 2 failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
    assert not log_path.exists()
    assert not stamp_path.exists()


def test_record_stage_loops_on_short_os_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Short os.write calls must loop until every UTF-8 byte of the M27 row is written."""
    ls = _load_launch_stages_standalone()
    log_path = tmp_path / "short_write.tsv"
    real_write = os.write
    calls = 0

    def short_write(fd: int, data) -> int:
        nonlocal calls
        calls += 1
        chunk = bytes(data)[:5]
        return real_write(fd, chunk)

    monkeypatch.setattr(os, "write", short_write)
    t0 = time.monotonic_ns()
    assert ls.record_stage("launch.device_warmup", "mps-check-\u00b7-ok", t0, t0 + 1000, -1, log_path=log_path) is True
    assert calls > 3
    rows = _parse_m27_tsv(log_path)
    assert len(rows) == 1
    assert rows[0]["stage"] == "launch.device_warmup"
    assert rows[0]["item"] == "mps-check-\u00b7-ok"


def test_sanitize_and_unset_log_path_are_safe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Tabs and newlines are stripped. No launch log is written without an input path."""
    ls = _load_launch_stages_standalone()
    monkeypatch.delenv("CALIPER_LOAD_LOG", raising=False)
    monkeypatch.delenv("CALIPER_RUN_DIR", raising=False)
    assert ls.record_stage("launch.python", "ready", time.monotonic_ns()) is False

    log_path = tmp_path / "clean.tsv"
    t0 = time.monotonic_ns()
    assert ls.record_stage("launch.device_warmup", "mps\tdevice\nline", t0, t0, log_path=log_path) is True
    rows = _parse_m27_tsv(log_path)
    assert len(rows) == 1
    assert rows[0]["item"] == "mps device line"


def test_fallback_stamp_path_uses_sys_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """When CALIPER_DATA_DIR is unset, stamp path falls back to sys.prefix."""
    ls = _load_launch_stages_standalone()
    monkeypatch.delenv("CALIPER_DATA_DIR", raising=False)
    assert ls.resolve_torch_stamp_path() == Path(sys.prefix) / ".caliper-torch-verified.json"

    monkeypatch.setenv("CALIPER_DATA_DIR", str(tmp_path))
    assert ls.resolve_torch_stamp_path() == tmp_path / "torch-verified.json"


def test_nested_torch_imports_emit_single_span(tmp_path: Path):
    """Nested imports inside torch/__init__.py must emit exactly one begin/end pair."""
    fake_site = tmp_path / "nested_site"
    pkg = fake_site / "torch"
    (pkg / "lib").mkdir(parents=True)
    (pkg / "lib" / "libtorch_cpu.dylib").write_bytes(b"fake-macho-nested")
    (pkg / "nn.py").write_text("VALUE = 42\n", encoding="utf-8")
    (pkg / "__init__.py").write_text("import torch.nn\nANSWER = torch.nn.VALUE\n", encoding="utf-8")

    stamp_path = tmp_path / "torch-verified.json"
    log_path = tmp_path / "nested.tsv"

    script = (
        "import builtins, importlib.util, os, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, os.environ['ALIVE_TEST_FAKE_SITE'])\n"
        "spec = importlib.util.spec_from_file_location('_ls', os.environ['ALIVE_TEST_MODULE_PATH'])\n"
        "ls = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ls)\n"
        "orig_import = builtins.__import__\n"
        "assert ls.install_torch_import_hook(\n"
        "    log_path=Path(os.environ['CALIPER_LOAD_LOG']),\n"
        "    stamp_path=Path(os.environ['ALIVE_TEST_STAMP']),\n"
        "    platform_override='darwin',\n"
        ") is True\n"
        "import torch\n"
        "assert torch.ANSWER == 42\n"
        "assert builtins.__import__ is orig_import\n"
    )
    env = os.environ.copy()
    env["CALIPER_LOAD_LOG"] = str(log_path)
    env["ALIVE_TEST_FAKE_SITE"] = str(fake_site)
    env["ALIVE_TEST_STAMP"] = str(stamp_path)
    env["ALIVE_TEST_MODULE_PATH"] = str(MODULE_PATH)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    rows = _parse_m27_tsv(log_path)
    assert [r["stage"] for r in rows] == ["launch.torch_import.begin", "launch.torch_import"]
    assert rows[0]["item"] == "first_launch=1"
    assert rows[1]["item"] == "first_launch=1"


def test_concurrent_torch_import_calls_original_without_the_hook_lock(monkeypatch):
    ls = _load_launch_stages_standalone()
    owner_entered = threading.Event()
    contender_entered = threading.Event()
    lock = threading.Lock()
    monkeypatch.setattr(ls, "_HOOK_LOCK", lock)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    rows = []
    monkeypatch.setattr(ls, "record_stage", lambda stage, *args, **kwargs: rows.append(stage))
    original = builtins.__import__

    def importer(name, *args):
        if name == "torch":
            owner_entered.set()
            contender_entered.wait()
            return "root"
        if name == "torch.child":
            unlocked = lock.acquire(blocking=False)
            if unlocked:
                lock.release()
            contender_entered.set()
            assert unlocked
            return "child"
        return original(name, *args)

    with monkeypatch.context() as patch, ThreadPoolExecutor(2) as pool:
        patch.setattr(builtins, "__import__", importer)
        assert ls.install_torch_import_hook(log_path="memory", platform_override="linux")
        hook = builtins.__import__
        owner = pool.submit(hook, "torch")
        owner_entered.wait()
        contender = pool.submit(hook, "torch.child")
        assert contender.result() == "child"
        assert owner.result() == "root"
        assert builtins.__import__ is importer
    assert rows == ["launch.torch_import.begin", "launch.torch_import"]


def test_package_import_exposes_public_api():
    """Importing caliper._launch_stages through the package exposes all required entry points."""
    import caliper._launch_stages as ls

    for name in (
        "LaunchStageRecorder",
        "check_torch_first_launch",
        "is_torch_first_launch",
        "mark_torch_verified",
        "probe_torch_binary_identity",
        "record_python_ready",
        "install_torch_import_hook",
        "uninstall_torch_import_hook",
        "device_warmup",
        "record_gpu_programs_installed",
        "record_first_step",
    ):
        assert hasattr(ls, name), f"Missing public symbol: {name}"


def test_idempotent_stage_recorders_and_hook(tmp_path: Path):
    """Calling ready, import-hook, and first-step helpers twice emits each stage once."""
    fake_site = tmp_path / "idempotent_site"
    _make_fake_torch_package(fake_site, b"fake-macho-idempotent")
    data_dir = tmp_path / "data"
    explicit_log = tmp_path / "explicit_launch.tsv"
    explicit_stamp = data_dir / "torch-verified.json"

    script = (
        "import builtins, importlib.util, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(fake_site)!r})\n"
        f"spec = importlib.util.spec_from_file_location('_ls', {str(MODULE_PATH)!r})\n"
        "ls = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ls)\n"
        "orig_import = builtins.__import__\n"
        f"log_path = Path({str(explicit_log)!r})\n"
        f"stamp_path = Path({str(explicit_stamp)!r})\n"
        "t1 = ls.record_python_ready(log_path=log_path)\n"
        "t2 = ls.record_python_ready(log_path=log_path)\n"
        "assert t2 == t1\n"
        "assert ls.install_torch_import_hook(\n"
        "    log_path=log_path,\n"
        "    stamp_path=stamp_path,\n"
        "    platform_override='darwin',\n"
        ") is True\n"
        "wrapped_import = builtins.__import__\n"
        "assert wrapped_import is not orig_import\n"
        "# Second install (e.g. script top after runner bootstrap) is a safe no-op and preserves state.\n"
        "assert ls.install_torch_import_hook() is False\n"
        "assert builtins.__import__ is wrapped_import\n"
        "import torch\n"
        "assert getattr(torch, 'FAKE_TORCH', False) is True\n"
        "assert builtins.__import__ is orig_import\n"
        "# Post-import re-install stays a no-op even if torch is removed from sys.modules.\n"
        "assert ls.install_torch_import_hook(log_path=log_path) is False\n"
        "sys.modules.pop('torch', None)\n"
        "assert ls.install_torch_import_hook(log_path=log_path) is False\n"
        "assert builtins.__import__ is orig_import\n"
        "f1 = ls.record_first_step(log_path=log_path)\n"
        "f2 = ls.record_first_step(2, log_path=log_path)\n"
        "assert f2 == f1\n"
    )
    env = os.environ.copy()
    env.pop("CALIPER_LOAD_LOG", None)
    env["CALIPER_DATA_DIR"] = str(data_dir)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    rows = _parse_m27_tsv(explicit_log)
    assert [r["stage"] for r in rows] == [
        "launch.python",
        "launch.torch_import.begin",
        "launch.torch_import",
        "launch.first_step",
    ]
    assert rows[0]["item"] == "ready"
    assert rows[1]["item"] == "first_launch=1"
    assert rows[2]["item"] == "first_launch=1"
    assert rows[3]["item"] == "step=1"
    assert rows[3]["step"] == 1


def test_runner_bootstrap_first_launch_then_warm_launch(tmp_path: Path):
    """Fresh CALIPER_DATA_DIR emits first_launch=1; second run in same dir emits first_launch=0."""
    fake_site = tmp_path / "runner_site"
    _make_fake_torch_package(fake_site, b"fake-macho-runner-v1")
    data_dir = tmp_path / "data"
    py_root = Path(__file__).resolve().parents[1]

    def run_once(log_path: Path) -> list[dict[str, object]]:
        script = (
            "import sys\n"
            f"sys.path.insert(0, {str(fake_site)!r})\n"
            "# Simulated ModelRunner -c bootstrap\n"
            "from caliper import _launch_stages as _cls\n"
            "_cls.record_python_ready()\n"
            "_cls.install_torch_import_hook(platform_override='darwin')\n"
            "# Simulated script-top double call before import torch\n"
            "_cls.record_python_ready()\n"
            "_cls.install_torch_import_hook()\n"
            "import torch\n"
            "assert getattr(torch, 'FAKE_TORCH', False) is True\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(py_root)
        env["CALIPER_DATA_DIR"] = str(data_dir)
        env.pop("CALIPER_LOAD_LOG", None)
        env["CALIPER_RUN_DIR"] = str(log_path.parent)
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        return _parse_m27_tsv(log_path)

    log1 = tmp_path / "run1" / "launch.tsv"
    rows1 = run_once(log1)
    assert [r["stage"] for r in rows1] == [
        "launch.python",
        "launch.torch_import.begin",
        "launch.torch_import",
    ]
    assert rows1[1]["item"] == "first_launch=1"
    assert rows1[2]["item"] == "first_launch=1"
    log1_snapshot = log1.read_bytes()

    log2 = tmp_path / "run2" / "launch.tsv"
    rows2 = run_once(log2)
    assert [r["stage"] for r in rows2] == [
        "launch.python",
        "launch.torch_import.begin",
        "launch.torch_import",
    ]
    assert rows2[1]["item"] == "first_launch=0"
    assert rows2[2]["item"] == "first_launch=0"
    assert log1.read_bytes() == log1_snapshot


def test_controls_step_records_first_step_once(tmp_path: Path):
    """Controls.step() emits launch.first_step once on the first step in a process."""
    py_root = Path(__file__).resolve().parents[1]
    log_path = tmp_path / "controls_first_step.tsv"

    script = (
        "from caliper._controls import Controls\n"
        "ctl = Controls()\n"
        "ctl.step()\n"
        "ctl.step()\n"
        "ctl.step()\n"
        "ctl2 = Controls()\n"
        "ctl2.step()\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(py_root)
    env["CALIPER_LOAD_LOG"] = str(log_path)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    rows = _parse_m27_tsv(log_path)
    assert [r["stage"] for r in rows] == ["launch.first_step"]
    assert rows[0]["item"] == "step=1"
    assert rows[0]["step"] == 1


def test_unset_load_log_hook_skips_stamp_and_restores_import(tmp_path: Path):
    """With neither log variable set, the hook restores the importer and writes no stamp."""
    fake_site = tmp_path / "noop_site"
    _make_fake_torch_package(fake_site, b"fake-macho-noop")
    data_dir = tmp_path / "data"

    script = (
        "import builtins, importlib.util, sys\n"
        f"sys.path.insert(0, {str(fake_site)!r})\n"
        f"spec = importlib.util.spec_from_file_location('_ls', {str(MODULE_PATH)!r})\n"
        "ls = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ls)\n"
        "orig_import = builtins.__import__\n"
        "ls.record_python_ready()\n"
        "assert ls.install_torch_import_hook(platform_override='darwin') is True\n"
        "import torch\n"
        "assert getattr(torch, 'FAKE_TORCH', False) is True\n"
        "assert builtins.__import__ is orig_import\n"
        "ls.record_first_step(1)\n"
    )
    env = os.environ.copy()
    env.pop("CALIPER_LOAD_LOG", None)
    env.pop("CALIPER_RUN_DIR", None)
    env["CALIPER_DATA_DIR"] = str(data_dir)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert not (data_dir / "torch-verified.json").exists()


def test_linear_device_warmup_records_finish_and_uncaught_failure(tmp_path: Path):
    """begin_device_warmup / end_device_warmup log success and log failure on uncaught exceptions."""
    ls = _load_launch_stages_standalone()
    ok_log = tmp_path / "warmup_ok.tsv"
    h = ls.begin_device_warmup("mps", log_path=ok_log)
    ls.end_device_warmup(h)
    ok_rows = _parse_m27_tsv(ok_log)
    assert [r["stage"] for r in ok_rows] == ["launch.device_warmup.begin", "launch.device_warmup"]
    assert ok_rows[1]["item"] == "mps"

    fail_log = tmp_path / "warmup_fail.tsv"
    script = (
        "import importlib.util, os\n"
        f"spec = importlib.util.spec_from_file_location('_ls', {str(MODULE_PATH)!r})\n"
        "ls = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ls)\n"
        "ls.begin_device_warmup('cuda', log_path=os.environ['CALIPER_LOAD_LOG'])\n"
        "raise MemoryError('cuda oom')\n"
    )
    env = os.environ.copy()
    env["CALIPER_LOAD_LOG"] = str(fail_log)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    fail_rows = _parse_m27_tsv(fail_log)
    assert [r["stage"] for r in fail_rows] == [
        "launch.device_warmup.begin",
        "launch.device_warmup.failed",
    ]
    assert fail_rows[1]["item"] == "cuda:MemoryError"
