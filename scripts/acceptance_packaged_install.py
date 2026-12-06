#!/usr/bin/env python3
"""Clean-prefix acceptance test for packaged Apple Silicon macOS Caliper builds.

Verifies an end-to-end clean-machine installation from a release directory
produced by scripts/package_macos.py without touching /Applications,
/usr/local, real ~/Library, or /tmp:

  1. Isolated clean environment with minimal system PATH and seeded ~/.zprofile
     exposing an ACP v1 stub agent.
  1b. Caliper C++ package verification (Caliper-cpp-macos-arm64.tar.gz): extract
     the caliper-cpp/ prefix, check CMake configs, C++17 and C headers, LICENSE
     and NOTICE, Mach-O code signatures, minimum macOS 14.0 (minos), LC_RPATH
     and otool -L relocatability, and build and run standalone out-of-tree CMake
     consumers (sending_only and with_embed, mirroring the CTest
     caliper_cpp_install / CALIPER_CPP_PROBE_DIR proof).
  2. Idempotent installation via install.sh --from <dist> --prefix <work>/prefix
     executed twice.
  3. Offline Demo Manager fixture verification: create a local git fixture demo
     repository with a pure-Python wheel and local weights file, install it via
     install.sh --runtime-only --from <app> --demos fixture-demo --accept-license,
     verify caliper demo list --json, isolated venv imports, weights copy,
     commit-pin update via caliper demo update, and clean removal via
     caliper demo remove.
  4. CLI health checks (caliper info, caliper list, caliper setup --json),
     optional feature installation (caliper setup examples), and private
     caliper-agent invocation.
  5. Canonical MNIST live streaming (caliper.watch) with Finder-like hidden
     Caliper.app attachment, automatic login-shell environment loading, ACP v1
     agent discovery, and live catalog inspection through bundled caliper-mcp.
  6. Uninstall verification checking that --uninstall preserves seeded user
     data (workspace, database, and settings) while removing all installer
     files, --uninstall --purge removes the app-data folder completely, and a
     fresh-home uninstall leaves zero files behind.
  7. Disk-image installation route: mount Caliper-macos-arm64.dmg with
     `hdiutil attach -nobrowse` at a scratch mount point, copy Caliper.app into
     a scratch Applications directory under a temporary HOME, detach the image,
     drive First-Launch Setup and Settings headlessly, verify caliper CLI and
     the private Python environment, run canonical MNIST live streaming with
     Finder-like Caliper.app attachment, and verify uninstall in both
     user-data-preserving and --purge modes without the original download.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK_MACOS_MIN_SCRIPT = REPO_ROOT / "scripts" / "check_macos_min.py"
CLEAN_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"
CPP_FORBIDDEN_LINKS = (
    "libcaliper_embed",
    "libcaliper_producer",
    "Metal",
    "Cocoa",
    "AppKit",
    "QuartzCore",
    "Foundation",
    "CoreGraphics",
    "CoreVideo",
    "IOKit",
    "libtorch",
    "libc10",
)
CMAKE_LEAK_MARKERS = (
    f"{Path.home().parent}/",
    "/home/",
    "/var/",
    "/private/",
    "/opt/",
    "cmake-build-",
    "cmake-package",
)
PROFILE_BEGIN = "# >>> caliper initialize >>>"
PROFILE_END = "# <<< caliper initialize <<<"
LOGIN_MARKER_VALUE = "login_shell_ok"
STREAM_URL_RE = re.compile(r"or open (http://127\.0\.0\.1:\d+/\?token=[A-Za-z0-9_-]+)")
MCP_PROTOCOL_VERSION = "2025-11-25"


class AcceptanceError(RuntimeError):
    """Raised when an acceptance check fails."""


def _log(message: str) -> None:
    print(f"[acceptance] {message}", flush=True)


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AcceptanceError(message)


def _run(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path | None = None,
    timeout: float = 600.0,
    label: str | None = None,
) -> subprocess.CompletedProcess[str]:
    shown = label or " ".join(cmd)
    _log(f"+ {shown}")
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AcceptanceError(
            f"command timed out after {timeout:.0f}s: {shown}\n"
            f"stdout:\n{exc.stdout or ''}\nstderr:\n{exc.stderr or ''}"
        ) from exc
    except OSError as exc:
        raise AcceptanceError(f"failed to run {shown}: {exc}") from exc

    if proc.returncode != 0:
        raise AcceptanceError(
            f"command exited with code {proc.returncode}: {shown}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def _resolve_uv_cache_dir(outer_home: Path) -> str | None:
    env_cache = os.environ.get("UV_CACHE_DIR", "").strip()
    if env_cache:
        candidate = Path(env_cache).expanduser()
        if candidate.is_dir():
            return str(candidate.resolve())
    default_cache = outer_home / ".cache" / "uv"
    if default_cache.is_dir():
        return str(default_cache.resolve())
    return None


def _resolve_mnist_data_dir(arg: Path | None, outer_home: Path) -> Path:
    if arg is not None:
        return arg.expanduser().resolve()
    env_dir = os.environ.get("CALIPER_MNIST_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (outer_home / ".cache" / "caliper" / "mnist").resolve()


def _prepare_work_dir(work_dir: Path, outer_home: Path) -> Path:
    resolved = work_dir.expanduser().resolve()
    forbidden = {Path("/"), outer_home.resolve(), Path("/Applications"), Path("/usr"), Path("/tmp")}
    _assert(
        resolved not in forbidden and not str(resolved).startswith("/tmp/"),
        f"refusing unsafe --work-dir: {resolved}",
    )
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_dist_dir(dist_dir: Path) -> Path:
    resolved = dist_dir.expanduser().resolve()
    _assert(resolved.is_dir(), f"--dist-dir does not exist: {resolved}")
    required_files = (
        "Caliper-macos-arm64.dmg",
        "Caliper-macos-arm64.tar.gz",
        "Caliper-cpp-macos-arm64.tar.gz",
        "install.sh",
        "SHA256SUMS",
    )
    for name in required_files:
        _assert((resolved / name).is_file(), f"--dist-dir is missing {name}: {resolved}")
    wheels = sorted(resolved.glob("caliper-*.whl"))
    _assert(len(wheels) >= 1, f"--dist-dir has no caliper-*.whl: {resolved}")

    sums_entries: dict[str, str] = {}
    for raw_line in (resolved / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        _assert(len(parts) >= 2, f"malformed SHA256SUMS line: {raw_line!r}")
        name = parts[1].lstrip("*").removeprefix("./")
        sums_entries[name] = parts[0]

    for expected_name in (
        "Caliper-macos-arm64.dmg",
        "Caliper-macos-arm64.tar.gz",
        "Caliper-cpp-macos-arm64.tar.gz",
        "install.sh",
        wheels[0].name,
    ):
        _assert(expected_name in sums_entries, f"SHA256SUMS missing entry for {expected_name}: {sums_entries}")
        actual = _sha256_file(resolved / expected_name)
        _assert(
            actual == sums_entries[expected_name],
            f"SHA-256 mismatch for {expected_name}: expected {sums_entries[expected_name]}, got {actual}",
        )

    dmg_path = resolved / "Caliper-macos-arm64.dmg"
    clean_env = {"PATH": CLEAN_PATH}
    _run(["/usr/bin/codesign", "--verify", "--verbose=2", str(dmg_path)], env=clean_env)
    _run(["/usr/bin/hdiutil", "verify", str(dmg_path)], env=clean_env)
    return resolved


def _find_cmake_tool(name: str, fallbacks: tuple[str, ...] = ()) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for candidate in fallbacks:
        if os.access(candidate, os.X_OK):
            return candidate
    return None


def _parse_otool_l_rpaths(stdout: str) -> list[str]:
    """Extract only LC_RPATH path entries from `otool -l` output."""
    rpaths: list[str] = []
    in_rpath = False
    for raw_line in stdout.splitlines():
        stripped = raw_line.strip()
        if stripped == "cmd LC_RPATH":
            in_rpath = True
        elif stripped.startswith("cmd ") or stripped.startswith("Load command "):
            in_rpath = False
        elif in_rpath and stripped.startswith("path "):
            rpaths.append(stripped[5:].split(" (offset ", 1)[0].strip())
    return rpaths


def _parse_otool_deps(stdout: str) -> list[str]:
    """Return dependency paths (install name first for dylibs) from `otool -L` output."""
    deps: list[str] = []
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    for line in lines[1:]:
        dep_path = line.split(" (compatibility version", 1)[0].strip()
        if dep_path:
            deps.append(dep_path)
    return deps


def _step_cpp_package_check(dist_dir: Path, work_dir: Path) -> None:
    _log(
        "Step 1b: Verifying Caliper-cpp-macos-arm64.tar.gz layout, signatures, "
        "minos 14.0, relocatability, and standalone CMake consumers"
    )
    cpp_archive = dist_dir / "Caliper-cpp-macos-arm64.tar.gz"
    cpp_pkg_dir = work_dir / "cpp-pkg"
    if cpp_pkg_dir.exists():
        shutil.rmtree(cpp_pkg_dir)
    cpp_pkg_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = work_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    clean_env = {"PATH": CLEAN_PATH}
    _run(
        ["/usr/bin/tar", "-xzf", str(cpp_archive), "-C", str(cpp_pkg_dir)],
        env=clean_env,
        label="tar -xzf Caliper-cpp-macos-arm64.tar.gz",
    )

    cpp_root = cpp_pkg_dir / "caliper-cpp"
    expected_files = (
        cpp_root / "lib" / "cmake" / "Caliper" / "CaliperConfig.cmake",
        cpp_root / "lib" / "cmake" / "Caliper" / "CaliperConfigVersion.cmake",
        cpp_root / "lib" / "cmake" / "Caliper" / "CaliperTargets.cmake",
        cpp_root / "include" / "caliper-cpp" / "caliper" / "caliper.hpp",
        cpp_root / "include" / "caliper-cpp" / "caliper" / "torch.hpp",
        cpp_root / "include" / "caliper-cpp" / "caliper" / "embed.hpp",
        cpp_root / "include" / "caliper-cpp" / "caliper" / "embed.h",
        cpp_root / "include" / "caliper-cpp" / "caliper" / "live.h",
        cpp_root / "include" / "caliper-cpp" / "caliper" / "live_views.h",
        cpp_root / "include" / "caliper-cpp" / "caliper" / "live_net.h",
        cpp_root / "include" / "caliper-cpp" / "caliper" / "tensor.h",
        cpp_root / "include" / "caliper-cpp" / "caliper" / "arrow_c.h",
        cpp_root / "include" / "caliper-cpp" / "caliper" / "services" / "metrics_v1.h",
        cpp_root / "lib" / "libcaliper_cpp.dylib",
        cpp_root / "lib" / "libcaliper_producer.dylib",
        cpp_root / "lib" / "libcaliper_embed.dylib",
        cpp_root / "share" / "caliper-cpp" / "LICENSE",
        cpp_root / "share" / "caliper-cpp" / "NOTICE",
    )
    for expected in expected_files:
        _assert(expected.is_file(), f"extracted C++ package missing {expected}")
    _assert(
        not (cpp_root / "include" / "caliper").exists(),
        f"extracted C++ package unexpectedly created {cpp_root / 'include' / 'caliper'}",
    )

    cmake_dir = cpp_root / "lib" / "cmake" / "Caliper"
    cmake_files = sorted(cmake_dir.glob("*.cmake"))
    _assert(
        any(p.name.startswith("CaliperTargets-") for p in cmake_files),
        f"extracted C++ package missing CaliperTargets-*.cmake under {cmake_dir}",
    )
    leak_roots = (
        str(REPO_ROOT),
        str(REPO_ROOT.resolve()),
        str(dist_dir),
        str(work_dir),
        *CMAKE_LEAK_MARKERS,
    )
    for cmake_file in cmake_files:
        text = cmake_file.read_text(encoding="utf-8")
        for marker in leak_roots:
            _assert(
                marker not in text,
                f"{cmake_file.name} leaks build or source path marker {marker!r}",
            )

    dylib_names = (
        "libcaliper_cpp.dylib",
        "libcaliper_producer.dylib",
        "libcaliper_embed.dylib",
    )
    dylib_paths = [cpp_root / "lib" / name for name in dylib_names]

    _assert(
        CHECK_MACOS_MIN_SCRIPT.is_file(),
        f"missing check_macos_min.py helper: {CHECK_MACOS_MIN_SCRIPT}",
    )
    _run(
        [sys.executable, str(CHECK_MACOS_MIN_SCRIPT), "14.0", *(str(p) for p in dylib_paths)],
        env=clean_env,
        label="check_macos_min.py 14.0 (Caliper C++ dylibs)",
    )

    for lib_name, dylib in zip(dylib_names, dylib_paths):
        _run(
            ["/usr/bin/codesign", "--verify", "--strict", str(dylib)],
            env=clean_env,
            label=f"codesign --verify --strict {lib_name}",
        )
        otool_l_res = _run(
            ["/usr/bin/otool", "-l", str(dylib)],
            env=clean_env,
            label=f"otool -l {lib_name}",
        )
        rpaths = _parse_otool_l_rpaths(otool_l_res.stdout)
        for rpath_val in rpaths:
            _assert(
                not rpath_val.startswith("/"),
                f"{lib_name} leaked absolute LC_RPATH: {rpath_val!r}",
            )
            _assert(
                rpath_val.startswith(("@loader_path", "@rpath")),
                f"{lib_name} has non-relocatable LC_RPATH: {rpath_val!r}",
            )
        if lib_name in ("libcaliper_cpp.dylib", "libcaliper_producer.dylib"):
            _assert(
                "@loader_path" in rpaths,
                f"{lib_name} missing expected '@loader_path' LC_RPATH (got {rpaths!r})",
            )

        otool_deps_res = _run(
            ["/usr/bin/otool", "-L", str(dylib)],
            env=clean_env,
            label=f"otool -L {lib_name}",
        )
        deps = _parse_otool_deps(otool_deps_res.stdout)
        _assert(bool(deps), f"{lib_name}: otool -L returned no install name or dependencies")
        _assert(
            deps[0] == f"@rpath/{lib_name}",
            f"{lib_name}: unexpected LC_ID_DYLIB {deps[0]!r} (expected '@rpath/{lib_name}')",
        )
        for dep in deps[1:]:
            _assert(
                dep.startswith(("@rpath/", "@loader_path/", "/usr/lib/", "/System/Library/")),
                f"{lib_name}: otool -L links non-system path {dep!r}",
            )
            for torch_tok in ("libtorch", "libc10"):
                _assert(
                    torch_tok not in dep,
                    f"{lib_name}: unexpectedly links {torch_tok} ({dep!r})",
                )
            if lib_name == "libcaliper_cpp.dylib":
                for forbidden in CPP_FORBIDDEN_LINKS:
                    _assert(
                        forbidden not in dep,
                        f"{lib_name}: unexpectedly links {forbidden} ({dep!r})",
                    )

    # Configure, build, and run standalone CMake consumers out of tree against
    # ONLY the extracted caliper-cpp prefix (with MACOSX_DEPLOYMENT_TARGET unset).
    cmake_bin = _find_cmake_tool(
        "cmake",
        fallbacks=("/opt/homebrew/bin/cmake", "/usr/local/bin/cmake"),
    )
    _assert(cmake_bin is not None, "cmake not found on PATH for C++ package consumer verification")
    assert cmake_bin is not None
    ninja_bin = _find_cmake_tool(
        "ninja",
        fallbacks=("/opt/homebrew/bin/ninja", "/usr/local/bin/ninja"),
    )

    path_parts = [str(Path(cmake_bin).parent)]
    if ninja_bin is not None and str(Path(ninja_bin).parent) not in path_parts:
        path_parts.append(str(Path(ninja_bin).parent))
    path_parts.append(CLEAN_PATH)

    consumers_root = work_dir / "cpp-pkg-consumers"
    if consumers_root.exists():
        shutil.rmtree(consumers_root)
    consumers_root.mkdir(parents=True, exist_ok=True)
    consumer_home = consumers_root / "home"
    consumer_home.mkdir(parents=True, exist_ok=True)

    cmake_env = {
        "HOME": str(consumer_home),
        "PATH": ":".join(path_parts),
        "TMPDIR": str(tmp_dir),
    }
    base_configure_args = [
        f"-DCMAKE_PREFIX_PATH={cpp_root}",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if ninja_bin is not None:
        base_configure_args.extend(["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja_bin}"])

    # Consumer 1: sending_only (Caliper::Caliper)
    sending_src = consumers_root / "sending_only"
    sending_build = consumers_root / "sending_only-build"
    shutil.copytree(REPO_ROOT / "tests" / "cpp_install" / "sending_only", sending_src)
    _run(
        [cmake_bin, "-S", str(sending_src), "-B", str(sending_build), *base_configure_args],
        env=cmake_env,
        label="cmake configure sending_only against extracted caliper-cpp",
    )
    _run(
        [cmake_bin, "--build", str(sending_build), "--config", "Release"],
        env=cmake_env,
        label="cmake build sending_only",
    )
    sending_cache = (sending_build / "CMakeCache.txt").read_text(encoding="utf-8")
    _assert(
        f"Caliper_DIR:PATH={cmake_dir}" in sending_cache,
        f"sending_only did not resolve Caliper from {cmake_dir}",
    )
    sending_exe = sending_build / "sending_only"
    _assert(sending_exe.is_file(), f"missing built sending_only executable: {sending_exe}")
    sending_otool = _run(
        ["/usr/bin/otool", "-L", str(sending_exe)],
        env=clean_env,
        label="otool -L sending_only",
    )
    for dep in _parse_otool_deps(sending_otool.stdout):
        for forbidden in CPP_FORBIDDEN_LINKS:
            _assert(
                forbidden not in dep,
                f"sending_only unexpectedly links {forbidden} ({dep!r})",
            )
    _run(
        [sys.executable, str(CHECK_MACOS_MIN_SCRIPT), "14.0", str(sending_exe)],
        env=clean_env,
        label="check_macos_min.py 14.0 (sending_only)",
    )
    sending_run = _run(
        [str(sending_exe)],
        env={
            "HOME": str(consumers_root / "sending-home"),
            "CALIPER_DATA_DIR": str(consumers_root / "sending-data"),
            "TMPDIR": str(tmp_dir),
            "PATH": CLEAN_PATH,
        },
        timeout=60.0,
        label="run sending_only",
    )
    _assert(
        "sending_only ok:" in sending_run.stdout,
        f"sending_only output lacked confirmation line:\n{sending_run.stdout}\n{sending_run.stderr}",
    )

    # Consumer 2: with_embed (Caliper::Embed)
    embed_src = consumers_root / "with_embed"
    embed_build = consumers_root / "with_embed-build"
    shutil.copytree(REPO_ROOT / "tests" / "cpp_install" / "with_embed", embed_src)
    _run(
        [cmake_bin, "-S", str(embed_src), "-B", str(embed_build), *base_configure_args],
        env=cmake_env,
        label="cmake configure with_embed against extracted caliper-cpp",
    )
    _run(
        [cmake_bin, "--build", str(embed_build), "--config", "Release"],
        env=cmake_env,
        label="cmake build with_embed",
    )
    embed_cache = (embed_build / "CMakeCache.txt").read_text(encoding="utf-8")
    _assert(
        f"Caliper_DIR:PATH={cmake_dir}" in embed_cache,
        f"with_embed did not resolve Caliper from {cmake_dir}",
    )
    embed_exe = embed_build / "with_embed"
    _assert(embed_exe.is_file(), f"missing built with_embed executable: {embed_exe}")
    _run(
        [sys.executable, str(CHECK_MACOS_MIN_SCRIPT), "14.0", str(embed_exe)],
        env=clean_env,
        label="check_macos_min.py 14.0 (with_embed)",
    )
    embed_png = consumers_root / "with_embed_out.png"
    embed_data = consumers_root / "embed-data"
    _log("+ run with_embed")
    try:
        embed_proc = subprocess.run(
            [str(embed_exe), str(embed_png), str(embed_data)],
            env={
                "HOME": str(consumers_root / "embed-home"),
                "CALIPER_DATA_DIR": str(embed_data),
                "TMPDIR": str(tmp_dir),
                "PATH": CLEAN_PATH,
            },
            text=True,
            capture_output=True,
            timeout=120.0,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AcceptanceError(
            f"with_embed timed out after 120s\n"
            f"stdout:\n{exc.stdout or ''}\nstderr:\n{exc.stderr or ''}"
        ) from exc
    except OSError as exc:
        raise AcceptanceError(f"failed to run with_embed: {exc}") from exc
    embed_output = (embed_proc.stdout or "") + (embed_proc.stderr or "")
    require_gpu = os.environ.get("CALIPER_REQUIRE_GPU") == "1"
    if embed_proc.returncode == 0:
        _assert(embed_png.is_file(), f"with_embed did not create {embed_png}")
        png_bytes = embed_png.read_bytes()
        _assert(
            len(png_bytes) > 100,
            f"with_embed PNG {embed_png} is too small ({len(png_bytes)} bytes)",
        )
        _assert(
            png_bytes[:8] == b"\x89PNG\r\n\x1a\n",
            f"with_embed output {embed_png} lacks PNG signature",
        )
        _log(f"with_embed PNG verified ({len(png_bytes)} bytes)")
    elif not require_gpu and (embed_proc.returncode == 77 or "attach_canvas failed" in embed_output):
        _log(f"with_embed headless render skipped (no GPU, exit {embed_proc.returncode})")
    else:
        raise AcceptanceError(
            f"with_embed failed with exit code {embed_proc.returncode}\n"
            f"stdout:\n{embed_proc.stdout}\nstderr:\n{embed_proc.stderr}"
        )

    _log("Caliper C++ archive layout, signatures, minos 14.0, relocatability, and consumers verified")


def _write_acp_stub(stub_path: Path, report_path: Path) -> None:
    """Write a Python 3.9-compatible ACP v1 stub agent for login-shell testing."""
    stub_source = f"""#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPORT_PATH = Path({str(report_path)!r})
MCP_PROTOCOL_VERSION = {MCP_PROTOCOL_VERSION!r}
SESSION_ID = "s1"


def send_acp(msg):
    sys.stdout.write(json.dumps(msg) + "\\n")
    sys.stdout.flush()


def write_report(payload):
    tmp_path = REPORT_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")
    os.replace(str(tmp_path), str(REPORT_PATH))


def find_caliper_server(session_params):
    servers = session_params.get("mcpServers") or []
    for entry in servers:
        if isinstance(entry, dict) and entry.get("name") == "caliper":
            return entry
    for entry in servers:
        if isinstance(entry, dict) and entry.get("command"):
            return entry
    return None


def mcp_request(proc, req_id, method, params, timeout=30.0):
    payload = {{"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}}
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload) + "\\n")
    proc.stdin.flush()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            stderr_text = proc.stderr.read() if proc.stderr is not None else ""
            raise RuntimeError(f"MCP server closed stdout during {{method}}; stderr={{stderr_text!r}}")
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(msg, dict) and msg.get("id") == req_id and "method" not in msg:
            return msg
    raise TimeoutError(f"timed out waiting for MCP response to {{method}}")


def mcp_notify(proc, method, params=None):
    payload = {{"jsonrpc": "2.0", "method": method}}
    if params is not None:
        payload["params"] = params
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(payload) + "\\n")
    proc.stdin.flush()


def query_live_catalog(server):
    command = server.get("command", "")
    args = [str(a) for a in (server.get("args") or [])]
    env = dict(os.environ)
    for item in server.get("env") or []:
        if isinstance(item, dict) and item.get("name"):
            env[str(item["name"])] = str(item.get("value", ""))

    proc = subprocess.Popen(
        [command, *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        init_resp = mcp_request(
            proc,
            1,
            "initialize",
            {{
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {{}},
                "clientInfo": {{"name": "agy-stub", "version": "1.0.0"}},
            }},
        )
        if "result" not in init_resp:
            raise RuntimeError(f"MCP initialize failed: {{init_resp}}")
        mcp_notify(proc, "notifications/initialized")

        last_result = None
        req_id = 2
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            call_resp = mcp_request(
                proc,
                req_id,
                "tools/call",
                {{"name": "catalog_list", "arguments": {{}}}},
            )
            req_id += 1
            last_result = call_resp.get("result")
            if last_result is None:
                raise RuntimeError(f"MCP catalog_list returned no result: {{call_resp}}")
            serialized = json.dumps(last_result).lower()
            if not last_result.get("isError") and ("live:" in serialized or "loss" in serialized):
                return last_result
            time.sleep(0.25)
        return last_result
    finally:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


def main():
    session_params = {{}}
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict) or "method" not in msg:
            continue

        method = msg.get("method", "")
        params = msg.get("params") or {{}}
        req_id = msg.get("id")

        if method == "initialize":
            send_acp(
                {{
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {{
                        "protocolVersion": 1,
                        "agentInfo": {{
                            "name": "agy-stub",
                            "title": "Agy Stub",
                            "version": "1.0.0",
                        }},
                        "agentCapabilities": {{
                            "loadSession": False,
                            "promptCapabilities": {{
                                "image": False,
                                "audio": False,
                                "embeddedContext": False,
                            }},
                            "mcpCapabilities": {{"http": False, "sse": False}},
                        }},
                        "authMethods": [],
                    }},
                }}
            )
        elif method == "session/new":
            session_params = params
            send_acp(
                {{
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {{
                        "sessionId": SESSION_ID,
                        "modes": {{
                            "currentModeId": "default",
                            "availableModes": [{{"id": "default", "name": "Default"}}],
                        }},
                    }},
                }}
            )
        elif method == "session/prompt":
            server = find_caliper_server(session_params)
            report = {{
                "argv": sys.argv,
                "path": os.environ.get("PATH", ""),
                "login_marker": os.environ.get("TEST_LOGIN_MARKER", ""),
                "mcp_command": server.get("command", "") if isinstance(server, dict) else "",
                "mcp_args": server.get("args", []) if isinstance(server, dict) else [],
                "catalog_response": None,
            }}
            reply_text = "Inspected live stream catalog."
            try:
                if server is None:
                    raise RuntimeError("session/new did not supply a caliper MCP server")
                report["catalog_response"] = query_live_catalog(server)
            except Exception as exc:
                report["error"] = f"{{type(exc).__name__}}: {{exc}}"
                reply_text = f"Catalog inspection failed: {{exc}}"
            write_report(report)
            send_acp(
                {{
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {{
                        "sessionId": SESSION_ID,
                        "update": {{
                            "sessionUpdate": "agent_message_chunk",
                            "content": {{"type": "text", "text": reply_text}},
                        }},
                    }},
                }}
            )
            send_acp(
                {{
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {{"stopReason": "end_turn"}},
                }}
            )
        elif method == "session/cancel":
            continue
        elif req_id is not None:
            send_acp(
                {{
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {{"code": -32601, "message": f"Method not found: {{method}}"}},
                }}
            )


if __name__ == "__main__":
    main()
"""
    stub_path.write_text(stub_source, encoding="utf-8")
    stub_path.chmod(0o755)


def _check_clean_path() -> None:
    segments = CLEAN_PATH.split(":")
    for forbidden in ("/opt/homebrew", "/usr/local"):
        for seg in segments:
            _assert(
                not seg.startswith(forbidden),
                f"CLEAN_PATH must not include {forbidden}: {CLEAN_PATH}",
            )


def _step_install_idempotent(
    dist_dir: Path,
    home_dir: Path,
    prefix_dir: Path,
    tmp_dir: Path,
    login_agents_dir: Path,
    uv_cache_dir: str | None,
) -> tuple[Path, Path, Path]:
    _log("Step 2: Running idempotent install twice into isolated prefix")
    install_sh = dist_dir / "install.sh"
    env = {
        "HOME": str(home_dir),
        "PATH": CLEAN_PATH,
        "TMPDIR": str(tmp_dir),
        "SHELL": "/bin/zsh",
    }
    if uv_cache_dir:
        env["UV_CACHE_DIR"] = uv_cache_dir

    cmd = ["/bin/sh", str(install_sh), "--from", str(dist_dir), "--prefix", str(prefix_dir)]
    _run(cmd, env=env, label="install.sh (first pass)")
    _run(cmd, env=env, label="install.sh (second pass)")

    app_bundle = prefix_dir / "Applications" / "Caliper.app"
    caliper_bin = app_bundle / "Contents" / "MacOS" / "caliper"
    caliper_mcp = app_bundle / "Contents" / "MacOS" / "caliper-mcp"
    cli_link = prefix_dir / "bin" / "caliper"
    venv_python = prefix_dir / "share" / "caliper" / "venv" / "bin" / "python"

    _assert(app_bundle.is_dir(), f"missing installed app bundle: {app_bundle}")
    _assert(caliper_bin.is_file() and os.access(caliper_bin, os.X_OK), f"missing executable: {caliper_bin}")
    _assert(caliper_mcp.is_file() and os.access(caliper_mcp, os.X_OK), f"missing executable: {caliper_mcp}")
    _assert(cli_link.exists() and os.access(cli_link, os.X_OK), f"missing CLI symlink: {cli_link}")
    _assert(venv_python.is_file() and os.access(venv_python, os.X_OK), f"missing private python: {venv_python}")

    # uv does not compile bytecode by default and the app starts its agent with PYTHONDONTWRITEBYTECODE, so
    # the install itself must leave the .pyc files. Nothing has imported the package yet at this point.
    caliper_pkg = next((venv_python.parent.parent / "lib").glob("python3.*/site-packages/caliper"), None)
    _assert(caliper_pkg is not None, f"missing installed caliper package under {venv_python.parent.parent}")
    _assert(
        any(caliper_pkg.glob("__pycache__/__init__.*.pyc")) and any(caliper_pkg.glob("agent/__pycache__/*.pyc")),
        f"install.sh left no compiled bytecode in {caliper_pkg}",
    )

    zprofile = home_dir / ".zprofile"
    _assert(zprofile.is_file(), f"missing profile file after install: {zprofile}")
    profile_text = zprofile.read_text(encoding="utf-8")
    _assert(
        profile_text.count(PROFILE_BEGIN) == 1,
        f"expected exactly 1 caliper profile block in {zprofile}, found {profile_text.count(PROFILE_BEGIN)}\n"
        f"{profile_text}",
    )
    _assert(
        profile_text.count(PROFILE_END) == 1,
        f"expected exactly 1 caliper profile end marker in {zprofile}",
    )
    expected_path_line = f'export PATH="{login_agents_dir}:$PATH"'
    _assert(
        expected_path_line in profile_text,
        f"install.sh did not preserve pre-existing PATH line in {zprofile}:\n{profile_text}",
    )
    _assert(
        f'export TEST_LOGIN_MARKER="{LOGIN_MARKER_VALUE}"' in profile_text,
        f"install.sh did not preserve TEST_LOGIN_MARKER in {zprofile}",
    )
    _log("Idempotent install verified")
    return app_bundle, cli_link, venv_python


def _parse_setup_json(raw: str) -> dict[str, Any]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AcceptanceError(f"caliper setup --json did not return valid JSON: {exc}\n{raw}") from exc
    _assert(isinstance(data, dict), f"expected JSON object from caliper setup --json, got: {type(data).__name__}")
    return data


def _feature_map(setup_state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    features = setup_state.get("features")
    _assert(isinstance(features, list), f"missing features list in setup JSON: {setup_state}")
    by_id: dict[str, dict[str, Any]] = {}
    for entry in features:
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            by_id[entry["id"]] = entry
    return by_id


def _parse_demo_list_json(raw: str) -> dict[str, Any]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AcceptanceError(f"caliper demo list --json did not return valid JSON: {exc}\n{raw}") from exc
    _assert(
        isinstance(data, dict),
        f"expected JSON object from caliper demo list --json, got: {type(data).__name__}",
    )
    return data


def _demo_map(demo_state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    demos = demo_state.get("demos")
    _assert(isinstance(demos, list), f"missing demos list in demo JSON: {demo_state}")
    by_id: dict[str, dict[str, Any]] = {}
    for entry in demos:
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            by_id[entry["id"]] = entry
    return by_id


def _build_pure_python_wheel(
    wheel_path: Path,
    pkg_name: str,
    version: str,
    init_code: str,
) -> None:
    wheel_path.parent.mkdir(parents=True, exist_ok=True)
    dist_info = f"{pkg_name}-{version}.dist-info"
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{pkg_name}/__init__.py", init_code)
        zf.writestr(
            f"{dist_info}/METADATA",
            f"Metadata-Version: 2.1\nName: {pkg_name}\nVersion: {version}\n"
            "Summary: Offline fixture demo wheel for packaged acceptance\n",
        )
        zf.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\n"
            "Generator: acceptance_packaged_install\n"
            "Root-Is-Purelib: true\n"
            "Tag: py3-none-any\n",
        )
        zf.writestr(
            f"{dist_info}/RECORD",
            f"{pkg_name}/__init__.py,,\n"
            f"{dist_info}/METADATA,,\n"
            f"{dist_info}/WHEEL,,\n"
            f"{dist_info}/RECORD,,\n",
        )


def _write_fixture_demo_catalog(
    catalog_path: Path,
    repo_dir: Path,
    commit: str,
    wheel_rel: str,
) -> None:
    payload = {
        "schema_version": 1,
        "demos": [
            {
                "id": "fixture-demo",
                "example_id": "ai.caliperapp.fixture-demo",
                "title": "Fixture Demo",
                "kind": "external",
                "summary": "Offline local git fixture demo for packaged acceptance.",
                "bundled_path": "",
                "repository": str(repo_dir),
                "commit": commit,
                "caliper_min": "",
                "python_version": "3.12",
                "install_args": [wheel_rel],
                "python_features": [],
                "license": "Apache-2.0",
                "downloads": [
                    {
                        "id": "weights",
                        "title": "Fixture Weights",
                        "kind": "file",
                        "source_repo": "weights/model.bin",
                        "approximate_bytes": 16,
                        "estimate": False,
                        "size_source": "Fixture",
                        "license": "CC-BY-4.0",
                        "gated": False,
                    }
                ],
            }
        ],
    }
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _step_demo_manager_fixture(
    dist_dir: Path,
    work_dir: Path,
    home_dir: Path,
    prefix_dir: Path,
    app_bundle: Path,
    tmp_dir: Path,
    uv_cache_dir: str | None,
) -> None:
    _log("Step 3: Verifying offline Demo Manager install, list, update, and remove")
    install_sh = dist_dir / "install.sh"
    data_dir = prefix_dir / "share" / "caliper"

    bundled_demos_json = app_bundle / "Contents" / "Resources" / "demos.json"
    _assert(
        bundled_demos_json.is_file(),
        f"packaged Caliper.app missing Contents/Resources/demos.json: {bundled_demos_json}",
    )

    base_cli_env = {
        "HOME": str(home_dir),
        "PATH": f"{prefix_dir / 'bin'}:{CLEAN_PATH}",
        "TMPDIR": str(tmp_dir),
        "SHELL": "/bin/zsh",
        "CALIPER_DATA_DIR": str(data_dir),
    }
    bundled_list_proc = _run(
        ["caliper", "demo", "list", "--json"],
        env=base_cli_env,
        label="caliper demo list --json (bundled catalog)",
    )
    bundled_demos = _demo_map(_parse_demo_list_json(bundled_list_proc.stdout))
    _assert(
        bundled_demos.get("mnist", {}).get("status") == "built in",
        f"expected bundled mnist status='built in': {bundled_demos}",
    )
    _assert(
        bundled_demos.get("circuit-trace", {}).get("status") == "not installed",
        f"expected bundled circuit-trace status='not installed': {bundled_demos}",
    )
    _assert(
        bundled_demos.get("stable-diffusion", {}).get("status") == "not installed",
        f"expected bundled stable-diffusion status='not installed': {bundled_demos}",
    )
    _assert(
        not (data_dir / "demos").exists(),
        f"caliper demo list unexpectedly created {data_dir / 'demos'}",
    )

    fixture_root = work_dir / "demo-fixture"
    repo_dir = fixture_root / "fixture-demo-repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    git_env = {
        "PATH": CLEAN_PATH,
        "HOME": str(home_dir),
        "TMPDIR": str(tmp_dir),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Caliper Acceptance",
        "GIT_AUTHOR_EMAIL": "acceptance@caliper.invalid",
        "GIT_COMMITTER_NAME": "Caliper Acceptance",
        "GIT_COMMITTER_EMAIL": "acceptance@caliper.invalid",
    }

    _run(["/usr/bin/git", "init", str(repo_dir)], env=git_env, label="git init fixture demo repo")
    _run(
        ["/usr/bin/git", "-C", str(repo_dir), "config", "commit.gpgsign", "false"],
        env=git_env,
        label="git config commit.gpgsign false",
    )
    _run(
        ["/usr/bin/git", "-C", str(repo_dir), "config", "user.name", "Caliper Acceptance"],
        env=git_env,
        label="git config user.name",
    )
    _run(
        ["/usr/bin/git", "-C", str(repo_dir), "config", "user.email", "acceptance@caliper.invalid"],
        env=git_env,
        label="git config user.email",
    )

    weights_a = b"fixture-weights1"
    weights_b = b"fixture-weights2"
    _assert(len(weights_a) == 16 and len(weights_b) == 16, "fixture weights must be 16 bytes")

    wheel_a_rel = "dist/fixture_demo-0.1.0-py3-none-any.whl"
    wheel_b_rel = "dist/fixture_demo-0.2.0-py3-none-any.whl"
    _build_pure_python_wheel(repo_dir / wheel_a_rel, "fixture_demo", "0.1.0", 'VERSION = "A"\n')
    (repo_dir / "weights").mkdir(parents=True, exist_ok=True)
    (repo_dir / "weights" / "model.bin").write_bytes(weights_a)
    _run(["/usr/bin/git", "-C", str(repo_dir), "add", "-A"], env=git_env, label="git add commit A")
    _run(["/usr/bin/git", "-C", str(repo_dir), "commit", "-m", "Commit A"], env=git_env, label="git commit A")
    commit_a = _run(
        ["/usr/bin/git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        env=git_env,
        label="git rev-parse commit A",
    ).stdout.strip()
    _assert(len(commit_a) == 40, f"unexpected commit A SHA: {commit_a!r}")

    _build_pure_python_wheel(repo_dir / wheel_b_rel, "fixture_demo", "0.2.0", 'VERSION = "B"\n')
    (repo_dir / "weights" / "model.bin").write_bytes(weights_b)
    _run(["/usr/bin/git", "-C", str(repo_dir), "add", "-A"], env=git_env, label="git add commit B")
    _run(["/usr/bin/git", "-C", str(repo_dir), "commit", "-m", "Commit B"], env=git_env, label="git commit B")
    commit_b = _run(
        ["/usr/bin/git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        env=git_env,
        label="git rev-parse commit B",
    ).stdout.strip()
    _assert(len(commit_b) == 40 and commit_b != commit_a, f"unexpected commit B SHA: {commit_b!r}")

    catalog_path = fixture_root / "demos_fixture.json"
    _write_fixture_demo_catalog(catalog_path, repo_dir, commit_a, wheel_a_rel)

    demo_env = {
        "HOME": str(home_dir),
        "PATH": f"{prefix_dir / 'bin'}:{CLEAN_PATH}",
        "TMPDIR": str(tmp_dir),
        "SHELL": "/bin/zsh",
        "CALIPER_DATA_DIR": str(data_dir),
        "CALIPER_DEMO_CATALOG": str(catalog_path),
        "UV_OFFLINE": "1",
        "UV_PYTHON_DOWNLOADS": "never",
    }
    if uv_cache_dir:
        demo_env["UV_CACHE_DIR"] = uv_cache_dir

    _run(
        [
            "/bin/sh",
            str(install_sh),
            "--runtime-only",
            "--from",
            str(app_bundle),
            "--demos",
            "fixture-demo",
            "--accept-license",
        ],
        env=demo_env,
        label="install.sh --runtime-only --demos fixture-demo --accept-license (offline)",
    )

    after_install_proc = _run(
        ["caliper", "demo", "list", "--json"],
        env=demo_env,
        label="caliper demo list --json (after install)",
    )
    after_install = _demo_map(_parse_demo_list_json(after_install_proc.stdout))
    fixture_entry = after_install.get("fixture-demo")
    _assert(isinstance(fixture_entry, dict), f"missing fixture-demo in list JSON: {after_install}")
    _assert(
        fixture_entry.get("status") == "installed",
        f"expected fixture-demo status='installed', got: {fixture_entry}",
    )
    _assert(
        fixture_entry.get("installed_commit") == commit_a
        and fixture_entry.get("pinned_commit") == commit_a,
        f"expected fixture-demo pinned and installed at {commit_a}: {fixture_entry}",
    )
    _assert(
        fixture_entry.get("models_downloaded") is True,
        f"expected fixture-demo models_downloaded=true: {fixture_entry}",
    )

    demo_dir = data_dir / "demos" / "fixture-demo"
    demo_python = demo_dir / "venv" / "bin" / "python"
    demo_weights = demo_dir / "models" / "weights"
    _assert(demo_python.is_file() and os.access(demo_python, os.X_OK), f"missing demo venv python: {demo_python}")
    _assert((demo_dir / "demo.json").is_file(), f"missing demo receipt: {demo_dir / 'demo.json'}")
    _assert(demo_weights.is_file(), f"missing downloaded fixture weights: {demo_weights}")
    _assert(demo_weights.read_bytes() == weights_a, "unexpected fixture weights content at commit A")
    _run(
        [str(demo_python), "-c", "import caliper, fixture_demo; assert fixture_demo.VERSION == 'A'"],
        env=demo_env,
        label="demo venv python import caliper, fixture_demo (commit A)",
    )

    # Advance catalog pin to commit B and verify update detection and offline update.
    _write_fixture_demo_catalog(catalog_path, repo_dir, commit_b, wheel_b_rel)
    pending_update_proc = _run(
        ["caliper", "demo", "list", "--json"],
        env=demo_env,
        label="caliper demo list --json (commit B pin)",
    )
    pending_entry = _demo_map(_parse_demo_list_json(pending_update_proc.stdout)).get("fixture-demo")
    _assert(isinstance(pending_entry, dict), f"missing fixture-demo after catalog advance: {pending_update_proc.stdout}")
    _assert(
        pending_entry.get("status") == "update available",
        f"expected fixture-demo status='update available', got: {pending_entry}",
    )
    _assert(
        pending_entry.get("installed_commit") == commit_a
        and pending_entry.get("pinned_commit") == commit_b,
        f"expected installed={commit_a} pinned={commit_b}: {pending_entry}",
    )

    _run(
        ["caliper", "demo", "update", "fixture-demo", "--accept-license"],
        env=demo_env,
        label="caliper demo update fixture-demo --accept-license (offline)",
    )

    after_update_proc = _run(
        ["caliper", "demo", "list", "--json"],
        env=demo_env,
        label="caliper demo list --json (after update)",
    )
    updated_entry = _demo_map(_parse_demo_list_json(after_update_proc.stdout)).get("fixture-demo")
    _assert(isinstance(updated_entry, dict), f"missing fixture-demo after update: {after_update_proc.stdout}")
    _assert(
        updated_entry.get("status") == "installed",
        f"expected fixture-demo status='installed' after update, got: {updated_entry}",
    )
    _assert(
        updated_entry.get("installed_commit") == commit_b
        and updated_entry.get("pinned_commit") == commit_b,
        f"expected fixture-demo at commit B ({commit_b}): {updated_entry}",
    )
    _assert(demo_weights.is_file() and demo_weights.read_bytes() == weights_b, "fixture weights did not update to commit B")
    _run(
        [str(demo_python), "-c", "import caliper, fixture_demo; assert fixture_demo.VERSION == 'B'"],
        env=demo_env,
        label="demo venv python import caliper, fixture_demo (commit B)",
    )

    # Remove fixture-demo and verify clean deletion with zero leftover directories.
    _run(
        ["caliper", "demo", "remove", "fixture-demo"],
        env=demo_env,
        label="caliper demo remove fixture-demo",
    )
    _assert(not demo_dir.exists(), f"fixture demo directory remained after removal: {demo_dir}")
    _assert(not (data_dir / "demos").exists(), f"empty demos directory remained after removal: {data_dir / 'demos'}")

    after_remove_proc = _run(
        ["caliper", "demo", "list", "--json"],
        env=demo_env,
        label="caliper demo list --json (after remove)",
    )
    removed_entry = _demo_map(_parse_demo_list_json(after_remove_proc.stdout)).get("fixture-demo")
    _assert(
        isinstance(removed_entry, dict) and removed_entry.get("status") == "not installed",
        f"expected fixture-demo status='not installed' after remove, got: {removed_entry}",
    )
    _log("Offline Demo Manager fixture install, list, update, and remove verified")


def _step_cli_and_setup(
    home_dir: Path,
    prefix_dir: Path,
    tmp_dir: Path,
    uv_cache_dir: str | None,
) -> None:
    _log("Step 4: Checking caliper CLI, setup --json, feature installation, and caliper-agent")
    env = {
        "HOME": str(home_dir),
        "PATH": f"{prefix_dir / 'bin'}:{CLEAN_PATH}",
        "TMPDIR": str(tmp_dir),
        "SHELL": "/bin/zsh",
    }
    if uv_cache_dir:
        env["UV_CACHE_DIR"] = uv_cache_dir

    info_proc = _run(["caliper", "info"], env=env)
    _assert(
        "host " in info_proc.stdout and "caliper" in info_proc.stdout.lower(),
        f"unexpected caliper info output:\n{info_proc.stdout}",
    )

    _run(["caliper", "list"], env=env)

    before_proc = _run(["caliper", "setup", "--json"], env=env)
    before = _parse_setup_json(before_proc.stdout)
    _assert(bool(before.get("python")), f"expected non-empty python path in setup JSON: {before}")
    _assert(before.get("caliper") is True, f"expected caliper=true in setup JSON: {before}")
    _assert(before.get("agent") is True, f"expected agent=true in setup JSON: {before}")
    before_features = _feature_map(before)
    _assert("examples" in before_features, f"missing examples feature in setup JSON: {before}")
    _assert(
        before_features["examples"].get("installed") is False,
        f"expected examples.installed=false before setup: {before}",
    )

    _run(["caliper", "setup", "examples"], env=env, timeout=600.0)

    after_proc = _run(["caliper", "setup", "--json"], env=env)
    after = _parse_setup_json(after_proc.stdout)
    after_features = _feature_map(after)
    _assert("torch" in after_features and "examples" in after_features, f"missing features after setup: {after}")
    _assert(
        after_features["torch"].get("installed") is True,
        f"expected torch.installed=true after caliper setup examples: {after}",
    )
    _assert(
        after_features["examples"].get("installed") is True,
        f"expected examples.installed=true after caliper setup examples: {after}",
    )

    agent_exe = prefix_dir / "share" / "caliper" / "venv" / "bin" / "caliper-agent"
    _assert(agent_exe.is_file() and os.access(agent_exe, os.X_OK), f"missing caliper-agent: {agent_exe}")
    agent_env = dict(env)
    agent_env["CALIPER_AGENT_OFFLINE"] = "1"
    _run([str(agent_exe), "--help"], env=agent_env)
    _log("CLI and feature setup verified")


def _terminate_process(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
    except OSError:
        pass


def _step_mnist_and_finder_app(
    home_dir: Path,
    prefix_dir: Path,
    tmp_dir: Path,
    app_data_dir: Path,
    workspace_dir: Path,
    login_agents_dir: Path,
    report_path: Path,
    app_bundle: Path,
    venv_python: Path,
    mnist_data_dir: Path,
    *,
    expected_cli_bin_dir: Path | None = None,
    steps: int = 30,
    step_label: str = "Step 5: Running canonical MNIST + Finder-like Caliper.app attachment + ACP agent discovery",
) -> None:
    _log(step_label)
    cli_bin_dir = expected_cli_bin_dir if expected_cli_bin_dir is not None else (prefix_dir / "bin")
    if report_path.exists():
        report_path.unlink()
    app_data_dir.mkdir(parents=True, exist_ok=True)
    side_chat_path = app_data_dir / "side-chat.json"
    side_chat_path.write_text(
        json.dumps({"agent": "antigravity", "open": False}) + "\n",
        encoding="utf-8",
    )

    mnist_cmd = [
        str(venv_python),
        "-u",
        "-m",
        "caliper.examples.mnist",
        "--mode",
        "app",
        "--steps",
        str(steps),
        "--pace",
        "0.08",
        "--probe-every",
        "5",
        "--wait",
        "60",
        "--data-dir",
        str(mnist_data_dir),
    ]
    mnist_env = {
        "HOME": str(home_dir),
        "PATH": f"{cli_bin_dir}:{CLEAN_PATH}",
        "TMPDIR": str(tmp_dir),
        "SHELL": "/bin/zsh",
        "CALIPER_DATA_DIR": str(app_data_dir),
    }

    mnist_stdout_lines: list[str] = []
    mnist_stderr_lines: list[str] = []
    stream_url_holder: dict[str, str] = {}
    stream_ready = threading.Event()

    def _read_mnist_stdout(pipe: Any) -> None:
        for line in pipe:
            mnist_stdout_lines.append(line)
            if "url" not in stream_url_holder:
                match = STREAM_URL_RE.search(line)
                if match:
                    stream_url_holder["url"] = match.group(1)
                    stream_ready.set()

    def _read_mnist_stderr(pipe: Any) -> None:
        for line in pipe:
            mnist_stderr_lines.append(line)

    mnist_proc: subprocess.Popen[str] | None = None
    app_proc: subprocess.Popen[str] | None = None

    try:
        _log(f"+ starting caliper.examples.mnist (--mode app --steps {steps})")
        mnist_proc = subprocess.Popen(
            mnist_cmd,
            env=mnist_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        t_out = threading.Thread(target=_read_mnist_stdout, args=(mnist_proc.stdout,), daemon=True)
        t_err = threading.Thread(target=_read_mnist_stderr, args=(mnist_proc.stderr,), daemon=True)
        t_out.start()
        t_err.start()

        deadline = time.monotonic() + 90.0
        while not stream_ready.is_set() and time.monotonic() < deadline:
            if mnist_proc.poll() is not None:
                break
            stream_ready.wait(timeout=0.2)

        if "url" not in stream_url_holder:
            _terminate_process(mnist_proc)
            t_out.join(timeout=5.0)
            t_err.join(timeout=5.0)
            raise AcceptanceError(
                "mnist.py did not print a stream URL before exiting or timing out\n"
                f"stdout:\n{''.join(mnist_stdout_lines)}\n"
                f"stderr:\n{''.join(mnist_stderr_lines)}"
            )

        stream_url = stream_url_holder["url"]
        _log(f"Captured live stream URL from mnist.py (attached target ready)")

        caliper_exe = app_bundle / "Contents" / "MacOS" / "caliper"
        app_cmd = [
            str(caliper_exe),
            "--hidden",
            "--url",
            stream_url,
            "--api",
            "--api-port",
            "0",
            "--workspace",
            str(workspace_dir),
        ]
        # Minimal Finder-like environment: no SHLVL, no TERM, no login-agents, no prefix/bin.
        app_env = {
            "HOME": str(home_dir),
            "SHELL": "/bin/zsh",
            "TMPDIR": str(tmp_dir),
            "PATH": CLEAN_PATH,
            "CALIPER_DATA_DIR": str(app_data_dir),
            "CALIPER_AGENT_OFFLINE": "1",
            "CALIPER_WINDOW_SIZE": "960x600",
            "CALIPER_EXIT_AFTER": "90",
            "CALIPER_TEST_BLUEPRINT_UI": (
                "wait 60; chat open; wait 10; chat focus; wait 5; "
                "type Inspect live stream; wait 3; key enter; "
                "chat item stop - DONE; wait 15; quit"
            ),
        }

        _log("+ launching Caliper.app --hidden with Finder-like environment")
        app_proc = subprocess.Popen(
            app_cmd,
            env=app_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            app_stdout, app_stderr = app_proc.communicate(timeout=120.0)
        except subprocess.TimeoutExpired as exc:
            _terminate_process(app_proc)
            raise AcceptanceError(
                f"Caliper.app timed out after 120s\nstdout:\n{exc.stdout or ''}\nstderr:\n{exc.stderr or ''}"
            ) from exc

        try:
            mnist_rc = mnist_proc.wait(timeout=120.0)
        except subprocess.TimeoutExpired as exc:
            _terminate_process(mnist_proc)
            t_out.join(timeout=5.0)
            t_err.join(timeout=5.0)
            raise AcceptanceError(
                "mnist.py timed out after Caliper.app exited\n"
                f"stdout:\n{''.join(mnist_stdout_lines)}\nstderr:\n{''.join(mnist_stderr_lines)}"
            ) from exc

        t_out.join(timeout=5.0)
        t_err.join(timeout=5.0)
        mnist_stdout = "".join(mnist_stdout_lines)
        mnist_stderr = "".join(mnist_stderr_lines)

        _assert(
            app_proc.returncode == 0,
            f"Caliper.app exited with code {app_proc.returncode}\n"
            f"stdout:\n{app_stdout}\nstderr:\n{app_stderr}",
        )
        _assert(
            mnist_rc == 0,
            f"mnist.py exited with code {mnist_rc}\nstdout:\n{mnist_stdout}\nstderr:\n{mnist_stderr}",
        )
        expected_done = f"done  steps={steps}"
        _assert(
            expected_done in mnist_stdout,
            f"mnist.py stdout missing {expected_done!r}:\n{mnist_stdout}\nstderr:\n{mnist_stderr}",
        )
        _assert(
            "[renderer] metal" in app_stderr,
            f"Caliper.app stderr missing '[renderer] metal':\n{app_stderr}",
        )
        _assert(
            "[ui] done" in app_stderr,
            f"Caliper.app stderr missing '[ui] done':\n{app_stderr}",
        )
        _assert(
            "[ui] stopped" not in app_stderr,
            f"Caliper.app UI script stopped early:\n{app_stderr}",
        )
        _assert(
            report_path.is_file(),
            f"ACP stub did not write agent report at {report_path}\nCaliper.app stderr:\n{app_stderr}",
        )

        report = json.loads(report_path.read_text(encoding="utf-8"))
        _assert(isinstance(report, dict), f"agent report is not a JSON object: {report}")
        _assert(
            "error" not in report,
            f"ACP stub reported an error: {report.get('error')}\nreport={json.dumps(report, indent=2)}",
        )
        reported_path = str(report.get("path", ""))
        reported_path_parts = reported_path.split(":")
        _assert(
            str(login_agents_dir) in reported_path_parts,
            f"login-shell PATH did not propagate {login_agents_dir}: {reported_path!r}",
        )
        _assert(
            str(cli_bin_dir) in reported_path_parts,
            f"login-shell PATH did not include installed CLI bin {cli_bin_dir}: {reported_path!r}",
        )
        _assert(
            report.get("login_marker") == LOGIN_MARKER_VALUE,
            f"expected login_marker={LOGIN_MARKER_VALUE!r}, got {report.get('login_marker')!r}",
        )
        expected_mcp = (app_bundle / "Contents" / "MacOS" / "caliper-mcp").resolve()
        reported_mcp = str(report.get("mcp_command", ""))
        _assert(
            bool(reported_mcp) and Path(reported_mcp).resolve() == expected_mcp,
            f"expected mcp_command={expected_mcp}, got {reported_mcp!r}",
        )
        catalog_resp = report.get("catalog_response")
        _assert(
            isinstance(catalog_resp, dict),
            f"missing catalog_response in agent report: {json.dumps(report, indent=2)}",
        )
        _assert(
            catalog_resp.get("isError") is not True,
            f"MCP catalog_list returned an error: {json.dumps(catalog_resp, indent=2)}",
        )
        structured = catalog_resp.get("structuredContent")
        entries = structured.get("entries") if isinstance(structured, dict) else None
        live_ids = [
            entry.get("id")
            for entry in (entries or [])
            if isinstance(entry, dict) and entry.get("kind") == "live"
        ]
        catalog_text = json.dumps(catalog_resp).lower()
        _assert(
            bool(live_ids) and ("live:loss" in live_ids or "loss" in catalog_text),
            f"MCP catalog_list did not include live stream data: {json.dumps(catalog_resp, indent=2)}",
        )
        _log("MNIST live streaming, Finder-like login shell discovery, and bundled MCP verified")
    finally:
        _terminate_process(app_proc)
        _terminate_process(mnist_proc)


def _step_clean_uninstall(
    dist_dir: Path,
    work_dir: Path,
    home_dir: Path,
    prefix_dir: Path,
    tmp_dir: Path,
    login_agents_dir: Path,
    uv_cache_dir: str | None,
) -> None:
    _log("Step 6: Verifying user-data preservation on --uninstall, --uninstall --purge, and fresh home")
    install_sh = dist_dir / "install.sh"

    # Seed user data in ~/Library/Application Support/Caliper (workspace, database, settings)
    # plus a cache file in ~/Library/Caches/Caliper, then run an upgrade/reinstall into the
    # shared app-data directory to prove neither reinstall nor --uninstall deletes user data.
    user_app_data = home_dir / "Library" / "Application Support" / "Caliper"
    user_cache = home_dir / "Library" / "Caches" / "Caliper"
    (user_app_data / "workspace").mkdir(parents=True, exist_ok=True)
    user_cache.mkdir(parents=True, exist_ok=True)

    ws_file = user_app_data / "workspace" / "saved.blueprint.toml"
    db_file = user_app_data / "metrics.duckdb"
    settings_file = user_app_data / "widget-agent.json"
    cache_file = user_cache / "recent.cache"

    ws_bytes = b'caliper_blueprint = 4\n\n[blueprint]\ntitle = "Saved"\n'
    db_bytes = b"DUCKDB-ACCEPTANCE-METRICS\x00\x01\x02\x03"
    settings_bytes = b'{"preset": "ollama"}\n'
    ws_file.write_bytes(ws_bytes)
    db_file.write_bytes(db_bytes)
    settings_file.write_bytes(settings_bytes)
    cache_file.write_bytes(b"cache-entry")

    reinstall_env = {
        "HOME": str(home_dir),
        "PATH": CLEAN_PATH,
        "TMPDIR": str(tmp_dir),
        "SHELL": "/bin/zsh",
        "CALIPER_DATA_DIR": str(user_app_data),
    }
    if uv_cache_dir:
        reinstall_env["UV_CACHE_DIR"] = uv_cache_dir

    _run(
        ["/bin/sh", str(install_sh), "--from", str(dist_dir), "--prefix", str(prefix_dir)],
        env=reinstall_env,
        label="install.sh (reinstall over seeded user data)",
    )
    _assert((user_app_data / "venv" / "bin" / "python").is_file(), "reinstall missing shared venv python")
    _assert((user_app_data / "bin" / "uv").is_file(), "reinstall missing shared uv binary")
    _assert(ws_file.read_bytes() == ws_bytes, "reinstall modified workspace file")
    _assert(db_file.read_bytes() == db_bytes, "reinstall modified database file")
    _assert(settings_file.read_bytes() == settings_bytes, "reinstall modified settings file")

    env = {
        "HOME": str(home_dir),
        "PATH": CLEAN_PATH,
        "TMPDIR": str(tmp_dir),
        "SHELL": "/bin/zsh",
    }
    uninst_proc = _run(
        ["/bin/sh", str(install_sh), "--uninstall", "--prefix", str(prefix_dir)],
        env=env,
        label="install.sh --uninstall (primary prefix, preserving user data)",
    )
    _assert(not prefix_dir.exists(), f"prefix still exists after uninstall: {prefix_dir}")
    _assert(not user_cache.exists(), f"cache directory still exists after uninstall: {user_cache}")
    for removed_name in ("bin", "python", "venv", "wheels", ".uv-cache"):
        _assert(
            not (user_app_data / removed_name).exists(),
            f"installer runtime entry {removed_name} remained in {user_app_data} after --uninstall",
        )

    kept_rel = sorted(str(p.relative_to(user_app_data)) for p in user_app_data.rglob("*"))
    expected_kept = [
        "metrics.duckdb",
        "widget-agent.json",
        "workspace",
        "workspace/saved.blueprint.toml",
    ]
    _assert(
        kept_rel == expected_kept,
        f"expected --uninstall to keep {expected_kept}, got {kept_rel}",
    )
    _assert(ws_file.read_bytes() == ws_bytes, "workspace file corrupted by --uninstall")
    _assert(db_file.read_bytes() == db_bytes, "database file corrupted by --uninstall")
    _assert(settings_file.read_bytes() == settings_bytes, "settings file corrupted by --uninstall")

    for required_msg in (str(user_app_data), "metrics.duckdb", "widget-agent.json", "workspace/", "--uninstall --purge"):
        _assert(
            required_msg in uninst_proc.stdout,
            f"--uninstall output missing {required_msg!r}:\n{uninst_proc.stdout}",
        )

    zprofile = home_dir / ".zprofile"
    _assert(zprofile.is_file(), f"pre-existing profile file was unexpectedly deleted: {zprofile}")
    profile_text = zprofile.read_text(encoding="utf-8")
    _assert(
        "caliper initialize" not in profile_text,
        f"caliper profile block remained in {zprofile} after uninstall:\n{profile_text}",
    )
    _assert(
        f'export TEST_LOGIN_MARKER="{LOGIN_MARKER_VALUE}"' in profile_text,
        f"user TEST_LOGIN_MARKER line lost from {zprofile} after uninstall:\n{profile_text}",
    )
    _assert(
        f'export PATH="{login_agents_dir}:$PATH"' in profile_text,
        f"user PATH line lost from {zprofile} after uninstall:\n{profile_text}",
    )

    _run(
        ["/bin/sh", str(install_sh), "--uninstall", "--purge", "--prefix", str(prefix_dir)],
        env=env,
        label="install.sh --uninstall --purge (remove kept user data)",
    )
    _assert(not user_app_data.exists(), f"app-data folder still exists after --uninstall --purge: {user_app_data}")
    _assert(not user_cache.exists(), f"cache folder still exists after --uninstall --purge: {user_cache}")
    _assert(not prefix_dir.exists(), f"prefix still exists after --uninstall --purge: {prefix_dir}")
    caliper_leftovers = sorted(
        str(p.relative_to(home_dir))
        for p in home_dir.rglob("*")
        if "caliper" in str(p.relative_to(home_dir)).lower()
    )
    _assert(
        not caliper_leftovers,
        f"Caliper files remained in {home_dir} after --uninstall --purge: {caliper_leftovers}",
    )

    clean_home = work_dir / "clean-home"
    prefix2 = work_dir / "prefix2"
    clean_home.mkdir(parents=True, exist_ok=True)
    clean_env = {
        "HOME": str(clean_home),
        "PATH": CLEAN_PATH,
        "TMPDIR": str(tmp_dir),
        "SHELL": "/bin/zsh",
    }
    if uv_cache_dir:
        clean_env["UV_CACHE_DIR"] = uv_cache_dir

    _run(
        ["/bin/sh", str(install_sh), "--from", str(dist_dir), "--prefix", str(prefix2)],
        env=clean_env,
        label="install.sh (fresh home install)",
    )
    _assert((prefix2 / "Applications" / "Caliper.app").is_dir(), f"fresh install missing app bundle: {prefix2}")
    clean_zprofile = clean_home / ".zprofile"
    _assert(clean_zprofile.is_file(), f"fresh install did not create {clean_zprofile}")
    _assert(PROFILE_BEGIN in clean_zprofile.read_text(encoding="utf-8"), "fresh install profile missing block")

    _run(
        ["/bin/sh", str(install_sh), "--uninstall", "--prefix", str(prefix2)],
        env={
            "HOME": str(clean_home),
            "PATH": CLEAN_PATH,
            "TMPDIR": str(tmp_dir),
            "SHELL": "/bin/zsh",
        },
        label="install.sh --uninstall (fresh home)",
    )
    _assert(not prefix2.exists(), f"prefix2 still exists after uninstall: {prefix2}")
    _assert(not clean_zprofile.exists(), f"fresh home .zprofile was not removed on uninstall: {clean_zprofile}")
    leftover = sorted(str(p.relative_to(clean_home)) for p in clean_home.rglob("*"))
    _assert(not leftover, f"fresh home has leftover files after uninstall: {leftover}")
    _log("Clean uninstall verified")


def _detach_dmg(mnt_dir: Path) -> None:
    if not mnt_dir.exists() or not os.path.ismount(mnt_dir):
        return
    clean_env = {"PATH": CLEAN_PATH}
    proc = subprocess.run(
        ["/usr/bin/hdiutil", "detach", str(mnt_dir)],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 and os.path.ismount(mnt_dir):
        subprocess.run(
            ["/usr/bin/hdiutil", "detach", "-force", str(mnt_dir)],
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )


def _step_disk_image_route(
    dist_dir: Path,
    work_dir: Path,
    uv_cache_dir: str | None,
    mnist_data_dir: Path,
) -> None:
    _log("Step 7: Verifying disk-image mount, First-Launch Setup, live MNIST, and dual-mode uninstall")
    dmg_path = dist_dir / "Caliper-macos-arm64.dmg"
    dmg_root = work_dir / "dmg-test"
    mnt_dir = dmg_root / "mnt"
    apps_dir = dmg_root / "Applications"
    dmg_home = dmg_root / "home"
    dmg_tmp = dmg_root / "tmp"
    dmg_workspace = dmg_root / "workspace"
    dmg_agents = dmg_root / "login-agents"
    for directory in (mnt_dir, apps_dir, dmg_home, dmg_tmp, dmg_workspace, dmg_agents):
        directory.mkdir(parents=True, exist_ok=True)

    dmg_report = dmg_root / "agent-report.json"
    _write_acp_stub(dmg_agents / "agy", dmg_report)
    (dmg_home / ".zprofile").write_text(
        f'export PATH="{dmg_agents}:$PATH"\n'
        f'export TEST_LOGIN_MARKER="{LOGIN_MARKER_VALUE}"\n',
        encoding="utf-8",
    )

    installed_app = apps_dir / "Caliper.app"
    clean_env = {"PATH": CLEAN_PATH}
    try:
        _run(
            [
                "/usr/bin/hdiutil",
                "attach",
                "-nobrowse",
                "-readonly",
                "-mountpoint",
                str(mnt_dir),
                str(dmg_path),
            ],
            env=clean_env,
            label="hdiutil attach -nobrowse Caliper-macos-arm64.dmg",
        )
        mounted_app = mnt_dir / "Caliper.app"
        mounted_apps_link = mnt_dir / "Applications"
        _assert(mounted_app.is_dir(), f"mounted disk image missing Caliper.app: {mounted_app}")
        _assert(
            mounted_apps_link.is_symlink() and os.readlink(mounted_apps_link) == "/Applications",
            f"mounted disk image missing Applications -> /Applications symlink: {mounted_apps_link}",
        )
        _run(
            ["/bin/cp", "-a", str(mounted_app), str(installed_app)],
            env=clean_env,
            label="cp -a mounted Caliper.app into scratch Applications",
        )
    finally:
        _detach_dmg(mnt_dir)

    _assert(not os.path.ismount(mnt_dir), f"disk image remained mounted at {mnt_dir}")
    _assert(installed_app.is_dir(), f"copied Caliper.app missing: {installed_app}")

    bundled_installer = installed_app / "Contents" / "Resources" / "install.sh"
    _assert(
        bundled_installer.is_file() and os.access(bundled_installer, os.X_OK),
        f"copied Caliper.app missing executable Contents/Resources/install.sh: {bundled_installer}",
    )

    # Keep a clean copy of the disk-image app bundle to test direct bundled --uninstall --purge later.
    purge_apps_dir = dmg_root / "purge-apps"
    purge_apps_dir.mkdir(parents=True, exist_ok=True)
    _run(
        ["/bin/cp", "-a", str(installed_app), str(purge_apps_dir / "Caliper.app")],
        env=clean_env,
        label="cp -a Caliper.app for direct bundled --uninstall --purge check",
    )

    dmg_app_data = dmg_root / "Caliper"
    caliper_exe = installed_app / "Contents" / "MacOS" / "caliper"

    setup_ui_script = (
        "page landing; "
        "setup until offered 30; "
        "setup skip cli; "
        "setup install python; "
        "setup until done 300; "
        "setup install feature examples; "
        "setup until done 600; "
        "setup dismiss; "
        "settings open; "
        "settings until open; "
        "setup install cli; "
        "setup until done 60; "
        "settings close; "
        "wait 5; "
        "quit"
    )
    setup_env = {
        "HOME": str(dmg_home),
        "SHELL": "/bin/zsh",
        "TMPDIR": str(dmg_tmp),
        "PATH": CLEAN_PATH,
        "CALIPER_DATA_DIR": str(dmg_app_data),
        "CALIPER_AGENT_OFFLINE": "1",
        "CALIPER_WINDOW_SIZE": "960x720",
        "CALIPER_EXIT_AFTER": "600",
        "CALIPER_TEST_BLUEPRINT_UI": setup_ui_script,
    }
    if uv_cache_dir:
        setup_env["UV_CACHE_DIR"] = uv_cache_dir

    setup_proc = _run(
        [str(caliper_exe), "--hidden", "--workspace", str(dmg_workspace)],
        env=setup_env,
        timeout=660.0,
        label="Caliper.app --hidden (headless First-Launch Setup + Settings CLI install)",
    )
    _assert(
        "[renderer] metal" in setup_proc.stderr,
        f"First-Launch Setup stderr missing '[renderer] metal':\n{setup_proc.stderr}",
    )
    _assert(
        "[ui] done" in setup_proc.stderr and "[ui] stopped" not in setup_proc.stderr,
        f"First-Launch Setup UI script did not complete cleanly:\n{setup_proc.stderr}",
    )

    first_launch_json = dmg_app_data / "first-launch.json"
    _assert(first_launch_json.is_file(), f"missing first-launch.json after skip: {first_launch_json}")
    fl_state = json.loads(first_launch_json.read_text(encoding="utf-8"))
    _assert(fl_state.get("cli_skipped") is True, f"expected cli_skipped=true in {first_launch_json}: {fl_state}")

    cli_bin_dir = dmg_home / ".local" / "bin"
    cli_link = cli_bin_dir / "caliper"
    _assert(cli_link.is_symlink(), f"First-Launch Setup did not create CLI symlink: {cli_link}")
    _assert(
        cli_link.resolve() == caliper_exe.resolve(),
        f"expected {cli_link} -> {caliper_exe.resolve()}, got {cli_link.resolve()}",
    )

    zprofile = dmg_home / ".zprofile"
    profile_text = zprofile.read_text(encoding="utf-8")
    _assert(profile_text.count(PROFILE_BEGIN) == 1, f"expected 1 profile block in {zprofile}:\n{profile_text}")
    _assert(profile_text.count(PROFILE_END) == 1, f"expected 1 profile end marker in {zprofile}")
    _assert(str(cli_bin_dir) in profile_text, f"profile block missing {cli_bin_dir}:\n{profile_text}")
    _assert(f'export PATH="{dmg_agents}:$PATH"' in profile_text, f"lost login-agents PATH in {zprofile}")
    _assert(f'export TEST_LOGIN_MARKER="{LOGIN_MARKER_VALUE}"' in profile_text, f"lost marker in {zprofile}")

    cli_env = {
        "HOME": str(dmg_home),
        "PATH": f"{cli_bin_dir}:{CLEAN_PATH}",
        "TMPDIR": str(dmg_tmp),
        "SHELL": "/bin/zsh",
        "CALIPER_DATA_DIR": str(dmg_app_data),
    }
    info_proc = _run(["caliper", "info"], env=cli_env, label="caliper info (disk-image CLI)")
    _assert("host " in info_proc.stdout, f"unexpected caliper info output:\n{info_proc.stdout}")

    setup_json_proc = _run(["caliper", "setup", "--json"], env=cli_env, label="caliper setup --json (disk-image CLI)")
    setup_json = _parse_setup_json(setup_json_proc.stdout)
    _assert(setup_json.get("caliper") is True, f"expected caliper=true after First-Launch Setup: {setup_json}")
    _assert(setup_json.get("agent") is True, f"expected agent=true after First-Launch Setup: {setup_json}")
    dmg_features = _feature_map(setup_json)
    _assert(
        dmg_features.get("torch", {}).get("installed") is True
        and dmg_features.get("examples", {}).get("installed") is True,
        f"expected torch and examples installed after First-Launch Setup: {setup_json}",
    )

    venv_python = dmg_app_data / "venv" / "bin" / "python"
    agent_exe = dmg_app_data / "venv" / "bin" / "caliper-agent"
    _assert(venv_python.is_file() and os.access(venv_python, os.X_OK), f"missing venv python: {venv_python}")
    _assert(agent_exe.is_file() and os.access(agent_exe, os.X_OK), f"missing caliper-agent: {agent_exe}")
    _run(
        [str(agent_exe), "--help"],
        env={**cli_env, "CALIPER_AGENT_OFFLINE": "1"},
        label="caliper-agent --help (disk-image runtime)",
    )

    _step_mnist_and_finder_app(
        home_dir=dmg_home,
        prefix_dir=dmg_root,
        tmp_dir=dmg_tmp,
        app_data_dir=dmg_app_data,
        workspace_dir=dmg_workspace,
        login_agents_dir=dmg_agents,
        report_path=dmg_report,
        app_bundle=installed_app,
        venv_python=venv_python,
        mnist_data_dir=mnist_data_dir,
        expected_cli_bin_dir=cli_bin_dir,
        steps=20,
        step_label="Step 7b: Running canonical MNIST + Finder-like attachment on disk-image install",
    )

    # Seed user data and cache in dmg_home, then run bundled install.sh --uninstall (offline, no download).
    dmg_cache = dmg_home / "Library" / "Caches" / "Caliper"
    (dmg_app_data / "workspace").mkdir(parents=True, exist_ok=True)
    dmg_cache.mkdir(parents=True, exist_ok=True)
    ws_file = dmg_app_data / "workspace" / "saved.blueprint.toml"
    db_file = dmg_app_data / "metrics.duckdb"
    settings_file = dmg_app_data / "widget-agent.json"
    (dmg_cache / "recent.cache").write_bytes(b"dmg-cache")

    ws_bytes = b'caliper_blueprint = 4\n\n[blueprint]\ntitle = "DMG Saved"\n'
    db_bytes = b"DUCKDB-DMG-ACCEPTANCE\x00\x01\x02"
    settings_bytes = b'{"preset": "ollama"}\n'
    ws_file.write_bytes(ws_bytes)
    db_file.write_bytes(db_bytes)
    settings_file.write_bytes(settings_bytes)

    uninst_env = {
        "HOME": str(dmg_home),
        "PATH": CLEAN_PATH,
        "TMPDIR": str(dmg_tmp),
        "SHELL": "/bin/zsh",
        "CALIPER_DATA_DIR": str(dmg_app_data),
    }
    dmg_uninst = _run(
        ["/bin/sh", str(bundled_installer), "--uninstall"],
        env=uninst_env,
        label="bundled Caliper.app/Contents/Resources/install.sh --uninstall",
    )
    _assert(not installed_app.exists(), f"Caliper.app remained after bundled --uninstall: {installed_app}")
    _assert(not cli_link.exists(), f"CLI symlink remained after bundled --uninstall: {cli_link}")
    _assert(not dmg_cache.exists(), f"cache folder remained after bundled --uninstall: {dmg_cache}")
    for removed_name in ("bin", "python", "venv", "wheels", ".uv-cache"):
        _assert(
            not (dmg_app_data / removed_name).exists(),
            f"runtime entry {removed_name} remained in {dmg_app_data} after bundled --uninstall",
        )
    _assert(ws_file.is_file() and ws_file.read_bytes() == ws_bytes, "bundled --uninstall lost workspace file")
    _assert(db_file.is_file() and db_file.read_bytes() == db_bytes, "bundled --uninstall lost database file")
    _assert(settings_file.is_file() and settings_file.read_bytes() == settings_bytes, "bundled --uninstall lost settings")
    _assert(first_launch_json.is_file(), "bundled --uninstall lost first-launch.json")
    for required_msg in (str(dmg_app_data), "metrics.duckdb", "widget-agent.json", "workspace/", "--uninstall --purge"):
        _assert(
            required_msg in dmg_uninst.stdout,
            f"bundled --uninstall output missing {required_msg!r}:\n{dmg_uninst.stdout}",
        )
    post_profile = zprofile.read_text(encoding="utf-8")
    _assert("caliper initialize" not in post_profile, f"profile block remained in {zprofile}:\n{post_profile}")
    _assert(f'export TEST_LOGIN_MARKER="{LOGIN_MARKER_VALUE}"' in post_profile, "lost marker after bundled --uninstall")

    # Purge remaining user data via --uninstall --purge --app-dir.
    _run(
        ["/bin/sh", str(dist_dir / "install.sh"), "--uninstall", "--purge", "--app-dir", str(apps_dir)],
        env=uninst_env,
        label="install.sh --uninstall --purge --app-dir (remove kept disk-image user data)",
    )
    _assert(not dmg_app_data.exists(), f"dmg_app_data remained after --uninstall --purge: {dmg_app_data}")
    dmg_leftovers = sorted(
        str(p.relative_to(dmg_home))
        for p in dmg_home.rglob("*")
        if "caliper" in str(p.relative_to(dmg_home)).lower()
    )
    _assert(not dmg_leftovers, f"Caliper files remained in {dmg_home} after --purge: {dmg_leftovers}")

    # Also verify direct one-step bundled --uninstall --purge without the original download.
    purge_home = dmg_root / "purge-home"
    purge_app_data = purge_home / "Library" / "Application Support" / "Caliper"
    (purge_app_data / "workspace").mkdir(parents=True, exist_ok=True)
    (purge_app_data / "metrics.duckdb").write_bytes(db_bytes)
    (purge_app_data / "workspace" / "saved.blueprint.toml").write_bytes(ws_bytes)
    purge_app = purge_apps_dir / "Caliper.app"
    purge_bundled_sh = purge_app / "Contents" / "Resources" / "install.sh"
    _run(
        ["/bin/sh", str(purge_bundled_sh), "--uninstall", "--purge"],
        env={
            "HOME": str(purge_home),
            "PATH": CLEAN_PATH,
            "TMPDIR": str(dmg_tmp),
            "SHELL": "/bin/zsh",
        },
        label="bundled Caliper.app/Contents/Resources/install.sh --uninstall --purge",
    )
    _assert(not purge_app.exists(), f"purge_app remained after bundled --uninstall --purge: {purge_app}")
    _assert(not purge_app_data.exists(), f"purge_app_data remained after bundled --uninstall --purge: {purge_app_data}")
    _log("Disk-image route verified")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the unattended clean-prefix packaged macOS acceptance check."
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        required=True,
        help="Release directory produced by scripts/package_macos.py.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Scratch directory created fresh for this acceptance run.",
    )
    parser.add_argument(
        "--mnist-data-dir",
        type=Path,
        default=None,
        help="MNIST dataset cache directory (defaults to ~/.cache/caliper/mnist before HOME override).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    outer_home = Path.home().resolve()
    uv_cache_dir = _resolve_uv_cache_dir(outer_home)
    mnist_data_dir = _resolve_mnist_data_dir(args.mnist_data_dir, outer_home)

    try:
        _check_clean_path()
        dist_dir = _validate_dist_dir(args.dist_dir)
        work_dir = _prepare_work_dir(args.work_dir, outer_home)
        if uv_cache_dir is None:
            fallback_uv_cache = work_dir / "uv-cache"
            fallback_uv_cache.mkdir(parents=True, exist_ok=True)
            uv_cache_dir = str(fallback_uv_cache)

        _log("Step 1: Preparing isolated clean environment")
        home_dir = work_dir / "home"
        prefix_dir = work_dir / "prefix"
        tmp_dir = work_dir / "tmp"
        app_data_dir = work_dir / "app-data"
        workspace_dir = work_dir / "workspace"
        login_agents_dir = work_dir / "login-agents"
        for directory in (home_dir, tmp_dir, app_data_dir, workspace_dir, login_agents_dir):
            directory.mkdir(parents=True, exist_ok=True)

        report_path = work_dir / "agent-report.json"
        _write_acp_stub(login_agents_dir / "agy", report_path)
        (home_dir / ".zprofile").write_text(
            f'export PATH="{login_agents_dir}:$PATH"\n'
            f'export TEST_LOGIN_MARKER="{LOGIN_MARKER_VALUE}"\n',
            encoding="utf-8",
        )

        _step_cpp_package_check(dist_dir=dist_dir, work_dir=work_dir)

        app_bundle, _cli_link, venv_python = _step_install_idempotent(
            dist_dir=dist_dir,
            home_dir=home_dir,
            prefix_dir=prefix_dir,
            tmp_dir=tmp_dir,
            login_agents_dir=login_agents_dir,
            uv_cache_dir=uv_cache_dir,
        )
        _step_demo_manager_fixture(
            dist_dir=dist_dir,
            work_dir=work_dir,
            home_dir=home_dir,
            prefix_dir=prefix_dir,
            app_bundle=app_bundle,
            tmp_dir=tmp_dir,
            uv_cache_dir=uv_cache_dir,
        )
        _step_cli_and_setup(
            home_dir=home_dir,
            prefix_dir=prefix_dir,
            tmp_dir=tmp_dir,
            uv_cache_dir=uv_cache_dir,
        )
        _step_mnist_and_finder_app(
            home_dir=home_dir,
            prefix_dir=prefix_dir,
            tmp_dir=tmp_dir,
            app_data_dir=app_data_dir,
            workspace_dir=workspace_dir,
            login_agents_dir=login_agents_dir,
            report_path=report_path,
            app_bundle=app_bundle,
            venv_python=venv_python,
            mnist_data_dir=mnist_data_dir,
        )
        _step_clean_uninstall(
            dist_dir=dist_dir,
            work_dir=work_dir,
            home_dir=home_dir,
            prefix_dir=prefix_dir,
            tmp_dir=tmp_dir,
            login_agents_dir=login_agents_dir,
            uv_cache_dir=uv_cache_dir,
        )
        _step_disk_image_route(
            dist_dir=dist_dir,
            work_dir=work_dir,
            uv_cache_dir=uv_cache_dir,
            mnist_data_dir=mnist_data_dir,
        )
    except AcceptanceError as exc:
        print(f"[acceptance] FAILED: {exc}", file=sys.stderr, flush=True)
        return 1

    _log("ALL PACKAGED INSTALL ACCEPTANCE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
