#!/usr/bin/env python3
"""Package an x64 Windows release directory for Caliper.

Builds or accepts a prebuilt Windows release directory, a Caliper C++ CMake
package prefix, and a win_amd64 Python wheel; bundles the portable desktop
folder with Microsoft Visual C++ runtime DLLs; enforces that neither
vulkan-1.dll, nvcuda.dll, nor any software Vulkan ICD enters any package;
applies and verifies Authenticode signatures with RFC 3161 timestamps via
Windows SDK signtool.exe and Azure Artifact Signing (unless --unsigned is set);
builds Caliper-windows-x64.msix via makeappx.exe with a companion winget
manifest; and writes:

  - Caliper-windows-x64.zip
  - Caliper-windows-x64.msix
  - Caliper-cpp-windows-x64.zip
  - Caliper.winget.yaml
  - caliper-*-win_amd64.whl (unless --skip-wheel is set)
  - SHA256SUMS
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import fnmatch
import hashlib
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import Callable, Iterable
from xml.sax.saxutils import escape as xml_escape

REPO_ROOT = Path(__file__).resolve().parent.parent
VERSIONS_TOML = REPO_ROOT / "registry" / "versions.toml"
LICENSE_SRC = REPO_ROOT / "LICENSE"
NOTICE_SRC = REPO_ROOT / "NOTICE"
DEMOS_JSON_SRC = REPO_ROOT / "src" / "host" / "demos.gen.json"
WEB_DIST_DIR = REPO_ROOT / "web" / "dist"
PACKAGE_WEB_DIR = REPO_ROOT / "python" / "caliper" / "_web"
BUILD_WASM_SCRIPT = REPO_ROOT / "scripts" / "build_wasm.py"

WASM_VIEW_FILES = (
    "caliper-views-loader.js",
    "caliper-views.js",
    "caliper-views.wasm",
)

DESKTOP_ZIP_NAME = "Caliper-windows-x64.zip"
MSIX_NAME = "Caliper-windows-x64.msix"
CPP_ZIP_NAME = "Caliper-cpp-windows-x64.zip"
WINGET_MANIFEST_NAME = "Caliper.winget.yaml"
CHECKSUMS_NAME = "SHA256SUMS"

DEFAULT_TIMESTAMP_URL = "http://timestamp.acs.microsoft.com"
DEFAULT_PUBLISHER = "CN=Sternbild"
DEFAULT_RELEASE_REPO = "sternbild-org/caliper"
MIN_SIGNTOOL_SDK_VERSION = (10, 0, 22621, 755)

VC_REDIST_DLLS = (
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "msvcp140.dll",
)

MICROSOFT_REDIST_PATTERNS = (
    "vcruntime*.dll",
    "msvcp*.dll",
    "concrt*.dll",
    "vccorlib*.dll",
    "vcomp*.dll",
    "ucrtbase*.dll",
    "api-ms-win-*.dll",
)

SIGNABLE_BINARY_SUFFIXES = frozenset({".exe", ".com", ".dll", ".pyd"})

FORBIDDEN_EXACT_NAMES = frozenset(
    {
        "vulkan-1.dll",
        "nvcuda.dll",
        "vulkan_lvp.dll",
        "libvulkan_lvp.dll",
        "vk_swiftshader.dll",
        "swiftshader_icd.dll",
    }
)

FORBIDDEN_PATTERNS = (
    "vulkan_lvp*.dll",
    "libvulkan_lvp*.dll",
    "vk_swiftshader*.dll",
    "lvp_icd*.json",
    "*swiftshader*icd*.json",
)

MSIX_ICON_SPECS = (
    ("StoreLogo.png", 50, 50),
    ("Square44x44Logo.png", 44, 44),
    ("Square150x150Logo.png", 150, 150),
)

BUILD_TARGETS = ("caliper", "caliper-cli", "caliper_cpp", "caliper_embed")
CPP_REQUIRED_FILES = (
    Path("bin/caliper_cpp.dll"),
    Path("lib/caliper_cpp.lib"),
    Path("bin/caliper_embed.dll"),
    Path("lib/caliper_embed.lib"),
    Path("include/caliper-cpp/caliper/caliper.hpp"),
    Path("include/caliper-cpp/caliper/torch.hpp"),
    Path("include/caliper-cpp/caliper/embed.hpp"),
    Path("lib/cmake/Caliper/CaliperConfig.cmake"),
    Path("share/caliper-cpp/LICENSE"),
    Path("share/caliper-cpp/NOTICE"),
)

_SDK_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+)$")


class PackageError(RuntimeError):
    """Raised when a packaging prerequisite, build step, signature, or check fails."""


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    try:
        return subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            check=True,
            text=True,
            capture_output=capture_output,
        )
    except subprocess.CalledProcessError as exc:
        detail = ""
        if exc.stdout:
            detail += f"\n--- stdout ---\n{exc.stdout}"
        if exc.stderr:
            detail += f"\n--- stderr ---\n{exc.stderr}"
        raise PackageError(
            f"command failed with exit code {exc.returncode}: {' '.join(cmd)}{detail}"
        ) from exc
    except OSError as exc:
        raise PackageError(f"failed to execute {cmd[0]}: {exc}") from exc


def _run_with_retry(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    attempts: int = 3,
    delay_seconds: float = 3.0,
    cleanup_fc_tmp_roots: list[Path] | None = None,
) -> None:
    last_err: PackageError | None = None
    for attempt in range(1, attempts + 1):
        try:
            _run(cmd, cwd=cwd, env=env)
            return
        except PackageError as exc:
            last_err = exc
            if attempt >= attempts:
                break
            if cleanup_fc_tmp_roots:
                for root in cleanup_fc_tmp_roots:
                    for fc_tmp in root.glob("**/CMakeFiles/fc-tmp"):
                        shutil.rmtree(fc_tmp, ignore_errors=True)
            print(
                f"package_windows: attempt {attempt}/{attempts} failed ({exc}); "
                f"retrying in {delay_seconds:.1f}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay_seconds)
    assert last_err is not None
    raise last_err


def read_product_version(versions_toml: Path = VERSIONS_TOML) -> str:
    """Read the semantic product version from registry/versions.toml."""
    if not versions_toml.is_file():
        raise PackageError(f"missing version registry: {versions_toml}")
    data = tomllib.loads(versions_toml.read_text(encoding="utf-8"))
    version = data.get("entries", {}).get("product", {}).get("value")
    if not isinstance(version, str) or not version.strip():
        raise PackageError(f"missing entries.product.value in {versions_toml}")
    return version.strip()


def normalize_msix_version(version: str) -> str:
    """Convert a 2-, 3-, or 4-part numeric version string into a 4-part MSIX version."""
    core = version.split("-", 1)[0].split("+", 1)[0].strip()
    parts = core.split(".")
    if not parts or len(parts) > 4:
        raise PackageError(f"invalid version for MSIX manifest: {version!r}")
    nums: list[int] = []
    for part in parts:
        if not part.isdigit():
            raise PackageError(f"non-numeric version segment in {version!r}")
        value = int(part)
        if value < 0 or value > 65535:
            raise PackageError(f"MSIX version segment out of range (0..65535): {version!r}")
        nums.append(value)
    while len(nums) < 4:
        nums.append(0)
    return ".".join(str(n) for n in nums)


def sha256_file(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256sums(out_dir: Path, filenames: list[str]) -> Path:
    """Write a lowercase SHA256SUMS manifest for the named files in out_dir."""
    lines: list[str] = []
    for name in filenames:
        target = out_dir / name
        if not target.is_file():
            raise PackageError(f"cannot checksum missing release file: {target}")
        lines.append(f"{sha256_file(target)}  {name}\n")
    sums_path = out_dir / CHECKSUMS_NAME
    with sums_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(lines))
    return sums_path


def wasm_views_present(web_dir: Path = PACKAGE_WEB_DIR) -> bool:
    """Return True when all WebAssembly view assets exist and are non-empty."""
    for name in WASM_VIEW_FILES:
        path = web_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            return False
    return True


def _ensure_wasm_views(skip_wasm: bool) -> None:
    if wasm_views_present():
        return
    if skip_wasm:
        print(
            "package_windows: WebAssembly views missing in python/caliper/_web; "
            "continuing because --skip-wasm was set",
            file=sys.stderr,
        )
        return
    if not BUILD_WASM_SCRIPT.is_file():
        raise PackageError(f"missing WASM build helper: {BUILD_WASM_SCRIPT}")
    _run([sys.executable, str(BUILD_WASM_SCRIPT)], cwd=REPO_ROOT)
    if not wasm_views_present():
        raise PackageError(
            f"WebAssembly build finished without populating {PACKAGE_WEB_DIR}"
        )


def is_forbidden_runtime_file(name_or_path: str | Path) -> bool:
    """Return True when a filename is a forbidden Vulkan loader, CUDA driver, or software ICD."""
    base = Path(str(name_or_path).replace("\\", "/")).name.lower()
    if base in FORBIDDEN_EXACT_NAMES:
        return True
    return any(fnmatch.fnmatch(base, pattern) for pattern in FORBIDDEN_PATTERNS)


def check_tree_for_forbidden_files(root: Path, label: str | None = None) -> None:
    """Fail immediately if a staged directory contains vulkan-1.dll, nvcuda.dll, or a software ICD."""
    offenders: list[str] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and is_forbidden_runtime_file(path.name):
            offenders.append(path.relative_to(root).as_posix())
    if offenders:
        where = label or str(root)
        raise PackageError(
            f"forbidden driver or software ICD file(s) found in {where}: {', '.join(offenders)}"
        )


def check_archive_for_forbidden_files(archive_path: Path) -> None:
    """Fail immediately if a .zip, .msix, or .whl archive contains any forbidden driver or ICD."""
    if not archive_path.is_file():
        raise PackageError(f"cannot inspect missing archive: {archive_path}")
    offenders: list[str] = []
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if not info.is_dir() and is_forbidden_runtime_file(info.filename):
                    offenders.append(info.filename)
    except zipfile.BadZipFile as exc:
        raise PackageError(f"corrupt archive {archive_path}: {exc}") from exc
    if offenders:
        raise PackageError(
            f"forbidden driver or software ICD file(s) found in {archive_path.name}: "
            f"{', '.join(sorted(offenders))}"
        )


def validate_wheel_contents(wheel_path: Path) -> None:
    """Verify the win_amd64 wheel contains both _netio and _producer native extensions."""
    check_archive_for_forbidden_files(wheel_path)
    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = [info.filename for info in zf.infolist() if not info.is_dir()]
    has_netio = any(fnmatch.fnmatch(n, "caliper/_netio*.pyd") for n in names)
    has_producer = any(fnmatch.fnmatch(n, "caliper/_producer*.pyd") for n in names)
    missing: list[str] = []
    if not has_netio:
        missing.append("caliper/_netio*.pyd")
    if not has_producer:
        missing.append("caliper/_producer*.pyd")
    if missing:
        raise PackageError(
            f"win_amd64 wheel {wheel_path.name} is missing required native extension(s): "
            f"{', '.join(missing)}"
        )


def is_microsoft_redist_binary(path: Path) -> bool:
    """Return True for Microsoft Visual C++ Redistributable runtime DLLs that must not be re-signed."""
    base = path.name.lower()
    return any(fnmatch.fnmatch(base, pattern) for pattern in MICROSOFT_REDIST_PATTERNS)


def collect_signable_binaries(root: Path) -> list[Path]:
    """Return sorted first-party PE binaries (.exe, .com, .dll, .pyd) under root, excluding VC++ redists."""
    targets: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SIGNABLE_BINARY_SUFFIXES:
            continue
        if is_microsoft_redist_binary(path):
            continue
        targets.append(path)
    return targets


class _VSFixedFileInfo(ctypes.Structure):
    _fields_ = [
        ("dwSignature", ctypes.c_uint32),
        ("dwStrucVersion", ctypes.c_uint32),
        ("dwFileVersionMS", ctypes.c_uint32),
        ("dwFileVersionLS", ctypes.c_uint32),
        ("dwProductVersionMS", ctypes.c_uint32),
        ("dwProductVersionLS", ctypes.c_uint32),
        ("dwFileFlagsMask", ctypes.c_uint32),
        ("dwFileFlags", ctypes.c_uint32),
        ("dwFileOS", ctypes.c_uint32),
        ("dwFileType", ctypes.c_uint32),
        ("dwFileSubtype", ctypes.c_uint32),
        ("dwFileDateMS", ctypes.c_uint32),
        ("dwFileDateLS", ctypes.c_uint32),
    ]


def read_pe_file_version(tool_path: Path) -> tuple[int, int, int, int] | None:
    """Read the 4-part PE VS_FIXEDFILEINFO file version via Windows version.dll."""
    if platform.system() != "Windows" or not hasattr(ctypes, "WinDLL"):
        return None
    try:
        version_dll = ctypes.WinDLL("version.dll")
        get_size = version_dll.GetFileVersionInfoSizeW
        get_size.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)]
        get_size.restype = ctypes.c_uint32

        get_info = version_dll.GetFileVersionInfoW
        get_info.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
        get_info.restype = ctypes.c_int

        ver_query = version_dll.VerQueryValueW
        ver_query.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint),
        ]
        ver_query.restype = ctypes.c_int

        path_str = str(tool_path)
        handle = ctypes.c_uint32(0)
        size = get_size(path_str, ctypes.byref(handle))
        if size == 0:
            return None
        buf = ctypes.create_string_buffer(size)
        if not get_info(path_str, 0, size, buf):
            return None
        lp_buffer = ctypes.c_void_p()
        buf_len = ctypes.c_uint(0)
        if not ver_query(buf, "\\", ctypes.byref(lp_buffer), ctypes.byref(buf_len)):
            return None
        if not lp_buffer.value or buf_len.value < ctypes.sizeof(_VSFixedFileInfo):
            return None
        info = _VSFixedFileInfo.from_address(lp_buffer.value)
        if info.dwSignature != 0xFEEF04BD:
            return None
        return (
            (info.dwFileVersionMS >> 16) & 0xFFFF,
            info.dwFileVersionMS & 0xFFFF,
            (info.dwFileVersionLS >> 16) & 0xFFFF,
            info.dwFileVersionLS & 0xFFFF,
        )
    except OSError:
        return None


def parse_sdk_version_from_path(tool_path: Path) -> tuple[int, int, int, int] | None:
    """Extract a 4-part Windows SDK version tuple from path segments when present."""
    for part in reversed(tool_path.parts):
        match = _SDK_VERSION_RE.match(part)
        if match:
            return tuple(int(g) for g in match.groups())  # type: ignore[return-value]
    return None


def resolve_sdk_tool_version(tool_path: Path) -> tuple[int, int, int, int] | None:
    """Return the PE file version when available, falling back to SDK path segments."""
    pe_version = read_pe_file_version(tool_path)
    if pe_version is not None:
        return pe_version
    return parse_sdk_version_from_path(tool_path)


def find_windows_sdk_tool(
    tool_name: str,
    *,
    override: Path | None = None,
    min_version: tuple[int, int, int, int] | None = None,
    env: dict[str, str] | None = None,
    kits_roots: Iterable[Path] | None = None,
) -> Path:
    """Locate an x64 Windows SDK tool (signtool.exe or makeappx.exe)."""
    if override is not None:
        resolved = override.resolve()
        if not resolved.is_file():
            raise PackageError(f"specified {tool_name} does not exist: {override}")
        version = resolve_sdk_tool_version(resolved)
        if min_version is not None and version is not None and version < min_version:
            raise PackageError(
                f"{tool_name} version {'.'.join(map(str, version))} at {resolved} is older than "
                f"minimum required {'.'.join(map(str, min_version))}"
            )
        return resolved

    env_map = os.environ if env is None else env
    candidates: list[tuple[tuple[int, int, int, int] | None, Path]] = []
    seen: set[Path] = set()

    def _add_candidate(cand: Path, fallback_ver: tuple[int, int, int, int] | None = None) -> None:
        resolved_cand = cand.resolve()
        if resolved_cand in seen:
            return
        seen.add(resolved_cand)
        ver = resolve_sdk_tool_version(cand)
        if ver is None:
            ver = fallback_ver
        candidates.append((ver, cand))

    ver_bin = env_map.get("WindowsSdkVerBinPath", "").strip()
    if ver_bin:
        cand = Path(ver_bin) / "x64" / tool_name
        if cand.is_file():
            _add_candidate(cand)

    sdk_dir = env_map.get("WindowsSdkDir", "").strip()
    roots: list[Path] = []
    if sdk_dir:
        roots.append(Path(sdk_dir) / "bin")
    if kits_roots is not None:
        roots.extend(Path(r) for r in kits_roots)
    else:
        roots.extend(
            [
                Path(r"C:\Program Files (x86)\Windows Kits\10\bin"),
                Path(r"C:\Program Files\Windows Kits\10\bin"),
            ]
        )

    for bin_root in roots:
        if not bin_root.is_dir():
            continue
        for child in bin_root.iterdir():
            if not child.is_dir():
                continue
            dir_ver = parse_sdk_version_from_path(child)
            if dir_ver is None:
                continue
            cand = child / "x64" / tool_name
            if cand.is_file():
                _add_candidate(cand, fallback_ver=dir_ver)

    candidates.sort(
        key=lambda item: (item[0] is not None, item[0] or (0, 0, 0, 0)),
        reverse=True,
    )
    for ver, cand in candidates:
        if min_version is not None and ver is not None and ver < min_version:
            continue
        return cand

    search_path = env_map.get("PATH") if env is None else env_map.get("PATH", "")
    on_path = shutil.which(tool_name, path=search_path) if search_path else None
    if on_path:
        cand = Path(on_path)
        ver = resolve_sdk_tool_version(cand)
        if min_version is not None and ver is not None and ver < min_version:
            raise PackageError(
                f"{tool_name} on PATH ({cand}) is version {'.'.join(map(str, ver))}, "
                f"older than minimum {'.'.join(map(str, min_version))}"
            )
        return cand

    req = (
        f" (>= {'.'.join(map(str, min_version))})"
        if min_version is not None
        else ""
    )
    raise PackageError(f"required x64 Windows SDK tool not found: {tool_name}{req}")


def _version_sort_key(path: Path) -> tuple[int, ...]:
    nums = [int(m) for m in re.findall(r"\d+", path.name)]
    return tuple(nums)


def find_vc_redist_dir(
    *,
    override: Path | None = None,
    env: dict[str, str] | None = None,
    vs_roots: Iterable[Path] | None = None,
) -> Path:
    """Locate the x64 Microsoft Visual C++ Redistributable CRT DLL folder."""

    def _has_all_dlls(directory: Path) -> bool:
        if not directory.is_dir():
            return False
        existing = {p.name.lower() for p in directory.iterdir() if p.is_file()}
        return all(dll in existing for dll in VC_REDIST_DLLS)

    def _search_under_redist_root(root: Path) -> Path | None:
        if _has_all_dlls(root):
            return root
        x64_dir = root / "x64"
        if x64_dir.is_dir():
            crt_dirs = sorted(
                (p for p in x64_dir.glob("Microsoft.VC*.CRT") if p.is_dir()),
                key=_version_sort_key,
                reverse=True,
            )
            for crt_dir in crt_dirs:
                if _has_all_dlls(crt_dir):
                    return crt_dir
        return None

    if override is not None:
        found = _search_under_redist_root(override)
        if found is not None:
            return found
        raise PackageError(
            f"--vc-redist-dir does not contain {', '.join(VC_REDIST_DLLS)}: {override}"
        )

    env_map = os.environ if env is None else env
    vc_tools_redist = env_map.get("VCToolsRedistDir", "").strip()
    if vc_tools_redist:
        found = _search_under_redist_root(Path(vc_tools_redist))
        if found is not None:
            return found

    vc_install = env_map.get("VCINSTALLDIR", "").strip()
    if vc_install:
        msvc_base = Path(vc_install) / "Redist" / "MSVC"
        if msvc_base.is_dir():
            for ver_dir in sorted(
                (p for p in msvc_base.iterdir() if p.is_dir()),
                key=_version_sort_key,
                reverse=True,
            ):
                found = _search_under_redist_root(ver_dir)
                if found is not None:
                    return found

    roots = (
        list(vs_roots)
        if vs_roots is not None
        else [
            Path(r"C:\Program Files\Microsoft Visual Studio"),
            Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
        ]
    )
    for vs_root in roots:
        if not vs_root.is_dir():
            continue
        candidates = sorted(
            vs_root.glob("*/*/VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT"),
            key=lambda p: (_version_sort_key(p.parent.parent), _version_sort_key(p)),
            reverse=True,
        )
        for cand in candidates:
            if _has_all_dlls(cand):
                return cand

    raise PackageError(
        "could not locate Microsoft Visual C++ Redistributable x64 CRT DLLs "
        f"({', '.join(VC_REDIST_DLLS)}); run from an MSVC Developer Command Prompt "
        "or pass --vc-redist-dir"
    )


def build_signtool_sign_cmd(
    signtool: Path,
    target: Path,
    *,
    dlib: Path,
    dmdf: Path,
    timestamp_url: str = DEFAULT_TIMESTAMP_URL,
) -> list[str]:
    """Build the Azure Artifact Signing signtool.exe sign command."""
    return [
        str(signtool),
        "sign",
        "/v",
        "/fd",
        "SHA256",
        "/tr",
        timestamp_url,
        "/td",
        "SHA256",
        "/dlib",
        str(dlib),
        "/dmdf",
        str(dmdf),
        str(target),
    ]


def build_signtool_verify_cmd(signtool: Path, target: Path) -> list[str]:
    """Build the Authenticode verification signtool.exe command."""
    return [
        str(signtool),
        "verify",
        "/pa",
        "/v",
        str(target),
    ]


def verify_signtool_output(target: Path, output: str) -> None:
    """Fail if signtool verify /pa /v output lacks an RFC 3161 timestamp confirmation."""
    lower = output.lower()
    if "not timestamped" in lower or "the signature is timestamped:" not in lower:
        raise PackageError(
            f"Authenticode verification for {target} reported no RFC 3161 timestamp:\n{output}"
        )


def sign_and_verify_file(
    target: Path,
    *,
    signtool: Path,
    dlib: Path,
    dmdf: Path,
    timestamp_url: str = DEFAULT_TIMESTAMP_URL,
    runner: Callable[..., subprocess.CompletedProcess[str]] = _run,
) -> None:
    """Sign one first-party file with Azure Artifact Signing and verify chain + RFC 3161 timestamp."""
    if is_microsoft_redist_binary(target):
        raise PackageError(f"refusing to re-sign Microsoft VC++ runtime DLL: {target}")
    sign_cmd = build_signtool_sign_cmd(
        signtool,
        target,
        dlib=dlib,
        dmdf=dmdf,
        timestamp_url=timestamp_url,
    )
    runner(sign_cmd)
    verify_cmd = build_signtool_verify_cmd(signtool, target)
    proc = runner(verify_cmd, capture_output=True)
    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    verify_signtool_output(target, combined)


def _write_solid_png(dest: Path, width: int, height: int, rgba: tuple[int, int, int, int] = (24, 28, 36, 255)) -> None:
    """Write a minimal valid RGBA PNG of exact dimensions using only the standard library."""

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    row = bytes([0]) + bytes(rgba) * width
    raw = row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(png)


def _find_icon_png(desktop_stage: Path, build_dir: Path | None) -> Path | None:
    icons_dir = desktop_stage / "bin" / "assets" / "icons"
    if icons_dir.is_dir():
        preferred = icons_dir / "caliper-icon-minerals-256.png"
        if preferred.is_file():
            return preferred
        pngs = sorted(icons_dir.glob("*.png"))
        if pngs:
            return pngs[0]
    if build_dir is not None and build_dir.is_dir():
        for cand in sorted(build_dir.glob("_deps/sternbild_tokens-src/**/caliper-icon-minerals-256.png")):
            if cand.is_file():
                return cand
    return None


def _read_png_dimensions(path: Path) -> tuple[int, int]:
    """Read (width, height) from a PNG file's 24-byte signature and IHDR header."""
    with path.open("rb") as fh:
        header = fh.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise PackageError(f"invalid PNG file for MSIX icon: {path}")
    width, height = struct.unpack(">II", header[16:24])
    if width == 0 or height == 0:
        raise PackageError(f"invalid zero PNG dimensions in MSIX icon: {path}")
    return width, height


def generate_msix_icons(assets_dir: Path, source_icon: Path | None) -> list[Path]:
    """Populate MSIX visual asset PNGs at exact required sizes."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    pil_image = None
    try:
        from PIL import Image  # type: ignore[import-not-found]

        pil_image = Image
    except ImportError:
        pil_image = None

    has_source = source_icon is not None and source_icon.is_file()
    src_dims: tuple[int, int] | None = None
    if has_source and pil_image is None:
        assert source_icon is not None
        src_dims = _read_png_dimensions(source_icon)

    for filename, width, height in MSIX_ICON_SPECS:
        dest = assets_dir / filename
        if has_source and pil_image is not None:
            assert source_icon is not None
            with pil_image.open(source_icon) as img:
                resized = img.convert("RGBA").resize(
                    (width, height),
                    pil_image.Resampling.LANCZOS,
                )
                resized.save(dest, format="PNG")
        elif has_source:
            assert source_icon is not None
            assert src_dims is not None
            if src_dims != (width, height):
                raise PackageError(
                    f"Pillow is required to resize MSIX icon {source_icon.name} "
                    f"({src_dims[0]}x{src_dims[1]}) to {filename} ({width}x{height}); "
                    "install Pillow"
                )
            shutil.copy2(source_icon, dest)
        else:
            _write_solid_png(dest, width, height)
        generated.append(dest)
    return generated


def render_appx_manifest(
    *,
    version: str,
    publisher: str = DEFAULT_PUBLISHER,
) -> str:
    """Render a schema-valid x64 MSIX AppxManifest.xml for Caliper."""
    msix_version = normalize_msix_version(version)
    pub_escaped = xml_escape(publisher, {'"': "&quot;"})
    manifest = f"""<?xml version="1.0" encoding="utf-8"?>
<Package
  xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10"
  xmlns:uap="http://schemas.microsoft.com/appx/manifest/uap/windows10"
  xmlns:uap5="http://schemas.microsoft.com/appx/manifest/uap/windows10/5"
  xmlns:rescap="http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities"
  IgnorableNamespaces="uap uap5 rescap">
  <Identity
    Name="Sternbild.Caliper"
    Publisher="{pub_escaped}"
    Version="{msix_version}"
    ProcessorArchitecture="x64" />
  <Properties>
    <DisplayName>Caliper</DisplayName>
    <PublisherDisplayName>Sternbild</PublisherDisplayName>
    <Logo>Assets\\StoreLogo.png</Logo>
  </Properties>
  <Dependencies>
    <TargetDeviceFamily Name="Windows.Desktop" MinVersion="10.0.19041.0" MaxVersionTested="10.0.26100.0" />
  </Dependencies>
  <Resources>
    <Resource Language="en-us" />
  </Resources>
  <Applications>
    <Application
      Id="Caliper"
      Executable="bin\\caliper.exe"
      EntryPoint="Windows.FullTrustApplication">
      <uap:VisualElements
        DisplayName="Caliper"
        Description="Caliper tensor and model inspection workstation"
        BackgroundColor="transparent"
        Square150x150Logo="Assets\\Square150x150Logo.png"
        Square44x44Logo="Assets\\Square44x44Logo.png" />
      <Extensions>
        <uap5:Extension
          Category="windows.appExecutionAlias"
          Executable="bin\\caliper.exe"
          EntryPoint="Windows.FullTrustApplication">
          <uap5:AppExecutionAlias>
            <uap5:ExecutionAlias Alias="caliper.exe" />
          </uap5:AppExecutionAlias>
        </uap5:Extension>
        <uap:Extension Category="windows.fileTypeAssociation">
          <uap:FileTypeAssociation Name="mcap">
            <uap:DisplayName>MCAP Recording</uap:DisplayName>
            <uap:SupportedFileTypes>
              <uap:FileType>.mcap</uap:FileType>
            </uap:SupportedFileTypes>
          </uap:FileTypeAssociation>
        </uap:Extension>
      </Extensions>
    </Application>
  </Applications>
  <Capabilities>
    <rescap:Capability Name="runFullTrust" />
  </Capabilities>
</Package>
"""
    # Validate well-formedness immediately before writing.
    ET.fromstring(manifest)
    return manifest


def render_winget_manifest(
    *,
    version: str,
    msix_sha256: str,
    release_repo: str = DEFAULT_RELEASE_REPO,
) -> str:
    """Render a singleton winget manifest (schema 1.6.0) for Caliper-windows-x64.msix."""
    sha_upper = msix_sha256.upper()
    url = f"https://github.com/{release_repo}/releases/download/v{version}/{MSIX_NAME}"
    return (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.singleton.1.6.0.schema.json\n"
        "PackageIdentifier: Sternbild.Caliper\n"
        f"PackageVersion: {version}\n"
        "PackageLocale: en-US\n"
        "Publisher: Sternbild\n"
        "PackageName: Caliper\n"
        "License: Apache-2.0\n"
        "ShortDescription: Tensor and model inspection workstation\n"
        "InstallerType: msix\n"
        "Installers:\n"
        "  - Architecture: x64\n"
        f"    InstallerUrl: {url}\n"
        f"    InstallerSha256: {sha_upper}\n"
        "ManifestType: singleton\n"
        "ManifestVersion: 1.6.0\n"
    )


def pack_zip_from_dir(source_dir: Path, zip_path: Path) -> Path:
    """Create a deterministic ZIP archive containing all files relative to source_dir."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    files = sorted(p for p in source_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files:
            arcname = file_path.relative_to(source_dir).as_posix()
            zf.write(file_path, arcname=arcname)
    return zip_path


def _find_binary_in_build(build_dir: Path, candidates: tuple[Path, ...]) -> Path | None:
    for rel in candidates:
        cand = build_dir / rel
        if cand.is_file():
            return cand
    return None


def stage_desktop_bundle(
    build_dir: Path,
    stage_dir: Path,
    *,
    vc_redist_dir: Path,
    license_src: Path = LICENSE_SRC,
    notice_src: Path = NOTICE_SRC,
    demos_json_src: Path = DEMOS_JSON_SRC,
    web_dist_dir: Path = WEB_DIST_DIR,
    package_web_dir: Path = PACKAGE_WEB_DIR,
) -> Path:
    """Stage the portable Windows desktop layout under stage_dir."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    bin_dir = stage_dir / "bin"
    share_dir = stage_dir / "share" / "caliper"
    bin_dir.mkdir(parents=True, exist_ok=True)
    share_dir.mkdir(parents=True, exist_ok=True)

    caliper_exe = _find_binary_in_build(
        build_dir,
        (Path("caliper.exe"), Path("Release/caliper.exe"), Path("bin/caliper.exe")),
    )
    if caliper_exe is None:
        raise PackageError(f"built caliper.exe not found under {build_dir}")
    shutil.copy2(caliper_exe, bin_dir / "caliper.exe")

    caliper_com = _find_binary_in_build(
        build_dir,
        (Path("caliper.com"), Path("Release/caliper.com"), Path("bin/caliper.com")),
    )
    if caliper_com is None:
        raise PackageError(f"built caliper.com not found under {build_dir}")
    shutil.copy2(caliper_com, bin_dir / "caliper.com")

    caliper_mcp = _find_binary_in_build(
        build_dir,
        (
            Path("caliper-mcp.exe"),
            Path("Release/caliper-mcp.exe"),
            Path("bin/caliper-mcp.exe"),
            Path("src/builder/mcp/caliper-mcp.exe"),
            Path("src/builder/mcp/Release/caliper-mcp.exe"),
        ),
    )
    if caliper_mcp is not None:
        shutil.copy2(caliper_mcp, bin_dir / "caliper-mcp.exe")

    # Copy assets/ (fonts/, icons/) emitted beside caliper.exe.
    exe_assets = caliper_exe.parent / "assets"
    if exe_assets.is_dir():
        shutil.copytree(exe_assets, bin_dir / "assets", dirs_exist_ok=True)

    # Copy built browser view assets into bin/web/ when web/dist exists (plus WASM views if built).
    if web_dist_dir.is_dir():
        shutil.copytree(
            web_dist_dir,
            bin_dir / "web",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".DS_Store"),
        )
        if package_web_dir.is_dir():
            for wasm_name in WASM_VIEW_FILES:
                wasm_src = package_web_dir / wasm_name
                if wasm_src.is_file():
                    shutil.copy2(wasm_src, bin_dir / "web" / wasm_name)

    # Copy built example instruments when present.
    instruments_src = build_dir / "instruments"
    if not instruments_src.is_dir():
        instruments_src = caliper_exe.parent / "instruments"
    if instruments_src.is_dir():
        shutil.copytree(
            instruments_src,
            bin_dir / "instruments",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("*.pdb", "*.ilk", "*.exp", "*.lib", ".DS_Store"),
        )

    # Copy legal notices and demo catalog into share/caliper/.
    for required_doc in (license_src, notice_src):
        if not required_doc.is_file():
            raise PackageError(f"missing required documentation file: {required_doc}")
    shutil.copy2(license_src, share_dir / "LICENSE")
    shutil.copy2(notice_src, share_dir / "NOTICE")
    if demos_json_src.is_file():
        shutil.copy2(demos_json_src, share_dir / "demos.json")

    # Bundle Microsoft Visual C++ Redistributable runtime DLLs beside caliper.exe.
    redist_lookup = {p.name.lower(): p for p in vc_redist_dir.iterdir() if p.is_file()}
    for dll_name in VC_REDIST_DLLS:
        src_dll = redist_lookup.get(dll_name)
        if src_dll is None:
            raise PackageError(f"missing {dll_name} in VC++ redist directory: {vc_redist_dir}")
        shutil.copy2(src_dll, bin_dir / dll_name)

    check_tree_for_forbidden_files(stage_dir, label="desktop stage")
    return stage_dir


def stage_cpp_package(
    work_dir: Path,
    *,
    build_dir: Path | None = None,
    cpp_prefix: Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = _run,
) -> Path:
    """Stage the Caliper C++ SDK package (--component cpp) into <work_dir>/cpp-stage."""
    staged_cpp = work_dir / "cpp-stage"
    if staged_cpp.exists():
        shutil.rmtree(staged_cpp)
    staged_cpp.mkdir(parents=True, exist_ok=True)

    if cpp_prefix is not None:
        shutil.copytree(cpp_prefix, staged_cpp, dirs_exist_ok=True)
    else:
        if build_dir is None:
            raise PackageError("stage_cpp_package requires either build_dir or cpp_prefix")
        cmake = shutil.which("cmake")
        if cmake is None:
            raise PackageError("required tool not found on PATH: cmake")
        runner(
            [
                cmake,
                "--install",
                str(build_dir),
                "--config",
                "Release",
                "--prefix",
                str(staged_cpp),
                "--component",
                "cpp",
            ],
            cwd=REPO_ROOT,
        )

    for rel in CPP_REQUIRED_FILES:
        if not (staged_cpp / rel).is_file():
            raise PackageError(f"staged C++ package lacks required file: {rel}")
    check_tree_for_forbidden_files(staged_cpp, label="C++ SDK stage")
    return staged_cpp


def stage_msix_layout(
    desktop_stage: Path,
    msix_stage: Path,
    *,
    version: str,
    publisher: str = DEFAULT_PUBLISHER,
    build_dir: Path | None = None,
) -> Path:
    """Stage the MSIX directory layout with AppxManifest.xml, Assets/*.png, bin/, and share/."""
    if msix_stage.exists():
        shutil.rmtree(msix_stage)
    shutil.copytree(desktop_stage, msix_stage)

    source_icon = _find_icon_png(desktop_stage, build_dir)
    generate_msix_icons(msix_stage / "Assets", source_icon)

    manifest_xml = render_appx_manifest(version=version, publisher=publisher)
    with (msix_stage / "AppxManifest.xml").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(manifest_xml)

    check_tree_for_forbidden_files(msix_stage, label="MSIX stage")
    return msix_stage


def pack_msix(
    msix_stage: Path,
    out_msix: Path,
    *,
    makeappx: Path,
    runner: Callable[..., subprocess.CompletedProcess[str]] = _run,
) -> Path:
    """Pack an MSIX directory layout using Windows SDK makeappx.exe."""
    out_msix.parent.mkdir(parents=True, exist_ok=True)
    if out_msix.exists():
        out_msix.unlink()
    runner(
        [
            str(makeappx),
            "pack",
            "/d",
            str(msix_stage),
            "/p",
            str(out_msix),
            "/o",
        ]
    )
    if not out_msix.is_file():
        raise PackageError(f"makeappx did not produce {out_msix}")
    return out_msix


def _pep427_record_digest(data: bytes) -> str:
    b64 = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"sha256={b64}"


def update_wheel_record(unpacked_dir: Path) -> Path:
    """Regenerate the PEP 427 RECORD file inside an unpacked wheel directory."""
    records = sorted(unpacked_dir.glob("*.dist-info/RECORD"))
    if len(records) != 1:
        raise PackageError(
            f"expected exactly one *.dist-info/RECORD in wheel, found {len(records)}"
        )
    record_path = records[0]
    record_rel = record_path.relative_to(unpacked_dir).as_posix()

    lines: list[str] = []
    for path in sorted(p for p in unpacked_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(unpacked_dir).as_posix()
        if rel == record_rel:
            continue
        data = path.read_bytes()
        lines.append(f"{rel},{_pep427_record_digest(data)},{len(data)}\n")
    lines.append(f"{record_rel},,\n")
    with record_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(lines))
    return record_path


def sign_and_repack_wheel(
    wheel_path: Path,
    out_wheel: Path,
    work_dir: Path,
    *,
    signtool: Path,
    dlib: Path,
    dmdf: Path,
    timestamp_url: str = DEFAULT_TIMESTAMP_URL,
    runner: Callable[..., subprocess.CompletedProcess[str]] = _run,
) -> list[Path]:
    """Unpack a wheel, sign and verify first-party PE binaries inside, update RECORD, and repack."""
    check_archive_for_forbidden_files(wheel_path)
    unpack_dir = work_dir / "wheel-sign"
    if unpack_dir.exists():
        shutil.rmtree(unpack_dir)
    unpack_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(wheel_path, "r") as zf:
        zf.extractall(unpack_dir)

    check_tree_for_forbidden_files(unpack_dir, label=f"unpacked wheel {wheel_path.name}")
    sign_targets = collect_signable_binaries(unpack_dir)
    for binary in sign_targets:
        sign_and_verify_file(
            binary,
            signtool=signtool,
            dlib=dlib,
            dmdf=dmdf,
            timestamp_url=timestamp_url,
            runner=runner,
        )

    update_wheel_record(unpack_dir)
    pack_zip_from_dir(unpack_dir, out_wheel)
    check_archive_for_forbidden_files(out_wheel)
    return sign_targets


def _build_cmake_release(
    work_dir: Path,
    *,
    wgsl_library: Path | None = None,
) -> Path:
    cmake = shutil.which("cmake")
    if cmake is None:
        raise PackageError("required tool not found on PATH: cmake")
    build_dir = work_dir / "cmake-package"
    configure_cmd = [
        cmake,
        "-S",
        str(REPO_ROOT),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCALIPER_PACKAGE_BUILD=ON",
        "-DCALIPER_WITH_VULKAN=ON",
        "-DCALIPER_WITH_TORCH=OFF",
        "-DUSE_CUDA=OFF",
        "-DBUILD_TESTS=OFF",
        "-DCMAKE_DISABLE_PRECOMPILE_HEADERS=ON",
    ]
    if wgsl_library is not None:
        configure_cmd.append(f"-DCALIPER_WGSL_LIBRARY={wgsl_library.resolve().as_posix()}")
    else:
        configure_cmd.append("-DCALIPER_WGSL_FROM_SOURCE=ON")

    if not (build_dir / "CMakeCache.txt").is_file() and shutil.which("ninja"):
        configure_cmd.extend(["-G", "Ninja"])

    _run_with_retry(
        configure_cmd,
        cwd=REPO_ROOT,
        cleanup_fc_tmp_roots=[build_dir],
    )
    _run(
        [cmake, "--build", str(build_dir), "--target", *BUILD_TARGETS, "--parallel"],
        cwd=REPO_ROOT,
    )
    return build_dir


def _build_wheel(
    work_dir: Path,
    python_version: str,
    *,
    build_dir: Path | None = None,
    wgsl_library: Path | None = None,
) -> Path:
    uv = shutil.which("uv")
    if uv is None:
        raise PackageError("required tool not found on PATH: uv")
    wheels_dir = work_dir / "wheels"
    wheels_dir.mkdir(parents=True, exist_ok=True)
    for stale in wheels_dir.glob("caliper-*.whl"):
        stale.unlink()

    wheel_cmd = [
        uv,
        "build",
        "--wheel",
        "--python",
        python_version,
        "--out-dir",
        str(wheels_dir),
    ]
    if wgsl_library is not None:
        wheel_cmd.extend(
            [
                "--config-setting",
                f"cmake.define.CALIPER_WGSL_LIBRARY={wgsl_library.resolve().as_posix()}",
            ]
        )
    if build_dir is not None:
        deps_dir = build_dir / "_deps"
        for dep_name in ("tomlplusplus", "nlohmann_json", "sternbild_tokens", "luau", "vulkan-headers", "volk"):
            dep_src = deps_dir / f"{dep_name}-src"
            if dep_src.is_dir():
                cm_key = dep_name.upper()
                wheel_cmd.extend(
                    [
                        "--config-setting",
                        f"cmake.define.FETCHCONTENT_SOURCE_DIR_{cm_key}={dep_src.as_posix()}",
                    ]
                )
    wheel_cmd.append(str(REPO_ROOT))

    _run_with_retry(
        wheel_cmd,
        cwd=REPO_ROOT,
        cleanup_fc_tmp_roots=[REPO_ROOT / "build"],
    )
    return _resolve_wheel_from_dir(wheels_dir)


def _resolve_wheel_from_dir(wheel_dir: Path) -> Path:
    if not wheel_dir.is_dir():
        raise PackageError(f"--wheel-dir does not exist: {wheel_dir}")
    wheels = sorted(wheel_dir.glob("caliper-*.whl"))
    if len(wheels) != 1:
        raise PackageError(
            f"expected exactly one caliper-*.whl in {wheel_dir}, found {len(wheels)}"
        )
    wheel = wheels[0]
    if "win_amd64" not in wheel.name:
        raise PackageError(f"wheel does not carry win_amd64 tag: {wheel.name}")
    return wheel


def package_release(
    *,
    out_dir: Path,
    build_dir: Path | None = None,
    skip_build: bool = False,
    wheel: Path | None = None,
    wheel_dir: Path | None = None,
    skip_wheel: bool = False,
    cpp_prefix: Path | None = None,
    skip_wasm: bool = False,
    unsigned: bool = False,
    dlib: Path | None = None,
    dmdf: Path | None = None,
    signtool: Path | None = None,
    makeappx: Path | None = None,
    timestamp_url: str = DEFAULT_TIMESTAMP_URL,
    publisher: str = DEFAULT_PUBLISHER,
    vc_redist_dir: Path | None = None,
    wgsl_library: Path | None = None,
    work_dir: Path | None = None,
    python_version: str = "3.12",
    runner: Callable[..., subprocess.CompletedProcess[str]] = _run,
) -> Path:
    """Build, sign, verify, and emit all Windows x64 release artifacts and SHA256SUMS."""
    if not skip_build and platform.system() != "Windows":
        raise PackageError(
            f"full Windows build requires a Windows host, got {platform.system()} "
            "(use --skip-build with --build-dir for prebuilt trees)"
        )
    if skip_build and build_dir is None:
        raise PackageError("--skip-build requires --build-dir")
    if wheel is not None and wheel_dir is not None:
        raise PackageError("pass at most one of --wheel and --wheel-dir")

    resolved_dlib = dlib
    if resolved_dlib is None and os.environ.get("AZURE_CODE_SIGNING_DLIB"):
        resolved_dlib = Path(os.environ["AZURE_CODE_SIGNING_DLIB"])
    resolved_dmdf = dmdf
    if resolved_dmdf is None and os.environ.get("AZURE_CODE_SIGNING_METADATA"):
        resolved_dmdf = Path(os.environ["AZURE_CODE_SIGNING_METADATA"])

    resolved_signtool: Path | None = None
    if not unsigned:
        if resolved_dlib is None or not resolved_dlib.is_file():
            raise PackageError(
                "Authenticode signing requires --dlib (or AZURE_CODE_SIGNING_DLIB) pointing to "
                "Azure.CodeSigning.Dlib.dll; pass --unsigned for an unsigned dry run"
            )
        if resolved_dmdf is None or not resolved_dmdf.is_file():
            raise PackageError(
                "Authenticode signing requires --dmdf (or AZURE_CODE_SIGNING_METADATA) pointing to "
                "metadata.json; pass --unsigned for an unsigned dry run"
            )
        resolved_dlib = resolved_dlib.resolve()
        resolved_dmdf = resolved_dmdf.resolve()
        resolved_signtool = find_windows_sdk_tool(
            "signtool.exe",
            override=signtool,
            min_version=MIN_SIGNTOOL_SDK_VERSION,
        )

    resolved_makeappx = find_windows_sdk_tool("makeappx.exe", override=makeappx)
    resolved_vc_redist = find_vc_redist_dir(override=vc_redist_dir)
    product_version = read_product_version()

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if work_dir is None:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="caliper-package-windows-")
            resolved_work = Path(tmp_ctx.name)
        else:
            resolved_work = work_dir.resolve()
            resolved_work.mkdir(parents=True, exist_ok=True)

        if not skip_wheel and wheel is None and wheel_dir is None:
            _ensure_wasm_views(skip_wasm)

        if skip_build:
            assert build_dir is not None
            resolved_build = build_dir.resolve()
            if not resolved_build.is_dir():
                raise PackageError(f"--build-dir does not exist: {resolved_build}")
        else:
            resolved_build = _build_cmake_release(resolved_work, wgsl_library=wgsl_library)

        desktop_stage = stage_desktop_bundle(
            resolved_build,
            resolved_work / "desktop-stage",
            vc_redist_dir=resolved_vc_redist,
        )
        cpp_stage = stage_cpp_package(
            resolved_work,
            build_dir=resolved_build,
            cpp_prefix=cpp_prefix.resolve() if cpp_prefix is not None else None,
            runner=runner,
        )

        # Sign all first-party PE binaries BEFORE creating .zip and .msix archives.
        if not unsigned:
            assert resolved_signtool is not None
            assert resolved_dlib is not None
            assert resolved_dmdf is not None
            for binary in collect_signable_binaries(desktop_stage):
                sign_and_verify_file(
                    binary,
                    signtool=resolved_signtool,
                    dlib=resolved_dlib,
                    dmdf=resolved_dmdf,
                    timestamp_url=timestamp_url,
                    runner=runner,
                )
            for binary in collect_signable_binaries(cpp_stage):
                sign_and_verify_file(
                    binary,
                    signtool=resolved_signtool,
                    dlib=resolved_dlib,
                    dmdf=resolved_dmdf,
                    timestamp_url=timestamp_url,
                    runner=runner,
                )

        resolved_out = out_dir.resolve()
        resolved_out.mkdir(parents=True, exist_ok=True)

        desktop_zip = pack_zip_from_dir(desktop_stage, resolved_out / DESKTOP_ZIP_NAME)
        cpp_zip = pack_zip_from_dir(cpp_stage, resolved_out / CPP_ZIP_NAME)

        msix_stage = stage_msix_layout(
            desktop_stage,
            resolved_work / "msix-stage",
            version=product_version,
            publisher=publisher,
            build_dir=resolved_build,
        )
        msix_path = pack_msix(
            msix_stage,
            resolved_out / MSIX_NAME,
            makeappx=resolved_makeappx,
            runner=runner,
        )
        if not unsigned:
            assert resolved_signtool is not None
            assert resolved_dlib is not None
            assert resolved_dmdf is not None
            sign_and_verify_file(
                msix_path,
                signtool=resolved_signtool,
                dlib=resolved_dlib,
                dmdf=resolved_dmdf,
                timestamp_url=timestamp_url,
                runner=runner,
            )

        winget_path = resolved_out / WINGET_MANIFEST_NAME
        with winget_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(
                render_winget_manifest(
                    version=product_version,
                    msix_sha256=sha256_file(msix_path),
                )
            )

        emitted_files = [DESKTOP_ZIP_NAME, MSIX_NAME, CPP_ZIP_NAME, WINGET_MANIFEST_NAME]
        emitted_archives = [desktop_zip, msix_path, cpp_zip]

        if not skip_wheel:
            if wheel is not None:
                resolved_wheel = wheel.resolve()
                if not resolved_wheel.is_file() or not resolved_wheel.name.endswith(".whl"):
                    raise PackageError(f"--wheel must point to an existing .whl file: {wheel}")
                if "win_amd64" not in resolved_wheel.name:
                    raise PackageError(f"wheel does not carry win_amd64 tag: {resolved_wheel.name}")
            elif wheel_dir is not None:
                resolved_wheel = _resolve_wheel_from_dir(wheel_dir.resolve())
            else:
                resolved_wheel = _build_wheel(
                    resolved_work,
                    python_version,
                    build_dir=resolved_build,
                    wgsl_library=wgsl_library,
                )

            validate_wheel_contents(resolved_wheel)
            out_wheel = resolved_out / resolved_wheel.name
            if not unsigned:
                assert resolved_signtool is not None
                assert resolved_dlib is not None
                assert resolved_dmdf is not None
                sign_and_repack_wheel(
                    resolved_wheel,
                    out_wheel,
                    resolved_work,
                    signtool=resolved_signtool,
                    dlib=resolved_dlib,
                    dmdf=resolved_dmdf,
                    timestamp_url=timestamp_url,
                    runner=runner,
                )
            else:
                if resolved_wheel.resolve() != out_wheel.resolve():
                    shutil.copy2(resolved_wheel, out_wheel)
            emitted_files.append(out_wheel.name)
            emitted_archives.append(out_wheel)

        # Final archive-level forbidden-DLL gate across every emitted package.
        for archive in emitted_archives:
            check_archive_for_forbidden_files(archive)

        # SHA256SUMS is written strictly after all archives and signatures complete.
        sums_path = write_sha256sums(resolved_out, emitted_files)
        print(f"package_windows: wrote release artifacts to {resolved_out}")
        print(f"package_windows: checksums written to {sums_path}")
        return sums_path
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package a distributable Windows x64 release directory."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dist"),
        help=(
            "Output directory for Caliper-windows-x64.zip, Caliper-windows-x64.msix, "
            "Caliper-cpp-windows-x64.zip, Caliper.winget.yaml, wheel, and SHA256SUMS "
            "(default: dist)."
        ),
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Path to a prebuilt CMake Release build directory (used with --skip-build).",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Reuse --build-dir instead of configuring and building with CMake.",
    )
    parser.add_argument(
        "--cpp-prefix",
        type=Path,
        default=None,
        help="Path to a pre-installed Caliper C++ prefix (skips cmake --install --component cpp).",
    )
    parser.add_argument(
        "--wheel",
        type=Path,
        default=None,
        help="Path to a prebuilt caliper-*-win_amd64.whl file.",
    )
    parser.add_argument(
        "--wheel-dir",
        type=Path,
        default=None,
        help="Directory containing a prebuilt caliper-*-win_amd64.whl file.",
    )
    parser.add_argument(
        "--skip-wheel",
        action="store_true",
        help="Skip building or packaging the Python wheel.",
    )
    parser.add_argument(
        "--skip-wasm",
        action="store_true",
        help="Skip building WebAssembly views when absent from python/caliper/_web.",
    )
    parser.add_argument(
        "--unsigned",
        action="store_true",
        help="Dry-run mode: skip Authenticode signing while running full packaging and audits.",
    )
    parser.add_argument(
        "--dlib",
        type=Path,
        default=None,
        help="Path to Azure.CodeSigning.Dlib.dll (or set AZURE_CODE_SIGNING_DLIB).",
    )
    parser.add_argument(
        "--dmdf",
        type=Path,
        default=None,
        help="Path to Azure Artifact Signing metadata.json (or set AZURE_CODE_SIGNING_METADATA).",
    )
    parser.add_argument(
        "--signtool",
        type=Path,
        default=None,
        help="Path to x64 Windows SDK signtool.exe (>= 10.0.22621.755).",
    )
    parser.add_argument(
        "--makeappx",
        type=Path,
        default=None,
        help="Path to x64 Windows SDK makeappx.exe.",
    )
    parser.add_argument(
        "--timestamp-url",
        default=DEFAULT_TIMESTAMP_URL,
        help=f"RFC 3161 timestamp server URL (default: {DEFAULT_TIMESTAMP_URL}).",
    )
    parser.add_argument(
        "--publisher",
        default=DEFAULT_PUBLISHER,
        help=f"MSIX AppxManifest Publisher DN (default: {DEFAULT_PUBLISHER}).",
    )
    parser.add_argument(
        "--vc-redist-dir",
        type=Path,
        default=None,
        help="Directory containing Microsoft Visual C++ Redistributable x64 CRT DLLs.",
    )
    parser.add_argument(
        "--wgsl-library",
        type=Path,
        default=None,
        help="Optional prebuilt caliper_wgsl.lib passed to CMake and wheel builds.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional working directory for CMake build, wheels, and staging.",
    )
    parser.add_argument(
        "--python",
        default="3.12",
        help="Python version passed to uv build --wheel when building the wheel (default: 3.12).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        package_release(
            out_dir=args.out_dir,
            build_dir=args.build_dir,
            skip_build=args.skip_build,
            wheel=args.wheel,
            wheel_dir=args.wheel_dir,
            skip_wheel=args.skip_wheel,
            cpp_prefix=args.cpp_prefix,
            skip_wasm=args.skip_wasm,
            unsigned=args.unsigned,
            dlib=args.dlib,
            dmdf=args.dmdf,
            signtool=args.signtool,
            makeappx=args.makeappx,
            timestamp_url=args.timestamp_url,
            publisher=args.publisher,
            vc_redist_dir=args.vc_redist_dir,
            wgsl_library=args.wgsl_library,
            work_dir=args.work_dir,
            python_version=args.python,
        )
    except PackageError as exc:
        print(f"package_windows: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
