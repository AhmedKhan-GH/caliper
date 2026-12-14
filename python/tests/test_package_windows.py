"""Unit tests for scripts/package_windows.py."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import importlib.util
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "package_windows.py"

_SPEC = importlib.util.spec_from_file_location("package_windows", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
pw = importlib.util.module_from_spec(_SPEC)
sys.modules["package_windows"] = pw
_SPEC.loader.exec_module(pw)


def _make_fake_build_dir(root: Path, *, include_mcp: bool = True, include_icon: bool = True) -> Path:
    build_dir = root / "build"
    (build_dir / "assets" / "fonts").mkdir(parents=True)
    (build_dir / "assets" / "icons").mkdir(parents=True)
    (build_dir / "instruments" / "hello_world").mkdir(parents=True)

    (build_dir / "caliper.exe").write_bytes(b"MZ-caliper-exe")
    (build_dir / "caliper.com").write_bytes(b"MZ-caliper-com")
    if include_mcp:
        (build_dir / "caliper-mcp.exe").write_bytes(b"MZ-caliper-mcp")
    (build_dir / "assets" / "fonts" / "IBMPlexSansCondensed-Regular.ttf").write_bytes(b"font-data")
    if include_icon:
        pw._write_solid_png(build_dir / "assets" / "icons" / "caliper-icon-minerals-256.png", 64, 64)
    (build_dir / "instruments" / "hello_world" / "hello_world.dll").write_bytes(b"MZ-hello")
    (build_dir / "instruments" / "hello_world" / "hello_world.caliper.toml").write_text(
        'id = "ai.caliperapp.hello-world"\n', encoding="utf-8"
    )
    return build_dir


def _make_fake_vc_redist(root: Path) -> Path:
    vc_dir = root / "vc-redist" / "x64" / "Microsoft.VC143.CRT"
    vc_dir.mkdir(parents=True)
    for name in pw.VC_REDIST_DLLS:
        (vc_dir / name).write_bytes(f"MS-REDIST-{name}".encode("ascii"))
    return root / "vc-redist"


def _make_fake_cpp_prefix(root: Path) -> Path:
    cpp_dir = root / "cpp-prefix"
    for rel in pw.CPP_REQUIRED_FILES:
        target = cpp_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"CPP-{rel.name}".encode("ascii"))
    return cpp_dir


def _make_fake_wheel(wheel_dir: Path, *, extra_files: dict[str, bytes] | None = None) -> Path:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = wheel_dir / "caliper-0.1.0-cp312-cp312-win_amd64.whl"
    files: dict[str, bytes] = {
        "caliper/__init__.py": b'__version__ = "0.1.0"\n',
        "caliper/_netio.cp312-win_amd64.pyd": b"MZ-netio-pyd",
        "caliper/_producer.cp312-win_amd64.pyd": b"MZ-producer-pyd",
        "caliper-0.1.0.dist-info/METADATA": b"Metadata-Version: 2.1\nName: caliper\nVersion: 0.1.0\n",
        "caliper-0.1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\nTag: cp312-cp312-win_amd64\n",
    }
    if extra_files:
        files.update(extra_files)

    record_lines: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, data in sorted(files.items()):
            zf.writestr(rel, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            record_lines.append(f"{rel},sha256={digest},{len(data)}\n")
        record_lines.append("caliper-0.1.0.dist-info/RECORD,,\n")
        zf.writestr("caliper-0.1.0.dist-info/RECORD", "".join(record_lines))
    return wheel_path


def _make_fake_tool(root: Path, name: str) -> Path:
    tool = root / "tools" / name
    tool.parent.mkdir(parents=True, exist_ok=True)
    tool.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return tool


def test_appx_manifest_and_winget_generation() -> None:
    xml_text = pw.render_appx_manifest(version="0.1.0", publisher="CN=Sternbild")
    root = ET.fromstring(xml_text)

    ns = {
        "f": "http://schemas.microsoft.com/appx/manifest/foundation/windows10",
        "uap": "http://schemas.microsoft.com/appx/manifest/uap/windows10",
        "uap5": "http://schemas.microsoft.com/appx/manifest/uap/windows10/5",
        "rescap": "http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities",
    }
    identity = root.find("f:Identity", ns)
    assert identity is not None
    assert identity.attrib["Version"] == "0.1.0.0"
    assert identity.attrib["ProcessorArchitecture"] == "x64"
    assert identity.attrib["Publisher"] == "CN=Sternbild"

    alias = root.find(".//uap5:ExecutionAlias", ns)
    assert alias is not None
    assert alias.attrib["Alias"] == "caliper.exe"

    file_type = root.find(".//uap:FileType", ns)
    assert file_type is not None
    assert file_type.text == ".mcap"

    winget = pw.render_winget_manifest(version="0.1.0", msix_sha256="abcdef0123456789")
    assert "PackageIdentifier: Sternbild.Caliper" in winget
    assert "PackageVersion: 0.1.0" in winget
    assert "InstallerType: msix" in winget
    assert "InstallerSha256: ABCDEF0123456789" in winget
    assert "Caliper-windows-x64.msix" in winget


def test_normalize_msix_version_rejects_invalid() -> None:
    assert pw.normalize_msix_version("0.1.0") == "0.1.0.0"
    assert pw.normalize_msix_version("1.2.3.4") == "1.2.3.4"
    assert pw.normalize_msix_version("0.2.1-rc1") == "0.2.1.0"
    with pytest.raises(pw.PackageError):
        pw.normalize_msix_version("1.2.3.4.5")
    with pytest.raises(pw.PackageError):
        pw.normalize_msix_version("1.70000.0")


@pytest.mark.parametrize(
    "forbidden_name",
    [
        "vulkan-1.dll",
        "VULKAN-1.DLL",
        "nvcuda.dll",
        "NVCUDA.DLL",
        "vulkan_lvp.dll",
        "libvulkan_lvp.dll",
        "vk_swiftshader.dll",
        "lvp_icd.x86_64.json",
    ],
)
def test_forbidden_dll_rejection_in_stage_and_archive(tmp_path: Path, forbidden_name: str) -> None:
    stage = tmp_path / "stage"
    (stage / "bin").mkdir(parents=True)
    (stage / "bin" / forbidden_name).write_bytes(b"forbidden")

    with pytest.raises(pw.PackageError, match="forbidden driver or software ICD"):
        pw.check_tree_for_forbidden_files(stage)

    bad_zip = tmp_path / "bad.zip"
    pw.pack_zip_from_dir(stage, bad_zip)
    with pytest.raises(pw.PackageError, match="forbidden driver or software ICD"):
        pw.check_archive_for_forbidden_files(bad_zip)


def test_forbidden_dll_rejected_in_wheel_during_package_release(tmp_path: Path) -> None:
    build_dir = _make_fake_build_dir(tmp_path, include_icon=False)
    vc_dir = _make_fake_vc_redist(tmp_path)
    cpp_dir = _make_fake_cpp_prefix(tmp_path)
    wheel_dir = tmp_path / "wheels"
    _make_fake_wheel(wheel_dir, extra_files={"caliper/vulkan-1.dll": b"bad"})
    makeappx = _make_fake_tool(tmp_path, "makeappx.exe")

    def fake_runner(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        if Path(cmd[0]).name == "makeappx.exe":
            stage = Path(cmd[cmd.index("/d") + 1])
            out = Path(cmd[cmd.index("/p") + 1])
            pw.pack_zip_from_dir(stage, out)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(pw.PackageError, match="vulkan-1.dll"):
        pw.package_release(
            out_dir=tmp_path / "dist",
            build_dir=build_dir,
            skip_build=True,
            wheel_dir=wheel_dir,
            cpp_prefix=cpp_dir,
            unsigned=True,
            makeappx=makeappx,
            vc_redist_dir=vc_dir,
            runner=fake_runner,
        )


def test_sdk_version_discovery_and_minimum_check(tmp_path: Path) -> None:
    kits = tmp_path / "kits" / "bin"
    old_tool = kits / "10.0.19041.0" / "x64" / "signtool.exe"
    new_tool = kits / "10.0.22621.2428" / "x64" / "signtool.exe"
    old_tool.parent.mkdir(parents=True)
    new_tool.parent.mkdir(parents=True)
    old_tool.write_bytes(b"old")
    new_tool.write_bytes(b"new")

    found = pw.find_windows_sdk_tool(
        "signtool.exe",
        min_version=pw.MIN_SIGNTOOL_SDK_VERSION,
        env={},
        kits_roots=[kits],
    )
    assert found == new_tool

    with pytest.raises(pw.PackageError, match="older than minimum"):
        pw.find_windows_sdk_tool(
            "signtool.exe",
            override=old_tool,
            min_version=pw.MIN_SIGNTOOL_SDK_VERSION,
        )


def test_sdk_22h2_pe_version_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kits = tmp_path / "kits" / "bin"
    tool_22h2 = kits / "10.0.22621.0" / "x64" / "signtool.exe"
    tool_22h2.parent.mkdir(parents=True)
    tool_22h2.write_bytes(b"signtool-22h2")

    # Below minimum PE build (10.0.22621.754 < 10.0.22621.755) is rejected.
    monkeypatch.setattr(pw, "read_pe_file_version", lambda _p: (10, 0, 22621, 754))
    with pytest.raises(pw.PackageError, match="not found"):
        pw.find_windows_sdk_tool(
            "signtool.exe",
            min_version=pw.MIN_SIGNTOOL_SDK_VERSION,
            env={},
            kits_roots=[kits],
        )
    with pytest.raises(pw.PackageError, match="10.0.22621.754"):
        pw.find_windows_sdk_tool(
            "signtool.exe",
            override=tool_22h2,
            min_version=pw.MIN_SIGNTOOL_SDK_VERSION,
        )

    # Exact minimum (10.0.22621.755) and newer (10.0.22621.2428) pass even under 10.0.22621.0\.
    for pe_ver in ((10, 0, 22621, 755), (10, 0, 22621, 2428)):
        monkeypatch.setattr(pw, "read_pe_file_version", lambda _p, v=pe_ver: v)
        assert (
            pw.find_windows_sdk_tool(
                "signtool.exe",
                min_version=pw.MIN_SIGNTOOL_SDK_VERSION,
                env={},
                kits_roots=[kits],
            )
            == tool_22h2
        )
        assert (
            pw.find_windows_sdk_tool(
                "signtool.exe",
                override=tool_22h2,
                min_version=pw.MIN_SIGNTOOL_SDK_VERSION,
            )
            == tool_22h2.resolve()
        )

    # Missing PE metadata falls back to path version (10.0.22621.0 < 10.0.22621.755).
    monkeypatch.setattr(pw, "read_pe_file_version", lambda _p: None)
    with pytest.raises(pw.PackageError, match="10.0.22621.0"):
        pw.find_windows_sdk_tool(
            "signtool.exe",
            override=tool_22h2,
            min_version=pw.MIN_SIGNTOOL_SDK_VERSION,
        )


def test_read_pe_file_version_unpacks_vs_fixedfileinfo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_exe = tmp_path / "signtool.exe"
    fake_exe.write_bytes(b"MZ")

    ffi = pw._VSFixedFileInfo()
    ffi.dwSignature = 0xFEEF04BD
    ffi.dwFileVersionMS = (10 << 16) | 0
    ffi.dwFileVersionLS = (22621 << 16) | 755
    ffi_bytes = bytes(ffi)

    class _FakeFunc:
        def __init__(self, impl) -> None:
            self._impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._impl(*args)

    class _FakeVersionDll:
        def __init__(self, dll_name: str) -> None:
            assert dll_name == "version.dll"
            self.GetFileVersionInfoSizeW = _FakeFunc(lambda _path, _handle: len(ffi_bytes))

            def _get_info(_path, _handle, size, buf):
                assert size == len(ffi_bytes)
                ctypes.memmove(buf, ffi_bytes, len(ffi_bytes))
                return 1

            def _ver_query(buf, sub_block, lp_buf_ref, buf_len_ref):
                assert sub_block == "\\"
                lp_buf_ref._obj.value = ctypes.addressof(buf)
                buf_len_ref._obj.value = len(ffi_bytes)
                return 1

            self.GetFileVersionInfoW = _FakeFunc(_get_info)
            self.VerQueryValueW = _FakeFunc(_ver_query)

    monkeypatch.setattr(pw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(pw.ctypes, "WinDLL", _FakeVersionDll, raising=False)
    assert pw.read_pe_file_version(fake_exe) == (10, 0, 22621, 755)


def test_unsigned_dry_run_archive_assembly_and_sha256sums(tmp_path: Path) -> None:
    pytest.importorskip("PIL.Image")
    build_dir = _make_fake_build_dir(tmp_path)
    vc_dir = _make_fake_vc_redist(tmp_path)
    cpp_dir = _make_fake_cpp_prefix(tmp_path)
    wheel_dir = tmp_path / "wheels"
    wheel_path = _make_fake_wheel(wheel_dir)
    makeappx = _make_fake_tool(tmp_path, "makeappx.exe")
    out_dir = tmp_path / "dist"
    calls: list[list[str]] = []

    def fake_runner(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if Path(cmd[0]).name == "makeappx.exe":
            stage = Path(cmd[cmd.index("/d") + 1])
            out = Path(cmd[cmd.index("/p") + 1])
            pw.pack_zip_from_dir(stage, out)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    sums_path = pw.package_release(
        out_dir=out_dir,
        build_dir=build_dir,
        skip_build=True,
        wheel_dir=wheel_dir,
        cpp_prefix=cpp_dir,
        unsigned=True,
        makeappx=makeappx,
        vc_redist_dir=vc_dir,
        runner=fake_runner,
    )

    assert len(calls) == 1
    assert Path(calls[0][0]).name == "makeappx.exe"
    assert calls[0][1] == "pack"
    assert "/nv" not in calls[0]

    with zipfile.ZipFile(out_dir / pw.DESKTOP_ZIP_NAME) as zf:
        names = set(zf.namelist())
        assert "bin/caliper.exe" in names
        assert "bin/caliper.com" in names
        assert "bin/caliper-mcp.exe" in names
        assert "bin/vcruntime140.dll" in names
        assert "bin/vcruntime140_1.dll" in names
        assert "bin/msvcp140.dll" in names
        assert "bin/assets/fonts/IBMPlexSansCondensed-Regular.ttf" in names
        assert "bin/assets/icons/caliper-icon-minerals-256.png" in names
        assert "bin/instruments/hello_world/hello_world.dll" in names
        assert "share/caliper/LICENSE" in names
        assert "share/caliper/NOTICE" in names

    with zipfile.ZipFile(out_dir / pw.MSIX_NAME) as zf:
        names = set(zf.namelist())
        assert "AppxManifest.xml" in names
        assert "Assets/StoreLogo.png" in names
        assert "Assets/Square44x44Logo.png" in names
        assert "Assets/Square150x150Logo.png" in names
        assert "bin/caliper.exe" in names
        assert "bin/caliper.com" in names
        for icon_name, expected_w, expected_h in pw.MSIX_ICON_SPECS:
            raw = zf.read(f"Assets/{icon_name}")
            assert raw[:8] == b"\x89PNG\r\n\x1a\n"
            assert raw[12:16] == b"IHDR"
            assert struct.unpack(">II", raw[16:24]) == (expected_w, expected_h)

    with zipfile.ZipFile(out_dir / pw.CPP_ZIP_NAME) as zf:
        names = set(zf.namelist())
        assert "bin/caliper_cpp.dll" in names
        assert "lib/caliper_cpp.lib" in names
        assert "bin/caliper_embed.dll" in names
        assert "lib/caliper_embed.lib" in names
        assert "lib/cmake/Caliper/CaliperConfig.cmake" in names

    sums_raw = sums_path.read_bytes()
    assert b"\r" not in sums_raw
    sums_lines = [line.strip() for line in sums_raw.decode("utf-8").splitlines() if line.strip()]
    expected_names = [
        pw.DESKTOP_ZIP_NAME,
        pw.MSIX_NAME,
        pw.CPP_ZIP_NAME,
        pw.WINGET_MANIFEST_NAME,
        wheel_path.name,
    ]
    parsed = [line.split("  ", 1) for line in sums_lines]
    assert [name for _, name in parsed] == expected_names
    for digest, name in parsed:
        assert digest == digest.lower()
        assert len(digest) == 64
        assert digest == pw.sha256_file(out_dir / name)


def test_signed_release_commands_vc_redist_exclusion_wheel_record_and_sha256_order(tmp_path: Path) -> None:
    build_dir = _make_fake_build_dir(tmp_path, include_icon=False)
    vc_dir = _make_fake_vc_redist(tmp_path)
    cpp_dir = _make_fake_cpp_prefix(tmp_path)
    wheel_dir = tmp_path / "wheels"
    wheel_path = _make_fake_wheel(wheel_dir)
    makeappx = _make_fake_tool(tmp_path, "makeappx.exe")
    signtool = _make_fake_tool(tmp_path, "signtool.exe")
    dlib = tmp_path / "Azure.CodeSigning.Dlib.dll"
    dmdf = tmp_path / "metadata.json"
    dlib.write_bytes(b"dlib")
    dmdf.write_text('{"Endpoint": "https://eus.codesigning.azure.net/"}\n', encoding="utf-8")

    out_dir = tmp_path / "dist"
    events: list[tuple[str, str]] = []
    sign_commands: list[list[str]] = []

    def fake_runner(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        tool = Path(cmd[0]).name
        if tool == "makeappx.exe":
            stage = Path(cmd[cmd.index("/d") + 1])
            out = Path(cmd[cmd.index("/p") + 1])
            pw.pack_zip_from_dir(stage, out)
            events.append(("makeappx", out.name))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        if tool == "signtool.exe" and cmd[1] == "sign":
            target = Path(cmd[-1])
            sign_commands.append(cmd)
            # Mutate the binary on signing so post-sign digests and wheel RECORD differ from unsigned inputs.
            target.write_bytes(target.read_bytes() + b":SIGNED")
            events.append(("sign", target.name))
            return subprocess.CompletedProcess(cmd, 0, stdout="Successfully signed", stderr="")

        if tool == "signtool.exe" and cmd[1] == "verify":
            target = Path(cmd[-1])
            events.append(("verify", target.name))
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="Signature Index: 0\nThe signature is timestamped: Mon Dec 14 2026\nSuccessfully verified",
                stderr="",
            )

        raise AssertionError(f"unexpected command: {cmd}")

    sums_path = pw.package_release(
        out_dir=out_dir,
        build_dir=build_dir,
        skip_build=True,
        wheel_dir=wheel_dir,
        cpp_prefix=cpp_dir,
        unsigned=False,
        dlib=dlib,
        dmdf=dmdf,
        signtool=signtool,
        makeappx=makeappx,
        vc_redist_dir=vc_dir,
        runner=fake_runner,
    )

    signed_names = [name for kind, name in events if kind == "sign"]
    verified_names = [name for kind, name in events if kind == "verify"]
    assert signed_names == verified_names

    # First-party desktop, C++, MSIX, and wheel binaries are all signed.
    assert "caliper.exe" in signed_names
    assert "caliper.com" in signed_names
    assert "caliper-mcp.exe" in signed_names
    assert "hello_world.dll" in signed_names
    assert "caliper_cpp.dll" in signed_names
    assert "caliper_embed.dll" in signed_names
    assert pw.MSIX_NAME in signed_names
    assert "_netio.cp312-win_amd64.pyd" in signed_names
    assert "_producer.cp312-win_amd64.pyd" in signed_names

    # Microsoft VC++ runtime DLLs are NEVER re-signed.
    for redist_dll in pw.VC_REDIST_DLLS:
        assert redist_dll not in signed_names

    # Check exact signtool sign argument layout.
    for cmd in sign_commands:
        assert cmd[1:11] == [
            "sign",
            "/v",
            "/fd",
            "SHA256",
            "/tr",
            pw.DEFAULT_TIMESTAMP_URL,
            "/td",
            "SHA256",
            "/dlib",
            str(dlib.resolve()),
        ]
        assert cmd[11:13] == ["/dmdf", str(dmdf.resolve())]

    # First-party binaries inside desktop zip carry signed bytes; VC++ DLLs remain untouched.
    with zipfile.ZipFile(out_dir / pw.DESKTOP_ZIP_NAME) as zf:
        assert zf.read("bin/caliper.exe").endswith(b":SIGNED")
        assert zf.read("bin/caliper.com").endswith(b":SIGNED")
        assert not zf.read("bin/vcruntime140.dll").endswith(b":SIGNED")

    # MSIX was signed AFTER makeappx packed it, and winget manifest carries the signed MSIX digest.
    makeappx_idx = events.index(("makeappx", pw.MSIX_NAME))
    msix_sign_idx = events.index(("sign", pw.MSIX_NAME))
    assert msix_sign_idx > makeappx_idx
    winget_text = (out_dir / pw.WINGET_MANIFEST_NAME).read_text(encoding="utf-8")
    assert f"InstallerSha256: {pw.sha256_file(out_dir / pw.MSIX_NAME).upper()}" in winget_text

    # Repacked wheel contains signed .pyd modules with updated PEP 427 RECORD digests.
    out_wheel = out_dir / wheel_path.name
    with zipfile.ZipFile(out_wheel) as zf:
        netio_bytes = zf.read("caliper/_netio.cp312-win_amd64.pyd")
        producer_bytes = zf.read("caliper/_producer.cp312-win_amd64.pyd")
        assert netio_bytes.endswith(b":SIGNED")
        assert producer_bytes.endswith(b":SIGNED")
        record = zf.read("caliper-0.1.0.dist-info/RECORD").decode("utf-8")
        record_map = dict(line.split(",", 1) for line in record.splitlines() if line)
        expected_netio = f"{pw._pep427_record_digest(netio_bytes)},{len(netio_bytes)}"
        expected_prod = f"{pw._pep427_record_digest(producer_bytes)},{len(producer_bytes)}"
        assert record_map["caliper/_netio.cp312-win_amd64.pyd"] == expected_netio
        assert record_map["caliper/_producer.cp312-win_amd64.pyd"] == expected_prod
        assert record_map["caliper-0.1.0.dist-info/RECORD"] == ","

    # SHA256SUMS reflects post-signature hashes of every artifact.
    sums_map = dict(
        reversed(line.strip().split("  ", 1))
        for line in sums_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    assert sums_map[pw.MSIX_NAME] == pw.sha256_file(out_dir / pw.MSIX_NAME)
    assert sums_map[wheel_path.name] == pw.sha256_file(out_wheel)


@pytest.mark.parametrize(
    "verify_stdout",
    [
        "File is not timestamped.\nSuccessfully verified",
        "Successfully verified",
    ],
)
def test_missing_rfc3161_timestamp_fails_verification(tmp_path: Path, verify_stdout: str) -> None:
    target = tmp_path / "caliper.exe"
    target.write_bytes(b"MZ")
    signtool = _make_fake_tool(tmp_path, "signtool.exe")
    dlib = tmp_path / "Azure.CodeSigning.Dlib.dll"
    dmdf = tmp_path / "metadata.json"
    dlib.write_bytes(b"dlib")
    dmdf.write_text("{}\n", encoding="utf-8")

    def no_timestamp_runner(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "verify":
            return subprocess.CompletedProcess(cmd, 0, stdout=verify_stdout, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="Signed", stderr="")

    with pytest.raises(pw.PackageError, match="no RFC 3161 timestamp"):
        pw.sign_and_verify_file(
            target,
            signtool=signtool,
            dlib=dlib,
            dmdf=dmdf,
            runner=no_timestamp_runner,
        )


def test_missing_dlib_or_dmdf_fails_signed_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_CODE_SIGNING_DLIB", raising=False)
    monkeypatch.delenv("AZURE_CODE_SIGNING_METADATA", raising=False)
    build_dir = _make_fake_build_dir(tmp_path)

    with pytest.raises(pw.PackageError, match="--dlib"):
        pw.package_release(
            out_dir=tmp_path / "dist",
            build_dir=build_dir,
            skip_build=True,
            unsigned=False,
        )

    dlib = tmp_path / "Azure.CodeSigning.Dlib.dll"
    dlib.write_bytes(b"dlib")
    with pytest.raises(pw.PackageError, match="--dmdf"):
        pw.package_release(
            out_dir=tmp_path / "dist",
            build_dir=build_dir,
            skip_build=True,
            unsigned=False,
            dlib=dlib,
        )


def test_vc_redist_discovery_prefers_latest_version_from_env(tmp_path: Path) -> None:
    vc_install = tmp_path / "VC"
    old_crt = vc_install / "Redist" / "MSVC" / "14.38.33130" / "x64" / "Microsoft.VC143.CRT"
    new_crt = vc_install / "Redist" / "MSVC" / "14.42.34433" / "x64" / "Microsoft.VC143.CRT"
    for directory in (old_crt, new_crt):
        directory.mkdir(parents=True)
        for dll in pw.VC_REDIST_DLLS:
            (directory / dll).write_bytes(b"dll")

    assert pw.find_vc_redist_dir(env={"VCToolsRedistDir": str(old_crt.parent.parent)}) == old_crt
    assert pw.find_vc_redist_dir(env={"VCINSTALLDIR": str(vc_install)}) == new_crt


def test_vc_redist_fallback_sorts_by_msvc_version(tmp_path: Path) -> None:
    vs_root = tmp_path / "VisualStudio"
    old_crt = vs_root / "2022" / "Enterprise" / "VC" / "Redist" / "MSVC" / "14.38.33130" / "x64" / "Microsoft.VC143.CRT"
    new_crt = vs_root / "2022" / "Enterprise" / "VC" / "Redist" / "MSVC" / "14.42.34433" / "x64" / "Microsoft.VC143.CRT"
    mid_crt = vs_root / "2022" / "Enterprise" / "VC" / "Redist" / "MSVC" / "14.40.33807" / "x64" / "Microsoft.VC143.CRT"
    for directory in (old_crt, new_crt, mid_crt):
        directory.mkdir(parents=True)
        for dll in pw.VC_REDIST_DLLS:
            (directory / dll).write_bytes(b"dll")

    assert pw.find_vc_redist_dir(env={}, vs_roots=[vs_root]) == new_crt


def test_generate_msix_icons_requires_pillow_for_mismatched_dimensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.Image", None)

    src_256 = tmp_path / "icon-256.png"
    pw._write_solid_png(src_256, 256, 256)
    with pytest.raises(pw.PackageError, match="Pillow is required"):
        pw.generate_msix_icons(tmp_path / "assets-fail", src_256)

    # Exact-dimension PNG works without Pillow.
    src_50 = tmp_path / "icon-50.png"
    pw._write_solid_png(src_50, 50, 50)
    monkeypatch.setattr(pw, "MSIX_ICON_SPECS", (("StoreLogo.png", 50, 50),))
    out_exact = pw.generate_msix_icons(tmp_path / "assets-exact", src_50)
    assert len(out_exact) == 1
    assert pw._read_png_dimensions(out_exact[0]) == (50, 50)

    # Missing source_icon generates exact-dimension solid PNGs without Pillow.
    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.Image", None)
    out_solid = pw.generate_msix_icons(tmp_path / "assets-solid", None)
    assert [pw._read_png_dimensions(p) for p in out_solid] == [
        (w, h) for _, w, h in pw.MSIX_ICON_SPECS
    ]


def test_generate_msix_icons_resizes_with_pillow(tmp_path: Path) -> None:
    pytest.importorskip("PIL.Image")
    src_256 = tmp_path / "icon-256.png"
    pw._write_solid_png(src_256, 256, 256)
    outputs = pw.generate_msix_icons(tmp_path / "assets-pil", src_256)
    assert [p.name for p in outputs] == [name for name, _, _ in pw.MSIX_ICON_SPECS]
    assert [pw._read_png_dimensions(p) for p in outputs] == [
        (w, h) for _, w, h in pw.MSIX_ICON_SPECS
    ]


def test_build_wheel_preserves_hyphen_in_fetchcontent_cache_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_dir = tmp_path / "build"
    vk_src = build_dir / "_deps" / "vulkan-headers-src"
    vk_src.mkdir(parents=True)
    captured: list[list[str]] = []

    monkeypatch.setattr(pw.shutil, "which", lambda name: f"/fake/{name}")
    monkeypatch.setattr(pw, "_run_with_retry", lambda cmd, **kw: captured.append(list(cmd)))
    fake_whl = tmp_path / "work" / "wheels" / "caliper-0.1.0-cp312-cp312-win_amd64.whl"
    monkeypatch.setattr(pw, "_resolve_wheel_from_dir", lambda _d: fake_whl)

    res = pw._build_wheel(tmp_path / "work", "3.12", build_dir=build_dir)
    assert res == fake_whl
    assert len(captured) == 1
    cmd = captured[0]
    expected_arg = f"cmake.define.FETCHCONTENT_SOURCE_DIR_VULKAN-HEADERS={vk_src.as_posix()}"
    assert expected_arg in cmd
    assert all("VULKAN_HEADERS" not in part for part in cmd)


def test_stage_desktop_without_mcp_and_with_web_dist(tmp_path: Path) -> None:
    build_dir = _make_fake_build_dir(tmp_path, include_mcp=False)
    vc_dir = _make_fake_vc_redist(tmp_path) / "x64" / "Microsoft.VC143.CRT"
    web_dist = tmp_path / "web_dist"
    pkg_web = tmp_path / "pkg_web"
    web_dist.mkdir()
    pkg_web.mkdir()
    (web_dist / "index.html").write_text("<html></html>", encoding="utf-8")
    (pkg_web / "caliper-views.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")

    stage = pw.stage_desktop_bundle(
        build_dir,
        tmp_path / "stage",
        vc_redist_dir=vc_dir,
        web_dist_dir=web_dist,
        package_web_dir=pkg_web,
    )
    assert not (stage / "bin" / "caliper-mcp.exe").exists()
    assert (stage / "bin" / "assets" / "icons" / "caliper-icon-minerals-256.png").is_file()
    assert (stage / "bin" / "web" / "index.html").is_file()
    assert (stage / "bin" / "web" / "caliper-views.wasm").is_file()


def test_skip_wheel_and_cli_defaults(tmp_path: Path) -> None:
    args = pw.parse_args([])
    assert args.out_dir == Path("dist")
    assert args.timestamp_url == pw.DEFAULT_TIMESTAMP_URL
    assert args.publisher == pw.DEFAULT_PUBLISHER
    assert not args.unsigned

    build_dir = _make_fake_build_dir(tmp_path, include_mcp=False, include_icon=False)
    vc_dir = _make_fake_vc_redist(tmp_path)
    cpp_dir = _make_fake_cpp_prefix(tmp_path)
    makeappx = _make_fake_tool(tmp_path, "makeappx.exe")
    out_dir = tmp_path / "dist"

    def fake_runner(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        if Path(cmd[0]).name == "makeappx.exe":
            stage = Path(cmd[cmd.index("/d") + 1])
            out = Path(cmd[cmd.index("/p") + 1])
            pw.pack_zip_from_dir(stage, out)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    sums_path = pw.package_release(
        out_dir=out_dir,
        build_dir=build_dir,
        skip_build=True,
        skip_wheel=True,
        cpp_prefix=cpp_dir,
        unsigned=True,
        makeappx=makeappx,
        vc_redist_dir=vc_dir,
        runner=fake_runner,
    )
    listed = [line.split("  ", 1)[1] for line in sums_path.read_text(encoding="utf-8").splitlines() if line]
    assert listed == [
        pw.DESKTOP_ZIP_NAME,
        pw.MSIX_NAME,
        pw.CPP_ZIP_NAME,
        pw.WINGET_MANIFEST_NAME,
    ]
    yaml_mod = pytest.importorskip("yaml")
    parsed_winget = yaml_mod.safe_load((out_dir / pw.WINGET_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert parsed_winget["PackageIdentifier"] == "Sternbild.Caliper"
    assert parsed_winget["InstallerType"] == "msix"
    assert parsed_winget["Installers"][0]["Architecture"] == "x64"


def test_wheel_missing_producer_extension_is_rejected(tmp_path: Path) -> None:
    bad_wheel = tmp_path / "caliper-0.1.0-cp312-cp312-win_amd64.whl"
    with zipfile.ZipFile(bad_wheel, "w") as zf:
        zf.writestr("caliper/__init__.py", b"")
        zf.writestr("caliper/_netio.cp312-win_amd64.pyd", b"MZ")
    with pytest.raises(pw.PackageError, match="_producer"):
        pw.validate_wheel_contents(bad_wheel)


