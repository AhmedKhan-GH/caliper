#!/usr/bin/env python3
"""Package an Apple Silicon macOS release directory for Caliper.

Builds or accepts a prebuilt Caliper.app bundle, a Caliper C++ CMake package
prefix, and a macosx_14_0_arm64 Python wheel, bundles the wheel, locked agent
runtime requirements, and install.sh into Caliper.app/Contents/Resources/,
re-signs and verifies the bundle and C++ libraries, checks the minimum macOS
14.0 target on all Mach-O binaries and the wheel, builds and ad-hoc signs
Caliper-macos-arm64.dmg with /usr/bin/hdiutil, and writes:

  - Caliper-macos-arm64.dmg
  - Caliper-macos-arm64.tar.gz
  - Caliper-cpp-macos-arm64.tar.gz
  - install.sh
  - caliper-*.whl
  - SHA256SUMS

Uses /usr/bin/hdiutil directly instead of CMake's CPack DragNDrop generator
because package_macos.py injects the wheel (`uv build --wheel`), lockfiles, and
install.sh into Caliper.app/Contents/Resources/ and re-signs Caliper.app after
the CMake build finishes, whereas CPack DragNDrop packages raw CMake install
trees before wheel injection and delegates to hdiutil underneath.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = REPO_ROOT / "src" / "builder" / "agent"
UV_LOCK_SRC = AGENT_DIR / "uv.lock"
REQ_LOCK_SRC = AGENT_DIR / "requirements.lock"
INSTALL_SCRIPT_SRC = REPO_ROOT / "scripts" / "install.sh"
DEMOS_JSON_SRC = REPO_ROOT / "src" / "host" / "demos.gen.json"
BUILD_WASM_SCRIPT = REPO_ROOT / "scripts" / "build_wasm.py"
CHECK_MACOS_MIN_SCRIPT = REPO_ROOT / "scripts" / "check_macos_min.py"
PACKAGE_WEB_DIR = REPO_ROOT / "python" / "caliper" / "_web"
EXAMPLES_MNIST_SRC = REPO_ROOT / "examples" / "mnist"

WASM_VIEW_FILES = (
    "caliper-views-loader.js",
    "caliper-views.js",
    "caliper-views.wasm",
)
MACOS_MIN_VERSION = "14.0"
BUNDLE_IDENTIFIER = "ai.caliperapp.caliper"
DMG_NAME = "Caliper-macos-arm64.dmg"
DMG_VOLUME_NAME = "Caliper"
ARCHIVE_NAME = "Caliper-macos-arm64.tar.gz"
CPP_ARCHIVE_NAME = "Caliper-cpp-macos-arm64.tar.gz"
INSTALLER_NAME = "install.sh"
DEMOS_JSON_NAME = "demos.json"
CHECKSUMS_NAME = "SHA256SUMS"
CPP_BUILD_TARGETS = ("caliper_cpp", "caliper_producer_shared", "caliper_embed")


class PackageError(RuntimeError):
    """Raised when a packaging prerequisite, build step, or check fails."""


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> None:
    print("+", " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        raise PackageError(
            f"command failed with exit code {exc.returncode}: {' '.join(cmd)}"
        ) from exc
    except OSError as exc:
        raise PackageError(f"failed to execute {cmd[0]}: {exc}") from exc


def _find_tool(name: str, fallback: str | None = None) -> str:
    found = shutil.which(name)
    if found:
        return found
    if fallback and os.access(fallback, os.X_OK):
        return fallback
    raise PackageError(f"required tool not found on PATH: {name}")


def wasm_views_present(web_dir: Path = PACKAGE_WEB_DIR) -> bool:
    """Return True when all WebAssembly view assets exist and are non-empty."""
    for name in WASM_VIEW_FILES:
        path = web_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            return False
    return True


def sha256_file(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256sums(out_dir: Path, filenames: list[str]) -> Path:
    """Write a standard SHA256SUMS manifest for the named files in out_dir."""
    lines: list[str] = []
    for name in filenames:
        target = out_dir / name
        if not target.is_file():
            raise PackageError(f"cannot checksum missing release file: {target}")
        lines.append(f"{sha256_file(target)}  {name}\n")
    sums_path = out_dir / CHECKSUMS_NAME
    sums_path.write_text("".join(lines), encoding="utf-8")
    return sums_path


def _ensure_wasm_views(skip_wasm: bool) -> None:
    if wasm_views_present():
        return
    if skip_wasm:
        print(
            "package_macos: WebAssembly views missing in python/caliper/_web; "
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
                f"package_macos: attempt {attempt}/{attempts} failed ({exc}); "
                f"retrying in {delay_seconds:.1f}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay_seconds)
    assert last_err is not None
    raise last_err


def _build_cmake_targets(work_dir: Path, targets: list[str]) -> Path:
    cmake = _find_tool("cmake")
    build_dir = work_dir / "cmake-package"
    env = dict(os.environ)
    env["MACOSX_DEPLOYMENT_TARGET"] = MACOS_MIN_VERSION

    configure_cmd = [
        cmake,
        "-S",
        str(REPO_ROOT),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_OSX_DEPLOYMENT_TARGET={MACOS_MIN_VERSION}",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        "-DCALIPER_PACKAGE_BUILD=ON",
        "-DCALIPER_WITH_TORCH=OFF",
        "-DBUILD_TESTS=OFF",
        "-DCALIPER_WGSL_FROM_SOURCE=ON",
    ]
    if not (build_dir / "CMakeCache.txt").is_file() and shutil.which("ninja"):
        configure_cmd.extend(["-G", "Ninja"])

    _run_with_retry(
        configure_cmd,
        cwd=REPO_ROOT,
        env=env,
        cleanup_fc_tmp_roots=[build_dir],
    )
    _run(
        [cmake, "--build", str(build_dir), "--target", *targets, "--parallel"],
        cwd=REPO_ROOT,
        env=env,
    )
    return build_dir


def _build_app_bundle(work_dir: Path, *, include_cpp: bool = False) -> Path:
    targets = ["caliper-bundle"]
    if include_cpp:
        targets.extend(CPP_BUILD_TARGETS)
    build_dir = _build_cmake_targets(work_dir, targets)

    bundle = build_dir / "Caliper.app"
    if not bundle.is_dir():
        raise PackageError(f"caliper-bundle did not produce {bundle}")
    return bundle


def stage_cpp_package(
    work_dir: Path,
    *,
    build_dir: Path | None = None,
    cpp_prefix: Path | None = None,
) -> Path:
    """Stage the Caliper C++ package into <work_dir>/cpp-stage/caliper-cpp."""
    cpp_stage = work_dir / "cpp-stage"
    if cpp_stage.exists():
        shutil.rmtree(cpp_stage)
    cpp_stage.mkdir(parents=True, exist_ok=True)
    staged_cpp = cpp_stage / "caliper-cpp"

    if cpp_prefix is not None:
        shutil.copytree(cpp_prefix, staged_cpp, symlinks=True)
    else:
        if build_dir is None:
            build_dir = _build_cmake_targets(work_dir, list(CPP_BUILD_TARGETS))
        cmake = _find_tool("cmake")
        _run(
            [
                cmake,
                "--install",
                str(build_dir),
                "--prefix",
                str(staged_cpp),
                "--component",
                "cpp",
            ],
            cwd=REPO_ROOT,
        )

    required_files = (
        staged_cpp / "lib" / "cmake" / "Caliper" / "CaliperConfig.cmake",
        staged_cpp / "lib" / "libcaliper_cpp.dylib",
        staged_cpp / "lib" / "libcaliper_producer.dylib",
        staged_cpp / "lib" / "libcaliper_embed.dylib",
    )
    for req in required_files:
        if not req.is_file():
            raise PackageError(f"staged C++ package lacks required file: {req}")
    return staged_cpp


def _resign_and_verify_cpp_package(staged_cpp: Path) -> list[Path]:
    lib_dir = staged_cpp / "lib"
    dylibs = sorted(p for p in lib_dir.glob("*.dylib") if p.is_file() and not p.is_symlink())
    if not dylibs:
        raise PackageError(f"staged C++ package contains no .dylib files in {lib_dir}")

    _run(["/usr/bin/xattr", "-cr", str(staged_cpp)])
    for dylib in dylibs:
        _run(["/usr/bin/codesign", "--force", "--sign", "-", str(dylib)])
        _run(["/usr/bin/codesign", "--verify", "--strict", str(dylib)])
    return dylibs


def _build_wheel(work_dir: Path, python_version: str) -> Path:
    uv = _find_tool("uv", fallback="/opt/homebrew/bin/uv")
    wheels_dir = work_dir / "wheels"
    wheels_dir.mkdir(parents=True, exist_ok=True)
    for stale in wheels_dir.glob("caliper-*.whl"):
        stale.unlink()

    env = dict(os.environ)
    env["MACOSX_DEPLOYMENT_TARGET"] = MACOS_MIN_VERSION

    wheel_cmd = [
        uv,
        "build",
        "--wheel",
        "--python",
        python_version,
        "--out-dir",
        str(wheels_dir),
    ]
    # Reuse FetchContent checkouts already populated by _build_app_bundle so the
    # wheel build avoids redundant GitHub release redirects (e.g. HTTP 618 jwt:expired).
    deps_dir = work_dir / "cmake-package" / "_deps"
    for dep_name in ("tomlplusplus", "nlohmann_json", "sternbild_tokens", "luau"):
        dep_src = deps_dir / f"{dep_name}-src"
        if dep_src.is_dir():
            wheel_cmd.extend(
                [
                    "--config-setting",
                    f"cmake.define.FETCHCONTENT_SOURCE_DIR_{dep_name.upper()}={dep_src}",
                ]
            )
    wheel_cmd.append(str(REPO_ROOT))

    _run_with_retry(
        wheel_cmd,
        cwd=REPO_ROOT,
        env=env,
        cleanup_fc_tmp_roots=[REPO_ROOT / "build"],
    )

    wheels = sorted(wheels_dir.glob("caliper-*.whl"))
    if len(wheels) != 1:
        raise PackageError(
            f"expected exactly one caliper-*.whl in {wheels_dir}, found {len(wheels)}"
        )
    wheel = wheels[0]
    if "macosx_14_0_arm64" not in wheel.name:
        raise PackageError(
            f"built wheel does not carry macosx_14_0_arm64 tag: {wheel.name}"
        )
    return wheel


def _validate_inputs(
    app_bundle: Path | None,
    wheel: Path | None,
    cpp_prefix: Path | None = None,
) -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise PackageError(
            f"package_macos.py requires Apple Silicon macOS (Darwin arm64), "
            f"got {platform.system()} {platform.machine()}"
        )

    for required in (
        UV_LOCK_SRC,
        REQ_LOCK_SRC,
        INSTALL_SCRIPT_SRC,
        DEMOS_JSON_SRC,
        CHECK_MACOS_MIN_SCRIPT,
    ):
        if not required.is_file():
            raise PackageError(f"missing required repository file: {required}")

    if not EXAMPLES_MNIST_SRC.is_dir():
        raise PackageError(f"missing required examples directory: {EXAMPLES_MNIST_SRC}")

    if app_bundle is not None:
        if not app_bundle.is_dir():
            raise PackageError(f"--app-bundle directory does not exist: {app_bundle}")
        if not (app_bundle / "Contents" / "Info.plist").is_file():
            raise PackageError(f"--app-bundle lacks Contents/Info.plist: {app_bundle}")
        if not (app_bundle / "Contents" / "MacOS" / "caliper").is_file():
            raise PackageError(f"--app-bundle lacks Contents/MacOS/caliper: {app_bundle}")

    if wheel is not None:
        if not wheel.is_file() or not wheel.name.endswith(".whl"):
            raise PackageError(f"--wheel must point to an existing .whl file: {wheel}")

    if cpp_prefix is not None:
        if not cpp_prefix.is_dir():
            raise PackageError(f"--cpp-prefix directory does not exist: {cpp_prefix}")
        for rel in (
            Path("lib/cmake/Caliper/CaliperConfig.cmake"),
            Path("lib/libcaliper_cpp.dylib"),
            Path("lib/libcaliper_producer.dylib"),
            Path("lib/libcaliper_embed.dylib"),
            Path("include/caliper-cpp/caliper/caliper.hpp"),
            Path("include/caliper-cpp/caliper/torch.hpp"),
            Path("include/caliper-cpp/caliper/embed.hpp"),
        ):
            if not (cpp_prefix / rel).is_file():
                raise PackageError(f"--cpp-prefix lacks {rel}: {cpp_prefix}")


def stage_bundle(
    app_bundle: Path,
    wheel: Path,
    stage_dir: Path,
    *,
    uv_lock: Path = UV_LOCK_SRC,
    requirements_lock: Path = REQ_LOCK_SRC,
    install_script: Path = INSTALL_SCRIPT_SRC,
    demos_json: Path = DEMOS_JSON_SRC,
    mnist_example_dir: Path = EXAMPLES_MNIST_SRC,
) -> Path:
    """Create a clean staged Caliper.app containing the wheel, lockfiles, demos.json, install.sh, and bundled examples."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    staged_app = stage_dir / "Caliper.app"
    shutil.copytree(app_bundle, staged_app, symlinks=True)

    resources_dir = staged_app / "Contents" / "Resources"
    py_dir = resources_dir / "python"
    py_dir.mkdir(parents=True, exist_ok=True)
    for stale in py_dir.glob("caliper-*.whl"):
        stale.unlink()

    shutil.copy2(wheel, py_dir / wheel.name)
    shutil.copy2(uv_lock, py_dir / "uv.lock")
    shutil.copy2(requirements_lock, py_dir / "requirements.lock")
    shutil.copy2(demos_json, resources_dir / DEMOS_JSON_NAME)

    bundled_installer = resources_dir / INSTALLER_NAME
    shutil.copy2(install_script, bundled_installer)
    os.chmod(bundled_installer, 0o755)

    if mnist_example_dir.is_dir():
        bundled_mnist = resources_dir / "examples" / "mnist"
        if bundled_mnist.exists():
            shutil.rmtree(bundled_mnist)
        bundled_mnist.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            mnist_example_dir,
            bundled_mnist,
            symlinks=False,
            ignore=shutil.ignore_patterns(".DS_Store", "__pycache__", "*.pyc", "build", "cmake-build-*"),
        )
    return staged_app


def _resign_and_verify(
    staged_app: Path,
    wheel: Path,
    cpp_dylibs: list[Path] | None = None,
) -> None:
    macos_dir = staged_app / "Contents" / "MacOS"
    caliper_bin = macos_dir / "caliper"
    mcp_bin = macos_dir / "caliper-mcp"
    if not caliper_bin.is_file():
        raise PackageError(f"staged bundle lacks Contents/MacOS/caliper: {staged_app}")

    _run(["/usr/bin/xattr", "-cr", str(staged_app)])

    if mcp_bin.is_file():
        _run(["/usr/bin/codesign", "--force", "--sign", "-", str(mcp_bin)])
    _run(["/usr/bin/codesign", "--force", "--sign", "-", str(caliper_bin)])
    _run(["/usr/bin/codesign", "--force", "--sign", "-", str(staged_app)])
    _run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(staged_app)])

    check_targets = [str(caliper_bin)]
    if mcp_bin.is_file():
        check_targets.append(str(mcp_bin))
    if cpp_dylibs:
        check_targets.extend(str(dylib) for dylib in cpp_dylibs)
    check_targets.append(str(wheel))
    _run(
        [
            sys.executable,
            str(CHECK_MACOS_MIN_SCRIPT),
            MACOS_MIN_VERSION,
            *check_targets,
        ],
        cwd=REPO_ROOT,
    )


def _create_and_sign_dmg(staged_app: Path, work_dir: Path, out_dir: Path) -> Path:
    dmg_stage = work_dir / "dmg-stage"
    if dmg_stage.exists():
        shutil.rmtree(dmg_stage)
    dmg_stage.mkdir(parents=True, exist_ok=True)

    _run(["/bin/cp", "-a", str(staged_app), str(dmg_stage / "Caliper.app")])
    os.symlink("/Applications", dmg_stage / "Applications")

    dmg_out = out_dir / DMG_NAME
    if dmg_out.exists():
        dmg_out.unlink()

    _run(
        [
            "/usr/bin/hdiutil",
            "create",
            "-volname",
            DMG_VOLUME_NAME,
            "-srcfolder",
            str(dmg_stage),
            "-ov",
            "-format",
            "UDZO",
            str(dmg_out),
        ]
    )
    _run(["/usr/bin/xattr", "-cr", str(dmg_out)])
    _run(
        [
            "/usr/bin/codesign",
            "--force",
            "--sign",
            "-",
            "--identifier",
            BUNDLE_IDENTIFIER,
            str(dmg_out),
        ]
    )
    _run(["/usr/bin/codesign", "--verify", "--verbose=2", str(dmg_out)])
    _run(["/usr/bin/hdiutil", "verify", str(dmg_out)])
    return dmg_out


def _emit_release_artifacts(
    stage_dir: Path,
    cpp_stage_dir: Path,
    work_dir: Path,
    wheel: Path,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    staged_app = stage_dir / "Caliper.app"
    _create_and_sign_dmg(staged_app, work_dir, out_dir)

    archive_path = out_dir / ARCHIVE_NAME
    tar_env = dict(os.environ)
    tar_env["COPYFILE_DISABLE"] = "1"
    _run(
        [
            "/usr/bin/tar",
            "-czf",
            str(archive_path),
            "-C",
            str(stage_dir),
            "Caliper.app",
        ],
        env=tar_env,
    )

    cpp_archive_path = out_dir / CPP_ARCHIVE_NAME
    _run(
        [
            "/usr/bin/tar",
            "-czf",
            str(cpp_archive_path),
            "-C",
            str(cpp_stage_dir),
            "caliper-cpp",
        ],
        env=tar_env,
    )

    installer_dest = out_dir / INSTALLER_NAME
    if INSTALL_SCRIPT_SRC.resolve() != installer_dest.resolve():
        shutil.copy2(INSTALL_SCRIPT_SRC, installer_dest)
    os.chmod(installer_dest, 0o755)

    wheel_dest = out_dir / wheel.name
    if wheel.resolve() != wheel_dest.resolve():
        shutil.copy2(wheel, wheel_dest)

    return write_sha256sums(
        out_dir,
        [DMG_NAME, ARCHIVE_NAME, CPP_ARCHIVE_NAME, INSTALLER_NAME, wheel.name],
    )


def package_release(
    *,
    out_dir: Path,
    app_bundle: Path | None = None,
    wheel: Path | None = None,
    cpp_prefix: Path | None = None,
    skip_wasm: bool = False,
    work_dir: Path | None = None,
    python_version: str = "3.12",
) -> Path:
    """Package Caliper.app, C++ package, wheel, installer, and SHA256SUMS into out_dir."""
    _validate_inputs(app_bundle, wheel, cpp_prefix)

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if work_dir is None:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="caliper-package-macos-")
            resolved_work = Path(tmp_ctx.name)
        else:
            resolved_work = work_dir.resolve()
            resolved_work.mkdir(parents=True, exist_ok=True)

        if wheel is None:
            _ensure_wasm_views(skip_wasm)

        cmake_build_dir: Path | None = None
        if app_bundle is not None:
            resolved_bundle = app_bundle.resolve()
        else:
            resolved_bundle = _build_app_bundle(
                resolved_work, include_cpp=(cpp_prefix is None)
            )
            cmake_build_dir = resolved_work / "cmake-package"

        staged_cpp = stage_cpp_package(
            resolved_work,
            build_dir=cmake_build_dir,
            cpp_prefix=cpp_prefix.resolve() if cpp_prefix is not None else None,
        )
        cpp_dylibs = _resign_and_verify_cpp_package(staged_cpp)

        resolved_wheel = (
            wheel.resolve()
            if wheel is not None
            else _build_wheel(resolved_work, python_version)
        )

        stage_dir = resolved_work / "stage"
        staged_app = stage_bundle(resolved_bundle, resolved_wheel, stage_dir)
        _resign_and_verify(staged_app, resolved_wheel, cpp_dylibs)

        resolved_out = out_dir.resolve()
        sums_path = _emit_release_artifacts(
            stage_dir,
            staged_cpp.parent,
            resolved_work,
            resolved_wheel,
            resolved_out,
        )
        print(f"package_macos: wrote release artifacts to {resolved_out}")
        print(f"package_macos: checksums written to {sums_path}")
        return sums_path
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package a distributable Apple Silicon macOS release directory."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help=(
            "Output directory for Caliper-macos-arm64.dmg, "
            "Caliper-macos-arm64.tar.gz, Caliper-cpp-macos-arm64.tar.gz, "
            "install.sh, wheel, and SHA256SUMS."
        ),
    )
    parser.add_argument(
        "--app-bundle",
        type=Path,
        default=None,
        help="Path to a prebuilt Caliper.app bundle (builds caliper-bundle if omitted).",
    )
    parser.add_argument(
        "--wheel",
        type=Path,
        default=None,
        help="Path to a prebuilt caliper-*.whl wheel (builds wheel via uv if omitted).",
    )
    parser.add_argument(
        "--cpp-prefix",
        type=Path,
        default=None,
        help=(
            "Path to a pre-installed Caliper C++ prefix (stages via "
            "cmake --install --component cpp from cmake-package if omitted)."
        ),
    )
    parser.add_argument(
        "--skip-wasm",
        action="store_true",
        help="Skip building WebAssembly views when they are absent from python/caliper/_web.",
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
            app_bundle=args.app_bundle,
            wheel=args.wheel,
            cpp_prefix=args.cpp_prefix,
            skip_wasm=args.skip_wasm,
            work_dir=args.work_dir,
            python_version=args.python,
        )
    except PackageError as exc:
        print(f"package_macos: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
