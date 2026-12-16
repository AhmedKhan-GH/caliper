#!/usr/bin/env python3
"""Stage a Linux aarch64 desktop archive from local build outputs.

Build caliper and caliper-mcp with CALIPER_PACKAGE_BUILD=ON. Supply the
matching CPython 3.12 wheel with the native producer and WebAssembly views.
Use ELF search paths relative to $ORIGIN for any bundled libraries.
The package installer creates the private Python environment at the prefix.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

import wasm_views

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = REPO_ROOT / "src" / "builder" / "agent"


def require_aarch64_elf(path: Path) -> None:
    with path.open("rb") as binary:
        header = binary.read(20)
    # ELF64, little endian, EM_AARCH64 in e_machine.
    if (len(header) != 20 or not header.startswith(b"\x7fELF\x02\x01")
            or struct.unpack_from("<H", header, 18)[0] != 183):
        raise ValueError(f"expected a Linux aarch64 ELF file: {path}")


def wheel_web_assets(wheel: Path) -> dict[str, bytes]:
    fields = wheel.stem.rsplit("-", 3)
    if (wheel.suffix != ".whl" or not wheel.name.startswith("caliper-")
            or len(fields) != 4 or "cp312" not in fields[1].split(".")
            or not any(tag == "linux_aarch64"
                       or (tag.startswith("manylinux") and tag.endswith("_aarch64"))
                       for tag in fields[3].split("."))):
        raise ValueError(f"expected a Linux aarch64 Caliper wheel for CPython 3.12: {wheel}")

    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        for module in ("_netio", "_live", "_producer"):
            if not any(name.startswith(f"caliper/{module}.") and name.endswith(".so")
                       for name in names):
                raise ValueError(f"wheel lacks caliper.{module}: {wheel}")
        assets = {name: archive.read(f"caliper/_web/{name}") for name in wasm_views.FILES
                  if f"caliper/_web/{name}" in names}
    problems = wasm_views.problems(assets)
    if problems:
        raise ValueError(f"wheel WebAssembly views: {', '.join(problems)}")
    return assets


def stage_package(args: argparse.Namespace, stage: Path) -> None:
    assets = wheel_web_assets(args.wheel)
    bin_dir = stage / "bin"
    runtime = stage / "share" / "caliper"
    # The app starts each instrument in caliper-instrument-host from its own folder.
    for src, dst in ((args.app, bin_dir / "caliper"),
                     (args.app.parent / "caliper-instrument-host", bin_dir / "caliper-instrument-host"),
                     (args.mcp, bin_dir / "caliper-mcp"),
                     (args.uv, runtime / "bin" / "uv")):
        require_aarch64_elf(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        dst.chmod(0o755)

    if args.lib_dir is not None:
        for library in sorted(args.lib_dir.iterdir()):
            if ".so" not in library.suffixes:
                continue
            if library.is_symlink():
                target = library.readlink()
                if target != Path(target.name) or not library.is_file():
                    raise ValueError(f"expected a relative link to a sibling library: {library}")
            else:
                require_aarch64_elf(library)
            shutil.copy2(library, bin_dir / library.name, follow_symlinks=False)

    for name in ("fonts", "icons"):
        shutil.copytree(args.app.parent / "assets" / name, bin_dir / "assets" / name)
    instruments = args.instruments_dir or args.app.parent / "instruments"
    if args.instruments_dir is not None or instruments.exists():
        shutil.copytree(instruments, bin_dir / "instruments")
    else:
        (bin_dir / "instruments").mkdir()
    wasm_views.install(assets, [bin_dir / "web"])

    (runtime / "wheels").mkdir()
    shutil.copy2(args.wheel, runtime / "wheels" / args.wheel.name)
    for name in ("uv.lock", "requirements.lock"):
        shutil.copy2(AGENT_DIR / name, runtime / name)
    shutil.copy2(REPO_ROOT / "src" / "host" / "demos.gen.json", runtime / "demos.json")
    shutil.copytree(
        REPO_ROOT / "examples" / "mnist", runtime / "examples" / "mnist",
        ignore=shutil.ignore_patterns(".DS_Store", "__pycache__", "*.pyc", "build", "cmake-build-*"),
    )
    shutil.copy2(REPO_ROOT / "scripts" / "INSTALL-LINUX.md", stage / "INSTALL.md")
    installer = runtime / "install.sh"
    shutil.copyfile(REPO_ROOT / "scripts" / "install_linux_package.sh", installer)
    installer.chmod(0o755)
    (stage / "install.sh").symlink_to(installer.relative_to(stage))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True, help="Built caliper executable")
    parser.add_argument("--mcp", type=Path, required=True, help="Built caliper-mcp executable")
    parser.add_argument("--wheel", type=Path, required=True, help="Local Linux aarch64 Caliper wheel")
    parser.add_argument("--uv", type=Path, required=True, help="Local Linux aarch64 uv executable")
    parser.add_argument("--instruments-dir", type=Path, help="Built instruments, by default beside caliper")
    parser.add_argument("--lib-dir", type=Path, help="Shared libraries to stage beside caliper")
    parser.add_argument("--out-dir", type=Path, required=True, help="Release archive directory")
    args = parser.parse_args()

    try:
        with (REPO_ROOT / "registry" / "versions.toml").open("rb") as registry:
            version = tomllib.load(registry)["entries"]["product"]["value"]
        release = f"Caliper-{version}-linux-aarch64"
        args.out_dir.mkdir(parents=True, exist_ok=True)
        output = args.out_dir / f"{release}.tar.gz"
        with tempfile.TemporaryDirectory(prefix="caliper-package-", dir=args.out_dir) as work:
            stage = Path(work) / release
            stage_package(args, stage)
            archive_path = Path(work) / output.name
            with tarfile.open(archive_path, "w:gz") as archive:
                archive.add(stage, arcname=release)
            archive_path.replace(output)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"package_linux: {exc}", file=sys.stderr)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
