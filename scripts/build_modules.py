#!/usr/bin/env python3
"""Build the first-party compiled WebAssembly modules of UI pieces.

docs/development/ui-pieces.md ("Compiled Modules") describes the module ABI. Each entry below is a
Rust crate and the piece file that its module goes to. The crate pins its compiler in
rust-toolchain.toml. This script holds the only copy of the flags: the link flags of the module ABI
and path remapping, so the bytes do not depend on the checkout or the home folder.

    python3 scripts/build_modules.py            build and copy every module into its piece
    python3 scripts/build_modules.py --check    build and fail when a committed module differs
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = [
    # (crate folder, library name, piece file)
    ("examples/mnist/modules/umap", "caliper_umap",
     "examples/mnist/modules/live_umap/pieces/live_umap/1/modules/umap.wasm"),
]
TARGET = "wasm32-unknown-unknown"


def build(crate: Path, lib: str, target_dir: Path) -> bytes:
    sysroot = subprocess.run(["rustc", "--print", "sysroot"], cwd=crate, check=True,
                             capture_output=True, text=True).stdout.strip()
    cargo_home = os.environ.get("CARGO_HOME", str(Path.home() / ".cargo"))
    flags = [
        "-C", "link-arg=--import-memory",
        "-C", "link-arg=--max-memory=67108864",
        f"--remap-path-prefix={crate}=module",
        f"--remap-path-prefix={cargo_home}=cargo",
        f"--remap-path-prefix={sysroot}=rust",
    ]
    env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir), RUSTFLAGS=" ".join(flags))
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)  # it would override RUSTFLAGS
    subprocess.run(["cargo", "build", "--release", "--locked", "--target", TARGET], cwd=crate, env=env, check=True)
    return (target_dir / TARGET / "release" / f"{lib}.wasm").read_bytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail when a committed module differs from a build")
    ap.add_argument("--target-dir", type=Path, default=ROOT / "build" / "modules",
                    help="cargo's build folder (default: build/modules)")
    args = ap.parse_args()
    if shutil.which("cargo") is None:
        print("build_modules: cargo is not on PATH; install Rust with rustup", file=sys.stderr)
        return 2
    status = 0
    for crate, lib, piece_file in MODULES:
        data = build(ROOT / crate, lib, args.target_dir.resolve())
        dest = ROOT / piece_file
        if args.check:
            if not dest.is_file() or dest.read_bytes() != data:
                print(f"build_modules: {piece_file} differs from a build of {crate}; "
                      "run scripts/build_modules.py and commit it", file=sys.stderr)
                status = 1
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            print(f"build_modules: {piece_file} ({len(data)} bytes)")
    return status


if __name__ == "__main__":
    sys.exit(main())
