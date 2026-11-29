---
kind: procedure
---

# Installation

This page holds every user installation step for Caliper. A user installs two parts from a source checkout:

1. **Caliper App** provides the native desktop application and **Caliper CLI**, which also serves **Caliper Web** through `caliper serve`.
2. **Caliper Python** (`caliper`) provides the package that user scripts import to publish live tensors without a training stall.

Every `caliper` subcommand runs through the app executable. The Caliper Python wheel installs `caliper`, **Caliper Viewer** (`caliper-viewer`), and **Caliper Agent** (`caliper-agent`).

## Requirements

Caliper builds on macOS and Windows with standard native toolchains. Every platform requires Git, CMake 3.25 or later, Ninja, Python 3.12 or later, and Rust (`cargo` and `rustc`). Rust compiles the runtime WGSL compiler inside Caliper App and Caliper Python, because GPU programs compile while the app and script run.

macOS requires macOS 14 (Sonoma) or later on Apple Silicon, Xcode Command Line Tools, and the Metal compiler (`xcrun --find metal`). Windows requires Visual Studio 2022 (MSVC v143) in an x64 developer prompt and a Vulkan driver. An optional CUDA Toolkit enables CUDA tensor paths on Windows, while CMake fetches Vulkan headers, `volk`, and `glslang` automatically.

| Platform or Tool | Requirement | Purpose |
|---|---|---|
| macOS | macOS 14 (Sonoma) or later on Apple Silicon, Xcode Command Line Tools, Metal compiler | Native Metal backend and PyTorch MPS |
| Windows | Visual Studio 2022 (MSVC v143), Vulkan driver, optional CUDA Toolkit | Native Vulkan backend and optional CUDA interop |
| Build tools | Git, CMake 3.25 or later, Ninja | Submodules, CMake presets, and native builds |
| Python | Python 3.12 or later, `pip` or `uv` | Caliper Python and example scripts |
| Rust | `cargo` and `rustc` | Runtime WGSL compiler in Caliper App and Caliper Python |

## Caliper App

Initialize all third-party Git submodules from the repository root before the first configure. Run `./init-submodules.sh` on macOS or Git Bash, or run `init-submodules.bat` on Windows Command Prompt. Then configure and compile the `release` preset.

```sh
./init-submodules.sh
cmake --preset release
cmake --build --preset release
```

The built executable lands at `cmake-build-release/caliper` on macOS and `cmake-build-release\caliper.exe` on Windows. Use the `release-notorch` preset instead when you need only the app and no LibTorch instruments or torch tests. That preset sets `CALIPER_WITH_TORCH=OFF` and skips the LibTorch download.

```sh
cmake --preset release-notorch
cmake --build --preset release-notorch
```

Authors who build C++ instruments against Caliper SDK (`caliper-sdk`) install the `sdk` component into a local prefix.

```sh
cmake --install cmake-build-release --prefix "$HOME/caliper-sdk" --component sdk
```

## Caliper Python

Caliper Python builds from the repository root through `scikit-build-core` and `nanobind`. Activate a Python 3.12 or later virtual environment before you build or install. The first build compiles `libcaliper` and DuckDB into `build/<wheel-tag>`, and later builds reuse that build tree.

To include prebuilt WebAssembly views for Caliper Web without Emscripten, run `scripts/fetch_wasm.py` before you build the wheel. That script uses only the Python standard library and copies three WebAssembly files into `python/caliper/_web/`.

```sh
python scripts/fetch_wasm.py
```

Build a wheel with `uv` or install the package directly with `pip` from the repository root.

```sh
uv build --wheel
pip install dist/caliper-*.whl
```

To install directly from a source checkout, run `pip install .` or install editable with extras.

```sh
pip install .
pip install -e ".[examples]"
```

Select optional extras with bracket syntax, such as `pip install "caliper[examples]"` or `pip install "caliper[examples,notebook]"`.

## Optional Extras

The root `pyproject.toml` file splits optional Python dependencies by workflow, and base installs stay small. User extras cover PyTorch, shipped examples, Jupyter notebooks, interpretability tools, and Caliper Agent. The `[test]` and `[docs]` extras serve **Contributors only** and never ship as user runtime dependencies.

| Extra | Audience | What It Adds | When to Install |
|---|---|---|---|
| `[torch]` | Users | PyTorch (`torch`) for tensor views and model hooks | Install when a script streams PyTorch tensors and PyTorch is absent |
| `[examples]` | Users | PyTorch (`torch`) and `torchvision` | Install to run `python -m caliper.examples.mnist` and other shipped examples |
| `[notebook]` | Users | `anywidget` interactive notebook widgets | Install to display Caliper Web views inside JupyterLab or notebook cells |
| `[interp]` | Users | PyTorch, Hugging Face libraries, `transformer-lens`, `sae-lens`, `nnsight`, and attribution packages | Install for mechanistic interpretability captures, dictionary queries, and attribution graphs |
| `[agent]` | Users | `pydantic-ai-slim[anthropic]`, `anthropic`, and `openai` for `caliper-agent` | Install to run Caliper Agent from the command line |
| `[test]` | **Contributors only** | `pytest`, schema validators, `pyarrow`, agent test packages, and interpretability packages | Install in a contributor environment to run repository test suites |
| `[docs]` | **Contributors only** | Pinned MkDocs, Material theme, `mkdocstrings`, `ruff`, and `sternbild-docs` | Install in a separate contributor environment to build and check docs |

## Installation Check

Verify Caliper App and Caliper Python from the repository root before you run an example.

```sh
./cmake-build-release/caliper info
python -c "import caliper; print(caliper.__version__)"
```

`caliper info` prints the Caliper App version, Instrument ABI epoch, Caliper SDK version, UI-stack hash, and available host services. The Python check prints the installed package version (`0.1.0`) and opens neither a window nor a GPU context.

For the complete generated catalog of shipped deliverables and pinned dependency versions, see [Packages and Dependencies](../reference/packages-and-dependencies.md).
