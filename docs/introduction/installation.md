---
kind: procedure
---

# Installation

This page covers packaged installation on Apple Silicon macOS, optional Python features, removal, and source builds for contributors and Windows users. Caliper includes two main parts:

1. **Caliper App** provides the native desktop application and **Caliper CLI**, which also serves **Caliper Web** through `caliper serve`.
2. **Caliper Python** (`caliper`) provides the package that user scripts import to publish live tensors without a training stall.

Every `caliper` subcommand runs through the app executable. The Caliper Python wheel installs `caliper`, **Caliper Viewer** (`caliper-viewer`), and **Caliper Agent** (`caliper-agent`).

## Packaged Install

On Apple Silicon Macs (macOS 14 Sonoma or later on `arm64`), install the latest release with one command:

```sh
curl -fsSL https://github.com/AhmedKhan-GH/caliper/releases/latest/download/install.sh | sh
```

To install from a local or draft release folder, a `.tar.gz` archive, or a `Caliper.app` bundle, pass `--from`. To keep all installed files inside one folder, pass `--prefix`.

```sh
sh install.sh --from <dir>
sh install.sh --from <dir> --prefix <dir>
```

Run the install script again to upgrade in place with the same result. An upgrade keeps your workspace, databases, and settings in the app-data folder. Pass `--features <list>` (for example, `--features torch,interp`) to add optional Python stacks after base setup, or pass `--no-modify-path` to leave `~/.zprofile` unchanged.

| Component | Default Location | Prefix Location (`--prefix <dir>`) | Contents |
|---|---|---|---|
| **Caliper App** | `/Applications/Caliper.app` if `/Applications` is writable, else `~/Applications/Caliper.app` | `<prefix>/Applications/Caliper.app` | Bundle identifier `ai.caliperapp.caliper`. Holds `caliper`, `caliper-mcp`, house fonts, and `Contents/PlugIns/`. |
| **Caliper CLI** | `~/.local/bin/caliper` | `<prefix>/bin/caliper` | Symlink to `Caliper.app/Contents/MacOS/caliper`, plus an idempotent `PATH` block in `~/.zprofile` when needed. |
| **Private Python Environment** | `~/Library/Application Support/Caliper/venv/` | `<prefix>/share/caliper/venv/` | Managed Python 3.12 virtual environment built with `uv` (`~/Library/Application Support/Caliper/bin/uv`). Holds Caliper Python (with native extensions and WebAssembly views) and pinned Caliper Agent dependencies. |

## Feature Setup

The base install stays small and adds optional Python stacks on demand into the private environment. Install features from Caliper CLI or inside Caliper App Settings (**⌘,** -> **Python Features** -> **Install**).

```sh
caliper setup examples
caliper setup torch interp notebook
caliper setup --list
caliper setup --python
```

Four optional features are available:

- `torch`: PyTorch tensor streaming and model hooks.
- `examples`: PyTorch and `torchvision` for shipped training examples.
- `interp`: TransformerLens, SAELens, `nnsight`, and `circuit-tracer` for mechanistic interpretability.
- `notebook`: Interactive Jupyter and notebook widgets (`anywidget`).

`caliper setup --python` prints the managed interpreter path, thus user scripts can run directly in that environment:

```sh
"$(caliper setup --python)" -m caliper.examples.mnist
```

## First Open Without Signing

Caliper App currently carries an ad-hoc code signature (`codesign --sign -`). A Developer ID signed and notarized build remains planned.

When `install.sh` downloads `Caliper-macos-arm64.tar.gz` with `curl`, `curl` attaches no `com.apple.quarantine` extended attribute. On macOS, `syspolicyd` (`gktool scan`) lets the ad-hoc signed `Caliper.app` open directly from Finder, Spotlight, or the Dock with no Gatekeeper block.

When a person downloads `Caliper-macos-arm64.tar.gz` in a web browser, such as Safari or Chrome, the browser attaches `com.apple.quarantine` to the archive and bundle. On macOS 15 (Sequoia) and later, Gatekeeper blocks the first launch of a quarantined ad-hoc bundle. Finder Control-click -> Open no longer bypasses that prompt. To allow a browser download after you verify the `SHA256SUMS` digest:

1. Try to open `Caliper.app` once.
2. Open **System Settings** and select **Privacy & Security**.
3. Choose **Open Anyway** next to the Caliper message.

## Uninstall

Remove a packaged install while you keep your user data with `--uninstall`:

```sh
curl -fsSL https://github.com/AhmedKhan-GH/caliper/releases/latest/download/install.sh | sh -s -- --uninstall
```

You can also run a local copy with `sh install.sh --uninstall`, or add `--prefix <dir>` for a prefix install.

`--uninstall` removes `Caliper.app`, the `caliper` CLI symlink, `~/Library/Caches/Caliper`, and the `# >>> caliper initialize >>>` block in `~/.zprofile`. It also removes the private runtime files (`bin/uv`, `python/`, `venv/`, and `wheels/`). It keeps every other file in the [app-data folder](../reference/folders-and-environment.md#app-data-folder), such as `workspace/`, `data/`, DuckDB databases, `artifacts/`, `imgui.ini`, and settings. When user files remain, the script prints the kept entries, their folder path, and the command that deletes them.

To remove Caliper together with the whole app-data folder and all user data inside it, add `--purge`:

```sh
curl -fsSL https://github.com/AhmedKhan-GH/caliper/releases/latest/download/install.sh | sh -s -- --uninstall --purge
```

`--purge` requires `--uninstall` and deletes only folders that the script identifies as Caliper folders.

## Source Build

Contributors and Windows users build Caliper App and Caliper Python from a source checkout.

### Requirements

Caliper builds on macOS and Windows with standard native toolchains. Every platform requires Git, CMake 3.25 or later, Ninja, Python 3.12 or later, and Rust (`cargo` and `rustc`). Rust compiles the runtime WGSL compiler inside Caliper App and Caliper Python, because GPU programs compile while the app and script run.

macOS requires macOS 14 (Sonoma) or later on Apple Silicon, Xcode Command Line Tools, and the Metal compiler (`xcrun --find metal`). Windows requires Visual Studio 2022 (MSVC v143) in an x64 developer prompt and a Vulkan driver. An optional CUDA Toolkit enables CUDA tensor paths on Windows, while CMake fetches Vulkan headers, `volk`, and `glslang` automatically.

| Platform or Tool | Requirement | Purpose |
|---|---|---|
| macOS | macOS 14 (Sonoma) or later on Apple Silicon, Xcode Command Line Tools, Metal compiler | Native Metal backend and PyTorch MPS |
| Windows | Visual Studio 2022 (MSVC v143), Vulkan driver, optional CUDA Toolkit | Native Vulkan backend and optional CUDA interop |
| Build tools | Git, CMake 3.25 or later, Ninja | Submodules, CMake presets, and native builds |
| Python | Python 3.12 or later, `pip` or `uv` | Caliper Python and example scripts |
| Rust | `cargo` and `rustc` | Runtime WGSL compiler in Caliper App and Caliper Python |

### Caliper App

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

### Caliper Python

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

### Optional Extras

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

Verify a packaged install from a terminal:

```sh
caliper info
"$(caliper setup --python)" -c "import caliper; print(caliper.__version__)"
```

Verify a source build from the repository root before you run an example:

```sh
./cmake-build-release/caliper info
python -c "import caliper; print(caliper.__version__)"
```

`caliper info` prints the Caliper App version, Instrument ABI epoch, Caliper SDK version, UI-stack hash, and available host services. The Python check prints the installed package version (`0.1.0`) and opens neither a window nor a GPU context.

For the complete generated catalog of shipped deliverables and pinned dependency versions, see [Packages and Dependencies](../reference/packages-and-dependencies.md).

## Windows Later

The packaged installer currently targets Apple Silicon macOS only. Caliper CLI commands such as `caliper setup` and the optional feature catalog stay platform-neutral, while Windows users build from source today. See section 8 of `design/windows-parity.md` for the planned Windows packaging, code signing, and installer design.
