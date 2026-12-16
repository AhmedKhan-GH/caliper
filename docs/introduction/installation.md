---
kind: procedure
---

# Installation

This page covers packaged installation on Apple Silicon macOS and the CUDA producer on Linux aarch64. It also covers optional Python features, demo setup, removal, and source builds. Caliper includes two main parts:

1. **Caliper App** provides the native desktop application and **Caliper CLI**, which also serves **Caliper Web** through `caliper serve`.
2. User scripts import **Caliper Py** (`caliper`) to publish live tensors. When Caliper Py prepares a CUDA snapshot, the training thread can wait for copies to the CPU.

Every `caliper` subcommand runs through the app executable. The Caliper Py wheel installs the `caliper` Python package and **Caliper AI** (`caliper-agent`). The macOS wheel also includes **Caliper Viewer** (`caliper-viewer`). The Linux aarch64 training wheel includes the native network module `caliper._netio`.

## Packaged Install

Packaged releases target Apple Silicon Macs (macOS 14 Sonoma or later on `arm64`). Choose the disk image for most Macs, or use the install script for developers and CI.

### Disk Image

Install Caliper App from the Apple Silicon disk image:

1. Download `Caliper-macos-arm64.dmg` for Apple Silicon macOS (macOS 14 Sonoma or later on `arm64`) from the GitHub Releases page.
2. Open `Caliper-macos-arm64.dmg` and drag `Caliper.app` to `Applications`.
3. Open `Caliper.app` from `Applications`, and see [First Open Without Signing](#first-open-without-signing) if macOS shows a Gatekeeper notice.

### First-Launch Setup

On first open, Caliper App checks for the `caliper` command and the private Python environment. When either item is absent, Caliper App offers **First-Launch Setup** in its own interface:

- **`caliper` Command:** Links `~/.local/bin/caliper` to `Caliper.app/Contents/MacOS/caliper` and adds `~/.local/bin` to `PATH` in `~/.zprofile`. Plain text states each change before you confirm it.
- **Private Python Environment:** Creates a managed virtual environment for Python 3.12 in `~/Library/Application Support/Caliper/venv/` with `uv`, Caliper Py, and Caliper AI. It then offers optional Python features (**PyTorch**, **Examples**, **Interpretability**, and **Notebook Widgets**).

You can skip either step on first open and run it later in **Settings** (**⌘,**). Both steps run the bundled installer at `Caliper.app/Contents/Resources/install.sh` with `--cli-only` or `--runtime-only`, thus the disk image and the install script share one setup layout.

### Install Script

For developers and CI on Apple Silicon Macs, install the latest release with one command:

```sh
curl -fsSL https://github.com/sternbild-org/caliper/releases/latest/download/install.sh | sh
```

Pass `--from <path>` to install from a local release folder, a `.tar.gz` archive, or a `Caliper.app` bundle. Pass `--prefix <dir>` to place all installed files inside one folder. Pass `--cli-only` to link only `caliper` and update `PATH`. Pass `--runtime-only` to set up only the private Python environment.

```sh
sh install.sh --from <path>
sh install.sh --from <path> --prefix <dir>
sh /Applications/Caliper.app/Contents/Resources/install.sh --cli-only
sh /Applications/Caliper.app/Contents/Resources/install.sh --runtime-only
```

Run the install script again to upgrade in place with the same result. An upgrade keeps your workspace, databases, and settings in the [app-data folder](../reference/folders-and-environment.md#app-data-folder). Pass `--features <list>` (such as `--features torch,interp`) to add optional Python stacks after base setup. Pass `--no-modify-path` to leave `~/.zprofile` unchanged.

Pass `--demos <list>` (such as `--demos mnist,circuit-trace,stable-diffusion`) to install demos after base setup. When you pass `mnist`, the script installs the `examples` Python feature, while external demo IDs run `caliper demo install`. Add `--accept-license` to confirm external demo licenses without a prompt in scripts or CI. Add `--no-models` to skip model downloads for external demos.

```sh
sh install.sh --demos mnist,circuit-trace --accept-license
sh /Applications/Caliper.app/Contents/Resources/install.sh --runtime-only --demos circuit-trace --accept-license --no-models
```

| Component | Default Location | Prefix Location (`--prefix <dir>`) | Contents |
|---|---|---|---|
| **Caliper App** | `/Applications/Caliper.app` if `/Applications` is writable, else `~/Applications/Caliper.app` | `<prefix>/Applications/Caliper.app` | Bundle identifier `ai.caliperapp.caliper`. Holds `caliper`, `caliper-mcp`, house fonts, `Contents/PlugIns/`, and `Contents/Resources/install.sh`. |
| **Caliper CLI** | `~/.local/bin/caliper` | `<prefix>/bin/caliper` | Symlink to `Caliper.app/Contents/MacOS/caliper`, plus an idempotent `PATH` block in `~/.zprofile` when needed. |
| **Private Python Environment** | `~/Library/Application Support/Caliper/venv/` | `<prefix>/share/caliper/venv/` | Managed virtual environment for Python 3.12 built with `uv` (`~/Library/Application Support/Caliper/bin/uv`). Holds Caliper Py (with native extensions and WebAssembly views) and pinned dependencies for Caliper AI. |

## Linux CUDA Producer

On an NVIDIA DGX Spark, use DGX OS with its CUDA toolkit and driver. Install `uv`, Rust, and the build packages in [Linux Training Build](../development/setup-and-build.md#linux-training-build). Use a Caliper source checkout that contains this installer. On a fresh checkout, run `./init-submodules.sh` to prepare the submodules. The installer needs access to the build sources, Python package indexes, and the `uv` Python downloads.

In a private terminal on the Spark, change to the prepared checkout. Use a prefix that you own and reserve for this producer. Run this command to install Caliper Py and start MNIST on the GPU. Keep the output in this terminal because it includes a private stream link.

```sh
sh scripts/install.sh --linux-producer --prefix "$HOME/.local/caliper-producer" --demos mnist
```

The installer builds the Caliper Py wheel with `caliper._netio`. It installs the wheel and the CUDA 13.2 builds of Torch 2.15.0 and TorchVision 0.29.1 in a private Python 3.12 environment. On Linux, `--demos mnist` starts the producer only after installation succeeds. For installation alone, omit `--demos mnist`.

The example uses Caliper Py to send views to the Mac. Caliper C++ and a Linux viewer are unnecessary. The wheel includes Caliper Web's JavaScript bundles. Caliper Web uses its TypeScript views when the optional WebAssembly files are absent.

### CUDA MNIST Producer

The example downloads the MNIST data if the cache is empty. After it prints the link, it waits up to 120 seconds for a viewer. Training starts when a viewer connects.

Find the port in the link. In a Mac terminal, replace both instances of `8765` with that port and replace `ssh.example.invalid` with your SSH host.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 ssh.example.invalid
```

Keep the tunnel open. In Caliper App on the Mac, click **Attach Session**, paste the stream link, and select **Attach link**. To use Caliper Web, open the same link in a browser on the Mac. Keep the link out of shell commands and logs. See [Network Streams](../python/stream-links.md#stream-attachment).

To start another run without installation, use the private interpreter in the Spark terminal. Use the new link and its port for the next connection.

```sh
"$HOME/.local/caliper-producer/share/caliper/venv/bin/python" \
  -I -m caliper.examples.mnist --mode app --device cuda
```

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

To remove an optional Python feature from the private environment, run `caliper setup --remove <feature>`:

```sh
caliper setup --remove interp
caliper setup --remove examples notebook
```

Removal uninstalls the packages of each named feature and keeps any package that another installed feature still needs. If you remove `torch`, Caliper also removes `examples` and `interp` because both depend on PyTorch. See [`caliper setup`](../reference/cli.md#caliper-setup) for all options.

## Demo Setup

Caliper separates built-in demos from optional external demos, and thus the base install stays small. Built-in MNIST (`mnist`) ships inside Caliper App and needs only the `examples` Python feature (`caliper setup examples`). Optional external demos such as `circuit-trace` and `stable-diffusion` live in separate repositories and install on demand through `caliper demo`.

Open **Settings > Demos** to install an external demo and accept its model license.
Then return to Home and open the demo under **Projects**.
The row shows **Ready**, **Not installed**, **Needs model download**, **Installing**, or **Update required**.
If an installation differs from the registry pin or lacks launch files, click **Update** before launch.
Caliper opens the demo workspace, installs its pieces, and opens its default instrument.
Caliper App starts only the shipped MNIST demo, thus it starts no run of an installed demo. The Launch button opens the instrument and shows a notice with the path of the demo's script. Run that script with the Python of the demo's virtual environment, and Caliper App attaches to it.

**Stable Diffusion** opens **Model 3D**. Its script capture.py, in the scripts folder of the demo repository and run with the arguments `--live --with-daam --no-export` from that repository folder, captures all 51 U-Net evaluations with DAAM maps.
Open **Word Attribution** from **Instruments** during or after that capture to inspect the retained steps.
Both instruments share one capture in the workspace session.
**Fine-Tune** attaches to the run of the script finetune.py, in the caliper_diffusion package of the demo repository, with the arguments `--steps 200 --sample-every 50`.
Forking a run is not available in this version. The Training Debugger (M23) restores the scheduled fork at step 100.

Installed instruments have the **Demo** tag in the Instruments list.
Their runs use the demo's virtual environment, cache paths from `env.sh`, and license receipt from `demo.json`.
The first run downloads missing model files after license acceptance.
Circuit Trace still requires its repository CLI because its pinned revision has no instrument manifests or managed producer script.

The terminal provides a second way to list, install, update, and remove demos:

```sh
caliper demo list
caliper demo install circuit-trace
caliper demo install stable-diffusion --accept-license
caliper demo install circuit-trace --accept-license --no-models
caliper demo update circuit-trace
caliper demo update
caliper demo remove circuit-trace
```

External demos and their model weights carry separate licenses. In an interactive terminal, `caliper demo install` and `caliper demo update` print the license terms and ask for confirmation before downloads start. Pass `--accept-license` to confirm those terms in scripts or CI without a prompt. Pass `--no-models` to stop after repository checkout and environment setup, before model downloads start. Run `caliper demo update` to move an installed demo to the commit that the active Caliper version pins. Pass `<id>` to update one demo, or omit `<id>` to update every installed external demo.

You can also select demos at install time with `install.sh --demos <list>`. Pass `--accept-license` and `--no-models` with `--demos` for non-interactive setup in scripts or CI. Built-in `mnist` installs the `examples` Python feature, while external demo IDs install into `<app_data>/demos/<id>/`.

On macOS, each external demo installs into its own folder at `~/Library/Application Support/Caliper/demos/<id>/`. That path maps to `<app_data>/demos/<id>/` and follows `CALIPER_DATA_DIR` ([App-Data Folder](../reference/folders-and-environment.md#app-data-folder)). Each demo folder holds three isolated subdirectories:

- `repo/`: The demo repository at the commit that Caliper pins.
- `venv/`: An isolated virtual environment that `uv` builds with Caliper Py and the demo dependencies.
- `models/`: Model weights and caches, because Caliper points `HF_HOME` and `TORCH_HOME` to this directory.

Because every demo file stays inside `<app_data>/demos/<id>/`, `caliper demo remove <id>` deletes that folder and returns all disk space. See [`caliper demo`](../reference/cli.md#caliper-demo) for the complete command reference.

## First Open Without Signing

Caliper App and `Caliper-macos-arm64.dmg` carry ad-hoc code signatures (`codesign --sign -`). A notarized build with a Developer ID signature remains planned.

**Browser download (`.dmg` or `.tar.gz`):** Web browsers such as Safari and Chrome attach the `com.apple.quarantine` extended attribute to `Caliper-macos-arm64.dmg` and `Caliper-macos-arm64.tar.gz`. When you mount the quarantined disk image and copy `Caliper.app`, macOS preserves `com.apple.quarantine` on `Caliper.app`. The Apple policy scanner (`gktool scan`, exit code `70`) and `spctl` (`rejected`, exit code `3`) block the first launch. They reject the bundle because it lacks a Developer ID signature. On macOS 15 (Sequoia) and later, Finder Control-click -> Open no longer bypasses that check.

To open `Caliper.app` after you verify its `SHA256SUMS` digest:

1. Open `Caliper-macos-arm64.dmg` and drag `Caliper.app` to `Applications`.
2. Open `Caliper.app` from `Applications` once, then choose **Done** on the verification dialog.
3. Open **System Settings** and select **Privacy & Security**.
4. Scroll to **Security** and choose **Open Anyway** next to the `Caliper.app` message.
5. Choose **Open Anyway** in the confirmation sheet and authenticate with Touch ID or your macOS password.

**Script install (`curl`):** When `install.sh` downloads the release archive with `curl`, `curl` attaches no `com.apple.quarantine` attribute. On macOS, `gktool scan` allows the unquarantined ad-hoc `Caliper.app` to open directly from Finder, Spotlight, or the Dock.

## Uninstall

Disk-image and script installs share one uninstall rule. Both routes keep your user data unless you pass `--purge`.

**Without the original download (disk-image or script install):** Run the installer bundled inside `Caliper.app`:

```sh
sh /Applications/Caliper.app/Contents/Resources/install.sh --uninstall
```

If `Caliper.app` lives in `~/Applications`, run `sh ~/Applications/Caliper.app/Contents/Resources/install.sh --uninstall` instead.

**From the release script:** Run `--uninstall` directly from the release URL, or add `--prefix <dir>` for a prefix install:

```sh
curl -fsSL https://github.com/sternbild-org/caliper/releases/latest/download/install.sh | sh -s -- --uninstall
```

`--uninstall` removes `Caliper.app`, `~/.local/bin/caliper`, `~/Library/Caches/Caliper`, and the `# >>> caliper initialize >>>` block in `~/.zprofile`. It also removes the private runtime files (`bin/uv`, `python/`, `venv/`, and `wheels/`). It keeps every user file in the [app-data folder](../reference/folders-and-environment.md#app-data-folder), such as `workspace/`, `data/`, `demos/`, DuckDB databases, `artifacts/`, `imgui.ini`, and settings. When user files remain, the script prints the kept entries, the folder path, and the removal command.

To also delete the verified app-data folder and all user data inside it, add `--purge` to either route:

```sh
# From the bundled installer inside Caliper.app:
sh /Applications/Caliper.app/Contents/Resources/install.sh --uninstall --purge

# Or from the release script:
curl -fsSL https://github.com/sternbild-org/caliper/releases/latest/download/install.sh | sh -s -- --uninstall --purge
```

`--purge` requires `--uninstall` and deletes only folders that the script identifies as Caliper folders.

## Source Build

Contributors and Windows users build Caliper App and Caliper Py from a source checkout.

### Requirements

Caliper builds on macOS and Windows with standard native toolchains. Every platform requires Git, CMake 3.25 or later, Ninja, Python 3.12 or later, and Rust (`cargo` and `rustc`). Rust compiles the runtime WGSL compiler inside Caliper App and Caliper Py, because GPU programs compile while the app and script run.

macOS requires macOS 14 (Sonoma) or later on Apple Silicon, Xcode Command Line Tools, and the Metal compiler (`xcrun --find metal`). Windows requires Visual Studio 2022 (MSVC v143) in an x64 developer prompt and a Vulkan driver. An optional CUDA Toolkit enables CUDA tensor paths on Windows, while CMake fetches Vulkan headers, `volk`, and `glslang` automatically.

| Platform or Tool | Requirement | Purpose |
|---|---|---|
| macOS | macOS 14 (Sonoma) or later on Apple Silicon, Xcode Command Line Tools, Metal compiler | Native Metal backend and PyTorch MPS |
| Windows | Visual Studio 2022 (MSVC v143), Vulkan driver, optional CUDA Toolkit | Native Vulkan backend and optional CUDA interop |
| Build tools | Git, CMake 3.25 or later, Ninja | Submodules, CMake presets, and native builds |
| Python | Python 3.12 or later, `pip` or `uv` | Caliper Py and example scripts |
| Rust | `cargo` and `rustc` | Runtime WGSL compiler in Caliper App and Caliper Py |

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

### Caliper Py

Caliper Py builds from the repository root through `scikit-build-core` and `nanobind`. Activate a Python 3.12 or later virtual environment before you build or install. The macOS wheel builds `libcaliper` and DuckDB. The Linux wheel builds the native network sender. Both builds reuse the build directory at `build/<wheel-tag>`. For CUDA training on DGX Spark, see [Linux Training Build](../development/setup-and-build.md#linux-training-build).

To include prebuilt WebAssembly views for Caliper JS without Emscripten, run `scripts/fetch_wasm.py` before you build the wheel. That script uses only the Python standard library and copies three WebAssembly files into `python/caliper/_web/`.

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

The root `pyproject.toml` file splits optional Python dependencies by workflow, and base installs stay small. User extras cover PyTorch, shipped examples, Jupyter notebooks, interpretability tools, and Caliper AI. The `[test]` and `[docs]` extras serve **Contributors only** and never ship as user runtime dependencies.

| Extra | Audience | What It Adds | When to Install |
|---|---|---|---|
| `[torch]` | Users | PyTorch (`torch`) for tensor views and model hooks | Install when a script streams PyTorch tensors and PyTorch is absent |
| `[examples]` | Users | PyTorch (`torch`) and `torchvision` | Install to run `python -m caliper.examples.mnist` and other shipped examples |
| `[notebook]` | Users | `anywidget` interactive notebook widgets | Install to display Caliper JS views inside JupyterLab or notebook cells |
| `[interp]` | Users | PyTorch, Hugging Face libraries, `transformer-lens`, `sae-lens`, `nnsight`, and attribution packages | Install for mechanistic interpretability captures, dictionary queries, and attribution graphs |
| `[agent]` | Users | `pydantic-ai-slim[anthropic]`, `anthropic`, and `openai` for `caliper-agent` | Install to run Caliper AI from the command line |
| `[test]` | **Contributors only** | `pytest`, schema validators, `pyarrow`, agent test packages, and interpretability packages | Install in a contributor environment to run repository test suites |
| `[docs]` | **Contributors only** | Pinned MkDocs, Material theme, `mkdocstrings`, `ruff`, and `sternbild-docs` | Install in a separate contributor environment to build and check docs |

## Installation Check

Verify a packaged install from a terminal:

```sh
caliper info
"$(caliper setup --python)" -c "import caliper; print(caliper.__version__)"
```

From the repository root, run these commands to verify a source build of Caliper App.

```sh
./cmake-build-release/caliper info
python -c "import caliper; print(caliper.__version__)"
```

`caliper info` prints the Caliper App version, Instrument ABI epoch, Caliper SDK version, UI-stack hash, and available host services. The Python check prints the installed package version (`0.1.0`) and opens neither a window nor a GPU context.

For the Linux training build, activate the environment with the installed wheel. From outside the checkout, check that the package and native network module import successfully.

```sh
python -c "import caliper, caliper._netio; print(caliper.__version__)"
```

Use [Linux Training Build](../development/setup-and-build.md#linux-training-build) to check the installed C++ library and run the CUDA trainers with a subscriber.

For the complete generated catalog of shipped deliverables and pinned dependency versions, see [Packages and Dependencies](../reference/packages-and-dependencies.md).

## Windows Later

The packaged installer currently targets Apple Silicon macOS only. Caliper CLI commands such as `caliper setup` and the optional feature catalog stay platform-neutral, while Windows users build from source today. See section 8 of `design/windows-parity.md` for the planned Windows packaging, code signing, and installer design.
