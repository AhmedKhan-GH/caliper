# Setup and Build

This guide takes a contributor from a fresh clone through every Caliper build target. It covers submodules, toolchains, CMake presets, Caliper Py extensions, Caliper JS bundles, WebAssembly views, shader generation, reference generators, and local documentation builds.

## Submodule Setup

Caliper stores third-party C++ libraries as Git submodules under `third_party/`. Run `./init-submodules.sh` on macOS, Linux, or Git Bash instead of `git submodule update`. On Windows Command Prompt, run `init-submodules.bat`.

Plain `git submodule update` stops at the first submodule whose pinned commit is absent from its upstream remote. Both setup scripts update each submodule in turn. When a pinned commit is unavailable, each script falls back to the remote default branch.

Run either script once on a fresh clone. Both scripts delete `third_party/` and local build folders (`cmake-build-debug`, `cmake-build-release`, and `build`). They then restore tracked files under `third_party/`, such as `third_party/stb/`, and initialize every submodule. To fetch one submodule later without a wipe, run `git submodule update --init --recursive <submodule-path>`.

```sh
# macOS, Linux, or Git Bash
./init-submodules.sh
```

```bat
REM Windows Command Prompt
init-submodules.bat
```

## Toolchains and Dependencies

Caliper builds native C++ and Objective-C++ binaries, Python extensions, Rust shader tools, TypeScript bundles, and WebAssembly views. Each build target reads pinned versions from `CMakeLists.txt`, `cmake/Dependencies.cmake`, `.gitmodules`, `pyproject.toml`, `web/package.json`, and `web/wasm/emscripten-version.txt`. See [Packages and Dependencies](../reference/packages-and-dependencies.md) for the complete generated pin table.

### Native Toolchains

Every platform requires Git, CMake 3.25 or later, Ninja, and a C++20 compiler. A manual configure without presets accepts CMake 3.20, but `CMakePresets.json` uses Ninja and requires CMake 3.25 or later. Caliper App targets (`caliper` and `caliper_host_lib`) compile as C++20, while portable libraries (`caliper_net`, `caliper_gfx`, `caliper_scene`, and `src/builder/`) compile as C++17.

On macOS, build on macOS 14 (Sonoma) or later on Apple Silicon with Xcode, Command Line Tools, and `xcrun --find metal`. Every Apple binary targets macOS 14.0 (`cmake/CaliperMacOSTarget.cmake`). Set `-DCMAKE_OSX_DEPLOYMENT_TARGET=<version>` or `MACOSX_DEPLOYMENT_TARGET` to choose a different minimum version.

On Windows, build from an x64 Visual Studio 2022 (MSVC v143) developer command prompt. Install a CUDA Toolkit to compile CUDA paths and download a CUDA LibTorch archive. Without a CUDA Toolkit, CMake turns `USE_CUDA` off and uses CPU LibTorch. No preinstalled `Vulkan-Headers` package is necessary because CMake fetches `Vulkan-Headers`, `volk`, and `glslang`. At run time, the app loads the Vulkan loader (`vulkan-1.dll`) through `volk`.

On Linux aarch64, use the [Linux Training Build](#linux-training-build) for Caliper Py and the C++ sending library. This build supports headless training with CUDA.

### Language and Browser Toolchains

Language, shader, and browser builds require extra toolchains beside the C++ compiler. Rust (`cargo` and `rustc`) builds `tools/shaders/caliper-wgsl/` when `CALIPER_WGSL_FROM_SOURCE=ON` and compiles `tools/shaders/naga-driver/` for shader generation. Both Rust crates pin Naga `30.0.2` (`tools/shaders/caliper-wgsl/prebuilt.cmake`). Pass `-DCALIPER_WGSL_FROM_SOURCE=OFF` to build Caliper App without Rust.

Python 3.12 or later (`pyproject.toml`) and `uv` run Python tests, build scripts, reference generators, and documentation checks. Node.js (CI uses Node 26 in `.github/workflows/web.yml`) and `npm` build `web/` with `esbuild` 0.28.2, TypeScript 7.0.2, and Playwright 1.65.0 (`web/package.json`). Emscripten `6.0.13` (`web/wasm/emscripten-version.txt`) compiles the WebAssembly views under `web/wasm/`.

| Tool or Runtime | Minimum or Pin | Scope |
|---|---|---|
| CMake | 3.25 or later (3.20 without presets) | Caliper App, Caliper SDK, headless builder, and Caliper Py extensions |
| Ninja | Current release | Preset build generator and WebAssembly build |
| Xcode and Metal | macOS 14.0 or later on Apple Silicon | Native macOS app, Metal renderer, and MPS |
| Visual Studio 2022 | MSVC v143, x64 developer prompt | Native Windows app and Vulkan backend |
| Python and `uv` | Python 3.12 or later | Caliper Py, scripts, tests, and docs |
| Rust (`cargo`, `rustc`) | Stable toolchain | Runtime WGSL library and Naga shader generator |
| Node.js and `npm` | Node 26 in CI | Caliper JS bundles and Playwright suites |
| Emscripten | `6.0.13` (`web/wasm/emscripten-version.txt`) | WebAssembly views for Caliper JS |
| LibTorch | `2.5.1` (`cmake/Dependencies.cmake`, `registry/versions.toml`) | Instruments and torch adapter tests |

### Python Environments

Users who want to install Caliper Py and optional extras follow [Installation](../introduction/installation.md). Contributors declare all Python dependencies and extras in the root `pyproject.toml` file. See [Packages and Dependencies](../reference/packages-and-dependencies.md) for the complete generated list.

Create a Python 3.12 virtual environment at the repository root with `uv`. Install the base packages and the `[test]` extra from `pyproject.toml`, which covers both `[agent]` and `[interp]`. Add `torchvision` and `nanobind` for native extensions and MNIST acceptance suites:

```sh
uv venv --python 3.12 .venv
python3 - <<'PY'
import subprocess, tomllib
with open("pyproject.toml", "rb") as f:
    proj = tomllib.load(f)["project"]
deps = [*proj["dependencies"], *proj["optional-dependencies"]["test"], "torchvision", "nanobind"]
subprocess.check_call(["uv", "pip", "install", "--python", ".venv/bin/python", "--compile-bytecode", *deps])
PY
```

The `--compile-bytecode` option makes `uv` compile `.pyc` files at install, as `pip` does by default, so the first import of each package does not compile it.

The root `pyproject.toml` defines `[test]`, `[agent]`, `[interp]`, and `[docs]` extras for contributor workflows. Keep `[docs]` in a separate virtual environment (`.docs-venv`) to isolate documentation checks from PyTorch and C++ builds.

## CMake Presets and Options

`CMakePresets.json` defines three presets for optimized, debug, and torch-free builds. Every preset selects Ninja, sets `BUILD_TESTS=ON`, and enables `CALIPER_WGSL_FROM_SOURCE=ON`.

| Preset | Build Directory | Build Type | Key Preset Overrides |
|---|---|---|---|
| `release` | `cmake-build-release` | `Release` | `BUILD_TESTS=ON`, `CALIPER_WGSL_FROM_SOURCE=ON` |
| `debug` | `cmake-build-debug` | `Debug` | `BUILD_TESTS=ON`, `CALIPER_WGSL_FROM_SOURCE=ON` |
| `release-notorch` | `cmake-build-notorch` | `Release` | `CALIPER_WITH_TORCH=OFF`, `USE_CUDA=OFF`, `BUILD_TESTS=ON`, `CALIPER_WGSL_FROM_SOURCE=ON` |

Configure and build the release target from the repository root. On macOS the binary lands at `cmake-build-release/caliper`, and on Windows it lands at `cmake-build-release\caliper.exe`.

```sh
cmake --preset release
cmake --build --preset release
```

The core build compiles no instruments by default. External C++ instruments build against an installed Caliper SDK (`cmake --install cmake-build-release --prefix <prefix> --component sdk`), as [Hello World](../instruments/hello-world.md) and [Caliper SDK Package](../instruments/sdk-package.md) describe. Set `CALIPER_BUILD_INSTRUMENTS=ON` to compile `examples/hello_world` and (with LibTorch) `examples/mnist` inside the core build.

| Option | Default | Effect |
|---|---|---|
| `CALIPER_WGSL_FROM_SOURCE` | `OFF` (`ON` in presets) | Builds `caliper_wgsl` with `cargo` via `tools/shaders/caliper-wgsl/build_library.py` |
| `CALIPER_WGSL_LIBRARY` | Empty | Uses a prebuilt `libcaliper_wgsl.a` or `caliper_wgsl.lib` directly |
| `CALIPER_WGSL_DOWNLOAD` | `OFF` | Downloads the SHA-256 pinned `caliper_wgsl` archive from `CALIPER_WGSL_URL` |
| `CALIPER_WITH_BUILDER` | `ON` (`OFF` on Windows) | Builds `src/builder/`, Caliper MCP (`caliper-mcp`), builder UI, and DuckDB `json` extension |
| `CALIPER_BUILD_PYTHON` | `OFF` | Builds the nanobind Caliper Py extensions under `python/` |
| `CALIPER_BUILD_INSTRUMENTS` | `OFF` | Builds `examples/hello_world` and (with LibTorch) `examples/mnist` in the core tree |
| `CALIPER_WITH_TORCH` | `ON` (`OFF` in `release-notorch`) | Resolves LibTorch 2.5.1 for instruments, Caliper SDK metadata, and Torch tests by default |
| `CALIPER_TORCH_DIR` | Empty (or env var) | Uses a local LibTorch root or CMake prefix and skips the shared-cache download |
| `CALIPER_LIBTORCH_CACHE_DIR` | `~/.cache/caliper/libtorch` (or env var) | Sets the shared LibTorch cache folder across checkouts and worktrees |
| `CALIPER_BUILD_VIEWER` | `ON` | Builds Caliper Viewer (`caliper-viewer`) on macOS |
| `CALIPER_BUILD_EXAMPLES` | `ON` | Builds `examples/embed_host` |
| `CALIPER_STATIC_CRT` | `OFF` | Uses MSVC `/MT` instead of the default dynamic `/MD` runtime |
| `USE_CUDA` | `ON` | Enables CUDA support when a toolkit exists (turns `OFF` otherwise) |
| `USE_MPS` | `ON` on macOS with Metal | Enables Apple Silicon MPS support |
| `BUILD_TESTS` | `OFF` (`ON` in presets) | Registers the doctest, Python, and boundary suites in CTest |
| `CALIPER_BUILDER_TEST_PYTHON` | Auto-detected | Python interpreter for loader, session, and Caliper AI (`caliper-agent`) tests |
| `CALIPER_ACCEPTANCE_PYTHON` | Empty | Python interpreter with `torch` and Caliper Py for acceptance and runner tests |

When `CALIPER_BUILDER_TEST_PYTHON` is empty, `src/builder/CMakeLists.txt` probes `src/builder/agent/.venv`, `.venv`, and `CALIPER_ACCEPTANCE_PYTHON` in order. It selects the first interpreter that imports `numpy`, `pydantic_ai`, `anthropic`, `openai`, `pytest`, and `acp.schema`. When you pass `-DCALIPER_BUILDER_TEST_PYTHON` explicitly, CMake stops at configure time if any package is absent. Pass both variables together to match the macOS CI lane.

```sh
cmake --preset release \
  -DCALIPER_ACCEPTANCE_PYTHON="$PWD/.venv/bin/python" \
  -DCALIPER_BUILDER_TEST_PYTHON="$PWD/.venv/bin/python"
cmake --build --preset release
```

### LibTorch Cache and FetchContent Pins

The `caliper` executable, `libcaliper`, and `embed_host` never link LibTorch. Targets such as `mnist_train`, Torch tests, and C++ instruments that use Torch link it.

LibTorch 2.5.1 is the default archive version. An explicit prefix can supply a different version. When `CALIPER_WITH_TORCH=ON`, `cmake/Dependencies.cmake` resolves LibTorch `2.5.1` in a fixed order:

1. **`CALIPER_TORCH_DIR`:** Set this CMake cache variable or environment variable to use a local LibTorch prefix and skip all downloads. It accepts a LibTorch root, `torch.utils.cmake_prefix_path` from pip, a conda prefix, or a source build.
2. **Shared cache:** Otherwise, CMake downloads the archive once into `~/.cache/caliper/libtorch/<version>-<platform>-<flavor>`. Set `CALIPER_LIBTORCH_CACHE_DIR` as a CMake cache variable or environment variable to move the cache root.
3. **Linux aarch64:** PyTorch publishes no pinned LibTorch archive for Linux aarch64. Set `CALIPER_TORCH_DIR` to the prefix of a PyTorch wheel or source build, or set `CALIPER_WITH_TORCH=OFF`.

CMake checks `share/cmake/Torch/TorchConfig.cmake` before it downloads. A directory lock (`file(LOCK ... DIRECTORY)`) prevents races across parallel configures, and extraction stages into a temporary folder before rename. CMake verifies SHA-256 digests on macOS arm64, Windows Release CPU, and Linux CPU archives.

| Platform | Archive Selection | Cache Entry |
|---|---|---|
| macOS (Apple Silicon) | Prebuilt `libtorch-macos-arm64-2.5.1.zip` with MPS support | `2.5.1-macos-arm64-cpu/` |
| Windows | Separate Release or Debug zip for the selected CUDA or CPU variant | `2.5.1-win-x64-<variant>-release/` or `2.5.1-win-x64-<variant>-debug/` |
| Linux (x86_64) | Prebuilt C++11 runtime CPU or CUDA zip | `2.5.1-linux-x86_64-<variant>/` |
| Linux (aarch64) | No prebuilt zip. Pass a pip wheel or source build through `CALIPER_TORCH_DIR`. | None |

With `USE_CUDA=ON`, `cmake/Dependencies.cmake` matches the CUDA Toolkit version to a LibTorch archive. CUDA 12.4 or newer selects `cu124`, 12.1 or newer selects `cu121`, and 11.8 or newer selects `cu118`. Any older toolkit falls back to `cpu` and sets `USE_CUDA=OFF`. Each variant and Windows build type uses its own cache entry, thus variant switches reuse or fetch without folder deletion.

CMake fetches extra source packages with `FetchContent` at configure time: `doctest` (`v2.4.11`), `tomlplusplus` (`v3.4.0`), `nlohmann_json` (`v3.11.3` with the builder), and `luau` (`0.748` for UI pieces and `web/wasm`). On Windows, `cmake/Dependencies.cmake` also fetches `zlib` (`v1.3.1`), static `curl` (`8.11.1` with Schannel TLS), and `Vulkan-Headers`, `volk`, and `glslang` at `vulkan-sdk-1.3.290.0`.

`cmake/SternbildTokens.cmake` fetches the Sternbild design token package (`packages/sternbild-tokens-c`), pinned to tag `design-v2.1.0` and commit `2ee7639ff8fb3cd0e0d7a846826f92e58e90fb99`. CMake downloads the archive of that commit and checks its SHA-256 hash, which `cmake/Dependencies.cmake` holds. It provides `sternbild::tokens` plus the house fonts. Later configures of the build directory reuse the unpacked copy offline. For an offline initial configure, pass `-DFETCHCONTENT_SOURCE_DIR_STERNBILD_TOKENS=<path>` to a local checkout at that exact commit.

Every `FetchContent` download is an archive with a hash. To share the archives between build directories, set the environment variable or CMake variable `CALIPER_SOURCE_CACHE_DIR` to a folder. CMake then downloads each archive once into that folder and every build directory unpacks it from there. CI sets this variable. It is optional and has no default.

## Caliper Py Extensions and Caliper Viewer

On macOS, the wheel includes `_native`, `_live`, `_netio`, `_producer`, and `caliper/bin/caliper-viewer`. Each extension exports only its `_PyInit_*` symbol to prevent static DuckDB symbol collisions with other wheels.

The Linux wheel includes `_netio` for network streams, `_live` for local sessions, and `_producer` for headless GPU programs. It also includes the Python modules, the MNIST example, the Caliper JS bundles, and the agent's JSON data files. Both wheels include the optional WebAssembly views when those files are present at build time.

Use `scripts/build_netio.py` to build `caliper._netio` on its own during work on `caliper.serve()` or `src/host/net/`. The script configures `python/netio/CMakeLists.txt`, compiles `python/src/_netio.cpp` and `caliper_net` in seconds without DuckDB, and copies `_netio` into `python/caliper/` and any installed package. Pass `--asan` for an AddressSanitizer debug build.

```sh
.venv/bin/python scripts/build_netio.py
```

`pyproject.toml` builds wheels through `scikit-build-core` in a persistent `build/{wheel_tag}` directory. It configures with `CALIPER_WITH_BUILDER=ON`, `CALIPER_WITH_TORCH=OFF`, and `BUILD_TESTS=OFF`. The Linux wheel also sets `CALIPER_WITH_SECRET_SERVICE=OFF`. Its modules have no key store, thus the wheel needs no libsecret headers. The Linux build also needs `CALIPER_WITH_VULKAN=ON` and the WGSL compiler. Both are on by default for this wheel. On macOS, the build also compiles DuckDB and the dependencies of the Metal extensions.

On macOS, run `scripts/py_stage.sh` to stage the extensions and `caliper-viewer` from a CMake build directory. The script creates symlinks to `python/caliper/*.py` and the binaries inside `<build-dir>/py/caliper`.

```sh
cmake --preset release-notorch -DCALIPER_BUILD_PYTHON=ON -DPython_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build --preset release-notorch --target _native _live _netio _producer caliper-viewer
scripts/py_stage.sh cmake-build-notorch
PYTHONPATH=cmake-build-notorch/py .venv/bin/python -c "import caliper"
```

When you need `_producer` beside a full `release` build, configure a second persistent folder (`cmake-build-python`). Pass `-DCALIPER_WITH_TORCH=OFF`, `-DCALIPER_BUILD_PYTHON=ON`, and `-DCALIPER_WGSL_LIBRARY="$PWD/cmake-build-release/caliper-wgsl/source/lib/libcaliper_wgsl.a"`. That separate directory leaves `cmake-build-release` untouched, avoids a second Cargo build of `caliper_wgsl`, and preserves DuckDB objects across builds. Copy `_producer`, `_native`, and `_live` into `python/caliper/` beside `_netio` to test with `PYTHONPATH=python`. See [Caliper Py Reference](../python/caliper-lib-api.md) and [Testing](testing.md) for Python test commands.

## Linux Training Build

On the NVIDIA DGX Spark, use the CUDA toolkit and driver that ship with DGX OS. The training build uses CMake 3.25 or later and Ninja. On Linux, CMake uses an archive rescan group for DuckDB when the linker supports it. On Ubuntu 24.04, install the build packages, including the X11, Wayland, and OpenGL headers that the GLFW configuration uses.

```sh
sudo apt-get install build-essential cmake ninja-build git pkg-config \
  python3-dev zlib1g-dev libcurl4-openssl-dev libssl-dev libgl-dev \
  libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev \
  libwayland-dev wayland-protocols libxkbcommon-dev \
  libsecret-1-dev
```

The agent key store uses the headers of libsecret 0.19 or later from `libsecret-1-dev`. The app loads libsecret at run time when the system has it. Configure with `-DCALIPER_WITH_SECRET_SERVICE=OFF` to build without libsecret, and the app then keeps no key.

Only the `builder_agent_secret_service` test needs the `gnome-keyring` and `dbus-daemon` packages. If either daemon is missing at configuration time, CTest reports this test as skipped. With `CALIPER_WITH_SECRET_SERVICE=OFF`, CMake omits this test. The `builder_agent` tests run in both builds.

Install Rust and `uv` and make both tools available on your path. Create a Python 3.12 environment after you initialize the submodules on a fresh checkout.

The installed wheel metadata confirms the tested versions and platform. The CPython 3.12 wheels for aarch64 use Torch `2.15.0+cu132` and TorchVision `0.29.1+cu132`. The same Torch install supplies the CMake package for the C++ trainer. See the [Torch](https://download.pytorch.org/whl/cu132/torch/) and [TorchVision](https://download.pytorch.org/whl/cu132/torchvision/) wheel indexes.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu132 \
  torch==2.15.0+cu132 torchvision==0.29.1+cu132
uv build --wheel
uv pip install dist/caliper-*.whl
```

Check the three native modules in the installed wheel. This command does not need a display.

```sh
python -I -c "from caliper import _netio, _live, _producer; print(_producer.ABI_VERSION)"
```

The producer reports ABI 6. For GPU programs, install a Vulkan driver for the CUDA device. See [Linux CUDA Inputs](../agents/gpu-programs.md#linux-cuda-inputs) for the memory requirements.

The Python and C++ commands below use the settings from the measured MNIST runs on the NVIDIA GB10. Each run uses 80 steps, a probe every five steps, and a pace of 0.05 seconds. Python holds in the optimizer pre-hook before the weight update. C++ sleeps after each step.

Run the installed example from a directory outside the checkout. It downloads the MNIST data if necessary. In `--mode app`, the trainer waits for a viewer.

```sh
python -m caliper.examples.mnist --mode app --device cuda \
  --steps 80 --probe-every 5 --pace 0.05
```

Open the private stream link from the trainer's terminal in a browser on the same machine. Check that `embedding` shows a scatter plot colored by digit class and that the trainer prints `done`. Keep the link out of shell arguments and shared logs. Use `--mode none` to train without a viewer.

For a payload check, subscribe to `embedding` and decode its point and label arrays. The probe uses the first `--probe-size` images from the MNIST test split, up to the size of that split. Confirm that the snapshot has one finite three-coordinate point per probe image and ten classes. Compare the label array in order with the test labels for those images. Use `accuracy` frame counts only to check transport activity.

From the checkout, build and install the C++ sending library into a local prefix. Pass the Torch wheel's CMake prefix to the release preset and to the standalone MNIST build.

```sh
torch_prefix=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')
caliper_prefix="$PWD/cmake-build-release/cpp-install"

cmake --preset release -DUSE_CUDA=ON -DCALIPER_TORCH_DIR="$torch_prefix"
cmake --build --preset release --target caliper_cpp
cmake --install cmake-build-release --component cpp --prefix "$caliper_prefix"

cmake -S examples/mnist -B cmake-build-mnist -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCALIPER_MNIST_CPP_ONLY=ON \
  -DCMAKE_PREFIX_PATH="$caliper_prefix;$torch_prefix"
cmake --build cmake-build-mnist --target mnist_train
```

The C++ example can use the MNIST data cache from the Python example. From the checkout, pass the bundled viewer files to the C++ sender with `--assets`.

```sh
./cmake-build-mnist/mnist_train --mode app --device cuda \
  --steps 80 --probe-every 5 --pace 0.05 --assets "$PWD/python/caliper/_web"
```

Open the private stream link in the local browser. Apply the same `embedding` payload check and confirm that the trainer prints `done`. Both senders complete the copies of the CUDA embedding points and labels to host memory before they send the snapshot.

## Caliper JS, WebAssembly, and Shader Builds

Caliper JS assets and graphics-layer shaders use dedicated generator scripts so standard C++ and Python builds need neither Node.js nor Emscripten.

### Caliper JS Bundles

`scripts/build_web.py` runs `npm ci` and `npm run build` (`node build.mjs` with `esbuild`) inside `web/`. It then copies `caliper-view.js`, `caliper-widget.js`, `caliper-controls-widget.js`, `index.html`, and `blueprint.html` into `python/caliper/_web/`. Those five bundles stay committed so Python users need no Node.js, and CMake embeds `python/caliper/_web/blueprint.html` into `caliper_blueprint_page`.

```sh
python3 scripts/build_web.py
python3 scripts/build_web.py --check --no-install
```

Pass `--check` to exit with status 1 on drift without edits. Pass `--no-install` when `node_modules` under `web/` is already installed. The script leaves the three WebAssembly files in `python/caliper/_web/` untouched.

### WebAssembly Views

The Emscripten project in `web/wasm/` compiles Caliper's C++ view layer (`caliper_view_layer`, `caliper_wire`, and `caliper-views`) to WebAssembly with WebGPU via `--use-port=emdawnwebgpu`. See `web/wasm/README.md` for architecture, memory budgets, and Playwright checks.

Two scripts place the three git-ignored outputs (`caliper-views-loader.js`, `caliper-views.js`, and `caliper-views.wasm`) into `python/caliper/_web/` and any installed `caliper` package.

```sh
# Build locally with Emscripten 6.0.13 (or set EMSDK=<emsdk-dir>)
python3 scripts/build_wasm.py

# Download CI artifact or latest release asset without Emscripten
python3 scripts/fetch_wasm.py
```

`scripts/build_wasm.py` requires the exact Emscripten version in `web/wasm/emscripten-version.txt` (`6.0.13`) unless you pass `--any-version`. It supports `--config Debug`, `--build-dir <dir>`, `--out <dir>`, and `--no-copy`. `scripts/fetch_wasm.py` uses only the Python standard library. It downloads the `caliper-views` CI artifact for the current commit when `GITHUB_TOKEN` or `GH_TOKEN` is set. Otherwise, it falls back to `caliper-views.zip` from a release (`--release [TAG]`, `--commit <sha>`). Without these files, the custom elements draw with Canvas 2D TypeScript views, while CI wheel builds fail (`python/check_web_views.cmake`).

### WGSL Shader Generation

The graphics-layer shaders under `src/host/gfx/shaders/` live in WGSL and register in `src/host/gfx/shaders/manifest.json`. After any WGSL or manifest edit, run `tools/shaders/generate.py`. The script builds `tools/shaders/naga-driver/` (pinned to Naga `30.0.2`) and writes committed WGSL, MSL, and SPIR-V headers into `src/host/gfx/shaders/generated/`. It also writes `uniforms.h`, `programs.h`, `programs_metal.h`, `programs_vulkan.h`, `programs_webgpu.h`, and `programs.json`.

```sh
python3 tools/shaders/generate.py
python3 tools/shaders/generate.py --check
```

Pass `--check` to verify byte-exact agreement with committed files, or `--driver <exe>` to reuse a prebuilt `caliper-naga-driver`. Because generated shader headers stay committed, standard C++ builds need no Rust for built-in shaders.

## Reference Generation and Documentation Preview

Two scripts generate committed reference pages from repository sources. Run each script with `--write` after its upstream source changes, or with `--check` to verify zero drift.

| Command | Generated File | Canonical Source |
|---|---|---|
| `python3 scripts/generate_mcp_reference.py --write` | `docs/reference/mcp-commands.md` | `src/builder/commands/command_table.json` |
| `python3 scripts/generate_piece_reference.py --write` | `docs/reference/piece-format.md` | `src/builder/include/caliper_builder/blueprint/piece.h`, `src/builder/include/caliper_builder/programs/pieces.h`, `src/builder/programs/piece_checks.cpp`, `src/builder/blueprint/schema/caliper-blueprint-v4.schema.json` |

The `mkdocs-gen-files` plugin builds [Packages and Dependencies](../reference/packages-and-dependencies.md) during `mkdocs build` through `docs-theme/gen_packages_reference.py` and `scripts/generate_packages_reference.py`. It reads `pyproject.toml`, `.gitmodules`, `cmake/Dependencies.cmake`, `web/package.json`, and `web/wasm/emscripten-version.txt` without a committed Markdown file.

Install the `[docs]` extra from `pyproject.toml` into `.docs-venv` and run the same documentation gates that `.github/workflows/docs.yml` executes:

```sh
uv venv --python 3.12 .docs-venv
python3 - <<'PY'
import subprocess, tomllib
with open("pyproject.toml", "rb") as f:
    deps = tomllib.load(f)["project"]["optional-dependencies"]["docs"]
subprocess.check_call(["uv", "pip", "install", "--python", ".docs-venv/bin/python", *deps])
PY

.docs-venv/bin/sternbild-docs check-roadmap
.docs-venv/bin/sternbild-docs check-headings
.docs-venv/bin/python scripts/check_api_reference.py
.docs-venv/bin/python scripts/generate_mcp_reference.py --check
.docs-venv/bin/python scripts/generate_piece_reference.py --check
.docs-venv/bin/python scripts/registry.py --check
.docs-venv/bin/python scripts/check_doc_references.py
.docs-venv/bin/mkdocs build --strict
.docs-venv/bin/mkdocs build --strict -f design/mkdocs.yml
```

Start a live local preview on `127.0.0.1:4450` to inspect edits in a browser. The server reloads when files in `docs/`, `roadmap/`, `candidates/`, `python/caliper/`, `sdk/include/caliper/`, or `include/caliper/` change.

```sh
.docs-venv/bin/mkdocs serve -a 127.0.0.1:4450
```

See [Code Conventions](code-conventions.md) for documentation rules and [CI](ci.md) for workflow checks.
