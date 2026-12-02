<p align="center">
  <img src="https://ahmedkhan-gh.github.io/organization/assets/caliper-icon-minerals.svg" width="128" height="128" alt="Caliper App icon">
</p>

<h1 align="center">Caliper</h1>

<p align="center">
  <b>Machine learning visualization framework.</b><br>
  Caliper renders live ImGui graphics from GPU-resident MPS and CUDA tensors,<br>
  without CPU staging on its native Metal and Vulkan paths.
</p>

<p align="center">
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599c?style=flat-square&logo=cplusplus">
  <img alt="macOS: Metal and MPS" src="https://img.shields.io/badge/macOS-Metal%20%C2%B7%20MPS-2f7bf5?style=flat-square&logo=apple">
  <img alt="Windows: Vulkan and CUDA" src="https://img.shields.io/badge/Windows-Vulkan%20%C2%B7%20CUDA-2f7bf5?style=flat-square&logo=windows">
  <img alt="LibTorch 2.5.1" src="https://img.shields.io/badge/LibTorch-2.5.1-ee4c2c?style=flat-square&logo=pytorch">
  <img alt="ImGui" src="https://img.shields.io/badge/UI-ImGui%20%C2%B7%20ImPlot-3a3a3a?style=flat-square">
</p>

<p align="center">
  <a href="https://ahmedkhan-gh.github.io/caliper/"><b>Website</b></a> ·
  <a href="https://ahmedkhan-gh.github.io/caliper/docs/">Documentation</a> ·
  <a href="docs/roadmap/milestones.md">Roadmap</a> ·
  <a href="docs/instruments/index.md">Instruments</a>
</p>

<br>

<p align="center">
  <img src="site/assets/inspector-model3d.jpg" alt="The Caliper inspector attached to Qwen3.5-0.8B: the parameter tree, the Trace pane reading every layer through the Jacobian lens while the model writes, Model 3D with every tensor at its true shape, and the inference output" width="100%">
  <br>
  <sub>The Caliper inspector attached to Qwen3.5-0.8B: the parameter tree, the Trace pane reading every layer<br>
  through the Jacobian lens while the model writes, Model 3D with every tensor at its true shape, and the inference output.</sub>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#prerequisites">Prerequisites</a> ·
  <a href="#build-options">Build Options</a> ·
  <a href="#libtorch-configuration">LibTorch</a> ·
  <a href="#troubleshooting">Troubleshooting</a> ·
  <a href="#license">License</a>
</p>

<br>

## Product Surfaces

Caliper organizes its desktop application, libraries, web components, and automation interfaces into named product surfaces.

| Surface | Role | Documentation |
|---|---|---|
| **Caliper App** | Native desktop application (`caliper`) that displays live runs and opens instruments | [Installation](docs/introduction/installation.md) |
| **Caliper CLI** | Subcommands of the `caliper` executable (`caliper <verb>`) | [Caliper CLI](docs/reference/cli.md) |
| **Caliper Py** | Python package (`caliper`) that streams GPU and CPU tensors from scripts | [Caliper Py](docs/python/index.md) |
| **Caliper SDK** | C++ package (`caliper-sdk`) for native instruments | [Caliper SDK Package](docs/instruments/sdk-package.md) |
| **Instrument ABI** | Frozen C contract (`sdk/include/caliper/abi.h`) inside Caliper SDK | [Instrument ABI](docs/instruments/instrument-contract.md) |
| **Caliper C++** | C++ package (`Caliper`, targets `Caliper::Caliper` and `Caliper::Embed`) and C view library (`caliper-embed`) for native programs | [Caliper C++](docs/cpp/index.md) |
| **Caliper Web** | Caliper in the browser, the viewer that `caliper serve` opens, with nothing installed | [Caliper JS](docs/web/index.md) |
| **Caliper JS** | Browser custom elements (`<caliper-view>`, `<caliper-controls>`, `<caliper-replay>`) and WebAssembly views | [Caliper JS](docs/web/index.md) |
| **Caliper MCP** | Model Context Protocol server (`caliper-mcp`) for agent tools | [Caliper MCP](docs/agents/mcp-server.md) |
| **Caliper API** | Local HTTP interface (`/v0/...`) to a running Caliper App instance | [Caliper API](docs/agents/http-api.md) |
| **Caliper Net** | Compute node layer for the planned Sternbild compute network; today it exists only as its WebSocket wire protocol (`version 3.2`, `/v3/stream`) | [Caliper Net](docs/reference/wire-protocol.md) |
| **Caliper Viewer** | Standalone live viewer window (`caliper-viewer`) | [Caliper Viewer](docs/python/viewer.md) |
| **Caliper AI** | Agent executable (`caliper-agent`) for inline widget sessions and side chat | [Caliper AI](docs/agents/widget-agent.md) |

## Quick Start

```bash
# 1. Initialize submodules (use init-submodules.bat in Windows Command Prompt)
./init-submodules.sh

# 2. Configure and build (first configure populates ~/.cache/caliper/libtorch)
cmake --preset release
cmake --build --preset release

# 3. Run
./cmake-build-release/caliper            # macOS
.\cmake-build-release\caliper.exe        # Windows
```

Run `./init-submodules.sh`, not `git submodule update`, because some submodule pins need the script fallbacks. On Windows without Git Bash, run `init-submodules.bat` in Command Prompt. Run either script once on a fresh clone, because both scripts delete `third_party/` and local build folders (`cmake-build-*`, `build/`) before they initialize submodules.

The core build compiles no instruments. C++ instruments build against Caliper SDK (`cmake --install cmake-build-release --prefix <prefix> --component sdk`), each in its own folder. [Hello World](docs/instruments/hello-world.md) describes the build steps, and [Caliper SDK Package](docs/instruments/sdk-package.md) describes the package.

The `release-notorch` preset builds Caliper App without LibTorch in `cmake-build-notorch/`. The presets need CMake 3.25 or later.

## Prerequisites

### All Platforms
- **Git** (for submodule management)
- **CMake 3.25 or later** and **Ninja** (the presets use the Ninja generator; configuring without a preset needs CMake 3.20)
- **A C++20 compiler** for Caliper App and the instruments
- **Rust (`cargo`) and Python 3**. The configure presets set `CALIPER_WGSL_FROM_SOURCE=ON` to build the runtime WGSL compiler. Pass `-DCALIPER_WGSL_FROM_SOURCE=OFF` to build the CMake targets without Rust. The Caliper Py build always needs Rust, because `caliper._producer` links the compiler.

### Windows
- **Visual Studio 2022** (MSVC v143)
- **CUDA Toolkit** (optional). If CMake finds one, it builds the CUDA paths and picks the matching LibTorch variant. If it finds none, the build falls back to CPU. There is no fixed install path.
- **An NVIDIA GPU and driver** to use the CUDA and Vulkan interop path at run time. Caliper App loads Vulkan at run time (`vulkan-1.dll`), and no separate Vulkan development kit is needed.

### macOS
- **macOS 14 (Sonoma) or later** on **Apple Silicon**. Every binary targets macOS 14.0 (`cmake/CaliperMacOSTarget.cmake`). Pass `-DCMAKE_OSX_DEPLOYMENT_TARGET=<version>` to choose another version.
- **Xcode** with command line tools
- **Metal compiler** (`xcrun --find metal`)

## Build Options

| Option | Default | Description |
|--------|---------|-------------|
| `USE_CUDA` | ON | Build the CUDA support. It turns itself OFF when no CUDA toolkit is found, and the `release-notorch` preset sets it OFF. |
| `USE_MPS` | ON on macOS when the Metal compiler is found, otherwise OFF | Build the Metal Performance Shaders support |
| `BUILD_TESTS` | OFF | Build the test suites. The `release`, `debug` and `release-notorch` presets set it ON. |
| `CALIPER_WITH_TORCH` | ON | Resolve LibTorch for the adapter tests and for Caliper SDK, which names it for instruments that link it |
| `CALIPER_TORCH_DIR` | Unset | Use a local LibTorch root or CMake prefix (for example `torch.utils.cmake_prefix_path` from pip, conda, or a source build) and skip all downloads |
| `CALIPER_LIBTORCH_CACHE_DIR` | `~/.cache/caliper/libtorch` | Move the shared LibTorch cache folder shared across checkouts and worktrees |
| `CALIPER_BUILD_INSTRUMENTS` | OFF | Also build the example instruments (`examples/hello_world` and, with LibTorch, `examples/mnist`) inside the core build |
| `CALIPER_BUILD_PYTHON` | OFF | Build the Caliper Py extension (nanobind) |
| `CALIPER_WGSL_FROM_SOURCE` | OFF | Build the runtime WGSL compiler from source with cargo. The `release`, `debug`, and `release-notorch` presets set it ON unless `CALIPER_WGSL_LIBRARY` is set. |
| `CALIPER_BUILD_VIEWER` | ON | Build Caliper Viewer (`caliper-viewer`), the live viewer process (macOS) |
| `CALIPER_BUILD_EXAMPLES` | ON | Build the Caliper C++ view part example, `examples/embed_host`. The example instruments build with the tests instead. |
| `CALIPER_WITH_BUILDER` | ON, but OFF on Windows | Build the builder under `src/builder/` (its libraries, Caliper MCP as `caliper-mcp`, `caliper-acp-harness`, `caliper-builder-host`, and their tests) and link DuckDB's json extension into the app's DuckDB. The Caliper Py wheel sets it OFF. |
| `CALIPER_STATIC_CRT` | OFF | Use the static MSVC runtime (`/MT`) instead of the dynamic one |

**Examples:**
```bash
cmake --preset debug
cmake --preset release-notorch
cmake --preset release -DCALIPER_WGSL_FROM_SOURCE=OFF
```

## LibTorch Configuration

Caliper instruments use **LibTorch 2.5.1**. The `caliper` executable, `libcaliper`, and `embed_host` never link it. When `CALIPER_WITH_TORCH=ON`, `cmake/Dependencies.cmake` resolves LibTorch in this order:

1. **`CALIPER_TORCH_DIR`:** Set this CMake cache variable or environment variable to use a local LibTorch prefix and skip all downloads. It accepts a LibTorch root, `torch.utils.cmake_prefix_path` from pip, a conda prefix, or a source build.
2. **Shared cache:** Otherwise, CMake downloads the prebuilt archive once into `~/.cache/caliper/libtorch/<version>-<platform>-<flavor>`, guarded by a directory lock and staged through a temporary folder before rename. Set `CALIPER_LIBTORCH_CACHE_DIR` to move the cache root.
3. **Linux aarch64:** PyTorch publishes no prebuilt LibTorch zip for Linux aarch64. Install `torch==2.5.1` with pip and pass `CALIPER_TORCH_DIR` from `torch.utils.cmake_prefix_path`, or set `CALIPER_WITH_TORCH=OFF`.

| Platform | Archive | Cache Entry |
|---|---|---|
| macOS (Apple Silicon) | The prebuilt `libtorch-macos-arm64` archive, which includes MPS support. Nothing is built from source. | `2.5.1-macos-arm64-cpu/` |
| Windows | The prebuilt Windows archive for the variant below. The debug build uses the separate debug archive. | `2.5.1-win-x64-<variant>-release/` or `2.5.1-win-x64-<variant>-debug/` |
| Linux (x86_64) | The prebuilt CPU archive, or the CUDA archive for the variant below when `USE_CUDA` is ON. | `2.5.1-linux-x86_64-<variant>/` |
| Linux (aarch64) | No prebuilt archive. Pass a pip wheel or source build through `CALIPER_TORCH_DIR`. | None |

With `USE_CUDA` ON and a CUDA toolkit found, the variant follows the toolkit version:

| CUDA toolkit | LibTorch variant |
|---|---|
| 12.4 or newer | `cu124` |
| 12.1 or newer | `cu121` |
| 11.8 or newer | `cu118` |
| older than 11.8 | `cpu`, with a warning and `USE_CUDA` turned OFF |

With `USE_CUDA` OFF, or no toolkit, the variant is `cpu`. To use the CPU variant on a machine that has CUDA, configure with `-DUSE_CUDA=OFF`. Each variant and Windows build type uses its own cache entry, so switching variants needs no manual deletion. CMake checks `share/cmake/Torch/TorchConfig.cmake` before it downloads. To force a fresh download of a cache entry, delete its folder under `~/.cache/caliper/libtorch/`:

```bash
rm -rf ~/.cache/caliper/libtorch/2.5.1-*
cmake --preset release -DUSE_CUDA=OFF
```

To build without LibTorch, use the `release-notorch` preset or set `CALIPER_WITH_TORCH=OFF`. That skips the download and the torch tests. Caliper SDK installed from that build cannot build instruments that link LibTorch.

At run time LibTorch chooses the device. The same archive runs on the CPU when no GPU backend is available, and a CUDA archive on a machine without a usable GPU or driver falls back to the CPU.

## Caliper Py

Caliper Py (`python/caliper`) opens a live session from a script. Calls such as `caliper.show` stream tensors to Caliper App, Caliper Viewer, or Caliper Web. See [Caliper Py Reference](docs/python/caliper-lib-api.md). Build the package from source with `CALIPER_BUILD_PYTHON=ON` or as a wheel through `pyproject.toml`. See [Installation](docs/introduction/installation.md) to install the package and extras for Caliper AI and the MNIST examples (`python -m caliper.examples.mnist` and `examples/mnist/train.ipynb`).

## Project Structure

```
caliper/
├── CMakeLists.txt              # Main build config
├── CMakePresets.json           # release, debug and release-notorch presets
├── cmake/
│   ├── Dependencies.cmake      # Dependency management and LibTorch selection
│   └── wrappers/               # ImGui/ImPlot CMake wrappers
├── src/                        # Caliper App (main.cpp, src/host/), Caliper CLI, and builder
├── sdk/                        # Caliper SDK: Instrument ABI headers, CMake package, test fixtures
├── include/caliper/            # Caliper C++ view part and live-session C headers
├── examples/                   # hello_world, embed_host, and the MNIST examples
├── python/                     # Caliper Py and its extension
├── web/                        # Caliper JS custom elements and WebAssembly views
├── tests/                      # Test suites
├── scripts/                    # Helper scripts
├── docs/                       # Documentation source for the site
├── site/                       # The project website
└── third_party/                # Git submodules and vendored headers
```

## Dependencies

**System:**
- Metal on macOS and the Vulkan loader on Windows (loaded at run time). There is no fallback renderer: where neither starts, Caliper App refuses with a message that says why.

**Submodules (built from source):**
- [GLFW](https://github.com/glfw/glfw) - Window management
- [GLM](https://github.com/g-truc/glm) - Math library (header-only)
- [ImGui](https://github.com/ocornut/imgui) - UI framework
- [ImPlot](https://github.com/epezent/implot) - Plotting
- [ImPlot3D](https://github.com/brenocq/implot3d) - 3D plotting
- [ImGuiColorTextEdit](https://github.com/BalazsJako/ImGuiColorTextEdit) - Text editor widget
- [ImTerm](https://github.com/Organic-Code/ImTerm) - Terminal widget
- [ImGuiFileDialog](https://github.com/aiekick/ImGuiFileDialog) - File dialog
- [DuckDB](https://github.com/duckdb/duckdb) - Query engine for Caliper App

**Vendored:**
- [stb](https://github.com/nothings/stb) - `stb_image_write.h` for PNG export, `stb_image.h` for tests (`third_party/stb/`)

**Fetched by CMake at configure time:**
- [toml++](https://github.com/marzer/tomlplusplus) - Manifest parsing
- [JSON for Modern C++](https://github.com/nlohmann/json) - Blueprint and command JSON
- [Luau](https://github.com/luau-lang/luau) - Sandboxed UI piece runtime and strict type checker
- [doctest](https://github.com/doctest/doctest) - Tests
- zlib and curl - Windows only, built in-tree
- Vulkan-Headers, volk and glslang - Windows only
- [nanobind](https://github.com/wjakob/nanobind) - Caliper Py extension (a Python build requirement)

**Downloaded:**
- [LibTorch](https://pytorch.org) - Prebuilt archive for every platform

Git submodules and CMake manage all dependencies. Run `./init-submodules.sh` once, or run `init-submodules.bat` in Windows Command Prompt.

## Platform-Specific Notes

### Windows (CUDA)
- The first configure downloads the prebuilt LibTorch archive into `~/.cache/caliper/libtorch/` (about 2 GB)
- CUDA DLLs are copied to the executable directory
- To force a new download: delete the matching `2.5.1-win-x64-*` folder under `~/.cache/caliper/libtorch/`

### macOS (MPS)
- The first configure downloads the prebuilt LibTorch archive into `~/.cache/caliper/libtorch/`, which includes MPS support
- MPS support requires the Metal compiler
- To force a new download: `rm -rf ~/.cache/caliper/libtorch/2.5.1-macos-arm64-cpu`

## Troubleshooting

| Issue | Solution |
|-------|----------|
| **CUDA not available** | Check the configure output for the `CUDA support` line. `USE_CUDA` turns itself OFF when CMake finds no CUDA toolkit. Check that the CUDA DLLs sit next to the executable in `cmake-build-release/`. |
| **Submodules missing** | For a clean setup, run `./init-submodules.sh`, or run `init-submodules.bat` in Windows Command Prompt. Both scripts delete `third_party/` and `cmake-build-*` before they reinitialize submodules. To fetch one submodule without deleting local folders, run `git submodule update --init --recursive <submodule-path>`. |
| **The Metal renderer could not start** or **the Vulkan renderer could not start** | The message gives the reason. Caliper App needs a working Metal device on macOS or a Vulkan driver on Windows, and it has no fallback renderer. On Windows, update the graphics driver. A remote desktop session may have no Vulkan. |
| **LibTorch download fails** | Check internet access, or download the archive manually and point `CALIPER_TORCH_DIR` at the extracted folder |
| **Wrong LibTorch variant** | Reconfigure with `-DUSE_CUDA=OFF` (or set `CALIPER_TORCH_DIR`) because each variant has its own entry under `~/.cache/caliper/libtorch/` |
| **MPS not available** | Ensure Apple Silicon Mac, Metal compiler available (`xcrun --find metal`) |
| **Out of memory** | Reduce parallel jobs: `cmake --build --preset release -j2` |
| **Clean rebuild** | `rm -rf cmake-build-release/ && cmake --preset release && cmake --build --preset release` |

## GPU Usage Examples

### Apple Silicon (MPS)
```cpp
torch::Device device(torch::kMPS);
auto tensor = torch::randn({1000, 1000}, device);
model.to(device);
```

### NVIDIA (CUDA)
```cpp
torch::Device device(torch::kCUDA);
auto tensor = torch::randn({1000, 1000}, device);
model.to(device);
```

## Resources

- [GLFW](https://www.glfw.org/documentation.html) | [GLM](https://github.com/g-truc/glm) | [ImGui](https://github.com/ocornut/imgui/wiki) | [ImPlot](https://github.com/epezent/implot) | [PyTorch C++](https://pytorch.org/cppdocs/)

## License

Caliper is licensed under the [Apache License 2.0](LICENSE), Caliper App and Caliper SDK alike. Copyright © 2026 Sternbild Organization, Inc.; `NOTICE` holds the copyright line. Instrument authors need a permissive licence, and Apache 2.0 is as permissive as the MIT licence of ImGui and ImPlot, adds an explicit patent grant and gives no rights to the Caliper name.

## Third-Party Licenses

Caliper uses the following open-source libraries. Their license texts can be found in the respective directories under `third_party/` and, for the fonts, in the font folder of the Sternbild design token package that CMake fetches, and beside the JavaScript libraries the docs site's roadmap page loads, in the `vendor/` folders under `theme/assets/` of the `sternbild-docs` package. The libraries that CMake fetches at configure time carry their own license files in their source trees.

| Library | License | Copyright | Permits |
|---|---|---|---|
| [GLFW](https://github.com/glfw/glfw) | Zlib | 2002-2006 Marcus Geelnard, 2006-2019 Camilla Löwy | Use, modify, and distribute freely with no attribution required in binaries. |
| [GLM](https://github.com/g-truc/glm) | MIT | 2005 G-Truc Creation | Use, modify, and distribute freely provided the license notice is included. |
| [ImGui](https://github.com/ocornut/imgui) | MIT | 2014-2026 Omar Cornut | Use, modify, and distribute freely provided the license notice is included. |
| [ImPlot](https://github.com/epezent/implot) | MIT | 2020 Evan Pezent | Use, modify, and distribute freely provided the license notice is included. |
| [ImPlot3D](https://github.com/brenocq/implot3d) | MIT | 2024-2026 Breno Cunha Queiroz | Use, modify, and distribute freely provided the license notice is included. |
| [ImGuiColorTextEdit](https://github.com/BalazsJako/ImGuiColorTextEdit) | MIT | 2017 BalazsJako | Use, modify, and distribute freely provided the license notice is included. |
| [ImTerm](https://github.com/Organic-Code/ImTerm) | MIT | 2018 Lucas Lazare | Use, modify, and distribute freely provided the license notice is included. |
| [ImGuiFileDialog](https://github.com/aiekick/ImGuiFileDialog) | MIT | 2018-2025 Stephane Cuillerdier (Aiekick) | Use, modify, and distribute freely provided the license notice is included. |
| [DuckDB](https://github.com/duckdb/duckdb) | MIT | 2018-2026 Stichting DuckDB Foundation | Use, modify, and distribute freely provided the license notice is included. |
| [LibTorch](https://pytorch.org) | BSD 3-Clause | 2016 Facebook Inc. | Use, modify, and distribute freely provided the license notice is included and the project name is not used for endorsement. |
| [stb](https://github.com/nothings/stb) | MIT / public domain | Sean Barrett and contributors | Use, modify, and distribute freely. |
| [toml++](https://github.com/marzer/tomlplusplus) | MIT | Mark Gillard | Use, modify, and distribute freely provided the license notice is included. |
| [JSON for Modern C++](https://github.com/nlohmann/json) | MIT | 2013-2026 Niels Lohmann | Use, modify, and distribute freely provided the license notice is included. |
| [Luau](https://github.com/luau-lang/luau) | MIT | 2019-2026 Roblox Corporation; 1994-2019 Lua.org, PUC-Rio | Use, modify, and distribute freely provided the license notice is included. |
| [doctest](https://github.com/doctest/doctest) | MIT | Viktor Kirilov | Use, modify, and distribute freely provided the license notice is included. |
| [nanobind](https://github.com/wjakob/nanobind) | BSD 3-Clause | Wenzel Jakob | Use, modify, and distribute freely provided the license notice is included and the project name is not used for endorsement. |
| [zlib](https://github.com/madler/zlib) | Zlib | Jean-loup Gailly and Mark Adler | Use, modify, and distribute freely with no attribution required in binaries. |
| [curl](https://github.com/curl/curl) | curl license (MIT-style) | Daniel Stenberg and contributors | Use, modify, and distribute freely provided the license notice is included. |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | Apache 2.0 or MIT | The Khronos Group | Use, modify, and distribute freely provided the license notice is included. |
| [volk](https://github.com/zeux/volk) | MIT | Arseny Kapoulkine | Use, modify, and distribute freely provided the license notice is included. |
| [glslang](https://github.com/KhronosGroup/glslang) | BSD 3-Clause (with other permissive licenses for some files) | The Khronos Group and contributors | Use, modify, and distribute freely provided the license notices are included. |
| [Naga](https://github.com/gfx-rs/wgpu) | MIT or Apache 2.0 | 2025 The gfx-rs developers | Use, modify, and distribute freely provided the license notice is included. |
| [IBM Plex Sans Condensed](https://github.com/IBM/plex) | SIL OFL 1.1 | 2017 IBM Corp. | Use, embed, and redistribute freely; the font may not be sold on its own. |
| [Source Code Pro](https://github.com/adobe-fonts/source-code-pro) | SIL OFL 1.1 | 2010, 2012 Adobe Systems Incorporated | Use, embed, and redistribute freely; the font may not be sold on its own. |
| [elkjs](https://github.com/kieler/elkjs) | EPL 2.0 (dual-licensed EPL 2.0 or GPL 3.0 or later; used under EPL 2.0) | 2017-2021 Kiel University and others | Use, modify, and distribute provided the license text is included and changes to the files are published under the same license. |

Naga, the shader translator, runs only at developer time and in CI's check of its output, through the driver in `tools/shaders/naga-driver/`, which pins Naga 30.0.2 and which cargo builds with Naga's own license files from crates.io. Only its generated output is committed (the MSL and SPIR-V under `src/host/gfx/shaders/generated/`), so building Caliper needs no Rust and no shader tool.

## Acknowledgments

Build system inspired by [PyTorch](https://github.com/pytorch/pytorch).
