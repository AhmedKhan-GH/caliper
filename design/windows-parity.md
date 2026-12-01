# Windows Parity

Caliper is developed on macOS first. This page lists the work that brings Windows level with macOS: the instrument platform, Caliper Python wheels and notebook widgets, Caliper Web, Winsock streaming and Caliper HTTP API, Caliper Embed, the Vulkan backend of `caliper_gfx`, the builder and its agents under MSVC, and scenes and recordings. Feature status and dependencies live in `roadmap/platforms.yml` and `docs/roadmap/milestones.md`. Linux waits on `PLT-14` and `PLT-15`.

On Windows the fast path is Vulkan with CUDA interoperability, where macOS uses Metal with MPS. The toolchain contract is MSVC with the dynamic CRT (`/MD`), as Compatibility and Epochs (`docs/development/compatibility-and-epochs.md`) describes.

## Where Windows Stands

- **CI builds and tests the core on `windows-latest`.** The Windows lane of `.github/workflows/build.yml` builds the core without instruments, runs the `ctest` suite (including Caliper CLI, Caliper Instrument SDK, and Caliper Embed tests), builds `hello`, `sine_scope`, and `pulse_scope` against the installed Caliper Instrument SDK, and runs `scripts/check_host_names_no_applet.py`. In addition, `.github/workflows/interp.yml` runs the CPU interpretability fixture suite on `windows-latest`. Because GitHub's runner has no GPU, GPU test rows skip cleanly in CI and require verification on Windows hardware (`docs/development/platform-and-memory.md`).
- **The Vulkan renderer and CUDA interoperability paths were verified on Windows hardware.** Platform and Memory (`docs/development/platform-and-memory.md`) records the hardware verification checklist and log lines.
- **Core Windows details already in tree.** The loader opens instruments with `LoadLibraryA` (`<stem>.dll` with or without `lib`), `CALIPER_APPLET_PATH` uses `;`, the user instruments folder is `%APPDATA%\Caliper\instruments\`, and data-schema stamps lock with `LockFileEx`. `caliper shot` renders into the Vulkan offscreen canvas and reads pixels back without a window. The `caliper-embed` package installs `bin\caliper_embed.dll`, `lib\caliper_embed.lib`, headers, and CMake config files (omitting the macOS-only `caliper_live_*` shared-memory symbols).
- **Pre-push header hygiene.** `scripts/check_windows_includes.py` preprocesses Windows translation units on macOS with Clang targeting MSVC and rejects POSIX-only or macOS-only headers before push.
- **Streaming, hub, and Caliper HTTP API status on Windows:**
  - **Compiled, socket tests skipped.** The WebSocket layer and hub (`src/host/net/`) and the Caliper Wire Protocol codec compile under MSVC. Wire codec unit tests run on Windows, while socket process tests (`test_net_ws.cpp`, `test_net_hub.cpp`, `test_api.cpp`) are skipped until the Windows process runner lands.
  - **Refused at the command line.** `caliper.exe` refuses `caliper serve`, `caliper build`, `--api`, and `--url` on Windows (`windows_unavailable` in `src/host/host_cli.h`) and ignores `CALIPER_API`, tested by `caliper_cli_windows_*` (`docs/reference/cli.md`).
  - **macOS-only live attachment.** `src/host/live/live_unsupported.cpp` stands in for shared-memory sessions and `NetSource` attachment on Windows.
- **Builder and agents on Windows.** `CALIPER_WITH_BUILDER` defaults to `OFF` on Windows (`OFF_ON_WINDOWS` in `scripts/check_windows_includes.py`). In `src/builder/`, subprocess launch (`Process`), the `caliper-mcp` HTTP client, and `KeyStore` return unsupported errors until their Win32 implementations land in step 9.
- **Graphics layer gap until step 7.** There is no Dawn fallback renderer ([Renderer Core](renderer-core.md)). Until the Vulkan backend of `caliper_gfx` lands in step 7, Windows keeps the Vulkan window, swapchain, ImGui backend, and offscreen canvas, while `caliper_gfx` features wait on step 7.

## Steps

Each step ends with verification on a Windows machine with an NVIDIA GPU in addition to `windows-latest` CI.

### 1. Build and Test Baseline

- Run full CI on `windows-latest` for every package and subcommand, and run the embed and graphics suites on Windows hardware with zero skipped GPU rows.
- Register the process-level command-line and live network tests (`caliper_cli_serve`, `caliper_cli_api`, `caliper_cli_app_hidden`, `caliper_cli_build`) once steps 2, 4, and 9 supply Win32 child-process management.
- Enable `CALIPER_WITH_BUILDER=ON` in the Windows CI lane once step 9 ports the builder's POSIX translation units.
- Add a Windows browser test lane once step 5 verifies Direct3D 12 WebGPU in headless Chromium.

### 2. Instrument Platform

- **DLL search directory.** Load instruments with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` or `AddDllDirectory` so sibling DLLs in an instrument folder resolve without modifying `PATH`.
- **Long paths and spaces.** Verify search paths with spaces and extended-length Windows paths.
- **LibTorch CUDA variant pin.** Stamp the CUDA variant (such as `cu124`) into Caliper Instrument SDK manifests alongside the LibTorch version and refuse mismatches before `LoadLibrary`.
- **Locked DLL message.** Report clearly in `caliper install` when a running host holds the target `.dll` open.
- **Subsystem split.** Build Caliper App for the Windows GUI subsystem and ship a console wrapper (`caliper.com`) for Caliper CLI subcommands to write to PowerShell and `cmd` without opening an extra console window from Explorer.
- **`caliper build` on Windows.** Replace `posix_spawn` with `CreateProcess` and pipe redirection, lift the `windows_unavailable` refusal, and enable `tests/cli_build.cmake`.

### 3. Caliper Python

- **MSVC wheels.** Port `_native`, `_live`, and `_netio` from Objective-C++ to portable C++ on Windows, build wheels with MSVC, and replace the POSIX staging script with Python for native wheel builds on Windows.
- **Named shared memory and CUDA slots.** Implement local sessions over `CreateFileMapping` and exportable CUDA memory imported through Vulkan external memory, including the multi-batch scene arena layout ([Scenes](scenes.md)).
- **Network transport and CUDA benchmarks.** Verify `caliper.serve()`, the in-process Vulkan window, `bench_live.py`, `bench_show.py`, and DLPack array inputs from JAX and CuPy on CUDA.

### 4. Streaming, Hub, and Caliper HTTP API

- Enable and pass Winsock tests for `src/host/net/` and `src/host/api/`, port `NetSource` onto `caliper_gfx` buffer imports, and lift the command-line refusals for `caliper serve`, `--api`, and `--url`.
- Bind loopback sockets to `127.0.0.1` only so Windows Defender Firewall does not prompt, enforce owner-only ACLs on `hub.json`, `api.json`, and agent token files under `%APPDATA%\Caliper\`, and add a console control handler for clean `caliper serve` shutdown.
- Implement windowed `GET /v0/capture.png` readback on Vulkan and hub recording file sharing on Windows.

### 5. Caliper Web and Notebooks

- Add a cross-platform Python driver for the Emscripten WebAssembly build (`web/wasm/build.sh`) and verify Caliper Web and scene parity rows ([Web Geometry](web-geometry.md)) in Chrome and Edge on Direct3D 12.
- Verify the notebook widget in JupyterLab and Visual Studio Code on Windows.

### 6. Caliper Embed

- Verify the installed `caliper-embed` DLL, import library, headers, and Win32 `embed_host` (windowed and offscreen) on Windows hardware.
- Add hosting examples for WPF (`HwndHost`), WinForms (`Control.Handle`), and Qt (`winId()`), and settle the WinUI 3 swapchain hosting decision (`PLT-17`).

### 7. Graphics Layer Vulkan Backend

- Implement the Vulkan backend of `caliper_gfx` ([Renderer Core](renderer-core.md), step 17), keeping the CUDA direct image path, shared buffer path, `Win32Memory` allocation imports, and shared timeline semaphores behind the `caliper_gfx::Backend` interface, using Naga-generated SPIR-V from the shared WGSL shader sources.
- Rewrite the CUDA direct colormap kernel (`cmap_direct.cu`) against the shared integer-key header (`src/host/gfx/colormap_keys.h`) to match CPU, Metal, and WebGPU output bit-for-bit on Vulkan+CUDA.
- Run all `caliper_gfx` texture, scene, and benchmark rows on Windows hardware within the fast-path thresholds of [Renderer Core](renderer-core.md).

### 8. Signing, Packaging, and Distribution

- Authenticode-sign the host executable, console wrapper, bundled `caliper-mcp` and `caliper-agent` binaries, and first-party instrument DLLs, and settle the third-party DLL signing policy (`COR-23`, `COR-24`).
- Ship an MSIX or MSI installer, publish a `winget` manifest that places `caliper` on `PATH`, and register `.mcap` file association without overriding existing handlers.

### 9. Builder Agents

- Implement Win32 `Process` (`caliper_builder/acp/subprocess.h`) using `CreateProcessW` without a shell or console window and a Job Object to terminate the full child tree.
- Implement the `caliper-mcp` loopback HTTP client on Winsock and the `KeyStore` backend on Windows Credential Manager (one local-machine entry per provider).
- Enable `CALIPER_WITH_BUILDER=ON` on Windows, empty `OFF_ON_WINDOWS` in `scripts/check_windows_includes.py`, port the remaining POSIX calls (`acp_client.cpp` pipe polling, `gmtime_s` in `conformance_main.cpp`, `<unistd.h>` in `chat_shot_main.cpp`, and POSIX test helpers), and verify `Ctrl+K` Caliper Agent previews end-to-end with Claude and local Ollama on Windows.

### 10. Scenes and Recordings

- Implement `MapViewOfFile` shared-read mapping and crash recovery for recording files on Windows, together with workspace recording tables and `caliper open <file>`.
- Verify scene slot imports, the GPU pick pass, up-axis switching, CUDA training demos, and CUDA slice-plane and marching-cubes kernels on Windows hardware.

## Order

Steps 1 and 2 run first because every surface depends on the Windows build baseline and the Caliper CLI and instrument loader. Steps 3, 4, and 5 bring Caliper Python, loopback streaming, Caliper HTTP API, and Caliper Web and notebook views to Windows. Step 9's Win32 subprocess helper runs early alongside step 2 (`caliper build`) and step 4 (`caliper-mcp` and `caliper-agent`). Step 6 verifies Caliper Embed, step 7 lands the `caliper_gfx` Vulkan+CUDA backend, step 10 completes scenes and recordings on top of steps 3, 7, and 9, and step 8 signs and packages the release. Each completed step updates Platform and Memory (`docs/development/platform-and-memory.md`).
