# Testing

Caliper tests use doctest, pytest, and Playwright across native C++, Caliper Py, Caliper JS, and shader targets. The native test sources live in `tests/` and module `tests/` directories under `src/`.

## Suite Reference

| Suite | Location | Command | Notes |
|---|---|---|---|
| Native CTest suites | `tests/`, `src/**/tests/` | `ctest --preset release` | Runs doctest binaries and Caliper CLI checks across CTest labels. |
| Builder C++ suites | `src/builder/*/tests/`, `src/host/builder/tests/` | `ctest --test-dir cmake-build-release -R '^builder_'` | Runs when `CALIPER_WITH_BUILDER=ON`. |
| Caliper AI Python | `src/builder/agent/tests/` | `ctest --test-dir cmake-build-release -R '^builder_agent_py$'` | Uses `CALIPER_BUILDER_TEST_PYTHON` with agent test extras. |
| Caliper Py | `python/tests/` | `PYTHONPATH=python pytest -q python/tests -m "not gpu and not window and not notebook and not timing" --strict-markers` | 46 `test_*.py` suites. Omit `-m` on a local macOS Metal host. |
| Interpretability fixtures | `tests/interp/` | `PYTHONPATH=python pytest -q tests/interp -m "not local_model and not gpu" --strict-markers` | 19 `test_*.py` suites for probes, leases, service, and sidecar RPC. |
| Interpretability pieces | `tests/interp_pieces/` | `ctest --test-dir cmake-build-release -L interp` | Runs `caliper_interp_piece_contracts`, `caliper_interp_layout_tests`, `caliper_interp_hover_tests`, and `caliper_interp_piece_gpu`. |
| Inference entry contract | `src/host/runner/tests/test_inference_entry.py` | `pytest -q src/host/runner/tests/test_inference_entry.py` | CPU subprocess checks for `caliper.interp._entry` prompt isolation. |
| Headless browser harness | `tests/headless/` | `pytest tests/headless` | Headless Chromium and JupyterLab screenshot harness (`tests/headless/README.md`). |
| Caliper JS Playwright | `web/test/` | `cd web && npx playwright test` | 25 `.spec.ts` files across `webgpu`, `swiftshader`, and `canvas2d` projects. |
| Shader and WGSL checks | `tools/shaders/`, `tests/shaders/`, `tests/wgsl/` | `python3 tools/shaders/generate.py --check && python3 tools/shaders/validate_spirv.py` | Verifies generated MSL, SPIR-V, WGSL, and `caliper_wgsl_tests` (`-L wgsl`). |

To run standalone pytest suites without `python/tests/conftest.py`, pass `--noconftest`. For example, run `pytest --noconftest -q python/tests/test_assets.py python/tests/test_wasm_scripts.py`.

## Test Lanes

The merge lane runs deterministic behavior tests on macOS and Windows. It keeps wire golden tests, crash and data-loss tests, and acceptance suites. SDK install checks, the macOS minimum version check, registry checks, and documentation links also remain in this lane. The packaged install check runs nightly.

The nightly lane runs native and browser tests with measured bounds, soak runs, saved image comparisons, and pixel parity. Mixed doctest binaries have separate CTest entries, which select cases through the `nightly` test suite. Other behavior cases remain in the original entry. Mock clock tests and product resource limits remain in the merge lane because they check deterministic behavior.

Run either native lane with these commands:

```sh
ctest --test-dir cmake-build-release -LE '^(nightly|manual)$' --output-on-failure
ctest --test-dir cmake-build-release -L '^nightly$' --output-on-failure --no-tests=error
```

Playwright uses the `@nightly` tag for the same separation. Add `--grep-invert @nightly` for the merge lane or `--grep @nightly` for the nightly lane. Both lanes use headless Chromium on macOS with the `swiftshader` and `canvas2d` projects.

Both lanes supply native interpretation fixtures. Layout, hover, and selection checks run in the merge lane. The web workflow runs `session_page_startup.spec.ts` in that lane. This test starts the page 40 times at device scale 2. The nightly job compares the app's native captures with the browser's output and requires each comparison to run. It also runs the memory soak on the machine's GPU.

The scripts `check_host_names_no_instrument.py`, `check_theme_colors.py`, and `check_api_reference.py` remain available for local use. CI does not run them. The host-name and theme checks have CTest entries with the `manual` label. An unfiltered local CTest run still includes all entries.

`caliper_tests`, `caliper_app_session` (from `test_app_session.cpp`), and `caliper_api_commands` use `RUN_SERIAL`. Thus their network and timer cases do not compete with other CTest entries.

Caliper sets `TIMEOUT 0` for its CTest entries. This explicit value disables the CTest timeout. The `--stop-time` option sets a stop time for the CTest run. CI job limits also apply, and some tests have their own wait limits. [CTest TIMEOUT](https://cmake.org/cmake/help/latest/prop_test/TIMEOUT.html)

For new and changed tests, wait for the event that proves the behavior. The shared doctest listener and the root pytest hook use the 60-second notice interval from Rust libtest. The notice gives the test name and available thread stacks. The test continues after the notice. [Rust libtest interval](https://github.com/rust-lang/rust/blob/main/library/test/src/time.rs#L13) · [Rust libtest event loop](https://github.com/rust-lang/rust/blob/main/library/test/src/lib.rs#L414-L434)

## Sanitizers and Thread Safety

`tools/sanitize.sh` sets `CALIPER_TEST_TIMEOUT_SCALE=4` for sanitizer builds. The default factor is `1`. The factor applies only to existing waits that call `caliper_test::scaled_wait()` in `tests/test_wait.h`.

The `Sanitizers` workflow runs `asan-all` alongside two parallel ThreadSanitizer shards on macOS. The `tsan-main` shard runs CPU suites and general GPU suites, while `tsan-blueprint` runs serial `blueprint_runtime` suites. After each step, `scripts/sanitizer_expectations.py` validates the JUnit file and report folder with `--ctest-exit-code`, `--reports-dir`, and `--require-gpu` on GPU steps. Any sanitizer finding, crash, abort, timeout, or exception fails the job, while `asan-all` accepts only exact per-case assertion entries in `tools/sanitizer-expectations.txt`.

On macOS, `tools/sanitizer-suppressions/tsan.txt` suppresses only documented false reports with reproduction proofs. Its `race_top` entries classify stale-shadow reports from freed DuckDB blocks and reused `errno` addresses without broad wildcards. The nightly `tsan-stress` job repeats the `live_session` and `live` suites to find intermittent races. `CALIPER_STRESS_SECONDS=2700` controls when the job can start an extra pass. An active pass can continue until the job limit.

Static lock checks complement dynamic ThreadSanitizer runs on macOS. Targets in `CALIPER_THREAD_SAFETY_SOURCES` compile with Clang `-Wthread-safety` (`-Werror=thread-safety`), which checks `CALIPER_GUARDED_BY` and `CALIPER_REQUIRES` annotations at build time. The network receiver (`src/host/live/live_net_source.mm`) uses these annotations first, and [Thread Safety Annotations](code-conventions.md#thread-safety-annotations) explains the macros and limits.

## Local Real-Model Gate

Before each merge, run all eight acceptance suites on a Mac with Metal. Configure `CALIPER_ACCEPTANCE_PYTHON` with an interpreter that has the test dependencies and native Python modules. Build the WebAssembly views for the UI acceptance suite. [Setup and Build](setup-and-build.md) gives these steps.

```sh
cmake --preset release -DCALIPER_ACCEPTANCE_PYTHON="$PWD/.venv/bin/python"
cmake --build cmake-build-release --parallel 6
CALIPER_REQUIRE_GPU=1 CALIPER_HIDDEN=1 CALIPER_TEST_NO_WINDOW=1 CALIPER_AGENT_OFFLINE=1 \
  ctest --test-dir cmake-build-release --output-on-failure -V \
  -R '^caliper_(instrument|instrument_building|hosted_runs|gpu_programs|piece_path|mnist_agent|mnist_ui_piece|class_separation)_acceptance$'
```

Record a pass for each suite in the pull request. A skip fails this local gate, including a skip for a missing runtime module. Hosted CI can skip without Metal, thus its result does not replace this gate.

The three MNIST instrument suites check real data in their panels and retained sources. Each fixture sets a history capacity of eight steps and fills it before the run pauses. The expected kept count comes from that capacity, and test comments identify the source. This check permits the live path to coalesce updates through its adaptive cadence.

## Environment Variables

| Variable | Effect |
|---|---|
| `CALIPER_DATA_DIR` | Redirects the app-data root so tests never touch user data. Required for manual runs of test binaries and `--hidden`. |
| `CALIPER_TEST_RUN` | Marks a test process for the app-data guard (`src/builder/cmake/CaliperOfflineTests.cmake` sets `1`). |
| `CALIPER_MATCH_REFERENCES` | Overrides the saved image reference directory for match suites (`tests/match_references/`). |
| `CALIPER_BUILDER_TEST_PYTHON` | Python interpreter with `numpy`, `pyarrow`, and Caliper AI (`caliper-agent`) test packages for builder Python suites. |
| `CALIPER_BUILDER_TEST_APP` | Path to a `caliper` executable that `builder_mcp_app` launches. |
| `CALIPER_ACCEPTANCE_PYTHON` | Python interpreter with PyTorch and `caliper._netio` for acceptance suites and `caliper_runner`. |
| `CALIPER_REQUIRE_GPU` | Value `1` turns any missing-GPU skip into a test failure. |
| `CALIPER_TEST_FORCE_NO_GPU` | Value `1` forces device suites to report no GPU so skip paths run locally. |
| `CALIPER_AGENT_OFFLINE` | Value `1` blocks network model calls in builder, runner, and interpretability suites. |
| `HF_HUB_OFFLINE` | Value `1` stops Hugging Face Hub downloads during offline interpretability tests. |
| `CALIPER_REQUIRE_PARITY_APP` | Value `1` fails the comparisons with the app in `draw_parity.spec.ts`, `session_page_parity.spec.ts`, `session_ui_parity.spec.ts`, and `interp_pieces.spec.ts` when the app side, a fixture or the WebAssembly views are absent. Without it, Playwright reports these tests as skipped. |
| `CALIPER_TEST_TIMEOUT_SCALE` | Factor for existing waits that use `caliper_test::scaled_wait()`. The default is `1`. `tools/sanitize.sh` sets it to `4`. |
| `CALIPER_STRESS_SECONDS` | Budget in seconds to start extra passes in the nightly `tsan-stress` job (`2700` in CI). |

## Fast Unit Suite

`caliper_tests` is one executable that needs no window and no GPU. It holds the layers below, one source file per layer.

| Layer | Coverage |
|---|---|
| Manifest | The parser accepts a valid manifest, rejects a missing or malformed field, validates the instrument id and ignores unknown keys. |
| Negotiation | The pre-load checks run in order: epoch, `min_host`, then required services, each with its refusal message. |
| Loader | The loader scans a folder, runs the `hello_world` instrument through its full lifecycle, tears down an old instance before a relaunch, checks the descriptor against the manifest, shows a missing binary as a failed card, and refuses a path-escaping id. |
| Crash guard | A fault or an exception in an instrument call is contained and reported, in the frame call and in a background job. The exception cases use `tests/fixtures/throwing`, a hand-written descriptor that throws across Instrument ABI, which the sugar would otherwise catch. |
| UI recovery | Caliper App unwinds its UI stack after an instrument fault leaves windows, plots, and style pushes open. |
| Frame watchdog | Three consecutive slow frames latch the flag, a good frame resets the streak, and the flag stays until a reset. |
| Services | Each service store and wrapper has its own tests: jobs, device, metrics, feed, artifacts, data and the tensor bridge. |
| Sugar | `CALIPER_INSTRUMENT`, the typed service wrappers, exception capture at the Instrument ABI edge, and a run at a `dpi_scale` of 2. |
| Instrument ABI | `test_abi.cpp` asserts that Instrument ABI structs are standard layout with `struct_size` first, and checks the epoch and every published table. |
| C compile check | `abi_c_check.c` includes every public header, newest first, in a C translation unit. A header that lacks its own includes cannot hide behind another one. |

The build makes the `hello_world` instrument and `throwing_instrument` first, because the loader tests load them from the build folder.

## Fixture Host

`sdk/testing/caliper/fixture_host.h` is a headless fake `CaliperHost`. It serves `caliper.log.v1` and returns `NULL` for every other service. A test can inject a table for any other service with `provide`. The fixture lets an instrument's logic and the sugar run without the UI. Only one fixture exists per process. The CMake target is `caliper::sdk_testing`. See [C++ Sugar](../instruments/cpp-sugar.md) for its use in an instrument's own tests.

## Pixel-Exact Graphics Suite

`caliper_gfx_tests` (`tests/gfx/gfx_main.cpp`) checks the path from a tensor to a texture and the scene core. It opens a hidden window, so it needs a graphical session. Every case reads the texture back from the GPU and compares it byte for byte with a CPU reference.

The suite runs on the backend that the platform offers:

- Metal runs on macOS when a Metal device is present. It also covers the device paths, built from raw `MTLBuffer` allocations: the compute path for `f32` with a lookup table, the blit path for `u8`, stream-ordered updates, and imported allocations.
- Vulkan runs on Windows with the CPU-staged path. Cases that need CUDA hardware run only when a CUDA device is present.

### Renderer Core Rows

The Metal rows check the graphics layer, colormap compute programs and library scene pieces.
The layer rows compare offscreen color, ID and depth targets with CPU expectations.
The colormap rows run `colormap_texture` from layer buffers and imported Metal buffers.
Each output texel must equal `map_f32_to_rgba8`.

The scene view rows draw protocol fixtures at 256 by 256 pixels.
The fixtures cover arrows, boxes, edges, lit and textured meshes, cameras, images and camera-space annotations.
Their expected images are saved PNGs in `tests/match_references/`.
The tests retain the pixel tolerances for edges, interpolation, transparency and lighting.
They do not execute the removed scene compiler.

The standalone suites compare `points@1`, `lines@1`, `arrows@1`, `path@1`, `boxes@1`, `mesh@1` and `surface@1` with saved images.
Their metadata records original camera matrices and pick identities where the fixture needs them.
A pick check reads the piece's ID target at the saved pixel and checks the expected item.
`tests/match_references/README.md` describes the reference source and update procedure.
The current renderer cannot write replacement references through these tests.

`web/test/scenes.spec.ts` checks that every scene fixture draws pieces, produces nonclear pixels and has no notes.
`web/test/draw_parity.spec.ts` compares the same scenes between the app and browser, including color, IDs and picks.
`caliper_scene_tests` checks the CPU scene model, camera, labels and frame-pick decode without a GPU.
[Graphics and Pieces](graphics-and-pieces.md#scene-core) describes the shared view code.

### Timing Rows

The suite also has a timing row on Vulkan with CUDA for the update cost by size and the cost of a create and release cycle against an update, which prints numbers and proves nothing by itself.

Run them with `-s` to see their messages. The layer timing rows run only when requested, with `CALIPER_GFX_LAYER_BENCH=1` ([Graphics and Pieces](graphics-and-pieces.md#backends)). The migration of the renderer core compares them before and after each step, with the benchmarks in `python/bench/`.

### Shader Tests

`caliper_shader_tests` (`tests/shaders/`), also under the `gfx` label, checks the shader programs of the graphics layer on Metal without a window:

- Every generated MSL program compiles on the default device.
- Every compute entry and checked pair of entries becomes a pipeline state.
- The colormap decided by integer keys matches `map_f32_to_rgba8` byte for byte on its boundary cases, with the compiler's fast math on and off.

`web/test/shaders.spec.ts` checks the WGSL of the same programs in headless Chromium on a default and a compatibility-mode device. [Graphics and Pieces](graphics-and-pieces.md#translator) describes the programs and their checks.

### Colormap Proof

The colormap by keys ([Colormap by Keys](graphics-and-pieces.md#colormap-by-keys)) is proved at three levels, on one set of boundary cases. `tests/shaders/colormap_cases.h` holds fourteen ranges, and for each its keys and their neighbors, special values and 65,536 random bit patterns.

- On the CPU, `caliper_tests --test-case="colormap keys*"` compares the C++ decision of `src/host/gfx/colormap_keys.h` with `map_f32_to_rgba8` on those cases. `caliper_colormap_exhaustive` does so for all 2<sup>32</sup> inputs of each range.
- On Metal, `caliper_colormap_gpu_exhaustive` runs the generated `colormap_texture` through the layer, compiled as the layer compiles it, on the same 2<sup>32</sup> inputs of each range. It works in 256 chunks of 4,096 x 4,096 texels that it reads back and compares with the reference in up to 6 CPU threads.
- On the GPU, the `gfx/Metal colormap` rows above and the browser rows of `web/test/shaders.spec.ts` run the same cases through the generated programs.

Each exhaustive test makes 60 billion comparisons. The first takes about 16 seconds and the second about 30 seconds on an M-series Max, in under 10 MB and under 500 MB of resident memory. They are heavy jobs, so their ctest entries carry the label `slow` and skip unless `CALIPER_SLOW_TESTS=1`:

```sh
CALIPER_SLOW_TESTS=1 ctest -L slow --output-on-failure
```

`CALIPER_EXHAUSTIVE_RANGES=<n>` and `CALIPER_GPU_EXHAUSTIVE_CHUNKS=<n>` run only the first n ranges or chunks and then fail, and thus a small case shows the peak memory of a test before a full run.

The browser rows, and `web/test/colormap.spec.ts`, which checks the TypeScript colormap of the Canvas 2D fallback, compare with vectors that the C++ generates. `caliper_colormap_cases <file>` writes the block, inputs and reference colors of each range, and `CALIPER_COLORMAP_CASES=<file>` passes them to Playwright, which skips those tests without it. The web workflow builds the tool with one compiler command and runs them.

### Views Suite

`caliper_gfx_views_tests` (`tests/gfx/gfx_points_view.mm`) draws the points view through an offscreen core.
It compares `points@1` with saved scene images in `tests/match_references/points_view/`.
The cases cover 2-D lattices, point sizes, subpixel positions, colormaps, categorical colors, selections and 3-D depth cues.
CPU, shared-storage and private-storage payloads use the same library piece.

A pixel with a uniform 3 by 3 reference neighborhood must keep that color.
At an edge, it can differ by one level from a color in that neighborhood.
Lattice center pixels also retain the CPU reference colors.
The interaction rows compare hover, click, rectangle and lasso results between CPU and device payloads.
They require a real pick and selection events, then compare the selected pictures.

The optional `CALIPER_GFX_POINTS_BENCH=1` row measures redraw cost by point count.

### WebAssembly Views

Before browser acceptance tests, run `python3 scripts/build_wasm.py` from the checkout under test. The command installs the module and its JavaScript files in `python/caliper/_web/`. The app in `cmake-build-release/` serves those files to the browser by default. The `--no-copy` option leaves the previous installation in place.

The WebAssembly views of Caliper JS draw through the WebGPU backend of the graphics layer. `web/test/wasm.spec.ts` checks it in headless Chromium on SwiftShader and on the machine's GPU, on a default and a compatibility-mode device.

- A frame of compute dispatches, a buffer-to-texture copy, an indexed quad and instanced draws with an ID target, depth and blending goes through the layer with its draw program already released. Every target read back through its asynchronous readback equals the CPU's expectation byte for byte.
- Two more frames check the refusals. The core refuses a draw that samples its own target, and a dispatch that WebGPU refuses is reported through the error scope of its submit.
- The same blueprint compares the fixed heatmaps and points, byte for byte, with a set of pictures saved from an earlier build, and the module itself compares every heatmap texture with `map_f32_to_rgba8`.

`web/wasm/README.md` describes these checks.

The Playwright tests of Caliper JS run in three projects of headless Chromium: `webgpu` on the machine's GPU, `swiftshader` on the SwiftShader software adapter, and `canvas2d` with WebGPU off. The WebAssembly views draw in the two WebGPU projects. The own views of the `<caliper-view>` element, written in TypeScript, draw with Canvas 2D in all three, because they have no WebGPU path ([Renderer Selection](../web/browser-elements.md#renderer-selection)).

- `web/test/views.spec.ts` checks every kind of the element's own views against known data, the color of every cell, pixel and point included.
- `web/test/edges.spec.ts` checks the color of every colormap edge case in both renderers.
- `web/test/points3d.spec.ts` checks the 3-D box, default camera, depth cues and rotate toggle in WebAssembly and Canvas 2D. Four WebGPU cases also compare the initial and replaced payload draws through `points@1`.
- `web/test/renderer.spec.ts` and `web/test/fallback.spec.ts` check which renderer draws a view, with a stub of the loader of the WebAssembly views and without the loader.

Software WebGPU on SwiftShader runs slower than hardware WebGPU, thus two Playwright suites keep targeted stability guards. In `web/test/gpu_marks.spec.ts`, the nightly lasso test calls `test.slow` on the `swiftshader` project to extend its deadline. In `web/test/edges.spec.ts`, `elementPixels` reuses the single PNG capture on `swiftshader` in CI when the element bounds and pixel grid match.

### Hidden Windows

`caliper_gfx_tests` opens its window hidden and never shows or focuses it. On macOS the test process also shows no Dock icon and no menu bar. The suite starts GLFW through `tests/glfw_background.h`, which sets `GLFW_COCOA_MENUBAR` to false and sets the activation policy to `NSApplicationActivationPolicyProhibited` around `glfwInit()` (`src/host/background_process.h`). One case in the suite checks that the policy still holds.

Caliper App uses the same mechanism with `--hidden` or `CALIPER_HIDDEN=1` ([Hidden Window](../reference/cli.md#hidden-window)). The ctest entry `caliper_cli_app_hidden` (`tests/test_api.cpp`) starts the real app this way with `--api`. It uses every endpoint of [Caliper API](../agents/http-api.md) and checks that a capture is a PNG of the hidden framebuffer. It then closes the app with SIGTERM and checks that no process, file, or socket remains. Without a Metal device the entry is skipped.

## Caliper C++ View Part and Live Streaming

`caliper_embed_tests` drives the Caliper C++ view part (`libcaliper`) as a third-party embedder would. It creates an offscreen core, loads the `hello_world` instrument, pumps frames, reads pixels back, shuts down, and checks the refusal gates.

`caliper_live_posix_tests` starts a separate producer and uses the shared-memory reader on macOS and Linux.
It checks discovery, slot claims, view replacement, detach and cleanup after producer death.
It also checks malformed layouts and Linux allocation failure. On Linux it checks that a held producer lock protects a session whose PID has no process, and that a fork child keeps no lock. On macOS the reader uses Metal without a window.

`caliper_live_tests` and `caliper_live_views_tests` cover live streaming on macOS only, in one process over an offscreen core. See [Live Streaming](../python/live-streaming.md). Both check the copy counters of [Rendering](../instruments/rendering.md#copy-counters-and-frame-statistics) on every route:

- An MPS-style heatmap through the shared-memory session, and `MTLBuffer` payloads of every kind, count no copy in their frames.
- A CPU heatmap, image and points payload count their uploads.
- A network snapshot counts its copy into the slot, and series and histogram values count their copy at apply.
- Browser CPU-memory import counts one copy per buffer on a stand-in renderer with no GPU.

`caliper_live_views_tests` also checks that `CALIPER_METAL_STATS` records frame times, GPU times and updates by path, and `caliper_tests` checks the counts of the tensor bridge with its stub renderer. The live tests check the controls of the Caliper Net wire protocol (version 3.1) at three levels:

- The state of the live page on a scripted source: who may control, the rate of `set`, pending values, actions and selections.
- The native stream against a fake script.
- The run bar, drawn on an offscreen canvas and clicked through the ImGui input queue (`src/host/live/live_ui_driver.h`).

The ctest entry `caliper_app_live_controls` (`tests/test_net_hub.cpp`) starts the real app hidden with `--url` on a hub in the test process. It checks the run bar while the fake script runs past the step of its last change of state. With `CALIPER_TEST_UI` it clicks Pause, types a parameter value, runs an action and shift-drags across a heatmap. It checks the run bar and what the script received, once with the hub's `--allow-control` and once without.

## Caliper CLI

The entries named `caliper_cli_*` (label `cli`) run the `caliper` executable as a user runs it, through `tests/cli_run.cmake`. Each entry checks the exit code and the output. The entries run with `CALIPER_INSTRUMENT_PATH` unset and with `CALIPER_DATA_DIR` on a folder that must not exist after the run. This proves that the read-only subcommands create nothing in the app-data folder. `caliper_cli_new_builds` (labels `cli` and `sdk`) configures, builds, and tests the project that `caliper new` writes against the installed Caliper SDK.

`caliper_cli_shot_temp` and `caliper_cli_shot_data_dir` (labels `cli` and `shot`) run [`caliper shot`](../reference/shot-and-serve-commands.md#caliper-shot) on the `hello_world` fixture through `tests/shot_run.cmake`. `caliper_png_check` checks that the image has the requested size and is not one flat color. The first entry runs without `CALIPER_DATA_DIR` and checks that the temporary data folder is gone and that nothing exists under `HOME`. The second entry runs with it and checks that the instrument's data folder exists and that no `imgui.ini` was written. Without a GPU both entries are skipped, unless `CALIPER_REQUIRE_GPU=1` makes the skip a failure.

Caliper has no fallback renderer ([No Fallback Renderer](../instruments/rendering.md#no-fallback-renderer)). Four entries check the refusals where the renderer cannot start, on any machine and with no GPU:

- `caliper_cli_app_no_renderer` and `caliper_cli_shot_no_renderer` run the hidden app and `caliper shot` with the test variable `CALIPER_TEST_RENDERER_FAIL=1`, which makes the start of the Metal or Vulkan renderer fail.
- `caliper_cli_app_renderer_gl` and `caliper_cli_shot_renderer_gl` run them with `CALIPER_RENDERER=gl`.

Each checks the exact message and exit code 1, and that the run left at most the empty data folder. The `embed/refusal` cases of `caliper_embed_tests` check the same for the Caliper C++ view part. `caliper_core_attach_canvas` returns 0 with the message in `caliper_core_last_error`, and `caliper_core_create` refuses `CALIPER_RENDERER=gl` with the message in the log of the embedder.

## Test Data Location

No test reads or writes your own app-data folder. ctest runs every entry with `CALIPER_DATA_DIR` on `test-app-data/` in the build folder and with `CALIPER_TEST_RUN=1`. The file that `caliper_offline_tests()` writes (`src/builder/cmake/CaliperOfflineTests.cmake`) sets both, so an entry cannot forget them. Some entries replace that folder with their own:

- Every test binary that opens the stores uses `tests/app-data/<binary>`. These binaries are `caliper_tests`, `caliper_embed_tests`, the live suites and `caliper_catalog_providers_tests`.
- Every command-line test has its own `CALIPER_DATA_DIR`.
- Every test that starts the hidden app, `caliper shot` or a producer gives that process its own folder.

`CALIPER_DATA_DIR` moves the entire app-data folder into the build folder. Stores, instrument data folders, `imgui.ini`, live session files, stream files, `api.json` files, and user instruments stay there. The Caliper Py tests (`python/tests/conftest.py`) set `CALIPER_TEST_RUN=1` and give every test a temporary `CALIPER_DATA_DIR`.

The app-data guard backs this up ([Folders and Environment](../reference/folders-and-environment.md#app-data-folder)). A test or hidden run that would use your own app-data folder stops at once with exit code 1, before it creates anything there. The guard applies to `--hidden`, `CALIPER_HIDDEN=1`, any `CALIPER_TEST_*` variable and any test binary, because each binary links `tests/test_run_marker.cpp`. A test binary that you run by hand, from a shell or an IDE, thus needs `CALIPER_DATA_DIR`, as ctest gives it.

`caliper_test_data_guard` (labels `cli` and `shot`, `tests/data_guard_run.cmake`) runs the typical launches with `HOME` on a stand-in folder: the hidden app, `caliper_embed_tests`, `caliper shot` and `caliper.serve()`. It checks that each refusal happens and that nothing appears in the stand-in's app-data folder. A test that needs another root, such as the embedding tests of `CaliperCoreDesc.data_dir`, sets its own.

## Instrument and Adapter Tests

`caliper_torch_tests` tests the torch adapter in `sdk/include/caliper/adapters/torch.hpp`. It links libtorch and exists only when torch is enabled, which keeps the torch link cost out of `caliper_tests`.

## Package and Boundary Tests

`caliper_sdk_install` (label `sdk`) proves that an instrument builds against Caliper SDK alone and cannot include `<caliper/embed.h>`. It installs the `sdk` component into a work folder and builds `tests/sdk_install_probe` and `examples/hello_world` with only `-DCMAKE_PREFIX_PATH` set. It runs the probe, checks the library and stamped manifest of `hello_world`, and fails if either build reads the source tree. It also builds an instrument that includes `caliper/embed.h` against every Caliper SDK target, and each build must fail. `tests/sdk_install_probe/run.cmake` holds the steps, and `CALIPER_SDK_PROBE_DIR` sets the work folder. See [Caliper SDK Package](../instruments/sdk-package.md).

`caliper_embed_install` (label `embed`) does the same for the Caliper C++ view part. It installs the embed component alone and checks the installed tree. On macOS it checks that the library exports exactly the C functions that `libcaliper` defines. It builds `examples/embed_host` against the install and runs it offscreen on a copy of the `hello_world` fixture. Without a GPU the run is skipped, unless `CALIPER_REQUIRE_GPU=1` makes the skip a failure. `tests/embed_install/run.cmake` holds the steps, and `CALIPER_EMBED_PROBE_DIR` sets the work folder. See [Caliper C++ View Part Reference](../cpp/embedding-api.md).

`caliper_theme_colors` (label `boundary`) runs `scripts/check_theme_colors.py`. The script fails if `src/host/ui/sternbild_theme.h`, `src/host/ui/sternbild_theme_colors.inc`, `src/host/ui/sternbild_theme.cpp`, or `src/host/ui/sternbild_fonts.h` holds a manual color literal outside the region marked `colours without a token`. Without explicit file arguments, the script also checks that generated theme and colormap files match `scripts/shared_colors.json`, like `python3 scripts/shared_colors.py --check`. `caliper_theme_colors_script` runs the tests of the script.

`caliper_host_names_no_instrument` (label `boundary`) runs `scripts/check_host_names_no_instrument.py`. The script fails if the `[instrument]` id or name of a manifest under `instruments/` or `examples/`, or a window title that their sources pass to `ImGui::Begin()`, is a whole string literal in `src/` or `include/`. The script skips comments. CMake registers the test only when it finds Python 3.

## Builder Suites

With `CALIPER_WITH_BUILDER` on, the default except on Windows, the build also compiles the builder under `src/builder/`. CTest then runs those tests beside the tests of Caliper App. Each module has a doctest executable registered as `builder_<module>`, such as `builder_blueprint`, `builder_loaders` and `builder_session`. Other entries run Caliper MCP (`caliper-mcp`), `caliper-acp-harness`, and `caliper-builder-host` as child processes against a stub agent. `builder_agent_py` runs the pytest suite of Caliper AI (`caliper-agent`). The command `ctest --test-dir cmake-build-release -R '^builder_'` runs only these suites.

Two environment variables control the entries that need outside tools:

- `CALIPER_BUILDER_TEST_PYTHON` names an interpreter with numpy, pyarrow and the test dependencies of `caliper-agent`. Without it, the cases that run Python are skipped and say so.
- `CALIPER_BUILDER_TEST_APP` names a `caliper` executable. Without it, `builder_mcp_app` is skipped. With it, the entry runs `caliper-mcp` against that app.

The builder session in the app has its own entries. The entries that start the hidden app are skipped without a Metal device, and all of them run with `CALIPER_AGENT_OFFLINE=1`. The hidden app takes scripted input through `CALIPER_TEST_BLUEPRINT_UI`.

| Entry | Coverage |
|---|---|
| `caliper_app_session`, `caliper_app_session_hidden` | The session in `src/host/builder/app_session.h`. The first uses a fake frame loop. The second runs a command script ([Workspace](../reference/cli.md#workspace)) that imports a CSV file, builds and saves a blueprint-based instrument and renders a panel, then checks the workspace and its journal. |
| `caliper_app_route` | The route of an outside agent against the real app, started with `--hidden --api --api-port 0 --api-token-file <file> --workspace`. It imports a Parquet file and a safetensors file, builds, saves and opens the three-panel instrument, and captures a non-blank frame through Caliper API. Then it runs `caliper-mcp` and `caliper shot --launch` against the app. |
| `caliper_app_live_entropy` and four `caliper_app_live_*` entries | The case "plot attention entropy per layer while it trains" (`tests/test_app_live.cpp`, macOS), and the landing screen and live page of the hidden app. `caliper-attention-producer` is a test tool with its own hub and no torch. The entries cover stream attach and detach, a second stream, Home from the live page, and dropped files. |
| `caliper_app_save_new`, `caliper_app_save_open`, `caliper_app_save_close` | The "Save changes to <name>?" question, through the `save` and `close` steps of the input driver. `app.launch` never asks. |
| `caliper_app_launch_mcp`, `caliper_app_launch_agent`, `caliper_app_launch_reply` | A launch from the origin `mcp` or `agent`, through `POST /v0/instruments/{id}/launch` and `app.launch`. Over unsaved changes it waits on an approval card and answers `PENDING_APPROVAL` until the person decides. |
| `caliper_widget_surface`, `caliper_widget_surface_gpu`, `caliper_widget_surface_agent`, `caliper_widget_app` | The inline surface of Caliper AI (`src/host/builder/widget_surface.h`), headless, offscreen, with the real `caliper-agent` on a scripted model, and in the hidden app. The agent entry skips without `CALIPER_BUILDER_TEST_PYTHON`. |
| `caliper_approval_cards`, `caliper_approval_cards_app` | The approval cards (`src/host/builder/approval_cards.h`): Approve, Deny (`command.denied`), timeout, conflict and destructive commands, then the same through the real `caliper-mcp` and `CALIPER_TEST_APPROVALS`. |
| `caliper_builder_pane`, `caliper_builder_pane_gpu`, `caliper_builder_app` | The builder pane (`src/host/builder/builder_pane.h`), headless, offscreen with `caliper-builder-shot`, and as a whole build in the hidden app. |

## Overhead Targets

A measured overhead share or throughput is a target, not a gate. The test prints the value with its target in one line, such as `overhead share 0.0187 (target 0.02): digit_bars`, and adds a line that starts with `warning:` on a miss. It fails only above twice the target overhead, which is a share above twice its target or a throughput below 90 % for the target of 95 % (`python/tests/overhead_targets.py`).

## Desktop MNIST Acceptance

On the GB10, set `CMAKE_INSTALL_PREFIX` to the prefix of the Linux package with the MNIST demo. The MNIST UI, Class Separation, M17 and Finished Stock tests use the app and Python environment in that package.

The installed app uses Metal and MPS on a Mac. On the GB10, it uses Vulkan and CUDA in an Xorg session. Both systems use the same desktop driver (`tests/programmable_graphics/linux_desktop.py`). Set `APP` to the installed executable.

| System | Executable |
|---|---|
| Mac | `Caliper.app/Contents/MacOS/caliper` |
| GB10 | `bin/caliper` in the installation prefix |

On a Mac, set `CALIPER_DATA_DIR` to the runtime folder if the installation uses a custom prefix. The default folder is `~/Library/Application Support/Caliper`. The driver checks the installed Python package and gives the app a separate data folder.

Use a Python interpreter with `tomllib` and a complete MNIST cache. Set `CALIPER_MNIST_DATA_DIR` to the folder that contains `MNIST/raw`. Run this command from the source folder.

```sh
python3 tests/programmable_graphics/linux_desktop.py --app "$APP" --work build/desktop-check
```

Open Demos, select MNIST, and click Launch. The driver checks the device and the final step of the managed run. It checks the active instrument and the panel data before each capture. The driver saves a PNG for Class Separation, Stroke Evidence, Decision Boundary, Digit Occlusion and Spatial Robustness. Close the window when the driver asks. The private folder contains the captures, the log and `result.json`.

## Instrument Acceptance

The ctest entry `caliper_instrument_acceptance` (`tests/instruments/driver.py`) is the instrument acceptance test. It runs `python/caliper/examples/mnist.py` with `--mode app` and `--print-lr`, where `caliper.watch` publishes the model graph and optimizer learning rate. It starts the hidden app on the stream of the script and `caliper-mcp` as a child, and it sends `tests/instruments/transcript.jsonl` through Caliper MCP tools. The agent creates a blueprint, a scene panel bound to `live:model` and a slider bound to `param:lr`, and it changes `lr` after an approval card. The test then waits for the line of the script that shows the new rate at its next step. Last, a call of `events_wait` for picks must be held, and it must return the pick on `fc1` with the panel id, the entity and the item index.

The test waits on output lines, events and published state, never for a fixed time. The entry needs a Python with torch and torchvision, which `CALIPER_ACCEPTANCE_PYTHON` names (the default is the builder test Python). It also needs the native sender `caliper._netio`, which `scripts/build_netio.py` builds into `python/caliper/`. The driver puts that folder on `PYTHONPATH`. The entry exits with code 77, which ctest reports as skipped, when the app, Metal, torch or the sender is missing.

The hidden app takes the input of the test through `CALIPER_TEST_UI` and the decisions on cards through `CALIPER_TEST_APPROVALS`. The app reads both only with `--hidden`. The blueprint page adds three steps to the grammar of `CALIPER_TEST_UI`:

| Step | Meaning |
|---|---|
| `panel <id>` | Waits until the blueprint page draws the scene of the panel |
| `held [<kind>]` | Waits until a call of `events.wait` waits on the event ring, for that kind when it is given |
| `pick_panel <id> <fx> <fy>` | Clicks the panel at the fractions of its width and height, such as `0.5 0.5` |

In CI, the `macos` job builds a Python with torch, torchvision and the native sender, passes it as `CALIPER_ACCEPTANCE_PYTHON`, and runs `caliper_instrument_acceptance` as its own step. That step fails when the test skips because torch or the sender is missing, and it accepts a skip because the runner has no Metal device. The same job builds the WGSL compiler library from source with Rust, builds `caliper._producer`, and runs `caliper_gpu_programs_acceptance` as its own step. That step fails for any skip except a missing Metal device.

## Hosted Runs Acceptance

The ctest entry `caliper_hosted_runs_acceptance` (`tests/hosted_runs/driver.py`) is the hosted runs acceptance test. It starts the hidden app with no script and `caliper-mcp` as a child. The driver copies `python/caliper/examples/mnist.py` and `tests/hosted_runs/infer.py` into a throwaway workspace and sends `tests/hosted_runs/transcript.jsonl` through Caliper MCP tools. The model runner of the app starts and stops the scripts as managed runs. The Training Debugger adds run forks, and the test verifies that `run_fork` refuses until then.

The test waits for events and published state. `tests/CMakeLists.txt` defines it only when the platform is not Windows, `CALIPER_WITH_BUILDER` is on and the Python of the instrument test is set. It has the labels `hosted_runs` and `acceptance`. The default driver limit (`--limit-s`) is 280 seconds. The test runs with the Python that `CALIPER_ACCEPTANCE_PYTHON` names. If the app, Metal, or torch is absent, the test exits with code 77 and CTest reports a skip.

## GPU Programs Acceptance

The ctest entry `caliper_gpu_programs_acceptance` (`tests/gpu_programs/driver.py`) is the GPU programs acceptance test. It starts the hidden app with no script and `caliper-mcp` as a child, and it runs `python/caliper/examples/mnist.py` as a managed run. The WGSL sources of the programs are the files `grid.wgsl`, `heat.wgsl`, `writer.wgsl` and `slow.wgsl` in `tests/gpu_programs/`. The piece `grid_material` that the agent writes is the manifest `material_piece.json` with the files `material_derive.wgsl` and `material_draw.wgsl`. The file `tests/gpu_programs/transcript.jsonl` sends the steps through Caliper MCP tools.

The agent adds a geometry program over the weight `fc1.weight` and a pixels program over `fc2.weight`. Then it writes the piece `grid_material`, whose derive half places a point for each of the first 512 values of `fc1.weight` where the geometry program places it, and whose draw half colors each point from orange to yellow by its value. Its first version has a typo in its draw half: `piece.update` must refuse it with `program.compile_failed` and a message that names `draw.wgsl`. The corrected version goes into the workspace, and `program.create` places it in the scene panel with `fc1.weight` bound. Both halves must compile, the derive half must run in the script and the draw half must draw a resource version. Both must stay inside their budgets: the instance must still run, with a cadence `every` of at least 1 and the memory of each half within its limit. The driver takes a capture of the empty scene, one with the geometry, one with the image panel and one with the piece, and it compares them by counts of pixels, not by eye. The geometry must change at least 300 pixels of the empty scene. The piece must give at least 50 yellow pixels in the lower left quarter of the frame, and at least ten times the count of the capture before it. A program that declares the model tensor writable must fail with `program.writes_input` and must not appear in `program.status`. A program over its `time_ms` must give a `program` event of change `warned` with the code `program.slow_pass`. It must continue to run and draw with an `every` above its `every_min`, while the step of the run keeps growing. Later, an image panel shows the view of the program `slow`, and the capture `slow-badge` shows the Slow badge with the median pass time of the program on that panel. `program.status` must report a cadence `every` of at least 1, a last pass time and the memory in use. Then the test waits up to 90 seconds until the measured `overhead_share` of the geometry program reaches its target of 0.04, the budget of the cadence. A share above 0.04 after the wait gives a warning, and a share above 0.08 fails. The test does not assert a value of N.

A toggle bound to `intervene:fc1` is clicked through `CALIPER_TEST_BLUEPRINT_UI`, which waits for files that the driver writes. The mean of five losses while the toggle is on must be above three times the mean before it, and the mean after its release must be below half of the mean while it was on. The driver takes the SHA-256 of the app, of `caliper-mcp`, and of each file of Caliper Py before and after, and the lists must be equal. Last, no process that the driver started may be alive, by its pid. The test waits on events and published state, never for a fixed time.

`tests/CMakeLists.txt` defines the entry only when the platform is not Windows, `CALIPER_WITH_BUILDER` is on and the Python of the instrument test is set. It has the labels `gpu_programs` and `acceptance`. The default driver limit (`--limit-s`) is 280 seconds. It exits with code 77, which ctest reports as skipped, with the reason printed, when the app, Metal, torch, numpy, the native network sender `caliper._netio`, the producer module `caliper._producer` or the WGSL compiler library is missing. The producer module needs `CALIPER_BUILD_PYTHON=ON` and its file in `python/caliper/`, and the compiler library needs `CALIPER_WGSL_FROM_SOURCE=ON`, which needs Rust.

## Programmable Graphics Tests

Pieces have tests at several levels. Each refusal that [Pieces](../agents/pieces.md#refusals) lists has a case at the level of the runtime that gives it.

| Level | Entry | Coverage |
|---|---|---|
| Builder | `builder_programs`, `builder_blueprint`, `builder_session`, `builder_commands`, `builder_mcp` | The names, files, imports, hash and layouts of a piece, the manifest checks with one case for each code, the composers of both halves, the codec and validator of the blueprint, the piece commands with their pins and undo steps, the command table, and the resources of `caliper://library/` (`src/builder/programs/tests/`, `src/builder/session/tests/test_piece_commands.cpp`) |
| Draw runtime | `caliper_gfx_draw_tests` | The draw half on the recording backend of the graphics layer: install, the order of the passes, a skipped pass, the checks before anything is made, a pass that does not compile, the layout of a version, the reset rules of the draw buffers, the warning after 30 slow frames and its clear under budget, the late frames judged by their GPU time or three in a row, the heavy frames in a row, the frame whose time the backend no longer keeps, the time rules of library, workspace and inline pieces, the stop at the 30 s hang guard, an index version with no elements, the copy that a pick keeps of its frame's version, the draw memory, the decode of PROGRAM with the hash and the origin, and the draw host with its camera conflict (`src/host/draw/tests/test_draw_runtime.cpp`) |
| Metal rows | `caliper_gfx_tests` | The cases named `gfx/Metal pieces` (`tests/gfx/gfx_pieces.cpp`). The field draws as the CPU reference of its fragment, the arcs draw instanced and additive with an ID for each arc and the bloom of their glow, a slow pass warns on its program while both programs keep drawing, a compute pass of the draw half feeds an instanced draw with state, reset and depth, and the scene view draws its programs after its scene |
| Derive half | `caliper_producer_tests` | The derive half in the producer runtime on Metal: passes in order with the contents kept, clears and counters, read-only tensors, bounds, sizes, slow passes, long passes waited to GPU completion, failed command buffers, device loss, a rebind and a texture |
| Library piece | `caliper_points_match` | The piece `points@1` against saved Metal images and original pick identities, including the live points view depth cues (`tests/points_match/`) |
| Host | `caliper_blueprint_runtime` | The `programs` cases: the item map gives the fields and the index of an item and refuses an item past the count, the text table gives a label at each valid anchor, and a piece in a scene panel is picked at its pixel, writes a select state and places its labels |
| Python | `python/tests/test_programs_pieces.py` | The facade of the script: an instance installs, the derive half runs and publishes RESOURCE, a draw half relays to a viewer, the backlog of RESOURCE frames stays bounded, a viewer gets the first chunk of a pass with the pass or skips the pass, a version above 8 MiB goes in parts that come back whole, each part only while the viewer's queue has room, a piece that publishes 64 MiB at every pass keeps its overhead share, and a pass above 128 MiB per buffer, 256 MiB per texture or 512 MiB in total stops the program with `program.resource_too_large` |

The wire frames have golden files and codec tests in all three languages, as [Wire Golden Frames](#wire-golden-frames) describes. The folder `tests/fixtures/wire_v3/v3_2` holds the frames of PROGRAM for an instance of a piece and of RESOURCE, and the invalid frames that each codec refuses.

### Piece Path

The ctest entry `caliper_piece_path_acceptance` (`tests/piece_path/driver.py`) follows one piece through the whole path. It starts the hidden app with no script and `caliper-mcp` as a child, and the model runner starts `python/caliper/examples/mnist.py` in a throwaway workspace. The driver writes the workspace piece `row_norms` with `piece_update`. Its derive half reads the weight `fc1.weight` and writes the norm of each row, and its draw half draws one bar for each row with an ID. The driver then creates an instance of it in a scene panel with `program_create`.

The driver waits for the event `compiled` of both halves and checks each step by state, not by eye:

- The status of the instance has the kind `piece`, and the hash that the script runs equals the hash of the pin.
- `program_read` gives the elements of the newest version, and each element has its row index and the norm of that row. A later version and the step history hold at least two versions, and a read at an older step gives the version that was newest then.
- The `draw` object of the status is `running` with a `resource_step`, and the panel gains at least 2,000 blue pixels against a capture of the empty panel.
- `selection_set` with `program` and `item` gives the fields of row 5 and a `pick` event. The linked selection then marks the bar, which adds magenta pixels.

The driver writes three captures, `empty`, `drawn` and `picked`, into `piece-path-captures` of the build folder. The entry has the labels `pieces` and `acceptance` and the conditions of the GPU programs test. The default driver limit (`--limit-s`) is 240 seconds. It exits with code 77 only when the machine has no Metal device or the Python modules `caliper._netio` and `caliper._producer` are not built, and its last line names the reason. Anything else that is missing fails it. The Build workflow runs it in a step of its own, which accepts only the skip for a missing Metal device.

### Programmable Graphics Acceptance

The ctest entry `caliper_programmable_graphics_acceptance` (`tests/programmable_graphics/driver.py`) is the acceptance test of programmable graphics. It starts the hidden app with no script and `caliper-mcp` as a child, and the model runner starts `python/caliper/examples/mnist.py` as a managed run. The driver sends the tool calls of an agent that has only Caliper MCP tools, builds the MNIST probe instrument from the pieces of `tests/programmable_graphics/pieces`, and writes the calls it sent as `transcript.jsonl` into its work folder.

1. It hashes the app, `caliper-mcp`, and Caliper Py.
2. It opens a blueprint file of a foreign colleague with an inline piece. The program of that piece has the state `review`.
3. It starts the run and pauses it while the agent builds. `piece_list` of the library holds `points@1` and the four library modules, and `piece_show` of `points` has a draw file.
4. `piece_check` accepts both `digit_ring` and `confusion_grid`, and `piece_update` writes them as version 1.
5. The agent creates the scene panels `digits` and `matrix`, the programs `digit_bars` and `confusion_view`, the loss and accuracy curves, the chart `class_scores` of the per-digit series and an intervention toggle, and sets the layout with `layout_set`. The blueprint holds no entity. After the run resumes, both halves of both programs give the event `compiled`.
6. `program_read` of `digit_bars` gives the ten digit metrics. Captures of `digits` and `matrix` differ from their empty captures in at least 2,000 pixels.
7. As training progresses, probe accuracy rises well above uniform chance while the loss falls, and `cursor_set` scrubs between the first kept step and the live step.
8. `selection_set` on a digit column gives the event `pick` with `digit`, `total`, `correct`, `errors` and `accuracy`. The state `digit` equals the picked digit, and the capture of `matrix` changes.
9. After accuracy settles, the driver pauses the run and ablates `fc1` with `intervene_set`. Advancing single steps drops probe accuracy near random chance, and clearing the intervention restores accuracy.
10. The Training Debugger adds run forks. Until then, `run_fork` refuses with `run.fork_unavailable`, shows no card, and starts no child run.
11. A slow copy of `confusion_grid` whose fragment pass loops (`burn_fs`) states a `draw.frame_ms` of 4 ms. It is written as a piece and placed in a panel of its own. The event `warned` names the program, `program.draw_over_time` and a draw pass. Both programs keep drawing, and the step of the run still rises.
12. The `overhead_share` of each derive half is printed with its target of 0.02. A share above 0.02 gives a warning, and a share above 0.04 fails.
13. After the run stops, no process that the test started is alive, and the SHA-256 of the files has not changed.

The driver waits for events and published state. The entry has the labels `programmable_graphics` and `acceptance`. The default driver limit (`--limit-s`) is 900 seconds. It exits with code 77, which ctest reports as skipped, with the reason printed, when the app, Metal, torch, torchvision, the native sender or the producer module is missing. The captures go to `tests/programmable_graphics-captures` in the build folder.

### Draw Parity

The folder `tests/draw_parity/` compares Caliper App and Caliper Web on the same frame. A fixture holds two instances, `attention_field` and `ring_arcs`, as PROGRAM frames and one RESOURCE frame for each, thus no training runs. `caliper_draw_parity_tests` checks what needs no GPU: the frames, the decode with the hash of the pin, the packed params, the refusals of the module, and an install of each program on the recording backend. `caliper_draw_parity_app` draws the fixture with the draw runtime of the app on Metal into a folder of the build. It exits with 77 and prints the reason when no Metal device exists.

The browser side is `web/test/draw_parity.spec.ts`. It draws the same frames with the WebAssembly module in headless Chromium. Both sides run the same draw runtime, `caliper_draw::DrawRuntime`, on the same data. Thus each program of the browser must give the same count of draw records and the same sum of instances as the app. The app writes these counts into `app/counts.json`. If the app drew and this file is missing, the test fails.

The test then compares the color and the ID targets with the files of the app. An interior pixel has one ID in its 3 by 3 neighborhood in both images. It must have the same ID and the same color in both images. The color rule accepts two pixels when their CIELAB difference ΔE*ab is at most 2.3 and their alpha is equal. `web/test/color.ts` converts sRGB to CIELAB with the sample code of the W3C CSS Color Module Level 4. The reference white is the D65 white of sRGB for both colors.

The value 2.3 is the just noticeable difference of ΔE*ab in Section 6.2 of a survey by Mokrzycki and Tatol. The survey is "Colour difference ΔE - A survey", Machine Graphics and Vision 20(4), 2011. It attributes the value to Nickerson and gives no measurement of its own. On a correct tree, the largest ΔE*ab of an interior pixel outside the bloom is 1.548 on SwiftShader and 0.751 on WebGPU. A difference of one level in each channel never gives more than 1.932.

The bloom of the glow target is a special case. The arcs go into the glow target at half size, and one renderer can cover a texel that the other renderer does not cover. The bloom then spreads that texel over its neighborhood. Thus an interior pixel in the bloom of the app with a ΔE*ab above 2.3 counts as an edge pixel of the glow target. On SwiftShader, 392 of the 45,283 bloom pixels of `tower_arcs` are above 2.3, up to 24.9. WebGPU shows no difference in the bloom, and the draw counts check the passes of the bloom exactly.

An edge pixel may differ. The test counts the edge pixels that differ and take neither side, together with the bloom pixels above 2.3. It reports their share of the image, but it does not check it. The test prints the count of pixels off the background and the count of pixels with the ID of the program. It prints the counts of the app in `app/report.txt` beside them, but it does not check them.

A second case sends the draw halves over a connection as PROGRAM and RESOURCE. The scene view `tower` of the module must draw each program of its panel with the counts of the app. It must also refuse the bad programs. The test prints the count of pixels in the colors of the arcs. It checks only that this count is above 0, which means that the arcs are visible. Without the app side, each program of the panel must give more than 0 draw records, because no count of the app exists.

A third case compares the scene fixtures that `caliper_scene_parity_app` draws with the library pieces. The fixtures are the lines of `scene/report.txt`, and each line must start with `drawn`. The same color and ID rules apply, and a pixel without the ID of a piece is an edge pixel. A pick at each point of the app must give the hit of the app. The number of picks is the exact number in the files of the app. The test reports the largest gap of a picked position and the largest difference of the pixels with the ID of a piece, but it does not check them.

Each test records its figures in the file `parity-metrics-<test>-<project>.json`, in the shots folder and in `CALIPER_DRAW_PARITY_CAPTURES` when it is set. The test also attaches the figures as `parity-metrics` and prints them in one line that starts with `metrics`. The file holds the counts that the test checks and the values that it only reports. These values are the shares of edge pixels, the ID cover gap, the gap of a picked position and a histogram of ΔE*ab. In CI, the job summary shows the `metrics` lines, and the artifact `macos-parity-metrics` holds the files.

The test runs in the nightly macOS lane with the browser on SwiftShader. It waits on a written frame and never on a fixed time.

### Instrument Page Parity

`web/test/session_page_parity.spec.ts` compares the MNIST probe dashboard with the native app. The recording in `tests/draw_parity/dashboard` supplies the data and `tests/draw_parity/pieces` supplies the workspace pieces. CTest runs `caliper_draw_parity_dashboard_app` to draw the fixtures on Metal. It saves the active and paused dashboard and the covered instrument. Each capture has the `page.snapshot` answer that supplies its data.

The browser applies each snapshot to the WebAssembly module. For the active dashboard, it copies the canvas during the same task as the module's draw. Each program must run at the recorded step with the same draw and instance counts as the native app. Each program's frame count must increase by the number of module frames since the last diagnostic update. The test also compares layout rectangles, tab labels, and the text and bounds of scene labels.

`web/test/session_ui_parity.spec.ts` compares captured UI pieces with `caliper_ui_parity_app`. It replays the recorded clicks, wheel input, and drag on the browser canvas. It compares healthy, interaction and vector panels before and after input. It also compares the error card and its reported error. The comparisons check the widget bounds and local states from the native report.

Both comparisons apply the same color and alpha rule to interior pixels in each region. Both hosts draw text with ImGui, and the tests include text pixels. The tests report edge differences and the share of identical pixels. The nightly job keeps these metrics and the failure captures.

### Dashboard Viewer Acceptance

`caliper_dashboard_viewer_acceptance` opens the app's Viewer link in headless Chromium. The hidden app manages a live run of `python/caliper/examples/mnist.py` on PyTorch MPS. The dashboard uses the workspace piece `digit_ring` in one scene panel and the inline piece `confusion_grid` in the other.

The test runs both browser projects, `webgpu` and `swiftshader`. In each project, both programs must run, and each panel must contain at least 500 pixels that differ from its background. The test counts those pixels in the same task as the module frame. After the app opens another blueprint, the test checks the saved dashboard's banner and panel states.

The driver (`tests/programmable_graphics/viewer_driver.py`) needs the app, Caliper MCP, NumPy, PyTorch with MPS, torchvision, and the native sender and producer modules. It also needs Node, the web packages, headless Chromium, and the WebAssembly views in `python/caliper/_web/`. The driver exits with code 77 when a prerequisite or PyTorch MPS is absent. Broken imports, MPS probe errors, and browser driver errors fail the test.

Hosted macOS runners expose no GPU for PyTorch MPS, thus the hosted CI step emits a `notice` on a GPU skip. `CTest summary` lists the skipped test and its reason in both the CI log and the job summary. Any non-GPU prerequisite skip fails the CI step. On a GPU machine such as the local Mac Studio gate, set `CALIPER_REQUIRE_GPU=1` to fail any skip:

```sh
CALIPER_REQUIRE_GPU=1 ctest --test-dir cmake-build-release \
  -R '^caliper_dashboard_viewer_acceptance$' --no-tests=error --output-on-failure -V
```

### Browser Session Acceptance

`caliper_browser_session_acceptance` uses the dashboard viewer driver with `--session`. It starts the hidden app and a live MNIST run on PyTorch MPS. It uses the app Open in Browser action for each Chromium project, `webgpu` and `swiftshader`. `CALIPER_TEST_OPEN_URL` supplies each link to the driver.

The test checks one successful launch code exchange and removal of the token from the page address. It checks successful `page.snapshot` reads from origin `ui` and requires the page to send no other command. Each project must draw both programs and show at least 500 non-background pixels in each scene panel.

The final project keeps the same browser tab open while the app opens another blueprint. The test checks the saved dashboard banner and panel states, then requires another successful snapshot in the same session. The driver and browser verifier are `tests/programmable_graphics/viewer_driver.py` and `tests/programmable_graphics/viewer_page.mjs`.

The entry has the same prerequisites as [Dashboard Viewer Acceptance](#dashboard-viewer-acceptance). It has the labels `programmable_graphics` and `acceptance`. It uses the `gpu` and `mnist` resource locks and sets `TIMEOUT 0`. Missing prerequisites return 77. Set `CALIPER_REQUIRE_GPU=1` to fail a skip on a GPU machine.

```sh
CALIPER_REQUIRE_GPU=1 ctest --test-dir cmake-build-release \
  -R '^caliper_browser_session_acceptance$' --no-tests=error --output-on-failure -V
```

## Instrument Building Acceptance

The ctest entry `caliper_instrument_building_acceptance` (`tests/instrument_building/driver.py`) is the acceptance test of instrument building. It starts the hidden app with no script and `caliper-mcp` as a child, and it runs `python/caliper/examples/mnist.py` with `--watch-activations` as a managed run started by `run_start`. The driver builds an instrument on that run with Caliper MCP tools only. It approves the cards through `CALIPER_TEST_APPROVALS` and moves the learning rate slider through `CALIPER_TEST_BLUEPRINT_UI`, which waits for files that the driver writes.

The driver checks each part by state, events and panel data, not by eye:

- A scene panel holds a terrain from the `surface` operator over `live:fc1.act`. Its row count in `panel_data` rises while the run trains, and the loss is a line entity in the same scene.
- The entry of `live:fc1.act` in `catalog_list` has the warning of the shared cadence, which says how many steps apart the view updates and why.
- A pick on the terrain through `selection_set` gives a `pick` event with fields and writes the state `sample`. The version and the values of the heatmap that reads the state through a reference change.
- A narrower `window` range state leaves terrain rows whose `x` values stay inside the window.
- The transport holds the cursor at an earlier kept step of the activation source, which the terrain's rows show. The heatmap and the terrain state that step, and the series panels hold no later step. One step back, the cursor can stand at a step that only the loss keeps, and the heatmap and the terrain then show their newest value at or before it. Then the cursor is live again.
- Updating state `measure` changes the values of the heatmap, and updating state `palette` changes at least 500 pixels of a render of the terrain at a held step.
- The bound text renders in a text panel. A text panel gives the bound value and not the formatted string, thus the driver checks the three inputs: the step of the cursor, the sample and the value at that step.
- The blueprint holds a threshold line and a marker in a series panel, a band and a marker, and a layout that uses shares and a minimum. The data of a panel gives no rectangles of placed labels, so the driver checks that the annotations exist and that the threshold changes a render. It does not check that labels avoid each other.
- A person's drag changes `lr` in the run, and `intervene_set` and `intervene_clear` ablate `fc1` and release it.
- A source from `live:fc2.act` with a `surface` step runs as the program `operator.head_surface.0` in the script, draws as an entity and is removed again.

The driver waits on events and published state, never for a fixed time. A terrain row comes with a step that the app keeps, at a pass of the shared cadence, thus the kept steps stand some steps apart. The driver takes that gap from the `x` values of the terrain where a check compares steps. It waits for 40 terrain rows before the checks that need a terrain. It prints the time from the first tool call to the first render of a terrain that has rows. It takes the SHA-256 of the app, of `caliper-mcp`, and of each file of Caliper Py before and after, and the lists must be equal. Last, no process that the driver started may be alive, by its pid.

`tests/CMakeLists.txt` defines the entry only when the platform is not Windows, `CALIPER_WITH_BUILDER` is on and the Python of the instrument test is set. It has the labels `instrument_building` and `acceptance`. The default driver limit (`--limit-s`) is 540 seconds. It exits with code 77, which ctest reports as skipped, when the app, Metal, torch, torchvision, numpy, the native network sender `caliper._netio` or the producer module `caliper._producer` is missing. The macOS job of the workflow runs it in its own step.

## Interpretability Suites

The interpretability suites in `tests/interp/` verify model probes, transcoder dictionaries, memory admission, publication leases, text parameters, and the interpretation service on deterministic CPU fixtures with no downloads. Run the offline CPU suite with:

```bash
PYTHONPATH=python CALIPER_AGENT_OFFLINE=1 CALIPER_TEST_RUN=1 HF_HUB_OFFLINE=1 \
  pytest -q tests/interp -m "not local_model and not gpu" --strict-markers
```

Two integration suites in `tests/interp/` also run in the macOS `Build` workflow after native binaries compile. `tests/interp/test_native_capability.py` checks `caliper._netio` interpretation capability negotiation, and `tests/interp/test_command_sidecar.py` drives `caliper-interpret-command-host` (`tests/interp/command_host.cpp`) and `caliper-mcp` over the live command sidecar.

The piece suites in `tests/interp_pieces/` verify `attribution_graph@1`, `token_strip@1`, `logit_bars@1`, and `heat_grid@1`. `caliper_interp_piece_contracts`, `caliper_interp_layout_tests`, and `caliper_interp_hover_tests` run on the CPU without a GPU. `caliper_interp_piece_gpu` renders those pieces on Metal, exits with code 77 when no Metal device exists, and feeds `web/test/interp_pieces.spec.ts` for browser parity checks.

The instrument page cases in `web/test/interp_pieces.spec.ts` open snapshots from the native GPU tool. The layout cases check labels before and after a viewport resize. The hover case finds the feature discs by color and compares their count with the fixture in `hover.json`. The fixture gives one disc for each node of kind 1, except the selected node, which has a lighter color. The test moves over two discs and clicks one to check the hover label, local pick, and selected state. It checks that the browser sends only reads.

The runner subprocess suite `src/host/runner/tests/test_inference_entry.py` checks `caliper.interp._entry` prompt isolation, parameter precedence, and invalid launch flag refusal on the CPU.

## GPU Tests

A suite that needs a GPU must not report success when it finds no device. `tests/gpu_skip.h` defines the skip convention shared by the graphics, embedding, live, torch, match, and interpretability GPU suites, including `caliper_gfx_tests`, `caliper_embed_tests`, `caliper_torch_tests`, `caliper_live_tests`, and `caliper_live_views_tests`.

A test case that finds no device skips, prints the reason, and increments the skip count. When the executable finishes, it prints a summary line:

```text
[caliper-tests] skipped 49 of 49 test cases: 49 no GPU, 0 not applicable on this platform -> exit 77 (ctest: Skipped)
```

When a suite skips at least one case for lack of a GPU and has no failures, it exits with code 77. `tests/CMakeLists.txt` registers 77 as `SKIP_RETURN_CODE`, so CTest marks the suite `***Skipped` instead of `Passed` while keeping its own exit code at 0. Cases that never apply on the current platform, such as CUDA cases on macOS, count as not applicable and leave the suite `Passed`. Run CTest with `--verbose` to view summaries of passing suites.

Use the macros in `tests/gpu_skip.h` when you add a device test:

- `CALIPER_SKIP_NO_GPU(why)`: Counts the skip, prints the reason, and returns. Fails the test when `CALIPER_REQUIRE_GPU=1`.
- `CALIPER_SKIP_NOT_APPLICABLE(why)`: Counts a platform-inapplicable case and returns without a change to the exit code.
- `CALIPER_NOTE_NO_GPU(why)`: Counts the skip and prints the reason without an early return, for cases that must clean up first.

End every GPU test binary with `CALIPER_GPU_TEST_MAIN()` instead of `DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN`. A bare `MESSAGE` followed by `return` reports the suite as passed even when zero assertions ran. Set `CALIPER_REQUIRE_GPU=1` on machines or CI lanes that must provide a GPU. Set `CALIPER_TEST_FORCE_NO_GPU=1` to exercise the skip path locally on a GPU machine.

## Test Hooks

Several test-only environment variables control scripted UI input, approval decisions, Python checks, and frame logging. The user page [Folders and Environment](../reference/folders-and-environment.md) omits these hooks:

- `CALIPER_TEST_UI` and `CALIPER_TEST_BLUEPRINT_UI` accept scripted interaction grammars defined in `src/host/live/live_ui_driver.h` and `src/host/builder/blueprint_ui_driver.h`. `CALIPER_TEST_BLUEPRINT_UI_SHOTS` saves captures from scripted blueprint UI steps (`src/host/builder/blueprint_ui_driver.h`).
- `CALIPER_TEST_APPROVALS` reads decision lines (`approve`, `deny`, `session`, and `always`) defined in `src/host/builder/approval_cards.h`.
- `CALIPER_TEST_OPEN_URL` intercepts browser opens in app tests (`src/main.cpp`), and `CALIPER_AGENT_TEST_SCRIPT` supplies scripted agent turns (`src/host/builder/agent_settings.h`).
- Python suites read `CALIPER_TEST_NO_WINDOW`, `CALIPER_REQUIRE_WEB_VIEWS`, `CALIPER_PY_LIVE_APPLY`, and `CALIPER_THROWING_WHERE`.
- `CALIPER_FRAME_LOG=<file>` records per-frame telemetry from a visible or hidden app (`src/host/frame_log.h`). It writes a header row and appends one tab-separated row per frame with frame number, timestamp, frame and work durations, waits, focus, input events, pointer state, and active scene camera drag state. Logging stops after 20,000 lines and performs zero work when unset.
- `scripts/fetch_wasm.py` reads `GITHUB_TOKEN` or `GH_TOKEN` to download CI artifacts.

The frame log includes a `sources` column with JSON for each UI panel. It reports the displayed step, scene resource step, cursor step, live mode, and the loading, empty, partial, and held-frame flags. The cursor value follows the frame commit, thus a UI cursor write can advance it before the next displayed frame. These values distinguish an upload wait from a slow complete frame.

### Load Stage Log

Set `CALIPER_LOAD_LOG` to a file beside the frame log. The app and its local Python run append to this file.
An unset variable disables the clocks and file writes. Use a new file for each app session.

Each line contains seven tab-separated fields. They are the stage name, item, start time, end time, model step, process ID, and thread ID.
Both times use nanoseconds from the same machine's monotonic clock. A step of `-1` means the stage has no step.
The item identifies an instrument, piece, panel, or source. Stages can overlap.

| Stage | Interval |
|---|---|
| `instrument.open` | The instrument command on the session thread |
| `instrument.read`, `instrument.parse`, `instrument.validate` | Workspace file read, manifest or blueprint parse, and blueprint validation |
| `viewer.show`, `viewer.draw` | Runtime replacement and the first panel draw after an open |
| `luau.check`, `luau.compile` | Strict check and bytecode compile for one piece |
| `shader.create`, `pipeline.create` | Native shader library and pipeline creation on a cache miss |
| `run.install`, `run.compile` | Producer installation, shader preparation, and device compile |
| `run.warmup`, `run.first_publish` | From program creation to the end of warm-up and to the first accepted output |
| `run.inventory` | The installed program IDs after an installation or removal |
| `run.step` | Producer checkpoint with the pass count of each active program |
| `source.transfer` | From the local producer snapshot stamp to receipt in the viewer slot |
| `gpu.upload`, `gpu.upload_wait` | Source texture preparation and upload submission, ImGui texture uploads, and the wait for a pending frame's uploads |
| `gate.decision` | The panel checks its required sources at the cursor |
| `view.loading`, `view.unavailable`, `view.ready`, `view.empty`, `view.error` | A change in the state of the visible panels |
| `first.frame` | From runtime replacement to submission of the first complete frame |

A paused run can bypass warm-up. A retained source can reach the view without a new publication.
Only compare transfer times when the producer and viewer use the same clock.

## Test Runs

The `release`, `debug`, and `release-notorch` presets configure with `BUILD_TESTS=ON`:

```bash
cmake --preset release
cmake --build --preset release
ctest --preset release
```

A CTest label selects a specific group:

- `gfx`: `caliper_gfx_tests`, `caliper_gfx_views_tests`, `caliper_shader_tests`, and match suites.
- `torch`: `caliper_torch_tests`.
- `cli`: Command-line tests.
- `shot`: `caliper shot` runs.
- `sdk` and `embed`: Package install probes.
- `boundary`: `caliper_host_names_no_instrument`, `caliper_theme_colors`, and `caliper_theme_colors_script`.
- `builder`: Builder module suites and app-session tests.
- `interp`: Interpretability piece contract, layout, hover, and GPU tests.
- `wgsl`: Runtime WGSL compiler C tests (`caliper_wgsl_tests`).

For example, `ctest --test-dir cmake-build-release -L gfx` runs only the graphics suites. To test external instrument builds against an installed Caliper SDK, run `scripts/build_instruments_against_sdk.sh <core build folder> <work folder> [instrument folder...]`. To check on macOS that Windows translation units include no macOS-only or POSIX-only headers, run `python3 scripts/check_windows_includes.py --build cmake-build-release`. CI runs the full matrix on macOS and Windows. See [CI](ci.md).

## Chat Captures

`caliper-chat-shot` is a development tool, and the install does not include it. It draws an instrument with the blueprint runtime beside the side chat on the offscreen canvas. It writes a PNG at each state of a scripted conversation with a stub agent.

```bash
caliper-chat-shot --workspace <dir> --agent <stub agent> --out-dir <dir> [--size WxH] [--prefix NAME]
                  [--frames N] [--review on|off] [--mcp PATH] [--inputs DIR]
```

The tool builds the instrument in an empty workspace from the files of `--inputs`, or from small files that it writes itself: `run42_metrics.parquet` and `attn.safetensors`. It starts Caliper API on `127.0.0.1` and runs the agent as a custom command with the name "Stub agent".

The states are `1-empty`, `2-turn`, `3-permission` (`3-approval` with `--review on`), `4-done`, `5-exited` and `6-no-agent`. Each state goes to `<prefix>-<state>-<W>x<H>.png`. The tool prints one JSON object with the files, the conversation items, the panels of the open blueprint and the result of a check for the agent's `panel.create` in the journal.

## Windows Coverage

The socket tests of the WebSocket layer, the hub, and Caliper API do not run in the Windows CI lane. The network source that `--url` attaches through exists only on macOS. The code of `serve`, `build`, `--api` and `--url` compiles on Windows, but no test runs it there.

## Wire Golden Frames

The script `generate.py` in `tests/fixtures/wire_v3` writes the golden frames of that folder with `python/caliper/_wire.py`. The test `python/tests/test_wire.py` makes sure that the writer gives the same bytes again.
