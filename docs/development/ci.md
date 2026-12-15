# CI

Caliper builds and checks code on GitHub Actions. Twelve workflows validate native binaries, sanitizer builds, Linux builds, Caliper JS, shaders, the WGSL library, interpretability fixtures, packaged releases, the landing site, and documentation.

## Workflows

| Workflow | File | Triggers | Scope |
|---|---|---|---|
| Build | `.github/workflows/build.yml` | Every pull request, pushes to `main` outside docs-only paths, and manual runs | Builds and tests Caliper App, Caliper Py, builder, and Caliper SDK targets on macOS and Windows. |
| Sanitizers | `.github/workflows/sanitizers.yml` | Every pull request, pushes to `main` outside docs-only paths, manual runs, and the nightly workflow | Runs `scope` on every pull request, runs no native job on draft or docs-only changes, and runs `asan` as one job and `tsan` as two shards on `macos-15` ([Sanitizer Workflow](#sanitizer-workflow)). |
| Linux | `.github/workflows/linux.yml` | Every pull request with drafts, merge groups, pushes to `main` outside docs-only paths, and manual runs | Builds the app and the builder without Torch and CUDA on a hosted Linux aarch64 runner and runs the tests that need no GPU ([Linux Workflow](#linux-workflow)). |
| `Browser views` | `.github/workflows/web.yml` | Pull requests and pushes to `main` that change `web/`, WebAssembly sources, or packaging scripts, plus manual runs | Builds WebAssembly views for Caliper JS at pinned Emscripten, runs Playwright suites in Chromium, uploads `caliper-views`, and builds the wheel on `main` or manual runs. |
| Nightly Tests | `.github/workflows/nightly.yml` | Daily at 09:23 UTC and manual runs | Runs native tests with the `nightly` label on macOS and Windows, browser bounds, pixel parity, and packaged install on macOS, plus the TSan stress job. |
| Shaders | `.github/workflows/shaders.yml` | Pull requests and pushes to `main` that change `src/host/gfx/shaders/`, `src/host/gfx/gfx.h`, or `tools/shaders/`, plus manual runs | Builds pinned Naga, runs `tools/shaders/generate.py --check`, tests the generator, validates SPIR-V, and checks C++17 headers ([Graphics and Pieces](graphics-and-pieces.md#translator)). |
| WGSL Library | `.github/workflows/wgsl.yml` | Pull requests and pushes to `main` that change `tools/shaders/caliper-wgsl/`, `cmake/CaliperWgsl.cmake`, `tests/wgsl/`, or generated shaders, plus manual runs | Builds prebuilt `caliper_wgsl` archives on macOS and Windows, runs Rust and C tests, uploads archives, and publishes a release when requested on `main`. |
| Interpretability | `.github/workflows/interp.yml` | Pull requests and pushes to `main` that change `python/`, `tools/interp/`, `tests/interp/`, library pieces, or `pyproject.toml`, plus manual runs | Runs offline CPU interpretability fixtures on `macos-15` and `windows-latest`. |
| Release | `.github/workflows/release.yml` | Tag pushes matching `v*` and manual runs | Builds `Caliper.app`, `Caliper-cpp-macos-arm64.tar.gz`, the Caliper Py wheel, WebAssembly views, `install.sh`, and `SHA256SUMS` on `macos-15`, runs `scripts/acceptance_packaged_install.py`, and creates a draft release. |
| Docs | `.github/workflows/docs.yml` | Pull requests that change `docs/`, `design/`, `roadmap/`, reference sources, or doc scripts, plus manual runs. A change to `site/` alone runs Site instead. | Runs roadmap, heading, generated-reference, stale-reference, unit-test, and strict MkDocs checks without publication. |
| Site | `.github/workflows/site.yml` | Pull requests that change `site/`, `examples/`, `registry/`, or the site check scripts, plus manual runs | Builds the examples page, checks that every site script parses and every local file a page names exists, runs the site examples tests, and opens the landing page in headless Chrome. It builds no docs, so it finishes in under a minute. |
| Deploy Pages | `.github/workflows/pages.yml` | Pushes to `main` that change `site/`, `docs/`, `design/`, `roadmap/`, or embedded sources, plus manual runs | Checks headings and roadmap, builds docs and design sites strictly, and deploys `site/` and `build/wiki-site/` to GitHub Pages. |

A newer push to the same branch cancels an active run in the same concurrency group. A manual `WGSL Library` publish run uses a run-specific group and never cancels.

## Workflow Selection and Merging

GitHub selects most workflows of a pull request from the changed files. Those workflows filter paths with `paths` or `paths-ignore`. A pull request that changes only `site/` runs Site. A pull request that changes only documentation or the roadmap runs Docs. A pull request that changes code runs Build and every other workflow that its files select. Sanitizers runs its scope job on every pull request, and Build on every pull request that is not a draft. Neither runs a native job on draft, docs-only, or site-only pull requests.

Branch protection on `main` requires four checks: `macos`, `asan`, `tsan`, and `windows`. Each of these jobs reports on every pull request that is not a draft. When a scope job finds no native work, the job still reports a result, thus a docs-only pull request is not blocked. The person or agent that merges also waits until every other check that ran on the pull request passes. Branch protection does not apply to administrators, but no agent merges past a required check.

## Test Lanes

Pull requests and pushes use the merge lane. The nightly workflow, which runs daily at 09:23 UTC and by hand (`workflow_dispatch`), calls the same native and browser workflows with `nightly: true`, and Sanitizers with `stress: true`. Thus both lanes use the same platforms, build options, and dependencies. Native tests use the CTest `nightly` label, and browser tests use the Playwright `@nightly` tag. The nightly workflow selects that class and the packaged install job.

The merge lane keeps wire golden suites, acceptance suites, crash and data-loss tests, hang guards, and SDK checks. The packaged install check runs nightly. Registry checks, documentation links, Windows builds, and the macOS minimum version check also remain in the merge lane. The three local checker scripts and their CTest `manual` entries do not run in CI.

The app uses Metal for the instrument page comparisons. An exit code of 77 fails these comparisons. Hosted macOS runners expose no GPU for PyTorch MPS, thus GPU and MPS acceptance suites can skip for lack of a device. At the end of each native job, `CTest summary` reads the JUnit files of every `ctest` step with `scripts/ctest_summary.py`. The script writes the passed, failed, and `NOT RUN ON THIS RUNNER` table to the CI log and the job summary. It lists each skipped test with its reason and emits one `notice` annotation with those names and reasons. A skipped test never counts as passed there, because the `ctest` line counts skipped tests as passed.

Before a merge, the lead runs the eight [local real-model acceptance suites](testing.md#local-real-model-gate) with `CALIPER_REQUIRE_GPU=1` on a Mac with Metal. Every suite must pass, and a skip fails the gate. The pull request records each result.

The macOS build job supplies native interpretation fixtures and WebAssembly views in both lanes. The merge lane checks interpretation layout, hover, and selection. The Browser views workflow checks instrument page startup on SwiftShader in the merge lane.

The nightly macOS job compares native captures with browser output on SwiftShader. Two CTest entries draw the dashboard and UI fixtures on Metal and write the `page.snapshot` answers beside the captures. The browser draws those answers with the app's runtime in the module. The job sets `CALIPER_REQUIRE_PARITY_APP=1`, and missing fixtures or Metal fail the comparison. The job uploads parity metrics and failure captures.

The nightly lane also runs the browser memory soak on the machine’s GPU. The other nightly browser job uses SwiftShader and Canvas 2D. An owner must inspect each nightly failure before the next merge.

## Platforms

| Platform | Runner | LibTorch | Graphics and GPU | Builder |
|---|---|---|---|---|
| macOS | `macos-15` (Apple Silicon) | Prebuilt `arm64` archive | Metal backend and MPS cases run when a Metal device exists | Enabled (`CALIPER_WITH_BUILDER=ON`) with C++ and Python suites |
| Windows | `windows-latest` (MSVC) | Prebuilt CPU archive | Vulkan through `volk` with fetched `Vulkan-Headers`, and `glslang` in-tree. `USE_CUDA` turns off without a toolkit | Disabled by default (`CALIPER_WITH_BUILDER=OFF`) |

On macOS, `scripts/check_macos_min.py` fails unless `caliper`, `caliper-viewer`, `libcaliper_cpp.dylib`, `libcaliper_producer.dylib`, `libcaliper_embed.dylib`, and binaries built with Caliper SDK target macOS 14.0. The `Browser views` wheel job checks the wheel platform tag and bundled binaries in the same way. On Windows, `tests/CMakeLists.txt` copies LibTorch DLLs beside test binaries because Windows has no rpath.

Both platforms in `.github/workflows/build.yml` use these core steps. The external SDK probes run only in the merge lane:

1. Check out the repository and run `./init-submodules.sh`, which clears `third_party/` and build directories before submodule setup.
2. Restore the shared LibTorch cache at `~/.cache/caliper/libtorch` and initialize `sccache`.
3. Configure with `cmake --preset release`, `sccache` launchers, and external probe directories (`CALIPER_SDK_PROBE_DIR`, `CALIPER_EMBED_PROBE_DIR`, `CALIPER_CPP_PROBE_DIR`).
4. Build with `cmake --build cmake-build-release --parallel`. The core build compiles no instruments.
5. Run CTest with `-LE '^(nightly|manual)$'` for the merge lane or `-L '^nightly$'` for the nightly lane. The nightly pixel comparison step runs the dashboard and UI parity entries separately.
6. Upload `Testing/Temporary/LastTest.log` on failure.
7. Install Caliper SDK and build external instruments with `scripts/build_instruments_against_sdk.sh`, which builds `examples/hello_world` and, when LibTorch is enabled in Caliper SDK, `examples/mnist`, then run `caliper new starter-check` and build and test that project against the installed Caliper SDK.
8. Print `sccache --show-stats`.

The macOS merge lane adds Python, builder, and interpretability checks:

- Creates a Python 3.12 environment with `torch==2.15.0`, `torchvision`, interpretability packages (`transformers`, `transformer-lens`, `sae-lens`, `nnsight`, `circuit-tracer`), the `[agent]` and `[test]` extras in `pyproject.toml`, and `caliper._netio` (`scripts/build_netio.py`). Configure passes this interpreter as `CALIPER_ACCEPTANCE_PYTHON` and `CALIPER_BUILDER_TEST_PYTHON`.
- Verifies Rust tools and sets `CALIPER_WGSL_FROM_SOURCE=ON` to compile the runtime WGSL library.
- Builds `_producer`, `_native`, and `_live` in `cmake-build-python` against `libcaliper_wgsl.a` and copies them into `python/caliper/`.
- Runs `builder_agent_py` in its own CTest step with a 900 s timeout and fails if the suite skips.
- Runs the individual acceptance suites for MNIST and programmable graphics. Each Metal or PyTorch MPS skip emits a CI log notice, and any other prerequisite skip fails the step.
- Runs the `python/tests/` CPU suite with `pytest -q -rs -p no:cacheprovider python/tests -m "not gpu and not window and not notebook and not timing" --strict-markers` and the canonical MNIST example check (`python -m caliper.examples.mnist --mode none --steps 20`).
- Runs `tests/interp/test_native_capability.py` and `tests/interp/test_command_sidecar.py` against `caliper-interpret-command-host` and Caliper MCP (`caliper-mcp`).

On a pull request, `Browser Fixtures and Module` can use the three Release WebAssembly files from `Browser views`. Build requires a cache hit for the exact merge commit, runner OS and architecture, and Emscripten version. It verifies the files and their checksums. If the files are unavailable or invalid, Build uses the pinned Emscripten version to build them. The `Dashboard Viewer and Browser Session Acceptance` step runs `caliper_dashboard_viewer_acceptance` and `caliper_browser_session_acceptance` by name. It runs after the build, Python modules, and browser fixtures succeed. It reuses the test Python, MNIST cache, web packages, and headless Chromium. It copies the WebAssembly files from the fixture output folder into `python/caliper/_web/`.

The [Viewer test](testing.md#dashboard-viewer-acceptance) and [Browser Session Acceptance](testing.md#browser-session-acceptance) run the MNIST example on PyTorch MPS. Both entries are excluded from the general CTest selection. Hosted macOS runners expose no GPU for PyTorch MPS, thus the step emits a `notice` for a GPU skip. `CTest summary` lists each skipped test and its reason in the CI log and job summary. For either test, a non-GPU prerequisite skip, absent test, or nonzero CTest exit fails the step. Set `CALIPER_REQUIRE_GPU=1` on a GPU machine to fail a skip.

The nightly `macos-package` job in `.github/workflows/build.yml` runs on `macos-15`. It packages `Caliper.app`, `Caliper-cpp-macos-arm64.tar.gz`, the wheel, and `install.sh` with `scripts/package_macos.py`, then runs the clean-prefix packaged acceptance check (`scripts/acceptance_packaged_install.py`).

Hosted runners do not guarantee a GPU. GPU suites (`gfx`, `embed`, `torch`, `live`) exit with code 77 and report as skipped without a Metal or Vulkan device. On Windows, Caliper has no fallback renderer, so `caliper_gfx_tests`, drawing cases of `caliper_embed_tests`, `caliper_cli_shot_temp`, `caliper_cli_shot_data_dir`, and the offscreen run of `caliper_embed_install` skip with explicit reasons. The refusal suites (`caliper_cli_app_no_renderer`, `caliper_cli_shot_no_renderer`, `caliper_cli_app_renderer_gl`, `caliper_cli_shot_renderer_gl`, and `embed/refusal`) need no GPU and pass on both lanes. Set `CALIPER_REQUIRE_GPU=1` on a dedicated GPU lane to make skips fail.

To reproduce a lane locally, run the same configure, build, and test commands. [Setup and Build](setup-and-build.md) covers prerequisites and toolchains.

## Linux Workflow

`.github/workflows/linux.yml` builds Caliper on GitHub's hosted Linux aarch64 runner (`ubuntu-24.04-arm`). The job `linux-build` configures the `release-notorch` preset, builds the app `caliper` and four test binaries, and runs the Linux CPU gate tests. These tests cover the command-line parser and metrics cases, the builder subprocess cases, the Caliper C++ wire fixtures, the controls test, and 18 CLI checks. The hosted runner has no GPU, and thus the CUDA and Vulkan tests stay in the Spark gate on the GB10.

The workflow runs on every pull request, drafts included, because the hosted Linux runners use a separate pool from the macOS runners. The job `linux` reports the result on every pull request, including documentation-only changes where `linux-scope` finds no native work. The check `linux` is not a required check in this first stage. The owner of the Linux track proposes each addition to the job, and the owner of the workflow files adds it.

## Sanitizer Workflow

`.github/workflows/sanitizers.yml` runs on every pull request, pushes to `main` outside docs-only paths, and manual runs. Its `scope` job posts a check result on every pull request. On draft, docs-only, or site-only pull requests the native jobs do not run. On other runs, the workflow builds AddressSanitizer with UndefinedBehaviorSanitizer (`asan`) and ThreadSanitizer (`tsan`) beside Build. Each native job calls `tools/sanitize.sh` to build the release preset in `cmake-build-asan` or `cmake-build-tsan` with sanitizer flags. The suites exclude `acceptance`, `slow`, `soak`, `nightly`, `manual`, `builder_agent_py`, and `caliper_cpp_install`.

The `tsan` job took about 1.5 times as long as the `asan` job, thus `tsan` runs as two shards in parallel on standard `macos-15` runners. The job `tsan-blueprint` runs the suites with the `blueprint_runtime` label, which run one at a time and take most of the `tsan` GPU time. The job `tsan-main` runs the CPU suites and the other GPU suites. Each shard builds with the shared `sccache`. The job `asan-all` runs every `asan` suite. The required checks `asan` and `tsan` are small jobs that pass when their native jobs pass. A draft run gives these two jobs another name, thus no skipped check counts as passed when the pull request becomes ready.

The account runs five macOS jobs at once. A commit that changes `src/` uses them all: `macos-build`, `views` of `web.yml`, `asan-all`, and the two `tsan` shards. A sixth macOS job, or the jobs of another pull request, wait in the queue.

A sanitizer build runs a test several times slower than a release build. `tools/sanitize.sh` thus configures `CALIPER_TEST_TIMEOUT_SCALE=4`. `CMakeLists.txt` multiplies each test `TIMEOUT` by this factor, except for four install and CLI build tests whose time goes to builds without sanitizer flags. The named wait helpers of the test sources multiply their bounds by the factor through `tests/test_wait.h`. Deadline loops that use no helper keep their bounds at this time. The factor is 1 in every other build. A new wait helper applies `caliper_test::scaled_wait()` to its bound, and no test raises a bound by hand for a sanitizer.

Each native sanitizer job uses the 120-minute job timeout of `build.yml` and 45-minute timeouts on non-build steps. The script holds the flags, sanitizer options, label filters, CPU-capped worker counts, and test timeouts. Thus a result in CI and a local result match. `tools/sanitizer-suppressions/` holds only documented tool-artifact suppressions and never suppresses genuine undefined behavior. Its `evidence/` folder holds programs that reproduce the two causes of a false ThreadSanitizer report on macOS without Caliper. `source-cache` saves only after archive restore, submodule setup, and the build succeed, and `submodule-cache` saves only when the job succeeds.

ThreadSanitizer on macOS can report a data race between two accesses to different allocations. The runtime can keep the access history of a freed heap block, and of the `errno` of an ended thread. Memory that the system maps at the same address later inherits that history, for example the contents of a new `MTLBuffer`. Such a report shows two unrelated stacks and no `Location is heap block` line. `tools/sanitizer-suppressions/tsan.txt` suppresses these reports with `race_top` entries that name a DuckDB function as the top frame of one access. Each of these entries cites its CI reports and states what it can hide.

Each native job fails on a sanitizer finding. Any UBSan, TSan, or unexpected ASan report from Caliper or third-party code fails the job, even when `ctest` exits zero. A crash of a test process, an abort, a timeout, an unknown exception, truncated output, or an incomplete doctest summary also fails the job. So do a test that fails to start, a JUnit file in which every test skipped, and a `ctest` exit status that the failed tests do not explain. After each suite, the workflow passes `--ctest-exit-code` and `--reports-dir` to `scripts/sanitizer_expectations.py`. The script applies the rule to the JUnit file and the report directory.

The two sanitizers differ for a plain assertion failure, which is a failed doctest assertion with a complete summary and no sanitizer report. The `asan` job fails on it, unless `tools/sanitizer-expectations.txt` lists it. Each entry has four pipe-delimited fields: the CTest test, the exact doctest `TEST CASE`, the diagnostic text, and the reason. The `file:line` of an assertion is not a key, because it moves when lines above it change. The `tsan` job does not fail on a plain assertion failure. It writes a warning annotation and a table in the job summary. The `macos` and `asan` jobs run the same assertions, and an unlisted failure fails them. Thus a slow assertion under ThreadSanitizer stays visible and does not block a merge.

The `GPU suites` step passes `--require-gpu` with the job's part (`all`, `blueprint`, or `other`) to verify native Metal execution in each required GPU suite of that part. Each suite step of a job runs when the build succeeds, thus one run reports both CPU and GPU findings.

An absent report directory fails the job. Under ASan, the checker classifies only deliberate zero-page signals in `test_crash_guard.cpp` as expected crash-guard signals. Each unexpected report keeps its full stack trace and first Caliper frame in the job summary. `tools/sanitize-summary.py` also lists each distinct report with its first Caliper frame in the job summary. The artifacts `sanitizer-asan-all`, `sanitizer-tsan-main`, `sanitizer-tsan-blueprint`, and `sanitizer-tsan-stress` of the nightly job keep the reports, logs, and JUnit files.

ThreadSanitizer reports a race only in a run that takes the bad order of the threads. The merge lane runs each test once. The nightly workflow thus calls Sanitizers with `stress: true`, which runs only the native job `tsan-stress`. That job builds with ThreadSanitizer and repeats two sets of suites for the 45 minutes of one suite step. The label `live_session` is `caliper_live_tests` (the network receiver and the shared-memory session), and the label `live` is the hidden app on a live stream. A failed pass or a sanitizer report ends the passes and fails the job, and a failed night adds the job to the `nightly` issue. The job is not a required check. The owner of a module with threads adds its label to `STRESS_LABELS` in `tools/sanitize.sh`.

Before a merge, the lead reads each red sanitizer job. No person or agent runs a job again past a sanitizer report. A report is a fault in the code or a false report with a proof, and each of these needs a classification before the next run. A red `asan` or `tsan` check blocks the merge. A failure of a kind that also occurs on `main` gets an issue and a fix pull request on the same day, and other pull requests wait for that fix. No job retries a test, extends a timeout, or sets `continue-on-error`.

To run a suite locally, pass the worktree, sanitizer, step, and machine configure arguments to `tools/sanitize.sh`. The configure arguments apply only to the first configure of the build folder:

```bash
tools/sanitize.sh "$PWD" asan build -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_OBJC_COMPILER_LAUNCHER=ccache -DCMAKE_OBJCXX_COMPILER_LAUNCHER=ccache
tools/sanitize.sh "$PWD" asan test-cpu
python3 tools/sanitize-summary.py cmake-build-asan/sanitizer-reports-test-cpu
```

## WGSL Library Workflow

`.github/workflows/wgsl.yml` builds the `caliper_wgsl` static library (`tools/shaders/caliper-wgsl`) for `macos-15` (`macos-arm64`) and `windows-latest` (`windows-x64`). Each matrix job runs `tools/shaders/caliper-wgsl/build_library.py --out wgsl-out --archive` and `cargo test --locked`. It then configures `cmake --preset release-notorch -DCALIPER_WITH_BUILDER=OFF` with `CALIPER_WGSL_LIBRARY` set to the archive and runs `caliper_wgsl_tests` (`ctest -L wgsl --no-tests=error`). Each job uploads its `.tar.gz` archive and `.sha256` checksum as artifacts.

On a manual `workflow_dispatch` from `main` with `publish` enabled, an Ubuntu job downloads both archives, writes `SHA256SUMS`, and publishes release `caliper-wgsl-<version>`. The job refuses to overwrite an existing release tag.

## Interpretability Workflow

`.github/workflows/interp.yml` runs offline CPU interpretability fixtures on `macos-15` and `windows-latest`. Each job allocates isolated directories (`CALIPER_DATA_DIR`, `TMPDIR`) and sets offline flags (`CALIPER_AGENT_OFFLINE=1`, `CALIPER_TEST_RUN=1`, `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `TOKENIZERS_PARALLELISM=false`). After it installs pinned packages (`torch==2.15.0`, `transformers==5.24.0`, `transformer-lens==3.9.0`, `sae-lens==6.56.3`, `nnsight==0.8.4`, and `circuit-tracer`), it runs:

```sh
python -m pytest -q tests/interp -m "not local_model and not gpu" --strict-markers
```

## Site Checks

`.github/workflows/site.yml` checks the landing site in `site/` on pull requests and manual runs:

- `python site/build_examples.py`: Generates the examples page, which the next check looks for.
- `python scripts/check_site.py`: Fails when a site script does not parse with `node --check`, or when a page or module names a local file that does not exist. Links into `docs/` are left to the Docs workflow, because the deploy adds the docs site there.
- `python -m unittest scripts/test_site_examples.py`: Tests the examples page generator and its template.
- `python scripts/smoke_site.py`: Serves `site/`, opens the landing page in the Chrome of the runner image, scrolls through every section, and fails on an uncaught page error.

## Documentation Checks

`.github/workflows/docs.yml` validates documentation on pull requests and manual runs with dependencies pinned in `[project.optional-dependencies].docs` in `pyproject.toml`:

- `sternbild-docs check-roadmap`: Validates `roadmap/*.yml`, `roadmap/coverage/`, and `candidates/*.yml` against schemas and rules.
- `sternbild-docs check-headings`: Rejects headings that break declarative Title Case rules.
- `python scripts/generate_mcp_reference.py --check`: Fails if `docs/reference/mcp-commands.md` drifts from `src/builder/commands/command_table.json`.
- `python scripts/generate_piece_reference.py --check`: Fails if `docs/reference/piece-format.md` drifts from piece headers, validator checks, or JSON Schema.
- `python scripts/registry.py --check`: Fails if generated registry files or listed literal copies drift from `registry/`.
- `python scripts/check_doc_references.py`: Fails on broken links or anchors, stale paths, unknown commands or Caliper CLI subcommands, or unknown Python symbols in `docs/`, `CONTRIBUTING.md`, and `README.md`.
- `python -m unittest scripts/test_doc_generators.py scripts/test_check_doc_references.py scripts/test_registry.py scripts/test_registry_demos.py scripts/test_ctest_summary.py scripts/test_sanitizer_expectations.py scripts/test_sanitize_summary.py -v`: Runs generator, registry, and checker unit tests. The site examples tests run in the Site workflow.
- `mkdocs build --strict` and `mkdocs build --strict -f design/mkdocs.yml`: Checks strict builds of both sites, and generates [Packages and Dependencies](../reference/packages-and-dependencies.md) through `mkdocs-gen-files`.

## Caliper JS Tests

The Caliper JS Playwright tests run in two steps on a hosted macOS runner with three cores and no GPU.

The first step runs the `swiftshader` project on the SwiftShader WebGPU software adapter, one test at a time. It runs only WebGPU drawing blueprints, including WebAssembly views, renderer selection, fallback, 3-D points, colormap shaders, linked selection, and pixel readback.

The second step runs the `canvas2d` project with WebGPU off on two workers across all blueprints. Protocol blueprints (`codec`, `controls`, and `e2e`) run here. Both browser projects apply the selected lane filter.

`web/playwright.config.ts` applies this split when `CI` is set. Locally, every project runs every blueprint, and `webgpu` runs on the local GPU. Failed runs upload Playwright HTML reports, screenshots, and traces in `browser-views-report`.

## Caches

**LibTorch.** `actions/cache` stores `~/.cache/caliper/libtorch` under a key with `LIBTORCH_VERSION` from `build.yml`. Both `LIBTORCH_VERSION` and `PYTORCH_VERSION` in `cmake/Dependencies.cmake` track the `libtorch` entry in `registry/versions.toml`, and `scripts/registry.py` checks both copies.

**Dependency archives.** `.github/actions/source-cache` stores the folder in `CALIPER_SOURCE_CACHE_DIR` under a key per job with the hash of the three files that pin the archives. See Run Failures for what a cold cache does.

**Submodules.** `.github/actions/submodule-cache` stores `.git/modules` under a key with the hash of the pinned submodule commits and sets `CALIPER_KEEP_SUBMODULE_GIT=1`. Then `init-submodules.sh` keeps that folder, checks out each pinned commit from it, and fetches only a commit that it lacks. The job saves the cache only when it succeeds, and every job initializes the same nine submodules, so they share one key. The script ends with a line for each submodule that is not at its pinned commit.

**Compiled objects.** Compilers run through [sccache](https://github.com/mozilla/sccache) and store objects in GitHub Actions cache (`SCCACHE_GHA_ENABLED`). A run recompiles only translation units whose preprocessed source, flags, or compiler changed. The sanitizer builds use other flags, thus their objects are entries of their own beside the release objects.

**Docs packages.** `.github/workflows/docs.yml` and `.github/workflows/pages.yml` cache pip downloads through `actions/setup-python`, with a key from `pyproject.toml`. When the pinned docs packages do not change, the install step reads them from the cache.

**Cache scope.** Pull requests read their own entries and `main` entries, while `main` reads only its own. The first `main` run after a merge warms the cache for later pull requests.

**Size and eviction.** GitHub caps repository caches at 10 GB and evicts least-recently-used entries or entries unused for 7 days.

**Cache invalidation causes:**

- A runner image update to MSVC, Xcode, or AppleClang invalidates all entries for that lane.
- A submodule bump invalidates objects of that dependency.
- A change to a widely included header invalidates every translation unit that includes it.
- A global compile flag change invalidates affected units.
- An `sccache` upgrade can invalidate all entries.

### `sccache` Statistics

Check two fields in the `sccache` summary:

- **Cache hits and misses:** A warm run produces mostly hits.
- **Non-cacheable compilations:** `sccache` reports each reason. Known cases include:
  - **MSVC PDB writes (`/Zi`):** Release builds emit none because CMP0141 limits debug flags to Debug and RelWithDebInfo.
  - **Precompiled headers:** Only `glslang` `MachineIndependent` uses them, so Windows sets `CMAKE_DISABLE_PRECOMPILE_HEADERS=ON`.
  - **CMake C++20 module scanning (`-interface`):** One uncached object per build.

An object with a cache write error misses once on the next run and then caches normally.

## Run Failures

**Downloads.** Configure steps fetch unauthenticated sources from GitHub. Each one is a source archive with a SHA-256 hash in `cmake/Dependencies.cmake`:

- Release archives of `zlib`, `curl`, Vulkan-Headers, `volk`, and `glslang` on Windows.
- Archives of the tags of `tomlplusplus`, `doctest`, `nlohmann_json`, and `luau`.
- The Apache Arrow release source archive from the Apache archive server (`src/host/instrument_process/arrow.cmake`), checked with the SHA-512 that Apache publishes. It is 17.8 MB, vendors flatbuffers, and has no other download.
- The archive of the pinned commit of the Sternbild design token repository, for jobs that configure Caliper App, Caliper JS, the wheel, or the WGSL library.

The build jobs keep these archives in one folder for the whole job. The local action `.github/actions/source-cache` sets `CALIPER_SOURCE_CACHE_DIR` to that folder, and `caliper_declare_archive` in `cmake/Dependencies.cmake` downloads each archive into it once and gives `FetchContent` the local file. Each workflow and job has its own cache, because jobs fetch different archives and a cache key is written once. The action restores the newest cache of the job with the same pins at the start of the job, else the newest cache of the job. The key holds the job, the hash of `cmake/Dependencies.cmake`, `cmake/SternbildTokens.cmake` and `src/host/instrument_process/arrow.cmake`, and the run number. At the end of the job, the action saves a new cache only if the job added an archive, also when a later step failed.

After one run has saved the cache, a job downloads no dependency source. Every configure in the job unpacks the same archives, including the second build folder, the Python extensions, the WebAssembly build, and the wheel. On a cold cache, the first configure downloads the archives. If GitHub fails at that time, the job fails once. The next run downloads again until a run saves the cache. A cache that no job read for seven days is deleted by GitHub, and the next run is cold again.

`cmake/SternbildTokens.cmake` pins `STERNBILD_TOKENS_TAG` and `STERNBILD_TOKENS_COMMIT`, and `cmake/Dependencies.cmake` holds the hash of the archive of that commit. Set `FETCHCONTENT_SOURCE_DIR_STERNBILD_TOKENS` to a local checkout at the pinned commit for offline configures. A local build that sets no `CALIPER_SOURCE_CACHE_DIR` downloads into its own build folder, as before.

**Windows test timeouts at 600 s.** A hang usually indicates a missing DLL that opened a desktop loader dialog on the runner. Run the executable directly in bash to observe exit code `0xC0000135` immediately.

**Windows stack overflow termination in `caliper_tests`.** The crash guard must re-arm the thread guard page after a contained overflow (`_resetstkoflw` in `src/host/crash_guard.cpp`), or a second overflow on the same thread ends the process.
