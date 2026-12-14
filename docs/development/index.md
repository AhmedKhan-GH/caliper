# Development

This section serves contributors who build, modify, and test Caliper from source across `src/`, `include/`, `sdk/`, `python/`, `web/`, and `tools/`. Users who want to install and run Caliper start at [Installation](../introduction/installation.md). External C++ instrument authors build shared libraries against the installed `caliper-sdk` package instead of this source tree. Those authors start at [Instruments](../instruments/index.md) for tutorials, Caliper SDK headers, and service references. Core contributors follow the sections below from setup through conventions, architecture, extensions, verification, and platforms.

```mermaid
flowchart LR
    src["Source Tree"] --> build["Local Build"]
    build --> tests["Test Suites"]
    tests --> ci["CI Workflows"]
    ci --> main["Main Branch"]
```

## Setup and Conventions

New contributors begin with local environment setup and shared repository rules. [Setup and Build](setup-and-build.md) covers submodules, toolchains, CMake presets, Caliper Py extensions, Caliper JS bundles, WebAssembly views, shader generation, and documentation checks. [Code Conventions](code-conventions.md) states product naming, shared terminology, library boundaries, refusal codes, generated assets, and documentation standards across all languages. [UI Principles](ui-principles.md) defines the structural layout and text rules that govern Caliper App and every instrument.

## Architecture

Five architecture pages explain how Caliper divides work across processes, libraries, threads, GPU pipelines, and scripted panels. [System Architecture](system-architecture.md) connects the five execution surfaces, library boundaries, and process boundaries. [Module Map](module-map.md) inventories every source directory, native target, Python module, Caliper JS bundle, and Rust crate. [Data Flow and Threads](data-flow-and-threads.md) traces live view streams, command queues, and interpretability RPC across threads and locks. [Graphics and Pieces](graphics-and-pieces.md) documents `caliper_gfx`, integer-key colormaps, shader translation, `ScenePieces`, `DrawRuntime`, and the WGSL piece sandbox. [UI Pieces](ui-pieces.md) specifies the `ui.luau` piece format, immediate-mode ImGui and ImPlot interface, sandbox limits, Luau type-check step, and native and WebAssembly builds.

## Extensions

Six standalone guides document contributor workflows for the main extension points in the codebase. [Library Piece Addition](library-piece-addition.md) explains standalone library pieces, entity overrides, scene routes, and WGSL sandbox caps. [Command Addition](command-addition.md) describes command table rows, schema limits, approvals, and reference generation. [Control Kind Addition](control-kind-addition.md) documents the frozen blueprint controls and Caliper Net wire-protocol controls.

The remaining three guides cover panel primitives, data ingestion, and interpretability backends. [Panel Primitive Addition](panel-primitive-addition.md) documents the frozen `blueprint::Primitive` set, stock UI piece lowering, and visual taxonomies. [Data Source Addition](data-source-addition.md) covers workspace Python loaders, native C++ readers, catalog providers, live transports, telemetry feeds, and named tensor publication. [Model Family Addition](model-family-addition.md) explains how model families, sparse dictionary adapters, memory guards, probes, feature indexes, attribution graphs, and wire RPC plug into `python/caliper/interp/`.

## Testing, CI, and Platforms

Verification and platform pages explain how changes stay portable, fast, and compatible across macOS and Windows. [Testing](testing.md) lists C++, Python, agent, interpretability, browser, and shader test suites together with GPU skip rules and environment variables. [CI](ci.md) details every GitHub Actions workflow trigger, cache key, and failure artifact. [Platform and Memory](platform-and-memory.md) covers Metal unified memory, Windows Vulkan and CUDA interoperability, live shared-memory sessions, DuckDB sizing, and interpretability memory budgets. [Compatibility and Epochs](compatibility-and-epochs.md) explains independent version rules for Instrument ABI, host services, Caliper SDK, instruments, and stored data.

## Automated Workflows

Eleven GitHub Actions workflows in `.github/workflows/` verify native builds, sanitizers, Caliper JS, nightly suites, shaders, the WGSL library, interpretability, releases, the landing site, and docs. Each workflow runs on targeted path triggers to give fast feedback without unnecessary rebuilds. Ready pull requests merge into `sternbild-org/caliper` through the GitHub merge queue with `gh pr merge <n> -R sternbild-org/caliper --merge --auto`. In the merge queue, `merge_group` triggers run required checks across `Build`, `Sanitizers`, and `Browser views` on the combined tree. Pushes to `main` also build the Caliper Py wheel and publish the documentation site.

| Workflow | File | Platforms | Scope |
|---|---|---|---|
| Build | `.github/workflows/build.yml` | `macos-15`, `windows-latest` | Native C++, Caliper SDK and Caliper C++ probes, Caliper Py modules, acceptance, draw parity |
| Sanitizers | `.github/workflows/sanitizers.yml` | `macos-15` | ASan/UBSan (`asan-all`), TSan shards (`tsan-main`, `tsan-blueprint`), and nightly `tsan-stress` |
| `Browser views` | `.github/workflows/web.yml` | `macos-15` | WebAssembly `caliper-views`, Caliper JS Playwright suites, bundle check, wheel |
| Nightly Tests | `.github/workflows/nightly.yml` | `macos-15`, `windows-latest`, `ubuntu-latest` | Daily nightly native suites, browser parity, packaged install, and TSan stress runs |
| Shaders | `.github/workflows/shaders.yml` | `ubuntu-24.04` | Pinned `naga-driver` check, SPIR-V validation, header syntax |
| WGSL Library | `.github/workflows/wgsl.yml` | `macos-15`, `windows-latest`, `ubuntu-24.04` | Static `caliper-wgsl` Rust build, tests, release publish |
| Interpretability | `.github/workflows/interp.yml` | `macos-15`, `windows-latest` | Offline CPU fixture tests for TransformerLens and pieces |
| Release | `.github/workflows/release.yml` | `macos-15` | Packaged `Caliper.app`, C++ archive, wheel, WebAssembly views, `install.sh`, draft release |
| Docs | `.github/workflows/docs.yml` | `ubuntu-latest` | Roadmap, headings, generated reference checks, doc reference checks, strict MkDocs builds |
| Site | `.github/workflows/site.yml` | `ubuntu-latest` | Landing site examples build, script and file checks, headless Chrome smoke test |
| Deploy Pages | `.github/workflows/pages.yml` | `ubuntu-latest` | Strict docs builds and GitHub Pages deploy |
