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

Seven GitHub Actions workflows in `.github/workflows/` verify native builds, Caliper JS, shaders, the WGSL library, interpretability fixtures, and documentation. Each workflow runs on targeted path triggers to give fast feedback without unnecessary rebuilds. Pull requests trigger build, browser, shader, interpretability, and documentation gates before merge. Pushes to the default branch also build the Caliper Py wheel and publish the documentation site.

| Workflow | File | Platforms | Scope |
|---|---|---|---|
| Build | `.github/workflows/build.yml` | `macos-15`, `windows-latest` | Native C++, Caliper SDK and Caliper C++ probes, Caliper Py modules, acceptance, draw parity |
| `Browser views` | `.github/workflows/web.yml` | `ubuntu-24.04-arm` for merge-lane views. `macos-15` for nightly views and the wheel. | WebAssembly `caliper-views`, Caliper JS Playwright suites, bundle check, wheel |
| Shaders | `.github/workflows/shaders.yml` | `ubuntu-24.04` | Pinned `naga-driver` check, SPIR-V validation, header syntax |
| WGSL Library | `.github/workflows/wgsl.yml` | `macos-15`, `windows-latest` | Static `caliper-wgsl` Rust build, tests, release publish |
| Interpretability | `.github/workflows/interp.yml` | `macos-15`, `windows-latest` | Offline CPU fixture tests for TransformerLens and pieces |
| Docs | `.github/workflows/docs.yml` | `ubuntu-latest` | Roadmap, headings, public symbol and reference checks, strict MkDocs builds |
| Deploy Pages | `.github/workflows/pages.yml` | `ubuntu-latest` | Strict docs builds and GitHub Pages deploy |
