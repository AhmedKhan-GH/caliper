# Development

This section serves engineers who build, modify, and test Caliper from source across `src/`, `include/`, `sdk/`, `python/`, `web/`, and `tools/`. External C++ instrument authors build shared libraries against the installed `caliper-sdk` package instead of this source tree. Those authors start at [Instruments](../instruments/index.md) for tutorials, SDK headers, and service references. Core contributors follow the ordered path below from local setup through architecture, extension points, code rules, and verification suites.

```mermaid
flowchart LR
    src["Source Tree"] --> build["Local Build"]
    build --> tests["Test Suites"]
    tests --> ci["CI Workflows"]
    ci --> main["Main Branch"]
```

## Contributor Path

New contributors begin with local environment setup and the core system design. [Setup and Build](setup-and-build.md) walks from a fresh clone to native CMake presets, Python extensions, browser bundles, WebAssembly views, shader generation, and documentation builds. [System Architecture](system-architecture.md) connects the five execution surfaces, library dependency rules, and process boundaries. [Module Map](module-map.md) inventories every source directory, build target, native extension, browser bundle, and Rust crate. [Data Flow and Threads](data-flow-and-threads.md) traces live view streams, command execution, and interpretability RPC across threads and locks.

Contributors who change rendering pipelines, commands, or data paths move next to subsystem design and extension procedures. [Graphics and Pieces](graphics-and-pieces.md) documents `caliper_gfx`, shader translation, `ScenePieces`, `DrawRuntime`, and the WGSL piece sandbox. [Extension Guides](extension-guides.md) gives concrete steps for new library pieces, commands, controls, panel primitives, data sources, and model adapters. [Code Conventions](code-conventions.md) states shared terminology, refusal codes, generated assets, and documentation rules across all languages.

Verification and platform pages explain how changes stay portable and fast across macOS and Windows. [Testing](testing.md) lists C++, Python, agent, interpretability, browser, and shader test suites together with GPU skip rules and environment variables. [CI](ci.md) details every workflow trigger, cache key, and failure artifact. [Platform and Memory](platform-and-memory.md) covers Vulkan and CUDA memory transfer, Windows hardware verification, live session layouts, and performance measurements.

Reference rules close the contributor track. [Compatibility and Epochs](compatibility-and-epochs.md) explains independent version rules for the C ABI, host services, SDK, instruments, and stored data. [UI Principles](ui-principles.md) defines structural layout rules that govern the host and every instrument.

## Automated Workflows

Seven GitHub Actions workflows in `.github/workflows/` verify native builds, browser rendering, shaders, interpretability fixtures, and documentation. Each workflow runs on targeted path triggers so changes get fast feedback without unnecessary rebuilds. Pull requests trigger build, browser, shader, interpretability, and documentation gates before merge. Pushes to the default branch also build the Python wheel and publish the documentation site.

| Workflow | File | Platforms | Scope |
|---|---|---|---|
| Build | `.github/workflows/build.yml` | `macos-15`, `windows-latest` | Native C++, SDK/embed probes, Python modules, acceptance, draw parity |
| Browser views | `.github/workflows/web.yml` | `macos-15` | WebAssembly `caliper-views`, Playwright suites, bundle check, wheel |
| Shaders | `.github/workflows/shaders.yml` | `ubuntu-24.04` | Pinned `naga-driver` check, SPIR-V validation, header syntax |
| WGSL Library | `.github/workflows/wgsl.yml` | `macos-15`, `windows-latest` | Static `caliper-wgsl` Rust build, tests, release publish |
| Interpretability | `.github/workflows/interp.yml` | `macos-15`, `windows-latest` | Offline CPU fixture tests for TransformerLens and pieces |
| Docs | `.github/workflows/docs.yml` | `ubuntu-latest` | Roadmap, headings, API/reference checks, strict MkDocs builds |
| Deploy Pages | `.github/workflows/pages.yml` | `ubuntu-latest` | Strict docs builds and GitHub Pages deploy |
