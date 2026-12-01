---
kind: concept
---

# Package Components

Caliper C++ separates headless sending from embedded rendering across distinct CMake targets. Headless programs thus pay no graphics or window cost. A C++17 program links `Caliper::Caliper` for tensor export and run control, and it links `Caliper::Embed` only when it also draws views in process.

```mermaid
flowchart LR
    repo["Caliper C++ Targets"] -->|sending| cpp["Caliper::Caliper (libcaliper_cpp)"]
    cpp -.->|dlopen on first PROGRAM| prod["libcaliper_producer.dylib (macOS)"]
    cpp -->|header-only| torch["caliper/torch.hpp (optional LibTorch)"]
    repo -->|C++17 RAII views| emb["Caliper::Embed (caliper/embed.hpp)"]
    emb -->|links| cpp
    emb -->|links| core["caliper::embed (libcaliper_embed C ABI)"]
```

This split keeps compile times short and prevents unwanted framework links in server binaries, command-line tools, and compute jobs.

## Core Sending Target

The target `Caliper::Caliper` links the shared library `libcaliper_cpp` and exposes `<caliper/caliper.hpp>`. The public header uses pure C++17 standard library types only, with all transport and protocol internals behind PIMPL boundaries.

`libcaliper_cpp` links no Metal, Vulkan, AppKit, GLFW, ImGui, or LibTorch libraries. As a result, any C++17 binary can emit views, scenes, and run controls without window-system setup or GPU driver initialization.

### Lazy GPU Producer

On macOS, Caliper also builds `libcaliper_producer.dylib` (`caliper_producer_shared`) beside `libcaliper_cpp.dylib`. That second shared library links Metal and Foundation privately to execute sandboxed GPU derive programs.

`libcaliper_cpp` loads `libcaliper_producer.dylib` with `dlopen` only when a viewer sends a `PROGRAM` wire message. A program that only streams tensors never loads Metal into its address space, and `Session::producer_loaded()` stays `false`.

### Optional LibTorch Header

The `<caliper/torch.hpp>` header ships with `Caliper::Caliper` as a header-only adapter. Because it stays header-only, `libcaliper_cpp` stays free of LibTorch ABI ties.

A project includes `<caliper/torch.hpp>` only when it already links LibTorch through `find_package(Torch)`. Your binary then uses its own LibTorch version and compiler flags for `caliper::from_torch()` and `caliper::watch()`.

## View Part Targets

`Caliper::Embed` is a header-only C++17 interface target that exposes `<caliper/embed.hpp>` and links both `Caliper::Caliper` and `caliper_embed`. It wraps the C ABI of `caliper/embed.h`, `caliper/live.h`, and `caliper/live_views.h` in a move-only `caliper::embed::Core` class, with a dependency-free PNG encoder built in.

For standalone embedding hosts, `cmake --install ... --component embed` installs the `caliper-embed` CMake package (`caliper::embed`). Like the C++ wrapper above it, `libcaliper_embed` hides Metal, Vulkan, Dear ImGui, ImPlot, and DuckDB behind exported C symbols. Your program links no renderer or UI headers.

The C interface (`caliper/embed.h`, `caliper/live.h`, and `caliper/live_views.h`) exposes a stable C ABI with no C++ types in its signatures. Because it uses plain C types and exported C symbols, it also works from Swift, Rust, or any language that can call C. See [Caliper C++ View Part Reference](embedding-api.md) for the complete C contract.

## Target Comparison

Caliper provides four C and C++ targets for different roles:

| Component | CMake Target | Public Headers | Primary Role |
|---|---|---|---|
| Caliper C++ sending | `Caliper::Caliper` | `<caliper/caliper.hpp>`, `<caliper/torch.hpp>` | Headless view export, scenes, run control, and model watch |
| Caliper C++ views (C++17) | `Caliper::Embed` | `<caliper/embed.hpp>` and C view headers | In-process native window and offscreen views in C++17 |
| Caliper C++ view part (C ABI) | `caliper::embed` | `<caliper/embed.h>`, `<caliper/live.h>`, `<caliper/live_views.h>` | Stable C interface for C, C++, Swift, Rust, and other FFI hosts |
| Caliper SDK | `caliper::sdk` | `<caliper/abi.h>` and service headers | Library instruments loaded inside Caliper App |

Use `Caliper::Caliper`, `Caliper::Embed`, or `caliper::embed` when you build an external program that sends or displays live data. Use [Caliper SDK](../instruments/sdk-package.md) (`caliper-sdk`) when you build a loadable instrument plugin for Caliper App.

## Header Isolation

The `caliper-embed` package installs `embed.h`, `live.h`, `live_views.h`, `live_net.h`, `tensor.h`, `arrow_c.h`, and `services/` under `<prefix>/include/caliper-embed/caliper/`. Because `caliper-sdk` installs into `include/caliper/`, an instrument that links `caliper::sdk` never sees `<caliper/embed.h>` on its include path.

In the repository build, `cpp/include/caliper/` holds the C++17 headers (`caliper.hpp`, `torch.hpp`, and `embed.hpp`), and `Caliper::Caliper` exports symbols through `CALIPER_CPP_API` while hiding internal classes. See [CMake Setup](cmake-setup.md) to configure targets in CMake and [Package Linking](linking.md) for installing `caliper-embed`.
