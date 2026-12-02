---
kind: procedure
---

# Package Linking

This guide installs the `caliper-embed` CMake package and links a standalone program against `caliper::embed`. It also verifies the library version at runtime and explains torch-free builds. The C interface (`caliper/embed.h`, `caliper/live.h`, and `caliper/live_views.h`) exposes a stable C ABI with no C++ types in its signatures. As a result, the installed shared library also works from Swift, Rust, or any language that can call C. For C++17 targets (`Caliper::Caliper` and `Caliper::Embed`), see [CMake Setup](cmake-setup.md). For the complete package specification, see [`caliper-embed` Package](embedding-api.md#caliper-embed-package).

## Package Installation

Caliper builds the embed shared library (`caliper_embed`) on macOS (Metal) and Windows (Vulkan). Build the target and install the `embed` component into a chosen prefix:

```sh
cmake --preset release
cmake --build cmake-build-release --target caliper_embed
cmake --install cmake-build-release --prefix <prefix> --component embed
```

Install `embed` into its own prefix when you want strict header isolation from [Caliper SDK](../instruments/sdk-package.md) (`--component sdk`). Even inside a shared prefix, embed headers install under `include/caliper-embed/caliper/` rather than `include/caliper/`. Thus an instrument that links `caliper::sdk` never sees `<caliper/embed.h>` on its include path.

| Installed Path | Contents |
|---|---|
| `lib/libcaliper_embed.dylib` (macOS) | Shared library with install name `@rpath/libcaliper_embed.dylib`. |
| `bin/caliper_embed.dll`, `lib/caliper_embed.lib` (Windows) | Shared library and MSVC import library. |
| `include/caliper-embed/caliper/` | `embed.h`, `live.h`, `live_views.h`, `live_net.h`, `tensor.h`, `arrow_c.h`, and `services/`. |
| `lib/cmake/caliper-embed/` | `caliper-embed-config.cmake`, version file, and exported `caliper::embed` target. |
| `share/caliper-embed/` | `LICENSE` and `NOTICE`. |

The shared library links `libcaliper` and every internal dependency privately (Metal or Vulkan, DuckDB, ImGui, ImPlot, ImPlot3D, ImGuiFileDialog, and GLFW). It exports only the C functions declared in `embed.h`, `live.h`, and `live_views.h`. On Windows, the export list omits `caliper_live_*` client functions, which exist on macOS only.

## CMake Configuration

Find the installed package with `find_package(caliper-embed 2.0 CONFIG REQUIRED)` and link `caliper::embed`. The package checks `SameMajorVersion` against interface version `2.0.0`. Thus a request for `2.0` accepts any `2.x` library and refuses `3.0`.

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_embedder LANGUAGES C CXX)

find_package(caliper-embed 2.0 CONFIG REQUIRED)

add_executable(my_embedder main.c)
target_link_libraries(my_embedder PRIVATE caliper::embed)
```

If your executable opens a macOS window in Objective-C++, add `OBJCXX` to `project(...)`. Then link the frameworks your own window code uses (`-framework Cocoa`, `-framework QuartzCore`, `-framework Metal`). You do not link any frameworks on behalf of the core, because `libcaliper_embed.dylib` carries its own load commands.

Configure and build outside the repository with `CMAKE_PREFIX_PATH`:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=<prefix>
cmake --build build
```

## Platform Runtime Rules

macOS and Windows handle shared library lookup and minimum OS versions differently:

- **macOS deployment target.** `libcaliper_embed.dylib` requires macOS 14.0 (Sonoma) or later. `caliper-embed-config.cmake` sets `CALIPER_MACOS_MIN` to `14.0` and applies it to `CMAKE_OSX_DEPLOYMENT_TARGET` unless your project, `-DCMAKE_OSX_DEPLOYMENT_TARGET`, or `MACOSX_DEPLOYMENT_TARGET` already chose a target.
- **macOS rpath.** CMake adds a build-tree rpath so executables run directly from their build folder. An installed executable needs an rpath entry that reaches `<prefix>/lib` (for example `-DCMAKE_INSTALL_RPATH=<prefix>/lib`), because the library install name is `@rpath/libcaliper_embed.dylib`.
- **Windows DLL copy.** Windows has no rpath, so place `caliper_embed.dll` beside your executable or on `PATH`. `examples/embed_host/CMakeLists.txt` copies `$<TARGET_FILE:caliper::embed>` beside the executable in a `POST_BUILD` step.

## Version Check

Check the loaded library version before you create a core. `CALIPER_EMBED_VERSION` encodes the header version at compile time as `(major << 16) | (minor << 8) | patch`. `caliper_embed_api_version()` returns the version that the loaded library implements. That call needs no live core and runs on any thread.

```c
#include <caliper/embed.h>
#include <stdio.h>

int check_embed_version(void) {
    uint32_t lib = caliper_embed_api_version();
    uint32_t major = lib >> 16;
    uint32_t minor = (lib >> 8) & 0xffu;
    uint32_t patch = lib & 0xffu;

    if (major != CALIPER_EMBED_VERSION_MAJOR || minor < CALIPER_EMBED_VERSION_MINOR) {
        fprintf(stderr, "embed library %u.%u.%u does not match required %d.%d+\n",
                major, minor, patch,
                CALIPER_EMBED_VERSION_MAJOR, CALIPER_EMBED_VERSION_MINOR);
        return 0;
    }
    return 1;
}
```

Refuse any library with a different major version or a lower minor version. Every struct passed across `embed.h` starts with `struct_size`. The core rejects any smaller `struct_size` and never reads past the caller's struct.

## Torch-Free Build

`libcaliper` and `libcaliper_embed.dylib` include no PyTorch headers and link no LibTorch symbols. When your program links its own ML framework or skips the LibTorch download, build with `release-notorch`:

```sh
cmake --preset release-notorch
cmake --build cmake-build-notorch --target caliper_embed
cmake --install cmake-build-notorch --prefix <prefix> --component embed
```

In a torch-free build, CMake skips LibTorch completely and no target carries a LibTorch rpath. See [Torch-Free Build](embedding-api.md#torch-free-build) for all CMake options and symbol verification commands.
