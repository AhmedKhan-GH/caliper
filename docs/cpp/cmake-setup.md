---
kind: procedure
---

# CMake Setup

This guide installs the `Caliper` CMake package (`0.1.0`), links an external C++17 project to `Caliper::Caliper` or `Caliper::Embed`, adds optional LibTorch support, and installs the standalone `caliper-embed` C view package (`caliper::embed`). See [Package Components](package-components.md) for component boundaries and header isolation rules.

## Package Installation

Build the targets for your platform and install the `cpp` component into a prefix folder. Use `release-notorch` when you do not need LibTorch in the Caliper build itself:

```sh
cmake --preset release-notorch
# macOS (sending, lazy Metal producer, and Embed):
cmake --build cmake-build-notorch --target caliper_cpp caliper_producer_shared caliper_embed
# Windows (sending and Embed):
cmake --build cmake-build-notorch --target caliper_cpp caliper_embed
# Linux (headless sending):
cmake --build cmake-build-notorch --target caliper_cpp

cmake --install cmake-build-notorch --prefix <prefix> --component cpp
```

Both `caliper_producer_shared` and `caliper_embed` install optionally when built, so a headless build of `caliper_cpp` alone also installs cleanly. On Apple Silicon macOS, release archives also distribute the prebuilt prefix as `Caliper-cpp-macos-arm64.tar.gz`. Extracting that archive into `<dir>` creates a top-level `caliper-cpp/` prefix folder, so pass `-DCMAKE_PREFIX_PATH=<dir>/caliper-cpp` to CMake. The `cpp` component places these files under `<prefix>`:

| Installed Path | Contents |
|---|---|
| `<prefix>/lib/libcaliper_cpp.dylib` (macOS) | Headless C++17 sender library (`libcaliper_cpp.so` on Linux) |
| `<prefix>/bin/caliper_cpp.dll`, `<prefix>/lib/caliper_cpp.lib` | Headless sender DLL and import library on Windows |
| `<prefix>/lib/libcaliper_producer.dylib` (macOS) | Optional Metal producer runtime loaded via `dlopen` on demand |
| `<prefix>/lib/libcaliper_embed.dylib` (macOS) | Optional view runtime (`caliper_embed.dll` and `.lib` on Windows) |
| `<prefix>/include/caliper-cpp/caliper/` | Public C++17 headers (`caliper.hpp`, `torch.hpp`, `embed.hpp`) and C headers |
| `<prefix>/lib/cmake/Caliper/` | `CaliperConfig.cmake`, `CaliperConfigVersion.cmake`, and `CaliperTargets.cmake` |
| `<prefix>/share/caliper-cpp/` | `LICENSE` and `NOTICE` |

## Headless Target Configuration

Find the package with `find_package(Caliper 0.1.0 CONFIG REQUIRED)` and link `Caliper::Caliper`. This target requires C++17 and links no GPU, window, or LibTorch frameworks:

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_trainer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Caliper 0.1.0 CONFIG REQUIRED)

add_executable(my_trainer main.cpp)
target_link_libraries(my_trainer PRIVATE Caliper::Caliper)
```

Configure and build outside this repository with `CMAKE_PREFIX_PATH`:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=<prefix>
cmake --build build
```

## Optional LibTorch Setup

Include `<caliper/torch.hpp>` only in targets that also link LibTorch. Find `Torch` in your project. Your binary then controls the LibTorch version and ABI flags:

```cmake
find_package(Caliper 0.1.0 CONFIG REQUIRED)
find_package(Torch REQUIRED)

add_executable(torch_trainer train.cpp)
target_link_libraries(torch_trainer PRIVATE Caliper::Caliper "${TORCH_LIBRARIES}")
```

`Caliper::Caliper` carries no LibTorch symbols and adds no LibTorch rpath.

## Embed Component Configuration

Request the `Embed` component when your C++17 program draws live views in a native window or offscreen target. `Caliper::Embed` links both `Caliper::Caliper` and `libcaliper_embed` and adds `<caliper/embed.hpp>`:

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_viewer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Caliper 0.1.0 CONFIG REQUIRED COMPONENTS Embed)

add_executable(my_viewer main.cpp)
target_link_libraries(my_viewer PRIVATE Caliper::Embed)
```

On macOS, add `OBJCXX` to `project(...)` if your own code opens an `NSWindow` or `NSView`. Link only the Apple frameworks your window code calls, because `libcaliper_embed.dylib` carries its own framework links.

## Standalone View Package

For external projects that link only the C view library (`caliper/embed.h`, `caliper/live.h`, and `caliper/live_views.h`), install `--component embed` into a prefix folder:

```sh
cmake --install cmake-build-notorch --prefix <prefix> --component embed
```

Then find `caliper-embed` from your external `CMakeLists.txt` and link `caliper::embed`:

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_embedder LANGUAGES C CXX)

find_package(caliper-embed 2.0 CONFIG REQUIRED)

add_executable(my_embedder main.c)
target_link_libraries(my_embedder PRIVATE caliper::embed)
```

Configure the external project with `-DCMAKE_PREFIX_PATH=<prefix>`. See [Package Linking](linking.md) for the full installed file tree, version checks, and torch-free install steps.

## Platform Runtime Rules

macOS, Linux, and Windows locate shared libraries through different mechanisms:

- **macOS deployment target:** Caliper requires macOS 14.0 (Sonoma) or later. Both `CaliperConfig.cmake` and `caliper-embed-config.cmake` set `CALIPER_MACOS_MIN` to `14.0` and apply it to `CMAKE_OSX_DEPLOYMENT_TARGET` when unset.
- **macOS and Linux rpath:** CMake adds build-tree rpaths automatically, and `caliper_cpp` sets `@loader_path` on macOS and `$ORIGIN` on Linux. Set `-DCMAKE_INSTALL_RPATH=<prefix>/lib` on installed binaries to locate `libcaliper_cpp` and `libcaliper_embed`, and keep `libcaliper_producer.dylib` beside `libcaliper_cpp.dylib` on macOS.
- **Windows DLL placement:** Copy `caliper_cpp.dll` (and `caliper_embed.dll` for `Caliper::Embed` or `caliper::embed`) beside your executable or add `<prefix>/bin` to `PATH`.

When `Caliper::Embed` is available, `CaliperConfig.cmake` sets `CALIPER_EMBED_SHARED_LIB` to the installed `caliper_embed` shared library path (`caliper_embed.dll` on Windows). On Windows with CMake 3.18–3.20, use that variable to stage both DLLs without `$<TARGET_RUNTIME_DLLS:...>`:

```cmake
if(WIN32)
    add_custom_command(TARGET my_viewer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:Caliper::Caliper> $<TARGET_FILE_DIR:my_viewer>
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CALIPER_EMBED_SHARED_LIB}" $<TARGET_FILE_DIR:my_viewer>
    )
endif()
```

For pure C programs and FFI hosts in Swift or Rust, see [Package Linking](linking.md) and [Program Embedding](program-embedding.md).
