---
kind: procedure
---

# CMake Setup

This guide builds the Caliper C++ targets (`Caliper::Caliper` and `Caliper::Embed`) in CMake, links optional LibTorch support, and installs the standalone `caliper-embed` C view package (`caliper::embed`). See [Package Components](package-components.md) for target boundaries and header isolation rules.

## Repository Targets

Configure the repository with `release-notorch` when you do not need LibTorch in the Caliper build itself, then build the targets for your platform:

```sh
cmake --preset release-notorch
# macOS (sending, lazy Metal producer, and C view library):
cmake --build cmake-build-notorch --target caliper_cpp caliper_producer_shared caliper_embed
# Windows (sending and C view library):
cmake --build cmake-build-notorch --target caliper_cpp caliper_embed
# Linux (headless sending):
cmake --build cmake-build-notorch --target caliper_cpp
```

Both `Caliper::Caliper` (`caliper_cpp`) and `Caliper::Embed` (`caliper_cpp_embed`, which links `caliper_embed` and `Caliper::Caliper`) are CMake alias targets exposed by `cpp/CMakeLists.txt`.

## Headless Target Configuration

Include the Caliper repository with `add_subdirectory(...)` (or add a target inside this repository) and link `Caliper::Caliper`. This target requires C++17, adds `cpp/include` for `<caliper/caliper.hpp>`, and links no GPU, window, or LibTorch frameworks:

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_trainer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(path/to/caliper caliper_build)

add_executable(my_trainer main.cpp)
target_link_libraries(my_trainer PRIVATE Caliper::Caliper)
```

On macOS, build `caliper_producer_shared` alongside `caliper_cpp` when you want `libcaliper_producer.dylib` available for on-demand GPU derive programs.

## Optional LibTorch Setup

Include `<caliper/torch.hpp>` only in targets that also link LibTorch. Find `Torch` in your project. Your binary then controls the LibTorch version and ABI flags:

```cmake
find_package(Torch REQUIRED)

add_executable(torch_trainer train.cpp)
target_link_libraries(torch_trainer PRIVATE Caliper::Caliper "${TORCH_LIBRARIES}")
```

`Caliper::Caliper` carries no LibTorch symbols and adds no LibTorch rpath.

## Embed Target Configuration

Link `Caliper::Embed` when your C++17 program draws live views in a native window or offscreen target. `Caliper::Embed` links both `Caliper::Caliper` and `caliper_embed` and provides `<caliper/embed.hpp>`:

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_viewer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(path/to/caliper caliper_build)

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

- **macOS deployment target:** Caliper requires macOS 14.0 (Sonoma) or later. `cmake/CaliperMacOSTarget.cmake` and `caliper-embed-config.cmake` set `CALIPER_MACOS_MIN` to `14.0` when `CMAKE_OSX_DEPLOYMENT_TARGET` is unset.
- **macOS and Linux rpath:** `caliper_cpp` sets `@loader_path` on macOS and `$ORIGIN` on Linux, and CMake adds build-tree rpaths automatically. Keep `libcaliper_producer.dylib` beside `libcaliper_cpp.dylib` on macOS, and set an rpath to `<prefix>/lib` for installed binaries that link `libcaliper_embed.dylib`.
- **Windows DLL placement:** Copy `caliper_cpp.dll` (and `caliper_embed.dll` when linking views) beside your executable or add its folder to `PATH`.

For pure C programs and FFI hosts in Swift or Rust, see [Package Linking](linking.md) and [Program Embedding](program-embedding.md).
