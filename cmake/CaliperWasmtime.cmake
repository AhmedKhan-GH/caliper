# Wasmtime, the WebAssembly runtime of compiled modules in UI pieces (M20,
# docs/development/ui-pieces.md "Compiled Modules"), as the imported target caliper::wasmtime.
#
# Off by default. CALIPER_WITH_WASM_MODULES=ON downloads the pinned C API release archive of
# wasmtime for this platform at configure time, checks it against its SHA-256 below, and links its
# static library. Without the option nothing changes: no download, no target, and a piece that
# declares modules is refused with program.ui_modules_unavailable.
#
# The version is an LTS release (registry/versions.toml, entry wasmtime). To move the pin, copy
# each archive's SHA-256 from the release page (or `gh api repos/bytecodealliance/wasmtime/
# releases/tags/v<version>`) into the lines below in the same commit.

option(CALIPER_WITH_WASM_MODULES "Compiled WebAssembly modules in UI pieces, through wasmtime" OFF)

set(CALIPER_WASMTIME_VERSION 48.0.11)
set(CALIPER_WASMTIME_SHA256_aarch64-macos "b9136e7a23ba1755546630808ebee3a23492f27acfdf9eb0630a582738bcede4")
set(CALIPER_WASMTIME_SHA256_x86_64-macos "a8b4282ed019176508a08354e185035ad7c5730919f254c9aa5fecc2f0577cb4")
set(CALIPER_WASMTIME_SHA256_aarch64-linux "38131da38244a637381e984a5423272f0049a89c0153cfd5e13ceee057d017b4")
set(CALIPER_WASMTIME_SHA256_x86_64-linux "e19c436df3926a5e7010fd2540e21e6d6d6e4542278bb4e8a332c8020844b8b6")
set(CALIPER_WASMTIME_SHA256_x86_64-windows "ac85fed2dc7cfed8daab447afc436968e1ac18028a03ae39fd4d33ebd4c4c06d")

if(NOT CALIPER_WITH_WASM_MODULES OR TARGET caliper::wasmtime)
    return()
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    set(_wasmtime_arch "aarch64")
else()
    set(_wasmtime_arch "x86_64")
endif()
set(_wasmtime_ext "tar.xz")
set(_wasmtime_lib "lib/libwasmtime.a")
if(APPLE)
    set(_wasmtime_os "macos")
elseif(WIN32)
    set(_wasmtime_os "windows")
    set(_wasmtime_ext "zip")
    set(_wasmtime_lib "lib/wasmtime.lib")
else()
    set(_wasmtime_os "linux")
endif()
set(_wasmtime_platform "${_wasmtime_arch}-${_wasmtime_os}")
set(_wasmtime_sha "${CALIPER_WASMTIME_SHA256_${_wasmtime_platform}}")
if(NOT _wasmtime_sha)
    message(FATAL_ERROR "CALIPER_WITH_WASM_MODULES: no pinned wasmtime C API archive for ${_wasmtime_platform}.")
endif()

include(FetchContent)
set(_wasmtime_name "wasmtime-v${CALIPER_WASMTIME_VERSION}-${_wasmtime_platform}-c-api")
caliper_declare_archive(wasmtime_c_api
    URL https://github.com/bytecodealliance/wasmtime/releases/download/v${CALIPER_WASMTIME_VERSION}/${_wasmtime_name}.${_wasmtime_ext}
    URL_HASH SHA256=${_wasmtime_sha}
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_GetProperties(wasmtime_c_api)
if(NOT wasmtime_c_api_POPULATED)
    # The archive has no CMake project; it only needs unpacking.
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.30)
        FetchContent_MakeAvailable(wasmtime_c_api)
    else()
        FetchContent_Populate(wasmtime_c_api)
    endif()
endif()

add_library(caliper::wasmtime STATIC IMPORTED GLOBAL)
set_target_properties(caliper::wasmtime PROPERTIES
    IMPORTED_LOCATION "${wasmtime_c_api_SOURCE_DIR}/${_wasmtime_lib}"
    INTERFACE_INCLUDE_DIRECTORIES "${wasmtime_c_api_SOURCE_DIR}/include")
if(WIN32)
    # Static linking of the C API (crates/c-api/README.md): no dllimport, and the system libraries
    # that the Rust standard library uses.
    set_property(TARGET caliper::wasmtime PROPERTY
        INTERFACE_COMPILE_DEFINITIONS WASM_API_EXTERN= WASI_API_EXTERN=)
    set_property(TARGET caliper::wasmtime PROPERTY
        INTERFACE_LINK_LIBRARIES ws2_32 advapi32 userenv ntdll shell32 ole32 bcrypt)
elseif(NOT APPLE)
    set_property(TARGET caliper::wasmtime PROPERTY INTERFACE_LINK_LIBRARIES pthread dl m)
endif()
message(STATUS "Compiled WebAssembly modules: wasmtime ${CALIPER_WASMTIME_VERSION} (${_wasmtime_platform})")
