cmake_minimum_required(VERSION 3.20...4.2)
# Every Apple binary is built for macOS 14.0 (Sonoma) or later; it must be set
# before project(). cmake/CaliperMacOSTarget.cmake says why 14.0.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/CaliperMacOSTarget.cmake)
project(caliper CXX C)

if(APPLE)
    enable_language(OBJC OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Suppress CLion compiler info warnings
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Use all available cores for building
include(ProcessorCount)
ProcessorCount(N)
if(NOT N EQUAL 0)
    set(CMAKE_BUILD_PARALLEL_LEVEL ${N})
    message(STATUS "Building with ${N} parallel jobs")
endif()

# ============================================================================
# Build Options (PyTorch-style)
# ============================================================================

# Dynamic CRT so host + instrument DLLs share one heap (docs/development/compatibility-and-epochs.md). DuckDB
# under /MD is unverified until the first Windows session — CALIPER_STATIC_CRT
# is the escape hatch if it breaks.
option(CALIPER_STATIC_CRT "Use static MSVC runtime (/MT) — pre-D7 behavior" OFF)
if(CALIPER_STATIC_CRT)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
else()
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
endif()
set(BUILD_SHARED_LIBS OFF)

# CUDA enabled
option(USE_CUDA "Build with CUDA support" ON)

if(USE_CUDA)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")

        if(NOT TARGET CUDA::nvToolsExt)
            add_library(CUDA::nvToolsExt INTERFACE IMPORTED)
        endif()

        message(STATUS "CUDA support: ENABLED (CUDA ${CUDAToolkit_VERSION})")
    else()
        message(WARNING "USE_CUDA is ON but no CUDA toolkit found — falling back to CPU")
        set(USE_CUDA OFF)
    endif()
endif()
if(NOT USE_CUDA)
    message(STATUS "CUDA support: DISABLED (CPU/MPS only)")
endif()

# Auto-enable MPS on macOS if Metal compiler is available
if(APPLE)
    execute_process(
        COMMAND xcrun --find metal
        RESULT_VARIABLE METAL_FOUND
        OUTPUT_QUIET ERROR_QUIET
    )
    if(METAL_FOUND EQUAL 0)
        option(USE_MPS "Build with MPS (Metal Performance Shaders) support for Apple Silicon" ON)
    else()
        option(USE_MPS "Build with MPS (Metal Performance Shaders) support for Apple Silicon" OFF)
        message(STATUS "Metal compiler not found. MPS support disabled.")
    endif()
else()
    option(USE_MPS "Build with MPS (Metal Performance Shaders) support for Apple Silicon" OFF)
endif()

option(BUILD_TESTS "Build tests" OFF)

# ---- Python-entry-point spike (caliper-python) ------------------------------
# libcaliper (core + Metal renderer + embed ABI) never includes a torch header:
# its renderers consume raw MTLBuffer / CUDA pointers through CaliperTensor, and
# only INSTRUMENTS (and the instrument-side adapter tests) link libtorch. These
# options make that boundary buildable: OFF skips the libtorch download/find_package
# and every torch-linking target, so one process can host libcaliper next to
# Python's own PyTorch installation.
option(CALIPER_WITH_TORCH   "Resolve and link LibTorch for torch instruments and adapter tests" ON)
# The core build compiles no instruments. ON also builds the example instruments
# (examples/hello_world and, with libtorch, examples/mnist) here,
# through the same caliper_add_instrument() that builds them against the installed SDK.
option(CALIPER_BUILD_INSTRUMENTS "Also build the example instruments in the core build" OFF)
option(CALIPER_BUILD_VIEWER "Build the caliper-viewer live-viewer process" ON)
option(CALIPER_BUILD_EXAMPLES "Build the embedder example (examples/embed_host)" ON)
option(CALIPER_BUILD_PYTHON  "Build the caliper Python extension (python/, nanobind)" OFF)
# A sanitizer build runs a test many times slower than a release build. A test TIMEOUT and a wait inside a
# test are hang guards that a sanitizer run must not exceed. The sanitizer gate (tools/sanitize.sh) sets this
# factor to 4. The end of this file multiplies each test TIMEOUT by the factor, and the wait helpers of the
# test sources multiply their bounds by it (tests/test_wait.h). The factor is 1 in every other build, thus no
# bound changes there.
set(CALIPER_TEST_TIMEOUT_SCALE 1 CACHE STRING "Factor for every test TIMEOUT and every wait of a test (sanitizer builds)")
if(NOT CALIPER_TEST_TIMEOUT_SCALE MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "CALIPER_TEST_TIMEOUT_SCALE must be a positive integer, not '${CALIPER_TEST_TIMEOUT_SCALE}'")
endif()
option(CALIPER_PACKAGE_BUILD "Omit local source and build-tree fallback paths for distributable packages" OFF)
# The builder (src/builder, design/builder-overview.md): the blueprint, catalog,
# command, loaders, ACP, session, MCP and agent libraries, caliper-mcp,
# caliper-acp-harness, caliper-builder-host and their tests. ON also links
# DuckDB's json extension into the host's DuckDB, for the loaders' JSON and
# JSONL readers (cmake/Dependencies.cmake). It is OFF by default on Windows:
# its sources have not been compiled with MSVC yet, and the Windows CI lane
# builds every target and runs every test, so a Windows session turns it on
# with -DCALIPER_WITH_BUILDER=ON and fixes what fails there.
if(WIN32)
    set(_caliper_builder_default OFF)
else()
    set(_caliper_builder_default ON)
endif()
option(CALIPER_WITH_BUILDER "Build the builder libraries, tools and tests (src/builder)" ${_caliper_builder_default})
if(CALIPER_BUILD_INSTRUMENTS AND NOT CALIPER_WITH_TORCH)
    message(STATUS "CALIPER_WITH_TORCH=OFF: skipping examples/mnist; building torch-free example instruments only")
endif()

# ============================================================================
# Include Dependencies (PyTorch-style architecture)
# ============================================================================

# Definitions that change how ImGui, ImPlot or ImPlot3D are compiled. The
# host's imgui target and every instrument's caliper::ui_stack get the same list,
# and it is an input of the UI-stack hash (cmake/CaliperUiStack.cmake).
set(CALIPER_UI_STACK_DEFINITIONS "IMGUI_USER_CONFIG=<caliper_imgui_config.h>")

# This file handles all third-party dependencies
include(cmake/Dependencies.cmake)
# The factor for tests/test_wait.h. It comes after the dependencies, thus no third-party target gets it.
if(NOT CALIPER_TEST_TIMEOUT_SCALE EQUAL 1)
    add_compile_definitions(CALIPER_TEST_TIMEOUT_SCALE=${CALIPER_TEST_TIMEOUT_SCALE})
endif()

# The runtime WGSL compiler, the imported target caliper::wgsl when its library is present.
include(cmake/CaliperWgsl.cmake)

# ============================================================================
# Caliper SDK (installable package, in-tree source)
# ============================================================================

# `cmake --install <build> --prefix <prefix> --component sdk` installs the
# caliper-sdk package that instruments outside this repository build against with
# find_package(caliper-sdk CONFIG): caliper::sdk, caliper::ui_stack,
# caliper::sdk_testing and caliper_add_instrument() (sdk/cmake/caliper-sdk-config.cmake
# lists what each holds). The core build uses the same targets and function.

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/caliper_versions.gen.cmake")

# The host's libtorch. The package records its version and location, and
# caliper_add_instrument(... TORCH) links exactly that libtorch.
if(CALIPER_WITH_TORCH)
    set(CALIPER_TORCH_VERSION "${Torch_VERSION}")
    set(CALIPER_TORCH_DIR "${LIBTORCH_DIR}")
else()
    set(CALIPER_TORCH_VERSION "")
    set(CALIPER_TORCH_DIR "")
endif()

# CALIPER_UI_STACK_HASH, and the install rules for the pinned UI-stack sources.
include(cmake/CaliperUiStack.cmake)

add_library(caliper_sdk INTERFACE)
add_library(caliper::sdk ALIAS caliper_sdk)
target_include_directories(caliper_sdk INTERFACE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/sdk/include>
    $<INSTALL_INTERFACE:include>
)

# UI stack: the pinned ImGui, ImPlot, ImPlot3D and ImGuiFileDialog, without
# any backend. Here it is the host's own libraries; the installed package
# builds the same sources inside the instrument's build (sdk/cmake/caliper-ui-stack.cmake).
add_library(caliper_ui_stack INTERFACE)
add_library(caliper::ui_stack ALIAS caliper_ui_stack)
target_include_directories(caliper_ui_stack INTERFACE
    ${THIRD_PARTY_DIR}/imgui
    ${THIRD_PARTY_DIR}/implot
    ${THIRD_PARTY_DIR}/implot3d
    ${THIRD_PARTY_DIR}/ImGuiFileDialog
)
target_link_libraries(caliper_ui_stack INTERFACE
    imgui implot implot3d ImGuiFileDialog
)

# Host-owned app-paths utility. Instruments that still need the shared data dir
# link this TARGET instead of compiling src/app_paths.cpp by path.
# Dies when instruments move to CaliperHost.instrument_data_dir (Phase 1+).
add_library(caliper_app_paths STATIC src/app_paths.cpp)
target_include_directories(caliper_app_paths PUBLIC ${CMAKE_SOURCE_DIR}/src)
set_target_properties(caliper_app_paths PROPERTIES POSITION_INDEPENDENT_CODE ON)

# doctest backs the tests here and ships in the package for an instrument's own
# tests (declared and fetched in cmake/Dependencies.cmake).
caliper_fetch_doctest()

# Fixture host for TDD of instruments and the sugar, plus doctest.
add_library(caliper_sdk_testing INTERFACE)
add_library(caliper::sdk_testing ALIAS caliper_sdk_testing)
target_include_directories(caliper_sdk_testing INTERFACE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/sdk/testing>
    $<INSTALL_INTERFACE:include/caliper-testing>)
target_link_libraries(caliper_sdk_testing INTERFACE
    caliper::sdk $<BUILD_INTERFACE:doctest::doctest>)

# caliper_add_instrument(), shared with the installed package.
include(sdk/cmake/CaliperAddInstrument.cmake)

# ---- SDK install rules (component: sdk) ----
include(CMakePackageConfigHelpers)
install(DIRECTORY sdk/include/ DESTINATION include COMPONENT sdk)
install(DIRECTORY sdk/testing/ DESTINATION include/caliper-testing COMPONENT sdk)
install(FILES "${doctest_SOURCE_DIR}/doctest/doctest.h"
    DESTINATION include/caliper-testing/doctest COMPONENT sdk)
install(FILES "${doctest_SOURCE_DIR}/LICENSE.txt"
    DESTINATION share/caliper-sdk/licenses RENAME doctest-LICENSE.txt COMPONENT sdk)
# ALIAS targets are build-tree-only; without EXPORT_NAME the installed export
# would be caliper::caliper_sdk.
set_target_properties(caliper_sdk PROPERTIES EXPORT_NAME sdk)
set_target_properties(caliper_sdk_testing PROPERTIES EXPORT_NAME sdk_testing)
install(TARGETS caliper_sdk caliper_sdk_testing EXPORT CaliperSDKTargets COMPONENT sdk)
install(EXPORT CaliperSDKTargets NAMESPACE caliper::
        DESTINATION lib/cmake/caliper-sdk COMPONENT sdk)
write_basic_package_version_file(
    "${CMAKE_BINARY_DIR}/caliper-sdk-config-version.cmake"
    VERSION ${CALIPER_SDK_VERSION} COMPATIBILITY SameMajorVersion)
# The libtorch path recorded here is the build's own; a consumer overrides it
# with -DCALIPER_TORCH_DIR=<libtorch root>.
configure_file(sdk/cmake/caliper-sdk-info.cmake.in
    "${CMAKE_BINARY_DIR}/caliper-sdk-info.cmake" @ONLY)
install(FILES
    "${CMAKE_SOURCE_DIR}/sdk/cmake/caliper-sdk-config.cmake"
    "${CMAKE_SOURCE_DIR}/sdk/cmake/caliper-ui-stack.cmake"
    "${CMAKE_SOURCE_DIR}/sdk/cmake/CaliperAddInstrument.cmake"
    "${CMAKE_BINARY_DIR}/caliper-sdk-info.cmake"
    "${CMAKE_BINARY_DIR}/caliper-sdk-config-version.cmake"
    DESTINATION lib/cmake/caliper-sdk COMPONENT sdk)
install(FILES
    "${CMAKE_SOURCE_DIR}/examples/hello_world/CMakeLists.txt"
    "${CMAKE_SOURCE_DIR}/examples/hello_world/hello_world.caliper.toml"
    "${CMAKE_SOURCE_DIR}/examples/hello_world/hello_world.cpp"
    DESTINATION share/caliper-sdk/examples/hello_world COMPONENT sdk)
install(FILES
    "${CMAKE_SOURCE_DIR}/examples/hello_world/tests/test_hello_world.cpp"
    DESTINATION share/caliper-sdk/examples/hello_world/tests COMPONENT sdk)
install(FILES
    "${CMAKE_SOURCE_DIR}/examples/mnist/CMakeLists.txt"
    "${CMAKE_SOURCE_DIR}/examples/mnist/mnist.caliper.toml"
    "${CMAKE_SOURCE_DIR}/examples/mnist/mnist_common.hpp"
    "${CMAKE_SOURCE_DIR}/examples/mnist/mnist.cpp"
    DESTINATION share/caliper-sdk/examples/mnist COMPONENT sdk)

# Host library: loader/negotiation logic, unit-testable without a renderer.
# tomlplusplus::tomlplusplus is declared and fetched in cmake/Dependencies.cmake.
caliper_fetch_tomlplusplus()

add_library(caliper_workspace_files STATIC src/builder/workspace_files.cpp)

if(NOT APPLE)
    # Runtime CUDA driver API loader (nvcuda.dll / libcuda.so.1) with zero
    # GLFW, ImGui, or desktop dependencies so headless producer and renderer
    # targets share one cached driver module handle.
    add_library(caliper_cuda_driver STATIC src/host/renderer/cuda_driver.cpp)
    target_include_directories(caliper_cuda_driver PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
    set_target_properties(caliper_cuda_driver PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    if(UNIX)
        target_link_libraries(caliper_cuda_driver PRIVATE ${CMAKE_DL_LIBS})
    endif()
endif()

add_library(caliper_host_lib STATIC
    src/host/instrument_manifest.cpp
    src/host/negotiation.cpp
    src/host/crash_guard.cpp
    src/host/instrument_loader.cpp
    src/host/demo_workspace.cpp
    src/host/builder/demo_files.cpp
    src/host/job_system.cpp
    src/host/metrics_store.cpp
    src/host/feed_store.cpp
    src/host/artifact_store.cpp
    src/host/data_store.cpp
    src/host/sha256.cpp
)
target_include_directories(caliper_host_lib PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
# DuckDB is a host implementation detail: it backs
# MetricsStore but no DuckDB type crosses metrics_store.h (pimpl). Link PRIVATE
# so the ABI seam stays clean; <duckdb.hpp> flows via duckdb_static's INTERFACE.
target_link_libraries(caliper_host_lib
    PRIVATE caliper_workspace_files
    PUBLIC caliper::sdk
           sternbild::tokens   # src/host/ui/sternbild_theme.h reads the design tokens
    PRIVATE tomlplusplus::tomlplusplus
            ${CALIPER_DUCKDB_LIBS})

# Device query (caliper.device.v1): Metal-API-only on Apple, no ML framework
# linked. The Metal/Foundation frameworks flow PUBLIC so consumers of
# caliper_host_lib (the caliper executable, the test binary) link them too.
if(APPLE)
    target_sources(caliper_host_lib PRIVATE
        src/host/device_query_apple.mm
        src/host/feed_provider_mac.mm)   # caliper.feed.v1 macOS sensor provider (T2)
    # IOKit backs the feed provider's GPU/SMC/power reads; Foundation carries
    # NSProcessInfo (thermal state). Both flow PUBLIC so consumers (the exe, the
    # test binary) link them too.
    target_link_libraries(caliper_host_lib PUBLIC
        "-framework Metal" "-framework Foundation" "-framework IOKit")
else()
    # Real CUDA detection (Phase 4) via the runtime-loaded driver API — still
    # no ML framework and no CUDA toolkit linked. Machines without an
    # NVIDIA driver fall through to the same CPU defaults as the old stub.
    target_sources(caliper_host_lib PRIVATE
        src/host/device_query_cuda.cpp)
    target_link_libraries(caliper_host_lib PUBLIC caliper_cuda_driver)
    if(UNIX)
        target_link_libraries(caliper_host_lib PRIVATE ${CMAKE_DL_LIBS})
    endif()
    if(WIN32)
        target_sources(caliper_host_lib PRIVATE
            src/host/feed_provider_win.cpp)   # caliper.feed.v1 Windows sensor provider (§6.2)
        # powrprof backs CallNtPowerInformation (sys.power.battery). PUBLIC so
        # consumers of the static lib (the exe, the test binary) link it too.
        target_link_libraries(caliper_host_lib PUBLIC powrprof)
    endif()
endif()
set_target_properties(caliper_host_lib PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
# What the host was built with, for the loader to compare with the [build] and
# [compat] tables that caliper_add_instrument() stamps into each instrument's
# manifest. CALIPER_HOST_TORCH_VERSION is defined only in a build with
# libtorch; the host never links libtorch, it only names the version its
# instruments must use.
target_compile_definitions(caliper_host_lib PUBLIC
    CALIPER_HOST_UI_STACK_HASH="${CALIPER_UI_STACK_HASH}"
    CALIPER_HOST_SDK_VERSION="${CALIPER_SDK_VERSION}")
if(CALIPER_WITH_TORCH)
    target_compile_definitions(caliper_host_lib PUBLIC
        CALIPER_HOST_TORCH_VERSION="${CALIPER_TORCH_VERSION}")
endif()

# Wire protocol v3 networking (src/host/net, caliper/live_net.h): the WebSocket
# layer (client and server), the strict JSON reader and canonical writer, the
# frame and message codec, the HTTP front door (upgrade checks, static files)
# and the hub that `caliper serve` runs. Portable C++17 with no graphics, Metal or torch
# dependency, so libcaliper's NetSource, the `caliper serve` hub and the
# headless tests share it. Windows links Winsock.
add_library(caliper_net STATIC
    src/host/net/sha1.cpp
    src/host/net/ws.cpp
    src/host/net/json.cpp
    src/host/net/wire.cpp
    src/host/net/wire_controls.cpp
    src/host/net/wire_scene.cpp
    src/host/net/wire_timelines.cpp
    src/host/net/wire_programs.cpp
    src/host/net/upgrade.cpp
    src/host/net/http_door.cpp
    src/host/net/hub.cpp
    src/host/net/hub_producer.cpp
    src/host/net/hub_viewer.cpp
    src/host/net/hub_flow.cpp
    src/host/net/hub_scene.cpp
    src/host/net/net_sender.cpp
)
target_include_directories(caliper_net PUBLIC
    ${CMAKE_SOURCE_DIR}/src/host
    ${CMAKE_SOURCE_DIR}/include)
if(WIN32)
    target_link_libraries(caliper_net PUBLIC ws2_32)
endif()
set_target_properties(caliper_net PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

# Managed Python runtime discovery, optional feature catalog, and Demo Manager
# (src/host/cli_setup.h, src/host/cli_demo.h), shared by `caliper setup`,
# `caliper demo`, the unit tests, and the app settings surface.
add_library(caliper_cli_setup STATIC
    src/host/cli_setup.cpp
    src/host/cli_demo.cpp)
target_include_directories(caliper_cli_setup PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_cli_setup PUBLIC caliper::sdk caliper_app_paths caliper_net)
set_target_properties(caliper_cli_setup PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

# Caliper API v0 (src/host/api/api_server.h): the routes, the token, Host and
# Origin checks of the HTTP interface to the running app, and its server around
# the hub. Headless, like caliper_net, so the unit tests link it directly; the
# app's side (src/host/api/app_api.cpp) is in the caliper executable.
add_library(caliper_api STATIC src/host/api/api_server.cpp)
target_link_libraries(caliper_api PUBLIC caliper_net)
set_target_properties(caliper_api PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

# The graphics layer of the renderer core (src/host/gfx, gfx.h): its backend-neutral core
# (validation, handles, the uniform arena, frames, serials, readback) and the recording
# backend that the headless tests use. Portable C++17 with no graphics API and nothing
# Emscripten cannot compile, so the native backends, the tests and the WebAssembly views
# share it. On Apple the Metal backend of the layer is added below. The live views' scene view
# draws through the layer, and so do the browser views, through the layer's WebGPU backend
# (web/wasm, its own Emscripten project); the native renderers keep their own paths for now.
add_library(caliper_gfx STATIC
    src/host/gfx/core.cpp
    src/host/gfx/recording_backend.cpp
)
target_include_directories(caliper_gfx PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_gfx PUBLIC caliper::sdk)
set_target_properties(caliper_gfx PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
if(APPLE)
    # The layer's Metal backend, Objective-C++ with ARC, on the renderer's device and queue.
    target_sources(caliper_gfx PRIVATE src/host/gfx/metal_backend.mm)
    set_source_files_properties(src/host/gfx/metal_backend.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    set_target_properties(caliper_gfx PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    target_link_libraries(caliper_gfx PUBLIC "-framework Metal" "-framework Foundation")
elseif(WIN32)
    # Isolated Win32 NT handle RAII and Vulkan Win32 helpers (<windows.h> confined here).
    target_sources(caliper_gfx PRIVATE src/host/gfx/vulkan_win32.cpp)
    target_link_libraries(caliper_gfx PUBLIC Vulkan::Headers PRIVATE volk::volk)
endif()

# The scene store, transforms, cameras, labels, and frame picks. Library pieces draw the batches.
add_library(caliper_scene STATIC
    src/host/scene/path.cpp
    src/host/scene/scene_tree.cpp
    src/host/scene/camera.cpp
    src/host/scene/labels.cpp
    src/host/scene/label_layout.cpp
    src/host/scene/pick.cpp
    src/host/scene/scale_bar.cpp)
target_include_directories(caliper_scene PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_scene PUBLIC caliper_gfx caliper::sdk)
set_target_properties(caliper_scene PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
# No floating-point contraction: the scene core composes cameras and normal matrices in double, and
# without fused multiply-adds its arithmetic is the same IEEE sequence natively as in WebAssembly,
# which has none. Camera matrices use the same floating-point rules on each backend.
if(NOT MSVC)
    target_compile_options(caliper_scene PRIVATE -ffp-contract=off)
endif()

# The browser viewer of instruments that GET /v0/blueprint answers
# (src/host/api/blueprint_page.h): the checked-in build of the web package's blueprint
# page, python/caliper/_web/blueprint.html, embedded as bytes, so the C++ build
# needs no Node. scripts/build_web.py refreshes that copy.
set(_blueprint_page_html "${CMAKE_SOURCE_DIR}/python/caliper/_web/blueprint.html")
set(_blueprint_page_cpp "${CMAKE_BINARY_DIR}/generated/caliper_blueprint_page.cpp")
add_custom_command(OUTPUT "${_blueprint_page_cpp}"
    COMMAND ${CMAKE_COMMAND} -DIN=${_blueprint_page_html} -DOUT=${_blueprint_page_cpp}
            -P "${CMAKE_SOURCE_DIR}/cmake/embed_blueprint_page.cmake"
    DEPENDS "${CMAKE_SOURCE_DIR}/cmake/embed_blueprint_page.cmake" "${_blueprint_page_html}"
    COMMENT "Embedding the blueprint page"
    VERBATIM)
add_library(caliper_blueprint_page STATIC "${_blueprint_page_cpp}")
target_include_directories(caliper_blueprint_page PRIVATE "${CMAKE_SOURCE_DIR}/src/host")
set_target_properties(caliper_blueprint_page PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

# The template files that `caliper new` writes (src/host/new_template.h): embedded
# at build time from examples/hello_world/ so the template and the worked example
# stay identical.
set(_new_template_dir "${CMAKE_SOURCE_DIR}/examples/hello_world")
set(_new_template_cpp "${CMAKE_BINARY_DIR}/generated/caliper_new_template.cpp")
add_custom_command(OUTPUT "${_new_template_cpp}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/generated"
    COMMAND ${CMAKE_COMMAND} "-DSRC_DIR=${_new_template_dir}" "-DOUT=${_new_template_cpp}"
            -P "${CMAKE_SOURCE_DIR}/cmake/embed_new_template.cmake"
    DEPENDS "${CMAKE_SOURCE_DIR}/cmake/embed_new_template.cmake"
            "${_new_template_dir}/CMakeLists.txt"
            "${_new_template_dir}/hello_world.caliper.toml"
            "${_new_template_dir}/hello_world.cpp"
            "${_new_template_dir}/tests/test_hello_world.cpp"
    COMMENT "Embedding the caliper new template"
    VERBATIM)
add_library(caliper_new_template STATIC "${_new_template_cpp}")
target_include_directories(caliper_new_template PRIVATE "${CMAKE_SOURCE_DIR}/src/host")
set_target_properties(caliper_new_template PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

# ============================================================================
# Tensor bridge and CPU colormap reference (compiled once)
# ============================================================================
# Bridge v1-v1.2 plus the shared CPU colormap reference (colormap_lut,
# map_f32_to_rgba8, expand_u8_to_rgba8). One static library that libcaliper,
# the renderer backends, and the tests link, so tensor_bridge.cpp compiles
# once instead of in every test executable.
add_library(caliper_tensor_bridge STATIC src/host/tensor_bridge.cpp)
target_include_directories(caliper_tensor_bridge PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_tensor_bridge PUBLIC caliper::sdk)
set_target_properties(caliper_tensor_bridge PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

# ============================================================================
# Metal renderer backend (C2, Apple only)
# ============================================================================
# The Metal HostRenderer backend + the ImGui Metal backend live in their own
# Objective-C++ static lib compiled with ARC (-fobjc-arc). Keeping it separate
# scopes ARC to these .mm files and keeps the exe a plain C++/OBJC build.
# The vendored imgui_impl_metal.mm compiles here rather than into the exe.
#
# background_process_mac.mm (src/host/background_process.h) keeps a process
# that draws without a visible window out of the Dock and the menu bar. It
# lives here because every binary that renders on macOS links this library:
# the caliper executable (for `caliper shot`) and the test binaries that open
# hidden windows.
#
# folder_picker_mac.mm (src/host/folder_picker.h) is the start screen's native
# folder chooser, an NSOpenPanel sheet on the app's window.
if(APPLE)
    add_library(caliper_metal_backend STATIC
        src/host/renderer/metal_renderer.mm
        src/host/background_process_mac.mm
        src/host/mouse_latency_mac.mm
        src/host/folder_picker_mac.mm
        ${THIRD_PARTY_DIR}/imgui/backends/imgui_impl_metal.mm
    )
    target_include_directories(caliper_metal_backend PRIVATE
        ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(caliper_metal_backend
        PUBLIC caliper::sdk caliper_tensor_bridge
               "-framework Metal" "-framework QuartzCore"
               "-framework Foundation" "-framework Cocoa"
        PRIVATE caliper::ui_stack imgui_backends glfw caliper_gfx)
    target_compile_definitions(caliper_metal_backend PUBLIC CALIPER_HAVE_METAL=1)
    set_source_files_properties(
        src/host/renderer/metal_renderer.mm
        src/host/background_process_mac.mm
        src/host/mouse_latency_mac.mm
        src/host/folder_picker_mac.mm
        ${THIRD_PARTY_DIR}/imgui/backends/imgui_impl_metal.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    set_target_properties(caliper_metal_backend PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON)
endif()

# ============================================================================
# Vulkan renderer backend (Phase 4, Windows only today)
# ============================================================================
# Sibling of the Metal backend: its own static lib holding the Vulkan
# HostRenderer + the vendored ImGui Vulkan backend (compiled against volk, so
# no Vulkan SDK / import lib is needed — vulkan-1.dll is loaded at runtime).
# The colormap compute shader compiles to a SPIR-V header at build time via
# the in-tree glslang (§16: byte-identical output to the CPU reference).
if(WIN32)
    set(CALIPER_SPV_DIR "${CMAKE_BINARY_DIR}/generated")

    # One glslang invocation, captured once. NAME is the output header basename,
    # SRC the shader file under src/host/renderer/shaders, VN the emitted C var.
    # The flags here are load-bearing: the colormap's byte-exact contract (§16)
    # means the generated headers must stay bit-identical, so every shader rule
    # MUST route through this one function — never a hand-tuned add_custom_command.
    function(caliper_compile_shader NAME SRC VN)
        add_custom_command(
            OUTPUT "${CALIPER_SPV_DIR}/${NAME}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${CALIPER_SPV_DIR}"
            COMMAND $<TARGET_FILE:glslang-standalone> -V --target-env vulkan1.1
                    --vn ${VN} -o "${CALIPER_SPV_DIR}/${NAME}"
                    "${CMAKE_SOURCE_DIR}/src/host/renderer/shaders/${SRC}"
            DEPENDS "${CMAKE_SOURCE_DIR}/src/host/renderer/shaders/${SRC}"
                    glslang-standalone
            COMMENT "Compiling ${SRC} -> SPIR-V header")
    endfunction()

    caliper_compile_shader(colormap_spv.h    colormap.comp kColormapSpv)
    add_custom_target(caliper_shaders DEPENDS
        "${CALIPER_SPV_DIR}/colormap_spv.h")

    # The direct-image kernels ship as checked-in PTX, embedded here so
    # no build needs the CUDA toolkit. See kernels/cmap_direct.cu.
    set(CALIPER_DIRECT_PTX "${CMAKE_SOURCE_DIR}/src/host/renderer/kernels/cmap_direct.ptx")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CALIPER_DIRECT_PTX}")
    file(READ "${CALIPER_DIRECT_PTX}" CALIPER_DIRECT_PTX_HEX HEX)
    string(REGEX REPLACE "(..)" "0x\\1," CALIPER_DIRECT_PTX_BYTES "${CALIPER_DIRECT_PTX_HEX}")
    file(GENERATE OUTPUT "${CALIPER_SPV_DIR}/cmap_direct_ptx.h" CONTENT
        "static const unsigned char kCmapDirectPtx[] = {${CALIPER_DIRECT_PTX_BYTES}0x00};\n")

    add_library(caliper_vulkan_backend STATIC
        src/host/renderer/vulkan_renderer.cpp
        ${THIRD_PARTY_DIR}/imgui/backends/imgui_impl_vulkan.cpp
    )
    add_dependencies(caliper_vulkan_backend caliper_shaders)
    target_include_directories(caliper_vulkan_backend PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/src/host
        ${CALIPER_SPV_DIR})
    target_compile_definitions(caliper_vulkan_backend
        PUBLIC CALIPER_HAVE_VULKAN=1
        PRIVATE IMGUI_IMPL_VULKAN_USE_VOLK
                VK_USE_PLATFORM_WIN32_KHR)
    target_link_libraries(caliper_vulkan_backend
        PUBLIC caliper::sdk caliper_tensor_bridge
        PRIVATE caliper_cuda_driver caliper_gfx volk::volk caliper::ui_stack imgui_backends glfw)
    set_target_properties(caliper_vulkan_backend PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON)
endif()

# ============================================================================
# libcaliper — the embeddable platform core (R4 / Compass, L1 self-host)
# ============================================================================
# The successor of caliper_host_lib for embedders: it aggregates the inner
# headless layer (caliper_host_lib) with the renderer/bridge/service-vending
# layer that used to be pinned in the caliper exe — host_services (service
# registry + vending), tensor_bridge (bridge v1–v1.2) — plus
# the ordered core lifecycle (core_lifecycle: renderer selection +
# instrument-canvas ImGui context). The caliper exe is now its first embedder.
#
# caliper_host_lib stays a renderer-free INNER target so caliper_tests remains
# headless (l1-survey do-not-touch): the renderer/bridge join the graph only at
# this layer. Metal/Vulkan backends link in per-OS exactly as they did in the
# exe. Output name `caliper` -> libcaliper.a (no clash with the `caliper` exe).
# POSIX session client and reader. The headless tests link this without the app
# or viewer. The Apple buffer wrapper still uses the device selected by each caller.
if(APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(caliper_live_posix OBJECT
        src/host/live/live_client.cpp
        src/host/live/live_session.cpp)
    target_link_libraries(caliper_live_posix PUBLIC caliper::sdk caliper_app_paths caliper_net)
    set_target_properties(caliper_live_posix PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    if(APPLE)
        target_sources(caliper_live_posix PRIVATE src/host/live/live_metal.mm)
        set_source_files_properties(src/host/live/live_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        set_target_properties(caliper_live_posix PROPERTIES
            OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
        target_link_libraries(caliper_live_posix PUBLIC "-framework Foundation" "-framework Metal")
    else()
        target_link_libraries(caliper_live_posix PUBLIC ${CMAKE_DL_LIBS})
    endif()
endif()

# src/host/live: the live-streaming attach (typed views fed from shared-memory
# or network snapshots). Listed explicitly so new files enter libcaliper and
# caliper_embed only by design; its .mm files compile with ARC like the backend.
# viewer_main.mm belongs only to caliper-viewer below.
set(CALIPER_LIVE_SOURCES
    src/host/live/live_controls.cpp
    src/host/live/live_points.cpp
    src/host/live/live_programs.cpp
    src/host/live/live_scene.cpp
    src/host/live/live_views.cpp
    src/host/live/live_views_draw.cpp
    src/host/live/live_views_scene.cpp
    src/host/live/scene_legacy.cpp
    src/host/live/scene_overlays.cpp
    src/host/live/scene_piece_form.cpp
)
if(APPLE)
    set(CALIPER_LIVE_OBJCXX_SOURCES
        src/host/live/live_activity.mm
        src/host/live/live_net_source.mm
        src/host/live/live_views_metal.mm
    )
    set_source_files_properties(${CALIPER_LIVE_OBJCXX_SOURCES}
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    # These sources compile with Clang Thread Safety Analysis (src/host/thread_safety.h), because their guarded
    # members carry annotations. An access outside the mutex is a compile error there. The definition turns
    # on the mutex annotations of a libc++ that needs it, and a newer libc++ ignores it. A source property
    # reaches only the targets of this directory, thus a source of a target in a subdirectory needs the same
    # two calls in its own CMakeLists.txt.
    set(CALIPER_THREAD_SAFETY_SOURCES
        src/host/live/live_net_source.mm
    )
    if(CMAKE_OBJCXX_COMPILER_ID MATCHES "Clang")
        set_property(SOURCE ${CALIPER_THREAD_SAFETY_SOURCES} APPEND PROPERTY COMPILE_OPTIONS
            "-Wthread-safety" "-Werror=thread-safety")
        set_property(SOURCE ${CALIPER_THREAD_SAFETY_SOURCES} APPEND PROPERTY COMPILE_DEFINITIONS
            "_LIBCPP_ENABLE_THREAD_SAFETY_ANNOTATIONS")
    endif()
    list(APPEND CALIPER_LIVE_SOURCES
        src/host/live/live_attach.cpp
        src/host/live/live_core.cpp
        ${CALIPER_LIVE_OBJCXX_SOURCES}
    )
else()
    # The native live renderer and attachment are Apple-only.
    list(APPEND CALIPER_LIVE_SOURCES
        src/host/live/live_unsupported.cpp
    )
endif()
add_library(libcaliper STATIC
    src/host/host_services.cpp
    src/host/export_service.cpp
    src/host/core_lifecycle.cpp
    src/host/embed/embed_core.cpp
    src/host/embed/embed_views.cpp
    ${CALIPER_LIVE_SOURCES}
)
# stb_image_write (vendored, third_party/stb) backs the host's PNG writers
# (export_service.cpp); build-time generated sources live in
# ${CMAKE_BINARY_DIR}/generated.
target_include_directories(libcaliper PRIVATE ${THIRD_PARTY_DIR}/stb
    ${CMAKE_BINARY_DIR}/generated)
# Namespaced alias for the inner headless layer, kept so any consumer can name
# it as caliper::host_lib (test CMake still links the raw caliper_host_lib).
add_library(caliper::host_lib ALIAS caliper_host_lib)
# src/host: internal host headers. include/: the embed C ABI root (caliper/
# embed.h) — a PUBLIC dir of THIS target ONLY, so embedders (who link
# libcaliper) can #include <caliper/embed.h> while instruments (who link only
# caliper::sdk = sdk/include, never libcaliper) physically cannot. The embed
# ABI is off the instrument include path by construction.
target_include_directories(libcaliper PUBLIC
    ${CMAKE_SOURCE_DIR}/src/host
    ${CMAKE_SOURCE_DIR}/include)
# caliper_app_paths: host_services + embed_core resolve caliper::app_data_path
# through this target (its own comment: "link this TARGET instead of compiling
# src/app_paths.cpp by path"). PUBLIC so the caliper exe gets it transitively —
# the exe no longer compiles app_paths.cpp by path (below).
# PRIVATE = CALIPER_CORE_LIBS (frameworks/GLFW/ImGui GLFW backend only), NOT the exe's full
# CALIPER_DEPENDENCY_LIBS: a static lib's private deps still propagate as
# link-only, so the full list would drag the chrome widgets (text editor,
# ImTerm) into every embedder, including the Python extension.
# caliper_scene (with caliper_gfx): the scene view of the live views draws scenes through the
# scene core and the graphics layer (src/host/live/live_scene.h).
target_link_libraries(libcaliper
    PUBLIC caliper_host_lib caliper_tensor_bridge caliper::sdk caliper::ui_stack caliper_app_paths caliper_net caliper_scene
    PRIVATE ${CALIPER_CORE_LIBS})
if(TARGET caliper_live_posix)
    target_link_libraries(libcaliper PRIVATE caliper_live_posix)
endif()
if(APPLE)
    target_link_libraries(libcaliper PUBLIC caliper_metal_backend)
endif()
if(WIN32)
    target_link_libraries(libcaliper PUBLIC caliper_vulkan_backend)
endif()
set_target_properties(libcaliper PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
# OUTPUT_NAME caliper collides with caliper.exe's import lib on MSVC (LNK1149:
# both would be caliper.lib in the build root). Windows keeps the target name
# (libcaliper.lib); Unix keeps the mac-proven libcaliper.a spelling via prefix.
if(NOT WIN32)
    set_target_properties(libcaliper PROPERTIES OUTPUT_NAME caliper)
endif()

# caliper_embed (caliper::embed): libcaliper and its static dependencies in one
# shared library that exports only the embed C functions, and the caliper-embed
# package that installs it (`cmake --install <build> --component embed`).
# cmake/CaliperEmbed.cmake describes the package. macOS and Windows only.
include(cmake/CaliperEmbed.cmake)

# caliper-viewer — the standalone live viewer process (src/host/live/
# viewer_main.mm): an AppKit window hosting the embed core attached to a
# training process's live session. Thin shell; the attach logic is in libcaliper.
if(APPLE AND CALIPER_BUILD_VIEWER)
    add_executable(caliper-viewer src/host/live/viewer_main.mm)
    set_source_files_properties(src/host/live/viewer_main.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(caliper-viewer PRIVATE libcaliper caliper::sdk
        "-framework Cocoa" "-framework QuartzCore" "-framework Metal")
    set_target_properties(caliper-viewer PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
        OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
endif()

# ============================================================================
# Main Application (host — first embedder of libcaliper)
# ============================================================================

# Sternbild house style (SPEC-sternbild.md, workstation revision): colour
# tokens, drawing helpers and font loading, one library that the caliper
# executable and the blueprint runtime (src/host/blueprint_runtime) both link, so the
# two share one copy of the faces sternbild::fonts() points to.
add_library(caliper_sternbild_ui STATIC
    src/host/app/desktop_settings.cpp
    src/host/ui/sternbild_theme.cpp
    src/host/ui/sternbild_fonts.cpp)
target_include_directories(caliper_sternbild_ui PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_sternbild_ui PUBLIC caliper::ui_stack caliper_app_paths sternbild::tokens)
target_link_libraries(caliper_sternbild_ui PRIVATE caliper_net caliper_workspace_files)
# A development build also finds the house fonts where the token package keeps them.
if(NOT CALIPER_PACKAGE_BUILD)
    get_target_property(_sternbild_fonts_dir sternbild::tokens STERNBILD_FONTS_DIR)
    target_compile_definitions(caliper_sternbild_ui PRIVATE CALIPER_TOKEN_FONTS_DIR="${_sternbild_fonts_dir}")
endif()
set_target_properties(caliper_sternbild_ui PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

# Sandboxed Luau UI piece VM and shared ImGui/ImPlot panel host (src/host/ui_piece).
# Built unconditionally before tests and builder so caliper_ui_tests runs everywhere
# and installs nothing into the sdk or embed components.
caliper_fetch_luau()
add_subdirectory(src/host/ui_piece)

# Desktop miniaudio playback engine (linked only into desktop playback targets).
include(cmake/CaliperAudio.cmake)

add_executable(caliper
    src/main.cpp
    src/host/instrument_process/launch.cpp
    # The landing screen, drawn with ImGui on every renderer backend, with its
    # recent projects and the Caliper icon of its rail.
    src/host/pages/landing_screen.cpp
    src/host/pages/recent_projects.cpp
    src/host/pages/app_icon.cpp
    src/host/pages/instrument_actions.cpp
    src/host/pages/project_loading.cpp
    src/host/pages/workspace_restore.cpp
    src/host/pages/project_tabs.cpp
    # The instrument page (page bar, status bar, dock space, docking by role,
    # the instrument's frame, the jobs tray), drawn by the app and by
    # `caliper shot`, which renders it into an offscreen canvas and writes a PNG.
    src/host/pages/instrument_page.cpp
    src/host/app/shot.cpp
    # Caliper API v0 for the app and for `caliper shot` (--api), and the
    # blueprint page's Open in browser, which hands the viewer's link to the
    # default browser.
    src/host/api/app_api.cpp
    src/host/open_url.cpp
    # caliper build <folder>: CMake against the installed SDK, then check, and
    # the out-of-line part of host_cli.h. Compiled wherever host_cli.h
    # dispatches (here and in caliper_tests).
    src/host/cli_build.cpp
    src/host/host_cli.cpp
    src/host/login_shell_env.cpp
    # The builder session in the app (src/host/builder/app_session.h) and the
    # blueprint page that draws its open blueprint (blueprint_page.h): the session and the
    # page when the builder is built (below), stubs that open nothing when it
    # is not.
    src/host/builder/app_session.cpp
    src/host/builder/blueprint_page.cpp
    src/host/builder/app_providers.cpp
    # The approval cards of agents' requests that wait for the person
    # (src/host/builder/approval_cards.h); a stub without the builder.
    src/host/builder/approval_cards.cpp
    # The side chat in the app (src/host/builder/chat_pane.h); a stub without
    # the builder.
    src/host/builder/chat_pane.cpp
)
# app_paths.cpp is no longer compiled by path here: it arrives via
# libcaliper -> caliper_app_paths (PUBLIC). Compiling it here too would be an
# ODR duplicate of that target's object.
target_include_directories(caliper PRIVATE ${CMAKE_SOURCE_DIR}/src/host)

# The house fonts and application wordmark faces come from the design token
# package (sternbild::tokens). They ship beside the executable like instruments
# do: <exe dir>/assets/fonts. A development build also reads the token fonts
# where the package keeps them (CALIPER_TOKEN_FONTS_DIR).
sternbild_tokens_copy_assets(caliper FONTS_DIR "$<TARGET_FILE_DIR:caliper>/assets/fonts")
# The start screen's rail shows the Caliper icon in full colour (pages/app_icon.h),
# from the token package's PNG, beside the executable in assets/icons.
get_target_property(_caliper_icon_png sternbild::tokens STERNBILD_ICON_CALIPER_PNG_256)
add_custom_command(TARGET caliper POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:caliper>/assets/icons"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_caliper_icon_png}" "$<TARGET_FILE_DIR:caliper>/assets/icons"
    COMMENT "Copying the Caliper icon for caliper"
)
unset(_caliper_icon_png)
# pages/app_icon.cpp decodes the icon with the vendored stb_image.
target_include_directories(caliper PRIVATE ${THIRD_PARTY_DIR}/stb)

# The host links the platform core (libcaliper, which PUBLIC-propagates
# caliper_host_lib + ui_stack + the per-OS renderer backend) plus the UI/platform
# libs it uses directly (imgui/glfw/implot chrome).
target_link_libraries(caliper PRIVATE libcaliper caliper::sdk caliper_api caliper_cli_setup caliper_blueprint_page caliper_new_template caliper_sternbild_ui caliper_audio_engine ${CALIPER_DEPENDENCY_LIBS})
if(APPLE)
    # Launch Services opens Open in browser's link in the process (src/host/open_url.cpp).
    target_link_libraries(caliper PRIVATE "-framework CoreServices")
endif()

if(USE_CUDA)
    target_compile_definitions(caliper PRIVATE USE_CUDA)
endif()

set_target_properties(caliper PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

if(MSVC)
    target_compile_options(caliper PRIVATE /W3 /MP /wd4251 /wd4275)
endif()
if(WIN32 AND MSVC)
    # Embed PerMonitorV2 DPI awareness, Windows 10/11 compatibility, and asInvoker UAC level.
    # /MANIFESTUAC:NO stops link.exe from synthesizing a second <trustInfo> node during mt.exe merge.
    target_sources(caliper PRIVATE src/host/app.manifest)
    target_link_options(caliper PRIVATE "/MANIFESTUAC:NO")
    set_target_properties(caliper PROPERTIES VS_GLOBAL_EnableUAC "false")
endif()
if(WIN32)
    # Native console companion (`caliper.com`) beside `caliper.exe` so cmd.exe and PowerShell
    # (PATHEXT=.COM;.EXE) run CLI commands synchronously with inherited stdio handles.
    add_executable(caliper-cli src/host/win32_cli_launcher.cpp)
    set_target_properties(caliper-cli PROPERTIES
        OUTPUT_NAME caliper
        SUFFIX ".com"
        PDB_NAME caliper-cli
        ARCHIVE_OUTPUT_NAME caliper-cli
        RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:caliper>"
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
    )
    if(MSVC)
        target_sources(caliper-cli PRIVATE src/host/app.manifest)
        target_compile_options(caliper-cli PRIVATE /W3 /wd4251 /wd4275)
        target_link_options(caliper-cli PRIVATE "/MANIFESTUAC:NO" "/SUBSYSTEM:CONSOLE" "/INCREMENTAL:NO")
        set_target_properties(caliper-cli PROPERTIES VS_GLOBAL_EnableUAC "false")
    endif()
endif()
if(MSVC AND CALIPER_WITH_TORCH)
    # LIBTORCH_DIR is resolved by Dependencies.cmake (CALIPER_TORCH_DIR or the
    # shared cache entry, with separate Debug and Release entries on Windows).
    add_custom_command(TARGET caliper POST_BUILD
        COMMAND ${CMAKE_COMMAND}
            "-DSRC_DIR=${LIBTORCH_DIR}/lib"
            "-DDST_DIR=$<TARGET_FILE_DIR:caliper>"
            -P "${CMAKE_SOURCE_DIR}/cmake/copy_torch_dlls.cmake"
        COMMENT "Copying PyTorch DLLs to executable directory"
    )
endif()

if(APPLE)
    if(CALIPER_WITH_TORCH AND NOT CALIPER_PACKAGE_BUILD)
        set_target_properties(caliper PROPERTIES
            INSTALL_RPATH "@executable_path;@executable_path/../Frameworks"
            BUILD_RPATH "@executable_path;@executable_path/../Frameworks;${LIBTORCH_DIR}/lib"
        )
    else()
        set_target_properties(caliper PROPERTIES
            INSTALL_RPATH "@executable_path;@executable_path/../Frameworks"
            BUILD_RPATH "@executable_path;@executable_path/../Frameworks"
        )
    endif()
elseif(UNIX)
    if(CALIPER_WITH_TORCH)
        set_target_properties(caliper PROPERTIES
            INSTALL_RPATH "$ORIGIN"
            BUILD_RPATH "$ORIGIN;${LIBTORCH_DIR}/lib"
        )
    else()
        set_target_properties(caliper PROPERTIES
            INSTALL_RPATH "$ORIGIN"
            BUILD_RPATH "$ORIGIN"
        )
    endif()
endif()

# ============================================================================
# Caliper C++ Sending Library (Caliper::Caliper) and C++17 Embed Wrapper (Caliper::Embed)
# ============================================================================
# Defined before examples/ so in-tree C++ programs (examples/mnist/train.cpp)
# link Caliper::Caliper and Caliper::Embed directly; caliper_producer_shared and
# cpp/tests finalize after src/host/producer below.
if(BUILD_TESTS)
    enable_testing()
endif()
set(CALIPER_CPP_DEFER_PRODUCER_AND_TESTS ON)
add_subdirectory(cpp)

# ============================================================================
# Instruments and MNIST Example
# ============================================================================
# The core build compiles no instruments, and the caliper target depends on
# none. Instruments build in their own repositories against the installed SDK
# with caliper_add_instrument(), and the example instruments under examples/
# build standalone the same way (cmake -S <folder> -DCMAKE_PREFIX_PATH=<sdk prefix>).
# BUILD_TESTS=ON or CALIPER_BUILD_INSTRUMENTS=ON also builds them here:
# examples/hello_world is the loader-test fixture (torch-free), and
# examples/mnist builds both the MNIST instrument (when BUILD_TESTS or
# CALIPER_BUILD_INSTRUMENTS is ON) and the Caliper C++ mnist_train executable
# whenever CALIPER_WITH_TORCH=ON.
if(BUILD_TESTS OR CALIPER_BUILD_INSTRUMENTS)
    add_subdirectory(examples/hello_world)
endif()
if(CALIPER_WITH_TORCH)
    add_subdirectory(examples/mnist)
endif()

# embed_host: the second embedder of libcaliper, linked to caliper::embed. A
# bare native-window host with an offscreen mode; not an instrument, not linked
# into `caliper`. It also builds on its own against the installed caliper-embed
# package (caliper_embed_install does that).
if(CALIPER_BUILD_EXAMPLES)
    add_subdirectory(examples/embed_host)
endif()

# ============================================================================
# Summary
# ============================================================================

message(STATUS "")
message(STATUS "========================================")
message(STATUS "Caliper Build Configuration")
message(STATUS "========================================")
message(STATUS "  C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  CUDA Support: ${USE_CUDA}")
message(STATUS "  MPS Support: ${USE_MPS}")
message(STATUS "  Parallel Jobs: ${N}")
message(STATUS "========================================")
message(STATUS "")

if(BUILD_TESTS)
    # Every test of the tree runs with the sidecar's offline switch, inherited
    # from ctest's own environment (src/builder/cmake/CaliperOfflineTests.cmake);
    # the entry builder_offline_switch checks it.
    include(src/builder/cmake/CaliperOfflineTests.cmake)
    caliper_offline_tests()
    add_subdirectory(tests)

    if(TARGET caliper_live_posix)
        add_executable(caliper_live_posix_tests tests/test_live_posix.cpp)
        target_link_libraries(caliper_live_posix_tests PRIVATE
            caliper_live_posix doctest::doctest)
        set_target_properties(caliper_live_posix_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            # The Python writer test loads this host function beside the POSIX reader.
            add_library(caliper_live_writer_hold MODULE tests/live_writer_hold.c)
            add_dependencies(caliper_live_posix_tests caliper_live_writer_hold)
            target_link_options(caliper_live_posix_tests PRIVATE "LINKER:--wrap=posix_fallocate")
            if(USE_CUDA AND CUDAToolkit_NVCC_EXECUTABLE AND TARGET CUDA::cudart)
                # Only this test needs a kernel. The POSIX reader and wheel
                # still build without the CUDA compiler, headers or runtime.
                # The rule passes the configured CUDA flags and host compiler.
                separate_arguments(_live_cuda_flags UNIX_COMMAND "${CMAKE_CUDA_FLAGS}")
                if(CMAKE_CUDA_HOST_COMPILER)
                    list(APPEND _live_cuda_flags -ccbin "${CMAKE_CUDA_HOST_COMPILER}")
                endif()
                set(_live_kernel "${CMAKE_CURRENT_BINARY_DIR}/live_cuda.o")
                add_custom_command(OUTPUT "${_live_kernel}"
                    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" ${_live_cuda_flags} -c -Xcompiler=-fPIC
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/live_cuda.cu" -o "${_live_kernel}"
                    DEPENDS tests/live_cuda.cu VERBATIM)
                target_sources(caliper_live_posix_tests PRIVATE "${_live_kernel}")
                target_link_libraries(caliper_live_posix_tests PRIVATE CUDA::cudart)
                target_compile_definitions(caliper_live_posix_tests PRIVATE CALIPER_TEST_LIVE_CUDA)
            endif()
        endif()
        add_test(NAME caliper_live_posix_tests COMMAND caliper_live_posix_tests)
        set_tests_properties(caliper_live_posix_tests PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # caliper_sdk_install: install the SDK component and build the probe and a
    # copy of examples/hello_world against it, using only find_package(caliper-sdk),
    # then check that an instrument source cannot include caliper/embed.h even with
    # the embed package in the same prefix (tests/sdk_install_probe/run.cmake).
    # The work folder holds those copies and builds; CI points it outside the
    # checkout.
    set(CALIPER_SDK_PROBE_DIR "${CMAKE_BINARY_DIR}/sdk-probe" CACHE PATH
        "Work folder of the caliper_sdk_install test")
    if(TARGET caliper_embed)
        set(_sdk_probe_with_embed ON)
    else()
        set(_sdk_probe_with_embed OFF)
    endif()
    add_test(NAME caliper_sdk_install COMMAND "${CMAKE_COMMAND}"
        "-DCALIPER_BUILD_DIR=${CMAKE_BINARY_DIR}"
        "-DCALIPER_SOURCE_DIR=${CMAKE_SOURCE_DIR}"
        "-DWORK_DIR=${CALIPER_SDK_PROBE_DIR}"
        "-DGENERATOR=${CMAKE_GENERATOR}"
        "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
        "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DBUILD_TYPE=$<CONFIG>"
        "-DEXPECT_SDK_VERSION=${CALIPER_SDK_VERSION}"
        "-DEXPECT_UI_STACK_HASH=${CALIPER_UI_STACK_HASH}"
        "-DLIB_PREFIX=${CMAKE_SHARED_LIBRARY_PREFIX}"
        "-DLIB_SUFFIX=${CMAKE_SHARED_LIBRARY_SUFFIX}"
        "-DEXE_SUFFIX=${CMAKE_EXECUTABLE_SUFFIX}"
        "-DWITH_EMBED=${_sdk_probe_with_embed}"
        -P "${CMAKE_SOURCE_DIR}/tests/sdk_install_probe/run.cmake")
    set_tests_properties(caliper_sdk_install PROPERTIES CALIPER_TIMEOUT_UNSCALED TRUE LABELS "sdk" TIMEOUT 900 COST 68
        RESOURCE_LOCK cmake_install)

    # caliper_embed_install: install the embed component alone to its own
    # prefix, check the installed tree and, on macOS, that the library exports
    # exactly the C functions of libcaliper.a; then build a copy of
    # examples/embed_host against the package with only find_package(caliper-embed)
    # and run it in its offscreen mode, which creates no window, on a copy of
    # the hello_world fixture (tests/embed_install/run.cmake). Without a GPU the run
    # is reported as skipped, as the GPU suites do. CI points the work folder
    # outside the checkout.
    if(TARGET caliper_embed)
        set(CALIPER_EMBED_PROBE_DIR "${CMAKE_BINARY_DIR}/embed-probe" CACHE PATH
            "Work folder of the caliper_embed_install test")
        set(_embed_probe_exports "")
        if(APPLE)
            set(_embed_probe_exports "-DNM=${CMAKE_NM}" "-DCORE_LIBRARY=$<TARGET_FILE:libcaliper>"
                "-DOBJCXX_COMPILER=${CMAKE_OBJCXX_COMPILER}")
        endif()
        add_test(NAME caliper_embed_install COMMAND "${CMAKE_COMMAND}"
            "-DCALIPER_BUILD_DIR=${CMAKE_BINARY_DIR}"
            "-DCALIPER_SOURCE_DIR=${CMAKE_SOURCE_DIR}"
            "-DWORK_DIR=${CALIPER_EMBED_PROBE_DIR}"
            "-DEXPECT_VERSION=${CALIPER_EMBED_PACKAGE_VERSION}"
            "-DINSTRUMENTS_DIR=${CMAKE_BINARY_DIR}/instruments"
            "-DGENERATOR=${CMAKE_GENERATOR}"
            "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
            "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
            "-DBUILD_TYPE=$<CONFIG>"
            "-DLIB_PREFIX=${CMAKE_SHARED_LIBRARY_PREFIX}"
            "-DLIB_SUFFIX=${CMAKE_SHARED_LIBRARY_SUFFIX}"
            "-DEXE_SUFFIX=${CMAKE_EXECUTABLE_SUFFIX}"
            ${_embed_probe_exports}
            -P "${CMAKE_SOURCE_DIR}/tests/embed_install/run.cmake")
        set_tests_properties(caliper_embed_install PROPERTIES CALIPER_TIMEOUT_UNSCALED TRUE LABELS "embed" TIMEOUT 900
            RESOURCE_LOCK "cmake_install;gpu"
            SKIP_REGULAR_EXPRESSION "headless run skipped: no GPU")
    endif()

    # caliper_host_names_no_instrument: no instrument id, name or window title
    # from examples/ may appear as a string literal in src/ or include/.
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME caliper_host_names_no_instrument COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/scripts/check_host_names_no_instrument.py"
            --root "${CMAKE_SOURCE_DIR}")
        set_tests_properties(caliper_host_names_no_instrument PROPERTIES LABELS "boundary;manual")
        # caliper_theme_colors: the theme holds no raw colour literal outside the generated
        # header of the design tokens. caliper_theme_colors_script tests the check itself.
        add_test(NAME caliper_theme_colors COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/scripts/check_theme_colors.py" --root "${CMAKE_SOURCE_DIR}")
        add_test(NAME caliper_theme_colors_script COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/scripts/test_check_theme_colors.py")
        set_tests_properties(caliper_theme_colors caliper_theme_colors_script PROPERTIES LABELS "boundary;manual")
        # caliper_registry: scripts/registry.py validates and checks copies for
        # registry/versions.toml, registry/env.toml, registry/names.toml, and registry/limits.toml.
        # caliper_registry_script tests scripts/registry.py.
        add_test(NAME caliper_registry COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/scripts/registry.py" --check --root "${CMAKE_SOURCE_DIR}")
        add_test(NAME caliper_registry_script COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/scripts/test_registry.py")
        set_tests_properties(caliper_registry caliper_registry_script PROPERTIES LABELS "boundary")
    else()
        message(STATUS "Python 3 not found: caliper_host_names_no_instrument is not registered")
    endif()
endif()

# The builder (src/builder) with the host's toml++, doctest and static DuckDB.
# It comes after enable_testing(), so that its ctest entries (builder_*) are
# registered beside the host's. The host library links its blueprint library for
# blueprint-based instruments; it installs nothing, so the sdk and embed install
# components do not change.
if(CALIPER_WITH_BUILDER)
    add_subdirectory(src/builder)
    # The draw half of programs in a viewer (src/host/draw/draw_runtime.h,
    # design/programmable-graphics.md): the render graph on the graphics
    # layer, over the composer of the builder's programs library. The browser
    # module compiles the same source (web/wasm/CMakeLists.txt).
    add_library(caliper_draw STATIC src/host/draw/draw_runtime.cpp src/host/draw/draw_pick.cpp
                src/host/draw/draw_text.cpp src/host/draw/key_mask.cpp)
    target_include_directories(caliper_draw PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
    target_link_libraries(caliper_draw PUBLIC caliper_gfx caliper_builder_programs)
    # On Metal the runtime translates each composed pass with caliper-wgsl and its bounds
    # checks (CALIPER_HAS_WGSL); without the library a program is refused with
    # program.compiler_unavailable, and the browser module takes the WGSL as it is.
    if(TARGET caliper::wgsl)
        target_link_libraries(caliper_draw PRIVATE caliper::wgsl)
    endif()
    set_target_properties(caliper_draw PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    # The app's host of draw halves (src/host/draw/draw_host.h): the programs of a blueprint for the
    # scene views, their resources, params and events. The scene view of the live views draws
    # programs where the build has it (CALIPER_HAVE_DRAW).
    add_library(caliper_draw_host STATIC src/host/draw/draw_host.cpp src/host/draw/scene_pieces.cpp)
    target_link_libraries(caliper_draw_host PUBLIC caliper_draw caliper_builder_blueprint caliper_scene caliper_net)
    # The scene view draws its shapes with the library pieces (draw/scene_pieces.h) wherever it is
    # compiled with the draw layer and linked with this library; the browser module compiles the same
    # converter (web/wasm/CMakeLists.txt).
    target_sources(caliper_draw_host PRIVATE src/host/draw/library_pieces.cpp)
    target_compile_definitions(caliper_draw_host PUBLIC
        CALIPER_HAVE_DRAW=1
        CALIPER_HAVE_SCENE_PIECES=1
        CALIPER_HAVE_LIBRARY_PIECES=1)
    set_target_properties(caliper_draw_host PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(libcaliper PUBLIC caliper_draw_host)
    if(BUILD_TESTS)
        add_executable(caliper_gfx_draw_tests src/host/draw/tests/test_draw_runtime.cpp)
        target_link_libraries(caliper_gfx_draw_tests PRIVATE caliper_draw_host doctest::doctest)
        add_test(NAME caliper_gfx_draw_tests COMMAND caliper_gfx_draw_tests)
        set_tests_properties(caliper_gfx_draw_tests PROPERTIES LABELS "gfx")
        # The graphics suite draws the two worked examples of pieces on Metal
        # (tests/gfx/gfx_pieces.cpp) in caliper_gfx_tests, which tests/ defines.
        if(APPLE AND TARGET caliper_gfx_tests)
            target_sources(caliper_gfx_tests PRIVATE ${CMAKE_SOURCE_DIR}/tests/gfx/gfx_pieces.cpp)
            target_link_libraries(caliper_gfx_tests PRIVATE caliper_draw_host)
        endif()
    endif()
    # The blueprint kind in the loader (src/host/instrument_blueprint.h): with the
    # builder, caliper_host_lib validates a blueprint-based instrument's blueprint with
    # the blueprint library and lists it Ready; without it the loader lists every
    # blueprint-based instrument as refused, and instrument_loader.cpp has no
    # builder dependency.
    target_sources(caliper_host_lib PRIVATE src/host/instrument_blueprint.cpp)
    target_link_libraries(caliper_host_lib PUBLIC caliper_builder_blueprint)
    target_compile_definitions(caliper_host_lib PRIVATE CALIPER_HOST_BLUEPRINT_RUNTIME=1)
    # Caliper API's command gateway over the builder session
    # (src/host/api/session_gateway.h), which serves the session's command
    # layer at /v0/commands. caliper_api itself builds without the builder.
    add_library(caliper_api_session STATIC src/host/api/session_gateway.cpp)
    target_link_libraries(caliper_api_session PUBLIC caliper_api caliper_builder_session)
    set_target_properties(caliper_api_session PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    # The blueprint runtime, which draws a blueprint's panels from the session's data,
    # with its harness caliper-blueprint-shot and its tests.
    add_subdirectory(src/host/blueprint_runtime)
    # The widget agent's inline surface, its agents and caliper-widget-shot.
    include(src/host/builder/widget_surface.cmake)
    # The widget agent's settings, caliper-agent-settings-shot and their tests.
    include(src/host/builder/agent_settings.cmake)
    # The side chat, caliper-chat-shot and their tests.
    include(src/host/builder/side_chat.cmake)
    # The WYSIWYG builder pane and caliper-builder-shot.
    include(src/host/builder/builder_pane.cmake)
endif()

# Standalone caliper_builder_programs for Vulkan producer and win_amd64 wheel
# builds when CALIPER_WITH_BUILDER is OFF (the default on Windows).
if((WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux") AND CALIPER_WITH_VULKAN
   AND NOT TARGET caliper_builder_programs)
    caliper_fetch_nlohmann_json()
    set(CALIPER_BUILDER_INCLUDE_ROOT "${CMAKE_SOURCE_DIR}/src/builder/include")
    if(NOT COMMAND caliper_builder_add_tests)
        macro(caliper_builder_add_tests)
        endmacro()
    endif()
    add_subdirectory(src/builder/programs)
endif()

# The producer runtime of GPU programs (src/host/producer, caliper_producer.h,
# design/gpu-programs.md), which the native module caliper._producer links, with
# its tests.
add_subdirectory(src/host/producer)

# Finalize the optional lazy GPU producer shared library (macOS) and C++ test suites.
include(cpp/producer_and_tests.cmake)

# The unified Caliper C++ CMake package (Caliper::Caliper and Caliper::Embed)
# installed under component `cpp`.
include(cmake/CaliperPackage.cmake)

# The builder session in the app (src/host/builder/app_session.h): with the
# builder, the caliper executable links the session library, the blueprint runtime
# that its blueprint page and panel.render draw with, and Caliper API's command
# gateway over the session, and app_session.cpp and blueprint_page.cpp hold the
# session and the page instead of their stubs. Its tests drive the
# session with a fake frame loop and the hidden app with a command script
# (tests/test_app_session.cpp); the second is POSIX only, as the hidden app's
# other process tests are, and is skipped without a Metal device.
if(TARGET caliper_builder_session)
    # Propagate CALIPER_WITH_BUILDER=1 once from caliper_builder_session so
    # every host target and test that links the session shares one switch.
    target_compile_definitions(caliper_builder_session PUBLIC CALIPER_WITH_BUILDER=1)
    target_link_libraries(caliper PRIVATE caliper_builder_session caliper_blueprint_runtime caliper_api_session
        caliper_catalog_providers)
    if(BUILD_TESTS)
        add_executable(caliper_app_session_tests tests/test_app_session.cpp src/host/builder/app_session.cpp)
        target_link_libraries(caliper_app_session_tests PRIVATE caliper_builder_test_main doctest::doctest
            caliper_builder_session caliper_api_session caliper_host_lib caliper_builder_mcp)
        target_include_directories(caliper_app_session_tests PRIVATE
            ${CMAKE_SOURCE_DIR}/src/host ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/third_party/stb)
        set_target_properties(caliper_app_session_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        if(TARGET hello_world)
            add_dependencies(caliper_app_session_tests hello_world)   # app.launch in the process test
        endif()
        add_test(NAME caliper_app_session COMMAND caliper_app_session_tests "--test-case-exclude=*hidden app*")
        set_tests_properties(caliper_app_session PROPERTIES LABELS "builder" TIMEOUT 120 RUN_SERIAL TRUE)
        # The whole route of an outside agent against the hidden app: Caliper
        # API's command endpoints build, open, render and capture a dashboard,
        # and caliper-mcp calls a command tool (tests/test_app_route.cpp).
        if(NOT WIN32 AND TARGET caliper-mcp)
            add_executable(caliper_app_route_tests tests/test_app_route.cpp)
            target_link_libraries(caliper_app_route_tests PRIVATE caliper_builder_test_main doctest::doctest
                caliper_builder_acp caliper_builder_duckdb)
            target_include_directories(caliper_app_route_tests PRIVATE ${CMAKE_SOURCE_DIR}/tests
                ${CMAKE_SOURCE_DIR}/src/builder/mcp/tests ${CMAKE_SOURCE_DIR}/src/builder/session/tests
                ${CMAKE_SOURCE_DIR}/third_party/stb)
            target_compile_definitions(caliper_app_route_tests PRIVATE CALIPER_MCP_EXE="$<TARGET_FILE:caliper-mcp>")
            set_target_properties(caliper_app_route_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
            add_dependencies(caliper_app_route_tests caliper caliper-mcp)
            add_test(NAME caliper_app_route COMMAND caliper_app_route_tests)
            set_tests_properties(caliper_app_route PROPERTIES LABELS "cli;builder" TIMEOUT 240 RESOURCE_LOCK gpu
                ENVIRONMENT "CALIPER_TEST_CALIPER_EXE=$<TARGET_FILE:caliper>;CALIPER_AGENT_OFFLINE=1"
                SKIP_REGULAR_EXPRESSION "run skipped: no GPU")
        endif()
        # The acceptance case "plot attention entropy per layer while it
        # trains" (tests/test_app_live.cpp): the hidden app attached to the
        # stream of caliper-attention-producer, a test tool with a hub of its
        # own that streams a model's sharpening attention, and a blueprint over the
        # live sources built and opened through Caliper API. macOS only, as
        # the app's network source is.
        if(APPLE AND TARGET caliper_net)
            add_executable(caliper-attention-producer tests/live_attention_producer.cpp)
            target_link_libraries(caliper-attention-producer PRIVATE caliper_net)
            target_include_directories(caliper-attention-producer PRIVATE ${CMAKE_SOURCE_DIR}/src/host)
            set_target_properties(caliper-attention-producer PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
            add_executable(caliper_app_live_tests tests/test_app_live.cpp)
            target_link_libraries(caliper_app_live_tests PRIVATE caliper_builder_test_main doctest::doctest
                nlohmann_json::nlohmann_json)
            target_include_directories(caliper_app_live_tests PRIVATE ${CMAKE_SOURCE_DIR}/tests
                ${CMAKE_SOURCE_DIR}/third_party/stb)
            set_target_properties(caliper_app_live_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
            add_dependencies(caliper_app_live_tests caliper caliper-attention-producer)
            if(TARGET hello_world)
                add_dependencies(caliper_app_live_tests hello_world)
            endif()
            # One entry per case: the acceptance case, F4 listing a stream of
            # caliper.serve() from its stream file, the attachment kept across
            # Home and the blueprint page until Detach, a second stream and a
            # stream that ends, files dropped on the live page, a pan and an orbit
            # of a scene panel read from the frame log, the slow start of each and
            # the right click's tolerance, and "Save
            # changes to <name>?" before F3, the Save dialog of a first save
            # (Cmd+S in it, and another document replacing the open one), an
            # open from the landing and a close over unsaved changes, and an
            # agent's launch over unsaved changes held on an approval card.
            foreach(_case IN ITEMS
                    "live_entropy|app live: attention entropy per layer*"
                    "live_f4_stream|app live: F4 lists a caliper.serve() stream*"
                    "live_home_keeps|app live: the stream stays attached*"
                    "live_second_stream|app live: a second stream replaces the first*"
                    "live_drop|app live: files dropped on the live page*"
                    "live_scene_pan|app live: a right-button pan of a scene panel*"
                    "live_scene_stale|app live: an orbit and a pan whose press comes before*"
                    "live_scene_slow|app live: a slow orbit and pan of a scene panel*"
                    "save_new|app save: F3 New Instrument over unsaved changes*"
                    "save_dialog|app save: the Save dialog of a first save*"
                    "save_open|app save: opening another instrument*"
                    "restore|app restore: opening the project*"
                    "save_close|app save: closing the window*"
                    "launch_mcp|app launch: an outside agent's launch*"
                    "launch_agent|app launch: an in-app agent's launch*"
                    "launch_reply|app launch: the answer to an outside agent's launch*")
                string(REPLACE "|" ";" _parts "${_case}")
                list(GET _parts 0 _name)
                list(GET _parts 1 _filter)
                add_test(NAME caliper_app_${_name} COMMAND caliper_app_live_tests "--test-case=${_filter}")
                set_tests_properties(caliper_app_${_name} PROPERTIES LABELS "cli;builder;live" TIMEOUT 240 RESOURCE_LOCK gpu
                    ENVIRONMENT "CALIPER_TEST_CALIPER_EXE=$<TARGET_FILE:caliper>;CALIPER_TEST_PRODUCER_EXE=$<TARGET_FILE:caliper-attention-producer>;CALIPER_TEST_INSTRUMENTS=${CMAKE_BINARY_DIR}/instruments;CALIPER_AGENT_OFFLINE=1"
                    SKIP_REGULAR_EXPRESSION "run skipped: no GPU")
            endforeach()
        endif()
        if(NOT WIN32)
            add_test(NAME caliper_app_session_hidden
                     COMMAND caliper_app_session_tests "--test-case=app session: the hidden app*")
            set_tests_properties(caliper_app_session_hidden PROPERTIES LABELS "cli;builder" TIMEOUT 240 RESOURCE_LOCK gpu
                ENVIRONMENT "CALIPER_TEST_CALIPER_EXE=$<TARGET_FILE:caliper>;CALIPER_TEST_INSTRUMENTS=${CMAKE_BINARY_DIR}/instruments;CALIPER_AGENT_OFFLINE=1"
                SKIP_REGULAR_EXPRESSION "run skipped: no GPU")
        endif()
    endif()
    # The host's catalog providers for live views, feed channels and metrics.
    add_subdirectory(src/host/catalog_providers)
    # The approval cards' link to the diff card and their tests.
    include(src/host/builder/approval_cards.cmake)
    # The model runner of Hosted Runs and its tests.
    include(src/host/runner/runner.cmake)
    # The runs panel, caliper-runs-panel-shot and their tests.
    include(src/host/builder/runs_panel.cmake)
endif()

if(APPLE)
    include(src/host/instrument_process/surface.cmake)
    include(cmake/CaliperBundle.cmake)
endif()

# The Python extension (caliper-python spike): a nanobind module over the embed
# C ABI, built by scikit-build-core with CALIPER_WITH_TORCH=OFF so libcaliper
# lives next to Python's own torch in one process.
if(CALIPER_BUILD_PYTHON)
    add_subdirectory(python)
endif()

# Each test TIMEOUT times CALIPER_TEST_TIMEOUT_SCALE (see its definition above). A test with the property
# CALIPER_TIMEOUT_UNSCALED keeps its TIMEOUT: its time goes to a build without sanitizer flags, and 4 times its
# TIMEOUT is longer than a suite step of .github/workflows/sanitizers.yml (45 minutes).
function(caliper_scale_test_timeouts dir)
    get_property(_tests DIRECTORY "${dir}" PROPERTY TESTS)
    foreach(_test IN LISTS _tests)
        get_property(_timeout TEST "${_test}" DIRECTORY "${dir}" PROPERTY TIMEOUT)
        get_property(_unscaled TEST "${_test}" DIRECTORY "${dir}" PROPERTY CALIPER_TIMEOUT_UNSCALED)
        if(_unscaled OR NOT _timeout)
            continue()
        endif()
        if(NOT _timeout MATCHES "^[0-9]+$")
            message(FATAL_ERROR "The TIMEOUT of ${_test} is '${_timeout}'. This scaling handles whole seconds only.")
        endif()
        math(EXPR _scaled "${_timeout} * ${CALIPER_TEST_TIMEOUT_SCALE}")
        set_property(TEST "${_test}" DIRECTORY "${dir}" PROPERTY TIMEOUT ${_scaled})
    endforeach()
    get_property(_subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
    foreach(_subdir IN LISTS _subdirs)
        caliper_scale_test_timeouts("${_subdir}")
    endforeach()
endfunction()
if(NOT CALIPER_TEST_TIMEOUT_SCALE EQUAL 1)
    # The TEST ... DIRECTORY form of get_property and set_property came with CMake 3.28.
    if(CMAKE_VERSION VERSION_LESS 3.28)
        message(FATAL_ERROR "CALIPER_TEST_TIMEOUT_SCALE other than 1 needs CMake 3.28 or later, not ${CMAKE_VERSION}.")
    endif()
    # Deferred, thus it runs after the tests that the match suites add with cmake_language(DEFER) to this directory.
    cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL caliper_scale_test_timeouts "${CMAKE_SOURCE_DIR}")
endif()
