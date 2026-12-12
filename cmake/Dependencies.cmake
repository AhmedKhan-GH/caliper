# ============================================================================
# Caliper Dependencies Configuration (PyTorch-style)
# ============================================================================
#
# This file orchestrates all third-party dependencies following PyTorch's
# architecture:
#   0. FetchContent declarations (single source of truth for the whole repo)
#   1. System libraries (find on system)
#   2. Header-only libraries (include paths only)
#   3. CMake-based libraries (add_subdirectory)
#   4. Instrument-only LibTorch (CALIPER_TORCH_DIR override or shared cache)
#
# Standalone sub-builds (src/builder, python/netio, web/wasm) and
# cmake/SternbildTokens.cmake include this file with
# CALIPER_DEPENDENCIES_DECLARATIONS_ONLY=ON and call the caliper_fetch_*()
# functions they need.
#
# ============================================================================

# Single-source-of-truth FetchContent pins.
set(CALIPER_TOMLPLUSPLUS_TAG v3.4.0)
set(CALIPER_TOMLPLUSPLUS_SHA256 8517f65938a4faae9ccf8ebb36631a38c1cadfb5efa85d9a72e15b9e97d25155)
set(CALIPER_NLOHMANN_JSON_VERSION 3.11.3)
set(CALIPER_NLOHMANN_JSON_SHA256 d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d)
set(CALIPER_LUAU_VERSION 0.748)
set(CALIPER_LUAU_SHA256 810b13d1480a7a2efa66fe356d7e551d2ba3548823a69a4df5a6597f2beb35e5)
set(CALIPER_DOCTEST_TAG v2.4.11)
set(CALIPER_DOCTEST_SHA256 632ed2c05a7f53fa961381497bf8069093f0d6628c5f26286161fbd32a560186)
set(STERNBILD_TOKENS_REPOSITORY https://github.com/AhmedKhan-GH/organization)
set(STERNBILD_TOKENS_TAG design-v2.1.0)
set(STERNBILD_TOKENS_COMMIT 2ee7639ff8fb3cd0e0d7a846826f92e58e90fb99)
# SHA-256 of https://github.com/AhmedKhan-GH/organization/archive/<STERNBILD_TOKENS_COMMIT>.tar.gz
set(STERNBILD_TOKENS_SHA256 d5eb534ce05b51178cee3ce6028e08f768832d2e85e551a27eafcf13eb5f9ae5)

# Optional folder that keeps the downloaded source archives. Every dependency below is a
# hashed archive, and with this folder set, FetchContent downloads an archive only when the
# folder does not hold it yet, and every build folder that configures from the same folder
# unpacks the same copy. CI restores the folder from the GitHub Actions cache. Without the
# setting, each build folder downloads into its own _deps folder, as before.
set(CALIPER_SOURCE_CACHE_DIR "$ENV{CALIPER_SOURCE_CACHE_DIR}" CACHE PATH
    "Shared folder for downloaded dependency archives (default: none, each build folder downloads its own)")

# FetchContent_Declare for a hashed archive. Without CALIPER_SOURCE_CACHE_DIR it is the plain call.
# With the folder set, the archive goes into the folder once, as <name>-<digest start>-<file>, and
# FetchContent unpacks it from there, so no build folder downloads it again. FetchContent does not
# do this by itself: since CMake 3.30 (policy CMP0168) it downloads into the build folder, and it
# ignores DOWNLOAD_DIR there. A file in the folder with another hash is removed and downloaded
# again. The download retries three times on the error codes that ExternalProject retries.
# Arguments: <name> URL <url> URL_HASH <ALGO=digest> [other FetchContent_Declare arguments].
function(caliper_declare_archive name)
    cmake_parse_arguments(PARSE_ARGV 1 _a "" "URL;URL_HASH" "")
    set(_url "${_a_URL}")
    if(CALIPER_SOURCE_CACHE_DIR AND _a_URL_HASH MATCHES "^([A-Za-z0-9]+)=([0-9a-fA-F]+)$")
        set(_algo "${CMAKE_MATCH_1}")
        string(TOLOWER "${CMAKE_MATCH_2}" _digest)
        get_filename_component(_base "${_a_URL}" NAME)
        string(SUBSTRING "${_digest}" 0 12 _short)
        set(_dest "${CALIPER_SOURCE_CACHE_DIR}/${name}-${_short}-${_base}")
        if(EXISTS "${_dest}")
            file(${_algo} "${_dest}" _have)
            if(NOT _have STREQUAL _digest)
                file(REMOVE "${_dest}")
            endif()
        endif()
        if(NOT EXISTS "${_dest}")
            file(MAKE_DIRECTORY "${CALIPER_SOURCE_CACHE_DIR}")
            set(_code 1)
            foreach(_try RANGE 1 3)
                file(DOWNLOAD "${_a_URL}" "${_dest}.part" EXPECTED_HASH ${_a_URL_HASH}
                     STATUS _status TLS_VERIFY ON)
                list(GET _status 0 _code)
                if(_code EQUAL 0)
                    break()
                endif()
                file(REMOVE "${_dest}.part")
                if(_code IN_LIST "7;6;8;15;28;35" AND _try LESS 3)
                    execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 5)
                else()
                    break()
                endif()
            endforeach()
            if(NOT _code EQUAL 0)
                message(FATAL_ERROR "Download of ${name} failed: ${_a_URL}\n  ${_status}")
            endif()
            file(RENAME "${_dest}.part" "${_dest}")
        endif()
        set(_url "${_dest}")
    endif()
    include(FetchContent)
    FetchContent_Declare(${name} URL "${_url}" URL_HASH ${_a_URL_HASH} ${_a_UNPARSED_ARGUMENTS})
endfunction()

function(caliper_fetch_tomlplusplus)
    if(TARGET tomlplusplus::tomlplusplus)
        return()
    endif()
    include(FetchContent)
    caliper_declare_archive(tomlplusplus
        URL https://github.com/marzer/tomlplusplus/archive/refs/tags/${CALIPER_TOMLPLUSPLUS_TAG}.tar.gz
        URL_HASH SHA256=${CALIPER_TOMLPLUSPLUS_SHA256}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(tomlplusplus)
endfunction()

function(caliper_fetch_nlohmann_json)
    if(TARGET nlohmann_json::nlohmann_json)
        return()
    endif()
    include(FetchContent)
    set(JSON_BuildTests OFF CACHE INTERNAL "")
    caliper_declare_archive(nlohmann_json
        URL https://github.com/nlohmann/json/releases/download/v${CALIPER_NLOHMANN_JSON_VERSION}/json.tar.xz
        URL_HASH SHA256=${CALIPER_NLOHMANN_JSON_SHA256})
    FetchContent_MakeAvailable(nlohmann_json)
endfunction()

function(caliper_fetch_doctest)
    include(FetchContent)
    if(NOT TARGET doctest::doctest)
        # doctest v2.4.11 declares cmake_minimum_required 2.8, which CMake >= 4.0 rejects.
        set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
        caliper_declare_archive(doctest
            URL https://github.com/doctest/doctest/archive/refs/tags/${CALIPER_DOCTEST_TAG}.tar.gz
            URL_HASH SHA256=${CALIPER_DOCTEST_SHA256}
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
        FetchContent_MakeAvailable(doctest)
    endif()
    FetchContent_GetProperties(doctest SOURCE_DIR _doctest_src BINARY_DIR _doctest_bin)
    if(_doctest_src)
        set(doctest_SOURCE_DIR "${_doctest_src}" PARENT_SCOPE)
    endif()
    if(_doctest_bin)
        set(doctest_BINARY_DIR "${_doctest_bin}" PARENT_SCOPE)
    endif()
endfunction()

function(caliper_fetch_sternbild_tokens)
    if(TARGET sternbild::tokens)
        return()
    endif()
    include(FetchContent)
    # The archive of the pinned commit, not a clone. GitHub guarantees that the files in the
    # archive of a commit never change, and the hash catches a change of the compressed bytes.
    caliper_declare_archive(sternbild_tokens
        URL ${STERNBILD_TOKENS_REPOSITORY}/archive/${STERNBILD_TOKENS_COMMIT}.tar.gz
        URL_HASH SHA256=${STERNBILD_TOKENS_SHA256}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SOURCE_SUBDIR packages/sternbild-tokens-c)
    FetchContent_MakeAvailable(sternbild_tokens)
endfunction()

function(caliper_fetch_luau)
    if(TARGET Luau.VM)
        return()
    endif()
    include(FetchContent)
    set(LUAU_BUILD_CLI OFF CACHE BOOL "" FORCE)
    set(LUAU_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LUAU_BUILD_WEB OFF CACHE BOOL "" FORCE)
    set(LUAU_WERROR OFF CACHE BOOL "" FORCE)
    set(LUAU_STATIC_CRT OFF CACHE BOOL "" FORCE)
    set(LUAU_EXTERN_C OFF CACHE BOOL "" FORCE)
    set(LUAU_BUILD_SHARED OFF CACHE BOOL "" FORCE)
    set(_caliper_luau_exclude)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
        set(_caliper_luau_exclude EXCLUDE_FROM_ALL)
    endif()
    caliper_declare_archive(luau
        URL https://github.com/luau-lang/luau/archive/refs/tags/${CALIPER_LUAU_VERSION}.tar.gz
        URL_HASH SHA256=${CALIPER_LUAU_SHA256}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        ${_caliper_luau_exclude})
    FetchContent_MakeAvailable(luau)
    foreach(_caliper_luau_target
            Luau.Common
            Luau.Ast
            Luau.Bytecode
            Luau.Compiler
            Luau.Config
            Luau.Analysis
            Luau.VM)
        if(TARGET ${_caliper_luau_target})
            set_target_properties(${_caliper_luau_target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
            get_target_property(_caliper_luau_inc ${_caliper_luau_target} INTERFACE_INCLUDE_DIRECTORIES)
            if(_caliper_luau_inc)
                set_target_properties(${_caliper_luau_target} PROPERTIES
                    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_caliper_luau_inc}")
            endif()
            if(EMSCRIPTEN)
                target_compile_options(${_caliper_luau_target} PRIVATE -fwasm-exceptions)
            endif()
        endif()
    endforeach()
endfunction()

if(CALIPER_DEPENDENCIES_DECLARATIONS_ONLY)
    return()
endif()

message(STATUS "Configuring Caliper dependencies...")

# Two link lists come out of this file:
#   CALIPER_DEPENDENCY_LIBS — everything the caliper exe / gfx + export tests
#                             link (UI chrome widgets, DuckDB, ...).
#   CALIPER_CORE_LIBS       — ONLY what libcaliper's own sources + the Metal and
#                             Vulkan backends need (the Apple frameworks, GLFW
#                             and ImGui's GLFW backend). libcaliper
#                             PRIVATE-links this, so an
#                             embedder that links just libcaliper (embed_host,
#                             the Python extension) never pulls in the chrome
#                             widgets. DuckDB reaches
#                             it through caliper_host_lib; imgui/implot/implot3d/
#                             ImGuiFileDialog through caliper::ui_stack.
set(CALIPER_CORE_LIBS "")

# Set third-party root directory
set(THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")

# Check if submodules are initialized, and auto-initialize if needed
if(NOT EXISTS "${THIRD_PARTY_DIR}/glfw/CMakeLists.txt")
    message(STATUS
        "========================================\n"
        "Git submodules not initialized!\n"
        "Automatically initializing submodules...\n"
        "This will download ~2GB and may take 5-10 minutes.\n"
        "========================================"
    )
    execute_process(
        COMMAND git submodule update --init --recursive
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        RESULT_VARIABLE SUBMODULE_INIT_RESULT
        OUTPUT_VARIABLE SUBMODULE_INIT_OUTPUT
        ERROR_VARIABLE SUBMODULE_INIT_ERROR
    )

    # Always show output for debugging
    if(SUBMODULE_INIT_OUTPUT)
        message(STATUS "Git output: ${SUBMODULE_INIT_OUTPUT}")
    endif()
    if(SUBMODULE_INIT_ERROR)
        message(STATUS "Git stderr: ${SUBMODULE_INIT_ERROR}")
    endif()

    if(NOT SUBMODULE_INIT_RESULT EQUAL 0)
        message(FATAL_ERROR
            "Failed to initialize git submodules!\n"
            "Error: ${SUBMODULE_INIT_ERROR}\n"
            "Please manually run: git submodule update --init --recursive"
        )
    endif()

    # Verify submodules actually exist after init
    if(NOT EXISTS "${THIRD_PARTY_DIR}/glfw/CMakeLists.txt")
        message(FATAL_ERROR
            "Git submodule command succeeded but glfw is still missing!\n"
            "This likely means submodules are not properly registered.\n"
            "Please manually run:\n"
            "  git submodule sync\n"
            "  git submodule update --init --recursive"
        )
    endif()

    message(STATUS "✓ Submodules initialized successfully")
endif()

# ============================================================================
# Category 1: System Libraries (Find on system)
# ============================================================================

message(STATUS "Finding system libraries...")

# Platform-specific frameworks (macOS)
if(APPLE)
    message(STATUS "  ✓ Adding macOS frameworks")
    set(_caliper_apple_frameworks
        "-framework Cocoa"
        "-framework IOKit"
        "-framework CoreVideo"
    )
    list(APPEND CALIPER_DEPENDENCY_LIBS ${_caliper_apple_frameworks})
    list(APPEND CALIPER_CORE_LIBS ${_caliper_apple_frameworks})
endif()

# ============================================================================
# Category 2: Header-Only Libraries
# ============================================================================

# GLM (Mathematics library - can be used header-only)
message(STATUS "Configuring GLM (header-only mode)...")
set(GLM_INCLUDE_DIR "${THIRD_PARTY_DIR}/glm")
include_directories(SYSTEM ${GLM_INCLUDE_DIR})
message(STATUS "  ✓ GLM configured")

# ============================================================================
# Category 3: CMake-Based Libraries (build from submodules)
# ============================================================================

message(STATUS "Configuring CMake-based dependencies...")

# --- GLFW (Window management) ---
message(STATUS "  Configuring GLFW...")
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(${THIRD_PARTY_DIR}/glfw EXCLUDE_FROM_ALL)
list(APPEND CALIPER_DEPENDENCY_LIBS glfw)
list(APPEND CALIPER_CORE_LIBS glfw)
message(STATUS "    ✓ GLFW configured")

# --- Sternbild design tokens (theme values and house fonts) ---
message(STATUS "  Configuring Sternbild design tokens...")
caliper_fetch_sternbild_tokens()
message(STATUS "    ✓ Sternbild design tokens configured")

# --- FetchContent libraries (toml++, doctest, and nlohmann/json for builder) ---
message(STATUS "  Configuring toml++ and doctest...")
caliper_fetch_tomlplusplus()
caliper_fetch_doctest()
if(CALIPER_WITH_BUILDER)
    message(STATUS "  Configuring nlohmann/json (CALIPER_WITH_BUILDER=ON)...")
    caliper_fetch_nlohmann_json()
endif()

# --- ImGui (UI library) ---
message(STATUS "  Configuring ImGui...")
set(IMGUI_SRC_DIR "${THIRD_PARTY_DIR}/imgui")
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/cmake/wrappers/imgui EXCLUDE_FROM_ALL)
# imgui is the core library (part of caliper::ui_stack); imgui_backends holds the
# GLFW platform backend, which only the host links. The renderer backends
# (imgui_impl_metal, imgui_impl_vulkan) compile with the Metal and Vulkan backends.
list(APPEND CALIPER_DEPENDENCY_LIBS imgui imgui_backends)
list(APPEND CALIPER_CORE_LIBS imgui_backends)
message(STATUS "    ✓ ImGui configured")

# --- ImPlot (Plotting library) ---
message(STATUS "  Configuring ImPlot...")
set(IMPLOT_SRC_DIR "${THIRD_PARTY_DIR}/implot")
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/cmake/wrappers/implot EXCLUDE_FROM_ALL)
list(APPEND CALIPER_DEPENDENCY_LIBS implot)
message(STATUS "    ✓ ImPlot configured")

# --- ImPlot3D (3D Plotting library) ---
message(STATUS "  Configuring ImPlot3D...")
set(IMPLOT3D_SRC_DIR "${THIRD_PARTY_DIR}/implot3d")
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/cmake/wrappers/implot3d EXCLUDE_FROM_ALL)
list(APPEND CALIPER_DEPENDENCY_LIBS implot3d)
message(STATUS "    ✓ ImPlot3D configured")

# --- DuckDB (Embedded analytical database) ---
# Heavy dep. We disable the shell, unit tests, benchmarks, and python module so
# only the core static library gets built. First configure takes a few minutes;
# subsequent incremental builds are fine.
message(STATUS "  Configuring DuckDB...")
set(BUILD_UNITTESTS  OFF CACHE BOOL "" FORCE)
set(BUILD_SHELL      OFF CACHE BOOL "" FORCE)
set(BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(BUILD_PYTHON     OFF CACHE BOOL "" FORCE)
# DuckDB enables sanitizers by default in debug builds, which requires the
# UBSan/ASan runtime at final link. We don't want that for our shipping binary.
set(ENABLE_SANITIZER         OFF CACHE BOOL "" FORCE)
set(ENABLE_UBSAN             OFF CACHE BOOL "" FORCE)
set(ENABLE_THREAD_SANITIZER  OFF CACHE BOOL "" FORCE)
set(DUCKDB_EXPLICIT_VERSION "v1.5.6" CACHE STRING "" FORCE)
# Set explicit platform to avoid running duckdb_platform_binary which can create NUL files on Windows
if(WIN32)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(DUCKDB_EXPLICIT_PLATFORM "windows_amd64" CACHE STRING "" FORCE)
    else()
        set(DUCKDB_EXPLICIT_PLATFORM "windows_x86" CACHE STRING "" FORCE)
    endif()
endif()
# DuckDB links its parquet and core_functions extensions statically in every
# build (third_party/duckdb/extension/extension_config.cmake), and links more
# when they are named in BUILD_EXTENSIONS (extension_build_tools.cmake). The
# builder's loaders read JSON and JSONL files with the json extension, so a
# build with the builder names json there.
if(CALIPER_WITH_BUILDER)
    set(BUILD_EXTENSIONS json)
endif()
add_subdirectory(${THIRD_PARTY_DIR}/duckdb EXCLUDE_FROM_ALL)
# DuckDB's own CMakeLists hard-sets CMAKE_MSVC_RUNTIME_LIBRARY to the STATIC
# CRT for its whole subtree, which conflicts with our /MD policy (host +
# instrument DLLs must share one heap) and fails the final link with
# LNK2005 (msvcprtd vs duckdb_static). Re-apply our runtime choice to every
# target DuckDB created, recursively.
if(WIN32)
    function(caliper_force_msvc_runtime dir)
        get_property(_tgts DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
        foreach(_t ${_tgts})
            get_target_property(_type ${_t} TYPE)
            if(NOT _type STREQUAL "INTERFACE_LIBRARY")
                set_property(TARGET ${_t} PROPERTY
                    MSVC_RUNTIME_LIBRARY "${CMAKE_MSVC_RUNTIME_LIBRARY}")
            endif()
        endforeach()
        get_property(_subs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
        foreach(_s ${_subs})
            caliper_force_msvc_runtime("${_s}")
        endforeach()
    endfunction()
    caliper_force_msvc_runtime("${THIRD_PARTY_DIR}/duckdb")
endif()
# DuckDB doesn't set target_include_directories on duckdb_static — it relies
# on global include_directories() inside its own subdirectory. Re-attach the
# include path so our targets can `#include <duckdb.hpp>`.
target_include_directories(duckdb_static INTERFACE
    $<BUILD_INTERFACE:${THIRD_PARTY_DIR}/duckdb/src/include>
)
# Define DUCKDB_BUILD_LIBRARY to tell DuckDB headers we're linking statically
# This prevents __declspec(dllimport) decorations on Windows
target_compile_definitions(duckdb_static INTERFACE DUCKDB_BUILD_LIBRARY)
# DuckDB's extension/ subdirectory tries to append its loader objects to
# ALL_OBJECT_FILES *after* src/ has already created duckdb_static, so the
# extension-loader symbols (ExtensionHelper::LoadAllExtensions etc.) end up
# in a sibling target instead of inside duckdb_static. Link that sibling
# explicitly here. The generated loader names every statically linked
# extension and loads each one when a database opens, so every target that
# links it links all of them: CALIPER_DUCKDB_LIBS is that one list, used here,
# by caliper_host_lib and by the builder's caliper_builder_duckdb.
set(CALIPER_DUCKDB_LIBS
    duckdb_static
    duckdb_generated_extension_loader
    parquet_extension
    core_functions_extension
)
if(CALIPER_WITH_BUILDER)
    list(APPEND CALIPER_DUCKDB_LIBS json_extension)
endif()
# The loader and the extensions refer back to DuckDB. Keep the archives in
# one rescan group on Linux so their order on the link line cannot hide symbols.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.24"
   AND (CMAKE_CXX_LINK_GROUP_USING_RESCAN_SUPPORTED OR CMAKE_LINK_GROUP_USING_RESCAN_SUPPORTED))
    list(JOIN CALIPER_DUCKDB_LIBS "," _caliper_duckdb_archives)
    set(CALIPER_DUCKDB_LIBS "$<LINK_GROUP:RESCAN,${_caliper_duckdb_archives}>")
    unset(_caliper_duckdb_archives)
endif()
list(APPEND CALIPER_DEPENDENCY_LIBS ${CALIPER_DUCKDB_LIBS})
message(STATUS "    ✓ DuckDB configured (target: duckdb_static)")

# --- ImGuiColorTextEdit (Syntax-highlighted text editor widget) ---
message(STATUS "  Configuring ImGuiColorTextEdit...")
set(IMGUI_COLOR_TEXT_EDIT_SRC_DIR "${THIRD_PARTY_DIR}/ImGuiColorTextEdit")
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/cmake/wrappers/imgui-color-text-edit EXCLUDE_FROM_ALL)
list(APPEND CALIPER_DEPENDENCY_LIBS imgui-color-text-edit)
message(STATUS "    ✓ ImGuiColorTextEdit configured")

# --- ImTerm (Header-only ImGui terminal/console widget) ---
message(STATUS "  Configuring ImTerm...")
set(IMTERM_SRC_DIR "${THIRD_PARTY_DIR}/ImTerm")
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/cmake/wrappers/imterm EXCLUDE_FROM_ALL)
list(APPEND CALIPER_DEPENDENCY_LIBS imterm)
message(STATUS "    ✓ ImTerm configured")

# --- CUDA architectures on Windows ---
# torch's Caffe2 config enables the CUDA language on Windows with CUDA 13+ and
# needs CMAKE_CUDA_ARCHITECTURES defined at this (root) scope: its try_compile
# fails on an empty value. "native" targets the local GPU, which USE_CUDA implies.
if(WIN32 AND USE_CUDA AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13
   AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

# --- ImGuiFileDialog (File open/save dialog for ImGui) ---
message(STATUS "  Configuring ImGuiFileDialog...")
# Upstream ships a CMakeLists.txt that tries find_package(imgui) QUIET and skips
# linking when not found. We use our own imgui submodule target instead.
set(IGFD_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(${THIRD_PARTY_DIR}/ImGuiFileDialog EXCLUDE_FROM_ALL)
target_link_libraries(ImGuiFileDialog PUBLIC imgui)
set_target_properties(ImGuiFileDialog PROPERTIES POSITION_INDEPENDENT_CODE ON)
# Caliper's words for the dialog (src/host/ui/file_dialog_config.h) in place of
# the library's ImGuiFileDialogConfig.h; labels only, so the library's types and
# the UI-stack hash stay as they are.
target_include_directories(ImGuiFileDialog PUBLIC ${CMAKE_SOURCE_DIR}/src/host/ui)
target_compile_definitions(ImGuiFileDialog PUBLIC CUSTOM_IMGUIFILEDIALOG_CONFIG="file_dialog_config.h")
list(APPEND CALIPER_DEPENDENCY_LIBS ImGuiFileDialog)
message(STATUS "    ✓ ImGuiFileDialog configured")

# --- CURL + ZLIB (Windows only) ---
# On macOS these are system libraries; the instruments find them with plain
# find_package. Windows ships neither, so build them in-tree and let the
# instruments' `if(NOT TARGET ...)` guards pick these targets up instead.
# curl uses Schannel (Windows-native TLS) so no OpenSSL is involved.
if(WIN32)
    message(STATUS "  Configuring ZLIB + CURL (Windows in-tree)...")
    include(FetchContent)

    # zlib's ancient cmake_minimum_required needs this shim under CMake 4.x
    # (same trick tests/ uses for doctest).
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

    set(ZLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    caliper_declare_archive(zlib
        URL https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz
        URL_HASH SHA256=9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(zlib)
    # zlib's CMake predates usage requirements: attach include dirs (zconf.h is
    # generated into the build dir) and provide the standard imported name.
    target_include_directories(zlibstatic INTERFACE
        $<BUILD_INTERFACE:${zlib_SOURCE_DIR}>
        $<BUILD_INTERFACE:${zlib_BINARY_DIR}>)
    add_library(ZLIB::ZLIB ALIAS zlibstatic)

    set(BUILD_CURL_EXE OFF CACHE BOOL "" FORCE)
    set(BUILD_STATIC_LIBS ON CACHE BOOL "" FORCE)
    set(BUILD_LIBCURL_DOCS OFF CACHE BOOL "" FORCE)
    set(BUILD_MISC_DOCS OFF CACHE BOOL "" FORCE)
    set(ENABLE_CURL_MANUAL OFF CACHE BOOL "" FORCE)
    set(HTTP_ONLY ON CACHE BOOL "" FORCE)
    set(CURL_USE_SCHANNEL ON CACHE BOOL "" FORCE)
    set(CURL_USE_LIBPSL OFF CACHE BOOL "" FORCE)
    set(CURL_USE_LIBSSH2 OFF CACHE BOOL "" FORCE)
    set(CURL_ZLIB OFF CACHE STRING "" FORCE)
    set(CURL_BROTLI OFF CACHE BOOL "" FORCE)
    set(CURL_ZSTD OFF CACHE BOOL "" FORCE)
    set(USE_NGHTTP2 OFF CACHE BOOL "" FORCE)
    set(USE_LIBIDN2 OFF CACHE BOOL "" FORCE)
    set(CURL_DISABLE_INSTALL ON CACHE BOOL "" FORCE)
    caliper_declare_archive(curl
        URL https://github.com/curl/curl/releases/download/curl-8_11_1/curl-8.11.1.tar.gz
        URL_HASH SHA256=a889ac9dbba3644271bd9d1302b5c22a088893719b72be3487bc3d401e5c4e80
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(curl)

    unset(CMAKE_POLICY_VERSION_MINIMUM)
    message(STATUS "    ✓ ZLIB + CURL configured (static, Schannel TLS)")

    # --- Vulkan backend toolchain (Windows, Phase 4) ---
    # No Vulkan SDK required on the machine: headers + the volk loader come in
    # as FetchContent (the runtime vulkan-1.dll ships with the GPU driver),
    # and glslang builds from source to compile colormap.comp to a SPIR-V
    # header at build time. One consistent vulkan-sdk tag for all three.
    message(STATUS "  Configuring Vulkan headers + volk + glslang...")
    set(_VK_TAG "vulkan-sdk-1.3.290.0")
    caliper_declare_archive(vulkan-headers
        URL https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/${_VK_TAG}.tar.gz
        URL_HASH SHA256=5b186e1492d97c44102fe858fb9f222b55524a8b6da940a8795c9e326ae6d722
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    set(VOLK_STATIC_DEFINES VK_USE_PLATFORM_WIN32_KHR)   # win32 entry points
    caliper_declare_archive(volk
        URL https://github.com/zeux/volk/archive/refs/tags/${_VK_TAG}.tar.gz
        URL_HASH SHA256=bb6a6d616c0f2bbd5d180da982a6d92a0948581cec937de69f17883980c6ca06
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    set(ENABLE_OPT OFF CACHE BOOL "" FORCE)              # no SPIRV-Tools dep
    set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
    set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
    set(ENABLE_GLSLANG_BINARIES ON CACHE BOOL "" FORCE)  # the compiler exe
    set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
    set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    caliper_declare_archive(glslang
        URL https://github.com/KhronosGroup/glslang/archive/refs/tags/${_VK_TAG}.tar.gz
        URL_HASH SHA256=77eddfa8d6d4015a7257efa991246524ab189c7dabb86980bfef93d9599ab1bd
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    # volk at this tag locates headers via VULKAN_HEADERS_INSTALL_DIR (a path
    # it appends /include to), not the Vulkan::Headers target — populate the
    # headers first and point volk at their source dir.
    FetchContent_MakeAvailable(vulkan-headers)
    set(VULKAN_HEADERS_INSTALL_DIR "${vulkan-headers_SOURCE_DIR}" CACHE PATH "" FORCE)
    FetchContent_MakeAvailable(volk glslang)
    message(STATUS "    ✓ Vulkan toolchain configured (headers + volk + glslang)")
endif()

# ============================================================================
# Category 4: PyTorch (LibTorch, instrument-only)
# ============================================================================
# INSTRUMENT-ONLY. libcaliper / the caliper exe / embed_host never link libtorch:
# TORCH_LIBRARIES is consumed by examples/mnist and the
# torch-labelled tests, never appended to CALIPER_DEPENDENCY_LIBS. With
# CALIPER_WITH_TORCH=OFF the whole category is skipped (no download, no
# find_package(Torch)) and TORCH_LIBRARIES stays empty.
#
# Single version pin (checked against registry/versions.toml by scripts/registry.py).
set(PYTORCH_VERSION "2.5.1")

# Cache variables for LibTorch resolution (each also reads its environment
# variable when the CMake cache entry is empty).
set(CALIPER_TORCH_DIR "$ENV{CALIPER_TORCH_DIR}" CACHE PATH
    "Pre-installed LibTorch root or CMake prefix (skips shared-cache download)")
set(CALIPER_LIBTORCH_CACHE_DIR "$ENV{CALIPER_LIBTORCH_CACHE_DIR}" CACHE PATH
    "Shared LibTorch cache root (default: ~/.cache/caliper/libtorch)")

function(_caliper_fetch_libtorch_to_cache cache_root cache_key dest_dir url expected_sha256 platform_label)
    set(_sentinel "${dest_dir}/share/cmake/Torch/TorchConfig.cmake")
    if(EXISTS "${_sentinel}")
        message(STATUS "  ✓ LibTorch cached (${platform_label}): ${dest_dir}")
        return()
    endif()

    file(MAKE_DIRECTORY "${cache_root}")

    # Lock the cache root so parallel configures across worktrees share one
    # download instead of colliding.
    file(LOCK "${cache_root}" DIRECTORY GUARD FUNCTION RESULT_VARIABLE _lock_rc)
    if(NOT _lock_rc EQUAL 0)
        message(FATAL_ERROR
            "Failed to lock LibTorch cache directory ${cache_root}: ${_lock_rc}")
    endif()

    # Re-check under the lock in case a sibling configure finished first.
    if(EXISTS "${_sentinel}")
        message(STATUS "  ✓ LibTorch cached (${platform_label}): ${dest_dir}")
        return()
    endif()

    string(RANDOM LENGTH 8 _rand)
    set(_staging_dir "${cache_root}/.tmp-${cache_key}-${_rand}")
    set(_archive_path "${_staging_dir}/libtorch.zip")
    file(MAKE_DIRECTORY "${_staging_dir}")

    message(STATUS "  Downloading LibTorch ${PYTORCH_VERSION} (${platform_label}) into ${cache_root}...")
    set(_dl_args SHOW_PROGRESS STATUS _dl_status)
    if(NOT "${expected_sha256}" STREQUAL "")
        list(APPEND _dl_args EXPECTED_HASH "SHA256=${expected_sha256}")
    else()
        message(STATUS "  Note: no SHA-256 pin recorded yet for ${cache_key} (see cmake/Dependencies.cmake)")
    endif()

    file(DOWNLOAD "${url}" "${_archive_path}" ${_dl_args})
    list(GET _dl_status 0 _dl_err)
    if(_dl_err)
        list(GET _dl_status 1 _dl_msg)
        file(REMOVE_RECURSE "${_staging_dir}")
        message(FATAL_ERROR
            "Failed to download LibTorch from ${url}: ${_dl_msg}\n"
            "To use a pre-installed LibTorch instead, set CALIPER_TORCH_DIR.")
    endif()

    message(STATUS "  Extracting LibTorch into temporary staging folder...")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E tar xf "${_archive_path}"
        WORKING_DIRECTORY "${_staging_dir}"
        RESULT_VARIABLE _extract_rc
    )
    if(NOT _extract_rc EQUAL 0)
        file(REMOVE_RECURSE "${_staging_dir}")
        message(FATAL_ERROR
            "Failed to extract LibTorch archive ${_archive_path} (exit ${_extract_rc})")
    endif()

    set(_extracted_root "${_staging_dir}/libtorch")
    if(NOT EXISTS "${_extracted_root}/share/cmake/Torch/TorchConfig.cmake")
        file(REMOVE_RECURSE "${_staging_dir}")
        message(FATAL_ERROR
            "Extracted LibTorch archive does not contain libtorch/share/cmake/Torch/TorchConfig.cmake")
    endif()

    # Replace any partial directory left by an interrupted earlier extract.
    if(EXISTS "${dest_dir}")
        file(REMOVE_RECURSE "${dest_dir}")
    endif()

    file(RENAME "${_extracted_root}" "${dest_dir}")
    file(REMOVE_RECURSE "${_staging_dir}")
    message(STATUS "  ✓ LibTorch cached (${platform_label}): ${dest_dir}")
endfunction()

if(NOT CALIPER_WITH_TORCH)
    message(STATUS "Skipping PyTorch (libtorch): CALIPER_WITH_TORCH=OFF (torch-free libcaliper)")
    set(TORCH_LIBRARIES "")
else()

message(STATUS "Configuring PyTorch (libtorch ${PYTORCH_VERSION})...")

# Resolve order:
#   1. CALIPER_TORCH_DIR (CMake cache variable or environment variable): use
#      that prefix directly and never download.
#   2. Shared cache at ~/.cache/caliper/libtorch/<version>-<platform>-<flavor>
#      (root overridable via CALIPER_LIBTORCH_CACHE_DIR).
#   3. Linux aarch64: no prebuilt zip exists; stop with pip-wheel instructions.

set(_CALIPER_TORCH_OVERRIDE "${CALIPER_TORCH_DIR}")
if("${_CALIPER_TORCH_OVERRIDE}" STREQUAL "" AND NOT "$ENV{CALIPER_TORCH_DIR}" STREQUAL "")
    set(_CALIPER_TORCH_OVERRIDE "$ENV{CALIPER_TORCH_DIR}")
endif()

if(NOT "${_CALIPER_TORCH_OVERRIDE}" STREQUAL "")
    file(TO_CMAKE_PATH "${_CALIPER_TORCH_OVERRIDE}" _CALIPER_TORCH_OVERRIDE)
    get_filename_component(_CALIPER_TORCH_OVERRIDE "${_CALIPER_TORCH_OVERRIDE}" ABSOLUTE)
    if(EXISTS "${_CALIPER_TORCH_OVERRIDE}/share/cmake/Torch/TorchConfig.cmake"
       OR EXISTS "${_CALIPER_TORCH_OVERRIDE}/Torch/TorchConfig.cmake"
       OR EXISTS "${_CALIPER_TORCH_OVERRIDE}/lib/cmake/Torch/TorchConfig.cmake"
       OR EXISTS "${_CALIPER_TORCH_OVERRIDE}/TorchConfig.cmake")
        set(_TORCH_FIND_PREFIX "${_CALIPER_TORCH_OVERRIDE}")
    else()
        message(FATAL_ERROR
            "CALIPER_TORCH_DIR is set to \"${_CALIPER_TORCH_OVERRIDE}\", but "
            "TorchConfig.cmake was not found under it (checked "
            "share/cmake/Torch/TorchConfig.cmake, Torch/TorchConfig.cmake, "
            "lib/cmake/Torch/TorchConfig.cmake, and TorchConfig.cmake). "
            "Caliper never downloads LibTorch when CALIPER_TORCH_DIR is set.")
    endif()
    message(STATUS "  Using LibTorch from CALIPER_TORCH_DIR: ${_CALIPER_TORCH_OVERRIDE}")
else()
    # ── Auto-select CUDA variant from detected toolkit version ──
    # PyTorch publishes pre-built binaries for a fixed set of CUDA versions.
    # Pick the highest variant whose CUDA version <= the installed toolkit.
    # CUDA is forward-compatible within a major version, so cu121 works on 12.8.
    if(USE_CUDA)
        set(_CUDA_VER "${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}")

        # Available variants for PyTorch ${PYTORCH_VERSION} (highest first). Plain
        # if/elseif — the previous pair-list foreach flattened its "ver;tag"
        # entries into single tokens, so list(GET _entry 1 ...) errored whenever
        # CUDA was found.
        if(NOT _CUDA_VER VERSION_LESS 12.4)
            set(PYTORCH_VARIANT "cu124")
        elseif(NOT _CUDA_VER VERSION_LESS 12.1)
            set(PYTORCH_VARIANT "cu121")
        elseif(NOT _CUDA_VER VERSION_LESS 11.8)
            set(PYTORCH_VARIANT "cu118")
        else()
            set(PYTORCH_VARIANT "")
        endif()

        if(PYTORCH_VARIANT STREQUAL "")
            message(WARNING "CUDA ${_CUDA_VER} is too old for any PyTorch ${PYTORCH_VERSION} CUDA build — falling back to CPU")
            set(PYTORCH_VARIANT "cpu")
            set(USE_CUDA OFF)
        endif()
    else()
        set(PYTORCH_VARIANT "cpu")
    endif()

    # Resolve shared cache root.
    set(_TORCH_CACHE_ROOT "${CALIPER_LIBTORCH_CACHE_DIR}")
    if("${_TORCH_CACHE_ROOT}" STREQUAL "" AND NOT "$ENV{CALIPER_LIBTORCH_CACHE_DIR}" STREQUAL "")
        set(_TORCH_CACHE_ROOT "$ENV{CALIPER_LIBTORCH_CACHE_DIR}")
    endif()
    if("${_TORCH_CACHE_ROOT}" STREQUAL "")
        set(_caliper_home "")
        if(WIN32)
            if(NOT "$ENV{USERPROFILE}" STREQUAL "")
                file(TO_CMAKE_PATH "$ENV{USERPROFILE}" _caliper_home)
            elseif(NOT "$ENV{HOME}" STREQUAL "")
                file(TO_CMAKE_PATH "$ENV{HOME}" _caliper_home)
            endif()
        else()
            if(NOT "$ENV{HOME}" STREQUAL "")
                file(TO_CMAKE_PATH "$ENV{HOME}" _caliper_home)
            endif()
        endif()
        if("${_caliper_home}" STREQUAL "")
            message(FATAL_ERROR
                "Cannot resolve home directory for default LibTorch cache (~/.cache/caliper/libtorch). "
                "Set CALIPER_LIBTORCH_CACHE_DIR or CALIPER_TORCH_DIR.")
        endif()
        set(_TORCH_CACHE_ROOT "${_caliper_home}/.cache/caliper/libtorch")
    else()
        file(TO_CMAKE_PATH "${_TORCH_CACHE_ROOT}" _TORCH_CACHE_ROOT)
        get_filename_component(_TORCH_CACHE_ROOT "${_TORCH_CACHE_ROOT}" ABSOLUTE)
    endif()

    # Select platform archive, cache key, and SHA-256 pin.
    # PyTorch does not publish official SHA-256 checksum manifests for LibTorch
    # zips on download.pytorch.org or in the v2.5.1 GitHub release. Pinned hashes
    # below were computed directly from the official download.pytorch.org URLs.
    set(_PYTORCH_SHA256 "")
    if(WIN32)
        if(USE_CUDA)
            set(PYTORCH_VARIANT_NAME "CUDA (${PYTORCH_VARIANT})")
        else()
            set(PYTORCH_VARIANT_NAME "CPU-only")
        endif()

        # Debug and Release libtorch are separate zips (debug torch is 10-50x
        # slower at runtime and uses the debug CRT). Keep distinct cache entries
        # (...-debug and ...-release) so Debug and Release builds coexist.
        if(CMAKE_BUILD_TYPE MATCHES "Debug")
            set(PYTORCH_URL "https://download.pytorch.org/libtorch/${PYTORCH_VARIANT}/libtorch-win-shared-with-deps-debug-${PYTORCH_VERSION}%2B${PYTORCH_VARIANT}.zip")
            set(PYTORCH_BUILD_TYPE "Debug")
            # TODO: pin SHA-256 for Windows Debug archives (CPU zip is 865 MB;
            # CUDA Debug zips are >2.5 GB each and PyTorch publishes no manifest).
        else()
            set(PYTORCH_URL "https://download.pytorch.org/libtorch/${PYTORCH_VARIANT}/libtorch-win-shared-with-deps-${PYTORCH_VERSION}%2B${PYTORCH_VARIANT}.zip")
            set(PYTORCH_BUILD_TYPE "Release")
            if(PYTORCH_VARIANT STREQUAL "cpu")
                # Computed 2026-11-29 from
                # https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-2.5.1%2Bcpu.zip
                set(_PYTORCH_SHA256 "176f3c501e50694cec2f23ca512ca36c0c268f523e90d91c8fca57bed56a6a65")
            endif()
            # TODO: pin SHA-256 for Windows Release CUDA archives (cu118/cu121/cu124
            # are 2.4-2.6 GB each and PyTorch publishes no manifest).
        endif()

        string(TOLOWER "${PYTORCH_BUILD_TYPE}" _TORCH_BUILD_FLAVOR)
        set(_TORCH_CACHE_KEY "${PYTORCH_VERSION}-win-x64-${PYTORCH_VARIANT}-${_TORCH_BUILD_FLAVOR}")
        set(PYTORCH_PLATFORM "Windows ${PYTORCH_BUILD_TYPE} (${PYTORCH_VARIANT_NAME})")
    elseif(APPLE)
        # macOS ARM64 (MPS support included)
        set(PYTORCH_URL "https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-${PYTORCH_VERSION}.zip")
        # Computed 2026-11-29 from
        # https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.5.1.zip
        set(_PYTORCH_SHA256 "0822824c1df267159a649ad4701518217c60b8f75de056a26ab43958d8ab1622")
        set(_TORCH_CACHE_KEY "${PYTORCH_VERSION}-macos-arm64-${PYTORCH_VARIANT}")
        set(PYTORCH_PLATFORM "macOS ARM64")
    else()
        string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _caliper_linux_arch)
        if(_caliper_linux_arch MATCHES "^(aarch64|arm64)$")
            message(FATAL_ERROR
                "PyTorch ${PYTORCH_VERSION} publishes no prebuilt LibTorch zip for Linux aarch64.\n"
                "Install a PyTorch wheel for your device and pass its CMake prefix through CALIPER_TORCH_DIR:\n"
                "  On DGX Spark, use torch==2.15.0 from https://download.pytorch.org/whl/cu132.\n"
                "  cmake ... -DCALIPER_TORCH_DIR=\"$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')\"\n"
                "You can also set CALIPER_TORCH_DIR in your environment to a conda or source-built LibTorch ${PYTORCH_VERSION} prefix, "
                "or pass -DCALIPER_WITH_TORCH=OFF to build without LibTorch.")
        endif()

        if(USE_CUDA)
            set(PYTORCH_URL "https://download.pytorch.org/libtorch/${PYTORCH_VARIANT}/libtorch-cxx11-abi-shared-with-deps-${PYTORCH_VERSION}%2B${PYTORCH_VARIANT}.zip")
            set(PYTORCH_PLATFORM "Linux CUDA (${PYTORCH_VARIANT})")
            # TODO: pin SHA-256 for Linux CUDA archives (cu118/cu121/cu124 are
            # 2.5-2.6 GB each and PyTorch publishes no manifest).
        else()
            set(PYTORCH_URL "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-${PYTORCH_VERSION}%2Bcpu.zip")
            set(PYTORCH_PLATFORM "Linux CPU")
            # Computed 2026-11-29 from
            # https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.5.1%2Bcpu.zip
            set(_PYTORCH_SHA256 "618ca54eef82a1dca46ff1993d5807d9c0deb0bae147da4974166a147cb562fa")
        endif()
        set(_TORCH_CACHE_KEY "${PYTORCH_VERSION}-linux-x86_64-${PYTORCH_VARIANT}")
    endif()

    set(LIBTORCH_DIR "${_TORCH_CACHE_ROOT}/${_TORCH_CACHE_KEY}")
    _caliper_fetch_libtorch_to_cache(
        "${_TORCH_CACHE_ROOT}"
        "${_TORCH_CACHE_KEY}"
        "${LIBTORCH_DIR}"
        "${PYTORCH_URL}"
        "${_PYTORCH_SHA256}"
        "${PYTORCH_PLATFORM}"
    )
    set(_TORCH_FIND_PREFIX "${LIBTORCH_DIR}")
endif()

list(PREPEND CMAKE_PREFIX_PATH "${_TORCH_FIND_PREFIX}")

# Workaround for missing CUDA::nvToolsExt in CUDA 12+
if(WIN32 AND USE_CUDA AND NOT TARGET CUDA::nvToolsExt)
    add_library(CUDA::nvToolsExt INTERFACE IMPORTED)
endif()

find_package(Torch REQUIRED PATHS "${_TORCH_FIND_PREFIX}" NO_DEFAULT_PATH)
get_filename_component(LIBTORCH_DIR "${Torch_DIR}/../../.." ABSOLUTE)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

if(WIN32)
    # torch headers pull in windows.h; without NOMINMAX its min/max macros
    # break tensor.max() / std::max in every consumer. Attach to the imported
    # target so all torch-linking instruments inherit it.
    set_property(TARGET torch APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS NOMINMAX)
endif()

# TORCH_LIBRARIES is deliberately NOT appended to CALIPER_DEPENDENCY_LIBS:
# only instruments / torch tests link it (torch-free libcaliper).

message(STATUS "  ✓ PyTorch ${Torch_VERSION} configured via find_package(Torch) (${LIBTORCH_DIR})")

endif()  # CALIPER_WITH_TORCH

# ============================================================================
# Export dependency list
# ============================================================================

# CALIPER_DEPENDENCY_LIBS is already in the correct scope
# (include() doesn't create a new scope, so no PARENT_SCOPE needed)

message(STATUS "")
message(STATUS "Dependencies configured successfully:")
message(STATUS "  Total libraries to link: ${CALIPER_DEPENDENCY_LIBS}")
message(STATUS "  libcaliper core libs:    ${CALIPER_CORE_LIBS}")
message(STATUS "")
