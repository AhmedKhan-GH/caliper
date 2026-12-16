# Caliper Py native extensions. macOS also builds the extensions for Metal.
#
# Built by scikit-build-core from the repo root with CALIPER_WITH_TORCH=OFF, so
# libcaliper (core + Metal renderer) carries no libtorch and lives next to
# Python's own torch in one process. Only the "python" install component goes
# into the wheel.
find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)

# A wheel ships the browser's WebAssembly views only when they are in
# caliper/_web/ before it is built; this warns without them, or fails in CI.
if(SKBUILD)
    include(${CMAKE_CURRENT_SOURCE_DIR}/check_web_views.cmake)
endif()

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

if(APPLE)
    nanobind_add_module(_native NB_STATIC src/_native.mm)

    target_include_directories(_native PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    # Escape hatch while the embed v1.2 views are header-only in a tree: OFF builds
    # the module without them (HAVE_VIEWS=False) even when embed.h declares them.
    option(CALIPER_PY_VIEWS "Bind the embed v1.2 view API when embed.h declares it" ON)
    if(NOT CALIPER_PY_VIEWS)
        target_compile_definitions(_native PRIVATE CALIPER_PY_DISABLE_VIEWS=1)
    endif()
    target_compile_options(_native PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    set_target_properties(_native PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
        OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)

    target_link_libraries(_native PRIVATE
        libcaliper
        caliper::sdk
        glfw
        "-framework Cocoa"
        "-framework QuartzCore"
        "-framework Metal"
        "-framework IOKit")

    # Export ONLY the module init. libcaliper's static deps (DuckDB, ImGui, GLFW, ...)
    # are built with default visibility; left exported, dyld would coalesce their
    # weak C++ symbols with another extension's copy (e.g. the duckdb wheel) in the
    # same process.
    target_link_options(_native PRIVATE "LINKER:-exported_symbol,_PyInit__native")

    install(TARGETS _native LIBRARY DESTINATION caliper COMPONENT python)
endif()

# caliper._live — POSIX client with a Metal device bridge on macOS.
if(APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    nanobind_add_module(_live NB_STATIC src/_live.cpp)
    set_target_properties(_live PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    if(APPLE)
        target_sources(_live PRIVATE src/_live.mm)
        target_compile_options(_live PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
        set_target_properties(_live PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
        target_link_libraries(_live PRIVATE libcaliper caliper::sdk "-framework Metal" "-framework Foundation")
        target_link_options(_live PRIVATE "LINKER:-exported_symbol,_PyInit__live")
    else()
        target_link_libraries(_live PRIVATE caliper_live_posix ${CMAKE_DL_LIBS})
        set(live_exports "${CMAKE_CURRENT_BINARY_DIR}/live.exports")
        file(GENERATE OUTPUT "${live_exports}" CONTENT "{ global: PyInit__live; local: *; };\n")
        target_link_options(_live PRIVATE "LINKER:--version-script=${live_exports}")
        set_property(TARGET _live APPEND PROPERTY LINK_DEPENDS "${live_exports}")
    endif()
    install(TARGETS _live LIBRARY DESTINATION caliper COMPONENT python)
endif()

# The first GPU program loads the headless producer. Both bindings use the
# same runtime, WGSL compiler and sandbox without linking libcaliper.
if(APPLE AND TARGET caliper_producer)
    if(SKBUILD AND NOT (TARGET caliper::wgsl AND TARGET caliper_builder_programs))
        message(FATAL_ERROR "The package build of caliper._producer needs the runtime WGSL compiler "
            "(caliper::wgsl) and the sandbox (caliper_builder_programs). pyproject.toml gives them with "
            "CALIPER_WGSL_FROM_SOURCE=ON, which needs Rust, and CALIPER_WITH_BUILDER=ON.")
    endif()
    nanobind_add_module(_producer NB_STATIC src/_producer.mm)
    target_compile_options(_producer PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    set_target_properties(_producer PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    target_link_libraries(_producer PRIVATE caliper_producer "-framework Metal" "-framework Foundation")
    target_link_options(_producer PRIVATE "LINKER:-exported_symbol,_PyInit__producer")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(TARGET caliper_cuda_storage AND TARGET caliper::wgsl AND TARGET caliper_builder_programs)
        nanobind_add_module(_producer NB_STATIC src/_producer.cpp)
        target_link_libraries(_producer PRIVATE caliper_producer volk::volk)
        set(producer_exports "${CMAKE_CURRENT_BINARY_DIR}/producer.exports")
        file(GENERATE OUTPUT "${producer_exports}" CONTENT "{ global: PyInit__producer; local: *; };\n")
        target_link_options(_producer PRIVATE "LINKER:--version-script=${producer_exports}")
        set_property(TARGET _producer APPEND PROPERTY LINK_DEPENDS "${producer_exports}")
    elseif(SKBUILD)
        message(FATAL_ERROR "The Linux wheel needs Vulkan, the runtime WGSL compiler and the program sandbox. "
            "Enable CALIPER_WITH_VULKAN, CALIPER_WGSL_FROM_SOURCE and CALIPER_WITH_BUILDER.")
    endif()
endif()
if(TARGET _producer)
    target_include_directories(_producer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/src)
    set_target_properties(_producer PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    install(TARGETS _producer LIBRARY DESTINATION caliper COMPONENT python)
endif()

# caliper._netio — the native sender of caliper.serve() (python/src/_netio.cpp):
# sockets, the protocol's upgrade checks, encoding and sending on a thread that
# never takes the GIL. It links only caliper_net (src/host/net), no libcaliper;
# python/netio/CMakeLists.txt builds the same module on its own.
nanobind_add_module(_netio NB_STATIC src/_netio.cpp)
target_link_libraries(_netio PRIVATE caliper_net)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_DL_LIBS)
    target_link_libraries(_netio PRIVATE ${CMAKE_DL_LIBS})
endif()
set_target_properties(_netio PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(APPLE)
    target_link_options(_netio PRIVATE "LINKER:-exported_symbol,_PyInit__netio")
endif()
install(TARGETS _netio LIBRARY DESTINATION caliper COMPONENT python)

# Install the viewer as caliper/bin/caliper-viewer when available.
if(TARGET caliper-viewer)
    install(TARGETS caliper-viewer RUNTIME DESTINATION caliper/bin COMPONENT python)
elseif(SKBUILD AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(CALIPER_VIEWER_EXECUTABLE "" CACHE FILEPATH "Path to the native Linux caliper-viewer executable for the wheel")
    if(CALIPER_VIEWER_EXECUTABLE)
        install(PROGRAMS "${CALIPER_VIEWER_EXECUTABLE}"
            DESTINATION caliper/bin RENAME caliper-viewer COMPONENT python)
    endif()
endif()

# The widget agent sidecar (caliper[agent]) ships the command table and widget scope
# definitions beside caliper/agent/cli.py so installed wheels need no source checkout.
install(FILES
    ${CMAKE_SOURCE_DIR}/src/builder/commands/command_table.json
    ${CMAKE_SOURCE_DIR}/src/builder/commands/widget_scopes.json
    DESTINATION caliper/agent COMPONENT python)
