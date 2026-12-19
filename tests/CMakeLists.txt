# Reference suites also keep their refusal and format checks in the merge lane.
function(caliper_match_behavior name)
    add_test(NAME ${name}_behavior COMMAND ${name}_tests --test-suite=behavior)
    foreach(prop LABELS ENVIRONMENT SKIP_RETURN_CODE RESOURCE_LOCK TIMEOUT)
        get_test_property(${name} ${prop} value)
        if(NOT value STREQUAL "NOTFOUND")
            if(prop STREQUAL "LABELS")
                list(REMOVE_ITEM value nightly)
            endif()
            set_tests_properties(${name}_behavior PROPERTIES ${prop} "${value}")
        endif()
    endforeach()
endfunction()

# A mixed binary keeps its behavior cases in the merge lane.
# Its nightly entry runs only cases marked with doctest::test_suite("nightly").
function(caliper_nightly_cases name)
    add_test(NAME ${name}_nightly COMMAND ${name} --test-suite=nightly)
    foreach(prop LABELS ENVIRONMENT SKIP_RETURN_CODE RESOURCE_LOCK RUN_SERIAL TIMEOUT)
        get_test_property(${name} ${prop} value)
        if(NOT value STREQUAL "NOTFOUND")
            set_tests_properties(${name}_nightly PROPERTIES ${prop} "${value}")
        endif()
    endforeach()
    set_property(TEST ${name}_nightly APPEND PROPERTY LABELS nightly)
endfunction()

# doctest is declared and fetched in cmake/Dependencies.cmake.
caliper_fetch_doctest()

# The app-data guard's marker (src/app_paths.h, THE GUARD): every test binary
# that can open the stores links it, so a run without CALIPER_DATA_DIR, from a
# shell or an IDE, stops instead of using your own app-data folder. An object
# library, so its static initializer is always linked in.
add_library(caliper_test_run_marker OBJECT test_run_marker.cpp)
target_link_libraries(caliper_test_run_marker PRIVATE caliper_app_paths)

# Windows has no rpath: a test binary that links libtorch (or dlopens a torch
# instrument) finds c10.dll / torch_cpu.dll only beside itself or on PATH. Without
# them it dies 0xc0000135 before main, and on a desktop session (a CI runner
# included) the loader's "DLL was not found" dialog holds the process open.
# One copy into the tests' output dir serves every torch-linked
# test binary (and the torch instruments caliper_tests and caliper_embed_tests load),
# mirroring the caliper exe's "Copying PyTorch DLLs" step in the root CMakeLists.
if(CALIPER_WITH_TORCH AND MSVC)
    file(GLOB _caliper_test_torch_dlls "${LIBTORCH_DIR}/lib/*.dll")
    set(_caliper_test_torch_dlls_stamp "${CMAKE_CURRENT_BINARY_DIR}/torch_dlls.stamp")
    add_custom_command(OUTPUT "${_caliper_test_torch_dlls_stamp}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${_caliper_test_torch_dlls} "${CMAKE_CURRENT_BINARY_DIR}"
        COMMAND ${CMAKE_COMMAND} -E touch "${_caliper_test_torch_dlls_stamp}"
        DEPENDS ${_caliper_test_torch_dlls}
        COMMENT "Copying PyTorch DLLs next to the test executables")
    add_custom_target(caliper_test_torch_dlls DEPENDS "${_caliper_test_torch_dlls_stamp}")
endif()
# Each test target that links libtorch or dlopens a torch instrument calls this,
# so the DLLs land before it runs.
function(caliper_test_needs_torch_dlls target)
    if(TARGET caliper_test_torch_dlls)
        add_dependencies(${target} caliper_test_torch_dlls)
    endif()
endfunction()

add_executable(caliper_tests
    test_main.cpp
    test_abi.cpp
    abi_c_check.c
    test_manifest.cpp
    test_negotiation.cpp
    test_crash_guard.cpp
    test_watchdog.cpp
    test_progress_watchdog.cpp
    test_sugar.cpp
    test_jobs.cpp
    test_device.cpp
    test_sugar_services.cpp
    test_metrics_store.cpp
    test_feed_store.cpp
    test_feed_provider.cpp
    test_artifact_store.cpp
    test_data_store.cpp
    test_tensor_bridge.cpp
    test_alloc_registry.cpp
    test_obj.cpp
    test_machine_budget.cpp
)
# On Windows the host build provides ZLIB::ZLIB in-tree (Dependencies.cmake).
if(NOT TARGET ZLIB::ZLIB)
    find_package(ZLIB REQUIRED)
endif()
target_link_libraries(caliper_tests PRIVATE doctest::doctest caliper::sdk caliper_host_lib
    caliper_tensor_bridge caliper::sdk_testing caliper::ui_stack ZLIB::ZLIB caliper_test_run_marker)
# Wire protocol v3 networking (src/host/net): the codec against the golden
# frames in tests/fixtures/wire_v3, everywhere; the WebSocket layer against its
# own server on 127.0.0.1 and the hub (src/host/net/hub.h) in-process with fake
# producers and viewers, not on Windows yet (caliper_net_tests below).
target_sources(caliper_tests PRIVATE test_net_wire.cpp)
target_sources(caliper_tests PRIVATE test_net_wire_32.cpp)
target_sources(caliper_tests PRIVATE test_audio_wire.cpp)
if(NOT WIN32)
    target_sources(caliper_tests PRIVATE test_net_ws.cpp test_net_hub.cpp)
    target_sources(caliper_tests PRIVATE test_net_hub_32.cpp)   # the scenes of the 3.2 draft
endif()
target_link_libraries(caliper_tests PRIVATE caliper_net)
if(TARGET caliper_live_posix)
    target_link_libraries(caliper_tests PRIVATE caliper_live_posix)
    target_compile_definitions(caliper_tests PRIVATE CALIPER_TESTS_HAVE_LIVE_POSIX=1)
endif()
set_target_properties(caliper_tests PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)

# The graphics layer's core on its recording backend, with no GPU (src/host/gfx).
target_sources(caliper_tests PRIVATE test_gfx_layer.cpp)
target_link_libraries(caliper_tests PRIVATE caliper_gfx)
# The colormap by keys on the CPU (src/host/gfx/colormap_keys.h) on the boundary sets of
# tests/shaders/colormap_cases.h, against the reference compiled into this binary.
target_sources(caliper_tests PRIVATE test_colormap_keys.cpp)
target_sources(caliper_tests PRIVATE test_loader.cpp
    ${CMAKE_SOURCE_DIR}/src/host/instrument_process/launch.cpp)
# UI recovery after an instrument fault (src/host/ui/ui_recovery.h, header-only):
# headless ImGui/ImPlot/ImPlot3D contexts handed to the throwing fixture.
target_sources(caliper_tests PRIVATE test_ui_recovery.cpp)
# Docking by role on the instrument page (src/host/ui/dock_layout.h, header-only)
# on a headless ImGui context.
target_sources(caliper_tests PRIVATE test_dock_layout.cpp)
# The work area a page's bars leave, and when the jobs tray takes its strip
# (src/host/ui/work_area.h, header-only), on a headless ImGui context.
target_sources(caliper_tests PRIVATE test_work_area.cpp)
# The instrument search order, copies of one id, and the command line
# (src/host/host_cli.h); the acceptance check for instruments built outside the
# core runs only when CALIPER_TEST_INSTRUMENT_DIR is set.
target_sources(caliper_tests PRIVATE test_instrument_search.cpp test_instrument_acceptance.cpp)
# Blueprint-based instruments in the loader (src/host/instrument_loader.h): the search, the
# listing checks, the full validation with the blueprint library, and launch.
target_sources(caliper_tests PRIVATE test_blueprint_instrument.cpp)
# The command line's subcommands (src/host/host_cli.h) on temporary folders,
# with caliper build's own source and the header's out-of-line part, which the
# executable compiles too.
target_sources(caliper_tests PRIVATE test_cli.cpp test_cli_setup.cpp test_cli_demo.cpp
    ${CMAKE_SOURCE_DIR}/src/host/cli_build.cpp
    ${CMAKE_SOURCE_DIR}/src/host/host_cli.cpp)
target_link_libraries(caliper_tests PRIVATE caliper_new_template caliper_cli_setup)
# Caliper API v0 (src/host/api/api_server.h): the routes, the token, the Host
# and Origin refusals and the limits, with the server in this process; the
# ctest entry caliper_cli_api runs the same binary against `caliper shot --api`.
# Not on Windows yet (caliper_net_tests below).
if(NOT WIN32)
    target_sources(caliper_tests PRIVATE test_api.cpp)
    target_link_libraries(caliper_tests PRIVATE caliper_api)
    target_include_directories(caliper_tests PRIVATE ${CMAKE_SOURCE_DIR}/third_party/stb)
endif()
# Caliper API's command endpoints over a real builder session
# (src/host/api/session_gateway.h): the server in this process with a session
# over a temporary workspace and a fake frame thread, driven over HTTP, and the
# built caliper-mcp as a child against it. caliper_api_session and the builder
# targets are defined after this folder (CMakeLists.txt, CALIPER_WITH_BUILDER).
if(CALIPER_WITH_BUILDER AND NOT WIN32)
    add_executable(caliper_api_commands_tests test_main.cpp test_api_commands.cpp test_snapshot_encoder.cpp)
    target_link_libraries(caliper_api_commands_tests PRIVATE doctest::doctest caliper_api_session
        caliper_builder_acp caliper_builder_duckdb caliper_test_run_marker)
    target_include_directories(caliper_api_commands_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/builder/mcp/tests)
    set_target_properties(caliper_api_commands_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_dependencies(caliper_api_commands_tests caliper-mcp)
    target_compile_definitions(caliper_api_commands_tests PRIVATE CALIPER_MCP_EXE="$<TARGET_FILE:caliper-mcp>")
    add_test(NAME caliper_api_commands COMMAND caliper_api_commands_tests)
    set_tests_properties(caliper_api_commands PROPERTIES TIMEOUT 0 RUN_SERIAL TRUE ENVIRONMENT
        "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_api_commands")
endif()
# The manifest parser and the loader compiled as a build without
# CALIPER_WITH_BUILDER compiles them, without CALIPER_HOST_BLUEPRINT_RUNTIME and
# with no builder library, so that the path that lists every kind = "blueprint"
# instrument as refused runs in every build without a second full build.
add_executable(caliper_loader_noblueprint_tests test_main.cpp test_blueprint_instrument_noblueprint.cpp
    ${CMAKE_SOURCE_DIR}/src/host/instrument_manifest.cpp
    ${CMAKE_SOURCE_DIR}/src/host/instrument_loader.cpp
    ${CMAKE_SOURCE_DIR}/src/host/negotiation.cpp
    ${CMAKE_SOURCE_DIR}/src/host/crash_guard.cpp
    ${CMAKE_SOURCE_DIR}/src/host/job_system.cpp)
target_include_directories(caliper_loader_noblueprint_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_loader_noblueprint_tests PRIVATE doctest::doctest caliper::sdk caliper_workspace_files
    tomlplusplus::tomlplusplus)
if(UNIX)
    target_link_libraries(caliper_loader_noblueprint_tests PRIVATE ${CMAKE_DL_LIBS})
endif()
set_target_properties(caliper_loader_noblueprint_tests PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
add_test(NAME caliper_loader_noblueprint COMMAND caliper_loader_noblueprint_tests)
set_tests_properties(caliper_loader_noblueprint PROPERTIES TIMEOUT 0)
# What instrument.save writes is what the loader accepts: a builder session saves
# an instrument and the loader lists and validates it (test_blueprint_instrument_session.cpp).
if(CALIPER_WITH_BUILDER AND NOT WIN32)
    add_executable(caliper_blueprint_instrument_session_tests test_main.cpp test_blueprint_instrument_session.cpp)
    target_compile_definitions(caliper_blueprint_instrument_session_tests PRIVATE CALIPER_TEST_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
    target_link_libraries(caliper_blueprint_instrument_session_tests PRIVATE doctest::doctest caliper_host_lib caliper_net
        caliper_builder_session caliper_builder_duckdb caliper_test_run_marker)
    set_target_properties(caliper_blueprint_instrument_session_tests PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
    add_test(NAME caliper_blueprint_instrument_session COMMAND caliper_blueprint_instrument_session_tests)
    set_tests_properties(caliper_blueprint_instrument_session PROPERTIES TIMEOUT 0)
endif()
# On Windows the socket cases of the WebSocket layer, the hub and Caliper API
# are not built or run: every feature built on them is refused there
# (windows_unavailable in src/host/host_cli.h), and their socket and timer
# behaviour has not run on Winsock yet. This entry says so in the ctest log.
if(WIN32)
    add_test(NAME caliper_net_tests COMMAND "${CMAKE_COMMAND}" -E echo
        "skipped on Windows: the socket tests of the WebSocket layer, the hub and Caliper API do not run there yet")
    set_tests_properties(caliper_net_tests PROPERTIES TIMEOUT 0 SKIP_REGULAR_EXPRESSION "skipped on Windows")
endif()
# The throwing fixture (a raw descriptor that throws across the ABI) backs the
# crash guard's exception case; it builds into test-instruments, not instruments.
add_subdirectory(fixtures/throwing)
add_dependencies(caliper_tests hello_world throwing_instrument)
if(CALIPER_WITH_TORCH)
    add_dependencies(caliper_tests mnist)
    caliper_test_needs_torch_dlls(caliper_tests)
    if(APPLE OR UNIX)
        set_target_properties(caliper_tests PROPERTIES
            BUILD_RPATH "${LIBTORCH_DIR}/lib")
    endif()
else()
    target_compile_definitions(caliper_tests PRIVATE CALIPER_TESTS_NO_TORCH_INSTRUMENTS=1)
endif()
target_compile_definitions(caliper_tests PRIVATE
    CALIPER_TEST_INSTRUMENTS_DIR="${CMAKE_BINARY_DIR}/instruments"
    CALIPER_TEST_FIXTURES_DIR="${CMAKE_BINARY_DIR}/test-instruments"
    CALIPER_TEST_DATA_ROOT="${CMAKE_BINARY_DIR}/test-data"
    CALIPER_TEST_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")

add_test(NAME caliper_tests COMMAND caliper_tests --test-suite-exclude=nightly)
# The stores this binary opens go to a work folder, never the user's app-data.
set_tests_properties(caliper_tests PROPERTIES TIMEOUT 0 RUN_SERIAL TRUE COST 44 ENVIRONMENT
    "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_tests")

add_test(NAME caliper_audio_wire_tests COMMAND caliper_tests --test-suite=audio)
set_tests_properties(caliper_audio_wire_tests PROPERTIES TIMEOUT 0 RUN_SERIAL TRUE ENVIRONMENT
    "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_audio_wire_tests")

# Desktop miniaudio playback engine tests (headless under CALIPER_AUDIO_BACKEND=null).
if(TARGET caliper_audio_engine)
    add_executable(test_audio_engine test_main.cpp test_audio_engine.cpp)
    target_link_libraries(test_audio_engine PRIVATE caliper_audio_engine doctest::doctest)
    set_target_properties(test_audio_engine PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_test(NAME test_audio_engine COMMAND test_audio_engine)
    set_tests_properties(test_audio_engine PROPERTIES LABELS "audio" RUN_SERIAL TRUE TIMEOUT 0)
endif()

# The scene core (src/host/scene): the store, matrices, cameras, fits, compiled draw lists
# and picks, and the camera press of a scene's picture (src/host/live/camera_drag.h),
# headless and with no GPU, and the fixture draw lists through the graphics
# layer's validation on its recording backend (caliper_gfx, which caliper_scene links).
add_executable(caliper_scene_tests
    scene/scene_main.cpp
    scene/test_scene_store.cpp
    scene/test_scene_matrices.cpp
    scene/test_scene_cameras.cpp
    scene/test_scene_pick.cpp
    scene/test_scene_scale_bar.cpp
    scene/test_scene_surface.cpp
    scene/test_camera_press.cpp
)
target_link_libraries(caliper_scene_tests PRIVATE doctest::doctest caliper_scene)
set_target_properties(caliper_scene_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
add_test(NAME caliper_scene_tests COMMAND caliper_scene_tests)
set_tests_properties(caliper_scene_tests PROPERTIES TIMEOUT 0)

# Sandboxed Luau UI piece VM and ImGui/ImPlot panel host tests (src/host/ui_piece),
# plus Sternbild display font and GPOS kerning checks (src/host/ui/sternbild_fonts.*):
# headless, no GPU, runs on macOS and Windows even when CALIPER_WITH_BUILDER=OFF.
add_executable(caliper_ui_tests
    test_main.cpp
    ui_piece/test_ui_piece.cpp
    ui_piece/test_ui_audio.cpp
    ui_piece/test_ui_limits_recovery.cpp
    ui_piece/test_ui_display_frame_budget.cpp
    ui_piece/test_ui_anim.cpp
    ui_piece/test_ui_area.cpp
    ui_piece/test_ui_private_context.cpp
    ui_piece/test_ui_source_views.cpp
    ui_piece/test_ui_unified_draw.cpp
    ui_piece/test_ui_gestures.cpp
    ui_piece/test_ui_furniture.cpp
    ui_piece/test_ui_linked_picks.cpp
    ui_piece/test_probe_scan.cpp
    ui_piece/test_spatial_robustness.cpp
    ui_piece/test_robustness_chart.cpp
    test_sternbild_fonts.cpp)
target_compile_definitions(caliper_ui_tests PRIVATE CALIPER_TEST_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
target_link_libraries(caliper_ui_tests PRIVATE caliper_ui_imgui caliper_sternbild_ui Luau.VM doctest::doctest
    tomlplusplus::tomlplusplus)
set_target_properties(caliper_ui_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
sternbild_tokens_copy_assets(caliper_ui_tests FONTS_DIR "$<TARGET_FILE_DIR:caliper_ui_tests>/assets/fonts")
add_test(NAME caliper_ui_tests COMMAND caliper_ui_tests --test-suite-exclude=nightly)
set_tests_properties(caliper_ui_tests PROPERTIES LABELS "ui;ui_parity" TIMEOUT 0 RUN_SERIAL TRUE)
add_test(NAME test_ui_audio COMMAND caliper_ui_tests --test-suite=ui_audio)
set_tests_properties(test_ui_audio PROPERTIES LABELS "ui;audio" TIMEOUT 0 RUN_SERIAL TRUE)

# 2,000-frame soak test across all MNIST exemplar UI pieces: verifies zero refusals
# and flat post-GC Luau VM heap after warmup.
add_executable(caliper_ui_soak_tests test_main.cpp ui_piece/test_ui_soak.cpp)
target_link_libraries(caliper_ui_soak_tests PRIVATE caliper_ui_imgui caliper_sternbild_ui doctest::doctest)
target_compile_definitions(caliper_ui_soak_tests PRIVATE CALIPER_TEST_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
set_target_properties(caliper_ui_soak_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
add_test(NAME caliper_ui_soak_tests COMMAND caliper_ui_soak_tests --test-suite-exclude=nightly)
set_tests_properties(caliper_ui_soak_tests PROPERTIES LABELS "ui;soak" TIMEOUT 0)

# Standalone C++17 2-D vector surface core tests (src/host/ui_piece/ui_vector.*):
# headless, no GPU, runs on macOS and Windows even when CALIPER_WITH_BUILDER=OFF.
add_executable(caliper_ui_vector_tests test_main.cpp ui_piece/test_ui_vector.cpp)
target_link_libraries(caliper_ui_vector_tests PRIVATE caliper_ui_vector doctest::doctest)
set_target_properties(caliper_ui_vector_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
add_test(NAME caliper_ui_vector_tests COMMAND caliper_ui_vector_tests)
set_tests_properties(caliper_ui_vector_tests PROPERTIES LABELS "ui;ui_parity" TIMEOUT 0)

# Login-shell environment loader at startup (src/host/login_shell_env.h):
# tests Finder-like minimal env, shell banner filtering, caller precedence, and hang guard.
add_executable(caliper_login_shell_tests test_main.cpp test_login_shell_env.cpp ${CMAKE_SOURCE_DIR}/src/host/login_shell_env.cpp)
target_include_directories(caliper_login_shell_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_login_shell_tests PRIVATE doctest::doctest caliper_test_run_marker)
set_target_properties(caliper_login_shell_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
add_test(NAME caliper_login_shell COMMAND caliper_login_shell_tests --test-suite-exclude=nightly)
set_tests_properties(caliper_login_shell PROPERTIES LABELS "cli;packaging" TIMEOUT 0)

if(APPLE)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(
            NAME caliper_install_script
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_install_script.py"
        )
        set_tests_properties(caliper_install_script PROPERTIES LABELS "cli;packaging" TIMEOUT 0)
    endif()
endif()

if(APPLE)
    add_executable(caliper_mouse_latency_tests test_mouse_latency_mac.mm)
    target_link_libraries(caliper_mouse_latency_tests PRIVATE libcaliper imgui_backends glfw)
    set_source_files_properties(test_mouse_latency_mac.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    set_target_properties(caliper_mouse_latency_tests PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    add_test(NAME caliper_mouse_latency_tests COMMAND caliper_mouse_latency_tests)
    set_tests_properties(caliper_mouse_latency_tests PROPERTIES TIMEOUT 0 RESOURCE_LOCK gpu)
endif()

# The colormap by keys against map_f32_to_rgba8 for all 2^32 inputs on each boundary range,
# label slow: it exits 77 (skipped) unless CALIPER_SLOW_TESTS=1, so the default run passes over
# it. Run it as a heavy job: CALIPER_SLOW_TESTS=1 ctest -L slow (6 threads at most).
find_package(Threads REQUIRED)
add_executable(caliper_colormap_exhaustive
    test_colormap_exhaustive.cpp)
target_include_directories(caliper_colormap_exhaustive PRIVATE ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_colormap_exhaustive PRIVATE caliper_tensor_bridge caliper::sdk Threads::Threads)
set_target_properties(caliper_colormap_exhaustive PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_test(NAME caliper_colormap_exhaustive COMMAND caliper_colormap_exhaustive)
    set_tests_properties(caliper_colormap_exhaustive PROPERTIES LABELS "slow" SKIP_RETURN_CODE 77 TIMEOUT 0
        RUN_SERIAL TRUE)
# The generated colormap_texture on Metal, through the layer as it compiles it, against the
# reference for all 2^32 inputs on the same ranges, also under the label slow (Apple only).
if(APPLE)
    add_executable(caliper_colormap_gpu_exhaustive
        test_colormap_gpu_exhaustive.mm)
    set_source_files_properties(test_colormap_gpu_exhaustive.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(caliper_colormap_gpu_exhaustive PRIVATE caliper_gfx caliper_tensor_bridge caliper::sdk Threads::Threads
        "-framework Metal" "-framework Foundation")
    set_target_properties(caliper_colormap_gpu_exhaustive PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
        OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    add_test(NAME caliper_colormap_gpu_exhaustive COMMAND caliper_colormap_gpu_exhaustive)
    set_tests_properties(caliper_colormap_gpu_exhaustive PROPERTIES LABELS "slow" SKIP_RETURN_CODE 77 TIMEOUT 0
        RUN_SERIAL TRUE)
endif()

# caliper_colormap_cases <file> writes the colormap's boundary cases, with the C++ reference's
# RGBA for each input, for the browser rows (web/test/shaders.spec.ts, colormap.spec.ts).
add_executable(caliper_colormap_cases
    shaders/colormap_cases_tool.cpp)
target_include_directories(caliper_colormap_cases PRIVATE ${CMAKE_SOURCE_DIR}/src/host ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(caliper_colormap_cases PRIVATE caliper_tensor_bridge caliper::sdk)
set_target_properties(caliper_colormap_cases PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# The caliper executable's subcommands, run as a user runs them. Each runs and
# exits without a window (host_cli.h); `caliper dev` and plain `caliper` start
# the app, so no test runs them. The instruments folder of this build stands in
# for an outside build folder. Every entry runs with a controlled environment:
# CALIPER_INSTRUMENT_PATH unset, CALIPER_USER_INSTRUMENTS_DIR in the build tree, and
# CALIPER_DATA_DIR on a folder of its own that must still not exist after the
# run (only `install` without CALIPER_USER_INSTRUMENTS_DIR may create instruments/ in
# it), which proves that the subcommands open no store and create nothing in
# the app-data folder.
# ---------------------------------------------------------------------------
if(TARGET caliper)
    set(_cli_work "${CMAKE_CURRENT_BINARY_DIR}/cli-work")
    function(caliper_cli_test name)
        cmake_parse_arguments(PARSE_ARGV 1 t "DEFAULT_USER_INSTRUMENTS;EMPTY_DATA_DIR"
            "ARGS;EXIT;MATCH;ERROR;CLEAN;STAGE;ALLOW;ENV" "")
        set(data "${_cli_work}/app-data-${name}")
        set(env "--unset=CALIPER_INSTRUMENT_PATH|CALIPER_DATA_DIR=${data}")
        if(NOT t_DEFAULT_USER_INSTRUMENTS)
            string(APPEND env "|CALIPER_USER_INSTRUMENTS_DIR=${_cli_work}/user-instruments-${name}")
        endif()
        if(DEFINED t_ENV)   # more of the run's environment, "|"-separated
            string(APPEND env "|${t_ENV}")
        endif()
        set(defs -DEXE=$<TARGET_FILE:caliper> "-DARGS=${t_ARGS}" -DEXIT=${t_EXIT}
                 "-DENV=${env}" "-DDATA_DIR=${data}")
        foreach(opt MATCH ERROR CLEAN STAGE ALLOW)
            if(DEFINED t_${opt})
                list(APPEND defs "-D${opt}=${t_${opt}}")
            endif()
        endforeach()
        if(t_EMPTY_DATA_DIR)
            list(APPEND defs "-DEMPTY_DATA_DIR=1")
        endif()
        add_test(NAME caliper_cli_${name}
                 COMMAND ${CMAKE_COMMAND} ${defs} -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_run.cmake)
        set_tests_properties(caliper_cli_${name} PROPERTIES LABELS cli TIMEOUT 0)
    endfunction()

    caliper_cli_test(help ARGS "--help" EXIT 0 MATCH "usage: caliper")
    caliper_cli_test(bad_option ARGS "--frobnicate" EXIT 2
        ERROR "unknown option: --frobnicate")
    caliper_cli_test(instruments_needs_folder ARGS "--instruments|--help" EXIT 2
        ERROR "--instruments needs a folder")
    caliper_cli_test(info ARGS "info" EXIT 0
        MATCH "abi_epoch 4.*service caliper\\.ui\\.v1_1")
    caliper_cli_test(list ARGS "list|--instruments|${CMAKE_BINARY_DIR}/instruments" EXIT 0
        MATCH "READY +ai\\.caliperapp\\.hello-world +0\\.1\\.0 ")
    caliper_cli_test(check ARGS "check|${CMAKE_BINARY_DIR}/test-instruments" EXIT 0
        MATCH "1 of 1 instruments pass the checks")
    # An instrument's build folder, its manifests only in build/instruments as
    # caliper_add_instrument() leaves them: check uses that subfolder and says so.
    # Printed folders use the platform's separator, '\' on Windows, so the
    # patterns accept either.
    caliper_cli_test(check_build_folder ARGS "check|${_cli_work}/instrument-build" EXIT 0
        MATCH "^using the instruments in .*instrument-build[/\\]instruments.*1 of 1 instruments pass the checks"
        CLEAN "${_cli_work}/instrument-build"
        STAGE "${CMAKE_BINARY_DIR}/test-instruments|${_cli_work}/instrument-build/instruments")
    caliper_cli_test(check_missing ARGS "check|${_cli_work}/nowhere" EXIT 1
        ERROR "not a folder")
    caliper_cli_test(install ARGS "install|${CMAKE_BINARY_DIR}/test-instruments" EXIT 0
        MATCH "installed ai\\.caliperapp\\.test\\.throwing 0\\.1\\.0 in .*user-instruments-install"
        CLEAN "${_cli_work}/user-instruments-install")
    # Without CALIPER_USER_INSTRUMENTS_DIR install writes instruments/ under the
    # app-data folder, and nothing else there.
    caliper_cli_test(install_default ARGS "install|${CMAKE_BINARY_DIR}/test-instruments" EXIT 0
        MATCH "installed ai\\.caliperapp\\.test\\.throwing 0\\.1\\.0 in .*app-data-install_default[/\\]instruments"
        DEFAULT_USER_INSTRUMENTS ALLOW "instruments")
    caliper_cli_test(new ARGS "new|com.example.cli-made|${_cli_work}/cli-made" EXIT 0
        MATCH "created .*cli-made for instrument com\\.example\\.cli-made"
        CLEAN "${_cli_work}/cli-made")
    caliper_cli_test(new_reserved ARGS "new|test|${_cli_work}/reserved" EXIT 2
        ERROR "the CMake target \"test\" is reserved")

    # The template of `caliper new`, configured, built and tested against
    # this build's installed SDK, then checked with `caliper check`.
    add_test(NAME caliper_cli_new_builds COMMAND "${CMAKE_COMMAND}"
        "-DEXE=$<TARGET_FILE:caliper>"
        "-DCALIPER_BUILD_DIR=${CMAKE_BINARY_DIR}"
        "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-new-build"
        "-DGENERATOR=${CMAKE_GENERATOR}"
        "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
        "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DBUILD_TYPE=$<CONFIG>"
        "-DMACOS_MIN=$<$<PLATFORM_ID:Darwin>:${CMAKE_OSX_DEPLOYMENT_TARGET}>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cli_new_build.cmake")
    set_tests_properties(caliper_cli_new_builds PROPERTIES LABELS "cli;sdk" TIMEOUT 0 COST 34
        RESOURCE_LOCK cmake_install)

    # `caliper build`: the template configured, built and checked against
    # this build's installed SDK, then its clear errors for a missing SDK,
    # CMake or compiler (tests/cli_build.cmake). POSIX only, as build is.
    caliper_cli_test(build_operand ARGS "build" EXIT 2 ERROR "build takes one folder")
    caliper_cli_test(build_instruments ARGS "build|${_cli_work}|--instruments|${_cli_work}" EXIT 2
        ERROR "--instruments applies only to starting the app, dev, list and shot")
    if(NOT WIN32)
        add_test(NAME caliper_cli_build COMMAND "${CMAKE_COMMAND}"
            "-DEXE=$<TARGET_FILE:caliper>"
            "-DCALIPER_BUILD_DIR=${CMAKE_BINARY_DIR}"
            "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-build"
            "-DGENERATOR=${CMAKE_GENERATOR}"
            "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
            "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
            "-DMACOS_MIN=$<$<PLATFORM_ID:Darwin>:${CMAKE_OSX_DEPLOYMENT_TARGET}>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cli_build.cmake")
        set_tests_properties(caliper_cli_build PROPERTIES LABELS "cli;sdk" TIMEOUT 0 COST 27
            RESOURCE_LOCK cmake_install)
    endif()

    # `caliper shot`: the command-line errors first, which need no GPU and
    # create nothing; an unknown id is found before any folder is made.
    caliper_cli_test(shot_needs_launch ARGS "shot|--out|${_cli_work}/x-shot_needs_launch.png" EXIT 2
        ERROR "shot needs --launch <id>")
    caliper_cli_test(shot_bad_size
        ARGS "shot|--launch|ai.caliperapp.hello-world|--size|0x10|--out|${_cli_work}/x-shot_bad_size.png" EXIT 2
        ERROR "--size takes <W>x<H>")
    caliper_cli_test(shot_option_elsewhere ARGS "list|--frames|3" EXIT 2
        ERROR "--frames applies only to shot")
    caliper_cli_test(shot_unknown_instrument
        ARGS "shot|--instruments|${CMAKE_BINARY_DIR}/instruments|--launch|dev.example.nowhere|--out|${CMAKE_CURRENT_BINARY_DIR}/x-shot_unknown_instrument.png"
        EXIT 1 ERROR "no instrument with the id dev\\.example\\.nowhere")

    # No fallback renderer (renderer core, step 5). Where the platform's
    # renderer cannot start, the app and shot refuse with one message that
    # names it and why, and exit with 1. The test variable
    # CALIPER_TEST_RENDERER_FAIL=1 makes the renderer's start fail, so these run
    # on any machine, with or without a GPU. CALIPER_RENDERER=gl, which asks for
    # the removed OpenGL renderer, is refused before any renderer is made.
    # If the app starts, CALIPER_EXIT_AFTER lets the test check its exit code.
    # A refused run leaves at most the empty data folder. The app and shot
    # resolve the paths in that folder before the renderer starts.
    set(_no_renderer "the (Metal|Vulkan) renderer could not start \\(CALIPER_TEST_RENDERER_FAIL=1 made its start fail\\), and there is no fallback renderer until the WebGPU fallback through Dawn lands")
    # (The pattern's "removed." stands for "removed;": a ";" would split the argument.)
    set(_gl_removed "CALIPER_RENDERER=gl asks for the OpenGL renderer, which was removed. unset it, and Caliper draws with Metal on macOS and Vulkan on Windows")
    caliper_cli_test(app_no_renderer ARGS "--hidden" EXIT 1 EMPTY_DATA_DIR
        ENV "--unset=CALIPER_RENDERER|CALIPER_TEST_RENDERER_FAIL=1|CALIPER_EXIT_AFTER=2"
        ERROR "caliper: ${_no_renderer}")
    caliper_cli_test(app_renderer_gl ARGS "--hidden" EXIT 1 EMPTY_DATA_DIR
        ENV "CALIPER_RENDERER=gl|CALIPER_EXIT_AFTER=2" ERROR "caliper: ${_gl_removed}")
    caliper_cli_test(shot_no_renderer
        ARGS "shot|--instruments|${CMAKE_BINARY_DIR}/instruments|--launch|ai.caliperapp.hello-world|--out|${CMAKE_CURRENT_BINARY_DIR}/x-shot_no_renderer.png"
        EXIT 1 EMPTY_DATA_DIR ENV "--unset=CALIPER_RENDERER|CALIPER_TEST_RENDERER_FAIL=1"
        ERROR "caliper: shot cannot draw offscreen: ${_no_renderer}")
    caliper_cli_test(shot_renderer_gl
        ARGS "shot|--instruments|${CMAKE_BINARY_DIR}/instruments|--launch|ai.caliperapp.hello-world|--out|${CMAKE_CURRENT_BINARY_DIR}/x-shot_renderer_gl.png"
        EXIT 1 EMPTY_DATA_DIR ENV "CALIPER_RENDERER=gl"
        ERROR "caliper: shot cannot draw offscreen: ${_gl_removed}")

    # Then real shots of the hello_world fixture: the image has the requested size
    # and is not one flat colour (caliper_png_check), and the run leaves
    # nothing behind (tests/shot_run.cmake). Without a GPU the run is
    # reported as skipped, as the GPU suites do.
    add_executable(caliper_png_check png_check.cpp)
    target_include_directories(caliper_png_check PRIVATE ${CMAKE_SOURCE_DIR}/third_party/stb)
    set_target_properties(caliper_png_check PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_dependencies(caliper_png_check hello_world)
    foreach(mode temp data_dir)
        set(name caliper_cli_shot_${mode})
        add_test(NAME ${name} COMMAND "${CMAKE_COMMAND}"
            "-DEXE=$<TARGET_FILE:caliper>"
            "-DCHECK=$<TARGET_FILE:caliper_png_check>"
            "-DINSTRUMENTS=${CMAKE_BINARY_DIR}/instruments"
            "-DID=ai.caliperapp.hello-world" "-DSIZE=640x400" "-DFRAMES=10"
            "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/shot-work-${mode}" "-DMODE=${mode}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/shot_run.cmake")
        set_tests_properties(${name} PROPERTIES LABELS "cli;shot" TIMEOUT 0 RESOURCE_LOCK gpu
            SKIP_REGULAR_EXPRESSION "run skipped: no GPU")
    endforeach()

    # The app-data guard (src/app_paths.h, THE GUARD) as the suite's launches
    # run: the hidden app, a test binary run directly, caliper shot and the
    # Python package's serve(), each with HOME on a stand-in whose app-data
    # folder must never appear (tests/data_guard_run.cmake). The interpreter
    # is the builder's test Python when it is set, else the one found.
    if(NOT WIN32)
        set(_guard_python "")
        if(CALIPER_BUILDER_TEST_PYTHON)
            set(_guard_python "${CALIPER_BUILDER_TEST_PYTHON}")
        else()
            find_package(Python3 COMPONENTS Interpreter QUIET)
            if(Python3_FOUND)
                set(_guard_python "${Python3_EXECUTABLE}")
            endif()
        endif()
        add_test(NAME caliper_test_data_guard COMMAND "${CMAKE_COMMAND}"
            "-DEXE=$<TARGET_FILE:caliper>"
            "-DEMBED_TESTS=$<TARGET_FILE:caliper_embed_tests>"
            "-DINSTRUMENTS=${CMAKE_BINARY_DIR}/instruments"
            "-DPYTHON=${_guard_python}"
            "-DPYTHON_DIR=${CMAKE_SOURCE_DIR}/python"
            "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/data-guard-work"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/data_guard_run.cmake")
        set_tests_properties(caliper_test_data_guard PROPERTIES LABELS "cli;shot" TIMEOUT 0 RESOURCE_LOCK gpu)
    endif()

    caliper_cli_test(serve_operand ARGS "serve|extra" EXIT 2 ERROR "serve takes no operands")
    caliper_cli_test(serve_option_elsewhere ARGS "list|--port|1" EXIT 2
        ERROR "--port applies only to serve")
    # caliper serve as a process (tests/test_cli.cpp): it prints its link,
    # serves a viewer and a producer, stops on SIGTERM with BYE to both and
    # leaves neither its hub file nor a listening socket. POSIX only.
    caliper_cli_test(setup_remove_needs_feature ARGS "setup|--remove" EXIT 2
        ERROR "setup --remove needs at least one feature")
    caliper_cli_test(demo_bad_action ARGS "demo|bogus" EXIT 2
        ERROR "unknown demo action: bogus")
    if(NOT WIN32)
        add_test(NAME caliper_cli_url_stdin
                 COMMAND caliper_tests "--test-case=cli: --url stdin keeps the input out of startup errors")
        set_tests_properties(caliper_cli_url_stdin PROPERTIES LABELS cli TIMEOUT 0
            ENVIRONMENT "CALIPER_TEST_CALIPER_EXE=$<TARGET_FILE:caliper>;CALIPER_AGENT_OFFLINE=1")
        add_test(NAME caliper_cli_serve
                 COMMAND caliper_tests "--test-case=cli: caliper serve runs as a process*")
        set_tests_properties(caliper_cli_serve PROPERTIES LABELS cli TIMEOUT 0
            ENVIRONMENT "CALIPER_TEST_CALIPER_EXE=$<TARGET_FILE:caliper>;CALIPER_AGENT_OFFLINE=1")
        add_test(NAME caliper_cli_demo
                 COMMAND caliper_tests "--test-case=cli demo: caliper demo runs as a process*")
        set_tests_properties(caliper_cli_demo PROPERTIES LABELS cli TIMEOUT 0
            ENVIRONMENT "CALIPER_TEST_CALIPER_EXE=$<TARGET_FILE:caliper>;CALIPER_AGENT_OFFLINE=1")
    endif()

    # Caliper API as a process (tests/test_api.cpp): `caliper shot --api` on the
    # hello_world fixture, every endpoint, the capture as a PNG of the shot's size,
    # the stream's handshake on /v3/stream and /v0/stream, the native viewer
    # attached through /v3/stream, and a clean stop on SIGTERM. No window: shot
    # draws offscreen. Without a GPU the run is reported as skipped, as the
    # shot runs do. POSIX only.
    caliper_cli_test(api_elsewhere ARGS "list|--api" EXIT 2
        ERROR "--api applies only to starting the app, dev and shot")
    caliper_cli_test(hidden_elsewhere ARGS "shot|--hidden|--launch|x|--out|${_cli_work}/x-hidden_elsewhere.png" EXIT 2
        ERROR "--hidden applies only to starting the app and dev")
    caliper_cli_test(workspace_elsewhere ARGS "info|--workspace|${_cli_work}/ws" EXIT 2
        ERROR "--workspace applies only to starting the app, dev, shot and list")
    # On Windows the pieces that have not run there as a process yet are
    # refused before anything starts, with exit code 1 and one message
    # (host_cli.h, windows_unavailable); no window opens and nothing is written.
    if(WIN32)
        caliper_cli_test(windows_serve ARGS "serve|--port|0" EXIT 1
            ERROR "caliper serve is not available on Windows yet")
        caliper_cli_test(windows_build ARGS "build|${_cli_work}" EXIT 1
            ERROR "caliper build is not available on Windows yet")
        caliper_cli_test(windows_setup ARGS "setup" EXIT 1
            ERROR "caliper setup is not available on Windows yet")
        caliper_cli_test(windows_demo ARGS "demo" EXIT 1
            ERROR "caliper demo is not available on Windows yet")
        caliper_cli_test(windows_api ARGS "--api|--api-port|0" EXIT 1
            ERROR "Caliper API \\(--api\\) is not available on Windows yet")
        caliper_cli_test(windows_shot_api
            ARGS "shot|--launch|ai.caliperapp.hello-world|--out|${_cli_work}/x-windows_shot_api.png|--api" EXIT 1
            ERROR "Caliper API \\(--api\\) is not available on Windows yet")
        caliper_cli_test(windows_url ARGS "--url|ws://127.0.0.1:9/v3/stream?token=x" EXIT 1
            ERROR "attaching to a stream \\(--url\\) is not available on Windows yet")
    endif()
    if(NOT WIN32)
        add_test(NAME caliper_cli_api
                 COMMAND caliper_tests "--test-case=api: caliper shot --api serves*")
        # With caliper-viewer built, the native viewer also attaches through
        # /v3/stream on the API port (headless, no window).
        # The app passes its environment on to any caliper-agent it starts
        # (src/host/builder/widget_app.cpp), so the switch is here too, beside
        # the tree-wide one of caliper_offline_tests().
        set(_api_env "CALIPER_TEST_CALIPER_EXE=$<TARGET_FILE:caliper>"
                     "CALIPER_TEST_INSTRUMENTS=${CMAKE_BINARY_DIR}/instruments" "CALIPER_AGENT_OFFLINE=1")
        if(TARGET caliper-viewer)
            list(APPEND _api_env "CALIPER_TEST_VIEWER_EXE=$<TARGET_FILE:caliper-viewer>")
        endif()
        set_tests_properties(caliper_cli_api PROPERTIES LABELS "cli;shot;api" TIMEOUT 0 RESOURCE_LOCK gpu
            ENVIRONMENT "${_api_env}"
            SKIP_REGULAR_EXPRESSION "run skipped: no GPU")
        # The real app with its window never shown (--hidden, the mechanism of
        # tests/glfw_background.h) and Caliper API: every endpoint, the capture
        # of the hidden window's frame, the stream on /v3/stream, and a normal
        # close on SIGTERM. Skipped without a Metal device.
        add_test(NAME caliper_cli_app_hidden
                 COMMAND caliper_tests "--test-case=api: the hidden app serves*")
        set_tests_properties(caliper_cli_app_hidden PROPERTIES LABELS "cli;api" TIMEOUT 0 RESOURCE_LOCK gpu
            ENVIRONMENT "${_api_env}"
            SKIP_REGULAR_EXPRESSION "run skipped: no GPU")
        # The app's live page as a 3.1 viewer (tests/test_net_hub.cpp): the
        # hidden app attached with --url through an in-process hub, its run bar
        # clicked by scripted ImGui input, with and without --allow-control.
        if(APPLE)
            add_test(NAME caliper_app_live_controls
                     COMMAND caliper_tests "--test-case=app: the hidden app's run bar*")
            set_tests_properties(caliper_app_live_controls PROPERTIES LABELS "cli;live" TIMEOUT 0 COST 23 RESOURCE_LOCK gpu
                ENVIRONMENT "${_api_env}"
                SKIP_REGULAR_EXPRESSION "run skipped: no GPU")
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# caliper_gfx_tests — windowed, pixel-exact tensor->texture proof (§16).
# Separate binary because it pulls in the platform's renderer (NOT
# caliper_host_lib): it links the renderer + bridge sources directly into the
# exe/gfx-test scope. Registered under the "gfx" label so `ctest -L gfx` selects
# it. Without a GUI session or a device every case skips (gpu_skip.h): counted,
# and the binary exits 77, which SKIP_RETURN_CODE turns into ctest "Skipped"
# rather than "Passed".
# CALIPER_REQUIRE_GPU=1 makes those skips failures on a lane that must have a
# GPU.
add_executable(caliper_gfx_tests
    gfx/gfx_main.cpp
)
target_include_directories(caliper_gfx_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_gfx_tests PRIVATE
    doctest::doctest caliper_tensor_bridge caliper::sdk caliper::ui_stack ${CALIPER_DEPENDENCY_LIBS})
set_target_properties(caliper_gfx_tests PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)

# On Apple, the §16 matrix runs on the Metal backend (C5). Link the
# Metal HostRenderer backend and compile the harness itself as Objective-C++
# with ARC so it can allocate the raw MTLBuffers the device paths consume and
# blit textures back for verification.
if(APPLE)
    target_link_libraries(caliper_gfx_tests PRIVATE caliper_metal_backend)
    set_source_files_properties(gfx/gfx_main.cpp PROPERTIES
        COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
    # The graphics layer's rows on Metal (src/host/gfx), on the same renderer's device.
    target_sources(caliper_gfx_tests PRIVATE gfx/gfx_layer.cpp)
    target_link_libraries(caliper_gfx_tests PRIVATE caliper_gfx)
    target_include_directories(caliper_gfx_tests PRIVATE ${CMAKE_SOURCE_DIR}/third_party/stb)
    set_source_files_properties(gfx/gfx_layer.cpp PROPERTIES
        COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
    target_link_libraries(caliper_gfx_tests PRIVATE caliper_scene)
    # The scene view's rows: scenes from wire protocol 3.2 messages, applied to the live views'
    # scene view (src/host/live/live_scene.cpp, compiled in here as libcaliper compiles it).
    target_sources(caliper_gfx_tests PRIVATE gfx/gfx_scene_view.cpp gfx/gfx_scene_piece_form.cpp
        ${CMAKE_SOURCE_DIR}/src/host/live/live_scene.cpp ${CMAKE_SOURCE_DIR}/src/host/live/scene_legacy.cpp ${CMAKE_SOURCE_DIR}/src/host/live/scene_piece_form.cpp)
    target_link_libraries(caliper_gfx_tests PRIVATE caliper_net)
    target_compile_definitions(caliper_gfx_tests PRIVATE CALIPER_TEST_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
    set_source_files_properties(gfx/gfx_scene_view.cpp gfx/gfx_scene_piece_form.cpp PROPERTIES
        COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
    set_source_files_properties(gfx/gfx_scene_view.cpp PROPERTIES COMPILE_DEFINITIONS "CALIPER_MATCH_SUITE=\"scene_view\"")
    # The colormap by keys through the layer: the texture path's compute form and the points'
    # vertex stage, from layer and imported buffers, against map_f32_to_rgba8.
    target_sources(caliper_gfx_tests PRIVATE gfx/gfx_colormap.cpp)
    set_source_files_properties(gfx/gfx_colormap.cpp PROPERTIES
        COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
endif()

# On Windows the §16 matrix runs on the Vulkan backend (CPU-staged path),
# plus hardware-gated CUDA device-path + alloc_shared byte-exact tests. Link the
# Vulkan HostRenderer backend and compile cuda_driver.cpp in (the backend refs
# it, and the CUDA tests build device tensors through it).
if(WIN32)
    target_sources(caliper_gfx_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host/renderer/cuda_driver.cpp)
    target_link_libraries(caliper_gfx_tests PRIVATE caliper_vulkan_backend)
endif()

add_test(NAME caliper_gfx_tests COMMAND caliper_gfx_tests --test-suite-exclude=nightly)
set_tests_properties(caliper_gfx_tests PROPERTIES LABELS "gfx" TIMEOUT 0 SKIP_RETURN_CODE 77 COST 24 RESOURCE_LOCK gpu
    ENVIRONMENT "CALIPER_MATCH_REFERENCES=${CMAKE_SOURCE_DIR}/tests/match_references")

# caliper_shader_tests: the generated shader programs (src/host/gfx/shaders/generated) on
# Metal, headless. Every MSL program compiles and every entry and checked pair becomes a
# pipeline, and the colormap by keys matches map_f32_to_rgba8 byte for byte on its boundary
# cases. Skips (77) without a Metal device, as the gfx suite does.
if(APPLE)
    add_executable(caliper_shader_tests
        shaders/shaders_metal.mm)
    target_include_directories(caliper_shader_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host)
    target_link_libraries(caliper_shader_tests PRIVATE doctest::doctest caliper_tensor_bridge caliper::sdk
        "-framework Metal" "-framework Foundation")
    set_source_files_properties(shaders/shaders_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    set_target_properties(caliper_shader_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
        OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    add_test(NAME caliper_shader_tests COMMAND caliper_shader_tests)
    set_tests_properties(caliper_shader_tests PROPERTIES LABELS "gfx" TIMEOUT 0 SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
endif()

# caliper_gfx_texture_tests: the texture path's rows of the graphics suite (tests/gfx/
# gfx_texture_path.mm). Each case puts a tensor into a texture through the tensor bridge, an embed
# view or a heatmap or image live view of an offscreen core and reads it back, against the
# committed record of tests/gfx/references/texture_path.txt and the CPU reference. Labelled gfx
# with caliper_gfx_tests; skips (77) without a Metal device.
if(APPLE)
    add_executable(caliper_gfx_texture_tests gfx/gfx_texture_path.mm)
    target_link_libraries(caliper_gfx_texture_tests PRIVATE doctest::doctest libcaliper caliper::sdk)
    target_include_directories(caliper_gfx_texture_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host
        ${CMAKE_SOURCE_DIR}/third_party/stb)
    target_compile_definitions(caliper_gfx_texture_tests PRIVATE CALIPER_TEST_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
    set_target_properties(caliper_gfx_texture_tests PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
    set_source_files_properties(gfx/gfx_texture_path.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    add_test(NAME caliper_gfx_texture_tests COMMAND caliper_gfx_texture_tests)
    set_tests_properties(caliper_gfx_texture_tests PROPERTIES LABELS "gfx;nightly" TIMEOUT 0 SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu ENVIRONMENT
        "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_gfx_texture_tests")
endif()

# ---------------------------------------------------------------------------
# caliper_export_tests — the host's PNG writers (export_service.h), the service
# registry, and the Metal window capture. Links libcaliper and the Metal backend.
# The live Metal cases skip with no GPU (counted; exit 77 -> ctest "Skipped",
# gpu_skip.h); the PNG writer and registry cases are GPU-free. Own "export" label
# so `ctest -L gfx` is untouched.
# ---------------------------------------------------------------------------
add_executable(caliper_export_tests test_export.cpp)
target_include_directories(caliper_export_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/src/host
    ${CMAKE_SOURCE_DIR}/third_party/stb)
target_link_libraries(caliper_export_tests PRIVATE
    doctest::doctest libcaliper caliper::sdk caliper::sdk_testing
    caliper::ui_stack ${CALIPER_DEPENDENCY_LIBS} caliper_test_run_marker)
set_target_properties(caliper_export_tests PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
if(APPLE)
    # ObjC++ + ARC for the Metal device query of the live cases.
    set_source_files_properties(test_export.cpp PROPERTIES
        COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
    if(CALIPER_WITH_TORCH)
        set_target_properties(caliper_export_tests PROPERTIES
            BUILD_RPATH "${LIBTORCH_DIR}/lib")
    endif()
endif()
add_test(NAME caliper_export_tests COMMAND caliper_export_tests)
# The stores this binary opens go to a work folder, never the user's app-data.
set_tests_properties(caliper_export_tests PROPERTIES ENVIRONMENT
    "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_export_tests")
set_tests_properties(caliper_export_tests PROPERTIES LABELS "export" TIMEOUT 0
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)

# ---------------------------------------------------------------------------
# caliper_torch_tests — the instrument-side torch adapter (adapters/torch.hpp).
# A SEPARATE binary because it links libtorch: keeping torch out of
# caliper_tests spares the fast unit suite the torch link cost. Registered
# under the "torch" label so `ctest -L torch` selects it; the MPS cases skip
# when no MPS device is present (counted; exit 77 -> ctest "Skipped").
# ---------------------------------------------------------------------------
if(CALIPER_WITH_TORCH)   # torch-linking test binaries; closed below
add_executable(caliper_torch_tests test_torch_adapter.cpp)
caliper_test_needs_torch_dlls(caliper_torch_tests)
target_link_libraries(caliper_torch_tests PRIVATE
    doctest::doctest caliper::sdk "${TORCH_LIBRARIES}")
set_target_properties(caliper_torch_tests PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
# adapters/exportable_pool.hpp includes <caliper/caliper.hpp> for caliper::Bridge;
# the SDK sugar header pulls in the imgui/implot UI-stack headers, so this target
# needs their include dirs (caliper::ui_stack — the same interface caliper_tests
# links). ImTextureID etc. are header-only typedefs; the libs come along harmlessly.
target_link_libraries(caliper_torch_tests PRIVATE caliper::ui_stack)
if(APPLE OR UNIX)
    set_target_properties(caliper_torch_tests PROPERTIES
        BUILD_RPATH "${LIBTORCH_DIR}/lib")
endif()
if(APPLE)
    # adapters/torch.hpp reaches the producer MTLCommandQueue through the C
    # ObjC runtime (objc_msgSend/sel_registerName), so any macOS TU
    # including it must link libobjc.
    target_link_libraries(caliper_torch_tests PRIVATE objc)
endif()

add_test(NAME caliper_torch_tests COMMAND caliper_torch_tests)
set_tests_properties(caliper_torch_tests PROPERTIES TIMEOUT 0 SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
endif()  # CALIPER_WITH_TORCH (caliper_torch_tests)

# ---------------------------------------------------------------------------
# caliper_embed_tests — the embed C ABI (caliper/embed.h) battery (R4 L2a).
# Links libcaliper (the embeddable core) and drives it as an embedder would:
# offscreen core -> load the hello_world fixture -> pump -> read_pixels -> shutdown,
# plus the refusal gates. Needs a live GPU for the pixel cases (skips like the
# gfx suite when none is present: counted, exit 77 -> ctest "Skipped"); the
# gate cases are GPU-free.
# ---------------------------------------------------------------------------
# embed_c_check.c compiles the embed headers as C and checks the version macros.
add_executable(caliper_embed_tests test_embed.cpp embed_c_check.c)
# libcaliper ONLY (no CALIPER_DEPENDENCY_LIBS): this binary links exactly as a
# third-party embedder (the Python extension) would, so it proves libcaliper's
# own link interface is self-sufficient.
target_link_libraries(caliper_embed_tests PRIVATE
    doctest::doctest libcaliper caliper::sdk caliper_test_run_marker)
# src/host on the include path for the §7 host-axis case: it reaches the process
# bridge + renderer (white-box) to byte-compare the tensor->texture upload the
# embed core wired against the shared CPU reference (host_services.h,
# tensor_bridge.h, renderer/host_renderer.h).
target_include_directories(caliper_embed_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host)
target_compile_definitions(caliper_embed_tests PRIVATE
    CALIPER_TEST_INSTRUMENTS_DIR="${CMAKE_BINARY_DIR}/instruments")
set_target_properties(caliper_embed_tests PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
# The offscreen case composites + reads back the hello_world fixture, so its dylib
# and manifest must exist in build/instruments before the test runs. When libtorch is
# enabled, mnist is the second distinct instrument the swap cases load.
add_dependencies(caliper_embed_tests hello_world)
if(CALIPER_WITH_TORCH)
    add_dependencies(caliper_embed_tests mnist)
    caliper_test_needs_torch_dlls(caliper_embed_tests)
    if(APPLE OR UNIX)
        set_target_properties(caliper_embed_tests PROPERTIES
            BUILD_RPATH "${LIBTORCH_DIR}/lib")
    endif()
else()
    target_compile_definitions(caliper_embed_tests PRIVATE CALIPER_TESTS_NO_TORCH_INSTRUMENTS=1)
endif()
add_test(NAME caliper_embed_tests COMMAND caliper_embed_tests)
# The stores this binary opens go to a work folder, never the user's app-data.
set_tests_properties(caliper_embed_tests PROPERTIES ENVIRONMENT
    "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_embed_tests")
set_tests_properties(caliper_embed_tests PROPERTIES TIMEOUT 0 SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)

# ---------------------------------------------------------------------------
# caliper_live_tests — the live-streaming attach (src/host/live, include/caliper/
# live.h): client segments + viewer-side attach driven in ONE process over an
# offscreen core. Links exactly like caliper_embed_tests. GPU cases skip
# without a device (counted; exit 77 -> ctest "Skipped", gpu_skip.h).
# ---------------------------------------------------------------------------
if(APPLE)   # the live session code is macOS-only so far
add_executable(caliper_live_tests test_live.cpp)
target_link_libraries(caliper_live_tests PRIVATE
    doctest::doctest libcaliper caliper::sdk caliper_test_run_marker)
target_include_directories(caliper_live_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host)
set_target_properties(caliper_live_tests PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
if(APPLE)
    set_source_files_properties(test_live.cpp PROPERTIES
        COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
endif()
# The network part (test_live_net.cpp): a fake wire protocol v3 producer on
# loopback (net/ws.h server, net/wire.h encoder) streams every kind to a core
# attached by URL (caliper_core_live_attach_url, live_net_source.h).
target_sources(caliper_live_tests PRIVATE test_live_net.cpp)
# The app's program host over the builder session (AppProgramHost in
# live_programs.h): the status items of program.status and the `program`
# events. Only this file sees the builder half of the header.
if(CALIPER_WITH_BUILDER)
    target_sources(caliper_live_tests PRIVATE test_live_programs_host.cpp)
    target_link_libraries(caliper_live_tests PRIVATE caliper_builder_session)
endif()
# The 3.1 golden frames (tests/fixtures/wire_v3/v3_1) that the native source
# must tolerate.
target_compile_definitions(caliper_live_tests PRIVATE CALIPER_TEST_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
add_test(NAME caliper_live_tests COMMAND caliper_live_tests)
# The stores this binary opens go to a work folder, never the user's app-data.
set_tests_properties(caliper_live_tests PROPERTIES ENVIRONMENT
    "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_live_tests")
set_tests_properties(caliper_live_tests PROPERTIES TIMEOUT 0 COST 20 SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
# The label selects this suite (the network receiver and the shared-memory session) for the nightly TSan
# stress job (tools/sanitize.sh, STRESS_LABELS). No lane filters on it, thus the merge lane does not change.
set_tests_properties(caliper_live_tests PROPERTIES LABELS "live_session")

# caliper_live_views_tests — the typed live views (caliper/live_views.h): apply
# heatmap/image/points/series/histogram snapshots to an offscreen core and read
# textures/values back. Same link set as caliper_live_tests. GPU cases skip
# like there (exit 77 -> ctest "Skipped").
add_executable(caliper_live_views_tests test_live_views.cpp)
target_link_libraries(caliper_live_views_tests PRIVATE
    doctest::doctest libcaliper caliper::sdk caliper_test_run_marker)
target_include_directories(caliper_live_views_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host)
set_target_properties(caliper_live_views_tests PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
if(APPLE)
    set_source_files_properties(test_live_views.cpp PROPERTIES
        COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
endif()
add_test(NAME caliper_live_views_tests COMMAND caliper_live_views_tests)
# The stores this binary opens go to a work folder, never the user's app-data.
set_tests_properties(caliper_live_views_tests PROPERTIES ENVIRONMENT
    "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_live_views_tests")
set_tests_properties(caliper_live_views_tests PROPERTIES TIMEOUT 0 SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)

# caliper_gfx_views_tests — the graphics suite's rows of the live views drawn by an offscreen core
# (tests/gfx/gfx_points_view.mm), with saved PNG references under tests/match_references.
# Labelled gfx with caliper_gfx_tests.
add_executable(caliper_gfx_views_tests gfx/gfx_points_view.mm)
target_link_libraries(caliper_gfx_views_tests PRIVATE doctest::doctest libcaliper caliper::sdk)
target_include_directories(caliper_gfx_views_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host
    ${CMAKE_SOURCE_DIR}/third_party/stb)
target_compile_definitions(caliper_gfx_views_tests PRIVATE CALIPER_TEST_SOURCE_ROOT="${CMAKE_SOURCE_DIR}"
    CALIPER_MATCH_SUITE="points_view")
set_target_properties(caliper_gfx_views_tests PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
set_source_files_properties(gfx/gfx_points_view.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
add_test(NAME caliper_gfx_views_tests COMMAND caliper_gfx_views_tests --test-suite-exclude=nightly)
set_tests_properties(caliper_gfx_views_tests PROPERTIES LABELS "gfx" TIMEOUT 0 SKIP_RETURN_CODE 77 COST 25 RESOURCE_LOCK gpu ENVIRONMENT
    "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_gfx_views_tests;CALIPER_MATCH_REFERENCES=${CMAKE_SOURCE_DIR}/tests/match_references")
endif()  # APPLE (live tests)

if(CALIPER_WITH_TORCH)
set_tests_properties(caliper_torch_tests PROPERTIES LABELS "torch")
endif()

# caliper_wgsl_tests: the runtime WGSL compiler (tools/shaders/caliper-wgsl) through its C
# interface: one valid compute program validates and translates to MSL and SPIR-V, built-in
# programs translate byte for byte as the developer-time driver did, invalid sources fail with
# their message and place, and a caught panic returns an error. The panic check runs only when
# CALIPER_WGSL_HAS_TEST_HOOKS is ON, that is, for a library built from source with the test
# hooks; a prebuilt library has no panic hook. No GPU. Labelled wgsl; without
# the library (cmake/CaliperWgsl.cmake) the test reports a skip.
if(TARGET caliper::wgsl)
    add_executable(caliper_wgsl_tests wgsl/wgsl_tests.cpp)
    target_include_directories(caliper_wgsl_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host)
    target_link_libraries(caliper_wgsl_tests PRIVATE doctest::doctest caliper::wgsl)
    set_target_properties(caliper_wgsl_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    if(CALIPER_WGSL_HAS_TEST_HOOKS)
        target_compile_definitions(caliper_wgsl_tests PRIVATE CALIPER_WGSL_TEST_HOOKS)
    endif()
    add_test(NAME caliper_wgsl_tests COMMAND caliper_wgsl_tests)
else()
    add_test(NAME caliper_wgsl_tests COMMAND ${CMAKE_COMMAND} -E echo "caliper_wgsl_tests skipped: no caliper_wgsl library")
    set_tests_properties(caliper_wgsl_tests PROPERTIES SKIP_REGULAR_EXPRESSION "skipped: no caliper_wgsl library")
endif()
set_tests_properties(caliper_wgsl_tests PROPERTIES LABELS "wgsl" TIMEOUT 0)

# The instrument acceptance test (design/instruments.md, Acceptance Test): a script whose only
# Caliper line is caliper.watch(model, optimizer), the hidden app attached to it, and caliper-mcp
# as a child. tests/instruments/driver.py runs tests/instruments/transcript.jsonl through the MCP tools and exits 77
# where the app, Metal, torch or the native network sender is missing, which ctest reports as skipped.
# CALIPER_ACCEPTANCE_PYTHON names a Python with torch; the builder's test Python or the one found is the default.
if(NOT WIN32 AND CALIPER_WITH_BUILDER)
    set(CALIPER_ACCEPTANCE_PYTHON "" CACHE FILEPATH "A Python with torch for the instrument acceptance test; empty uses the test Python")
    set(_acceptance_python "${CALIPER_ACCEPTANCE_PYTHON}")
    if(NOT _acceptance_python AND CALIPER_BUILDER_TEST_PYTHON)
        set(_acceptance_python "${CALIPER_BUILDER_TEST_PYTHON}")
    endif()
    if(NOT _acceptance_python)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_FOUND)
            set(_acceptance_python "${Python3_EXECUTABLE}")
        endif()
    endif()
    if(_acceptance_python)
        add_test(NAME caliper_instrument_acceptance COMMAND "${_acceptance_python}" "${CMAKE_CURRENT_SOURCE_DIR}/instruments/driver.py"
            --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
            --work "${CMAKE_CURRENT_BINARY_DIR}/instrument-work")
        set_tests_properties(caliper_instrument_acceptance PROPERTIES LABELS "instruments;acceptance" TIMEOUT 0
            SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")
    endif()
endif()

# The acceptance test of instrument building (design/instrument-interface.md, Acceptance Test): the hidden app with
# no script, and caliper-mcp as a child. tests/instrument_building/driver.py builds an instrument through the MCP
# tools on a managed run of tests/instrument_building/train.py (a terrain from the surface operator, the loss line,
# state, controls, a time cursor, bound text, annotations and layout shares), checks each part by state, events and
# panel data, and compares the SHA-256 of the app, caliper-mcp and the Python package before and after. It exits 77
# where the app, Metal, torch, the native network sender or the producer module is missing. It uses the Python of
# the instrument acceptance test (CALIPER_ACCEPTANCE_PYTHON).
if(NOT WIN32 AND CALIPER_WITH_BUILDER AND _acceptance_python)
    add_test(NAME caliper_instrument_building_acceptance COMMAND "${_acceptance_python}"
        "${CMAKE_CURRENT_SOURCE_DIR}/instrument_building/driver.py"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_CURRENT_BINARY_DIR}/instrument-building-work"
        --capture-dir "${CMAKE_CURRENT_BINARY_DIR}/instrument-building-captures")
    set_tests_properties(caliper_instrument_building_acceptance PROPERTIES LABELS "instrument_building;acceptance"
        TIMEOUT 0 SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")
endif()

# The acceptance test of hosted runs (design/hosted-runs.md): the hidden app with no script, and caliper-mcp as a
# child. tests/hosted_runs/driver.py runs tests/hosted_runs/transcript.jsonl through the MCP tools: the model runner starts
# tests/hosted_runs/train.py as a managed run, forks it, draws both loss curves, stops both, starts and stops
# tests/hosted_runs/infer.py, and checks by pid that no child process is left. It exits 77 where the app, Metal or
# torch is missing. It uses the Python of the instrument acceptance test (CALIPER_ACCEPTANCE_PYTHON).
if(NOT WIN32 AND CALIPER_WITH_BUILDER AND _acceptance_python)
    add_test(NAME caliper_hosted_runs_acceptance COMMAND "${_acceptance_python}" "${CMAKE_CURRENT_SOURCE_DIR}/hosted_runs/driver.py"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_CURRENT_BINARY_DIR}/hosted-runs-work")
    set_tests_properties(caliper_hosted_runs_acceptance PROPERTIES LABELS "hosted_runs;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")
endif()

# The acceptance test of GPU programs (design/gpu-programs.md): the hidden app with no script, and caliper-mcp as a
# child. tests/gpu_programs/driver.py runs tests/gpu_programs/transcript.jsonl through the MCP tools: the model runner
# starts tests/gpu_programs/train.py as a managed run, the agent's WGSL programs (the .wgsl files beside it) run in the
# script on its live tensors, the driver captures the scene and image panels, refuses a writable input, stops a
# program over its time limit, drives a toggle bound to an intervention, and compares the SHA-256 of the app,
# caliper-mcp and the Python package before and after. It exits 77 where the app, Metal, torch, the native network
# sender, the producer module or the WGSL compiler library is missing, and prints the reason. The producer module
# and the compiler library need CALIPER_BUILD_PYTHON=ON and CALIPER_WGSL_FROM_SOURCE=ON (or a prebuilt library), and
# the built modules in python/caliper. It uses the Python of the instrument acceptance test
# (CALIPER_ACCEPTANCE_PYTHON).
if(NOT WIN32 AND CALIPER_WITH_BUILDER AND _acceptance_python)
    add_test(NAME caliper_gpu_programs_acceptance COMMAND "${_acceptance_python}" "${CMAKE_CURRENT_SOURCE_DIR}/gpu_programs/driver.py"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_CURRENT_BINARY_DIR}/gpu-programs-work"
        --capture-dir "${CMAKE_CURRENT_BINARY_DIR}/gpu-programs-captures")
    set_tests_properties(caliper_gpu_programs_acceptance PROPERTIES LABELS "gpu_programs;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")
endif()

# The path of a piece with both halves (design/programmable-graphics.md): the hidden app and caliper-mcp as above,
# with the training script of the GPU programs test. tests/piece_path/driver.py writes a workspace piece, creates its
# instance in a scene panel, and checks that the script runs its derive pass on the live weight, that program_read
# gives the published elements from the app's step history, that the draw half draws them, and that selection_set
# marks a picked item. It exits 77 only when the machine has no Metal device or the Python modules caliper._netio and
# caliper._producer are not built, and its last line names which; anything else that is missing fails it.
if(NOT WIN32 AND CALIPER_WITH_BUILDER AND _acceptance_python)
    add_test(NAME caliper_piece_path_acceptance COMMAND "${_acceptance_python}" "${CMAKE_CURRENT_SOURCE_DIR}/piece_path/driver.py"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_CURRENT_BINARY_DIR}/piece-path-work"
        --capture-dir "${CMAKE_CURRENT_BINARY_DIR}/piece-path-captures")
    set_tests_properties(caliper_piece_path_acceptance PROPERTIES LABELS "pieces;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")
endif()

# The MNIST agent instrument and first-layer filter intervention acceptance test: drives the hidden
# app through caliper-mcp on python/caliper/examples/mnist.py, builds a GPU confusion matrix heatmap and a
# paginated misclassified digits scene (image_grid@1), switches off one first-layer conv1 filter
# through caliper.watch's published intervention points, verifies per-digit accuracy shifts and
# recovers on clear, and saves visible-size before/after captures. Exits 77 when Metal or a
# required runtime module is unavailable.
if(NOT WIN32 AND CALIPER_WITH_BUILDER AND _acceptance_python)
    add_test(NAME caliper_mnist_agent_acceptance COMMAND "${_acceptance_python}"
        "${CMAKE_SOURCE_DIR}/tests/acceptance/agent_instrument.py"
        "${CMAKE_CURRENT_BINARY_DIR}/mnist-agent-captures"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_CURRENT_BINARY_DIR}/mnist-agent-work" --ctest)
    set_tests_properties(caliper_mnist_agent_acceptance PROPERTIES LABELS "mnist;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")

    add_test(NAME caliper_mnist_ui_piece_acceptance COMMAND "${_acceptance_python}"
        "${CMAKE_SOURCE_DIR}/tests/acceptance/ui_piece_instrument.py"
        "${CMAKE_CURRENT_BINARY_DIR}/mnist-ui-piece-captures"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_CURRENT_BINARY_DIR}/mnist-ui-piece-work" --ctest)
    set_tests_properties(caliper_mnist_ui_piece_acceptance PROPERTIES LABELS "mnist;ui;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")

    add_test(NAME caliper_class_separation_acceptance COMMAND "${_acceptance_python}"
        "${CMAKE_SOURCE_DIR}/tests/acceptance/class_separation_instrument.py"
        "${CMAKE_CURRENT_BINARY_DIR}/class-separation-captures"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_CURRENT_BINARY_DIR}/class-separation-work" --ctest)
    set_tests_properties(caliper_class_separation_acceptance PROPERTIES LABELS "mnist;ui;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")

    # Two real runs, one of 4,400 steps.
    add_test(NAME caliper_chart_history_acceptance COMMAND "${_acceptance_python}"
        "${CMAKE_SOURCE_DIR}/tests/acceptance/chart_history.py"
        "${CMAKE_CURRENT_BINARY_DIR}/chart-history-captures"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_CURRENT_BINARY_DIR}/chart-history-work" --ctest)
    set_tests_properties(caliper_chart_history_acceptance PROPERTIES LABELS "mnist;ui;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")

    add_test(NAME caliper_demo_run_again_acceptance COMMAND "${_acceptance_python}"
        "${CMAKE_SOURCE_DIR}/tests/acceptance/demo_run_again.py"
        "${CMAKE_CURRENT_BINARY_DIR}/demo-run-again-captures"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_CURRENT_BINARY_DIR}/demo-run-again-work" --ctest)
    set_tests_properties(caliper_demo_run_again_acceptance PROPERTIES LABELS "mnist;ui;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")

    add_test(NAME caliper_browser_run_again_acceptance COMMAND "${_acceptance_python}"
        "${CMAKE_SOURCE_DIR}/tests/acceptance/demo_run_again.py"
        "${CMAKE_CURRENT_BINARY_DIR}/browser-run-again-captures"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_CURRENT_BINARY_DIR}/browser-run-again-work" --ctest --browser)
    set_tests_properties(caliper_browser_run_again_acceptance PROPERTIES LABELS "mnist;ui;web;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")

    add_test(NAME caliper_finished_stock_acceptance COMMAND "${_acceptance_python}"
        "${CMAKE_SOURCE_DIR}/tests/acceptance/finished_stock.py"
        "${CMAKE_CURRENT_BINARY_DIR}/finished-stock-captures"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>"
        --work "${CMAKE_CURRENT_BINARY_DIR}/finished-stock-work" --ctest)
    set_tests_properties(caliper_finished_stock_acceptance PROPERTIES LABELS "mnist;ui;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")

    add_test(NAME caliper_finished_stock_early_acceptance COMMAND "${_acceptance_python}"
        "${CMAKE_SOURCE_DIR}/tests/acceptance/finished_stock.py"
        "${CMAKE_CURRENT_BINARY_DIR}/finished-stock-early-captures"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>"
        --work "${CMAKE_CURRENT_BINARY_DIR}/finished-stock-early-work" --early-finish --ctest)
    set_tests_properties(caliper_finished_stock_early_acceptance PROPERTIES LABELS "mnist;ui;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")

    # The M17 demo script (docs/builder/saved-instruments.md): a copy of Class Separation with a hand
    # edit and two agent turns, undo history across a clean SIGTERM restart, save, rename and remove,
    # and the C++ MNIST instrument in its own host process ended from outside.
    # Use the Class Separation driver's 240 s limit for test work. The 300 s CTest cap also covers
    # Python startup and process cleanup.
    add_test(NAME caliper_m17_demo_acceptance COMMAND "${_acceptance_python}"
        "${CMAKE_SOURCE_DIR}/tests/acceptance/m17_demo.py"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_CURRENT_BINARY_DIR}/m17-demo-work" --instruments "${CMAKE_BINARY_DIR}/instruments"
        --limit-s 240)
    set_tests_properties(caliper_m17_demo_acceptance PROPERTIES LABELS "mnist;acceptance" TIMEOUT 0
        SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")

    # The packaged-app acceptance builds no wheel: it runs only when the cache names a staged Caliper.app
    # with its wheel, or a prebuilt wheel to stage beside the build's Caliper.app.
    set(CALIPER_PACKAGED_STAGED "" CACHE PATH "A staged Caliper.app that holds its caliper wheel, for the packaged-app acceptance")
    set(CALIPER_PACKAGED_WHEEL "" CACHE FILEPATH "A prebuilt caliper wheel for the packaged-app acceptance")
    if(APPLE AND CALIPER_PACKAGED_STAGED)
        add_test(NAME caliper_stroke_evidence_live_pen_acceptance COMMAND "${_acceptance_python}" -B
            "${CMAKE_SOURCE_DIR}/tests/acceptance/stroke_evidence_live_pen.py"
            "${CMAKE_CURRENT_BINARY_DIR}/stroke-live-captures"
            --staged "${CALIPER_PACKAGED_STAGED}"
            --work "${CMAKE_CURRENT_BINARY_DIR}/stroke-live-work" --ctest)
        set_tests_properties(caliper_stroke_evidence_live_pen_acceptance PROPERTIES
            LABELS "mnist;ui;acceptance" RESOURCE_LOCK "gpu;mnist" SKIP_RETURN_CODE 77 TIMEOUT 0)
    endif()
    if(CALIPER_PACKAGED_STAGED)
        set(_eval_reply_package --staged "${CALIPER_PACKAGED_STAGED}")
    elseif(CALIPER_PACKAGED_WHEEL)
        set(_eval_reply_package --wheel "${CALIPER_PACKAGED_WHEEL}")
    else()
        set(_eval_reply_package "")
    endif()
    if(_eval_reply_package)
        add_test(NAME caliper_eval_reply_acceptance COMMAND "${_acceptance_python}"
            "${CMAKE_SOURCE_DIR}/tests/acceptance/eval_reply.py"
            "${CMAKE_CURRENT_BINARY_DIR}/eval-reply-captures"
            --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" ${_eval_reply_package}
            --work "${CMAKE_CURRENT_BINARY_DIR}/eval-reply-work" --ctest)
        set_tests_properties(caliper_eval_reply_acceptance PROPERTIES LABELS "mnist;ui;acceptance" TIMEOUT 0
            SKIP_RETURN_CODE 77 RESOURCE_LOCK "gpu;mnist")
    endif()
endif()

if(TARGET mnist_train)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        set(_mnist_smoke_have_embed OFF)
        if((APPLE OR WIN32) AND TARGET Caliper::Embed)
            set(_mnist_smoke_have_embed ON)
        endif()
        set(_mnist_smoke_apple OFF)
        if(APPLE)
            set(_mnist_smoke_apple ON)
        endif()
        add_test(NAME caliper_mnist_cpp_smoke COMMAND "${CMAKE_COMMAND}"
            "-DEXE=$<TARGET_FILE:mnist_train>"
            "-DDATA_DIR=${CMAKE_BINARY_DIR}/mnist_cpp_smoke_data"
            "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/mnist-cpp-smoke-work"
            "-DPYTHON=${Python3_EXECUTABLE}"
            "-DHAVE_EMBED=${_mnist_smoke_have_embed}"
            "-DAPPLE=${_mnist_smoke_apple}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/mnist_cpp_smoke.cmake")
        set_tests_properties(caliper_mnist_cpp_smoke PROPERTIES
            LABELS "cpp;mnist;torch"
            TIMEOUT 0
            RUN_SERIAL TRUE
            RESOURCE_LOCK "gpu")
    endif()
endif()

# The tests of programmable graphics (design/programmable-graphics.md), each
# in its own folder with its own CMakeLists.txt once it exists: the acceptance
# test, the match of points@1 with the built-in draw, and the pixel
# comparison of the app and the browser module.
foreach(_caliper_pg_dir programmable_graphics points_match draw_parity surface_match
        lines_match arrows_match path_match image_match depth_match segmentation_match
        boxes_match mesh_match frustum_match interp_pieces)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_caliper_pg_dir}/CMakeLists.txt")
        add_subdirectory(${_caliper_pg_dir})
    endif()
endforeach()

# Built-in demo discovery, workspace materialization, the start screen's missing-feature
# offer and its recent projects (src/host/demo_workspace.h, src/host/pages/landing_screen.h,
# src/host/pages/recent_projects.h), headless with no GPU.
add_executable(caliper_demo_workspace_tests
    test_main.cpp
    test_demo_workspace.cpp
    test_recent_projects.cpp
    test_event_log.cpp
    ${CMAKE_SOURCE_DIR}/src/host/pages/landing_screen.cpp
    ${CMAKE_SOURCE_DIR}/src/host/pages/recent_projects.cpp
    ${CMAKE_SOURCE_DIR}/src/host/pages/app_icon.cpp
)
target_include_directories(caliper_demo_workspace_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host ${THIRD_PARTY_DIR}/stb)
target_link_libraries(caliper_demo_workspace_tests PRIVATE
    doctest::doctest libcaliper caliper_sternbild_ui caliper::sdk caliper_test_run_marker)
target_compile_definitions(caliper_demo_workspace_tests PRIVATE
    CALIPER_TEST_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
set_target_properties(caliper_demo_workspace_tests PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
add_test(NAME caliper_demo_workspace_tests COMMAND caliper_demo_workspace_tests)
set_tests_properties(caliper_demo_workspace_tests PROPERTIES
    LABELS "unit;landing"
    TIMEOUT 0
    ENVIRONMENT "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_demo_workspace_tests")

# caliper_cpp_install: install the unified Caliper C++ package (`--component cpp`)
# alone into an isolated prefix, verify its layout and relocatability, and build
# and run standalone out-of-tree consumers for Caliper::Caliper (`sending_only`)
# and Caliper::Embed (`with_embed`, on macOS and Windows).
set(CALIPER_CPP_PROBE_DIR "${CMAKE_BINARY_DIR}/cpp-probe" CACHE PATH
    "Work folder of the caliper_cpp_install test")
if((APPLE OR WIN32) AND TARGET caliper_embed)
    set(_cpp_probe_with_embed ON)
else()
    set(_cpp_probe_with_embed OFF)
endif()
set(_cpp_probe_extra "")
if(APPLE)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        list(APPEND _cpp_probe_extra "-DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}")
    endif()
    if(CMAKE_OSX_DEPLOYMENT_TARGET)
        list(APPEND _cpp_probe_extra "-DMACOS_MIN=${CMAKE_OSX_DEPLOYMENT_TARGET}")
    else()
        list(APPEND _cpp_probe_extra "-DMACOS_MIN=14.0")
    endif()
endif()
add_test(NAME caliper_cpp_install COMMAND "${CMAKE_COMMAND}"
    "-DCALIPER_BUILD_DIR=${CMAKE_BINARY_DIR}"
    "-DCALIPER_SOURCE_DIR=${CMAKE_SOURCE_DIR}"
    "-DWORK_DIR=${CALIPER_CPP_PROBE_DIR}"
    "-DEXPECT_VERSION=${CALIPER_VERSION_CPP_PACKAGE}"
    "-DGENERATOR=${CMAKE_GENERATOR}"
    "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
    "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
    "-DBUILD_TYPE=$<CONFIG>"
    "-DEXE_SUFFIX=${CMAKE_EXECUTABLE_SUFFIX}"
    "-DWITH_EMBED=${_cpp_probe_with_embed}"
    ${_cpp_probe_extra}
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cpp_install/run.cmake")
set_tests_properties(caliper_cpp_install PROPERTIES LABELS "cpp;install" TIMEOUT 0
    RESOURCE_LOCK "cmake_install;gpu"
    SKIP_REGULAR_EXPRESSION "headless run skipped: no GPU")
unset(_cpp_probe_with_embed)
unset(_cpp_probe_extra)

foreach(_mixed_test caliper_tests caliper_ui_tests caliper_ui_soak_tests)
    caliper_nightly_cases(${_mixed_test})
endforeach()
if(APPLE)
    caliper_nightly_cases(caliper_gfx_tests)
    caliper_nightly_cases(caliper_gfx_views_tests)
endif()

if(NOT CALIPER_WITH_BUILDER AND (APPLE OR WIN32))
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME caliper_no_builder_project
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_no_builder_project.py $<TARGET_FILE:caliper>)
        set_tests_properties(caliper_no_builder_project PROPERTIES LABELS "landing" TIMEOUT 0 RESOURCE_LOCK gpu
            SKIP_REGULAR_EXPRESSION "run skipped: no GPU")
    endif()
endif()
