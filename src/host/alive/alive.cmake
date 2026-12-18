# Live interface layer and launch log (src/host/alive/):
#   caliper_alive         the eight behavioral live-interface and launch-log modules
#                         plus Sternbild Dear ImGui chrome widgets
#   caliper-alive-shot    offscreen screenshot tool rendering all eight scenarios
#                         as PNGs without opening any visible window
#   caliper_alive_tests   ctest caliper_alive (behavioral unit tests, Python
#                         subprocess integration, and headless ImGui render tests)
#                         and caliper_alive_shot (offscreen GPU capture check)
if(NOT TARGET caliper_blueprint_runtime OR NOT TARGET caliper_side_chat)
    return()
endif()

set(_alive_dir ${CMAKE_SOURCE_DIR}/src/host/alive)
add_library(caliper_alive STATIC
    ${_alive_dir}/heartbeat.cpp
    ${_alive_dir}/freshness.cpp
    ${_alive_dir}/tab_activity.cpp
    ${_alive_dir}/run_sparkline.cpp
    ${_alive_dir}/agent_presence.cpp
    ${_alive_dir}/connection_pill.cpp
    ${_alive_dir}/launch_log.cpp
    ${_alive_dir}/reason_line.cpp
    ${_alive_dir}/alive_ui.cpp
    ${_alive_dir}/alive_host.cpp)
target_include_directories(caliper_alive PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
target_compile_definitions(caliper_alive PUBLIC CALIPER_WITH_ALIVE=1)
target_link_libraries(caliper_alive PUBLIC caliper_blueprint_runtime caliper_side_chat caliper_builder_session
                                   PRIVATE caliper_catalog_providers)
set_target_properties(caliper_alive PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(NOT MSVC)
    target_compile_options(caliper_alive PRIVATE -Wall -Wextra)
endif()

if(NOT WIN32)
    add_executable(caliper-alive-shot ${_alive_dir}/alive_shot_main.cpp)
    target_link_libraries(caliper-alive-shot PRIVATE caliper_alive)
    set_target_properties(caliper-alive-shot PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    caliper_blueprint_runtime_fonts(caliper-alive-shot)
endif()

if(BUILD_TESTS AND TARGET doctest::doctest)
    set(_alive_python "${CALIPER_ACCEPTANCE_PYTHON}")
    if(NOT _alive_python)
        set(_alive_python "${CALIPER_BUILDER_TEST_PYTHON}")
    endif()
    add_executable(caliper_alive_tests ${_alive_dir}/tests/test_alive.cpp)
    target_link_libraries(caliper_alive_tests PRIVATE caliper_alive caliper_builder_test_main doctest::doctest)
    target_compile_definitions(caliper_alive_tests PRIVATE
        CALIPER_ALIVE_TEST_PYTHON="${_alive_python}"
        CALIPER_ALIVE_PYTHONPATH="${CMAKE_SOURCE_DIR}/python"
        CALIPER_ALIVE_TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}/alive-test-tmp")
    set_target_properties(caliper_alive_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    set(_alive_test_args)
    if(APPLE OR (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND TARGET caliper_vulkan_backend))
        set(_alive_hub_case "live/net: an orderly hub restart waits for a new producer")
        target_sources(caliper_alive_tests PRIVATE ${CMAKE_SOURCE_DIR}/tests/test_live_net.cpp)
        target_compile_definitions(caliper_alive_tests PRIVATE CALIPER_TEST_ALIVE_NETWORK=1)
        target_link_libraries(caliper_alive_tests PRIVATE libcaliper caliper_net)
        # Keep the normal Alive suite headless without a renderer requirement.
        set(_alive_test_args "--test-case-exclude=${_alive_hub_case}")
        add_test(NAME caliper_alive_hub_restart
                 COMMAND caliper_alive_tests "--test-case=${_alive_hub_case}")
        set_tests_properties(caliper_alive_hub_restart PROPERTIES LABELS "builder;live_session"
            TIMEOUT 0 RESOURCE_LOCK gpu
            ENVIRONMENT "CALIPER_AGENT_OFFLINE=1;CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_alive_hub_restart")
    endif()
    add_test(NAME caliper_alive COMMAND caliper_alive_tests ${_alive_test_args})
    set_tests_properties(caliper_alive PROPERTIES LABELS "builder" TIMEOUT 0
        ENVIRONMENT "CALIPER_AGENT_OFFLINE=1;CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_alive")
    if(TARGET caliper-alive-shot)
        add_test(NAME caliper_alive_shot COMMAND caliper-alive-shot --scenario overview
            --out ${CMAKE_CURRENT_BINARY_DIR}/alive-overview-shot.png)
        set_tests_properties(caliper_alive_shot PROPERTIES LABELS "builder" TIMEOUT 0 RESOURCE_LOCK gpu
            ENVIRONMENT "CALIPER_AGENT_OFFLINE=1" SKIP_REGULAR_EXPRESSION "caliper_alive_shot skipped")
    endif()
    if(_alive_python AND EXISTS "${_alive_python}")
        add_test(NAME caliper_launch_stages_py
            COMMAND "${_alive_python}" -m pytest "${CMAKE_SOURCE_DIR}/python/tests/test_launch_stages.py" -q
                -o "cache_dir=${CMAKE_CURRENT_BINARY_DIR}/pytest-cache-launch-stages")
        set_tests_properties(caliper_launch_stages_py PROPERTIES LABELS "builder" TIMEOUT 0
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;CALIPER_AGENT_OFFLINE=1")
    endif()
endif()

if(TARGET caliper)
    target_link_libraries(caliper PRIVATE caliper_alive)
endif()
if(TARGET caliper_builder_pane_tests)
    target_link_libraries(caliper_builder_pane_tests PRIVATE caliper_alive)
endif()
