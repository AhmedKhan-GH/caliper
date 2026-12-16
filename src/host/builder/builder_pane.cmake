# The WYSIWYG builder pane (src/host/builder/builder_pane.h,
# design/builder-pane.md), included from the top-level CMakeLists.txt after
# the blueprint runtime. Built only with CALIPER_WITH_BUILDER.
#
#   caliper_builder_pane       the pane's state and gestures over a session, its
#                              regions and drop targets as plain rectangles,
#                              its pure helpers and its ImGui side
#   caliper-builder-shot       a development tool, not installed: the pane
#                              driven through its own input on an offscreen
#                              canvas, building the three-panel dashboard by
#                              hand, with a PNG at each named step
#   caliper_builder_pane_tests ctest caliper_builder_pane (headless) and
#                              caliper_builder_pane_gpu (caliper-builder-shot
#                              as a process)
if(NOT TARGET caliper_blueprint_runtime)
    return()
endif()

set(_pane_dir ${CMAKE_SOURCE_DIR}/src/host/builder)

add_library(caliper_imnodes STATIC EXCLUDE_FROM_ALL
    ${CMAKE_SOURCE_DIR}/third_party/imnodes/imnodes.cpp)
target_compile_definitions(caliper_imnodes PRIVATE IMGUI_DEFINE_MATH_OPERATORS)
target_include_directories(caliper_imnodes PUBLIC ${CMAKE_SOURCE_DIR}/third_party/imnodes)
target_link_libraries(caliper_imnodes PUBLIC imgui)
set_target_properties(caliper_imnodes PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(NOT MSVC)
    target_compile_options(caliper_imnodes PRIVATE -Wall -Wextra)
endif()

add_library(caliper_builder_pane STATIC
    ${_pane_dir}/builder_pane.cpp
    ${_pane_dir}/builder_pane_draw.cpp
    ${_pane_dir}/builder_pane_pieces.cpp
    ${_pane_dir}/builder_pane_edits.cpp
    ${_pane_dir}/builder_pane_layout.cpp
    ${_pane_dir}/node_editor_model.cpp
    ${_pane_dir}/node_editor_layout.cpp
    ${_pane_dir}/node_editor_edit.cpp
    ${_pane_dir}/node_editor_live.cpp
    ${_pane_dir}/node_editor_draw.cpp)
target_include_directories(caliper_builder_pane PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_builder_pane PUBLIC caliper_blueprint_runtime caliper_builder_session)
target_link_libraries(caliper_builder_pane PRIVATE caliper_imnodes)
set_target_properties(caliper_builder_pane PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(NOT MSVC)
    target_compile_options(caliper_builder_pane PRIVATE -Wall -Wextra)
endif()

# The blueprint page's layout (blueprint_page_layout.h), which sizes build mode's
# columns as the side chat sizes its own, and the app's links: the caliper
# target compiles blueprint_page.cpp itself.
if(TARGET caliper_side_chat)
    add_library(caliper_blueprint_page_layout STATIC ${_pane_dir}/blueprint_page_layout.cpp)
    target_include_directories(caliper_blueprint_page_layout PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
    target_link_libraries(caliper_blueprint_page_layout PUBLIC caliper_builder_pane caliper_side_chat)
    set_target_properties(caliper_blueprint_page_layout PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    if(TARGET caliper)
        target_link_libraries(caliper PRIVATE caliper_blueprint_page_layout)
    endif()
endif()
if(TARGET caliper)
    target_link_libraries(caliper PRIVATE caliper_builder_pane)
endif()

add_executable(caliper-builder-shot ${_pane_dir}/builder_shot_main.cpp)
target_link_libraries(caliper-builder-shot PRIVATE caliper_builder_pane)
set_target_properties(caliper-builder-shot PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
caliper_blueprint_runtime_fonts(caliper-builder-shot)

if(BUILD_TESTS AND TARGET doctest::doctest)
    add_executable(caliper_builder_pane_tests
        ${_pane_dir}/tests/test_main.cpp
        ${_pane_dir}/tests/test_builder_pane.cpp
        ${_pane_dir}/tests/test_builder_pane_layout.cpp
        ${_pane_dir}/tests/test_builder_shot.cpp)
    # caliper_catalog_providers (added later, with the same session library):
    # the metrics of a real MetricsStore in Sources, grouped by run.
    target_link_libraries(caliper_builder_pane_tests PRIVATE caliper_builder_pane doctest::doctest caliper_builder_duckdb
        caliper_builder_acp caliper_widget_surface caliper_catalog_providers)
    if(TARGET caliper_blueprint_page_layout)
        target_sources(caliper_builder_pane_tests PRIVATE
            ${_pane_dir}/tests/test_blueprint_page_layout.cpp
            ${_pane_dir}/blueprint_page.cpp
            ${_pane_dir}/app_session.cpp
            ${_pane_dir}/chat_pane.cpp
            ${CMAKE_SOURCE_DIR}/src/host/pages/project_loading.cpp
            ${CMAKE_SOURCE_DIR}/src/host/pages/project_tabs.cpp
            ${CMAKE_SOURCE_DIR}/src/host/pages/instrument_actions.cpp
            ${CMAKE_SOURCE_DIR}/src/host/pages/instrument_page.cpp)
        target_link_libraries(caliper_builder_pane_tests PRIVATE caliper_blueprint_page_layout caliper_api_session)
        caliper_blueprint_runtime_fonts(caliper_builder_pane_tests)
    endif()
    if(TARGET caliper AND NOT WIN32)
        target_sources(caliper_builder_pane_tests PRIVATE ${_pane_dir}/tests/test_builder_app.cpp
            ${CMAKE_SOURCE_DIR}/src/host/open_url.cpp)
        if(APPLE)
            target_link_libraries(caliper_builder_pane_tests PRIVATE "-framework CoreServices")
        elseif(TARGET caliper_open_url_linux)
            target_link_libraries(caliper_builder_pane_tests PRIVATE caliper_open_url_linux)
        endif()
        add_dependencies(caliper_builder_pane_tests caliper)
    endif()
    target_include_directories(caliper_builder_pane_tests PRIVATE ${THIRD_PARTY_DIR}/stb
        ${CMAKE_SOURCE_DIR}/src/host/blueprint_runtime/tests)
    target_compile_definitions(caliper_builder_pane_tests PRIVATE
        CALIPER_BLUEPRINT_FIXTURES="${CMAKE_SOURCE_DIR}/src/builder/blueprint/tests/fixtures"
        CALIPER_BLUEPRINT_TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}/builder-pane-test-tmp"
        CALIPER_BUILDER_SHOT_EXE="$<TARGET_FILE:caliper-builder-shot>")
    set_target_properties(caliper_builder_pane_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_dependencies(caliper_builder_pane_tests caliper-builder-shot)
    # Headless: the pane's state and every gesture over a real session, the
    # drop targets, the blueprint text both ways, the regions and the file drop.
    add_test(NAME caliper_builder_pane COMMAND caliper_builder_pane_tests --test-suite-exclude=gpu,app)
    # Offscreen: caliper-builder-shot builds the dashboard by hand as a process.
    add_test(NAME caliper_builder_pane_gpu COMMAND caliper_builder_pane_tests --test-suite=gpu)
    set_tests_properties(caliper_builder_pane caliper_builder_pane_gpu PROPERTIES LABELS "builder;builder_pane")
    # TIMEOUT is a hang guard that stops a stuck test, not a speed bar.
    set_tests_properties(caliper_builder_pane_gpu PROPERTIES TIMEOUT 300 RESOURCE_LOCK gpu)
    set_tests_properties(caliper_builder_pane caliper_builder_pane_gpu PROPERTIES
        ENVIRONMENT "CALIPER_AGENT_OFFLINE=1;CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_builder_pane")
    # Building by hand in the hidden app, from an empty workspace to the saved
    # dashboard opened again from the landing list (POSIX).
    if(TARGET caliper AND NOT WIN32)
        add_test(NAME caliper_builder_app COMMAND caliper_builder_pane_tests --test-suite=app)
        # TIMEOUT is a hang guard that stops a stuck test, not a speed bar.
        set_tests_properties(caliper_builder_app PROPERTIES LABELS "builder;builder_pane;cli" TIMEOUT 400 COST 26
            RESOURCE_LOCK gpu ENVIRONMENT "CALIPER_AGENT_OFFLINE=1;CALIPER_TEST_CALIPER_EXE=$<TARGET_FILE:caliper>"
            SKIP_REGULAR_EXPRESSION "caliper_builder_app skipped")
    endif()

    add_executable(caliper_node_editor_tests
        ${_pane_dir}/tests/test_main.cpp
        ${_pane_dir}/tests/test_node_editor.cpp
        ${_pane_dir}/tests/test_node_editor_live.cpp)
    target_link_libraries(caliper_node_editor_tests PRIVATE caliper_builder_pane caliper_imnodes doctest::doctest
        caliper_builder_duckdb)
    target_include_directories(caliper_node_editor_tests PRIVATE ${THIRD_PARTY_DIR}/stb)
    target_compile_definitions(caliper_node_editor_tests PRIVATE
        CALIPER_BLUEPRINT_FIXTURES="${CMAKE_SOURCE_DIR}/src/builder/blueprint/tests/fixtures"
        CALIPER_MNIST_DIR="${CMAKE_SOURCE_DIR}/examples/mnist"
        CALIPER_MNIST_INSTRUMENTS="${CMAKE_SOURCE_DIR}/examples/mnist/instruments"
        CALIPER_NODE_EDITOR_TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}/node-editor-test-tmp")
    set_target_properties(caliper_node_editor_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    if(NOT MSVC)
        target_compile_options(caliper_node_editor_tests PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME caliper_node_editor COMMAND caliper_node_editor_tests)
    set_tests_properties(caliper_node_editor PROPERTIES LABELS "builder;builder_pane;node_editor"
        ENVIRONMENT "CALIPER_AGENT_OFFLINE=1;CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_node_editor")

    if(NOT WIN32 AND TARGET caliper AND TARGET caliper-mcp)
        set(_node_editor_python "${CALIPER_ACCEPTANCE_PYTHON}")
        if(NOT _node_editor_python AND CALIPER_BUILDER_TEST_PYTHON)
            set(_node_editor_python "${CALIPER_BUILDER_TEST_PYTHON}")
        endif()
        if(NOT _node_editor_python)
            find_package(Python3 COMPONENTS Interpreter QUIET)
            if(Python3_FOUND)
                set(_node_editor_python "${Python3_EXECUTABLE}")
            endif()
        endif()
        if(_node_editor_python)
            add_test(NAME caliper_node_editor_mnist_acceptance
                COMMAND "${_node_editor_python}"
                    "${_pane_dir}/tests/node_editor_mnist_acceptance.py"
                    "${CMAKE_CURRENT_BINARY_DIR}/node-editor-mnist-captures"
                    --app "$<TARGET_FILE:caliper>"
                    --mcp "$<TARGET_FILE:caliper-mcp>"
                    --python "${_node_editor_python}"
                    --work "${CMAKE_CURRENT_BINARY_DIR}/node-editor-mnist-work"
                    --ctest)
            set_tests_properties(caliper_node_editor_mnist_acceptance PROPERTIES
                LABELS "mnist;builder_pane;node_editor;acceptance"
                TIMEOUT 300
                SKIP_RETURN_CODE 77
                RESOURCE_LOCK "gpu;mnist")
        endif()
    endif()
endif()
