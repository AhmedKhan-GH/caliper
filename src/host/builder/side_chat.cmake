# The side chat (src/host/builder/side_chat.h, design/acp-integration.md),
# included from the top-level CMakeLists.txt after the widget surface. Built
# only with CALIPER_WITH_BUILDER.
#
#   caliper_side_chat        the conversation as data, the agents and their
#                            launch, the handoff draft, the state machine over
#                            AcpClient, the layout and the view (chat_view.cpp,
#                            the ImGui side, with no AcpClient code)
#   caliper-chat-shot        a development tool, not installed: the dashboard
#                            drawn by the blueprint runtime beside the side chat,
#                            driven by a scripted agent through a session, the
#                            app's API server and caliper-mcp, a PNG at each
#                            state
#   caliper_chat_stub_agent  a test program: an ACP agent with scripted turns
#                            that drive Caliper through the caliper-mcp it is
#                            handed, and exits on cue
#   caliper_side_chat_tests  ctest caliper_side_chat (headless: the state
#                            machine against the stub agents, the launch, the
#                            handoff and the layout) and caliper_side_chat_gpu
#                            (caliper-chat-shot as a process)
if(NOT TARGET caliper_widget_surface OR NOT TARGET caliper_api_session OR NOT TARGET caliper-mcp)
    return()
endif()

set(_chat_dir ${CMAKE_SOURCE_DIR}/src/host/builder)
add_library(caliper_side_chat STATIC
    ${_chat_dir}/chat_conversation.cpp
    ${_chat_dir}/side_chat.cpp
    ${_chat_dir}/side_chat_agents.cpp
    ${_chat_dir}/side_chat_layout.cpp
    ${_chat_dir}/chat_view.cpp
    ${_chat_dir}/chat_markdown.cpp)
target_include_directories(caliper_side_chat PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_side_chat PUBLIC caliper_widget_surface caliper_builder_acp caliper_builder_commands)
# A development build finds caliper-mcp in its build tree when it is not
# beside the executable (find_caliper_mcp()); packaging puts it beside.
if(NOT CALIPER_PACKAGE_BUILD)
    target_compile_definitions(caliper_side_chat PRIVATE CALIPER_MCP_BUILD_PATH="$<TARGET_FILE:caliper-mcp>")
endif()
add_dependencies(caliper_side_chat caliper-mcp)
set_target_properties(caliper_side_chat PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(NOT MSVC)
    target_compile_options(caliper_side_chat PRIVATE -Wall -Wextra)
endif()

# The app's pane (chat_pane.cpp, compiled by the caliper target itself as
# blueprint_page.cpp is) draws this component.
if(TARGET caliper)
    target_link_libraries(caliper PRIVATE caliper_side_chat)
endif()

if(NOT WIN32)
    add_executable(caliper-chat-shot ${_chat_dir}/chat_shot_main.cpp)
    target_link_libraries(caliper-chat-shot PRIVATE caliper_side_chat caliper_api_session)
    set_target_properties(caliper-chat-shot PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    caliper_blueprint_runtime_fonts(caliper-chat-shot)
    target_compile_definitions(caliper-chat-shot PRIVATE CALIPER_MCP_EXE="$<TARGET_FILE:caliper-mcp>")
endif()

if(BUILD_TESTS AND TARGET doctest::doctest AND NOT WIN32)
    add_executable(caliper_chat_stub_agent ${_chat_dir}/tests/chat_stub_agent.cpp)
    target_link_libraries(caliper_chat_stub_agent PRIVATE caliper_builder_acp nlohmann_json::nlohmann_json)
    set_target_properties(caliper_chat_stub_agent PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

    add_executable(caliper_side_chat_tests
        ${_chat_dir}/tests/test_main.cpp
        ${_chat_dir}/tests/test_side_chat.cpp
        ${_chat_dir}/tests/test_side_chat_launch.cpp
        ${_chat_dir}/tests/test_side_chat_layout.cpp
        ${_chat_dir}/tests/test_chat_markdown.cpp
        ${_chat_dir}/tests/test_chat_view.cpp
        ${_chat_dir}/tests/test_chat_shot.cpp)
    target_link_libraries(caliper_side_chat_tests PRIVATE caliper_side_chat caliper_api_session doctest::doctest
        caliper_builder_duckdb)
    target_include_directories(caliper_side_chat_tests PRIVATE ${THIRD_PARTY_DIR}/stb
        ${CMAKE_SOURCE_DIR}/src/host/blueprint_runtime/tests)
    target_compile_definitions(caliper_side_chat_tests PRIVATE
        CALIPER_BLUEPRINT_FIXTURES="${CMAKE_SOURCE_DIR}/src/builder/blueprint/tests/fixtures"
        CALIPER_CHAT_FIXTURES="${_chat_dir}/tests/fixtures"
        CALIPER_BLUEPRINT_TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}/side-chat-test-tmp"
        CALIPER_CHAT_SHOT_EXE="$<TARGET_FILE:caliper-chat-shot>"
        CALIPER_MCP_EXE="$<TARGET_FILE:caliper-mcp>"
        CALIPER_ACP_STUB_AGENT="$<TARGET_FILE:caliper_acp_stub_agent>"
        CALIPER_CHAT_STUB_AGENT="$<TARGET_FILE:caliper_chat_stub_agent>"
        # caliper-agent as the chat's custom agent, from the source; its cases
        # are skipped without an interpreter that has its dependencies.
        CALIPER_BUILDER_TEST_PYTHON="${CALIPER_BUILDER_TEST_PYTHON}"
        CALIPER_AGENT_SOURCE="${CMAKE_SOURCE_DIR}/python")
    set_target_properties(caliper_side_chat_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_dependencies(caliper_side_chat_tests caliper-chat-shot caliper-mcp caliper_acp_stub_agent caliper_chat_stub_agent)
    # Headless: the state machine against the stub agents, the launch, the
    # handoff draft, the layout, and the view drawn from a snapshot.
    add_test(NAME caliper_side_chat COMMAND caliper_side_chat_tests --test-suite-exclude=gpu)
    # Offscreen: caliper-chat-shot as a process, the scenario's conversation
    # and the panel the agent added through the command layer.
    add_test(NAME caliper_side_chat_gpu COMMAND caliper_side_chat_tests --test-suite=gpu)
    set_tests_properties(caliper_side_chat caliper_side_chat_gpu PROPERTIES LABELS "builder;chat")
    set_tests_properties(caliper_side_chat PROPERTIES TIMEOUT 240)
    set_tests_properties(caliper_side_chat_gpu PROPERTIES TIMEOUT 300 RESOURCE_LOCK gpu)
    # No test of the chat may reach a model or an agent off this machine; the
    # agents here are the stubs, and the switch keeps caliper-agent offline.
    set_tests_properties(caliper_side_chat caliper_side_chat_gpu PROPERTIES ENVIRONMENT "CALIPER_AGENT_OFFLINE=1")
endif()

# The side chat in the app (chat_pane.cpp, which the caliper target compiles
# itself), headless over a real AppSession and a headless ImGui context, and
# in the hidden app with the stub agents (POSIX):
#   ctest caliper_chat_pane       the settings, the toggle and ⌘L, the column,
#                                 Ask in chat, the approval row, the API line
#   ctest caliper_side_chat_app   the blueprint page's turn with the cards and Ask in
#                                 chat, and the acceptance case on a live stream
if(BUILD_TESTS AND TARGET doctest::doctest AND NOT WIN32 AND TARGET caliper)
    add_executable(caliper_chat_pane_tests
        ${_chat_dir}/tests/test_main.cpp
        ${_chat_dir}/tests/test_chat_pane.cpp
        ${_chat_dir}/tests/test_chat_app.cpp
        ${_chat_dir}/chat_pane.cpp
        ${_chat_dir}/app_session.cpp)
    target_link_libraries(caliper_chat_pane_tests PRIVATE caliper_side_chat caliper_api_session caliper_host_lib
        doctest::doctest caliper_builder_duckdb)
    target_include_directories(caliper_chat_pane_tests PRIVATE ${CMAKE_SOURCE_DIR}/src/host ${THIRD_PARTY_DIR}/stb)
    target_compile_definitions(caliper_chat_pane_tests PRIVATE
        CALIPER_BLUEPRINT_TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}/chat-pane-test-tmp"
        CALIPER_ACP_STUB_AGENT="$<TARGET_FILE:caliper_acp_stub_agent>"
        CALIPER_CHAT_STUB_AGENT="$<TARGET_FILE:caliper_chat_stub_agent>")
    set_target_properties(caliper_chat_pane_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    caliper_blueprint_runtime_fonts(caliper_chat_pane_tests)
    add_dependencies(caliper_chat_pane_tests caliper caliper-mcp caliper_acp_stub_agent caliper_chat_stub_agent)
    add_test(NAME caliper_chat_pane COMMAND caliper_chat_pane_tests --test-suite-exclude=app)
    set(_chat_app_env "CALIPER_AGENT_OFFLINE=1;CALIPER_TEST_CALIPER_EXE=$<TARGET_FILE:caliper>")
    if(APPLE AND TARGET caliper_net)
        # caliper-attention-producer is defined later, under the same condition.
        add_dependencies(caliper_chat_pane_tests caliper-attention-producer)
        list(APPEND _chat_app_env "CALIPER_TEST_PRODUCER_EXE=$<TARGET_FILE:caliper-attention-producer>"
            "CALIPER_TEST_INSTRUMENTS=${CMAKE_BINARY_DIR}/instruments")
    endif()
    add_test(NAME caliper_side_chat_app COMMAND caliper_chat_pane_tests --test-suite=app)
    set_tests_properties(caliper_chat_pane PROPERTIES LABELS "builder;chat" TIMEOUT 240
        ENVIRONMENT "CALIPER_AGENT_OFFLINE=1")
    set_tests_properties(caliper_side_chat_app PROPERTIES LABELS "builder;chat;cli" TIMEOUT 500 COST 59
        RESOURCE_LOCK gpu ENVIRONMENT "${_chat_app_env}" SKIP_REGULAR_EXPRESSION "caliper_side_chat_app skipped")
endif()
