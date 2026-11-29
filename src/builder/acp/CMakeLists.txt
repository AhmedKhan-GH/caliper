# The acp module: an Agent Client Protocol client that runs the user's own
# agent as a child process (design/acp-integration.md).
#   caliper_builder_acp   the subprocess helper, the JSON-RPC peer and AcpClient
#   caliper-acp-harness   runs one session headless and prints its transcript
#   caliper_acp_stub_agent, caliper_acp_test_child   test programs
find_package(Threads REQUIRED)

add_library(caliper_builder_acp STATIC
    subprocess.cpp
    fd_io.cpp
    jsonrpc.cpp
    acp_client.cpp
    agents.cpp)
target_include_directories(caliper_builder_acp
    PUBLIC "${CALIPER_BUILDER_INCLUDE_ROOT}"
    PRIVATE "${_caliper_repo_root}/src/host")
target_link_libraries(caliper_builder_acp PUBLIC nlohmann_json::nlohmann_json Threads::Threads)
target_compile_features(caliper_builder_acp PUBLIC cxx_std_17)

add_executable(caliper-acp-harness harness_main.cpp)
target_link_libraries(caliper-acp-harness PRIVATE caliper_builder_acp)

if(BUILD_TESTS)
    add_executable(caliper_acp_stub_agent tests/stub_agent.cpp)
    target_link_libraries(caliper_acp_stub_agent PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
    add_executable(caliper_acp_test_child tests/test_child.cpp)

    set(_acp_test_sources tests/test_agents.cpp tests/test_jsonrpc.cpp)
    if(NOT WIN32)
        # Spawning is POSIX only for now; on Windows the library returns
        # process.unsupported and test_agents.cpp checks that.
        list(APPEND _acp_test_sources tests/test_subprocess.cpp tests/test_acp_client.cpp)
    endif()
    caliper_builder_add_tests(acp SOURCES ${_acp_test_sources} LIBS caliper_builder_acp)
    add_dependencies(caliper_builder_acp_tests caliper_acp_stub_agent caliper_acp_test_child)
    target_compile_definitions(caliper_builder_acp_tests PRIVATE
        CALIPER_ACP_STUB_AGENT="$<TARGET_FILE:caliper_acp_stub_agent>"
        CALIPER_ACP_TEST_CHILD="$<TARGET_FILE:caliper_acp_test_child>")

    if(NOT WIN32)
        # The harness end to end against the stub, as its own ctest.
        caliper_builder_add_tests(acp_harness SOURCES tests/test_harness.cpp LIBS caliper_builder_acp)
        add_dependencies(caliper_builder_acp_harness_tests caliper-acp-harness caliper_acp_stub_agent)
        target_compile_definitions(caliper_builder_acp_harness_tests PRIVATE
            CALIPER_ACP_HARNESS="$<TARGET_FILE:caliper-acp-harness>"
            CALIPER_ACP_STUB_AGENT="$<TARGET_FILE:caliper_acp_stub_agent>")
    endif()
endif()
