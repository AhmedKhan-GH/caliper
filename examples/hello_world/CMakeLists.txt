# Hello World: a Caliper instrument, built against an installed Caliper SDK.
#
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=<sdk prefix>
#   cmake --build build
#   ctest --test-dir build
#   caliper dev build/instruments
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.18)
    project(hello_world LANGUAGES CXX)
    find_package(caliper-sdk 0.3.0 CONFIG REQUIRED)
endif()

# The library libhello_world (or hello_world.dll) and its manifest, in build/instruments.
# Add TORCH to link the libtorch the host was built with.
caliper_add_instrument(hello_world
    SOURCES hello_world.cpp
    MANIFEST hello_world.caliper.toml)

# The instrument's own test, on the SDK's fixture host: no window, no host.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    enable_testing()
    add_executable(hello_world_tests tests/test_hello_world.cpp)
    target_link_libraries(hello_world_tests PRIVATE caliper::sdk_testing caliper::ui_stack)
    set_target_properties(hello_world_tests PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
    add_test(NAME hello_world_tests COMMAND hello_world_tests)
    set_tests_properties(hello_world_tests PROPERTIES TIMEOUT 0)
endif()
