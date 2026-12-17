# The Linux instrument host process. The targets and the service library follow
# surface.cmake. The child shares each slot as Vulkan memory with an opaque file
# descriptor (shared_surface_linux.h).
set(_surface_dir ${CMAKE_CURRENT_LIST_DIR})
include(${_surface_dir}/arrow.cmake)
add_executable(caliper-instrument-host ${_surface_dir}/child_linux.cpp ${_surface_dir}/shared_surface_linux.cpp)
target_link_libraries(caliper-instrument-host PRIVATE libcaliper caliper_sternbild_ui)
# The same ImGui Vulkan declarations as caliper_vulkan_backend.
target_compile_definitions(caliper-instrument-host PRIVATE IMGUI_IMPL_VULKAN_USE_VOLK)
set_target_properties(caliper-instrument-host PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_sources(caliper PRIVATE ${_surface_dir}/session_linux.cpp ${_surface_dir}/shared_surface_linux.cpp)
if(NOT TARGET caliper_runner)
    target_sources(caliper PRIVATE src/host/runner/child_process_posix.cpp)
endif()
get_target_property(_host_build_rpath caliper BUILD_RPATH)
get_target_property(_host_install_rpath caliper INSTALL_RPATH)
set_target_properties(caliper-instrument-host PROPERTIES BUILD_RPATH "${_host_build_rpath}"
    INSTALL_RPATH "${_host_install_rpath}")
add_dependencies(caliper caliper-instrument-host)

target_sources(caliper_host_lib PRIVATE ${_surface_dir}/data_session.cpp)

add_library(caliper_process_services STATIC
    ${_surface_dir}/arrow_stream.cpp
    ${_surface_dir}/feed_proxy.cpp
    ${_surface_dir}/remote_jobs.cpp
    ${_surface_dir}/service_channel.cpp
    ${_surface_dir}/service_client.cpp
    ${_surface_dir}/service_server.cpp
    ${_surface_dir}/store_proxy.cpp)
target_link_libraries(caliper_process_services PUBLIC libcaliper PRIVATE arrow_static)
target_include_directories(caliper_process_services PRIVATE
    ${apache_arrow_SOURCE_DIR}/cpp/src ${apache_arrow_BINARY_DIR}/src)
target_link_libraries(caliper PRIVATE caliper_process_services)
target_link_libraries(caliper-instrument-host PRIVATE caliper_process_services)

if(TARGET caliper_embed_tests)
    target_sources(caliper_embed_tests PRIVATE ${CMAKE_SOURCE_DIR}/tests/test_service_proxies.cpp)
    target_link_libraries(caliper_embed_tests PRIVATE caliper_process_services arrow_static)
    target_include_directories(caliper_embed_tests PRIVATE
        ${apache_arrow_SOURCE_DIR}/cpp/src ${apache_arrow_BINARY_DIR}/src)
endif()

# The surface transport between two devices and the parent watch of a real
# child. Both need the CUDA-matched GPU, as the other Linux Vulkan tests do.
if(BUILD_TESTS AND CALIPER_TEST_VULKAN_CUDA AND TARGET doctest::doctest)
    add_executable(caliper_instrument_surface_tests
        ${CMAKE_SOURCE_DIR}/tests/test_instrument_surface_linux.cpp
        ${CMAKE_SOURCE_DIR}/tests/test_main.cpp
        ${_surface_dir}/shared_surface_linux.cpp)
    target_link_libraries(caliper_instrument_surface_tests PRIVATE
        doctest::doctest libcaliper caliper_process_services caliper_cuda_storage caliper_test_run_marker)
    target_include_directories(caliper_instrument_surface_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/src/host ${CMAKE_SOURCE_DIR}/tests)
    target_compile_definitions(caliper_instrument_surface_tests PRIVATE IMGUI_IMPL_VULKAN_USE_VOLK
        CALIPER_TEST_INSTRUMENT_HOST="$<TARGET_FILE:caliper-instrument-host>"
        CALIPER_TEST_INSTRUMENTS_DIR="${CMAKE_BINARY_DIR}/instruments")
    set_target_properties(caliper_instrument_surface_tests PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
    add_dependencies(caliper_instrument_surface_tests caliper-instrument-host hello_world)
    add_test(NAME caliper_instrument_surface_tests COMMAND caliper_instrument_surface_tests)
    # The stores of the service lane go to a work folder, never the user's app data. The
    # validation layer also checks synchronization, as for caliper_vulkan_graphics_tests.
    set_tests_properties(caliper_instrument_surface_tests PROPERTIES LABELS gpu RESOURCE_LOCK gpu TIMEOUT 0
        ENVIRONMENT "CALIPER_DATA_DIR=${CMAKE_BINARY_DIR}/tests/app-data/caliper_instrument_surface_tests;VK_LAYER_VALIDATE_SYNC=1;VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true")
endif()
