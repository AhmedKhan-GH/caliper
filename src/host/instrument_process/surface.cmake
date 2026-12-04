set(_surface_dir ${CMAKE_CURRENT_LIST_DIR})
include(${_surface_dir}/arrow.cmake)
add_executable(caliper-instrument-host ${_surface_dir}/child.mm ${_surface_dir}/shared_surface.mm)
target_link_libraries(caliper-instrument-host PRIVATE libcaliper caliper_sternbild_ui "-framework IOSurface")
target_sources(caliper PRIVATE ${_surface_dir}/session.mm ${_surface_dir}/shared_surface.mm)
target_link_libraries(caliper PRIVATE "-framework IOSurface")
set_source_files_properties(${_surface_dir}/child.mm ${_surface_dir}/shared_surface.mm
    ${_surface_dir}/session.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
set_target_properties(caliper-instrument-host PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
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
