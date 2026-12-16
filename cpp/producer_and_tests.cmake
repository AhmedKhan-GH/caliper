# Lazy GPU producer shared library (macOS) and Caliper::Caliper / Caliper::Embed tests.
# Included from root CMakeLists.txt after src/host/producer so caliper_producer exists.

if(APPLE AND TARGET caliper_producer AND NOT TARGET caliper_producer_shared)
    set(_producer_symbols
        caliper_producer_abi_version
        caliper_producer_create
        caliper_producer_import
        caliper_producer_release
        caliper_producer_compile
        caliper_producer_prepare
        caliper_producer_rebind
        caliper_producer_run
        caliper_producer_read_output
        caliper_producer_set_params
        caliper_producer_read_status
        caliper_producer_remove
        caliper_producer_destroy
        caliper_producer_reaping
        caliper_producer_error_free
        caliper_producer_compile_derive
        caliper_producer_read_resource
        caliper_producer_buffer_contents
        caliper_producer_buffer_length
    )
    list(TRANSFORM _producer_symbols PREPEND "_" OUTPUT_VARIABLE _producer_macho)
    list(JOIN _producer_macho "\n" _producer_list)
    set(_producer_exports "${CMAKE_BINARY_DIR}/cpp/caliper_producer.exports")
    file(CONFIGURE OUTPUT "${_producer_exports}" CONTENT "${_producer_list}\n")
    list(TRANSFORM _producer_macho PREPEND "LINKER:-u," OUTPUT_VARIABLE _producer_u)

    add_library(caliper_producer_shared SHARED "${CMAKE_SOURCE_DIR}/cpp/src/producer_shared_apple.mm")
    set_source_files_properties("${CMAKE_SOURCE_DIR}/cpp/src/producer_shared_apple.mm"
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(caliper_producer_shared PRIVATE
        caliper_producer
        "-framework Metal"
        "-framework Foundation"
    )
    target_link_options(caliper_producer_shared PRIVATE
        ${_producer_u}
        "LINKER:-exported_symbols_list,${_producer_exports}"
    )
    set_target_properties(caliper_producer_shared PROPERTIES
        OUTPUT_NAME caliper_producer
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/cpp"
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        OBJCXX_STANDARD 17
        OBJCXX_STANDARD_REQUIRED ON
        BUILD_RPATH "@loader_path"
        INSTALL_RPATH "@loader_path"
        LINK_DEPENDS "${_producer_exports}"
    )
    if(TARGET mnist_train)
        add_dependencies(mnist_train caliper_producer_shared)
    endif()
endif()

if(BUILD_TESTS AND EXISTS "${CMAKE_SOURCE_DIR}/cpp/tests/CMakeLists.txt")
    add_subdirectory("${CMAKE_SOURCE_DIR}/cpp/tests" "${CMAKE_BINARY_DIR}/cpp/tests")
endif()

# Linux live textures use the GPU producer's device and CUDA storage targets.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CALIPER_WITH_VULKAN)
    add_subdirectory(src/host/renderer)
endif()
