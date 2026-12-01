# Caliper C++ Sending Library (Caliper::Caliper) and optional lazy GPU producer
# runtime (libcaliper_producer.dylib on macOS).

add_library(caliper_cpp SHARED
    src/tensor_ops.cpp
    src/local_shm.cpp
    src/scene_packer.cpp
    src/controls_state.cpp
    src/program_runtime.cpp
    src/session_impl.cpp
    ${CMAKE_SOURCE_DIR}/src/host/sha256.cpp
)
add_library(Caliper::Caliper ALIAS caliper_cpp)

target_include_directories(caliper_cpp
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include/caliper-cpp>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/src/host
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/sdk/include
        ${CMAKE_SOURCE_DIR}/src
)

target_compile_features(caliper_cpp PUBLIC cxx_std_17)
target_compile_definitions(caliper_cpp PRIVATE CALIPER_CPP_EXPORTS)
target_link_libraries(caliper_cpp PRIVATE caliper_net caliper_app_paths)
if(UNIX)
    target_link_libraries(caliper_cpp PRIVATE ${CMAKE_DL_LIBS})
endif()
if(MSVC)
    target_compile_options(caliper_cpp PRIVATE /W3 /wd4251 /wd4275)
endif()

set_target_properties(caliper_cpp PROPERTIES
    OUTPUT_NAME caliper_cpp
    EXPORT_NAME Caliper
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
if(APPLE)
    set_target_properties(caliper_cpp PROPERTIES
        BUILD_RPATH "@loader_path"
        INSTALL_RPATH "@loader_path"
    )
elseif(UNIX)
    set_target_properties(caliper_cpp PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
endif()

# Lazy GPU producer runtime (loaded via dlopen from caliper_cpp only when a
# PROGRAM arrives). Links Metal and Foundation privately inside its own dylib
# so libcaliper_cpp.dylib stays completely GPU- and window-framework-free.
if(APPLE AND TARGET caliper_producer)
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
    set(_producer_exports "${CMAKE_CURRENT_BINARY_DIR}/caliper_producer.exports")
    file(CONFIGURE OUTPUT "${_producer_exports}" CONTENT "${_producer_list}\n")
    list(TRANSFORM _producer_macho PREPEND "LINKER:-u," OUTPUT_VARIABLE _producer_u)

    add_library(caliper_producer_shared SHARED src/producer_shared_apple.mm)
    set_source_files_properties(src/producer_shared_apple.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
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
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        OBJCXX_STANDARD 17
        OBJCXX_STANDARD_REQUIRED ON
        BUILD_RPATH "@loader_path"
        INSTALL_RPATH "@loader_path"
        LINK_DEPENDS "${_producer_exports}"
    )
endif()

# Caliper C++ Embed component (Caliper::Embed): header-only C++17 RAII wrapper
# (cpp/include/caliper/embed.hpp) over caliper_embed and Caliper::Caliper.
# Keep caliper_embed in its existing CaliperEmbedTargets export set so the
# standalone caliper-embed package (caliper_embed_install) stays unchanged.
if(TARGET caliper_embed)
    add_library(caliper_cpp_embed INTERFACE)
    add_library(Caliper::Embed ALIAS caliper_cpp_embed)
    target_include_directories(caliper_cpp_embed INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include/caliper-cpp>
    )
    target_link_libraries(caliper_cpp_embed INTERFACE
        caliper_embed
        Caliper::Caliper
    )
    target_compile_features(caliper_cpp_embed INTERFACE cxx_std_17)
    set_target_properties(caliper_cpp_embed PROPERTIES EXPORT_NAME Embed)
endif()

if(BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
endif()
