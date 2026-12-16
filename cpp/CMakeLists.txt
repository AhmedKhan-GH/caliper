# Caliper C++ Sending Library (Caliper::Caliper) and optional lazy GPU producer
# runtime (libcaliper_producer.dylib on macOS).

add_library(caliper_cpp SHARED
    src/tensor_ops.cpp
    src/local_shm.cpp
    src/scene_packer.cpp
    src/controls_state.cpp
    src/selection_details_wait.cpp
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
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Reuse the PIC client and reader without exporting their C API from the sender.
    add_library(caliper_cpp_posix STATIC $<TARGET_OBJECTS:caliper_live_posix>)
    target_link_libraries(caliper_cpp PRIVATE caliper_cpp_posix)
    target_link_options(caliper_cpp PRIVATE "LINKER:--exclude-libs,$<TARGET_FILE_NAME:caliper_cpp_posix>")
endif()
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

# Caliper C++ Embed component (Caliper::Embed): header-only C++17 RAII wrapper
# (cpp/include/caliper/embed.hpp) over caliper_embed and Caliper::Caliper.
# Keep caliper_embed in its existing CaliperEmbedTargets export set so the
# standalone caliper-embed package (caliper_embed_install) stays unchanged.
if(TARGET caliper_embed)
    add_library(caliper_cpp_embed INTERFACE)
    add_library(Caliper::Embed ALIAS caliper_cpp_embed)
    target_include_directories(caliper_cpp_embed INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    )
    target_link_libraries(caliper_cpp_embed INTERFACE
        caliper_embed
        Caliper::Caliper
    )
    target_compile_features(caliper_cpp_embed INTERFACE cxx_std_17)
endif()

# When configured standalone or after src/host/producer is already available,
# also wire caliper_producer_shared and cpp/tests directly. In the root build,
# root CMakeLists.txt includes cpp/producer_and_tests.cmake after src/host/producer.
if(NOT CALIPER_CPP_DEFER_PRODUCER_AND_TESTS)
    include("${CMAKE_CURRENT_SOURCE_DIR}/producer_and_tests.cmake")
endif()
