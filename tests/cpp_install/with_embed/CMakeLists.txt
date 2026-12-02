cmake_minimum_required(VERSION 3.18)
project(caliper_with_embed LANGUAGES CXX)

find_package(Caliper 0.1.0 CONFIG REQUIRED COMPONENTS Embed)

if(APPLE)
    if(NOT CALIPER_MACOS_MIN STREQUAL "14.0")
        message(FATAL_ERROR "Expected CALIPER_MACOS_MIN=14.0, got '${CALIPER_MACOS_MIN}'")
    endif()
    if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
        message(FATAL_ERROR "Expected CMAKE_OSX_DEPLOYMENT_TARGET to be set by CaliperConfig.cmake")
    endif()
endif()

if(NOT EXISTS "${CALIPER_EMBED_SHARED_LIB}")
    message(FATAL_ERROR "Expected CALIPER_EMBED_SHARED_LIB to point to an existing library, got '${CALIPER_EMBED_SHARED_LIB}'")
endif()

add_executable(with_embed main.cpp)
target_link_libraries(with_embed PRIVATE Caliper::Embed)

if(WIN32)
    add_custom_command(TARGET with_embed POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:Caliper::Caliper> $<TARGET_FILE_DIR:with_embed>
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CALIPER_EMBED_SHARED_LIB}" $<TARGET_FILE_DIR:with_embed>
        COMMENT "Copying caliper_cpp.dll and caliper_embed.dll next to with_embed"
    )
endif()
