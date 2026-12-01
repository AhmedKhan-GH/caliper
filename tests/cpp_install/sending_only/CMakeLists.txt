cmake_minimum_required(VERSION 3.18)
project(caliper_sending_only LANGUAGES CXX)

find_package(Caliper 0.1.0 CONFIG REQUIRED)
find_package(Caliper 0.1.0 CONFIG REQUIRED COMPONENTS Caliper)

if(APPLE)
    if(NOT CALIPER_MACOS_MIN STREQUAL "14.0")
        message(FATAL_ERROR "Expected CALIPER_MACOS_MIN=14.0, got '${CALIPER_MACOS_MIN}'")
    endif()
    if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
        message(FATAL_ERROR "Expected CMAKE_OSX_DEPLOYMENT_TARGET to be set by CaliperConfig.cmake")
    endif()
endif()

add_executable(sending_only main.cpp)
target_link_libraries(sending_only PRIVATE Caliper::Caliper)

if(WIN32)
    add_custom_command(TARGET sending_only POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:Caliper::Caliper> $<TARGET_FILE_DIR:sending_only>
        COMMENT "Copying caliper_cpp.dll next to sending_only"
    )
endif()
