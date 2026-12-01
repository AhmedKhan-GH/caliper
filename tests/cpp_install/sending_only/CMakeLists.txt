cmake_minimum_required(VERSION 3.18)
project(caliper_sending_only LANGUAGES CXX)

find_package(Caliper 0.1 CONFIG REQUIRED)
find_package(Caliper 0.1 CONFIG REQUIRED COMPONENTS Caliper)

add_executable(sending_only main.cpp)
target_link_libraries(sending_only PRIVATE Caliper::Caliper)

if(WIN32)
    add_custom_command(TARGET sending_only POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:Caliper::Caliper> $<TARGET_FILE_DIR:sending_only>
        COMMENT "Copying caliper_cpp.dll next to sending_only"
    )
endif()
