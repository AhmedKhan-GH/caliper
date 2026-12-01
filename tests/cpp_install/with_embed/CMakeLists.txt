cmake_minimum_required(VERSION 3.18)
project(caliper_with_embed LANGUAGES CXX)

find_package(Caliper 0.1 CONFIG REQUIRED COMPONENTS Embed)

add_executable(with_embed main.cpp)
target_link_libraries(with_embed PRIVATE Caliper::Embed)

if(WIN32)
    add_custom_command(TARGET with_embed POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:Caliper::Caliper> $<TARGET_FILE_DIR:with_embed>
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:Caliper::_embed_core> $<TARGET_FILE_DIR:with_embed>
        COMMENT "Copying caliper_cpp.dll and caliper_embed.dll next to with_embed"
    )
endif()
