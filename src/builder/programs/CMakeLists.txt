# caliper_builder_programs: the sandbox of GPU programs
# (design/gpu-programs.md, Sandbox; include/caliper_builder/programs/sandbox.h).
# The editor's program commands, the producer runtime in the script and the
# viewer run the same checks. It needs only the standard library and
# the header-only value types of blueprint/program.h (with nlohmann_json), and it
# links the runtime WGSL compiler caliper::wgsl when the build has it.
# pieces.cpp holds the names, imports, hash, composer and checks of pieces
# (design/programmable-graphics.md), which the browser module also compiles,
# and programs_text.cmake embeds the draw prelude and the lib modules for it.
include("${CMAKE_CURRENT_SOURCE_DIR}/programs_text.cmake")
caliper_programs_text_source(_caliper_programs_text_cpp)
add_library(caliper_builder_programs STATIC sandbox.cpp pieces.cpp piece_checks.cpp compose_derive.cpp compose_draw.cpp
            piece_reflection.cpp "${_caliper_programs_text_cpp}")
target_include_directories(caliper_builder_programs PUBLIC "${CALIPER_BUILDER_INCLUDE_ROOT}")
target_link_libraries(caliper_builder_programs PUBLIC nlohmann_json::nlohmann_json)
target_compile_features(caliper_builder_programs PUBLIC cxx_std_17)
set_target_properties(caliper_builder_programs PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(TARGET caliper::wgsl)
    target_link_libraries(caliper_builder_programs PRIVATE caliper::wgsl)
    target_compile_definitions(caliper_builder_programs PRIVATE CALIPER_BUILDER_PROGRAMS_HAVE_WGSL=1)
endif()
if(TARGET caliper_ui_vm)
    get_filename_component(_caliper_programs_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
    target_link_libraries(caliper_builder_programs PRIVATE caliper_ui_vm)
    target_include_directories(caliper_builder_programs PRIVATE "${_caliper_programs_repo_root}/src/host")
    target_compile_definitions(caliper_builder_programs PRIVATE CALIPER_HAVE_UI_VM=1)
endif()
if(NOT MSVC)
    target_compile_options(caliper_builder_programs PRIVATE -Wall -Wextra)
endif()

caliper_builder_add_tests(programs
    SOURCES
        tests/test_sandbox.cpp
        tests/test_pieces.cpp
        tests/test_compose_derive.cpp
        tests/test_compose_draw.cpp
    LIBS caliper_builder_programs caliper_builder_blueprint)
# The library's source folder, for the test that the embedded files equal the files on disk.
if(TARGET caliper_builder_programs_tests)
    target_compile_definitions(caliper_builder_programs_tests
                               PRIVATE CALIPER_PROGRAMS_LIBRARY_DIR="${CMAKE_CURRENT_SOURCE_DIR}/library")
    if(TARGET caliper_ui_vm)
        target_link_libraries(caliper_builder_programs_tests PRIVATE caliper_ui_vm)
        target_include_directories(caliper_builder_programs_tests PRIVATE "${_caliper_programs_repo_root}/src/host")
        target_compile_definitions(caliper_builder_programs_tests PRIVATE CALIPER_HAVE_UI_VM=1)
    endif()
endif()
