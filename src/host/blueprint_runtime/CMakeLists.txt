# The blueprint runtime (src/host/blueprint_runtime, design/blueprint-format.md): it draws the
# panels of a blueprint natively in the app's look from the data the builder
# session resolves. Built only with CALIPER_WITH_BUILDER, since it reads blueprints
# and resolved data through the builder's libraries.
#
#   caliper_blueprint_runtime     the layout, the prepared data, the drawing, the
#                            offscreen canvas and panel.render
#   caliper-blueprint-shot        a development tool, not installed: a blueprint drawn
#                            into an offscreen canvas and written as a PNG
#   caliper_blueprint_runtime_tests   ctest caliper_blueprint_runtime (headless) and
#                            caliper_blueprint_runtime_gpu, caliper_blueprint_runtime_gpu_gallery,
#                            and caliper_blueprint_runtime_gpu_exemplars (offscreen canvas)
if(NOT TARGET caliper_builder_session)
    message(STATUS "caliper_blueprint_runtime: the builder session is not built; the blueprint runtime is skipped")
    return()
endif()

# caliper_sternbild_ui, the house style and fonts (src/host/ui) that the
# runtime draws with, is defined in the root CMakeLists.txt beside the caliper
# executable, which links the same library.
add_library(caliper_blueprint_runtime STATIC
    blueprint_controls.cpp
    blueprint_layout.cpp
    blueprint_mirror.cpp
    blueprint_prepare.cpp
    blueprint_runtime.cpp
    stroke_evidence.cpp
    blueprint_session_source.cpp
    blueprint_offscreen.cpp
    blueprint_entities.cpp
    blueprint_shortcuts.cpp
    blueprint_transport.cpp
    blueprint_annotations.cpp
    component_kit.cpp
    # The loading surfaces of an instrument page (src/host/pages/project_loading.h) that the app's
    # blueprint page, Caliper Web's page and the parity tools draw with.
    ${CMAKE_SOURCE_DIR}/src/host/pages/project_loading_surfaces.cpp
    ${CMAKE_SOURCE_DIR}/src/host/live/ui_scene_host.cpp)
target_include_directories(caliper_blueprint_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
target_link_libraries(caliper_blueprint_runtime
    PUBLIC libcaliper caliper_builder_session caliper_sternbild_ui caliper_ui_imgui
    PRIVATE caliper_audio_engine)
set_target_properties(caliper_blueprint_runtime PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(NOT MSVC)
    target_compile_options(caliper_blueprint_runtime PRIVATE -Wall -Wextra)
endif()

# The house fonts beside a binary that draws text, as the caliper executable
# has them (sternbild_fonts.cpp looks in <exe dir>/assets/fonts). Several
# binaries share one folder, and two copies into one folder at once fail in a
# parallel build, so each folder is copied into by one step only: a binary
# beside the caliper executable depends on it, whose own post-build step
# copies the fonts there; a binary in another folder depends on one copy
# target for that folder.
function(caliper_blueprint_runtime_fonts target)
    get_target_property(_dir ${target} BINARY_DIR)
    if(_dir STREQUAL CMAKE_BINARY_DIR)
        add_dependencies(${target} caliper)
        return()
    endif()
    string(MD5 _hash "${_dir}")
    set(_copy caliper_house_fonts_${_hash})
    if(NOT TARGET ${_copy})
        get_target_property(_fonts_dir sternbild::tokens STERNBILD_FONTS_DIR)
        add_custom_target(${_copy}
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${_fonts_dir}" "${_dir}/assets/fonts"
            COMMENT "Copying house fonts to ${_dir}")
    endif()
    add_dependencies(${target} ${_copy})
endfunction()

add_executable(caliper-blueprint-shot blueprint_shot_main.cpp)
target_link_libraries(caliper-blueprint-shot PRIVATE caliper_blueprint_runtime tomlplusplus::tomlplusplus)
set_target_properties(caliper-blueprint-shot PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
caliper_blueprint_runtime_fonts(caliper-blueprint-shot)

if(BUILD_TESTS AND TARGET doctest::doctest)
    add_executable(caliper_blueprint_runtime_tests
        tests/test_main.cpp
        tests/test_blueprint_controls.cpp
        tests/test_blueprint_layout.cpp
        tests/test_blueprint_prepare.cpp
        tests/test_panel_snapshot_prepare.cpp
        tests/test_blueprint_mirror.cpp
        tests/test_blueprint_scene.cpp
        tests/test_blueprint_generation.cpp
        tests/test_stroke_evidence.cpp
        tests/test_blueprint_draw.cpp
        tests/test_panel_frame_model.cpp
        tests/test_panel_render.cpp
        tests/test_blueprint_shot.cpp
        tests/test_blueprint_pixels.cpp
        tests/test_blueprint_entities.cpp
        tests/test_blueprint_transport.cpp
        tests/test_blueprint_audio.cpp
        tests/test_blueprint_annotations.cpp
        tests/test_component_kit.cpp
        tests/test_label_layout.cpp
        tests/test_ui_scene_views.cpp
        tests/test_gesture_replay_gallery.cpp
        tests/test_gallery_exemplars.cpp
        tests/test_gallery_loading_gate.cpp
        tests/test_gallery_motion.cpp
        tests/test_gallery_free_layout.cpp
        tests/test_gallery_source_views.cpp
        tests/test_gallery_unified_draw.cpp
        tests/test_gallery_gestures.cpp
        tests/test_gallery_furniture.cpp
        tests/test_gallery_linked_picks.cpp
        tests/test_gallery_gpu_marks.cpp)
    target_link_libraries(caliper_blueprint_runtime_tests PRIVATE
        caliper_blueprint_runtime doctest::doctest caliper_builder_duckdb caliper_builder_acp
        caliper_catalog_providers)
    target_include_directories(caliper_blueprint_runtime_tests PRIVATE ${THIRD_PARTY_DIR}/stb)
    target_compile_definitions(caliper_blueprint_runtime_tests PRIVATE
        CALIPER_BLUEPRINT_FIXTURES="${CMAKE_SOURCE_DIR}/src/builder/blueprint/tests/fixtures"
        CALIPER_TEST_FIXTURES="${CMAKE_SOURCE_DIR}/tests/fixtures"
        CALIPER_GALLERY_DIR="${CMAKE_SOURCE_DIR}/tests/gallery"
        CALIPER_EXAMPLES_DIR="${CMAKE_SOURCE_DIR}/examples"
        CALIPER_BLUEPRINT_TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}/test-tmp"
        CALIPER_BLUEPRINT_SHOT_EXE="$<TARGET_FILE:caliper-blueprint-shot>")
    set_target_properties(caliper_blueprint_runtime_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_dependencies(caliper_blueprint_runtime_tests caliper-blueprint-shot)
    caliper_blueprint_runtime_fonts(caliper_blueprint_runtime_tests)
    # Headless: the layout and the prepared data, no GPU.
    add_test(NAME caliper_blueprint_runtime COMMAND caliper_blueprint_runtime_tests --test-suite-exclude=gpu,gpu_nightly)
    # Offscreen: each primitive drawn and read back, the states, panel.render through a fake host,
    # and caliper-blueprint-shot over a workspace, split across three CTest suites so each stays
    # well within the per-test hang guard under sanitizers.
    add_test(NAME caliper_blueprint_runtime_gpu
        COMMAND caliper_blueprint_runtime_tests --test-suite=gpu
            --source-file-exclude=*test_gallery_*,*test_gesture_replay_gallery.cpp)
    add_test(NAME caliper_blueprint_runtime_gpu_gallery
        COMMAND caliper_blueprint_runtime_tests --test-suite=gpu
            --source-file=*test_gallery_*,*test_gesture_replay_gallery.cpp
            --source-file-exclude=*test_gallery_exemplars.cpp)
    add_test(NAME caliper_blueprint_runtime_gpu_exemplars
        COMMAND caliper_blueprint_runtime_tests --test-suite=gpu
            --source-file=*test_gallery_exemplars.cpp)
    set_tests_properties(
        caliper_blueprint_runtime
        caliper_blueprint_runtime_gpu
        caliper_blueprint_runtime_gpu_gallery
        caliper_blueprint_runtime_gpu_exemplars
        PROPERTIES LABELS "builder;blueprint_runtime")
    set_tests_properties(caliper_blueprint_runtime PROPERTIES COST 25 RESOURCE_LOCK gpu ENVIRONMENT
        "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_blueprint_runtime")
    # TIMEOUT is a hang guard that stops a stuck test, not a speed bar. A release build runs the gpu
    # suite in 21 to 23 s. A TSan build runs it in 468 s (78 cases, about 21 times slower). A sanitizer
    # build thus scales the 300 s bound with CALIPER_TEST_TIMEOUT_SCALE, as it scales each test TIMEOUT
    # (the end of the top CMakeLists.txt). The 3-way split keeps each shard within the scaled bound.
    set_tests_properties(caliper_blueprint_runtime_gpu PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE RESOURCE_LOCK gpu ENVIRONMENT
        "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_blueprint_runtime_gpu")
    set_tests_properties(caliper_blueprint_runtime_gpu_gallery PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE RESOURCE_LOCK gpu ENVIRONMENT
        "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_blueprint_runtime_gpu_gallery")
    set_tests_properties(caliper_blueprint_runtime_gpu_exemplars PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE RESOURCE_LOCK gpu ENVIRONMENT
        "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_blueprint_runtime_gpu_exemplars")
    # Reference-image bounds run in the nightly lane.
    add_test(NAME caliper_blueprint_runtime_gpu_nightly COMMAND caliper_blueprint_runtime_tests --test-suite=gpu_nightly)
    set_tests_properties(caliper_blueprint_runtime_gpu_nightly PROPERTIES
        LABELS "builder;blueprint_runtime;nightly" TIMEOUT 300 RESOURCE_LOCK gpu ENVIRONMENT
        "CALIPER_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/app-data/caliper_blueprint_runtime_gpu_nightly")
endif()
