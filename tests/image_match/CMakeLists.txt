# The match of the library piece image@1 with the built-in image of the scene view
# (design/programmable-graphics.md, Library Pieces). caliper_image_match_tests runs the piece's
# derive half in the producer runtime over fixed tensors, draws its versions in the draw runtime,
# and compares the picture, the picks and the item map with the app's scene view after the same
# image as protocol 3.2 messages on the offscreen host renderer. Without a usable GPU the binary
# exits 77, which CTest reports as skipped. CALIPER_REQUIRE_GPU=1 makes a GPU skip fail. With
# CALIPER_IMAGE_MATCH_CAPTURE_DIR set, each case writes its two pictures and their difference there
# as PNG files. tests/depth_match and tests/segmentation_match use caliper_image_match_target() with the
# rig of this folder.
#
# The draw runtime (caliper_draw) is defined with the builder after this folder, thus the target
# is made by a call deferred to the end of the top folder.
function(caliper_image_match_target name)
    if(NOT TARGET caliper_draw OR NOT TARGET caliper_draw_host OR NOT TARGET caliper_net
       OR NOT TARGET caliper_scene OR NOT TARGET caliper_producer OR NOT TARGET caliper_builder_session)
        return()
    endif()
    set(_src "${CMAKE_SOURCE_DIR}/tests/${name}_match/test_${name}_match.mm")
    if(APPLE)
        set(_renderer caliper_metal_backend
            "-framework Metal" "-framework MetalPerformanceShaders" "-framework Foundation")
        set_source_files_properties("${_src}" PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$"
           AND TARGET caliper_vulkan_backend AND TARGET caliper_cuda_storage AND TARGET caliper::wgsl)
        set(_renderer caliper_vulkan_backend)
        set_source_files_properties("${_src}" PROPERTIES LANGUAGE CXX)
    else()
        return()
    endif()
    add_executable(caliper_${name}_match_tests "${_src}"
        "${CMAKE_SOURCE_DIR}/src/host/live/live_scene.cpp" "${CMAKE_SOURCE_DIR}/src/host/live/scene_legacy.cpp"
        "${CMAKE_SOURCE_DIR}/src/host/live/scene_piece_form.cpp")
    target_include_directories(caliper_${name}_match_tests PRIVATE
        "${CMAKE_SOURCE_DIR}/src/host" "${CMAKE_SOURCE_DIR}/third_party/stb")
    target_link_libraries(caliper_${name}_match_tests PRIVATE caliper_draw caliper_draw_host caliper_scene caliper_net
        caliper_tensor_bridge caliper_producer caliper_builder_session caliper::sdk caliper::ui_stack
        doctest::doctest ${_renderer})
    set_target_properties(caliper_${name}_match_tests PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    if(APPLE)
        set_target_properties(caliper_${name}_match_tests PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    endif()
    add_test(NAME caliper_${name}_match COMMAND caliper_${name}_match_tests --test-suite-exclude=behavior)
    set_tests_properties(caliper_${name}_match PROPERTIES LABELS "gfx;${name}_match;nightly" SKIP_RETURN_CODE 77 TIMEOUT 0
        RESOURCE_LOCK gpu)
    caliper_match_behavior(caliper_${name}_match)
endfunction()

cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL caliper_image_match_target image)
