# The Linux session and its offscreen renderer share the producer's Vulkan device.
add_library(caliper_vulkan_slot STATIC vulkan_slot.cpp)
target_link_libraries(caliper_vulkan_slot PUBLIC caliper_gfx volk::volk caliper_live_posix
    PRIVATE caliper_tensor_bridge caliper_cuda_storage)
target_compile_features(caliper_vulkan_slot PUBLIC cxx_std_17)
set_target_properties(caliper_vulkan_slot PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTS AND USE_CUDA AND TARGET CUDA::cudart AND CALIPER_TEST_VULKAN_CUDA)
    add_executable(caliper_vulkan_slot_tests
        ${CMAKE_SOURCE_DIR}/tests/gfx/vulkan_slot.cpp
        ${CMAKE_SOURCE_DIR}/src/host/sha256.cpp
    )
    target_link_libraries(caliper_vulkan_slot_tests PRIVATE caliper_vulkan_slot CUDA::cudart)
    if(CALIPER_ACCEPTANCE_PYTHON)
        add_test(NAME caliper_vulkan_slot_acceptance
            COMMAND "${CALIPER_ACCEPTANCE_PYTHON}" "${CMAKE_SOURCE_DIR}/tests/gfx/vulkan_slot.py"
                    "$<TARGET_FILE:caliper_vulkan_slot_tests>")
        # Same MNIST resources and hang guard as caliper_dashboard_viewer_acceptance.
        set_tests_properties(caliper_vulkan_slot_acceptance PROPERTIES
            LABELS "gfx;acceptance" RESOURCE_LOCK "gpu;mnist" TIMEOUT 900
            ENVIRONMENT "VK_LAYER_VALIDATE_SYNC=1")
    endif()
endif()

if(BUILD_TESTS AND CALIPER_TEST_VULKAN_CUDA AND TARGET caliper::wgsl)
    add_executable(caliper_vulkan_graphics_tests ${CMAKE_SOURCE_DIR}/tests/gfx/vulkan_graphics.cpp)
    target_link_libraries(caliper_vulkan_graphics_tests PRIVATE
        caliper_gfx caliper_cuda_storage caliper::wgsl volk::volk)
    add_test(NAME caliper_vulkan_graphics_tests COMMAND caliper_vulkan_graphics_tests)
    set_tests_properties(caliper_vulkan_graphics_tests PROPERTIES
        LABELS gfx RESOURCE_LOCK gpu ENVIRONMENT "VK_LAYER_VALIDATE_SYNC=1")
endif()
