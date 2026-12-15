# The Linux session and its offscreen renderer share the producer's Vulkan device.
add_library(caliper_vulkan_slot STATIC vulkan_slot.cpp)
target_link_libraries(caliper_vulkan_slot PUBLIC caliper_gfx volk::volk caliper_live_posix
    PRIVATE caliper_tensor_bridge caliper_cuda_storage)
target_compile_features(caliper_vulkan_slot PUBLIC cxx_std_17)
set_target_properties(caliper_vulkan_slot PROPERTIES POSITION_INDEPENDENT_CODE ON)
