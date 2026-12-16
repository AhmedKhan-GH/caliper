# caliper_producer: the producer runtime's core (caliper_producer.h,
# design/gpu-programs.md and design/producer-runtime.md), which the native
# module caliper._producer links: the graphics layer without a window, the
# runtime WGSL compiler and the sandbox of caliper_builder_programs.
#
# Linux and Windows Vulkan producers need both checked WGSL translation and the declaration sandbox.
# Other configurations keep the unsupported implementation.
if((CMAKE_SYSTEM_NAME STREQUAL "Linux" OR WIN32) AND CALIPER_WITH_VULKAN
   AND TARGET caliper::wgsl AND TARGET caliper_builder_programs)
    set(_producer_vulkan ON)
endif()
if(APPLE)
    add_library(caliper_producer STATIC producer.mm)
    set_source_files_properties(producer.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    set_target_properties(caliper_producer PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    target_link_libraries(caliper_producer PUBLIC caliper_gfx "-framework Metal" "-framework Foundation")
elseif(_producer_vulkan)
    add_library(caliper_producer STATIC producer_vulkan.cpp cuda_pool.cpp)
    target_compile_definitions(caliper_producer PUBLIC CALIPER_PRODUCER_HAVE_VULKAN=1)
    target_link_libraries(caliper_producer PUBLIC caliper_gfx caliper_cuda_storage volk::volk)
else()
    add_library(caliper_producer STATIC producer.cpp derive.cpp)
endif()
target_include_directories(caliper_producer PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
set_target_properties(caliper_producer PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
if(TARGET caliper::wgsl)
    target_link_libraries(caliper_producer PRIVATE caliper::wgsl)
    target_compile_definitions(caliper_producer PUBLIC CALIPER_PRODUCER_HAVE_WGSL=1)
endif()
if(TARGET caliper_builder_programs)
    target_link_libraries(caliper_producer PRIVATE caliper_builder_programs)
    target_compile_definitions(caliper_producer PRIVATE CALIPER_PRODUCER_HAVE_SANDBOX=1)
endif()
if(NOT MSVC)
    target_compile_options(caliper_producer PRIVATE -Wall -Wextra)
endif()

if(BUILD_TESTS AND TARGET doctest::doctest)
    add_executable(caliper_producer_tests tests/test_producer.cpp tests/test_producer_operators.cpp
                                          tests/test_producer_derive.cpp)
    target_link_libraries(caliper_producer_tests PRIVATE caliper_producer doctest::doctest)
    set_target_properties(caliper_producer_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    if(APPLE)
        # The runtime's cases on the Metal device: imports, programs, passes, outputs and refusals.
        target_sources(caliper_producer_tests PRIVATE tests/test_producer_metal.mm tests/test_producer_derive_metal.mm)
        set_source_files_properties(tests/test_producer_metal.mm tests/test_producer_derive_metal.mm
                                    PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        set_target_properties(caliper_producer_tests PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
        # The built-in lib modules, for the case of a derive half whose common carries them.
        if(TARGET caliper_builder_programs)
            target_link_libraries(caliper_producer_tests PRIVATE caliper_builder_programs)
            target_compile_definitions(caliper_producer_tests PRIVATE CALIPER_PRODUCER_HAVE_LIB_MODULES=1)
        endif()
    endif()
    add_test(NAME caliper_producer_tests COMMAND caliper_producer_tests)
    # Runs calibrated long Metal compute passes to trip the 50 ms watchdog and checks reaper timing.
    set_tests_properties(caliper_producer_tests PROPERTIES RUN_SERIAL TRUE)
endif()

if((CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CALIPER_WITH_VULKAN) OR WIN32)
    add_library(caliper_cuda_storage STATIC cuda_storage.cpp)
    target_include_directories(caliper_cuda_storage PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
    target_link_libraries(caliper_cuda_storage PUBLIC caliper_cuda_driver PRIVATE caliper_gfx)
    set_target_properties(caliper_cuda_storage PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

    if(TARGET caliper_producer_tests)
        target_sources(caliper_producer_tests PRIVATE tests/test_cuda_storage.cpp)
        target_link_libraries(caliper_producer_tests PRIVATE caliper_cuda_storage)
        if(WIN32)
            target_link_libraries(caliper_producer_tests PRIVATE caliper_gfx)
        endif()
    endif()
endif()

if((CMAKE_SYSTEM_NAME STREQUAL "Linux" OR WIN32) AND CALIPER_WITH_VULKAN)
    target_sources(caliper_gfx PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../gfx/vulkan_device.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../gfx/vulkan_backend.cpp)
    target_link_libraries(caliper_gfx PRIVATE volk::volk)

    option(CALIPER_TEST_VULKAN_CUDA "Run the CUDA and Vulkan device tests" OFF)
    if(BUILD_TESTS AND TARGET caliper::wgsl)
        add_executable(caliper_gfx_vulkan_tests ../gfx/tests/test_vulkan.cpp)
        target_link_libraries(caliper_gfx_vulkan_tests PRIVATE
            caliper_gfx caliper_cuda_storage caliper::wgsl volk::volk)
        if(CALIPER_TEST_VULKAN_CUDA)
            target_compile_definitions(caliper_gfx_vulkan_tests PRIVATE CALIPER_TEST_VULKAN_CUDA=1)
        endif()
        add_test(NAME caliper_gfx_vulkan_tests COMMAND caliper_gfx_vulkan_tests)
        set_tests_properties(caliper_gfx_vulkan_tests PROPERTIES
            LABELS gfx
            RESOURCE_LOCK gpu
            SKIP_RETURN_CODE 77
            ENVIRONMENT "VK_LAYER_VALIDATE_SYNC=1")
    endif()
    if(_producer_vulkan AND TARGET caliper_producer_tests)
        target_sources(caliper_producer_tests PRIVATE tests/test_producer_vulkan.cpp)
        target_link_libraries(caliper_producer_tests PRIVATE volk::volk)
        if(CALIPER_TEST_VULKAN_CUDA)
            target_compile_definitions(caliper_producer_tests PRIVATE CALIPER_TEST_VULKAN_CUDA=1)
        endif()
        set_tests_properties(caliper_producer_tests PROPERTIES
            RESOURCE_LOCK gpu
            ENVIRONMENT "VK_LAYER_VALIDATE_SYNC=1")
    endif()
endif()
