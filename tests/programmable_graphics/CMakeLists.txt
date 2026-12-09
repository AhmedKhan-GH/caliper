# The acceptance test of programmable graphics: the hidden app with no script, and caliper-mcp as a child.
# tests/programmable_graphics/driver.py builds the MNIST probe dashboard from the pieces of
# tests/programmable_graphics/pieces through the MCP tools alone, on a managed run of python/caliper/examples/mnist.py:
# the 3-D digit accuracy ring and the 10x10 confusion matrix draw in two scene panels with no built-in primitive,
# a pick returns the digit fields and updates linked state/panel, ablating fc1 drops accuracy and clearing recovers,
# a fork from an early step with fc1 ablated diverges from the parent, a draw over its time records a warning while
# training goes on, and a piece of a foreign blueprint waits in review. It compares the SHA-256 of the app, caliper-mcp
# and the Python package before and after, and it writes its captures into the build folder. It exits 77 where the
# app, Metal, torch, the native network sender or the producer module is missing, and prints the reason. It uses the
# Python of the instrument acceptance test.
if(NOT WIN32 AND CALIPER_WITH_BUILDER AND _acceptance_python)
    add_test(NAME caliper_programmable_graphics_acceptance
        COMMAND "${_acceptance_python}" "${CMAKE_CURRENT_SOURCE_DIR}/driver.py"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_BINARY_DIR}/tests/programmable_graphics-work"
        --capture-dir "${CMAKE_BINARY_DIR}/tests/programmable_graphics-captures")
    set_tests_properties(caliper_programmable_graphics_acceptance PROPERTIES
        LABELS "programmable_graphics;acceptance" TIMEOUT 900 SKIP_RETURN_CODE 77
        RESOURCE_LOCK "gpu;mnist")
endif()

# The C++ Metal producer helper for caliper_dashboard_viewer_acceptance: runs the shared MNIST CNN
# on CPU and publishes probe.labels (i32) and probe.logits (f32) in shared MTLBuffers so the Metal
# WGSL derive passes run on machines with a Metal device even when PyTorch MPS is unavailable.
if(APPLE AND BUILD_TESTS AND CALIPER_WITH_TORCH AND TARGET Caliper::Caliper)
    add_executable(caliper_dashboard_viewer_producer viewer_producer.mm)
    set_source_files_properties(viewer_producer.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    set_target_properties(caliper_dashboard_viewer_producer PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
        OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    target_include_directories(caliper_dashboard_viewer_producer PRIVATE "${CMAKE_SOURCE_DIR}/examples/mnist")
    target_link_libraries(caliper_dashboard_viewer_producer PRIVATE
        Caliper::Caliper ${TORCH_LIBRARIES} "-framework Metal" "-framework Foundation")
    if(TARGET caliper_producer_shared)
        add_dependencies(caliper_dashboard_viewer_producer caliper_producer_shared)
    endif()
    set(_viewer_producer_rpaths "$<TARGET_FILE_DIR:caliper_cpp>")
    if(DEFINED LIBTORCH_DIR AND NOT "${LIBTORCH_DIR}" STREQUAL "")
        list(APPEND _viewer_producer_rpaths "${LIBTORCH_DIR}/lib")
    endif()
    set_target_properties(caliper_dashboard_viewer_producer PROPERTIES
        BUILD_RPATH "${_viewer_producer_rpaths}")
endif()

# The browser's dashboard viewer end to end (tests/programmable_graphics/viewer_driver.py): the real blueprint page of the
# hidden app, opened by its viewer link in headless Chromium with WebGPU and with SwiftShader, draws a workspace piece
# and an inline piece of a live MNIST run, counted in the page in the same task as the module's frame, and says so when
# the app does not have the dashboard open. It exits 77 where the app, Metal, torch, Node with the web package or the
# WebAssembly views are missing, and prints the reason.
if(NOT WIN32 AND CALIPER_WITH_BUILDER AND _acceptance_python)
    set(_viewer_extra_args "")
    if(TARGET caliper_dashboard_viewer_producer)
        list(APPEND _viewer_extra_args --cpp-producer "$<TARGET_FILE:caliper_dashboard_viewer_producer>")
    endif()
    add_test(NAME caliper_dashboard_viewer_acceptance
        COMMAND "${_acceptance_python}" "${CMAKE_CURRENT_SOURCE_DIR}/viewer_driver.py"
        --app "$<TARGET_FILE:caliper>" --mcp "$<TARGET_FILE:caliper-mcp>" --python "${_acceptance_python}"
        --work "${CMAKE_BINARY_DIR}/tests/dashboard_viewer-work"
        ${_viewer_extra_args})
    set_tests_properties(caliper_dashboard_viewer_acceptance PROPERTIES
        LABELS "programmable_graphics;acceptance" TIMEOUT 900 SKIP_RETURN_CODE 77
        RESOURCE_LOCK "gpu;mnist")
endif()
