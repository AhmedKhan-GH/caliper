# Test suites for the Caliper C++ sending library (Caliper::Caliper).

set(_cpp_test_scratch "${CMAKE_CURRENT_BINARY_DIR}/scratch")
file(MAKE_DIRECTORY "${_cpp_test_scratch}")

# 1. Wire protocol golden fixtures + Caliper::Caliper emitted frame tests
add_executable(caliper_cpp_wire_tests test_cpp_wire.cpp)
target_link_libraries(caliper_cpp_wire_tests PRIVATE Caliper::Caliper caliper_net doctest::doctest)
target_include_directories(caliper_cpp_wire_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/host
    ${CMAKE_SOURCE_DIR}/include
)
target_compile_definitions(caliper_cpp_wire_tests PRIVATE
    CALIPER_WIRE_FIXTURES_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures/wire_v3"
)
set_target_properties(caliper_cpp_wire_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(APPLE OR UNIX)
    set_target_properties(caliper_cpp_wire_tests PROPERTIES BUILD_RPATH "$<TARGET_FILE_DIR:caliper_cpp>")
endif()
add_test(NAME caliper_cpp_wire_tests COMMAND caliper_cpp_wire_tests)
set_tests_properties(caliper_cpp_wire_tests PROPERTIES LABELS "cpp;wire" TIMEOUT 120)
if(WIN32)
    add_custom_command(TARGET caliper_cpp_wire_tests POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:caliper_cpp> $<TARGET_FILE_DIR:caliper_cpp_wire_tests>
        COMMENT "Copying caliper_cpp.dll next to caliper_cpp_wire_tests")
    set_tests_properties(caliper_cpp_wire_tests PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:caliper_cpp>")
endif()

# 2. Core sending tests (otool isolation, local shm, serve, Hub connect, data views, scenes, controls)
add_executable(caliper_cpp_sending_tests test_cpp_sending.cpp)
target_link_libraries(caliper_cpp_sending_tests PRIVATE Caliper::Caliper caliper_net doctest::doctest)
target_include_directories(caliper_cpp_sending_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/host
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/sdk/include
)
target_compile_definitions(caliper_cpp_sending_tests PRIVATE
    CALIPER_CPP_LIB_PATH="$<TARGET_FILE:caliper_cpp>"
    CALIPER_CPP_TEST_SCRATCH_DIR="${_cpp_test_scratch}"
)
set_target_properties(caliper_cpp_sending_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(APPLE OR UNIX)
    set_target_properties(caliper_cpp_sending_tests PROPERTIES BUILD_RPATH "$<TARGET_FILE_DIR:caliper_cpp>")
endif()
add_test(NAME caliper_cpp_sending_tests COMMAND caliper_cpp_sending_tests)
set_tests_properties(caliper_cpp_sending_tests PROPERTIES LABELS "cpp;sending" TIMEOUT 120)
if(WIN32)
    add_custom_command(TARGET caliper_cpp_sending_tests POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:caliper_cpp> $<TARGET_FILE_DIR:caliper_cpp_sending_tests>
        COMMENT "Copying caliper_cpp.dll next to caliper_cpp_sending_tests")
    set_tests_properties(caliper_cpp_sending_tests PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:caliper_cpp>")
endif()

# 3. Lazy GPU producer runtime tests (Apple Metal)
if(APPLE AND TARGET caliper_producer_shared)
    add_executable(caliper_cpp_producer_tests
        test_cpp_producer.cpp
        test_metal_buf.mm
        ${CMAKE_SOURCE_DIR}/src/host/sha256.cpp
    )
    set_source_files_properties(test_metal_buf.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    add_dependencies(caliper_cpp_producer_tests caliper_producer_shared)
    target_link_libraries(caliper_cpp_producer_tests PRIVATE
        Caliper::Caliper
        caliper_net
        doctest::doctest
        "-framework Metal"
        "-framework Foundation"
    )
    target_include_directories(caliper_cpp_producer_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src/host
        ${CMAKE_SOURCE_DIR}/include
    )
    set_target_properties(caliper_cpp_producer_tests PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
        OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON
        BUILD_RPATH "$<TARGET_FILE_DIR:caliper_cpp>"
    )
    add_test(NAME caliper_cpp_producer_tests COMMAND caliper_cpp_producer_tests)
    set_tests_properties(caliper_cpp_producer_tests PROPERTIES
        LABELS "cpp;producer;gpu"
        TIMEOUT 120
        RUN_SERIAL TRUE
        RESOURCE_LOCK "gpu"
        SKIP_REGULAR_EXPRESSION "GPU test skipped: no Metal device"
    )
endif()

# 4. Header-only LibTorch adapter & caliper::watch() tests
if(CALIPER_WITH_TORCH)
    add_executable(caliper_cpp_torch_tests
        test_cpp_torch.cpp
        ${CMAKE_SOURCE_DIR}/src/host/sha256.cpp
    )
    if(APPLE AND TARGET caliper_producer_shared)
        add_dependencies(caliper_cpp_torch_tests caliper_producer_shared)
    endif()
    target_link_libraries(caliper_cpp_torch_tests PRIVATE
        Caliper::Caliper
        caliper_net
        doctest::doctest
        ${TORCH_LIBRARIES}
    )
    target_include_directories(caliper_cpp_torch_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src/host
        ${CMAKE_SOURCE_DIR}/include
    )
    set_target_properties(caliper_cpp_torch_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    if(APPLE)
        set_target_properties(caliper_cpp_torch_tests PROPERTIES
            BUILD_RPATH "$<TARGET_FILE_DIR:caliper_cpp>;${LIBTORCH_DIR}/lib"
        )
    elseif(UNIX)
        set_target_properties(caliper_cpp_torch_tests PROPERTIES
            BUILD_RPATH "$<TARGET_FILE_DIR:caliper_cpp>;${LIBTORCH_DIR}/lib"
        )
    endif()
    add_test(NAME caliper_cpp_torch_tests COMMAND caliper_cpp_torch_tests)
    set_tests_properties(caliper_cpp_torch_tests PROPERTIES
        LABELS "cpp;torch;gpu"
        TIMEOUT 180
        RUN_SERIAL TRUE
        RESOURCE_LOCK "gpu"
    )
    if(WIN32)
        add_custom_command(TARGET caliper_cpp_torch_tests POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:caliper_cpp> $<TARGET_FILE_DIR:caliper_cpp_torch_tests>
            COMMENT "Copying caliper_cpp.dll next to caliper_cpp_torch_tests")
        set_tests_properties(caliper_cpp_torch_tests PROPERTIES
            ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:caliper_cpp>")
    endif()
    if(MSVC)
        add_custom_command(TARGET caliper_cpp_torch_tests POST_BUILD
            COMMAND ${CMAKE_COMMAND}
                "-DSRC_DIR=${LIBTORCH_DIR}/lib"
                "-DDST_DIR=$<TARGET_FILE_DIR:caliper_cpp_torch_tests>"
                -P "${CMAKE_SOURCE_DIR}/cmake/copy_torch_dlls.cmake"
            COMMENT "Copying PyTorch DLLs to caliper_cpp_torch_tests directory")
    endif()
endif()
