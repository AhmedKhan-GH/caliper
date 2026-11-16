# caliper_recording_tests: the recorder and reader of recordings on MCAP
# (src/host/recording), headless, with no GPU and no network. Every file a
# test writes lives in a folder of its own under work/ in this build folder,
# removed when the test ends; the suite fails when its tests wrote more than
# 64 MiB in all (recording_main.cpp).
add_executable(caliper_recording_tests
    recording_main.cpp
    test_format.cpp
)
target_link_libraries(caliper_recording_tests PRIVATE doctest::doctest caliper_recording)
target_include_directories(caliper_recording_tests PRIVATE ${CMAKE_SOURCE_DIR}/third_party/zstd/lib)
set_target_properties(caliper_recording_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
add_test(NAME caliper_recording_tests COMMAND caliper_recording_tests)
set_tests_properties(caliper_recording_tests PROPERTIES
    LABELS "recording"
    TIMEOUT 300
    ENVIRONMENT "CALIPER_RECORDING_TEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/work")
