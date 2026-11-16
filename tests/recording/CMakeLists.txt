# caliper_recording_tests: the recorder and reader of recordings on MCAP
# (src/host/recording), headless, with no GPU and no network. Every file a
# test writes lives in a folder of its own under work/ in this build folder,
# removed when the test ends; the suite fails when its tests wrote more than
# 64 MiB in all (recording_main.cpp).
add_executable(caliper_recording_tests
    recording_main.cpp
    test_format.cpp
    test_writer.cpp
    test_tail_recovery.cpp
    test_reader.cpp
    test_segments.cpp
    test_thinning.cpp
    test_async.cpp
)
target_link_libraries(caliper_recording_tests PRIVATE doctest::doctest caliper_recording)
target_include_directories(caliper_recording_tests PRIVATE ${CMAKE_SOURCE_DIR}/third_party/zstd/lib)
set_target_properties(caliper_recording_tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
add_test(NAME caliper_recording_tests COMMAND caliper_recording_tests)
set_tests_properties(caliper_recording_tests PROPERTIES
    LABELS "recording"
    TIMEOUT 300
    ENVIRONMENT "CALIPER_RECORDING_TEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/work")

# The structural check: write_samples writes sample recordings into a work folder, and
# mcap_doctor.cmake runs the format's own checker, the mcap command-line tool's `doctor`,
# on every file and segment, failing on any error it reports. The tool is not part of the
# build: CALIPER_MCAP_CLI names it, and without it the test is reported as skipped.
add_executable(caliper_recording_write_samples write_samples.cpp)
target_link_libraries(caliper_recording_write_samples PRIVATE doctest::doctest caliper_recording)
set_target_properties(caliper_recording_write_samples PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
add_test(NAME caliper_recording_mcap_doctor
    COMMAND ${CMAKE_COMMAND}
        -DSAMPLES=$<TARGET_FILE:caliper_recording_write_samples>
        -DWORK=${CMAKE_CURRENT_BINARY_DIR}/work/doctor
        -P ${CMAKE_CURRENT_SOURCE_DIR}/mcap_doctor.cmake)
set_tests_properties(caliper_recording_mcap_doctor PROPERTIES
    LABELS "recording"
    TIMEOUT 120
    SKIP_REGULAR_EXPRESSION "caliper-skip:")

# The fixtures that the web package's reader shares with the C++ reader
# (tests/fixtures/recordings): write_fixtures writes them again, the same bytes on
# every run, and compare_fixtures.cmake requires them equal to the committed ones.
add_executable(caliper_recording_write_fixtures write_fixtures.cpp)
target_link_libraries(caliper_recording_write_fixtures PRIVATE doctest::doctest caliper_recording)
set_target_properties(caliper_recording_write_fixtures PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
add_test(NAME caliper_recording_fixtures_current
    COMMAND ${CMAKE_COMMAND}
        -DTOOL=$<TARGET_FILE:caliper_recording_write_fixtures>
        -DWORK=${CMAKE_CURRENT_BINARY_DIR}/work/fixtures
        -DFIXTURES=${CMAKE_SOURCE_DIR}/tests/fixtures/recordings
        -P ${CMAKE_CURRENT_SOURCE_DIR}/compare_fixtures.cmake)
set_tests_properties(caliper_recording_fixtures_current PROPERTIES LABELS "recording" TIMEOUT 60)
