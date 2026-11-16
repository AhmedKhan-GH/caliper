# The recording fixtures of the web package's reader tests are current:
#   cmake -DTOOL=<caliper_recording_write_fixtures> -DWORK=<folder> -DFIXTURES=<tests/fixtures/recordings> -P compare_fixtures.cmake
# writes them again into WORK and requires the same bytes as the committed files.
# To update them after a change to the writer: run the tool into an empty folder
# and copy its files over the committed ones, then review the difference.
file(REMOVE_RECURSE "${WORK}")
execute_process(COMMAND "${TOOL}" "${WORK}" RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 60)
if(NOT rc EQUAL 0)
    file(REMOVE_RECURSE "${WORK}")
    message(FATAL_ERROR "write_fixtures failed (${rc}): ${err}")
endif()
set(differ "")
foreach(name small.mcap torn.mcap expected.json)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "${WORK}/${name}" "${FIXTURES}/${name}" RESULT_VARIABLE same)
    if(NOT same EQUAL 0)
        list(APPEND differ "${name}")
    endif()
endforeach()
file(REMOVE_RECURSE "${WORK}")
if(differ)
    message(FATAL_ERROR "regenerated fixtures differ from the committed ones: ${differ}")
endif()
message("the recording fixtures are current")
