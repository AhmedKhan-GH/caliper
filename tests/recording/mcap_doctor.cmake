# The structural check of recordings by the format's own checker.
#   cmake -DSAMPLES=<caliper_recording_write_samples> -DWORK=<folder> -P mcap_doctor.cmake
# with CALIPER_MCAP_CLI naming the mcap command-line tool. Writes the samples into
# WORK, runs `mcap doctor` on every .mcap file (each segment of a folder too), and
# fails on any error and on any warning other than the three that Caliper's files
# are expected to give: the profile "caliper" is not a well-known one, the private
# padding record's opcode 0xCA is unknown, and a static item's log time lies before
# later items'. WORK is removed at the end.
if("$ENV{CALIPER_MCAP_CLI}" STREQUAL "")
    message("caliper-skip: CALIPER_MCAP_CLI does not name the mcap command-line tool")
    return()
endif()
set(MCAP "$ENV{CALIPER_MCAP_CLI}")
file(REMOVE_RECURSE "${WORK}")
execute_process(COMMAND "${SAMPLES}" "${WORK}" RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err
                TIMEOUT 60)
message("${out}")
if(NOT rc EQUAL 0)
    file(REMOVE_RECURSE "${WORK}")
    message(FATAL_ERROR "write_samples failed (${rc}): ${err}")
endif()
file(GLOB_RECURSE files "${WORK}/*.mcap")
list(SORT files)
set(failed "")
set(checked 0)
foreach(f IN LISTS files)
    file(RELATIVE_PATH rel "${WORK}" "${f}")
    execute_process(COMMAND "${MCAP}" doctor --color never "${f}"
                    RESULT_VARIABLE rc OUTPUT_VARIABLE o ERROR_VARIABLE e TIMEOUT 60)
    math(EXPR checked "${checked} + 1")
    string(REGEX MATCHALL "Warning: [^\n]*" warnings "${e}")
    set(expected 0)
    set(unexpected "")
    foreach(w IN LISTS warnings)
        if(w MATCHES "is not a well-known profile" OR w MATCHES "unknown top-level record opcode 0xca"
           OR w MATCHES "Message.log_time [0-9]+ on .* is less than the")
            math(EXPR expected "${expected} + 1")
        else()
            list(APPEND unexpected "${w}")
        endif()
    endforeach()
    message("mcap doctor ${rel}: exit ${rc}, ${expected} expected warnings")
    if(NOT rc EQUAL 0 OR e MATCHES "Error:" OR unexpected)
        message("${e}")
        list(APPEND failed "${rel}")
    endif()
endforeach()
file(REMOVE_RECURSE "${WORK}")
if(checked EQUAL 0)
    message(FATAL_ERROR "no sample was checked")
endif()
if(failed)
    message(FATAL_ERROR "mcap doctor refused: ${failed}")
endif()
message("mcap doctor accepted all ${checked} files")
