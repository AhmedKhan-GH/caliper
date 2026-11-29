# The SDK install proof, run by ctest as caliper_sdk_install:
#   1. install the SDK component of the core build to <WORK_DIR>/prefix, check
#      that it holds none of the embed headers, and with WITH_EMBED=ON install
#      the embed component into the same prefix;
#   2. copy this folder to <WORK_DIR>, verify the SDK installed examples under
#      share/caliper-sdk/examples/, and build probe plus the installed hello_world
#      example with only -DCMAKE_PREFIX_PATH=<WORK_DIR>/prefix;
#   3. run the probe's doctest binary, check that hello_world's library and stamped
#      manifest exist, and check that neither build refers to the source tree;
#   4. build a copy of no_embed/, an instrument source that includes caliper/embed.h
#      against every SDK target, and check that it fails because the header is
#      not found.
#
#   cmake -DCALIPER_BUILD_DIR=<build> -DCALIPER_SOURCE_DIR=<source> -DWORK_DIR=<dir>
#         [-DGENERATOR=<generator>] [-DMAKE_PROGRAM=<path>] [-DCXX_COMPILER=<path>]
#         [-DBUILD_TYPE=<type>] [-DEXPECT_SDK_VERSION=<version>]
#         [-DEXPECT_UI_STACK_HASH=<hash>] [-DLIB_PREFIX=lib] [-DLIB_SUFFIX=.dylib]
#         [-DEXE_SUFFIX=.exe] [-DWITH_EMBED=ON] -P run.cmake
cmake_minimum_required(VERSION 3.18)

foreach(var CALIPER_BUILD_DIR CALIPER_SOURCE_DIR WORK_DIR)
    if(NOT ${var})
        message(FATAL_ERROR "run.cmake needs -D${var}=...")
    endif()
endforeach()
if(NOT BUILD_TYPE)
    set(BUILD_TYPE Release)
endif()

function(run what)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "${what} failed (exit ${rc})")
    endif()
endfunction()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
set(prefix "${WORK_DIR}/prefix")
run("Installing the SDK"
    "${CMAKE_COMMAND}" --install "${CALIPER_BUILD_DIR}" --prefix "${prefix}" --component sdk)

# The embed headers are not part of the SDK, and the embed package keeps them
# under its own include root even in a shared prefix.
function(check_no_embed_headers_in_sdk_root)
    foreach(header embed.h live.h live_views.h)
        if(EXISTS "${prefix}/include/caliper/${header}")
            message(FATAL_ERROR "the SDK include root holds caliper/${header}")
        endif()
    endforeach()
endfunction()
check_no_embed_headers_in_sdk_root()
if(WITH_EMBED)
    run("Installing the embed package into the SDK prefix"
        "${CMAKE_COMMAND}" --install "${CALIPER_BUILD_DIR}" --prefix "${prefix}" --component embed)
    if(NOT EXISTS "${prefix}/include/caliper-embed/caliper/embed.h")
        message(FATAL_ERROR "the embed package did not install include/caliper-embed/caliper/embed.h")
    endif()
    check_no_embed_headers_in_sdk_root()
endif()

set(configure_args "-DCMAKE_PREFIX_PATH=${prefix}" "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}")
if(GENERATOR)
    list(APPEND configure_args -G "${GENERATOR}")
endif()
if(MAKE_PROGRAM)
    list(APPEND configure_args "-DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}")
endif()
if(CXX_COMPILER)
    list(APPEND configure_args "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}")
endif()

# Builds a copy of <source>/<folder> in <WORK_DIR>/<name>.
function(build_copy name folder)
    file(COPY "${CALIPER_SOURCE_DIR}/${folder}/" DESTINATION "${WORK_DIR}/${name}")
    run("Configuring ${name}" "${CMAKE_COMMAND}" -S "${WORK_DIR}/${name}"
        -B "${WORK_DIR}/${name}-build" ${configure_args})
    run("Building ${name}" "${CMAKE_COMMAND}" --build "${WORK_DIR}/${name}-build")
endfunction()

# A build that names a file in the source tree did not use the package alone.
function(check_no_source_refs name)
    get_filename_component(src_real "${CALIPER_SOURCE_DIR}" REALPATH)
    foreach(file CMakeCache.txt build.ninja)
        set(path "${WORK_DIR}/${name}-build/${file}")
        if(NOT EXISTS "${path}")
            continue()
        endif()
        file(READ "${path}" text)
        # The package names the core build's libtorch on purpose.
        string(REGEX REPLACE "\nCALIPER_TORCH_DIR:[^\n]*" "" text "${text}")
        foreach(root "${CALIPER_SOURCE_DIR}" "${src_real}")
            foreach(sub sdk src include examples third_party instruments cmake)
                string(FIND "${text}" "${root}/${sub}/" at)
                if(NOT at EQUAL -1)
                    message(FATAL_ERROR "${name}: ${file} refers to the source tree (${root}/${sub}/)")
                endif()
            endforeach()
        endforeach()
    endforeach()
endfunction()

build_copy(probe tests/sdk_install_probe)
check_no_source_refs(probe)
run("Running the probe" "${WORK_DIR}/probe-build/probe${EXE_SUFFIX}")

# The SDK installs the hello_world and mnist instrument examples under
# share/caliper-sdk/examples/, without MNIST recordings or notebooks.
foreach(rel
        hello_world/CMakeLists.txt
        hello_world/hello_world.caliper.toml
        hello_world/hello_world.cpp
        hello_world/tests/test_hello_world.cpp
        mnist/CMakeLists.txt
        mnist/mnist.caliper.toml
        mnist/mnist.cpp)
    if(NOT EXISTS "${prefix}/share/caliper-sdk/examples/${rel}")
        message(FATAL_ERROR "the SDK did not install share/caliper-sdk/examples/${rel}")
    endif()
endforeach()
foreach(unwanted mnist/recording mnist/train.ipynb)
    if(EXISTS "${prefix}/share/caliper-sdk/examples/${unwanted}")
        message(FATAL_ERROR "the SDK must not install share/caliper-sdk/examples/${unwanted}")
    endif()
endforeach()

# Build the installed hello_world example directly against the installed SDK prefix
# and run its fixture test.
run("Configuring hello_world" "${CMAKE_COMMAND}"
    -S "${prefix}/share/caliper-sdk/examples/hello_world"
    -B "${WORK_DIR}/hello_world-build" ${configure_args})
run("Building hello_world" "${CMAKE_COMMAND}" --build "${WORK_DIR}/hello_world-build"
    --config "${BUILD_TYPE}")
check_no_source_refs(hello_world)
run("Testing hello_world" "${CMAKE_CTEST_COMMAND}"
    --test-dir "${WORK_DIR}/hello_world-build" -C "${BUILD_TYPE}" --output-on-failure)
set(instruments "${WORK_DIR}/hello_world-build/instruments")
set(library "${instruments}/${LIB_PREFIX}hello_world${LIB_SUFFIX}")
set(manifest "${instruments}/hello_world.caliper.toml")
foreach(path "${library}" "${manifest}")
    if(NOT EXISTS "${path}")
        message(FATAL_ERROR "hello_world: ${path} was not built")
    endif()
endforeach()
file(READ "${manifest}" stamped)
foreach(line "[build]" "sdk = \"${EXPECT_SDK_VERSION}\"" "ui_stack = \"${EXPECT_UI_STACK_HASH}\"")
    string(FIND "${stamped}" "${line}" at)
    if(at EQUAL -1)
        message(FATAL_ERROR "hello_world: the stamped manifest lacks the line: ${line}")
    endif()
endforeach()

# An instrument cannot include caliper/embed.h: the copy of no_embed/ configures,
# and its build fails on that include.
file(COPY "${CALIPER_SOURCE_DIR}/tests/sdk_install_probe/no_embed/" DESTINATION "${WORK_DIR}/no_embed")
run("Configuring no_embed" "${CMAKE_COMMAND}" -S "${WORK_DIR}/no_embed"
    -B "${WORK_DIR}/no_embed-build" ${configure_args})
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${WORK_DIR}/no_embed-build" --target no_embed
    RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE out)
if(rc EQUAL 0)
    message(FATAL_ERROR "no_embed: an instrument source including caliper/embed.h compiled against the SDK targets")
endif()
string(FIND "${out}" "caliper/embed.h" at)
if(at EQUAL -1 OR NOT out MATCHES "file not found|No such file or directory|Cannot open include file")
    message(FATAL_ERROR "no_embed: the build failed for another reason than a missing caliper/embed.h:\n${out}")
endif()

message(STATUS "sdk install proof: OK (${library}); caliper/embed.h is out of an instrument's reach")
