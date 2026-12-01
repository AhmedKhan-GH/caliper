# The unified Caliper C++ package install proof, run by ctest as caliper_cpp_install:
#   1. install the `cpp` component of the core build alone to <WORK_DIR>/prefix
#      and verify the installed layout, isolated include root (include/caliper-cpp,
#      nothing under caliper-sdk's include/caliper), exact package version, and
#      zero references to the source or build tree in lib/cmake/Caliper/*.cmake;
#   2. verify find_package(Caliper 0.1 CONFIG REQUIRED COMPONENTS NonExistent)
#      fails cleanly;
#   3. build and run Consumer 1 (`sending_only`) out of tree against ONLY
#      -DCMAKE_PREFIX_PATH=<WORK_DIR>/prefix, linking only Caliper::Caliper,
#      verifying on macOS via otool -L that neither the binary nor
#      libcaliper_cpp.dylib links libcaliper_embed, GPU/window frameworks, or
#      LibTorch, and verifying minimum macOS 14.0 via check_macos_min.py;
#   4. when WITH_EMBED is ON (macOS and Windows), build and run Consumer 2
#      (`with_embed`) out of tree with COMPONENTS Embed, stream a heatmap and
#      series into an offscreen 320x240 Caliper::Embed core, export a PNG via
#      render_png, and verify the PNG file exists and is > 100 bytes (skipping
#      cleanly on GPU-less runners unless CALIPER_REQUIRE_GPU=1).
cmake_minimum_required(VERSION 3.18)

foreach(var CALIPER_BUILD_DIR CALIPER_SOURCE_DIR WORK_DIR EXPECT_VERSION)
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

function(find_built_exe build_dir name out_var)
    if(EXISTS "${build_dir}/${name}${EXE_SUFFIX}")
        set(${out_var} "${build_dir}/${name}${EXE_SUFFIX}" PARENT_SCOPE)
    elseif(EXISTS "${build_dir}/${BUILD_TYPE}/${name}${EXE_SUFFIX}")
        set(${out_var} "${build_dir}/${BUILD_TYPE}/${name}${EXE_SUFFIX}" PARENT_SCOPE)
    else()
        message(FATAL_ERROR "${name}: executable not found under ${build_dir}")
    endif()
endfunction()

function(check_no_source_refs name build_dir)
    get_filename_component(src_real "${CALIPER_SOURCE_DIR}" REALPATH)
    foreach(file CMakeCache.txt build.ninja)
        if(NOT EXISTS "${build_dir}/${file}")
            continue()
        endif()
        file(READ "${build_dir}/${file}" text)
        foreach(root "${CALIPER_SOURCE_DIR}" "${src_real}")
            foreach(sub sdk src include cpp examples third_party instruments cmake)
                string(FIND "${text}" "${root}/${sub}/" at)
                if(NOT at EQUAL -1)
                    message(FATAL_ERROR "${name}: ${file} refers to the source tree (${root}/${sub}/)")
                endif()
            endforeach()
        endforeach()
    endforeach()
endfunction()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
set(prefix "${WORK_DIR}/prefix")
run("Installing the Caliper C++ package"
    "${CMAKE_COMMAND}" --install "${CALIPER_BUILD_DIR}" --config "${BUILD_TYPE}" --prefix "${prefix}" --component cpp)

# ---- 1. Verify installed layout ----
set(package "${prefix}/lib/cmake/Caliper")
set(required_files
    include/caliper-cpp/caliper/caliper.hpp
    include/caliper-cpp/caliper/torch.hpp
    include/caliper-cpp/caliper/live.h
    include/caliper-cpp/caliper/live_net.h
    lib/cmake/Caliper/CaliperConfig.cmake
    lib/cmake/Caliper/CaliperConfigVersion.cmake
    lib/cmake/Caliper/CaliperTargets.cmake
    share/caliper-cpp/LICENSE
    share/caliper-cpp/NOTICE
)
if(APPLE)
    list(APPEND required_files
        lib/libcaliper_cpp.dylib
        lib/libcaliper_producer.dylib
    )
elseif(WIN32)
    list(APPEND required_files
        bin/caliper_cpp.dll
        lib/caliper_cpp.lib
    )
else()
    list(APPEND required_files
        lib/libcaliper_cpp.so
    )
endif()

if(WITH_EMBED)
    list(APPEND required_files
        include/caliper-cpp/caliper/embed.hpp
        include/caliper-cpp/caliper/embed.h
        include/caliper-cpp/caliper/live_views.h
        include/caliper-cpp/caliper/tensor.h
        include/caliper-cpp/caliper/arrow_c.h
        include/caliper-cpp/caliper/services/metrics_v1.h
    )
    if(APPLE)
        list(APPEND required_files lib/libcaliper_embed.dylib)
    elseif(WIN32)
        list(APPEND required_files bin/caliper_embed.dll lib/caliper_embed.lib)
    endif()
endif()

foreach(path IN LISTS required_files)
    if(NOT EXISTS "${prefix}/${path}")
        message(FATAL_ERROR "the Caliper C++ package lacks ${path}")
    endif()
endforeach()

if(EXISTS "${prefix}/include/caliper")
    message(FATAL_ERROR "the Caliper C++ package polluted caliper-sdk's include/caliper root")
endif()

file(READ "${package}/CaliperConfigVersion.cmake" version_file)
if(NOT version_file MATCHES "set\\(PACKAGE_VERSION \"${EXPECT_VERSION}\"\\)")
    message(FATAL_ERROR "CaliperConfigVersion.cmake does not record PACKAGE_VERSION \"${EXPECT_VERSION}\"")
endif()

get_filename_component(src_real "${CALIPER_SOURCE_DIR}" REALPATH)
get_filename_component(build_real "${CALIPER_BUILD_DIR}" REALPATH)
file(GLOB cmake_files "${package}/*.cmake")
foreach(file IN LISTS cmake_files)
    file(READ "${file}" text)
    foreach(root "${CALIPER_SOURCE_DIR}" "${src_real}" "${CALIPER_BUILD_DIR}" "${build_real}")
        string(FIND "${text}" "${root}" at)
        if(NOT at EQUAL -1)
            message(FATAL_ERROR "${file} leaks source or build tree path: ${root}")
        endif()
    endforeach()
endforeach()

set(configure_args "-DCMAKE_PREFIX_PATH=${prefix}" "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}")
if(GENERATOR)
    list(APPEND configure_args -G "${GENERATOR}")
endif()
if(MAKE_PROGRAM AND NOT GENERATOR MATCHES "Visual Studio")
    list(APPEND configure_args "-DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}")
endif()
if(CXX_COMPILER AND NOT GENERATOR MATCHES "Visual Studio")
    list(APPEND configure_args "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}")
endif()

# ---- 2. Unknown component must fail cleanly ----
set(bad_comp_src "${WORK_DIR}/bad_component")
set(bad_comp_build "${WORK_DIR}/bad_component-build")
file(MAKE_DIRECTORY "${bad_comp_src}")
file(WRITE "${bad_comp_src}/CMakeLists.txt"
    "cmake_minimum_required(VERSION 3.18)\n"
    "project(caliper_bad_component LANGUAGES CXX)\n"
    "find_package(Caliper 0.1 CONFIG REQUIRED COMPONENTS NonExistent)\n"
)
execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${bad_comp_src}" -B "${bad_comp_build}" ${configure_args}
    RESULT_VARIABLE bad_rc OUTPUT_VARIABLE bad_out ERROR_VARIABLE bad_out
)
if(bad_rc EQUAL 0)
    message(FATAL_ERROR "find_package(Caliper REQUIRED COMPONENTS NonExistent) unexpectedly succeeded")
endif()

# ---- 3. Consumer 1: sending_only (Caliper::Caliper) ----
set(sending_src "${WORK_DIR}/sending_only")
set(sending_build "${WORK_DIR}/sending_only-build")
file(COPY "${CALIPER_SOURCE_DIR}/tests/cpp_install/sending_only/" DESTINATION "${sending_src}")
run("Configuring sending_only" "${CMAKE_COMMAND}" -S "${sending_src}" -B "${sending_build}" ${configure_args})
run("Building sending_only" "${CMAKE_COMMAND}" --build "${sending_build}" --config "${BUILD_TYPE}")

file(READ "${sending_build}/CMakeCache.txt" sending_cache)
string(FIND "${sending_cache}" "Caliper_DIR:PATH=${prefix}/lib/cmake/Caliper" sending_dir_at)
if(sending_dir_at EQUAL -1)
    message(FATAL_ERROR "sending_only did not resolve Caliper from ${prefix}")
endif()
check_no_source_refs(sending_only "${sending_build}")
find_built_exe("${sending_build}" sending_only sending_exe)

if(APPLE)
    foreach(binary "${sending_exe}" "${prefix}/lib/libcaliper_cpp.dylib")
        execute_process(COMMAND otool -L "${binary}"
            RESULT_VARIABLE rc OUTPUT_VARIABLE otool_out ERROR_VARIABLE otool_err)
        if(NOT rc EQUAL 0)
            message(FATAL_ERROR "otool -L failed on ${binary}: ${otool_err}")
        endif()
        foreach(forbidden
                libcaliper_embed
                libcaliper_producer
                Metal
                Cocoa
                AppKit
                QuartzCore
                Foundation
                libtorch)
            string(FIND "${otool_out}" "${forbidden}" at)
            if(NOT at EQUAL -1)
                message(FATAL_ERROR "${binary} unexpectedly links ${forbidden}:\n${otool_out}")
            endif()
        endforeach()
    endforeach()

    if(PYTHON_EXECUTABLE AND MACOS_MIN)
        set(min_check_targets "${sending_exe}" "${prefix}/lib/libcaliper_cpp.dylib")
        if(EXISTS "${prefix}/lib/libcaliper_producer.dylib")
            list(APPEND min_check_targets "${prefix}/lib/libcaliper_producer.dylib")
        endif()
        if(EXISTS "${prefix}/lib/libcaliper_embed.dylib")
            list(APPEND min_check_targets "${prefix}/lib/libcaliper_embed.dylib")
        endif()
        run("Checking minimum macOS ${MACOS_MIN} on installed binaries"
            "${PYTHON_EXECUTABLE}" "${CALIPER_SOURCE_DIR}/scripts/check_macos_min.py"
            "${MACOS_MIN}" ${min_check_targets})
    endif()
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env
        "HOME=${WORK_DIR}/sending-home"
        "CALIPER_DATA_DIR=${WORK_DIR}/sending-data"
        "${sending_exe}"
    RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE out TIMEOUT 60
)
message(STATUS "sending_only output:\n${out}")
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "sending_only failed (exit ${rc})")
endif()
string(FIND "${out}" "sending_only ok:" at)
if(at EQUAL -1)
    message(FATAL_ERROR "sending_only output lacked confirmation line")
endif()

# ---- 4. Consumer 2: with_embed (Caliper::Embed, macOS and Windows) ----
if(WITH_EMBED)
    set(embed_src "${WORK_DIR}/with_embed")
    set(embed_build "${WORK_DIR}/with_embed-build")
    file(COPY "${CALIPER_SOURCE_DIR}/tests/cpp_install/with_embed/" DESTINATION "${embed_src}")
    run("Configuring with_embed" "${CMAKE_COMMAND}" -S "${embed_src}" -B "${embed_build}" ${configure_args})
    run("Building with_embed" "${CMAKE_COMMAND}" --build "${embed_build}" --config "${BUILD_TYPE}")

    file(READ "${embed_build}/CMakeCache.txt" embed_cache)
    string(FIND "${embed_cache}" "Caliper_DIR:PATH=${prefix}/lib/cmake/Caliper" embed_dir_at)
    if(embed_dir_at EQUAL -1)
        message(FATAL_ERROR "with_embed did not resolve Caliper from ${prefix}")
    endif()
    check_no_source_refs(with_embed "${embed_build}")
    find_built_exe("${embed_build}" with_embed embed_exe)

    if(WIN32 AND TORCH_DLL_DIR AND EXISTS "${TORCH_DLL_DIR}")
        get_filename_component(embed_exe_dir "${embed_exe}" DIRECTORY)
        run("Copying PyTorch DLLs next to with_embed"
            "${CMAKE_COMMAND}"
            "-DSRC_DIR=${TORCH_DLL_DIR}"
            "-DDST_DIR=${embed_exe_dir}"
            -P "${CALIPER_SOURCE_DIR}/cmake/copy_torch_dlls.cmake")
    endif()

    if(APPLE AND PYTHON_EXECUTABLE AND MACOS_MIN)
        run("Checking minimum macOS ${MACOS_MIN} on with_embed"
            "${PYTHON_EXECUTABLE}" "${CALIPER_SOURCE_DIR}/scripts/check_macos_min.py"
            "${MACOS_MIN}" "${embed_exe}")
    endif()

    set(embed_png "${WORK_DIR}/with_embed_out.png")
    set(embed_data "${WORK_DIR}/embed-data")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env
            "HOME=${WORK_DIR}/embed-home"
            "CALIPER_DATA_DIR=${embed_data}"
            "${embed_exe}" "${embed_png}" "${embed_data}"
        RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE out TIMEOUT 120
    )
    message(STATUS "with_embed output:\n${out}")
    if(rc EQUAL 0)
        if(NOT EXISTS "${embed_png}")
            message(FATAL_ERROR "with_embed did not create ${embed_png}")
        endif()
        file(SIZE "${embed_png}" png_size)
        if(NOT png_size GREATER 100)
            message(FATAL_ERROR "with_embed PNG ${embed_png} is too small (${png_size} bytes)")
        endif()
        file(READ "${embed_png}" png_magic LIMIT 8 HEX)
        if(NOT png_magic STREQUAL "89504e470d0a1a0a")
            message(FATAL_ERROR "with_embed output ${embed_png} lacks PNG signature (got ${png_magic})")
        endif()
        message(STATUS "with_embed PNG verified: ${embed_png} (${png_size} bytes)")
    elseif(out MATCHES "attach_canvas failed" AND NOT "$ENV{CALIPER_REQUIRE_GPU}" STREQUAL "1")
        message(STATUS "cpp install proof: OK up to the build; headless run skipped: no GPU")
        return()
    else()
        message(FATAL_ERROR "with_embed failed (exit ${rc})")
    endif()
endif()

message(STATUS "cpp install proof: OK (${prefix})")
