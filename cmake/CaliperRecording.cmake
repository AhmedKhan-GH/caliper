# Recordings on MCAP (design/recordings.md): the recorder and the reader of
# src/host/recording, and the compression library they use.
#
# zstd is the pinned submodule third_party/zstd (v1.5.7, BSD-3-Clause), built
# here from its own sources as a static library: the compressor and the
# decompressor, without the assembly decoder, the legacy formats, the
# dictionary builder or threads, and with its symbols hidden, so that a shared
# library that links it never exports them. MCAP itself is written and read by
# Caliper's own code (src/host/recording/mcap.h), which needs no other library.
#
# The recording layer is POSIX for now (flock, mmap, fsync and F_FULLFSYNC), so
# it is built off Windows only; Windows parity adds its file layer.
if(NOT WIN32)
    file(GLOB CALIPER_ZSTD_SOURCES CONFIGURE_DEPENDS
        ${THIRD_PARTY_DIR}/zstd/lib/common/*.c
        ${THIRD_PARTY_DIR}/zstd/lib/compress/*.c
        ${THIRD_PARTY_DIR}/zstd/lib/decompress/*.c)
    if(NOT CALIPER_ZSTD_SOURCES)
        message(FATAL_ERROR "third_party/zstd is missing: run git submodule update --init third_party/zstd")
    endif()
    add_library(caliper_zstd STATIC ${CALIPER_ZSTD_SOURCES})
    target_include_directories(caliper_zstd PUBLIC ${THIRD_PARTY_DIR}/zstd/lib)
    target_compile_definitions(caliper_zstd PRIVATE
        ZSTD_DISABLE_ASM=1 ZSTD_LEGACY_SUPPORT=0
        ZSTDLIB_VISIBILITY= ZSTDERRORLIB_VISIBILITY=)
    set_target_properties(caliper_zstd PROPERTIES
        C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON)

    add_library(caliper_recording STATIC
        src/host/recording/crc32.cpp
        src/host/recording/zstd_codec.cpp
        src/host/recording/mcap.cpp
        src/host/recording/file_io.cpp
        src/host/recording/frame_info.cpp
        src/host/recording/index.cpp
        src/host/recording/index_builder.cpp
        src/host/recording/segment_writer.cpp
        src/host/recording/manifest.cpp
        src/host/recording/recorder.cpp
        src/host/recording/segment_reader.cpp
        src/host/recording/recovery.cpp
        src/host/recording/recording_reader.cpp
        src/host/recording/thinning.cpp
        src/host/recording/async_recorder.cpp
    )
    target_include_directories(caliper_recording PUBLIC ${CMAKE_SOURCE_DIR}/src/host)
    find_package(Threads REQUIRED)
    target_link_libraries(caliper_recording PUBLIC caliper_net Threads::Threads PRIVATE caliper_zstd)
    set_target_properties(caliper_recording PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
endif()
