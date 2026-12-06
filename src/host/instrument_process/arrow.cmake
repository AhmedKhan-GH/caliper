# Build only the native IPC library. The app and child ship the same codec.
include(FetchContent)
set(ARROW_BUILD_SHARED OFF)
set(ARROW_BUILD_STATIC ON)
set(ARROW_IPC ON)
set(ARROW_SIMD_LEVEL NONE)
set(ARROW_RUNTIME_SIMD_LEVEL NONE)
set(ARROW_JEMALLOC OFF)
set(ARROW_MIMALLOC OFF)
set(ARROW_DEPENDENCY_SOURCE BUNDLED)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
    set(_arrow_exclude EXCLUDE_FROM_ALL)
endif()
# The release source archive of the Apache archive server, with the SHA-512 that the Apache release
# publishes beside it (apache-arrow-<version>.tar.gz.sha512). It holds the vendored flatbuffers, so this
# build downloads nothing else.
set(CALIPER_ARROW_VERSION 19.0.1)
set(CALIPER_ARROW_SHA512 524187c6f12bbb677b5d4a53e1608c69b56c83a5c8667bfe82d5a10232c33f151a8a7b5e6e26af48d1e0ca25a5d3dc885b27d9b5e798c7e07f115df8f0779516)
_caliper_download_cache(_arrow_cache apache_arrow ${CALIPER_ARROW_VERSION}.tar.gz)
FetchContent_Declare(apache_arrow
    URL https://archive.apache.org/dist/arrow/arrow-${CALIPER_ARROW_VERSION}/apache-arrow-${CALIPER_ARROW_VERSION}.tar.gz
    URL_HASH SHA512=${CALIPER_ARROW_SHA512}
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR cpp
    ${_arrow_cache}
    ${_arrow_exclude})
FetchContent_MakeAvailable(apache_arrow)
