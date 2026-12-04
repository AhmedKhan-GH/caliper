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
FetchContent_Declare(apache_arrow
    GIT_REPOSITORY https://github.com/apache/arrow.git
    GIT_TAG apache-arrow-19.0.1
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR cpp
    ${_arrow_exclude})
FetchContent_MakeAvailable(apache_arrow)
