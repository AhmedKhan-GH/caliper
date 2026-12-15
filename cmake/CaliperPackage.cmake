# Unified Caliper C++ CMake package (`Caliper`) and its `cpp` install component.
#
# `cmake --install <build> --prefix <prefix> --component cpp` installs what a
# C++ project outside this repository needs with find_package(Caliper CONFIG):
#
#   lib/libcaliper_cpp.dylib                  Sending library (macOS); .so on Linux;
#   bin/caliper_cpp.dll, lib/caliper_cpp.lib  Sending library (Windows).
#   lib/libcaliper_producer.dylib             Lazy Metal GPU producer runtime (macOS).
#   lib/libcaliper_embed.dylib                Optional Embed runtime (macOS);
#   bin/caliper_embed.dll, lib/caliper_embed.lib  Optional Embed runtime (Windows).
#   include/caliper-cpp/caliper/              C++17 headers (caliper.hpp, torch.hpp,
#                                             embed.hpp) and C ABI headers under an
#                                             isolated root that never collides with
#                                             caliper-sdk's include/caliper/.
#   lib/cmake/Caliper/                        CaliperConfig.cmake, version file, and
#                                             exported Caliper::Caliper target (plus
#                                             optional Caliper::Embed component).
#   share/caliper-cpp/                        LICENSE and NOTICE.

if(NOT TARGET caliper_cpp)
    return()
endif()

if(NOT DEFINED CALIPER_VERSION_CPP_PACKAGE)
    include("${CMAKE_CURRENT_LIST_DIR}/caliper_versions.gen.cmake")
endif()
set(CALIPER_CPP_PACKAGE "${CALIPER_VERSION_CPP_PACKAGE}")

include(CMakePackageConfigHelpers)

# ---- Sending library (Caliper::Caliper) ----
install(TARGETS caliper_cpp
    EXPORT CaliperTargets
    LIBRARY DESTINATION lib COMPONENT cpp
    ARCHIVE DESTINATION lib COMPONENT cpp
    RUNTIME DESTINATION bin COMPONENT cpp
)

# Optional lazy GPU producer runtime sits next to libcaliper_cpp.dylib so
# dlopen via @loader_path finds it automatically. Marked OPTIONAL so a caller
# who builds only `--target caliper_cpp` can still run `cmake --install --component cpp`.
if(APPLE AND TARGET caliper_producer_shared)
    install(TARGETS caliper_producer_shared
        LIBRARY DESTINATION lib COMPONENT cpp OPTIONAL
    )
endif()

install(FILES
    "${CMAKE_SOURCE_DIR}/cpp/include/caliper/caliper.hpp"
    "${CMAKE_SOURCE_DIR}/cpp/include/caliper/torch.hpp"
    "${CMAKE_SOURCE_DIR}/include/caliper/live_net.h"
    DESTINATION include/caliper-cpp/caliper
    COMPONENT cpp
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    install(FILES
        "${CMAKE_SOURCE_DIR}/cpp/include/caliper/detail/local_cuda.hpp"
        "${CMAKE_SOURCE_DIR}/cpp/include/caliper/detail/torch_cuda.hpp"
        DESTINATION include/caliper-cpp/caliper/detail
        COMPONENT cpp
    )
endif()

# ---- Optional Embed component (Caliper::Embed on macOS and Windows) ----
# caliper_embed stays solely in CaliperEmbedTargets (no EXPORT here) so
# --component embed stays isolated while install(TARGETS) still scrubs build
# RPATHs cleanly on macOS.
if((APPLE OR WIN32) AND TARGET caliper_embed)
    install(TARGETS caliper_embed
        LIBRARY DESTINATION lib COMPONENT cpp OPTIONAL
        ARCHIVE DESTINATION lib COMPONENT cpp OPTIONAL
        RUNTIME DESTINATION bin COMPONENT cpp OPTIONAL
    )

    install(FILES
        "${CMAKE_SOURCE_DIR}/cpp/include/caliper/embed.hpp"
        "${CMAKE_SOURCE_DIR}/include/caliper/embed.h"
        "${CMAKE_SOURCE_DIR}/include/caliper/live.h"
        "${CMAKE_SOURCE_DIR}/include/caliper/live_views.h"
        "${CMAKE_SOURCE_DIR}/sdk/include/caliper/tensor.h"
        "${CMAKE_SOURCE_DIR}/sdk/include/caliper/arrow_c.h"
        DESTINATION include/caliper-cpp/caliper
        COMPONENT cpp
    )
    install(DIRECTORY "${CMAKE_SOURCE_DIR}/sdk/include/caliper/services/"
        DESTINATION include/caliper-cpp/caliper/services
        COMPONENT cpp
    )
endif()

# ---- CMake package config ----
install(EXPORT CaliperTargets
    NAMESPACE Caliper::
    DESTINATION lib/cmake/Caliper
    COMPONENT cpp
)

write_basic_package_version_file(
    "${CMAKE_BINARY_DIR}/CaliperConfigVersion.cmake"
    VERSION ${CALIPER_CPP_PACKAGE}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    "${CMAKE_SOURCE_DIR}/cmake/CaliperConfig.cmake.in"
    "${CMAKE_BINARY_DIR}/CaliperConfig.cmake"
    INSTALL_DESTINATION lib/cmake/Caliper
)

install(FILES
    "${CMAKE_BINARY_DIR}/CaliperConfig.cmake"
    "${CMAKE_BINARY_DIR}/CaliperConfigVersion.cmake"
    DESTINATION lib/cmake/Caliper
    COMPONENT cpp
)

install(FILES
    "${CMAKE_SOURCE_DIR}/LICENSE"
    "${CMAKE_SOURCE_DIR}/NOTICE"
    DESTINATION share/caliper-cpp
    COMPONENT cpp
)
