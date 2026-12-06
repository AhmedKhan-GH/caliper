# Relocatable macOS application bundle (Caliper.app) and its `app` install
# component.
#
# Inputs: the caliper target (and optionally caliper-mcp), plus sternbild::tokens
# for the house fonts and icon PNGs.
# Outputs: the caliper-bundle custom target assembling ${CMAKE_BINARY_DIR}/Caliper.app
# and `cmake --install <build> --prefix <prefix> --component app`.

if(NOT APPLE OR NOT TARGET caliper)
    return()
endif()
if(TARGET caliper-bundle)
    return()
endif()

set(CALIPER_HOST_VERSION "0.6.0")
set(_bundle_version_header "${CMAKE_SOURCE_DIR}/src/host/host_version.h")
if(EXISTS "${_bundle_version_header}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_bundle_version_header}")
    file(READ "${_bundle_version_header}" _bundle_version_text)
    if(_bundle_version_text MATCHES "kHostVersionStr[ \t]*=[ \t]*\"([0-9.]+)\"")
        set(CALIPER_HOST_VERSION "${CMAKE_MATCH_1}")
    endif()
endif()

if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    if(NOT "$ENV{MACOSX_DEPLOYMENT_TARGET}" STREQUAL "")
        set(CMAKE_OSX_DEPLOYMENT_TARGET "$ENV{MACOSX_DEPLOYMENT_TARGET}")
    elseif(DEFINED CALIPER_MACOS_MIN)
        set(CMAKE_OSX_DEPLOYMENT_TARGET "${CALIPER_MACOS_MIN}")
    else()
        set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0")
    endif()
endif()

set(_bundle_stage "${CMAKE_BINARY_DIR}/bundle")
set(_bundle_plist "${_bundle_stage}/Info.plist")
set(_bundle_pkginfo "${_bundle_stage}/PkgInfo")
set(_bundle_iconset "${_bundle_stage}/Caliper.iconset")
set(_bundle_icns "${_bundle_stage}/Caliper.icns")
set(_bundle_app "${CMAKE_BINARY_DIR}/Caliper.app")
set(_bundle_contents "${_bundle_app}/Contents")
set(_bundle_install_script "${CMAKE_SOURCE_DIR}/scripts/install.sh")
set(_bundle_demos_json "${CMAKE_SOURCE_DIR}/src/host/demos.gen.json")

file(MAKE_DIRECTORY "${_bundle_stage}")
configure_file("${CMAKE_SOURCE_DIR}/cmake/Info.plist.in" "${_bundle_plist}" @ONLY)
file(WRITE "${_bundle_pkginfo}" "APPL????")

get_target_property(_bundle_icon_32 sternbild::tokens STERNBILD_ICON_CALIPER_PNG_32)
get_target_property(_bundle_icon_256 sternbild::tokens STERNBILD_ICON_CALIPER_PNG_256)
get_target_property(_bundle_icon_512 sternbild::tokens STERNBILD_ICON_CALIPER_PNG_512)
get_target_property(_bundle_icon_1024 sternbild::tokens STERNBILD_ICON_CALIPER_PNG_1024)
get_target_property(_bundle_font_files sternbild::tokens STERNBILD_FONT_FILES)

foreach(_bundle_prop_var IN ITEMS
        _bundle_icon_32 _bundle_icon_256 _bundle_icon_512 _bundle_icon_1024 _bundle_font_files)
    if(NOT ${_bundle_prop_var})
        message(FATAL_ERROR "CaliperBundle: missing sternbild::tokens property (${_bundle_prop_var})")
    endif()
endforeach()

add_custom_command(
    OUTPUT "${_bundle_icns}"
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${_bundle_iconset}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_bundle_iconset}"
    COMMAND /usr/bin/sips -z 16 16 "${_bundle_icon_32}" --out "${_bundle_iconset}/icon_16x16.png"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_icon_32}" "${_bundle_iconset}/icon_16x16@2x.png"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_icon_32}" "${_bundle_iconset}/icon_32x32.png"
    COMMAND /usr/bin/sips -z 64 64 "${_bundle_icon_256}" --out "${_bundle_iconset}/icon_32x32@2x.png"
    COMMAND /usr/bin/sips -z 128 128 "${_bundle_icon_256}" --out "${_bundle_iconset}/icon_128x128.png"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_icon_256}" "${_bundle_iconset}/icon_128x128@2x.png"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_icon_256}" "${_bundle_iconset}/icon_256x256.png"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_icon_512}" "${_bundle_iconset}/icon_256x256@2x.png"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_icon_512}" "${_bundle_iconset}/icon_512x512.png"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_icon_1024}" "${_bundle_iconset}/icon_512x512@2x.png"
    COMMAND /usr/bin/iconutil -c icns "${_bundle_iconset}" -o "${_bundle_icns}"
    DEPENDS
        "${_bundle_icon_32}"
        "${_bundle_icon_256}"
        "${_bundle_icon_512}"
        "${_bundle_icon_1024}"
    COMMENT "Generating Caliper.icns"
    VERBATIM
)

set(_bundle_commands
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${_bundle_app}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory
        "${_bundle_contents}/MacOS"
        "${_bundle_contents}/Resources/fonts"
        "${_bundle_contents}/Resources/icons"
        "${_bundle_contents}/PlugIns"
        "${_bundle_contents}/Frameworks"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_plist}" "${_bundle_contents}/Info.plist"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_pkginfo}" "${_bundle_contents}/PkgInfo"
    COMMAND "${CMAKE_COMMAND}" -E copy "$<TARGET_FILE:caliper>" "${_bundle_contents}/MacOS/caliper"
    COMMAND "${CMAKE_COMMAND}" -E copy "$<TARGET_FILE:caliper-instrument-host>" "${_bundle_contents}/MacOS/caliper-instrument-host"
    COMMAND /bin/chmod 0755 "${_bundle_contents}/MacOS/caliper"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_icns}" "${_bundle_contents}/Resources/Caliper.icns"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_install_script}" "${_bundle_contents}/Resources/install.sh"
    COMMAND /bin/chmod 0755 "${_bundle_contents}/Resources/install.sh"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_demos_json}" "${_bundle_contents}/Resources/demos.json"
    COMMAND "${CMAKE_COMMAND}" -E copy ${_bundle_font_files} "${_bundle_contents}/Resources/fonts"
    # The start screen's rail shows the icon in full colour (src/host/pages/app_icon.h).
    COMMAND "${CMAKE_COMMAND}" -E copy "${_bundle_icon_256}" "${_bundle_contents}/Resources/icons"
)

if(TARGET caliper-mcp)
    list(APPEND _bundle_commands
        COMMAND "${CMAKE_COMMAND}" -E copy "$<TARGET_FILE:caliper-mcp>" "${_bundle_contents}/MacOS/caliper-mcp"
        COMMAND /bin/chmod 0755 "${_bundle_contents}/MacOS/caliper-mcp"
    )
endif()

if(IS_DIRECTORY "${CMAKE_SOURCE_DIR}/docs")
    list(APPEND _bundle_commands
        COMMAND "${CMAKE_COMMAND}" -E copy_directory
            "${CMAKE_SOURCE_DIR}/docs" "${_bundle_contents}/Resources/docs"
    )
endif()

set(_bundle_mnist_files)
if(IS_DIRECTORY "${CMAKE_SOURCE_DIR}/examples/mnist")
    set(_bundle_mnist_src "${CMAKE_SOURCE_DIR}/examples/mnist")
    set(_bundle_mnist_dst "${_bundle_contents}/Resources/examples/mnist")
    set(_bundle_mnist_top_files
        demo.toml
        mnist.py
        mnist.caliper.toml
        mnist.cpp
        CMakeLists.txt
        train.ipynb
    )
    set(_bundle_mnist_subdirs
        instruments
        pieces
        recording
    )
    list(APPEND _bundle_commands
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${_bundle_mnist_dst}"
    )
    foreach(_mnist_item IN LISTS _bundle_mnist_top_files)
        if(EXISTS "${_bundle_mnist_src}/${_mnist_item}")
            list(APPEND _bundle_mnist_files "${_bundle_mnist_src}/${_mnist_item}")
            list(APPEND _bundle_commands
                COMMAND "${CMAKE_COMMAND}" -E copy
                    "${_bundle_mnist_src}/${_mnist_item}" "${_bundle_mnist_dst}/${_mnist_item}"
            )
        endif()
    endforeach()
    foreach(_mnist_dir IN LISTS _bundle_mnist_subdirs)
        if(IS_DIRECTORY "${_bundle_mnist_src}/${_mnist_dir}")
            file(GLOB_RECURSE _bundle_mnist_sub_raw CONFIGURE_DEPENDS
                "${_bundle_mnist_src}/${_mnist_dir}/*"
            )
            foreach(_mnist_file IN LISTS _bundle_mnist_sub_raw)
                if(NOT _mnist_file MATCHES "(\\.DS_Store|__pycache__|\\.pyc$)")
                    list(APPEND _bundle_mnist_files "${_mnist_file}")
                endif()
            endforeach()
            unset(_bundle_mnist_sub_raw)
            list(APPEND _bundle_commands
                COMMAND "${CMAKE_COMMAND}" -E copy_directory
                    "${_bundle_mnist_src}/${_mnist_dir}" "${_bundle_mnist_dst}/${_mnist_dir}"
            )
        endif()
    endforeach()
    list(APPEND _bundle_commands
        COMMAND /usr/bin/find "${_bundle_mnist_dst}"
            "(" -name ".DS_Store" -o -name "__pycache__" -o -name "*.pyc" ")"
            -prune -exec /bin/rm -rf "{}" "+"
    )
    unset(_bundle_mnist_src)
    unset(_bundle_mnist_dst)
    unset(_bundle_mnist_top_files)
    unset(_bundle_mnist_subdirs)
endif()

set(_bundle_agent_locks)
foreach(_lock_file IN ITEMS
        "${CMAKE_SOURCE_DIR}/src/builder/agent/uv.lock"
        "${CMAKE_SOURCE_DIR}/src/builder/agent/requirements.lock")
    if(EXISTS "${_lock_file}")
        list(APPEND _bundle_agent_locks "${_lock_file}")
    endif()
endforeach()
if(_bundle_agent_locks)
    list(APPEND _bundle_commands
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${_bundle_contents}/Resources/python"
        COMMAND "${CMAKE_COMMAND}" -E copy ${_bundle_agent_locks} "${_bundle_contents}/Resources/python"
    )
endif()

file(GLOB _bundle_web_files CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/python/caliper/_web/*.js"
    "${CMAKE_SOURCE_DIR}/python/caliper/_web/*.html"
    "${CMAKE_SOURCE_DIR}/python/caliper/_web/*.wasm"
)
if(_bundle_web_files)
    list(APPEND _bundle_commands
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${_bundle_contents}/Resources/web"
        COMMAND "${CMAKE_COMMAND}" -E copy ${_bundle_web_files} "${_bundle_contents}/Resources/web"
    )
endif()

if(CALIPER_PACKAGE_BUILD)
    if(TARGET caliper-mcp)
        list(APPEND _bundle_commands
            COMMAND /usr/bin/strip -x "${_bundle_contents}/MacOS/caliper-mcp"
        )
    endif()
    list(APPEND _bundle_commands
        COMMAND /usr/bin/strip -x "${_bundle_contents}/MacOS/caliper-instrument-host"
        COMMAND /usr/bin/strip -x "${_bundle_contents}/MacOS/caliper"
    )
endif()
if(TARGET caliper-mcp)
    list(APPEND _bundle_commands
        COMMAND /usr/bin/xattr -cr "${_bundle_app}"
        COMMAND /usr/bin/codesign --force --sign - "${_bundle_contents}/MacOS/caliper-mcp"
    )
else()
    list(APPEND _bundle_commands
        COMMAND /usr/bin/xattr -cr "${_bundle_app}"
    )
endif()
list(APPEND _bundle_commands
    COMMAND /usr/bin/codesign --force --sign - "${_bundle_contents}/MacOS/caliper-instrument-host"
    COMMAND /usr/bin/codesign --force --sign - "${_bundle_contents}/MacOS/caliper"
    COMMAND /usr/bin/codesign --force --sign - "${_bundle_app}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${_bundle_stage}/Caliper.app.stamp"
)

set(_bundle_deps
    caliper-instrument-host
    caliper
    "${_bundle_plist}"
    "${_bundle_pkginfo}"
    "${_bundle_icns}"
    "${_bundle_install_script}"
    "${_bundle_demos_json}"
    ${_bundle_font_files}
)
if(TARGET caliper-mcp)
    list(APPEND _bundle_deps caliper-mcp)
endif()
if(_bundle_mnist_files)
    list(APPEND _bundle_deps ${_bundle_mnist_files})
endif()

add_custom_command(
    OUTPUT "${_bundle_stage}/Caliper.app.stamp"
    ${_bundle_commands}
    DEPENDS ${_bundle_deps}
    COMMENT "Assembling Caliper.app bundle"
    VERBATIM
)

add_custom_target(caliper-bundle ALL
    DEPENDS "${_bundle_stage}/Caliper.app.stamp"
)

if(BUILD_TESTS)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        set(_bundle_test_args --bundle "${_bundle_app}")
        if(CALIPER_PACKAGE_BUILD)
            list(APPEND _bundle_test_args --strict-no-build-paths)
        endif()
        add_test(
            NAME caliper_app_bundle
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_app_bundle.py" ${_bundle_test_args}
        )
        set_tests_properties(caliper_app_bundle PROPERTIES LABELS "cli;packaging" TIMEOUT 120 RESOURCE_LOCK gpu)
        unset(_bundle_test_args)
    endif()
endif()

install(DIRECTORY "${CMAKE_BINARY_DIR}/Caliper.app"
    DESTINATION Applications
    USE_SOURCE_PERMISSIONS
    COMPONENT app
    OPTIONAL
)

unset(_bundle_version_header)
unset(_bundle_version_text)
unset(_bundle_stage)
unset(_bundle_plist)
unset(_bundle_pkginfo)
unset(_bundle_iconset)
unset(_bundle_icns)
unset(_bundle_app)
unset(_bundle_contents)
unset(_bundle_install_script)
unset(_bundle_demos_json)
unset(_bundle_icon_32)
unset(_bundle_icon_256)
unset(_bundle_icon_512)
unset(_bundle_icon_1024)
unset(_bundle_font_files)
unset(_bundle_web_files)
unset(_bundle_mnist_files)
unset(_bundle_commands)
