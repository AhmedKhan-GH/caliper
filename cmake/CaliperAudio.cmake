# Desktop miniaudio playback engine (src/host/audio/audio_engine.cpp).
# Linked only into desktop playback targets (caliper, caliper_blueprint_runtime,
# and test_audio_engine). Headless libraries (caliper_host_lib, caliper_sdk,
# caliper_ui_vm, caliper_view_layer) stay free of OS audio link dependencies.

if(TARGET caliper_audio_engine)
    return()
endif()

get_filename_component(_CALIPER_AUDIO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

if(EMSCRIPTEN)
    add_library(caliper_audio_engine INTERFACE)
    target_include_directories(caliper_audio_engine INTERFACE
        "${_CALIPER_AUDIO_ROOT}/src/host"
    )
    return()
endif()

add_library(caliper_audio_engine STATIC
    "${_CALIPER_AUDIO_ROOT}/src/host/audio/audio_engine.cpp"
)
target_include_directories(caliper_audio_engine PUBLIC
    "${_CALIPER_AUDIO_ROOT}/src/host"
)
target_include_directories(caliper_audio_engine SYSTEM PRIVATE
    "${_CALIPER_AUDIO_ROOT}/third_party/miniaudio"
)
set_target_properties(caliper_audio_engine PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)
if(NOT MSVC)
    target_compile_options(caliper_audio_engine PRIVATE -Wall -Wextra)
endif()

if(APPLE)
    # audio_engine.cpp defines MA_NO_RUNTIME_LINKING under __APPLE__ so
    # macOS compile_commands.json does not leak it into Windows include scans.
    target_link_libraries(caliper_audio_engine PRIVATE
        "-framework CoreAudio"
        "-framework AudioToolbox"
        "-framework CoreFoundation"
    )
elseif(WIN32)
    target_link_libraries(caliper_audio_engine PRIVATE ole32)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(Threads REQUIRED)
    target_link_libraries(caliper_audio_engine PRIVATE
        ${CMAKE_DL_LIBS}
        Threads::Threads
        m
    )
endif()
