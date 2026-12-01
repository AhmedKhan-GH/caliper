# Canonical MNIST demo: C++ instrument (mnist) and Caliper C++ training program (mnist_train).
#
# Standalone builds:
#   1. Instrument against an installed Caliper SDK built with LibTorch:
#        cmake -S examples/mnist -B build -DCMAKE_PREFIX_PATH=<sdk prefix>
#        cmake --build build
#   2. Caliper C++ training program against an installed Caliper package and LibTorch:
#        cmake -S examples/mnist -B build -DCALIPER_MNIST_CPP_ONLY=ON \
#              -DCMAKE_PREFIX_PATH="<caliper prefix>;<libtorch dir>"
#        cmake --build build

# --8<-- [start:instrument]
option(CALIPER_MNIST_CPP_ONLY "Configure only the standalone mnist_train C++ program" OFF)

set(_mnist_standalone FALSE)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_mnist_standalone TRUE)
    cmake_minimum_required(VERSION 3.18)
    if(APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET AND "$ENV{MACOSX_DEPLOYMENT_TARGET}" STREQUAL "")
        set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS deployment version")
    endif()
    project(mnist LANGUAGES CXX)

    if(NOT CALIPER_MNIST_CPP_ONLY)
        find_package(caliper-sdk 0.3.0 CONFIG REQUIRED)
    else()
        set(CMAKE_CXX_STANDARD 17)
        set(CMAKE_CXX_STANDARD_REQUIRED ON)
        find_package(Caliper CONFIG REQUIRED OPTIONAL_COMPONENTS Embed)
        if(APPLE AND TARGET Caliper::Embed)
            enable_language(OBJCXX)
        endif()
        find_package(Torch REQUIRED)
        if(TORCH_CXX_FLAGS)
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
        endif()
    endif()
endif()

if(COMMAND caliper_add_instrument
   AND (BUILD_TESTS OR CALIPER_BUILD_INSTRUMENTS OR (_mnist_standalone AND NOT CALIPER_MNIST_CPP_ONLY)))
    caliper_add_instrument(mnist
        SOURCES mnist.cpp
        MANIFEST mnist.caliper.toml
        TORCH)
endif()
# --8<-- [end:instrument]

if(TARGET Caliper::Caliper)
    set(_mnist_have_embed FALSE)
    if((APPLE OR WIN32) AND TARGET Caliper::Embed)
        set(_mnist_have_embed TRUE)
    endif()

    set(_mnist_train_sources train.cpp)
    if(APPLE AND _mnist_have_embed)
        list(APPEND _mnist_train_sources window_mac.mm)
        set_source_files_properties(window_mac.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    endif()

    add_executable(mnist_train ${_mnist_train_sources})
    target_link_libraries(mnist_train PRIVATE Caliper::Caliper ${TORCH_LIBRARIES})
    if(_mnist_have_embed)
        target_link_libraries(mnist_train PRIVATE Caliper::Embed)
        target_compile_definitions(mnist_train PRIVATE CALIPER_MNIST_HAVE_EMBED=1)
        if(APPLE)
            target_link_libraries(mnist_train PRIVATE "-framework AppKit")
        endif()
    endif()
    if(WIN32)
        target_compile_definitions(mnist_train PRIVATE NOMINMAX)
    endif()
    if(MSVC)
        target_compile_options(mnist_train PRIVATE /W3 /wd4251 /wd4275)
    endif()

    set_target_properties(mnist_train PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
    )
    if(APPLE AND _mnist_have_embed)
        set_target_properties(mnist_train PROPERTIES
            OBJCXX_STANDARD 17
            OBJCXX_STANDARD_REQUIRED ON
        )
    endif()

    if(NOT _mnist_standalone)
        if(APPLE AND TARGET caliper_producer_shared)
            add_dependencies(mnist_train caliper_producer_shared)
        endif()
        if(APPLE OR UNIX)
            set(_mnist_rpaths "$<TARGET_FILE_DIR:caliper_cpp>")
            if(TARGET caliper_embed)
                list(APPEND _mnist_rpaths "$<TARGET_FILE_DIR:caliper_embed>")
            endif()
            if(DEFINED LIBTORCH_DIR AND NOT "${LIBTORCH_DIR}" STREQUAL "")
                list(APPEND _mnist_rpaths "${LIBTORCH_DIR}/lib")
            endif()
            set_target_properties(mnist_train PROPERTIES BUILD_RPATH "${_mnist_rpaths}")
        endif()
        if(WIN32)
            add_custom_command(TARGET mnist_train POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:caliper_cpp> $<TARGET_FILE_DIR:mnist_train>
                COMMENT "Copying caliper_cpp.dll next to mnist_train"
            )
            if(TARGET caliper_embed)
                add_custom_command(TARGET mnist_train POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:caliper_embed> $<TARGET_FILE_DIR:mnist_train>
                    COMMENT "Copying caliper_embed.dll next to mnist_train"
                )
            endif()
        endif()
        if(MSVC AND DEFINED LIBTORCH_DIR AND NOT "${LIBTORCH_DIR}" STREQUAL "")
            add_custom_command(TARGET mnist_train POST_BUILD
                COMMAND ${CMAKE_COMMAND}
                    "-DSRC_DIR=${LIBTORCH_DIR}/lib"
                    "-DDST_DIR=$<TARGET_FILE_DIR:mnist_train>"
                    -P "${CMAKE_SOURCE_DIR}/cmake/copy_torch_dlls.cmake"
                COMMENT "Copying PyTorch DLLs to mnist_train directory"
            )
        endif()
    else()
        get_filename_component(_mnist_torch_root "${Torch_DIR}/../../.." ABSOLUTE)
        if((APPLE OR UNIX) AND EXISTS "${_mnist_torch_root}/lib")
            set_target_properties(mnist_train PROPERTIES
                BUILD_RPATH "${_mnist_torch_root}/lib"
                INSTALL_RPATH "${_mnist_torch_root}/lib"
            )
        endif()
        if(WIN32)
            add_custom_command(TARGET mnist_train POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:Caliper::Caliper> $<TARGET_FILE_DIR:mnist_train>
                COMMENT "Copying caliper_cpp.dll next to mnist_train"
            )
            if(DEFINED CALIPER_EMBED_SHARED_LIB AND EXISTS "${CALIPER_EMBED_SHARED_LIB}")
                add_custom_command(TARGET mnist_train POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${CALIPER_EMBED_SHARED_LIB}" $<TARGET_FILE_DIR:mnist_train>
                    COMMENT "Copying caliper_embed.dll next to mnist_train"
                )
            elseif(TARGET Caliper::_embed_core)
                add_custom_command(TARGET mnist_train POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:Caliper::_embed_core> $<TARGET_FILE_DIR:mnist_train>
                    COMMENT "Copying caliper_embed.dll next to mnist_train"
                )
            elseif(TARGET caliper::embed)
                add_custom_command(TARGET mnist_train POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:caliper::embed> $<TARGET_FILE_DIR:mnist_train>
                    COMMENT "Copying caliper_embed.dll next to mnist_train"
                )
            endif()
            if(EXISTS "${_mnist_torch_root}/lib")
                file(GLOB _mnist_torch_dlls "${_mnist_torch_root}/lib/*.dll")
                if(_mnist_torch_dlls)
                    add_custom_command(TARGET mnist_train POST_BUILD
                        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                            ${_mnist_torch_dlls} $<TARGET_FILE_DIR:mnist_train>
                        COMMENT "Copying PyTorch DLLs to mnist_train directory"
                    )
                endif()
            endif()
        endif()
    endif()
endif()
