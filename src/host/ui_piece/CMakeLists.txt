# UI Pieces runtime libraries (docs/development/ui-pieces.md):
#   caliper_ui_vm     Headless Luau strict checker, compiler, and sandboxed VM
#                     (zero Dear ImGui, ImPlot, GLFW, or GPU dependencies).
#   caliper_ui_vector Immediate-mode 2-D vector surface over Dear ImGui
#                     ImDrawList (triangulation, strokes, hit-testing, text).
#   caliper_ui_imgui  Shared Dear ImGui + ImPlot + Sternbild panel host and
#                     error card renderer (linked by native blueprint runtime
#                     and Emscripten web/wasm).

get_filename_component(_CALIPER_UI_PIECE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

if(NOT COMMAND caliper_fetch_luau)
    set(_caliper_ui_saved_decl_only "${CALIPER_DEPENDENCIES_DECLARATIONS_ONLY}")
    set(_caliper_ui_had_decl_only FALSE)
    if(DEFINED CALIPER_DEPENDENCIES_DECLARATIONS_ONLY)
        set(_caliper_ui_had_decl_only TRUE)
    endif()
    set(CALIPER_DEPENDENCIES_DECLARATIONS_ONLY ON)
    include("${_CALIPER_UI_PIECE_ROOT}/cmake/Dependencies.cmake")
    if(_caliper_ui_had_decl_only)
        set(CALIPER_DEPENDENCIES_DECLARATIONS_ONLY "${_caliper_ui_saved_decl_only}")
    else()
        unset(CALIPER_DEPENDENCIES_DECLARATIONS_ONLY)
    endif()
endif()

caliper_fetch_luau()
caliper_fetch_nlohmann_json()

add_library(caliper_ui_vm STATIC
    ui_anim.cpp
    ui_gestures.cpp
    ui_host_modules.cpp
    ui_lint.cpp
    ui_vm.cpp
    ui_vm_widgets.cpp
    ui_vm_graphics.cpp
    ui_vm_wasm.cpp
    ui_wasm_reader.cpp
)
target_include_directories(caliper_ui_vm PUBLIC
    ${_CALIPER_UI_PIECE_ROOT}/src/builder/include
    ${_CALIPER_UI_PIECE_ROOT}/src
    ${_CALIPER_UI_PIECE_ROOT}/src/host
)
target_include_directories(caliper_ui_vm PRIVATE
    ${_CALIPER_UI_PIECE_ROOT}/sdk/include
)
target_link_libraries(caliper_ui_vm
    PUBLIC nlohmann_json::nlohmann_json
    PRIVATE Luau.VM Luau.Compiler Luau.Analysis
)
if(EMSCRIPTEN)
    target_compile_options(caliper_ui_vm PUBLIC -fwasm-exceptions)
endif()
# Compiled WebAssembly modules (M20), off by default: CALIPER_WITH_WASM_MODULES=ON links wasmtime.
if(NOT EMSCRIPTEN)
    include("${_CALIPER_UI_PIECE_ROOT}/cmake/CaliperWasmtime.cmake")
    if(TARGET caliper::wasmtime)
        target_sources(caliper_ui_vm PRIVATE ui_wasm_wasmtime.cpp)
        target_link_libraries(caliper_ui_vm PRIVATE caliper::wasmtime)
        target_compile_definitions(caliper_ui_vm PUBLIC CALIPER_HAVE_WASM_MODULES=1)
    endif()
endif()
set_target_properties(caliper_ui_vm PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

if(TARGET caliper::ui_stack)
    add_library(caliper_ui_vector STATIC
        ui_vector.cpp
    )
    target_include_directories(caliper_ui_vector PUBLIC
        ${_CALIPER_UI_PIECE_ROOT}/src
        ${_CALIPER_UI_PIECE_ROOT}/src/host
    )
    target_link_libraries(caliper_ui_vector PUBLIC
        caliper::ui_stack
    )
    if(EMSCRIPTEN)
        target_compile_options(caliper_ui_vector PUBLIC -fwasm-exceptions)
    endif()
    set_target_properties(caliper_ui_vector PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
    )

    add_library(caliper_ui_imgui STATIC
        ui_imgui.cpp
        ui_imgui_widgets.cpp
        ui_imgui_graphics.cpp
        ui_piece_fonts.cpp
        ui_piece_input.cpp
        ui_piece_replay.cpp
    )
    target_link_libraries(caliper_ui_imgui PUBLIC
        caliper_ui_vm
        caliper_ui_vector
        caliper::ui_stack
        sternbild::tokens
    )
    if(TARGET caliper_sternbild_ui)
        target_link_libraries(caliper_ui_imgui PUBLIC caliper_sternbild_ui)
    endif()
    set_target_properties(caliper_ui_imgui PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
    )
elseif(TARGET caliper_view_layer)
    add_library(caliper_ui_vector STATIC
        ui_vector.cpp
    )
    target_include_directories(caliper_ui_vector PUBLIC
        ${_CALIPER_UI_PIECE_ROOT}/src
        ${_CALIPER_UI_PIECE_ROOT}/src/host
    )
    target_link_libraries(caliper_ui_vector PUBLIC
        caliper_view_layer
    )
    if(EMSCRIPTEN)
        target_compile_options(caliper_ui_vector PUBLIC -fwasm-exceptions)
    endif()
    set_target_properties(caliper_ui_vector PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
    )

    add_library(caliper_ui_imgui STATIC
        ui_imgui.cpp
        ui_imgui_widgets.cpp
        ui_imgui_graphics.cpp
        ui_piece_fonts.cpp
        ui_piece_input.cpp
        ui_piece_replay.cpp
    )
    target_link_libraries(caliper_ui_imgui PUBLIC
        caliper_ui_vm
        caliper_ui_vector
        caliper_view_layer
        sternbild::tokens
    )
    set_target_properties(caliper_ui_imgui PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
    )
endif()
