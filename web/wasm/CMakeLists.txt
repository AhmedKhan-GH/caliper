# web/wasm: Caliper's view layer compiled to WebAssembly and drawn by the
# WebGPU HostRenderer (src/host/renderer/webgpu_renderer.*). It is its own
# Emscripten project, not part of the native build, built with the Emscripten
# release in emscripten-version.txt; web/wasm/README.md has the build command:
#
#   python scripts/build_wasm.py
#
# The output is caliper-views.wasm and its JavaScript glue caliper-views.js,
# an ES module whose default export is createCaliperViews(moduleArgs).
cmake_minimum_required(VERSION 3.22)
project(caliper_views_web C CXX)

if(NOT EMSCRIPTEN)
    message(FATAL_ERROR "web/wasm builds with Emscripten only (emcmake cmake ...)")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Native WebAssembly exception handling across Luau, UI bindings, and the module
# so luaL_error, LUA_ERRMEM, and Luau::ParseError unwind C++ RAII cleanly.
add_compile_options(-fwasm-exceptions)

get_filename_component(CALIPER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(TP "${CALIPER_ROOT}/third_party")

option(CALIPER_WEB_CLOSURE "Run the Closure compiler over the JavaScript glue (Release)" ON)

# ---- the view layer, without the native embed core ---------------------------
# The live views, the embed v1.2 views and the hosted core (embed_views.cpp,
# split out of embed_core.cpp so the instrument loader, the service registry, the
# job system and the app paths stay out), the tensor bridge, the WebGPU
# renderer with the graphics layer's core and WebGPU backend, Dear ImGui and
# ImPlot. live_unsupported.cpp is the existing
# stand-in for the shared-memory attach, which a browser does not have.
add_library(caliper_view_layer STATIC
    ${CALIPER_ROOT}/src/host/live/live_views.cpp
    ${CALIPER_ROOT}/src/host/live/live_views_draw.cpp
    ${CALIPER_ROOT}/src/host/live/live_unsupported.cpp
    ${CALIPER_ROOT}/src/host/embed/embed_views.cpp
    ${CALIPER_ROOT}/src/host/tensor_bridge.cpp
    ${CALIPER_ROOT}/src/host/renderer/webgpu_renderer.cpp
    ${CALIPER_ROOT}/src/host/renderer/webgpu_backend.cpp
    ${CALIPER_ROOT}/src/host/gfx/core.cpp
    ${CALIPER_ROOT}/src/host/ui/sternbild_fonts.cpp
    ${CALIPER_ROOT}/src/host/ui/sternbild_theme.cpp
    ${TP}/imgui/imgui.cpp
    ${TP}/imgui/imgui_draw.cpp
    ${TP}/imgui/imgui_tables.cpp
    ${TP}/imgui/imgui_widgets.cpp
    ${TP}/imgui/backends/imgui_impl_wgpu.cpp
    ${TP}/implot/implot.cpp
    ${TP}/implot/implot_items.cpp
    ${TP}/implot3d/implot3d.cpp
    ${TP}/implot3d/implot3d_items.cpp
)
target_include_directories(caliper_view_layer PUBLIC
    ${CALIPER_ROOT}/src/host
    ${CALIPER_ROOT}/src
    ${CALIPER_ROOT}/include
    ${CALIPER_ROOT}/sdk/include
    ${TP}/imgui
    ${TP}/imgui/backends
    ${TP}/implot
    ${TP}/implot3d)
# The scene view and the points view of the live views (src/host/live/live_scene.h, live_points.h)
# and what they draw through: the scene core over the graphics layer's WebGPU backend, which the
# renderer owns.
#
target_sources(caliper_view_layer PRIVATE
    ${CALIPER_ROOT}/src/host/live/live_views_scene.cpp
    ${CALIPER_ROOT}/src/host/live/ui_scene_host.cpp
    ${CALIPER_ROOT}/src/host/live/scene_overlays.cpp
    ${CALIPER_ROOT}/src/host/scene/label_layout.cpp
    ${CALIPER_ROOT}/src/host/live/live_scene.cpp ${CALIPER_ROOT}/src/host/live/scene_legacy.cpp
    ${CALIPER_ROOT}/src/host/live/scene_piece_form.cpp
    ${CALIPER_ROOT}/src/host/live/live_points.cpp

    ${CALIPER_ROOT}/src/host/scene/path.cpp
    ${CALIPER_ROOT}/src/host/scene/scene_tree.cpp
    ${CALIPER_ROOT}/src/host/scene/camera.cpp
    ${CALIPER_ROOT}/src/host/scene/labels.cpp
    ${CALIPER_ROOT}/src/host/scene/pick.cpp
    ${CALIPER_ROOT}/src/host/scene/scale_bar.cpp)

# The draw half of pieces (design/programmable-graphics.md): the same render
# graph, composer, prelude and lib modules as the app, from one source each.
# The runtime reads a PROGRAM's declaration with nlohmann/json, declared in
# cmake/Dependencies.cmake.
if(NOT COMMAND caliper_fetch_nlohmann_json)
    set(CALIPER_DEPENDENCIES_DECLARATIONS_ONLY ON)
    include("${CALIPER_ROOT}/cmake/Dependencies.cmake")
    unset(CALIPER_DEPENDENCIES_DECLARATIONS_ONLY)
endif()
caliper_fetch_nlohmann_json()
caliper_fetch_luau()
foreach(_luau_target Luau.Common Luau.Ast Luau.Bytecode Luau.Compiler Luau.VM Luau.Analysis Luau.Config Luau.EqSat)
    if(TARGET ${_luau_target})
        target_compile_options(${_luau_target} PRIVATE -fwasm-exceptions)
    endif()
endforeach()
target_link_libraries(caliper_view_layer PUBLIC nlohmann_json::nlohmann_json PRIVATE Luau.VM Luau.Compiler Luau.Analysis)
target_sources(caliper_view_layer PRIVATE
    ${CALIPER_ROOT}/src/host/ui_piece/ui_anim.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_gestures.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_host_modules.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_lint.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_vm.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_audio_vm.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_vm_widgets.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_vm_graphics.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_vector.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_imgui.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_imgui_widgets.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_imgui_graphics.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_piece_fonts.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_piece_input.cpp
    ${CALIPER_ROOT}/src/host/ui_piece/ui_piece_replay.cpp)
# The theme and the fonts read the design tokens (generated header and font files) that the
# native build uses, from the one declaration in cmake/SternbildTokens.cmake.
include("${CALIPER_ROOT}/cmake/SternbildTokens.cmake")
target_link_libraries(caliper_view_layer PUBLIC sternbild::tokens)
get_target_property(_sternbild_fonts_dir sternbild::tokens STERNBILD_FONTS_DIR)
include("${CALIPER_ROOT}/src/builder/programs/programs_text.cmake")
caliper_programs_text_source(_caliper_programs_text_cpp)
target_sources(caliper_view_layer PRIVATE
    ${CALIPER_ROOT}/src/host/draw/draw_runtime.cpp
    ${CALIPER_ROOT}/src/host/draw/key_mask.cpp
    ${CALIPER_ROOT}/src/host/draw/draw_pick.cpp
    ${CALIPER_ROOT}/src/host/draw/draw_text.cpp
    ${CALIPER_ROOT}/src/builder/programs/pieces.cpp
    ${CALIPER_ROOT}/src/builder/programs/piece_checks.cpp
    ${CALIPER_ROOT}/src/builder/programs/compose_draw.cpp
    ${_caliper_programs_text_cpp})
target_include_directories(caliper_view_layer PUBLIC ${CALIPER_ROOT}/src/builder/include)
# The scene view draws the programs of its panel (live_scene.cpp with CALIPER_HAVE_DRAW), from the
# feeds of the module's programs (src/web_programs.cpp), as the app's scene view does. The scene's
# rectangle (live_views_scene.cpp) needs the same definition: without it, a click's frame pick gives
# no item and the programs' text tables give no labels.
set_property(SOURCE ${CALIPER_ROOT}/src/host/live/live_scene.cpp ${CALIPER_ROOT}/src/host/live/scene_legacy.cpp ${CALIPER_ROOT}/src/host/live/live_views_scene.cpp ${CALIPER_ROOT}/src/host/live/ui_scene_host.cpp
    APPEND PROPERTY COMPILE_DEFINITIONS CALIPER_HAVE_DRAW=1)
# The scene view also draws every shape of its scene with the library pieces, through the app's
# converter (src/host/draw/scene_pieces.cpp, CALIPER_HAVE_SCENE_PIECES as the app's caliper_draw_host
# defines it). Unsupported input reports a scene error.
#
# The converter reads each library piece from its piece.toml with the blueprint library's reader
# (piece_from_toml), thus the module compiles the sources of the blueprint library that the reader needs,
# with toml++ at the native build's pin. The linker keeps only what the reader reaches.
caliper_fetch_tomlplusplus()
set(_blueprint "${CALIPER_ROOT}/src/builder/blueprint")
add_library(caliper_blueprint_reader STATIC
    ${_blueprint}/annotation.cpp
    ${_blueprint}/colormaps.cpp
    ${_blueprint}/common.cpp
    ${_blueprint}/control.cpp
    ${_blueprint}/entity.cpp
    ${_blueprint}/json_form.cpp
    ${_blueprint}/reference.cpp
    ${_blueprint}/blueprint.cpp
    ${_blueprint}/state.cpp
    ${_blueprint}/toml_form.cpp)
target_include_directories(caliper_blueprint_reader PUBLIC ${CALIPER_ROOT}/src/builder/include)
target_compile_options(caliper_blueprint_reader PRIVATE -fwasm-exceptions)
target_link_libraries(caliper_blueprint_reader PUBLIC nlohmann_json::nlohmann_json PRIVATE tomlplusplus::tomlplusplus)
target_sources(caliper_view_layer PRIVATE ${CALIPER_ROOT}/src/host/draw/scene_pieces.cpp)
set_property(SOURCE ${CALIPER_ROOT}/src/host/live/live_scene.cpp ${CALIPER_ROOT}/src/host/live/scene_legacy.cpp ${CALIPER_ROOT}/src/host/draw/scene_pieces.cpp
    APPEND PROPERTY COMPILE_DEFINITIONS CALIPER_HAVE_SCENE_PIECES=1)
target_link_libraries(caliper_view_layer PUBLIC caliper_blueprint_reader)
target_compile_definitions(caliper_view_layer PUBLIC IMGUI_IMPL_WEBGPU_BACKEND_DAWN CALIPER_HAVE_UI_VM=1)
# The scene core's arithmetic without contraction, as natively (the root CMakeLists.txt's caliper_scene),
# so that both compute the same uniform bytes; WebAssembly has no fused multiply-add, so this only
# states it.
set_source_files_properties(${CALIPER_ROOT}/src/host/scene/scene_tree.cpp ${CALIPER_ROOT}/src/host/scene/camera.cpp
    ${CALIPER_ROOT}/src/host/scene/labels.cpp ${CALIPER_ROOT}/src/host/scene/pick.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
# The WebGPU port must be named when compiling too: it provides webgpu.h.
target_compile_options(caliper_view_layer PUBLIC --use-port=emdawnwebgpu -fwasm-exceptions)
# The points view draws its points with the library piece points@1 (live_points.cpp with
# CALIPER_HAVE_DRAW and CALIPER_HAVE_LIBRARY_PIECES), as the app's points view does. The pieces come
# from their piece.toml through src/host/draw/library_pieces.cpp and the blueprint library's reader above,
# which the scene view's converter also reads its pieces with.
target_sources(caliper_view_layer PRIVATE ${CALIPER_ROOT}/src/host/draw/library_pieces.cpp)
set_property(SOURCE ${CALIPER_ROOT}/src/host/live/live_points.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    CALIPER_HAVE_DRAW=1 CALIPER_HAVE_LIBRARY_PIECES=1)

# ---- the wire protocol v3 codec (shared with the native NetSource) ---------------
add_library(caliper_wire STATIC
    ${CALIPER_ROOT}/src/host/net/wire.cpp
    ${CALIPER_ROOT}/src/host/net/wire_controls.cpp
    ${CALIPER_ROOT}/src/host/net/wire_scene.cpp
    ${CALIPER_ROOT}/src/host/net/wire_timelines.cpp
    ${CALIPER_ROOT}/src/host/net/wire_programs.cpp
    ${CALIPER_ROOT}/src/host/net/json.cpp)
target_include_directories(caliper_wire PUBLIC ${CALIPER_ROOT}/src/host ${CALIPER_ROOT}/include)

# ---- the app's instrument page ---------------------------------------------------
# The blueprint runtime of the app (src/host/blueprint_runtime), which draws an instrument page in
# the app, draws it in the module too (design: Browser Session Control, PR 1). It comes without its
# offscreen canvas (Metal) and without blueprint_session_source.cpp, the runtime's only uses of the
# builder session and of the workspace folder: the module gives its own panel source, step history
# and workspace pieces (src/page_runtime.cpp). The builder files that the runtime calls are in the same
# static library, so that the linker takes only what the runtime reaches, and
# -sERROR_ON_UNDEFINED_SYMBOLS names anything that is still missing. The runtime is compiled with the
# draw defines of the app's caliper_draw_host, as the app compiles it.
set(_runtime "${CALIPER_ROOT}/src/host/blueprint_runtime")
set(_builder "${CALIPER_ROOT}/src/builder")
add_library(caliper_page_runtime STATIC
    ${_runtime}/blueprint_annotations.cpp
    ${_runtime}/blueprint_controls.cpp
    ${_runtime}/blueprint_entities.cpp
    ${_runtime}/blueprint_layout.cpp
    ${_runtime}/blueprint_mirror.cpp
    ${_runtime}/blueprint_prepare.cpp
    ${_runtime}/blueprint_runtime.cpp
    ${_runtime}/blueprint_shortcuts.cpp
    ${_runtime}/blueprint_transport.cpp
    ${_runtime}/component_kit.cpp
    ${_builder}/blueprint/layout.cpp
    ${_builder}/catalog/catalog_entry.cpp
    ${_builder}/catalog/text_util.cpp
    ${_builder}/commands/command.cpp
    ${_builder}/loaders/tensor.cpp
    ${_builder}/loaders/tensor_ops.cpp
    ${_builder}/programs/compose_derive.cpp
    ${_builder}/programs/piece_reflection.cpp
    ${_builder}/programs/sandbox.cpp
    ${_builder}/session/evaluation_scope.cpp
    ${_builder}/session/event.cpp
    ${_builder}/session/history.cpp
    ${_builder}/session/page_snapshot.cpp
    ${_builder}/session/panel_snapshot.cpp
    ${_builder}/session/piece_library.cpp
    ${_builder}/session/resolve_served.cpp
    ${_builder}/session/run_control.cpp
    ${_builder}/session/values.cpp
    ${_builder}/text/bound_text.cpp
    ${CALIPER_ROOT}/src/host/draw/draw_host.cpp
    ${CALIPER_ROOT}/src/host/pages/project_loading_surfaces.cpp)
target_include_directories(caliper_page_runtime PRIVATE ${_builder}/session ${CALIPER_ROOT}/src)
target_compile_definitions(caliper_page_runtime PRIVATE
    CALIPER_HAVE_DRAW=1 CALIPER_HAVE_SCENE_PIECES=1 CALIPER_HAVE_LIBRARY_PIECES=1)
target_link_libraries(caliper_page_runtime PUBLIC caliper_view_layer PRIVATE tomlplusplus::tomlplusplus)

# ---- the module ----------------------------------------------------------------
add_executable(caliper-views
    src/main.cpp
    src/net_source.cpp
    src/source_poll.cpp
    src/web_services.cpp
    src/web_input.cpp
    src/page_style.cpp
    src/fonts.cpp
    src/gfx_selftest.cpp
    src/scene_selftest.cpp
    src/points_parity.cpp
    src/web_programs.cpp
    src/web_ui_piece.cpp
    src/draw_parity.cpp
    src/scene_parity.cpp
    src/page_runtime.cpp
)
# fonts.cpp embeds the native app's faces from the design token package (C23 #embed).
set_source_files_properties(src/fonts.cpp PROPERTIES
    COMPILE_OPTIONS "--embed-dir=${_sternbild_fonts_dir};-Wno-c23-extensions"
    OBJECT_DEPENDS "${_sternbild_fonts_dir}/IBMPlexSansCondensed-Regular.ttf;${_sternbild_fonts_dir}/SourceCodePro-Regular.ttf")
target_compile_options(caliper-views PRIVATE -fwasm-exceptions)
target_link_libraries(caliper-views PRIVATE caliper_page_runtime caliper_view_layer caliper_wire websocket.js)
target_link_options(caliper-views PRIVATE
    --use-port=emdawnwebgpu
    -fwasm-exceptions
    -sMODULARIZE=1
    -sEXPORT_ES6=1
    -sEXPORT_NAME=createCaliperViews
    -sENVIRONMENT=web
    -sFILESYSTEM=0
    # The heap starts at 16 MiB and grows as needed. Its 2 GiB ceiling covers
    # 512 MiB of kept resources, two 256 MiB assemblies, pick copies, scene
    # arrays, and frame decoding. This ceiling allocates no memory at startup.
    -sINITIAL_MEMORY=16MB
    -sALLOW_MEMORY_GROWTH=1
    -sMAXIMUM_MEMORY=2048MB
    -sERROR_ON_UNDEFINED_SYMBOLS=1
    "-sDEFAULT_LIBRARY_FUNCS_TO_INCLUDE=$UTF8ToString,$stringToNewUTF8,$stringToUTF8OnStack,$stackSave,$stackRestore,$specialHTMLTargets"
    "-sEXPORTED_FUNCTIONS=_main,_malloc,_free,_caliper_views_set_data_view,_caliper_views_set_toggle,_caliper_views_reset_view,_caliper_views_set_link,_caliper_views_gfx_selftest,_caliper_views_scene_selftest,_caliper_views_draw_parity,_caliper_views_scene_parity,_caliper_views_points_parity,_caliper_views_colormap_keys,_caliper_views_feed_program,_caliper_views_feed_resource,_caliper_views_set_cursor,_caliper_views_clear_resources,_caliper_views_feed_frame,_caliper_views_select,_caliper_views_set_starting,_caliper_views_feed_ui_piece,_caliper_views_feed_ui_data,_caliper_views_feed_ui_state,_caliper_views_feed_ui_audio,_caliper_views_page_apply,_caliper_views_page_request,_caliper_views_page_info,_caliper_views_page_stats,_caliper_views_page_action,_caliper_views_page_connection,_caliper_views_destroy"
    "-sEXPORTED_RUNTIME_METHODS=ccall,UTF8ToString,stringToNewUTF8,HEAPU8"
)
if(CALIPER_WEB_CLOSURE AND CMAKE_BUILD_TYPE STREQUAL "Release")
    target_link_options(caliper-views PRIVATE --closure=1)
endif()

# The loader and the demo page sit beside the module in the build directory,
# which is the set of files a server hands out (README.md, "Serving").
add_custom_command(TARGET caliper-views POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_CURRENT_SOURCE_DIR}/caliper-views-loader.js
            ${CMAKE_CURRENT_SOURCE_DIR}/demo.html
            $<TARGET_FILE_DIR:caliper-views>/)
