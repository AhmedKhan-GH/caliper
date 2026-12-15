#pragma once

// ImGui and both plot libraries guard their default definitions with
// #ifndef. Keep one set of bindings per thread in each linked UI stack.
struct ImGuiContext;
struct ImPlotContext;
struct ImPlot3DContext;

inline thread_local ImGuiContext* caliper_imgui_context = nullptr;
inline thread_local ImPlotContext* caliper_implot_context = nullptr;
namespace ImPlot3D {
inline thread_local ImPlot3DContext* caliper_implot3d_context = nullptr;
}

#define GImGui caliper_imgui_context
#define GImPlot caliper_implot_context
#define GImPlot3D caliper_implot3d_context
