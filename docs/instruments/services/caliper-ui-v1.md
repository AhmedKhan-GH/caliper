# caliper.ui.v1

Service id `caliper.ui.v1` gives an instrument the ImGui, ImPlot, and ImPlot3D contexts and allocator handoff of Caliper App.

## Calls

<!-- c-api calls sdk/include/caliper/services/ui_v1.h -->

## Types

<!-- c-api types sdk/include/caliper/services/ui_v1.h level=3 -->

## Ids

<!-- c-api ids sdk/include/caliper/services/ui_v1.h -->

## Semantics

- **Context lifetime.** Caliper App owns the three context pointers (`imgui_context`, `implot_context`, and `implot3d_context`). They stay valid from `initialize()` through `cleanup()`. They never change while the instrument runs, so an instrument may cache them.
- **Allocator handoff is mandatory.** An instrument links its own copy of Dear ImGui, and that copy has its own allocator globals. Before the instrument makes any ImGui, ImPlot or ImPlot3D allocation, it MUST call `imgui_allocators(...)`. It then installs the returned `(alloc, free, user_data)` triple into its copy with `ImGui::SetAllocatorFunctions` and sets the current context to the app context. If the instrument skips this, it allocates on its own heap while the app frees on another heap. This is the cross-DLL heap mismatch. The Caliper SDK function `ui::connect` does the whole handoff during `initialize()`. A hand-written C instrument must do the handoff itself.
- **UI thread only.** Every function in this header and every ImGui call on the shared context must run on the app UI thread. This is the same thread that calls the `frame()` function of the instrument. The context has no locking, and a call from a worker thread is undefined behavior. Put long or blocking work in background jobs.

## Instrument Process

The instrument host owns the ImGui, ImPlot, and ImPlot3D contexts and the allocator functions. Connect to these contexts on the UI thread of the instrument process. This thread also calls the instrument frame function.
