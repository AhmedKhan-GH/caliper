# Vendored imnodes

This directory holds a vendored copy of `imnodes` for the Caliper Node Editor (`design/node-editor.md`).

| Field | Value |
|---|---|
| Upstream Repository | `https://github.com/Nelarius/imnodes` |
| License | MIT (`LICENSE.md`) |
| Pinned Commit | `2d0c280b07b2f62b120034811cc6e41251673961` |

## Local Adaptations

Caliper applies small patches so `imnodes` fits Dear ImGui `1.92.9 WIP`, thread-local contexts, strict warnings, and sanitizers:

- Declare `GImNodes` as `thread_local` in `imnodes_internal.h` and `imnodes.cpp` so each thread binds its own context without races.
- Destroy active `ImNodeData` slots in `~ImNodesEditorContext()` so `ImNodeData::PinIndices` frees its memory on context teardown.
- Initialize `AttributeFlagStack` from `context->CurrentAttributeFlags` instead of `GImNodes` during `Initialize()`.
- Guard `IMGUI_DEFINE_MATH_OPERATORS` with `#ifndef` in `imnodes_internal.h`.
- Leave newly created splitter channels empty under Dear ImGui `1.92+` so `ImDrawListSplitter::SetCurrentChannel` initializes draw commands cleanly.
- Pass `ImGuiChildFlags_Borders` and `ImGuiChildFlags_None` to `ImGui::BeginChild`, clamp tiny minimap bounds away from zero, fix an uninitialized minimap hover color in classic and light presets, and add missing `break` and `default` statements for `-Wall -Wextra`.
- Remove destroyed node and link indices from selection lists in `ObjectPoolUpdate`, and reset active click interactions that target destroyed nodes, links, or pins.
