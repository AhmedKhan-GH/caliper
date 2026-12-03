#pragma once
// Component Kit foundation (M15): standard-library UI component naming,
// resolution and caching from PieceLibrary::builtin(), persistent per-context
// UiPanelHost caching with stale-frame collection, and Sternbild token-only
// static source verification.
#include "blueprint_runtime/blueprint_runtime.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_limits.h"

#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/blueprint/control.h>

#include <imgui.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_gfx {
class Backend;
struct ProgramDesc;
}  // namespace caliper_gfx

namespace caliper_host {

inline constexpr std::uint32_t kComponentKitVersion = 1;

// Standard-library component name for a blueprint panel primitive:
// "panel_<primitive>" for the eight declarative primitives, or "" for Primitive::ui.
std::string_view panel_component_name(caliper_builder::blueprint::Primitive primitive);

// Standard-library component name for a blueprint control kind:
// "control_<kind>".
std::string_view control_component_name(caliper_builder::blueprint::ControlKind kind);

// Resolved built-in UI component from PieceLibrary::builtin().
struct LibraryUiComponent {
    std::string name;
    std::uint32_t version = kComponentKitVersion;
    std::string hash;
    std::string ui_source;
    double frame_ms = caliper_ui::limits::kFrameMsDefault;
};

// Looks up and caches a built-in library UI component by name and version.
// Returns nullptr when the library lacks the piece or it has no [ui] script.
const LibraryUiComponent* find_library_ui_component(
    std::string_view name,
    std::uint32_t version = kComponentKitVersion);

// Converts BlueprintLook into caliper_ui::UiLookColors for component rendering.
caliper_ui::UiLookColors component_ui_look(const BlueprintLook& look);

// Acquires (or creates) a persistent UiPanelHost cached per (ImGuiContext*, ImGuiID),
// keeping ImGui ActiveId and IsItemDeactivatedAfterEdit() stable across multi-frame
// mouse drags. Automatically collects stale entries once per ImGui frame.
// Returns nullptr if no ImGui context is current.
caliper_ui::UiPanelHost* acquire_component_host(
    ImGuiID host_id,
    const LibraryUiComponent& component,
    std::string_view instance_id,
    caliper_ui::UiSceneProvider* scene_provider = nullptr);

// Registers a default UiSceneProvider for stock components drawn on the current
// ImGui context when no per-view scene provider is attached (e.g., offscreen
// standalone draws).
void set_component_scene_provider(caliper_ui::UiSceneProvider* provider);
caliper_ui::UiSceneProvider* component_scene_provider();

using ComponentBackendOpener = std::function<bool(
    std::unique_ptr<caliper_gfx::Backend>* owned,
    caliper_gfx::Backend** out_gfx,
    const caliper_gfx::ProgramDesc** out_programs)>;
void set_component_backend_opener(ComponentBackendOpener opener);
const ComponentBackendOpener& component_backend_opener();

// Stores the latest draw output for `host_id` on the current ImGui context so
// offscreen checks (OffscreenPanelRenderer::check_blueprint) can inspect control
// frame_ms, runtime errors, clipped text, and overlapping text.
void record_component_draw_output(ImGuiID host_id, const caliper_ui::UiPanelDrawOutput& output);

// Returns the latest recorded draw output for `host_id` on the current ImGui
// context, or nullopt if none has been recorded.
std::optional<caliper_ui::UiPanelDrawOutput> last_component_draw_output(ImGuiID host_id);

// Clears / returns the most recently drawn component's draw output on the
// current ImGui context, regardless of host_id.
void clear_last_drawn_component_output();
std::optional<caliper_ui::UiPanelDrawOutput> last_drawn_component_output();
caliper_ui::UiPanelHost* last_drawn_component_host();

// Evicts cached component hosts on the current ImGui context that have been idle
// for more than `max_idle_frames` frames. Returns the number of evicted hosts.
std::size_t collect_component_hosts(int max_idle_frames = 120);

// Returns the number of live cached component hosts on the current ImGui context.
std::size_t component_host_count();

// A Sternbild token-only policy violation detected in a library component ui.luau.
struct ComponentTokenViolation {
    int line = 1;
    std::string code;
    std::string message;
};

struct ComponentTokenCheck {
    std::vector<ComponentTokenViolation> violations;
    bool ok() const { return violations.empty(); }
};

// Verifies that a library component's ui.luau uses ONLY Sternbild `theme` tokens:
// rejects any `theme.rgba(` call, any `0x` hex color literal, any numeric literal
// `size = <number>` font size, and any `display` font reference.
ComponentTokenCheck check_component_tokens(std::string_view luau_source);

}  // namespace caliper_host
