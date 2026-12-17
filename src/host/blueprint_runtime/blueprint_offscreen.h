#pragma once
// Drawing a blueprint, or one panel of it, into an offscreen canvas: the path of
// caliper-blueprint-shot, of the runtime's GPU tests and of panel.render.
//
// BlueprintOffscreen owns a renderer's offscreen canvas (Metal on macOS, Vulkan on
// Linux and Windows, as `caliper shot` uses) and its own ImGui, ImPlot and ImPlot3D
// contexts in the house style. It opens no window. It needs none of the app's
// page machinery: the seam is HostRenderer's canvas, which `caliper shot`
// also draws through, and nothing of the instrument page.
//
// When another ImGui context is current as it is made (the app's, between
// two frames), its contexts share that context's font atlas, so the house
// faces of sternbild::fonts() draw in both; otherwise it loads the house
// faces itself, and sternbild::fonts() points into its atlas while it lives.
// Each thread without a current context can own one such canvas. Each call
// restores the contexts of the caller. The app can render a panel between
// two of its frames on the frame thread.
//
// OffscreenPanelRenderer draws one panel of a blueprint from resolved data and
// encodes it as PNG: the function behind panel.render, which the app plugs
// into its SessionHost with panel_render_output().
#include "blueprint_runtime/blueprint_runtime.h"

#include <caliper_builder/commands/registry.h>
#include <caliper_builder/session/session.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

struct ImGuiContext;
struct ImPlotContext;
struct ImPlot3DContext;

namespace caliper_host {

class HostRenderer;

class BlueprintOffscreen {
public:
    // A canvas of w x h pixels, or null with the reason (no GPU, no canvas).
    static std::unique_ptr<BlueprintOffscreen> create(int width, int height, float text_scale, std::string* why);
    ~BlueprintOffscreen();
    BlueprintOffscreen(const BlueprintOffscreen&) = delete;
    BlueprintOffscreen& operator=(const BlueprintOffscreen&) = delete;

    int width() const { return w_; }
    int height() const { return h_; }
    const char* renderer_name() const;
    // The renderer's device and command queue (id<MTLDevice> and id<MTLCommandQueue> on Metal), for
    // a test that makes its own backend of the graphics layer; null when it has none.
    void* native_device() const;
    void* native_queue() const;
    // Returns the graphics layer opener for this canvas. The caller owns the
    // Metal backend or borrows the canvas renderer's Vulkan backend on Linux.
    // For an unsupported renderer, the opener is empty. The canvas must outlive
    // the opener and its graphics resources.
    BlueprintRuntime::SceneLayer scene_layer() const;
    const BlueprintLook& look() const { return look_; }
    BlueprintTextures& textures() { return *textures_; }

    bool resize(int width, int height);

    // Draws `frames` frames, each calling `draw` with the canvas's area inside
    // a window that covers it, and reads the last one back as opaque RGBA8
    // rows, top row first. More than one frame lets plots settle their fit.
    bool render(int frames, const std::function<void(const ImRect& area)>& draw, std::vector<uint8_t>* rgba,
                std::string* why);

    // Draws one frame with custom `dt` (clamped to [0.001, 1.0]) and optional
    // ImGuiIO input injection queued immediately before ImGui::NewFrame().
    bool render_step(float dt, const std::function<void(ImGuiIO&)>& input,
                     const std::function<void(const ImRect& area)>& draw, std::vector<uint8_t>* rgba,
                     std::string* why);

    // Runs `fn` with this canvas's contexts current, and the caller's after.
    void with_context(const std::function<void()>& fn);

private:
    BlueprintOffscreen() = default;
    struct Saved;
    struct SceneHostHolder;
    std::unique_ptr<HostRenderer> renderer_;
    ImGuiContext* imgui_ = nullptr;
    ImPlotContext* implot_ = nullptr;
    ImPlot3DContext* implot3d_ = nullptr;
    std::unique_ptr<BlueprintTextures> textures_;
    std::unique_ptr<SceneHostHolder> scene_holder_;
    BlueprintLook look_;
    int w_ = 0, h_ = 0;
    bool canvas_ = false;
    bool owns_fonts_ = false;   // loaded the house faces into its own atlas
};

// A PNG image of one panel.
struct PanelPng {
    std::string error;    // empty on success
    std::string png;      // the encoded bytes
    int width = 0, height = 0;
    bool ok() const { return error.empty(); }
};

// A lint finding reported during offscreen checking.
struct BlueprintCheckLint {
    std::string code;
    std::string message;
    std::string where;
    int line = 0;
    int column = 0;
    std::string severity = "error";
};

// Offscreen check telemetry and PNG output for a single panel.
struct PanelCheckResult {
    caliper::SourceGate source_gate;
    bool loading = false;
    bool empty_state = false;
    bool partial_frame = false;
    std::optional<std::int64_t> shown_step;
    std::string id;
    std::string primitive;
    int width = 0;
    int height = 0;
    std::string png;  // encoded PNG bytes
    double frame_ms = 0.0;
    double frame_ms_cap = 16.0;
    std::uint64_t peak_heap_bytes = 0;
    std::int64_t heap_growth_bytes = 0;
    std::map<std::string, caliper_ui::UiGuardEntry> guard_usage;
    std::string runtime_error;
    std::vector<std::string> missing_sources;
    std::vector<std::string> empty_sources;
    std::vector<std::string> nan_sources;
    std::vector<std::string> clipped_text;
    std::vector<std::string> overlapping_text;
    bool blank_render = false;
    std::vector<BlueprintCheckLint> lint;
};

// Offscreen check telemetry for a single blueprint control.
struct ControlCheckResult {
    std::string id;
    std::string kind;
    int width = 0;
    int height = 0;
    double frame_ms = 0.0;
    double frame_ms_cap = 4.0;
    std::string runtime_error;
    std::vector<std::string> clipped_text;
    std::vector<std::string> overlapping_text;
    std::vector<BlueprintCheckLint> lint;
};

// Telemetry and full-frame PNG output for a single replayed gesture step.
struct GestureReplayStepResult {
    int step = 0;
    std::string op;
    std::string png;  // encoded PNG bytes
    std::vector<std::string> changed_panels;
    bool mutated_links = false;
    bool linked_changed = true;
    bool anim_settled = true;
};

// Offscreen check result across every panel and control of a blueprint.
struct BlueprintCheckResult {
    std::string fixture = "live";
    int width = 0;
    int height = 0;
    std::vector<BlueprintCheckResult> checks;
    std::string error;  // non-empty when the offscreen renderer itself failed to start or draw
    double total_frame_ms = 0.0;
    std::uint64_t peak_heap_bytes = 0;
    std::int64_t heap_growth_bytes = 0;
    std::map<std::string, caliper_ui::UiGuardEntry> guard_usage;
    std::vector<PanelCheckResult> panels;
    std::vector<ControlCheckResult> controls;
    std::vector<GestureReplayStepResult> replay;
    std::vector<std::string> runtime_errors;
    std::vector<std::string> missing_sources;
    std::vector<std::string> empty_sources;
    std::vector<std::string> nan_values;
    std::vector<std::string> clipped_text;
    std::vector<std::string> overlapping_text;
    std::vector<BlueprintCheckLint> lint;
    bool ok() const { return error.empty(); }
};

// What the app's SessionHost::render_panel() calls.
class PanelRenderer {
public:
    virtual ~PanelRenderer() = default;
    virtual PanelPng render_panel(const caliper_builder::blueprint::Blueprint& blueprint, const caliper_builder::PanelData& data,
                                  int width, int height) = 0;
};

// Draws the panel alone over the whole canvas, in its title strip and
// frame, as the runtime draws it in a blueprint, and encodes the last of three
// frames as PNG. It draws on `canvas` when one is given (which must outlive
// it), else on a canvas of its own, made on the first call; the canvas is
// resized for each call.
class OffscreenPanelRenderer : public PanelRenderer {
public:
    explicit OffscreenPanelRenderer(BlueprintOffscreen* canvas = nullptr, float text_scale = 1.0f, PrepareLimits limits = {});
    ~OffscreenPanelRenderer() override;
    PanelPng render_panel(const caliper_builder::blueprint::Blueprint& blueprint, const caliper_builder::PanelData& data, int width,
                          int height) override;
    // Renders every panel of `blueprint` at its exact layout rectangle within
    // `width x height` over 3 settle frames and collects PNGs and layout/runtime telemetry.
    // When `options.gestures` is non-empty, also runs isolated multi-panel gesture replay
    // with same-frame link verification without mutating the live session.
    BlueprintCheckResult check_blueprint(const caliper_builder::blueprint::Blueprint& blueprint,
                                         const std::vector<caliper_builder::PanelData>& panel_data, int width,
                                         int height,
                                         const caliper_builder::BlueprintCheckOptions& options = {});
    // The session's values and kept steps, which the panel's annotations,
    // cursor line and bound texts read; null reads their defaults.
    void set_instrument_state(caliper_builder::ValueStore* values, caliper_builder::StepHistory* history,
                              caliper_builder::DataSources* sources = nullptr) {
        values_ = values;
        history_ = history;
        sources_ = sources;
    }
    // Optional workspace path used to resolve workspace UI pieces when the
    // global program workspace is not set.
    void set_workspace(std::string workspace) { workspace_ = std::move(workspace); }

private:
    BlueprintCheckResult check_blueprint_once(const caliper_builder::blueprint::Blueprint& blueprint,
        const std::vector<caliper_builder::PanelData>& panel_data, int width, int height,
        const caliper_builder::BlueprintCheckOptions& options);
    caliper_builder::ValueStore* values_ = nullptr;
    caliper_builder::StepHistory* history_ = nullptr;
    caliper_builder::DataSources* sources_ = nullptr;
    std::string workspace_;
    BlueprintOffscreen* shared_ = nullptr;
    float text_scale_;
    PrepareLimits limits_;
    std::unique_ptr<BlueprintOffscreen> own_;
};

// The result of panel.render from a PanelPng: {"png_base64", "width",
// "height"}, or panel.render_failed with the reason.
caliper_builder::CommandOutput panel_render_output(const PanelPng& png);

// The host result payload for SessionHost::check_blueprint from a BlueprintCheckResult.
caliper_builder::CommandOutput blueprint_check_output(const BlueprintCheckResult& result);

// Standard base64 with padding.
std::string blueprint_base64(const std::string& bytes);

}  // namespace caliper_host
