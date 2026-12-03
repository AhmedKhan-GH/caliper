#pragma once
// caliper_draw: the draw half of a program in a viewer
// (design/programmable-graphics.md, Render Graph, Draw State, Safety of
// Draws, Picking and Text).
//
// One DrawRuntime runs the draw half of one program, an instance of a piece,
// in one scene view, on that view's backend of the graphics layer
// (gfx/gfx.h). It decodes the piece's manifest and its files from a PROGRAM
// message, checks the piece's hash against the pin, runs the checks of the
// sandbox before it makes any program or pipeline, composes each pass with
// programs/pieces.h, creates the pipelines, allocates the resources, the draw
// buffers and the offscreen targets, and records the passes of one frame in
// their declared order into a frame of their own, so that the layer's GPU
// time of a submit is the program's time. The app and the browser module
// compile this same file: on Metal the composed WGSL goes through caliper-wgsl
// with its bounds checks to MSL, and on WebGPU it goes to the device as it is.
//
// The scene view owns the camera, the host target (color, ID and depth),
// the pick readback, the labels and the step cursor; it gives each frame's
// values in FrameInputs. Every function runs on the view's frame thread.
// Params that follow controls or state reach it as the packed bytes of the
// struct Params; a piece reads no state variable by name.
//
// Safety (design/programmable-graphics.md, Safety of Draws): the host cannot
// stop a pass on the GPU, thus the runtime never waits for one. The host
// reports each submit's GPU time with frame_done() and the age of the oldest
// pending one with frame_pending(). A program over draw.frame_ms on 30 frames
// in a row records one frame with each pass in its own submit. It then sets a
// program.draw_over_time warning that names the costliest pass and keeps
// running. The warning clears when the frame time returns within the limit. A
// frame pending after 1 s by the wall clock is late, and the program submits
// no frame until it finishes, because a training run on the same GPU can delay
// a valid frame. The scene view then keeps its last picture and draws the
// whole frame when the late frame is done: a late frame draws late, and is
// never dropped. A late frame that the driver ended stops any program with
// program.draw_timeout, because the platform reports a failure. The other
// rules of time depend on the origin of the piece (Instance::from). A library
// piece has no time-based stop: it stays running, and late while late. A
// workspace or inline piece gets the program.draw_over_time warning and keeps
// running when frames over 250 ms of GPU time in a row pass 1 s together, or
// without GPU timestamps when 3 late frames come in a row. It stops with
// program.draw_timeout only when one frame stays pending past the hang guard
// kHangGuardMs. A resource, draw buffer or target over draw.memory_mb stops
// any program with program.draw_over_memory. A stopped program releases its
// objects and draws nothing, while other panel programs keep drawing. Nothing
// here throws.
#include "gfx/gfx.h"

#include <caliper_builder/programs/pieces.h>

#include <array>
#include <map>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace caliper_draw {

using caliper_builder::programs::Verdict;

// HANG GUARD, not a frame budget: a frame of a workspace or inline piece that stays pending this
// long by the wall clock stops its program with program.draw_timeout, because its pass may never
// end. A library piece has no such stop. The value is the largest per-platform base value of
// Chromium's GPU watchdog, after which Chromium treats a GPU thread without progress as hung and
// ends the GPU process. Thus this guard never calls a frame hung before the browser's base
// watchdog would, on any platform. Apple documents no duration for Metal: the system ends a
// command buffer that runs too long with MTLCommandBufferErrorTimeout, which reaches the runtime
// as a late frame that the driver ended and stops any piece. On Metal the guard is only a backstop.
// source: Chromium gpu/ipc/common/gpu_watchdog_timeout.h, kGpuWatchdogTimeout (Windows 30 s, macOS
// 25 s, other platforms 15 s), chromium/src main at 0dc2ecbd5d0c.
inline constexpr double kHangGuardMs = 30000.0;

// The checks and the helpers of programs/pieces.h that the runtime runs
// before it makes anything (Check Order 2, 4 and 5, and the layouts). The
// app and the browser give pieces(); a test may give others, to reach the
// render graph in a tree whose piece checks are not built.
struct DrawChecks {
    Verdict (*manifest)(const caliper_builder::blueprint::Piece&) = nullptr;
    Verdict (*source)(std::string_view, std::size_t) = nullptr;
    caliper_builder::programs::Resolved (*resolve)(const caliper_builder::blueprint::Piece&) = nullptr;
    Verdict (*layout)(const caliper_builder::blueprint::Layout&, caliper_builder::programs::ElementLayout*) = nullptr;
    std::string (*hash)(const caliper_builder::blueprint::Piece&) = nullptr;
    // The functions of programs/pieces.h.
    static DrawChecks pieces();
};

// The instance that a viewer draws: the program's id, its bindings and the
// scene panel of its draw half. The piece holds the manifest and the
// resolved files (common.wgsl and draw.wgsl, imports included).
struct Instance {
    std::string program;
    std::map<std::string, std::string> bind;   // input name to program:<id>/<resource> for a buffer input
    std::string panel;
    // The origin of the piece (the pin's `from`), which selects the rules of time: a library piece
    // has no time-based stop; a workspace or inline piece warns, and stops on the hang guard. A
    // caller that does not know the origin keeps the default, and thus the guards.
    caliper_builder::blueprint::PieceFrom from = caliper_builder::blueprint::PieceFrom::workspace;
};

// One version of a published resource: the bytes of a RESOURCE message, or
// a version that the step history kept. The bytes stay the caller's.
struct ResourceVersion {
    std::string resource;            // the resource's id, or a buffer input's name
    std::int64_t step = -1;          // the step of the derive pass that wrote it
    std::uint32_t count = 0;         // valid elements; a texture's 32-bit words; a narrow buffer's words
    const std::uint8_t* bytes = nullptr;
    std::size_t size = 0;            // count * stride: the bytes
    // A texture's size in this version and its format (rgba8unorm when empty), which must be the
    // format of the manifest; both sides 0 for a version without texels.
    std::uint32_t width = 0, height = 0;
    std::string format;
    // A buffer of narrow elements (u8 or u16): the exact element count of the version, of which `count`
    // holds the words; unset for any other buffer, whose count is its elements.
    std::optional<std::uint32_t> elements;
    // A number that the source gives each version, which differs for a version that replaces
    // another at the same step (the step history's ResourceVersion::serial); 0 when it has none.
    std::uint64_t serial = 0;
    std::shared_ptr<const void> owner;  // Optional owner of immutable bytes for retained frames.
};

// What one frame showed of a program's item map: the copy of the version of its resource, with
// the program, the map and the element layout that drew it. A pick keeps it from the frame that
// its readback reads until the readback answers, so that the item's fields come from that frame's
// version, not from a newer one that arrived since (DrawRuntime::pick_shown). Empty when the
// program has no item map or no frame showed a version.
struct ShownItems {
    std::shared_ptr<const void> state;   // draw_pick.cpp
    // Identity of the immutable resource version, including replacements at the same step.
    std::shared_ptr<const void> version;
    explicit operator bool() const { return state != nullptr; }
};

// One entry of the linked selection (CaliperSelected of the prelude).
struct Selected {
    std::uint32_t pick = 0;          // the pick id of the program that wrote it
    std::uint32_t item = 0;
    std::uint32_t flags = 0;         // bit 0: the newest pick
    std::array<std::int32_t, 4> index{-1, -1, -1, -1};
};

// What the scene view gives one frame of a program: the values of
// CaliperView, the selection, and the packed bytes of `params`.
struct FrameInputs {
    std::array<float, 16> clip_from_world{};
    std::array<float, 16> world_from_clip{};
    std::array<float, 16> view_from_world{};
    std::array<float, 4> eye{};
    std::array<float, 4> viewport{};
    std::array<float, 4> pointer{};
    double time_s = 0;               // seconds since the install in this view
    double dt_s = 0;                 // seconds since the previous frame
    float pixel_ratio = 1;
    std::int64_t cursor_step = -1;
    std::int64_t latest_step = -1;
    bool live = true;
    bool cursor_moved = false;       // a command, a key or the transport moved the cursor
    // The attachment and the epoch of the resources: a change (a new attachment, or a version
    // at an earlier step than the newest of the same attachment) zeroes every draw buffer.
    std::uint64_t epoch = 0;
    std::vector<Selected> selection; // at most kMaxSelected
    // Shared by every draw in one key space. The caller owns this buffer.
    caliper_gfx::Buffer key_mask;
    std::array<float, 4> pick_hover{};
    std::array<float, 4> pick_selection{};
    std::vector<std::uint8_t> params;   // the generated struct Params, in the manifest's order
    // The scissor of the passes into the host target: x, y, width and height in pixels, clamped to
    // the target; the whole target when absent. The scene view gives its shapes the picture of a
    // camera looked through, as the scene core scissors its own draws.
    std::array<std::uint16_t, 4> scissor{0, 0, 0xffff, 0xffff};
};

// The host target of the scene view, which the program's passes with the
// target "host" write: color RGBA8Unorm, ID RG32Uint (pick_id, item) and
// depth Depth32Float. The ID and the depth may be absent, as in a 2-D panel.
struct HostTarget {
    caliper_gfx::Texture color;
    caliper_gfx::Texture id;
    caliper_gfx::Texture depth;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    // The host's colormaps, caliper_colormaps of the prelude: RGBA8, 256 texels wide, one row
    // for each colormap id of the graphics layer (gfx/colormap_tables.h), sampled. Absent, the
    // runtime binds grey ramps.
    caliper_gfx::Texture colormaps;
};

// A picked element of the item map: the resource's element `item` at the
// step that the frame showed, with the fields that the map names.
struct PickedItem {
    std::string program;
    std::uint32_t item = 0;
    std::int64_t step = -1;
    std::vector<std::pair<std::string, double>> fields;
    // The first four scalar integer fields of the item map, in its order, as tensor indices;
    // -1 where there are fewer, or for a value above the range of i32.
    std::array<std::int32_t, 4> index{-1, -1, -1, -1};
};

// A label of the text table: a world position, its text and its priority,
// which the scene view places with place_labels() (blueprint_runtime/label_layout.h).
struct Label {
    std::array<float, 3> position{};
    std::string text;
    float priority = 0;
    caliper_builder::blueprint::TextAlign align = caliper_builder::blueprint::TextAlign::placed;   // the text table's
};

// The state of the program in this view (design/programmable-graphics.md, Status).
// review: a program of a foreign blueprint whose piece hash nobody reviewed yet
// (design/gpu-programs.md, Provenance); the host installs nothing for it.
enum class DrawState { waiting, compiled, running, refused, stopped, review };

struct DrawStatus {
    DrawState state = DrawState::waiting;
    double frame_ms = -1;            // the median GPU time of the last 30 frames; < 0 when unknown
    double frame_limit_ms = 0;       // draw.frame_ms
    std::uint64_t memory_bytes = 0;  // resources, draw buffers and targets
    std::uint64_t memory_limit_bytes = 0;
    std::int64_t resource_step = -1; // the step of the resources of the last frame
    std::uint64_t frames = 0;
    // The draw records that the last call of encode() put into its frames: one for each render
    // pass that drew instances. A pass into an offscreen target counts as one record, as a pass
    // into the host target does. A compute pass's dispatch, a skipped pass and the clear of an
    // offscreen target do not count. 0 when that call drew nothing or returned early (not
    // installed or not running, late, no target, a slot without a version, a refusal).
    std::uint32_t draws = 0;
    std::uint64_t instances = 0;     // the sum of the instance counts of those records
    Verdict error;                   // the refusal or the stop; `where` names the pass, e.g. "draw.passes[2]"
    Verdict warning;                 // the frame-budget warning; `where` names the pass, e.g. "draw.passes[2]"
    int pass = -1;                   // the index of the pass that the error or warning names, or -1
    std::string entry;               // that pass's entry point (its fragment for a render pass)
};

class DrawRuntime {
public:
    // `webgpu`: the backend takes WGSL as it is (the browser module); else
    // the runtime translates each composed module with caliper-wgsl to MSL.
    DrawRuntime(caliper_gfx::Backend& gfx, bool webgpu, DrawChecks checks = DrawChecks::pieces());
    ~DrawRuntime();
    DrawRuntime(const DrawRuntime&) = delete;
    DrawRuntime& operator=(const DrawRuntime&) = delete;

    // Decodes the piece and the instance from the JSON metadata "declaration"
    // of a PROGRAM message and its sections "common" and "draw", and checks
    // the piece's hash against the pin (piece.hash_mismatch). The app decodes
    // the JSON of its own blueprint with the same function, so that both viewers
    // read one form.
    //
    // The declaration holds "id" (or "program"), "piece" (the pin: name, version, hash, and the
    // optional origin from, which Instance::from takes, workspace when absent), "manifest" (the
    // keys of piece.toml), "bind" and "panel". The sections may hold the
    // author's files or the files with the imports resolved (the lib modules before
    // common.wgsl, and "::" rewritten to "__"); the decoder returns the author's files, whose
    // hash is the pin's. The pin's hash covers derive.wgsl too, thus a viewer checks it only
    // with that section (`derive_wgsl`); without it every hash differs.
    static Verdict decode(std::string_view declaration_json, std::string_view common_wgsl, std::string_view draw_wgsl,
                          caliper_builder::blueprint::Piece* piece, Instance* instance,
                          const DrawChecks& checks = DrawChecks::pieces(), std::string_view derive_wgsl = {});

    // Checks, composes and compiles each pass, then allocates the draw
    // buffers and the targets. `pick_id` is the program's id in the ID
    // target, which the scene view gives out. A program that is installed
    // again replaces this one and starts with zeroed buffers.
    Verdict install(const caliper_builder::blueprint::Piece& piece, const Instance& instance, std::uint32_t pick_id);
    // Releases every object of the program.
    void remove();

    // Gives the version of one resource that the next frame shows: the
    // newest version at or before the cursor. A version larger than the
    // resource's declared bytes is program.resource_too_large.
    Verdict set_resource(const ResourceVersion& version);
    // Uploads a retained version once. The caller then selects the displayed version with set_resource().
    Verdict prefetch_resource(const ResourceVersion& version);
    std::uint64_t resource_uploads() const;
    // Uploads needed by the displayed version, excluding background history uploads.
    std::uint64_t presentation_uploads() const;

    // Records the program's passes of one frame into frames that it appends to
    // `frames`: one frame, or one for each pass while it measures its passes.
    // The scene view submits each on its own, in order, after the scene's
    // frame. False when the program draws nothing in this frame (not
    // installed, stopped, a resource without a version, or a refusal, which
    // stops it). Applies the reset rules of the draw buffers.
    bool encode(std::vector<caliper_gfx::Frame>* frames, const FrameInputs& in, const HostTarget& target);
    // Reports one completed frame in the order of encode(): `gpu_ms` comes from
    // layer timestamps (< 0 when absent), and `wall_ms` is the elapsed time from
    // submit until completion, an upper bound without GPU timestamps. Over
    // draw.frame_ms on 30 frames in a row records a program.draw_over_time
    // warning and keeps running, and a frame within the limit clears it. A late
    // frame (frame_pending) that a timestamped backend gives no time for (the
    // driver ended it) stops any program with program.draw_timeout. For a
    // workspace or inline piece, frames over 250 ms of GPU time in a row that
    // pass 1 s together, or 3 late frames in a row without timestamps, record a
    // program.draw_over_time warning, and the program keeps running; a library
    // piece gets neither. A frame with caliper_gfx::kGpuMsForgotten is done and
    // is not judged.
    void frame_done(double gpu_ms, double wall_ms = -1);
    // Reports the wall-clock wait of the oldest pending frame: after 1 s the
    // frame is late and no new frame submits until completion. A workspace or
    // inline piece stops with program.draw_timeout when the wait passes the hang
    // guard kHangGuardMs; a library piece stays running and late.
    void frame_pending(double waited_ms);
    // Whether a pending frame passed 1 s and blocks new submits until completion; never for a
    // stopped program.
    bool late() const;
    // The layer refused a submitted frame (Backend::last_error()): the program
    // stops with program.layer_refused; the panel's other programs go on.
    void frame_refused(const std::string& why);
    // Records a warning after one measured frame that names the costliest pass,
    // for a panel whose programs exceed 16.7 ms together. `message` gives the
    // panel total.
    void request_warning(const char* code, const std::string& message);
    // Clears a panel warning when the panel total returns within 16.7 ms.
    void clear_panel_warning();
    // The step of the version of a resource or buffer input that the next frame shows; -1
    // before its first version.
    std::int64_t resource_step(const std::string& resource) const;
    // Changes after each accepted resource update, including a retained version.
    std::uint64_t resource_revision(const std::string& resource) const;
    // The camera that the piece selects, the instance and the pick id.
    caliper_builder::blueprint::CameraMode camera() const;
    const Instance& instance() const;
    std::uint32_t pick_id() const;
    bool uses_key_mask() const;
    caliper_gfx::Buffer pick_keys() const;
    bool supports_region() const;
    std::uint32_t pick_capacity() const;
    void set_pick_keys(const std::vector<std::uint32_t>& keys,
                       const std::vector<std::uint32_t>& secondary_keys = {});
    // Replays only host render passes. Compute state and frame counters stay unchanged.
    // A target replaces the cached attachments when the host allocates a new image.
    void encode_color(caliper_gfx::Frame* frame, const HostTarget* target = nullptr) const;
    // Rectangle (kind 1) or polygon (kind 2), in physical viewport pixels.
    bool encode_region(caliper_gfx::Frame* frame, std::uint32_t kind, const std::array<float, 4>& bounds,
                       const std::vector<std::array<float, 2>>& polygon);

    // The item map's fields of `item` in the version of the last frame, or
    // nothing when the program has no map or no such element.
    std::optional<PickedItem> pick(std::uint32_t item) const;
    // What the last frame showed of the item map, for a pick that reads that frame.
    ShownItems shown_items() const;
    // The item map's fields of `item` in the version that `shown` holds, or nothing when it is
    // empty or holds no such element.
    static std::optional<PickedItem> pick_shown(std::uint32_t item, const ShownItems& shown);
    // Whether the text table declares a local hover label.
    bool has_hover_label() const;
    // The labels of the last frame. A local ID hit supplies the declared hover label.
    // It does not change a parameter, the selection, or a resource in the run.
    std::vector<Label> labels(const PickedItem* hovered = nullptr) const;

    DrawStatus status() const;

    // The runtime's state, defined in draw_runtime_impl.h and internal to src/host/draw; the
    // tests read it through internals().
    struct Impl;
    const Impl& internals() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_draw
