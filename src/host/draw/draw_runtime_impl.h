#pragma once
// The state of a DrawRuntime (draw_runtime.h), which draw_runtime.cpp (the
// render graph), draw_pick.cpp (the item map) and draw_text.cpp (the labels)
// share. Internal to src/host/draw.
//
// The item map and the text table read `slots`: the slot of a resource that
// the piece's pick or text names keeps a CPU copy of the version that the
// last frame showed (`shown`), with its element layout. The copy of a shown
// version never changes, thus a pick that read an earlier frame keeps it.
#include "draw/draw_runtime.h"

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace caliper_draw {

struct DrawRuntime::Impl {
    caliper_gfx::Backend* gfx = nullptr;
    bool webgpu = false;
    DrawChecks checks;
    DrawStatus status;

    // ---- the installed program
    bool installed = false;
    caliper_builder::blueprint::Piece piece;
    Instance instance;
    std::uint32_t pick_id = 0;

    // A version of a resource as one frame showed it, for the item map and the text table. It
    // never changes once made: a newer version makes a new one.
    struct Shown {
        std::int64_t step = -1;
        std::uint32_t count = 0;
        std::vector<std::uint8_t> bytes;   // count * stride bytes; empty unless the slot keeps a copy
    };
    // One published resource or buffer input of the draw half: a read-only binding of group 1.
    struct Slot {
        std::string id;                              // the resource's id, or the buffer input's name
        bool texture = false;
        caliper_builder::programs::ElementLayout layout;   // buffers
        std::uint32_t declared_count = 0;            // elements, or a texture's most texels
        std::uint32_t width = 0, height = 0;         // textures: the largest sides
        caliper_gfx::Format format = caliper_gfx::Format::RGBA8Unorm;   // textures
        std::string format_name = "rgba8unorm";      // textures: as the manifest and RESOURCE name it
        std::uint32_t tex_width = 0, tex_height = 0; // textures: the size of `tex` now
        std::uint64_t declared_bytes = 0;            // the bytes of the largest version
        caliper_gfx::Buffer buffer;                  // buffers: grown up to declared_bytes
        std::uint64_t capacity = 0;
        caliper_gfx::Texture tex;                    // textures
        bool has_version = false;
        std::int64_t step = -1;                      // the version that the next frame shows
        std::uint32_t count = 0;
        // The number of that version among all that set_resource() took, which differs for a
        // version that replaces another at the same step; 0 before the first.
        std::uint64_t serial = 0;
        bool keep_cpu = false;                       // the item map or the text table reads it
        bool unbound = false;                        // an optional buffer input left unbound: count 0
        bool index = false;                          // a render pass draws it as its index buffer
        std::vector<std::uint8_t> cpu;               // the bytes of that version, when keep_cpu
        std::uint64_t drawn_serial = 0;              // the version that the last frame showed
        std::shared_ptr<const Shown> shown;          // its copy; null before a frame showed one
        struct Resident {
            ResourceVersion version;
            std::weak_ptr<const void> owner;
            caliper_gfx::Buffer buffer;
            caliper_gfx::Texture tex;
            std::uint64_t capacity = 0;
            std::uint32_t width = 0, height = 0;
        };
        ResourceVersion source_version;
        std::weak_ptr<const void> source_owner;
        std::vector<Resident> resident;
        // Buffer inputs follow their producer's history, up to the manifest's existing keep cap.
        std::uint32_t keep = caliper_builder::blueprint::piece_limits::kKeepMax;
    };
    std::vector<Slot> slots;                         // published resources in order, then buffer inputs
    std::uint64_t versions = 0;                      // the versions set_resource() took, for Slot::serial
    std::uint64_t resource_uploads = 0;
    std::uint64_t prefetch_uploads = 0;

    // One draw buffer (`draw.buffers`), kept between frames.
    struct DrawBufferSlot {
        std::string id;
        caliper_gfx::Buffer buffer;
        std::uint64_t bytes = 0;                     // count * stride, and at least one element
        std::uint32_t stride = 0;
        caliper_builder::blueprint::BufferReset reset = caliper_builder::blueprint::BufferReset::install;
    };
    std::vector<DrawBufferSlot> buffers;

    // One offscreen target (`draw.targets`) at its scale of the host target.
    struct TargetSlot {
        std::string id;
        float scale = 1;
        std::uint32_t clear_rgba = 0;
        caliper_gfx::Texture tex;
        std::uint32_t width = 0, height = 0;
    };
    std::vector<TargetSlot> targets;

    // One pass: its program, its pipelines by host variant (bit 0 depth, bit 1 ID), its
    // bindings and its bind groups.
    struct PassSlot {
        std::string label;
        std::string wgsl, msl;
        std::vector<std::vector<std::uint32_t>> spirv;  // keeps the SPIR-V words of `entries` alive
        std::vector<std::string> names;              // keeps the entry names of `entries` alive
        std::vector<caliper_gfx::EntryDesc> entries;
        std::vector<caliper_gfx::BindingDesc> bindings;
        caliper_gfx::Program program;
        std::array<caliper_gfx::Pipeline, 4> pipelines{};
        std::array<caliper_gfx::BindGroup, 4> groups{};
        std::string vertex, fragment, compute;
    };
    std::vector<PassSlot> passes;

    // The prelude's objects and the uniforms of group 0 and 1.
    caliper_gfx::Buffer view, selection, params, counts;
    caliper_gfx::Buffer empty_key_mask, bound_key_mask;
    bool uses_key_mask = false;
    std::size_t user_pass_count = 0;
    std::optional<std::size_t> region_pass;
    std::optional<std::size_t> region_mask_pass;
    caliper_gfx::Buffer region_keys;
    std::uint64_t region_key_bytes = 0;
    caliper_gfx::Buffer pick_uniform, pick_polygon, pick_keys;
    std::vector<std::uint32_t> pick_key_values;
    std::vector<std::uint32_t> pick_secondary_keys;
    struct PickUniform {
        std::array<float, 4> hover{}, selection{}, bounds{};
        std::array<std::uint32_t, 4> meta{};
    } pick_values;
    std::vector<caliper_gfx::DrawList> color_passes;
    std::uint32_t params_bytes = 0, counts_bytes = 0;
    std::vector<std::uint8_t> params_default;
    std::vector<std::uint8_t> params_shown;  // the same packed parameters as the last encoded frame
    caliper_gfx::Sampler linear, nearest;
    caliper_gfx::Texture colormaps;                  // the fallback rows, grey ramps
    caliper_gfx::Texture bound_colormaps;            // the host's (HostTarget::colormaps) or the fallback
    bool groups_dirty = true;

    // ---- draw state
    std::uint64_t epoch = 0;
    bool epoch_known = false;
    std::uint64_t frames_since_reset = 0;
    bool first_after_reset = true;
    std::uint64_t memory_bytes = 0;

    // ---- timing: the frames submitted and not reported yet, oldest first; pass -1 is a
    // whole frame, else one pass of a measuring frame.
    struct Expected {
        std::uint64_t frame = 0;
        int pass = -1;
        bool last = false;                           // the last pass of a measuring frame
    };
    std::deque<Expected> expected;
    std::uint64_t frame_no = 0;
    std::deque<double> window;                       // the last 30 whole-frame times
    std::uint32_t over = 0;                          // frames over draw.frame_ms in a row
    bool measure = false;                            // the next frame measures each pass
    std::string measure_code;                        // the warning code of a measured frame
    std::string measure_message;
    bool panel_warned = false;                       // the active warning came from the panel budget
    std::vector<double> measured;                    // per pass of the measuring frame; < 0 none
    // A frame that is not done after kTimeoutMs by the wall clock is late: the program submits
    // no frame until it is done, and is then judged by its GPU time, or, where the backend gives
    // none, by kLateFrames late frames in a row (draw_runtime.cpp), which warn on a workspace or
    // inline piece.
    bool late = false;
    std::uint32_t late_frames = 0;
    // Frames over kHeavyMs of GPU time in a row, and their GPU time together (workspace and
    // inline pieces only).
    std::uint32_t heavy_frames = 0;
    double heavy_ms = 0;
    // A draw half without a stated frame_ms: the GPU times of its last frames and the measured
    // intervals between the frames that its panel asked for, kPacedSamples of each.
    std::deque<double> recent_gpu_ms;
    std::deque<double> interval_ms;
    bool slower_than_panel = false;                  // the active warning came from these two
};

}  // namespace caliper_draw
