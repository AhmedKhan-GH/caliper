#pragma once

#include "gfx/gfx.h"
#include "pick_mask.h"

#include <map>
#include <memory>
#include <set>
#include <string>

namespace caliper_draw {

// One store per backend. GPU consumers share the buffer, CPU consumers share its last copy.
class KeyMasks {
public:
    struct Space {
        caliper_gfx::Buffer buffer;
        std::shared_ptr<caliper_pick::MaskSnapshot> snapshot = std::make_shared<caliper_pick::MaskSnapshot>();
        std::uint32_t capacity = 0;
        std::uint64_t version = 0;
        std::uint64_t cpu_hover_seq = 0, cpu_selection_seq = 0;
        std::uint64_t hover_version = 0, selection_version = 0;
        caliper_gfx::Texture staging;
        caliper_gfx::Readback pending;
        std::uint64_t pending_version = 0;
        std::uint32_t pending_capacity = 0;
        std::uint64_t requested_frame = 0;
        std::uint32_t convergence_frames = 0;
        double readback_us = 0, region_gpu_ms = -1;
        caliper_gfx::Serial region_serial = 0;
        std::uint64_t changed_frame = 0, pending_changed_frame = 0;
        std::uint64_t hover_owner = 0;
        // Views hold this token while their draw groups reference the buffer.
        std::shared_ptr<const int> consumer = std::make_shared<const int>(0);
        std::uint64_t used_frame = 0;
    };

    using Capture = std::shared_ptr<const void>;

    KeyMasks(caliper_gfx::Backend& gfx, const caliper_gfx::ProgramDesc* programs, bool allow_blocking = true);
    ~KeyMasks();
    Space* ensure(const std::string& name, std::uint32_t capacity);
    const std::map<std::string, Space>& spaces() const { return spaces_; }
    // A suspended frame can still change its private GPU mask before it publishes.
    const std::map<std::string, Space>& published_spaces() const { return frame_active_ ? saved_spaces_ : spaces_; }
    std::shared_ptr<const caliper_pick::MaskSnapshot> snapshot(const std::string& name);
    void mirror(const std::string& name, const caliper_pick::MaskSnapshot& copy, std::uint64_t hover_seq, std::uint64_t selection_seq,
                bool mirror_hover = true, bool mirror_selection = true);
    Capture capture_selection(const std::string& name);
    bool has_capture(const Capture& capture) const;
    bool apply_captured_selection(const std::string& name, const Capture& capture);
    std::uint64_t change(Space& space, bool selection = false, bool from_mirror = false);
    const std::set<std::string>& mutated_selection_spaces() const { return frame_mutated_selection_spaces_; }
    bool operation(Space& space, std::uint32_t operation, caliper_gfx::Texture ids = {},
                   std::uint32_t pick_id = 0, int x = -1, int y = -1, caliper_gfx::Buffer keys = {});
    // Native waits only for the script copy, after all GPU highlight passes submit.
    void readback(std::uint64_t frame);
    void poll(std::uint64_t frame);
    bool pending() const;
    std::uint64_t version() const { return version_; }
    std::uint64_t readback_bytes() const { return readback_bytes_; }
    std::uint64_t memory_bytes() const;
    bool begin_frame();
    void finish_frame(bool commit);

private:
    struct CapturedMask {
        caliper_gfx::Buffer buffer;
        std::uint32_t capacity = 0;
    };
    struct CaptureToken;
    void discard_captured(std::uint64_t id);

    caliper_gfx::Backend& gfx_;
    caliper_gfx::Program program_;
    caliper_gfx::Pipeline pipeline_;
    caliper_gfx::Texture empty_ids_;
    caliper_gfx::Buffer empty_keys_;
    std::shared_ptr<int> lifetime_ = std::make_shared<int>(0);
    std::map<std::string, Space> spaces_;
    std::map<std::string, Space> saved_spaces_;
    std::map<std::uint64_t, CapturedMask> captured_;
    std::uint64_t next_capture_id_ = 0;
    std::set<std::string> frame_mutated_selection_spaces_;
    bool frame_active_ = false;
    std::uint64_t version_ = 0, frame_ = 0;
    std::uint64_t readback_bytes_ = 0;
    bool blocking_ = false;
};

}  // namespace caliper_draw
