#include "draw/key_mask.h"
#include "gfx/shaders/generated/programs.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace caliper_draw {
namespace gfx = caliper_gfx;
namespace {
constexpr std::uint64_t kMaskBytes = ((16ull + (caliper_pick::kMaskKeysMax / 32ull) * 4ull + 255ull) / 256ull) * 256ull;

void decode(KeyMasks::Space& space, const std::uint8_t* bytes, std::uint32_t capacity,
            std::uint64_t version) {
    // Published snapshots can belong to a frame that the host must replay.
    space.snapshot = std::make_shared<caliper_pick::MaskSnapshot>();
    auto& snapshot = *space.snapshot;
    std::memcpy(&snapshot.hovered, bytes, 4);
    std::memcpy(&snapshot.count, bytes + 4, 4);
    snapshot.capacity = capacity;
    snapshot.bits.resize((capacity + 31u) / 32u);
    std::memcpy(snapshot.bits.data(), bytes + 16, snapshot.bits.size() * 4);
    snapshot.version = version;
}
}

struct KeyMasks::CaptureToken {
    KeyMasks* owner = nullptr;
    std::weak_ptr<int> lifetime;
    std::uint64_t id = 0;

    CaptureToken(KeyMasks* owner, const std::shared_ptr<int>& life, std::uint64_t id)
        : owner(owner), lifetime(life), id(id) {}
    ~CaptureToken() {
        if (const auto alive = lifetime.lock()) {
            owner->discard_captured(id);
        }
    }
};

KeyMasks::KeyMasks(gfx::Backend& gfx, const gfx::ProgramDesc* programs, bool allow_blocking) : gfx_(gfx) {
    blocking_ = allow_blocking && (gfx_.caps().bits & gfx::kCapBlockingWait) && (gfx_.caps().bits & gfx::kCapPersistentMap);
    if (programs) {
        program_ = gfx_.create_program(programs[std::size_t(gfx::shaders::ProgramId::key_mask)]);
        if (program_) pipeline_ = gfx_.create_compute_pipeline({program_, "key_mask_op"});
    }
    empty_ids_ = gfx_.create_texture({1, 1, gfx::Format::RG32Uint, gfx::kSampled | gfx::kCopyDstTex, "empty pick IDs"});
    const std::uint32_t zero[2] = {};
    if (empty_ids_) gfx_.write_texture(empty_ids_, zero, sizeof(zero));
    empty_keys_ = gfx_.create_buffer({16, gfx::kStorage | gfx::kCopyDst, false, "identity pick keys"});
    const std::uint32_t keys[4] = {};
    if (empty_keys_) gfx_.write_buffer(empty_keys_, 0, keys, sizeof(keys));
}

KeyMasks::~KeyMasks() {
    lifetime_.reset();
    for (auto& [id, cap] : captured_)
        if (cap.buffer) gfx_.release(cap.buffer);
    captured_.clear();
    for (auto& [name, space] : saved_spaces_)
        if (space.buffer) gfx_.release(space.buffer);
    for (auto& [name, space] : spaces_) {
        if (space.pending) gfx_.release(space.pending);
        if (space.staging) gfx_.release(space.staging);
        if (space.buffer) gfx_.release(space.buffer);
    }
    if (empty_ids_) gfx_.release(empty_ids_);
    if (empty_keys_) gfx_.release(empty_keys_);
    if (pipeline_) gfx_.release(pipeline_);
    if (program_) gfx_.release(program_);
}

KeyMasks::Space* KeyMasks::ensure(const std::string& name, std::uint32_t capacity) {
    if (name.empty() || capacity > caliper_pick::kMaskKeysMax) return nullptr;
    auto& space = spaces_[name];
    space.used_frame = frame_;
    if (!space.buffer) {
        space.buffer = gfx_.create_buffer({kMaskBytes, gfx::kStorage | gfx::kCopyDst | gfx::kCopySrc,
                                          blocking_, "key-space mask"});
        if (!space.buffer) return nullptr;
        std::vector<std::uint32_t> words(kMaskBytes / 4, 0);
        words[0] = caliper_pick::kNoKey;
        words[2] = capacity;
        if (!gfx_.write_buffer(space.buffer, 0, words.data(), kMaskBytes)) return nullptr;
        space.capacity = capacity;
    } else if (capacity > space.capacity) {
        if (!gfx_.write_buffer(space.buffer, 8, &capacity, 4)) return nullptr;
        space.capacity = capacity;
    }
    return &space;
}

std::shared_ptr<const caliper_pick::MaskSnapshot> KeyMasks::snapshot(const std::string& name) {
    if (name.empty()) {
        std::shared_ptr<const caliper_pick::MaskSnapshot> latest;
        for (const auto& [key, space] : spaces_)
            if (!latest || space.snapshot->version > latest->version) latest = space.snapshot;
        return latest;
    }
    const auto it = spaces_.find(name);
    return it == spaces_.end() ? nullptr : it->second.snapshot;
}

std::uint64_t KeyMasks::change(Space& space, bool selection, bool from_mirror) {
    space.version = ++version_;
    space.changed_frame = frame_;
    (selection ? space.selection_version : space.hover_version) = space.version;
    if (selection && !from_mirror && frame_active_) {
        for (const auto& [name, entry] : spaces_) {
            if (&entry == &space) {
                frame_mutated_selection_spaces_.insert(name);
                break;
            }
        }
    }
    return space.version;
}

void KeyMasks::mirror(const std::string& name, const caliper_pick::MaskSnapshot& copy,
                      std::uint64_t hover_seq, std::uint64_t selection_seq,
                      bool mirror_hover, bool mirror_selection) {
    auto* space = ensure(name, copy.capacity);
    if (!space) return;
    if (space->cpu_hover_seq != hover_seq) {
        if (!mirror_hover || gfx_.write_buffer(space->buffer, 0, &copy.hovered, 4)) {
            space->cpu_hover_seq = hover_seq;
            if (mirror_hover) change(*space);
        }
    }
    if (space->cpu_selection_seq != selection_seq) {
        std::vector<std::uint32_t> words((space->capacity + 31u) / 32u, 0);
        std::copy_n(copy.bits.begin(), std::min(copy.bits.size(), words.size()), words.begin());
        if (!mirror_selection || (gfx_.write_buffer(space->buffer, 4, &copy.count, 4) &&
            (words.empty() || gfx_.write_buffer(space->buffer, 16, words.data(), words.size() * 4)))) {
            space->cpu_selection_seq = selection_seq;
            if (mirror_selection) change(*space, true, true);
        }
    }
    const auto version = std::uint32_t(space->version);
    gfx_.write_buffer(space->buffer, 12, &version, 4);
}

void KeyMasks::discard_captured(std::uint64_t id) {
    const auto it = captured_.find(id);
    if (it == captured_.end()) return;
    if (it->second.buffer) gfx_.release(it->second.buffer);
    captured_.erase(it);
}

KeyMasks::Capture KeyMasks::capture_selection(const std::string& name) {
    const auto it = spaces_.find(name);
    if (it == spaces_.end() || !it->second.buffer) return {};
    const auto buf = gfx_.create_buffer({kMaskBytes, gfx::kStorage, false, "captured key-space mask"});
    if (!buf) return {};
    Space target;
    target.buffer = buf;
    target.capacity = caliper_pick::kMaskKeysMax;
    if (!operation(target, 4, {}, 0, -1, -1, it->second.buffer)) {
        gfx_.release(buf);
        return {};
    }
    const auto id = ++next_capture_id_;
    captured_.emplace(id, CapturedMask{buf, it->second.capacity});
    return std::make_shared<CaptureToken>(this, lifetime_, id);
}

bool KeyMasks::has_capture(const Capture& capture) const {
    if (!capture) return false;
    const auto* token = static_cast<const CaptureToken*>(capture.get());
    return token->owner == this && token->lifetime.lock() == lifetime_ && captured_.count(token->id) > 0;
}

bool KeyMasks::apply_captured_selection(const std::string& name, const Capture& capture) {
    if (!capture) return false;
    const auto* token = static_cast<const CaptureToken*>(capture.get());
    if (token->owner != this || token->lifetime.lock() != lifetime_) return false;
    const auto it = captured_.find(token->id);
    if (it == captured_.end()) return false;
    const auto cap = it->second;
    captured_.erase(it);
    if (!cap.buffer) return false;
    auto* space = ensure(name, cap.capacity);
    if (!space) {
        gfx_.release(cap.buffer);
        return false;
    }
    if (space->pending) {
        gfx_.release(space->pending);
        space->pending = {};
    }
    change(*space, true, false);
    const bool ok = operation(*space, 5, {}, 0, -1, -1, cap.buffer);
    gfx_.release(cap.buffer);
    return ok;
}

bool KeyMasks::operation(Space& space, std::uint32_t operation, gfx::Texture ids, std::uint32_t pick_id, int x, int y,
                         gfx::Buffer keys) {
    if (!pipeline_ || !space.buffer) return false;
    gfx::BindGroupDesc desc;
    desc.program = program_;
    desc.group = 0;
    desc.entry_count = 4;
    desc.entries[0].binding = 0;
    desc.entries[0].buffer = gfx::kArena;
    desc.entries[1].binding = 1;
    desc.entries[1].buffer = space.buffer;
    desc.entries[2].binding = 2;
    desc.entries[2].texture = ids ? ids : empty_ids_;
    desc.entries[3].binding = 3;
    desc.entries[3].buffer = keys ? keys : empty_keys_;
    auto group = gfx_.create_bind_group(desc);
    if (!group) return false;
    gfx::shaders::KeyMaskOp op{};
    op.pointer[0] = x;
    op.pointer[1] = y;
    op.pick_id = pick_id;
    op.operation = operation;
    op.version = std::uint32_t(space.version);
    op.capacity = space.capacity;
    gfx::Frame frame;
    const auto offset = frame.uniform(&op, sizeof(op));
    const auto groups = (operation == 4 || operation == 5) ? (4u + (space.capacity + 31u) / 32u + 63u) / 64u :
        (operation == 0 || operation == 3) ? (space.capacity + 2047u) / 2048u : 1u;
    frame.dispatch(pipeline_, {&group, 1}, {&offset, 1}, std::max(1u, groups), 1, 1);
    const bool ok = gfx_.submit(std::move(frame)) != 0;
    gfx_.release(group);
    return ok;
}

bool KeyMasks::begin_frame() {
    if (frame_active_) return false;
    frame_mutated_selection_spaces_.clear();
    for (const auto& [name, space] : spaces_) {
        auto saved = space;
        saved.buffer = gfx_.create_buffer({kMaskBytes, gfx::kStorage, false, "saved key-space mask"});
        saved.pending = {};
        saved.staging = {};
        saved_spaces_.emplace(name, saved);
        // Copy the full allocation, including keys beyond the current capacity.
        saved.capacity = caliper_pick::kMaskKeysMax;
        if (!saved.buffer || !operation(saved, 4, {}, 0, -1, -1, space.buffer)) {
            finish_frame(true);
            return false;
        }
    }
    frame_active_ = true;
    return true;
}

void KeyMasks::finish_frame(bool commit) {
    if (!commit && frame_active_) {
        for (auto& [name, space] : spaces_) {
            if (space.pending) gfx_.release(space.pending);
            if (space.staging) gfx_.release(space.staging);
            const auto buffer = space.buffer;
            const auto consumer = space.consumer;
            const auto saved = saved_spaces_.find(name);
            if (saved != saved_spaces_.end()) {
                auto target = space;
                target.capacity = caliper_pick::kMaskKeysMax;
                operation(target, 4, {}, 0, -1, -1, saved->second.buffer);
                space = saved->second;
            } else {
                std::vector<std::uint32_t> words(kMaskBytes / 4, 0);
                words[0] = caliper_pick::kNoKey;
                gfx_.write_buffer(buffer, 0, words.data(), kMaskBytes);
                space = Space{};
            }
            space.buffer = buffer;
            space.consumer = consumer;
            space.used_frame = frame_;
            space.pending = {};
            space.staging = {};
        }
        // The color cache must replay the restored bits, even when a version rolls back.
        ++version_;
    }
    for (auto& [name, space] : saved_spaces_)
        if (space.buffer) gfx_.release(space.buffer);
    saved_spaces_.clear();
    frame_mutated_selection_spaces_.clear();
    frame_active_ = false;
}

void KeyMasks::poll(std::uint64_t frame) {
    frame_ = frame;
#ifdef __EMSCRIPTEN__
    // The browser can complete a copy between two slices of one draw.
    // Keep the same snapshot for the script and its CPU highlights until
    // merge_key_masks polls for the next draw. GPU writes still proceed.
    if (frame_active_) return;
#endif
    // One complete frame lets new views acquire their tokens before retirement.
    for (auto it = spaces_.begin(); it != spaces_.end();) {
        auto& space = it->second;
        if (!frame_active_ && space.consumer.use_count() == 1 && frame > space.used_frame + 1) {
            if (space.pending) gfx_.release(space.pending);
            if (space.staging) gfx_.release(space.staging);
            if (space.buffer) gfx_.release(space.buffer);
            it = spaces_.erase(it);
        } else ++it;
    }
    for (auto& [name, space] : spaces_) {
        if (!space.pending) continue;
        std::vector<std::uint8_t> bytes;
        if (!gfx_.take_readback(space.pending, &bytes)) continue;
        space.pending = {};
        if (space.pending_version >= space.snapshot->version &&
            bytes.size() >= 16 + ((space.pending_capacity + 31u) / 32u) * 4u) {
            decode(space, bytes.data(), space.pending_capacity, space.pending_version);
            readback_bytes_ += bytes.size();
            space.convergence_frames = std::uint32_t(frame - space.pending_changed_frame);
        }
    }
}

void KeyMasks::readback(std::uint64_t frame) {
    this->poll(frame);
    for (auto& [name, space] : spaces_) {
        if (!space.buffer || space.snapshot->version == space.version || space.pending) continue;
        if (blocking_) {
            const auto start = std::chrono::steady_clock::now();
            // CPU writes can queue uploads without a new resource-use serial.
            // A fence after those uploads covers both writes and draw passes.
            const auto serial = gfx_.submit(gfx::Frame{});
            if (!serial || !gfx_.wait(serial)) continue;
            if (const auto* bytes = static_cast<const std::uint8_t*>(gfx_.mapped(space.buffer))) {
                decode(space, bytes, space.capacity, space.version);
                readback_bytes_ += 16u + space.snapshot->bits.size() * 4u;
                if (space.region_serial) gfx_.submit_gpu_ms(space.region_serial, &space.region_gpu_ms);
                space.convergence_frames = 0;
                space.readback_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            }
            continue;
        }
        const auto rows = (16u + ((space.capacity + 31u) / 32u) * 4u + 255u) / 256u;
        if (space.staging) gfx_.release(space.staging);
        space.staging = gfx_.create_texture({64, rows, gfx::Format::R32Uint,
                                            gfx::kCopyDstTex | gfx::kCopySrcTex, "mask readback"});
        if (!space.staging) continue;
        gfx::Frame copy;
        copy.copy_buffer_to_texture(space.buffer, 0, 256, space.staging);
        if (!gfx_.submit(std::move(copy))) continue;
        space.pending = gfx_.read_texture(space.staging, 0, 0, 64, rows);
        space.pending_version = space.version;
        space.pending_changed_frame = space.changed_frame;
        space.pending_capacity = space.capacity;
        space.requested_frame = frame;
    }
}

bool KeyMasks::pending() const {
    for (const auto& [name, space] : spaces_)
        if (space.pending || space.snapshot->version != space.version) return true;
    return false;
}

std::uint64_t KeyMasks::memory_bytes() const {
    std::uint64_t bytes = (empty_ids_ ? 8u : 0u) + (empty_keys_ ? 16u : 0u);
    const auto count = [&](const auto& spaces, bool saved) {
        for (const auto& [name, space] : spaces) {
            if (space.buffer) bytes += kMaskBytes;
            const auto staging_bytes = ((16ull + ((space.pending_capacity + 31ull) / 32ull) * 4ull + 255ull) / 256ull) * 256ull;
            if (space.staging) bytes += staging_bytes;
            if (space.pending) bytes += staging_bytes;
            const auto current = spaces_.find(name);
            if (space.snapshot && (!saved || current == spaces_.end() || current->second.snapshot != space.snapshot))
                bytes += sizeof(caliper_pick::MaskSnapshot) + space.snapshot->bits.capacity() * sizeof(std::uint32_t);
        }
    };
    count(spaces_, false);
    count(saved_spaces_, true);
    bytes += captured_.size() * kMaskBytes;
    return bytes;
}
}  // namespace caliper_draw
