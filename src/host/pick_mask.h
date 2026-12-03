#pragma once

#include <cstdint>
#include <vector>

namespace caliper_pick {

// The maximum row count of points@1 and lines@1.
inline constexpr std::uint32_t kMaskKeysMax = 4194304;
// Hang guard for a replay snapshot, independent of the render frame rate.
inline constexpr std::uint32_t kPickSnapshotWaitMs = 10000;
inline constexpr std::uint32_t kNoKey = 0xffffffffu;

struct MaskSnapshot {
    std::uint32_t hovered = kNoKey;
    std::uint32_t count = 0;
    std::uint32_t capacity = 0;
    std::uint64_t version = 0;
    std::vector<std::uint32_t> bits;

    bool selected(std::uint32_t key) const {
        return key < capacity && (key >> 5u) < bits.size() &&
               (bits[key >> 5u] & (1u << (key & 31u))) != 0;
    }
};

}  // namespace caliper_pick
