#include "recording/thinning.h"

#include "caliper/live_net.h"

namespace caliper_rec {

uint32_t thinning_band(uint64_t n, uint64_t N, uint64_t h) {
    if (h == 0) h = 1;
    if (n >= N) return 0;
    const uint64_t d = N - 1 - n;
    if (d < h) return 0;
    uint32_t b = 0;
    // h * (2^(b+1) - 1) <= d, without overflow: 2^(b+1) - 1 <= d / h.
    const uint64_t q = d / h;
    while (b < 62 && ((1ull << (b + 1)) - 1) <= q) ++b;
    return b;
}

bool thinning_keeps(uint64_t n, uint64_t N, uint64_t h) {
    const uint32_t b = thinning_band(n, N, h);
    return b == 0 || (n & ((1ull << b) - 1)) == 0;
}

bool thinnable(const Entry& e) {
    if (e.flags & (kFlagStatic | kFlagReturns)) return false;
    return e.type == CALIPER_NET_MSG_SNAPSHOT || e.type == CALIPER_NET_MSG_SCENE_UPDATE;
}

uint64_t thinning_kept(uint64_t N, uint64_t h) {
    uint64_t kept = 0;
    for (uint64_t n = 0; n < N; ++n)
        if (thinning_keeps(n, N, h)) ++kept;
    return kept;
}

}  // namespace caliper_rec
