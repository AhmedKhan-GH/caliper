#include "recording/crc32.h"

#include <cstring>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace caliper_rec {

namespace {

// Slicing-by-8 tables, built once.
struct Tables {
    uint32_t t[8][256];
    Tables() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i)
            for (int s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFFu];
    }
};

const Tables& tables() {
    static const Tables tab;
    return tab;
}

uint32_t update_soft(uint32_t c, const uint8_t* p, size_t n) {
    const Tables& tb = tables();
    while (n >= 8) {
        uint32_t lo, hi;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + 4, 4);
        lo ^= c;   // little-endian hosts only, as the rest of the format code
        c = tb.t[7][lo & 0xFF] ^ tb.t[6][(lo >> 8) & 0xFF] ^ tb.t[5][(lo >> 16) & 0xFF] ^ tb.t[4][lo >> 24] ^
            tb.t[3][hi & 0xFF] ^ tb.t[2][(hi >> 8) & 0xFF] ^ tb.t[1][(hi >> 16) & 0xFF] ^ tb.t[0][hi >> 24];
        p += 8;
        n -= 8;
    }
    while (n--) c = tb.t[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
    return c;
}

#if defined(__ARM_FEATURE_CRC32)
// The ARMv8 CRC32 instructions compute exactly this polynomial.
uint32_t update_hw(uint32_t c, const uint8_t* p, size_t n) {
    while (n && ((uintptr_t)p & 7u)) {
        c = __crc32b(c, *p++);
        --n;
    }
    while (n >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        c = __crc32d(c, v);
        p += 8;
        n -= 8;
    }
    while (n--) c = __crc32b(c, *p++);
    return c;
}
#endif

uint32_t gf2_times(const uint32_t* mat, uint32_t vec) {
    uint32_t sum = 0;
    while (vec) {
        if (vec & 1u) sum ^= *mat;
        vec >>= 1;
        ++mat;
    }
    return sum;
}

void gf2_square(uint32_t* square, const uint32_t* mat) {
    for (int n = 0; n < 32; ++n) square[n] = gf2_times(mat, mat[n]);
}

}  // namespace

void Crc32::update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
#if defined(__ARM_FEATURE_CRC32)
    state_ = update_hw(state_, p, n);
#else
    state_ = update_soft(state_, p, n);
#endif
}

void Crc32::append_crc(uint32_t crc_b, uint64_t len_b) { state_ = ~crc32_combine(value(), crc_b, len_b); }

uint32_t crc32(const void* data, size_t n) {
    Crc32 c;
    c.update(data, n);
    return c.value();
}

uint32_t crc32_combine(uint32_t crc_a, uint32_t crc_b, uint64_t len_b) {
    if (len_b == 0) return crc_a;
    uint32_t even[32], odd[32];
    odd[0] = 0xEDB88320u;   // the operator for one zero bit
    uint32_t row = 1;
    for (int n = 1; n < 32; ++n) {
        odd[n] = row;
        row <<= 1;
    }
    gf2_square(even, odd);   // two zero bits
    gf2_square(odd, even);   // four zero bits
    do {
        gf2_square(even, odd);
        if (len_b & 1u) crc_a = gf2_times(even, crc_a);
        len_b >>= 1;
        if (!len_b) break;
        gf2_square(odd, even);
        if (len_b & 1u) crc_a = gf2_times(odd, crc_a);
        len_b >>= 1;
    } while (len_b);
    return crc_a ^ crc_b;
}

// The table path is kept reachable on every host so that a test can compare it
// with the hardware path where there is one.
uint32_t crc32_soft_for_tests(const void* data, size_t n) {
    return ~update_soft(0xFFFFFFFFu, static_cast<const uint8_t*>(data), n);
}

}  // namespace caliper_rec
