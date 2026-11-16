#pragma once
// crc32.h: the CRC-32 of MCAP (ISO-HDLC, the polynomial 0xEDB88320 reflected,
// initial value and final XOR 0xFFFFFFFF, as zlib's crc32()). MCAP uses it for
// chunks, attachments, the data section and the summary section.
#include <cstddef>
#include <cstdint>

namespace caliper_rec {

// A running CRC: update() any number of times, value() at any point.
class Crc32 {
public:
    void update(const void* data, size_t n);
    uint32_t value() const { return ~state_; }
    void reset() { state_ = 0xFFFFFFFFu; }
    // Continues as if the `len_b` bytes whose CRC is `crc_b` had been passed to update().
    void append_crc(uint32_t crc_b, uint64_t len_b);

private:
    uint32_t state_ = 0xFFFFFFFFu;
};

uint32_t crc32(const void* data, size_t n);

// The CRC of A followed by B from crc32(A), crc32(B) and B's length, as zlib's
// crc32_combine(): the writer gets a chunk's CRC and the data section's from
// one pass over a large frame.
uint32_t crc32_combine(uint32_t crc_a, uint32_t crc_b, uint64_t len_b);

// The table implementation, which update() uses where the CPU has no CRC32
// instructions; for the tests that compare the two.
uint32_t crc32_soft_for_tests(const void* data, size_t n);

}  // namespace caliper_rec
