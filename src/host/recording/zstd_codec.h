#pragma once
// zstd_codec.h: the two zstd calls the recording layer makes, with the
// reader's checks of design/recordings.md ("Limits of the format"): a
// decompression produces exactly the size the record declares, and fails when
// the stream ends early, would produce more, or leaves bytes over.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace caliper_rec {

// Appends the zstd frame of [src, src + n) to *out. False only on an internal
// error of the library (out of memory).
bool zstd_compress(const uint8_t* src, size_t n, int level, std::vector<uint8_t>* out, std::string* err);

// Decompresses [src, src + n) into exactly dst_size bytes at dst.
bool zstd_decompress_exact(const uint8_t* src, size_t n, uint8_t* dst, size_t dst_size, std::string* err);

}  // namespace caliper_rec
