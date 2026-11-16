#include "recording/zstd_codec.h"

#include <zstd.h>

namespace caliper_rec {

bool zstd_compress(const uint8_t* src, size_t n, int level, std::vector<uint8_t>* out, std::string* err) {
    const size_t bound = ZSTD_compressBound(n);
    const size_t base = out->size();
    out->resize(base + bound);
    const size_t got = ZSTD_compress(out->data() + base, bound, src, n, level);
    if (ZSTD_isError(got)) {
        out->resize(base);
        if (err) *err = std::string("zstd: ") + ZSTD_getErrorName(got);
        return false;
    }
    out->resize(base + got);
    return true;
}

bool zstd_decompress_exact(const uint8_t* src, size_t n, uint8_t* dst, size_t dst_size, std::string* err) {
    // The one-shot decoder writes at most dst_size bytes: a stream that would
    // produce more fails with "Destination buffer is too small", one that ends
    // inside a frame with "Src size is incorrect", and bytes after the last
    // frame that are not a frame with "Unknown frame descriptor". What remains
    // is a stream that ends early at a frame boundary, which the size check
    // below finds.
    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    if (!dctx) {
        if (err) *err = "zstd: out of memory";
        return false;
    }
    const size_t got = ZSTD_decompressDCtx(dctx, dst, dst_size, src, n);
    ZSTD_freeDCtx(dctx);
    if (ZSTD_isError(got)) {
        if (err) *err = std::string("zstd: ") + ZSTD_getErrorName(got);
        return false;
    }
    if (got != dst_size) {
        if (err) *err = "zstd: the data decompresses to " + std::to_string(got) + " bytes, not " + std::to_string(dst_size);
        return false;
    }
    return true;
}

}  // namespace caliper_rec
