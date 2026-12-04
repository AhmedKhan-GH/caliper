#pragma once
// Minimal SHA-256 (FIPS 180-4) for content-addressing artifacts. Vendored
// implementation written from the public specification — no external
// dependency, no license encumbrance. Host-internal.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace caliper_host {

// Returns the lowercase 64-char hex digest of `len` bytes at `data`.
std::string sha256_hex(const void* data, size_t len);

// A null output computes the digest alone. An empty result indicates an I/O or size error.
std::string copy_and_hash_file(std::FILE* in, std::FILE* out, std::uintmax_t size);

}  // namespace caliper_host
