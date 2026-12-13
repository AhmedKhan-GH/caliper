// The reader passes mmap addresses directly. Return the address observed
// in the kernel and an order-sensitive FNV-1a digest of each complete span.
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void digest_slot(const unsigned char* data, size_t bytes, uint64_t* result) {
    uint64_t hash = 14695981039346656037ULL;  // FNV-1a 64-bit offset basis
    for (size_t i = 0; i < bytes; ++i) hash = (hash ^ data[i]) * 1099511628211ULL;
    result[0] = reinterpret_cast<uintptr_t>(data);
    result[1] = hash;
}

bool prepare_digest() {
    // Resolve the kernel before a host function holds its stream.
    cudaFuncAttributes attrs{};
    return cudaFuncGetAttributes(&attrs, digest_slot) == cudaSuccess;
}

bool launch_digest(cudaStream_t stream, const void* data, size_t bytes, uint64_t* result) {
    digest_slot<<<1, 1, 0, stream>>>(static_cast<const unsigned char*>(data), bytes, result);
    return cudaGetLastError() == cudaSuccess;
}
