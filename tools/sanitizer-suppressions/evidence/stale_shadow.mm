// Evidence for tools/sanitizer-suppressions/tsan.txt, "Stale Shadow of Released Memory".
//
// ThreadSanitizer on macOS can keep the access history (the shadow) of a freed heap block. Memory
// that the kernel or a system framework maps at the same address later inherits that history, when
// the mapping does not go through an interceptor of the runtime. The first write by another thread
// then gets a data race report against the earlier owner's write, although the two accesses are to
// different allocations at different times.
//
// Build and run (Apple clang, arm64):
//   clang++ -std=c++17 -fobjc-arc -fsanitize=thread -g -O0 stale_shadow.mm \
//       -framework Metal -framework Foundation -o stale_shadow
//   ./stale_shadow vm 262144       one report: the 256 KiB block size of a DuckDB sort
//   ./stale_shadow vm 1048576      one report
//   ./stale_shadow vm 2097152      no report
//   ./stale_shadow mach 262144     no report: the runtime intercepts mach_vm_allocate
//   ./stale_shadow metal 1048576   one report when a new MTLBuffer lands on the freed block
// Results on macOS 27.0 with Apple clang 21.0.0, 12 December 2026: as listed. The largest block
// with a report is between 1 MiB and 2 MiB, and it was not the same in every run.
//
// The worker thread starts first. The main thread then writes a malloc block and frees it. The
// worker maps the same address again and writes it. The threads coordinate through flag accesses
// that TSan does not see, as two threads of the app that share no lock between the two accesses.
// The program prints in how many rounds the worker wrote memory at the freed block's address.
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>
#include <vector>

static volatile int g_phase = 0;
static volatile uintptr_t g_block = 0;
__attribute__((no_sanitize("thread"))) static int phase() { return g_phase; }
__attribute__((no_sanitize("thread"))) static void set_phase(int p) { g_phase = p; }
__attribute__((no_sanitize("thread"))) static uintptr_t block() { return g_block; }
__attribute__((no_sanitize("thread"))) static void set_block(uintptr_t a) { g_block = a; }

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: stale_shadow vm|mach|metal <bytes>\n");
        return 2;
    }
    const bool metal = !strcmp(argv[1], "metal"), mach = !strcmp(argv[1], "mach");
    const size_t N = strtoul(argv[2], nullptr, 0);
    // A new MTLBuffer lands on the freed block in some rounds only. The round and buffer counts bound
    // the search, and the last line of the output gives the number of rounds with an overlap.
    const int rounds = metal ? 50 : 1;
    int overlaps = 0;
    std::thread worker([&] {
        id<MTLDevice> device = metal ? MTLCreateSystemDefaultDevice() : nil;
        for (int round = 0; round < rounds; ++round) {
            while (phase() != 2 * round + 1) usleep(200);
            const uintptr_t lo = block(), hi = lo + N;
            uintptr_t from = 0, to = 0;
            std::vector<id<MTLBuffer>> buffers;
            if (metal) {
                for (int i = 0; i < 64 && !from; ++i) {
                    id<MTLBuffer> b = [device newBufferWithLength:N options:MTLResourceStorageModeShared];
                    buffers.push_back(b);
                    const uintptr_t c = (uintptr_t)[b contents];
                    if (c < hi && lo < c + N) {
                        from = c > lo ? c : lo;
                        to = c + N < hi ? c + N : hi;
                    }
                }
            } else {
                kern_return_t kr;
                if (mach) {
                    mach_vm_address_t a = lo;
                    kr = mach_vm_allocate(mach_task_self(), &a, N, VM_FLAGS_FIXED);
                } else {
                    vm_address_t a = lo;
                    kr = vm_allocate(mach_task_self(), &a, N, VM_FLAGS_FIXED);
                }
                if (kr == KERN_SUCCESS) {
                    from = lo;
                    to = hi;
                }
            }
            if (from) {
                ++overlaps;
                for (float* q = (float*)from; (uintptr_t)q < to; ++q) *q = 1.0f;   // 4-byte writes
            }
            set_phase(2 * round + 2);
        }
    });
    for (int round = 0; round < rounds; ++round) {
        uint64_t* p = (uint64_t*)malloc(N);
        for (size_t i = 1; i < N / 8; i += 2) p[i] = i;   // 8-byte writes by the main thread
        set_block((uintptr_t)p);
        free(p);
        set_phase(2 * round + 1);
        while (phase() != 2 * round + 2) usleep(200);
    }
    worker.join();
    printf("the worker wrote memory at the freed block's address in %d of %d rounds\n", overlaps, rounds);
    return 0;
}
