// Evidence for tools/sanitizer-suppressions/tsan.txt, "errno of an Ended Thread".
//
// A thread reads its errno and ends without a join. A later thread writes its errno. The program
// prints whether the two threads had the same errno address. When they had, ThreadSanitizer
// reports the write of the second thread as a data race with the read of the first, although the
// two threads never run at the same time.
//
// Build and run (Apple clang, arm64):
//   clang++ -std=c++17 -fsanitize=thread -g -O0 errno_thread_reuse.cpp -o errno_thread_reuse
//   ./errno_thread_reuse
// Result on macOS 27.0 with Apple clang 21.0.0, 12 December 2026, three of three runs: the errno
// address is the same in both threads, and TSan reports "Write of size 4 ... by thread T2,
// Previous read of size 4 ... by thread T1" at an address that ends in 0ac, as the CI reports do.
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <pthread.h>
#include <unistd.h>

static volatile int g_done = 0;
static volatile uintptr_t g_first = 0;
__attribute__((no_sanitize("thread"))) static int done() { return g_done; }
__attribute__((no_sanitize("thread"))) static void set_done(int v) { g_done = v; }
__attribute__((no_sanitize("thread"))) static uintptr_t first() { return g_first; }
__attribute__((no_sanitize("thread"))) static void set_first(uintptr_t a) { g_first = a; }

static void* reader(void*) {
    set_first((uintptr_t)&errno);
    const int e = errno;   // read of size 4
    (void)e;
    set_done(1);
    return nullptr;
}

static void* writer(void*) {
    printf("the second thread has the first thread's errno address: %d\n", (uintptr_t)&errno == first());
    errno = 0;   // write of size 4, the first statement of duckdb::FileSystem::GetAvailableMemory
    set_done(2);
    return nullptr;
}

int main() {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_t t;
    pthread_create(&t, &attr, reader, nullptr);
    while (done() != 1) usleep(1000);
    usleep(200000);   // time for the first thread to end. The output states whether the address repeats.
    pthread_create(&t, &attr, writer, nullptr);
    while (done() != 2) usleep(1000);
    usleep(100000);
    return 0;
}
