#include <poll.h>

struct WriterHold {
    int release_fd;
    int timeout_ms;
    int released;
};

// CUDA calls this function on a driver thread. A synchronous producer call
// could hold the Python interpreter lock, so the hang guard must run here.
void wait_for_release(void *data) {
    struct WriterHold *hold = data;
    struct pollfd pipe = {.fd = hold->release_fd};
    hold->released = poll(&pipe, 1, hold->timeout_ms) == 1 && (pipe.revents & POLLHUP);
}
