#include "service_channel.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace caliper_surface::service {
namespace {
#ifdef SO_NOSIGPIPE
constexpr int kSendFlags = 0;  // SO_NOSIGPIPE on each socket instead
#else
// Linux has no SO_NOSIGPIPE. Each send uses MSG_NOSIGNAL, as in src/host/net/ws.cpp.
constexpr int kSendFlags = MSG_NOSIGNAL;
#endif
#ifdef __linux__
// Linux has no POSIX_SPAWN_CLOEXEC_DEFAULT. A spawn on another thread must not
// receive a lane before its close-on-exec flag is set.
constexpr int kLaneType = SOCK_STREAM | SOCK_CLOEXEC;
constexpr int kReceiveFlags = MSG_CMSG_CLOEXEC;
#else
constexpr int kLaneType = SOCK_STREAM;
constexpr int kReceiveFlags = 0;
#endif

struct Header {
    uint64_t id;
    int64_t step;
    double value;
    Op op;
    uint32_t flags, shape[3], name_size, text_size, data_size;
};

bool sizes_fit(size_t name, size_t text, size_t data) {
    return name <= kStringBytes && text <= kStringBytes &&
           data <= kMessageBytes - name - text;
}

bool transfer(int fd, void* data, size_t size, bool write, Deadline until) {
    auto* pos = static_cast<char*>(data);
    while (size) {
        const auto left = until - std::chrono::steady_clock::now();
        if (left <= Deadline::duration::zero()) return false;
        pollfd p{fd, static_cast<short>(write ? POLLOUT : POLLIN), 0};
        const int ms = static_cast<int>(std::chrono::ceil<std::chrono::milliseconds>(left).count());
        const int ready = poll(&p, 1, ms);
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0) return false;
        const auto n = write ? send(fd, pos, size, kSendFlags) : recv(fd, pos, size, 0);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (n <= 0) return false;
        pos += n;
        size -= n;
    }
    return true;
}

bool setup(int fd) {
    const int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) != 0)
        return false;
#ifdef SO_NOSIGPIPE
    const int one = 1;
    return setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) == 0;
#else
    return true;
#endif
}

int pass_fd(int frame_fd, int to_send) {
    char marker = 'S';
    iovec io{&marker, 1};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr msg{};
    msg.msg_iov = &io;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof(control);
    if (to_send >= 0) {
        auto* header = CMSG_FIRSTHDR(&msg);
        header->cmsg_level = SOL_SOCKET;
        header->cmsg_type = SCM_RIGHTS;
        header->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(header), &to_send, sizeof(to_send));
        return sendmsg(frame_fd, &msg, kSendFlags) == 1 ? to_send : -1;
    }
    if (recvmsg(frame_fd, &msg, kReceiveFlags) != 1) return -1;
    auto* header = CMSG_FIRSTHDR(&msg);
    if (!header || header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS ||
        header->cmsg_len != CMSG_LEN(sizeof(int))) return -1;
    int received;
    std::memcpy(&received, CMSG_DATA(header), sizeof(received));
    if (marker == 'S' && !(msg.msg_flags & MSG_CTRUNC) && setup(received)) return received;
    close(received);
    return -1;
}
} // namespace

int open_lane(int frame_fd, int& peer_fd) {
    int pair[2];
    if (socketpair(AF_UNIX, kLaneType, 0, pair)) return -1;
    const bool ok = setup(pair[0]) && setup(pair[1]) && pass_fd(frame_fd, pair[1]) >= 0;
    if (ok) {
        peer_fd = pair[1];
        return pair[0];
    }
    close(pair[1]);
    close(pair[0]);
    return -1;
}

int accept_lane(int frame_fd) { return pass_fd(frame_fd, -1); }

int wait_for_request(int fd, int timeout_ms) {
    pollfd p{fd, POLLIN, 0};
    int ready;
    do { ready = poll(&p, 1, timeout_ms); } while (ready < 0 && errno == EINTR);
    return ready;
}

void disconnect(int fd) { shutdown(fd, SHUT_RDWR); }
void close_lane(int fd) { close(fd); }

Message failure(std::string reason) {
    Message result{Op::error};
    result.text = std::move(reason);
    return result;
}

bool set_string(std::string& target, const char* value) {
    if (!value) value = "";
    const auto size = strnlen(value, kStringBytes + 1);
    if (size > kStringBytes) return false;
    target.assign(value, size);
    return true;
}

bool fits(const Message& m) { return sizes_fit(m.name.size(), m.text.size(), m.bytes.size()); }

bool send_message(int fd, const Message& m, Deadline until) {
    if (!fits(m)) return false;
    Header h{m.id, m.step, m.value, m.op, m.flags, {m.shape[0], m.shape[1], m.shape[2]},
             uint32_t(m.name.size()), uint32_t(m.text.size()), uint32_t(m.bytes.size())};
    auto send_bytes = [&](const void* data, size_t size) {
        return transfer(fd, const_cast<void*>(data), size, true, until);
    };
    return send_bytes(&h, sizeof(h)) && send_bytes(m.name.data(), h.name_size) &&
           send_bytes(m.text.data(), h.text_size) && send_bytes(m.bytes.data(), h.data_size);
}

bool read_message(int fd, Message& m, Deadline until) {
    Header h{};
    auto read_bytes = [&](void* data, size_t size) { return transfer(fd, data, size, false, until); };
    if (!read_bytes(&h, sizeof(h)) || !sizes_fit(h.name_size, h.text_size, h.data_size)) return false;
    m.op = h.op;
    m.id = h.id;
    m.step = h.step;
    m.value = h.value;
    m.flags = h.flags;
    std::copy_n(h.shape, 3, m.shape);
    m.name.resize(h.name_size);
    m.text.resize(h.text_size);
    m.bytes.resize(h.data_size);
    return read_bytes(m.name.data(), h.name_size) && read_bytes(m.text.data(), h.text_size) &&
           read_bytes(m.bytes.data(), h.data_size);
}

} // namespace caliper_surface::service
