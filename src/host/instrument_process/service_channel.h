#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace caliper_surface::service {

// One request at a time on the service lane of the private session.
// The two endpoints ship together and have the same native byte order.
enum class Op : uint32_t {
    error, ok, log, begin_run, end_run, scalar, histogram, image, hparams,
    metrics_query, put, path_of, exists, data_query, register_dataset, open_dataset,
    feed_info, feed_read, job
};

constexpr uint32_t kMessageBytes = 67108864;
constexpr uint32_t kStringBytes = 65536;
constexpr int kCallTimeoutMs = 10000;
constexpr int kRefreshMs = 100;
constexpr size_t kLogEntries = 256;

struct Message {
    Op op{};
    uint64_t id{};
    int64_t step{};
    double value{};
    uint32_t flags{};
    uint32_t shape[3]{};
    std::string name, text;
    std::vector<uint8_t> bytes;
};

Message failure(std::string reason);
bool set_string(std::string& target, const char* value);
bool fits(const Message& message);
using Deadline = std::chrono::steady_clock::time_point;
bool send_message(int fd, const Message& message, Deadline until);
bool read_message(int fd, Message& message, Deadline until);

// Transfer a service endpoint over the inherited frame socket before negotiation.
// The sender keeps peer_fd until the receiver uses its copy.
int open_lane(int frame_fd, int& peer_fd);
int accept_lane(int frame_fd);
int wait_for_request(int fd, int timeout_ms); // Positive on input, zero on timeout, negative on error.
void disconnect(int fd);
void close_lane(int fd);

} // namespace caliper_surface::service
