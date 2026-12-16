#include "service_proxy.h"
#include "feed_proxy.h"
#include "remote_jobs.h"

#include <caliper/services/log_v1.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

namespace caliper_surface::service {
namespace {
using Clock = std::chrono::steady_clock;
struct Client {
    int stores = -1, status = -1;
    std::atomic<bool> connected{false};
    std::atomic<Clock::duration::rep> shutdown_at{Deadline::max().time_since_epoch().count()};
    std::timed_mutex exchange;
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<Message> logs;
    size_t dropped = 0;
    bool stopping = false;
    std::thread log_worker, status_worker;
};
Client client;
thread_local bool frame_thread = false;

void deliver_logs() {
    for (;;) {
        std::deque<Message> logs;
        size_t dropped;
        bool stopping;
        {
            std::unique_lock lock(client.mutex);
            client.wake.wait(lock, [] { return client.stopping || !client.logs.empty(); });
            client.logs.swap(logs);
            dropped = std::exchange(client.dropped, 0);
            stopping = client.stopping;
        }
        for (auto& line : logs) call(std::move(line));
        if (dropped) {
            Message notice{Op::log};
            notice.flags = CALIPER_LOG_WARN;
            notice.text = "Instrument log queue dropped " + std::to_string(dropped) + " lines.";
            call(std::move(notice));
        }
        if (stopping) return;
    }
}

void refresh_status() {
    JobPublisher jobs;
    for (;;) {
        jobs.publish(false);
        refresh_feed();
        std::unique_lock lock(client.mutex);
        if (client.wake.wait_for(lock, std::chrono::milliseconds(kRefreshMs), [] { return client.stopping; })) {
            lock.unlock();
            jobs.publish(true);
            return;
        }
    }
}
} // namespace

void disconnect_client() {
    client.connected.store(false);
    disconnect(client.stores);
    disconnect(client.status);
}

Message call(Message request) {
    if (request.op == Op::error) return request;
    if (frame_thread) return failure("This instrument service requires a worker thread.");
    if (!fits(request)) return failure("Instrument service message exceeds the size limit.");
    auto deadline = [] {
        const Deadline shutdown(Clock::duration(client.shutdown_at.load()));
        return std::min(shutdown, Clock::now() + std::chrono::milliseconds(kCallTimeoutMs));
    };
    auto until = deadline();
    std::unique_lock lock(client.exchange, std::defer_lock);
    const bool status = request.op == Op::job || request.op == Op::feed_info || request.op == Op::feed_read;
    const int fd = status ? client.status : client.stores;
    // The status worker has its own endpoint. Store callers share one transaction lock.
    if (request.op == Op::log) {
        // A log line can stay queued while a store worker owns the socket. Its
        // transport deadline starts once the log worker can actually send it.
        while (!lock.try_lock_for(std::chrono::milliseconds(kRefreshMs))) {
            if (!client.connected.load() || Clock::now().time_since_epoch().count() >= client.shutdown_at.load())
                return failure("The log queue closed.");
        }
        until = deadline();
    } else if (!status && !lock.try_lock_until(until)) {
        disconnect_client();
        return failure("The instrument service timed out.");
    }
    if (!client.connected.load()) return failure("The app service disconnected.");
    Message response;
    if (!send_message(fd, request, until) || !read_message(fd, response, until)) {
        // A partial message cannot be retried. Close the lane to discard late replies.
        disconnect_client();
        return failure("The app service disconnected or timed out.");
    }
    return response;
}

void enqueue_log(Message message) {
    {
        std::lock_guard lock(client.mutex);
        if (client.logs.size() >= kLogEntries) { ++client.dropped; return; }
        client.logs.push_back(std::move(message));
    }
    client.wake.notify_all();
}

bool start_client(int frame_fd, std::string* error) {
    auto fail = [error](const char* reason) {
        if (error) *error = reason;
        return false;
    };
    client.stores = accept_lane(frame_fd);
    if (client.stores < 0) return fail("Could not receive the app store socket.");
    client.status = accept_lane(frame_fd);
    if (client.status < 0) {
        close_lane(client.stores);
        return fail("Could not receive the app status socket.");
    }
    client.shutdown_at.store(Deadline::max().time_since_epoch().count());
    client.connected.store(true);
    refresh_feed(); // on_init may query capabilities before the first instrument frame
    frame_thread = true;
    client.stopping = false;
    if (!client.connected.load()) {
        stop_client();
        return fail("Could not synchronize the app feed before instrument startup.");
    }
    try {
        client.log_worker = std::thread(deliver_logs);
        client.status_worker = std::thread(refresh_status);
        return true;
    } catch (const std::system_error& e) {
        disconnect_client();
        stop_client();
        return fail(e.what());
    }
}

bool client_connected() { return client.connected.load(); }

void stop_client() {
    // All remaining log lines and job updates share one final call deadline.
    const auto until = Clock::now() + std::chrono::milliseconds(kCallTimeoutMs);
    client.shutdown_at.store(until.time_since_epoch().count());
    {
        std::lock_guard lock(client.mutex);
        client.stopping = true;
    }
    client.wake.notify_all();
    if (client.status_worker.joinable()) client.status_worker.join();
    if (client.log_worker.joinable()) client.log_worker.join();
    client.connected.store(false);
    close_lane(client.stores);
    close_lane(client.status);
    frame_thread = false;
}
} // namespace caliper_surface::service
