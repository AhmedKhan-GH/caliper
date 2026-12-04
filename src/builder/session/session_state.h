#pragma once

#include <caliper_builder/error.h>

#include <condition_variable>
#include <functional>
#include <deque>
#include <future>
#include <mutex>
#include <thread>

namespace caliper_builder {

// Checkpoints take their place in command order. A direct command publishes on its
// own thread. A frame dispatch uses the command completion thread for publication.
class SessionStateWriter {
public:
    SessionStateWriter();
    ~SessionStateWriter();
    using Completion = std::function<void()>;
    Completion ordered(std::function<Error()> publish, std::function<void(Error)> reply, bool defer);
    std::shared_future<void> pending();
    void close();

private:
    std::mutex mutex_;
    std::condition_variable wake_;
    std::shared_future<void> tail_;
    std::deque<std::function<void()>> jobs_;
    bool closed_ = false;
    std::thread worker_;
};

}  // namespace caliper_builder
