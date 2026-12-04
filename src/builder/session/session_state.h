#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace caliper_builder {

// One writer publishes the latest complete command state. Close drains the last change.
class SessionStateWriter {
public:
    explicit SessionStateWriter(std::function<void()> write);
    ~SessionStateWriter();
    void schedule();
    void close();

private:
    std::mutex mutex_;
    std::condition_variable wake_;
    bool pending_ = false;
    bool closed_ = false;
    std::thread worker_;
};

}  // namespace caliper_builder
