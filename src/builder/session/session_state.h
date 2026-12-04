#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace caliper_builder {

// One worker writes the latest complete session state. A change during a write
// requests a fresh snapshot after that write finishes.
class SessionStateWriter {
public:
    SessionStateWriter(std::function<void()> write, std::function<void(const std::string&)> report);
    ~SessionStateWriter();
    void schedule(bool changed = true);
    void close();

private:
    std::mutex mutex_;
    std::condition_variable wake_;
    bool pending_ = false;
    bool failed_ = false;
    bool closed_ = false;
    std::thread worker_;
};

}  // namespace caliper_builder
