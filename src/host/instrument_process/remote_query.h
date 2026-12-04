#pragma once

#include <caliper/arrow_c.h>
#include "service_channel.h"

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>

namespace caliper_host {

// The service lane cancels this token on close or timeout. Keep it alive until
// its worker exits. Cancellation stays set for the lifetime of the lane.
class RemoteQueryCancellation {
public:
    void cancel() {
        {
            std::lock_guard lock(mutex_);
            cancelled_ = true;
            if (interrupt_) interrupt_(connection_);
        }
        wake_.notify_all();
    }

    bool cancelled() {
        std::lock_guard lock(mutex_);
        return cancelled_;
    }

    // The local store mutex cannot wake a waiter on cancellation. Retry at an
    // existing service refresh interval. Cancellation wakes the waiter early.
    std::unique_lock<std::mutex> lock_store(std::mutex& store_mutex) {
        std::unique_lock store_lock(store_mutex, std::defer_lock);
        std::unique_lock lock(mutex_);
        while (!cancelled_ && !store_lock.try_lock()) {
            wake_.wait_for(lock, std::chrono::milliseconds(caliper_surface::service::kRefreshMs),
                           [this] { return cancelled_; });
        }
        return store_lock;
    }

private:
    friend class RemoteQueryScope;

    std::mutex mutex_;
    std::condition_variable wake_;
    bool cancelled_ = false;
    void* connection_ = nullptr;
    void (*interrupt_)(void*) = nullptr;
};

inline constexpr const char* kRemoteQueryCancelled = "The instrument service query was cancelled.";

// The consumer finishes with the stream before it returns. It can release
// the stream. On failure it sets error and returns false. It cannot call
// back into the store.
using RemoteArrowConsumer = std::function<bool(ArrowArrayStream&, std::string& error, size_t& remaining)>;

}  // namespace caliper_host
