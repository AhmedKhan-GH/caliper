#pragma once

#include <functional>
#include <utility>

namespace caliper_host {

// GLFW sets its close flag before the callback. A transition must retain the
// request and clear that flag until the normal save decision can run again.
class WindowCloseRequest {
public:
    void request(bool transition, const std::function<void(bool)>& set_close,
                 const std::function<bool()>& hold_close) {
        if (transition) {
            pending_ = true;
            set_close(false);
        } else if (hold_close()) {
            set_close(false);
        }
    }

    void resume(const std::function<void()>& request_close) {
        if (std::exchange(pending_, false)) request_close();
    }

private:
    bool pending_ = false;
};

} // namespace caliper_host
