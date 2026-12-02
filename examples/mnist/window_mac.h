#pragma once
// window_mac.h: native AppKit NSWindow/NSView host for mnist_train --mode window.
//
// In hidden mode (--hidden, CALIPER_HIDDEN=1, or CALIPER_TEST_NO_WINDOW=1), uses
// NSApplicationActivationPolicyProhibited and an un-ordered borderless NSWindow
// (defer:NO) without ever calling makeKeyAndOrderFront: or orderFront:, ensuring
// zero visible window, zero Dock icon, and zero focus theft.
#include <atomic>
#include <string>

namespace caliper::embed {
class Core;
}

namespace mnist {

class EmbedWindowMac {
public:
    EmbedWindowMac(int width, int height, bool hidden, const std::string& title = "caliper: mnist");
    ~EmbedWindowMac();

    EmbedWindowMac(const EmbedWindowMac&) = delete;
    EmbedWindowMac& operator=(const EmbedWindowMac&) = delete;

    void* native_view() const noexcept { return view_; }
    int physical_width() const noexcept { return phys_width_; }
    int physical_height() const noexcept { return phys_height_; }
    float content_scale() const noexcept { return content_scale_; }
    bool is_hidden() const noexcept { return hidden_; }
    bool is_prohibited_and_invisible() const;
    bool should_close() const noexcept;

    void set_core(caliper::embed::Core* core) noexcept;
    void pump_events();

private:
    void* window_ = nullptr;
    void* view_ = nullptr;
    void* delegate_ = nullptr;
    int phys_width_ = 0;
    int phys_height_ = 0;
    float content_scale_ = 1.0f;
    bool hidden_ = false;
    std::atomic<bool> closed_{false};
};

}  // namespace mnist
