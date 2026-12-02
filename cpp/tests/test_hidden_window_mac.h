#pragma once
// test_hidden_window_mac.h: hidden AppKit NSWindow/NSView harness for macOS
// CALIPER_CANVAS_WINDOW tests. Uses NSApplicationActivationPolicyProhibited
// and never orders the window on screen or steals focus.

namespace caliper_test {

class HiddenWindowMac {
public:
    HiddenWindowMac(int width, int height);
    ~HiddenWindowMac();

    HiddenWindowMac(const HiddenWindowMac&) = delete;
    HiddenWindowMac& operator=(const HiddenWindowMac&) = delete;

    void* native_view() const noexcept { return view_; }
    bool is_prohibited_and_invisible() const;

private:
    void* window_ = nullptr;
    void* view_ = nullptr;
};

}  // namespace caliper_test
