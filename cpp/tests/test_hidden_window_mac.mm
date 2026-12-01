// test_hidden_window_mac.mm: hidden, un-ordered AppKit NSWindow/NSView harness
// for CALIPER_CANVAS_WINDOW tests on macOS (zero visible window, zero Dock icon,
// zero focus theft).
#include "test_hidden_window_mac.h"

#import <AppKit/AppKit.h>

namespace caliper_test {

HiddenWindowMac::HiddenWindowMac(int width, int height) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyProhibited];

        const NSRect frame =
            NSMakeRect(0.0, 0.0, static_cast<CGFloat>(width), static_cast<CGFloat>(height));
        NSWindow* win = [[NSWindow alloc] initWithContentRect:frame
                                                    styleMask:NSWindowStyleMaskBorderless
                                                      backing:NSBackingStoreBuffered
                                                        defer:NO];
        [win setReleasedWhenClosed:NO];
        NSView* view = [[NSView alloc] initWithFrame:frame];
        [win setContentView:view];
        // Never call makeKeyAndOrderFront:, orderFront:, or activateIgnoringOtherApps:.

        window_ = (__bridge_retained void*)win;
        view_ = (__bridge_retained void*)view;
    }
}

HiddenWindowMac::~HiddenWindowMac() {
    @autoreleasepool {
        if (window_ != nullptr) {
            NSWindow* win = (__bridge_transfer NSWindow*)window_;
            [win setContentView:nil];
            [win close];
            window_ = nullptr;
        }
        if (view_ != nullptr) {
            NSView* view = (__bridge_transfer NSView*)view_;
            (void)view;
            view_ = nullptr;
        }
    }
}

bool HiddenWindowMac::is_prohibited_and_invisible() const {
    @autoreleasepool {
        if (NSApp == nil || [NSApp activationPolicy] != NSApplicationActivationPolicyProhibited) {
            return false;
        }
        if (window_ == nullptr) return false;
        NSWindow* win = (__bridge NSWindow*)window_;
        return ![win isVisible];
    }
}

}  // namespace caliper_test
