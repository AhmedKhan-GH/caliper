// window_mac.mm: native AppKit NSWindow/NSView host for mnist_train --mode window.
#include "window_mac.h"

#include <caliper/embed.hpp>

#import <AppKit/AppKit.h>

#include <cstdlib>
#include <cstring>

namespace {

bool env_no_window() {
    const char* v = std::getenv("CALIPER_TEST_NO_WINDOW");
    if (v != nullptr && std::strcmp(v, "1") == 0) return true;
    const char* h = std::getenv("CALIPER_HIDDEN");
    return h != nullptr && std::strcmp(h, "1") == 0;
}

void mouse_xy(NSView* v, NSEvent* e, float* x, float* y) {
    const NSPoint p = [v convertPoint:e.locationInWindow fromView:nil];
    const CGFloat s = v.window ? v.window.backingScaleFactor : 1.0;
    *x = static_cast<float>(p.x * s);
    *y = static_cast<float>((v.bounds.size.height - p.y) * s);
}

}  // namespace

@interface MnistCanvasView : NSView
@property(nonatomic, assign) caliper::embed::Core* core;
@end

@implementation MnistCanvasView
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)wantsUpdateLayer { return YES; }

- (void)updateTrackingAreas {
    for (NSTrackingArea* a in self.trackingAreas) {
        [self removeTrackingArea:a];
    }
    NSTrackingArea* ta = [[NSTrackingArea alloc]
        initWithRect:self.bounds
             options:NSTrackingMouseMoved | NSTrackingActiveInKeyWindow | NSTrackingInVisibleRect
               owner:self
            userInfo:nil];
    [self addTrackingArea:ta];
}

- (void)forwardMove:(NSEvent*)e {
    if (!self.core) return;
    float x = 0.0f, y = 0.0f;
    mouse_xy(self, e, &x, &y);
    self.core->mouse_move(x, y);
}

- (void)forwardButton:(int)btn down:(BOOL)down event:(NSEvent*)e {
    if (!self.core) return;
    float x = 0.0f, y = 0.0f;
    mouse_xy(self, e, &x, &y);
    self.core->mouse_button(btn, down ? true : false, x, y);
}

- (void)mouseMoved:(NSEvent*)e        { [self forwardMove:e]; }
- (void)mouseDragged:(NSEvent*)e      { [self forwardMove:e]; }
- (void)rightMouseDragged:(NSEvent*)e { [self forwardMove:e]; }
- (void)otherMouseDragged:(NSEvent*)e { [self forwardMove:e]; }

- (void)mouseDown:(NSEvent*)e      { [self forwardButton:0 down:YES event:e]; }
- (void)mouseUp:(NSEvent*)e        { [self forwardButton:0 down:NO  event:e]; }
- (void)rightMouseDown:(NSEvent*)e { [self forwardButton:1 down:YES event:e]; }
- (void)rightMouseUp:(NSEvent*)e   { [self forwardButton:1 down:NO  event:e]; }
- (void)otherMouseDown:(NSEvent*)e { [self forwardButton:2 down:YES event:e]; }
- (void)otherMouseUp:(NSEvent*)e   { [self forwardButton:2 down:NO  event:e]; }

- (void)scrollWheel:(NSEvent*)e {
    if (!self.core) return;
    self.core->mouse_scroll(static_cast<float>(e.scrollingDeltaX) * 0.1f,
                            static_cast<float>(e.scrollingDeltaY) * 0.1f);
}

- (void)keyDown:(NSEvent*)e {
    if (!self.core) return;
    for (NSUInteger i = 0; i < e.characters.length; ++i) {
        self.core->text(static_cast<uint32_t>([e.characters characterAtIndex:i]));
    }
}
@end

@interface MnistWindowDelegate : NSObject <NSWindowDelegate>
@property(nonatomic, assign) caliper::embed::Core* core;
@property(nonatomic, assign) std::atomic<bool>* closedFlag;
@end

@implementation MnistWindowDelegate
- (void)pushResize:(NSWindow*)win {
    if (!self.core || !win || !win.contentView) return;
    const CGFloat s = win.backingScaleFactor > 0.0 ? win.backingScaleFactor : 1.0;
    const NSSize pts = win.contentView.bounds.size;
    self.core->resize(static_cast<int>(pts.width * s),
                      static_cast<int>(pts.height * s),
                      static_cast<float>(s));
}

- (void)windowDidResize:(NSNotification*)n { [self pushResize:n.object]; }
- (void)windowDidChangeBackingProperties:(NSNotification*)n { [self pushResize:n.object]; }
- (void)windowDidBecomeKey:(NSNotification*)n { if (self.core) self.core->focus(true); }
- (void)windowDidResignKey:(NSNotification*)n { if (self.core) self.core->focus(false); }
- (void)windowWillClose:(NSNotification*)n {
    (void)n;
    if (self.closedFlag != nullptr) {
        self.closedFlag->store(true, std::memory_order_release);
    }
}
@end

namespace mnist {

EmbedWindowMac::EmbedWindowMac(int width, int height, bool hidden, const std::string& title)
    : hidden_(hidden || env_no_window()) {
    @autoreleasepool {
        [NSApplication sharedApplication];

        const NSRect frame =
            NSMakeRect(0.0, 0.0, static_cast<CGFloat>(width), static_cast<CGFloat>(height));

        if (hidden_) {
            [NSApp setActivationPolicy:NSApplicationActivationPolicyProhibited];
            NSWindow* win = [[NSWindow alloc] initWithContentRect:frame
                                                        styleMask:NSWindowStyleMaskBorderless
                                                          backing:NSBackingStoreBuffered
                                                            defer:NO];
            [win setReleasedWhenClosed:NO];
            NSView* view = [[NSView alloc] initWithFrame:frame];
            [win setContentView:view];
            // Never call makeKeyAndOrderFront:, orderFront:, or activateIgnoringOtherApps:.

            phys_width_ = width;
            phys_height_ = height;
            content_scale_ = 1.0f;
            window_ = (__bridge_retained void*)win;
            view_ = (__bridge_retained void*)view;
        } else {
            [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
            static bool app_launched = false;
            if (!app_launched) {
                [NSApp finishLaunching];
                app_launched = true;
            }
            NSWindow* win = [[NSWindow alloc]
                initWithContentRect:frame
                          styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                    NSWindowStyleMaskResizable
                            backing:NSBackingStoreBuffered
                              defer:NO];
            [win setReleasedWhenClosed:NO];
            [win setTitle:[NSString stringWithUTF8String:title.c_str()]];
            [win setAcceptsMouseMovedEvents:YES];

            MnistWindowDelegate* del = [[MnistWindowDelegate alloc] init];
            del.closedFlag = &closed_;
            [win setDelegate:del];

            MnistCanvasView* view = [[MnistCanvasView alloc] initWithFrame:frame];
            [win setContentView:view];
            [win makeFirstResponder:view];
            [win center];
            [win makeKeyAndOrderFront:nil];
            [NSApp activateIgnoringOtherApps:YES];

            const CGFloat scale = win.backingScaleFactor > 0.0 ? win.backingScaleFactor : 1.0;
            phys_width_ = static_cast<int>(frame.size.width * scale);
            phys_height_ = static_cast<int>(frame.size.height * scale);
            content_scale_ = static_cast<float>(scale);

            window_ = (__bridge_retained void*)win;
            view_ = (__bridge_retained void*)view;
            delegate_ = (__bridge_retained void*)del;
        }
    }
}

EmbedWindowMac::~EmbedWindowMac() {
    @autoreleasepool {
        set_core(nullptr);
        if (delegate_ != nullptr) {
            MnistWindowDelegate* del = (__bridge MnistWindowDelegate*)delegate_;
            del.closedFlag = nullptr;
        }
        if (window_ != nullptr) {
            NSWindow* win = (__bridge_transfer NSWindow*)window_;
            [win setDelegate:nil];
            [win setContentView:nil];
            [win close];
            window_ = nullptr;
        }
        if (view_ != nullptr) {
            NSView* view = (__bridge_transfer NSView*)view_;
            (void)view;
            view_ = nullptr;
        }
        if (delegate_ != nullptr) {
            MnistWindowDelegate* del = (__bridge_transfer MnistWindowDelegate*)delegate_;
            (void)del;
            delegate_ = nullptr;
        }
    }
}

void EmbedWindowMac::set_core(caliper::embed::Core* core) noexcept {
    if (hidden_) return;
    @autoreleasepool {
        if (view_ != nullptr) {
            MnistCanvasView* view = (__bridge MnistCanvasView*)view_;
            view.core = core;
        }
        if (delegate_ != nullptr) {
            MnistWindowDelegate* del = (__bridge MnistWindowDelegate*)delegate_;
            del.core = core;
        }
    }
}

bool EmbedWindowMac::is_prohibited_and_invisible() const {
    @autoreleasepool {
        if (NSApp == nil || [NSApp activationPolicy] != NSApplicationActivationPolicyProhibited) {
            return false;
        }
        if (window_ == nullptr) return false;
        NSWindow* win = (__bridge NSWindow*)window_;
        return ![win isVisible];
    }
}

bool EmbedWindowMac::should_close() const noexcept {
    return closed_.load(std::memory_order_acquire);
}

void EmbedWindowMac::pump_events() {
    if (hidden_) return;
    @autoreleasepool {
        for (;;) {
            NSEvent* ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                             untilDate:[NSDate distantPast]
                                                inMode:NSDefaultRunLoopMode
                                               dequeue:YES];
            if (ev == nil) break;
            [NSApp sendEvent:ev];
        }
        [NSApp updateWindows];
    }
}

}  // namespace mnist
