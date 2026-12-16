// AppKit window and input probe for caliper-viewer.
#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>

#include <caliper/live.h>

#include "live/live_activity.h"
#include "live/viewer.h"
#include "names_gen.h"

#include <signal.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

using namespace caliper_viewer;

static void send(CaliperInputEvent ev) {
    if (!g_core) return;
    ++g_input_events;
    ev.struct_size = sizeof ev;
    caliper_core_event(g_core, &ev);
}

static void mouse_xy(NSView* v, NSEvent* e, float* x, float* y) {
    NSPoint p = [v convertPoint:e.locationInWindow fromView:nil];
    CGFloat s = v.window.backingScaleFactor;
    *x = (float)(p.x * s);
    *y = (float)((v.bounds.size.height - p.y) * s);
}

// The content view: the core replaces its layer with a CAMetalLayer at attach;
// it only translates Cocoa input into CaliperInputEvent (as embed_host does).
@interface CanvasView : NSView
@end

@implementation CanvasView
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)acceptsFirstMouse:(NSEvent*)e { return YES; }
- (BOOL)wantsUpdateLayer { return YES; }
- (void)updateTrackingAreas {
    for (NSTrackingArea* a in self.trackingAreas) [self removeTrackingArea:a];
    NSTrackingArea* ta = [[NSTrackingArea alloc]
        initWithRect:self.bounds
             options:NSTrackingMouseMoved | NSTrackingActiveAlways | NSTrackingInVisibleRect
               owner:self userInfo:nil];
    [self addTrackingArea:ta];
}
- (void)mouseMoved:(NSEvent*)e { [self move:e]; }
- (void)mouseDragged:(NSEvent*)e { [self move:e]; }
- (void)rightMouseDragged:(NSEvent*)e { [self move:e]; }
- (void)otherMouseDragged:(NSEvent*)e { [self move:e]; }
- (void)move:(NSEvent*)e {
    CaliperInputEvent ev{}; ev.type = CALIPER_EVENT_MOUSE_MOVE;
    mouse_xy(self, e, &ev.x, &ev.y);
    send(ev);
}
- (void)button:(int)b down:(int)d event:(NSEvent*)e {
    [self move:e];
    CaliperInputEvent ev{}; ev.type = CALIPER_EVENT_MOUSE_BUTTON;
    ev.button = b; ev.down = d;
    send(ev);
}
- (void)mouseDown:(NSEvent*)e { [self button:0 down:1 event:e]; }
- (void)mouseUp:(NSEvent*)e { [self button:0 down:0 event:e]; }
- (void)rightMouseDown:(NSEvent*)e { [self button:1 down:1 event:e]; }
- (void)rightMouseUp:(NSEvent*)e { [self button:1 down:0 event:e]; }
- (void)otherMouseDown:(NSEvent*)e { [self button:2 down:1 event:e]; }
- (void)otherMouseUp:(NSEvent*)e { [self button:2 down:0 event:e]; }
- (void)scrollWheel:(NSEvent*)e {
    CaliperInputEvent ev{}; ev.type = CALIPER_EVENT_MOUSE_SCROLL;
    ev.dx = (float)e.scrollingDeltaX * 0.1f;
    ev.dy = (float)e.scrollingDeltaY * 0.1f;
    send(ev);
}
- (void)keyDown:(NSEvent*)e {
    for (NSUInteger i = 0; i < e.characters.length; ++i) {
        CaliperInputEvent ev{}; ev.type = CALIPER_EVENT_TEXT;
        ev.codepoint = [e.characters characterAtIndex:i];
        send(ev);
    }
}
@end

@interface ViewerDelegate : NSObject <NSApplicationDelegate, NSWindowDelegate>
@property(nonatomic, strong) NSWindow* window;
@property(nonatomic, strong) CanvasView* view;
@property(nonatomic, strong) NSTimer* pump;
@property(nonatomic, assign) void* activity;   // caliper_live::begin_viewer_activity
@property(nonatomic, assign) double t0;
@property(nonatomic, assign) double lastStats;
@end

@implementation ViewerDelegate {
    std::string _dataDir;
    std::string _title;
    dispatch_source_t _sig[4];
}

// Post a synthetic mouse event at logical (x, y) from the content view's TOP-
// left, through NSApp's event queue: the path a real mouse event takes once
// AppKit has turned the HID event into an NSEvent (sendEvent -> window -> view
// -> caliper_core_event -> ImGui on the next frame).
- (void)postMouse:(NSEventType)type x:(CGFloat)x y:(CGFloat)y {
    NSSize sz = self.view.bounds.size;
    NSPoint p = NSMakePoint(x, sz.height - y);   // window coords (content view == window)
    NSEvent* e = [NSEvent mouseEventWithType:type location:p modifierFlags:0
                                   timestamp:[NSProcessInfo processInfo].systemUptime
                                windowNumber:self.window.windowNumber context:nil
                                 eventNumber:0 clickCount:(type == NSEventTypeMouseMoved ? 0 : 1)
                                    pressure:(type == NSEventTypeLeftMouseDown ? 1.0f : 0.0f)];
    [NSApp postEvent:e atStart:NO];
}

// SIGUSR1: the actions of --probe-file, else a click on the live status
// window's title bar (bottom-right corner, 520 x 250 pt, see live_core.cpp).
// SIGUSR2: move to the window centre.
- (void)probe:(int)which {
    NSSize sz = self.view.bounds.size;
    if (which == 1 && !g_opt.probe_file.empty()) {
        std::ifstream in(g_opt.probe_file);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            std::string op;
            double x = 0, y = 0;
            if (!(ls >> op >> x >> y)) continue;
            [self postMouse:NSEventTypeMouseMoved x:x y:y];
            if (op == "click") {
                [self postMouse:NSEventTypeLeftMouseDown x:x y:y];
                [self postMouse:NSEventTypeLeftMouseUp x:x y:y];
            }
            std::fprintf(stderr, "[caliper-viewer] input-probe: %s at (%.0f, %.0f) pt\n", op.c_str(), x, y);
        }
        return;
    }
    if (which == 1) {
        const CGFloat x = sz.width - 8 - 260, y = sz.height - 8 - 250 + 9;   // status title bar
        [self postMouse:NSEventTypeMouseMoved x:x y:y];
        [self postMouse:NSEventTypeLeftMouseDown x:x y:y];
        [self postMouse:NSEventTypeLeftMouseUp x:x y:y];
        std::fprintf(stderr, "[caliper-viewer] input-probe: posted move+click at (%.0f, %.0f) pt (status title bar), "
                     "input_events so far %llu\n", x, y, g_input_events);
    } else {
        [self postMouse:NSEventTypeMouseMoved x:sz.width * 0.5 y:sz.height * 0.5];
        std::fprintf(stderr, "[caliper-viewer] input-probe: posted move to the window centre, input_events so far %llu\n",
                     g_input_events);
    }
}

- (void)installSignals {
    const int sigs[4] = {SIGTERM, SIGINT, SIGUSR1, SIGUSR2};
    for (int i = 0; i < 4; ++i) {
        signal(sigs[i], SIG_IGN);
        _sig[i] = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, (uintptr_t)sigs[i], 0,
                                         dispatch_get_main_queue());
        const int sg = sigs[i];
        __weak ViewerDelegate* weakSelf = self;
        dispatch_source_set_event_handler(_sig[i], ^{
            ViewerDelegate* me = weakSelf;
            if (!me) return;
            if (sg == SIGUSR1) [me probe:1];
            else if (sg == SIGUSR2) [me probe:2];
            else [me.window performClose:nil];
        });
        dispatch_resume(_sig[i]);
    }
}

- (void)pushResizeAndScale {
    if (!g_core) return;
    CGFloat s = self.window.backingScaleFactor;
    NSSize pts = self.view.bounds.size;
    CaliperInputEvent sc{}; sc.type = CALIPER_EVENT_CONTENT_SCALE; sc.scale = (float)s;
    send(sc);
    CaliperInputEvent rz{}; rz.type = CALIPER_EVENT_RESIZE;
    rz.width = (int)(pts.width * s); rz.height = (int)(pts.height * s);
    send(rz);
}
- (void)windowDidResize:(NSNotification*)n { [self pushResizeAndScale]; }
- (void)windowDidChangeBackingProperties:(NSNotification*)n { [self pushResizeAndScale]; }
- (void)windowDidBecomeKey:(NSNotification*)n {
    CaliperInputEvent ev{}; ev.type = CALIPER_EVENT_FOCUS; ev.focused = 1; send(ev);
}
- (void)windowDidResignKey:(NSNotification*)n {
    CaliperInputEvent ev{}; ev.type = CALIPER_EVENT_FOCUS; ev.focused = 0; send(ev);
}

// "Caliper Viewer: <script> (<pid>)" while attached (+ "session ended"), the list
// title otherwise. Set only when it changes.
- (void)updateTitle {
    const std::string title = window_title();
    if (_title != title) {
        _title = title;
        [self.window setTitle:[NSString stringWithUTF8String:title.c_str()]];
    }
}

- (void)tick:(NSTimer*)t {
    if (!g_core) return;
    @autoreleasepool {
        caliper_core_live_poll(g_core);
        caliper_core_frame(g_core);
        [self updateTitle];
        dump_views();
    }
    if (g_opt.stats) {
        const double now = CACurrentMediaTime();
        if (now - self.lastStats >= 2.0) {
            self.lastStats = now;
            print_stats(now - self.t0);
        }
    }
}

- (void)applicationDidFinishLaunching:(NSNotification*)n {
    const CGFloat W = g_opt.width, H = g_opt.height;
    self.window = [[NSWindow alloc]
        initWithContentRect:NSMakeRect(0, 0, W, H)
                  styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                            NSWindowStyleMaskResizable | NSWindowStyleMaskMiniaturizable
                    backing:NSBackingStoreBuffered defer:NO];
    const std::string initial_title(caliper_names::kProductViewerTitle);
    [self.window setTitle:[NSString stringWithUTF8String:initial_title.c_str()]];
    [self.window setDelegate:self];
    [self.window setAcceptsMouseMovedEvents:YES];
    [self.window setReleasedWhenClosed:NO];
    self.view = [[CanvasView alloc] initWithFrame:NSMakeRect(0, 0, W, H)];
    [self.window setContentView:self.view];
    [self.window makeFirstResponder:self.view];
    [self.window center];
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
    // A hidden or occluded window must keep its 60 Hz tick (live_activity.h:
    // App Nap would let the heartbeat go stale and the client would stop
    // snapshotting while the user is still attached). The Caliper app's live
    // page holds the same activity.
    self.activity = caliper_live::begin_viewer_activity("caliper live session viewer");

    // A private data root: the viewer persists nothing, and the default root
    // would share DuckDB stores with a running Caliper app. (The session
    // files' root was resolved before this override exists: g_opt.data_root.)
    _dataDir = make_private_root();

    if (_dataDir.empty()) {
        std::fprintf(stderr, "[caliper-viewer] could not create a private data directory\n");
        std::exit(3);
    }
    g_core = make_core(_dataDir);
    if (!g_core) {
        std::fprintf(stderr, "[caliper-viewer] core create failed\n");
        remove_private_root(_dataDir);
        std::exit(3);
    }

    const CGFloat scale = self.window.backingScaleFactor;
    CaliperCanvasDesc canvas{};
    canvas.struct_size = sizeof canvas;
    canvas.mode = CALIPER_CANVAS_WINDOW;
    canvas.width = (int)(W * scale);
    canvas.height = (int)(H * scale);
    canvas.content_scale = (float)scale;
    if (!caliper_core_attach_canvas(g_core, (__bridge void*)self.view, &canvas)) {
        std::fprintf(stderr, "[caliper-viewer] attach_canvas failed: %s\n", caliper_core_last_error(g_core));
        caliper_core_shutdown(g_core);
        g_core = nullptr;
        remove_private_root(_dataDir);
        std::exit(3);
    }
    // The session list is always there to come back to (Detach returns to it).
    caliper_core_live_picker(g_core, 1, g_opt.data_root.c_str());
    if (!attach_requested()) {
        std::fprintf(stderr, "[caliper-viewer] %s\n", caliper_core_last_error(g_core));
        caliper_core_shutdown(g_core);
        g_core = nullptr;
        remove_private_root(_dataDir);
        std::exit(2);
    }
    [self updateTitle];
    // The CGWindowID, for screenshots / automation (screencapture -l <id>).
    std::fprintf(stderr, "[caliper-viewer] ready pid=%d window=%ld session=%s data_root=%s\n", (int)getpid(),
                 (long)self.window.windowNumber,
                 session_display().c_str(),
                 g_opt.data_root.c_str());

    [self installSignals];
    self.t0 = self.lastStats = CACurrentMediaTime();
    self.pump = [NSTimer timerWithTimeInterval:1.0 / 60.0 target:self selector:@selector(tick:)
                                      userInfo:nil repeats:YES];
    [[NSRunLoop currentRunLoop] addTimer:self.pump forMode:NSRunLoopCommonModes];
    if (g_opt.exit_after > 0)
        [self.window performSelector:@selector(performClose:) withObject:nil afterDelay:g_opt.exit_after];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)a { return YES; }

- (void)windowWillClose:(NSNotification*)n {
    [self.pump invalidate];
    self.pump = nil;
    if (g_core) {
        if (g_opt.stats) print_stats(CACurrentMediaTime() - self.t0);
        caliper_core_shutdown(g_core);   // detaches the live session (unmaps, never unlinks)
        g_core = nullptr;
    }
    remove_private_root(_dataDir);
    caliper_live::end_viewer_activity(self.activity);
    self.activity = nullptr;
}
@end

static int run_window() {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        ViewerDelegate* d = [ViewerDelegate new];
        [NSApp setDelegate:d];
        [NSApp run];
    }
    return 0;
}

static void headless_frame() {
    @autoreleasepool {
        draw_headless_frame();
    }
}

int main(int argc, const char* argv[]) {
    return run(argc, argv, run_window, headless_frame);
}
