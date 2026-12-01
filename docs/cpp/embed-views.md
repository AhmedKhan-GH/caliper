---
kind: procedure
---

# Window and Offscreen Views

`Caliper::Embed` draws live views, direct tensors, and library instruments inside a native window or offscreen target. Link `Caliper::Embed` first through [CMake Setup](cmake-setup.md). For complete method tables, see [Embed Component Calls](embed-calls.md). For pure C programs and FFI hosts, see [Core Frame Loop](frame-loop.md), [Windowless Mode](windowless-mode.md), and [Caliper C++ View Part Reference](embedding-api.md).

## Offscreen Canvas and PNG Export

Include `<caliper/embed.hpp>`, create a `caliper::embed::Core`, and attach an offscreen canvas. Push a tensor view, then call `render_png()` to pump settle frames and write a PNG file:

```cpp
#include <caliper/embed.hpp>
#include <vector>

int main() {
    caliper::embed::Core core;
    if (!core.attach_offscreen(640, 400)) {
        return 1;
    }

    std::vector<float> grid(64 * 64);
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            grid[y * 64 + x] = static_cast<float>(x + y) / 126.0f;
        }
    }
    auto tv = caliper::TensorView::from_vector(grid, {64, 64});

    caliper::embed::EmbedViewOptions vopts;
    vopts.cmap = "viridis";
    vopts.vmin = 0.0f;
    vopts.vmax = 1.0f;
    vopts.raw = true;

    core.view_tensor("ramp", tv, vopts);
    core.render_png("ramp.png", /*settle_frames=*/3);
    return 0;
}
```

Use `core.read_pixels()` when you want an in-memory `caliper::embed::RgbaImage` instead of a file. Use `core.view_readback("ramp")` to copy one tensor view texture without window chrome.

## Typed Live Views in Process

Push heatmaps, images, point clouds, series, and histograms directly on the frame thread with `show_*` helpers:

```cpp
caliper::embed::LiveApplyOptions hopts;
hopts.cmap = "magma";
core.show_heatmap("weights", weight_tv, hopts);

std::vector<float> curve = {1.2f, 0.9f, 0.65f, 0.48f};
core.show_series("loss", caliper::TensorView::from_vector(curve));

std::vector<float> bins = {4.0f, 12.0f, 18.0f, 7.0f};
core.show_histogram("hist", caliper::TensorView::from_vector(bins), -1.0f, 1.0f);

core.pump_frames(3);
```

When `hopts.vmin` and `hopts.vmax` stay unset, `show_heatmap()` computes finite bounds automatically for contiguous CPU `F32` tensors.

## Native Window Attachment

Pass your platform window handle (`NSView*` on macOS or `HWND` on Windows) to `attach_window()`. Forward toolkit events with `Core` input helpers and call `frame()` once per display tick:

```cpp
// Physical pixel width and height, plus HiDPI backing scale factor.
if (!core.attach_window(native_view_ptr, phys_w, phys_h, backing_scale)) {
    std::cerr << core.last_error() << "\n";
    return 1;
}

// Inside your window event handlers:
core.resize(new_phys_w, new_phys_h, new_scale);
core.mouse_move(px, py);
core.mouse_button(0, is_down, px, py);
core.mouse_scroll(dx, dy);

// Once per display tick on the frame thread:
core.frame();
```

Call `core.shutdown()` (or let `core` leave scope) before you destroy the native window.

## Live Session Attachment

On macOS, connect `Core` to an in-process or external `caliper::Session` with `core.attach(session)`. `attach()` uses WebSocket when `session.serving()` is true, and it uses POSIX shared memory when `session.local_open()` is true:

```cpp
#include <chrono>
#include <thread>

caliper::Session session;
session.serve();

caliper::embed::Core core;
core.attach_offscreen(800, 600);
core.attach(session);

session.series(0.5, "loss");
for (int i = 0; i < 200; ++i) {
    core.frame();
    if (core.live_view_count() > 0) {
        break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
}
if (core.live_view_count() > 0) {
    core.render_png("session.png");
}
```

When a live stream attaches, every `core.frame()` call polls new snapshots before it renders. Call `core.attach_url()` or `core.attach_session()` to watch a separate C++ or Python process, and call `core.detach()` when finished.
