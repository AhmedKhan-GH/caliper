---
kind: procedure
---

# Core Frame Loop

An embedding program drives the Caliper C++ view part through five ordered C calls from its own event loop. The Caliper C++ view part never runs its own message loop, never polls OS events, and never waits for vsync. This guide covers core setup, window attachment, input translation, callbacks, built-in tensor views, and live session updates. For the C++17 RAII wrapper (`caliper::embed::Core`), see [Window and Offscreen Views](embed-views.md) and [Embed Component Calls](embed-calls.md).

```mermaid
sequenceDiagram
    participant Host as Embedding Program
    participant Core as CaliperCore
    Host->>Core: caliper_core_create(&desc)
    Host->>Core: caliper_core_attach_canvas(core, view, &canvas)
    Host->>Core: caliper_core_load_instrument(core, id)
    loop Every display tick
        Host->>Core: caliper_core_event(core, &ev)
        Host->>Core: caliper_core_frame(core)
    end
    Host->>Core: caliper_core_shutdown(core)
```

## Five-Call Lifecycle

Every call below except `caliper_embed_api_version()` and the any-thread host services runs on one frame thread:

1. **Create the core.** Zero-initialize `CaliperCoreDesc`, set `struct_size = sizeof desc`, choose `CALIPER_RENDERER_DEFAULT`, and call `caliper_core_create(&desc)`. A process holds at most one live core at a time, so a second call returns `NULL` until shutdown finishes.
2. **Attach one canvas.** Zero-initialize `CaliperCanvasDesc`, set `struct_size = sizeof canvas`, pick `CALIPER_CANVAS_WINDOW` or `CALIPER_CANVAS_OFFSCREEN`, and call `caliper_core_attach_canvas(core, native_view, &canvas)`. The renderer starts here and returns `0` with `caliper_core_last_error(core)` set if Metal or Vulkan cannot start.
3. **Load an instrument.** Call `caliper_core_load_instrument(core, manifest_id)` after canvas attachment. A new id tears down any active instrument first, but an unknown id refuses and leaves the active instrument alone. Call `caliper_core_unload_instrument(core)` between frames to unload without replacement.
4. **Pump frames and input.** Call `caliper_core_event(core, &ev)` when toolkit events arrive. Call `caliper_core_frame(core)` once per tick from your timer, display link, or Win32 loop. Each call clears the canvas, draws the loaded instrument under the crash guard, draws built-in views, and presents.
5. **Shut down.** Call `caliper_core_shutdown(core)` before you destroy the window. Shutdown joins worker jobs, unloads the instrument, and destroys live and tensor views. It then closes DuckDB stores, tears down the renderer and ImGui contexts, and releases the one-core lock.

## Window Attachment and HiDPI

Pass an `NSView*` on macOS or an `HWND` on Windows as `native_view` with `CALIPER_CANVAS_WINDOW`. On macOS, the Metal backend attaches a `CAMetalLayer` to your `NSView` (see `examples/embed_host/main.mm`). On Windows, the Vulkan backend creates a swapchain surface for your `HWND` (see `examples/embed_host/main_win32.cpp`).

Always pass physical pixels to `CaliperCanvasDesc.width` and `height`. Pass the display scale factor (`backingScaleFactor` on AppKit, `GetDpiForWindow(hwnd) / 96.0f` on Win32) in `content_scale`. A value of `0` or less defaults to `1.0f`.

```objc
CGFloat scale = window.backingScaleFactor;
CaliperCanvasDesc canvas = { .struct_size = sizeof canvas };
canvas.mode          = CALIPER_CANVAS_WINDOW;
canvas.width         = (int)(view.bounds.size.width * scale);
canvas.height        = (int)(view.bounds.size.height * scale);
canvas.content_scale = (float)scale;

if (!caliper_core_attach_canvas(core, (__bridge void*)view, &canvas)) {
    fprintf(stderr, "attach_canvas failed: %s\n", caliper_core_last_error(core));
}
```

When a window resizes or moves between displays with different DPI, send `CALIPER_EVENT_CONTENT_SCALE` and `CALIPER_EVENT_RESIZE` with the new physical dimensions.

## Toolkit Input Translation

Translate your window toolkit's events into `CaliperInputEvent` structs with `struct_size = sizeof ev`, zero unused fields, and pass them to `caliper_core_event(core, &ev)`. Mouse coordinates must use physical pixels with a top-left origin (flip Y on AppKit `NSView`).

| `CaliperEventType` | Fields Read | Notes |
|---|---|---|
| `CALIPER_EVENT_MOUSE_MOVE` | `x`, `y` | Physical pixels, top-left origin. Core divides by `content_scale`. |
| `CALIPER_EVENT_MOUSE_BUTTON` | `button`, `down` | `button`: `0` left, `1` right, `2` middle. `down`: `1` press, `0` release. |
| `CALIPER_EVENT_MOUSE_SCROLL` | `dx`, `dy` | Scroll deltas in wheel units. |
| `CALIPER_EVENT_KEY` | `key`, `down`, `mods` | `key` is an `ImGuiKey` value. `mods` combines `CALIPER_MOD_CTRL`, `CALIPER_MOD_SHIFT`, `CALIPER_MOD_ALT`, and `CALIPER_MOD_SUPER`. |
| `CALIPER_EVENT_TEXT` | `codepoint` | UTF-32 code point for typed text input. |
| `CALIPER_EVENT_RESIZE` | `width`, `height` | New canvas size in physical pixels (must be positive). |
| `CALIPER_EVENT_CONTENT_SCALE` | `scale` | New display scale factor (must be positive). |
| `CALIPER_EVENT_FOCUS` | `focused` | `1` on focus gain, `0` on focus loss. |

## Callbacks, Data Root, and Discovery

`CaliperCoreDesc` controls diagnostics, crash containment, storage, and instrument discovery for one core:

- **Log callback (`log_fn`).** Core messages (renderer choice, refusals, fault summaries) arrive untagged on the frame thread. Instrument lines from `caliper.log.v1` arrive tagged with `[instrument] ` from any thread. Marshal to your UI thread before you update UI state. With `log_fn` set to `NULL`, both streams write to `stderr`.
- **Fault callback (`crash_fn`).** If a library instrument faults in a frame, the crash guard quarantines it and cancels its jobs. The core tears it down after render and invokes `crash_fn(userdata, instrument_id, fault)`. The core and your program stay up.
- **Per-core data root (`data_dir`).** A non-`NULL` path holds `metrics.duckdb`, `data.duckdb`, artifacts, `data/<id>/`, and `imgui.ini` for that core. The core creates that folder if absent. With `NULL`, the core uses `CALIPER_DATA_DIR` or the OS default and disables `imgui.ini` saves.
- **Instrument search order (`instruments_dir`).** The core checks `instruments_dir`, then `CALIPER_INSTRUMENT_PATH`, then the user instruments folder, then `instruments` beside the executable. A build folder with an `instruments/` subfolder resolves that subfolder automatically.

## Built-In Tensor Views and Live Sessions

A native program can draw tensors directly with `caliper_core_view_tensor()` (`include/caliper/embed.h`) and no loaded instrument. Pass a contiguous 2-D `float32` `(H, W)` tensor for a colormapped heatmap (`colormap` `0` to `15`). Or pass a 3-D `uint8` `(H, W, 4)` tensor for an RGBA image on `CALIPER_DEV_CPU` or `CALIPER_DEV_METAL`:

```c
float data[4 * 4] = {
    0.0f, 0.25f, 0.5f, 1.0f,
    0.1f, 0.40f, 0.6f, 0.9f,
    0.2f, 0.55f, 0.7f, 0.8f,
    0.3f, 0.65f, 0.8f, 0.7f,
};
CaliperTensor tensor = { .struct_size = sizeof tensor };
tensor.data       = data;
tensor.dtype      = CALIPER_DT_F32;
tensor.ndim       = 2;
tensor.shape[0]   = 4;  tensor.shape[1]   = 4;
tensor.strides[0] = 4;  tensor.strides[1] = 1;
tensor.device     = CALIPER_DEV_CPU;

CaliperViewDesc view = { .struct_size = sizeof view };
view.name     = "probe";
view.tensor   = &tensor;
view.colormap = 0;
view.vmin     = 0.0f;
view.vmax     = 1.0f;
caliper_core_view_tensor(core, &view);
```

To attach a core to a live Caliper Python session or WebSocket stream (`include/caliper/live.h`), attach after canvas setup. Use `caliper_core_live_attach()`, `caliper_core_live_attach_pid()`, or `caliper_core_live_attach_url()`. Then call `caliper_core_live_poll(core)` before each `caliper_core_frame(core)` call. On macOS, keep your frame timer active when your window hides so heartbeats stay fresh. See [Live Session Attachment](embedding-api.md#live-session-attachment) for every live-session call.
