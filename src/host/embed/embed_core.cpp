// ===========================================================================
// embed_core.cpp — implementation of the embed C ABI (caliper/embed.h) inside
// libcaliper (Compass R4, L2a). This is the seam that makes "embeddable" true:
// it COMPOSES the existing pieces the L1 extraction proved out — core_lifecycle
// (renderer selection + instrument-canvas ImGui context), the service registry
// (services_init/set_renderer/shutdown), the instrument loader, and a frame arc
// carved from main.cpp::run() — behind a toolkit-free C surface. No new
// rendering, no new service; just the ordered wiring, GLFW-free.
//
// ORDERING IS LOAD-BEARING (l1-survey §6, main.cpp:76-114 / 417-439). Every
// step below cites the exe path it mirrors; the documented crashes behind each
// reordering (MTLTexture UAF, DuckDB static-dtor malloc abort, worker-touching-
// freed-instrument 139) bind here identically. Do not reorder.
//
// This TU is plain C++: all Metal lives behind the HostRenderer canvas_* seam
// (metal_renderer.mm), so ObjC stays scoped to the backend .mm files.
// ===========================================================================
#include "caliper/embed.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <imgui.h>

#include "app_paths.h"
#include "../env_gen.h"
#include "instrument_loader.h"
#include "core_lifecycle.h"
#include "host_services.h"
#include "job_system.h"   // complete JobSystem (host_job_system().cancel_all_and_join)
#include "host_version.h"
#include "frame_watchdog.h"
#include "renderer/host_renderer.h"
#include "tensor_bridge.h"   // TensorBridge (views), colormap_lut, bridge_last_reject

#include <caliper/abi.h>
#include <caliper/services/log_v1.h>   // CaliperLogLevel (instrument log routing)

#include <cstdlib>
#include <filesystem>
#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  define NOMINMAX
#  include <windows.h>
#endif

using namespace caliper_host;

// The CaliperCore struct and the v1.2 TensorView record live in embed_core.h
// so the live-streaming module (src/host/live) shares them.
#include "embed_core.h"
#include "render_stats.h"

namespace {

// One CaliperCore per process in v0 (the process is already bound to one
// libtorch; full de-singletonization is not L2a). This lock makes the refusal
// honest — a second create() returns NULL while one is live.
//
// ATOMIC, not a plain pointer: two threads racing caliper_core_create must
// not BOTH pass the guard and each half-build a core over the shared process
// globals (ImGui context, service registry). The slot is claimed with a single
// compare-exchange BEFORE any construction — the loser refuses immediately, and
// the winner holds a sentinel reservation until it either publishes the real
// pointer or releases the slot on a build failure.
// The slot itself lives in embed_views.cpp beside the hosted core, which
// claims it too (embed_core.h).
std::atomic<CaliperCore*>& g_live_core = caliper_core_slot();
CaliperCore* const kCoreReserved = caliper_core_slot_reserved();

double now_sec() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double>(clock::now() - t0).count();
}

}  // namespace

// Instrument log.v1 sink: route each instrument log line to the
// embedder's log_fn, TAGGED "[instrument] " so a host can tell instrument lines apart
// from core diagnostics (core->log delivers those UNtagged). Installed at create
// only when the embedder provided a log_fn; the caliper exe installs nothing and
// keeps stderr. `ud` is the CaliperCore*; it is only dereferenced while the sink
// is installed, which is strictly between create (this core alive) and shutdown's
// post-join clear — no worker can call it after log_fn is gone.
static void embed_instrument_log_sink(void* ud, CaliperLogLevel level,
                                      const char* msg) {
    CaliperCore* core = static_cast<CaliperCore*>(ud);
    if (!core->log_fn) return;
    std::string tagged = "[instrument] ";
    tagged += (msg ? msg : "");
    core->log_fn(core->userdata, static_cast<int>(level), tagged.c_str());
}

// v1.2 view helpers (embed_views.cpp, with the view ABI and the hosted core).
static void views_destroy_all(CaliperCore* core) { caliper_embed_views_destroy_all(core); }
static void views_draw(CaliperCore* core) { caliper_embed_views_draw(core); }

// ---------------------------------------------------------------------------
// create / shutdown
// ---------------------------------------------------------------------------
CaliperCore* caliper_core_create(const CaliperCoreDesc* desc) {
    if (!desc || desc->struct_size < sizeof(CaliperCoreDesc)) {
        std::fprintf(stderr, "[embed] create: null/short CaliperCoreDesc\n");
        return nullptr;
    }
    // Claim the one-core-per-process slot atomically BEFORE building anything.
    // A racing second create sees the CAS fail and refuses; only the
    // winner proceeds, holding kCoreReserved until it publishes or releases.
    CaliperCore* expected = nullptr;
    if (!g_live_core.compare_exchange_strong(expected, kCoreReserved,
                                             std::memory_order_acq_rel)) {
        // Honest refusal (§4.3): one core per process in v0.
        if (desc->log_fn)
            desc->log_fn(desc->userdata, 2,
                         "caliper_core_create: a core is already live "
                         "(one per process in v0); shut it down first");
        else
            std::fprintf(stderr, "[embed] create refused: a core is already "
                                 "live (one per process in v0)\n");
        return nullptr;
    }

    // Release the one-core slot if we bail before publishing — by an early
    // return OR by an exception unwinding out of this function. The CAS
    // above pinned kCoreReserved; if services_init() or the InstrumentLoader ctor
    // (or any step between here and the publish below) throws, this guard puts
    // the slot back to nullptr — otherwise it stays pinned forever and every
    // future caliper_core_create() refuses. Disarmed only once the real pointer
    // is about to be published.
    struct SlotGuard {
        bool armed = true;
        ~SlotGuard() {
            if (armed) {
                // Restore the default app-data root if data_dir routing was armed
                // for a create that then bailed — otherwise a failed create would
                // leak its per-core root into the next one.
                caliper::set_app_data_dir_override("");
                g_live_core.store(nullptr, std::memory_order_release);
            }
        }
    } slot_guard;

    // Route CaliperCoreDesc.data_dir into the app-data root BEFORE
    // the stores open (services_init) and the loader scans, so metrics/artifacts/
    // instrument-data land under the embedder's directory. NULL/empty => the OS
    // default is used, byte-for-byte as before (the caliper exe passes NULL).
    if (desc->data_dir && desc->data_dir[0])
        caliper::set_app_data_dir_override(desc->data_dir);

    auto core = std::make_unique<CaliperCore>();
    core->log_fn   = desc->log_fn;
    core->crash_fn = desc->crash_fn;
    core->userdata = desc->userdata;

    // STEP 1 (mirrors main.cpp:67): instrument-canvas ImGui/ImPlot/ImPlot3D contexts
    // FIRST — they must exist before the renderer wires its ImGui backend.
    core_create_ui_context();

    // imgui.ini placement. ImGui's default writes ./imgui.ini into the process
    // cwd — for an embedder (a Python script, Compass) that is the USER's working
    // directory, never ours to write. With a data_dir the window layout persists
    // at <data_dir>/imgui.ini (the string lives in the core, so the pointer is
    // valid until shutdown); without one there is NO layout persistence — an
    // anonymous embedder gets fresh default placement every run.
    {
        ImGuiIO& io = ImGui::GetIO();
        if (desc->data_dir && desc->data_dir[0]) {
            std::error_code ec;
            std::filesystem::create_directories(desc->data_dir, ec);   // usually exists
            core->ini_path =
                (std::filesystem::path(desc->data_dir) / "imgui.ini").string();
            io.IniFilename = core->ini_path.c_str();
        } else {
            io.IniFilename = nullptr;
        }
    }

    // STEP 2 (mirrors main.cpp / renderer selection). DEFAULT is the platform's
    // renderer (Metal/Vulkan), refused for CALIPER_RENDERER=gl; there is no
    // fallback renderer. An explicit backend that this OS can't build refuses
    // cleanly. A renderer that cannot start refuses at attach_canvas.
    std::string refusal = "requested renderer not available on this platform";
    switch (desc->renderer) {
        case CALIPER_RENDERER_DEFAULT:
            core->renderer = core_select_renderer(&refusal);
            break;
        case CALIPER_RENDERER_METAL:
#ifdef __APPLE__
            core->renderer = make_metal_renderer();
#endif
            break;
        case CALIPER_RENDERER_VULKAN:
#ifdef _WIN32
            core->renderer = make_vulkan_renderer();
#endif
            break;
    }
    if (core->renderer) {
        // Core-owned diagnostic through log_fn (NOT the instrument log service): the
        // resolved backend. The exe prints its own "[renderer] metal"; the embed
        // core routes the equivalent through the embedder's sink.
        core->log(1, std::string("renderer: ") + core->renderer->name());
    }
    if (!core->renderer) {
        ImGui::GetIO().IniFilename = nullptr;   // nothing to persist; write no file
        core_destroy_ui_context();
        // slot_guard releases the one-core slot on this return.
        const std::string line = "caliper_core_create: " + refusal;
        if (desc->log_fn)
            desc->log_fn(desc->userdata, 2, line.c_str());
        else
            std::fprintf(stderr, "[embed] %s\n", line.c_str());
        return nullptr;
    }

    // STEP 3 (mirrors main.cpp:90 / :94): open the service registry, then bind
    // the live renderer to the bridge. The bridge is lazy (constructed on first
    // thunk), so binding before the renderer's device exists (canvas_init) is
    // safe — the first bridge call happens during an instrument frame, post-attach.
    services_init();
    services_set_renderer(core->renderer.get());

    // STEP 4 (mirrors main.cpp:113-135): manifest-first discovery. The loader
    // never dlopens here — scan() only reads manifests. host_caps() is built from
    // static values, valid independent of services_init.
    core->loader = {new InstrumentLoader(host_caps(), caliper::app_data_path("data")),
                    [](InstrumentLoader* l) { delete l; }};
    // The search order of the caliper executable, with the embedder's
    // instruments_dir in the place of its --instruments folders: first, so it wins
    // a tie between equal versions.
    {
        std::vector<std::string> dev_dirs;
        if (desc->instruments_dir && desc->instruments_dir[0])
            dev_dirs.push_back(desc->instruments_dir);
        core->loader->scan(instrument_search_dirs(dev_dirs,
                                                  std::getenv(caliper_env::kInstrumentPath),
                                                  caliper::user_instruments_dir(),
                                                  caliper::shipped_instruments_dir()));
    }

    // Route instrument log.v1 lines to the embedder's log_fn. Installed here,
    // AFTER every fallible create step, so no failure path can leave a sink
    // pointing at a half-built core; cleared in shutdown after workers join. No
    // log_fn -> no sink -> stderr, exactly as the caliper exe runs.
    if (core->log_fn)
        set_instrument_log_sink(&embed_instrument_log_sink, core.get());

    // Publish the real pointer, replacing the sentinel reservation. Disarm the
    // guard first: from here on the slot legitimately holds a live core.
    slot_guard.armed = false;
    g_live_core.store(core.get(), std::memory_order_release);
    return core.release();
}

void caliper_core_shutdown(CaliperCore* core) {
    if (!core) return;
    // A hosted core owns none of what the teardown below destroys (the host's
    // renderer, contexts and stores): it only releases its own views.
    if (core->hosted) {
        caliper_core_destroy_hosted(core);
        return;
    }
    // Teardown reverses create (main.cpp:397-417). Workers FIRST: a job may hold
    // a pointer into instrument state, so join before close_all destroys it.
    host_job_system().cancel_all_and_join();
    if (core->loader) core->loader->close_all();
    // Live-streaming attach (src/host/live): release its GPU resources first,
    // with the bridge still bound (same discipline as the views below).
    caliper_live_shutdown(core);
    caliper_live_views_shutdown(core);
    // Built-in views: release their bridge textures and MTLBuffer imports while the
    // bridge still has its renderer — the same discipline as the instrument
    // teardown above (no GPU resource may outlive the renderer that owns it).
    views_destroy_all(core);
    // Instruments are down; drop the renderer from the bridge BEFORE renderer
    // teardown so no bridge thunk touches a destroyed renderer.
    services_set_renderer(nullptr);
    // Close DuckDB stores now — leaving them to static dtors races DuckDB's
    // globals and aborts in malloc at exit.
    services_shutdown();
    if (core->renderer) core->renderer->canvas_shutdown();  // no-op if unattached
    core->renderer.reset();
    // ImGui contexts last, AFTER the renderer's ImGui backend is gone. Flush the
    // layout to <data_dir>/imgui.ini explicitly (DestroyContext's own final save
    // is skipped below), then null IniFilename so the context never holds a
    // pointer into this core's ini_path past this point.
    {
        ImGuiIO& io = ImGui::GetIO();
        if (io.IniFilename) ImGui::SaveIniSettingsToDisk(io.IniFilename);
        io.IniFilename = nullptr;
    }
    core_destroy_ui_context();

    // Detach the instrument log sink LAST, once no instrument code can run again:
    // workers were joined above, and the loader's close_all() ran on_cleanup on THIS
    // (shutdown) thread with core->log_fn still valid — so the instrument's cleanup
    // log lines still reached the embedder. Clear it before the core is freed
    // (the sink trampoline holds this core pointer). No log_fn -> never installed.
    set_instrument_log_sink(nullptr, nullptr);

    // Restore the default app-data root: the stores are closed, and the next
    // core (NULL data_dir) must resolve the OS default again — the override is
    // tied to this core's lifetime.
    caliper::set_app_data_dir_override("");

    CaliperCore* expected = core;
    g_live_core.compare_exchange_strong(expected, nullptr,
                                        std::memory_order_acq_rel);
    delete core;
}

// ---------------------------------------------------------------------------
// canvas
// ---------------------------------------------------------------------------
int caliper_core_attach_canvas(CaliperCore* core, void* native_view,
                               const CaliperCanvasDesc* desc) {
    if (!core) return 0;
    if (!desc || desc->struct_size < sizeof(CaliperCanvasDesc)) {
        core->fail("attach_canvas: null/short CaliperCanvasDesc");
        return 0;
    }
    if (core->canvas_ready) {
        core->fail("attach_canvas: a canvas is already attached (one per core)");
        return 0;
    }
    if (desc->width <= 0 || desc->height <= 0) {
        core->fail("attach_canvas: canvas size must be positive");
        return 0;
    }
    HostRenderer::CanvasMode mode = (desc->mode == CALIPER_CANVAS_OFFSCREEN)
                                        ? HostRenderer::CANVAS_OFFSCREEN
                                        : HostRenderer::CANVAS_WINDOW;
    if (!core->renderer->canvas_init(native_view, mode, desc->width, desc->height)) {
        core->fail("attach_canvas: " + renderer_start_refusal(core->renderer->name(),
                                                              core->renderer->start_error()));
        return 0;
    }
    core->canvas_ready = true;
    core->canvas_mode = mode;
    core->canvas_w = desc->width;
    core->canvas_h = desc->height;
    core->scale = desc->content_scale > 0.0f ? desc->content_scale : 1.0f;
    core->last_frame_time = now_sec();
    core->last_error.clear();
    core->log(1, "canvas attached: " + std::to_string(core->canvas_w) + "x" +
                     std::to_string(core->canvas_h) + " @" +
                     std::to_string(core->scale) + "x (" +
                     (mode == HostRenderer::CANVAS_WINDOW ? "window" : "offscreen") +
                     ")");
    return 1;
}

// ---------------------------------------------------------------------------
// frame — the carved core arc of main.cpp::run() (new_frame -> guarded instrument
// draw -> render -> deferred teardown), minus every chrome item.
// ---------------------------------------------------------------------------
void caliper_core_frame(CaliperCore* core) {
    if (!core) return;
    if (core->hosted) {
        core->fail("frame: a hosted core draws inside its host's frame "
                   "(caliper_core_hosted_frame)");
        return;
    }
    if (!core->canvas_ready) {
        core->fail("frame: no canvas attached");
        return;
    }

    // The embed layer owns timing + size (there is no imgui_impl_glfw to set
    // them). DisplaySize is logical points; DisplayFramebufferScale carries the
    // DPI so ImGui_ImplMetal projects/viewports to the physical target.
    ImGuiIO& io = ImGui::GetIO();
    io.DisplayFramebufferScale = ImVec2(core->scale, core->scale);
    io.DisplaySize = ImVec2((float)core->canvas_w / core->scale,
                            (float)core->canvas_h / core->scale);
    const double now = now_sec();
    float dt = (float)(now - core->last_frame_time);
    io.DeltaTime = dt > 0.0f ? dt : (1.0f / 60.0f);   // ImGui asserts DeltaTime>0
    core->last_frame_time = now;

    core->renderer->canvas_new_frame();

    bool alive = true;
    if (core->active_instrument >= 0) {
        CaliperFrameInfo fi{};
        fi.struct_size = sizeof fi;
        fi.fb_width = core->canvas_w;    // physical px
        fi.fb_height = core->canvas_h;
        fi.dpi_scale = core->scale;
        fi.time_sec = now;
        fi.delta_sec = dt;   // same clock as io.DeltaTime
        double t0 = now_sec();
        alive = core->loader->frame(core->active_instrument, fi);  // crash-guarded inside
        core->watchdog.feed((now_sec() - t0) * 1000.0);
    }

    // Built-in tensor views draw AFTER the instrument (so they work with no
    // instrument loaded and float alongside one). Skipped on a fault frame: the
    // quarantined instrument may have left the ImGui window stack mid-Begin.
    if (alive) {
        caliper_live_views::layout_views(core);
        views_draw(core);
        caliper_live_views_frame(core);   // typed views: points/series/histogram
        caliper_live_frame(core);         // live session status (src/host/live)
    }

    // Render BEFORE any teardown: the instrument's draw list this frame may still
    // reference bridge textures; releasing them before the pass consumes the
    // draw list is a use-after-free (main.cpp:370). Deferred teardown follows.
    core->renderer->canvas_render();
    caliper_stats::end_frame(core);   // copies per frame (embed/render_stats.h)

    if (!alive) {
        // Instrument faulted mid-frame and was quarantined by the loader's crash
        // guard (existing machinery — we route it, we don't rebuild it). Tear
        // it down AFTER render, then surface it to the embedder.
        int crashed = core->active_instrument;
        std::string id = core->loader->at(crashed).manifest.id;
        std::string fault = core->loader->at(crashed).status_text;
        host_job_system().cancel_all_and_join();
        core->loader->teardown(crashed);
        core->active_instrument = -1;
        host_job_system().resume_submissions();
        if (core->crash_fn)
            core->crash_fn(core->userdata, id.c_str(), fault.c_str());
        else
            core->log(2, "instrument " + id + " faulted: " + fault);
    }
}

void caliper_core_event(CaliperCore* core, const CaliperInputEvent* ev) {
    if (!core || !ev) return;
    // struct_size gate (embed.h promises every struct is size-checked): a caller
    // built against an older, smaller CaliperInputEvent is dropped rather than
    // misread field-by-field. Same exact rule as create/attach_canvas.
    if (ev->struct_size < sizeof(CaliperInputEvent)) return;
    if (!core->canvas_ready) return;   // event before a canvas: no-op, no crash
    if (core->hosted) return;          // the host feeds its own window's input
    ImGuiIO& io = ImGui::GetIO();
    switch (ev->type) {
        case CALIPER_EVENT_MOUSE_MOVE:
            io.AddMousePosEvent(ev->x / core->scale, ev->y / core->scale);
            break;
        case CALIPER_EVENT_MOUSE_BUTTON:
            io.AddMouseButtonEvent(ev->button, ev->down != 0);
            break;
        case CALIPER_EVENT_MOUSE_SCROLL:
            io.AddMouseWheelEvent(ev->dx, ev->dy);
            break;
        case CALIPER_EVENT_KEY:
            io.AddKeyEvent(ImGuiMod_Ctrl,  (ev->mods & CALIPER_MOD_CTRL)  != 0);
            io.AddKeyEvent(ImGuiMod_Shift, (ev->mods & CALIPER_MOD_SHIFT) != 0);
            io.AddKeyEvent(ImGuiMod_Alt,   (ev->mods & CALIPER_MOD_ALT)   != 0);
            io.AddKeyEvent(ImGuiMod_Super, (ev->mods & CALIPER_MOD_SUPER) != 0);
            io.AddKeyEvent((ImGuiKey)ev->key, ev->down != 0);
            break;
        case CALIPER_EVENT_TEXT:
            io.AddInputCharacter(ev->codepoint);
            break;
        case CALIPER_EVENT_RESIZE:
            if (ev->width > 0 && ev->height > 0) {
                core->canvas_w = ev->width;
                core->canvas_h = ev->height;
                core->renderer->canvas_resize(ev->width, ev->height);
            }
            break;
        case CALIPER_EVENT_CONTENT_SCALE:
            if (ev->scale > 0.0f) core->scale = ev->scale;
            break;
        case CALIPER_EVENT_FOCUS:
            io.AddFocusEvent(ev->focused != 0);
            break;
    }
}

// ---------------------------------------------------------------------------
// instrument control (reuses the loader's manifest discovery)
// ---------------------------------------------------------------------------
int caliper_core_load_instrument(CaliperCore* core, const char* manifest_id) {
    if (!core || !manifest_id) return 0;
    if (!core->loader) { core->fail("load_instrument: no loader"); return 0; }
    // W1: an instrument's launch + first frame touch the renderer's ImGui backend
    // (canvas_init wired it). Loading before a canvas is attached is an honest
    // refusal — the header contract says attach first — not a deferred crash.
    if (!core->canvas_ready) {
        core->fail("load_instrument: attach a canvas before loading instruments");
        return 0;
    }
    const int idx = core->loader->find(manifest_id);
    if (idx < 0) {
        // An unknown id refuses WITHOUT disturbing a running instrument — a typo
        // must not kill the live session. Only a resolvable target proceeds to
        // the teardown-then-launch arc below.
        core->fail(std::string("load_instrument: no instrument with id ") + manifest_id);
        return 0;
    }

    // Tear down the currently-active instrument FIRST — same id (a clean restart) or
    // different id (a swap) — via the exact ordered arc the exe uses
    // (main.cpp): hard-join every worker (a job may hold a pointer
    // into instrument state — the worker-touching-freed-instrument 139 crash class),
    // THEN destroy the instance. Doing this BEFORE launch fixes two faults:
    //   (1) InstrumentLoader::launch would teardown a same-id Active entry with NO
    //       cancel_all_and_join first — the documented worker-touching-freed-instrument crash;
    //   (2) running cancel_all_and_join AFTER launch would cancel the NEW
    //       instrument's freshly-scheduled init jobs.
    // ACCEPTED CONSEQUENCE (documented in embed.h load_instrument): if the launch
    // below fails, the old instrument is already gone — a failed load leaves NO
    // instrument, not the previous one. load_instrument is called between frames (no
    // live draw list), so this teardown is immediate, mirroring unload_instrument.
    if (core->active_instrument >= 0) {
        host_job_system().cancel_all_and_join();
        core->loader->teardown(core->active_instrument);
        core->active_instrument = -1;
        host_job_system().resume_submissions();
    }

    // Build the CaliperHost prototype exactly as main.cpp::launch_instrument does;
    // the loader fills instrument_data_dir per entry before initialize().
    CaliperHost proto{};
    proto.struct_size  = sizeof(CaliperHost);
    proto.abi_epoch    = CALIPER_ABI_EPOCH;
    proto.host_version = kHostVersionU32;
    proto.instrument_data_dir = nullptr;
    proto.get_service = [](const CaliperHost*, const char* id) {
        return services_get(id);
    };
    if (!core->loader->launch(idx, proto)) {
        core->fail(std::string("load_instrument: launch refused/failed: ") +
                   core->loader->at(idx).status_text);
        return 0;   // active_instrument stays -1: a failed load leaves NO instrument.
    }

    core->active_instrument = idx;
    core->watchdog.reset();
    core->last_frame_time = now_sec();
    core->last_error.clear();
    core->log(1, std::string("instrument loaded: ") + manifest_id);
    return 1;
}

void caliper_core_unload_instrument(CaliperCore* core) {
    if (!core || core->active_instrument < 0) return;
    // Called between frames (no live draw list), so teardown immediately.
    // Workers first (they may reference instrument state), then the instance.
    host_job_system().cancel_all_and_join();
    core->loader->teardown(core->active_instrument);
    core->active_instrument = -1;
    host_job_system().resume_submissions();
}

int caliper_core_read_pixels(CaliperCore* core, void* buf, int stride) {
    if (!core) return 0;
    if (!core->canvas_ready || !buf) {
        if (core) core->fail("read_pixels: no canvas / null buffer");
        return 0;
    }
    return core->renderer->canvas_read_pixels((uint8_t*)buf, stride) ? 1 : 0;
}


// ---------------------------------------------------------------------------
// service consumption — vend from the SAME process registry an instrument
// gets. embed_core already builds the CaliperHost proto's get_service as a
// thunk over services_get() (load_instrument above); this is that same registry,
// exposed to the host directly. No new state, no per-core table: the service
// registry is process-global (host note: one core per process in v0), and the
// tables are process-static, so the returned pointer is valid until shutdown.
// ---------------------------------------------------------------------------
const void* caliper_core_get_service(CaliperCore* core, const char* id) {
    if (!core || !id) return nullptr;
    return services_get(id);   // NULL for unknown ids (services_get contract)
}

// ---------------------------------------------------------------------------
// version (v1.4): the encoding of the header this library was built from, so an
// embedder can compare it with the CALIPER_EMBED_VERSION it compiled against.
// ---------------------------------------------------------------------------
uint32_t caliper_embed_api_version(void) {
    return CALIPER_EMBED_VERSION;
}
