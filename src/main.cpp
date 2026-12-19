#include <iostream>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_internal.h>   // the input events of a frame, for CALIPER_FRAME_LOG
#include <backends/imgui_impl_glfw.h>   // the backend's mouse button callback, for the UI drivers' presses
#include <implot.h>
#include <implot3d.h>

#include "pages/instrument_page.h"
#include "stderr_line.h"
#include "ui/dock_layout.h"
#include "pages/landing_screen.h"
#include "pages/recent_projects.h"
#include "folder_picker.h"
#ifdef __APPLE__
#include "host/desktop_menu.h"
#endif
#include "pages/workspace_restore.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/ui_recovery.h"
#include "host/instrument_loader.h"
#include "host/instrument_process/launch.h"
#include "host/demo_workspace.h"
#include "host/builder/demo_files.h"
#include "host/host_cli.h"
#include "host/login_shell_env.h"
#include "caliper_codes.gen.h"
#include "host/env_gen.h"
#include "host/names_gen.h"
#include "host/background_process.h"
#include "host/app/desktop_settings.h"
#include "host/app/shot.h"
#include "host/app/stream_attach.h"
#include "host/host_services.h"
#include "host/core_lifecycle.h"
#include "host/job_system.h"
#include "host/host_version.h"
#include "host/renderer/host_renderer.h"
#include "host/frame_log.h"
#include "builder/load_log.h"
#include "host/mouse_latency.h"
#include "host/embed/embed_core.h"   // caliper_live_set_event_tap
#include "host/live/live_attach.h"
#ifdef __APPLE__
#include <sys/resource.h>
#include "host/live/live_net_source.h"   // parse_stream_url
#endif
#include "host/live/live_controls.h"
#include "host/live/live_ui_driver.h"
#include "host/live/live_views_scene.h"   // scene_view, for CALIPER_TEST_UI's blueprint page steps
#include "host/live/live_views_state.h"   // the views' header look
#include "host/live/live_scene.h"
#include "host/api/app_api.h"
#include "caliper/live_net.h"
#include "host/api/window_captures.h"
#include "host/open_url.h"
#include "host/builder/app_hooks.h"
#include "host/builder/app_providers.h"
#include "host/builder/approval_cards.h"
#include "host/builder/chat_pane.h"
#include "host/builder/save_prompt.h"
#include "host/builder/blueprint_page.h"
#if CALIPER_WITH_BUILDER
#include "host/cli_setup.h"
#include "host/builder/agent_settings.h"
#ifdef __APPLE__
#include "host/builder/builder_pane.h"
#endif
#include "host/builder/demo_launch.h"
#include "host/builder/widget_app.h"
#include "host/pages/loading_run.h"
#include "host/runner/model_runner.h"
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/session.h>
#include "host/blueprint_runtime/blueprint_runtime.h"
#include "host/blueprint_runtime/stroke_evidence.h"
#include "live/live_programs.h"
#endif
#include "host/builder/blueprint_ui_driver.h"
#include "app_paths.h"

#include <string>
#include <string_view>
#include <vector>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <deque>
#include <optional>
#include <set>
#include <system_error>
#include <chrono>
#include <thread>
#include <utility>
#ifdef _WIN32
#include <io.h>
#endif
#include "alive/alive_host.h"

// SIGTERM requests normal teardown and a checkpoint flush. The hidden app also handles SIGINT.
static volatile std::sig_atomic_t g_app_stop = 0;
extern "C" void caliper_app_on_signal(int) { g_app_stop = 1; }

enum class AppPage {
    Landing,
    Instrument,
    Live,     // an attached training script's views (F4 Attach to process)
    Blueprint,     // the builder session's open blueprint (host/builder/blueprint_page.h)
};

static std::string app_window_title(const std::string& detail = {}) {
    std::string title(caliper_names::kProductAppTitle);
    if (!detail.empty()) {
        title += " - ";
        title += detail;
    }
    return title;
}

// The live page's run bar and selection details in the house style: key
// buttons, secondary labels, the dense booktabs table, and bronze for the
// shared selection's highlight.
static caliper_live::ControlsLook house_controls_look() {
    caliper_live::ControlsLook l;
    l.button = [](const char* label, bool enabled, const char* reason) {
        return sternbild::key_button("", label, enabled, reason);
    };
    l.label = [](const char* text) {
        ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::secondary);
        ImGui::TextUnformatted(text);
        ImGui::PopStyleColor();
    };
    l.begin_table = [](const char* id, int columns) { return sternbild::begin_table(id, columns); };
    l.end_table = [] { sternbild::end_table(); };
    l.header_row = [] { sternbild::table_header_row(); };
    l.text = sternbild::col::parchment;
    l.secondary = sternbild::col::secondary;
    l.faint = sternbild::col::faint;
    return l;
}

// The live views' headers in the house style: the info string in mono at the
// small size, the tools in the UI face at the small size, bronze for a
// pressed tool and the live dot.
static caliper_live_views::Look house_view_look() {
    caliper_live_views::Look l;
    l.mono = sternbild::fonts().mono;
    l.mono_size = sternbild::font_size::ui_small;
    l.small_size = sternbild::font_size::ui_small;
    l.text = sternbild::col::parchment;
    l.faint = sternbild::col::faint;
    l.rule = sternbild::col::rule;
    l.accent = sternbild::col::bronze;
    l.plot = sternbild::col::parchment;
    return l;
}

#if CALIPER_WITH_BUILDER
namespace {

bool paths_refer_same(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty()) return false;
    if (a == b) return true;
    std::error_code ec;
    const auto pa = std::filesystem::weakly_canonical(std::filesystem::path(a), ec);
    if (ec) return false;
    const auto pb = std::filesystem::weakly_canonical(std::filesystem::path(b), ec);
    if (ec) return false;
    return pa == pb;
}

// Lightweight non-blocking probe of optional Python features (e.g. "examples")
// against an active runner Python interpreter when it is not the managed
// environment already probed by AgentSettings. All worker threads are joinable
// and joined on completion or shutdown so no thread or child process outlives
// the application.
struct DemoFeatureProbe {
    struct Shared {
        std::mutex m;
        std::atomic<bool> cancel{false};
        std::atomic<bool> done{false};
        std::map<std::string, bool> installed;
    };

    struct Worker {
        std::shared_ptr<Shared> shared;
        std::thread thread;
    };

    Worker active;
    std::vector<Worker> retired;
    bool probed = false;
    std::string probed_python;
    std::map<std::string, bool> installed;

    DemoFeatureProbe() = default;
    DemoFeatureProbe(const DemoFeatureProbe&) = delete;
    DemoFeatureProbe& operator=(const DemoFeatureProbe&) = delete;
    ~DemoFeatureProbe() { shutdown(); }

    void reap_retired() {
        for (auto it = retired.begin(); it != retired.end();) {
            if (!it->thread.joinable()) {
                it = retired.erase(it);
            } else if (!it->shared || it->shared->done.load(std::memory_order_acquire)) {
                it->thread.join();
                it = retired.erase(it);
            } else {
                ++it;
            }
        }
    }

    void cancel_inflight() {
        if (active.shared) {
            active.shared->cancel.store(true, std::memory_order_release);
            if (active.thread.joinable()) {
                if (active.shared->done.load(std::memory_order_acquire)) {
                    active.thread.join();
                } else {
                    retired.push_back(std::move(active));
                }
            }
            active = Worker{};
        }
        reap_retired();
    }

    void shutdown() {
        if (active.shared) active.shared->cancel.store(true, std::memory_order_release);
        if (active.thread.joinable()) active.thread.join();
        active = Worker{};
        for (Worker& w : retired) {
            if (w.shared) w.shared->cancel.store(true, std::memory_order_release);
            if (w.thread.joinable()) w.thread.join();
        }
        retired.clear();
    }

    void start(const std::string& python_exe) {
        cancel_inflight();
        probed = false;
        probed_python = python_exe;
        installed.clear();
        if (python_exe.empty()) {
            probed = true;
            return;
        }
        auto shared = std::make_shared<Shared>();

        const std::vector<caliper_host::SetupFeatureSpec> features = caliper_host::setup_features();
        std::vector<std::string> modules;
        std::set<std::string> seen;
        for (const caliper_host::SetupFeatureSpec& f : features) {
            for (const std::string& m : f.probe_modules) {
                if (seen.insert(m).second) modules.push_back(m);
            }
        }

        active.shared = shared;
        active.thread = std::thread([shared, python_exe, features, modules = std::move(modules)] {
            static const char kProbeCode[] =
                "import importlib.util, json, sys\n"
                "def _has(m):\n"
                "    try:\n"
                "        if importlib.util.find_spec(m) is not None: return True\n"
                "    except Exception:\n"
                "        pass\n"
                "    try:\n"
                "        parent, attr = m.rsplit('.', 1)\n"
                "        return hasattr(importlib.import_module(parent), attr)\n"
                "    except Exception:\n"
                "        return False\n"
                "print(json.dumps({m: _has(m) for m in sys.argv[1:]}))\n";

            std::string out;
            if (!shared->cancel.load(std::memory_order_acquire)) {
                caliper_builder::acp::SpawnOptions spawn;
                spawn.argv.reserve(3 + modules.size());
                spawn.argv.push_back(python_exe);
                spawn.argv.push_back("-c");
                spawn.argv.push_back(kProbeCode);
                for (const std::string& m : modules) spawn.argv.push_back(m);
                spawn.inherit_environment = true;
                spawn.new_process_group = true;

                caliper_builder::Error err;
                auto proc = caliper_builder::acp::Process::spawn(spawn, &err);
                if (proc) {
                    proc->close_stdin();
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
                    bool cancelled = false;
                    bool timed_out = false;
                    char buf[4096];
                    while (true) {
                        if (shared->cancel.load(std::memory_order_acquire)) {
                            cancelled = true;
                            break;
                        }
                        if (std::chrono::steady_clock::now() >= deadline) {
                            timed_out = true;
                            break;
                        }
                        std::size_t got = 0;
                        const auto io = proc->read_stdout(buf, sizeof(buf), &got, 50);
                        if (io == caliper_builder::acp::IoStatus::ok && got > 0) {
                            if (out.size() + got <= 256u * 1024u) out.append(buf, got);
                        } else if (io == caliper_builder::acp::IoStatus::eof ||
                                   io == caliper_builder::acp::IoStatus::error) {
                            break;
                        }
                    }
                    caliper_builder::acp::ExitStatus st;
                    if (cancelled) {
                        proc->terminate(0);
                    } else if (timed_out) {
                        proc->terminate(1000);
                    } else {
                        const auto wait_end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                        while (!proc->wait_for(25, &st)) {
                            if (shared->cancel.load(std::memory_order_acquire)) {
                                proc->terminate(0);
                                break;
                            }
                            if (std::chrono::steady_clock::now() >= wait_end) {
                                proc->terminate(1000);
                                break;
                            }
                        }
                    }
                }
            }

            std::map<std::string, bool> result;
            if (!shared->cancel.load(std::memory_order_acquire) && !out.empty()) {
                const auto pos = out.rfind('{');
                const std::string slice = pos == std::string::npos ? out : out.substr(pos);
                const nlohmann::json parsed = nlohmann::json::parse(slice, nullptr, false);
                if (parsed.is_object()) {
                    for (const caliper_host::SetupFeatureSpec& f : features) {
                        bool ok = !f.probe_modules.empty();
                        for (const std::string& m : f.probe_modules) {
                            const auto it = parsed.find(m);
                            if (it == parsed.end() || !it->is_boolean() || !it->get<bool>()) {
                                ok = false;
                                break;
                            }
                        }
                        result[f.id] = ok;
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lock(shared->m);
                if (!shared->cancel.load(std::memory_order_acquire)) shared->installed = std::move(result);
            }
            shared->done.store(true, std::memory_order_release);
        });
    }

    bool busy() const {
        return active.shared != nullptr;
    }

    void frame() {
        reap_retired();
        if (!active.shared || !active.shared->done.load(std::memory_order_acquire)) return;
        std::map<std::string, bool> found;
        {
            std::lock_guard<std::mutex> lock(active.shared->m);
            found = std::move(active.shared->installed);
        }
        if (active.thread.joinable()) active.thread.join();
        active = Worker{};
        installed = std::move(found);
        probed = true;
    }
};

}  // namespace
#endif

namespace {

void zoom_shortcuts(sternbild::DesktopZoom& zoom) {
    // ImGui maps Command to Ctrl on macOS. The main keyboard's plus
    // sign is Shift+Equal. Exact chords leave unmodified text and tabs alone.
    auto pressed = [](ImGuiKey key) { return ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | key); };
    if (pressed(ImGuiKey_0) || pressed(ImGuiKey_Keypad0))
        zoom.half_steps = zoom.default_steps;
    else if (pressed(ImGuiKey_Equal) || ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Equal) ||
             pressed(ImGuiKey_KeypadAdd) || pressed(ImGuiKey_KeypadEqual))
        zoom.half_steps = std::min(zoom.maximum, zoom.half_steps + 1);
    else if (pressed(ImGuiKey_Minus) || pressed(ImGuiKey_KeypadSubtract))
        zoom.half_steps = std::max(zoom.minimum, zoom.half_steps - 1);
}

// GLFW reports window points. ImGui uses logical positions for all hit
// tests. Keep the original point between polls, even if the pointer stays
// still through several zoom changes. ImGui floors its copy each frame.
struct WindowPointer {
    ImVec2 native = ImVec2(-FLT_MAX, -FLT_MAX);
    ImVec2 units = ImVec2(1.0f, 1.0f);
    ImU32 next_event = 0;

    void before_poll(ImGuiIO& io) {
        // GLFW also uses MousePos to suppress duplicates and to warp the cursor.
        if (!ImGui::IsMousePosValid(&io.MousePos)) return;
        if (io.WantSetMousePos) native = ImVec2(io.MousePos.x / units.x, io.MousePos.y / units.y);
        io.MousePos = native;
    }

    void before_frame(ImGuiContext& ctx, ImVec2 next) {
        ImGuiIO& io = ctx.IO;
        const bool present = ImGui::IsMousePosValid(&io.MousePos);
        const bool known = ImGui::IsMousePosValid(&native);
        const ImVec2 logical = known ? ImVec2(native.x * next.x, native.y * next.y) : native;
        if (present) io.MousePos = logical;
        if (known && (units.x != next.x || units.y != next.y)) {
            // Keep the exact drag distance before this frame's events. Scaling
            // a rounded origin can move it even when the pointer stays still.
            const ImVec2 previous = ctx.MouseLastValidPos;
            ctx.MouseLastValidPos = ImFloor(logical);
            if (present) io.MousePosPrev = ctx.MouseLastValidPos;
            for (int b = 0; b < ImGuiMouseButton_COUNT; ++b) {
                ImVec2& origin = io.MouseClickedPos[b];
                if (!ImGui::IsMousePosValid(&origin)) continue;
                if (io.MouseDown[b]) {
                    origin.x += ctx.MouseLastValidPos.x - previous.x;
                    origin.y += ctx.MouseLastValidPos.y - previous.y;
                } else {
                    origin = ImVec2(origin.x * (next.x / units.x), origin.y * (next.y / units.y));
                }
            }
        }
        units = next;
        next_event = ctx.InputEventsNextEventId;
        for (auto& event : ctx.InputEventsQueue) {
            if (event.Type != ImGuiInputEventType_MousePos) continue;
            auto& p = event.MousePos;
            if (p.PosX == -FLT_MAX || p.PosY == -FLT_MAX) continue;
            p.PosX *= units.x;
            p.PosY *= units.y;
        }
    }

    void after_frame(ImGuiContext& ctx) {
        // AddMousePosEvent records whole window points. Restore any events
        // that ImGui deferred, before the next poll appends to the queue.
        auto point = [this](const ImGuiInputEventMousePos& p) {
            if (p.PosX == -FLT_MAX || p.PosY == -FLT_MAX) return ImVec2(p.PosX, p.PosY);
            return ImVec2(std::round(p.PosX / units.x), std::round(p.PosY / units.y));
        };
        for (int i = ctx.InputEventsTrail.Size - 1; i >= 0; --i) {
            const auto& event = ctx.InputEventsTrail[i];
            if (event.Type != ImGuiInputEventType_MousePos) continue;
            // Retain the last window point for a held press outside the window.
            if (ImGui::IsMousePosValid(&ctx.IO.MousePos)) native = point(event.MousePos);
            break;
        }
        for (auto& event : ctx.InputEventsQueue) {
            if (event.EventId == next_event) break;  // New events already use window points.
            if (event.Type != ImGuiInputEventType_MousePos) continue;
            const ImVec2 p = point(event.MousePos);
            event.MousePos.PosX = p.x;
            event.MousePos.PosY = p.y;
        }
    }
};

}  // namespace

class CaliperApp {
public:
    // `instrument_dirs`: the --instruments folders, searched first. `hidden`:
    // the window is never shown (--hidden, CALIPER_HIDDEN=1), a testing aid.
    explicit CaliperApp(std::vector<std::string> instrument_dirs, bool hidden = false)
        : instrument_dirs_(std::move(instrument_dirs)), hidden_(hidden) {}

    // The builder session's workspace (app_session_options()), whose
    // instruments/ folder the loader searches for blueprint-based instruments.
    // Before initialize(); reading it creates nothing.
    void set_workspace(std::string dir) { workspace_dir_ = std::move(dir); }

    bool initialize() {
        // The hidden window takes the mechanism of the test binaries that open
        // hidden windows (tests/glfw_background.h): the background activation
        // policy before and after glfwInit(), and no menu bar from GLFW, so the
        // process has no Dock icon, takes no menu bar and is never activated.
        // The window is created invisible and unfocused (create_window_and_init)
        // and nothing shows it later; run() hides it again should anything do.
        if (hidden_) {
            caliper_host::use_background_activation_policy();
            glfwInitHint(GLFW_COCOA_MENUBAR, GLFW_FALSE);
        }
        if (!glfwInit()) {
            caliper_host::StderrLine() << "GLFW init failed";
            return false;
        }
        if (hidden_) caliper_host::use_background_activation_policy();

        // Renderer seam (docs/instruments/rendering.md): the choice of the
        // platform's renderer lives in libcaliper's core_lifecycle so every
        // embedder gets the same policy. The host owns the window and starts
        // the renderer below. There is no fallback renderer: where none is
        // chosen or it cannot start, the app refuses with one message.
        std::string refusal;
        renderer_ = caliper_host::core_select_renderer(&refusal);
        if (!renderer_) {
            caliper_host::StderrLine() << "caliper: " << refusal;
            glfwTerminate();
            return false;
        }

        // Display asleep / headless-ish states can return NULL here — fall
        // back to a sane default window instead of crashing at startup.
        GLFWmonitor* monitor = glfwGetPrimaryMonitor();
        int ww = 1440, wh = 900;
        if (hidden_) {
            // The same size on every display, for reproducible captures.
            ww = 1280;
            wh = 800;
        } else if (monitor) {
            int ax, ay, aw, ah;
            glfwGetMonitorWorkarea(monitor, &ax, &ay, &aw, &ah);
            // GLFW work areas and window sizes are both in screen coordinates.
            // Dividing by Retina scale here made the window half-sized.
            ww = (int)(aw * 0.95f);
            wh = (int)(ah * 0.95f);
        }

        // Dev hook: CALIPER_WINDOW_SIZE=<W>x<H> (e.g. 1440x900, screen
        // coordinates) overrides the 95%-of-work-area size, so screenshots and
        // layout checks are reproducible on any display. Malformed values are
        // ignored and the default stands.
        if (const char* ws = std::getenv(caliper_env::kWindowSize)) {
            int w = 0, h = 0;
            char tail = 0;
            if (std::sscanf(ws, "%dx%d%c", &w, &h, &tail) == 2 &&
                w > 0 && h > 0 && w <= 16384 && h <= 16384) {
                ww = w;
                wh = h;
            }
        }

        // Instrument-canvas ImGui/ImPlot/ImPlot3D contexts + docking flag are
        // created by libcaliper (core_lifecycle) — they must exist before the
        // renderer wires its ImGui backend. Host chrome styling follows.
        caliper_host::core_create_ui_context();

        // imgui.ini lives in the app-data folder, not the working directory:
        // the landing panes and the instrument dock layout persist per user,
        // and a launch from Finder (cwd "/") or a build dir no longer drops
        // ini files around. IniFilename is a raw pointer read until shutdown,
        // so the path string is static.
        static const std::string ini = caliper::app_data_path("imgui.ini");
        // The hidden window reads and writes no layout: every run is a first
        // run's, and the user's saved layout is left alone.
        ImGui::GetIO().IniFilename = hidden_ ? nullptr : ini.c_str();

        // Sternbild house style. Faces first: apply_style() reads the UI font
        // size, and the first NewFrame() fixes style.FontSizeBase from the
        // default font. The 1.92 dynamic atlas takes fonts before the backend
        // exists, so this precedes renderer_->init().
        sternbild::load_fonts();
        sternbild::apply_style();

        // Both renderers refresh the GLFW metrics immediately before NewFrame.
        // Only the desktop context uses this transform. The hidden drivers
        // already supply positions from logical item rectangles.
        desktop_settings_.start(caliper::app_data_dir());
        ImGuiContextHook hook;
        hook.Type = ImGuiContextHookType_NewFramePre;
        hook.UserData = this;
        hook.Callback = [](ImGuiContext* ctx, ImGuiContextHook* hook) {
            auto& app = *static_cast<CaliperApp*>(hook->UserData);
            app.desktop_settings_.refresh();
            const ImVec2 units = app.desktop_settings_.zoom().apply(ctx->IO);
            if (!app.hidden_) app.pointer_.before_frame(*ctx, units);
        };
        ImGui::AddContextHook(ImGui::GetCurrentContext(), &hook);

        if (!create_window_and_init(ww, wh)) {
            caliper_host::StderrLine() << "caliper: "
                      << caliper_host::renderer_start_refusal(
                             renderer_->name(), window_ ? renderer_->start_error()
                                                        : std::string("GLFW could not create a window"));
            glfwTerminate();
            return false;
        }
        caliper_host::StderrLine() << "[renderer] " << renderer_->name();
        landing_.log("renderer", renderer_->name());
        if (hidden_) {
            int fw = 0, fh = 0;
            glfwGetFramebufferSize(window_, &fw, &fh);
            caliper_host::StderrLine() << "[hidden] the window is not shown (visible "
                      << glfwGetWindowAttrib(window_, GLFW_VISIBLE) << ", focused "
                      << glfwGetWindowAttrib(window_, GLFW_FOCUSED) << ", background policy "
                      << caliper_host::background_activation_policy_active() << ", framebuffer " << fw
                      << "x" << fh << ")";
        }
        caliper_host::services_init();
        // caliper.ui.v1_1 dock hints go to the instrument page's layout.
        caliper_host::set_dock_hint_sink(
            [](void* layout, const char* title, uint32_t role) {
                static_cast<caliper_host::DockLayout*>(layout)->hint(title, role);
            },
            &page_view_.dock_layout());
        // Hand the live renderer to the bridge (caliper.tensor_bridge.v1); it is
        // cleared before renderer teardown in cleanup(). Do this right after the
        // renderer is up so the first instrument frame can vend textures.
        caliper_host::services_set_renderer(renderer_.get());

        // Scan for instruments in the search order: the development folders
        // (--instruments, then CALIPER_INSTRUMENT_PATH), the workspace's
        // blueprint-based instruments, the user instruments folder, then the
        // instruments shipped next to the executable. Of several copies of
        // one id the loader keeps the highest version that passes. The
        // workspace's folder is only read, so a workspace that is not open
        // yet stays uncreated.
        scan_instruments();

        // Dev hook: CALIPER_AUTOLAUNCH=<manifest id> skips the landing page
        // and launches that instrument immediately — reproduces a row launch
        // for headless debugging/CI and seeds the future `caliper dev` workflow.
        if (const char* want_id = std::getenv(caliper_env::kAutolaunch)) {
            const int i = loader_->find(want_id);
            if (i >= 0) {
                caliper_host::StderrLine() << "[autolaunch] " << want_id;
                landing_.log("autolaunch", want_id);
                launch_instrument(i);
            }
        }

        // CALIPER_CHROMELESS=1, for recordings: the instrument page draws
        // neither its page bar nor its status bar, so the dock space and the
        // instrument's windows fill the whole window. Esc goes Home from
        // this mode. The landing and live pages keep their bars.
        if (const char* c = std::getenv(caliper_env::kChromeless))
            chromeless_ = std::strcmp(c, "1") == 0;

        // Dev hook: CALIPER_AUTOATTACH=<pid> attaches to that process's live
        // session as soon as the landing lists it (F4, then Enter on its row),
        // for screenshots and headless checks of the live page. Once: a
        // session that cannot attach is left alone.
        if (const char* aa = std::getenv(caliper_env::kAutoattach))
            autoattach_pid_ = std::atoi(aa);

        // Testing aid: CALIPER_TEST_UI=<script> plays scripted mouse and key
        // input into the live page (live/live_ui_driver.h), only while the
        // window is hidden, so a test clicks the real widgets and nothing
        // appears on the screen.
        if (const char* ui = std::getenv(caliper_env::kTestUi)) {
            if (hidden_ && *ui) {
                ui_driver_ = std::make_unique<caliper_live::UiDriver>(ui);
                give_ui_driver_blueprint_hooks();
            }
            else if (*ui) caliper_host::StderrLine() << "[ui] " << caliper_env::kTestUi << " needs --hidden; ignored";
        }
        // The same for the blueprint page (builder/blueprint_ui_driver.h), whose shots
        // go to CALIPER_TEST_BLUEPRINT_UI_SHOTS.
        if (const char* su = std::getenv(caliper_env::kTestBlueprintUi)) {
            const char* dir = std::getenv(caliper_env::kTestBlueprintUiShots);
            if (hidden_ && *su) blueprint_ui_ = std::make_unique<caliper_host::BlueprintUiDriver>(su, dir ? dir : ".");
            else if (*su) caliper_host::StderrLine() << "[ui] " << caliper_env::kTestBlueprintUi << " needs --hidden; ignored";
        }
        // CALIPER_FRAME_LOG=<file>: one line per frame of the visible or hidden app
        // (host/frame_log.h, log_frame()), for a person who records a stall.
        if (const char* fl = std::getenv(caliper_env::kFrameLog); fl && *fl) {
            std::string header = kFrameLogHeader;
#if defined(__APPLE__) && CALIPER_WITH_BUILDER
            const char* shots = std::getenv(caliper_env::kTestBlueprintUiShots);
            if (blueprint_ui_ && blueprint_ui_->records_pen() && shots && *shots) {
                pen_dir_ = shots;
                header += "\tpen";
                // Avoid a framebuffer-only drawable at the first recorded frame.
                renderer_->trace_window_frame(0, {});
            }
#endif
            if (frame_log_.open(fl, header.c_str())) caliper_host::StderrLine() << "[frame log] " << fl;
            else caliper_host::StderrLine() << "[frame log] cannot open " << fl;
        }

        return true;
    }

    void run() {
#ifdef __APPLE__
        std::unique_ptr<caliper_host::DesktopMenu> menu;
        if (!hidden_) {
            menu = std::make_unique<caliper_host::DesktopMenu>(window_,
                [this](auto action) { return desktop_menu_enabled(action); });
        }
#endif
        // Dev hook: CALIPER_EXIT_AFTER=<seconds> requests a NORMAL window
        // close after N seconds — exercising the full teardown path
        // (on_cleanup, dlclose policy, renderer/context destruction) that
        // aliveness kill-checks skip. Clean-exit regressions hide there.
        double exit_after = 0.0;
        if (const char* ea = std::getenv(caliper_env::kExitAfter))
            exit_after = std::atof(ea);
        const double t0 = glfwGetTime();

        while (!glfwWindowShouldClose(window_) || loader_->close_processes_for_quit() || recent_updates_pending()) {
            if (exit_after > 0.0 && glfwGetTime() - t0 >= exit_after)
                glfwSetWindowShouldClose(window_, GLFW_TRUE);
            if (g_app_stop) glfwSetWindowShouldClose(window_, GLFW_TRUE);
            if (hidden_) {
                // A safety net: nothing in the app shows the window, but a
                // window that became visible is hidden again at once.
                if (glfwGetWindowAttrib(window_, GLFW_VISIBLE)) {
                    glfwHideWindow(window_);
                    caliper_host::StderrLine() << "[hidden] the window became visible and was hidden again";
                }
            }
            if (frame_log_.on()) {
                frame_times_ = FrameTimes{};
                frame_times_.top = frame_log_.now_ms();
            }
            if (page_ == AppPage::Live) {
                wait_for_live_frame();
                if (frame_log_.on()) {
                    frame_times_.wait_ms = frame_log_.now_ms() - frame_times_.top;
                    frame_times_.wait = "live_page_tick";
                }
            }
            // An attached session: claim and apply the newest completed
            // snapshot of every view before the frame draws them (the live
            // core's order: poll, then frame). Never waits on the script. The
            // attachment lasts across every page until Detach, so it is
            // polled on every page, for the catalog's live sources.
            if (live_.attached()) live_.poll();
            if (autoattach_pid_ > 0 && page_ == AppPage::Landing) autoattach();
            note_live_events();
            note_control_lines();

            // Caliper API (--api) and the builder session's commands: the
            // calls that read or change the app run here, between frames, as
            // CALIPER_AUTOLAUNCH launches. A capture arms the read-back of the
            // frame drawn next (window_captures.h).
            loader_->poll_processes();
            if (api_.running()) serve_api();
            session_->frame();
#if CALIPER_WITH_BUILDER
            if (pending_stream_ && !pending_stream_->link.empty() &&
                !session_->opening() && !session_->worker_busy()) {
                auto request = std::move(*pending_stream_);
                pending_stream_.reset();
                attach_stream(std::move(request));
            }
            for (auto& [_, probe] : demo_feature_probes_) probe.frame();
            if (!builtin_demos_.empty() && agent_settings_.revision() != demo_agent_revision_) {
                refresh_demo_python_state();
            }
            if (page_ == AppPage::Landing && glfwGetTime() >= demo_refresh_at_) {
                demo_refresh_at_ = glfwGetTime() + 2.0;
                const auto previous = caliper_host::installed_demo_instrument_dirs(external_demos_);
                refresh_external_demos();
                if (previous != caliper_host::installed_demo_instrument_dirs(external_demos_)) {
                    loader_->close_all();
                    scan_instruments();
                    landing_.select(-1);
                }
            }
            frame_runner();
            providers_.frame(*session_, live_, program_host_);
            // GPU programs (design/gpu-programs.md, Attachment): the attached
            // script's programs follow the open blueprint's, and its PROGRAM_STATE
            // becomes program.status and the program events.
            // The session also gives the params' values and the operators' input shapes.
            providers_.refresh_retention(program_host_);
            program_host_.pump(program_link_, session_->session());
#endif
#if CALIPER_WITH_BUILDER && defined(__APPLE__)
            if (!pending_mnist_session_.empty()) {
                // A save prompt can outlive the selection on the Live page.
                if (page_ == AppPage::Live && pending_mnist_session_ == live_.status().session &&
                    can_open_live_mnist()) {
                    caliper_live::StreamUrl url;
                    std::string why;
                    if (caliper_live::parse_stream_url(live_url_, &url, &why))
                        launch_builtin_demo_now("mnist", "class_separation", url.ws_url + "&session=" + pending_mnist_session_);
                }
                pending_mnist_session_.clear();
            }
#endif
            if (!pending_demo_launch_id_.empty()) {
                const std::string demo_id = std::move(pending_demo_launch_id_);
                pending_demo_launch_id_.clear();
                const std::string instrument = std::move(pending_demo_instrument_);
                pending_demo_instrument_.clear();
                const bool mnist_script = std::exchange(pending_mnist_script_launch_, false);
                launch_builtin_demo_now(demo_id, instrument, {}, mnist_script);
            }
            if (!pending_project_.empty()) {
                const std::string folder = std::move(pending_project_);
                pending_project_.clear();
                open_project_now(folder, pending_project_from_);
            }
            // The app opens the default workspace only when something first
            // needs it; it goes on the recent list then.
            if (recorded_project_ != workspace_dir_ && session_->session()) remember_project(workspace_dir_);
            poll_recent_updates();
            save_prompt_.frame(*session_);   // "Save changes to <name>?" and what waits on it
            approvals_->frame(session_->session(), session_->worker_busy(), glfwGetTime());
#if CALIPER_WITH_BUILDER
            // The same note in the instrument's status bar while the demo is open and no run is attached.
            blueprint_page_->set_status_note(
                active_demo_ ? demo_script_check_.notice(*active_demo_, workspace_dir_, live_.attached()) : std::string(),
                active_demo_ ? caliper_host::DemoScriptCheck::notice_title(*active_demo_) : std::string());
            if (runner_) {
                if (auto fresh = runner_->try_list()) demo_runs_cache_ = std::move(*fresh);
            } else {
                demo_runs_cache_.clear();
            }
            // Completed-run Run Again header action (modeled on GitHub Actions' workflow run
            // header Re-run action): offered only when the built-in demo has an ended run and no
            // live run, following the Launch restart path (#302).
            const bool show_run_again =
                active_demo_ && !stream_demo_ && runner_ && session_->session() &&
                pending_demo_launch_id_.empty() && pending_demo_run_.empty() &&
                !demo_open_inflight_ && pending_blueprint_open_.empty() &&
                caliper_host::can_run_demo_again(*active_demo_, workspace_dir_, demo_runs_cache_, demo_script_check_);
            if (show_run_again) {
                blueprint_page_->set_run_again([this] {
                    if (!active_demo_ || page_run_again_) return;
                    page_run_again_.emplace();
                    page_run_again_failed_ = false;
                    demo_without_run_ = false;
                    demo_launch_by_person_ = true;
                    const std::string current = blueprint_page_->instrument_id();
                    if (auto* s = session_->session())
                        s->set_page_run_transition(caliper_builder::Session::PageRunTransition::starting);
                    pending_demo_run_ = current.empty() ? caliper_host::demo_start_instrument(*active_demo_) : current;
                    pending_mnist_script_run_ = active_demo_->id == "mnist" && active_demo_->demo_dir.empty() &&
                        blueprint_ui_ && blueprint_ui_->take_mnist_launch_click(caliper_host::BlueprintUiDriver::MnistLaunch::again);
                });
            } else {
                blueprint_page_->set_run_again({});
            }
#endif
            chat_->frame(*session_);   // the side chat polls its agent
            note_blueprint_instruments();
            note_drops();
            if (frame_log_.on() && !pen_dir_.empty() && blueprint_ui_ && !blueprint_ui_->pen_phase().empty()) {
                frame_times_.phase = blueprint_ui_->pen_phase();
                frame_times_.image = "pen-" + std::to_string(frame_no_ + 1) + ".bgra";
                renderer_->trace_window_frame(frame_no_ + 1, (pen_dir_ / frame_times_.image).string());
            }
            captures_.before_frame(*renderer_, [this](uint64_t t, int status, const std::string& why) {
                capture_error(t, status, why);
            });

            renderer_->new_frame_with_input([&] {
                // The drawable wait must finish before callbacks queue this frame's input.
                const double poll0 = frame_log_.on() ? frame_log_.now_ms() : 0.0;
                if (!hidden_) pointer_.before_poll(ImGui::GetIO());
                glfwPollEvents();
                if (frame_log_.on()) frame_times_.poll_ms = frame_log_.now_ms() - poll0;
#ifdef __APPLE__
                if (menu) menu->dispatch();
#endif
                // Hidden tests supply input at the same point as native callbacks.
#ifdef __APPLE__
                if (frame_log_.on() && !frame_times_.phase.empty()) {
                    struct rusage cpu{};
                    if (getrusage(RUSAGE_SELF, &cpu) == 0)
                        frame_times_.cpu_us = (cpu.ru_utime.tv_sec + cpu.ru_stime.tv_sec) * 1000000LL +
                                              cpu.ru_utime.tv_usec + cpu.ru_stime.tv_usec;
                    frame_times_.input_ns = caliper_load::now();
                }
#endif
                if (ui_driver_ && (page_ == AppPage::Live || (page_ == AppPage::Blueprint && ui_driver_->blueprint_step())))
                    feed_ui_driver();
                if (blueprint_ui_ && (page_ == AppPage::Blueprint || page_ == AppPage::Live || page_ == AppPage::Landing ||
                                 page_ == AppPage::Instrument))
                    feed_blueprint_ui();
            });
            auto zoom = desktop_settings_.zoom();
            zoom_shortcuts(zoom);
            if (!popup_open_prev_ && !save_prompt_.waiting() &&
                ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_W))
                request_window_close();
            desktop_settings_.set_zoom(zoom);
#if !CALIPER_WITH_BUILDER
            if (const auto& note = desktop_settings_.note(); note != desktop_settings_note_) {
                desktop_settings_note_ = note;
                landing_.log(note.empty() ? "settings ready" : "settings error", "settings.json", note);
            }
#endif
            int dw, dh;
            glfwGetFramebufferSize(window_, &dw, &dh);
#if CALIPER_WITH_BUILDER
            agent_settings_.read_keys();
            const bool mnist_project = active_demo_ && active_demo_->id == "mnist" && active_demo_->demo_dir.empty();
            const auto demo_run = [&](const caliper_builder::RunEntry& run) {
                return mnist_project && run.managed && run.script == active_demo_->run_script &&
                       run.args == active_demo_->run_args;
            };
            const bool managed_mnist = !live_managed_run_.empty() &&
                std::any_of(demo_runs_cache_.begin(), demo_runs_cache_.end(), [&](const auto& run) {
                    return run.id == live_managed_run_ && demo_run(run);
                });
            const bool mnist_attachment = mnist_project && live_.attached() && (stream_demo_ || managed_mnist);
            const auto latest_demo_run = std::find_if(demo_runs_cache_.rbegin(), demo_runs_cache_.rend(), demo_run);
            const bool starting_demo = !stream_demo_ && latest_demo_run != demo_runs_cache_.rend() &&
                latest_demo_run->state == "starting" && latest_demo_run->id != live_managed_run_;
            if (auto* s = session_->session()) {
                using Transition = caliper_builder::Session::PageRunTransition;
                if (page_run_again_) {
                    const auto& id = *page_run_again_;
                    const auto entry = std::find_if(demo_runs_cache_.begin(), demo_runs_cache_.end(),
                        [&](const auto& run) { return run.id == id; });
                    if ((id.empty() && pending_demo_run_.empty()) ||
                        (entry != demo_runs_cache_.end() &&
                         (entry->state == "failed" || entry->state == "exited" || entry->state == "stopped"))) {
                        page_run_again_.reset();
                        page_run_again_failed_ = true;
                    } else if (!id.empty() && live_.attached() && live_managed_run_ == id && s->history().run() == id) {
                        page_run_again_.reset();
                    }
                }
                // Opening an instrument can reuse the attached run or start no child.
                // Only a run transition supersedes the snapshot's run state.
                s->set_page_run_transition(page_run_again_
                    ? Transition::starting : page_run_again_failed_ ? Transition::failed
                    : starting_demo ? Transition::starting : Transition::none);
            }
            caliper_host::LoadingRun run_frame(session_->run_control(), live_, mnist_project, mnist_attachment, starting_demo);
#endif

            // Jobs tray (§7.5), on every page while a job runs or a failure
            // is kept (pages/instrument_page.h): this frame's jobs and whether
            // its strip is open. Each page draws the strip between its status
            // bar and its dock space, so the dock space ends above it.
            // Failures are kept until cleared, see note_failed_jobs.
            {
                auto views = caliper_host::host_job_system().views();
                note_failed_jobs(views);
                jobs_tray_.begin_frame(std::move(views), glfwGetTime());
            }
            sync_alive_host();

            if (page_ == AppPage::Landing) {
                // The workstation home, identical on every backend. It reads
                // loader_ live each frame, so statuses are always fresh.
                LandingScreen::Context ctx;
                ctx.loader = loader_.get();
                ctx.stop_instrument = [this](const std::string& id) { session_->request_instrument_stop(id); };
                ctx.renderer_name = renderer_->name();
                ctx.launch = [this](int i) { launch_from_landing(i); };
                ctx.restart = [this](int i) { restart_instrument(i); };
                ctx.sessions = &sessions_;
                ctx.attach = [this](const std::string& s) { attach_session(s); };
                ctx.after_bars = [this] { jobs_tray_.draw(); };
                ctx.attach_url = [this](const std::string& u) { attach_stream(u); };
                // The attached session, which the command bar shows with F5
                // Live page, the way back to it.
                LandingScreen::LiveSession live_row;
                if (live_.attached()) {
                    live_row.session = live_.status().session;
                    live_row.script = live_script_;
                    live_row.ended = !live_.status().alive && !live_.status().pending;
                    ctx.live = &live_row;
                    ctx.show_live = [this] { show_live_page(); };
                }
#if CALIPER_WITH_BUILDER
                LandingScreen::RunPreview run_preview;
                // Detach leaves the last run selected in the workspace history. A newer
                // entry can belong to a different run, even with the same script.
                std::string retained_run;
                if (!ctx.live && !starting_demo && !demo_runs_cache_.empty()) {
                    if (auto* session = session_->session()) retained_run = session->history().run();
                }
                const auto newest = std::find_if(demo_runs_cache_.rbegin(), demo_runs_cache_.rend(), [&](const auto& run) {
                    if (!run.managed) return false;
                    if (ctx.live) return run.id == live_managed_run_;
                    return retained_run.empty() || run.id == retained_run;
                });
                const caliper_builder::RunEntry* workspace_run = starting_demo ? &*latest_demo_run
                    : newest == demo_runs_cache_.rend() ? nullptr : &*newest;
                if (workspace_run || ctx.live) {
                    const bool terminal = workspace_run && (workspace_run->state == "finished" ||
                        workspace_run->state == "failed" || workspace_run->state == "stopped" ||
                        workspace_run->state == "exited");
                    if (workspace_run) {
                        run_preview.id = workspace_run->id;
                        run_preview.script = workspace_run->script;
                        run_preview.state = workspace_run->state;
                        run_preview.step = workspace_run->step;
                        run_preview.workspace = project_name();
                        run_preview.detached = !ctx.live && workspace_run->state != "starting";
                        // A detached workspace can still show the selected run's retained views.
                        if (ctx.live || starting_demo || (terminal && workspace_run->id == retained_run)) {
                            if (!run_preview.detached) run_preview.instrument = home_instrument_title_;
                            ctx.reopen_run_workspace = [this] { show_open_workspace(); };
                        } else if (workspace_run->state == "running" || workspace_run->state == "paused") {
                            // Only a click requests the switch. The normal runner frame opens the live page.
                            ctx.connect_run = [this, id = workspace_run->id] {
                                if (!runner_ || live_.attached()) return;
                                caliper_builder::Error error;
                                if (!runner_->control_of(id, &error)) landing_.log("attach failed", id, error.message);
                            };
                        }
                    } else {
                        run_preview.script = live_.status().script;
                        if (mnist_attachment && stream_demo_) {
                            run_preview.workspace = project_name();
                            run_preview.instrument = home_instrument_title_;
                            ctx.reopen_run_workspace = [this] { show_open_workspace(); };
                        }
                    }
                    if (const auto* current = caliper_host::LoadingRun::readout()) {
                        if (!terminal || current->state != "exited")
                            run_preview.state = current->state;
                        if (current->step && *current->step >= 0)
                            run_preview.step = static_cast<std::uint64_t>(*current->step);
                        auto sample = [](const std::optional<caliper_host::RunSample>& source)
                            -> std::optional<LandingScreen::RunPreview::Sample> {
                            if (!source) return std::nullopt;
                            LandingScreen::RunPreview::Sample result{source->value, {}};
                            if (source->step && *source->step >= 0)
                                result.step = static_cast<std::uint64_t>(*source->step);
                            return result;
                        };
                        run_preview.accuracy = sample(current->accuracy);
                        run_preview.loss = sample(current->loss);
                    }
                    ctx.run_preview = &run_preview;
                }
#endif
                ctx.blueprint_facts = [](const caliper_host::InstrumentEntry& e, BlueprintInstrumentFacts* f) {
                    return caliper_host::BlueprintPage::facts(e.blueprint_path, f);
                };
                ctx.shown_path = [this](const std::string& p) { return workspace_relative(p); };
                // Projects: the recent projects, the open one, and Open
                // Project, New Project and Remove from Recent Projects.
                ctx.recent = &recent_projects_.projects();
                ctx.recent_revision = recent_projects_.revision();
                ctx.open_project = demo_workspace(workspace_dir_) ? std::string() : workspace_dir_;
                ctx.open_project_folder = [this](const std::string& folder) { request_project(folder, "Open Project"); };
                // New Project: the form's checks at Create, then "Save changes?"
                // before anything is made, so Cancel leaves no folder; the
                // folder is made when the open goes on.
                ctx.new_project = [this](const std::string& name, const std::string& location, std::string* why) {
                    std::string folder;
                    if (!caliper_host::check_project_folder(name, location, &folder, why)) return false;
                    save_prompt_.ask("open " + name, [this, name, location] {
                        std::string made, why_not;
                        if (!caliper_host::create_project_folder(name, location, &made, &why_not)) {
                            landing_.log("project not made", name, why_not);
                            return;
                        }
                        landing_.log("new project", home_relative(made));
                        pending_project_ = made;
                        pending_project_from_ = "New Project";
                    });
                    return true;
                };
                ctx.remove_recent = [this](const std::string& folder) {
                    queue_recent_update(folder, 0, true);
                };
                // Open Project and New Project's Browse: the platform's folder
                // chooser (NSOpenPanel on macOS; a hidden app's request waits
                // for the driver), else the in-app dialog.
                if (!folder_chooser_) folder_chooser_ = caliper_host::native_folder_chooser(window_, hidden_);
                ctx.choose_folder = folder_chooser_;
#ifdef __APPLE__
                // Show in Finder in a row's menu; a hidden app opens no Finder
                // window and only says it in the Event Log.
                ctx.show_in_finder = [this](const std::string& folder) {
                    landing_.log("show in finder", home_relative(folder));
                    if (!hidden_) caliper_host::reveal_in_finder(folder);
                };
#endif
#if CALIPER_WITH_BUILDER
                save_prompt_.instruments.bind(ctx, *session_, save_prompt_);
                ctx.agent_settings = [this] { agent_settings_.set_open(true); };
                if (!builtin_demos_.empty() || !external_demos_.empty()) {
                    ctx.demos = build_landing_demos();
                    ctx.launch_demo = [this](const std::string& id) {
                        const bool mnist_script = id == "mnist" && blueprint_ui_ &&
                            blueprint_ui_->take_mnist_launch_click(caliper_host::BlueprintUiDriver::MnistLaunch::initial);
                        request_launch_demo(id, {}, true, mnist_script);
                    };
                    ctx.update_demo = [this](const std::string& id) {
                        agent_settings_.set_open(true);
                        agent_settings_.update_demo(id);
                    };
                    ctx.install_feature = [this](const std::string& feat) { request_install_feature(feat); };
                }
#endif
                landing_.draw(ctx);
            } else if (page_ == AppPage::Live) {
                draw_live_page();
            } else if (page_ == AppPage::Blueprint) {
                // Home goes back to the landing after the frame is rendered.
                bool go_back = false;
                // Dev hook: CALIPER_HOME_AFTER=<sec>, as on the other pages:
                // Home once, N sec after the blueprint page opened.
                if (const char* ha = std::getenv(caliper_env::kHomeAfter)) {
                    static double page_t0 = -1.0;
                    static bool fired = false;   // once: a blueprint page opened later stays
                    if (page_t0 < 0) page_t0 = glfwGetTime();
                    if (!fired && glfwGetTime() - page_t0 >= std::atof(ha)) go_back = fired = true;
                }
                if (blueprint_page_->draw(*session_, renderer_->name(), &jobs_tray_, blueprint_escape_pressed(),
                                          &save_prompt_, popup_open_prev_).home || go_back)
                    pending_blueprint_home_ = true;
            } else if (page_ == AppPage::Instrument) {
                // The chromeless page has no Home button. A running instrument
                // can still reserve Escape for its own interaction.
                const auto* process = loader_->at(active_instrument_).process.get();
                bool go_back = chromeless_ && (!process || !process->captures_escape()) && blueprint_escape_pressed();

                // Dev hook: CALIPER_HOME_AFTER=<sec> forces Home once, N sec
                // after the instrument page opened — reproduces "click Home
                // during training" headlessly (for the SIGSEGV repro).
                if (const char* ha = std::getenv(caliper_env::kHomeAfter)) {
                    static double page_t0 = -1.0;
                    static bool fired = false;   // once: an instrument page opened later stays
                    if (page_t0 < 0) page_t0 = glfwGetTime();
                    if (!fired && glfwGetTime() - page_t0 >= std::atof(ha)) go_back = fired = true;
                }

                double now = glfwGetTime();
                CaliperFrameInfo fi{};
                fi.struct_size = sizeof fi;
                fi.fb_width = dw; fi.fb_height = dh;              // physical px
                fi.dpi_scale = ImGui::GetIO().DisplayFramebufferScale.x;
                fi.time_sec = now;
                fi.delta_sec = now - last_frame_time_;
                last_frame_time_ = now;

                // The page bar and the status bar (unless CALIPER_CHROMELESS=1),
                // the dock space, docking by role and the instrument's frame
                // (pages/instrument_page.h, which `caliper shot` draws too).
                const caliper_host::InstrumentPage::Result page = page_view_.draw(
                    *loader_, active_instrument_, fi, renderer_->name(), chromeless_,
                    &jobs_tray_);
                if (blueprint_ui_) blueprint_ui_->remember_page_item("page:home", page.home_rect);
                if (page.home) go_back = true;

                if (!page.alive) {            // quarantined mid-frame
                    go_back = true;
                    // A failed job that caused it goes in Activity first.
                    note_failed_jobs(caliper_host::host_job_system().views());
                    const auto& a = loader_->at(active_instrument_);
                    landing_.log(caliper_host::instrument_status_word(a.status), a.manifest.name, a.status_text);
                }

                // Teardown is DEFERRED to after render() (see below): the
                // instrument's draw list THIS frame may reference bridge
                // textures, and releasing them in cleanup() before the Metal
                // render pass consumes that draw list is a use-after-free
                // (objc_retain on a freed MTLTexture). We only flag it here;
                // the instrument keeps drawing valid textures through this
                // frame's render.
                if (go_back) pending_home_ = active_instrument_;
            }

            bool opening_project = !pending_demo_launch_id_.empty();
#if CALIPER_WITH_BUILDER
            opening_project |= active_demo_ && session_->opening();
#endif
            blueprint_page_->draw_opening(opening_project,
                                          demo_open_inflight_ || (!pending_blueprint_open_.empty() && pending_blueprint_source_.origin == "ui"),
                                          pending_blueprint_open_);

            // "Save changes to <name>?" over whatever page is shown, while open.
            save_prompt_.draw();
#if CALIPER_WITH_BUILDER
            save_prompt_.instruments.draw(*session_);
#endif

#if CALIPER_WITH_BUILDER
            // The widget agent's settings, over whatever page is shown, in the
            // work area; ⌘, opens them anywhere.
            agent_settings_.frame();
            if (agent_settings_.is_open()) {
                const ImGuiViewport* vp = ImGui::GetMainViewport();
                agent_settings_.draw(vp->WorkPos.x, vp->WorkPos.y, vp->WorkSize.x, vp->WorkSize.y,
                                     caliper_host::house_blueprint_look());
            } else if (page_ == AppPage::Landing && agent_settings_.has_first_launch_offer()) {
                const ImGuiViewport* vp = ImGui::GetMainViewport();
                agent_settings_.draw_first_launch(vp->WorkPos.x, vp->WorkPos.y, vp->WorkSize.x, vp->WorkSize.y,
                                                  caliper_host::house_blueprint_look());
            }
            if (active_demo_ && runner_ && session_->session() && !session_->worker_busy()) {
                session_->session()->history().retain_programs(demo_capture_.programs);
                // Reopening a project or using an external stream never starts a local trainer.
                if ((demo_without_run_ || stream_demo_) && !pending_demo_run_.empty()) {
                    pending_demo_run_.clear();
                    pending_mnist_script_run_ = false;
                    demo_without_run_ = false;
                }
                if (!pending_demo_run_.empty() && !demo_open_inflight_ && pending_blueprint_open_.empty()) {
                    // The person's own launch of the unchanged shipped demo starts its run at once. No card
                    // and no panel come up, and a launch by an agent or the API starts nothing.
                    std::string run_error;
                    std::string started_id;
                    const bool mnist_script = std::exchange(pending_mnist_script_run_, false);
                    if (!page_run_again_) page_run_again_failed_ = false;
                    caliper_host::start_demo_run(*active_demo_, workspace_dir_, *runner_, demo_launch_by_person_,
                                                 &run_error, &started_id,
                                                 page_run_again_ ? &*page_run_again_ : nullptr);
                    if (!run_error.empty()) {
                        landing_.log("run failed", active_demo_->title, run_error);
                        if (mnist_script && blueprint_ui_) blueprint_ui_->mnist_launch_refused();
                    }
                    if (demo_launch_by_person_) {
                        if (started_id.empty()) demo_launch_without_child_ = run_error;
                        else demo_launch_run_id_ = std::move(started_id);
                    }
                    // Refresh the cached run list immediately so the next frame sees the starting run
                    // and hides Run Again without a one-frame flicker.
                    if (auto fresh = runner_->try_list()) demo_runs_cache_ = std::move(*fresh);
                    else demo_runs_cache_.clear();
                    pending_demo_run_.clear();
                }
                if (!stream_demo_) {
                    const auto error = caliper_host::advance_demo_forks(*active_demo_, *runner_, demo_forks_attempted_);
                    if (!error.empty()) landing_.log("demo fork failed", active_demo_->title, error);
                }
            }
#endif

            if (page_ == AppPage::Blueprint && !pending_blueprint_home_)
                blueprint_page_->finish_tab_input(*session_, save_prompt_);

            // Sampled after every window of the frame: next frame's Esc test
            // needs to know a popup was open before NewFrame() closed it.
            popup_open_prev_ = ImGui::IsPopupOpen(
                nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);

            renderer_->render(dw, dh);
#if defined(__APPLE__) && CALIPER_WITH_BUILDER
            if (frame_log_.on() && !frame_times_.phase.empty())
                frame_times_.pen = pen_frame(dw, dh, caliper_load::now());
#endif
            // The live camera can consume deferred motion during the draw.
            if (!hidden_) pointer_.after_frame(*ImGui::GetCurrentContext());

            // The captures: a read-back that has finished on the GPU answers
            // its calls; one still copying is picked up by a later frame.
            captures_.after_frame(
                *renderer_,
                [this](uint64_t t, uint32_t w, uint32_t h, std::vector<uint8_t> rgba) {
                    if (t == caliper_host::AppSession::kCaptureTicket) session_->capture_ready(w, h, std::move(rgba));
                    else if (t == caliper_host::BlueprintUiDriver::kShotTicket) { if (blueprint_ui_) blueprint_ui_->write_shot(w, h, rgba); }
                    else api_.reply_capture(t, w, h, std::move(rgba));
                },
                [this](uint64_t t, int status, const std::string& why) { capture_error(t, status, why); });

            // Deferred Home and Detach of the live page, for the same
            // reason as the instrument teardown below: the views' textures and
            // imports are released only after the frame that drew them has
            // been rendered.
            if (pending_live_home_) {
                pending_live_home_ = false;
                leave_live_page();
            }
            if (pending_detach_) {
                pending_detach_ = false;
                detach_live();
            }
            // The blueprint page's textures go after the frame that drew them too.
            if (pending_blueprint_home_) {
                pending_blueprint_home_ = false;
                leave_blueprint_page();
            }

            // Deferred instrument teardown — runs ONLY after this frame's draw
            // list has been rendered, so no just-released bridge texture is
            // still referenced by the Metal pass (leave_instrument_page gives
            // the order).
            if (pending_home_ >= 0) {
                const int idx = pending_home_;
                pending_home_ = -1;
                leave_instrument_page(idx);
            }
            log_frame();
        }
    }

#if defined(__APPLE__) && CALIPER_WITH_BUILDER
    // Only the input of an installed replay identifies what this draw used.
    // The worker and the catalog can already contain a different evaluation.
    std::string pen_frame(int width, int height, std::int64_t submit_ns) {
        using nlohmann::json;
        const auto scale = ImGui::GetIO().DisplayFramebufferScale;
        json row = {{"phase", frame_times_.phase}, {"image", frame_times_.image}, {"size", {width, height}},
                    {"scale", {scale.x, scale.y}}, {"input_ns", frame_times_.input_ns}, {"submit_ns", submit_ns},
                    {"cpu_us", frame_times_.cpu_us}, {"events", json::array()}, {"panels", json::object()}};
        for (const ImGuiInputEvent& event : ImGui::GetCurrentContext()->InputEventsTrail) {
            if (event.Type == ImGuiInputEventType_MousePos)
                row["events"].push_back({"move", event.MousePos.PosX, event.MousePos.PosY});
            if (event.Type == ImGuiInputEventType_MouseButton)
                row["events"].push_back({"button", event.MouseButton.Button, event.MouseButton.Down});
        }
        const auto run = session_->run_control()->state();
        row["run_state"] = run.state;
        row["run_step"] = run.step ? json(*run.step) : json();
        if (auto* session = session_->session()) {
            const auto cursor = session->history().cursor();
            row["cursor_live"] = cursor.live;
            row["cursor_step"] = cursor.step;
        }
        const auto* runtime = page_ == AppPage::Blueprint ? blueprint_page_->stroke_runtime() : nullptr;
        const auto* pen = runtime ? runtime->stroke_controller() : nullptr;
        if (!pen) return row.dump();
        row["revision"] = pen->revision();
        row["gesture"] = pen->gesture();
        row["raw"] = pen->pixels();
        const auto waiting = pen->waiting_revision();
        row["waiting"] = waiting ? json(*waiting) : json();
        row["submitted"] = pen->submitted();
        row["displayed"] = pen->displayed_id();
        row["active"] = nullptr;
        if (const auto* command = pen->active_command()) {
            auto& active = row["active"];
            active = {{"id", command->evaluation_id}, {"revision", pen->active_revision()}};
            if (const auto it = command->args.find("expand"); it != command->args.end() && it->contains("occlude"))
                active["square"] = it->at("occlude").value("size", 0);
            const auto values = command->buffers.find("values");
            if (values != command->buffers.end() && values->second && !values->second->empty() &&
                values->second->size() % sizeof(float) == 0) {
                std::vector<float> input(values->second->size() / sizeof(float));
                std::memcpy(input.data(), values->second->data(), values->second->size());
                active["input"] = input;
            }
        }
        const auto path = (pen_dir_ / "pen.f32").string();
        for (const auto& entry : pen->bindings.programs) {
            const auto& id = entry.first;
            const auto* input = runtime->stroke_frame(id);
            if (!input) continue;
            auto& panel = row["panels"][id];
            panel = {{"canvases", json::object()}, {"states", json::object()}, {"slots", json::object()}};
            float rect[4];
            if (blueprint_page_->panel_rect(id, rect)) panel["rect"] = {rect[0], rect[1], rect[2], rect[3]};
            if (const auto out = runtime->ui_panel_output(id))
                for (const auto& widget : out->widgets)
                    if (widget.kind == "canvas") panel["canvases"][widget.label] = widget.rect;
            for (const auto* key : {"selected_layer", "selected_channel", "act_mode", "sort_mode",
                                    "colormap", "target_class", "square_size"})
                if (input->states.contains(key)) panel["states"][key] = input->states.at(key);
            for (const auto& source : input->bound_sources) {
                if (source.slot.rfind("eval_", 0) != 0 || source.state != caliper::SourceState::ready ||
                    source.evaluation_id.empty()) continue;
                auto& slot = panel["slots"][source.slot];
                slot = {{"id", source.evaluation_id}, {"step", source.step ? json(*source.step) : json()}};
                const auto found = input->raw_sources.find(source.slot);
                if (found == input->raw_sources.end()) continue;
                const auto& raw = found->second;
                if (raw.dtype != caliper_ui::UiRawDType::f32 || !raw.data || !raw.byte_len) continue;
                slot["shape"] = raw.shape;
                slot["count"] = raw.byte_len / sizeof(float);
                if (auto offset = frame_log_.sample(path, source.slot, raw.data, raw.byte_len)) slot["offset"] = *offset;
            }
        }
        return row.dump();
    }
#endif

    // CALIPER_FRAME_LOG: the columns of each frame's line (kFrameLogHeader), after the frame is
    // rendered. Times are milliseconds of the monotonic clock; frame_ms is the time since the
    // last frame began, work_ms the time this frame took after its start, wait_ms the live page's
    // wait for its 60 Hz tick (wait names it), poll_ms the time in glfwPollEvents, drawable_ms the
    // renderer's wait for the window's drawable and drawable 0 a frame that got none. moves,
    // buttons, wheel and other count the input events that ImGui handled in this frame, and popup
    // is 1 while a popup is open, which takes the press that would start a drag elsewhere. The
    // panel columns describe the blueprint page's scene panel that holds a drag, else the one under
    // the pointer: whether it holds a drag, whether a pick waits for its readback, its scene
    // view's frame count, whether it redrew since the last line, its programs' frame count, the
    // newest step of the resources they drew, whether its last frame drew the camera it has now,
    // and that camera. The last column gives the scene height in window points.
    // "-" stands for a value that does not apply.
    static constexpr const char* kFrameLogHeader =
        "frame\tt_ms\tframe_ms\twork_ms\twait_ms\twait\tpoll_ms\tdrawable_ms\tdrawable\tpage\tfocused\toccluded\t"
        "moves\tbuttons\twheel\tother\tmouse_x\tmouse_y\tmouse_down\tpopup\tpanel\tpanel_down\tpick_pending\t"
        "scene_frames\tredrew\tprogram_frames\tstep\tdrawn_is_now\tcamera\tsources\tscene_height";

    void log_frame() {
        if (!frame_log_.on()) return;
        // Unattended training can outlast the frame log. For a pen script,
        // count every draw but spend the log's rows only on labeled frames.
        ++frame_no_;
        if (!pen_dir_.empty() && frame_times_.phase.empty()) {
            last_frame_top_ = frame_times_.top;
            return;
        }
        const double end = frame_log_.now_ms();
        const caliper_host::HostRenderer::FrameWaits w = renderer_->frame_waits();
        int moves = 0, buttons = 0, wheel = 0, other = 0;
        for (const ImGuiInputEvent& e : ImGui::GetCurrentContext()->InputEventsTrail) {
            if (e.Type == ImGuiInputEventType_MousePos) ++moves;
            else if (e.Type == ImGuiInputEventType_MouseButton) ++buttons;
            else if (e.Type == ImGuiInputEventType_MouseWheel) ++wheel;
            else ++other;
        }
        const ImGuiIO& io = ImGui::GetIO();
        const unsigned down = (io.MouseDown[0] ? 1u : 0u) | (io.MouseDown[1] ? 2u : 0u) | (io.MouseDown[2] ? 4u : 0u);
        const char* page = page_ == AppPage::Landing    ? "landing"
                           : page_ == AppPage::Instrument ? "instrument"
                           : page_ == AppPage::Live       ? "live"
                                                          : "blueprint";
        char head[512];
        std::snprintf(head, sizeof head,
                      "%llu\t%.3f\t%.3f\t%.3f\t%.3f\t%s\t%.3f\t%.3f\t%d\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%.1f\t%.1f\t%u\t%d",
                      frame_no_, frame_times_.top,
                      last_frame_top_ < 0 ? 0.0 : frame_times_.top - last_frame_top_, end - frame_times_.top,
                      frame_times_.wait_ms, frame_times_.wait, frame_times_.poll_ms, w.drawable_ms,
                      w.drawable ? 1 : 0, page, glfwGetWindowAttrib(window_, GLFW_FOCUSED), w.occluded, moves, buttons,
                      wheel, other, ImGui::IsMousePosValid() ? io.MousePos.x : -1.0f,
                      ImGui::IsMousePosValid() ? io.MousePos.y : -1.0f, down,
                      ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId) ? 1 : 0);
        last_frame_top_ = frame_times_.top;
        std::string line = head;
        caliper_host::BlueprintPage::ScenePanelProbe p;
        const std::string panel =
            page_ == AppPage::Blueprint ? blueprint_page_->scene_panel_at(io.MousePos.x, io.MousePos.y) : std::string();
        if (!panel.empty() && blueprint_page_->scene_probe(panel, &p)) {
            const std::string now = p.camera.substr(0, p.camera.find(" target_px"));
            const bool redrew = panel == log_panel_ && p.scene_frames != log_scene_frames_;
            line += "\t" + panel + "\t" + (p.down ? "1" : "0") + "\t" + (p.pick_pending ? "1" : "0") + "\t" +
                    std::to_string(p.scene_frames) + "\t" + (panel == log_panel_ ? (redrew ? "1" : "0") : "-") +
                    "\t" + std::to_string(p.program_frames) + "\t" + std::to_string(p.step) + "\t" +
                    (p.drawn == now ? "1" : "0") + "\t" + p.drawn;
            log_panel_ = panel;
            log_scene_frames_ = p.scene_frames;
        } else {
            line += "\t-\t-\t-\t-\t-\t-\t-\t-\t-";
            log_panel_.clear();
        }
        line += "\t" + (page_ == AppPage::Blueprint ? blueprint_page_->source_frame_json() : "{}");
        line += '\t';
        line += p.rect[3] > 0.0f ? std::to_string(p.rect[3]) : "-";
        if (!pen_dir_.empty()) line += "\t" + frame_times_.pen;
        frame_log_.line(line, !frame_times_.pen.empty());
    }

    // --url: the stream to attach to once the app has started.
    void attach_at_start(const std::string& link) {
        caliper_host::StderrLine() << "[live] attaching to " << link.substr(0, link.find('?'));
        attach_stream(link);
    }

    // Caliper API (--api): listens until cleanup(). A failure to start is
    // said on stderr and in Activity, and the app runs without it.
    void start_api(const caliper_host::CommandLine& cl) {
        std::string why;
        // The command endpoints serve the builder session's command layer; a
        // command opens the default workspace on first use. Set before the
        // server listens, so that no request finds it without one.
        api_.set_command_gateway(session_->command_gateway());
        // A capture reads the window's frame back where the renderer can
        // (Metal); elsewhere it is answered 501 with the reason.
        const std::string capture_unavailable =
            renderer_->window_capture_supported()
                ? std::string()
                : caliper_host::WindowCaptures::unsupported(renderer_->name());
        if (!api_.start(cl, capture_unavailable, caliper::app_data_location(), std::cout, &why)) {
            caliper_host::StderrLine() << "[api] not started: " << why;
            landing_.log("api not started", why);
            api_.set_command_gateway(nullptr);
            return;
        }
        landing_.log("api", api_.url());
    }

    // The builder session (host/builder/app_session.h) for the workspace of
    // the command line. It opens nothing yet.
    void start_session(const caliper_host::CommandLine& cl) {
        cl_ = cl;
        save_prompt_.set_log([this](const std::string& e, const std::string& o, const std::string& d) { landing_.log(e, o, d); });
        std::string refused;   // a command script, which only a hidden app runs
        caliper_host::AppSession::Options so = caliper_host::app_session_options(cl, hidden_, &refused);
        so.workspace = workspace_dir_;
        if (!refused.empty()) {
            caliper_host::StderrLine() << "[session] " << refused;
            landing_.log("command script refused", caliper_env::kCommandScript, "needs --hidden");
        }
        // Every page's status bar shows the API's address while it runs.
        set_host_status_note([this] {
            std::string note = api_.running() ? "api " + api_address() : std::string();
            if (page_ == AppPage::Instrument && !agent_blueprint_note_.empty())
                note += (note.empty() ? "" : "  \xc2\xb7  ") + ("instrument " + agent_blueprint_note_ + " open");
            return note;
        });
#if !CALIPER_WITH_BUILDER
        set_host_status_flag([this] {
            return page_ == AppPage::Landing ? desktop_settings_.note() : std::string();
        });
#endif
        jobs_tray_.set_next_strip([this] { approvals_->draw_strip(); });
#if CALIPER_WITH_BUILDER
        // The library's and the workspace's pieces that the programs pin. The
        // host checks the hash against the pin itself, thus the lookup takes
        // the pinned version as its source holds it.
        program_host_.set_pieces([this](const caliper_builder::blueprint::PieceRef& ref)
                                     -> std::optional<caliper_builder::blueprint::Piece> {
            const caliper_builder::FoundPiece f =
                caliper_builder::find_piece(caliper_builder::PieceLibrary::builtin(), session_->workspace(), caliper_builder::blueprint::Blueprint{},
                                            ref.from, ref.name, ref.version);
            if (f.error) return std::nullopt;
            return f.piece;
        });
        // The scene panels' programs draw workspace pieces too.
        caliper_host::set_program_workspace([this] { return session_->workspace(); });

        // The widget agent's settings (host/builder/agent_settings.h): a popup
        // from ⌘K's Setup and the landing's ⌘, Agent, kept in widget-agent.json
        // in the app-data folder. A hidden app's key store is an in-memory one.
        {
            const caliper_host::AppWidgetEnv widget_env = caliper_host::app_widget_env(hidden_, std::string());
            caliper_host::AgentSettings::Options ao;
            ao.desktop_settings = &desktop_settings_;
            ao.settings_path = caliper::app_data_path("widget-agent.json");
            ao.cache_dir = caliper::app_data_dir();
            ao.python = widget_env.python;
            ao.source = widget_env.source;
            ao.keys = caliper_host::app_key_store(hidden_);
            ao.live_attached = [this] { return live_.attached(); };
            ao.log = [this](const std::string& e, const std::string& o, const std::string& d) { landing_.log(e, o, d); };
            // First-run local-only Ollama detection: on normal runs probe the
            // default loopback address; in --hidden test mode probe only when
            // CALIPER_TEST_OLLAMA_URL names a local test server.
            if (!hidden_) {
                ao.ollama_detect_url = "http://localhost:11434/v1";
            } else if (const char* u = std::getenv(caliper_env::kTestOllamaUrl); u && *u) {
                ao.ollama_detect_url = u;
            }
            const std::string bundled_installer =
                caliper_host::find_bundled_installer(caliper::bundle_resources_dir());
            const char* env_demo_catalog = std::getenv(caliper_env::kDemoCatalog);
            if (!bundled_installer.empty() || !caliper::managed_python_executable().empty() ||
                (env_demo_catalog && *env_demo_catalog)) {
                ao.setup_runtime_dir = caliper::managed_runtime_dir();
                ao.installer_script = bundled_installer;
                ao.first_launch_path = caliper::app_data_path("first-launch.json");
                if (env_demo_catalog && *env_demo_catalog) {
                    ao.demo_catalog_path = env_demo_catalog;
                }
            }
            agent_settings_.start(std::move(ao));
            // Its Permissions section: the modes of the side chat's agent and
            // of mcp clients, and the saved rules, through the session as the
            // person's own UI (design/command-layer.md, Agent permissions).
            namespace cb = caliper_builder;
            caliper_host::AgentPermissionHooks ph;
            auto who_of = [](const std::string& who) {
                return who == "mcp" ? cb::AgentPrincipal::mcp : cb::AgentPrincipal::chat;
            };
            ph.mode = [this, who_of](const std::string& who) -> std::string {
                cb::Session* s = session_->session();
                if (!s) return "ask";
                return cb::agent_mode_name(s->agent_mode(who_of(who)));
            };
            ph.set_mode = [this, who_of](const std::string& who, const std::string& mode) {
                cb::Session* s = session_->session();
                const auto m = cb::agent_mode_from_name(mode);
                if (!s || !m) return;
                const cb::Error e = s->set_agent_mode(who_of(who), *m);
                landing_.log(e ? "mode not set" : (who == "mcp" ? "mcp mode" : "side chat mode"), cb::agent_mode_label(*m),
                             e ? e.code : "");
            };
            ph.rules = [this]() {
                std::vector<std::pair<std::string, std::string>> out;
                if (cb::Session* s = session_->session())
                    for (const cb::AgentRule& r : s->saved_agent_rules()) out.push_back({r.agent, r.command});
                return out;
            };
            ph.note = [this]() -> std::string {
                cb::Session* s = session_->session();
                return s ? caliper_host::permission_save_note(*s) : std::string();
            };
            ph.revoke = [this](const std::string& agent, const std::string& command) {
                if (cb::Session* s = session_->session(); s && s->revoke_agent_rule({agent, command}))
                    landing_.log("rule revoked", command, agent);
            };
            agent_settings_.set_permissions(std::move(ph));
            // Every page's status bar says so while Allow all is on, saved
            // and set only in the settings and the side chat's mode menu.
            set_host_status_flag([this]() -> std::string {
                cb::Session* s = session_->session();
                return s ? caliper_host::allow_all_status(*s) : std::string();
            });
        }
#endif
        // A workspace chosen with --workspace (or CALIPER_WORKSPACE) goes on
        // the recent projects as it opens; a reopened project opens at once.
        if (launch_.reopen && launch_.demo.empty()) so.chosen = true;
        if (so.chosen) remember_project(workspace_dir_);
        configure_workspace_session(std::move(so));
#if CALIPER_WITH_BUILDER
        builtin_demos_ = caliper_host::discover_builtin_demos(caliper::shipped_examples_dir());
        if (!builtin_demos_.empty()) refresh_demo_python_state();
#endif
        reopen_at_launch();
    }

    // The workspace at launch (launch_choice, recent_projects.h): the last
    // workspace, a project or a demo, reopens, as JetBrains reopens the last
    // project on startup; a workspace that the command line names, a live link
    // to attach (--url) and CALIPER_AUTOLAUNCH keep the start screen, as before.
    void choose_launch_workspace(const caliper_host::CommandLine& cl) {
        recent_projects_ = caliper_host::RecentProjects(caliper::app_data_path("recent-projects.json"));
        if (std::string why; !recent_projects_.load(&why)) landing_.log("recent projects not read", "recent-projects.json", why);
        const caliper_host::AppSession::Options options = caliper_host::app_session_options(cl);
        const char* autolaunch = std::getenv(caliper_env::kAutolaunch);
        const bool named = options.chosen || cl.command != caliper_host::CommandLine::Command::Run || !cl.url.empty() ||
                           (autolaunch && *autolaunch);
        if (named) {
            workspace_dir_ = caliper_host::landing_workspace(cl);
            return;
        }
        launch_ = caliper_host::launch_choice(false, {}, options.workspace, recent_projects_.projects(),
                                              caliper_host::last_demo(caliper::demo_workspaces_root()),
                                              caliper::demo_workspaces_root());
        workspace_dir_ = launch_.workspace;
    }

    // After the session started: the reopened workspace shows, a demo's
    // without starting a run (a run starts only with the person's Launch);
    // a newest project whose folder is gone leaves the start screen with its
    // row selected and NOT FOUND, and says so in the Event Log.
    void reopen_at_launch() {
        if (!launch_.missing.empty()) {
            landing_.select_project(launch_.missing);
            landing_.log("project not opened", home_relative(launch_.missing), "the folder is not there");
        }
        if (!launch_.reopen) return;
#if CALIPER_WITH_BUILDER
        if (!launch_.demo.empty()) {
            pending_demo_launch_id_ = launch_.demo;
            demo_without_run_ = true;
            return;
        }
#endif
        show_project_workspace();
    }

    // Wires session_, runner_, blueprint_page_, approvals_, and chat_ for `so`.
    void configure_workspace_session(caliper_host::AppSession::Options so) {
        caliper_host::AppSession::Hooks h = caliper_host::app_session_hooks();
        h.stop_instrument = [this](const std::string& id) { return loader_->stop_process(id); };
        h.instruments_json = [this] { return listed_instruments_json(); };
        h.launch = [this](const std::string& id, const caliper_api::CommandSource& source) { return launch_by_id(id, source); };
        if (!renderer_->window_capture_supported())
            h.capture_unavailable = caliper_host::WindowCaptures::unsupported(renderer_->name());
        h.request_capture = [this] { captures_.add(caliper_host::AppSession::kCaptureTicket); };
        h.log = [this](const std::string& e, const std::string& o, const std::string& d) { landing_.log(e, o, d); };
        h.log_own = [this](const std::string& e, const std::string& o, const std::string& d) { landing_.log_own(e, o, d); };
        session_->start(std::move(so), std::move(h));
        blueprint_page_->set_hidden(hidden_);
        // The attached script's run (design/instruments.md, Run Control in
        // App): run.state and the run commands act through the attachment,
        // and the blueprint page's scene panels draw its live scenes.
        session_->set_run_link(&run_link_);
#if CALIPER_WITH_BUILDER
        // The hosts of GPU programs: the programs run in the attached script,
        // and the blueprint runtime's scene panels draw the pieces.
        session_->set_program_host(&program_host_);
        blueprint_page_->set_script_statuses([this] { return program_host_.status(); });
        session_->set_draw_host(caliper_host::app_draw_status_host());
        // The model runner of Hosted Runs (design/hosted-runs.md): its runs
        // live in the workspace's runs folder, and run.list, run.start,
        // run.fork, run.stop and run.logs act through it.
        {
            caliper_runner::ModelRunner::Options ro;
            std::error_code ec;
            ro.workspace = std::filesystem::weakly_canonical(std::filesystem::path(session_->workspace()), ec).string();
            if (ec || ro.workspace.empty()) ro.workspace = session_->workspace();
            if (active_demo_ && !active_demo_->demo_dir.empty()) {
                ro.python = active_demo_->python;
                ro.python_source = "demo";
                ro.environment = active_demo_->environment;
                // The first run can download model weights before it publishes its link.
                ro.start_limit_s = 1800.0;
            }
            runner_ = std::make_unique<caliper_runner::ModelRunner>(ro);
            runner_->set_app_control(session_->run_control());
            session_->set_model_runner(runner_.get());
        }
#endif
        blueprint_page_->set_live_core([this] { return live_.core(); });
        // panel.render draws on an offscreen canvas that shares this
        // window's font atlas, made on the first call between two frames.
        session_->set_panel_renderer(caliper_host::BlueprintPage::make_panel_renderer([this] { return session_->session(); }));
        // The approval cards: a strip above the jobs tray on every page, and
        // a mark on the blueprint page's panel that a waiting edit changes. A
        // test decides through CALIPER_TEST_APPROVALS, read only when hidden.
        caliper_host::ApprovalTray::Hooks ah;
        ah.log = [this](const std::string& e, const std::string& o, const std::string& d) { landing_.log(e, o, d); };
        if (const char* d = std::getenv(caliper_env::kTestApprovals); d && hidden_) ah.decisions = d;
        approvals_->start(std::move(ah));
        blueprint_page_->set_panel_overlay([this](const std::string& id, const std::string& title, float x, float y, float w,
                                            float h, float strip) { approvals_->mark_panel(id, title, x, y, w, h, strip); });
        // The side chat (host/builder/chat_pane.h) on the blueprint page and the
        // live page. Its agent's caliper-mcp needs Caliper API: when the app
        // runs without --api, the chat starts it at its first message, on a
        // free loopback port with a new token and the API file.
        caliper_host::ChatPane::Options co;
        co.settings_path = caliper::app_data_path("side-chat.json");
        co.exe_dir = caliper::executable_dir();
#if CALIPER_WITH_BUILDER
        const caliper_host::AppWidgetEnv widget_env = caliper_host::app_widget_env(hidden_, std::string());
        co.python = widget_env.python;
        co.source = widget_env.source;
        co.cache_dir = widget_env.cache_dir;
#endif
        caliper_host::ChatPane::Hooks chh;
        // One of the two cases where the API starts without --api: the side
        // chat starts it for its agent's caliper-mcp, on 127.0.0.1 at a free
        // port (the server binds loopback only, and no setting chooses
        // another address), and stops it when the chat's agent ends, unless
        // Open in browser uses it too (api_for()).
        chh.start_api = [this](std::string* why, std::string* started) -> std::string {
            if (!api_for(ApiUser::chat, started)) {
                *why = "see Activity";
                return {};
            }
            // The agent's own API file, with a token of the origin agent for
            // this session: never the person's token, nor the API file's.
            return api_.issue_agent_file(why, "chat");
        };
        chh.set_chat_turn = [this](const std::string& file, bool open) { return api_.set_chat_turn(file, open); };
        chh.end_api_file = [this](const std::string& file) { api_.revoke_agent_file(file); };
        chh.agent_ended = [this] {
            api_for_chat_ = false;
            if (!api_started_here_ || api_for_browser_ || !api_.running()) return;
            const std::string address = api_address();
            api_.stop();
            api_started_here_ = false;
            landing_.log("api stopped", address, "the side chat's agent ended");
            caliper_host::StderrLine() << "[chat] " << caliper_names::kProductHttpApiTitle << " stopped on " << address
                      << ": the side chat's agent ended";
        };
        chh.show_approval = [this](const std::string& id) { approvals_->point_to(id); };
        // The header's GPU note: a live run is attached.
        chh.live_attached = [this] { return live_.attached(); };
#if CALIPER_WITH_BUILDER
        // First-run local Ollama offer (or the chosen Ollama preset) for the side chat.
        chh.ollama_offer = [this]() -> std::optional<caliper_host::ChatPane::OllamaOffer> {
            if (agent_settings_.has_ollama_offer()) {
                const auto& o = agent_settings_.ollama_offer();
                if (!o.model.empty()) return caliper_host::ChatPane::OllamaOffer{o.base_url, o.model};
            } else if (agent_settings_.data().preset == "ollama") {
                const auto c = agent_settings_.choice();
                if (!c.model.empty() && caliper_host::agent_base_url_valid(c.base_url))
                    return caliper_host::ChatPane::OllamaOffer{c.base_url, c.model};
            }
            return std::nullopt;
        };
        chh.use_ollama = [this] {
            if (agent_settings_.has_ollama_offer()) agent_settings_.accept_ollama_offer();
        };
#endif
        chh.log = [this](const std::string& e, const std::string& o, const std::string& d) { landing_.log(e, o, d); };
        chat_->start(std::move(co), std::move(chh));
        blueprint_page_->set_chat(chat_.get());
        // Open in browser on the blueprint page, and the names of a live view's
        // dims for the builder's Properties.
        blueprint_page_->set_open_in_browser([this](const std::string& instrument) { return open_in_browser(instrument); });
        blueprint_page_->set_dim_names([this](const std::string& id) { return providers_.dim_names(id); });
        // ⌘K's sidecar gets an API file of its own, with an agent token.
        caliper_host::BlueprintPage::ApiFiles af;
        af.issue = [this]() -> std::string {
            std::string why;
            return api_.running() ? api_.issue_agent_file(&why, "widget") : std::string();
        };
        af.revoke = [this](const std::string& file) { api_.revoke_agent_file(file); };
        blueprint_page_->set_api_files(std::move(af));
#if CALIPER_WITH_BUILDER
        blueprint_page_->set_save_copy([this](const std::string& id, std::function<void()> save) { return save_prompt_.offer_save(*session_, id, std::move(save)); });
        blueprint_page_->set_agent_settings(&agent_settings_);
        // New Instrument, and the project's name on its page while no
        // instrument is open.
        blueprint_page_->set_new_instrument([this] { request_new_instrument(); });
#endif
        blueprint_page_->set_project_name(project_name());
        if (api_.running()) api_.set_command_gateway(session_->command_gateway());
    }

    // Who uses a Caliper API that the app started without --api: the side
    // chat's agent, or Open in browser.
    enum class ApiUser { chat, browser };

    // Starts the API for `user` when it does not run, on a free port of
    // 127.0.0.1 with new tokens and the API file, as --api does, and says so
    // in Activity and on standard error; `started` gets its address then.
    // An API the app started is the users' (api_for_chat_, api_for_browser_);
    // one started with --api is left alone. False when it does not run.
    bool api_for(ApiUser user, std::string* started) {
        if (!start_api_here(user, started)) return false;
        if (api_started_here_) (user == ApiUser::chat ? api_for_chat_ : api_for_browser_) = true;
        return true;
    }

    // api_for() without taking the API: it starts it when it does not run,
    // and the caller takes it once it knows it keeps it.
    bool start_api_here(ApiUser user, std::string* started) {
        if (!api_.running()) {
            caliper_host::CommandLine c = cl_;
            c.api_port = 0;
            start_api(c);
            if (api_.running()) {
                api_started_here_ = true;
                *started = api_address();
                const bool chat = user == ApiUser::chat;
                landing_.log("api started", *started, chat ? "for the side chat" : "for the browser");
                caliper_host::StderrLine() << (chat ? "[chat] " : "[browser] ") << caliper_names::kProductHttpApiTitle << " started on "
                          << *started << (chat ? " for the side chat" : " for the browser");
            }
        }
        return api_.running();
    }

    // Open in browser on the blueprint page: the saved instrument `instrument`
    // (its workspace id) in the person's default browser, at the blueprint page of
    // Caliper API with a single-use launch code, which the page exchanges for
    // the browser session (api_server.h, THE BROWSER SESSION). Without --api the API starts for
    // it as for the side chat, and stays until the app quits, since a page
    // open in a browser keeps reading. A hidden app opens no browser: it
    // writes the link to the file CALIPER_TEST_OPEN_URL names, and without
    // that refuses. Whatever can refuse the link is asked before the API
    // starts, and an API that this request alone started stops again when
    // no link is handed over. "" when the link went out, or why not. The
    // token is never written to Activity or standard error.
    std::string open_in_browser(const std::string& instrument) {
        const char* hook = hidden_ ? std::getenv(caliper_env::kTestOpenUrl) : nullptr;
        if (hidden_ && (!hook || !*hook)) {
            caliper_host::StderrLine() << "[browser] not opened: the app runs hidden, and " << caliper_env::kTestOpenUrl
                      << " names no file for the link";
            landing_.log("browser refused", instrument, "the app runs hidden");
            return "the app runs hidden";
        }
        std::string started, why;
        if (!caliper_host::AppApi::viewer_link_possible(instrument, &why)) {
            landing_.log("browser refused", instrument, why);
            return why;
        }
        const bool was_running = api_.running();
        if (!start_api_here(ApiUser::browser, &started))
            return std::string(caliper_names::kProductHttpApiTitle) + " did not start; see Activity";
        const auto refuse = [&](const std::string& reason) {
            landing_.log("browser refused", instrument, reason);
            // A launch code that no link carried out dies at once.
            api_.end_browser_session("no link was handed over");
            if (!was_running && api_started_here_ && !api_for_chat_ && !api_for_browser_ && api_.running()) {
                const std::string address = api_address();
                api_.stop();
                api_started_here_ = false;
                landing_.log("api stopped", address, "no link was handed over");
                caliper_host::StderrLine() << "[browser] " << caliper_names::kProductHttpApiTitle << " stopped on " << address
                          << ": no link was handed over";
            }
            return reason;
        };
        // A new link ends the browser session that an earlier link opened.
        const std::string url = api_.browser_link(instrument, &why);
        if (url.empty()) return refuse(why);
        if (hook) {
            std::ofstream out(hook, std::ios::app);
            if (out) out << url << "\n";
            out.close();
            if (!out) return refuse("the test hook's file cannot be written");
            caliper_host::StderrLine() << "[browser] the link of " << instrument << " on " << api_address() << " went to "
                      << caliper_env::kTestOpenUrl;
        } else if (!caliper_host::open_in_default_browser(url, &why)) {
            return refuse(why);
        } else {
            caliper_host::StderrLine() << "[browser] opened " << instrument << " on " << api_address();
        }
        // A link is out: the API is the browser's too, until the app quits.
        if (api_started_here_) api_for_browser_ = true;
        landing_.log("browser", instrument, api_address() + (hook ? " (test hook)" : ""));
        return {};
    }

    // The page comes back from the browser to the app: the browser session
    // ends, and its tokens are refused at once on every endpoint.
    // An unused link's launch code ends too. The app has no control for it
    // yet; the hidden app's test driver (`browser back`) calls it.
    void take_back_from_browser() {
        const bool open = api_.browser_session_open();
        api_.end_browser_session("the page came back to the app");
        if (!open) return;
        landing_.log("browser", "session ended", "the page came back to the app");
        std::cerr << "[browser] the browser session ended: the page came back to the app" << std::endl;
    }

    void cleanup() {
        // The side chat's agent first, while the API it calls still answers.
        // Then the API: calls still waiting for a frame get 503. Then the
        // builder session: its worker, its journal and its database close
        // here, before the host's own stores.
        chat_->shutdown();
#if CALIPER_WITH_BUILDER
        for (auto& [_, probe] : demo_feature_probes_) probe.shutdown();
        agent_settings_.shutdown();
#endif
        api_.stop();
        api_.set_command_gateway(nullptr);
        session_->set_panel_renderer(nullptr);
        providers_.close(*session_);   // before the session and the host's stores
#if CALIPER_WITH_BUILDER
        close_runner();   // every managed run's process ends here, by its process id
#endif
        approvals_->close();
        if (live_.core()) caliper_live_set_event_tap(live_.core(), {});
        session_->set_run_link(nullptr);   // before the attachment goes
#if CALIPER_WITH_BUILDER
        session_->set_program_host(nullptr);
        session_->set_draw_host(nullptr);
#endif
        session_->close();
        // Workers FIRST: a job may hold a pointer into instrument state, so
        // every worker must be joined before close_all() destroys that state
        // (the 139-at-exit was a worker touching a freed instrument
        // mid-teardown). Stores are still open here, so a finishing worker's
        // last metrics writes land safely.
        caliper_host::host_job_system().cancel_all_and_join();
        loader_->close_all();
        caliper_host::set_dock_hint_sink(nullptr, nullptr);
        // An attached session's views go while the bridge still has the
        // renderer; the loop ended after rendering the last frame that drew
        // them. Quitting while attached, on any page, is a detach.
        live_.detach();
        note_live_events();   // "detached"
        // Instruments are torn down first (they may release bridge textures
        // while the renderer is still live); THEN drop the renderer from the
        // bridge before renderer teardown, so no bridge thunk touches a
        // destroyed renderer.
        caliper_host::services_set_renderer(nullptr);
        // Close the DuckDB stores NOW — leaving them to static destructors
        // races DuckDB's globals and aborts in malloc at exit.
        caliper_host::services_shutdown();
        caliper_host::mouse_latency_stop();
        renderer_->shutdown();
        // The blueprint page's textures were the renderer's to destroy; their
        // records go while the UI context still exists.
        blueprint_page_->shutdown();
        caliper_host::core_destroy_ui_context();
        if (window_) glfwDestroyWindow(window_);
        glfwTerminate();
    }

private:
#ifdef __APPLE__
    bool desktop_menu_enabled(caliper_host::DesktopMenu::Action action) {
        using Action = caliper_host::DesktopMenu::Action;
        if (glfwWindowShouldClose(window_)) return false;
        const auto zoom = desktop_settings_.zoom();
        if (action == Action::zoom_in) return zoom.half_steps < zoom.maximum;
        if (action == Action::zoom_out) return zoom.half_steps > zoom.minimum;
        if (action == Action::zoom_reset) return zoom.half_steps != zoom.default_steps;
        if (save_prompt_.waiting()) return false;

        const bool home = page_ == AppPage::Landing;
        const auto* text = ImGui::GetInputTextState(ImGui::GetActiveID());
        const bool history = action == Action::undo || action == Action::redo;
        if (popup_open_prev_) {
            if (!history || !text) return false;
            // Only the frontmost modal's active field can receive a menu chord.
            const ImGuiContext& ui = *ImGui::GetCurrentContext();
            ImGuiWindow* modal = ImGui::GetTopMostPopupModal();
            if (!modal || ui.OpenPopupStack.back().Window != modal || !ui.ActiveIdWindow ||
                !ImGui::IsWindowChildOf(ui.ActiveIdWindow, modal, false, false))
                return false;
        }
        if (action == Action::close) return true;
        if (history && text)
            return !(text->Flags & (ImGuiInputTextFlags_ReadOnly | ImGuiInputTextFlags_NoUndoRedo));

#if CALIPER_WITH_BUILDER
        if (save_prompt_.instruments.active()) return false;
        if (action == Action::settings)
            return agent_settings_.is_open() || !agent_settings_open();
        if (agent_settings_open()) return false;
        if (page_ == AppPage::Blueprint) {
            if (action == Action::command) return true;
            if (action == Action::find) {
                const auto widget = blueprint_page_->widget_state();
                return widget == "idle" || widget == "applied";
            }
            if (action == Action::save) {
                auto* builder = blueprint_page_->builder();
                const auto widget = blueprint_page_->widget_state();
                return builder && builder->build_mode() && builder->open_blueprint() &&
                    (widget == "idle" || widget == "applied");
            }
            if (ImGui::GetIO().WantTextInput) return false;
            const int entry = blueprint_entry_.empty() ? -1 : loader_->find(blueprint_entry_);
            if (entry >= 0 && workspace_instrument_id(loader_->at(entry)).empty()) return false;
            if (action == Action::new_instrument) return true;
            if (history) {
                auto* builder = blueprint_page_->builder();
                const auto widget = blueprint_page_->widget_state();
                return builder && builder->open_blueprint() && (widget == "idle" || widget == "applied") &&
                    (action == Action::undo ? builder->can_undo() : builder->can_redo());
            }
        }
#endif
        return home && (action == Action::open_project || action == Action::attach_session ||
                        action == Action::find || action == Action::command || (action == Action::live_page && live_.attached()));
    }
#endif

    void scan_instruments() {
#if CALIPER_WITH_BUILDER
        refresh_external_demos();
#endif
        caliper_surface::configure(*loader_, *renderer_, [this] {
            return agent_settings_open() || save_prompt_.is_open();
        }, [this](const std::string& id) { session_->request_instrument_stop(id); });
#if CALIPER_WITH_BUILDER
        // A folder that waits in staging after a stopped update is resolved in a job. The UI thread only looks.
        if (!workspace_dir_.empty() && caliper_host::has_staged_removals(workspace_dir_, {}))
            caliper_host::host_job_system().submit(
                "demo removals",
                [](void* user, const CaliperJobControl*) {
                    std::unique_ptr<std::string> workspace(static_cast<std::string*>(user));
                    caliper_host::resolve_demo_removals(*workspace, {}, [](const std::string& event, const std::string& detail) {
                        std::cerr << "[demo] " << event << ": " << detail << std::endl;
                    });
                },
                new std::string(workspace_dir_));
#endif
        loader_->set_workspace(workspace_dir_);
        for (const std::string& dir : caliper_host::instrument_search_dirs(
                 instrument_dirs_, std::getenv(caliper_env::kInstrumentPath),
                 caliper::user_instruments_dir(), caliper::shipped_instruments_dir(), workspace_dir_))
            log_scan(dir, loader_->scan(dir));
#if CALIPER_WITH_BUILDER
        for (const auto& dir : caliper_host::installed_demo_instrument_dirs(external_demos_))
            log_scan(dir, loader_->scan(dir));
        for (int i = 0; i < loader_->count(); ++i)
            if (!demo_for_instrument(loader_->at(i)).empty()) loader_->at(i).manifest.tag = "Demo";
        save_prompt_.instruments.set_catalog(*loader_, active_demo_ ? &*active_demo_ : nullptr);
#endif
    }

    // A demo's own workspace (under demos/ in the app-data folder), which does
    // not enter the recent projects.
    static bool demo_workspace(const std::string& dir) {
        const std::filesystem::path root = std::filesystem::path(caliper::demo_workspaces_root()).lexically_normal();
        const std::filesystem::path rel = std::filesystem::path(dir).lexically_normal().lexically_relative(root);
        return !rel.empty() && *rel.begin() != ".." && *rel.begin() != ".";
    }

    // Puts the workspace's folder first on the recent projects, unless it is a
    // demo's own workspace.
    void remember_project(const std::string& dir) {
        recorded_project_ = dir;
        if (dir.empty() || demo_workspace(dir)) return;
        const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::system_clock::now().time_since_epoch()).count();
        queue_recent_update(dir, static_cast<int64_t>(now), false);
    }

    struct RecentUpdate {
        std::string folder;
        int64_t opened = 0;
        bool remove = false;
    };
    struct RecentUpdates {
        explicit RecentUpdates(const caliper_host::RecentProjects& value) : projects(value), worker([this] { run(); }) {}

        ~RecentUpdates() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stopping = true;
            }
            wake.notify_one();
            worker.join();
        }

        void run() {
            std::unique_lock<std::mutex> lock(mutex);
            for (;;) {
                wake.wait(lock, [this] { return stopping || (ready && !pending.empty()); });
                if (stopping) return;
                const RecentUpdate update = pending.front();
                lock.unlock();
                std::string why;
                bool busy = false;
                const bool ok = update.remove ? projects.remove(update.folder, &why, &busy)
                                              : projects.add(update.folder, update.opened, &why, &busy);
                lock.lock();
                if (busy) {
                    // The next frame can retry. On quit, a held lock must not
                    // delay shutdown or let later updates overtake this one.
                    ready = false;
                    continue;
                }
                pending.pop_front();
                completed.emplace_back(projects, ok ? std::string() : std::move(why));
            }
        }

        std::mutex mutex;
        std::condition_variable wake;
        caliper_host::RecentProjects projects;
        std::deque<RecentUpdate> pending;
        std::deque<std::pair<caliper_host::RecentProjects, std::string>> completed;
        bool ready = true;
        bool stopping = false;
        std::thread worker;
    };

    void queue_recent_update(const std::string& folder, int64_t opened, bool remove) {
        if (!recent_updates_) recent_updates_ = std::make_unique<RecentUpdates>(recent_projects_);
        {
            std::lock_guard<std::mutex> lock(recent_updates_->mutex);
            recent_updates_->pending.push_back({folder, opened, remove});
        }
        recent_updates_->wake.notify_one();
    }

    void poll_recent_updates() {
        if (!recent_updates_) return;
        std::deque<std::pair<caliper_host::RecentProjects, std::string>> done;
        bool retry = false;
        {
            std::lock_guard<std::mutex> lock(recent_updates_->mutex);
            done.swap(recent_updates_->completed);
            retry = !recent_updates_->ready && !glfwWindowShouldClose(window_);
            if (retry) recent_updates_->ready = true;
        }
        if (retry) recent_updates_->wake.notify_one();
        for (auto& result : done) {
            recent_projects_ = std::move(result.first);
            if (!result.second.empty()) landing_.log("recent projects not saved", "recent-projects.json", result.second);
        }
    }

    bool recent_updates_pending() const {
        if (!recent_updates_) return false;
        std::lock_guard<std::mutex> lock(recent_updates_->mutex);
        return recent_updates_->ready && !recent_updates_->pending.empty();
    }

    // Open Project, New Project and a recent row's Open: the folder becomes
    // the workspace after "Save changes to <name>?" has answered, as a demo
    // launch does, and its workspace shows. The open project shows its
    // workspace again (JetBrains brings the open project's window forward).
    void request_project(const std::string& folder, const char* from) {
        if (caliper_host::same_project(folder, workspace_dir_)) {
            show_open_workspace();
            return;
        }
        const std::string name = std::filesystem::path(folder).filename().string();
        save_prompt_.ask("open " + name, [this, folder, from = std::string(from)] {
            pending_project_ = folder;
            pending_project_from_ = from;
        });
    }

    // Opens `folder` as the workspace (VS Code: any folder opens), puts it on
    // the recent projects and shows its workspace; a folder that is gone is
    // said in the log, and the start screen stays.
    void open_project_now(const std::string& folder, const std::string& from) {
        std::error_code ec;
        if (!std::filesystem::is_directory(folder, ec)) {
            landing_.log("project not opened", home_relative(folder), "the folder is not there");
            return;
        }
        switch_workspace(folder, from);
        // The recent-list update can arrive after Home draws its first frame.
        landing_.select_project(workspace_dir_);
        remember_project(workspace_dir_);
        show_project_workspace();
    }

    // The open project's name: its demo's title for a demo's own workspace,
    // else its folder's name.
    std::string project_name() const {
#if CALIPER_WITH_BUILDER
        if (active_demo_ && demo_workspace(workspace_dir_)) return active_demo_->title;
#endif
        return std::filesystem::path(workspace_dir_).filename().string();
    }

    // Opening a project lands in its workspace, as JetBrains, VS Code and Xcode
    // open a project in its window: the instrument that its session had open,
    // as JetBrains reopens the editors that were open; else its first
    // instrument tab; a project with no instrument shows its workspace page
    // with New Instrument. Once the session is open: the save prompt waits for
    // it, and nothing is unsaved in a workspace that has just opened.
    void show_project_workspace() {
#if CALIPER_WITH_BUILDER
        session_->ensure_open();
        save_prompt_.ask("open " + project_name(), [this] { open_first_instrument(); }, {},
                         [this] { resume_project_instrument(); }, /*resume_workspace=*/true);
#else
        page_ = AppPage::Landing;
#endif
    }

    // The open project's workspace again, from the start screen: the open
    // instrument's page, else as show_project_workspace(). It never asks to
    // save (JetBrains brings an open project's window forward). While a long
    // command or another process holds the workspace, the session cannot say
    // what is open, and the page keeps its last complete frame, so the page
    // shows.
    void show_open_workspace() {
        session_->ensure_open();
        if (session_->session() &&
            (session_->worker_busy() || caliper_host::BlueprintPage::has_open_blueprint(*session_)))
            open_blueprint_page();
        else show_project_workspace();
    }

    // The session's instrument, unless an update removed or renamed it since:
    // then the first tab, with no notice.
    void resume_project_instrument() {
        std::string id;
        caliper_host::SavePrompt::state(*session_, &id);
        if (!id.empty() && workspace_blueprint_entry(id) < 0) open_first_instrument();
        else open_blueprint_page();
    }

    // The project's first instrument tab, or its workspace page with no
    // instrument when it has none.
    void open_first_instrument() {
        std::string first;
#if CALIPER_WITH_BUILDER
        first = save_prompt_.instruments.tabs.first_available();
#endif
        if (first.empty()) {
            open_blueprint_page();
            return;
        }
        pending_blueprint_open_ = first;
        pending_blueprint_source_ = {"ui"};
        pending_mnist_script_open_ = false;
    }

    // New Instrument on the workspace page (F3, the "+" at the end of the
    // instrument tabs, and the empty project's action): a new instrument in
    // build mode, after "Save changes to <name>?" when the open one has
    // unsaved changes.
    void request_new_instrument() {
        save_prompt_.ask("new instrument", [this] { new_blueprint({}); });
    }

    // Switches the active workspace cleanly between frames (never while an
    // instrument or blueprint frame is in flight): tears down the previous
    // session, runner, providers, and blueprint page in cleanup() order,
    // rescans instruments for the new workspace, and opens the new session.
    void switch_workspace(const std::string& new_workspace, const std::string& from) {
#if CALIPER_WITH_BUILDER
        save_prompt_.instruments.reset();
        pending_demo_run_.clear();
        demo_launch_run_id_.clear();
        demo_launch_without_child_.reset();
        pending_mnist_script_run_ = false;
        page_run_again_.reset();
        page_run_again_failed_ = false;
        demo_runs_cache_.clear();
        if (from != "demo") {
            active_demo_.reset();
            demo_capture_ = {};
            demo_forks_attempted_.clear();
            program_host_.set_capture_blueprint({});
        }
#endif
        if (page_ == AppPage::Instrument && active_instrument_ >= 0) leave_instrument_page(active_instrument_);
        if (page_ == AppPage::Blueprint) leave_blueprint_page();
#if CALIPER_WITH_BUILDER
        home_instrument_title_.clear();
#endif

        pending_blueprint_open_.clear();
        pending_mnist_script_open_ = false;
        mnist_script_open_inflight_ = false;
        demo_open_inflight_ = false;
        new_requested_ = false;
        new_pending_ = false;
        pending_drops_.clear();
        drop_new_asked_ = false;
        drop_new_error_.clear();
        instruments_saved_ = 0;
        blueprint_entry_.clear();
        agent_blueprint_note_.clear();

        chat_->shutdown();
        // Detach the previous command gateway under Server::Impl::mu and drain
        // any queued layer requests (answering 404) while keeping the listening
        // socket bound so ephemeral --api-port 0 ports and api.json stay valid.
        // Detaching the old session clears GatewayCore::im under its mutex so any
        // already-held PendingCommand answers command.shutdown without touching
        // the closed session.
        api_.set_command_gateway(nullptr);
        session_->set_panel_renderer(nullptr);
        providers_.close(*session_);
#if CALIPER_WITH_BUILDER
        close_runner();
#endif
        approvals_->close();
        blueprint_page_->leave();
        blueprint_page_->shutdown();
        detach_live();
        session_->set_run_link(nullptr);
#if CALIPER_WITH_BUILDER
        session_->set_program_host(nullptr);
        session_->set_draw_host(nullptr);
        program_host_.reconcile({});
#endif
        session_ = std::make_unique<caliper_host::AppSession>(std::move(session_));

        // Join all host jobs before closing instruments so no worker thread can
        // touch freed instrument state (matching cleanup()).
        note_failed_jobs(caliper_host::host_job_system().views());
        caliper_host::host_job_system().cancel_all_and_join();

        workspace_dir_ = new_workspace;
        loader_->close_all();
        scan_instruments();

        blueprint_page_ = std::make_unique<caliper_host::BlueprintPage>();
        approvals_ = std::make_unique<caliper_host::ApprovalTray>();
        chat_ = std::make_unique<caliper_host::ChatPane>();

        caliper_host::AppSession::Options so = caliper_host::app_session_options(cl_, hidden_, nullptr);
        so.workspace = workspace_dir_;
        so.chosen = true;
        so.from = from;
        so.script.clear();
        so.results.clear();
        configure_workspace_session(std::move(so));
        session_->ensure_open();
    }

#if CALIPER_WITH_BUILDER
    void refresh_external_demos() {
        std::vector<caliper_host::DemoSpec> catalog;
        if (!caliper_host::load_demo_catalog(&catalog)) return;
        external_demos_ = caliper_host::discover_external_demos(caliper::demo_workspaces_root(), catalog);
        const std::string managed = (std::filesystem::path(caliper::managed_runtime_dir()) / "demos").string();
        if (managed != caliper::demo_workspaces_root()) {
            for (auto& demo : caliper_host::discover_external_demos(managed, catalog))
                if (demo.status != "Not installed")
                    for (auto& entry : external_demos_) if (entry.id == demo.id) entry = std::move(demo);
        }
    }

    const caliper_host::BuiltInDemo* find_builtin_demo(const std::string& id) const {
        if (active_demo_ && active_demo_->id == id) return &*active_demo_;
        for (const auto& d : external_demos_) if (d.id == id) return &d;
        for (const caliper_host::BuiltInDemo& d : builtin_demos_) {
            if (d.id == id) return &d;
        }
        return nullptr;
    }

    bool python_uses_managed(const std::string& python_exe) const {
        const auto& st = agent_settings_.setup_state();
        return agent_settings_.has_python_features() && !st.python_exe.empty() &&
               paths_refer_same(python_exe, st.python_exe);
    }

    void refresh_demo_python_state() {
        demo_agent_revision_ = agent_settings_.revision();
        demo_active_pythons_.clear();

        const std::filesystem::path demos_root(caliper::demo_workspaces_root());
        const auto& st = agent_settings_.setup_state();
        std::set<std::string> needed_external;

        for (const caliper_host::BuiltInDemo& d : builtin_demos_) {
            caliper_runner::ModelRunner::Options ro;
            ro.workspace = (demos_root / d.id / "workspace").lexically_normal().string();
            std::string py_err;
            std::string py = caliper_runner::runner_python(ro, &py_err);
            if (py.empty() && st.has_python) {
                py = st.python_exe;
            }
            demo_active_pythons_[d.id] = py;
            if (!python_uses_managed(py) && !py.empty()) {
                needed_external.insert(py);
            }
        }

        // Cancel any in-flight probes for interpreters that are no longer active
        // (for example, after switching a demo onto the managed Python runtime).
        for (auto& [py, probe] : demo_feature_probes_) {
            if (needed_external.find(py) == needed_external.end()) {
                probe.cancel_inflight();
            }
        }

        for (const std::string& py : needed_external) {
            DemoFeatureProbe& probe = demo_feature_probes_[py];
            if ((!probe.probed && !probe.busy()) || probe.probed_python != py) {
                probe.start(py);
            }
        }
    }

    std::vector<LandingScreen::DemoEntry> build_landing_demos() const {
        std::vector<LandingScreen::DemoEntry> out;
        out.reserve(builtin_demos_.size());
        const char* run_py_env = std::getenv(caliper_env::kRunPython);
        const bool env_override = run_py_env && *run_py_env;
        const std::string& installing = agent_settings_.installing_feature();
        const auto& st = agent_settings_.setup_state();

        for (const caliper_host::BuiltInDemo& d : builtin_demos_) {
            LandingScreen::DemoEntry item;
            item.demo = d;
            const auto py_it = demo_active_pythons_.find(d.id);
            const std::string active_py = py_it != demo_active_pythons_.end() ? py_it->second : std::string();
            const bool uses_managed = python_uses_managed(active_py);
            const auto probe_it = (!uses_managed && !active_py.empty())
                                      ? demo_feature_probes_.find(active_py)
                                      : demo_feature_probes_.end();
            const DemoFeatureProbe* probe = probe_it != demo_feature_probes_.end() ? &probe_it->second : nullptr;

            if (!d.python_features.empty()) {
                for (const std::string& feat : d.python_features) {
                    if (!installing.empty() && installing == feat) {
                        item.installing_feature = feat;
                        break;
                    }
                }
                const bool managed_probing =
                    (uses_managed || (!env_override && !st.has_python)) &&
                    agent_settings_.features_busy() && installing.empty();
                const bool external_probing = !uses_managed && probe != nullptr && probe->busy();
                if (item.installing_feature.empty() && (managed_probing || external_probing)) {
                    item.checking = true;
                } else if (item.installing_feature.empty()) {
                    for (const std::string& feat : d.python_features) {
                        bool installed = false;
                        if (uses_managed) {
                            for (const caliper_host::SetupFeatureStatus& fs : agent_settings_.python_features()) {
                                if (fs.id == feat) {
                                    installed = fs.installed;
                                    break;
                                }
                            }
                        } else if (probe != nullptr) {
                            const auto it = probe->installed.find(feat);
                            installed = it != probe->installed.end() && it->second;
                        }
                        if (!installed) item.missing_features.push_back(feat);
                    }
                    if (!item.missing_features.empty()) {
                        if (uses_managed && !st.uv_exe.empty() &&
                            !caliper_host::build_feature_install_argv(st, {item.missing_features.front()}).empty()) {
                            item.can_install = true;
                        }
                        if (!agent_settings_.feature_note().empty()) {
                            item.install_note = agent_settings_.feature_note();
                        }
                    }
                }
            }
            // A changed demo script is never started. The inspector says so, until a run attaches.
            if (item.install_note.empty())
                item.install_note = demo_script_check_.notice(
                    d, (std::filesystem::path(caliper::demo_workspaces_root()) / d.id / "workspace").string(), live_.attached());
            out.push_back(std::move(item));
        }
        for (const auto& demo : external_demos_) {
            LandingScreen::DemoEntry item;
            item.demo = demo;
            if (agent_settings_.demos_busy() && agent_settings_.active_demo_id() == demo.id) {
                item.demo.status = "Installing";
                item.demo.launchable = false;
            }
            item.install_note = item.demo.launch_note;
            if (item.install_note.empty() && item.demo.launchable)
                item.install_note = demo_script_check_.notice(item.demo, {}, live_.attached());
            out.push_back(std::move(item));
        }
        return out;
    }

    void request_install_feature(const std::string& feature_id) {
        if (agent_settings_.install_feature(feature_id)) {
            landing_.log("setup", feature_id, "installing Python feature");
        } else {
            const std::string detail = agent_settings_.feature_note().empty()
                                           ? ("Run: caliper setup " + feature_id)
                                           : agent_settings_.feature_note();
            landing_.log("setup", feature_id, detail);
        }
    }

    void request_launch_demo(const std::string& demo_id, const std::string& instrument = {}, bool by_person = true,
                             bool mnist_script = false) {
        const auto* demo = find_builtin_demo(demo_id);
        if (!demo) return;
        for (const auto& item : build_landing_demos()) {
            if (item.demo.id != demo_id) continue;
            if (!item.demo.launchable || !item.missing_features.empty()) {
                landing_.log("demo", demo->title, item.demo.launch_note.empty()
                    ? LandingScreen::demo_missing_feature_message(demo->title, item.missing_features) : item.demo.launch_note);
                return;
            }
            if (item.checking || !item.installing_feature.empty() || item.demo.status == "Installing") return;
        }
        mnist_script = mnist_script && demo->id == "mnist" && demo->demo_dir.empty();
        caliper_host::request_demo_workspace(save_prompt_, workspace_dir_, *demo, [this, demo_id, instrument, by_person, mnist_script] {
            demo_without_run_ = false;
            demo_launch_by_person_ = by_person;
            pending_demo_launch_id_ = demo_id;
            pending_demo_instrument_ = instrument;
            pending_mnist_script_launch_ = mnist_script;
        });
    }

#ifdef __APPLE__
    bool can_open_live_mnist() {
        const auto& st = live_.status();
        if (live_url_.empty() || !st.alive || st.pending || st.session.empty() ||
            !live_.attached() || !runner_) return false;
        const auto* demo = find_builtin_demo("mnist");
        if (!demo || !demo->demo_dir.empty()) return false;
        auto* core = live_.core();
        auto* net = dynamic_cast<caliper_live::NetSource*>(caliper_live_stream(core));
        return net && net->programs_ready(nullptr) && net->supports_interpretation() &&
               caliper_live_views::find(core, "probe.class_separation.images") &&
               caliper_live_views::find(core, "probe.class_separation.labels") &&
               caliper_live_views::find(core, "probe.class_separation.logits") &&
               runner_->run_for_stream(live_url_).empty();
    }
#endif

    void launch_builtin_demo_now(const std::string& demo_id, const std::string& instrument = {},
                                 const std::string& stream = {}, bool mnist_script = false) {
        const auto* found = find_builtin_demo(demo_id);
        if (!found) return;
        caliper_host::BuiltInDemo demo = *found;
        const bool local_run_requested = stream.empty() && demo_launch_by_person_ &&
            demo.demo_dir.empty() && !demo.run_script.empty();
        const auto target = std::filesystem::path(caliper::demo_workspaces_root()) / demo.id / "workspace";
        std::error_code ec;
        const bool same = active_demo_ && active_demo_->id == demo.id &&
                          std::filesystem::equivalent(workspace_dir_, target, ec) && !ec;
        if (!same) {
            std::string workspace, error;
            const auto preparation_failed = [&] {
                landing_.log("demo failed", demo.title, error);
                if (local_run_requested) demo_launch_without_child_ = error;
                if (mnist_script && blueprint_ui_) blueprint_ui_->mnist_launch_refused();
            };
            auto skipped = [&](const std::string& path) { landing_.log("demo update skipped", demo.title, path); };
            auto noted = [&](const std::string& event, const std::string& detail) {
                std::cerr << "[demo] " << event << ": " << detail << std::endl;
                landing_.log(event, demo.title, detail);
            };
            if (!caliper_host::materialize_demo_workspace(demo, caliper::demo_workspaces_root(), &workspace, &error,
                                                          skipped, noted)) {
                preparation_failed();
                return;
            }
            caliper_builder::blueprint::Blueprint capture;
            if (!caliper_host::prepare_demo_launch(demo, workspace, &capture, &error)) {
                preparation_failed();
                return;
            }
            active_demo_ = std::move(demo);
            demo_capture_ = std::move(capture);
            demo_forks_attempted_.clear();
            demo_runs_cache_.clear();
            switch_workspace(workspace, "demo");
            program_host_.set_capture_blueprint(demo_capture_);
            if (!stream.empty()) {
                // switch_workspace detached the old core. The new workspace must own
                // retention before the first subscription, including for late joins.
                pending_stream_ = caliper_host::StreamAttachRequest{stream, caliper_host::StreamAttachIntent::Demo};
            }
        } else {
            session_->ensure_open();
        }
        if (!stream.empty()) {
            stream_demo_ = true;
            demo_launch_by_person_ = false;
        }
        caliper_host::remember_demo_workspace(active_demo_->id);
        // An instrument that this update deleted is gone from the workspace: the demo opens its default instrument.
        const bool requested_present = instrument.empty() || std::filesystem::is_directory(target / "instruments" / instrument, ec);
        caliper_host::open_demo_document(save_prompt_, *active_demo_, requested_present ? instrument : std::string(),
            {pending_blueprint_open_, pending_blueprint_source_, pending_mnist_script_open_, demo_open_inflight_,
             pending_demo_run_, pending_mnist_script_run_, mnist_script},
            [this] { open_blueprint_page(); return blueprint_page_->instrument_id(); });
        landing_.log("demo", active_demo_->title, home_relative(workspace_dir_));
    }

    std::string demo_for_instrument(const caliper_host::InstrumentEntry& entry) const {
        const auto folder = std::filesystem::path(entry.folder).lexically_normal();
        auto matches = [&](const auto& demo) {
            const auto installed = std::filesystem::path(demo.source_dir) / "instruments";
            const auto workspace = std::filesystem::path(caliper::demo_workspaces_root()) / demo.id / "workspace/instruments";
            return folder.parent_path() == installed || folder.parent_path() == workspace;
        };
        if (active_demo_ && matches(*active_demo_)) return active_demo_->id;
        for (const auto& demo : builtin_demos_) if (matches(demo)) return demo.id;
        for (const auto& demo : external_demos_) if (matches(demo)) return demo.id;
        return {};
    }

#else
    void launch_builtin_demo_now(const std::string&, const std::string&, const std::string&, bool) {}
#endif

    // The instrument page's teardown, run only after the frame that drew the
    // instrument has been rendered. Order: hard-join workers (they reference
    // instrument state and the instrument's own cleanup wait is a timeout,
    // not a join), tear the instrument down, then return to the landing page
    // (it reads statuses live, so nothing to refresh).
    void leave_instrument_page(int idx) {
        const std::string left = loader_->at(idx).manifest.name;
        // Joining drops every job entry, failed ones included, so a
        // failure since the tray last looked is recorded first.
        note_failed_jobs(caliper_host::host_job_system().views());
        caliper_host::host_job_system().cancel_all_and_join();
        loader_->teardown(idx);
        active_instrument_ = -1;
        agent_blueprint_note_.clear();
        page_ = AppPage::Landing;
        glfwSetWindowTitle(window_, app_window_title().c_str());
        landing_.log_own("home", left);
    }

    // Home from the live page, after the frame that drew its views. The
    // session stays attached, its views polled for the catalog's live
    // sources, until the person detaches it (Detach on the live page) or
    // attaches another; Live Page (F5) on the landing comes back to it.
    void leave_live_page() {
        page_ = AppPage::Landing;
        glfwSetWindowTitle(window_, app_window_title().c_str());
        landing_.log_own("home", live_script_);
    }

    // Live Page (F5) on the landing (or Enter on the attached session's row of
    // F4): the live page of the attached session, which never detached.
    void show_live_page() {
        if (!live_.attached() || page_ != AppPage::Landing) return;
        live_frame_t_ = 0.0;
        page_ = AppPage::Live;
        set_live_title();
    }

    // Detach on the live page, after the frame that drew its views: the
    // only way the person ends an attachment, apart from attaching another
    // session. The live page goes Home; the blueprint's live sources go offline.
    void detach_live() {
#if CALIPER_WITH_BUILDER
        pending_stream_.reset();
        stream_demo_ = false;
#endif
        live_.detach();
        providers_.detach(live_);
#if CALIPER_WITH_BUILDER
        live_managed_run_.clear();
#endif
        note_live_events();   // "detached"
        if (page_ == AppPage::Live) {
            page_ = AppPage::Landing;
            glfwSetWindowTitle(window_, app_window_title().c_str());
        }
    }

    // The blueprint page, for an instrument.open that succeeded: an instrument's
    // page goes first, as Home takes it, between two frames. An attached live
    // session stays attached on every page, so that the blueprint's live sources
    // keep their data. Opening another blueprint-based instrument while the page
    // shows only changes what it shows.
    void open_blueprint_page() {
        demo_open_inflight_ = false;
        if (page_ == AppPage::Instrument) leave_instrument_page(active_instrument_);
        blueprint_page_->enter(*session_);   // reads the open blueprint
        if (page_ != AppPage::Blueprint) landing_.log_own("open", blueprint_page_->title(), "blueprint");
        page_ = AppPage::Blueprint;
        glfwSetWindowTitle(window_, app_window_title(blueprint_page_->title()).c_str());
        // The workspace's blueprint-based instrument that the page shows is ACTIVE,
        // also when it already was (an agent's open of the instrument on screen).
        mark_blueprint_entry(workspace_blueprint_entry(blueprint_page_->instrument_id()));
        agent_blueprint_note_.clear();
    }

    // Home from the blueprint page, after the frame that drew it. An attached
    // live session stays attached.
    void leave_blueprint_page() {
        const std::string left = blueprint_page_->title();
#if CALIPER_WITH_BUILDER
        home_instrument_title_ = caliper_host::BlueprintPage::open_title(*session_);
#endif
        blueprint_page_->leave();
        mark_blueprint_entry(-1);
        page_ = AppPage::Landing;
        glfwSetWindowTitle(window_, app_window_title().c_str());
        landing_.log_own("home", left);
    }

    // The blueprint-based instrument the blueprint page shows is ACTIVE while it shows
    // it, and READY again after: `idx`, or none for -1. Home returns to its
    // row.
    void mark_blueprint_entry(int idx) {
        for (int i = 0; i < loader_->count(); i++) {
            caliper_host::InstrumentEntry& e = loader_->at(i);
            if (e.manifest.kind == caliper_host::InstrumentKind::Blueprint &&
                e.status == caliper_host::InstrumentStatus::Active)
                e.status = caliper_host::InstrumentStatus::Ready;
        }
        blueprint_entry_.clear();
        if (idx < 0 || idx >= loader_->count()) return;
        caliper_host::InstrumentEntry& e = loader_->at(idx);
        e.status = caliper_host::InstrumentStatus::Active;
        e.status_text.clear();
        blueprint_entry_ = e.manifest.id;
        landing_.select(idx);
    }

    // A launch from the landing screen (a row, Enter, Launch, the command
    // line): an instrument of the workspace replaces the open blueprint, so it asks
    // "Save changes to <name>?" first when the open blueprint has unsaved changes,
    // and the open blueprint's own instrument shows its page, unsaved changes and
    // all, instead of reading its file again. Other instruments launch at
    // once. app.launch and the API's launch never come here: an agent's
    // request is not the person's.
    void launch_from_landing(int idx) {
        if (idx < 0 || idx >= loader_->count()) return;
        const caliper_host::InstrumentEntry& a = loader_->at(idx);
#if CALIPER_WITH_BUILDER
        if (const auto demo = demo_for_instrument(a); !demo.empty()) {
            request_launch_demo(demo, std::filesystem::path(a.folder).filename().string());
            return;
        }
#endif
        const std::string ws_id = a.manifest.kind == caliper_host::InstrumentKind::Blueprint ? workspace_instrument_id(a) : "";
        if (ws_id.empty()) {
            launch_instrument(idx);
            return;
        }
        save_prompt_.ask(
            "open " + a.manifest.name,
            [this, id = a.manifest.id] {
                const int i = loader_->find(id);
                if (i >= 0) launch_instrument(i);
            },
            ws_id, [this] { open_blueprint_page(); });
    }

    void request_window_close() {
        glfwSetWindowShouldClose(window_, GLFW_TRUE);
        on_close_request();
    }

    // The window's close request (its close button, ⌘W, ⌘Q, the input driver's
    // `close`), which GLFW makes after it has set the close flag: with unsaved
    // changes in the open blueprint it asks first, and the window closes after
    // Save or Don't Save. While the session's worker runs a command the open
    // blueprint cannot be read, so the close waits for the command, saying so with
    // Cancel, and then asks if there is anything to save (save_prompt.h,
    // hold_close). A hidden app's SIGTERM, CALIPER_EXIT_AFTER and the
    // driver's `quit` set the flag without a request and never ask.
    void on_close_request() {
        if (quit_confirmed_) return;
        if (save_prompt_.hold_close(*session_, [this] {
                quit_confirmed_ = true;
                glfwSetWindowShouldClose(window_, GLFW_TRUE);
            }))
            glfwSetWindowShouldClose(window_, GLFW_FALSE);
    }

    // The workspace id of a blueprint-based instrument found in the workspace's
    // instruments/ folder (its folder's name, which instrument.open takes), or
    // "" for one found elsewhere.
    std::string workspace_instrument_id(const caliper_host::InstrumentEntry& a) const {
        return loader_->saved_id(a);
    }

    // A launch of a blueprint-based instrument (a row, Enter, CALIPER_AUTOLAUNCH,
    // app.launch, POST /v0/instruments/{id}/launch): its blueprint is checked, then
    // one in the workspace opens through the session's instrument.open, from
    // the origin of who asked (`origin`: "ui" for the person's own launch,
    // else the app.launch's or the API token's, so that an agent's replacement
    // of unsaved changes waits on an approval card), as soon as the session is
    // open, and the page follows that command as for any origin; one found
    // elsewhere is drawn from its file without becoming the open blueprint. False,
    // with the reason in Activity, when its blueprint does not validate or its file
    // does not read.
    bool launch_blueprint_instrument(int idx, std::string* why, const caliper_api::CommandSource& source = {"ui"}) {
#if CALIPER_WITH_BUILDER
        if (const auto demo = demo_for_instrument(loader_->at(idx)); !demo.empty()) {
            request_launch_demo(demo, std::filesystem::path(loader_->at(idx).folder).filename().string(),
                                source.origin == "ui");
            return true;
        }
#endif
        const std::string name = loader_->at(idx).manifest.name;
        landing_.log("launch", name);
        landing_.select(idx);
        if (!loader_->check_blueprint(idx)) {
            *why = loader_->at(idx).status_text;
            landing_.log("launch failed", name, *why);
            return false;
        }
        session_->ensure_open();
        const std::string ws_id = workspace_instrument_id(loader_->at(idx));
        if (!ws_id.empty()) {
            pending_blueprint_open_ = ws_id;
            pending_blueprint_source_ = source;
            pending_mnist_script_open_ = false;
            return true;
        }
        if (page_ == AppPage::Instrument) leave_instrument_page(active_instrument_);
        if (!blueprint_page_->enter_file(*session_, loader_->at(idx).blueprint_path, why)) {
            landing_.log("launch failed", name, *why);
            return false;
        }
        landing_.log_own("open", blueprint_page_->title(), "blueprint");
        page_ = AppPage::Blueprint;
        glfwSetWindowTitle(window_, app_window_title(blueprint_page_->title()).c_str());
        mark_blueprint_entry(idx);
        return true;
    }

    void note_blueprint_open_answers() {
        std::string error;
        bool was_new = false;
        while (blueprint_page_->request_answered(&error, &was_new)) {
            const bool mnist_script = !was_new && std::exchange(mnist_script_open_inflight_, false);
#if CALIPER_WITH_BUILDER
            if (!error.empty() && !was_new &&
                (mnist_script || (demo_open_inflight_ && demo_launch_by_person_ && !pending_demo_run_.empty())))
                demo_launch_without_child_ = error;
#endif
            if (!was_new && (!mnist_script || pending_blueprint_open_.empty())) demo_open_inflight_ = false;
            if (error.empty()) continue;
            landing_.log(was_new ? "new failed" : "launch failed", was_new ? "blueprint.new" : "instrument.open", error);
#if CALIPER_WITH_BUILDER
            if (!was_new) {
                if (mnist_script && blueprint_ui_) {
                    // Queue and registry failures use command.*. A stale document
                    // returns history.conflict before instrument.open calls the loader.
                    const auto code = std::string_view(error).substr(0, error.find(':'));
                    if (code.rfind("command.", 0) != 0 && code != caliper_codes::kHistoryConflict)
                        blueprint_ui_->mnist_launch_refused();
                }
                if (!mnist_script || pending_mnist_script_run_) {
                    pending_demo_run_.clear();
                    pending_mnist_script_run_ = false;
                }
            }
#endif
            if (was_new) {
                new_pending_ = false;
                drop_new_error_ = error;   // a drop that asked for it says why it goes
            }
        }
    }

    // Once per frame, after the session's: a pending launch of a workspace
    // blueprint-based instrument goes out as instrument.open, its refusal goes to
    // Activity, and every instrument.open that succeeded shows the blueprint
    // page. Completed file commands also refresh the workspace's instrument list.
    void note_blueprint_instruments() {
        // request_open replaces the page's open future. Consume the script's
        // own answer before a later launch can use that slot.
        if (mnist_script_open_inflight_) note_blueprint_open_answers();
        if (!mnist_script_open_inflight_ && !pending_blueprint_open_.empty()) {
            if (session_->session()) {
                const bool submitted = blueprint_page_->request_open(*session_, pending_blueprint_open_,
                                                                     pending_blueprint_source_);
                mnist_script_open_inflight_ = std::exchange(pending_mnist_script_open_, false) && submitted;
                if (!submitted) {
                    demo_open_inflight_ = false;
#if CALIPER_WITH_BUILDER
                    pending_demo_run_.clear();
                    pending_mnist_script_run_ = false;
#endif
                }
                pending_blueprint_open_.clear();
            } else if (const std::string open_error = session_->open_error(); !open_error.empty()) {
                landing_.log("launch failed", pending_blueprint_open_, open_error);
#if CALIPER_WITH_BUILDER
                if (demo_open_inflight_ && demo_launch_by_person_ && !pending_demo_run_.empty())
                    demo_launch_without_child_ = open_error;
#endif
                pending_blueprint_open_.clear();
                demo_open_inflight_ = false;
#if CALIPER_WITH_BUILDER
                if (pending_mnist_script_open_ && pending_mnist_script_run_ && blueprint_ui_)
                    blueprint_ui_->mnist_launch_refused();
                pending_demo_run_.clear();
                pending_mnist_script_run_ = false;
#endif
                pending_mnist_script_open_ = false;
            } else {
                // A launch before the session started (CALIPER_AUTOLAUNCH)
                // opens the default workspace here.
                session_->ensure_open();
            }
        }
        note_blueprint_open_answers();
        if (blueprint_page_->take_open(*session_)) {
            demo_open_inflight_ = false;
            // An agent never ends the person's running instrument: on a
            // library instrument's page its blueprint opens in the session, and the
            // page stays.
            if (page_ == AppPage::Instrument && blueprint_page_->opened_by_agent()) note_agent_blueprint();
            else open_blueprint_page();
        }
        // A new blueprint (New Instrument, or a drop with none open): the page in build mode.
        if (blueprint_page_->take_new()) {
            open_blueprint_page();
            blueprint_page_->set_build_mode(true);
            new_pending_ = false;
            drop_new_asked_ = false;   // the drop's new blueprint is made: it goes into it, wherever the person is now
        }
        refresh_workspace_instruments();
    }

    void refresh_workspace_instruments() {
        const uint64_t saved = session_->instruments_saved();
        if (saved == instruments_saved_) return;
        instruments_saved_ = saved;
        const int sel = landing_.selected_index();
        const std::string selected = sel >= 0 && sel < loader_->count() ? loader_->at(sel).manifest.id : "";
        const std::string shown = blueprint_entry_;
        if (loader_->rescan_workspace(&active_instrument_) < 0) return;
#if CALIPER_WITH_BUILDER
        save_prompt_.instruments.set_catalog(*loader_, active_demo_ ? &*active_demo_ : nullptr);
#endif
        if (!selected.empty()) landing_.select(loader_->find(selected));
        // The open instrument stays ACTIVE when the scan replaces its entry.
        if (page_ == AppPage::Blueprint) {
            const int now = workspace_blueprint_entry(blueprint_page_->instrument_id());
            if (now >= 0) mark_blueprint_entry(now);
            else if (!shown.empty()) mark_blueprint_entry(loader_->find(shown));
        }
    }

    // File commands can answer from the worker before the frame refreshes the loader.
    std::string listed_instruments_json() {
        refresh_workspace_instruments();
        return caliper_host::instruments_json(*loader_);
    }

    // An agent's blueprint.new, blueprint.open or instrument.open while the person is on
    // a library instrument's page: the page stays, Activity and standard error
    // say that an instrument was opened and how to get to it, and the page's
    // status bar names it until the person leaves the page. The person's own
    // opens show the blueprint page as before.
    void note_agent_blueprint() {
        const std::string title = caliper_host::BlueprintPage::open_title(*session_);
        agent_blueprint_note_ = title.empty() ? std::string("an instrument") : title;
        landing_.log("agent opened", agent_blueprint_note_, "Go Home, then open the project");
        // The session worker writes its own lines to standard error, so this line goes through the shared
        // writer, with one write and one mutex for it.
        caliper_host::write_stderr_line("[blueprint] an agent opened " + agent_blueprint_note_ +
                                        "; the instrument's page stays (go Home, then open the project)");
    }

    // The entry of the workspace's blueprint-based instrument `id` (its folder's
    // name), or -1.
    int workspace_blueprint_entry(const std::string& id) const {
        if (id.empty()) return -1;
        for (int i = 0; i < loader_->count(); i++) {
            const caliper_host::InstrumentEntry& e = loader_->at(i);
            if (e.manifest.kind == caliper_host::InstrumentKind::Blueprint &&
                (e.status == caliper_host::InstrumentStatus::Ready ||
                 e.status == caliper_host::InstrumentStatus::Active) &&
                workspace_instrument_id(e) == id)
                return i;
        }
        return -1;
    }

    // New Instrument on the workspace page, or a drop with no open blueprint: blueprint.new
    // from the ui origin once the session is open, with an id derived from
    // the title; note_blueprint_instruments() shows the page in build mode when it
    // succeeds.
    void new_blueprint(const std::string& title) {
        session_->ensure_open();
        pending_new_title_ = title.empty() ? std::string("Untitled") : title;
        new_requested_ = true;
        landing_.log("new", pending_new_title_, "blueprint");
    }

    // Files dropped on the window (GLFW's drop callback, or the hidden input
    // driver's drop step, which calls this the same way).
    void on_drop(std::vector<std::string> paths) {
        if (paths.empty()) return;
        if (!caliper_host::BlueprintPage::built()) {
            landing_.log("drop", std::to_string(paths.size()) + (paths.size() == 1 ? " file" : " files"),
                         "the builder is not in this build");
            return;
        }
        pending_drops_.push_back(std::move(paths));
    }

    // Once per frame: a new blueprint that waits for the session, then the files
    // dropped. On the blueprint page they go to its builder (build mode on); on
    // the landing the open blueprint's page opens first, or a new blueprint when none
    // is open; on the live page a new blueprint, beside the attached session's
    // live sources in the builder's Sources, unless the open blueprint has
    // unsaved changes, which takes the files as on the landing; the instrument
    // page keeps its windows and says so in Activity.
    void note_drops() {
        if (new_requested_ && !new_pending_) {
            if (session_->session() && !session_->worker_busy()) {
                if (blueprint_page_->request_new(*session_, pending_new_title_)) new_pending_ = true;
                new_requested_ = false;
            } else if (!session_->open_error().empty()) {
                landing_.log("new failed", pending_new_title_, session_->open_error());
                new_requested_ = false;
            }
        }
        if (pending_drops_.empty()) return;
        const std::vector<std::string>& paths = pending_drops_.front();
        const std::string what = paths.size() == 1 ? std::filesystem::path(paths[0]).filename().string()
                                                    : std::to_string(paths.size()) + " files";
        if (page_ == AppPage::Blueprint) {
            if (!session_->session() || session_->worker_busy() || blueprint_page_->importing()) return;   // wait
            std::string why;
            if (blueprint_page_->drop_files(*session_, paths, &why)) landing_.log("drop", what, "import");
            else landing_.log("drop refused", what, why);
            pending_drops_.erase(pending_drops_.begin());
            drop_new_asked_ = false;
            return;
        }
        if (page_ == AppPage::Landing || page_ == AppPage::Live) {
            session_->ensure_open();
            if (!session_->open_error().empty()) {
                landing_.log("drop refused", what, session_->open_error());
                pending_drops_.clear();
                return;
            }
            if (!session_->session() || session_->worker_busy() || new_requested_ || new_pending_) return;   // wait
            // One new blueprint per drop: when its blueprint.new failed (said in
            // Activity), the drop goes instead of asking again every frame.
            if (drop_new_asked_) {
                landing_.log("drop refused", what,
                             drop_new_error_.empty() ? std::string("no new blueprint was made") : drop_new_error_);
                pending_drops_.clear();
                drop_new_asked_ = false;
                drop_new_error_.clear();
                return;
            }
            const bool into_open = page_ == AppPage::Landing ? caliper_host::BlueprintPage::has_open_blueprint(*session_)
                                                             : caliper_host::BlueprintPage::has_unsaved_blueprint(*session_);
            if (into_open) {
                open_blueprint_page();
                blueprint_page_->set_build_mode(true);
            } else {
                new_blueprint("");
                drop_new_asked_ = true;
            }
            return;
        }
        landing_.log("drop refused", what, "open a blueprint to import files");
        pending_drops_.clear();
        drop_new_asked_ = false;
        drop_new_error_.clear();
    }

    // Caliper API's calls of this frame (api/api_server.h). A capture waits
    // for the read-back of a presented frame (captures_).
    void serve_api() {
        for (const caliper_api::Call& c : api_.take()) {
            switch (c.kind) {
                case caliper_api::Call::Kind::Instruments:
                    api_.reply(c.ticket, 200, listed_instruments_json());
                    break;
                case caliper_api::Call::Kind::Launch:
                    api_launch(c);
                    break;
                case caliper_api::Call::Kind::Capture:
                    captures_.add(c.ticket);
                    break;
                case caliper_api::Call::Kind::Audio:
                    api_audio(c);
                    break;
            }
        }
    }

    // GET /v0/audio?source=<id>&step=<step>: resolves raw float32 PCM from the
    // active workspace's StepHistory on the frame thread so no race occurs with
    // workspace switches or teardown.
    void api_audio(const caliper_api::Call& c) {
#if CALIPER_WITH_BUILDER
        caliper_builder::Session* bs = session_ ? session_->session() : nullptr;
        if (!bs) {
            api_.reply_error(c.ticket, 404, "no open workspace session");
            return;
        }
        auto found = bs->history().at(c.audio_source, c.audio_step);
        if (!found && c.audio_source.rfind("live:", 0) != 0) {
            found = bs->history().at("live:" + c.audio_source, c.audio_step);
        }
        if (!found) {
            api_.reply_error(c.ticket, 404, "audio clip not found");
            return;
        }
        const caliper_builder::TensorData& t = found->second;
        const std::uint32_t sr = t.sample_rate_hz();
        if (!t.valid() || sr < CALIPER_NET_AUDIO_MIN_RATE_HZ || sr > CALIPER_NET_AUDIO_MAX_RATE_HZ ||
            t.dtype() != caliper_builder::DType::f32 || t.rank() != 2 || t.shape()[0] < 1 ||
            (t.shape()[1] != 1 && t.shape()[1] != 2) || t.data() == nullptr) {
            api_.reply_error(c.ticket, 404, "source does not hold valid audio");
            return;
        }
        const std::uint64_t frames = static_cast<std::uint64_t>(t.shape()[0]);
        const std::uint64_t channels = static_cast<std::uint64_t>(t.shape()[1]);
        const std::uint64_t frame_bytes = channels * sizeof(float);
        if (frames > UINT64_MAX / frame_bytes) {
            api_.reply_error(c.ticket, 413, "audio clip exceeds maximum byte limit");
            return;
        }
        const std::uint64_t total_bytes = frames * frame_bytes;
        if (total_bytes > CALIPER_NET_RESOURCE_MAX_BYTES) {
            api_.reply_error(c.ticket, 413, "audio clip exceeds maximum byte limit");
            return;
        }
        if (t.nbytes() != total_bytes) {
            api_.reply_error(c.ticket, 404, "audio clip byte length disagrees with shape");
            return;
        }
        caliper_api::AudioClip clip;
        clip.sample_rate = static_cast<std::int32_t>(sr);
        clip.channels = static_cast<std::int32_t>(channels);
        clip.frames = static_cast<std::int64_t>(frames);
        clip.step = found->first;
        clip.pcm_bytes.assign(reinterpret_cast<const char*>(t.data()), static_cast<std::size_t>(total_bytes));
        api_.reply_audio(c.ticket, std::move(clip));
#else
        api_.reply_error(c.ticket, 404, "builder is not in this build");
#endif
    }

    // POST /v0/instruments/{id}/launch and the session's app.launch: opens
    // that instrument's page as a click on its row does. The page shown goes
    // first, as Home takes it: an instrument is torn down; an attached live
    // session stays attached.
    void api_launch(const caliper_api::Call& c) {
        const caliper_host::LaunchOutcome o = launch_by_id(c.instrument_id, c);
        if (o.status == 200) api_.reply(c.ticket, 200, o.body);
        else api_.reply_error(c.ticket, o.status, o.body);
    }

    // `origin`: who asked, "ui" for the person (and CALIPER_AUTOLAUNCH, the
    // person's own setting), else the app.launch's or the API token's.
    caliper_host::LaunchOutcome launch_by_id(const std::string& id, const caliper_api::CommandSource& source) {
        refresh_workspace_instruments();
        const int i = loader_->find(id);
        if (i < 0)
            return {404, "no instrument with the id " + id + " in the search folders (GET /v0/instruments lists them)",
                    caliper_codes::kAppInstrumentNotFound};
        if (loader_->at(i).manifest.kind == caliper_host::InstrumentKind::Blueprint) {
            const auto& a = loader_->at(i);
            if (page_ == AppPage::Blueprint && a.status == caliper_host::InstrumentStatus::Active)
                return {200, caliper_host::launched_json(a.manifest.id, a.manifest.version, true), ""};
            if (a.status != caliper_host::InstrumentStatus::Ready)
                return {409,
                        id + " cannot be launched (" + caliper_host::instrument_status_word(a.status) + "): " +
                            a.status_text,
                        caliper_codes::kAppLaunchRefused};
            // The page opens with the instrument.open that this sends, a frame
            // or two later. One of the workspace that would replace unsaved
            // changes from an origin under review waits for the person's
            // approval, and the answer says so rather than "launched"; it
            // reads the state now, so it claims no more than that.
            const caliper_host::BlueprintPage::OpenReview review =
                workspace_instrument_id(a).empty() ? caliper_host::BlueprintPage::OpenReview::opens
                                                   : caliper_host::BlueprintPage::open_review(*session_, source);
            std::string why;
            if (!launch_blueprint_instrument(i, &why, source))
                return {409, id + " failed to launch: " + why, caliper_codes::kAppLaunchFailed};
            const auto& b = loader_->at(loader_->find(id));
            if (review == caliper_host::BlueprintPage::OpenReview::waits)
                return {200,
                        caliper_host::launch_pending_json(
                            b.manifest.id, b.manifest.version, "PENDING_APPROVAL",
                            "Accepted, not open yet: opening it would replace the open blueprint's unsaved changes, so it "
                            "waits for the person's approval in the app. blueprint.get names the open blueprint once it has "
                            "opened; if the person denies it, the open blueprint stays as it is."),
                        ""};
            if (review == caliper_host::BlueprintPage::OpenReview::unknown)
                return {200,
                        caliper_host::launch_pending_json(
                            b.manifest.id, b.manifest.version, "PENDING",
                            "Accepted, not open yet: the app is running a long command, so the open waits for it, and "
                            "then for the person's approval if the open blueprint has unsaved changes by then. blueprint.get "
                            "names the open blueprint once it has opened."),
                        ""};
            return {200, caliper_host::launched_json(b.manifest.id, b.manifest.version, false), ""};
        }
        return caliper_host::launch_library(*loader_, i, page_ == AppPage::Instrument && active_instrument_ == i, [&] {
            if (page_ == AppPage::Instrument) leave_instrument_page(active_instrument_);
            else if (page_ == AppPage::Live) leave_live_page();
            else if (page_ == AppPage::Blueprint) leave_blueprint_page();
            launch_instrument(i);
            return page_ == AppPage::Instrument && active_instrument_ == i;
        });
    }

    // A capture that cannot be served: the API's call gets the status, the
    // session's capture.frame the reason.
    void capture_error(uint64_t t, int status, const std::string& why) {
        if (t == caliper_host::AppSession::kCaptureTicket) session_->capture_failed(why);
        else if (t == caliper_host::BlueprintUiDriver::kShotTicket) { if (blueprint_ui_) blueprint_ui_->shot_failed(why); }
        else api_.reply_error(t, status, why);
    }

    void launch_instrument(int idx) {
        if (idx < 0 || idx >= loader_->count()) return;
        if (loader_->at(idx).manifest.kind == caliper_host::InstrumentKind::Blueprint) {
            std::string why;
            launch_blueprint_instrument(idx, &why);
            return;
        }
        const std::string name = loader_->at(idx).manifest.name;
        landing_.log("launch", name);
        // Home returns to this row, however the launch came (a row, Enter,
        // CALIPER_AUTOLAUNCH), so a quarantine lands on its reason.
        landing_.select(idx);
        // initialize() runs inside the landing's frame, after its windows
        // have ended: checkpointed like frame(), in case it throws mid-UI.
        const auto ui_checkpoint = caliper_host::UiCheckpoint::store();
        if (loader_->launch(idx, caliper_host::instrument_host_proto())) {
            enter_instrument(idx);
        } else {
            ui_checkpoint.recover();
            // The loader marked the entry Failed with the reason; say it in
            // Activity too, so the attempt is not silent.
            landing_.log("launch failed", name, loader_->at(idx).status_text);
        }
    }

    // The Inspector's Restart (C++ exception quarantines only, see
    // InstrumentLoader::restartable): unload the stale instance, launch afresh.
    void restart_instrument(int idx) {
        if (!loader_->restartable(idx)) return;
        const std::string name = loader_->at(idx).manifest.name;
        landing_.log("restart", name);
        landing_.select(idx);
        const auto ui_checkpoint = caliper_host::UiCheckpoint::store();
        if (loader_->restart(idx, caliper_host::instrument_host_proto())) {
            enter_instrument(idx);
        } else {
            ui_checkpoint.recover();
            landing_.log("restart failed", name, loader_->at(idx).status_text);
        }
    }

    void enter_instrument(int idx) {
        active_instrument_ = idx;
        page_view_.enter();
        last_frame_time_ = glfwGetTime();
        page_ = AppPage::Instrument;
        glfwSetWindowTitle(window_, app_window_title(loader_->at(idx).manifest.name).c_str());
    }

    // The widget agent's settings take Escape while they are open.
    bool agent_settings_open() const {
#if CALIPER_WITH_BUILDER
        return agent_settings_.is_open() ||
               (page_ == AppPage::Landing && agent_settings_.has_first_launch_offer());
#else
        return false;
#endif
    }

    // Text editing and popups take Escape before the blueprint selection.
    // ImGui can close a popup in NewFrame, so also check the previous frame.
    bool blueprint_escape_pressed() const {
        const bool esc_free =
            !ImGui::GetIO().WantTextInput &&
            !popup_open_prev_ && !agent_settings_open() &&
            !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId |
                                             ImGuiPopupFlags_AnyPopupLevel);
        return ImGui::IsKeyPressed(ImGuiKey_Escape, false) && esc_free;
    }

    // ---- Live page (F4 Attach to process) ---------------------------------

    // An attach while a session is attached: the attached one again shows
    // its live page; another replaces it, the attached one detached first
    // (one attachment at a time). True when the attach should go on.
    // One hosted core per process, so the attached session is detached
    // before another is tried; what it was is kept in `previous`, so that a
    // failed attach (a stale row, a refusal) can attach it again
    // (restore_previous), and nothing is lost.
    struct Previous {
        bool attached = false;
        bool stream_demo = false;
        std::string session, url, script, run;
#if CALIPER_WITH_BUILDER
        std::string managed_run;
#endif
        int32_t pid = 0;
    };
    bool make_room_for(const std::string& session, Previous* previous, bool keep_page = false) {
        if (!live_.attached()) return true;
        if (!session.empty() && session == live_.status().session) {
            if (!keep_page) show_live_page();
            return false;
        }
        previous->attached = true;
        previous->session = live_.status().session;
        previous->url = live_url_;
        previous->script = live_script_;
        previous->pid = live_pid_;
#if CALIPER_WITH_BUILDER
        previous->stream_demo = stream_demo_;
        stream_demo_ = false;
        if (session_->session()) previous->run = session_->session()->history().run();
        previous->managed_run.swap(live_managed_run_);
#endif
        live_.detach();
        note_live_events();   // "detached"
        return true;
    }

    // The App keeps the display name for the Event Log and stderr through Detach.
    std::string live_display_text(const std::string& text, const std::string& fallback) const {
#ifdef __APPLE__
        if (auto* net = dynamic_cast<caliper_live::NetSource*>(caliper_live_stream(live_.core())))
            return net->display_text(text, fallback);
#endif
        return text.empty() ? fallback : text;
    }

    // After a failed attach: the session that was attached before, attached
    // again, on the page shown now.
    void restore_previous(const Previous& p) {
        if (!p.attached) return;
        std::string err;
#if CALIPER_WITH_BUILDER
        providers_.connect(*session_, live_, program_host_, p.run);
#endif
        const bool ok = p.url.empty() ? live_.attach(renderer_.get(), p.session, &err)
                                      : live_.attach_url(renderer_.get(), p.url, &err);
        if (!ok) {
            landing_.log("attach failed", p.script, err);
            return;
        }
#if CALIPER_WITH_BUILDER
        live_managed_run_ = p.managed_run;
#endif
        caliper_live_views::set_look(live_.core(), house_view_look());
        const auto& st = live_.status();
        live_script_ = live_display_text(st.script, p.script);
        live_pid_ = st.pid ? st.pid : p.pid;
        live_url_ = p.url;
#if CALIPER_WITH_BUILDER
        stream_demo_ = p.stream_demo;
#endif
        note_live_events();   // "attached"
    }

    // The landing's Attach (and CALIPER_AUTOATTACH): attach through a hosted
    // core over this window's renderer and open the live page. A refusal (the
    // session went, another viewer holds it, no Metal device) stays on the
    // landing and says why in Activity.
    void attach_session(const std::string& token) {
        Previous previous;
        if (!make_room_for(token, &previous)) return;
        const int i = sessions_.find(token);
        const caliper_live::SessionEntry* e = i >= 0 ? &sessions_.sessions()[(size_t)i] : nullptr;
        std::string script = e && !e->script.empty() ? e->script : token;
        std::string err;
#if CALIPER_WITH_BUILDER
        providers_.connect(*session_, live_, program_host_, token);
#endif
        if (!live_.attach(renderer_.get(), token, &err)) {
            landing_.log("attach failed", script, err);
            caliper_host::StderrLine() << "[live] attach failed: " << script << ": " << err;
            restore_previous(previous);
            return;
        }
#if CALIPER_WITH_BUILDER
        page_run_again_failed_ = false;
#endif
        caliper_live_views::set_look(live_.core(), house_view_look());
        const auto& st = live_.status();
        live_script_ = st.script.empty() ? script : st.script;
        live_pid_ = st.pid ? st.pid : (e ? e->pid : 0);
        live_frame_t_ = 0.0;
        page_ = AppPage::Live;
        set_live_title();
        note_live_events();   // "attached"
    }

#if CALIPER_WITH_BUILDER
    // The model runner between two frames (design/hosted-runs.md): once the
    // session is adopted, its run sources join the catalog and the data
    // sources and its runner events go to the session's ring; then a managed
    // run that became ready, or that a run command named, is attached.
    void frame_runner() {
        if (!runner_) return;
        if (!runner_session_) {
            caliper_builder::Session* s = session_->session();
            if (s && !session_->worker_busy()) {
                const caliper_builder::Error e = s->catalog().add_provider("runs", runner_->catalog_provider());
                if (!e.ok()) caliper_host::StderrLine() << "[session] run sources: " << e.message;
                s->data_sources().set(caliper_builder::CatalogKind::run, runner_->data_source());
                runner_->set_event_sink(&s->events());
                runner_session_ = s;
            }
        }
        const std::string next = providers_.next_run(*runner_, live_, live_url_);
        if (next.empty()) return;
        attach_stream(caliper_host::StreamAttachRequest{next, caliper_host::StreamAttachIntent::Managed});
    }

    // Before the session closes: the session lets go of the runner, and the
    // runner ends every child by its process id, so that none outlives the app.
    void close_runner() {
        demo_runs_cache_.clear();
        if (!runner_) return;
        if (runner_session_ && runner_session_ == session_->session()) {
            runner_session_->catalog().remove_provider("runs");
            runner_session_->data_sources().set(caliper_builder::CatalogKind::run, nullptr);
        }
        runner_->set_event_sink(nullptr);
        runner_session_ = nullptr;
        session_->set_model_runner(nullptr);
        runner_->set_app_control(nullptr);
        runner_->shutdown();
        runner_.reset();
    }
#endif

    // The attach pane's stream link (wire protocol v3, live_net_source.h):
    // attach through a hosted core as for a session; a refusal (nothing
    // listens, a wrong token) stays on the landing and says why in Activity.
    // The link holds the session token, so only the part before '?' is shown.
    void attach_stream(const std::string& link) {
        attach_stream(caliper_host::StreamAttachRequest{link});
    }

    void attach_stream(caliper_host::StreamAttachRequest request) {
#if CALIPER_WITH_BUILDER
        // Set Retention before the network source subscribes to its views.
        if (session_->opening() || session_->worker_busy() ||
            (!session_->session() && session_->open_error().empty())) {
            pending_stream_ = std::move(request);
            caliper_host::StderrLine() << "[live] stream request deferred";
            session_->ensure_open();
            return;
        }
#endif
        // Managed runs supply the blueprint panels without taking over their page.
        const bool keep_page = request.keeps_page(page_ == AppPage::Blueprint,
                                                   !pending_blueprint_open_.empty() || demo_open_inflight_);
        const auto& link = request.link;
        const std::string shown = link.substr(0, link.find('?'));
        // A listed stream's row is matched by its session id; a pasted link
        // to the attached stream itself shows its page too.
        const int i = [&] {
            for (size_t k = 0; k < sessions_.sessions().size(); ++k)
                if (sessions_.sessions()[k].stream_url == link) return (int)k;
            return -1;
        }();
        if (live_.attached() && link == live_url_) {
            if (!keep_page) show_live_page();
            return;
        }
        Previous previous;
        if (!make_room_for(i >= 0 ? sessions_.sessions()[(size_t)i].session : std::string(), &previous, keep_page))
            return;
        std::string err;
#if CALIPER_WITH_BUILDER
        const auto managed = runner_ ? runner_->run_for_stream(link) : std::string();
        providers_.connect(*session_, live_, program_host_, managed.empty() ? shown : managed);
#endif
        if (!live_.attach_url(renderer_.get(), link, &err)) {
#if CALIPER_WITH_BUILDER
            if (request.intent == caliper_host::StreamAttachIntent::Demo) stream_demo_ = false;
            if (!managed.empty() && page_run_again_ && *page_run_again_ == managed) {
                page_run_again_.reset();
                page_run_again_failed_ = true;
            }
#endif
            landing_.log("attach failed", shown, err);
            caliper_host::StderrLine() << "[live] attach failed: " << shown << ": " << err;
            restore_previous(previous);
            return;
        }
#if CALIPER_WITH_BUILDER
        live_managed_run_ = managed;
        page_run_again_failed_ = false;
#endif
        caliper_live_views::set_look(live_.core(), house_view_look());
        const auto& st = live_.status();
        live_script_ = live_display_text(st.script, st.session.empty() ? shown : st.session);
        live_pid_ = st.pid;
        live_url_ = link;
#if CALIPER_WITH_BUILDER
        stream_demo_ = request.intent == caliper_host::StreamAttachIntent::Demo;
#endif
        live_frame_t_ = 0.0;
        if (!keep_page) page_ = AppPage::Live;
        if (page_ == AppPage::Live) set_live_title();
        note_live_events();   // "attached"
    }

    // What the live page's controls did (live_controls.h), one stderr line
    // each like [live] attached, for headless runs and tests.
    void note_control_lines() {
        caliper_live::RunControls* rc = live_.controls();
        if (!rc) return;
        // A completed line can include a current, pending or accepted text value.
        for (const std::string& line : rc->take_log())
            caliper_host::StderrLine() << "[live] " << live_display_text(line, "control update (private)");
    }

    // The UI drivers' presses as the platform delivers them (CALIPER_TEST_UI's and
    // CALIPER_TEST_BLUEPRINT_UI's `stale` drags): through ImGui's GLFW callback, which runs the app's
    // callback above, with (x, y) as the pointer's place in the window, since a hidden window's
    // real cursor is the person's and is not read here.
    void platform_button(int button, bool down, float x, float y) {
        press_at_valid_ = true;
        press_at_[0] = x;
        press_at_[1] = y;
        ImGui_ImplGlfw_MouseButtonCallback(window_, button, down ? GLFW_PRESS : GLFW_RELEASE, 0);
        press_at_valid_ = false;
    }

    void feed_blueprint_ui() {
        blueprint_ui_->set_page(page_ == AppPage::Blueprint         ? "blueprint"
                           : page_ == AppPage::Landing    ? "landing"
                           : page_ == AppPage::Instrument ? "instrument"
                                                          : "live");
        blueprint_ui_->set_drop([this](std::vector<std::string> paths) { on_drop(std::move(paths)); });
        blueprint_ui_->set_choose_folder([this](const std::string& folder) { return landing_.choose_folder(folder); });
        blueprint_ui_->set_command_line(landing_.command_text());
        blueprint_ui_->set_cards([this] { return approvals_->shown_waiting(); });
        blueprint_ui_->set_platform_button([this](int b, bool down, float x, float y) { platform_button(b, down, x, y); });
        {
            const int sel = landing_.selected_index();
            blueprint_ui_->set_landing(landing_, sel >= 0 && sel < loader_->count() ? loader_->at(sel).manifest.id : std::string());
        }
        blueprint_ui_->set_save_prompt(&save_prompt_);
        blueprint_ui_->set_browser_back([this] { take_back_from_browser(); });
        blueprint_ui_->set_close([this] { request_window_close(); });
#if CALIPER_WITH_BUILDER
        blueprint_ui_->set_agent_settings(&agent_settings_);
#endif
        blueprint_ui_->feed(*blueprint_page_, *session_, chat_.get());
        blueprint_ui_->clear_page_items();
        if (blueprint_ui_->take_shot_request()) captures_.add(caliper_host::BlueprintUiDriver::kShotTicket);
        for (const std::string& line : blueprint_ui_->take_log()) caliper_host::StderrLine() << "[ui] " << line;
        if (blueprint_ui_->quit()) glfwSetWindowShouldClose(window_, GLFW_TRUE);
        if (blueprint_ui_->done() && blueprint_ui_->released()) {   // a last click is released first
            caliper_host::StderrLine() << "[ui] " << (blueprint_ui_->error().empty() ? "done" : "stopped: " + blueprint_ui_->error());
            blueprint_ui_.reset();
        }
    }

    // The picks and selections a person makes in the live views outside a
    // blueprint go to the agent's events.wait as events without a panel
    // (design/instruments.md, Event Feeds). Each attachment has a core of its
    // own, so the tap is set at each attach.
    void tap_live_events() {
#if CALIPER_WITH_BUILDER
        caliper_live_set_event_tap(live_.core(), [this](const caliper_live_views::LiveEvent& e) {
            caliper_builder::Session* s = session_->session();
            if (!s) return;
            caliper_builder::Event ev;
            ev.kind = std::strcmp(e.type, "pick") == 0 ? caliper_builder::EventKind::pick
                                                       : caliper_builder::EventKind::select;
            ev.view = e.view;
            ev.origin = "ui";
            ev.fields = nlohmann::json::parse(e.detail, nullptr, false);
            if (!ev.fields.is_object()) ev.fields = nlohmann::json::object();
            s->events().push(std::move(ev));
        });
#endif
    }

    // CALIPER_TEST_UI's steps on the blueprint page (live_ui_driver.h): a scene
    // panel of the open blueprint that draws its live scene, a pick or a drag in
    // it, and a long poll of events.wait that waits on the event ring.
    void give_ui_driver_blueprint_hooks() {
#if CALIPER_WITH_BUILDER
        caliper_live::UiDriver::BlueprintHooks h;
        h.scene_ready = [this](const std::string& id) { return scene_panel_ready(id); };
        h.scene_pick = [this](const std::string& id, float u, float v) {
            return scene_panel_ready(id) && blueprint_page_->pick_scene(id, u, v);
        };
        h.scene_probe = [this](const std::string& id, float rect[4], std::string* probe) {
            caliper_host::BlueprintPage::ScenePanelProbe p;
            if (!scene_panel_ready(id) || !blueprint_page_->scene_probe(id, &p)) return false;
            for (int i = 0; i < 4; ++i) rect[i] = p.rect[i];
            *probe = "scene " + std::to_string(p.scene_frames) + " programs " + std::to_string(p.program_frames) +
                     " step " + std::to_string(p.step) + " down " + (p.down ? "1" : "0") + " pick " +
                     (p.pick_pending ? "1" : "0") + " camera " + p.camera + " drawn " + p.drawn;
            return true;
        };
        h.platform_button = [this](int b, bool down, float x, float y) { platform_button(b, down, x, y); };
        h.long_poll_held = [this](const std::string& kind) {
            caliper_builder::Session* s = session_->session();
            if (!s) return false;
            if (kind.empty()) return s->events().waiting() > 0;
            const std::optional<caliper_builder::EventKind> k = caliper_builder::event_kind_from_name(kind);
            return k && s->events().waiting(k) > 0;
        };
        ui_driver_->set_blueprint_hooks(std::move(h));
#endif
    }

#if CALIPER_WITH_BUILDER
    bool scene_panel_ready(const std::string& id) {
        namespace blueprint = caliper_builder::blueprint;
        caliper_builder::Session* s = session_->session();
        CaliperCore* core = live_.core();
        if (page_ != AppPage::Blueprint || !s || !core) return false;
        const std::optional<caliper_builder::OpenBlueprint> open = s->open_blueprint();
        const blueprint::Panel* p = open ? open->blueprint.find_panel(id) : nullptr;
        if (!p || p->primitive != blueprint::Primitive::scene) return false;
        // A panel of entities draws its own scene, and another one the live scene that it binds.
        return blueprint_page_->scene_ready(id);
    }
#endif

    void feed_ui_driver() {
        ui_driver_->feed(live_.core(), live_.controls());
        for (const std::string& line : ui_driver_->take_log()) caliper_host::StderrLine() << "[ui] " << line;
        if (ui_driver_->done()) {
            caliper_host::StderrLine() << "[ui] " << (ui_driver_->error().empty() ? "done" : "stopped");
            ui_driver_.reset();
        }
    }

    void autoattach() {
        sessions_.refresh();
        const int i = sessions_.find_pid(autoattach_pid_);
        if (i < 0) return;
        const caliper_live::SessionEntry& e = sessions_.sessions()[(size_t)i];
        if (!caliper_live::can_attach(e)) return;
        autoattach_pid_ = 0;
        const std::string token = e.session;
        caliper_host::StderrLine() << "[autoattach] " << token;
        landing_.log("autoattach", token);
        if (!e.stream_url.empty()) attach_stream(e.stream_url);   // a caliper.serve() stream
        else attach_session(token);
    }

    // The attachment's transitions as Activity rows (and one stderr line
    // each, like [autoattach], for headless runs): attached; session ended
    // (the script exited or died, and the page keeps its last frames);
    // detached (Detach, another session attached, or quitting).
    void note_live_events() {
        using Event = caliper_live::Attachment::Event;
        for (const Event ev : live_.take_events()) {
            const std::string pid = "pid " + std::to_string(live_pid_);
            const char* what = "";
            switch (ev) {
                case Event::Attached:
                    what = "attached";
                    landing_.log(what, live_script_, pid);
                    tap_live_events();
                    break;
                case Event::Ended:
                    what = "session ended";
                    landing_.log(what, live_script_, pid + " exited; last frames kept");
                    if (page_ == AppPage::Live) set_live_title();
                    break;
                case Event::Detached:
                    what = "detached";
                    landing_.log(what, live_script_, pid);
                    live_url_.clear();
                    break;
            }
            caliper_host::StderrLine() << "[live] " << what << ": " << live_script_ << " (" << pid << ")";
        }
    }

    void sync_alive_host() {
#if CALIPER_WITH_BUILDER && defined(CALIPER_WITH_ALIVE) && CALIPER_WITH_ALIVE
        caliper_alive::AliveHostFrameInput in;
        in.steady_now_ns = caliper_alive::now_steady_ns();
        in.wall_now_ns = caliper_alive::now_wall_ns();
        in.renderer_name = renderer_ ? renderer_->name() : "";
        in.device = &caliper_host::device_info();
        in.workspace_dir = workspace_dir_;
        in.build_mode = (page_ == AppPage::Blueprint && blueprint_page_ && blueprint_page_->build_mode());
        // A remote producer is already up. No local launch or log belongs to this session.
        in.attached_managed_run_id = live_managed_run_;
        const bool external_stream =
            stream_demo_ ||
            (live_.attached() && !live_url_.empty() && live_managed_run_.empty() &&
             pending_demo_launch_id_.empty() && pending_demo_run_.empty() && !demo_open_inflight_);
        if (external_stream) {
            demo_launch_without_child_.reset();
        } else {
            in.app_launch_without_child.swap(demo_launch_without_child_);
            const bool run_launch_inflight = demo_launch_by_person_ && !demo_without_run_ &&
                (!pending_demo_launch_id_.empty() || !pending_demo_run_.empty());
            in.app_launch_inflight = run_launch_inflight;
            const bool select_run = !run_launch_inflight && !in.app_launch_without_child;

            auto is_ended_state = [](const std::string& state) {
                return state == "finished" || state == "exited" || state == "failed" || state == "stopped";
            };
            auto is_active_managed_run = [&](const caliper_builder::RunEntry& entry) {
                if (!entry.managed) return false;
                return entry.state == "starting" || entry.state == "running" ||
                       entry.state == "paused" || entry.state == "pausing" ||
                       entry.state == "stepping" ||
                       (entry.attached && !is_ended_state(entry.state));
            };

            // Prefer a newer starting managed run or an active attached managed run over an ended
            // live_managed_run_; otherwise select the newest active managed run, then fall back
            // to live_managed_run_ or the newest managed run when no launch is in flight.
            const caliper_builder::RunEntry* chosen_run = nullptr;
            if (!demo_launch_run_id_.empty() && select_run) {
                const auto it = std::find_if(demo_runs_cache_.begin(), demo_runs_cache_.end(),
                    [&](const auto& entry) { return entry.id == demo_launch_run_id_; });
                if (it != demo_runs_cache_.end()) chosen_run = &*it;
                in.app_launch_owns_managed_run = true;
                in.managed_run_id = demo_launch_run_id_;
                in.managed_run_state = chosen_run ? chosen_run->state : "starting";
                if (chosen_run && (is_ended_state(chosen_run->state) || chosen_run->id == live_managed_run_))
                    demo_launch_run_id_.clear();
            }
            const bool select_general_run = select_run && !in.app_launch_owns_managed_run;
            if (select_general_run && !live_managed_run_.empty()) {
                for (auto it = demo_runs_cache_.rbegin(); it != demo_runs_cache_.rend(); ++it) {
                    if (it->managed && it->state == "starting" && it->id != live_managed_run_) {
                        chosen_run = &*it;
                        break;
                    }
                }
                if (!chosen_run) {
                    for (auto it = demo_runs_cache_.rbegin(); it != demo_runs_cache_.rend(); ++it) {
                        if (it->id == live_managed_run_ && is_active_managed_run(*it)) {
                            chosen_run = &*it;
                            break;
                        }
                    }
                }
            }
            if (!chosen_run && select_general_run) {
                for (auto it = demo_runs_cache_.rbegin(); it != demo_runs_cache_.rend(); ++it) {
                    if (is_active_managed_run(*it)) {
                        chosen_run = &*it;
                        break;
                    }
                }
            }
            if (!chosen_run && select_general_run) {
                if (!live_managed_run_.empty()) {
                    for (auto it = demo_runs_cache_.rbegin(); it != demo_runs_cache_.rend(); ++it) {
                        if (it->managed && it->id == live_managed_run_) {
                            chosen_run = &*it;
                            break;
                        }
                    }
                }
                if (!chosen_run) {
                    for (auto it = demo_runs_cache_.rbegin(); it != demo_runs_cache_.rend(); ++it) {
                        if (it->managed) {
                            chosen_run = &*it;
                            break;
                        }
                    }
                }
            }
            if (chosen_run) {
                in.managed_run_id = chosen_run->id;
                in.managed_run_state = chosen_run->state;
                in.managed_run_error = chosen_run->error.value_or("");
            }
            if (!workspace_dir_.empty() && !in.managed_run_id.empty()) {
                in.load_log_path =
                    (std::filesystem::path(workspace_dir_) / "runs" / in.managed_run_id / "launch.tsv").string();
            }
            if (in.load_log_path.empty() && !run_launch_inflight && !in.app_launch_without_child) {
                if (const char* env_log = std::getenv(caliper_env::kLoadLog); env_log && *env_log) {
                    in.load_log_path = env_log;
                }
            }
        }

        in.live = &live_;
        in.live_url = live_url_;
        if (live_.attached() && !live_url_.empty())
            in.read_network_attachment(live_.core());
        in.session = (session_ && !session_->worker_busy()) ? session_->session() : nullptr;
        if (loader_) {
            in.tabs.reserve(static_cast<std::size_t>(loader_->count()));
            for (int i = 0; i < loader_->count(); ++i) {
                const auto& entry = loader_->at(i);
                const std::string tab_id = loader_->saved_id(entry);
                if (!tab_id.empty() && !entry.blueprint_path.empty()) {
                    in.tabs.push_back({tab_id, entry.blueprint_path});
                }
            }
        }
        in.active_tab_id = blueprint_page_ ? blueprint_page_->instrument_id() : std::string();
        in.program_statuses = program_host_.status();
        in.side_chat = chat_ ? caliper_host::chat_pane_chat(*chat_) : nullptr;
        caliper_alive::alive_host().sync(in);
#endif
    }

    void set_live_title() {
        std::string detail = live_script_ + " (pid " + std::to_string(live_pid_) + ")";
        if (live_.attached() && !live_.status().alive && !live_.status().pending)
            detail += " - session ended";
        glfwSetWindowTitle(window_, app_window_title(detail).c_str());
    }

    // The live page draws at up to 60 fps, like caliper-viewer's 60 Hz timer:
    // instead of drawing at the display's rate (120 Hz on ProMotion), the loop
    // waits out the rest of each 1/60 s for events, so attaching costs the
    // training script's GPU no more than the standalone viewer does.
    void wait_for_live_frame() {
        constexpr double kFrame = 1.0 / 60.0;
        const double next = live_frame_t_ + kFrame;
        // glfwWaitEventsTimeout dispatches callbacks during the wait. Leave events queued
        // until the renderer finishes its display wait and can consume them immediately.
        for (double t = glfwGetTime(); t < next; t = glfwGetTime())
            std::this_thread::sleep_for(std::chrono::duration<double>(next - t));
        live_frame_t_ = glfwGetTime();
    }

    // The live page: the session's views as windows on a docked desktop like
    // the instrument page's (they tile into the work area on first appearance
    // and can be moved, resized or docked; the layout persists in imgui.ini),
    // under the same page bar and status bar. Home goes to the landing with
    // the session still attached; Detach ends the attachment. Both act after
    // the frame.
    void draw_live_page() {
        const auto& st = live_.status();
        bool go_back = false;
        bool detach = false;
        // Dev hook: CALIPER_HOME_AFTER=<sec>, as on the instrument page: Home
        // once, N sec after the live page first opened; the session stays
        // attached, and the live page opened again (F5) stays.
        if (const char* ha = std::getenv(caliper_env::kHomeAfter)) {
            static double page_t0 = -1.0;
            static bool fired = false;
            if (page_t0 < 0) page_t0 = glfwGetTime();
            if (!fired && glfwGetTime() - page_t0 >= std::atof(ha)) go_back = fired = true;
        }

        // Page bar: Home, Detach, the script, then its state. The live
        // diamond is filled and breathes while the script runs and is
        // outlined once it has gone (SPEC §6.5); SESSION ENDED is in capitals,
        // in parchment, as the jobs tray writes FAILED (bronze stays for focus
        // and selection).
        if (caliper_host::begin_page_bar()) {
            if (sternbild::key_button("", "Home")) go_back = true;
            if (blueprint_ui_) blueprint_ui_->remember_page_item("page:home");
            if (sternbild::key_button("", "Detach")) detach = true;
            if (blueprint_ui_) blueprint_ui_->remember_page_item("page:detach");

            const bool show_chat = caliper_host::ChatPane::built();
#if CALIPER_WITH_BUILDER && defined(__APPLE__)
            const bool show_demo = can_open_live_mnist();
#else
            const bool show_demo = false;
#endif
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float chat_width = show_chat ? caliper_host::ChatPane::toggle_width() + gap : 0.0f;
            const float demo_width = show_demo ? sternbild::key_button_width("Open MNIST Demo") + gap : 0.0f;
            const char* state = st.alive ? (st.pending ? "waiting for the session to start" : "live")
                                         : "SESSION ENDED";
            const float status_width = ImGui::CalcTextSize(live_script_.c_str()).x + ImGui::CalcTextSize(state).x +
                (st.alive ? 0.0f : ImGui::CalcTextSize("the script has exited; its last frames stay").x) + 8.0f + 6.0f * gap;
            const float end = ImGui::GetWindowContentRegionMax().x - sternbild::metric::pad;
            const bool compact = ImGui::GetCursorPosX() + chat_width + demo_width + status_width > end;

            const auto draw_actions = [&](bool in_popup) {
#if CALIPER_WITH_BUILDER && defined(__APPLE__)
                if (show_demo) {
                    if (!compact) ImGui::Separator();
                    if (sternbild::word_button("Open MNIST Demo")) {
                        if (in_popup) ImGui::CloseCurrentPopup();
                        save_prompt_.ask("open MNIST", [this, session = st.session] {
                            pending_mnist_session_ = session;
                        });
                    }
                    if (blueprint_ui_) blueprint_ui_->remember_page_item("live:mnist");
                }
#endif
                if (show_chat) {
                    if (!compact && end - chat_width > ImGui::GetCursorPosX())
                        ImGui::SetCursorPosX(end - chat_width);
                    if (chat_->draw_toggle() && in_popup) ImGui::CloseCurrentPopup();
                    if (blueprint_ui_) blueprint_ui_->remember_page_item("page:chat");
                }
            };
            if (compact && ImGui::GetCursorPosX() + chat_width + demo_width > end) {
                if (sternbild::key_button("", "Actions")) ImGui::OpenPopup("Live actions");
                if (blueprint_ui_) blueprint_ui_->remember_page_item("page:actions");
                if (ImGui::BeginPopup("Live actions")) {
                    draw_actions(true);
                    ImGui::EndPopup();
                }
            } else if (compact) {
                draw_actions(false);
            }
            ImGui::Separator();
            ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::secondary);
            ImGui::TextUnformatted(live_script_.c_str());
            ImGui::PopStyleColor();
            ImGui::Separator();
            const bool running = st.alive && !st.pending;
            ImGui::Dummy(ImVec2(8.0f, ImGui::GetFrameHeight()));
            {
                const ImVec2 mn = ImGui::GetItemRectMin();
                const ImVec2 mx = ImGui::GetItemRectMax();
                const float phase = (float)std::fmod(ImGui::GetTime(), 2.4) / 2.4f;
                const float alpha = running ? 0.725f + 0.275f * std::cos(phase * 6.2831853f)
                                            : 1.0f;
                sternbild::diamond(ImGui::GetWindowDrawList(),
                                   ImVec2(std::floor((mn.x + mx.x) * 0.5f),
                                          std::floor((mn.y + mx.y) * 0.5f)),
                                   4.0f,
                                   sternbild::with_alpha(sternbild::col::parchment,
                                                         (int)(255.0f * alpha)),
                                   running);
            }
            if (st.pending && st.alive) {
                ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::secondary);
                ImGui::TextUnformatted("waiting for the session to start");
                ImGui::PopStyleColor();
            } else if (!st.alive) {
                ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::parchment);
                ImGui::TextUnformatted("SESSION ENDED");
                ImGui::PopStyleColor();
                ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::secondary);
                ImGui::TextUnformatted("the script has exited; its last frames stay");
                ImGui::PopStyleColor();
            } else {
                ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::secondary);
                ImGui::TextUnformatted("live");
                ImGui::PopStyleColor();
            }
            if (!compact) draw_actions(false);
            ImGui::EndMainMenuBar();
        }

        // The run bar (wire protocol 3.1) under the page bar, for a stream:
        // the run state, pause, resume and step, the script's parameters and
        // actions, and why they are off when they are.
        caliper_live::RunControls* rc = live_.controls();
        const caliper_live::ControlsLook look = house_controls_look();
        if (rc) {
            sternbild::control_bar_begin();
            caliper_live::draw_run_bar(*rc, look, ImGui::GetContentRegionAvail().x);
            sternbild::control_bar_end();
        }

        // Status bar: the machine, then the session's facts.
        sternbild::status_bar_begin();
        draw_host_status_items(renderer_->name());
        caliper_alive::draw_host_alive_status_items();
        {
            char text[64];
            std::snprintf(text, sizeof text, "pid %d", live_pid_);
            sternbild::status_item(text);
            std::snprintf(text, sizeof text, st.views == 1 ? "%d view" : "%d views", st.views);
            sternbild::status_item(text);
            if (st.fps > 0.0) {
                std::snprintf(text, sizeof text, "%.0f fps", st.fps);
                sternbild::status_item(text);
            }
            if (st.rtt_ms) {
                std::snprintf(text, sizeof text, "%.2f ms RTT", *st.rtt_ms);
                sternbild::status_item(text);
            } else if (st.latency_ms > 0.0) {
                std::snprintf(text, sizeof text, "%.0f ms to screen", st.latency_ms);
                sternbild::status_item(text);
            }
            if (!st.alive) sternbild::status_item("session ended");
        }
        sternbild::status_bar_end();
        jobs_tray_.draw();   // above the status bar while it is open
        chat_->draw_column();   // the side chat's column at the right, while open

        // Its own dock space id, so the instrument page's docked layout never
        // shows through on this page (and the reverse). The views tile the
        // work area the bars leave this frame.
        const ImRect area = caliper_host::work_area();
        caliper_host::dock_space_over_work_area(ImGui::GetID("caliper_live_dockspace"),
                                                ImGuiDockNodeFlags_PassthruCentralNode);
        // The selection's details take a pane at the right edge while a
        // selection has them; the views tile what is left.
        float views_w = area.GetWidth();
        if (rc && rc->details()) {
            const float pane_w = std::floor(std::min(380.0f, area.GetWidth() * 0.4f));
            views_w -= pane_w;
            ImGui::SetNextWindowPos(ImVec2(area.Min.x + views_w, area.Min.y));
            ImGui::SetNextWindowSize(ImVec2(pane_w, area.GetHeight()));
            const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                           ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                                           ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoSavedSettings;
            if (ImGui::Begin("##caliper_live_selection", nullptr, flags)) {
                const caliper_live::LinkedSelection* sel = rc->details();
                sternbild::pane_header("Selection", sel->space.c_str(), nullptr, false);
                caliper_live::draw_selection_details(*rc, look);
            }
            ImGui::End();
        }
        live_.draw(area.Min.x, area.Min.y, views_w, area.GetHeight(),
                   ImGui::GetIO().DisplayFramebufferScale.x);
        caliper_alive::draw_host_launch_log_overlay(area);

        if (detach) pending_detach_ = true;
        else if (go_back) pending_live_home_ = true;
    }

    // A failed job (JobView::failed) is kept by the tray until the user
    // clears finished jobs, and written to Activity once. The job system's
    // own entry does not last that long: going Home joins the instrument's jobs
    // and drops every entry, and a failed instrument job is what quarantines
    // its instrument and sends the host Home. Job ids never repeat.
    void note_failed_jobs(const std::vector<caliper_host::JobSystem::JobView>& views) {
        jobs_tray_.note_failures(views, [this](const caliper_host::JobsTray::Failure& f) {
            landing_.log("job failed", f.label, f.reason);
        });
    }

    // One Activity line per instrument directory scanned, the path written from
    // the home folder ("~/...") so the OBJECT column shows the part that
    // differs between the two scan locations.
    void log_scan(const std::string& dir, int added) {
        landing_.log("scanned", home_relative(dir),
                     std::to_string(added) + (added == 1 ? " instrument" : " instruments"));
    }

    // `path` relative to the workspace when it is in it, such as
    // instruments/run42-dashboard/run42-dashboard.blueprint.toml; otherwise as
    // home_relative() writes it.
    std::string workspace_relative(const std::string& path) const {
        namespace fs = std::filesystem;
        if (!workspace_dir_.empty()) {
            std::error_code ec;
            for (const bool canonical : {false, true}) {
                const fs::path p = canonical ? fs::weakly_canonical(path, ec) : fs::path(path);
                const fs::path w = canonical ? fs::weakly_canonical(workspace_dir_, ec) : fs::path(workspace_dir_);
                if (ec) break;
                const fs::path rel = p.lexically_relative(w);
                if (!rel.empty() && *rel.begin() != "..") return rel.generic_string();
            }
        }
        return home_relative(path);
    }

    // `path` with the user's home folder written as "~"; unchanged when it is
    // not under home or home is unknown.
    static std::string home_relative(const std::string& path) {
#ifdef _WIN32
        const char* home = std::getenv("USERPROFILE");
#else
        const char* home = std::getenv("HOME");
#endif
        if (!home || !*home) return path;
        std::string h = home;
        while (h.size() > 1 && (h.back() == '/' || h.back() == '\\')) h.pop_back();
        if (path.compare(0, h.size(), h) != 0) return path;
        if (path.size() == h.size()) return "~";
        const char next = path[h.size()];
        if (next != '/' && next != '\\') return path;   // "/Users/namex" is not home
        return "~" + path.substr(h.size());
    }

    // Creates the GLFW window with the renderer's hints and starts the
    // renderer on it; false when either fails (window_ says which).
    bool create_window_and_init(int ww, int wh) {
        glfwDefaultWindowHints();
        renderer_->window_hints();
        if (hidden_) {
            // Never shown, never focused (GLFW shows and focuses a window at
            // creation only when it is visible).
            glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
            glfwWindowHint(GLFW_FOCUSED, GLFW_FALSE);
            glfwWindowHint(GLFW_FOCUS_ON_SHOW, GLFW_FALSE);
        }
        window_ = glfwCreateWindow(ww, wh, app_window_title().c_str(), nullptr, nullptr);
        if (!window_) return false;
        // Files dropped on the window (the Finder, a file manager) are
        // imported into the workspace by the blueprint page's builder.
        glfwSetWindowUserPointer(window_, this);
        glfwSetDropCallback(window_, [](GLFWwindow* w, int count, const char** paths) {
            auto* app = static_cast<CaliperApp*>(glfwGetWindowUserPointer(w));
            if (!app || count <= 0) return;
            std::vector<std::string> list;
            for (int i = 0; i < count && i < 256; ++i)
                if (paths[i] && *paths[i]) list.emplace_back(paths[i]);
            app->on_drop(std::move(list));
        });
        // The close button and ⌘Q: "Save changes to <name>?" first when the
        // open blueprint has unsaved changes (on_close_request).
        glfwSetWindowCloseCallback(window_, [](GLFWwindow* w) {
            if (auto* app = static_cast<CaliperApp*>(glfwGetWindowUserPointer(w))) app->on_close_request();
        });
        // A press at the pointer's place, on macOS only: GLFW's macOS backend gives a mouse press without the
        // place of its event (cocoa_window.m, mouseDown:), and the window gets no cursor moves
        // while it is not the key window or while moves do not reach it, so ImGui would put the
        // press at the last place it was given, often hundreds of points away, and the drag's
        // first move would then carry that whole distance in one frame. The pointer's place goes
        // to ImGui first: ImGui's GLFW backend (installed by the renderer below) calls the
        // callback it finds here before it adds the button.
#ifdef __APPLE__
        glfwSetMouseButtonCallback(window_, [](GLFWwindow* w, int, int action, int) {
            auto* app = static_cast<CaliperApp*>(glfwGetWindowUserPointer(w));
            if (action != GLFW_PRESS || !app || !ImGui::GetCurrentContext()) return;
            double x = 0.0, y = 0.0;
            if (app->press_at_valid_) {
                x = app->press_at_[0];
                y = app->press_at_[1];
            } else {
                glfwGetCursorPos(w, &x, &y);
            }
            ImGui::GetIO().AddMousePosEvent(float(x), float(y));
        });
#endif
        if (!renderer_->init(window_)) return false;
        caliper_host::mouse_latency_start(window_);
        return true;
    }

    std::vector<std::string> instrument_dirs_;  // --instruments, in order
    bool hidden_ = false;                       // --hidden: the window is never shown
    caliper_host::DesktopSettings desktop_settings_;
#if !CALIPER_WITH_BUILDER
    std::string desktop_settings_note_;
#endif
    WindowPointer pointer_;
    GLFWwindow* window_ = nullptr;
    std::unique_ptr<caliper_host::HostRenderer> renderer_;
    AppPage page_ = AppPage::Landing;
    LandingScreen landing_;
    std::unique_ptr<caliper_host::InstrumentLoader> loader_ =
        std::make_unique<caliper_host::InstrumentLoader>(caliper_host::host_caps(),
                                                         caliper::app_data_path("data"));
    int active_instrument_ = -1;
    int pending_home_ = -1;   // instrument idx awaiting post-render teardown (Home)
    double last_frame_time_ = 0.0;
    caliper_host::JobsTray jobs_tray_;      // every page; failures kept until cleared
    caliper_host::InstrumentPage page_view_;  // the instrument page: bars, dock space, instrument
    bool popup_open_prev_ = false;    // a popup was open at the end of last frame
    // F4 Attach to process: the live sessions the landing lists, the one
    // attached session (hosted core) and what Activity names it by.
    caliper_live::SessionList sessions_;
    caliper_live::Attachment live_;
    caliper_live::AttachmentRunLink run_link_{live_};   // the session's run control acts through it
    std::string live_script_;
    int32_t live_pid_ = 0;
    bool pending_live_home_ = false;  // Home from the live page: the landing after render
    bool pending_detach_ = false;     // Detach on the live page: detach after render
    std::string live_url_;            // the attached stream's link (attach_stream), "" otherwise
    std::unique_ptr<caliper_host::BlueprintPage> blueprint_page_ =
        std::make_unique<caliper_host::BlueprintPage>();  // the session's open blueprint (instrument.open)
    caliper_host::AppProviders providers_;  // live views, feed channels and metrics as catalog sources
    std::unique_ptr<caliper_host::ApprovalTray> approvals_ =
        std::make_unique<caliper_host::ApprovalTray>();  // the agents' requests that wait for the person
    caliper_host::SavePrompt save_prompt_;  // "Save changes to <name>?" before the person's replacement or quit
    bool quit_confirmed_ = false;           // the person answered the close's question
    std::unique_ptr<caliper_host::ChatPane> chat_ =
        std::make_unique<caliper_host::ChatPane>();      // the side chat, on the blueprint and live pages
#if CALIPER_WITH_BUILDER
    std::unique_ptr<caliper_runner::ModelRunner> runner_;   // the managed runs (design/hosted-runs.md)
    caliper_builder::Session* runner_session_ = nullptr;    // the session that holds its run sources
    caliper_host::AgentSettings agent_settings_;   // the widget agent's settings, a popup over any page
    caliper_live::AppProgramHost program_host_;    // the open blueprint's programs in the attached script
    caliper_live::AttachmentProgramLink program_link_{live_};
    std::vector<caliper_host::BuiltInDemo> external_demos_;
    std::optional<caliper_host::BuiltInDemo> active_demo_;
    caliper_builder::blueprint::Blueprint demo_capture_;
    std::set<std::string> demo_forks_attempted_;
    std::string pending_demo_run_;
    std::string demo_launch_run_id_;
    std::optional<std::string> demo_launch_without_child_;
    bool pending_mnist_script_run_ = false;
    // The browser waits for this exact launch. An empty ID means the action has not reached the runner.
    std::optional<std::string> page_run_again_;
    bool page_run_again_failed_ = false;
    std::vector<caliper_builder::RunEntry> demo_runs_cache_;
    std::string live_managed_run_;   // existing runner ID for the current attachment
    std::string home_instrument_title_;   // last instrument shown in this workspace
    bool demo_launch_by_person_ = false;   // the launch that set pending_demo_run_ was the person's own action
    mutable caliper_host::DemoScriptCheck demo_script_check_;
    double demo_refresh_at_ = 0;
    std::vector<caliper_host::BuiltInDemo> builtin_demos_;  // discovered from shipped_examples_dir()
    std::map<std::string, DemoFeatureProbe> demo_feature_probes_;  // keyed by external runner Python path
    std::map<std::string, std::string> demo_active_pythons_;       // keyed by demo.id
    int demo_agent_revision_ = -1;                          // agent_settings_.revision() when last checked
#endif
    std::string pending_demo_instrument_;
    std::string pending_demo_launch_id_;                    // built-in demo id to launch after save prompt
    bool pending_mnist_script_launch_ = false;
    // The start screen's recent projects (pages/recent_projects.h), in
    // recent-projects.json in the app-data folder, and a folder that Open
    // Project or New Project opens as the workspace once the save prompt has
    // answered, with what opened it ("Open Project", "New Project").
    caliper_host::RecentProjects recent_projects_;
    std::unique_ptr<RecentUpdates> recent_updates_;
    caliper_host::FolderChooser folder_chooser_;   // the start screen's folder chooser (folder_picker.h)
    caliper_host::LaunchChoice launch_;            // the workspace at launch (choose_launch_workspace)
    bool demo_without_run_ = false;                // a demo reopened at launch: its run does not start
    std::string recorded_project_;      // the workspace last put on the list (or found to be a demo's)
#if CALIPER_WITH_BUILDER
    std::optional<caliper_host::StreamAttachRequest> pending_stream_;
    std::string pending_mnist_session_;
    bool stream_demo_ = false;  // the external trainer owns the run until detach
#endif
    std::string pending_project_;
    std::string pending_project_from_;
    bool demo_open_inflight_ = false;                       // demo instrument.open is queued or awaiting take_open()
    caliper_host::CommandLine cl_;          // for starting Caliper API later, for the chat
    bool api_started_here_ = false;         // the app started the API without --api (api_for())
    bool api_for_chat_ = false;             // ... and the side chat's agent uses it
    bool api_for_browser_ = false;          // ... and Open in browser gave its link out
    // The instrument an agent opened while a library instrument's page showed,
    // which that page's status bar names (note_agent_blueprint()); "" for none.
    std::string agent_blueprint_note_;

    // The API's address as the status bar and Activity show it: 127.0.0.1:<port>.
    std::string api_address() const {
        const std::string url = api_.url();   // http://127.0.0.1:<port>/v0
        const size_t a = url.find("://");
        if (a == std::string::npos) return url;
        const size_t b = url.find('/', a + 3);
        return url.substr(a + 3, b == std::string::npos ? std::string::npos : b - a - 3);
    }
    bool pending_blueprint_home_ = false;  // Home on the blueprint page: leave after render
    std::string workspace_dir_;       // the session's workspace, whose blueprint-based instruments are listed
    std::string pending_blueprint_open_;   // a workspace blueprint-based instrument to open once the session is open
    caliper_api::CommandSource pending_blueprint_source_{"ui"};
    bool pending_mnist_script_open_ = false;   // the queued instrument.open belongs to the hidden script's initial launch
    bool mnist_script_open_inflight_ = false;  // ownership of the submitted instrument.open until its answer
    std::vector<std::vector<std::string>> pending_drops_;   // files dropped on the window, in order
    bool new_requested_ = false;      // a new blueprint waits for the session
    bool new_pending_ = false;        // its blueprint.new is in the queue
    bool drop_new_asked_ = false;     // the first pending drop asked for a new blueprint
    std::string drop_new_error_;      // why that blueprint.new failed, for the drop's refusal
    std::string pending_new_title_;
    std::string blueprint_entry_;          // the manifest id of the blueprint-based instrument the page shows, or ""
    uint64_t instruments_saved_ = 0;  // AppSession::instruments_saved() when last listed
    caliper_host::AppApi api_;        // Caliper API (--api); not running without it
    caliper_host::WindowCaptures captures_;   // the API's and the session's captures of the window's frame
    std::unique_ptr<caliper_host::AppSession> session_ =
        std::make_unique<caliper_host::AppSession>();       // the builder session of the workspace
    double live_frame_t_ = 0.0;       // start of the live page's current frame
    bool press_at_valid_ = false;     // a UI driver's press gives the pointer's place (platform_button())
    double press_at_[2] = {0.0, 0.0};
    // CALIPER_FRAME_LOG (log_frame()): the log, this frame's measured waits, and what the last
    // line said of its scene panel.
    caliper_host::FrameLog frame_log_;
    std::filesystem::path pen_dir_;
    struct FrameTimes {
        double top = 0.0, wait_ms = 0.0, poll_ms = 0.0;
        const char* wait = "none";
        std::int64_t input_ns = 0, cpu_us = -1;
        std::string phase, image, pen;
    } frame_times_;
    double last_frame_top_ = -1.0;
    unsigned long long frame_no_ = 0;
    std::string log_panel_;
    std::uint64_t log_scene_frames_ = 0;
    int autoattach_pid_ = 0;          // CALIPER_AUTOATTACH, until attached
    std::unique_ptr<caliper_live::UiDriver> ui_driver_;   // CALIPER_TEST_UI with --hidden
    std::unique_ptr<caliper_host::BlueprintUiDriver> blueprint_ui_;   // CALIPER_TEST_BLUEPRINT_UI with --hidden
    bool chromeless_ = false;         // CALIPER_CHROMELESS=1: instrument page without bars
};

int main(int argc, char** argv) {
    // The command line is read before anything opens a window.
    caliper_host::CommandLine cl = caliper_host::parse_command_line(argc, argv);
    if (!cl.error.empty()) {
        std::fprintf(stderr, "caliper: %s\n%s", cl.error.c_str(),
                     caliper_host::usage_text());
        return 2;
    }
    using Command = caliper_host::CommandLine::Command;
    if (cl.command == Command::Help) {
        std::fputs(caliper_host::usage_text(), stdout);
        return 0;
    }
#ifdef _WIN32
    // What the Windows build refuses for now (host_cli.h), before anything
    // starts. CALIPER_API, a setting rather than this command line's request,
    // is said to be ignored, and the app starts without the API.
    if (const char* what = caliper_host::windows_unavailable(cl)) {
        std::fprintf(stderr, "caliper: %s\n", caliper_host::windows_unavailable_message(what).c_str());
        return 1;
    }
    if (const char* v = std::getenv(caliper_env::kApi); v && std::strcmp(v, "1") == 0) {
        const std::string api_name(caliper_names::kProductHttpApiTitle);
        std::fprintf(stderr, "caliper: %s is ignored: %s\n", caliper_env::kApi,
                     caliper_host::windows_unavailable_message(api_name.c_str()).c_str());
    }
#endif
    if (cl.command == Command::Shot) {
        // The instrument page drawn into an offscreen canvas and written as a
        // PNG (host/app/shot.h). No window, no GLFW, no Dock icon.
        return caliper_host::run_shot(cl);
    }
    if (cl.command != Command::Run && cl.command != Command::Dev) {
        // A subcommand runs and exits here; the app never starts, and no
        // store opens. Only install writes, and only to the user instruments
        // folder; the others create nothing in the app-data folder.
        const bool reads_instruments = cl.command == Command::List ||
                                       cl.command == Command::Check ||
                                       cl.command == Command::Install ||
                                       cl.command == Command::Build;
        caliper_host::CliContext ctx;
        ctx.caps = caliper_host::host_caps();
        ctx.sdk_version = caliper_host::host_sdk_version();
        if (reads_instruments) {
            ctx.user_dir = caliper::user_instruments_dir();
            ctx.shipped_dir = caliper::shipped_instruments_dir();
            // Read only: nothing is created in the app-data folder.
            ctx.data_root =
                (std::filesystem::path(caliper::app_data_location()) / "data").string();
        }
        ctx.instrument_path_env = std::getenv(caliper_env::kInstrumentPath);
        if (cl.command == Command::List)   // the blueprint-based instruments the app would list
            ctx.workspace_dir =
                caliper_host::workspace_choice(cl, std::getenv(caliper_env::kWorkspace), caliper::default_workspace_dir()).dir;
        ctx.exe_dir = caliper::executable_dir();   // build: the SDK may be installed beside it
        ctx.input = &std::cin;
#ifdef _WIN32
        ctx.input_is_tty = _isatty(_fileno(stdin)) != 0;
#else
        ctx.input_is_tty = ::isatty(STDIN_FILENO) != 0;
#endif
        if (cl.command == Command::Serve) {
            // Producers on this machine find the hub here (0600, removed on exit).
            const char* hub_file = std::getenv(caliper_env::kHubFile);
            ctx.hub_file = hub_file && *hub_file ? std::string(hub_file)
                                                 : caliper::app_data_path("hub.json");
        }
        return caliper_host::run_subcommand(cl, ctx, std::cout, std::cerr);
    }
    if (cl.command == Command::Dev) {
        std::error_code ec;
        if (!std::filesystem::is_directory(cl.instrument_dirs.front(), ec)) {
            std::fprintf(stderr, "caliper: not a folder: %s\n",
                         cl.instrument_dirs.front().c_str());
            return 1;
        }
    }

#ifndef _WIN32
    if (cl.url == "-") {
#ifdef __APPLE__
        if (::isatty(STDIN_FILENO)) {
            std::fputs("caliper: --url - needs a pipe or redirected stdin\n", stderr);
            return 2;
        }
        const auto invalid_link = [] {
            std::fputs("caliper: --url - needs a valid stream link on stdin\n", stderr);
            return 2;
        };
        std::string line;
        if (!std::getline(std::cin, line)) return invalid_link();
        const auto first = line.find_first_not_of(" \t");
        const auto last = line.find_last_not_of(" \t\r");
        if (last == std::string::npos || first > last ||
            std::any_of(line.begin() + first, line.begin() + last + 1,
                        [](unsigned char c) { return c < ' ' || c > '~'; }))
            return invalid_link();
        caliper_live::StreamUrl link;
        std::string error;
        // The validator can quote parts of invalid input. Keep its error private.
        if (!caliper_live::parse_stream_url(line, &link, &error)) return invalid_link();
        // Use the canonical URL so attach logs only a validated endpoint.
        cl.url = std::move(link.ws_url);
        if (!link.session.empty()) cl.url += "&session=" + link.session;
#else
        std::fputs("caliper: attaching to a stream from stdin requires macOS\n", stderr);
        return 1;
#endif
    }
#endif

    std::cout << "=== " << caliper_names::kProductAppTitle << " ===" << std::endl;

    // --hidden or CALIPER_HIDDEN=1: the real app with its window never shown,
    // a testing aid, which never uses your own app-data folder: without
    // CALIPER_DATA_DIR it stops at the first lookup (app_paths.h, THE GUARD).
    const char* hidden_env = std::getenv(caliper_env::kHidden);
    const bool hidden = cl.hidden || (hidden_env && std::strcmp(hidden_env, "1") == 0);
    if (hidden) {
        static const std::string hidden_env_guard =
            std::string("the hidden app (") + caliper_env::kHidden + "=1)";
        caliper::app_data_guard(cl.hidden ? "the hidden app (--hidden)" : hidden_env_guard.c_str());
    }
    const caliper_host::LoginShellResult shell_env = caliper_host::load_login_shell_environment();
    if (shell_env.ran && !shell_env.ok) {
        std::fprintf(stderr, "caliper: login shell environment skipped (%s)\n", shell_env.error.c_str());
    }
    CaliperApp app(cl.instrument_dirs, hidden);
    app.choose_launch_workspace(cl);
    // initialize() prints its own refusal, such as the renderer's.
    if (!app.initialize()) return 1;
    void (*old_int)(int) = SIG_DFL;
    if (hidden) old_int = std::signal(SIGINT, caliper_app_on_signal);
    const auto old_term = std::signal(SIGTERM, caliper_app_on_signal);
    app.start_session(cl);
    if (caliper_host::api_wanted(cl)) app.start_api(cl);
    if (!cl.url.empty()) app.attach_at_start(cl.url);

    app.run();
    app.cleanup();
    std::signal(SIGTERM, old_term);
    if (hidden) std::signal(SIGINT, old_int);
    return 0;
}
