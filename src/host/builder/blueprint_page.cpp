// The blueprint page of the app and of `caliper shot` (blueprint_page.h).
#include "builder/blueprint_page.h"

#include "builder/app_session.h"

#include "builder/chat_pane.h"

#if CALIPER_WITH_BUILDER
#include "../../caliper_codes.gen.h"
#include "builder/agent_settings.h"
#include "builder/builder_pane.h"
#include "builder/panel_renderer.h"
#include "builder/save_prompt.h"
#include "builder/blueprint_page_layout.h"
#include "builder/widget_app.h"
#include "builder/widget_surface.h"
#include "instrument_blueprint.h"
#include "blueprint_runtime/blueprint_annotations.h"
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "blueprint_runtime/stroke_evidence.h"
#include "live/camera_drag.h"   // a right click on a camera's picture is a click as the camera decides it
#include "live/live_scene.h"   // camera.get and camera.set read and move a panel's scene view
#include "export_service.h"     // export_encode_png
#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
#endif
#include "pages/loading_run.h"
#include "pages/load_frame.h"
#include "pages/view_loading.h"
#include "pages/project_loading.h"
#include "pages/instrument_page.h"      // begin_page_bar, JobsTray
#include "pages/landing_screen.h"   // draw_host_status_items
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/work_area.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_piece_input.h"
#include "alive/alive_host.h"

#include <caliper_builder/commands/command.h>
#include <caliper_builder/session/context_bundle.h>
#include <caliper_builder/session/evaluation_scope.h>
#include <caliper_builder/session/session.h>

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <future>
#include <map>
#include <optional>
#include <vector>
#endif

namespace caliper_host {

#if CALIPER_WITH_BUILDER

namespace cb = caliper_builder;

namespace {

// The label of Open in browser in the page bar, and what the page says of it while the
// open blueprint has unsaved changes.
constexpr const char* kBrowserLabel = "Open in browser";
constexpr const char* kNewInstrumentLabel = "New Instrument";
#ifdef __APPLE__
constexpr const char* kNewInstrumentKey = "F3";
#else
constexpr const char* kNewInstrumentKey = "";
#endif
constexpr const char* kCommandPrompt = "\xe2\x80\xba";
constexpr float kCommandWidth = 240.0f;

bool any_popup_open() {
    return ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
}
constexpr const char* kRunAgainLabel = "Run Again";
constexpr const char* kBrowserNote = "the browser shows the saved instrument";

// The data of the open blueprint's panels through the session, kept off the
// session while its worker runs a long command (AppSession::worker_busy()):
// the worker holds the registry's and the store's locks, and only the frame
// thread starts a worker, so within a frame "busy" can only turn into "done".
class PageSource final : public BlueprintPanelSource {
public:
    PageSource(cb::Session& session, const AppSession& app) : session_(session), inner_(session), app_(app) {}

    cb::PanelData resolve(const cb::blueprint::Blueprint& blueprint, std::string_view panel_id) override {
        if (app_.worker_busy()) {
            missed_ = true;
            cb::PanelData d;
            d.panel = std::string(panel_id);
            d.error = cb::Error(caliper_codes::kResolveBusy, "A loader is running; the panel is resolved when it is done.",
                                "worker");
            return d;
        }
        const auto displayed = session_.displayed_open_blueprint();
        if (displayed && displayed->blueprint == blueprint) return session_.resolve_displayed(panel_id);
        return inner_.resolve(blueprint, panel_id);
    }

    cb::DataSources* frame_sources() override {
        return frame_held() ? nullptr : inner_.frame_sources();
    }

    bool frame_held() const override { return app_.worker_busy(); }

    // A panel's served generation (live views, feed channels, metrics), the
    // last one read while a worker runs, so that a frame never waits on it.
    uint64_t generation(const cb::blueprint::Blueprint& blueprint, std::string_view panel_id) override {
        std::string id(panel_id);
        if (app_.worker_busy()) {
            const auto it = generations_.find(id);
            return it == generations_.end() ? 0 : it->second;
        }
        const uint64_t g = inner_.generation(blueprint, panel_id);
        generations_[std::move(id)] = g;
        return g;
    }

    // The catalog's revision, read only while no worker runs, plus one for
    // each stretch in which a panel could not be resolved because one did, so
    // that those panels are resolved once it is done. Both only grow.
    uint64_t revision() const override {
        if (!app_.worker_busy()) {
            catalog_ = session_.catalog().revision();
            if (missed_) {
                missed_ = false;
                ++retries_;
            }
        }
        return catalog_ + retries_;
    }

private:
    cb::Session& session_;
    SessionPanelSource inner_;
    const AppSession& app_;
    mutable uint64_t catalog_ = 0;
    mutable uint64_t retries_ = 0;
    mutable bool missed_ = false;
    std::map<std::string, uint64_t> generations_;
};

// panel.render through the runtime's offscreen renderer. A scene panel with entities draws its
// scene alone, as the page opens it (its starting camera and the box fit), into a scene view on
// the device of an offscreen canvas of its own.
class PanelRenderOffscreen final : public PanelRenderSeam {
public:
    explicit PanelRenderOffscreen(std::function<cb::Session*()> session) : session_(std::move(session)) {}
    cb::CommandOutput render_panel(const cb::blueprint::Blueprint& blueprint, const cb::PanelData& data, int width,
                                   int height) override {
        cb::Session* s = session_ ? session_() : nullptr;
        renderer_.set_instrument_state(s ? &s->values() : nullptr, s ? &s->history() : nullptr,
                                       s ? &s->data_sources() : nullptr);
        renderer_.set_workspace(s ? s->workspace() : std::string());
        const cb::blueprint::Panel* p = blueprint.find_panel(data.panel);
        if (p && p->primitive == cb::blueprint::Primitive::scene && !p->entities.empty())
            return render_entities(*p, data, width, height);
        return panel_render_output(renderer_.render_panel(blueprint, data, width, height));
    }
    cb::CommandOutput check_blueprint(const cb::blueprint::Blueprint& blueprint, const std::vector<cb::PanelData>& panels,
                                      int width, int height) override {
        return check_blueprint(blueprint, panels, width, height, cb::BlueprintCheckOptions{});
    }
    cb::CommandOutput check_blueprint(const cb::blueprint::Blueprint& blueprint, const std::vector<cb::PanelData>& panels,
                                      int width, int height, const cb::BlueprintCheckOptions& options) override {
        cb::Session* s = session_ ? session_() : nullptr;
        renderer_.set_instrument_state(s ? &s->values() : nullptr, s ? &s->history() : nullptr,
                                       s ? &s->data_sources() : nullptr);
        renderer_.set_workspace(s ? s->workspace() : std::string());
        return blueprint_check_output(renderer_.check_blueprint(blueprint, panels, width, height, options));
    }

private:
    cb::CommandOutput render_entities(const cb::blueprint::Panel& panel, const cb::PanelData& data, int width,
                                      int height) {
        auto refuse = [](const std::string& why) {
            return cb::CommandOutput::fail(cb::Error(caliper_codes::kPanelRenderFailed, why));
        };
#if !defined(__APPLE__)
        (void)panel;
        (void)data;
        (void)width;
        (void)height;
        return refuse("The scene of entities draws off screen only with the Metal renderer for now.");
#else
        std::string why;
        if (!canvas_) canvas_ = BlueprintOffscreen::create(64, 64, 1.0f, &why);
        if (!canvas_ || !canvas_->native_device()) return refuse("The scene cannot be drawn off screen: " + why + ".");
        auto gfx = caliper_gfx::make_metal_backend(canvas_->native_device(), canvas_->native_queue());
        if (!gfx) return refuse("The scene cannot be drawn off screen: no Metal backend.");
        caliper_live_views::SceneView view(*gfx, caliper_gfx::shaders::kMetalPrograms);
        if (!view.init(&why)) return refuse("The scene cannot be drawn off screen: " + why + ".");
        view.set_box_fit(true);
        view.set_starting(blueprint_starting_camera(panel));
        std::vector<std::string> drawn;
        const EntityScene scene = build_entity_scene(panel, data);
        apply_entity_scene(view, scene, &drawn);
        // The panel's markers and planes at the session's values; their texts need the page's
        // overlay, which an offscreen scene does not draw.
        BlueprintLiveHost host;
        cb::Session* s = session_ ? session_() : nullptr;
        host.values = s ? &s->values() : nullptr;
        host.history = s ? &s->history() : nullptr;
        std::vector<std::string> marks;
        apply_annotation_marks(view, scene, scene_annotation_marks(panel, host), &marks);
        std::vector<uint8_t> rgba;
        if (!view.render(uint32_t(width), uint32_t(height), 1.0f, 0xff161616u, &why) || !view.read_pixels(&rgba, &why))
            return refuse("The scene could not be drawn: " + why + ".");
        PanelPng png;
        png.width = width;
        png.height = height;
        if (!export_encode_png(rgba.data(), uint32_t(width), uint32_t(height), &png.png))
            return refuse("The panel's image could not be encoded as PNG.");
        return panel_render_output(png);
#endif
    }

    std::function<cb::Session*()> session_;
    OffscreenPanelRenderer renderer_;
    std::unique_ptr<BlueprintOffscreen> canvas_;   // its device draws the scenes of entities
};

// The folder's own name, which the status bar shows for the workspace.
std::string folder_name(const std::string& path) {
    std::filesystem::path p(path);
    if (!p.has_filename()) p = p.parent_path();
    const std::string name = p.filename().string();
    return name.empty() ? path : name;
}

}  // namespace

struct BlueprintPage::Impl {
    explicit Impl(bool live_pieces) : runtime(std::make_unique<BlueprintRuntime>(*textures, live_pieces)) {}

    std::unique_ptr<BlueprintTextures> textures = std::make_unique<BlueprintTextures>();
    std::unique_ptr<BlueprintRuntime> runtime;
    // The session whose page.snapshot reads the runtime's refusals (Session::set_page_notices).
    cb::Session* notices_session = nullptr;
    ~Impl() {
        if (notices_session && app && app->session() == notices_session) notices_session->set_page_notices(nullptr);
    }
    std::unique_ptr<PageSource> source;
    cb::Session* bound = nullptr;   // the session `source` reads

    // A command that a piece sent, until the queue completes its result: the frame thread looks at
    // each one once a frame without waiting, and the runtime shows a refusal in the panel's notice.
    struct PieceCommand {
        std::string panel, name;
        std::uint64_t generation = 0;
        std::shared_future<cb::CommandResult> result;
        bool combined = false;
        std::string evaluation_lane;
        cb::CommandInvocation poll;
        stroke::Receipt receipt;
    };
    std::vector<PieceCommand> piece_commands;
    void note_piece_commands(cb::Session& session, bool linked = false) {
        for (auto it = piece_commands.begin(); it != piece_commands.end();) {
            if (bool(it->receipt) != linked) {
                ++it;
                continue;
            }
            const auto state = stroke::Controller::command_state(*runtime, it->poll, it->receipt, it->generation);
            // A retired display cannot receive a notice. Its original
            // request still needs the terminal poll on this attachment.
            if (state == stroke::CommandState::retired && (!it->combined || !session.run_control() ||
                session.run_control()->control_session() != it->poll.evaluation_attachment ||
                session.history().run() != it->poll.evaluation_run)) {
                it = piece_commands.erase(it);
                continue;
            }
            if (it->result.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                ++it;
                continue;
            }
            const auto& result = it->result.get();
            if (!it->evaluation_lane.empty() && stroke::advance_evaluation(it->poll, it->receipt, result)) {
                it->result = session.queue().submit(it->poll, cb::SubmitOptions{false});
                ++it;
                continue;
            }
            // The combined watch owns its notice. The terminal poll still updates its receipt.
            if (state == stroke::CommandState::current && !it->combined)
                runtime->note_command_result(it->panel, it->name, result, it->generation);
            it = piece_commands.erase(it);
        }
    }

    uint64_t opens_taken = 0;               // AppSession::blueprints_opened() at the last take_open()
    uint64_t agent_opens_taken = 0;         // AppSession::agent_blueprints_opened() then
    bool opened_by_agent = false;           // every open the last take_open() took was an agent's
    std::optional<uint64_t> journal_read;   // AppSession::journaled() when the open blueprint was last read
    std::optional<uint64_t> opens_read;     // AppSession::blueprints_opened() when the open blueprint was last read

    std::string title;
    std::string instrument_id;
    std::string workspace;
    size_t panels = 0, sources = 0;
    bool has_blueprint = false;
    bool dirty = false;
    bool restore_loading = false;
    bool live_sources = false;
    ProjectLoading load;
    ImRect launch_overlay_area;
    std::optional<LoadSurface> run_status;
    std::string opening_instrument;
    std::optional<LoadProgress> opening_progress;
    bool layout_locked = false;
    std::string clicked_tab, tab_target;
    std::function<void()> new_instrument;   // set_new_instrument()
    std::function<void()> run_again;        // set_run_again()
    std::string project_name;               // set_project_name()
    bool no_instruments = false;            // the project has no saved instrument (its tabs are empty)
    std::shared_ptr<const std::string> tab_choice;  // Home cancels a choice even if the save question still waits.
    std::shared_future<cb::CommandResult> tab_navigation;

    bool tab_request = false;
    bool from_file = false;   // enter_file(): an instrument's file, not the open blueprint
    // The open blueprint's saved instrument in the workspace (instruments/<id>/), "" while
    // it was never saved: what Open in browser shows.
    std::string saved_id;
    float browser_rect[4] = {0, 0, 0, 0};   // the button, as the last frame drew it
    // The page's named rectangles for the input driver (item_rect()), as the
    // last frame drew them: "panel:<id>", "remove:<id>" (the × on a panel's
    // strip) and "menu:remove" (Remove panel in a panel's menu).
    std::map<std::string, ImRect> items;
    std::string remove_request;   // the × clicked this frame, removed after drawing
    std::string menu_request;     // a panel right-clicked this frame
    std::string menu_panel;       // the panel whose menu is open

    std::shared_future<cb::CommandResult> request;       // the last instrument.open
    std::shared_future<cb::CommandResult> request_new_f; // the last blueprint.new, apart, so an open never drops it
    std::string request_error;
    bool new_done = false;         // a blueprint.new succeeded since the last take_new()

    Seams seams;
    PanelOverlay panel_overlay;
    std::string focused;   // the focused panel's id, "" for none

    // The widget agent's inline surface (widget_surface.h), made at the
    // first ⌘K on a panel, with the agent the app has (widget_app.h).
    std::unique_ptr<InlineWidget> widget;
    bool hidden = false;
    ChatPane* chat = nullptr;   // the side chat, when the app has one
    // Open in browser (set_open_in_browser()), and its last refusal.
    std::function<std::string(const std::string&)> open_in_browser;
    std::string browser_why;
    std::string browser_given;   // the saved instrument whose link went out
    std::string status_note;     // a fact of the app that the status bar says beside the page's own
    // The names of a catalog source's dims, for the builder's Properties.
    std::function<std::vector<std::string>(const std::string&)> dim_names;
    ApiFiles api_files;         // the sidecar's own API file
    std::string widget_api_file;

    // Drops the inline surface and ends its sidecar's token.
    void drop_widget() {
        widget.reset();
        if (!widget_api_file.empty() && api_files.revoke) api_files.revoke(widget_api_file);
        widget_api_file.clear();
    }
    AgentSettings* settings = nullptr;   // the widget agent's settings, when the app has them
    int widget_revision = -1;            // the settings' revision the widget's agent was made with
    AppSession* app = nullptr;           // the app's session, from the last bind()
    struct PendingOllama {
        bool active = false;
        WidgetTarget target;
        std::string text;
    } pending_ollama;

    // Applies a deferred Use Ollama click from the inline surface safely
    // outside WidgetSurface::overlay(): saves the Ollama preset and re-opens
    // ⌘K ready to prompt when a model was found, or opens settings otherwise.
    void apply_pending_ollama(AppSession& session) {
        if (!pending_ollama.active) return;
        const WidgetTarget target = std::move(pending_ollama.target);
        const std::string text = std::move(pending_ollama.text);
        pending_ollama = {};
        if (!settings || !settings->accept_ollama_offer()) return;
        if (settings->state().empty()) {
            open_widget_target(session, target);
            if (widget && !text.empty()) widget->surface().set_text(text);
        } else {
            settings->set_open(true);
        }
    }

    // A changed setting applies at once: the inline prompt closes as Close
    // closes it (a running turn is cancelled, a preview discarded) while its
    // session is the app's, and is forgotten without a command otherwise; then
    // the agent goes, so its sidecar ends with the key in its environment and
    // its token is revoked. The next ⌘K makes the agent from the settings.
    void retire_widget() {
        if (!widget) return;
        if (bound && app && app->session() == bound) widget->surface().close();
        else widget->surface().abandon();
        drop_widget();
        if (runtime) install_overlay();
    }

    // The builder pane over the bound session (builder_pane.h), made with it;
    // build mode is its own.
    std::unique_ptr<BuilderPane> builder;
    std::function<bool(const std::string&, std::function<void()>)> save_copy;
    bool building() const { return builder && builder->build_mode() && !from_file; }

    // ⌘K on a panel: the prompt for the panel, or for its selection when it
    // has one (blueprint_runtime.h, BlueprintSelection), with the selected rows.
    void open_widget(AppSession& app, const std::string& panel) {
        const BlueprintSelection& sel = runtime->selection();
        if (!sel.empty() && sel.panel == panel) {
            if (const PreparedPanel* p = runtime->prepared(panel)) {
                const BlueprintSelectionRows rows = blueprint_selection_rows(*p, sel, 1000);
                cb::WidgetSelection ws;
                ws.kind = sel.kind == BlueprintSelection::Kind::points ? "points" : "range";
                ws.columns = rows.columns;
                ws.rows = nlohmann::json::array();
                for (const auto& row : rows.rows) {
                    nlohmann::json cells = nlohmann::json::array();
                    for (double v : row) cells.push_back(std::isfinite(v) ? nlohmann::json(v) : nlohmann::json(nullptr));
                    ws.rows.push_back(std::move(cells));
                }
                const std::string x = rows.columns.empty() ? "x" : rows.columns.front();
                ws.range = {{x, {sel.x0, sel.x1}}};
                if (sel.kind == BlueprintSelection::Kind::points && rows.columns.size() > 1)
                    ws.range[rows.columns[1]] = {sel.y0, sel.y1};
                open_widget_target(app, WidgetTarget::for_selection(panel, std::move(ws)));
                return;
            }
        }
        open_widget_target(app, WidgetTarget::for_panel(panel));
    }

    void open_widget_target(AppSession& app, const WidgetTarget& target) {
        if (!bound || from_file) return;
        // Settings changed since the agent was made (set_agent_settings()
        // retires it at each change; this catches a change it did not see).
        if (widget && settings && settings->revision() != widget_revision) retire_widget();
        if (!widget) {
            InlineWidget::Options o;
            o.session = bound;
            o.busy = [&app] { return app.worker_busy(); };
            widget_api_file = api_files.issue ? api_files.issue() : std::string();
            std::string none;
            AppWidgetEnv env = app_widget_env(hidden, app.workspace(), widget_api_file);
            if (settings) env.live_attached = settings->options().live_attached;
            o.agent = make_app_widget_agent(env, &none);
            if (!none.empty() && !widget_api_file.empty()) {   // no sidecar runs: its token ends now
                if (api_files.revoke) api_files.revoke(widget_api_file);
                widget_api_file.clear();
            }
            widget_revision = settings ? settings->revision() : -1;
            if (settings) {
                // The bundle takes at most a quarter of the model's context
                // length, and no render for a model that reads no images.
                const AgentCapabilities caps = settings->capabilities();
                if (caps.context && *caps.context > 0) o.bundle.context_tokens = (std::uint64_t)*caps.context;
                if (caps.vision && !*caps.vision) o.bundle.vision = false;
            }
            o.hooks.open_settings = [this] {
                if (settings) settings->set_open(true);
            };
            o.hooks.ollama_available = [this] { return settings && settings->has_ollama_offer(); };
            o.hooks.use_ollama = [this] {
                if (!settings || !settings->has_ollama_offer() || !widget) return;
                pending_ollama.active = true;
                pending_ollama.target = widget->surface().target();
                pending_ollama.text = widget->surface().text();
            };
            // Ask in chat: the side chat opens with the request and its context
            // as a draft. The bundle is built here, inside the frame, so it
            // leaves the panel's render out (no offscreen draw mid-frame).
            o.hooks.ask_in_chat = [this](const WidgetChatRequest& r) {
                if (!chat || !bound) return;
                cb::ContextBundleOptions bo;
                bo.vision = false;
                const cb::ContextBundle bundle = cb::build_context_bundle(*bound, r.target.to_builder(), bo);
                const std::optional<cb::OpenBlueprint> open = bound->open_blueprint();
                chat_pane_handoff(*chat, r, bundle, open ? &open->blueprint : nullptr);
            };
            widget = std::make_unique<InlineWidget>(std::move(o));
            widget->attach(*runtime);
            install_overlay();   // the page's, which calls the widget's
        }
        widget->surface().open(target);
    }

    // The page's command input, which ⌘K opens when no panel is focused:
    // a ruled line in the page bar that finds a panel by its title as you
    // type and focuses it, and Enter opens that panel's inline prompt.
    bool command_open = false;
    bool command_focus = false;
    std::string command;

    // The first shown panel whose title or id holds every word of `text`.
    std::string find_panel(const std::string& text) const {
        auto lower = [](std::string x) {
            for (char& c : x) c = (char)std::tolower((unsigned char)c);
            return x;
        };
        std::vector<std::string> words;
        {
            std::string w;
            for (char c : lower(text) + " ") {
                if (std::isspace((unsigned char)c)) {
                    if (!w.empty()) words.push_back(w);
                    w.clear();
                } else {
                    w += c;
                }
            }
        }
        if (words.empty()) return {};
        for (const auto& lp : runtime->layout().panels) {
            const PreparedPanel* p = runtime->prepared(lp.id);
            const std::string hay = lower(lp.id) + "\n" + (p ? lower(p->title) : std::string());
            bool all = true;
            for (const auto& w : words) all = all && hay.find(w) != std::string::npos;
            if (all) return lp.id;
        }
        return {};
    }

    bool widget_open() const {
        if (!widget) return false;
        const WidgetState st = widget->surface().state();
        return st != WidgetState::idle && st != WidgetState::applied;
    }

    // Whether the person can remove the panel `id` from the page (the × on
    // its strip, its menu, ⌫): a panel of the open blueprint, not one drawn from
    // a file, and nothing proposed on the page. While the inline prompt is
    // open, or a ⌘K preview is shown, no panel is offered: the preview's
    // panels are only proposed, and removing the panel a preview is on
    // would leave the preview pointing at nothing; Accept or Reject first.
    bool can_remove(const std::string& id) const {
        if (!builder || !has_blueprint || from_file || widget_open() || !runtime) return false;
        if (runtime->has_blueprint_preview() || runtime->has_preview(id)) return false;
        const auto& shown = runtime->blueprint();   // the open blueprint as the page shows it
        if (!shown || shown->instrument.layout_locked.value_or(false)) return false;
        const cb::blueprint::Panel* panel = shown->find_panel(id);
        return panel != nullptr && panel->closable.value_or(true);
    }

    static ImRect remove_bounds(const BlueprintPanelFrame& f, const BlueprintLook& look) {
        const bool strip = f.header.GetHeight() >= 1.0f;
        const float side = strip ? f.header.GetHeight() : std::round(22.0f * look.text_scale);
        const ImVec2 corner = strip ? ImVec2(f.header.Max.x, f.header.Min.y) : ImVec2(f.rect.Max.x, f.rect.Min.y);
        return ImRect(ImVec2(corner.x - side, corner.y), ImVec2(corner.x, corner.y + side));
    }

    // The × on a panel's strip, at its right end (a tab's panel, whose tab
    // carries the title, at its top right corner), drawn while the pointer
    // is over the panel; a click removes the panel after the frame is drawn,
    // and a right click on the panel, released without a drag, opens its menu.
    // Inside the panel's own window, after its content.
    void remove_control(const BlueprintPanelFrame& f) {
        if (f.preview || !can_remove(f.id)) return;
        const BlueprintLook L = house_blueprint_look();
        const float s = L.text_scale;
        const ImRect x = remove_bounds(f, L);
        items["remove:" + f.id] = x;
        if (building()) builder->claim_canvas(BlueprintRect{x.Min.x, x.Min.y, x.GetWidth(), x.GetHeight()});
        // The cursor stays after the button: moving it back past the panel's
        // content with nothing submitted there is an error in ImGui. The button
        // is in a child window of its own, which takes the presses over it: the
        // × of a panel without a title strip lies over the content, where a
        // scene's picture, drawn before it, would take them otherwise.
        ImGui::SetCursorScreenPos(x.Min);
        ImGui::PushID(f.id.c_str());
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        bool clicked = false, on_x = false;
        if (ImGui::BeginChild("##panel.remove.child", x.GetSize(), ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                                  ImGuiWindowFlags_NoBackground)) {
            clicked = ImGui::InvisibleButton("##panel.remove", x.GetSize());
            on_x = ImGui::IsItemHovered();
        }
        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::PopID();
        const bool menu = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
        const bool over =
            !menu &&
            ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem | ImGuiHoveredFlags_ChildWindows) &&
            ImGui::IsMouseHoveringRect(f.rect.Min, f.rect.Max);
        if (over || on_x) {
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddRectFilled(x.Min, x.Max, on_x ? L.plate_hover : L.plate);
            const ImVec2 c = x.GetCenter();
            const float a = std::round(4.0f * s);
            const ImU32 ink = on_x ? L.accent : L.secondary;
            dl->AddLine(ImVec2(c.x - a, c.y - a), ImVec2(c.x + a, c.y + a), ink, std::max(1.0f, std::round(1.5f * s)));
            dl->AddLine(ImVec2(c.x - a, c.y + a), ImVec2(c.x + a, c.y - a), ink, std::max(1.0f, std::round(1.5f * s)));
            if (on_x) ImGui::SetTooltip("Remove panel");
        }
        if (clicked) remove_request = f.id;
        // A right click opens the menu when it is released without a drag, as the live scene's
        // camera menu does: a right press on a scene panel starts a pan, and a menu opened by that
        // press would take the next press, which then moves no camera.
        // On a picture whose right drag turns a camera (a scene panel's picture, a 3-D points box),
        // without a drag means as the camera decides that its press was a click, which then puts the
        // camera back (live/camera_drag.h): the pointer stayed within the click's tolerance of the
        // press all along, so a right drag that went farther opens no menu, also when it came back.
        // Elsewhere (a chart, a table, the title strip) it means within ImGui's drag threshold.
        // The release frame's own move is not in ImGui's drag distance yet, so the distance from the
        // press to the pointer is checked too: a quick flick that ends in its last move is a drag.
        const ImGuiIO& io = ImGui::GetIO();
        if (over && (ImGui::IsMouseReleased(ImGuiMouseButton_Right) ||
                     (io.MouseReleased[ImGuiMouseButton_Right] && caliper_ui::UiPieceInput::owns_body_button_in(
                         *ImGui::GetCurrentContext(), ImGuiMouseButton_Right, *ImGui::GetCurrentWindowRead())))) {
            const ImVec2 press = io.MouseClickedPos[ImGuiMouseButton_Right];
            const float dx = io.MousePos.x - press.x, dy = io.MousePos.y - press.y;
            const bool camera = runtime && runtime->camera_area(f.id, press.x, press.y);
            const bool click =
                camera ? caliper_live_views::camera_press_is_click(
                             std::max(io.MouseDragMaxDistanceSqr[ImGuiMouseButton_Right], dx * dx + dy * dy))
                       : !ImGui::IsMouseDragPastThreshold(ImGuiMouseButton_Right) &&
                             dx * dx + dy * dy <= io.MouseDragThreshold * io.MouseDragThreshold;
            if (click) menu_request = f.id;
        }
    }

    // A panel's menu, opened by a right click on it: Remove panel. In the
    // page's window, after the panels, in the house style of the pane's menus.
    void panel_menu() {
        if (!menu_request.empty()) {
            menu_panel = menu_request;
            menu_request.clear();
            ImGui::OpenPopup("##panel.menu");
        }
        const BlueprintLook L = house_blueprint_look();
        const float s = L.text_scale;
        ImGui::PushStyleColor(ImGuiCol_PopupBg, L.deep);
        ImGui::PushStyleColor(ImGuiCol_Border, L.rule);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, std::round(4.0f * s)));
        if (ImGui::BeginPopup("##panel.menu")) {
            const float row = std::round(26.0f * s), w = std::round(160.0f * s), pad = std::round(10.0f * s);
            const ImVec2 at = ImGui::GetCursorScreenPos();
            const ImRect r(at, ImVec2(at.x + w, at.y + row));
            const bool ok = can_remove(menu_panel);
            const bool click = ImGui::InvisibleButton("##panel.menu.remove", r.GetSize());
            items["menu:remove"] = r;
            ImDrawList* dl = ImGui::GetWindowDrawList();
            if (ok && ImGui::IsItemHovered()) dl->AddRectFilled(r.Min, r.Max, L.plate_hover);
            dl->AddText(L.ui, L.ui_size, ImVec2(r.Min.x + pad, r.Min.y + std::round((row - L.ui_size) * 0.5f)),
                        ok ? L.text : L.faint, "Remove panel");
            if (click && ok) {
                remove_request = menu_panel;
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        } else {
            menu_panel.clear();
            items.erase("menu:remove");
        }
        ImGui::PopStyleVar();
        ImGui::PopStyleColor(2);
    }

    // The panel the × or the menu asked to remove, now that nothing draws it.
    void take_remove() {
        if (remove_request.empty()) return;
        const std::string id = remove_request;
        remove_request.clear();
        if (can_remove(id) && builder->remove_panel(id) && focused == id) focused.clear();
    }

    // camera.get and camera.set (design/instrument-interface.md, Commands): the orbit of the
    // scene view that a scene panel shows, in degrees, and its saved views; a move stays for the
    // session, as a person's does.
    cb::CommandOutput camera_command(const std::string& name, const nlohmann::json& args) {
        auto fail = [](const char* code, const std::string& message, const char* where = "") {
            return cb::CommandOutput::fail(cb::Error(code, message, where));
        };
        const std::string panel = args.value("panel", std::string());
        const std::optional<cb::blueprint::Blueprint>& blueprint = runtime->blueprint();
        const cb::blueprint::Panel* p = blueprint ? blueprint->find_panel(panel) : nullptr;
        if (!p) return fail(caliper_codes::kPanelNotFound, "The open blueprint has no panel " + panel + ".", "args.panel");
        if (p->primitive != cb::blueprint::Primitive::scene)
            return fail(caliper_codes::kCameraNotScenePanel, "The panel " + panel + " is not a scene panel.", "args.panel");
        caliper_live_views::SceneView* view = runtime->scene_view_of(panel);
        if (!view)
            return fail(caliper_codes::kCommandNotAvailable,
                        "The scene panel " + panel + " has no scene view yet: it draws when the page shows it.");
        constexpr double kDeg = 180.0 / caliper_scene::kPi;
        auto orbit_json = [&](const caliper_scene::Orbit& o) {
            return nlohmann::json{{"target", {o.target[0], o.target[1], o.target[2]}},
                                  {"distance", o.distance},
                                  {"azimuth", o.azimuth * kDeg},
                                  {"elevation", o.elevation * kDeg}};
        };
        const caliper_scene::Orbit* now = std::get_if<caliper_scene::Orbit>(&view->camera());
        if (!now) return fail(caliper_codes::kCommandNotAvailable, "The scene of " + panel + " is 2-D and has no orbit.");
        if (name == "camera.get") {
            nlohmann::json views = nlohmann::json::array();
            for (const cb::blueprint::SavedView& v : p->options.views)
                views.push_back({{"name", v.name},
                                 {"target", {v.target[0], v.target[1], v.target[2]}},
                                 {"distance", v.distance},
                                 {"azimuth", v.azimuth},
                                 {"elevation", v.elevation}});
            return cb::CommandOutput::ok({{"orbit", orbit_json(*now)}, {"views", views}});
        }
        if (name != "camera.set") return fail(caliper_codes::kCommandUnknown, "The app does not answer " + name + ".");
        caliper_scene::Orbit next = *now;
        if (args.contains("view") && args["view"].is_string()) {
            const std::string want = args["view"].get<std::string>();
            const cb::blueprint::SavedView* found = nullptr;
            for (const cb::blueprint::SavedView& v : p->options.views)
                if (v.name == want) found = &v;
            if (!found)
                return fail(caliper_codes::kCameraUnknownView, "The panel " + panel + " has no saved view " + want + ".", "args.view");
            for (int i = 0; i < 3; ++i) next.target[i] = found->target[size_t(i)];
            next.distance = found->distance;
            next.azimuth = found->azimuth / kDeg;
            next.elevation = found->elevation / kDeg;
        } else if (args.contains("orbit") && args["orbit"].is_object()) {
            const nlohmann::json& o = args["orbit"];
            if (auto t = o.find("target"); t != o.end() && t->is_array() && t->size() == 3)
                for (size_t i = 0; i < 3; ++i) next.target[i] = (*t)[i].get<double>();
            if (auto d = o.find("distance"); d != o.end() && d->is_number()) next.distance = d->get<double>();
            if (auto a = o.find("azimuth"); a != o.end() && a->is_number()) next.azimuth = a->get<double>() / kDeg;
            if (auto e = o.find("elevation"); e != o.end() && e->is_number()) next.elevation = e->get<double>() / kDeg;
        } else {
            return fail(caliper_codes::kCommandInvalidArgs, "camera.set takes view or orbit.", "args");
        }
        if (!view->set_orbit(next)) return fail(caliper_codes::kCommandInvalidArgs, "The orbit's distance is above 0.", "args.orbit");
        return cb::CommandOutput::ok({{"orbit", orbit_json(std::get<caliper_scene::Orbit>(view->camera()))}});
    }

    // The session the page reads: a new one (the workspace opened, or the
    // session closed) gets a new source.
    void bind(AppSession& app) {
        if (this->app != &app)
            app.set_camera_seam([this](const std::string& name, const nlohmann::json& args) {
                return camera_command(name, args);
            });
        this->app = &app;
        if (workspace.empty()) workspace = folder_name(app.workspace());
        cb::Session* s = app.session();
        // The instruments of blueprint version 1 (blueprint_live_host.h): the
        // session's event ring and the app's run control, which acts on the
        // attached script.
        runtime->set_instruments(s ? &s->events() : nullptr, app.run_control());
        // The values that references read and the kept steps (design/instrument-interface.md).
        runtime->set_instrument_state(s ? &s->values() : nullptr, s ? &s->history() : nullptr);
        if (s == bound) return;
        if (widget) {
            // Its session has gone or changed: the surface forgets its
            // preview without a command to it, then detaches.
            widget->surface().abandon();
            drop_widget();
            install_overlay();
        }
        load = ProjectLoading{};
        run_status.reset();
        if (has_blueprint) {
            runtime->clear_blueprint();
            has_blueprint = false;
        }
        piece_commands.erase(std::remove_if(piece_commands.begin(), piece_commands.end(),
            [](const auto& command) { return command.combined; }), piece_commands.end());
        bound = s;
        source = s ? std::make_unique<PageSource>(*s, app) : nullptr;
        runtime->set_source(source.get());
        journal_read.reset();
        opens_read.reset();
        builder.reset();
        if (s) {
            AppSession* a = &app;
            auto port = std::make_unique<SessionBuilderPort>(
                *s, [a] { return a->worker_busy(); }, [a] { return a->journaled(); });
            port->set_dim_names([this](const std::string& id) {
                return dim_names ? dim_names(id) : std::vector<std::string>();
            });
            BuilderPane::Options options;
            options.piece_files_revision = [a] { return a->piece_files_revision(); };
            builder = std::make_unique<BuilderPane>(std::move(port), std::move(options));
            builder->set_save_copy(save_copy);
            builder->set_layout_rule(blueprint_page_layout_rule);
            // ⌘K in the builder: a dropped file's row and a property's row, a
            // panel's or a blueprint source's, open the inline prompt there, and it
            // is drawn under that row.
            BuilderPane::WidgetHooks hooks;
            hooks.open_file = [this, a](const std::string& loader, const std::vector<std::string>& catalog,
                                        const std::string& anchor) {
                open_widget_target(*a, WidgetTarget::for_dropped_file(loader, catalog, anchor));
            };
            hooks.open_property = [this, a](const std::string& panel, const std::string& source, const std::string& path) {
                open_widget_target(*a, WidgetTarget::for_property(panel, source, path));
            };
            hooks.height = [this](const std::string& anchor, float w) {
                return widget ? widget->surface().row_height(anchor, w) : 0.0f;
            };
            hooks.draw = [this](const std::string& anchor, const BlueprintRect& r) {
                if (widget) widget->surface().draw_row(anchor, ImRect(ImVec2(r.x, r.y), ImVec2(r.right(), r.bottom())));
            };
            builder->set_widget_hooks(std::move(hooks));
        }
    }

    void submit_open(cb::Session& session, cb::CommandInvocation command, const std::string& id) {
        opening_instrument = command.origin == cb::CommandOrigin::ui ? id : std::string{};
        tab_request = command.instrument_open_choice.has_value();
        request = session.queue().submit(std::move(command)).share();
    }

    // The open blueprint, read again when the journal recorded a command or a staged blueprint was revealed since.
    void refresh(AppSession& app) {
        if (from_file || !bound || app.worker_busy()) return;
        const uint64_t j = app.journaled();
        const uint64_t o = app.blueprints_opened();
        if (journal_read && *journal_read == j && opens_read && *opens_read == o) return;
        const bool new_open = !opens_read || *opens_read != o;
        journal_read = j;
        opens_read = o;
        const std::optional<cb::OpenBlueprint> open = bound->displayed_open_blueprint();
        if (!open) {
            runtime->clear_blueprint();
            has_blueprint = false;
            layout_locked = false;
            instrument_id.clear();
            saved_id.clear();
            panels = sources = 0;
            return;
        }
        if (app.activate_restored_document(open->blueprint)) restore_loading = true;
        if (caliper_load::file && open->id && (new_open || !has_blueprint || *open->id != instrument_id))
            load_frame().begin(*open->id);
        show(open->blueprint, open->id);
        dirty = open->dirty;
        saved_id = open->id.value_or("");
    }

    // The workspace id of a blueprint saved at `path` (relative to the workspace,
    // instruments/<id>/<file>), "" for one never saved or saved elsewhere.
    static std::string saved_instrument(const std::optional<std::string>& path) {
        if (!path) return {};
        const std::filesystem::path p(*path);
        auto it = p.begin();
        if (it == p.end() || it->string() != "instruments") return {};
        if (++it == p.end()) return {};
        return it->string();
    }

    // Open in browser: disabled, with the reason, while there is nothing
    // the browser's page can show.
    std::string browser_disabled() const {
        if (from_file) return "the browser shows the workspace's saved instruments";
        if (saved_id.empty()) return "save the instrument first";
        return {};
    }
    void open_browser() {
        if (!open_in_browser || !browser_disabled().empty()) return;
        browser_why = open_in_browser(saved_id);
        if (browser_why.empty()) browser_given = saved_id;
    }
    // Open in browser uses the saved file: once its link is out, and the open blueprint has
    // changes since, the page says that the browser shows the saved one.
    std::string browser_note() const {
        return dirty && !saved_id.empty() && browser_given == saved_id ? kBrowserNote : std::string();
    }

    void show(const cb::blueprint::Blueprint& blueprint, const std::optional<std::string>& open_id) {
        caliper_load::Span span{"viewer.show", open_id ? std::string_view(*open_id) : std::string_view{}};
        if (!has_blueprint || open_id.value_or("") != instrument_id) {
            if (has_blueprint) runtime->clear_blueprint();
            load.select(app ? app->workspace() : "", open_id.value_or(""));
        }
        live_sources = ProjectLoading::live_sources(blueprint);
        if (open_id && !tab_target.empty() && *open_id == tab_target) {
            // Instruments can use identical panel IDs for different data and GPU resources.
            // Drop the old view before a new panel can reuse its last complete frame.
            runtime->clear_blueprint();
            if (widget) widget->surface().close();
            if (builder) builder->set_build_mode(false);
            focused.clear();
            command_open = false;
            tab_target.clear();
        }
        runtime->set_blueprint(blueprint);
        has_blueprint = true;
        const auto& a = blueprint.instrument;
        instrument_id = open_id.value_or("");
        title = a.title && !a.title->empty() ? *a.title : open_id.value_or("Untitled");
        layout_locked = a.layout_locked.value_or(false);
        panels = blueprint.panels.size();
        sources = blueprint.sources.size();
    }

    // `command_key`: the page bar's ⌘K Command was clicked this frame.
    bool draw_bars(const char* renderer_name, JobsTray* tray, bool* command_key) {
        bool home = false;
        if (begin_page_bar()) {
            if (sternbild::key_button("", "Home")) home = true;
            items["page:home"] = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
#ifdef __APPLE__
            const char* key = "\xe2\x8c\x98K";
#else
            const char* key = "Ctrl K";
#endif
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const bool browser = open_in_browser && has_blueprint;
            const bool make = new_instrument && !from_file;
            const bool show_run_again = run_again && has_blueprint && !from_file;
            const bool show_builder = builder && has_blueprint && !from_file;
            const float end = ImGui::GetWindowContentRegionMax().x - sternbild::metric::pad;
            const float actions_width = sternbild::key_button_width("Command")
                + (chat ? ChatPane::toggle_width() + gap : 0.0f)
                + (browser ? sternbild::key_button_width(kBrowserLabel) + gap : 0.0f)
                + (make ? sternbild::key_button_width(kNewInstrumentLabel) + gap : 0.0f)
                + (show_run_again ? sternbild::solid_button_size(kRunAgainLabel).x + gap : 0.0f);
            const float builder_width = show_builder ? BuilderPane::compact_bar_width() + 2.0f * gap : 0.0f;
            const float overflow_width = sternbild::key_button_width("Actions");
            float command_prefix = 0.0f;
            if (command_open) {
                ImGui::PushFont(sternbild::fonts().mono, sternbild::font_size::mono);
                command_prefix = ImGui::CalcTextSize(kCommandPrompt).x + 2.0f * gap + 1.0f;
                ImGui::PopFont();
            }
            const float room = end - ImGui::GetCursorPosX();
            const float command_space = command_open ? command_prefix + kCommandWidth + gap : 0.0f;
            const bool compact = room < actions_width + builder_width + command_space;
            const bool merge_builder = show_builder && compact &&
                room < overflow_width + builder_width + command_space;
            const float builder_space = merge_builder ? 0.0f : builder_width;
            const float right = end - (compact ? overflow_width : actions_width);
            const char* name = has_blueprint ? title.c_str() : project_name.c_str();
            if (!command_open && ImGui::GetCursorPosX() + ImGui::CalcTextSize(name).x + 3.0f * gap < right - builder_space) {
                ImGui::Separator();
                ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::secondary);
                ImGui::TextUnformatted(name);
                ImGui::PopStyleColor();
            }
            if (command_open) {
                draw_command_input(right - builder_space - gap);
            }
            if (show_builder && !merge_builder) {
                ImGui::Separator();
                builder->page_bar(right - ImGui::GetCursorPosX() - gap);
            }
            caliper_alive::draw_host_header_alive_items(right, &items);
            if (right > ImGui::GetCursorPosX()) ImGui::SetCursorPosX(right);

            const auto draw_actions = [&](bool in_popup) {
                if (show_run_again) {
                    if (sternbild::solid_button(kRunAgainLabel)) {
                        if (in_popup) ImGui::CloseCurrentPopup();
                        auto fn = run_again;
                        fn();
                    }
                    items["page:run-again"] = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
                }
                if (make) {
                    if (sternbild::key_button(kNewInstrumentKey, kNewInstrumentLabel)) {
                        if (in_popup) ImGui::CloseCurrentPopup();
                        new_instrument();
                    }
                    items["page:new-instrument"] = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
                }
                browser_rect[2] = browser_rect[3] = 0.0f;
                if (browser) {
                    const std::string off = browser_disabled();
                    const char* note = dirty ? kBrowserNote : nullptr;
                    if (!browser_why.empty()) note = browser_why.c_str();
                    if (!off.empty()) note = off.c_str();
                    if (sternbild::key_button("", kBrowserLabel, off.empty(), note)) {
                        if (in_popup) ImGui::CloseCurrentPopup();
                        open_browser();
                    }
                    const ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
                    browser_rect[0] = a.x, browser_rect[1] = a.y;
                    browser_rect[2] = b.x - a.x;
                    browser_rect[3] = b.y - a.y;
                }
                if (chat) {
                    if (chat->draw_toggle() && in_popup) ImGui::CloseCurrentPopup();
                    items["page:chat"] = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
                }
                if (sternbild::key_button(key, "Command")) {
                    if (in_popup) ImGui::CloseCurrentPopup();
                    *command_key = true;
                }
                items["page:command"] = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
            };

            if (compact) {
                browser_rect[2] = browser_rect[3] = 0.0f;
                if (sternbild::key_button("", "Actions")) ImGui::OpenPopup("Page actions");
                items["page:actions"] = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
                if (ImGui::BeginPopup("Page actions")) {
                    if (merge_builder) {
                        builder->page_bar(0.0f, true);
                        ImGui::Separator();
                    }
                    draw_actions(true);
                    ImGui::EndPopup();
                }
            } else {
                draw_actions(false);
            }
            if (merge_builder && !ImGui::IsPopupOpen("Page actions")) builder->clear_page_bar_items();
            ImGui::EndMainMenuBar();
        }
        // The status bar: the machine, then the page's facts.
        sternbild::status_bar_begin();
        ::draw_host_status_items(renderer_name);
        caliper_alive::draw_host_alive_status_items(&items);
        {
            char text[96];
            std::snprintf(text, sizeof text, "workspace %s", workspace.c_str());
            sternbild::status_item(text);
            if (has_blueprint) {
                std::snprintf(text, sizeof text, panels == 1 ? "%zu panel" : "%zu panels", panels);
                sternbild::status_item(text);
                std::snprintf(text, sizeof text, sources == 1 ? "%zu source" : "%zu sources", sources);
                sternbild::status_item(text);
                if (layout_locked) sternbild::status_item("layout locked");
                if (dirty) sternbild::status_item("unsaved");
                if (const std::string note = browser_note(); !note.empty()) sternbild::status_item(note.c_str());
            }
            if (!status_note.empty()) sternbild::status_item(status_note.c_str());
        }
        sternbild::status_bar_end();
        // The jobs tray's strip above the status bar while it is open (and
        // the approval cards' above it), then the side chat's column at the
        // right: the blueprint fills what they leave.
        if (tray) tray->draw();
        // In build mode the chat is the builder's right column's lower part,
        // drawn inside the page (ChatPane::draw_in()); otherwise its own column.
        if (chat && !building()) chat->draw_column();
        return home;
    }

    // The command input: the house's ruled line (the landing's), with the
    // bronze prompt mark before it. Typing focuses the first panel whose
    // title holds the words; Enter opens its prompt; Escape closes the line.
    bool command_entered = false;
    void draw_command_input(float end) {
        ImGui::Separator();
        ImGui::PushFont(sternbild::fonts().mono, sternbild::font_size::mono);
        ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::bronze);
        ImGui::TextUnformatted(kCommandPrompt);
        ImGui::PopStyleColor();
        ImGui::PopFont();
        ImGui::PushStyleColor(ImGuiCol_FrameBg, IM_COL32_BLACK_TRANS);
        ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, IM_COL32_BLACK_TRANS);
        ImGui::PushStyleColor(ImGuiCol_FrameBgActive, IM_COL32_BLACK_TRANS);
        ImGui::PushStyleColor(ImGuiCol_NavCursor, IM_COL32_BLACK_TRANS);   // the rule marks it
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
        ImGui::SetNextItemWidth(std::clamp(end - ImGui::GetCursorPosX(), 1.0f, kCommandWidth));
        char buf[256];
        std::snprintf(buf, sizeof buf, "%s", command.c_str());
        const bool entered = ImGui::InputTextWithHint("##blueprint.command", "Panel", buf, sizeof buf,
                                                      ImGuiInputTextFlags_EnterReturnsTrue);
#ifdef __APPLE__
        sternbild::item_help("\xe2\x8c\x98" "F");
#else
        sternbild::item_help("Ctrl F");
#endif
        if (command_focus) {
            // The page bar is a menu bar, where keyboard focus does not go;
            // the input is activated instead, from the next frame.
            ImGui::ActivateItemByID(ImGui::GetItemID());
            command_focus = false;
        }
        const ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
        items["page:command-input"] = ImRect(a, b);
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(a.x, b.y - 1.0f), b,
                                                  ImGui::IsItemActive() ? sternbild::accent().focus
                                                                        : sternbild::col::rule);
        ImGui::PopStyleVar();
        ImGui::PopStyleColor(4);
        if (command != buf) {
            command = buf;
            const std::string found = find_panel(command);
            if (!found.empty()) focused = found;
        }
        if (entered) command_entered = true;
    }

    // The blueprint over the work area the strips leave this frame.
    void draw_no_instruments(const ImRect& area) {
        const char* sentence = "This project has no instruments.";
        ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui);
        const ImVec2 text = ImGui::CalcTextSize(sentence);
        const ImVec2 button = sternbild::solid_button_size(kNewInstrumentLabel);
        const float block_h = text.y + sternbild::metric::gap + button.y;
        const float top = std::floor(area.Min.y + std::max(0.0f, (area.GetHeight() - block_h) * 0.5f));
        ImGui::SetCursorScreenPos(ImVec2(std::floor(area.Min.x + (area.GetWidth() - text.x) * 0.5f), top));
        ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::secondary);
        ImGui::TextUnformatted(sentence);
        ImGui::PopStyleColor();
        ImGui::SetCursorScreenPos(ImVec2(std::floor(area.Min.x + (area.GetWidth() - button.x) * 0.5f),
                                         top + text.y + sternbild::metric::gap));
        if (sternbild::solid_button(kNewInstrumentLabel)) new_instrument();
        sternbild::item_help(kNewInstrumentKey);
        items["empty:new-instrument"] = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
        ImGui::PopFont();
    }

    void draw_blueprint() {
        ImRect area = work_area();
        launch_overlay_area = area;
        if (area.GetWidth() < 1.0f || area.GetHeight() < 1.0f) return;
        ImGui::SetNextWindowPos(area.Min);
        ImGui::SetNextWindowSize(area.GetSize());
        ImGui::SetNextWindowViewport(ImGui::GetMainViewport()->ID);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                       ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                                       ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
                                       ImGuiWindowFlags_NoScrollWithMouse;
        const bool open = ImGui::Begin("##caliper_blueprint_page", nullptr, flags);
        ImGui::PopStyleVar(3);
        auto cover_project = [&] {
            auto surface = load.report({caliper::LoadStageId::open, "Opening the project"}, nullptr, nullptr);
            surface.title = project_name.empty() ? "Project" : project_name;
            load.cover(area, surface);
        };
        if (open && !from_file && app && (app->opening() || app->restored_document())) {
            cover_project();
            ImGui::End();
            return;
        }
        // Entered while a long command or another process holds the session:
        // the page cannot read the open document yet, so it shows the loading
        // cover until it can, and then the instrument in one step, never a
        // page without its instrument.
        if (open && !from_file && app && !has_blueprint && !journal_read && app->worker_busy()) {
            items["load:cover"] = area;
            cover_project();
            ImGui::End();
            return;
        }
        // A project with no instrument: one sentence and one action, New
        // Instrument (VS Code opens an empty folder with its start actions,
        // JetBrains an empty project with no editor). Until the page has read
        // a new instrument, it keeps this last complete frame, and it changes
        // to the instrument in one step, never through a blank frame.
        if (open && !from_file && !has_blueprint && no_instruments && new_instrument) {
            draw_no_instruments(area);
            ImGui::End();
            return;
        }
        if (open) {
            const BlueprintLook look = house_blueprint_look();
            // Instruments (design/instruments.md): the session's event ring and
            // the app's run control, which the app sets and takes back while
            // a script is attached, so they are read at each frame.
            cb::Session* ses = app ? app->session() : nullptr;
            LoadingRun loading_run(ses ? ses->run_control() : nullptr);
            // Caliper Web's copy of this page shows the panels' refusals as this page does (page.snapshot).
            if (ses != notices_session) {
                if (ses) {
                    BlueprintRuntime* rt = runtime.get();
                    ses->set_page_notices([rt] {
                        std::map<std::string, cb::SnapshotNotice> out;
                        for (auto& [panel, refusal] : rt->command_refusals()) out[panel] = {refusal.first, refusal.second};
                        return out;
                    });
                }
                notices_session = ses;
            }
            if (ses) {
                runtime->set_instruments(&ses->events(), ses->run_control());
                runtime->set_instrument_state(&ses->values(), &ses->history());
            } else {
                runtime->set_instruments(nullptr, nullptr);
                runtime->set_instrument_state(nullptr, nullptr);
            }
            // The page routes ⌘K and Escape (blueprint_key_action); the surface
            // takes Enter on its card and polls its agent.
            const bool recovering = restore_loading && !building();
            cb::Session* session = ses && !app->worker_busy() ? ses : nullptr;
            const auto* readout = live_sources && !building() && ses ? LoadingRun::readout() : nullptr;
            const auto* guide = !from_file && LoadingRun::mnist_project() ? mnist_instrument_guide(instrument_id) : nullptr;
            if (!from_file && load.replacing_run(readout)) {
                // The runtime still owns the previous run's panels and controls until the stream changes.
                run_status.reset();
                load.strip(area, nullptr, readout);
                launch_overlay_area = area;
                const auto wait = load.report({caliper::LoadStageId::python, "Waiting for the new run to connect"},
                                              nullptr, nullptr);
                load.cover(area, wait, guide);
                ImGui::End();
                return;
            }
            if (!live_sources || building() || !ses) run_status.reset();
            else if (session) run_status = load.run_status(*session);
            else if (readout && readout->state != "connected") run_status = run_action(readout->state);
            const auto& status = run_status;
            const auto full_area = area;
            // The stored page cover of the instrument scope (BlueprintRuntime::page_covered): while it is
            // covered the panels leave their loading surfaces to one surface for the whole instrument.
            const bool page_cover = !building() && runtime->page_covered();
            const char* hint = guide && !page_cover && !building() && instrument_id == "stroke_evidence"
                ? "Draw a digit in Digit Canvas or select a stamp." : nullptr;
            load.strip(area, status ? &*status : nullptr, readout, hint);
            launch_overlay_area = area;
            ViewLoading loading(!building(), page_cover);
            ImGui::BeginDisabled(recovering);
            if (ses && !from_file) note_piece_commands(*ses, true);
            if (widget) widget->frame(look, focused, /*keys=*/false);
            if (building()) {
                // The builder's regions; it draws the runtime on its canvas,
                // takes the page's focus when the page changed it and gives
                // its own back.
                builder->set_chat(chat && chat->open(), [this](const BlueprintRect& r) {
                    if (chat) chat->draw_in(r.x, r.y, r.w, r.h);
                });
                builder->draw(area, *runtime, look, &focused);
            } else {
                runtime->set_empty_hint({});
                const auto draw_start = caliper_load::file ? load_frame().draw_start() : 0;
                runtime->draw(area, look);
                if (draw_start) load_frame().drew(draw_start);
                focus_and_frame();
            }
            ImGui::EndDisabled();
            if (recovering && app->worker_busy())
                ViewLoading::observe(caliper::LoadStage{caliper::LoadStageId::open, "Opening the project"});
            if (caliper_load::file) load_frame().gate(loading.gate() != nullptr, loading.has_status(), ImGui::GetFrameCount());
            if (recovering && !loading.gate()) restore_loading = false;
            if (ses) {
                // Continuous UI piece writes (state.set, picks.select, cursor.*) apply directly
                // during runtime->draw(); flush_ui_state_writes() is an idempotent fallback and
                // never submits state.set through CommandQueue.
                runtime->flush_ui_state_writes();
                if (!from_file) {
                    for (auto& uc : runtime->take_ui_commands()) {
                        cb::CommandInvocation inv;
                        inv.name = std::move(uc.command.name);
                        inv.args = std::move(uc.command.args);
                        inv.buffers = std::move(uc.command.buffers);
                        inv.origin = cb::CommandOrigin::agent;
                        inv.client = "piece";
                        inv.source_panel = uc.panel_id;
                        PieceCommand pending;
                        pending.receipt = std::move(uc.receipt);
                        pending.panel = uc.panel_id;
                        pending.name = inv.name;
                        pending.generation = runtime->blueprint_generation();
                        if (const auto& bp = runtime->blueprint();
                            bp && !bp->evaluation_owner.empty() && !uc.command.evaluation_id.empty()) {
                            inv.evaluation_owner = bp->evaluation_owner;
                            inv.evaluation_id = std::move(uc.command.evaluation_id);
                            inv.parent_evaluation = std::move(uc.command.parent_evaluation);
                            inv.evaluation_run = std::move(uc.command.evaluation_run);
                            if (const auto* control = ses->run_control())
                                inv.evaluation_attachment = control->control_session();
                            const auto key = inv.args.find("key");
                            const auto reply = inv.args.find("reply");
                            const std::string_view logical = key != inv.args.end() && key->is_string()
                                ? std::string_view(key->get_ref<const std::string&>()) : std::string_view{};
                            pending.evaluation_lane = cb::evaluation_lane(inv.evaluation_owner, logical,
                                                                         reply != inv.args.end() && *reply == "scores");
                            pending.poll.name = inv.name;
                            pending.poll.origin = inv.origin;
                            pending.poll.client = inv.client;
                            pending.poll.source_panel = inv.source_panel;
                            pending.poll.evaluation_owner = inv.evaluation_owner;
                            pending.poll.evaluation_run = inv.evaluation_run;
                            pending.poll.evaluation_attachment = inv.evaluation_attachment;
                            // A linked flight keeps its own terminal writer until it drains or retires.
                            piece_commands.erase(std::remove_if(piece_commands.begin(), piece_commands.end(),
                                [&](const PieceCommand& old) {
                                    return !old.receipt && old.evaluation_lane == pending.evaluation_lane;
                                }),
                                piece_commands.end());
                        }
                        auto* pen = runtime->stroke_controller();
                        pending.combined = pending.receipt && pen && pen->bindings.combined;
                        std::shared_ptr<cb::EvaluationWatch> watch;
                        if (pending.combined) {
                            pending.poll.evaluation_id = inv.evaluation_id;
                            if (stroke::Controller::command_state(*runtime, pending.poll, pending.receipt,
                                    pending.generation) != stroke::CommandState::current) continue;
                            auto* sources = &ses->data_sources();
                            auto route = cb::evaluation_route(sources, pending.evaluation_lane);
                            if (route.supported && route.available) {
                                watch = cb::watch_evaluation(sources, inv);
                                if (!watch) {
                                    // A lost slot or refusal can clear before this recheck.
                                    // Never block on a replacement that is already usable.
                                    const auto current = cb::evaluation_route(sources, pending.evaluation_lane);
                                    if (!current.available) route = current;
                                }
                            }
                            if (!watch) {
                                pen->deferred(route);
                                continue;
                            }
                        }
                        pending.result = ses->queue().submit(std::move(inv), cb::SubmitOptions{false});
                        if (watch) {
                            // CommandQueue returns immediate refusal before enqueue.
                            // A later refusal to poll must leave this same watch intact.
                            if (pending.result.wait_for(std::chrono::seconds(0)) == std::future_status::ready &&
                                pending.result.get().error.code == caliper_codes::kCommandQueueFull) {
                                watch->retire();
                                pen->deferred(std::nullopt);
                                continue;
                            }
                            pen->admitted(std::move(watch));
                        }
                        piece_commands.push_back(std::move(pending));
                    }
                    note_piece_commands(*ses);
                    for (auto& fa : runtime->take_foreign_piece_approvals()) {
                        ses->submit_approve_foreign_piece(fa.target, fa.sha256);
                    }
                } else {
                    (void)runtime->take_ui_commands();
                    (void)runtime->take_foreign_piece_approvals();
                }
            }
            if (loading.gate() && !loading.gate()->complete()) runtime->collect_loading_sources();
            // A project cover hides the body. Its foreground Stop or Restart
            // control still owns the same rectangle as on an open page.
            // Graph skips runtime.draw(). Its retained layout belongs to the old canvas.
            const bool canvas_drawn = !building() || !builder->graph_mode();
            if (canvas_drawn && (runtime->page_covered() || page_cover)) {
                for (const auto& panel : runtime->layout().panels) {
                    const auto output = runtime->ui_panel_output(panel.id);
                    if (!output || (!output->running && !output->stopped) || output->widgets.empty()) continue;
                    const auto& control = output->widgets.back();
                    const auto& r = control.rect;
                    items["ui:" + panel.id + ":" + control.label] =
                        ImRect(ImVec2(r[0], r[1]), ImVec2(r[0] + r[2], r[1] + r[3]));
                }
            }
            // The draw may open the page (no visible data panel is Loading) or start a new scope.
            const bool opening_project = recovering && app->worker_busy();
            if (!building() && (runtime->page_covered() || opening_project)) {
                const auto& blueprint = runtime->blueprint();
                const auto stage = loading.stage().value_or(
                    caliper::LoadStage{caliper::LoadStageId::frame, "Waiting for the first frame"});
                auto surface = load.report(stage, session, blueprint ? &*blueprint : nullptr, status);
                if (opening_project) surface.title = project_name.empty() ? "Project" : project_name;
                load.cover(surface.stopped && !readout && !guide ? full_area : area, surface,
                           opening_project ? nullptr : guide);
                ImGui::End();
                return;
            }
            if (page_cover) {
                if (const auto surface = load.settle_scan()) {
                    load.cover(area, *surface, guide);
                    ImGui::End();
                    return;
                }
            }
            restore_loading = false;
            load.finish(!loading.has_status() && !building());
            if (canvas_drawn) remember_canvas_items();
            panel_menu();
            take_remove();
        }
        ImGui::End();
    }

    void remember_canvas_items() {
        for (const auto& lp : runtime->layout().panels) {
            items["panel:" + lp.id] = ImRect(ImVec2(lp.rect.x, lp.rect.y), ImVec2(lp.rect.right(), lp.rect.bottom()));
            if (const auto uo = runtime->ui_panel_output(lp.id)) {
                for (const auto& w : uo->widgets) {
                    if (!w.label.empty()) {
                        const ImRect wr(ImVec2(w.rect[0], w.rect[1]),
                                        ImVec2(w.rect[0] + w.rect[2], w.rect[1] + w.rect[3]));
                        items["ui:" + lp.id + ":" + w.label] = wr;
                        std::string slug = w.label.substr(0, w.label.find("##"));
                        for (char& ch : slug) {
                            if (ch == ' ' || ch == '\t') ch = '_';
                        }
                        if (!slug.empty() && slug != w.label) items["ui:" + lp.id + ":" + slug] = wr;
                    }
                }
                if (uo->error.code == caliper_codes::kProgramNeedsReview) {
                    for (const auto& w : uo->widgets) {
                        if (w.label == "Approve piece") {
                            items["foreign_approve:" + lp.id] =
                                ImRect(ImVec2(w.rect[0], w.rect[1]), ImVec2(w.rect[0] + w.rect[2], w.rect[1] + w.rect[3]));
                        }
                    }
                }
            }
        }
        const auto& bp_shown = runtime->blueprint();
        for (const auto& [panel_id, rect] : runtime->foreign_approve_rects()) {
            items["foreign_approve:" + panel_id] = rect;
            if (bp_shown) {
                for (const cb::blueprint::Program& p : bp_shown->programs) {
                    if (p.panel.value_or("") == panel_id && !p.id.empty() && p.id != panel_id) {
                        items["foreign_approve:" + p.id] = rect;
                    }
                }
            }
        }
    }

    // The runtime's overlay, inside each panel's own window after its
    // content: the bronze frame of the focused panel, which the panel's
    // content would otherwise cover, the app's panel overlay (the approval
    // cards' mark), then the inline surface.
    void install_overlay() {
        runtime->set_header_right([this](const BlueprintPanelFrame& f) {
            if (!f.preview && can_remove(f.id)) return remove_bounds(f, house_blueprint_look()).Min.x;
            return f.header.Max.x;
        });
        runtime->set_overlay([this](const BlueprintPanelFrame& f) {
            if (f.id == focused)
                ImGui::GetWindowDrawList()->AddRect(f.rect.Min, f.rect.Max, sternbild::col::bronze, 0.0f, 0, 1.0f);
            if (panel_overlay) {
                const PreparedPanel* p = runtime->prepared(f.id);
                panel_overlay(f.id, p ? p->title : std::string(), f.rect.Min.x, f.rect.Min.y, f.rect.GetWidth(),
                              f.rect.GetHeight(), f.header.GetHeight());
            }
            remove_control(f);
            if (widget) widget->overlay(f);
        });
    }

    // A click inside a shown panel focuses it, and the focused panel gets a
    // bronze frame, the palette's colour for focus, drawn by the overlay
    // above. A panel that is no longer shown loses the focus.
    void focus_and_frame() {
        const BlueprintLayout& layout = runtime->layout();
        const bool clicked = ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) &&
            (ImGui::IsMouseClicked(ImGuiMouseButton_Left) ||
             (ImGui::GetIO().MouseClicked[ImGuiMouseButton_Left] && caliper_ui::UiPieceInput::owns_body_button_in(
                 *ImGui::GetCurrentContext(), ImGuiMouseButton_Left, *ImGui::GetCurrentWindowRead())));
        const ImVec2 mouse = ImGui::GetMousePos();
        bool still_shown = false;
        for (const auto& lp : layout.panels) {
            const ImRect r(ImVec2(lp.rect.x, lp.rect.y), ImVec2(lp.rect.right(), lp.rect.bottom()));
            if (clicked && r.Contains(mouse)) focused = lp.id;
            if (lp.id == focused) still_shown = true;
        }
        if (!still_shown) focused.clear();
    }
};

BlueprintPage::BlueprintPage(bool live_pieces) : impl_(std::make_unique<Impl>(live_pieces)) {
    impl_->install_overlay();
}

BlueprintPage::~BlueprintPage() = default;

bool BlueprintPage::built() { return true; }

void BlueprintPage::draw_opening(bool project, bool instrument, std::string_view instrument_id) {
    if (!project && !instrument && impl_->opening_instrument.empty()) {
        impl_->opening_progress.reset();
        return;
    }
    if (!impl_->opening_progress) impl_->opening_progress.emplace();
    auto surface = impl_->opening_progress->report({caliper::LoadStageId::open,
        project ? "Opening the project" : "Opening the instrument"});
    if (project) surface.title = impl_->project_name.empty() ? "Project" : impl_->project_name;
    if (instrument_id.empty()) instrument_id = impl_->opening_instrument;
    const auto* guide = !project && LoadingRun::mnist_project() ? mnist_instrument_guide(instrument_id) : nullptr;
    ImRect area = work_area();
    if (area.GetWidth() < 1.0f || area.GetHeight() < 1.0f) return;
    ImGui::SetNextWindowPos(area.Min);
    ImGui::SetNextWindowSize(area.GetSize());
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    if (ImGui::Begin("##opening-document", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings |
                    ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing |
                    ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
        if (!project) {
            const auto& status = impl_->run_status;
            impl_->load.strip(area, status ? &*status : nullptr, LoadingRun::readout());
        }
        impl_->load.cover(area, surface, guide);
    }
    ImGui::End();
    ImGui::PopStyleVar();
}

bool BlueprintPage::take_open(const AppSession& session) {
    if (session.worker_busy()) return false;
    if (impl_->tab_navigation.valid()) {
        if (impl_->tab_navigation.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
        // A successful tab open has exactly one journal entry. Home consumes just that entry.
        if (!impl_->tab_choice && impl_->tab_navigation.get().ok) ++impl_->opens_taken;
        impl_->tab_navigation = {};
        impl_->tab_choice.reset();
    }
    const uint64_t n = session.blueprints_opened();
    if (n == impl_->opens_taken) return false;
    const uint64_t a = session.agent_blueprints_opened();
    impl_->opened_by_agent = a - impl_->agent_opens_taken >= n - impl_->opens_taken;
    impl_->opens_taken = n;
    impl_->agent_opens_taken = a;
    return true;
}

bool BlueprintPage::opened_by_agent() const { return impl_->opened_by_agent; }

namespace {
cb::CommandInvocation instrument_open(const std::string& id, const caliper_api::CommandSource& source) {
    cb::CommandInvocation inv;
    inv.name = "instrument.open";
    inv.args = {{"id", id}};
    // From who asked; a name that is not an origin is a program's (api), never
    // the person's.
    inv.origin = cb::command_origin_from_name(source.origin).value_or(cb::CommandOrigin::api);
    inv.agent_turn = source.agent_turn;
    inv.turn_open = source.turn_open;
    inv.group = source.group;
    inv.client = source.client;
    return inv;
}
}  // namespace

BlueprintPage::OpenReview BlueprintPage::open_review(AppSession& session, const caliper_api::CommandSource& source) {
    cb::Session* s = session.session();
    if (!s) return OpenReview::opens;
    const auto inv = instrument_open({}, source);
    if (!s->review().on(inv.origin)) return OpenReview::opens;
    if (session.worker_blocks_open_review()) return OpenReview::unknown;
    const std::optional<cb::OpenBlueprint> open = s->open_blueprint();
    return open && open->dirty ? OpenReview::waits : OpenReview::opens;
}

bool BlueprintPage::request_open(AppSession& session, const std::string& id, const caliper_api::CommandSource& source) {
    cb::Session* s = session.session();
    if (!s) return false;
    impl_->submit_open(*s, instrument_open(id, source), id);
    impl_->request_error.clear();
    return true;
}

bool BlueprintPage::request_new(AppSession& session, const std::string& title) {
    cb::Session* s = session.session();
    if (!s) return false;
    cb::CommandInvocation inv;
    inv.name = "blueprint.new";
    inv.args = title.empty() ? nlohmann::json::object() : nlohmann::json{{"title", title}};
    inv.origin = cb::CommandOrigin::ui;
    impl_->request_new_f = s->queue().submit(std::move(inv)).share();
    impl_->request_error.clear();
    return true;
}

bool BlueprintPage::take_new() {
    const bool r = impl_->new_done;
    impl_->new_done = false;
    return r;
}

bool BlueprintPage::has_open_blueprint(AppSession& session) {
    cb::Session* s = session.session();
    return s && !session.worker_busy() && s->displayed_open_blueprint().has_value();
}

std::string BlueprintPage::open_title(AppSession& session) {
    cb::Session* s = session.session();
    if (!s || session.worker_busy()) return {};
    const std::optional<cb::OpenBlueprint> open = s->displayed_open_blueprint();
    if (!open) return {};
    const auto& a = open->blueprint.instrument;
    return a.title && !a.title->empty() ? *a.title : open->id.value_or("Untitled");
}

bool BlueprintPage::has_unsaved_blueprint(AppSession& session) {
    cb::Session* s = session.session();
    if (!s || session.worker_busy()) return false;
    const std::optional<cb::OpenBlueprint> open = s->displayed_open_blueprint();
    return open && open->dirty;
}

bool BlueprintPage::importing() const { return impl_->builder && impl_->builder->importing(); }

bool BlueprintPage::request_answered(std::string* error, bool* was_new) {
    Impl& im = *impl_;
    for (const bool is_new : {true, false}) {
        auto& f = is_new ? im.request_new_f : im.request;
        if (!f.valid() || f.wait_for(std::chrono::seconds(0)) != std::future_status::ready) continue;
        const cb::CommandResult r = f.get();
        f = {};
        const bool left_tab = !is_new && im.tab_request && !im.tab_choice;
        if (!is_new) {
            im.opening_instrument.clear();
            im.tab_request = false;
            if (!r.ok) im.tab_target.clear();
        }
        if (is_new && r.ok) im.new_done = true;
        if (error) *error = r.ok || left_tab ? std::string() : r.error.code + ": " + r.error.message;
        if (was_new) *was_new = is_new;
        return true;
    }
    return false;
}

void BlueprintPage::enter(AppSession& session) {
    impl_->from_file = false;
    impl_->bind(session);
    impl_->journal_read.reset();
    impl_->opens_read.reset();
    impl_->refresh(session);
}

bool BlueprintPage::enter_file(AppSession& session, const std::string& blueprint_path, std::string* error) {
    BlueprintFile file = read_blueprint_file(blueprint_path);
    if (!file.ok) {
        if (error) *error = file.reason;
        return false;
    }
    Impl& im = *impl_;
    im.bind(session);
    im.from_file = true;
    im.restore_loading = false;
    im.dirty = false;
    im.show(file.blueprint, std::nullopt);
    im.load.select({}, blueprint_path);
    return true;
}

BlueprintPage::Result BlueprintPage::draw(AppSession& session, const char* renderer_name, JobsTray* tray, bool escape,
                                          SavePrompt* prompt, bool popup_open_prev) {
    const bool popup_at_start = popup_open_prev || any_popup_open();
    Impl& im = *impl_;
    im.bind(session);
    im.apply_pending_ollama(session);
    im.refresh(session);
    Result r;
    bool clicked_command = false;
    // The hidden driver must not see an old popup, bar or skipped pane.
    im.items.clear();
    im.browser_rect[2] = 0.0f;
    if (im.builder) im.builder->clear_item_rects();
    r.home = im.draw_bars(renderer_name, tray, &clicked_command);
    im.clicked_tab.clear();
    im.no_instruments = prompt && prompt->instruments.tabs.empty();
    if (prompt && !im.from_file) {
        const bool busy =
            prompt->waiting() || prompt->instruments.active() || im.request.valid() || im.tab_navigation.valid();
        const ProjectTabs::Request tabs = prompt->instruments.tabs.draw(
            im.instrument_id, busy, im.items, prompt->instruments.saved_rows(session), im.has_blueprint && im.dirty,
            (bool)im.new_instrument);
        im.clicked_tab = tabs.open;
        // A tab menu's file action goes through the same actions, dialogs and
        // confirmations as the start screen's Inspector had them.
        if (tabs.action) prompt->instruments.act(*tabs.action, tabs.action_id, *prompt);
        if (tabs.new_instrument && im.new_instrument) im.new_instrument();
    }
    auto& display = *ImGui::GetCurrentContext();
    if (im.widget_open() || im.command_open || ImGui::GetIO().WantTextInput ||
        (prompt && prompt->waiting()) || clicked_command)
        caliper_ui::UiPieceInput::reserve_escape(display);
    im.draw_blueprint();
    if (caliper_ui::UiPieceInput::pen_cancelled(display)) escape = false;
    im.apply_pending_ollama(session);
    const bool popup_takes_keys = popup_at_start || any_popup_open();
#ifdef __APPLE__
    // F3 also invokes the macOS File menu's New Instrument command.
    if (!popup_takes_keys && im.new_instrument && !im.from_file &&
        !ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_F3, false))
        im.new_instrument();
#endif
    // ⌘K and Escape (blueprint_key_action). ImGuiMod_Ctrl is the Command key on
    // macOS, as on the landing screen; the page bar's ⌘K Command is the same
    // key. An open inline prompt, and then the page's command input, take
    // Escape first, also while their input has the keyboard. Then the page
    // clears the panel selection or focus.
    const bool command_key = clicked_command ||
        (!popup_takes_keys && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_K));
    if (!im.widget_open() && !popup_takes_keys &&
        ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_F)) {
        im.command_open = true;
        im.command_focus = true;
    }
    escape = escape && !popup_takes_keys;
    const bool esc_key = !popup_takes_keys && ImGui::IsKeyPressed(ImGuiKey_Escape, false);
    if (im.widget_open() && esc_key) {
        im.widget->surface().escape();
        escape = false;
    } else if (im.command_open && esc_key) {
        im.command_open = false;
        im.command.clear();
        escape = false;
    } else if (escape && !im.runtime->selection().empty()) {
        im.runtime->clear_selection();   // the selection goes before the focus
        escape = false;
    }
    // The builder handles editing keys and takes Escape before the page.
    if (im.builder && im.has_blueprint && !im.from_file && !im.widget_open() && im.builder->keys(escape)) escape = false;
    caliper_alive::set_host_build_mode(im.building());
    if (!im.building()) {
        const ImRect overlay_area =
            (im.launch_overlay_area.GetWidth() > 0.0f && im.launch_overlay_area.GetHeight() > 0.0f)
                ? im.launch_overlay_area
                : work_area();
        caliper_alive::draw_host_launch_log_overlay(overlay_area, &im.items);
    }
    // ⌫ or Delete on the focused panel of the instrument page (in build mode
    // the pane's keys take it), unless a text field, the command input or
    // the inline prompt has the keyboard.
    if (!im.building() && !im.focused.empty() && !im.command_open && !ImGui::GetIO().WantTextInput &&
        (ImGui::IsKeyPressed(ImGuiKey_Delete, false) || ImGui::IsKeyPressed(ImGuiKey_Backspace, false)) &&
        im.can_remove(im.focused)) {
        im.remove_request = im.focused;
        im.take_remove();
    }
    if (im.command_entered) {
        // Enter on the command input: the found panel's inline prompt.
        im.command_entered = false;
        im.command_open = false;
        im.command.clear();
        if (!im.focused.empty()) {
            if (im.seams.panel_prompt) im.seams.panel_prompt(im.focused);
            else im.open_widget(session, im.focused);
        }
    }
    switch (blueprint_key_action(command_key, escape, !im.focused.empty())) {
        case BlueprintKeyAction::panel_prompt:
            im.command_open = false;
            if (im.seams.panel_prompt) im.seams.panel_prompt(im.focused);
            else im.open_widget(session, im.focused);
            break;
        case BlueprintKeyAction::page_command:
            if (im.seams.page_command) {
                im.seams.page_command();
            } else if (im.building() && im.builder->open_file_prompt()) {
                // ⌘K on the row of a file just dropped, selected in Sources.
            } else {
                im.command_open = true;
                im.command_focus = true;
            }
            break;
        case BlueprintKeyAction::unfocus:
            im.focused.clear();
            break;
        case BlueprintKeyAction::none:
            break;
    }
    im.refresh(session);
    return r;
}

bool BlueprintPage::build_mode() const { return impl_->building(); }

void BlueprintPage::set_build_mode(bool on) {
    if (impl_->builder && !impl_->from_file) impl_->builder->set_build_mode(on);
}

bool BlueprintPage::drop_files(AppSession& session, const std::vector<std::string>& paths, std::string* why) {
    Impl& im = *impl_;
    im.bind(session);
    if (!im.builder || im.from_file || !im.has_blueprint) {
        if (why) *why = "no open blueprint is shown";
        return false;
    }
    im.builder->set_build_mode(true);
    if (!im.builder->drop_files(paths)) {
        if (why) *why = im.builder->error().message;
        return false;
    }
    return true;
}

BuilderPane* BlueprintPage::builder() { return impl_->builder.get(); }

void BlueprintPage::set_seams(Seams seams) { impl_->seams = std::move(seams); }

void BlueprintPage::set_hidden(bool hidden) { impl_->hidden = hidden; }

void BlueprintPage::set_api_files(ApiFiles files) { impl_->api_files = std::move(files); }

void BlueprintPage::set_chat(ChatPane* chat) { impl_->chat = chat; }

void BlueprintPage::set_agent_settings(AgentSettings* settings) {
    Impl& im = *impl_;
    if (im.settings) im.settings->set_on_change(nullptr);
    im.settings = settings;
    if (settings) settings->set_on_change([&im] { im.retire_widget(); });
}

void BlueprintPage::set_save_copy(std::function<bool(const std::string&, std::function<void()>)> offer) {
    impl_->save_copy = std::move(offer);
    if (impl_->builder) impl_->builder->set_save_copy(impl_->save_copy);
}

void BlueprintPage::set_open_in_browser(std::function<std::string(const std::string&)> open) {
    impl_->open_in_browser = std::move(open);
}

void BlueprintPage::set_new_instrument(std::function<void()> make) { impl_->new_instrument = std::move(make); }

void BlueprintPage::set_run_again(std::function<void()> run_again) { impl_->run_again = std::move(run_again); }

void BlueprintPage::set_project_name(std::string name) { impl_->project_name = std::move(name); }

void BlueprintPage::set_dim_names(std::function<std::vector<std::string>(const std::string&)> names) {
    impl_->dim_names = std::move(names);
}

void BlueprintPage::set_live_core(std::function<CaliperCore*()> core) { impl_->runtime->set_live_core(std::move(core)); }

void BlueprintPage::set_script_statuses(std::function<std::vector<caliper_builder::ProgramStatus>()> statuses) {
    impl_->runtime->set_script_statuses(std::move(statuses));
}

bool BlueprintPage::pick_scene(const std::string& panel_id, float u, float v) {
    return impl_->runtime->pick_scene(panel_id, u, v);
}

bool BlueprintPage::scene_ready(const std::string& panel_id) {
    const caliper_live_views::SceneView* v = impl_->runtime->scene_view_of(panel_id);
    return v && v->generation() > 0;
}

bool BlueprintPage::scene_probe(const std::string& panel_id, ScenePanelProbe* probe) {
    const caliper_live_views::SceneView* v = impl_->runtime->scene_view_of(panel_id);
    if (!v || v->generation() == 0 || !impl_->runtime->scene_rect(panel_id, probe->rect)) return false;
    impl_->runtime->scene_gesture(panel_id, &probe->down, &probe->pick_pending);
    probe->scene_frames = v->cost().frames;
    probe->program_frames = v->program_frames();
    probe->step = v->program_step();
    probe->camera = v->camera_text();
    probe->drawn = v->drawn_camera_text();
    return true;
}

std::string BlueprintPage::scene_panel_at(float x, float y) const { return impl_->runtime->scene_panel_at(x, y); }

const BlueprintRuntime* BlueprintPage::stroke_runtime() const { return impl_->runtime.get(); }

std::string BlueprintPage::source_frame_json() const {
    nlohmann::json out = nlohmann::json::object();
    const auto& blueprint = impl_->runtime->blueprint();
    if (blueprint) {
        for (const auto& panel : blueprint->panels) {
            const auto frame = impl_->runtime->ui_panel_output(panel.id);
            if (!frame) continue;
            auto& value = out[panel.id];
            value["shown_step"] = frame->shown_step ? nlohmann::json(*frame->shown_step) : nlohmann::json();
            value["loading"] = frame->loading;
            value["empty"] = frame->empty_state;
            value["partial"] = frame->partial_frame;
            value["held"] = frame->kept_last_good_frame;
            value["error_card"] = frame->error_card;
            for (const auto& widget : frame->widgets) {
                if (widget.kind != "scene") continue;
                if (const auto* scene = impl_->runtime->ui_viewport_scene(panel.id, widget.label))
                    value["scene_steps"][widget.label] = scene->program_step();
            }
            if (impl_->bound) {
                const auto cursor = impl_->bound->history().cursor();
                value["cursor_step"] = cursor.step;
                value["cursor_live"] = cursor.live;
            }
        }
    }
    return out.dump();
}

std::string BlueprintPage::browser_note() const { return impl_->browser_note(); }

void BlueprintPage::set_status_note(const std::string& note, const std::string& title) {
    impl_->status_note = note;
    impl_->load.set_notice(title, note);   // the page notice in the panels' place, as for a run that is not there
}

bool BlueprintPage::item_rect(const std::string& name, float rect[4]) const {
    const Impl& im = *impl_;
    if (const auto it = im.items.find(name); it != im.items.end()) {
        rect[0] = it->second.Min.x, rect[1] = it->second.Min.y;
        rect[2] = it->second.GetWidth(), rect[3] = it->second.GetHeight();
        return true;
    }
    if (name != "page:browser" || im.browser_rect[2] <= 0.0f) return false;
    for (int i = 0; i < 4; ++i) rect[i] = im.browser_rect[i];
    return true;
}

bool BlueprintPage::widget_action(const std::string& label) {
    if (!impl_->widget) return false;
    WidgetSurface& s = impl_->widget->surface();
    std::vector<WidgetAction> offered = s.row_actions();
    for (WidgetAction a : s.card_actions()) offered.push_back(a);
    for (WidgetAction a : offered) {
        if (label != widget_action_label(a)) continue;
        s.act(a);
        return true;
    }
    return false;
}

bool BlueprintPage::panel_rect(const std::string& panel_id, float rect[4]) const {
    for (const auto& lp : impl_->runtime->layout().panels)
        if (lp.id == panel_id) {
            rect[0] = lp.rect.x;
            rect[1] = lp.rect.y;
            rect[2] = lp.rect.w;
            rect[3] = lp.rect.h;
            return true;
        }
    return false;
}

std::string BlueprintPage::widget_state() const {
    return impl_->widget ? widget_state_name(impl_->widget->surface().state()) : "idle";
}

std::string BlueprintPage::widget_facts() const {
    if (!impl_->widget) return {};
    const WidgetSurface& w = impl_->widget->surface();
    auto one_line = [](std::string t, size_t most) {
        for (char& c : t)
            if (c == '\n' || c == '\r') c = ' ';
        if (t.size() > most) t = t.substr(0, most) + "...";
        return t;
    };
    std::string out = "tag " + (w.tag().empty() ? std::string("none") : w.tag()) + ", " + std::to_string(w.edits()) +
                      (w.edits() == 1 ? " edit" : " edits");
    if (!w.model_label().empty()) out += ", model " + w.model_label();
    if (w.error()) out += ", error " + w.error().code + ": " + one_line(w.error().message, 200);
    if (!w.turn_input_tokens().empty()) {
        out += ", tokens in";
        for (long long t : w.turn_input_tokens()) out += " " + std::to_string(t);
        out += ", out " + std::to_string(w.turn_output_tokens());
    }
    if (!w.reply().empty()) out += ", reply " + one_line(w.reply(), 200);
    return out;
}

std::string BlueprintPage::selection_json() const {
    const BlueprintSelection& sel = impl_->runtime->selection();
    if (sel.empty()) return {};
    return nlohmann::json{{"panel", sel.panel},
                          {"kind", sel.kind == BlueprintSelection::Kind::points ? "points" : "range"},
                          {"x0", sel.x0},
                          {"x1", sel.x1},
                          {"y0", sel.y0},
                          {"y1", sel.y1}}
        .dump();
}

void BlueprintPage::set_panel_overlay(PanelOverlay overlay) { impl_->panel_overlay = std::move(overlay); }

const std::string& BlueprintPage::focused_panel() const { return impl_->focused; }

void BlueprintPage::focus_panel(const std::string& panel_id) { impl_->focused = panel_id; }

void BlueprintPage::finish_tab_input(AppSession& session, SavePrompt& prompt) {
    Impl& im = *impl_;
    if (!im.has_blueprint || im.from_file || prompt.waiting() || prompt.instruments.active() ||
        im.request.valid() || im.tab_navigation.valid()) return;
    const auto& target = im.clicked_tab;
    if (target.empty()) return;
    im.tab_choice = std::make_shared<const std::string>(target);
    prompt.ask("open " + target, [this, &session, choice = std::weak_ptr(im.tab_choice)] {
        const auto id = choice.lock();
        cb::Session* s = session.session();
        if (!id || !s) return;
        auto command = instrument_open(*id, {"ui"});
        command.instrument_open_choice = choice;
        impl_->submit_open(*s, std::move(command), *id);
        impl_->tab_target = *id;
        impl_->tab_navigation = impl_->request;
    });
}

void BlueprintPage::leave() {
    impl_->tab_choice.reset();
    impl_->tab_target.clear();
    // An open prompt closes with the page: its preview is discarded. The page
    // opens again out of build mode.
    if (impl_->widget) impl_->widget->surface().close();
    if (impl_->builder) impl_->builder->set_build_mode(false);
    impl_->focused.clear();
    impl_->runtime->clear_blueprint();
    impl_->journal_read.reset();
    impl_->opens_read.reset();
    impl_->has_blueprint = false;
    impl_->from_file = false;
    impl_->instrument_id.clear();
}

const std::string& BlueprintPage::title() const {
    return impl_->has_blueprint || impl_->project_name.empty() ? impl_->title : impl_->project_name;
}

const std::string& BlueprintPage::instrument_id() const {
    if (impl_->has_blueprint && impl_->app) impl_->refresh(*impl_->app);
    return impl_->instrument_id;
}

bool BlueprintPage::facts(const std::string& blueprint_path, BlueprintInstrumentFacts* out) {
    // One reading per file and change, on the frame thread.
    struct Kept {
        std::filesystem::file_time_type mtime;
        BlueprintInstrumentFacts facts;
    };
    static std::map<std::string, Kept> kept;
    std::error_code ec;
    const auto mtime = std::filesystem::last_write_time(blueprint_path, ec);
    if (ec) return false;
    auto it = kept.find(blueprint_path);
    if (it == kept.end() || it->second.mtime != mtime) {
        Kept k;
        k.mtime = mtime;
        const BlueprintFile file = read_blueprint_file(blueprint_path);
        if (file.ok) {
            k.facts.format = file.blueprint.version;
            k.facts.panels = file.blueprint.panels.size();
            k.facts.sources = file.blueprint.sources.size();
        } else {
            k.facts.error = file.reason;
        }
        if (kept.size() > 256) kept.clear();
        it = kept.insert_or_assign(blueprint_path, std::move(k)).first;
    }
    if (out) *out = it->second.facts;
    return true;
}

void BlueprintPage::shutdown() {
    // The app has closed the builder session by now (main.cpp closes it
    // before the renderer, and the page's textures need the renderer gone
    // first): the inline surface forgets its preview without a command,
    // since a command into the closed session crashed the app on quitting
    // with a prompt open; then it goes, before the runtime it is attached to.
    if (impl_->app) impl_->app->set_camera_seam(nullptr);   // camera.get and camera.set end with the page
    // page.snapshot stops reading the runtime's refusals before the runtime goes.
    if (impl_->notices_session && impl_->app && impl_->app->session() == impl_->notices_session)
        impl_->notices_session->set_page_notices(nullptr);
    impl_->notices_session = nullptr;
    if (impl_->widget) impl_->widget->surface().abandon();
    impl_->drop_widget();
    if (impl_->settings) impl_->settings->set_on_change(nullptr);
    impl_->settings = nullptr;
    impl_->builder.reset();
    if (impl_->runtime) impl_->runtime->shutdown_audio();
    impl_->runtime.reset();
    impl_->source.reset();
    impl_->bound = nullptr;
    impl_->textures.reset();
}

std::shared_ptr<PanelRenderSeam> BlueprintPage::make_panel_renderer(std::function<cb::Session*()> session) {
    return std::make_shared<PanelRenderOffscreen>(std::move(session));
}

#else  // !CALIPER_WITH_BUILDER

// Without the builder there is no session and no blueprint: the page never opens.
struct BlueprintPage::Impl {
    std::string title;
    std::string focused;
};

BlueprintPage::BlueprintPage(bool) : impl_(std::make_unique<Impl>()) {}
BlueprintPage::~BlueprintPage() = default;
bool BlueprintPage::built() { return false; }
void BlueprintPage::draw_opening(bool, bool, std::string_view) {}
bool BlueprintPage::take_open(const AppSession&) { return false; }
bool BlueprintPage::opened_by_agent() const { return false; }
std::string BlueprintPage::browser_note() const { return {}; }
void BlueprintPage::set_status_note(const std::string&, const std::string&) {}
bool BlueprintPage::request_open(AppSession&, const std::string&, const caliper_api::CommandSource&) { return false; }
BlueprintPage::OpenReview BlueprintPage::open_review(AppSession&, const caliper_api::CommandSource&) { return OpenReview::opens; }
bool BlueprintPage::request_answered(std::string*, bool*) { return false; }
bool BlueprintPage::request_new(AppSession&, const std::string&) { return false; }
bool BlueprintPage::take_new() { return false; }
bool BlueprintPage::has_open_blueprint(AppSession&) { return false; }
std::string BlueprintPage::open_title(AppSession&) { return {}; }
bool BlueprintPage::has_unsaved_blueprint(AppSession&) { return false; }
bool BlueprintPage::importing() const { return false; }
void BlueprintPage::enter(AppSession&) {}
BlueprintPage::Result BlueprintPage::draw(AppSession&, const char*, JobsTray*, bool, SavePrompt*, bool) { return {}; }
void BlueprintPage::set_seams(Seams) {}
bool BlueprintPage::build_mode() const { return false; }
void BlueprintPage::set_build_mode(bool) {}
bool BlueprintPage::drop_files(AppSession&, const std::vector<std::string>&, std::string* why) {
    if (why) *why = "the builder is not in this build";
    return false;
}
BuilderPane* BlueprintPage::builder() { return nullptr; }
void BlueprintPage::set_hidden(bool) {}
void BlueprintPage::set_api_files(ApiFiles) {}
void BlueprintPage::set_chat(ChatPane*) {}
void BlueprintPage::set_agent_settings(AgentSettings*) {}
bool BlueprintPage::widget_action(const std::string&) { return false; }
void BlueprintPage::set_save_copy(std::function<bool(const std::string&, std::function<void()>)>) {}
void BlueprintPage::set_open_in_browser(std::function<std::string(const std::string&)>) {}
void BlueprintPage::set_new_instrument(std::function<void()>) {}
void BlueprintPage::set_run_again(std::function<void()>) {}
void BlueprintPage::set_project_name(std::string) {}
void BlueprintPage::set_dim_names(std::function<std::vector<std::string>(const std::string&)>) {}
void BlueprintPage::set_live_core(std::function<CaliperCore*()>) {}
void BlueprintPage::set_script_statuses(std::function<std::vector<caliper_builder::ProgramStatus>()>) {}
bool BlueprintPage::pick_scene(const std::string&, float, float) { return false; }
bool BlueprintPage::scene_ready(const std::string&) { return false; }
bool BlueprintPage::scene_probe(const std::string&, ScenePanelProbe*) { return false; }
std::string BlueprintPage::scene_panel_at(float, float) const { return {}; }
const BlueprintRuntime* BlueprintPage::stroke_runtime() const { return nullptr; }
std::string BlueprintPage::source_frame_json() const { return "{}"; }
bool BlueprintPage::item_rect(const std::string&, float*) const { return false; }
bool BlueprintPage::panel_rect(const std::string&, float*) const { return false; }
std::string BlueprintPage::widget_state() const { return "idle"; }
std::string BlueprintPage::widget_facts() const { return {}; }
std::string BlueprintPage::selection_json() const { return {}; }
void BlueprintPage::set_panel_overlay(PanelOverlay) {}
const std::string& BlueprintPage::focused_panel() const { return impl_->focused; }
void BlueprintPage::focus_panel(const std::string&) {}
void BlueprintPage::finish_tab_input(AppSession&, SavePrompt&) {}
void BlueprintPage::leave() {}
const std::string& BlueprintPage::title() const { return impl_->title; }
const std::string& BlueprintPage::instrument_id() const { return impl_->title; }
bool BlueprintPage::enter_file(AppSession&, const std::string&, std::string* error) {
    if (error) *error = "the builder is not in this build";
    return false;
}
bool BlueprintPage::facts(const std::string&, BlueprintInstrumentFacts*) { return false; }
void BlueprintPage::shutdown() {}
std::shared_ptr<PanelRenderSeam> BlueprintPage::make_panel_renderer(std::function<caliper_builder::Session*()>) {
    return nullptr;
}

#endif

}  // namespace caliper_host
