#include "alive/alive_host.h"

#include "../../builder/session/retained_evaluation.h"
#include "alive/alive_ui.h"
#include "catalog_providers/live_catalog.h"
#include "embed/embed_core.h"
#include "host_services.h"
#include "live/live_attach.h"
#include "live/live_controls.h"
#include "live/live_views_state.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <caliper/live.h>
#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/catalog/catalog.h>
#include <caliper_builder/session/evaluation_scope.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/source_gate.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

#ifdef __APPLE__
#include <time.h>
#endif

namespace caliper_alive {

namespace {

constexpr const char* kDotSep = "\xC2\xB7";

std::string to_lower_ascii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool starts_with_sv(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

std::string launch_backend_label(const caliper_host::DeviceInfo* device, std::string_view renderer_name) {
    if (device) {
        switch (device->kind) {
            case CALIPER_DEV_METAL: return "MPS";
            case CALIPER_DEV_CUDA: return "CUDA";
            case CALIPER_DEV_CPU:
            default: break;
        }
    }
    const std::string lower = to_lower_ascii(renderer_name);
    if (lower == "metal" || lower == "mps") return "MPS";
    if (lower == "cuda") return "CUDA";
    return "CPU";
}

bool is_loopback_endpoint(std::string_view url) {
    const std::string hp = to_lower_ascii(extract_endpoint_host_port(url));
    if (hp.empty()) return true;
    return hp == "127.0.0.1" || starts_with_sv(hp, "127.0.0.1:") ||
           hp == "localhost" || starts_with_sv(hp, "localhost:") ||
           hp == "[::1]" || starts_with_sv(hp, "[::1]:") ||
           hp == "::1";
}

bool is_ended_run_state(std::string_view state) {
    return state == "finished" || state == "exited" || state == "failed" || state == "stopped";
}

bool is_active_run_state(std::string_view state) {
    return state == "starting" || state == "running" || state == "stepping" || state == "paused" || state == "pausing";
}

struct RootLiveSource {
    std::vector<std::string> source_ids;
    std::string catalog_id;
    std::string wire_catalog_id;
    std::string evaluation_role;
    bool static_history_zero = false;
    bool is_on_demand = false;
};

std::string eval_lane_key_for_catalog(std::string_view wire_catalog_id, std::string_view catalog_id) {
    if (starts_with_sv(wire_catalog_id, caliper_builder::kOwnedEvalPrefix)) {
        return "owned:" + std::string(wire_catalog_id.substr(caliper_builder::kOwnedEvalPrefix.size()));
    }
    if (starts_with_sv(wire_catalog_id, caliper_builder::kOwnedSingleEvalPrefix)) {
        return "owned:" + std::string(wire_catalog_id.substr(caliper_builder::kOwnedSingleEvalPrefix.size()));
    }
    constexpr std::string_view kReplyDotPrefix = "live:eval.reply.";
    if (starts_with_sv(catalog_id, kReplyDotPrefix)) {
        return std::string(catalog_id.substr(kReplyDotPrefix.size()));
    }
    if (starts_with_sv(wire_catalog_id, kReplyDotPrefix)) {
        return std::string(wire_catalog_id.substr(kReplyDotPrefix.size()));
    }
    return std::string();
}

// Follows `from` chains from a binding string ("src_id" or "src_id.col") or direct
// catalog string ("live:...") to its root live catalog source.
std::optional<RootLiveSource> resolve_root_live_source(const caliper_builder::blueprint::Blueprint& bp,
                                                       std::string_view binding) {
    if (binding.empty()) return std::nullopt;
    if (starts_with_sv(binding, "live:")) {
        const std::string cat(binding);
        const bool on_demand =
            caliper::is_on_demand_catalog(cat) || caliper_builder::is_owned_evaluation_catalog(cat);
        return RootLiveSource{{}, cat, cat, {}, false, on_demand};
    }
    const std::size_t dot = binding.find('.');
    const std::string_view src_id = (dot == std::string_view::npos) ? binding : binding.substr(0, dot);
    const caliper_builder::blueprint::Source* src = bp.find_source(src_id);
    for (int hop = 0; src && hop < 64; ++hop) {
        if (src->catalog && starts_with_sv(*src->catalog, "live:")) {
            const bool is_static = src->history.has_value() && *src->history == 0;
            const std::string& cat = *src->catalog;
            const std::string& wire_cat =
                (!src->evaluation_catalog.empty() && starts_with_sv(src->evaluation_catalog, "live:"))
                    ? src->evaluation_catalog
                    : cat;
            const bool on_demand =
                caliper::is_on_demand_catalog(cat) || caliper_builder::is_owned_evaluation_catalog(wire_cat);
            std::vector<std::string> ids;
            if (!src->id.empty()) ids.push_back(src->id);
            return RootLiveSource{std::move(ids), cat, wire_cat, src->evaluation_role, is_static, on_demand};
        }
        if (!src->from) break;
        src = bp.find_source(*src->from);
    }
    return std::nullopt;
}

std::vector<RootLiveSource> collect_panel_live_sources(const caliper_builder::blueprint::Blueprint& bp,
                                                       const caliper_builder::blueprint::Panel& panel) {
    std::vector<RootLiveSource> out;
    std::map<std::pair<std::string, std::string>, std::size_t> seen;

    auto add_binding = [&](std::string_view binding) {
        auto resolved = resolve_root_live_source(bp, binding);
        if (!resolved) return;
        const auto key = std::make_pair(resolved->wire_catalog_id, resolved->evaluation_role);
        const auto it = seen.find(key);
        if (it == seen.end()) {
            seen.emplace(key, out.size());
            out.push_back(std::move(*resolved));
        } else {
            RootLiveSource& existing = out[it->second];
            if (!resolved->static_history_zero) {
                existing.static_history_zero = false;
            }
            if (resolved->is_on_demand) {
                existing.is_on_demand = true;
            }
            for (const std::string& sid : resolved->source_ids) {
                if (std::find(existing.source_ids.begin(), existing.source_ids.end(), sid) ==
                    existing.source_ids.end()) {
                    existing.source_ids.push_back(sid);
                }
            }
        }
    };

    for (const auto& [slot, val] : panel.bind) {
        (void)slot;
        for (const std::string& b : val.bindings) {
            add_binding(b);
        }
    }
    for (const auto& ent : panel.entities) {
        if (ent.source) add_binding(*ent.source);
    }
    return out;
}

caliper_builder::TensorData owned_freshness_frame(caliper_builder::Session& session, const std::string& wire_catalog) {
    const auto& history = session.history();
    using caliper_builder::AcceptedEvaluations;
    if (const auto selected = AcceptedEvaluations::select(history, wire_catalog, std::nullopt)) {
        if (!selected->pair) return {};
        if (wire_catalog == selected->full) return selected->pair->full;
        if (wire_catalog == selected->scores && !selected->pair->combined()) return selected->pair->scores;
        return {};
    }
    // A claimed lane with no live selection must not revive a raw publication.
    if (AcceptedEvaluations::select(history, wire_catalog, -1)) return {};
    auto& sources = session.data_sources();
    if (const auto live = std::dynamic_pointer_cast<caliper_host::LiveCatalog>(
            sources.get(caliper_builder::CatalogKind::live))) {
        // Observe the existing copy without marking a hidden panel as a reader.
        const auto state = live->served_state();
        const auto view = state->views.find(wire_catalog.substr(std::string_view("live:").size()));
        if (state->attached && view != state->views.end() && view->second->copy.valid())
            return view->second->copy;
    } else {
        const auto served = sources.read(wire_catalog, {});
        if (served.error.ok() && served.tensor.valid()) return served.tensor;
    }
    if (const auto kept = history.evaluation_at(wire_catalog, std::numeric_limits<std::int64_t>::max()))
        return kept->frame;
    return {};
}

std::vector<std::string> extract_blueprint_live_sources(const caliper_builder::blueprint::Blueprint& bp) {
    std::set<std::string> dynamic_keys;
    std::set<std::string> all_keys;
    for (const auto& src : bp.sources) {
        if (src.catalog && starts_with_sv(*src.catalog, "live:")) {
            const auto& catalog = src.evaluation_catalog.empty() ? *src.catalog : src.evaluation_catalog;
            all_keys.insert(catalog);
            if (!src.history.has_value() || *src.history != 0) {
                dynamic_keys.insert(catalog);
            }
        }
    }
    for (const auto& panel : bp.panels) {
        for (const auto& [slot, val] : panel.bind) {
            (void)slot;
            for (const std::string& b : val.bindings) {
                if (starts_with_sv(b, "live:")) {
                    all_keys.insert(b);
                    dynamic_keys.insert(b);
                }
            }
        }
    }
    const auto& chosen = dynamic_keys.empty() ? all_keys : dynamic_keys;
    return std::vector<std::string>(chosen.begin(), chosen.end());
}

void draw_status_separator_dot() {
    ImGui::SameLine(0.0f, sternbild::metric::gap * 0.5f);
    ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::faint);
    ImGui::TextUnformatted(kDotSep);
    ImGui::PopStyleColor();
    ImGui::SameLine(0.0f, sternbild::metric::gap * 0.5f);
}

float estimate_sparkline_width(const SparklineModel& model, float scale) {
    const std::string fallback = "Loss --";
    const std::string_view readout = !model.readout_text.empty() ? std::string_view(model.readout_text)
                                                                 : std::string_view(fallback);
    ImGui::PushFont(sternbild::fonts().mono, sternbild::font_size::ui_small);
    const float text_w = ImGui::CalcTextSize(readout.data(), readout.data() + readout.size()).x;
    ImGui::PopFont();
    return std::ceil(std::round(96.0f * scale) + std::round(6.0f * scale) + text_w + std::round(16.0f * scale));
}

float estimate_presence_width(const AgentPresenceSnapshot& presence, float scale) {
    ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
    const float text_w =
        ImGui::CalcTextSize(presence.text.data(), presence.text.data() + presence.text.size()).x;
    ImGui::PopFont();
    return std::ceil(std::round(36.0f * scale) + text_w + std::round(16.0f * scale));
}

}  // namespace

std::int64_t now_steady_ns() {
#ifdef __APPLE__
    return static_cast<std::int64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
#endif
}

std::int64_t now_wall_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

AliveHost::~AliveHost() {
    if (detail::panel_header_freshness_slot() == &AliveHost::query_singleton_panel_freshness) {
        set_panel_header_freshness_fn(nullptr);
    }
}

std::optional<PanelHeaderFreshness> AliveHost::query_singleton_panel_freshness(std::string_view panel_id) {
    return alive_host().panel_header_freshness(panel_id);
}

void AliveHost::reset() {
    if (detail::panel_header_freshness_slot() == &AliveHost::query_singleton_panel_freshness) {
        set_panel_header_freshness_fn(nullptr);
    }
    has_synced_ = false;
    build_mode_ = false;
    prev_app_launch_inflight_ = false;
    pending_launch_started_ = false;
    launch_control_baseline_.reset();
    prev_attached_ = false;
    saw_producer_alive_in_session_ = false;
    disconnected_in_session_ = false;
    awaiting_history_epoch_ = false;
    baseline_history_epoch_ = 0;
    last_steady_now_ns_ = 0;
    last_wall_now_ns_ = 0;
    last_workspace_dir_.clear();
    last_managed_run_id_.clear();
    last_live_session_.clear();
    last_sparkline_tag_.clear();
    last_sparkline_updates_ = 0;
    last_sparkline_count_ = 0;
    last_store_sparkline_poll_ns_ = 0;
    last_store_sparkline_run_id_.clear();

    heartbeat_.reset();
    heartbeat_snap_ = {};
    connection_pill_ = {};
    freshness_.clear();
    run_ctx_ = {};
    tabs_.clear();
    sparkline_ = {};
    presence_ = {};
    launch_log_.reset("MPS");
    view_stamps_.clear();
    series_history_updates_.clear();
    eval_watches_.clear();
    last_bound_panel_ids_.clear();
    tab_source_cache_.clear();
    bound_tab_sources_.clear();
}

std::vector<std::string> AliveHost::cached_live_sources_for_blueprint(const AliveTabSpec& tab,
                                                                    const std::string& workspace) {
    std::error_code ec;
    const auto ftime = std::filesystem::last_write_time(std::filesystem::u8path(tab.blueprint_path), ec);
    if (ec) return {};
    const auto ticks = static_cast<std::uint64_t>(ftime.time_since_epoch().count());

    const auto key = std::make_tuple(tab.blueprint_path, workspace, tab.tab_id);
    const auto it = tab_source_cache_.find(key);
    if (it != tab_source_cache_.end() && it->second.has_mtime && it->second.mtime_ticks == ticks) {
        return it->second.live_sources;
    }

    CachedTabSources entry;
    entry.has_mtime = true;
    entry.mtime_ticks = ticks;

    std::ifstream file(std::filesystem::u8path(tab.blueprint_path), std::ios::binary);
    if (file.is_open()) {
        std::ostringstream ss;
        ss << file.rdbuf();
        auto parsed = caliper_builder::blueprint::parse_toml(ss.str());
        if (parsed.ok()) {
            if (!workspace.empty())
                caliper_builder::scope_evaluation_sources(parsed.blueprint, workspace, tab.tab_id, 0);
            entry.live_sources = extract_blueprint_live_sources(parsed.blueprint);
        }
    }

    if (tab_source_cache_.size() > 256) {
        tab_source_cache_.clear();
    }
    const auto res = tab_source_cache_.insert_or_assign(key, std::move(entry));
    return res.first->second.live_sources;
}

void AliveHostFrameInput::read_network_attachment(CaliperCore* core) {
    const auto* net = dynamic_cast<const caliper_live::NetSource*>(caliper_live_stream(core));
    if (net) {
        net_attachment = net->attachment_state();
        net_problem = net->problem();
    } else {
        net_attachment.reset();
        net_problem.clear();
    }
}

void AliveHost::sync(const AliveHostFrameInput& in) {
    const std::int64_t steady_now = in.steady_now_ns > 0 ? in.steady_now_ns : now_steady_ns();
    const std::int64_t wall_now =
        (in.wall_now_ns != 0 && in.wall_now_ns != kStampAbsent) ? in.wall_now_ns : now_wall_ns();
    last_steady_now_ns_ = steady_now;
    last_wall_now_ns_ = wall_now;
    has_synced_ = true;
    build_mode_ = in.build_mode;

    const std::string backend_label = launch_backend_label(in.device, in.renderer_name);

    // 1. Gather live stream attachment, controls, step, and view statuses.
    bool attached = in.attached;
    bool producer_alive = in.producer_alive;
    bool pending_attachment = in.live_pending;
    std::string live_session = in.live_session;
    std::string run_state = in.live_run_state;
    bool has_step = in.live_step.has_value();
    std::int64_t step = has_step ? *in.live_step : 0;
    CaliperCore* core = nullptr;
    const bool is_network = !in.live_url.empty();
    bool reported_views = !in.live_views.empty();

    if (in.live) {
        attached = in.live->attached();
        const auto& st = in.live->status();
        producer_alive = attached && st.alive;
        pending_attachment = attached && st.pending;
        live_session = attached ? st.session : std::string();
        core = attached ? in.live->core() : nullptr;
        reported_views = st.updates > 0 || st.views > 0;

        const caliper_live::RunControls* rc = attached ? in.live->controls() : nullptr;
        if (rc && rc->have()) {
            const auto& ctl = rc->state();
            run_state = ctl.run_state;
            if (ctl.has_step) {
                has_step = true;
                constexpr std::uint64_t kMaxSigned =
                    static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
                step = ctl.step > kMaxSigned ? std::numeric_limits<std::int64_t>::max()
                                             : static_cast<std::int64_t>(ctl.step);
            }
        }
    }

    using NetAttachment = caliper_live::NetSource::AttachmentState;
    if (in.net_attachment) {
        pending_attachment = *in.net_attachment == NetAttachment::pending;
        producer_alive = attached && *in.net_attachment == NetAttachment::attached;
    }
    // Transport liveness can precede the first network producer attachment.
    if (is_network && pending_attachment) producer_alive = false;
    if ((run_state.empty() || run_state == "none") && attached) {
        if (producer_alive && !pending_attachment && reported_views) {
            run_state = "running";
        } else if (in.live && !is_network) {
            if (pending_attachment) run_state = "starting";
            else if (!producer_alive) run_state = "finished";
        }
    }

    const std::optional<std::int64_t> control_step =
        has_step ? std::optional<std::int64_t>(step) : std::nullopt;
    bool run_state_from_managed = false;
    if ((run_state.empty() || run_state == "none") && !in.managed_run_state.empty()) {
        run_state = in.managed_run_state;
        run_state_from_managed = true;
    }

    // Collect live view telemetry either from CaliperCore or from headless test input.
    std::vector<ObservedLiveView> live_views;
    if (core) {
        caliper_live::Source* src = caliper_live_stream(core);
        std::map<std::string, std::int64_t> view_step_map;
        if (core->live_views) {
            for (const auto& v : core->live_views->views) {
                if (!v || v->name.empty()) continue;
                if (v->step != INT64_MIN) {
                    view_step_map[v->name] = v->step;
                }
            }
        }
        for (int i = 0;; ++i) {
            CaliperLiveViewStatus vs{};
            vs.struct_size = sizeof(vs);
            if (!caliper_core_live_view_status(core, i, &vs)) break;
            if (!vs.name || !vs.name[0]) continue;
            ObservedLiveView obs;
            obs.name = vs.name;
            obs.updates = vs.updates > 0 ? vs.updates : vs.seq;
            obs.client_dropped = vs.client_dropped;
            const auto sit = view_step_map.find(obs.name);
            if (sit != view_step_map.end()) {
                obs.step = sit->second;
            }
            if (src) {
                const uint64_t vkey = caliper_live_view_key(core, vs.name);
                if (vkey != 0) {
                    obs.snapshot_loss = src->last_snapshot_loss(vkey);
                }
            }
            live_views.push_back(std::move(obs));
        }
    } else if (!in.live) {
        live_views = in.live_views;
    }

    // Fallback step from live views when Controls has not reported one yet.
    if (!has_step && attached) {
        std::int64_t max_view_step = kStampAbsent;
        for (const auto& v : live_views) {
            if (v.step != kStampAbsent && (max_view_step == kStampAbsent || v.step > max_view_step)) {
                max_view_step = v.step;
            }
        }
        if (max_view_step != kStampAbsent) {
            has_step = true;
            step = max_view_step;
        }
    }

    // 2. Launch epoch detection, M27 launch.tsv polling, and GPU program counts.
    auto snapshot_history_epoch_gate = [&]() {
        if (in.session) {
            baseline_history_epoch_ = in.session->history().epoch();
            awaiting_history_epoch_ = !in.session->history().kept_steps().empty();
        } else {
            baseline_history_epoch_ = 0;
            awaiting_history_epoch_ = false;
        }
    };

    auto begin_new_run_epoch = [&](bool start_launch_log) {
        if (start_launch_log) {
            launch_log_.note_launch_started(steady_now, backend_label);
            launch_control_baseline_.reset();
        }
        saw_producer_alive_in_session_ = false;
        disconnected_in_session_ = false;
        snapshot_history_epoch_gate();
        freshness_.clear();
        tabs_.reset_run_epoch();
        view_stamps_.clear();
        series_history_updates_.clear();
        eval_watches_.clear();
        last_bound_panel_ids_.clear();
        sparkline_ = {};
        last_sparkline_tag_.clear();
        last_sparkline_updates_ = 0;
        last_sparkline_count_ = 0;
    };

    const bool workspace_changed = !last_workspace_dir_.empty() && !in.workspace_dir.empty() &&
        in.workspace_dir != last_workspace_dir_;
    if (workspace_changed) {
        // Run IDs and first-step progress belong to the workspace that launched them.
        launch_log_.reset(backend_label);
        pending_launch_started_ = false;
        launch_control_baseline_.reset();
        prev_app_launch_inflight_ = false;
        last_managed_run_id_.clear();
    }

    const bool is_local_managed =
        (!in.managed_run_id.empty() || in.app_launch_inflight || pending_launch_started_ || in.app_launch_without_child) &&
        (in.live_url.empty() || is_loopback_endpoint(in.live_url));
    const bool is_remote_stream = is_network && !is_local_managed;

    const bool settled_without_child = !is_remote_stream && in.app_launch_without_child.has_value();
    if (settled_without_child) {
        if (!in.app_launch_without_child->empty()) {
            if (!pending_launch_started_) {
                launch_log_.note_launch_started(steady_now, backend_label);
                launch_control_baseline_.reset();
            }
            launch_log_.note_launch_ended(steady_now, *in.app_launch_without_child);
        } else if (pending_launch_started_) {
            launch_log_.reset(backend_label);
            launch_control_baseline_.reset();
        }
        pending_launch_started_ = false;
    }

    const bool app_launch_inflight = in.app_launch_inflight && !settled_without_child;
    const bool launching_new_run = app_launch_inflight || pending_launch_started_;
    const bool ignore_previous_run = settled_without_child ||
        (launching_new_run && !in.app_launch_owns_managed_run);
    std::string eff_managed_id = ignore_previous_run ? std::string() : in.managed_run_id;
    std::string eff_managed_state = ignore_previous_run ? std::string() : in.managed_run_state;
    std::string eff_load_log_path = ignore_previous_run ? std::string() : in.load_log_path;

    if (is_remote_stream) {
        const bool leaving_local_run =
            launch_log_.has_launch() || pending_launch_started_ || !last_managed_run_id_.empty();
        if (launch_log_.has_launch()) {
            launch_log_.reset();
        }
        pending_launch_started_ = false;
        launch_control_baseline_.reset();
        last_managed_run_id_.clear();
        eff_managed_id.clear();
        eff_managed_state.clear();
        eff_load_log_path.clear();
        if (run_state_from_managed) {
            run_state.clear();
        }
        if (leaving_local_run && !producer_alive) {
            saw_producer_alive_in_session_ = false;
            disconnected_in_session_ = false;
        }
    }

    if (!is_remote_stream && (launching_new_run || eff_managed_state == "starting") && !producer_alive) {
        has_step = false;
        step = 0;
        if (is_ended_run_state(run_state)) {
            run_state.clear();
        }
    } else if (!is_remote_stream && ignore_previous_run && (run_state == in.managed_run_state)) {
        run_state.clear();
    }

    if (workspace_changed && !settled_without_child) {
        if (!app_launch_inflight && !pending_launch_started_ &&
            eff_managed_id.empty() && !attached) {
            saw_producer_alive_in_session_ = false;
            disconnected_in_session_ = false;
            freshness_.clear();
            tabs_.clear();
            bound_tab_sources_.clear();
            view_stamps_.clear();
            series_history_updates_.clear();
            eval_watches_.clear();
            last_bound_panel_ids_.clear();
            sparkline_ = {};
            last_sparkline_tag_.clear();
            last_sparkline_updates_ = 0;
            last_sparkline_count_ = 0;
            last_store_sparkline_run_id_.clear();
        }
    }
    if (!in.workspace_dir.empty()) {
        last_workspace_dir_ = in.workspace_dir;
    }

    const bool managed_starting_or_live = is_active_run_state(eff_managed_state);
    if (!is_remote_stream && app_launch_inflight && !prev_app_launch_inflight_) {
        if (!launch_log_.has_launch() || launch_log_.complete() || launch_log_.ended()) {
            begin_new_run_epoch(/*start_launch_log=*/true);
            pending_launch_started_ = true;
        }
    }
    prev_app_launch_inflight_ = !is_remote_stream && app_launch_inflight;

    if (!is_remote_stream && !eff_managed_id.empty() && eff_managed_id != last_managed_run_id_) {
        last_managed_run_id_ = eff_managed_id;
        if (pending_launch_started_ && in.app_launch_owns_managed_run) {
            // Adopt the new managed run ID into the launch that started while in-flight.
            pending_launch_started_ = false;
        } else if (managed_starting_or_live || in.app_launch_owns_managed_run) {
            begin_new_run_epoch(/*start_launch_log=*/true);
        }
    }

    if (attached && !live_session.empty() && live_session != last_live_session_) {
        const bool had_prev = !last_live_session_.empty();
        last_live_session_ = live_session;
        launch_control_baseline_.reset();
        if (had_prev) begin_new_run_epoch(/*start_launch_log=*/false);
    } else if (!attached) {
        if (prev_attached_) begin_new_run_epoch(/*start_launch_log=*/false);
        last_live_session_.clear();
        launch_control_baseline_.reset();
    }
    prev_attached_ = attached;
    if (attached && saw_producer_alive_in_session_ && !producer_alive) {
        disconnected_in_session_ = true;
    } else if (attached && producer_alive) {
        if (disconnected_in_session_) {
            disconnected_in_session_ = false;
            launch_control_baseline_.reset();
            snapshot_history_epoch_gate();
            freshness_.clear();
            view_stamps_.clear();
            series_history_updates_.clear();
            eval_watches_.clear();
            last_bound_panel_ids_.clear();
        }
        saw_producer_alive_in_session_ = true;
    }

    // Reconcile run step against StepHistory's live retained steps when in the current epoch,
    // keeping status-bar step, transport bar ("Live N"), and panel freshness synchronized.
    bool history_matches_current_run = false;
    if (in.session) {
        const auto& history = in.session->history();
        const auto kept = history.kept_steps();
        if (awaiting_history_epoch_) {
            if (history.epoch() != baseline_history_epoch_ || kept.empty()) {
                awaiting_history_epoch_ = false;
            }
        }
        const auto attached_run = !in.attached_managed_run_id.empty() ? in.attached_managed_run_id
            : !in.live_url.empty() ? in.live_url.substr(0, in.live_url.find('?')) : live_session;
        history_matches_current_run = !awaiting_history_epoch_ &&
            (!in.live || (attached && !attached_run.empty() && history.run() == attached_run));
        if (attached && producer_alive && history_matches_current_run && !kept.empty()) {
            if (!has_step || kept.back() > step) {
                has_step = true;
                step = kept.back();
            } else if (has_step &&
                       kept.back() < std::numeric_limits<std::int64_t>::max() &&
                       step == kept.back() + 1) {
                // caliper.watch advances _CTL.n inside optimizer.step() before the
                // iteration's post-step views publish (and holds pace/pause there);
                // align with StepHistory's completed step ("Live N" in transport).
                step = kept.back();
            }
        }
    }

    if (!is_remote_stream && !eff_load_log_path.empty() &&
        !launch_log_.first_step_arrived() && !launch_log_.ended() &&
        (launch_log_.has_launch() || app_launch_inflight || managed_starting_or_live)) {
        launch_log_.poll_load_log_file(eff_load_log_path, steady_now);
    }

    const bool current_producer = !eff_managed_id.empty() ? eff_managed_id == in.attached_managed_run_id
        : !launching_new_run && in.attached_managed_run_id.empty();
    int gpu_installed = 0;
    int gpu_total = 0;
    for (const auto& ps : in.program_statuses) {
        if (ps.state == "waiting" || ps.state == "compiled" || ps.state == "running") {
            ++gpu_total;
            if (ps.state == "compiled" || ps.state == "running") {
                ++gpu_installed;
            }
        }
    }
    if (!is_remote_stream && (!in.live || (attached && current_producer)) && gpu_total > 0 &&
        launch_log_.has_launch() && !launch_log_.first_step_arrived() && !launch_log_.ended()) {
        launch_log_.set_gpu_program_counts(gpu_installed, gpu_total, steady_now);
    }

    // An initial snapshot or control report can carry a checkpoint's starting step.
    if (!is_remote_stream && current_producer && attached && producer_alive && control_step &&
        launch_log_.has_launch() && !launch_log_.first_step_arrived() && !launch_log_.ended()) {
        if (launch_control_baseline_ && *control_step > *launch_control_baseline_) {
            launch_log_.note_first_step_arrived(steady_now, *control_step);
        } else if (!launch_control_baseline_) {
            launch_control_baseline_ = control_step;
        }
    }

    // 3. Status-bar Heartbeat and Connection Pill.
    const bool managed_starting = (eff_managed_state == "starting");
    const bool managed_ended = is_ended_run_state(eff_managed_state);
    if (managed_ended && !eff_managed_id.empty()) {
        launch_log_.note_launch_ended(steady_now, in.managed_run_error.empty()
            ? std::string("Run ") + eff_managed_state + " before the first step."
            : in.managed_run_error);
        if (!producer_alive || current_producer) run_state = eff_managed_state;
    }
    const bool source_reconnecting = in.net_attachment == NetAttachment::reconnecting;
    const bool explicit_terminal = is_ended_run_state(run_state);
    const bool initial_remote_connect = is_remote_stream && attached && pending_attachment &&
        !saw_producer_alive_in_session_ && !explicit_terminal;
    const bool initial_launch_in_progress = initial_remote_connect ||
        (!saw_producer_alive_in_session_ && !source_reconnecting &&
         ((!is_remote_stream && app_launch_inflight) || managed_starting ||
          (launch_log_.has_launch() && !launch_log_.first_step_arrived() && !launch_log_.ended())));
    const bool net_reconnecting =
        is_network && attached && !producer_alive &&
        (source_reconnecting ||
         (pending_attachment && !managed_ended && !explicit_terminal && !initial_launch_in_progress));
    // Infer a terminal state only after the network retry route has been checked.
    if (is_network && attached && !producer_alive && !pending_attachment && !net_reconnecting &&
        (in.net_attachment == NetAttachment::ended || saw_producer_alive_in_session_) &&
        (run_state.empty() || run_state == "none")) {
        run_state = "finished";
    }
    const bool awaiting_first_step_launch =
        launch_log_.has_launch() && !launch_log_.first_step_arrived() && !launch_log_.ended() &&
        !managed_ended && !net_reconnecting;
    const bool launch_active =
        !settled_without_child && !launch_log_.ended() && !managed_ended && !net_reconnecting &&
        !(is_network && explicit_terminal) &&
        (initial_remote_connect ||
         ((!has_step || awaiting_first_step_launch) &&
          ((!is_remote_stream && app_launch_inflight) || managed_starting || awaiting_first_step_launch ||
           (attached && pending_attachment && !producer_alive))));

    HeartbeatInput hb;
    // A control report describes training. A retry describes the connection that carried it.
    hb.run_state = (net_reconnecting || run_state.empty()) ? std::string("none") : run_state;
    hb.attached = attached;
    hb.producer_alive = producer_alive;
    hb.has_step = has_step;
    hb.step = step;
    hb.now_ns = steady_now;
    hb.launch_active = launch_active;
    hb.launch_stage = launch_active ? launch_log_.active_stage_label() : std::string();
    heartbeat_snap_ = heartbeat_.update(hb);

    const bool conn_ended =
        !producer_alive && !launch_active && !net_reconnecting &&
        (managed_ended || (is_network && explicit_terminal) ||
         (attached && !pending_attachment));
    ConnectionInput ci;
    if (!is_remote_stream && in.device) {
        ci = connection_from_host_device(*in.device,
                                         attached,
                                         is_network,
                                         is_local_managed,
                                         producer_alive,
                                         pending_attachment,
                                         conn_ended,
                                         in.net_problem,
                                         launch_active,
                                         in.live_url);
    } else {
        // Remote streams carry no producer device or backend metadata; do not
        // substitute local viewer hardware or rename the connection label.
        if (!is_remote_stream) {
            ci.backend_name = in.renderer_name;
        }
        ci.attached = attached;
        ci.is_network_stream = is_network;
        ci.is_local_managed_run = is_local_managed;
        ci.producer_alive = producer_alive;
        ci.pending = pending_attachment;
        ci.ended = conn_ended;
        ci.starting = launch_active;
        ci.endpoint = in.live_url;
        ci.problem = in.net_problem;
    }
    connection_pill_ = evaluate_connection_pill(ci);

    // 4. Tab bindings, live view stamps, freshness, and #351 snapshot loss.
    if (!in.active_tab_id.empty()) {
        tabs_.set_active_tab(in.active_tab_id);
    }
    std::string tab_workspace;
    if (in.session) {
        tab_workspace = in.session->workspace();
    } else if (!in.tabs.empty() && !in.workspace_dir.empty()) {
        // The session's store uses a canonical workspace even while the worker is busy.
        std::error_code ec;
        tab_workspace = std::filesystem::canonical(std::filesystem::u8path(in.workspace_dir), ec).u8string();
    }
    for (const auto& tab : in.tabs) {
        if (tab.tab_id.empty() || tab.blueprint_path.empty()) continue;
        std::vector<std::string> live_srcs = cached_live_sources_for_blueprint(tab, tab_workspace);
        const auto bit = bound_tab_sources_.find(tab.tab_id);
        if (bit == bound_tab_sources_.end() || bit->second != live_srcs) {
            bound_tab_sources_[tab.tab_id] = live_srcs;
            tabs_.bind_tab_sources(tab.tab_id, std::move(live_srcs));
        }
    }

    run_ctx_.run_running = (run_state == "running" || run_state == "stepping") && producer_alive;
    run_ctx_.run_paused = (run_state == "paused" || run_state == "pausing");
    run_ctx_.run_step = has_step ? std::optional<std::int64_t>(step) : std::nullopt;
    run_ctx_.checkpoint_step = control_step;
    freshness_.set_run_paused(run_ctx_.run_paused, wall_now);

    for (const auto& obs : live_views) {
        if (obs.name.empty()) continue;
        const std::string key = "live:" + obs.name;

        ObservedViewStamp& rec = view_stamps_[key];
        const std::uint64_t prev_updates = rec.updates;
        const bool updates_changed = obs.updates > 0 && obs.updates != rec.updates;
        const bool step_advanced =
            obs.step != kStampAbsent && (rec.step == kStampAbsent || obs.step > rec.step);
        const bool step_reset_on_update =
            updates_changed && obs.step != kStampAbsent && rec.step != kStampAbsent && obs.step < rec.step;
        if (updates_changed || step_advanced || step_reset_on_update) {
            std::uint64_t updates_delta = 1;
            if (obs.updates > 0) {
                if (prev_updates > 0 && obs.updates > prev_updates) {
                    updates_delta = obs.updates - prev_updates;
                }
                rec.updates = obs.updates;
            }
            if (obs.step != kStampAbsent) {
                if (rec.step == kStampAbsent || obs.step >= rec.step || step_reset_on_update) {
                    rec.step = obs.step;
                }
            } else if (has_step) {
                if (rec.step == kStampAbsent || step >= rec.step) {
                    rec.step = step;
                }
            }
            rec.wall_ns = wall_now;
            if (rec.step != kStampAbsent || rec.wall_ns != kStampAbsent) {
                freshness_.observe_stamp(key, ViewStamp{rec.step, rec.wall_ns}, wall_now, updates_delta);
            }
        }

        if (obs.updates > 0) {
            tabs_.observe_source_revision(key, obs.updates);
        }

        // The loss carries a wire sequence. The step of a later view is not the lost step.
        if (obs.snapshot_loss.has_value()) {
            tabs_.observe_source_loss(
                loss_report_from_snapshot_loss(key, *obs.snapshot_loss, obs.client_dropped));
        } else if (obs.client_dropped > 0) {
            SourceLossReport report;
            report.source_key = key;
            report.dropped_count = obs.client_dropped;
            tabs_.observe_source_loss(report);
        }
    }

    // Feed exact per-sample step stamps for live series views so update rhythm estimation
    // stays exact even when multiple training steps coalesce between UI render frames.
    if (core && core->live_views) {
        if (caliper_live::Source* src = caliper_live_stream(core)) {
            for (const auto& v : core->live_views->views) {
                if (!v || v->kind != CALIPER_LIVE_KIND_SERIES || v->name.empty() || v->values.empty()) {
                    continue;
                }
                std::uint64_t& last_seen_updates = series_history_updates_[v->name];
                if (v->updates == 0 || v->updates == last_seen_updates) continue;
                last_seen_updates = v->updates;

                const std::size_t total = v->values.size();
                const std::size_t want = std::min<std::size_t>(total, kVictoriaMetricsIntervalWindow + 1);
                const std::uint64_t tail_first = v->first + static_cast<std::uint64_t>(total - want);
                std::vector<std::int64_t> tail_steps;
                if (src->series_steps(v->name, tail_first, want, &tail_steps)) {
                    freshness_.observe_step_history("live:" + v->name, tail_steps);
                }
            }
        }
    }

    // Map open blueprint panels to their bound live source rhythms and stamps.
    const caliper_live::RunControls* live_rc = (in.live && attached) ? in.live->controls() : nullptr;
    auto query_eval_in_flight = [&](const std::string& eval_key) -> const caliper_live::RunControls::EvalDispatch* {
        if (live_rc) {
            return live_rc->eval_in_flight_request(eval_key);
        }
        if (!in.live) {
            const auto fit = in.in_flight_eval_requests.find(eval_key);
            if (fit != in.in_flight_eval_requests.end()) return &fit->second;
        }
        return nullptr;
    };

    std::map<std::string, std::int64_t> program_every_map;
    for (const auto& ps : in.program_statuses) {
        if (ps.id.empty()) continue;
        std::int64_t ev = 1;
        if (ps.every_min.has_value() && *ps.every_min > 0) {
            ev = std::max<std::int64_t>(ev, static_cast<std::int64_t>(*ps.every_min));
        }
        if (ps.every.has_value() && *ps.every > 0) {
            ev = std::max<std::int64_t>(ev, static_cast<std::int64_t>(*ps.every));
        }
        const std::string pkey = "live:program." + ps.id;
        program_every_map[pkey] = std::max<std::int64_t>(program_every_map[pkey], ev);
    }

    auto clear_bound_panels = [&]() {
        for (const std::string& old_panel_id : last_bound_panel_ids_) {
            freshness_.bind_panel_sources(old_panel_id, {});
        }
        last_bound_panel_ids_.clear();
    };

    const bool freshness_active = attached;
    if (freshness_active && in.session) {
        const auto open = in.session->displayed_open_blueprint();
        const auto& catalog = in.session->catalog();
        const auto& history = in.session->history();
        if (open.has_value()) {
            const auto& bp = open->blueprint;
            for (const auto& prog : bp.programs) {
                if (prog.id.empty() || caliper_builder::blueprint::is_piece_instance(prog)) continue;
                const std::string pkey = "live:program." + prog.id;
                const std::int64_t bp_ev = static_cast<std::int64_t>(prog.limits.every_or_default());
                program_every_map[pkey] = std::max<std::int64_t>(1, std::max(program_every_map[pkey], bp_ev));
            }

            std::vector<std::string> current_panel_ids;
            current_panel_ids.reserve(bp.panels.size());
            for (const auto& panel : bp.panels) {
                if (!panel.id.empty()) current_panel_ids.push_back(panel.id);
            }
            for (const std::string& old_panel_id : last_bound_panel_ids_) {
                if (std::find(current_panel_ids.begin(), current_panel_ids.end(), old_panel_id) ==
                    current_panel_ids.end()) {
                    freshness_.bind_panel_sources(old_panel_id, {});
                }
            }
            last_bound_panel_ids_ = std::move(current_panel_ids);

            std::map<std::string, caliper_builder::TensorData> owned_frames;
            for (const auto& panel : bp.panels) {
                const auto root_sources = collect_panel_live_sources(bp, panel);
                if (root_sources.empty()) {
                    freshness_.bind_panel_sources(panel.id, {});
                    continue;
                }

                bool has_dynamic_source = false;
                for (const auto& rs : root_sources) {
                    if (!rs.static_history_zero) {
                        has_dynamic_source = true;
                        break;
                    }
                }

                std::vector<std::string> panel_source_keys;
                panel_source_keys.reserve(root_sources.size());
                for (const auto& rs : root_sources) {
                    if (has_dynamic_source && rs.static_history_zero) continue;

                    // Roles in one owned frame can have different request eligibility.
                    const bool scoped = !rs.evaluation_role.empty();
                    const std::string source_key =
                        scoped ? "owned:" + rs.wire_catalog_id + "/" + rs.evaluation_role : rs.wire_catalog_id;
                    SourceRhythm rhythm;
                    if (rs.is_on_demand) {
                        rhythm.kind = SourceUpdateKind::on_demand;
                        rhythm.declared_every = 1;
                        const std::string eval_key = eval_lane_key_for_catalog(rs.wire_catalog_id, rs.catalog_id);
                        const auto* flight = query_eval_in_flight(eval_key);
                        if (!flight || !flight->id) {
                            eval_watches_.erase(eval_key);
                        } else {
                            EvalRequestWatch& watch = eval_watches_[eval_key];
                            if (watch.request_id != flight->id) {
                                watch.request_id = flight->id;
                                watch.requested_at_step = flight->step.value_or(control_step.value_or(kStampAbsent));
                            } else if (watch.requested_at_step == kStampAbsent && control_step) {
                                watch.requested_at_step = *control_step;
                            }
                            if (flight->updates(rs.catalog_id, rs.wire_catalog_id)) {
                                rhythm.request_pending = true;
                                rhythm.request_step = watch.requested_at_step;
                            }
                        }
                    } else {
                        rhythm.kind = SourceUpdateKind::periodic;
                        const auto pit = program_every_map.find(rs.wire_catalog_id);
                        rhythm.declared_every = (pit != program_every_map.end()) ? pit->second : 1;
                    }
                    freshness_.set_source_rhythm(source_key, rhythm);

                    ObservedViewStamp& srec = view_stamps_[source_key];
                    if (scoped) {
                        if (!history_matches_current_run) continue;
                        if (history.frame_cursor().live) {
                            auto [frame, inserted] = owned_frames.try_emplace(rs.wire_catalog_id);
                            if (inserted) frame->second = owned_freshness_frame(*in.session, rs.wire_catalog_id);
                            const auto payload = frame->second.storage_owner();
                            if (payload.owner_before(srec.evaluation_payload) ||
                                srec.evaluation_payload.owner_before(payload)) {
                                srec.evaluation_payload = payload;
                                const auto role = caliper_builder::read_evaluation_tensor(frame->second, rs.evaluation_role);
                                if (!role.tensor.valid() || !role.step || *role.step < 0) {
                                    srec.evaluation_id.clear();
                                    freshness_.erase(source_key);
                                } else if (role.id != srec.evaluation_id || *role.step != srec.step) {
                                    srec.evaluation_id = role.id;
                                    srec.step = *role.step;
                                    // Catalog arrival metadata can belong to a newer, still unaccepted frame.
                                    freshness_.observe_stamp(source_key, ViewStamp{srec.step, wall_now}, wall_now);
                                }
                            }
                        }
                        panel_source_keys.push_back(source_key);
                        continue;
                    }

                    // Merge StepHistory and Catalog stamps directly into the single canonical
                    // view_stamps_[source_key] entry so wire observations and blueprint queries
                    // never ping-pong or overwrite paused wall-clock shifts across frames.
                    bool canonical_changed = false;
                    if (history_matches_current_run && history.frame_cursor().live) {
                        std::optional<std::int64_t> hist_step;
                        for (const std::string& sid : rs.source_ids) {
                            if (const auto h = history.at(sid, std::numeric_limits<std::int64_t>::max())) {
                                if (!hist_step || h->first > *hist_step) hist_step = h->first;
                            }
                        }
                        if (!hist_step) {
                            if (const auto h = history.at(rs.wire_catalog_id, std::numeric_limits<std::int64_t>::max())) {
                                hist_step = h->first;
                            }
                        }
                        if (!hist_step && rs.is_on_demand) {
                            if (const auto ev = history.evaluation_at(
                                    rs.wire_catalog_id, std::numeric_limits<std::int64_t>::max())) {
                                hist_step = ev->step;
                            }
                        }
                        if (hist_step.has_value() &&
                            (srec.step == kStampAbsent || *hist_step > srec.step)) {
                            srec.step = *hist_step;
                            srec.wall_ns = wall_now;
                            canonical_changed = true;
                        }
                    }
                    if (srec.wall_ns == kStampAbsent) {
                        auto desc = catalog.describe(rs.wire_catalog_id);
                        if (desc.entry && desc.entry->updated_at && !desc.entry->updated_at->empty()) {
                            if (const auto parsed_ns = parse_utc_iso8601_ns(*desc.entry->updated_at)) {
                                srec.wall_ns = *parsed_ns;
                                canonical_changed = true;
                            }
                        }
                        if (srec.step != kStampAbsent && srec.wall_ns == kStampAbsent) {
                            srec.wall_ns = wall_now;
                            canonical_changed = true;
                        }
                    }
                    if (canonical_changed && (srec.step != kStampAbsent || srec.wall_ns != kStampAbsent)) {
                        freshness_.observe_stamp(source_key, ViewStamp{srec.step, srec.wall_ns}, wall_now, 1);
                    }
                    panel_source_keys.push_back(source_key);
                }

                freshness_.bind_panel_sources(panel.id, panel_source_keys);
            }
        } else {
            clear_bound_panels();
        }
        set_panel_header_freshness_fn(&AliveHost::query_singleton_panel_freshness);
    } else if (freshness_active) {
        clear_bound_panels();
        set_panel_header_freshness_fn(&AliveHost::query_singleton_panel_freshness);
    } else {
        clear_bound_panels();
        set_panel_header_freshness_fn(nullptr);
    }

    // 5. Run Sparkline from live loss series (or throttled fallback to host MetricsStore).
    bool updated_live_sparkline = false;
    if (core && core->live_views) {
        std::vector<std::string> series_names;
        for (const auto& v : core->live_views->views) {
            if (!v || v->kind != CALIPER_LIVE_KIND_SERIES || v->values.empty()) continue;
            series_names.push_back(v->name);
        }
        if (const auto chosen_tag = select_loss_tag(series_names)) {
            for (const auto& v : core->live_views->views) {
                if (!v || v->kind != CALIPER_LIVE_KIND_SERIES || v->name != *chosen_tag) continue;
                updated_live_sparkline = true;
                if (v->name != last_sparkline_tag_ || v->updates != last_sparkline_updates_ ||
                    v->values.size() != last_sparkline_count_) {
                    std::vector<std::int64_t> steps;
                    if (caliper_live::Source* src = caliper_live_stream(core)) {
                        src->series_steps(v->name, v->first, v->values.size(), &steps);
                    }
                    const std::int64_t* step_ptr = (steps.size() == v->values.size()) ? steps.data() : nullptr;
                    sparkline_ = build_run_sparkline(v->name, v->values.data(), step_ptr, v->values.size());
                    last_sparkline_tag_ = v->name;
                    last_sparkline_updates_ = v->updates;
                    last_sparkline_count_ = v->values.size();
                }
                break;
            }
        }
    }
    if (!updated_live_sparkline) {
        if (!attached && !eff_managed_id.empty()) {
            constexpr std::int64_t kStorePollIntervalNs = 1'000'000'000LL;
            if (eff_managed_id != last_store_sparkline_run_id_ ||
                steady_now - last_store_sparkline_poll_ns_ >= kStorePollIntervalNs) {
                last_store_sparkline_run_id_ = eff_managed_id;
                last_store_sparkline_poll_ns_ = steady_now;
                auto from_store =
                    build_run_sparkline_from_store(caliper_host::host_metrics_store(), eff_managed_id);
                if (from_store.has_data) {
                    sparkline_ = std::move(from_store);
                }
            }
        } else if (!attached && eff_managed_id.empty()) {
            sparkline_ = {};
            last_sparkline_tag_.clear();
            last_sparkline_updates_ = 0;
            last_sparkline_count_ = 0;
        }
    }

    // 6. Agent Presence from side chat + pending command approvals.
    std::vector<caliper_builder::PendingApproval> pending_approvals;
    if (in.session) {
        pending_approvals = in.session->registry().pending_approvals();
    }
    if (in.side_chat) {
        presence_ = summarize_agent_presence(*in.side_chat, pending_approvals);
    } else if (!pending_approvals.empty()) {
        presence_ = summarize_agent_presence(caliper_host::ChatHeader{}, {}, pending_approvals);
    } else {
        presence_ = {};
    }
}

TabMark AliveHost::tab_mark(std::string_view tab_id, bool is_selected) const {
    if (!has_synced_ || tab_id.empty()) {
        TabMark empty;
        empty.tab_id = std::string(tab_id);
        empty.is_active = is_selected;
        return empty;
    }
    TabMark mark = tabs_.mark_for(tab_id);
    mark.is_active = is_selected;
    if (is_selected) {
        mark.has_unread_data = false;
    }
    return mark;
}

std::optional<PanelHeaderFreshness> AliveHost::panel_header_freshness(std::string_view panel_id) const {
    if (!has_synced_ || panel_id.empty()) return std::nullopt;
    const ViewFreshness vf = freshness_.evaluate(panel_id, last_wall_now_ns_, run_ctx_);
    if (!vf.has_data || vf.step_text.empty()) return std::nullopt;
    PanelHeaderFreshness out;
    out.step_text = vf.step_text;
    out.age_text = vf.age_text;
    out.is_behind = vf.is_behind;
    return out;
}

void AliveHost::draw_header_items(float right_edge_x, std::map<std::string, ImRect>* items) {
    if (!has_synced_) return;
    const float scale = ui_scale();

    if (sparkline_.has_data) {
        const float avail = right_edge_x - ImGui::GetCursorPosX() - sternbild::metric::pad;
        if (avail >= estimate_sparkline_width(sparkline_, scale)) {
            ImGui::Separator();
            const ImRect bb = draw_run_sparkline(sparkline_);
            if (items && bb.GetWidth() > 0.0f && bb.GetHeight() > 0.0f) {
                (*items)["alive:sparkline"] = bb;
            }
        }
    }

    if (presence_.kind != AgentActivityKind::none && !presence_.text.empty()) {
        const float avail = right_edge_x - ImGui::GetCursorPosX() - sternbild::metric::pad;
        if (avail >= estimate_presence_width(presence_, scale)) {
            ImGui::Separator();
            const ImRect bb = draw_agent_presence(presence_);
            if (items && bb.GetWidth() > 0.0f && bb.GetHeight() > 0.0f) {
                (*items)["alive:agent-presence"] = bb;
            }
        }
    }
}

void AliveHost::draw_status_items(std::map<std::string, ImRect>* items) {
    if (!has_synced_) return;

    draw_status_separator_dot();
    bool clicked = false;
    const bool has_log = launch_log_.has_launch();
    const ImRect hb_bb = draw_status_heartbeat(heartbeat_snap_, &clicked, has_log);
    if (clicked && has_log) {
        launch_log_.toggle_details();
    }
    if (items && hb_bb.GetWidth() > 0.0f && hb_bb.GetHeight() > 0.0f) {
        (*items)["alive:status-heartbeat"] = hb_bb;
    }

    draw_status_separator_dot();
    const ImRect pill_bb = draw_connection_pill(connection_pill_);
    if (items && pill_bb.GetWidth() > 0.0f && pill_bb.GetHeight() > 0.0f) {
        (*items)["alive:connection-pill"] = pill_bb;
    }
}

void AliveHost::draw_launch_log_overlay(const ImRect& work_area, std::map<std::string, ImRect>* items) {
    if (build_mode_ || !has_synced_ || !launch_log_.has_launch()) return;
    if (!launch_log_.should_show_content_bar() && !launch_log_.should_show_details_dropdown()) return;

    ImRect details_btn;
    ImRect close_btn;
    caliper_alive::draw_launch_log_overlay(
        work_area, launch_log_, last_steady_now_ns_, 0.0f, &details_btn, &close_btn);
    if (items) {
        if (details_btn.GetWidth() > 0.0f && details_btn.GetHeight() > 0.0f) {
            (*items)["alive:launch-details"] = details_btn;
        }
        if (close_btn.GetWidth() > 0.0f && close_btn.GetHeight() > 0.0f) {
            (*items)["alive:launch-close"] = close_btn;
        }
    }
}

void AliveHost::draw_tab_marks(const ImRect& tab_rect,
                               float label_end_x,
                               std::string_view tab_id,
                               bool is_selected) const {
    if (!has_synced_) return;
    const TabMark mark = tab_mark(tab_id, is_selected);
    draw_tab_activity_marks_after_label(ImGui::GetWindowDrawList(), tab_rect, label_end_x, mark, 0.0f);
}

void AliveHost::draw_tab_loss_tooltip(std::string_view tab_id, bool is_selected) const {
    if (!has_synced_) return;
    const TabMark mark = tab_mark(tab_id, is_selected);
    if (mark.has_snapshot_loss && !mark.loss_tooltip.empty() && ImGui::BeginItemTooltip()) {
        ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
        ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::warning);
        ImGui::TextUnformatted(mark.loss_tooltip.data(), mark.loss_tooltip.data() + mark.loss_tooltip.size());
        ImGui::PopStyleColor();
        ImGui::PopFont();
        ImGui::EndTooltip();
    }
}

AliveHost& alive_host() {
    static AliveHost host;
    return host;
}

void set_host_build_mode(bool build_mode) {
    alive_host().set_build_mode(build_mode);
}

void draw_host_header_alive_items(float right_edge_x, std::map<std::string, ImRect>* items) {
    alive_host().draw_header_items(right_edge_x, items);
}

void draw_host_alive_status_items(std::map<std::string, ImRect>* items) {
    alive_host().draw_status_items(items);
}

void draw_host_launch_log_overlay(const ImRect& work_area, std::map<std::string, ImRect>* items) {
    alive_host().draw_launch_log_overlay(work_area, items);
}

TabMark host_tab_activity(std::string_view tab_id, bool is_selected) {
    return alive_host().tab_mark(tab_id, is_selected);
}

void draw_host_tab_marks(const ImRect& tab_rect, float label_end_x, std::string_view tab_id, bool is_selected) {
    alive_host().draw_tab_marks(tab_rect, label_end_x, tab_id, is_selected);
}

void draw_host_tab_loss_tooltip(std::string_view tab_id, bool is_selected) {
    alive_host().draw_tab_loss_tooltip(tab_id, is_selected);
}

}  // namespace caliper_alive
