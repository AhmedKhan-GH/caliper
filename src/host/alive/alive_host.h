#pragma once

#include <imgui.h>
#include <imgui_internal.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#if defined(CALIPER_WITH_ALIVE) && CALIPER_WITH_ALIVE

#include "alive/agent_presence.h"
#include "alive/connection_pill.h"
#include "alive/freshness.h"
#include "alive/heartbeat.h"
#include "alive/launch_log.h"
#include "alive/reason_line.h"
#include "alive/run_sparkline.h"
#include "alive/tab_activity.h"
#include "alive/view_header_format.h"
#include "device_query.h"
#include "live/live_controls.h"
#include "live/live_net_source.h"

#include <caliper_builder/session/program_host.h>

struct CaliperCore;

namespace caliper_builder {
class Session;
}  // namespace caliper_builder

namespace caliper_live {
class Attachment;
}  // namespace caliper_live

namespace caliper_alive {

// Steady monotonic clock in nanoseconds matching Python's time.monotonic_ns()
// and caliper_load::now() (CLOCK_UPTIME_RAW on Apple, steady_clock elsewhere).
std::int64_t now_steady_ns();

// Unix wall clock in nanoseconds matching UTC ISO-8601 timestamps in LiveCatalog.
std::int64_t now_wall_ns();

struct AliveTabSpec {
    std::string tab_id;
    std::string blueprint_path;
};

struct ObservedLiveView {
    std::string name;
    std::uint64_t updates = 0;
    std::int64_t step = kStampAbsent;
    std::uint64_t client_dropped = 0;
    std::optional<caliper_live::SnapshotLoss> snapshot_loss;
};

struct AliveHostFrameInput {
    std::int64_t steady_now_ns = 0;
    std::int64_t wall_now_ns = 0;
    std::string renderer_name;
    const caliper_host::DeviceInfo* device = nullptr;
    std::string workspace_dir;
    bool build_mode = false;

    // Launch and managed run state.
    bool app_launch_inflight = false;
    // An empty result means the request settled without starting a child.
    std::optional<std::string> app_launch_without_child;
    bool app_launch_owns_managed_run = false;
    std::string managed_run_id;
    std::string managed_run_state;
    std::string managed_run_error;
    std::string attached_managed_run_id;
    std::string load_log_path;

    // Live stream attachment (when non-null, stream state and views are read from it).
    const caliper_live::Attachment* live = nullptr;
    std::string live_url;
    std::optional<caliper_live::NetSource::AttachmentState> net_attachment;
    std::string net_problem;
    void read_network_attachment(CaliperCore* core);

    // Optional fallback live stream inputs used when live == nullptr (headless unit tests).
    bool attached = false;
    bool producer_alive = false;
    bool live_pending = false;
    std::string live_session;
    std::string live_run_state;
    std::optional<std::int64_t> live_step;
    std::vector<ObservedLiveView> live_views;
    // Optional fallback dispatched evaluations keyed by RunControls eval lane key
    // ("owned:<52-hex>", "<key>", or "") when live == nullptr (headless unit tests).
    std::map<std::string, caliper_live::RunControls::EvalDispatch> in_flight_eval_requests;

    // Session, open tabs, GPU programs, and side chat.
    caliper_builder::Session* session = nullptr;
    std::vector<AliveTabSpec> tabs;
    std::string active_tab_id;
    std::vector<caliper_builder::ProgramStatus> program_statuses;
    const caliper_host::SideChat* side_chat = nullptr;
};

class AliveHost {
public:
    AliveHost() = default;
    ~AliveHost();
    AliveHost(const AliveHost&) = delete;
    AliveHost& operator=(const AliveHost&) = delete;

    void sync(const AliveHostFrameInput& input);
    void reset();

    bool has_synced() const { return has_synced_; }
    void set_build_mode(bool build_mode) { build_mode_ = build_mode; }
    bool build_mode() const { return build_mode_; }
    std::int64_t steady_now_ns() const { return last_steady_now_ns_; }
    std::int64_t wall_now_ns() const { return last_wall_now_ns_; }

    const HeartbeatSnapshot& heartbeat() const { return heartbeat_snap_; }
    const ConnectionPillModel& connection() const { return connection_pill_; }
    const SparklineModel& sparkline() const { return sparkline_; }
    const AgentPresenceSnapshot& agent_presence() const { return presence_; }
    LaunchLog& launch_log() { return launch_log_; }
    const LaunchLog& launch_log() const { return launch_log_; }
    const FreshnessTracker& freshness() const { return freshness_; }
    const TabActivityTracker& tabs() const { return tabs_; }

    TabMark tab_mark(std::string_view tab_id, bool is_selected) const;
    std::optional<PanelHeaderFreshness> panel_header_freshness(std::string_view panel_id) const;

    void draw_header_items(float right_edge_x, std::map<std::string, ImRect>* items = nullptr);
    void draw_status_items(std::map<std::string, ImRect>* items = nullptr);
    void draw_launch_log_overlay(const ImRect& work_area, std::map<std::string, ImRect>* items = nullptr);
    void draw_tab_marks(const ImRect& tab_rect, float label_end_x, std::string_view tab_id, bool is_selected) const;
    void draw_tab_loss_tooltip(std::string_view tab_id, bool is_selected) const;

private:
    struct ObservedViewStamp {
        std::int64_t step = kStampAbsent;
        std::uint64_t updates = 0;
        std::int64_t wall_ns = kStampAbsent;
        std::weak_ptr<const void> evaluation_payload;
        std::string evaluation_id;
    };

    struct EvalRequestWatch {
        std::uint32_t request_id = 0;
        std::int64_t requested_at_step = kStampAbsent;
    };

    struct CachedTabSources {
        std::uint64_t mtime_ticks = 0;
        bool has_mtime = false;
        std::vector<std::string> live_sources;
    };

    static std::optional<PanelHeaderFreshness> query_singleton_panel_freshness(std::string_view panel_id);

    std::vector<std::string> cached_live_sources_for_blueprint(const AliveTabSpec& tab, const std::string& workspace);

    bool has_synced_ = false;
    bool build_mode_ = false;
    bool prev_app_launch_inflight_ = false;
    bool pending_launch_started_ = false;
    std::optional<std::int64_t> launch_control_baseline_;
    bool prev_attached_ = false;
    bool saw_producer_alive_in_session_ = false;
    bool disconnected_in_session_ = false;
    bool awaiting_history_epoch_ = false;
    std::uint64_t baseline_history_epoch_ = 0;
    std::int64_t last_steady_now_ns_ = 0;
    std::int64_t last_wall_now_ns_ = 0;
    std::string last_workspace_dir_;
    std::string last_managed_run_id_;
    std::string last_live_session_;
    std::string last_sparkline_tag_;
    std::uint64_t last_sparkline_updates_ = 0;
    std::size_t last_sparkline_count_ = 0;
    std::int64_t last_store_sparkline_poll_ns_ = 0;
    std::string last_store_sparkline_run_id_;

    HeartbeatTracker heartbeat_;
    HeartbeatSnapshot heartbeat_snap_;
    ConnectionPillModel connection_pill_;
    FreshnessTracker freshness_;
    FreshnessRunContext run_ctx_;
    TabActivityTracker tabs_;
    SparklineModel sparkline_;
    AgentPresenceSnapshot presence_;
    LaunchLog launch_log_;

    std::map<std::string, ObservedViewStamp, std::less<>> view_stamps_;
    std::map<std::string, std::uint64_t, std::less<>> series_history_updates_;
    std::map<std::string, EvalRequestWatch> eval_watches_;
    std::vector<std::string> last_bound_panel_ids_;
    std::map<std::tuple<std::string, std::string, std::string>, CachedTabSources> tab_source_cache_;
    std::map<std::string, std::vector<std::string>> bound_tab_sources_;
};

AliveHost& alive_host();

void set_host_build_mode(bool build_mode);
void draw_host_header_alive_items(float right_edge_x, std::map<std::string, ImRect>* items = nullptr);
void draw_host_alive_status_items(std::map<std::string, ImRect>* items = nullptr);
void draw_host_launch_log_overlay(const ImRect& work_area, std::map<std::string, ImRect>* items = nullptr);
TabMark host_tab_activity(std::string_view tab_id, bool is_selected);
void draw_host_tab_marks(const ImRect& tab_rect, float label_end_x, std::string_view tab_id, bool is_selected);
void draw_host_tab_loss_tooltip(std::string_view tab_id, bool is_selected);

}  // namespace caliper_alive

#else  // !(defined(CALIPER_WITH_ALIVE) && CALIPER_WITH_ALIVE)

namespace caliper_alive {

struct TabMark {
    std::string tab_id;
    bool is_active = false;
    bool has_unread_data = false;
    bool has_snapshot_loss = false;
    std::uint64_t lost_events = 0;
    std::string loss_tooltip;
};

inline void set_host_build_mode(bool) {}
inline void draw_host_header_alive_items(float, std::map<std::string, ImRect>* = nullptr) {}
inline void draw_host_alive_status_items(std::map<std::string, ImRect>* = nullptr) {}
inline void draw_host_launch_log_overlay(const ImRect&, std::map<std::string, ImRect>* = nullptr) {}
inline TabMark host_tab_activity(std::string_view tab_id, bool is_selected) {
    TabMark mark;
    mark.tab_id = std::string(tab_id);
    mark.is_active = is_selected;
    return mark;
}
inline void draw_host_tab_marks(const ImRect&, float, std::string_view, bool) {}
inline void draw_host_tab_loss_tooltip(std::string_view, bool) {}

}  // namespace caliper_alive

#endif
