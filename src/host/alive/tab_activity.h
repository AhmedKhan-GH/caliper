#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_live {
struct SnapshotLoss;
}  // namespace caliper_live

namespace caliper_alive {

struct SourceLossReport {
    std::string source_key;
    std::uint64_t loss_seq = 0;
    std::uint64_t dropped_count = 0;
    std::optional<std::int64_t> at_step;
    std::string detail;
    std::optional<std::uint32_t> subscription;
};

struct TabMark {
    std::string tab_id;
    bool is_active = false;
    bool has_unread_data = false;
    bool has_snapshot_loss = false;
    std::uint64_t lost_events = 0;
    std::string loss_tooltip;
};

using TabActivityState = TabMark;

SourceLossReport loss_report_from_snapshot_loss(std::string_view source_key,
                                                const caliper_live::SnapshotLoss& loss,
                                                std::uint64_t dropped_count = 0,
                                                std::optional<std::int64_t> at_step = std::nullopt,
                                                std::string_view detail = {});

SourceLossReport loss_report_from_snapshot_loss(std::string_view source_key,
                                                const caliper_live::SnapshotLoss& loss,
                                                std::string_view detail);

class TabActivityTracker {
public:
    void set_active_tab(std::string_view tab_id);
    void bind_tab_sources(std::string_view tab_id, std::vector<std::string> source_keys);

    void observe_source_revision(std::string_view source_key, std::uint64_t revision);
    void observe_tab_revision(std::string_view tab_id, std::uint64_t revision);

    void observe_source_loss(const SourceLossReport& report);
    void observe_tab_loss(std::string_view tab_id, const SourceLossReport& report);

    void reset_run_epoch();
    TabMark mark_for(std::string_view tab_id) const;

    const std::string& active_tab() const { return active_tab_; }
    void remove_tab(std::string_view tab_id);
    void clear();

private:
    struct LossState {
        std::uint64_t last_loss_seq = 0;
        std::optional<std::uint32_t> last_subscription;
        std::uint64_t last_dropped_count = 0;
        std::optional<std::int64_t> last_step;
        std::uint64_t events = 0;
        std::string detail;
    };

    struct TabState {
        std::set<std::string> bound_sources;
        std::map<std::string, std::uint64_t, std::less<>> seen_source_revisions;
        bool has_direct_revision = false;
        std::uint64_t seen_direct_revision = 0;
        std::uint64_t current_direct_revision = 0;
        bool has_unread_data = false;
        std::map<std::string, LossState, std::less<>> losses;
        std::uint64_t lost_events = 0;
        std::string loss_tooltip;
    };

    static bool apply_loss_state(LossState& state, const SourceLossReport& report, std::uint64_t* added_events);
    static void rebuild_loss_summary(TabState& tab);

    TabState& ensure_tab(std::string_view tab_id);

    std::string active_tab_;
    std::map<std::string, TabState, std::less<>> tabs_;
    std::map<std::string, std::uint64_t, std::less<>> source_revisions_;
    std::map<std::string, LossState, std::less<>> source_losses_;
};

}  // namespace caliper_alive
