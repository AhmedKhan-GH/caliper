#include "alive/tab_activity.h"

#include "alive/reason_line.h"
#include "live/live_source.h"

#include <cctype>

namespace caliper_alive {

namespace {

std::string title_case_ascii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    bool start_word = true;
    for (char ch : text) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (std::isspace(uch)) {
            out.push_back(ch);
            start_word = true;
        } else if (start_word && std::islower(uch)) {
            out.push_back(static_cast<char>(std::toupper(uch)));
            start_word = false;
        } else {
            out.push_back(ch);
            start_word = false;
        }
    }
    return out;
}

std::string humanize_loss_source(std::string_view source_key) {
    if (source_key.empty()) return "live stream";
    return title_case_ascii(humanize_source_name(source_key));
}

std::string format_single_loss_line(const std::string& source_key,
                                    std::uint64_t last_dropped_count,
                                    std::optional<std::int64_t> at_step,
                                    const std::string& detail) {
    const std::string label = humanize_loss_source(source_key);
    std::string line;
    if (last_dropped_count > 0 && at_step.has_value()) {
        line = std::to_string(last_dropped_count) +
               (last_dropped_count == 1 ? " snapshot lost on " : " snapshots lost on ") +
               label + " (step " + std::to_string(*at_step) + ")";
    } else if (last_dropped_count > 0) {
        line = std::to_string(last_dropped_count) +
               (last_dropped_count == 1 ? " snapshot lost on " : " snapshots lost on ") +
               label;
    } else if (at_step.has_value()) {
        line = "Snapshots lost on " + label + " at step " + std::to_string(*at_step);
    } else {
        line = "Snapshots lost on " + label;
    }
    if (!detail.empty()) {
        line += ": ";
        line += detail;
    }
    return line;
}

}  // namespace

SourceLossReport loss_report_from_snapshot_loss(std::string_view source_key,
                                                const caliper_live::SnapshotLoss& loss,
                                                std::uint64_t dropped_count,
                                                std::optional<std::int64_t> at_step,
                                                std::string_view detail) {
    SourceLossReport report;
    report.source_key = std::string(source_key);
    report.loss_seq = loss.seq;
    report.dropped_count = dropped_count;
    report.at_step = at_step;
    report.detail = std::string(detail);
    return report;
}

SourceLossReport loss_report_from_snapshot_loss(std::string_view source_key,
                                                const caliper_live::SnapshotLoss& loss,
                                                std::string_view detail) {
    return loss_report_from_snapshot_loss(source_key, loss, 0, std::nullopt, detail);
}

bool TabActivityTracker::apply_loss_state(LossState& state,
                                          const SourceLossReport& report,
                                          std::uint64_t* added_events) {
    const bool seq_advanced = report.loss_seq > state.last_loss_seq;
    const bool drops_advanced = report.dropped_count > state.last_dropped_count;
    const bool step_advanced =
        report.at_step.has_value() && (!state.last_step.has_value() || *report.at_step != *state.last_step);
    if (!seq_advanced && !drops_advanced && !step_advanced) {
        if (added_events) *added_events = 0;
        return false;
    }

    std::uint64_t delta = 0;
    if (drops_advanced) {
        delta = report.dropped_count - state.last_dropped_count;
        state.last_dropped_count = report.dropped_count;
    }
    if (seq_advanced) {
        state.last_loss_seq = report.loss_seq;
        if (delta == 0) {
            delta = 1;
        }
    }
    if (step_advanced) {
        state.last_step = report.at_step;
        if (delta == 0) {
            delta = 1;
        }
    }
    state.events += delta;
    if (!report.detail.empty()) {
        state.detail = report.detail;
    }
    if (added_events) *added_events = delta;
    return true;
}

void TabActivityTracker::rebuild_loss_summary(TabState& tab) {
    tab.lost_events = 0;
    tab.loss_tooltip.clear();
    for (const auto& entry : tab.losses) {
        const LossState& loss = entry.second;
        if (loss.events == 0) continue;
        tab.lost_events += loss.events;
        if (!tab.loss_tooltip.empty()) {
            tab.loss_tooltip += '\n';
        }
        tab.loss_tooltip += format_single_loss_line(
            entry.first, loss.last_dropped_count, loss.last_step, loss.detail);
    }
}

TabActivityTracker::TabState& TabActivityTracker::ensure_tab(std::string_view tab_id) {
    auto it = tabs_.find(tab_id);
    if (it != tabs_.end()) return it->second;
    return tabs_.emplace(std::string(tab_id), TabState{}).first->second;
}

void TabActivityTracker::set_active_tab(std::string_view tab_id) {
    active_tab_ = std::string(tab_id);
    if (tab_id.empty()) return;

    TabState& tab = ensure_tab(tab_id);
    tab.has_unread_data = false;
    if (tab.has_direct_revision) {
        tab.seen_direct_revision = tab.current_direct_revision;
    }
    for (const std::string& source_key : tab.bound_sources) {
        const auto rev_it = source_revisions_.find(source_key);
        if (rev_it != source_revisions_.end()) {
            tab.seen_source_revisions[source_key] = rev_it->second;
        }
    }
}

void TabActivityTracker::bind_tab_sources(std::string_view tab_id, std::vector<std::string> source_keys) {
    if (tab_id.empty()) return;

    TabState& tab = ensure_tab(tab_id);
    std::set<std::string> next_sources;
    for (std::string& key : source_keys) {
        if (!key.empty()) {
            next_sources.insert(std::move(key));
        }
    }

    for (auto it = tab.seen_source_revisions.begin(); it != tab.seen_source_revisions.end();) {
        if (next_sources.find(it->first) == next_sources.end()) {
            it = tab.seen_source_revisions.erase(it);
        } else {
            ++it;
        }
    }

    for (auto it = tab.losses.begin(); it != tab.losses.end();) {
        if (next_sources.find(it->first) == next_sources.end()) {
            it = tab.losses.erase(it);
        } else {
            ++it;
        }
    }

    for (const std::string& key : next_sources) {
        const bool was_bound = tab.bound_sources.find(key) != tab.bound_sources.end();
        if (!was_bound) {
            const auto rev_it = source_revisions_.find(key);
            if (rev_it != source_revisions_.end()) {
                tab.seen_source_revisions[key] = rev_it->second;
            }
            const auto loss_it = source_losses_.find(key);
            if (loss_it != source_losses_.end() && loss_it->second.events > 0) {
                auto& tab_loss = tab.losses[key];
                if (loss_it->second.events > tab_loss.events ||
                    loss_it->second.last_loss_seq > tab_loss.last_loss_seq ||
                    loss_it->second.last_dropped_count > tab_loss.last_dropped_count) {
                    tab_loss = loss_it->second;
                }
            }
        }
    }

    tab.bound_sources = std::move(next_sources);
    if (tab_id == active_tab_) {
        tab.has_unread_data = false;
    } else {
        bool unread = tab.has_direct_revision && tab.current_direct_revision > tab.seen_direct_revision;
        if (!unread) {
            for (const std::string& key : tab.bound_sources) {
                const auto rev_it = source_revisions_.find(key);
                if (rev_it == source_revisions_.end()) continue;
                const auto seen_it = tab.seen_source_revisions.find(key);
                if (seen_it == tab.seen_source_revisions.end() || rev_it->second > seen_it->second) {
                    unread = true;
                    break;
                }
            }
        }
        tab.has_unread_data = unread;
    }
    rebuild_loss_summary(tab);
}

void TabActivityTracker::observe_source_revision(std::string_view source_key, std::uint64_t revision) {
    if (source_key.empty()) return;

    auto rev_it = source_revisions_.find(source_key);
    if (rev_it == source_revisions_.end()) {
        // First observation establishes baseline without false unread dots.
        const std::string key(source_key);
        source_revisions_.emplace(key, revision);
        for (auto& entry : tabs_) {
            TabState& tab = entry.second;
            if (tab.bound_sources.find(key) != tab.bound_sources.end()) {
                tab.seen_source_revisions[key] = revision;
            }
        }
        return;
    }

    if (revision <= rev_it->second) {
        return;
    }
    rev_it->second = revision;
    const std::string& key = rev_it->first;

    for (auto& entry : tabs_) {
        const std::string& tab_id = entry.first;
        TabState& tab = entry.second;
        if (tab.bound_sources.find(key) == tab.bound_sources.end()) continue;

        if (tab_id == active_tab_) {
            tab.seen_source_revisions[key] = revision;
            tab.has_unread_data = false;
        } else {
            const auto seen_it = tab.seen_source_revisions.find(key);
            if (seen_it == tab.seen_source_revisions.end() || revision > seen_it->second) {
                tab.has_unread_data = true;
            }
        }
    }
}

void TabActivityTracker::observe_tab_revision(std::string_view tab_id, std::uint64_t revision) {
    if (tab_id.empty()) return;

    TabState& tab = ensure_tab(tab_id);
    if (!tab.has_direct_revision) {
        tab.has_direct_revision = true;
        tab.seen_direct_revision = revision;
        tab.current_direct_revision = revision;
        return;
    }

    if (revision <= tab.current_direct_revision) {
        return;
    }
    tab.current_direct_revision = revision;
    if (tab_id == active_tab_) {
        tab.seen_direct_revision = revision;
        tab.has_unread_data = false;
    } else if (revision > tab.seen_direct_revision) {
        tab.has_unread_data = true;
    }
}

void TabActivityTracker::observe_source_loss(const SourceLossReport& report) {
    if (report.source_key.empty()) return;

    LossState& global_loss = source_losses_[report.source_key];
    const bool global_changed = apply_loss_state(global_loss, report, nullptr);

    for (auto& entry : tabs_) {
        TabState& tab = entry.second;
        if (tab.bound_sources.find(report.source_key) == tab.bound_sources.end()) continue;
        LossState& tab_loss = tab.losses[report.source_key];
        if (apply_loss_state(tab_loss, report, nullptr) || global_changed) {
            rebuild_loss_summary(tab);
        }
    }
}

void TabActivityTracker::observe_tab_loss(std::string_view tab_id, const SourceLossReport& report) {
    if (tab_id.empty()) return;

    TabState& tab = ensure_tab(tab_id);
    LossState& tab_loss = tab.losses[report.source_key];
    if (apply_loss_state(tab_loss, report, nullptr)) {
        rebuild_loss_summary(tab);
    }
}

void TabActivityTracker::reset_run_epoch() {
    source_revisions_.clear();
    source_losses_.clear();
    for (auto& entry : tabs_) {
        TabState& tab = entry.second;
        tab.seen_source_revisions.clear();
        tab.has_direct_revision = false;
        tab.seen_direct_revision = 0;
        tab.current_direct_revision = 0;
        tab.has_unread_data = false;
        tab.losses.clear();
        tab.lost_events = 0;
        tab.loss_tooltip.clear();
    }
}

TabMark TabActivityTracker::mark_for(std::string_view tab_id) const {
    TabMark mark;
    mark.tab_id = std::string(tab_id);
    mark.is_active = !tab_id.empty() && tab_id == active_tab_;

    const auto it = tabs_.find(tab_id);
    if (it == tabs_.end()) return mark;

    const TabState& tab = it->second;
    mark.has_unread_data = !mark.is_active && tab.has_unread_data;
    mark.has_snapshot_loss = tab.lost_events > 0;
    mark.lost_events = tab.lost_events;
    mark.loss_tooltip = tab.loss_tooltip;
    return mark;
}

void TabActivityTracker::remove_tab(std::string_view tab_id) {
    const auto it = tabs_.find(tab_id);
    if (it != tabs_.end()) {
        tabs_.erase(it);
    }
    if (active_tab_ == tab_id) {
        active_tab_.clear();
    }
}

void TabActivityTracker::clear() {
    active_tab_.clear();
    tabs_.clear();
    source_revisions_.clear();
    source_losses_.clear();
}

}  // namespace caliper_alive
