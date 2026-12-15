#pragma once

#include "ui_piece/ui_vm.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_ui {

struct UiDispatchSnapshot {
    const nlohmann::json& states;
    const std::map<std::string, double>& params;
    const std::map<std::string, UiKeySpaceSnapshot>& key_spaces;
    const nlohmann::json& selections;
    std::string_view run;
    std::optional<std::int64_t> cursor_step;
};

struct UiStagedScan {
    struct KeySpaceStageSnapshot {
        std::map<std::string, UiKeySpaceSnapshot> key_spaces;
        nlohmann::json selections = nlohmann::json::object();
    };

    nlohmann::json writes = nlohmann::json::object();
    // Run and cursor identity captured at the first staged scan stage.
    bool has_origin = false;
    std::string origin_run;
    std::optional<std::int64_t> origin_cursor_step;
    // Per-dependency display baselines recorded on first touch across scan stages.
    std::map<std::string, std::optional<nlohmann::json>> state_baselines;
    std::map<std::string, std::optional<double>> param_baselines;
    std::vector<KeySpaceStageSnapshot> key_space_stage_snapshots;
    std::map<std::string, std::size_t> key_space_baseline_stage;

    bool active() const { return has_origin || (writes.is_object() && !writes.empty()); }
    bool has_writes() const { return writes.is_object() && !writes.empty(); }

    void clear() {
        writes = nlohmann::json::object();
        has_origin = false;
        origin_run.clear();
        origin_cursor_step.reset();
        state_baselines.clear();
        param_baselines.clear();
        key_space_stage_snapshots.clear();
        key_space_baseline_stage.clear();
    }

    void record_stage(const UiDispatchSnapshot& stage_before,
                      const std::set<std::string>& state_reads,
                      const std::set<std::string>& param_reads,
                      const std::set<std::string>& key_space_reads,
                      const std::vector<UiStateWrite>& stage_writes) {
        if (!has_origin) {
            has_origin = true;
            origin_run = std::string(stage_before.run);
            origin_cursor_step = stage_before.cursor_step;
        }
        const auto record_state = [&](const std::string& id) {
            if (state_baselines.find(id) != state_baselines.end()) return;
            if (stage_before.states.is_object()) {
                if (const auto it = stage_before.states.find(id); it != stage_before.states.end()) {
                    state_baselines.emplace(id, *it);
                    return;
                }
            }
            state_baselines.emplace(id, std::nullopt);
        };
        for (const auto& id : state_reads) record_state(id);
        for (const auto& write : stage_writes) {
            record_state(write.id);
            writes[write.id] = write.value;
        }
        for (const auto& key : param_reads) {
            if (param_baselines.find(key) != param_baselines.end()) continue;
            const auto it = stage_before.params.find(key);
            param_baselines.emplace(
                key, it == stage_before.params.end() ? std::nullopt : std::optional<double>(it->second));
        }
        std::optional<std::size_t> stage_ks_idx;
        for (const auto& space : key_space_reads) {
            if (key_space_baseline_stage.find(space) != key_space_baseline_stage.end()) continue;
            if (!stage_ks_idx.has_value()) {
                stage_ks_idx = key_space_stage_snapshots.size();
                key_space_stage_snapshots.push_back({stage_before.key_spaces, stage_before.selections});
            }
            key_space_baseline_stage.emplace(space, *stage_ks_idx);
        }
    }
};

struct UiSnapshotFilterResult {
    bool dropped_effects = false;
    bool dropped_picks = false;
    bool key_space_conflict = false;
    std::set<std::string> changed_spaces;
    std::set<std::string> skipped_mask_spaces;
};

inline std::optional<std::int64_t> ui_cursor_step(const UiFrameInput& input) {
    return input.cursor.live ? std::nullopt : std::optional<std::int64_t>(input.cursor.step);
}

inline UiDispatchSnapshot make_dispatch_snapshot(const UiFrameInput& input) {
    return {input.states, input.params, input.key_spaces, input.selections, input.run, ui_cursor_step(input)};
}

inline UiDispatchSnapshot make_dispatch_snapshot(const UiFrameInput& input,
                                                 const nlohmann::json& display_states) {
    return {display_states, input.params, input.key_spaces, input.selections, input.run, ui_cursor_step(input)};
}

inline bool state_key_changed(const nlohmann::json& before_states,
                              const nlohmann::json& now_states,
                              const std::string& id) {
    const bool before_obj = before_states.is_object();
    const bool now_obj = now_states.is_object();
    const auto before = before_obj ? before_states.find(id) : before_states.end();
    const auto now = now_obj ? now_states.find(id) : now_states.end();
    const bool has_before = before_obj && before != before_states.end();
    const bool has_now = now_obj && now != now_states.end();
    if (!has_before) return has_now;
    return !has_now || *before != *now;
}

inline bool state_baseline_changed(const std::optional<nlohmann::json>& before_val,
                                   const nlohmann::json& now_states,
                                   const std::string& id) {
    const bool now_obj = now_states.is_object();
    const auto now = now_obj ? now_states.find(id) : now_states.end();
    const bool has_now = now_obj && now != now_states.end();
    if (!before_val.has_value()) return has_now;
    return !has_now || *before_val != *now;
}

inline bool param_key_changed(const std::map<std::string, double>& before_params,
                              const std::map<std::string, double>& now_params,
                              const std::string& id) {
    const auto before = before_params.find(id);
    const auto now = now_params.find(id);
    const bool has_before = before != before_params.end();
    const bool has_now = now != now_params.end();
    if (!has_before) return has_now;
    if (!has_now) return true;
    return before->second != now->second &&
           !(std::isnan(before->second) && std::isnan(now->second));
}

inline bool param_baseline_changed(const std::optional<double>& before_val,
                                   const std::map<std::string, double>& now_params,
                                   const std::string& id) {
    const auto now = now_params.find(id);
    const bool has_now = now != now_params.end();
    if (!before_val.has_value()) return has_now;
    if (!has_now) return true;
    return *before_val != now->second &&
           !(std::isnan(*before_val) && std::isnan(now->second));
}

inline bool same_opt_double(const std::optional<double>& a, const std::optional<double>& b) {
    if (a.has_value() != b.has_value()) return false;
    if (!a.has_value()) return true;
    return *a == *b || (std::isnan(*a) && std::isnan(*b));
}

inline bool same_double_map(const std::map<std::string, double>& a, const std::map<std::string, double>& b) {
    if (a.size() != b.size()) return false;
    auto ia = a.begin();
    auto ib = b.begin();
    for (; ia != a.end(); ++ia, ++ib) {
        if (ia->first != ib->first) return false;
        if (ia->second != ib->second && !(std::isnan(ia->second) && std::isnan(ib->second)))
            return false;
    }
    return true;
}

inline bool same_pick_data(const std::optional<UiPickData>& a, const std::optional<UiPickData>& b) {
    if (a.has_value() != b.has_value()) return false;
    if (!a.has_value()) return true;
    const auto& x = *a;
    const auto& y = *b;
    return x.key == y.key &&
           x.keys == y.keys &&
           x.panel == y.panel &&
           x.version == y.version &&
           x.entity == y.entity &&
           x.space == y.space &&
           x.index == y.index &&
           x.row_id == y.row_id &&
           x.row == y.row &&
           x.column == y.column &&
           same_opt_double(x.x, y.x) &&
           same_opt_double(x.y, y.y) &&
           same_opt_double(x.z, y.z) &&
           same_opt_double(x.value, y.value) &&
           x.step == y.step &&
           x.annotation == y.annotation &&
           x.program == y.program &&
           x.item == y.item &&
           same_double_map(x.fields, y.fields) &&
           x.gpu_origin == y.gpu_origin;
}

inline bool mask_has_selection_state(const std::shared_ptr<const caliper_pick::MaskSnapshot>& mask) {
    return mask && (mask->version != 0 || mask->count != 0);
}

inline bool mask_matches_selection(const caliper_pick::MaskSnapshot& mask,
                                   const std::optional<UiPickData>& sel) {
    if (!sel.has_value()) return mask.count == 0;
    std::vector<UiPickKey> keys = sel->keys;
    if (sel->key && std::find(keys.begin(), keys.end(), *sel->key) == keys.end())
        keys.push_back(*sel->key);
    if (keys.empty() && sel->index)
        keys.push_back(UiPickKey::from_int(*sel->index));
    std::set<std::uint32_t> unique_keys;
    for (const auto& k : keys) {
        const auto v = k.as_int();
        if (!v || *v < 0 || *v >= caliper_pick::kMaskKeysMax) continue;
        unique_keys.insert(std::uint32_t(*v));
    }
    if (mask.count != unique_keys.size()) return false;
    for (const std::uint32_t k : unique_keys) {
        if (!mask.selected(k)) return false;
    }
    return true;
}

inline bool same_mask_selection(const UiKeySpaceSnapshot* before, const UiKeySpaceSnapshot* now) {
    const auto a = (before && mask_has_selection_state(before->mask)) ? before->mask : nullptr;
    const auto b = (now && mask_has_selection_state(now->mask)) ? now->mask : nullptr;
    if (!a && !b) return true;
    if (a && b) {
        if (a->count != b->count) return false;
        const std::size_t n = std::max(a->bits.size(), b->bits.size());
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t wa = i < a->bits.size() ? a->bits[i] : 0u;
            const std::uint32_t wb = i < b->bits.size() ? b->bits[i] : 0u;
            if (wa != wb) return false;
        }
        return true;
    }
    const std::optional<UiPickData> empty;
    if (a) return mask_matches_selection(*a, now ? now->selection : empty);
    return mask_matches_selection(*b, before ? before->selection : empty);
}

inline bool same_key_space_selection(const UiKeySpaceSnapshot* before, const UiKeySpaceSnapshot* now) {
    const std::uint64_t b_seq = before ? before->selection_seq : 0;
    const std::uint64_t n_seq = now ? now->selection_seq : 0;
    if (b_seq != n_seq) return false;
    const std::optional<UiPickData> empty;
    if (!same_pick_data(before ? before->selection : empty, now ? now->selection : empty))
        return false;
    return same_mask_selection(before, now);
}

inline const UiKeySpaceSnapshot* find_key_space(const std::map<std::string, UiKeySpaceSnapshot>& spaces,
                                                const std::string& name) {
    const auto it = spaces.find(name);
    return it == spaces.end() ? nullptr : &it->second;
}

inline std::string legacy_selection_space(const nlohmann::json& val) {
    if (val.is_object()) {
        if (const auto it = val.find("space");
            it != val.end() && it->is_string() && !it->get_ref<const std::string&>().empty()) {
            return it->get_ref<const std::string&>();
        }
    }
    return "default";
}

inline std::set<std::string> changed_selection_spaces(
    const std::map<std::string, UiKeySpaceSnapshot>& before_spaces,
    const std::map<std::string, UiKeySpaceSnapshot>& now_spaces) {
    std::set<std::string> changed;
    for (const auto& [name, snap] : before_spaces) {
        if (!same_key_space_selection(&snap, find_key_space(now_spaces, name)))
            changed.insert(name);
    }
    for (const auto& [name, snap] : now_spaces) {
        if (before_spaces.find(name) == before_spaces.end() &&
            !same_key_space_selection(nullptr, &snap)) {
            changed.insert(name);
        }
    }
    return changed;
}

inline bool any_selection_changed(const std::map<std::string, UiKeySpaceSnapshot>& before_spaces,
                                  const nlohmann::json& before_selections,
                                  const std::map<std::string, UiKeySpaceSnapshot>& now_spaces,
                                  const nlohmann::json& now_selections) {
    if (!changed_selection_spaces(before_spaces, now_spaces).empty()) return true;
    const bool b_obj = before_selections.is_object();
    const bool n_obj = now_selections.is_object();
    if (!b_obj && !n_obj) return false;
    if (!b_obj) return !now_selections.empty();
    if (!n_obj) return !before_selections.empty();
    return before_selections != now_selections;
}

inline bool selection_space_changed(const std::map<std::string, UiKeySpaceSnapshot>& before_spaces,
                                    const nlohmann::json& before_selections,
                                    const std::map<std::string, UiKeySpaceSnapshot>& now_spaces,
                                    const nlohmann::json& now_selections,
                                    const std::string& target) {
    if (target.empty()) {
        return any_selection_changed(before_spaces, before_selections, now_spaces, now_selections);
    }
    if (!same_key_space_selection(find_key_space(before_spaces, target),
                                  find_key_space(now_spaces, target))) {
        return true;
    }
    // Check panel-id lookups where the selection lives inside another key space.
    for (const auto& [name, snap] : before_spaces) {
        if (snap.selection && snap.selection->panel == target &&
            !same_key_space_selection(&snap, find_key_space(now_spaces, name))) {
            return true;
        }
    }
    for (const auto& [name, snap] : now_spaces) {
        if (snap.selection && snap.selection->panel == target &&
            !same_key_space_selection(find_key_space(before_spaces, name), &snap)) {
            return true;
        }
    }
    const auto is_unmanaged_space = [&](const std::string& space) {
        return before_spaces.find(space) == before_spaces.end() &&
               now_spaces.find(space) == now_spaces.end();
    };
    const bool b_obj = before_selections.is_object();
    const bool n_obj = now_selections.is_object();
    auto check_legacy_panel = [&](const std::string& pid) {
        const auto bit = b_obj ? before_selections.find(pid) : before_selections.end();
        const auto nit = n_obj ? now_selections.find(pid) : now_selections.end();
        const nlohmann::json* b_val =
            (b_obj && bit != before_selections.end() && bit->is_object()) ? &(*bit) : nullptr;
        const nlohmann::json* n_val =
            (n_obj && nit != now_selections.end() && nit->is_object()) ? &(*nit) : nullptr;
        const bool b_unmanaged = b_val && is_unmanaged_space(legacy_selection_space(*b_val));
        const bool n_unmanaged = n_val && is_unmanaged_space(legacy_selection_space(*n_val));
        if (!b_unmanaged && !n_unmanaged) return false;
        const bool relevant =
            (pid == target && is_unmanaged_space(target)) ||
            (b_unmanaged && legacy_selection_space(*b_val) == target) ||
            (n_unmanaged && legacy_selection_space(*n_val) == target);
        if (!relevant) return false;
        if ((b_val == nullptr) != (n_val == nullptr)) return true;
        return b_val && *b_val != *n_val;
    };
    if (b_obj) {
        for (const auto& [pid, _] : before_selections.items())
            if (check_legacy_panel(pid)) return true;
    }
    if (n_obj) {
        for (const auto& [pid, _] : now_selections.items())
            if ((!b_obj || !before_selections.contains(pid)) && check_legacy_panel(pid)) return true;
    }
    return false;
}

inline std::string pick_write_target_space(const UiPickWrite& pw) {
    if (pw.clear && pw.space.empty()) return {};
    return pw.space.empty() ? std::string("default") : pw.space;
}

inline bool staged_scan_stale(const UiStagedScan& scan,
                              const UiDispatchSnapshot& now,
                              bool* out_key_space_conflict = nullptr,
                              std::set<std::string>* out_changed_spaces = nullptr) {
    if (!scan.active()) return false;
    if (!scan.has_origin) return true;
    bool stale = (scan.origin_run != now.run || scan.origin_cursor_step != now.cursor_step);
    if (!stale) {
        for (const auto& [id, baseline] : scan.state_baselines) {
            if (state_baseline_changed(baseline, now.states, id)) {
                stale = true;
                break;
            }
        }
    }
    if (!stale) {
        for (const auto& [key, baseline] : scan.param_baselines) {
            if (param_baseline_changed(baseline, now.params, key)) {
                stale = true;
                break;
            }
        }
    }
    if (!stale || out_key_space_conflict || out_changed_spaces) {
        for (const auto& [space, stage_idx] : scan.key_space_baseline_stage) {
            const auto& base = scan.key_space_stage_snapshots[stage_idx];
            if (selection_space_changed(base.key_spaces, base.selections,
                                        now.key_spaces, now.selections, space)) {
                stale = true;
                if (out_key_space_conflict) *out_key_space_conflict = true;
                if (out_changed_spaces) {
                    if (space.empty()) {
                        const auto ch = changed_selection_spaces(base.key_spaces, now.key_spaces);
                        out_changed_spaces->insert(ch.begin(), ch.end());
                    } else {
                        if (!same_key_space_selection(find_key_space(base.key_spaces, space),
                                                      find_key_space(now.key_spaces, space))) {
                            out_changed_spaces->insert(space);
                        }
                        for (const auto& [name, snap] : base.key_spaces) {
                            if (snap.selection && snap.selection->panel == space &&
                                !same_key_space_selection(&snap, find_key_space(now.key_spaces, name))) {
                                out_changed_spaces->insert(name);
                            }
                        }
                        for (const auto& [name, snap] : now.key_spaces) {
                            if (snap.selection && snap.selection->panel == space &&
                                !same_key_space_selection(find_key_space(base.key_spaces, name), &snap)) {
                                out_changed_spaces->insert(name);
                            }
                        }
                    }
                }
                if (!out_changed_spaces) break;
            }
        }
    }
    return stale;
}

inline bool scan_stage_stale(const UiDispatchSnapshot& before,
                             const UiDispatchSnapshot& now,
                             const UiStagedScan* staged_scan,
                             const std::set<std::string>& state_reads,
                             const std::set<std::string>& param_reads,
                             const std::set<std::string>& key_space_reads,
                             const std::vector<UiStateWrite>& state_writes) {
    if (before.run != now.run || before.cursor_step != now.cursor_step) return true;
    if (staged_scan && staged_scan_stale(*staged_scan, now)) return true;
    if (staged_scan && staged_scan->writes.is_object()) {
        for (const auto& [id, _] : staged_scan->writes.items()) {
            if (state_key_changed(before.states, now.states, id)) return true;
        }
    }
    for (const auto& id : state_reads) {
        if (state_key_changed(before.states, now.states, id)) return true;
    }
    for (const auto& write : state_writes) {
        if (state_key_changed(before.states, now.states, write.id)) return true;
    }
    for (const auto& key : param_reads) {
        if (param_key_changed(before.params, now.params, key)) return true;
    }
    for (const auto& space : key_space_reads) {
        if (selection_space_changed(before.key_spaces, before.selections,
                                    now.key_spaces, now.selections, space)) {
            return true;
        }
    }
    return false;
}

inline UiSnapshotFilterResult filter_published_outputs(
    const UiDispatchSnapshot& before,
    const UiDispatchSnapshot& now,
    const std::set<std::string>& state_reads,
    const std::set<std::string>& param_reads,
    const std::set<std::string>& key_space_reads,
    const UiStagedScan* staged_scan,
    std::vector<UiStateWrite>& state_writes,
    std::vector<UiPickWrite>& pick_writes,
    std::optional<UiPickWrite>& pick_write,
    std::vector<UiCursorWrite>& cursor_writes,
    std::vector<UiCommandCall>& commands,
    std::size_t& commands_queued,
    const std::set<std::string>& mutated_mask_spaces = {},
    bool merge_viewer_state_writes = false) {
    UiSnapshotFilterResult res;
    res.changed_spaces = changed_selection_spaces(before.key_spaces, now.key_spaces);
    res.skipped_mask_spaces = res.changed_spaces;

    // Viewer-only state writes belong to the completed picture. The newer value of any
    // edited destination wins, as it does in the standalone browser view.
    const bool merge_states = merge_viewer_state_writes && !state_writes.empty() &&
        !(staged_scan && staged_scan->active()) && pick_writes.empty() && !pick_write &&
        cursor_writes.empty() && commands.empty() && commands_queued == 0 && mutated_mask_spaces.empty();
    const bool run_or_cursor_changed = (before.run != now.run || before.cursor_step != now.cursor_step);
    bool stale = run_or_cursor_changed;
    bool staged_scan_valid = false;
    if (staged_scan && staged_scan->active()) {
        bool scan_key_space_conflict = false;
        std::set<std::string> scan_changed_spaces;
        staged_scan_valid =
            !staged_scan_stale(*staged_scan, now, &scan_key_space_conflict, &scan_changed_spaces);
        if (staged_scan_valid && staged_scan->writes.is_object()) {
            for (const auto& [id, _] : staged_scan->writes.items()) {
                if (state_key_changed(before.states, now.states, id)) {
                    staged_scan_valid = false;
                    break;
                }
            }
        }
        if (scan_key_space_conflict) {
            res.key_space_conflict = true;
            res.skipped_mask_spaces.insert(scan_changed_spaces.begin(), scan_changed_spaces.end());
        }
        if (!staged_scan_valid) stale = true;
    }
    if (!stale && !merge_states) {
        for (const auto& id : state_reads) {
            if (state_key_changed(before.states, now.states, id)) {
                stale = true;
                break;
            }
        }
    }
    if (!stale && !merge_states) {
        for (const auto& write : state_writes) {
            if (state_key_changed(before.states, now.states, write.id)) {
                stale = true;
                break;
            }
        }
    }
    if (!stale) {
        for (const auto& key : param_reads) {
            if (param_key_changed(before.params, now.params, key)) {
                stale = true;
                break;
            }
        }
    }
    for (const auto& space : key_space_reads) {
        if (selection_space_changed(before.key_spaces, before.selections,
                                    now.key_spaces, now.selections, space)) {
            res.key_space_conflict = true;
            stale = true;
            break;
        }
    }
    const auto check_pick = [&](const UiPickWrite& pw) {
        const std::string target = pick_write_target_space(pw);
        if (selection_space_changed(before.key_spaces, before.selections,
                                    now.key_spaces, now.selections, target)) {
            res.key_space_conflict = true;
            stale = true;
        }
    };
    if (!pick_writes.empty()) {
        for (const auto& pw : pick_writes) check_pick(pw);
    } else if (pick_write.has_value()) {
        check_pick(*pick_write);
    }
    for (const auto& space : mutated_mask_spaces) {
        if (res.changed_spaces.count(space) > 0 ||
            selection_space_changed(before.key_spaces, before.selections,
                                    now.key_spaces, now.selections, space)) {
            res.key_space_conflict = true;
            stale = true;
            res.skipped_mask_spaces.insert(space);
        }
    }

    if (!stale) {
        if (merge_states) {
            const auto edited = [&](const UiStateWrite& write) {
                return state_key_changed(before.states, now.states, write.id);
            };
            state_writes.erase(std::remove_if(state_writes.begin(), state_writes.end(), edited), state_writes.end());
        }
        if (staged_scan_valid && staged_scan && staged_scan->has_writes()) {
            for (const auto& entry : staged_scan->writes.items()) {
                const std::string& id = entry.key();
                if (std::none_of(state_writes.begin(), state_writes.end(),
                                 [&](const auto& w) { return w.id == id; })) {
                    state_writes.push_back({id, entry.value()});
                }
            }
        }
        if (!pick_writes.empty()) pick_write = pick_writes.back();
        return res;
    }

    res.dropped_effects = true;
    // Drop all writes emitted by the stale final frame atomically so paired or
    // derived keys (including final-frame overwrites of scan keys) never leak.
    state_writes.clear();
    if (staged_scan_valid && staged_scan && staged_scan->has_writes()) {
        for (const auto& [id, value] : staged_scan->writes.items()) {
            state_writes.push_back({id, value});
        }
    }

    if (!pick_writes.empty() || pick_write.has_value()) {
        res.dropped_picks = true;
        for (const auto& pw : pick_writes) {
            res.skipped_mask_spaces.insert(pick_write_target_space(pw));
        }
        if (pick_write.has_value()) {
            res.skipped_mask_spaces.insert(pick_write_target_space(*pick_write));
        }
        pick_writes.clear();
        pick_write.reset();
    }
    for (const auto& space : mutated_mask_spaces) {
        res.skipped_mask_spaces.insert(space);
    }

    cursor_writes.clear();
    // Keep read-only run.eval requests from a completed draw on the same run and
    // cursor step so persistent piece VM evaluation state machines never stall
    // when a sibling or display control edits a read state key; drop mutating commands.
    if (run_or_cursor_changed) {
        commands.clear();
    } else {
        commands.erase(
            std::remove_if(commands.begin(), commands.end(),
                           [](const UiCommandCall& cmd) { return cmd.name != "run.eval"; }),
            commands.end());
    }
    commands_queued = commands.size();
    return res;
}

}  // namespace caliper_ui
