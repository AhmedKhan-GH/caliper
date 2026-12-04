#include <caliper_builder/commands/history.h>

#include "../../caliper_versions.gen.h"

#include <algorithm>
#include <utility>

namespace caliper_builder {

namespace {

using nlohmann::json;

std::size_t json_size(const json& v) { return v.dump(-1, ' ', false, json::error_handler_t::replace).size(); }

std::size_t retained_bytes(const CommandInvocation& inv, const UndoRecord& undo, const json& redo, std::size_t seqs) {
    if (undo.kind.empty()) return 0;
    // The estimate reserves 128 bytes for metadata and at least 256 for a record.
    const std::size_t metadata = undo.kind.size() + inv.id.size() + inv.name.size() + inv.group.size() +
                                 inv.merge_key.size() + inv.preview.size() + inv.client.size() + inv.source_panel.size() +
                                 inv.agent_turn.size() + sizeof(inv.turn_open) + seqs * sizeof(std::uint64_t);
    std::size_t bytes = std::max<std::size_t>(128, metadata) + json_size(undo.fields) + json_size(inv.args);
    if (!redo.is_null()) bytes += json_size(redo);
    return std::max<std::size_t>(256, bytes);
}

}  // namespace

json UndoRecord::to_json() const {
    json value{{"version", caliper_versions::kUndoRecord}, {"kind", kind}, {"fields", fields}};
    if (!merged_redo.is_null()) value["merged_redo"] = merged_redo;
    return value;
}

std::vector<std::uint64_t> HistoryStep::seqs() const {
    std::vector<std::uint64_t> out;
    for (const auto& r : records)
        for (const auto s : r.seqs)
            if (s != 0) out.push_back(s);
    return out;
}

std::size_t HistoryStep::count() const {
    std::size_t n = 0;
    for (const auto& r : records) n += r.merged;
    return n;
}

json history_step_summary_to_json(const HistoryStepSummary& s) {
    return json{{"id", s.id},
                {"label", s.label},
                {"count", s.count},
                {"group", s.group.empty() ? json(nullptr) : json(s.group)},
                {"origin", command_origin_name(s.origin)},
                {"at", s.at}};
}

CommandHistory::CommandHistory(HistoryLimits limits) : limits_(limits) {
    if (limits_.max_steps == 0) limits_.max_steps = 1;
    if (limits_.max_merged == 0) limits_.max_merged = 1;
}

std::size_t CommandHistory::record_cost(const HistoryRecord& r) {
    return retained_bytes(r.invocation, r.undo, r.undo.merged_redo, r.seqs.size());
}

void CommandHistory::edit_stacks() {
    if (stacks_.use_count() != 1) stacks_ = std::make_shared<Stacks>(*stacks_);
}

void CommandHistory::begin_command(const CommandInvocation& inv) {
    if (turn_open_ && !turn_open_->load()) seal();
    if (active_turn_.empty()) return;
    const bool person = inv.origin == CommandOrigin::api || inv.origin == CommandOrigin::ui ||
                        inv.origin == CommandOrigin::builder;
    if (!inv.group.empty() || (person && !inv.view_refresh && turn_origin_ == CommandOrigin::mcp)) seal();
}

void CommandHistory::group_edit(CommandInvocation& inv) {
    if (inv.turn_open && !inv.turn_open->load()) {
        // The command may have waited in the queue or on an approval card.
        seal();
        return;
    }
    if (!inv.group.empty() || inv.agent_turn.empty()) {
        if (!active_turn_.empty()) seal();
        return;
    }
    if (inv.agent_turn != active_turn_) {
        seal();  // An explicit group can have the same public label.
        active_turn_ = inv.agent_turn;
        turn_open_ = inv.turn_open;
        turn_origin_ = inv.origin;
        ++turn_group_;
    }
    inv.group = "turn-" + std::to_string(turn_group_);
}

void CommandHistory::record(HistoryRecord rec, std::string at) {
    edit_stacks();
    stacks_->redo.clear();
    rec.cost = record_cost(rec);
    const CommandInvocation& inv = rec.invocation;
    if (!stacks_->undo.empty() && !sealed_) {
        HistoryStep& top = stacks_->undo.back();
        const auto fits = [&](std::size_t retained, std::size_t added) {
            return added <= limits_.max_bytes && retained <= limits_.max_bytes - added;
        };
        if (!inv.merge_key.empty() && top.id == open_step_ && top.group == inv.group) {
            HistoryRecord& last = top.records.edit().back();
            const bool same = last.invocation.merge_key == inv.merge_key && last.invocation.name == inv.name &&
                              last.invocation.origin == inv.origin && last.invocation.agent_turn == inv.agent_turn &&
                              last.undo.kind == rec.undo.kind;
            const bool soon = rec.last >= last.last && rec.last - last.last <= limits_.merge_window;
            if (same && soon && last.merged < limits_.max_merged) {
                const auto merged_cost = retained_bytes(inv, last.undo, rec.undo.fields, last.seqs.size() + rec.seqs.size());
                if (fits(top.cost - last.cost, merged_cost)) {
                    // Keep the first undo fields and take the newest redo and invocation.
                    last.undo.merged_redo = std::move(rec.undo.fields);
                    last.invocation = std::move(rec.invocation);
                    last.seqs.insert(last.seqs.end(), rec.seqs.begin(), rec.seqs.end());
                    last.merged += 1;
                    last.last = rec.last;
                    last.destructive = last.destructive || rec.destructive;
                    top.cost = top.cost - last.cost + merged_cost;
                    last.cost = merged_cost;
                    top.at = std::move(at);
                    enforce();
                    return;
                }
            }
        }
        if (!inv.group.empty() && top.group == inv.group && fits(top.cost, rec.cost)) {
            top.cost += rec.cost;
            top.records.push_back(std::move(rec));
            top.at = std::move(at);
            open_step_ = top.id;
            enforce();
            return;
        }
    }
    sealed_ = inv.turn_open && !inv.turn_open->load();
    HistoryStep step;
    step.id = next_id_++;
    step.group = inv.group;
    step.origin = inv.origin;
    step.at = std::move(at);
    step.cost = rec.cost;
    step.records.push_back(std::move(rec));
    open_step_ = step.id;
    stacks_->undo.push_back(std::move(step));
    enforce();
}

void CommandHistory::restore(std::vector<HistoryStep> undo, std::vector<HistoryStep> redo) {
    stacks_ = std::make_shared<Stacks>(Stacks{std::move(undo), std::move(redo)});
    for (auto* stack : {&stacks_->undo, &stacks_->redo}) {
        for (auto& step : *stack) {
            next_id_ = std::max(next_id_, step.id + 1);
            step.cost = 0;
            for (const auto& record : step.records) step.cost += record.cost;
        }
    }
    enforce();
    seal();  // A restart ends open groups and merge windows.
}

void CommandHistory::pass_by() {
    edit_stacks();
    stacks_->redo.clear();
    open_step_ = 0;
    enforce();
}

void CommandHistory::seal() {
    active_turn_.clear();
    turn_open_.reset();
    sealed_ = true;
    open_step_ = 0;
}

HistoryStep* CommandHistory::top_undo() {
    edit_stacks();
    return stacks_->undo.empty() ? nullptr : &stacks_->undo.back();
}
HistoryStep* CommandHistory::top_redo() {
    edit_stacks();
    return stacks_->redo.empty() ? nullptr : &stacks_->redo.back();
}

void CommandHistory::undone() {
    edit_stacks();
    if (stacks_->undo.empty()) return;
    stacks_->redo.push_back(std::move(stacks_->undo.back()));
    stacks_->undo.pop_back();
    open_step_ = 0;
    enforce();
}

void CommandHistory::redone() {
    edit_stacks();
    if (stacks_->redo.empty()) return;
    stacks_->undo.push_back(std::move(stacks_->redo.back()));
    stacks_->redo.pop_back();
    open_step_ = 0;
    enforce();
}

void CommandHistory::clear_undo() {
    edit_stacks();
    stacks_->undo.clear();
    open_step_ = 0;
    enforce();
}

void CommandHistory::clear_redo() {
    edit_stacks();
    stacks_->redo.clear();
    enforce();
}

void CommandHistory::clear() {
    stacks_ = std::make_shared<Stacks>();
    open_step_ = 0;
    sealed_ = false;
    active_turn_.clear();
    turn_open_.reset();
    bytes_ = 0;
}

void CommandHistory::enforce() {
    while (stacks_->undo.size() > limits_.max_steps) stacks_->undo.erase(stacks_->undo.begin());
    std::size_t total = 0;
    for (const auto& s : stacks_->undo) total += s.cost;
    for (const auto& s : stacks_->redo) total += s.cost;
    // Drop the oldest undo steps, never the newest, until the total fits.
    std::size_t drop = 0;
    while (total > limits_.max_bytes && drop + 1 < stacks_->undo.size()) total -= stacks_->undo[drop++].cost;
    if (drop > 0) stacks_->undo.erase(stacks_->undo.begin(), stacks_->undo.begin() + static_cast<std::ptrdiff_t>(drop));
    bytes_ = total;
}

HistoryStepSummary CommandHistory::summarize(const HistoryStep& step) {
    HistoryStepSummary s;
    s.id = step.id;
    s.label = step.records.empty() ? std::string() : step.records.front().invocation.name;
    s.count = step.count();
    s.group = step.group;
    s.origin = step.origin;
    if (!step.records.empty()) s.agent_turn = step.records.front().invocation.agent_turn;
    s.at = step.at;
    for (const auto& r : step.records) {
        if (r.invocation.agent_turn != s.agent_turn) s.agent_turn.clear();
        s.seqs.insert(s.seqs.end(), r.seqs.begin(), r.seqs.end());
    }
    return s;
}

std::vector<HistoryStepSummary> CommandHistory::undo_summaries(std::size_t limit) const {
    std::vector<HistoryStepSummary> out;
    for (auto it = stacks_->undo.rbegin(); it != stacks_->undo.rend() && out.size() < limit; ++it) out.push_back(summarize(*it));
    return out;
}

std::vector<HistoryStepSummary> CommandHistory::redo_summaries(std::size_t limit) const {
    std::vector<HistoryStepSummary> out;
    for (auto it = stacks_->redo.rbegin(); it != stacks_->redo.rend() && out.size() < limit; ++it) out.push_back(summarize(*it));
    return out;
}

}  // namespace caliper_builder
