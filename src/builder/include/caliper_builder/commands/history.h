#pragma once
// The undo history of a workspace (design/command-layer.md, Undo): one undo
// stack and one redo stack of steps, each step one or more records that undo
// and redo together.
//
// A command handler returns data for undo and redo. An empty record means
// the command has no undo. CommandHistory keeps the records and the registry
// runs the handler for each kind. record() files a successful command's record:
//   - with a merge key, it merges into the last record of the top step when
//     that record has the same key, name, origin and kind, the step has the
//     same group and is still open (no undo or redo since), the last command
//     ran within the merge window and fewer than max_merged commands merged;
//     a merged record keeps its first undo and takes the newest redo;
//   - an automatic agent turn splits before a merge or append exceeds its byte limit;
//   - a group joins the top step only within the same connection; consecutive
//     blueprint changes to one document keep the first and last snapshots;
//   - otherwise it begins a new step.
// Every record() and pass_by() clears the redo stack; pass_by() is for a
// mutating command that cannot be undone, and also closes merging. seal()
// makes the next record() begin a new step, whatever its group or merge key. The undo
// stack holds at most max_steps steps, and both stacks at most max_bytes,
// dropping the oldest undo steps first and always keeping the newest step.
//
// Not thread-safe: the registry guards it with its lock. No function throws.
#include <caliper_builder/commands/command.h>
#include <caliper_builder/error.h>

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace caliper_builder {

struct UndoRecord {
    static constexpr char kBlueprintChange[] = "blueprint_change";
    std::string kind;  // empty for a command without an undo
    nlohmann::json fields = nlohmann::json::object();
    // A merge keeps the first command's undo and the last command's redo.
    // An unmerged record uses the same fields in both directions.
    nlohmann::json merged_redo = nullptr;

    nlohmann::json to_json() const;
};

struct HistoryLimits {
    std::size_t max_steps = 200;
    std::size_t max_bytes = std::size_t(64) << 20;
    std::chrono::milliseconds merge_window{1000};
    std::size_t max_merged = 4096;
};

struct HistoryRecord {
    CommandInvocation invocation;  // blueprint changes keep the first command as the step label
    UndoRecord undo;
    std::vector<std::uint64_t> seqs;  // the journal's seq of each do event (none when there is no journal)
    std::size_t merged = 1;
    std::chrono::steady_clock::time_point last;  // when the newest merged command ran
    bool destructive = false;                    // the command is destructive
    std::size_t cost = 0;                        // set by the history
};

// A checkpoint shares a step's records until a merge or a history move changes them.
class HistoryRecords {
public:
    const auto& front() const { return data_->front(); }
    const auto& back() const { return data_->back(); }
    const auto& operator[](std::size_t i) const { return (*data_)[i]; }
    auto begin() const { return data_->cbegin(); }
    auto end() const { return data_->cend(); }
    auto rbegin() const { return data_->crbegin(); }
    auto rend() const { return data_->crend(); }
    auto size() const { return data_->size(); }
    bool empty() const { return data_->empty(); }
    auto& edit() {
        if (data_.use_count() != 1) data_ = std::make_shared<std::vector<HistoryRecord>>(*data_);
        return *data_;
    }
    void push_back(HistoryRecord record) { edit().push_back(std::move(record)); }
private:
    std::shared_ptr<std::vector<HistoryRecord>> data_ = std::make_shared<std::vector<HistoryRecord>>();
};

struct HistoryStep {
    std::uint64_t id = 0;
    std::string group;
    CommandOrigin origin = CommandOrigin::ui;
    HistoryRecords records;
    std::string at;  // UTC time of the newest command
    std::size_t cost = 0;

    std::vector<std::uint64_t> seqs() const;  // of every record, in order
    std::size_t count() const;                // commands, merged ones included
};

struct HistoryStepSummary {
    std::uint64_t id = 0;
    std::string label;  // the name of the step's first command
    std::size_t count = 0;
    std::string group;
    CommandOrigin origin = CommandOrigin::ui;
    std::string at;
    // The journal seqs of the step's do events, so that the app can tell
    // which journaled command a step holds (an edit an agent's mode applied,
    // which the side chat offers to undo). Not in the JSON form.
    std::vector<std::uint64_t> seqs;
    std::string agent_turn;  // internal identity for Undo in the side chat
};

nlohmann::json history_step_summary_to_json(const HistoryStepSummary& summary);

class CommandHistory {
public:
    explicit CommandHistory(HistoryLimits limits = {});

    void begin_command(const CommandInvocation& invocation);
    void group_edit(CommandInvocation& invocation);
    void record(HistoryRecord record, std::string at);
    void pass_by();
    void seal();
    void restore(std::vector<HistoryStep> undo, std::vector<HistoryStep> redo);

    HistoryStep* top_undo();
    HistoryStep* top_redo();
    const std::vector<HistoryStep>& undo_stack() const { return stacks_->undo; }  // back is the top
    const std::vector<HistoryStep>& redo_stack() const { return stacks_->redo; }
    bool can_undo() const { return !stacks_->undo.empty(); }
    bool can_redo() const { return !stacks_->redo.empty(); }

    void undone();  // moves the top undo step to the redo stack and closes merging
    void redone();  // moves the top redo step to the undo stack and closes merging
    void clear_undo();
    void clear_redo();
    void clear();

    std::size_t bytes() const { return bytes_; }
    const HistoryLimits& limits() const { return limits_; }

    // Newest first, at most `limit`.
    std::vector<HistoryStepSummary> undo_summaries(std::size_t limit) const;
    std::vector<HistoryStepSummary> redo_summaries(std::size_t limit) const;
    static HistoryStepSummary summarize(const HistoryStep& step);

    // Estimate when a step is recorded or merged. A history move keeps its reservation.
    static std::size_t record_cost(const HistoryRecord& record);

private:
    void enforce();

    HistoryLimits limits_;
    struct Stacks {
        std::vector<HistoryStep> undo, redo;
    };
    void edit_stacks();
    std::shared_ptr<Stacks> stacks_ = std::make_shared<Stacks>();
    std::uint64_t next_id_ = 1;
    std::uint64_t open_step_ = 0;  // the step that may still take merges
    std::string active_turn_;
    std::shared_ptr<const std::atomic<bool>> turn_open_;
    CommandOrigin turn_origin_ = CommandOrigin::mcp;
    std::uint64_t turn_group_ = 0;
    bool sealed_ = false;          // the next record begins a new step
    std::size_t bytes_ = 0;
};

}  // namespace caliper_builder
