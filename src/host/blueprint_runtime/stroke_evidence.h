#pragma once

#include "ui_piece/ui_piece_live.h"
#include "../../builder/session/retained_evaluation.h"

#include <caliper_builder/commands/command.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/intervene_commands.h>
#include <caliper_builder/session/resolve.h>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace caliper_host { class BlueprintRuntime; }

namespace caliper_host::stroke {

struct Bindings {
    using Lane = caliper_builder::AcceptedEvaluations::Lane;
    Lane full, scores;
    bool combined = false;
    std::string pad, evidence;
    std::map<std::string, std::string> programs;

    static std::optional<Bindings> from(const caliper_builder::blueprint::Blueprint& bp);
};

struct Full {
    std::string id;
    std::int64_t step;
    caliper_builder::TensorData frame;
    std::map<std::string, caliper_builder::TensorData> slots;
};
using Parent = std::shared_ptr<const Full>;

struct Pair {
    Parent full;
    caliper_builder::EvaluationTensor scores;
    caliper_builder::TensorData frame;
    int square;
    bool combined() const { return full->id == scores.id; }
    std::int64_t position() const;
};
using Selection = std::shared_ptr<const Pair>;

Parent read_full(const caliper_builder::TensorData& frame, bool allow_unstamped = false);
Selection match(Parent full, const caliper_builder::TensorData& frame);

// Before the first local request, discover saved pairs from the raw rings.
// The first submission transfers that baseline to the run.
class History {
public:
    History(const Bindings& group, caliper_builder::StepHistorySource& source)
        : source_(source), baseline_{group.full, group.scores, {}}, combined_(group.combined) {}
    void refresh(const Bindings& bindings, caliper_builder::DataSources* sources = nullptr);
    bool claim(const std::string& run, const Selection& current = {});
    void accept(Selection pair);
    void publish(const std::string& run, const Pair& pair, bool stamped = true);
    Selection at(std::int64_t cursor, const Selection& current = {}) const;

private:
    caliper_builder::StepHistorySource& source_;
    using Ring = std::map<std::int64_t, caliper_builder::TensorData>;
    Ring parents_, children_;
    caliper_builder::AcceptedEvaluations baseline_;
    bool combined_;
    using Live = caliper_builder::AcceptedEvaluations::Live;
    Live live_;
    Live snapshot(const Pair* pair) const;
};

// A receipt stays with the exact submitted command through the existing
// pending control polls. Only the display thread reads and writes it.
using Receipt = std::shared_ptr<std::optional<bool>>;

// Return true when the page must submit the poll on this pass.
bool advance_evaluation(caliper_builder::CommandInvocation& poll, const Receipt& receipt,
                        const caliper_builder::CommandResult& result);

// A revoked flight still owns its control, but cannot change a panel notice.
enum class CommandState { retired, drain, current };

struct Request {
    caliper_ui::UiCommandCall command;
    Receipt receipt;
};

class Controller {
public:
    Controller(Bindings group, caliper_builder::StepHistorySource& source)
        : bindings(std::move(group)), source_(source), history_(bindings, source) {}
    ~Controller();
    const Bindings bindings;
    bool begin(caliper_builder::DataSources* sources,
               int square, bool writable, bool pad_stopped, bool evidence_stopped, float dt);
    void prepare(caliper_ui::UiFrameInput& input, bool previous,
                 const caliper_builder::ValueStore* store = nullptr) const;
    void intake(const caliper_ui::UiFrameInput& input, caliper_ui::UiPanelDrawOutput& out, int stamp,
                const caliper_builder::ValueStore* store = nullptr);
    void accept_input(bool followed);
    void fail(const std::string& panel);
    std::optional<Request> submit(const std::string& panel);
    void admitted(std::shared_ptr<caliper_builder::EvaluationWatch> watch);
    void deferred(const std::optional<caliper_builder::EvaluationRoute>& blocked);
    const std::string& problem() const { return problem_; }
    std::uint64_t revision() const { return revision_; }
    std::uint64_t gesture() const { return gesture_; }
    std::uint64_t submitted() const { return submitted_; }
    const std::vector<float>& pixels() const { return pixels_; }
    std::optional<std::uint64_t> waiting_revision() const;
    const caliper_ui::UiCommandCall* active_command() const;
    std::uint64_t active_revision() const { return full_ ? full_->revision : 0; }
    std::string displayed_id() const { return shown_ ? shown_->full->id : std::string{}; }
    static CommandState command_state(const BlueprintRuntime& runtime, const caliper_builder::CommandInvocation& poll,
                                      const Receipt& receipt, std::uint64_t generation);
    std::vector<caliper_ui::UiStateWrite> writes;
    std::vector<caliper_ui::UiCursorWrite> follow;
    bool invalidated = false;
    std::uint64_t current = 1, wanted = 1;
    using Placements = std::map<std::string, caliper_ui::UiLivePanel::Placement>;
    bool ready(const Placements& places) const;
    void stage(Placements& places, caliper_builder::DataSources* sources = nullptr);
    bool same_cursor(const caliper_builder::CursorState& cursor) const;
    bool updating() const;
    std::string work_id() const {
        if (bindings.combined) return displayed_id();
        return work_ ? work_->id : std::string{};
    }

private:
    struct Flight {
        Request request;
        Parent parent;
        std::int64_t latest = 0;
        caliper_builder::TensorData frame;
        double age = 0;
        bool revoked = false;
        std::uint64_t revision = 0;
        std::shared_ptr<caliper_builder::EvaluationWatch> watch{};
    };
    struct Completion {
        Selection pair;
        std::string run;
        std::int64_t latest;
        bool stamped = true;
    };
    struct Edit {
        std::vector<float> pixels;
        std::string action;
        bool reset_stamp;
        std::optional<caliper_ui::UiCommandCall> intent;
        std::uint64_t gesture = 0;
        std::vector<float> backup{};
    };
    void poll(std::optional<Flight>& flight, caliper_builder::DataSources* sources, float dt);
    void poll_live(caliper_builder::DataSources* sources);
    void retire_full();
    void accept_scores();
    void revoke_scores();
    bool needs_scores() const;
    void change_square(int square);
    void replace();
    caliper_builder::StepHistorySource& source_;
    History history_;
    Parent work_;
    Selection live_, shown_, next_;
    std::optional<Completion> received_;
    std::optional<Flight> full_, scores_;
    std::optional<caliper_ui::UiCommandCall> waiting_, child_;
    std::optional<Edit> edit_;
    std::vector<float> pixels_ = std::vector<float>(784), backup_;
    std::uint64_t gesture_ = 0, submitted_ = 0, live_revision_ = 0;
    std::optional<caliper_builder::EvaluationRoute> blocked_;
    std::string problem_;
    caliper_builder::CursorState cursor_;
    std::uint64_t revision_ = 0, epoch_ = 1, serial_ = 1;
    int square_ = 6;
    std::optional<int> local_target_;
    std::int64_t scored_latest_ = -1;
    bool writable_ = false, missing_ = false, pad_stopped_ = false, evidence_stopped_ = false;
    bool need_full_ = false, has_ink_ = false, previous_ = false;
    double full_retry_ = 1, scores_retry_ = 1;
};

}  // namespace caliper_host::stroke
