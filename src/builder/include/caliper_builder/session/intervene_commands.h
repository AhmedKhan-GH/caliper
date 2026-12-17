#pragma once
// The intervention commands (design/gpu-programs.md, Intervention Commands):
// intervene.points and intervene.list read, intervene.set and intervene.clear
// act on the attached script at its next step, with the effect `run`.
#include <caliper_builder/commands/registry.h>
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/session/run_control.h>

namespace caliper_builder {

// A native full-occlusion command observes one immutable publication, even
// when a later replay has replaced the catalog copy. A delivery error does
// not finish the control. The page keeps its original poll until that ends.
inline constexpr const char* kLiveEvaluationUnsupported =
    "This model cannot show live stroke evidence. Your drawing is still here.";

struct EvaluationRoute {
    bool supported = false, available = false;
    std::uint64_t connection = 0, revision = 0;
};

struct EvaluationOutcome {
    TensorData frame;
    std::optional<std::int64_t> stamp;
    std::string error;
    std::uint32_t request_id = 0;  // actual wire ID, never the deferred poll alias
    std::uint64_t connection = 0, view = 0, sub = 0, seq = 0, received_ns = 0;
    std::optional<bool> terminal;
};

struct EvaluationWatch {
    virtual ~EvaluationWatch() = default;
    virtual EvaluationOutcome read() const = 0;
    virtual void retire() = 0;
};

// Implemented only by the live provider. No watch or local scope travels
// through the JSON arguments or the command journal.
struct EvaluationSource {
    virtual ~EvaluationSource() = default;
    virtual EvaluationRoute route(const std::string& lane) const = 0;
    virtual std::shared_ptr<EvaluationWatch> watch(const CommandInvocation& invocation) = 0;
    virtual bool admits(const CommandInvocation& invocation, const std::string& lane) const = 0;
};

EvaluationRoute evaluation_route(DataSources* sources, const std::string& lane);
std::shared_ptr<EvaluationWatch> watch_evaluation(DataSources* sources, const CommandInvocation& invocation);

struct CommandSourceContext {
    const blueprint::Blueprint* blueprint = nullptr;
    LoaderStore* store = nullptr;
    DataSources* sources = nullptr;
    const ChainContext* chain = nullptr;
    ResolveLimits limits;
};

// The handler of the four commands, by the invocation's name. `control` is
// the session's run control, or null, which answers command.not_available. A
// run control whose script did not announce `interventions` answers
// intervene.not_supported. Defined in intervene_commands.cpp.
Error check_intervention_spec(const nlohmann::json& blueprint, const std::string& where);

CommandOutput interpretation_command(const CommandContext& context, RunControl* control,
                                     const CommandSourceContext* source_ctx = nullptr);

CommandOutput intervene_command(const CommandContext& context, RunControl* control,
                                const CommandSourceContext* source_ctx = nullptr);

}  // namespace caliper_builder
