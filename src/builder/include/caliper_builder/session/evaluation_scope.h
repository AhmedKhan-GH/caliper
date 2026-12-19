#pragma once

#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/commands/sha256.h>
#include <caliper_builder/loaders/tensor.h>
#include <caliper_builder/source_gate.h>

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace caliper_builder {

inline constexpr std::string_view kOwnedEvalPrefix = "live:eval.owned.";
inline constexpr std::string_view kOwnedSingleEvalPrefix = "live:eval.own1.";

inline bool is_owned_evaluation_catalog(std::string_view catalog) {
    return catalog.rfind(kOwnedEvalPrefix, 0) == 0 || catalog.rfind(kOwnedSingleEvalPrefix, 0) == 0;
}

inline std::string evaluation_lane(std::string_view owner, std::string_view key, bool scores) {
    std::string identity(owner);
    identity += '\0';
    identity += scores ? "scores" : "full";
    identity += '\0';
    identity += key;
    // The wire leaves room for 52 characters after "eval.owned.".
    return command_sha256_hex(identity).substr(0, 52);
}

struct OwnedEvaluationSource {
    std::string catalog;
    std::string role;
};

inline std::optional<OwnedEvaluationSource> owned_evaluation_source(
    std::string_view owner, std::string_view catalog) {
    if (owner.empty() || !caliper::is_on_demand_catalog(catalog)) return std::nullopt;
    const auto name = catalog.substr(caliper::kOnDemandCatalogPrefix.size());
    constexpr std::string_view reply = "reply";
    const bool scores = name == reply || name.substr(0, reply.size() + 1) == "reply.";
    const auto key = scores && name.size() > reply.size() ? name.substr(reply.size() + 1) : std::string_view{};
    const auto prefix = name.rfind("single.", 0) == 0 ? kOwnedSingleEvalPrefix : kOwnedEvalPrefix;
    return OwnedEvaluationSource{
        std::string(prefix) + evaluation_lane(owner, key, scores),
        std::string(scores ? reply : name),
    };
}

void scope_evaluation_sources(blueprint::Blueprint& bp, std::string_view workspace,
                              std::string_view instrument, std::uint64_t document_id);

struct EvaluationTensor {
    TensorData tensor;
    std::string id;
    std::string parent_id;
    std::optional<std::int64_t> step;
};

struct RetainedEvaluation {
    std::int64_t step;
    std::size_t rank;  // One is the newest frame in the ring.
    TensorData frame;
};

// Select a logical tensor from an immutable, identified publication.
EvaluationTensor read_evaluation_tensor(const TensorData& frame, std::string_view role);
std::optional<std::int64_t> evaluation_frame_step(const TensorData& frame);
std::string evaluation_frame_id(const TensorData& frame);

}  // namespace caliper_builder
