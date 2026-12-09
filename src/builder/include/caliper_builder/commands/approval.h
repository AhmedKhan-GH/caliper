#pragma once
// Approval (design/command-layer.md, Approval). An ApprovalPolicy decides
// allow, deny or ask for an invocation, given its descriptor and the
// invocation itself (its origin and its arguments). The default policy allows
// everything from the ui and builder origins and every command that is not
// destructive, and asks for a destructive command from agent, mcp and api.
//
// On ask, the registry parks the invocation under an approval id and answers
// "command.needs_approval"; only the app's own UI decides, through
// CommandRegistry::approve() and deny() (or the queue's), so an agent cannot
// approve its own request. A policy that throws is treated as a deny.
//
// An ApprovalReview, when the registry has one, is asked once for each
// invocation it parks, and what it returns is kept with the pending approval:
// the session gives the review of a blueprint edit, {"diff", "warnings"}, so that
// the card shows the change before the person decides. Null means none; a
// review that throws gives none.
#include <caliper_builder/commands/command.h>

#include <functional>
#include <optional>
#include <string>

namespace caliper_builder {

enum class ApprovalDecision { allow, deny, ask };

using ApprovalPolicy = std::function<ApprovalDecision(const CommandDescriptor&, const CommandInvocation&)>;

ApprovalDecision default_approval_policy(const CommandDescriptor& descriptor, const CommandInvocation& invocation);

struct ApprovalContent {
    nlohmann::json review;
    std::function<bool()> validate;
    std::optional<std::string> digest;

    ApprovalContent(nlohmann::json value = nullptr, std::function<bool()> check = {})
        : review(std::move(value)), validate(std::move(check)) {}
};

using ApprovalReview = std::function<ApprovalContent(const CommandDescriptor&, const CommandInvocation&)>;

// An ApprovalCheck, when the registry has one, is asked before an approved
// invocation runs: false when what the person approved no longer holds,
// because the content its review showed changed while the card waited (the
// session binds an overwrite of a saved instrument, and the replacement of an
// open blueprint with unsaved changes, to the content shown). The approval is then
// void (CommandRegistry::approve()). A check that throws gives false.
using ApprovalCheck = std::function<bool(const CommandDescriptor&, const CommandInvocation&)>;

// What a policy says beside its decision. When the registry has ApprovalNotes,
// it asks them right after the policy, for the same invocation: `message` is
// what a denial answers with (the registry's own words when empty), and
// `allowed_by` names what allowed an invocation that would otherwise have
// asked, an agent's mode or a rule (permissions.h), which the journal records
// on the do event. Notes that throw give none.
struct ApprovalNote {
    std::string message;
    std::string allowed_by;
};
using ApprovalNotes = std::function<ApprovalNote(const CommandDescriptor&, const CommandInvocation&)>;

// One invocation waiting for the person's decision, as the UI shows it.
struct PendingApproval {
    std::string approval;  // the approval id, "ap-<n>"
    CommandInvocation invocation;
    std::string summary;  // the command's summary
    std::string requested_at;  // UTC
    nlohmann::json review;     // what the ApprovalReview gave, such as a blueprint edit's diff; null when none
};

inline bool browser_owns_run_approval(const PendingApproval& pending, const std::string& session) {
    const auto& inv = pending.invocation;
    return !session.empty() && inv.origin == CommandOrigin::ui && inv.client == "browser" &&
           inv.session == session && (inv.name == "run.start" || inv.name == "run.fork");
}

// {"approval", "invocation", "summary", "requested_at", "review"}.
nlohmann::json pending_approval_to_json(const PendingApproval& pending);

}  // namespace caliper_builder
