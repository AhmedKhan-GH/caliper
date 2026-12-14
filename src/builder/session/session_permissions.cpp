// session_permissions.cpp: content-bound approvals, Python/run approval gates,
// approval policy, and agent permission persistence (session_internal.h).
#include "caliper_codes.gen.h"
#include "session_internal.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>

namespace caliper_builder {

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using namespace session_detail;
using namespace session_internal;

}  // namespace

bool Session::Impl::manages_instrument(const std::string& name) {
    return name == "instrument.copy" || name == "instrument.rename" || name == "instrument.remove";
}

// ---- approvals bound to content --------------------------------------------

bool Session::Impl::replaces_document(const std::string& name) {
    return name == "blueprint.new" || name == "blueprint.open" || name == "instrument.open";
}

Session::Impl::Content Session::Impl::content_of(const CommandInvocation& inv) {
    Content out;
    std::lock_guard<std::mutex> lock(doc_mutex);
    if (manages_instrument(inv.name)) {
        const bool copy = inv.name == "instrument.copy";
        const auto source = str_arg(inv.args, copy ? "from" : "id");
        // Bind an unavailable source too. A file that appears while its card waits needs a new approval.
        out.applies = true;
        out.review = {{"diff", ""}, {"warnings", json::array()}};
        SavedInstrument files;
        if (read_instrument_files(ws(), source, files)) return out;
        const auto folder = "instruments/" + source + "/";
        const auto label = folder + source + ".caliper.toml";
        out.digest = instrument_digest(files);
        const auto manifest = files.manifest;
        std::string diff;
        if (inv.name == "instrument.remove") {
            diff = unified_line_diff(manifest, "", label, "/dev/null") +
                   unified_line_diff(files.blueprint, "", folder + files.blueprint_name, "/dev/null");
        } else {
            const auto dest = str_arg(inv.args, copy ? "id" : "to");
            const auto title = str_arg(inv.args, "title");
            const auto original_text = title.empty() ? std::string{} : files.blueprint;
            const auto original_file = files.blueprint_name;
            if (retarget_instrument(files, dest, copy, title)) return out;
            diff = unified_line_diff(manifest, files.manifest, label, "instruments/" + dest + "/" + dest + ".caliper.toml");
            if (!title.empty())
                diff += unified_line_diff(original_text, files.blueprint, folder + original_file,
                                          "instruments/" + dest + "/" + files.blueprint_name);
        }
        out.review["diff"] = std::move(diff);
        return out;
    }
    if (!doc) return out;
    std::string before;
    std::string after;
    std::string before_label;
    std::string after_label;
    std::vector<blueprint::Diagnostic> diagnostics;
    if (inv.name == "instrument.save") {
        // The saved file against the open blueprint it would be overwritten with.
        const std::string id = str_arg(inv.args, "id", default_save_id(*doc));
        if (!valid_id(id)) return out;
        after = blueprint::to_toml(doc->blueprint);
        SaveTarget target;
        out.applies = true;
        out.doc = doc->id;
        out.review = {{"diff", ""}, {"warnings", json::array()}};
        if (read_save_target(ws(), id, target)) return out;
        out.digest = target.digest(id, doc->id, after);
        if (target.blueprint) before = std::move(*target.blueprint);
        before_label = after_label = "instruments/" + id + "/" + id + ".blueprint.toml";
        diagnostics = blueprint::validate(doc->blueprint, resolver()).diagnostics;
        for (blueprint::Diagnostic& d : lint_blueprint_ui(PieceLibrary::builtin(), workspace, doc->blueprint)) {
            if (d.code != caliper_codes::kPieceUiLintEmptyPanel && d.code != caliper_codes::kPieceUiLintBakedData &&
                d.code != caliper_codes::kPieceUiLintUnreadableText)
                diagnostics.push_back(std::move(d));
        }
    } else if (replaces_document(inv.name)) {
        // The open blueprint with unsaved changes against the one that would replace it.
        if (!doc->dirty()) return out;
        blueprint::Blueprint next;
        std::string next_label = "blueprint.toml";
        if (inv.name == "blueprint.new") {
            next = new_blueprint_from_args(inv.args);
            diagnostics = blueprint::validate(next, resolver()).diagnostics;
            if (first_blueprint_error(diagnostics)) return out;
        } else {
            LoadedBlueprint loaded = inv.name == "blueprint.open" ? load_blueprint_file(str_arg(inv.args, "path"), resolver())
                                                        : load_instrument(str_arg(inv.args, "id"), resolver());
            if (loaded.error) return out;
            next = std::move(loaded.blueprint);
            diagnostics = std::move(loaded.diagnostics);
            next_label = loaded.path;
        }
        for (blueprint::Diagnostic& d : lint_blueprint_ui(PieceLibrary::builtin(), workspace, next)) {
            if (d.code != caliper_codes::kPieceUiLintEmptyPanel && d.code != caliper_codes::kPieceUiLintBakedData &&
                d.code != caliper_codes::kPieceUiLintUnreadableText)
                diagnostics.push_back(std::move(d));
        }
        before = blueprint::to_toml(doc->blueprint);
        after = blueprint::to_toml(next);
        before_label = blueprint_label();
        after_label = next_label;
        out.digest = command_sha256_hex(before + std::string(1, '\0') + after);
    } else {
        return out;
    }
    out.applies = true;
    out.doc = doc->id;
    out.review = {{"diff", unified_line_diff(before, after, "a/" + before_label, "b/" + after_label)},
                  {"warnings", warnings_json(diagnostics)}};
    return out;
}

// Binds the invocation's approval to the content its card shows, and
// keeps the review for the registry; null when it does not apply.
json Session::Impl::bind_content(const CommandInvocation& inv) {
    Content c = content_of(inv);
    if (!c.applies) return nullptr;
    const std::string key = invocation_key(inv);
    std::lock_guard<std::mutex> lock(review_mutex);
    last_review = {key, ApprovalContent(c.review, [this, inv, doc_id = c.doc, digest = c.digest] {
        const Content current = content_of(inv);
        return current.applies && current.doc == doc_id && current.digest == digest;
    })};
    if (manages_instrument(inv.name) || inv.name == "instrument.save") last_review.second.digest = std::move(c.digest);
    return c.review;
}

// ---- Python and managed-run approval tracking ------------------------------

std::string Session::Impl::invocation_key(const CommandInvocation& inv) {
    return inv.id + "\n" + inv.name + "\n" + inv.args.dump(-1, ' ', false, json::error_handler_t::replace);
}

bool Session::Impl::is_python(const Loader& l) {
    const auto r = declared_reader(l);
    return r && *r == ReaderKind::python;
}

// Whether a command starts a managed run, which executes Python code
// (design/hosted-runs.md, Review Card).
bool Session::Impl::starts_run(const std::string& name) { return name == "run.start" || name == "run.fork"; }

// Whether an invocation runs a Python loader's script: loader.run of one,
// or loader.create or loader.update of one with run set.
bool Session::Impl::runs_python(const CommandInvocation& inv) {
    if (inv.name == "loader.run") {
        LoaderStore::LoaderGet got = store->get(str_arg(inv.args, "id"));
        return !got.error && is_python(got.loader);
    }
    if ((inv.name == "loader.create" || inv.name == "loader.update") && bool_arg(inv.args, "run", false)) {
        LoaderParse p = parse_loader(str_arg(inv.args, "text"));
        return !p.error && is_python(p.loader);
    }
    return false;
}

// The permission a handler gives a run: the person's own click from ui and
// builder; for another origin, only an invocation the policy asked about,
// which reaches its handler only once the person approved it.
bool Session::Impl::python_approved(const CommandInvocation& inv) {
    if (user_origin(inv.origin)) return true;
    const std::string key = invocation_key(inv);
    std::lock_guard<std::mutex> lock(python_mutex);
    const auto it = std::find(python_asked.begin(), python_asked.end(), key);
    if (it == python_asked.end()) return false;
    python_asked.erase(it);
    return true;
}

// ---- agent permissions -----------------------------------------------------

bool Session::Impl::is_bound(const std::string& key) {
    std::lock_guard<std::mutex> lock(review_mutex);
    return last_review.first == key && static_cast<bool>(last_review.second.validate);
}

bool Session::Impl::python_pending(const std::string& key) {
    std::lock_guard<std::mutex> lock(python_mutex);
    return std::find(python_asked.begin(), python_asked.end(), key) != python_asked.end();
}

// The saved rules' agent of a principal: "mcp", or the chat's agent id.
std::string Session::Impl::rule_agent(AgentPrincipal who) const {
    if (who == AgentPrincipal::mcp) return "mcp";
    if (who == AgentPrincipal::chat && chat_agent != "mcp" && valid_rule_agent(chat_agent)) return chat_agent;
    return {};
}

AgentMode Session::Impl::mode_of(AgentPrincipal who) const {
    if (who == AgentPrincipal::chat) return perms.chat;
    if (who == AgentPrincipal::mcp) return perms.mcp;
    return AgentMode::ask;
}

Session::Impl::FileStamp Session::Impl::file_stamp() const {
    if (options.permissions_file.empty()) return {};
    return agent_permissions_stamp(options.permissions_file);
}

namespace {
// A serial that no session of this process gave before, so that a reader
// that keeps the notice of one session never takes it for another's.
std::uint64_t next_notice_serial() {
    static std::atomic<std::uint64_t> last{0};
    return ++last;
}
}  // namespace

// The first read, at open: the stamp before the read, kept only when the
// file could be read, so that an edit during the read or an unreadable file
// is read again at the next check.
void Session::Impl::load_perms() {
    const FileStamp before = file_stamp();
    AgentPermissionsRead r = read_agent_permissions(options.permissions_file);
    if (r.readable) stamp = before;
    // What the app applies at open is the start of the notice, also for a
    // file with errors (no rules, no mode looser than Ask), so that the fix
    // of an outside writer later shows its rules and modes.
    seen = r.file;
    outside_serial = next_notice_serial();
    perms = r.file;
    saved = std::move(r.file);
    perm_errors = r.errors;
    r.problems.resize(r.listed);
    perm_problems = std::move(r.problems);
}

// When the file changed on disk since the last read or write (its stamp),
// reads it and makes memory what the file holds: its modes, its rules and
// its problems, with what the person chose in this app and no save wrote yet
// on top. The rules of this session stay. A file that cannot be read keeps
// the old stamp, so that the next check reads it again. Returns whether the
// modes, the rules or the problems changed. Under perm_mutex.
bool Session::Impl::reload_if_changed() {
    if (options.permissions_file.empty()) return false;
    const FileStamp now = file_stamp();
    if (now == stamp) return false;
    AgentPermissionsRead r = read_agent_permissions(options.permissions_file);
    if (r.readable) stamp = now;
    if (r.readable && r.errors == 0) see_file(r.file);
    AgentPermissionsFile next = r.file;
    if (pending_chat) next.chat = perms.chat;
    if (pending_mcp) next.mcp = perms.mcp;
    auto has = [](const std::vector<AgentRule>& v, const AgentRule& rule) {
        return std::find(v.begin(), v.end(), rule) != v.end();
    };
    for (const AgentRule& rule : pending_added)
        if (!has(next.rules, rule)) next.rules.push_back(rule);
    for (const AgentRule& rule : pending_revoked)
        next.rules.erase(std::remove(next.rules.begin(), next.rules.end(), rule), next.rules.end());
    auto same = [](const AgentPermissionsFile& a, const AgentPermissionsFile& b) {
        return a.chat == b.chat && a.mcp == b.mcp && a.rules == b.rules;
    };
    r.problems.resize(r.listed);  // the error sentences only, as at open
    const bool changed =
        !same(next, perms) || !same(r.file, saved) || r.errors != perm_errors || r.problems != perm_problems;
    perms = std::move(next);
    saved = std::move(r.file);
    perm_errors = r.errors;
    perm_problems = std::move(r.problems);
    // A save that the file's errors refused needs no note once they are fixed.
    if (perm_errors == 0 && save_refused) {
        save_error.clear();
        save_refused = false;
    }
    if (changed) {
        perm_reloaded = true;
        // The notice's buttons follow the errors too.
        outside_serial = next_notice_serial();
    }
    return changed;
}

// A read of the file with no errors after open, at a reload or at the start
// of a save: what changed since the last one joins the notice, so that a
// change that another writer undoes before the person acts still shows. A
// read with errors grants nothing and moves neither.
void Session::Impl::see_file(const AgentPermissionsFile& file) {
    const AgentPermissionsChange next = agent_permissions_change(seen, file);
    seen = file;
    if (next.empty()) return;
    for (const AgentPermissionsChange::Mode& m : next.modes)
        if (std::find(outside.modes.begin(), outside.modes.end(), m) == outside.modes.end()) outside.modes.push_back(m);
    // An agent id holds no newline (valid_rule_agent()), so the pair is one key.
    auto join = [](std::vector<AgentRule>& into, const std::vector<AgentRule>& items) {
        if (items.empty()) return;
        std::unordered_set<std::string> held;
        for (const AgentRule& r : into) held.insert(r.agent + '\n' + r.command);
        for (const AgentRule& r : items)
            if (held.insert(r.agent + '\n' + r.command).second) into.push_back(r);
    };
    join(outside.added, next.added);
    join(outside.removed, next.removed);
    outside_serial = next_notice_serial();
}

// A save wrote `written`: the lines of the items that the person chose in
// this app (the pending modes and rules, before the save clears them) leave
// the notice, and `written` is what the file holds.
void Session::Impl::know_own_save(const AgentPermissionsFile& written) {
    auto drop_modes = [&](AgentPrincipal who) {
        outside.modes.erase(std::remove_if(outside.modes.begin(), outside.modes.end(),
                                           [&](const AgentPermissionsChange::Mode& m) { return m.who == who; }),
                            outside.modes.end());
    };
    if (pending_chat) drop_modes(AgentPrincipal::chat);
    if (pending_mcp) drop_modes(AgentPrincipal::mcp);
    for (const std::vector<AgentRule>* own : {&pending_added, &pending_revoked})
        for (const AgentRule& r : *own)
            for (std::vector<AgentRule>* lines : {&outside.added, &outside.removed})
                lines->erase(std::remove(lines->begin(), lines->end(), r), lines->end());
    seen = written;
    outside_serial = next_notice_serial();
}

Error Session::Impl::failed_save(Error e) {
    save_error = e.message;
    save_refused = false;
    return e;
}

// Saves the permissions, under a lock between apps. The file is read
// again first, and what the person chose in this app (the pending modes
// and rules) is always written into it; the rest stays as the file holds
// it, so a second app's change stays. Memory then holds what the file
// holds. A file that cannot be read, or that has errors, fails the save
// and stays as it is, byte for byte.
Error Session::Impl::save_perms() {
    if (options.permissions_file.empty()) {
        saved = perms;
        pending_chat = pending_mcp = false;
        pending_added.clear();
        pending_revoked.clear();
        return {};
    }
    const AgentPermissionsLock lock(options.permissions_file);
    if (lock.error()) return failed_save(lock.error());
    const AgentPermissionsRead now = read_agent_permissions(options.permissions_file);
    if (!now.readable)
        return failed_save(Error(caliper_codes::kPermissionsReadFailed,
                                 "The agent permissions could not be saved: their file cannot be read.",
                                 options.permissions_file));
    if (now.errors > 0) {
        Error refused = failed_save(Error(caliper_codes::kPermissionsReadFailed,
                                          "The agent permissions could not be saved: the file has errors. Fix them, "
                                          "then choose again.",
                                          options.permissions_file));
        save_refused = true;
        return refused;
    }
    // An edit that no reload read yet stays another writer's change.
    see_file(now.file);
    AgentPermissionsFile merged = now.file;
    if (pending_chat) merged.chat = perms.chat;
    if (pending_mcp) merged.mcp = perms.mcp;
    auto has = [](const std::vector<AgentRule>& v, const AgentRule& r) {
        return std::find(v.begin(), v.end(), r) != v.end();
    };
    for (const AgentRule& r : pending_added)
        if (!has(merged.rules, r)) merged.rules.push_back(r);
    for (const AgentRule& r : pending_revoked)
        merged.rules.erase(std::remove(merged.rules.begin(), merged.rules.end(), r), merged.rules.end());
    // The stamp of the file this save wrote, so that an edit right after the
    // rename still reads as a change.
    if (Error e = write_agent_permissions(options.permissions_file, merged, &stamp)) return failed_save(e);
    know_own_save(merged);
    perms = merged;
    saved = std::move(merged);
    pending_chat = pending_mcp = false;
    pending_added.clear();
    pending_revoked.clear();
    perm_problems.clear();
    perm_errors = 0;
    save_error.clear();
    save_refused = false;
    return {};
}

// The session's policy with the agent's mode and rules applied, and the
// note the registry asks for next.
ApprovalDecision Session::Impl::policy(const CommandDescriptor& d, const CommandInvocation& inv) {
    {
        std::lock_guard<std::mutex> lock(review_mutex);
        last_review = {};
    }
    const ApprovalDecision base = base_policy(d, inv);
    const AgentPrincipal who = agent_principal(inv);
    if (who == AgentPrincipal::none) return base;
    const std::string key = invocation_key(inv);
    PermissionContext c;
    // A data-loss card (bound to content) asks in every mode. A start or
    // a fork of a managed run runs Python code, as a Python loader does:
    // no rule covers it, and only its card or Allow all lets it run.
    c.bound = base == ApprovalDecision::ask && is_bound(key);
    c.python = base == ApprovalDecision::ask && (starts_run(inv.name) || python_pending(key));
    std::lock_guard<std::mutex> lock(perm_mutex);
    // The first governed command after an edit of the file on disk decides
    // by the new file.
    reload_if_changed();
    c.mode = mode_of(who);
    const std::string rule = permission_rule_key(inv);
    c.session_rule = (who == AgentPrincipal::chat ? chat_session_rules : mcp_session_rules).count(rule) > 0;
    const std::string agent = rule_agent(who);
    // A rule that the file holds for a command that can run Python code
    // never applies (rule_runs_code()), whatever the loader's reader is.
    c.saved_rule = !agent.empty() && !rule_runs_code(rule) &&
                   std::find(perms.rules.begin(), perms.rules.end(), AgentRule{agent, rule}) != perms.rules.end();
    const PermissionVerdict v = decide_agent_permission(d, inv, base, c);
    last_note = {key, ApprovalNote{v.message, v.allowed_by}};
    return v.decision;
}

ApprovalNote Session::Impl::note_of(const CommandInvocation& inv) {
    const std::string key = invocation_key(inv);
    std::lock_guard<std::mutex> lock(perm_mutex);
    if (last_note.first != key) return {};
    ApprovalNote out = std::move(last_note.second);
    last_note = {};
    return out;
}

ApprovalDecision Session::Impl::base_policy(const CommandDescriptor& d, const CommandInvocation& inv) {
    if (starts_run(inv.name)) {
        // A start or a fork of a managed run runs Python code: it waits for
        // a card from every origin, the person's own panel too
        // (design/hosted-runs.md, Review Card). A request that its handler
        // refuses anyway goes through, so that the reason comes at once.
        if (runner_precheck(inv, model_runner.load(), workspace)) return ApprovalDecision::allow;
        return ApprovalDecision::ask;
    }
    if (!user_origin(inv.origin) && runs_python(inv)) {
        // Running a script runs the user's code, so every such invocation
        // asks, whatever the command's flags say.
        std::lock_guard<std::mutex> lock(python_mutex);
        python_asked.push_back(invocation_key(inv));
        while (python_asked.size() > 256) python_asked.pop_front();
        return ApprovalDecision::ask;
    }
    if (manages_instrument(inv.name) && !user_origin(inv.origin)) {
        bind_content(inv);
        return ApprovalDecision::ask;
    }
    if (inv.name == "instrument.save" && !user_origin(inv.origin)) {
        // Writing a new instrument destroys nothing; overwriting one asks.
        if (!bool_arg(inv.args, "overwrite", false)) return ApprovalDecision::allow;
        std::string id = str_arg(inv.args, "id");
        if (id.empty()) {
            std::lock_guard<std::mutex> lock(doc_mutex);
            if (doc) id = default_save_id(*doc);
        }
        if (!instrument_saved(id)) return ApprovalDecision::allow;
        bind_content(inv);  // the card shows the file as it would be written
        return ApprovalDecision::ask;
    }
    // Replacing an open blueprint with unsaved changes is a change to the open
    // blueprint, reviewed as an edit is, with the diff of the two documents.
    if (replaces_document(inv.name) && review_for(inv.origin) && !bind_content(inv).is_null())
        return ApprovalDecision::ask;
    // With review on for its origin, an edit that changes the open blueprint
    // waits for the person, with its diff.
    if (!review_of(inv).is_null()) return ApprovalDecision::ask;
    // A request ID alone reads a retained reply. The transport verifies
    // the method and run, and an unknown ID cannot submit an operation.
    if ((inv.name == "trace.run" || inv.name == "trace.validate" || inv.name == "patch.sweep") &&
        inv.args.is_object() && inv.args.size() == 1) {
        const auto request = inv.args.find("request_id");
        if (request != inv.args.end() && request->is_number_integer() && request->get<std::uint64_t>() > 0 &&
            request->get<std::uint64_t>() <= 0xffffffffu)
            return ApprovalDecision::allow;
    }
    // Acting on the running script waits for the person when an agent
    // asks (design/instruments.md, Run Effect Class); the modes and the
    // rules then apply.
    if (d.effect == CommandEffect::run && (inv.origin == CommandOrigin::agent || inv.origin == CommandOrigin::mcp))
        return ApprovalDecision::ask;
    return default_approval_policy(d, inv);
}

// ---- Session public permission API -----------------------------------------

AgentMode Session::agent_mode(AgentPrincipal who) const {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    return impl_->mode_of(who);
}

Error Session::set_agent_mode(AgentPrincipal who, AgentMode mode) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.perm_mutex);
    if (who == AgentPrincipal::none)
        return Error(caliper_codes::kPermissionsNoPrincipal,
                     "Only the side chat's agent and mcp clients have a mode.");
    AgentMode& slot = who == AgentPrincipal::chat ? im.perms.chat : im.perms.mcp;
    bool& pending = who == AgentPrincipal::chat ? im.pending_chat : im.pending_mcp;
    const AgentMode before = slot;
    const bool was_pending = pending;
    // The person's choice is always written, also when memory holds it already.
    slot = mode;
    pending = true;
    const Error e = im.save_perms();
    // Allow all holds only once the file says so. Another mode holds at once
    // even when its save failed, and saved_agent_mode() and
    // permission_save_error() say that the file still holds the old one.
    if (e && mode == AgentMode::allow_all) {
        slot = before;
        pending = was_pending;
    }
    return e;
}

AgentMode Session::saved_agent_mode(AgentPrincipal who) const {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    return who == AgentPrincipal::chat ? impl_->saved.chat
                                       : who == AgentPrincipal::mcp ? impl_->saved.mcp : AgentMode::ask;
}

std::string Session::permission_save_error() const {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    return impl_->save_error;
}

void Session::set_chat_agent(const std::string& agent_id) {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    impl_->chat_agent = agent_id;
}

std::string Session::chat_agent() const {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    return impl_->chat_agent;
}

void Session::end_chat_session() {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    impl_->chat_session_rules.clear();
}

bool Session::approval_offers_rules(const CommandInvocation& parked) const {
    const AgentPrincipal who = agent_principal(parked);
    // rule_command_allowed() refuses the commands whose card is bound to
    // content and those that can run Python code (rule_runs_code()), the
    // loader commands included; the check of a Python loader at decision time
    // below stays as a second guard.
    if (who == AgentPrincipal::none || !rule_command_allowed(permission_rule_key(parked))) return false;
    if (impl_->python_pending(Impl::invocation_key(parked))) return false;
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    return who == AgentPrincipal::mcp || !impl_->rule_agent(who).empty();
}

Error Session::allow_always(const CommandInvocation& parked, RuleScope scope) {
    if (!approval_offers_rules(parked))
        return Error(caliper_codes::kPermissionsNoRule,
                     "This approval cannot become a rule; it is decided on its card each time.", parked.name);
    Impl& im = *impl_;
    const AgentPrincipal who = agent_principal(parked);
    // The key the policy looks rules up by: a run command's carries its
    // target (run.set_param:lr), so that the rule allows one parameter.
    const std::string key = permission_rule_key(parked);
    std::lock_guard<std::mutex> lock(im.perm_mutex);
    if (scope == RuleScope::session) {
        (who == AgentPrincipal::chat ? im.chat_session_rules : im.mcp_session_rules).insert(key);
        return {};
    }
    const AgentRule rule{im.rule_agent(who), key};
    auto has = [](const std::vector<AgentRule>& v, const AgentRule& r) {
        return std::find(v.begin(), v.end(), r) != v.end();
    };
    const bool held = has(im.perms.rules, rule), added = has(im.pending_added, rule),
               revoked = has(im.pending_revoked, rule);
    if (!held) im.perms.rules.push_back(rule);
    // The person's choice is always written, also when memory holds it already.
    im.pending_revoked.erase(std::remove(im.pending_revoked.begin(), im.pending_revoked.end(), rule),
                             im.pending_revoked.end());
    if (!added) im.pending_added.push_back(rule);
    const Error e = im.save_perms();
    // A saved rule holds only once the file holds it, as Allow all does.
    if (e) {
        if (!held)
            im.perms.rules.erase(std::remove(im.perms.rules.begin(), im.perms.rules.end(), rule), im.perms.rules.end());
        if (!added)
            im.pending_added.erase(std::remove(im.pending_added.begin(), im.pending_added.end(), rule),
                                   im.pending_added.end());
        if (revoked) im.pending_revoked.push_back(rule);
    }
    return e;
}

std::vector<AgentRule> Session::saved_agent_rules() const {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    return impl_->perms.rules;
}

bool Session::revoke_agent_rule(const AgentRule& rule) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.perm_mutex);
    const auto it = std::find(im.perms.rules.begin(), im.perms.rules.end(), rule);
    if (it == im.perms.rules.end()) return false;
    im.perms.rules.erase(it);
    im.pending_added.erase(std::remove(im.pending_added.begin(), im.pending_added.end(), rule), im.pending_added.end());
    if (std::find(im.pending_revoked.begin(), im.pending_revoked.end(), rule) == im.pending_revoked.end())
        im.pending_revoked.push_back(rule);
    im.save_perms();
    return true;
}

std::vector<std::string> Session::permission_problems() const {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    return impl_->perm_problems;
}

PermissionErrors Session::permission_errors() const {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    PermissionErrors out;
    out.count = impl_->perm_errors;
    if (!impl_->perm_problems.empty()) out.first = impl_->perm_problems.front();
    return out;
}

bool Session::refresh_permissions() {
    std::unique_lock<std::mutex> lock(impl_->perm_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    impl_->reload_if_changed();
    return std::exchange(impl_->perm_reloaded, false);
}

AgentPermissionsChange Session::permission_change() const {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    AgentPermissionsChange out = impl_->outside;
    const AgentPermissionsFile& file = impl_->seen;
    // While the file has errors it grants nothing, and End and Revoke have nothing to act on.
    const bool clean = impl_->perm_errors == 0;
    for (const AgentPermissionsChange::Mode& m : out.modes)
        out.modes_held.push_back(clean && (m.who == AgentPrincipal::mcp ? file.mcp : file.chat) == m.after);
    if (!out.added.empty()) {
        // An agent id holds no newline (valid_rule_agent()), so the pair is one key.
        std::unordered_set<std::string> held;
        for (const AgentRule& r : file.rules) held.insert(r.agent + '\n' + r.command);
        for (const AgentRule& r : out.added)
            out.added_held.push_back(clean && held.count(r.agent + '\n' + r.command) > 0);
    }
    return out;
}

std::uint64_t Session::permission_change_serial() const {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    return impl_->outside_serial;
}

void Session::dismiss_permission_change() {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    impl_->outside = {};
    impl_->outside_serial = next_notice_serial();
}

PermissionCodeRules Session::permission_code_rules() const {
    std::lock_guard<std::mutex> lock(impl_->perm_mutex);
    PermissionCodeRules out;
    for (const AgentRule& r : impl_->perms.rules)
        if (rule_runs_code(r.command) && out.count++ == 0) out.first = r;
    return out;
}

}  // namespace caliper_builder
