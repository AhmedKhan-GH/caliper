// session_preview.cpp: blueprint-edit review and stacked preview command handlers
// of Session::Impl (session_internal.h).
#include "caliper_codes.gen.h"
#include "session_internal.h"

#include <algorithm>

namespace caliper_builder {

namespace {

using nlohmann::json;
using namespace session_detail;
using namespace session_internal;

}  // namespace

// ---- review of blueprint edits --------------------------------------------------

bool Session::Impl::review_for(CommandOrigin o) const { return review_on[static_cast<std::size_t>(o)].load(); }

// The lines a change removes and adds, in order, without the line numbers
// and the context of a unified diff, so that the same change made on a
// blueprint that changed elsewhere compares equal.
std::string Session::Impl::change_lines(const std::string& before, const std::string& after) {
    const std::string diff = unified_line_diff(before, after, "a", "b", 0);
    std::string out;
    std::size_t start = 0;
    int line = 0;
    while (start < diff.size()) {
        std::size_t end = diff.find('\n', start);
        if (end == std::string::npos) end = diff.size();
        const std::string_view l(diff.data() + start, end - start);
        if (++line > 2 && l.rfind("@@", 0) != 0) {
            out.append(l);
            out += '\n';
        }
        start = end + 1;
    }
    return out;
}

// The review of an invocation, or null when it needs none: review is off
// for its origin, it is not an edit of the open blueprint, it is a dry run or
// names a preview, or it would fail or change nothing. A review is kept
// for the handler, which runs the edit only as it was shown.
json Session::Impl::review_of(const CommandInvocation& inv) {
    if (!is_blueprint_edit_command(inv.name) || !review_for(inv.origin) || !inv.preview.empty() ||
        bool_arg(inv.args, "dry_run", false))
        return nullptr;
    Reviewed kept;
    json review;
    {
        std::lock_guard<std::mutex> lock(doc_mutex);
        if (!doc) return nullptr;
        json args = inv.args;
        BlueprintEdit e = edit_blueprint(doc->blueprint, inv.name, args);
        if (e.error || e.blueprint == doc->blueprint) return nullptr;
        const std::string before = blueprint::to_toml(doc->blueprint);
        const std::string after = blueprint::to_toml(e.blueprint);
        const std::string label = blueprint_label();
        review = {{"diff", unified_line_diff(before, after, "a/" + label, "b/" + label)},
                  {"warnings", warnings_json(e.warnings)}};
        kept = Reviewed{invocation_key(inv), doc->id, change_lines(before, after)};
    }
    std::lock_guard<std::mutex> lock(review_mutex);
    reviewed.push_back(std::move(kept));
    while (reviewed.size() > 256) reviewed.pop_front();
    last_review = {invocation_key(inv), review};
    return review;
}

std::string Session::Impl::encode_reviewed_run_interpreter(const RunInterpreter& interpreter,
                                                           const std::string& identity) {
    return json{{"path", interpreter.path},
                {"source", interpreter.source},
                {"version", interpreter.version},
                {"identity", identity}}
        .dump(-1, ' ', false, json::error_handler_t::replace);
}

bool Session::Impl::decode_reviewed_run_interpreter(const std::string& encoded, RunInterpreter* interpreter,
                                                    std::string* identity) {
    const json parsed = json::parse(encoded, nullptr, false);
    if (!parsed.is_object()) return false;
    const auto path = parsed.find("path");
    const auto source = parsed.find("source");
    const auto version = parsed.find("version");
    const auto id = parsed.find("identity");
    if (path == parsed.end() || !path->is_string() || source == parsed.end() || !source->is_string() ||
        version == parsed.end() || !version->is_string() || id == parsed.end() || !id->is_string())
        return false;
    interpreter->path = path->get<std::string>();
    interpreter->source = source->get<std::string>();
    interpreter->version = version->get<std::string>();
    *identity = id->get<std::string>();
    return true;
}

// What the registry keeps with a parked invocation: the review the policy
// just computed for it.
ApprovalContent Session::Impl::parked_review(const CommandInvocation& inv) {
    const std::string key = invocation_key(inv);
    std::optional<RunInterpreter> named;
    std::string identity;
    if (inv.name == "run.start") {
        // Resolve the interpreter choice and metadata identity before locking review_mutex.
        ModelRunner* runner = model_runner.load();
        if (!runner) return ApprovalContent(nullptr, [] { return false; });
        named = runner->interpreter();
        identity = run_interpreter_identity(named->path);
    }
    ApprovalContent out;
    {
        std::lock_guard<std::mutex> lock(review_mutex);
        if (last_review.first == key) {
            out = std::move(last_review.second);
            last_review = {};
        } else {
            const bool needs_binding = inv.name == "instrument.copy" || inv.name == "instrument.rename" ||
                                       inv.name == "instrument.remove" || inv.name == "instrument.save" ||
                                       replaces_document(inv.name);
            if (needs_binding) return ApprovalContent(nullptr, [] { return false; });
        }
        if (named) {
            parked_run_interpreters.emplace_back(key, *named);
            while (parked_run_interpreters.size() > 256) parked_run_interpreters.pop_front();
        }
    }
    if (named) {
        // The card names the interpreter that a start uses now. The approval holds only while
        // that full choice (path, source, version, symlink target, and pyvenv.cfg metadata) stays
        // the same, in both cached-review and uncached-review paths, and a start never runs on
        // another interpreter than the card named.
        json interp{{"path", named->path}, {"source", named->source}};
        if (!named->version.empty()) interp["version"] = named->version;
        out.review = {{"interpreter", std::move(interp)}, {"card", run_card_text(inv, "", &*named)}};
        auto prev_validate = std::move(out.validate);
        out.validate = [this, bound = *named, identity, prev = std::move(prev_validate)] {
            if (prev && !prev()) return false;
            ModelRunner* now = model_runner.load();
            if (!now) return false;
            const RunInterpreter current = now->interpreter();
            return current == bound && run_interpreter_identity(current.path) == identity;
        };
        out.digest = encode_reviewed_run_interpreter(*named, identity);
    }
    return out;
}

std::optional<RunInterpreter> Session::pending_run_interpreter(const std::string& approval_id) const {
    std::lock_guard<std::mutex> lock(impl_->review_mutex);
    const auto it = impl_->pending_run_interpreters.find(approval_id);
    if (it == impl_->pending_run_interpreters.end()) return std::nullopt;
    return it->second;
}

std::optional<Session::Impl::Reviewed> Session::Impl::take_reviewed(const CommandInvocation& inv) {
    const std::string key = invocation_key(inv);
    std::lock_guard<std::mutex> lock(review_mutex);
    const auto it = std::find_if(reviewed.begin(), reviewed.end(), [&](const Reviewed& r) { return r.key == key; });
    if (it == reviewed.end()) return std::nullopt;
    Reviewed out = std::move(*it);
    reviewed.erase(it);
    return out;
}

CommandOutput Session::Impl::review_status(const CommandContext& ctx) {
    const CommandOrigin o = ctx.invocation.origin;
    return CommandOutput::ok(
        {{"origin", command_origin_name(o)}, {"blueprint_edits", review_for(o)}, {"destructive", !user_origin(o)}});
}

// The person's Approve or Deny on one card, from the app's own UI or its
// browser session (the registry refuses every other origin). The browser
// page (client browser) decides only the card of a run start or fork that it
// asked for itself, in the same session; every other card, an agent's loader
// run, an instrument write or an edit's review included, stays the app's. It
// takes the path of the card's buttons: the queue runs the decision at its
// next drain, so this handler, which runs inside a drain, never runs another
// command itself, and the decided command's outcome is the queue's
// (approval_outcome(), GET /v0/approvals/{id}).
CommandOutput Session::Impl::approval_decide(const CommandContext& ctx) {
    const std::string approval = str_arg(ctx.invocation.args, "approval");
    const std::string decision = str_arg(ctx.invocation.args, "decision");
    const std::vector<PendingApproval> waiting = registry->pending_approvals();
    const auto card = std::find_if(waiting.begin(), waiting.end(), [&](const PendingApproval& p) { return p.approval == approval; });
    if (card == waiting.end())
        return fail(caliper_codes::kCommandUnknownApproval, "No command waits for approval under this id.", "args.approval");
    if (ctx.invocation.client == "browser") {
        const CommandInvocation& asked = card->invocation;
        const bool own = asked.origin == CommandOrigin::ui && asked.client == "browser" && !asked.session.empty() &&
                         asked.session == ctx.invocation.session && (asked.name == "run.start" || asked.name == "run.fork");
        if (!own)
            return fail(caliper_codes::kCommandNotAllowed,
                        "The browser page decides only the run starts and forks that it asked for; the person decides "
                        "this card in Caliper App.",
                        "args.approval");
    }
    if (decision == "approve") queue->approve(approval);
    else queue->deny(approval);
    return CommandOutput::ok({{"approval", approval}, {"decision", decision}});
}

// ---- stacked previews (all under doc_mutex) --------------------------------

std::chrono::steady_clock::time_point Session::Impl::preview_now() const {
    return options.preview.now ? options.preview.now() : std::chrono::steady_clock::now();
}

// Drops the previews left unused for longer than the idle limit.
void Session::Impl::sweep_previews() {
    const auto now = preview_now();
    for (auto it = previews.begin(); it != previews.end();) {
        if (now - it->second->used > options.preview.idle) {
            expired.push_back(it->first);
            while (expired.size() > 64) expired.pop_front();
            it = previews.erase(it);
            state_changed();
        } else {
            ++it;
        }
    }
}

// Finds a preview, after dropping the expired ones, and marks it used.
Error Session::Impl::find_preview(const std::string& id, const std::string& where, Preview** out) {
    sweep_previews();
    const auto it = previews.find(id);
    if (it == previews.end()) {
        if (std::find(expired.begin(), expired.end(), id) != expired.end()) {
            const auto minutes = std::chrono::duration_cast<std::chrono::minutes>(options.preview.idle).count();
            return Error(caliper_codes::kPreviewExpired,
                         "The preview " + id + " was dropped after " + std::to_string(minutes) +
                             " minutes without use; preview.begin starts a new one.",
                         where);
        }
        return Error(caliper_codes::kPreviewNotFound,
                     "No preview has the id " + id + "; preview.begin starts one.", where);
    }
    if (it->second.use_count() != 1) it->second = std::make_shared<Preview>(*it->second);
    it->second->used = preview_now();
    *out = it->second.get();
    return {};
}

// Makes the preview's shadow the open blueprint with its stack applied again,
// when the open blueprint changed since the shadow was computed.
Error Session::Impl::refresh_preview(Preview& p) {
    if (!doc || doc->id != p.doc)
        return Error(caliper_codes::kHistoryConflict,
                     "The preview " + p.id +
                         " was made on a blueprint that is no longer open; discard it and begin a "
                         "new one on the open blueprint.");
    if (doc->blueprint == p.base) return {};
    blueprint::Blueprint s = doc->blueprint;
    for (const CommandInvocation& inv : p.stack) {
        json args = inv.args;
        BlueprintEdit e = edit_blueprint(s, inv.name, args);
        if (e.error)
            return Error(caliper_codes::kHistoryConflict,
                         "The open blueprint changed since the preview's edits were made, and its " + inv.name +
                             " no longer applies: " + e.error.message + " (" + e.error.code + ")",
                         e.error.where);
        s = std::move(e.blueprint);
    }
    p.base = doc->blueprint;
    p.shadow = std::move(s);
    state_changed();
    return {};
}

Error Session::Impl::use_preview(const std::string& id, const std::string& where, Preview** out) {
    if (Error e = find_preview(id, where, out)) return e;
    return refresh_preview(**out);
}

// The rule of a scoped preview: it takes new sources and panels, and
// changes only its target, the sources a target panel binds (following
// `from`) and the items it added itself.
Error Session::Impl::check_scope(const Preview& p, const std::string& name, const json& args) const {
    if (p.panel.empty() && p.source.empty()) return {};
    const std::string target = p.panel.empty() ? "source " + p.source : "panel " + p.panel;
    if (name == "blueprint.set_text" || name == "layout.set" || name == "layout.lock")
        return Error(caliper_codes::kPreviewOutOfScope,
                     "A preview of the " + target + " cannot replace the whole blueprint or the whole layout; change "
                                                    "the target with the other edits.",
                     "name");
    if (name == "source.add" || name == "panel.create") return {};
    std::set<std::string> panels;
    std::set<std::string> sources;
    if (!p.panel.empty()) panels.insert(p.panel);
    if (!p.source.empty()) sources.insert(p.source);
    for (const CommandInvocation& inv : p.stack) {
        if (inv.name == "panel.create") panels.insert(str_arg(inv.args, "id"));
        if (inv.name == "source.add") sources.insert(str_arg(inv.args, "id"));
    }
    if (const blueprint::Panel* panel = p.panel.empty() ? nullptr : p.shadow.find_panel(p.panel)) {
        std::vector<std::string> todo;
        for (const auto& slot : panel->bind)
            for (const std::string& b : slot.second.bindings) todo.push_back(b.substr(0, b.find('.')));
        while (!todo.empty() && sources.size() < 4096) {
            const std::string id = todo.back();
            todo.pop_back();
            if (!sources.insert(id).second) continue;
            const blueprint::Source* src = p.shadow.find_source(id);
            if (src && src->from) todo.push_back(*src->from);
        }
    }
    const bool panel_edit = name == "panel.patch" || name == "panel.remove" || name == "layout.place";
    const std::string id = str_arg(args, name == "layout.place" ? "panel" : "id");
    if (panel_edit ? panels.count(id) : sources.count(id)) return {};
    return Error(caliper_codes::kPreviewOutOfScope,
                 "This preview is about the " + target + ", so it changes only that target, the sources it "
                 "binds and what the preview added; " + id + " is outside it.",
                 name == "layout.place" ? "args.panel" : "args.id");
}

// An edit that names a preview: it applies to the shadow and reports no
// effect, so the registry neither journals it nor files a step.
CommandOutput Session::Impl::preview_edit(const CommandContext& ctx, bool dry) {
    auto quiet = [](CommandOutput out) {
        out.no_effect = true;
        return out;
    };
    if (!doc) return quiet(no_open_blueprint());
    Preview* p = nullptr;
    if (Error e = use_preview(ctx.invocation.preview, "preview", &p)) return quiet(CommandOutput::fail(e));
    const std::string& name = ctx.invocation.name;
    const json& args = ctx.invocation.args;
    if (Error e = check_scope(*p, name, args)) return quiet(CommandOutput::fail(e));
    json completed = args;
    BlueprintEdit e = edit_blueprint(p->shadow, name, completed);
    if (e.error) return quiet(CommandOutput::fail(e.error));
    const std::string label = blueprint_label();
    json result = std::move(e.result);
    result["warnings"] = warnings_json(e.warnings);
    result["diff"] = unified_line_diff(blueprint::to_toml(p->shadow), blueprint::to_toml(e.blueprint), "a/" + label, "b/" + label);
    result["applied"] = !dry;
    if (dry || e.blueprint == p->shadow) return CommandOutput::unchanged(std::move(result));
    CommandInvocation kept;
    kept.id = ctx.invocation.id;
    kept.name = name;
    kept.args = args;
    kept.args.erase("dry_run");
    kept.origin = ctx.invocation.origin;
    kept.merge_key = ctx.invocation.merge_key;
    const std::size_t bytes = kept.args.dump(-1, ' ', false, json::error_handler_t::replace).size() + name.size();
    // A run with one merge key sets the same thing each time, so its
    // newest edit takes the place of the one before.
    const bool merges = !kept.merge_key.empty() && !p->stack.empty() && p->stack.back().merge_key == kept.merge_key &&
                        p->stack.back().name == name;
    const std::size_t replaced = merges ? p->stack.back().args.dump(-1, ' ', false, json::error_handler_t::replace).size() +
                                              name.size()
                                        : 0;
    if (!merges && p->stack.size() >= options.preview.max_edits)
        return quiet(fail(caliper_codes::kPreviewTooManyEdits,
                          "The preview holds " + std::to_string(p->stack.size()) +
                              " edits, the most it takes; it can be committed or discarded, or a new one begun.",
                          "preview"));
    if (p->bytes - replaced + bytes > options.preview.max_bytes)
        return quiet(fail(caliper_codes::kPreviewTooLarge,
                          "The preview's edits would hold more than " +
                              std::to_string(options.preview.max_bytes >> 10) + " KiB of arguments.",
                          "preview"));
    if (merges) {
        p->bytes -= replaced;
        p->stack.back() = std::move(kept);
    } else {
        p->stack.push_back(std::move(kept));
    }
    p->bytes += bytes;
    p->shadow = std::move(e.blueprint);
    state_changed();
    return CommandOutput::unchanged(std::move(result));
}

json Session::Impl::scope_json(const std::string& id) { return id.empty() ? json(nullptr) : json(id); }

CommandOutput Session::Impl::preview_begin(const CommandContext& ctx) {
    std::lock_guard<std::mutex> lock(doc_mutex);
    if (!doc) return no_open_blueprint();
    sweep_previews();
    const json& a = ctx.invocation.args;
    std::string id = str_arg(a, "id");
    const std::string panel = str_arg(a, "panel");
    const std::string source = str_arg(a, "source");
    if (!panel.empty() && !source.empty())
        return fail(caliper_codes::kPreviewBadScope, "A preview is about a panel or a source, not both.", "args.source");
    if (!panel.empty() && !doc->blueprint.find_panel(panel))
        return fail(caliper_codes::kPanelNotFound,
                    "The open blueprint has no panel " + panel + "; blueprint.get lists them.", "args.panel");
    if (!source.empty() && !doc->blueprint.find_source(source))
        return fail(caliper_codes::kSourceNotFound,
                    "The open blueprint has no source " + source + "; blueprint.get lists them.", "args.source");
    if (!id.empty() && previews.count(id))
        return fail(caliper_codes::kPreviewExists,
                    "A preview " + id + " is open already; preview.discard ends it.", "args.id");
    if (previews.size() >= options.preview.max_previews)
        return fail(caliper_codes::kPreviewTooMany,
                    std::to_string(previews.size()) +
                        " previews are open, the most a workspace keeps; commit or discard "
                        "one first.");
    while (id.empty() || previews.count(id)) id = "preview-" + std::to_string(next_preview++);
    expired.erase(std::remove(expired.begin(), expired.end(), id), expired.end());
    Preview p;
    p.id = id;
    p.doc = doc->id;
    p.base = doc->blueprint;
    p.shadow = doc->blueprint;
    p.panel = panel;
    p.source = source;
    p.used = preview_now();
    previews.emplace(id, std::make_shared<Preview>(std::move(p)));
    state_changed();
    return CommandOutput::ok({{"id", id}, {"panel", scope_json(panel)}, {"source", scope_json(source)}});
}

CommandOutput Session::Impl::preview_diff(const CommandContext& ctx) {
    std::lock_guard<std::mutex> lock(doc_mutex);
    if (!doc) return no_open_blueprint();
    Preview* p = nullptr;
    if (Error e = use_preview(str_arg(ctx.invocation.args, "id"), "args.id", &p)) return CommandOutput::fail(e);
    const std::string label = blueprint_label();
    return CommandOutput::ok(
        {{"id", p->id},
         {"edits", p->stack.size()},
         {"diff", unified_line_diff(blueprint::to_toml(doc->blueprint), blueprint::to_toml(p->shadow), "a/" + label, "b/" + label)},
         {"warnings", warnings_json(blueprint::validate(p->shadow, resolver()).diagnostics)},
         {"panel", scope_json(p->panel)},
         {"source", scope_json(p->source)}});
}

// Accept: the person's act, so only ui and builder commit. The edits run
// as the registry's follow-ups, after being applied again to the open
// blueprint here, so a stack that no longer applies changes nothing.
CommandOutput Session::Impl::preview_commit(const CommandContext& ctx) {
    if (!user_origin(ctx.invocation.origin))
        return fail(caliper_codes::kPreviewNotAllowed,
                    "Only the person commits a preview, with Accept in Caliper; it stays open for them to accept "
                    "or reject.");
    std::lock_guard<std::mutex> lock(doc_mutex);
    if (!doc) return no_open_blueprint();
    Preview* p = nullptr;
    if (Error e = use_preview(str_arg(ctx.invocation.args, "id"), "args.id", &p)) return CommandOutput::fail(e);
    const std::string label = blueprint_label();
    json result{
        {"id", p->id},
        {"edits", p->stack.size()},
        {"diff", unified_line_diff(blueprint::to_toml(doc->blueprint), blueprint::to_toml(p->shadow), "a/" + label, "b/" + label)},
        {"warnings", warnings_json(blueprint::validate(p->shadow, resolver()).diagnostics)}};
    std::vector<CommandInvocation> edits = std::move(p->stack);
    const std::string group = p->id;
    previews.erase(group);
    state_changed();
    if (edits.empty()) return CommandOutput::unchanged(std::move(result));
    for (CommandInvocation& inv : edits) {
        inv.id.clear();
        inv.group = group;
        inv.merge_key.clear();
        inv.preview.clear();
    }
    CommandOutput out = CommandOutput::ok(std::move(result));
    out.follow_ups = std::move(edits);
    return out;
}

CommandOutput Session::Impl::preview_discard(const CommandContext& ctx) {
    std::lock_guard<std::mutex> lock(doc_mutex);
    Preview* p = nullptr;
    if (Error e = find_preview(str_arg(ctx.invocation.args, "id"), "args.id", &p)) return CommandOutput::fail(e);
    const std::string id = p->id;
    json result{{"id", id}, {"edits", p->stack.size()}};
    previews.erase(id);
    state_changed();
    return CommandOutput::ok(std::move(result));
}

void Session::set_review(CommandOrigin origin, bool on) {
    impl_->review_on[static_cast<std::size_t>(origin)].store(on);
}

ReviewSettings Session::review() const {
    ReviewSettings out;
    for (CommandOrigin o : {CommandOrigin::ui, CommandOrigin::builder, CommandOrigin::agent, CommandOrigin::mcp,
                            CommandOrigin::api})
        out.set(o, impl_->review_for(o));
    return out;
}

}  // namespace caliper_builder
