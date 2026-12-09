// session.cpp: Session lifecycle, shared Impl helpers, command binding, host
// bridges, and journal replay. Domain command groups live in
// session_catalog.cpp, session_blueprint.cpp, session_preview.cpp, and
// session_permissions.cpp.
#include "caliper_codes.gen.h"
#include "session_internal.h"
#include "piece_usage.h"
#include "../workspace_files.h"

#include <caliper_builder/session/evaluation_scope.h>

#include <cctype>
#include <exception>

namespace caliper_builder {

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using namespace session_detail;
using namespace session_internal;

}  // namespace

CommandOutput SessionHost::check_blueprint(const blueprint::Blueprint&, const std::vector<PanelData>&, int, int) {
    return fail(caliper_codes::kCommandNotAvailable,
                "blueprint.check needs the blueprint runtime, which is not available on this host.");
}

CommandOutput SessionHost::check_blueprint(const blueprint::Blueprint& blueprint, const std::vector<PanelData>& panels,
                                           int width, int height, const BlueprintCheckOptions& options) {
    (void)options;
    return check_blueprint(blueprint, panels, width, height);
}

CommandOutput SessionHost::app_stop_instrument(const std::string&) {
    return fail(caliper_codes::kCommandNotAvailable, "This host has no instrument process.");
}

const std::vector<std::string>& session_host_commands() {
    static const std::vector<std::string> names = {"app.info",      "app.instruments", "app.launch", "app.stop_instrument", "panel.render",
                                                   "blueprint.check", "capture.frame", "camera.get",   "camera.set"};
    return names;
}

// ---- shared helpers --------------------------------------------------------

std::shared_ptr<SessionHost> Session::Impl::current_host() const {
    std::lock_guard<std::mutex> lock(host_mutex);
    return host;
}

blueprint::SourceResolver Session::Impl::resolver() const {
    const Catalog* cat = catalog.get();
    return [cat](const std::string& id) -> std::optional<blueprint::ResolvedSource> {
        CatalogDescribeResult d = cat->describe(id);
        if (d.error || !d.entry) return std::nullopt;
        const CatalogEntry& e = *d.entry;
        blueprint::ResolvedSource r;
        r.kind = catalog_kind_name(e.kind);
        if (e.columns) {
            std::vector<blueprint::ResolvedColumn> cols;
            for (const auto& c : *e.columns) cols.push_back({c.name, c.type});
            r.columns = std::move(cols);
        }
        if (e.dtype) r.dtype = catalog_dtype_name(*e.dtype);
        r.shape = e.shape;
        r.wire = e.wire;
        return r;
    };
}

std::string Session::Impl::rel(const fs::path& p) const {
    const std::string c = p.u8string();
    if (path_within(c, workspace) && c.size() > workspace.size())
        return fs::u8path(c.substr(workspace.size() + 1)).generic_u8string();
    return p.generic_u8string();
}

fs::path Session::Impl::ws() const { return fs::u8path(workspace); }

std::string Session::Impl::blueprint_label() const {
    if (doc && doc->path) return *doc->path;
    if (doc && doc->instrument_id) return *doc->instrument_id + ".blueprint.toml";
    return "blueprint.toml";
}

// Reads, parses and validates a blueprint file given relative to the workspace.
LoadedBlueprint Session::Impl::load_blueprint_file(const std::string& rel_path, const blueprint::SourceResolver& res,
                                                   std::string* raw_digest) const {
    LoadedBlueprint out;
    const fs::path p = fs::u8path(rel_path);
    bool dotdot = false;
    for (const auto& part : p) dotdot = dotdot || part == "..";
    if (rel_path.empty() || p.is_absolute() || p.has_root_name() || p.has_root_directory() || dotdot) {
        out.error = Error(caliper_codes::kBlueprintPathRefused,
                          "A blueprint path is relative to the workspace and has no .. segment.", "args.path");
        return out;
    }
    std::error_code ec;
    const fs::path canonical = fs::canonical(ws() / p, ec);
    if (ec || !fs::is_regular_file(canonical, ec)) {
        out.error = Error(caliper_codes::kBlueprintNotFound, "The workspace has no blueprint file " + rel_path + ".",
                          "args.path");
        return out;
    }
    if (!path_within(canonical.u8string(), workspace)) {
        out.error =
            Error(caliper_codes::kBlueprintPathRefused, "The blueprint file lies outside the workspace.", "args.path");
        return out;
    }
    std::string text;
    const auto normalized = p.lexically_normal();
    const Error read_error = *normalized.begin() == "instruments"
        ? read_workspace_file(ws(), ws() / normalized, blueprint::limits::kTextBytes, text, caliper_codes::kBlueprintTooLarge)
        : read_file_bounded(canonical.u8string(), blueprint::limits::kTextBytes, &text, caliper_codes::kBlueprintTooLarge);
    if (const Error& e = read_error) {
        out.error = e.code == caliper_codes::kSessionIo
                        ? Error(caliper_codes::kBlueprintNotFound, "The blueprint file could not be read.", "args.path")
                        : e;
        return out;
    }
    BlueprintTextCheck checked = check_blueprint_text(text, res);
    if (checked.error) {
        out.error = checked.error;
        return out;
    }
    if (raw_digest) *raw_digest = command_sha256_hex(text);
    out.blueprint = std::move(checked.blueprint);
    out.diagnostics = std::move(checked.diagnostics);
    out.path = rel(canonical);
    // Associate with a workspace instrument when out.path is instruments/<stem>/<file>
    // and instruments/<stem>/<stem>.caliper.toml is a valid blueprint manifest naming <file>.
    constexpr std::string_view kInstrumentsPrefix = "instruments/";
    if (out.path.rfind(kInstrumentsPrefix, 0) == 0) {
        const std::string_view rest = std::string_view(out.path).substr(kInstrumentsPrefix.size());
        const std::size_t slash = rest.find('/');
        if (slash != std::string_view::npos && rest.find('/', slash + 1) == std::string_view::npos) {
            const std::string stem(rest.substr(0, slash));
            const std::string file(rest.substr(slash + 1));
            if (valid_id(stem) && plain_file_name(file)) {
                const fs::path manifest = ws() / "instruments" / fs::u8path(stem) / fs::u8path(stem + ".caliper.toml");
                std::error_code mec;
                if (fs::is_regular_file(fs::symlink_status(manifest, mec))) {
                    const ManifestInfo m = read_manifest(ws(), manifest);
                    if (!m.error && m.kind == "blueprint" && m.blueprint == file) {
                        out.instrument_id = stem;
                        out.manifest_name = m.name;
                    }
                }
            }
        }
    }
    return out;
}

// The blueprint of a saved instrument, by its folder id.
LoadedBlueprint Session::Impl::load_instrument(const std::string& id, const blueprint::SourceResolver& res) const {
    LoadedBlueprint out;
    const fs::path folder = ws() / "instruments" / fs::u8path(id);
    const fs::path manifest = folder / fs::u8path(id + ".caliper.toml");
    std::error_code ec;
    if (!valid_id(id) || check_instrument_folder(ws(), id) || !fs::is_regular_file(fs::symlink_status(manifest, ec))) {
        out.error = Error(caliper_codes::kInstrumentNotFound,
                          "The workspace has no instrument " + id + "; instrument.list shows the saved ones.",
                          "args.id");
        return out;
    }
    ManifestInfo m = read_manifest(ws(), manifest);
    if (m.error) {
        out.error = m.error;
        out.error.where = "args.id";
        return out;
    }
    if (m.kind != "blueprint" || !plain_file_name(m.blueprint)) {
        out.error = Error(caliper_codes::kInstrumentNotBlueprint,
                          "The instrument " + id + " is not written as a blueprint, so it cannot be edited here.",
                          "args.id");
        return out;
    }
    LoadedBlueprint loaded = load_blueprint_file(rel(folder / fs::u8path(m.blueprint)), res);
    if (!loaded.error) {
        loaded.instrument_id = id;
        loaded.manifest_name = m.name;
    }
    return loaded;
}

// The event `refused` of each program whose pinned piece is missing from
// its source or has another hash, or whose pin has no hash, when a blueprint
// opens (design/programmable-graphics.md, Status and Events). The blueprint
// opens all the same, and the host never pins another version on its own.
void Session::Impl::refuse_unresolved_pins(const blueprint::Blueprint& s) {
    for (const blueprint::Program& p : s.programs) {
        if (!p.piece) continue;
        const FoundPiece f = resolve_blueprint_pin(PieceLibrary::builtin(), workspace, s, *p.piece);
        if (!f.error) continue;
        ProgramStatus st;
        st.id = p.id;
        st.kind = "piece";
        st.state = "refused";
        st.panel = p.panel.value_or("");
        st.error = ProgramError{f.error.code, f.error.message, 0, 0};
        push_program_event(*events, st, "refused");
    }
}

bool Session::Impl::instrument_saved(const std::string& id) const {
    if (!valid_id(id)) return false;
    std::error_code ec;
    const fs::path folder = ws() / "instruments" / fs::u8path(id);
    if (check_instrument_folder(ws(), id)) return false;
    return fs::exists(fs::symlink_status(folder / fs::u8path(id + ".caliper.toml"), ec)) ||
           fs::exists(fs::symlink_status(folder / fs::u8path(id + ".blueprint.toml"), ec));
}

std::string Session::Impl::default_save_id(const Document& d) const {
    if (d.instrument_id) return *d.instrument_id;
    const std::string title = d.blueprint.instrument.title.value_or("");
    std::string id;
    bool dash = false;
    for (char c : title) {
        const char l = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if ((l >= 'a' && l <= 'z') || (l >= '0' && l <= '9')) {
            if (dash && !id.empty()) id += '-';
            dash = false;
            id += l;
        } else {
            dash = true;
        }
    }
    if (id.empty()) id = "dashboard";
    if (id[0] < 'a' || id[0] > 'z') id = "d-" + id;
    if (id.size() > 56) id.resize(56);
    while (!id.empty() && id.back() == '-') id.pop_back();
    if (id.empty()) id = "dashboard";
    if (!instrument_saved(id)) return id;
    for (int n = 2;; ++n) {
        const std::string suffix = "-" + std::to_string(n);
        std::string base = id;
        if (base.size() + suffix.size() > 64) base.resize(64 - suffix.size());
        const std::string candidate = base + suffix;
        if (!instrument_saved(candidate)) return candidate;
    }
}

// ---- the app's commands ----------------------------------------------------

CommandOutput Session::Impl::panel_render(const CommandContext& ctx) {
    std::shared_ptr<SessionHost> h = current_host();
    if (!h) return fail(caliper_codes::kCommandNotBound, "panel.render needs the app.");
    blueprint::Blueprint s;
    {
        std::lock_guard<std::mutex> lock(doc_mutex);
        if (!doc) return no_open_blueprint();
        s = doc->blueprint;
        if (!ctx.invocation.preview.empty()) {
            Preview* p = nullptr;
            if (Error e = use_preview(ctx.invocation.preview, "preview", &p)) return CommandOutput::fail(e);
            s = p->shadow;
        }
        s = evaluation_blueprint(std::move(s), doc->instrument_id, doc->id);
    }
    const std::string id = str_arg(ctx.invocation.args, "id");
    if (!s.find_panel(id))
        return fail(caliper_codes::kPanelNotFound,
                    std::string("The ") + (ctx.invocation.preview.empty() ? "open blueprint" : "preview") +
                        " has no panel " + id + ".",
                    "args.id");
    // A resolve error goes to the host with the data, which draws it as the
    // panel's state ("Source offline", "Missing column"), as the app shows it.
    const ChainContext chain = chain_context();
    PanelData data = resolve_panel(s, id, *store, options.resolve, &sources, &chain);
    // The panel as it draws now: its option references applied.
    for (blueprint::Panel& p : s.panels)
        if (p.id == id) p = panel_with_values(p, &chain);
    return h->render_panel(s, data, static_cast<int>(int_arg(ctx.invocation.args, "width", 800)),
                           static_cast<int>(int_arg(ctx.invocation.args, "height", 500)));
}

CommandOutput Session::Impl::run_cmd(const CommandContext& ctx) {
    return run_command(ctx, run_control.load(), model_runner.load());
}

// A start or a fork runs only when the person approved its card, from
// every origin (design/hosted-runs.md, Review Card).
CommandOutput Session::Impl::runner_cmd(const CommandContext& ctx) {
    const bool approved = !starts_run(ctx.invocation.name) || run_approved(ctx.invocation);
    std::optional<RunInterpreter> reviewed_interpreter;
    std::optional<std::string> reviewed_identity;
    if (ctx.invocation.name == "run.start" && ctx.approved_digest) {
        RunInterpreter interpreter;
        std::string identity;
        if (!decode_reviewed_run_interpreter(*ctx.approved_digest, &interpreter, &identity))
            return fail(caliper_codes::kHistoryConflict,
                        "The reviewed Python interpreter record is invalid, so the run did not start.");
        reviewed_interpreter = std::move(interpreter);
        reviewed_identity = std::move(identity);
    }
    return runner_command(ctx, model_runner.load(), workspace, approved, reviewed_interpreter, reviewed_identity);
}

CommandOutput Session::Impl::events_wait(const CommandContext& ctx) { return events_wait_command(ctx, *events); }

blueprint::Blueprint Session::Impl::open_copy() const {
    std::lock_guard<std::mutex> lock(doc_mutex);
    return doc ? doc->blueprint : blueprint::Blueprint{};
}

CommandOutput Session::Impl::piece_cmd(const CommandContext& ctx) {
    const auto& args = ctx.invocation.args;
    if (ctx.invocation.name == "piece.remove") {
        // The registry serializes undo and edits. Release the document lock before the disk scan.
        const bool retained = history_pins_piece(args.at("name").get<std::string>(), args.at("version").get<std::uint32_t>());
        return piece_command(ctx, open_copy(), workspace, PieceLibrary::builtin(), retained);
    }
    if (ctx.invocation.name != "piece.update" || !args.contains("base_version"))
        return piece_command(ctx, open_copy(), workspace);

    std::lock_guard<std::mutex> lock(doc_mutex);
    auto after = doc ? doc->blueprint : blueprint::Blueprint{};
    auto out = update_workspace_piece(args, workspace, PieceLibrary::builtin(), after, resolver());
    if (!out.error && doc && after != doc->blueprint) out.undo = change_blueprint(std::move(after), false);
    return out;
}

// piece.save writes the inline piece to the workspace and installs the
// blueprint without it, its programs pinned to the copy, as one undo step.
CommandOutput Session::Impl::piece_save(const CommandContext& ctx) {
    std::lock_guard<std::mutex> lock(doc_mutex);
    const bool dry = bool_arg(ctx.invocation.args, "dry_run", false);
    auto quiet = [dry](CommandOutput out) {
        out.no_effect = dry || out.error;
        return out;
    };
    if (!doc) return quiet(no_open_blueprint());
    PieceSave saved = save_inline_piece(workspace, doc->blueprint, ctx.invocation.args, dry);
    if (saved.error) return quiet(CommandOutput::fail(saved.error));
    if (dry || saved.after == doc->blueprint) return CommandOutput::unchanged(std::move(saved.result));
    return CommandOutput::ok(std::move(saved.result), change_blueprint(std::move(saved.after), false));
}

CommandOutput Session::Impl::resource_cmd(const CommandContext& ctx) {
    return resource_command(ctx, open_copy(), history);
}

CommandOutput Session::Impl::program_cmd(const CommandContext& ctx) {
    blueprint::Blueprint open;
    {
        std::lock_guard<std::mutex> lock(doc_mutex);
        if (doc) open = doc->blueprint;
    }
    return program_command(ctx, open, program_host.load(), draw_host.load(), workspace);
}

// The commands of design/instrument-interface.md that change or read
// session state (interactive_commands.h). They run on a copy of the open
// blueprint, without the document's lock.
CommandOutput Session::Impl::interactive_cmd(const CommandContext& ctx) {
    blueprint::Blueprint open;
    bool is_open = false;
    {
        std::lock_guard<std::mutex> lock(doc_mutex);
        if (doc) {
            open = doc->blueprint;
            is_open = true;
        }
    }
    InteractiveContext ic{open, is_open, values, history, events.get(), store.get(), &sources, options.resolve,
                          workspace};
    const std::string& n = ctx.invocation.name;
    if (n == "state.set" || n == "state.get" || n == "control.set") return state_command(ctx, ic);
    if (n == "selection.set" || n == "selection.get") return selection_command(ctx, ic);
    return cursor_command(ctx, ic);
}

// What references and kept steps read when a panel resolves.
ChainContext Session::Impl::chain_context() const {
    const CursorState c = history.cursor();
    return ChainContext{&values, &history, c.step, c.live};
}

// Resets the instruments' session state when the open blueprint differs from
// the one it was last reset for.
blueprint::Blueprint Session::Impl::evaluation_blueprint(blueprint::Blueprint bp,
                                                         const std::optional<std::string>& instrument,
                                                         std::uint64_t document_id) const {
    if (options.scope_instrument_evaluations)
        scope_evaluation_sources(bp, workspace, instrument.value_or(""), document_id);
    return bp;
}

void Session::Impl::reset_instruments() {
    blueprint::Blueprint now;
    std::uint64_t doc_id = 0;
    std::string instrument_id;
    {
        std::lock_guard<std::mutex> doc_lock(doc_mutex);
        if (doc) {
            now = evaluation_blueprint(doc->blueprint, doc->instrument_id, doc->id);
            doc_id = doc->id;
            instrument_id = doc->instrument_id.value_or("");
        }
    }
    std::lock_guard<std::mutex> lock(instrument_mutex);
    if (instrumented && *instrumented == now && instrumented_doc_id == doc_id &&
        instrumented->evaluation_owner == now.evaluation_owner) return;
    instrumented = now;
    instrumented_doc_id = doc_id;
    values.reset(now, doc_id);
    deps.rebuild(now);
    history.configure(now, instrument_id, &values);
}

void Session::Impl::retain_saved_depths() {
    std::map<std::string, std::int64_t> depths;
    // An instrument that cannot be read keeps the depth of the others; its own
    // commands report the problem.
    (void)saved_history_depths(workspace, depths, options.scope_instrument_evaluations);
    history.retain_depths(std::move(depths));
}

// The intervention commands (design/gpu-programs.md).
CommandOutput Session::Impl::interpretation_cmd(const CommandContext& ctx) {
    RunControl* const control = run_control.load();
    if (!ctx.invocation.evaluation_owner.empty() &&
        (history.run() != ctx.invocation.evaluation_run ||
         (control && control->control_session() != ctx.invocation.evaluation_attachment)))
        return fail(caliper_codes::kInterpretRefused, "The evaluation run is no longer open.");
    if (!ctx.invocation.evaluation_owner.empty() && ctx.invocation.args.contains("request_id"))
        return interpretation_command(ctx, control, nullptr);
    blueprint::Blueprint open;
    bool is_open = false;
    {
        std::lock_guard<std::mutex> lock(doc_mutex);
        if (doc) {
            open = evaluation_blueprint(doc->blueprint, doc->instrument_id, doc->id);
            is_open = true;
        }
    }
    const auto arg_values = ctx.invocation.args.find("values");
    const bool has_source = ctx.invocation.args.contains("source") ||
                            (arg_values != ctx.invocation.args.end() && arg_values->contains("source"));
    if (!ctx.invocation.evaluation_owner.empty() && has_source &&
        open.evaluation_owner != ctx.invocation.evaluation_owner)
        return fail(caliper_codes::kInterpretRefused, "The source instrument is no longer open.");
    const ChainContext chain = chain_context();
    CommandSourceContext src{is_open ? &open : nullptr, store.get(), &sources, &chain, options.resolve};
    return interpretation_command(ctx, control, &src);
}

CommandOutput Session::Impl::intervene_cmd(const CommandContext& ctx) {
    blueprint::Blueprint open;
    bool is_open = false;
    {
        std::lock_guard<std::mutex> lock(doc_mutex);
        if (doc) {
            open = doc->blueprint;
            is_open = true;
        }
    }
    const ChainContext chain = chain_context();
    CommandSourceContext src{is_open ? &open : nullptr, store.get(), &sources, &chain, options.resolve};
    return intervene_command(ctx, run_control.load(), &src);
}

// ---- the approval feed -----------------------------------------------------
// The registry tells of each approval as it goes (set_approval_observer):
// parked, approved, denied or withdrawn, with its own id, also for the
// commands that the journal does not record, such as run commands. The
// person approves and denies; a park and a withdrawal are the caller's.
void Session::Impl::approval_event(const PendingApproval& p, std::string_view state) {
    if (p.invocation.name == "run.start") {
        std::lock_guard<std::mutex> lock(review_mutex);
        if (state == "pending") {
            const std::string key = invocation_key(p.invocation);
            for (auto it = parked_run_interpreters.rbegin(); it != parked_run_interpreters.rend(); ++it) {
                if (it->first != key) continue;
                pending_run_interpreters[p.approval] = it->second;
                pending_run_interpreter_order.push_back(p.approval);
                parked_run_interpreters.erase(std::next(it).base());
                while (pending_run_interpreter_order.size() > 256) {
                    pending_run_interpreters.erase(pending_run_interpreter_order.front());
                    pending_run_interpreter_order.pop_front();
                }
                break;
            }
        } else {
            pending_run_interpreters.erase(p.approval);
        }
    }
    Event e;
    e.kind = EventKind::approval;
    const bool person = state == "approved" || state == "denied";
    e.origin = command_origin_name(person ? CommandOrigin::ui : p.invocation.origin);
    e.fields = {{"approval", p.approval}, {"command", p.invocation.name}, {"state", std::string(state)}};
    const std::string& n = p.invocation.name;
    if (n == "run.set_param" || n == "run.action") {
        const std::string target = str_arg(p.invocation.args, "name");
        if (!target.empty()) e.fields["target"] = target;
    }
    events->push(std::move(e));
}

// The instrument id of the open blueprint, for the blueprint events of the journal.
std::string Session::Impl::open_instrument_id() const {
    std::lock_guard<std::mutex> lock(doc_mutex);
    return doc && doc->instrument_id ? *doc->instrument_id : std::string();
}

// Makes the host of GPU programs run what the open blueprint holds
// (program_host.h, design/gpu-programs.md, Attachment): after each
// journaled command (an edit, an undo, a redo, an open), each host's
// reconcile() gets the open blueprint when it differs from what the hosts got
// last, or when a host was set since; with no blueprint open, an empty one.
// A journal callback off the frame thread only marks the hosts dirty. The
// frame thread reconciles them after the worker finishes.
void Session::Impl::reconcile_hosts() {
    reset_instruments();
    ProgramHost* programs = program_host.load();
    std::lock_guard<std::mutex> lock(reconcile_mutex);
    if (!programs && !reconciled) return;
    blueprint::Blueprint now;
    {
        std::lock_guard<std::mutex> doc_lock(doc_mutex);
        if (doc) now = doc->blueprint;
    }
    const bool changed = !reconciled || !(*reconciled == now);
    const bool new_hosts = programs != reconciled_program_host;
    if (!changed && !new_hosts) return;
    reconciled = now;
    reconciled_program_host = programs;
    if (programs) programs->reconcile(now);
}

void Session::Impl::reconcile_hosts_on_frame() {
    if (!hosts_dirty.exchange(false, std::memory_order_acq_rel)) return;
    reconcile_hosts();
}

void Session::Impl::bind_all() {
    bind_document_undo();
    bind_loader_undo();
    bind_instrument_undo();
    auto bind = [this](const char* name, CommandOutput (Impl::*fn)(const CommandContext&)) {
        registry->bind(name, [this, fn](const CommandContext& ctx) {
            // In a preview only the edits of the open blueprint run; any other
            // change of the workspace is refused, quietly.
            const std::string& n = ctx.invocation.name;
            if (!ctx.invocation.preview.empty() && ctx.descriptor.mutates && !is_blueprint_edit_command(n) &&
                n != "preview.commit") {
                CommandOutput out = fail(caliper_codes::kPreviewNotPreviewable,
                                         n + " changes the workspace beyond the open blueprint, so it cannot run in a "
                                             "preview; send it without the preview.",
                                         "preview");
                out.no_effect = true;
                return out;
            }
            return (this->*fn)(ctx);
        });
    };
    bind("catalog.list", &Impl::catalog_list);
    bind("catalog.describe", &Impl::catalog_describe);
    bind("catalog.sample", &Impl::catalog_sample);
    bind("data.query", &Impl::data_query);
    bind("data.import", &Impl::data_import);
    bind("loader.list", &Impl::loader_list);
    bind("loader.describe", &Impl::loader_describe);
    bind("loader.create", &Impl::loader_create);
    bind("loader.update", &Impl::loader_update);
    bind("loader.run", &Impl::loader_run);
    bind("loader.delete", &Impl::loader_delete);
    bind("blueprint.new", &Impl::blueprint_new);
    bind("blueprint.open", &Impl::blueprint_open);
    bind("blueprint.get", &Impl::blueprint_get);
    bind("blueprint.validate", &Impl::blueprint_validate);
    for (const char* name : {"blueprint.set_text", "source.add", "source.patch", "source.remove", "panel.create",
                             "panel.patch", "panel.remove", "layout.place", "layout.set", "layout.lock",
                             "control.create", "control.patch", "control.remove", "program.create", "program.patch",
                             "program.remove", "state.create", "state.patch", "state.remove", "entity.set",
                             "entity.remove", "annotation.set", "annotation.remove", "camera.save"})
        bind(name, &Impl::blueprint_edit);
    // The session state of instruments (design/instrument-interface.md).
    for (const char* name : {"state.set", "state.get", "control.set", "selection.set", "selection.get", "cursor.get",
                             "cursor.set", "cursor.step"})
        bind(name, &Impl::interactive_cmd);
    // The programs and interventions (design/gpu-programs.md).
    bind("program.status", &Impl::program_cmd);
    for (const char* name : {"piece.check", "piece.list", "piece.show", "piece.copy", "piece.update", "piece.remove"})
        bind(name, &Impl::piece_cmd);
    bind("piece.save", &Impl::piece_save);
    bind("program.read", &Impl::resource_cmd);
    for (const char* name : {"intervene.points", "intervene.set", "intervene.clear", "intervene.list"})
        bind(name, &Impl::intervene_cmd);
    for (const char* name : {"feature.dictionary", "feature.show", "feature.examples", "trace.run", "trace.status",
                             "trace.read", "patch.sweep", "trace.validate", "run.eval"})
        bind(name, &Impl::interpretation_cmd);
    // The run commands and events.wait (design/instruments.md).
    for (const char* name : {"run.state", "run.set_param", "run.action", "run.pause"}) bind(name, &Impl::run_cmd);
    for (const char* name : {"run.list", "run.start", "run.fork", "run.stop", "run.logs"})
        bind(name, &Impl::runner_cmd);
    bind("events.wait", &Impl::events_wait);
    bind("preview.begin", &Impl::preview_begin);
    bind("preview.diff", &Impl::preview_diff);
    bind("preview.commit", &Impl::preview_commit);
    bind("preview.discard", &Impl::preview_discard);
    bind("instrument.save", &Impl::instrument_save);
    bind("instrument.open", &Impl::instrument_open);
    bind("instrument.copy", &Impl::instrument_file_command);
    bind("instrument.rename", &Impl::instrument_file_command);
    bind("instrument.remove", &Impl::instrument_file_command);
    bind("instrument.list", &Impl::instrument_list);
    bind("panel.data", &Impl::panel_data);
    bind("review.status", &Impl::review_status);
    bind("approval.decide", &Impl::approval_decide);
    bind("provenance.approve", &Impl::provenance_approve);
}

// ---- Session public interface ----------------------------------------------

Session::Session() : impl_(std::make_unique<Impl>()) {}

Session::~Session() { close(); }

Session::Open Session::open(const std::string& workspace, SessionOptions options) {
    Open out;
    try {
        std::unique_ptr<Session> s(new Session());
        Impl& im = *s->impl_;
        im.options = std::move(options);
        // The person's settings that set what an agent may do: no command
        // writes, replaces or removes them (loaders/paths.h).
        protect_file(im.options.permissions_file);
        for (const std::string& f : im.options.protected_files) protect_file(f);
        std::error_code ec;
        const auto root = fs::u8path(workspace);
        fs::create_directories(root, ec);
        const auto canonical = fs::canonical(root, ec);
        if (!ec) ec = caliper_workspace::ensure_directory(canonical, "session");
        if (!ec) im.checkpoint_owner = std::make_unique<caliper_workspace::WorkspaceLock>(canonical, ec, "session", false);
        if (ec) {
            const bool busy = ec == std::errc::resource_unavailable_try_again;
            out.error = Error(busy ? caliper_codes::kSessionStateOwned : caliper_codes::kSessionIo,
                              busy ? "Another session owns the workspace checkpoint." : ec.message(), workspace);
            return out;
        }
        StoreOpen opened = LoaderStore::open(workspace, im.options.store);
        if (opened.error) {
            out.error = opened.error;
            return out;
        }
        im.store = std::move(opened.store);
        im.workspace = im.store->workspace();
        protect_file((im.ws() / caliper_workspace::kBundledFiles).u8string());
        ec = caliper_workspace::ensure_directory(im.ws(), "instruments");
        if (!ec) ec = caliper_workspace::clean_instrument_staging(im.ws());
        if (ec) {
            out.error = Error(caliper_codes::kSessionIo, "The instruments folder could not be opened: " + ec.message());
            return out;
        }
        im.provider = std::make_shared<LoaderCatalogProvider>(*im.store);
        im.catalog = std::make_unique<Catalog>();
        if (Error e = im.catalog->add_provider("loaders", im.provider, 10)) {
            out.error = e;
            return out;
        }
        // Each journaled command also reaches the event ring, before the app's
        // own hook (design/instruments.md, Event Feeds).
        im.options.journal.on_append = [ring = im.events, self = &im, app = std::move(im.options.journal.on_append)](
                                           const JournalEvent& e) {
            // The journal appends after the command's handler returned, so
            // the open blueprint is not locked here.
            note_journal_event(*ring, e, self->open_instrument_id());
            self->reset_instruments();
            // The program host may send and compile, thus only the frame
            // thread reconciles it. A worker leaves that work for the next frame.
            self->hosts_dirty.store(true, std::memory_order_release);
            if (self->registry->on_frame_thread()) self->reconcile_hosts_on_frame();
            if (app) app(e);
        };
        const std::string journal_file = (im.ws() / "journal" / "commands.jsonl").u8string();
        if (touches_protected_file(journal_file)) {
            out.error = Error(caliper_codes::kSessionProtectedFile,
                              "The command journal would be written into a protected settings file, so the workspace "
                              "was not opened.",
                              journal_file);
            return out;
        }
        CommandJournal::Open j = CommandJournal::open(journal_file, im.options.journal);
        if (j.error) {
            out.error = j.error;
            return out;
        }
        im.journal = std::move(j.journal);
        im.registry = std::make_unique<CommandRegistry>(im.options.registry);
        if (Error e = im.registry->add_all(command_table())) {
            out.error = e;
            return out;
        }
        {
            CommandDescriptor d;
            d.name = "provenance.approve";
            d.brief = "Approves a reviewed piece or program hash in a foreign blueprint.";
            d.summary = "Approves a reviewed program hash in a foreign blueprint.";
            d.mutates = true;
            d.destructive = false;
            d.agents = false;
            d.effect = CommandEffect::edit;
            d.args = json{
                {"type", "object"},
                {"additionalProperties", false},
                {"required", {"target", "sha256"}},
                {"properties",
                 {{"target",
                   {{"type", "string"},
                    {"pattern", "^program:[a-z][a-z0-9_-]{0,63}$"},
                    {"description", "The reviewed program target as program:<id>."}}},
                  {"sha256",
                   {{"type", "string"},
                    {"pattern", "^[0-9a-f]{64}$"},
                    {"description",
                     "The 64-character lowercase hexadecimal SHA-256 hash of the reviewed piece or program."}}}}}};
            d.result = json{
                {"type", "object"},
                {"additionalProperties", false},
                {"required", {"approved", "target", "sha256"}},
                {"properties",
                 {{"approved", {{"type", "boolean"}, {"description", "Whether the target hash is approved."}}},
                  {"target", {{"type", "string"}, {"description", "The approved program target."}}},
                  {"sha256", {{"type", "string"}, {"description", "The approved SHA-256 hash."}}}}}};
            d.examples = {{{"target", "program:demo"}, {"sha256", std::string(64, 'a')}}};
            if (Error e = im.registry->add(std::move(d))) {
                out.error = e;
                return out;
            }
        }
        im.registry->set_journal(im.journal.get());
        Impl* raw = &im;
        im.registry->set_approval_policy(
            [raw](const CommandDescriptor& d, const CommandInvocation& inv) { return raw->policy(d, inv); });
        im.registry->set_approval_review(
            [raw](const CommandDescriptor&, const CommandInvocation& inv) { return raw->parked_review(inv); });
        im.registry->set_approval_notes(
            [raw](const CommandDescriptor&, const CommandInvocation& inv) { return raw->note_of(inv); });
        im.registry->set_approval_observer(
            [raw](const PendingApproval& p, std::string_view state) { raw->approval_event(p, state); });
        if (!im.options.permissions_file.empty()) {
            AgentPermissionsRead read = read_agent_permissions(im.options.permissions_file);
            im.perms = std::move(read.file);
            im.saved = im.perms;
            im.stamp = im.file_stamp();
            im.perm_problems = std::move(read.problems);
        }
        for (CommandOrigin o : {CommandOrigin::ui, CommandOrigin::builder, CommandOrigin::agent, CommandOrigin::mcp,
                                CommandOrigin::api})
            im.review_on[static_cast<std::size_t>(o)].store(im.options.review.on(o));
        im.bind_all();
        const bool repaired = im.restore_state();
        im.state_writer = std::make_unique<SessionStateWriter>([raw] { raw->write_state(); },
            [raw](const std::string& message) { raw->state_problem(caliper_codes::kSessionStateWrite, message); });
        im.registry->set_history_observer([raw](bool changed) { raw->state_writer->schedule(changed); });
        if (repaired) im.state_changed();
        im.queue = std::make_unique<CommandQueue>(*im.registry, im.options.queue);
        // Each change of the saved instruments also sets the depths of the raw rings (rule G3).
        im.options.on_instruments_changed = [raw, app = std::move(im.options.on_instruments_changed)] {
            raw->retain_saved_depths();
            if (app) app();
        };
        im.retain_saved_depths();
        out.session = std::move(s);
    } catch (const std::exception& e) {
        out.error = Error(caliper_codes::kSessionOpenFailed,
                          std::string("The workspace could not be opened: ") + e.what(), workspace);
    }
    return out;
}

const std::string& Session::workspace() const { return impl_->workspace; }
CommandRegistry& Session::registry() { return *impl_->registry; }
CommandQueue& Session::queue() { return *impl_->queue; }
LoaderStore& Session::store() { return *impl_->store; }
Catalog& Session::catalog() { return *impl_->catalog; }
LoaderCatalogProvider& Session::loader_catalog() { return *impl_->provider; }

CommandResult Session::invoke(CommandInvocation invocation) {
    {
        std::lock_guard<std::mutex> lock(impl_->close_mutex);
        if (impl_->closed)
            return CommandResult::failure(invocation.id,
                                          Error(caliper_codes::kCommandShutdown, "The session is closed."));
    }
    return impl_->registry->invoke(std::move(invocation));
}

void Session::set_run_control(RunControl* control) { impl_->run_control.store(control); }
void Session::set_model_runner(ModelRunner* runner) { impl_->model_runner.store(runner); }
ModelRunner* Session::model_runner() const { return impl_->model_runner.load(); }
void Session::set_program_host(ProgramHost* host) {
    impl_->program_host.store(host);
    impl_->hosts_dirty.store(true, std::memory_order_release);
}
ProgramHost* Session::program_host() const { return impl_->program_host.load(); }
void Session::set_draw_host(DrawStatusHost* host) { impl_->draw_host.store(host); }
DrawStatusHost* Session::draw_host() const { return impl_->draw_host.load(); }
void Session::reconcile_hosts() { impl_->reconcile_hosts_on_frame(); }
RunControl* Session::run_control() const { return impl_->run_control.load(); }
EventRing& Session::events() { return *impl_->events; }
ValueStore& Session::values() { return impl_->values; }
StepHistory& Session::history() { return impl_->history; }

void Session::set_host(std::shared_ptr<SessionHost> host) {
    Impl& im = *impl_;
    {
        std::lock_guard<std::mutex> lock(im.host_mutex);
        im.host = host;
    }
    if (!host) {
        for (const auto& name : session_host_commands()) im.registry->bind(name, {});
        return;
    }
    Impl* raw = &im;
    for (const char* name : {"camera.get", "camera.set"})
        im.registry->bind(name, [raw](const CommandContext& ctx) {
            auto h = raw->current_host();
            return h ? h->camera_command(ctx.invocation.name, ctx.invocation.args)
                     : fail(caliper_codes::kCommandNotBound, ctx.invocation.name + " needs the app.");
        });
    im.registry->bind("app.info", [raw](const CommandContext&) {
        auto h = raw->current_host();
        return h ? h->app_info() : fail(caliper_codes::kCommandNotBound, "app.info needs the app.");
    });
    im.registry->bind("app.instruments", [raw](const CommandContext&) {
        auto h = raw->current_host();
        return h ? h->app_instruments() : fail(caliper_codes::kCommandNotBound, "app.instruments needs the app.");
    });
    im.registry->bind("app.launch", [raw](const CommandContext& ctx) {
        auto h = raw->current_host();
        return h ? h->app_launch(str_arg(ctx.invocation.args, "id"), ctx.invocation)
                 : fail(caliper_codes::kCommandNotBound, "app.launch needs the app.");
    });
    im.registry->bind("app.stop_instrument", [raw](const CommandContext& ctx) {
        auto h = raw->current_host();
        return h ? h->app_stop_instrument(str_arg(ctx.invocation.args, "id"))
                 : fail(caliper_codes::kCommandNotBound, "The command needs the app.");
    });
    im.registry->bind("capture.frame", [raw](const CommandContext&) {
        auto h = raw->current_host();
        return h ? h->capture_frame() : fail(caliper_codes::kCommandNotBound, "capture.frame needs the app.");
    });
    im.registry->bind("panel.render", [raw](const CommandContext& ctx) { return raw->panel_render(ctx); });
    im.registry->bind("blueprint.check", [raw](const CommandContext& ctx) { return raw->blueprint_check(ctx); });
}

std::optional<OpenBlueprint> Session::open_blueprint() const {
    std::lock_guard<std::mutex> lock(impl_->doc_mutex);
    if (!impl_->doc) return std::nullopt;
    const Document& d = *impl_->doc;
    return OpenBlueprint{impl_->evaluation_blueprint(d.blueprint, d.instrument_id, d.id),
                         d.instrument_id, d.path, d.dirty(), blueprint::to_toml(d.blueprint)};
}

bool Session::open_blueprint_staged() const {
    std::lock_guard<std::mutex> lock(impl_->doc_mutex);
    return impl_->doc && impl_->doc->staged;
}

std::optional<OpenBlueprint> Session::displayed_open_blueprint() const {
    std::lock_guard<std::mutex> lock(impl_->doc_mutex);
    if (!impl_->doc) return std::nullopt;
    const Document& d = *impl_->doc;
    if (!d.staged) {
        return OpenBlueprint{impl_->evaluation_blueprint(d.blueprint, d.instrument_id, d.id),
                             d.instrument_id, d.path, d.dirty(), blueprint::to_toml(d.blueprint)};
    }
    if (!d.displayed_blueprint) return std::nullopt;
    const std::string text = blueprint::to_toml(*d.displayed_blueprint);
    const bool dirty = !d.displayed_path || text != d.displayed_saved_text;
    return OpenBlueprint{impl_->evaluation_blueprint(*d.displayed_blueprint, d.displayed_instrument_id, d.id),
                         d.displayed_instrument_id, d.displayed_path, dirty, text};
}

blueprint::SourceResolver Session::source_resolver() const { return impl_->resolver(); }

PanelData Session::resolve(std::string_view panel_id, std::string_view preview) const {
    std::shared_ptr<const Document> document;
    std::shared_ptr<const Preview> view;
    PanelData out;
    out.panel = std::string(panel_id);
    if (!preview.empty()) {
        out.error = impl_->read_preview(preview, view, document);
        if (out.error) return out;
    } else {
        std::lock_guard<std::mutex> lock(impl_->doc_mutex);
        document = impl_->doc;
        if (!document) {
            out.error = Error(caliper_codes::kBlueprintNoOpenBlueprint, "No blueprint is open.");
            return out;
        }
    }
    const auto s = impl_->evaluation_blueprint(view ? view->shadow : document->blueprint,
                                                document->instrument_id, document->id);
    const ChainContext chain = impl_->chain_context();
    return resolve_panel(s, panel_id, *impl_->store, impl_->options.resolve, &impl_->sources, &chain);
}

PanelData Session::resolve_displayed(std::string_view panel_id) const {
    blueprint::Blueprint s;
    {
        std::lock_guard<std::mutex> lock(impl_->doc_mutex);
        PanelData out;
        out.panel = std::string(panel_id);
        if (!impl_->doc) {
            out.error = Error(caliper_codes::kBlueprintNoOpenBlueprint, "No blueprint is open.");
            return out;
        }
        const Document& d = *impl_->doc;
        if (d.staged) {
            if (!d.displayed_blueprint) {
                out.error = Error(caliper_codes::kBlueprintNoOpenBlueprint, "No blueprint is open.");
                return out;
            }
            s = impl_->evaluation_blueprint(*d.displayed_blueprint, d.displayed_instrument_id, d.id);
        } else {
            s = impl_->evaluation_blueprint(d.blueprint, d.instrument_id, d.id);
        }
    }
    const ChainContext chain = impl_->chain_context();
    return resolve_panel(s, panel_id, *impl_->store, impl_->options.resolve, &impl_->sources, &chain);
}

Error Session::Impl::read_preview(std::string_view id, std::shared_ptr<const Preview>& view,
                                  std::shared_ptr<const Document>& document) {
    Error error;
    {
        std::lock_guard<std::mutex> lock(doc_mutex);
        document = doc;
        if (!doc) return Error(caliper_codes::kBlueprintNoOpenBlueprint, "No blueprint is open.");
        Preview* p = nullptr;
        error = use_preview(std::string(id), "preview", &p);
        if (!error) view = previews.at(p->id);
    }
    return error;
}

PreviewState Session::preview(std::string_view id) const {
    PreviewState out;
    out.id = std::string(id);
    std::shared_ptr<const Preview> p;
    std::shared_ptr<const Document> document;
    out.error = impl_->read_preview(id, p, document);
    if (out.error) return out;
    const Document& d = *document;
    const std::string text = blueprint::to_toml(p->shadow);
    out.blueprint = OpenBlueprint{p->shadow, d.instrument_id, d.path, d.saved_file_changed || !d.path || text != d.saved_text, text};
    out.edits = p->stack.size();
    out.panel = p->panel;
    out.source = p->source;
    return out;
}

DataSources& Session::data_sources() { return impl_->sources; }

void Session::close() {
    {
        std::lock_guard<std::mutex> lock(impl_->close_mutex);
        if (impl_->closed) return;
        impl_->closed = true;
    }
    if (impl_->queue) impl_->queue->shutdown();
    if (impl_->registry) impl_->registry->stop_commands();
    if (impl_->state_writer) impl_->state_writer->close();
    impl_->events->close();  // wakes a caller held in wait_for_events()
    if (impl_->registry) impl_->registry->set_journal(nullptr);
    if (impl_->journal) impl_->journal->close();
    impl_->checkpoint_owner.reset();
}

BlueprintReplay replay_blueprint_journal(const std::string& workspace) {
    BlueprintReplay out;
    try {
        std::error_code ec;
        const fs::path canonical = fs::canonical(fs::u8path(workspace), ec);
        if (ec) {
            out.error = Error(caliper_codes::kSessionIo, "The workspace folder does not exist.", workspace);
            return out;
        }
        const JournalRead read = read_journal((canonical / "journal" / "commands.jsonl").u8string());
        out.problems = read.problems;
        if (read.error) {
            out.error = read.error;
            return out;
        }
        // A session-less Impl serves the file reading of blueprint.open and instrument.open.
        Session::Impl im;
        im.workspace = canonical.u8string();
        const blueprint::SourceResolver none;
        std::optional<blueprint::Blueprint> current;
        auto apply = [&](const JournalEvent& e) -> Error {
            const json& args = e.args;
            if (e.name == "blueprint.new") {
                current = new_blueprint_from_args(args);
                return {};
            }
            if (e.name == "blueprint.open" || e.name == "instrument.open") {
                LoadedBlueprint loaded = e.name == "blueprint.open" ? im.load_blueprint_file(str_arg(args, "path"), none)
                                                          : im.load_instrument(str_arg(args, "id"), none);
                if (loaded.error) return loaded.error;
                current = std::move(loaded.blueprint);
                return {};
            }
            if (e.name == "provenance.approve") {
                if (!current)
                    return Error(caliper_codes::kJournalApplyFailed, e.name + " ran with no open blueprint.");
                if (current->provenance.foreign) {
                    const std::string target = str_arg(args, "target");
                    const std::string sha256 = str_arg(args, "sha256");
                    bool updated = false;
                    for (blueprint::ReviewedSource& rp : current->provenance.reviewed) {
                        if (rp.target == target) {
                            rp.sha256 = sha256;
                            updated = true;
                            break;
                        }
                    }
                    if (!updated && current->provenance.reviewed.size() < blueprint::program_limits::kPrograms)
                        current->provenance.reviewed.push_back(blueprint::ReviewedSource{target, sha256});
                }
                return {};
            }
            if (!is_blueprint_edit_command(e.name) || bool_arg(args, "dry_run", false)) return {};
            if (!current)
                return Error(caliper_codes::kJournalApplyFailed, e.name + " ran with no open blueprint.");
            BlueprintEdit edit = apply_blueprint_edit(*current, e.name, args, none);
            if (edit.error) return edit.error;
            current = std::move(edit.blueprint);
            return {};
        };
        JournalReplay r = replay_journal(read.events, apply);
        out.applied = std::move(r.applied);
        out.error = r.error;
        out.blueprint = std::move(current);
    } catch (const std::exception& e) {
        out.error = Error(caliper_codes::kJournalApplyFailed, e.what());
    }
    return out;
}

}  // namespace caliper_builder
