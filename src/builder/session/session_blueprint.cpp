// session_blueprint.cpp: open-blueprint, instrument save/list/open, and panel.data command
// handlers of Session::Impl (session_internal.h).
#include "caliper_codes.gen.h"
#include "session_internal.h"

#include <caliper_builder/blueprint/control.h>
#include <caliper_builder/blueprint/state.h>
#include <caliper_builder/session/run_control.h>

#include <algorithm>
#include <cmath>
#include <functional>

namespace caliper_builder {

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using namespace session_detail;
using namespace session_internal;

std::string normalize_sha256_hex(const std::string& sha256) {
    constexpr std::string_view kPrefix = "sha256:";
    if (sha256.size() >= kPrefix.size() && sha256.compare(0, kPrefix.size(), kPrefix) == 0)
        return sha256.substr(kPrefix.size());
    return sha256;
}

constexpr std::size_t kViewerCursorStepsMax = 4096;

json viewer_cursor_info(const StepHistory* history) {
    if (!history) {
        const CursorState cur;
        return {{"step", cur.step},
                {"first", cur.first},
                {"latest", cur.latest},
                {"live", cur.live},
                {"playing", cur.playing},
                {"speed", cur.speed},
                {"has_history", false},
                {"steps", json::array()}};
    }
    const CursorState cur = history->cursor();
    const std::vector<std::int64_t> kept = history->kept_steps();
    json steps = json::array();
    const std::size_t start = kept.size() > kViewerCursorStepsMax ? (kept.size() - kViewerCursorStepsMax) : 0;
    for (std::size_t i = start; i < kept.size(); ++i) steps.push_back(kept[i]);
    return {{"step", cur.live ? cur.latest : cur.step},
            {"first", cur.first},
            {"latest", cur.latest},
            {"live", cur.live},
            {"playing", cur.playing},
            {"speed", cur.speed},
            {"has_history", !kept.empty()},
            {"steps", std::move(steps)}};
}

json pair_field_or_value(const json& v, const std::optional<std::string>& field) {
    if (!field) return v;
    if (!v.is_array() || v.size() != 2) return nullptr;
    if (*field == "lo") return v[0];
    if (*field == "hi") return v[1];
    return nullptr;
}

json resolve_bound_text_fields(const blueprint::Blueprint& s, const blueprint::BoundText& bt, const ViewerInputs& in,
                               RunControl* run) {
    json fields = json::object();
    std::optional<RunState> run_state;
    for (const auto& [field_name, field_spec] : bt.fields) {
        if (const auto* ref = std::get_if<blueprint::Reference>(&field_spec)) {
            json v = nullptr;
            if (ref->kind == blueprint::Reference::Kind::control) {
                const blueprint::Control* control = s.find_control(ref->target);
                const auto target = control ? blueprint::parse_control_target(control->bind) : std::nullopt;
                if (target && target->kind == blueprint::ControlTarget::Kind::param) {
                    v = ref->fallback;
                    if (run && !ref->field) {
                        if (!run_state) run_state = run->state();
                        if (run_state->attached) {
                            for (const auto& param : run_state->params) {
                                if (param.name == target->name) {
                                    v = param.pending.is_null() ? param.value : param.pending;
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    v = in.values ? in.values->value(*ref) : json();
                    if (v.is_null()) v = ref->fallback;
                }
            } else if (ref->kind == blueprint::Reference::Kind::state) {
                if (ref->target == blueprint::kCursorState && in.history) {
                    const CursorState cur = in.history->cursor();
                    const std::string f = ref->field.value_or("step");
                    if (f == "first") v = cur.first;
                    else if (f == "latest") v = cur.latest;
                    else if (f == "step") v = cur.step;
                } else {
                    v = in.values ? in.values->value(*ref) : json();
                }
                if (v.is_null()) {
                    if (const blueprint::StateVar* sv = s.find_state(ref->target))
                        v = pair_field_or_value(blueprint::state_initial_value(*sv), ref->field);
                }
                if (v.is_null()) v = ref->fallback;
            } else {
                v = in.values ? in.values->value(*ref) : json();
                if (v.is_null()) v = ref->fallback;
            }
            fields[field_name] = std::move(v);
        } else {
            const std::string& source = std::get<std::string>(field_spec);
            json v = nullptr;
            if (in.history) {
                const CursorState cursor = in.history->cursor();
                if (auto kept = in.history->at(source, cursor.step)) {
                    const TensorData& t = kept->second;
                    if (t.valid()) {
                        if (t.numel() == 1) {
                            const double x = t.element(0);
                            v = std::isfinite(x) ? json(x) : json(std::isnan(x) ? "NaN" : (x > 0 ? "inf" : "-inf"));
                        } else {
                            json shape = json::array();
                            for (std::int64_t d : t.shape()) shape.push_back(d);
                            v = json{{"shape", std::move(shape)}};
                        }
                    }
                }
            }
            fields[field_name] = std::move(v);
        }
    }
    return fields;
}

}  // namespace

// ---- the open blueprint ---------------------------------------------------------

CommandOutput Session::Impl::no_open_blueprint() {
    return fail(caliper_codes::kBlueprintNoOpenBlueprint,
                "No blueprint is open; blueprint.new starts one and instrument.open opens a saved one.");
}

CommandOutput Session::Impl::blueprint_new(const CommandContext& ctx) {
    std::lock_guard<std::mutex> lock(doc_mutex);
    Document next;
    next.id = next_doc++;
    next.blueprint = new_blueprint_from_args(ctx.invocation.args);
    blueprint::ValidationReport report = blueprint::validate(next.blueprint, resolver());
    if (Error e = first_blueprint_error(report.diagnostics)) {
        if (e.code == caliper_codes::kBlueprintBadId) e.code = caliper_codes::kBlueprintInvalidId;
        return CommandOutput::fail(e);
    }
    const std::string text = blueprint::to_toml(next.blueprint);
    return CommandOutput::ok({{"text", text}}, replace_document(std::move(next)));
}

CommandOutput Session::Impl::open_loaded(LoadedBlueprint loaded, json result) {
    Document next;
    next.id = next_doc++;
    next.saved_text = blueprint::to_toml(loaded.blueprint);
    next.blueprint = std::move(loaded.blueprint);
    next.instrument_id = std::move(loaded.instrument_id);
    next.path = loaded.path;
    result["warnings"] = warnings_json(loaded.diagnostics);
    return CommandOutput::ok(std::move(result), replace_document(std::move(next)));
}

CommandOutput Session::Impl::blueprint_open(const CommandContext& ctx) {
    std::lock_guard<std::mutex> lock(doc_mutex);
    LoadedBlueprint loaded = load_blueprint_file(str_arg(ctx.invocation.args, "path"), resolver());
    if (loaded.error) return CommandOutput::fail(loaded.error);
    json result{{"path", loaded.path}};
    return open_loaded(std::move(loaded), std::move(result));
}

CommandOutput Session::Impl::instrument_open(const CommandContext& ctx) {
    std::lock_guard<std::mutex> lock(doc_mutex);
    const std::string id = str_arg(ctx.invocation.args, "id");
    LoadedBlueprint loaded = load_instrument(id, resolver());
    if (loaded.error) return CommandOutput::fail(loaded.error);
    const std::string fallback = loaded.manifest_name.empty() ? id : loaded.manifest_name;
    json result{{"id", id}, {"title", loaded.blueprint.instrument.title.value_or(fallback)}};
    return open_loaded(std::move(loaded), std::move(result));
}

// The blueprint that the read-only commands of the browser's blueprint page read: a
// saved instrument's, read from its files without opening it, or else the
// open blueprint or the preview the invocation names.
Error Session::Impl::view_blueprint(const std::string& instrument, const std::string& preview, blueprint::Blueprint* out) {
    if (!instrument.empty()) {
        LoadedBlueprint loaded = load_instrument(instrument, {});
        if (loaded.error) return Error(loaded.error.code, loaded.error.message, "args.instrument");
        *out = std::move(loaded.blueprint);
        return {};
    }
    std::lock_guard<std::mutex> lock(doc_mutex);
    if (!doc) return no_open_blueprint().error;
    *out = doc->blueprint;
    Preview* p = nullptr;
    if (!preview.empty()) {
        if (Error e = use_preview(preview, "preview", &p)) return e;
        *out = p->shadow;
    }
    return {};
}

CommandOutput Session::Impl::blueprint_get(const CommandContext& ctx) {
    const std::string instrument = str_arg(ctx.invocation.args, "instrument");
    if (!instrument.empty()) {
        LoadedBlueprint loaded = load_instrument(instrument, {});
        if (loaded.error) return fail(loaded.error.code, loaded.error.message, "args.instrument");
        // Whether the app has this instrument open: only then do its live sources, the session's
        // values and the kept steps reach panel.data (the browser's viewer says so when not).
        bool shown = false;
        {
            std::lock_guard<std::mutex> lock(doc_mutex);
            shown = doc && doc->instrument_id == instrument;
        }
        json out = {{"open", true},
                    {"id", instrument},
                    {"path", loaded.path},
                    {"dirty", false},
                    {"open_in_app", shown},
                    {"text", blueprint::to_toml(loaded.blueprint)},
                    {"json", blueprint::to_json(loaded.blueprint)}};
        if (shown) {
            if (RunControl* rc = run_control.load()) {
                const json prog = rc->progress_state();
                if (prog.is_object()) out["progress"] = prog;
            }
        }
        return CommandOutput::ok(std::move(out));
    }
    std::lock_guard<std::mutex> lock(doc_mutex);
    // No blueprint open: a first look, answered as a read, not as a failure
    // (a preview needs an open blueprint, so naming one still fails).
    if (!doc && ctx.invocation.preview.empty()) return CommandOutput::ok({{"open", false}});
    if (!doc) return no_open_blueprint();
    const blueprint::Blueprint* s = &doc->blueprint;
    if (!ctx.invocation.preview.empty()) {
        Preview* p = nullptr;
        if (Error e = use_preview(ctx.invocation.preview, "preview", &p)) return CommandOutput::fail(e);
        s = &p->shadow;
    }
    const std::string text = blueprint::to_toml(*s);
    return CommandOutput::ok({{"open", true},
                              {"id", doc->instrument_id ? json(*doc->instrument_id) : json(nullptr)},
                              {"path", doc->path ? json(*doc->path) : json(nullptr)},
                              {"dirty", !doc->path || text != doc->saved_text},
                              {"text", text},
                              {"json", blueprint::to_json(*s)}});
}

CommandOutput Session::Impl::blueprint_validate(const CommandContext& ctx) {
    std::vector<blueprint::Diagnostic> diagnostics;
    // The programs of one panel share its camera: the draw host refuses the later program
    // of a conflict when it runs, and the check here tells an agent before it applies.
    auto cameras = [&](const blueprint::Blueprint& s) {
        for (blueprint::Diagnostic& d : check_panel_cameras(PieceLibrary::builtin(), workspace, s))
            diagnostics.push_back(std::move(d));
        for (blueprint::Diagnostic& d : lint_blueprint_ui(PieceLibrary::builtin(), workspace, s))
            diagnostics.push_back(std::move(d));
    };
    if (ctx.invocation.args.contains("text")) {
        BlueprintTextCheck checked = check_blueprint_text(str_arg(ctx.invocation.args, "text"), resolver());
        diagnostics = std::move(checked.diagnostics);
        cameras(checked.blueprint);  // an empty blueprint when the text does not parse
    } else {
        std::lock_guard<std::mutex> lock(doc_mutex);
        if (!doc) return no_open_blueprint();
        const blueprint::Blueprint* s = &doc->blueprint;
        if (!ctx.invocation.preview.empty()) {
            Preview* p = nullptr;
            if (Error e = use_preview(ctx.invocation.preview, "preview", &p)) return CommandOutput::fail(e);
            s = &p->shadow;
        }
        diagnostics = blueprint::validate(*s, resolver()).diagnostics;
        cameras(*s);
    }
    json errors = json::array();
    for (const auto& d : diagnostics)
        if (d.is_error()) errors.push_back(diagnostic_json(d));
    const bool valid = errors.empty();
    return CommandOutput::ok({{"valid", valid}, {"errors", std::move(errors)}, {"warnings", warnings_json(diagnostics)}});
}

// apply_blueprint_edit(), and for program.create and program.patch of an
// instance of a piece the resolution of its pin against the library, the
// workspace and the blueprint's inline pieces (piece_commands.h): the missing
// or changed piece refuses the edit, a pin without a hash takes the
// piece's, and `args` gets that hash so that the journal replays it.
BlueprintEdit Session::Impl::edit_blueprint(const blueprint::Blueprint& s, const std::string& name, json& args) {
    const blueprint::SourceResolver res = resolver();
    BlueprintEdit e = apply_blueprint_edit(s, name, args, res);
    if (e.error || (name != "program.create" && name != "program.patch")) return e;
    const std::string id = str_arg(args, "id");
    if (Error err = complete_instance(PieceLibrary::builtin(), workspace, e.blueprint, id, res, &args)) {
        BlueprintEdit refused;
        refused.error = std::move(err);
        return refused;
    }
    return e;
}

// A dry run, whether it succeeds or fails, and an edit that leaves the
// blueprint as it was report no effect, so the registry treats them as reads:
// the redo stack stays, no undo step is filed and the journal is not
// written.
CommandOutput Session::Impl::blueprint_edit(const CommandContext& ctx) {
    // camera.save saves the app's current orbit (interactive_commands.h):
    // the session asks the app for it before the edit, without the lock.
    json camera_args;
    if (ctx.invocation.name == "camera.save" && !ctx.invocation.args.contains("orbit")) {
        std::shared_ptr<SessionHost> h = current_host();
        if (!h) return fail(caliper_codes::kCommandNotBound, "camera.save needs the app.");
        CommandOutput got = h->camera_command("camera.get", {{"panel", str_arg(ctx.invocation.args, "panel")}});
        if (got.error) return got;
        camera_args = ctx.invocation.args;
        camera_args["orbit"] = got.result.value("orbit", json());
    }
    std::lock_guard<std::mutex> lock(doc_mutex);
    json args = camera_args.is_null() ? ctx.invocation.args : camera_args;
    const bool dry = bool_arg(args, "dry_run", false);
    if (!ctx.invocation.preview.empty()) return preview_edit(ctx, dry);
    auto refused = [dry](CommandOutput out) {
        out.no_effect = dry;
        return out;
    };
    if (!doc) return refused(no_open_blueprint());
    // An edit the person reviewed runs only as it was shown.
    const std::optional<Reviewed> shown = dry ? std::nullopt : take_reviewed(ctx.invocation);
    if (shown && doc->id != shown->doc)
        return fail(caliper_codes::kHistoryConflict,
                    "Another blueprint was opened after the person was shown this change, so it was not applied; read "
                    "the open blueprint and send the edit again.");
    BlueprintEdit e = edit_blueprint(doc->blueprint, ctx.invocation.name, args);
    if (e.error && shown)
        return fail(caliper_codes::kHistoryConflict,
                    "The open blueprint changed after the person was shown this change, and it no longer applies: " +
                        e.error.message + " (" + e.error.code + ")",
                    e.error.where);
    if (e.error) return refused(CommandOutput::fail(e.error));
    const std::string before_text = blueprint::to_toml(doc->blueprint);
    const std::string after_text = blueprint::to_toml(e.blueprint);
    if (shown && change_lines(before_text, after_text) != shown->change)
        return fail(caliper_codes::kHistoryConflict,
                    "The open blueprint changed after the person was shown this change, and the change it would make "
                    "now differs from the one they approved, so it was not applied; read the open blueprint and send "
                    "the edit again.");
    const std::string label = blueprint_label();
    json result = std::move(e.result);
    result["warnings"] = warnings_json(e.warnings);
    result["diff"] = unified_line_diff(before_text, after_text, "a/" + label, "b/" + label);
    result["applied"] = !dry;
    if (dry || e.blueprint == doc->blueprint) return CommandOutput::unchanged(std::move(result));
    const std::size_t bytes = 2 * (before_text.size() + after_text.size()) + 512;
    CommandOutput out =
        CommandOutput::ok(std::move(result), change_blueprint(std::move(e.blueprint), !ctx.invocation.merge_key.empty(), bytes));
    // camera.save journals the orbit it saved, so that a replay of the
    // journal and a redo need no app; a program edit journals the hash
    // of the piece it pinned.
    out.recorded_args = camera_args;
    if (args != ctx.invocation.args) out.recorded_args = args;
    return out;
}

CommandOutput Session::Impl::provenance_approve(const CommandContext& ctx) {
    if (ctx.invocation.origin != CommandOrigin::ui)
        return fail(caliper_codes::kCommandNotAllowed, "Only the person in Caliper App may approve a foreign piece.");
    const std::string target = str_arg(ctx.invocation.args, "target");
    const std::string sha256 = str_arg(ctx.invocation.args, "sha256");
    std::lock_guard<std::mutex> lock(doc_mutex);
    if (!doc) return no_open_blueprint();
    if (!doc->blueprint.provenance.foreign)
        return CommandOutput::unchanged({{"approved", true}, {"target", target}, {"sha256", sha256}});
    const bool found_program =
        std::any_of(doc->blueprint.programs.begin(), doc->blueprint.programs.end(),
                    [&](const blueprint::Program& p) { return blueprint::program_target(p) == target; });
    if (!found_program)
        return fail(caliper_codes::kProgramNotFound, "The open blueprint has no program for " + target + ".",
                    "args.target");
    blueprint::Blueprint after = doc->blueprint;
    for (const blueprint::ReviewedSource& rp : after.provenance.reviewed)
        if (rp.target == target && rp.sha256 == sha256)
            return CommandOutput::unchanged({{"approved", true}, {"target", target}, {"sha256", sha256}});
    bool updated = false;
    for (blueprint::ReviewedSource& rp : after.provenance.reviewed) {
        if (rp.target == target) {
            rp.sha256 = sha256;
            updated = true;
            break;
        }
    }
    if (!updated) {
        if (after.provenance.reviewed.size() >= blueprint::program_limits::kPrograms)
            return fail(caliper_codes::kBlueprintTooMany,
                        "provenance.reviewed lists " + std::to_string(after.provenance.reviewed.size()) +
                            " sources; the limit is " + std::to_string(blueprint::program_limits::kPrograms) + ".",
                        "provenance.reviewed");
        after.provenance.reviewed.push_back(blueprint::ReviewedSource{target, sha256});
    }
    const blueprint::ValidationReport report = blueprint::validate(after, resolver());
    if (Error e = first_blueprint_error(report.diagnostics)) return CommandOutput::fail(e);
    const std::size_t bytes = 2 * blueprint::to_toml(after).size() + 256;
    return CommandOutput::ok({{"approved", true}, {"target", target}, {"sha256", sha256}},
                             change_blueprint(std::move(after), false, bytes));
}

Error Session::approve_foreign_piece(const std::string& target, const std::string& sha256) {
    CommandInvocation inv;
    inv.name = "provenance.approve";
    inv.args = {{"target", target}, {"sha256", normalize_sha256_hex(sha256)}};
    inv.origin = CommandOrigin::ui;
    const CommandResult r = invoke(std::move(inv));
    return r.ok ? Error{} : r.error;
}

std::future<CommandResult> Session::submit_approve_foreign_piece(const std::string& target, const std::string& sha256) {
    CommandInvocation inv;
    inv.name = "provenance.approve";
    inv.args = {{"target", target}, {"sha256", normalize_sha256_hex(sha256)}};
    inv.origin = CommandOrigin::ui;
    return impl_->queue->submit(std::move(inv), SubmitOptions{false});
}

// ---- instruments and panel data --------------------------------------------

CommandOutput Session::Impl::instrument_save(const CommandContext& ctx) {
    std::lock_guard<std::mutex> lock(doc_mutex);
    if (!doc) return no_open_blueprint();
    const json& a = ctx.invocation.args;
    const std::string id = str_arg(a, "id", default_save_id(*doc));
    const bool overwrite = bool_arg(a, "overwrite", false);
    if (Error e = first_blueprint_error(blueprint::validate(doc->blueprint, resolver()).diagnostics)) return CommandOutput::fail(e);
    if (!valid_id(id))
        return fail(caliper_codes::kBlueprintInvalidId, "An instrument id matches [a-z][a-z0-9_-]{0,63}.", "args.id");

    const fs::path folder = ws() / "instruments" / fs::u8path(id);
    const fs::path manifest = folder / fs::u8path(id + ".caliper.toml");
    const fs::path blueprint_file = folder / fs::u8path(id + ".blueprint.toml");
    const bool exists = instrument_saved(id);
    if (exists && !overwrite)
        return fail(caliper_codes::kInstrumentExists,
                    "An instrument " + id + " is saved already; set overwrite to replace it.", "args.id");
    // The manifest id is the one the caller names (the schema holds it to the
    // manifest's grammar). Without one, an overwrite keeps the saved manifest's
    // id and version, and a new instrument is local.<id>.
    const bool named = a.contains("manifest_id");
    std::string manifest_id = str_arg(a, "manifest_id");
    std::string version = "0.1.0";
    if (exists) {
        ManifestInfo old = read_manifest(manifest.u8string());
        if (!old.error && !old.version.empty()) version = old.version;
        if (!named && !old.error) manifest_id = old.id;
    }
    if (manifest_id.empty()) manifest_id = manifest_id_for(id);
    std::error_code ec;
    for (fs::directory_iterator it(ws() / "instruments", ec), end; !ec && it != end; it.increment(ec)) {
        const std::string other = it->path().filename().u8string();
        if (other == id || !valid_id(other)) continue;
        const fs::path m = it->path() / fs::u8path(other + ".caliper.toml");
        std::error_code mec;
        if (!fs::is_regular_file(m, mec)) continue;
        if (read_manifest(m.u8string()).id == manifest_id)
            return fail(caliper_codes::kInstrumentExists,
                        "The instrument " + other + " already has the manifest id " + manifest_id + "; choose another " +
                            (named ? "manifest id." : "id."),
                        named ? "args.manifest_id" : "args.id");
    }
    const std::string text = blueprint::to_toml(doc->blueprint);
    std::optional<std::string> summary;
    if (doc->blueprint.instrument.description &&
        doc->blueprint.instrument.description->find_first_of("\r\n") == std::string::npos &&
        command_code_points(*doc->blueprint.instrument.description) <= 200)
        summary = *doc->blueprint.instrument.description;
    const std::string name = doc->blueprint.instrument.title.value_or(id);
    if (Error e = write_file_atomic(blueprint_file.u8string(), text))
        return fail(caliper_codes::kInstrumentWriteFailed, "The blueprint file could not be written: " + e.message,
                    rel(blueprint_file));
    if (Error e = write_file_atomic(manifest.u8string(),
                                    manifest_text(manifest_id, name, version, summary, id + ".blueprint.toml")))
        return fail(caliper_codes::kInstrumentWriteFailed, "The manifest could not be written: " + e.message,
                    rel(manifest));
    // Saving an unsaved blueprint, or saving under the open instrument's own id,
    // makes these files the open blueprint's home; saving an already-saved
    // instrument under another id writes a copy and leaves the open home intact.
    if (!doc->instrument_id || id == *doc->instrument_id) {
        doc->instrument_id = id;
        doc->path = rel(blueprint_file);
        doc->saved_text = text;
    }
    return CommandOutput::ok({{"id", id}, {"manifest", rel(manifest)}, {"blueprint", rel(blueprint_file)}});
}

CommandOutput Session::Impl::instrument_list(const CommandContext&) {
    std::vector<json> found;
    std::error_code ec;
    std::size_t seen = 0;
    for (fs::directory_iterator it(ws() / "instruments", ec), end; !ec && it != end; it.increment(ec)) {
        if (++seen > kMaxInstrumentFolders) break;
        const std::string id = it->path().filename().u8string();
        std::error_code dec;
        if (!valid_id(id) || !it->is_directory(dec)) continue;
        const fs::path manifest = it->path() / fs::u8path(id + ".caliper.toml");
        if (!fs::is_regular_file(manifest, dec)) continue;
        ManifestInfo m = read_manifest(manifest.u8string());
        if (m.error || m.kind != "blueprint" || !plain_file_name(m.blueprint)) continue;
        auto updated = file_mtime_utc((it->path() / fs::u8path(m.blueprint)).u8string());
        if (!updated) updated = file_mtime_utc(manifest.u8string());
        found.push_back({{"id", id},
                         {"title", m.name.empty() ? id : m.name},
                         {"path", rel(it->path())},
                         {"updated_at", updated ? json(*updated) : json(nullptr)}});
    }
    std::sort(found.begin(), found.end(), [](const json& x, const json& y) { return x["id"] < y["id"]; });
    return CommandOutput::ok({{"instruments", json(found)}});
}

// One panel's data for the browser's blueprint page (panel_data.h); with
// `known` equal to the version, nothing is resolved.
CommandOutput Session::Impl::panel_data(const CommandContext& ctx) {
    const json& args = ctx.invocation.args;
    blueprint::Blueprint s;
    if (Error e = view_blueprint(str_arg(args, "instrument"), ctx.invocation.preview, &s)) return CommandOutput::fail(e);
    const std::string id = str_arg(args, "panel");
    // The session's values and kept steps belong to its open blueprint: a page
    // of that instrument reads them, a page of another saved instrument does not.
    ViewerInputs in;
    in.library = &PieceLibrary::builtin();
    in.workspace = workspace;
    {
        std::lock_guard<std::mutex> lock(doc_mutex);
        const std::string instrument = str_arg(args, "instrument");
        if (doc && (instrument.empty() || doc->instrument_id == instrument)) {
            in.values = &values;
            in.history = &history;
        }
    }
    const std::uint64_t revision = catalog->revision();
    if (!s.find_panel(id)) {
        // A control of the layout: its state, which the page shows.
        const blueprint::Control* c = s.find_control(id);
        if (!c)
            return fail(caliper_codes::kPanelNotFound,
                        "The blueprint has no panel " + id + "; blueprint.get lists them.", "args.panel");
        json r = control_data_result(s, *c, in, run_control.load(), "");
        const std::string version =
            panel_data_version(s, id, revision, std::hash<std::string>{}(r["data"].dump()));
        if (str_arg(args, "known") == version) return CommandOutput::ok(panel_data_unchanged(s, id, version));
        r["version"] = version;
        return CommandOutput::ok(std::move(r));
    }
    // The cursor goes into the version, so that a move of a held cursor
    // gives new data; for a scene panel, so do its programs and their
    // newest resources; for a ui panel, so do its UI piece, states and step.
    const ChainContext chain = chain_context();
    std::uint64_t generation = panel_generation(s, id, sources, &chain);
    const blueprint::Panel* panel = s.find_panel(id);
    json programs;
    json ui_piece;
    json ui_states;
    json ui_step;
    json cursor_info;
    json text_fields;
    bool is_ui = false;
    bool is_bound_text = false;
    std::string digest;
    if (panel->primitive == blueprint::Primitive::scene) {
        programs = viewer_programs(s, id, in, &digest);
        cursor_info = viewer_cursor_info(in.history);
        generation ^= std::hash<std::string>{}(digest + "\n" + cursor_info.dump());
    } else if (panel->primitive == blueprint::Primitive::ui) {
        is_ui = true;
        ui_piece = viewer_ui_piece(s, id, in, &digest);
        bool has_draw_program = false;
        for (const blueprint::Program& p : s.programs) {
            if (!p.piece || p.panel.value_or("") != id) continue;
            const FoundPiece probe =
                find_piece(*in.library, in.workspace, s, p.piece->from, p.piece->name, p.piece->version);
            if (!probe.error && probe.piece.draw) {
                has_draw_program = true;
                break;
            }
        }
        std::string programs_digest;
        if (has_draw_program) {
            programs = viewer_programs(s, id, in, &programs_digest);
        }
        ui_states = json::object();
        for (const blueprint::StateVar& sv : s.states) {
            blueprint::Reference ref;
            ref.kind = blueprint::Reference::Kind::state;
            ref.target = sv.id;
            json v = in.values ? in.values->value(ref) : json();
            if (v.is_null()) v = blueprint::state_initial_value(sv);
            ui_states[sv.id] = std::move(v);
        }
        ui_step = nullptr;
        if (in.history) {
            const CursorState cur = in.history->cursor();
            if (!in.history->kept_steps().empty() || cur.latest > 0 || cur.step > 0)
                ui_step = cur.live ? cur.latest : cur.step;
        }
        cursor_info = viewer_cursor_info(in.history);
        std::string ui_hash_input =
            digest + "\n" + ui_states.dump() + "\n" + ui_step.dump() + "\n" + cursor_info.dump();
        if (!programs_digest.empty()) ui_hash_input += "\n" + programs_digest;
        generation ^= std::hash<std::string>{}(ui_hash_input);
    } else if (panel->primitive == blueprint::Primitive::text && panel->options.bound_text.has_value()) {
        is_bound_text = true;
        text_fields = resolve_bound_text_fields(s, *panel->options.bound_text, in, run_control.load());
        generation ^= std::hash<std::string>{}(text_fields.dump());
    }
    const std::string version = panel_data_version(s, id, revision, generation);
    if (str_arg(args, "known") == version) return CommandOutput::ok(panel_data_unchanged(s, id, version));
    json r = panel_data_result(s, resolve_panel(s, id, *store, options.resolve, &sources, &chain), revision);
    if (is_ui) {
        r["version"] = version;
        if (r["data"].is_object()) {
            r["data"]["ui_piece"] = std::move(ui_piece);
            if (!programs.is_null()) r["data"]["programs"] = std::move(programs);
            r["data"]["states"] = std::move(ui_states);
            r["data"]["step"] = std::move(ui_step);
            r["data"]["cursor_info"] = std::move(cursor_info);
        }
    } else if (!programs.is_null()) {
        r["version"] = version;
        if (r["data"].is_object()) {
            r["data"]["programs"] = std::move(programs);
            r["data"]["cursor_info"] = std::move(cursor_info);
        }
    } else if (is_bound_text) {
        r["version"] = version;
        if (r["data"].is_object()) r["data"]["fields"] = std::move(text_fields);
    }
    return CommandOutput::ok(std::move(r));
}

}  // namespace caliper_builder
