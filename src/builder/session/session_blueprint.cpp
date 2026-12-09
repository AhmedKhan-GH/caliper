// session_blueprint.cpp: open-blueprint, instrument save/list/open, and panel.data command
// handlers of Session::Impl (session_internal.h).
#include "../load_log.h"
#include "caliper_codes.gen.h"
#include "session_internal.h"
#include "../workspace_files.h"
#include "ui_piece/ui_limits.h"

#include <caliper_builder/blueprint/control.h>
#include <caliper_builder/source_gate.h>
#include <caliper_builder/blueprint/state.h>
#include <caliper_builder/session/run_control.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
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

std::string format_budget_ms(double ms) {
    char buf[64];
    if (ms > 0.0 && ms < 0.001) {
        std::snprintf(buf, sizeof buf, "%.6g", ms);
        return buf;
    }
    std::snprintf(buf, sizeof buf, "%.3f", ms);
    std::string s(buf);
    if (const std::size_t dot = s.find('.'); dot != std::string::npos) {
        while (s.size() > dot + 2 && s.back() == '0') s.pop_back();
    }
    return s;
}

std::string format_measured_ms(double ms) {
    char buf[64];
    if (ms > 0.0 && ms < 0.01) {
        std::snprintf(buf, sizeof buf, "%.4f", ms);
        std::string s(buf);
        if (const std::size_t dot = s.find('.'); dot != std::string::npos) {
            while (s.size() > dot + 3 && s.back() == '0') s.pop_back();
        }
        return s;
    }
    std::snprintf(buf, sizeof buf, "%.2f", ms);
    return buf;
}

constexpr std::size_t kViewerCursorStepsMax = 4096;

json viewer_cursor_info(const ViewerInputs& in) {
    const CursorState cur = in.cursor();
    const auto kept = in.history ? in.history->kept_steps() : std::vector<std::int64_t>{};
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
                               RunControl* run, DataSources* sources) {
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
                    const CursorState cur = in.cursor();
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
                const CursorState cursor = in.cursor();
                if (auto kept = kept_value_at(*in.history, &s, source, cursor.step, sources)) {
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
    const bool staged = bool_arg(ctx.invocation.args, "staged", false);
    next.staged = staged;
    next.staged_origin = ctx.invocation.origin;
    if (!staged) {
        next.displayed_blueprint = next.blueprint;
    } else if (doc) {
        if (!doc->staged) {
            next.displayed_blueprint = doc->blueprint;
            next.displayed_instrument_id = doc->instrument_id;
            next.displayed_path = doc->path;
            next.displayed_saved_text = doc->saved_text;
        } else if (doc->displayed_blueprint) {
            next.displayed_blueprint = doc->displayed_blueprint;
            next.displayed_instrument_id = doc->displayed_instrument_id;
            next.displayed_path = doc->displayed_path;
            next.displayed_saved_text = doc->displayed_saved_text;
        }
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
    next.staged = false;
    next.display_working();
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
    const auto expected = ctx.invocation.expected_document;
    if (expected && *expected != (doc ? doc->id : 0))
        return fail(caliper_codes::kHistoryConflict, "The open instrument changed.");
    const std::string id = str_arg(ctx.invocation.args, "id");
    caliper_load::Span span{"instrument.open", id};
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
        *out = evaluation_blueprint(std::move(loaded.blueprint), instrument, 0);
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
    *out = evaluation_blueprint(std::move(*out), doc->instrument_id, doc->id);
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
                              {"dirty", doc->saved_file_changed || !doc->path || text != doc->saved_text},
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

CommandOutput Session::Impl::blueprint_check(const CommandContext& ctx) {
    std::shared_ptr<SessionHost> h = current_host();
    if (!h) return fail(caliper_codes::kCommandNotBound, "blueprint.check needs the app.");

    const int width = static_cast<int>(int_arg(ctx.invocation.args, "width", 1440));
    const int height = static_cast<int>(int_arg(ctx.invocation.args, "height", 900));
    const bool reveal = bool_arg(ctx.invocation.args, "reveal", true);
    const bool has_text = ctx.invocation.args.contains("text");

    blueprint::Blueprint s;
    bool checking_open = false;
    std::uint64_t checked_doc_id = 0;
    std::string checked_toml;
    bool schema_valid = true;
    std::vector<blueprint::Diagnostic> static_diags;
    std::vector<blueprint::Diagnostic> ui_lint_diags;

    if (has_text) {
        BlueprintTextCheck checked = check_blueprint_text(str_arg(ctx.invocation.args, "text"), resolver());
        static_diags = std::move(checked.diagnostics);
        schema_valid = !checked.error;
        if (schema_valid) s = std::move(checked.blueprint);
    } else {
        std::lock_guard<std::mutex> lock(doc_mutex);
        if (!doc) return no_open_blueprint();
        if (!ctx.invocation.preview.empty()) {
            Preview* p = nullptr;
            if (Error e = use_preview(ctx.invocation.preview, "preview", &p)) return CommandOutput::fail(e);
            s = p->shadow;
        } else {
            s = doc->blueprint;
            checking_open = true;
            checked_doc_id = doc->id;
            checked_toml = blueprint::to_toml(s);
        }
        s = evaluation_blueprint(std::move(s), doc->instrument_id, doc->id);
        static_diags = blueprint::validate(s, resolver()).diagnostics;
        for (const auto& d : static_diags) {
            if (d.is_error()) schema_valid = false;
        }
    }

    if (schema_valid) {
        for (blueprint::Diagnostic& d : check_panel_cameras(PieceLibrary::builtin(), workspace, s)) {
            if (d.is_error()) schema_valid = false;
            static_diags.push_back(std::move(d));
        }
        ui_lint_diags = lint_blueprint_ui(PieceLibrary::builtin(), workspace, s);
    }

    auto is_correctness_ui_lint = [](std::string_view code) -> bool {
        return code == caliper_codes::kPieceUiLintEmptyPanel || code == caliper_codes::kPieceUiLintBakedData ||
               code == caliper_codes::kPieceUiLintUnreadableText;
    };
    auto make_lint_item = [](const blueprint::Diagnostic& d, const char* severity) -> json {
        const Error e = d.to_error();
        return json{{"severity", severity},
                    {"code", e.code},
                    {"message", e.message},
                    {"where", e.where},
                    {"line", d.line},
                    {"column", d.column}};
    };

    json lint = json::array();
    for (const auto& d : static_diags) {
        if (d.is_error()) lint.push_back(make_lint_item(d, "error"));
    }
    for (const auto& d : ui_lint_diags) {
        lint.push_back(make_lint_item(d, is_correctness_ui_lint(d.code) ? "error" : "warning"));
    }

    auto current_staged = [&]() -> bool {
        std::lock_guard<std::mutex> lock(doc_mutex);
        return doc && doc->staged;
    };

    if (!schema_valid || s.panels.empty()) {
        return CommandOutput::ok({
            {"ok", false},
            {"staged", current_staged()},
            {"revealed", false},
            {"total_frame_ms", 0.0},
            {"peak_heap_bytes", std::uint64_t(0)},
            {"heap_growth_bytes", std::int64_t(0)},
            {"guard_usage", json::object()},
            {"panels", json::array()},
            {"replay", json::array()},
            {"runtime_errors", json::array()},
            {"missing_sources", json::array()},
            {"empty_sources", json::array()},
            {"nan_values", json::array()},
            {"clipped_text", json::array()},
            {"overlapping_text", json::array()},
            {"lint", std::move(lint)},
        });
    }

    BlueprintCheckOptions check_opts;
    check_opts.check_bad_data = bool_arg(ctx.invocation.args, "check_bad_data", false);
    if (const auto sizes = ctx.invocation.args.find("sizes"); sizes != ctx.invocation.args.end()) {
        if (!sizes->is_array() || sizes->empty() || sizes->size() > 4)
            return fail(caliper_codes::kCommandInvalidArgs, "sizes must contain one to four window sizes.", "args.sizes");
        for (const auto& size : *sizes) {
            if (!size.is_array() || size.size() != 2 || !size[0].is_number_integer() || !size[1].is_number_integer() ||
                size[0] < 320 || size[0] > 4096 || size[1] < 240 || size[1] > 4096)
                return fail(caliper_codes::kCommandInvalidArgs,
                            "Each size must be [width, height] within [320, 240] and [4096, 4096].", "args.sizes");
            check_opts.sizes.emplace_back(size[0].get<int>(), size[1].get<int>());
        }
    } else if (bool_arg(ctx.invocation.args, "check_sizes", false)) {
        check_opts.sizes = {{960, 600}, {1440, 900}};
    }
    if (ctx.invocation.args.contains("gestures") && ctx.invocation.args["gestures"].is_array()) {
        const json& arr = ctx.invocation.args["gestures"];
        if (arr.size() > kBlueprintCheckGesturesMax) {
            return fail(caliper_codes::kCommandInvalidArgs,
                        "gestures may hold at most " + std::to_string(kBlueprintCheckGesturesMax) + " steps.",
                        "args.gestures");
        }
        check_opts.gestures.reserve(arr.size());
        for (std::size_t idx = 0; idx < arr.size(); ++idx) {
            const json& item = arr[idx];
            if (!item.is_object()) {
                return fail(caliper_codes::kCommandInvalidArgs, "Each gesture step must be an object.",
                            "args.gestures[" + std::to_string(idx) + "]");
            }
            BlueprintGestureStep gs;
            gs.op = str_arg(item, "op");
            if (gs.op != "move" && gs.op != "down" && gs.op != "up" && gs.op != "click" &&
                gs.op != "drag" && gs.op != "wheel" && gs.op != "key" && gs.op != "wait" &&
                gs.op != "settle") {
                return fail(caliper_codes::kCommandInvalidArgs,
                            "Unsupported gesture op '" + gs.op + "'.",
                            "args.gestures[" + std::to_string(idx) + "].op");
            }
            auto read_opt_num = [&](const char* key) -> std::optional<double> {
                const auto it = item.find(key);
                if (it == item.end() || !it->is_number()) return std::nullopt;
                const double v = it->get<double>();
                return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
            };
            gs.x = read_opt_num("x");
            gs.y = read_opt_num("y");
            gs.x2 = read_opt_num("x2");
            gs.y2 = read_opt_num("y2");
            gs.panel = str_arg(item, "panel");
            if (!gs.panel.empty() && !s.find_panel(gs.panel) && !s.find_control(gs.panel)) {
                return fail(caliper_codes::kCommandInvalidArgs,
                            "Unknown gesture panel or control '" + gs.panel + "'.",
                            "args.gestures[" + std::to_string(idx) + "].panel");
            }
            gs.fx = read_opt_num("fx");
            gs.fy = read_opt_num("fy");
            gs.fx2 = read_opt_num("fx2");
            gs.fy2 = read_opt_num("fy2");
            gs.button = static_cast<int>(std::clamp<std::int64_t>(int_arg(item, "button", 0), 0, 2));
            gs.wheel_x = read_opt_num("wheel_x").value_or(0.0);
            gs.wheel_y = read_opt_num("wheel_y").value_or(0.0);
            gs.key = str_arg(item, "key");
            if (item.contains("frames") && item["frames"].is_number_integer()) {
                const int max_frames = (gs.op == "settle")
                                           ? kBlueprintCheckGestureSettleFramesMax
                                           : kBlueprintCheckGestureDragFramesMax;
                gs.frames = static_cast<int>(
                    std::clamp<std::int64_t>(item["frames"].get<std::int64_t>(), 1, max_frames));
            }
            gs.dt = std::clamp(read_opt_num("dt").value_or(1.0 / 60.0), 0.001, 1.0);
            gs.expect_linked_change = bool_arg(item, "expect_linked_change", false);
            check_opts.gestures.push_back(std::move(gs));
        }
    }

    const ChainContext chain = chain_context();
    std::vector<PanelData> resolved_panels;
    resolved_panels.reserve(s.panels.size());
    blueprint::Blueprint s_draw = s;
    for (blueprint::Panel& p : s_draw.panels) {
        resolved_panels.push_back(resolve_panel(s, p.id, *store, options.resolve, &sources, &chain));
        p = panel_with_values(p, &chain);
    }

    if (!check_opts.gestures.empty()) {
        check_opts.raw_blueprint = &s;
        std::shared_ptr<StepHistory> hist_clone = history.clone();
        std::shared_ptr<ValueStore> val_clone = values.clone();
        if (!checking_open) {
            hist_clone->configure(s);
            val_clone->reset(s);
            val_clone->set_cursor(hist_clone->cursor());
        }
        check_opts.replay_history = std::move(hist_clone);
        check_opts.replay_values = std::move(val_clone);
        check_opts.resolve_panel = [this](const blueprint::Blueprint& bp, std::string_view panel_id,
                                          const ChainContext& replay_chain) -> PanelData {
            return caliper_builder::resolve_panel(bp, panel_id, *store, options.resolve, &sources, &replay_chain);
        };
        check_opts.panel_generation = [this](const blueprint::Blueprint& bp, std::string_view panel_id,
                                             const ChainContext& replay_chain) -> std::uint64_t {
            return caliper_builder::panel_generation(bp, panel_id, sources, &replay_chain);
        };
    }

    CommandOutput host_out = h->check_blueprint(s_draw, resolved_panels, width, height, check_opts);
    if (host_out.error) return host_out;

    const json& hr = host_out.result;
    json panels = hr.contains("panels") && hr["panels"].is_array() ? hr["panels"] : json::array();
    json replay = hr.contains("replay") && hr["replay"].is_array() ? hr["replay"] : json::array();
    json runtime_errors =
        hr.contains("runtime_errors") && hr["runtime_errors"].is_array() ? hr["runtime_errors"] : json::array();
    json missing_sources =
        hr.contains("missing_sources") && hr["missing_sources"].is_array() ? hr["missing_sources"] : json::array();
    json empty_sources =
        hr.contains("empty_sources") && hr["empty_sources"].is_array() ? hr["empty_sources"] : json::array();
    json nan_values = hr.contains("nan_values") && hr["nan_values"].is_array() ? hr["nan_values"] : json::array();
    json clipped_text =
        hr.contains("clipped_text") && hr["clipped_text"].is_array() ? hr["clipped_text"] : json::array();
    json overlapping_text =
        hr.contains("overlapping_text") && hr["overlapping_text"].is_array() ? hr["overlapping_text"] : json::array();
    const double total_frame_ms =
        hr.contains("total_frame_ms") && hr["total_frame_ms"].is_number() ? hr["total_frame_ms"].get<double>() : 0.0;
    const std::uint64_t peak_heap_bytes =
        hr.contains("peak_heap_bytes") && hr["peak_heap_bytes"].is_number_unsigned()
            ? hr["peak_heap_bytes"].get<std::uint64_t>()
            : (hr.contains("peak_heap_bytes") && hr["peak_heap_bytes"].is_number_integer()
                   ? static_cast<std::uint64_t>(std::max<std::int64_t>(0, hr["peak_heap_bytes"].get<std::int64_t>()))
                   : std::uint64_t(0));
    const std::int64_t heap_growth_bytes =
        hr.contains("heap_growth_bytes") && hr["heap_growth_bytes"].is_number_integer()
            ? hr["heap_growth_bytes"].get<std::int64_t>()
            : std::int64_t(0);
    json guard_usage =
        hr.contains("guard_usage") && hr["guard_usage"].is_object() ? hr["guard_usage"] : json::object();
    for (auto& p : panels) {
        if (!p.is_object()) continue;
        if (!p.contains("peak_heap_bytes")) p["peak_heap_bytes"] = std::uint64_t(0);
        if (!p.contains("heap_growth_bytes")) p["heap_growth_bytes"] = std::int64_t(0);
        if (!p.contains("guard_usage")) p["guard_usage"] = json::object();
    }
    if (hr.contains("lint") && hr["lint"].is_array()) {
        for (const auto& item : hr["lint"]) {
            if (!item.is_object()) continue;
            const std::string sev = item.value("severity", std::string("error"));
            lint.push_back({
                {"severity", sev == "warning" ? "warning" : "error"},
                {"code", item.value("code", std::string())},
                {"message", item.value("message", std::string())},
                {"where", item.value("where", std::string())},
                {"line", item.value("line", 0)},
                {"column", item.value("column", 0)},
            });
        }
    }

    // Check per-panel frame budget against kRunawayFrameMs (runtime error)
    // and kQualityFrameMs or the panel UI piece's frame_ms cap (warning).
    std::map<std::string, double> panel_frame_caps;
    for (const blueprint::Program& prog : s.programs) {
        if (!prog.piece || !prog.panel) continue;
        const FoundPiece fp = resolve_pin(PieceLibrary::builtin(), workspace, s, *prog.piece);
        if (!fp.error && fp.piece.ui && fp.piece.ui->frame_ms) {
            panel_frame_caps[*prog.panel] = std::min(caliper_ui::limits::kQualityFrameMs, *fp.piece.ui->frame_ms);
        }
    }
    bool panels_ready = true;
    for (auto& p : panels) {
        if (!p.is_object()) continue;
        if (p.value("loading", false) || p.value("partial_frame", false)) panels_ready = false;
        const std::string pid = p.value("id", std::string());
        const double fms = p.value("frame_ms", 0.0);
        const std::string panel_runtime_error = p.value("runtime_error", std::string());
        const auto cap_it = panel_frame_caps.find(pid);
        const double cap = cap_it != panel_frame_caps.end() ? cap_it->second : caliper_ui::limits::kQualityFrameMs;
        if (fms > caliper_ui::limits::kRunawayFrameMs) {
            const std::string over_time_prefix = pid + ": " + std::string(caliper_codes::kProgramUiOverTime);
            bool already_over_time = false;
            for (const auto& re : runtime_errors) {
                if (re.is_string() && re.get_ref<const std::string&>().rfind(over_time_prefix, 0) == 0) {
                    already_over_time = true;
                    break;
                }
            }
            if (!already_over_time) {
                const std::string err_str = std::string(caliper_codes::kProgramUiOverTime) +
                                            ": panel frame time " + format_measured_ms(fms) +
                                            " ms exceeded runaway guard " +
                                            format_budget_ms(caliper_ui::limits::kRunawayFrameMs) + " ms";
                runtime_errors.push_back(pid + ": " + err_str);
                if (panel_runtime_error.empty()) {
                    p["runtime_error"] = err_str;
                }
            }
        } else if (panel_runtime_error.empty() && fms > cap) {
            const std::string where = "panel." + pid;
            bool already_linted = false;
            for (const auto& item : lint) {
                if (item.is_object() &&
                    item.value("code", std::string()) == caliper_codes::kPieceUiLintSlowFrame &&
                    item.value("where", std::string()) == where) {
                    already_linted = true;
                    break;
                }
            }
            if (!already_linted) {
                const std::string msg = "Panel '" + pid + "' rendered in " + format_measured_ms(fms) +
                                        " ms, exceeding its " + format_budget_ms(cap) +
                                        " ms quality frame budget (below the " +
                                        format_budget_ms(caliper_ui::limits::kRunawayFrameMs) +
                                        " ms runaway guard); draw less in a frame, or move the work into a program.";
                lint.push_back({
                    {"severity", "warning"},
                    {"code", caliper_codes::kPieceUiLintSlowFrame},
                    {"message", msg},
                    {"where", where},
                    {"line", 0},
                    {"column", 0},
                });
            }
        }
    }

    bool replay_links_ok = true;
    for (const auto& step : replay) {
        if (step.is_object() && !step.value("linked_changed", true)) {
            replay_links_ok = false;
        }
    }

    auto has_non_eval = [](const json& arr) -> bool {
        for (const auto& entry : arr) {
            if (!entry.is_string()) return true;
            if (!caliper::mentions_on_demand_catalog(entry.get_ref<const std::string&>())) return true;
        }
        return false;
    };

    auto has_lint_error = [](const json& arr) -> bool {
        for (const auto& item : arr) {
            if (!item.is_object() || item.value("severity", std::string("error")) != "warning") return true;
        }
        return false;
    };

    const bool ok = schema_valid && !panels.empty() && panels_ready && runtime_errors.empty() && nan_values.empty() &&
                    clipped_text.empty() && overlapping_text.empty() && !has_non_eval(missing_sources) &&
                    !has_non_eval(empty_sources) && replay_links_ok && !has_lint_error(lint);

    bool revealed = false;
    bool now_staged = false;
    CommandOrigin reveal_origin = ctx.invocation.origin;
    {
        std::lock_guard<std::mutex> lock(doc_mutex);
        if (checking_open && ok && reveal && doc && doc->id == checked_doc_id && doc->staged &&
            blueprint::to_toml(doc->blueprint) == checked_toml) {
            edit_document();
            doc->staged = false;
            doc->displayed_blueprint = doc->blueprint;
            doc->displayed_instrument_id = doc->instrument_id;
            doc->displayed_path = doc->path;
            doc->displayed_saved_text = doc->saved_text;
            revealed = true;
            state_changed();
            if (doc->staged_origin == CommandOrigin::agent || doc->staged_origin == CommandOrigin::mcp) {
                reveal_origin = doc->staged_origin;
            }
        }
        now_staged = doc && doc->staged;
    }
    if (revealed && options.on_blueprint_revealed) {
        options.on_blueprint_revealed(reveal_origin);
    }

    return CommandOutput::ok({
        {"ok", ok},
        {"staged", now_staged},
        {"revealed", revealed},
        {"total_frame_ms", total_frame_ms},
        {"peak_heap_bytes", peak_heap_bytes},
        {"heap_growth_bytes", heap_growth_bytes},
        {"guard_usage", std::move(guard_usage)},
        {"panels", std::move(panels)},
        {"replay", std::move(replay)},
        {"checks", hr.value("checks", json::array())},
        {"runtime_errors", std::move(runtime_errors)},
        {"missing_sources", std::move(missing_sources)},
        {"empty_sources", std::move(empty_sources)},
        {"nan_values", std::move(nan_values)},
        {"clipped_text", std::move(clipped_text)},
        {"overlapping_text", std::move(overlapping_text)},
        {"lint", std::move(lint)},
    });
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
    std::optional<bool> set_staged;
    if (ctx.invocation.name == "blueprint.set_text" && bool_arg(args, "staged", false)) {
        set_staged = true;
    }
    CommandOutput out = CommandOutput::ok(
        std::move(result),
        change_blueprint(std::move(e.blueprint), !ctx.invocation.merge_key.empty(), bytes, set_staged,
                         ctx.invocation.origin));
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
    std::error_code lock_error;
    caliper_workspace::WorkspaceLock workspace_lock(ws(), lock_error);
    if (lock_error) return fail(caliper_codes::kSessionIo, "The workspace is unavailable: " + lock_error.message());
    std::lock_guard<std::mutex> lock(doc_mutex);
    if (!doc) return no_open_blueprint();
    const json& a = ctx.invocation.args;
    const auto& title = ctx.invocation.instrument_save_title;
    if (!title.empty() && (ctx.invocation.origin != CommandOrigin::ui || !a.contains("id") || doc->instrument_id))
        return fail(caliper_codes::kCommandInvalidArgs, "The save dialog can name only a new instrument with an id.");
    if (a.contains("document_id") && a.at("document_id").get<std::uint64_t>() != doc->id)
        return fail(caliper_codes::kHistoryConflict, "The open instrument changed.");
    const std::string id = str_arg(a, "id", default_save_id(*doc));
    const bool overwrite = bool_arg(a, "overwrite", false);
    if (!valid_id(id))
        return fail(caliper_codes::kBlueprintInvalidId, "An instrument id matches [a-z][a-z0-9_-]{0,63}.", "args.id");

    if (Error e = check_instrument_folder(ws(), id)) return CommandOutput::fail(e);
    if (Error e = writable_instrument(ws(), id)) return CommandOutput::fail(e);
    auto saved_blueprint = doc->blueprint;
    if (!title.empty()) saved_blueprint.instrument.title = title;
    if (Error e = first_blueprint_error(blueprint::validate(saved_blueprint, resolver()).diagnostics)) return CommandOutput::fail(e);
    const fs::path folder = ws() / "instruments" / fs::u8path(id);
    const fs::path manifest = folder / fs::u8path(id + ".caliper.toml");
    const fs::path blueprint_file = folder / fs::u8path(id + ".blueprint.toml");
    SaveTarget target;
    if (Error e = read_save_target(ws(), id, target)) return CommandOutput::fail(e);
    const bool exists = target.manifest || target.blueprint;
    if (exists && !overwrite)
        return fail(caliper_codes::kInstrumentExists,
                    "An instrument " + id + " is saved already; set overwrite to replace it.", "args.id");
    const std::string text = blueprint::to_toml(saved_blueprint);
    if (!user_origin(ctx.invocation.origin) && (exists || ctx.approved_digest) &&
        (!ctx.approved_digest || *ctx.approved_digest != target.digest(id, doc->id, text)))
        return fail(caliper_codes::kHistoryConflict, "The save target or draft differs from the approved files.");
    // The manifest id is the one the caller names (the schema holds it to the
    // manifest's grammar). Without one, an overwrite keeps the saved manifest's
    // id and version, and a new instrument is local.<id>.
    const bool named = a.contains("manifest_id");
    std::string manifest_id = str_arg(a, "manifest_id");
    std::string version = "0.1.0";
    if (target.manifest) {
        ManifestInfo old = manifest_info(*target.manifest, manifest.u8string());
        if (!old.error && !old.version.empty()) version = old.version;
        if (!named && !old.error) manifest_id = old.id;
    }
    if (manifest_id.empty()) manifest_id = manifest_id_for(id);
    if (Error e = check_manifest_id(ws() / "instruments", manifest_id, id, named ? "args.manifest_id" : "args.id"))
        return CommandOutput::fail(e);
    std::optional<std::string> summary;
    if (saved_blueprint.instrument.description &&
        saved_blueprint.instrument.description->find_first_of("\r\n") == std::string::npos &&
        command_code_points(*saved_blueprint.instrument.description) <= 200)
        summary = *saved_blueprint.instrument.description;
    const std::string name = saved_blueprint.instrument.title.value_or(id);
    if (touches_protected_file(blueprint_file.u8string()) || touches_protected_file(manifest.u8string()))
        return fail(caliper_codes::kInstrumentWriteFailed, "A saved instrument file is protected.", id);
    const auto manifest_data = manifest_text(manifest_id, name, version, summary, id + ".blueprint.toml");
    if (!exists) {
        const SavedInstrument files{id, manifest_id, manifest_data, id + ".blueprint.toml", text};
        if (Error e = publish_instrument(ws(), files, false)) return CommandOutput::fail(e);
    } else if (auto ec = caliper_workspace::write_regular(ws(), blueprint_file.lexically_relative(ws()), text))
        return fail(caliper_codes::kInstrumentWriteFailed, "The blueprint file could not be written: " + ec.message(), rel(blueprint_file));
    else if (auto ec = caliper_workspace::write_regular(ws(), manifest.lexically_relative(ws()), manifest_data))
        return fail(caliper_codes::kInstrumentWriteFailed, "The manifest could not be written: " + ec.message(), rel(manifest));
    // Saving an unsaved blueprint, or saving under the open instrument's own id,
    // makes these files the open blueprint's home; saving an already-saved
    // instrument under another id writes a copy and leaves the open home intact.
    if (!doc->instrument_id || id == *doc->instrument_id) {
        edit_document();
        doc->blueprint = saved_blueprint;
        doc->instrument_id = id;
        doc->path = rel(blueprint_file);
        doc->saved_text = text;
        doc->saved_file_changed = false;
        state_changed();
        if (!doc->staged) {
            doc->displayed_blueprint = doc->blueprint;
            doc->displayed_instrument_id = doc->instrument_id;
            doc->displayed_path = doc->path;
            doc->displayed_saved_text = doc->saved_text;
        }
    }
    if (options.on_instruments_changed) options.on_instruments_changed();
    return CommandOutput::ok({{"id", id}, {"manifest", rel(manifest)}, {"blueprint", rel(blueprint_file)}});
}

CommandOutput Session::Impl::instrument_list(const CommandContext& ctx) {
    std::optional<std::string> dirty;
    {
        std::lock_guard<std::mutex> lock(doc_mutex);
        if (doc && doc->dirty()) dirty = doc->instrument_id;
    }
    std::error_code ec;
    caliper_workspace::WorkspaceLock workspace_lock(ws(), ec);
    if (ec) return fail(caliper_codes::kSessionIo, "The workspace is unavailable: " + ec.message());
    if (Error e = check_instrument_folder(ws(), "")) return CommandOutput::fail(e);
    std::set<std::string> originals;
    if (Error e = bundled_instruments(ws(), originals)) return CommandOutput::fail(e);
    std::vector<json> found;
    const bool include_occupied = bool_arg(ctx.invocation.args, "include_occupied", false);
    std::set<std::string> occupied;
    std::size_t seen = 0;
    for (fs::directory_iterator it(ws() / "instruments", ec), end; !ec && it != end; it.increment(ec)) {
        if (++seen > kMaxInstrumentFolders) return fail(caliper_codes::kSessionTooLarge, "The instrument folder limit was exceeded.");
        const std::string id = it->path().filename().u8string();
        if (include_occupied && valid_id(id)) occupied.insert(id);
        std::error_code dec;
        if (!valid_id(id) || !fs::is_directory(it->symlink_status(dec))) continue;
        const fs::path manifest = it->path() / fs::u8path(id + ".caliper.toml");
        if (!fs::is_regular_file(fs::symlink_status(manifest, dec))) continue;
        ManifestInfo m = read_manifest(ws(), manifest);
        if (m.error || m.kind != "blueprint" || !plain_file_name(m.blueprint)) continue;
        const auto blueprint_path = it->path() / fs::u8path(m.blueprint);
        const auto status = fs::symlink_status(blueprint_path, dec);
        if (status.type() != fs::file_type::not_found && (dec || !fs::is_regular_file(status))) continue;
        auto updated = fs::is_regular_file(status) ? file_mtime_utc(blueprint_path.u8string()) : std::nullopt;
        if (!updated) updated = file_mtime_utc(manifest.u8string());
        found.push_back({{"id", id},
                         {"title", m.name.empty() ? id : m.name},
                         {"path", rel(it->path())},
                         {"origin", originals.count(id) ? "bundled" : "user"},
                         {"read_only", originals.count(id) != 0},
                         {"dirty", dirty == id},
                         {"updated_at", updated ? json(*updated) : json(nullptr)}});
    }
    if (ec) return fail(caliper_codes::kSessionIo, "The instrument folders could not be listed.");
    std::sort(found.begin(), found.end(), [](const json& x, const json& y) { return x["id"] < y["id"]; });
    json result{{"instruments", std::move(found)}};
    if (include_occupied) result["occupied_ids"] = occupied;
    return CommandOutput::ok(std::move(result));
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
    CursorState cursor = in.cursor();
    if (const auto step = args.find("cursor_step"); step != args.end()) {
        cursor.live = step->is_null();
        cursor.step = cursor.live ? cursor.latest : step->get<std::int64_t>();
    }
    in.requested_cursor = &cursor;
    auto* run = run_control.load();
    if (in.history && run) {
        const RunState run_now = run->state();
        in.run_attached = run_now.attached;
        if (run_now.attached) in.run_state = run_now.state;
    } else {
        in.run_attached = false;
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
    const ChainContext chain{in.values, in.history, cursor.step, cursor.live};
    const blueprint::Panel* panel = s.find_panel(id);
    const bool is_bound_text = panel->primitive == blueprint::Primitive::text && panel->options.bound_text.has_value();
    std::optional<DataSources::Frame> frame;
    // A UI response can read several roles of one held evaluation.
    if (is_bound_text || panel->primitive == blueprint::Primitive::ui) frame.emplace(sources);
    std::uint64_t generation = panel_generation(s, id, sources, &chain);
    json programs;
    json ui_piece;
    json ui_states;
    json ui_step;
    json cursor_info;
    json text_fields;
    bool is_ui = false;
    std::string digest;
    if (panel->primitive == blueprint::Primitive::scene) {
        programs = viewer_programs(s, id, in, &digest);
        cursor_info = viewer_cursor_info(in);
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
            const CursorState cur = in.cursor();
            if (!in.history->kept_steps().empty() || cur.latest > 0 || cur.step > 0)
                ui_step = cur.live ? cur.latest : cur.step;
        }
        cursor_info = viewer_cursor_info(in);
        std::string ui_hash_input =
            digest + "\n" + ui_states.dump() + "\n" + ui_step.dump() + "\n" + cursor_info.dump();
        if (!programs_digest.empty()) ui_hash_input += "\n" + programs_digest;
        if (in.run_state) ui_hash_input += "\nrun_state=" + *in.run_state;
        generation ^= std::hash<std::string>{}(ui_hash_input);
    } else if (is_bound_text) {
        text_fields = resolve_bound_text_fields(s, *panel->options.bound_text, in, run_control.load(), &sources);
        generation ^= std::hash<std::string>{}(text_fields.dump());
    }
    const std::string version = panel_data_version(s, id, revision, generation);
    if (str_arg(args, "known") == version) return CommandOutput::ok(panel_data_unchanged(s, id, version));
    caliper::RunPhase phase = caliper::RunPhase::none;
    if (RunControl* rc = run_control.load()) {
        const RunState rs = rc->state();
        phase = caliper::run_phase(rs.attached, rs.state);
    }
    json r = panel_data_result(s, resolve_panel(s, id, *store, options.resolve, &sources, &chain), revision, {}, phase);
    if (is_ui) {
        r["version"] = version;
        if (r["data"].is_object()) {
            r["data"]["ui_piece"] = std::move(ui_piece);
            if (!programs.is_null()) r["data"]["programs"] = std::move(programs);
            r["data"]["states"] = std::move(ui_states);
            r["data"]["step"] = std::move(ui_step);
            r["data"]["cursor_info"] = std::move(cursor_info);
            if (in.run_state) r["data"]["run_state"] = *in.run_state;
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
