// The intervention commands (intervene_commands.h, design/gpu-programs.md,
// Intervention Commands).
//
// intervene.points and intervene.list read what the attached script last sent
// in CONTROLS. intervene.set and intervene.clear check the request against
// that state and hand it to the run control, which sends it as CONTROL op
// intervene; the script applies it at its next step, and what it did comes
// back as a run event of change intervene, never as this result. The checks
// here need no answer from the script: a script is attached, it announced
// `interventions`, the connection takes control for a change, the op is
// built, the point is one the script listed (when it listed any), and the
// step range is not empty or past. The script checks again.
#include "caliper_codes.gen.h"
#include <caliper_builder/session/evaluation_scope.h>

#include <caliper_builder/session/intervene_commands.h>

#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/commands/schema.h>
#include "../../../include/caliper/live_net.h"
#include "names_gen.h"
#include <set>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace caliper_builder {

namespace {

using nlohmann::json;

constexpr std::size_t kEvalInputElementsMax = 4194304;
constexpr std::size_t kEvalB64ElementsMax = 16384;
constexpr std::size_t kEvalInputRankMax = 8;
constexpr std::int64_t kEvalReplyTagMax = 16777215;
// A scores reply keeps every row in its view only up to the largest heatmap extent, CALIPER_NET_LIMIT_MAX_EXTENT.
constexpr std::uint64_t kEvalReplyRowsMax = 4096;
// The key of a scores request: eval.reply.<key> fits the 63-byte view name limit (CALIPER_NET_NAME_MAX).
constexpr std::size_t kEvalKeyMax = 52;
static_assert(kEvalKeyMax == CALIPER_NET_NAME_MAX - sizeof("eval.reply.") + 1, "eval.reply.<key> is a view name");

// True for a key of a scores request: a view name as caliper.show names it, [A-Za-z0-9_][A-Za-z0-9_.-]*.
bool eval_key_ok(const std::string& key) {
    if (key.empty() || key.size() > kEvalKeyMax) return false;
    for (std::size_t i = 0; i < key.size(); ++i) {
        const char c = key[i];
        const bool word = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
        if (!word && (i == 0 || (c != '.' && c != '-'))) return false;
    }
    return true;
}

// A count with a comma between each group of three digits, as people read it: 4,096.
std::string grouped(std::uint64_t n) {
    std::string digits = std::to_string(n), out;
    for (std::size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (digits.size() - i) % 3 == 0) out += ',';
        out += digits[i];
    }
    return out;
}

// The rows of an evaluation table: the input batch or one row plus the expansion points.
std::optional<std::uint64_t> evaluation_rows(const json& options, const std::vector<std::int64_t>& dims) {
    const auto expand = options.find("expand");
    if (expand == options.end()) return dims.empty() ? std::nullopt : std::optional<std::uint64_t>(dims.front());
    if (dims.size() != 4 || !expand->is_object()) return std::nullopt;
    if (const auto occlude = expand->find("occlude"); occlude != expand->end() && occlude->is_object()) {
        const auto size = occlude->find("size"), stride = occlude->find("stride");
        if (size == occlude->end() || stride == occlude->end() || !size->is_number_integer() ||
            !stride->is_number_integer())
            return std::nullopt;
        const std::int64_t side = size->get<std::int64_t>(), step = stride->get<std::int64_t>();
        if (side < 1 || step < 1 || side > dims[2] || side > dims[3]) return std::nullopt;
        return 1 + std::uint64_t((dims[2] - side) / step + 1) * std::uint64_t((dims[3] - side) / step + 1);
    }
    if (const auto affine = expand->find("affine"); affine != expand->end() && affine->is_object()) {
        std::uint64_t points = 1;
        for (const char* key : {"dx", "dy", "angles"}) {
            const auto values = affine->find(key);
            if (values == affine->end() || !values->is_array()) return std::nullopt;
            points *= values->size();
        }
        return 1 + points;
    }
    return std::nullopt;
}

Error fail(std::string code, std::string message, std::string where = {}) {
    return Error(std::move(code), std::move(message), std::move(where));
}

Error tensor_to_f32_bytes(const TensorData& tensor, std::size_t max_elements, const std::string& where,
                          std::vector<std::uint8_t>* out_bytes, std::vector<std::int64_t>* out_shape) {
    if (!tensor.valid() || tensor.numel() == 0) {
        return fail(caliper_codes::kCommandInvalidArgs, "The source tensor is empty.", where);
    }
    if (tensor.numel() > max_elements) {
        return fail(caliper_codes::kCommandInvalidArgs,
                    "The source tensor holds " + std::to_string(tensor.numel()) + " elements, past the limit of " +
                        std::to_string(max_elements) + ".",
                    where);
    }
    const std::size_t numel = static_cast<std::size_t>(tensor.numel());
    out_bytes->resize(numel * sizeof(float));
    if (tensor.dtype() == DType::f32 && tensor.data() != nullptr) {
        std::memcpy(out_bytes->data(), tensor.data(), out_bytes->size());
        for (std::size_t i = 0; i < numel; ++i) {
            float f = 0.0f;
            std::memcpy(&f, out_bytes->data() + i * sizeof(float), sizeof(float));
            if (!std::isfinite(f)) {
                return fail(caliper_codes::kCommandInvalidArgs,
                            "The source tensor contains a non-finite float32 value.", where);
            }
        }
    } else {
        for (std::size_t i = 0; i < numel; ++i) {
            const double d = tensor.element(i);
            if (!std::isfinite(d) || std::fabs(d) > static_cast<double>(std::numeric_limits<float>::max())) {
                return fail(caliper_codes::kCommandInvalidArgs,
                            "The source tensor entries must fit finite float32.", where);
            }
            const float f = static_cast<float>(d);
            if (!std::isfinite(f)) {
                return fail(caliper_codes::kCommandInvalidArgs,
                            "The source tensor entries must fit finite float32.", where);
            }
            std::uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(float));
            const std::size_t off = i * sizeof(float);
            (*out_bytes)[off + 0] = static_cast<std::uint8_t>(bits & 0xffu);
            (*out_bytes)[off + 1] = static_cast<std::uint8_t>((bits >> 8) & 0xffu);
            (*out_bytes)[off + 2] = static_cast<std::uint8_t>((bits >> 16) & 0xffu);
            (*out_bytes)[off + 3] = static_cast<std::uint8_t>((bits >> 24) & 0xffu);
        }
    }
    if (out_shape) {
        out_shape->clear();
        if (tensor.shape().empty()) {
            out_shape->push_back(static_cast<std::int64_t>(numel));
        } else {
            *out_shape = tensor.shape();
        }
    }
    return {};
}

Error validate_f32_buffer(const std::vector<std::uint8_t>& raw, std::size_t max_elements, const std::string& where) {
    if (raw.empty() || (raw.size() % sizeof(float)) != 0) {
        return fail(caliper_codes::kCommandInvalidArgs,
                    "Binary buffer must contain a non-empty sequence of IEEE-754 float32 values.", where);
    }
    const std::size_t numel = raw.size() / sizeof(float);
    if (numel > max_elements) {
        return fail(caliper_codes::kCommandInvalidArgs,
                    "Binary buffer holds " + std::to_string(numel) + " float32 values, past the limit of " +
                        std::to_string(max_elements) + ".",
                    where);
    }
    for (std::size_t i = 0; i < numel; ++i) {
        const std::size_t off = i * sizeof(float);
        const std::uint32_t bits =
            std::uint32_t(raw[off]) | (std::uint32_t(raw[off + 1]) << 8) |
            (std::uint32_t(raw[off + 2]) << 16) | (std::uint32_t(raw[off + 3]) << 24);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        if (!std::isfinite(f)) {
            return fail(caliper_codes::kCommandInvalidArgs,
                        "Binary buffer entries must be finite float32 values.", where);
        }
    }
    return {};
}

std::string encode_base64(const std::uint8_t* data, std::size_t len) {
    static constexpr char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    std::size_t i = 0;
    for (; i + 3 <= len; i += 3) {
        const std::uint32_t v =
            (std::uint32_t(data[i]) << 16) | (std::uint32_t(data[i + 1]) << 8) | std::uint32_t(data[i + 2]);
        out.push_back(kAlphabet[(v >> 18) & 63u]);
        out.push_back(kAlphabet[(v >> 12) & 63u]);
        out.push_back(kAlphabet[(v >> 6) & 63u]);
        out.push_back(kAlphabet[v & 63u]);
    }
    if (len - i == 1) {
        const std::uint32_t v = std::uint32_t(data[i]) << 16;
        out.push_back(kAlphabet[(v >> 18) & 63u]);
        out.push_back(kAlphabet[(v >> 12) & 63u]);
        out.append("==");
    } else if (len - i == 2) {
        const std::uint32_t v = (std::uint32_t(data[i]) << 16) | (std::uint32_t(data[i + 1]) << 8);
        out.push_back(kAlphabet[(v >> 18) & 63u]);
        out.push_back(kAlphabet[(v >> 12) & 63u]);
        out.push_back(kAlphabet[(v >> 6) & 63u]);
        out.push_back('=');
    }
    return out;
}

std::string str_arg(const json& args, const char* key) {
    const auto it = args.find(key);
    return it != args.end() && it->is_string() ? it->get<std::string>() : std::string();
}

std::optional<std::int64_t> step_arg(const json& args, const char* key) {
    const auto it = args.find(key);
    if (it == args.end() || !it->is_number_integer()) return std::nullopt;
    return it->get<std::int64_t>();
}

// Whether `name` matches the glob `pattern`: `*` matches any run of
// characters, dots included, and `?` one character.
bool glob_match(const std::string& pattern, const std::string& name) {
    std::size_t p = 0, n = 0, star = std::string::npos, mark = 0;
    while (n < name.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == name[n])) {
            ++p;
            ++n;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            mark = n;
        } else if (star != std::string::npos) {
            p = star + 1;
            n = ++mark;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

json opt_json(const std::optional<std::int64_t>& v) { return v ? json(*v) : json(); }

json point_json(const InterventionPoint& p) {
    json shape = json();
    if (p.shape) shape = *p.shape;
    json out{{"point", p.point}, {"kind", p.kind},       {"module", p.module},
             {"head", opt_json(p.head)}, {"type", p.type}, {"shape", std::move(shape)}};
    if (p.probe) out["probe"] = *p.probe;
    if (p.layer) out["layer"] = *p.layer;
    if (p.pattern) out["pattern"] = *p.pattern ? json(**p.pattern) : json();
    return out;
}

json intervention_json(const Intervention& i) {
    json result = i.specification.is_object() ? i.specification : json::object();
    result.update(json{{"point", i.point}, {"op", i.op}, {"from_step", opt_json(i.from_step)},
                       {"until_step", opt_json(i.until_step)}, {"since_step", opt_json(i.since_step)}, {"state", i.state}});
    if (result.contains("kind")) result["kind"] = i.op;
    return result;
}

// The refusal of any intervention command without an attached script that
// announced `interventions`; with `change`, also without control. Empty when
// it may go on.
Error check(const RunState& state, RunControl& control, bool change) {
    if (!state.attached)
        return fail(kRunNotAttached,
                    "No script is attached to Caliper. Start a script with caliper.watch(model) and "
                    "attach the app to its stream first.");
    if (!control.interventions_supported())
        return fail(kInterveneNotSupported,
                    "The script " + state.script +
                        " takes no interventions. It announces them under caliper.watch(model).");
    if (change && !state.control)
        return fail(kRunControlNotAllowed,
                    state.why_not.empty() ? "The stream of " + state.script + " takes no control." : state.why_not);
    return {};
}

// The refusal of a point that the script did not list, or an empty Error.
// Without a list (the script sent none yet), the script decides.
Error check_point(const std::vector<InterventionPoint>& points, const std::string& point, const std::string& where) {
    if (points.empty()) return {};
    for (const auto& p : points)
        if (p.point == point) return {};
    return fail(kInterveneUnknownPoint,
                "The model has no point " + point + "; intervene.points lists the points.", where);
}

CommandOutput points(const json& args, RunControl& control) {
    const RunState state = control.state();
    if (Error e = check(state, control, false)) return CommandOutput::fail(std::move(e));
    const std::string match = str_arg(args, "match");
    json out = json::array();
    for (const auto& p : control.intervention_points())
        if (match.empty() || glob_match(match, p.point)) out.push_back(point_json(p));
    return CommandOutput::ok(json{{"points", std::move(out)}, {"step", opt_json(state.step)}});
}

CommandOutput list(RunControl& control) {
    const RunState state = control.state();
    if (Error e = check(state, control, false)) return CommandOutput::fail(std::move(e));
    json out = json::array();
    for (const auto& i : control.interventions()) out.push_back(intervention_json(i));
    return CommandOutput::ok(json{{"interventions", std::move(out)}});
}

CommandOutput set(const CommandContext& context, RunControl& control, const CommandSourceContext* source_ctx) {
    const RunState state = control.state();
    if (Error e = check(state, control, true)) return CommandOutput::fail(std::move(e));
    json args = context.invocation.args;
    json recorded_args;
    const auto buf_it = context.invocation.buffers.find("vector");
    if (buf_it != context.invocation.buffers.end() && buf_it->second) {
        if (args.contains("vector")) {
            return CommandOutput::fail(fail(caliper_codes::kCommandInvalidArgs,
                                            "Supply vector either as a buffer or as JSON, not both.", "args.vector"));
        }
        if (Error e = validate_f32_buffer(*buf_it->second, 16384, "args.vector"))
            return CommandOutput::fail(std::move(e));
        recorded_args = args;
        recorded_args["vector_bytes"] = buf_it->second->size();
        const std::size_t n = buf_it->second->size() / sizeof(float);
        json vec = json::array();
        vec.get_ref<json::array_t&>().reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            float f = 0.0f;
            std::memcpy(&f, buf_it->second->data() + i * sizeof(float), sizeof(float));
            vec.push_back(static_cast<double>(f));
        }
        args["vector"] = std::move(vec);
    } else if (args.contains("vector") && args["vector"].is_object()) {
        const json& ref = args["vector"];
        if (ref.size() != 1 || !ref.contains("source") || !ref["source"].is_string()) {
            return CommandOutput::fail(fail(caliper_codes::kCommandInvalidArgs,
                                            "A vector source reference must be {\"source\": \"<slot>\"}.",
                                            "args.vector"));
        }
        if (!source_ctx) {
            return CommandOutput::fail(fail(caliper_codes::kResolveUnavailable,
                                            "This session cannot resolve source slots for intervene.set.",
                                            "args.vector"));
        }
        const std::string slot = ref["source"].get<std::string>();
        TensorResult tr = resolve_source_tensor(
            source_ctx->blueprint, slot, source_ctx->store, source_ctx->limits, source_ctx->sources, source_ctx->chain,
            context.invocation.source_panel);
        if (tr.error) return CommandOutput::fail(std::move(tr.error));
        std::vector<std::uint8_t> raw;
        if (Error e = tensor_to_f32_bytes(tr.tensor, 16384, "args.vector", &raw, nullptr))
            return CommandOutput::fail(std::move(e));
        recorded_args = args;
        const std::size_t n = raw.size() / sizeof(float);
        json vec = json::array();
        vec.get_ref<json::array_t&>().reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            float f = 0.0f;
            std::memcpy(&f, raw.data() + i * sizeof(float), sizeof(float));
            vec.push_back(static_cast<double>(f));
        }
        args["vector"] = std::move(vec);
    }
    Intervention i;
    i.point = str_arg(args, "point");
    i.specification = args;
    i.from_step = step_arg(args, "from_step");
    i.until_step = step_arg(args, "until_step");
    if (Error e = check_intervention_spec(args, "args")) {
        auto out = CommandOutput::fail(std::move(e));
        if (!recorded_args.is_null()) out.recorded_args = std::move(recorded_args);
        return out;
    }
    i.op = intervention_op(args);
    if (Error e = check_point(control.intervention_points(), i.point, "args.point")) {
        auto out = CommandOutput::fail(std::move(e));
        if (!recorded_args.is_null()) out.recorded_args = std::move(recorded_args);
        return out;
    }
    if (i.from_step && i.until_step && *i.until_step <= *i.from_step)
        return CommandOutput::fail(fail(kInterveneBadRange,
                                        "until_step " + std::to_string(*i.until_step) + " is not above from_step " +
                                            std::to_string(*i.from_step) + ".",
                                        "args.until_step"));
    // The script's next step is past the step it last reported.
    if (i.until_step && state.step && *i.until_step <= *state.step + 1)
        return CommandOutput::fail(fail(kInterveneBadRange,
                                        "until_step " + std::to_string(*i.until_step) +
                                            " is in the past: the script is at step " + std::to_string(*state.step) +
                                            ".",
                                        "args.until_step"));
    if (Error e = control.intervene_set(i)) {
        auto out = CommandOutput::fail(std::move(e));
        if (!recorded_args.is_null()) out.recorded_args = std::move(recorded_args);
        return out;
    }
    auto out = CommandOutput::ok(json{{"point", i.point}, {"op", i.op}, {"pending", true}});
    if (!recorded_args.is_null()) out.recorded_args = std::move(recorded_args);
    return out;
}

CommandOutput clear(const json& args, RunControl& control) {
    const RunState state = control.state();
    if (Error e = check(state, control, true)) return CommandOutput::fail(std::move(e));
    const auto all_it = args.find("all");
    const bool all = all_it != args.end() && all_it->is_boolean() && all_it->get<bool>();
    const std::string point = str_arg(args, "point");
    if (all == !point.empty())
        return CommandOutput::fail(
            fail(caliper_codes::kCommandInvalidArgs, "intervene.clear takes point or all true, and not both.", "args"));
    if (!all)
        if (Error e = check_point(control.intervention_points(), point, "args.point"))
            return CommandOutput::fail(std::move(e));
    json cleared = json::array();
    for (const auto& i : control.interventions())
        if ((all || i.point == point) && i.state != "ended" &&
            std::find(cleared.begin(), cleared.end(), json(i.point)) == cleared.end())
            cleared.push_back(i.point);
    if (Error e = control.intervene_clear(all ? std::string() : point)) return CommandOutput::fail(std::move(e));
    return CommandOutput::ok(json{{"cleared", std::move(cleared)}, {"pending", true}});
}

}  // namespace

Error check_intervention_spec(const nlohmann::json& spec, const std::string& where) {
    const auto* descriptor = find_command_descriptor("intervene.set");
    if (auto error = validate_command_value(descriptor->args, spec, where)) return error;
    const std::string op = str_arg(spec,"op"), kind = str_arg(spec,"kind");
    if ((!op.empty() && !kind.empty() && op != kind) || (op.empty() && kind.empty()))
        return fail(caliper_codes::kCommandInvalidArgs, "Supply matching op or kind discriminators.", where);
    const std::string name = kind.empty() ? op : kind;
    if (name == "steer") return fail(kInterveneOpReserved, "Steer remains reserved.", where);
    std::set<std::string> fields = {"point","op","kind","from_step","until_step"};
    std::vector<std::string> required;
    if (name == "add") { fields.insert({"vector","coefficient","positions"}); required = {"vector","coefficient"}; }
    if (name == "scale") { fields.insert({"feature","multiplier","positions","dictionary"}); required = {"feature","multiplier"}; }
    if (name == "clamp") { fields.insert({"feature","value","positions","dictionary"}); required = {"feature","value"}; }
    if (name == "patch") { fields.insert({"source_prompt","source_position","positions"}); required = {"source_prompt"}; }
    for (const auto& key : required)
        if (!spec.contains(key))
            return fail(caliper_codes::kCommandInvalidArgs, "The operation requires " + key + ".", where + "." + key);
    for (auto it = spec.begin(); it != spec.end(); ++it)
        if (!fields.count(it.key()))
            return fail(caliper_codes::kCommandInvalidArgs, "The operation does not accept " + it.key() + ".",
                        where + "." + it.key());
    for (const auto* key : {"from_step","until_step","feature","source_position"})
        if (spec.contains(key) && !spec[key].is_null() && !spec[key].is_number_integer())
            return fail(caliper_codes::kCommandInvalidArgs, "The field requires an integer.", where + "." + key);
    const auto finite = [](const json& value) {
        return value.is_number() && std::isfinite(value.get<double>()) &&
            (!value.is_number_integer() || std::abs(value.get<double>()) <= 9007199254740991.);
    };
    for (const auto* key : {"coefficient","multiplier","value"})
        if (spec.contains(key) && !finite(spec[key]))
            return fail(caliper_codes::kCommandInvalidArgs, "The value must be finite and representable.",
                        where + "." + key);
    if (spec.contains("vector"))
        for (const auto& value : spec["vector"])
            if (!finite(value))
                return fail(caliper_codes::kCommandInvalidArgs, "Vector values must be finite and representable.",
                            where + ".vector");
    if (spec.contains("positions")) {
        std::set<int> seen;
        for (const auto& value : spec["positions"])
            if (!value.is_number_integer() || !seen.insert(value.get<int>()).second)
                return fail(caliper_codes::kCommandInvalidArgs, "Positions must be unique.", where + ".positions");
    }
    for (const auto* key : {"point","dictionary","source_prompt"}) {
        if (!spec.contains(key)) continue;
        const auto& value = spec[key].get_ref<const std::string&>();
        const std::size_t limit = std::string(key) == "source_prompt" ? 4096 : 255;
        if (value.size() > limit || value.find('\0') != std::string::npos)
            return fail(caliper_codes::kCommandInvalidArgs,
                        "Text exceeds its UTF-8 byte limit or contains a zero character.", where + "." + key);
    }
    try {
        if (spec.dump().size() > 262144)
            return fail(caliper_codes::kCommandInvalidArgs, "The specification exceeds 256 KiB.", where);
    } catch (const std::exception&) {
        return fail(caliper_codes::kCommandInvalidArgs, "The specification must contain valid UTF-8.", where);
    }
    const auto start = step_arg(spec,"from_step"), end = step_arg(spec,"until_step");
    if (start && end && *end <= *start) return fail(kInterveneBadRange,"until_step must exceed from_step.",where);
    return {};
}

static std::shared_ptr<EvaluationSource> evaluation_source(DataSources* sources) {
    return sources ? std::dynamic_pointer_cast<EvaluationSource>(sources->get(CatalogKind::live)) : nullptr;
}

EvaluationRoute evaluation_route(DataSources* sources, const std::string& lane) {
    const auto source = evaluation_source(sources);
    return source ? source->route(lane) : EvaluationRoute{};
}

std::shared_ptr<EvaluationWatch> watch_evaluation(DataSources* sources, const CommandInvocation& invocation) {
    const auto source = evaluation_source(sources);
    return source ? source->watch(invocation) : nullptr;
}

CommandOutput interpretation_command(const CommandContext& context, RunControl* control,
                                     const CommandSourceContext* source_ctx) {
    const auto& name = context.invocation.name;
    json error_recorded_args;
    if (name == "run.eval") {
        json summary = json::object();
        if (context.invocation.args.is_object()) {
            const auto& raw_args = context.invocation.args;
            if (auto it = raw_args.find("request_id"); it != raw_args.end() && it->is_number_integer())
                summary["request_id"] = *it;
            if (auto it = raw_args.find("source"); it != raw_args.end() && it->is_string() &&
                it->get_ref<const std::string&>().size() <= 256) {
                summary["source"] = *it;
            }
            if (auto it = raw_args.find("shape"); it != raw_args.end() && it->is_array()) {
                bool small_int_shape = it->size() <= kEvalInputRankMax;
                if (small_int_shape) {
                    for (const auto& dim : *it) {
                        if (!dim.is_number_integer()) {
                            small_int_shape = false;
                            break;
                        }
                    }
                }
                if (small_int_shape) summary["shape"] = *it;
                else summary["shape_count"] = it->size();
            }
            if (auto it = raw_args.find("values"); it != raw_args.end()) {
                if (it->is_array()) {
                    summary["values_count"] = it->size();
                } else if (it->is_object()) {
                    if (auto sit = it->find("source"); sit != it->end() && sit->is_string() &&
                        sit->get_ref<const std::string&>().size() <= 256) {
                        summary["source"] = *sit;
                    }
                }
            }
        }
        if (!context.invocation.buffers.empty()) {
            std::size_t total_bytes = 0;
            for (const auto& [_, bytes] : context.invocation.buffers) {
                if (bytes) total_bytes += bytes->size();
            }
            summary["buffer_bytes"] = total_bytes;
        }
        error_recorded_args = std::move(summary);
    }
    auto fail_with_recorded = [&](Error e, json recorded = json()) {
        auto out = CommandOutput::fail(std::move(e));
        if (!recorded.is_null()) out.recorded_args = std::move(recorded);
        else if (!error_recorded_args.is_null()) out.recorded_args = error_recorded_args;
        return out;
    };
    if (!control)
        return fail_with_recorded(fail(caliper_codes::kInterpretUnsupported, "This session has no run transport."));
    const auto state = control->state();
    if (!state.attached) return fail_with_recorded(fail(kRunNotAttached, "No run is attached."));
    const bool change = name == "trace.run" || name == "trace.validate" || name == "patch.sweep";
    if (change && !state.control) return CommandOutput::fail(fail(kRunControlNotAllowed, state.why_not));
    json params = context.invocation.args;
    json recorded_args;
    EvalBinaryPayload binary_payload;
    const auto request = params.value("request_id", std::uint32_t(0));
    params.erase("request_id");
    if (request && (!params.empty() || !context.invocation.buffers.empty()))
        return fail_with_recorded(fail(caliper_codes::kCommandInvalidArgs, "A reply query accepts only request_id."));
    if (!request && (name == "feature.show" || name == "feature.examples")) {
        const bool node = params.contains("node"), layer = params.contains("layer"), feature = params.contains("feature");
        if (!((node && !layer && !feature) || (!node && layer && feature)))
            return CommandOutput::fail(
                fail(caliper_codes::kCommandInvalidArgs, "Supply node or both layer and feature."));
    }
    if (!request && name == "trace.run" && !params.contains("prompt"))
        return CommandOutput::fail(fail(caliper_codes::kCommandInvalidArgs, "A trace requires a prompt."));
    if (!request && name == "trace.run") {
        for (const auto* key : {"max_targets", "max_nodes", "max_edges", "max_n_logits", "batch_size", "update_interval"}) {
            const auto it = params.find(key);
            if (it == params.end() || (std::string(key) == "batch_size" && it->is_null())) continue;
            if (!it->is_number_integer())
                return CommandOutput::fail(
                    fail(caliper_codes::kCommandInvalidArgs, "Use an integer count.", std::string("args.") + key));
        }
    }
    if (!request && name == "patch.sweep") {
        if (!params.contains("clean_prompt") || !params.contains("corrupted_prompt") || !params.contains("metric"))
            return CommandOutput::fail(
                fail(caliper_codes::kCommandInvalidArgs, "A sweep requires both prompts and its metric."));
        if (params["metric"]["positive_token"] == params["metric"]["negative_token"])
            return CommandOutput::fail(
                fail(caliper_codes::kCommandInvalidArgs, "The metric token IDs must differ."));
    }
    json reply_options = json::object();
    if (!request && name == "run.eval") {
        for (auto it = params.begin(); it != params.end(); ++it) {
            if (it.key() != "values" && it.key() != "shape" && it.key() != "source" && it.key() != "reply" &&
                it.key() != "tag" && it.key() != "expand" && it.key() != "key")
                return fail_with_recorded(
                    fail(caliper_codes::kCommandInvalidArgs, "Unknown argument for run.eval.", "args." + it.key()));
        }
        const auto reply_it = params.find("reply");
        const bool full = reply_it != params.end() && reply_it->is_string() && *reply_it == "full";
        const bool scores = reply_it != params.end() && reply_it->is_string() && *reply_it == "scores";
        if (reply_it != params.end() && !scores && !full)
            return fail_with_recorded(
                fail(caliper_codes::kCommandInvalidArgs, "reply must be \"full\" or \"scores\".", "args.reply"));
        const auto expand_it = params.find("expand");
        const auto& evaluation_id = context.invocation.evaluation_id;
        const bool full_occlusion = full && !context.invocation.evaluation_owner.empty() &&
            evaluation_id.size() == 32 && std::all_of(evaluation_id.begin(), evaluation_id.end(), [](char c) {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            }) && context.invocation.parent_evaluation.empty() &&
            expand_it != params.end() && expand_it->is_object() &&
            expand_it->size() == 1 && expand_it->contains("occlude");
        for (const char* key : {"tag", "expand", "key"}) {
            if (params.contains(key) && !scores && !full_occlusion)
                return fail_with_recorded(fail(caliper_codes::kCommandInvalidArgs,
                                               std::string(key) + " needs reply \"scores\".", std::string("args.") + key));
        }
        if (const auto tag_it = params.find("tag"); tag_it != params.end() &&
            (!tag_it->is_number_integer() || *tag_it < 0 || *tag_it > kEvalReplyTagMax))
            return fail_with_recorded(fail(caliper_codes::kCommandInvalidArgs,
                                           "tag must be an integer from 0 to " + std::to_string(kEvalReplyTagMax) + ".",
                                           "args.tag"));
        if (const auto key_it = params.find("key"); key_it != params.end() &&
            (!key_it->is_string() || !eval_key_ok(key_it->get_ref<const std::string&>())))
            return fail_with_recorded(fail(caliper_codes::kCommandInvalidArgs,
                                           "key must be a view name of 1 to " + std::to_string(kEvalKeyMax) +
                                               " bytes: letters, digits and _, then also . and -.",
                                           "args.key"));
        if (expand_it != params.end() &&
            (!expand_it->is_object() || expand_it->size() != 1 ||
             (!expand_it->contains("occlude") && !expand_it->contains("affine"))))
            return fail_with_recorded(fail(caliper_codes::kCommandInvalidArgs,
                                           "expand must be {\"occlude\": {...}} or {\"affine\": {...}}.",
                                           "args.expand"));
        for (const char* key : {"reply", "tag", "expand", "key"}) {
            if (const auto it = params.find(key); it != params.end()) reply_options[key] = *it;
        }
        if (!context.invocation.evaluation_owner.empty()) {
            reply_options["key"] = evaluation_lane(
                context.invocation.evaluation_owner, params.value("key", std::string()), scores);
            reply_options["eval_id"] = context.invocation.evaluation_id;
            if (!context.invocation.parent_evaluation.empty())
                reply_options["parent_eval_id"] = context.invocation.parent_evaluation;
        }
        for (const auto& [bkey, _] : context.invocation.buffers) {
            if (bkey != "buffer" && bkey != "values") {
                return fail_with_recorded(
                    fail(caliper_codes::kCommandInvalidArgs, "Unknown binary buffer for run.eval.", "args." + bkey));
            }
        }

        // Identify the single input source: out-of-band buffer, source slot, or JSON values array.
        std::shared_ptr<const std::vector<std::uint8_t>> input_buffer;
        if (auto bit = context.invocation.buffers.find("buffer"); bit != context.invocation.buffers.end())
            input_buffer = bit->second;
        if (auto vit = context.invocation.buffers.find("values"); vit != context.invocation.buffers.end()) {
            if (input_buffer) {
                return fail_with_recorded(fail(caliper_codes::kCommandInvalidArgs,
                                               "Supply only one binary buffer (buffer or values).", "args"));
            }
            input_buffer = vit->second;
        }

        std::string source_slot;
        const auto source_it = params.find("source");
        const auto values_it = params.find("values");
        bool has_values_array = false;
        if (source_it != params.end()) {
            if (!source_it->is_string() || source_it->get_ref<const std::string&>().empty()) {
                return fail_with_recorded(fail(caliper_codes::kCommandInvalidArgs,
                                               "source must be a non-empty slot or source name.", "args.source"));
            }
            source_slot = source_it->get<std::string>();
        }
        if (values_it != params.end()) {
            if (values_it->is_object()) {
                if (!source_slot.empty()) {
                    return fail_with_recorded(fail(caliper_codes::kCommandInvalidArgs,
                                                   "Supply only one of source, buffer, or values.", "args"));
                }
                if (values_it->size() != 1 || !values_it->contains("source") || !(*values_it)["source"].is_string() ||
                    (*values_it)["source"].get_ref<const std::string&>().empty()) {
                    return fail_with_recorded(fail(caliper_codes::kCommandInvalidArgs,
                                                   "A values source reference must be {\"source\": \"<slot>\"}.",
                                                   "args.values"));
                }
                source_slot = (*values_it)["source"].get<std::string>();
            } else if (values_it->is_array()) {
                has_values_array = true;
            } else {
                return fail_with_recorded(fail(caliper_codes::kCommandInvalidArgs,
                                               "values must be a number array or {\"source\": \"<slot>\"}.",
                                               "args.values"));
            }
        }

        const int input_kinds = int(input_buffer != nullptr) + int(!source_slot.empty()) + int(has_values_array);
        if (input_kinds != 1) {
            return fail_with_recorded(fail(
                caliper_codes::kCommandInvalidArgs,
                "Supply exactly one of values, source, or a binary buffer for run.eval.",
                "args"));
        }

        auto raw = std::make_shared<std::vector<std::uint8_t>>();
        std::vector<std::int64_t> inferred_shape;
        std::size_t numel = 0;

        if (input_buffer) {
            if (Error e = validate_f32_buffer(*input_buffer, kEvalInputElementsMax, "args.buffer")) {
                return fail_with_recorded(std::move(e), json{{"buffer_bytes", input_buffer->size()}});
            }
            numel = input_buffer->size() / sizeof(float);
            inferred_shape = {static_cast<std::int64_t>(numel)};
            // Reuse caller's immutable buffer directly without copying megabytes.
            raw = std::const_pointer_cast<std::vector<std::uint8_t>>(input_buffer);
            recorded_args = json{{"buffer_bytes", input_buffer->size()}};
        } else if (!source_slot.empty()) {
            recorded_args = json{{"source", source_slot}};
            if (!source_ctx) {
                return fail_with_recorded(
                    fail(caliper_codes::kResolveUnavailable,
                         "This session cannot resolve source slots for run.eval.", "args.source"),
                    recorded_args);
            }
            TensorResult tr = resolve_source_tensor(
                source_ctx->blueprint, source_slot, source_ctx->store, source_ctx->limits, source_ctx->sources,
                source_ctx->chain, context.invocation.source_panel);
            if (tr.error) return fail_with_recorded(std::move(tr.error), recorded_args);
            if (Error e = tensor_to_f32_bytes(tr.tensor, kEvalInputElementsMax, "args.source", raw.get(), &inferred_shape)) {
                return fail_with_recorded(std::move(e), recorded_args);
            }
            numel = raw->size() / sizeof(float);
        } else {
            const json& values = *values_it;
            if (values.empty() || values.size() > kEvalInputElementsMax) {
                return fail_with_recorded(
                    fail(caliper_codes::kCommandInvalidArgs,
                         "Supply a non-empty values array of at most " + std::to_string(kEvalInputElementsMax) +
                             " finite numbers.",
                         "args.values"),
                    json{{"values_count", values.size()}});
            }
            numel = values.size();
            inferred_shape = {static_cast<std::int64_t>(numel)};
            if (numel > 64) {
                recorded_args = json{{"values_count", numel}};
            }
            raw->reserve(numel * sizeof(float));
            static_assert(sizeof(float) == sizeof(std::uint32_t), "IEEE-754 float32 expected");
            for (const auto& entry : values) {
                if (!entry.is_number()) {
                    return fail_with_recorded(
                        fail(caliper_codes::kCommandInvalidArgs, "values entries must be finite numbers.", "args.values"),
                        recorded_args);
                }
                const double d = entry.get<double>();
                if (!std::isfinite(d) || std::fabs(d) > static_cast<double>(std::numeric_limits<float>::max())) {
                    return fail_with_recorded(
                        fail(caliper_codes::kCommandInvalidArgs, "values entries must fit finite float32.", "args.values"),
                        recorded_args);
                }
                const float f = static_cast<float>(d);
                if (!std::isfinite(f)) {
                    return fail_with_recorded(
                        fail(caliper_codes::kCommandInvalidArgs, "values entries must fit finite float32.", "args.values"),
                        recorded_args);
                }
                std::uint32_t bits = 0;
                std::memcpy(&bits, &f, sizeof(float));
                raw->push_back(static_cast<std::uint8_t>(bits & 0xffu));
                raw->push_back(static_cast<std::uint8_t>((bits >> 8) & 0xffu));
                raw->push_back(static_cast<std::uint8_t>((bits >> 16) & 0xffu));
                raw->push_back(static_cast<std::uint8_t>((bits >> 24) & 0xffu));
            }
        }

        std::vector<std::int64_t> resolved_dims;
        json resolved_shape = json::array();
        const auto shape_it = params.find("shape");
        if (shape_it != params.end()) {
            if (!shape_it->is_array() || shape_it->empty() || shape_it->size() > kEvalInputRankMax) {
                return fail_with_recorded(
                    fail(caliper_codes::kCommandInvalidArgs,
                         "shape must hold 1 to " + std::to_string(kEvalInputRankMax) + " positive integers.",
                         "args.shape"),
                    recorded_args);
            }
            std::uint64_t shape_numel = 1;
            for (const auto& dim : *shape_it) {
                if (!dim.is_number_integer()) {
                    return fail_with_recorded(
                        fail(caliper_codes::kCommandInvalidArgs, "shape entries must be positive integers.", "args.shape"),
                        recorded_args);
                }
                std::uint64_t d = 0;
                if (dim.is_number_unsigned()) {
                    d = dim.get<std::uint64_t>();
                } else {
                    const std::int64_t signed_d = dim.get<std::int64_t>();
                    if (signed_d < 1) {
                        return fail_with_recorded(
                            fail(caliper_codes::kCommandInvalidArgs, "shape entries must be positive integers.", "args.shape"),
                            recorded_args);
                    }
                    d = static_cast<std::uint64_t>(signed_d);
                }
                if (d < 1 || d > kEvalInputElementsMax || d > kEvalInputElementsMax / shape_numel) {
                    return fail_with_recorded(
                        fail(caliper_codes::kCommandInvalidArgs,
                             "shape product must be between 1 and " + std::to_string(kEvalInputElementsMax) + ".",
                             "args.shape"),
                        recorded_args);
                }
                shape_numel *= d;
                resolved_dims.push_back(static_cast<std::int64_t>(d));
                resolved_shape.push_back(static_cast<std::int64_t>(d));
            }
            if (shape_numel != numel) {
                return fail_with_recorded(
                    fail(caliper_codes::kCommandInvalidArgs,
                         "shape product must equal the element count (" + std::to_string(numel) + ").", "args.shape"),
                    recorded_args);
            }
        } else {
            if (inferred_shape.size() > kEvalInputRankMax) {
                return fail_with_recorded(
                    fail(caliper_codes::kCommandInvalidArgs,
                         "Tensor rank exceeds maximum of " + std::to_string(kEvalInputRankMax) + ".", "args.shape"),
                    recorded_args);
            }
            resolved_dims = inferred_shape;
            for (std::int64_t d : resolved_dims)
                resolved_shape.push_back(d);
        }

        if (recorded_args.is_object()) {
            recorded_args["shape"] = resolved_shape;
            recorded_args.update(reply_options);
        }
        if (scores || full_occlusion) {
            const auto rows = evaluation_rows(reply_options, resolved_dims);
            if (full_occlusion) {
                const auto& spec = (*expand_it)["occlude"];
                if (resolved_dims.size() != 4 || resolved_dims[0] != 1 || !rows ||
                    !spec.is_object() || spec.size() != 3 ||
                    !spec.contains("fill") || !spec["fill"].is_number() ||
                    !std::isfinite(spec["fill"].get<double>()) ||
                    spec["stride"] > std::max(resolved_dims[2], resolved_dims[3])) {
                    return fail_with_recorded(
                        fail(caliper_codes::kCommandInvalidArgs,
                             "Full occlusion requires one image and valid size, stride and fill.", "args.expand"),
                        recorded_args);
                }
                if (*rows > kEvalInputElementsMax / numel) {
                    return fail_with_recorded(
                        fail(caliper_codes::kCommandInvalidArgs, "The expansion exceeds the evaluation element limit.",
                             "args.expand"),
                        recorded_args);
                }
            }
            if (rows && *rows > kEvalReplyRowsMax) {
                return fail_with_recorded(
                    fail(caliper_codes::kCommandInvalidArgs,
                         "This evaluation asks for " + grouped(*rows) + " rows. The limit is " +
                             grouped(kEvalReplyRowsMax) + ".",
                         "args"),
                    recorded_args);
            }
        }

        if (numel > kEvalB64ElementsMax) {
            params = json{{"shape", std::move(resolved_shape)}, {"section", "input"}};
            binary_payload.shape = std::move(resolved_dims);
            binary_payload.bytes = raw;
        } else {
            constexpr std::size_t kEvalChunkRawBytes = (CALIPER_NET_INTERPRET_STRING_MAX / 4) * 3;
            json chunks = json::array();
            for (std::size_t offset = 0; offset < raw->size(); offset += kEvalChunkRawBytes) {
                const std::size_t len = std::min(kEvalChunkRawBytes, raw->size() - offset);
                chunks.push_back(encode_base64(raw->data() + offset, len));
            }
            params = json{{"shape", std::move(resolved_shape)}, {"data_b64", std::move(chunks)}};
        }
        params.update(reply_options);
    }
    for (const auto* key : {"prompt", "clean_prompt", "corrupted_prompt"}) {
        const auto it = params.find(key);
        if (it == params.end()) continue;
        if (!it->is_string())
            return CommandOutput::fail(
                fail(caliper_codes::kCommandInvalidArgs, "The prompt must be text.", std::string("args.") + key));
        const auto& text = it->get_ref<const std::string&>();
        if (text.empty() || text.size() > CALIPER_NET_INTERPRET_STRING_MAX || text.find('\0') != std::string::npos)
            return CommandOutput::fail(fail(caliper_codes::kCommandInvalidArgs,
                "Use a nonempty UTF-8 prompt without NUL and at most " +
                    std::to_string(CALIPER_NET_INTERPRET_STRING_MAX) + " bytes.", std::string("args.") + key));
    }
    try {
        if (params.dump().size() > CALIPER_NET_INTERPRET_MAX_BYTES)
            return fail_with_recorded(
                fail(caliper_codes::kCommandInvalidArgs, "Reduce the interpretation request to 256 KiB."),
                recorded_args);
    } catch (const json::exception&) {
        return fail_with_recorded(
            fail(caliper_codes::kCommandInvalidArgs, "The interpretation request must contain valid UTF-8."),
            recorded_args);
    }
    // The session supplies a source context even for inline values. Recheck
    // the original registration after resolution, just before dispatch.
    if (source_ctx && !request && name == "run.eval" && params.contains("expand") && params["reply"] == "full") {
        const auto source = evaluation_source(source_ctx->sources);
        const auto& lane = params.at("key").get_ref<const std::string&>();
        if (!source || !source->route(lane).supported)
            return fail_with_recorded(fail(caliper_codes::kProgramResourcesUnavailable, kLiveEvaluationUnsupported),
                                      recorded_args);
        if (!source->admits(context.invocation, lane))
            return fail_with_recorded(fail(caliper_codes::kInterpretRefused, "The evaluation is no longer active."),
                                      recorded_args);
    }
    auto output = (binary_payload.bytes && !binary_payload.bytes->empty())
        ? control->interpret_with_binary(name, params, request, binary_payload)
        : control->interpret(name, params, request);
    if (!recorded_args.is_null()) output.recorded_args = std::move(recorded_args);
    if (request) output.no_effect = true;
    return output;
}

CommandOutput intervene_command(const CommandContext& context, RunControl* control,
                                const CommandSourceContext* source_ctx) {
    const std::string& name = context.invocation.name;
    if (!control)
        return CommandOutput::fail(fail(caliper_codes::kCommandNotAvailable,
                                        "Intervention commands act on the script that " +
                                            std::string(caliper_names::kProductAppTitle) +
                                            " is attached to, and this session has no app with a script.",
                                        name));
    try {
        const json& args = context.invocation.args;
        if (name == "intervene.points") return points(args, *control);
        if (name == "intervene.list") return list(*control);
        if (name == "intervene.set") return set(context, *control, source_ctx);
        if (name == "intervene.clear") return clear(args, *control);
        return CommandOutput::fail(
            fail(caliper_codes::kCommandUnknown, "This is not an intervention command.", name));
    } catch (const std::exception& e) {
        return CommandOutput::fail(fail(kRunRefused, std::string("The request could not be sent: ") + e.what(), name));
    }
}

}  // namespace caliper_builder
