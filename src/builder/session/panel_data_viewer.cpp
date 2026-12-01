// panel_data_viewer.cpp: what panel.data gives the browser's blueprint page for
// the instances of pieces on a scene panel and for a control of the layout
// (panel_data.h). Both are reads: the page draws the programs with its
// WebAssembly views and shows each control with its state, and nothing here
// changes the session.
#include "caliper_codes.gen.h"

#include <caliper_builder/session/panel_data.h>

#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/programs/sandbox.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/run_control.h>
#include <caliper_builder/session/values.h>
#include <caliper_builder/blueprint/state.h>
#include <caliper_builder/text/bound_text.h>
#include "names_gen.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace caliper_builder {

namespace {

using nlohmann::json;

const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64(const std::uint8_t* p, std::size_t n) {
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    std::size_t i = 0;
    for (; i + 2 < n; i += 3) {
        const std::uint32_t v = (std::uint32_t(p[i]) << 16) | (std::uint32_t(p[i + 1]) << 8) | p[i + 2];
        out += kB64[(v >> 18) & 63];
        out += kB64[(v >> 12) & 63];
        out += kB64[(v >> 6) & 63];
        out += kB64[v & 63];
    }
    if (i + 1 == n) {
        const std::uint32_t v = std::uint32_t(p[i]) << 16;
        out += kB64[(v >> 18) & 63];
        out += kB64[(v >> 12) & 63];
        out += "==";
    } else if (i + 2 == n) {
        const std::uint32_t v = (std::uint32_t(p[i]) << 16) | (std::uint32_t(p[i + 1]) << 8);
        out += kB64[(v >> 18) & 63];
        out += kB64[(v >> 12) & 63];
        out += kB64[(v >> 6) & 63];
        out += '=';
    }
    return out;
}

// FNV-1a over text, for the digest that goes into the panel's version.
void mix(std::uint64_t* h, const std::string& s) {
    for (unsigned char c : s) {
        *h ^= c;
        *h *= 1099511628211ull;
    }
    *h ^= 0xff;
    *h *= 1099511628211ull;
}

std::uint32_t line_count(const std::string& t) {
    const std::uint32_t n = std::uint32_t(std::count(t.begin(), t.end(), '\n'));
    return t.empty() || t.back() == '\n' ? n : n + 1;
}

// The value of a reference now: the cursor's fields from the history, else
// the session's values, else its default.
json read_reference(const blueprint::Reference& r, const ViewerInputs& in,
                    const blueprint::Blueprint* shown = nullptr, const RunState* run = nullptr) {
    if (r.kind == blueprint::Reference::Kind::control && shown) {
        const blueprint::Control* control = shown->find_control(r.target);
        const auto target = control ? blueprint::parse_control_target(control->bind) : std::nullopt;
        if (target && target->kind == blueprint::ControlTarget::Kind::param) {
            if (!run || !run->attached || r.field) return r.fallback;
            for (const auto& param : run->params)
                if (param.name == target->name)
                    return param.pending.is_null() ? param.value : param.pending;
            return r.fallback;
        }
    }
    if (r.kind == blueprint::Reference::Kind::state && r.target == blueprint::kCursorState && in.history) {
        const CursorState cur = in.history->cursor();
        const std::string f = r.field.value_or("step");
        if (f == "first") return cur.first;
        if (f == "latest") return cur.latest;
        if (f == "step") return cur.step;
    }
    return in.values ? in.values->value(r) : r.fallback;
}

json error_json(const std::string& code, const std::string& message) {
    return {{"code", code}, {"message", message}};
}

constexpr std::size_t kUiResourceElementsMax = 4096;

struct UiFieldShape {
    std::uint32_t components = 0;
    char kind = 'f';   // 'f' f32, 'i' i32, 'u' u32
};

UiFieldShape ui_field_shape(const std::string& type) {
    if (type == "f32") return {1, 'f'};
    if (type == "i32") return {1, 'i'};
    if (type == "u32") return {1, 'u'};
    if (type == "vec2<f32>") return {2, 'f'};
    if (type == "vec4<f32>") return {4, 'f'};
    if (type == "vec2<u32>") return {2, 'u'};
    if (type == "vec4<u32>") return {4, 'u'};
    return {};
}

json decode_resource_scalar(const std::uint8_t* p, char kind) {
    if (kind == 'f') {
        float f = 0.0f;
        std::memcpy(&f, p, 4);
        return std::isfinite(f) ? json(static_cast<double>(f)) : json(nullptr);
    }
    if (kind == 'i') {
        std::int32_t i = 0;
        std::memcpy(&i, p, 4);
        return json(i);
    }
    std::uint32_t u = 0;
    std::memcpy(&u, p, 4);
    return json(u);
}

json decode_resource_field_value(const std::uint8_t* elem, std::uint32_t stride, const ResourceField& field) {
    const UiFieldShape shape = ui_field_shape(field.type);
    const std::uint64_t end = std::uint64_t(field.offset) + std::uint64_t(shape.components) * 4;
    if (shape.components == 0 || end > stride) return nullptr;
    if (shape.components == 1) return decode_resource_scalar(elem + field.offset, shape.kind);
    json arr = json::array();
    for (std::uint32_t c = 0; c < shape.components; ++c)
        arr.push_back(decode_resource_scalar(elem + field.offset + 4 * c, shape.kind));
    return arr;
}

json decode_ui_resource(const ResourceVersion& v, const std::vector<ResourceField>& fields) {
    json field_names = json::array();
    bool has_named_fields = false;
    for (const ResourceField& f : fields) {
        if (!f.name.empty()) {
            has_named_fields = true;
            field_names.push_back(f.name);
        }
    }

    json values = json::array();
    bool truncated = false;
    const std::vector<std::uint8_t>& bytes = *v.bytes;
    const bool is_narrow_u8 = v.elements.has_value() && fields.size() == 1 && fields[0].type == "u8";
    const bool is_narrow_u16 = v.elements.has_value() && fields.size() == 1 && fields[0].type == "u16";

    if (is_narrow_u8) {
        const std::uint64_t valid = std::min<std::uint64_t>(*v.elements, bytes.size());
        const std::uint64_t shown = std::min<std::uint64_t>(valid, kUiResourceElementsMax);
        truncated = valid > kUiResourceElementsMax;
        for (std::uint64_t i = 0; i < shown; ++i) values.push_back(static_cast<std::uint32_t>(bytes[static_cast<std::size_t>(i)]));
    } else if (is_narrow_u16) {
        const std::uint64_t valid = std::min<std::uint64_t>(*v.elements, bytes.size() / 2);
        const std::uint64_t shown = std::min<std::uint64_t>(valid, kUiResourceElementsMax);
        truncated = valid > kUiResourceElementsMax;
        for (std::uint64_t i = 0; i < shown; ++i) {
            std::uint16_t u = 0;
            std::memcpy(&u, bytes.data() + static_cast<std::size_t>(i * 2), 2);
            values.push_back(static_cast<std::uint32_t>(u));
        }
    } else if (v.stride > 0) {
        const std::uint64_t max_from_bytes = bytes.size() / v.stride;
        const std::uint64_t valid = std::min<std::uint64_t>(v.count, max_from_bytes);
        const std::uint64_t shown = std::min<std::uint64_t>(valid, kUiResourceElementsMax);
        truncated = valid > kUiResourceElementsMax;
        for (std::uint64_t i = 0; i < shown; ++i) {
            const std::uint8_t* elem = bytes.data() + static_cast<std::size_t>(i * v.stride);
            if (has_named_fields) {
                json obj = json::object();
                for (const ResourceField& f : fields) {
                    if (f.name.empty()) continue;
                    obj[f.name] = decode_resource_field_value(elem, v.stride, f);
                }
                values.push_back(std::move(obj));
            } else if (!fields.empty()) {
                values.push_back(decode_resource_field_value(elem, v.stride, fields[0]));
            } else if (v.stride == 4) {
                values.push_back(decode_resource_scalar(elem, 'f'));
            } else {
                json words = json::array();
                for (std::uint32_t w = 0; w + 4 <= v.stride; w += 4) words.push_back(decode_resource_scalar(elem + w, 'f'));
                values.push_back(std::move(words));
            }
        }
    }

    return {{"step", v.step},
            {"count", v.elements ? *v.elements : v.count},
            {"stride", v.stride},
            {"width", v.width},
            {"height", v.height},
            {"fields", std::move(field_names)},
            {"values", std::move(values)},
            {"truncated", truncated}};
}

}  // namespace

json viewer_programs(const blueprint::Blueprint& blueprint, const std::string& panel_id, const ViewerInputs& in, std::string* digest) {
    namespace pg = programs;
    json out = json::array();
    std::uint64_t h = 1469598103934665603ull;
    std::uint64_t bytes = 0;
    // The step whose resources the panel shows: the newest while the cursor
    // is live, else the cursor's, as the app's scene panels draw them.
    std::int64_t step = std::numeric_limits<std::int64_t>::max();
    if (in.history) {
        const CursorState cur = in.history->cursor();
        if (!cur.live) step = cur.step;
    }
    const blueprint::Panel* panel = blueprint.find_panel(panel_id);
    const bool is_ui_panel = panel && panel->primitive == blueprint::Primitive::ui;
    for (const blueprint::Program& p : blueprint.programs) {
        if (!p.piece || p.panel.value_or("") != panel_id) continue;
        const blueprint::PieceRef& ref = *p.piece;
        if (is_ui_panel && in.library) {
            const FoundPiece probe =
                find_piece(*in.library, in.workspace, blueprint, ref.from, ref.name, ref.version);
            if (!probe.error && probe.piece.ui && !probe.piece.draw) continue;
        }
        json item = {{"id", p.id},
                     {"title", p.title ? json(*p.title) : json(nullptr)},
                     {"piece", {{"name", ref.name}, {"version", ref.version}, {"from", blueprint::piece_from_name(ref.from)}}},
                     {"state", "ready"},
                     {"error", nullptr},
                     {"instance", nullptr},
                     {"resources", json::array()}};
        auto refuse = [&](const std::string& state, const std::string& code, const std::string& message) {
            item["state"] = state;
            item["error"] = error_json(code, message);
            mix(&h, p.id + " " + state + " " + code);
            out.push_back(std::move(item));
        };
        if (out.size() >= kViewerProgramsMax) break;
        const std::string pin = ref.name + "@" + std::to_string(ref.version);
        if (ref.hash.empty()) {
            refuse("refused", caliper_codes::kBlueprintMissingKey, pin_without_hash_message(ref));
            continue;
        }
        // The pinned piece from the library, this workspace or the blueprint, by
        // its name and version only: the page never names a file.
        const FoundPiece f = in.library ? resolve_blueprint_pin(*in.library, in.workspace, blueprint, ref) : FoundPiece{};
        if (!in.library || f.error) {
            refuse("refused", f.error ? f.error.code : std::string(pg::kPieceMissing),
                   f.error ? f.error.message : "The piece " + pin + " is not available here.");
            continue;
        }
        // The hash of the text that goes out, as the app checks it before it
        // sends an instance to the script.
        const std::string hash = pg::piece_hash(f.piece);
        if (hash != ref.hash) {
            refuse("refused", pg::kPieceHashMismatch,
                   "The piece " + pin + " has the hash " + hash + ", and the program " + p.id + " pins " + ref.hash + ".");
            continue;
        }
        // A program of a foreign blueprint stays in review in the browser too: its
        // files never leave the app until a person reviews its hash.
        if (blueprint.provenance.foreign) {
            const std::string hex = hash.compare(0, 7, "sha256:") == 0 ? hash.substr(7) : hash;
            const pg::Verdict v = pg::check_provenance(blueprint.provenance, blueprint::program_target(p), hex);
            if (!v.ok()) {
                refuse("review", caliper_codes::kProgramNeedsReview, v.message);
                continue;
            }
        }
        if (!f.piece.draw) {
            refuse("refused", pg::kPieceBadManifest, "The piece " + pin + " has no draw half.");
            continue;
        }
        const pg::Resolved resolved = pg::resolve_imports(f.piece);
        if (!resolved.verdict.ok()) {
            refuse("refused", resolved.verdict.code, resolved.verdict.message);
            continue;
        }
        const std::string manifest = pg::canonical_manifest(f.piece);
        json manifest_json = json::parse(manifest, nullptr, false);
        if (manifest.empty() || manifest_json.is_discarded()) {
            refuse("refused", pg::kProgramNotBuilt, "The manifest of the piece " + pin + " has no canonical form yet.");
            continue;
        }
        auto file = [&](const char* name) {
            auto it = resolved.files.find(name);
            return it == resolved.files.end() ? std::string() : it->second;
        };
        // The instance form of PROGRAM set that the app sends a script, with
        // the params' values of now.
        json params = json::object();
        for (const auto& [name, place] : p.params) {
            double v = 0;
            if (!blueprint::is_reference(place)) {
                v = std::get<double>(place);
            } else {
                const blueprint::Reference& r = std::get<blueprint::Reference>(place);
                const json now = read_reference(r, in);
                if (now.is_number() && std::isfinite(now.get<double>())) v = now.get<double>();
                else if (now.is_boolean()) v = now.get<bool>() ? 1.0 : 0.0;
                else if (r.fallback.is_number()) v = r.fallback.get<double>();
                else if (r.fallback.is_boolean()) v = r.fallback.get<bool>() ? 1.0 : 0.0;
            }
            params[name] = v;
        }
        const std::string common_file = file("common.wgsl");
        json segments = json::array();
        for (const pg::Segment& seg : resolved.lib_segments)
            segments.push_back({{"part", seg.part}, {"first_line", seg.first_line}, {"lines", seg.lines}});
        if (!common_file.empty())
            segments.push_back({{"part", "common.wgsl"},
                                {"first_line", line_count(resolved.lib_text) + 1},
                                {"lines", line_count(common_file)}});
        json bind = json::object();
        for (const auto& [input, binding] : p.bind) bind[input] = binding;
        json inst = {{"op", "set"},
                     {"id", p.id},
                     {"piece", {{"name", ref.name}, {"version", ref.version}, {"hash", ref.hash},
                                {"from", blueprint::piece_from_name(ref.from)}}},
                     {"manifest", std::move(manifest_json)},
                     {"bind", std::move(bind)},
                     {"params", params},
                     {"panel", panel_id},
                     {"segments", std::move(segments)},
                     {"common", resolved.lib_text + common_file},
                     {"draw", file("draw.wgsl")}};
        // The derive half goes too, because the pin's hash covers it; the
        // page's module checks that hash before it draws.
        if (f.piece.derive) inst["derive"] = file("derive.wgsl");
        item["instance"] = std::move(inst);
        item["params"] = params;
        mix(&h, p.id + " " + hash + " " + params.dump());
        // The newest kept version of each published resource at the step.
        if (in.history)
            for (const blueprint::Resource& r : f.piece.resources) {
                if (!r.publish) continue;
                const std::optional<ResourceVersion> v = in.history->resource_at(p.id + "/" + r.id, step);
                if (!v || !v->bytes) continue;
                if (bytes + v->nbytes() > kViewerResourceBytesMax) {
                    item["bounds"] = "resources cut at " + std::to_string(kViewerResourceBytesMax) + " bytes";
                    break;
                }
                bytes += v->nbytes();
                item["resources"].push_back({{"resource", r.id},
                                             {"step", v->step},
                                             {"version", std::to_string(v->serial)},
                                             {"count", v->count},
                                             {"stride", v->stride},
                                             {"width", v->width},
                                             {"height", v->height},
                                             {"format", v->format},
                                             {"elements", v->elements ? json(*v->elements) : json(nullptr)},
                                             {"base64", base64(v->bytes->data(), v->bytes->size())}});
                mix(&h, r.id + " " + std::to_string(v->step) + " " + std::to_string(v->serial));
            }
        out.push_back(std::move(item));
    }
    if (digest) {
        static const char kHex[] = "0123456789abcdef";
        std::string d(16, '0');
        for (int i = 15; i >= 0; --i, h >>= 4) d[std::size_t(i)] = kHex[h & 15];
        *digest = d;
    }
    return out;
}

json viewer_ui_piece(const blueprint::Blueprint& blueprint, const std::string& panel_id, const ViewerInputs& in,
                     std::string* digest) {
    namespace pg = programs;
    std::uint64_t h = 1469598103934665603ull;
    auto finish_digest = [&]() {
        if (!digest) return;
        static const char kHex[] = "0123456789abcdef";
        std::string d(16, '0');
        for (int i = 15; i >= 0; --i, h >>= 4) d[std::size_t(i)] = kHex[h & 15];
        *digest = d;
    };
    const blueprint::Program* prog = nullptr;
    const blueprint::Program* first_match = nullptr;
    for (const blueprint::Program& p : blueprint.programs) {
        if (!p.piece || p.panel.value_or("") != panel_id) continue;
        if (!first_match) first_match = &p;
        if (in.library) {
            const FoundPiece probe =
                find_piece(*in.library, in.workspace, blueprint, p.piece->from, p.piece->name, p.piece->version);
            if (!probe.error && probe.piece.ui) {
                prog = &p;
                break;
            }
        }
    }
    if (!prog) prog = first_match;
    if (!prog) {
        mix(&h, "ui.none");
        finish_digest();
        return nullptr;
    }
    const blueprint::PieceRef& ref = *prog->piece;
    json item = {{"id", prog->id},
                 {"title", prog->title ? json(*prog->title) : json(nullptr)},
                 {"piece",
                  {{"name", ref.name},
                   {"version", ref.version},
                   {"from", blueprint::piece_from_name(ref.from)},
                   {"hash", ref.hash}}},
                 {"state", "ready"},
                 {"error", nullptr},
                 {"frame_ms", blueprint::piece_limits::kFrameMsDefault},
                 {"params", json::object()},
                 {"source", ""},
                 {"resources", json::object()},
                 {"selections", json::object()}};
    auto refuse = [&](const std::string& state, const std::string& code, const std::string& message,
                      int line = 0) -> json {
        item["state"] = state;
        item["error"] = {{"code", code}, {"message", message}, {"line", line}};
        item["source"] = "";
        item["resources"] = json::object();
        item["selections"] = json::object();
        mix(&h, prog->id + " " + state + " " + code + " " + message);
        finish_digest();
        return item;
    };
    const std::string pin = ref.name + "@" + std::to_string(ref.version);
    if (ref.hash.empty()) {
        return refuse("refused", caliper_codes::kBlueprintMissingKey, pin_without_hash_message(ref));
    }
    const FoundPiece f = in.library ? resolve_blueprint_pin(*in.library, in.workspace, blueprint, ref) : FoundPiece{};
    if (!in.library || f.error) {
        return refuse("refused", f.error ? f.error.code : std::string(pg::kPieceMissing),
                      f.error ? f.error.message : "The piece " + pin + " is not available here.");
    }
    const std::string hash = pg::piece_hash(f.piece);
    if (hash != ref.hash) {
        return refuse("refused", pg::kPieceHashMismatch,
                      "The piece " + pin + " has the hash " + hash + ", and the program " + prog->id + " pins " +
                          ref.hash + ".");
    }
    if (blueprint.provenance.foreign) {
        const std::string hex = hash.compare(0, 7, "sha256:") == 0 ? hash.substr(7) : hash;
        const pg::Verdict v = pg::check_provenance(blueprint.provenance, blueprint::program_target(*prog), hex);
        if (!v.ok()) {
            return refuse("review", caliper_codes::kProgramNeedsReview, v.message);
        }
    }
    if (!f.piece.ui) {
        return refuse("refused", pg::kPieceBadManifest, "The piece " + pin + " has no UI script.");
    }
    const auto ui_it = f.piece.files.find("ui.luau");
    if (ui_it == f.piece.files.end() || ui_it->second.empty()) {
        return refuse("refused", pg::kPieceBadManifest, "The piece " + pin + " has no ui.luau file.");
    }
    const double frame_ms = f.piece.ui->frame_ms.value_or(blueprint::piece_limits::kFrameMsDefault);
    json params = json::object();
    for (const blueprint::PieceParam& pp : f.piece.params) params[pp.name] = pp.default_value;
    for (const auto& [name, place] : prog->params) {
        double v = 0;
        if (!blueprint::is_reference(place)) {
            v = std::get<double>(place);
        } else {
            const blueprint::Reference& r = std::get<blueprint::Reference>(place);
            const json now = read_reference(r, in);
            if (now.is_number() && std::isfinite(now.get<double>())) v = now.get<double>();
            else if (now.is_boolean()) v = now.get<bool>() ? 1.0 : 0.0;
            else if (r.fallback.is_number()) v = r.fallback.get<double>();
            else if (r.fallback.is_boolean()) v = r.fallback.get<bool>() ? 1.0 : 0.0;
        }
        params[name] = v;
    }
    json resources = json::object();
    if (in.history) {
        std::int64_t step = std::numeric_limits<std::int64_t>::max();
        const CursorState cur = in.history->cursor();
        if (!cur.live) step = cur.step;
        std::uint64_t resource_bytes = 0;
        for (const KeptResource& kr : in.history->kept_resources()) {
            const std::optional<ResourceVersion> v = in.history->resource_at(kr.key, step);
            if (!v || !v->bytes) continue;
            if (resource_bytes + v->nbytes() > kViewerResourceBytesMax) continue;
            resource_bytes += v->nbytes();
            const json decoded = decode_ui_resource(*v, kr.fields);
            mix(&h, "res " + kr.key + " " + std::to_string(v->step) + " " + std::to_string(v->serial));

            resources[kr.key] = decoded;

            const std::size_t slash = kr.key.find('/');
            if (slash != std::string::npos && kr.key.compare(0, slash, prog->id) == 0 && slash + 1 < kr.key.size()) {
                resources[kr.key.substr(slash + 1)] = decoded;
            }

            const std::string bind_target = "program:" + kr.key;
            for (const auto& [slot_name, binding] : prog->bind) {
                if (binding == bind_target) {
                    resources[slot_name] = decoded;
                }
            }
        }
    }

    json selections = json::object();
    if (in.values) {
        for (const blueprint::Panel& p : blueprint.panels) {
            if (const std::optional<PickFields> pick = in.values->last_pick(p.id)) {
                json pj = pick_fields_json(*pick);
                mix(&h, "sel " + p.id + " " + pj.dump());
                selections[p.id] = std::move(pj);
            }
        }
    }

    item["frame_ms"] = frame_ms;
    item["params"] = params;
    item["source"] = ui_it->second;
    item["resources"] = std::move(resources);
    item["selections"] = std::move(selections);
    mix(&h, prog->id + " " + hash + " " + std::to_string(frame_ms) + " " + params.dump() + " " + ui_it->second);
    finish_digest();
    return item;
}

json control_data_result(const blueprint::Blueprint& blueprint, const blueprint::Control& c, const ViewerInputs& in, RunControl* run,
                         const std::string& version) {
    using T = blueprint::ControlTarget::Kind;
    const std::optional<blueprint::ControlTarget> t = blueprint::parse_control_target(c.bind);
    json d = {{"id", c.id},
              {"kind", blueprint::control_kind_name(c.kind)},
              {"title", c.title.value_or(c.id)},
              {"bind", c.bind},
              {"value", nullptr},
              {"text", ""},
              {"enabled", false},
              {"why", ""}};
    const RunState st = run ? run->state() : RunState{};
    // What the viewer sees and may not change: every control acts on the
    // run or on the app's values, and the viewer origin only reads.
    d["why"] = std::string(caliper_names::kProductWebTitle) + " only reads: use " +
               std::string(caliper_names::kProductAppTitle) + " to change this control.";
    if (t && (t->kind == T::intervene || t->kind == T::param || t->kind == T::action || t->kind == T::run_pause)) {
        if (!run || !st.attached) d["why"] = "No script is attached.";
    }
    if (t && t->kind == T::intervene) {
        bool on = false;
        std::string text = "ablate " + t->name;
        if (run && st.attached)
            for (const Intervention& i : run->interventions())
                if (i.point == t->name && i.op == "ablate" && i.state != "ended") {
                    on = true;
                    if (i.state == "active" && i.since_step) text += "  \xC2\xB7 since step " + std::to_string(*i.since_step);
                    else text += "  \xC2\xB7 at the next step";
                    break;
                }
        d["value"] = on;
        d["text"] = text;
    } else if (t && t->kind == T::param) {
        for (const RunParam& p : st.params)
            if (p.name == t->name) d["value"] = p.pending.is_null() ? p.value : p.pending;
        d["text"] = t->name;
    } else if (t && (t->kind == T::action || t->kind == T::run_pause)) {
        d["text"] = t->kind == T::run_pause ? (st.state == "paused" ? "Resume" : "Pause") : c.title.value_or(t->name);
    } else if (t && t->kind == T::cursor) {
        if (in.history) {
            const CursorState cur = in.history->cursor();
            d["value"] = {{"step", cur.step}, {"first", cur.first}, {"latest", cur.latest}, {"live", cur.live}};
        }
    } else if (c.kind == blueprint::ControlKind::readout) {
        if (c.options.bound_text) {
            const blueprint::BoundText& bt = *c.options.bound_text;
            std::vector<std::string> names;
            std::map<std::string, json> values;
            for (const auto& [name, field] : bt.fields) {
                names.push_back(name);
                values[name] = std::holds_alternative<blueprint::Reference>(field)
                                   ? read_reference(std::get<blueprint::Reference>(field), in, &blueprint, &st)
                                   : json(std::get<std::string>(field));
            }
            text::ParsedText parsed;
            const Error e = text::parse_bound_text(bt.format, names, &parsed);
            d["text"] = e ? bt.format : text::format_bound_text(parsed, values);
        }
        if (run && (c.bind == "param:output.status" || c.id == "trace_status")) {
            const json prog = run->progress_state();
            if (prog.is_object()) {
                d["progress"] = prog;
                const std::string live = format_progress_status(prog);
                if (!live.empty()) d["text"] = live;
            }
        }
        d["why"] = "";
    } else {
        // A control bound to `value` or to a state: the session's value, else its start.
        json v = in.values ? in.values->control_value(c.id) : json();
        if (v.is_null() && t && t->kind == T::state)
            for (const blueprint::StateVar& s : blueprint.states)
                if (s.id == t->name) v = blueprint::state_initial_value(s);
        if (v.is_null()) v = c.options.value ? json(*c.options.value) : c.options.value_other;
        if (v.is_null() && c.kind == blueprint::ControlKind::toggle) v = false;
        if (v.is_null() && (c.kind == blueprint::ControlKind::picker || c.kind == blueprint::ControlKind::segmented) &&
            !c.options.choices.empty())
            v = c.options.choices.front().value;
        d["value"] = v;
    }
    if (c.options.min) d["min"] = *c.options.min;
    if (c.options.max) d["max"] = *c.options.max;
    if (!c.options.choices.empty()) {
        json choices = json::array();
        for (const blueprint::Choice& ch : c.options.choices)
            choices.push_back({{"value", ch.value}, {"label", ch.label ? json(*ch.label) : json(nullptr)}});
        d["choices"] = std::move(choices);
    }
    return {{"panel", c.id},
            {"primitive", "control"},
            {"version", version},
            {"unchanged", false},
            {"error", nullptr},
            {"state", nullptr},
            {"bounds", json::array()},
            {"data", std::move(d)}};
}

}  // namespace caliper_builder
