// The resolved data of a panel written field by field for the browser module (panel_snapshot.h).
#include <caliper_builder/session/panel_snapshot.h>

#include "snapshot_reader.h"

#include <caliper_builder/blueprint/blueprint.h>

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <utility>

namespace caliper_builder {

using nlohmann::json;

namespace {

constexpr char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

bool little_endian() {
    const std::uint16_t one = 1;
    std::uint8_t first = 0;
    std::memcpy(&first, &one, 1);
    return first == 1;
}

// The elements' bytes in little-endian order: the tensor's own bytes on a little-endian host, each
// element's bytes reversed on another.
std::vector<std::uint8_t> little_endian_bytes(const TensorData& t) {
    std::vector<std::uint8_t> bytes(t.data(), t.data() + t.nbytes());
    const std::size_t width = dtype_size(t.dtype());
    if (!little_endian() && width > 1)
        for (std::size_t i = 0; i + width <= bytes.size(); i += width)
            for (std::size_t a = i, b = i + width - 1; a < b; ++a, --b) std::swap(bytes[a], bytes[b]);
    return bytes;
}

// A cell as JSON can carry it: a number that is not finite as the catalog spells it.
json cell_json(const json& c) {
    if (c.is_number_float()) {
        const double d = c.get<double>();
        if (std::isnan(d)) return "nan";
        if (std::isinf(d)) return d > 0 ? "inf" : "-inf";
        return c;
    }
    if (c.is_array()) {
        json out = json::array();
        for (const json& x : c) out.push_back(cell_json(x));
        return out;
    }
    if (c.is_object()) {
        json out = json::object();
        for (auto it = c.begin(); it != c.end(); ++it) out[it.key()] = cell_json(it.value());
        return out;
    }
    return c;
}

// Whether a cell holds a number that is not finite, so that cell_json() must rewrite it.
bool has_nonfinite(const json& c) {
    if (c.is_number_float()) return !std::isfinite(c.get<double>());
    if (c.is_array() || c.is_object())
        for (const json& x : c)
            if (has_nonfinite(x)) return true;
    return false;
}

json error_json(const Error& e) { return {{"code", e.code}, {"message", e.message}, {"where", e.where}}; }

const char* state_name(caliper::SourceState s) {
    switch (s) {
        case caliper::SourceState::ready: return "ready";
        case caliper::SourceState::pending: return "pending";
        case caliper::SourceState::unavailable: return "unavailable";
    }
    return "ready";
}

json slot_json(const SlotData& s) {
    json o = {{"slot", s.slot},
              {"index", s.index},
              {"binding", s.binding},
              {"source", s.source},
              {"column", s.column},
              {"kind", slot_kind_name(s.kind)},
              {"generation", s.generation},
              {"truncated", s.truncated},
              {"live_only", s.live_only}};
    if (s.step) o["step"] = *s.step;
    if (s.snapshot_step) o["snapshot_step"] = *s.snapshot_step;
    if (!s.evaluation_id.empty()) o["evaluation_id"] = s.evaluation_id;
    if (!s.parent_evaluation.empty()) o["parent_evaluation"] = s.parent_evaluation;
    if (s.tensor.valid() && s.tensor.sample_rate_hz() == 0) o["tensor"] = tensor_snapshot_json(s.tensor);
    if (s.steps.valid() && s.steps.sample_rate_hz() == 0) o["steps"] = tensor_snapshot_json(s.steps);
    json columns = json::array();
    for (const ColumnInfo& c : s.columns) columns.push_back(c.to_json());
    o["columns"] = std::move(columns);
    o["values"] = has_nonfinite(s.values) ? cell_json(s.values) : s.values;
    if (!s.geometry.empty()) {
        json g = json::object();
        for (const auto& [name, t] : s.geometry)
            if (t.sample_rate_hz() == 0) g[name] = tensor_snapshot_json(t);
        if (!g.empty()) o["geometry"] = std::move(g);
    }
    return o;
}

// The reads of the panel's slots, on top of the snapshot decoders' reads.
struct PanelReader : snapshot_internal::Reader {
    bool audio_sources(const json& panel, const std::string& path, PanelAudioSources* out) {
        const auto sources = panel.find("audio_sources");
        if (sources == panel.end()) return true;
        const std::string audio_path = path + ".audio_sources";
        if (!sources->is_object()) return fail(audio_path, "not an object");
        for (auto it = sources->begin(); it != sources->end(); ++it) {
            const auto& item = it.value();
            const std::string item_path = audio_path + "." + it.key();
            PanelAudioSource source;
            std::int64_t sample_rate = 0, channels = 0, frames = 0;
            if (!item.is_object()) return fail(item_path, "not an object");
            if (!str(item, "source", item_path, &source.source) || !str(item, "slot", item_path, &source.slot) ||
                !integer(item, "sample_rate", item_path, &sample_rate) ||
                !integer(item, "channels", item_path, &channels) || !integer(item, "frames", item_path, &frames) ||
                !number(item, "duration_s", item_path, &source.duration_s) ||
                !optional_integer(item, "step", item_path, &source.step) ||
                !integer(item, "generation", item_path, &source.generation))
                return false;
            if (source.slot.empty() || source.slot != it.key() || source.source.empty() ||
                sample_rate <= 0 || sample_rate > std::numeric_limits<std::uint32_t>::max() ||
                (channels != 1 && channels != 2) || frames <= 0 ||
                !std::isfinite(source.duration_s) || source.duration_s <= 0)
                return fail(item_path, "invalid audio source description");
            source.sample_rate = static_cast<std::uint32_t>(sample_rate);
            source.channels = static_cast<std::uint32_t>(channels);
            source.frames = static_cast<std::uint64_t>(frames);
            out->emplace(it.key(), std::move(source));
        }
        return true;
    }

    bool slot(const json& o, const std::string& path, SlotData* s) {
        if (!o.is_object()) return fail(path, "not an object");
        std::string kind;
        if (!str(o, "slot", path, &s->slot) || !integer(o, "index", path, &s->index) ||
            !str(o, "binding", path, &s->binding) || !str(o, "source", path, &s->source) ||
            !str(o, "column", path, &s->column) || !str(o, "kind", path, &kind) ||
            !integer(o, "generation", path, &s->generation) || !boolean(o, "truncated", path, &s->truncated) ||
            !boolean(o, "live_only", path, &s->live_only) || !optional_integer(o, "step", path, &s->step) ||
            !optional_integer(o, "snapshot_step", path, &s->snapshot_step) ||
            !optional_str(o, "evaluation_id", path, &s->evaluation_id) ||
            !optional_str(o, "parent_evaluation", path, &s->parent_evaluation) || !tensor(o, "tensor", path, &s->tensor) ||
            !tensor(o, "steps", path, &s->steps))
            return false;
        if (kind == slot_kind_name(SlotData::Kind::tensor)) s->kind = SlotData::Kind::tensor;
        else if (kind == slot_kind_name(SlotData::Kind::column)) s->kind = SlotData::Kind::column;
        else if (kind == slot_kind_name(SlotData::Kind::table)) s->kind = SlotData::Kind::table;
        else return fail(path + ".kind", "not tensor, column or table");
        const json* columns = field(o, "columns", path);
        if (!columns) return false;
        if (!columns->is_array()) return fail(path + ".columns", "not an array");
        for (std::size_t i = 0; i < columns->size(); ++i) {
            const std::string cp = path + ".columns[" + std::to_string(i) + "]";
            ColumnInfo c;
            if (!(*columns)[i].is_object()) return fail(cp, "not an object");
            if (!str((*columns)[i], "name", cp, &c.name) || !str((*columns)[i], "type", cp, &c.type)) return false;
            s->columns.push_back(std::move(c));
        }
        const json* values = field(o, "values", path);
        if (!values) return false;
        s->values = *values;
        if (const auto g = o.find("geometry"); g != o.end() && !g->is_null()) {
            if (!g->is_object()) return fail(path + ".geometry", "not an object");
            for (auto it = g->begin(); it != g->end(); ++it) {
                TensorData t;
                std::string w;
                if (!tensor_from_snapshot_json(it.value(), &t, &w)) return fail(path + ".geometry." + it.key(), w);
                s->geometry[it.key()] = std::move(t);
            }
        }
        return true;
    }

    bool slots(const json& o, const std::string& path, std::vector<SlotData>* out) {
        const json* list = field(o, "slots", path);
        if (!list) return false;
        if (!list->is_array()) return fail(path + ".slots", "not an array");
        out->reserve(list->size());
        for (std::size_t i = 0; i < list->size(); ++i) {
            SlotData s;
            if (!slot((*list)[i], path + ".slots[" + std::to_string(i) + "]", &s)) return false;
            out->push_back(std::move(s));
        }
        return true;
    }
};

}  // namespace

std::string snapshot_base64(const std::uint8_t* data, std::size_t size) {
    std::string out;
    out.reserve((size + 2) / 3 * 4);
    std::size_t i = 0;
    for (; i + 3 <= size; i += 3) {
        const std::uint32_t v = (std::uint32_t(data[i]) << 16) | (std::uint32_t(data[i + 1]) << 8) | data[i + 2];
        out.push_back(kAlphabet[(v >> 18) & 63]);
        out.push_back(kAlphabet[(v >> 12) & 63]);
        out.push_back(kAlphabet[(v >> 6) & 63]);
        out.push_back(kAlphabet[v & 63]);
    }
    if (i < size) {
        std::uint32_t v = std::uint32_t(data[i]) << 16;
        if (i + 1 < size) v |= std::uint32_t(data[i + 1]) << 8;
        out.push_back(kAlphabet[(v >> 18) & 63]);
        out.push_back(kAlphabet[(v >> 12) & 63]);
        out.push_back(i + 1 < size ? kAlphabet[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

bool snapshot_unbase64(std::string_view text, std::vector<std::uint8_t>* out) {
    static const auto table = [] {
        std::array<std::int8_t, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 64; ++i) t[static_cast<unsigned char>(kAlphabet[i])] = static_cast<std::int8_t>(i);
        return t;
    }();
    out->clear();
    if (text.size() % 4 != 0) return false;
    std::size_t pad = 0;
    if (!text.empty() && text.back() == '=') pad = (text.size() >= 2 && text[text.size() - 2] == '=') ? 2 : 1;
    out->reserve(text.size() / 4 * 3);
    for (std::size_t i = 0; i < text.size(); i += 4) {
        const bool last = i + 4 == text.size();
        std::uint32_t v = 0;
        for (std::size_t k = 0; k < 4; ++k) {
            const unsigned char c = static_cast<unsigned char>(text[i + k]);
            if (c == '=') {
                if (!last || k < 4 - pad) return false;
                v <<= 6;
                continue;
            }
            const std::int8_t d = table[c];
            if (d < 0) return false;
            v = (v << 6) | static_cast<std::uint32_t>(d);
        }
        out->push_back(static_cast<std::uint8_t>(v >> 16));
        if (!last || pad < 2) out->push_back(static_cast<std::uint8_t>(v >> 8));
        if (!last || pad < 1) out->push_back(static_cast<std::uint8_t>(v));
    }
    return true;
}

json tensor_snapshot_json(const TensorData& t) {
    if (!t.valid() || t.sample_rate_hz() != 0) return nullptr;
    const std::vector<std::uint8_t> bytes = little_endian_bytes(t);
    return {{"dtype", dtype_name(t.dtype())}, {"shape", t.shape()}, {"base64", snapshot_base64(bytes.data(), bytes.size())}};
}

bool tensor_from_snapshot_json(const json& value, TensorData* out, std::string* why) {
    if (!value.is_object()) {
        *why = "not an object";
        return false;
    }
    const auto dt = value.find("dtype"), sh = value.find("shape"), b64 = value.find("base64");
    DType dtype = DType::f32;
    if (dt == value.end() || !dt->is_string() || !dtype_from_name(dt->get<std::string>(), &dtype)) {
        *why = "no known dtype";
        return false;
    }
    if (sh == value.end() || !sh->is_array()) {
        *why = "no shape";
        return false;
    }
    std::vector<std::int64_t> shape;
    for (const json& d : *sh) {
        if (!d.is_number_integer()) {
            *why = "a side of the shape is not an integer";
            return false;
        }
        shape.push_back(d.get<std::int64_t>());
    }
    if (b64 == value.end() || !b64->is_string()) {
        *why = "no base64";
        return false;
    }
    std::vector<std::uint8_t> bytes;
    if (!snapshot_unbase64(b64->get_ref<const std::string&>(), &bytes)) {
        *why = "the base64 does not decode";
        return false;
    }
    const std::size_t width = dtype_size(dtype);
    if (!little_endian() && width > 1)
        for (std::size_t i = 0; i + width <= bytes.size(); i += width)
            for (std::size_t a = i, b = i + width - 1; a < b; ++a, --b) std::swap(bytes[a], bytes[b]);
    TensorResult r = TensorData::from_bytes(dtype, std::move(shape), std::move(bytes));
    if (r.error) {
        *why = r.error.message;
        return false;
    }
    *out = std::move(r.tensor);
    return true;
}

json panel_snapshot_json(const PanelData& d, const PanelAudioSources& audio_sources) {
    json sources = json::array();
    for (const caliper::BoundSource& b : d.sources) {
        json o = {{"source", b.source}, {"slot", b.slot}, {"state", state_name(b.state)}, {"on_demand", b.on_demand}};
        if (b.step) o["step"] = *b.step;
        if (b.no_history) o["no_history"] = true;
        if (!b.evaluation_id.empty()) o["evaluation_id"] = b.evaluation_id;
        if (!b.parent_evaluation.empty()) o["parent_evaluation"] = b.parent_evaluation;
        sources.push_back(std::move(o));
    }
    json slots = json::array();
    json audio = json::object();
    if (d.primitive == blueprint::Primitive::ui) {
        for (const auto& [slot, source] : audio_sources) audio[slot] = panel_audio_source_json(source);
    }
    for (const SlotData& s : d.slots) {
        slots.push_back(slot_json(s));
        if (d.primitive == blueprint::Primitive::ui) {
            if (const auto source = describe_panel_audio_source(s))
                audio[s.slot] = panel_audio_source_json(*source);
        }
    }
    json entities = json::array();
    for (const EntityData& e : d.entities) {
        json es = json::array();
        for (const SlotData& s : e.slots) es.push_back(slot_json(s));
        json o = {{"path", e.path}, {"generation", e.generation}, {"slots", std::move(es)}};
        if (e.error) o["error"] = error_json(e.error);
        entities.push_back(std::move(o));
    }
    json o = {{"panel", d.panel},
              {"primitive", blueprint::to_string(d.primitive)},
              {"generation", d.generation},
              {"sources", std::move(sources)},
              {"slots", std::move(slots)},
              {"entities", std::move(entities)}};
    if (d.error) o["error"] = error_json(d.error);
    if (!audio.empty()) o["audio_sources"] = std::move(audio);
    return o;
}

PanelSnapshotDecode panel_from_snapshot_json(const json& value) {
    PanelSnapshotDecode out;
    PanelReader r;
    PanelData& d = out.data;
    const std::string path = "panel";
    if (!value.is_object()) {
        out.why = "panel: not an object";
        return out;
    }
    std::string primitive;
    if (!r.str(value, "panel", path, &d.panel) || !r.str(value, "primitive", path, &primitive) ||
        !r.integer(value, "generation", path, &d.generation) || !r.error(value, path, &d.error)) {
        out.why = r.why;
        return out;
    }
    if (!blueprint::primitive_from_string(primitive, d.primitive)) {
        out.why = "panel.primitive: not a primitive";
        return out;
    }
    const json* sources = r.field(value, "sources", path);
    if (sources && !sources->is_array()) r.fail(path + ".sources", "not an array");
    if (sources && sources->is_array())
        for (std::size_t i = 0; i < sources->size() && r.why.empty(); ++i) {
            const std::string sp = path + ".sources[" + std::to_string(i) + "]";
            const json& s = (*sources)[i];
            caliper::BoundSource b;
            std::string state;
            if (!s.is_object()) {
                r.fail(sp, "not an object");
                break;
            }
            if (!r.str(s, "source", sp, &b.source) || !r.str(s, "slot", sp, &b.slot) || !r.str(s, "state", sp, &state) ||
                !r.boolean(s, "on_demand", sp, &b.on_demand) || !r.optional_integer(s, "step", sp, &b.step) ||
                !r.optional_str(s, "evaluation_id", sp, &b.evaluation_id) ||
                !r.optional_str(s, "parent_evaluation", sp, &b.parent_evaluation))
                break;
            if (const auto nh = s.find("no_history"); nh != s.end() && !nh->is_null()) {
                if (!nh->is_boolean()) {
                    r.fail(sp + ".no_history", "not a boolean");
                    break;
                }
                b.no_history = nh->get<bool>();
            }
            if (state == "ready") b.state = caliper::SourceState::ready;
            else if (state == "pending") b.state = caliper::SourceState::pending;
            else if (state == "unavailable") b.state = caliper::SourceState::unavailable;
            else {
                r.fail(sp + ".state", "not ready, pending or unavailable");
                break;
            }
            d.sources.push_back(std::move(b));
        }
    if (r.why.empty()) r.slots(value, path, &d.slots);
    if (r.why.empty() && d.primitive == blueprint::Primitive::ui)
        r.audio_sources(value, path, &out.audio_sources);
    const json* entities = r.why.empty() ? r.field(value, "entities", path) : nullptr;
    if (entities && !entities->is_array()) r.fail(path + ".entities", "not an array");
    if (entities && entities->is_array())
        for (std::size_t i = 0; i < entities->size() && r.why.empty(); ++i) {
            const std::string ep = path + ".entities[" + std::to_string(i) + "]";
            const json& e = (*entities)[i];
            EntityData ed;
            if (!e.is_object()) {
                r.fail(ep, "not an object");
                break;
            }
            if (!r.str(e, "path", ep, &ed.path) || !r.integer(e, "generation", ep, &ed.generation) ||
                !r.error(e, ep, &ed.error) || !r.slots(e, ep, &ed.slots))
                break;
            d.entities.push_back(std::move(ed));
        }
    out.why = r.why;
    return out;
}

}  // namespace caliper_builder
