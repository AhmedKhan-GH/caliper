// The snapshot of the session for the browser's instrument page (page_snapshot.h).
#include <caliper_builder/session/page_snapshot.h>

#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/session/panel_snapshot.h>

#include "snapshot_reader.h"

#include <array>

#include <utility>

namespace caliper_builder {

using nlohmann::json;

namespace {

using snapshot_internal::Reader;

json error_json(const Error& e) { return {{"code", e.code}, {"message", e.message}, {"where", e.where}}; }

json cursor_json_of(const CursorState& c) {
    return {{"step", c.step}, {"first", c.first}, {"latest", c.latest},
            {"live", c.live}, {"playing", c.playing}, {"speed", c.speed}};
}

json version_json(const ResourceVersion& v) {
    json o = {{"step", v.step},     {"count", v.count}, {"stride", v.stride}, {"width", v.width},
              {"height", v.height}, {"format", v.format}, {"serial", v.serial}};
    if (v.elements) o["elements"] = *v.elements;
    o["base64"] = v.bytes ? snapshot_base64(v.bytes->data(), v.bytes->size()) : std::string();
    return o;
}

json resource_json(const SnapshotResource& r) {
    json fields = json::array();
    for (const ResourceField& f : r.kept.fields) fields.push_back({{"name", f.name}, {"type", f.type}, {"offset", f.offset}});
    json o = {{"key", r.kept.key},       {"first", r.kept.first},   {"last", r.kept.last},
              {"versions", r.kept.versions}, {"keep", r.kept.keep}, {"stride", r.kept.stride},
              {"bytes", r.kept.bytes},   {"fields", std::move(fields)}};
    if (r.at) o["at"] = version_json(*r.at);
    return o;
}

// The kept steps as runs of [first, stride, count]: steps kept at an even stride take one run.
json step_runs(const std::vector<std::int64_t>& steps) {
    json runs = json::array();
    std::size_t i = 0;
    while (i < steps.size()) {
        std::size_t n = 1;
        std::int64_t stride = 0;
        if (i + 1 < steps.size()) {
            stride = steps[i + 1] - steps[i];
            n = 2;
            while (i + n < steps.size() && steps[i + n] - steps[i + n - 1] == stride) ++n;
        }
        runs.push_back({steps[i], stride, n});
        i += n;
    }
    return runs;
}

json frame_json(const PageFrame& f) {
    json panels = json::array();
    for (const auto& p : f.panels) {
        if (!p) {
            panels.push_back(nullptr);
            continue;
        }
        const auto audio = f.audio_sources.find(p->panel);
        panels.push_back(audio == f.audio_sources.end() ? panel_snapshot_json(*p)
                                                        : panel_snapshot_json(*p, audio->second));
    }
    json states = json::object();
    for (const auto& [id, v] : f.states) states[id] = v;
    json controls = json::object();
    for (const auto& [id, v] : f.controls) controls[id] = v;
    json picks = json::object();
    for (const auto& [panel, pick] : f.picks) picks[panel] = pick_snapshot_json(pick);
    json resources = json::array();
    for (const SnapshotResource& r : f.resources) resources.push_back(resource_json(r));
    json kept = json::array();
    for (const SnapshotKeptValue& k : f.kept_values)
        if (k.value.sample_rate_hz() == 0)
            kept.push_back({{"source", k.source}, {"step", k.step}, {"tensor", tensor_snapshot_json(k.value)}});
    json notices = json::object();
    for (const auto& [panel, n] : f.notices) {
        json o = error_json(n.error);
        o["command"] = n.command;
        notices[panel] = std::move(o);
    }
    json o = {{"catalog_revision", f.catalog_revision},
              {"panels", std::move(panels)},
              {"states", std::move(states)},
              {"controls", std::move(controls)},
              {"picks", std::move(picks)},
              {"run", f.run},
              {"cursor", cursor_json_of(f.cursor)},
              {"kept_steps", step_runs(f.kept_steps)},
              {"resources", std::move(resources)},
              {"kept_values", std::move(kept)},
              {"run_state", f.run_state ? run_state_snapshot_json(*f.run_state) : json()},
              {"progress", f.progress},
              {"load", {{"state", f.load_state},
                        {"shaders", f.load_shaders ? json::array({f.load_shaders->done, f.load_shaders->total}) : json()}}},
              {"notices", std::move(notices)}};
    if (!f.workspace_generation.empty()) o["workspace_generation"] = f.workspace_generation;
    if (f.page_step) o["page_step"] = *f.page_step;
    else if (f.page_live) o["page_step"] = nullptr;
    return o;
}

bool cursor_from(Reader& r, const json& o, const std::string& path, CursorState* c) {
    if (!o.is_object()) return r.fail(path, "not an object");
    return r.integer(o, "step", path, &c->step) && r.integer(o, "first", path, &c->first) &&
           r.integer(o, "latest", path, &c->latest) && r.boolean(o, "live", path, &c->live) &&
           r.boolean(o, "playing", path, &c->playing) && r.number(o, "speed", path, &c->speed);
}

bool version_from(Reader& r, const json& o, const std::string& path, ResourceVersion* v) {
    if (!o.is_object()) return r.fail(path, "not an object");
    std::string b64;
    if (!r.integer(o, "step", path, &v->step) || !r.integer(o, "count", path, &v->count) ||
        !r.integer(o, "stride", path, &v->stride) || !r.integer(o, "width", path, &v->width) ||
        !r.integer(o, "height", path, &v->height) || !r.str(o, "format", path, &v->format) ||
        !r.integer(o, "serial", path, &v->serial) || !r.optional_integer(o, "elements", path, &v->elements) ||
        !r.str(o, "base64", path, &b64))
        return false;
    auto bytes = std::make_shared<std::vector<std::uint8_t>>();
    if (!snapshot_unbase64(b64, bytes.get())) return r.fail(path + ".base64", "the base64 does not decode");
    v->bytes = std::move(bytes);
    return true;
}

bool frame_from(Reader& r, const json& o, const std::string& path, PageFrame* f) {
    if (!o.is_object()) return r.fail(path, "not an object");
    if (!r.integer(o, "catalog_revision", path, &f->catalog_revision) || !r.str(o, "run", path, &f->run) ||
        !r.optional_str(o, "workspace_generation", path, &f->workspace_generation)) return false;
    const json* panels = r.array(o, "panels", path);
    if (!panels) return false;
    for (std::size_t i = 0; i < panels->size(); ++i) {
        PanelSnapshotDecode d = panel_from_snapshot_json((*panels)[i]);
        if (!d.ok()) return r.fail(path + ".panels[" + std::to_string(i) + "]", d.why);
        if (!d.audio_sources.empty()) f->audio_sources.emplace(d.data.panel, std::move(d.audio_sources));
        f->panels.push_back(std::make_shared<const PanelData>(std::move(d.data)));
    }
    const json* states = r.object(o, "states", path);
    const json* controls = states ? r.object(o, "controls", path) : nullptr;
    const json* picks = controls ? r.object(o, "picks", path) : nullptr;
    if (!picks) return false;
    for (auto it = states->begin(); it != states->end(); ++it) f->states[it.key()] = it.value();
    for (auto it = controls->begin(); it != controls->end(); ++it) f->controls[it.key()] = it.value();
    for (auto it = picks->begin(); it != picks->end(); ++it) {
        PickFields p;
        std::string why;
        if (!pick_from_snapshot_json(it.value(), &p, &why)) return r.fail(path + ".picks." + it.key(), why);
        f->picks[it.key()] = std::move(p);
    }
    const json* cursor = r.field(o, "cursor", path);
    if (!cursor || !cursor_from(r, *cursor, path + ".cursor", &f->cursor)) return false;
    if (!r.optional_integer(o, "page_step", path, &f->page_step)) return false;
    const auto page_step = o.find("page_step");
    f->page_live = page_step != o.end() && page_step->is_null();
    const json* steps = r.array(o, "kept_steps", path);
    if (!steps) return false;
    // At most every step that the history can keep: each source's history and each resource's versions.
    constexpr std::uint64_t kMaxKeptSteps =
        std::uint64_t(blueprint::limits::kSources) * std::uint64_t(blueprint::limits::kHistorySteps) +
        std::uint64_t(kResourceRingsMax) * kResourceKeepMax;
    for (const json& run : *steps) {
        if (!run.is_array() || run.size() != 3 || !run[0].is_number_integer() || !run[1].is_number_integer() ||
            !run[2].is_number_unsigned())
            return r.fail(path + ".kept_steps", "a run is not [first, stride, count]");
        const std::int64_t first = run[0].get<std::int64_t>(), stride = run[1].get<std::int64_t>();
        const std::uint64_t count = run[2].get<std::uint64_t>();
        if (count == 0 || count > kMaxKeptSteps - f->kept_steps.size())
            return r.fail(path + ".kept_steps", "more steps than the history keeps");
        for (std::uint64_t k = 0; k < count; ++k) f->kept_steps.push_back(first + static_cast<std::int64_t>(k) * stride);
    }
    const json* resources = r.array(o, "resources", path);
    if (!resources) return false;
    for (std::size_t i = 0; i < resources->size(); ++i) {
        const std::string rp = path + ".resources[" + std::to_string(i) + "]";
        const json& x = (*resources)[i];
        SnapshotResource res;
        if (!x.is_object()) return r.fail(rp, "not an object");
        if (!r.str(x, "key", rp, &res.kept.key) || !r.integer(x, "first", rp, &res.kept.first) ||
            !r.integer(x, "last", rp, &res.kept.last) || !r.integer(x, "versions", rp, &res.kept.versions) ||
            !r.integer(x, "keep", rp, &res.kept.keep) || !r.integer(x, "stride", rp, &res.kept.stride) ||
            !r.integer(x, "bytes", rp, &res.kept.bytes))
            return false;
        const json* fields = r.array(x, "fields", rp);
        if (!fields) return false;
        for (std::size_t k = 0; k < fields->size(); ++k) {
            const std::string fp = rp + ".fields[" + std::to_string(k) + "]";
            ResourceField rf;
            if (!(*fields)[k].is_object()) return r.fail(fp, "not an object");
            if (!r.str((*fields)[k], "name", fp, &rf.name) || !r.str((*fields)[k], "type", fp, &rf.type) ||
                !r.integer((*fields)[k], "offset", fp, &rf.offset))
                return false;
            res.kept.fields.push_back(std::move(rf));
        }
        if (const auto at = x.find("at"); at != x.end() && !at->is_null()) {
            ResourceVersion v;
            if (!version_from(r, *at, rp + ".at", &v)) return false;
            res.at = std::move(v);
        }
        f->resources.push_back(std::move(res));
    }
    const json* kept = r.array(o, "kept_values", path);
    if (!kept) return false;
    for (std::size_t i = 0; i < kept->size(); ++i) {
        const std::string kp = path + ".kept_values[" + std::to_string(i) + "]";
        SnapshotKeptValue k;
        if (!(*kept)[i].is_object()) return r.fail(kp, "not an object");
        if (!r.str((*kept)[i], "source", kp, &k.source) || !r.integer((*kept)[i], "step", kp, &k.step) ||
            !r.tensor((*kept)[i], "tensor", kp, &k.value))
            return false;
        f->kept_values.push_back(std::move(k));
    }
    const json* run_state = r.field(o, "run_state", path);
    if (!run_state) return false;
    if (!run_state->is_null()) {
        RunState s;
        std::string why;
        if (!run_state_from_snapshot_json(*run_state, &s, &why)) return r.fail(path + ".run_state", why);
        f->run_state = std::move(s);
    }
    const json* progress = r.field(o, "progress", path);
    if (!progress) return false;
    f->progress = *progress;
    const json* load = r.object(o, "load", path);
    if (!load || !r.str(*load, "state", path + ".load", &f->load_state)) return false;
    const json* shaders = r.field(*load, "shaders", path + ".load");
    if (!shaders) return false;
    if (!shaders->is_null()) {
        if (!shaders->is_array() || shaders->size() != 2 || !(*shaders)[0].is_number_integer() ||
            !(*shaders)[1].is_number_integer())
            return r.fail(path + ".load.shaders", "not a pair of integers");
        f->load_shaders = caliper::LoadUnits{(*shaders)[0].get<std::int64_t>(), (*shaders)[1].get<std::int64_t>()};
    }
    const json* notices = r.object(o, "notices", path);
    if (!notices) return false;
    for (auto it = notices->begin(); it != notices->end(); ++it) {
        const std::string np = path + ".notices." + it.key();
        SnapshotNotice n;
        if (!it->is_object()) return r.fail(np, "not an object");
        if (!r.str(*it, "command", np, &n.command) || !r.str(*it, "code", np, &n.error.code) ||
            !r.str(*it, "message", np, &n.error.message) || !r.str(*it, "where", np, &n.error.where))
            return false;
        f->notices[it.key()] = std::move(n);
    }
    return true;
}

}  // namespace

json pick_snapshot_json(const PickFields& p) {
    json o = {{"entity", p.entity}};
    auto put = [&o](const char* key, const auto& v) {
        if (v) o[key] = *v;
    };
    put("index", p.index);
    put("row_id", p.row_id);
    put("row", p.row);
    put("column", p.column);
    if (p.position) o["position"] = {(*p.position)[0], (*p.position)[1], (*p.position)[2]};
    put("value", p.value);
    put("step", p.step);
    put("annotation", p.annotation);
    put("program", p.program);
    put("item", p.item);
    json fields = json::array();
    for (const auto& [name, value] : p.program_fields) fields.push_back({name, value});
    o["program_fields"] = std::move(fields);
    if (p.tensor_index)
        o["tensor_index"] = {(*p.tensor_index)[0], (*p.tensor_index)[1], (*p.tensor_index)[2], (*p.tensor_index)[3]};
    return o;
}

bool pick_from_snapshot_json(const json& o, PickFields* p, std::string* why) {
    Reader r;
    const std::string path = "pick";
    auto optional_number = [&](const char* key, std::optional<double>* out) {
        const auto it = o.find(key);
        if (it == o.end() || it->is_null()) return true;
        if (!it->is_number()) return r.fail(path + "." + key, "not a number");
        *out = it->get<double>();
        return true;
    };
    auto optional_string = [&](const char* key, std::optional<std::string>* out) {
        const auto it = o.find(key);
        if (it == o.end() || it->is_null()) return true;
        if (!it->is_string()) return r.fail(path + "." + key, "not a string");
        *out = it->get<std::string>();
        return true;
    };
    if (!o.is_object()) r.fail(path, "not an object");
    else if (r.str(o, "entity", path, &p->entity) && r.optional_integer(o, "index", path, &p->index) &&
             r.optional_integer(o, "row_id", path, &p->row_id) && r.optional_integer(o, "row", path, &p->row) &&
             r.optional_integer(o, "column", path, &p->column) && optional_number("value", &p->value) &&
             r.optional_integer(o, "step", path, &p->step) && optional_string("annotation", &p->annotation) &&
             optional_string("program", &p->program) && r.optional_integer(o, "item", path, &p->item)) {
        if (const auto pos = o.find("position"); pos != o.end() && !pos->is_null()) {
            if (!pos->is_array() || pos->size() != 3 || !(*pos)[0].is_number() || !(*pos)[1].is_number() ||
                !(*pos)[2].is_number())
                r.fail(path + ".position", "not three numbers");
            else
                p->position = std::array<double, 3>{(*pos)[0].get<double>(), (*pos)[1].get<double>(), (*pos)[2].get<double>()};
        }
        if (const json* fields = r.why.empty() ? r.array(o, "program_fields", path) : nullptr)
            for (const json& f : *fields) {
                if (!f.is_array() || f.size() != 2 || !f[0].is_string() || !f[1].is_number()) {
                    r.fail(path + ".program_fields", "not a list of [name, number]");
                    break;
                }
                p->program_fields.emplace_back(f[0].get<std::string>(), f[1].get<double>());
            }
        if (const auto ti = o.find("tensor_index"); r.why.empty() && ti != o.end() && !ti->is_null()) {
            if (!ti->is_array() || ti->size() != 4) r.fail(path + ".tensor_index", "not four integers");
            else {
                std::array<std::int64_t, 4> idx{};
                for (std::size_t i = 0; i < 4 && r.why.empty(); ++i) {
                    if (!(*ti)[i].is_number_integer()) r.fail(path + ".tensor_index", "not four integers");
                    else idx[i] = (*ti)[i].get<std::int64_t>();
                }
                p->tensor_index = idx;
            }
        }
    }
    *why = r.why;
    return r.why.empty();
}

json run_state_snapshot_json(const RunState& s) {
    json params = json::array();
    for (const RunParam& p : s.params) {
        json o = {{"name", p.name},   {"type", p.type}, {"value", p.value}, {"pending", p.pending},
                  {"log", p.log},     {"choices", p.choices}, {"help", p.help}};
        if (p.min) o["min"] = *p.min;
        if (p.max) o["max"] = *p.max;
        params.push_back(std::move(o));
    }
    json actions = json::array();
    for (const RunAction& a : s.actions)
        actions.push_back({{"name", a.name}, {"help", a.help}, {"running", a.running}, {"queued", a.queued}});
    json o = {{"attached", s.attached}, {"control", s.control}, {"state", s.state},
              {"params", std::move(params)}, {"actions", std::move(actions)}};
    if (s.step) o["step"] = *s.step;
    if (s.steps_left) o["steps_left"] = *s.steps_left;
    return o;
}

bool run_state_from_snapshot_json(const json& o, RunState* s, std::string* why) {
    Reader r;
    const std::string path = "run_state";
    if (!o.is_object()) {
        r.fail(path, "not an object");
    } else if (r.boolean(o, "attached", path, &s->attached) && r.boolean(o, "control", path, &s->control) &&
               r.str(o, "state", path, &s->state) && r.optional_integer(o, "step", path, &s->step) &&
               r.optional_integer(o, "steps_left", path, &s->steps_left)) {
        if (const json* params = r.array(o, "params", path))
            for (std::size_t i = 0; i < params->size() && r.why.empty(); ++i) {
                const std::string pp = path + ".params[" + std::to_string(i) + "]";
                const json& x = (*params)[i];
                RunParam p;
                if (!x.is_object()) {
                    r.fail(pp, "not an object");
                    break;
                }
                if (!r.str(x, "name", pp, &p.name) || !r.str(x, "type", pp, &p.type) || !r.boolean(x, "log", pp, &p.log) ||
                    !r.str(x, "help", pp, &p.help))
                    break;
                const json* value = r.field(x, "value", pp);
                const json* pending = value ? r.field(x, "pending", pp) : nullptr;
                const json* choices = pending ? r.array(x, "choices", pp) : nullptr;
                if (!choices) break;
                p.value = *value;
                p.pending = *pending;
                for (const json& c : *choices) {
                    if (!c.is_string()) {
                        r.fail(pp + ".choices", "a choice is not a string");
                        break;
                    }
                    p.choices.push_back(c.get<std::string>());
                }
                for (const char* key : {"min", "max"}) {
                    const auto it = x.find(key);
                    if (it == x.end() || it->is_null()) continue;
                    if (!it->is_number()) {
                        r.fail(pp + "." + key, "not a number");
                        break;
                    }
                    (std::string(key) == "min" ? p.min : p.max) = it->get<double>();
                }
                s->params.push_back(std::move(p));
            }
        if (const json* actions = r.why.empty() ? r.array(o, "actions", path) : nullptr)
            for (std::size_t i = 0; i < actions->size() && r.why.empty(); ++i) {
                const std::string ap = path + ".actions[" + std::to_string(i) + "]";
                const json& x = (*actions)[i];
                RunAction a;
                if (!x.is_object()) {
                    r.fail(ap, "not an object");
                    break;
                }
                if (!r.str(x, "name", ap, &a.name) || !r.str(x, "help", ap, &a.help) ||
                    !r.boolean(x, "running", ap, &a.running) || !r.boolean(x, "queued", ap, &a.queued))
                    break;
                s->actions.push_back(std::move(a));
            }
    }
    *why = r.why;
    return r.why.empty();
}

json snapshot_pieces_json(const std::vector<SnapshotPiece>& pieces) {
    json out = json::array();
    for (const SnapshotPiece& p : pieces) {
        json files = json::object();
        for (const auto& [name, text] : p.files) files[name] = text;
        json piece = {{"name", p.name}, {"version", p.version}, {"manifest", p.manifest}, {"files", std::move(files)}};
        if (p.error) piece["error"] = error_json(p.error);
        out.push_back(std::move(piece));
    }
    return out;
}

json page_snapshot_json(const PageSnapshot& s) {
    json o = {{"instrument", s.instrument},
              {"open_in_app", s.open_in_app},
              {"blueprint_version", s.blueprint_version},
              {"frame_version", s.frame_version}};
    if (s.blueprint_text) o["blueprint"] = {{"text", *s.blueprint_text}, {"pieces", snapshot_pieces_json(s.pieces)}};
    if (s.frame) o["frame"] = frame_json(*s.frame);
    return o;
}

PageSnapshotDecode page_snapshot_from_json(const json& value) {
    PageSnapshotDecode out;
    PageSnapshot& s = out.snapshot;
    Reader r;
    const std::string path = "snapshot";
    if (!value.is_object()) {
        out.why = "snapshot: not an object";
        return out;
    }
    if (r.str(value, "instrument", path, &s.instrument) && r.boolean(value, "open_in_app", path, &s.open_in_app) &&
        r.str(value, "blueprint_version", path, &s.blueprint_version) &&
        r.str(value, "frame_version", path, &s.frame_version)) {
        if (const auto b = value.find("blueprint"); b != value.end() && !b->is_null()) {
            const std::string bp = path + ".blueprint";
            std::string text;
            if (!b->is_object()) {
                r.fail(bp, "not an object");
            } else if (r.str(*b, "text", bp, &text)) {
                s.blueprint_text = std::move(text);
                if (const json* pieces = r.array(*b, "pieces", bp))
                    for (std::size_t i = 0; i < pieces->size() && r.why.empty(); ++i) {
                        const std::string pp = bp + ".pieces[" + std::to_string(i) + "]";
                        const json& x = (*pieces)[i];
                        SnapshotPiece p;
                        if (!x.is_object()) {
                            r.fail(pp, "not an object");
                            break;
                        }
                        if (!r.str(x, "name", pp, &p.name) || !r.integer(x, "version", pp, &p.version) ||
                            !r.str(x, "manifest", pp, &p.manifest) || !r.error(x, pp, &p.error))
                            break;
                        const json* files = r.object(x, "files", pp);
                        if (!files) break;
                        for (auto it = files->begin(); it != files->end(); ++it) {
                            if (!it->is_string()) {
                                r.fail(pp + ".files." + it.key(), "not a string");
                                break;
                            }
                            p.files[it.key()] = it->get<std::string>();
                        }
                        s.pieces.push_back(std::move(p));
                    }
            }
        }
        if (const auto f = value.find("frame"); r.why.empty() && f != value.end() && !f->is_null()) {
            PageFrame frame;
            if (frame_from(r, *f, path + ".frame", &frame)) s.frame = std::move(frame);
        }
    }
    out.why = r.why;
    return out;
}

}  // namespace caliper_builder
