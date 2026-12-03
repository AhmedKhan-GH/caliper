// The app's host of the draw halves of a blueprint's programs (draw_host.h).
#include "draw/draw_host.h"

#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/programs/sandbox.h>

#include <algorithm>
#include <cstring>

namespace caliper_draw {

namespace cp = caliper_builder::programs;
namespace cs = caliper_builder::blueprint;

namespace {

const char* state_name(DrawState s) {
    switch (s) {
        case DrawState::waiting: return "waiting";
        case DrawState::compiled: return "compiled";
        case DrawState::running: return "running";
        case DrawState::refused: return "refused";
        case DrawState::stopped: return "stopped";
        case DrawState::review: return "review";
    }
    return "waiting";
}

Verdict refusal(const char* code, std::string message, std::string where = {}) {
    Verdict v;
    v.code = code;
    v.message = std::move(message);
    v.where = std::move(where);
    return v;
}

// Whether the program `p` of `blueprint` may draw its resolved `piece`: always in the person's own
// blueprint, and in a foreign blueprint only when provenance.reviewed holds program:<id> with the 64 hex
// digits of the hash of the piece that would compile, whatever its source (library, workspace
// or inline). Else program.needs_review.
Verdict review(const cs::Blueprint& blueprint, const cs::Program& p, const cs::Piece& piece) {
    if (!blueprint.provenance.foreign) return {};
    const std::string hash = cp::piece_hash(piece);
    const std::string hex = hash.substr(hash.find(':') + 1);
    const cp::Verdict v = cp::check_provenance(blueprint.provenance, cs::program_target(p), hex);
    if (v.ok()) return {};
    return refusal(cp::kProgramNeedsReview, v.message, "piece");
}

// "program:<id>/<resource>" as its two names; false for another form.
bool program_binding(const std::string& bind, std::string* program, std::string* resource) {
    static const std::string prefix = "program:";
    if (bind.compare(0, prefix.size(), prefix) != 0) return false;
    const auto slash = bind.find('/', prefix.size());
    if (slash == std::string::npos) return false;
    *program = bind.substr(prefix.size(), slash - prefix.size());
    *resource = bind.substr(slash + 1);
    return !program->empty() && !resource->empty();
}

}  // namespace

nlohmann::json draw_status_json(const DrawStatus& s) {
    nlohmann::json j = {{"state", state_name(s.state)},
                        {"frame_ms", s.frame_ms < 0 ? nlohmann::json(nullptr) : nlohmann::json(s.frame_ms)},
                        {"frame_limit_ms", s.frame_limit_ms},
                        {"memory_bytes", s.memory_bytes},
                        {"memory_limit_bytes", s.memory_limit_bytes},
                        {"resource_step", s.resource_step < 0 ? nlohmann::json(nullptr) : nlohmann::json(s.resource_step)},
                        {"draws", s.draws},
                        {"instances", s.instances},
                        {"error", nullptr},
                        {"warning", nullptr}};
    if (!s.error.ok()) {
        j["error"] = {{"code", s.error.code}, {"message", s.error.message}, {"where", s.error.where},
                      {"line", s.error.line}, {"column", s.error.column}};
    }
    if (!s.warning.ok()) {
        j["warning"] = {{"code", s.warning.code}, {"message", s.warning.message}, {"where", s.warning.where}};
    }
    return j;
}

caliper_builder::Event draw_event(const std::string& program, const std::string& panel, const DrawStatus& s,
                                  const char* change) {
    caliper_builder::Event e;
    e.kind = caliper_builder::EventKind::program;
    e.panel = panel;
    e.origin = "ui";
    e.fields = {{"program", program}, {"change", change}, {"host", "viewer"}, {"half", "draw"},
                {"pass", s.pass >= 0 ? nlohmann::json(s.pass) : nlohmann::json(nullptr)}};
    const Verdict& v = !s.error.ok() ? s.error : s.warning;
    if (!v.ok()) {
        e.fields["code"] = v.code;
        e.fields["message"] = v.message;
        e.fields["where"] = v.where;
        e.fields["line"] = v.line;
        e.fields["column"] = v.column;
        if (!s.entry.empty()) e.fields["entry"] = s.entry;
    }
    return e;
}

// ---- the feed of one panel ------------------------------------------------------------------

class DrawHost::Panel final : public DrawFeed {
public:
    Panel(DrawHost& host, std::string id) : host_(host), id_(std::move(id)) {}

    std::uint64_t revision() const override { return host_.revision_; }

    std::vector<PanelProgram> programs() const override {
        std::vector<PanelProgram> out;
        for (const Record& r : host_.records_)
            if (r.panel == id_) out.push_back(r.draw);
        return out;
    }

    std::vector<caliper::BoundSource> sources() const override {
        std::vector<caliper::BoundSource> out;
        auto add = [&](const std::string& program, const std::string& resource, const std::string& slot) {
            ResourceVersion value;
            std::uint64_t epoch = 0;
            const bool ready = host_.resources_ && host_.resources_(program, resource, host_.cursor_.step, &value, &epoch);
            out.push_back({"program:" + program + "/" + resource, slot,
                ready ? caliper::SourceState::ready :
                    (host_.resources_ && (!host_.attached_ || *host_.attached_) &&
                     host_.published_.count(program + "/" + resource))
                        ? caliper::SourceState::pending : caliper::SourceState::unavailable,
                ready ? std::optional<std::int64_t>(value.step) : std::nullopt});
        };
        for (const auto& record : host_.records_) {
            if (record.panel != id_ || !record.draw.refused.ok()) continue;
            for (const auto& resource : record.draw.piece.resources)
                if (resource.publish) add(record.program, resource.id, resource.id);
            for (const auto& input : record.draw.piece.inputs) {
                if (input.kind != cs::InputKind::buffer) continue;
                const auto binding = record.draw.instance.bind.find(input.name);
                std::string program, resource;
                if (binding != record.draw.instance.bind.end() && program_binding(binding->second, &program, &resource))
                    add(program, resource, input.name);
            }
        }
        return out;
    }

    std::shared_ptr<DrawFeed> snapshot() const override {
        auto out = std::make_shared<RetainedDrawFeed>();
        out->revision_value = revision();
        out->bound_sources = sources();
        for (const auto& record : host_.records_) {
            if (record.panel != id_) continue;
            RetainedDrawFeed::Program p;
            p.program = record.draw;
            p.inputs.params = host_.pack_params(record);
            p.inputs.selection = host_.selection_;
            p.inputs.cursor_step = host_.cursor_.step;
            p.inputs.latest_step = host_.cursor_.latest;
            p.inputs.live = host_.cursor_.live;
            auto add = [&](const std::string& program, const std::string& resource, const std::string& slot) {
                ResourceVersion value;
                std::uint64_t epoch = 0;
                if (!host_.resources_ || !host_.resources_(program, resource, host_.cursor_.step, &value, &epoch)) return;
                value.resource = slot;
                p.resources.emplace_back(value);
                p.inputs.epoch = std::max(p.inputs.epoch, epoch);
            };
            for (const auto& resource : record.draw.piece.resources)
                if (resource.publish) add(record.program, resource.id, resource.id);
            for (const auto& input : record.draw.piece.inputs) {
                if (input.kind != cs::InputKind::buffer) continue;
                const auto binding = record.draw.instance.bind.find(input.name);
                std::string program, resource;
                if (binding != record.draw.instance.bind.end() && program_binding(binding->second, &program, &resource))
                    add(program, resource, input.name);
            }
            out->captured.push_back(std::move(p));
        }
        return out;
    }

    void frame(DrawRuntime& rt, FrameInputs* in) override {
        const Record* r = nullptr;
        for (const Record& rec : host_.records_)
            if (rec.program == rt.instance().program) r = &rec;
        if (r == nullptr) return;
        Given& given = given_[r->program];
        std::uint64_t epoch = 0;
        // Each published resource of the piece, then each buffer input from its program.
        auto give = [&](const std::string& program, const std::string& resource, const std::string& as) {
            if (!host_.resources_) return;
            ResourceVersion v;
            std::uint64_t e = 0;
            if (!host_.resources_(program, resource, host_.cursor_.step, &v, &e)) return;
            epoch = std::max(epoch, e);
            // A runtime installed again, in this view or another, holds no version yet, and a
            // version that replaced another at the same step has another serial.
            Given::Version& last = given.versions[as];
            v.resource = as;
            if (rt.resource_step(as) != v.step || last.epoch != e || last.serial != v.serial ||
                last.revision != rt.resource_revision(as)) {
                if (!rt.set_resource(v).ok()) return;
            }
            const auto selected_revision = rt.resource_revision(as);
            if (host_.resource_history_) {
                for (auto& retained : host_.resource_history_(program, resource)) {
                    retained.resource = as;
                    if (!rt.prefetch_resource(retained).ok()) return;
                }
            }
            // Prefetch can change the active slot. Restore the cursor's resident version.
            if (rt.resource_revision(as) != selected_revision && !rt.set_resource(v).ok()) return;
            last = {e, v.serial, rt.resource_revision(as)};
        };
        for (const cs::Resource& res : r->draw.piece.resources)
            if (res.publish) give(r->program, res.id, res.id);
        for (const cs::PieceInput& input : r->draw.piece.inputs) {
            if (input.kind != cs::InputKind::buffer) continue;
            const auto b = r->draw.instance.bind.find(input.name);
            std::string program, resource;
            if (b != r->draw.instance.bind.end() && program_binding(b->second, &program, &resource))
                give(program, resource, input.name);
        }
        in->params = host_.pack_params(*r);
        in->selection = host_.selection_;
        in->cursor_step = host_.cursor_.step;
        in->latest_step = host_.cursor_.latest;
        in->live = host_.cursor_.live;
        in->cursor_moved = given.moves != host_.cursor_.moves;
        given.moves = host_.cursor_.moves;
        in->epoch = epoch;
    }

    void status(const DrawRuntime& rt) override { host_.report(rt.instance().program, id_, rt.status()); }

private:
    struct Given {
        struct Version {
            std::uint64_t epoch = 0, serial = 0, revision = 0;
        };
        std::map<std::string, Version> versions;   // resource: the epoch and serial of the version given
        std::uint64_t moves = 0;
    };
    DrawHost& host_;
    std::string id_;
    std::map<std::string, Given> given_;
};

// ---- the host -------------------------------------------------------------------------------

DrawHost::DrawHost() = default;
DrawHost::~DrawHost() = default;

void DrawHost::set_resolver(Resolver resolver) { resolver_ = std::move(resolver); }
void DrawHost::set_resources(Resources resources) {
    resources_ = std::move(resources);
    resource_history_ = {};
}
void DrawHost::set_resource_history(ResourceHistory history) { resource_history_ = std::move(history); }
void DrawHost::set_attachment(std::optional<bool> attached) { attached_ = attached; }
void DrawHost::set_evaluate(Evaluate evaluate) { evaluate_ = std::move(evaluate); }
void DrawHost::set_events(caliper_builder::EventSink* sink) { events_ = sink; }
void DrawHost::set_cursor(const Cursor& cursor) { cursor_ = cursor; }
void DrawHost::set_selection(std::vector<Selected> selection) {
    if (selection.size() > cp::kMaxSelected) selection.resize(cp::kMaxSelected);
    selection_ = std::move(selection);
}

void DrawHost::reconcile(const cs::Blueprint& blueprint) {
    std::vector<Record> next;
    published_.clear();
    for (const auto& program : blueprint.programs) {
        cs::Piece piece;
        if (!program.piece || !resolver_ || !resolver_(blueprint, program, &piece).ok()) continue;
        for (const auto& resource : piece.resources)
            if (resource.publish) published_.insert(program.id + "/" + resource.id);
    }
    std::map<std::string, cs::CameraMode> cameras;   // the first program's camera of each panel
    for (const cs::Program& p : blueprint.programs) {
        if (!p.piece || !p.panel || p.panel->empty()) continue;
        Record r;
        r.program = p.id;
        r.panel = *p.panel;
        r.blueprint = p;
        r.draw.instance.program = p.id;
        r.draw.instance.panel = *p.panel;
        r.draw.instance.bind = p.bind;
        r.draw.instance.from = p.piece->from;   // the rules of time follow the piece's origin
        if (!resolver_) {
            r.draw.refused = refusal(cp::kPieceMissing, "The app has no store of pieces to resolve " + p.piece->name + ".");
        } else if (Verdict v = resolver_(blueprint, p, &r.draw.piece); !v.ok()) {
            r.draw.refused = v;
        } else if (!r.draw.piece.draw) {
            continue;   // a piece that only publishes draws nothing in a viewer
        } else if (Verdict v = review(blueprint, p, r.draw.piece); !v.ok()) {
            r.draw.refused = v;   // nothing of a foreign piece compiles before a review of its hash
        } else {
            const cs::CameraMode camera = r.draw.piece.draw->camera;
            const auto it = cameras.find(r.panel);
            if (it == cameras.end()) {
                cameras[r.panel] = camera;
            } else if (it->second != camera) {
                r.draw.refused = refusal(cp::kProgramCameraConflict,
                                         "The program " + p.id + " selects the camera " + cs::camera_mode_name(camera) +
                                             ", and another program of the panel " + r.panel + " selects " +
                                             cs::camera_mode_name(it->second) + ".",
                                         "draw.camera");
            }
        }
        // The pick id stays with the program id; a changed program installs again.
        const Record* old = nullptr;
        for (const Record& o : records_)
            if (o.program == r.program) old = &o;
        r.draw.pick_id = old ? old->draw.pick_id : next_pick_++;
        const bool same = old && old->panel == r.panel && old->draw.piece == r.draw.piece &&
                          old->draw.instance.bind == r.draw.instance.bind &&
                          old->draw.instance.from == r.draw.instance.from &&
                          old->draw.refused.code == r.draw.refused.code;
        r.draw.revision = same ? old->draw.revision : ++revision_;
        next.push_back(std::move(r));
    }
    bool changed = next.size() != records_.size();
    for (std::size_t i = 0; !changed && i < next.size(); ++i)
        changed = next[i].program != records_[i].program || next[i].draw.revision != records_[i].draw.revision;
    // Params change without a new revision: the feed packs them at each frame.
    records_ = std::move(next);
    if (changed) ++revision_;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = status_.begin(); it != status_.end();) {
            bool kept = false;
            for (const Record& r : records_) kept = kept || r.program == it->first;
            if (kept) ++it;
            else {
                reported_.erase(it->first);
                reported_warning_.erase(it->first);
                it = status_.erase(it);
            }
        }
    }
    for (const Record& r : records_) {
        if (r.draw.refused.ok()) {
            // A program that left review waits for its view to install it; only the host sets review.
            bool was_review = false;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                const auto it = status_.find(r.program);
                was_review = it != status_.end() && it->second.state == DrawState::review;
            }
            if (was_review) report(r.program, r.panel, DrawStatus{});
            continue;
        }
        DrawStatus s;
        if (r.draw.refused.code == cp::kProgramNeedsReview) {
            s.state = DrawState::review;   // a state, not an error: no event
        } else {
            s.state = DrawState::refused;
            s.error = r.draw.refused;
        }
        report(r.program, r.panel, s);
    }
}

DrawFeed* DrawHost::feed(const std::string& panel) {
    auto it = panels_.find(panel);
    if (it == panels_.end()) it = panels_.emplace(panel, std::make_unique<Panel>(*this, panel)).first;
    return it->second.get();
}

std::map<std::string, DrawStatus> DrawHost::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return status_;
}

void DrawHost::report(const std::string& program, const std::string& panel, const DrawStatus& s) {
    DrawState before = DrawState::waiting;
    std::string warning_before;
    bool known = false;
    const std::string warning_now = s.warning.ok() ? std::string() : s.warning.code + ":" + s.warning.where;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        status_[program] = s;
        const auto it = reported_.find(program);
        known = it != reported_.end();
        if (known) before = it->second;
        reported_[program] = s.state;
        warning_before = reported_warning_[program];
        reported_warning_[program] = warning_now;
    }
    if (events_ == nullptr) return;
    if (!known || before != s.state) {
        const char* change = s.state == DrawState::compiled  ? "compiled"
                             : s.state == DrawState::refused ? "refused"
                             : s.state == DrawState::stopped ? "stopped"
                                                             : nullptr;
        if (change != nullptr) events_->push(draw_event(program, panel, s, change));
    }
    if (s.state == DrawState::running && !warning_now.empty() && warning_now != warning_before)
        events_->push(draw_event(program, panel, s, "warned"));
}

std::vector<std::uint8_t> DrawHost::pack_params(const Record& r) const {
    const std::vector<cs::PieceParam>& params = r.draw.piece.params;
    std::vector<std::uint8_t> out(params.size() * 4, 0);
    for (std::size_t i = 0; i < params.size(); ++i) {
        const cs::PieceParam& p = params[i];
        double value = p.default_value;
        const auto given = r.blueprint.params.find(p.name);
        if (given != r.blueprint.params.end()) {
            if (const double* d = std::get_if<double>(&given->second)) {
                value = *d;
            } else if (evaluate_) {
                const nlohmann::json j = evaluate_(std::get<cs::Reference>(given->second));
                if (j.is_number()) value = j.get<double>();
                else if (j.is_boolean()) value = j.get<bool>() ? 1.0 : 0.0;
            }
        }
        if (p.min && value < *p.min) value = *p.min;
        if (p.max && value > *p.max) value = *p.max;
        std::uint32_t bits = 0;
        if (p.type == cs::ParamType::f32) {
            const float f = float(value);
            std::memcpy(&bits, &f, 4);
        } else if (p.type == cs::ParamType::i32) {
            const double c = std::min(2147483647.0, std::max(-2147483648.0, value));
            bits = std::uint32_t(std::int32_t(c));
        } else {
            bits = std::uint32_t(std::min(4294967295.0, std::max(0.0, value)));
        }
        std::memcpy(out.data() + 4 * i, &bits, 4);
    }
    return out;
}

}  // namespace caliper_draw
