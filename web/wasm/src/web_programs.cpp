// web_programs.cpp: the draw halves of pieces in the browser module (web_programs.h).
#include "web_programs.h"

#include "program_frames.h"

#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/blueprint/piece.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <utility>

namespace caliper_web {

namespace cd = caliper_draw;
namespace cp = caliper_builder::programs;
namespace cs = caliper_builder::blueprint;
using caliper_net::Json;

namespace {

cd::Verdict refused(const char* code, std::string message, std::string where = {}) {
    cd::Verdict v;
    v.code = code;
    v.message = std::move(message);
    v.where = std::move(where);
    return v;
}

std::string text_of(WGPUStringView s) {
    if (!s.data) return {};
    return std::string(s.data, s.length == WGPU_STRLEN ? std::strlen(s.data) : s.length);
}

const char* state_name(cd::DrawState s) {
    switch (s) {
        case cd::DrawState::waiting: return "waiting";
        case cd::DrawState::compiled: return "compiled";
        case cd::DrawState::running: return "running";
        case cd::DrawState::refused: return "refused";
        case cd::DrawState::stopped: return "stopped";
    }
    return "waiting";
}

}  // namespace

// ---- ModuleCheck ------------------------------------------------------------------------------------

struct ModuleCheck::State {
    std::vector<cp::Composed> composed;   // one module for each pass
    std::size_t pending = 0;
    bool started = false;
    cd::Verdict first;                    // the first error, by pass
    std::size_t first_pass = ~std::size_t(0);
};

ModuleCheck::~ModuleCheck() = default;   // a pending callback keeps the state it shares

cd::Verdict ModuleCheck::start(WGPUDevice device, const cs::Piece& piece, const cd::DrawChecks& checks) {
    state_ = std::make_shared<State>();
    // Check 1: the name, the version and each file's name.
    if (cd::Verdict v = cp::check_piece_name(piece.name, piece.version); !v.ok()) return v;
    for (const auto& [name, text] : piece.files)
        if (cd::Verdict v = cp::check_piece_file(piece, name); !v.ok()) return v;
    // Check 2: the manifest, with the limits of WebGPU.
    if (!checks.manifest || !checks.source || !checks.resolve)
        return refused(cp::kProgramNotBuilt, "The checks of pieces are not available.");
    if (cd::Verdict v = checks.manifest(piece); !v.ok()) return v;
    if (!piece.draw) return refused(cp::kProgramBadPass, "The piece " + piece.name + " has no draw half.", "draw");
    // Check 4: each file.
    for (const auto& [name, text] : piece.files)
        if (cd::Verdict v = checks.source(text, cs::piece_limits::kFileBytes); !v.ok()) {
            if (v.where.empty()) v.where = name;
            return v;
        }
    // Check 5: the imports (the hash was checked against the pin when the message was decoded).
    const cp::Resolved resolved = checks.resolve(piece);
    if (!resolved.verdict.ok()) return resolved.verdict;
    for (std::size_t k = 0; k < piece.draw->passes.size(); ++k) {
        cp::Composed c = cp::compose_draw(piece, resolved, k);
        if (!c.verdict.ok()) return c.verdict;
        state_->composed.push_back(std::move(c));
    }

    // Each module to WebGPU; its compilation messages come back on a later turn of the page.
    struct Ask {
        std::shared_ptr<State> state;
        std::size_t pass;
        WGPUShaderModule module;
    };
    state_->started = true;
    state_->pending = state_->composed.size();
    for (std::size_t k = 0; k < state_->composed.size(); ++k) {
        WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
        src.code = WGPUStringView{state_->composed[k].text.data(), state_->composed[k].text.size()};
        WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
        md.nextInChain = &src.chain;
        const std::string label = piece.name + " draw.passes[" + std::to_string(k) + "] check";
        md.label = WGPUStringView{label.data(), label.size()};
        // The module's validation error goes to this scope, not to the device's uncaptured errors:
        // its compilation messages say what and where.
        wgpuDevicePushErrorScope(device, WGPUErrorFilter_Validation);
        WGPUShaderModule module = wgpuDeviceCreateShaderModule(device, &md);
        WGPUPopErrorScopeCallbackInfo pop = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
        pop.mode = WGPUCallbackMode_AllowSpontaneous;
        pop.callback = [](WGPUPopErrorScopeStatus, WGPUErrorType, WGPUStringView, void*, void*) {};
        wgpuDevicePopErrorScope(device, pop);
        if (!module) {
            --state_->pending;
            if (k < state_->first_pass) {
                state_->first_pass = k;
                state_->first = refused(cp::kProgramBrowserRefused,
                                        "WebGPU made no module of draw pass " + std::to_string(k) + ".",
                                        "draw.passes[" + std::to_string(k) + "]");
            }
            continue;
        }
        WGPUCompilationInfoCallbackInfo cb = WGPU_COMPILATION_INFO_CALLBACK_INFO_INIT;
        cb.mode = WGPUCallbackMode_AllowSpontaneous;
        cb.callback = [](WGPUCompilationInfoRequestStatus status, const WGPUCompilationInfo* info, void* u1, void*) {
            std::unique_ptr<Ask> ask(static_cast<Ask*>(u1));
            State& s = *ask->state;
            const std::size_t k = ask->pass;
            if (s.pending > 0) --s.pending;
            wgpuShaderModuleRelease(ask->module);
            if (k > s.first_pass) return;   // an earlier pass already refused the program
            if (status != WGPUCompilationInfoRequestStatus_Success || info == nullptr) {
                s.first_pass = k;
                s.first = refused(cp::kProgramBrowserRefused,
                                  "WebGPU gave no compilation result for draw pass " + std::to_string(k) + ".",
                                  "draw.passes[" + std::to_string(k) + "]");
                return;
            }
            for (std::size_t i = 0; i < info->messageCount; ++i) {
                const WGPUCompilationMessage& m = info->messages[i];
                if (m.type != WGPUCompilationMessageType_Error) continue;
                const cp::SourcePlace at =
                    cp::source_place(s.composed[k], std::uint32_t(m.lineNum), std::uint32_t(m.linePos));
                cd::Verdict v = refused(cp::kProgramBrowserRefused,
                                        "Draw pass " + std::to_string(k) + " does not compile in the browser, at " +
                                            at.part + " line " + std::to_string(at.line) + ", column " +
                                            std::to_string(at.column) + ": " + text_of(m.message),
                                        "draw.passes[" + std::to_string(k) + "]");
                v.line = at.line;
                v.column = at.column;
                s.first_pass = k;
                s.first = std::move(v);
                return;
            }
        };
        cb.userdata1 = new Ask{state_, k, module};
        wgpuShaderModuleGetCompilationInfo(module, cb);
    }
    return {};
}

bool ModuleCheck::done() const { return state_ && state_->started && state_->pending == 0; }

cd::Verdict ModuleCheck::verdict() const { return state_ ? state_->first : cd::Verdict{}; }

// ---- WebPrograms ------------------------------------------------------------------------------------

struct WebPrograms::Program {
    std::string id, panel;
    cs::Piece piece;
    cd::Instance instance;
    Json values = Json::object();     // the instance's params by name
    std::uint32_t pick_id = 0;
    std::uint64_t revision = 0;
    ModuleCheck check;
    bool checked = false;             // the browser check finished
    cd::Verdict refused;              // the decode, the browser check or a refused pipeline
    std::map<std::string, std::vector<Version>> versions;   // resource id: step-ordered kept versions
    std::map<std::string, std::uint32_t> keep_limits;       // resource id: max kept versions (1..4096)
    std::map<std::string, PublishedSize> published;   // the resources it keeps versions of
    std::uint64_t epoch = 0;          // incremented on program re-set, resource reset, or backwards live stream step
    cd::DrawStatus shown;             // the scene view's last report, which follows each encoded frame
    bool reported = false;
};

namespace {

std::uint32_t keep_limit_of(const std::map<std::string, std::uint32_t>& limits, const std::string& resource) {
    const auto it = limits.find(resource);
    const std::uint32_t raw = it == limits.end() ? cs::piece_limits::kKeepDefault : it->second;
    return std::clamp<std::uint32_t>(raw, 1u, cs::piece_limits::kKeepMax);
}

}  // namespace

class WebPrograms::PanelFeed final : public cd::DrawFeed {
public:
    PanelFeed(WebPrograms& owner, std::string panel) : owner_(owner), panel_(std::move(panel)) {}

    std::uint64_t revision() const override { return owner_.revision_; }

    std::vector<cd::PanelProgram> programs() const override {
        std::vector<cd::PanelProgram> out;
        for (const auto& [id, p] : owner_.programs_) {
            if (p->panel != panel_ || (!p->checked && p->refused.ok())) continue;   // still checking
            cd::PanelProgram pp;
            pp.piece = p->piece;
            pp.instance = p->instance;
            pp.pick_id = p->pick_id;
            pp.revision = p->revision;
            pp.refused = p->refused;
            out.push_back(std::move(pp));
        }
        return out;
    }

    std::vector<caliper::BoundSource> sources() const override {
        std::vector<caliper::BoundSource> out;
        auto add = [&](const std::string& id, const std::string& resource, const std::string& slot) {
            caliper::BoundSource source{"program:" + id + "/" + resource, slot, caliper::SourceState::unavailable, {}};
            const auto from = owner_.programs_.find(id);
            if (from != owner_.programs_.end()) {
                for (const auto& declaration : from->second->piece.resources)
                    if (owner_.attached_ && declaration.id == resource && declaration.publish)
                        source.state = caliper::SourceState::pending;
                const auto it = from->second->versions.find(resource);
                if (it != from->second->versions.end()) {
                    for (const auto& value : it->second) {
                        if (!owner_.cursor_live_ && value.step > owner_.cursor_step_) break;
                        source.step = value.step;
                        source.state = caliper::SourceState::ready;
                    }
                }
            }
            out.push_back(std::move(source));
        };
        for (const auto& [id, p] : owner_.programs_) {
            if (p->panel != panel_ || !p->refused.ok()) continue;
            for (const auto& resource : p->piece.resources)
                if (resource.publish) add(id, resource.id, resource.id);
            for (const auto& input : p->piece.inputs) {
                if (input.kind != cs::InputKind::buffer) continue;
                const auto binding = p->instance.bind.find(input.name);
                if (binding == p->instance.bind.end() || binding->second.rfind("program:", 0) != 0) continue;
                const auto slash = binding->second.find('/', 8);
                if (slash != std::string::npos)
                    add(binding->second.substr(8, slash - 8), binding->second.substr(slash + 1), input.name);
            }
        }
        return out;
    }

    std::shared_ptr<cd::DrawFeed> snapshot() const override {
        auto out = std::make_shared<cd::RetainedDrawFeed>();
        out->revision_value = revision();
        out->bound_sources = sources();
        for (const auto& program : programs()) {
            const auto& original = *owner_.programs_.at(program.instance.program);
            cd::RetainedDrawFeed::Program p;
            p.program = program;
            p.inputs.params = pack_params(original.piece, original.values);
            p.inputs.selection = owner_.selection_;
            p.inputs.live = owner_.cursor_live_;
            std::optional<std::int64_t> first;
            std::int64_t latest = -1;
            auto add = [&](const std::string& id, const std::string& resource, const std::string& slot) {
                const auto from = owner_.programs_.find(id);
                if (from == owner_.programs_.end()) return;
                const auto versions = from->second->versions.find(resource);
                if (versions == from->second->versions.end()) return;
                if (!versions->second.empty()) {
                    const auto low = versions->second.front().step;
                    first = first ? std::min(*first, low) : low;
                    latest = std::max(latest, versions->second.back().step);
                }
                const Version* chosen = nullptr;
                for (const auto& value : versions->second) {
                    if (!owner_.cursor_live_ && value.step > owner_.cursor_step_) break;
                    chosen = &value;
                }
                if (!chosen || !chosen->bytes) return;
                cd::ResourceVersion value;
                value.resource = slot;
                value.step = chosen->step;
                value.serial = chosen->serial;
                value.count = chosen->count;
                value.width = chosen->width;
                value.height = chosen->height;
                value.format = chosen->format;
                value.elements = chosen->elements;
                value.owner = chosen->bytes;
                value.bytes = chosen->bytes->data();
                value.size = chosen->bytes->size();
                p.resources.emplace_back(value);
                p.inputs.epoch = std::max(p.inputs.epoch, from->second->epoch);
            };
            for (const auto& resource : original.piece.resources)
                if (resource.publish) add(original.id, resource.id, resource.id);
            for (const auto& input : original.piece.inputs) {
                if (input.kind != cs::InputKind::buffer) continue;
                const auto binding = original.instance.bind.find(input.name);
                if (binding == original.instance.bind.end() || binding->second.rfind("program:", 0) != 0) continue;
                const auto slash = binding->second.find('/', 8);
                if (slash != std::string::npos)
                    add(binding->second.substr(8, slash - 8), binding->second.substr(slash + 1), input.name);
            }
            p.inputs.latest_step = latest;
            p.inputs.cursor_step = owner_.cursor_live_ ? (first ? latest : owner_.cursor_step_)
                : (first ? std::clamp(owner_.cursor_step_, *first, latest) : owner_.cursor_step_);
            out->captured.push_back(std::move(p));
        }
        return out;
    }

    void frame(cd::DrawRuntime& rt, cd::FrameInputs* in) override {
        auto it = owner_.programs_.find(rt.instance().program);
        if (it == owner_.programs_.end()) return;
        Program& p = *it->second;

        struct SourceBinding {
            const Program* from = nullptr;
            std::string resource;
            std::string as;
        };
        std::vector<SourceBinding> sources;
        std::uint64_t epoch = p.epoch;
        for (const cs::Resource& res : p.piece.resources) {
            if (res.publish) sources.push_back(SourceBinding{&p, res.id, res.id});
        }
        for (const cs::PieceInput& input : p.piece.inputs) {
            if (input.kind != cs::InputKind::buffer) continue;
            const auto b = p.instance.bind.find(input.name);
            const std::string prefix = "program:";
            if (b == p.instance.bind.end() || b->second.compare(0, prefix.size(), prefix) != 0) continue;
            const std::string rest = b->second.substr(prefix.size());
            const std::size_t slash = rest.find('/');
            if (slash == std::string::npos) continue;
            const auto from = owner_.programs_.find(rest.substr(0, slash));
            if (from == owner_.programs_.end()) continue;
            sources.push_back(SourceBinding{from->second.get(), rest.substr(slash + 1), input.name});
            epoch = std::max(epoch, from->second->epoch);
        }

        bool has_versions = false;
        std::int64_t first = 0;
        std::int64_t latest = -1;
        for (const SourceBinding& src : sources) {
            const auto vit = src.from->versions.find(src.resource);
            if (vit == src.from->versions.end() || vit->second.empty()) continue;
            const std::int64_t lo = vit->second.front().step;
            const std::int64_t hi = vit->second.back().step;
            first = has_versions ? std::min(first, lo) : lo;
            latest = has_versions ? std::max(latest, hi) : hi;
            has_versions = true;
        }

        std::int64_t cursor_step = latest;
        if (!owner_.cursor_live_) {
            cursor_step = has_versions ? std::clamp(owner_.cursor_step_, first, latest) : owner_.cursor_step_;
        } else if (!has_versions && owner_.cursor_step_ >= 0) {
            cursor_step = owner_.cursor_step_;
        }

        for (const SourceBinding& src : sources) {
            const auto vit = src.from->versions.find(src.resource);
            if (vit == src.from->versions.end() || vit->second.empty()) continue;
            const std::vector<Version>& ring = vit->second;
            auto resource_version = [&](const Version& v) {
                cd::ResourceVersion r;
                r.resource = src.as;
                r.step = v.step;
                r.serial = v.serial;
                r.count = v.count;
                r.width = v.width;
                r.height = v.height;
                r.format = v.format;
                r.elements = v.elements;
                r.owner = v.bytes;
                r.bytes = v.bytes->data();
                r.size = v.bytes->size();
                return r;
            };
            const auto up = std::upper_bound(ring.begin(), ring.end(), cursor_step,
                                             [](std::int64_t s, const Version& v) { return s < v.step; });
            const Version& chosen = (up == ring.begin()) ? ring.front() : *std::prev(up);
            const auto version = std::make_pair(src.from->epoch, chosen.serial);
            const auto key = p.id + "/" + src.as;
            const cd::ResourceVersion r = resource_version(chosen);
            if (rt.resource_step(src.as) != chosen.step || given_[key] != version ||
                given_revisions_[key] != rt.resource_revision(src.as)) {
                if (!rt.set_resource(r).ok()) continue;
            }
            const auto selected_revision = rt.resource_revision(src.as);
            bool prefetched = true;
            for (const auto& retained : ring) {
                if (!rt.prefetch_resource(resource_version(retained)).ok()) {
                    prefetched = false;
                    break;
                }
            }
            if (!prefetched) continue;
            if (rt.resource_revision(src.as) != selected_revision && !rt.set_resource(r).ok()) continue;
            given_[key] = version;
            given_revisions_[key] = rt.resource_revision(src.as);
        }

        in->params = pack_params(p.piece, p.values);
        in->selection = owner_.selection_;
        in->cursor_step = cursor_step;
        in->latest_step = latest;
        in->live = owner_.cursor_live_;
        const std::uint64_t prev_moves = given_moves_[p.id];
        in->cursor_moved = prev_moves != owner_.cursor_moves_;
        given_moves_[p.id] = owner_.cursor_moves_;
        in->epoch = epoch;
    }

    void status(const cd::DrawRuntime& rt) override {
        auto it = owner_.programs_.find(rt.instance().program);
        if (it == owner_.programs_.end()) return;
        it->second->shown = rt.status();
        it->second->reported = true;
    }

private:
    WebPrograms& owner_;
    std::string panel_;
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> given_;
    std::map<std::string, std::uint64_t> given_revisions_;
    std::map<std::string, std::uint64_t> given_moves_;
};

WebPrograms::WebPrograms(WGPUDevice device) : device_(device) {}

void WebPrograms::set_cursor(std::int64_t step, bool live) {
    const bool changed = (cursor_live_ != live) || (cursor_step_ != step);
    cursor_live_ = live;
    cursor_step_ = step;
    if (changed) ++cursor_moves_;
}

void WebPrograms::clear_resources() {
    for (auto& [id, p] : programs_) {
        if (!p->versions.empty()) {
            p->versions.clear();
            ++p->epoch;
        }
    }
    ++cursor_moves_;
}

std::uint32_t WebPrograms::pick_id_of(const std::string& program) const {
    const auto it = programs_.find(program);
    return it == programs_.end() ? 0u : it->second->pick_id;
}
WebPrograms::~WebPrograms() = default;

void WebPrograms::on_program(const caliper_net::wire::Program& m) {
    if (m.op == CALIPER_NET_PROGRAM_REMOVE) {
        if (programs_.erase(m.id)) ++revision_;
        return;
    }
    if (m.op == CALIPER_NET_PROGRAM_PARAMS) {
        auto it = programs_.find(m.id);
        if (it != programs_.end() && m.params.is_object())
            for (const auto& [name, v] : m.params.members()) it->second->values.set(name, v);
        return;
    }
    if (m.op != CALIPER_NET_PROGRAM_SET || !m.piece.is_object()) return;   // the one-pass form draws no piece
    if (!takes_program(programs_, m.id)) return;   // past the most programs of one producer
    auto p = std::make_unique<Program>();
    p->id = m.id;
    p->panel = m.panel.value_or("");
    if (m.params.is_object()) p->values = m.params;
    // A program set again keeps its pick id and its resources' newest versions.
    if (auto old = programs_.find(m.id); old != programs_.end()) {
        p->pick_id = old->second->pick_id;
        p->versions = std::move(old->second->versions);
        p->epoch = old->second->epoch + 1;
    } else {
        p->pick_id = next_pick_++;
    }
    p->revision = ++revision_;
    p->refused = decode_program(m, &p->piece, &p->instance);
    if (p->refused.ok()) {
        p->published = published_sizes(p->piece);
        p->keep_limits.clear();
        for (const cs::Resource& res : p->piece.resources) {
            if (!res.publish) continue;
            p->keep_limits[res.id] =
                std::clamp<std::uint32_t>(res.keep.value_or(cs::piece_limits::kKeepDefault), 1u, cs::piece_limits::kKeepMax);
        }
    }
    // The kept versions of a program set again: only those that its new piece publishes, within their sizes.
    for (auto v = p->versions.begin(); v != p->versions.end();) {
        const auto d = p->published.find(v->first);
        if (d == p->published.end()) {
            v = p->versions.erase(v);
            continue;
        }
        auto& ring = v->second;
        ring.erase(std::remove_if(ring.begin(), ring.end(), [&](const Version& ver) {
            return !ver.bytes || ver.count > d->second.count || ver.bytes->size() > d->second.bytes;
        }), ring.end());
        const std::uint32_t keep = keep_limit_of(p->keep_limits, v->first);
        if (ring.size() > keep) ring.erase(ring.begin(), ring.begin() + static_cast<std::ptrdiff_t>(ring.size() - keep));
        v = ring.empty() ? p->versions.erase(v) : std::next(v);
    }
    if (p->refused.ok()) p->refused = p->check.start(device_, p->piece);
    if (!p->refused.ok()) p->checked = true;
    programs_[m.id] = std::move(p);
}

void WebPrograms::on_resource(const caliper_net::wire::Resource& part, bool allow_earlier_steps) {
    // The parts of a version in parts are put together first: a version is shown whole or not at all.
    caliper_net::wire::WholeResource whole;
    std::string err;
    if (parts_.add(part, &whole, &err) != caliper_net::wire::SplitResources::Result::Whole) return;
    const caliper_net::wire::Resource& r = whole.resource;
    auto it = programs_.find(r.program);
    if (it == programs_.end()) return;   // a resource before its program: the next version follows it
    Program& p = *it->second;
    if (!keeps_version(p.published, r)) return;   // no resource that the piece publishes, or above its size
    if (r.data.size > kKeptBytesMax) return;      // a single version larger than the cap can never fit
    const std::int64_t step = std::int64_t(std::min<std::uint64_t>(r.step, std::uint64_t(INT64_MAX)));

    auto& ring = p.versions[r.resource];
    if (!allow_earlier_steps && !ring.empty() && step < ring.back().step) {
        // Live stream stepped backwards (run restart or fork): start a fresh ring and epoch.
        ring.clear();
        ++p.epoch;
    }

    const std::uint32_t keep = keep_limit_of(p.keep_limits, r.resource);
    const auto existing = std::lower_bound(ring.begin(), ring.end(), step,
                                           [](const Version& v, std::int64_t s) { return v.step < s; });
    const bool replacing = existing != ring.end() && existing->step == step;
    if (replacing) {
        // Erase same-step entry before byte-cap accounting so it can never be double-subtracted.
        ring.erase(existing);
    } else if (ring.size() >= keep) {
        if (step < ring.front().step) {
            if (ring.empty()) p.versions.erase(r.resource);
            return;
        }
        // Evict entries that the ring's own keep limit (including keep == 1) will drop anyway.
        const std::size_t drop_n = ring.size() - keep + 1;
        ring.erase(ring.begin(), ring.begin() + static_cast<std::ptrdiff_t>(drop_n));
    }

    // All kept versions stay within kKeptBytesMax: evict oldest entries from multi-version rings first,
    // then single-version slots from other resources (oldest step first), then this ring's sole older version.
    std::uint64_t kept = 0;
    for (const auto& [id, q] : programs_) {
        for (const auto& [rid, vec] : q->versions) {
            for (const Version& v : vec) {
                if (v.bytes) kept += v.bytes->size();
            }
        }
    }
    while (kept + r.data.size > kKeptBytesMax) {
        std::vector<Version>* victim = nullptr;
        std::uint64_t victim_bytes = 0;
        std::int64_t victim_step = std::numeric_limits<std::int64_t>::max();
        for (auto& [id, q] : programs_) {
            for (auto& [rid, vec] : q->versions) {
                if (vec.size() < 2) continue;
                std::uint64_t total = 0;
                for (const Version& v : vec) {
                    if (v.bytes) total += v.bytes->size();
                }
                const std::int64_t oldest = vec.front().step;
                if (total > victim_bytes || (total == victim_bytes && oldest < victim_step)) {
                    victim_bytes = total;
                    victim_step = oldest;
                    victim = &vec;
                }
            }
        }
        if (victim) {
            const std::uint64_t dropped = victim->front().bytes ? victim->front().bytes->size() : 0;
            victim->erase(victim->begin());
            kept = kept >= dropped ? (kept - dropped) : 0;
            continue;
        }

        // No multi-version rings remain: evict the oldest single-version slot from another resource/program.
        Program* other_prog = nullptr;
        std::string other_rid;
        std::int64_t other_step = std::numeric_limits<std::int64_t>::max();
        std::uint64_t other_bytes = 0;
        for (auto& [id, q] : programs_) {
            for (auto& [rid, vec] : q->versions) {
                if (&vec == &ring || vec.empty()) continue;
                const std::int64_t s = vec.front().step;
                const std::uint64_t b = vec.front().bytes ? vec.front().bytes->size() : 0;
                if (!other_prog || s < other_step || (s == other_step && b > other_bytes)) {
                    other_prog = q.get();
                    other_rid = rid;
                    other_step = s;
                    other_bytes = b;
                }
            }
        }
        if (other_prog) {
            other_prog->versions.erase(other_rid);
            kept = kept >= other_bytes ? (kept - other_bytes) : 0;
            continue;
        }

        // Only this resource's single version remains: allow a newer step to replace it.
        if (ring.size() == 1 && step >= ring.front().step) {
            const std::uint64_t dropped = ring.front().bytes ? ring.front().bytes->size() : 0;
            ring.erase(ring.begin());
            kept = kept >= dropped ? (kept - dropped) : 0;
            continue;
        }
        break;
    }
    if (kept + r.data.size > kKeptBytesMax) {
        if (ring.empty()) p.versions.erase(r.resource);
        return;
    }

    Version nv;
    nv.step = step;
    nv.serial = ++resource_serial_;
    nv.count = r.count;
    nv.width = r.width.value_or(0);
    nv.height = r.height.value_or(0);
    nv.format = r.format.value_or(std::string());
    nv.elements = r.elements;
    nv.bytes = whole.keep ? whole.keep
                          : std::make_shared<const std::vector<std::uint8_t>>(r.data.data, r.data.data + r.data.size);

    const auto pos = std::lower_bound(ring.begin(), ring.end(), step,
                                      [](const Version& v, std::int64_t s) { return v.step < s; });
    if (pos != ring.end() && pos->step == step) {
        *pos = std::move(nv);
    } else {
        ring.insert(pos, std::move(nv));
    }
    while (ring.size() > keep) ring.erase(ring.begin());
}

void WebPrograms::pump(const std::vector<std::string>& device_errors) {
    for (auto& [id, p] : programs_) {
        if (p->checked || !p->check.done()) continue;
        p->checked = true;
        p->refused = p->check.verdict();
        ++revision_;
    }
    if (device_errors.size() < errors_seen_) errors_seen_ = 0;   // the list is capped and may restart
    for (std::size_t i = errors_seen_; i < device_errors.size(); ++i)
        for (auto& [id, p] : programs_) {
            if (!p->refused.ok()) continue;
            cd::Verdict v = refusal_of_error(id, device_errors[i]);
            if (v.ok()) continue;
            p->refused = std::move(v);
            p->checked = true;
            ++revision_;
        }
    errors_seen_ = device_errors.size();
}

cd::DrawFeed* WebPrograms::feed(const std::string& panel) {
    std::unique_ptr<PanelFeed>& f = feeds_[panel];
    if (!f) f = std::make_unique<PanelFeed>(*this, panel);
    return f.get();
}

std::vector<std::string> WebPrograms::panels() const {
    std::vector<std::string> out;
    for (const auto& [id, p] : programs_)
        if (!p->panel.empty() && std::find(out.begin(), out.end(), p->panel) == out.end()) out.push_back(p->panel);
    return out;
}

std::string WebPrograms::status_json() const {
    Json out = Json::array();
    for (const auto& [id, p] : programs_) {
        Json j = Json::object();
        j.set("id", id);
        j.set("panel", p->panel);
        const cd::Verdict& err = !p->refused.ok() ? p->refused : p->shown.error;
        std::string state = !p->refused.ok() ? "refused" : !p->checked ? "checking"
                                                       : p->reported ? state_name(p->shown.state)
                                                                     : "waiting";
        j.set("state", state);
        j.set("code", err.code);
        j.set("message", err.message);
        j.set("where", err.where);
        j.set("line", std::uint64_t(err.line));
        j.set("column", std::uint64_t(err.column));
        j.set("warning_code", p->shown.warning.code);
        j.set("warning", p->shown.warning.message);
        std::int64_t step = p->reported ? p->shown.resource_step : -1;
        if (step < 0) {
            for (const auto& [rid, ring] : p->versions)
                if (!ring.empty()) step = std::max(step, ring.back().step);
        }
        j.set("step", step);
        j.set("frames", std::uint64_t(p->shown.frames));
        j.set("draws", std::uint64_t(p->shown.draws));
        j.set("instances", std::uint64_t(p->shown.instances));
        out.push(std::move(j));
    }
    return out.dump();
}

}  // namespace caliper_web
