// page.snapshot (page_snapshot.h): the snapshot of the session that Caliper Web's instrument page
// draws from. The handler runs on the frame thread, as the run control asks (run_control.h). It only
// compares versions, resolves the panels whose data changed and hands an immutable snapshot over;
// the snapshot is written as JSON later, off the frame thread (DeferredResult), and the workspace
// pieces that the blueprint pins are read there too, never on the frame thread.
#include "caliper_codes.gen.h"
#include "session_internal.h"

#include <caliper_builder/blueprint/control.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/evaluation_scope.h>
#include <caliper_builder/session/page_snapshot.h>
#include <caliper_builder/session/panel_data.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/program_host.h>
#include <caliper_builder/session/runner_commands.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <string_view>
#include <utility>

namespace caliper_builder {

namespace {

using nlohmann::json;
using namespace session_internal;

// FNV-1a over the parts of a version.
struct Mix {
    std::uint64_t h = 1469598103934665603ull;
    void bytes(const void* p, std::size_t n) {
        const auto* b = static_cast<const unsigned char*>(p);
        for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    }
    void str(const std::string& s) {
        u64(s.size());
        bytes(s.data(), s.size());
    }
    void u64(std::uint64_t v) { bytes(&v, sizeof v); }
    void i64(std::int64_t v) { bytes(&v, sizeof v); }
    void dbl(double v) { bytes(&v, sizeof v); }
    std::string hex() const {
        char out[17];
        std::snprintf(out, sizeof out, "%016llx", static_cast<unsigned long long>(h));
        return out;
    }
};

bool has_workspace_pins(const blueprint::Blueprint& bp) {
    return std::any_of(bp.programs.begin(), bp.programs.end(), [](const blueprint::Program& p) {
        return p.piece && p.piece->from == blueprint::PieceFrom::workspace;
    });
}

// The sources whose kept value at the cursor a bound text reads (blueprint_annotations.cpp): the
// fields of a text panel's bound text and of the panels' annotations that name a source.
std::vector<std::string> bound_text_sources(const blueprint::Blueprint& bp) {
    std::set<std::string> out;
    auto add = [&out](const blueprint::BoundText& t) {
        for (const auto& [name, field] : t.fields)
            if (const std::string* s = std::get_if<std::string>(&field)) out.insert(*s);
    };
    for (const blueprint::Panel& p : bp.panels) {
        if (p.options.bound_text) add(*p.options.bound_text);
        for (const blueprint::Annotation& a : p.annotations)
            if (a.text) add(*a.text);
    }
    return {out.begin(), out.end()};
}

// Match the resources read by the draw host and the selected UI program of each panel.
std::set<std::string> snapshot_resource_keys(const blueprint::Blueprint& bp,
                                             const std::map<std::string, FoundPiece>& pieces) {
    std::map<std::string, const blueprint::Resource*> published;
    for (const auto& [id, resolved] : pieces)
        if (!resolved.error)
            for (const blueprint::Resource& resource : resolved.piece.resources)
                if (resource.publish) published.emplace(id + "/" + resource.id, &resource);

    std::set<std::string> keys;
    std::map<std::string, blueprint::CameraMode> cameras;
    std::set<std::string> ui_panels;
    for (const blueprint::Program& program : bp.programs) {
        if (!program.panel || !program.piece) continue;
        const blueprint::Panel* panel = bp.find_panel(*program.panel);
        if (!panel || (panel->primitive != blueprint::Primitive::scene && panel->primitive != blueprint::Primitive::ui))
            continue;
        const FoundPiece& resolved = pieces.at(program.id);
        const blueprint::Piece& piece = resolved.piece;
        const bool first_ui = panel->primitive == blueprint::Primitive::ui && piece.ui && ui_panels.insert(panel->id).second;
        if (resolved.error) continue;
        const bool ui = first_ui && piece.files.count("ui.luau") && !piece.files.at("ui.luau").empty();
        if (ui) {
            // A UI script can compute a qualified resource name at draw time.
            for (const auto& resource : published) keys.insert(resource.first);
            return keys;
        }
        const bool draw = piece.draw && programs::resolve_imports(piece).verdict.ok() &&
                          cameras.try_emplace(panel->id, piece.draw->camera).first->second == piece.draw->camera;
        if (!draw) continue;

        for (const blueprint::Resource& resource : piece.resources)
            if (resource.publish) keys.insert(program.id + "/" + resource.id);
        for (const auto& [slot, binding] : program.bind) {
            constexpr std::string_view prefix = "program:";
            if (binding.compare(0, prefix.size(), prefix) != 0) continue;
            const auto dependency = published.find(binding.substr(prefix.size()));
            if (dependency == published.end()) continue;
            const auto input = std::find_if(
                piece.inputs.begin(), piece.inputs.end(), [&name = slot](const blueprint::PieceInput& i) {
                    return i.name == name && i.kind == blueprint::InputKind::buffer;
                });
            if (input != piece.inputs.end() && dependency->second->kind == blueprint::ResourceKind::buffer &&
                programs::check_buffer_binding(*input, dependency->second->layout).ok())
                keys.insert(dependency->first);
        }
    }
    return keys;
}

void finish_snapshot_resources(PageSnapshot& snap, const blueprint::Blueprint& bp,
                               const std::map<std::string, FoundPiece>& pieces) {
    auto& resources = snap.frame->resources;
    const auto keys = snapshot_resource_keys(bp, pieces);
    std::uint64_t bytes = 0;
    resources.erase(std::remove_if(resources.begin(), resources.end(), [&](const SnapshotResource& resource) {
        if (!keys.count(resource.kept.key) || !resource.at || !resource.at->bytes ||
            resource.at->nbytes() > kViewerResourceBytesMax - bytes)
            return true;
        bytes += resource.at->nbytes();
        return false;
    }), resources.end());

    if (resources.empty()) return;
    Mix m;
    m.str(snap.frame_version);
    for (const auto& [kept, at] : resources) {
        m.str(kept.key);
        m.i64(kept.first);
        m.i64(kept.last);
        m.i64(kept.versions);
        m.u64(kept.keep);
        m.i64(kept.stride);
        m.u64(kept.bytes);
        m.u64(kept.fields.size());
        for (const ResourceField& field : kept.fields) {
            m.str(field.name);
            m.str(field.type);
            m.u64(field.offset);
        }
        m.u64(at->serial);
    }
    snap.frame_version = m.hex();
}

// The snapshot as the handler hands it over, written when its text is needed. The pinned workspace
// pieces are read from the workspace folder here, off the frame thread, through the same reads as the
// app's folder form.
class PageSnapshotWrite final : public DeferredResult {
public:
    PageSnapshotWrite(PageSnapshot snapshot, std::string workspace, std::shared_ptr<const blueprint::Blueprint> pinned_blueprint,
                      std::string known_blueprint, std::string known_frame)
        : snapshot_(std::move(snapshot)), workspace_(std::move(workspace)), pinned_blueprint_(std::move(pinned_blueprint)),
          known_blueprint_(std::move(known_blueprint)), known_frame_(std::move(known_frame)) {}

    json write() const override {
        const bool has_text_values = snapshot_.frame && !snapshot_.frame->kept_values.empty();
        if (!pinned_blueprint_ && !has_text_values) return page_snapshot_json(snapshot_);
        PageSnapshot snapshot = snapshot_;
        if (pinned_blueprint_) finish_programs(snapshot);
        // History can replace a bound text value at the same step without a panel change.
        // Hash the bytes of the captured tensors off the frame thread, before the final comparison.
        if (has_text_values) {
            Mix m;
            m.str(snapshot.frame_version);
            for (const auto& [source, step, value] : snapshot.frame->kept_values) {
                m.str(source);
                m.i64(step);
                m.u64(static_cast<std::uint64_t>(value.dtype()));
                m.u64(value.shape().size());
                for (const auto dim : value.shape()) m.i64(dim);
                m.u64(value.nbytes());
                m.bytes(value.data(), value.nbytes());
            }
            snapshot.frame_version = m.hex();
        }
        if (snapshot.frame_version == known_frame_) snapshot.frame.reset();
        return page_snapshot_json(snapshot);
    }

private:
    void finish_programs(PageSnapshot& snapshot) const {
        const bool has_resources = snapshot.frame && !snapshot.frame->resources.empty();
        const PieceLibrary& library = PieceLibrary::builtin();
        const blueprint::Blueprint& bp = *pinned_blueprint_;
        std::map<std::string, FoundPiece> programs;
        std::map<std::pair<std::string, std::uint32_t>, const FoundPiece*> pins;
        for (const blueprint::Program& program : bp.programs) {
            if (!program.piece) continue;
            const blueprint::PieceRef& ref = *program.piece;
            const bool workspace_piece = ref.from == blueprint::PieceFrom::workspace;
            if (!workspace_piece && !has_resources) continue;
            const auto key = std::make_pair(ref.name, ref.version);
            if (workspace_piece && !has_resources) {
                const auto pin = pins.find(key);
                if (pin != pins.end() && !pin->second->error) continue;
            }
            const auto& found = programs.emplace(program.id, resolve_viewer_piece(library, workspace_, bp, program)).first->second;
            if (!workspace_piece) continue;
            auto [it, inserted] = pins.try_emplace(key, &found);
            // A file set travels once when at least one program has permission to read it.
            if (!inserted && it->second->error &&
                (!found.error || found.error.code == caliper_codes::kProgramNeedsReview)) it->second = &found;
        }

        if (!pins.empty()) {
            Mix version;
            version.str(snapshot.blueprint_version);
            for (const auto& [key, found] : pins) {
                const auto& [name, revision] = key;
                SnapshotPiece piece;
                piece.name = name;
                piece.version = revision;
                piece.error = found->error;
                if (!piece.error) {
                    piece.manifest = blueprint::piece_to_toml(found->piece);
                    if (piece.manifest.empty()) {
                        piece.error = Error(programs::kPieceBadManifest, "The verified piece manifest could not be written.");
                        for (auto& [id, candidate] : programs)
                            if (candidate.from == blueprint::PieceFrom::workspace &&
                                candidate.piece.name == name && candidate.piece.version == revision)
                                candidate.error = piece.error;
                    }
                }
                version.str(piece.name);
                version.u64(piece.version);
                if (piece.error) {
                    version.str(piece.error.code);
                    version.str(piece.error.message);
                    version.str(piece.error.where);
                } else {
                    version.str(found->piece.hash);
                }
                snapshot.pieces.push_back(std::move(piece));
            }
            snapshot.blueprint_version = version.hex();
            if (snapshot.blueprint_version == known_blueprint_) {
                snapshot.blueprint_text.reset();
            } else {
                for (SnapshotPiece& piece : snapshot.pieces)
                    if (!piece.error) piece.files = pins.at({piece.name, piece.version})->piece.files;
            }
        }
        if (has_resources) finish_snapshot_resources(snapshot, bp, programs);
    }

    const PageSnapshot snapshot_;
    const std::string workspace_;
    const std::shared_ptr<const blueprint::Blueprint> pinned_blueprint_;
    const std::string known_blueprint_;
    const std::string known_frame_;
};

}  // namespace

// What the handler keeps between snapshots: the blueprint part of the document it last wrote, and
// the data of each panel with the key it was resolved under, so that a panel whose sources, cursor
// and references did not change is not resolved again. Frame thread only.
struct PageSnapshotCache {
    std::shared_ptr<const Document> doc;   // held, so that its address is never reused while kept
    bool staged = false;
    std::string text;
    std::string version;
    blueprint::Blueprint resolved_blueprint;
    bool has_workspace_pins = false;
    std::map<std::string, std::string> program_pins;
    std::vector<std::string> text_sources;
    std::map<std::string, std::pair<std::uint64_t, std::shared_ptr<const PanelData>>> panels;
    // The runner's last list: a frame never waits on the runner, thus while a start holds its lock the last
    // list stands, as on the app's page (ProjectLoading::run_status()).
    std::vector<RunEntry> run_entries;
};

// A saved instrument that the app does not have open, with the same reach as panel.data: its saved
// blueprint read by view_blueprint(), and each panel resolved by resolve_panel() without the session's
// values and kept steps, at the default cursor or the page's own held step, as panel.data reads such an
// instrument. No values, picks, cursor, kept steps, resources, run or notices: those belong to the open
// instrument. The pieces that it pins travel as they do for the open one.
CommandOutput Session::Impl::saved_page_snapshot(const CommandContext& ctx) {
    const json& args = ctx.invocation.args;
    PageSnapshot snap;
    snap.instrument = str_arg(args, "instrument");
    blueprint::Blueprint saved;
    if (Error e = view_blueprint(snap.instrument, std::string(), &saved)) return CommandOutput::fail(e);
    CursorState cursor;
    const auto requested_step = args.find("cursor_step");
    const bool page_live = requested_step != args.end() && requested_step->is_null();
    if (requested_step != args.end() && requested_step->is_number_integer()) {
        cursor.live = false;
        cursor.step = requested_step->get<std::int64_t>();
    }
    const ChainContext chain{nullptr, nullptr, cursor.step, cursor.live};
    std::string text = blueprint::to_snapshot_text(saved);
    Mix b;
    b.str(text);
    snap.blueprint_version = b.hex();
    const std::string known_blueprint = str_arg(args, "known_blueprint");
    const bool pinned = has_workspace_pins(saved);
    if (pinned || known_blueprint != snap.blueprint_version) snap.blueprint_text = std::move(text);
    // Resolve each panel against the same publication as its generation.
    const DataSources::Frame frame(sources);
    const std::uint64_t revision = catalog->revision();
    const std::string known_frame = str_arg(args, "known_frame");
    Mix m;
    m.str(snap.blueprint_version);
    m.str(workspace_generation);
    m.str(snap.instrument);
    m.u64(revision);
    m.u64(cursor.live);
    m.i64(cursor.step);
    m.u64(page_live);
    Mix probe = m;
    for (const blueprint::Panel& p : saved.panels) probe.u64(panel_generation(saved, p.id, sources, &chain));
    snap.frame_version = probe.hex();
    if (known_frame != snap.frame_version) {
        PageFrame f;
        f.workspace_generation = workspace_generation;
        f.catalog_revision = revision;
        for (const blueprint::Panel& p : saved.panels)
            f.panels.push_back(std::make_shared<const PanelData>(resolve_panel(saved, p.id, *store, options.resolve, &sources, &chain)));
        for (const auto& data : f.panels) m.u64(data->generation);
        snap.frame_version = m.hex();
        if (!cursor.live) f.page_step = cursor.step;
        f.page_live = page_live;
        snap.frame = std::move(f);
    } else if (!snap.blueprint_text) {
        return CommandOutput::ok(page_snapshot_json(snap));
    }
    std::shared_ptr<const blueprint::Blueprint> pinned_blueprint;
    if (pinned) pinned_blueprint = std::make_shared<const blueprint::Blueprint>(std::move(saved));
    CommandOutput out = CommandOutput::ok(json::object());
    out.deferred = std::make_shared<PageSnapshotWrite>(std::move(snap), workspace, std::move(pinned_blueprint),
                                                       known_blueprint, known_frame);
    return out;
}

CommandOutput Session::Impl::page_snapshot(const CommandContext& ctx) {
    const json& args = ctx.invocation.args;
    std::shared_ptr<const Document> d;
    {
        std::lock_guard<std::mutex> lock(doc_mutex);
        d = doc;
    }
    PageSnapshot snap;
    const std::string wanted = str_arg(args, "instrument");
    // The blueprint that the app's window shows: the open one, or while a staged one waits for its
    // check, the one shown before it.
    const blueprint::Blueprint* bp = nullptr;
    std::optional<std::string> instrument;
    if (d) {
        bp = !d->staged ? &d->blueprint : (d->displayed_blueprint ? &*d->displayed_blueprint : nullptr);
        instrument = !d->staged ? d->instrument_id : d->displayed_instrument_id;
    }
    snap.instrument = instrument.value_or(std::string());
    if (!wanted.empty() && (!bp || wanted != snap.instrument)) return saved_page_snapshot(ctx);
    if (!bp) return CommandOutput::ok(page_snapshot_json(snap));
    snap.open_in_app = true;

    if (!page_snapshots) page_snapshots = std::make_shared<PageSnapshotCache>();
    PageSnapshotCache& c = *page_snapshots;
    if (c.doc != d || c.staged != d->staged) {
        c.doc = d;
        c.staged = d->staged;
        c.resolved_blueprint = evaluation_blueprint(*bp, instrument, d->id);
        c.text = blueprint::to_snapshot_text(*bp);
        Mix m;
        m.str(c.text);
        c.version = m.hex();
        c.has_workspace_pins = has_workspace_pins(*bp);
        c.program_pins.clear();
        for (const blueprint::Program& program : bp->programs)
            if (program.piece && !program.piece->hash.empty()) c.program_pins.emplace(program.id, program.piece->hash);
        c.text_sources = bound_text_sources(*bp);
        c.panels.clear();
    }
    snap.blueprint_version = c.version;
    const std::string known_blueprint = str_arg(args, "known_blueprint");
    if (c.has_workspace_pins || known_blueprint != c.version) snap.blueprint_text = c.text;

    // The frame's version: everything that the frame holds, read without resolving anything.
    const blueprint::Blueprint& resolved = c.resolved_blueprint;
    const CursorState cursor = history.cursor();
    std::vector<std::int64_t> kept = history.kept_steps();
    const auto requested_step = args.find("cursor_step");
    const bool page_live = requested_step != args.end() && requested_step->is_null();
    std::optional<std::int64_t> page_step;
    if (requested_step != args.end() && requested_step->is_number_integer()) {
        const auto step = requested_step->get<std::int64_t>();
        page_step = kept.empty() ? step : std::clamp(step, cursor.first, cursor.latest);
    }
    const ChainContext chain{&values, &history, page_step.value_or(page_live ? cursor.latest : cursor.step),
                             page_live || (!page_step && cursor.live)};
    const std::int64_t at_step = chain.cursor_live ? std::numeric_limits<std::int64_t>::max() : chain.cursor_step;
    // Resolve each panel against the same publication as its generation.
    const DataSources::Frame frame(sources);
    const std::uint64_t revision = catalog->revision();
    Mix retained;
    if (!chain.cursor_live) {
        // A retained evaluation can change without a catalog generation change.
        std::set<std::string> seen;
        for (const blueprint::Source& source : resolved.sources) {
            const std::string& id = source.evaluation_catalog;
            if (id.empty() || !seen.insert(id).second) continue;
            retained.str(id);
            const auto evaluation = sources.read_evaluation(history, id, chain.cursor_step);
            retained.u64(evaluation ? evaluation->rank : 0);
            if (evaluation) retained.str(evaluation_frame_id(evaluation->frame));
        }
    }
    Mix m;
    m.str(c.version);
    m.str(workspace_generation);
    m.str(snap.instrument);
    m.u64(d->id);
    m.u64(revision);
    m.u64(retained.h);
    for (const auto& [key, version] : values.version_snapshot()) {
        m.u64(static_cast<std::uint64_t>(key.kind));
        m.str(key.id);
        m.u64(version);
    }
    m.i64(cursor.step);
    m.i64(cursor.first);
    m.i64(cursor.latest);
    m.u64(cursor.live);
    m.u64(cursor.playing);
    m.dbl(cursor.speed);
    m.i64(page_step.value_or(std::numeric_limits<std::int64_t>::min()));
    m.u64(page_live);
    m.u64(kept.size());
    for (const std::int64_t step : kept) m.i64(step);
    const std::string run = history.run();
    m.str(run);
    std::vector<SnapshotResource> resources;
    for (auto& [kept, version] : history.resources_at(c.program_pins, at_step))
        resources.push_back({std::move(kept), std::move(version)});
    const bool has_resources = !resources.empty();
    std::vector<SnapshotKeptValue> text_values;
    for (const std::string& source : c.text_sources)
        if (auto v = history.at(source, chain.cursor_step); v && v->second.sample_rate_hz() == 0)
            text_values.push_back({source, v->first, std::move(v->second)});
    RunControl* control = run_control.load();
    std::optional<RunState> run_state;
    json progress;
    // What the app page's loading surfaces read: the state of the run that the page waits for, and the
    // compile units of the attached script's programs, as ProjectLoading::run_status() and report() read them.
    std::string load_state;
    std::optional<caliper::LoadUnits> load_shaders;
    if (control) {
        run_state = control->state();
        load_state = run_state->state;
        if (run_state->attached)
            if (ProgramHost* host = program_host.load()) load_shaders = program_compile_units(host->status(), *bp);
        // Only the parameters and actions that the blueprint's controls bind, which the page draws: the
        // read reaches no more of the run than the controls of the open instrument show.
        std::set<std::string> params, actions;
        for (const blueprint::Control& ctl : bp->controls)
            if (const auto t = blueprint::parse_control_target(ctl.bind)) {
                if (t->kind == blueprint::ControlTarget::Kind::param) params.insert(t->name);
                if (t->kind == blueprint::ControlTarget::Kind::action) actions.insert(t->name);
            }
        std::vector<RunParam> kept_params;
        for (RunParam& rp : run_state->params)
            if (params.count(rp.name)) kept_params.push_back(std::move(rp));
        run_state->params = std::move(kept_params);
        std::vector<RunAction> kept_actions;
        for (RunAction& ra : run_state->actions)
            if (actions.count(ra.name)) kept_actions.push_back(std::move(ra));
        run_state->actions = std::move(kept_actions);
        progress = control->progress_state();
        m.str(run_state_snapshot_json(*run_state).dump());
        m.str(progress.dump());
    }
    if ((load_state.empty() || load_state == "none") && model_runner.load()) {
        if (auto fresh = model_runner.load()->try_list()) c.run_entries = std::move(*fresh);
        load_state = run_load_state(load_state, run_state && run_state->attached, run, c.run_entries);
    }
    switch (page_run_transition.load()) {
        case Session::PageRunTransition::starting: load_state = "starting"; break;
        // An old run can itself have failed. Only this state describes the requested launch.
        case Session::PageRunTransition::failed: load_state = "restart_failed"; break;
        case Session::PageRunTransition::none: break;
    }
    m.str(load_state);
    m.u64(load_shaders ? 1 : 0);
    if (load_shaders) {
        m.i64(load_shaders->done);
        m.i64(load_shaders->total);
    }
    std::map<std::string, SnapshotNotice> notices;
    {
        std::lock_guard<std::mutex> lock(page_notices_mutex);
        if (page_notices) notices = page_notices();
    }
    for (const auto& [panel, n] : notices) {
        m.str(panel);
        m.str(n.command);
        m.str(n.error.code);
        m.str(n.error.message);
        m.str(n.error.where);
    }
    Mix probe = m;
    std::vector<std::uint64_t> generations;
    for (const blueprint::Panel& p : bp->panels) {
        generations.push_back(panel_generation(resolved, p.id, sources, &chain));
        probe.u64(generations.back());
    }
    snap.frame_version = probe.hex();
    const std::string known_frame = str_arg(args, "known_frame");
    if (!has_resources && text_values.empty() && known_frame == snap.frame_version) {
        if (!snap.blueprint_text) return CommandOutput::ok(page_snapshot_json(snap));
    } else {
        PageFrame f;
        f.workspace_generation = workspace_generation;
        f.catalog_revision = revision;
        const auto cache_key = [&](std::uint64_t generation) {
            Mix key;
            key.u64(generation);
            key.u64(revision);
            key.str(run);
            key.i64(cursor.first);
            key.u64(retained.h);
            key.i64(chain.cursor_step);
            key.u64(chain.cursor_live);
            return key.h;
        };
        const auto resolve = [&](const std::string& id) {
            auto data = std::make_shared<const PanelData>(resolve_panel(resolved, id, *store, options.resolve, &sources, &chain));
            c.panels.insert_or_assign(id, std::make_pair(cache_key(data->generation), data));
            return data;
        };
        std::vector<std::size_t> reused;
        for (std::size_t i = 0; i < bp->panels.size(); ++i) {
            const std::string& id = bp->panels[i].id;
            const auto it = c.panels.find(id);
            if (it != c.panels.end() && it->second.first == cache_key(generations[i])) {
                reused.push_back(i);
                f.panels.push_back(it->second.second);
            } else {
                f.panels.push_back(resolve(id));
            }
        }
        // A feed without a served set pins its publication on the first read. If a miss
        // pinned newer data, resolve the cached group together against the same frame.
        if (reused.size() < f.panels.size() && std::any_of(reused.begin(), reused.end(), [&](std::size_t i) {
                return generations[i] != panel_generation(resolved, bp->panels[i].id, sources, &chain);
            }))
            for (const auto i : reused) f.panels[i] = resolve(bp->panels[i].id);
        for (const auto& data : f.panels) m.u64(data->generation);
        snap.frame_version = m.hex();
        for (const blueprint::StateVar& sv : bp->states) {
            blueprint::Reference ref;
            ref.kind = blueprint::Reference::Kind::state;
            ref.target = sv.id;
            f.states[sv.id] = values.value(ref);
        }
        for (const blueprint::Control& ctl : bp->controls)
            if (json v = values.control_value(ctl.id); !v.is_null()) f.controls[ctl.id] = std::move(v);
        for (const blueprint::Panel& p : bp->panels)
            if (std::optional<PickFields> pick = values.last_pick(p.id)) f.picks[p.id] = std::move(*pick);
        f.run = run;
        f.cursor = cursor;
        f.page_step = page_step;
        f.page_live = page_live;
        f.kept_steps = std::move(kept);
        f.resources = std::move(resources);
        f.kept_values = std::move(text_values);
        f.run_state = std::move(run_state);
        f.progress = std::move(progress);
        f.load_state = std::move(load_state);
        f.load_shaders = load_shaders;
        f.notices = std::move(notices);
        snap.frame = std::move(f);
    }
    std::shared_ptr<const blueprint::Blueprint> pinned_blueprint;
    if (c.has_workspace_pins || has_resources) pinned_blueprint = std::shared_ptr<const blueprint::Blueprint>(d, bp);
    CommandOutput out = CommandOutput::ok(json::object());
    out.deferred = std::make_shared<PageSnapshotWrite>(std::move(snap), workspace, std::move(pinned_blueprint),
                                                       known_blueprint, known_frame);
    return out;
}

}  // namespace caliper_builder
