// page.snapshot (page_snapshot.h): the snapshot of the session that Caliper Web's instrument page
// draws from. The handler runs on the frame thread, as the run control asks (run_control.h). It only
// compares versions, resolves the panels whose data changed and hands an immutable snapshot over;
// the snapshot is written as JSON later, off the frame thread (DeferredResult), and the workspace
// pieces that the blueprint pins are read there too, never on the frame thread.
#include "caliper_codes.gen.h"
#include "session_internal.h"

#include <caliper_builder/blueprint/control.h>
#include <caliper_builder/session/page_snapshot.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/program_host.h>
#include <caliper_builder/session/runner_commands.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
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

// The snapshot as the handler hands it over, written when its text is needed. The pinned workspace
// pieces are read from the workspace folder here, off the frame thread, through the same reads as the
// app's folder form.
class PageSnapshotWrite final : public DeferredResult {
public:
    PageSnapshotWrite(PageSnapshot snapshot, std::string workspace, std::shared_ptr<const blueprint::Blueprint> pinned_blueprint,
                      std::string known_blueprint)
        : snapshot_(std::move(snapshot)), workspace_(std::move(workspace)), pinned_blueprint_(std::move(pinned_blueprint)),
          known_blueprint_(std::move(known_blueprint)) {}

    json write() const override {
        json out = page_snapshot_json(snapshot_);
        if (!pinned_blueprint_) return out;

        const PieceLibrary& library = PieceLibrary::builtin();
        const blueprint::Blueprint& bp = *pinned_blueprint_;
        std::map<std::pair<std::string, std::uint32_t>, FoundPiece> pins;
        for (const blueprint::Program& program : bp.programs) {
            if (!program.piece || program.piece->from != blueprint::PieceFrom::workspace) continue;
            const blueprint::PieceRef& ref = *program.piece;
            auto [it, inserted] = pins.try_emplace({ref.name, ref.version});
            if (!inserted && !it->second.error) continue;
            FoundPiece found = resolve_viewer_piece(library, workspace_, bp, program);
            // A file set travels once when at least one program has permission to read it.
            if (inserted || !found.error || found.error.code == caliper_codes::kProgramNeedsReview) it->second = std::move(found);
        }

        Mix version;
        version.str(snapshot_.blueprint_version);
        std::vector<SnapshotPiece> pieces;
        pieces.reserve(pins.size());
        for (auto& [key, found] : pins) {
            SnapshotPiece piece;
            piece.name = key.first;
            piece.version = key.second;
            piece.error = std::move(found.error);
            if (!piece.error) {
                // Use the same parsed piece and files that passed the pin and review checks.
                piece.manifest = blueprint::piece_to_toml(found.piece);
                if (piece.manifest.empty())
                    piece.error = Error(programs::kPieceBadManifest, "The verified piece manifest could not be written.");
                else
                    piece.files = std::move(found.piece.files);
            }
            version.str(piece.name);
            version.u64(piece.version);
            if (piece.error) {
                version.str(piece.error.code);
                version.str(piece.error.message);
                version.str(piece.error.where);
            } else {
                version.str(found.piece.hash);
            }
            pieces.push_back(std::move(piece));
        }
        const std::string effective = version.hex();
        out["blueprint_version"] = effective;
        if (effective == known_blueprint_)
            out.erase("blueprint");
        else
            out["blueprint"]["pieces"] = snapshot_pieces_json(pieces);
        return out;
    }

private:
    const PageSnapshot snapshot_;
    const std::string workspace_;
    const std::shared_ptr<const blueprint::Blueprint> pinned_blueprint_;
    const std::string known_blueprint_;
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
    bool has_workspace_pins = false;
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
    Mix m;
    m.str(snap.blueprint_version);
    m.u64(revision);
    m.u64(cursor.live);
    m.i64(cursor.step);
    m.u64(page_live);
    for (const blueprint::Panel& p : saved.panels) m.u64(panel_generation(saved, p.id, sources, &chain));
    snap.frame_version = m.hex();
    if (str_arg(args, "known_frame") != snap.frame_version) {
        PageFrame f;
        f.catalog_revision = revision;
        for (const blueprint::Panel& p : saved.panels)
            f.panels.push_back(std::make_shared<const PanelData>(resolve_panel(saved, p.id, *store, options.resolve, &sources, &chain)));
        if (!cursor.live) f.page_step = cursor.step;
        f.page_live = page_live;
        snap.frame = std::move(f);
    } else if (!snap.blueprint_text) {
        return CommandOutput::ok(page_snapshot_json(snap));
    }
    std::shared_ptr<const blueprint::Blueprint> pinned_blueprint;
    if (pinned) pinned_blueprint = std::make_shared<const blueprint::Blueprint>(std::move(saved));
    CommandOutput out = CommandOutput::ok(json::object());
    out.deferred = std::make_shared<PageSnapshotWrite>(std::move(snap), workspace, std::move(pinned_blueprint), known_blueprint);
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
        c.text = blueprint::to_snapshot_text(*bp);
        Mix m;
        m.str(c.text);
        c.version = m.hex();
        c.has_workspace_pins = has_workspace_pins(*bp);
        c.text_sources = bound_text_sources(*bp);
        c.panels.clear();
    }
    snap.blueprint_version = c.version;
    const std::string known_blueprint = str_arg(args, "known_blueprint");
    if (c.has_workspace_pins || known_blueprint != c.version) snap.blueprint_text = c.text;

    // The frame's version: everything that the frame holds, read without resolving anything.
    const CursorState cursor = history.cursor();
    const auto requested_step = args.find("cursor_step");
    const bool page_live = requested_step != args.end() && requested_step->is_null();
    std::optional<std::int64_t> page_step;
    if (requested_step != args.end() && requested_step->is_number_integer())
        page_step = requested_step->get<std::int64_t>();
    const ChainContext chain{&values, &history, page_step.value_or(page_live ? cursor.latest : cursor.step),
                             page_live || (!page_step && cursor.live)};
    const std::int64_t at_step = chain.cursor_live ? std::numeric_limits<std::int64_t>::max() : chain.cursor_step;
    // Resolve each panel against the same publication as its generation.
    const DataSources::Frame frame(sources);
    const std::uint64_t revision = catalog->revision();
    Mix m;
    m.str(c.version);
    m.u64(revision);
    std::vector<std::uint64_t> generations;
    for (const blueprint::Panel& p : bp->panels) {
        generations.push_back(panel_generation(*bp, p.id, sources, &chain));
        m.u64(generations.back());
    }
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
    std::vector<std::int64_t> kept = history.kept_steps();
    m.u64(kept.size());
    if (!kept.empty()) {
        m.i64(kept.front());
        m.i64(kept.back());
    }
    const std::string run = history.run();
    m.str(run);
    std::vector<SnapshotResource> resources;
    for (KeptResource& kr : history.kept_resources()) {
        SnapshotResource r;
        r.at = history.resource_at(kr.key, at_step);
        m.str(kr.key);
        m.u64(r.at ? r.at->serial : 0);
        r.kept = std::move(kr);
        resources.push_back(std::move(r));
    }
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
    }
    snap.frame_version = m.hex();
    if (str_arg(args, "known_frame") == snap.frame_version) {
        if (!snap.blueprint_text) return CommandOutput::ok(page_snapshot_json(snap));
    } else {
        PageFrame f;
        f.catalog_revision = revision;
        for (std::size_t i = 0; i < bp->panels.size(); ++i) {
            const std::string& id = bp->panels[i].id;
            Mix key;
            key.u64(generations[i]);
            key.u64(revision);
            key.i64(chain.cursor_step);
            key.u64(chain.cursor_live);
            auto it = c.panels.find(id);
            if (it == c.panels.end() || it->second.first != key.h) {
                auto data = std::make_shared<const PanelData>(resolve_panel(*bp, id, *store, options.resolve, &sources, &chain));
                it = c.panels.insert_or_assign(id, std::make_pair(key.h, std::move(data))).first;
            }
            f.panels.push_back(it->second.second);
        }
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
        for (const std::string& source : c.text_sources)
            if (auto v = history.at(source, chain.cursor_step)) f.kept_values.push_back({source, v->first, v->second});
        f.run_state = std::move(run_state);
        f.progress = std::move(progress);
        f.load_state = std::move(load_state);
        f.load_shaders = load_shaders;
        f.notices = std::move(notices);
        snap.frame = std::move(f);
    }
    std::shared_ptr<const blueprint::Blueprint> pinned_blueprint;
    if (c.has_workspace_pins) pinned_blueprint = std::shared_ptr<const blueprint::Blueprint>(d, bp);
    CommandOutput out = CommandOutput::ok(json::object());
    out.deferred = std::make_shared<PageSnapshotWrite>(std::move(snap), workspace, std::move(pinned_blueprint), known_blueprint);
    return out;
}

}  // namespace caliper_builder
