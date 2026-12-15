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

#include <cstdio>
#include <limits>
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

// The workspace pieces that the blueprint's programs pin, once each.
std::vector<std::pair<std::string, std::uint32_t>> workspace_pins(const blueprint::Blueprint& bp) {
    std::set<std::pair<std::string, std::uint32_t>> pins;
    for (const blueprint::Program& p : bp.programs)
        if (p.piece && p.piece->from == blueprint::PieceFrom::workspace) pins.insert({p.piece->name, p.piece->version});
    return {pins.begin(), pins.end()};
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
    PageSnapshotWrite(PageSnapshot snapshot, std::string workspace, std::vector<std::pair<std::string, std::uint32_t>> pins)
        : snapshot_(std::move(snapshot)), workspace_(std::move(workspace)), pins_(std::move(pins)) {}

    json write() const override {
        json out = page_snapshot_json(snapshot_);
        if (snapshot_.blueprint_text) {
            std::vector<SnapshotPiece> pieces;
            for (const auto& [name, version] : pins_) pieces.push_back(workspace_snapshot_piece(workspace_, name, version));
            out["blueprint"]["pieces"] = snapshot_pieces_json(pieces);
        }
        return out;
    }

private:
    const PageSnapshot snapshot_;
    const std::string workspace_;
    const std::vector<std::pair<std::string, std::uint32_t>> pins_;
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
    std::vector<std::pair<std::string, std::uint32_t>> pins;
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
    if (const auto s = args.find("cursor_step"); s != args.end() && s->is_number_integer()) {
        cursor.live = false;
        cursor.step = s->get<std::int64_t>();
    }
    const ChainContext chain{nullptr, nullptr, cursor.step, cursor.live};
    const std::string text = blueprint::to_snapshot_text(saved);
    Mix b;
    b.str(text);
    snap.blueprint_version = b.hex();
    const bool send_blueprint = str_arg(args, "known_blueprint") != snap.blueprint_version;
    if (send_blueprint) snap.blueprint_text = text;
    const std::uint64_t revision = catalog->revision();
    Mix m;
    m.str(snap.blueprint_version);
    m.u64(revision);
    m.u64(cursor.live);
    m.i64(cursor.step);
    for (const blueprint::Panel& p : saved.panels) m.u64(panel_generation(saved, p.id, sources, &chain));
    snap.frame_version = m.hex();
    if (str_arg(args, "known_frame") != snap.frame_version) {
        PageFrame f;
        f.catalog_revision = revision;
        for (const blueprint::Panel& p : saved.panels)
            f.panels.push_back(std::make_shared<const PanelData>(resolve_panel(saved, p.id, *store, options.resolve, &sources, &chain)));
        if (!cursor.live) f.page_step = cursor.step;
        snap.frame = std::move(f);
    } else if (!send_blueprint) {
        return CommandOutput::ok(page_snapshot_json(snap));
    }
    CommandOutput out = CommandOutput::ok(json::object());
    out.deferred = std::make_shared<PageSnapshotWrite>(std::move(snap), workspace,
                                                       send_blueprint ? workspace_pins(saved)
                                                                      : std::vector<std::pair<std::string, std::uint32_t>>{});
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
        c.pins = workspace_pins(*bp);
        c.text_sources = bound_text_sources(*bp);
        c.panels.clear();
    }
    snap.blueprint_version = c.version;
    const bool send_blueprint = str_arg(args, "known_blueprint") != c.version;
    if (send_blueprint) snap.blueprint_text = c.text;

    // The frame's version: everything that the frame holds, read without resolving anything.
    const CursorState cursor = history.cursor();
    std::optional<std::int64_t> page_step;
    if (const auto s = args.find("cursor_step"); s != args.end() && s->is_number_integer()) page_step = s->get<std::int64_t>();
    const ChainContext chain{&values, &history, page_step ? *page_step : cursor.step, page_step ? false : cursor.live};
    const std::int64_t at_step =
        page_step ? *page_step : (cursor.live ? std::numeric_limits<std::int64_t>::max() : cursor.step);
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
        if (!send_blueprint) return CommandOutput::ok(page_snapshot_json(snap));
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
    CommandOutput out = CommandOutput::ok(json::object());
    out.deferred = std::make_shared<PageSnapshotWrite>(std::move(snap), workspace,
                                                       send_blueprint ? c.pins : std::vector<std::pair<std::string, std::uint32_t>>{});
    return out;
}

}  // namespace caliper_builder
