// The browser's mirror of the app's session (blueprint_mirror.h).
#include "blueprint_runtime/blueprint_mirror.h"

#include "../../caliper_codes.gen.h"
#include "names_gen.h"

#include <caliper_builder/blueprint/format.h>

#include <algorithm>
#include <functional>
#include <utility>

namespace caliper_host {

namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
using nlohmann::json;

namespace {

class MirrorHistory;

// A retained evaluation can replace the value at a held step without changing
// the source generation. Mix only the evaluation bindings this panel received.
std::uint64_t display_generation(const cb::PanelData& panel) {
    std::uint64_t generation = panel.generation;
    std::size_t binding = 0;
    const auto mix = [&](std::uint64_t value) {
        generation ^= value + 0x9e3779b97f4a7c15ull + (generation << 6) + (generation >> 2);
    };
    const auto evaluation = [&](const auto& source) {
        ++binding;
        if (source.evaluation_id.empty() && source.parent_evaluation.empty()) return;
        mix(binding);
        mix(std::hash<std::string>{}(source.evaluation_id));
        mix(std::hash<std::string>{}(source.parent_evaluation));
    };
    for (const auto& source : panel.sources) evaluation(source);
    for (const auto& slot : panel.slots) evaluation(slot);
    for (const auto& entity : panel.entities)
        for (const auto& slot : entity.slots) evaluation(slot);
    return generation;
}

// Each panel's data from the last frame. A panel that no frame gave yet waits, as a session's panel
// does before its first value.
class MirrorPanels final : public BlueprintPanelSource {
public:
    explicit MirrorPanels(const MirrorHistory& history) : history_(history) {}
    bool frame_held() const override;

    cb::PanelData resolve(const blueprint::Blueprint& bp, std::string_view panel_id) override {
        const auto it = data_.find(std::string(panel_id));
        if (it != data_.end()) {
            cb::PanelData data = *it->second.panel;
            data.generation = it->second.generation;
            return data;
        }
        cb::PanelData d;
        d.panel = std::string(panel_id);
        if (const blueprint::Panel* p = bp.find_panel(d.panel)) d.primitive = p->primitive;
        d.error = cb::Error(caliper_codes::kResolveWaiting, "Waiting for the app's first snapshot of this panel.", "");
        return d;
    }
    std::uint64_t revision() const override { return revision_; }
    std::uint64_t generation(const blueprint::Blueprint& bp, std::string_view panel_id) override {
        (void)bp;
        const auto it = data_.find(std::string(panel_id));
        return it != data_.end() ? it->second.generation : 0;
    }

    // The frame's panels. The runtime resolves every panel again when the catalog's revision moves,
    // and a panel alone when its generation moves, as with the app's own source.
    void set(const cb::PageFrame& f) {
        data_.clear();
        for (const auto& p : f.panels)
            if (p) data_[p->panel] = {p, display_generation(*p)};
        if (!has_revision_ || f.catalog_revision != catalog_revision_) {
            has_revision_ = true;
            catalog_revision_ = f.catalog_revision;
            ++revision_;
        }
    }
    void clear() {
        data_.clear();
        ++revision_;
    }

private:
    const MirrorHistory& history_;
    struct Panel {
        std::shared_ptr<const cb::PanelData> panel;
        std::uint64_t generation;
    };
    std::map<std::string, Panel> data_;
    std::uint64_t revision_ = 1;
    bool has_revision_ = false;
    std::uint64_t catalog_revision_ = 0;
};

// The app's cursor, kept steps, resources at the cursor and the kept values that bound texts read.
// The browser's own held cursor moves over the app's kept steps as the app's history moves its cursor
// (cursor_set, cursor_step, cursor_tick of history.h).
class MirrorHistory final : public cb::StepHistorySource {
public:
    std::string run() const override { return run_; }
    std::optional<cb::ResourceVersion> resource_at(const std::string& key, std::int64_t step) const override {
        for (const cb::SnapshotResource& r : resources_)
            if (r.kept.key == key && r.at && r.at->step <= step) return r.at;
        return std::nullopt;
    }
    std::vector<cb::ResourceVersion> resource_versions(const std::string& key) const override {
        for (const cb::SnapshotResource& r : resources_)
            if (r.kept.key == key && r.at) return {*r.at};
        return {};
    }
    std::vector<cb::KeptResource> kept_resources() const override {
        std::vector<cb::KeptResource> out;
        for (const cb::SnapshotResource& r : resources_) out.push_back(r.kept);
        return out;
    }
    std::optional<std::pair<std::int64_t, cb::TensorData>> at(const std::string& source, std::int64_t step) const override {
        for (const cb::SnapshotKeptValue& k : kept_values_)
            if (k.source == source && k.step <= step) return std::make_pair(k.step, k.value);
        return std::nullopt;
    }
    std::vector<std::pair<std::int64_t, cb::TensorData>> window(const std::string&, std::int64_t, std::int64_t) const override {
        return {};
    }
    std::vector<std::int64_t> kept_steps() const override { return kept_; }
    cb::CursorState cursor() const override { return local_ ? bounded(*local_) : app_; }
    cb::CursorState frame_cursor() const override {
        cb::CursorState c = app_;
        if (frame_step_ || frame_live_) {
            c.step = frame_step_.value_or(c.latest);
            c.live = frame_live_;
            c.playing = false;
        }
        return c;
    }
    cb::CursorState set_cursor(const cb::CursorState& wanted) override {
        cb::CursorState c = cursor();
        cb::cursor_set(kept_, wanted, &c, &play_);
        local_ = c;
        return cursor();
    }
    cb::CursorState step_cursor(std::int64_t count) override {
        cb::CursorState c = cursor();
        if (kept_.empty() || count == 0) return c;
        cb::cursor_step(kept_, count, &c, &play_);
        local_ = c;
        return cursor();
    }
    // The app's playing cursor plays in the app, and the browser follows its snapshots; the browser's
    // own held cursor plays here.
    void tick(double seconds) override {
        if (!local_) return;
        cb::CursorState c = bounded(*local_);
        cb::cursor_tick(seconds, &c, &play_);
        local_ = c;
    }
    std::unique_ptr<cb::StepHistorySource> copy() const override { return std::make_unique<MirrorHistory>(*this); }

    void set(const cb::PageFrame& f, bool tab_changed) {
        const bool was_cold = cold_tab_;
        cold_tab_ = f.kept_steps.empty() && (was_cold || tab_changed);
        // When the run loses or rewinds its history, an explicitly live page follows the app again.
        if (!cold_tab_ && !tab_changed && page_live() && !kept_.empty() && (f.kept_steps.empty() || f.cursor.latest < app_.latest))
            local_.reset();
        run_ = f.run;
        app_ = f.cursor;
        frame_step_ = f.page_step;
        frame_live_ = f.page_live;
        kept_ = f.kept_steps;
        if (was_cold && !cold_tab_ && local_) local_ = bounded(*local_);
        resources_ = f.resources;
        kept_values_ = f.kept_values;
    }
    void clear_override() {
        local_.reset();
        play_ = 0;
    }
    bool loses_history(const cb::PageFrame& f) const {
        return !kept_.empty() && f.kept_steps.empty();
    }
    std::optional<std::int64_t> page_step() const {
        if (!local_ || local_->live) return std::nullopt;
        return bounded(*local_).step;
    }
    bool page_live() const { return local_ && local_->live; }
    bool frame_held() const { return page_step() != frame_step_ || page_live() != frame_live_; }

private:
    // Within the app's first and latest steps, as the app's history keeps its cursor.
    cb::CursorState bounded(cb::CursorState c) const {
        c.first = app_.first;
        c.latest = app_.latest;
        if (c.live) c.step = c.latest;
        else if (!cold_tab_) c.step = std::clamp(c.step, c.first, c.latest);
        return c;
    }
    std::string run_;
    cb::CursorState app_;
    std::optional<cb::CursorState> local_;
    std::optional<std::int64_t> frame_step_;
    bool frame_live_ = false;
    bool cold_tab_ = false;
    double play_ = 0;
    std::vector<std::int64_t> kept_;
    std::vector<cb::SnapshotResource> resources_;
    std::vector<cb::SnapshotKeptValue> kept_values_;
};

bool MirrorPanels::frame_held() const { return history_.frame_held(); }

// The app's run as the snapshot shows it. The page sends no command to the app, so every request is
// refused, and the controls bound to the run show that they cannot act here, in the words of the page
// that this one replaces.
class MirrorRun final : public cb::RunControl {
public:
    cb::RunState state() override {
        cb::RunState s = state_.value_or(cb::RunState{});
        if (s.attached) {
            s.control = false;
            s.why_not = std::string(caliper_names::kProductWebTitle) + " only reads: use " +
                        std::string(caliper_names::kProductAppTitle) + " to change this control.";
        }
        return s;
    }
    cb::Error set_param(const std::string&, const nlohmann::json&) override { return refused(); }
    cb::Error run_action(const std::string&) override { return refused(); }
    cb::Error pause(cb::RunPauseOp, std::int64_t) override { return refused(); }
    nlohmann::json progress_state() override { return progress_; }

    void set(const cb::PageFrame& f) {
        state_ = f.run_state;
        progress_ = f.progress;
    }
    void clear() {
        state_.reset();
        progress_ = nullptr;
    }

private:
    static cb::Error refused() {
        return cb::Error(caliper_codes::kCommandNotAvailable, "The browser page shows the run; the app controls it.", "");
    }
    std::optional<cb::RunState> state_;
    nlohmann::json progress_;
};

// The runtime's picks, selections and control edits stay in the browser.
class MirrorEvents final : public cb::EventSink {
public:
    std::uint64_t push(cb::Event) override { return ++seq_; }

private:
    std::uint64_t seq_ = 0;
};

}  // namespace

struct BlueprintMirror::Parts {
    MirrorHistory history;
    MirrorPanels panels{history};
    MirrorRun run;
    MirrorEvents events;
};

BlueprintMirror::BlueprintMirror() : parts_(std::make_unique<Parts>()) {}
BlueprintMirror::~BlueprintMirror() = default;

BlueprintPanelSource& BlueprintMirror::panels() { return parts_->panels; }
cb::StepHistorySource& BlueprintMirror::history() { return parts_->history; }
cb::RunControl& BlueprintMirror::run() { return parts_->run; }
cb::EventSink& BlueprintMirror::events() { return parts_->events; }
std::optional<std::int64_t> BlueprintMirror::page_step() const { return parts_->history.page_step(); }
bool BlueprintMirror::page_live() const { return parts_->history.page_live(); }

void BlueprintMirror::note_local_changes() {
    for (const auto& [key, version] : values_.version_snapshot()) {
        if (key.kind == cb::InputKey::Kind::cursor) continue;   // the history's, not a value
        const auto it = applied_versions_.find(key);
        if (it == applied_versions_.end() || it->second != version) local_.insert(key);
    }
}

BlueprintMirror::Applied BlueprintMirror::apply(const cb::PageSnapshot& s, bool defer_workspace) {
    Applied out;
    std::optional<blueprint::Blueprint> parsed;
    if (s.blueprint_text) {
        blueprint::ParseResult r = blueprint::from_snapshot_text(*s.blueprint_text);
        if (!r.ok()) {
            out.why = "the blueprint does not decode: " + (r.diagnostics.empty() ? std::string() : r.diagnostics.front().message);
            return out;
        }
        parsed = std::move(r.blueprint);
    }
    if (s.frame && !parsed && !blueprint_) {
        out.why = "a frame came before its blueprint";
        return out;
    }
    const bool empty = !s.open_in_app && !parsed && !s.frame && s.blueprint_version.empty() && s.frame_version.empty();
    const bool instrument_changed = instrument_ != s.instrument || open_in_app_ != s.open_in_app;
    const bool workspace_changed = s.frame && !s.frame->workspace_generation.empty() &&
        s.frame->workspace_generation != workspace_generation_;
    const bool run_changed = s.frame && s.frame->run != parts_->history.run();
    const bool parsed_changed = parsed && (!blueprint_ || !(*blueprint_ == *parsed));
    const bool same_run_tab = instrument_ != s.instrument && open_in_app_ && s.open_in_app &&
        !workspace_changed && !run_changed;
    const bool reset_cursor = workspace_changed || run_changed || (open_in_app_ != s.open_in_app) ||
        (s.open_in_app && !same_run_tab && s.frame && parts_->history.loses_history(*s.frame));
    if (!empty) {
        const auto* next = parsed ? &*parsed : (blueprint_ ? &*blueprint_ : nullptr);
        if (!s.frame) {
            out.pending = !next || instrument_changed || parsed_changed || s.frame_version != frame_version_ ||
                (!parsed && s.blueprint_version != blueprint_version_);
        } else {
            std::set<std::string_view> panels;
            for (const auto& data : s.frame->panels)
                if (data) panels.insert(data->panel);
            out.pending = !next || (!parsed && s.blueprint_version != blueprint_version_) ||
                panels.size() != s.frame->panels.size() || panels.size() != next->panels.size() ||
                std::any_of(next->panels.begin(), next->panels.end(), [&](const blueprint::Panel& panel) {
                    return !panels.count(panel.id);
                });
            out.drop_override = reset_cursor && (s.frame->page_step || s.frame->page_live);
            out.pending |= out.drop_override;
            if ((workspace_changed || run_changed) && blueprint_ && s.open_in_app && s.frame->load_state != "failed" &&
                s.frame->load_state != "exited" && s.frame->load_state != "stopped") {
                out.pending |= std::any_of(s.frame->panels.begin(), s.frame->panels.end(), [](const auto& data) {
                    if (!data) return false;
                    if (data->error && data->error.code != caliper_codes::kResolveWaiting) return false;
                    const auto gate = caliper::source_gate(data->sources);
                    if (gate.unavailable) return false;
                    return !gate.complete() ||
                        (data->error && (data->sources.empty() ||
                            std::any_of(data->sources.begin(), data->sources.end(),
                                [](const auto& source) { return !source.on_demand; })));
                });
            }
        }
        if (out.pending) return out;
    }

    if (defer_workspace && workspace_changed && blueprint_) {
        out.stage_workspace = true;
        return out;
    }
    out.scope = instrument_changed || workspace_changed || run_changed;
    instrument_ = s.instrument;
    open_in_app_ = s.open_in_app;
    // A saved instrument keeps its versions when both payloads are omitted.
    if (empty) {
        out.blueprint = blueprint_.has_value();
        blueprint_.reset();
        blueprint_version_.clear();
        pieces_.clear();
        workspace_generation_.clear();
        parts_->history = MirrorHistory{};
    } else if (parsed_changed) {
        blueprint_ = std::move(*parsed);
        out.blueprint = true;
    }
    if (out.scope || out.blueprint) {
        // An open instrument and its saved copy can have identical blueprint text.
        // Give each a separate document so that omitted values start at their defaults.
        if (blueprint_) values_.reset(*blueprint_, ++document_id_);
        else values_.reset(blueprint::Blueprint{}, ++document_id_);
        local_.clear();
        applied_versions_ = values_.version_snapshot();
        parts_->panels.clear();
        parts_->run.clear();
        notices_.clear();
        load_state_.clear();
        load_shaders_.reset();
        frame_version_.clear();
    }
    if (s.blueprint_text) {
        // A refusal or a repaired folder can replace the files without a blueprint edit.
        out.reload_pieces = !s.pieces.empty() && !blueprint_version_.empty() && blueprint_version_ != s.blueprint_version;
        pieces_.clear();
        for (const cb::SnapshotPiece& p : s.pieces) {
            if (p.error) pieces_.put_error(p.name, p.version, p.error);
            else pieces_.put(p.name, p.version, p.manifest, p.files);
        }
        blueprint_version_ = s.blueprint_version;
    }
    if (!s.frame) return out;
    const cb::PageFrame& f = *s.frame;
    if (reset_cursor) parts_->history.clear_override();
    if (!f.workspace_generation.empty()) workspace_generation_ = f.workspace_generation;
    note_local_changes();
    parts_->panels.set(f);
    parts_->history.set(f, same_run_tab);
    parts_->run.set(f);
    notices_ = f.notices;
    load_state_ = f.load_state == "restart_failed" ? "failed" : f.load_state;
    load_shaders_ = f.load_shaders;
    // The app's values, except those the person changed here: a pick first, since its `select`
    // writes a state, then the states and the controls, each only when it differs.
    const auto local = [this](cb::InputKey::Kind kind, const std::string& id) { return local_.count({kind, id}) != 0; };
    for (const blueprint::Panel& p : blueprint_->panels) {
        if (local(cb::InputKey::Kind::selection, p.id)) continue;
        const auto it = f.picks.find(p.id);
        const std::optional<cb::PickFields> have = values_.last_pick(p.id);
        if (it == f.picks.end()) {
            if (have) values_.clear_pick(p.id);
        } else if (!have || cb::pick_snapshot_json(*have) != cb::pick_snapshot_json(it->second)) {
            values_.record_pick(p.id, it->second, cb::CommandOrigin::ui, nullptr);
        }
    }
    for (const auto& [id, value] : f.states) {
        if (value.is_null() || local(cb::InputKey::Kind::state, id)) continue;
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = id;
        if (values_.value(ref) != value) values_.set_state(id, value, "page.snapshot", cb::CommandOrigin::ui, nullptr);
    }
    for (const auto& [id, value] : f.controls)
        if (!local(cb::InputKey::Kind::control, id) && values_.control_value(id) != value)
            values_.set_control(id, value, cb::CommandOrigin::ui, nullptr);
    values_.set_cursor(parts_->history.cursor());
    applied_versions_ = values_.version_snapshot();
    frame_version_ = s.frame_version;
    out.frame = true;
    return out;
}

}  // namespace caliper_host
