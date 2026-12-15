// builder_pane.cpp: the builder pane's state and gestures (builder_pane.h).
// The ImGui side is in builder_pane_draw.cpp.
#include "builder/builder_pane.h"

#include "../../caliper_codes.gen.h"
#include "env_gen.h"

#include <caliper_builder/catalog/catalog_entry.h>
#include <caliper_builder/session/blueprint_edit.h>
#include <caliper_builder/blueprint/format.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <random>

namespace caliper_host {

namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
using cb::CommandInvocation;
using cb::CommandOrigin;
using cb::CommandResult;
using cb::Error;
using nlohmann::json;
using blueprint::Primitive;

// ---- ports ------------------------------------------------------------------------------

uint64_t BuilderPort::version() const { return ++calls_; }

SessionBuilderPort::SessionBuilderPort(cb::Session& session, std::function<bool()> busy,
                                       std::function<uint64_t()> version)
    : session_(session), busy_(std::move(busy)), version_(std::move(version)) {}

bool SessionBuilderPort::ready() const { return !busy_ || !busy_(); }

CommandResult SessionBuilderPort::run(CommandInvocation inv) { return session_.invoke(std::move(inv)); }

std::future<CommandResult> SessionBuilderPort::submit(CommandInvocation inv) {
    return session_.queue().submit(std::move(inv));
}

std::optional<cb::OpenBlueprint> SessionBuilderPort::open_blueprint() const { return session_.open_blueprint(); }

blueprint::SourceResolver SessionBuilderPort::resolver() const { return session_.source_resolver(); }

uint64_t SessionBuilderPort::catalog_revision() const { return session_.catalog().revision(); }

uint64_t SessionBuilderPort::version() const { return version_ ? version_() : BuilderPort::version(); }

bool SessionBuilderPort::can_undo() const { return session_.registry().history_state(1).can_undo; }

bool SessionBuilderPort::can_redo() const { return session_.registry().history_state(1).can_redo; }

std::vector<std::string> SessionBuilderPort::dim_names(const std::string& catalog_id) const {
    return names_ ? names_(catalog_id) : std::vector<std::string>();
}

NodeEditorLiveSnapshot SessionBuilderPort::live_snapshot(NodeEditorLiveCatalogCache* catalog_cache) const {
    return capture_node_editor_live_snapshot(session_, catalog_cache ? catalog_cache : &live_catalog_cache_);
}

// ---- rows -------------------------------------------------------------------------------

const char* pane_group_label(PaneSource::Group g) {
    switch (g) {
        case PaneSource::Group::blueprint: return "Blueprint";
        case PaneSource::Group::table: return "Tables";
        case PaneSource::Group::tensor: return "Tensors";
        case PaneSource::Group::live: return "Live";
        case PaneSource::Group::feed: return "Feeds";
        case PaneSource::Group::piece: return "Pieces";
        case PaneSource::Group::metric: return "Metrics";
    }
    return "";
}

std::vector<PaneSource> pane_piece_rows(const json& result) {
    std::vector<PaneSource> out;
    if (!result.is_object() || !result.contains("pieces") || !result["pieces"].is_array()) return out;
    auto text = [](const json& o, const char* k) {
        const auto it = o.find(k);
        return it != o.end() && it->is_string() ? it->get<std::string>() : std::string();
    };
    for (const json& p : result["pieces"]) {
        if (!p.is_object()) continue;
        const std::string name = text(p, "name");
        if (name.empty()) continue;
        std::string from = text(p, "from");
        if (from.empty()) from = "library";
        // Built-in Component Kit pieces (`panel_*` and `control_*`) back declarative
        // blueprint panels and controls rather than standalone Sources rows; agents
        // and users still inspect or fork them via piece.list / piece.show / piece.copy.
        if (from == "library" && (name.rfind("panel_", 0) == 0 || name.rfind("control_", 0) == 0)) {
            continue;
        }
        const auto v = p.find("version");
        const std::int64_t version = v != p.end() && v->is_number_integer() ? v->get<std::int64_t>() : 1;
        PaneSource r;
        r.group = PaneSource::Group::piece;
        r.name = name + "@" + std::to_string(version);
        r.key = "piece:" + from + "/" + r.name;
        const std::string description = text(p, "description");
        r.shape_text = description.empty() ? from : from + " \xc2\xb7 " + description;   // "workspace · Bars of ..."
        r.piece = {{"name", name}, {"version", version}, {"from", from}};
        if (const auto in = p.find("inputs"); in != p.end() && in->is_array())
            for (const json& n : *in)
                if (n.is_string()) r.inputs.push_back(n.get<std::string>());
        if (const auto d = p.find("draws"); d != p.end() && d->is_boolean()) r.draws = d->get<bool>();
        out.push_back(std::move(r));
    }
    return out;
}

namespace {

CommandInvocation invocation(const std::string& name, json args) {
    CommandInvocation inv;
    inv.name = name;
    inv.args = std::move(args);
    inv.origin = CommandOrigin::builder;
    return inv;
}

PaneSource::Group group_of_kind(const std::string& kind) {
    if (kind == "tensor") return PaneSource::Group::tensor;
    if (kind == "live") return PaneSource::Group::live;
    if (kind == "feed") return PaneSource::Group::feed;
    if (kind == "metric") return PaneSource::Group::metric;
    return PaneSource::Group::table;
}

PaneShape shape_of_entry(const json& e) {
    PaneShape s;
    if (e.contains("columns") && e["columns"].is_array()) {
        s.known = true;
        s.tabular = true;
        for (const auto& c : e["columns"]) {
            const std::string name = c.value("name", ""), type = c.value("type", "");
            s.columns.push_back({name, type, pane_type_numeric(type)});
        }
        if (e.contains("rows") && e["rows"].is_number_integer()) s.rows = e["rows"].get<int64_t>();
    } else if (e.contains("shape") && e["shape"].is_array()) {
        s.known = true;
        for (const auto& d : e["shape"]) s.dims.push_back(d.is_number_integer() ? d.get<int64_t>() : -1);
        if (e.contains("dtype") && e["dtype"].is_string()) s.dtype = e["dtype"].get<std::string>();
    }
    return s;
}

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// Whether a whole blueprint source is bound by a panel of `s` (directly or
// through `from`).
bool slot_takes_list(Primitive p, const std::string& slot) {
    for (const auto& s : pane_slots(p))
        if (slot == s.name) return s.list;
    return false;
}

json transform_json(const blueprint::Transform& t) {
    json j = {{"op", blueprint::to_string(t.op)}};
    if (!t.axis.empty()) {
        if (t.axis_list || t.axis.size() > 1) j["axis"] = t.axis;
        else j["axis"] = t.axis.front();
    }
    if (t.index) j["index"] = *t.index;
    if (t.start) j["start"] = *t.start;
    if (t.stop) j["stop"] = *t.stop;
    if (t.step) j["step"] = *t.step;
    if (t.fn) j["fn"] = *t.fn;
    if (t.keepdims) j["keepdims"] = *t.keepdims;
    if (t.mode) j["mode"] = *t.mode;
    return j;
}

}  // namespace

// ---- the pane ---------------------------------------------------------------------------

// The constructor and the destructor are in builder_pane_draw.cpp, where
// the ImGui side's state is a complete type.

void BuilderPane::set_build_mode(bool on) {
    build_ = on;
    if (!on) {
        drag_ = {};
        hit_ = {};
        end_gesture();
    }
}

bool BuilderPane::node_editor_enabled() const {
    if (options_.node_editor.has_value()) return *options_.node_editor;
    if (const char* v = std::getenv(caliper_env::kNodeEditor); v && *v) {
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
               std::strcmp(v, "yes") == 0 || std::strcmp(v, "on") == 0;
    }
    return false;
}

bool BuilderPane::graph_mode() const { return node_editor_enabled() && graph_mode_; }

// set_graph_mode() is in builder_pane_draw.cpp, where BuilderPane::Draw is complete.

std::string BuilderPane::next_group() { return prefix_ + "-" + std::to_string(++groups_); }

std::string BuilderPane::merge_key(const std::string& what) const { return prefix_ + "." + what; }

void BuilderPane::begin_gesture(const std::string& what) {
    if (gesture_what_ == what && !gesture_group_.empty()) return;
    gesture_group_ = next_group();
    gesture_what_ = what;
}

void BuilderPane::end_gesture() {
    gesture_group_.clear();
    gesture_what_.clear();
}

void BuilderPane::invalidate_caches() {
    primitive_plans_.clear();
    choices_.clear();
    shapes_.reset();
}

void BuilderPane::update() {
    if (!port_->ready()) return;
    if (save_ && save_->wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        const CommandResult result = save_->get();
        save_.reset();
        if (!result.ok) error_ = result.error;
        else { error_ = {}; reread(); }
    }
    // The import's answer: the sources it made are selected.
    if (import_ && import_->wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        const CommandResult r = import_->get();
        import_.reset();
        if (!r.ok) {
            error_ = r.error;
        } else {
            fresh_.clear();
            fresh_loaders_.clear();
            for (const auto& l : r.result.value("loaders", json::array()))
                for (const auto& o : l.value("outputs", json::array()))
                    if (o.is_string()) {
                        fresh_.push_back(o.get<std::string>());
                        fresh_loaders_[o.get<std::string>()] = l.value("id", std::string());
                    }
            refused_.clear();
            for (const auto& f : r.result.value("refused", json::array()))
                refused_.push_back({f.value("path", ""), f.value("code", caliper_codes::kLoaderRefused), f.value("message", "")});
            if (!refused_.empty()) error_ = Error(refused_[0].code, refused_[0].message, refused_[0].path);
            else error_ = {};
            refresh_catalog();
            if (!fresh_.empty()) select(fresh_.front());
        }
    }
    finish_piece_removal();
    const uint64_t rev = port_->catalog_revision();
    if (rev != seen_catalog_) {
        seen_catalog_ = rev;
        refresh_catalog();
    }
    const uint64_t v = port_->version();
    if (v != seen_version_) {
        seen_version_ = v;
        reread();
    }
    const uint64_t files = options_.piece_files_revision ? options_.piece_files_revision() : v;
    if (files != seen_piece_files_) {
        seen_piece_files_ = files;
        pieces_dirty_ = true;
    }
    update_piece_list();
}

std::string BuilderPane::fresh_loader(const std::string& catalog) const {
    const auto it = fresh_loaders_.find(catalog);
    return it == fresh_loaders_.end() ? std::string() : it->second;
}

bool BuilderPane::open_file_prompt() {
    if (!widget_.open_file || !selected_column_.empty()) return false;
    const std::string loader = fresh_loader(selected_);
    if (loader.empty()) return false;
    std::vector<std::string> catalog;
    for (const auto& [c, l] : fresh_loaders_)
        if (l == loader) catalog.push_back(c);
    widget_.open_file(loader, catalog, "source:" + selected_);
    return true;
}

void BuilderPane::refresh_catalog() {
    // One list per kind, so that hundreds of metrics never crowd the tables
    // and tensors out of one list cut at its limit.
    catalog_ = json::array();
    for (const char* kind : {"table", "tensor", "live", "feed", "metric", "run"}) list_kind(kind, "", 0);
    rebuild_rows();
    invalidate_caches();
}

void BuilderPane::list_kind(const std::string& kind, const std::string& prefix, int depth) {
    json args = {{"kind", kind}, {"limit", 1000}};
    if (!prefix.empty()) args["prefix"] = prefix;
    auto query = invocation("catalog.list", std::move(args));
    query.view_refresh = true;
    const CommandResult r = port_->run(std::move(query));
    if (!r.ok) return;
    // A metric's name is "<run id>/<tag>": a list cut at the limit is listed
    // again by the next character, a digit or the '/' that ends the run id,
    // which reaches every metric in a few calls per thousand.
    if (kind == "metric" && r.result.value("truncated", false) && depth < 8 &&
        (prefix.empty() || prefix.back() != '/')) {
        for (char c : std::string("0123456789")) list_kind(kind, prefix + c, depth + 1);
        if (!prefix.empty()) list_kind(kind, prefix + "/", depth + 1);
        return;
    }
    for (auto& e : r.result.value("entries", json::array())) catalog_.push_back(std::move(e));
}

void BuilderPane::update_piece_list() {
    if (piece_list_ && pieces_dirty_) {
        if (piece_list_->wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        // A newer workspace revision needs another scan before these rows can be shown.
        piece_list_.reset();
    }
    if (!piece_list_ && pieces_dirty_) {
        pieces_dirty_ = false;
        auto query = invocation("piece.list", json::object());
        query.view_refresh = true;
        piece_list_ = port_->submit(std::move(query));
    }
    if (!piece_list_ || piece_list_->wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    auto reply = piece_list_->get();
    piece_list_.reset();
    if (!reply.ok) {
        error_ = std::move(reply.error);
        return;
    }
    if (pieces_ == reply.result) return;
    pieces_ = std::move(reply.result);
    ++pieces_revision_;
    rebuild_rows();
    invalidate_caches();
}

void BuilderPane::reread() {
    std::optional<cb::OpenBlueprint> next = port_->open_blueprint();
    const bool changed = !next != !open_ || (next && open_ && next->text != open_->text);
    if (changed && (!next || !open_ || next->blueprint.pieces != open_->blueprint.pieces ||
                    next->blueprint.programs != open_->blueprint.programs))
        pieces_dirty_ = true;
    const std::string before = open_ ? open_->text : std::string();
    const std::optional<std::string> id_before = open_ ? open_->id : std::nullopt;
    open_ = std::move(next);
    if (!changed) return;
    // The strip follows a change of the same blueprint to its last changed line.
    text_follow_ = open_ && !before.empty() && open_->id == id_before
                       ? pane_text_follow_line(before, open_->text)
                       : -1;
    invalidate_caches();
    blueprint_shapes_ = open_ ? pane_source_shapes(open_->blueprint, port_->resolver()) : std::map<std::string, PaneShape>{};
    rebuild_rows();
    // The focus follows what is still there.
    if (!focus_panel_.empty() && (!open_ || !open_->blueprint.find_panel(focus_panel_))) focus_panel_.clear();
    if (focus_source_.rfind("blueprint:", 0) == 0 && (!open_ || !open_->blueprint.find_source(focus_source_.substr(sizeof "blueprint:" - 1))))
        focus_source_.clear();
    if (selected_.rfind("blueprint:", 0) == 0 && !find_source(selected_)) selected_.clear(), selected_column_.clear();
    // An applied draft follows the open blueprint; a pending one is kept.
    if (editing_ && !draft_pending_) {
        draft_ = open_ ? open_->text : std::string();
        diagnostics_.clear();
    }
}

void BuilderPane::rebuild_rows() {
    rows_.clear();
    const blueprint::Blueprint* s = open_ ? &open_->blueprint : nullptr;
    if (s) {
        for (const auto& src : s->sources) {
            PaneSource r;
            r.group = PaneSource::Group::blueprint;
            r.key = "blueprint:" + src.id;
            r.name = src.id;
            r.catalog = src.catalog.value_or("");
            r.blueprint_id = src.id;
            r.transforms = (int)src.transforms.size();
            const auto it = blueprint_shapes_.find(src.id);
            if (it != blueprint_shapes_.end()) r.shape = it->second;
            // A table's rows, from its catalog entry.
            if (r.shape.tabular && src.catalog && src.transforms.empty() && !src.from)
                for (const auto& e : catalog_)
                    if (e.value("id", "") == *src.catalog) r.shape.rows = shape_of_entry(e).rows;
            r.shape_text = pane_shape_text(r.shape);
            rows_.push_back(std::move(r));
        }
    }
    std::vector<PaneSource> cat;
    for (const auto& e : catalog_) {
        PaneSource r;
        r.key = e.value("id", "");
        r.group = group_of_kind(e.value("kind", "table"));
        r.name = e.value("name", r.key);
        r.catalog = r.key;
        r.shape = shape_of_entry(e);
        r.shape_text = pane_shape_text(r.shape);
        if (r.group == PaneSource::Group::metric) {
            const json o = e.value("origin", json::object());
            if (o.contains("run") && o["run"].is_number_integer()) r.run = o["run"].get<std::int64_t>();
            r.run_name = o.contains("run_name") && o["run_name"].is_string() ? o["run_name"].get<std::string>() : "";
            r.experiment = o.contains("experiment") && o["experiment"].is_string() ? o["experiment"].get<std::string>() : "";
            r.tag = o.contains("tag") && o["tag"].is_string() ? o["tag"].get<std::string>() : r.name;
        }
        if (s)
            for (const auto& src : s->sources)
                if (src.catalog && *src.catalog == r.key && src.transforms.empty() && !src.from) {
                    r.blueprint_id = src.id;
                    break;
                }
        cat.push_back(std::move(r));
    }
    for (auto& r : pane_piece_rows(pieces_)) cat.push_back(std::move(r));
    // Metrics newest run first, then by tag; pieces in piece.list's order; the rest by name.
    std::stable_sort(cat.begin(), cat.end(), [](const PaneSource& a, const PaneSource& b) {
        if (a.group != b.group) return a.group < b.group;
        if (a.group == PaneSource::Group::piece) return false;
        if (a.group == PaneSource::Group::metric && a.run != b.run) return a.run > b.run;
        if (a.group == PaneSource::Group::metric) return a.tag != b.tag ? a.tag < b.tag : a.name < b.name;
        return a.name < b.name;
    });
    for (auto& r : cat) rows_.push_back(std::move(r));
    items_dirty_ = true;
}

const std::vector<PaneListItem>& BuilderPane::list_items() const {
    if (!items_dirty_) return items_;
    items_dirty_ = false;
    items_.clear();
    const std::string f = lower(filter_);
    auto matches = [&](const PaneSource& r) {
        if (f.empty()) return true;
        if (lower(r.name).find(f) != std::string::npos || lower(r.key).find(f) != std::string::npos) return true;
        if (r.group == PaneSource::Group::metric &&
            (lower(r.run_name).find(f) != std::string::npos || lower(r.experiment).find(f) != std::string::npos ||
             lower(r.tag).find(f) != std::string::npos))
            return true;
        for (const auto& c : r.shape.columns)
            if (lower(c.name).find(f) != std::string::npos) return true;
        return false;
    };
    // rows_ holds a run's metrics together, newest run first (rebuild_rows).
    size_t runs_listed = 0, runs_total = 0;
    for (size_t i = 0; i < rows_.size();) {
        const PaneSource& r = rows_[i];
        if (r.group != PaneSource::Group::metric) {
            if (matches(r)) {
                PaneListItem it;
                it.source = &r;
                items_.push_back(it);
            }
            ++i;
            continue;
        }
        size_t end = i;
        while (end < rows_.size() && rows_[end].group == PaneSource::Group::metric && rows_[end].run == r.run) ++end;
        ++runs_total;
        PaneListItem run;
        run.kind = PaneListItem::Kind::run;
        run.run = r.run;
        run.name = !r.run_name.empty() ? r.run_name : "Run " + std::to_string(r.run);
        run.experiment = r.experiment;
        run.metrics = (int)(end - i);
        // A filter lists every run with a match, open; a run whose name or
        // experiment matches shows all its metrics.
        const bool run_matches = !f.empty() && (lower(run.name).find(f) != std::string::npos ||
                                                lower(r.experiment).find(f) != std::string::npos ||
                                                std::to_string(r.run).find(f) == 0);
        std::vector<const PaneSource*> shown;
        for (size_t k = i; k < end; ++k)
            if (f.empty() || run_matches || matches(rows_[k])) shown.push_back(&rows_[k]);
        const bool listed = !f.empty() ? !shown.empty() : (show_all_runs_ || runs_listed < kPaneRunsShown);
        if (listed) {
            ++runs_listed;
            run.open = !f.empty() || expanded("run:" + std::to_string(r.run));
            items_.push_back(run);
            if (run.open)
                for (const PaneSource* m : shown) {
                    PaneListItem it;
                    it.source = m;
                    it.nested = true;
                    items_.push_back(it);
                }
        }
        i = end;
    }
    if (f.empty() && runs_total > kPaneRunsShown) {
        // After the last run: Show all, or back to the newest few.
        PaneListItem more;
        more.kind = PaneListItem::Kind::more;
        more.metrics = (int)runs_total;
        more.name = show_all_runs_ ? "Show fewer" : "Show all";
        items_.push_back(more);   // metrics are the last group
    }
    return items_;
}

std::vector<const PaneSource*> BuilderPane::visible_sources() const {
    std::vector<const PaneSource*> out;
    for (const auto& it : list_items())
        if (it.kind == PaneListItem::Kind::source) out.push_back(it.source);
    return out;
}

const PaneSource* BuilderPane::find_source(const std::string& key) const {
    for (const auto& r : rows_)
        if (r.key == key) return &r;
    return nullptr;
}

void BuilderPane::toggle_expanded(const std::string& key) {
    if (!expanded_.erase(key)) expanded_.insert(key);
    items_dirty_ = true;
}

void BuilderPane::select(const std::string& key, const std::string& column) {
    if (key != selected_ || column != selected_column_) primitive_plans_.clear();
    selected_ = key;
    selected_column_ = column;
    if (!key.empty() && key.rfind("piece:", 0) != 0) focus_source(key);
}

void BuilderPane::focus_panel(const std::string& id) {
    if (id != focus_panel_) choices_.clear();
    focus_panel_ = id;
    if (!id.empty()) focus_source_.clear();
    shapes_.reset();
}

void BuilderPane::focus_source(const std::string& key) {
    if (key != focus_source_) transform_note_.clear();
    focus_source_ = key;
    if (!key.empty()) focus_panel_.clear();
    shapes_.reset();
}

void BuilderPane::clear_focus() {
    focus_panel_.clear();
    focus_source_.clear();
    shapes_.reset();
}

const blueprint::Panel* BuilderPane::panel() const {
    if (!open_ || focus_panel_.empty()) return nullptr;
    return open_->blueprint.find_panel(focus_panel_);
}

const blueprint::Source* BuilderPane::blueprint_source() const {
    if (!open_ || focus_source_.empty()) return nullptr;
    if (focus_source_.rfind("blueprint:", 0) == 0) return open_->blueprint.find_source(focus_source_.substr(sizeof "blueprint:" - 1));
    const PaneSource* r = find_source(focus_source_);
    if (r && !r->blueprint_id.empty()) return open_->blueprint.find_source(r->blueprint_id);
    return nullptr;
}

// ---- sending ----------------------------------------------------------------------------

bool BuilderPane::refuse(Error e) {
    error_ = std::move(e);
    return false;
}

// True, with error(), when no gesture may run now.
bool BuilderPane::blocked() {
    if (!port_->ready()) {
        refuse(Error(caliper_codes::kBuilderBusy, "A loader is running; the change waits until it is done.", ""));
        return true;
    }
    if (!open_) {
        update();
        if (!open_) {
            refuse(Error(caliper_codes::kBlueprintNoOpenBlueprint, "No blueprint is open.", ""));
            return true;
        }
    }
    if (draft_pending()) {
        refuse(Error(caliper_codes::kBuilderDraft, "The blueprint text has an edit that does not validate.", "text"));
        return true;
    }
    return false;
}

void BuilderPane::record_sent(const CommandInvocation& inv) {
    sent_.push_back(inv);
    if (sent_.size() > 256) sent_.erase(sent_.begin());
}

CommandResult BuilderPane::send(CommandInvocation inv, const std::string& group, const std::string& merge) {
    inv.origin = origin_;
    inv.group = group;
    inv.merge_key = merge;
    record_sent(inv);
    return port_->run(std::move(inv));
}

PanePlan BuilderPane::simulate(std::vector<CommandInvocation> commands) const {
    PanePlan plan;
    plan.commands = std::move(commands);
    if (!open_) {
        plan.refusal = Error(caliper_codes::kBlueprintNoOpenBlueprint, "No blueprint is open.", "");
        return plan;
    }
    blueprint::Blueprint s = open_->blueprint;
    const blueprint::SourceResolver resolver = port_->resolver();
    for (const auto& c : plan.commands) {
        if (!cb::is_blueprint_edit_command(c.name)) continue;
        cb::BlueprintEdit e = cb::apply_blueprint_edit(s, c.name, c.args, resolver);
        if (e.error) {
            plan.refusal = e.error;
            return plan;
        }
        s = std::move(e.blueprint);
    }
    plan.after = std::move(s);
    return plan;
}

bool BuilderPane::run_plan(PanePlan plan, const std::string& merge) {
    if (blocked()) return false;
    if (plan.refusal) return refuse(plan.refusal);
    if (plan.commands.empty()) return refuse(Error(caliper_codes::kBuilderNothing, "The gesture changes nothing.", ""));
    if (plan.after && open_ && *plan.after == open_->blueprint && !in_gesture()) {
        error_ = {};
        return true;   // nothing to change
    }
    const std::string group = in_gesture() ? gesture_group_ : next_group();
    const std::string key = in_gesture() && !merge.empty() ? merge_key(gesture_what_ + "." + merge) : std::string();
    size_t ran = 0;
    for (auto& c : plan.commands) {
        const CommandResult r = send(c, group, plan.commands.size() == 1 ? key : std::string());
        if (!r.ok) {
            // Take back what ran of the group, so a gesture is all or nothing.
            if (ran > 0) send(invocation("history.undo", json::object()), std::string(), std::string());
            error_ = r.error;
            reread();
            return false;
        }
        ++ran;
    }
    error_ = {};
    reread();
    // A catalog row that the gesture added to the blueprint is selected as the
    // blueprint's source from now on.
    for (const auto& c : plan.commands) {
        if (c.name != "source.add" || !c.args.contains("catalog")) continue;
        const std::string catalog = c.args["catalog"].get<std::string>(), id = c.args["id"].get<std::string>();
        pending_ids_.erase(catalog);
        if (selected_ == catalog) selected_ = "blueprint:" + id;
        if (focus_source_ == catalog) focus_source_ = "blueprint:" + id;
    }
    if (!plan.focus_panel.empty()) focus_panel(plan.focus_panel);
    if (!plan.focus_source.empty()) focus_source(plan.focus_source);
    return true;
}

// ---- making panels ----------------------------------------------------------------------

BuilderPane::Resolved BuilderPane::resolve_row(const std::string& key) const {
    Resolved out;
    const PaneSource* row = find_source(key);
    if (!row) {
        out.error = Error(caliper_codes::kBuilderNoSource, "Select a source first.", "");
        return out;
    }
    if (!row->blueprint_id.empty()) {
        out.id = row->blueprint_id;
        const auto it = blueprint_shapes_.find(out.id);
        out.shape = row->group == PaneSource::Group::blueprint ? row->shape
                    : it != blueprint_shapes_.end()               ? it->second
                                                              : row->shape;
        if (row->shape.rows) out.shape.rows = row->shape.rows;
        return out;
    }
    // A catalog source that the blueprint does not read yet: added in the same gesture.
    const auto pending = pending_ids_.find(key);
    out.id = pending != pending_ids_.end() ? pending->second
                                            : pane_source_id(row->name, open_ ? open_->blueprint : blueprint::Blueprint{});
    out.add = invocation("source.add", {{"id", out.id}, {"catalog", row->catalog}});
    out.shape = row->shape;
    return out;
}

PanePlan BuilderPane::plan_new_panel(const std::string& key, const std::string& column,
                                     std::optional<Primitive> primitive, const DropHit& hit) const {
    if (const PaneSource* row = key.empty() ? nullptr : find_source(key);
        row && row->group == PaneSource::Group::piece)
        return plan_piece(*row, primitive, hit);
    PanePlan plan;
    if (!open_) {
        plan.refusal = Error(caliper_codes::kBlueprintNoOpenBlueprint, "No blueprint is open.", "");
        return plan;
    }
    const blueprint::Blueprint& s = open_->blueprint;
    std::vector<CommandInvocation> cmds;
    json create;
    Primitive p = primitive.value_or(Primitive::series);
    std::string hint;   // why the source does not fit, when it binds nothing
    if (key.empty()) {
        // No source: only a text panel stands alone, with its text.
        create = {{"primitive", blueprint::to_string(p)}};
        if (p == Primitive::text) create["options"] = {{"text", "Text"}};
    } else {
        Resolved r = resolve_row(key);
        if (r.error) {
            plan.refusal = r.error;
            return plan;
        }
        if (r.add) cmds.push_back(*r.add);
        if (!primitive) p = pane_default_primitive(r.shape, column);
        create = {{"primitive", blueprint::to_string(p)}};
        const auto bind = pane_auto_bind(p, r.id, r.shape, column);
        if (bind) create["bind"] = pane_bind_json(*bind);
        else if (p == Primitive::text) create["options"] = {{"text", "Text"}};
        else hint = pane_fit_hint(p, r.id, r.shape);
    }
    // The new panel's id, unique also against what the gesture adds.
    const std::string id = pane_panel_id(p, s);
    create["id"] = id;
    // Where it goes.
    const std::optional<blueprint::LayoutNode> root = cb::effective_layout(s);
    std::optional<blueprint::LayoutNode> after_layout;
    if (hit.zone == DropZone::edge || hit.zone == DropZone::centre) {
        if (hit.where == "left") {
            // layout.place has no left: the panel is made, then placed.
            after_layout = pane_place_next_to(root ? std::optional<blueprint::LayoutNode>(*root) : std::nullopt, id,
                                              hit.panel, "left");
            if (!after_layout) {
                plan.refusal = Error(caliper_codes::kPanelNotFound, "The layout has no panel " + hit.panel + ".", "");
                return plan;
            }
        } else {
            create["place"] = {{"target", hit.panel}, {"where", hit.where}};
        }
    } else if (hit.zone == DropZone::root && hit.where != "beside") {
        after_layout = pane_place_at_root(root, id, hit.where);
    } else if (hit.zone == DropZone::none && !focus_panel_.empty() && s.find_panel(focus_panel_)) {
        // An Add without a drop: beside the focused panel.
        create["place"] = {{"target", focus_panel_}, {"where", "beside"}};
    }
    cmds.push_back(invocation("panel.create", create));
    plan = simulate(cmds);
    // The validator's words name the slot left empty; the hint says why.
    if (plan.refusal && !hint.empty()) plan.refusal.message += " " + hint;
    // A place that panel.create cannot name: the panel is made, then the
    // layout is set, flattened against the blueprint with the new panel.
    if (after_layout && !plan.refusal && plan.after) {
        cmds.push_back(invocation("layout.set", {{"layout", cb::layout_to_flat(*after_layout, *plan.after)}}));
        plan = simulate(cmds);
    }
    plan.placed = id;
    plan.focus_panel = id;
    return plan;
}

PanePlan BuilderPane::plan_piece(const PaneSource& row, std::optional<Primitive> primitive, const DropHit& hit) const {
    PanePlan plan;
    if (!open_) {
        plan.refusal = Error(caliper_codes::kBlueprintNoOpenBlueprint, "No blueprint is open.", "");
        return plan;
    }
    // The pane binds no input: a tensor or a buffer to bind is the person's
    // choice, which the blueprint text or the agent makes.
    if (!row.inputs.empty()) {
        std::string names;
        for (const auto& n : row.inputs) names += (names.empty() ? "" : ", ") + n;
        plan.refusal = Error(caliper_codes::kPieceBadBinding,
                             "The piece " + row.name + " reads the input" + (row.inputs.size() > 1 ? "s " : " ") +
                                 names + ", which its program binds; write that program in the blueprint text.",
                             "bind");
        return plan;
    }
    if (primitive) {
        plan.refusal = Error(caliper_codes::kProgramBadTarget,
                             "A piece makes no panel; drag it onto a scene panel, or focus one and use Add.", "panel");
        return plan;
    }
    const blueprint::Blueprint& s = open_->blueprint;
    json create = {{"id", pane_program_id(row.piece.value("name", std::string("program")), s)}, {"piece", row.piece}};
    std::string panel;
    if (row.draws) {
        if (hit.zone == DropZone::centre || hit.zone == DropZone::slot) panel = hit.panel;
        else if (hit.zone == DropZone::none) panel = focus_panel_;
        if (panel.empty()) {
            plan.refusal = Error(caliper_codes::kProgramBadTarget,
                                 hit.zone == DropZone::none
                                     ? "Focus a scene panel first; the piece draws in it."
                                     : "Drop the piece in the middle of a scene panel; it draws there.",
                                 "panel");
            return plan;
        }
        create["panel"] = panel;
    }
    plan = simulate({invocation("program.create", create)});
    plan.placed = panel;
    plan.focus_panel = panel;
    return plan;
}

const PanePlan& BuilderPane::primitive_plan(Primitive p) {
    const std::string k = std::string(blueprint::to_string(p)) + "|" + selected_ + "|" + selected_column_ + "|" +
                          focus_panel_;
    auto it = primitive_plans_.find(k);
    if (it == primitive_plans_.end())
        it = primitive_plans_.emplace(k, plan_new_panel(selected_, selected_column_, p, DropHit{})).first;
    return it->second;
}

bool BuilderPane::add_primitive(Primitive p) {
    if (blocked()) return false;
    return run_plan(plan_new_panel(selected_, selected_column_, p, DropHit{}));
}

bool BuilderPane::add_selected() {
    if (blocked()) return false;
    if (selected_.empty()) return refuse(Error(caliper_codes::kBuilderNoSource, "Select a source first.", ""));
    return run_plan(plan_new_panel(selected_, selected_column_, std::nullopt, DropHit{}));
}

std::vector<PaneSlot> BuilderPane::drop_slots(const std::string& panel_id) const {
    if (!open_) return {};
    const blueprint::Panel* p = open_->blueprint.find_panel(panel_id);
    if (!p) return {};
    return pane_slots(p->primitive);
}

PanePlan BuilderPane::plan_drop(const DragPayload& payload, const DropHit& hit) {
    PanePlan plan;
    if (!open_) {
        plan.refusal = Error(caliper_codes::kBlueprintNoOpenBlueprint, "No blueprint is open.", "");
        return plan;
    }
    const blueprint::Blueprint& s = open_->blueprint;
    if (hit.zone == DropZone::none) {
        plan.refusal = Error(caliper_codes::kBuilderNoTarget, "Nothing to drop on there.", "");
        return plan;
    }
    switch (payload.kind) {
        case DragPayload::Kind::none:
            plan.refusal = Error(caliper_codes::kBuilderNothing, "Nothing is dragged.", "");
            return plan;
        case DragPayload::Kind::source:
        case DragPayload::Kind::column: {
            if (hit.zone != DropZone::slot || payload.source.rfind("piece:", 0) == 0)
                return plan_new_panel(payload.source, payload.column, std::nullopt, hit);
            const blueprint::Panel* p = s.find_panel(hit.panel);
            const std::vector<PaneSlot> slots = drop_slots(hit.panel);
            if (!p || hit.slot < 0 || hit.slot >= (int)slots.size()) {
                plan.refusal = Error(caliper_codes::kPanelNotFound, "The blueprint has no panel " + hit.panel + ".", "");
                return plan;
            }
            Resolved r = resolve_row(payload.source);
            if (r.error) {
                plan.refusal = r.error;
                return plan;
            }
            const PaneSlot& slot = slots[(size_t)hit.slot];
            const std::string binding = payload.column.empty() ? r.id : r.id + "." + payload.column;
            json value = binding;
            if (slot.list) {
                std::vector<std::string> list;
                const auto it = p->bind.find(slot.name);
                if (it != p->bind.end()) list = it->second.bindings;
                if (std::find(list.begin(), list.end(), binding) == list.end()) list.push_back(binding);
                value = list.size() == 1 && (it == p->bind.end() || !it->second.list) ? json(list.front()) : json(list);
            }
            std::vector<CommandInvocation> cmds;
            if (r.add) cmds.push_back(*r.add);
            cmds.push_back(invocation("panel.patch", {{"id", p->id}, {"patch", {{"bind", {{slot.name, value}}}}}}));
            plan = simulate(cmds);
            plan.placed = p->id;
            plan.focus_panel = p->id;
            return plan;
        }
        case DragPayload::Kind::primitive:
            return plan_new_panel(selected_, selected_column_, payload.primitive, hit);
        case DragPayload::Kind::panel: {
            const std::string& moved = payload.panel;
            std::vector<CommandInvocation> cmds;
            const std::optional<blueprint::LayoutNode> root = cb::effective_layout(s);
            if ((hit.zone == DropZone::edge || hit.zone == DropZone::centre || hit.zone == DropZone::slot) &&
                hit.panel == moved) {
                plan.refusal = Error(caliper_codes::kLayoutSamePanel, "A panel cannot be placed next to itself.", "");
                return plan;
            }
            if ((hit.zone == DropZone::edge || hit.zone == DropZone::centre) && hit.where != "left") {
                cmds.push_back(invocation("layout.place", {{"panel", moved}, {"target", hit.panel}, {"where", hit.where}}));
            } else {
                std::optional<blueprint::LayoutNode> next;
                if (hit.zone == DropZone::root) next = pane_place_at_root(root, moved, hit.where);
                else if (hit.zone == DropZone::edge) next = pane_place_next_to(root, moved, hit.panel, "left");
                if (!next) {
                    plan.refusal = Error(caliper_codes::kLayoutInvalid, "The panel cannot go there.", "");
                    return plan;
                }
                cmds.push_back(invocation("layout.set", {{"layout", cb::layout_to_flat(*next, s)}}));
            }
            plan = simulate(cmds);
            plan.placed = moved;
            plan.focus_panel = moved;
            return plan;
        }
    }
    return plan;
}

bool BuilderPane::drop(const DragPayload& payload, const DropHit& hit) {
    if (blocked()) return false;
    PanePlan plan = plan_drop(payload, hit);
    if (payload.kind == DragPayload::Kind::panel && plan.after && open_ && *plan.after == open_->blueprint) {
        error_ = {};
        return true;   // dropped where it was
    }
    return run_plan(std::move(plan));
}

// ---- the focused panel ------------------------------------------------------------------

PanePlan BuilderPane::plan_blueprint_text(const blueprint::Blueprint& s) const {
    return simulate({invocation("blueprint.set_text", {{"text", blueprint::to_toml(s)}})});
}

bool BuilderPane::set_panel_id(const std::string& id) {
    if (blocked()) return false;
    const blueprint::Panel* p = panel();
    if (!p) return refuse(Error(caliper_codes::kPanelNotFound, "No panel is focused.", ""));
    if (id == p->id) return true;
    PanePlan plan = plan_blueprint_text(pane_rename_panel(open_->blueprint, p->id, id));
    plan.focus_panel = id;
    return run_plan(std::move(plan));
}

bool BuilderPane::set_title(const std::string& title) {
    if (blocked()) return false;
    const blueprint::Panel* p = panel();
    if (!p) return refuse(Error(caliper_codes::kPanelNotFound, "No panel is focused.", ""));
    const json value = title.empty() ? json(nullptr) : json(title);
    return run_plan(simulate({invocation("panel.patch", {{"id", p->id}, {"patch", {{"title", value}}}})}), "title");
}

bool BuilderPane::set_closable(bool closable) {
    if (blocked()) return false;
    const blueprint::Panel* p = panel();
    if (!p) return refuse(Error(caliper_codes::kPanelNotFound, "No panel is focused.", ""));
    if (p->closable.value_or(true) == closable) return true;
    const json value = closable ? json(nullptr) : json(false);
    return run_plan(simulate({invocation("panel.patch", {{"id", p->id}, {"patch", {{"closable", value}}}})}));
}

bool BuilderPane::layout_locked() const {
    return open_ && open_->blueprint.instrument.layout_locked.value_or(false);
}

bool BuilderPane::set_layout_locked(bool locked) {
    update();   // outside build mode the pane is not drawn, so read the open blueprint now
    if (blocked()) return false;
    if (locked == layout_locked()) return true;
    if (!build_) end_gesture();
    const cb::CommandOrigin before = origin_;
    origin_ = build_ ? CommandOrigin::builder : CommandOrigin::ui;
    const bool ok = run_plan(simulate({invocation("layout.lock", {{"locked", locked}})}));
    origin_ = before;
    return ok;
}

bool BuilderPane::set_primitive(Primitive prim) {
    if (blocked()) return false;
    const blueprint::Panel* p = panel();
    if (!p) return refuse(Error(caliper_codes::kPanelNotFound, "No panel is focused.", ""));
    if (p->primitive == prim) return true;
    json patch = {{"primitive", blueprint::to_string(prim)}};
    // The slots and options the new primitive does not take are dropped;
    // with its required slots unbound, the panel's first source is bound by
    // the pane's rules.
    json bind = json::object();
    std::set<std::string> keep;
    for (const auto& s : pane_slots(prim)) keep.insert(s.name);
    std::string first_source;
    for (const auto& [slot, v] : p->bind) {
        if (first_source.empty() && !v.bindings.empty()) {
            const std::string& b = v.bindings.front();
            first_source = b.substr(0, b.find('.'));
        }
        if (!keep.count(slot)) bind[slot] = nullptr;
    }
    {
        PanePlan trial = simulate({invocation("panel.patch", {{"id", p->id}, {"patch", {{"primitive", blueprint::to_string(prim)},
                                                                                    {"bind", bind}}}})});
        if (trial.refusal && !first_source.empty()) {
            const auto it = blueprint_shapes_.find(first_source);
            if (it != blueprint_shapes_.end()) {
                const auto auto_bind = pane_auto_bind(prim, first_source, it->second);
                if (auto_bind)
                    for (const auto& [slot, v] : *auto_bind) bind[slot] = v.list || v.bindings.size() != 1
                                                                        ? json(v.bindings)
                                                                        : json(v.bindings.front());
            }
        }
    }
    json options = json::object();
    std::set<std::string> takes;
    for (const auto& o : pane_options(prim)) takes.insert(o.name);
    for (const auto& name : p->options.set_names())
        if (!takes.count(name)) options[name] = nullptr;
    if (!bind.empty()) patch["bind"] = bind;
    if (!options.empty()) patch["options"] = options;
    return run_plan(simulate({invocation("panel.patch", {{"id", p->id}, {"patch", patch}})}));
}

std::vector<PaneBindingRow> BuilderPane::binding_rows() const {
    std::vector<PaneBindingRow> rows;
    const blueprint::Panel* p = panel();
    if (!p) return rows;
    for (const auto& slot : pane_slots(p->primitive)) {
        const auto it = p->bind.find(slot.name);
        const std::vector<std::string> bound = it == p->bind.end() ? std::vector<std::string>{} : it->second.bindings;
        if (slot.list) {
            for (size_t i = 0; i < bound.size(); ++i) rows.push_back({slot.name, i, slot.required, true, false, bound[i]});
            if (bound.size() < 16) rows.push_back({slot.name, bound.size(), slot.required && bound.empty(), true, true, ""});
        } else {
            rows.push_back({slot.name, 0, slot.required, false, false, bound.empty() ? std::string() : bound.front()});
        }
    }
    return rows;
}

const std::vector<PaneBindingChoice>& BuilderPane::binding_choices(const std::string& slot, size_t index) {
    const std::string k = focus_panel_ + "|" + slot + "|" + std::to_string(index);
    auto it = choices_.find(k);
    if (it != choices_.end()) return it->second;
    std::vector<PaneBindingChoice> out;
    const blueprint::Panel* p = panel();
    if (p && open_) {
        const bool list = slot_takes_list(p->primitive, slot);
        const auto bound_it = p->bind.find(slot);
        std::vector<std::string> bound = bound_it == p->bind.end() ? std::vector<std::string>{} : bound_it->second.bindings;
        const bool was_list = bound_it != p->bind.end() && bound_it->second.list;
        auto value_for = [&](const std::string& binding) -> json {
            if (!list) return binding.empty() ? json(nullptr) : json(binding);
            std::vector<std::string> next = bound;
            if (binding.empty()) {
                if (index < next.size()) next.erase(next.begin() + (std::ptrdiff_t)index);
            } else if (index < next.size()) {
                next[index] = binding;
            } else {
                next.push_back(binding);
            }
            if (next.empty()) return json(nullptr);
            if (next.size() == 1 && !was_list) return json(next.front());
            return json(next);
        };
        auto check = [&](PaneBindingChoice c) {
            PanePlan plan = simulate({invocation("panel.patch", {{"id", p->id}, {"patch", {{"bind", {{slot, value_for(c.binding)}}}}}})});
            c.fits = !plan.refusal;
            c.message = plan.refusal.message;
            out.push_back(std::move(c));
        };
        for (const auto& src : open_->blueprint.sources) {
            const auto sh = blueprint_shapes_.find(src.id);
            const bool tabular = sh != blueprint_shapes_.end() && sh->second.tabular;
            check({src.id, src.id, "", false, ""});
            if (tabular)
                for (const auto& c : sh->second.columns) check({src.id + "." + c.name, src.id, c.name, false, ""});
        }
        // Unbinding, for a row that holds a binding.
        if (index < bound.size()) check({"", "", "", false, ""});
    }
    return choices_.emplace(k, std::move(out)).first->second;
}

bool BuilderPane::set_binding(const std::string& slot, size_t index, const std::string& binding) {
    if (blocked()) return false;
    const blueprint::Panel* p = panel();
    if (!p) return refuse(Error(caliper_codes::kPanelNotFound, "No panel is focused.", ""));
    for (const auto& c : binding_choices(slot, index)) {
        if (c.binding != binding) continue;
        if (!c.fits) return refuse(Error(caliper_codes::kBlueprintSlotMismatch, c.message, "bind." + slot));
        break;
    }
    const bool list = slot_takes_list(p->primitive, slot);
    const auto it = p->bind.find(slot);
    std::vector<std::string> bound = it == p->bind.end() ? std::vector<std::string>{} : it->second.bindings;
    json value;
    if (!list) {
        value = binding.empty() ? json(nullptr) : json(binding);
    } else {
        if (binding.empty()) {
            if (index < bound.size()) bound.erase(bound.begin() + (std::ptrdiff_t)index);
        } else if (index < bound.size()) {
            bound[index] = binding;
        } else {
            bound.push_back(binding);
        }
        const bool was_list = it != p->bind.end() && it->second.list;
        value = bound.empty() ? json(nullptr) : bound.size() == 1 && !was_list ? json(bound.front()) : json(bound);
    }
    return run_plan(simulate({invocation("panel.patch", {{"id", p->id}, {"patch", {{"bind", {{slot, value}}}}}})}));
}

bool BuilderPane::remove_binding(const std::string& slot, size_t index) { return set_binding(slot, index, ""); }

bool BuilderPane::set_option(const std::string& name, const json& value) {
    if (blocked()) return false;
    const blueprint::Panel* p = panel();
    if (!p) return refuse(Error(caliper_codes::kPanelNotFound, "No panel is focused.", ""));
    return run_plan(simulate({invocation("panel.patch", {{"id", p->id}, {"patch", {{"options", {{name, value}}}}}})}),
                    "option." + name);
}

// ---- the focused source -----------------------------------------------------------------

std::string BuilderPane::source_id() const {
    if (const blueprint::Source* s = blueprint_source()) return s->id;
    const PaneSource* r = find_source(focus_source_);
    if (!r) return {};
    const auto it = pending_ids_.find(r->key);
    return it != pending_ids_.end() ? it->second : pane_source_id(r->name, open_ ? open_->blueprint : blueprint::Blueprint{});
}

bool BuilderPane::set_source_id(const std::string& id) {
    if (const blueprint::Source* s = blueprint_source()) {
        if (blocked()) return false;
        if (s->id == id) return true;
        PanePlan plan = plan_blueprint_text(pane_rename_source(open_->blueprint, s->id, id));
        plan.focus_source = "blueprint:" + id;
        const std::string old = "blueprint:" + s->id;
        const bool ok = run_plan(std::move(plan));
        if (ok && selected_ == old) selected_ = "blueprint:" + id;
        return ok;
    }
    const PaneSource* r = find_source(focus_source_);
    if (!r) return refuse(Error(caliper_codes::kSourceNotFound, "No source is focused.", ""));
    if (!pane_valid_id(id)) {
        blueprint::Blueprint trial = open_ ? open_->blueprint : blueprint::Blueprint{};
        blueprint::Source probe;
        probe.id = id;
        probe.catalog = r->catalog;
        trial.sources.push_back(probe);
        const blueprint::ValidationReport rep = blueprint::validate(trial);
        for (const auto& d : rep.diagnostics)
            if (d.code == caliper_codes::kBlueprintBadId) return refuse(d.to_error());
        return refuse(Error(caliper_codes::kBlueprintBadId, "The id " + id + " is not an id.", ""));
    }
    if (open_ && open_->blueprint.find_source(id))
        return refuse(Error(caliper_codes::kSourceExists, "The blueprint already has a source " + id + "; choose another id.", ""));
    pending_ids_[r->key] = id;
    primitive_plans_.clear();
    error_ = {};
    return true;
}

std::vector<PaneShape> BuilderPane::transform_shapes() {
    if (shapes_) return *shapes_;
    std::vector<PaneShape> out;
    if (const blueprint::Source* s = blueprint_source()) {
        out = pane_transform_shapes(open_->blueprint, s->id, port_->resolver());
        if (s->catalog) pane_name_dims(out, s->transforms, port_->dim_names(*s->catalog));
    } else if (const PaneSource* r = find_source(focus_source_)) {
        out.push_back(r->shape);
    }
    shapes_ = out;
    return out;
}

bool BuilderPane::add_transform(blueprint::TransformOp op) {
    if (blocked()) return false;
    json t;
    switch (op) {
        case blueprint::TransformOp::slice: t = {{"op", "slice"}, {"axis", 0}, {"index", 0}}; break;
        case blueprint::TransformOp::reduce: t = {{"op", "reduce"}, {"axis", 0}, {"fn", "mean"}}; break;
        case blueprint::TransformOp::normalise: t = {{"op", "normalise"}, {"mode", "minmax"}}; break;
        // Properties shows these steps read-only; they come from source.add or source.patch.
        case blueprint::TransformOp::window:
        case blueprint::TransformOp::surface:
        case blueprint::TransformOp::path:
            return refuse(Error(caliper_codes::kBlueprintBadTransform,
                                std::string("The builder pane adds slice, reduce and normalise steps; a ") +
                                    blueprint::to_string(op) + " step comes from source.add or source.patch.",
                                ""));
    }
    if (const blueprint::Source* s = blueprint_source()) {
        json all = json::array();
        for (const auto& x : s->transforms) all.push_back(transform_json(x));
        all.push_back(t);
        PanePlan plan = simulate({invocation("source.patch", {{"id", s->id}, {"patch", {{"transform", all}}}})});
        plan.focus_source = "blueprint:" + s->id;
        return run_plan(std::move(plan));
    }
    // A catalog source not in the blueprint: its first transform adds it.
    const PaneSource* r = find_source(focus_source_);
    if (!r || r->catalog.empty()) return refuse(Error(caliper_codes::kSourceNotFound, "No source is focused.", ""));
    const std::string id = source_id();
    PanePlan plan = simulate({invocation("source.add", {{"id", id}, {"catalog", r->catalog}, {"transform", json::array({t})}})});
    plan.focus_source = "blueprint:" + id;
    const std::string was = r->key;
    const bool ok = run_plan(std::move(plan));
    if (ok) {
        pending_ids_.erase(was);
        if (selected_ == was) selected_ = "blueprint:" + id, selected_column_.clear();
    }
    return ok;
}

bool BuilderPane::set_transform(size_t index, const json& transform) {
    if (blocked()) return false;
    const blueprint::Source* s = blueprint_source();
    if (!s || index >= s->transforms.size()) return refuse(Error(caliper_codes::kSourceNotFound, "No transform there.", ""));
    json all = json::array();
    for (size_t i = 0; i < s->transforms.size(); ++i) all.push_back(i == index ? transform : transform_json(s->transforms[i]));
    PanePlan plan = simulate({invocation("source.patch", {{"id", s->id}, {"patch", {{"transform", all}}}})});
    plan.focus_source = "blueprint:" + s->id;
    transform_note_.clear();
    return run_plan(std::move(plan), "transform." + std::to_string(index));
}

std::vector<std::string> BuilderPane::transform_axes(size_t index) {
    std::vector<std::string> out;
    const std::vector<PaneShape> shapes = transform_shapes();
    if (index >= shapes.size() || !shapes[index].known || shapes[index].tabular) return out;
    const PaneShape& in = shapes[index];
    for (size_t a = 0; a < in.dims.size(); ++a)
        out.push_back(pane_axis_text((int64_t)a, in.dims[a], a < in.names.size() ? in.names[a] : std::string()));
    return out;
}

namespace {

// The size of a step's axis on its input, or -1 when not known.
int64_t axis_size(const std::vector<PaneShape>& shapes, size_t index, int64_t axis) {
    if (index >= shapes.size() || !shapes[index].known || shapes[index].tabular) return -1;
    const auto rank = (int64_t)shapes[index].dims.size();
    if (axis < -rank || axis >= rank) return -1;
    return shapes[index].dims[(size_t)(axis < 0 ? axis + rank : axis)];
}

}  // namespace

std::vector<int64_t> BuilderPane::transform_axes_chosen(size_t index) {
    std::vector<int64_t> out;
    const blueprint::Source* s = blueprint_source();
    if (!s || index >= s->transforms.size() || s->transforms[index].axis.empty()) return out;
    const blueprint::Transform& t = s->transforms[index];
    const auto rank = (int64_t)transform_axes(index).size();
    // A slice names one axis; a reduce every axis of its list.
    const size_t n = t.op == blueprint::TransformOp::reduce ? t.axis.size() : 1;
    for (size_t k = 0; k < n; ++k) out.push_back(t.axis[k] < 0 && rank > 0 ? t.axis[k] + rank : t.axis[k]);
    return out;
}

std::string BuilderPane::transform_index_range(size_t index) {
    const blueprint::Source* s = blueprint_source();
    if (!s || index >= s->transforms.size() || s->transforms[index].op != blueprint::TransformOp::slice ||
        s->transforms[index].axis.empty())
        return {};
    return pane_index_range(axis_size(transform_shapes(), index, s->transforms[index].axis.front()));
}

bool BuilderPane::set_slice_index(size_t index, int64_t value) {
    if (blocked()) return false;
    const blueprint::Source* s = blueprint_source();
    if (!s || index >= s->transforms.size() || s->transforms[index].op != blueprint::TransformOp::slice)
        return refuse(Error(caliper_codes::kSourceNotFound, "No slice there.", ""));
    const int64_t axis = s->transforms[index].axis.empty() ? 0 : s->transforms[index].axis.front();
    const int64_t size = axis_size(transform_shapes(), index, axis);
    bool clamped = false;
    const int64_t kept = pane_clamp_index(value, size, &clamped);
    json t = transform_json(s->transforms[index]);
    t["index"] = kept;
    t.erase("start");
    t.erase("stop");
    t.erase("step");
    if (!set_transform(index, t)) return false;
    if (clamped) {
        transform_note_ = std::to_string(value) + " is outside " + pane_index_range(size);
        transform_note_step_ = index;
    }
    return true;
}

bool BuilderPane::set_transform_axis(size_t index, int64_t axis) {
    if (blocked()) return false;
    const blueprint::Source* s = blueprint_source();
    if (!s || index >= s->transforms.size()) return refuse(Error(caliper_codes::kSourceNotFound, "No transform there.", ""));
    const blueprint::Transform& was = s->transforms[index];
    json t = transform_json(was);
    if (was.op == blueprint::TransformOp::reduce) {
        // A reduce's axes are a list: the click adds the axis or takes it
        // out, and the last one stays, since a reduce over none is not one.
        std::vector<int64_t> axes = transform_axes_chosen(index);
        const auto rank = (int64_t)transform_axes(index).size();
        const int64_t a = axis < 0 && rank > 0 ? axis + rank : axis;
        const auto it = std::find(axes.begin(), axes.end(), a);
        if (it != axes.end() && axes.size() == 1) return true;
        if (it != axes.end()) axes.erase(it);
        else axes.insert(std::upper_bound(axes.begin(), axes.end(), a), a);
        t["axis"] = axes.size() == 1 ? json(axes.front()) : json(axes);
        return set_transform(index, t);
    }
    t["axis"] = axis;
    bool clamped = false;
    int64_t asked = 0;
    const int64_t size = axis_size(transform_shapes(), index, axis);
    if (was.op == blueprint::TransformOp::slice && was.index) {
        asked = *was.index;
        t["index"] = pane_clamp_index(asked, size, &clamped);
    }
    if (!set_transform(index, t)) return false;
    if (clamped) {
        transform_note_ = std::to_string(asked) + " is outside " + pane_index_range(size);
        transform_note_step_ = index;
    }
    return true;
}

std::string BuilderPane::canvas_hint() const {
    if (!build_ || !open_ || !open_->blueprint.panels.empty()) return {};
    return "Drop a data file, or pick a source in Sources";
}

bool BuilderPane::remove_transform(size_t index) {
    if (blocked()) return false;
    const blueprint::Source* s = blueprint_source();
    if (!s || index >= s->transforms.size()) return refuse(Error(caliper_codes::kSourceNotFound, "No transform there.", ""));
    json all = json::array();
    for (size_t i = 0; i < s->transforms.size(); ++i)
        if (i != index) all.push_back(transform_json(s->transforms[i]));
    PanePlan plan = simulate({invocation("source.patch", {{"id", s->id}, {"patch", {{"transform", all.empty() ? json(nullptr) : all}}}})});
    plan.focus_source = "blueprint:" + s->id;
    return run_plan(std::move(plan));
}

bool BuilderPane::set_blueprint_title(const std::string& title) {
    if (blocked()) return false;
    blueprint::Blueprint s = open_->blueprint;
    if (title.empty()) s.instrument.title.reset();
    else s.instrument.title = title;
    return run_plan(plan_blueprint_text(s), "blueprint.title");
}

bool BuilderPane::set_blueprint_description(const std::string& description) {
    if (blocked()) return false;
    blueprint::Blueprint s = open_->blueprint;
    if (description.empty()) s.instrument.description.reset();
    else s.instrument.description = description;
    return run_plan(plan_blueprint_text(s), "blueprint.description");
}

bool BuilderPane::remove_panel(const std::string& id) {
    update();   // outside build mode the pane is not drawn, so read the open blueprint now
    if (blocked()) return false;
    if (!open_->blueprint.find_panel(id))
        return refuse(Error(caliper_codes::kBlueprintUnknownPanel, "The open blueprint has no panel " + id + ".", "id"));
    if (!build_) end_gesture();
    const cb::CommandOrigin before = origin_;
    origin_ = build_ ? CommandOrigin::builder : CommandOrigin::ui;
    const bool ok = run_plan(simulate({invocation("panel.remove", {{"id", id}})}));
    origin_ = before;
    if (ok && focus_panel_ == id) focus_panel_.clear();
    return ok;
}

bool BuilderPane::remove_focused() {
    if (blocked()) return false;
    if (const blueprint::Panel* p = panel())
        return run_plan(simulate({invocation("panel.remove", {{"id", p->id}})}));
    if (const blueprint::Source* s = blueprint_source()) {
        // source.remove's own rule (source.in_use) is the session's; it is
        // checked here the same way.
        for (const auto& pp : open_->blueprint.panels)
            for (const auto& [slot, v] : pp.bind)
                for (const auto& b : v.bindings)
                    if (b.substr(0, b.find('.')) == s->id)
                        return refuse(Error(caliper_codes::kSourceInUse,
                                            "The panel " + pp.id + " binds the source " + s->id +
                                                "; change or remove that panel first.",
                                            "bind." + slot));
        PanePlan plan = simulate({invocation("source.remove", {{"id", s->id}})});
        const bool ok = run_plan(std::move(plan));
        if (ok) clear_focus();
        return ok;
    }
    return refuse(Error(caliper_codes::kBuilderNothing, "Nothing is focused.", ""));
}

bool BuilderPane::set_ratio(const std::string& path, double ratio) {
    if (blocked()) return false;
    const std::optional<blueprint::LayoutNode> root = cb::effective_layout(open_->blueprint);
    if (!root) return refuse(Error(caliper_codes::kLayoutInvalid, "The blueprint has no layout.", ""));
    const blueprint::LayoutNode* n = pane_layout_node(*root, path);
    if (!n || n->kind != blueprint::LayoutNode::Kind::split || n->children.size() != 2)
        return refuse(Error(caliper_codes::kLayoutInvalid, "No split of two panels there.", path));
    const blueprint::LayoutNode next = pane_with_ratio(*root, path, pane_snap_ratio(ratio));
    if (open_->blueprint.layout && next == *open_->blueprint.layout) return true;
    return run_plan(simulate({invocation("layout.set", {{"layout", cb::layout_to_flat(next, open_->blueprint)}})}),
                    "ratio." + path);
}

// ---- the blueprint text ----------------------------------------------------------------------

void BuilderPane::set_editing(bool on) {
    if (on == editing_) return;
    editing_ = on;
    end_gesture();
    draft_ = open_ ? open_->text : std::string();
    draft_pending_ = false;
    diagnostics_.clear();
}

const std::string& BuilderPane::text() const {
    static const std::string none;
    if (editing_) return draft_;
    return open_ ? open_->text : none;
}

bool BuilderPane::set_draft(std::string text) {
    if (!editing_) set_editing(true);
    draft_ = std::move(text);
    if (!port_->ready()) {
        draft_pending_ = true;
        return refuse(Error(caliper_codes::kBuilderBusy, "A loader is running; the change waits until it is done.", ""));
    }
    const cb::BlueprintTextCheck check = cb::check_blueprint_text(draft_, port_->resolver());
    diagnostics_.clear();
    if (check.error) {
        for (const auto& d : check.diagnostics)
            if (d.is_error()) diagnostics_.push_back(d);
        if (diagnostics_.empty()) {
            blueprint::Diagnostic d;
            d.code = check.error.code;
            d.message = check.error.message;
            diagnostics_.push_back(d);
        }
        draft_pending_ = true;
        error_ = check.error;
        return false;
    }
    draft_pending_ = false;
    if (open_ && check.blueprint == open_->blueprint) {
        error_ = {};
        return true;   // the same blueprint, written another way
    }
    const bool own = in_gesture();
    if (!own) begin_gesture("text");
    PanePlan plan = simulate({invocation("blueprint.set_text", {{"text", draft_}})});
    // The draft stays as typed while the person types; reread() keeps it,
    // since it is applied.
    const std::string typed = draft_;
    const bool ok = run_plan(std::move(plan), "text");
    if (!own) end_gesture();
    draft_ = typed;
    return ok;
}

// ---- history and saving -----------------------------------------------------------------

bool BuilderPane::undo() {
    if (!port_->ready()) return refuse(Error(caliper_codes::kBuilderBusy, "A loader is running.", ""));
    end_gesture();
    if (editing_ && draft_pending_) set_editing(false);
    const CommandResult r = send(invocation("history.undo", json::object()), {}, {});
    if (!r.ok) return refuse(r.error);
    error_ = {};
    reread();
    if (editing_) draft_ = open_ ? open_->text : std::string();
    return true;
}

bool BuilderPane::redo() {
    if (!port_->ready()) return refuse(Error(caliper_codes::kBuilderBusy, "A loader is running.", ""));
    end_gesture();
    if (editing_ && draft_pending_) set_editing(false);
    const CommandResult r = send(invocation("history.redo", json::object()), {}, {});
    if (!r.ok) return refuse(r.error);
    error_ = {};
    reread();
    if (editing_) draft_ = open_ ? open_->text : std::string();
    return true;
}

bool BuilderPane::can_undo() const { return port_->ready() && port_->can_undo(); }

bool BuilderPane::can_redo() const { return port_->ready() && port_->can_redo(); }

bool BuilderPane::save() {
    if (blocked()) return false;
    // A bundled original offers Save as Copy, and an instrument that was never
    // saved asks for its name (the seam gets "" for it); else the save is direct.
    const std::string id = open_->id.value_or("");
    const auto document_id = open_->document_id;
    if (save_copy_ && save_copy_(id, [this, document_id] {
            if (!blocked() && open_->document_id == document_id) save_current();
        })) return true;
    return save_current();
}

bool BuilderPane::save_current() {
    if (save_) return refuse(Error(caliper_codes::kBuilderBusy, "A save is running.", ""));
    json args = json::object();
    // The open blueprint's own instrument is saved over; a new one is written new.
    if (open_->path) args["overwrite"] = true;
    args["document_id"] = open_->document_id;
    auto inv = invocation("instrument.save", args);
    record_sent(inv);
    save_ = port_->submit(std::move(inv));
    error_ = {};
    return true;
}

// ---- files ------------------------------------------------------------------------------

bool BuilderPane::drop_files(const std::vector<std::string>& paths, CommandOrigin origin) {
    if (paths.empty()) return refuse(Error(caliper_codes::kBuilderNothing, "No files.", ""));
    if (import_) return refuse(Error(caliper_codes::kBuilderBusy, "An import is running.", ""));
    json list = json::array();
    for (const auto& p : paths) list.push_back(p);
    CommandInvocation inv = invocation("data.import", {{"paths", list}, {"run", true}});
    inv.origin = origin;
    inv.group = next_group();
    refused_.clear();
    record_sent(inv);
    import_ = port_->submit(std::move(inv));
    error_ = {};
    return true;
}

}  // namespace caliper_host
