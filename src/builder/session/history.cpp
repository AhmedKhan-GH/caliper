// The kept steps of the open blueprint and the time cursor
// (caliper_builder/session/history.h, design/instrument-interface.md,
// section Time Transport).
//
// Each source that keeps steps has a ring: a map from step to the value
// after the source's history point, at most `depth` values, oldest first.
// The budget shares kHistoryBudgetBytes among the rings by bytes: no ring
// keeps more than kHistorySourceBytes, then the largest rings shorten first
// (water filling), and a ring whose value size is not known yet counts as
// empty.
//
// Each published resource of a program has a ring of versions by step
// (design/programmable-graphics.md, Kept Versions), thinned evenly: when it
// is full, every second version goes and the stride between kept versions
// doubles. The rings of resources share kHistoryResourceBytes, and the
// sources' water filling gets the budget less what the resources hold.
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/evaluation_scope.h>

#include <caliper_builder/source_gate.h>
#include <caliper_builder/loaders/tensor_ops.h>
#include <caliper_builder/session/chain_hooks.h>
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/session/values.h>
#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/source_gate.h>

#include "machine_budget.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <set>

namespace caliper_builder {

namespace {

using json = nlohmann::json;

// The largest stride between kept versions of a resource, in steps: the
// steps of the wire, 2^53 - 1, so that doubling never overflows.
constexpr std::int64_t kStrideMax = (std::int64_t(1) << 53) - 1;

bool is_live_catalog(const std::optional<std::string>& catalog) {
    return catalog && catalog->rfind("live:", 0) == 0;
}

// The sources from the root down to `source`, through `from`; empty when the
// chain has a missing source or a cycle.
std::vector<const blueprint::Source*> chain_path(const blueprint::Blueprint& s, const blueprint::Source& source) {
    std::vector<const blueprint::Source*> path;
    std::set<std::string> seen;
    const blueprint::Source* at = &source;
    while (at) {
        if (!seen.insert(at->id).second) return {};
        path.push_back(at);
        if (!at->from) break;
        const blueprint::Source* next = nullptr;
        for (const blueprint::Source& c : s.sources)
            if (c.id == *at->from) next = &c;
        if (!next) return {};
        at = next;
    }
    std::reverse(path.begin(), path.end());
    return path;
}

bool is_shipped(blueprint::TransformOp op) {
    return op == blueprint::TransformOp::slice || op == blueprint::TransformOp::reduce || op == blueprint::TransformOp::normalise;
}

// What one source keeps, from the blueprint.
struct RingPlan {
    std::string catalog;          // the root's catalog id
    std::string evaluation_role;
    std::int64_t requested = 0;   // the depth before the budget
    std::size_t point = 0;        // the chain steps applied to the kept value
    json prefix = json::array();  // their records, which name the chain for a reset
    bool declared = false;        // the source states `history`, so it keeps the steps of a series too
};

// The records of the first `point` steps of a chain, which a kept value has
// applied.
json kept_prefix(const std::vector<const blueprint::Source*>& path, std::size_t point) {
    json prefix = json::array();
    std::size_t k = 0;
    for (const blueprint::Source* p : path) {
        json records = blueprint::to_json(*p).value("transform", json::array());
        for (auto& r : records) {
            if (k++ >= point) break;
            if (r.is_object()) r.erase("x");
            prefix.push_back(std::move(r));
        }
    }
    return prefix;
}

// The parsed steps of a prefix, up to the first record that does not parse.
std::vector<TensorTransform> prefix_steps(const json& prefix) {
    std::vector<TensorTransform> steps;
    for (const json& record : prefix) {
        TensorTransform t;
        if (transform_from_json(record, &t)) break;
        steps.push_back(t);
    }
    return steps;
}

std::optional<RingPlan> plan_of(const blueprint::Blueprint& s, const blueprint::Source& source) {
    const std::vector<const blueprint::Source*> path = chain_path(s, source);
    if (path.empty() || !is_live_catalog(path.front()->catalog)) return std::nullopt;
    RingPlan plan;
    const auto& root = *path.front();
    plan.catalog = root.evaluation_catalog.empty() ? *root.catalog : root.evaluation_catalog;
    plan.evaluation_role = root.evaluation_role;
    plan.point = history_point(s, source);
    plan.requested = history_depth(s, source);
    plan.declared = source.history.has_value();
    if (plan.requested <= 0) return std::nullopt;
    plan.prefix = kept_prefix(path, plan.point);
    return plan;
}

struct CursorSource {
    std::string id;
    std::string raw_fallback;
    std::int64_t start = std::numeric_limits<std::int64_t>::min();
    std::int64_t stop = std::numeric_limits<std::int64_t>::max();
};

struct CursorScope {
    std::vector<CursorSource> required;
    std::vector<std::pair<blueprint::Reference, std::uint64_t>> references;
};

bool reads_cursor(const blueprint::Reference& ref) {
    return ref.kind == blueprint::Reference::Kind::state && ref.target == blueprint::kCursorState;
}

void observe_reference(const blueprint::Reference& ref, const ChainContext& ctx, CursorScope& scope) {
    if (ctx.values && !reads_cursor(ref)) scope.references.emplace_back(ref, ctx.values->version(ref));
}

// The same history a held panel binding reads. A window uses its named ring.
// A direct binding can use the attached view if its named ring has no sample.
std::optional<CursorSource> cursor_source(const blueprint::Blueprint& blueprint, const blueprint::Source& source,
                                          const ChainContext& ctx, CursorScope& scope) {
    const auto path = chain_path(blueprint, source);
    if (path.empty() || !is_live_catalog(path.front()->catalog) ||
        caliper::is_on_demand_catalog(*path.front()->catalog)) return std::nullopt;
    for (auto part = path.rbegin(); part != path.rend(); ++part) {
        for (auto step = (*part)->transforms.rbegin(); step != (*part)->transforms.rend(); ++step) {
            if (step->op != blueprint::TransformOp::window) continue;
            if (!(*part)->from) return std::nullopt;
            // A cursor-dependent window can have different bounds at each
            // target, so it cannot set a fixed floor for the other bindings.
            if (std::any_of(step->references.begin(), step->references.end(),
                            [](const auto& item) { return reads_cursor(item.second); })) return std::nullopt;
            CursorSource out{*(*part)->from, {}};
            for (const auto& [_, ref] : step->references) observe_reference(ref, ctx, scope);
            blueprint::Transform literal;
            if (substitute_references(*step, ctx, &literal)) {
                out.start = 1;
                out.stop = 0;
                return out;
            }
            if (literal.start) out.start = *literal.start;
            if (literal.stop) out.stop = *literal.stop;
            return out;
        }
    }
    for (auto part = path.rbegin(); part != path.rend(); ++part)
        if (history_depth(blueprint, **part) > 0) return CursorSource{(*part)->id, *path.front()->catalog};
    return std::nullopt;
}

CursorScope cursor_sources(const blueprint::Blueprint& blueprint, const ValueStore* values) {
    const ChainContext ctx{values};
    CursorScope out;
    for (const blueprint::Panel& panel : blueprint.panels) {
        if (panel.primitive != blueprint::Primitive::ui) continue;
        const std::size_t before = out.required.size();
        bool window_required = false;
        const auto bind = [&](const std::string& binding) {
            const auto* source = blueprint.find_source(binding.substr(0, binding.find('.')));
            if (!source) return;
            auto plan = cursor_source(blueprint, *source, ctx, out);
            if (!plan) return;
            window_required |= plan->raw_fallback.empty();
            out.required.push_back(std::move(*plan));
        };
        for (const auto& [_, slot] : panel.bind) {
            for (const auto& binding : slot.bindings) bind(binding);
            if (slot.bindings.empty() && slot.reference) {
                observe_reference(*slot.reference, ctx, out);
                std::string binding;
                if (!reference_binding(*slot.reference, &ctx, &binding)) bind(binding);
            }
        }
        // A fixed window gates its pane. Other panes allow partial history.
        if (!window_required) out.required.resize(before);
    }
    return out;
}

// Water filling over bytes: the depth of each ring so that all fit the
// budget, the largest rings shortened first.
std::vector<std::int64_t> budget_depths(const std::vector<std::int64_t>& requested,
                                        const std::vector<std::uint64_t>& step_bytes, std::uint64_t budget) {
    const std::size_t n = requested.size();
    std::vector<std::int64_t> depth(requested);
    long double total = 0;
    for (std::size_t i = 0; i < n; ++i) total += (long double)requested[i] * step_bytes[i];
    if (total <= budget) return depth;
    // Find the cap C on each ring's bytes with sum(min(want_i, C)) == budget.
    std::vector<long double> want(n);
    for (std::size_t i = 0; i < n; ++i) want[i] = (long double)requested[i] * step_bytes[i];
    std::vector<long double> sorted(want);
    std::sort(sorted.begin(), sorted.end());
    long double left = budget;
    long double cap = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const long double share = left / (long double)(n - i);
        if (sorted[i] <= share) {
            left -= sorted[i];
            continue;
        }
        cap = share;
        break;
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (step_bytes[i] == 0 || want[i] <= cap) continue;
        depth[i] = (std::int64_t)std::floor(cap / (long double)step_bytes[i]);
    }
    return depth;
}

// Why a ring keeps `depth` of its `requested` steps: the source, the size of
// one step, the share of one source and of all, and the step that helps.
std::string budget_note(const std::string& id, std::int64_t depth, std::int64_t requested, std::uint64_t step_bytes,
                        std::uint64_t total_budget) {
    auto mib = [](std::uint64_t b) {
        char text[32];
        std::snprintf(text, sizeof text, "%.1f MiB", double(b) / double(1 << 20));
        return std::string(text);
    };
    return "The source " + id + " keeps " + std::to_string(depth) + " of its " + std::to_string(requested) +
           " steps, because one step holds " + mib(step_bytes) + ", one source keeps at most " +
           mib(kHistorySourceBytes) + " and all sources share " + mib(total_budget) +
           ". A reduce step in the source before its kept value, such as a mean over an axis, keeps more steps.";
}

// The live registry of the catalog ids each history keeps, so that the live
// catalog copies each of their snapshots (kept_catalog_ids()).
struct CatalogIds {
    std::mutex mutex;
    std::vector<std::string> ids;
};

std::mutex& registry_mutex() {
    static std::mutex m;
    return m;
}

std::map<const StepHistory*, std::shared_ptr<CatalogIds>>& registry() {
    static std::map<const StepHistory*, std::shared_ptr<CatalogIds>> r;
    return r;
}

}  // namespace

std::uint64_t history_budget_bytes() {
    return caliper_host::history_budget_bytes();
}

std::uint64_t history_budget_bytes(std::uint64_t ram_bytes) {
    return caliper_host::resolve_ram_budget(caliper_host::kHistoryBudgetRule, ram_bytes);
}

std::int64_t history_depth(const blueprint::Blueprint& s, const blueprint::Source& source) {
    const std::vector<const blueprint::Source*> path = chain_path(s, source);
    if (path.empty() || !is_live_catalog(path.front()->catalog)) return 0;
    // A chain that holds a window reads kept steps itself and keeps none.
    for (const blueprint::Source* p : path)
        for (const blueprint::Transform& t : p->transforms)
            if (t.op == blueprint::TransformOp::window) return 0;
    if (source.history) return std::max<std::int64_t>(0, *source.history);
    if (source.from) return 0;
    // The first step of a live root that is an operator runs in the script and
    // gives geometry, whose steps this work does not keep.
    if (!source.transforms.empty() && !is_shipped(source.transforms.front().op)) return 0;
    // An on-demand evaluation answers the present model, thus its root keeps
    // steps only when it states `history`.
    if (caliper::is_on_demand_catalog(*path.front()->catalog)) return 0;
    return kDefaultLiveDepth;
}

bool keeps_no_history(const blueprint::Blueprint& s, const blueprint::Source& source) {
    const std::vector<const blueprint::Source*> path = chain_path(s, source);
    if (path.empty() || !is_live_catalog(path.front()->catalog)) return false;
    for (const blueprint::Source* p : path) {
        if (history_depth(s, *p) > 0) return false;
        for (const blueprint::Transform& t : p->transforms)
            if (t.op == blueprint::TransformOp::window) return false;
    }
    return true;
}

bool reads_newest_evaluation(const blueprint::Blueprint& s, const blueprint::Source& source) {
    // An evaluation source that keeps no history (rule G1) reads the newest reply of its run.
    return keeps_no_history(s, source) && caliper::is_on_demand_catalog(*chain_path(s, source).front()->catalog);
}

std::optional<std::pair<std::int64_t, TensorData>> kept_value_at(const StepHistorySource& history,
                                                                  const blueprint::Blueprint* blueprint,
                                                                  const std::string& source, std::int64_t step,
                                                                  DataSources* sources) {
    const blueprint::Source* found = blueprint ? blueprint->find_source(source) : nullptr;
    if (!found) return history.at(source, step);
    // Read the live reply even when the raw history exceeds its budget.
    const std::vector<const blueprint::Source*> path = chain_path(*blueprint, *found);
    if (path.empty()) return history.at(source, step);
    const auto& root = *path.front();
    const bool scoped = !root.evaluation_catalog.empty();
    const bool reads_newest = reads_newest_evaluation(*blueprint, *found);
    if (!reads_newest) return history.at(source, step);
    const std::string& catalog = scoped ? root.evaluation_catalog : *root.catalog;
    std::optional<std::pair<std::int64_t, TensorData>> newest;
    const bool has_live_provider = sources && sources->get(CatalogKind::live);
    if (reads_newest && has_live_provider) {
        ServedData served = sources->read(catalog, {});
        if (!served.error && served.tensor.valid())
            newest = std::make_pair(served.step.value_or(0), std::move(served.tensor));
    } else {
        newest = history.at(catalog, reads_newest ? std::numeric_limits<std::int64_t>::max() : step);
    }
    if (!newest) return std::nullopt;
    if (scoped) {
        auto value = read_evaluation_tensor(newest->second, root.evaluation_role);
        if (!value.tensor.valid()) return std::nullopt;
        newest->first = value.step.value_or(newest->first);
        newest->second = std::move(value.tensor);
    }
    const std::vector<TensorTransform> steps = prefix_steps(kept_prefix(path, history_point(*blueprint, *found)));
    if (!steps.empty()) {
        TensorResult t = apply_transforms(newest->second, steps);
        if (t.error) return std::nullopt;
        newest->second = std::move(t.tensor);
    }
    return newest;
}

std::size_t history_point(const blueprint::Blueprint& s, const blueprint::Source& source) {
    std::size_t point = 0;
    for (const blueprint::Source* p : chain_path(s, source))
        for (const blueprint::Transform& t : p->transforms) {
            if (!is_shipped(t.op) || !t.references.empty()) return point;
            ++point;
        }
    return point;
}

std::map<std::string, std::int64_t> requested_depths(const blueprint::Blueprint& blueprint) {
    std::map<std::string, std::int64_t> out;
    for (const blueprint::Source& source : blueprint.sources)
        if (const std::optional<RingPlan> plan = plan_of(blueprint, source))
            out[plan->catalog] = std::max(out[plan->catalog], plan->requested);
    return out;
}

std::vector<std::string> kept_catalog_ids(const StepHistory& history) {
    std::shared_ptr<CatalogIds> ids;
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        const auto it = registry().find(&history);
        if (it == registry().end()) return {};
        ids = it->second;
    }
    std::lock_guard<std::mutex> lock(ids->mutex);
    return ids->ids;
}

struct StepHistory::Impl {
    struct Ring {
        bool raw_view = false;
        bool series = false;
        bool replayable = false;
        std::uint32_t kind = 0;
        std::vector<std::string> dims;
        RingPlan plan;
        std::vector<TensorTransform> steps;   // the prefix, parsed
        std::int64_t depth = 0;               // after the budget
        std::map<std::int64_t, TensorData> values;
        std::uint64_t bytes = 0;
        std::uint64_t step_bytes = 0;         // largest value in the mixed-shape ring
        std::string note;                     // why the budget shortened it
        std::vector<std::int64_t> shape;
        DType dtype = DType::f32;
    };

    // The versions of one published resource.
    struct ResourceRing {
        std::string program;
        std::string pin;                      // the piece hash of the program when the ring began
        std::uint32_t keep = kResourceKeepDefault;
        std::vector<ResourceField> fields;
        std::int64_t stride = 0;              // steps between kept versions; 0 keeps every version
        bool provisional = false;             // the newest version is kept only until a later one comes
        std::map<std::int64_t, ResourceVersion> versions;
        std::uint64_t bytes = 0;
        std::size_t committed() const { return versions.size() - (provisional && !versions.empty() ? 1 : 0); }
    };

    mutable std::mutex mutex;
    std::uint64_t budget_bytes = kHistoryBudgetFloorBytes;
    std::uint64_t replay_archive_bytes = 0;
    bool under_pressure = false;
    std::map<std::string, Ring> rings;        // by source id
    std::map<std::string, ResourceRing> resources;   // by "<program>/<resource>"
    std::map<std::string, std::string> pins;  // the open blueprint's instances of pieces: id to piece hash
    std::map<std::string, std::string> retained_pins;
    // The largest depth that an instrument of the open project requests, by
    // catalog id (retain_depths()); every run shares it.
    std::map<std::string, std::int64_t> project_depths;
    std::map<std::string, std::int64_t> instrument_depths;
    std::map<std::string, RingPlan> evaluation_sources;
    std::uint64_t resource_bytes = 0;
    std::uint64_t resource_serial = 0;        // the serial of the newest version kept
    CursorState cursor;
    const ValueStore* cursor_values = nullptr;
    CursorScope cursor_scope;
    std::optional<double> blueprint_speed;         // the transport's speed at the last configure
    double play = 0;                          // the fraction of a step that play has moved
    // The newest step of each live view in this epoch, by catalog id.
    std::map<std::string, std::int64_t> newest;
    std::shared_ptr<CatalogIds> ids = std::make_shared<CatalogIds>();

    std::string run;
    blueprint::Blueprint blueprint;
    std::string instrument_id;
    std::deque<std::pair<std::string, std::map<std::string, Ring>>> saved_instruments;
    std::deque<std::pair<std::string, std::unique_ptr<Impl>>> inactive;

    std::uint64_t bytes() const {
        std::uint64_t total = resource_bytes;
        for (const auto& [_, ring] : rings) total += ring.bytes;
        return total;
    }

    std::uint64_t ring_budget() const { return budget_bytes - replay_archive_bytes; }

    // What the raw ring of `catalog` requests: 1 for an evaluation view, which
    // keeps only its newest reply (append_to), else 64, or more when an instrument
    // of the project or a source ring of the open blueprint asks for more.
    std::int64_t raw_request(const std::string& catalog) const {
        const bool evaluation = caliper::is_on_demand_catalog(catalog);
        std::int64_t want = evaluation ? 1 : kDefaultLiveDepth;
        if (is_owned_evaluation_catalog(catalog)) {
            if (const auto it = project_depths.find(catalog); it != project_depths.end())
                want = std::max(want, it->second);
            if (const auto it = instrument_depths.find(catalog); it != instrument_depths.end())
                want = std::max(want, it->second);
            return want;
        }
        if (evaluation) return want;
        if (const auto it = project_depths.find(catalog); it != project_depths.end()) want = std::max(want, it->second);
        for (const auto& [id, ring] : rings)
            if (!ring.raw_view && ring.plan.catalog == catalog) want = std::max(want, ring.plan.requested);
        return want;
    }

    std::uint64_t saved_instrument_bytes() const {
        std::uint64_t total = 0;
        for (const auto& [_, saved] : saved_instruments)
            for (const auto& [id, ring] : saved) total += ring.bytes;
        return total;
    }

    void swap_run(Impl& other) {
        rings.swap(other.rings);
        resources.swap(other.resources);
        pins.swap(other.pins);
        newest.swap(other.newest);
        saved_instruments.swap(other.saved_instruments);
        std::swap(instrument_id, other.instrument_id);
        std::swap(blueprint_speed, other.blueprint_speed);
        std::swap(resource_bytes, other.resource_bytes);
        std::swap(cursor, other.cursor);
        std::swap(play, other.play);
    }

    void fit_inactive() {
        std::uint64_t total = bytes() + saved_instrument_bytes(), published = resource_bytes;
        for (const auto& [_, saved] : inactive) {
            total += saved->bytes();
            published += saved->resource_bytes;
        }
        while (!saved_instruments.empty() && total > ring_budget()) {
            const auto& oldest = saved_instruments.front().second;
            for (const auto& [id, ring] : oldest) total -= ring.bytes;
            saved_instruments.pop_front();
        }
        while (!inactive.empty() && (total > ring_budget() || published > kHistoryResourceBytes || inactive.size() > 16)) {
            total -= inactive.front().second->bytes();
            published -= inactive.front().second->resource_bytes;
            inactive.pop_front();
        }
    }

    void publish_ids() {
        std::set<std::string> set;
        for (const auto& [id, r] : rings) set.insert(r.plan.catalog);
        std::lock_guard<std::mutex> lock(ids->mutex);
        ids->ids.assign(set.begin(), set.end());
    }

    void trim(Ring& r) {
        while ((std::int64_t)r.values.size() > r.depth && !r.values.empty()) {
            r.bytes -= r.values.begin()->second.nbytes();
            r.values.erase(r.values.begin());
        }
    }

    void apply_budget() {
        std::vector<std::int64_t> requested;
        std::vector<std::uint64_t> step_bytes;
        for (auto& [id, r] : rings) {
            r.step_bytes = 0;
            for (const auto& [step, value] : r.values) r.step_bytes = std::max(r.step_bytes, value.nbytes());
            // One source keeps at most its share, so that one raw activation
            // never takes the whole budget from the others.
            std::int64_t want = r.plan.requested;
            if (r.step_bytes > 0)
                want = std::min<std::int64_t>(want, std::int64_t(kHistorySourceBytes / r.step_bytes));
            requested.push_back(want);
            step_bytes.push_back(r.step_bytes);
        }
        const std::uint64_t resource_limit = std::min(kHistoryResourceBytes, ring_budget());
        const std::uint64_t used_resources = std::min(resource_bytes, resource_limit);
        const std::uint64_t budget = ring_budget() - used_resources;
        const std::vector<std::int64_t> depth = budget_depths(requested, step_bytes, budget);
        std::size_t i = 0;
        for (auto& [id, r] : rings) {
            r.depth = depth[i++];
            r.note = r.depth < r.plan.requested ? budget_note(id, r.depth, r.plan.requested, r.step_bytes, budget_bytes)
                                                : "";
            trim(r);
        }
    }

    std::optional<std::int64_t> first_usable(const std::string& id, const CursorSource& source) const {
        const auto ring = rings.find(id);
        if (ring == rings.end()) return std::nullopt;
        const auto sample = ring->second.values.lower_bound(source.start);
        if (sample == ring->second.values.end() || sample->first > source.stop) return std::nullopt;
        return sample->first;
    }

    void refresh_cursor_scope() {
        if (!cursor_values) return;
        for (const auto& [ref, version] : cursor_scope.references) {
            if (cursor_values->version(ref) == version) continue;
            cursor_scope = cursor_sources(blueprint, cursor_values);
            bounds();
            return;
        }
    }

    // The latest of the first usable stamps. Earlier samples stay readable
    // through the history even when they cannot supply the whole instrument.
    std::optional<std::int64_t> cursor_floor() const {
        std::int64_t first = std::numeric_limits<std::int64_t>::min();
        for (const CursorSource& source : cursor_scope.required) {
            auto sample = first_usable(source.id, source);
            if (!source.raw_fallback.empty()) {
                const auto raw = first_usable(source.raw_fallback, source);
                if (raw && (!sample || *raw < *sample)) sample = raw;
            }
            // A direct binding can fall back to a live value with no stamp.
            if (sample) first = std::max(first, *sample);
            else if (source.raw_fallback.empty()) return std::nullopt;
        }
        return first;
    }

    bool shows_steps(const std::string& id, const Ring& ring) const {
        return !ring.raw_view || (is_owned_evaluation_catalog(id) && instrument_depths.count(id) != 0);
    }

    static auto first_of(const Ring& ring, std::int64_t depth) {
        if (ring.values.size() <= static_cast<std::size_t>(depth)) return ring.values.begin();
        return std::prev(ring.values.end(), depth);
    }

    auto first_visible(const std::string& id, const Ring& ring, std::int64_t floor) const {
        const auto first = ring.raw_view ? first_of(ring, instrument_depths.at(id)) : ring.values.begin();
        return first != ring.values.end() && first->first < floor ? ring.values.lower_bound(floor) : first;
    }

    std::vector<std::int64_t> steps_locked() const {
        const auto floor = cursor_floor();
        if (!floor) return {};
        std::set<std::int64_t> all;
        for (const auto& [id, r] : rings)
            if (shows_steps(id, r))
                for (auto it = first_visible(id, r, *floor); it != r.values.end(); ++it) all.insert(it->first);
        for (const auto& [key, r] : resources)
            for (auto it = r.versions.lower_bound(*floor); it != r.versions.end(); ++it) all.insert(it->first);
        return {all.begin(), all.end()};
    }

    void drop_version(ResourceRing& r, std::map<std::int64_t, ResourceVersion>::iterator it) {
        r.bytes -= it->second.nbytes();
        resource_bytes -= it->second.nbytes();
        r.versions.erase(it);
    }

    // Drops a ring and its newest step, so that the next ring of the key
    // starts no epoch against the versions of the one dropped.
    void drop_ring(std::map<std::string, ResourceRing>::iterator it) {
        resource_bytes -= it->second.bytes;
        newest.erase("resource:" + it->first);
        resources.erase(it);
    }

    // Drops every second kept version, the oldest and the newest kept ones
    // excepted, and doubles the stride; false when fewer than three are kept.
    bool thin(ResourceRing& r) {
        const std::size_t n = r.committed();
        if (n < 3) return false;
        auto last = r.versions.begin();
        std::advance(last, (std::ptrdiff_t)(n - 1));
        const std::uint64_t span = static_cast<std::uint64_t>(last->first) - static_cast<std::uint64_t>(r.versions.begin()->first);
        const std::int64_t gap = (std::int64_t)std::max<std::uint64_t>(1, std::min<std::uint64_t>(span / (n - 1), kStrideMax));
        std::size_t i = 0;
        for (auto it = r.versions.begin(); i < n; ++i) {
            if (i % 2 == 1 && i != n - 1) {
                auto next = std::next(it);
                drop_version(r, it);
                it = next;
            } else {
                ++it;
            }
        }
        r.stride = r.stride == 0 ? 2 * gap : std::min<std::int64_t>(2 * r.stride, kStrideMax);
        return true;
    }

    // The versions one ring keeps at most: its `keep`, and what fits one
    // source's share at the size of its newest version, at least 3, besides
    // a provisional newest one.
    static std::size_t capacity(const ResourceRing& r) {
        const std::uint64_t one = r.versions.empty() ? 0 : r.versions.rbegin()->second.nbytes();
        const std::uint64_t by_bytes = one == 0 ? r.keep : std::max<std::uint64_t>(3, kHistorySourceBytes / one);
        return (std::size_t)std::min<std::uint64_t>(r.keep, by_bytes);
    }

    // Keeps one version: the same step again replaces it in its place; else
    // the provisional newest gives way, and the version is kept for good when
    // it is at least the stride after the newest kept one, else provisionally.
    // Then the ring thins while over its capacity, and the largest rings thin
    // while all resources pass their share.
    void keep_version(ResourceRing& r, ResourceVersion v) {
        const std::int64_t step = v.step;
        if (auto same = r.versions.find(step); same != r.versions.end()) {
            r.bytes = r.bytes - same->second.nbytes() + v.nbytes();
            resource_bytes = resource_bytes - same->second.nbytes() + v.nbytes();
            same->second = std::move(v);
            fit_budget(r, step);
            return;
        }
        if (r.provisional && !r.versions.empty()) drop_version(r, std::prev(r.versions.end()));
        r.provisional = false;
        bool due = r.stride == 0 || r.versions.empty();
        if (!due) {
            const std::int64_t newest = r.versions.rbegin()->first;
            due = step > newest &&
                  static_cast<std::uint64_t>(step) - static_cast<std::uint64_t>(newest) >= static_cast<std::uint64_t>(r.stride);
        }
        r.bytes += v.nbytes();
        resource_bytes += v.nbytes();
        r.versions[step] = std::move(v);
        r.provisional = !due;
        while (r.committed() > capacity(r))
            if (!thin(r)) drop_version(r, r.versions.begin());   // a keep of 1 or 2
        fit_budget(r, step);
    }

    // Holds all resources to min(kHistoryResourceBytes, budget_bytes) after
    // `r` kept a version at `step`: the largest ring with three or more
    // versions thins first, then the largest ring with two or more drops its
    // oldest, and when every ring keeps one version, the version at `step` is
    // not kept.
    void fit_budget(ResourceRing& r, std::int64_t step) {
        const std::uint64_t resource_limit = std::min(kHistoryResourceBytes, ring_budget());
        while (resource_bytes > resource_limit) {
            ResourceRing* largest = nullptr;
            for (auto& [key, other] : resources)
                if (other.committed() >= 3 && (!largest || other.bytes > largest->bytes)) largest = &other;
            if (largest && thin(*largest)) continue;
            largest = nullptr;
            for (auto& [key, other] : resources)
                if (other.versions.size() >= 2 && (!largest || other.bytes > largest->bytes)) largest = &other;
            if (largest) {
                drop_version(*largest, largest->versions.begin());
                continue;
            }
            if (auto it = r.versions.find(step); it != r.versions.end()) drop_version(r, it);
            r.provisional = false;
            break;
        }
    }

    // Updates `first` and clamps a held cursor that fell out of the usable range.
    void bounds() {
        const auto floor = cursor_floor();
        std::optional<std::int64_t> first;
        if (floor) {
            const auto add_first = [&](const auto& it, const auto& end) {
                if (it != end) first = first ? std::min(*first, it->first) : it->first;
            };
            for (const auto& [id, r] : rings)
                if (shows_steps(id, r)) add_first(first_visible(id, r, *floor), r.values.end());
            for (const auto& [_, r] : resources) add_first(r.versions.lower_bound(*floor), r.versions.end());
        }
        cursor.first = first.value_or(cursor.latest);
        if (!first && !cursor_scope.required.empty()) {
            cursor.live = true;
            cursor.playing = false;
            play = 0;
        }
        if (cursor.live) {
            cursor.step = cursor.latest;
        } else if (cursor.step < cursor.first) {
            cursor.step = cursor.first;
        }
    }

    // The kept step nearest `step`, the older one on a tie. below < step <
    // *hi, so each distance is positive and fits an unsigned 64-bit value,
    // which the unsigned subtraction gives exactly for any two stamps.
    std::int64_t nearest(std::int64_t step) const {
        const std::vector<std::int64_t> all = steps_locked();
        if (all.empty()) return step;
        const auto hi = std::lower_bound(all.begin(), all.end(), step);
        if (hi == all.end()) return all.back();
        if (*hi == step || hi == all.begin()) return *hi;
        const std::int64_t below = *(hi - 1);
        const std::uint64_t down = static_cast<std::uint64_t>(step) - static_cast<std::uint64_t>(below);
        const std::uint64_t up = static_cast<std::uint64_t>(*hi) - static_cast<std::uint64_t>(step);
        return down <= up ? below : *hi;
    }

    // Clears the kept steps of every source and makes the cursor live, for a
    // new attachment or a new epoch.
    void reset() {
        for (auto& [id, r] : rings) {
            r.values.clear();
            r.bytes = 0;
        }
        for (auto& [key, r] : resources) {
            r.versions.clear();
            r.bytes = 0;
            r.stride = 0;
            r.provisional = false;
        }
        resource_bytes = 0;
        newest.clear();
        saved_instruments.clear();
        cursor.step = cursor.first = cursor.latest = 0;
        cursor.live = true;
        cursor.playing = false;
        play = 0;
    }

    // A new epoch at `step`: every source forgets its kept steps after
    // `step`, which belong to the run before the restart, and keeps the
    // steps up to it, which a fork shares with the run it came from. Each
    // view's newest step drops to `step`, so that the other views of the new
    // run continue in this epoch; a cursor held after `step` goes live.
    void new_epoch(std::int64_t step) {
        for (auto& [id, r] : rings)
            for (auto it = r.values.upper_bound(step); it != r.values.end();) {
                r.bytes -= it->second.nbytes();
                it = r.values.erase(it);
            }
        for (auto& [key, r] : resources) {
            // A provisional newest version after `step` goes with the others.
            if (r.provisional && !r.versions.empty() && r.versions.rbegin()->first > step) r.provisional = false;
            for (auto it = r.versions.upper_bound(step); it != r.versions.end();) {
                auto next = std::next(it);
                drop_version(r, it);
                it = next;
            }
        }
        for (auto& [id, n] : newest) n = std::min(n, step);
        for (auto& [instrument, saved] : saved_instruments)
            for (auto& [id, ring] : saved)
                for (auto it = ring.values.upper_bound(step); it != ring.values.end();) {
                    ring.bytes -= it->second.nbytes();
                    it = ring.values.erase(it);
                }
        if (!cursor.live && cursor.step > step) {
            cursor.live = true;
            cursor.playing = false;
            play = 0;
        }
        cursor.latest = step;
    }
};

StepHistory::StepHistory(std::uint64_t budget_bytes) : impl_(std::make_unique<Impl>()) {
    impl_->budget_bytes = budget_bytes > 0 ? budget_bytes : kHistoryBudgetFloorBytes;
    std::lock_guard<std::mutex> lock(registry_mutex());
    registry()[this] = impl_->ids;
}

StepHistory::~StepHistory() {
    std::lock_guard<std::mutex> lock(registry_mutex());
    registry().erase(this);
}

std::uint64_t StepHistory::budget_bytes() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->budget_bytes;
}

bool StepHistory::set_replay_archive_bytes(std::uint64_t bytes) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (bytes == impl_->replay_archive_bytes) return true;
    if (bytes > impl_->budget_bytes || impl_->resource_bytes > impl_->budget_bytes - bytes) return false;
    impl_->replay_archive_bytes = bytes;
    impl_->apply_budget();
    impl_->fit_inactive();
    impl_->bounds();
    return true;
}

void StepHistory::shrink_for_pressure() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->under_pressure = true;
    impl_->refresh_cursor_scope();
    impl_->inactive.clear();
    impl_->saved_instruments.clear();
    const bool held = !impl_->cursor.live;
    const std::int64_t held_step = impl_->cursor.step;

    for (auto& [id, r] : impl_->rings) {
        if (r.values.size() <= 1) continue;
        const std::int64_t latest_step = r.values.rbegin()->first;
        std::optional<std::int64_t> keep_cursor;
        if (held) {
            auto v = r.values.upper_bound(held_step);
            if (v != r.values.begin()) keep_cursor = std::prev(v)->first;
        }
        for (auto it = r.values.begin(); it != r.values.end();) {
            const bool keep = (it->first == latest_step) || (keep_cursor && it->first == *keep_cursor);
            if (keep) {
                ++it;
            } else {
                r.bytes -= it->second.nbytes();
                it = r.values.erase(it);
            }
        }
    }

    for (auto& [key, r] : impl_->resources) {
        if (r.versions.size() <= 1) continue;
        const std::int64_t latest_step = r.versions.rbegin()->first;
        std::optional<std::int64_t> keep_cursor;
        if (held) {
            auto v = r.versions.upper_bound(held_step);
            if (v != r.versions.begin()) keep_cursor = std::prev(v)->first;
        }
        for (auto it = r.versions.begin(); it != r.versions.end();) {
            const bool keep = (it->first == latest_step) || (keep_cursor && it->first == *keep_cursor);
            if (keep) {
                ++it;
            } else {
                auto next = std::next(it);
                impl_->drop_version(r, it);
                it = next;
            }
        }
        if (r.versions.size() <= 1) r.provisional = false;
    }

    impl_->bounds();
}

void StepHistory::resume_after_pressure() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->under_pressure = false;
}

bool StepHistory::refills_suspended() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->under_pressure;
}

void StepHistory::configure(const blueprint::Blueprint& blueprint, const std::string& instrument_id,
                            const ValueStore* values) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->blueprint = blueprint;
    impl_->instrument_depths = requested_depths(blueprint);
    impl_->evaluation_sources.clear();
    const bool switching = instrument_id != impl_->instrument_id;
    if (switching) {
        if (!impl_->instrument_id.empty()) {
            // An evaluation answers the instrument that asked for it, so its raw ring mixes the replies
            // of every instrument at the same steps: only the instrument's own ring keeps its replies.
            // Every other ring rebuilds from its raw ring, which keeps the project's depth (rule G3).
            std::map<std::string, Impl::Ring> saved;
            for (auto& [id, ring] : impl_->rings)
                if (!ring.raw_view && ring.bytes > 0 && caliper::is_on_demand_catalog(ring.plan.catalog))
                    saved.emplace(id, std::move(ring));
            if (!saved.empty()) {
                const auto old = std::find_if(impl_->saved_instruments.begin(), impl_->saved_instruments.end(),
                                              [&](const auto& item) { return item.first == impl_->instrument_id; });
                if (old != impl_->saved_instruments.end()) impl_->saved_instruments.erase(old);
                impl_->saved_instruments.emplace_back(impl_->instrument_id, std::move(saved));
            }
        }
        impl_->instrument_id = instrument_id;
    }
    std::map<std::string, Impl::Ring> restored;
    if (switching && !instrument_id.empty()) {
        const auto saved = std::find_if(impl_->saved_instruments.begin(), impl_->saved_instruments.end(),
                                        [&](const auto& item) { return item.first == instrument_id; });
        if (saved != impl_->saved_instruments.end()) {
            restored = std::move(saved->second);
            impl_->saved_instruments.erase(saved);
        }
    }
    std::map<std::string, Impl::Ring> next;
    for (const auto& [id, ring] : impl_->rings)
        if (ring.raw_view) next[id] = ring;
    for (const blueprint::Source& source : blueprint.sources) {
        std::optional<RingPlan> plan = plan_of(blueprint, source);
        if (!plan) continue;
        // Each logical source reads its role from the one complete raw record.
        if (!plan->evaluation_role.empty()) {
            impl_->evaluation_sources.emplace(source.id, std::move(*plan));
            continue;
        }
        Impl::Ring ring;
        const auto old = impl_->rings.find(source.id);
        const auto saved = restored.find(source.id);
        const auto raw = next.find(plan->catalog);
        const bool evaluation = caliper::is_on_demand_catalog(plan->catalog);
        const bool series = raw != next.end() && raw->second.series;
        // An implicit series reads the raw ring. A declared series rebuilds from it
        // when the previous source did not keep its own samples.
        const auto matches = [&](const Impl::Ring& existing) {
            return existing.plan.catalog == plan->catalog && existing.plan.prefix == plan->prefix &&
                   (!series || evaluation || existing.plan.declared == plan->declared);
        };
        if (old != impl_->rings.end() && matches(old->second)) {
            ring = std::move(old->second);   // the same chain keeps its steps
        } else if (saved != restored.end() && matches(saved->second)) {
            ring = std::move(saved->second);
        } else {
            ring.steps = prefix_steps(plan->prefix);
            if (!evaluation && raw != next.end() && (!series || plan->declared)) {
                for (const auto& [step, value] : raw->second.values) {
                    TensorData kept = value;
                    if (!ring.steps.empty()) {
                        TensorResult transformed = apply_transforms(value, ring.steps);
                        if (transformed.error) continue;
                        kept = std::move(transformed.tensor);
                    }
                    ring.shape = kept.shape();
                    ring.dtype = kept.dtype();
                    ring.step_bytes = kept.nbytes();
                    ring.bytes += kept.nbytes();
                    ring.values[step] = std::move(kept);
                }
            }
        }
        ring.plan = std::move(*plan);
        next[source.id] = std::move(ring);
    }
    impl_->rings = std::move(next);
    // Each raw ring keeps what the project and the open blueprint ask now (rule G3), also the rings
    // of a run that becomes active again, which select_run() configures.
    for (auto& [id, ring] : impl_->rings)
        if (ring.raw_view) ring.plan.requested = impl_->raw_request(ring.plan.catalog);
    // The open blueprint's instances of pieces, and the resource rings that still
    // belong to them: a removed program or another pinned piece drops a ring.
    impl_->pins = impl_->retained_pins;
    for (const blueprint::Program& program : blueprint.programs)
        if (program.piece) impl_->pins[program.id] = program.piece->hash;
    for (auto it = impl_->resources.begin(); it != impl_->resources.end();) {
        const auto pin = impl_->pins.find(it->second.program);
        auto next = std::next(it);
        if (pin == impl_->pins.end() || pin->second != it->second.pin) impl_->drop_ring(it);
        it = next;
    }
    impl_->apply_budget();
    // The transport's speed applies when the blueprint opens or the option changes.
    std::optional<double> speed;
    for (const blueprint::Control& c : blueprint.controls)
        if (c.kind == blueprint::ControlKind::transport) speed = c.options.speed.value_or(10.0);
    // Steps a second, 0.1 to 1,000 (design/instrument-interface.md, the transport's `speed`); not the
    // playback factor of a wire CURSOR, which is 1/16 to 64.
    if (speed && speed != impl_->blueprint_speed) impl_->cursor.speed = std::clamp(*speed, 0.1, 1000.0);
    impl_->blueprint_speed = speed;
    impl_->cursor_values = values;
    impl_->cursor_scope = cursor_sources(blueprint, values);
    // A blueprint whose sources and resources keep nothing any more starts live.
    bool any = false;
    for (const auto& [id, r] : impl_->rings) any = any || !r.values.empty();
    for (const auto& [key, r] : impl_->resources) any = any || !r.versions.empty();
    if (!any) {
        impl_->cursor.live = true;
        impl_->cursor.playing = false;
    }
    impl_->bounds();
    impl_->publish_ids();
    impl_->fit_inactive();
}

void StepHistory::select_run(const std::string& run) {
    blueprint::Blueprint blueprint;
    std::string instrument_id;
    const ValueStore* values;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (run == impl_->run) return;
        auto previous = std::make_unique<Impl>();
        impl_->swap_run(*previous);
        for (auto it = impl_->inactive.begin(); it != impl_->inactive.end(); ++it) {
            if (it->first != run) continue;
            impl_->swap_run(*it->second);
            impl_->inactive.erase(it);
            break;
        }
        if (!impl_->run.empty()) impl_->inactive.emplace_back(impl_->run, std::move(previous));
        impl_->run = run;
        impl_->fit_inactive();
        blueprint = impl_->blueprint;
        instrument_id = impl_->instrument_id;
        values = impl_->cursor_values;
    }
    configure(blueprint, instrument_id, values);
}

std::string StepHistory::run() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->run;
}

std::uint64_t StepHistory::retained_bytes() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto total = impl_->replay_archive_bytes + impl_->bytes() + impl_->saved_instrument_bytes();
    for (const auto& [_, saved] : impl_->inactive) total += saved->bytes();
    return total;
}

std::map<std::string, StepHistory::RetainedView> StepHistory::latest_views() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::map<std::string, RetainedView> out;
    for (const auto& [id, ring] : impl_->rings) {
        if (!ring.raw_view || ring.values.empty()) continue;
        if (ring.series && ring.replayable) {
            const std::size_t n = ring.values.size();
            TensorResult packed = TensorData::allocate(DType::f32, {static_cast<std::int64_t>(n)});
            if (packed.error) continue;
            float* dst = reinterpret_cast<float*>(packed.tensor.mutable_data());
            std::vector<std::int64_t> steps;
            steps.reserve(n);
            std::size_t i = 0;
            for (const auto& [step, val] : ring.values) {
                dst[i++] = val.valid() && val.numel() > 0 ? static_cast<float>(val.element(val.numel() - 1)) : 0.0f;
                steps.push_back(step);
            }
            out.emplace(id, RetainedView{ring.values.rbegin()->first, std::move(packed.tensor), ring.kind, ring.dims,
                                         std::move(steps)});
        } else {
            out.emplace(id,
                        RetainedView{ring.values.rbegin()->first, ring.values.rbegin()->second, ring.kind, ring.dims, {}});
        }
    }
    return out;
}

std::size_t StepHistory::series_refill_steps(const std::string& catalog_id, std::size_t available_steps,
                                             std::int64_t last_step, bool open_instrument_only) const {
    if (available_steps == 0) return 0;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->under_pressure) return 0;
    if (open_instrument_only && !impl_->instrument_depths.count(catalog_id)) return 0;
    const auto seen = impl_->newest.find(catalog_id);
    if (seen != impl_->newest.end() && last_step > seen->second) return 0;
    const auto raw = impl_->rings.find(catalog_id);
    const bool raw_has_values = raw != impl_->rings.end() && !raw->second.values.empty();
    bool any_target = false;
    std::size_t max_needed = 0;
    for (const auto& [id, r] : impl_->rings) {
        if (r.plan.catalog != catalog_id || !r.plan.declared) continue;
        any_target = true;
        if (r.depth <= 0) continue;
        if (!r.raw_view && !r.steps.empty() && raw_has_values && r.values.empty()) continue;
        const std::size_t want = std::min<std::size_t>(available_steps, static_cast<std::size_t>(r.depth));
        if (r.values.size() < want || (!r.values.empty() && r.values.rbegin()->first < last_step))
            max_needed = std::max(max_needed, want);
    }
    if (any_target) return max_needed;
    if (catalog_id.rfind("live:", 0) != 0 || impl_->ring_budget() < sizeof(float)) return 0;
    const auto raw_count = std::count_if(impl_->rings.begin(), impl_->rings.end(),
                                         [](const auto& entry) { return entry.second.raw_view; });
    if (raw_count >= 256) return 0;
    const std::int64_t budget_cap = static_cast<std::int64_t>(impl_->ring_budget() / sizeof(float));
    const std::int64_t want = std::min<std::int64_t>(impl_->raw_request(catalog_id), budget_cap);
    return want > 0 ? std::min<std::size_t>(available_steps, static_cast<std::size_t>(want)) : 0;
}

void StepHistory::clear_active() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->reset();
}

void StepHistory::clear_view(const std::string& catalog_id) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->newest.erase(catalog_id);
    const auto clear_view_rings = [&](auto& rings) {
        for (auto& [id, ring] : rings) {
            if (ring.plan.catalog != catalog_id) continue;
            ring.values.clear();
            ring.bytes = 0;
        }
    };
    clear_view_rings(impl_->rings);
    for (auto& [instrument, saved] : impl_->saved_instruments)
        clear_view_rings(saved);
    impl_->apply_budget();
    impl_->bounds();
}

void StepHistory::clear() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->reset();
    impl_->inactive.clear();
    for (auto it = impl_->rings.begin(); it != impl_->rings.end();)
        if (it->second.raw_view) it = impl_->rings.erase(it);
        else ++it;
    impl_->publish_ids();
}

void StepHistory::retain_programs(const std::vector<blueprint::Program>& programs) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->retained_pins.clear();
    for (const auto& program : programs)
        if (program.piece) {
            impl_->retained_pins[program.id] = program.piece->hash;
            impl_->pins[program.id] = program.piece->hash;
        }
}

void StepHistory::retain_depths(std::map<std::string, std::int64_t> depths) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (depths == impl_->project_depths) return;
    impl_->project_depths = std::move(depths);
    for (auto& [id, ring] : impl_->rings)
        if (ring.raw_view) ring.plan.requested = impl_->raw_request(ring.plan.catalog);
    impl_->apply_budget();
    impl_->bounds();
}

void StepHistory::append(const std::string& catalog_id, std::int64_t step, const TensorData& value) {
    append_to(catalog_id, step, value, false);
}

void StepHistory::append_series(const std::string& catalog_id, std::int64_t step, double value) {
    TensorResult one = TensorData::allocate(DType::f32, {});
    if (one.error) return;
    *reinterpret_cast<float*>(one.tensor.mutable_data()) = static_cast<float>(value);
    append_to(catalog_id, step, one.tensor, true);
}

void StepHistory::append_view(const std::string& catalog_id, std::int64_t step,
                              const TensorData& value, bool series, std::uint32_t kind, std::vector<std::string> dims) {
    if (is_owned_evaluation_catalog(catalog_id)) {
        const auto measured = evaluation_frame_step(value);
        if (!measured || *measured < 0 || series) return;
        step = *measured;
    }
    if (!series) return append_to(catalog_id, step, value, false, true, kind, std::move(dims));
    if (value.numel() == 0) return;
    TensorResult one = TensorData::allocate(DType::f32, {});
    if (one.error) return;
    *reinterpret_cast<float*>(one.tensor.mutable_data()) = static_cast<float>(value.element(value.numel() - 1));
    append_to(catalog_id, step, one.tensor, true, true, kind, {});
}

void StepHistory::append_view(const std::string& catalog_id, const std::vector<std::int64_t>& steps,
                              const TensorData& value, std::size_t offset, std::uint32_t kind,
                              const SeriesCorrections& corrections,
                              std::optional<std::size_t> backfill_from, bool replay,
                              std::optional<std::int64_t> replay_fork) {
    if (!value.valid()) return;
    const std::size_t count = std::min<std::size_t>(steps.size(), static_cast<std::size_t>(value.numel()));
    offset = std::min(offset, count);
    const std::size_t backfill = std::min(backfill_from.value_or(offset), offset);
    constexpr std::int64_t absent = std::numeric_limits<std::int64_t>::min();
    std::vector<std::pair<std::int64_t, TensorData>> entries;
    entries.reserve(corrections.values.size() + count - backfill);
    const auto add = [&](std::int64_t step, float sample) {
        TensorResult one = TensorData::allocate(DType::f32, {});
        if (one.error) return false;
        *reinterpret_cast<float*>(one.tensor.mutable_data()) = sample;
        entries.emplace_back(step, std::move(one.tensor));
        return true;
    };
    for (const auto& [step, sample] : corrections.values)
        if (!sample) entries.emplace_back(step, TensorData{});
        else if (!add(step, *sample)) return;
    const std::size_t first_backfill = entries.size();
    for (std::size_t i = backfill; i < offset; ++i)
        if (steps[i] != absent && !add(steps[i], static_cast<float>(value.element(i)))) return;
    const std::size_t first_new = entries.size();
    for (std::size_t i = offset; i < count; ++i)
        if (steps[i] != absent && !add(steps[i], static_cast<float>(value.element(i)))) return;
    if (entries.empty()) return;

    std::lock_guard<std::mutex> lock(impl_->mutex);
    bool resized = false;
    if (catalog_id.rfind("live:", 0) == 0) {
        auto raw = impl_->rings.find(catalog_id);
        const auto raw_count = std::count_if(impl_->rings.begin(), impl_->rings.end(),
                                             [](const auto& entry) { return entry.second.raw_view; });
        if (raw == impl_->rings.end() && raw_count < 256) {
            Impl::Ring ring;
            ring.raw_view = true;
            ring.series = true;
            ring.plan.catalog = catalog_id;
            ring.plan.declared = true;
            ring.plan.requested = impl_->raw_request(catalog_id);
            ring.depth = ring.plan.requested;
            raw = impl_->rings.emplace(catalog_id, std::move(ring)).first;
        }
        if (raw != impl_->rings.end()) {
            raw->second.series = true;
            raw->second.replayable = true;
            raw->second.kind = kind;
            raw->second.dims.clear();
            const std::int64_t want = impl_->raw_request(catalog_id);
            if (want > raw->second.plan.requested) {
                raw->second.plan.requested = want;
                resized = true;
            }
        }
    }
    std::vector<Impl::Ring*> targets;
    for (auto& [id, r] : impl_->rings)
        if (r.plan.catalog == catalog_id && r.plan.declared) targets.push_back(&r);
    if (targets.empty()) return;

    if (replay && replay_fork && first_backfill < first_new) {
        const auto seen = impl_->newest.find(catalog_id);
        bool stale_branch = seen != impl_->newest.end() && seen->second > entries[first_new - 1].first;
        const auto raw = impl_->rings.find(catalog_id);
        if (!stale_branch && raw != impl_->rings.end()) {
            for (std::size_t i = first_backfill; i < first_new; ++i) {
                const auto& [step, sample] = entries[i];
                if (step < *replay_fork) continue;
                const auto prev = raw->second.values.find(step);
                if (prev == raw->second.values.end()) continue;
                if (prev->second.nbytes() != sample.nbytes() || prev->second.dtype() != sample.dtype() ||
                    std::memcmp(prev->second.data(), sample.data(), sizeof(float)) != 0) {
                    stale_branch = true;
                    break;
                }
            }
        }
        if (stale_branch) impl_->new_epoch(*replay_fork);
    }

    // Moving the last existing stamp can change the boundary for a new tail.
    // A different marker means another source already moved the run to a new epoch.
    if (const auto old = impl_->newest.find(catalog_id);
        old != impl_->newest.end() && corrections.previous_last == old->second) {
        if (corrections.last) old->second = *corrections.last;
        else impl_->newest.erase(old);
    }

    const bool had_newest_before_backfill = impl_->newest.count(catalog_id) != 0;
    std::optional<std::int64_t> max_backfilled;
    const auto seed_newest = [&] {
        if (!max_backfilled || (had_newest_before_backfill && !replay)) return;
        const auto seen = impl_->newest.find(catalog_id);
        if (seen == impl_->newest.end() || seen->second < *max_backfilled)
            impl_->newest[catalog_id] = *max_backfilled;
    };
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& [step, scalar] = entries[i];
        if (i >= first_backfill && i < first_new) {
            const auto seen = impl_->newest.find(catalog_id);
            if (!replay && had_newest_before_backfill && seen != impl_->newest.end() && step > seen->second) continue;
            max_backfilled = max_backfilled ? std::max(*max_backfilled, step) : step;
            if (impl_->under_pressure) continue;
        } else if (i >= first_new) {
            if (i == first_new) seed_newest();
            const auto seen = impl_->newest.find(catalog_id);
            if (seen != impl_->newest.end() && step < seen->second) impl_->new_epoch(step);
            impl_->newest[catalog_id] = step;
        }
        for (Impl::Ring* rp : targets) {
            if (!scalar.valid()) {
                const auto old = rp->values.find(step);
                if (old != rp->values.end()) {
                    rp->bytes -= old->second.nbytes();
                    rp->values.erase(old);
                }
                continue;
            }
            TensorData kept = scalar;
            if (!rp->steps.empty()) {
                TensorResult t = apply_transforms(scalar, rp->steps);
                if (t.error) continue;
                kept = std::move(t.tensor);
            }
            rp->shape = kept.shape();
            rp->dtype = kept.dtype();
            if (kept.nbytes() > rp->step_bytes) {
                rp->step_bytes = kept.nbytes();
                resized = true;
            }
            const auto old = rp->values.find(step);
            if (old != rp->values.end()) rp->bytes -= old->second.nbytes();
            rp->bytes += kept.nbytes();
            rp->values[step] = std::move(kept);
            if (!resized) impl_->trim(*rp);
        }
        if (resized) {
            impl_->apply_budget();
            resized = false;
        }
        impl_->cursor.latest = std::max(impl_->cursor.latest, step);
    }
    if (first_new == entries.size()) seed_newest();
    impl_->fit_inactive();
    impl_->bounds();
}

bool StepHistory::refill_view(const std::string& catalog_id, const std::map<std::int64_t, TensorData>& frames,
                              std::uint32_t kind, const std::vector<std::string>& dims) {
    if (frames.empty()) return false;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->under_pressure) return false;
    if (std::none_of(frames.begin(), frames.end(), [](const auto& entry) { return entry.second.valid(); }))
        return false;

    bool changed = false;
    bool resized = false;
    if (catalog_id.rfind("live:", 0) == 0) {
        auto raw = impl_->rings.find(catalog_id);
        const auto count = std::count_if(impl_->rings.begin(), impl_->rings.end(),
                                         [](const auto& entry) { return entry.second.raw_view; });
        if (raw == impl_->rings.end() && count < 256) {
            Impl::Ring ring;
            ring.raw_view = true;
            ring.plan.catalog = catalog_id;
            ring.plan.declared = true;
            ring.plan.requested = impl_->raw_request(catalog_id);
            ring.depth = ring.plan.requested;
            raw = impl_->rings.emplace(catalog_id, std::move(ring)).first;
        }
        if (raw != impl_->rings.end() && raw->second.raw_view) {
            auto& ring = raw->second;
            changed = !ring.values.empty() && (ring.series || ring.kind != kind || ring.dims != dims);
            ring.series = false;
            ring.replayable = true;
            ring.kind = kind;
            ring.dims = dims;
            const auto want = impl_->raw_request(catalog_id);
            if (want > ring.plan.requested) {
                ring.plan.requested = want;
                resized = true;
            }
        }
    }
    bool wanted = false;
    for (const auto& [id, ring] : impl_->rings)
        wanted = wanted || ring.plan.catalog == catalog_id;
    if (!wanted) return changed;

    if (resized) {
        impl_->apply_budget();
        resized = false;
    }
    // Visit newest first, so full rings can skip frames outside their depth.
    // Trim as we go to bound memory.
    for (auto frame = frames.rbegin(); frame != frames.rend(); ++frame) {
        const auto& [step, value] = *frame;
        if (!value.valid()) continue;
        auto seen = impl_->newest.find(catalog_id);
        if (seen == impl_->newest.end() || step > seen->second) impl_->newest[catalog_id] = step;
        for (auto& [id, ring] : impl_->rings) {
            if (ring.plan.catalog != catalog_id) continue;
            const auto old = ring.values.find(step);
            if (old == ring.values.end() && (ring.depth <= 0 ||
                (static_cast<std::int64_t>(ring.values.size()) >= ring.depth &&
                 !ring.values.empty() && step < ring.values.begin()->first))) continue;
            TensorData kept = value;
            if (!ring.steps.empty()) {
                TensorResult transformed = apply_transforms(value, ring.steps);
                if (transformed.error) continue;
                kept = std::move(transformed.tensor);
            }
            if (old != ring.values.end() && old->second.dtype() == kept.dtype() &&
                old->second.shape() == kept.shape() && old->second.nbytes() == kept.nbytes() &&
                (kept.nbytes() == 0 || old->second.data() == kept.data() ||
                 std::memcmp(old->second.data(), kept.data(), kept.nbytes()) == 0)) continue;
            if (kept.nbytes() > ring.step_bytes) {
                ring.step_bytes = kept.nbytes();
                resized = true;
            }
            if (old != ring.values.end()) ring.bytes -= old->second.nbytes();
            ring.bytes += kept.nbytes();
            ring.values[step] = std::move(kept);
            impl_->trim(ring);
            changed = true;
        }
        if (resized) {
            impl_->apply_budget();
            resized = false;
        }
        impl_->cursor.latest = std::max(impl_->cursor.latest, step);
    }
    for (auto& [id, ring] : impl_->rings) {
        if (ring.plan.catalog != catalog_id || ring.values.empty()) continue;
        ring.shape = ring.values.rbegin()->second.shape();
        ring.dtype = ring.values.rbegin()->second.dtype();
    }
    impl_->fit_inactive();
    impl_->bounds();
    return changed;
}

void StepHistory::append_to(const std::string& catalog_id, std::int64_t step, const TensorData& value,
                            bool declared_only, bool retain_view, std::uint32_t kind, std::vector<std::string> dims) {
    if (!value.valid()) return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    bool resized = false;
    if (retain_view && catalog_id.rfind("live:", 0) == 0) {
        auto raw = impl_->rings.find(catalog_id);
        // Wire protocol limit: CALIPER_NET_MAX_VIEWS is 256 per session.
        const auto raw_count = std::count_if(impl_->rings.begin(), impl_->rings.end(),
                                             [](const auto& entry) { return entry.second.raw_view; });
        // An evaluation view keeps only its newest reply: no ring seeds from
        // it, and a reader that states no history reads only the newest.
        const bool evaluation = caliper::is_on_demand_catalog(catalog_id);
        if (raw == impl_->rings.end() && raw_count < 256) {
            Impl::Ring ring;
            ring.raw_view = true;
            ring.series = declared_only;
            ring.plan.catalog = catalog_id;
            ring.plan.declared = true;
            ring.plan.requested = impl_->raw_request(catalog_id);
            ring.depth = ring.plan.requested;
            raw = impl_->rings.emplace(catalog_id, std::move(ring)).first;
        }
        if (raw != impl_->rings.end()) {
            raw->second.series = declared_only;
            raw->second.replayable = false;
            raw->second.kind = kind;
            raw->second.dims = std::move(dims);
            for (const auto& [id, ring] : impl_->rings)
                if (!evaluation && !ring.raw_view && ring.plan.catalog == catalog_id &&
                    ring.plan.requested > raw->second.plan.requested) {
                    raw->second.plan.requested = std::max(raw->second.plan.requested, ring.plan.requested);
                    resized = true;
                }
        }
    }
    bool wanted = false;
    for (const auto& [id, r] : impl_->rings)
        wanted = wanted || (r.plan.catalog == catalog_id && (!declared_only || r.plan.declared));
    if (!wanted) return;
    // A step below the newest step of the same view: the run's step counter
    // restarted within the attachment (a new run on the same link, or a fork
    // from an earlier step). A new epoch starts, so that the new values are
    // kept rather than trimmed as the oldest of a ring full of the old run.
    const auto seen = impl_->newest.find(catalog_id);
    const bool owned = is_owned_evaluation_catalog(catalog_id);
    if (seen != impl_->newest.end() && step < seen->second) {
        // A cached evaluation can be republished after its measured step.
        if (!owned) impl_->new_epoch(step);
    }
    if (!owned || seen == impl_->newest.end() || step >= seen->second) impl_->newest[catalog_id] = step;
    for (auto& [id, r] : impl_->rings) {
        if (r.plan.catalog != catalog_id || (declared_only && !r.plan.declared)) continue;
        TensorData kept = value;
        if (!r.steps.empty()) {
            TensorResult t = apply_transforms(value, r.steps);
            if (t.error) continue;   // a value this chain cannot reduce is not kept
            kept = std::move(t.tensor);
        }
        r.shape = kept.shape();
        r.dtype = kept.dtype();
        if (kept.nbytes() > r.step_bytes) {
            r.step_bytes = kept.nbytes();
            resized = true;
        }
        const auto old = r.values.find(step);
        if (old != r.values.end()) r.bytes -= old->second.nbytes();
        r.bytes += kept.nbytes();
        r.values[step] = std::move(kept);
        impl_->trim(r);
    }
    if (resized) impl_->apply_budget();
    impl_->fit_inactive();
    impl_->cursor.latest = std::max(impl_->cursor.latest, step);
    impl_->bounds();
}

void StepHistory::append_resource(const std::string& program, const std::string& resource, std::uint32_t keep,
                                  std::vector<ResourceField> fields, ResourceVersion version) {
    if (!version.bytes) return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto pin = impl_->pins.find(program);
    if (pin == impl_->pins.end()) return;   // not an instance of a piece in the open blueprint
    const std::string key = program + "/" + resource;
    auto it = impl_->resources.find(key);
    if (it != impl_->resources.end() && it->second.pin != pin->second) {
        impl_->drop_ring(it);
        it = impl_->resources.end();
    }
    if (it == impl_->resources.end()) {
        // A resource name that no piece could publish this many of is not kept.
        std::size_t of_program = 0;
        for (const auto& [k, ring] : impl_->resources) of_program += ring.program == program ? 1 : 0;
        if (of_program >= kResourceRingsPerProgram || impl_->resources.size() >= kResourceRingsMax) return;
        Impl::ResourceRing ring;
        ring.program = program;
        ring.pin = pin->second;
        it = impl_->resources.emplace(key, std::move(ring)).first;
    }
    Impl::ResourceRing& r = it->second;
    r.keep = keep == 0 ? kResourceKeepDefault : std::min(keep, kResourceKeepMax);
    r.fields = std::move(fields);
    // A step below the newest of the same resource: a new epoch, as for a view.
    const std::string seen_key = "resource:" + key;
    const std::int64_t step = version.step;
    const auto seen = impl_->newest.find(seen_key);
    if (seen != impl_->newest.end() && step < seen->second) impl_->new_epoch(step);
    impl_->newest[seen_key] = step;
    version.serial = ++impl_->resource_serial;
    impl_->keep_version(r, std::move(version));
    std::uint64_t source_bytes = 0;
    for (const auto& [id, ring] : impl_->rings) source_bytes += ring.bytes;
    if (source_bytes + impl_->resource_bytes > impl_->ring_budget()) impl_->apply_budget();
    impl_->fit_inactive();
    impl_->cursor.latest = std::max(impl_->cursor.latest, step);
    impl_->bounds();
}

std::optional<ResourceVersion> StepHistory::resource_at(const std::string& key, std::int64_t step) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto it = impl_->resources.find(key);
    if (it == impl_->resources.end()) return std::nullopt;
    const auto& versions = it->second.versions;
    auto v = versions.upper_bound(step);
    if (v == versions.begin()) return std::nullopt;
    return std::prev(v)->second;
}

std::vector<ResourceVersion> StepHistory::resource_versions(const std::string& key) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<ResourceVersion> out;
    const auto it = impl_->resources.find(key);
    if (it != impl_->resources.end())
        for (const auto& [step, version] : it->second.versions) out.push_back(version);
    return out;
}

std::vector<KeptResource> StepHistory::kept_resources() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<KeptResource> out;
    for (const auto& [key, r] : impl_->resources) {
        KeptResource k;
        k.key = key;
        if (!r.versions.empty()) {
            k.first = r.versions.begin()->first;
            k.last = r.versions.rbegin()->first;
        }
        k.versions = (std::int64_t)r.versions.size();
        k.keep = r.keep;
        k.stride = r.stride;
        k.bytes = r.bytes;
        k.fields = r.fields;
        out.push_back(std::move(k));
    }
    return out;
}

namespace {

TensorData project_evaluation(const TensorData& frame, const RingPlan& plan) {
    auto selected = read_evaluation_tensor(frame, plan.evaluation_role);
    if (!selected.tensor.valid() || plan.prefix.empty()) return std::move(selected.tensor);
    TensorResult result = apply_transforms(selected.tensor, prefix_steps(plan.prefix));
    return std::move(result.tensor);
}

}  // namespace

std::optional<std::pair<std::int64_t, TensorData>> StepHistory::at(const std::string& source,
                                                                    std::int64_t step) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto projection = impl_->evaluation_sources.find(source);
    const bool scoped = projection != impl_->evaluation_sources.end();
    const auto it = impl_->rings.find(scoped ? projection->second.catalog : source);
    if (it == impl_->rings.end() || it->second.values.empty()) return std::nullopt;
    const auto& values = it->second.values;
    const auto first = scoped ? Impl::first_of(it->second, projection->second.requested) : values.begin();
    auto v = values.upper_bound(step);
    if (v == values.begin() || v == first) return std::nullopt;
    --v;
    if (v->first < first->first) return std::nullopt;
    if (!scoped) return std::make_pair(v->first, v->second);
    TensorData tensor = project_evaluation(v->second, projection->second);
    if (!tensor.valid()) return std::nullopt;
    return std::make_pair(v->first, std::move(tensor));
}

std::vector<std::pair<std::int64_t, TensorData>> StepHistory::window(const std::string& source, std::int64_t lo,
                                                                     std::int64_t hi) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<std::pair<std::int64_t, TensorData>> out;
    const auto projection = impl_->evaluation_sources.find(source);
    const bool scoped = projection != impl_->evaluation_sources.end();
    const auto it = impl_->rings.find(scoped ? projection->second.catalog : source);
    if (it == impl_->rings.end() || it->second.values.empty() || lo > hi) return out;
    // A replayable chart waits for its window while individual snapshots can
    // still answer at() with the latest or held step.
    if (impl_->under_pressure) {
        const auto raw = impl_->rings.find(it->second.plan.catalog);
        if (raw != impl_->rings.end() && raw->second.replayable) return out;
    }
    const auto& values = it->second.values;
    const auto first = scoped ? Impl::first_of(it->second, projection->second.requested) : values.begin();
    auto v = values.upper_bound(hi);
    while (v != values.begin() && v != first) {
        --v;
        if (v->first < lo || v->first < first->first) break;
        TensorData tensor = scoped ? project_evaluation(v->second, projection->second) : v->second;
        if (!tensor.valid() || (!out.empty() && (tensor.shape() != out.front().second.shape() ||
                                                tensor.dtype() != out.front().second.dtype()))) break;
        out.emplace_back(v->first, std::move(tensor));
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::optional<RetainedEvaluation> StepHistory::evaluation_at(const std::string& catalog, std::int64_t step) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto it = impl_->rings.find(catalog);
    if (it == impl_->rings.end()) return std::nullopt;
    const auto& values = it->second.values;
    const auto next = values.upper_bound(step);
    if (next == values.begin()) return std::nullopt;
    const auto kept = std::prev(next);
    return RetainedEvaluation{kept->first, static_cast<std::size_t>(std::distance(kept, values.end())), kept->second};
}

std::vector<KeptSource> StepHistory::kept() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<KeptSource> out;
    for (const auto& [id, r] : impl_->rings) {
        if (r.raw_view) continue;
        KeptSource k;
        k.id = id;
        if (!r.values.empty()) {
            k.first = r.values.begin()->first;
            k.last = r.values.rbegin()->first;
        }
        k.steps = (std::int64_t)r.values.size();
        k.requested = r.plan.requested;
        k.bytes = r.bytes;
        k.note = r.note;
        out.push_back(std::move(k));
    }
    for (const auto& [id, plan] : impl_->evaluation_sources) {
        KeptSource k;
        k.id = id;
        k.requested = plan.requested;
        const auto raw = impl_->rings.find(plan.catalog);
        if (raw != impl_->rings.end() && !raw->second.values.empty()) {
            const auto& ring = raw->second;
            const auto first = Impl::first_of(ring, plan.requested);
            k.first = first->first;
            k.last = ring.values.rbegin()->first;
            k.steps = std::min<std::int64_t>(ring.values.size(), plan.requested);
            // The packed ring owns the allocation. Each role shares its storage.
            if (ring.depth < plan.requested)
                k.note = budget_note(id, ring.depth, plan.requested, ring.step_bytes, impl_->budget_bytes);
        }
        out.push_back(std::move(k));
    }
    return out;
}

std::vector<std::int64_t> StepHistory::kept_steps() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->refresh_cursor_scope();
    return impl_->steps_locked();
}

CursorState StepHistory::cursor() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->refresh_cursor_scope();
    return impl_->cursor;
}

CursorState StepHistory::set_cursor(const CursorState& wanted) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->refresh_cursor_scope();
    CursorState& c = impl_->cursor;
    // Steps a second, 0.1 to 1,000, as at open (design/instrument-interface.md, the transport's `speed`).
    c.speed = std::clamp(std::isfinite(wanted.speed) ? wanted.speed : c.speed, 0.1, 1000.0);
    impl_->play = 0;
    if (wanted.live) {
        c.live = true;
        c.playing = false;
        c.step = c.latest;
    } else {
        c.live = false;
        c.playing = wanted.playing;
        c.step = impl_->nearest(wanted.step);
    }
    impl_->bounds();
    return c;
}

CursorState StepHistory::step_cursor(std::int64_t count) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->refresh_cursor_scope();
    CursorState& c = impl_->cursor;
    const std::vector<std::int64_t> all = impl_->steps_locked();
    if (all.empty() || count == 0) return c;
    const std::int64_t n = (std::int64_t)all.size();
    std::int64_t target = 0;
    if (count < 0) {
        const std::int64_t lo = std::lower_bound(all.begin(), all.end(), c.step) - all.begin();
        target = lo + count;
    } else {
        const std::int64_t up = std::upper_bound(all.begin(), all.end(), c.step) - all.begin();
        target = up + count - 1;
    }
    target = std::clamp<std::int64_t>(target, 0, n - 1);
    c.live = false;
    c.playing = false;
    impl_->play = 0;
    c.step = all[(std::size_t)target];
    impl_->bounds();
    return c;
}

void StepHistory::tick(double seconds) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->refresh_cursor_scope();
    CursorState& c = impl_->cursor;
    if (!c.playing || c.live || !(seconds > 0)) return;
    impl_->play += seconds * c.speed;
    const double whole = std::floor(impl_->play);
    if (whole < 1) return;
    impl_->play -= whole;
    const double next = (double)c.step + whole;
    if (next >= (double)c.latest) {
        c.live = true;
        c.playing = false;
        impl_->play = 0;
        c.step = c.latest;
        return;
    }
    c.step = (std::int64_t)next;
}

std::unique_ptr<StepHistorySource> StepHistory::copy() const { return clone(); }

std::unique_ptr<StepHistory> StepHistory::clone() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->refresh_cursor_scope();
    auto copy = std::make_unique<StepHistory>(impl_->budget_bytes);
    const Impl& src = *impl_;
    Impl& dst = *copy->impl_;
    dst.rings = src.rings;
    dst.resources = src.resources;
    dst.pins = src.pins;
    dst.retained_pins = src.retained_pins;
    dst.project_depths = src.project_depths;
    dst.instrument_depths = src.instrument_depths;
    dst.evaluation_sources = src.evaluation_sources;
    dst.resource_bytes = src.resource_bytes;
    dst.resource_serial = src.resource_serial;
    dst.cursor = src.cursor;
    dst.cursor_scope.required = src.cursor_scope.required;
    dst.blueprint_speed = src.blueprint_speed;
    dst.play = src.play;
    dst.newest = src.newest;
    dst.instrument_id = src.instrument_id;
    dst.publish_ids();
    return copy;
}

nlohmann::json cursor_json(const CursorState& c) {
    return {{"step", c.step},       {"first", c.first},     {"latest", c.latest},
            {"live", c.live},       {"playing", c.playing}, {"speed", c.speed}};
}

}  // namespace caliper_builder
