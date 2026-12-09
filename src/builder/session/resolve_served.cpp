// resolve_served.cpp: the part of resolve.h that reads no loader store: the served sources and
// the frame that a drawn frame reads them through (DataSources), a panel with the values of its
// references, and the slot kinds' names. resolve.cpp holds the resolver over the loader store.
#include "caliper_codes.gen.h"

#include <caliper_builder/session/resolve.h>

#include <caliper_builder/catalog/catalog_entry.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/values.h>
#include <caliper_builder/blueprint/reference.h>

#include <array>
#include <mutex>

namespace caliper_builder {

using nlohmann::json;

// ---- DataSources --------------------------------------------------------------

DataSources::DataSources() = default;
DataSources::DataSources(Options options) : options_(options) {}

bool DataSources::set(CatalogKind kind, std::shared_ptr<CatalogDataSource> source) {
    std::lock_guard<std::mutex> lock(mutex_);
    switch (kind) {
        case CatalogKind::live: live_ = std::move(source); break;
        case CatalogKind::feed: feed_ = std::move(source); break;
        case CatalogKind::metric: metric_ = std::move(source); break;
        case CatalogKind::run: run_ = std::move(source); break;
        default: return false;
    }
    cache_.clear();
    uses_.clear();
    cache_bytes_ = 0;
    return true;
}

std::shared_ptr<CatalogDataSource> DataSources::get(CatalogKind kind) const {
    std::lock_guard<std::mutex> lock(mutex_);
    switch (kind) {
        case CatalogKind::live: return live_;
        case CatalogKind::feed: return feed_;
        case CatalogKind::metric: return metric_;
        case CatalogKind::run: return run_;
        default: return nullptr;
    }
}

namespace {
// The frame open on this thread, innermost; each frame links to the one open before it. No other
// thread can reach a frame.
thread_local DataSources::Frame* t_frame = nullptr;
}  // namespace

DataSources::Frame::Frame(DataSources& sources) : sources_(sources), previous_(t_frame) { t_frame = this; }

DataSources::Frame::~Frame() { t_frame = previous_; }

DataSources::Frame::Set& DataSources::Frame::set_of(CatalogKind kind, std::shared_ptr<CatalogDataSource> source) {
    auto [it, taken] = sets_.try_emplace(kind);
    if (taken) {
        // The first read of this kind in the frame takes the source's set of copies, if it has one.
        it->second.source = std::move(source);
        try {
            it->second.set = it->second.source->served_set();
        } catch (...) {
            it->second.set.reset();
        }
    }
    return it->second;
}

DataSources::Frame* DataSources::frame() const {
    for (Frame* f = t_frame; f; f = f->previous_)
        if (&f->sources_ == this) return f;
    return nullptr;
}

std::uint64_t DataSources::generation(std::string_view catalog_id) const {
    const CatalogIdParse parsed = parse_catalog_id(catalog_id);
    if (parsed.error) return 0;
    std::shared_ptr<CatalogDataSource> source = get(parsed.kind);
    if (!source) return 0;
    const std::string id(catalog_id);
    try {
        if (Frame* f = frame()) {
            if (ServedSet* set = f->set_of(parsed.kind, source).set.get()) return set->generation(id);
            if (const auto kept = f->kept_generations_.find(id); kept != f->kept_generations_.end())
                return kept->second;
        }
        return source->generation(id);
    } catch (...) {
        return 0;
    }
}

bool DataSources::frame_keeps_reads(const std::string& catalog_id) const {
    Frame* f = frame();
    if (!f) return false;
    const CatalogIdParse parsed = parse_catalog_id(catalog_id);
    std::shared_ptr<CatalogDataSource> source = parsed.error ? nullptr : get(parsed.kind);
    return source && !f->set_of(parsed.kind, std::move(source)).set;
}

ServedData DataSources::read(const std::string& catalog_id, const ServedRequest& request) {
    const CatalogIdParse parsed = parse_catalog_id(catalog_id);
    std::shared_ptr<CatalogDataSource> source = parsed.error ? nullptr : get(parsed.kind);
    if (!source) {
        ServedData out;
        out.error = Error(caliper_codes::kResolveUnavailable, "The source " + catalog_id + " is unavailable.", catalog_id);
        return out;
    }
    Frame* f = frame();
    if (!f) return source->read(catalog_id, request);
    if (ServedSet* set = f->set_of(parsed.kind, source).set.get()) return set->read(catalog_id, request);
    const Frame::Key key{catalog_id, request.max_rows, request.max_cells, request.max_bytes};
    if (const auto it = f->kept_.find(key); it != f->kept_.end()) return it->second;
    ServedData out = source->read(catalog_id, request);
    // Every later read of this id in the frame, with any bounds, carries this generation.
    if (!out.error) f->kept_generations_.try_emplace(catalog_id, out.generation);
    f->kept_.emplace(key, out);
    return out;
}

std::optional<RetainedEvaluation> DataSources::read_evaluation(const StepHistorySource& history,
                                                              const std::string& catalog, std::int64_t step) {
    Frame* f = frame();
    if (!f) return history.evaluation_at(catalog, step);
    // Same-step publications can arrive as a held frame draws. Keep the first
    // selected record for every role and panel in this frame.
    const auto [it, inserted] = f->evaluations_.try_emplace(std::make_tuple(&history, catalog, step));
    if (inserted) it->second = history.evaluation_at(catalog, step);
    return it->second;
}

DataSources::CacheStats DataSources::cache_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    CacheStats out;
    out.computed = computed_;
    out.reused = reused_;
    out.entries = cache_.size();
    out.bytes = cache_bytes_;
    return out;
}

bool DataSources::find_cached(const std::string& key, std::uint64_t generation, TensorData* out,
                              std::optional<std::int64_t>* step, std::string* evaluation_id,
                              std::string* parent_evaluation) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = cache_.find(key);
    if (it == cache_.end() || it->second.generation != generation) return false;
    uses_.splice(uses_.begin(), uses_, it->second.use);
    *out = it->second.tensor;
    if (step) *step = it->second.step;
    if (evaluation_id) *evaluation_id = it->second.evaluation_id;
    if (parent_evaluation) *parent_evaluation = it->second.parent_evaluation;
    ++reused_;
    return true;
}

void DataSources::store_cached(const std::string& key, std::uint64_t generation, const TensorData& tensor,
                               std::optional<std::int64_t> step, std::string evaluation_id,
                               std::string parent_evaluation) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++computed_;
    const auto old = cache_.find(key);
    if (old != cache_.end()) {
        cache_bytes_ -= old->second.tensor.nbytes();
        uses_.erase(old->second.use);
        cache_.erase(old);
    }
    if (generation == 0 || options_.max_cache_entries == 0 || tensor.nbytes() > options_.max_cache_bytes) return;
    while (!uses_.empty() &&
           (cache_.size() >= options_.max_cache_entries || cache_bytes_ + tensor.nbytes() > options_.max_cache_bytes)) {
        const auto victim = cache_.find(uses_.back());
        cache_bytes_ -= victim->second.tensor.nbytes();
        cache_.erase(victim);
        uses_.pop_back();
    }
    uses_.push_front(key);
    cache_[key] = Cached{step, std::move(evaluation_id), std::move(parent_evaluation), generation,
                         tensor, uses_.begin()};
    cache_bytes_ += tensor.nbytes();
}

blueprint::Panel panel_with_values(const blueprint::Panel& panel, const ChainContext* chain) {
    blueprint::Panel out = panel;
    auto read = [&](const blueprint::Reference& r) {
        json v = chain && chain->values ? chain->values->value(r) : r.fallback;
        return v.is_null() ? r.fallback : v;
    };
    for (const auto& [key, ref] : panel.options.references) {
        const json v = read(ref);
        if (key == "colormap") {
            if (v.is_string()) out.options.colormap = v.get<std::string>();
            continue;
        }
        if (!v.is_array() || v.size() != 2 || !v[0].is_number() || !v[1].is_number()) continue;
        const std::array<double, 2> pair{v[0].get<double>(), v[1].get<double>()};
        if (key == "range") out.options.range = pair;
        else if (key == "x_range") out.options.x_range = pair;
        else if (key == "y_range") out.options.y_range = pair;
    }
    for (blueprint::Entity& e : out.entities) {
        if (!e.options.is_object()) continue;
        for (auto it = e.options.begin(); it != e.options.end(); ++it) {
            if (!blueprint::looks_like_reference(it.value())) continue;
            const std::optional<blueprint::Reference> r = blueprint::parse_reference(it.value());
            if (!r || !chain || !chain->values) continue;
            const json v = chain->values->value(*r);
            if (!v.is_null()) it.value()["default"] = v;
        }
    }
    return out;
}

const char* slot_kind_name(SlotData::Kind kind) {
    switch (kind) {
        case SlotData::Kind::tensor: return "tensor";
        case SlotData::Kind::column: return "column";
        case SlotData::Kind::table: return "table";
    }
    return "tensor";
}

}  // namespace caliper_builder
