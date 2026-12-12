#include "catalog_providers/live_catalog.h"

#include "../../caliper_codes.gen.h"
#include "catalog_providers/catalog_util.h"

#include <caliper/live.h>
#include <caliper/live_net.h>
#include <caliper/live_views.h>
#include <caliper_builder/catalog/tensor_sample.h>
#include <caliper_builder/session/events.h>
#include <caliper_builder/session/history.h>

#include "embed/embed_core.h"
#include "live/live_attach.h"
#include "live/live_controls.h"
#include "live/live_source.h"

#include <nlohmann/json.hpp>
#include "live/live_views_state.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <tuple>

namespace caliper_host {

using namespace caliper_builder;

namespace {

// The warning of a view that the script's shared cadence thinned (the SNAPSHOT
// key `cadence` of wire protocol 3.2, design/gpu-programs.md, Cadence): how
// often it updates and why; empty while the view updates at its own rate.
std::string cadence_note(const std::string& text) {
    const nlohmann::json c = nlohmann::json::parse(text, nullptr, false);
    if (!c.is_object()) return {};
    auto num = [&](const char* key) -> std::optional<double> {
        const auto it = c.find(key);
        if (it == c.end() || !it->is_number()) return std::nullopt;
        return it->get<double>();
    };
    const auto limit = c.find("limit");
    if (limit == c.end() || !limit->is_string()) return {};
    const std::optional<double> every = num("every"), rate = num("passes_per_s"), pass = num("pass_ms"),
                                step = num("step_ms"), budget = num("budget");
    char buf[400];
    std::string often;
    if (rate) {
        std::snprintf(buf, sizeof buf, ", about %.1f times a second", *rate);
        often = buf;
    }
    if (*limit == "budget" && every && pass && step && budget) {
        std::snprintf(buf, sizeof buf,
                      "Updates every %.0f steps%s, because the views and programs that viewers attach keep to "
                      "%.0f %% of the training time, and one pass of them costs %.2f ms against a step of %.2f ms.",
                      *every, often.c_str(), *budget * 100.0, *pass, *step);
        return buf;
    }
    if (*limit == "floor" && every) {
        std::snprintf(buf, sizeof buf,
                      "Updates on passes of the views alone%s, because the views are cheap while the shared "
                      "cadence of the programs runs a pass every %.0f steps.",
                      often.c_str(), *every);
        return buf;
    }
    return {};
}

const char* view_type_of(std::uint32_t kind) {
    switch (kind) {
        case CALIPER_LIVE_KIND_HEATMAP: return "heatmap";
        case CALIPER_LIVE_KIND_IMAGE: return "image";
        case CALIPER_LIVE_KIND_POINTS: return "points";
        case CALIPER_LIVE_KIND_SERIES: return "series";
        case CALIPER_LIVE_KIND_HISTOGRAM: return "histogram";
        default: return nullptr;
    }
}

std::uint64_t shape_bytes(DType dtype, const std::vector<std::int64_t>& shape) {
    std::uint64_t numel = 0, nbytes = 0;
    return check_shape(shape, dtype, &numel, &nbytes).ok() ? nbytes : 0;
}

CatalogDtype catalog_dtype_of(DType dtype) {
    return catalog_dtype_from_name(dtype_name(dtype)).value_or(CatalogDtype::f32);
}

// The id's view name, or nothing for an id of another kind.
std::optional<std::string> view_name(const std::string& id) {
    const CatalogIdParse parsed = parse_catalog_id(id);
    if (parsed.error || parsed.kind != CatalogKind::live) return std::nullopt;
    return parsed.name;
}

// An owned copy of a view's payload, with a tiled heatmap cut into its cells.
TensorResult copy_payload(const LiveCatalog::ViewFrame& f) {
    TensorResult out = TensorData::allocate(f.dtype, f.shape);
    if (out.error) return out;
    std::uint8_t* dst = out.tensor.mutable_data();
    const std::uint64_t n = out.tensor.nbytes();
    if (!dst || n == 0) return out;
    if (f.cells == 0) {
        if (f.payload_bytes < n) {
            out.error = Error(caliper_codes::kResolveUnavailable, "The live view's payload is smaller than its shape.");
            return out;
        }
        std::memcpy(dst, f.data, n);
        return out;
    }
    // A tiled heatmap: cell c sits at row c / tile_cols and column c % tile_cols
    // of the mosaic, each cell_h x cell_w f32 values.
    const std::int64_t mosaic_w = f.tile_cols * f.cell_w;
    if (f.payload_bytes < static_cast<std::uint64_t>(f.tile_rows * f.cell_h * mosaic_w) * 4u) {
        out.error = Error(caliper_codes::kResolveUnavailable, "The live view's mosaic is smaller than its tiles.");
        return out;
    }
    const float* src = reinterpret_cast<const float*>(f.data);
    float* d = reinterpret_cast<float*>(dst);
    for (std::int64_t c = 0; c < f.cells; ++c) {
        const std::int64_t r0 = (c / f.tile_cols) * f.cell_h;
        const std::int64_t c0 = (c % f.tile_cols) * f.cell_w;
        for (std::int64_t y = 0; y < f.cell_h; ++y) {
            std::memcpy(d, src + (r0 + y) * mosaic_w + c0, static_cast<std::size_t>(f.cell_w) * 4u);
            d += f.cell_w;
        }
    }
    return out;
}

LiveCatalog::ViewFrame frame_shape_of(CaliperCore* core, const caliper_live_views::View& v);

// What the core's live views hold for one view, for apply(): its payload and
// shape, and the names of its dims where the stream's payload axes give one
// axis per dim of that shape, with the same sizes.
LiveCatalog::ViewFrame frame_of(CaliperCore* core, const caliper_live_views::View& v) {
    LiveCatalog::ViewFrame f = frame_shape_of(core, v);
    const auto& axes = v.map.axes;
    if (f.has_payload && !axes.empty() && axes.size() == f.shape.size()) {
        bool named = false, sized = true;
        for (size_t i = 0; i < axes.size(); ++i) {
            named = named || !axes[i].dim.empty();
            sized = sized && axes[i].size == f.shape[i];
        }
        if (named && sized)
            for (const auto& a : axes) f.dims.push_back(a.dim);
    }
    return f;
}

LiveCatalog::ViewFrame frame_shape_of(CaliperCore* core, const caliper_live_views::View& v) {
    LiveCatalog::ViewFrame f;
    f.name = v.name;
    f.kind = static_cast<std::uint32_t>(v.kind);
    f.updates = v.updates;
    if (v.updates == 0) return f;
    CaliperLiveViewInfo stamp{};
    stamp.struct_size = sizeof stamp;
    if (caliper_core_live_view_info(core, v.name.c_str(), &stamp) && stamp.step != INT64_MIN) f.step = stamp.step;
    switch (v.kind) {
        case CALIPER_LIVE_KIND_HEATMAP:
        case CALIPER_LIVE_KIND_IMAGE: {
            CaliperLiveViewInfo info{};
            info.struct_size = sizeof info;
            if (!caliper_core_live_view_info(core, v.name.c_str(), &info) || info.width <= 0 || info.height <= 0)
                return f;
            const std::int64_t h = info.height, w = info.width;
            // The step stamp of the snapshot, when the script sent one; else the
            // caller takes the run's step at arrival.
            if (info.step != INT64_MIN) f.step = info.step;
            f.has_payload = true;
            f.data = v.tex_cpu;
            f.payload_bytes = static_cast<std::uint64_t>(h * w) * 4u;
            if (v.kind == CALIPER_LIVE_KIND_IMAGE) {
                f.dtype = DType::u8;
                f.shape = {h, w, 4};
                return f;
            }
            f.dtype = DType::f32;
            f.shape = {h, w};
            const caliper_live::PayloadMap& m = v.map;
            if (m.tile_rows > 0 && m.tile_cols > 0 && m.axes.size() == 3) {
                const std::int64_t cells = m.axes[0].size, ch = m.axes[1].size, cw = m.axes[2].size;
                if (cells > 0 && ch > 0 && cw > 0 && cells <= m.tile_rows * m.tile_cols && m.tile_rows * ch == h &&
                    m.tile_cols * cw == w) {
                    f.cells = cells;
                    f.tile_rows = m.tile_rows;
                    f.tile_cols = m.tile_cols;
                    f.cell_h = ch;
                    f.cell_w = cw;
                    f.shape = {cells, ch, cw};
                }
            }
            return f;
        }
        case CALIPER_LIVE_KIND_POINTS: {
            f.has_payload = v.have_cur;
            f.dtype = DType::f32;
            f.shape = {static_cast<std::int64_t>(v.cur.n), 3};
            f.data = v.have_cur ? v.cur.pos_cpu : nullptr;
            f.payload_bytes = v.cur.n * 12u;
            return f;
        }
        case CALIPER_LIVE_KIND_SERIES:
        case CALIPER_LIVE_KIND_HISTOGRAM: {
            f.has_payload = true;
            f.dtype = DType::f32;
            f.shape = {static_cast<std::int64_t>(v.values.size())};
            f.data = reinterpret_cast<const std::uint8_t*>(v.values.data());
            f.payload_bytes = v.values.size() * 4u;
            if (v.kind == CALIPER_LIVE_KIND_SERIES) f.series_total = v.first + v.values.size();
            return f;
        }
        default: return f;
    }
}

// Match SERIES_RETAIN, the producer's per-series wire sample capacity.
constexpr std::size_t kMaxRetainedSeries = std::size_t{1} << 20;

constexpr const char* kProbeLogitsView = "probe.class_separation.logits";
const std::vector<std::string> kProbeAxes{"digit", "class"};

struct EpochTail {
    std::size_t epoch_offset = 0;
    std::size_t distinct_steps = 0;
    std::optional<std::int64_t> last_step;
};

EpochTail epoch_tail_of(const std::vector<std::int64_t>& steps, std::size_t count) {
    EpochTail out;
    count = std::min(count, steps.size());
    for (std::size_t i = 0; i < count; ++i) {
        const std::int64_t s = steps[i];
        if (s == INT64_MIN) continue;
        if (out.last_step && s < *out.last_step) out.epoch_offset = i;
        out.last_step = s;
    }
    if (!out.last_step) return out;
    std::optional<std::int64_t> prev;
    for (std::size_t i = out.epoch_offset; i < count; ++i) {
        const std::int64_t s = steps[i];
        if (s == INT64_MIN) continue;
        if (!prev || s != *prev) {
            ++out.distinct_steps;
            prev = s;
        }
    }
    return out;
}

std::size_t backfill_start_of(const std::vector<std::int64_t>& steps, std::size_t count,
                              std::size_t epoch_offset, std::size_t want_distinct) {
    count = std::min(count, steps.size());
    if (want_distinct == 0 || epoch_offset >= count) return count;
    std::size_t seen_distinct = 0;
    std::optional<std::int64_t> current;
    std::size_t start = count;
    for (std::size_t i = count; i > epoch_offset; --i) {
        const std::int64_t s = steps[i - 1];
        if (s == INT64_MIN) continue;
        if (!current || s != *current) {
            if (seen_distinct == want_distinct) break;
            ++seen_distinct;
            current = s;
        }
        start = i - 1;
    }
    return start;
}

// A fork keeps its prefix through the rewind step. The later sample wins
// where two samples have the same stamp.
std::vector<std::size_t> current_series_indices(const std::vector<std::int64_t>& steps, std::size_t count,
                                                std::optional<std::int64_t>* rewind = nullptr) {
    std::vector<std::size_t> indices;
    indices.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (steps[i] == INT64_MIN) continue;
        if (rewind && !indices.empty() && steps[indices.back()] > steps[i])
            *rewind = steps[i];
        while (!indices.empty() && steps[indices.back()] >= steps[i]) indices.pop_back();
        indices.push_back(i);
    }
    return indices;
}

TensorResult make_f32_slice(const float* data, std::size_t count) {
    TensorResult out = TensorData::allocate(DType::f32, {static_cast<std::int64_t>(count)});
    if (!out.error && count > 0) std::memcpy(out.tensor.mutable_data(), data, count * sizeof(float));
    return out;
}

}  // namespace

LiveCatalog::LiveCatalog() : LiveCatalog(Options{}) {}
LiveCatalog::LiveCatalog(Options options) : options_(std::move(options)) {}

std::uint64_t LiveCatalog::now() const {
    if (options_.clock) return options_.clock();
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
}

void LiveCatalog::retain_snapshot(const std::string& name, const caliper_live::Snapshot& snapshot) {
    if (!options_.history || snapshot.step == INT64_MIN || !snapshot.host_base) return;
    std::unique_lock<std::mutex> probe_lock(history_append_mutex_, std::defer_lock);
    if (name == kProbeLogitsView) {
        probe_lock.lock();
        if (probe_history_.announced || probe_history_.active) return;
    }
    ViewFrame f;
    f.name = name;
    f.kind = snapshot.kind;
    f.dtype = snapshot.dtype == CALIPER_DT_U8 ? DType::u8 : DType::f32;
    f.shape.assign(snapshot.shape, snapshot.shape + snapshot.ndim);
    f.data = static_cast<const std::uint8_t*>(snapshot.host_base) + snapshot.byte_offset;
    f.payload_bytes = snapshot.copied_bytes;
    if (snapshot.kind == CALIPER_LIVE_KIND_HEATMAP && snapshot.map && snapshot.map->axes.size() == 3 &&
        snapshot.map->tile_rows > 0 && snapshot.map->tile_cols > 0) {
        const auto& map = *snapshot.map;
        f.cells = map.axes[0].size;
        f.cell_h = map.axes[1].size;
        f.cell_w = map.axes[2].size;
        f.tile_rows = map.tile_rows;
        f.tile_cols = map.tile_cols;
        f.shape = {f.cells, f.cell_h, f.cell_w};
    }
    if (snapshot.map && snapshot.map->axes.size() == f.shape.size()) {
        for (std::size_t i = 0; i < f.shape.size(); ++i) {
            if (snapshot.map->axes[i].size != f.shape[i]) { f.dims.clear(); break; }
            f.dims.push_back(snapshot.map->axes[i].dim);
        }
    }
    if (shape_bytes(f.dtype, f.shape) > options_.max_view_bytes) return;
    auto copied = copy_payload(f);
    if (!copied.error) options_.history->append_view(make_catalog_id(CatalogKind::live, name), snapshot.step, copied.tensor, false, f.kind, f.dims);
}

void LiveCatalog::merge_retained_series(RetainedSeries& r, std::uint64_t start, const float* vals,
                                        const std::int64_t* stps, std::size_t count, bool full_window,
                                        SeriesCorrections* corrections, std::size_t* new_tail_offset) {
    if (new_tail_offset) *new_tail_offset = r.values.size();
    if (count == 0 || !vals || !stps) return;
    r.distinct_steps.reset();
    if (full_window && start + count < r.total) {
        r.first = 0;
        r.total = 0;
        r.values.clear();
        r.steps.clear();
    }
    const std::uint64_t prev_total = r.total;
    const std::uint64_t end_in = start + count;
    if (corrections && !r.values.empty()) {
        const std::uint64_t ov_begin = std::max(start, r.first);
        const std::uint64_t ov_end = std::min(end_in, prev_total);
        for (std::uint64_t idx = ov_begin; idx < ov_end; ++idx) {
            const std::size_t old_idx = static_cast<std::size_t>(idx - r.first);
            const std::size_t in_idx = static_cast<std::size_t>(idx - start);
            const std::int64_t old_step = r.steps[old_idx];
            const std::int64_t step = stps[in_idx];
            if (old_step == step && std::memcmp(&r.values[old_idx], &vals[in_idx], sizeof(float)) == 0) continue;
            if (old_step != INT64_MIN) corrections->values.try_emplace(old_step);
            if (step != INT64_MIN) corrections->values.try_emplace(step);
        }
        if (!corrections->values.empty()) {
            for (const std::int64_t s : r.steps)
                if (s != INT64_MIN) corrections->previous_last = s;
        }
    }
    if (r.values.empty() || (start > r.total && start - r.total > kMaxRetainedSeries)) {
        const std::size_t skip = count > kMaxRetainedSeries ? count - kMaxRetainedSeries : 0;
        r.first = start + skip;
        r.values.assign(vals + skip, vals + count);
        r.steps.assign(stps + skip, stps + count);
        r.total = start + count;
    } else {
        std::size_t skip = 0;
        if (start < r.first) {
            const std::uint64_t lead = r.first - start;
            if (lead + r.values.size() <= kMaxRetainedSeries) {
                const std::size_t n_lead = static_cast<std::size_t>(lead);
                r.values.insert(r.values.begin(), n_lead, std::numeric_limits<float>::quiet_NaN());
                r.steps.insert(r.steps.begin(), n_lead, INT64_MIN);
                r.first = start;
            } else {
                skip = static_cast<std::size_t>(std::min<std::uint64_t>(count, lead));
            }
        }
        if (start > r.total) {
            const std::size_t gap = static_cast<std::size_t>(start - r.total);
            r.values.insert(r.values.end(), gap, std::numeric_limits<float>::quiet_NaN());
            r.steps.insert(r.steps.end(), gap, INT64_MIN);
        }
        for (std::size_t i = skip; i < count; ++i) {
            const std::uint64_t idx = start + i;
            if (idx < r.first) continue;
            const std::size_t pos = static_cast<std::size_t>(idx - r.first);
            if (pos < r.values.size()) {
                r.values[pos] = vals[i];
                r.steps[pos] = stps[i];
            } else {
                r.values.push_back(vals[i]);
                r.steps.push_back(stps[i]);
            }
        }
        r.total = r.first + r.values.size();
        if (r.values.size() > kMaxRetainedSeries) {
            const std::size_t drop = r.values.size() - kMaxRetainedSeries;
            r.values.erase(r.values.begin(), r.values.begin() + static_cast<std::ptrdiff_t>(drop));
            r.steps.erase(r.steps.begin(), r.steps.begin() + static_cast<std::ptrdiff_t>(drop));
            r.first += drop;
            r.total = r.first + r.values.size();
        }
    }
    if (corrections && !corrections->values.empty()) {
        const std::size_t prefix_end =
            prev_total > r.first
                ? static_cast<std::size_t>(std::min<std::uint64_t>(r.values.size(), prev_total - r.first))
                : 0;
        for (std::size_t i = 0; i < prefix_end; ++i) {
            const std::int64_t s = r.steps[i];
            if (s != INT64_MIN) corrections->last = s;
            if (auto it = corrections->values.find(s); it != corrections->values.end()) it->second = r.values[i];
        }
    }
    if (new_tail_offset) {
        const std::uint64_t new_from = std::max(r.first, prev_total);
        *new_tail_offset = new_from < r.total ? static_cast<std::size_t>(new_from - r.first) : r.values.size();
    }
}

void LiveCatalog::reset_retained_series() {
    std::lock_guard<std::mutex> hlock(history_append_mutex_);
    std::lock_guard<std::mutex> lock(mutex_);
    retained_series_.clear();
    probe_history_ = {};
    account_replay_archive();
    retained_session_.clear();
    wire_series_views_.clear();
    wire_series_offers_ = false;
    fresh_retention_ = true;
}

bool LiveCatalog::account_replay_archive() const {
    if (!options_.history) return true;
    std::uint64_t bytes = 0;
    for (const auto& [_, series] : retained_series_) {
        bytes += series.values.capacity() * sizeof(float) + series.steps.capacity() * sizeof(std::int64_t);
    }
    // Ready matrices share the allocation of their received frames.
    if (!probe_history_.frames.empty())
        bytes += probe_history_.frames.size() * probe_history_.frames.begin()->second.logits.nbytes();
    return options_.history->set_replay_archive_bytes(bytes);
}

void LiveCatalog::set_retained_session(const std::string& wire_session, std::optional<std::size_t> probe_rows,
                                       const std::map<std::string, std::uint64_t>* series_ids) {
    if (wire_session.empty()) return;
    std::lock_guard<std::mutex> hlock(history_append_mutex_);
    std::lock_guard<std::mutex> lock(mutex_);
    select_retained_session(wire_session);
    if (series_ids) {
        wire_series_offers_ = true;
        bool removed = false;
        for (auto& [name, view] : wire_series_views_) {
            view.offered = series_ids->count(name) != 0;
            if (!view.offered && retained_series_.erase(name)) removed = true;
        }
        if (removed) account_replay_archive();
        for (const auto& [name, id] : *series_ids) record_wire_series(name, id);
    }
    if (options_.history && probe_rows && !probe_history_.announced && !probe_history_.active) {
        if (probe_history_.rows != *probe_rows) {
            probe_history_ = {};
            probe_history_.rows = *probe_rows;
            account_replay_archive();
        }
        probe_history_.announced = true;
    }
}

void LiveCatalog::select_retained_session(const std::string& wire_session) {
    if (wire_session.empty()) return;
    const bool changed = !retained_session_.empty() && retained_session_ != wire_session;
    if (changed || (retained_session_.empty() && !fresh_retention_)) {
        retained_series_.clear();
        probe_history_ = {};
        wire_series_views_.clear();
        wire_series_offers_ = false;
        account_replay_archive();
    }
    if (changed && options_.history) options_.history->clear_active();
    retained_session_ = wire_session;
    fresh_retention_ = false;
}

void LiveCatalog::record_wire_series(const std::string& name, std::uint64_t id) {
    auto [it, fresh] = wire_series_views_.try_emplace(name, WireSeriesView{id, true});
    if (!fresh && it->second.id != id) {
        if (caliper_live::probe_history_column(name)) {
            probe_history_ = {};
            account_replay_archive();
        } else {
            if (retained_series_.erase(name)) account_replay_archive();
            if (views_.erase(name)) {
                ++revision_;
                ++served_version_;
            }
            if (options_.history) options_.history->clear_view(make_catalog_id(CatalogKind::live, name));
        }
    }
    it->second = {id, true};
}

void LiveCatalog::retain_series(const std::string& name, std::uint64_t start, const std::vector<float>& values,
                                const std::vector<std::int64_t>& steps) {
    retain_series({}, name, start, values, steps);
}

void LiveCatalog::retain_series(const std::string& wire_session, const std::string& name, std::uint64_t start,
                                const std::vector<float>& values, const std::vector<std::int64_t>& steps,
                                std::uint64_t total, std::optional<std::uint64_t> view_id) {
    const std::size_t count = std::min(values.size(), steps.size());
    if (count == 0) return;
    std::lock_guard<std::mutex> hlock(history_append_mutex_);
    SeriesCorrections corrections;
    TensorData tail_tensor;
    std::vector<std::int64_t> tail_steps;
    std::size_t tail_offset = 0;
    bool replay = false;
    std::optional<std::int64_t> replay_fork;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        select_retained_session(wire_session);
        if (view_id) {
            const auto it = wire_series_views_.find(name);
            if (wire_series_offers_ &&
                (it == wire_series_views_.end() || !it->second.offered || it->second.id != *view_id)) return;
            if (!wire_series_offers_) record_wire_series(name, *view_id);
        }
        if (const auto column = caliper_live::probe_history_column(name)) {
            receive_probe_series(column->rows, column->column, start, total, values, steps);
            if (!account_replay_archive()) {
                auto& probe = probe_history_;
                if (!probe.frames.empty())
                    probe.replay_begin = std::max(probe.replay_begin, probe.frames.rbegin()->first + 1);
                probe.frames.clear();
                probe.ready.clear();
                probe.dirty = false;
                account_replay_archive();
            }
            return;
        }
        RetainedSeries& r = retained_series_[name];
        if (!r.from_retention) r.replay_total = total;
        r.from_retention = true;
        std::size_t slice_start = 0;
        merge_retained_series(r, start, values.data(), steps.data(), count, false, &corrections, &slice_start);
        if (!account_replay_archive()) {
            retained_series_.erase(name);
            account_replay_archive();
            return;
        }
        if (r.replay_total != 0) {
            if (r.total < r.replay_total) return;
            const auto end = static_cast<std::size_t>(r.replay_total > r.first ? r.replay_total - r.first : 0);
            r.replay_total = 0;
            if (options_.history) {
                const auto indices = current_series_indices(r.steps, end, &replay_fork);
                std::vector<float> samples;
                samples.reserve(indices.size() + r.values.size() - end);
                tail_steps.reserve(samples.capacity());
                for (const auto i : indices) {
                    samples.push_back(r.values[i]);
                    tail_steps.push_back(r.steps[i]);
                }
                tail_offset = samples.size();
                samples.insert(samples.end(), r.values.begin() + static_cast<std::ptrdiff_t>(end), r.values.end());
                tail_steps.insert(tail_steps.end(), r.steps.begin() + static_cast<std::ptrdiff_t>(end), r.steps.end());
                TensorResult packed = make_f32_slice(samples.data(), samples.size());
                if (packed.error) return;
                tail_tensor = std::move(packed.tensor);
            }
            replay = true;
        }
        if (options_.history && !replay) {
            const std::size_t tail_count = r.values.size() - std::min(slice_start, r.values.size());
            if (tail_count > 0 || !corrections.values.empty()) {
                TensorResult sliced = make_f32_slice(r.values.data() + slice_start, tail_count);
                if (!sliced.error) {
                    tail_tensor = std::move(sliced.tensor);
                    tail_steps.assign(r.steps.begin() + static_cast<std::ptrdiff_t>(slice_start), r.steps.end());
                }
            }
        }
    }
    if (!options_.history || (!tail_tensor.valid() && corrections.values.empty())) return;
    const CursorState before = options_.history->cursor();
    options_.history->append_view(make_catalog_id(CatalogKind::live, name), tail_steps, tail_tensor, tail_offset,
                                  CALIPER_LIVE_KIND_SERIES, corrections,
                                  replay ? std::optional<std::size_t>(0) : std::nullopt, replay, replay_fork);
    push_clamped_cursor_event(before, options_.history->cursor());
}

void LiveCatalog::receive_probe_series(std::size_t rows, std::size_t column, std::uint64_t start,
                                      std::uint64_t total, const std::vector<float>& values,
                                      const std::vector<std::int64_t>& steps) {
    if (!options_.history) return;
    auto& history = probe_history_;
    if (history.rows != 0 && history.rows != rows) return;
    history.rows = rows;
    const std::size_t count = std::min(values.size(), steps.size());
    if (count > std::numeric_limits<std::uint64_t>::max() - start) return;
    auto& column_end = history.column_ends[column];
    if (!history.active) {
        if (column_end == 0)
            history.replay_end = std::max(history.replay_end, std::max(total, start + count) / rows);
        // A column can start inside a matrix or skip values the producer evicted.
        if (start > column_end)
            history.replay_begin = std::max(history.replay_begin, start / rows + (start % rows != 0));
    }
    column_end = std::max(column_end, start + count);
    // A frame occupies one vector per column in the stamped wire series.
    // Keep as many complete frames as fit the wire, source, and blueprint limits.
    const std::size_t depth = std::min({static_cast<std::size_t>(caliper_builder::blueprint::limits::kHistorySteps),
                                        kMaxRetainedSeries / rows,
                                        static_cast<std::size_t>(kHistorySourceBytes / (rows * kProbeClasses * sizeof(float)))});
    for (std::size_t at = 0; at < count;) {
        const auto sequence = (start + at) / rows;
        const auto row = static_cast<std::size_t>((start + at) % rows);
        const auto length = std::min(rows - row, count - at);
        const auto step = steps[at];
        const float* data = values.data() + at;
        at += length;

        if (step == INT64_MIN || !std::all_of(steps.begin() + at - length, steps.begin() + at,
                                              [step](std::int64_t x) { return x == step; }))
            continue;
        if (!history.frames.empty() && history.frames.rbegin()->first > sequence &&
            history.frames.rbegin()->first - sequence >= depth)
            continue;
        auto found = history.frames.find(sequence);
        if (found == history.frames.end()) {
            if (row != 0) continue;
            auto tensor = TensorData::allocate(DType::f32, {static_cast<std::int64_t>(rows), kProbeClasses});
            if (tensor.error) continue;
            found = history.frames.emplace(sequence, ProbeFrame{step, std::move(tensor.tensor)}).first;
        }
        ProbeFrame& frame = found->second;
        auto& filled = frame.rows_kept[column];
        if (frame.step != step || row > filled || row + length <= filled) continue;
        float* out = reinterpret_cast<float*>(frame.logits.mutable_data());
        for (std::size_t i = filled - row; i < length; ++i)
            out[(row + i) * kProbeClasses + column] = data[i];
        filled = row + length;
        if (std::all_of(frame.rows_kept.begin(), frame.rows_kept.end(), [rows](std::size_t n) { return n == rows; }))
            history.dirty = true;
        const auto newest = history.frames.rbegin()->first;
        while (!history.frames.empty() && newest - history.frames.begin()->first >= depth) {
            history.replay_begin = std::max(history.replay_begin, history.frames.begin()->first + 1);
            history.ready.clear();
            history.frames.erase(history.frames.begin());
            history.dirty = true;
        }
    }
}

bool LiveCatalog::refill_probe_history(bool will_clear_history) {
    auto& history = probe_history_;
    if (!options_.history || history.rows == 0 || options_.history->refills_suspended()) return false;
    const std::string id = make_catalog_id(CatalogKind::live, kProbeLogitsView);
    if (history.dirty) {
        std::map<std::int64_t, TensorData> ready;
        std::optional<std::uint64_t> newest;
        std::optional<std::int64_t> newest_step;
        std::optional<std::pair<std::int64_t, TensorData>> rewind;
        auto next = history.replay_begin;
        for (const auto& [sequence, frame] : history.frames) {
            const bool complete = std::all_of(frame.rows_kept.begin(), frame.rows_kept.end(),
                                              [&](std::size_t n) { return n == history.rows; });
            if (!history.active && sequence >= next) {
                if (sequence != next || !complete) break;
                ++next;
            }
            if (!complete) continue;
            if (newest_step && frame.step < *newest_step) ready.erase(ready.upper_bound(frame.step), ready.end());
            if (history.applied_sequence && sequence > *history.applied_sequence && history.applied_step &&
                frame.step < newest_step.value_or(*history.applied_step))
                rewind.emplace(frame.step, frame.logits);
            ready.insert_or_assign(frame.step, frame.logits);
            newest = sequence;
            newest_step = frame.step;
        }
        if (!newest || (!history.active && next < history.replay_end)) return false;
        if (rewind)
            options_.history->append_view(id, rewind->first, rewind->second, false, CALIPER_LIVE_KIND_HEATMAP, kProbeAxes);
        history.ready = std::move(ready);
        history.applied_sequence = newest;
        history.applied_step = newest_step;
        history.dirty = false;
    } else if (history.ready.empty() || (!will_clear_history &&
        options_.history->series_refill_steps(id, history.ready.size(), history.ready.rbegin()->first, true) == 0)) {
        return false;
    }
    const CursorState before = options_.history->cursor();
    const bool changed = options_.history->refill_view(id, history.ready, CALIPER_LIVE_KIND_HEATMAP, kProbeAxes);
    if (!changed && options_.history->refills_suspended()) {
        history.dirty = true;
    } else {
        history.active = true;
    }
    push_clamped_cursor_event(before, options_.history->cursor());
    return changed;
}

void LiveCatalog::publish_probe_view(bool history_changed) {
    const auto it = views_.find(kProbeLogitsView);
    if (it == views_.end() || probe_history_.ready.empty()) return;
    View& view = it->second;
    const auto& [step, logits] = *probe_history_.ready.rbegin();
    if (view.copy.data() == logits.data() && view.copy_step == step && !history_changed) return;
    if (!view.has_payload || view.shape != logits.shape()) ++revision_;
    view.kind = CALIPER_LIVE_KIND_HEATMAP;
    view.has_payload = true;
    view.readable = true;
    view.copy_too_large = false;
    view.dtype = logits.dtype();
    view.shape = logits.shape();
    view.dims = kProbeAxes;
    view.bytes = logits.nbytes();
    view.step = view.copy_step = step;
    view.copy = logits;
    view.generation = next_generation_++;
    ++served_version_;
}

void LiveCatalog::restore() {
    if (!options_.history) return;
    reset_retained_series();
    const auto values = options_.history->latest_views();
    std::vector<ViewFrame> frames;
    for (const auto& [id, value] : values) {
        ViewFrame f;
        f.name = view_name(id).value_or(id);
        f.retained = true;
        f.kind = value.kind;
        f.dims = value.dims;
        f.has_payload = true;
        f.dtype = value.value.dtype();
        f.shape = value.value.shape();
        f.data = value.value.data();
        f.payload_bytes = value.value.nbytes();
        f.updates = 1;
        f.step = value.step;
        if (!value.series_steps.empty()) {
            f.series_total = value.series_steps.size();
            f.series_steps = value.series_steps;
        }
        frames.push_back(std::move(f));
    }
    apply(true, options_.history->run(), frames, {false, true, {}});
}

void LiveCatalog::update(const caliper_live::Attachment& attachment, bool starting_run,
                         std::set<std::string> stopped_programs) {
    const auto& status = attachment.status();
    const bool new_attachment = !attached_ || status.session != session_;
    if (!attachment.attached() || new_attachment) first_checkpoint_.reset();
    const bool starting = new_attachment || publication_.announcing;
    bool announcing = starting && (status.pending || (status.alive && status.views == 0));
    if (const auto* controls = attachment.controls(); starting && status.alive && controls &&
        (controls->have() || controls->access().allowed)) {
        // A training script can announce views after its first optimizer checkpoint.
        // A later checkpoint or a flushed pause completes that first set of announcements.
        const auto& state = controls->state();
        if (state.has_step && !first_checkpoint_) first_checkpoint_ = state.step;
        announcing = !state.has_step || (state.step == first_checkpoint_ && state.run_state != CALIPER_NET_RUN_PAUSED &&
                                          state.run_state != CALIPER_NET_RUN_FINISHED);
    }
    update(attachment.attached() ? attachment.core() : nullptr, status.session,
           {announcing || (!attachment.attached() && starting_run),
            attachment.attached() && !status.alive && !status.pending, std::move(stopped_programs)});
}

bool LiveCatalog::schedule_retained_refill(const std::string& sname, std::uint32_t skind, RetainedSeries& r,
                                           bool will_clear_history, std::vector<SeriesKeepWork>* series_work) const {
    if (!options_.history || !series_work || r.replay_total != 0 || r.values.empty() || r.steps.empty() ||
        options_.history->refills_suspended()) return false;
    const std::size_t n = std::min(r.values.size(), r.steps.size());
    const std::string id = make_catalog_id(CatalogKind::live, sname);
    const auto last = std::find_if(r.steps.rbegin(), r.steps.rend(), [](std::int64_t s) { return s != INT64_MIN; });
    if (last == r.steps.rend() ||
        (!will_clear_history && options_.history->series_refill_steps(id, r.distinct_steps.value_or(n), *last, true) == 0))
        return false;
    const auto indices = current_series_indices(r.steps, n);
    r.distinct_steps = indices.size();
    if (indices.empty()) return false;
    const std::size_t need =
        will_clear_history ? indices.size()
                           : options_.history->series_refill_steps(id, indices.size(), r.steps[indices.back()], true);
    if (need == 0) return false;
    std::vector<float> samples;
    samples.reserve(need);
    SeriesKeepWork work;
    work.name = sname;
    work.kind = skind;
    work.steps.reserve(need);
    for (auto it = indices.end() - static_cast<std::ptrdiff_t>(need); it != indices.end(); ++it) {
        samples.push_back(r.values[*it]);
        work.steps.push_back(r.steps[*it]);
    }
    TensorResult packed = make_f32_slice(samples.data(), samples.size());
    if (packed.error) return false;
    work.values = std::move(packed.tensor);
    work.offset = work.steps.size();
    work.backfill_from = 0;
    series_work->push_back(std::move(work));
    return true;
}

void LiveCatalog::update(CaliperCore* core, const std::string& session, LivePublicationState state) {
    if (!core) {
        if (options_.history && !options_.history->run().empty()) {
            std::unique_lock<std::mutex> hlock(history_append_mutex_);
            std::vector<SeriesKeepWork> series_work;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                state.ended = !state.announcing;
                set_publication(std::move(state));
                for (auto& [sname, r] : retained_series_) {
                    schedule_retained_refill(sname, CALIPER_LIVE_KIND_SERIES, r, false, &series_work);
                }
            }
            if (!series_work.empty()) keep_steps({}, {}, series_work);
            const bool probe_changed = refill_probe_history(false);
            if (!series_work.empty() || probe_changed) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (probe_changed) publish_probe_view(true);
                for (const SeriesKeepWork& work : series_work) {
                    const auto it = views_.find(work.name);
                    if (it == views_.end()) continue;
                    it->second.generation = next_generation_++;
                    ++served_version_;
                }
            }
            return;
        }
        apply(false, {}, {}, std::move(state));
        return;
    }
    std::vector<ViewFrame> frames;
    std::set<std::string> seen;
    if (core->live_views) {
        for (const auto& v : core->live_views->views) {
            if (!v || !seen.insert(v->name).second) continue;
            frames.push_back(frame_of(core, *v));
        }
    }
    // Views the attached session announced that have drawn nothing yet.
    for (int i = 0;; ++i) {
        CaliperLiveViewStatus st{};
        st.struct_size = sizeof st;
        if (!caliper_core_live_view_status(core, i, &st)) break;
        const std::string name = st.name ? st.name : "";
        if (name.empty() || !seen.insert(name).second) continue;
        ViewFrame f;
        f.name = name;
        f.kind = st.kind;
        frames.push_back(std::move(f));
    }
    std::string wire_session;
    if (caliper_live::Source* src = caliper_live_stream(core)) {
        wire_session = src->frame_session();
        if (src->retains_history())
            for (auto& f : frames)
                f.retained = f.step.has_value() && f.kind != CALIPER_LIVE_KIND_SERIES &&
                             f.kind != CALIPER_LIVE_KIND_HISTOGRAM;
        for (auto& f : frames) {
            if (f.kind != CALIPER_LIVE_KIND_SERIES) continue;
            f.wire_series_id = src->frame_series_id(f.name);
            if (f.has_payload && !f.shape.empty() && f.shape[0] > 0) {
                const std::size_t count = static_cast<std::size_t>(f.shape[0]);
                const std::uint64_t total = f.series_total >= count ? f.series_total : count;
                src->series_steps(f.name, total - count, count, &f.series_steps);
            }
        }
        const std::map<std::string, std::string> cadences = src->view_cadences();
        if (!cadences.empty())
            for (ViewFrame& f : frames)
                if (const auto it = cadences.find(f.name); it != cadences.end()) f.note = cadence_note(it->second);
    }
    apply(true, wire_session.empty() ? session : wire_session, frames, std::move(state));
}

void LiveCatalog::set_publication(LivePublicationState state) {
    if (publication_.announcing != state.announcing || publication_.ended != state.ended ||
        publication_.stopped_programs != state.stopped_programs) {
        ++revision_;
        ++served_version_;
    }
    publication_ = std::move(state);
}

void LiveCatalog::apply(bool attached, const std::string& session, const std::vector<ViewFrame>& views,
                        LivePublicationState state) {
    std::unique_lock<std::mutex> hlock(history_append_mutex_);
    const std::uint64_t t = now();
    const bool under_pressure = options_.history && options_.history->refills_suspended();
    std::vector<const ViewFrame*> to_copy;
    std::map<std::string, std::int64_t> steps;   // the step of each snapshot to keep, by view
    std::vector<SeriesKeepWork> series_work;
    bool new_attachment = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // The receive thread can start the next session while the frame still
        // holds the old view list. Keep that frame out of the new history.
        if (attached && !retained_session_.empty() && retained_session_ != session) return;
        set_publication(std::move(state));
        if (!attached) {
            if (attached_ || !views_.empty()) {
                ++revision_;
                ++served_version_;
            }
            if (attached_ && options_.history && options_.history->run().empty()) options_.history->clear();
            views_.clear();
            retained_series_.clear();
            probe_history_ = {};
            account_replay_archive();
            retained_session_.clear();
            wire_series_views_.clear();
            wire_series_offers_ = false;
            fresh_retention_ = false;
            attached_ = false;
            session_.clear();
            return;
        }
        // A new attachment clears the kept steps (Step History, Reset).
        new_attachment = !attached_ || session_ != session;
        if (new_attachment) {
            if (retained_session_.empty()) wire_series_views_.clear();
            if (retained_session_.empty() && !fresh_retention_ && attached_ && !session_.empty() &&
                session_ != session) {
                retained_series_.clear();
                probe_history_ = {};
                account_replay_archive();
                retained_session_.clear();
            }
            views_.clear();
            ++served_version_;
        }
        if (!retained_series_.empty()) fresh_retention_ = false;
        const bool will_clear_history = new_attachment && options_.history && options_.history->run().empty();
        if (!attached_) ++revision_;
        attached_ = true;
        session_ = session;
        std::set<std::string> names;
        for (const ViewFrame& f : views) names.insert(f.name);
        for (auto it = views_.begin(); it != views_.end();) {
            if (!names.count(it->first) && !(publication_.ended && it->second.copy.valid())) {
                const auto wire_view = wire_series_views_.find(it->first);
                const bool still_offered = wire_series_offers_ && wire_view != wire_series_views_.end() &&
                                           wire_view->second.offered;
                if (!still_offered && retained_series_.erase(it->first)) account_replay_archive();
                it = views_.erase(it);
                ++revision_;
                ++served_version_;
            } else {
                ++it;
            }
        }
        std::set<std::string> checked_retained;
        for (const ViewFrame& f : views) {
            if (f.kind == CALIPER_LIVE_KIND_SERIES) {
                if (caliper_live::probe_history_column(f.name)) continue;
                if (f.wire_series_id) {
                    // The frame can still hold the previous ID after receive-side retention starts.
                    const auto it = wire_series_views_.find(f.name);
                    if (wire_series_offers_ &&
                        (it == wire_series_views_.end() || !it->second.offered || it->second.id != *f.wire_series_id))
                        continue;
                    if (!wire_series_offers_) record_wire_series(f.name, *f.wire_series_id);
                }
            }
            const bool probe_replay = f.name == kProbeLogitsView && (probe_history_.announced || probe_history_.active);
            auto [it, fresh] = views_.try_emplace(f.name);
            View& v = it->second;
            const auto served_fields = [](const View& x) { return std::make_tuple(x.has_payload, x.bytes, x.readable); };
            const auto served_before = served_fields(v);
            if (fresh) {
                v.name = f.name;
                ++revision_;
            }
            // Once replay is established, a pressure warning can use the ordinary live payload.
            if (probe_replay && (!under_pressure || !probe_history_.active || !f.step ||
                                 f.step < probe_history_.applied_step)) {
                if (fresh || (!probe_history_.active && v.has_payload)) {
                    if (!fresh) ++revision_;
                    v = View{};
                    v.name = f.name;
                    v.kind = f.kind;
                    ++served_version_;
                }
                continue;
            }
            // A series grows with its data, so only its rank is schema.
            const bool same_shape = f.kind == CALIPER_LIVE_KIND_SERIES ? v.shape.size() == f.shape.size()
                                                                        : v.shape == f.shape;
            if (!fresh && (v.kind != f.kind || v.has_payload != f.has_payload || v.dtype != f.dtype || !same_shape))
                ++revision_;
            v.kind = f.kind;
            v.has_payload = f.has_payload;
            v.dtype = f.dtype;
            v.shape = f.shape;
            v.dims = f.dims.size() == f.shape.size() ? f.dims : std::vector<std::string>();
            v.bytes = f.has_payload ? shape_bytes(f.dtype, f.shape) : 0;
            v.readable = f.data != nullptr;
            v.note = f.note;
            if (fresh || served_fields(v) != served_before) ++served_version_;
            if (f.updates != v.updates_seen) {
                v.updates_seen = f.updates;
                if (f.has_payload) {
                    v.arrivals.push_back(t);
                    v.updated_at = catalog_detail::utc_text_ms(std::chrono::system_clock::now());
                    // The snapshot's step stamp, else the newest series stamp, else the run's step at arrival.
                    v.step = f.step;
                    if (!v.step && !f.series_steps.empty()) {
                        for (auto it2 = f.series_steps.rbegin(); it2 != f.series_steps.rend(); ++it2)
                            if (*it2 != INT64_MIN) {
                                v.step = *it2;
                                break;
                            }
                    }
                    if (!v.step && options_.run_step) v.step = options_.run_step();
                }
            }
            while (!v.arrivals.empty() && t - v.arrivals.front() > options_.rate_window_ns) v.arrivals.pop_front();
            v.rate_hz.reset();
            if (v.arrivals.size() >= 2 && v.arrivals.back() > v.arrivals.front()) {
                const double hz = static_cast<double>(v.arrivals.size() - 1) * 1e9 /
                                  static_cast<double>(v.arrivals.back() - v.arrivals.front());
                if (hz > 0 && hz <= CatalogLimits::max_rate_hz) v.rate_hz = hz;
            }
            const bool stamped_series = f.kind == CALIPER_LIVE_KIND_SERIES && !f.series_steps.empty();
            bool keeps = false;
            bool needs_history = false;
            if (stamped_series) {
                if (!f.has_payload || !f.data) continue;
                checked_retained.insert(f.name);
                const std::size_t count =
                    !f.shape.empty() && f.shape[0] > 0
                        ? std::min(f.series_steps.size(), static_cast<std::size_t>(f.shape[0]))
                        : 0;
                const std::uint64_t total = f.series_total >= count ? f.series_total : count;
                const std::uint64_t first = total - count;
                RetainedSeries& r = retained_series_[f.name];
                if (!r.from_retention) {
                    if (f.updates != r.applied_updates && count > 0 && f.dtype == DType::f32 &&
                        f.payload_bytes >= count * sizeof(float)) {
                        r.applied_updates = f.updates;
                        SeriesCorrections corrections;
                        std::size_t tail_offset = 0;
                        merge_retained_series(r, first, reinterpret_cast<const float*>(f.data), f.series_steps.data(),
                                              count, true, &corrections, &tail_offset);
                        if (!account_replay_archive()) {
                            retained_series_.erase(f.name);
                            account_replay_archive();
                            continue;
                        }
                        if (options_.history && !f.retained) {
                            const std::size_t n = std::min(r.values.size(), r.steps.size());
                            std::optional<std::size_t> backfill_from;
                            const EpochTail pre_tail = epoch_tail_of(r.steps, tail_offset);
                            if (pre_tail.last_step && pre_tail.distinct_steps > 0) {
                                const std::string id = make_catalog_id(CatalogKind::live, f.name);
                                const std::size_t need =
                                    will_clear_history
                                        ? pre_tail.distinct_steps
                                        : options_.history->series_refill_steps(id, pre_tail.distinct_steps,
                                                                                *pre_tail.last_step);
                                if (need > 0)
                                    backfill_from =
                                        backfill_start_of(r.steps, tail_offset, pre_tail.epoch_offset, need);
                            }
                            const std::size_t slice_start = backfill_from.value_or(tail_offset);
                            if (slice_start < n || !corrections.values.empty()) {
                                TensorResult sliced = make_f32_slice(r.values.data() + slice_start, n - slice_start);
                                if (!sliced.error) {
                                    SeriesKeepWork work;
                                    work.name = f.name;
                                    work.kind = f.kind;
                                    work.values = std::move(sliced.tensor);
                                    work.steps.assign(r.steps.begin() + static_cast<std::ptrdiff_t>(slice_start),
                                                      r.steps.begin() + static_cast<std::ptrdiff_t>(n));
                                    work.offset = tail_offset - slice_start;
                                    if (backfill_from) work.backfill_from = 0;
                                    work.corrections = std::move(corrections);
                                    series_work.push_back(std::move(work));
                                    keeps = true;
                                }
                            }
                        }
                    } else if (!f.retained) {
                        schedule_retained_refill(f.name, f.kind, r, will_clear_history, &series_work);
                    }
                } else {
                    if (count > 0 && first < r.first && f.dtype == DType::f32 &&
                        f.payload_bytes >= count * sizeof(float)) {
                        const std::size_t prefix_count =
                            std::min<std::size_t>(count, static_cast<std::size_t>(r.first - first));
                        merge_retained_series(r, first, reinterpret_cast<const float*>(f.data), f.series_steps.data(),
                                              prefix_count, false, nullptr, nullptr);
                        if (!account_replay_archive()) {
                            retained_series_.erase(f.name);
                            account_replay_archive();
                            continue;
                        }
                    }
                    if (!f.retained) schedule_retained_refill(f.name, f.kind, r, will_clear_history, &series_work);
                }
                if (v.copied_updates == f.updates) continue;
            } else {
                const bool series = f.kind == CALIPER_LIVE_KIND_SERIES || f.kind == CALIPER_LIVE_KIND_HISTOGRAM;
                const bool held = options_.run_held ? options_.run_held() : publication_.ended;
                const std::optional<std::int64_t> run_step = options_.run_step ? options_.run_step() : std::nullopt;
                if (series && held && run_step && !f.step && v.step && *v.step + 1 == *run_step) v.step = run_step;
                std::optional<std::int64_t> history_step = v.step;
                // One value per optimizer step has series indices 0 through step-1. Its last value
                // belongs at the held step even after a delayed snapshot, without changing copy_step.
                if (f.kind == CALIPER_LIVE_KIND_SERIES && held && run_step && v.step && f.has_payload &&
                    f.shape.size() == 1 && f.shape[0] == *run_step &&
                    (!f.step || *v.step + 1 == *run_step) && *v.step <= *run_step) {
                    history_step = run_step;
                }
                needs_history = series && options_.history && history_step && !f.retained &&
                    options_.history->window(make_catalog_id(CatalogKind::live, f.name), *history_step, *history_step).empty();
                if (!f.has_payload || !f.data || (v.copied_updates == f.updates && !needs_history)) continue;
                keeps = options_.history && history_step.has_value();
                if (keeps && !f.retained && !probe_replay) steps[f.name] = *history_step;
            }
            const bool wanted = keeps || t < v.wanted_until;
            if (!wanted && v.generation != 0 && t - v.copied_at < options_.idle_copy_ns) continue;
            if (const bool too_large = v.bytes > options_.max_view_bytes; too_large != v.copy_too_large) {
                v.copy_too_large = too_large;
                ++served_version_;
            }
            if (v.copy_too_large) continue;
            to_copy.push_back(&f);
        }
        for (auto& [sname, r] : retained_series_) {
            if (!checked_retained.count(sname))
                schedule_retained_refill(sname, CALIPER_LIVE_KIND_SERIES, r, will_clear_history, &series_work);
        }
    }
    if (new_attachment && options_.history && options_.history->run().empty()) options_.history->clear();
    // The copies, outside the lock: the payloads stay claimed until the next poll.
    std::vector<std::pair<const ViewFrame*, TensorData>> made;
    for (const ViewFrame* f : to_copy) {
        TensorResult r = copy_payload(*f);
        if (r.error) continue;
        made.emplace_back(f, std::move(r.tensor));
    }
    if (!made.empty() || !series_work.empty()) keep_steps(made, steps, series_work);
    const bool probe_changed = refill_probe_history(new_attachment);
    if (made.empty() && series_work.empty() && !probe_changed && !probe_history_.active) return;
    std::lock_guard<std::mutex> lock(mutex_);
    std::set<std::string> bumped;
    for (auto& [f, tensor] : made) {
        const auto it = views_.find(f->name);
        if (it == views_.end()) continue;
        View& v = it->second;
        v.copy = std::move(tensor);
        v.copy_step = v.step;
        v.generation = next_generation_++;
        ++served_version_;
        v.copied_updates = f->updates;
        v.copied_at = t;
        ++copies_;
        bumped.insert(f->name);
    }
    if (!under_pressure && (probe_changed || probe_history_.active)) publish_probe_view(probe_changed);
    for (const SeriesKeepWork& work : series_work) {
        if (!bumped.insert(work.name).second) continue;
        const auto it = views_.find(work.name);
        if (it == views_.end()) continue;
        it->second.generation = next_generation_++;
        ++served_version_;
    }
}

CatalogEntry LiveCatalog::entry_of(const View& v) const {
    CatalogEntry e;
    e.kind = CatalogKind::live;
    e.name = v.name;
    e.id = make_catalog_id(e.kind, v.name);
    e.title = v.name;
    e.origin.session = catalog_detail::origin_value(session_);
    e.origin.view = catalog_detail::origin_value(v.name);
    if (const char* type = view_type_of(v.kind)) e.origin.view_type = type;
    if (v.has_payload) {
        e.dtype = catalog_dtype_of(v.dtype);
        e.shape = v.shape;
        e.bytes = v.bytes;
    }
    e.rate_hz = v.rate_hz;
    if (!v.note.empty()) e.warnings.push_back(v.note);
    e.wire = true;
    e.updated_at = v.updated_at;
    return e;
}

CatalogListResult LiveCatalog::list(const CatalogFilter& filter) {
    if (filter.kind && *filter.kind != CatalogKind::live) return {};
    std::vector<CatalogEntry> all;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& kv : views_)   // by name, so by id
            if (catalog_detail::is_catalog_name(kv.first)) all.push_back(entry_of(kv.second));
    }
    return catalog_detail::filter_entries(all, filter);
}

CatalogDescribeResult LiveCatalog::describe(const std::string& id) {
    CatalogDescribeResult out;
    const std::optional<std::string> name = view_name(id);
    if (!name) return out;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = views_.find(*name);
    if (it != views_.end()) out.entry = entry_of(it->second);
    return out;
}

LiveCatalog::ViewCopy LiveCatalog::copy_of(const View& v) {
    return {v.name, v.copy, v.generation, v.copy_step, v.has_payload, v.copy_too_large, v.readable, v.bytes};
}

std::string LiveCatalog::no_copy(const ViewCopy* v, bool attached, const std::optional<std::string>& name,
                                 const std::string& id) const {
    if (!attached) return "No live session is attached.";
    if (!v) return "The live session has no view " + (name ? *name : id) + ".";
    if (v->copy.valid()) return {};
    if (!v->has_payload) return "The live view " + v->name + " has published nothing yet.";
    if (v->copy_too_large)
        return "The live view " + v->name + "'s snapshot of " + std::to_string(v->bytes) +
               " bytes is past the copy limit of " + std::to_string(options_.max_view_bytes) + " bytes.";
    if (!v->readable) return "The live view " + v->name + "'s snapshot is not readable on the CPU.";
    return "The live view " + v->name + "'s snapshot is copied at the next frame.";
}

// The view of `id` with its newest copy, marked as wanted; false with *why
// (a resolve.unavailable message) when there is no copy to give.
bool LiveCatalog::find_copy(const std::string& id, View* out, std::string* why) {
    const std::optional<std::string> name = view_name(id);
    std::lock_guard<std::mutex> lock(mutex_);
    if (!attached_) {
        *why = no_copy(nullptr, false, name, id);
        return false;
    }
    const auto it = name ? views_.find(*name) : views_.end();
    if (it != views_.end()) it->second.wanted_until = now() + options_.wanted_ns;
    const ViewCopy copy = it == views_.end() ? ViewCopy{} : copy_of(it->second);
    *why = no_copy(it == views_.end() ? nullptr : &copy, true, name, id);
    if (!why->empty()) return false;
    *out = it->second;
    return true;
}

CatalogSampleResult LiveCatalog::sample(const std::string& id, const CatalogSampleRequest& request) {
    CatalogSampleResult out;
    View v;
    std::string why;
    if (!find_copy(id, &v, &why)) {
        bool known = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const std::optional<std::string> name = view_name(id);
            known = attached_ && name && views_.count(*name);
        }
        out.error = Error(known ? caliper_codes::kCatalogNoData : caliper_codes::kCatalogNotFound, why, "id");
        return out;
    }
    const TensorData& t = v.copy;
    TensorSampleResult s = sample_tensor(catalog_dtype_of(t.dtype()), t.shape(), t.data(),
                                         static_cast<std::size_t>(t.nbytes()), request.start, request.count);
    if (s.error) {
        out.error = std::move(s.error);
        return out;
    }
    out.sample.id = id;
    out.sample.kind = CatalogKind::live;
    out.sample.dtype = catalog_dtype_of(t.dtype());
    out.sample.shape = t.shape();
    out.sample.stats = std::move(s.stats);
    out.sample.slice = std::move(s.slice);
    return out;
}

std::uint64_t LiveCatalog::revision() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return revision_;
}

std::uint64_t LiveCatalog::generation(const std::string& id) {
    const std::optional<std::string> name = view_name(id);
    if (!name) return 0;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = views_.find(*name);
    if (it == views_.end()) return 0;
    it->second.wanted_until = now() + options_.wanted_ns;
    return it->second.generation;
}

ServedData LiveCatalog::serve(const ViewCopy* view, bool attached, const LivePublicationState& publication,
                              const std::optional<std::string>& name, const std::string& id,
                              const ServedRequest& request) const {
    ServedData out;
    if (std::string why = no_copy(view, attached, name, id); !why.empty()) {
        const bool pending_view = view && !view->copy_too_large && (!view->has_payload || view->readable);
        constexpr std::string_view program_prefix = "program.";
        const bool program = name && name->rfind(program_prefix, 0) == 0;
        const bool stopped = program && publication.stopped_programs.count(name->substr(program_prefix.size()));
        const bool pending_announcement = !view && name && (publication.announcing || (attached && program));
        const bool pending = !publication.ended && !stopped && ((attached && pending_view) || pending_announcement);
        if (pending && pending_announcement && publication.announcing)
            why = "The live session has not announced the view " + *name + " yet.";
        out.error = Error(pending ? caliper_codes::kResolveWaiting : caliper_codes::kResolveUnavailable, why);
        return out;
    }
    if (view->copy.nbytes() > request.max_bytes) {
        out.error = Error(caliper_codes::kResolveTooLarge, "The live view " + view->name + "'s snapshot of " +
                                                               std::to_string(view->copy.nbytes()) + " bytes is past the limit of " +
                                                               std::to_string(request.max_bytes) + " bytes.");
        return out;
    }
    out.tensor = view->copy;
    out.generation = view->generation;
    out.step = view->copy_step;
    return out;
}

ServedData LiveCatalog::read(const std::string& id, const ServedRequest& request) {
    const std::optional<std::string> name = view_name(id);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = name ? views_.find(*name) : views_.end();
    if (it == views_.end()) return serve(nullptr, attached_, publication_, name, id, request);
    if (attached_) it->second.wanted_until = now() + options_.wanted_ns;
    const ViewCopy copy = copy_of(it->second);
    return serve(&copy, attached_, publication_, name, id, request);
}

void LiveCatalog::mark_read(const std::set<std::string>& names) {
    if (names.empty()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    const std::uint64_t until = now() + options_.wanted_ns;
    for (const std::string& name : names)
        if (const auto it = views_.find(name); it != views_.end()) it->second.wanted_until = until;
}

// One frame's reads of the catalog's served state (served_set). It holds the catalog through the
// frame, which keeps the catalog's shared pointer while it reads the set.
class LiveCatalog::Set final : public ServedSet {
public:
    Set(LiveCatalog& catalog, std::shared_ptr<const ServedState> state)
        : catalog_(catalog), state_(std::move(state)) {}
    ~Set() override { catalog_.mark_read(read_); }
    Set(const Set&) = delete;
    Set& operator=(const Set&) = delete;

    std::uint64_t generation(const std::string& id) override {
        const std::optional<std::string> name = view_name(id);
        const auto it = name ? state_->views.find(*name) : state_->views.end();
        if (it == state_->views.end()) return 0;
        read_.insert(*name);
        return it->second->generation;
    }
    ServedData read(const std::string& id, const ServedRequest& request) override {
        const std::optional<std::string> name = view_name(id);
        const auto it = name ? state_->views.find(*name) : state_->views.end();
        const bool found = it != state_->views.end();
        if (found && state_->attached) read_.insert(*name);
        return catalog_.serve(found ? it->second.get() : nullptr, state_->attached, state_->publication, name, id,
                              request);
    }

private:
    LiveCatalog& catalog_;
    std::shared_ptr<const ServedState> state_;
    std::set<std::string> read_;   // the views this set served, marked as read at its end
};

std::shared_ptr<const LiveCatalog::ServedState> LiveCatalog::served_state() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (served_ && served_built_ == served_version_) return served_;
    // A view, the attachment or the publication changed: a new state, which keeps the entry of
    // every view whose served fields did not change.
    auto next = std::make_shared<ServedState>();
    next->attached = attached_;
    next->publication = publication_;
    for (const auto& [name, view] : views_) {
        std::shared_ptr<const ViewCopy> entry;
        if (served_)
            if (const auto old = served_->views.find(name); old != served_->views.end()) {
                const ViewCopy& c = *old->second;
                if (c.generation == view.generation && c.copy_step == view.copy_step &&
                    c.has_payload == view.has_payload && c.copy_too_large == view.copy_too_large &&
                    c.readable == view.readable && c.bytes == view.bytes)
                    entry = old->second;
            }
        next->views.emplace_hint(next->views.end(), name, entry ? entry : std::make_shared<const ViewCopy>(copy_of(view)));
    }
    served_ = std::move(next);
    served_built_ = served_version_;
    return served_;
}

std::unique_ptr<ServedSet> LiveCatalog::served_set() { return std::make_unique<Set>(*this, served_state()); }

void LiveCatalog::push_clamped_cursor_event(const caliper_builder::CursorState& before,
                                            const caliper_builder::CursorState& after) {
    // A held cursor that fell out of every source moved to the first kept
    // step: one `cursor` event says so (design/instrument-interface.md,
    // Cursor Events). A live cursor's moves add no event.
    if (before.live || after.live || after.step == before.step || !options_.events) return;
    caliper_builder::Event e;
    e.kind = caliper_builder::EventKind::cursor;
    e.origin = "script";
    e.fields = {{"change", "clamped"},      {"step", after.step},       {"first", after.first},
                {"latest", after.latest},   {"playing", after.playing}, {"speed", after.speed}};
    options_.events->push(std::move(e));
}

void LiveCatalog::keep_steps(const std::vector<std::pair<const ViewFrame*, TensorData>>& made,
                             const std::map<std::string, std::int64_t>& steps,
                             const std::vector<SeriesKeepWork>& series_work) {
    if (!options_.history || (steps.empty() && series_work.empty())) return;
    const caliper_builder::CursorState before = options_.history->cursor();
    for (const SeriesKeepWork& work : series_work) {
        const std::string id = caliper_builder::make_catalog_id(caliper_builder::CatalogKind::live, work.name);
        options_.history->append_view(id, work.steps, work.values, work.offset, work.kind, work.corrections,
                                      work.backfill_from);
    }
    for (const auto& [f, tensor] : made) {
        const auto step = steps.find(f->name);
        if (step == steps.end()) continue;
        const std::string id = caliper_builder::make_catalog_id(caliper_builder::CatalogKind::live, f->name);
        options_.history->append_view(id, step->second, tensor, f->kind == CALIPER_LIVE_KIND_SERIES, f->kind, f->dims);
    }
    push_clamped_cursor_event(before, options_.history->cursor());
}

std::optional<std::int64_t> LiveCatalog::step(const std::string& id) const {
    const std::optional<std::string> name = view_name(id);
    const std::string key = name ? *name : id;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = views_.find(key);
    if (it == views_.end()) return std::nullopt;
    return it->second.step;
}

std::uint64_t LiveCatalog::copies() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return copies_;
}

std::vector<std::string> LiveCatalog::dim_names(const std::string& id) const {
    const std::optional<std::string> name = view_name(id);
    if (!name) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = views_.find(*name);
    if (it == views_.end() || !it->second.has_payload) return {};
    return it->second.dims;
}

}  // namespace caliper_host
