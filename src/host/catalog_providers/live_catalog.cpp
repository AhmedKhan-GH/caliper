#include "catalog_providers/live_catalog.h"

#include "../../builder/load_log.h"
#include "../../builder/session/retained_evaluation.h"
#include <caliper_builder/session/evaluation_scope.h>
#include <cmath>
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
        case CALIPER_LIVE_KIND_AUDIO: return "audio";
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
    if (f.sample_rate_hz > 0) out.tensor.set_sample_rate_hz(f.sample_rate_hz);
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
        case CALIPER_LIVE_KIND_AUDIO: {
            if (v.audio_sample_rate < CALIPER_NET_AUDIO_MIN_RATE_HZ ||
                v.audio_sample_rate > CALIPER_NET_AUDIO_MAX_RATE_HZ || v.audio_frames < 1 ||
                (v.audio_channels != 1 && v.audio_channels != 2) ||
                v.audio_samples.size() !=
                    static_cast<std::size_t>(v.audio_frames) * static_cast<std::size_t>(v.audio_channels))
                return f;
            f.has_payload = true;
            f.dtype = DType::f32;
            f.shape = {v.audio_frames, v.audio_channels};
            f.data = reinterpret_cast<const std::uint8_t*>(v.audio_samples.data());
            f.payload_bytes = v.audio_samples.size() * sizeof(float);
            f.sample_rate_hz = v.audio_sample_rate;
            return f;
        }
        default: return f;
    }
}

using Delivery = caliper_live::EvaluationEvent;

struct EvaluationHeader {
    std::string id;
    std::optional<std::int64_t> step;
    bool paired = false;
};

// The data section can be unaligned and the enclosing snapshot can have
// failed validation. Read only the bounded header, independent of its shape.
EvaluationHeader evaluation_header(const std::uint8_t* data, std::size_t size) {
    if (!data || size < sizeof(float)) return {};
    const auto at = [data](std::size_t i) {
        float value;
        std::memcpy(&value, data + i * sizeof(value), sizeof(value));
        return value;
    };
    const float n = at(0);
    if (!std::isfinite(n) || n < 1 || n > CALIPER_NET_MAX_META_BYTES || n != std::floor(n) ||
        static_cast<std::size_t>(n) >= size / sizeof(float)) return {};
    std::string text(static_cast<std::size_t>(n), ' ');
    for (std::size_t i = 0; i < text.size(); ++i) {
        const float value = at(i + 1);
        if (!std::isfinite(value) || value < 0 || value > 255 || value != std::floor(value)) return {};
        text[i] = static_cast<char>(static_cast<unsigned char>(value));
    }
    caliper_net::Json root;
    if (!caliper_net::Json::parse(text.data(), text.size(), &root, nullptr)) return {};
    const auto* id = root.find("id");
    if (!id || !id->is_string() || id->as_string().size() != 32 ||
        id->as_string().find_first_not_of("0123456789abcdef") != std::string::npos) return {};
    EvaluationHeader h;
    h.id = id->as_string();
    std::int64_t step;
    if (const auto* v = root.find("step"); v && v->get_i64(&step)) h.step = step;
    if (const auto* views = root.find("views"); views && views->is_array())
        for (const auto& role : views->items())
            if (role.is_array() && role.size() && role.at(0).as_string() == "occlusion") h.paired = true;
    return h;
}

bool owned_frame(const std::string& name) {
    return name.rfind("eval.own1.", 0) == 0 || name.rfind("eval.owned.", 0) == 0;
}

// Both aliases carry the same full result. Once the pen claims its lane,
// only its accepted publication can advance history. A cursor lookup also
// finds the claim after Clear or tab close, when no live pair remains.
bool pen_retains(const StepHistory& history, const std::string& name, bool paired) {
    const auto lane = name.substr(name.rfind('.') + 1);
    const auto catalog = std::string(kOwnedSingleEvalPrefix) + lane;
    // A current request can receive a malformed result without occlusion.
    // Ordinary full frames still supply the two-request legacy controller.
    if (paired) return AcceptedEvaluations::select(history, catalog, -1).has_value();
    return AcceptedEvaluations::select(history, catalog, std::nullopt).has_value();
}

struct Watch final : EvaluationWatch, caliper_live::EvaluationControl {
    mutable std::mutex mutex;
    EvaluationOutcome outcome;
    std::string id, attachment, panel;
    bool retired = false, confirmed = false;

    EvaluationOutcome read() const override {
        std::lock_guard<std::mutex> lock(mutex);
        auto copy = outcome;
        if (!confirmed || retired || !copy.error.empty()) copy.frame = {};
        return copy;
    }
    void retire() override {
        std::lock_guard<std::mutex> lock(mutex);
        retired = true;
        outcome.frame = {};
    }
    bool active() const override {
        std::lock_guard<std::mutex> lock(mutex);
        return !retired;
    }
    // A rejected watch needs no further delivery after the control ends.
    // Its owner still holds it through the original command poll.
    bool needs_registration() const {
        std::lock_guard<std::mutex> lock(mutex);
        return !retired && (outcome.error.empty() || !outcome.terminal);
    }
    bool waiting(std::uint64_t connection) const {  // caller holds mutex
        return !retired && connection == outcome.connection && !outcome.request_id &&
               outcome.error.empty() && !outcome.terminal;
    }
    bool can_issue(std::uint64_t connection) const override {
        std::lock_guard<std::mutex> lock(mutex);
        return waiting(connection);
    }
    bool issue(std::uint64_t connection, std::uint32_t request, const std::function<bool()>& send) override {
        std::lock_guard<std::mutex> lock(mutex);
        if (!waiting(connection) || !send()) return false;
        outcome.request_id = request;
        return true;
    }
    void reject(const std::string& why) {  // caller holds mutex
        if (outcome.error.empty()) outcome.error = why;
        outcome.frame = {};
    }
    void finish(bool success, const std::string& message) override {
        std::lock_guard<std::mutex> lock(mutex);
        if (outcome.terminal) return;
        outcome.terminal = success;
        if (!success) reject(message.empty() ? "The evaluation failed." : message);
        else if (!outcome.sub) reject("The model did not offer the evaluation.");
    }
    void bind(const Delivery& e) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!outcome.error.empty() || retired) return;
        if (e.kind == Delivery::Removed || e.kind == Delivery::Refused || e.kind == Delivery::Broken ||
            (outcome.sub && (outcome.sub != e.sub || outcome.view != e.view))) {
            reject("The evaluation subscription ended.");
            return;
        }
        outcome.view = e.view;
        outcome.sub = e.sub;
        confirmed = e.kind == Delivery::Open;
    }
};

}  // namespace

// One attachment. The receiver serializes offer changes with admission.
// Never keep a section, a slot or a borrowed pointer in a route.
struct LiveCatalog::Evaluations {
    std::mutex mutex;
    std::string run;
    std::uint64_t connection = 0;
    bool supported = false;
    std::map<std::string, Delivery> offers;
    std::map<std::string, std::weak_ptr<Watch>> watches;

    std::shared_ptr<Watch> find(const std::string& name) const {
        const auto it = watches.find(name);
        return it == watches.end() ? nullptr : it->second.lock();
    }

    void update(const Delivery& e) {
        std::lock_guard<std::mutex> lock(mutex);
        if (e.kind == Delivery::Connection) {
            if (connection == e.connection && supported == e.supported) return;
            if (connection != e.connection || !e.supported) {
                for (auto& pair : watches) {
                    if (auto w = pair.second.lock()) {
                        std::lock_guard<std::mutex> guard(w->mutex);
                        w->reject(connection != e.connection ? "The evaluation connection closed."
                                                            : kLiveEvaluationUnsupported);
                        if (connection != e.connection && !w->outcome.terminal) w->outcome.terminal = false;
                    }
                }
                watches.clear();
            }
            if (connection != e.connection) offers.clear();
            connection = e.connection;
            supported = e.supported;
            return;
        }
        if (!connection || connection != e.connection) return;
        const auto it = offers.find(e.name);
        if (it == offers.end() && offers.size() >= CALIPER_NET_MAX_VIEWS) return;
        if (e.kind != Delivery::Pending && (it == offers.end() || it->second.view != e.view ||
                                        it->second.sub != e.sub)) return;
        if (auto w = find(e.name)) w->bind(e);
        if (e.kind == Delivery::Removed) offers.erase(it);
        else offers.insert_or_assign(e.name, e);
    }

    EvaluationRoute route(const std::string& name) {
        // A slot can become free without a new offer. Check the same bound
        // for the page's admission probe and for registration under this lock.
        for (auto it = watches.begin(); it != watches.end();) {
            const auto w = it->second.lock();
            if (!w || !w->needs_registration()) it = watches.erase(it);
            else ++it;
        }
        const auto it = offers.find(name);
        const bool absent = it == offers.end();
        const bool available = absent ? offers.size() < CALIPER_NET_MAX_VIEWS :
                                        it->second.kind != Delivery::Refused;
        // Fresh demand can use an absent or broken offer. Only a confirmed
        // subscription is evidence of recovery for a failed request.
        const auto revision = !absent && it->second.kind == Delivery::Open ? it->second.sub : 0;
        const bool room = !watches.count(name) && watches.size() < caliper_live::kMaxInterpretations;
        return {supported, supported && available && room, connection, revision};
    }
};

void LiveCatalog::connect_evaluations(caliper_live::Retention& sink, const std::string& run) {
    auto records = std::make_shared<Evaluations>();
    records->run = run;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        evaluations_ = records;
    }
    sink.evaluation_control = [records](const std::string& name, const std::string& id) {
        std::lock_guard<std::mutex> lock(records->mutex);
        const auto w = records->find(name);
        return w && w->id == id && w->can_issue(records->connection) ? w : nullptr;
    };
    sink.evaluation = [this, records](const Delivery& e) {
        if (e.kind != Delivery::Packet) {
            records->update(e);
            return true;
        }
        const auto start = caliper_load::now();
        if (!e.data || e.data->encoding != CALIPER_NET_ENCODING_RAW || e.data->dtype != CALIPER_NET_DTYPE_F32)
            return false;
        const auto h = evaluation_header(e.data->data, e.data->size);
        if (h.id.empty()) return false;
        std::shared_ptr<Watch> watch;
        {
            std::lock_guard<std::mutex> lock(records->mutex);
            const auto it = records->offers.find(e.name);
            if (e.connection != records->connection || it == records->offers.end() ||
                it->second.view != e.view || it->second.sub != e.sub) return true;
            watch = records->find(e.name);
        }
        const bool match = watch && watch->id == h.id;
        TensorData frame;
        if (e.snapshot && (match || e.snapshot->step != INT64_MIN))
            frame = retain_snapshot(e.name, *e.snapshot);
        if (!match) return true;
        std::lock_guard<std::mutex> lock(watch->mutex);
        auto& out = watch->outcome;
        if (watch->retired || !out.request_id || !out.error.empty() || out.frame.valid()) return true;
        out.seq = e.seq;
        out.received_ns = caliper_load::now();
        if (!e.snapshot || !frame.valid() || !h.paired || !h.step ||
            (e.snapshot->step != INT64_MIN && *h.step != e.snapshot->step)) {
            watch->reject("The model result was lost or invalid.");
            return true;
        }
        if (e.snapshot->step != INT64_MIN) out.stamp = e.snapshot->step;
        out.frame = std::move(frame);
        if (caliper_load::file) caliper_load::record("pen.receiver", h.id, start, out.received_ns, *h.step);
        return true;
    };
}

EvaluationRoute LiveCatalog::route(const std::string& lane) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!evaluations_) return {};
    std::lock_guard<std::mutex> guard(evaluations_->mutex);
    return evaluations_->route("eval.own1." + lane);
}

std::shared_ptr<EvaluationWatch> LiveCatalog::watch(const CommandInvocation& inv) {
    if (inv.name != "run.eval" || inv.evaluation_owner.empty() || inv.source_panel.empty() ||
        inv.evaluation_attachment.empty() || inv.evaluation_id.empty() || !inv.args.contains("expand") ||
        !inv.args.contains("reply") || inv.args.at("reply") != "full") return {};
    const auto name = "eval.own1." + evaluation_lane(inv.evaluation_owner, inv.args.value("key", std::string()), false);
    std::lock_guard<std::mutex> lock(mutex_);
    if (!evaluations_) return {};
    auto& r = *evaluations_;
    std::lock_guard<std::mutex> guard(r.mutex);
    const std::string suffix = "/" + std::to_string(r.connection);
    if (inv.evaluation_run != r.run || !r.route(name).available ||
        inv.evaluation_attachment.size() < suffix.size() ||
        inv.evaluation_attachment.compare(inv.evaluation_attachment.size() - suffix.size(), suffix.size(), suffix))
        return {};
    auto w = std::make_shared<Watch>();
    w->id = inv.evaluation_id;
    w->panel = inv.source_panel;
    w->attachment = inv.evaluation_attachment;
    w->outcome.connection = r.connection;
    const auto it = r.offers.find(name);
    if (it != r.offers.end() && it->second.kind != Delivery::Broken) w->bind(it->second);
    r.watches[name] = w;
    return w;
}

bool LiveCatalog::admits(const CommandInvocation& inv, const std::string& lane) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!evaluations_) return false;
    auto& r = *evaluations_;
    std::lock_guard<std::mutex> guard(r.mutex);
    const auto w = r.find("eval.own1." + lane);
    return w && r.run == inv.evaluation_run && w->id == inv.evaluation_id && w->panel == inv.source_panel &&
           w->attachment == inv.evaluation_attachment && w->can_issue(r.connection);
}

LiveCatalog::LiveCatalog() : LiveCatalog(Options{}) {}
LiveCatalog::LiveCatalog(Options options) : options_(std::move(options)) {}

std::uint64_t LiveCatalog::now() const {
    if (options_.clock) return options_.clock();
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
}

namespace {
constexpr char kProbeLogits[] = "probe.class_separation.logits";
constexpr char kProbeCatalog[] = "live:probe.class_separation.logits";
}  // namespace

void LiveCatalog::reset_probe() {
    std::lock_guard<std::mutex> lock(mutex_);
    probe_ = {};
    if (options_.history) options_.history->reserve_frames(kProbeCatalog, 0);
}

void LiveCatalog::set_probe_offer(const std::string& session, std::optional<std::size_t> rows,
                                  const std::map<std::string, std::uint64_t>& series_ids) {
    if (!options_.history) return;
    auto ids = caliper_live::probe_history_offer_ids(series_ids, rows);
    std::lock_guard<std::mutex> lock(mutex_);
    if (session == probe_.session && ids == probe_.ids) return;
    // An offer with different identities cannot complete an earlier matrix.
    // Withdrawal alone leaves the last live result intact.
    if ((!probe_.session.empty() && session != probe_.session) || (!ids.empty() && !probe_.ids.empty()))
        options_.history->forget_view(kProbeCatalog);
    probe_ = {};
    options_.history->reserve_frames(kProbeCatalog, 0);
    probe_.session = session;
    probe_.ids = std::move(ids);
    probe_.epoch = options_.history->epoch();
}

void LiveCatalog::retain_column(const std::string& session, const std::string& name, std::uint64_t id,
                                std::uint64_t start, const std::vector<float>& values,
                                const std::vector<std::int64_t>& steps) {
    const auto column = caliper_live::probe_history_column(name);
    if (!options_.history || !column || values.empty() || values.size() != steps.size() ||
        values.size() > std::numeric_limits<std::uint64_t>::max() - start) return;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto offered = probe_.ids.find(name);
    if (session != probe_.session || offered == probe_.ids.end() || offered->second != id || probe_.rejected) return;
    auto& history = *options_.history;
    const auto epoch = history.epoch();
    if (epoch != probe_.epoch) {
        probe_.pending.clear();
        history.reserve_frames(kProbeCatalog, 0);
        probe_.epoch = epoch;
    }
    constexpr auto classes = caliper_live::kProbeClasses;
    const auto rows = column->rows;
    const auto bytes = rows * classes * sizeof(float);
    std::map<std::int64_t, TensorData> ready;
    auto reject = [&] {
        probe_.rejected = true;
        probe_.pending.clear();
        history.reserve_frames(kProbeCatalog, 0);
    };
    for (std::size_t at = 0; at < values.size();) {
        const auto index = start + at;
        const auto sequence = index / rows;
        const auto row = static_cast<std::size_t>(index % rows);
        const auto count = std::min(rows - row, values.size() - at);
        const auto step = steps[at];
        const auto* data = values.data() + at;
        at += count;
        if (sequence < probe_.first || step == INT64_MIN ||
            !std::all_of(steps.begin() + at - count, steps.begin() + at,
                         [step](auto stamp) { return stamp == step; })) continue;
        auto it = probe_.pending.find(sequence);
        if (it == probe_.pending.end()) {
            if (row != 0) continue;  // The producer dropped the beginning of this frame.
            if (!history.reserve_frames(kProbeCatalog, (probe_.pending.size() + ready.size() + 1) * bytes)) return reject();
            auto tensor = TensorData::allocate(DType::f32, {static_cast<std::int64_t>(rows), classes});
            if (tensor.error) return reject();
            it = probe_.pending.emplace(sequence, PartialFrame{step, std::move(tensor.tensor)}).first;
        }
        auto& frame = it->second;
        auto& filled = frame.filled[column->column];
        if (frame.step != step || row > filled) continue;
        auto* out = reinterpret_cast<float*>(frame.logits.mutable_data());
        for (std::size_t i = 0; i < count; ++i)
            out[(row + i) * classes + column->column] = data[i];
        filled = std::max(filled, row + count);
        if (std::all_of(frame.filled.begin(), frame.filled.end(), [rows](auto n) { return n == rows; })) {
            ready[step] = std::move(frame.logits);
            // Columns arrive in index order. No earlier gap can now be completed.
            probe_.first = sequence + 1;
            probe_.pending.erase(probe_.pending.begin(), std::next(it));
        }
    }
    if (ready.empty()) return;
    history.refill_view(kProbeCatalog, CALIPER_LIVE_KIND_HEATMAP, ready, probe_.pending.size() * bytes);
    // A late prefix changes the window even when the ordinary snapshot
    // already shows the last step. Invalidate the served panel in that case.
    if (auto current = views_.find(kProbeLogits); current != views_.end() && current->second.copy.valid()) {
        current->second.generation = next_generation_++;
        ++served_version_;
    }
}

void LiveCatalog::refresh_probe() {
    if (!options_.history || probe_.ids.empty()) return;
    auto found = views_.find(kProbeLogits);
    if (found == views_.end()) return;
    auto& view = found->second;
    view.history_note = probe_.rejected || !probe_.pending.empty()
        ? "Complete probe history is unavailable. The chart shows the available steps." : "";
    if (probe_.rejected) return;
    const auto latest = options_.history->at(kProbeCatalog, INT64_MAX);
    if (!latest) return;
    if (view.copy.valid() && view.copy_step && *view.copy_step >= latest->first && view.has_payload) return;
    // A late viewer can receive the archived columns before its first snapshot.
    // The ordinary snapshot path remains independent of the column offer.
    if (!view.has_payload || view.shape != latest->second.shape()) ++revision_;
    view.step = view.copy_step = latest->first;
    view.copy = latest->second;
    view.shape = view.copy.shape();
    view.dtype = view.copy.dtype();
    view.bytes = view.copy.nbytes();
    view.has_payload = view.readable = true;
    view.generation = next_generation_++;
    ++served_version_;
}

TensorData LiveCatalog::retain_snapshot(const std::string& name, const caliper_live::Snapshot& snapshot) {
    if (!snapshot.host_base || snapshot.ndim < 0 || snapshot.ndim > 4) return {};
    const bool owned = owned_frame(name);
    if (!owned && (!options_.history || snapshot.step == INT64_MIN)) return {};
    if (snapshot.kind == CALIPER_LIVE_KIND_AUDIO) {
        if (snapshot.dtype != CALIPER_DT_F32 || snapshot.ndim != 2 || snapshot.shape[0] < 1 ||
            snapshot.shape[0] > static_cast<std::int64_t>(CALIPER_NET_AUDIO_MAX_FRAMES) ||
            snapshot.shape[1] < 1 ||
            snapshot.shape[1] > static_cast<std::int64_t>(CALIPER_NET_AUDIO_MAX_CHANNELS) ||
            snapshot.sample_rate < CALIPER_NET_AUDIO_MIN_RATE_HZ ||
            snapshot.sample_rate > CALIPER_NET_AUDIO_MAX_RATE_HZ)
            return {};
    }
    ViewFrame f;
    f.name = name;
    f.kind = snapshot.kind;
    f.dtype = snapshot.dtype == CALIPER_DT_U8 ? DType::u8 : DType::f32;
    f.shape.assign(snapshot.shape, snapshot.shape + snapshot.ndim);
    f.data = static_cast<const std::uint8_t*>(snapshot.host_base) + snapshot.byte_offset;
    f.payload_bytes = snapshot.copied_bytes > 0 ? snapshot.copied_bytes : shape_bytes(f.dtype, f.shape);
    f.sample_rate_hz = snapshot.kind == CALIPER_LIVE_KIND_AUDIO ? snapshot.sample_rate : 0u;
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
    if (shape_bytes(f.dtype, f.shape) > options_.max_view_bytes) return {};
    auto copied = copy_payload(f);
    if (copied.error) return {};
    if (options_.history && snapshot.step != INT64_MIN) {
        if (owned) {
            const auto header = evaluation_header(f.data, f.payload_bytes);
            if (header.paired && header.step != snapshot.step) return {};
            if (pen_retains(*options_.history, name, header.paired)) return copied.tensor;
        }
        options_.history->append_view(make_catalog_id(CatalogKind::live, name), snapshot.step, copied.tensor,
                                       false, f.kind, f.dims);
    }
    return copied.tensor;
}

void LiveCatalog::restore() {
    if (!options_.history) return;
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
        f.sample_rate_hz = value.value.sample_rate_hz();
        f.updates = 1;
        f.step = value.step;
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

void LiveCatalog::update(CaliperCore* core, const std::string& session, LivePublicationState state) {
    if (!core) {
        if (options_.history && !options_.history->run().empty()) {
            std::lock_guard<std::mutex> lock(mutex_);
            state.ended = !state.announcing;
            set_publication(std::move(state));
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
    if (caliper_live::Source* src = caliper_live_stream(core)) {   // 3.2 draft: the views' cadence
        if (src->retains_history())
            for (auto& f : frames)
                f.retained = f.step.has_value() && f.kind != CALIPER_LIVE_KIND_SERIES &&
                             f.kind != CALIPER_LIVE_KIND_HISTOGRAM;
        for (auto& f : frames)
            if (f.kind == CALIPER_LIVE_KIND_SERIES && f.has_payload && !f.shape.empty() && f.shape[0] > 0) {
                const std::size_t count = static_cast<std::size_t>(f.shape[0]);
                const std::uint64_t total = f.series_total >= count ? f.series_total : count;
                src->series_steps(f.name, total - count, count, &f.series_steps);
            }
        const std::map<std::string, std::string> cadences = src->view_cadences();
        if (!cadences.empty())
            for (ViewFrame& f : frames)
                if (const auto it = cadences.find(f.name); it != cadences.end()) f.note = cadence_note(it->second);
    }
    apply(true, session, frames, std::move(state));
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
    const std::uint64_t t = now();
    std::vector<const ViewFrame*> to_copy;
    std::map<std::string, std::int64_t> steps;   // the step of each snapshot to keep, by view
    std::vector<std::pair<const ViewFrame*, std::shared_ptr<SeriesTrack>>> series;   // the stamped series to reconcile
    bool new_attachment = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        set_publication(std::move(state));
        if (!attached) {
            probe_ = {};
            if (options_.history) options_.history->reserve_frames(kProbeCatalog, 0);
            if (attached_ || !views_.empty()) {
                ++revision_;
                ++served_version_;
            }
            if (attached_ && options_.history && options_.history->run().empty()) options_.history->clear();
            views_.clear();
            attached_ = false;
            session_.clear();
            return;
        }
        // A new attachment clears the kept steps (Step History, Reset).
        new_attachment = !attached_ || session_ != session;
        if (new_attachment) {
            views_.clear();
            ++served_version_;
        }
        if (!attached_) ++revision_;
        attached_ = true;
        session_ = session;
        std::set<std::string> names;
        for (const ViewFrame& f : views) names.insert(f.name);
        for (auto it = views_.begin(); it != views_.end();) {
            if (!names.count(it->first) && !(publication_.ended && it->second.copy.valid())) {
                it = views_.erase(it);
                ++revision_;
                ++served_version_;
            } else {
                ++it;
            }
        }
        for (const ViewFrame& f : views) {
            auto [it, fresh] = views_.try_emplace(f.name);
            View& v = it->second;
            if (f.name == kProbeLogits && !probe_.ids.empty() && !f.has_payload && v.copy.valid()) continue;
            const auto served_fields = [](const View& x) { return std::make_tuple(x.has_payload, x.bytes, x.readable); };
            const auto served_before = served_fields(v);
            if (fresh) {
                v.name = f.name;
                ++revision_;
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
                    // An unstamped combined result is live only. Both aliases
                    // must preserve absence, even during a held checkpoint.
                    const auto header = owned_frame(f.name) ? evaluation_header(f.data, f.payload_bytes)
                                                           : EvaluationHeader{};
                    if (header.paired && header.step != v.step) v.step.reset();
                    if (!v.step && !header.paired && options_.run_step) v.step = options_.run_step();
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
            // A stamped series is reconciled with the step history in each frame, also when
            // it did not change, because a ring can lack steps that the view still holds.
            const bool tracked = stamped_series && options_.history && !f.retained && f.has_payload && f.data;
            if (tracked) {
                if (!v.series) v.series = std::make_shared<SeriesTrack>();
                series.emplace_back(&f, v.series);
            } else {
                v.series.reset();
                v.history_note = f.kind == CALIPER_LIVE_KIND_SERIES && options_.history && !f.retained && f.has_payload
                                     ? "The series has no step stamps. Its history holds only the values that "
                                       "arrived, each at the step of the run when it arrived."
                                     : "";
            }
            if (stamped_series) {
                // The display copy follows the view and never waits for the history.
                if (!f.has_payload || !f.data || v.copied_updates == f.updates) continue;
                keeps = tracked;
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
                if (keeps && !f.retained) steps[f.name] = *history_step;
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
    }
    if (new_attachment && options_.history && options_.history->run().empty()) options_.history->clear();
    // The copies, outside the lock: the payloads stay claimed until the next poll.
    std::vector<std::pair<const ViewFrame*, TensorData>> made;
    for (const ViewFrame* f : to_copy) {
        TensorResult r = copy_payload(*f);
        if (r.error) continue;
        made.emplace_back(f, std::move(r.tensor));
    }
    if (made.empty() && series.empty()) {
        std::lock_guard<std::mutex> lock(mutex_);
        refresh_probe();
        return;
    }
    const std::map<std::string, std::string> notes = keep_steps(made, steps, series);
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& [name, note] : notes)
        if (const auto it = views_.find(name); it != views_.end()) it->second.history_note = note;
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
    }
    refresh_probe();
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
    if (!v.history_note.empty()) e.warnings.push_back(v.history_note);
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

// Builds the content again from the view: the value of the highest index at each step of the epoch.
void LiveCatalog::rebuild_series(SeriesTrack& t, const ViewFrame& f) {
    const float* data = reinterpret_cast<const float*>(f.data);
    const std::int64_t* stamps = f.series_steps.data();
    std::vector<std::pair<std::int64_t, std::uint64_t>> order;
    for (std::uint64_t i = std::max(t.first, t.epoch_start); i < t.total; ++i)
        if (stamps[i - t.first] != INT64_MIN) order.emplace_back(stamps[i - t.first], i);
    std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    t.steps.clear();
    t.content.clear();
    t.index.clear();
    t.ordered = true;
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (i + 1 < order.size() && order[i + 1].first == order[i].first) continue;
        if (!t.index.empty() && order[i].second < t.index.back()) t.ordered = false;
        t.steps.push_back(order[i].first);
        t.content.push_back(data[order[i].second - t.first]);
        t.index.push_back(order[i].second);
    }
}

LiveCatalog::SeriesLook LiveCatalog::look_series(SeriesTrack& t, const ViewFrame& f, std::uint64_t history_epoch) {
    constexpr std::int64_t absent = INT64_MIN;
    SeriesLook look;
    const std::size_t shown = !f.shape.empty() && f.shape[0] > 0 ? static_cast<std::size_t>(f.shape[0]) : 0;
    look.count = std::min({shown, f.series_steps.size(), static_cast<std::size_t>(f.payload_bytes / 4u)});
    look.total = f.series_total >= look.count ? f.series_total : look.count;
    look.first = look.total - look.count;
    const std::uint64_t first = look.first, total = look.total;
    if (t.seen && t.history_epoch != history_epoch) {
        // A new epoch of the run began: what the track saw is of the epoch before.
        t.epoch_start = t.total;
        t.lost = false;
        t.steps.clear();
        t.content.clear();
        t.index.clear();
        t.ordered = true;
    }
    t.history_epoch = history_epoch;
    look.unchanged = t.seen && t.updates == f.updates && t.total == total && t.first == first;
    if (look.unchanged) return look;
    const float* data = reinterpret_cast<const float*>(f.data);
    const std::int64_t* stamps = f.series_steps.data();
    // Indices that went back belong to a series that began again: every value is new.
    look.fresh = !t.seen || total < t.total || first < t.first;
    if (look.fresh) {
        SeriesTrack empty;
        empty.history_epoch = history_epoch;
        t = std::move(empty);
    }
    look.appended = look.fresh ? first : std::max(first, t.total);
    // The view begins after the values that the track saw last, or after the start of the epoch.
    if (first > (look.fresh ? t.epoch_start : t.total)) t.lost = true;
    if (!look.fresh) {
        const std::uint64_t lo = std::max(first, t.first), hi = std::min(total, t.total);
        if (lo < hi)
            look.rewritten =
                std::memcmp(data + (lo - first), t.values.data() + (lo - t.first), (hi - lo) * sizeof(float)) != 0 ||
                std::memcmp(stamps + (lo - first), t.stamps.data() + (lo - t.first), (hi - lo) * sizeof(std::int64_t)) != 0;
        if (look.rewritten) {
            // Each step that a rewritten value had or has, with the last value at that step among
            // the values that the track saw, including unchanged duplicates.
            auto& corrected = look.corrections.values;
            for (std::uint64_t i = lo; i < hi; ++i) {
                const std::int64_t was = t.stamps[i - t.first], now = stamps[i - first];
                if (was == now && std::memcmp(&t.values[i - t.first], &data[i - first], sizeof(float)) == 0) continue;
                if (was != absent) corrected.try_emplace(was);
                if (now != absent) corrected.try_emplace(now);
            }
            // A rewrite of values without stamps corrects no step and moves no boundary.
            for (const std::int64_t was : t.stamps)
                if (!corrected.empty() && was != absent) look.corrections.previous_last = was;
            for (std::uint64_t i = first; !corrected.empty() && i < look.appended; ++i) {
                const std::int64_t now = stamps[i - first];
                if (now != absent) look.corrections.last = now;
                if (const auto it = corrected.find(now); it != corrected.end()) it->second = data[i - first];
            }
        }
    }
    look.tail.assign(stamps + (look.appended - first), stamps + (total - first));
    look.tail_values.assign(data + (look.appended - first), data + (total - first));
    return look;
}

std::size_t LiveCatalog::track_series(SeriesTrack& t, const ViewFrame& f, const SeriesLook& look,
                                      std::uint64_t epoch_start) {
    constexpr std::int64_t absent = INT64_MIN;
    if (look.unchanged) return t.steps.size();
    const float* data = reinterpret_cast<const float*>(f.data);
    const std::int64_t* stamps = f.series_steps.data();
    const std::uint64_t first = look.first, total = look.total;
    // The appended values extend the content when nothing that the track saw changed and
    // each of their steps is above the last step of the content.
    bool extends = !look.fresh && !look.rewritten && t.ordered && epoch_start == t.epoch_start;
    std::size_t added = 0;
    for (std::uint64_t i = look.appended; extends && i < total; ++i) {
        const std::int64_t stamp = stamps[i - first];
        if (stamp == absent) continue;
        if (!t.steps.empty() && stamp <= t.steps.back()) {
            extends = false;
            break;
        }
        t.steps.push_back(stamp);
        t.content.push_back(data[i - first]);
        t.index.push_back(i);
        ++added;
    }
    if (epoch_start != t.epoch_start) t.lost = first > epoch_start;
    t.first = first;
    t.total = total;
    t.epoch_start = epoch_start;
    std::size_t from = 0;
    if (extends) {
        std::size_t gone = 0;
        while (gone < t.index.size() && t.index[gone] < first) ++gone;
        if (gone) {
            t.steps.erase(t.steps.begin(), t.steps.begin() + static_cast<std::ptrdiff_t>(gone));
            t.content.erase(t.content.begin(), t.content.begin() + static_cast<std::ptrdiff_t>(gone));
            t.index.erase(t.index.begin(), t.index.begin() + static_cast<std::ptrdiff_t>(gone));
        }
        from = t.steps.size() - std::min(added, t.steps.size());
    } else {
        rebuild_series(t, f);
    }
    if (!t.lost) t.lost_before.reset();
    else if (!t.lost_before && !t.steps.empty()) t.lost_before = t.steps.front();
    t.seen = true;
    t.updates = f.updates;
    t.values.assign(data, data + look.count);
    t.stamps.assign(stamps, stamps + look.count);
    return from;
}

std::map<std::string, std::string> LiveCatalog::keep_steps(
    const std::vector<std::pair<const ViewFrame*, TensorData>>& made, const std::map<std::string, std::int64_t>& steps,
    const std::vector<std::pair<const ViewFrame*, std::shared_ptr<SeriesTrack>>>& series) {
    std::map<std::string, std::string> notes;
    if (!options_.history || (steps.empty() && series.empty())) return notes;
    const caliper_builder::CursorState before = options_.history->cursor();
    const auto keep_series = [&](const ViewFrame* f, SeriesTrack& t) {
        const std::string id = caliper_builder::make_catalog_id(caliper_builder::CatalogKind::live, f->name);
        std::uint64_t epoch = options_.history->epoch();
        const SeriesLook look = look_series(t, *f, epoch);
        std::uint64_t epoch_start = t.epoch_start;
        if (!look.unchanged) {
            // The step history keeps the appended values and decides whether one restarts the run.
            const caliper_builder::SeriesEvents events =
                options_.history->series_events(id, f->kind, look.corrections, look.tail, look.tail_values, epoch);
            // An epoch that the receive thread began since the look: what the track saw
            // before this update is of the epoch before.
            if (events.foreign) epoch_start = look.appended;
            if (!events.restarts.empty()) epoch_start = look.appended + events.restarts.back();
            epoch = events.epoch;
            t.history_epoch = epoch;   // its own new epoch is not another source's
        }
        // series_events() kept what this update changed, so the refill only checks the rings.
        const std::size_t changed = track_series(t, *f, look, epoch_start);
        const std::size_t from = look.unchanged ? changed : t.steps.size();
        // The refill of rings that lack steps of the content. A new epoch on the receive thread
        // since then makes the call write nothing, and the next look takes what the track saw
        // as values of the epoch before. The appended values are kept already.
        const caliper_builder::SeriesSync kept =
            options_.history->sync_series(id, f->kind, t.steps, t.content, from, epoch);
        if (kept.skipped) return;
        std::string& note = notes[f->name];
        if (kept.suspended) {
            note = "The history is unavailable while the system is under memory pressure. The series shows the "
                   "values that arrive.";
        } else if (kept.budget_first) {
            note = "The history before step " + std::to_string(*kept.budget_first) +
                   " is unavailable, because the history budget keeps fewer steps than the series has.";
        } else if (t.lost_before && kept.first_kept && *kept.first_kept >= *t.lost_before) {
            // No source keeps a step from before the first value that the track saw.
            note = "The history before step " + std::to_string(*kept.first_kept) +
                   " is unavailable, because the stream holds only the newest " + std::to_string(t.total - t.first) +
                   " values of the series.";
        }
    };
    // The views in the order of the frame, as each decides a restart for those after it.
    // Both lists are in that order and point into the frame's list of views.
    auto s = series.begin();
    auto m = made.begin();
    while (s != series.end() || m != made.end()) {
        if (m == made.end() || (s != series.end() && s->first <= m->first)) {
            keep_series(s->first, *s->second);
            ++s;
            continue;
        }
        const ViewFrame* f = m->first;
        if (const auto step = steps.find(f->name); step != steps.end()) {
            if (!owned_frame(f->name) ||
                !pen_retains(*options_.history, f->name, evaluation_header(f->data, f->payload_bytes).paired))
                options_.history->append_view(make_catalog_id(CatalogKind::live, f->name), step->second, m->second,
                                              f->kind == CALIPER_LIVE_KIND_SERIES, f->kind, f->dims);
        }
        ++m;
    }
    // A held cursor that fell out of every source moved to the first kept
    // step: one `cursor` event says so (design/instrument-interface.md,
    // Cursor Events). A live cursor's moves add no event.
    const caliper_builder::CursorState after = options_.history->cursor();
    if (before.live || after.live || after.step == before.step || !options_.events) return notes;
    caliper_builder::Event e;
    e.kind = caliper_builder::EventKind::cursor;
    e.origin = "script";
    e.fields = {{"change", "clamped"},      {"step", after.step},       {"first", after.first},
                {"latest", after.latest},   {"playing", after.playing}, {"speed", after.speed}};
    options_.events->push(std::move(e));
    return notes;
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
