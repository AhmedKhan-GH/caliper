// scene_packer.cpp: 3.2 library-piece binary packers and scene state/frame encoding.
#include "scene_packer.h"
#include "net/net_sender.h"
#include "tensor_ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace caliper::detail {

using caliper_net::Json;
using caliper_net::SharedBytes;
namespace wire = caliper_net::wire;

namespace {

constexpr uint32_t kPointStride = 32;
constexpr uint32_t kInfoStride = 80;
constexpr uint32_t kNanBits = 0x7FC00000u;
constexpr size_t kResourcePartBytes = size_t(8) << 20;   // 8 MiB parts matching _programs.PART_BYTES

int part_order(const std::string& part) {
    if (part == CALIPER_NET_PART_POINTS) return 0;
    if (part == CALIPER_NET_PART_LINES) return 1;
    if (part == CALIPER_NET_PART_ARROWS) return 2;
    if (part == CALIPER_NET_PART_BOXES) return 3;
    if (part == CALIPER_NET_PART_MESH) return 4;
    if (part == CALIPER_NET_PART_IMAGE) return 5;
    if (part == CALIPER_NET_PART_CAMERA) return 6;
    return 7;
}

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

float bits_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return uint32_t(r) | (uint32_t(g) << 8) | (uint32_t(b) << 16) | (uint32_t(a) << 24);
}

// Convert color tensor (N, 4) u8, (N, 3) u8, (N, 4) f32, (N, 3) f32, or single color -> (N,) packed RGBA u32.
std::vector<uint32_t> extract_colors_rgba(const TensorView& colors_cpu, int64_t expected_n) {
    if (colors_cpu.shape.size() != 2 || (colors_cpu.shape[1] != 3 && colors_cpu.shape[1] != 4))
        throw std::invalid_argument("scene colors must have shape (N, 3) or (N, 4)");
    const int64_t n = colors_cpu.shape[0];
    const int64_t c = colors_cpu.shape[1];
    if (n != expected_n && n != 1)
        throw std::invalid_argument("scene colors row count must match item count (or 1)");
    std::vector<uint8_t> u8 = copy_to_u8(colors_cpu, true);
    std::vector<uint32_t> out(static_cast<size_t>(expected_n));
    for (int64_t i = 0; i < expected_n; ++i) {
        const int64_t si = (n == 1) ? 0 : i;
        const uint8_t r = u8[static_cast<size_t>(si * c + 0)];
        const uint8_t g = u8[static_cast<size_t>(si * c + 1)];
        const uint8_t b = u8[static_cast<size_t>(si * c + 2)];
        const uint8_t a = (c == 4) ? u8[static_cast<size_t>(si * c + 3)] : 255;
        out[static_cast<size_t>(i)] = pack_rgba(r, g, b, a);
    }
    return out;
}

std::vector<uint8_t> rgba_u32_to_u8(const std::vector<uint32_t>& bits) {
    std::vector<uint8_t> out(bits.size() * 4);
    if (!bits.empty()) std::memcpy(out.data(), bits.data(), out.size());
    return out;
}

PackedResource make_u32_resource(const std::string& id, const std::vector<uint32_t>& words, uint32_t stride) {
    PackedResource r;
    r.id = id;
    r.stride = stride;
    r.bytes.resize(words.size() * 4);
    if (!words.empty()) std::memcpy(r.bytes.data(), words.data(), r.bytes.size());
    r.count = stride ? static_cast<uint32_t>(r.bytes.size() / stride) : 0;
    return r;
}

PackedResource make_raw_resource(const std::string& id, const void* data, size_t nbytes, uint32_t stride) {
    PackedResource r;
    r.id = id;
    r.stride = stride;
    r.bytes.resize(nbytes);
    if (nbytes > 0) std::memcpy(r.bytes.data(), data, nbytes);
    r.count = stride ? static_cast<uint32_t>(nbytes / stride) : 0;
    return r;
}

PackedResource make_info_resource(const std::vector<uint32_t>& bits) {
    float lo = std::numeric_limits<float>::infinity();
    float hi = -std::numeric_limits<float>::infinity();
    bool any_valid = false;
    bool any_nan = false;
    bool any_alpha = false;
    for (uint32_t u : bits) {
        if ((u >> 24) < 255) any_alpha = true;
        const float v = bits_f32(u);
        if (std::isnan(v)) {
            any_nan = true;
        } else {
            if (!any_valid || v < lo) lo = v;
            if (!any_valid || v > hi) hi = v;
            any_valid = true;
        }
    }
    std::vector<uint32_t> info(3, 0);
    if (any_valid) {
        info[0] = f32_bits(lo);
        info[1] = f32_bits(hi);
    }
    info[2] = ((any_nan || !any_valid) ? 1u : 0u) | (any_alpha ? 2u : 0u);
    return make_u32_resource("info", info, 12);
}

void set_rgba_param(Json& params, const std::array<uint8_t, 4>& c) {
    Json arr = Json::array();
    for (int i = 0; i < 4; ++i) arr.push(static_cast<int64_t>(c[i]));
    params.set("color", std::move(arr));
}

void set_labels_param(Json& params, const std::vector<std::string>& labels) {
    if (labels.empty()) return;
    Json arr = Json::array();
    for (const auto& s : labels) {
        if (s.size() > CALIPER_NET_NAME_MAX) arr.push(s.substr(0, CALIPER_NET_NAME_MAX));
        else arr.push(s);
    }
    params.set("labels", std::move(arr));
}

void set_color_range_params(Json& params, const std::string& cmap, std::optional<double> vmin,
                            std::optional<double> vmax) {
    params.set("colormap", static_cast<int64_t>(colormap_index(cmap)));
    uint64_t flags = 0;
    if (vmin.has_value()) {
        params.set("vmin", *vmin);
    } else {
        flags |= CALIPER_NET_SNAP_AUTO_VMIN;
    }
    if (vmax.has_value()) {
        params.set("vmax", *vmax);
    } else {
        flags |= CALIPER_NET_SNAP_AUTO_VMAX;
    }
    params.set("flags", flags);
}

void set_bbox_stats(Json& params, const std::vector<float>& coords, int64_t n, int64_t d,
                    const std::vector<float>* values) {
    Json st = Json::array();
    if (values && !values->empty()) {
        float lo = std::numeric_limits<float>::infinity();
        float hi = -std::numeric_limits<float>::infinity();
        bool any = false;
        for (float v : *values) {
            if (!std::isfinite(v)) continue;
            if (!any || v < lo) lo = v;
            if (!any || v > hi) hi = v;
            any = true;
        }
        st.push(any ? Json(double(lo)) : Json());
        st.push(any ? Json(double(hi)) : Json());
    } else {
        st.push(0.0);
        st.push(0.0);
    }
    float mn[3] = {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
                   std::numeric_limits<float>::infinity()};
    float mx[3] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                   -std::numeric_limits<float>::infinity()};
    bool any[3] = {false, false, false};
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t k = 0; k < d; ++k) {
            const float v = coords[static_cast<size_t>(i * d + k)];
            if (!std::isfinite(v)) continue;
            if (!any[k] || v < mn[k]) mn[k] = v;
            if (!any[k] || v > mx[k]) mx[k] = v;
            any[k] = true;
        }
    }
    for (int64_t k = 0; k < 3; ++k) {
        if (k < d) {
            st.push(any[k] ? Json(double(mn[k])) : Json());
            st.push(any[k] ? Json(double(mx[k])) : Json());
        } else {
            st.push(0.0);
            st.push(0.0);
        }
    }
    params.set("stats", std::move(st));
}

bool clear_reaches(const SceneClearItem& c, const std::string& path) {
    if (path == c.path) return true;
    return c.recursive && (c.path.empty() || path.compare(0, c.path.size() + 1, c.path + "/") == 0);
}

bool clear_removes(const SceneClearItem& c, const std::string& path, bool item_static) {
    return clear_reaches(c, path) && (c.is_static || !item_static);
}

}  // namespace

std::vector<SharedBytes> encode_resource_frames(const std::string& program_id, const PackedResource& res,
                                                uint64_t step, uint64_t* next_split_version) {
    if (res.stride == 0 || (res.stride % 4) != 0 || res.stride > CALIPER_NET_RESOURCE_STRIDE_MAX) {
        throw std::invalid_argument("resource '" + res.id + "' stride must be a positive multiple of 4 <= 256");
    }
    const uint64_t expected_u64 = static_cast<uint64_t>(res.count) * static_cast<uint64_t>(res.stride);
    const uint64_t version_max = res.width.has_value()
                                     ? static_cast<uint64_t>(CALIPER_NET_RESOURCE_TEXTURE_VERSION_MAX_BYTES)
                                     : static_cast<uint64_t>(CALIPER_NET_RESOURCE_VERSION_MAX_BYTES);
    if (expected_u64 > version_max) {
        throw std::invalid_argument("resource '" + res.id + "' exceeds maximum version size");
    }
    const size_t expected_bytes = static_cast<size_t>(expected_u64);
    if (res.bytes.size() < expected_bytes) {
        throw std::invalid_argument("resource '" + res.id + "' byte buffer smaller than count * stride");
    }

    std::vector<SharedBytes> out;
    if (expected_bytes <= kResourcePartBytes || res.count == 0) {
        wire::Resource m;
        m.program = program_id;
        m.resource = res.id;
        m.step = step;
        m.count = res.count;
        m.stride = res.stride;
        m.width = res.width;
        m.height = res.height;
        m.format = res.format;
        m.element = res.element;
        m.elements = res.elements;
        m.data = wire::Section::make(CALIPER_NET_SECTION_RESOURCE, CALIPER_NET_DTYPE_U8,
                                     {static_cast<int64_t>(expected_bytes)},
                                     expected_bytes ? res.bytes.data() : nullptr, expected_bytes);
        if (SharedBytes f = caliper_net::NetSender::encode_message(m)) out.push_back(std::move(f));
        return out;
    }

    const uint32_t per_part = std::max<uint32_t>(1u, static_cast<uint32_t>(kResourcePartBytes / res.stride));
    const uint64_t parts_u64 = (static_cast<uint64_t>(res.count) + per_part - 1) / per_part;
    if (parts_u64 > CALIPER_NET_RESOURCE_MAX_PARTS) {
        throw std::invalid_argument("resource '" + res.id + "' exceeds maximum split part count (32)");
    }
    const uint32_t parts = static_cast<uint32_t>(parts_u64);
    const uint64_t ver = next_split_version ? (*next_split_version)++ : 0;
    for (uint32_t p = 0; p < parts; ++p) {
        const uint32_t first = p * per_part;
        const uint32_t cnt = std::min(per_part, res.count - first);
        const size_t byte_off = size_t(first) * res.stride;
        const size_t byte_len = size_t(cnt) * res.stride;
        wire::Resource m;
        m.program = program_id;
        m.resource = res.id;
        m.step = step;
        m.count = res.count;
        m.stride = res.stride;
        m.width = res.width;
        m.height = res.height;
        m.format = res.format;
        m.element = res.element;
        m.elements = res.elements;
        m.split = wire::Resource::Split{ver, p, parts, first};
        m.data = wire::Section::make(CALIPER_NET_SECTION_RESOURCE, CALIPER_NET_DTYPE_U8,
                                     {static_cast<int64_t>(byte_len)}, res.bytes.data() + byte_off, byte_len);
        if (SharedBytes f = caliper_net::NetSender::encode_message(m)) out.push_back(std::move(f));
    }
    return out;
}

std::vector<SharedBytes> encode_scene_batch(uint32_t sub, const std::string& view, const SceneBatch& batch,
                                            bool state, bool piece_form, uint64_t* next_split_version) {
    std::vector<SharedBytes> frames;
    if (batch.part == CALIPER_NET_PART_CAMERA) {
        wire::SceneUpdate u;
        u.sub = sub;
        u.view = view;
        u.seq = batch.seq;
        u.stamp_ns = batch.stamp_ns;
        u.path = batch.path;
        u.part = batch.part;
        u.params = batch.params;
        u.is_static = batch.is_static;
        u.state = state;
        if (SharedBytes f = caliper_net::NetSender::encode_message(u)) frames.push_back(std::move(f));
        return frames;
    }
    if (!piece_form) return frames;

    Json res_counts = Json::object();
    for (const auto& r : batch.resources) {
        auto rframes = encode_resource_frames(batch.program_id, r, batch.step, next_split_version);
        for (auto& rf : rframes) frames.push_back(std::move(rf));
        res_counts.set(r.id, static_cast<uint64_t>(r.count));
    }

    wire::SceneUpdate u;
    u.sub = sub;
    u.view = view;
    u.seq = batch.seq;
    u.stamp_ns = batch.stamp_ns;
    u.path = batch.path;
    u.part = batch.part;
    u.params = batch.params;
    u.is_static = batch.is_static;
    u.state = state;
    u.program = batch.program_id;
    u.piece = Json::object();
    u.piece.set("name", batch.piece);
    u.piece.set("version", int64_t(1));
    u.resources = std::move(res_counts);
    u.names = batch.names;
    if (SharedBytes f = caliper_net::NetSender::encode_message(u)) frames.push_back(std::move(f));
    return frames;
}

SharedBytes encode_scene_transforms(uint32_t sub, const std::string& view,
                                    const std::vector<SceneTransformItem>& items, bool is_static,
                                    bool state) {
    if (items.empty()) return nullptr;
    wire::SceneTransforms m;
    m.sub = sub;
    m.view = view;
    m.is_static = is_static;
    m.state = state;
    std::vector<float> mats;
    mats.reserve(items.size() * 16);
    for (const auto& t : items) {
        m.seq = std::max(m.seq, t.seq);
        m.stamp_ns = std::max(m.stamp_ns, t.stamp_ns);
        m.paths.push_back(t.path);
        mats.insert(mats.end(), t.matrix.begin(), t.matrix.end());
    }
    m.matrices = wire::Section::make("matrices", CALIPER_NET_DTYPE_F32,
                                     {static_cast<int64_t>(items.size()), 16}, mats.data(),
                                     mats.size() * sizeof(float));
    return caliper_net::NetSender::encode_message(m);
}

SharedBytes encode_scene_classes(uint32_t sub, const std::string& view, const SceneClassesItem& item,
                                 bool state) {
    wire::SceneClasses m;
    m.sub = sub;
    m.view = view;
    m.seq = item.seq;
    m.stamp_ns = item.stamp_ns;
    m.classes = item.classes;
    m.is_static = item.is_static;
    m.state = state;
    return caliper_net::NetSender::encode_message(m);
}

SharedBytes encode_scene_clear(uint32_t sub, const std::string& view, const SceneClearItem& item, bool state,
                               bool reset) {
    wire::SceneClear m;
    m.sub = sub;
    m.view = view;
    m.seq = item.seq;
    m.stamp_ns = item.stamp_ns;
    m.path = item.path;
    m.recursive = item.recursive;
    m.is_static = item.is_static;
    m.state = state;
    m.reset = reset;
    return caliper_net::NetSender::encode_message(m);
}

Json SceneRecord::info_json() const {
    Json o = Json::object();
    o.set("space", is_3d ? CALIPER_NET_SPACE_3D : CALIPER_NET_SPACE_2D);
    o.set("up", up);
    o.set("units", units);
    if (!view_camera.is_null()) o.set("view_camera", view_camera);
    return o;
}

Json SceneRecord::to_view_json(uint64_t id) const {
    Json o = Json::object();
    o.set("id", id);
    o.set("name", name);
    o.set("kind", int64_t(CALIPER_NET_KIND_SCENE));
    o.set("sources", Json::array());
    o.set("scene", info_json());
    return o;
}

bool SceneRecord::under_camera(const std::string& path) const {
    if (cameras.empty() || path.empty()) return false;
    size_t pos = 0;
    while ((pos = path.find('/', pos)) != std::string::npos) {
        if (cameras.count(path.substr(0, pos))) return true;
        ++pos;
    }
    return false;
}

int SceneRecord::dims_at(const std::string& path) const {
    return (!is_3d || under_camera(path)) ? 2 : 3;
}

void SceneRecord::apply_clear(const SceneClearItem& c) {
    for (auto it = held_batches.begin(); it != held_batches.end();) {
        if (clear_removes(c, it->first.first, false)) it = held_batches.erase(it);
        else ++it;
    }
    for (auto it = static_batches.begin(); it != static_batches.end();) {
        if (clear_removes(c, it->first.first, true)) it = static_batches.erase(it);
        else ++it;
    }
    for (auto it = cameras.begin(); it != cameras.end();) {
        if (clear_removes(c, it->first, it->second.is_static)) it = cameras.erase(it);
        else ++it;
    }
    for (auto it = transforms.begin(); it != transforms.end();) {
        if (clear_removes(c, it->first, it->second.is_static)) it = transforms.erase(it);
        else ++it;
    }
}

std::vector<SharedBytes> SceneRecord::initial_state_frames(uint32_t sub, bool piece_form, uint64_t stamp_ns,
                                                           uint64_t* next_split_version) const {
    std::vector<SharedBytes> frames;
    SceneClearItem rst;
    rst.path = "";
    rst.seq = seq;
    rst.stamp_ns = stamp_ns;
    rst.recursive = false;
    rst.is_static = false;
    if (SharedBytes f = encode_scene_clear(sub, name, rst, /*state=*/true, /*reset=*/true))
        frames.push_back(std::move(f));

    if (classes.has_value()) {
        if (SharedBytes f = encode_scene_classes(sub, name, *classes, /*state=*/true))
            frames.push_back(std::move(f));
    }

    for (bool st : {true, false}) {
        std::vector<SceneTransformItem> grp;
        for (const auto& [p, t] : transforms) {
            if (t.is_static == st) grp.push_back(t);
        }
        std::sort(grp.begin(), grp.end(), [](const auto& a, const auto& b) { return a.path < b.path; });
        for (size_t k = 0; k < grp.size(); k += CALIPER_NET_MAX_TRANSFORMS) {
            std::vector<SceneTransformItem> chunk(
                grp.begin() + static_cast<std::ptrdiff_t>(k),
                grp.begin() + static_cast<std::ptrdiff_t>(std::min(grp.size(), k + CALIPER_NET_MAX_TRANSFORMS)));
            if (SharedBytes f = encode_scene_transforms(sub, name, chunk, st, /*state=*/true))
                frames.push_back(std::move(f));
        }
    }

    std::vector<const SceneBatch*> batches;
    std::map<std::pair<std::string, std::string>, const SceneBatch*> merged;
    for (const auto& [k, b] : static_batches) merged[k] = &b;
    for (const auto& [k, b] : held_batches) {
        auto it = merged.find(k);
        if (it == merged.end() || it->second->seq < b.seq) merged[k] = &b;
    }
    for (const auto& [p, b] : cameras) merged[{p, CALIPER_NET_PART_CAMERA}] = &b;
    for (const auto& [k, b] : merged) batches.push_back(b);
    std::sort(batches.begin(), batches.end(), [](const SceneBatch* a, const SceneBatch* b) {
        if (a->path != b->path) return a->path < b->path;
        return part_order(a->part) < part_order(b->part);
    });
    for (const SceneBatch* b : batches) {
        auto bfs = encode_scene_batch(sub, name, *b, /*state=*/true, piece_form, next_split_version);
        for (auto& f : bfs) frames.push_back(std::move(f));
    }
    return frames;
}

// ---- Exact binary packers matching python/caliper/_scene_pieces.py ----------

SceneBatch build_boxes_batch(const std::string& scene, const std::string& path, int dims,
                             const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                             const TensorView& centers_cpu, const TensorView& half_sizes_cpu,
                             const SceneBoxesOptions& opts) {
    if (centers_cpu.shape.size() != 2 || centers_cpu.shape[1] != dims)
        throw std::invalid_argument("scene.boxes: centers must be (N, D)");
    if (half_sizes_cpu.shape != centers_cpu.shape)
        throw std::invalid_argument("scene.boxes: half_sizes shape must match centers");
    const int64_t n = centers_cpu.shape[0];
    std::vector<float> centers = copy_to_f32(centers_cpu);
    std::vector<float> halves = copy_to_f32(half_sizes_cpu);

    std::vector<uint32_t> out(static_cast<size_t>(n * 16), 0);
    std::vector<float> rots;
    const bool has_rots = opts.rotations.has_value() && !opts.rotations->empty();
    if (has_rots) {
        if (opts.rotations->shape.size() != 2 || opts.rotations->shape[0] != n || opts.rotations->shape[1] != 4)
            throw std::invalid_argument("scene.boxes: rotations must be (N, 4)");
        rots = copy_to_f32(*opts.rotations);
    }
    std::vector<uint32_t> cols;
    const bool has_cols = opts.colors.has_value() && !opts.colors->empty();
    if (has_cols) cols = extract_colors_rgba(*opts.colors, n);
    std::vector<int32_t> cids;
    const bool has_cids = opts.class_ids.has_value() && !opts.class_ids->empty();
    if (has_cids) {
        if (opts.class_ids->numel() != n) throw std::invalid_argument("scene.boxes: class_ids length mismatch");
        cids = copy_to_i32(*opts.class_ids);
    }

    bool any_alpha = false;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t* row = out.data() + static_cast<size_t>(i * 16);
        for (int k = 0; k < dims; ++k) {
            row[k] = f32_bits(centers[static_cast<size_t>(i * dims + k)]);
            row[4 + k] = f32_bits(halves[static_cast<size_t>(i * dims + k)]);
        }
        row[3] = f32_bits(static_cast<float>(dims));
        row[11] = f32_bits(1.0f);
        if (has_rots) {
            for (int k = 0; k < 4; ++k) row[8 + k] = f32_bits(rots[static_cast<size_t>(i * 4 + k)]);
        }
        if (has_cols) {
            row[12] = cols[static_cast<size_t>(i)];
            if ((row[12] >> 24) < 255) any_alpha = true;
        }
        row[14] = static_cast<uint32_t>(i);
        row[15] = 0xFFFFFFFFu;
    }
    if (n > 0 && any_alpha) out[7] = f32_bits(1.0f);

    SceneBatch b;
    b.scene = scene;
    b.path = path;
    b.part = CALIPER_NET_PART_BOXES;
    b.piece = "boxes";
    b.program_id = program_id;
    b.seq = seq;
    b.stamp_ns = stamp_ns;
    b.step = step;
    b.is_static = opts.is_static;
    b.params.set("fill", opts.fill);
    if (opts.color.has_value()) set_rgba_param(b.params, *opts.color);
    if (opts.width.has_value()) b.params.set("width", *opts.width);
    set_labels_param(b.params, opts.labels);
    set_bbox_stats(b.params, centers, n, dims, nullptr);

    b.names = {"centers", "half_sizes"};
    if (has_rots) b.names.push_back("rotations");
    if (has_cols) b.names.push_back("colors");
    if (has_cids) b.names.push_back("class_ids");

    b.resources.push_back(make_u32_resource("boxes", out, 64));
    b.resources.push_back(make_raw_resource("names", nullptr, 0, 64));
    if (has_cids) b.resources.push_back(make_raw_resource("source_class_ids", cids.data(), cids.size() * 4, 4));
    return b;
}

SceneBatch build_points_batch(const std::string& scene, const std::string& path, int dims,
                              const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                              const TensorView& positions_cpu, const ScenePointsOptions& opts) {
    if (positions_cpu.shape.size() != 2 || positions_cpu.shape[1] != dims)
        throw std::invalid_argument("scene.points: positions must be (N, D)");
    const int64_t n = positions_cpu.shape[0];
    std::vector<float> pos = copy_to_f32(positions_cpu);

    const bool has_cols = opts.colors.has_value() && !opts.colors->empty();
    const bool has_vals = opts.values.has_value() && !opts.values->empty();
    const bool has_cids = opts.class_ids.has_value() && !opts.class_ids->empty();
    const bool has_radii = opts.radii.has_value() && !opts.radii->empty();
    if (has_cols && has_vals) throw std::invalid_argument("scene.points: colors and values are mutually exclusive");

    std::vector<uint32_t> cols;
    if (has_cols) cols = extract_colors_rgba(*opts.colors, n);
    std::vector<float> vals;
    if (has_vals) {
        if (opts.values->numel() != n) throw std::invalid_argument("scene.points: values count mismatch");
        vals = copy_to_f32(*opts.values);
    }
    std::vector<int32_t> cids;
    if (has_cids) {
        if (opts.class_ids->numel() != n) throw std::invalid_argument("scene.points: class_ids count mismatch");
        cids = copy_to_i32(*opts.class_ids);
    }
    std::vector<float> radii;
    if (has_radii) {
        if (opts.radii->numel() != n) throw std::invalid_argument("scene.points: radii count mismatch");
        radii = copy_to_f32(*opts.radii);
    }

    const float def_r = static_cast<float>(opts.radius.value_or(1.0));
    std::vector<uint32_t> out(static_cast<size_t>(n * (kPointStride / 4)), 0);
    for (int64_t i = 0; i < n; ++i) {
        uint32_t* row = out.data() + static_cast<size_t>(i * 8);
        for (int k = 0; k < dims; ++k) row[k] = f32_bits(pos[static_cast<size_t>(i * dims + k)]);
        row[3] = f32_bits(has_radii ? radii[static_cast<size_t>(i)] : def_r);
        if (has_cols) row[4] = cols[static_cast<size_t>(i)];
        else if (has_vals) row[4] = f32_bits(vals[static_cast<size_t>(i)]);
        else if (has_cids) row[4] = static_cast<uint32_t>(cids[static_cast<size_t>(i)]);
        else row[4] = kNanBits;
        row[5] = static_cast<uint32_t>(i);
    }

    SceneBatch b;
    b.scene = scene;
    b.path = path;
    b.part = CALIPER_NET_PART_POINTS;
    b.piece = "points";
    b.program_id = program_id;
    b.seq = seq;
    b.stamp_ns = stamp_ns;
    b.step = step;
    b.is_static = opts.is_static;
    if (opts.color.has_value()) set_rgba_param(b.params, *opts.color);
    if (opts.radius.has_value()) b.params.set("radius", *opts.radius);
    set_labels_param(b.params, opts.labels);
    if (has_vals) set_color_range_params(b.params, opts.cmap, opts.vmin, opts.vmax);
    set_bbox_stats(b.params, pos, n, dims, has_vals ? &vals : nullptr);

    b.names = {"positions"};
    if (has_cols) b.names.push_back("colors");
    if (has_vals) b.names.push_back("values");
    if (has_cids) b.names.push_back("class_ids");
    if (has_radii) b.names.push_back("radii");

    b.resources.push_back(make_u32_resource("points", out, kPointStride));
    if (has_cids && (has_cols || has_vals))
        b.resources.push_back(make_raw_resource("source_class_ids", cids.data(), cids.size() * 4, 4));
    return b;
}

SceneBatch build_lines_batch(const std::string& scene, const std::string& path, int dims,
                             const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                             const TensorView& positions_cpu, const SceneLinesOptions& opts) {
    if (positions_cpu.shape.size() != 2 || positions_cpu.shape[1] != dims)
        throw std::invalid_argument("scene.lines: positions must be (N, D)");
    const int64_t n = positions_cpu.shape[0];
    std::vector<float> pos = copy_to_f32(positions_cpu);

    const std::string mode = opts.mode.empty() ? CALIPER_NET_LINES_SEGMENTS : opts.mode;
    std::vector<int32_t> strip_lens;
    std::vector<int32_t> indices;
    std::vector<std::pair<uint32_t, uint32_t>> seg_ids;
    std::vector<bool> keep;
    std::vector<std::pair<uint32_t, uint32_t>> color_ids;
    int64_t color_rows = n;

    if (mode == CALIPER_NET_LINES_EDGES) {
        if (!opts.indices.has_value() || opts.indices->shape.size() != 2 || opts.indices->shape[1] != 2)
            throw std::invalid_argument("scene.lines(edges): requires (E, 2) indices");
        indices = copy_to_i32(*opts.indices);
        const int64_t e = opts.indices->shape[0];
        const bool per_edge = opts.color_per == CALIPER_NET_COLOR_PER_EDGE;
        if (per_edge) color_rows = e;
        for (int64_t i = 0; i < e; ++i) {
            uint32_t a = n > 0 ? std::min<uint32_t>(static_cast<uint32_t>(std::max<int32_t>(0, indices[2 * i])),
                                                    static_cast<uint32_t>(n - 1))
                               : 0;
            uint32_t b = n > 0 ? std::min<uint32_t>(static_cast<uint32_t>(std::max<int32_t>(0, indices[2 * i + 1])),
                                                    static_cast<uint32_t>(n - 1))
                               : 0;
            seg_ids.push_back({a, b});
            keep.push_back(true);
            color_ids.push_back(per_edge ? std::pair<uint32_t, uint32_t>{uint32_t(i), uint32_t(i)}
                                         : std::pair<uint32_t, uint32_t>{a, b});
        }
    } else if (mode == CALIPER_NET_LINES_STRIPS) {
        if (!opts.strip_lengths.has_value() || opts.strip_lengths->empty())
            throw std::invalid_argument("scene.lines(strips): requires strip_lengths");
        strip_lens = copy_to_i32(*opts.strip_lengths);
        int64_t total = 0;
        std::vector<int64_t> ends;
        std::vector<uint32_t> strip_of;
        for (size_t s = 0; s < strip_lens.size(); ++s) {
            if (strip_lens[s] < 1) throw std::invalid_argument("scene.lines: strip length must be >= 1");
            total += strip_lens[s];
            ends.push_back(total);
            for (int32_t k = 0; k < strip_lens[s]; ++k) strip_of.push_back(static_cast<uint32_t>(s));
        }
        if (total != n) throw std::invalid_argument("scene.lines: strip lengths do not sum to vertex count");
        const bool per_strip = opts.color_per == CALIPER_NET_COLOR_PER_STRIP;
        if (per_strip) color_rows = static_cast<int64_t>(strip_lens.size());
        size_t end_i = 0;
        for (int64_t i = 0; i + 1 < n; ++i) {
            while (end_i < ends.size() && ends[end_i] < i + 1) ++end_i;
            const bool is_end = (end_i < ends.size() && ends[end_i] == i + 1);
            seg_ids.push_back({uint32_t(i), uint32_t(i + 1)});
            keep.push_back(!is_end);
            color_ids.push_back(per_strip ? std::pair<uint32_t, uint32_t>{strip_of[i], strip_of[i]}
                                          : std::pair<uint32_t, uint32_t>{uint32_t(i), uint32_t(i + 1)});
        }
    } else {
        if (n % 2 != 0) throw std::invalid_argument("scene.lines(segments): requires even vertex count");
        for (int64_t i = 0; i < n; i += 2) {
            seg_ids.push_back({uint32_t(i), uint32_t(i + 1)});
            keep.push_back(true);
            color_ids.push_back({uint32_t(i), uint32_t(i + 1)});
        }
    }

    const bool has_cols = opts.colors.has_value() && !opts.colors->empty();
    const bool has_vals = opts.values.has_value() && !opts.values->empty();
    if (has_cols && has_vals)
        throw std::invalid_argument("scene.lines: colors and values are mutually exclusive");
    std::vector<uint32_t> bits;
    std::vector<float> vals;
    if (has_cols) {
        bits = extract_colors_rgba(*opts.colors, color_rows);
    } else if (has_vals) {
        if (opts.values->numel() != color_rows)
            throw std::invalid_argument("scene.lines: values count mismatch");
        vals = copy_to_f32(*opts.values);
        bits.resize(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) bits[i] = f32_bits(vals[i]);
    } else {
        bits = {kNanBits};
    }

    const size_t nsegs = seg_ids.size();
    std::vector<uint32_t> segments(nsegs * 8, 0);
    std::vector<uint32_t> picks(nsegs * 2, 0);
    for (size_t i = 0; i < nsegs; ++i) {
        const uint32_t a = seg_ids[i].first;
        const uint32_t b_id = seg_ids[i].second;
        uint32_t* seg = segments.data() + i * 8;
        for (int k = 0; k < dims; ++k) {
            seg[k] = f32_bits(pos[static_cast<size_t>(a * dims + k)]);
            seg[4 + k] = f32_bits(pos[static_cast<size_t>(b_id * dims + k)]);
        }
        seg[3] = (bits.size() == 1) ? bits[0] : bits[color_ids[i].first];
        seg[7] = (bits.size() == 1) ? bits[0] : bits[color_ids[i].second];
        picks[i * 2 + 0] = a;
        picks[i * 2 + 1] = keep[i] ? b_id : 0xFFFFFFFFu;
    }

    SceneBatch b;
    b.scene = scene;
    b.path = path;
    b.part = CALIPER_NET_PART_LINES;
    b.piece = "lines";
    b.program_id = program_id;
    b.seq = seq;
    b.stamp_ns = stamp_ns;
    b.step = step;
    b.is_static = opts.is_static;
    b.params.set("mode", mode);
    if (!opts.color_per.empty()) b.params.set("color_per", opts.color_per);
    if (opts.color.has_value()) set_rgba_param(b.params, *opts.color);
    if (opts.width.has_value()) b.params.set("width", *opts.width);
    if (has_vals) set_color_range_params(b.params, opts.cmap, opts.vmin, opts.vmax);
    set_bbox_stats(b.params, pos, n, dims, has_vals ? &vals : nullptr);

    b.names = {"positions"};
    if (!strip_lens.empty()) b.names.push_back("strip_lengths");
    if (!indices.empty()) b.names.push_back("indices");
    if (has_cols) b.names.push_back("colors");
    if (has_vals) b.names.push_back("values");

    b.resources.push_back(make_u32_resource("segments", segments, 32));
    b.resources.push_back(make_u32_resource("picks", picks, 8));
    b.resources.push_back(make_info_resource(bits));
    b.resources.push_back(make_raw_resource("source_positions", pos.data(), pos.size() * 4, uint32_t(dims * 4)));
    if (!strip_lens.empty())
        b.resources.push_back(make_raw_resource("source_strip_lengths", strip_lens.data(), strip_lens.size() * 4, 4));
    if (!indices.empty())
        b.resources.push_back(make_raw_resource("source_indices", indices.data(), indices.size() * 4, 8));
    if (has_cols) {
        auto u8c = rgba_u32_to_u8(bits);
        b.resources.push_back(make_raw_resource("source_colors", u8c.data(), u8c.size(), 4));
    }
    if (has_vals)
        b.resources.push_back(make_raw_resource("source_values", vals.data(), vals.size() * 4, 4));
    return b;
}

SceneBatch build_arrows_batch(const std::string& scene, const std::string& path, int dims,
                              const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                              const TensorView& origins_cpu, const TensorView& vectors_cpu,
                              const SceneArrowsOptions& opts) {
    if (origins_cpu.shape.size() != 2 || origins_cpu.shape[1] != dims)
        throw std::invalid_argument("scene.arrows: origins must be (N, D)");
    if (vectors_cpu.shape != origins_cpu.shape)
        throw std::invalid_argument("scene.arrows: vectors shape must match origins");
    const int64_t n = origins_cpu.shape[0];
    std::vector<float> orig = copy_to_f32(origins_cpu);
    std::vector<float> vecs = copy_to_f32(vectors_cpu);

    const bool has_cols = opts.colors.has_value() && !opts.colors->empty();
    const bool has_vals = opts.values.has_value() && !opts.values->empty();
    if (has_cols && has_vals)
        throw std::invalid_argument("scene.arrows: colors and values are mutually exclusive");
    std::vector<uint32_t> bits;
    std::vector<float> vals;
    if (has_cols) {
        bits = extract_colors_rgba(*opts.colors, n);
    } else if (has_vals) {
        if (opts.values->numel() != n)
            throw std::invalid_argument("scene.arrows: values count mismatch");
        vals = copy_to_f32(*opts.values);
        bits.resize(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) bits[i] = f32_bits(vals[i]);
    } else {
        bits = {kNanBits};
    }

    std::vector<uint32_t> out(static_cast<size_t>(n * 8), 0);
    for (int64_t i = 0; i < n; ++i) {
        uint32_t* row = out.data() + static_cast<size_t>(i * 8);
        for (int k = 0; k < dims; ++k) {
            row[k] = f32_bits(orig[static_cast<size_t>(i * dims + k)]);
            row[4 + k] = f32_bits(vecs[static_cast<size_t>(i * dims + k)]);
        }
        row[3] = (bits.size() == 1) ? bits[0] : bits[static_cast<size_t>(i)];
        row[7] = static_cast<uint32_t>(i);
    }

    SceneBatch b;
    b.scene = scene;
    b.path = path;
    b.part = CALIPER_NET_PART_ARROWS;
    b.piece = "arrows";
    b.program_id = program_id;
    b.seq = seq;
    b.stamp_ns = stamp_ns;
    b.step = step;
    b.is_static = opts.is_static;
    if (opts.color.has_value()) set_rgba_param(b.params, *opts.color);
    if (opts.width.has_value()) b.params.set("width", *opts.width);
    if (has_vals) set_color_range_params(b.params, opts.cmap, opts.vmin, opts.vmax);
    set_bbox_stats(b.params, orig, n, dims, has_vals ? &vals : nullptr);

    b.names = {"origins", "vectors"};
    if (has_cols) b.names.push_back("colors");
    if (has_vals) b.names.push_back("values");
    b.resources.push_back(make_u32_resource("arrows", out, 32));
    b.resources.push_back(make_info_resource(bits));
    return b;
}

SceneBatch build_mesh_batch(const std::string& scene, const std::string& path, int dims,
                            const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                            const TensorView& positions_cpu, const SceneMeshOptions& opts) {
    if (positions_cpu.shape.size() != 2 || positions_cpu.shape[1] != dims)
        throw std::invalid_argument("scene.mesh: positions must be (N, D)");
    const int64_t n = positions_cpu.shape[0];
    std::vector<float> pos = copy_to_f32(positions_cpu);

    const bool has_idx = opts.indices.has_value() && !opts.indices->empty();
    const bool has_norm = opts.normals.has_value() && !opts.normals->empty();
    const bool has_cols = opts.colors.has_value() && !opts.colors->empty();
    const bool has_vals = opts.values.has_value() && !opts.values->empty();
    const bool has_uvs = opts.uvs.has_value() && !opts.uvs->empty();
    const bool has_tex = opts.texture.has_value() && !opts.texture->empty();

    if (has_cols && has_vals)
        throw std::invalid_argument("scene.mesh: colors and values are mutually exclusive");
    if (has_uvs != has_tex)
        throw std::invalid_argument("scene.mesh: uvs and texture must be provided together");
    if (has_uvs && (has_cols || has_vals))
        throw std::invalid_argument("scene.mesh: texture/uvs are mutually exclusive with colors/values");
    if (has_norm && (opts.normals->shape.size() != 2 || opts.normals->shape[0] != n || opts.normals->shape[1] != 3))
        throw std::invalid_argument("scene.mesh: normals must have shape (V, 3)");
    if (has_vals && opts.values->numel() != n)
        throw std::invalid_argument("scene.mesh: values count mismatch");
    if (has_uvs && (opts.uvs->shape.size() != 2 || opts.uvs->shape[0] != n || opts.uvs->shape[1] != 2))
        throw std::invalid_argument("scene.mesh: uvs must have shape (V, 2)");
    if (has_idx) {
        const auto& is = opts.indices->shape;
        const bool ok_2d = (is.size() == 2 && is[1] == 3);
        const bool ok_1d = (is.size() == 1 && (is[0] % 3) == 0);
        if (!ok_2d && !ok_1d)
            throw std::invalid_argument("scene.mesh: indices must have shape (T, 3) or 1-D length divisible by 3");
    } else if ((n % 3) != 0) {
        throw std::invalid_argument("scene.mesh: unindexed vertex count must be a multiple of 3");
    }

    std::vector<float> normals = has_norm ? copy_to_f32(*opts.normals) : std::vector<float>{};
    std::vector<float> vals = has_vals ? copy_to_f32(*opts.values) : std::vector<float>{};
    std::vector<uint32_t> cols = has_cols ? extract_colors_rgba(*opts.colors, n) : std::vector<uint32_t>{};
    std::vector<float> uvs = has_uvs ? copy_to_f32(*opts.uvs) : std::vector<float>{};

    std::vector<uint32_t> vertices(static_cast<size_t>(n * 8), 0);
    std::vector<uint32_t> attributes(static_cast<size_t>(n * 3), 0);
    bool alpha = false;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t* v = vertices.data() + static_cast<size_t>(i * 8);
        for (int k = 0; k < dims; ++k) v[k] = f32_bits(pos[static_cast<size_t>(i * dims + k)]);
        v[3] = has_vals ? f32_bits(vals[static_cast<size_t>(i)]) : kNanBits;
        if (has_norm) {
            for (int k = 0; k < 3; ++k) v[4 + k] = f32_bits(normals[static_cast<size_t>(i * 3 + k)]);
        }
        if (has_cols) {
            v[7] = cols[static_cast<size_t>(i)];
            if ((v[7] >> 24) < 255) alpha = true;
        }
        uint32_t* attr = attributes.data() + static_cast<size_t>(i * 3);
        attr[0] = static_cast<uint32_t>(i);
        if (has_uvs) {
            attr[1] = f32_bits(uvs[static_cast<size_t>(i * 2 + 0)]);
            attr[2] = f32_bits(uvs[static_cast<size_t>(i * 2 + 1)]);
        }
    }

    PackedResource tex_res;
    tex_res.id = "tex";
    tex_res.stride = 4;
    if (has_tex) {
        PreparedSnapshot img = prepare_image_rgba(*opts.texture, /*allow_gray=*/false, /*raw=*/false);
        if (img.kind != CALIPER_NET_KIND_IMAGE || img.dtype != CALIPER_NET_DTYPE_U8 || img.shape.size() != 3 ||
            img.shape[2] != 4) {
            throw std::invalid_argument("scene.mesh: texture must be an RGB or RGBA image");
        }
        const uint32_t h = static_cast<uint32_t>(img.shape[0]);
        const uint32_t w = static_cast<uint32_t>(img.shape[1]);
        tex_res.bytes = std::move(img.data);
        tex_res.count = w * h;
        tex_res.width = w;
        tex_res.height = h;
        for (size_t k = 3; k < tex_res.bytes.size(); k += 4)
            if (tex_res.bytes[k] < 255) alpha = true;
    }

    std::vector<uint32_t> faces;
    if (has_idx) {
        std::vector<int32_t> raw_idx = copy_to_i32(*opts.indices);
        faces.resize(raw_idx.size());
        for (size_t i = 0; i < raw_idx.size(); ++i)
            faces[i] = n > 0 ? std::min<uint32_t>(static_cast<uint32_t>(std::max<int32_t>(0, raw_idx[i])),
                                                  static_cast<uint32_t>(n - 1))
                             : 0;
    } else {
        faces.resize(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) faces[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
    }
    std::vector<uint32_t> info = {alpha ? 1u : 0u};

    SceneBatch b;
    b.scene = scene;
    b.path = path;
    b.part = CALIPER_NET_PART_MESH;
    b.piece = "mesh";
    b.program_id = program_id;
    b.seq = seq;
    b.stamp_ns = stamp_ns;
    b.step = step;
    b.is_static = opts.is_static;
    if (opts.color.has_value()) set_rgba_param(b.params, *opts.color);
    if (has_vals) set_color_range_params(b.params, opts.cmap, opts.vmin, opts.vmax);
    set_bbox_stats(b.params, pos, n, dims, has_vals ? &vals : nullptr);

    b.names = {"positions"};
    if (has_idx) b.names.push_back("indices");
    if (has_norm) b.names.push_back("normals");
    if (has_cols) b.names.push_back("colors");
    if (has_vals) b.names.push_back("values");
    if (has_uvs) b.names.push_back("uvs");
    if (has_tex) b.names.push_back("texture");

    b.resources.push_back(std::move(tex_res));
    b.resources.push_back(make_u32_resource("vertices", vertices, 32));
    b.resources.push_back(make_u32_resource("attributes", attributes, 12));
    b.resources.push_back(make_u32_resource("info", info, 4));
    b.resources.push_back(make_u32_resource("faces", faces, 4));
    return b;
}

SceneBatch build_image_batch(const std::string& scene, const std::string& path,
                             const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                             const TensorView& pixels_cpu, const SceneImageOptions& opts) {
    uint32_t channels = 4;
    PreparedSnapshot img = prepare_image_rgba(pixels_cpu, /*allow_gray=*/true, /*raw=*/false, &channels);
    if (img.kind != CALIPER_NET_KIND_IMAGE || img.dtype != CALIPER_NET_DTYPE_U8 || img.shape.size() != 3 ||
        img.shape[2] != 4) {
        throw std::invalid_argument("scene.image: expected (H, W), (H, W, 3|4), or (3|4, H, W)");
    }
    const uint32_t h = static_cast<uint32_t>(img.shape[0]);
    const uint32_t w = static_cast<uint32_t>(img.shape[1]);
    std::vector<uint8_t> rgba = std::move(img.data);

    std::vector<uint32_t> info(kInfoStride / 4, 0);
    info[0] = w;
    info[1] = h;
    info[2] = channels;
    info[3] = 0;
    for (int k = 0; k < 4; ++k) info[4 + 4 * k + k] = f32_bits(1.0f);

    PackedResource px;
    px.id = "pixels";
    px.count = w * h;
    px.stride = 4;
    px.width = w;
    px.height = h;
    px.bytes = std::move(rgba);

    SceneBatch b;
    b.scene = scene;
    b.path = path;
    b.part = CALIPER_NET_PART_IMAGE;
    b.piece = "image";
    b.program_id = program_id;
    b.seq = seq;
    b.stamp_ns = stamp_ns;
    b.step = step;
    b.is_static = opts.is_static;
    b.params.set("form", CALIPER_NET_FORM_COLOR);
    b.params.set("opacity", opts.opacity);
    b.names = {"pixels"};
    b.resources.push_back(std::move(px));
    b.resources.push_back(make_u32_resource("info", info, kInfoStride));
    return b;
}

SceneBatch build_depth_batch(const std::string& scene, const std::string& path,
                             const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                             const TensorView& pixels_cpu, const SceneDepthOptions& opts) {
    if (pixels_cpu.shape.size() != 2) throw std::invalid_argument("scene.depth: expected (H, W)");
    const uint32_t h = static_cast<uint32_t>(pixels_cpu.shape[0]);
    const uint32_t w = static_cast<uint32_t>(pixels_cpu.shape[1]);
    const float scale = static_cast<float>(
        opts.scale.value_or(pixels_cpu.dtype == DType::U16 ? 0.001 : 1.0));
    std::vector<float> px = copy_to_f32(pixels_cpu);
    float lo = std::numeric_limits<float>::infinity();
    float hi = -std::numeric_limits<float>::infinity();
    bool any = false;
    for (float& v : px) {
        v *= scale;
        if (std::isfinite(v) && v != 0.0f) {
            if (!any || v < lo) lo = v;
            if (!any || v > hi) hi = v;
            any = true;
        }
    }
    std::vector<uint32_t> info(24, 0);
    info[0] = w;
    info[1] = h;
    info[2] = 1;
    info[3] = 4;
    for (int k = 0; k < 4; ++k) info[4 + 4 * k + k] = f32_bits(1.0f);
    if (any) {
        info[20] = f32_bits(lo);
        info[21] = f32_bits(hi);
        info[22] = f32_bits(1.0f);
    }

    PackedResource px_res;
    px_res.id = "pixels";
    px_res.count = w * h;
    px_res.stride = 4;
    px_res.width = w;
    px_res.height = h;
    px_res.format = CALIPER_NET_TEXTURE_R32UINT;
    px_res.bytes.resize(px.size() * 4);
    if (!px.empty()) std::memcpy(px_res.bytes.data(), px.data(), px_res.bytes.size());

    SceneBatch b;
    b.scene = scene;
    b.path = path;
    b.part = CALIPER_NET_PART_IMAGE;
    b.piece = "depth";
    b.program_id = program_id;
    b.seq = seq;
    b.stamp_ns = stamp_ns;
    b.step = step;
    b.is_static = opts.is_static;
    b.params.set("form", CALIPER_NET_FORM_DEPTH);
    b.params.set("scale", 1.0);
    b.params.set("cloud", opts.cloud);
    set_color_range_params(b.params, opts.cmap, opts.vmin, opts.vmax);
    Json st = Json::array();
    st.push(any ? Json(double(lo)) : Json());
    st.push(any ? Json(double(hi)) : Json());
    b.params.set("stats", std::move(st));
    b.names = {"pixels"};
    b.resources.push_back(std::move(px_res));
    b.resources.push_back(make_u32_resource("info", info, 96));
    return b;
}

SceneBatch build_segmentation_batch(const std::string& scene, const std::string& path,
                                    const std::string& program_id, uint64_t seq, uint64_t stamp_ns,
                                    uint64_t step, const TensorView& pixels_cpu,
                                    const SceneSegmentationOptions& opts) {
    if (pixels_cpu.shape.size() != 2) throw std::invalid_argument("scene.segmentation: expected (H, W)");
    const uint32_t h = static_cast<uint32_t>(pixels_cpu.shape[0]);
    const uint32_t w = static_cast<uint32_t>(pixels_cpu.shape[1]);
    std::vector<uint16_t> raw = copy_to_u16(pixels_cpu);
    std::vector<uint32_t> px_u32(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) px_u32[i] = static_cast<uint32_t>(raw[i]);

    std::vector<uint32_t> info(20, 0);
    info[0] = w;
    info[1] = h;
    info[2] = 1;
    info[3] = static_cast<uint32_t>(dtype_size(pixels_cpu.dtype));
    for (int k = 0; k < 4; ++k) info[4 + 4 * k + k] = f32_bits(1.0f);

    PackedResource px_res;
    px_res.id = "pixels";
    px_res.count = w * h;
    px_res.stride = 4;
    px_res.width = w;
    px_res.height = h;
    px_res.format = CALIPER_NET_TEXTURE_R32UINT;
    px_res.bytes.resize(px_u32.size() * 4);
    if (!px_u32.empty()) std::memcpy(px_res.bytes.data(), px_u32.data(), px_res.bytes.size());

    std::vector<uint32_t> palette(65536, 0);

    SceneBatch b;
    b.scene = scene;
    b.path = path;
    b.part = CALIPER_NET_PART_IMAGE;
    b.piece = "segmentation";
    b.program_id = program_id;
    b.seq = seq;
    b.stamp_ns = stamp_ns;
    b.step = step;
    b.is_static = opts.is_static;
    b.params.set("form", CALIPER_NET_FORM_SEGMENTATION);
    b.params.set("opacity", opts.opacity);
    b.names = {"pixels"};
    b.resources.push_back(std::move(px_res));
    b.resources.push_back(make_u32_resource("palette", palette, 4));
    b.resources.push_back(make_u32_resource("info", info, 80));
    return b;
}

SceneBatch build_camera_batch(const std::string& scene, const std::string& path, uint64_t seq,
                              uint64_t stamp_ns, uint64_t step, const SceneCameraOptions& opts) {
    if (opts.fx <= 0 || opts.fy <= 0 || opts.width < 1 || opts.height < 1)
        throw std::invalid_argument("scene.camera: fx, fy, width, height must be positive");
    SceneBatch b;
    b.scene = scene;
    b.path = path;
    b.part = CALIPER_NET_PART_CAMERA;
    b.seq = seq;
    b.stamp_ns = stamp_ns;
    b.step = step;
    b.is_static = opts.is_static;
    b.params.set("fx", opts.fx);
    b.params.set("fy", opts.fy);
    b.params.set("cx", opts.cx);
    b.params.set("cy", opts.cy);
    b.params.set("width", static_cast<int64_t>(opts.width));
    b.params.set("height", static_cast<int64_t>(opts.height));
    b.params.set("convention", opts.convention.empty() ? CALIPER_NET_CONVENTION_RDF : opts.convention);
    if (opts.plane_distance.has_value()) b.params.set("plane_distance", *opts.plane_distance);
    return b;
}

}  // namespace caliper::detail
