#pragma once
// scene_packer.h: 3.2 library-piece binary packers and scene state/frame
// generation matching python/caliper/_scene_pieces.py and _net_scene.py.
#include "caliper/caliper.hpp"
#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#include "net/ws.h"

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace caliper::detail {

// Default 16-entry categorical palette (same order as caliper_scene::kPalette).
inline constexpr std::array<std::array<uint8_t, 4>, 16> kSceneDefaultPalette = {{
    {31, 119, 180, 255},  {255, 127, 14, 255},  {44, 160, 44, 255},   {214, 39, 40, 255},
    {148, 103, 189, 255}, {140, 86, 75, 255},   {227, 119, 194, 255}, {127, 127, 127, 255},
    {188, 189, 34, 255},  {23, 190, 207, 255},  {174, 199, 232, 255}, {255, 187, 120, 255},
    {152, 223, 138, 255}, {255, 152, 150, 255}, {197, 176, 213, 255}, {196, 156, 148, 255},
}};

struct PackedResource {
    std::string id;
    uint32_t count = 0;
    uint32_t stride = 4;
    std::vector<uint8_t> bytes;
    std::optional<uint32_t> width;
    std::optional<uint32_t> height;
    std::optional<std::string> format;   // e.g. "r32uint" for depth/segmentation
    std::optional<std::string> element;  // "u8" or "u16" for narrow buffers
    std::optional<uint32_t> elements;    // element count for narrow buffers
};

struct SceneBatch {
    std::string scene;
    std::string path;
    std::string part;             // points, lines, arrows, boxes, mesh, image, camera
    std::string piece;            // points, lines, arrows, boxes, mesh, image, depth, segmentation ("" for camera)
    std::string program_id;       // "scene.<n>" ("" for camera)
    uint64_t seq = 0;
    uint64_t stamp_ns = 0;
    uint64_t step = 0;
    bool is_static = false;
    caliper_net::Json params = caliper_net::Json::object();
    std::vector<std::string> names;            // PART_SECTIONS subset present in batch
    std::vector<PackedResource> resources;     // packed piece resources (empty for camera)
};

struct SceneTransformItem {
    std::string path;
    uint64_t seq = 0;
    uint64_t stamp_ns = 0;
    bool is_static = false;
    std::array<float, 16> matrix{};
};

struct SceneClassesItem {
    uint64_t seq = 0;
    uint64_t stamp_ns = 0;
    bool is_static = false;
    caliper_net::Json classes = caliper_net::Json::array();
};

struct SceneClearItem {
    std::string path;
    uint64_t seq = 0;
    uint64_t stamp_ns = 0;
    bool recursive = true;
    bool is_static = false;
};

struct SceneSub {
    caliper_net::ConnId conn = 0;
    uint32_t sub = 0;
    bool piece_form = false;
    double interval_s = 0.0;
    std::map<std::pair<std::string, std::string>, uint64_t> last_sent_ns;
    std::deque<caliper_net::SharedBytes> pending_state;
};

// Encodes one PackedResource as 1 or more RESOURCE wire frames (splitting at 8 MiB).
std::vector<caliper_net::SharedBytes> encode_resource_frames(
    const std::string& program_id, const PackedResource& res, uint64_t step,
    uint64_t* next_split_version);

// Encodes a SceneBatch (its RESOURCE frames followed by piece-form SCENE_UPDATE,
// or metadata-only SCENE_UPDATE for cameras) for a specific subscription.
std::vector<caliper_net::SharedBytes> encode_scene_batch(
    uint32_t sub, const std::string& view, const SceneBatch& batch, bool state, bool piece_form,
    uint64_t* next_split_version);

// Encodes SCENE_TRANSFORMS, SCENE_CLASSES, SCENE_CLEAR.
caliper_net::SharedBytes encode_scene_transforms(
    uint32_t sub, const std::string& view, const std::vector<SceneTransformItem>& items, bool is_static,
    bool state);
caliper_net::SharedBytes encode_scene_classes(
    uint32_t sub, const std::string& view, const SceneClassesItem& item, bool state);
caliper_net::SharedBytes encode_scene_clear(
    uint32_t sub, const std::string& view, const SceneClearItem& item, bool state, bool reset = false);

// Scene state holder (one per named scene in a Session).
struct SceneRecord {
    std::string name;
    bool is_3d = true;
    std::string up = "+y";
    std::string units = "m";
    double rate_hz = kDefaultRateHz;
    caliper_net::Json view_camera;
    uint64_t seq = 0;

    // Retained state for late subscribers
    std::map<std::pair<std::string, std::string>, SceneBatch> static_batches;
    std::map<std::pair<std::string, std::string>, SceneBatch> held_batches;
    std::map<std::string, SceneBatch> cameras;
    std::map<std::string, SceneTransformItem> transforms;
    std::optional<SceneClassesItem> classes;

    // Active subscriptions
    std::vector<SceneSub> subs;

    caliper_net::Json info_json() const;
    caliper_net::Json to_view_json(uint64_t id) const;
    uint64_t next_seq() { return ++seq; }
    bool under_camera(const std::string& path) const;
    int dims_at(const std::string& path) const;
    void apply_clear(const SceneClearItem& c);
    std::vector<caliper_net::SharedBytes> initial_state_frames(
        uint32_t sub, bool piece_form, uint64_t stamp_ns, uint64_t* next_split_version) const;
};

// Packing helpers for each scene primitive (CPU TensorViews expected).
SceneBatch build_boxes_batch(const std::string& scene, const std::string& path, int dims,
                             const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                             const TensorView& centers_cpu, const TensorView& half_sizes_cpu,
                             const SceneBoxesOptions& opts);
SceneBatch build_points_batch(const std::string& scene, const std::string& path, int dims,
                              const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                              const TensorView& positions_cpu, const ScenePointsOptions& opts);
SceneBatch build_lines_batch(const std::string& scene, const std::string& path, int dims,
                             const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                             const TensorView& positions_cpu, const SceneLinesOptions& opts);
SceneBatch build_arrows_batch(const std::string& scene, const std::string& path, int dims,
                              const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                              const TensorView& origins_cpu, const TensorView& vectors_cpu,
                              const SceneArrowsOptions& opts);
SceneBatch build_mesh_batch(const std::string& scene, const std::string& path, int dims,
                            const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                            const TensorView& positions_cpu, const SceneMeshOptions& opts);
SceneBatch build_image_batch(const std::string& scene, const std::string& path,
                             const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                             const TensorView& pixels_cpu, const SceneImageOptions& opts);
SceneBatch build_depth_batch(const std::string& scene, const std::string& path,
                             const std::string& program_id, uint64_t seq, uint64_t stamp_ns, uint64_t step,
                             const TensorView& pixels_cpu, const SceneDepthOptions& opts);
SceneBatch build_segmentation_batch(const std::string& scene, const std::string& path,
                                    const std::string& program_id, uint64_t seq, uint64_t stamp_ns,
                                    uint64_t step, const TensorView& pixels_cpu,
                                    const SceneSegmentationOptions& opts);
SceneBatch build_camera_batch(const std::string& scene, const std::string& path, uint64_t seq,
                              uint64_t stamp_ns, uint64_t step, const SceneCameraOptions& opts);

}  // namespace caliper::detail
