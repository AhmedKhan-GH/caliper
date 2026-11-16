#include "recording/frame_info.h"

#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"

#include <cctype>
#include <cstring>

namespace caliper_rec {

using caliper_net::Json;
namespace wire = caliper_net::wire;

namespace {

bool fail(std::string* err, const std::string& why) {
    if (err) *err = why;
    return false;
}

bool get_string(const Json& m, const char* key, std::string* out, bool required, std::string* err) {
    const Json* v = m.find(key);
    if (!v || v->is_null()) {
        if (required) return fail(err, std::string("'") + key + "' is missing");
        return true;
    }
    if (!v->is_string()) return fail(err, std::string("'") + key + "' is not a string");
    *out = v->as_string();
    return true;
}

bool get_bool(const Json& m, const char* key, bool* out, std::string* err) {
    const Json* v = m.find(key);
    if (!v || v->is_null()) return true;
    if (!v->is_bool()) return fail(err, std::string("'") + key + "' is not a boolean");
    *out = v->as_bool();
    return true;
}

// The stamp of an item: section "stamp" i64 (T,), or "stamps" i64 (M, T), of which
// the last row is the item's stamp. T is 1 to 8.
bool read_stamp(const wire::Frame& f, std::vector<int64_t>* out, std::string* err) {
    const wire::Section* one = f.section("stamp");
    const wire::Section* many = f.section("stamps");
    if (one && many) return fail(err, "both 'stamp' and 'stamps' sections");
    const wire::Section* s = one ? one : many;
    if (!s) return true;
    if (s->encoding != CALIPER_NET_ENCODING_RAW || s->dtype != CALIPER_NET_DTYPE_I64)
        return fail(err, "section '" + s->name + "' is not a raw i64 array");
    int64_t rows = 1, t = 0;
    if (one) {
        if (s->shape.size() != 1) return fail(err, "section 'stamp' is not of shape (T,)");
        t = s->shape[0];
    } else {
        if (s->shape.size() != 2) return fail(err, "section 'stamps' is not of shape (M, T)");
        rows = s->shape[0];
        t = s->shape[1];
        if (rows < 1) return fail(err, "section 'stamps' has no row");
    }
    if (t < 1 || t > (int64_t)kMaxTimelines) return fail(err, "a stamp of " + std::to_string(t) + " timelines");
    out->resize((size_t)t);
    std::memcpy(out->data(), s->data + (size_t)(rows - 1) * (size_t)t * 8, (size_t)t * 8);
    return true;
}

bool path_ok(const std::string& p) { return wire::entity_path_ok(p); }

}  // namespace

uint32_t part_bit(const std::string& part) {
    if (part == "transform") return kPartTransform;
    if (part == "camera") return kPartCamera;
    if (part == "points") return kPartPoints;
    if (part == "lines") return kPartLines;
    if (part == "arrows") return kPartArrows;
    if (part == "boxes") return kPartBoxes;
    if (part == "mesh") return kPartMesh;
    if (part == "image") return kPartImage;
    return 0;
}

const char* kind_name(int64_t kind) {
    switch (kind) {
        case CALIPER_NET_KIND_HEATMAP: return "heatmap";
        case CALIPER_NET_KIND_IMAGE: return "image";
        case CALIPER_NET_KIND_POINTS: return "points";
        case CALIPER_NET_KIND_SERIES: return "series";
        case CALIPER_NET_KIND_HISTOGRAM: return "histogram";
        case CALIPER_NET_KIND_SCENE: return "scene";
        case kKindText: return "text";
        case kKindBars: return "bars";
        default: return "";
    }
}

std::string item_kind_name(const FrameInfo& info) {
    if (info.item == ItemKind::kViews || info.item == ItemKind::kControls) return "session";
    return kind_name(info.kind);
}

bool describe_frame(const uint8_t* frame, size_t n, FrameInfo* out, std::string* err) {
    wire::Frame f;
    wire::FrameError fe;
    if (!wire::decode_frame(frame, n, &f, &fe)) return fail(err, "frame: " + fe.reason + ": " + fe.message);
    FrameInfo info;
    info.type = f.type;
    info.minor = f.minor;
    bool first = true;
    for (const auto& s : f.sections)
        if (first || s.size > info.largest_size) {
            first = false;
            info.largest_size = s.size;
            info.largest_offset = s.offset;
        }
    const Json& m = f.meta;
    bool is_static = false, state = false;
    if (!get_bool(m, "static", &is_static, err) || !get_bool(m, "state", &state, err)) return false;
    if (is_static) info.flags |= kFlagStatic;
    if (state) info.flags |= kFlagState;
    switch (f.type) {
        case CALIPER_NET_MSG_VIEWS: {
            info.item = ItemKind::kViews;
            const Json* views = m.find("views");
            if (!views || !views->is_array()) return fail(err, "VIEWS: 'views' is not a list");
            for (const Json& v : views->items()) {
                const Json* id = v.find("id");
                const Json* name = v.find("name");
                const Json* kind = v.find("kind");
                ViewDecl d;
                if (!v.is_object() || !id || !id->get_u64(&d.id) || !name || !name->is_string() || !kind ||
                    !kind->get_i64(&d.kind))
                    return fail(err, "VIEWS: a view without an id, a name and a kind");
                d.name = name->as_string();
                info.views.push_back(std::move(d));
            }
            if (const Json* tl = m.find("timelines"); tl && !tl->is_null()) {
                if (!tl->is_array() || tl->size() > kMaxTimelines)
                    return fail(err, "VIEWS: 'timelines' is not a list of at most 8");
                info.has_timelines = true;
                for (const Json& t : tl->items()) {
                    TimelineDecl d;
                    if (!t.is_object() || !get_string(t, "name", &d.name, true, err) ||
                        !get_string(t, "kind", &d.kind, true, err) || !get_bool(t, "epoch", &d.epoch, err))
                        return fail(err, "VIEWS: a timeline needs a name and a kind");
                    if (d.name.empty() || d.name.size() > 63 || (d.kind != "sequence" && d.kind != "time"))
                        return fail(err, "VIEWS: timeline '" + d.name + "' breaks the grammar");
                    for (char c : d.name)
                        if (!(std::isalnum((unsigned char)c) || c == '_' || c == '.' || c == '-'))
                            return fail(err, "VIEWS: timeline '" + d.name + "' breaks the grammar");
                    info.timelines.push_back(std::move(d));
                }
            }
            break;
        }
        case CALIPER_NET_MSG_CONTROLS:
            info.item = ItemKind::kControls;
            break;
        case CALIPER_NET_MSG_SNAPSHOT: {
            info.item = ItemKind::kSnapshot;
            if (!get_string(m, "view", &info.view, true, err)) return false;
            const Json* kind = m.find("kind");
            if (!kind || !kind->get_i64(&info.kind)) return fail(err, "SNAPSHOT: 'kind' is not an integer");
            if (!*kind_name(info.kind) || info.kind == CALIPER_NET_KIND_SERIES || info.kind == CALIPER_NET_KIND_SCENE ||
                info.kind == kKindText)
                return fail(err, "SNAPSHOT of kind " + std::to_string(info.kind));
            break;
        }
        case CALIPER_NET_MSG_SERIES:
            info.item = ItemKind::kSeries;
            info.kind = CALIPER_NET_KIND_SERIES;
            if (!get_string(m, "view", &info.view, true, err)) return false;
            break;
        case kMsgText:
            info.item = ItemKind::kText;
            info.kind = kKindText;
            if (!get_string(m, "view", &info.view, true, err)) return false;
            break;
        case CALIPER_NET_MSG_SCENE_UPDATE:
            info.item = ItemKind::kSceneUpdate;
            info.kind = CALIPER_NET_KIND_SCENE;
            if (!get_string(m, "view", &info.view, true, err) || !get_string(m, "path", &info.path, true, err) ||
                !get_string(m, "part", &info.part, true, err))
                return false;
            if (!path_ok(info.path)) return fail(err, "SCENE_UPDATE: entity path '" + info.path + "' breaks the grammar");
            if (part_bit(info.part) == 0 || info.part == "transform")
                return fail(err, "SCENE_UPDATE: unknown part '" + info.part + "'");
            break;
        case kMsgSceneTransforms: {
            info.item = ItemKind::kSceneTransforms;
            info.kind = CALIPER_NET_KIND_SCENE;
            if (!get_string(m, "view", &info.view, true, err)) return false;
            const Json* paths = m.find("paths");
            if (!paths || !paths->is_array() || paths->size() == 0 || paths->size() > 1024)
                return fail(err, "SCENE_TRANSFORMS: 'paths' is not a list of 1 to 1,024 paths");
            for (const Json& p : paths->items()) {
                if (!p.is_string() || !path_ok(p.as_string()) || p.as_string().empty())
                    return fail(err, "SCENE_TRANSFORMS: a path breaks the grammar");
                info.paths.push_back(p.as_string());
            }
            break;
        }
        case CALIPER_NET_MSG_SCENE_CLEAR: {
            info.item = ItemKind::kSceneClear;
            info.kind = CALIPER_NET_KIND_SCENE;
            if (!get_string(m, "view", &info.view, true, err) || !get_string(m, "path", &info.path, true, err))
                return false;
            if (!path_ok(info.path)) return fail(err, "SCENE_CLEAR: entity path '" + info.path + "' breaks the grammar");
            bool recursive = false, reset = false;
            if (!get_bool(m, "recursive", &recursive, err) || !get_bool(m, "reset", &reset, err)) return false;
            if (recursive) info.flags |= kFlagRecursive;
            if (reset) info.flags |= kFlagReset;
            const Json* parts = m.find("parts");
            if (!parts || parts->is_null()) {
                info.clear_parts = kPartAll;
            } else {
                if (!parts->is_array()) return fail(err, "SCENE_CLEAR: 'parts' is not a list");
                for (const Json& p : parts->items()) {
                    const uint32_t bit = p.is_string() ? part_bit(p.as_string()) : 0;
                    if (!bit) return fail(err, "SCENE_CLEAR: unknown part in 'parts'");
                    info.clear_parts |= bit;
                }
            }
            break;
        }
        case kMsgSceneClasses:
            info.item = ItemKind::kSceneClasses;
            info.kind = CALIPER_NET_KIND_SCENE;
            if (!get_string(m, "view", &info.view, true, err)) return false;
            break;
        default:
            return fail(err, std::string("message type ") + wire::type_name(f.type) + " (" + std::to_string(f.type) +
                                 ") is not stored in a recording");
    }
    if (info.item != ItemKind::kViews && info.item != ItemKind::kControls && info.view.empty())
        return fail(err, "an empty view name");
    if (!read_stamp(f, &info.stamp, err)) return false;
    if ((info.flags & kFlagStatic) && !info.stamp.empty()) return fail(err, "a static item with a stamp");
    *out = std::move(info);
    return true;
}

}  // namespace caliper_rec
