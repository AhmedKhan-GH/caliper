// The shapes of a scene view drawn by the library pieces (scene_pieces.h).
//
// Each writer below writes the published resources of its piece as that piece's derive half
// writes them from the same arrays (src/builder/programs/library/pieces/<name>/1/derive.wgsl),
// with three differences that the host decides: the colormap's range is the batch's resolved
// vmin and vmax (range 0, as the scene view resolves the producer's stats), the class colors are
// the scene's class table, and the pose and the depth offset are in the program's matrix, so that
// a piece draws the batch where the scene core draws it, composed in double and rounded to f32
// once, as the scene core composes its matrices.
#include "draw/scene_pieces.h"
#include "draw/library_pieces.h"

#include "../../caliper_codes.gen.h"
#include "scene/scene_math.h"

#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/blueprint/blueprint.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>

namespace caliper_draw {

namespace cs = caliper_builder::blueprint;
namespace cp = caliper_builder::programs;
namespace wire = caliper_net::wire;
using caliper_scene::Batch;
using caliper_scene::EntityId;
using caliper_scene::Mat4;
using caliper_scene::Primitive;

namespace {

constexpr std::uint32_t kNanBits = 0x7fc00000u;
constexpr std::uint32_t kNone = 0xffffffffu;

constexpr std::uint64_t kPaletteSize = 65536;

// The resource limit from the installed library piece manifest.
std::uint64_t capacity(const char* piece, const char* resource) {
    if (const cs::Piece* p = ScenePieces::library_piece(piece))
        for (const auto& r : p->resources)
            if (r.id == resource)   // a texture holds its most texels, image@1's pixels among them
                return r.kind == cs::ResourceKind::texture ? cs::texture_texels(r) : std::uint64_t(r.count);
    return std::numeric_limits<std::uint64_t>::max();
}

std::uint32_t bits_of(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

float float_of(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void put(std::vector<std::uint8_t>& out, std::size_t at, const void* p, std::size_t n) { std::memcpy(out.data() + at, p, n); }

// A section of the part with `cols` values a row (0: one value a row) of `elem` bytes: its rows,
// or -1 when the section is absent, is not raw, has another dtype or rank, or holds fewer bytes
// than its shape needs.
int64_t rows_of(const wire::Section* s, int64_t dtype, std::size_t elem, int64_t cols) {
    if (!s || s->encoding != CALIPER_NET_ENCODING_RAW || s->dtype != dtype || !s->data) return -1;
    if (cols == 0 ? s->shape.size() != 1 : (s->shape.size() != 2 || s->shape[1] != cols)) return -1;
    const int64_t n = s->shape[0];
    if (n < 0) return -1;
    const uint64_t need = uint64_t(n) * uint64_t(cols == 0 ? 1 : cols) * elem;
    if (uint64_t(n) > (uint64_t(1) << 40) || s->size < need) return -1;
    return n;
}

// The (N, D) f32 rows of a section as positions: x, then y and z where D has them.
struct Rows {
    const float* p = nullptr;
    int64_t n = 0;
    int64_t d = 0;
    float at(int64_t i, int a) const { return a < d ? p[i * d + a] : 0.0f; }
};
bool rows(const wire::Section* s, Rows* out) {
    if (!s || s->shape.size() != 2) return false;
    const int64_t d = s->shape[1];
    if (d < 1 || d > 4) return false;
    const int64_t n = rows_of(s, CALIPER_NET_DTYPE_F32, 4, d);
    if (n < 0) return false;
    out->p = reinterpret_cast<const float*>(s->data);
    out->n = n;
    out->d = d;
    return true;
}

// The color source of a part: packed RGBA from `colors` (mode 2), the bits of `values` (mode 1),
// the class ids (written later from the class table), or none (mode 0); k rows, 1 for all.
struct Source {
    std::uint32_t mode = 0;
    std::vector<std::uint32_t> bits;   // per row
    std::vector<std::int32_t> ids;     // class ids, per row
    bool alpha = false;                // a packed alpha below 255
    std::uint32_t at(uint64_t i) const {
        if (bits.empty()) return kNanBits;
        if (bits.size() == 1) return bits[0];
        return i < bits.size() ? bits[std::size_t(i)] : kNanBits;
    }
};
bool source_of(const wire::SceneUpdate& u, Source* out, std::string* why) {
    if (const wire::Section* c = u.array("colors")) {
        const int64_t k = rows_of(c, CALIPER_NET_DTYPE_U8, 1, 4);
        if (k < 0) return *why = "colors of another shape", false;
        out->mode = 2;
        out->bits.resize(std::size_t(k));
        std::memcpy(out->bits.data(), c->data, std::size_t(k) * 4);   // r | g << 8 | b << 16 | a << 24
        for (std::uint32_t b : out->bits) out->alpha = out->alpha || (b >> 24) < 255u;
    } else if (const wire::Section* v = u.array("values")) {
        const int64_t k = rows_of(v, CALIPER_NET_DTYPE_F32, 4, 0);
        if (k < 0) return *why = "values of another shape", false;
        out->mode = 1;
        out->bits.resize(std::size_t(k));
        std::memcpy(out->bits.data(), v->data, std::size_t(k) * 4);
    } else if (const wire::Section* ids = u.array("class_ids")) {
        const int64_t k = rows_of(ids, CALIPER_NET_DTYPE_I32, 4, 0);
        if (k < 0) return *why = "class ids of another shape", false;
        out->mode = 3;
        out->ids.resize(std::size_t(k));
        std::memcpy(out->ids.data(), ids->data, std::size_t(k) * 4);
    }
    return true;
}

std::uint32_t class_color(const std::vector<std::uint32_t>& texels, std::int32_t id) {
    if (id < 0 || id > 65535 || texels.size() < 65536) return caliper_scene::kDefaultRgba;
    return texels[std::size_t(id)];
}

// The range and flags of `info` for lines@1 and arrows@1: the finite range of the values, bit 0
// for a NaN or no value, bit 1 for a packed alpha below 255.
void info_of(const Source& s, std::uint64_t rows, std::vector<std::uint8_t>* out) {
    float lo = 0, hi = 0;
    std::uint32_t flags = 0;
    bool seen = false;
    for (std::uint32_t b : s.bits) {
        if ((b >> 24) < 255u) flags |= 2u;
        const float v = float_of(b);
        if (std::isnan(v)) {
            flags |= 1u;
            continue;
        }
        lo = seen ? std::min(lo, v) : v;
        hi = seen ? std::max(hi, v) : v;
        seen = true;
    }
    if (s.bits.size() > 1 && s.bits.size() < rows) flags |= 1u;   // rows past the end read NaN
    if (!seen) flags |= 1u;
    out->assign(12, 0);
    put(*out, 0, &lo, 4);
    put(*out, 4, &hi, 4);
    put(*out, 8, &flags, 4);
}

}  // namespace

// What one part of one layer became: the piece, its resources and what its params need beyond
// the batch, or the kind of error when no piece draws it.
struct ScenePieces::Converted {
    std::string piece;
    InputError error = InputError::none;
    std::vector<PieceBatch::Resource> resources;
    std::vector<std::pair<std::string, double>> params;   // an override's
    bool is_override = false;
    bool received = false;            // the resources came in the piece form
    std::uint64_t generation = 0;
    std::uint64_t count = 0;          // items, for the default point size
    std::uint32_t color_mode = 0;
    std::uint32_t mode = 0, color_per = 0, shading = 0, indexed = 0;
    std::uint32_t width = 0, height = 0;   // an image's pixels
    // Class ids, written into the resource from the class table at each change of the table.
    std::vector<std::int32_t> class_ids;
    std::uint64_t classes_revision = ~0ull;
    std::size_t class_resource = 0;   // the resource whose class colors follow the table
};

// One program of the frame: the batch it draws and what each frame gives it.
struct ScenePieces::Program {
    std::string id;
    std::string path;
    Primitive primitive = Primitive::Points;
    std::shared_ptr<Converted> conv;
    const cs::Piece* piece = nullptr;
    std::uint32_t pick_id = 0;
    std::vector<std::uint8_t> params;
    Mat4 model;
    bool overlay = false;
    int depth_offset = 0;
    // The scene core's draw groups: opaque (0) then translucent (1); on a camera's image plane the
    // images first (sub 0) and then that camera's 2-D entities (sub 1).
    int group = 0, sub = 0;
    bool translucent = false;
    bool is_image = false;
    bool frustum = false;       // frustum@1 over a camera entity, not a batch
    std::uint32_t camera = 0;   // the index of the camera of the batch's pixel space, 0 for none
    std::uint32_t dims = 3;     // the scene core's dims of the batch: 2 in 2-D and in a pixel space
    double through_fx = 0;      // the focal length in pixels of the camera looked through
    bool given = false;                 // the runtime holds the resources of given_generation
    std::uint64_t given_generation = 0;
    bool fixed = false;   // a mark drawn with `clip` alone, as the dim of a selection
    Mat4 clip;
};

// The feed of the highlight's programs: ScenePieces::marks_, drawn after every other program.
class ScenePieces::Marks final : public DrawFeed {
public:
    explicit Marks(ScenePieces& owner) : owner_(owner) {}
    std::uint64_t revision() const override { return owner_.marks_revision_; }
    std::vector<PanelProgram> programs() const override {
        std::vector<PanelProgram> out;
        for (const auto& pr : owner_.marks_) {
            PanelProgram p;
            p.piece = *pr->piece;
            p.instance.program = pr->id;
            p.instance.panel = "scene";
            p.instance.from = caliper_builder::blueprint::PieceFrom::library;   // the host's own piece
            p.pick_id = pr->pick_id;
            p.revision = std::hash<std::string>{}(pr->conv->piece);
            out.push_back(std::move(p));
        }
        return out;
    }
    void frame(DrawRuntime& runtime, FrameInputs* in) override {
        for (auto& pr : owner_.marks_)
            if (pr->id == runtime.instance().program) return owner_.frame_of(*pr, runtime, in);
    }
    void status(const DrawRuntime&) override {}

private:
    ScenePieces& owner_;
};

namespace {
const char* const kInputErrorNames[] = {"points of another shape", "lines of another shape", "arrows of another shape", "boxes of another shape", "mesh of another shape", "image of another shape", "depth image of another shape", "mask of another shape", "points above the piece's capacity", "segments above the piece's capacity", "arrows above the piece's capacity", "boxes above the piece's capacity", "mesh vertices above the piece's capacity", "mesh triangles above the piece's capacity", "image pixels above the piece's capacity", "depth pixels above the piece's capacity", "mask pixels above the piece's capacity", "point size outside 1 to 64 pixels", "width above 128 pixels", "box edge width outside 0.5 to 64 pixels", "depth cloud in a moved pixel space", "batch without arrays to convert", "piece stopped by its runtime", "no library piece"};
static_assert(sizeof kInputErrorNames / sizeof kInputErrorNames[0] == std::size_t(InputError::count),
              "a name for each kind of error");
}  // namespace

const char* input_error_message(InputError kind) {
    const std::size_t k = std::size_t(kind);
    return k < std::size_t(InputError::count) ? kInputErrorNames[k] : "";
}


const cs::Piece* ScenePieces::library_piece(const std::string& name) { return caliper_draw::library_piece(name); }

ScenePieces::ScenePieces() = default;
ScenePieces::~ScenePieces() = default;

namespace {

using Converted = ScenePieces::Converted;

bool too_many(Converted& c, uint64_t n, uint64_t most, InputError kind) {
    if (n <= most) return false;
    c.error = kind;
    return true;
}

void points_of(const wire::SceneUpdate& u, const Batch& b, Converted& c) {
    c.piece = "points";
    Rows pos;
    std::string why;
    Source src;
    if (!rows(u.array("positions"), &pos) || !source_of(u, &src, &why)) return void(c.error = InputError::points_shape);
    if (too_many(c, uint64_t(pos.n), capacity("points", "points"), InputError::points_capacity)) return;
    // Radii in scene units (radius_mode 1), in position.w as the derive half writes them: one for
    // each point from `radii`, or the one `radius` for all, as the scene view's batch holds them.
    const float* radii = nullptr;
    float radius = 1.0f;
    if (b.array(caliper_scene::Role::Radii)) {
        if (const wire::Section* r = u.array("radii")) {
            if (rows_of(r, CALIPER_NET_DTYPE_F32, 4, 0) < pos.n) return void(c.error = InputError::points_shape);
            radii = reinterpret_cast<const float*>(r->data);
        } else if (const caliper_net::Json* one = u.params.find("radius"); one && one->is_number()) {
            radius = float(one->as_double());
        } else {
            return void(c.error = InputError::points_shape);
        }
        c.mode = 1;
    }
    c.count = uint64_t(pos.n);
    c.color_mode = src.mode == 3 ? 2 : src.mode;
    std::vector<std::uint8_t> out(std::size_t(pos.n) * 32, 0);
    for (int64_t i = 0; i < pos.n; ++i) {
        const float p[4] = {pos.at(i, 0), pos.at(i, 1), pos.at(i, 2), radii ? radii[i] : radius};
        const std::uint32_t bits = src.mode == 3 ? 0u : src.at(uint64_t(i)), index = std::uint32_t(i);
        put(out, std::size_t(i) * 32, p, 16);
        put(out, std::size_t(i) * 32 + 16, &bits, 4);
        put(out, std::size_t(i) * 32 + 20, &index, 4);
    }
    if (src.mode == 3) {
        c.class_ids = src.ids;
        c.class_resource = 0;
    }
    c.resources.push_back({"points", std::uint32_t(pos.n), std::move(out)});
}

// points@1's resource as the piece form carried it, with the arrays the update lists (`u` is the
// classic form rebuilt from the resource, thus its arrays name the color source): the bytes are the
// derive half's, but a class id in `bits`, whose color sync() writes from the scene's table.
void points_received(const wire::SceneUpdate& u, const Batch& b, const std::vector<wire::Section>& received, Converted& c) {
    c.piece = "points";
    const wire::Section* r = nullptr;
    for (const wire::Section& s : received)
        if (s.name == "points") r = &s;
    if (!r || r->shape.size() != 2 || r->shape[1] != 32 || r->size != std::size_t(r->shape[0]) * 32)
        return void(c.error = InputError::points_shape);
    const uint64_t n = uint64_t(r->shape[0]);
    if (too_many(c, n, capacity("points", "points"), InputError::points_capacity)) return;
    c.mode = b.array(caliper_scene::Role::Radii) ? 1 : 0;
    c.count = n;
    const bool ids = u.array("class_ids") && !u.array("colors") && !u.array("values");
    c.color_mode = u.array("colors") || ids ? 2 : u.array("values") ? 1 : 0;
    std::vector<std::uint8_t> out(r->data, r->data + r->size);
    if (ids) {
        c.class_ids.resize(std::size_t(n));
        for (uint64_t i = 0; i < n; ++i) std::memcpy(&c.class_ids[std::size_t(i)], r->data + i * 32 + 16, 4);
        c.class_resource = 0;
    }
    c.resources.push_back({"points", std::uint32_t(n), std::move(out)});
    c.received = true;
}

// image@1's resources of a color image as the piece form carried them: "pixels" the texels of an
// rgba8unorm texture of the image's size, one packed RGBA a pixel, and "info" its size, channels and
// the identity pose, which the piece draws as they came.
void image_received(const Batch& b, const std::vector<wire::Section>& received, Converted& c) {
    c.piece = "image";
    const wire::Section *px = nullptr, *info = nullptr;
    for (const wire::Section& s : received) {
        if (s.name == "pixels") px = &s;
        if (s.name == "info") info = &s;
    }
    const uint64_t w = b.image_width, h = b.image_height, n = w * h;
    c.width = std::uint32_t(w);
    c.height = std::uint32_t(h);
    c.count = n;
    if (!px || !info || px->size != n * 4 || info->size != 80 || px->shape.size() != 3 ||
        uint64_t(px->shape[0]) != h || uint64_t(px->shape[1]) != w)
        return void(c.error = InputError::image_shape);
    if (too_many(c, n, capacity("image", "pixels"), InputError::image_pixels_capacity)) return;
    PieceBatch::Resource texels{"pixels", std::uint32_t(n), std::vector<std::uint8_t>(px->data, px->data + px->size)};
    texels.width = c.width;
    texels.height = c.height;
    c.resources.push_back(std::move(texels));
    c.resources.push_back({"info", 1, std::vector<std::uint8_t>(info->data, info->data + info->size)});
    c.received = true;
}

// Received resources already hold the library layout. Only host metadata and class colors need
// interpretation. Source resources remain outside the draw graph.
void shape_received(const wire::SceneUpdate& u, const Batch& b,
                    const std::vector<wire::Section>& received, Converted& c) {
    const auto primitive = b.primitive;
    c.piece = primitive == Primitive::Lines ? "lines" : primitive == Primitive::Arrows ? "arrows" :
              primitive == Primitive::Boxes ? "boxes" : primitive == Primitive::Mesh ? "mesh" :
              b.image_form == caliper_scene::ImageForm::Depth ? "depth" : "segmentation";
    const cs::Piece* piece = ScenePieces::library_piece(c.piece);
    if (!piece) return void(c.error = InputError::no_piece);
    c.received = true;
    c.color_mode = u.array("colors") ? 2u : u.array("values") ? 1u : 0u;
    c.mode = b.line_mode == caliper_scene::LineMode::Strips ? 1u : b.line_mode == caliper_scene::LineMode::Edges ? 2u : 0u;
    const auto* per = u.params.find("color_per");
    c.color_per = per && per->is_string() && (per->as_string() == "strip" || per->as_string() == "edge") ? 1u : 0u;
    c.shading = u.array("normals") ? 1u : 0u;
    c.indexed = u.array("indices") ? 1u : 0u;
    c.width = b.image_width;
    c.height = b.image_height;
    if (primitive == Primitive::Boxes) {
        c.color_mode = u.array("colors") ? 1u : u.array("class_ids") ? 2u : 0u;
        if (c.color_mode == 2) {
            const auto* ids = u.array("class_ids");
            c.class_ids.resize(ids->size / 4);
            if (ids->size) std::memcpy(c.class_ids.data(), ids->data, ids->size);
        }
    }
    if (c.piece == "segmentation") c.class_ids = {0};
    for (const auto& declaration : piece->resources) {
        if (!declaration.publish) continue;
        const wire::Section* data = nullptr;
        for (const auto& r : received) if (r.name == declaration.id) data = &r;
        if (!data) return void(c.error = InputError::no_arrays);
        const bool texture = declaration.kind == cs::ResourceKind::texture;
        uint64_t count = 0;
        uint32_t width = 0, height = 0;
        if (texture && ((data->dtype == CALIPER_NET_DTYPE_U8 && data->shape.size() == 3 && data->shape[2] == 4) ||
                        (data->dtype == CALIPER_NET_DTYPE_I32 && data->shape.size() == 2)) &&
            data->shape[0] > 0 && data->shape[1] > 0) {
            width = uint32_t(data->shape[1]); height = uint32_t(data->shape[0]);
            count = uint64_t(width) * height;
            if (data->size != count * 4 || width > CALIPER_NET_MAX_IMAGE_SIDE || height > CALIPER_NET_MAX_IMAGE_SIDE)
                return void(c.error = InputError::no_arrays);
        } else if (data->shape.size() == 2 && data->shape[0] >= 0 && data->shape[1] > 0) {
            count = uint64_t(data->shape[0]);
            if ((texture && count != 0) || data->size != count * uint64_t(data->shape[1]))
                return void(c.error = InputError::no_arrays);
        } else return void(c.error = InputError::no_arrays);
        if (count > capacity(c.piece.c_str(), declaration.id.c_str())) return void(c.error = InputError::no_arrays);
        if ((c.piece == "boxes" && declaration.id == "boxes") ||
            (c.piece == "segmentation" && declaration.id == "palette")) c.class_resource = c.resources.size();
        if (declaration.id == "segments" || declaration.id == "arrows" || declaration.id == "boxes" ||
            declaration.id == "vertices" || declaration.id == "pixels") c.count = count;
        PieceBatch::Resource resource{declaration.id, uint32_t(count), {}};
        if (data->size) resource.bytes.assign(data->data, data->data + data->size);
        resource.width = width; resource.height = height;
        c.resources.push_back(std::move(resource));
    }
}

void lines_of(const wire::SceneUpdate& u, const Batch& b, Converted& c) {
    c.piece = "lines";
    Rows pos;
    std::string why;
    Source src;
    if (!rows(u.array("positions"), &pos) || !source_of(u, &src, &why) || src.mode == 3)
        return void(c.error = InputError::lines_shape);
    const uint64_t n = uint64_t(pos.n);
    c.mode = b.line_mode == caliper_scene::LineMode::Strips ? 1u : b.line_mode == caliper_scene::LineMode::Edges ? 2u : 0u;
    c.color_mode = src.mode;
    // Strips: a vertex joins the next unless it ends its strip, as the scene view's break mask.
    std::vector<std::uint8_t> joins;
    std::vector<std::uint32_t> strip_of;
    const std::int32_t* pairs = nullptr;
    uint64_t count = n / 2;
    if (c.mode == 1) {
        const wire::Section* sl = u.array("strip_lengths");
        const int64_t s = rows_of(sl, CALIPER_NET_DTYPE_I32, 4, 0);
        if (s < 0) return void(c.error = InputError::lines_shape);
        const std::int32_t* len = reinterpret_cast<const std::int32_t*>(sl->data);
        joins.assign(std::size_t(n), 0);
        strip_of.assign(std::size_t(n), 0);
        uint64_t v = 0;
        for (int64_t k = 0; k < s && v < n; ++k) {
            const uint64_t l = uint64_t(std::max<std::int32_t>(len[k], 0));
            for (uint64_t j = 0; j < l && v < n; ++j, ++v) {
                joins[std::size_t(v)] = j + 1 < l ? 1 : 0;
                strip_of[std::size_t(v)] = std::uint32_t(k);
            }
        }
        count = n > 0 ? n - 1 : 0;
        // A per-strip color source stays per strip: the batch's per-vertex colors repeat it.
        const caliper_net::Json* per = u.params.find("color_per");
        c.color_per = per && per->is_string() && per->as_string() == "strip" ? 1u : 0u;
    } else if (c.mode == 2) {
        const wire::Section* ix = u.array("indices");
        const int64_t e = rows_of(ix, CALIPER_NET_DTYPE_I32, 4, 2);
        if (e < 0) return void(c.error = InputError::lines_shape);
        pairs = reinterpret_cast<const std::int32_t*>(ix->data);
        count = n > 0 ? uint64_t(e) : 0;
        c.color_per = b.per_edge ? 1u : 0u;
    }
    if (too_many(c, count, capacity("lines", "segments"), InputError::segments_capacity)) return;
    c.count = count;
    std::vector<std::uint8_t> out(std::size_t(count) * 32, 0);
    std::vector<std::uint8_t> picks(std::size_t(count) * 8, 0);
    for (uint64_t i = 0; i < count; ++i) {
        std::uint32_t a = std::uint32_t(2 * i), bb = a + 1, ca = src.at(a), cb = src.at(bb);
        bool keep = true;
        if (c.mode == 1) {
            a = std::uint32_t(i);
            bb = a + 1;
            keep = joins[std::size_t(i)] != 0;
            if (c.color_per == 1) ca = cb = src.at(strip_of[std::size_t(i)]);
            else ca = src.at(a), cb = src.at(bb);
        } else if (c.mode == 2) {
            a = std::min(std::uint32_t(pairs[2 * i]), std::uint32_t(n - 1));
            bb = std::min(std::uint32_t(pairs[2 * i + 1]), std::uint32_t(n - 1));
            if (c.color_per == 1) ca = cb = src.at(i);
            else ca = src.at(a), cb = src.at(bb);
        }
        const float pa[3] = {pos.at(a, 0), pos.at(a, 1), pos.at(a, 2)}, pb[3] = {pos.at(bb, 0), pos.at(bb, 1), pos.at(bb, 2)};
        const std::uint32_t ib = keep ? bb : kNone;
        const std::size_t o = std::size_t(i) * 32;
        put(out, o, pa, 12);
        put(out, o + 12, &ca, 4);
        put(out, o + 16, pb, 12);
        put(out, o + 28, &cb, 4);
        put(picks, std::size_t(i) * 8, &a, 4);
        put(picks, std::size_t(i) * 8 + 4, &ib, 4);
    }
    std::vector<std::uint8_t> info;
    info_of(src, c.mode == 1 && c.color_per == 1 ? src.bits.size() : n, &info);
    c.resources.push_back({"segments", std::uint32_t(count), std::move(out)});
    c.resources.push_back({"picks", std::uint32_t(count), std::move(picks)});
    c.resources.push_back({"info", 1, std::move(info)});
}

void arrows_of(const wire::SceneUpdate& u, Converted& c) {
    c.piece = "arrows";
    Rows o, v;
    std::string why;
    Source src;
    if (!rows(u.array("origins"), &o) || !rows(u.array("vectors"), &v) || !source_of(u, &src, &why) || src.mode == 3)
        return void(c.error = InputError::arrows_shape);
    if (too_many(c, uint64_t(o.n), capacity("arrows", "arrows"), InputError::arrows_capacity)) return;
    c.count = uint64_t(o.n);
    c.color_mode = src.mode;
    std::vector<std::uint8_t> out(std::size_t(o.n) * 32, 0);
    for (int64_t i = 0; i < o.n; ++i) {
        const float po[3] = {o.at(i, 0), o.at(i, 1), o.at(i, 2)};
        float pv[3] = {0, 0, 0};
        std::uint32_t index = kNone;
        if (i < v.n) {
            for (int a = 0; a < 3; ++a) pv[a] = v.at(i, a);
            index = std::uint32_t(i);
        }
        const std::uint32_t color = src.at(uint64_t(i));
        const std::size_t at = std::size_t(i) * 32;
        put(out, at, po, 12);
        put(out, at + 12, &color, 4);
        put(out, at + 16, pv, 12);
        put(out, at + 28, &index, 4);
    }
    std::vector<std::uint8_t> info;
    info_of(src, uint64_t(o.n), &info);
    c.resources.push_back({"arrows", std::uint32_t(o.n), std::move(out)});
    c.resources.push_back({"info", 1, std::move(info)});
}

void boxes_of(const wire::SceneUpdate& u, Converted& c) {
    c.piece = "boxes";
    Rows ctr, half, rot;
    std::string why;
    Source src;
    if (!rows(u.array("centers"), &ctr) || !rows(u.array("half_sizes"), &half) || !source_of(u, &src, &why) ||
        src.mode == 1)
        return void(c.error = InputError::boxes_shape);
    const bool has_rot = u.array("rotations") != nullptr;
    if (has_rot && (!rows(u.array("rotations"), &rot) || rot.d != 4)) return void(c.error = InputError::boxes_shape);
    int64_t n = ctr.n;
    if (half.n != 1) n = std::min(n, half.n);
    if (too_many(c, uint64_t(n), capacity("boxes", "boxes"), InputError::boxes_capacity)) return;
    c.count = uint64_t(n);
    c.color_mode = src.mode == 2 ? 1u : src.mode == 3 ? 2u : 0u;
    const float dims = ctr.d >= 3 ? 3.0f : 2.0f;
    bool alpha = false;
    std::vector<std::uint8_t> out(std::size_t(n) * 64, 0);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t h = half.n == 1 ? 0 : i;
        const float center[4] = {ctr.at(i, 0), ctr.at(i, 1), dims == 3.0f ? ctr.at(i, 2) : 0.0f, dims};
        const float hs[4] = {half.at(h, 0), half.at(h, 1), dims == 3.0f ? half.at(h, 2) : 0.0f, 0.0f};
        float q[4] = {0, 0, 0, 1};
        if (has_rot && dims == 3.0f && (rot.n == 1 || i < rot.n))
            for (int a = 0; a < 4; ++a) q[a] = rot.at(rot.n == 1 ? 0 : i, a);
        const std::uint32_t rgba = src.mode == 2 ? src.at(uint64_t(i)) : 0u, index = std::uint32_t(i), klass = 0;
        alpha = alpha || (src.mode == 2 && (rgba >> 24) < 255u);
        const std::size_t at = std::size_t(i) * 64;
        put(out, at, center, 16);
        put(out, at + 16, hs, 16);
        put(out, at + 32, q, 16);
        put(out, at + 48, &rgba, 4);
        put(out, at + 52, &klass, 4);
        put(out, at + 56, &index, 4);
        put(out, at + 60, &kNone, 4);   // no label string: the scene view draws the labels itself
    }
    if (n > 0 && alpha) {
        const float one = 1.0f;
        put(out, 28, &one, 4);   // box 0's half_size.w: an alpha below 255
    }
    if (src.mode == 3) {
        c.class_ids = src.ids;
        c.class_resource = 0;
    }
    c.resources.push_back({"boxes", std::uint32_t(n), std::move(out)});
    c.resources.push_back({"names", 0, {}});
}

void mesh_of(const wire::SceneUpdate& u, const Batch& b, Converted& c) {
    c.piece = "mesh";
    Rows pos, nrm;
    std::string why;
    Source src;
    if (!rows(u.array("positions"), &pos) || !source_of(u, &src, &why) || src.mode == 3)
        return void(c.error = InputError::mesh_shape);
    const bool normals = u.array("normals") != nullptr;
    if (normals && (!rows(u.array("normals"), &nrm) || nrm.d < 3)) return void(c.error = InputError::mesh_shape);
    const wire::Section* ix = u.array("indices");
    const bool indexed = ix != nullptr;
    int64_t t = pos.n / 3;
    if (indexed) {
        t = rows_of(ix, CALIPER_NET_DTYPE_I32, 4, 3);
        if (t < 0) return void(c.error = InputError::mesh_shape);
    }
    if (too_many(c, uint64_t(pos.n), capacity("mesh", "vertices"), InputError::mesh_vertices_capacity) ||
        too_many(c, uint64_t(t), capacity("mesh", "faces") / 3, InputError::mesh_triangles_capacity))
        return;
    c.count = uint64_t(pos.n);
    c.color_mode = u.array("texture") && u.array("uvs") ? 0u : src.mode;
    c.shading = normals ? 1u : 0u;
    c.indexed = indexed ? 1u : 0u;
    std::vector<std::uint8_t> verts(std::size_t(pos.n) * 32, 0);
    std::vector<std::uint8_t> attributes(std::size_t(pos.n) * 12, 0);
    bool alpha = false;
    for (int64_t i = 0; i < pos.n; ++i) {
        const std::uint32_t s = src.at(uint64_t(i));
        const float p[4] = {pos.at(i, 0), pos.at(i, 1), pos.at(i, 2), src.mode == 1 ? float_of(s) : float_of(kNanBits)};
        float nv[4] = {0, 0, 0, 0};
        if (normals && i < nrm.n)
            for (int a = 0; a < 3; ++a) nv[a] = nrm.at(i, a);
        const std::uint32_t rgba = src.mode == 2 ? s : 0u, index = std::uint32_t(i);
        alpha = alpha || (src.mode == 2 && (rgba >> 24) < 255u);
        const std::size_t at = std::size_t(i) * 32;
        put(verts, at, p, 16);
        put(verts, at + 16, nv, 12);
        put(verts, at + 28, &rgba, 4);
        put(attributes, std::size_t(i) * 12, &index, 4);
        if (const wire::Section* uv = u.array("uvs"); uv && uv->dtype == CALIPER_NET_DTYPE_F32 &&
                                                      uv->size >= uint64_t(pos.n) * 8)
            put(attributes, std::size_t(i) * 12 + 4, uv->data + std::size_t(i) * 8, 8);
    }
    // RGBA8 texels of a textured mesh, shaped (H, W, 4).
    if (const wire::Section* tex = u.array("texture"); tex && u.array("uvs") && b.image_width && b.image_height) {
        const uint32_t tw = b.image_width, th = b.image_height;
        c.width = tw;
        c.height = th;
        if (uint64_t(tw) * th > capacity("mesh", "tex") || tex->size < uint64_t(tw) * th * 4)
            return void(c.error = InputError::mesh_shape);
        for (uint64_t k = 0, m = uint64_t(tw) * th; k < m && !alpha; ++k) alpha = tex->data[k * 4 + 3] < 255;
        PieceBatch::Resource r{"tex", tw * th, std::vector<std::uint8_t>(tex->data, tex->data + std::size_t(tw) * th * 4)};
        r.width = tw;
        r.height = th;
        c.resources.push_back(std::move(r));
    } else {
        c.resources.push_back({"tex", 0, {}});   // mesh@1 waits for a version of each resource: none texels
    }
    std::vector<std::uint8_t> info(4, 0);
    const std::uint32_t flags = alpha ? 1u : 0u;
    put(info, 0, &flags, 4);
    // The index buffer faces, three vertex indices a triangle, each clamped to the last vertex.
    std::vector<std::uint8_t> faces(std::size_t(t) * 12, 0);
    const std::uint32_t last = pos.n > 0 ? std::uint32_t(pos.n - 1) : 0;
    const std::int32_t* ids = indexed ? reinterpret_cast<const std::int32_t*>(ix->data) : nullptr;
    for (int64_t k = 0; k < t; ++k) {
        std::uint32_t v[3] = {std::uint32_t(3 * k), std::uint32_t(3 * k + 1), std::uint32_t(3 * k + 2)};
        if (ids)
            for (int a = 0; a < 3; ++a) v[a] = std::min(std::uint32_t(ids[3 * k + a]), last);
        put(faces, std::size_t(k) * 12, v, 12);
    }
    c.resources.push_back({"vertices", std::uint32_t(pos.n), std::move(verts)});
    c.resources.push_back({"attributes", std::uint32_t(pos.n), std::move(attributes)});
    c.resources.push_back({"info", 1, std::move(info)});
    c.resources.push_back({"faces", std::uint32_t(t * 3), std::move(faces)});
}

// The info of an image piece: its size and the identity pose (the pose is in the matrix).
std::vector<std::uint8_t> image_info(std::uint32_t w, std::uint32_t h, std::uint32_t channels, std::size_t bytes) {
    std::vector<std::uint8_t> out(bytes, 0);
    const std::uint32_t size[4] = {w, h, channels, 0};
    put(out, 0, size, 16);
    for (int k = 0; k < 4; ++k) {
        const float one = 1.0f;
        put(out, std::size_t(16 + k * 16 + k * 4), &one, 4);
    }
    return out;
}

void image_of(const wire::SceneUpdate& u, const Batch& b, Converted& c) {
    const wire::Section* px = u.array("pixels");
    const uint64_t w = b.image_width, h = b.image_height, n = w * h;
    c.width = std::uint32_t(w);
    c.height = std::uint32_t(h);
    c.count = n;
    if (b.image_form == caliper_scene::ImageForm::Color || b.image_form == caliper_scene::ImageForm::Grey) {
        c.piece = "image";
        const bool grey = b.image_form == caliper_scene::ImageForm::Grey;
        if (!px || px->dtype != CALIPER_NET_DTYPE_U8 || px->size < n * (grey ? 1 : 4))
            return void(c.error = InputError::image_shape);
        if (too_many(c, n, capacity("image", "pixels"), InputError::image_pixels_capacity)) return;
        std::vector<std::uint8_t> out(std::size_t(n) * 4);
        if (grey) {
            for (uint64_t i = 0; i < n; ++i) {
                const std::uint32_t g = px->data[i], rgba = 0xff000000u | g | (g << 8) | (g << 16);
                put(out, std::size_t(i) * 4, &rgba, 4);
            }
        } else {
            std::memcpy(out.data(), px->data, std::size_t(n) * 4);
        }
        PieceBatch::Resource texels{"pixels", std::uint32_t(n), std::move(out)};   // image@1's rgba8unorm texture
        texels.width = c.width;
        texels.height = c.height;
        c.resources.push_back(std::move(texels));
        c.resources.push_back({"info", 1, image_info(c.width, c.height, grey ? 1 : 4, 80)});
    } else if (b.image_form == caliper_scene::ImageForm::Depth) {
        c.piece = "depth";
        const bool u16 = px && px->dtype == CALIPER_NET_DTYPE_U16;
        if (!px || (!u16 && px->dtype != CALIPER_NET_DTYPE_F32) || px->size < n * (u16 ? 2 : 4))
            return void(c.error = InputError::depth_shape);
        if (too_many(c, n, capacity("depth", "pixels"), InputError::depth_pixels_capacity)) return;
        const caliper_net::Json* sp = u.params.find("scale");
        const float scale = float(sp && sp->is_number() ? sp->as_double() : (u16 ? 0.001 : 1.0));
        std::vector<std::uint8_t> out(std::size_t(n) * 4);
        float lo = 0, hi = 0, seen = 0;
        for (uint64_t i = 0; i < n; ++i) {
            float d;
            if (u16) {
                std::uint16_t raw;
                std::memcpy(&raw, px->data + i * 2, 2);
                d = float(raw) * scale;
            } else {
                float raw;
                std::memcpy(&raw, px->data + i * 4, 4);
                d = scale == 1.0f ? raw : raw * scale;
            }
            put(out, std::size_t(i) * 4, &d, 4);
            if (std::isfinite(d) && d != 0.0f) {
                lo = seen != 0 ? std::min(lo, d) : d;
                hi = seen != 0 ? std::max(hi, d) : d;
                seen = 1;
            }
        }
        std::vector<std::uint8_t> info = image_info(c.width, c.height, 1, 96);
        const float range[4] = {lo, hi, seen, 0};
        put(info, 80, range, 16);
        c.resources.push_back({"pixels", std::uint32_t(n), std::move(out), c.width, c.height});
        c.resources.push_back({"info", 1, std::move(info)});
    } else {
        c.piece = "segmentation";
        const bool u16 = px && px->dtype == CALIPER_NET_DTYPE_U16;
        if (!px || px->size < n * (u16 ? 2 : 1)) return void(c.error = InputError::mask_shape);
        if (too_many(c, n, capacity("segmentation", "pixels"), InputError::mask_pixels_capacity)) return;
        std::vector<std::uint8_t> out(std::size_t(n) * 4);
        for (uint64_t i = 0; i < n; ++i) {
            std::uint32_t id = 0;
            if (u16) {
                std::uint16_t raw;
                std::memcpy(&raw, px->data + i * 2, 2);
                id = raw;
            } else {
                id = px->data[i];
            }
            put(out, std::size_t(i) * 4, &id, 4);
        }
        c.resources.push_back({"pixels", std::uint32_t(n), std::move(out), c.width, c.height});
        c.resources.push_back({"palette", std::uint32_t(kPaletteSize), std::vector<std::uint8_t>(kPaletteSize * 4, 0)});
        c.resources.push_back({"info", 1, image_info(c.width, c.height, 1, 80)});
        c.class_resource = 1;
        c.class_ids = {0};   // marks the palette as following the class table
    }
}

// The params of a piece, packed in the manifest's order as the struct Params holds them: the
// given values, else the defaults, each clamped to its range.
std::vector<std::uint8_t> pack(const cs::Piece& piece, const std::vector<std::pair<std::string, double>>& values) {
    std::vector<std::uint8_t> out(piece.params.size() * 4, 0);
    for (std::size_t i = 0; i < piece.params.size(); ++i) {
        const cs::PieceParam& p = piece.params[i];
        double value = p.default_value;
        for (const auto& [name, v] : values)
            if (name == p.name) value = v;
        if (p.min && value < *p.min) value = *p.min;
        if (p.max && value > *p.max) value = *p.max;
        std::uint32_t bits = 0;
        if (p.type == cs::ParamType::f32) {
            bits = bits_of(float(value));
        } else if (p.type == cs::ParamType::i32) {
            const double c = std::isfinite(value) ? std::min(2147483647.0, std::max(-2147483648.0, value)) : 0.0;
            bits = std::uint32_t(std::int32_t(c));
        } else {
            const double c = std::isfinite(value) ? std::min(4294967295.0, std::max(0.0, value)) : 0.0;
            bits = std::uint32_t(c);
        }
        std::memcpy(out.data() + i * 4, &bits, 4);
    }
    return out;
}

// The f32 param `name` of the packed params, where the piece has it.
void set_param(const cs::Piece& piece, std::vector<std::uint8_t>& packed, const char* name, float value) {
    for (std::size_t i = 0; i < piece.params.size() && (i + 1) * 4 <= packed.size(); ++i)
        if (piece.params[i].name == name) std::memcpy(packed.data() + i * 4, &value, 4);
}

// The longest of the first n columns of m's rotation part, as the scene core scales a radius.
double column_scale(const Mat4& m, int n) {
    double s = 0;
    for (int c = 0; c < n; ++c)
        s = std::max(s, caliper_scene::length(caliper_scene::Vec3{m.at(0, c), m.at(1, c), m.at(2, c)}));
    return s;
}

bool is_identity(const Mat4& m) {
    const Mat4 id;
    for (int i = 0; i < 16; ++i)
        if (m.m[i] != id.m[i]) return false;
    return true;
}

}  // namespace

void ScenePieces::take(const std::string& path, Primitive p, bool fixed, const wire::SceneUpdate& u, const Batch& b,
                       const std::vector<wire::Section>* received) {
    auto c = std::make_shared<Converted>();
    c->generation = ++generation_;
    if (received && p == Primitive::Points) points_received(u, b, *received, *c);
    else if (received && p == Primitive::Image && (b.image_form == caliper_scene::ImageForm::Color ||
                                                   b.image_form == caliper_scene::ImageForm::Grey)) image_received(b, *received, *c);
    else if (received) shape_received(u, b, *received, *c);
    else switch (p) {
        case Primitive::Points: points_of(u, b, *c); break;
        case Primitive::Lines: lines_of(u, b, *c); break;
        case Primitive::Arrows: arrows_of(u, *c); break;
        case Primitive::Boxes: boxes_of(u, *c); break;
        case Primitive::Mesh: mesh_of(u, b, *c); break;
        case Primitive::Image: image_of(u, b, *c); break;
    }
    if (c->error == InputError::none && !library_piece(c->piece)) c->error = InputError::no_piece;
    if (c->error != InputError::none) c->resources.clear();
    parts_[{{path, int(p)}, fixed}] = std::move(c);
}

void ScenePieces::drop(const std::string& path, Primitive p, bool fixed) { parts_.erase({{path, int(p)}, fixed}); }

void ScenePieces::clear() {
    parts_.clear();
    refused_.clear();
}

void ScenePieces::set_override(const std::string& path, Primitive p, PieceBatch batch) {
    auto c = std::make_shared<Converted>();
    c->generation = ++generation_;
    c->is_override = true;
    c->piece = batch.piece;
    c->params = std::move(batch.params);
    c->resources = std::move(batch.resources);
    if (!library_piece(c->piece)) {
        c->error = InputError::no_piece;
        c->resources.clear();
    }
    overrides_[{path, int(p)}] = std::move(c);
}

void ScenePieces::clear_override(const std::string& path, Primitive p) { overrides_.erase({path, int(p)}); }

void ScenePieces::sync(const caliper_scene::SceneTree& tree, const SyncState& state) {
    tree_ = &tree;
    counts_ = ShapeCounts{};
    std::vector<std::unique_ptr<Program>> next;
    bool changed = false;
    std::vector<std::uint32_t> texels;
    const bool through = bool(state.through);
    errors_.clear();
    if (!frustum_) {
        frustum_ = std::make_shared<Converted>();
        frustum_->piece = "frustum";
        frustum_->generation = ++generation_;
        frustum_->count = 1;
        std::vector<std::uint8_t> bytes(80, 0);
        for (int k = 0; k < 4; ++k) {
            const float one = 1.0f;
            put(bytes, std::size_t(k * 16 + k * 4), &one, 4);
        }
        frustum_->resources.push_back({"frustum", 1, std::move(bytes)});
        if (!library_piece("frustum")) frustum_->error = InputError::no_piece;
    }
    for (std::uint32_t idx : tree.path_order()) {
        const EntityId e = tree.entity_at(idx);
        if (!tree.drawable(e)) continue;
        const std::string& path = tree.path(e);
        // A camera entity's frustum: frustum@1, with the camera's frame and image plane in its
        // matrix as the scene core composes them; none in 2-D, as the scene core draws none.
        // The camera looked through draws no frustum, as in the scene core.
        if (const caliper_scene::Pinhole* pin = tree.camera(e); pin && state.three_d && e != state.through) {
            if (frustum_->error != InputError::none) {
                errors_.push_back({path, caliper_codes::kScenePieceInput, input_error_message(frustum_->error)});
            } else {
                auto pr = std::make_unique<Program>();
                pr->id = "scene:" + path + "#camera";
                pr->path = path;
                pr->primitive = Primitive::Lines;
                pr->frustum = true;
                pr->conv = frustum_;
                pr->piece = library_piece("frustum");
                const double d = tree.plane_distance(e);
                Mat4 f;
                f.at(0, 0) = pin->width * d / pin->fx;
                f.at(0, 2) = -pin->cx * d / pin->fx;
                f.at(1, 1) = pin->height * d / pin->fy;
                f.at(1, 2) = -pin->cy * d / pin->fy;
                f.at(2, 2) = d;
                pr->model = tree.camera_frame(e) * f;
                pr->params = pack(*pr->piece, {{"width", 2.0}, {"color", double(caliper_scene::kDefaultRgba)}});
                if (const auto refused = refused_.find(pr->id); refused != refused_.end()) {
                    errors_.push_back({path, refused->second.code, refused->second.message});
                } else {
                    auto pid = pick_ids_.find(pr->id);
                    if (pid == pick_ids_.end()) pid = pick_ids_.emplace(pr->id, next_pick_++).first;
                    pr->pick_id = pid->second;
                    ++counts_.pieces;
                    next.push_back(std::move(pr));
                }
            }
        }
        for (int k = 1; k <= caliper_scene::kPrimitiveCount; ++k) {
            const Primitive prim = Primitive(k);
            const Batch* b = tree.batch(e, prim);
            if (!b || b->count() == 0) continue;
            const EntityId pcam = tree.pixel_space_of(e);
            // Looking through a camera, the entities of its pixel space lie flat over the picture.
            const bool overlay = through && pcam && pcam == state.through;
            auto reject = [&](InputError kind) {
                errors_.push_back(
                    {path, kind == InputError::stopped ? caliper_codes::kScenePieceStopped : caliper_codes::kScenePieceInput,
                     input_error_message(kind)});
            };
            std::shared_ptr<Converted> c;
            if (auto o = overrides_.find({path, k}); o != overrides_.end()) c = o->second;
            else if (auto q = parts_.find({{path, k}, tree.batch_static(e, prim)}); q != parts_.end()) c = q->second;
            if (!c) {
                reject(InputError::no_arrays);
                continue;
            }
            if (c->error != InputError::none) {
                reject(c->error);
                continue;
            }
            const std::string id = "scene:" + path + "#" + caliper_scene::primitive_name(prim);
            if (auto r = refused_.find(id); r != refused_.end()) {
                errors_.push_back({path, r->second.code, r->second.message});
                continue;
            }
            const cs::Piece* piece = library_piece(c->piece);
            auto pr = std::make_unique<Program>();
            pr->id = id;
            pr->path = path;
            pr->primitive = prim;
            pr->conv = c;
            pr->piece = piece;
            pr->overlay = overlay;
            pr->model = overlay ? tree.pixel_local(e) : tree.world(e);
            pr->depth_offset = state.three_d && !overlay ? b->depth_offset : 0;
            pr->is_image = prim == Primitive::Image;
            pr->camera = pcam ? pcam.index + 1 : 0;
            pr->dims = state.three_d && !pcam ? 3u : 2u;
            if (overlay)
                if (const caliper_scene::Pinhole* pin = tree.camera(state.through)) pr->through_fx = pin->fx;
            pr->translucent = b->translucent || (prim == Primitive::Image && b->opacity < 1.0f) ||
                              (prim != Primitive::Image && c->color_mode == 0 && (b->flat_rgba >> 24) < 255u);
            // The params from the batch as the scene view resolved it, with its styles.
            std::vector<std::pair<std::string, double>> v;
            const double flat = double(b->flat_rgba);
            switch (prim) {
                case Primitive::Points: {
                    const float size = b->size_px > 0 ? b->size_px : caliper_scene::default_point_size(c->count);
                    if (c->mode == 0 && !(size >= 1.0f && size <= 64.0f)) {
                        reject(InputError::point_size);
                        continue;
                    }
                    v = {{"size", size},
                         {"shape", b->point_shape == caliper_scene::PointShape::Disc ? 1.0 : 0.0},
                         {"color_mode", double(c->color_mode)},
                         {"color", flat},
                         {"colormap", double(b->colormap)},
                         {"vmin", b->vmin},
                         {"vmax", b->vmax},
                         {"radius_mode", double(c->mode)}};
                    break;
                }
                case Primitive::Lines:
                case Primitive::Arrows:
                    if (b->width_px > 128.0f) {
                        reject(InputError::line_width);
                        continue;
                    }
                    v = {{"width", b->width_px},   {"mode", double(c->mode)},         {"color_mode", double(c->color_mode)},
                         {"color", flat},          {"color_per", double(c->color_per)}, {"colormap", double(b->colormap)},
                         {"range", 0.0},           {"vmin", b->vmin},                 {"vmax", b->vmax},
                         {"depth_offset", 0.0}};
                    break;
                case Primitive::Boxes:
                    if (b->width_px < 0.5f || b->width_px > 64.0f) {
                        reject(InputError::box_width);
                        continue;
                    }
                    v = {{"width", b->width_px},
                         {"fill", b->fill ? 1.0 : 0.0},
                         {"color_mode", double(c->color_mode)},
                         {"color", flat},
                         {"depth_offset", 0.0}};
                    break;
                case Primitive::Mesh:
                    v = {{"color_mode", double(c->color_mode)}, {"color", c->width ? double(0xffffffffu) : flat},
                         {"colormap", double(b->colormap)},     {"vmin", b->vmin},
                         {"vmax", b->vmax},                     {"shading", double(c->shading)},
                         {"indexed", double(c->indexed)},       {"depth_offset", 0.0}};
                    break;
                case Primitive::Image: {
                    v = {{"opacity", b->opacity}, {"scale", 1.0}, {"placement", 0.0}};
                    if (c->piece == "depth") {
                        const bool cloud = b->cloud && bool(pcam) && !overlay;
                        v.insert(v.end(), {{"colormap", double(b->colormap)}, {"vmin", b->vmin}, {"vmax", b->vmax},
                                           {"auto_range", 0.0}, {"cloud", cloud ? 1.0 : 0.0}});
                        if (cloud) {
                            // The cloud back-projects on the camera's image plane: the camera's pose,
                            // its pinhole and its plane, with the image at the pixel space's origin.
                            const caliper_scene::Pinhole* pin = tree.camera(pcam);
                            if (!pin || !is_identity(tree.pixel_local(e))) {
                                reject(InputError::depth_cloud_moved);
                                continue;
                            }
                            pr->model = tree.world(pcam);
                            v.insert(v.end(), {{"placement", 1.0},
                                               {"fx", pin->fx},
                                               {"fy", pin->fy},
                                               {"cx", pin->cx},
                                               {"cy", pin->cy},
                                               {"plane", tree.plane_distance(pcam)},
                                               {"convention", pin->convention == caliper_scene::Convention::Rub ? 1.0 : 0.0}});
                        }
                    }
                    break;
                }
            }
            if (c->is_override) v = c->params;
            if (!c->class_ids.empty() && c->classes_revision != tree.classes_revision()) {
                if (texels.empty()) {
                    texels.resize(65536);
                    tree.class_texels(texels.data());
                }
                PieceBatch::Resource& r = c->resources[c->class_resource];
                if (c->piece == "segmentation") {
                    for (std::size_t i = 0; i < kPaletteSize; ++i) put(r.bytes, i * 4, &texels[i], 4);
                } else {
                    const std::size_t stride = c->piece == "points" ? 32 : 64, at = c->piece == "points" ? 16 : 52;
                    for (std::size_t i = 0; i < r.count; ++i) {
                        const std::int32_t id = c->class_ids.size() == 1 ? c->class_ids[0]
                                                : i < c->class_ids.size() ? c->class_ids[i]
                                                                          : -1;
                        const std::uint32_t rgba = class_color(texels, id);
                        put(r.bytes, i * stride + at, &rgba, 4);
                    }
                }
                c->classes_revision = tree.classes_revision();
                c->generation = ++generation_;
                if (c->error != InputError::none) {
                    reject(c->error);
                    continue;
                }
            }
            pr->params = pack(*piece, v);
            auto pid = pick_ids_.find(id);
            if (pid == pick_ids_.end()) pid = pick_ids_.emplace(id, next_pick_++).first;
            pr->pick_id = pid->second;
            ++counts_.pieces;
            if (c->received) ++counts_.received;
            next.push_back(std::move(pr));
        }
    }
    // The scene core's order: opaque, then translucent, in path order within each; a camera's
    // plane with a translucent image draws with the translucent group, its images first.
    std::vector<std::uint32_t> translucent_planes;
    for (const auto& pr : next)
        if (pr->is_image && pr->camera && pr->translucent) translucent_planes.push_back(pr->camera);
    for (auto& pr : next) {
        const bool plane = pr->camera && std::find(translucent_planes.begin(), translucent_planes.end(), pr->camera) !=
                                             translucent_planes.end();
        pr->group = pr->overlay ? 2 : plane || pr->translucent ? 1 : 0;
        pr->sub = pr->camera && !pr->is_image ? 1 : 0;
    }
    std::stable_sort(next.begin(), next.end(), [](const std::unique_ptr<Program>& a, const std::unique_ptr<Program>& b) {
        return a->group != b->group ? a->group < b->group : a->sub < b->sub;
    });
    // A program keeps what it gave its runtime while it stays; the list changes when a program
    // comes, goes or changes its piece.
    if (next.size() != programs_.size()) changed = true;
    for (std::size_t i = 0; i < next.size() && !changed; ++i)
        changed = next[i]->id != programs_[i]->id || next[i]->conv->piece != programs_[i]->conv->piece;
    for (auto& n : next)
        for (auto& o : programs_)
            if (o->id == n->id && o->conv == n->conv) {
                n->given = o->given;
                n->given_generation = o->given_generation;
            }
    programs_ = std::move(next);
    if (changed) ++revision_;
    // Pick ids of programs that are gone.
    for (auto it = pick_ids_.begin(); it != pick_ids_.end();) {
        bool live = false;
        for (const auto& pr : programs_) live = live || pr->id == it->first;
        it = live ? std::next(it) : pick_ids_.erase(it);
    }
}

void ScenePieces::set_camera(const caliper_scene::CameraMatrices& cm) { cm_ = cm; }

std::optional<std::pair<std::string, Primitive>> ScenePieces::batch_of(const std::string& program) const {
    for (const auto& pr : programs_)
        if (pr->id == program) return std::make_pair(pr->path, pr->primitive);
    return std::nullopt;
}

bool ScenePieces::owns(std::uint32_t pick_id) const {
    for (const auto& pr : programs_)
        if (pr->pick_id == pick_id) return true;
    return false;
}

bool ScenePieces::hit(const caliper_scene::FrameHit& fh, const caliper_scene::PickWindow& w, caliper_scene::Hit* out) const {
    if (!tree_) return false;
    // Outside the picture of a camera looked through, the scene core picks nothing.
    const int32_t px = w.x0 + fh.texel[0], py = w.y0 + fh.texel[1];
    if (px < int32_t(cm_.scissor[0]) || py < int32_t(cm_.scissor[1]) || px >= int32_t(cm_.scissor[0]) + cm_.scissor[2] ||
        py >= int32_t(cm_.scissor[1]) + cm_.scissor[3])
        return false;
    for (const auto& pr : programs_) {
        if (pr->pick_id != fh.pick_id) continue;
        const Converted& c = *pr->conv;
        if (c.count > 0 && fh.item >= c.count && pr->primitive != Primitive::Lines) return false;
        caliper_scene::Hit h;
        h.entity = tree_->find(pr->path);
        if (!h.entity) return false;
        h.primitive = pr->primitive;
        h.part = pr->frustum ? caliper_scene::DrawPart::Frustum : caliper_scene::DrawPart::Batch;
        h.item = fh.item;
        h.texel[0] = fh.texel[0];
        h.texel[1] = fh.texel[1];
        if (pr->primitive == Primitive::Image && c.width > 0) {
            // The scene core's image is one quad, item 0, and its pick gives the pixel under the pointer.
            h.item = 0;
            h.has_pixel = true;
            h.pixel[0] = fh.item % c.width;
            h.pixel[1] = fh.item / c.width;
        }
        h.depth = fh.depth;
        h.overlay = pr->overlay;
        Mat4 inv;
        if (!pr->overlay && h.depth < 1.0f && w.view_width > 0 && w.view_height > 0 && caliper_scene::inverse(cm_.proj * cm_.view, &inv)) {
            const double cx = w.x0 + fh.texel[0] + 0.5, cy = w.y0 + fh.texel[1] + 0.5;
            const double X = 2.0 * cx / w.view_width - 1.0, Y = 1.0 - 2.0 * cy / w.view_height, Z = h.depth;
            double p[4];
            for (int r = 0; r < 4; ++r) p[r] = inv.at(r, 0) * X + inv.at(r, 1) * Y + inv.at(r, 2) * Z + inv.at(r, 3);
            if (p[3] != 0) {
                h.position = {p[0] / p[3], p[1] / p[3], p[2] / p[3]};
                h.has_position = std::isfinite(h.position.x) && std::isfinite(h.position.y) && std::isfinite(h.position.z);
            }
        }
        *out = h;
        return true;
    }
    return false;
}

ShapeCounts ScenePieces::counts() const {
    ShapeCounts c = counts_;
    c.marks = std::uint32_t(marks_.size());
    return c;
}

void ScenePieces::installed(const std::string& program) {
    for (auto& pr : programs_)
        if (pr->id == program) pr->given = false;
}

std::vector<PanelProgram> ScenePieces::programs() const {
    std::vector<PanelProgram> out;
    for (const auto& pr : programs_) {
        PanelProgram p;
        p.piece = *pr->piece;
        p.instance.program = pr->id;
        p.instance.panel = "scene";
        p.instance.from = caliper_builder::blueprint::PieceFrom::library;   // the host's own piece
        p.pick_id = pr->pick_id;
        p.revision = std::hash<std::string>{}(pr->conv->piece);
        out.push_back(std::move(p));
    }
    return out;
}

void ScenePieces::frame(DrawRuntime& runtime, FrameInputs* in) {
    for (auto& p : programs_)
        if (p->id == runtime.instance().program) return frame_of(*p, runtime, in);
}

void ScenePieces::frame_of(Program& program, DrawRuntime& runtime, FrameInputs* in) {
    Program* pr = &program;
    const Converted& c = *pr->conv;
    if (!pr->given || pr->given_generation != c.generation) {
        for (const PieceBatch::Resource& r : c.resources) {
            ResourceVersion v;
            v.resource = r.id;
            v.step = std::int64_t(c.generation);
            v.serial = c.generation;
            v.count = r.count;
            v.width = r.width;
            v.height = r.height;
            if (r.width || r.height)
                for (const auto& resource : pr->piece->resources)
                    if (resource.id == r.id) v.format = cs::texture_format(resource);
            v.bytes = r.bytes.data();
            v.size = r.bytes.size();
            if (!runtime.set_resource(v).ok()) break;
        }
        pr->given = true;
        pr->given_generation = c.generation;
    }
    in->params = pr->params;
    // Looking through a camera, the scene core scissors every draw to the picture, and so do the
    // shapes and the highlight; the letterbox's bars keep the ground of the frame's clear.
    if (cm_.through && !pr->fixed)
        for (int i = 0; i < 4; ++i) in->scissor[std::size_t(i)] = cm_.scissor[i];
    in->cursor_step = in->latest_step = std::int64_t(c.generation);
    in->live = true;
    // The batch's matrix as the scene core composes it: in double, the depth offset in clip space,
    // rounded to f32 once.
    const Mat4 vm = pr->overlay || pr->fixed ? pr->model : cm_.view * pr->model;
    Mat4 mvp = pr->fixed ? pr->clip : pr->overlay ? cm_.pixel_to_clip * pr->model : cm_.proj * vm;
    // An overlay is drawn flat over the picture without a depth test in the scene core: at clip
    // depth 0 it passes the test of every piece and draws over what the frame drew before it.
    if (pr->overlay)
        for (int c = 0; c < 4; ++c) mvp.at(2, c) = 0.0;
    if (pr->depth_offset != 0) {
        Mat4 d;
        d.m[14] = -double(pr->depth_offset) * caliper_scene::kDepthOffsetUnit;
        mvp = d * mvp;
    }
    if (pr->primitive == Primitive::Points && !pr->frustum && c.mode == 1) {
        // Radii in scene units: the scale of the model-view, or in a camera's pixel space the
        // entity's scale over the focal length, and the projection's scales, as the scene core
        // gives its points program; f32 products in the original order are left to the piece.
        const double s = pr->overlay ? (pr->through_fx > 0 ? column_scale(pr->model, 2) / pr->through_fx : 0.0)
                                     : column_scale(vm, int(pr->dims));
        set_param(*pr->piece, in->params, "radius_scale", float(s));
        set_param(*pr->piece, in->params, "proj_x", float(std::fabs(cm_.proj.at(0, 0))));
        set_param(*pr->piece, in->params, "proj_y", float(std::fabs(cm_.proj.at(1, 1))));
    }
    Mat4 inv;
    if (!caliper_scene::inverse(mvp, &inv)) inv = Mat4{};
    float n0[4], n1[4], n2[4];
    caliper_scene::normal_matrix_columns(vm, n0, n1, n2);
    for (int i = 0; i < 16; ++i) {
        in->clip_from_world[std::size_t(i)] = float(mvp.m[i]);
        in->world_from_clip[std::size_t(i)] = float(inv.m[i]);
    }
    const float* cols[3] = {n0, n1, n2};
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row)
            in->view_from_world[std::size_t(col * 4 + row)] = col < 3 ? (row < 3 ? cols[col][row] : 0.0f) : (row == 3 ? 1.0f : 0.0f);
}

DrawFeed& ScenePieces::marks() {
    if (!marks_feed_) marks_feed_ = std::make_unique<Marks>(*this);
    return *marks_feed_;
}

bool ScenePieces::set_highlight(const std::vector<HighlightRows>& rows, std::uint32_t ground, std::uint32_t width,
                                std::uint32_t height, std::uint64_t* highlighted) {
    std::vector<std::unique_ptr<Program>> next;
    std::uint64_t drawn = 0;
    // A highlight requires a scene tree and target. No rows draw no marks.
    bool ok = rows.empty() || (tree_ && width > 0 && height > 0);
    if (!rows.empty() && ok) {
        // The dim: one pixel of the ground, opaque, stretched over the target by a pan-zoom of its
        // pixels with y down, with opacity 0.72.
        auto dim = std::make_unique<Program>();
        dim->id = "mark:dim";
        dim->piece = library_piece("image");
        dim->fixed = true;
        caliper_scene::PanZoom pz;
        pz.center[0] = width * 0.5;
        pz.center[1] = height * 0.5;
        pz.half_height = height * 0.5;
        pz.y_down = true;
        Mat4 stretch;
        stretch.at(0, 0) = double(width);
        stretch.at(1, 1) = double(height);
        dim->clip = caliper_scene::panzoom_projection(pz, double(width) / double(height)) * stretch;
        auto conv = std::make_shared<Converted>();
        conv->piece = "image";
        conv->width = conv->height = 1;
        conv->count = 1;
        const std::uint32_t texel = ground | 0xff000000u;
        std::vector<std::uint8_t> px(4);
        put(px, 0, &texel, 4);
        conv->resources.push_back({"pixels", 1, std::move(px), 1, 1});
        conv->resources.push_back({"info", 1, image_info(1, 1, 4, 80)});
        conv->generation = ++generation_;
        dim->conv = std::move(conv);
        if (dim->piece) {
            dim->params = pack(*dim->piece, {{"opacity", 0.72}, {"scale", 1.0}, {"placement", 0.0}});
            next.push_back(std::move(dim));
        } else {
            ok = false;
        }
        // The selected rows of each batch, in the order the shapes draw: the batch's resource rows
        // with its params and matrix; points of the default size take the size of the selected
        // count.
        std::vector<bool> found(rows.size(), false);
        for (const auto& pr : programs_) {
            if (pr->frustum) continue;
            std::size_t k = 0;
            while (k < rows.size() && (rows[k].path != pr->path || rows[k].primitive != pr->primitive)) ++k;
            if (k == rows.size()) continue;
            found[k] = true;
            const Converted& src = *pr->conv;
            const std::size_t stride = pr->primitive == Primitive::Points ? 32 : pr->primitive == Primitive::Boxes ? 64 : 0;
            if (stride == 0 || src.resources.empty() || src.is_override) {
                ok = false;
                continue;
            }
            const PieceBatch::Resource& all = src.resources[0];
            auto conv = std::make_shared<Converted>(src);
            conv->class_ids.clear();
            std::vector<std::uint8_t> out;
            out.reserve(rows[k].rows.size() * stride);
            for (std::int64_t r : rows[k].rows)
                if (r >= 0 && std::uint64_t(r) < all.count && (std::uint64_t(r) + 1) * stride <= all.bytes.size())
                    out.insert(out.end(), all.bytes.begin() + std::ptrdiff_t(std::uint64_t(r) * stride),
                               all.bytes.begin() + std::ptrdiff_t((std::uint64_t(r) + 1) * stride));
            const std::uint32_t n = std::uint32_t(out.size() / stride);
            if (pr->primitive == Primitive::Boxes && n > 0) {
                // Box 0's half_size.w marks an alpha below 255 in the batch, which the copy keeps.
                for (std::uint32_t i = 0; i < n; ++i) std::memset(out.data() + std::size_t(i) * stride + 28, 0, 4);
                std::memcpy(out.data() + 28, all.bytes.data() + 28, 4);
            }
            conv->resources[0] = {all.id, n, std::move(out)};
            conv->count = n;
            conv->generation = ++generation_;
            auto m = std::make_unique<Program>(*pr);
            m->id = "mark:" + pr->id;
            m->conv = std::move(conv);
            m->given = false;
            if (pr->primitive == Primitive::Points && src.mode == 0) {
                const Batch* b = tree_->batch(tree_->find(pr->path), Primitive::Points);
                if (b && !(b->size_px > 0)) {
                    const float size = caliper_scene::default_point_size(n);
                    m->params = pack(*m->piece, {{"size", size},
                                                 {"shape", b->point_shape == caliper_scene::PointShape::Disc ? 1.0 : 0.0},
                                                 {"color_mode", double(src.color_mode)},
                                                 {"color", double(b->flat_rgba)},
                                                 {"colormap", double(b->colormap)},
                                                 {"vmin", b->vmin},
                                                 {"vmax", b->vmax},
                                                 {"radius_mode", 0.0}});
                }
            }
            drawn += n;
            next.push_back(std::move(m));
        }
        for (bool f : found) ok = ok && f;
    }
    if (!ok) next.clear(), drawn = 0;
    // A mark keeps its runtime's resources while its rows stay the same.
    for (auto& n : next)
        for (auto& o : marks_)
            if (o->id == n->id && o->conv->piece == n->conv->piece) {
                bool same = o->conv->resources.size() == n->conv->resources.size();
                for (std::size_t i = 0; same && i < n->conv->resources.size(); ++i)
                    same = o->conv->resources[i].count == n->conv->resources[i].count &&
                           o->conv->resources[i].bytes == n->conv->resources[i].bytes;
                n->pick_id = o->pick_id;
                if (same) {
                    n->conv = o->conv;
                    n->given = o->given;
                    n->given_generation = o->given_generation;
                }
            }
    bool changed = next.size() != marks_.size();
    for (std::size_t i = 0; i < next.size() && !changed; ++i)
        changed = next[i]->id != marks_[i]->id || next[i]->conv->piece != marks_[i]->conv->piece;
    for (auto& n : next)
        if (n->pick_id < 0x60000000u) n->pick_id = next_mark_pick_++;
    marks_ = std::move(next);
    if (changed) ++marks_revision_;
    if (highlighted) *highlighted = drawn;
    return ok;
}

void ScenePieces::status(const DrawRuntime& runtime) {
    const DrawStatus st = runtime.status();
    if (st.state != DrawState::refused && st.state != DrawState::stopped) return;
    const std::string& id = runtime.instance().program;
    if (!refused_.emplace(id, st.error).second) return;
    ++revision_;
    for (const auto& program : programs_)
        if (program->id == id) {
            errors_.push_back({program->path, st.error.code, st.error.message});
            break;
        }
}

}  // namespace caliper_draw
