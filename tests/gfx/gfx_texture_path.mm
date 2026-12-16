// gfx_texture_path.mm: the texture path's rows of the graphics suite (caliper_gfx_texture_tests).
//
// Each case puts one tensor into a texture through one of the texture path's clients, as an instrument,
// a host or a training script does, and reads the texture back: the tensor bridge
// (texture_from_tensor_mapped, texture_from_tensor, update_texture, alloc_shared, and
// import_allocation with update_texture_from_alloc), the embed views (caliper_core_view_tensor) and
// the heatmap and image live views (caliper_core_live_apply). The cases cover lattices of every
// size class, from one texel to 1024 x 768 and long thin ones, against the compute pass's 16 x 16
// and 16 x 8 workgroups; every colormap; fixed ranges and ranges taken from statistics; increasing,
// decreasing, degenerate and infinite ranges, ranges near the subnormals and ranges whose span
// overflows; values at every colormap level boundary of the range and beside it, NaN of each kind,
// both infinities, both zeros, subnormals and the largest floats; CPU tensors and MTLBuffers in
// shared and in private storage, read directly or through an imported allocation at a byte offset;
// and images of one, three and four channels.
//
// The offscreen core uses Metal on Mac and Vulkan on Linux. B2 stages bridge and direct embed
// tensors from CPU memory. Its native path for device-backed live views reads published slots.
// The Mac cases keep their shared and private MTLBuffers and their byte offsets.
//
// Each readback must equal the CPU reference byte for byte. Use map_f32_to_rgba8 for f32 data
// and expand_u8_to_rgba8 for u8 data.
//
// The reference mode (the graphics suite's, design/renderer-core.md, "The rule of every step"): the
// committed record tests/gfx/references/texture_path.txt was made at the first commit of migration
// step 8 from the old path, before any code moved. A line per case holds the readback's FNV-1a
// hash, the path label, the renderer's copies and bytes for the update, and how many texels of the
// old path differ from the CPU reference (cpu_ref_differs, "none" when it equals it). The eight
// records with differences have old Metal hashes that conflict with byte equality. Their
// dimensions and path metadata still apply to the Metal cases. The line format is the same
// as for the points view:
//
//   <case> <width>x<height> fnv1a64=<16 hex digits> <key>=<value> ... info=<text to the line's end>
//
//   CALIPER_GFX_RECORD=<file>              writes CPU hashes and measured metadata for exact matches
//   CALIPER_GFX_REFERENCES=<file>          reads that file instead of the committed one
//   CALIPER_GFX_CAPTURE_DIR=<folder>       writes each readback there as texture-<case>.png, its
//                                          exact texels
//   CALIPER_GFX_TEXTURE_CASES=<substring>  runs only the cases whose names contain it
#define DOCTEST_CONFIG_IMPLEMENT
#include "../../src/host/env_gen.h"
#include "../gpu_skip.h"

#include <caliper/embed.h>
#include <caliper/live_views.h>
#include <caliper/services/tensor_bridge_v1_2.h>

#include "gfx/colormap_keys.h"      // derive_keys: the level boundaries of a range
#include "host_services.h"          // services_bridge, services_renderer
#include "renderer/host_renderer.h"
#include "tensor_bridge.h"          // TensorBridge, map_f32_to_rgba8, expand_u8_to_rgba8, colormap_lut

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <stb_image_write.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#if defined(__APPLE__)
#import <Metal/Metal.h>
#elif defined(__linux__)
#include "live/live_vulkan.h"
#include <caliper/live.h>
#include <memory>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

using caliper_host::TensorBridge;

// ---- The reference mode --------------------------------------------------------------------------

const char* env(const char* name) {
    const char* v = std::getenv(name);
    return v && *v ? v : nullptr;
}

uint64_t fnv1a64(const std::vector<uint8_t>& bytes) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint8_t b : bytes) {
        h ^= b;
        h *= 0x100000001b3ull;
    }
    return h;
}

std::string hex16(uint64_t v) {
    char t[17];
    std::snprintf(t, sizeof t, "%016llx", (unsigned long long)v);
    return t;
}

struct Line {
    std::string name;
    int width = 0, height = 0;
    std::string hash;
    std::vector<std::pair<std::string, std::string>> fields;
    std::string info;

    std::string field(const std::string& key) const {
        for (const auto& kv : fields)
            if (kv.first == key) return kv.second;
        return {};
    }
    std::string text() const {
        std::string s = name + " " + std::to_string(width) + "x" + std::to_string(height) + " fnv1a64=" + hash;
        for (const auto& kv : fields) s += " " + kv.first + "=" + kv.second;
        return s + " info=" + info;
    }
    static bool parse(const std::string& text, Line* out) {
        Line l;
        const size_t at = text.find(" info=");
        const std::string head = at == std::string::npos ? text : text.substr(0, at);
        if (at != std::string::npos) l.info = text.substr(at + 6);
        std::istringstream in(head);
        std::string size, tok;
        if (!(in >> l.name >> size)) return false;
        const size_t x = size.find('x');
        if (x == std::string::npos) return false;
        l.width = std::atoi(size.c_str());
        l.height = std::atoi(size.c_str() + x + 1);
        while (in >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "fnv1a64") l.hash = v;
            else l.fields.emplace_back(k, v);
        }
        *out = l;
        return true;
    }
};

class References {
public:
    References() {
        const char* other = env(caliper_env::kGfxReferences);
        path_ = other ? other : std::string(CALIPER_TEST_SOURCE_ROOT) + "/tests/gfx/references/texture_path.txt";
        std::ifstream in(path_);
        std::string text;
        while (std::getline(in, text)) {
            if (text.empty() || text[0] == '#') continue;
            Line l;
            if (Line::parse(text, &l)) lines_[l.name] = l;
        }
    }
    ~References() { flush(); }
    const std::string& path() const { return path_; }
    bool recording() const { return env(caliper_env::kGfxRecord) != nullptr; }
    const Line* find(const std::string& name) const {
        const auto it = lines_.find(name);
        return it == lines_.end() ? nullptr : &it->second;
    }
    void record(const Line& l) { recorded_[l.name] = l; }
    void flush() {
        const char* out = env(caliper_env::kGfxRecord);
        if (!out || recorded_.empty()) return;
        std::ofstream f(out);
        f << "# Texture path references. Each line gives the CPU FNV-1a hash, the path label,\n"
             "# and the renderer's copies and bytes for an exact readback.\n";
        for (const auto& kv : recorded_) f << kv.second.text() << "\n";
        std::fprintf(stderr, "[gfx-reference] %zu lines written to %s\n", recorded_.size(), out);
        recorded_.clear();
    }

private:
    std::string path_;
    std::map<std::string, Line> lines_;
    std::map<std::string, Line> recorded_;
};

// The readback's exact texels as texture-<case>.png in CALIPER_GFX_CAPTURE_DIR.
void capture(const std::string& name, const std::vector<uint8_t>& rgba, int w, int h) {
    const char* dir = env(caliper_env::kGfxCaptureDir);
    if (dir == nullptr || rgba.size() != (size_t)w * h * 4) return;
    const std::string path = std::string(dir) + "/texture-" + name + ".png";
    CHECK_MESSAGE(stbi_write_png(path.c_str(), w, h, 4, rgba.data(), w * 4) != 0, "could not write ", path);
}

// ---- The offscreen core and its renderer's device -------------------------------------------------

struct Core {
    CaliperCore* core = nullptr;
    caliper_host::HostRenderer* renderer = nullptr;
    bool gpu = false;
#if defined(__APPLE__)
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
#endif
    Core() {
        CaliperCoreDesc d{};
        d.struct_size = sizeof d;
        d.renderer = CALIPER_RENDERER_DEFAULT;
        core = caliper_core_create(&d);
        REQUIRE(core != nullptr);
        if (caliper_test::force_no_gpu()) return;
        CaliperCanvasDesc c{};
        c.struct_size = sizeof c;
        c.mode = CALIPER_CANVAS_OFFSCREEN;
        c.width = 256;
        c.height = 256;
        c.content_scale = 1.0f;
        if (caliper_core_attach_canvas(core, nullptr, &c) != 1) return;
        renderer = caliper_host::services_renderer();
#if defined(__APPLE__)
        if (!renderer) return;
        device = (__bridge id<MTLDevice>)renderer->native_device();
        if (device == nil) return;
        queue = [device newCommandQueue];
#endif
        gpu = true;
    }
    ~Core() { caliper_core_shutdown(core); }
};

enum class Src { Cpu, Shared, Private };
const char* src_name(Src s) { return s == Src::Cpu ? "cpu" : s == Src::Shared ? "shared" : "private"; }

#if defined(__APPLE__)
// An MTLBuffer holding `bytes` after `offset` bytes of 0xab filler, in shared or private storage
// (a private one is filled by a blit, as a torch MPS buffer would be written by its kernels).
id<MTLBuffer> metal_buffer(Core& c, Src s, const void* bytes, size_t len, size_t offset) {
    std::vector<uint8_t> blob(offset + len, 0xab);
    std::memcpy(blob.data() + offset, bytes, len);
    id<MTLBuffer> shared = [c.device newBufferWithBytes:blob.data() length:blob.size()
                                                options:MTLResourceStorageModeShared];
    REQUIRE(bool(shared != nil));
    if (s == Src::Shared) return shared;
    id<MTLBuffer> priv = [c.device newBufferWithLength:blob.size() options:MTLResourceStorageModePrivate];
    REQUIRE(bool(priv != nil));
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [c.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:shared sourceOffset:0 toBuffer:priv destinationOffset:0 size:blob.size()];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return priv;
}
#endif

CaliperTensor tensor(void* data, CaliperDType dt, std::vector<int64_t> shape, CaliperDeviceKind dev) {
    CaliperTensor t{};
    t.struct_size = sizeof t;
    t.data = data;
    t.dtype = dt;
    t.ndim = (int32_t)shape.size();
    for (int i = 0; i < t.ndim; ++i) t.shape[i] = shape[i];
    int64_t st = 1;
    for (int i = t.ndim - 1; i >= 0; --i) { t.strides[i] = st; st *= t.shape[i]; }
    t.device = dev;
    return t;
}

// ---- The cases -----------------------------------------------------------------------------------

enum class Client {
    BridgeCreate,   // texture_from_tensor(_mapped) with the case's tensor
    BridgeUpdate,   // created from zeros on the CPU, then update_texture with the case's tensor
    BridgeAlloc,    // created from zeros, then import_allocation and update_texture_from_alloc
    BridgeShared,   // alloc_shared, written, then update_texture with the shared tensor
    Embed,          // caliper_core_view_tensor, the embed v1.2 view
    LiveHeatmap,    // caliper_core_live_apply, kind heatmap
    LiveImage,      // caliper_core_live_apply, kind image
};

struct Case {
    std::string name;
    Client client = Client::BridgeCreate;
    Src src = Src::Cpu;
    int w = 1, h = 1;
    int channels = 0;              // 0: f32 (H, W); 1, 3 or 4: u8 (H, W, C)
    int32_t colormap = CALIPER_CMAP_VIRIDIS;
    float vmin = 0.0f, vmax = 1.0f;
    uint64_t offset = 0;           // byte offset in the alloc, embed and live fixtures
    bool auto_range = false;       // live heatmap: the range from stats
    std::string info;
};

constexpr float kInf = std::numeric_limits<float>::infinity();

struct NamedRange { const char* name; float vmin, vmax; };
const NamedRange kRanges[] = {
    {"unit", 0.0f, 1.0f},
    {"sym", -1.0f, 1.0f},
    {"wide", -3.0f, 5.0f},
    {"dec", 1.0f, -1.0f},
    {"flat", 2.0f, 2.0f},
    {"inf", 0.0f, kInf},
    {"ninf", -kInf, 0.0f},
    {"tiny", 1e-38f, 2e-38f},
    {"huge", -3e38f, 3e38f},
    {"third", 0.0f, 3.0f},       // spans that are not powers of two, whose division rounds
    {"frac", -0.5f, 0.75f},
};

const char* cm_name(int32_t cm) {
    return cm == CALIPER_CMAP_VIRIDIS ? "viridis" : cm == CALIPER_CMAP_MAGMA ? "magma" : "rdbu";
}

std::string range_text(float a, float b) {
    char t[96];
    std::snprintf(t, sizeof t, "[%g, %g]", (double)a, (double)b);
    return t;
}

std::vector<Case> all_cases() {
    std::vector<Case> out;
    const std::pair<int, int> sizes[] = {{1, 1}, {3, 2}, {17, 9}, {64, 48}, {255, 129},
                                         {256, 256}, {1000, 7}, {7, 1000}, {1024, 768}};
    // Lattices of every size class, created from a CPU tensor and from an MTLBuffer.
    for (Src s : {Src::Cpu, Src::Shared})
        for (const auto& wh : sizes) {
            Case c;
            c.client = Client::BridgeCreate;
            c.src = s;
            c.w = wh.first;
            c.h = wh.second;
            c.name = std::string("bridge-create-") + src_name(s) + "-viridis-unit-" + std::to_string(c.w) + "x" +
                     std::to_string(c.h);
            c.info = "texture_from_tensor_mapped viridis [0, 1] from a " + std::string(src_name(s)) + " tensor";
            out.push_back(c);
        }
    // Every colormap over a symmetric range, and viridis over every kind of range, by update.
    for (Src s : {Src::Cpu, Src::Shared, Src::Private}) {
        for (int32_t cm : {CALIPER_CMAP_VIRIDIS, CALIPER_CMAP_MAGMA, CALIPER_CMAP_RDBU})
            for (const NamedRange& r : kRanges) {
                if (cm != CALIPER_CMAP_VIRIDIS && std::string(r.name) != "sym") continue;
                Case c;
                c.client = Client::BridgeUpdate;
                c.src = s;
                c.w = 64;
                c.h = 48;
                c.colormap = cm;
                c.vmin = r.vmin;
                c.vmax = r.vmax;
                c.name = std::string("bridge-update-") + src_name(s) + "-" + cm_name(cm) + "-" + r.name + "-64x48";
                c.info = std::string("update_texture ") + cm_name(cm) + " " + range_text(r.vmin, r.vmax) + " from a " +
                         src_name(s) + " tensor";
                out.push_back(c);
            }
    }
    // Imported allocations at byte offsets 0, 20 (element 5) and 4096.
    for (Src s : {Src::Shared, Src::Private}) {
        for (uint64_t off : {0ull, 20ull, 4096ull}) {
            Case c;
            c.client = Client::BridgeAlloc;
            c.src = s;
            c.w = 255;
            c.h = 129;
            c.vmin = -3.0f;
            c.vmax = 5.0f;
            c.offset = off;
            c.name = std::string("bridge-alloc-") + src_name(s) + "-viridis-wide-255x129-at" + std::to_string(off);
            c.info = "update_texture_from_alloc viridis [-3, 5] from a " + std::string(src_name(s)) +
                     " MTLBuffer at byte " + std::to_string(off);
            out.push_back(c);
        }
        Case c;
        c.client = Client::BridgeAlloc;
        c.src = s;
        c.w = 17;
        c.h = 9;
        c.colormap = CALIPER_CMAP_MAGMA;
        c.vmin = 1.0f;
        c.vmax = -1.0f;
        c.offset = 20;
        c.name = std::string("bridge-alloc-") + src_name(s) + "-magma-dec-17x9-at20";
        c.info = "update_texture_from_alloc magma [1, -1] from a " + std::string(src_name(s)) + " MTLBuffer at byte 20";
        out.push_back(c);
    }
    {
        Case c;
        c.client = Client::BridgeShared;
        c.w = 64;
        c.h = 48;
        c.name = "bridge-shared-viridis-unit-64x48";
        c.info = "alloc_shared f32, written, then update_texture viridis [0, 1]";
        out.push_back(c);
        c.channels = 4;
        c.w = 17;
        c.h = 9;
        c.name = "bridge-shared-u8c4-17x9";
        c.info = "alloc_shared u8 (H, W, 4), written, then update_texture";
        out.push_back(c);
    }
    // Images: one, three and four channels from the CPU; four from MTLBuffers, directly and imported.
    for (int ch : {1, 3, 4})
        for (const auto& wh : {std::pair<int, int>{3, 2}, {17, 9}, {256, 256}}) {
            Case c;
            c.client = Client::BridgeCreate;
            c.channels = ch;
            c.w = wh.first;
            c.h = wh.second;
            c.name = "bridge-create-cpu-u8c" + std::to_string(ch) + "-" + std::to_string(c.w) + "x" + std::to_string(c.h);
            c.info = "texture_from_tensor u8 (H, W, " + std::to_string(ch) + ") from a cpu tensor";
            out.push_back(c);
        }
    for (Src s : {Src::Shared, Src::Private})
        for (const auto& wh : {std::pair<int, int>{17, 9}, {256, 256}}) {
            Case c;
            c.client = Client::BridgeCreate;
            c.src = s;
            c.channels = 4;
            c.w = wh.first;
            c.h = wh.second;
            c.name = std::string("bridge-create-") + src_name(s) + "-u8c4-" + std::to_string(c.w) + "x" + std::to_string(c.h);
            c.info = "texture_from_tensor u8 (H, W, 4) from a " + std::string(src_name(s)) + " MTLBuffer";
            out.push_back(c);
        }
    for (Src s : {Src::Shared, Src::Private})
        for (uint64_t off : {0ull, 20ull}) {
            Case c;
            c.client = Client::BridgeAlloc;
            c.src = s;
            c.channels = 4;
            c.w = 64;
            c.h = 48;
            c.offset = off;
            c.name = std::string("bridge-alloc-") + src_name(s) + "-u8c4-64x48-at" + std::to_string(off);
            c.info = "update_texture_from_alloc u8 (H, W, 4) from a " + std::string(src_name(s)) + " MTLBuffer at byte " +
                     std::to_string(off);
            out.push_back(c);
        }
    // The embed views.
    struct EmbedCase { const char* name; Src src; int w, h, ch; int32_t cm; float vmin, vmax; uint64_t off; };
    const EmbedCase embeds[] = {
        {"embed-cpu-viridis-unit-64x48", Src::Cpu, 64, 48, 0, CALIPER_CMAP_VIRIDIS, 0.0f, 1.0f, 0},
        {"embed-shared-viridis-unit-64x48-at64", Src::Shared, 64, 48, 0, CALIPER_CMAP_VIRIDIS, 0.0f, 1.0f, 64},
        {"embed-private-magma-sym-255x129", Src::Private, 255, 129, 0, CALIPER_CMAP_MAGMA, -1.0f, 1.0f, 0},
        {"embed-shared-rdbu-dec-17x9-at20", Src::Shared, 17, 9, 0, CALIPER_CMAP_RDBU, 1.0f, -1.0f, 20},
        {"embed-cpu-rdbu-flat-1000x7", Src::Cpu, 1000, 7, 0, CALIPER_CMAP_RDBU, 2.0f, 2.0f, 0},
        {"embed-shared-viridis-tiny-1024x768", Src::Shared, 1024, 768, 0, CALIPER_CMAP_VIRIDIS, 1e-38f, 2e-38f, 0},
        {"embed-cpu-u8c4-17x9", Src::Cpu, 17, 9, 4, 0, 0.0f, 1.0f, 0},
        {"embed-shared-u8c4-64x48-at64", Src::Shared, 64, 48, 4, 0, 0.0f, 1.0f, 64},
        {"embed-private-u8c4-256x256", Src::Private, 256, 256, 4, 0, 0.0f, 1.0f, 0},
    };
    for (const EmbedCase& e : embeds) {
        Case c;
        c.client = Client::Embed;
        c.name = e.name;
        c.src = e.src;
        c.w = e.w;
        c.h = e.h;
        c.channels = e.ch;
        c.colormap = e.cm;
        c.vmin = e.vmin;
        c.vmax = e.vmax;
        c.offset = e.off;
        c.info = e.ch ? "caliper_core_view_tensor u8 (H, W, 4) from a " + std::string(src_name(e.src)) + " tensor"
                      : std::string("caliper_core_view_tensor ") + cm_name(e.cm) + " " + range_text(e.vmin, e.vmax) +
                            " from a " + src_name(e.src) + " tensor";
        out.push_back(c);
    }
    // The live views: heatmaps with a range from statistics and with a fixed one, and images.
    struct LiveCase { const char* name; Client client; Src src; int w, h; int32_t cm; float vmin, vmax; bool auto_range; uint64_t off; };
    const LiveCase lives[] = {
        {"live-heatmap-cpu-viridis-auto-64x48", Client::LiveHeatmap, Src::Cpu, 64, 48, CALIPER_CMAP_VIRIDIS, -2.0f, 3.0f, true, 0},
        {"live-heatmap-shared-magma-auto-255x129-at64", Client::LiveHeatmap, Src::Shared, 255, 129, CALIPER_CMAP_MAGMA, -0.5f, 0.75f, true, 64},
        {"live-heatmap-private-rdbu-fixed-sym-17x9", Client::LiveHeatmap, Src::Private, 17, 9, CALIPER_CMAP_RDBU, -1.0f, 1.0f, false, 0},
        {"live-image-cpu-u8c4-64x48", Client::LiveImage, Src::Cpu, 64, 48, 0, 0.0f, 1.0f, false, 0},
        {"live-image-shared-u8c4-17x9-at64", Client::LiveImage, Src::Shared, 17, 9, 0, 0.0f, 1.0f, false, 64},
    };
    for (const LiveCase& l : lives) {
        Case c;
        c.client = l.client;
        c.name = l.name;
        c.src = l.src;
        c.w = l.w;
        c.h = l.h;
        c.channels = l.client == Client::LiveImage ? 4 : 0;
        c.colormap = l.cm;
        c.vmin = l.vmin;
        c.vmax = l.vmax;
        c.auto_range = l.auto_range;
        c.offset = l.off;
        c.info = l.client == Client::LiveImage
                     ? "caliper_core_live_apply image from a " + std::string(src_name(l.src)) + " tensor"
                     : std::string("caliper_core_live_apply heatmap ") + cm_name(l.cm) + " " +
                           (l.auto_range ? "range from stats " : "fixed ") + range_text(l.vmin, l.vmax) + " from a " +
                           src_name(l.src) + " tensor";
        out.push_back(c);
    }
    return out;
}

// ---- The values of a case ------------------------------------------------------------------------

uint32_t bits_of(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
float float_of(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

// A small deterministic generator, so that every build draws the same values.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9e3779b97f4a7c15ull + 1) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return uint32_t(s >> 16);
    }
};

uint64_t seed_of(const std::string& name) {
    std::vector<uint8_t> b(name.begin(), name.end());
    return fnv1a64(b);
}

// The f32 values of a case: the special values, every level boundary of the range and its two
// neighbours (keys from derive_keys, so a decreasing range's are unflipped), a ramp from a quarter
// below the range to a quarter above it, and random bit patterns, NaN among them, laid out in turn
// over the texture so that a small texture still sees each kind.
std::vector<float> f32_values(const Case& c) {
    const float a = c.vmin, b = c.vmax;
    std::vector<uint32_t> special = {
        0x7fc00000u, 0x7f800001u, 0xffc00000u, 0xff800001u,   // quiet, signalling and negative NaN
        bits_of(kInf), bits_of(-kInf), 0x00000000u, 0x80000000u,
        0x00000001u, 0x007fffffu, 0x80000001u, 0x807fffffu,   // subnormals
        bits_of(std::numeric_limits<float>::max()), bits_of(-std::numeric_limits<float>::max()),
        bits_of(a), bits_of(b), bits_of(std::nextafter(a, kInf)), bits_of(std::nextafter(a, -kInf)),
        bits_of(std::nextafter(b, kInf)), bits_of(std::nextafter(b, -kInf)),
        bits_of(0.5f * a + 0.5f * b),
    };
    std::vector<uint32_t> boundary;
    const caliper_gfx::cmap::Keys keys = caliper_gfx::cmap::derive_keys(a, b);
    for (uint32_t k = 1; k < 256; ++k) {
        const uint32_t fk = keys.key[k];
        if (fk == caliper_gfx::cmap::kSentinel) continue;
        for (int d = -1; d <= 1; ++d) {
            const uint32_t f = fk + (uint32_t)d;
            boundary.push_back(caliper_gfx::cmap::bits_of(f ^ keys.flip));
        }
    }
    std::vector<uint32_t> ramp;
    const bool finite_span = std::isfinite(b - a) && std::isfinite(a) && std::isfinite(b);
    const float lo = finite_span ? a : -10.0f, span = finite_span ? b - a : 20.0f;
    for (int i = 0; i < 512; ++i) ramp.push_back(bits_of(lo + span * (-0.25f + 1.5f * (float)i / 511.0f)));
    Rng rng(seed_of(c.name));
    std::vector<uint32_t> random;
    for (int i = 0; i < 1024; ++i) random.push_back(rng.next());
    const std::vector<uint32_t>* pools[] = {&special, &boundary, &ramp, &random};
    std::vector<float> out((size_t)c.w * c.h);
    size_t at[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < out.size(); ++i) {
        // Each texel takes the next value of a pool in turn; an empty pool (a range without
        // boundaries) passes its turn to the ramp.
        size_t p = i % 4;
        if (pools[p]->empty()) p = 2;
        out[i] = float_of((*pools[p])[at[p]++ % pools[p]->size()]);
    }
    return out;
}

std::vector<uint8_t> u8_values(const Case& c) {
    std::vector<uint8_t> out((size_t)c.w * c.h * c.channels);
    Rng rng(seed_of(c.name));
    for (size_t i = 0; i < out.size(); ++i) out[i] = (i % 3 == 0) ? (uint8_t)(i * 7 + 3) : (uint8_t)rng.next();
    return out;
}

// ---- Running a case ------------------------------------------------------------------------------

struct Result {
    bool ok = false;
    std::vector<uint8_t> px;       // the readback, tightly packed RGBA8, top row first
    std::vector<uint8_t> want;     // the CPU reference
    std::string path;
    uint64_t copies = 0, bytes = 0;
    int imported = -1;             // embed and live views: what the view reports; -1 for the bridge
};

Result run_bridge(Core& core, const Case& c) {
    Result r;
    TensorBridge* bridge = caliper_host::services_bridge();
    REQUIRE(bridge != nullptr);
    const bool f32 = c.channels == 0;
    std::vector<float> fv;
    std::vector<uint8_t> uv;
    const void* bytes = nullptr;
    size_t len = 0;
    if (f32) { fv = f32_values(c); bytes = fv.data(); len = fv.size() * 4; }
    else { uv = u8_values(c); bytes = uv.data(); len = uv.size(); }
    const std::vector<int64_t> shape = f32 ? std::vector<int64_t>{c.h, c.w} : std::vector<int64_t>{c.h, c.w, c.channels};
    const CaliperDType dt = f32 ? CALIPER_DT_F32 : CALIPER_DT_U8;

    // The CPU reference.
    r.want.assign((size_t)c.w * c.h * 4, 0);
    if (f32) caliper_host::map_f32_to_rgba8(fv.data(), c.w, c.h, caliper_host::colormap_lut(c.colormap), c.vmin, c.vmax,
                                            r.want.data());
    else caliper_host::expand_u8_to_rgba8(uv.data(), c.w, c.h, c.channels, r.want.data());

    std::vector<uint8_t> zeros(len, 0);
    CaliperTensor zero = tensor(zeros.data(), dt, shape, CALIPER_DEV_CPU);
    auto create = [&](CaliperTensor* t) -> CaliperTextureId {
        return f32 ? bridge->texture_from_tensor_mapped(t, c.colormap, c.vmin, c.vmax, 0) : bridge->texture_from_tensor(t, 0);
    };

    CaliperTextureId tex = 0;
#if defined(__APPLE__)
    id<MTLBuffer> buf = nil;
    CaliperAllocId alloc = 0;
#endif
    CaliperDeviceKind dev = CALIPER_DEV_CPU;
    caliper_host::HostRenderer::CopyCount c0{};
    if (c.client == Client::BridgeShared) {
        CaliperTensor out{};
        REQUIRE(bridge->alloc_shared(dt, (int32_t)shape.size(), shape.data(), &out, &tex));
        REQUIRE(tex != 0);
        std::memcpy(out.data, bytes, len);
        c0 = core.renderer->copy_count();
        r.ok = bridge->update_texture(tex, &out);
#if defined(__APPLE__)
    } else if (c.client == Client::BridgeAlloc) {
        buf = metal_buffer(core, c.src, bytes, len, (size_t)c.offset);
        tex = create(&zero);
        REQUIRE(tex != 0);
        alloc = bridge->import_allocation((__bridge void*)buf, buf.length, CALIPER_ALLOC_HANDLE_MTLBUFFER);
        REQUIRE(alloc != 0);
        dev = CALIPER_DEV_METAL;
        CaliperTensor desc = tensor(nullptr, dt, shape, dev);
        c0 = core.renderer->copy_count();
        r.ok = bridge->update_texture_from_alloc(tex, alloc, c.offset, &desc);
#endif
    } else {
        void* data = const_cast<void*>(bytes);
#if defined(__APPLE__)
        if (c.src != Src::Cpu) {
            buf = metal_buffer(core, c.src, bytes, len, 0);
            data = (__bridge void*)buf;
            dev = CALIPER_DEV_METAL;
        }
#elif defined(__linux__)
        // The B2 bridge takes a host pointer. Keep the allocation cases' offset in the fixture.
        std::vector<uint8_t> blob;
        if (c.offset) {
            blob.assign(c.offset + len, 0xab);
            data = blob.data() + c.offset;
            std::memcpy(data, bytes, len);
        }
#endif
        CaliperTensor t = tensor(data, dt, shape, dev);
        if (c.client == Client::BridgeCreate) {
            c0 = core.renderer->copy_count();
            tex = create(&t);
            r.ok = tex != 0;
        } else {
            tex = create(&zero);
            REQUIRE(tex != 0);
            c0 = core.renderer->copy_count();
            r.ok = bridge->update_texture(tex, &t);
        }
    }
    const char* path = dev == CALIPER_DEV_CPU ? bridge->last_upload_path() : core.renderer->last_device_path();
    r.path = path ? path : "";
    const caliper_host::HostRenderer::CopyCount c1 = core.renderer->copy_count();
    r.copies = c1.copies - c0.copies;
    r.bytes = c1.bytes - c0.bytes;
    if (r.ok) r.px = core.renderer->debug_readback_rgba8(tex, c.w, c.h);
#if defined(__APPLE__)
    if (alloc) bridge->release_allocation(alloc);
#endif
    if (tex) bridge->release_texture(tex);
    return r;
}

#if defined(__linux__)
bool uses_linux_slot(const Case& c) {
    return c.src != Src::Cpu && (c.client == Client::LiveHeatmap || c.client == Client::LiveImage);
}

bool is_metal_device_path(const std::string& path) {
    return path == "compute" || path == "compute-imported" || path == "blit" || path == "blit-imported";
}

// Keep the in-process publisher and the reader stream alive through view readback.
struct LinuxLiveSlot {
    std::unique_ptr<CaliperLiveClient, decltype(&caliper_live_client_close)> client{nullptr, caliper_live_client_close};
    caliper_live::VulkanSource vk;
    std::shared_ptr<caliper_live::Source> source;

    void apply(Core& core, const Case& c, const void* bytes, size_t len, const float (&stats)[2]) {
        CaliperLiveClientDesc client_desc{};
        client_desc.struct_size = sizeof client_desc;
        client.reset(caliper_live_client_open(&client_desc));
        REQUIRE_MESSAGE(client != nullptr, caliper_live_last_error());

        const bool heatmap = c.client == Client::LiveHeatmap;
        CaliperLiveViewDesc view{};
        view.struct_size = sizeof view;
        view.name = c.name.c_str();
        view.kind = heatmap ? CALIPER_LIVE_KIND_HEATMAP : CALIPER_LIVE_KIND_IMAGE;
        view.dtype = heatmap ? CALIPER_DT_F32 : CALIPER_DT_U8;
        view.ndim = heatmap ? 2 : 3;
        view.shape[0] = c.h;
        view.shape[1] = c.w;
        view.shape[2] = c.channels;
        CaliperLiveSegment* segment = caliper_live_client_add_view(client.get(), &view);
        REQUIRE_MESSAGE(segment != nullptr, caliper_live_last_error());

        int busy = 0;
        const int slot = caliper_live_segment_acquire(segment, &busy);
        REQUIRE_MESSAGE(slot >= 0, caliper_live_last_error());
        CaliperLiveSegmentInfo info{};
        info.struct_size = sizeof info;
        REQUIRE(caliper_live_segment_info(segment, &info) == 1);
        REQUIRE(info.payload_bytes == len);
        auto* base = static_cast<uint8_t*>(info.host_ptr);
        std::memcpy(base + info.slot_offset[slot], bytes, len);
        std::memcpy(base + info.stats_offset[slot], stats, sizeof stats);

        CaliperLivePublish pub{};
        pub.struct_size = sizeof pub;
        pub.stamp_ns = caliper_live_now_ns();
        pub.colormap = c.colormap;
        pub.vmin = c.auto_range ? 0.0f : c.vmin;
        pub.vmax = c.auto_range ? 1.0f : c.vmax;
        pub.stats_count = 2;
        if (c.auto_range) pub.flags = CALIPER_LIVE_SNAP_AUTO_VMIN | CALIPER_LIVE_SNAP_AUTO_VMAX;
        REQUIRE_MESSAGE(caliper_live_segment_publish(segment, slot, &pub) == 1, caliper_live_last_error());

        std::string error;
        REQUIRE_MESSAGE(vk.init(*core.renderer, error), error);
        source = caliper_live::open_cuda_source(caliper_live_client_session(client.get()),
                                                caliper_live_client_session_file(client.get()), &error);
        REQUIRE_MESSAGE(source != nullptr, error);
        std::vector<caliper_live::SourceView> views;
        REQUIRE(source->sync(&views));
        REQUIRE(views.size() == 1);
        REQUIRE(views.front().name == c.name);
        std::shared_ptr<caliper_host::VulkanSlotFrame> frame =
            vk.renderer->read(source, views.front().key, vk.stream.get(), nullptr, false, error);
        REQUIRE_MESSAGE(frame != nullptr, error);
        REQUIRE_MESSAGE(frame->wait(error), error);
        REQUIRE_MESSAGE(caliper_live::show_vulkan_slot(core.core, c.name, frame, c.vmin, c.vmax, error), error);
    }
};
#endif

Result run_view(Core& core, const Case& c) {
    Result r;
    const bool f32 = c.channels == 0;
    std::vector<float> fv;
    std::vector<uint8_t> uv;
    const void* bytes = nullptr;
    size_t len = 0;
    if (f32) { fv = f32_values(c); bytes = fv.data(); len = fv.size() * 4; }
    else { uv = u8_values(c); bytes = uv.data(); len = uv.size(); }
    const std::vector<int64_t> shape = f32 ? std::vector<int64_t>{c.h, c.w} : std::vector<int64_t>{c.h, c.w, c.channels};
    const CaliperDType dt = f32 ? CALIPER_DT_F32 : CALIPER_DT_U8;

    // A CPU tensor's bytes sit at the same offset in a host blob, as a slot of a session would.
    std::vector<uint8_t> blob(c.offset + len, 0xab);
    std::memcpy(blob.data() + c.offset, bytes, len);
    CaliperTensor t = tensor(blob.data(), dt, shape, CALIPER_DEV_CPU);
#if defined(__APPLE__)
    id<MTLBuffer> buf = nil;
    if (c.src != Src::Cpu) {
        buf = metal_buffer(core, c.src, bytes, len, (size_t)c.offset);
        t = tensor((__bridge void*)buf, dt, shape, CALIPER_DEV_METAL);
    }
#elif defined(__linux__)
    LinuxLiveSlot slot;
#endif

    // The range the view draws with: a range from statistics is the producer's [min, max].
    float vmin = c.vmin, vmax = c.vmax;
    const float stats[2] = {c.vmin, c.vmax};
    r.want.assign((size_t)c.w * c.h * 4, 0);
    if (f32) caliper_host::map_f32_to_rgba8(fv.data(), c.w, c.h, caliper_host::colormap_lut(c.colormap), vmin, vmax,
                                            r.want.data());
    else caliper_host::expand_u8_to_rgba8(uv.data(), c.w, c.h, c.channels, r.want.data());

    const caliper_host::HostRenderer::CopyCount c0 = core.renderer->copy_count();
    if (c.client == Client::Embed) {
        CaliperViewDesc d{};
        d.struct_size = sizeof d;
        d.name = c.name.c_str();
        d.tensor = &t;
        if (t.device == CALIPER_DEV_CPU) t.data = blob.data() + c.offset;
        else d.byte_offset = c.offset;
        d.colormap = c.colormap;
        d.vmin = vmin;
        d.vmax = vmax;
        r.ok = caliper_core_view_tensor(core.core, &d) == 1;
        INFO(caliper_core_last_error(core.core));
        CHECK(r.ok);
        if (r.ok) {
            CaliperViewInfo vi{};
            vi.struct_size = sizeof vi;
            REQUIRE(caliper_core_view_info(core.core, c.name.c_str(), &vi) == 1);
            r.path = vi.path ? vi.path : "";
            r.imported = vi.imported;
        }
    } else {
#if defined(__linux__)
        if (uses_linux_slot(c)) {
            slot.apply(core, c, bytes, len, stats);
            r.ok = true;
        } else
#endif
        {
            CaliperLiveSnapshot s{};
            s.struct_size = sizeof s;
            s.name = c.name.c_str();
            s.kind = c.client == Client::LiveImage ? CALIPER_LIVE_KIND_IMAGE : CALIPER_LIVE_KIND_HEATMAP;
            s.data = &t;
            s.data_offset = c.offset;
            s.colormap = c.colormap;
            s.vmin = c.auto_range ? 0.0f : vmin;
            s.vmax = c.auto_range ? 1.0f : vmax;
            if (c.auto_range) {
                s.stats = stats;
                s.stats_count = 2;
                s.flags = CALIPER_LIVE_APPLY_AUTO_VMIN | CALIPER_LIVE_APPLY_AUTO_VMAX;
            }
            s.seq = 1;
            r.ok = caliper_core_live_apply(core.core, &s) == 1;
            INFO(caliper_core_last_error(core.core));
            CHECK(r.ok);
        }
        if (r.ok) {
            CaliperLiveViewInfo vi{};
            vi.struct_size = sizeof vi;
            REQUIRE(caliper_core_live_view_info(core.core, c.name.c_str(), &vi) == 1);
            r.path = vi.path ? vi.path : "";
            r.imported = vi.imported;
        }
    }
    const caliper_host::HostRenderer::CopyCount c1 = core.renderer->copy_count();
    r.copies = c1.copies - c0.copies;
    r.bytes = c1.bytes - c0.bytes;
    if (r.ok) {
        r.px.assign((size_t)c.w * c.h * 4, 0);
        const int got = c.client == Client::Embed
                            ? caliper_core_view_readback(core.core, c.name.c_str(), r.px.data(), r.px.size())
                            : caliper_core_live_view_readback(core.core, c.name.c_str(), r.px.data(), r.px.size());
        INFO(caliper_core_last_error(core.core));
        CHECK(got == 1);
        if (got != 1) r.px.clear();
    }
    if (c.client == Client::Embed) caliper_core_view_remove(core.core, c.name.c_str());
    else caliper_core_live_view_remove(core.core, c.name.c_str());
    return r;
}

Result run_case(Core& core, const Case& c) {
#if defined(__APPLE__)
    @autoreleasepool {
#endif
    switch (c.client) {
        case Client::BridgeCreate:
        case Client::BridgeUpdate:
        case Client::BridgeAlloc:
        case Client::BridgeShared: return run_bridge(core, c);
        case Client::Embed:
        case Client::LiveHeatmap:
        case Client::LiveImage: return run_view(core, c);
    }
#if defined(__APPLE__)
    }
#endif
    return {};
}

Line line_of(const Case& c, const Result& r) {
    Line l;
    l.name = c.name;
    l.width = c.w;
    l.height = c.h;
    l.hash = hex16(fnv1a64(r.want));
    l.fields.emplace_back("path", r.path.empty() ? "-" : r.path);
    if (r.imported >= 0) l.fields.emplace_back("imported", std::to_string(r.imported));
    l.fields.emplace_back("copies", std::to_string(r.copies));
    l.fields.emplace_back("bytes", std::to_string(r.bytes));
    l.fields.emplace_back("cpu_ref_differs", "none");
    l.info = c.info;
#if defined(__linux__)
    if (c.src != Src::Cpu) {
        l.info += uses_linux_slot(c) ? " (Linux Vulkan live slot)" : " (Linux CPU tensor)";
    }
#endif
    return l;
}

bool selected(const Case& c) {
    const char* only = env("CALIPER_GFX_TEXTURE_CASES");
    return only == nullptr || c.name.find(only) != std::string::npos;
}

#if defined(__APPLE__)
constexpr char kTestName[] = "gfx/Metal texture path: every case against its reference record";
#elif defined(__linux__)
constexpr char kTestName[] = "gfx/Vulkan texture path: every case against its CPU reference";
#endif

}  // namespace

TEST_CASE(kTestName) {
    Core core;
#if defined(__APPLE__)
    if (!core.gpu) CALIPER_SKIP_NO_GPU("no Metal device");
    REQUIRE(std::strcmp(core.renderer->name(), "metal") == 0);
#elif defined(__linux__)
    if (!core.gpu) CALIPER_SKIP_NO_GPU(caliper_core_last_error(core.core));
    REQUIRE(core.renderer != nullptr);
    REQUIRE(std::strcmp(core.renderer->name(), "vulkan") == 0);
#endif
    References refs;
    const std::vector<Case> cases = all_cases();
    size_t run = 0;
    for (const Case& c : cases) {
        if (!selected(c)) continue;
        ++run;
        INFO("case " << c.name);
        const Result r = run_case(core, c);
        REQUIRE(r.ok);
        REQUIRE(r.px.size() == (size_t)c.w * c.h * 4);
        REQUIRE(r.px.size() == r.want.size());
        capture(c.name, r.px, c.w, c.h);
        const auto mismatch = std::mismatch(r.px.begin(), r.px.end(), r.want.begin());
        const bool exact = mismatch.first == r.px.end();
        CHECK_MESSAGE(exact, "RGBA readback differs from the CPU reference at byte ", mismatch.first - r.px.begin());
        const Line got = line_of(c, r);
        if (refs.recording()) {
            if (exact) refs.record(got);
            continue;
        }
        const Line* want = refs.find(c.name);
        REQUIRE_MESSAGE(want != nullptr, "no reference line in ", refs.path());
        CHECK(got.width == want->width);
        CHECK(got.height == want->height);
        // The old compute shader's subnormal and division differences invalidate only the
        // historical pixel assertions for those rows. The direct comparison above is mandatory.
        const std::string old_diff = want->field("cpu_ref_differs");
        const bool historical_difference = !old_diff.empty() && old_diff.front() != '0' &&
                                           old_diff.find_first_not_of("0123456789") == std::string::npos;
        if (!historical_difference) {
            CHECK(got.hash == want->hash);
            CHECK(got.field("cpu_ref_differs") == old_diff);
        }
        const std::string want_path = want->field("path");
#if defined(__linux__)
        if (c.src != Src::Cpu && is_metal_device_path(want_path)) {
            if (!uses_linux_slot(c)) {
                CHECK(r.path == "cpu-staged");
                CHECK(r.imported == (c.client == Client::Embed ? 0 : -1));
                CHECK(r.copies == 1);
                CHECK(r.bytes == r.want.size());
                continue;
            }
            CHECK(r.path == "vulkan-host");
        } else
#endif
        {
            CHECK(got.field("path") == want_path);
        }
        for (const char* key : {"imported", "copies", "bytes"})
            CHECK_MESSAGE(got.field(key) == want->field(key), key);
    }
    MESSAGE(run, " cases run");
}

CALIPER_GPU_TEST_MAIN()
