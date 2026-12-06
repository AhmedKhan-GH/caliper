// program_runtime.cpp: lazy dlopen loader for libcaliper_producer.dylib and
// GPU program manager for Caliper::Caliper.
#include "program_runtime.h"

#include "caliper_codes.gen.h"
#include "net/net_sender.h"
#include "producer/caliper_producer.h"
#include "producer/caliper_producer_derive.h"
#include "scene_packer.h"
#include "sha256.h"
#include "tensor_ops.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace caliper::detail {

using caliper_net::ConnId;
using caliper_net::Json;
using caliper_net::SharedBytes;
namespace wire = caliper_net::wire;

namespace {

// The pass times in the median that sets a program's own rate: the window of the cadence
// (python/caliper/_programs.py, COST_SAMPLES).
constexpr std::size_t kCostSamples = 8;
constexpr uint64_t kProgramDefaultMemoryMb = 64;
constexpr int kReaperPollMs = 10;
constexpr size_t kPieceMaxPasses = 8;
constexpr size_t kPieceMaxFields = 16;
constexpr size_t kProgramMaxParams = 16;

struct ProducerApi {
    void* lib = nullptr;
    uint32_t (*abi_version)(void) = nullptr;
    caliper_producer_status (*create)(void*, caliper_producer**, caliper_producer_error*) = nullptr;
    caliper_producer_status (*import_tensor)(caliper_producer*, const caliper_producer_tensor*, uint32_t*,
                                             caliper_producer_error*) = nullptr;
    void (*release)(caliper_producer*, uint32_t) = nullptr;
    caliper_producer_status (*compile)(caliper_producer*, const caliper_producer_program_desc*, uint32_t*,
                                       caliper_producer_error*) = nullptr;
    caliper_producer_status (*prepare)(void*, const char*, size_t, const char*,
                                       caliper_producer_error*) = nullptr;
    caliper_producer_status (*rebind)(caliper_producer*, uint32_t, uint32_t, uint32_t,
                                      caliper_producer_error*) = nullptr;
    caliper_producer_status (*run)(caliper_producer*, const uint32_t*, size_t, const caliper_producer_frame*,
                                   double, caliper_producer_pass*, caliper_producer_error*) = nullptr;
    caliper_producer_status (*read_output)(caliper_producer*, uint32_t, const char*, caliper_producer_output*,
                                           caliper_producer_error*) = nullptr;
    caliper_producer_status (*set_params)(caliper_producer*, uint32_t, const caliper_producer_param*, size_t,
                                          caliper_producer_error*) = nullptr;
    caliper_producer_status (*read_status)(caliper_producer*, uint32_t,
                                           caliper_producer_program_status*) = nullptr;
    void (*remove)(caliper_producer*, uint32_t) = nullptr;
    void (*destroy)(caliper_producer*) = nullptr;
    size_t (*reaping)(void) = nullptr;
    void (*error_free)(caliper_producer_error*) = nullptr;
    caliper_producer_status (*compile_derive)(caliper_producer*, const caliper_producer_derive_desc*, uint32_t*,
                                              caliper_producer_error*) = nullptr;
    caliper_producer_status (*read_resource)(caliper_producer*, uint32_t, const char*, caliper_producer_output*,
                                             caliper_producer_error*) = nullptr;
    void* (*buffer_contents)(void*) = nullptr;
    uint64_t (*buffer_length)(void*) = nullptr;
};

#if defined(__APPLE__)
void producer_loader_anchor() {}
#endif

std::mutex& loader_mu() {
    static std::mutex m;
    return m;
}

ProducerApi g_api;
std::atomic<bool> g_loaded{false};

bool load_producer_api(std::string* err_out) {
    if (g_loaded.load(std::memory_order_acquire)) return true;
    std::lock_guard<std::mutex> lk(loader_mu());
    if (g_loaded.load(std::memory_order_relaxed)) return true;

#if defined(__APPLE__)
    std::vector<std::string> candidates;
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&producer_loader_anchor), &info) && info.dli_fname) {
        std::filesystem::path self_dir = std::filesystem::path(info.dli_fname).parent_path();
        candidates.push_back((self_dir / "libcaliper_producer.dylib").string());
        candidates.push_back((self_dir / "cpp" / "libcaliper_producer.dylib").string());
        candidates.push_back((self_dir.parent_path() / "lib" / "libcaliper_producer.dylib").string());
        candidates.push_back((self_dir.parent_path() / "cpp" / "libcaliper_producer.dylib").string());
    }
    candidates.emplace_back("libcaliper_producer.dylib");

    void* handle = nullptr;
    std::string last_err;
    for (const std::string& path : candidates) {
        handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (handle) break;
        const char* e = dlerror();
        if (e) last_err = e;
    }
    if (!handle) {
        if (err_out) *err_out = "Unable to load libcaliper_producer.dylib: " + last_err;
        return false;
    }

    auto sym = [&](const char* name, auto& fn) -> bool {
        void* p = dlsym(handle, name);
        if (!p) {
            if (err_out) *err_out = std::string("Missing symbol in libcaliper_producer.dylib: ") + name;
            return false;
        }
        fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
        return true;
    };

    ProducerApi api{};
    api.lib = handle;
    const bool ok = sym("caliper_producer_abi_version", api.abi_version) &&
                    sym("caliper_producer_create", api.create) &&
                    sym("caliper_producer_import", api.import_tensor) &&
                    sym("caliper_producer_release", api.release) &&
                    sym("caliper_producer_compile", api.compile) &&
                    sym("caliper_producer_prepare", api.prepare) &&
                    sym("caliper_producer_rebind", api.rebind) &&
                    sym("caliper_producer_run", api.run) &&
                    sym("caliper_producer_read_output", api.read_output) &&
                    sym("caliper_producer_set_params", api.set_params) &&
                    sym("caliper_producer_read_status", api.read_status) &&
                    sym("caliper_producer_remove", api.remove) &&
                    sym("caliper_producer_destroy", api.destroy) &&
                    sym("caliper_producer_reaping", api.reaping) &&
                    sym("caliper_producer_error_free", api.error_free) &&
                    sym("caliper_producer_compile_derive", api.compile_derive) &&
                    sym("caliper_producer_read_resource", api.read_resource) &&
                    sym("caliper_producer_buffer_contents", api.buffer_contents) &&
                    sym("caliper_producer_buffer_length", api.buffer_length);
    if (!ok) {
        dlclose(handle);
        return false;
    }
    if (api.abi_version() != CALIPER_PRODUCER_ABI_VERSION) {
        dlclose(handle);
        if (err_out) *err_out = "libcaliper_producer.dylib ABI version mismatch";
        return false;
    }
    g_api = api;
    g_loaded.store(true, std::memory_order_release);
    return true;
#else
    if (err_out) *err_out = "The GPU producer runtime is only supported on Apple Metal.";
    return false;
#endif
}

bool to_producer_dtype(DType dt, uint32_t* out) {
    switch (dt) {
        case DType::F32: *out = CALIPER_PRODUCER_F32; return true;
        case DType::F16: *out = CALIPER_PRODUCER_F16; return true;
        case DType::BF16: *out = CALIPER_PRODUCER_BF16; return true;
        case DType::I32: *out = CALIPER_PRODUCER_I32; return true;
        case DType::U32: *out = CALIPER_PRODUCER_U32; return true;
        case DType::I64: *out = CALIPER_PRODUCER_I64; return true;
        case DType::U8: *out = CALIPER_PRODUCER_U8; return true;
        case DType::U16: *out = CALIPER_PRODUCER_U16; return true;
    }
    return false;
}

struct StorageKey {
    void* buffer = nullptr;
    uint64_t byte_offset = 0;
    uint64_t byte_size = 0;
    DType dtype = DType::F32;
    std::vector<int64_t> shape;

    bool operator==(const StorageKey& o) const {
        return buffer == o.buffer && byte_offset == o.byte_offset && byte_size == o.byte_size &&
               dtype == o.dtype && shape == o.shape;
    }
    bool operator!=(const StorageKey& o) const { return !(*this == o); }
};

struct PublishedEntry {
    TensorView view;
    StorageKey key;
    uint64_t version = 0;
};

struct ImportRecord {
    std::string name;
    uint32_t handle = 0;
    StorageKey key;
    std::shared_ptr<const void> owner;
};

struct PieceResourceDesc {
    std::string id;
    std::string kind;   // "buffer" or "texture"
    std::string element;
    std::string struct_name;
    std::vector<std::string> fields;
    uint32_t count = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    std::string format;
    uint32_t texels = 0;
    bool counted = false;
    bool publish = true;
    bool clear = false;
};

struct PiecePassDesc {
    std::string entry;
    uint32_t workgroups[3] = {1, 1, 1};
    std::vector<std::string> writes;
};

struct ProgramRecord {
    std::string id;
    std::string kind;   // "tensor", "pixels", "geometry", "operator", "piece"
    std::string output_kind;   // "tensor", "pixels", "geometry", "piece"
    std::string sha256;
    std::string state = "waiting";   // waiting, compiled, running, refused, stopped
    Json error;                      // null or {code, message, line, column}

    // One-pass fields
    std::string wgsl;
    std::string entry;
    std::string scene;
    std::string entity;
    std::string part;
    uint32_t max_count = 0;
    std::vector<std::string> arrays;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<int64_t> tensor_shape;
    uint32_t workgroups[3] = {0, 0, 0};
    std::string style_cmap = "viridis";
    std::optional<double> style_vmin;
    std::optional<double> style_vmax;

    // Inputs & params
    std::vector<std::pair<std::string, std::string>> inputs;   // (var, source "live:...")
    std::map<std::string, double> params;
    std::map<std::string, double> pending_params;
    std::map<std::string, std::string> param_types;
    std::vector<std::string> param_order;

    // Piece fields
    bool is_piece = false;
    bool has_derive = false;
    bool relayed = false;
    Json piece_pin;
    Json manifest;
    Json bind;
    Json segments;
    std::optional<std::string> panel;
    std::string common;
    std::string derive;
    std::string draw;
    std::map<std::string, std::pair<std::string, std::string>> piece_input_types;   // var -> (kind, dtype)
    std::vector<PieceResourceDesc> resources;
    std::vector<PiecePassDesc> passes;
    std::set<std::string> written_resources;
    bool sent_static = false;

    // Limits & runtime state
    uint32_t every_min = 1;
    double time_ms = 0.0;           // the stated limits.time_ms: the wish for a pass's GPU time; 0: none
    std::deque<double> pass_ms;     // the GPU times of its last kCostSamples passes
    uint32_t slow_every = 1;        // its own rate: one pass in slow_every, from pass_ms and time_ms
    Json warning;                   // program.slow_pass while slow_every is above 1
    uint64_t memory_mb = kProgramDefaultMemoryMb;
    uint32_t handle = 0;
    bool compiled = false;
    bool params_dirty = false;
    std::map<std::string, uint32_t> bound_handles;   // var -> import handle
    std::map<std::string, StorageKey> bound_keys;
    uint64_t runs = 0;
    int64_t last_step = -1;
    double last_pass_ms = -1.0;
    uint64_t memory_bytes = 0;
    std::chrono::steady_clock::time_point installed_at = std::chrono::steady_clock::now();

    double median_pass_ms() const {
        std::vector<double> sorted(pass_ms.begin(), pass_ms.end());
        std::sort(sorted.begin(), sorted.end());
        const std::size_t n = sorted.size();
        return n % 2 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0;
    }

    Json to_status_json() const {
        Json o = Json::object();
        o.set("id", id);
        o.set("kind", kind);
        o.set("state", state);
        if (is_piece && piece_pin.is_object()) o.set("piece", piece_pin);
        o.set("every", static_cast<uint64_t>(std::max(every_min, slow_every)));
        o.set("every_min", static_cast<uint64_t>(every_min));
        if (last_pass_ms >= 0.0) o.set("last_pass_ms", last_pass_ms);
        else o.set("last_pass_ms", Json());
        if (!pass_ms.empty()) o.set("median_pass_ms", median_pass_ms());
        else o.set("median_pass_ms", Json());
        o.set("last_cost_ms", Json());
        o.set("step_ms", Json());
        o.set("overhead_share", Json());
        o.set("passes_per_s", Json());
        if (last_step >= 0) o.set("last_step", static_cast<uint64_t>(last_step));
        else o.set("last_step", Json());
        o.set("runs", runs);
        o.set("memory_bytes", memory_bytes);
        o.set("memory_limit_bytes", memory_mb << 20);
        o.set("error", error.is_object() ? error : Json());
        o.set("warning", warning.is_object() ? warning : Json());
        o.set("sha256", sha256);
        return o;
    }

    wire::Program build_relay_set_msg() const {
        wire::Program m;
        m.request_id = 0;
        m.op = CALIPER_NET_PROGRAM_SET;
        m.id = id;
        m.piece = piece_pin;
        m.manifest = manifest;
        if (bind.is_object() && bind.size() > 0) m.bind = bind;
        if (!params.empty()) {
            Json po = Json::object();
            for (const auto& [k, v] : params) po.set(k, v);
            m.params = std::move(po);
        }
        m.panel = panel;
        if (segments.is_array() && segments.size() > 0) m.segments = segments;
        if (!common.empty()) m.common = common;
        if (!derive.empty()) m.derive = derive;
        if (!draw.empty()) m.draw = draw;
        return m;
    }
};

Json make_prog_error(const std::string& code, const std::string& message, uint32_t line = 0,
                     uint32_t column = 0) {
    Json e = Json::object();
    e.set("code", code);
    e.set("message", message.size() > CALIPER_NET_TEXT_MAX ? message.substr(0, CALIPER_NET_TEXT_MAX) : message);
    e.set("line", static_cast<uint64_t>(line));
    e.set("column", static_cast<uint64_t>(column));
    return e;
}

// A program whose median pass takes longer than its stated time_ms runs at a lower rate, one pass in
// ceil(median / time_ms), as a browser gives a page whose frame work runs long fewer frames; it is
// never stopped for it. Without a stated time_ms it has no wish and keeps its rate.
void note_pass_time(ProgramRecord& p) {
    if (p.last_pass_ms >= 0.0) {
        p.pass_ms.push_back(p.last_pass_ms);
        while (p.pass_ms.size() > kCostSamples) p.pass_ms.pop_front();
    }
    uint32_t every = 1;
    double median = 0.0;
    if (p.time_ms > 0.0 && !p.pass_ms.empty()) {
        median = p.median_pass_ms();
        every = static_cast<uint32_t>(std::min<double>(CALIPER_NET_PROGRAM_EVERY_MAX, std::ceil(median / p.time_ms)));
        every = std::max<uint32_t>(every, 1);
    }
    p.slow_every = every;
    if (every > 1) {
        char text[320];
        std::snprintf(text, sizeof text,
                      "The program runs at a lower rate: one pass in %u, because its median pass of %.2f ms is "
                      "above its limits.time_ms of %g ms. It continues to run, and its rate comes back when its "
                      "passes are faster.",
                      static_cast<unsigned>(every), median, p.time_ms);
        p.warning = make_prog_error(caliper_codes::kProgramSlowPass, text);
    } else {
        p.warning = Json();
    }
}

bool valid_sha256_pin(const std::string& h) {
    if (h.size() != 7 + 64 || h.compare(0, 7, "sha256:") != 0) return false;
    for (size_t i = 7; i < h.size(); ++i) {
        const char c = h[i];
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) return false;
    }
    return true;
}

bool valid_piece_dtype_expr(const std::string& expr) {
    if (expr.empty()) return false;
    size_t start = 0;
    while (start <= expr.size()) {
        size_t bar = expr.find('|', start);
        const std::string tok = bar == std::string::npos ? expr.substr(start) : expr.substr(start, bar - start);
        if (tok != "f32" && tok != "i32" && tok != "u32" && tok != "u8" && tok != "u16") return false;
        if (bar == std::string::npos) break;
        start = bar + 1;
    }
    return true;
}

bool parse_and_validate_piece(const wire::Program& msg, ProgramRecord& p, Json* err_out) {
    auto fail = [&](const char* code, const std::string& text) -> bool {
        *err_out = make_prog_error(code, text);
        return false;
    };

    p.is_piece = true;
    p.kind = CALIPER_NET_STATUS_PIECE;
    p.output_kind = CALIPER_NET_STATUS_PIECE;
    p.piece_pin = msg.piece;
    p.manifest = msg.manifest;
    p.bind = msg.bind;
    p.segments = msg.segments;
    p.panel = msg.panel;
    p.common = msg.common.value_or("");
    p.derive = msg.derive.value_or("");
    p.draw = msg.draw.value_or("");

    if (!p.manifest.is_object()) {
        return fail(caliper_codes::kPieceBadManifest, "A piece requires a manifest object.");
    }
    if (const Json* hv = msg.piece.find("hash"); hv && !hv->is_null()) {
        if (!hv->is_string() || !valid_sha256_pin(hv->as_string())) {
            return fail(caliper_codes::kPieceBadManifest, "piece.hash must have form 'sha256:<64 hex>'.");
        }
        p.sha256 = hv->as_string().substr(7);
    }

    if (const Json* ins = p.manifest.find("inputs"); ins && !ins->is_null()) {
        if (!ins->is_array() || ins->size() > CALIPER_NET_PROGRAM_MAX_INPUTS) {
            return fail(caliper_codes::kPieceBadManifest, "A piece has at most 8 inputs.");
        }
        for (const Json& x : ins->items()) {
            const Json* nv = x.is_object() ? x.find("name") : nullptr;
            if (!nv || !nv->is_string() || nv->as_string().empty()) {
                return fail(caliper_codes::kPieceBadManifest, "An input needs a name.");
            }
            const std::string name = nv->as_string();
            const Json* kv = x.find("kind");
            const std::string ikind = (kv && kv->is_string()) ? kv->as_string() : "tensor";
            const Json* dv = x.find("dtype");
            const std::string idtype = (dv && dv->is_string()) ? dv->as_string() : "f32";
            if ((ikind != "tensor" && ikind != "buffer") || !valid_piece_dtype_expr(idtype)) {
                return fail(caliper_codes::kPieceBadManifest, "Invalid kind or dtype for input '" + name + "'.");
            }
            std::string src;
            if (ikind == "tensor") {
                const Json* bv = p.bind.is_object() ? p.bind.find(name) : nullptr;
                const Json* ov = x.find("optional");
                const bool optional = ov && ov->is_bool() && ov->as_bool();
                if ((!bv || bv->is_null()) && optional) {
                    src = "";
                } else if (!bv || !bv->is_string() || bv->as_string().compare(0, 5, "live:") != 0 ||
                           bv->as_string().size() <= 5) {
                    return fail(caliper_codes::kPieceBadBinding,
                                "The tensor input '" + name + "' needs a binding live:<tensor>.");
                } else {
                    src = bv->as_string();
                }
            }
            p.inputs.push_back({name, src});
            p.piece_input_types[name] = {ikind, idtype};
        }
    }

    if (const Json* pms = p.manifest.find("params"); pms && !pms->is_null()) {
        if (!pms->is_array() || pms->size() > kProgramMaxParams) {
            return fail(caliper_codes::kPieceBadManifest, "A piece has at most 16 params.");
        }
        for (const Json& x : pms->items()) {
            const Json* nv = x.is_object() ? x.find("name") : nullptr;
            if (!nv || !nv->is_string() || nv->as_string().empty()) {
                return fail(caliper_codes::kPieceBadManifest, "A param needs a name.");
            }
            const std::string name = nv->as_string();
            const Json* tv = x.find("type");
            const std::string tp = (tv && tv->is_string()) ? tv->as_string() : "f32";
            if (tp != "f32" && tp != "i32" && tp != "u32") {
                return fail(caliper_codes::kPieceBadManifest, "Param '" + name + "' type must be f32, i32, or u32.");
            }
            double val = 0.0;
            if (const Json* dv = x.find("default"); dv && dv->is_number() && std::isfinite(dv->as_double()))
                val = dv->as_double();
            if (msg.params.is_object()) {
                if (const Json* gv = msg.params.find(name); gv && gv->is_number() && std::isfinite(gv->as_double()))
                    val = gv->as_double();
            }
            p.param_order.push_back(name);
            p.params[name] = val;
            p.param_types[name] = tp;
        }
    }

    std::set<std::string> res_ids;
    if (const Json* rss = p.manifest.find("resources"); rss && !rss->is_null()) {
        if (!rss->is_array() || rss->size() > CALIPER_NET_MAX_RESOURCES) {
            return fail(caliper_codes::kProgramBadResource, "A piece has at most 8 resources.");
        }
        for (const Json& x : rss->items()) {
            const Json* idv = x.is_object() ? x.find("id") : nullptr;
            if (!idv || !idv->is_string() || idv->as_string().empty()) {
                return fail(caliper_codes::kProgramBadResource, "A resource needs an id.");
            }
            PieceResourceDesc r;
            r.id = idv->as_string();
            const Json* kv = x.find("kind");
            r.kind = (kv && kv->is_string()) ? kv->as_string() : "buffer";
            if (r.kind != "buffer" && r.kind != "texture") {
                return fail(caliper_codes::kProgramBadResource, "Resource kind must be buffer or texture.");
            }
            if (const Json* v = x.find("element"); v && v->is_string()) r.element = v->as_string();
            if (const Json* v = x.find("struct"); v && v->is_string()) r.struct_name = v->as_string();
            if (const Json* v = x.find("fields"); v && !v->is_null()) {
                if (!v->is_array() || v->size() > kPieceMaxFields) {
                    return fail(caliper_codes::kProgramBadLayout, "Resource fields must be an array of at most 16 items.");
                }
                for (const Json& f : v->items()) {
                    if (!f.is_string()) return fail(caliper_codes::kProgramBadLayout, "Resource field must be a string.");
                    r.fields.push_back(f.as_string());
                }
            }
            uint64_t u = 0;
            if (r.kind == "texture") {
                const Json* wv = x.find("width");
                const Json* hv = x.find("height");
                uint64_t wu = 0, hu = 0;
                if (!wv || !wv->get_u64(&wu) || wu < 1 || wu > CALIPER_NET_RESOURCE_SIDE_MAX || !hv ||
                    !hv->get_u64(&hu) || hu < 1 || hu > CALIPER_NET_RESOURCE_SIDE_MAX) {
                    return fail(caliper_codes::kProgramBadResource, "Texture width and height must be in 1..8192.");
                }
                r.width = static_cast<uint32_t>(wu);
                r.height = static_cast<uint32_t>(hu);
                if (const Json* fv = x.find("format"); fv && !fv->is_null()) {
                    if (!fv->is_string() ||
                        (fv->as_string() != CALIPER_NET_TEXTURE_RGBA8 && fv->as_string() != CALIPER_NET_TEXTURE_R8 &&
                         fv->as_string() != CALIPER_NET_TEXTURE_R32UINT)) {
                        return fail(caliper_codes::kProgramBadResource, "Unsupported texture format.");
                    }
                    r.format = fv->as_string();
                } else {
                    r.format = CALIPER_NET_TEXTURE_RGBA8;
                }
                if (const Json* tv = x.find("texels"); tv && !tv->is_null()) {
                    if (!tv->get_u64(&u) || u < 1 || u > wu * hu) {
                        return fail(caliper_codes::kProgramBadResource, "Texture texels out of range.");
                    }
                    r.texels = static_cast<uint32_t>(u);
                }
            } else {
                const Json* cv = x.find("count");
                if (!cv || !cv->get_u64(&u) || u < 1) {
                    return fail(caliper_codes::kProgramBadResource, "Buffer resource requires positive count.");
                }
                r.count = static_cast<uint32_t>(u);
            }
            if (const Json* v = x.find("counted"); v && v->is_bool()) r.counted = v->as_bool();
            if (const Json* v = x.find("publish"); v && v->is_bool()) r.publish = v->as_bool();
            if (const Json* v = x.find("clear"); v && v->is_bool()) r.clear = v->as_bool();
            res_ids.insert(r.id);
            p.resources.push_back(std::move(r));
        }
    }

    if (const Json* drv = p.manifest.find("derive"); drv && drv->is_object()) {
        p.has_derive = true;
        if (p.derive.empty()) {
            return fail(caliper_codes::kPieceBadManifest, "A piece with a derive half requires derive WGSL.");
        }
        const Json* ps = drv->find("passes");
        if (!ps || !ps->is_array() || ps->size() == 0 || ps->size() > kPieceMaxPasses) {
            return fail(caliper_codes::kProgramBadPass, "derive.passes requires 1 to 8 passes.");
        }
        for (const Json& x : ps->items()) {
            if (!x.is_object()) return fail(caliper_codes::kProgramBadPass, "Each pass must be an object.");
            PiecePassDesc pp;
            const Json* e = x.find("entry");
            if (!e || !e->is_string() || e->as_string().empty()) {
                return fail(caliper_codes::kProgramBadPass, "derive pass requires an entry point.");
            }
            pp.entry = e->as_string();
            if (const Json* wg = x.find("workgroups"); wg && !wg->is_null()) {
                if (!wg->is_array() || wg->size() != 3) {
                    return fail(caliper_codes::kProgramBadPass, "derive pass workgroups must hold 3 counts.");
                }
                for (int k = 0; k < 3; ++k) {
                    uint64_t u = 0;
                    if (!wg->at(k).get_u64(&u) || u < 1 || u > CALIPER_NET_PROGRAM_WORKGROUPS_MAX) {
                        return fail(caliper_codes::kProgramBadPass, "derive pass workgroups out of range.");
                    }
                    pp.workgroups[k] = static_cast<uint32_t>(u);
                }
            }
            if (const Json* ws = x.find("writes"); ws && !ws->is_null()) {
                if (!ws->is_array()) return fail(caliper_codes::kProgramUnknownResource, "pass writes must be an array.");
                for (const Json& w : ws->items()) {
                    if (!w.is_string() || !res_ids.count(w.as_string())) {
                        return fail(caliper_codes::kProgramUnknownResource,
                                    "derive pass writes names an undeclared resource.");
                    }
                    pp.writes.push_back(w.as_string());
                    p.written_resources.insert(w.as_string());
                }
            }
            p.passes.push_back(std::move(pp));
        }
        if (const Json* ev = drv->find("every"); ev && !ev->is_null()) {
            uint64_t u = 0;
            if (!ev->get_u64(&u) || u < 1 || u > CALIPER_NET_PROGRAM_EVERY_MAX) {
                return fail(caliper_codes::kProgramOverLimits, "derive.every out of range.");
            }
            p.every_min = static_cast<uint32_t>(u);
        }
        if (const Json* tm = drv->find("time_ms"); tm && !tm->is_null()) {
            if (!tm->is_number() || tm->is_bool() || !std::isfinite(tm->as_double()) || tm->as_double() <= 0.0 ||
                tm->as_double() > static_cast<double>(CALIPER_NET_PROGRAM_TIME_MS_MAX)) {
                return fail(caliper_codes::kProgramOverLimits, "derive.time_ms out of range.");
            }
            p.time_ms = tm->as_double();
        }
        if (const Json* mm = drv->find("memory_mb"); mm && !mm->is_null()) {
            uint64_t u = 0;
            if (!mm->get_u64(&u) || u < 1 || u > CALIPER_NET_PROGRAM_MEMORY_MB_MAX) {
                return fail(caliper_codes::kProgramOverLimits, "derive.memory_mb out of range.");
            }
            p.memory_mb = u;
        }
    }
    return true;
}

bool parse_and_validate_one_pass(const wire::Program& msg, ProgramRecord& p, Json* err_out) {
    auto fail = [&](const char* code, const std::string& text) -> bool {
        *err_out = make_prog_error(code, text);
        return false;
    };

    const Json& d = msg.declaration;
    if (!d.is_object()) {
        return fail(caliper_codes::kProgramInterfaceMismatch, "PROGRAM set requires a declaration object.");
    }
    p.wgsl = msg.wgsl.value_or("");
    p.sha256 = msg.sha256.value_or("");
    p.scene = msg.scene.value_or("");
    if (p.wgsl.empty() || p.wgsl.size() > CALIPER_NET_PROGRAM_SOURCE_MAX) {
        return fail(caliper_codes::kProgramInterfaceMismatch, "Program WGSL source is empty or exceeds limit.");
    }
    if (const Json* e = d.find("entry"); e && e->is_string()) p.entry = e->as_string();

    const Json* out = d.find("output");
    if (!out || !out->is_object()) {
        return fail(caliper_codes::kProgramInterfaceMismatch, "Program declaration requires an 'output' object.");
    }
    const Json* okv = out->find("kind");
    if (!okv || !okv->is_string()) {
        return fail(caliper_codes::kProgramInterfaceMismatch, "Program output requires a 'kind'.");
    }
    p.output_kind = okv->as_string();
    if (p.output_kind != "tensor" && p.output_kind != "pixels" && p.output_kind != "geometry") {
        return fail(caliper_codes::kProgramInterfaceMismatch, "Unsupported output kind '" + p.output_kind + "'.");
    }
    p.kind = (d.find("builtin") && d.find("builtin")->is_string()) ? "operator" : p.output_kind;

    if (p.output_kind == "tensor") {
        const Json* sh = out->find("shape");
        if (!sh || !sh->is_array() || sh->size() == 0 || sh->size() > CALIPER_PRODUCER_MAX_DIMS) {
            return fail(caliper_codes::kProgramInterfaceMismatch, "Tensor output requires shape of positive ints.");
        }
        for (const Json& x : sh->items()) {
            int64_t v = 0;
            if (!x.is_int() || x.is_bool() || !x.get_i64(&v) || v <= 0) {
                return fail(caliper_codes::kProgramInterfaceMismatch, "Tensor output shape dimensions must be positive.");
            }
            p.tensor_shape.push_back(v);
        }
    } else if (p.output_kind == "pixels") {
        uint64_t w = 0, h = 0;
        const Json* wv = out->find("width");
        const Json* hv = out->find("height");
        if (!wv || !wv->get_u64(&w) || w < 1 || w > CALIPER_NET_PROGRAM_SIDE_MAX || !hv || !hv->get_u64(&h) ||
            h < 1 || h > CALIPER_NET_PROGRAM_SIDE_MAX) {
            return fail(caliper_codes::kProgramOverLimits, "Pixels output width and height must be in 1..2048.");
        }
        p.width = static_cast<uint32_t>(w);
        p.height = static_cast<uint32_t>(h);
    } else {
        const Json* pt = out->find("part");
        if (!pt || !pt->is_string() ||
            (pt->as_string() != CALIPER_NET_PART_POINTS && pt->as_string() != CALIPER_NET_PART_LINES)) {
            return fail(caliper_codes::kProgramInterfaceMismatch, "Geometry output part must be 'points' or 'lines'.");
        }
        p.part = pt->as_string();
        uint64_t mc = 0;
        const Json* mcv = out->find("max_count");
        if (!mcv || !mcv->get_u64(&mc) || mc < 1 || mc > CALIPER_NET_PROGRAM_MAX_COUNT) {
            return fail(caliper_codes::kProgramOverLimits, "Geometry max_count must be in 1..1000000.");
        }
        p.max_count = static_cast<uint32_t>(mc);
        if (const Json* arr = out->find("arrays"); arr && arr->is_array()) {
            for (const Json& a : arr->items()) {
                if (!a.is_string()) return fail(caliper_codes::kProgramInterfaceMismatch, "Geometry arrays must be strings.");
                p.arrays.push_back(a.as_string());
            }
        }
        if (const Json* ent = out->find("entity"); ent && ent->is_string()) p.entity = ent->as_string();
        else p.entity = "programs/" + p.id;
        if (const Json* st = out->find("style"); st && st->is_object()) {
            if (const Json* cm = st->find("colormap"); cm && cm->is_string()) p.style_cmap = cm->as_string();
            if (const Json* vn = st->find("vmin"); vn && vn->is_number() && std::isfinite(vn->as_double()))
                p.style_vmin = vn->as_double();
            if (const Json* vx = st->find("vmax"); vx && vx->is_number() && std::isfinite(vx->as_double()))
                p.style_vmax = vx->as_double();
        }
    }

    if (const Json* ins = d.find("inputs"); ins && !ins->is_null()) {
        if (!ins->is_array() || ins->size() > CALIPER_NET_PROGRAM_MAX_INPUTS) {
            return fail(caliper_codes::kProgramInterfaceMismatch, "A program has at most 8 inputs.");
        }
        for (const Json& x : ins->items()) {
            const Json* vv = x.is_object() ? x.find("var") : nullptr;
            const Json* sv = x.is_object() ? x.find("source") : nullptr;
            if (!vv || !vv->is_string() || vv->as_string().empty() || !sv || !sv->is_string() ||
                sv->as_string().compare(0, 5, "live:") != 0 || sv->as_string().size() <= 5) {
                return fail(caliper_codes::kProgramUnknownInput, "Program input requires var and live:<name> source.");
            }
            p.inputs.push_back({vv->as_string(), sv->as_string()});
        }
    }

    if (const Json* lim = d.find("limits"); lim && !lim->is_null()) {
        if (!lim->is_object()) return fail(caliper_codes::kProgramInterfaceMismatch, "limits must be an object.");
        if (const Json* ev = lim->find("every"); ev && !ev->is_null()) {
            uint64_t u = 0;
            if (!ev->get_u64(&u) || u < 1 || u > CALIPER_NET_PROGRAM_EVERY_MAX) {
                return fail(caliper_codes::kProgramOverLimits, "limits.every out of range.");
            }
            p.every_min = static_cast<uint32_t>(u);
        }
        if (const Json* tm = lim->find("time_ms"); tm && !tm->is_null()) {
            if (!tm->is_number() || tm->is_bool() || !std::isfinite(tm->as_double()) || tm->as_double() <= 0.0 ||
                tm->as_double() > static_cast<double>(CALIPER_NET_PROGRAM_TIME_MS_MAX)) {
                return fail(caliper_codes::kProgramOverLimits, "limits.time_ms out of range.");
            }
            p.time_ms = tm->as_double();
        }
        if (const Json* mm = lim->find("memory_mb"); mm && !mm->is_null()) {
            uint64_t u = 0;
            if (!mm->get_u64(&u) || u < 1 || u > CALIPER_NET_PROGRAM_MEMORY_MB_MAX) {
                return fail(caliper_codes::kProgramOverLimits, "limits.memory_mb out of range.");
            }
            p.memory_mb = u;
        }
    }

    if (const Json* wg = d.find("workgroups"); wg && !wg->is_null()) {
        if (!wg->is_array() || wg->size() != 3) {
            return fail(caliper_codes::kProgramInterfaceMismatch, "workgroups must hold 3 counts.");
        }
        for (int k = 0; k < 3; ++k) {
            uint64_t u = 0;
            if (!wg->at(k).get_u64(&u) || u < 1 || u > CALIPER_NET_PROGRAM_WORKGROUPS_MAX) {
                return fail(caliper_codes::kProgramOverLimits, "workgroups count out of range.");
            }
            p.workgroups[k] = static_cast<uint32_t>(u);
        }
    }

    if (const Json* pm = d.find("params"); pm && !pm->is_null()) {
        if (!pm->is_object() || pm->size() > kProgramMaxParams) {
            return fail(caliper_codes::kProgramInterfaceMismatch, "params must be an object of at most 16 entries.");
        }
        for (const auto& [k, v] : pm->members()) {
            if (v.is_number() && !v.is_bool() && std::isfinite(v.as_double())) {
                p.params[k] = v.as_double();
            } else {
                return fail(caliper_codes::kProgramInterfaceMismatch, "param '" + k + "' must be a finite number.");
            }
        }
    }
    return true;
}

}  // namespace

struct ProgramManager::Impl {
    mutable std::mutex mu;
    ProgramCallbacks cbs;
    std::function<void()> pre_sync;

    std::map<std::string, PublishedEntry> published;
    uint64_t pub_version = 0;

    caliper_producer* rt = nullptr;
    std::map<uint32_t, ImportRecord> imports;
    std::map<std::string, uint32_t> newest_import;

    std::map<std::string, ProgramRecord> programs;
    std::vector<std::string> program_order;
    std::vector<uint32_t> pending_remove_handles;
    std::vector<std::shared_ptr<const void>> abandoned_owners;
    uint64_t split_version = 0;
    bool shutting_down = false;

    void reap_abandoned_locked() {
        if (!abandoned_owners.empty() && g_loaded.load(std::memory_order_acquire) && g_api.reaping &&
            g_api.reaping() == 0) {
            abandoned_owners.clear();
        }
    }

    void abandon_runtime_locked(const std::string& code, const std::string& msg) {
        for (auto& [pid, p] : programs) {
            if (p.state == "compiled" || p.state == "running") {
                p.state = "stopped";
                p.error = make_prog_error(code, msg);
            }
            p.compiled = false;
            p.handle = 0;
            p.bound_handles.clear();
            p.bound_keys.clear();
        }
        for (auto& [h, rec] : imports) {
            if (rec.owner) abandoned_owners.push_back(std::move(rec.owner));
        }
        imports.clear();
        newest_import.clear();
        pending_remove_handles.clear();
        if (rt && g_loaded.load(std::memory_order_acquire)) {
            g_api.destroy(rt);
        }
        rt = nullptr;
    }

    // A lost device: the runtime and its imports go, and every live program waits to compile
    // again on a new runtime at its next step, with the error program.device_lost until then.
    void lose_runtime_locked(const std::string& msg) {
        for (auto& [pid, p] : programs) {
            if (p.state == "compiled" || p.state == "running") {
                p.state = "waiting";
                p.error = make_prog_error(caliper_codes::kProgramDeviceLost, msg);
            }
            p.compiled = false;
            p.handle = 0;
            p.bound_handles.clear();
            p.bound_keys.clear();
        }
        imports.clear();
        newest_import.clear();
        pending_remove_handles.clear();
        if (rt && g_loaded.load(std::memory_order_acquire)) g_api.destroy(rt);
        rt = nullptr;
    }

    bool ensure_runtime_locked(Json* err_out) {
        if (rt) return true;
        std::string load_err;
        if (!load_producer_api(&load_err)) {
            if (err_out) *err_out = make_prog_error(caliper_codes::kProgramUnavailable, load_err);
            return false;
        }
        caliper_producer_error pe{};
        const caliper_producer_status st = g_api.create(nullptr, &rt, &pe);
        if (st != CALIPER_PRODUCER_OK) {
            const std::string code = pe.code ? pe.code : caliper_codes::kProgramUnavailable;
            const std::string msg = pe.message ? pe.message : "Failed to initialize GPU producer runtime.";
            if (err_out) *err_out = make_prog_error(code, msg, pe.line, pe.column);
            g_api.error_free(&pe);
            rt = nullptr;
            return false;
        }
        return true;
    }

    bool import_published_locked(const std::string& name, const PublishedEntry& pub, uint32_t* out_handle,
                                 Json* err_out) {
        auto nit = newest_import.find(name);
        if (nit != newest_import.end()) {
            auto iit = imports.find(nit->second);
            if (iit != imports.end() && iit->second.key == pub.key) {
                *out_handle = iit->first;
                return true;
            }
        }
        if (!pub.view.device.is_metal() || !pub.view.native_handle) {
            *err_out = make_prog_error(caliper_codes::kProgramImportRefused,
                                       "Tensor '" + name +
                                           "' is not on Metal; the producer runtime imports Metal buffers in place.");
            return false;
        }
        if (!pub.view.is_contiguous()) {
            *err_out = make_prog_error(caliper_codes::kProgramImportRefused,
                                       "Tensor '" + name + "' is not contiguous.");
            return false;
        }
        uint32_t pdtype = 0;
        if (!to_producer_dtype(pub.view.dtype, &pdtype)) {
            *err_out = make_prog_error(caliper_codes::kProgramImportRefused,
                                       "Tensor '" + name + "' has an unsupported dtype.");
            return false;
        }
        if (pub.view.shape.size() > CALIPER_PRODUCER_MAX_DIMS) {
            *err_out = make_prog_error(caliper_codes::kProgramImportRefused,
                                       "Tensor '" + name + "' exceeds 8 dimensions.");
            return false;
        }
        if (!ensure_runtime_locked(err_out)) return false;

        caliper_producer_tensor t{};
        t.name = name.c_str();
        t.buffer = pub.view.native_handle;
        t.byte_offset = pub.view.byte_offset;
        t.byte_size = pub.key.byte_size;
        t.dtype = pdtype;
        t.ndim = static_cast<uint32_t>(pub.view.shape.size());
        for (size_t i = 0; i < pub.view.shape.size(); ++i) t.shape[i] = pub.view.shape[i];

        uint32_t h = 0;
        caliper_producer_error pe{};
        const caliper_producer_status st = g_api.import_tensor(rt, &t, &h, &pe);
        if (st != CALIPER_PRODUCER_OK) {
            const std::string code = pe.code ? pe.code : caliper_codes::kProgramImportRefused;
            const std::string msg = pe.message ? pe.message : "Import refused.";
            *err_out = make_prog_error(code, msg, pe.line, pe.column);
            g_api.error_free(&pe);
            return false;
        }
        ImportRecord rec;
        rec.name = name;
        rec.handle = h;
        rec.key = pub.key;
        rec.owner = pub.view.owner;
        imports[h] = std::move(rec);
        newest_import[name] = h;
        *out_handle = h;
        return true;
    }

    void release_unused_imports_locked() {
        if (!rt) return;
        std::set<uint32_t> used;
        for (const auto& [id, p] : programs) {
            for (const auto& [v, h] : p.bound_handles) used.insert(h);
        }
        for (auto it = imports.begin(); it != imports.end();) {
            if (used.count(it->first)) {
                ++it;
                continue;
            }
            auto nit = newest_import.find(it->second.name);
            if (nit != newest_import.end() && nit->second == it->first) newest_import.erase(nit);
            g_api.release(rt, it->first);
            it = imports.erase(it);
        }
    }

    // Try compiling program `p`. Sets p.state = "compiled", "waiting", or "refused".
    void try_compile_locked(ProgramRecord& p) {
        if (p.is_piece && !p.has_derive) {
            p.state = "compiled";
            p.error = Json();
            return;
        }

        // First verify all required live:<name> inputs are currently published.
        std::vector<std::pair<std::string, const PublishedEntry*>> resolved;
        for (const auto& [var, src] : p.inputs) {
            if (p.is_piece) {
                auto tit = p.piece_input_types.find(var);
                if (tit == p.piece_input_types.end() || tit->second.first != "tensor" || src.empty()) {
                    resolved.push_back({var, nullptr});
                    continue;
                }
            }
            if (src.compare(0, 5, "live:") != 0) {
                p.state = "refused";
                p.error = make_prog_error(caliper_codes::kProgramUnknownInput,
                                          "Unsupported input source '" + src + "'.");
                return;
            }
            const std::string tname = src.substr(5);
            auto pit = published.find(tname);
            if (pit == published.end()) {
                p.state = "waiting";
                p.error = Json();
                return;
            }
            resolved.push_back({var, &pit->second});
        }

        Json err;
        if (!ensure_runtime_locked(&err)) {
            p.state = "refused";
            p.error = std::move(err);
            return;
        }

        std::map<std::string, uint32_t> new_handles;
        std::map<std::string, StorageKey> new_keys;
        std::vector<caliper_producer_input> c_inputs;
        std::vector<const char*> c_input_types;
        std::vector<uint8_t> c_input_unbound;
        c_inputs.reserve(p.inputs.size());

        for (size_t i = 0; i < p.inputs.size(); ++i) {
            const std::string& var = p.inputs[i].first;
            const std::string& src = p.inputs[i].second;
            const PublishedEntry* pub = resolved[i].second;
            if (!pub) {
                c_inputs.push_back({var.c_str(), 0});
                if (p.is_piece) {
                    const auto& td = p.piece_input_types[var];
                    c_input_types.push_back(td.second.c_str());
                    c_input_unbound.push_back(td.first == "tensor" ? 1 : 0);
                }
                continue;
            }
            const std::string tname = src.substr(5);
            uint32_t h = 0;
            if (!import_published_locked(tname, *pub, &h, &err)) {
                p.state = "refused";
                p.error = std::move(err);
                return;
            }
            new_handles[var] = h;
            new_keys[var] = pub->key;
            c_inputs.push_back({var.c_str(), h});
            if (p.is_piece) {
                c_input_types.push_back(p.piece_input_types[var].second.c_str());
                c_input_unbound.push_back(0);
            }
        }

        uint32_t new_prog = 0;
        caliper_producer_error pe{};
        caliper_producer_status st = CALIPER_PRODUCER_OK;

        if (p.is_piece) {
            std::vector<caliper_producer_resource_desc> c_res;
            std::vector<std::vector<const char*>> c_fields(p.resources.size());
            c_res.reserve(p.resources.size());
            for (size_t i = 0; i < p.resources.size(); ++i) {
                const auto& r = p.resources[i];
                for (const auto& f : r.fields) c_fields[i].push_back(f.c_str());
                caliper_producer_resource_desc rd{};
                rd.id = r.id.c_str();
                rd.kind = r.kind == "texture" ? CALIPER_PRODUCER_RESOURCE_TEXTURE
                                              : CALIPER_PRODUCER_RESOURCE_BUFFER;
                rd.element = r.element.empty() ? nullptr : r.element.c_str();
                rd.struct_name = r.struct_name.empty() ? nullptr : r.struct_name.c_str();
                rd.fields = c_fields[i].empty() ? nullptr : c_fields[i].data();
                rd.field_count = c_fields[i].size();
                rd.count = r.count;
                rd.width = r.width;
                rd.height = r.height;
                rd.counted = r.counted ? 1u : 0u;
                rd.publish = r.publish ? 1u : 0u;
                rd.clear = r.clear ? 1u : 0u;
                rd.format = r.format.empty() ? nullptr : r.format.c_str();
                rd.texels = r.texels;
                c_res.push_back(rd);
            }

            std::vector<caliper_producer_derive_pass> c_passes;
            std::vector<std::vector<const char*>> c_writes(p.passes.size());
            c_passes.reserve(p.passes.size());
            for (size_t i = 0; i < p.passes.size(); ++i) {
                const auto& ps = p.passes[i];
                for (const auto& w : ps.writes) c_writes[i].push_back(w.c_str());
                caliper_producer_derive_pass dp{};
                dp.entry = ps.entry.c_str();
                dp.workgroups[0] = ps.workgroups[0];
                dp.workgroups[1] = ps.workgroups[1];
                dp.workgroups[2] = ps.workgroups[2];
                dp.writes = c_writes[i].empty() ? nullptr : c_writes[i].data();
                dp.write_count = c_writes[i].size();
                c_passes.push_back(dp);
            }

            std::vector<caliper_producer_param> c_params;
            std::vector<const char*> c_ptypes;
            for (const auto& pname : p.param_order) {
                c_params.push_back({pname.c_str(), p.params[pname]});
                c_ptypes.push_back(p.param_types[pname].c_str());
            }

            std::string hash_pin;
            if (const Json* hv = p.piece_pin.find("hash"); hv && hv->is_string()) hash_pin = hv->as_string();

            caliper_producer_derive_desc dd{};
            dd.id = p.id.c_str();
            dd.piece_hash = hash_pin.empty() ? nullptr : hash_pin.c_str();
            dd.wgsl = p.derive.data();
            dd.wgsl_size = p.derive.size();
            dd.common = p.common.empty() ? nullptr : p.common.data();
            dd.common_size = p.common.size();
            dd.inputs = c_inputs.empty() ? nullptr : c_inputs.data();
            dd.input_count = c_inputs.size();
            dd.input_types = c_input_types.empty() ? nullptr : c_input_types.data();
            dd.resources = c_res.empty() ? nullptr : c_res.data();
            dd.resource_count = c_res.size();
            dd.passes = c_passes.empty() ? nullptr : c_passes.data();
            dd.pass_count = c_passes.size();
            dd.params = c_params.empty() ? nullptr : c_params.data();
            dd.param_types = c_ptypes.empty() ? nullptr : c_ptypes.data();
            dd.param_count = c_params.size();
            dd.time_limit_ms = p.time_ms;
            dd.memory_limit_bytes = p.memory_mb << 20;
            dd.input_unbound = c_input_unbound.empty() ? nullptr : c_input_unbound.data();
            st = g_api.compile_derive(rt, &dd, &new_prog, &pe);
        } else {
            std::vector<const char*> c_arrays;
            for (const auto& a : p.arrays) c_arrays.push_back(a.c_str());
            std::vector<caliper_producer_param> c_params;
            for (const auto& [k, v] : p.params) c_params.push_back({k.c_str(), v});

            caliper_producer_program_desc d{};
            d.id = p.id.c_str();
            d.wgsl = p.wgsl.data();
            d.wgsl_size = p.wgsl.size();
            d.entry = p.entry.empty() ? nullptr : p.entry.c_str();
            d.inputs = c_inputs.empty() ? nullptr : c_inputs.data();
            d.input_count = c_inputs.size();
            if (p.output_kind == "tensor") d.output_kind = CALIPER_PRODUCER_TENSOR;
            else if (p.output_kind == "pixels") d.output_kind = CALIPER_PRODUCER_PIXELS;
            else d.output_kind = CALIPER_PRODUCER_GEOMETRY;
            d.part = (p.part == CALIPER_NET_PART_LINES) ? CALIPER_PRODUCER_LINES : CALIPER_PRODUCER_POINTS;
            d.max_count = p.max_count;
            d.arrays = c_arrays.empty() ? nullptr : c_arrays.data();
            d.array_count = c_arrays.size();
            d.width = p.width;
            d.height = p.height;
            d.tensor_ndim = static_cast<uint32_t>(p.tensor_shape.size());
            d.tensor_shape = p.tensor_shape.empty() ? nullptr : p.tensor_shape.data();
            d.params = c_params.empty() ? nullptr : c_params.data();
            d.param_count = c_params.size();
            d.workgroups[0] = p.workgroups[0];
            d.workgroups[1] = p.workgroups[1];
            d.workgroups[2] = p.workgroups[2];
            d.time_limit_ms = p.time_ms;
            d.memory_limit_bytes = p.memory_mb << 20;
            st = g_api.compile(rt, &d, &new_prog, &pe);
        }

        if (st != CALIPER_PRODUCER_OK) {
            const std::string code = pe.code ? pe.code : caliper_codes::kProgramCompileFailed;
            const std::string msg = pe.message ? pe.message : "Program compilation failed.";
            p.state = "refused";
            p.error = make_prog_error(code, msg, pe.line, pe.column);
            g_api.error_free(&pe);
            release_unused_imports_locked();
            return;
        }

        if (p.compiled) g_api.remove(rt, p.handle);
        p.handle = new_prog;
        p.compiled = true;
        p.bound_handles = std::move(new_handles);
        p.bound_keys = std::move(new_keys);
        p.sent_static = false;
        caliper_producer_program_status pst{};
        if (g_api.read_status(rt, p.handle, &pst) == CALIPER_PRODUCER_OK) {
            p.memory_bytes = pst.memory_bytes;
        }
        if (p.state != "running") p.state = "compiled";
        p.error = Json();
        release_unused_imports_locked();
    }

    wire::ProgramState build_state_locked(std::optional<uint32_t> request_id, int64_t step) const {
        wire::ProgramState ps;
        ps.request_id = request_id;
        if (step >= 0) ps.step = static_cast<uint64_t>(step);
        Json arr = Json::array();
        for (const auto& pid : program_order) {
            auto it = programs.find(pid);
            if (it != programs.end()) arr.push(it->second.to_status_json());
        }
        ps.programs = std::move(arr);
        return ps;
    }

    void remove_program_locked(const std::string& id, std::vector<std::function<void()>>* post_actions) {
        auto it = programs.find(id);
        if (it == programs.end()) return;
        ProgramRecord rec = std::move(it->second);
        programs.erase(it);
        program_order.erase(std::remove(program_order.begin(), program_order.end(), id), program_order.end());
        if (rec.compiled) pending_remove_handles.push_back(rec.handle);

        if (rec.is_piece && rec.relayed) {
            if (cbs.broadcast) {
                wire::Program rm;
                rm.request_id = 0;
                rm.op = CALIPER_NET_PROGRAM_REMOVE;
                rm.id = rec.id;
                auto bc = cbs.broadcast;
                post_actions->push_back([bc, rm]() { bc(rm, CALIPER_NET_CAP_RESOURCES); });
            }
        } else if (!rec.is_piece && rec.runs > 0) {
            if ((rec.output_kind == "tensor" || rec.output_kind == "pixels") && cbs.remove_view) {
                auto fn = cbs.remove_view;
                std::string vname = "program." + rec.id;
                post_actions->push_back([fn, vname]() { fn(vname); });
            } else if (rec.output_kind == "geometry" && !rec.scene.empty() && cbs.clear_geometry) {
                auto fn = cbs.clear_geometry;
                std::string sc = rec.scene;
                std::string ent = rec.entity;
                post_actions->push_back([fn, sc, ent]() { fn(sc, ent); });
            }
        }
    }
};

ProgramManager::ProgramManager() : impl_(std::make_unique<Impl>()) {}
ProgramManager::~ProgramManager() { shutdown(); }

void ProgramManager::set_callbacks(ProgramCallbacks cbs) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->cbs = std::move(cbs);
}

void ProgramManager::set_pre_sync(std::function<void()> fn) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->pre_sync = std::move(fn);
}

void ProgramManager::publish_tensor(const std::string& name, const TensorView& tensor) {
    if (!valid_publish_name(name))
        throw std::invalid_argument(
            "publication name must match [A-Za-z0-9_][A-Za-z0-9_.-]*: " + name);
    std::lock_guard<std::mutex> lk(impl_->mu);
    PublishedEntry e;
    e.view = tensor;
    e.key.buffer = tensor.device.is_metal() ? tensor.native_handle : const_cast<void*>(tensor.data);
    e.key.byte_offset = tensor.byte_offset;
    e.key.byte_size = tensor.nbytes();
    e.key.dtype = tensor.dtype;
    e.key.shape = tensor.shape;
    e.version = ++impl_->pub_version;
    impl_->published[name] = std::move(e);
}

void ProgramManager::unpublish_tensor(const std::string& name) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->published.erase(name);
}

void ProgramManager::clear_publications() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->published.clear();
}

bool ProgramManager::is_producer_loaded() const { return g_loaded.load(std::memory_order_acquire); }

const void* ProgramManager::mtl_buffer_contents_if_loaded(void* mtl_buffer) const {
    if (!mtl_buffer || !g_loaded.load(std::memory_order_acquire)) return nullptr;
    return g_api.buffer_contents ? g_api.buffer_contents(mtl_buffer) : nullptr;
}

void ProgramManager::on_peer_attached(ConnId conn, bool cap_programs, bool cap_resources) {
    std::function<int64_t()> current_step_fn;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->shutting_down) return;
        current_step_fn = impl_->cbs.current_step;
    }
    const int64_t cur_step = current_step_fn ? current_step_fn() : -1;

    std::vector<wire::Program> relays;
    std::optional<wire::ProgramState> ps;
    std::function<void(ConnId, const wire::Message&)> send_peer;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->shutting_down) return;
        send_peer = impl_->cbs.send_peer;
        if (cap_programs && !impl_->programs.empty()) ps = impl_->build_state_locked(std::nullopt, cur_step);
        if (cap_resources) {
            for (const auto& pid : impl_->program_order) {
                auto it = impl_->programs.find(pid);
                if (it != impl_->programs.end() && it->second.is_piece && it->second.relayed &&
                    it->second.state != "refused") {
                    relays.push_back(it->second.build_relay_set_msg());
                }
            }
        }
    }
    if (!send_peer) return;
    for (const auto& r : relays) send_peer(conn, r);
    if (ps.has_value()) send_peer(conn, *ps);
}

void ProgramManager::on_program(ConnId conn, const wire::Program& msg) {
    std::function<void(ConnId, const wire::Message&)> send_peer;
    std::function<void(const wire::Message&, const std::string&)> broadcast;
    std::function<bool(ConnId)> may_control;
    std::function<int64_t()> current_step_fn;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->shutting_down) return;
        send_peer = impl_->cbs.send_peer;
        broadcast = impl_->cbs.broadcast;
        may_control = impl_->cbs.peer_may_control;
        current_step_fn = impl_->cbs.current_step;
    }

    auto send_err = [&](const char* code, const std::string& text) {
        if (!send_peer) return;
        wire::Error e;
        e.code = code;
        e.message = text;
        e.in_reply_to = CALIPER_NET_MSG_PROGRAM;
        e.request_id = msg.request_id;
        send_peer(conn, e);
    };

    if (!may_control || !may_control(conn)) {
        send_err(CALIPER_NET_ERR_FORBIDDEN, "this server does not allow control");
        return;
    }

    if (msg.op == CALIPER_NET_PROGRAM_SET && !msg.piece.is_object()) {
        if (!msg.wgsl.has_value() || !msg.sha256.has_value()) {
            send_err(CALIPER_NET_ERR_BAD_REQUEST, "PROGRAM set requires wgsl and sha256");
            return;
        }
        const std::string got = caliper_host::sha256_hex(msg.wgsl->data(), msg.wgsl->size());
        if (got != *msg.sha256) {
            send_err(CALIPER_NET_ERR_BAD_REQUEST, "'sha256' is not the SHA-256 of 'wgsl'");
            return;
        }
    }

    const int64_t cur_step = current_step_fn ? current_step_fn() : -1;

    std::vector<std::function<void()>> post_actions;
    std::optional<wire::ProgramState> state_reply;
    std::optional<wire::Program> relay_msg;
    std::optional<std::pair<const char*, std::string>> err_reply;

    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->shutting_down) return;
        if (msg.op == CALIPER_NET_PROGRAM_REMOVE) {
            impl_->remove_program_locked(msg.id, &post_actions);
            state_reply = impl_->build_state_locked(msg.request_id, cur_step);
        } else if (msg.op == CALIPER_NET_PROGRAM_PARAMS) {
            auto it = impl_->programs.find(msg.id);
            if (it != impl_->programs.end() && msg.params.is_object()) {
                ProgramRecord& p = it->second;
                std::vector<std::pair<std::string, double>> updates;
                bool bad_key = false;
                std::string bad_name;
                for (const auto& [k, v] : msg.params.members()) {
                    if (!v.is_number() || v.is_bool() || !std::isfinite(v.as_double())) continue;
                    if (p.is_piece && !p.param_types.count(k)) {
                        bad_key = true;
                        bad_name = k;
                        break;
                    }
                    updates.emplace_back(k, v.as_double());
                }
                if (bad_key) {
                    p.error = make_prog_error(caliper_codes::kProgramParamsMismatch,
                                              "Unknown parameter '" + bad_name + "'.");
                } else if (!updates.empty()) {
                    if (p.compiled && impl_->rt) {
                        std::vector<caliper_producer_param> c_params;
                        c_params.reserve(updates.size());
                        for (const auto& [k, v] : updates) c_params.push_back({k.c_str(), v});
                        caliper_producer_error pe{};
                        const caliper_producer_status pst =
                            g_api.set_params(impl_->rt, p.handle, c_params.data(), c_params.size(), &pe);
                        if (pst == CALIPER_PRODUCER_OK) {
                            for (const auto& [k, v] : updates) p.params[k] = v;
                            p.pending_params.clear();
                            p.params_dirty = false;
                            p.error = Json();
                        } else {
                            const std::string code = pe.code ? pe.code : caliper_codes::kProgramParamsMismatch;
                            const std::string text = pe.message ? pe.message : "set_params refused";
                            p.error = make_prog_error(code, text, pe.line, pe.column);
                            g_api.error_free(&pe);
                        }
                    } else {
                        for (const auto& [k, v] : updates) p.pending_params[k] = v;
                        p.params_dirty = true;
                    }
                }
            }
            state_reply = impl_->build_state_locked(msg.request_id, cur_step);
        } else if (msg.op == CALIPER_NET_PROGRAM_SET) {
            if (!impl_->programs.count(msg.id) && impl_->programs.size() >= CALIPER_NET_MAX_PROGRAMS) {
                err_reply = std::make_pair(CALIPER_NET_ERR_LIMIT, std::string("at most 16 programs installed"));
            } else {
                impl_->remove_program_locked(msg.id, &post_actions);

                ProgramRecord p;
                p.id = msg.id;
                p.installed_at = std::chrono::steady_clock::now();

                Json val_err;
                const bool valid = msg.piece.is_object()
                                       ? parse_and_validate_piece(msg, p, &val_err)
                                       : parse_and_validate_one_pass(msg, p, &val_err);
                impl_->program_order.push_back(p.id);
                ProgramRecord& stored = impl_->programs[p.id] = std::move(p);
                if (!valid) {
                    stored.state = "refused";
                    stored.error = std::move(val_err);
                } else if (stored.is_piece && !stored.has_derive) {
                    stored.state = "compiled";
                    stored.relayed = true;
                    relay_msg = stored.build_relay_set_msg();
                } else {
                    impl_->try_compile_locked(stored);
                    if (stored.is_piece && (stored.state == "compiled" || stored.state == "running")) {
                        stored.relayed = true;
                        relay_msg = stored.build_relay_set_msg();
                    }
                }
                state_reply = impl_->build_state_locked(msg.request_id, cur_step);
            }
        }
    }

    if (err_reply.has_value()) {
        send_err(err_reply->first, err_reply->second);
        return;
    }
    for (auto& fn : post_actions) fn();
    if (relay_msg.has_value() && broadcast) broadcast(*relay_msg, CALIPER_NET_CAP_RESOURCES);
    if (state_reply.has_value() && send_peer) send_peer(conn, *state_reply);
}

void ProgramManager::run_at_step(int64_t step) {
    std::function<void()> sync_fn;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->shutting_down) return;
        impl_->reap_abandoned_locked();
        if (impl_->programs.empty() && impl_->pending_remove_handles.empty()) return;
        sync_fn = impl_->pre_sync;
    }
    if (sync_fn) sync_fn();

    struct PendingOutput {
        std::function<void()> emit;
    };
    std::vector<PendingOutput> outputs;
    std::optional<wire::ProgramState> state_broadcast;
    std::function<void(const wire::Message&, const std::string&)> broadcast;

    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->shutting_down) return;
        impl_->reap_abandoned_locked();
        broadcast = impl_->cbs.broadcast;
        if (!impl_->pending_remove_handles.empty() && impl_->rt) {
            for (uint32_t h : impl_->pending_remove_handles) g_api.remove(impl_->rt, h);
            impl_->pending_remove_handles.clear();
            impl_->release_unused_imports_locked();
        }
        if (impl_->programs.empty()) return;

        bool state_changed = false;
        std::vector<std::string> due_ids;

        for (const auto& pid : impl_->program_order) {
            auto it = impl_->programs.find(pid);
            if (it == impl_->programs.end()) continue;
            ProgramRecord& p = it->second;
            if (p.state == "refused" || p.state == "stopped") continue;
            if (p.is_piece && !p.has_derive) continue;

            if (p.state == "waiting") {
                const std::string prev = p.state;
                impl_->try_compile_locked(p);
                if (p.state != prev) state_changed = true;
                if (p.state != "compiled" && p.state != "running") continue;
                if (p.is_piece && !p.relayed) {
                    p.relayed = true;
                    if (broadcast) {
                        wire::Program rmsg = p.build_relay_set_msg();
                        outputs.push_back({[broadcast, rmsg = std::move(rmsg)]() {
                            broadcast(rmsg, CALIPER_NET_CAP_RESOURCES);
                        }});
                    }
                }
            }

            // Rebind or recompile if any published input changed storage.
            bool need_recompile = false;
            for (const auto& [var, src] : p.inputs) {
                if (src.compare(0, 5, "live:") != 0) continue;
                const std::string tname = src.substr(5);
                auto pit = impl_->published.find(tname);
                if (pit == impl_->published.end()) {
                    need_recompile = true;
                    break;
                }
                auto kit = p.bound_keys.find(var);
                if (kit == p.bound_keys.end() || kit->second == pit->second.key) continue;

                const uint32_t old_h = p.bound_handles[var];
                uint32_t new_h = 0;
                Json err;
                if (!impl_->import_published_locked(tname, pit->second, &new_h, &err)) {
                    p.state = "refused";
                    p.error = std::move(err);
                    state_changed = true;
                    need_recompile = false;
                    break;
                }
                if (kit->second.byte_size == pit->second.key.byte_size &&
                    kit->second.dtype == pit->second.key.dtype && impl_->rt) {
                    caliper_producer_error pe{};
                    const caliper_producer_status rs = g_api.rebind(impl_->rt, p.handle, old_h, new_h, &pe);
                    if (rs == CALIPER_PRODUCER_OK) {
                        p.bound_handles[var] = new_h;
                        p.bound_keys[var] = pit->second.key;
                    } else {
                        g_api.error_free(&pe);
                        need_recompile = true;
                        break;
                    }
                } else {
                    need_recompile = true;
                    break;
                }
            }
            if (need_recompile) {
                impl_->try_compile_locked(p);
                state_changed = true;
                if (p.state != "compiled" && p.state != "running") continue;
            }
            if (!p.compiled || p.state == "refused" || p.state == "stopped") continue;
            if (p.params_dirty && impl_->rt && !p.pending_params.empty()) {
                std::vector<caliper_producer_param> c_params;
                c_params.reserve(p.pending_params.size());
                for (const auto& [k, v] : p.pending_params) c_params.push_back({k.c_str(), v});
                caliper_producer_error pe{};
                const caliper_producer_status pst =
                    g_api.set_params(impl_->rt, p.handle, c_params.data(), c_params.size(), &pe);
                if (pst == CALIPER_PRODUCER_OK) {
                    for (const auto& [k, v] : p.pending_params) p.params[k] = v;
                    p.error = Json();
                } else {
                    const std::string code = pe.code ? pe.code : caliper_codes::kProgramParamsMismatch;
                    const std::string text = pe.message ? pe.message : "set_params refused";
                    p.error = make_prog_error(code, text, pe.line, pe.column);
                    g_api.error_free(&pe);
                    state_changed = true;
                }
                p.pending_params.clear();
                p.params_dirty = false;
            }
            if (p.last_step >= 0 && step - p.last_step < static_cast<int64_t>(std::max(p.every_min, p.slow_every)))
                continue;

            due_ids.push_back(p.id);
        }

        impl_->release_unused_imports_locked();

        if (!due_ids.empty() && impl_->rt) {
            const auto now = std::chrono::steady_clock::now();
            for (const auto& pid : due_ids) {
                if (!impl_->rt) break;
                auto it = impl_->programs.find(pid);
                if (it == impl_->programs.end()) continue;
                ProgramRecord& p = it->second;
                if (!p.compiled || p.state == "refused" || p.state == "stopped") continue;

                caliper_producer_frame frame{};
                frame.step = step;
                frame.time_s = std::chrono::duration<double>(now - p.installed_at).count();
                frame.every = p.every_min;

                caliper_producer_pass pass{};
                caliper_producer_error pe{};
                const uint32_t handle = p.handle;
                const caliper_producer_status run_st = g_api.run(impl_->rt, &handle, 1, &frame, 0.0, &pass, &pe);
                state_changed = true;
                if (run_st != CALIPER_PRODUCER_OK) {
                    const std::string code = pe.code ? pe.code : caliper_codes::kProgramTimeout;
                    const std::string msg = pe.message ? pe.message : "GPU program run failed.";
                    g_api.error_free(&pe);
                    if (run_st == CALIPER_PRODUCER_TIMEOUT) {
                        impl_->abandon_runtime_locked(code, msg);
                        break;
                    }
                    if (run_st == CALIPER_PRODUCER_DEVICE_LOST) {
                        impl_->lose_runtime_locked(msg);
                        break;
                    }
                    p.state = "stopped";
                    p.error = make_prog_error(code, msg);
                    continue;
                }
                if (pass.failed) {
                    // The driver ended the pass's command buffer with an error: a failed pass, not
                    // a run. The program keeps running and runs again at its next pass.
                    caliper_producer_program_status fst{};
                    std::string text = "The GPU ended a pass of " + p.id +
                                       " with an error. The program runs again at its next pass.";
                    if (g_api.read_status(impl_->rt, p.handle, &fst) == CALIPER_PRODUCER_OK && fst.last_failure)
                        text = fst.last_failure;
                    p.error = make_prog_error(caliper_codes::kProgramPassFailed, text);
                    continue;
                }

                caliper_producer_program_status pst{};
                if (g_api.read_status(impl_->rt, p.handle, &pst) == CALIPER_PRODUCER_OK) {
                    p.runs = pst.runs;
                    p.last_step = pst.last_step;
                    p.last_pass_ms = pst.last_pass_ms;
                    p.memory_bytes = pst.memory_bytes;
                    note_pass_time(p);
                    if (pst.state == CALIPER_PRODUCER_RUNNING) p.state = "running";
                    else if (pst.state == CALIPER_PRODUCER_STOPPED) {
                        p.state = "stopped";
                        p.error = make_prog_error(pst.stop_code ? pst.stop_code : caliper_codes::kProgramTimeout,
                                                  "The runtime stopped the program.");
                    }
                }
                if (p.state != "running") continue;
                if (const Json* c = p.error.is_object() ? p.error.find("code") : nullptr;
                    c && c->is_string() && c->as_string() == caliper_codes::kProgramPassFailed)
                    p.error = Json();   // a good pass after a failed one

                // Copy outputs out of shared Metal storage while lock is held.
                if (p.is_piece) {
                    const bool first = !p.sent_static;
                    bool resource_failed = false;
                    for (const auto& r : p.resources) {
                        if (!r.publish) continue;
                        if (!first && !p.written_resources.count(r.id)) continue;
                        caliper_producer_output out{};
                        caliper_producer_error re{};
                        if (g_api.read_resource(impl_->rt, p.handle, r.id.c_str(), &out, &re) !=
                            CALIPER_PRODUCER_OK) {
                            g_api.error_free(&re);
                            continue;
                        }
                        const void* base = g_api.buffer_contents(out.buffer);
                        if (!base) continue;
                        PackedResource pr;
                        pr.id = r.id;
                        pr.count = out.count;
                        pr.stride = out.words * 4;
                        if (out.narrow == 1 &&
                            (r.element == CALIPER_NET_ELEMENT_U8 || r.element == CALIPER_NET_ELEMENT_U16)) {
                            pr.element = r.element;
                            pr.elements = out.elements;
                        }
                        if (r.kind == "texture" && out.count > 0 && out.width > 0 && out.height > 0) {
                            pr.width = out.width;
                            pr.height = out.height;
                            if (!r.format.empty() && r.format != CALIPER_NET_TEXTURE_RGBA8)
                                pr.format = r.format;
                        }
                        pr.bytes.resize(static_cast<size_t>(out.byte_size));
                        if (out.byte_size > 0)
                            std::memcpy(pr.bytes.data(),
                                        static_cast<const uint8_t*>(base) + out.byte_offset,
                                        static_cast<size_t>(out.byte_size));
                        try {
                            auto frames = encode_resource_frames(
                                p.id, pr, static_cast<uint64_t>(std::max<int64_t>(0, p.last_step)),
                                &impl_->split_version);
                            auto bfn = impl_->cbs.broadcast_frame;
                            if (bfn) {
                                outputs.push_back({[bfn, frames = std::move(frames)]() {
                                    for (const auto& f : frames) bfn(f, CALIPER_NET_CAP_RESOURCES);
                                }});
                            }
                        } catch (const std::exception& e) {
                            p.state = "stopped";
                            p.error = make_prog_error(caliper_codes::kProgramResourceTooLarge, e.what());
                            resource_failed = true;
                            break;
                        }
                    }
                    if (!resource_failed) p.sent_static = true;
                } else if (p.output_kind == "tensor") {
                    caliper_producer_output out{};
                    caliper_producer_error oe{};
                    if (g_api.read_output(impl_->rt, p.handle, "out", &out, &oe) == CALIPER_PRODUCER_OK) {
                        const void* base = g_api.buffer_contents(out.buffer);
                        if (base && out.byte_size > 0) {
                            auto buf = std::make_shared<std::vector<uint8_t>>(
                                static_cast<const uint8_t*>(base) + out.byte_offset,
                                static_cast<const uint8_t*>(base) + out.byte_offset + out.byte_size);
                            TensorView tv = TensorView::from_cpu(buf->data(), DType::F32, p.tensor_shape, {}, buf);
                            auto pv = impl_->cbs.publish_view;
                            std::string vname = "program." + p.id;
                            if (pv) outputs.push_back({[pv, vname, tv]() { pv(vname, tv); }});
                        }
                    } else {
                        g_api.error_free(&oe);
                    }
                } else if (p.output_kind == "pixels") {
                    caliper_producer_output out{};
                    caliper_producer_error oe{};
                    if (g_api.read_output(impl_->rt, p.handle, "pixels", &out, &oe) == CALIPER_PRODUCER_OK) {
                        const void* base = g_api.buffer_contents(out.buffer);
                        if (base && out.byte_size > 0) {
                            auto buf = std::make_shared<std::vector<uint8_t>>(
                                static_cast<const uint8_t*>(base) + out.byte_offset,
                                static_cast<const uint8_t*>(base) + out.byte_offset + out.byte_size);
                            TensorView tv = TensorView::from_cpu(
                                buf->data(), DType::U8,
                                {static_cast<int64_t>(p.height), static_cast<int64_t>(p.width), 4}, {}, buf);
                            auto pv = impl_->cbs.publish_view;
                            std::string vname = "program." + p.id;
                            if (pv) outputs.push_back({[pv, vname, tv]() { pv(vname, tv); }});
                        }
                    } else {
                        g_api.error_free(&oe);
                    }
                } else if (p.output_kind == "geometry" && !p.scene.empty()) {
                    auto read_arr = [&](const char* aname, DType dt, std::vector<int64_t> shape,
                                        uint32_t* out_count = nullptr) -> std::optional<TensorView> {
                        caliper_producer_output out{};
                        caliper_producer_error oe{};
                        if (g_api.read_output(impl_->rt, p.handle, aname, &out, &oe) != CALIPER_PRODUCER_OK) {
                            g_api.error_free(&oe);
                            return std::nullopt;
                        }
                        const size_t cols_per_row =
                            (shape.size() >= 2 && shape[1] > 0) ? static_cast<size_t>(shape[1]) : 1u;
                        const size_t req_bytes = static_cast<size_t>(out.count) * cols_per_row * dtype_size(dt);
                        if (out.byte_size < req_bytes) return std::nullopt;
                        if (out_count) *out_count = out.count;
                        const void* base = g_api.buffer_contents(out.buffer);
                        if (!base) return std::nullopt;
                        auto buf = std::make_shared<std::vector<uint8_t>>(
                            static_cast<const uint8_t*>(base) + out.byte_offset,
                            static_cast<const uint8_t*>(base) + out.byte_offset + out.byte_size);
                        if (shape.empty()) shape = {static_cast<int64_t>(out.count)};
                        else shape[0] = static_cast<int64_t>(out.count);
                        return TensorView::from_cpu(buf->data(), dt, std::move(shape), {}, buf);
                    };
                    uint32_t cnt = 0;
                    auto pos = read_arr("positions", DType::F32, {0, 3}, &cnt);
                    if (pos.has_value()) {
                        if (p.part == CALIPER_NET_PART_LINES && (cnt % 2) == 1) {
                            --cnt;
                            pos->shape[0] = cnt;
                        }
                        std::optional<TensorView> cols, vals, rads;
                        for (const auto& a : p.arrays) {
                            uint32_t arr_cnt = 0;
                            if (a == "colors") {
                                cols = read_arr("colors", DType::U8, {0, 4}, &arr_cnt);
                                if (cols && arr_cnt >= cnt) cols->shape[0] = cnt;
                                else cols.reset();
                            } else if (a == "values") {
                                vals = read_arr("values", DType::F32, {0}, &arr_cnt);
                                if (vals && arr_cnt >= cnt) vals->shape[0] = cnt;
                                else vals.reset();
                            } else if (a == "radii") {
                                rads = read_arr("radii", DType::F32, {0}, &arr_cnt);
                                if (rads && arr_cnt >= cnt) rads->shape[0] = cnt;
                                else rads.reset();
                            }
                        }
                        auto pg = impl_->cbs.publish_geometry;
                        if (pg) {
                            outputs.push_back({[pg, sc = p.scene, ent = p.entity, pt = p.part,
                                                pos = *pos, cols, vals, rads, cm = p.style_cmap,
                                                vn = p.style_vmin, vx = p.style_vmax]() {
                                pg(sc, ent, pt, pos, cols, vals, rads, cm, vn, vx);
                            }});
                        }
                    }
                }
            }
        }

        if (state_changed) state_broadcast = impl_->build_state_locked(std::nullopt, step);
    }

    for (auto& o : outputs) o.emit();
    if (state_broadcast.has_value() && broadcast) broadcast(*state_broadcast, CALIPER_NET_CAP_PROGRAMS);
}

void ProgramManager::shutdown() {
    std::vector<std::shared_ptr<const void>> keep_owners;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->shutting_down = true;
        for (auto& o : impl_->abandoned_owners) {
            if (o) keep_owners.push_back(std::move(o));
        }
        impl_->abandoned_owners.clear();
        for (auto& [h, rec] : impl_->imports) {
            if (rec.owner) keep_owners.push_back(std::move(rec.owner));
        }
        if (impl_->rt && g_loaded.load(std::memory_order_acquire)) {
            for (uint32_t h : impl_->pending_remove_handles) g_api.remove(impl_->rt, h);
            impl_->pending_remove_handles.clear();
            for (auto& [id, p] : impl_->programs) {
                if (p.compiled) g_api.remove(impl_->rt, p.handle);
            }
            impl_->programs.clear();
            impl_->program_order.clear();
            for (auto& [h, rec] : impl_->imports) g_api.release(impl_->rt, h);
            impl_->imports.clear();
            impl_->newest_import.clear();
            g_api.destroy(impl_->rt);
            impl_->rt = nullptr;
        } else {
            impl_->programs.clear();
            impl_->program_order.clear();
            impl_->imports.clear();
            impl_->newest_import.clear();
        }
        impl_->published.clear();
    }
    if (!keep_owners.empty() && g_loaded.load(std::memory_order_acquire) && g_api.reaping &&
        g_api.reaping() > 0) {
        // Keep imported Metal buffers alive until the GPU driver finishes any timed-out pass.
        std::thread([owners = std::move(keep_owners)]() mutable {
            while (g_api.reaping() > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(kReaperPollMs));
            }
            owners.clear();
        }).detach();
    }
}

}  // namespace caliper::detail
