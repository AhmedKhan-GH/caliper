// Shared producer runtime (caliper_producer.h, design/gpu-programs.md,
// design/producer-runtime.md): the graphics layer without a window on the
// device of the script's tensors, with its own command queue. It imports each
// tensor in place with the layer's read_only flag, checks a program with the
// sandbox of caliper_builder_programs and its own binder, translates it with
// caliper-wgsl, and runs one submit for each due program, waited for before
// caliper_producer_run() returns.
//
// Without the caliper-wgsl library, caliper_producer_compile() answers
// CALIPER_PRODUCER_UNSUPPORTED with program.compiler_unavailable. Without the
// sandbox library (a build without the builder), the runtime's own checks
// below still hold the read-only rule, the limits and the bindings.
#include "producer/caliper_producer.h"
#include "producer/caliper_producer_derive.h"

#include "../../caliper_codes.gen.h"
#include "gfx/gfx.h"
#if defined(CALIPER_PRODUCER_VULKAN)
#include "producer/producer_cuda.h"
#include "producer/cuda_pool.h"
#include "gfx/vulkan_backend.h"
#include "gfx/vulkan_device.h"
#else
#include "gfx/metal_backend.h"
#endif

#if defined(CALIPER_PRODUCER_HAVE_WGSL)
#include <caliper/wgsl.h>
#endif
#if defined(CALIPER_PRODUCER_HAVE_SANDBOX)
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/programs/sandbox.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace caliper_gfx;

namespace {

// ---- codes and limits (design/gpu-programs.md; the same strings and numbers as
// caliper_builder/programs/sandbox.h and blueprint/program.h, which a build without the
// builder lacks)
constexpr const char* kTooLarge = caliper_codes::kProgramTooLarge;
constexpr const char* kCompileFailed = caliper_codes::kProgramCompileFailed;
constexpr const char* kNoEntry = caliper_codes::kProgramNoEntry;
constexpr const char* kBindingUndeclared = caliper_codes::kProgramBindingUndeclared;
constexpr const char* kWritesInput = caliper_codes::kProgramWritesInput;
constexpr const char* kOutputMismatch = caliper_codes::kProgramOutputMismatch;
constexpr const char* kOverLimits = caliper_codes::kProgramOverLimits;
constexpr const char* kCompilerUnavailable = caliper_codes::kProgramCompilerUnavailable;
constexpr const char* kUnknownInput = caliper_codes::kProgramUnknownInput;
constexpr const char* kImportRefused = caliper_codes::kProgramImportRefused;
constexpr const char* kOverMemory = caliper_codes::kProgramOverMemory;
constexpr const char* kLayerRefused = caliper_codes::kProgramLayerRefused;
constexpr const char* kDeviceLost = caliper_codes::kProgramDeviceLost;
constexpr const char* kUnavailable = caliper_codes::kProgramUnavailable;
constexpr const char* kParamsMismatch = caliper_codes::kProgramParamsMismatch;
// The derive half of a piece (design/programmable-graphics.md, Check Codes); the same strings
// as caliper_builder/programs/pieces.h.
constexpr const char* kBadManifest = caliper_codes::kPieceBadManifest;
constexpr const char* kBadBinding = caliper_codes::kPieceBadBinding;
constexpr const char* kBadResource = caliper_codes::kProgramBadResource;
constexpr const char* kBadLayout = caliper_codes::kProgramBadLayout;
constexpr const char* kBadPass = caliper_codes::kProgramBadPass;
constexpr const char* kUnknownResource = caliper_codes::kProgramUnknownResource;
constexpr const char* kEntryStage = caliper_codes::kProgramEntryStage;
constexpr const char* kBindingNotAllowed = caliper_codes::kProgramBindingNotAllowed;
constexpr const char* kOverWebLimits = caliper_codes::kProgramOverWebLimits;
constexpr const char* kWorkgroupMemory = caliper_codes::kProgramWorkgroupMemory;
// The storage buffers that one derive pass binds, WebGPU's maxStorageBuffersPerShaderStage.
constexpr uint32_t kPassStorageMax = 8;
constexpr size_t kParamsMax = 16;

constexpr size_t kSourceBytes = 64 * 1024;
constexpr size_t kInputs = 8;
constexpr uint32_t kMaxCount = 1000000;
constexpr uint32_t kPixelsSide = 2048;
constexpr double kTimeMsMax = 50.0;
constexpr uint64_t kMemoryMax = uint64_t(512) << 20;
[[maybe_unused]] constexpr uint32_t kWorkgroupInvocations = 256;
constexpr uint32_t kWorkgroupsPerDimension = 65535;
constexpr uint32_t kFrameBytes = 32;
// The derive half: its limits (blueprint/piece.h, piece_limits) and the bytes of a composed module,
// the header with the lib modules, common.wgsl and derive.wgsl of 64 KiB each.
constexpr size_t kDerivePasses = 8;
constexpr size_t kResources = 8;
constexpr size_t kFields = 16;
constexpr uint32_t kResourceCountMax = 33554432;   // blueprint/piece.h, kCountMax
constexpr uint32_t kTextureSideMax = 8192;   // blueprint/piece.h, kTextureSideMax: WebGPU's default
constexpr uint32_t kStrideMax = 256;
constexpr uint64_t kResourceBytesMax = uint64_t(64) << 20;            // a private resource
constexpr uint64_t kPublishedResourceBytesMax = uint64_t(128) << 20;  // blueprint/piece.h, kPublishedResourceBytesMax
constexpr uint64_t kPublishedTextureBytesMax = uint64_t(256) << 20;   // blueprint/piece.h, kPublishedTextureBytesMax
constexpr size_t kCommonBytes = 9 * kSourceBytes;
[[maybe_unused]] constexpr size_t kComposedBytes = 16 * kSourceBytes;   // used only with the sandbox and the compiler

#if defined(CALIPER_PRODUCER_HAVE_SANDBOX)
namespace pl = caliper_builder::blueprint::program_limits;
static_assert(kSourceBytes == pl::kProgramSourceBytes && kInputs == pl::kInputs && kMaxCount == pl::kMaxCount &&
                  kPixelsSide == pl::kPixelsSide && kWorkgroupInvocations == pl::kWorkgroupInvocations &&
                  kFrameBytes == pl::kFrameUniformBytes,
              "the runtime's limits are those of blueprint/program.h");
#endif

// The uniform `caliper` (design/gpu-programs.md, Frame Uniform).
struct CaliperFrame {
    uint32_t step, pass_index, max_count, width, height;
    float time_s;
    uint32_t every, pad;
};
static_assert(sizeof(CaliperFrame) == kFrameBytes, "CaliperFrame is 32 bytes");

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

char* dup_text(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

caliper_producer_status fail(caliper_producer_error* e, caliper_producer_status s, const char* code,
                             const std::string& message, uint32_t line = 0, uint32_t column = 0) {
    if (e) {   // the caller frees an earlier message (caliper_producer_error_free)
        e->status = s;
        e->code = code;
        e->line = line;
        e->column = column;
        e->message = dup_text(message);
    }
    return s;
}

// A static copy of a sandbox code: the error's code is never freed.
[[maybe_unused]] const char* static_code(const std::string& code) {
    static const char* const kKnown[] = {
        kTooLarge, kCompileFailed, kNoEntry, kBindingUndeclared, kWritesInput, kOutputMismatch, kOverLimits,
        kCompilerUnavailable, kUnknownInput, kImportRefused, kOverMemory, kLayerRefused,
        kDeviceLost, kUnavailable, kParamsMismatch, caliper_codes::kProgramDirectiveNotAllowed,
        caliper_codes::kProgramNeedsReview, kBadManifest, kBadBinding, kBadResource, kBadLayout, kBadPass,
        kUnknownResource, kEntryStage, kBindingNotAllowed, caliper_codes::kProgramReservedName,
        caliper_codes::kPieceUnknownImport, kOverWebLimits, kWorkgroupMemory};
    for (const char* k : kKnown)
        if (code == k) return k;
    return caliper_codes::kProgramCompileFailed;
}

uint64_t align4(uint64_t n) { return (n + 3) & ~uint64_t(3); }

// The name of an imported tensor's dtype as a piece's dtype names it, or nullptr for a type that no
// tensor input reads (f16, bf16, i64).
const char* dtype_name(uint32_t dtype) {
    switch (dtype) {
        case CALIPER_PRODUCER_F32: return "f32";
        case CALIPER_PRODUCER_I32: return "i32";
        case CALIPER_PRODUCER_U32: return "u32";
        case CALIPER_PRODUCER_U8: return "u8";
        case CALIPER_PRODUCER_U16: return "u16";
        default: return nullptr;
    }
}

// The bytes of one element of an imported tensor's dtype, 0 for an unknown one.
uint32_t dtype_bytes(uint32_t dtype) {
    switch (dtype) {
        case CALIPER_PRODUCER_U8: return 1;
        case CALIPER_PRODUCER_F16: case CALIPER_PRODUCER_BF16: case CALIPER_PRODUCER_U16: return 2;
        case CALIPER_PRODUCER_F32: case CALIPER_PRODUCER_I32: case CALIPER_PRODUCER_U32: return 4;
        case CALIPER_PRODUCER_I64: return 8;
        default: return 0;
    }
}

enum class Kind { Storage, Uniform, Other };

struct Bound {   // one binding of the reflection, neutral of caliper-wgsl's header
    uint32_t group = 0, binding = 0, msl_index = 0;
    Kind kind = Kind::Other;
    bool read = false, write = false;
    uint64_t size = 0;
    std::string name;
};

struct Import {
#if defined(CALIPER_PRODUCER_VULKAN)
    std::shared_ptr<caliper_producer_cuda::CudaImport> retained;
#endif
    bool live = false;
    std::string name;
    Buffer buffer;
    uint64_t byte_offset = 0, byte_size = 0;
    uint32_t dtype = CALIPER_PRODUCER_F32;
    uint32_t ndim = 0;
    int64_t shape[CALIPER_PRODUCER_MAX_DIMS] = {};
};

struct OutputArray {
    std::string name;
    Buffer buffer;
    uint32_t words = 1;
    uint64_t bytes = 0;
};

// One field of the uniform `params`: its name, its type (0 f32, 1 i32, 2 u32,
// as sandbox.h's ParamType) and its value now.
struct ParamSlot {
    std::string name;
    uint32_t type = 0;
    double value = 0;
};

// One resource of a derive program (design/programmable-graphics.md, Resources): its buffer in
// shared storage, which keeps its contents between runs, and the counter of a counted buffer.
struct ResourceSlot {
    std::string id;
    uint32_t kind = CALIPER_PRODUCER_RESOURCE_BUFFER;
    uint32_t count = 0;      // elements of a buffer, the most texels of a texture
    uint32_t stride = 0;     // bytes of one element; 4 for a texture and a narrow buffer, one word
    uint32_t per_word = 1;   // narrow elements in a word: 4 for u8, 2 for u16
    bool counted = false, publish = true, clear = false;
    Buffer buffer, counter;
    uint64_t bytes = 0;
    uint32_t valid = 0;      // min(counter, count) after the last run, else count; a texture's texels
    // A texture: its format, its largest sides, the host-visible <id>_size that the derive half writes,
    // and the size of the last run's version (0 by 0 for a version without texels).
    bool r8 = false;
    uint32_t width = 0, height = 0;
    Buffer size;
    uint32_t version_width = 0, version_height = 0;
};

// One compute pass of a derive program: a program and a pipeline for its entry point, compiled
// from the module that keeps only that entry point, thus it binds only what the entry point uses
// (at most kPassStorageMax storage buffers), with the Metal indices and the sizes buffer of that
// program alone.
struct DerivePassSlot {
    std::string entry;
    Program program;
    Pipeline pipeline;
    std::vector<BindGroup> groups;
    std::vector<Bound> bound;          // the bindings of this pass's module
    bool frame = false;                // binds the uniform `caliper` with its dynamic offset
    uint32_t dispatch[3] = {1, 1, 1};
};

struct Prog {
    bool live = false;
    bool derive = false;               // the derive half of a piece: passes and resources
    std::vector<ResourceSlot> resources;
    std::vector<DerivePassSlot> passes;
    Buffer shapes;                     // derive: the uniform `shapes`, host-visible; null without tensors
    std::string id;
    uint32_t kind = CALIPER_PRODUCER_GEOMETRY;
    uint32_t max_count = 0, width = 0, height = 0;
    uint64_t tensor_elements = 0;      // tensor only: the elements of `out`
    std::vector<ParamSlot> params;     // the fields of struct Params, in struct order
    Buffer params_buffer;              // the uniform `params`, host-visible; null without params
    std::vector<OutputArray> arrays;   // geometry arrays, the one array "pixels", or "out"
    Buffer count;                      // geometry only
    Program program;
    Pipeline pipeline;
    std::vector<BindGroup> groups;     // indexed by group number
    bool frame = false;                // binds the uniform `caliper` from the frame's arena
    uint32_t dispatch[3] = {1, 1, 1};
    std::vector<uint32_t> tensors;     // the import handles it binds
    std::vector<Bound> bound;          // the reflection's bindings, for the bind groups
    std::vector<std::pair<std::string, uint32_t>> inputs;   // WGSL variable, import handle
    std::vector<std::string> unbound;  // derive: optional tensor inputs without a tensor
    std::vector<std::string> typed;    // derive: the typed inputs (u8, u16 or several types), in order, whose
                                       // element count follows the shapes of all tensor inputs in `shapes`
    Buffer placeholder;                // derive: the 16 zero bytes that an unbound input binds
    double time_limit_ms = 0.0;        // the stated limits.time_ms, 0 without one: a wish for the
                                       // program's rate, which the library keeps (never a stop)
    uint64_t memory_bytes = 0;
    uint32_t state = CALIPER_PRODUCER_COMPILED;
    uint64_t runs = 0;
    int64_t last_step = -1;
    double last_pass_ms = -1.0;
    uint32_t valid = 0;                // min(count, max_count) after the last pass
    const char* stop_code = nullptr;
    bool output_failed = false;       // the last command buffer may have written partial output
    uint64_t failed_passes = 0;        // passes whose command buffer the driver ended with an error
    std::string last_failure;          // the text of the last one; empty when none
};

}  // namespace

namespace {

// Writes the values of `p`'s params into its uniform buffer, 4 bytes each in
// struct order: f32, or i32 and u32 rounded and clamped (sandbox.h,
// pack_params()). The pass that reads them has completed, because a pass
// waits before it returns.
void write_params(Backend& be, const Prog& p) {
    auto* m = static_cast<uint8_t*>(be.mapped(p.params_buffer));
    if (!m) return;
    for (size_t i = 0; i < p.params.size(); ++i) {
        const ParamSlot& s = p.params[i];
        uint32_t bits = 0;
        if (s.type == 0) {
            const float f = float(s.value);
            std::memcpy(&bits, &f, 4);
        } else if (s.type == 1) {
            const int32_t n = int32_t(std::llround(std::clamp(s.value, -2147483648.0, 2147483647.0)));
            std::memcpy(&bits, &n, 4);
        } else {
            bits = uint32_t(std::llround(std::clamp(s.value, 0.0, 4294967295.0)));
        }
        std::memcpy(m + i * 4, &bits, 4);
    }
}

}  // namespace

struct caliper_producer {
#if defined(CALIPER_PRODUCER_VULKAN)
    std::shared_ptr<caliper_gfx::VulkanDevice> device;
    std::shared_ptr<caliper_producer_cuda::CudaStorage> storage;
    std::map<uint64_t, std::shared_ptr<caliper_producer_cuda::CudaAllocation>> output_owners;
    bool blocked = false;
#else
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
#endif
    std::unique_ptr<Backend> be;
    std::vector<Import> imports;   // handle = index + 1
    std::vector<Prog> programs;    // handle = index + 1
    double created_ms = 0;
    const char* dead = nullptr;    // the code that stopped every program after a lost device
};

namespace {

#if !defined(CALIPER_PRODUCER_VULKAN)
bool open_device(caliper_producer* rt, id<MTLDevice> device) {
    if (rt->be) return true;
    if (device == nil) return false;
    rt->device = device;
    rt->queue = [device newCommandQueue];
    if (rt->queue == nil) return false;
    rt->be = make_metal_backend((__bridge void*)rt->device, (__bridge void*)rt->queue);
    return rt->be != nullptr;
}

#endif

const char* no_device_message() {
#if defined(CALIPER_PRODUCER_VULKAN)
    return "The runtime has no compatible CUDA and Vulkan device.";
#else
    return "This machine has no Metal device.";
#endif
}

bool ensure_device(caliper_producer* rt) {
#if defined(CALIPER_PRODUCER_VULKAN)
    return rt->be != nullptr;
#else
    return rt->be || open_device(rt, MTLCreateSystemDefaultDevice());
#endif
}

Import* import_of(caliper_producer* rt, uint32_t h) {
    if (h == 0 || h > rt->imports.size() || !rt->imports[h - 1].live) return nullptr;
    return &rt->imports[h - 1];
}

Prog* prog_of(caliper_producer* rt, uint32_t h) {
    if (h == 0 || h > rt->programs.size() || !rt->programs[h - 1].live) return nullptr;
    return &rt->programs[h - 1];
}

// The bytes of a program's uniform `params`: 4 for each field, padded to 16, at least 16.
uint64_t params_bytes(const Prog& p) {
    return std::max<uint64_t>(16, ((p.params.size() * 4 + 15) / 16) * 16);
}

// The bind groups of a program from its bindings, its inputs' imports, its params and its
// outputs. On a failure the groups made so far are released and *what names the one that failed.
// The bind groups of `program` over `bound`, the bindings of its module: the program's own, or
// those of one derive pass when given.
bool make_groups(caliper_producer* rt, const Prog& p, Program program, std::vector<BindGroup>* out,
                 std::string* what, const std::vector<Bound>* pass_bound = nullptr) {
    Backend& be = *rt->be;
    const std::vector<Bound>& bound = pass_bound ? *pass_bound : p.bound;
    uint32_t groups = 0;
    for (const Bound& b : bound) groups = std::max(groups, b.group + 1);
    if (groups > kMaxBindGroups) { *what = "bind groups: a program uses groups 0 to 3"; return false; }
    std::vector<BindGroup> made(groups, BindGroup{});
    auto undo = [&] {
        for (BindGroup g : made)
            if (g) be.release(g);
    };
    const std::string label = "program " + p.id;
    for (uint32_t g = 0; g < groups; ++g) {
        BindGroupDesc gd;
        gd.program = program;
        gd.group = g;
        gd.label = label.c_str();
        for (const Bound& b : bound) {
            if (b.group != g) continue;
            if (gd.entry_count >= kMaxBindingsPerGroup) {
                undo();
                *what = "bind group: at most 8 bindings in a group";
                return false;
            }
            BindEntry& e = gd.entries[gd.entry_count++];
            e.binding = b.binding;
            const auto in = std::find_if(p.inputs.begin(), p.inputs.end(),
                                         [&](const auto& x) { return x.first == b.name; });
            if (in != p.inputs.end() && in->second == 0 && p.placeholder) {
                e.buffer = p.placeholder;   // an optional input left unbound: 16 zero bytes
                e.size = 16;
            } else if (in != p.inputs.end()) {
                const Import* im = import_of(rt, in->second);
                if (!im) {
                    undo();
                    *what = "bind group " + std::to_string(g) + ": the input " + b.name + " has no import";
                    return false;
                }
                e.buffer = im->buffer;
                e.offset = im->byte_offset;
                e.size = align4(im->byte_size);
            } else if (b.name == "caliper") {
                e.buffer = kArena;
            } else if (b.name == "params" && p.params_buffer) {
                e.buffer = p.params_buffer;
                e.size = params_bytes(p);
            } else if (p.derive && b.name == "shapes" && p.shapes) {
                e.buffer = p.shapes;
            } else if (p.derive) {
                // Before the one-pass names: `count` is a valid id of a derive resource.
                for (const ResourceSlot& r : p.resources) {
                    if (r.id == b.name) {
                        e.buffer = r.buffer;
#if defined(CALIPER_PRODUCER_VULKAN)
                        e.size = align4(r.bytes);
#endif
                    }
                    else if (r.counted && r.id + "_count" == b.name) e.buffer = r.counter;
                    else if (r.size && r.id + "_size" == b.name) e.buffer = r.size;
                }
            } else if (b.name == "count") {
                e.buffer = p.count;
            } else {
                for (const OutputArray& a : p.arrays)
                    if (a.name == b.name) {
                        e.buffer = a.buffer;
#if defined(CALIPER_PRODUCER_VULKAN)
                        e.size = align4(a.bytes);
#endif
                    }
            }
        }
        if (gd.entry_count == 0) continue;
        made[g] = be.create_bind_group(gd);
        if (!made[g]) {
            undo();
            *what = "bind group " + std::to_string(g);
            return false;
        }
    }
    *out = std::move(made);
    return true;
}


#if defined(CALIPER_PRODUCER_VULKAN)
Buffer make_cuda_output(caliper_producer* rt, uint64_t bytes, const char* label) {
    std::string why;
    auto owner = rt->storage->allocate(bytes, rt->device->host_alignment, &why);
    if (!owner) return {};
    const auto& allocation = owner->info();
    ExternalBuffer ext;
    ext.kind = ExternalKind::HostMemory;
    ext.handle = allocation.host_base;
    ext.size = allocation.allocation_bytes;
    ext.usage = kStorage;
    ext.allow_copy = false;
    ext.transient = false;
    ext.read_only = false;
    ext.label = label;
    ext.owner = owner;
    auto imported = rt->be->import_buffer(ext);
    if (!imported.buffer || imported.route != Route::InPlace || imported.bytes_copied != 0) {
        if (imported.buffer) rt->be->release(imported.buffer);
        return {};
    }
    std::memset(allocation.host_base, 0, size_t(bytes));
    rt->output_owners.emplace(imported.buffer.id, std::move(owner));
    return imported.buffer;
}

// A retained output keeps its pages through the caller's final CUDA read. A new run receives
// separate pages and preserves the previous buffer state before the shader updates it.
bool refresh_outputs(caliper_producer* rt, Prog& p, std::string* why) {
    auto next = p.arrays;
    std::vector<size_t> changed;
    auto discard = [&] {
        for (size_t i : changed) {
            rt->be->release(next[i].buffer);
            rt->output_owners.erase(next[i].buffer.id);
        }
    };
    for (size_t i = 0; i < next.size(); ++i) {
        auto it = rt->output_owners.find(next[i].buffer.id);
        if (it == rt->output_owners.end()) {
            *why = "The CUDA output allocation owner is missing.";
            discard();
            return false;
        }
        // The runtime and Vulkan buffer hold the two internal references.
        if (it->second.use_count() <= 2) continue;
        Buffer b = make_cuda_output(rt, std::max<uint64_t>(16, align4(next[i].bytes)), next[i].name.c_str());
        if (!b) {
            *why = "The runtime could not allocate a retained CUDA output.";
            discard();
            return false;
        }
        std::memcpy(rt->be->mapped(b), rt->be->mapped(next[i].buffer), size_t(next[i].bytes));
        next[i].buffer = b;
        changed.push_back(i);
    }
    if (changed.empty()) return true;
    std::swap(p.arrays, next);
    std::vector<BindGroup> groups;
    if (!make_groups(rt, p, p.program, &groups, why)) {
        std::swap(p.arrays, next);
        discard();
        return false;
    }
    for (BindGroup g : p.groups) if (g) rt->be->release(g);
    p.groups = std::move(groups);
    for (size_t i : changed) {
        rt->be->release(next[i].buffer);
        rt->output_owners.erase(next[i].buffer.id);
    }
    return true;
}
#endif

void free_prog(caliper_producer* rt, Prog& p) {
    if (!rt->be) return;
    for (BindGroup g : p.groups)
        if (g) rt->be->release(g);
    p.groups.clear();
    if (p.pipeline) rt->be->release(p.pipeline);
    if (p.program) rt->be->release(p.program);
    for (OutputArray& a : p.arrays) {
        if (a.buffer) rt->be->release(a.buffer);
#if defined(CALIPER_PRODUCER_VULKAN)
        rt->output_owners.erase(a.buffer.id);
#endif
    }
    p.arrays.clear();
    for (DerivePassSlot& d : p.passes) {
        for (BindGroup g : d.groups)
            if (g) rt->be->release(g);
        if (d.pipeline) rt->be->release(d.pipeline);
        if (d.program) rt->be->release(d.program);
    }
    p.passes.clear();
    for (ResourceSlot& r : p.resources) {
        if (r.buffer) rt->be->release(r.buffer);
        if (r.counter) rt->be->release(r.counter);
        if (r.size) rt->be->release(r.size);
    }
    p.resources.clear();
    if (p.shapes) rt->be->release(p.shapes);
    p.shapes = {};
    if (p.placeholder) rt->be->release(p.placeholder);
    p.placeholder = {};
    if (p.count) rt->be->release(p.count);
#if defined(CALIPER_PRODUCER_VULKAN)
    rt->output_owners.erase(p.count.id);
#endif
    if (p.params_buffer) rt->be->release(p.params_buffer);
    p.pipeline = {};
    p.program = {};
    p.count = {};
    p.params_buffer = {};
}

void stop(Prog& p, const char* code) {
    if (p.state == CALIPER_PRODUCER_STOPPED) return;
    p.state = CALIPER_PRODUCER_STOPPED;
    p.stop_code = code;
}

// A lost device: every program stops, and the imports are released.
void stop_all(caliper_producer* rt, const char* code) {
    rt->dead = code;
    for (Prog& p : rt->programs)
        if (p.live) stop(p, code);
    if (!rt->be) return;
    for (Import& im : rt->imports)
        if (im.live) {
            rt->be->release(im.buffer);
            im.live = false;
#if defined(CALIPER_PRODUCER_VULKAN)
            im.retained.reset();
#endif
        }
}

caliper_producer_status refuse_dead(caliper_producer* rt, caliper_producer_error* error) {
    return fail(error, CALIPER_PRODUCER_DEVICE_LOST, rt->dead,
                "The runtime stopped every program after a lost device; create it again.");
}

bool is_array_name(const char* n) {
    return n && (!std::strcmp(n, "positions") || !std::strcmp(n, "colors") || !std::strcmp(n, "values") ||
                 !std::strcmp(n, "radii"));
}

// 1. The declaration: counts, sizes and limits inside their maximums.
caliper_producer_status check_desc(const caliper_producer_program_desc* d, caliper_producer_error* error) {
    if (!d->id || !*d->id) return fail(error, CALIPER_PRODUCER_ARGUMENT, kOverLimits, "The program has no id.");
    if (!d->wgsl) return fail(error, CALIPER_PRODUCER_ARGUMENT, kCompileFailed, "The program has no WGSL source.");
    if (d->input_count > kInputs || (d->input_count && !d->inputs))
        return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits, "A program has at most 8 inputs.");
    for (size_t i = 0; i < d->input_count; ++i)
        if (!d->inputs[i].var || !*d->inputs[i].var)
            return fail(error, CALIPER_PRODUCER_ARGUMENT, kOverLimits, "An input has no WGSL variable.");
    if (d->wgsl_size > kSourceBytes)
        return fail(error, CALIPER_PRODUCER_REFUSED, kTooLarge,
                    "The source is " + std::to_string(d->wgsl_size) + " bytes, above the limit of 65536.");
    if (d->output_kind == CALIPER_PRODUCER_GEOMETRY) {
        if (d->part != CALIPER_PRODUCER_POINTS && d->part != CALIPER_PRODUCER_LINES)
            return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch, "A geometry output has the part points or lines.");
        if (d->max_count < 1 || d->max_count > kMaxCount)
            return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits, "output.max_count is between 1 and 1000000.");
        if (d->array_count == 0 || !d->arrays)
            return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch, "A geometry output needs the array positions.");
        bool positions = false;
        for (size_t i = 0; i < d->array_count; ++i) {
            if (!is_array_name(d->arrays[i]))
                return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch,
                            "A geometry array is positions, colors, values or radii.");
            if (!std::strcmp(d->arrays[i], "radii") && d->part != CALIPER_PRODUCER_POINTS)
                return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch, "The array radii is for points only.");
            for (size_t j = 0; j < i; ++j)
                if (!std::strcmp(d->arrays[i], d->arrays[j]))
                    return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch,
                                std::string("The array ") + d->arrays[i] + " is declared twice.");
            positions = positions || !std::strcmp(d->arrays[i], "positions");
        }
        if (!positions)
            return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch, "A geometry output needs the array positions.");
    } else if (d->output_kind == CALIPER_PRODUCER_PIXELS) {
        if (d->width < 1 || d->width > kPixelsSide || d->height < 1 || d->height > kPixelsSide)
            return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits, "A pixels output is 1 to 2048 pixels on each side.");
    } else if (d->output_kind == CALIPER_PRODUCER_TENSOR) {
        if (d->tensor_ndim < 1 || !d->tensor_shape)
            return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits, "A tensor output needs at least 1 axis.");
        uint64_t n = 1;
        for (uint32_t i = 0; i < d->tensor_ndim; ++i) {
            if (d->tensor_shape[i] < 1)
                return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits, "Each axis of a tensor output is at least 1.");
            const uint64_t axis = uint64_t(d->tensor_shape[i]);
            if (axis > UINT32_MAX / n)
                return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits,
                            "A tensor output exceeds the 32-bit element index range.");
            n *= axis;
        }
    } else {
        return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch, "The output is of kind geometry, pixels or tensor.");
    }
    if (d->param_count > kParamsMax || (d->param_count && !d->params))
        return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits, "A program has at most 16 params.");
    for (size_t i = 0; i < d->param_count; ++i)
        if (!d->params[i].name || !*d->params[i].name || !std::isfinite(d->params[i].value))
            return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits, "Each param has a name and a finite value.");
    if (!(d->time_limit_ms >= 0) || d->time_limit_ms > kTimeMsMax)
        return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits,
                    "limits.time_ms is above 0 and at most 50, or 0 when the program states none.");
    if (d->memory_limit_bytes == 0 || d->memory_limit_bytes > kMemoryMax)
        return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits, "limits.memory_mb is between 1 and 512.");
    for (uint32_t w : d->workgroups)
        if (w > kWorkgroupsPerDimension)
            return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits, "Each workgroup count is at most 65535.");
    return CALIPER_PRODUCER_OK;
}

#if defined(CALIPER_PRODUCER_HAVE_SANDBOX)
namespace sb = caliper_builder::programs;
namespace sp = caliper_builder::blueprint;

sp::Program to_blueprint(const caliper_producer_program_desc* d, const std::vector<Import>& imports) {
    sp::Program p;
    p.id = d->id;
    p.wgsl.assign(d->wgsl, d->wgsl_size);
    if (d->entry) p.entry = std::string(d->entry);
    for (size_t i = 0; i < d->input_count; ++i) {
        const uint32_t h = d->inputs[i].tensor;
        const bool known = h > 0 && h <= imports.size() && imports[h - 1].live;
        p.inputs.push_back({d->inputs[i].var, std::string("live:") + (known ? imports[h - 1].name : d->inputs[i].var)});
    }
    if (d->output_kind == CALIPER_PRODUCER_PIXELS) {
        p.output.kind = sp::OutputKind::pixels;
        p.output.width = d->width;
        p.output.height = d->height;
    } else if (d->output_kind == CALIPER_PRODUCER_TENSOR) {
        p.output.kind = sp::OutputKind::tensor;
        if (d->tensor_shape)
            for (uint32_t i = 0; i < d->tensor_ndim; ++i) p.output.shape.push_back(d->tensor_shape[i]);
    } else {
        p.output.kind = sp::OutputKind::geometry;
        p.output.part = d->part == CALIPER_PRODUCER_LINES ? sp::GeometryPart::lines : sp::GeometryPart::points;
        p.output.max_count = d->max_count;
        for (size_t i = 0; i < d->array_count; ++i)
            if (auto a = sp::geometry_array_from_name(d->arrays[i])) p.output.arrays.push_back(*a);
        p.output.panel = "script";   // the sandbox's declaration check wants a panel; a pixels output has none
    }
    for (size_t i = 0; i < d->param_count; ++i) p.params[d->params[i].name] = d->params[i].value;
    if (d->time_limit_ms > 0) p.limits.time_ms = d->time_limit_ms;   // 0: the program states none
    p.limits.memory_mb = uint32_t(std::max<uint64_t>(1, d->memory_limit_bytes >> 20));
    if (d->workgroups[0] || d->workgroups[1] || d->workgroups[2])
        p.workgroups = std::array<uint32_t, 3>{d->workgroups[0], d->workgroups[1], d->workgroups[2]};
    return p;
}

// The sandbox's verdict. A check whose body this build does not have yet answers
// command.not_implemented; the runtime's own binder and the layer's read_only flag then
// hold the rule, thus that answer passes here.
bool sandbox_refused(const sb::Verdict& v, caliper_producer_error* error, caliper_producer_status* out) {
    if (v.ok() || v.code == caliper_codes::kCommandNotImplemented) return false;
    *out = fail(error, CALIPER_PRODUCER_REFUSED, static_code(v.code), v.message, v.line, v.column);
    return true;
}
#endif

#if defined(CALIPER_PRODUCER_HAVE_WGSL)
using ModuleOwner = std::unique_ptr<caliper_wgsl_module, void (*)(caliper_wgsl_module*)>;

// 4 and 5: the module, compiled with every buffer index and texel load checked (caliper/wgsl.h,
// BOUNDS CHECKS): Metal has no robust buffer access, and a store past an output would land in
// other memory of the process, such as a training tensor. Then the compute entry point: the one
// named `want`, or the only one.
caliper_producer_status open_module(const std::string& wgsl, const char* want, ModuleOwner* out, std::string* entry,
                                    uint32_t wg[3], caliper_producer_error* error, size_t max_bytes = kSourceBytes,
                                    const char* keep = nullptr) {
    if (caliper_wgsl_abi_version() != CALIPER_WGSL_ABI_VERSION)
        return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kCompilerUnavailable,
                    "The WGSL compiler library has another interface version than this runtime.");
    caliper_wgsl_options opt;
    caliper_wgsl_options_init(&opt);
    opt.max_source_bytes = max_bytes;
    opt.bounds_checks = CALIPER_WGSL_BOUNDS_CHECKED;
    opt.entry_point = keep;   // NULL, or the one entry point that the module keeps
    caliper_wgsl_module* mod = nullptr;
    caliper_wgsl_error we{};
    if (caliper_wgsl_module_create(wgsl.data(), wgsl.size(), &opt, &mod, &we) != CALIPER_WGSL_OK) {
        const std::string msg = we.message ? we.message : "The compiler refused the source.";
        const uint32_t line = we.line, column = we.column;
        caliper_wgsl_error_free(&we);
        return fail(error, CALIPER_PRODUCER_REFUSED, kCompileFailed, msg, line, column);
    }
    out->reset(mod);
    if (want && !*want) return CALIPER_PRODUCER_OK;   // "": the caller picks the entry points itself
    size_t computes = 0;
    for (size_t i = 0, n = caliper_wgsl_module_entry_point_count(mod); i < n; ++i) {
        caliper_wgsl_entry_point ep{};
        if (caliper_wgsl_module_entry_point(mod, i, &ep) != CALIPER_WGSL_OK || ep.stage != CALIPER_WGSL_STAGE_COMPUTE)
            continue;
        ++computes;
        if ((want && !std::strcmp(want, ep.name)) || (!want && computes == 1)) {
            *entry = ep.name;
            std::memcpy(wg, ep.workgroup_size, 3 * sizeof(uint32_t));
        }
    }
    if (entry->empty() || (!want && computes != 1))
        return fail(error, CALIPER_PRODUCER_REFUSED, kNoEntry,
                    want ? std::string("The source has no compute entry point named ") + want + "."
                         : std::string("The source needs exactly one compute entry point, or `entry`."));
    return CALIPER_PRODUCER_OK;
}

struct NativeShader {
    std::string msl;
    std::vector<uint32_t> spirv;
    void apply(ProgramDesc& desc) const {
#if defined(CALIPER_PRODUCER_VULKAN)
        desc.spirv = spirv.data();
        desc.spirv_bytes = uint32_t(spirv.size() * sizeof(uint32_t));
#else
        desc.msl = msl.c_str();
#endif
    }
};

caliper_producer_status shader_of(caliper_wgsl_module* mod, const std::string& entry, NativeShader* out,
                                  caliper_producer_error* error) {
    caliper_wgsl_buffer code{};
    caliper_wgsl_error we{};
#if defined(CALIPER_PRODUCER_VULKAN)
    const auto status = caliper_wgsl_translate_spirv(mod, entry.c_str(), CALIPER_WGSL_STAGE_COMPUTE, &code, &we);
#else
    const auto status = caliper_wgsl_translate_msl(mod, entry.c_str(), CALIPER_WGSL_STAGE_COMPUTE, &code, &we);
#endif
    if (status != CALIPER_WGSL_OK) {
#if defined(CALIPER_PRODUCER_VULKAN)
        const std::string msg = we.message ? we.message : "The SPIR-V writer refused the program.";
#else
        const std::string msg = we.message ? we.message : "The MSL writer refused the program.";
#endif
        const uint32_t line = we.line, column = we.column;
        caliper_wgsl_error_free(&we);
        return fail(error, CALIPER_PRODUCER_REFUSED, kCompileFailed, msg, line, column);
    }
#if defined(CALIPER_PRODUCER_VULKAN)
    if (!code.data || code.size == 0 || code.size > UINT32_MAX || code.size % sizeof(uint32_t)) {
        caliper_wgsl_buffer_free(&code);
        return fail(error, CALIPER_PRODUCER_REFUSED, kCompileFailed, "The shader writer returned invalid SPIR-V bytes.");
    }
    out->spirv.resize(code.size / sizeof(uint32_t));
    std::memcpy(out->spirv.data(), code.data, code.size);
#else
    out->msl.assign(reinterpret_cast<const char*>(code.data), code.size);
#endif
    caliper_wgsl_buffer_free(&code);
    return CALIPER_PRODUCER_OK;
}

#endif

// ---- the derive half of a piece (caliper_producer_derive.h)

// The bytes and the alignment of a field type of a layout, by the storage rules of WGSL; 0 for
// a type that a layout cannot hold.
uint32_t field_size(const char* t) {
    if (!t) return 0;
    const std::string s(t);
    if (s == "f32" || s == "i32" || s == "u32") return 4;
    if (s == "vec2<f32>" || s == "vec2<u32>") return 8;
    if (s == "vec4<f32>" || s == "vec4<u32>") return 16;
    return 0;
}

// The stride of one element of a resource: the struct's size rounded up to its alignment. The
// alignment of each field type equals its size, because vec3 is not a field type.
// The narrow elements of a buffer in one 32-bit word: 4 for u8, 2 for u16, else 1.
uint32_t narrow_per_word(const caliper_producer_resource_desc& r) {
    if (r.kind != CALIPER_PRODUCER_RESOURCE_BUFFER || !r.element || r.field_count) return 1;
    return !std::strcmp(r.element, "u8") ? 4 : !std::strcmp(r.element, "u16") ? 2 : 1;
}

// A texture's format: rgba8unorm, r8unorm or r32uint; nullptr for another text.
const char* texture_format(const caliper_producer_resource_desc& r) {
    if (!r.format || !std::strcmp(r.format, "rgba8unorm")) return "rgba8unorm";
    if (!std::strcmp(r.format, "r8unorm")) return "r8unorm";
    if (!std::strcmp(r.format, "r32uint")) return "r32uint";
    return nullptr;
}

// The most texels of a version of a texture: `texels`, else width * height (at most 2^26).
uint64_t texture_texels(const caliper_producer_resource_desc& r) {
    return r.texels ? r.texels : uint64_t(r.width) * r.height;
}

// The 32-bit words of `texels` texels: four r8unorm texels a word.
uint64_t texel_words(bool r8, uint64_t texels) { return r8 ? (texels + 3) / 4 : texels; }

bool element_stride(const caliper_producer_resource_desc& r, uint32_t* stride, std::string* why) {
    if (r.kind == CALIPER_PRODUCER_RESOURCE_TEXTURE || narrow_per_word(r) > 1) {
        *stride = 4;   // one word: a texel, four r8unorm texels, or four u8 or two u16 elements
        return true;
    }
    if (r.element && r.field_count == 0) {
        *stride = field_size(r.element);
        if (!*stride) *why = std::string("the element type ") + r.element + " is not a field type";
        return *stride != 0;
    }
    if (r.element || r.field_count == 0 || r.field_count > kFields || !r.fields || !r.struct_name) {
        *why = "a buffer needs `element`, or a struct with 1 to 16 fields";
        return false;
    }
    uint32_t offset = 0, align = 4;
    for (size_t i = 0; i < r.field_count; ++i) {
        const char* f = r.fields[i];
        const char* colon = f ? std::strchr(f, ':') : nullptr;
        if (!colon) {
            *why = "a field is not written `name: type`";
            return false;
        }
        const char* type = colon + 1;
        while (*type == ' ') ++type;
        const uint32_t n = field_size(type);
        if (!n) {
            *why = std::string("the field `") + f + "` has a type that a layout cannot hold";
            return false;
        }
        offset = (offset + n - 1) / n * n + n;
        align = std::max(align, n);
    }
    *stride = (offset + align - 1) / align * align;
    if (*stride > kStrideMax) {
        *why = "one element takes " + std::to_string(*stride) + " bytes, above 256";
        return false;
    }
    return true;
}

// The bytes of a resource: count x stride, or width x height x 4. Every factor is bounded
// before, thus the product stays far below 2^64.
// The bytes of a resource: its largest texture version, the words of its narrow elements, or count
// elements of `stride` bytes. Each value is bounded before: no product wraps.
uint64_t resource_bytes(const caliper_producer_resource_desc& r, uint32_t stride) {
    if (r.kind == CALIPER_PRODUCER_RESOURCE_TEXTURE) {
        const char* f = texture_format(r);
        return texel_words(f && !std::strcmp(f, "r8unorm"), texture_texels(r)) * 4;
    }
    const uint32_t per = narrow_per_word(r);
    return per > 1 ? (uint64_t(r.count) + per - 1) / per * 4 : uint64_t(r.count) * stride;
}

// The declaration of a derive program: its counts, sizes and limits, before anything else runs.
caliper_producer_status check_derive_desc(const caliper_producer_derive_desc* d, caliper_producer_error* error) {
    auto refuse = [&](const char* code, const std::string& why) {
        return fail(error, CALIPER_PRODUCER_REFUSED, code, why);
    };
    if (!d->id || !*d->id || std::strlen(d->id) > 55)
        return refuse(kBadManifest, "A derive program needs an id of 1 to 55 bytes.");
    if (!d->wgsl || d->wgsl_size == 0)
        return refuse(kBadManifest, "A derive program needs its derive.wgsl.");
    if (d->wgsl_size > kSourceBytes)
        return refuse(kTooLarge, "derive.wgsl holds " + std::to_string(d->wgsl_size) + " bytes, above 65536.");
    if (d->common_size > kCommonBytes || (d->common_size && !d->common))
        return refuse(kTooLarge, "The lib modules and common.wgsl hold more than 589824 bytes.");
    if (d->input_count > kInputs || (d->input_count && !d->inputs))
        return refuse(kBadManifest, "A piece has at most 8 inputs.");
    if (d->resource_count > kResources || (d->resource_count && !d->resources))
        return refuse(kBadResource, "A piece has at most 8 resources.");
    if (d->pass_count == 0 || d->pass_count > kDerivePasses || !d->passes)
        return refuse(kBadPass, "A derive half has 1 to 8 passes.");
    if (d->param_count > kParamsMax || (d->param_count && (!d->params || !d->param_types)))
        return refuse(kBadManifest, "A piece has at most 16 params, each with its type.");
    if (!(d->time_limit_ms >= 0) || d->time_limit_ms > kTimeMsMax)
        return refuse(kOverLimits, "derive.time_ms must be above 0 and at most 50, or 0 when the piece states none.");
    if (d->memory_limit_bytes == 0 || d->memory_limit_bytes > kMemoryMax)
        return refuse(kOverLimits, "derive.memory_mb must be from 1 to 512.");
    for (size_t i = 0; i < d->input_count; ++i) {
        if (!d->inputs[i].var) return refuse(kBadManifest, "An input has no name.");
        const char* t = d->input_types ? d->input_types[i] : "f32";
        const bool unbound = d->input_unbound && d->input_unbound[i];
        if (unbound && d->inputs[i].tensor)
            return refuse(kBadBinding, std::string("The input ") + d->inputs[i].var + " is unbound and has a tensor.");
#if defined(CALIPER_PRODUCER_HAVE_SANDBOX)
        const bool known = t && !sp::tensor_dtypes(t).empty();
#else
        const bool known = t && (!std::strcmp(t, "f32") || !std::strcmp(t, "i32") || !std::strcmp(t, "u32"));
#endif
        if ((d->inputs[i].tensor || unbound) && !known)
            return refuse(kBadManifest, std::string("The tensor input ") + d->inputs[i].var +
                                            " needs f32, i32, u32, u8 or u16, or several of them joined by |.");
    }
    for (size_t i = 0; i < d->param_count; ++i) {
        const char* t = d->param_types[i];
        if (!d->params[i].name || !t || (std::strcmp(t, "f32") && std::strcmp(t, "i32") && std::strcmp(t, "u32")))
            return refuse(kBadManifest, "A param needs a name and the type f32, i32 or u32.");
        if (!std::isfinite(d->params[i].value))
            return refuse(kOverLimits, std::string("The param ") + d->params[i].name + " is not finite.");
    }
    for (size_t i = 0; i < d->resource_count; ++i) {
        const caliper_producer_resource_desc& r = d->resources[i];
        const std::string id = r.id ? r.id : "";
        if (id.empty()) return refuse(kBadResource, "A resource has no id.");
        if (r.kind == CALIPER_PRODUCER_RESOURCE_BUFFER) {
            // kResourceCountMax words: four u8 or two u16 elements to a word.
            const uint64_t most = uint64_t(kResourceCountMax) * narrow_per_word(r);
            if (r.count == 0 || r.count > most)
                return refuse(kBadResource, "The buffer " + id + " has a count outside 1 to " + std::to_string(most) + ".");
            if (r.format || r.texels) return refuse(kBadResource, "The buffer " + id + " has no format or texels.");
        } else if (r.kind == CALIPER_PRODUCER_RESOURCE_TEXTURE) {
            if (r.width == 0 || r.height == 0 || r.width > kTextureSideMax || r.height > kTextureSideMax || r.counted)
                return refuse(kBadResource, "The texture " + id + " needs each side from 1 to 8,192 and no counter.");
            if (!texture_format(r))
                return refuse(kBadResource, "The texture " + id + " has a format other than rgba8unorm, r8unorm or r32uint.");
            if (r.texels > uint64_t(r.width) * r.height)
                return refuse(kBadResource, "The texture " + id + " has more texels than its width times its height.");
        } else {
            return refuse(kBadResource, "The resource " + id + " is neither a buffer nor a texture.");
        }
        uint32_t stride = 0;
        std::string why;
        if (!element_stride(r, &stride, &why)) return refuse(kBadLayout, "The resource " + id + ": " + why + ".");
        const uint64_t limit = !r.publish ? kResourceBytesMax :
            r.kind == CALIPER_PRODUCER_RESOURCE_TEXTURE ? kPublishedTextureBytesMax : kPublishedResourceBytesMax;
        if (resource_bytes(r, stride) > limit)
            return refuse(kBadResource, "The resource " + id + " takes " + std::to_string(resource_bytes(r, stride)) +
                                            " bytes, above " + std::to_string(limit) + ".");
        for (size_t j = 0; j < i; ++j)
            if (d->resources[j].id && id == d->resources[j].id)
                return refuse(kBadResource, "The resource id " + id + " repeats.");
    }
    for (size_t i = 0; i < d->pass_count; ++i) {
        const caliper_producer_derive_pass& ps = d->passes[i];
        const std::string where = "derive.passes[" + std::to_string(i) + "]";
        if (!ps.entry || !*ps.entry || !std::strcmp(ps.entry, "main"))
            return refuse(kBadPass, where + " needs an entry point that is not named main.");
        for (uint32_t w : ps.workgroups)
            if (w > kWorkgroupsPerDimension)
                return refuse(kOverLimits, where + " has a workgroup count above 65535.");
        if (ps.write_count > kResources || (ps.write_count && !ps.writes))
            return refuse(kBadPass, where + " writes more than 8 resources.");
        for (size_t k = 0; k < ps.write_count; ++k) {
            bool known = false;
            for (size_t j = 0; j < d->resource_count; ++j)
                known = known || (ps.writes[k] && d->resources[j].id && !std::strcmp(ps.writes[k], d->resources[j].id));
            if (!known)
                return refuse(kUnknownResource, where + " writes " + (ps.writes[k] ? ps.writes[k] : "(null)") +
                                                    ", which is no resource of the piece.");
        }
    }
    // Only the form of the hash: the derive half arrives with its imports resolved and without
    // the manifest, thus the runtime cannot compute it. The app computes the hash
    // from the author's files and sends a program only when it equals the pin
    // (design/programmable-graphics.md, Sandbox), the script takes PROGRAM only from a peer that
    // may control it, and what runs here is checked and translated with bounds checks either way.
    if (d->piece_hash) {
        const std::string h = d->piece_hash;
        const bool hex = h.size() == 71 && h.rfind("sha256:", 0) == 0 &&
                         h.find_first_not_of("0123456789abcdef", 7) == std::string::npos;
        if (!hex) return refuse(caliper_codes::kPieceHashMismatch, "The piece hash is not sha256: and 64 lowercase hex digits.");
    }
    return CALIPER_PRODUCER_OK;
}

// The uniform `shapes`: for each tensor input in order, the last four axes of its import's
// shape, padded with 1 at the front (design/programmable-graphics.md, Generated Header).
void write_shapes(caliper_producer* rt, const Prog& p) {
    if (!p.shapes) return;
    auto* m = static_cast<uint32_t*>(rt->be->mapped(p.shapes));
    if (!m) return;
    size_t slot = 0;
    std::vector<uint32_t> lens;   // the element count of each typed input, in order, after the shapes
    for (const auto& in : p.inputs) {
        const bool unbound = std::find(p.unbound.begin(), p.unbound.end(), in.first) != p.unbound.end();
        if (in.second == 0 && !unbound) continue;   // the place of a buffer input, which the derive half does not bind
        uint32_t v[4] = {1, 1, 1, 1};
        if (unbound) v[0] = v[1] = v[2] = v[3] = 0;   // the declared default of an unbound optional input
        if (const Import* im = import_of(rt, in.second)) {
            const uint32_t n = std::min<uint32_t>(im->ndim, 4);
            for (uint32_t k = 0; k < n; ++k) {
                const int64_t axis = im->shape[im->ndim - n + k];
                v[4 - n + k] = uint32_t(std::clamp<int64_t>(axis, 0, int64_t(UINT32_MAX)));
            }
        }
        std::memcpy(m + slot * 4, v, sizeof v);
        ++slot;
        if (std::find(p.typed.begin(), p.typed.end(), in.first) != p.typed.end()) {
            uint64_t n = 0;   // the elements of the bytes, 0 for an unbound input: the accessor reads zero
            if (const Import* im = import_of(rt, in.second)) {
                const uint32_t bytes = dtype_bytes(im->dtype);
                n = bytes ? im->byte_size / bytes : 0;
            }
            lens.push_back(uint32_t(std::min<uint64_t>(n, UINT32_MAX)));
        }
    }
    if (!lens.empty()) std::memcpy(m + slot * 4, lens.data(), lens.size() * 4);
}

// A rebind of a derive program: the groups of every pass with the new import, made before the
// old ones go, so that a refusal leaves the program as it was.
caliper_producer_status rebind_derive(caliper_producer* rt, Prog* p, uint32_t old_tensor, uint32_t tensor,
                                      caliper_producer_error* error) {
    CALIPER_PRODUCER_POOL {
        auto inputs = p->inputs;
        for (auto& in : inputs)
            if (in.second == old_tensor) in.second = tensor;
        std::swap(p->inputs, inputs);
        std::vector<std::vector<BindGroup>> made;
        for (const DerivePassSlot& d : p->passes) {
            std::vector<BindGroup> groups;
            std::string what;
            if (!make_groups(rt, *p, d.program, &groups, &what, &d.bound)) {
                std::swap(p->inputs, inputs);
                for (auto& g : made)
                    for (BindGroup b : g)
                        if (b) rt->be->release(b);
                const std::string why = rt->be->last_error();
                return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused,
                            "The graphics layer refused the " + what + (why.empty() ? std::string(".") : ": " + why));
            }
            made.push_back(std::move(groups));
        }
        for (size_t i = 0; i < p->passes.size(); ++i) {
            for (BindGroup b : p->passes[i].groups)
                if (b) rt->be->release(b);
            p->passes[i].groups = std::move(made[i]);
        }
        std::vector<uint32_t> tensors;
        for (const auto& in : p->inputs)
            if (in.second && std::find(tensors.begin(), tensors.end(), in.second) == tensors.end())
                tensors.push_back(in.second);
        p->tensors = std::move(tensors);
        write_shapes(rt, *p);
    }
    return CALIPER_PRODUCER_OK;
}

#if defined(CALIPER_PRODUCER_HAVE_SANDBOX)
// The piece that the composer reads, from the declaration: the inputs (an entry with tensor 0
// holds the place of a buffer input), the params, the resources and the passes.
sp::Piece piece_of(const caliper_producer_derive_desc* d) {
    sp::Piece pc;
    pc.name = d->id;
    for (size_t i = 0; i < d->input_count; ++i) {
        sp::PieceInput in;
        in.name = d->inputs[i].var;
        if (d->inputs[i].tensor || (d->input_unbound && d->input_unbound[i])) {
            in.kind = sp::InputKind::tensor;
            in.dtype = d->input_types ? d->input_types[i] : "f32";
        } else {
            in.kind = sp::InputKind::buffer;
        }
        pc.inputs.push_back(std::move(in));
    }
    for (size_t i = 0; i < d->param_count; ++i) {
        sp::PieceParam prm;
        prm.name = d->params[i].name;
        const std::string t = d->param_types[i];
        prm.type = t == "i32" ? sp::ParamType::i32 : t == "u32" ? sp::ParamType::u32 : sp::ParamType::f32;
        pc.params.push_back(std::move(prm));
    }
    for (size_t i = 0; i < d->resource_count; ++i) {
        const caliper_producer_resource_desc& r = d->resources[i];
        sp::Resource res;
        res.id = r.id;
        res.kind = r.kind == CALIPER_PRODUCER_RESOURCE_TEXTURE ? sp::ResourceKind::texture : sp::ResourceKind::buffer;
        if (r.element && r.field_count == 0) res.layout.element = std::string(r.element);
        if (r.struct_name) res.layout.type_name = std::string(r.struct_name);
        for (size_t k = 0; k < r.field_count; ++k) {
            const std::string f = r.fields[k];
            const size_t colon = f.find(':');
            std::string name = f.substr(0, colon), type = f.substr(colon + 1);
            while (!name.empty() && name.back() == ' ') name.pop_back();
            while (!type.empty() && type.front() == ' ') type.erase(type.begin());
            res.layout.fields.push_back({name, type});
        }
        res.count = r.count;
        res.width = r.width;
        res.height = r.height;
        if (r.kind == CALIPER_PRODUCER_RESOURCE_TEXTURE && r.format) res.format = std::string(r.format);
        if (r.kind == CALIPER_PRODUCER_RESOURCE_TEXTURE && r.texels) res.texels = r.texels;
        res.counted = r.counted != 0;
        res.publish = r.publish != 0;
        res.clear = r.clear != 0;
        pc.resources.push_back(std::move(res));
    }
    sp::Derive dv;
    for (size_t i = 0; i < d->pass_count; ++i) {
        sp::DerivePass ps;
        ps.entry = d->passes[i].entry;
        for (int k = 0; k < 3; ++k) ps.workgroups[k] = std::max(1u, d->passes[i].workgroups[k]);
        for (size_t k = 0; k < d->passes[i].write_count; ++k) ps.writes.push_back(d->passes[i].writes[k]);
        dv.passes.push_back(std::move(ps));
    }
    if (d->time_limit_ms > 0) dv.time_ms = d->time_limit_ms;   // 0: the piece states none
    pc.derive = std::move(dv);
    return pc;
}
#endif

}  // namespace

extern "C" {

uint32_t caliper_producer_abi_version(void) { return CALIPER_PRODUCER_ABI_VERSION; }

caliper_producer_status caliper_producer_create(void* device, caliper_producer** out, caliper_producer_error* error) {
    if (!out) return fail(error, CALIPER_PRODUCER_ARGUMENT, kUnavailable, "The out pointer is NULL.");
    *out = nullptr;
#if defined(CALIPER_PRODUCER_VULKAN)
    if (device) return fail(error, CALIPER_PRODUCER_ARGUMENT, kUnavailable, "Use the private CUDA device interface for the Vulkan producer.");
    auto rt = std::make_unique<caliper_producer>();
    rt->created_ms = now_ms();
    *out = rt.release();
#else
    CALIPER_PRODUCER_POOL {
        auto rt = std::make_unique<caliper_producer>();
        rt->created_ms = now_ms();
        if (device) {
            id<MTLDevice> d = (__bridge id<MTLDevice>)device;
            if (![(id)d conformsToProtocol:@protocol(MTLDevice)])
                return fail(error, CALIPER_PRODUCER_ARGUMENT, kUnavailable, "The device is not an MTLDevice.");
            if (!open_device(rt.get(), d))
                return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kUnavailable,
                            "The graphics layer could not open a Metal backend on the device.");
        }
        *out = rt.release();
    }
#endif
    return CALIPER_PRODUCER_OK;
}

caliper_producer_status caliper_producer_import(caliper_producer* rt, const caliper_producer_tensor* t,
                                                uint32_t* handle, caliper_producer_error* error) {
    if (!rt || !t || !handle) return fail(error, CALIPER_PRODUCER_ARGUMENT, kImportRefused, "A pointer is NULL.");
    *handle = 0;
    if (rt->dead) return refuse_dead(rt, error);
    const std::string name = t->name ? t->name : "";
#if defined(CALIPER_PRODUCER_VULKAN)
    return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused, "Use the private CUDA tensor interface for the Vulkan producer.");
#else
    CALIPER_PRODUCER_POOL {
        id obj = (__bridge id)t->buffer;
        if (obj == nil || ![obj conformsToProtocol:@protocol(MTLBuffer)])
            return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                        "The tensor " + name + " is not held by an MTLBuffer, thus it cannot be imported in place.");
        id<MTLBuffer> b = (id<MTLBuffer>)obj;
        if (!open_device(rt, b.device))
            return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kUnavailable,
                        "The graphics layer could not open a Metal backend on the tensor's device.");
        if (b.device.registryID != rt->device.registryID)
            return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                        "The tensor " + name + " is on another device than the runtime.");
        if (t->ndim > CALIPER_PRODUCER_MAX_DIMS || t->dtype > CALIPER_PRODUCER_U16 || t->byte_size == 0)
            return fail(error, CALIPER_PRODUCER_ARGUMENT, kImportRefused,
                        "The tensor " + name + " has no bytes, too many dimensions or an unknown type.");
        const uint64_t end = t->byte_offset + t->byte_size;
        if (end < t->byte_offset || end > (uint64_t)b.length)
            return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                        "The buffer of the tensor " + name + " is shorter than the tensor.");
        // A derive half binds a tensor of u8 or u16 elements in whole words: its bytes rounded up to a
        // word must lie in its buffer, as they do in a framework's storage, whose sizes are rounded.
        if (align4(end) > (uint64_t)b.length)
            return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                        "The tensor " + name + " ends inside the last word of its buffer, thus it cannot be bound "
                        "in whole words.");
        const uint32_t align = rt->be->caps().limits.min_storage_buffer_offset_alignment;
        if (align && t->byte_offset % align)
            return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                        "The tensor " + name + " starts at byte " + std::to_string(t->byte_offset) +
                            " of its storage, which is not a multiple of " + std::to_string(align) + ".");
        ExternalBuffer ext;
        ext.kind = ExternalKind::MetalBuffer;
        ext.handle = t->buffer;
        ext.size = std::min<uint64_t>(align4(end), (uint64_t)b.length & ~uint64_t(3));
        ext.usage = kStorage;
        ext.allow_copy = false;   // in place, or refused: never a copy of a training tensor
        ext.read_only = true;     // the layer refuses it in a read_write binding
        ext.label = "training tensor";
        ImportResult r = rt->be->import_buffer(ext);
        if (!r.buffer || r.route != Route::InPlace || r.bytes_copied != 0) {
            if (r.buffer) rt->be->release(r.buffer);
            return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                        "The layer refused the import of " + name + ": " + r.reason);
        }
        Import im;
        im.live = true;
        im.name = name;
        im.buffer = r.buffer;
        im.byte_offset = t->byte_offset;
        im.byte_size = t->byte_size;
        im.dtype = t->dtype;
        im.ndim = t->ndim;
        for (uint32_t i = 0; i < t->ndim; ++i) im.shape[i] = t->shape[i];
        rt->imports.push_back(std::move(im));
        *handle = uint32_t(rt->imports.size());
    }
#endif
    return CALIPER_PRODUCER_OK;
}

void caliper_producer_release(caliper_producer* rt, uint32_t tensor) {
    if (!rt) return;
    Import* im = import_of(rt, tensor);
    if (!im) return;
    for (Prog& p : rt->programs)
        if (p.live && std::find(p.tensors.begin(), p.tensors.end(), tensor) != p.tensors.end())
            stop(p, kImportRefused);
    if (rt->be) rt->be->release(im->buffer);
    im->live = false;
    im->buffer = {};
#if defined(CALIPER_PRODUCER_VULKAN)
    im->retained.reset();
#endif
}

caliper_producer_status caliper_producer_compile(caliper_producer* rt, const caliper_producer_program_desc* d,
                                                 uint32_t* handle, caliper_producer_error* error) {
    if (!rt || !d || !handle) return fail(error, CALIPER_PRODUCER_ARGUMENT, kCompileFailed, "A pointer is NULL.");
    *handle = 0;
    if (rt->dead) return refuse_dead(rt, error);
#if defined(CALIPER_PRODUCER_VULKAN)
    if (rt->blocked)
        return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused, "The runtime awaits confirmed Vulkan completion.");
#endif
    // 1. The declaration.
    if (caliper_producer_status s = check_desc(d, error)) return s;
    const std::string wgsl(d->wgsl, d->wgsl_size);
#if defined(CALIPER_PRODUCER_HAVE_SANDBOX)
    const sp::Program blueprint = to_blueprint(d, rt->imports);
    caliper_producer_status refused = CALIPER_PRODUCER_OK;
    if (sandbox_refused(sb::check_declaration(blueprint), error, &refused)) return refused;
    // 3. The source: its size and no directive.
    if (sandbox_refused(sb::check_source(wgsl, kSourceBytes), error, &refused)) return refused;
#endif
    // The fields of struct Params, from the source (sandbox.h); the binder
    // below gives the uniform `params` these bytes.
    std::vector<ParamSlot> param_slots;
#if defined(CALIPER_PRODUCER_HAVE_SANDBOX)
    {
        std::vector<sb::ParamField> fields;
        sb::Verdict why;
        sb::params_fields(wgsl, &fields, &why);
        for (const sb::ParamField& f : fields) {
            ParamSlot slot{f.name, uint32_t(f.type), 0.0};
            for (size_t i = 0; i < d->param_count; ++i)
                if (f.name == d->params[i].name) slot.value = d->params[i].value;
            param_slots.push_back(std::move(slot));
        }
    }
#else
    if (d->param_count)
        return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kParamsMismatch,
                    "This build of the runtime has no sandbox, which reads the struct Params, so params cannot run.");
#endif
#if !defined(CALIPER_PRODUCER_HAVE_WGSL)
    return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kCompilerUnavailable,
                "This build of the runtime has no WGSL compiler, so a program cannot run.");
#else
    CALIPER_PRODUCER_POOL {
        // 4. The compile, with bounds checks, and 5. the entry point.
        ModuleOwner owner(nullptr, &caliper_wgsl_module_destroy);
        std::string entry;
        uint32_t wg[3] = {1, 1, 1};
        if (caliper_producer_status s = open_module(wgsl, d->entry, &owner, &entry, wg, error)) return s;
        caliper_wgsl_module* mod = owner.get();
        if (uint64_t(wg[0]) * wg[1] * wg[2] > kWorkgroupInvocations)
            return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits,
                        "The entry point's workgroup has more than 256 invocations.");

        // 6. The bindings: the sandbox's check, then the runtime's own binder.
        std::vector<Bound> bound;
        for (size_t i = 0, n = caliper_wgsl_module_binding_count(mod); i < n; ++i) {
            caliper_wgsl_binding wb{};
            if (caliper_wgsl_module_binding(mod, i, &wb) != CALIPER_WGSL_OK) continue;
            Bound b;
            b.group = wb.group;
            b.binding = wb.binding;
            b.msl_index = wb.metal_index;
            b.kind = wb.kind == CALIPER_WGSL_BINDING_STORAGE_BUFFER   ? Kind::Storage
                     : wb.kind == CALIPER_WGSL_BINDING_UNIFORM_BUFFER ? Kind::Uniform
                                                                      : Kind::Other;
            b.read = wb.access & CALIPER_WGSL_ACCESS_READ;
            b.write = wb.access & CALIPER_WGSL_ACCESS_WRITE;
            b.size = wb.size;
            b.name = wb.name ? wb.name : "";
            bound.push_back(std::move(b));
        }
#if defined(CALIPER_PRODUCER_HAVE_SANDBOX)
        {
            sb::Reflection refl;
            for (size_t i = 0, n = caliper_wgsl_module_binding_count(mod); i < n; ++i) {
                caliper_wgsl_binding wb{};
                if (caliper_wgsl_module_binding(mod, i, &wb) != CALIPER_WGSL_OK) continue;
                sb::ReflectedBinding rb;
                rb.group = wb.group;
                rb.binding = wb.binding;
                rb.kind = sb::BindingKind(wb.kind);
                rb.read = wb.access & CALIPER_WGSL_ACCESS_READ;
                rb.write = wb.access & CALIPER_WGSL_ACCESS_WRITE;
                rb.size = wb.size;
                rb.name = wb.name ? wb.name : "";
                if (wb.storage_format) rb.storage_format = wb.storage_format;
                refl.bindings.push_back(std::move(rb));
            }
            for (size_t i = 0, n = caliper_wgsl_module_entry_point_count(mod); i < n; ++i) {
                caliper_wgsl_entry_point ep{};
                if (caliper_wgsl_module_entry_point(mod, i, &ep) != CALIPER_WGSL_OK) continue;
                refl.entries.push_back({ep.name, sb::EntryStage(ep.stage),
                                        {ep.workgroup_size[0], ep.workgroup_size[1], ep.workgroup_size[2]},
                                        ep.workgroup_memory, {}, {}});
            }
            if (sandbox_refused(sb::check_program(blueprint, refl), error, &refused)) return refused;
        }
#endif
        const bool geometry = d->output_kind == CALIPER_PRODUCER_GEOMETRY;
        const bool tensor = d->output_kind == CALIPER_PRODUCER_TENSOR;
        uint64_t elements = 0;
        if (tensor) {
            elements = 1;
            for (uint32_t i = 0; i < d->tensor_ndim; ++i) elements *= uint64_t(d->tensor_shape[i]);
        }
        auto input_of = [&](const std::string& n) -> const caliper_producer_input* {
            for (size_t i = 0; i < d->input_count; ++i)
                if (n == d->inputs[i].var) return &d->inputs[i];
            return nullptr;
        };
        auto declared_array = [&](const std::string& n) {
            for (size_t i = 0; i < d->array_count; ++i)
                if (n == d->arrays[i]) return true;
            return false;
        };
        bool has_count = false, has_pixels = false, has_out = false, frame = false;
        std::vector<std::string> arrays_bound;
        std::vector<uint32_t> tensors;
        for (const Bound& b : bound) {
            const std::string where = " (" + b.name + ", group " + std::to_string(b.group) + " binding " +
                                      std::to_string(b.binding) + ")";
            if (const caliper_producer_input* in = input_of(b.name)) {
                // The read-only rule: an input is var<storage, read>, never anything that writes.
                if (b.kind != Kind::Storage || b.write)
                    return fail(error, CALIPER_PRODUCER_REFUSED, kWritesInput,
                                "The input " + b.name + " must be declared var<storage, read>, because a program "
                                "never writes a tensor of the script" + where + ".");
                if (!import_of(rt, in->tensor))
                    return fail(error, CALIPER_PRODUCER_REFUSED, kUnknownInput,
                                "The input " + b.name + " has no imported tensor.");
                if (std::find(tensors.begin(), tensors.end(), in->tensor) == tensors.end())
                    tensors.push_back(in->tensor);
                continue;
            }
            const bool output = geometry ? (declared_array(b.name) || b.name == "count")
                                : tensor ? b.name == "out"
                                         : b.name == "pixels";
            if (output) {
                if (b.kind != Kind::Storage || !b.write)
                    return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch,
                                "The output " + b.name + " must be declared var<storage, read_write>" + where + ".");
                if (b.name == "count") has_count = true;
                else if (b.name == "pixels") has_pixels = true;
                else if (b.name == "out") has_out = true;
                else arrays_bound.push_back(b.name);
                continue;
            }
            if (b.name == "caliper") {
                if (b.kind != Kind::Uniform || b.size > kFrameBytes)
                    return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch,
                                "The binding caliper must be var<uniform> of the 32-byte struct CaliperFrame" + where + ".");
                frame = true;
                continue;
            }
            if (b.name == "params" && !param_slots.empty()) {
                if (b.kind != Kind::Uniform || b.size > param_slots.size() * 4 + 15)
                    return fail(error, CALIPER_PRODUCER_REFUSED, kParamsMismatch,
                                "The binding params must be var<uniform> params: Params" + where + ".");
                continue;
            }
            return fail(error, CALIPER_PRODUCER_REFUSED, kBindingUndeclared,
                        "The binding " + b.name + " is not an input, an output, params or caliper" + where + ".");
        }
        if (geometry) {
            if (!has_count)
                return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch,
                            "A geometry program must write var<storage, read_write> count: atomic<u32>.");
            for (size_t i = 0; i < d->array_count; ++i)
                if (std::find(arrays_bound.begin(), arrays_bound.end(), d->arrays[i]) == arrays_bound.end())
                    return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch,
                                std::string("The declared array ") + d->arrays[i] + " is not written by the entry point.");
        } else if (tensor) {
            if (!has_out)
                return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch,
                            "A tensor program must write var<storage, read_write> out: array<f32>.");
        } else if (!has_pixels) {
            return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch,
                        "A pixels program must write var<storage, read_write> pixels: array<u32>.");
        }

        // 8. The memory: the output buffers and the bound tensors.
        uint64_t memory = geometry ? 4 : tensor ? elements * 4 : uint64_t(d->width) * d->height * 4;
        if (geometry)
            for (size_t i = 0; i < d->array_count; ++i)
                memory += uint64_t(d->max_count) * (std::strcmp(d->arrays[i], "positions") ? 4 : 12);
        for (uint32_t h : tensors) memory += import_of(rt, h)->byte_size;
        if (memory > d->memory_limit_bytes)
            return fail(error, CALIPER_PRODUCER_OVER_BUDGET, kOverMemory,
                        "The outputs and the bound tensors take " + std::to_string(memory) +
                            " bytes, above limits.memory_mb of " + std::to_string(d->memory_limit_bytes) + " bytes.");

        // The dispatch: the declared counts, else derived from the output.
        uint32_t dispatch[3] = {d->workgroups[0], d->workgroups[1], d->workgroups[2]};
        if (!dispatch[0] && !dispatch[1] && !dispatch[2]) {
            if (geometry) {
                dispatch[0] = (d->max_count + wg[0] - 1) / wg[0];
                dispatch[1] = dispatch[2] = 1;
            } else if (tensor) {
                dispatch[0] = uint32_t(std::min<uint64_t>((elements + wg[0] - 1) / wg[0], UINT32_MAX));
                dispatch[1] = dispatch[2] = 1;
            } else {
                dispatch[0] = (d->width + wg[0] - 1) / wg[0];
                dispatch[1] = (d->height + wg[1] - 1) / wg[1];
                dispatch[2] = 1;
            }
        }
        for (uint32_t& x : dispatch) x = std::max(1u, x);
        if (dispatch[0] > kWorkgroupsPerDimension || dispatch[1] > kWorkgroupsPerDimension ||
            dispatch[2] > kWorkgroupsPerDimension)
            return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits,
                        "The derived workgroup count is above 65535; give `workgroups` or a larger workgroup size.");

        if (!ensure_device(rt))
            return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kUnavailable, no_device_message());
        Backend& be = *rt->be;

        // The MSL of the entry point. A caliper_producer_prepare() of the same source compiled it
        // already, and the layer then takes that library and pipeline.
        NativeShader native_shader;
        if (caliper_producer_status s = shader_of(mod, entry, &native_shader, error)) return s;

        // 9. The layer: the program, the pipeline, the outputs and the bind groups.
        Prog p;
        p.live = true;
        p.id = d->id;
        p.kind = d->output_kind;
        p.max_count = geometry ? d->max_count : 0;
        p.width = geometry || tensor ? 0 : d->width;
        p.height = geometry || tensor ? 0 : d->height;
        p.tensor_elements = elements;
        p.params = param_slots;
        p.frame = frame;
        std::memcpy(p.dispatch, dispatch, sizeof dispatch);
        p.tensors = tensors;
        p.time_limit_ms = d->time_limit_ms;
        p.memory_bytes = memory;
        auto layer_fail = [&](const std::string& what) {
            const std::string why = be.last_error();
            free_prog(rt, p);
            return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused,
                        "The graphics layer refused the " + what + (why.empty() ? std::string(".") : ": " + why));
        };

        std::vector<BindingDesc> descs;
        for (const Bound& b : bound) {
            BindingDesc bd{};
            bd.group = uint8_t(b.group);
            bd.binding = uint8_t(b.binding);
            bd.type = b.kind == Kind::Uniform ? BindingType::Uniform
                      : b.write               ? BindingType::StorageReadWrite
                                              : BindingType::Storage;
            bd.stages = kStageCompute;
            bd.dynamic = b.name == "caliper";
            bd.size = uint32_t(b.name == "caliper" ? kFrameBytes : std::min<uint64_t>(b.size, UINT32_MAX));
            bd.msl_index = uint8_t(b.msl_index);
            descs.push_back(bd);
        }
        EntryDesc ed;
        ed.name = entry.c_str();
        ed.stage = kStageCompute;
        for (int i = 0; i < 3; ++i) ed.workgroup_size[i] = uint16_t(wg[i]);
        ProgramDesc pd;
        const std::string label = "program " + p.id;
        pd.label = label.c_str();
        pd.entries = &ed;
        pd.entry_count = 1;
        pd.bindings = descs.data();
        pd.binding_count = uint8_t(descs.size());
        native_shader.apply(pd);
        p.program = be.create_program(pd);
        if (!p.program) return layer_fail("program");
        ComputePipelineDesc cd{p.program, entry.c_str(), label.c_str()};
        p.pipeline = be.create_compute_pipeline(cd);
        if (!p.pipeline) return layer_fail("pipeline");

        auto make_output = [&](uint64_t bytes, const char* name) -> Buffer {
            BufferDesc bd;
            bd.size = std::max<uint64_t>(16, align4(bytes));
            bd.usage = kStorage | kCopySrc;
            bd.host_visible = true;
            bd.label = name;
#if defined(CALIPER_PRODUCER_VULKAN)
            return make_cuda_output(rt, bd.size, name);
#else
            Buffer b = be.create_buffer(bd);
            if (b) {
                if (void* m = be.mapped(b)) std::memset(m, 0, size_t(bd.size));
            }
            return b;
#endif
        };
        if (geometry) {
            p.count = make_output(4, "count");
            if (!p.count) return layer_fail("counter");
            for (size_t i = 0; i < d->array_count; ++i) {
                OutputArray a;
                a.name = d->arrays[i];
                a.words = a.name == "positions" ? 3 : 1;
                a.bytes = uint64_t(d->max_count) * a.words * 4;
                a.buffer = make_output(a.bytes, d->arrays[i]);
                if (!a.buffer) return layer_fail("output " + a.name);
                p.arrays.push_back(std::move(a));
            }
        } else if (tensor) {
            OutputArray a;
            a.name = "out";
            a.bytes = elements * 4;
            a.buffer = make_output(a.bytes, "out");
            if (!a.buffer) return layer_fail("output out");
            p.arrays.push_back(std::move(a));
        } else {
            OutputArray a;
            a.name = "pixels";
            a.bytes = uint64_t(d->width) * d->height * 4;
            a.buffer = make_output(a.bytes, "pixels");
            if (!a.buffer) return layer_fail("output pixels");
            p.arrays.push_back(std::move(a));
        }

        if (!p.params.empty()) {
            BufferDesc bd;
            bd.size = params_bytes(p);
            bd.usage = kUniform;
            bd.host_visible = true;
            bd.label = "params";
            p.params_buffer = be.create_buffer(bd);
            if (!p.params_buffer) return layer_fail("params buffer");
            write_params(be, p);
        }

        p.bound = bound;
        for (size_t i = 0; i < d->input_count; ++i) p.inputs.emplace_back(d->inputs[i].var, d->inputs[i].tensor);
        std::string what;
        if (!make_groups(rt, p, p.program, &p.groups, &what)) return layer_fail(what);
        rt->programs.push_back(std::move(p));
        *handle = uint32_t(rt->programs.size());
    }
    return CALIPER_PRODUCER_OK;
#endif
}

caliper_producer_status caliper_producer_prepare(void* device, const char* wgsl, size_t wgsl_size, const char* entry,
                                                 caliper_producer_error* error) {
    if (!wgsl) return fail(error, CALIPER_PRODUCER_ARGUMENT, kCompileFailed, "The program has no WGSL source.");
    if (wgsl_size > kSourceBytes)
        return fail(error, CALIPER_PRODUCER_REFUSED, kTooLarge,
                    "The source is " + std::to_string(wgsl_size) + " bytes, above the limit of 65536.");
#if !defined(CALIPER_PRODUCER_HAVE_WGSL)
    (void)device;
    (void)entry;
    return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kCompilerUnavailable,
                "This build of the runtime has no WGSL compiler, so a program cannot run.");
#else
#if defined(CALIPER_PRODUCER_VULKAN)
    (void)device;
    (void)entry;
    return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kUnavailable, "Use the private CUDA device interface for the Vulkan producer.");
#else
    CALIPER_PRODUCER_POOL {
        id<MTLDevice> dev = device ? (__bridge id<MTLDevice>)device : MTLCreateSystemDefaultDevice();
        if (dev == nil) return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kUnavailable, no_device_message());
        ModuleOwner owner(nullptr, &caliper_wgsl_module_destroy);
        std::string name;
        NativeShader native_shader;
        uint32_t wg[3] = {1, 1, 1};
        if (caliper_producer_status s = open_module(std::string(wgsl, wgsl_size), entry, &owner, &name, wg, error))
            return s;
        if (caliper_producer_status s = shader_of(owner.get(), name, &native_shader, error)) return s;
        std::string why;
        const char* entries[1] = {name.c_str()};
        if (!metal_precompile((__bridge void*)dev, native_shader.msl.c_str(), entries, 1, false, &why))
            return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused, "The Metal compiler refused the program: " + why);
    }
#endif
    return CALIPER_PRODUCER_OK;
#endif
}

caliper_producer_status caliper_producer_rebind(caliper_producer* rt, uint32_t program, uint32_t old_tensor,
                                                uint32_t tensor, caliper_producer_error* error) {
    if (!rt) return fail(error, CALIPER_PRODUCER_ARGUMENT, kImportRefused, "A pointer is NULL.");
    if (rt->dead) return refuse_dead(rt, error);
#if defined(CALIPER_PRODUCER_VULKAN)
    if (rt->blocked)
        return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused, "The runtime awaits confirmed Vulkan completion.");
#endif
    Prog* p = prog_of(rt, program);
    const Import* before = import_of(rt, old_tensor);
    const Import* after = import_of(rt, tensor);
    if (!p || !after)
        return fail(error, CALIPER_PRODUCER_ARGUMENT, kUnknownInput, "The program or the new import is unknown.");
    if (std::find(p->tensors.begin(), p->tensors.end(), old_tensor) == p->tensors.end())
        return fail(error, CALIPER_PRODUCER_ARGUMENT, kUnknownInput, "The program does not bind the old import.");
    if (before && before->byte_size != after->byte_size)
        return fail(error, CALIPER_PRODUCER_REFUSED, kImportRefused,
                    "The new import of " + after->name + " has another size; the program must compile again.");
    // The header of a typed input is specialised to the bound dtype, and every module reads its type.
    if (before && before->dtype != after->dtype)
        return fail(error, CALIPER_PRODUCER_REFUSED, kImportRefused,
                    "The new import of " + after->name + " has another dtype; the program must compile again.");
    if (p->derive) return rebind_derive(rt, p, old_tensor, tensor, error);
    CALIPER_PRODUCER_POOL {
        Prog next;   // the bindings with the new import, made before the old groups go
        next.id = p->id;
        next.program = p->program;
        next.count = p->count;
        next.params = p->params;
        next.params_buffer = p->params_buffer;
        next.bound = p->bound;
        next.inputs = p->inputs;
        for (auto& in : next.inputs)
            if (in.second == old_tensor) in.second = tensor;
        next.arrays = p->arrays;
        std::vector<BindGroup> groups;
        std::string what;
        if (!make_groups(rt, next, next.program, &groups, &what)) {
            const std::string why = rt->be->last_error();
            return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused,
                        "The graphics layer refused the " + what + (why.empty() ? std::string(".") : ": " + why));
        }
        for (BindGroup g : p->groups)
            if (g) rt->be->release(g);
        p->groups = std::move(groups);
        p->inputs = std::move(next.inputs);
        std::vector<uint32_t> tensors;
        for (const auto& in : p->inputs)
            if (std::find(tensors.begin(), tensors.end(), in.second) == tensors.end()) tensors.push_back(in.second);
        p->tensors = std::move(tensors);
    }
    return CALIPER_PRODUCER_OK;
}

caliper_producer_status caliper_producer_run(caliper_producer* rt, const uint32_t* programs, size_t count,
                                             const caliper_producer_frame* frame, caliper_producer_pass* pass,
                                             caliper_producer_error* error) {
    if (pass) *pass = caliper_producer_pass{0, -1.0, 0, 0, 0};
    if (!rt || (count && !programs) || !frame)
        return fail(error, CALIPER_PRODUCER_ARGUMENT, kUnavailable, "A pointer is NULL.");
    if (rt->dead) return refuse_dead(rt, error);
#if defined(CALIPER_PRODUCER_VULKAN)
    if (rt->blocked)
        return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused, "The runtime awaits confirmed Vulkan completion.");
#endif
    if (!rt->be || count == 0) return CALIPER_PRODUCER_OK;
    Backend& be = *rt->be;
    const double start = now_ms();
    double gpu_sum = -1.0;
    (void)be.take_stats();   // the GPU times below are this pass's only
    for (size_t i = 0; i < count; ++i) {
        Prog* p = prog_of(rt, programs[i]);
        if (!p || p->state == CALIPER_PRODUCER_STOPPED) continue;
        CALIPER_PRODUCER_POOL {
#if defined(CALIPER_PRODUCER_VULKAN)
            std::string cuda_error;
            std::vector<caliper_producer_cuda::CudaPoolSegment*> segments;
            for (uint32_t tensor : p->tensors) {
                Import* im = import_of(rt, tensor);
                caliper_producer_cuda::CudaImport validated;
                if (!im || !im->retained ||
                    !rt->storage->resolve(im->retained->view, im->retained->capsule,
                                          be.caps().limits.min_storage_buffer_offset_alignment,
                                          &validated, &cuda_error))
                    return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                                "The CUDA input failed its view check: " + cuda_error);
                auto* segment = validated.owner->info().segment.get();
                if (segment && std::find(segments.begin(), segments.end(), segment) == segments.end())
                    segments.push_back(segment);
            }
            if (!rt->storage->synchronize(&cuda_error))
                return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                            "CUDA did not complete its input writes: " + cuda_error);
            if (!rt->storage->collect(&cuda_error))
                return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused,
                            "The runtime could not retire CUDA output pages: " + cuda_error);
            if (!p->derive && !refresh_outputs(rt, *p, &cuda_error))
                return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused, cuda_error);
#endif
            if (p->count) {
                if (auto* c = static_cast<uint32_t*>(be.mapped(p->count))) *c = 0;
            }
            // A derive program: its counters return to zero, and a resource with `clear` is
            // zeroed, before the run. The last run completed, because a pass waits before it
            // returns.
            for (ResourceSlot& r : p->resources) {
                if (r.counter) {
                    if (auto* c = static_cast<uint32_t*>(be.mapped(r.counter))) *c = 0;
                }
                if (r.size) {   // a texture's size starts at its largest sides; the derive half may set less
                    if (auto* z = static_cast<uint32_t*>(be.mapped(r.size))) {
                        z[0] = r.width;
                        z[1] = r.height;
                    }
                }
                if (r.clear) {
                    if (void* m = be.mapped(r.buffer)) std::memset(m, 0, size_t(r.bytes));
                }
            }
            Frame f;
            uint32_t offsets[1] = {0};
            uint32_t offset_count = 0;
            if (p->frame) {
                CaliperFrame cf{};
                cf.step = uint32_t(frame->step < 0 ? 0 : frame->step);
                cf.pass_index = uint32_t(p->runs);
                cf.max_count = p->max_count;
                cf.width = p->width;
                cf.height = p->height;
                cf.time_s = float(frame->time_s);
                cf.every = frame->every;
                offsets[0] = f.uniform(&cf, sizeof cf);
                offset_count = 1;
            }
            if (p->derive) {
                // Every pass in its order, in one submit. Metal orders two compute encoders of
                // one command buffer that share a buffer of the runtime, which tracks hazards:
                // that is the barrier between two passes.
                for (const DerivePassSlot& d : p->passes)
                    f.dispatch(d.pipeline, View<BindGroup>(d.groups.data(), d.groups.size()),
                               View<uint32_t>(offsets, d.frame ? offset_count : 0), d.dispatch[0], d.dispatch[1],
                               d.dispatch[2]);
            } else {
                f.dispatch(p->pipeline, View<BindGroup>(p->groups.data(), p->groups.size()),
                           View<uint32_t>(offsets, offset_count), p->dispatch[0], p->dispatch[1], p->dispatch[2]);
            }
#if defined(CALIPER_PRODUCER_VULKAN)
            // An allocator segment can contain several parameters. Transfer it only once per pass.
            size_t acquired = 0;
            auto release_segments = [&]() {
                bool ok = true;
                while (acquired)
                    if (!segments[--acquired]->release(&cuda_error)) ok = false;
                return ok;
            };
            auto failed_transfer = [&]() {
                rt->blocked = true;
                p->output_failed = true;
                for (Prog& pending : rt->programs) if (pending.live) stop(pending, kLayerRefused);
                if (pass) { ++pass->failed; pass->wall_ms = now_ms() - start; }
                return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused,
                            "The CUDA pool could not transfer buffer ownership: " + cuda_error);
            };
            while (acquired < segments.size()) {
                if (!segments[acquired]->acquire(&cuda_error)) {
                    release_segments();
                    return failed_transfer();
                }
                ++acquired;
            }
#endif
            const Serial s = be.submit(std::move(f));
            if (s == 0) {
#if defined(CALIPER_PRODUCER_VULKAN)
                p->output_failed = true;
                if (vulkan_device_lost(be)) {
                    p->last_failure = "The GPU device was lost when a pass was submitted.";
                    ++p->failed_passes;
                    stop_all(rt, kDeviceLost);
                    if (pass) { ++pass->failed; pass->wall_ms = now_ms() - start; }
                    return fail(error, CALIPER_PRODUCER_DEVICE_LOST, kDeviceLost, p->last_failure);
                }
                if (!release_segments()) return failed_transfer();
#endif
                stop(*p, kLayerRefused);
                if (pass) pass->stopped++;
                continue;
            }
            // Caliper's work complete: the wait until the GPU ends the pass, with no clock of
            // Caliper's own. A pass on the GPU cannot be stopped; a pass that the driver ends is a
            // failed pass or a lost device below. A long pass thus holds the training step, as
            // PyTorch's own work on a hung GPU does.
#if defined(CALIPER_PRODUCER_VULKAN)
            const bool waited = be.wait(s);
#else
            int spins = 0;
            while (!be.completed(s)) {
                if (++spins < 2000) std::this_thread::yield();
                else std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
#endif
            // A command-buffer error counts as a failed pass. The caller can keep the last
            // published version and retry at the next pass.
            std::string why;
            bool device_lost = false;
            const bool failed = be.submit_failure(s, &why, &device_lost);
#if defined(CALIPER_PRODUCER_VULKAN)
            // A fence poll can retire a failed serial. Never submit a release on a lost device.
            if (waited && !device_lost && !release_segments()) return failed_transfer();
#endif
            if (failed) {
                (void)be.take_stats();
                p->last_pass_ms = -1.0;
                p->output_failed = true;
                ++p->failed_passes;
                if (device_lost) {
                    // The process lost the device: every later command buffer fails too. Every
                    // program stops; a new runtime can run them again.
                    p->last_failure = "The GPU device was lost during a pass of " + p->id + ": " + why +
                                      ". Every program of this runtime stopped; a new runtime can run them again.";
                    stop_all(rt, kDeviceLost);
                    if (pass) {
                        pass->wall_ms = now_ms() - start;
                        ++pass->failed;
                    }
                    return fail(error, CALIPER_PRODUCER_DEVICE_LOST, kDeviceLost, p->last_failure);
                }
                p->last_failure = "The GPU ended a pass of " + p->id + " with an error: " + why +
                                  ". The program runs again at its next pass.";
                if (pass) pass->failed++;
                continue;
            }
#if defined(CALIPER_PRODUCER_VULKAN)
            if (!waited) {
                p->last_failure = "The Vulkan queue did not confirm completion. The runtime stopped and retains its inputs.";
                p->output_failed = true;
                ++p->failed_passes;
                rt->blocked = true;
                for (Prog& pending : rt->programs) if (pending.live) stop(pending, kLayerRefused);
                if (pass) { ++pass->failed; pass->wall_ms = now_ms() - start; }
                return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused, p->last_failure);
            }
#endif
            const Stats st = be.take_stats();
            p->last_pass_ms = st.gpu_submits > 0 ? st.gpu_ms : -1.0;
            if (p->last_pass_ms >= 0) gpu_sum = (gpu_sum < 0 ? 0 : gpu_sum) + p->last_pass_ms;
            p->output_failed = false;
            p->runs++;
            p->last_step = frame->step;
            p->state = CALIPER_PRODUCER_RUNNING;
            if (p->derive) {
                for (ResourceSlot& r : p->resources) {
                    const auto* c = r.counter ? static_cast<const uint32_t*>(be.mapped(r.counter)) : nullptr;
                    r.valid = r.counted ? (c ? std::min(*c, r.count) : 0) : r.count;
                    if (r.size) {
                        // The version's size from the derive half, checked against the largest sides and
                        // the texels before its product, which is then below 2^26: a size outside them
                        // gives a version without texels.
                        const auto* z = static_cast<const uint32_t*>(be.mapped(r.size));
                        const uint32_t w = z ? z[0] : 0, h = z ? z[1] : 0;
                        const bool ok = w >= 1 && w <= r.width && h >= 1 && h <= r.height &&
                                        uint64_t(w) * h <= r.count;
                        r.version_width = ok ? w : 0;
                        r.version_height = ok ? h : 0;
                        r.valid = ok ? w * h : 0;
                    }
                }
            } else if (p->count) {
                const auto* c = static_cast<const uint32_t*>(be.mapped(p->count));
                p->valid = c ? std::min(*c, p->max_count) : 0;
            } else if (p->kind == CALIPER_PRODUCER_TENSOR) {
                p->valid = uint32_t(p->tensor_elements);
            } else {
                p->valid = p->width * p->height;
            }
            if (pass) pass->ran++;
            // A pass over the program's time_ms does not stop it: the library runs the program at a
            // lower rate (python/caliper/_programs_step.py), as a browser gives a page whose frame
            // work runs long fewer frames.
        }
    }
    if (pass) {
        pass->wall_ms = now_ms() - start;
        pass->gpu_ms = gpu_sum;
    }
    return CALIPER_PRODUCER_OK;
}

static caliper_producer_status read_output_info(caliper_producer* rt, uint32_t program, const char* name,
                                                     caliper_producer_output* out, caliper_producer_error* error) {
    if (!rt || !name || !out) return fail(error, CALIPER_PRODUCER_ARGUMENT, kOutputMismatch, "A pointer is NULL.");
    *out = caliper_producer_output{};
    Prog* p = prog_of(rt, program);
    if (!p) return fail(error, CALIPER_PRODUCER_ARGUMENT, kOutputMismatch, "The program handle is unknown.");
    if (rt->dead) return refuse_dead(rt, error);
    if (p->output_failed) return fail(error, CALIPER_PRODUCER_REFUSED, caliper_codes::kProgramPassFailed, p->last_failure);
    for (const OutputArray& a : p->arrays) {
        if (a.name != name) continue;
#if !defined(CALIPER_PRODUCER_VULKAN)
        out->buffer = metal_buffer(*rt->be, a.buffer);
#endif
        out->byte_offset = 0;
        out->count = p->runs ? p->valid : 0;
        out->words = a.words;
        out->byte_size = uint64_t(out->count) * a.words * 4;
        return CALIPER_PRODUCER_OK;
    }
    return fail(error, CALIPER_PRODUCER_ARGUMENT, kOutputMismatch,
                std::string("The program ") + p->id + " has no output " + name + ".");
}

caliper_producer_status caliper_producer_read_output(caliper_producer* rt, uint32_t program, const char* name,
                                                     caliper_producer_output* out, caliper_producer_error* error) {
#if defined(CALIPER_PRODUCER_VULKAN)
    (void)rt; (void)program; (void)name;
    if (out) *out = {};
    return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kUnavailable, "Use the retained CUDA output interface for the Vulkan producer.");
#else
    return read_output_info(rt, program, name, out, error);
#endif
}

caliper_producer_status caliper_producer_set_params(caliper_producer* rt, uint32_t program,
                                                    const caliper_producer_param* params, size_t count,
                                                    caliper_producer_error* error) {
    if (!rt || (count && !params)) return fail(error, CALIPER_PRODUCER_ARGUMENT, kParamsMismatch, "A pointer is NULL.");
#if defined(CALIPER_PRODUCER_VULKAN)
    if (rt->dead) return refuse_dead(rt, error);
    if (rt->blocked)
        return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused, "The runtime awaits confirmed Vulkan completion.");
#endif
    Prog* p = prog_of(rt, program);
    if (!p) return fail(error, CALIPER_PRODUCER_ARGUMENT, kParamsMismatch, "The program handle is unknown.");
    // Every name first, so that a refusal changes nothing.
    for (size_t i = 0; i < count; ++i) {
        const char* n = params[i].name;
        const bool known = n && std::any_of(p->params.begin(), p->params.end(),
                                            [&](const ParamSlot& s) { return s.name == n; });
        if (!known)
            return fail(error, CALIPER_PRODUCER_REFUSED, kParamsMismatch,
                        std::string("The program ") + p->id + " has no param " + (n ? n : "(null)") + ".");
        if (!std::isfinite(params[i].value))
            return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits, std::string("The param ") + n + " is not finite.");
    }
    for (size_t i = 0; i < count; ++i)
        for (ParamSlot& s : p->params)
            if (s.name == params[i].name) s.value = params[i].value;
    if (rt->be && p->params_buffer) write_params(*rt->be, *p);
    return CALIPER_PRODUCER_OK;
}

caliper_producer_status caliper_producer_read_status(caliper_producer* rt, uint32_t program,
                                                     caliper_producer_program_status* out) {
    if (!rt || !out) return CALIPER_PRODUCER_ARGUMENT;
    Prog* p = prog_of(rt, program);
    if (!p) return CALIPER_PRODUCER_ARGUMENT;
    out->state = p->state;
    out->runs = p->runs;
    out->last_step = p->last_step;
    out->last_pass_ms = p->last_pass_ms;
    out->memory_bytes = p->memory_bytes;
    out->stop_code = p->stop_code;
    out->failed_passes = p->failed_passes;
    out->last_failure = p->last_failure.empty() ? nullptr : p->last_failure.c_str();
    return CALIPER_PRODUCER_OK;
}

void caliper_producer_remove(caliper_producer* rt, uint32_t program) {
    if (!rt) return;
    Prog* p = prog_of(rt, program);
    if (!p) return;
    free_prog(rt, *p);
    p->live = false;
}

void caliper_producer_destroy(caliper_producer* rt) {
    if (!rt) return;
    CALIPER_PRODUCER_POOL {
        if (rt->be) {
            for (Prog& p : rt->programs)
                if (p.live) free_prog(rt, p);
            for (Import& im : rt->imports)
                if (im.live) rt->be->release(im.buffer);
            // Retire the backend without a wait. The reaper retains any pending GPU resources.
#if defined(CALIPER_PRODUCER_VULKAN)
            rt->be.reset();
#else
            destroy_metal_backend_without_wait(std::move(rt->be));
#endif
        }
#if defined(CALIPER_PRODUCER_VULKAN)
        rt->output_owners.clear();
        rt->device.reset();
#else
        rt->queue = nil;
        rt->device = nil;
#endif
        delete rt;
    }
}

size_t caliper_producer_reaping(void) {
#if defined(CALIPER_PRODUCER_VULKAN)
    return 0;
#else
    return metal_backends_reaping();
#endif
}

caliper_producer_status caliper_producer_compile_derive(caliper_producer* rt, const caliper_producer_derive_desc* d,
                                                        uint32_t* handle, caliper_producer_error* error) {
    if (handle) *handle = 0;
    if (!rt || !d || !handle) return fail(error, CALIPER_PRODUCER_ARGUMENT, kCompileFailed, "A pointer is NULL.");
    if (rt->dead) return refuse_dead(rt, error);
#if defined(CALIPER_PRODUCER_VULKAN)
    if (rt->blocked)
        return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused, "The runtime awaits confirmed Vulkan completion.");
#endif
    // 1. The declaration: counts, sizes and limits, before anything is composed or allocated.
    if (caliper_producer_status s = check_derive_desc(d, error)) return s;
#if !defined(CALIPER_PRODUCER_HAVE_SANDBOX) || !defined(CALIPER_PRODUCER_HAVE_WGSL)
    return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kCompilerUnavailable,
                "This build of the runtime has no composer of pieces or no WGSL compiler, so a derive half cannot run.");
#else
    // The imports of the tensor inputs, with the dtype that the piece declares: one of its types.
    std::map<std::string, std::string> bound_types;
    for (size_t i = 0; i < d->input_count; ++i) {
        if (!d->inputs[i].tensor) continue;
        const Import* im = import_of(rt, d->inputs[i].tensor);
        if (!im)
            return fail(error, CALIPER_PRODUCER_REFUSED, kUnknownInput,
                        std::string("The input ") + d->inputs[i].var + " has no imported tensor.");
        const char* want = d->input_types ? d->input_types[i] : "f32";
        const char* have = dtype_name(im->dtype);
        const std::vector<std::string> types = sp::tensor_dtypes(want);
        if (!have || std::find(types.begin(), types.end(), have) == types.end())
            return fail(error, CALIPER_PRODUCER_REFUSED, kBadBinding,
                        std::string("The input ") + d->inputs[i].var + " wants " + want + ", but the tensor " +
                            im->name + " holds " + (have ? have : "another type") + ".");
        bound_types[d->inputs[i].var] = have;   // the header that the composer specialises to it
    }
    // 2. The module: the generated header, the lib modules, common.wgsl and derive.wgsl, composed
    // here from the declaration as the app composes it.
    const sp::Piece piece = piece_of(d);
    // The section common holds the lib modules before common.wgsl; split, so that the composer
    // blanks the modules that read the draw prelude, as in the app.
    sb::Resolved resolved = d->common_size ? sb::split_common(std::string_view(d->common, d->common_size)) : sb::Resolved{};
    resolved.files["derive.wgsl"] = std::string(d->wgsl, d->wgsl_size);
    const sb::Composed composed = sb::compose_derive(piece, resolved, bound_types);
    if (!composed.verdict.ok())
        return fail(error, CALIPER_PRODUCER_REFUSED, static_code(composed.verdict.code), composed.verdict.message);
    if (composed.text.size() > kComposedBytes)
        return fail(error, CALIPER_PRODUCER_REFUSED, kTooLarge, "The composed module is above 1 MiB.");
    // A compiler message names the file and its line, with the column unchanged.
    auto in_file = [&](caliper_producer_status s) {
        if (error && error->line) {
            for (const sb::Segment& seg : composed.segments)
                if (error->line >= seg.first_line && error->line < seg.first_line + seg.lines) {
                    error->line = error->line - seg.first_line + 1;
                    const std::string m = seg.part + ", line " + std::to_string(error->line) + ": " +
                                          (error->message ? error->message : "");
                    std::free(error->message);
                    error->message = dup_text(m);
                    break;
                }
        }
        return s;
    };
    CALIPER_PRODUCER_POOL {
        // 3. The compile of each pass, with every buffer index checked (Bounds Checks of
        // design/gpu-programs.md): the module that keeps only the pass's entry point, thus the pass
        // binds only what that entry point uses, with Metal indices and a sizes buffer of its own.
        std::vector<ModuleOwner> owners;
        owners.reserve(d->pass_count);
        std::vector<std::array<uint32_t, 3>> sizes(d->pass_count);

        // 5. The bindings that the header declares: each one of a pass's reflection is one of them
        // at its place. A piece declares no binding, thus anything else is refused, and a tensor
        // input is read only (the read-only rule; the layer's read_only flag refuses it again).
        struct Expected {
            std::string name;
            uint32_t group, binding;
            Kind kind;
            bool write;
            int resource;   // index into the resources, or -1
        };
        std::vector<Expected> expected{{"caliper", 0, 0, Kind::Uniform, false, -1}};
        if (d->param_count) expected.push_back({"params", 0, 1, Kind::Uniform, false, -1});
        size_t tensor_inputs = 0;
        for (size_t i = 0; i < d->input_count; ++i)
            if (d->inputs[i].tensor || (d->input_unbound && d->input_unbound[i])) {
                expected.push_back({d->inputs[i].var, 1, uint32_t(i), Kind::Storage, false, -1});
                ++tensor_inputs;
            }
        if (tensor_inputs) expected.push_back({"shapes", 0, 2, Kind::Uniform, false, -1});
        for (size_t i = 0; i < d->resource_count; ++i) {
            expected.push_back({d->resources[i].id, 2, uint32_t(2 * i), Kind::Storage, true, int(i)});
            if (d->resources[i].counted)
                expected.push_back({std::string(d->resources[i].id) + "_count", 2, uint32_t(2 * i + 1), Kind::Storage,
                                    true, -1});
            if (d->resources[i].kind == CALIPER_PRODUCER_RESOURCE_TEXTURE)
                expected.push_back({std::string(d->resources[i].id) + "_size", 2, uint32_t(2 * i + 1), Kind::Storage,
                                    true, -1});
        }
        std::vector<std::vector<Bound>> pass_bound(d->pass_count);
        bool frame = false;
        for (size_t i = 0; i < d->pass_count; ++i) {
            const std::string where = "derive.passes[" + std::to_string(i) + "]";
            owners.emplace_back(nullptr, &caliper_wgsl_module_destroy);
            std::string none;
            uint32_t wg0[3] = {1, 1, 1};
            if (caliper_producer_status s = open_module(composed.text, "", &owners.back(), &none, wg0, error,
                                                        kComposedBytes, d->passes[i].entry)) {
                if (error && error->code == kCompileFailed && error->line == 0 && error->message &&
                    std::strstr(error->message, "no entry point named")) {
                    std::free(error->message);
                    error->message = nullptr;
                    return fail(error, CALIPER_PRODUCER_REFUSED, kEntryStage,
                                std::string("derive.wgsl has no compute entry point ") + d->passes[i].entry + ".");
                }
                return in_file(s);
            }
            caliper_wgsl_module* mod = owners.back().get();

            // 4. The entry point of the pass: a compute entry with at most 256 invocations and no
            // workgroup memory, which a Metal dispatch here does not give.
            caliper_wgsl_entry_point ep{};
            if (caliper_wgsl_module_entry_point_count(mod) != 1 ||
                caliper_wgsl_module_entry_point(mod, 0, &ep) != CALIPER_WGSL_OK || std::strcmp(ep.name, d->passes[i].entry))
                return fail(error, CALIPER_PRODUCER_REFUSED, kEntryStage,
                            std::string("derive.wgsl has no compute entry point ") + d->passes[i].entry + ".");
            if (ep.stage != CALIPER_WGSL_STAGE_COMPUTE)
                return fail(error, CALIPER_PRODUCER_REFUSED, kEntryStage,
                            std::string("The entry point ") + ep.name + " of " + where + " is not a compute entry point.");
            sizes[i] = {ep.workgroup_size[0], ep.workgroup_size[1], ep.workgroup_size[2]};
            if (uint64_t(sizes[i][0]) * sizes[i][1] * sizes[i][2] > kWorkgroupInvocations)
                return fail(error, CALIPER_PRODUCER_REFUSED, kOverLimits,
                            std::string("The workgroup of ") + d->passes[i].entry + " has more than 256 invocations.");
            if (ep.workgroup_memory > 0)
                return fail(error, CALIPER_PRODUCER_REFUSED, kWorkgroupMemory,
                            std::string("The entry point ") + ep.name + " of " + where + " uses " +
                                std::to_string(ep.workgroup_memory) + " bytes of var<workgroup>, which a pass of a "
                                "piece cannot have.");

            uint32_t storage = 0;
            for (size_t k = 0, n = caliper_wgsl_module_binding_count(mod); k < n; ++k) {
                caliper_wgsl_binding wb{};
                if (caliper_wgsl_module_binding(mod, k, &wb) != CALIPER_WGSL_OK) continue;
                Bound b;
                b.group = wb.group;
                b.binding = wb.binding;
                b.msl_index = wb.metal_index;
                b.kind = wb.kind == CALIPER_WGSL_BINDING_STORAGE_BUFFER   ? Kind::Storage
                         : wb.kind == CALIPER_WGSL_BINDING_UNIFORM_BUFFER ? Kind::Uniform
                                                                          : Kind::Other;
                b.read = wb.access & CALIPER_WGSL_ACCESS_READ;
                b.write = wb.access & CALIPER_WGSL_ACCESS_WRITE;
                b.size = wb.size;
                b.name = wb.name ? wb.name : "";
                const std::string at = " (" + b.name + ", group " + std::to_string(b.group) + " binding " +
                                       std::to_string(b.binding) + ")";
                const auto e = std::find_if(expected.begin(), expected.end(), [&](const Expected& x) {
                    return x.name == b.name && x.group == b.group && x.binding == b.binding;
                });
                if (e == expected.end())
                    return fail(error, CALIPER_PRODUCER_REFUSED, kBindingNotAllowed,
                                "The binding" + at + " is not one of the generated header; a piece declares no binding.");
                if (e->group == 1 && (b.kind != Kind::Storage || b.write))
                    return fail(error, CALIPER_PRODUCER_REFUSED, kWritesInput,
                                "The input " + b.name + " must be var<storage, read>, because a program never writes a "
                                "tensor of the script" + at + ".");
                if (b.kind != e->kind || b.write != e->write)
                    return fail(error, CALIPER_PRODUCER_REFUSED, kBindingNotAllowed,
                                "The binding" + at + " differs from the generated header.");
                if (e->resource >= 0) {
                    uint32_t stride = 0;
                    std::string why;
                    element_stride(d->resources[e->resource], &stride, &why);
                    if (b.size != stride)
                        return fail(error, CALIPER_PRODUCER_REFUSED, kBadLayout,
                                    "The compiler lays out one element of " + b.name + " in " + std::to_string(b.size) +
                                        " bytes, and the manifest in " + std::to_string(stride) + ".");
                }
                if (b.kind == Kind::Storage) ++storage;
                frame = frame || b.name == "caliper";
                pass_bound[i].push_back(std::move(b));
            }
            if (storage > kPassStorageMax)
                return fail(error, CALIPER_PRODUCER_REFUSED, kOverWebLimits,
                            "The entry point " + std::string(d->passes[i].entry) + " of " + where + " binds " +
                                std::to_string(storage) + " storage buffers; one derive pass binds at most 8.");
        }

        // 6. The memory: the resources, the counters and the bound tensors, each bounded before.
        std::vector<uint32_t> tensors;
        for (size_t i = 0; i < d->input_count; ++i)
            if (d->inputs[i].tensor &&
                std::find(tensors.begin(), tensors.end(), d->inputs[i].tensor) == tensors.end())
                tensors.push_back(d->inputs[i].tensor);
        uint64_t memory = 0;
        std::vector<uint32_t> strides(d->resource_count);
        for (size_t i = 0; i < d->resource_count; ++i) {
            std::string why;
            element_stride(d->resources[i], &strides[i], &why);
            memory += resource_bytes(d->resources[i], strides[i]) + (d->resources[i].counted ? 4 : 0) +
                      (d->resources[i].kind == CALIPER_PRODUCER_RESOURCE_TEXTURE ? 8 : 0);
        }
        for (uint32_t h : tensors) memory += import_of(rt, h)->byte_size;
        if (memory > d->memory_limit_bytes)
            return fail(error, CALIPER_PRODUCER_OVER_BUDGET, kOverMemory,
                        "The resources and the bound tensors take " + std::to_string(memory) +
                            " bytes, above derive.memory_mb of " + std::to_string(d->memory_limit_bytes) + " bytes.");

        if (!ensure_device(rt))
            return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kUnavailable, no_device_message());
        Backend& be = *rt->be;

        // 7. The layer: one program and pipeline for each pass, the resources, params, shapes and
        // the bind groups.
        Prog p;
        p.live = true;
        p.derive = true;
        p.kind = 0;
        p.id = d->id;
        p.frame = frame;
        p.tensors = tensors;
        p.time_limit_ms = d->time_limit_ms;
        p.memory_bytes = memory;
        for (size_t i = 0; i < d->param_count; ++i) {
            const std::string t = d->param_types[i];
            p.params.push_back({d->params[i].name, t == "i32" ? 1u : t == "u32" ? 2u : 0u, d->params[i].value});
        }
        for (size_t i = 0; i < d->input_count; ++i) {
            p.inputs.emplace_back(d->inputs[i].var, d->inputs[i].tensor);
            if (d->input_unbound && d->input_unbound[i]) p.unbound.push_back(d->inputs[i].var);
            if ((d->inputs[i].tensor || (d->input_unbound && d->input_unbound[i])) &&
                sp::typed_tensor_input(d->input_types ? d->input_types[i] : "f32"))
                p.typed.push_back(d->inputs[i].var);
        }
        auto layer_fail = [&](const std::string& what) {
            const std::string why = be.last_error();
            free_prog(rt, p);
            return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused,
                        "The graphics layer refused the " + what + (why.empty() ? std::string(".") : ": " + why));
        };
        for (size_t i = 0; i < d->pass_count; ++i) {
            std::vector<BindingDesc> descs;
            for (const Bound& b : pass_bound[i]) {
                BindingDesc bd{};
                bd.group = uint8_t(b.group);
                bd.binding = uint8_t(b.binding);
                bd.type = b.kind == Kind::Uniform ? BindingType::Uniform
                          : b.write               ? BindingType::StorageReadWrite
                                                  : BindingType::Storage;
                bd.stages = kStageCompute;
                bd.dynamic = b.name == "caliper";
                bd.size = uint32_t(b.name == "caliper" ? kFrameBytes : std::min<uint64_t>(b.size, UINT32_MAX));
                bd.msl_index = uint8_t(b.msl_index);
                descs.push_back(bd);
            }
            DerivePassSlot slot;
            slot.entry = d->passes[i].entry;
            slot.bound = pass_bound[i];
            slot.frame = std::any_of(slot.bound.begin(), slot.bound.end(), [](const Bound& b) { return b.name == "caliper"; });
            for (int k = 0; k < 3; ++k) slot.dispatch[k] = std::max(1u, d->passes[i].workgroups[k]);
            NativeShader native_shader;
            if (caliper_producer_status s = shader_of(owners[i].get(), slot.entry, &native_shader, error)) {
                free_prog(rt, p);
                return in_file(s);
            }
            EntryDesc ed;
            ed.name = slot.entry.c_str();
            ed.stage = kStageCompute;
            for (int k = 0; k < 3; ++k) ed.workgroup_size[k] = uint16_t(sizes[i][k]);
            ProgramDesc pd;
            const std::string label = "derive " + p.id + " pass " + std::to_string(i);
            pd.label = label.c_str();
            pd.entries = &ed;
            pd.entry_count = 1;
            pd.bindings = descs.data();
            pd.binding_count = uint8_t(descs.size());
            native_shader.apply(pd);
            slot.program = be.create_program(pd);
            p.passes.push_back(std::move(slot));
            if (!p.passes.back().program) return layer_fail("program of pass " + std::to_string(i));
            ComputePipelineDesc cd{p.passes.back().program, p.passes.back().entry.c_str(), label.c_str()};
            p.passes.back().pipeline = be.create_compute_pipeline(cd);
            if (!p.passes.back().pipeline) return layer_fail("pipeline of pass " + std::to_string(i));
        }
        auto make_zeroed = [&](uint64_t bytes, uint32_t usage, const char* name) -> Buffer {
            BufferDesc bd;
            bd.size = std::max<uint64_t>(16, align4(bytes));
            bd.usage = usage;
            bd.host_visible = true;
            bd.label = name;
            Buffer b = be.create_buffer(bd);
            if (b) {
                if (void* m = be.mapped(b)) std::memset(m, 0, size_t(bd.size));
            }
            return b;
        };
        for (size_t i = 0; i < d->resource_count; ++i) {
            const caliper_producer_resource_desc& r = d->resources[i];
            ResourceSlot slot;
            slot.id = r.id;
            slot.kind = r.kind;
            slot.stride = strides[i];
            slot.per_word = narrow_per_word(r);
            const bool texture = r.kind == CALIPER_PRODUCER_RESOURCE_TEXTURE;
            slot.count = texture ? uint32_t(texture_texels(r)) : r.count;
            if (texture) {
                slot.r8 = !std::strcmp(texture_format(r), "r8unorm");
                slot.width = slot.version_width = r.width;
                slot.height = slot.version_height = r.height;
            }
            slot.counted = r.counted != 0;
            slot.publish = r.publish != 0;
            slot.clear = r.clear != 0;
            slot.bytes = resource_bytes(r, strides[i]);
            slot.valid = slot.counted ? 0 : slot.count;
            p.resources.push_back(std::move(slot));
            ResourceSlot& made = p.resources.back();
            made.buffer = make_zeroed(made.bytes, kStorage | kCopySrc, r.id);
            if (!made.buffer) return layer_fail(std::string("resource ") + r.id);
            if (made.counted) {
                made.counter = make_zeroed(4, kStorage, "counter");
                if (!made.counter) return layer_fail(std::string("counter of ") + r.id);
            }
            if (texture) {
                made.size = make_zeroed(8, kStorage, "texture size");
                if (!made.size) return layer_fail(std::string("size of ") + r.id);
            }
        }
        if (!p.params.empty()) {
            p.params_buffer = make_zeroed(params_bytes(p), kUniform, "params");
            if (!p.params_buffer) return layer_fail("params buffer");
            write_params(be, p);
        }
        if (!p.unbound.empty()) {
            p.placeholder = make_zeroed(16, kStorage, "unbound input");
            if (!p.placeholder) return layer_fail("placeholder of an unbound input");
        }
        if (tensor_inputs) {
            // The shapes, then a u32 element count for each typed input, to the struct's size.
            p.shapes = make_zeroed(16 * tensor_inputs + (p.typed.size() + 3) / 4 * 16, kUniform, "shapes");
            if (!p.shapes) return layer_fail("shapes buffer");
            write_shapes(rt, p);
        }
        for (DerivePassSlot& slot : p.passes) {
            std::string what;
            if (!make_groups(rt, p, slot.program, &slot.groups, &what, &slot.bound)) return layer_fail(what);
        }
        rt->programs.push_back(std::move(p));
        *handle = uint32_t(rt->programs.size());
    }
    return CALIPER_PRODUCER_OK;
#endif
}

static caliper_producer_status read_resource_info(caliper_producer* rt, uint32_t program, const char* resource,
                                                       caliper_producer_output* out, caliper_producer_error* error) {
    if (out) *out = caliper_producer_output{};
    if (!rt || !resource || !out)
        return fail(error, CALIPER_PRODUCER_ARGUMENT, kUnknownResource, "A pointer is NULL.");
    Prog* p = prog_of(rt, program);
    if (!p || !p->derive)
        return fail(error, CALIPER_PRODUCER_ARGUMENT, kUnknownResource, "The handle is no derive program.");
    if (rt->dead) return refuse_dead(rt, error);
    if (p->output_failed) return fail(error, CALIPER_PRODUCER_REFUSED, caliper_codes::kProgramPassFailed, p->last_failure);
    for (const ResourceSlot& r : p->resources) {
        if (r.id != resource) continue;
        if (!r.publish) break;   // a private resource never leaves the script
#if !defined(CALIPER_PRODUCER_VULKAN)
        out->buffer = metal_buffer(*rt->be, r.buffer);
#endif
        out->byte_offset = 0;
        const uint32_t valid = p->runs ? r.valid : 0;
        out->count = valid;
        out->words = r.stride / 4;
        if (r.size) {   // a texture: the words of the version's texels, and its size
            out->count = uint32_t(texel_words(r.r8, valid));
            out->words = 1;
            out->width = valid ? r.version_width : 0;
            out->height = valid ? r.version_height : 0;
        } else if (r.per_word > 1) {   // narrow elements: their words, and their count
            out->count = (valid + r.per_word - 1) / r.per_word;
            out->words = 1;
            out->elements = valid;
            out->narrow = 1;
        }
        out->byte_size = uint64_t(out->count) * r.stride;
        return CALIPER_PRODUCER_OK;
    }
    return fail(error, CALIPER_PRODUCER_REFUSED, kUnknownResource,
                std::string("The program ") + p->id + " publishes no resource " + resource + ".");
}

caliper_producer_status caliper_producer_read_resource(caliper_producer* rt, uint32_t program, const char* resource,
                                                       caliper_producer_output* out, caliper_producer_error* error) {
#if defined(CALIPER_PRODUCER_VULKAN)
    (void)rt; (void)program; (void)resource;
    if (out) *out = {};
    return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kUnavailable, "Use the private resource readback interface for the Vulkan producer.");
#else
    return read_resource_info(rt, program, resource, out, error);
#endif
}

void caliper_producer_error_free(caliper_producer_error* error) {
    if (!error) return;
    std::free(error->message);
    error->message = nullptr;
}

}  // extern "C"

#if defined(CALIPER_PRODUCER_VULKAN)
namespace caliper_producer_cuda {

caliper_producer_status create(std::shared_ptr<CudaStorage> storage,
                               std::shared_ptr<caliper_gfx::VulkanDevice> device,
                               caliper_producer** out, caliper_producer_error* error) {
    if (!out) return fail(error, CALIPER_PRODUCER_ARGUMENT, kUnavailable, "The out pointer is NULL.");
    *out = nullptr;
    if (!storage || !device || storage->uuid() != device->uuid)
        return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                    "The CUDA and Vulkan device UUIDs must match.");
    if (!device->singleton_group)
        return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                    "CUDA interop needs a single-device Vulkan physical device group.");
    if (storage->luid_valid() || device->luid_valid) {
        if (!storage->luid_valid() || !device->luid_valid ||
            storage->luid() != device->luid ||
            storage->node_mask() != device->node_mask ||
            storage->node_mask() == 0 ||
            (storage->node_mask() & (storage->node_mask() - 1)) != 0)
            return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                        "The CUDA and Vulkan WDDM LUID and node mask must match.");
    }
    auto runtime = std::make_unique<caliper_producer>();
    std::string why;
    runtime->be = make_vulkan_backend(device, &why);
    if (!runtime->be)
        return fail(error, CALIPER_PRODUCER_UNSUPPORTED, kUnavailable, "The Vulkan backend could not start: " + why);
    runtime->storage = std::move(storage);
    runtime->device = std::move(device);
    runtime->created_ms = now_ms();
    *out = runtime.release();
    return CALIPER_PRODUCER_OK;
}

caliper_producer_status import_tensor(caliper_producer* rt, const char* name, const CudaTensorView& view,
                                      std::shared_ptr<void> capsule, uint32_t* handle,
                                      caliper_producer_error* error) {
    if (handle) *handle = 0;
    if (!rt || !rt->storage || !rt->device || !rt->be || !handle)
        return fail(error, CALIPER_PRODUCER_ARGUMENT, kImportRefused, "The CUDA runtime or handle pointer is absent.");
    if (rt->dead) return refuse_dead(rt, error);
    if (rt->blocked)
        return fail(error, CALIPER_PRODUCER_REFUSED, kLayerRefused, "The runtime awaits confirmed Vulkan completion.");
    auto retained = std::make_shared<CudaImport>();
    std::string why;
    if (!rt->storage->resolve(view, std::move(capsule),
                              rt->be->caps().limits.min_storage_buffer_offset_alignment,
                              retained.get(), &why))
        return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused, why);
    const auto& allocation = retained->owner->info();
    if (allocation.uuid != rt->device->uuid)
        return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused, "The tensor is on another CUDA device.");
    ExternalBuffer ext;
    VulkanBufferView view_handle{};
    if (const auto& segment = allocation.segment) {
        if (segment->device() != rt->device->device)
            return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                        "The CUDA pool belongs to another Vulkan device. Allocate the tensor in a new pool.");
        view_handle = {segment->device(), segment->buffer(), segment->size()};
        ext.kind = ExternalKind::VulkanBuffer;
        ext.handle = &view_handle;
    } else {
        ext.kind = ExternalKind::HostMemory;
        ext.handle = allocation.host_base;
    }
    ext.size = allocation.allocation_bytes;
    ext.usage = kStorage;
    ext.allow_copy = false;
    ext.transient = false;
    ext.read_only = true;
    ext.label = "training tensor";
    ext.owner = retained;
    auto imported = rt->be->import_buffer(ext);
    if (!imported.buffer || imported.route != Route::InPlace || imported.bytes_copied != 0) {
        if (imported.buffer) rt->be->release(imported.buffer);
        return fail(error, CALIPER_PRODUCER_IMPORT_REFUSED, kImportRefused,
                    "The Vulkan layer refused the CUDA tensor: " + imported.reason);
    }
    Import im;
    im.live = true;
    im.name = name ? name : "";
    im.buffer = imported.buffer;
    im.byte_offset = retained->range.byte_offset;
    im.byte_size = retained->range.logical_bytes;
    im.dtype = view.dtype;
    im.ndim = uint32_t(view.shape.size());
    for (size_t i = 0; i < view.shape.size(); ++i) im.shape[i] = view.shape[i];
    im.retained = std::move(retained);
    rt->imports.push_back(std::move(im));
    *handle = uint32_t(rt->imports.size());
    return CALIPER_PRODUCER_OK;
}

caliper_producer_status read_output(caliper_producer* rt, uint32_t program, const char* name,
                                    Output* output, caliper_producer_error* error) {
    if (!output) return fail(error, CALIPER_PRODUCER_ARGUMENT, kOutputMismatch, "The output pointer is NULL.");
    *output = {};
    if (auto status = read_output_info(rt, program, name, &output->metadata, error)) return status;
    const Prog* p = prog_of(rt, program);
    for (const OutputArray& a : p->arrays) {
        if (a.name != name) continue;
        const auto it = rt->output_owners.find(a.buffer.id);
        if (it == rt->output_owners.end())
            return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch, "The output allocation owner is absent.");
        output->owner = it->second;
        output->cuda_address = output->owner->info().cuda_base;
        return CALIPER_PRODUCER_OK;
    }
    return fail(error, CALIPER_PRODUCER_REFUSED, kOutputMismatch, "The output allocation is absent.");
}

caliper_producer_status read_resource(caliper_producer* rt, uint32_t program, const char* name,
                                      Resource* resource, caliper_producer_error* error) {
    if (!resource) return fail(error, CALIPER_PRODUCER_ARGUMENT, kUnknownResource, "The resource pointer is NULL.");
    *resource = {};
    if (auto status = read_resource_info(rt, program, name, &resource->metadata, error)) return status;
    const Prog* p = prog_of(rt, program);
    for (const ResourceSlot& r : p->resources) {
        if (r.id != name || !r.publish) continue;
        const void* data = rt->be->mapped(r.buffer);
        if (!data && resource->metadata.byte_size)
            return fail(error, CALIPER_PRODUCER_REFUSED, kUnknownResource, "The resource has no coherent host mapping.");
        resource->bytes.resize(size_t(resource->metadata.byte_size));
        if (!resource->bytes.empty()) std::memcpy(resource->bytes.data(), data, resource->bytes.size());
        return CALIPER_PRODUCER_OK;
    }
    return fail(error, CALIPER_PRODUCER_REFUSED, kUnknownResource, "The resource is not published.");
}

}  // namespace caliper_producer_cuda
#endif
