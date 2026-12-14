// The producer runtime on the Metal device (caliper_producer.h, design/gpu-programs.md): a
// shared MTLBuffer stands for a training tensor. The cases import it in place and read-only,
// compile programs through the sandbox and caliper-wgsl, run passes, read the outputs, and
// check each refusal with its code. Without a Metal device or the WGSL compiler, the cases that
// need them return early with a message.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <doctest/doctest.h>

#include "producer/caliper_producer.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

// A test double of a Metal device, at the device argument of caliper_producer_create(): its
// command queue gives command buffers whose completion can report an error, as when a driver
// ends a command buffer after a GPU fault. Every other message goes to the real object, and
// nothing in the library knows the double.
static int g_fail_next = 0;   // the next tracked command buffers whose completion reports an error
static long g_fail_code = MTLCommandBufferErrorPageFault;   // the MTLCommandBufferError they report

@interface CaliperFailedView : NSProxy
- (instancetype)initWithTarget:(id)target;
@end
@implementation CaliperFailedView {
    id _target;
}
- (instancetype)initWithTarget:(id)target {
    _target = target;
    return self;
}
- (id)forwardingTargetForSelector:(SEL)sel { return _target; }
- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel { return [_target methodSignatureForSelector:sel]; }
- (void)forwardInvocation:(NSInvocation*)invocation { [invocation invokeWithTarget:_target]; }
- (MTLCommandBufferStatus)status { return MTLCommandBufferStatusError; }
- (NSError*)error {
    return [NSError errorWithDomain:MTLCommandBufferErrorDomain
                               code:g_fail_code
                           userInfo:@{NSLocalizedDescriptionKey : @"an injected page fault"}];
}
@end

@interface CaliperCommandBufferDouble : NSProxy
- (instancetype)initWithTarget:(id)target;
@end
@implementation CaliperCommandBufferDouble {
    id _target;
}
- (instancetype)initWithTarget:(id)target {
    _target = target;
    return self;
}
- (id)forwardingTargetForSelector:(SEL)sel { return _target; }
- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel { return [_target methodSignatureForSelector:sel]; }
- (void)forwardInvocation:(NSInvocation*)invocation { [invocation invokeWithTarget:_target]; }
- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    const bool fail = g_fail_next > 0;
    if (fail) --g_fail_next;
    [(id<MTLCommandBuffer>)_target addCompletedHandler:^(id<MTLCommandBuffer> done) {
        block(fail ? (id<MTLCommandBuffer>)[[CaliperFailedView alloc] initWithTarget:done] : done);
    }];
}
@end

@interface CaliperQueueDouble : NSProxy
- (instancetype)initWithTarget:(id)target;
@end
@implementation CaliperQueueDouble {
    id _target;
}
- (instancetype)initWithTarget:(id)target {
    _target = target;
    return self;
}
- (id)forwardingTargetForSelector:(SEL)sel { return _target; }
- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel { return [_target methodSignatureForSelector:sel]; }
- (void)forwardInvocation:(NSInvocation*)invocation { [invocation invokeWithTarget:_target]; }
- (id<MTLCommandBuffer>)commandBuffer {
    return (id<MTLCommandBuffer>)[[CaliperCommandBufferDouble alloc] initWithTarget:[(id<MTLCommandQueue>)_target commandBuffer]];
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
    return (id<MTLCommandBuffer>)[[CaliperCommandBufferDouble alloc]
        initWithTarget:[(id<MTLCommandQueue>)_target commandBufferWithUnretainedReferences]];
}
@end

@interface CaliperDeviceDouble : NSProxy
- (instancetype)initWithTarget:(id)target;
@end
@implementation CaliperDeviceDouble {
    id _target;
}
- (instancetype)initWithTarget:(id)target {
    _target = target;
    return self;
}
- (id)forwardingTargetForSelector:(SEL)sel { return _target; }
- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel { return [_target methodSignatureForSelector:sel]; }
- (void)forwardInvocation:(NSInvocation*)invocation { [invocation invokeWithTarget:_target]; }
- (BOOL)conformsToProtocol:(Protocol*)protocol { return [_target conformsToProtocol:protocol]; }
- (id<MTLCommandQueue>)newCommandQueue {
    return (id<MTLCommandQueue>)[[CaliperQueueDouble alloc] initWithTarget:[(id<MTLDevice>)_target newCommandQueue]];
}
@end

namespace {

constexpr uint32_t kRows = 4, kCols = 8;

// One point for each row of w: x the row, y the row's norm, z the step of the frame uniform.
const char* kRowNorms = R"(struct CaliperFrame { step: u32, pass_index: u32, max_count: u32, width: u32,
                         height: u32, time_s: f32, every: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> count: atomic<u32>;
@group(0) @binding(3) var<uniform> caliper: CaliperFrame;
@compute @workgroup_size(64)
fn run(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    if (row >= 4u) { return; }
    var s = 0.0;
    for (var c = 0u; c < 8u; c++) { let v = w[row * 8u + c]; s += v * v; }
    let i = atomicAdd(&count, 1u);
    positions[i * 3u] = f32(row);
    positions[i * 3u + 1u] = sqrt(s);
    positions[i * 3u + 2u] = f32(caliper.step);
}
)";

struct Fixture {
    id<MTLDevice> device = nil;
    id<MTLBuffer> tensor = nil;
    caliper_producer* rt = nullptr;
    uint32_t w = 0;

    Fixture() {
        device = MTLCreateSystemDefaultDevice();
        if (device == nil) return;
        tensor = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        fill(1.0f);
        caliper_producer_error e{};
        REQUIRE(caliper_producer_create(nullptr, &rt, &e) == CALIPER_PRODUCER_OK);
        caliper_producer_tensor t = desc_of(0, kRows * kCols * 4);
        REQUIRE(caliper_producer_import(rt, &t, &w, &e) == CALIPER_PRODUCER_OK);
        CHECK(w != 0);
        caliper_producer_error_free(&e);
    }
    ~Fixture() { caliper_producer_destroy(rt); }

    // Row r holds r + scale in each column, thus its norm is (r + scale) * sqrt(8).
    void fill(float scale) {
        auto* f = static_cast<float*>([tensor contents]);
        for (uint32_t r = 0; r < kRows; ++r)
            for (uint32_t c = 0; c < kCols; ++c) f[r * kCols + c] = float(r) + scale;
    }
    caliper_producer_tensor desc_of(uint64_t offset, uint64_t bytes) const {
        caliper_producer_tensor t{};
        t.name = "layers.0.weight";
        t.buffer = (__bridge void*)tensor;
        t.byte_offset = offset;
        t.byte_size = bytes;
        t.dtype = CALIPER_PRODUCER_F32;
        t.ndim = 2;
        t.shape[0] = kRows;
        t.shape[1] = kCols;
        return t;
    }
};

struct Desc {
    caliper_producer_input input{"w", 0};
    const char* arrays[1] = {"positions"};
    caliper_producer_program_desc d{};
    std::string src;

    Desc(const char* wgsl, uint32_t tensor) {
        src = wgsl;
        input.tensor = tensor;
        d.id = "norms";
        d.wgsl = src.c_str();
        d.wgsl_size = src.size();
        d.inputs = &input;
        d.input_count = 1;
        d.output_kind = CALIPER_PRODUCER_GEOMETRY;
        d.part = CALIPER_PRODUCER_POINTS;
        d.max_count = kRows;
        d.arrays = arrays;
        d.array_count = 1;
        d.time_limit_ms = 50.0;
        d.memory_limit_bytes = 64u << 20;
    }
    void set(const char* wgsl) {
        src = wgsl;
        d.wgsl = src.c_str();
        d.wgsl_size = src.size();
    }
};

std::string replaced(std::string s, const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    REQUIRE(at != std::string::npos);
    s.replace(at, from.size(), to);
    return s;
}

// Compiles; false when this build has no WGSL compiler (the case then ends).
bool compile_or_skip(caliper_producer* rt, const caliper_producer_program_desc& d, uint32_t* h,
                     caliper_producer_error* e) {
    const caliper_producer_status s = caliper_producer_compile(rt, &d, h, e);
    if (s == CALIPER_PRODUCER_UNSUPPORTED && e->code && std::string(e->code) == "program.compiler_unavailable") {
        MESSAGE("no WGSL compiler in this build: ", e->message);
        return false;
    }
    if (s != CALIPER_PRODUCER_OK) {
        const std::string why = std::string(e->code ? e->code : "") + ": " + (e->message ? e->message : "");
        FAIL_CHECK(why);
    }
    return s == CALIPER_PRODUCER_OK;
}

caliper_producer_status compile_code(caliper_producer* rt, const caliper_producer_program_desc& d, std::string* code,
                                     uint32_t* line = nullptr) {
    uint32_t h = 0;
    caliper_producer_error e{};
    const caliper_producer_status s = caliper_producer_compile(rt, &d, &h, &e);
    *code = e.code ? e.code : "";
    if (line) *line = e.line;
    if (s == CALIPER_PRODUCER_OK) CHECK(h != 0);
    else CHECK(h == 0);
    caliper_producer_error_free(&e);
    return s;
}

}  // namespace

TEST_CASE("the runtime imports a tensor in place, runs a geometry pass and reads its output") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    Desc d(kRowNorms, f.w);
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d.d, &prog, &e)) { caliper_producer_error_free(&e); return; }

    caliper_producer_frame frame{7, 0.5, 3};
    caliper_producer_pass pass{};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    CHECK(pass.ran == 1);
    CHECK(pass.stopped == 0);
    CHECK(pass.wall_ms >= 0);

    caliper_producer_output out{};
    REQUIRE(caliper_producer_read_output(f.rt, prog, "positions", &out, &e) == CALIPER_PRODUCER_OK);
    REQUIRE(out.buffer != nullptr);
    CHECK(out.count == kRows);
    CHECK(out.words == 3);
    CHECK(out.byte_size == kRows * 12);
    auto check_norms = [&](float scale, float step) {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)out.buffer;
        const float* p = static_cast<const float*>([b contents]);
        std::vector<bool> seen(kRows, false);
        for (uint32_t i = 0; i < out.count; ++i) {
            const auto row = uint32_t(p[i * 3]);
            REQUIRE(row < kRows);
            seen[row] = true;
            // Metal Shading Language spec Table 7.3: f32 sqrt <= 3 ULP, plus f32 sum and multiply rounding.
            CHECK(p[i * 3 + 1] == doctest::Approx((float(row) + scale) * std::sqrt(8.0f)).epsilon(8 * FLT_EPSILON));
            CHECK(p[i * 3 + 2] == step);
        }
        for (bool s : seen) CHECK(s);
    };
    check_norms(1.0f, 7.0f);

    // The script changes the tensor in place: the same import reads the new values.
    f.fill(2.0f);
    frame.step = 8;
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    REQUIRE(caliper_producer_read_output(f.rt, prog, "positions", &out, &e) == CALIPER_PRODUCER_OK);
    check_norms(2.0f, 8.0f);

    caliper_producer_program_status st{};
    REQUIRE(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_OK);
    CHECK(st.state == CALIPER_PRODUCER_RUNNING);
    CHECK(st.runs == 2);
    CHECK(st.last_step == 8);
    CHECK(st.memory_bytes == kRows * 12 + 4 + kRows * kCols * 4);
    CHECK(st.stop_code == nullptr);

    CHECK(caliper_producer_read_output(f.rt, prog, "colors", &out, &e) == CALIPER_PRODUCER_ARGUMENT);
    caliper_producer_remove(f.rt, prog);
    CHECK(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_ARGUMENT);
    caliper_producer_error_free(&e);
}

TEST_CASE("an input bound again to new storage of the same size runs without a compile") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    // A prepare compiles the source ahead; the compile then takes its library.
    caliper_producer_error e{};
    const caliper_producer_status prepared = caliper_producer_prepare(nullptr, kRowNorms, std::strlen(kRowNorms), nullptr, &e);
    caliper_producer_error_free(&e);
    Desc d(kRowNorms, f.w);
    uint32_t prog = 0;
    if (!compile_or_skip(f.rt, d.d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    CHECK(prepared == CALIPER_PRODUCER_OK);
    caliper_producer_frame frame{1, 0.0, 1};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);

    // The gradient's new storage: rows of r + 5.
    id<MTLBuffer> moved = [f.device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    auto* m = static_cast<float*>([moved contents]);
    for (uint32_t r = 0; r < kRows; ++r)
        for (uint32_t c = 0; c < kCols; ++c) m[r * kCols + c] = float(r) + 5.0f;
    caliper_producer_tensor t = f.desc_of(0, kRows * kCols * 4);
    t.buffer = (__bridge void*)moved;
    uint32_t h = 0;
    REQUIRE(caliper_producer_import(f.rt, &t, &h, &e) == CALIPER_PRODUCER_OK);
    REQUIRE(caliper_producer_rebind(f.rt, prog, f.w, h, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_release(f.rt, f.w);   // the old storage goes; the program no longer binds it
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_program_status st{};
    REQUIRE(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_OK);
    CHECK(st.state == CALIPER_PRODUCER_RUNNING);
    CHECK(st.runs == 2);   // the same program: its count goes on
    caliper_producer_output out{};
    REQUIRE(caliper_producer_read_output(f.rt, prog, "positions", &out, &e) == CALIPER_PRODUCER_OK);
    REQUIRE(out.count == kRows);
    const float* p = static_cast<const float*>([(__bridge id<MTLBuffer>)out.buffer contents]);
    // Metal Shading Language spec Table 7.3: f32 sqrt <= 3 ULP, plus f32 sum and multiply rounding.
    for (uint32_t i = 0; i < kRows; ++i)
        CHECK(p[i * 3 + 1] == doctest::Approx((p[i * 3] + 5.0f) * std::sqrt(8.0f)).epsilon(8 * FLT_EPSILON));

    // Another size needs a compile: refused, and the program keeps its binding.
    t.byte_size = 64;
    uint32_t small = 0;
    REQUIRE(caliper_producer_import(f.rt, &t, &small, &e) == CALIPER_PRODUCER_OK);
    CHECK(caliper_producer_rebind(f.rt, prog, h, small, &e) == CALIPER_PRODUCER_REFUSED);
    REQUIRE(e.code);
    CHECK(std::string(e.code) == "program.import_refused");
    caliper_producer_error_free(&e);
    CHECK(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_error_free(&e);
}

TEST_CASE("a pixels program writes its packed RGBA8 image") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    Desc d(R"(@group(0) @binding(0) var<storage, read_write> pixels: array<u32>;
@compute @workgroup_size(8, 8)
fn run(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 4u || id.y >= 2u) { return; }
    pixels[id.y * 4u + id.x] = pack4x8unorm(vec4<f32>(f32(id.x) / 3.0, f32(id.y), 0.0, 1.0));
}
)", f.w);
    d.d.input_count = 0;
    d.d.output_kind = CALIPER_PRODUCER_PIXELS;
    d.d.width = 4;
    d.d.height = 2;
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d.d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 1};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_output out{};
    REQUIRE(caliper_producer_read_output(f.rt, prog, "pixels", &out, &e) == CALIPER_PRODUCER_OK);
    CHECK(out.count == 8);
    CHECK(out.byte_size == 32);
    const uint32_t* px = static_cast<const uint32_t*>([(__bridge id<MTLBuffer>)out.buffer contents]);
    CHECK(px[0] == 0xFF000000u);       // x 0, y 0: black, opaque
    CHECK(px[7] == 0xFF00FFFFu);       // x 3, y 1: red and green, opaque (R in the low byte)
    caliper_producer_error_free(&e);
}

// A store far outside the output values, at an index the script gives through the input aim:
// the index that, without bounds checks, lands in the tensor guard, which the pass also binds.
const char* kFarStore = R"(@group(0) @binding(0) var<storage, read> aim: array<i32>;
@group(0) @binding(1) var<storage, read> guard: array<f32>;
@group(0) @binding(2) var<storage, read_write> positions: array<f32>;
@group(0) @binding(3) var<storage, read_write> values: array<f32>;
@group(0) @binding(4) var<storage, read_write> count: atomic<u32>;
@compute @workgroup_size(64)
fn run(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 4u) { return; }
    let i = atomicAdd(&count, 1u);
    positions[i * 3u] = f32(id.x);
    positions[i * 3u + 1u] = guard[0];
    positions[i * 3u + 2u] = 0.0;
    values[i] = f32(id.x) + 10.0;
    if (id.x == 0u) {
        values[aim[0]] = 12345.0;
        values[u32(aim[0]) + 4000000000u] = 12345.0;
    }
}
)";

TEST_CASE("a store far outside an output leaves a tensor after it and the rest of the output unchanged") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    constexpr float kSentinel = 7.0f;
    id<MTLBuffer> aim = [f.device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> guard = [f.device newBufferWithLength:65536 options:MTLResourceStorageModeShared];
    auto* g = static_cast<float*>([guard contents]);
    for (size_t i = 0; i < 65536 / 4; ++i) g[i] = kSentinel;
    std::memset([aim contents], 0, 4096);
    auto import = [&](id<MTLBuffer> b, const char* name, uint64_t bytes, uint32_t dtype) {
        caliper_producer_tensor t{};
        t.name = name;
        t.buffer = (__bridge void*)b;
        t.byte_size = bytes;
        t.dtype = dtype;
        t.ndim = 1;
        t.shape[0] = int64_t(bytes / 4);
        uint32_t h = 0;
        caliper_producer_error e{};
        REQUIRE(caliper_producer_import(f.rt, &t, &h, &e) == CALIPER_PRODUCER_OK);
        return h;
    };
    const uint32_t aim_h = import(aim, "aim", 16, CALIPER_PRODUCER_I32);
    const uint32_t guard_h = import(guard, "guard", 65536, CALIPER_PRODUCER_F32);

    caliper_producer_input inputs[2] = {{"aim", aim_h}, {"guard", guard_h}};
    const char* arrays[2] = {"positions", "values"};
    Desc d(kFarStore, 0);
    d.d.inputs = inputs;
    d.d.input_count = 2;
    d.d.arrays = arrays;
    d.d.array_count = 2;
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d.d, &prog, &e)) { caliper_producer_error_free(&e); return; }

    // The index from values' first element to the middle of guard, in elements of 4 bytes.
    caliper_producer_output out{};
    REQUIRE(caliper_producer_read_output(f.rt, prog, "values", &out, &e) == CALIPER_PRODUCER_OK);
    id<MTLBuffer> values = (__bridge id<MTLBuffer>)out.buffer;
    const int64_t delta = int64_t(guard.gpuAddress + 32768) - int64_t(values.gpuAddress);
    REQUIRE(delta % 4 == 0);
    if (delta / 4 > INT32_MAX || delta / 4 < INT32_MIN) {
        MESSAGE("guard is more than 8 GiB from the output: the case cannot aim at it");
        return;
    }
    static_cast<int32_t*>([aim contents])[0] = int32_t(delta / 4);
    MESSAGE("the store aims ", delta, " bytes from the output's first element");

    caliper_producer_frame frame{1, 0.0, 1};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    size_t changed = 0;
    for (size_t i = 0; i < 65536 / 4; ++i) changed += g[i] != kSentinel;
    CHECK(changed == 0);
    REQUIRE(caliper_producer_read_output(f.rt, prog, "values", &out, &e) == CALIPER_PRODUCER_OK);
    REQUIRE(out.count == 4);
    const float* v = static_cast<const float*>([values contents]);
    std::vector<bool> seen(4, false);
    for (uint32_t i = 0; i < 4; ++i) {
        const float x = v[i] - 10.0f;
        REQUIRE((x >= 0.0f && x < 4.0f));
        seen[size_t(x)] = true;
    }
    for (bool s : seen) CHECK(s);
    REQUIRE(caliper_producer_read_output(f.rt, prog, "positions", &out, &e) == CALIPER_PRODUCER_OK);
    const float* pos = static_cast<const float*>([(__bridge id<MTLBuffer>)out.buffer contents]);
    for (uint32_t i = 0; i < 4; ++i) CHECK(pos[i * 3 + 1] == kSentinel);
    caliper_producer_error_free(&e);
}

TEST_CASE("a load far past an input reads zero, not the next tensor in the same storage") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    // The import w covers bytes 0 to 127 of the storage; another tensor fills the rest of it.
    auto* t = static_cast<float*>([f.tensor contents]);
    for (size_t i = kRows * kCols; i < 4096 / 4; ++i) t[i] = 9.0f;
    Desc d(R"(@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> count: atomic<u32>;
@compute @workgroup_size(64)
fn run(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 4u) { return; }
    let i = atomicAdd(&count, 1u);
    positions[i * 3u] = f32(id.x);
    positions[i * 3u + 1u] = w[id.x * 8u];
    positions[i * 3u + 2u] = w[200u + id.x];
}
)", f.w);
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d.d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 1};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_output out{};
    REQUIRE(caliper_producer_read_output(f.rt, prog, "positions", &out, &e) == CALIPER_PRODUCER_OK);
    REQUIRE(out.count == 4);
    const float* p = static_cast<const float*>([(__bridge id<MTLBuffer>)out.buffer contents]);
    for (uint32_t i = 0; i < 4; ++i) {
        const auto row = uint32_t(p[i * 3]);
        CHECK(p[i * 3 + 1] == float(row) + 1.0f);   // in range: the row's first column, row + 1
        CHECK(p[i * 3 + 2] == 0.0f);                // out of range: zero, not 9
    }
    caliper_producer_error_free(&e);
}

TEST_CASE("the read-only rule refuses an input declared read_write and a store to a read input") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    Desc d(kRowNorms, f.w);
    uint32_t probe = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d.d, &probe, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_remove(f.rt, probe);
    caliper_producer_error_free(&e);

    std::string code;
    d.set(replaced(kRowNorms, "var<storage, read> w", "var<storage, read_write> w").c_str());
    CHECK(compile_code(f.rt, d.d, &code) == CALIPER_PRODUCER_REFUSED);
    CHECK(code == "program.writes_input");

    // Naga refuses a store to var<storage, read>, with the line of the store.
    d.set(replaced(kRowNorms, "let i = atomicAdd", "w[row] = 0.0;\n    let i = atomicAdd").c_str());
    uint32_t line = 0;
    CHECK(compile_code(f.rt, d.d, &code, &line) == CALIPER_PRODUCER_REFUSED);
    CHECK(code == "program.compile_failed");
    CHECK(line == 13);
}

TEST_CASE("the binder refuses undeclared bindings, missing outputs, unknown inputs and the memory budget") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    Desc d(kRowNorms, f.w);
    uint32_t probe = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d.d, &probe, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_error_free(&e);
    std::string code;

    std::string other = replaced(kRowNorms, "@compute",
                                 "@group(1) @binding(0) var<storage, read_write> other: array<f32>;\n@compute");
    other = replaced(other, "positions[i * 3u] = f32(row);", "positions[i * 3u] = f32(row);\n    other[0] = 1.0;");
    d.set(other.c_str());
    CHECK(compile_code(f.rt, d.d, &code) == CALIPER_PRODUCER_REFUSED);
    CHECK(code == "program.binding_undeclared");

    d.set(replaced(kRowNorms, "let i = atomicAdd(&count, 1u);", "let i = row;").c_str());
    CHECK(compile_code(f.rt, d.d, &code) == CALIPER_PRODUCER_REFUSED);
    CHECK(code == "program.output_mismatch");

    d.set(kRowNorms);
    d.input.tensor = 99;
    CHECK(compile_code(f.rt, d.d, &code) == CALIPER_PRODUCER_REFUSED);
    CHECK(code == "program.unknown_input");

    d.input.tensor = f.w;
    d.d.memory_limit_bytes = 64;   // 48 + 4 bytes of outputs and 128 of the tensor
    CHECK(compile_code(f.rt, d.d, &code) == CALIPER_PRODUCER_OVER_BUDGET);
    CHECK(code == "program.over_memory");

    d.d.memory_limit_bytes = 64u << 20;
    d.d.max_count = 2000000;
    CHECK(compile_code(f.rt, d.d, &code) == CALIPER_PRODUCER_REFUSED);
    CHECK(code == "program.over_limits");
}

TEST_CASE("an import that cannot be in place is refused, never copied") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    caliper_producer_error e{};
    uint32_t h = 0;
    caliper_producer_tensor t = f.desc_of(0, 8192);   // longer than its buffer
    CHECK(caliper_producer_import(f.rt, &t, &h, &e) == CALIPER_PRODUCER_IMPORT_REFUSED);
    CHECK(std::string(e.code) == "program.import_refused");
    caliper_producer_error_free(&e);
    t = f.desc_of(4, 64);                              // not at the storage offset alignment
    CHECK(caliper_producer_import(f.rt, &t, &h, &e) == CALIPER_PRODUCER_IMPORT_REFUSED);
    caliper_producer_error_free(&e);
    NSObject* other = [NSObject new];
    t = f.desc_of(0, 64);
    t.buffer = (__bridge void*)other;                  // not an MTLBuffer
    CHECK(caliper_producer_import(f.rt, &t, &h, &e) == CALIPER_PRODUCER_IMPORT_REFUSED);
    CHECK(h == 0);
    caliper_producer_error_free(&e);
}

TEST_CASE("a pass whose command buffer ends with an error is not a run, and the program runs again at its next pass") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    id<MTLDevice> device = (id<MTLDevice>)[[CaliperDeviceDouble alloc] initWithTarget:f.device];
    caliper_producer* rt = nullptr;
    caliper_producer_error e{};
    REQUIRE(caliper_producer_create((__bridge void*)device, &rt, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_tensor t = f.desc_of(0, kRows * kCols * 4);
    uint32_t w = 0;
    REQUIRE(caliper_producer_import(rt, &t, &w, &e) == CALIPER_PRODUCER_OK);
    Desc d(kRowNorms, w);
    uint32_t prog = 0;
    if (!compile_or_skip(rt, d.d, &prog, &e)) {
        caliper_producer_error_free(&e);
        caliper_producer_destroy(rt);
        return;
    }
    caliper_producer_frame frame{1, 0.0, 1};
    caliper_producer_pass pass{};
    REQUIRE(caliper_producer_run(rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    CHECK(pass.ran == 1);

    g_fail_next = 1;   // the command buffer of the next pass ends with an error
    frame.step = 2;
    REQUIRE(caliper_producer_run(rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    CHECK(g_fail_next == 0);
    CHECK(pass.ran == 0);   // a failed pass is not a run
    CHECK(pass.failed == 1);
    CHECK(pass.stopped == 0);
    caliper_producer_program_status st{};
    REQUIRE(caliper_producer_read_status(rt, prog, &st) == CALIPER_PRODUCER_OK);
    CHECK(st.state == CALIPER_PRODUCER_RUNNING);
    CHECK(st.runs == 1);
    CHECK(st.last_step == 1);
    CHECK(st.last_pass_ms < 0);
    CHECK(st.failed_passes == 1);
    REQUIRE(st.last_failure);
    const std::string failure = st.last_failure;
    MESSAGE("the failed pass: ", failure);
    CHECK(failure.find("norms") != std::string::npos);                        // the program
    CHECK(failure.find("MTLCommandBufferErrorDomain") != std::string::npos);  // the domain
    CHECK(failure.find(" " + std::to_string((long)MTLCommandBufferErrorPageFault) + ":") != std::string::npos);
    CHECK(failure.find("an injected page fault") != std::string::npos);       // the driver's text
    CHECK(failure.find("runs again at its next pass") != std::string::npos);

    caliper_producer_output rejected{};
    CHECK(caliper_producer_read_output(rt, prog, "positions", &rejected, &e) == CALIPER_PRODUCER_REFUSED);
    REQUIRE(e.code);
    CHECK(std::string(e.code) == "program.pass_failed");
    CHECK(rejected.buffer == nullptr);
    caliper_producer_error_free(&e);

    frame.step = 3;   // the next pass runs
    REQUIRE(caliper_producer_run(rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    CHECK(pass.ran == 1);
    CHECK(pass.failed == 0);
    REQUIRE(caliper_producer_read_status(rt, prog, &st) == CALIPER_PRODUCER_OK);
    CHECK(st.state == CALIPER_PRODUCER_RUNNING);
    CHECK(st.runs == 2);
    CHECK(st.last_step == 3);
    CHECK(st.last_pass_ms >= 0);
    CHECK(st.failed_passes == 1);
    caliper_producer_output out{};
    REQUIRE(caliper_producer_read_output(rt, prog, "positions", &out, &e) == CALIPER_PRODUCER_OK);
    CHECK(out.count == kRows);   // the next pass's output is whole
    caliper_producer_destroy(rt);
}

TEST_CASE("a command buffer that loses the device stops every program with program.device_lost") {
    // The two MTLCommandBufferError codes of a lost device in Metal's headers: access revoked (4),
    // and device removed (11), which cannot occur on Apple Silicon.
    for (const long code : {long(MTLCommandBufferErrorAccessRevoked), 11L}) {
        CAPTURE(code);
        Fixture f;
        if (f.device == nil) { MESSAGE("no Metal device"); return; }
        id<MTLDevice> device = (id<MTLDevice>)[[CaliperDeviceDouble alloc] initWithTarget:f.device];
        caliper_producer* rt = nullptr;
        caliper_producer_error e{};
        REQUIRE(caliper_producer_create((__bridge void*)device, &rt, &e) == CALIPER_PRODUCER_OK);
        caliper_producer_tensor t = f.desc_of(0, kRows * kCols * 4);
        uint32_t w = 0;
        REQUIRE(caliper_producer_import(rt, &t, &w, &e) == CALIPER_PRODUCER_OK);
        Desc d(kRowNorms, w);
        uint32_t prog = 0;
        if (!compile_or_skip(rt, d.d, &prog, &e)) {
            caliper_producer_error_free(&e);
            caliper_producer_destroy(rt);
            return;
        }
        d.d.id = "norms2";
        uint32_t other = 0;
        REQUIRE(caliper_producer_compile(rt, &d.d, &other, &e) == CALIPER_PRODUCER_OK);
        caliper_producer_frame frame{1, 0.0, 1};
        caliper_producer_pass pass{};
        g_fail_code = code;
        g_fail_next = 1;
        CHECK(caliper_producer_run(rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_DEVICE_LOST);
        g_fail_code = MTLCommandBufferErrorPageFault;
        REQUIRE(e.code);
        CHECK(std::string(e.code) == "program.device_lost");
        REQUIRE(e.message);
        const std::string text = e.message;
        MESSAGE("the lost device: ", text);
        CHECK(text.find("lost") != std::string::npos);
        CHECK(text.find("MTLCommandBufferErrorDomain " + std::to_string(code) + ":") != std::string::npos);
        caliper_producer_error_free(&e);
        for (const uint32_t h : {prog, other}) {   // every program stopped
            caliper_producer_program_status st{};
            REQUIRE(caliper_producer_read_status(rt, h, &st) == CALIPER_PRODUCER_OK);
            CHECK(st.state == CALIPER_PRODUCER_STOPPED);
            REQUIRE(st.stop_code);
            CHECK(std::string(st.stop_code) == "program.device_lost");
        }
        // The runtime is lost: a later call answers the same code, and a new runtime is needed.
        CHECK(caliper_producer_run(rt, &other, 1, &frame, &pass, &e) == CALIPER_PRODUCER_DEVICE_LOST);
        caliper_producer_error_free(&e);
        caliper_producer_destroy(rt);
    }
}

TEST_CASE("a program without a stated time limit compiles with 0 and is never stopped for slow passes") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    const std::string slow = replaced(kRowNorms, "c < 8u; c++) { let v = w[row * 8u + c];",
                                      "c < 200000u; c++) { let v = w[row * 8u + c % 8u];");
    Desc d(slow.c_str(), f.w);
    d.d.time_limit_ms = 0.0;   // the program states no limits.time_ms: no wish
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d.d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 1};
    caliper_producer_pass pass{};
    for (int i = 0; i < 5; ++i) {
        REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
        CHECK(pass.ran == 1);
    }
    caliper_producer_program_status st{};
    REQUIRE(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_OK);
    CHECK(st.state == CALIPER_PRODUCER_RUNNING);
    CHECK(st.runs == 5);
    CHECK(st.stop_code == nullptr);
}

TEST_CASE("a program over its time limit keeps running") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    // A long loop over the row, thus every pass is over the sandbox's least limit of 0.01 ms.
    const std::string slow = replaced(kRowNorms, "c < 8u; c++) { let v = w[row * 8u + c];",
                                      "c < 200000u; c++) { let v = w[row * 8u + c % 8u];");
    Desc d(slow.c_str(), f.w);
    d.d.time_limit_ms = 0.01;
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d.d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 1};
    caliper_producer_pass pass{};
    for (int i = 0; i < 3; ++i) REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    CHECK(pass.stopped == 0);   // over its time limit on 3 passes: it keeps running (the library lowers its rate)
    caliper_producer_program_status st{};
    REQUIRE(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_OK);
    CHECK(st.state == CALIPER_PRODUCER_RUNNING);
    CHECK(st.runs == 3);
    CHECK(st.stop_code == nullptr);
    CHECK(st.last_pass_ms > d.d.time_limit_ms);
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    CHECK(pass.ran == 1);       // a fourth pass runs

}

TEST_CASE("a long pass is waited for until the GPU ends it") {
    using clock = std::chrono::steady_clock;
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    // One invocation that loops w[1] times: the case calibrates the count so that the pass lasts
    // about 450 ms, longer than the old wait of max(100 ms, 10 x 1 ms).
    Desc d(R"(@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> count: atomic<u32>;
@compute @workgroup_size(1)
fn run(@builtin(global_invocation_id) id: vec3<u32>) {
    var s = w[0];
    let n = u32(w[1]);
    for (var k = 0u; k < n; k++) { s = s * 0.999999 + w[k % 8u]; }
    let i = atomicAdd(&count, 1u);
    positions[i * 3u] = s;
    positions[i * 3u + 1u] = 0.0;
    positions[i * 3u + 2u] = 0.0;
}
)", f.w);
    d.d.max_count = 1;
    d.d.time_limit_ms = 1.0;
    d.d.workgroups[0] = d.d.workgroups[1] = d.d.workgroups[2] = 1;
    constexpr uint32_t kShortN = 100000u;
    constexpr uint32_t kMidMinN = 400000u;
    constexpr uint32_t kMidMaxN = 50000000u;
    constexpr uint32_t kLongMaxN = 3000000000u;
    auto* w = static_cast<float*>([f.tensor contents]);
    w[1] = static_cast<float>(kShortN);
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d.d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    // Single-pass synchronous GPU timing contract (src/host/producer/producer.mm:1609-1641,1677-1680
    // and src/host/gfx/core.cpp:156-163): caliper_producer_run waits for GPU completion and records
    // the GPU pass duration on the first pass.
    caliper_producer_frame frame{1, 0.0, 1};
    caliper_producer_pass cal_pass{};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &cal_pass, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_program_status st{};
    REQUIRE(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_OK);
    CHECK(cal_pass.ran == 1);
    REQUIRE(st.runs == 1);
    REQUIRE(st.last_pass_ms > 0.0);
    CHECK(cal_pass.gpu_ms == st.last_pass_ms);
    CHECK(cal_pass.wall_ms >= st.last_pass_ms);

    // Stage 1: complete 3 short warmup passes and keep the minimum GPU time so brief contention
    // does not inflate the baseline.
    double t_short = st.last_pass_ms;
    for (int64_t step = 2; step <= 3; ++step) {
        frame.step = step;
        REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &cal_pass, &e) == CALIPER_PRODUCER_OK);
        REQUIRE(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_OK);
        CHECK(cal_pass.ran == 1);
        REQUIRE(st.runs == static_cast<uint64_t>(step));
        REQUIRE(st.last_pass_ms > 0.0);
        CHECK(cal_pass.gpu_ms == st.last_pass_ms);
        CHECK(cal_pass.wall_ms >= st.last_pass_ms);
        t_short = std::min(t_short, st.last_pass_ms);
    }

    // Stage 2: run 2 warm intermediate (~40 ms) passes so GPU clocks boost and settle, then
    // re-measure kShortN while boosted so cold Stage 1 clocks cannot collapse the marginal slope.
    const uint32_t raw_mid_n = static_cast<uint32_t>(std::clamp(
        std::ceil(static_cast<double>(kShortN) * 40.0 / std::max(t_short, 1e-3)),
        static_cast<double>(kMidMinN), static_cast<double>(kMidMaxN)));
    w[1] = static_cast<float>(raw_mid_n);
    const uint32_t n_mid = static_cast<uint32_t>(w[1]);
    double t_mid = 0.0;
    for (int64_t step = 4; step <= 5; ++step) {
        frame.step = step;
        REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &cal_pass, &e) == CALIPER_PRODUCER_OK);
        REQUIRE(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_OK);
        CHECK(cal_pass.ran == 1);
        REQUIRE(st.runs == static_cast<uint64_t>(step));
        REQUIRE(st.last_pass_ms > 0.0);
        CHECK(cal_pass.gpu_ms == st.last_pass_ms);
        CHECK(cal_pass.wall_ms >= st.last_pass_ms);
        t_mid = (step == 4) ? st.last_pass_ms : std::min(t_mid, st.last_pass_ms);
    }

    w[1] = static_cast<float>(kShortN);
    frame.step = 6;
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &cal_pass, &e) == CALIPER_PRODUCER_OK);
    REQUIRE(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_OK);
    CHECK(cal_pass.ran == 1);
    REQUIRE(st.runs == 6);
    REQUIRE(st.last_pass_ms > 0.0);
    CHECK(cal_pass.gpu_ms == st.last_pass_ms);
    CHECK(cal_pass.wall_ms >= st.last_pass_ms);
    const double t_warm_short = st.last_pass_ms;
    const double t_base = std::min(t_short, t_warm_short);

    const double avg_slope = std::max(t_mid, 0.05) / static_cast<double>(n_mid);
    const double raw_slope = (n_mid > kShortN && t_mid > t_base + 1.0)
                                 ? (t_mid - t_base) / static_cast<double>(n_mid - kShortN)
                                 : avg_slope;
    const double slope = std::max(0.5 * avg_slope, raw_slope);
    const double raw_long = static_cast<double>(n_mid) + std::ceil(std::max(0.0, 450.0 - t_mid) / slope);
    const uint32_t n_long = static_cast<uint32_t>(std::clamp(
        raw_long, static_cast<double>(n_mid), static_cast<double>(kLongMaxN)));
    w[1] = static_cast<float>(n_long);
    MESSAGE("calibration: ", kShortN, " iterations=", t_short, " ms (warm=", t_warm_short, " ms, base=", t_base,
            " ms), ", n_mid, " iterations=", t_mid, " ms; the long pass runs ", w[1], " of them");

    frame.step = 7;
    caliper_producer_pass pass{};
    const auto t0 = clock::now();
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    const double waited_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    CHECK(pass.ran == 1);
    REQUIRE(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_OK);
    MESSAGE("the long pass took ", st.last_pass_ms, " ms of GPU time; the run waited ", waited_ms, " ms");
    CHECK(st.state == CALIPER_PRODUCER_RUNNING);
    CHECK(st.runs == 7);
    CHECK(st.stop_code == nullptr);
    CHECK(st.last_pass_ms >= 300.0);
    CHECK(pass.wall_ms >= st.last_pass_ms);
    caliper_producer_destroy(f.rt);
    f.rt = nullptr;
    CHECK(caliper_producer_reaping() == 0);   // nothing of it still runs on the GPU
}

// ---- helpers for the operator cases (test_producer_operators.cpp), which are plain C++

// A shared MTLBuffer of `bytes` on the system device, retained for the caller, and its
// contents; null without a Metal device. Free it with caliper_test_release_buffer().
void* caliper_test_shared_buffer(size_t bytes, void** contents) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) return nullptr;
    id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b == nil) return nullptr;
    if (contents) *contents = [b contents];
    return (__bridge_retained void*)b;
}

// The contents of a buffer that caliper_producer_read_output() gave.
const void* caliper_test_buffer_contents(void* buffer) {
    return buffer ? [(__bridge id<MTLBuffer>)buffer contents] : nullptr;
}

void caliper_test_release_buffer(void* buffer) {
    if (buffer) (void)(__bridge_transfer id<MTLBuffer>)buffer;
}
