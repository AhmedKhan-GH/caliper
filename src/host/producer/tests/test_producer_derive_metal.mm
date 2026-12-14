// The derive half of a piece in the producer runtime on the Metal device
// (caliper_producer_derive.h, design/programmable-graphics.md): the arcs of the plan's piece
// over a fixed tensor, several passes in order with kept contents, clears and counters, the
// rules of one-pass programs for every pass (read-only tensors, bounds checks, sizes bounded
// before allocation, the pass time that sets the rate, a long run waited for and the memory budget), a
// rebind, and a texture. A shared MTLBuffer stands for the training tensors. Without a Metal
// device or the WGSL compiler, the cases return early with a message.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <doctest/doctest.h>

#include "producer/caliper_producer.h"
#include "producer/caliper_producer_derive.h"

#if CALIPER_PRODUCER_HAVE_LIB_MODULES
#include <caliper_builder/programs/pieces.h>
#endif

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

constexpr uint32_t kL = 2, kH = 4, kT = 32, kP = 12, kS = 4;
constexpr uint32_t kAttn = kH * kT * kT;   // floats of one layer's weights, batch row 0

// The arcs piece of design/programmable-graphics.md, Arc Example.
const char* kArcCommon = R"(const L: u32 = 2u;
const H: u32 = 4u;
const T: u32 = 32u;
const P: u32 = 12u;
const S: u32 = 4u;

fn ring_point(layer: u32, token: u32) -> vec3<f32> {
    let a = 6.2831853 * f32(token) / f32(T);
    return vec3<f32>(cos(a), f32(layer) * 0.6, sin(a));
}
)";

const char* kArcDerive = R"(fn attn(layer: u32, head: u32, i: u32, j: u32) -> f32 {
    let k = (head * T + i) * T + j;
    if (layer == 0u) {
        return attn0[k];
    }
    return attn1[k];
}

@compute @workgroup_size(8)
fn scores(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= L * H) {
        return;
    }
    var sum = 0.0;
    for (var t = S + P; t < S + 2u * P; t = t + 1u) {
        sum = sum + attn(id.x / H, id.x % H, t, t - P + 1u);
    }
    heads[id.x] = sum / f32(P);
}

@compute @workgroup_size(64)
fn build(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= L * H * T * T) {
        return;
    }
    let j = id.x % T;
    let i = (id.x / T) % T;
    let head = (id.x / (T * T)) % H;
    let layer = id.x / (T * T * H);
    if (j >= i) {
        return;
    }
    let w = attn(layer, head, i, j);
    if (w < params.threshold) {
        return;
    }
    let slot = atomicAdd(&arcs_count, 1u);
    if (slot >= arrayLength(&arcs)) {
        return;
    }
    arcs[slot] = Arc(j, i, layer, head, w, heads[layer * H + head]);
}

@compute @workgroup_size(32)
fn place_labels(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= T) {
        return;
    }
    labels[id.x] = Label(vec4<f32>(ring_point(0u, id.x) * 1.15, 1.0), id.x);
}
)";

// The weight from token i to token j of one head, causal, in [0, 0.16].
float weight(uint32_t layer, uint32_t head, uint32_t i, uint32_t j) {
    return j <= i ? float((i * 7 + j * 13 + head * 5 + layer * 3) % 17) / 100.0f : 0.0f;
}

// A derive declaration with its strings and arrays kept alive.
struct Piece {
    std::string id = "arcs";
    std::string wgsl, common;
    std::vector<caliper_producer_input> inputs;
    std::vector<const char*> input_types;
    std::vector<caliper_producer_resource_desc> resources;
    std::vector<std::vector<const char*>> fields;
    std::vector<caliper_producer_derive_pass> passes;
    std::vector<std::vector<const char*>> writes;
    std::vector<caliper_producer_param> params;
    std::vector<const char*> param_types;
    double time_ms = 50.0;
    uint64_t memory = 64ull << 20;

    caliper_producer_resource_desc& buffer(const char* rid, const char* element, uint32_t count) {
        caliper_producer_resource_desc r{};
        r.id = rid;
        r.kind = CALIPER_PRODUCER_RESOURCE_BUFFER;
        r.element = element;
        r.count = count;
        r.publish = 1;
        resources.push_back(r);
        fields.emplace_back();
        return resources.back();
    }
    caliper_producer_resource_desc& record(const char* rid, const char* name, std::vector<const char*> f,
                                           uint32_t count) {
        caliper_producer_resource_desc& r = buffer(rid, nullptr, count);
        r.struct_name = name;
        fields.back() = std::move(f);
        return r;
    }
    void pass(const char* entry, uint32_t x, std::vector<const char*> w = {}) {
        caliper_producer_derive_pass p{};
        p.entry = entry;
        p.workgroups[0] = x;
        p.workgroups[1] = p.workgroups[2] = 1;
        passes.push_back(p);
        writes.push_back(std::move(w));
    }
    caliper_producer_derive_desc desc() {
        for (size_t i = 0; i < resources.size(); ++i) {
            resources[i].fields = fields[i].empty() ? nullptr : fields[i].data();
            resources[i].field_count = fields[i].size();
        }
        for (size_t i = 0; i < passes.size(); ++i) {
            passes[i].writes = writes[i].empty() ? nullptr : writes[i].data();
            passes[i].write_count = writes[i].size();
        }
        caliper_producer_derive_desc d{};
        d.id = id.c_str();
        d.wgsl = wgsl.c_str();
        d.wgsl_size = wgsl.size();
        d.common = common.empty() ? nullptr : common.c_str();
        d.common_size = common.size();
        d.inputs = inputs.data();
        d.input_count = inputs.size();
        d.input_types = input_types.empty() ? nullptr : input_types.data();
        d.resources = resources.data();
        d.resource_count = resources.size();
        d.passes = passes.data();
        d.pass_count = passes.size();
        d.params = params.data();
        d.param_types = param_types.data();
        d.param_count = params.size();
        d.time_limit_ms = time_ms;
        d.memory_limit_bytes = memory;
        return d;
    }
};

// Two layers of attention weights in one shared buffer, imported in place as attn0 and attn1.
struct Fixture {
    id<MTLDevice> device = nil;
    id<MTLBuffer> tensor = nil;
    caliper_producer* rt = nullptr;
    uint32_t attn[2] = {0, 0};

    Fixture() {
        device = MTLCreateSystemDefaultDevice();
        if (device == nil) return;
        tensor = [device newBufferWithLength:2 * kAttn * 4 options:MTLResourceStorageModeShared];
        auto* w = static_cast<float*>([tensor contents]);
        for (uint32_t l = 0; l < kL; ++l)
            for (uint32_t h = 0; h < kH; ++h)
                for (uint32_t i = 0; i < kT; ++i)
                    for (uint32_t j = 0; j < kT; ++j) w[l * kAttn + (h * kT + i) * kT + j] = weight(l, h, i, j);
        caliper_producer_error e{};
        REQUIRE(caliper_producer_create(nullptr, &rt, &e) == CALIPER_PRODUCER_OK);
        for (uint32_t l = 0; l < kL; ++l) {
            caliper_producer_tensor t{};
            t.name = l ? "blocks.1.attn.weights.act" : "blocks.0.attn.weights.act";
            t.buffer = (__bridge void*)tensor;
            t.byte_offset = uint64_t(l) * kAttn * 4;
            t.byte_size = uint64_t(kAttn) * 4;
            t.dtype = CALIPER_PRODUCER_F32;
            t.ndim = 4;
            t.shape[0] = 1;
            t.shape[1] = kH;
            t.shape[2] = kT;
            t.shape[3] = kT;
            REQUIRE(caliper_producer_import(rt, &t, &attn[l], &e) == CALIPER_PRODUCER_OK);
        }
        caliper_producer_error_free(&e);
    }
    ~Fixture() { caliper_producer_destroy(rt); }

    // A piece that reads attn0 (and attn1 with two inputs).
    Piece piece(const std::string& derive, int inputs = 1) const {
        Piece p;
        p.wgsl = derive;
        static const char* const kNames[2] = {"attn0", "attn1"};
        for (int i = 0; i < inputs; ++i) {
            p.inputs.push_back({kNames[i], attn[i]});
            p.input_types.push_back("f32");
        }
        return p;
    }
    Piece arcs() const {
        Piece p = piece(kArcDerive, 2);
        p.common = kArcCommon;
        p.buffer("heads", "f32", 8);
        p.record("arcs", "Arc", {"from_token: u32", "to_token: u32", "layer: u32", "head: u32", "weight: f32",
                                 "score: f32"}, 4096)
            .counted = 1;
        p.record("labels", "Label", {"position: vec4<f32>", "string: u32"}, 32);
        p.pass("scores", 1, {"heads"});
        p.pass("build", 128, {"arcs"});
        p.pass("place_labels", 1);
        p.params.push_back({"threshold", 0.05});
        p.params.push_back({"glow", 1.0});
        p.param_types = {"f32", "f32"};
        return p;
    }
};

// Compiles, or ends the case with a message when this build has no WGSL compiler.
bool compile_or_skip(caliper_producer* rt, const caliper_producer_derive_desc& d, uint32_t* prog,
                     caliper_producer_error* e) {
    const caliper_producer_status s = caliper_producer_compile_derive(rt, &d, prog, e);
    if (s == CALIPER_PRODUCER_UNSUPPORTED) {
        MESSAGE("no WGSL compiler or composer: ", e->message ? e->message : "");
        return false;
    }
    if (s != CALIPER_PRODUCER_OK) FAIL("compile_derive: ", e->code, ": ", e->message ? e->message : "");
    return true;
}

// The code of a refused compile, or "ok".
std::string refused(caliper_producer* rt, Piece& p, caliper_producer_status want = CALIPER_PRODUCER_REFUSED) {
    caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 9;
    caliper_producer_error e{};
    const caliper_producer_status s = caliper_producer_compile_derive(rt, &d, &prog, &e);
    std::string code = s == CALIPER_PRODUCER_OK ? "ok" : (e.code ? e.code : "?");
    if (s != CALIPER_PRODUCER_OK) {
        CHECK(s == want);
        CHECK(prog == 0);
    }
    caliper_producer_error_free(&e);
    return code;
}

template <typename T>
std::vector<T> read(caliper_producer* rt, uint32_t prog, const char* name, caliper_producer_output* out) {
    caliper_producer_error e{};
    REQUIRE(caliper_producer_read_resource(rt, prog, name, out, &e) == CALIPER_PRODUCER_OK);
    const auto* base = static_cast<const uint8_t*>([(__bridge id<MTLBuffer>)out->buffer contents]);
    std::vector<T> v(out->byte_size / sizeof(T));
    if (!v.empty()) std::memcpy(v.data(), base + out->byte_offset, out->byte_size);
    return v;
}

}  // namespace

TEST_CASE("the arcs piece publishes the arcs of a fixed tensor in three passes") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    Piece p = f.arcs();
    const caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_output out{};
    CHECK(read<float>(f.rt, prog, "heads", &out).empty());   // nothing before the first run
    caliper_producer_frame frame{100, 0.0, 3};
    caliper_producer_pass pass{};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    CHECK(pass.ran == 1);

    // The reference on the CPU: the induction score of each head, then each arc above 0.05.
    std::vector<float> heads(kL * kH);
    for (uint32_t x = 0; x < kL * kH; ++x) {
        float sum = 0;
        for (uint32_t t = kS + kP; t < kS + 2 * kP; ++t) sum += weight(x / kH, x % kH, t, t - kP + 1);
        heads[x] = sum / float(kP);
    }
    using Arc = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, float>;   // layer, head, to, from, weight
    std::vector<Arc> want;
    for (uint32_t l = 0; l < kL; ++l)
        for (uint32_t h = 0; h < kH; ++h)
            for (uint32_t i = 0; i < kT; ++i)
                for (uint32_t j = 0; j < i; ++j)
                    if (!(weight(l, h, i, j) < 0.05f)) want.emplace_back(l, h, i, j, weight(l, h, i, j));

    const std::vector<float> got_heads = read<float>(f.rt, prog, "heads", &out);
    CHECK(out.count == 8);
    CHECK(out.words == 1);
    REQUIRE(got_heads.size() == heads.size());
    // WGSL §15.7.6 / Metal Shading Language spec Table 7.3: f32 division <= 2.5 ULP, plus kP-term f32 sum rounding.
    constexpr double kMeanEps = (double(kP) * 0.5 + 3.0) * FLT_EPSILON;
    for (size_t i = 0; i < heads.size(); ++i) CHECK(got_heads[i] == doctest::Approx(heads[i]).epsilon(kMeanEps));

    struct ArcBytes { uint32_t from, to, layer, head; float weight, score; };
    static_assert(sizeof(ArcBytes) == 24, "an Arc is 24 bytes");
    const std::vector<ArcBytes> arcs = read<ArcBytes>(f.rt, prog, "arcs", &out);
    CHECK(out.words == 6);
    CHECK(out.count == want.size());
    CHECK(out.byte_size == uint64_t(want.size()) * 24);
    MESSAGE(want.size(), " arcs of 24 bytes");
    std::vector<Arc> got;
    for (const ArcBytes& a : arcs) {
        got.emplace_back(a.layer, a.head, a.to, a.from, a.weight);
        // WGSL §15.7.6 / Metal Shading Language spec Table 7.3: f32 division <= 2.5 ULP, plus kP-term f32 sum rounding.
        CHECK(a.score == doctest::Approx(heads[a.layer * kH + a.head]).epsilon(kMeanEps));
    }
    std::sort(got.begin(), got.end());
    std::sort(want.begin(), want.end());
    CHECK(got == want);

    struct LabelBytes { float position[4]; uint32_t string, pad[3]; };
    static_assert(sizeof(LabelBytes) == 32, "a Label is 32 bytes");
    const std::vector<LabelBytes> labels = read<LabelBytes>(f.rt, prog, "labels", &out);
    CHECK(out.words == 8);
    REQUIRE(labels.size() == kT);
    for (uint32_t i = 0; i < kT; ++i) {
        CHECK(labels[i].string == i);
        CHECK(labels[i].position[3] == 1.0f);
    }

    // A second run counts again from zero: the same arcs, not twice as many.
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    CHECK(read<ArcBytes>(f.rt, prog, "arcs", &out).size() == want.size());
    // A param moves the threshold without a compile.
    const caliper_producer_param none{"threshold", 1.0};
    REQUIRE(caliper_producer_set_params(f.rt, prog, &none, 1, &e) == CALIPER_PRODUCER_OK);
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    CHECK(read<ArcBytes>(f.rt, prog, "arcs", &out).empty());

    caliper_producer_program_status st{};
    REQUIRE(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_OK);
    CHECK(st.runs == 3);
    CHECK(st.last_step == 100);
    CHECK(st.memory_bytes == 8 * 4 + 4096 * 24 + 4 + 32 * 32 + 2ull * kAttn * 4);
    caliper_producer_error_free(&e);
}

TEST_CASE("passes run in order, resources keep their contents, clears zero them and counters restart") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    Piece p = f.piece(R"(@compute @workgroup_size(64)
fn grow(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 64u) { a[id.x] = a[id.x] + 1.0; secret[id.x] = 1u; }
}
@compute @workgroup_size(64)
fn twice(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 64u) { b[id.x] = b[id.x] + 2.0 * a[id.x]; }
}
@compute @workgroup_size(64)
fn keep(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 64u && a[id.x] > 1.5) {
        let i = atomicAdd(&c_count, 1u);
        c[i] = caliper.step + id.x;
    }
}
)", 0);
    p.id = "state";
    p.buffer("a", "f32", 64);
    p.buffer("b", "f32", 64).clear = 1;
    p.buffer("c", "u32", 64).counted = 1;
    p.buffer("secret", "u32", 64).publish = 0;
    p.pass("grow", 1, {"a"});
    p.pass("twice", 1, {"b"});
    p.pass("keep", 1, {"c"});
    const caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_output out{};
    for (int run = 1; run <= 3; ++run) {
        caliper_producer_frame frame{run * 10, 0.0, 3};
        REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
        const std::vector<float> a = read<float>(f.rt, prog, "a", &out);
        const std::vector<float> b = read<float>(f.rt, prog, "b", &out);
        const std::vector<uint32_t> c = read<uint32_t>(f.rt, prog, "c", &out);
        REQUIRE(a.size() == 64);
        CHECK(a[5] == float(run));            // kept between runs
        CHECK(b[5] == 2.0f * float(run));     // zeroed before each run, then read a of the same run
        CHECK(c.size() == (run == 1 ? 0u : 64u));   // the counter restarts at each run
        if (!c.empty()) CHECK(*std::min_element(c.begin(), c.end()) == uint32_t(run * 10));
    }
    CHECK(caliper_producer_read_resource(f.rt, prog, "secret", &out, &e) == CALIPER_PRODUCER_REFUSED);
    CHECK(std::string(e.code) == "program.unknown_resource");
    caliper_producer_error_free(&e);
}

// Six inputs of one tensor, two counted resources and a plain one: eleven storage buffers, of
// which pass a binds eight and pass b four (five with its counter's resource read). With `wide`,
// pass a also writes r2 and binds nine.
Piece wide_piece(const Fixture& f, bool wide, const char* extra = "") {
    std::string src = std::string(extra) + R"(@compute @workgroup_size(64)
fn a(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 64u) { return; }
    let v = t0[id.x] + t1[id.x] + t2[id.x] + t3[id.x] + t4[id.x] + t5[id.x];
    r0[atomicAdd(&r0_count, 1u)] = v;
)";
    if (wide) src += "    r2[id.x] = v;\n";
    src += R"(}
@compute @workgroup_size(64)
fn b(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 64u) { return; }
    r1[atomicAdd(&r1_count, 1u)] = r0[id.x] + f32(caliper.step);
    r2[id.x] = r0[id.x] * 2.0;
}
)";
    Piece p = f.piece(src, 0);
    p.id = "wide";
    static const char* const kNames[6] = {"t0", "t1", "t2", "t3", "t4", "t5"};
    for (const char* n : kNames) {
        p.inputs.push_back({n, f.attn[0]});
        p.input_types.push_back("f32");
    }
    p.buffer("r0", "f32", 64).counted = 1;
    p.buffer("r1", "f32", 64).counted = 1;
    p.buffer("r2", "f32", 64);
    p.pass("a", 1, {"r0"});
    p.pass("b", 1, {"r1", "r2"});
    return p;
}

TEST_CASE("each derive pass binds only what its entry point uses: eleven storage buffers over two passes run") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    Piece p = wide_piece(f, false);
    const caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{7, 0.0, 1};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_output out{};
    const std::vector<float> r0 = read<float>(f.rt, prog, "r0", &out);
    const std::vector<float> r1 = read<float>(f.rt, prog, "r1", &out);
    const std::vector<float> r2 = read<float>(f.rt, prog, "r2", &out);
    REQUIRE(r0.size() == 64);
    REQUIRE(r1.size() == 64);
    REQUIRE(r2.size() == 64);
    // Every pass saw its own bindings: r0 holds six times each weight, r2 twice r0 at the same
    // place, and r1 each r0 plus the step of the frame uniform, which only pass b binds.
    const float* w = static_cast<const float*>([f.tensor contents]);
    std::vector<float> want(w, w + 64), got = r0;
    for (float& x : want) x *= 6.0f;
    std::sort(want.begin(), want.end());
    std::sort(got.begin(), got.end());
    // IEEE 754 f32 rounding: 5 additions vs 6.0f * w (<= 3 ULP).
    for (size_t i = 0; i < 64; ++i) CHECK(got[i] == doctest::Approx(want[i]).epsilon(4 * FLT_EPSILON));
    for (size_t i = 0; i < 64; ++i) CHECK(r2[i] == 2.0f * r0[i]);
    std::vector<float> r1s = r1, r0s = r0;
    for (float& x : r0s) x += 7.0f;
    std::sort(r1s.begin(), r1s.end());
    std::sort(r0s.begin(), r0s.end());
    for (size_t i = 0; i < 64; ++i) CHECK(r1s[i] == r0s[i]);
    caliper_producer_error_free(&e);

    // Nine storage buffers in pass a are refused before the graphics layer sees them.
    Piece nine = wide_piece(f, true);
    CHECK(refused(f.rt, nine) == "program.over_web_limits");
    // A pass's entry point that derive.wgsl lacks.
    Piece missing = wide_piece(f, false);
    missing.passes[1].entry = "c";
    CHECK(refused(f.rt, missing) == "program.entry_stage");
    // var<workgroup>: the dispatch gives it no memory, thus it is refused.
    Piece shared = f.piece(R"(var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn run(@builtin(local_invocation_index) i: u32) {
    part[i] = attn0[i];
    workgroupBarrier();
    a[i] = part[63u - i];
}
)");
    shared.buffer("a", "f32", 64);
    shared.pass("run", 1, {"a"});
    CHECK(refused(f.rt, shared) == "program.workgroup_memory");
}

TEST_CASE("an optional tensor input left unbound reads as an empty array with the shape (0, 0, 0, 0)") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    // extra is optional and unbound: shapes.extra is zero and every read of it gives zero.
    Piece p = f.piece(R"(@compute @workgroup_size(4)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    out[id.x] = vec4<u32>(shapes.extra[id.x], bitcast<u32>(extra[id.x * 9u]), shapes.attn0.w, 7u);
}
)");
    p.inputs.push_back({"extra", 0});
    p.input_types.push_back("i32");
    p.buffer("out", "vec4<u32>", 4);
    p.pass("look", 1, {"out"});
    std::vector<uint8_t> unbound{0, 1};
    caliper_producer_derive_desc d = p.desc();
    d.input_unbound = unbound.data();
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 1};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_output out{};
    const std::vector<uint32_t> v = read<uint32_t>(f.rt, prog, "out", &out);
    REQUIRE(v.size() == 16);
    for (int i = 0; i < 4; ++i) {
        CHECK(v[4 * i + 0] == 0u);       // the shape of the unbound input
        CHECK(v[4 * i + 1] == 0u);       // its reads, also past its 16 bytes
        CHECK(v[4 * i + 2] == kT);       // the bound input keeps its shape
        CHECK(v[4 * i + 3] == 7u);
    }
    caliper_producer_error_free(&e);

    // Without the flag, a tensor 0 is the place of a buffer input, which the derive half does
    // not declare: the source does not compile.
    caliper_producer_derive_desc plain = p.desc();
    plain.input_unbound = nullptr;
    uint32_t none = 9;
    CHECK(caliper_producer_compile_derive(f.rt, &plain, &none, &e) == CALIPER_PRODUCER_REFUSED);
    CHECK(none == 0);
    caliper_producer_error_free(&e);
    // An input marked unbound that has a tensor is refused before the compile.
    Piece both = f.piece("@compute @workgroup_size(1)\nfn run() { a[0] = attn0[0]; }\n");
    both.buffer("a", "f32", 4);
    both.pass("run", 1, {"a"});
    std::vector<uint8_t> flag{1};
    caliper_producer_derive_desc bd = both.desc();
    bd.input_unbound = flag.data();
    CHECK(caliper_producer_compile_derive(f.rt, &bd, &none, &e) == CALIPER_PRODUCER_REFUSED);
    CHECK(std::string(e.code) == "piece.bad_binding");
    caliper_producer_error_free(&e);
}

TEST_CASE("the compile refuses a store into a tensor and a binding of a derive pass's own") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    Piece p = f.piece("@compute @workgroup_size(1)\nfn run() {\n    attn0[0] = 1.0;\n    a[0] = attn0[1];\n}\n");
    p.buffer("a", "f32", 4);
    p.pass("run", 1, {"a"});
    caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 0;
    caliper_producer_error e{};
    const caliper_producer_status s = caliper_producer_compile_derive(f.rt, &d, &prog, &e);
    if (s == CALIPER_PRODUCER_UNSUPPORTED) { MESSAGE("no WGSL compiler"); caliper_producer_error_free(&e); return; }
    CHECK(s == CALIPER_PRODUCER_REFUSED);
    CHECK(std::string(e.code) == "program.compile_failed");
    CHECK(e.line == 3);   // the line of the store in derive.wgsl, not in the composed module
    CHECK(std::string(e.message).rfind("derive.wgsl, line 3", 0) == 0);
    caliper_producer_error_free(&e);

    Piece own = f.piece(R"(@group(3) @binding(0) var<storage, read_write> sneak: array<f32>;
@compute @workgroup_size(1)
fn run() { sneak[0] = attn0[0]; a[0] = 1.0; }
)");
    own.buffer("a", "f32", 4);
    own.pass("run", 1, {"a"});
    CHECK(refused(f.rt, own) == "program.binding_not_allowed");
    // Neither piece compiled, thus neither ran; the next case runs passes against the tensor.
}

TEST_CASE("an access out of range stays inside its binding in every pass") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    auto* w = static_cast<const float*>([f.tensor contents]);
    const std::vector<float> before(w, w + 2 * kAttn);
    Piece p = f.piece(R"(@compute @workgroup_size(64)
fn spill(@builtin(global_invocation_id) id: vec3<u32>) {
    a[id.x] = 7.0;
    a[id.x + 4000000000u] = 9.0;
}
@compute @workgroup_size(4)
fn far(@builtin(global_invocation_id) id: vec3<u32>) {
    b[id.x] = 1.0 + attn0[id.x + 100000000u] + attn0[4096u + id.x];
}
)");
    p.buffer("a", "f32", 4);
    p.buffer("b", "f32", 4);
    p.buffer("c", "f32", 4);
    p.pass("spill", 16, {"a"});
    p.pass("far", 1, {"b"});
    const caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 3};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_output out{};
    CHECK(read<float>(f.rt, prog, "a", &out) == std::vector<float>(4, 7.0f));
    // attn1 starts at element 4096 of the same storage: a load past attn0 reads zero, not attn1.
    CHECK(read<float>(f.rt, prog, "b", &out) == std::vector<float>(4, 1.0f));
    CHECK(read<float>(f.rt, prog, "c", &out) == std::vector<float>(4, 0.0f));
    CHECK(std::equal(before.begin(), before.end(), w));
}

TEST_CASE("sizes, layouts, passes and the memory budget are refused before allocation") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    const char* kOne = "@compute @workgroup_size(1)\nfn run() { a[0] = attn0[0]; }\n";
    auto base = [&] {
        Piece p = f.piece(kOne);
        p.pass("run", 1, {"a"});
        return p;
    };
    Piece p = base();
    p.buffer("a", "f32", 33554433);   // one element past kCountMax
    CHECK(refused(f.rt, p) == "program.bad_resource");
    p = base();
    p.record("a", "Big", {"x: vec4<f32>", "y: vec4<f32>"}, 4194305);   // published: 128 MiB and 32 bytes
    CHECK(refused(f.rt, p) == "program.bad_resource");
    p = base();
    p.record("a", "Big", {"x: vec4<f32>", "y: vec4<f32>"}, 2097153).publish = 0;   // private: 64 MiB and 32 bytes
    CHECK(refused(f.rt, p) == "program.bad_resource");
    p = base();
    p.buffer("a", "f32", 4);
    caliper_producer_resource_desc& t = p.buffer("t", nullptr, 0);
    t.kind = CALIPER_PRODUCER_RESOURCE_TEXTURE;
    t.width = 8193;
    t.height = 1;
    CHECK(refused(f.rt, p) == "program.bad_resource");
    p = base();
    p.record("a", "Wide", std::vector<const char*>(17, "x: f32"), 4);
    CHECK(refused(f.rt, p) == "program.bad_layout");
    p = base();
    p.record("a", "V3", {"x: vec3<f32>"}, 4);
    CHECK(refused(f.rt, p) == "program.bad_layout");
    p = base();   // a field that would write a binding into the header
    p.record("a", "Y", {"y: f32 } @group(2) @binding(9) var<storage, read_write> z: array<f32>; struct Z { z: f32"},
             4);
    CHECK(refused(f.rt, p) == "program.bad_layout");
    p = base();
    p.buffer("a__b", "f32", 4);
    CHECK(refused(f.rt, p) != "ok");
    p = base();
    p.buffer("a", "f32", 4);
    p.buffer("a", "u32", 4);
    CHECK(refused(f.rt, p) == "program.bad_resource");
    p = base();
    p.buffer("a", "f32", 4).counted = 1;
    p.buffer("a_count", "u32", 4);
    CHECK(refused(f.rt, p) == "program.bad_resource");
    p = base();
    p.buffer("a", "f32", 4);
    p.writes[0] = {"b"};
    CHECK(refused(f.rt, p) == "program.unknown_resource");
    p = base();
    p.buffer("a", "f32", 4);
    for (int i = 0; i < 8; ++i) p.pass("run", 1);
    CHECK(refused(f.rt, p) == "program.bad_pass");
    p = base();
    p.buffer("a", "f32", 4);
    p.passes[0].entry = "main";
    CHECK(refused(f.rt, p) == "program.bad_pass");
    p = base();
    p.buffer("a", "f32", 4);
    p.passes[0].entry = "absent";
    CHECK(refused(f.rt, p) == "program.entry_stage");
    p = base();
    p.buffer("a", "f32", 4);
    p.input_types[0] = "i32";
    CHECK(refused(f.rt, p) == "piece.bad_binding");
    p = base();
    p.buffer("a", "f32", 1 << 19);   // 2 MiB
    p.memory = 1 << 20;
    CHECK(refused(f.rt, p, CALIPER_PRODUCER_OVER_BUDGET) == "program.over_memory");
    p = base();
    p.buffer("a", "f32", 4);
    p.time_ms = 51;
    CHECK(refused(f.rt, p) == "program.over_limits");
}

TEST_CASE("a derive program over its time keeps running, and a long run is waited for") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    // The middle pass loops n times in one invocation; n comes from a param.
    Piece p = f.piece(R"(@compute @workgroup_size(1)
fn first() { a[0] = 1.0; }
@compute @workgroup_size(1)
fn slow() {
    var s = a[0];
    for (var k = 0u; k < params.n; k++) { s = s * 0.999999 + attn0[k % 8u]; }
    a[1] = s;
}
@compute @workgroup_size(1)
fn last() { a[2] = a[1]; }
)");
    constexpr uint32_t kShortN = 100000u;
    constexpr uint32_t kMidMinN = 400000u;
    constexpr uint32_t kMidMaxN = 50000000u;
    constexpr uint32_t kLongMaxN = 3000000000u;
    p.buffer("a", "f32", 4);
    p.pass("first", 1, {"a"});
    p.pass("slow", 1, {"a"});
    p.pass("last", 1, {"a"});
    p.params.push_back({"n", static_cast<double>(kShortN)});
    p.param_types = {"u32"};
    p.time_ms = 0.01;
    const caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 3};
    caliper_producer_pass pass{};
    caliper_producer_program_status st{};
    // Stage 1: run 3 short warmup passes and keep the minimum GPU time so brief contention does
    // not inflate the baseline.
    double t_short = 0.0;
    for (int i = 0; i < 3; ++i) {
        REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
        CHECK(pass.ran == 1);
        REQUIRE(caliper_producer_read_status(f.rt, prog, &st) == CALIPER_PRODUCER_OK);
        REQUIRE(st.last_pass_ms > 0.0);
        t_short = (i == 0) ? st.last_pass_ms : std::min(t_short, st.last_pass_ms);
    }
    CHECK(pass.stopped == 0);   // over its time limit on 3 passes: it keeps running (the library lowers its rate)
    CHECK(st.state == CALIPER_PRODUCER_RUNNING);
    CHECK(st.runs == 3);
    CHECK(st.stop_code == nullptr);
    REQUIRE(st.last_pass_ms > 0.0);
    CHECK(st.last_pass_ms > p.time_ms);   // the run was over its wish

    // Stage 2: compile the long-run program at an intermediate (~40 ms) count, run 2 warm passes
    // so GPU clocks boost and settle, and re-measure kShortN while boosted so cold Stage 1 clocks
    // cannot collapse the marginal slope. Then set params.n for about 450 ms, longer than the old
    // wait of max(100 ms, 10 x 1 ms).
    const uint32_t n_mid = static_cast<uint32_t>(std::clamp(
        std::ceil(static_cast<double>(kShortN) * 40.0 / std::max(t_short, 1e-3)),
        static_cast<double>(kMidMinN), static_cast<double>(kMidMaxN)));
    p.id = "slow";
    p.time_ms = 1.0;
    p.params[0].value = static_cast<double>(n_mid);
    const caliper_producer_derive_desc d2 = p.desc();
    uint32_t again = 0;
    REQUIRE(caliper_producer_compile_derive(f.rt, &d2, &again, &e) == CALIPER_PRODUCER_OK);
    double t_mid = 0.0;
    for (int i = 0; i < 2; ++i) {
        REQUIRE(caliper_producer_run(f.rt, &again, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
        CHECK(pass.ran == 1);
        REQUIRE(caliper_producer_read_status(f.rt, again, &st) == CALIPER_PRODUCER_OK);
        REQUIRE(st.last_pass_ms > 0.0);
        t_mid = (i == 0) ? st.last_pass_ms : std::min(t_mid, st.last_pass_ms);
    }

    const caliper_producer_param short_n{"n", static_cast<double>(kShortN)};
    REQUIRE(caliper_producer_set_params(f.rt, again, &short_n, 1, &e) == CALIPER_PRODUCER_OK);
    REQUIRE(caliper_producer_run(f.rt, &again, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    CHECK(pass.ran == 1);
    REQUIRE(caliper_producer_read_status(f.rt, again, &st) == CALIPER_PRODUCER_OK);
    REQUIRE(st.runs == 3);
    REQUIRE(st.last_pass_ms > 0.0);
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
    const caliper_producer_param long_n{"n", static_cast<double>(n_long)};
    REQUIRE(caliper_producer_set_params(f.rt, again, &long_n, 1, &e) == CALIPER_PRODUCER_OK);
    MESSAGE("calibration: ", kShortN, " iterations=", t_short, " ms (warm=", t_warm_short, " ms, base=", t_base,
            " ms), ", n_mid, " iterations=", t_mid, " ms; the long run executes ", n_long, " of them");

    REQUIRE(caliper_producer_run(f.rt, &again, 1, &frame, &pass, &e) == CALIPER_PRODUCER_OK);
    CHECK(pass.ran == 1);
    REQUIRE(caliper_producer_read_status(f.rt, again, &st) == CALIPER_PRODUCER_OK);
    MESSAGE("the long run took ", st.last_pass_ms, " ms of GPU time");
    CHECK(st.state == CALIPER_PRODUCER_RUNNING);
    CHECK(st.runs == 4);
    CHECK(st.stop_code == nullptr);
    CHECK(st.last_pass_ms >= 300.0);
}

TEST_CASE("a rebind gives a derive program new storage and its shape, and a texture is packed texels") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    Piece p = f.piece(R"(@compute @workgroup_size(8)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x == 0u) { s[0] = shapes.attn0; v[0] = attn0[162]; }
    if (id.x < 8u) { img[id.x] = pack4x8unorm(vec4<f32>(f32(id.x) / 7.0, 0.0, 1.0, 1.0)); }
}
)");
    p.buffer("s", "vec4<u32>", 1);
    p.buffer("v", "f32", 1);
    caliper_producer_resource_desc& img = p.buffer("img", nullptr, 0);
    img.kind = CALIPER_PRODUCER_RESOURCE_TEXTURE;
    img.width = 4;
    img.height = 2;
    p.pass("look", 1, {"s", "v", "img"});
    const caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 3};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_output out{};
    CHECK(read<uint32_t>(f.rt, prog, "s", &out) == std::vector<uint32_t>{1, kH, kT, kT});
    CHECK(read<float>(f.rt, prog, "v", &out)[0] == weight(0, 0, 5, 2));
    const std::vector<uint32_t> texels = read<uint32_t>(f.rt, prog, "img", &out);
    CHECK(out.count == 8);
    CHECK(out.words == 1);
    REQUIRE(texels.size() == 8);
    CHECK(texels[0] == 0xff'ff'00'00u);   // r 0, g 0, b 255, a 255, packed little-endian
    CHECK(texels[7] == 0xff'ff'00'ffu);

    // The second layer's storage as a tensor of another shape and the same bytes.
    caliper_producer_tensor t{};
    t.name = "moved";
    t.buffer = (__bridge void*)f.tensor;
    t.byte_offset = uint64_t(kAttn) * 4;
    t.byte_size = uint64_t(kAttn) * 4;
    t.dtype = CALIPER_PRODUCER_F32;
    t.ndim = 2;
    t.shape[0] = kT * kT;
    t.shape[1] = kH;
    uint32_t moved = 0;
    REQUIRE(caliper_producer_import(f.rt, &t, &moved, &e) == CALIPER_PRODUCER_OK);
    REQUIRE(caliper_producer_rebind(f.rt, prog, f.attn[0], moved, &e) == CALIPER_PRODUCER_OK);
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    CHECK(read<uint32_t>(f.rt, prog, "s", &out) == std::vector<uint32_t>{1, 1, kT * kT, kH});
    CHECK(read<float>(f.rt, prog, "v", &out)[0] == weight(1, 0, 5, 2));
    caliper_producer_error_free(&e);
}

TEST_CASE("a resource and an input that no pass uses still compile, and a private resource stays in the script") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    Piece p = f.piece("@compute @workgroup_size(1)\nfn run() { a[0] = 2.0; }\n", 2);
    p.buffer("a", "f32", 4);
    p.buffer("unused", "vec4<f32>", 8).counted = 1;
    p.pass("run", 1, {"a"});
    const caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 3};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_output out{};
    CHECK(read<float>(f.rt, prog, "a", &out)[0] == 2.0f);
    CHECK(read<float>(f.rt, prog, "unused", &out).empty());   // counted, and nothing counted it
    caliper_producer_error_free(&e);
}

TEST_CASE("a derive resource named count binds its own buffer, not the count of a one-pass program") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    Piece p = f.piece("@compute @workgroup_size(4)\nfn run(@builtin(global_invocation_id) id: vec3<u32>) {\n"
                      "    count[id.x] = 10u + id.x;\n}\n");
    p.buffer("count", "u32", 4);
    p.pass("run", 1, {"count"});
    const caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 3};
    const caliper_producer_status ran = caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e);
    const std::string why = std::string(e.code ? e.code : "") + " " + (e.message ? e.message : "");
    REQUIRE_MESSAGE(ran == CALIPER_PRODUCER_OK, why);
    caliper_producer_output out{};
    CHECK(read<uint32_t>(f.rt, prog, "count", &out) == std::vector<uint32_t>{10, 11, 12, 13});
    caliper_producer_error_free(&e);
}

#if CALIPER_PRODUCER_HAVE_LIB_MODULES
TEST_CASE("a derive half compiles when common carries lib modules that read the draw prelude") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    // The section common as the app sends it: the lib modules in the order of imports, then common.wgsl.
    std::string lib;
    for (const char* m : {"colormap@1", "easing@1", "pick@1", "camera@1"}) {
        std::string body(caliper_builder::programs::lib_module(m));
        if (!body.empty() && body.back() != '\n') body += '\n';
        lib += body;
    }
    Piece p = f.piece("@compute @workgroup_size(1)\nfn run() { a[0] = easing__smooth(0.5) + K; }\n", 2);
    p.common = lib + "const K: f32 = 1.0;\n";
    p.buffer("a", "f32", 4);
    p.pass("run", 1, {"a"});
    const caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 3};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_output out{};
    CHECK(read<float>(f.rt, prog, "a", &out)[0] == 1.5f);
    caliper_producer_error_free(&e);
}
#endif

TEST_CASE("a typed tensor input reads u8, u16, i32 and f32 tensors in place through its checked accessor") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    // One shared buffer holds a u8 tensor of 7 elements (its last word holds 1 byte of the next
    // tensor), a u16 tensor of 5, an i32 tensor of 3 and an f32 tensor of 3, each at a multiple of 16.
    id<MTLBuffer> buf = [f.device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    auto* bytes = static_cast<uint8_t*>([buf contents]);
    std::memset(bytes, 0xee, 4096);
    const uint8_t u8s[7] = {0, 1, 127, 128, 200, 254, 255};
    std::memcpy(bytes, u8s, 7);
    const uint16_t u16s[5] = {0, 1, 1000, 40000, 65535};
    std::memcpy(bytes + 256, u16s, 10);
    const int32_t i32s[3] = {-5, 0, 70000};
    std::memcpy(bytes + 512, i32s, 12);
    const float f32s[3] = {0.25f, -2.5f, 1e6f};
    std::memcpy(bytes + 768, f32s, 12);
    struct T { const char* name; uint64_t offset, size; uint32_t dtype, n; };
    const T ts[4] = {{"u8s", 0, 7, CALIPER_PRODUCER_U8, 7},
                     {"u16s", 256, 10, CALIPER_PRODUCER_U16, 5},
                     {"i32s", 512, 12, CALIPER_PRODUCER_I32, 3},
                     {"f32s", 768, 12, CALIPER_PRODUCER_F32, 3}};
    uint32_t handle[4] = {};
    caliper_producer_error e{};
    for (int k = 0; k < 4; ++k) {
        caliper_producer_tensor t{};
        t.name = ts[k].name;
        t.buffer = (__bridge void*)buf;
        t.byte_offset = ts[k].offset;
        t.byte_size = ts[k].size;
        t.dtype = ts[k].dtype;
        t.ndim = 1;
        t.shape[0] = ts[k].n;
        REQUIRE(caliper_producer_import(f.rt, &t, &handle[k], &e) == CALIPER_PRODUCER_OK);
    }
    // The input x reads f32, i32, u8 or u16 as f32: the bound type picks the accessor, the piece is the same.
    const char* kLook = R"(@compute @workgroup_size(8)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    out[id.x] = vec4<f32>(x_at(id.x), f32(x_type), f32(shapes.x.w), f32(shapes.x__len));
}
)";
    const std::vector<std::vector<float>> want = {
        {0, 1, 127, 128, 200, 254, 255, 0},        // the 8th element is past the 7 of the tensor: zero
        {0, 1, 1000, 40000, 65535, 0, 0, 0},
        {-5, 0, 70000, 0, 0, 0, 0, 0},
        {0.25f, -2.5f, 1e6f, 0, 0, 0, 0, 0}};
    const float kType[4] = {3, 4, 1, 0};   // CALIPER_U8, CALIPER_U16, CALIPER_I32, CALIPER_F32
    for (int k = 0; k < 4; ++k) {
        CAPTURE(ts[k].name);
        Piece p = f.piece(kLook, 0);
        p.inputs.push_back({"x", handle[k]});
        p.input_types.push_back("f32|i32|u8|u16");
        p.buffer("out", "vec4<f32>", 8);
        p.pass("look", 1, {"out"});
        caliper_producer_derive_desc d = p.desc();
        uint32_t prog = 0;
        if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
        caliper_producer_frame frame{1, 0.0, 1};
        REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
        caliper_producer_output out{};
        const std::vector<float> v = read<float>(f.rt, prog, "out", &out);
        REQUIRE(v.size() == 32);
        for (int i = 0; i < 8; ++i) {
            CHECK(v[4 * i + 0] == want[k][i]);
            CHECK(v[4 * i + 1] == kType[k]);
            CHECK(v[4 * i + 2] == float(ts[k].n));
            CHECK(v[4 * i + 3] == float(ts[k].n));
        }
        // A rebind keeps the dtype: a tensor of another dtype and the same size is refused, the
        // program keeps its tensor, and an equal one is taken.
        if (k == 2) {
            CHECK(caliper_producer_rebind(f.rt, prog, handle[2], handle[3], &e) == CALIPER_PRODUCER_REFUSED);
            CHECK(std::string(e.message).find("another dtype") != std::string::npos);
            caliper_producer_error_free(&e);
        }
        caliper_producer_remove(f.rt, prog);
    }

    // A narrow type alone reads as u32; an unbound typed input reads zero with the count 0.
    {
        Piece p = f.piece(R"(@compute @workgroup_size(8)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    out[id.x] = vec4<u32>(m_at(id.x), u_at(id.x), shapes.u__len, m[0]);
}
)", 0);
        p.inputs.push_back({"m", handle[0]});
        p.input_types.push_back("u8");
        p.inputs.push_back({"u", 0});
        p.input_types.push_back("u16");
        p.buffer("out", "vec4<u32>", 8);
        p.pass("look", 1, {"out"});
        std::vector<uint8_t> unbound{0, 1};
        caliper_producer_derive_desc d = p.desc();
        d.input_unbound = unbound.data();
        uint32_t prog = 0;
        if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
        caliper_producer_frame frame{1, 0.0, 1};
        REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
        caliper_producer_output out{};
        const std::vector<uint32_t> v = read<uint32_t>(f.rt, prog, "out", &out);
        REQUIRE(v.size() == 32);
        for (int i = 0; i < 8; ++i) {
            CHECK(v[4 * i + 0] == (i < 7 ? u8s[i] : 0u));
            CHECK(v[4 * i + 1] == 0u);
            CHECK(v[4 * i + 2] == 0u);
            CHECK(v[4 * i + 3] == 0x807f0100u);   // the raw words stay readable within the binding
        }
        caliper_producer_remove(f.rt, prog);
    }

    // A u8 tensor that ends inside the last word of its buffer cannot be bound in whole words.
    {
        id<MTLBuffer> tight = [f.device newBufferWithLength:7 options:MTLResourceStorageModeShared];
        caliper_producer_tensor t{};
        t.name = "tight";
        t.buffer = (__bridge void*)tight;
        t.byte_size = 7;
        t.dtype = CALIPER_PRODUCER_U8;
        t.ndim = 1;
        t.shape[0] = 7;
        uint32_t h = 0;
        CHECK(caliper_producer_import(f.rt, &t, &h, &e) == CALIPER_PRODUCER_IMPORT_REFUSED);
        CHECK(h == 0);
        caliper_producer_error_free(&e);
    }

    // Refusals: a tensor whose dtype the input does not name, and a dtype that names no type.
    {
        Piece p = f.piece("@compute @workgroup_size(1)\nfn run() { a[0] = f32(x_at(0u)); }\n", 0);
        p.inputs.push_back({"x", handle[2]});   // i32
        p.input_types.push_back("u8|u16");
        p.buffer("a", "f32", 4);
        p.pass("run", 1, {"a"});
        CHECK(refused(f.rt, p) == "piece.bad_binding");
        p.input_types[0] = "u8|u8";
        CHECK(refused(f.rt, p) == "piece.bad_manifest");
        p.input_types[0] = "i64";
        CHECK(refused(f.rt, p) == "piece.bad_manifest");
        p.input_types[0] = "f32";   // a single 32-bit type takes only that type, as before
        CHECK(refused(f.rt, p) == "piece.bad_binding");
    }
    caliper_producer_error_free(&e);
}

TEST_CASE("a texture's version takes the size that the derive half sets, and a narrow buffer packs its elements") {
    Fixture f;
    if (f.device == nil) { MESSAGE("no Metal device"); return; }
    // grey: r8unorm of at most 8 by 8 and 30 texels; the pass sets 5 by 3 and writes 15 bytes in 4 words.
    // ids: u16 elements, counted, of which the pass writes 5 in 3 words. full: rgba8unorm left at its
    // largest size by a pass that never sets it.
    Piece p = f.piece(R"(@compute @workgroup_size(1)
fn run() {
    grey_size = vec2<u32>(params.w, params.h);
    for (var i = 0u; i < 4u; i = i + 1u) {
        grey[i] = 0x04030201u + i * 0x04040404u;
    }
    ids[0] = 0x00020001u;
    ids[1] = 0x00040003u;
    ids[2] = 0x00000005u;
    atomicStore(&ids_count, 5u);
    full[0] = 0xff0000ffu;
}
)", 0);
    caliper_producer_resource_desc& grey = p.buffer("grey", nullptr, 0);
    grey.kind = CALIPER_PRODUCER_RESOURCE_TEXTURE;
    grey.format = "r8unorm";
    grey.width = grey.height = 8;
    grey.texels = 30;
    p.buffer("ids", "u16", 9).counted = 1;
    caliper_producer_resource_desc& full = p.buffer("full", nullptr, 0);
    full.kind = CALIPER_PRODUCER_RESOURCE_TEXTURE;
    full.width = 2;
    full.height = 3;
    p.pass("run", 1, {"grey", "ids", "full"});
    p.params = {{"w", 5}, {"h", 3}};
    p.param_types = {"u32", "u32"};
    caliper_producer_derive_desc d = p.desc();
    uint32_t prog = 0;
    caliper_producer_error e{};
    if (!compile_or_skip(f.rt, d, &prog, &e)) { caliper_producer_error_free(&e); return; }
    caliper_producer_frame frame{1, 0.0, 1};
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    caliper_producer_output out{};
    const std::vector<uint8_t> g = read<uint8_t>(f.rt, prog, "grey", &out);
    CHECK(out.width == 5);
    CHECK(out.height == 3);
    CHECK(out.count == 4);   // the words of 15 texels
    CHECK(out.words == 1);
    REQUIRE(g.size() == 16);
    for (int i = 0; i < 15; ++i) CHECK(g[i] == uint8_t(i + 1));
    const std::vector<uint16_t> ids = read<uint16_t>(f.rt, prog, "ids", &out);
    CHECK(out.narrow == 1);
    CHECK(out.elements == 5);
    CHECK(out.count == 3);
    REQUIRE(ids.size() == 6);
    for (int i = 0; i < 5; ++i) CHECK(ids[i] == uint16_t(i + 1));
    const std::vector<uint32_t> fl = read<uint32_t>(f.rt, prog, "full", &out);
    CHECK(out.width == 2);
    CHECK(out.height == 3);
    CHECK(out.count == 6);
    CHECK(fl.size() == 6);

    // A size past the largest sides, or above the texels, gives a version without texels.
    const caliper_producer_param wide[2] = {{"w", 9}, {"h", 1}};
    REQUIRE(caliper_producer_set_params(f.rt, prog, wide, 2, &e) == CALIPER_PRODUCER_OK);
    frame.step = 2;
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    (void)read<uint8_t>(f.rt, prog, "grey", &out);
    CHECK(out.count == 0);
    CHECK(out.width == 0);
    CHECK(out.height == 0);
    const caliper_producer_param many[2] = {{"w", 8}, {"h", 4}};   // 32 texels, above 30
    REQUIRE(caliper_producer_set_params(f.rt, prog, many, 2, &e) == CALIPER_PRODUCER_OK);
    frame.step = 3;
    REQUIRE(caliper_producer_run(f.rt, &prog, 1, &frame, nullptr, &e) == CALIPER_PRODUCER_OK);
    (void)read<uint8_t>(f.rt, prog, "grey", &out);
    CHECK(out.count == 0);
    caliper_producer_remove(f.rt, prog);

    // Refusals before anything is made: a side past 8,192, a format that is not one, more texels than
    // width * height, and a narrow count past four times 33,554,432.
    Piece q = f.piece("@compute @workgroup_size(1)\nfn run() { t[0] = 1u; }\n", 0);
    caliper_producer_resource_desc& t = q.buffer("t", nullptr, 0);
    t.kind = CALIPER_PRODUCER_RESOURCE_TEXTURE;
    t.width = 8193;
    t.height = 1;
    q.pass("run", 1, {"t"});
    CHECK(refused(f.rt, q) == "program.bad_resource");
    q.resources[0].width = 8;
    q.resources[0].format = "bgra8unorm";
    CHECK(refused(f.rt, q) == "program.bad_resource");
    q.resources[0].format = nullptr;
    q.resources[0].texels = 9 * 1 + 64;
    CHECK(refused(f.rt, q) == "program.bad_resource");
    Piece n = f.piece("@compute @workgroup_size(1)\nfn run() { b[0] = 1u; }\n", 0);
    n.buffer("b", "u8", 33554432u * 4u + 1u);
    n.pass("run", 1, {"b"});
    CHECK(refused(f.rt, n) == "program.bad_resource");
    caliper_producer_error_free(&e);
}
