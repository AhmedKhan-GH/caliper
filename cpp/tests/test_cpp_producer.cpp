// test_cpp_producer.cpp: lazy dlopen of libcaliper_producer.dylib, zero-copy
// MTLBuffer publish(), WGSL confusion-matrix compute kernel execution,
// PROGRAM_STATE, program.<id> snapshot output, rebind, and removal.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "../../tests/test_notice.h"

#include <caliper/caliper.hpp>

#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#include "sha256.h"
#include "test_metal_buf.h"
#include "test_viewer_helper.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace wire = caliper_net::wire;
using caliper_net::Json;

namespace {

const char* kConfusionWgsl = R"wgsl(
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> labels: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(1)
fn compute_confusion() {
    for (var k = 0u; k < 100u; k = k + 1u) {
        out[k] = 0.0;
    }
    let n = min(arrayLength(&labels), arrayLength(&logits) / 10u);
    for (var i = 0u; i < n; i = i + 1u) {
        let true_cls = labels[i];
        if (true_cls < 10u) {
            let base = i * 10u;
            var best_c = 0u;
            var best_v = logits[base];
            for (var c = 1u; c < 10u; c = c + 1u) {
                let v = logits[base + c];
                if (v > best_v) {
                    best_v = v;
                    best_c = c;
                }
            }
            let idx = true_cls * 10u + best_c;
            out[idx] = out[idx] + 1.0;
        }
    }
}
)wgsl";

wire::Program make_confusion_program(uint32_t req_id) {
    wire::Program p;
    p.request_id = req_id;
    p.op = CALIPER_NET_PROGRAM_SET;
    p.id = "probe_confusion";
    p.wgsl = std::string(kConfusionWgsl);
    p.sha256 = caliper_host::sha256_hex(p.wgsl->data(), p.wgsl->size());

    Json decl = Json::object();
    Json inputs = Json::array();
    {
        Json in0 = Json::object();
        in0.set("source", "live:probe.logits");
        in0.set("var", "logits");
        inputs.push(std::move(in0));
    }
    {
        Json in1 = Json::object();
        in1.set("source", "live:probe.labels");
        in1.set("var", "labels");
        inputs.push(std::move(in1));
    }
    decl.set("inputs", std::move(inputs));

    Json out = Json::object();
    out.set("kind", "tensor");
    Json shape = Json::array();
    shape.push(int64_t(10));
    shape.push(int64_t(10));
    out.set("shape", std::move(shape));
    decl.set("output", std::move(out));

    Json wg = Json::array();
    wg.push(int64_t(1));
    wg.push(int64_t(1));
    wg.push(int64_t(1));
    decl.set("workgroups", std::move(wg));

    Json lim = Json::object();
    lim.set("every", int64_t(1));
    decl.set("limits", std::move(lim));

    p.declaration = std::move(decl);
    return p;
}

}  // namespace

TEST_CASE("lazy GPU producer loads on PROGRAM, executes WGSL confusion kernel over MTLBuffer, and supports rebind") {
    if (!caliper_test::metal_available()) {
        std::cout << "GPU test skipped: no Metal device\n";
        return;
    }

    caliper::Session sess;
    caliper::ServeOptions serve_opts;
    serve_opts.port = 0;
    serve_opts.script = "producer_test";
    serve_opts.control = true;
    serve_opts.programs = true;
    sess.serve(serve_opts);
    REQUIRE(sess.serving());

    // Producer runtime must NOT be loaded before any PROGRAM arrives.
    CHECK_FALSE(sess.producer_loaded());

    // Build deterministic (512, 10) logits and (512,) labels in shared MTLBuffers.
    constexpr size_t N = 512;
    std::vector<float> logits_host(N * 10, 0.0f);
    std::vector<uint32_t> labels_host(N, 0);
    std::array<float, 100> expected1{};
    for (size_t i = 0; i < N; ++i) {
        const uint32_t true_c = static_cast<uint32_t>(i % 10);
        const uint32_t pred_c = (i % 5 == 0) ? ((true_c + 1) % 10) : true_c;
        labels_host[i] = true_c;
        logits_host[i * 10 + pred_c] = 5.0f;
        expected1[true_c * 10 + pred_c] += 1.0f;
    }

    auto buf_logits1 = caliper_test::make_metal_buffer(logits_host.data(), logits_host.size() * sizeof(float));
    auto buf_labels = caliper_test::make_metal_buffer(labels_host.data(), labels_host.size() * sizeof(uint32_t));
    REQUIRE(buf_logits1.mtl_buffer != nullptr);
    REQUIRE(buf_labels.mtl_buffer != nullptr);

    sess.publish("probe.logits", caliper::TensorView::from_metal(buf_logits1.mtl_buffer, 0, caliper::DType::F32,
                                                                 {static_cast<int64_t>(N), 10}, {},
                                                                 buf_logits1.owner));
    sess.publish("probe.labels", caliper::TensorView::from_metal(buf_labels.mtl_buffer, 0, caliper::DType::U32,
                                                                 {static_cast<int64_t>(N)}, {}, buf_labels.owner));
    // Publishing tensors alone must still NOT load libcaliper_producer.dylib.
    CHECK_FALSE(sess.producer_loaded());

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));
    wire::Views init_views;
    REQUIRE(viewer.wait_for<wire::Views>(&init_views));

    // Install the WGSL confusion-matrix program over WebSocket.
    REQUIRE(viewer.send(make_confusion_program(1)));

    // Wait for initial PROGRAM_STATE reply (pending/compiled).
    wire::ProgramState ps_reply;
    REQUIRE(viewer.wait_for<wire::ProgramState>(
        &ps_reply, [](const wire::ProgramState& ps) { return ps.request_id.value_or(0) == 1; }, 5000));
    INFO("ps_reply=" << ps_reply.programs.dump());
    REQUIRE(ps_reply.programs.size() == 1);
    CHECK(ps_reply.programs.at(0).find("state")->as_string() != "refused");

    // Run step(): lazily loads libcaliper_producer.dylib, compiles WGSL, dispatches GPU pass, publishes output.
    sess.step();
    CHECK(sess.producer_loaded());

    // Verify PROGRAM_STATE reports running & runs >= 1.
    wire::ProgramState ps_run;
    REQUIRE(viewer.wait_for<wire::ProgramState>(
        &ps_run,
        [](const wire::ProgramState& ps) {
            if (ps.programs.size() != 1) return false;
            const Json& item = ps.programs.at(0);
            const Json* st = item.find("state");
            const Json* runs = item.find("runs");
            int64_t r = 0;
            return st && st->is_string() && st->as_string() == "running" && runs && runs->get_i64(&r) && r >= 1;
        },
        5000));

    // Wait for VIEWS announcing `program.probe_confusion`.
    wire::Views prog_views;
    REQUIRE(viewer.wait_for<wire::Views>(
        &prog_views,
        [](const wire::Views& v) {
            for (const auto& vi : v.list) {
                if (vi.name == "program.probe_confusion") return true;
            }
            return false;
        },
        5000));

    // Subscribe to `program.probe_confusion` and verify exact (10, 10) confusion matrix.
    wire::Subscribe sub;
    sub.sub = 1;
    sub.view = "program.probe_confusion";
    sub.request_id = 2;
    REQUIRE(viewer.send(sub));

    wire::Snapshot snap1;
    std::shared_ptr<const caliper_net::Bytes> raw1;
    REQUIRE(viewer.wait_for<wire::Snapshot>(
        &snap1, [](const wire::Snapshot& s) { return s.view == "program.probe_confusion"; }, 5000, &raw1));
    CHECK(snap1.data.shape == std::vector<int64_t>{10, 10});
    REQUIRE(snap1.data.size == 100 * sizeof(float));
    std::array<float, 100> got1{};
    std::memcpy(got1.data(), snap1.data.data, 100 * sizeof(float));
    for (size_t k = 0; k < 100; ++k) {
        CHECK(got1[k] == doctest::Approx(expected1[k]));
    }

    // Rebind `probe.logits` to a brand-new MTLBuffer with all-diagonal predictions and step again!
    std::vector<float> logits_host2(N * 10, 0.0f);
    std::array<float, 100> expected2{};
    for (size_t i = 0; i < N; ++i) {
        const uint32_t true_c = static_cast<uint32_t>(i % 10);
        logits_host2[i * 10 + true_c] = 9.0f;
        expected2[true_c * 10 + true_c] += 1.0f;
    }
    auto buf_logits2 = caliper_test::make_metal_buffer(logits_host2.data(), logits_host2.size() * sizeof(float));
    REQUIRE(buf_logits2.mtl_buffer != nullptr);
    sess.publish("probe.logits", caliper::TensorView::from_metal(buf_logits2.mtl_buffer, 0, caliper::DType::F32,
                                                                 {static_cast<int64_t>(N), 10}, {},
                                                                 buf_logits2.owner));
    sess.step();

    wire::Snapshot snap2;
    std::shared_ptr<const caliper_net::Bytes> raw2;
    REQUIRE(viewer.wait_for<wire::Snapshot>(
        &snap2,
        [&](const wire::Snapshot& s) { return s.view == "program.probe_confusion" && s.seq > snap1.seq; }, 5000,
        &raw2));
    REQUIRE(snap2.data.size == 100 * sizeof(float));
    std::array<float, 100> got2{};
    std::memcpy(got2.data(), snap2.data.data, 100 * sizeof(float));
    for (size_t k = 0; k < 100; ++k) {
        CHECK(got2[k] == doctest::Approx(expected2[k]));
    }

    // Remove the program cleanly.
    wire::Program rem;
    rem.request_id = 3;
    rem.op = CALIPER_NET_PROGRAM_REMOVE;
    rem.id = "probe_confusion";
    REQUIRE(viewer.send(rem));
    wire::ProgramState ps_empty;
    REQUIRE(viewer.wait_for<wire::ProgramState>(
        &ps_empty, [](const wire::ProgramState& ps) { return ps.programs.size() == 0; }, 5000));

    viewer.close();
    sess.close();
}
