// test_cpp_torch.cpp: tests for header-only <caliper/torch.hpp> (from_torch on
// CPU and zero-copy MPS, GPU program on MPS torch::Tensors, and one-line
// caliper::watch(model, optimizer) on Conv2d + Linear).
#include <caliper/torch.hpp>

#ifdef CALIPER_CPP_CUDA_READER
#  include "caliper/live.h"
#  include "renderer/cuda_driver.h"
#  include <c10/cuda/CUDACachingAllocator.h>
#  include <c10/cuda/CUDAStream.h>
#  include <cuda_runtime_api.h>
#  include <fstream>
#  include <future>
#  include <spawn.h>
#  include <sstream>
#  include <sys/socket.h>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

// LibTorch's c10 logging defines CHECK(...); undefine it before doctest.h.
#ifdef CHECK
#  undef CHECK
#endif
#if defined(__linux__)
#  define DOCTEST_CONFIG_IMPLEMENT
#  include "../../tests/gpu_skip.h"
CALIPER_GPU_TEST_MAIN()
#else
#  define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#  include <doctest/doctest.h>
#endif
#include "../../tests/test_notice.h"

#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#include "sha256.h"
#if !defined(_WIN32)
#  include "test_viewer_helper.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace wire = caliper_net::wire;
using caliper_net::Json;

namespace {

struct TinyConvNetImpl : torch::nn::Module {
    torch::nn::Conv2d conv1{nullptr};
    torch::nn::Linear fc1{nullptr};

    TinyConvNetImpl() {
        conv1 = register_module("conv1", torch::nn::Conv2d(torch::nn::Conv2dOptions(1, 4, 3).padding(1)));
        fc1 = register_module("fc1", torch::nn::Linear(4 * 4 * 4, 10));
    }

    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(conv1->forward(x));
        x = x.reshape({x.size(0), -1});
        return fc1->forward(x);
    }
};
TORCH_MODULE(TinyConvNet);

const char* kMpsConfusionWgsl = R"wgsl(
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> labels: array<i32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(1)
fn compute_confusion() {
    for (var k = 0u; k < 100u; k = k + 1u) {
        out[k] = 0.0;
    }
    let n = min(arrayLength(&labels), arrayLength(&logits) / 10u);
    for (var i = 0u; i < n; i = i + 1u) {
        let tc = labels[i];
        if (tc >= 0 && tc < 10) {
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
            let idx = u32(tc) * 10u + best_c;
            out[idx] = out[idx] + 1.0;
        }
    }
}
)wgsl";

bool has_view(const wire::Views& v, const std::string& name) {
    for (const auto& item : v.list) {
        if (item.name == name) return true;
    }
    return false;
}

}  // namespace

TEST_CASE("from_torch converts contiguous, strided, and typed CPU tensors cleanly") {
    auto t_base = torch::arange(1, 7, torch::kFloat32).reshape({3, 2});
    auto t_strided = t_base.t();  // shape (2, 3), non-contiguous
    CHECK_FALSE(t_strided.is_contiguous());
    auto tv = caliper::from_torch(t_strided);
    CHECK(tv.device.is_cpu());
    CHECK(tv.dtype == caliper::DType::F32);
    CHECK(tv.shape == std::vector<int64_t>{2, 3});
    CHECK_FALSE(tv.is_contiguous());
    CHECK(tv.data != nullptr);

    auto t_u8 = torch::zeros({4, 5, 3}, torch::kUInt8);
    auto tv_u8 = caliper::from_torch(t_u8);
    CHECK(tv_u8.dtype == caliper::DType::U8);
    CHECK(tv_u8.shape == std::vector<int64_t>{4, 5, 3});
}

#if !defined(_WIN32)
TEST_CASE("from_torch and tensor overloads work on CPU (contiguous, strided, typed)") {
    caliper::Session sess;
    caliper::ServeOptions serve_opts;
    serve_opts.port = 0;
    serve_opts.script = "torch_cpu_test";
    sess.serve(serve_opts);

    // Strided transposed float tensor
    auto t_base = torch::arange(1, 7, torch::kFloat32).reshape({3, 2});
    auto t_strided = t_base.t();  // shape (2, 3), non-contiguous
    CHECK_FALSE(t_strided.is_contiguous());
    caliper::ShowOptions show_now;
    show_now.rate_hz = 0.0;
    REQUIRE(caliper::show(sess, t_strided, "hm", show_now));

    // Points + scalar aux
    auto pts = torch::tensor({{0.0f, 1.0f, 2.0f}, {3.0f, 4.0f, 5.0f}}, torch::kFloat32);
    auto aux = torch::tensor({0.2f, 0.8f}, torch::kFloat32);
    caliper::PointsOptions pts_now;
    pts_now.rate_hz = 0.0;
    REQUIRE(caliper::points(sess, pts, aux, "cloud", pts_now));

    // Series from tensor + Histogram from tensor
    auto ser = torch::tensor({1.25f, 0.75f, 0.5f}, torch::kFloat32);
    REQUIRE(caliper::series(sess, ser, "curve"));
    auto hvals = torch::linspace(0.0f, 1.0f, 32);
    caliper::HistogramOptions hist_opts;
    hist_opts.bins = 8;
    hist_opts.min = 0.0;
    hist_opts.max = 1.0;
    hist_opts.rate_hz = 0.0;
    REQUIRE(caliper::histogram(sess, hvals, "dist", hist_opts));

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));
    wire::Views views;
    REQUIRE(viewer.wait_for<wire::Views>(&views));
    CHECK(has_view(views, "hm"));
    CHECK(has_view(views, "cloud"));
    CHECK(has_view(views, "curve"));
    CHECK(has_view(views, "dist"));

    // Verify strided tensor arrived transposed accurately
    wire::Subscribe sub;
    sub.sub = 1;
    sub.view = "hm";
    sub.request_id = 1;
    REQUIRE(viewer.send(sub));

    wire::Snapshot snap;
    std::shared_ptr<const caliper_net::Bytes> raw;
    REQUIRE(viewer.wait_for<wire::Snapshot>(&snap, [](const wire::Snapshot& s) { return s.view == "hm"; }, 5000,
                                            &raw));
    CHECK(snap.data.shape == std::vector<int64_t>{2, 3});
    float got[6];
    std::memcpy(got, snap.data.data, sizeof(got));
    CHECK(got[0] == doctest::Approx(1.0f));
    CHECK(got[1] == doctest::Approx(3.0f));
    CHECK(got[2] == doctest::Approx(5.0f));
    CHECK(got[3] == doctest::Approx(2.0f));
    CHECK(got[4] == doctest::Approx(4.0f));
    CHECK(got[5] == doctest::Approx(6.0f));

    viewer.close();
    sess.close();
}

#if defined(__APPLE__)
TEST_CASE("from_torch zero-copy MPS tensors stream views and drive GPU confusion program") {
    if (!torch::mps::is_available()) {
        std::cout << "MPS test skipped: torch::mps::is_available() is false\n";
        return;
    }

    caliper::Session sess;
    caliper::ServeOptions serve_opts;
    serve_opts.port = 0;
    serve_opts.script = "torch_mps_test";
    serve_opts.control = true;
    serve_opts.programs = true;
    sess.serve(serve_opts);
    sess.set_pre_program_sync([]() { torch::mps::commit(); });

    // Show an MPS heatmap via lazy to_cpu staging
    auto mps_hm = torch::arange(1.0f, 17.0f, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kMPS))
                      .reshape({4, 4});
    auto tv_hm = caliper::from_torch(mps_hm);
    CHECK(tv_hm.device.is_metal());
    CHECK(tv_hm.native_handle != nullptr);
    caliper::ShowOptions show_now;
    show_now.rate_hz = 0.0;
    REQUIRE(caliper::show(sess, mps_hm, "mps_hm", show_now));

    // Publish MPS logits & labels zero-copy via DLPack and execute WGSL confusion kernel
    constexpr int64_t N = 256;
    auto logits_cpu = torch::zeros({N, 10}, torch::kFloat32);
    auto labels_cpu = torch::zeros({N}, torch::kInt32);
    auto logits_acc = logits_cpu.accessor<float, 2>();
    auto labels_acc = labels_cpu.accessor<int32_t, 1>();
    std::array<float, 100> expected{};
    for (int64_t i = 0; i < N; ++i) {
        const int32_t tc = static_cast<int32_t>(i % 10);
        const int32_t pc = (i % 4 == 0) ? ((tc + 2) % 10) : tc;
        labels_acc[i] = tc;
        logits_acc[i][pc] = 4.0f;
        expected[static_cast<size_t>(tc * 10 + pc)] += 1.0f;
    }

    auto logits_mps = logits_cpu.to(torch::kMPS);
    auto labels_mps = labels_cpu.to(torch::kMPS);
    torch::mps::synchronize();

    caliper::publish(sess, "probe.logits", logits_mps);
    caliper::publish(sess, "probe.labels", labels_mps);

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));
    wire::Views init_views;
    REQUIRE(viewer.wait_for<wire::Views>(&init_views));

    // Install WGSL confusion program
    wire::Program p;
    p.request_id = 1;
    p.op = CALIPER_NET_PROGRAM_SET;
    p.id = "mps_confusion";
    p.wgsl = std::string(kMpsConfusionWgsl);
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

    REQUIRE(viewer.send(p));
    wire::ProgramState ps_ack;
    REQUIRE(viewer.wait_for<wire::ProgramState>(
        &ps_ack, [](const wire::ProgramState& ps) { return ps.request_id.value_or(0) == 1; }, 5000));

    sess.step();
    CHECK(sess.producer_loaded());

    wire::Views views2;
    REQUIRE(viewer.wait_for<wire::Views>(
        &views2, [](const wire::Views& v) { return has_view(v, "program.mps_confusion"); }, 5000));

    wire::Subscribe sub;
    sub.sub = 1;
    sub.view = "program.mps_confusion";
    sub.request_id = 2;
    REQUIRE(viewer.send(sub));

    wire::Snapshot snap;
    std::shared_ptr<const caliper_net::Bytes> raw;
    REQUIRE(viewer.wait_for<wire::Snapshot>(
        &snap, [](const wire::Snapshot& s) { return s.view == "program.mps_confusion"; }, 5000, &raw));
    CHECK(snap.data.shape == std::vector<int64_t>{10, 10});
    REQUIRE(snap.data.size == 100 * sizeof(float));
    std::array<float, 100> got{};
    std::memcpy(got.data(), snap.data.data, 100 * sizeof(float));
    for (size_t k = 0; k < 100; ++k) {
        CHECK(got[k] == doctest::Approx(expected[k]));
    }

    viewer.close();
    sess.close();
}
#endif

TEST_CASE("caliper::watch(model, optimizer) streams views, series, model scene, live lr control, and pause/step") {
    torch::manual_seed(42);
    TinyConvNet model;
    torch::optim::SGD optimizer(model->parameters(), torch::optim::SGDOptions(0.01));

    caliper::Session sess;
    sess.set_release_grace_ms(200);
    // One-line watch on model + optimizer (starts serve() automatically on sess!)
    caliper::WatchOptions watch_opts;
    watch_opts.rate_hz = 0.0;
    watch_opts.session = &sess;
    auto handle = caliper::watch(*model, optimizer, watch_opts);
    REQUIRE(handle.active());
    REQUIRE(sess.serving());
    CHECK(handle.modules().size() == 2);

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));

    // Subscribe to `model` scene early to catch boxes
    wire::Views init_views;
    REQUIRE(viewer.wait_for<wire::Views>(&init_views));
    CHECK(has_view(init_views, "weights"));
    CHECK(has_view(init_views, "activations"));
    CHECK(has_view(init_views, "model"));

    // Initial CONTROLS snapshot immediately includes `lr` with max >= 2.0 (registered before serve()).
    wire::Controls init_controls;
    REQUIRE(viewer.wait_for<wire::Controls>(&init_controls));
    bool found_lr_ctrl = false;
    double lr_max = 0.0;
    for (const Json& p : init_controls.params.items()) {
        if (const Json* nm = p.find("name"); nm && nm->is_string() && nm->as_string() == "lr") {
            found_lr_ctrl = true;
            if (const Json* mx = p.find("max"); mx && mx->is_number()) lr_max = mx->as_double();
        }
    }
    CHECK(found_lr_ctrl);
    CHECK(lr_max >= 2.0);

    wire::Subscribe sub_scene;
    sub_scene.sub = 1;
    sub_scene.view = "model";
    sub_scene.request_id = 1;
    REQUIRE(viewer.send(sub_scene));
    wire::SceneUpdate init_boxes;
    REQUIRE(viewer.wait_for<wire::SceneUpdate>(
        &init_boxes, [](const wire::SceneUpdate& u) { return u.part == "boxes" && u.path == "modules"; }, 5000));
    CHECK(init_boxes.piece.find("name")->as_string() == "boxes");

    // Run 2 standard training steps (zero manual caliper calls inside loop!)
    auto x = torch::randn({4, 1, 4, 4});
    auto y = torch::tensor({0, 1, 2, 3}, torch::kLong);
    for (int s = 0; s < 2; ++s) {
        optimizer.zero_grad();
        auto logits = model->forward(x);
        auto loss = torch::nll_loss(torch::log_softmax(logits, 1), y);
        loss.backward();
        optimizer.step();
    }
    CHECK(sess.current_step() == 2);

    // Verify VIEWS now includes conv1.act, fc1.act, loss, lr, weights, model
    wire::Views live_views;
    REQUIRE(viewer.wait_for<wire::Views>(
        &live_views,
        [](const wire::Views& v) {
            return has_view(v, "conv1.act") && has_view(v, "fc1.act") && has_view(v, "loss") &&
                   has_view(v, "lr") && has_view(v, "weights") && has_view(v, "model");
        },
        5000));

    // Subscribe to `loss`, `lr`, `conv1.act`, and `weights`
    auto sub_view = [&](uint32_t sub_id, const std::string& name, uint32_t rid) {
        wire::Subscribe s;
        s.sub = sub_id;
        s.view = name;
        s.request_id = rid;
        REQUIRE(viewer.send(s));
    };
    sub_view(2, "loss", 2);
    sub_view(3, "lr", 3);
    sub_view(4, "conv1.act", 4);
    sub_view(5, "weights", 5);

    wire::Series loss_ser;
    std::shared_ptr<const caliper_net::Bytes> loss_raw;
    REQUIRE(viewer.wait_for<wire::Series>(
        &loss_ser, [](const wire::Series& s) { return s.view == "loss" && s.total >= 2; }, 5000, &loss_raw));
    CHECK(loss_ser.total == 2);

    wire::Series lr_ser;
    std::shared_ptr<const caliper_net::Bytes> lr_raw;
    REQUIRE(viewer.wait_for<wire::Series>(
        &lr_ser, [](const wire::Series& s) { return s.view == "lr" && s.total >= 2; }, 5000, &lr_raw));
    float lr_vals[2];
    std::memcpy(lr_vals, lr_ser.values.data, sizeof(lr_vals));
    CHECK(lr_vals[0] == doctest::Approx(0.01f));

    wire::Snapshot act_snap;
    std::shared_ptr<const caliper_net::Bytes> act_raw;
    REQUIRE(viewer.wait_for<wire::Snapshot>(
        &act_snap, [](const wire::Snapshot& s) { return s.view == "conv1.act"; }, 5000, &act_raw));
    CHECK(act_snap.data.shape == std::vector<int64_t>{4, 4});  // 4-D (4,4,4,4) indexed to (4,4)

    wire::Snapshot w_snap;
    std::shared_ptr<const caliper_net::Bytes> w_raw;
    REQUIRE(viewer.wait_for<wire::Snapshot>(
        &w_snap, [](const wire::Snapshot& s) { return s.view == "weights"; }, 5000, &w_raw));
    CHECK(w_snap.data.shape == std::vector<int64_t>{4, 9});  // conv1.weight (4,1,3,3) -> (4,9)

    // Live viewer CONTROL `set` on `lr` (0.5 > 0.01*10, within [start_lr/1000, max(start_lr*10, 2.0)])
    wire::Control set_lr;
    set_lr.request_id = 10;
    set_lr.op = CALIPER_NET_OP_SET;
    set_lr.name = "lr";
    set_lr.value = Json(0.5);
    REQUIRE(viewer.send(set_lr));
    wire::ControlReply lr_ack;
    REQUIRE(viewer.wait_for<wire::ControlReply>(
        &lr_ack, [](const wire::ControlReply& r) { return r.request_id == 10; }, 5000));
    CHECK(lr_ack.status == CALIPER_NET_STATUS_OK);

    // Run step 3 -> pending lr applies before optimizer.step()!
    optimizer.zero_grad();
    auto loss3 = torch::nll_loss(torch::log_softmax(model->forward(x), 1), y);
    loss3.backward();
    optimizer.step();
    CHECK(optimizer.param_groups()[0].options().get_lr() == doctest::Approx(0.5));

    wire::Series lr_ser2;
    std::shared_ptr<const caliper_net::Bytes> lr_raw2;
    REQUIRE(viewer.wait_for<wire::Series>(
        &lr_ser2, [](const wire::Series& s) { return s.view == "lr" && s.total >= 3; }, 5000, &lr_raw2));
    REQUIRE(lr_ser2.values.size >= sizeof(float));
    float last_lr = 0.0f;
    std::memcpy(&last_lr, lr_ser2.values.data + lr_ser2.values.size - sizeof(float), sizeof(float));
    CHECK(last_lr == doctest::Approx(0.5f));

    // Live viewer `pause` + `step(1)` + `resume` on training thread
    {
        std::atomic<int> bg_steps{0};
        std::atomic<bool> in_backward{false};
        std::atomic<bool> stop_bg{false};
        struct BgGuard {
            std::atomic<bool>& stop;
            caliper::Session& s;
            std::thread t;
            ~BgGuard() {
                stop.store(true);
                s.resume();
                if (t.joinable()) t.join();
            }
        } bg{stop_bg, sess, std::thread([&]() {
                 while (!stop_bg.load()) {
                     optimizer.zero_grad();
                     auto l = torch::nll_loss(torch::log_softmax(model->forward(x), 1), y);
                     in_backward.store(true, std::memory_order_release);
                     l.backward();
                     in_backward.store(false, std::memory_order_release);
                     optimizer.step();
                     bg_steps.fetch_add(1, std::memory_order_release);
                 }
             })};

        wire::Control cp;
        cp.request_id = 20;
        cp.op = CALIPER_NET_OP_PAUSE;
        REQUIRE(viewer.send(cp));
        wire::Controls paused_c;
        REQUIRE(viewer.wait_for<wire::Controls>(
            &paused_c,
            [](const wire::Controls& c) { return caliper_test::controls_run_state(c) == CALIPER_NET_RUN_PAUSED; },
            5000));
        CHECK(sess.paused());
        CHECK(in_backward.load(std::memory_order_acquire));
        const int frozen = bg_steps.load(std::memory_order_acquire);

        // Apply a param update while paused to deterministically confirm wait_while_paused() is active
        // without advancing bg_steps.
        wire::Control set_lr_paused;
        set_lr_paused.request_id = 201;
        set_lr_paused.op = CALIPER_NET_OP_SET;
        set_lr_paused.name = "lr";
        set_lr_paused.value = Json(0.02);
        REQUIRE(viewer.send(set_lr_paused));
        wire::ControlReply set_lr_rep;
        REQUIRE(viewer.wait_for<wire::ControlReply>(
            &set_lr_rep, [](const wire::ControlReply& r) { return r.request_id == 201; }, 5000));
        CHECK(set_lr_rep.status == CALIPER_NET_STATUS_OK);
        wire::Controls applied_c;
        REQUIRE(viewer.wait_for<wire::Controls>(
            &applied_c,
            [](const wire::Controls& c) {
                if (caliper_test::controls_run_state(c) != CALIPER_NET_RUN_PAUSED) return false;
                for (const Json& p : c.params.items()) {
                    if (p.find("name") && p.find("name")->as_string() == "lr" && p.find("pending") == nullptr &&
                        p.find("value") && std::fabs(p.find("value")->as_double() - 0.02) < 1e-6) {
                        return true;
                    }
                }
                return false;
            },
            5000));
        CHECK(bg_steps.load(std::memory_order_acquire) == frozen);

        wire::Control cs;
        cs.request_id = 21;
        cs.op = CALIPER_NET_OP_STEP;
        cs.count = 1;
        REQUIRE(viewer.send(cs));
        wire::Controls repaused;
        REQUIRE(viewer.wait_for<wire::Controls>(
            &repaused,
            [&](const wire::Controls& c) {
                return caliper_test::controls_run_state(c) == CALIPER_NET_RUN_PAUSED &&
                       bg_steps.load(std::memory_order_acquire) >= frozen + 1;
            },
            5000));
        CHECK(bg_steps.load(std::memory_order_acquire) == frozen + 1);

        stop_bg.store(true);
        wire::Control cr;
        cr.request_id = 22;
        cr.op = CALIPER_NET_OP_RESUME;
        REQUIRE(viewer.send(cr));
    }

    handle.remove();
    CHECK_FALSE(handle.active());
    viewer.close();
    sess.close();
}

TEST_CASE("regression: caliper::watch with gradients=true skips 1-D biases, omits interventions cap, and cleans up") {
    torch::manual_seed(7);
    TinyConvNet model;
    torch::optim::SGD optimizer(model->parameters(), torch::optim::SGDOptions(0.01));

    caliper::Session sess;
    caliper::WatchOptions wopts;
    wopts.gradients = true;
    wopts.rate_hz = 0.0;
    wopts.session = &sess;
    auto handle = caliper::watch(*model, optimizer, wopts);
    REQUIRE(handle.active());

    caliper_test::TestViewer viewer;
    wire::Welcome welcome;
    REQUIRE(viewer.connect(sess.stream_url(), 5000, &welcome));
    // Must NOT advertise unimplemented interventions capability.
    CHECK(std::find(welcome.capabilities.begin(), welcome.capabilities.end(), CALIPER_NET_CAP_INTERVENTIONS) ==
          welcome.capabilities.end());

    auto x = torch::randn({4, 1, 4, 4});
    auto y = torch::tensor({0, 1, 2, 3}, torch::kLong);
    for (int s = 0; s < 2; ++s) {
        optimizer.zero_grad();
        auto logits = model->forward(x);
        auto loss = torch::nll_loss(torch::log_softmax(logits, 1), y);
        loss.backward();
        optimizer.step();
    }

    wire::Views views;
    REQUIRE(viewer.wait_for<wire::Views>(
        &views,
        [](const wire::Views& v) {
            return has_view(v, "conv1.weight.grad") && has_view(v, "fc1.weight.grad") && has_view(v, "gradients");
        },
        5000));
    // 1-D bias parameters must NOT create .grad heatmap views.
    CHECK_FALSE(has_view(views, "conv1.bias.grad"));
    CHECK_FALSE(has_view(views, "fc1.bias.grad"));

    wire::Subscribe sg;
    sg.sub = 1;
    sg.view = "conv1.weight.grad";
    sg.request_id = 1;
    REQUIRE(viewer.send(sg));
    wire::Snapshot gsnap;
    std::shared_ptr<const caliper_net::Bytes> graw;
    REQUIRE(viewer.wait_for<wire::Snapshot>(
        &gsnap, [](const wire::Snapshot& s) { return s.view == "conv1.weight.grad"; }, 5000, &graw));
    CHECK(gsnap.data.shape == std::vector<int64_t>{4, 9});
    CHECK(gsnap.data.dtype == CALIPER_NET_DTYPE_F32);

    handle.remove();
    CHECK_FALSE(handle.active());

    wire::Views after_remove;
    REQUIRE(viewer.wait_for<wire::Views>(
        &after_remove,
        [](const wire::Views& v) {
            return !has_view(v, "conv1.act") && !has_view(v, "conv1.weight.grad") && !has_view(v, "weights") &&
                   !has_view(v, "gradients") && !has_view(v, "model") && !has_view(v, "loss") && !has_view(v, "lr");
        },
        5000));

    viewer.close();
    sess.close();
}
#endif

TEST_CASE("regression: WatchHandle outliving a destroyed Session does not UAF") {
    TinyConvNet model;
    caliper::WatchHandle handle;
    {
        caliper::Session ephemeral;
        caliper::WatchOptions wopts;
        wopts.gradients = true;
        wopts.rate_hz = 0.0;
        wopts.session = &ephemeral;
        handle = caliper::watch(*model, wopts);
        REQUIRE(handle.active());
    }
    // Session is now destroyed; forward pass and handle.remove() must be safe no-ops.
    auto x = torch::randn({2, 1, 4, 4});
    auto y = model->forward(x);
    CHECK(y.sizes() == torch::IntArrayRef({2, 10}));
    handle.remove();
    CHECK_FALSE(handle.active());
}

#if defined(__linux__)
namespace {

struct Observation {
    std::atomic<int> host_reads{0};
    std::atomic<int> begins{0};
    std::atomic<int> writes{0};
    std::array<uintptr_t, 3> addresses{};
    bool fail = false;
};

// Observe the real adapter at its two boundaries. A CPU slot copier can
// produce the same bytes, but cannot supply these CUDA destination tensors.
struct ObservedWrite final : caliper::detail::CudaWrite {
    std::unique_ptr<caliper::detail::CudaWrite> writer;
    std::shared_ptr<Observation> trace;

    void enqueue(const caliper::detail::CudaSlot& dst, caliper::TensorView& input,
                 caliper::TensorView* aux) override {
        ++trace->writes;
        writer->enqueue(dst, input, aux);
        auto& real = dynamic_cast<caliper::detail::TorchWrite&>(*writer);
        size_t i = 0;
        for (const auto& t : {real.payload, real.labels, real.stats}) {
            if (t.defined()) {
                REQUIRE(t.is_cuda());
                CHECK(t.get_device() == input.device.index);
                trace->addresses[i] = reinterpret_cast<uintptr_t>(t.data_ptr());
            }
            ++i;
        }
        auto track = [&](caliper::TensorView& view) {
            auto* observation = view.to_cpu.target<caliper::detail::CudaObservation>();
            REQUIRE(observation);
            observation->host = [read = observation->host, log = trace] {
                ++log->host_reads;
                return read();
            };
        };
        track(input);
        if (aux && aux->device.is_cuda()) track(*aux);
        // Fail after the real kernels and their event. The session must give
        // the slot back when the event completes, and never publish it.
        if (trace->fail) throw std::runtime_error("injected failure after the slot write");
    }

    caliper::detail::Completion query() noexcept override { return writer->query(); }
};

caliper::TensorView observe(const torch::Tensor& x, const std::shared_ptr<Observation>& trace) {
    auto tv = caliper::from_torch(x);
    auto* stage = tv.to_cpu.target<caliper::detail::CudaStage>();
    REQUIRE(stage);
    stage->host = [trace, read = stage->host] {
        ++trace->host_reads;
        return read();
    };
    stage->begin = [trace, begin = stage->begin](const auto& input, const auto* aux) {
        ++trace->begins;
        auto op = std::make_unique<ObservedWrite>();
        op->writer = begin(input, aux);
        op->trace = trace;
        return op;
    };
    return tv;
}

}  // namespace

TEST_CASE("CUDA views copy on the caller thread unless a supported local session writes the slot") {
    if (!torch::cuda::is_available() || caliper_test::force_no_gpu() ||
        !caliper::detail::CaptureCheck<c10::Stream>::available)
        CALIPER_SKIP_NO_GPU("CUDA LibTorch with stream capture queries is unavailable");

    caliper::Session session;
    session.serve();
    auto trace = std::make_shared<Observation>();
    auto xy = torch::arange(1, 5, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat)).view({2, 2});
    auto labels = torch::arange(2, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kLong));
    caliper::PointsOptions opts;
    opts.classes = 2;
    opts.rate_hz = 0;
    auto emit = [&] {
        return session.points(observe(xy, trace), caliper::from_torch(labels), "embedding", opts);
    };
    // A network-only session copies on the caller thread. No slot writer,
    // worker or event fence takes part.
    REQUIRE(emit());
    CHECK(trace->host_reads.load() == 1);
    CHECK(trace->begins.load() == 0);
    xy.add_(10);
    labels.fill_(1);

    auto hist = std::make_shared<Observation>();
    caliper::HistogramOptions bins;
    bins.bins = 4;
    REQUIRE(session.histogram(observe(torch::arange(4, xy.options()), hist), "hist", bins));
    CHECK(hist->host_reads.load() == 1);
    CHECK(hist->begins.load() == 0);
    auto heat = std::make_shared<Observation>();
    caliper::ShowOptions plain;
    plain.rate_hz = 0;
    REQUIRE(session.show(observe(torch::ones({2, 2}, xy.options()), heat), "heat", plain));
    CHECK(heat->host_reads.load() == 1);
    CHECK(heat->begins.load() == 0);

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(session.stream_url()));
    CHECK_FALSE(session.local_attached());
    wire::Views views;
    REQUIRE(viewer.wait_for<wire::Views>(&views));
    REQUIRE(has_view(views, "embedding"));
    wire::Subscribe sub;
    sub.request_id = sub.sub = 1;
    sub.view = "embedding";
    REQUIRE(viewer.send(sub));
    wire::ViewReply reply;
    REQUIRE(viewer.wait_for<wire::ViewReply>(&reply));
    REQUIRE(reply.error.is_null());
    REQUIRE(reply.sub == 1);
    REQUIRE(reply.view == sub.view);

    auto check = [&](const std::vector<float>& coords, const std::vector<float>& expected_labels) {
        wire::Snapshot snap;
        std::shared_ptr<const caliper_net::Bytes> raw;
        REQUIRE(viewer.wait_for<wire::Snapshot>(&snap, [](const auto& s) { return s.sub == 1; }, 5000, &raw));
        REQUIRE(snap.data.shape == std::vector<int64_t>{2, 2});
        REQUIRE(snap.aux.has_value());
        REQUIRE(snap.aux->shape == std::vector<int64_t>{2});
        CHECK(std::memcmp(snap.data.data, coords.data(), coords.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(snap.aux->data, expected_labels.data(), expected_labels.size() * sizeof(float)) == 0);
    };
    // The late subscription receives the host copy of the call.
    check({1, 2, 3, 4}, {0, 1});
    CHECK(trace->host_reads.load() == 1);

    // Token-only sessions cannot admit a CUDA reader, so they keep the host route.
    caliper::LocalOptions local;
    local.write_session_file = false;
    session.open_local(local);
    REQUIRE(emit());
    CHECK(trace->host_reads.load() == 2);
    CHECK(trace->begins.load() == 0);
    CHECK(trace->addresses[0] == 0);
    check({11, 12, 13, 14}, {1, 1});
#ifdef CALIPER_CPP_CUDA_READER
    if (caliper_host::cudadrv::query_device(xy.get_device()).ats_access) {
        local.write_session_file = true;
        local.data_dir = CALIPER_CPP_TEST_SCRATCH_DIR;
        session.open_local(local);
        REQUIRE(emit());
        CHECK(trace->begins.load() == 1);
        for (auto address : trace->addresses) CHECK(address != 0);
        // Only the active subscription reads host data, after the event.
        check({11, 12, 13, 14}, {1, 1});
        CHECK(trace->host_reads.load() == 4);

        // A generic CUDA label view stages through its own host callback.
        int label_reads = 0;
        const std::vector<float> host_labels = {1, 0};
        caliper::TensorView generic;
        generic.device = caliper::Device::cuda(xy.get_device());
        generic.shape = {2};
        generic.to_cpu = [&] {
            ++label_reads;
            return caliper::TensorView::from_vector(host_labels);
        };
        REQUIRE(session.points(observe(xy, trace), generic, "embedding", opts));
        CHECK(label_reads == 1);
        CHECK(trace->begins.load() == 2);
        check({11, 12, 13, 14}, {1, 0});

        // An image takes the host transform, so it keeps the host route.
        auto image = std::make_shared<Observation>();
        auto rgb = torch::zeros({4, 4, 3}, xy.options().dtype(torch::kUInt8));
        REQUIRE(session.show(observe(rgb, image), "image", plain));
        CHECK(image->host_reads.load() == 1);
        CHECK(image->begins.load() == 0);
    }
#endif
    viewer.close();
}
#endif

#ifdef CALIPER_CPP_CUDA_READER
namespace {

using Floats = std::vector<float>;
// The limit of each wait in these tests. It is the default wait of
// TestViewer::wait_for in test_viewer_helper.h.
constexpr std::chrono::milliseconds kWait{5000};

struct Frame {
    uint64_t id, seq;
    unsigned slot;
    std::array<Floats, 3> expected;
};

uint64_t digest(const Floats& values) {
    uint64_t result = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
    for (size_t i = 0; i < values.size() * sizeof(float); ++i)
        result = (result ^ bytes[i]) * 1099511628211ULL;
    return result;
}

// Relate the actual producer tensor address and the reader kernel input to
// the same inode and file offset. The processes need not share virtual addresses.
std::pair<uint64_t, uint64_t> backing(pid_t pid, uintptr_t address) {
    std::ifstream maps("/proc/" + std::to_string(pid) + "/maps");
    std::string line;
    while (std::getline(maps, line)) {
        unsigned long start, end, offset, inode;
        if (std::sscanf(line.c_str(), "%lx-%lx %*s %lx %*s %lu", &start, &end, &offset, &inode) == 4 &&
            start <= address && address < end) {
            REQUIRE(inode != 0);
            return {inode, offset + address - start};
        }
    }
    FAIL("missing slot mapping");
    return {};
}

struct Reader {
    int fd = -1;
    pid_t pid = -1;

    void start(const caliper::Session& session, int device) {
        int pair[2];
        REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        fd = pair[0];
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_addclose(&actions, fd);
        for (int target : {STDIN_FILENO, STDOUT_FILENO})
            posix_spawn_file_actions_adddup2(&actions, pair[1], target);
        posix_spawn_file_actions_addclose(&actions, pair[1]);
        auto token = session.local_session(), file = session.local_session_file(), ordinal = std::to_string(device);
        const char* args[] = {CALIPER_CPP_CUDA_READER, "--read-cuda", token.c_str(), file.c_str(),
                              ordinal.c_str(), nullptr};
        int rc = posix_spawn(&pid, args[0], &actions, nullptr, const_cast<char* const*>(args), environ);
        posix_spawn_file_actions_destroy(&actions);
        close(pair[1]);
        REQUIRE(rc == 0);
        REQUIRE(line() == "ready " + std::to_string(pid) + " " + ordinal);
        REQUIRE(session.local_attached());
    }

    ~Reader() {
        if (fd >= 0) close(fd);
        if (pid > 0) {
            int status = 0;
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
            CHECK(status == 0);
        }
    }

    std::string line(const std::string& command = {}) {
        if (!command.empty()) {
            const auto request = command + "\n";
            REQUIRE(send(fd, request.data(), request.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(request.size()));
        }
        std::string result;
        char c;
        while (recv(fd, &c, 1, 0) == 1) {
            if (c == '\n') return result;
            result += c;
        }
        FAIL("POSIX reader disconnected");
        return {};
    }

    Frame hold(const std::string& view, uint64_t sequence, const Observation& trace,
               Floats data, Floats stats, Floats aux = {}) {
        REQUIRE(trace.host_reads.load() == 0);
        REQUIRE(trace.addresses[0] != 0);
        std::string response;
        const auto deadline = std::chrono::steady_clock::now() + kWait;
        do { response = line(view); } while (response == "pending" && std::chrono::steady_clock::now() < deadline);
        REQUIRE(response != "pending");
        std::istringstream in(response);
        Frame frame{};
        frame.expected = {std::move(data), std::move(aux), std::move(stats)};
        std::string state;
        uintptr_t context, base;
        uint64_t length;
        REQUIRE(bool(in >> state >> frame.id >> frame.seq >> frame.slot >> context >> base >> length));
        REQUIRE(state == "held");
        REQUIRE(frame.seq == sequence);
        REQUIRE(frame.slot < CALIPER_LIVE_SLOTS);
        CHECK(context != 0);
        for (size_t i = 0; i < frame.expected.size(); ++i) {
            uintptr_t address;
            uint64_t bytes;
            REQUIRE(bool(in >> address >> bytes));
            REQUIRE(bytes == frame.expected[i].size() * sizeof(float));
            if (!bytes) continue;
            REQUIRE(address >= base);
            REQUIRE(address - base <= length);
            REQUIRE(bytes <= length - (address - base));
            CHECK(backing(getpid(), trace.addresses[i]) == backing(pid, address));
        }
        return frame;
    }

    // The reply to a view request that must return no frame. A frame that
    // arrived is released, so that the reader can end.
    void expect(const std::string& view, const std::string& reply) {
        const auto state = line(view);
        CHECK(state == reply);
        if (state.rfind("held", 0) == 0) line("finish");
    }

    void finish(const Frame& frame) {
        std::istringstream in(line("finish"));
        uint64_t id, seq;
        REQUIRE(bool(in >> id >> seq));
        CHECK(id == frame.id);
        CHECK(seq == frame.seq);
        for (const auto& region : frame.expected) {
            uint64_t cpu, gpu;
            REQUIRE(bool(in >> cpu >> gpu));
            CHECK(cpu == digest(region));
            CHECK(gpu == digest(region));
        }
    }
};

struct WriterGate {
    std::promise<void> release;
    std::shared_future<void> released = release.get_future().share();
    explicit WriterGate(cudaStream_t stream) {
        auto wait = [](void* p) {
            std::unique_ptr<std::shared_future<void>> signal(static_cast<std::shared_future<void>*>(p));
            signal->wait();
        };
        auto signal = std::make_unique<std::shared_future<void>>(released);
        REQUIRE(cudaLaunchHostFunc(stream, wait, signal.get()) == cudaSuccess);
        signal.release();
    }
    ~WriterGate() { release.set_value(); }
};

// Declare the thread before the gate or the input that blocks it. The gate
// then opens first when a check fails, and the thread can end.
struct Joined {
    std::thread thread;
    ~Joined() {
        if (thread.joinable()) thread.join();
    }
};

// A generic device view whose host callback waits. The call that reads it
// stays between two blocks of the session until finish().
struct BlockedInput {
    std::promise<void> entered, release;
    std::future<void> reached = entered.get_future();
    std::shared_future<void> released = release.get_future().share();
    std::shared_ptr<Floats> values = std::make_shared<Floats>(4, 5.f);
    std::thread call;
    bool open = false;

    caliper::TensorView view(int ordinal) {
        caliper::TensorView tv;
        tv.device = caliper::Device::cuda(ordinal);
        tv.shape = {2, 2};
        tv.to_cpu = [this] {
            entered.set_value();
            released.wait();
            return caliper::TensorView::from_cpu(values->data(), caliper::DType::F32, {2, 2}, {}, values);
        };
        return tv;
    }

    void finish() {
        if (!open) release.set_value();
        open = true;
        if (call.joinable()) call.join();
    }

    ~BlockedInput() { finish(); }
};

// Launch a kernel on the writer stream and throw before an event records it.
// Only the stream can then prove that the kernel ended.
struct FailedLaunch final : caliper::detail::CudaWrite {
    FailedLaunch(c10::Stream writer, torch::Tensor target) : stream(writer), scratch(std::move(target)) {}
    c10::Stream stream;
    torch::Tensor scratch;

    void enqueue(const caliper::detail::CudaSlot&, caliper::TensorView&, caliper::TensorView*) override {
        c10::StreamGuard guard(stream);
        scratch.fill_(1);
        throw std::runtime_error("injected failure after the first kernel");
    }

    caliper::detail::Completion query() noexcept override {
        try {
            return stream.query() ? caliper::detail::Completion::Failed : caliper::detail::Completion::Pending;
        } catch (...) {
            return caliper::detail::Completion::Unknown;
        }
    }
};

// Let enqueue() succeed. Report failure only when the real write completes.
struct FailedCompletion final : caliper::detail::CudaWrite {
    FailedCompletion(std::unique_ptr<caliper::detail::CudaWrite> writer,
                     std::shared_ptr<std::promise<void>> retired)
        : writer(std::move(writer)), retired(std::move(retired)) {}

    ~FailedCompletion() override {
        writer.reset();
        retired->set_value();
    }

    void enqueue(const caliper::detail::CudaSlot& slot, caliper::TensorView& source,
                 caliper::TensorView* aux) override {
        writer->enqueue(slot, source, aux);
    }

    caliper::detail::Completion query() noexcept override {
        const auto state = writer->query();
        return state == caliper::detail::Completion::Ready ? caliper::detail::Completion::Failed : state;
    }

    std::unique_ptr<caliper::detail::CudaWrite> writer;
    std::shared_ptr<std::promise<void>> retired;
};

// Index 0 of the allocator statistics is the aggregate of all pools.
int64_t allocated_bytes(int ordinal) {
    return c10::cuda::CUDACachingAllocator::getDeviceStats(ordinal).allocated_bytes[0].current;
}

// The device of a test that holds a stream, or -1 when the test cannot run.
// Without the caching allocator, each LibTorch allocation or release can wait
// for the whole device, and thus for the held stream.
int held_stream_device() {
    if (!torch::cuda::is_available() || caliper_test::force_no_gpu() ||
        !caliper::detail::CaptureCheck<c10::Stream>::available) {
        CALIPER_NOTE_NO_GPU("CUDA LibTorch with stream capture queries is unavailable");
        return -1;
    }
    int ordinal = -1;
    REQUIRE(cudaGetDevice(&ordinal) == cudaSuccess);
    if (!caliper_host::cudadrv::query_device(ordinal).ats_access) {
        CALIPER_NOTE_NO_GPU("the selected device lacks pageable access through host page tables");
        return -1;
    }
    if (std::getenv("PYTORCH_NO_CUDA_MEMORY_CACHING")) {
        MESSAGE("PYTORCH_NO_CUDA_MEMORY_CACHING is set, so this held-stream test does not run");
        return -1;
    }
    return ordinal;
}

}  // namespace

TEST_CASE("CUDA local producer writes mapped slots in order for the independent POSIX reader") {
    if (!torch::cuda::is_available() || caliper_test::force_no_gpu() ||
        !caliper::detail::CaptureCheck<c10::Stream>::available)
        CALIPER_SKIP_NO_GPU("CUDA LibTorch with stream capture queries is unavailable");
    int ordinal = -1;
    REQUIRE(cudaGetDevice(&ordinal) == cudaSuccess);
    if (!caliper_host::cudadrv::query_device(ordinal).ats_access)
        CALIPER_SKIP_NO_GPU("the selected device lacks pageable access through host page tables");

    caliper::Session session;
    caliper::LocalOptions local;
    local.data_dir = CALIPER_CPP_TEST_SCRATCH_DIR;
    session.open_local(local);
    Reader reader;
    reader.start(session, ordinal);
    const auto device = torch::TensorOptions().device(torch::kCUDA, ordinal).dtype(torch::kFloat);
    const auto writer = c10::cuda::getStreamFromPool(false, ordinal);
    REQUIRE(writer != c10::cuda::getDefaultCUDAStream(ordinal));
    caliper::ShowOptions plain;
    plain.rate_hz = 0;
    auto emit = [&](float value, bool fail = false) {
        auto trace = std::make_shared<Observation>();
        trace->fail = fail;
        auto view = observe(torch::full({2, 2}, value, device), trace);
        if (fail) {
            CHECK_THROWS_AS(session.show(view, "heat", plain), std::runtime_error);
        } else {
            REQUIRE(session.show(view, "heat", plain));
        }
        return trace;
    };
    // Warm the default stream allocator before a host function holds the
    // other stream. A cold cudaMalloc can synchronize the device.
    auto warm = std::make_shared<Observation>();
    REQUIRE(session.show(observe(torch::zeros({2, 2}, device), warm), "warm", plain));
    reader.finish(reader.hold("warm", 1, *warm, Floats(4, 0), {0, 0}));
    session.remove("warm");
    // A held stream also holds every wait for the whole device. Without the
    // caching allocator, each LibTorch allocation or release in a view call can
    // wait for the whole device, and the hold ends only after that call.
    const bool held_streams = std::getenv("PYTORCH_NO_CUDA_MEMORY_CACHING") == nullptr;
    if (!held_streams) MESSAGE("PYTORCH_NO_CUDA_MEMORY_CACHING is set, so the held-stream checks do not run");
    if (held_streams) {
        c10::StreamGuard current(writer.unwrap());
        auto first = reader.hold("heat", 1, *emit(1), Floats(4, 1), {1, 1});
        std::shared_ptr<Observation> second;
        {
            WriterGate block(writer.stream());
            second = emit(2);
            CHECK(reader.line("heat") == "pending");
        }
        // No sender call and no network pump drives this publication.
        auto next = reader.hold("heat", 2, *second, Floats(4, 2), {2, 2});
        CHECK(first.id == next.id);
        CHECK(first.slot != next.slot);
        auto third = emit(3);
        // Two claims and the third acquisition or publication fill the ring.
        // The call starts no writer. Without a network transport it also
        // reads nothing from the device.
        auto busy = emit(4);
        CHECK(busy->writes.load() == 0);
        CHECK(busy->addresses[0] == 0);
        CHECK(busy->host_reads.load() == 0);
        reader.finish(first);
        reader.finish(next);
        reader.finish(reader.hold("heat", 3, *third, Floats(4, 3), {3, 3}));
        emit(5, true);
        auto good = emit(6);
        reader.finish(reader.hold("heat", 4, *good, Floats(4, 6), {6, 6}));

        // A faster second stream cannot publish over an older pending write
        // and then have the stale write appear as the newest observation.
        // Both writes retire together when the held stream completes. The
        // newest is published and the older one gives its slot back.
        std::shared_ptr<Observation> latest;
        {
            WriterGate block(writer.stream());
            emit(7);
            c10::StreamGuard other(c10::cuda::getDefaultCUDAStream(ordinal).unwrap());
            latest = emit(8);
            c10::cuda::getDefaultCUDAStream(ordinal).synchronize();
            CHECK(reader.line("heat") == "pending");
        }
        reader.finish(reader.hold("heat", 5, *latest, Floats(4, 8), {8, 8}));
        {
            WriterGate block(writer.stream());
            emit(9);
            session.remove("heat");
            CHECK(reader.line("heat") == "missing");
        }
    }
    {
        // Conversion and publication accept graph capture. Only the call that
        // writes a CUDA slot rejects it, before it changes the session.
        c10::StreamGuard current(writer.unwrap());
        auto x = torch::ones({2, 2}, device);
        REQUIRE(cudaStreamBeginCapture(writer.stream(), cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        caliper::TensorView captured;
        CHECK_NOTHROW(captured = caliper::from_torch(x));
        CHECK_NOTHROW(session.publish("captured", captured));
        CHECK_THROWS_AS(session.show(captured, "captured", plain), std::invalid_argument);
        cudaGraph_t graph = nullptr;
        REQUIRE(cudaStreamEndCapture(writer.stream(), &graph) == cudaSuccess);
        REQUIRE(cudaGraphDestroy(graph) == cudaSuccess);
        session.unpublish("captured");
        CHECK(reader.line("captured") == "missing");
    }

    session.serve();  // Idle network. All three model layouts must stay on CUDA.
    auto tiled = std::make_shared<Observation>();
    caliper::ShowOptions show;
    show.dims = {"filter", "height", "width"};
    show.data_view_json = R"({"tile":"filter"})";
    REQUIRE(session.show(observe(torch::arange(1, 13, device).view({3, 2, 2}), tiled), "conv1.filters", show));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto filters = reader.hold("conv1.filters", 1, *tiled,
        {1, 2, 5, 6, 3, 4, 7, 8, 9, 10, nan, nan, 11, 12, nan, nan}, {1, 12});
    show.dims[0] = "channel";
    show.data_view_json = R"({"tile":"channel"})";
    auto act = std::make_shared<Observation>();
    REQUIRE(session.show(observe(torch::arange(1, 9, device).view({2, 2, 2}), act), "conv1.act", show));
    reader.finish(filters);
    reader.finish(reader.hold("conv1.act", 1, *act, {1, 2, 5, 6, 3, 4, 7, 8}, {1, 8}));

    auto points = std::make_shared<Observation>();
    caliper::PointsOptions opts;
    opts.classes = 2;
    opts.rate_hz = 0;
    REQUIRE(session.points(observe(torch::arange(1, 5, device).view({2, 2}), points),
                           caliper::from_torch(torch::arange(2, device.dtype(torch::kLong))), "embedding", opts));
    auto old = reader.hold("embedding", 1, *points, {1, 2, 0, 3, 4, 0}, {0, 1, 1, 3, 2, 4, 0, 0}, {0, 1});
    auto replacement = std::make_shared<Observation>();
    REQUIRE(session.points(observe(torch::ones({1, 3}, device), replacement),
                           caliper::from_torch(torch::zeros({1}, torch::kLong)), "embedding", opts));
    reader.finish(old);
    auto fresh = reader.hold("embedding", 1, *replacement, {1, 1, 1}, {0, 0, 1, 1, 1, 1, 1, 1}, {0});
    CHECK(old.id != fresh.id);
    reader.finish(fresh);

    auto bins = std::make_shared<Observation>();
    caliper::HistogramOptions hist;
    hist.bins = 4;
    auto vals = torch::tensor({0.f, 1.f, 2.f, 4.f, nan, INFINITY}, device);
    REQUIRE(session.histogram(observe(vals, bins), "fc1.weight.hist", hist));
    reader.finish(reader.hold("fc1.weight.hist", 1, *bins, {1, 1, 1, 1}, {0, 4}));
    hist.rate_hz = 0;
    auto constant = std::make_shared<Observation>();
    REQUIRE(session.histogram(observe(torch::full({2}, 3, device), constant), "fc1.weight.hist", hist));
    auto last = reader.hold("fc1.weight.hist", 2, *constant, {0, 0, 2, 0}, {2, 4});
    if (held_streams) {
        c10::StreamGuard current(writer.unwrap());
        WriterGate block(writer.stream());
        emit(10);
        session.close_local();
    } else {
        session.close_local();
    }
    reader.finish(last);
}
TEST_CASE("CUDA slot route keeps no work for a full ring and a held stream does not delay another view") {
    const int ordinal = held_stream_device();
    if (ordinal < 0) return;
    caliper::Session session;
    caliper::LocalOptions local;
    local.data_dir = CALIPER_CPP_TEST_SCRATCH_DIR;
    session.open_local(local);
    session.serve();  // A dropped call then takes the host route for its network data.
    Reader reader;
    reader.start(session, ordinal);
    const auto device = torch::TensorOptions().device(torch::kCUDA, ordinal).dtype(torch::kFloat);
    const auto first = c10::cuda::getStreamFromPool(false, ordinal);
    const auto second = c10::cuda::getStreamFromPool(false, ordinal);
    REQUIRE(first != second);
    caliper::ShowOptions plain;
    plain.rate_hz = 0;
    const auto ones = torch::full({2, 2}, 1.f, device), twos = torch::full({2, 2}, 2.f, device);
    auto emit = [&](const torch::Tensor& x, const char* view) {
        auto trace = std::make_shared<Observation>();
        REQUIRE(session.show(observe(x, trace), view, plain));
        return trace;
    };
    // Warm the allocator of each stream before a host function holds one.
    {
        c10::StreamGuard current(first.unwrap());
        reader.finish(reader.hold("heat", 1, *emit(ones, "heat"), Floats(4, 1), {1, 1}));
    }
    c10::StreamGuard current(second.unwrap());
    reader.finish(reader.hold("heat", 2, *emit(ones, "heat"), Floats(4, 1), {1, 1}));
    reader.finish(reader.hold("other", 1, *emit(twos, "other"), Floats(4, 2), {2, 2}));

    std::shared_ptr<Observation> accepted;
    {
        WriterGate block(first.stream());
        {
            c10::StreamGuard held(first.unwrap());
            CHECK(emit(ones, "heat")->writes.load() == 1);
        }
        // The published slot, the held write and this write fill the ring.
        accepted = emit(ones, "heat");
        CHECK(accepted->writes.load() == 1);
        const auto before = allocated_bytes(ordinal);
        for (int i = 0; i <= CALIPER_LIVE_SLOTS; ++i) {
            auto dropped = emit(ones, "heat");
            CHECK(dropped->writes.load() == 0);
            CHECK(dropped->addresses[0] == 0);
            CHECK(dropped->host_reads.load() == 1);
        }
        // The worker can release a completed write in this interval, so the
        // check is only that the dropped calls keep no device memory.
        CHECK(allocated_bytes(ordinal) <= before);
        // The other view completes on this stream while the first stream stays held.
        reader.finish(reader.hold("other", 2, *emit(twos, "other"), Floats(4, 2), {2, 2}));
        CHECK(reader.line("heat") == "pending");
    }
    reader.finish(reader.hold("heat", 3, *accepted, Floats(4, 1), {1, 1}));
}

TEST_CASE("CUDA slot write reads the original allocation after resize_() replaces the storage") {
    const int ordinal = held_stream_device();
    if (ordinal < 0) return;
    caliper::Session session;
    caliper::LocalOptions local;
    local.data_dir = CALIPER_CPP_TEST_SCRATCH_DIR;
    session.open_local(local);
    Reader reader;
    reader.start(session, ordinal);
    const auto device = torch::TensorOptions().device(torch::kCUDA, ordinal).dtype(torch::kFloat);
    const auto source = c10::cuda::getStreamFromPool(false, ordinal);
    const auto writer = c10::cuda::getStreamFromPool(false, ordinal);
    REQUIRE(source != writer);
    caliper::ShowOptions plain;
    plain.rate_hz = 0;
    auto emit = [&](const torch::Tensor& x, const char* view) {
        auto trace = std::make_shared<Observation>();
        REQUIRE(session.show(observe(x, trace), view, plain));
        return trace;
    };
    // Warm the allocator of the writer stream: the blocks of a view call and
    // the block that resize_() takes.
    {
        c10::StreamGuard current(writer.unwrap());
        reader.finish(reader.hold("warm", 1, *emit(torch::zeros({2, 4}, device), "warm"), Floats(8, 0), {0, 0}));
        session.remove("warm");
    }
    // The source stream allocates the tensor. The writer stream reads it only
    // after the fill completes.
    torch::Tensor x;
    {
        c10::StreamGuard current(source.unwrap());
        x = torch::full({2, 2}, 7.f, device);
        source.synchronize();
    }
    const void* original = x.data_ptr();
    std::shared_ptr<Observation> trace;
    torch::Tensor reuse;
    {
        c10::StreamGuard current(writer.unwrap());
        WriterGate block(writer.stream());
        trace = emit(x, "heat");
        // The grow-only resize takes a new allocation and frees the original
        // one, which the queued slot write still reads.
        x.resize_({2, 4});
        REQUIRE(x.data_ptr() != original);
        // The allocator must not give the original block to its own stream
        // before the writer stream passes the slot write.
        c10::StreamGuard other(source.unwrap());
        reuse = torch::full({2, 2}, -1.f, device);
        source.synchronize();
        CHECK(reuse.data_ptr() != original);
    }
    reader.finish(reader.hold("heat", 1, *trace, Floats(4, 7), {7, 7}));
}

TEST_CASE("a call that waited outside the session lock does not publish after remove or reopen") {
    const int ordinal = held_stream_device();
    if (ordinal < 0) return;
    caliper::Session session;
    caliper::LocalOptions local;
    local.data_dir = CALIPER_CPP_TEST_SCRATCH_DIR;
    session.open_local(local);
    caliper::OfferSource grid;
    grid.name = "a";
    grid.sizes = {2, 2};
    {
        Reader reader;
        reader.start(session, ordinal);
        // update_source() waits in its host callback. The view is removed and
        // offered again under the same name.
        session.offer("grid", {grid});
        BlockedInput input;
        input.call = std::thread([&] { session.update_source("grid", "a", input.view(ordinal)); });
        REQUIRE(input.reached.wait_for(kWait) == std::future_status::ready);
        session.remove("grid");
        session.offer("grid", {grid});
        input.finish();
        reader.expect("grid", "missing");

        // show() waits for its host copy of an image on a held stream. The
        // view is removed. The late call does not create it again.
        const auto writer = c10::cuda::getStreamFromPool(false, ordinal);
        caliper::ShowOptions plain;
        plain.rate_hz = 0;
        auto rgb = torch::zeros({4, 4, 3}, torch::TensorOptions().device(torch::kCUDA, ordinal).dtype(torch::kUInt8));
        REQUIRE(session.show(caliper::from_torch(rgb), "image", plain));
        auto trace = std::make_shared<Observation>();
        std::atomic<int> shown{-1};
        Joined late;
        {
            WriterGate block(writer.stream());
            late.thread = std::thread([&] {
                c10::StreamGuard current(writer.unwrap());
                shown = session.show(observe(rgb, trace), "image", plain) ? 1 : 0;
            });
            const auto deadline = std::chrono::steady_clock::now() + kWait;
            while (trace->host_reads.load() == 0 && std::chrono::steady_clock::now() < deadline)
                std::this_thread::yield();
            REQUIRE(trace->host_reads.load() == 1);
            session.remove("image");
        }
        late.thread.join();
        CHECK(shown.load() == 0);
        reader.expect("image", "missing");
    }

    // update_source() waits again. The local session closes and opens. Neither
    // the view nor the old data reaches the new session.
    BlockedInput input;
    input.call = std::thread([&] { session.update_source("grid", "a", input.view(ordinal)); });
    REQUIRE(input.reached.wait_for(kWait) == std::future_status::ready);
    session.close_local();
    session.open_local(local);
    Reader reader;
    reader.start(session, ordinal);
    input.finish();
    reader.expect("grid", "missing");
    // A new call writes the slot of the offered source in the new session.
    auto fresh = std::make_shared<Observation>();
    const auto device = torch::TensorOptions().device(torch::kCUDA, ordinal).dtype(torch::kFloat);
    session.update_source("grid", "a", observe(torch::full({2, 2}, 9.f, device), fresh));
    reader.finish(reader.hold("grid", 1, *fresh, Floats(4, 9), {9, 9}));
}

TEST_CASE("a CUDA slot write that fails before its event never blocks close_local()") {
    const int ordinal = held_stream_device();
    if (ordinal < 0) return;
    caliper::Session session;
    caliper::LocalOptions local;
    local.data_dir = CALIPER_CPP_TEST_SCRATCH_DIR;
    session.open_local(local);
    Reader reader;
    reader.start(session, ordinal);
    const auto device = torch::TensorOptions().device(torch::kCUDA, ordinal).dtype(torch::kFloat);
    const auto writer = c10::cuda::getStreamFromPool(false, ordinal);
    caliper::ShowOptions plain;
    plain.rate_hz = 0;
    auto x = torch::full({2, 2}, 1.f, device);
    auto warm = std::make_shared<Observation>();
    {
        c10::StreamGuard current(writer.unwrap());
        REQUIRE(session.show(observe(x, warm), "heat", plain));
    }
    reader.finish(reader.hold("heat", 1, *warm, Floats(4, 1), {1, 1}));

    auto failing = caliper::from_torch(x);
    auto* stage = failing.to_cpu.target<caliper::detail::CudaStage>();
    REQUIRE(stage);
    auto scratch = torch::zeros({2, 2}, device);
    stage->begin = [&](const caliper::TensorView&, const caliper::TensorView*) {
        return std::make_unique<FailedLaunch>(writer, scratch);
    };
    std::promise<bool> thrown;
    std::promise<void> closed;
    auto threw = thrown.get_future();
    auto returned = closed.get_future();
    Joined shower, closer;
    {
        WriterGate block(writer.stream());
        shower.thread = std::thread([&] {
            c10::StreamGuard current(writer.unwrap());
            try {
                session.show(failing, "heat", plain);
                thrown.set_value(false);
            } catch (const std::runtime_error&) {
                thrown.set_value(true);
            }
        });
        // The failed call returns to its caller while the stream is held.
        CHECK(threw.wait_for(kWait) == std::future_status::ready);
        CHECK(reader.line("heat") == "pending");
        closer.thread = std::thread([&] {
            session.close_local();
            closed.set_value();
        });
        CHECK(returned.wait_for(kWait) == std::future_status::ready);
    }
    CHECK(threw.get());
}

TEST_CASE("A failed CUDA completion leaves the slot unpublished and reusable") {
    if (!torch::cuda::is_available() || caliper_test::force_no_gpu() ||
        !caliper::detail::CaptureCheck<c10::Stream>::available)
        CALIPER_SKIP_NO_GPU("CUDA LibTorch with stream capture queries is unavailable");
    int ordinal = -1;
    REQUIRE(cudaGetDevice(&ordinal) == cudaSuccess);
    if (!caliper_host::cudadrv::query_device(ordinal).ats_access)
        CALIPER_SKIP_NO_GPU("the selected device lacks pageable access through host page tables");

    caliper::Session session;
    caliper::LocalOptions local;
    local.data_dir = CALIPER_CPP_TEST_SCRATCH_DIR;
    session.open_local(local);
    Reader reader;
    reader.start(session, ordinal);
    const auto device = torch::TensorOptions().device(torch::kCUDA, ordinal).dtype(torch::kFloat);
    caliper::ShowOptions plain;
    plain.rate_hz = 0;

    const auto failed = std::make_shared<Observation>();
    auto input = observe(torch::full({2, 2}, 1.f, device), failed);
    auto* stage = input.to_cpu.target<caliper::detail::CudaStage>();
    REQUIRE(stage);
    auto retired = std::make_shared<std::promise<void>>();
    auto done = retired->get_future();
    stage->begin = [begin = stage->begin, retired](const auto& source, const auto* aux) {
        return std::make_unique<FailedCompletion>(begin(source, aux), retired);
    };
    REQUIRE(session.show(input, "heat", plain));
    // The worker releases the writer after it processes the query result.
    REQUIRE(done.wait_for(kWait) == std::future_status::ready);
    reader.expect("heat", "pending");

    const auto next = std::make_shared<Observation>();
    REQUIRE(session.show(observe(torch::full({2, 2}, 2.f, device), next), "heat", plain));
    const auto frame = reader.hold("heat", 1, *next, Floats(4, 2), {2, 2});
    CHECK(failed->addresses[0] == next->addresses[0]);
    reader.finish(frame);
}

TEST_CASE("the network pump defers an incomplete CUDA observation and close() does not wait for the stream") {
    const int ordinal = held_stream_device();
    if (ordinal < 0) return;
    caliper::Session session;
    caliper::LocalOptions local;
    local.data_dir = CALIPER_CPP_TEST_SCRATCH_DIR;
    session.open_local(local);
    session.serve();
    const auto device = torch::TensorOptions().device(torch::kCUDA, ordinal).dtype(torch::kFloat);
    const auto writer = c10::cuda::getStreamFromPool(false, ordinal);
    caliper::ShowOptions plain;
    plain.rate_hz = 0;
    c10::StreamGuard current(writer.unwrap());
    // Warm the allocator of the writer stream before a host function holds it.
    REQUIRE(session.show(caliper::from_torch(torch::zeros({2, 2}, device)), "warm", plain));
    writer.synchronize();
    session.remove("warm");
    REQUIRE(session.show(caliper::from_torch(torch::full({2, 2}, 5.f)), "host", plain));

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(session.stream_url()));
    auto subscribe = [&](uint32_t id, const char* view) {
        wire::Subscribe sub;
        sub.request_id = sub.sub = id;
        sub.view = view;
        REQUIRE(viewer.send(sub));
        wire::ViewReply reply;
        REQUIRE(viewer.wait_for<wire::ViewReply>(&reply, [&](const auto& r) { return r.sub == id; }));
        REQUIRE(reply.error.is_null());
    };
    auto received = [&](uint32_t id, float value) {
        wire::Snapshot snap;
        std::shared_ptr<const caliper_net::Bytes> raw;
        if (!viewer.wait_for<wire::Snapshot>(&snap, [&](const auto& s) { return s.sub == id; }, 5000, &raw))
            return false;
        const Floats expected(4, value);
        return snap.data.shape == std::vector<int64_t>{2, 2} &&
               std::memcmp(snap.data.data, expected.data(), expected.size() * sizeof(float)) == 0;
    };
    std::promise<void> closed;
    auto returned = closed.get_future();
    Joined closer;
    {
        // The stream is held before the first call of the view.
        WriterGate block(writer.stream());
        REQUIRE(session.show(caliper::from_torch(torch::full({2, 2}, 3.f, device)), "heat", plain));
        subscribe(1, "heat");
        // The late subscriber waits for the device. The pump still handles the next control.
        subscribe(2, "host");
        CHECK(received(2, 5));
    }
    CHECK(received(1, 3));
    {
        WriterGate block(writer.stream());
        REQUIRE(session.show(caliper::from_torch(torch::full({2, 2}, 4.f, device)), "late", plain));
        subscribe(3, "late");
        closer.thread = std::thread([&] {
            session.close();
            closed.set_value();
        });
        CHECK(returned.wait_for(kWait) == std::future_status::ready);
    }
    viewer.close();
}
#endif
