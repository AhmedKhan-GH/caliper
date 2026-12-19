// test_cpp_sending.cpp: comprehensive tests for Caliper::Caliper sending
// (framework isolation, local shm, serve, Hub connect, data views, 3.2 scenes,
// run controls, selection, refusal, and controller reconnection).
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "../../tests/test_notice.h"

#include <caliper/caliper.hpp>

#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#if !defined(_WIN32)
#  include "net/hub.h"
#  include "net/net_sender.h"
#  include "test_viewer_helper.h"
#endif

#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#  include <sys/stat.h>
#endif
#if defined(__APPLE__) || defined(__linux__)
#  include "../../examples/mnist/attach_rule.hpp"
#  include "live/live_shm.h"
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace fs = std::filesystem;
namespace wire = caliper_net::wire;
using caliper_net::Json;

#if defined(__APPLE__)
TEST_CASE("libcaliper_cpp.dylib links no GPU, window, or LibTorch frameworks") {
    const std::string cmd = std::string("otool -L \"") + CALIPER_CPP_LIB_PATH + "\"";
    FILE* pipe = popen(cmd.c_str(), "r");
    REQUIRE(pipe != nullptr);
    std::string out;
    char buf[512];
    while (fgets(buf, sizeof(buf), pipe)) out += buf;
    const int rc = pclose(pipe);
    REQUIRE(rc == 0);
    INFO("otool -L output:\n" << out);

    CHECK(out.find("Metal") == std::string::npos);
    CHECK(out.find("Foundation") == std::string::npos);
    CHECK(out.find("Cocoa") == std::string::npos);
    CHECK(out.find("AppKit") == std::string::npos);
    CHECK(out.find("QuartzCore") == std::string::npos);
    CHECK(out.find("glfw") == std::string::npos);
    CHECK(out.find("GLFW") == std::string::npos);
    CHECK(out.find("Vulkan") == std::string::npos);
    CHECK(out.find("libtorch") == std::string::npos);
    CHECK(out.find("libcaliper_producer") == std::string::npos);
}

#endif

#if defined(__APPLE__) || defined(__linux__)
TEST_CASE("open_local streams heatmaps, strided/typed views, images, points, series, and histograms via shm") {
    const fs::path scratch_dir = fs::path(CALIPER_CPP_TEST_SCRATCH_DIR) / "local_shm_test";
    std::error_code ec;
    fs::remove_all(scratch_dir, ec);
    fs::create_directories(scratch_dir, ec);

    caliper::Session sess;
    caliper::LocalOptions lo;
    lo.session = "cpp-test-" + std::to_string(getpid());
    lo.script = "local_shm_test";
    lo.data_dir = scratch_dir.string();
    lo.write_session_file = true;
    sess.open_local(lo);
    REQUIRE(sess.local_open());
    CHECK(sess.local_session() == lo.session);
    CHECK_FALSE(sess.local_attached());
    caliper::Session other;
    CHECK_THROWS_AS(other.open_local(lo), std::runtime_error);
    REQUIRE(fs::exists(sess.local_session_file()));

    // 1. Strided f32 heatmap (transposed 2x3 from 3x2 backing array)
    std::vector<float> backing = {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f};
    auto strided = caliper::TensorView::from_cpu(backing.data(), caliper::DType::F32, {2, 3}, {1, 2});
    caliper::ShowOptions show_magma;
    show_magma.cmap = "magma";
    show_magma.rate_hz = 0.0;
    REQUIRE(sess.show(strided, "strided_hm", show_magma));

    // A generic CUDA pointer carries no stream contract. Only its explicit
    // CPU callback can supply bytes, even on a host with ATS support.
    int stages = 0;
    caliper::TensorView generic;
    generic.device = caliper::Device::cuda();
    generic.shape = strided.shape;
    generic.to_cpu = [&] {
        ++stages;
        return strided;
    };
    REQUIRE(sess.show(generic, "generic", show_magma));
    CHECK(stages == 1);

    // 2. f16 heatmap (IEEE 754 half: 1.0 = 0x3C00, 2.0 = 0x4000, -1.0 = 0xBC00, 0.5 = 0x3800)
    std::vector<uint16_t> f16_data = {0x3C00, 0x4000, 0xBC00, 0x3800};
    auto f16_tv = caliper::TensorView::from_cpu(f16_data.data(), caliper::DType::F16, {2, 2});
    caliper::ShowOptions show_now;
    show_now.rate_hz = 0.0;
    REQUIRE(sess.show(f16_tv, "half_hm", show_now));

    // 3. RGB u8 image (2x2x3 -> promoted to RGBA u8)
    std::vector<uint8_t> rgb = {255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128};
    REQUIRE(sess.show(caliper::TensorView::from_vector(rgb, {2, 2, 3}), "img", show_now));

    // 4. 2D points with scalar aux
    std::vector<float> xy = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    std::vector<float> aux = {0.25f, 0.5f, 0.75f};
    caliper::PointsOptions pts_now;
    pts_now.rate_hz = 0.0;
    REQUIRE(sess.points(caliper::TensorView::from_vector(xy, {3, 2}),
                        caliper::TensorView::from_vector(aux, {3}), "pts", pts_now));

    // 5. Series ring buffer
    REQUIRE(sess.series(1.5, "loss"));
    REQUIRE(sess.series(0.75, "loss"));
    REQUIRE(sess.series(0.25, "loss"));

    // 6. Histogram
    std::vector<float> vals = {0.0f, 0.1f, 0.2f, 0.9f, 1.0f};
    caliper::HistogramOptions hist_opts;
    hist_opts.bins = 4;
    hist_opts.min = 0.0;
    hist_opts.max = 1.0;
    hist_opts.rate_hz = 0.0;
    REQUIRE(sess.histogram(caliper::TensorView::from_vector(vals), "hist", hist_opts));

    // Inspect shared memory control block & segments directly
    const std::string ctl_name = "/" + lo.session + "-ctl";
    int cfd = shm_open(ctl_name.c_str(), O_RDONLY, 0);
    REQUIRE(cfd >= 0);
    void* cp = mmap(nullptr, sizeof(CaliperLiveControl), PROT_READ, MAP_SHARED, cfd, 0);
    ::close(cfd);
    REQUIRE(cp != MAP_FAILED);
    const auto* ctl = static_cast<const CaliperLiveControl*>(cp);
    CHECK(ctl->magic == CALIPER_LIVE_CTL_MAGIC);
    CHECK(ctl->version == CALIPER_LIVE_PROTOCOL_VERSION);
    CHECK(ctl->client_pid == getpid());

    auto find_entry = [&](const char* name) -> const CaliperLiveViewEntry* {
        for (const auto& e : ctl->views) {
            if (e.state == CALIPER_LIVE_ENTRY_ACTIVE && std::strcmp(e.name, name) == 0) return &e;
        }
        return nullptr;
    };

    const auto* e_hm = find_entry("strided_hm");
    REQUIRE(e_hm != nullptr);
    CHECK(e_hm->kind == CALIPER_LIVE_KIND_HEATMAP);
    CHECK(e_hm->ndim == 2);
    CHECK(e_hm->shape[0] == 2);
    CHECK(e_hm->shape[1] == 3);
    {
        int sfd = shm_open(e_hm->segment, O_RDONLY, 0);
        REQUIRE(sfd >= 0);
        struct stat st {};
        REQUIRE(fstat(sfd, &st) == 0);
        void* sp = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, sfd, 0);
        ::close(sfd);
        REQUIRE(sp != MAP_FAILED);
        const auto* sh = static_cast<const CaliperLiveSegmentHeader*>(sp);
        CHECK(sh->magic == CALIPER_LIVE_SEG_MAGIC);
        CHECK(sh->published_slot < CALIPER_LIVE_SLOTS);
        const auto& sl = sh->slot[sh->published_slot];
        CHECK(sl.colormap == CALIPER_NET_COLORMAP_MAGMA);
        const auto* f =
            reinterpret_cast<const float*>(static_cast<const uint8_t*>(sp) + sh->slot_offset[sh->published_slot]);
        CHECK(f[0] == doctest::Approx(1.0f));
        CHECK(f[1] == doctest::Approx(2.0f));
        CHECK(f[2] == doctest::Approx(3.0f));
        CHECK(f[3] == doctest::Approx(4.0f));
        CHECK(f[4] == doctest::Approx(5.0f));
        CHECK(f[5] == doctest::Approx(6.0f));
        munmap(sp, static_cast<size_t>(st.st_size));
    }

    const auto* e_half = find_entry("half_hm");
    REQUIRE(e_half != nullptr);
    {
        int sfd = shm_open(e_half->segment, O_RDONLY, 0);
        REQUIRE(sfd >= 0);
        struct stat st {};
        REQUIRE(fstat(sfd, &st) == 0);
        void* sp = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, sfd, 0);
        ::close(sfd);
        REQUIRE(sp != MAP_FAILED);
        const auto* sh = static_cast<const CaliperLiveSegmentHeader*>(sp);
        REQUIRE(sh->published_slot < CALIPER_LIVE_SLOTS);
        const auto* f =
            reinterpret_cast<const float*>(static_cast<const uint8_t*>(sp) + sh->slot_offset[sh->published_slot]);
        CHECK(f[0] == doctest::Approx(1.0f));
        CHECK(f[1] == doctest::Approx(2.0f));
        CHECK(f[2] == doctest::Approx(-1.0f));
        CHECK(f[3] == doctest::Approx(0.5f));
        munmap(sp, static_cast<size_t>(st.st_size));
    }

    const auto* e_ser = find_entry("loss");
    REQUIRE(e_ser != nullptr);
    CHECK(e_ser->kind == CALIPER_LIVE_KIND_SERIES);
    {
        int sfd = shm_open(e_ser->segment, O_RDONLY, 0);
        REQUIRE(sfd >= 0);
        struct stat st {};
        REQUIRE(fstat(sfd, &st) == 0);
        void* sp = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, sfd, 0);
        ::close(sfd);
        REQUIRE(sp != MAP_FAILED);
        const auto* sh = static_cast<const CaliperLiveSegmentHeader*>(sp);
        const auto& sl = sh->slot[0];
        CHECK(sl.series_total == 3);
        const auto* f = reinterpret_cast<const float*>(static_cast<const uint8_t*>(sp) + sh->slot_offset[0]);
        CHECK(f[0] == doctest::Approx(1.5f));
        CHECK(f[1] == doctest::Approx(0.75f));
        CHECK(f[2] == doctest::Approx(0.25f));
        munmap(sp, static_cast<size_t>(st.st_size));
    }

    const auto* e_hist = find_entry("hist");
    REQUIRE(e_hist != nullptr);
    CHECK(e_hist->kind == CALIPER_LIVE_KIND_HISTOGRAM);
    const auto* e_pts = find_entry("pts");
    REQUIRE(e_pts);
    CHECK(e_pts->shape[1] == 3);
    CHECK(e_pts->aux_count == 3);
    const auto old_id = e_pts->view_id;
    sess.remove("pts");
    CHECK(find_entry("pts") == nullptr);
    REQUIRE(sess.show(strided, "pts", show_now));
    REQUIRE(find_entry("pts"));
    CHECK(find_entry("pts")->view_id != old_id);

    munmap(cp, sizeof(CaliperLiveControl));
    const std::string sfile = sess.local_session_file();
    sess.close_local();
    CHECK_FALSE(sess.local_open());
    CHECK_FALSE(fs::exists(sfile));
}

TEST_CASE("mnist_train attach mode starts for any macOS viewer and for a Linux local reader") {
    caliper::Session sess;
    caliper::LocalOptions lo;
    lo.write_session_file = false;
    sess.open_local(lo);
    caliper::ServeOptions so;
    so.port = 0;
    so.script = "attach_rule_test";
    sess.serve(so);
    CHECK_FALSE(mnist::attach_ready(sess));

    // VIEWS with a session confirms the attachment of a WebSocket viewer.
    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));
    wire::Views views;
    REQUIRE(viewer.wait_for<wire::Views>(&views, [](const wire::Views& v) { return v.session.has_value(); }));
    REQUIRE(sess.attached() > 0);
    CHECK_FALSE(sess.local_attached());
#if defined(__APPLE__)
    CHECK(mnist::attach_ready(sess));
#else
    CHECK_FALSE(mnist::attach_ready(sess));
#endif
    viewer.close();
    sess.close();
}
#endif

#if !defined(_WIN32)
TEST_CASE("multi-source offer and VIEW_REQUEST switch sources, indices, and mosaic tiles") {
    caliper::Session sess;
    caliper::ServeOptions serve_opts;
    serve_opts.port = 0;
    serve_opts.script = "offer_test";
    sess.serve(serve_opts);

    // Source 0: (2, 2, 2) tensor with distinct values per channel
    std::vector<float> a_data = {
        1.0f, 2.0f, 3.0f, 4.0f,    // c=0
        10.0f, 20.0f, 30.0f, 40.0f // c=1
    };
    // Source 1: (2, 3) tensor
    std::vector<float> b_data = {100.0f, 200.0f, 300.0f, 400.0f, 500.0f, 600.0f};

    caliper::OfferSource s0;
    s0.name = "conv";
    s0.dims = {"channel", "h", "w"};
    s0.sizes = {2, 2, 2};
    s0.dtype = caliper::DType::F32;
    s0.getter = [&]() { return caliper::TensorView::from_vector(a_data, {2, 2, 2}); };

    caliper::OfferSource s1;
    s1.name = "fc";
    s1.dims = {"out", "in"};
    s1.sizes = {2, 3};
    s1.dtype = caliper::DType::F32;
    s1.getter = [&]() { return caliper::TensorView::from_vector(b_data, {2, 3}); };

    caliper::OfferOptions offer_opts;
    offer_opts.kind = caliper::ViewKind::Heatmap;
    offer_opts.rate_hz = 0.0;
    sess.offer("layers", {s0, s1}, offer_opts);

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));
    wire::Views views;
    REQUIRE(viewer.wait_for<wire::Views>(&views));
    // An offer without a default data view names no source in the view list, on each platform.
    for (const auto& vi : views.list)
        if (vi.name == "layers") CHECK_FALSE((vi.default_view.is_object() && vi.default_view.find("source")));

    // Subscribe with default data view (conv, index channel=0)
    wire::Subscribe sub;
    sub.sub = 1;
    sub.view = "layers";
    sub.request_id = 1;
    REQUIRE(viewer.send(sub));

    wire::ViewReply vr1;
    REQUIRE(viewer.wait_for<wire::ViewReply>(&vr1, [](const wire::ViewReply& r) { return r.request_id == 1; }));
    CHECK(vr1.error.is_null());
    CHECK(vr1.data_view.find("source")->as_string() == "conv");

    wire::Snapshot sn1;
    std::shared_ptr<const caliper_net::Bytes> raw1;
    REQUIRE(viewer.wait_for<wire::Snapshot>(&sn1, [](const wire::Snapshot& s) { return s.view == "layers"; }, &raw1));
    CHECK(sn1.data.shape == std::vector<int64_t>{2, 2});
    float v1[4];
    std::memcpy(v1, sn1.data.data, sizeof(v1));
    CHECK(v1[0] == doctest::Approx(1.0f));
    CHECK(v1[3] == doctest::Approx(4.0f));

    // Switch to channel=1 via VIEW_REQUEST
    wire::ViewRequest req2;
    req2.request_id = 2;
    req2.sub = 1;
    req2.view = "layers";
    req2.data_view = Json::object();
    req2.data_view.set("source", "conv");
    Json idx = Json::object();
    idx.set("channel", int64_t(1));
    req2.data_view.set("index", std::move(idx));
    REQUIRE(viewer.send(req2));

    wire::ViewReply vr2;
    REQUIRE(viewer.wait_for<wire::ViewReply>(&vr2, [](const wire::ViewReply& r) { return r.request_id == 2; }));
    CHECK(vr2.error.is_null());

    wire::Snapshot sn2;
    std::shared_ptr<const caliper_net::Bytes> raw2;
    REQUIRE(viewer.wait_for<wire::Snapshot>(&sn2, [](const wire::Snapshot& s) { return s.view == "layers"; }, &raw2));
    float v2[4];
    std::memcpy(v2, sn2.data.data, sizeof(v2));
    CHECK(v2[0] == doctest::Approx(10.0f));
    CHECK(v2[3] == doctest::Approx(40.0f));

    // Switch to tile mosaic across `channel`
    wire::ViewRequest req3;
    req3.request_id = 3;
    req3.sub = 1;
    req3.view = "layers";
    req3.data_view = Json::object();
    req3.data_view.set("source", "conv");
    req3.data_view.set("tile", "channel");
    REQUIRE(viewer.send(req3));

    wire::ViewReply vr3;
    REQUIRE(viewer.wait_for<wire::ViewReply>(&vr3, [](const wire::ViewReply& r) { return r.request_id == 3; }));
    CHECK(vr3.error.is_null());
    wire::Snapshot sn3;
    std::shared_ptr<const caliper_net::Bytes> raw3;
    REQUIRE(viewer.wait_for<wire::Snapshot>(&sn3, [](const wire::Snapshot& s) { return s.view == "layers"; }, &raw3));
    CHECK(sn3.tile.is_object());
    CHECK(sn3.data.shape == std::vector<int64_t>{2, 4});  // 1x2 tiles of 2x2

    // Switch to second source `fc`
    wire::ViewRequest req4;
    req4.request_id = 4;
    req4.sub = 1;
    req4.view = "layers";
    req4.data_view = Json::object();
    req4.data_view.set("source", "fc");
    REQUIRE(viewer.send(req4));

    wire::ViewReply vr4;
    REQUIRE(viewer.wait_for<wire::ViewReply>(&vr4, [](const wire::ViewReply& r) { return r.request_id == 4; }));
    CHECK(vr4.error.is_null());
    wire::Snapshot sn4;
    std::shared_ptr<const caliper_net::Bytes> raw4;
    REQUIRE(viewer.wait_for<wire::Snapshot>(&sn4, [](const wire::Snapshot& s) { return s.view == "layers"; }, &raw4));
    CHECK(sn4.data.shape == std::vector<int64_t>{2, 3});
    float v4[6];
    std::memcpy(v4, sn4.data.data, sizeof(v4));
    CHECK(v4[0] == doctest::Approx(100.0f));
    CHECK(v4[5] == doctest::Approx(600.0f));

    // Invalid VIEW_REQUEST returns bad_data_view error
    wire::ViewRequest req_bad;
    req_bad.request_id = 5;
    req_bad.sub = 1;
    req_bad.view = "layers";
    req_bad.data_view = Json::object();
    req_bad.data_view.set("source", "nonexistent");
    REQUIRE(viewer.send(req_bad));

    wire::ViewReply vr_bad;
    REQUIRE(viewer.wait_for<wire::ViewReply>(&vr_bad, [](const wire::ViewReply& r) { return r.request_id == 5; }));
    CHECK(vr_bad.error.is_object());
    CHECK(vr_bad.error.find("code")->as_string() == CALIPER_NET_ERR_BAD_DATA_VIEW);

    viewer.close();
    sess.close();
}

TEST_CASE("connect() streams views and 3.2 piece scenes through caliper_net::Hub") {
    caliper_net::HubOptions hopt;
    hopt.port = 0;
    hopt.token = "hub-test-token-0123456789a";
    hopt.allow_control = true;
    caliper_net::Hub hub(hopt);
    std::string herr;
    REQUIRE_MESSAGE(hub.listen(&herr), herr);
    std::thread hub_thread([&]() { hub.run(); });
    struct HubGuard {
        caliper_net::Hub& h;
        std::thread& t;
        ~HubGuard() {
            h.stop();
            if (t.joinable()) t.join();
        }
    } hub_guard{hub, hub_thread};
    const std::string hub_ws = "ws://127.0.0.1:" + std::to_string(hub.port()) + CALIPER_NET_PATH + "?" +
                               CALIPER_NET_TOKEN_PARAM + "=" + hopt.token;

    caliper::Session sess;
    caliper::ConnectOptions conn_opts;
    conn_opts.script = "hub_producer";
    sess.connect(hub_ws, conn_opts);
    REQUIRE(sess.wait_connected(std::numeric_limits<int>::max()));  // the wait ends when the hub accepts

    std::vector<float> mat = {7.0f, 8.0f, 9.0f, 10.0f};
    caliper::ShowOptions show_now;
    show_now.rate_hz = 0.0;
    sess.show(caliper::TensorView::from_vector(mat, {2, 2}), "weights", show_now);
    auto sc = sess.scene("sim", true);
    std::vector<float> pts = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    caliper::ScenePointsOptions sp_now;
    sp_now.rate_hz = 0.0;
    sc.points("cloud", caliper::TensorView::from_vector(pts, {2, 3}), sp_now);

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(hub_ws));

    wire::Sessions sessions;
    REQUIRE(viewer.wait_for<wire::Sessions>(
        &sessions, [&](const wire::Sessions& s) { return !s.list.empty(); }));
    const std::string sid = sessions.list[0].identity.id;
    CHECK(sid == sess.session_id());

    wire::Attach att;
    att.session = sid;
    REQUIRE(viewer.send(att));

    wire::Views views;
    REQUIRE(viewer.wait_for<wire::Views>(&views, [](const wire::Views& v) { return v.list.size() >= 2; }));

    wire::Subscribe sub;
    sub.sub = 1;
    sub.view = "weights";
    sub.request_id = 1;
    REQUIRE(viewer.send(sub));

    wire::Snapshot sn;
    std::shared_ptr<const caliper_net::Bytes> raw;
    REQUIRE(viewer.wait_for<wire::Snapshot>(&sn, [](const wire::Snapshot& s) { return s.view == "weights"; }, &raw));
    float vals[4];
    std::memcpy(vals, sn.data.data, sizeof(vals));
    CHECK(vals[0] == doctest::Approx(7.0f));
    CHECK(vals[3] == doctest::Approx(10.0f));

    viewer.close();
    sess.disconnect();
    sess.close();
}

TEST_CASE("run controls: disconnect releases the last upstream route and retains a listener pause") {
    bool keep_listener = false;
    SUBCASE("A connect-only session loses its last route") {}
    SUBCASE("A listener remains after upstream disconnect") { keep_listener = true; }

    caliper_net::HubOptions options;
    options.port = 0;
    options.token = "pause-route-test-token";
    options.allow_control = true;
    caliper_net::Hub hub(options);
    std::string error;
    REQUIRE_MESSAGE(hub.listen(&error), error);
    struct HubGuard {
        caliper_net::Hub& hub;
        std::thread thread;
        ~HubGuard() { hub.stop(); if (thread.joinable()) thread.join(); }
    } hub_guard{hub, std::thread([&] { hub.run(); })};
    const std::string hub_url = "ws://127.0.0.1:" + std::to_string(hub.port()) + CALIPER_NET_PATH + "?" +
                                CALIPER_NET_TOKEN_PARAM + "=" + options.token;

    caliper::Session session;
    if (keep_listener) {
        caliper::ServeOptions serve;
        serve.port = 0;
        session.serve(serve);
    }
    session.connect(hub_url);
    session.step(1);
    caliper_test::TestViewer hub_viewer, local_viewer;
    REQUIRE(hub_viewer.connect(hub_url));
    wire::Sessions sessions;
    REQUIRE(hub_viewer.wait_for<wire::Sessions>(&sessions, [](const wire::Sessions& listed) {
        return !listed.list.empty();
    }));
    wire::Attach attach;
    attach.session = session.session_id();
    REQUIRE(hub_viewer.send(attach));
    wire::Controls initial;
    REQUIRE(hub_viewer.wait_for<wire::Controls>(&initial));
    REQUIRE(session.pause());

    std::mutex mu;
    std::condition_variable cv;
    bool returned = false;
    struct TrainerGuard {
        caliper::Session& session;
        caliper_test::TestViewer& hub_viewer;
        caliper_test::TestViewer& local_viewer;
        std::thread thread;
        ~TrainerGuard() {
            hub_viewer.close();
            local_viewer.close();
            session.close();
            if (thread.joinable()) thread.join();
        }
    } trainer{session, hub_viewer, local_viewer, std::thread([&] {
        session.step(2);
        std::lock_guard<std::mutex> lock(mu);
        returned = true;
        cv.notify_all();
    })};
    wire::Controls paused;
    REQUIRE(hub_viewer.wait_for<wire::Controls>(&paused, [](const wire::Controls& controls) {
        return caliper_test::controls_run_state(controls) == CALIPER_NET_RUN_PAUSED;
    }));
    session.disconnect();
    if (keep_listener) {
        wire::Welcome welcome;
        REQUIRE(local_viewer.connect(session.stream_url(), &welcome));
        REQUIRE(welcome.control.value_or(false));
        wire::Controls retained;
        REQUIRE(local_viewer.wait_for<wire::Controls>(&retained, [](const wire::Controls& controls) {
            return caliper_test::controls_run_state(controls) == CALIPER_NET_RUN_PAUSED;
        }));
        {
            std::lock_guard<std::mutex> lock(mu);
            CHECK_FALSE(returned);
        }
        wire::Control resume;
        resume.request_id = 1;
        resume.op = CALIPER_NET_OP_RESUME;
        REQUIRE(local_viewer.send(resume));
        wire::ControlReply reply;
        REQUIRE(local_viewer.wait_for<wire::ControlReply>(&reply, [](const wire::ControlReply& outcome) {
            return outcome.request_id == 1;
        }));
        REQUIRE(reply.status == CALIPER_NET_STATUS_OK);
    }
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [&] { return returned; });
    CHECK_FALSE(session.paused());
}

TEST_CASE("run controls: explicit zero grace releases a pause without a controller") {
    int grace = 0;
    SUBCASE("Zero") {}
    SUBCASE("Negative grace clamps to zero") { grace = -1; }
    caliper::Session session;
    caliper::ServeOptions options;
    options.port = 0;
    session.serve(options);
    session.step(1);
    session.set_release_grace_ms(grace);
    REQUIRE(session.pause());
    session.step(2);
    CHECK_FALSE(session.paused());
}

TEST_CASE("run controls: sender separates earlier series delivery from later appends") {
    const std::string token = "pause-series-boundary-token";
    wire::Identity identity;
    identity.id = "clp-pause-series-boundary";
    identity.script = "series";
    identity.pid = 1;
    identity.start_unix_ms = 1;
    caliper_net::NetSender sender(0, token, identity.to_json().dump(), "{}", {}, 1,
                                 CALIPER_NET_SERIES_RETAIN_MIN, CALIPER_NET_HANDSHAKE_TIMEOUT_MS,
                                 CALIPER_NET_PING_INTERVAL_MS, CALIPER_NET_IDLE_TIMEOUT_MS);
    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect("ws://127.0.0.1:" + std::to_string(sender.port()) +
                           CALIPER_NET_PATH + "?" + CALIPER_NET_TOKEN_PARAM + "=" + token));
    caliper_net::ConnId connection = 0;
    while (!connection) {
        for (const auto& event : sender.wait_control(-1))
            if (event.kind == "attached") connection = event.conn;
    }
    REQUIRE(sender.sub_open_json(connection, 1, "loss", CALIPER_NET_KIND_SERIES, 0, Json::object(), 60, 0));

    sender.begin_data_wait(std::map<std::string, uint64_t>{{"loss", 1}});
    CHECK(sender.data_pending(true));
    const float earlier = 1.0f;
    sender.series_append_values("loss", &earlier, 1, 1);
    wire::Series first;
    REQUIRE(viewer.wait_for<wire::Series>(&first));
    CHECK(first.start == 0);
    CHECK(first.total == 1);
    CHECK_FALSE(sender.data_pending(true));
    sender.reset_data_wait();

    sender.begin_data_wait();
    const float later = 2.0f;
    sender.series_append_values("loss", &later, 1, 2);
    CHECK_FALSE(sender.data_pending(true));
    wire::Series second;
    REQUIRE(viewer.wait_for<wire::Series>(&second));
    CHECK(second.start == 1);
    CHECK(second.total == 2);
}

TEST_CASE("Scene packs all 3.2 piece primitives and clear removes state") {
    caliper::Session sess;
    caliper::ServeOptions serve_opts;
    serve_opts.port = 0;
    serve_opts.script = "scene_test";
    sess.serve(serve_opts);
    auto sc = sess.scene("all_parts", true);

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));
    wire::Views views;
    REQUIRE(viewer.wait_for<wire::Views>(&views));

    wire::Subscribe sub;
    sub.sub = 1;
    sub.view = "all_parts";
    sub.request_id = 1;
    REQUIRE(viewer.send(sub));
    wire::SceneClear init_clear;
    REQUIRE(viewer.wait_for<wire::SceneClear>(&init_clear, [](const wire::SceneClear& c) { return c.reset; }));
    CHECK(sc.watched());

    // Points
    std::vector<float> p3 = {0, 0, 0, 1, 2, 3};
    std::vector<float> pval = {0.1f, 0.9f};
    caliper::ScenePointsOptions sp_opts;
    sp_opts.values = caliper::TensorView::from_vector(pval);
    sp_opts.rate_hz = 0.0;
    REQUIRE(sc.points("p", caliper::TensorView::from_vector(p3, {2, 3}), sp_opts));
    wire::SceneUpdate u_pts;
    REQUIRE(viewer.wait_for<wire::SceneUpdate>(&u_pts, [](const wire::SceneUpdate& u) { return u.part == "points"; }));
    CHECK(u_pts.piece.find("name")->as_string() == "points");

    // Lines
    std::vector<float> l3 = {0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0};
    caliper::SceneLinesOptions sl_opts;
    sl_opts.mode = "segments";
    sl_opts.rate_hz = 0.0;
    REQUIRE(sc.lines("l", caliper::TensorView::from_vector(l3, {4, 3}), sl_opts));
    wire::SceneUpdate u_lines;
    REQUIRE(viewer.wait_for<wire::SceneUpdate>(&u_lines, [](const wire::SceneUpdate& u) { return u.part == "lines"; }));
    CHECK(u_lines.piece.find("name")->as_string() == "lines");

    // Arrows
    std::vector<float> orig = {0, 0, 0};
    std::vector<float> vec = {0, 1, 0};
    caliper::SceneArrowsOptions sa_opts;
    sa_opts.rate_hz = 0.0;
    REQUIRE(sc.arrows("a", caliper::TensorView::from_vector(orig, {1, 3}),
                      caliper::TensorView::from_vector(vec, {1, 3}), sa_opts));
    wire::SceneUpdate u_arr;
    REQUIRE(viewer.wait_for<wire::SceneUpdate>(&u_arr, [](const wire::SceneUpdate& u) { return u.part == "arrows"; }));
    CHECK(u_arr.piece.find("name")->as_string() == "arrows");

    // Mesh
    std::vector<float> mpos = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    std::vector<int32_t> midx = {0, 1, 2};
    caliper::SceneMeshOptions sm_opts;
    sm_opts.indices = caliper::TensorView::from_vector(midx, {1, 3});
    sm_opts.rate_hz = 0.0;
    REQUIRE(sc.mesh("m", caliper::TensorView::from_vector(mpos, {3, 3}), sm_opts));
    wire::SceneUpdate u_mesh;
    REQUIRE(viewer.wait_for<wire::SceneUpdate>(&u_mesh, [](const wire::SceneUpdate& u) { return u.part == "mesh"; }));
    CHECK(u_mesh.piece.find("name")->as_string() == "mesh");

    // Camera + image + depth + segmentation
    caliper::SceneCameraOptions cam;
    cam.fx = 500.0;
    cam.fy = 500.0;
    cam.cx = 320.0;
    cam.cy = 240.0;
    cam.width = 640;
    cam.height = 480;
    REQUIRE(sc.camera("cam", cam));
    wire::SceneUpdate u_cam;
    REQUIRE(viewer.wait_for<wire::SceneUpdate>(&u_cam, [](const wire::SceneUpdate& u) { return u.part == "camera"; }));

    std::vector<uint8_t> rgba(2 * 2 * 4, 200);
    caliper::SceneImageOptions si_opts;
    si_opts.rate_hz = 0.0;
    REQUIRE(sc.image("cam/rgb", caliper::TensorView::from_vector(rgba, {2, 2, 4}), si_opts));
    wire::SceneUpdate u_img;
    REQUIRE(viewer.wait_for<wire::SceneUpdate>(
        &u_img, [](const wire::SceneUpdate& u) { return u.part == "image" && u.path == "cam/rgb"; }));
    CHECK(u_img.piece.find("name")->as_string() == "image");

    std::vector<float> dep = {1.0f, 2.0f, 3.0f, 4.0f};
    caliper::SceneDepthOptions sd_opts;
    sd_opts.rate_hz = 0.0;
    REQUIRE(sc.depth("cam/depth", caliper::TensorView::from_vector(dep, {2, 2}), sd_opts));
    wire::SceneUpdate u_dep;
    REQUIRE(viewer.wait_for<wire::SceneUpdate>(
        &u_dep, [](const wire::SceneUpdate& u) { return u.part == "image" && u.path == "cam/depth"; }));
    CHECK(u_dep.piece.find("name")->as_string() == "depth");

    std::vector<uint8_t> seg = {0, 1, 2, 3};
    caliper::SceneSegmentationOptions ss_opts;
    ss_opts.rate_hz = 0.0;
    REQUIRE(sc.segmentation("cam/seg", caliper::TensorView::from_vector(seg, {2, 2}), ss_opts));
    wire::SceneUpdate u_seg;
    REQUIRE(viewer.wait_for<wire::SceneUpdate>(
        &u_seg, [](const wire::SceneUpdate& u) { return u.part == "image" && u.path == "cam/seg"; }));
    CHECK(u_seg.piece.find("name")->as_string() == "segmentation");

    // Clear
    REQUIRE(sc.clear("cam", true, false));
    wire::SceneClear c_msg;
    REQUIRE(viewer.wait_for<wire::SceneClear>(&c_msg, [](const wire::SceneClear& c) { return c.path == "cam"; }));
    CHECK(c_msg.recursive);

    viewer.close();
    sess.close();
}

TEST_CASE("run controls: param validation, checkpoint timing, actions, pause/step/resume, route loss, control=false, items") {
    std::mutex sel_mu;
    std::condition_variable sel_cv;
    std::optional<std::vector<int64_t>> last_sel;
    caliper::Session sess;
    caliper::ServeOptions serve_opts;
    serve_opts.port = 0;
    serve_opts.script = "ctl_test";
    serve_opts.control = true;
    sess.serve(serve_opts);

    caliper::ParamOptions lr_opts;
    lr_opts.min = 0.001;
    lr_opts.max = 1.0;
    lr_opts.log = true;
    auto lr = sess.param("lr", 0.01, lr_opts);
    caliper::ParamOptions k_opts;
    k_opts.min = 1.0;
    k_opts.max = 10.0;
    auto k = sess.param("k", int64_t(4), k_opts);
    auto flag = sess.param("flag", false);
    caliper::ParamOptions mode_opts;
    mode_opts.choices = {"sgd", "adam"};
    auto mode = sess.param("mode", "sgd", mode_opts);
    auto note = sess.param("note", "init");

    std::vector<std::string> action_log;
    auto a1 = sess.action("first", [&]() {
        action_log.push_back("first");
        return std::string("done-1");
    });
    auto a2 = sess.action("second", [&]() {
        action_log.push_back("second");
        return std::string("done-2");
    });

    caliper::ItemSpaceOptions sp_opts;
    sp_opts.on_select = [&](const std::vector<int64_t>& ids) {
        {
            std::lock_guard<std::mutex> lk(sel_mu);
            last_sel = ids;
        }
        sel_cv.notify_one();
    };
    auto sp = sess.items("batch", sp_opts);
    caliper::SeriesOptions loss_opts;
    loss_opts.items = "batch";
    sess.series(1.0, "loss", loss_opts);

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));
    wire::Controls init_ctl;
    REQUIRE(viewer.wait_for<wire::Controls>(&init_ctl));
    CHECK(caliper_test::controls_run_state(init_ctl) == CALIPER_NET_RUN_NONE);

    // Before first step(): OP_PAUSE returns unsupported, OP_SET applies immediately
    {
        wire::Control cp;
        cp.request_id = 1;
        cp.op = CALIPER_NET_OP_PAUSE;
        REQUIRE(viewer.send(cp));
        wire::ControlReply rep;
        REQUIRE(viewer.wait_for<wire::ControlReply>(&rep, [](const wire::ControlReply& r) { return r.request_id == 1; }));
        CHECK(rep.status == CALIPER_NET_STATUS_ERROR);
        CHECK(rep.error.find("code")->as_string() == CALIPER_NET_ERR_UNSUPPORTED);
    }
    {
        wire::Control cs;
        cs.request_id = 2;
        cs.op = CALIPER_NET_OP_SET;
        cs.name = "lr";
        cs.value = Json(5.0);  // clamped to max 1.0
        REQUIRE(viewer.send(cs));
        wire::ControlReply rep;
        REQUIRE(viewer.wait_for<wire::ControlReply>(&rep, [](const wire::ControlReply& r) { return r.request_id == 2; }));
        CHECK(rep.status == CALIPER_NET_STATUS_OK);
        CHECK(lr.value() == doctest::Approx(1.0));
    }
    // Bad choice returns bad_value
    {
        wire::Control cb;
        cb.request_id = 3;
        cb.op = CALIPER_NET_OP_SET;
        cb.name = "mode";
        cb.value = Json("rmsprop");
        REQUIRE(viewer.send(cb));
        wire::ControlReply rep;
        REQUIRE(viewer.wait_for<wire::ControlReply>(&rep, [](const wire::ControlReply& r) { return r.request_id == 3; }));
        CHECK(rep.status == CALIPER_NET_STATUS_ERROR);
        CHECK(rep.error.find("code")->as_string() == CALIPER_NET_ERR_BAD_VALUE);
    }

    // First step transitions state to running
    sess.step();
    CHECK(sess.current_step() == 1);

    // After first step(): OP_SET is pending & coalesces until step()
    {
        wire::Control c1, c2, c3, c4;
        c1.request_id = 10;
        c1.op = CALIPER_NET_OP_SET;
        c1.name = "lr";
        c1.value = Json(0.2);
        c2.request_id = 11;
        c2.op = CALIPER_NET_OP_SET;
        c2.name = "lr";
        c2.value = Json(0.05);
        c3.request_id = 12;
        c3.op = CALIPER_NET_OP_SET;
        c3.name = "k";
        c3.value = Json(int64_t(99));  // clamped to 10
        c4.request_id = 13;
        c4.op = CALIPER_NET_OP_SET;
        c4.name = "flag";
        c4.value = Json(true);
        REQUIRE(viewer.send(c1));
        REQUIRE(viewer.send(c2));
        REQUIRE(viewer.send(c3));
        REQUIRE(viewer.send(c4));

        for (uint32_t rid : {10u, 11u, 12u, 13u}) {
            wire::ControlReply rep;
            REQUIRE(viewer.wait_for<wire::ControlReply>(&rep, [rid](const wire::ControlReply& r) {
                return r.request_id == rid;
            }));
            CHECK(rep.status == CALIPER_NET_STATUS_OK);
        }
        CHECK(lr.value() == doctest::Approx(1.0));
        REQUIRE(lr.pending().has_value());
        CHECK(*lr.pending() == doctest::Approx(0.05));
    }

    // Queue FIFO actions
    {
        wire::Control r1, r2;
        r1.request_id = 20;
        r1.op = CALIPER_NET_OP_RUN;
        r1.name = "first";
        r2.request_id = 21;
        r2.op = CALIPER_NET_OP_RUN;
        r2.name = "second";
        REQUIRE(viewer.send(r1));
        REQUIRE(viewer.send(r2));
        for (uint32_t rid : {20u, 21u}) {
            wire::ControlReply rep;
            REQUIRE(viewer.wait_for<wire::ControlReply>(&rep, [rid](const wire::ControlReply& r) {
                return r.request_id == rid;
            }));
            CHECK(rep.status == CALIPER_NET_STATUS_QUEUED);
        }
    }

    // Execute step(): applies params and runs FIFO actions
    sess.step();
    CHECK(lr.value() == doctest::Approx(0.05));
    CHECK_FALSE(lr.pending().has_value());
    CHECK(k.value() == 10);
    CHECK(flag.value() == true);
    CHECK(action_log == std::vector<std::string>{"first", "second"});
    {
        wire::ControlReply d1, d2;
        REQUIRE(viewer.wait_for<wire::ControlReply>(&d1, [](const wire::ControlReply& r) {
            return r.request_id == 20 && r.status == CALIPER_NET_STATUS_OK;
        }));
        CHECK(d1.message.value_or("") == "done-1");
        REQUIRE(viewer.wait_for<wire::ControlReply>(&d2, [](const wire::ControlReply& r) {
            return r.request_id == 21 && r.status == CALIPER_NET_STATUS_OK;
        }));
        CHECK(d2.message.value_or("") == "done-2");
    }

    // Bidirectional selection via EVENT select -> ItemSpace & script select() -> SELECTION
    {
        wire::Event ev;
        ev.view = "loss";
        ev.type = CALIPER_NET_EVENT_SELECT;
        ev.detail = Json::object();
        ev.detail.set("space", "batch");
        Json idx = Json::array();
        idx.push(int64_t(7));
        idx.push(int64_t(2));
        idx.push(int64_t(7));
        ev.detail.set("items", std::move(idx));
        REQUIRE(viewer.send(ev));
        wire::Selection sm;
        REQUIRE(viewer.wait_for<wire::Selection>(
            &sm, [](const wire::Selection& s) { return s.space == "batch" && s.items.size() == 2; }));
        CHECK(caliper_test::json_i64_vec(sm.items) == std::vector<int64_t>{2, 7});
        CHECK(sp.selection() == std::vector<int64_t>{2, 7});
        // The viewer can receive SELECTION before on_select runs.
        {
            std::unique_lock<std::mutex> lk(sel_mu);
            sel_cv.wait(lk, [&] { return last_sel.has_value(); });
            CHECK(*last_sel == std::vector<int64_t>{2, 7});
        }

        sp.select({4, 9});
        wire::Selection sm2;
        REQUIRE(viewer.wait_for<wire::Selection>(&sm2, [](const wire::Selection& s) {
            return s.space == "batch" && caliper_test::json_i64_vec(s.items) == std::vector<int64_t>{4, 9};
        }));
    }

    // Pause, step(2), and controller reconnection
    {
        std::atomic<int> steps_done{0};
        std::atomic<bool> in_step{false};
        std::atomic<bool> stop_train{false};
        std::mutex step_mu;
        std::condition_variable step_cv;
        caliper_test::TestViewer reconnected_viewer;
        struct TrainerGuard {
            std::atomic<bool>& stop;
            caliper::Session& session;
            caliper_test::TestViewer& viewer;
            caliper_test::TestViewer& reconnected_viewer;
            std::thread t;
            ~TrainerGuard() {
                stop.store(true);
                viewer.close();
                reconnected_viewer.close();
                // Session close stops the control pump and releases a paused step.
                session.close();
                t.join();
            }
        } trainer{stop_train, sess, viewer, reconnected_viewer, std::thread([&]() {
                      while (!stop_train.load()) {
                          in_step.store(true, std::memory_order_release);
                          sess.step();
                          in_step.store(false, std::memory_order_release);
                          {
                              std::lock_guard<std::mutex> lk(step_mu);
                              steps_done.fetch_add(1, std::memory_order_release);
                          }
                          step_cv.notify_all();
                      }
                  })};

        auto accept = [&](caliper_test::TestViewer& peer, const wire::Control& control) {
            REQUIRE(peer.send(control));
            wire::ControlReply reply;
            REQUIRE(peer.wait_for<wire::ControlReply>(
                &reply, [&](const wire::ControlReply& r) { return r.request_id == control.request_id; }));
            REQUIRE(reply.status == CALIPER_NET_STATUS_OK);
        };
        wire::Control cp;
        cp.request_id = 30;
        cp.op = CALIPER_NET_OP_PAUSE;
        accept(viewer, cp);
        wire::Controls paused_ctl;
        REQUIRE(viewer.wait_for<wire::Controls>(
            &paused_ctl,
            [](const wire::Controls& c) { return caliper_test::controls_run_state(c) == CALIPER_NET_RUN_PAUSED; }));
        CHECK(sess.paused());
        CHECK(in_step.load(std::memory_order_acquire));
        const int at_pause = steps_done.load(std::memory_order_acquire);
        const auto paused_step = caliper_test::controls_run_step(paused_ctl);
        REQUIRE(paused_step.has_value());

        // Service a live parameter update while paused to confirm the trainer is blocked inside wait_while_paused()
        // without advancing steps_done.
        wire::Control set_while_paused;
        set_while_paused.request_id = 301;
        set_while_paused.op = CALIPER_NET_OP_SET;
        set_while_paused.name = "flag";
        set_while_paused.value = Json(false);
        accept(viewer, set_while_paused);
        wire::Controls applied_ctl;
        REQUIRE(viewer.wait_for<wire::Controls>(
            &applied_ctl,
            [](const wire::Controls& c) {
                if (caliper_test::controls_run_state(c) != CALIPER_NET_RUN_PAUSED) return false;
                for (const auto& param : c.params.items()) {
                    const auto* name = param.find("name");
                    const auto* value = param.find("value");
                    if (name && name->as_string() == "flag" && !param.find("pending") &&
                        value && value->is_bool() && !value->as_bool()) return true;
                }
                return false;
            }));
        CHECK(caliper_test::controls_run_step(applied_ctl) == paused_step);
        CHECK_FALSE(flag.value());
        CHECK(steps_done.load(std::memory_order_acquire) == at_pause);

        // Advance exactly 2 steps while paused
        wire::Control cst;
        cst.request_id = 31;
        cst.op = CALIPER_NET_OP_STEP;
        cst.count = 2;
        accept(viewer, cst);
        wire::Controls repaused;
        REQUIRE(viewer.wait_for<wire::Controls>(
            &repaused,
            [&](const wire::Controls& c) {
                const auto step = caliper_test::controls_run_step(c);
                return caliper_test::controls_run_state(c) == CALIPER_NET_RUN_PAUSED &&
                       step && *step > *paused_step;
            }));
        CHECK(caliper_test::controls_run_step(repaused) == *paused_step + 2);
        CHECK(steps_done.load(std::memory_order_acquire) == at_pause + 2);

        // A controller can reconnect while the server route retains the pause.
        viewer.close();
        wire::Welcome reconnect_welcome;
        REQUIRE(reconnected_viewer.connect(sess.stream_url(), &reconnect_welcome));
        REQUIRE(reconnect_welcome.control.value_or(false));
        wire::Views reconnect_views;
        REQUIRE(reconnected_viewer.wait_for<wire::Views>(&reconnect_views));
        wire::Controls retained;
        REQUIRE(reconnected_viewer.wait_for<wire::Controls>(
            &retained, [](const wire::Controls& c) {
                return caliper_test::controls_run_state(c) == CALIPER_NET_RUN_PAUSED;
            }));
        CHECK(steps_done.load(std::memory_order_acquire) == at_pause + 2);
        CHECK(caliper_test::controls_run_step(retained) == caliper_test::controls_run_step(repaused));
        cp.request_id = 32;
        cp.op = CALIPER_NET_OP_RESUME;
        accept(reconnected_viewer, cp);
        {
            std::unique_lock<std::mutex> lk(step_mu);
            step_cv.wait(lk, [&] { return steps_done.load(std::memory_order_acquire) > at_pause + 2; });
        }
        CHECK(steps_done.load(std::memory_order_acquire) > at_pause + 2);
    }

    // control = false refuses CONTROL with forbidden
    {
        caliper::Session ro;
        caliper::ServeOptions ro_opts;
        ro_opts.port = 0;
        ro_opts.script = "readonly_test";
        ro_opts.control = false;
        ro.serve(ro_opts);
        auto p = ro.param("x", 1.0);
        caliper_test::TestViewer v2;
        wire::Welcome w;
        REQUIRE(v2.connect(ro.stream_url(), &w));
        CHECK(w.control.value_or(true) == false);

        wire::Control c;
        c.request_id = 1;
        c.op = CALIPER_NET_OP_SET;
        c.name = "x";
        c.value = Json(2.0);
        REQUIRE(v2.send(c));
        wire::ControlReply rep;
        REQUIRE(v2.wait_for<wire::ControlReply>(&rep, [](const wire::ControlReply& r) { return r.request_id == 1; }));
        CHECK(rep.status == CALIPER_NET_STATUS_ERROR);
        CHECK(rep.error.find("code")->as_string() == CALIPER_NET_ERR_FORBIDDEN);
        CHECK(p.value() == doctest::Approx(1.0));
        v2.close();
        ro.close();
    }
}

TEST_CASE("regression: non-square HWC/CHW images, range slice data_view, and 4-D image batch") {
    caliper::Session sess;
    caliper::ServeOptions so;
    so.port = 0;
    so.script = "image_regression_test";
    sess.serve(so);

    constexpr int H = 6;
    constexpr int W = 10;
    auto px_rgb = [](int y, int x) -> std::array<uint8_t, 3> {
        return {static_cast<uint8_t>(y * 30 + x), static_cast<uint8_t>(100 + y * 10 + x),
                static_cast<uint8_t>(200 - y * 15 - x)};
    };

    // HWC (6, 10, 3)
    std::vector<uint8_t> hwc(static_cast<size_t>(H * W * 3));
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto c = px_rgb(y, x);
            const size_t base = static_cast<size_t>((y * W + x) * 3);
            hwc[base + 0] = c[0];
            hwc[base + 1] = c[1];
            hwc[base + 2] = c[2];
        }
    }

    // CHW (3, 6, 10)
    std::vector<uint8_t> chw(static_cast<size_t>(3 * H * W));
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto c = px_rgb(y, x);
            for (int ch = 0; ch < 3; ++ch) {
                chw[static_cast<size_t>((ch * H + y) * W + x)] = c[static_cast<size_t>(ch)];
            }
        }
    }

    // 4-D HWC batch (2, 6, 10, 3): frame 1 has R += 1
    std::vector<uint8_t> batch(static_cast<size_t>(2 * H * W * 3), 0);
    std::memcpy(batch.data(), hwc.data(), hwc.size());
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto c = px_rgb(y, x);
            const size_t base = hwc.size() + static_cast<size_t>((y * W + x) * 3);
            batch[base + 0] = static_cast<uint8_t>(c[0] + 1);
            batch[base + 1] = c[1];
            batch[base + 2] = c[2];
        }
    }

    caliper::ShowOptions show_now;
    show_now.rate_hz = 0.0;
    REQUIRE(sess.show(caliper::TensorView::from_vector(hwc, {H, W, 3}), "img_hwc", show_now));
    REQUIRE(sess.show(caliper::TensorView::from_vector(chw, {3, H, W}), "img_chw", show_now));
    REQUIRE(sess.show(caliper::TensorView::from_vector(batch, {2, H, W, 3}), "img_batch", show_now));

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));
    wire::Views views;
    REQUIRE(viewer.wait_for<wire::Views>(&views));

    // Verify VIEWS omits channel axis from image dims and announces height=6, width=10.
    auto check_image_view_entry = [&](const std::string& name, size_t expected_dims) {
        const wire::ViewInfo* found = nullptr;
        for (const auto& vi : views.list) {
            if (vi.name == name) {
                found = &vi;
                break;
            }
        }
        REQUIRE(found != nullptr);
        CHECK(found->kind == CALIPER_NET_KIND_IMAGE);
        REQUIRE(found->sources.size() == 1);
        const auto& dims = found->sources[0].dims;
        REQUIRE(dims.size() == expected_dims);
        const auto& dh = dims[expected_dims - 2];
        const auto& dw = dims[expected_dims - 1];
        CHECK(dh.name == "height");
        CHECK(dh.size == static_cast<uint64_t>(H));
        CHECK(dw.name == "width");
        CHECK(dw.size == static_cast<uint64_t>(W));
    };
    check_image_view_entry("img_hwc", 2);
    check_image_view_entry("img_chw", 2);
    check_image_view_entry("img_batch", 3);

    auto verify_full_and_slice = [&](uint32_t sub_id, const std::string& view_name, uint32_t req_base) {
        wire::Subscribe sub;
        sub.sub = sub_id;
        sub.view = view_name;
        sub.request_id = req_base;
        REQUIRE(viewer.send(sub));

        wire::Snapshot full;
        std::shared_ptr<const caliper_net::Bytes> raw_full;
        REQUIRE(viewer.wait_for<wire::Snapshot>(
            &full, [&](const wire::Snapshot& s) { return s.sub == sub_id && s.view == view_name; }, &raw_full));
        CHECK(full.kind == CALIPER_NET_KIND_IMAGE);
        CHECK(full.data.dtype == CALIPER_NET_DTYPE_U8);
        REQUIRE(full.data.shape == std::vector<int64_t>{H, W, 4});
        REQUIRE(full.data.size == static_cast<size_t>(H * W * 4));
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const auto c = px_rgb(y, x);
                const size_t off = static_cast<size_t>((y * W + x) * 4);
                CHECK(full.data.data[off + 0] == c[0]);
                CHECK(full.data.data[off + 1] == c[1]);
                CHECK(full.data.data[off + 2] == c[2]);
                CHECK(full.data.data[off + 3] == 255);
            }
        }

        // Request non-square range slice height=[1,5), width=[2,8) -> (4, 6, 4)
        wire::ViewRequest vr;
        vr.request_id = req_base + 1;
        vr.sub = sub_id;
        vr.view = view_name;
        Json dv = Json::object();
        Json rng = Json::object();
        Json hr = Json::array();
        hr.push(int64_t(1));
        hr.push(int64_t(5));
        Json wr = Json::array();
        wr.push(int64_t(2));
        wr.push(int64_t(8));
        rng.set("height", std::move(hr));
        rng.set("width", std::move(wr));
        dv.set("index", std::move(rng));
        vr.data_view = std::move(dv);
        REQUIRE(viewer.send(vr));

        wire::ViewReply rep;
        REQUIRE(viewer.wait_for<wire::ViewReply>(
            &rep, [&](const wire::ViewReply& r) { return r.request_id == req_base + 1; }));
        CHECK(rep.error.is_null());

        wire::Snapshot sliced;
        std::shared_ptr<const caliper_net::Bytes> raw_sl;
        REQUIRE(viewer.wait_for<wire::Snapshot>(
            &sliced,
            [&](const wire::Snapshot& s) {
                return s.sub == sub_id && s.view == view_name && s.data.shape == std::vector<int64_t>{4, 6, 4};
            },
            &raw_sl));
        REQUIRE(sliced.data.size == static_cast<size_t>(4 * 6 * 4));
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 6; ++x) {
                const auto c = px_rgb(y + 1, x + 2);
                const size_t off = static_cast<size_t>((y * 6 + x) * 4);
                CHECK(sliced.data.data[off + 0] == c[0]);
                CHECK(sliced.data.data[off + 1] == c[1]);
                CHECK(sliced.data.data[off + 2] == c[2]);
                CHECK(sliced.data.data[off + 3] == 255);
            }
        }
    };

    verify_full_and_slice(1, "img_hwc", 10);
    verify_full_and_slice(2, "img_chw", 20);

    // Subscribe to 4-D batch frame 1 via index: {dim0: 1}
    wire::Subscribe sub_b;
    sub_b.sub = 3;
    sub_b.view = "img_batch";
    sub_b.request_id = 30;
    Json bdv = Json::object();
    Json bidx = Json::object();
    bidx.set("dim0", int64_t(1));
    bdv.set("index", std::move(bidx));
    sub_b.data_view = std::move(bdv);
    REQUIRE(viewer.send(sub_b));

    wire::Snapshot bsnap;
    std::shared_ptr<const caliper_net::Bytes> raw_b;
    REQUIRE(viewer.wait_for<wire::Snapshot>(
        &bsnap, [](const wire::Snapshot& s) { return s.sub == 3 && s.view == "img_batch"; }, &raw_b));
    REQUIRE(bsnap.data.shape == std::vector<int64_t>{H, W, 4});
    const auto c00 = px_rgb(0, 0);
    CHECK(bsnap.data.data[0] == static_cast<uint8_t>(c00[0] + 1));
    CHECK(bsnap.data.data[1] == c00[1]);
    CHECK(bsnap.data.data[2] == c00[2]);
    CHECK(bsnap.data.data[3] == 255);

    viewer.close();
    sess.close();
}

TEST_CASE("regression: 0-D scalar and 1-D vector show() work over network and local shm") {
    const float scalar_val = 42.5f;
    const std::vector<float> vec_vals = {1.5f, -2.0f, 3.25f, 4.0f, 5.5f};

    caliper::Session sess;
    caliper::ServeOptions so;
    so.port = 0;
    so.script = "scalar_vec_test";
    sess.serve(so);

#if defined(__APPLE__) || defined(__linux__)
    const fs::path scratch_dir = fs::path(CALIPER_CPP_TEST_SCRATCH_DIR) / "local_scalar_vec_test";
    std::error_code ec;
    fs::remove_all(scratch_dir, ec);
    fs::create_directories(scratch_dir, ec);
    caliper::LocalOptions lo;
    lo.session = "cpp-0d1d-" + std::to_string(getpid());
    lo.script = "scalar_vec_test";
    lo.data_dir = scratch_dir.string();
    lo.write_session_file = true;
    sess.open_local(lo);
    REQUIRE(sess.local_open());
#endif

    caliper::ShowOptions show_now;
    show_now.rate_hz = 0.0;
    REQUIRE(sess.show(caliper::TensorView::from_cpu(&scalar_val, caliper::DType::F32, {}), "scalar0", show_now));
    REQUIRE(sess.show(caliper::TensorView::from_vector(vec_vals, {5}), "vec1", show_now));

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));
    wire::Views views;
    REQUIRE(viewer.wait_for<wire::Views>(&views));

    wire::Subscribe s0;
    s0.sub = 1;
    s0.view = "scalar0";
    s0.request_id = 1;
    REQUIRE(viewer.send(s0));
    wire::ViewReply r0;
    REQUIRE(viewer.wait_for<wire::ViewReply>(&r0, [](const wire::ViewReply& r) { return r.request_id == 1; }));
    CHECK(r0.error.is_null());

    wire::Snapshot snap0;
    std::shared_ptr<const caliper_net::Bytes> raw0;
    REQUIRE(viewer.wait_for<wire::Snapshot>(
        &snap0, [](const wire::Snapshot& s) { return s.view == "scalar0"; }, &raw0));
    REQUIRE(snap0.data.shape == std::vector<int64_t>{1, 1});
    float got0 = 0.0f;
    std::memcpy(&got0, snap0.data.data, sizeof(float));
    CHECK(got0 == doctest::Approx(42.5f));

    wire::Subscribe s1;
    s1.sub = 2;
    s1.view = "vec1";
    s1.request_id = 2;
    REQUIRE(viewer.send(s1));
    wire::ViewReply r1;
    REQUIRE(viewer.wait_for<wire::ViewReply>(&r1, [](const wire::ViewReply& r) { return r.request_id == 2; }));
    CHECK(r1.error.is_null());

    wire::Snapshot snap1;
    std::shared_ptr<const caliper_net::Bytes> raw1;
    REQUIRE(viewer.wait_for<wire::Snapshot>(
        &snap1, [](const wire::Snapshot& s) { return s.view == "vec1"; }, &raw1));
    REQUIRE(snap1.data.shape == std::vector<int64_t>{1, 5});
    float got1[5];
    std::memcpy(got1, snap1.data.data, sizeof(got1));
    for (size_t i = 0; i < 5; ++i) CHECK(got1[i] == doctest::Approx(vec_vals[i]));

#if defined(__APPLE__) || defined(__linux__)
    const std::string ctl_name = "/" + lo.session + "-ctl";
    int cfd = shm_open(ctl_name.c_str(), O_RDONLY, 0);
    REQUIRE(cfd >= 0);
    void* cp = mmap(nullptr, sizeof(CaliperLiveControl), PROT_READ, MAP_SHARED, cfd, 0);
    ::close(cfd);
    REQUIRE(cp != MAP_FAILED);
    const auto* ctl = static_cast<const CaliperLiveControl*>(cp);
    bool saw0 = false, saw1 = false;
    for (const auto& e : ctl->views) {
        if (e.state != CALIPER_LIVE_ENTRY_ACTIVE) continue;
        if (std::strcmp(e.name, "scalar0") == 0) {
            CHECK(e.ndim == 2);
            CHECK(e.shape[0] == 1);
            CHECK(e.shape[1] == 1);
            saw0 = true;
        } else if (std::strcmp(e.name, "vec1") == 0) {
            CHECK(e.ndim == 2);
            CHECK(e.shape[0] == 1);
            CHECK(e.shape[1] == 5);
            saw1 = true;
        }
    }
    CHECK(saw0);
    CHECK(saw1);
    munmap(cp, sizeof(CaliperLiveControl));
    fs::remove_all(scratch_dir, ec);
#endif

    viewer.close();
    sess.close();
}
#endif

TEST_CASE("regression: ParamHandle, ActionHandle, ItemSpace, and Scene remain safe after remove and Session destruction") {
    caliper::ParamHandle<double> removed_param;
    caliper::ParamHandle<double> replaced_param;
    caliper::ParamHandle<int64_t> live_param;
    caliper::ActionHandle removed_act;
    caliper::ActionHandle live_act;
    caliper::ItemSpace space;
    caliper::Scene scene_handle;

    {
        caliper::Session sess;
        removed_param = sess.param("lr", 0.01);
        CHECK_FALSE(removed_param.removed());
        CHECK(removed_param.value() == doctest::Approx(0.01));
        CHECK(removed_param.remove());
        CHECK(removed_param.removed());
        CHECK_FALSE(removed_param.remove());

        replaced_param = sess.param("alpha", 1.0);
        auto newer_param = sess.param("alpha", 2.0);
        CHECK(replaced_param.removed());
        CHECK_FALSE(newer_param.removed());

        live_param = sess.param("epochs", int64_t(10));

        removed_act = sess.action("reset", []() { return std::string("reset"); });
        CHECK(removed_act.remove());
        CHECK(removed_act.removed());
        live_act = sess.action("ping", []() { return std::string("pong"); });

        space = sess.items("samples");
        space.select({3, 1});
        CHECK(space.selection() == std::vector<int64_t>{1, 3});

        scene_handle = sess.scene("world", true);
        CHECK(scene_handle.is_3d());

        // Validation guards: INT64_MIN, invalid UTF-8, malformed view_camera_json, scene bounds.
        CHECK_THROWS_AS(sess.param("bad_i64", INT64_MIN), std::invalid_argument);
        CHECK_THROWS_AS(sess.param("bad_utf8", std::string("\xFF\xFE")), std::invalid_argument);
        caliper::SceneOptions bad_scene;
        bad_scene.view_camera_json = "{not valid json";
        CHECK_THROWS_AS(sess.scene("bad_cam_scene", bad_scene), std::invalid_argument);

        std::vector<float> orig = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
        std::vector<float> vecs = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        std::vector<float> short_vals = {1.0f};
        caliper::SceneArrowsOptions bad_arrows;
        bad_arrows.values = caliper::TensorView::from_vector(short_vals, {1});
        CHECK_THROWS_AS(scene_handle.arrows("bad_a", caliper::TensorView::from_vector(orig, {2, 3}),
                                            caliper::TensorView::from_vector(vecs, {2, 3}), bad_arrows),
                        std::invalid_argument);
        std::vector<uint8_t> bad_img(30, 0);
        CHECK_THROWS_AS(scene_handle.image("bad_i", caliper::TensorView::from_vector(bad_img, {5, 6, 1})),
                        std::invalid_argument);
    }

    // Session is destroyed: every handle must degrade safely with zero UAF.
    CHECK(removed_param.removed());
    CHECK(removed_param.value() == doctest::Approx(0.0));
    CHECK_FALSE(removed_param.pending().has_value());
    CHECK(removed_param.version() == 0);
    CHECK_FALSE(removed_param.remove());
    CHECK_THROWS_AS(removed_param.set(0.5), std::runtime_error);

    CHECK(replaced_param.removed());
    CHECK(replaced_param.value() == doctest::Approx(0.0));
    CHECK(live_param.removed());
    CHECK(live_param.value() == 0);
    CHECK_THROWS_AS(live_param.set(int64_t(5)), std::runtime_error);

    CHECK(removed_act.removed());
    CHECK_FALSE(removed_act.remove());
    CHECK(live_act.removed());
    CHECK_FALSE(live_act.remove());

    CHECK(space.selection().empty());
    CHECK_FALSE(space.truncated());
    CHECK(space.select({1, 2}).empty());
    space.clear();

    CHECK_FALSE(scene_handle.is_3d());
    CHECK_FALSE(scene_handle.watched());
    CHECK_FALSE(scene_handle.clear());
}

TEST_CASE("Concurrent first show calls share the view epoch and obey the rate limit") {
    caliper::Session sess;
    caliper::ShowOptions opts;
    opts.rate_hz = 0;
    auto first_opts = opts;
    const std::array<float, 4> values{1, 2, 3, 4};
    const auto host = caliper::TensorView::from_cpu(values.data(), caliper::DType::F32, {2, 2});

    bool remove = false;
    bool declare_first = true;
    bool throttled = false;
    bool wait_for_interval = false;
    SUBCASE("Both calls publish at an unlimited rate") {}
    SUBCASE("The later publication inherits the first publication's rate limit") {
        opts.rate_hz.reset();
        // The interval of the smallest normal rate is not finite, thus a stalled host cannot reach the next publication.
        first_opts.rate_hz = std::numeric_limits<double>::min();
        throttled = true;
    }
    SUBCASE("Both calls publish after the default rate interval") {
        opts.rate_hz.reset();
        first_opts.rate_hz.reset();
        wait_for_interval = true;
    }
    SUBCASE("Remove cancels a call before declaration") {
        remove = true;
        declare_first = false;
    }
    SUBCASE("Remove cancels a call from before a new declaration") { remove = true; }

    std::promise<void> entered, resume;
    auto reached = entered.get_future();
    auto released = resume.get_future();
    bool copying = false;  // set on the show thread before `entered`, read after `reached`
    auto slow = host;
    slow.device = caliper::Device::cuda();
    slow.to_cpu = [&] {
        copying = true;
        entered.set_value();
        released.wait();
        return host;
    };
    auto shown = std::async(std::launch::async, [&] {
        // Ends the test's wait for the copy also when show() returns or throws before it.
        struct Leave {
            std::promise<void>& entered;
            const bool& copying;
            ~Leave() {
                if (!copying) entered.set_value();
            }
        } leave{entered, copying};
        return sess.show(slow, "grid", opts);
    });
    // Releases the held call also when an assertion ends the test early, before `shown` joins it.
    struct Release {
        std::promise<void>& resume;
        bool sent = false;
        void operator()() {
            if (!sent) resume.set_value();
            sent = true;
        }
        ~Release() { (*this)(); }
    } release{resume};
    reached.wait();
    REQUIRE(copying);

    if (declare_first) CHECK(sess.show(host, "grid", first_opts));
    if (remove) {
        sess.remove("grid");
        if (declare_first) CHECK(sess.show(host, "grid", first_opts));
    }
    if (wait_for_interval) {
        // The product measures the rate interval on the steady clock. A slow host only adds to the interval.
        const auto interval = std::chrono::duration<double>(1.0 / caliper::kDefaultRateHz);
        std::this_thread::sleep_for(std::chrono::ceil<std::chrono::milliseconds>(interval));
    }
    release();
    CHECK(shown.get() == (!remove && !throttled));
    CHECK(sess.data_view("grid").empty() == !declare_first);
}

#if !defined(_WIN32)
TEST_CASE("show() reconciles stale subscriber data_view on rank/shape change without throwing") {
    caliper::Session sess;
    caliper::ServeOptions serve_opts;
    serve_opts.port = 0;
    serve_opts.script = "stale_dv_regression";
    sess.serve(serve_opts);

    // 1. Publish a 3-D tiled heatmap (same shape/view pattern as conv1 probe activations).
    std::vector<float> act3d(10 * 4 * 4, 1.0f);
    caliper::ShowOptions opts3d;
    opts3d.dims = {"channel", "height", "width"};
    opts3d.data_view_json = R"({"tile":"channel"})";
    opts3d.rate_hz = 0.0;
    REQUIRE(sess.show(caliper::TensorView::from_vector(act3d, {10, 4, 4}), "conv1.act", opts3d));

    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));
    wire::Views views1;
    REQUIRE(viewer.wait_for<wire::Views>(&views1));

    // Subscribe to the 3-D tiled view so the subscriber group holds {"source":"default","tile":"channel"}.
    wire::Subscribe sub;
    sub.sub = 1;
    sub.view = "conv1.act";
    sub.request_id = 1;
    REQUIRE(viewer.send(sub));

    wire::ViewReply vr1;
    REQUIRE(viewer.wait_for<wire::ViewReply>(&vr1, [](const wire::ViewReply& r) { return r.request_id == 1; }));
    REQUIRE(vr1.error.is_null());
    REQUIRE(vr1.data_view.find("tile") != nullptr);
    CHECK(vr1.data_view.find("tile")->as_string() == "channel");

    wire::Snapshot sn1;
    std::shared_ptr<const caliper_net::Bytes> raw1;
    REQUIRE(viewer.wait_for<wire::Snapshot>(&sn1, [](const wire::Snapshot& s) { return s.view == "conv1.act"; }, &raw1));
    CHECK(sn1.data.shape.size() == 2);
    const uint64_t seq1 = sn1.seq;

    // 2. Replace the same view name with a 4-D tensor where {"tile":"channel"} is invalid.
    // Must not throw DataViewError into the producer; must fall back to the new default layout.
    std::vector<float> act4d(2 * 10 * 4 * 4, 2.5f);
    caliper::ShowOptions opts4d;
    opts4d.dims = {"batch", "channel", "height", "width"};
    opts4d.rate_hz = 0.0;
    CHECK_NOTHROW(REQUIRE(
        sess.show(caliper::TensorView::from_vector(act4d, {2, 10, 4, 4}), "conv1.act", opts4d)));

    wire::Snapshot sn2;
    std::shared_ptr<const caliper_net::Bytes> raw2;
    REQUIRE(viewer.wait_for<wire::Snapshot>(
        &sn2, [&](const wire::Snapshot& s) { return s.view == "conv1.act" && s.seq > seq1; }, &raw2));
    CHECK(sn2.data.shape == std::vector<int64_t>{4, 4});
    const uint64_t seq2 = sn2.seq;

    // 3. Replace again with a 2-D tensor with completely different dimension names.
    std::vector<float> mat2d(3 * 5, 4.0f);
    caliper::ShowOptions opts2d;
    opts2d.dims = {"row", "col"};
    opts2d.rate_hz = 0.0;
    CHECK_NOTHROW(REQUIRE(sess.show(caliper::TensorView::from_vector(mat2d, {3, 5}), "conv1.act", opts2d)));

    wire::Snapshot sn3;
    std::shared_ptr<const caliper_net::Bytes> raw3;
    REQUIRE(viewer.wait_for<wire::Snapshot>(
        &sn3, [&](const wire::Snapshot& s) { return s.view == "conv1.act" && s.seq > seq2; }, &raw3));
    CHECK(sn3.data.shape == std::vector<int64_t>{3, 5});

    viewer.close();
    sess.close();
}

TEST_CASE("regression: ControlsState::step() periodically broadcasts run.step and flushes trailing steps") {
    caliper::Session sess;
    caliper::ServeOptions so;
    so.port = 0;
    so.script = "periodic_step_report_test";
    sess.serve(so);

    // The viewer closes before the future joins its worker on assertion failure.
    std::future<int64_t> close_done;
    caliper_test::TestViewer viewer;
    REQUIRE(viewer.connect(sess.stream_url()));

    wire::Controls init_ctl;
    REQUIRE(viewer.wait_for<wire::Controls>(&init_ctl));
    CHECK(caliper_test::controls_run_state(init_ctl) == CALIPER_NET_RUN_NONE);
    CHECK_FALSE(caliper_test::controls_run_step(init_ctl).has_value());

    int64_t last_step = 0;
    auto check_step = [&](const wire::Controls& ctl, int64_t target) {
        REQUIRE(caliper_test::controls_run_state(ctl) == CALIPER_NET_RUN_RUNNING);
        const auto step = caliper_test::controls_run_step(ctl);
        REQUIRE(step.has_value());
        REQUIRE(*step > last_step);
        REQUIRE(*step <= target);
        last_step = *step;
    };
    auto expect_step = [&](int64_t target) {
        while (last_step < target) {
            wire::Controls ctl;
            REQUIRE(viewer.wait_for<wire::Controls>(&ctl));
            check_step(ctl, target);
        }
    };

    // Wait for each report before the next step can replace it in the sender queue.
    for (int64_t step : {1, 2, 3}) {
        sess.step();
        expect_step(step);
    }

    // The pump can report the last step with no further step() call.
    for (int i = 0; i < 10; ++i) sess.step();
    CHECK(sess.current_step() == 13);
    expect_step(13);

    // The request resets the producer's idle timer without a Controls update.
    // Read through the next heartbeat after the reply and check for duplicate reports.
    wire::ViewRequest idle_probe;
    idle_probe.request_id = 1;
    idle_probe.sub = 1;
    idle_probe.view = "unused";
    REQUIRE(viewer.send(idle_probe));
    bool saw_probe_reply = false;
    for (;;) {
        caliper_test::ReceivedFrame frame;
        REQUIRE(viewer.wait_for_any(&frame));
        REQUIRE_FALSE(std::holds_alternative<wire::Controls>(frame.msg));
        if (const auto* reply = std::get_if<wire::ViewReply>(&frame.msg)) {
            REQUIRE(reply->request_id == idle_probe.request_id);
            REQUIRE(reply->error.is_object());
            const auto* code = reply->error.find("code");
            REQUIRE(code != nullptr);
            CHECK(code->as_string() == CALIPER_NET_ERR_UNKNOWN_SUBSCRIPTION);
            saw_probe_reply = true;
        }
        if (saw_probe_reply && std::holds_alternative<wire::Ping>(frame.msg)) break;
    }

    // Close flushes the queue before Bye while the viewer reads the final frames.
    close_done = std::async(std::launch::async, [&] {
        for (int i = 0; i < 5; ++i) sess.step();
        const auto final_step = sess.current_step();
        sess.close();
        return final_step;
    });
    for (;;) {
        caliper_test::ReceivedFrame frame;
        REQUIRE(viewer.wait_for_any(&frame));
        if (const auto* ctl = std::get_if<wire::Controls>(&frame.msg)) check_step(*ctl, 18);
        if (const auto* bye = std::get_if<wire::Bye>(&frame.msg)) {
            CHECK(bye->reason == CALIPER_NET_BYE_SHUTDOWN);
            break;
        }
    }
    CHECK(last_step == 18);
    viewer.close();
    CHECK(close_done.get() == 18);
}
#endif

TEST_CASE("serve() writes CALIPER_RUN_LINK_FILE atomically when set") {
    const fs::path scratch_dir = fs::path(CALIPER_CPP_TEST_SCRATCH_DIR) / "run_link_file_test";
    std::error_code ec;
    fs::remove_all(scratch_dir, ec);
    const fs::path link_file = scratch_dir / "nested" / "link.txt";

    struct EnvGuard {
        std::string prev;
        bool had = false;
        static bool set_var(const char* name, const std::string& val) {
#if defined(_WIN32)
            return _putenv_s(name, val.c_str()) == 0;
#else
            return setenv(name, val.c_str(), 1) == 0;
#endif
        }
        static void unset_var(const char* name) {
#if defined(_WIN32)
            _putenv_s(name, "");
#else
            unsetenv(name);
#endif
        }
        EnvGuard() {
#if defined(_WIN32)
            char* p = nullptr;
            size_t len = 0;
            if (_dupenv_s(&p, &len, "CALIPER_RUN_LINK_FILE") == 0 && p != nullptr) {
                had = true;
                prev = p;
                std::free(p);
            }
#else
            const char* p = std::getenv("CALIPER_RUN_LINK_FILE");
            if (p != nullptr) {
                had = true;
                prev = p;
            }
#endif
        }
        ~EnvGuard() {
            if (had) {
                set_var("CALIPER_RUN_LINK_FILE", prev);
            } else {
                unset_var("CALIPER_RUN_LINK_FILE");
            }
        }
    } env_guard;

    REQUIRE(EnvGuard::set_var("CALIPER_RUN_LINK_FILE", link_file.u8string()));

    caliper::Session sess;
    caliper::ServeOptions sopts;
    sopts.port = 0;
    sopts.script = "managed_link_test";
    sess.serve(sopts);
    REQUIRE(sess.serving());

    REQUIRE(fs::is_regular_file(link_file));
#if !defined(_WIN32)
    struct stat st {};
    REQUIRE(::stat(link_file.c_str(), &st) == 0);
    CHECK((st.st_mode & 0777) == 0600);
#endif
    std::ifstream in(link_file, std::ios::binary);
    std::string contents((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(contents == sess.url() + "\n");

    // Verify no leftover temporary sibling remains.
    int extra_count = 0;
    for (const auto& entry : fs::directory_iterator(link_file.parent_path())) {
        if (entry.path() != link_file) ++extra_count;
    }
    CHECK(extra_count == 0);

    sess.close();
    fs::remove_all(scratch_dir, ec);
}
