// test_cpp_sending.cpp: comprehensive tests for Caliper::Caliper sending
// (framework isolation, local shm, serve, Hub connect, data views, 3.2 scenes,
// run controls, selection, refusal, and disconnect grace).
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <caliper/caliper.hpp>

#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#if !defined(_WIN32)
#  include "net/hub.h"
#  include "test_viewer_helper.h"
#endif

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#  include "live/live_shm.h"
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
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
    REQUIRE(fs::exists(sess.local_session_file()));

    // 1. Strided f32 heatmap (transposed 2x3 from 3x2 backing array)
    std::vector<float> backing = {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f};
    auto strided = caliper::TensorView::from_cpu(backing.data(), caliper::DType::F32, {2, 3}, {1, 2});
    caliper::ShowOptions show_magma;
    show_magma.cmap = "magma";
    show_magma.rate_hz = 0.0;
    REQUIRE(sess.show(strided, "strided_hm", show_magma));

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

    munmap(cp, sizeof(CaliperLiveControl));
    const std::string sfile = sess.local_session_file();
    sess.close_local();
    CHECK_FALSE(sess.local_open());
    CHECK_FALSE(fs::exists(sfile));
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
    REQUIRE(viewer.wait_for<wire::Snapshot>(&sn1, [](const wire::Snapshot& s) { return s.view == "layers"; }, 5000,
                                            &raw1));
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
    REQUIRE(viewer.wait_for<wire::Snapshot>(&sn2, [](const wire::Snapshot& s) { return s.view == "layers"; }, 5000,
                                            &raw2));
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
    REQUIRE(viewer.wait_for<wire::Snapshot>(&sn3, [](const wire::Snapshot& s) { return s.view == "layers"; }, 5000,
                                            &raw3));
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
    REQUIRE(viewer.wait_for<wire::Snapshot>(&sn4, [](const wire::Snapshot& s) { return s.view == "layers"; }, 5000,
                                            &raw4));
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
    REQUIRE(sess.wait_connected(5000));
    CHECK(sess.connected());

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
        &sessions, [&](const wire::Sessions& s) { return !s.list.empty(); }, 5000));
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
    REQUIRE(viewer.wait_for<wire::Snapshot>(&sn, [](const wire::Snapshot& s) { return s.view == "weights"; }, 5000,
                                            &raw));
    float vals[4];
    std::memcpy(vals, sn.data.data, sizeof(vals));
    CHECK(vals[0] == doctest::Approx(7.0f));
    CHECK(vals[3] == doctest::Approx(10.0f));

    viewer.close();
    sess.disconnect();
    sess.close();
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

TEST_CASE("run controls: param validation, checkpoint timing, actions, pause/step/resume, grace, control=false, items") {
    caliper::Session sess;
    caliper::ServeOptions serve_opts;
    serve_opts.port = 0;
    serve_opts.script = "ctl_test";
    serve_opts.control = true;
    sess.serve(serve_opts);
    sess.set_release_grace_ms(150);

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

    std::vector<int64_t> last_sel;
    caliper::ItemSpaceOptions sp_opts;
    sp_opts.on_select = [&](const std::vector<int64_t>& ids) { last_sel = ids; };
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
        CHECK(last_sel == std::vector<int64_t>{2, 7});

        sp.select({4, 9});
        wire::Selection sm2;
        REQUIRE(viewer.wait_for<wire::Selection>(&sm2, [](const wire::Selection& s) {
            return s.space == "batch" && caliper_test::json_i64_vec(s.items) == std::vector<int64_t>{4, 9};
        }));
    }

    // Pause, step(2), and disconnect auto-resume grace
    {
        std::atomic<int> steps_done{0};
        std::atomic<bool> stop_train{false};
        std::thread trainer([&]() {
            while (!stop_train.load()) {
                sess.step();
                steps_done.fetch_add(1);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });

        wire::Control cp;
        cp.request_id = 30;
        cp.op = CALIPER_NET_OP_PAUSE;
        REQUIRE(viewer.send(cp));
        wire::Controls paused_ctl;
        REQUIRE(viewer.wait_for<wire::Controls>(
            &paused_ctl,
            [](const wire::Controls& c) { return caliper_test::controls_run_state(c) == CALIPER_NET_RUN_PAUSED; },
            3000));
        CHECK(sess.paused());
        const int at_pause = steps_done.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        CHECK(steps_done.load() == at_pause);

        // Advance exactly 2 steps while paused
        wire::Control cst;
        cst.request_id = 31;
        cst.op = CALIPER_NET_OP_STEP;
        cst.count = 2;
        REQUIRE(viewer.send(cst));
        wire::Controls repaused;
        REQUIRE(viewer.wait_for<wire::Controls>(
            &repaused,
            [&](const wire::Controls& c) {
                return caliper_test::controls_run_state(c) == CALIPER_NET_RUN_PAUSED &&
                       steps_done.load() >= at_pause + 2;
            },
            3000));
        CHECK(steps_done.load() == at_pause + 2);

        // Disconnect viewer while paused -> auto-resumes after 150ms release grace
        viewer.close();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
        while (steps_done.load() <= at_pause + 2 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        CHECK(steps_done.load() > at_pause + 2);

        stop_train.store(true);
        sess.resume();
        trainer.join();
    }

    sess.close();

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
        REQUIRE(v2.connect(ro.stream_url(), 5000, &w));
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
#endif
