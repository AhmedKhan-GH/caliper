// test_cpp_wire.cpp: golden wire v3 / v3.1 / v3.2 / invalid fixture tests and
// round-trip wire decoding tests for every frame emitted by Caliper::Caliper.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <caliper/caliper.hpp>

#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#if !defined(_WIN32)
#  include "test_viewer_helper.h"
#endif

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace wire = caliper_net::wire;
using caliper_net::Json;

namespace {

std::vector<uint8_t> read_bin(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    REQUIRE(f.good());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

Json read_json(const fs::path& p) {
    std::ifstream f(p);
    REQUIRE(f.good());
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Json out;
    std::string err;
    REQUIRE_MESSAGE(Json::parse(text.data(), text.size(), &out, &err, 64), err);
    return out;
}

fs::path fixtures_dir() { return fs::path(CALIPER_WIRE_FIXTURES_DIR); }

}  // namespace

TEST_CASE("wire golden fixtures: v3, v3_1, and v3_2 decode cleanly") {
    const std::vector<fs::path> dirs = {
        fixtures_dir(),
        fixtures_dir() / "v3_1",
        fixtures_dir() / "v3_2",
    };
    size_t checked = 0;
    for (const auto& dir : dirs) {
        REQUIRE(fs::is_directory(dir));
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".bin") continue;
            const fs::path bin_path = entry.path();
            const fs::path json_path = bin_path.parent_path() / (bin_path.stem().string() + ".json");
            if (!fs::exists(json_path)) continue;

            const auto bytes = read_bin(bin_path);
            const Json expected = read_json(json_path);
            wire::Message msg;
            const wire::DecodeResult res = wire::decode(bytes.data(), bytes.size(), &msg);
            INFO("fixture: " << bin_path.string() << " error: " << res.message);
            REQUIRE(res.ok());

            const Json* hdr = expected.find("header");
            REQUIRE(hdr != nullptr);
            int64_t expected_type = 0;
            REQUIRE(hdr->find("type")->get_i64(&expected_type));
            CHECK(res.type == static_cast<uint16_t>(expected_type));

            // Re-encode non-unknown messages and verify decoded frame matches cleanly.
            if (!std::holds_alternative<wire::Unknown>(msg)) {
                std::vector<uint8_t> reenc;
                std::string ferr;
                INFO("re-encoding: " << bin_path.string());
                REQUIRE_MESSAGE(wire::encode(msg, &reenc, &ferr), ferr);
                wire::Message msg2;
                const wire::DecodeResult res2 = wire::decode(reenc.data(), reenc.size(), &msg2);
                REQUIRE(res2.ok());
                CHECK(res2.type == res.type);
            }
            ++checked;
        }
    }
    CHECK(checked >= 60);
}

TEST_CASE("wire golden invalid fixtures: v3 and v3_2 invalid frames rejected") {
    {
        const fs::path inv_dir = fixtures_dir() / "invalid";
        const Json expect = read_json(inv_dir / "expect.json");
        size_t count = 0;
        for (const auto& kv : expect.members()) {
            const std::string& filename = kv.first;
            const Json& expected = kv.second;
            const auto bytes = read_bin(inv_dir / filename);
            wire::Message msg;
            const wire::DecodeResult res = wire::decode(bytes.data(), bytes.size(), &msg);
            INFO("invalid fixture: " << filename);
            CHECK(res.status == wire::DecodeResult::Status::BadFrame);
            int64_t want_code = 0;
            if (const Json* cc = expected.find("close_code"); cc && cc->get_i64(&want_code)) {
                CHECK(res.close_code == want_code);
            }
            if (const Json* rn = expected.find("reason"); rn && rn->is_string()) {
                CHECK(res.reason == rn->as_string());
            }
            ++count;
        }
        CHECK(count >= 15);
    }

    {
        const fs::path inv32 = fixtures_dir() / "v3_2" / "invalid";
        const Json expect = read_json(inv32 / "expect.json");
        size_t count = 0;
        for (const auto& kv : expect.members()) {
            const std::string& filename = kv.first;
            const auto bytes = read_bin(inv32 / filename);
            wire::Message msg;
            const wire::DecodeResult res = wire::decode(bytes.data(), bytes.size(), &msg);
            INFO("v3_2 invalid fixture: " << filename);
            CHECK_FALSE(res.ok());
            ++count;
        }
        CHECK(count >= 50);
    }
}

#if !defined(_WIN32)
TEST_CASE("Caliper::Caliper emits wire-valid VIEWS, SNAPSHOT, SERIES, CONTROLS, SELECTION, and 3.2 piece SCENE frames") {
    caliper::Session sess;
    caliper::ServeOptions so;
    so.port = 0;
    so.script = "wire_test";
    sess.serve(so);
    REQUIRE(sess.serving());

    // Pre-populate views, controls, item space, and scene before viewer connects.
    std::vector<float> mat = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    sess.show(caliper::TensorView::from_vector(mat, {2, 3}), "grid");
    sess.series(0.5, "loss");
    sess.series(0.25, "loss");
    caliper::ParamOptions lr_opts;
    lr_opts.min = 0.0001;
    lr_opts.max = 1.0;
    lr_opts.log = true;
    auto p_lr = sess.param("lr", 0.01, lr_opts);
    auto act = sess.action("snap", []() { return std::string("ok"); });
    auto sp = sess.items("samples");
    sp.select({1, 3, 5});

    auto sc = sess.scene("world", true);
    std::vector<float> centers = {0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f};
    std::vector<float> halves = {0.5f, 0.5f, 0.5f, 0.25f, 0.25f, 0.25f};
    caliper::SceneBoxesOptions box_opts;
    box_opts.fill = true;
    box_opts.rate_hz = 0.0;
    sc.boxes("boxes", caliper::TensorView::from_vector(centers, {2, 3}),
             caliper::TensorView::from_vector(halves, {2, 3}), box_opts);
    sc.classes({{0, "bg", std::array<uint8_t, 4>{10, 20, 30, 255}}, {1, "fg", std::nullopt}});
    std::array<float, 16> id_mat = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2, 3, 1};
    sc.transform("boxes", id_mat);

    caliper_test::TestViewer viewer;
    wire::Welcome welcome;
    REQUIRE(viewer.connect(sess.stream_url(), 5000, &welcome));
    CHECK(welcome.role == CALIPER_NET_ROLE_PRODUCER);

    wire::Views views;
    REQUIRE(viewer.wait_for<wire::Views>(&views));
    CHECK(views.list.size() == 3);  // grid, loss, world

    wire::Controls controls;
    REQUIRE(viewer.wait_for<wire::Controls>(&controls));
    CHECK(controls.params.size() == 1);
    CHECK(controls.actions.size() == 1);

    wire::Selection sel;
    REQUIRE(viewer.wait_for<wire::Selection>(&sel));
    CHECK(sel.space == "samples");
    CHECK(caliper_test::json_i64_vec(sel.items) == std::vector<int64_t>{1, 3, 5});

    // Subscribe to heatmap `grid`
    wire::Subscribe sub_grid;
    sub_grid.sub = 1;
    sub_grid.view = "grid";
    sub_grid.request_id = 10;
    REQUIRE(viewer.send(sub_grid));

    wire::ViewReply vr_grid;
    REQUIRE(viewer.wait_for<wire::ViewReply>(&vr_grid, [](const wire::ViewReply& r) { return r.request_id == 10; }));
    CHECK(vr_grid.error.is_null());

    wire::Snapshot snap;
    std::shared_ptr<const caliper_net::Bytes> snap_raw;
    REQUIRE(viewer.wait_for<wire::Snapshot>(&snap, [](const wire::Snapshot& s) { return s.view == "grid"; }, 5000,
                                            &snap_raw));
    CHECK(snap.data.shape == std::vector<int64_t>{2, 3});
    REQUIRE(snap.data.size == 6 * sizeof(float));
    float vals[6];
    std::memcpy(vals, snap.data.data, sizeof(vals));
    CHECK(vals[0] == doctest::Approx(1.0f));
    CHECK(vals[5] == doctest::Approx(6.0f));

    // Subscribe to series `loss`
    wire::Subscribe sub_loss;
    sub_loss.sub = 2;
    sub_loss.view = "loss";
    sub_loss.request_id = 11;
    REQUIRE(viewer.send(sub_loss));

    wire::Series ser;
    std::shared_ptr<const caliper_net::Bytes> ser_raw;
    REQUIRE(viewer.wait_for<wire::Series>(&ser, [](const wire::Series& s) { return s.view == "loss"; }, 5000,
                                          &ser_raw));
    CHECK(ser.total == 2);
    REQUIRE(ser.values.size == 2 * sizeof(float));
    float svals[2];
    std::memcpy(svals, ser.values.data, sizeof(svals));
    CHECK(svals[0] == doctest::Approx(0.5f));
    CHECK(svals[1] == doctest::Approx(0.25f));

    // Subscribe to scene `world` and verify RESOURCE + piece-form SCENE_UPDATE + CLASSES + TRANSFORMS
    wire::Subscribe sub_scene;
    sub_scene.sub = 3;
    sub_scene.view = "world";
    sub_scene.request_id = 12;
    REQUIRE(viewer.send(sub_scene));

    wire::SceneClear sc_reset;
    REQUIRE(viewer.wait_for<wire::SceneClear>(&sc_reset, [](const wire::SceneClear& c) { return c.reset; }));
    wire::SceneClasses sc_cls;
    REQUIRE(viewer.wait_for<wire::SceneClasses>(&sc_cls));
    wire::SceneTransforms sc_tr;
    REQUIRE(viewer.wait_for<wire::SceneTransforms>(&sc_tr));
    CHECK(sc_tr.paths == std::vector<std::string>{"boxes"});
    wire::Resource res_boxes;
    std::shared_ptr<const caliper_net::Bytes> res_raw;
    REQUIRE(viewer.wait_for<wire::Resource>(&res_boxes, [](const wire::Resource& r) { return r.resource == "boxes"; },
                                            5000, &res_raw));
    CHECK(res_boxes.count == 2);
    CHECK(res_boxes.stride == 64);
    CHECK(wire::scene_program_id(res_boxes.program));

    wire::SceneUpdate sc_upd;
    REQUIRE(viewer.wait_for<wire::SceneUpdate>(&sc_upd, [](const wire::SceneUpdate& u) { return u.part == "boxes"; }));
    REQUIRE(sc_upd.program.has_value());
    CHECK(*sc_upd.program == res_boxes.program);
    CHECK(sc_upd.piece.find("name")->as_string() == "boxes");
    CHECK(sc_upd.arrays.empty());
    CHECK(sc_upd.names == std::vector<std::string>{"centers", "half_sizes"});

    // Send CONTROL set and verify CONTROL_REPLY
    wire::Control ctl_set;
    ctl_set.request_id = 20;
    ctl_set.op = CALIPER_NET_OP_SET;
    ctl_set.name = "lr";
    ctl_set.value = Json(0.05);
    REQUIRE(viewer.send(ctl_set));

    wire::ControlReply ctl_rep;
    REQUIRE(viewer.wait_for<wire::ControlReply>(&ctl_rep, [](const wire::ControlReply& r) { return r.request_id == 20; }));
    CHECK(ctl_rep.status == CALIPER_NET_STATUS_OK);
    CHECK(p_lr.value() == doctest::Approx(0.05));

    viewer.close();
    sess.close();
}
#endif
