// test_cpp_wire.cpp: golden wire v3 / v3.1 / v3.2 / invalid fixture tests and
// round-trip wire decoding tests for every frame emitted by Caliper::Caliper.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "../../tests/test_notice.h"

#include <caliper/caliper.hpp>

#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#if !defined(_WIN32)
#  include "test_viewer_helper.h"
#endif

#include <algorithm>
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

uint64_t json_u64(const Json& j, const char* key) {
    uint64_t v = 0;
    REQUIRE(j.find(key) != nullptr);
    REQUIRE(j.find(key)->get_u64(&v));
    return v;
}

template <typename T>
T read_elem(const wire::Section& s, size_t k) {
    T v{};
    std::memcpy(&v, s.data + sizeof(T) * k, sizeof(T));
    return v;
}

#if !defined(_WIN32)
void check_emitted_against_golden(const std::shared_ptr<const caliper_net::Bytes>& raw,
                                  const fs::path& golden_json_rel,
                                  const std::vector<std::string>& required_meta_keys,
                                  const std::vector<std::string>& expected_section_names) {
    REQUIRE(raw != nullptr);
    REQUIRE_FALSE(raw->empty());
    const Json golden = read_json(fixtures_dir() / golden_json_rel);
    const Json* ghdr = golden.find("header");
    const Json* gmeta = golden.find("meta");
    const Json* gsecs = golden.find("sections");
    REQUIRE(ghdr != nullptr);
    REQUIRE(gmeta != nullptr);
    REQUIRE(gsecs != nullptr);

    wire::Frame f;
    wire::FrameError fe;
    INFO("golden=" << golden_json_rel.string());
    REQUIRE_MESSAGE(wire::decode_frame(raw->data(), raw->size(), &f, &fe), fe.reason << ": " << fe.message);
    CHECK(f.type == json_u64(*ghdr, "type"));
    CHECK(f.major == CALIPER_NET_PROTOCOL_MAJOR);
    CHECK(f.minor == CALIPER_NET_PROTOCOL_MINOR);
    CHECK(f.meta.is_object());

    for (const std::string& key : required_meta_keys) {
        INFO("key=" << key << " golden=" << golden_json_rel.string());
        const Json* gv = gmeta->find(key);
        const Json* fv = f.meta.find(key);
        REQUIRE(gv != nullptr);
        REQUIRE(fv != nullptr);
        CHECK(fv->is_object() == gv->is_object());
        CHECK(fv->is_array() == gv->is_array());
        CHECK(fv->is_string() == gv->is_string());
        CHECK(fv->is_bool() == gv->is_bool());
        CHECK(fv->is_number() == gv->is_number());
    }

    REQUIRE(f.sections.size() == expected_section_names.size());
    for (size_t i = 0; i < expected_section_names.size(); ++i) {
        CHECK(f.sections[i].name == expected_section_names[i]);
        CHECK(f.sections[i].offset % 8 == 0);
        // Check section dtype matches the golden fixture's section of the same name.
        bool matched_golden = false;
        for (const Json& gs : gsecs->items()) {
            if (gs.find("name") && gs.find("name")->as_string() == expected_section_names[i]) {
                CHECK(f.sections[i].dtype == static_cast<int64_t>(json_u64(gs, "dtype")));
                matched_golden = true;
                break;
            }
        }
        CHECK(matched_golden);
    }

    wire::Message msg;
    const wire::DecodeResult dr = wire::decode(raw->data(), raw->size(), &msg);
    REQUIRE_MESSAGE(dr.ok(), dr.error_code << ": " << dr.message);
    CHECK(wire::message_type(msg) == f.type);

    std::vector<uint8_t> reenc;
    std::string err;
    REQUIRE_MESSAGE(wire::encode(msg, &reenc, &err, f.minor), err);
    CHECK(reenc == *raw);
}
#endif

}  // namespace

TEST_CASE("wire golden fixtures: v3, v3_1, and v3_2 match metadata, sections, and canonical bytes") {
    const std::vector<fs::path> dirs = {
        fixtures_dir(),
        fixtures_dir() / "v3_1",
        fixtures_dir() / "v3_2",
    };
    size_t checked = 0;
    for (const auto& dir : dirs) {
        REQUIRE(fs::is_directory(dir));
        std::vector<fs::path> bins;
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".bin") {
                bins.push_back(entry.path());
            }
        }
        std::sort(bins.begin(), bins.end());
        for (const fs::path& bin_path : bins) {
            const std::string stem = bin_path.stem().string();
            const fs::path json_path = bin_path.parent_path() / (stem + ".json");
            if (!fs::exists(json_path)) continue;

            const auto bytes = read_bin(bin_path);
            const Json expected = read_json(json_path);

            wire::Frame f;
            wire::FrameError fe;
            INFO("fixture: " << bin_path.string());
            REQUIRE_MESSAGE(wire::decode_frame(bytes.data(), bytes.size(), &f, &fe),
                            fe.reason << ": " << fe.message);

            const Json* hdr = expected.find("header");
            REQUIRE(hdr != nullptr);
            CHECK(f.type == json_u64(*hdr, "type"));
            CHECK(f.major == json_u64(*hdr, "major"));
            CHECK(f.minor == json_u64(*hdr, "minor"));
            CHECK(f.flags == json_u64(*hdr, "flags"));
            CHECK(bytes.size() == json_u64(*hdr, "frame_len"));
            REQUIRE(expected.find("meta") != nullptr);
            CHECK(*expected.find("meta") == f.meta);

            const Json* secs = expected.find("sections");
            REQUIRE(secs != nullptr);
            REQUIRE(f.sections.size() == secs->size());
            for (size_t i = 0; i < f.sections.size(); ++i) {
                const wire::Section& s = f.sections[i];
                const Json& d = secs->at(i);
                CHECK(s.name == d.find("name")->as_string());
                CHECK(s.dtype == static_cast<int64_t>(json_u64(d, "dtype")));
                CHECK(s.offset == json_u64(d, "offset"));
                CHECK(s.size == json_u64(d, "length"));
                CHECK(s.offset % 8 == 0);
                const Json& shape = *d.find("shape");
                REQUIRE(s.shape.size() == shape.size());
                for (size_t k = 0; k < shape.size(); ++k) {
                    int64_t dim = 0;
                    REQUIRE(shape.at(k).get_i64(&dim));
                    CHECK(s.shape[k] == dim);
                }
                const Json& vals = *d.find("values");
                REQUIRE(static_cast<int64_t>(vals.size()) == s.count());
                for (size_t k = 0; k < vals.size(); ++k) {
                    if (s.dtype == CALIPER_NET_DTYPE_F32) {
                        CHECK(read_elem<float>(s, k) == static_cast<float>(vals.at(k).as_double()));
                    } else if (s.dtype == CALIPER_NET_DTYPE_U8) {
                        CHECK(read_elem<uint8_t>(s, k) == static_cast<uint8_t>(vals.at(k).as_double()));
                    } else if (s.dtype == CALIPER_NET_DTYPE_I32) {
                        CHECK(read_elem<int32_t>(s, k) == static_cast<int32_t>(vals.at(k).as_double()));
                    } else if (s.dtype == CALIPER_NET_DTYPE_U16) {
                        CHECK(read_elem<uint16_t>(s, k) == static_cast<uint16_t>(vals.at(k).as_double()));
                    } else if (s.dtype == CALIPER_NET_DTYPE_I64) {
                        int64_t want = 0;
                        REQUIRE(vals.at(k).get_i64(&want));
                        CHECK(read_elem<int64_t>(s, k) == want);
                    }
                }
            }

            wire::Message msg;
            const wire::DecodeResult res = wire::decode(bytes.data(), bytes.size(), &msg);
            INFO("decode error: " << res.message);
            REQUIRE(res.ok());
            CHECK(wire::message_type(msg) == f.type);
            if (std::string(wire::type_name(f.type)) != "?") {
                CHECK(std::string(wire::type_name(f.type)) == expected.find("type_name")->as_string());
            }

            std::vector<uint8_t> reenc;
            std::string ferr;
            REQUIRE_MESSAGE(wire::encode(msg, &reenc, &ferr, f.minor), ferr);
            if (stem == "ping_future" || stem == "scene_update_points_future") {
                wire::Message msg2;
                const wire::DecodeResult res2 = wire::decode(reenc.data(), reenc.size(), &msg2);
                REQUIRE(res2.ok());
                CHECK(res2.type == res.type);
            } else {
                CHECK(reenc == bytes);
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
    std::shared_ptr<const caliper_net::Bytes> views_raw;
    REQUIRE(viewer.wait_for<wire::Views>(&views, nullptr, 5000, &views_raw));
    CHECK(views.list.size() == 3);  // grid, loss, world
    check_emitted_against_golden(views_raw, "views.json", {"views"}, {});

    wire::Controls controls;
    std::shared_ptr<const caliper_net::Bytes> controls_raw;
    REQUIRE(viewer.wait_for<wire::Controls>(&controls, nullptr, 5000, &controls_raw));
    CHECK(controls.params.size() == 1);
    CHECK(controls.actions.size() == 1);
    check_emitted_against_golden(controls_raw, fs::path("v3_1") / "controls.json", {"run", "params", "actions"}, {});

    wire::Selection sel;
    std::shared_ptr<const caliper_net::Bytes> sel_raw;
    REQUIRE(viewer.wait_for<wire::Selection>(&sel, nullptr, 5000, &sel_raw));
    CHECK(sel.space == "samples");
    CHECK(caliper_test::json_i64_vec(sel.items) == std::vector<int64_t>{1, 3, 5});
    check_emitted_against_golden(sel_raw, fs::path("v3_1") / "selection.json", {"space", "items"}, {});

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
    check_emitted_against_golden(snap_raw, fs::path("v3_2") / "snapshot_stamped.json",
                                 {"sub", "view", "seq", "stamp_ns", "kind", "colormap", "flags", "vmin", "vmax",
                                  "stats", "sections"},
                                 {"data", "stamp"});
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
    check_emitted_against_golden(ser_raw, fs::path("v3_2") / "series_stamps.json",
                                 {"sub", "view", "start", "total", "stamp_ns", "sections"},
                                 {"values", "stamps"});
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
    std::shared_ptr<const caliper_net::Bytes> sc_reset_raw;
    REQUIRE(viewer.wait_for<wire::SceneClear>(
        &sc_reset, [](const wire::SceneClear& c) { return c.reset; }, 5000, &sc_reset_raw));
    check_emitted_against_golden(sc_reset_raw, fs::path("v3_2") / "scene_clear_reset.json",
                                 {"sub", "view", "seq", "stamp_ns", "path", "reset", "state"}, {});

    wire::SceneClasses sc_cls;
    std::shared_ptr<const caliper_net::Bytes> sc_cls_raw;
    REQUIRE(viewer.wait_for<wire::SceneClasses>(&sc_cls, nullptr, 5000, &sc_cls_raw));
    check_emitted_against_golden(sc_cls_raw, fs::path("v3_2") / "scene_classes.json",
                                 {"sub", "view", "seq", "stamp_ns", "classes"}, {});

    wire::SceneTransforms sc_tr;
    std::shared_ptr<const caliper_net::Bytes> sc_tr_raw;
    REQUIRE(viewer.wait_for<wire::SceneTransforms>(&sc_tr, nullptr, 5000, &sc_tr_raw));
    CHECK(sc_tr.paths == std::vector<std::string>{"boxes"});
    check_emitted_against_golden(sc_tr_raw, fs::path("v3_2") / "scene_transforms_static.json",
                                 {"sub", "view", "seq", "stamp_ns", "paths", "sections"}, {"matrices"});

    wire::Resource res_boxes;
    std::shared_ptr<const caliper_net::Bytes> res_raw;
    REQUIRE(viewer.wait_for<wire::Resource>(&res_boxes, [](const wire::Resource& r) { return r.resource == "boxes"; },
                                            5000, &res_raw));
    check_emitted_against_golden(res_raw, fs::path("v3_2") / "resource_scene_boxes_bundle_boxes.json",
                                 {"program", "resource", "step", "count", "stride", "sections"}, {"resource"});
    CHECK(res_boxes.count == 2);
    CHECK(res_boxes.stride == 64);
    CHECK(wire::scene_program_id(res_boxes.program));

    wire::SceneUpdate sc_upd;
    std::shared_ptr<const caliper_net::Bytes> sc_upd_raw;
    REQUIRE(viewer.wait_for<wire::SceneUpdate>(
        &sc_upd, [](const wire::SceneUpdate& u) { return u.part == "boxes"; }, 5000, &sc_upd_raw));
    check_emitted_against_golden(sc_upd_raw, fs::path("v3_2") / "scene_update_boxes_bundle.json",
                                 {"sub", "view", "seq", "stamp_ns", "path", "part", "program", "piece", "resources",
                                  "arrays"},
                                 {});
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
    std::shared_ptr<const caliper_net::Bytes> ctl_rep_raw;
    REQUIRE(viewer.wait_for<wire::ControlReply>(
        &ctl_rep, [](const wire::ControlReply& r) { return r.request_id == 20; }, 5000, &ctl_rep_raw));
    check_emitted_against_golden(ctl_rep_raw, fs::path("v3_1") / "control_reply_set.json",
                                 {"request_id", "op", "status", "name", "value"}, {});
    CHECK(ctl_rep.status == CALIPER_NET_STATUS_OK);
    CHECK(p_lr.value() == doctest::Approx(0.05));

    viewer.close();
    sess.close();
}
#endif
