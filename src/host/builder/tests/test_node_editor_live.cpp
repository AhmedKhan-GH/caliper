// test_node_editor_live.cpp: Step 3 tests for the M19 Node Editor live
// instrument overlay, inline live state/control controls (without dirtying the
// document or pushing Undo), GPU program/operator status badges, and live
// session rewiring on an open copy of class_separation.blueprint.toml.
#include "builder/builder_pane.h"
#include "builder/node_editor_draw.h"
#include "builder/node_editor_live.h"
#include "builder/node_editor_model.h"

#include "blueprint_runtime/blueprint_runtime.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/blueprint/validate.h>
#include <caliper_builder/catalog/catalog.h>
#include <caliper_builder/loaders/tensor.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/program_host.h>
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/session/run_control.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/values.h>

#include <doctest/doctest.h>
#include <imgui.h>
#include <imgui_internal.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

using namespace caliper_host;
namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {

std::string read_text(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot read " << p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

cb::TensorData make_f32_tensor(const std::vector<std::int64_t>& shape, const std::vector<float>& vals) {
    std::vector<std::uint8_t> bytes(vals.size() * sizeof(float));
    if (!vals.empty()) std::memcpy(bytes.data(), vals.data(), bytes.size());
    auto res = cb::TensorData::from_bytes(cb::DType::f32, shape, std::move(bytes));
    REQUIRE_MESSAGE(!res.error, res.error.message);
    return std::move(res.tensor);
}

cb::TensorData make_scalar_f32(float v) { return make_f32_tensor({}, {v}); }

class FakeLiveCatalogProvider final : public cb::CatalogProvider {
public:
    void set_entry(cb::CatalogEntry e) {
        std::lock_guard<std::mutex> lock(mu_);
        entries_[e.id] = std::move(e);
        ++rev_;
    }

    cb::CatalogListResult list(const cb::CatalogFilter& filter) override {
        std::lock_guard<std::mutex> lock(mu_);
        cb::CatalogListResult out;
        for (const auto& [id, e] : entries_) {
            if (filter.kind && e.kind != *filter.kind) continue;
            if (!filter.prefix.empty() && e.name.rfind(filter.prefix, 0) != 0) continue;
            out.entries.push_back(e);
            if (out.entries.size() >= filter.limit) {
                out.truncated = true;
                break;
            }
        }
        return out;
    }

    cb::CatalogDescribeResult describe(const std::string& id) override {
        std::lock_guard<std::mutex> lock(mu_);
        ++describe_calls_[id];
        ++total_describe_calls_;
        cb::CatalogDescribeResult out;
        const auto it = entries_.find(id);
        if (it != entries_.end()) out.entry = it->second;
        return out;
    }

    cb::CatalogSampleResult sample(const std::string& id, const cb::CatalogSampleRequest&) override {
        cb::CatalogSampleResult out;
        out.error = cb::Error("catalog.not_found", "No sample for " + id, "");
        return out;
    }

    std::uint64_t revision() const override {
        std::lock_guard<std::mutex> lock(mu_);
        return rev_;
    }

    void bump_revision() {
        std::lock_guard<std::mutex> lock(mu_);
        ++rev_;
    }

    int describe_count(const std::string& id) const {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = describe_calls_.find(id);
        return it == describe_calls_.end() ? 0 : it->second;
    }

    int total_describe_calls() const {
        std::lock_guard<std::mutex> lock(mu_);
        return total_describe_calls_;
    }

    void reset_describe_counts() {
        std::lock_guard<std::mutex> lock(mu_);
        describe_calls_.clear();
        total_describe_calls_ = 0;
    }

private:
    mutable std::mutex mu_;
    std::map<std::string, cb::CatalogEntry> entries_;
    std::map<std::string, int> describe_calls_;
    int total_describe_calls_ = 0;
    std::uint64_t rev_ = 1;
};

class FakeLiveDataSource final : public cb::CatalogDataSource {
public:
    void publish(const std::string& catalog_id, cb::TensorData tensor) {
        std::lock_guard<std::mutex> lock(mu_);
        ++gen_[catalog_id];
        tensors_[catalog_id] = std::move(tensor);
    }

    std::uint64_t generation(const std::string& id) override {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = gen_.find(id);
        return it == gen_.end() ? 0 : it->second;
    }

    cb::ServedData read(const std::string& id, const cb::ServedRequest&) override {
        std::lock_guard<std::mutex> lock(mu_);
        cb::ServedData out;
        const auto it = tensors_.find(id);
        if (it == tensors_.end()) {
            out.error = cb::Error("resolve.unavailable", "No live data for " + id, "");
            return out;
        }
        out.generation = gen_[id];
        out.tabular = false;
        out.tensor = it->second;
        return out;
    }

private:
    mutable std::mutex mu_;
    std::map<std::string, std::uint64_t> gen_;
    std::map<std::string, cb::TensorData> tensors_;
};

class FakeProgramHost final : public cb::ProgramHost {
public:
    void reconcile(const blueprint::Blueprint& bp) override {
        std::lock_guard<std::mutex> lock(mu_);
        ++reconcile_calls;
        last_blueprint = bp;
    }

    std::vector<cb::ProgramStatus> status() const override {
        std::lock_guard<std::mutex> lock(mu_);
        return statuses;
    }

    void set_statuses(std::vector<cb::ProgramStatus> s) {
        std::lock_guard<std::mutex> lock(mu_);
        statuses = std::move(s);
    }

    int reconcile_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return reconcile_calls;
    }

    mutable std::mutex mu_;
    std::vector<cb::ProgramStatus> statuses;
    int reconcile_calls = 0;
    blueprint::Blueprint last_blueprint;
};

class FakeDrawStatusHost final : public cb::DrawStatusHost {
public:
    std::vector<cb::ProgramStatus> status() const override {
        std::lock_guard<std::mutex> lock(mu_);
        return statuses;
    }

    void set_statuses(std::vector<cb::ProgramStatus> s) {
        std::lock_guard<std::mutex> lock(mu_);
        statuses = std::move(s);
    }

    mutable std::mutex mu_;
    std::vector<cb::ProgramStatus> statuses;
};

class FakeRunControl final : public cb::RunControl {
public:
    cb::RunState state() override { return current; }
    cb::Error set_param(const std::string&, const json&) override { return {}; }
    cb::Error run_action(const std::string& name) override {
        last_action = name;
        return {};
    }
    cb::Error pause(cb::RunPauseOp op, std::int64_t) override {
        if (op == cb::RunPauseOp::pause) current.state = "paused";
        else if (op == cb::RunPauseOp::resume) current.state = "running";
        ++pause_calls;
        return {};
    }

    cb::RunState current;
    std::string last_action;
    int pause_calls = 0;
};

struct SessionHostsGuard {
    cb::Session& session;
    bool clear_program = false;
    bool clear_draw = false;
    bool clear_run = false;

    void attach_program(cb::ProgramHost* host) {
        session.set_program_host(host);
        clear_program = host != nullptr;
    }
    void attach_draw(cb::DrawStatusHost* host) {
        session.set_draw_host(host);
        clear_draw = host != nullptr;
    }
    void attach_run(cb::RunControl* ctl) {
        session.set_run_control(ctl);
        clear_run = ctl != nullptr;
    }

    ~SessionHostsGuard() {
        if (clear_run) session.set_run_control(nullptr);
        if (clear_draw) session.set_draw_host(nullptr);
        if (clear_program) session.set_program_host(nullptr);
    }
};

struct LiveHeadlessImGui {
    ImGuiContext* ctx = nullptr;
    ImGuiContext* prev = nullptr;
    BlueprintLook look;
    BlueprintTextures textures;
    std::unique_ptr<BlueprintRuntime> runtime;
    std::vector<std::string> imgui_errors;

    LiveHeadlessImGui(float w = 1440.0f, float h = 900.0f) {
        prev = ImGui::GetCurrentContext();
        ctx = ImGui::CreateContext();
        ImGui::SetCurrentContext(ctx);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = ImVec2(w, h);
        io.DeltaTime = 1.0f / 60.0f;
        io.ConfigErrorRecovery = true;
        io.ConfigErrorRecoveryEnableAssert = false;
        io.ConfigErrorRecoveryEnableDebugLog = false;
        ctx->ErrorCallback = [](ImGuiContext*, void* user, const char* msg) {
            auto* errs = static_cast<std::vector<std::string>*>(user);
            if (errs && msg) errs->emplace_back(msg);
        };
        ctx->ErrorCallbackUserData = &imgui_errors;

        io.Fonts->AddFontDefault();
        unsigned char* pixels = nullptr;
        int fw = 0, fh = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &fw, &fh);
        look.ui = io.Fonts->Fonts[0];
        look.mono = io.Fonts->Fonts[0];
        runtime = std::make_unique<BlueprintRuntime>(textures);
    }

    ~LiveHeadlessImGui() {
        runtime.reset();
        ImGui::DestroyContext(ctx);
        ImGui::SetCurrentContext(prev);
    }

    void draw_frame(BuilderPane& pane, bool run_keys = false) {
        ImGuiIO& io = ImGui::GetIO();
        ImGui::NewFrame();
        if (run_keys) pane.keys(false);
        const ImRect area(ImVec2(0.0f, 0.0f), io.DisplaySize);
        ImGui::SetNextWindowPos(area.Min);
        ImGui::SetNextWindowSize(area.GetSize());
        ImGui::Begin("##headless_live_node_editor", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoScrollWithMouse);
        pane.draw(area, *runtime, look);
        ImGui::End();
        ImGui::Render();
    }

    void click_rect(BuilderPane& pane, const BlueprintRect& r) {
        const float cx = r.x + r.w * 0.5f;
        const float cy = r.y + r.h * 0.5f;
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(cx, cy);
        draw_frame(pane);
        io.AddMouseButtonEvent(0, true);
        draw_frame(pane);
        io.AddMouseButtonEvent(0, false);
        draw_frame(pane);
    }

    void hover_rect(BuilderPane& pane, const BlueprintRect& r) {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(r.x + r.w * 0.5f, r.y + r.h * 0.5f);
        draw_frame(pane);
    }
};

fs::path fresh_ws(const std::string& name) {
    const fs::path dir = fs::path(CALIPER_NODE_EDITOR_TEST_TMP) / ("live_" + name);
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return dir;
}

cb::CatalogEntry make_live_entry(const std::string& name, cb::CatalogDtype dtype, std::vector<std::int64_t> shape,
                                 double rate_hz, std::uint64_t bytes, std::vector<std::string> warnings = {}) {
    cb::CatalogEntry e;
    e.id = "live:" + name;
    e.kind = cb::CatalogKind::live;
    e.name = name;
    e.title = name;
    e.origin.session = "mnist-live";
    e.origin.view = name;
    e.dtype = dtype;
    e.shape = std::move(shape);
    e.rate_hz = rate_hz;
    e.bytes = bytes;
    e.warnings = std::move(warnings);
    return e;
}

cb::CommandResult invoke_ok(cb::Session& session, const std::string& name, json args = json::object(),
                            cb::CommandOrigin origin = cb::CommandOrigin::ui) {
    cb::CommandInvocation inv;
    inv.name = name;
    inv.args = std::move(args);
    inv.origin = origin;
    cb::CommandResult r = session.invoke(std::move(inv));
    INFO("command: " << name << " error: " << r.error.code << " " << r.error.message);
    REQUIRE(r.ok);
    return r;
}

}  // namespace

TEST_CASE("node_editor_live: SessionBuilderPort live_snapshot covers catalog, cursor, values, and program hosts") {
    const fs::path ws = fresh_ws("snapshot");
    FakeProgramHost prog_host;
    FakeDrawStatusHost draw_host;
    FakeRunControl run_ctl;
    run_ctl.current.attached = true;
    run_ctl.current.state = "running";

    cb::SessionOptions opts;
    opts.review = cb::ReviewSettings{false, false, false, false, false};
    auto opened = cb::Session::open(ws.string(), opts);
    REQUIRE(!opened.error);
    auto& session = *opened.session;
    SessionHostsGuard host_guard{session};
    host_guard.attach_program(&prog_host);
    host_guard.attach_draw(&draw_host);
    host_guard.attach_run(&run_ctl);

    auto cat = std::make_shared<FakeLiveCatalogProvider>();
    cat->set_entry(make_live_entry("probe.logits", cb::CatalogDtype::f32, {512, 10}, 24.0, 512 * 10 * 4));
    cat->set_entry(make_live_entry("grad.norm", cb::CatalogDtype::f32, {16, 16}, 12.5, 1024,
                                   {"Stream dropped 2 frames due to slow consumer"}));
    cat->set_entry(make_live_entry("loss", cb::CatalogDtype::f32, {}, 40.0, 4));
    REQUIRE(!session.catalog().add_provider("fake_live", cat, 10));

    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Live Snapshot Test"

[[source]]
id = "logits"
catalog = "live:probe.logits"
history = 32

[[source]]
id = "grad_surf"
catalog = "live:grad.norm"
history = 16
  [[source.transform]]
  op = "surface"

[[source]]
id = "loss_src"
catalog = "live:loss"
history = 32

[[source]]
id = "loss_win"
from = "loss_src"
  [[source.transform]]
  op = "window"

[[state]]
id = "selected_digit"
type = "integer"
default = 7
min = 0.0
max = 511.0

[[state]]
id = "alpha"
type = "number"
default = 0.5
min = 0.0
max = 1.0

[[state]]
id = "auto_rotate"
type = "boolean"
default = false

[[state]]
id = "mode"
type = "text"
default = "probs"
choices = ["probs", "logits"]

[[state]]
id = "band"
type = "range"
default = [1.0, 5.0]
min = 0.0
max = 10.0

[[state]]
id = "tags"
type = "list"
default = ["a", "b"]

[[control]]
id = "alpha_slider"
kind = "slider"
bind = "state:alpha"
options = { min = 0.0, max = 1.0, step = 0.1 }

[[control]]
id = "gain_slider"
kind = "slider"
bind = "value"
options = { min = 0.0, max = 10.0, step = 0.5, value = 2.0 }

[[control]]
id = "pause_btn"
kind = "button"
bind = "run:pause"

[[control]]
id = "transport"
kind = "transport"
bind = "cursor"

[[program]]
id = "wgsl_ok"
inputs = [{ var = "x", source = "live:probe.logits" }]
output = { kind = "pixels", width = 16, height = 16 }
wgsl = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@compute @workgroup_size(1) fn run() { pixels[0] = u32(x[0]); }
"""

[[program]]
id = "wgsl_warn"
inputs = [{ var = "x", source = "live:probe.logits" }]
output = { kind = "pixels", width = 16, height = 16 }
wgsl = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@compute @workgroup_size(1) fn run() { pixels[0] = u32(x[0]); }
"""

[[program]]
id = "wgsl_err"
inputs = [{ var = "x", source = "live:probe.logits" }]
output = { kind = "pixels", width = 16, height = 16 }
wgsl = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@compute @workgroup_size(1) fn run() { pixels[0] = u32(x[0]); }
"""

[[panel]]
id = "loss_chart"
primitive = "series"
bind = { y = "loss_win" }

[layout]
panel = "loss_chart"
)toml";

    invoke_ok(session, "blueprint.new", {{"title", "Live Snapshot Test"}});
    invoke_ok(session, "blueprint.set_text", {{"text", toml}});
    session.reconcile_hosts();

    // Populate StepHistory with 6 advancing steps (0..5)
    std::vector<float> logits_vals(512 * 10, 0.25f);
    for (int step = 0; step <= 5; ++step) {
        logits_vals[0] = static_cast<float>(step);
        session.history().append("live:probe.logits", step, make_f32_tensor({512, 10}, logits_vals));
        session.history().append_series("live:loss", step, 2.0 - 0.1 * step);
    }

    // Populate ProgramHost & DrawStatusHost statuses (running, over_budget warning, compile error, operator)
    cb::ProgramStatus st_ok;
    st_ok.id = "wgsl_ok";
    st_ok.kind = "pixels";
    st_ok.host = "script";
    st_ok.state = "running";
    st_ok.last_pass_ms = 1.35;
    st_ok.passes_per_s = 24.0;
    st_ok.runs = 42;

    cb::ProgramStatus st_warn;
    st_warn.id = "wgsl_warn";
    st_warn.kind = "pixels";
    st_warn.host = "script";
    st_warn.state = "running";
    st_warn.last_pass_ms = 19.4;
    st_warn.warning = cb::ProgramError{"program.over_budget", "Pass exceeded frame budget", 0, 0};

    cb::ProgramStatus st_err;
    st_err.id = "wgsl_err";
    st_err.kind = "pixels";
    st_err.host = "script";
    st_err.state = "failed";
    st_err.error = cb::ProgramError{"program.compile_failed", "unresolved identifier 'bad_var'", 3, 12};

    cb::ProgramStatus st_op;
    st_op.id = "operator.grad_surf.0";
    st_op.kind = "operator";
    st_op.host = "script";
    st_op.state = "running";
    st_op.last_pass_ms = 0.45;

    prog_host.set_statuses({st_ok, st_warn, st_err, st_op});

    // Also attach a draw host entry to test draw merging on wgsl_ok
    cb::ProgramStatus d_ok;
    d_ok.id = "wgsl_ok";
    d_ok.kind = "piece";
    d_ok.host = "viewer";
    d_ok.state = "running";
    cb::DrawStatus ds;
    ds.state = "running";
    ds.frame_ms = 0.85;
    d_ok.draw = ds;
    draw_host.set_statuses({d_ok});

    SessionBuilderPort port(session);
    const NodeEditorLiveSnapshot snap = port.live_snapshot();
    CHECK(snap.attached);
    CHECK(snap.run_attached);
    CHECK(snap.run_state == "running");
    CHECK(snap.has_live_activity());

    // 1. Live catalog metadata
    REQUIRE(snap.catalog.count("live:probe.logits") == 1);
    const auto& ci = snap.catalog.at("live:probe.logits");
    CHECK(ci.present);
    CHECK(ci.active);
    CHECK(ci.dtype == "f32");
    CHECK(ci.shape == std::vector<std::int64_t>({512, 10}));
    REQUIRE(ci.rate_hz.has_value());
    CHECK(*ci.rate_hz == doctest::Approx(24.0));
    REQUIRE(ci.bytes.has_value());
    CHECK(*ci.bytes == 512u * 10u * 4u);
    CHECK(format_live_catalog_badge(ci) == "f32 [512, 10] \xC2\xB7 24 Hz");

    REQUIRE(snap.catalog.count("live:grad.norm") == 1);
    CHECK(snap.catalog.at("live:grad.norm").warnings.size() == 1);
    CHECK(format_live_catalog_tooltip(snap.catalog.at("live:grad.norm")).find("dropped 2 frames") != std::string::npos);

    // 2. Live Step Cursor (LIVE vs HELD)
    CHECK(snap.cursor.has_steps);
    CHECK(snap.cursor.live);
    CHECK(snap.cursor.step == 5);
    CHECK(snap.cursor.latest == 5);
    CHECK(format_live_cursor_badge(snap.cursor, snap.active_stream_count()) == "LIVE \xC2\xB7 step 5");
    REQUIRE(snap.source_history.count("logits") == 1);
    CHECK(snap.source_history.at("logits").steps == 6);

    invoke_ok(session, "cursor.set", {{"step", 2}});
    const NodeEditorLiveSnapshot held_snap = port.live_snapshot();
    CHECK(held_snap.cursor.has_steps);
    CHECK_FALSE(held_snap.cursor.live);
    CHECK(held_snap.cursor.step == 2);
    CHECK(held_snap.cursor.latest == 5);
    CHECK(format_live_cursor_badge(held_snap.cursor, held_snap.active_stream_count()) == "HELD \xC2\xB7 step 2 / 5");

    // 3. Live runtime state & control values across all 6 state kinds
    CHECK(snap.state_values.at("selected_digit") == 7);
    CHECK(snap.state_values.at("alpha") == doctest::Approx(0.5));
    CHECK(snap.state_values.at("auto_rotate") == false);
    CHECK(snap.state_values.at("mode") == "probs");
    CHECK(snap.state_values.at("band") == json::array({1.0, 5.0}));
    CHECK(snap.state_values.at("tags") == json::array({"a", "b"}));
    CHECK(snap.control_values.at("alpha_slider") == doctest::Approx(0.5));
    CHECK(snap.control_values.at("gain_slider") == doctest::Approx(2.0));

    // 4. Live GPU program, draw, and operator statuses
    REQUIRE(snap.programs.count("wgsl_ok") == 1);
    CHECK(snap.programs.at("wgsl_ok").is_running());
    CHECK_FALSE(snap.programs.at("wgsl_ok").has_warning());
    CHECK_FALSE(snap.programs.at("wgsl_ok").has_error());
    CHECK(format_live_program_badge(snap.programs.at("wgsl_ok")).find("running") != std::string::npos);

    REQUIRE(snap.programs.count("wgsl_warn") == 1);
    CHECK(snap.programs.at("wgsl_warn").has_warning());
    CHECK(format_live_program_badge(snap.programs.at("wgsl_warn")).find("WARN") != std::string::npos);
    CHECK(format_live_program_tooltip(snap.programs.at("wgsl_warn")).find("program.over_budget") != std::string::npos);

    REQUIRE(snap.programs.count("wgsl_err") == 1);
    CHECK(snap.programs.at("wgsl_err").has_error());
    CHECK(format_live_program_badge(snap.programs.at("wgsl_err")).find("ERR") != std::string::npos);
    const std::string err_tip = format_live_program_tooltip(snap.programs.at("wgsl_err"));
    CHECK(err_tip.find("program.compile_failed") != std::string::npos);
    CHECK(err_tip.find("line 3:12") != std::string::npos);

    REQUIRE(snap.programs.count("operator.grad_surf.0") == 1);
    CHECK(snap.programs.at("operator.grad_surf.0").is_running());
}

TEST_CASE("node_editor_live: headless ImGui overlay renders with 0 ImGui errors and inline live controls skip dirty/undo") {
    const fs::path ws = fresh_ws("headless_overlay");
    FakeProgramHost prog_host;
    FakeRunControl run_ctl;
    run_ctl.current.attached = true;
    run_ctl.current.control = true;
    run_ctl.current.state = "running";
    run_ctl.current.step = 3;

    cb::SessionOptions opts;
    opts.review = cb::ReviewSettings{false, false, false, false, false};
    auto opened = cb::Session::open(ws.string(), opts);
    REQUIRE(!opened.error);
    auto& session = *opened.session;
    SessionHostsGuard host_guard{session};
    host_guard.attach_program(&prog_host);
    host_guard.attach_run(&run_ctl);

    auto cat = std::make_shared<FakeLiveCatalogProvider>();
    cat->set_entry(make_live_entry("probe.logits", cb::CatalogDtype::f32, {512, 10}, 24.0, 20480));
    cat->set_entry(make_live_entry("grad.norm", cb::CatalogDtype::f32, {8, 8}, 15.0, 256,
                                   {"Non-finite values detected"}));
    cat->set_entry(make_live_entry("loss", cb::CatalogDtype::f32, {}, 30.0, 4));
    REQUIRE(!session.catalog().add_provider("fake_live", cat, 10));

    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Inline Live Controls"

[[source]]
id = "logits"
catalog = "live:probe.logits"
history = 16

[[source]]
id = "grad_surf"
catalog = "live:grad.norm"
history = 8
  [[source.transform]]
  op = "surface"

[[source]]
id = "loss"
catalog = "live:loss"
history = 16

[[source]]
id = "loss_win"
from = "loss"
  [[source.transform]]
  op = "window"

[[state]]
id = "selected_digit"
type = "integer"
default = 10
min = 9.0
max = 11.0

[[state]]
id = "scale"
type = "number"
default = 0.5
min = 0.0
max = 1.0

[[state]]
id = "show_trail"
title = "Trail"
type = "boolean"
default = false

[[state]]
id = "projection_space"
type = "text"
default = "probs"
choices = ["probs", "logits"]

[[state]]
id = "band"
type = "range"
default = [0.0, 4.0]
min = 0.0
max = 10.0

[[control]]
id = "gain"
kind = "slider"
bind = "value"
options = { min = 0.0, max = 5.0, step = 0.5, value = 1.0 }

[[control]]
id = "pause_btn"
kind = "button"
bind = "run:pause"

[[control]]
id = "transport"
kind = "transport"
bind = "cursor"

[[program]]
id = "wgsl_live"
inputs = [{ var = "x", source = "live:probe.logits" }]
output = { kind = "pixels", width = 16, height = 16 }
wgsl = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@compute @workgroup_size(1) fn run() { pixels[0] = u32(x[0]); }
"""

[[panel]]
id = "loss_panel"
primitive = "series"
bind = { y = "loss_win" }

[layout]
panel = "loss_panel"
)toml";

    invoke_ok(session, "blueprint.new", {{"title", "Inline Live Controls"}});
    invoke_ok(session, "blueprint.set_text", {{"text", toml}});
    invoke_ok(session, "instrument.save", {{"id", "inline_live_controls"}, {"overwrite", true}});
    // Re-open saved copy and clear setup history so Document::dirty() is false and Undo stack is empty!
    invoke_ok(session, "instrument.open", {{"id", "inline_live_controls"}});
    session.registry().restore_history({}, {});
    session.reconcile_hosts();

    // Publish live steps & program status
    for (int step = 0; step <= 3; ++step) {
        session.history().append_series("live:loss", step, 1.5 - 0.2 * step);
    }
    cb::ProgramStatus ps;
    ps.id = "wgsl_live";
    ps.kind = "pixels";
    ps.host = "script";
    ps.state = "running";
    ps.last_pass_ms = 1.2;
    cb::ProgramStatus op_ps;
    op_ps.id = "operator.grad_surf.0";
    op_ps.kind = "operator";
    op_ps.host = "script";
    op_ps.state = "running";
    op_ps.warning = cb::ProgramError{"program.over_budget", "Slow surface operator", 0, 0};
    prog_host.set_statuses({ps, op_ps});

    REQUIRE(session.open_blueprint().has_value());
    REQUIRE_FALSE(session.open_blueprint()->dirty);
    REQUIRE_FALSE(session.registry().history_state(1).can_undo);

    BuilderPane::Options po;
    po.node_editor = true;
    BuilderPane pane(std::make_unique<SessionBuilderPort>(session), po);
    pane.set_build_mode(true);
    pane.set_graph_mode(true);

    LiveHeadlessImGui ui(1600.0f, 1600.0f);
    ui.draw_frame(pane);
    ui.draw_frame(pane);

    // Check live overlay item rects are registered!
    BlueprintRect r;
    CHECK(pane.item_rect("graph:live:status", &r));
    CHECK(pane.item_rect("graph:live:catalog:live:probe.logits:badge", &r));
    CHECK(pane.item_rect("graph:live:catalog:live:grad.norm:warning", &r));
    CHECK(pane.item_rect("graph:live:source:logits:badge", &r));
    CHECK(pane.item_rect("graph:live:source:grad_surf:warning", &r));
    CHECK(pane.item_rect("graph:live:source:grad_surf:operator", &r));
    CHECK(pane.item_rect("graph:live:program:wgsl_live:status", &r));
    CHECK(pane.item_rect("graph:live:state:cursor:status", &r));
    CHECK(pane.item_rect("graph:live:state:band:value", &r));
    CHECK(pane.item_rect("graph:live:control:transport:status", &r));

    // Hover warning & program badges to verify tooltips render without ImGui errors.
    REQUIRE(pane.item_rect("graph:live:catalog:live:grad.norm:warning", &r));
    ui.hover_rect(pane, r);
    REQUIRE(pane.item_rect("graph:live:program:wgsl_live:status", &r));
    ui.hover_rect(pane, r);
    REQUIRE(pane.item_rect("graph:live:source:grad_surf:operator", &r));
    ui.hover_rect(pane, r);

    auto read_state = [&](const std::string& id) {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = id;
        return session.values().value(ref);
    };

    // 1. Boolean toggle click -> updates ValueStore immediately, dirty==false, can_undo==false!
    REQUIRE(pane.item_rect("graph:live:state:show_trail:toggle", &r));
    CHECK(read_state("show_trail") == false);
    ui.click_rect(pane, r);
    CHECK(read_state("show_trail") == true);
    CHECK_FALSE(session.open_blueprint()->dirty);
    CHECK_FALSE(pane.can_undo());

    // 2. Integer +/- clicks respecting min (9) and max (11)!
    REQUIRE(pane.item_rect("graph:live:state:selected_digit:inc", &r));
    ui.click_rect(pane, r);
    CHECK(read_state("selected_digit") == 11);
    // At max (11), clicking inc again stays clamped at 11.
    REQUIRE(pane.item_rect("graph:live:state:selected_digit:inc", &r));
    ui.click_rect(pane, r);
    CHECK(read_state("selected_digit") == 11);
    REQUIRE(pane.item_rect("graph:live:state:selected_digit:dec", &r));
    ui.click_rect(pane, r);
    CHECK(read_state("selected_digit") == 10);
    CHECK_FALSE(session.open_blueprint()->dirty);
    CHECK_FALSE(pane.can_undo());

    // 3. Number + click updates floating state value cleanly!
    REQUIRE(pane.item_rect("graph:live:state:scale:inc", &r));
    ui.click_rect(pane, r);
    CHECK(read_state("scale").get<double>() == doctest::Approx(0.6));
    CHECK_FALSE(session.open_blueprint()->dirty);
    CHECK_FALSE(pane.can_undo());

    // 4. Text choices cycle click ("probs" -> "logits" -> "probs")!
    REQUIRE(pane.item_rect("graph:live:state:projection_space:cycle", &r));
    ui.click_rect(pane, r);
    CHECK(read_state("projection_space") == "logits");
    REQUIRE(pane.item_rect("graph:live:state:projection_space:cycle", &r));
    ui.click_rect(pane, r);
    CHECK(read_state("projection_space") == "probs");
    CHECK_FALSE(session.open_blueprint()->dirty);
    CHECK_FALSE(pane.can_undo());

    // 5. Slider control + click invokes control.set without dirtying document or Undo!
    REQUIRE(pane.item_rect("graph:live:control:gain:inc", &r));
    ui.click_rect(pane, r);
    CHECK(session.values().control_value("gain").get<double>() == doctest::Approx(1.5));
    CHECK_FALSE(session.open_blueprint()->dirty);
    CHECK_FALSE(pane.can_undo());

    // 6. Button control click triggers run.pause cleanly without dirtying document or Undo!
    REQUIRE(pane.item_rect("graph:live:control:pause_btn:trigger", &r));
    ui.click_rect(pane, r);
    CHECK(run_ctl.pause_calls == 1);
    CHECK(run_ctl.current.state == "paused");
    CHECK_FALSE(session.open_blueprint()->dirty);
    CHECK_FALSE(pane.can_undo());

    // Zero Dear ImGui 1.92 cursor / layout errors across all frames and interactions!
    INFO("ImGui errors count: " << ui.imgui_errors.size());
    for (const auto& e : ui.imgui_errors) INFO("imgui-error: " << e);
    CHECK(ui.imgui_errors.empty());
}

TEST_CASE("node_editor_live: live rewiring on class_separation copy updates panel.data, saves losslessly, and undoes") {
    const fs::path ws = fresh_ws("mnist_rewire");
    const fs::path mnist_dir = fs::path(CALIPER_MNIST_DIR);
    fs::create_directories(ws / "instruments");
    fs::copy(mnist_dir / "instruments" / "class_separation", ws / "instruments" / "class_separation",
             fs::copy_options::recursive);
    fs::copy(mnist_dir / "pieces", ws / "pieces", fs::copy_options::recursive);

    FakeProgramHost prog_host;

    cb::SessionOptions opts;
    opts.review = cb::ReviewSettings{false, false, false, false, false};
    auto opened = cb::Session::open(ws.string(), opts);
    REQUIRE(!opened.error);
    auto& session = *opened.session;
    SessionHostsGuard host_guard{session};
    host_guard.attach_program(&prog_host);

    auto cat = std::make_shared<FakeLiveCatalogProvider>();
    cat->set_entry(make_live_entry("loss", cb::CatalogDtype::f32, {}, 25.0, 4));
    cat->set_entry(make_live_entry("accuracy", cb::CatalogDtype::f32, {}, 25.0, 4));
    cat->set_entry(make_live_entry("probe.class_separation.logits", cb::CatalogDtype::f32, {512, 10}, 10.0, 20480));
    cat->set_entry(make_live_entry("probe.class_separation.labels", cb::CatalogDtype::i32, {1, 512}, 10.0, 2048));
    cat->set_entry(make_live_entry("probe.class_separation.images", cb::CatalogDtype::f32, {512, 784}, 10.0,
                                   512 * 784 * 4));
    REQUIRE(!session.catalog().add_provider("fake_mnist", cat, 10));

    auto data_src = std::make_shared<FakeLiveDataSource>();
    REQUIRE(session.data_sources().set(cb::CatalogKind::live, data_src));

    // Open a writable user copy of class_separation.
    invoke_ok(session, "instrument.copy", {{"from", "class_separation"}, {"id", "class_sep_live_copy"}});
    invoke_ok(session, "instrument.open", {{"id", "class_sep_live_copy"}});
    session.reconcile_hosts();
    const int reconciles_initial = prog_host.reconcile_count();
    CHECK(reconciles_initial >= 1);

    // Publish simulated live MNIST steps 0..4 into StepHistory and live DataSource.
    auto publish_step = [&](int step, float loss_v, float acc_v) {
        data_src->publish("live:loss", make_scalar_f32(loss_v));
        data_src->publish("live:accuracy", make_scalar_f32(acc_v));
        session.history().append_series("live:loss", step, loss_v);
        session.history().append_series("live:accuracy", step, acc_v);
    };
    for (int step = 0; step <= 4; ++step) {
        publish_step(step, 2.0f - 0.25f * static_cast<float>(step), 0.1f + 0.15f * static_cast<float>(step));
    }

    BuilderPane::Options po;
    po.node_editor = true;
    BuilderPane pane(std::make_unique<SessionBuilderPort>(session), po);
    pane.set_build_mode(true);
    pane.set_graph_mode(true);
    pane.update();

    // Ensure `loss_history` is present (`class_separation` declares it directly after #341)
    // and exercise `source.add` on the writable copy before wiring `live_curve` to `loss_history`
    // and rewiring it to `accuracy_history` through the Node Editor.
    REQUIRE(session.open_blueprint().has_value());
    if (session.open_blueprint()->blueprint.find_source("loss_history") == nullptr) {
        invoke_ok(session, "source.add",
                  {{"id", "loss_history"}, {"from", "loss"}, {"transform", json::array({{{"op", "window"}}})}});
    } else {
        invoke_ok(session, "source.add",
                  {{"id", "loss_window"}, {"from", "loss"}, {"transform", json::array({{{"op", "window"}}})}});
    }
    invoke_ok(session, "panel.create",
              {{"id", "live_curve"},
               {"primitive", "series"},
               {"title", "Live Curve"},
               {"bind", {{"y", "loss_history"}}}});
    session.reconcile_hosts();
    pane.update();

    // Verify panel.data serves live loss values at step 4 (last value == 1.0).
    auto check_panel_last_y = [&](double expected_last) {
        const cb::PanelData pd = session.resolve("live_curve");
        REQUIRE_MESSAGE(!pd.error, pd.error.code << ": " << pd.error.message);
        const cb::SlotData* y_slot = nullptr;
        for (const auto& sl : pd.slots) {
            if (sl.slot == "y") {
                y_slot = &sl;
                break;
            }
        }
        REQUIRE(y_slot != nullptr);
        const cb::TensorData& t = y_slot->tensor;
        REQUIRE(t.valid());
        REQUIRE(t.numel() >= 1);
        const double last_val = t.element(t.numel() - 1);
        CHECK(last_val == doctest::Approx(expected_last).epsilon(1e-4));
    };
    check_panel_last_y(1.0);

    // Rewire `live_curve.y` in the Node Editor from `loss_history` to `accuracy_history`
    // (connect `accuracy_history` first so required slot `y` stays non-empty, then disconnect `loss_history`).
    const int reconciles_before_rewire = prog_host.reconcile_count();
    REQUIRE_MESSAGE(pane.graph_connect("source:accuracy_history", "out", "panel:live_curve", "y"),
                    pane.error().message);
    REQUIRE_MESSAGE(pane.graph_disconnect("source:loss_history", "out", "panel:live_curve", "y"),
                    pane.error().message);
    session.reconcile_hosts();
    CHECK(prog_host.reconcile_count() > reconciles_before_rewire);
    REQUIRE(session.open_blueprint().has_value());
    CHECK(session.open_blueprint()->blueprint.find_panel("live_curve")->bind.at("y").bindings ==
          std::vector<std::string>{"accuracy_history"});

    // Live panel.data immediately reflects `accuracy_history` at step 4 (last value == 0.7)!
    check_panel_last_y(0.7);
    {
        const auto pd_cmd = invoke_ok(session, "panel.data", {{"panel", "live_curve"}});
        CHECK(pd_cmd.result.value("panel", "") == "live_curve");
        CHECK(pd_cmd.result["error"].is_null());
    }

    // Publish advancing step 5 while attached -> newly wired panel streams live step 5 (accuracy == 0.85)!
    publish_step(5, 0.75f, 0.85f);
    check_panel_last_y(0.85);

    // Save the rewired instrument and verify lossless .blueprint.toml round-trip on disk!
    invoke_ok(session, "instrument.save", {{"overwrite", true}});
    const fs::path saved_bp = ws / "instruments" / "class_sep_live_copy" / "class_sep_live_copy.blueprint.toml";
    REQUIRE(fs::exists(saved_bp));
    const std::string disk_text = read_text(saved_bp);
    const auto reparsed = blueprint::parse_toml(disk_text);
    REQUIRE(reparsed.ok());
    CHECK(reparsed.blueprint == session.open_blueprint()->blueprint);
    CHECK(blueprint::validate(reparsed.blueprint, session.source_resolver()).ok());
    CHECK(reparsed.blueprint.find_program("class_axes_ui") != nullptr);
    CHECK(reparsed.blueprint.find_program("digit_inspector_ui") != nullptr);
    CHECK(reparsed.blueprint.find_state("selected_digit") != nullptr);
    const auto* trail = reparsed.blueprint.find_state("show_trail");
    REQUIRE(trail != nullptr);
    CHECK(trail->type == blueprint::StateType::boolean);
    CHECK(trail->default_value == false);
    CHECK(reparsed.blueprint.find_control("step_transport") != nullptr);
    CHECK(reparsed.blueprint.find_panel("live_curve")->bind.at("y").bindings ==
          std::vector<std::string>{"accuracy_history"});

    // Undo twice (undo disconnect, then undo connect) -> restores `loss_history` live wiring!
    REQUIRE(pane.undo());
    REQUIRE(pane.undo());
    session.reconcile_hosts();
    CHECK(session.open_blueprint()->blueprint.find_panel("live_curve")->bind.at("y").bindings ==
          std::vector<std::string>{"loss_history"});
    // Live panel.data immediately reverts to serving live `loss` at step 5 (0.75)!
    check_panel_last_y(0.75);
}

TEST_CASE("node_editor_live: live_snapshot skips unannounced live describe and caches non-live describe until revision advances") {
    const fs::path ws = fresh_ws("catalog_cache");
    cb::SessionOptions opts;
    opts.review = cb::ReviewSettings{false, false, false, false, false};
    auto opened = cb::Session::open(ws.string(), opts);
    REQUIRE(!opened.error);
    auto& session = *opened.session;

    auto cat = std::make_shared<FakeLiveCatalogProvider>();
    cat->set_entry(make_live_entry("loss", cb::CatalogDtype::f32, {}, 30.0, 4));

    cb::CatalogEntry tbl;
    tbl.id = "table:metrics";
    tbl.kind = cb::CatalogKind::table;
    tbl.name = "metrics";
    tbl.title = "metrics";
    tbl.rows = 100;
    tbl.columns = std::vector<cb::CatalogColumn>{{"step", "int64"}, {"loss", "float64"}};
    cat->set_entry(tbl);

    // Priority 20 sits above LoaderCatalogProvider (priority 10) so every catalog.describe()
    // hits our counting provider first.
    REQUIRE(!session.catalog().add_provider("counting_cat", cat, 20));

    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Catalog Cache Test"

[[source]]
id = "loss_live"
catalog = "live:loss"

[[source]]
id = "pending_live"
catalog = "live:unannounced_stream"

[[source]]
id = "metrics_tbl"
catalog = "table:metrics"

[[source]]
id = "missing_tbl"
catalog = "table:missing"

[[panel]]
id = "tbl_panel"
primitive = "table"
bind = { rows = "metrics_tbl" }

[layout]
panel = "tbl_panel"
)toml";

    invoke_ok(session, "blueprint.new", {{"title", "Catalog Cache Test"}});
    invoke_ok(session, "blueprint.set_text", {{"text", toml}});

    BuilderPane::Options po;
    po.node_editor = true;
    BuilderPane pane(std::make_unique<SessionBuilderPort>(session), po);
    pane.set_build_mode(true);

    LiveHeadlessImGui ui(1280.0f, 800.0f);
    // Warm up Build-mode palette caches (Primitives plans) in Canvas mode first so
    // describe() counts below isolate Graph-mode live_snapshot() behavior cleanly.
    ui.draw_frame(pane);
    cat->reset_describe_counts();

    // First Graph frame: non-live IDs are described once; unannounced live: IDs are never described.
    pane.set_graph_mode(true);
    ui.draw_frame(pane);
    CHECK(cat->describe_count("live:unannounced_stream") == 0);
    CHECK(cat->describe_count("live:loss") == 0);
    CHECK(cat->describe_count("table:metrics") == 1);
    CHECK(cat->describe_count("table:missing") == 1);
    const int calls_after_first = cat->total_describe_calls();
    CHECK(calls_after_first == 2);

    // Steady-state Graph frames make zero additional catalog.describe() calls while catalog.revision() is unchanged.
    for (int i = 0; i < 5; ++i) {
        ui.draw_frame(pane);
    }
    CHECK(cat->describe_count("live:unannounced_stream") == 0);
    CHECK(cat->describe_count("live:loss") == 0);
    CHECK(cat->describe_count("table:metrics") == 1);
    CHECK(cat->describe_count("table:missing") == 1);
    CHECK(cat->total_describe_calls() == calls_after_first);

    // Verify SessionBuilderPort::live_snapshot() default internal cache and revision invalidation.
    SessionBuilderPort port(session);
    cat->reset_describe_counts();
    const NodeEditorLiveSnapshot s1 = port.live_snapshot();
    REQUIRE(s1.catalog.count("table:metrics") == 1);
    REQUIRE(s1.catalog.at("table:metrics").rows.has_value());
    CHECK(*s1.catalog.at("table:metrics").rows == 100u);
    CHECK(cat->describe_count("live:unannounced_stream") == 0);
    CHECK(cat->describe_count("live:loss") == 0);
    CHECK(cat->describe_count("table:metrics") == 1);
    CHECK(cat->describe_count("table:missing") == 1);

    const NodeEditorLiveSnapshot s2 = port.live_snapshot();
    REQUIRE(s2.catalog.count("table:metrics") == 1);
    CHECK(*s2.catalog.at("table:metrics").rows == 100u);
    CHECK(cat->describe_count("table:metrics") == 1);
    CHECK(cat->describe_count("table:missing") == 1);

    // Advancing catalog.revision() invalidates the cache and refreshes non-live metadata once.
    tbl.rows = 250;
    cat->set_entry(tbl);
    const NodeEditorLiveSnapshot s3 = port.live_snapshot();
    REQUIRE(s3.catalog.count("table:metrics") == 1);
    REQUIRE(s3.catalog.at("table:metrics").rows.has_value());
    CHECK(*s3.catalog.at("table:metrics").rows == 250u);
    CHECK(cat->describe_count("live:unannounced_stream") == 0);
    CHECK(cat->describe_count("live:loss") == 0);
    CHECK(cat->describe_count("table:metrics") == 2);
    CHECK(cat->describe_count("table:missing") == 2);

    // Subsequent steady-state calls at the new revision stay cached.
    const NodeEditorLiveSnapshot s4 = port.live_snapshot();
    CHECK(*s4.catalog.at("table:metrics").rows == 250u);
    CHECK(cat->describe_count("table:metrics") == 2);
    CHECK(cat->describe_count("table:missing") == 2);
    CHECK(ui.imgui_errors.empty());
}

TEST_CASE("node_editor_live: inline numeric safety handles 1e20 integer bounds, NaN, huge steps, and fractional slider min") {
    const double kNan = std::numeric_limits<double>::quiet_NaN();
    const double kInf = std::numeric_limits<double>::infinity();
    const double kHuge = 1.0e308;

    // 1. Huge integer bounds [-1e20, 1e20] clamp safely into ValueStore's exact integer range.
    {
        const LiveNumericStepInfo info = inspect_live_numeric_step(true, json(0), -1e20, 1e20);
        CHECK(info.valid);
        CHECK(info.can_dec);
        CHECK(info.can_inc);
        REQUIRE(info.int_min.has_value());
        REQUIRE(info.int_max.has_value());
        CHECK(*info.int_min == kLiveSafeIntMin);
        CHECK(*info.int_max == kLiveSafeIntMax);

        const auto up = step_live_numeric_value(true, json(0), -1e20, 1e20, std::nullopt, +1);
        const auto dn = step_live_numeric_value(true, json(0), -1e20, 1e20, std::nullopt, -1);
        REQUIRE(up.has_value());
        REQUIRE(dn.has_value());
        CHECK(up->get<std::int64_t>() == 1);
        CHECK(dn->get<std::int64_t>() == -1);

        const LiveNumericStepInfo at_max = inspect_live_numeric_step(true, json(kLiveSafeIntMax), -1e20, 1e20);
        CHECK(at_max.valid);
        CHECK(at_max.can_dec);
        CHECK_FALSE(at_max.can_inc);
        const auto clamped_max = step_live_numeric_value(true, json(kLiveSafeIntMax), -1e20, 1e20, std::nullopt, +1);
        REQUIRE(clamped_max.has_value());
        CHECK(clamped_max->get<std::int64_t>() == kLiveSafeIntMax);
    }

    // 2. NaN / infinity / huge overflow step protection.
    {
        CHECK_FALSE(inspect_live_numeric_step(false, json(kNan), 0.0, 10.0).valid);
        CHECK_FALSE(step_live_numeric_value(false, json(kNan), 0.0, 10.0, 1.0, +1).has_value());
        CHECK_FALSE(inspect_live_numeric_step(true, json(kNan), 0.0, 10.0).valid);
        CHECK_FALSE(step_live_numeric_value(true, json(kNan), 0.0, 10.0, 1.0, +1).has_value());
        CHECK_FALSE(inspect_live_numeric_step(false, json(1.0), kNan, 10.0).valid);
        CHECK_FALSE(inspect_live_numeric_step(false, json(1.0), 0.0, kInf).valid);
        CHECK_FALSE(inspect_live_numeric_step(false, json(1.0), 0.0, 10.0, kNan).valid);
        CHECK_FALSE(inspect_live_numeric_step(false, json(1.0), 0.0, 10.0, kInf).valid);
        CHECK_FALSE(step_live_numeric_value(false, json(1.0), 0.0, 10.0, kInf, +1).has_value());

        const LiveNumericStepInfo overflow_info =
            inspect_live_numeric_step(false, json(kHuge), std::nullopt, std::nullopt, kHuge);
        CHECK(overflow_info.valid);
        CHECK_FALSE(overflow_info.can_inc);
        CHECK(overflow_info.can_dec);
        CHECK_FALSE(step_live_numeric_value(false, json(kHuge), std::nullopt, std::nullopt, kHuge, +1).has_value());
        const auto ok_dec = step_live_numeric_value(false, json(kHuge), std::nullopt, std::nullopt, kHuge, -1);
        REQUIRE(ok_dec.has_value());
        CHECK(std::isfinite(ok_dec->get<double>()));
    }

    // 3. Fractional bounds on integer states and integer state-bound sliders (ceil(min) / floor(max)).
    {
        // Empty integer range: ceil(0.4) == 1 > floor(0.6) == 0
        const LiveNumericStepInfo empty_range = inspect_live_numeric_step(true, json(1), 0.4, 0.6, 1.0);
        CHECK_FALSE(empty_range.valid);
        CHECK_FALSE(empty_range.can_dec);
        CHECK_FALSE(empty_range.can_inc);
        CHECK_FALSE(step_live_numeric_value(true, json(1), 0.4, 0.6, 1.0, -1).has_value());

        // min = 0.4 -> int_min = 1, max = 5.6 -> int_max = 5
        const LiveNumericStepInfo at_min = inspect_live_numeric_step(true, json(1), 0.4, 5.6, 1.0);
        CHECK(at_min.valid);
        CHECK_FALSE(at_min.can_dec);
        CHECK(at_min.can_inc);
        const auto stayed = step_live_numeric_value(true, json(1), 0.4, 5.6, 1.0, -1);
        REQUIRE(stayed.has_value());
        CHECK(stayed->get<std::int64_t>() == 1);

        const LiveNumericStepInfo at_max = inspect_live_numeric_step(true, json(5), 0.4, 5.6, 1.0);
        CHECK(at_max.valid);
        CHECK(at_max.can_dec);
        CHECK_FALSE(at_max.can_inc);
        const auto stayed_hi = step_live_numeric_value(true, json(5), 0.4, 5.6, 1.0, +1);
        REQUIRE(stayed_hi.has_value());
        CHECK(stayed_hi->get<std::int64_t>() == 5);
    }

    // 4. End-to-end headless ImGui clicks on [-1e20, 1e20] integer state and fractional min = 0.4 integer slider.
    const fs::path ws = fresh_ws("numeric_safety");
    cb::SessionOptions opts;
    opts.review = cb::ReviewSettings{false, false, false, false, false};
    auto opened = cb::Session::open(ws.string(), opts);
    REQUIRE(!opened.error);
    auto& session = *opened.session;

    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Numeric Safety"

[[state]]
id = "wide_int"
type = "integer"
default = 0
min = -1e20
max = 1e20

[[state]]
id = "frac_int"
type = "integer"
default = 2
min = 0.4
max = 5.6

[[control]]
id = "frac_slider"
kind = "slider"
bind = "state:frac_int"
options = { min = 0.4, max = 5.6, step = 1.0 }

[[panel]]
id = "info"
primitive = "text"
options = { text = "numeric safety" }

[layout]
panel = "info"
)toml";

    invoke_ok(session, "blueprint.new", {{"title", "Numeric Safety"}});
    invoke_ok(session, "blueprint.set_text", {{"text", toml}});

    BuilderPane::Options po;
    po.node_editor = true;
    BuilderPane pane(std::make_unique<SessionBuilderPort>(session), po);
    pane.set_build_mode(true);
    pane.set_graph_mode(true);

    LiveHeadlessImGui ui(1600.0f, 1200.0f);
    ui.draw_frame(pane);
    ui.draw_frame(pane);

    auto read_state = [&](const std::string& id) {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = id;
        return session.values().value(ref);
    };

    BlueprintRect r;
    REQUIRE(pane.item_rect("graph:live:state:wide_int:inc", &r));
    ui.click_rect(pane, r);
    CHECK(read_state("wide_int") == 1);
    CHECK_FALSE(pane.error());

    REQUIRE(pane.item_rect("graph:live:state:wide_int:dec", &r));
    ui.click_rect(pane, r);
    CHECK(read_state("wide_int") == 0);
    CHECK_FALSE(pane.error());

    REQUIRE(pane.item_rect("graph:live:control:frac_slider:dec", &r));
    ui.click_rect(pane, r);
    CHECK(read_state("frac_int") == 1);
    CHECK_FALSE(pane.error());

    // At 1 with min = 0.4, clicking '-' stays cleanly at 1 and never sends 0 or raises an error.
    REQUIRE(pane.item_rect("graph:live:control:frac_slider:dec", &r));
    ui.click_rect(pane, r);
    CHECK(read_state("frac_int") == 1);
    CHECK_FALSE(pane.error());
    CHECK(ui.imgui_errors.empty());
}

TEST_CASE("node_editor_live: graph_trigger_live_control reads fresh run_state when paused without an intervening draw_body frame") {
    const fs::path ws = fresh_ws("pause_fresh_state");
    FakeRunControl run_ctl;
    run_ctl.current.attached = true;
    run_ctl.current.control = true;
    run_ctl.current.state = "paused";
    cb::RunAction reset_action;
    reset_action.name = "reset";
    run_ctl.current.actions = {reset_action};

    cb::SessionOptions opts;
    opts.review = cb::ReviewSettings{false, false, false, false, false};
    auto opened = cb::Session::open(ws.string(), opts);
    REQUIRE(!opened.error);
    auto& session = *opened.session;
    SessionHostsGuard host_guard{session};
    host_guard.attach_run(&run_ctl);

    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Pause Trigger Fresh State"

[[control]]
id = "pause_btn"
kind = "button"
bind = "run:pause"

[[control]]
id = "reset_btn"
kind = "button"
bind = "action:reset"

[[panel]]
id = "info"
primitive = "text"
options = { text = "pause trigger" }

[layout]
panel = "info"
)toml";

    invoke_ok(session, "blueprint.new", {{"title", "Pause Trigger Fresh State"}});
    invoke_ok(session, "blueprint.set_text", {{"text", toml}});

    BuilderPane::Options po;
    po.node_editor = true;
    BuilderPane pane(std::make_unique<SessionBuilderPort>(session), po);
    pane.set_build_mode(true);

    // 1. Draw a Canvas frame (non-Graph mode) so BuilderPane::draw_ is allocated with an
    //    empty live_snapshot, then trigger run:pause directly while paused -> must send "resume".
    LiveHeadlessImGui ui(1280.0f, 800.0f);
    ui.draw_frame(pane);
    REQUIRE(pane.graph_trigger_live_control("pause_btn"));
    CHECK(run_ctl.pause_calls == 1);
    CHECK(run_ctl.current.state == "running");

    // 2. Draw a Graph frame while running (draw_->live_snapshot.run_state == "running"), then
    //    transition the script to "pausing" externally WITHOUT another draw_body frame.
    pane.set_graph_mode(true);
    ui.draw_frame(pane);
    run_ctl.current.state = "pausing";
    REQUIRE(pane.graph_trigger_live_control("pause_btn"));
    CHECK(run_ctl.pause_calls == 2);
    CHECK(run_ctl.current.state == "running");

    // 3. Action button triggers run.action cleanly as well.
    REQUIRE(pane.graph_trigger_live_control("reset_btn"));
    CHECK(run_ctl.last_action == "reset");
    CHECK(ui.imgui_errors.empty());
}
