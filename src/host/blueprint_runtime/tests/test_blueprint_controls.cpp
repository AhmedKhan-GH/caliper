// Tests of the control widgets of the blueprint runtime (blueprint_live_host.h,
// design/instruments.md, Control Table): a headless ImGui context with the
// mouse driven through its input queue, a fake run control and a recorder of
// events. A slider bound to param:lr sends the value the person drags to and
// pushes one control event when they let go; a button queues its action or
// pauses the run; a widget without a script or without control sends nothing.
// The suite "gpu" draws a slider row and a button row on the offscreen canvas.
//
// The kinds of design/instrument-interface.md: a range drags its grabs and
// keeps its value in the session's values, a segmented group chooses on a
// click and on its key while no text field holds the keyboard, a text field
// applies on Return, a picker sets a choice from its menu, a toggle bound to a
// state holds a boolean, a pick writes its state, and the app's single keys
// are reserved shortcuts. The suite "gpu" draws one row of each new kind.
#include "blueprint_runtime/blueprint_live_host.h"
#include "blueprint_runtime/blueprint_annotations.h"
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_shortcuts.h"

#include <caliper_builder/session/history.h>
#include <caliper_builder/session/values.h>
#include <caliper_builder/blueprint/validate.h>

#include "export_service.h"

#include "blueprint_test_canvas.h"

#include <doctest/doctest.h>

#include <imgui_internal.h>   // the tooltip window of a hover

#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
using caliper_host::BlueprintLiveHost;
using caliper_host::BlueprintLook;
using nlohmann::json;

namespace {

struct FakeRun final : cb::RunControl {
    cb::RunState run;
    cb::Error set_error;
    std::string producer_error;
    std::string session = "first";
    std::vector<std::pair<std::string, json>> sent;   // (op or param, value)
    cb::RunState state() override { return run; }
    cb::Error set_param(const std::string& name, const json& value) override {
        sent.push_back({"set " + name, value});
        if (set_error) return set_error;
        producer_error.clear();
        return {};
    }
    std::string param_error(const std::string&) const override { return producer_error; }
    std::string control_session() const override { return session; }
    cb::Error run_action(const std::string& name) override {
        sent.push_back({"run " + name, json()});
        return {};
    }
    cb::Error pause(cb::RunPauseOp op, std::int64_t) override {
        sent.push_back({op == cb::RunPauseOp::pause ? "pause" : "resume", json()});
        return {};
    }
    bool supported = false;
    std::vector<cb::InterventionPoint> pts;
    std::vector<cb::Intervention> ivs;
    bool interventions_supported() override { return supported; }
    std::vector<cb::InterventionPoint> intervention_points() override { return pts; }
    std::vector<cb::Intervention> interventions() override { return ivs; }
    cb::Error intervene_set(const cb::Intervention& i) override {
        sent.push_back({"ablate " + i.point, i.op});
        return {};
    }
    cb::Error intervene_clear(const std::string& point) override {
        sent.push_back({"clear " + point, json()});
        return {};
    }
};

struct Recorder final : cb::EventSink {
    std::vector<cb::Event> events;
    std::uint64_t push(cb::Event e) override {
        events.push_back(std::move(e));
        return events.size();
    }
};

cb::RunState training() {
    cb::RunState s;
    s.attached = true;
    s.script = "train.py";
    s.control = true;
    s.state = "running";
    s.step = 3;
    cb::RunParam lr;
    lr.name = "lr";
    lr.type = "number";
    lr.value = 0.01;
    lr.min = 1e-5;
    lr.max = 0.1;
    lr.log = true;
    s.params = {lr};
    cb::RunAction save;
    save.name = "save";
    s.actions = {save};
    return s;
}

blueprint::Control make(const std::string& id, blueprint::ControlKind kind, const std::string& bind) {
    blueprint::Control c;
    c.id = id;
    c.kind = kind;
    c.bind = bind;
    return c;
}

// A headless ImGui context, one window over the display, and the mouse.
struct Ui {
    ImGuiContext* ctx;
    Ui() {
        ctx = ImGui::CreateContext();
        ImGui::SetCurrentContext(ctx);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.DisplaySize = ImVec2(800, 200);
        io.DeltaTime = 1.0f / 60.0f;
        // A new window is hidden in its first frame and takes no mouse in the
        // next one, so the window is drawn once before any click.
        frame([] {});
    }
    ~Ui() { ImGui::DestroyContext(ctx); }
    // One frame that draws `inside` in a window over the display.
    void frame(const std::function<void()>& inside) {
        ImGui::SetCurrentContext(ctx);
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(800, 200));
        ImGui::Begin("controls", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        inside();
        ImGui::End();
        ImGui::Render();
    }
    // A click at (x, y): the move, the press and the release in three frames;
    // returns how many frames reported a change.
    int click(float x, float y, const std::function<bool()>& draw) {
        ImGui::SetCurrentContext(ctx);
        int changes = 0;
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(x, y);
        frame([&] { changes += draw(); });
        io.AddMouseButtonEvent(0, true);
        frame([&] { changes += draw(); });
        io.AddMouseButtonEvent(0, false);
        frame([&] { changes += draw(); });
        frame([&] { changes += draw(); });
        return changes;
    }
};

const ImRect kRow(0, 0, 400, 30);

// This owner precedes function-static draft storage and outlives it at exit.
// A context shutdown callback must not depend on that storage.
std::unique_ptr<Ui> exit_ui;

// Count context allocations, including the draft store owned by a hook.
struct ImGuiAllocations {
    ImGuiMemAllocFunc allocate;
    ImGuiMemFreeFunc release;
    void* user_data;
    int live = 0;

    ImGuiAllocations() {
        ImGui::GetAllocatorFunctions(&allocate, &release, &user_data);
        ImGui::SetAllocatorFunctions([](std::size_t size, void* data) -> void* {
            auto& self = *static_cast<ImGuiAllocations*>(data);
            void* ptr = self.allocate(size, self.user_data);
            if (ptr) ++self.live;
            return ptr;
        }, [](void* ptr, void* data) {
            auto& self = *static_cast<ImGuiAllocations*>(data);
            if (ptr) --self.live;
            self.release(ptr, self.user_data);
        }, this);
    }
    ~ImGuiAllocations() { ImGui::SetAllocatorFunctions(allocate, release, user_data); }
};

}  // namespace

TEST_CASE("blueprint controls: a control leaf takes a row of the look's height") {
    blueprint::Control slider = make("lr", blueprint::ControlKind::slider, "param:lr");
    const BlueprintLook look;
    CHECK(caliper_host::blueprint_control_height(slider, look) == 30.0f);
    BlueprintLook big;
    big.text_scale = 2.0f;
    CHECK(caliper_host::blueprint_control_height(slider, big) == 60.0f);
}

TEST_CASE("blueprint controls: a slider bound to param:lr sends the dragged value and pushes one control event") {
    Ui ui;
    FakeRun run;
    run.run = training();
    Recorder rec;
    BlueprintLiveHost host{&rec, &run};
    const BlueprintLook look;
    blueprint::Control lr = make("lr", blueprint::ControlKind::slider, "param:lr");
    lr.title = "Learning rate";
    auto draw = [&] { return caliper_host::draw_blueprint_control(lr, kRow, look, host); };
    ui.frame([&] { CHECK_FALSE(draw()); });
    CHECK(run.sent.empty());

    // A click near the right end sets a value near the parameter's maximum.
    CHECK(ui.click(390, 15, draw) >= 1);
    REQUIRE_FALSE(run.sent.empty());
    CHECK(run.sent.back().first == "set lr");
    const double v = run.sent.back().second.get<double>();
    CHECK(v > 0.05);
    CHECK(v <= 0.1);
    REQUIRE(rec.events.size() == 1);
    const cb::Event& e = rec.events[0];
    CHECK(e.kind == cb::EventKind::control);
    CHECK(e.panel == "lr");
    CHECK(e.origin == "ui");
    CHECK(e.fields == json{{"control", "lr"}, {"bind", "param:lr"}, {"value", v}});

    // The options narrow the range.
    lr.options.max = 0.02;
    rec.events.clear();
    ui.click(390, 15, draw);
    REQUIRE_FALSE(run.sent.empty());
    CHECK(run.sent.back().second.get<double>() <= 0.02);
    CHECK(rec.events.size() == 1);
}

TEST_CASE("blueprint controls: a slider clamps the script's own range and value to finite numbers it can send") {
    Ui ui;
    FakeRun run;
    run.run = training();
    cb::RunParam& p = run.run.params[0];
    p.type = "integer";
    p.min = -1e300;
    p.max = 1e300;
    p.log = false;
    p.value = 5;
    BlueprintLiveHost host{nullptr, &run};
    const BlueprintLook look;
    blueprint::Control lr = make("huge", blueprint::ControlKind::slider, "param:lr");
    auto draw = [&] { return caliper_host::draw_blueprint_control(lr, kRow, look, host); };
    ui.frame([&] { draw(); });
    CHECK(ui.click(390, 15, draw) >= 1);
    REQUIRE_FALSE(run.sent.empty());
    REQUIRE(run.sent.back().second.is_number_integer());
    CHECK(run.sent.back().second.get<std::int64_t>() > 0);
    CHECK(run.sent.back().second.get<std::int64_t>() <= 1000000000000000);

    // A value that is not a number, and no range: the slider sends finite numbers.
    p.type = "number";
    p.min.reset();
    p.max.reset();
    p.value = std::numeric_limits<double>::quiet_NaN();
    run.sent.clear();
    lr.id = "nan";
    ui.click(390, 15, draw);
    REQUIRE_FALSE(run.sent.empty());
    CHECK(std::isfinite(run.sent.back().second.get<double>()));
}

TEST_CASE("blueprint controls: a slider without a script, without control or without its parameter sends nothing") {
    Ui ui;
    FakeRun run;
    Recorder rec;
    const BlueprintLook look;
    blueprint::Control lr = make("lr", blueprint::ControlKind::slider, "param:lr");
    BlueprintLiveHost none{&rec, nullptr};
    ui.click(390, 15, [&] { return caliper_host::draw_blueprint_control(lr, kRow, look, none); });
    BlueprintLiveHost host{&rec, &run};
    ui.click(390, 15, [&] { return caliper_host::draw_blueprint_control(lr, kRow, look, host); });   // not attached
    run.run = training();
    run.run.control = false;
    ui.click(390, 15, [&] { return caliper_host::draw_blueprint_control(lr, kRow, look, host); });
    run.run.control = true;
    blueprint::Control momentum = make("momentum", blueprint::ControlKind::slider, "param:momentum");
    ui.click(390, 15, [&] { return caliper_host::draw_blueprint_control(momentum, kRow, look, host); });
    CHECK(run.sent.empty());
    CHECK(rec.events.empty());
}

TEST_CASE("blueprint controls: a slider bound to value holds its value and pushes it") {
    Ui ui;
    Recorder rec;
    BlueprintLiveHost host{&rec, nullptr};
    const BlueprintLook look;
    blueprint::Control w = make("weight", blueprint::ControlKind::slider, "value");
    w.options.min = 0.0;
    w.options.max = 10.0;
    w.options.step = 1.0;
    w.options.value = 2.0;
    auto draw = [&] { return caliper_host::draw_blueprint_control(w, kRow, look, host); };
    ui.click(390, 15, draw);
    REQUIRE(rec.events.size() == 1);
    const double v = rec.events[0].fields["value"].get<double>();
    CHECK(v >= 9.0);
    CHECK(v == std::round(v));   // on its step
}

TEST_CASE("blueprint controls: a button queues its action, and run:pause pauses a run and resumes a paused one") {
    Ui ui;
    FakeRun run;
    run.run = training();
    Recorder rec;
    BlueprintLiveHost host{&rec, &run};
    const BlueprintLook look;
    blueprint::Control save = make("save", blueprint::ControlKind::button, "action:save");
    save.title = "Save Snapshot";
    CHECK(ui.click(200, 15, [&] { return caliper_host::draw_blueprint_control(save, kRow, look, host); }) == 1);
    REQUIRE(run.sent.size() == 1);
    CHECK(run.sent[0].first == "run save");
    REQUIRE(rec.events.size() == 1);
    CHECK(rec.events[0].fields == json{{"control", "save"}, {"bind", "action:save"}, {"value", true}});

    blueprint::Control pause = make("pause", blueprint::ControlKind::button, "run:pause");
    auto draw = [&] { return caliper_host::draw_blueprint_control(pause, kRow, look, host); };
    ui.click(200, 15, draw);
    run.run.state = "paused";
    ui.click(200, 15, draw);
    REQUIRE(run.sent.size() == 3);
    CHECK(run.sent[1].first == "pause");
    CHECK(run.sent[2].first == "resume");
    CHECK(rec.events.back().fields["value"] == "resume");

    // Before the first step there is nothing to pause; an unknown action is disabled.
    run.run.state = "none";
    run.run.step.reset();
    ui.click(200, 15, draw);
    blueprint::Control eval = make("eval", blueprint::ControlKind::button, "action:evaluate");
    ui.click(200, 15, [&] { return caliper_host::draw_blueprint_control(eval, kRow, look, host); });
    CHECK(run.sent.size() == 3);
}

TEST_CASE("blueprint controls: action buttons show plain labels and their current status") {
    cb::RunState st = training();
    st.actions[0].name = "apply_clamp";
    blueprint::Control clamp = make("clamp", blueprint::ControlKind::button, "action:apply_clamp");
    clamp.title = "Apply Clamp";
    CHECK(caliper_host::blueprint_button_label(clamp, st) == "Apply Clamp");
    st.actions[0].queued = true;
    CHECK(caliper_host::blueprint_button_label(clamp, st) == "Apply Clamp  \xC2\xB7 queued");
    st.actions[0].running = true;
    CHECK(caliper_host::blueprint_button_label(clamp, st) == "Apply Clamp  \xC2\xB7 running");
    st.actions[0].queued = false;
    st.actions[0].running = false;
    CHECK(caliper_host::blueprint_button_label(clamp, st) == "Apply Clamp");
    st.actions.clear();
    CHECK(caliper_host::blueprint_button_label(clamp, st) == "Apply Clamp");
    CHECK(caliper_host::blueprint_button_label(clamp, cb::RunState{}) == "Apply Clamp");
    CHECK(caliper_host::blueprint_button_label(make("save", blueprint::ControlKind::button, "action:save"), cb::RunState{}) ==
          "save");
    blueprint::Control pause = make("pause", blueprint::ControlKind::button, "run:pause");
    CHECK(caliper_host::blueprint_button_label(pause, st) == "Pause");
    st.state = "paused";
    CHECK(caliper_host::blueprint_button_label(pause, st) == "Resume");
}

TEST_CASE("blueprint controls: drawn button text excludes binding identifiers") {
    Ui ui;
    FakeRun run;
    run.run = training();
    run.run.actions[0].name = "apply_clamp";
    BlueprintLiveHost host{nullptr, &run};
    const BlueprintLook look;
    blueprint::Control clamp = make("clamp", blueprint::ControlKind::button, "action:apply_clamp");
    clamp.title = "Apply Clamp";
    const auto shown = [&] {
        std::string text;
        ui.frame([&] {
            ImGui::LogToBuffer();
            caliper_host::draw_blueprint_control(clamp, kRow, look, host);
            text = ui.ctx->LogBuffer.c_str();
            ImGui::LogFinish();
        });
        CHECK(text.find("Apply Clamp") != std::string::npos);
        CHECK(text.find("action:") == std::string::npos);
        CHECK(text.find("apply_clamp") == std::string::npos);
        return text;
    };
    shown();
    run.run.actions[0].queued = true;
    CHECK(shown().find("queued") != std::string::npos);
    run.run.actions[0].running = true;
    CHECK(shown().find("running") != std::string::npos);
    run.run.control = false;
    shown();
    run.run.attached = false;
    CHECK(shown().find("running") == std::string::npos);
    CHECK(run.sent.empty());
}

TEST_CASE("blueprint controls: readouts use current unplaced script parameters") {
    FakeRun run;
    run.run = training();
    cb::RunParam status;
    status.name = "clamp.status";
    status.type = "text";
    status.value = "No slider clamp.";
    run.run.params.push_back(status);
    blueprint::Blueprint instrument;
    instrument.controls.push_back(make("status_value", blueprint::ControlKind::text, "param:clamp.status"));
    blueprint::Reference ref;
    ref.kind = blueprint::Reference::Kind::control;
    ref.target = "status_value";
    ref.fallback = "Unavailable";
    blueprint::BoundText text;
    text.format = "{status:s}";
    text.fields["status"] = ref;
    BlueprintLiveHost host;
    host.run = &run;
    host.blueprint = &instrument;
    const auto shown = [&] { return caliper_host::blueprint_bound_text_string(text, host); };
    CHECK(shown() == "No slider clamp.");
    run.run.params.back().value = "L2 F4. Clamp 0.";
    CHECK(shown() == "L2 F4. Clamp 0.");
    run.run.params.back().pending = "Pending clamp.";
    CHECK(shown() == "Pending clamp.");
    run.run.params.back().pending = nullptr;
    run.run.attached = false;
    CHECK(shown() == "Unavailable");
    run.run.attached = true;
    run.run.params.pop_back();
    CHECK(shown() == "Unavailable");
    host.run = nullptr;
    CHECK(shown() == "Unavailable");
    CHECK(run.sent.empty());
}

// ---- drawn on the offscreen canvas (suite "gpu": caliper_blueprint_runtime_gpu) ----------------

TEST_CASE("blueprint controls: a readout and a title wider than their part of the row end in an ellipsis and show whole on a hover") {
    Ui ui;
    Recorder rec;
    BlueprintLiveHost host{&rec, nullptr};
    const BlueprintLook look;
    blueprint::Control now = make("now", blueprint::ControlKind::readout, "");
    now.title = "Now";
    blueprint::BoundText text;
    text.format = "Step 1,024 of a long run, with a readout text that does not fit a row of 400 pixels";
    now.options.bound_text = text;
    // The tooltip window of this frame, which ImGui names ##Tooltip_00.
    const auto tooltip = [] {
        ImGuiWindow* w = ImGui::FindWindowByName("##Tooltip_00");
        return w != nullptr && w->Active;
    };
    const auto hover = [&](float x) {
        bool shown = false;
        ImGui::GetIO().AddMousePosEvent(x, 15);
        ui.frame([&] { caliper_host::draw_blueprint_control(now, kRow, look, host); });
        ui.frame([&] {
            caliper_host::draw_blueprint_control(now, kRow, look, host);
            shown = tooltip();
        });
        return shown;
    };
    CHECK(hover(300));
    // A readout that fits needs no tooltip, nor does a title that fits.
    now.options.bound_text->format = "Step 1,024";
    CHECK_FALSE(hover(300));
    CHECK_FALSE(hover(12));
    // A title cut at its share of the row shows whole on a hover over it.
    now.title = "A title much longer than a third of the row";
    CHECK(hover(12));
    CHECK(rec.events.empty());
}

TEST_SUITE("gpu") {
TEST_CASE("blueprint controls: a slider row and a button row in the house look") {
    caliper_host::BlueprintOffscreen* c = blueprint_test::canvas();
    if (!c) return;
    FakeRun run;
    run.run = training();
    Recorder rec;
    BlueprintLiveHost host{&rec, &run};
    blueprint::Control lr = make("lr", blueprint::ControlKind::slider, "param:lr");
    lr.title = "Learning rate";
    blueprint::Control save = make("save", blueprint::ControlKind::button, "action:save");
    save.title = "Save checkpoint";
    const BlueprintLook look = c->look();
    const float row = caliper_host::blueprint_control_height(lr, look);
    const int w = 480, h = (int)(2 * row);
    const blueprint_test::Image img = blueprint_test::render(w, h, [&](const ImRect& area) {
        caliper_host::draw_blueprint_control(lr, ImRect(area.Min, ImVec2(area.Max.x, area.Min.y + row)), look, host);
        caliper_host::draw_blueprint_control(save, ImRect(ImVec2(area.Min.x, area.Min.y + row), area.Max), look, host);
    });
    REQUIRE(img.w == w);
    if (const char* dir = std::getenv("CALIPER_BLUEPRINT_TEST_DUMP"); dir && *dir)
        caliper_host::export_write_png_atomic(std::string(dir) + "/controls-slider-button.png", img.px.data(),
                                              (uint32_t)w, (uint32_t)h);
    // The grab of lr = 0.01 on its log range 1e-5 to 0.1 stands three
    // quarters along the slider, which takes the right part of the row.
    const auto grab = img.count(blueprint_test::near(look.accent, 8), 0, 0, w, (int)row);
    REQUIRE(grab.n > 0);
    CHECK(grab.cx > 0.6 * w);
    // The title and the button's label are drawn: bright text in both rows.
    CHECK(img.count(blueprint_test::bright, 0, 0, w / 3, (int)row).n > 0);
    CHECK(img.count(blueprint_test::bright, 0, (int)row, w, h).n > 0);
    CHECK(run.sent.empty());   // drawing alone sends nothing
}
}  // TEST_SUITE("gpu")

TEST_CASE("blueprint controls: a toggle bound to intervene:<point> ablates the point while it is on") {
    Ui ui;
    FakeRun run;
    run.run = training();
    run.supported = true;
    cb::InterventionPoint attn;
    attn.point = attn.module = "blocks.0.attn";
    run.pts = {attn};
    Recorder rec;
    BlueprintLiveHost host{&rec, &run};
    const BlueprintLook look;
    blueprint::Control t = make("ablate", blueprint::ControlKind::toggle, "intervene:blocks.0.attn");
    auto draw = [&] { return caliper_host::draw_blueprint_control(t, kRow, look, host); };
    CHECK(ui.click(390, 15, draw) == 1);
    REQUIRE(run.sent.size() == 1);
    CHECK(run.sent[0] == std::pair<std::string, json>{"ablate blocks.0.attn", "ablate"});
    REQUIRE(rec.events.size() == 1);
    CHECK(rec.events[0].kind == cb::EventKind::control);
    CHECK(rec.events[0].origin == "ui");
    CHECK(rec.events[0].fields == json{{"control", "ablate"}, {"bind", "intervene:blocks.0.attn"}, {"value", true}});

    // The script applies it; the next click clears it.
    cb::Intervention iv;
    iv.point = "blocks.0.attn";
    iv.since_step = 4;
    iv.state = "active";
    run.ivs = {iv};
    CHECK(ui.click(390, 15, draw) == 1);
    REQUIRE(run.sent.size() == 2);
    CHECK(run.sent[1].first == "clear blocks.0.attn");
    CHECK(rec.events.back().fields["value"] == false);
    run.ivs.clear();

    // A script without interventions, an unknown point and no script send nothing.
    run.supported = false;
    ui.click(390, 15, draw);
    run.supported = true;
    blueprint::Control other = make("other", blueprint::ControlKind::toggle, "intervene:blocks.9");
    ui.click(390, 15, [&] { return caliper_host::draw_blueprint_control(other, kRow, look, host); });
    run.run.attached = false;
    ui.click(390, 15, draw);
    CHECK(run.sent.size() == 2);
}

TEST_CASE("blueprint controls: a toggle bound to a boolean parameter sets it") {
    Ui ui;
    FakeRun run;
    run.run = training();
    cb::RunParam aug;
    aug.name = "augment";
    aug.type = "boolean";
    aug.value = false;
    run.run.params.push_back(aug);
    Recorder rec;
    BlueprintLiveHost host{&rec, &run};
    const BlueprintLook look;
    blueprint::Control t = make("aug", blueprint::ControlKind::toggle, "param:augment");
    CHECK(ui.click(390, 15, [&] { return caliper_host::draw_blueprint_control(t, kRow, look, host); }) == 1);
    REQUIRE(run.sent.size() == 1);
    CHECK(run.sent[0] == std::pair<std::string, json>{"set augment", true});
    // A parameter that is not boolean takes no toggle.
    blueprint::Control lr = make("lr", blueprint::ControlKind::toggle, "param:lr");
    ui.click(390, 15, [&] { return caliper_host::draw_blueprint_control(lr, kRow, look, host); });
    CHECK(run.sent.size() == 1);
}

// ---- the kinds that hold a value (design/instrument-interface.md, Controls) ----------------

namespace {

// A blueprint with the states measure (text), span (a range) and flag (a boolean)
// and the given controls, as the session's values read it.
blueprint::Blueprint instrument_blueprint(std::vector<blueprint::Control> controls) {
    blueprint::Blueprint s;
    s.version = blueprint::kFormatVersion;
    s.instrument.id = "bench";
    blueprint::StateVar measure;
    measure.id = "measure";
    measure.type = blueprint::StateType::text;
    measure.choices = {"norm", "mean"};
    blueprint::StateVar span;
    span.id = "span";
    span.type = blueprint::StateType::range;
    span.min = 0.0;
    span.max = 100.0;
    span.default_value = json::array({20.0, 60.0});
    blueprint::StateVar flag;
    flag.id = "flag";
    flag.type = blueprint::StateType::boolean;
    blueprint::StateVar token;
    token.id = "token";
    token.type = blueprint::StateType::integer;
    token.min = 0.0;
    token.max = 63.0;
    s.states = {measure, span, flag, token};
    s.controls = std::move(controls);
    return s;
}

blueprint::Choice choice(const std::string& value, const std::string& label, const std::string& key = {}) {
    blueprint::Choice c;
    c.value = value;
    c.label = label;
    if (!key.empty()) c.key = key;
    c.table = true;
    return c;
}

// A drag from (x0, y) to (x1, y): the press, two moves and the release.
void drag(Ui& ui, float x0, float x1, float y, const std::function<bool()>& draw) {
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(x0, y);
    ui.frame([&] { draw(); });
    io.AddMouseButtonEvent(0, true);
    ui.frame([&] { draw(); });
    io.AddMousePosEvent((x0 + x1) * 0.5f, y);
    ui.frame([&] { draw(); });
    io.AddMousePosEvent(x1, y);
    ui.frame([&] { draw(); });
    io.AddMouseButtonEvent(0, false);
    ui.frame([&] { draw(); });
    ui.frame([&] { draw(); });
}

// A key pressed and released, with the frame of each drawing `draw`.
void press(Ui& ui, ImGuiKey key, const std::function<void()>& draw) {
    ImGuiIO& io = ImGui::GetIO();
    io.AddKeyEvent(key, true);
    ui.frame(draw);
    io.AddKeyEvent(key, false);
    ui.frame(draw);
}

std::vector<cb::Event> of_kind(const Recorder& rec, cb::EventKind kind) {
    std::vector<cb::Event> out;
    for (const auto& e : rec.events)
        if (e.kind == kind) out.push_back(e);
    return out;
}

}  // namespace

TEST_CASE("blueprint controls: a range drags its nearer grab, keeps the session's value and pushes one event") {
    Ui ui;
    Recorder rec;
    blueprint::Control win = make("win", blueprint::ControlKind::range, "value");
    win.options.min = 0.0;
    win.options.max = 100.0;
    win.options.step = 1.0;
    win.options.value_other = json::array({20.0, 60.0});
    blueprint::Control span = make("span", blueprint::ControlKind::range, "state:span");
    const blueprint::Blueprint sp = instrument_blueprint({win, span});
    cb::ValueStore values;
    values.reset(sp);
    BlueprintLiveHost host{&rec, nullptr, &values, nullptr, &sp};
    const BlueprintLook look;
    // The high grab is nearer the right end of the track; a drag there takes it to the top.
    drag(ui, 380, 399, 15, [&] { return caliper_host::draw_blueprint_control(win, kRow, look, host); });
    const json v = values.control_value("win");
    REQUIRE(v.is_array());
    CHECK(v[0].get<double>() == 20.0);
    CHECK(v[1].get<double>() >= 95.0);
    REQUIRE(rec.events.size() == 1);
    CHECK(rec.events[0].kind == cb::EventKind::control);
    CHECK(rec.events[0].fields["value"] == v);

    // Bound to a state: one control event and one state event, whose previous
    // value is the value before the drag.
    rec.events.clear();
    drag(ui, 380, 399, 15, [&] { return caliper_host::draw_blueprint_control(span, kRow, look, host); });
    const auto states = of_kind(rec, cb::EventKind::state);
    REQUIRE(states.size() == 1);
    CHECK(states[0].fields["previous"] == json::array({20.0, 60.0}));
    CHECK(states[0].fields["writer"] == "span");
    CHECK(of_kind(rec, cb::EventKind::control).size() == 1);
}

TEST_CASE("blueprint controls: a segmented group chooses on a click, and on its key while no text field holds the keyboard") {
    Ui ui;
    Recorder rec;
    blueprint::Control group = make("measure", blueprint::ControlKind::segmented, "state:measure");
    group.options.choices = {choice("norm", "Norm", "n"), choice("mean", "Mean", "m")};
    blueprint::Control note = make("note", blueprint::ControlKind::text, "value");
    const blueprint::Blueprint sp = instrument_blueprint({group, note});
    cb::ValueStore values;
    values.reset(sp);
    BlueprintLiveHost host{&rec, nullptr, &values, nullptr, &sp};
    const BlueprintLook look;
    const ImRect second(0, 40, 400, 70);
    auto draw = [&] {
        caliper_host::handle_instrument_keys(sp, host);
        caliper_host::draw_blueprint_control(group, kRow, look, host);
        return caliper_host::draw_blueprint_control(note, second, look, host);
    };
    // A click on the right button chooses Mean.
    ui.click(390, 15, [&] { draw(); return false; });
    CHECK(values.control_value("measure") == "mean");
    REQUIRE(of_kind(rec, cb::EventKind::state).size() == 1);
    CHECK(of_kind(rec, cb::EventKind::state)[0].fields["writer"] == "measure");
    // The key n chooses Norm; its control event carries the key.
    rec.events.clear();
    press(ui, ImGuiKey_N, [&] { draw(); });
    CHECK(values.control_value("measure") == "norm");
    const auto controls = of_kind(rec, cb::EventKind::control);
    REQUIRE(controls.size() == 1);
    CHECK(controls[0].fields["key"] == "n");
    // While the text field holds the keyboard, m types into it and leaves the group.
    ui.click(300, 55, [&] { draw(); return false; });
    REQUIRE(ImGui::GetIO().WantTextInput);
    press(ui, ImGuiKey_M, [&] { draw(); });
    CHECK(values.control_value("measure") == "norm");
}

TEST_CASE("blueprint controls: a group with multiple turns each choice on and off") {
    Ui ui;
    Recorder rec;
    blueprint::Control layers = make("layers", blueprint::ControlKind::segmented, "value");
    layers.options.multiple = true;
    layers.options.choices = {choice("a", "A"), choice("b", "B"), choice("c", "C")};
    const blueprint::Blueprint sp = instrument_blueprint({layers});
    cb::ValueStore values;
    values.reset(sp);
    BlueprintLiveHost host{&rec, nullptr, &values, nullptr, &sp};
    const BlueprintLook look;
    auto draw = [&] { return caliper_host::draw_blueprint_control(layers, kRow, look, host); };
    CHECK(values.control_value("layers") == json::array());
    ui.click(385, 15, draw);   // C
    ui.click(100, 15, draw);   // A, the first third of the widget
    const json v = values.control_value("layers");
    INFO(v.dump() << " after " << rec.events.size() << " events");
    REQUIRE(v.is_array());
    CHECK(v.size() == 2);
    CHECK(v.back() == "c");   // in the order of the choices
    ui.click(385, 15, draw);   // C off
    CHECK(values.control_value("layers").size() == 1);
    CHECK(of_kind(rec, cb::EventKind::control).size() == 3);
}

TEST_CASE("blueprint controls: a text field applies its text on Return, cut at max_length") {
    Ui ui;
    Recorder rec;
    blueprint::Control note = make("note", blueprint::ControlKind::text, "value");
    note.options.max_length = 5;
    note.options.placeholder = "Label";
    const blueprint::Blueprint sp = instrument_blueprint({note});
    cb::ValueStore values;
    values.reset(sp);
    BlueprintLiveHost host{&rec, nullptr, &values, nullptr, &sp};
    const BlueprintLook look;
    auto draw = [&] { return caliper_host::draw_blueprint_control(note, kRow, look, host); };
    ui.click(300, 15, draw);
    ImGui::GetIO().AddInputCharactersUTF8("layer seven");
    ui.frame([&] { draw(); });
    CHECK(values.control_value("note") == "");   // nothing applies while the person types
    press(ui, ImGuiKey_Enter, [&] { draw(); });
    CHECK(values.control_value("note") == "layer");
    REQUIRE(rec.events.size() == 1);
    CHECK(rec.events[0].fields["value"] == "layer");
}

TEST_CASE("blueprint controls: a picker sets a choice from its menu, and a toggle bound to a state holds a boolean") {
    Ui ui;
    Recorder rec;
    blueprint::Control pick = make("pick", blueprint::ControlKind::picker, "state:measure");
    pick.options.choices = {choice("norm", "Norm"), choice("mean", "Mean")};
    blueprint::Control flag = make("flag", blueprint::ControlKind::toggle, "state:flag");
    const blueprint::Blueprint sp = instrument_blueprint({pick, flag});
    cb::ValueStore values;
    values.reset(sp);
    BlueprintLiveHost host{&rec, nullptr, &values, nullptr, &sp};
    const BlueprintLook look;
    auto draw = [&] { return caliper_host::draw_blueprint_control(pick, kRow, look, host); };
    ui.click(300, 15, draw);   // opens the menu below the row
    ui.click(300, 57, draw);   // the second item
    CHECK(values.control_value("pick") == "mean");
    CHECK(of_kind(rec, cb::EventKind::state).size() == 1);
    // The toggle: a click turns the boolean state on.
    rec.events.clear();
    ui.click(200, 15, [&] { return caliper_host::draw_blueprint_control(flag, kRow, look, host); });
    CHECK(values.control_value("flag") == true);
    CHECK(of_kind(rec, cb::EventKind::state).size() == 1);
}

TEST_CASE("blueprint controls: a pick records its fields in the session and writes the panel's state") {
    blueprint::Blueprint sp = instrument_blueprint({});
    blueprint::Panel world;
    world.id = "world";
    world.primitive = blueprint::Primitive::scene;
    world.options.select = blueprint::StateWrite{"token", "column", std::string("terrain")};
    sp.panels.push_back(world);
    cb::ValueStore values;
    values.reset(sp);
    Recorder rec;
    BlueprintLiveHost host{&rec, nullptr, &values, nullptr, &sp};
    cb::Event pick;
    pick.kind = cb::EventKind::pick;
    pick.panel = "world";
    pick.fields = json{{"entity", "terrain"}, {"fields", {{"entity", "terrain"}, {"row", 3}, {"column", 7}}}};
    caliper_host::record_blueprint_pick("world", pick, host);
    blueprint::Reference token;
    token.target = "token";
    CHECK(values.value(token) == 7);
    REQUIRE(values.last_pick("world"));
    CHECK(values.last_pick("world")->row == std::optional<std::int64_t>(3));
    REQUIRE(rec.events.size() == 1);
    CHECK(rec.events[0].kind == cb::EventKind::state);
    // A pick on another entity writes nothing.
    pick.fields = json{{"entity", "loss"}, {"index", 2}};
    caliper_host::record_blueprint_pick("world", pick, host);
    CHECK(values.value(token) == 7);
}

TEST_CASE("blueprint controls: the single keys of the app's views are reserved shortcuts") {
    // The live views use F (fit the camera) and U (turn the up axis) without a
    // modifier (src/host/live/live_views_draw.cpp); the transport takes Space,
    // the arrows, Home and End, which the grammar of a shortcut never reaches.
    const std::string head = "caliper_blueprint = 3\n[instrument]\nid = \"a\"\n[[state]]\nid = \"m\"\ntype = \"text\"\n"
                             "choices = [\"x\", \"y\"]\n[[control]]\nid = \"g\"\nkind = \"segmented\"\n"
                             "bind = \"state:m\"\noptions = { choices = [{ value = \"x\", key = \"";
    for (const char* key : {"f", "u", "shift+f", "shift+u"}) {
        CAPTURE(key);
        const auto report = cb::blueprint::check_toml(head + key + "\" }, { value = \"y\", key = \"y\" }] }\n");
        bool reserved = false;
        for (const auto& d : report.diagnostics) reserved = reserved || d.code == "blueprint.reserved_shortcut";
        CHECK(reserved);
    }
    const auto free = cb::blueprint::check_toml(head + "n\" }, { value = \"y\", key = \"m\" }] }\n");
    for (const auto& d : free.diagnostics) CHECK(d.code != "blueprint.reserved_shortcut");
}

TEST_SUITE("gpu") {
TEST_CASE("blueprint controls: a range, a picker, a text field, a segmented group and a readout in the house look") {
    caliper_host::BlueprintOffscreen* c = blueprint_test::canvas();
    if (!c) return;
    Recorder rec;
    blueprint::Control win = make("window", blueprint::ControlKind::range, "value");
    win.title = "Steps";
    win.options.min = 0.0;
    win.options.max = 3000.0;
    win.options.value_other = json::array({952.0, 3000.0});
    blueprint::Control cmap = make("cmap", blueprint::ControlKind::picker, "value");
    cmap.title = "Colormap";
    cmap.options.choices = {choice("viridis", "Viridis"), choice("magma", "Magma")};
    blueprint::Control note = make("note", blueprint::ControlKind::text, "value");
    note.title = "Note";
    note.options.placeholder = "A label for this run";
    blueprint::Control measure = make("measure", blueprint::ControlKind::segmented, "state:measure");
    measure.title = "Measure";
    measure.options.choices = {choice("norm", "Norm", "n"), choice("mean", "Mean", "m")};
    blueprint::Control now = make("now", blueprint::ControlKind::readout, "");
    now.title = "Now";
    blueprint::BoundText text;
    text.format = "Step {step:,d}  Token {token:d}";
    blueprint::Reference step;
    step.target = "cursor";
    step.field = "step";
    blueprint::Reference token;
    token.target = "token";
    text.fields = {{"step", step}, {"token", token}};
    now.options.bound_text = text;
    const blueprint::Blueprint sp = instrument_blueprint({win, cmap, note, measure, now});
    cb::ValueStore values;
    values.reset(sp);
    BlueprintLiveHost host{&rec, nullptr, &values, nullptr, &sp};
    const BlueprintLook look = c->look();
    const float row = caliper_host::blueprint_control_height(win, look);
    const std::vector<const blueprint::Control*> rows = {&win, &cmap, &note, &measure, &now};
    const int w = 560, h = (int)(row * rows.size());
    const blueprint_test::Image img = blueprint_test::render(w, h, [&](const ImRect& area) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const float y = area.Min.y + row * (float)i;
            caliper_host::draw_blueprint_control(*rows[i], ImRect(ImVec2(area.Min.x, y), ImVec2(area.Max.x, y + row)), look,
                                            host);
        }
    });
    REQUIRE(img.w == w);
    if (const char* dir = std::getenv("CALIPER_BLUEPRINT_TEST_DUMP"); dir && *dir)
        caliper_host::export_write_png_atomic(std::string(dir) + "/controls-instrument.png", img.px.data(),
                                              (uint32_t)w, (uint32_t)h);
    const int r = (int)row;
    // The range's span [952, 3000] fills the right two thirds of its track in the accent colour.
    const auto span = img.count(blueprint_test::near(look.accent, 8), 0, 0, w, r);
    REQUIRE(span.n > 0);
    CHECK(span.cx > 0.55 * w);
    // The segmented group's first button (Norm, on) is filled with the accent colour, the second is not.
    const auto on = img.count(blueprint_test::near(look.accent, 8), 0, 3 * r, w, 4 * r);
    REQUIRE(on.n > 0);
    CHECK(on.cx < 0.75 * w);
    // Each row draws its title in bright text.
    for (int i = 0; i < (int)rows.size(); ++i) {
        CAPTURE(i);
        CHECK(img.count(blueprint_test::bright, 0, i * r, w / 3, (i + 1) * r).n > 0);
    }
    CHECK(rec.events.empty());   // drawing alone sends nothing
}
TEST_CASE("blueprint controls: texts wider than a narrow row end in an ellipsis in the house look") {
    caliper_host::BlueprintOffscreen* c = blueprint_test::canvas();
    if (!c) return;
    Recorder rec;
    blueprint::Control now = make("now", blueprint::ControlKind::readout, "");
    now.title = "Loss";
    blueprint::BoundText text;
    text.format = "Loss 2.3071 at step 1,024 of the run, averaged over the last 64 batches";
    now.options.bound_text = text;
    blueprint::Control measure = make("measure", blueprint::ControlKind::segmented, "state:measure");
    measure.title = "Measure";
    measure.options.choices = {choice("norm", "Mean absolute activation"), choice("mean", "Signed mean")};
    blueprint::Control win = make("window", blueprint::ControlKind::range, "value");
    win.title = "Window of training steps";
    win.options.min = 0.0;
    win.options.max = 3000000.0;
    win.options.value_other = json::array({952113.0, 2999871.0});
    const blueprint::Blueprint sp = instrument_blueprint({now, measure, win});
    cb::ValueStore values;
    values.reset(sp);
    BlueprintLiveHost host{&rec, nullptr, &values, nullptr, &sp};
    const BlueprintLook look = c->look();
    const float row = caliper_host::blueprint_control_height(now, look);
    const std::vector<const blueprint::Control*> rows = {&now, &measure, &win};
    const int w = 300, h = (int)(row * rows.size());
    const blueprint_test::Image img = blueprint_test::render(w, h, [&](const ImRect& area) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const float y = area.Min.y + row * (float)i;
            caliper_host::draw_blueprint_control(*rows[i], ImRect(ImVec2(area.Min.x, y), ImVec2(area.Max.x, y + row)), look,
                                            host);
        }
    });
    REQUIRE(img.w == w);
    if (const char* dir = std::getenv("CALIPER_BLUEPRINT_TEST_DUMP"); dir && *dir)
        caliper_host::export_write_png_atomic(std::string(dir) + "/controls-cut-text.png", img.px.data(), (uint32_t)w,
                                              (uint32_t)h);
    // The readout's text reaches into the row's right part and stops before its edge.
    const int r = (int)row;
    CHECK(img.count(blueprint_test::bright, w / 2, 0, w - 8, r).n > 0);
    CHECK(img.count(blueprint_test::bright, w - 4, 0, w, r).n == 0);
    CHECK(rec.events.empty());
}
}  // TEST_SUITE("gpu")

TEST_CASE("blueprint controls: a text parameter sends UTF-8 on Return") {
    Ui ui;
    Recorder rec;
    FakeRun run;
    run.run = training();
    cb::RunParam prompt;
    prompt.name = "prompt"; prompt.type = "text"; prompt.value = "";
    run.run.params.push_back(prompt);
    auto control = make("prompt", blueprint::ControlKind::text, "param:prompt");
    const auto sp = instrument_blueprint({control});
    cb::ValueStore values;
    values.reset(sp);
    BlueprintLiveHost host{&rec, &run, &values, nullptr, &sp};
    const BlueprintLook look;
    auto draw = [&] { return caliper_host::draw_blueprint_control(control, kRow, look, host); };
    ui.click(300, 15, draw);
    ImGui::GetIO().AddInputCharactersUTF8("A café");
    ui.frame([&] { draw(); });
    CHECK(run.sent.empty());
    press(ui, ImGuiKey_Enter, [&] { draw(); });
    REQUIRE(run.sent.size() == 1);
    CHECK(run.sent[0] == std::make_pair(std::string("set prompt"), json("A café")));
    REQUIRE(rec.events.size() == 1);
    CHECK(rec.events[0].fields["value"] == "A café");
}

TEST_CASE("blueprint controls: a text parameter preserves a long current value") {
    Ui ui;
    Recorder rec;
    FakeRun run;
    run.run = training();
    std::string text;
    for (unsigned i = 0; i < 2048; ++i) text += "\xc3\xa9";
    cb::RunParam prompt;
    prompt.name = "prompt"; prompt.type = "text"; prompt.value = text;
    run.run.params.push_back(prompt);
    auto control = make("long_prompt", blueprint::ControlKind::text, "param:prompt");
    SUBCASE("default bound") {}
    SUBCASE("explicit smaller bound") { control.options.max_length = 1024; }
    SUBCASE("existing multiline value") {
        text = "first line\nsecond line";
        run.run.params.back().value = text;
    }
    const auto sp = instrument_blueprint({control});
    cb::ValueStore values;
    values.reset(sp);
    BlueprintLiveHost host{&rec, &run, &values, nullptr, &sp};
    const BlueprintLook look;
    auto draw = [&] { return caliper_host::draw_blueprint_control(control, kRow, look, host); };
    ui.click(300, 15, draw);
    press(ui, ImGuiKey_Enter, [&] { draw(); });
    CHECK(run.sent.empty());
    CHECK(rec.events.empty());
    CHECK(run.run.params.back().value == text);
}

TEST_CASE("blueprint controls: an oversized parameter edit is refused without a truncated send") {
    Ui ui;
    Recorder rec;
    FakeRun run;
    run.run = training();
    cb::RunParam prompt;
    prompt.name = "prompt"; prompt.type = "text"; prompt.value = "";
    run.run.params.push_back(prompt);
    auto control = make("oversized_prompt", blueprint::ControlKind::text, "param:prompt");
    std::size_t limit = 4096;
    SUBCASE("protocol limit on Return") {}
    SUBCASE("protocol limit with a larger option") { control.options.max_length = 8192; }
    SUBCASE("smaller limit on focus loss") { limit = 32; control.options.max_length = limit; }
    const auto sp = instrument_blueprint({control});
    cb::ValueStore values;
    values.reset(sp);
    BlueprintLiveHost host{&rec, &run, &values, nullptr, &sp};
    const BlueprintLook look;
    auto draw = [&] { return caliper_host::draw_blueprint_control(control, kRow, look, host); };
    ui.click(300, 15, draw);
    ImGui::GetIO().AddInputCharactersUTF8(std::string(limit + 1, 'a').c_str());
    ui.frame([&] { draw(); });
    if (limit == 4096) press(ui, ImGuiKey_Enter, [&] { draw(); });
    ui.click(500, 100, draw);
    CHECK(run.sent.empty());
    CHECK(rec.events.empty());
    CHECK(run.run.params.back().value == "");
    ui.click(230, 15, draw);
    const auto& input = ImGui::GetCurrentContext()->InputTextState;
    REQUIRE(input.TextA.Data);
    CHECK(std::string(input.TextA.Data) == std::string(limit + 1, 'a'));
    press(ui, ImGuiKey_End, [&] { draw(); });
    press(ui, ImGuiKey_Backspace, [&] { draw(); });
    press(ui, ImGuiKey_Enter, [&] { draw(); });
    REQUIRE(run.sent.size() == 1);
    CHECK(run.sent.back().second == std::string(limit, 'a'));
    CHECK(rec.events.size() == 1);
}

TEST_CASE("blueprint controls: text drafts survive refusals and wait for producer confirmation") {
    Ui ui;
    Recorder rec;
    FakeRun run;
    run.run = training();
    cb::RunParam prompt;
    prompt.name = "prompt"; prompt.type = "text"; prompt.value = "";
    run.run.params.push_back(prompt);
    auto control = make("refused_prompt", blueprint::ControlKind::text, "param:prompt");
    BlueprintLiveHost host{&rec, &run};
    const BlueprintLook look;
    auto draw = [&] { return caliper_host::draw_blueprint_control(control, kRow, look, host); };
    bool asynchronous = false;
    SUBCASE("local refusal on Return") {}
    SUBCASE("producer refusal after focus loss") { asynchronous = true; }
    if (!asynchronous) run.set_error = cb::Error("run.refused", "The request queue is full.");
    ui.click(180, 15, draw);
    ImGui::GetIO().AddInputCharactersUTF8("A caf\xc3\xa9");
    ui.frame([&] { draw(); });
    if (asynchronous) ui.click(500, 100, draw);
    else press(ui, ImGuiKey_Enter, [&] { draw(); });
    REQUIRE(run.sent.size() == 1);
    if (asynchronous) run.producer_error = "The producer refused the prompt.";
    ui.click(500, 100, draw);
    ImGui::GetIO().AddMousePosEvent(380, 15);
    ui.frame([&] { draw(); });
    ui.frame([&] {
        draw();
        const auto* tooltip = ImGui::FindWindowByName("##Tooltip_00");
        CHECK((tooltip && tooltip->Active));
    });
    run.run.params.back().value = "A caf\xc3\xa9";
    ui.frame([&] { draw(); });
    run.run.params.back().value = "background";
    ui.frame([&] { draw(); });
    ui.click(180, 15, draw);
    REQUIRE(ImGui::GetCurrentContext()->InputTextState.TextA.Data);
    CHECK(std::string(ImGui::GetCurrentContext()->InputTextState.TextA.Data) == "A caf\xc3\xa9");
    CHECK(rec.events.size() == (asynchronous ? 1 : 0));
    run.set_error = {};
    press(ui, ImGuiKey_Enter, [&] { draw(); });
    REQUIRE(run.sent.size() == 2);
    CHECK(run.sent.back().second == "A caf\xc3\xa9");
    ui.click(500, 100, draw);
    ui.click(180, 15, draw);
    press(ui, ImGuiKey_Enter, [&] { draw(); });
    CHECK(run.sent.size() == 2);
    CHECK(rec.events.size() == (asynchronous ? 2 : 1));
    ui.click(500, 100, draw);
    run.run.params.back().pending = "A caf\xc3\xa9";
    ui.frame([&] { draw(); });
    run.run.params.back().pending = nullptr;
    run.run.params.back().value = "accepted then changed";
    ui.frame([&] { draw(); });
    ui.click(180, 15, draw);
    REQUIRE(ImGui::GetCurrentContext()->InputTextState.TextA.Data);
    CHECK(std::string(ImGui::GetCurrentContext()->InputTextState.TextA.Data) == "accepted then changed");
    ImGui::GetCurrentContext()->InputTextState.SelectAll();
    ImGui::GetIO().AddInputCharactersUTF8("A caf\xc3\xa9");
    ui.frame([&] { draw(); });
    press(ui, ImGuiKey_Enter, [&] { draw(); });
    REQUIRE(run.sent.size() == 3);
    CHECK(run.sent.back().second == "A caf\xc3\xa9");
}

TEST_CASE("blueprint controls: session teardown discards an active text draft") {
    Ui ui;
    FakeRun run;
    run.run = training();
    cb::RunParam prompt;
    prompt.name = "prompt"; prompt.type = "text"; prompt.value = "";
    run.run.params.push_back(prompt);
    auto control = make("session_prompt", blueprint::ControlKind::text, "param:prompt");
    BlueprintLiveHost host{nullptr, &run};
    const BlueprintLook look;
    auto draw = [&] { return caliper_host::draw_blueprint_control(control, kRow, look, host); };
    ui.click(180, 15, draw);
    ImGui::GetIO().AddInputCharactersUTF8("old draft");
    ui.frame([&] { draw(); });
    SUBCASE("source identity") { run.session = "second"; }
    SUBCASE("detach") {
        run.run.attached = false;
        ui.frame([&] { draw(); });
        run.run.attached = true;
    }
    run.run.params.back().value = "new prompt";
    ui.frame([&] { draw(); });
    press(ui, ImGuiKey_Enter, [&] { draw(); });
    ui.click(500, 100, draw);
    CHECK(run.sent.empty());
    ui.click(180, 15, draw);
    REQUIRE(ImGui::GetCurrentContext()->InputTextState.TextA.Data);
    CHECK(std::string(ImGui::GetCurrentContext()->InputTextState.TextA.Data) == "new prompt");
}

TEST_CASE("blueprint controls: a text context survives until process exit") {
    struct RestoreContext {
        ImGuiContext* previous = ImGui::GetCurrentContext();
        ~RestoreContext() { ImGui::SetCurrentContext(previous); }
    } restore;
    exit_ui = std::make_unique<Ui>();
    FakeRun run;
    run.run = training();
    cb::RunParam prompt;
    prompt.name = "prompt";
    prompt.type = "text";
    prompt.value = "";
    run.run.params.push_back(prompt);
    auto control = make("exit_prompt", blueprint::ControlKind::text, "param:prompt");
    control.options.max_length = 4;
    BlueprintLiveHost host{nullptr, &run};
    const BlueprintLook look;
    auto draw = [&] { return caliper_host::draw_blueprint_control(control, kRow, look, host); };
    exit_ui->click(180, 15, draw);
    ImGui::GetIO().AddInputCharactersUTF8("retained draft");
    exit_ui->frame([&] { draw(); });
    press(*exit_ui, ImGuiKey_Enter, [&] { draw(); });
    CHECK(run.sent.empty());
    REQUIRE(exit_ui->ctx->InputTextState.TextA.Data);
    CHECK(std::string(exit_ui->ctx->InputTextState.TextA.Data) == "retained draft");
    // The process exit status covers shutdown after all test cases finish.
    // The draft must also release without access to the run or host.
}

TEST_CASE("blueprint controls: context destruction releases isolated text drafts") {
    ImGuiAllocations allocations;
    FakeRun run;
    run.run = training();
    cb::RunParam prompt;
    prompt.name = "prompt";
    prompt.type = "text";
    prompt.value = "base";
    run.run.params.push_back(prompt);
    auto control = make("context_prompt", blueprint::ControlKind::text, "param:prompt");
    control.options.max_length = 4;
    BlueprintLiveHost host{nullptr, &run};
    const BlueprintLook look;
    auto draw = [&] { return caliper_host::draw_blueprint_control(control, kRow, look, host); };
    auto draft = [&](Ui& ui, const char* text) {
        ui.click(180, 15, draw);
        auto& input = ui.ctx->InputTextState;
        REQUIRE(input.TextA.Data);
        CHECK(std::string(input.TextA.Data) == "base");
        input.SelectAll();
        ImGui::GetIO().AddInputCharactersUTF8(text);
        ui.frame([&] { draw(); });
        press(ui, ImGuiKey_Enter, [&] { draw(); });
        ui.click(500, 100, draw);
    };
    {
        auto first = std::make_unique<Ui>();
        draft(*first, "first draft");
        auto second = std::make_unique<Ui>();
        draft(*second, "second draft");
        Ui* survivor = nullptr;
        std::string expected;
        SUBCASE("first context closes first") {
            first.reset();
            survivor = second.get();
            expected = "second draft";
        }
        SUBCASE("second context closes first") {
            second.reset();
            survivor = first.get();
            expected = "first draft";
        }
        REQUIRE(survivor);
        survivor->click(180, 15, draw);
        REQUIRE(survivor->ctx->InputTextState.TextA.Data);
        CHECK(std::string(survivor->ctx->InputTextState.TextA.Data) == expected);
        CHECK(run.sent.empty());
    }
    CHECK(allocations.live == 0);
    // A new context starts with the producer value after both drafts close.
    {
        Ui fresh;
        fresh.click(180, 15, draw);
        REQUIRE(fresh.ctx->InputTextState.TextA.Data);
        CHECK(std::string(fresh.ctx->InputTextState.TextA.Data) == "base");
    }
    CHECK(allocations.live == 0);
}
