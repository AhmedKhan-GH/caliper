// test_node_editor.cpp: Step 1 tests for the M19 Node Editor —
// feature gate, Blueprint v4 graph projection on all five MNIST instruments
// and v4 fixtures, all eight edge mechanisms, deterministic column layout,
// x.node_editor saved coordinate overrides, and headless ImGui rendering with
// item_rect() registration and node-click focus sync.
#include "builder/builder_pane.h"
#include "builder/node_editor_draw.h"
#include "builder/node_editor_edit.h"
#include "builder/node_editor_layout.h"
#include "builder/node_editor_model.h"

#include "blueprint_runtime/blueprint_runtime.h"
#include "env_gen.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/blueprint/validate.h>
#include <caliper_builder/catalog/catalog.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/session.h>

#include <doctest/doctest.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <imnodes_internal.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace caliper_host;
namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
using nlohmann::json;

namespace {

std::string read_file_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot open " << path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

blueprint::Blueprint parse_file(const std::string& path) {
    const auto parsed = blueprint::parse_toml(read_file_text(path));
    INFO("file: " << path);
    for (const auto& d : parsed.diagnostics) INFO("diag: " << d.code << " " << d.message << " at " << d.path);
    REQUIRE(parsed.ok());
    return parsed.blueprint;
}

std::string mnist_path(const std::string& name) {
    return std::string(CALIPER_MNIST_INSTRUMENTS) + "/" + name + "/" + name + ".blueprint.toml";
}

std::string fixture_path(const std::string& file) {
    return std::string(CALIPER_BLUEPRINT_FIXTURES) + "/" + file;
}

void check_no_overlaps(const NodeGraphLayout& layout, const std::string& label) {
    INFO("layout check: " << label << " (" << layout.placements.size() << " nodes)");
    for (size_t i = 0; i < layout.placements.size(); ++i) {
        const auto& a = layout.placements[i];
        CHECK(std::isfinite(a.x));
        CHECK(std::isfinite(a.y));
        CHECK(a.width > 0.0f);
        CHECK(a.height > 0.0f);
        for (size_t j = i + 1; j < layout.placements.size(); ++j) {
            const auto& b = layout.placements[j];
            const bool overlap =
                a.x < b.x + b.width && a.x + a.width > b.x && a.y < b.y + b.height && a.y + a.height > b.y;
            INFO("pair: " << a.key << " [" << a.x << "," << a.y << " " << a.width << "x" << a.height << "] vs "
                          << b.key << " [" << b.x << "," << b.y << " " << b.width << "x" << b.height << "]");
            CHECK_FALSE(overlap);
        }
    }
}

void check_unique_imnodes_ids(const NodeGraphModel& g) {
    std::set<int> ids;
    for (const auto& n : g.nodes) {
        CHECK(n.imnodes_id > 0);
        CHECK(ids.insert(n.imnodes_id).second);
        CHECK(n.static_attr_id > 0);
        CHECK(ids.insert(n.static_attr_id).second);
        for (const auto& p : n.inputs) {
            CHECK(p.imnodes_id > 0);
            CHECK(ids.insert(p.imnodes_id).second);
        }
        for (const auto& p : n.outputs) {
            CHECK(p.imnodes_id > 0);
            CHECK(ids.insert(p.imnodes_id).second);
        }
    }
    for (const auto& e : g.edges) {
        CHECK(e.imnodes_id > 0);
        CHECK(ids.insert(e.imnodes_id).second);
        CHECK(e.from_pin_id > 0);
        CHECK(e.to_pin_id > 0);
    }
}

// Minimal read-only in-memory BuilderPort for headless BuilderPane tests.
class ReadOnlyMemoryPort : public BuilderPort {
public:
    explicit ReadOnlyMemoryPort(blueprint::Blueprint bp, std::string id = "test") {
        set_blueprint(std::move(bp), std::move(id));
    }

    void set_blueprint(blueprint::Blueprint bp, std::string id) {
        cb::OpenBlueprint ob;
        ob.id = std::move(id);
        ob.blueprint = std::move(bp);
        ob.text = blueprint::to_toml(ob.blueprint);
        ob.dirty = false;
        open_ = std::move(ob);
        ++version_;
    }

    void set_piece_list(json result) {
        piece_list_result_ = std::move(result);
        ++version_;
    }

    cb::CommandResult run(cb::CommandInvocation inv) override {
        if (inv.name == "catalog.list") {
            cb::CommandResult r;
            r.ok = true;
            r.result = {{"entries", json::array()}, {"truncated", false}};
            return r;
        }
        ++mutating_calls;
        cb::CommandResult r;
        r.ok = false;
        r.error = cb::Error("test.readonly", "Read-only port refused command " + inv.name, "");
        return r;
    }

    std::future<cb::CommandResult> submit(cb::CommandInvocation inv) override {
        std::promise<cb::CommandResult> p;
        cb::CommandResult r;
        if (inv.name == "piece.list") {
            r.ok = true;
            r.result = piece_list_result_;
        } else {
            ++mutating_calls;
            r.ok = false;
            r.error = cb::Error("test.readonly", "Read-only port refused submit " + inv.name, "");
        }
        p.set_value(std::move(r));
        return p.get_future();
    }

    std::optional<cb::OpenBlueprint> open_blueprint() const override { return open_; }
    blueprint::SourceResolver resolver() const override { return {}; }
    uint64_t catalog_revision() const override { return 1; }
    uint64_t version() const override { return version_; }
    bool can_undo() const override { return false; }
    bool can_redo() const override { return false; }

    int mutating_calls = 0;

private:
    std::optional<cb::OpenBlueprint> open_;
    json piece_list_result_ = {{"pieces", json::array()}};
    uint64_t version_ = 1;
};

struct ScopedEnvVar {
    std::string name;
    std::optional<std::string> prev;

    explicit ScopedEnvVar(std::string n, std::optional<std::string> val) : name(std::move(n)) {
        if (const char* cur = std::getenv(name.c_str())) prev = std::string(cur);
        if (val) setenv(name.c_str(), val->c_str(), 1);
        else unsetenv(name.c_str());
    }
    ~ScopedEnvVar() {
        if (prev) setenv(name.c_str(), prev->c_str(), 1);
        else unsetenv(name.c_str());
    }
};

// Headless Dear ImGui frame driver (no GPU backend required).
struct HeadlessImGui {
    ImGuiContext* ctx = nullptr;
    ImGuiContext* prev = nullptr;
    BlueprintLook look;
    BlueprintTextures textures;
    std::unique_ptr<BlueprintRuntime> runtime;

    HeadlessImGui(float w = 1440.0f, float h = 900.0f) {
        prev = ImGui::GetCurrentContext();
        ctx = ImGui::CreateContext();
        ImGui::SetCurrentContext(ctx);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = ImVec2(w, h);
        io.DeltaTime = 1.0f / 60.0f;
        io.Fonts->AddFontDefault();
        unsigned char* pixels = nullptr;
        int fw = 0, fh = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &fw, &fh);
        look.ui = io.Fonts->Fonts[0];
        look.mono = io.Fonts->Fonts[0];
        runtime = std::make_unique<BlueprintRuntime>(textures);
    }

    ~HeadlessImGui() {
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
        ImGui::Begin("##headless_builder_pane", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoScrollWithMouse);
        pane.draw(area, *runtime, look);
        ImGui::End();
        ImGui::Render();
    }

    void click_point(BuilderPane& pane, float x, float y) {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(x, y);
        draw_frame(pane);
        io.AddMouseButtonEvent(0, true);
        draw_frame(pane);
        io.AddMouseButtonEvent(0, false);
        draw_frame(pane);
    }
};

}  // namespace

TEST_CASE("node_editor: Graph is available in Build mode by default") {
    ScopedEnvVar unset_gate(caliper_env::kNodeEditor, std::nullopt);
    const blueprint::Blueprint bp = parse_file(mnist_path("class_separation"));
    BuilderPane pane(std::make_unique<ReadOnlyMemoryPort>(bp));
    HeadlessImGui ui;
    BlueprintRect button, graph_canvas;

    CHECK(pane.node_editor_enabled());
    CHECK_FALSE(pane.build_mode());
    CHECK_FALSE(pane.graph_mode());
    ui.draw_frame(pane);
    CHECK_FALSE(pane.item_rect("bar:graph", &button));

    pane.set_build_mode(true);
    ui.draw_frame(pane);
    CHECK_FALSE(pane.graph_mode());
    CHECK_FALSE(pane.item_rect("graph:canvas", &graph_canvas));
    CHECK(pane.item_rect("bar:canvas", &button));
    REQUIRE(pane.item_rect("bar:graph", &button));

    ui.click_point(pane, button.x + button.w * 0.5f, button.y + button.h * 0.5f);
    CHECK(pane.graph_mode());
    CHECK(pane.item_rect("graph:canvas", &graph_canvas));
    CHECK(pane.sent().empty());
}

TEST_CASE("node_editor: explicit CALIPER_NODE_EDITOR gate and option precedence") {
    const blueprint::Blueprint bp = parse_file(mnist_path("class_separation"));

    {
        ScopedEnvVar off_gate(caliper_env::kNodeEditor, "0");
        auto port = std::make_unique<ReadOnlyMemoryPort>(bp);
        auto* raw = port.get();
        BuilderPane pane(std::move(port));
        pane.set_build_mode(true);

        CHECK_FALSE(pane.node_editor_enabled());
        CHECK_FALSE(pane.graph_mode());
        pane.set_graph_mode(true);
        CHECK_FALSE(pane.graph_mode());

        HeadlessImGui ui;
        ui.draw_frame(pane);
        BlueprintRect r;
        CHECK_FALSE(pane.item_rect("bar:graph", &r));
        CHECK_FALSE(pane.item_rect("bar:canvas", &r));
        CHECK_FALSE(pane.item_rect("graph:canvas", &r));

        // Pressing Cmd/Ctrl+G does nothing when disabled.
        ImGuiIO& io = ImGui::GetIO();
        const ImGuiKey mod = io.ConfigMacOSXBehaviors ? ImGuiMod_Super : ImGuiMod_Ctrl;
        io.AddKeyEvent(mod, true);
        io.AddKeyEvent(ImGuiKey_G, true);
        ui.draw_frame(pane, true);
        io.AddKeyEvent(ImGuiKey_G, false);
        io.AddKeyEvent(mod, false);
        ui.draw_frame(pane, true);
        CHECK_FALSE(pane.graph_mode());
        CHECK(pane.sent().empty());
        CHECK(raw->mutating_calls == 0);
    }

    {
        ScopedEnvVar off_gate(caliper_env::kNodeEditor, "0");
        BuilderPane::Options opts;
        opts.node_editor = true;
        BuilderPane pane(std::make_unique<ReadOnlyMemoryPort>(bp), opts);
        CHECK(pane.node_editor_enabled());
    }

    {
        ScopedEnvVar on_gate(caliper_env::kNodeEditor, "1");
        BuilderPane pane(std::make_unique<ReadOnlyMemoryPort>(bp));
        CHECK(pane.node_editor_enabled());
        pane.set_graph_mode(true);
        CHECK(pane.graph_mode());

        BuilderPane::Options opts;
        opts.node_editor = false;
        BuilderPane disabled_pane(std::make_unique<ReadOnlyMemoryPort>(bp), opts);
        CHECK_FALSE(disabled_pane.node_editor_enabled());
    }
}

TEST_CASE("node_editor: enabled gate buttons and Cmd/Ctrl+G shortcut") {
    const blueprint::Blueprint bp = parse_file(mnist_path("class_separation"));
    BuilderPane::Options opts;
    opts.node_editor = true;
    BuilderPane pane(std::make_unique<ReadOnlyMemoryPort>(bp), opts);
    pane.set_build_mode(true);

    CHECK(pane.node_editor_enabled());
    CHECK_FALSE(pane.graph_mode());

    HeadlessImGui ui;
    ui.draw_frame(pane);
    BlueprintRect canvas_btn, graph_btn;
    REQUIRE(pane.item_rect("bar:canvas", &canvas_btn));
    REQUIRE(pane.item_rect("bar:graph", &graph_btn));
    CHECK(canvas_btn.w > 10.0f);
    CHECK(graph_btn.w > 10.0f);

    // Toggle via Cmd/Ctrl+G in Build mode.
    ImGuiIO& io = ImGui::GetIO();
    const ImGuiKey mod = io.ConfigMacOSXBehaviors ? ImGuiMod_Super : ImGuiMod_Ctrl;
    io.AddKeyEvent(mod, true);
    io.AddKeyEvent(ImGuiKey_G, true);
    ui.draw_frame(pane, true);
    CHECK(pane.graph_mode());
    io.AddKeyEvent(ImGuiKey_G, false);
    io.AddKeyEvent(mod, false);
    ui.draw_frame(pane, true);

    // Toggle back via Cmd/Ctrl+G.
    io.AddKeyEvent(mod, true);
    io.AddKeyEvent(ImGuiKey_G, true);
    ui.draw_frame(pane, true);
    CHECK_FALSE(pane.graph_mode());
    io.AddKeyEvent(ImGuiKey_G, false);
    io.AddKeyEvent(mod, false);
    ui.draw_frame(pane, true);
    CHECK(pane.sent().empty());
}

TEST_CASE("node_editor: graph projection and layout on all five MNIST blueprints") {
    // 1. Class Separation
    {
        const auto bp = parse_file(mnist_path("class_separation"));
        const NodeGraphModel g = build_node_graph(bp);
        check_unique_imnodes_ids(g);
        CHECK(g.count_category(NodeCategory::catalog) == 5);
        CHECK(g.count_category(NodeCategory::source) == 11);
        CHECK(g.count_category(NodeCategory::state) == 4);  // 3 declared + state:cursor
        CHECK(g.count_category(NodeCategory::control) == 2);
        CHECK(g.count_category(NodeCategory::piece) == 2);
        CHECK(g.count_category(NodeCategory::panel) == 2);
        CHECK(g.find_node("state:cursor") != nullptr);
        CHECK(g.find_node("state:show_trail") != nullptr);
        CHECK(g.has_edge("catalog:live:probe.class_separation.logits", "out", "source:probe_logits", "in"));
        CHECK(g.has_edge("source:probe_logits", "out", "source:digit_trajectory", "in"));
        CHECK(g.has_edge("state:selected_digit", "value", "source:digit_trajectory", "step[1].index"));
        CHECK(g.has_edge("control:step_transport", "write", "state:cursor", "write"));
        CHECK(g.has_edge("program:class_axes_ui", "ui", "panel:class_projection", "program"));
        CHECK(g.has_edge("source:digit_trajectory", "out", "panel:class_projection", "trajectory"));
        CHECK(g.has_edge("source:loss_history", "out", "panel:digit_inspector", "loss"));
        CHECK(g.has_edge("source:selected_labels", "out", "panel:digit_inspector", "selected_labels"));

        const NodeGraphLayout lay = compute_node_graph_layout(g, bp.x);
        check_no_overlaps(lay, "class_separation");
        // Verify left-to-right column progression on key chain.
        CHECK(lay.find("catalog:live:probe.class_separation.logits")->column < lay.find("source:probe_logits")->column);
        CHECK(lay.find("source:probe_logits")->column < lay.find("source:digit_trajectory")->column);
        CHECK(lay.find("source:digit_trajectory")->column < lay.find("panel:class_projection")->column);
    }

    // 2. Decision Boundary
    {
        const auto bp = parse_file(mnist_path("decision_boundary"));
        const NodeGraphModel g = build_node_graph(bp);
        check_unique_imnodes_ids(g);
        CHECK(g.count_category(NodeCategory::program) == 2);
        CHECK(g.count_category(NodeCategory::piece) == 2);
        CHECK(g.count_category(NodeCategory::panel) == 2);
        CHECK(g.count_edges(EdgeKind::live_bridge) == 2);
        CHECK(g.count_edges(EdgeKind::program_input) == 4);
        CHECK(g.find_node("catalog:live:program.probe_digit_bank") == nullptr);
        CHECK(g.find_node("catalog:live:program.probe_digit_meta") == nullptr);
        CHECK(g.has_edge("catalog:live:probe.images", "out", "program:probe_digit_bank", "images"));
        CHECK(g.has_edge("program:probe_digit_bank", "out", "source:digit_bank", "in"));
        CHECK(g.has_edge("program:probe_digit_meta", "out", "source:digit_meta", "in"));
        CHECK(g.has_edge("source:digit_meta", "out", "source:retained_digit_meta", "in"));
        CHECK(g.has_edge("program:morph_stage_ui", "ui", "panel:morph_stage", "program"));

        const NodeGraphLayout lay = compute_node_graph_layout(g, bp.x);
        check_no_overlaps(lay, "decision_boundary");
        CHECK(lay.find("catalog:live:probe.images")->column < lay.find("program:probe_digit_bank")->column);
        CHECK(lay.find("program:probe_digit_bank")->column < lay.find("source:digit_bank")->column);
        CHECK(lay.find("source:digit_bank")->column < lay.find("panel:morph_stage")->column);
    }

    // 3. Digit Occlusion
    {
        const auto bp = parse_file(mnist_path("digit_occlusion"));
        const NodeGraphModel g = build_node_graph(bp);
        check_unique_imnodes_ids(g);
        CHECK(g.count_category(NodeCategory::program) == 9);
        CHECK(g.count_category(NodeCategory::piece) == 2);
        CHECK(g.count_category(NodeCategory::panel) == 2);
        CHECK(g.count_category(NodeCategory::state) == 29);
        CHECK(g.count_edges(EdgeKind::live_bridge) == 9);
        CHECK(g.find_node("catalog:live:program.probe_images_0") == nullptr);

        const NodeGraphLayout lay = compute_node_graph_layout(g, bp.x);
        check_no_overlaps(lay, "digit_occlusion");
    }

    // 4. Spatial Robustness
    {
        const auto bp = parse_file(mnist_path("spatial_robustness"));
        const NodeGraphModel g = build_node_graph(bp);
        check_unique_imnodes_ids(g);
        CHECK(g.count_category(NodeCategory::program) == 10);
        CHECK(g.count_category(NodeCategory::piece) == 3);
        CHECK(g.count_category(NodeCategory::panel) == 3);
        CHECK(g.count_category(NodeCategory::control) == 2);
        CHECK(g.count_category(NodeCategory::state) == 39);  // 38 declared + state:cursor
        CHECK(g.count_edges(EdgeKind::live_bridge) == 10);
        CHECK(g.count_edges(EdgeKind::source_chain) == 3);
        CHECK(g.has_edge("program:robust_draws", "out", "source:robust_draws", "in"));
        CHECK(g.has_edge("control:step_transport", "write", "state:cursor", "write"));

        const NodeGraphLayout lay = compute_node_graph_layout(g, bp.x);
        check_no_overlaps(lay, "spatial_robustness");
    }

    // 5. Stroke Evidence
    {
        const auto bp = parse_file(mnist_path("stroke_evidence"));
        const NodeGraphModel g = build_node_graph(bp);
        check_unique_imnodes_ids(g);
        CHECK(g.count_category(NodeCategory::catalog) == 12);
        CHECK(g.count_category(NodeCategory::source) == 12);
        CHECK(g.count_category(NodeCategory::state) == 10);
        CHECK(g.count_category(NodeCategory::piece) == 5);
        CHECK(g.count_category(NodeCategory::panel) == 5);
        CHECK(g.count_edges(EdgeKind::program_panel) == 5);
        CHECK(g.has_edge("catalog:live:eval.single.occlusion", "out", "source:eval_reply", "in"));
        CHECK(g.has_edge("source:eval_reply", "out", "panel:evidence", "eval_reply"));
        CHECK(g.has_edge("catalog:live:eval.reply.evidence", "out", "source:eval_reply_legacy", "in"));
        CHECK(g.has_edge("source:eval_reply_legacy", "out", "panel:evidence", "eval_reply_legacy"));

        const NodeGraphLayout lay = compute_node_graph_layout(g, bp.x);
        check_no_overlaps(lay, "stroke_evidence");
    }
}

TEST_CASE("node_editor: graph projection on v4 fixtures") {
    // every-primitive.blueprint.toml
    {
        const auto bp = parse_file(fixture_path("every-primitive.blueprint.toml"));
        const NodeGraphModel g = build_node_graph(bp);
        check_unique_imnodes_ids(g);
        CHECK(g.count_category(NodeCategory::panel) == 9);
        const GraphNode* sql_src = g.find_node("source:q");
        REQUIRE(sql_src != nullptr);
        CHECK(sql_src->find_pin("in", PinDirection::input) == nullptr);
        CHECK_FALSE(sql_src->notes.empty());
        CHECK(g.has_edge("source:acts", "out", "source:probs", "in"));
        CHECK(g.has_edge("source:metrics", ".step", "panel:p2", "x"));
        CHECK(g.has_edge("source:metrics", ".value", "panel:last", "value"));
        check_no_overlaps(compute_node_graph_layout(g, bp.x), "every-primitive");
    }

    // programs.blueprint.toml
    {
        const auto bp = parse_file(fixture_path("programs.blueprint.toml"));
        const NodeGraphModel g = build_node_graph(bp);
        check_unique_imnodes_ids(g);
        CHECK(g.count_category(NodeCategory::program) == 2);
        CHECK(g.count_category(NodeCategory::panel) == 1);
        CHECK(g.has_edge("catalog:live:layers.0.weight", "out", "program:rows", "w"));
        CHECK(g.has_edge("program:rows", "geometry", "panel:world", "program"));
        CHECK(g.has_edge("catalog:live:model", "out", "panel:world", "scene"));
        CHECK(g.find_node("program:image")->find_pin("out", PinDirection::output) != nullptr);
        check_no_overlaps(compute_node_graph_layout(g, bp.x), "programs");
    }

    // ui-piece.blueprint.toml
    {
        const auto bp = parse_file(fixture_path("ui-piece.blueprint.toml"));
        const NodeGraphModel g = build_node_graph(bp);
        check_unique_imnodes_ids(g);
        const GraphNode* piece_node = g.find_node("program:gain_ui");
        REQUIRE(piece_node != nullptr);
        CHECK(piece_node->category == NodeCategory::piece);
        CHECK(piece_node->find_pin("param:scale", PinDirection::input) != nullptr);
        CHECK(g.has_edge("program:gain_ui", "ui", "panel:inspector", "program"));
        CHECK(g.has_edge("source:metrics", ".loss", "panel:inspector", "loss"));
        check_no_overlaps(compute_node_graph_layout(g, bp.x), "ui-piece");
    }

    // dashboard.blueprint.toml
    {
        const auto bp = parse_file(fixture_path("dashboard.blueprint.toml"));
        const NodeGraphModel g = build_node_graph(bp);
        check_unique_imnodes_ids(g);
        CHECK(g.count_category(NodeCategory::catalog) == 2);
        CHECK(g.count_category(NodeCategory::source) == 2);
        CHECK(g.count_category(NodeCategory::panel) == 3);
        const GraphNode* metrics = g.find_node("source:metrics");
        REQUIRE(metrics != nullptr);
        CHECK(metrics->find_pin(".step", PinDirection::output) != nullptr);
        CHECK(metrics->find_pin(".loss", PinDirection::output) != nullptr);
        CHECK(metrics->find_pin(".accuracy", PinDirection::output) != nullptr);
        CHECK(g.has_edge("source:metrics", ".loss", "panel:curves", "y"));
        CHECK(g.has_edge("source:metrics", ".accuracy", "panel:curves", "y"));
        CHECK(g.has_edge("source:attn", "out", "panel:attention", "values"));
        check_no_overlaps(compute_node_graph_layout(g, bp.x), "dashboard");
    }
}

TEST_CASE("node_editor: all eight edge mechanisms, scene entities, and x.node_editor overrides") {
    const std::string toml = R"toml(
caliper_blueprint = 4
x = { node_editor = { version = 1, pos = { "source:raw" = [412.5, 88.0], "panel:scene3d" = [1250.0, 210.0], "bad_entry" = ["nope", 1] } } }

[instrument]
title = "All Mechanisms"

[[source]]
id = "raw"
catalog = "tensor:features"

[[source]]
id = "derived"
from = "raw"
  [[source.transform]]
  op = "slice"
  axis = 0
  index = { state = "picked_idx" }

[[source]]
id = "bridged"
catalog = "live:program.compute_pass"

[[state]]
id = "picked_idx"
type = "integer"
default = 0
min = 0.0
max = 100.0

[[state]]
id = "hi_bound"
type = "number"
default = 10.0

[[control]]
id = "idx_slider"
kind = "slider"
bind = "state:picked_idx"
options = { min = 0.0, max = { state = "hi_bound" } }

[[control]]
id = "gain_ctrl"
kind = "slider"
bind = "value"
options = { min = 0.0, max = 4.0, value = 1.0 }

[[program]]
id = "compute_pass"
inputs = [{ var = "x", source = "live:weights" }]
output = { kind = "tensor", shape = [16, 16] }
params = { gain = { control = "gain_ctrl" } }
wgsl = "@compute @workgroup_size(1) fn main() {}"

[[piece]]
name = "producer_piece"
version = 1
description = "Publishes buffer"
[[piece.resources]]
id = "verts"
kind = "buffer"
element = "vec4<f32>"
count = 64
publish = true
[piece.derive]
passes = [{ entry = "run", workgroups = [1, 1, 1], writes = ["verts"] }]

[[piece]]
name = "consumer_piece"
version = 1
description = "Reads published buffer and draws"
[[piece.inputs]]
name = "mesh"
kind = "buffer"
element = "vec4<f32>"
[piece.draw]
passes = [{ kind = "render", fragment = "fs" }]

[[program]]
id = "prod_inst"
piece = { name = "producer_piece", version = 1, from = "inline", hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000" }

[[program]]
id = "cons_inst"
piece = { name = "consumer_piece", version = 1, from = "inline", hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000" }
bind = { mesh = "program:prod_inst/verts" }
panel = "scene3d"

[[panel]]
id = "scene3d"
primitive = "scene"
bind = { scene = "live:world" }
options = { select = { state = "picked_idx", field = "index" } }
  [[panel.entity]]
  path = "cloud"
  draw = "points"
  bind = { positions = "derived", values = "bridged" }
  options = { highlight = { selection = "scene3d", field = "index" } }

[[panel]]
id = "summary"
primitive = "text"
options = { format = "idx={idx}", fields = { idx = { state = "picked_idx" } } }
  [[panel.annotation]]
  id = "thresh"
  kind = "threshold"
  axis = "y"
  value = { control = "gain_ctrl" }
)toml";

    const auto parsed = blueprint::parse_toml(toml);
    std::string diags;
    for (const auto& d : parsed.diagnostics) diags += d.code + ": " + d.message + " at " + d.path + "\n";
    REQUIRE_MESSAGE(parsed.ok(), diags);

    const NodeGraphModel g = build_node_graph(parsed.blueprint);
    check_unique_imnodes_ids(g);

    // Every single one of the 8 edge mechanisms must be represented.
    CHECK(g.count_edges(EdgeKind::catalog_origin) >= 1);
    CHECK(g.count_edges(EdgeKind::source_chain) >= 1);
    CHECK(g.count_edges(EdgeKind::program_input) >= 2);  // live tensor + piece resource chain
    CHECK(g.count_edges(EdgeKind::live_bridge) >= 1);
    CHECK(g.count_edges(EdgeKind::program_panel) >= 1);
    CHECK(g.count_edges(EdgeKind::panel_bind) >= 4);     // live:world, entity slots, entity->panel
    CHECK(g.count_edges(EdgeKind::state_write) >= 2);    // slider->state and panel.pick->state
    CHECK(g.count_edges(EdgeKind::reference) >= 6);      // transform, slider max, param, entity highlight, text, ann

    CHECK(g.has_edge("program:prod_inst", "verts", "program:cons_inst", "mesh"));
    CHECK(g.has_edge("program:cons_inst", "draw", "panel:scene3d", "program"));
    CHECK(g.has_edge("entity:scene3d/cloud", "scene", "panel:scene3d", "entities"));
    CHECK(g.has_edge("panel:scene3d", "pick", "state:picked_idx", "write"));
    CHECK(g.has_edge("panel:scene3d", "pick", "entity:scene3d/cloud", "ref:highlight"));
    CHECK(g.has_edge("state:hi_bound", "value", "control:idx_slider", "ref:max"));
    CHECK(g.has_edge("control:gain_ctrl", "value", "program:compute_pass", "param:gain"));
    CHECK(g.has_edge("control:gain_ctrl", "value", "panel:summary", "ref:ann.thresh.value"));

    // Verify x.node_editor saved coordinate overrides are honored verbatim.
    const NodeGraphLayout lay = compute_node_graph_layout(g, parsed.blueprint.x);
    const NodePlacement* p_raw = lay.find("source:raw");
    const NodePlacement* p_scene = lay.find("panel:scene3d");
    const NodePlacement* p_derived = lay.find("source:derived");
    REQUIRE(p_raw != nullptr);
    REQUIRE(p_scene != nullptr);
    REQUIRE(p_derived != nullptr);
    CHECK(p_raw->from_saved);
    CHECK(p_raw->x == doctest::Approx(412.5f));
    CHECK(p_raw->y == doctest::Approx(88.0f));
    CHECK(p_scene->from_saved);
    CHECK(p_scene->x == doctest::Approx(1250.0f));
    CHECK(p_scene->y == doctest::Approx(210.0f));
    CHECK_FALSE(p_derived->from_saved);
    check_no_overlaps(lay, "all-mechanisms-saved-pos");
}

TEST_CASE("node_editor: headless ImGui render, item_rect registration, and click-to-focus sync") {
    // Class Separation headless render + click sync.
    {
        const auto bp = parse_file(mnist_path("class_separation"));
        auto port = std::make_unique<ReadOnlyMemoryPort>(bp, "class_separation");
        auto* raw = port.get();
        BuilderPane::Options opts;
        opts.node_editor = true;
        BuilderPane pane(std::move(port), opts);
        pane.set_build_mode(true);
        pane.set_graph_mode(true);
        REQUIRE(pane.graph_mode());

        HeadlessImGui ui(1600.0f, 960.0f);
        ui.draw_frame(pane);
        ui.draw_frame(pane);

        BlueprintRect bar_graph, bar_canvas, reset_btn, graph_canvas;
        REQUIRE(pane.item_rect("bar:graph", &bar_graph));
        REQUIRE(pane.item_rect("bar:canvas", &bar_canvas));
        REQUIRE(pane.item_rect("graph:reset_view", &reset_btn));
        REQUIRE(pane.item_rect("graph:canvas", &graph_canvas));
        CHECK(bar_graph.w > 0.0f);
        CHECK(bar_canvas.w > 0.0f);
        CHECK(reset_btn.w > 0.0f);
        CHECK(graph_canvas.w > 400.0f);
        CHECK(graph_canvas.h > 400.0f);

        const NodeGraphModel g = build_node_graph(bp);
        for (const auto& node : g.nodes) {
            BlueprintRect nr;
            INFO("node: " << node.key);
            REQUIRE(pane.item_rect("graph:node:" + node.key, &nr));
            CHECK(nr.w > 40.0f);
            CHECK(nr.h > 20.0f);
            for (const auto& pin : node.inputs) {
                BlueprintRect pr;
                INFO("in pin: " << node.key << ":" << pin.port);
                REQUIRE(pane.item_rect("graph:pin:" + node.key + ":" + pin.port, &pr));
                CHECK(pr.w > 0.0f);
                CHECK(pr.h > 0.0f);
            }
            for (const auto& pin : node.outputs) {
                BlueprintRect pr;
                INFO("out pin: " << node.key << ":" << pin.port);
                REQUIRE(pane.item_rect("graph:pin:" + node.key + ":" + pin.port, &pr));
                CHECK(pr.w > 0.0f);
                CHECK(pr.h > 0.0f);
            }
        }

        // Clicking a panel node focuses it in BuilderPane (Properties inspects it).
        BlueprintRect panel_rect;
        REQUIRE(pane.item_rect("graph:node:panel:class_projection", &panel_rect));
        ui.click_point(pane, panel_rect.x + panel_rect.w * 0.5f, panel_rect.y + 12.0f);
        CHECK(pane.focused_panel() == "class_projection");
        CHECK(pane.selected_graph_node() == "panel:class_projection");

        // Clicking a source node focuses it in BuilderPane (Properties inspects it).
        BlueprintRect source_rect;
        REQUIRE(pane.item_rect("graph:node:source:probe_logits", &source_rect));
        ui.click_point(pane, source_rect.x + source_rect.w * 0.5f, source_rect.y + 12.0f);
        CHECK(pane.focused_source() == "blueprint:probe_logits");
        CHECK(pane.focused_panel().empty());
        CHECK(pane.selected_graph_node() == "source:probe_logits");

        // Clicking a control node selects it in the graph without emitting mutations.
        BlueprintRect ctrl_rect;
        REQUIRE(pane.item_rect("graph:node:control:step_transport", &ctrl_rect));
        ui.click_point(pane, ctrl_rect.x + ctrl_rect.w * 0.5f, ctrl_rect.y + 12.0f);
        CHECK(pane.selected_graph_node() == "control:step_transport");

        // Strictly read-only: zero commands sent, document stays clean.
        CHECK(pane.sent().empty());
        CHECK(raw->mutating_calls == 0);
        REQUIRE(pane.open_blueprint().has_value());
        CHECK_FALSE(pane.open_blueprint()->dirty);
    }

    // Spatial Robustness (~80 nodes) headless render check.
    {
        const auto bp = parse_file(mnist_path("spatial_robustness"));
        auto port = std::make_unique<ReadOnlyMemoryPort>(bp, "spatial_robustness");
        BuilderPane::Options opts;
        opts.node_editor = true;
        BuilderPane pane(std::move(port), opts);
        pane.set_build_mode(true);
        pane.set_graph_mode(true);

        HeadlessImGui ui(1600.0f, 960.0f);
        ui.draw_frame(pane);
        ui.draw_frame(pane);

        const NodeGraphModel g = build_node_graph(bp);
        for (const auto& node : g.nodes) {
            BlueprintRect nr;
            REQUIRE(pane.item_rect("graph:node:" + node.key, &nr));
            CHECK(nr.w > 40.0f);
            CHECK(nr.h > 20.0f);
        }
        CHECK(pane.sent().empty());
    }
}

TEST_CASE("node_editor: imnodes pool destruction clears stale node/link selection and click interaction") {
    HeadlessImGui ui(800.0f, 600.0f);
    ImNodes::SetImGuiContext(ImGui::GetCurrentContext());
    ImNodesContext* ctx = ImNodes::CreateContext();
    ImNodesEditorContext* editor = ImNodes::EditorContextCreate();
    ImNodes::SetCurrentContext(ctx);
    ImNodes::EditorContextSet(editor);

    auto run_editor_frame = [&](bool include_first, bool include_replacement) {
        ImGuiIO& io = ImGui::GetIO();
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("##imnodes_pool_test", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
        ImNodes::BeginNodeEditor();
        if (include_first) {
            ImNodes::BeginNode(101);
            ImNodes::BeginOutputAttribute(201);
            ImGui::TextUnformatted("out");
            ImNodes::EndOutputAttribute();
            ImNodes::EndNode();
        }
        ImNodes::BeginNode(102);
        ImNodes::BeginInputAttribute(202);
        ImGui::TextUnformatted("in");
        ImNodes::EndInputAttribute();
        ImNodes::EndNode();
        if (include_replacement) {
            ImNodes::BeginNode(103);
            ImNodes::BeginOutputAttribute(203);
            ImGui::TextUnformatted("rep");
            ImNodes::EndOutputAttribute();
            ImNodes::EndNode();
        }
        if (include_first) ImNodes::Link(301, 201, 202);
        if (include_replacement) ImNodes::Link(302, 203, 202);
        ImNodes::EndNodeEditor();
        ImGui::End();
        ImGui::Render();
    };

    // Frame 1: create node 101 (slot 0) and link 301 (slot 0), then select node 101
    // and simulate an active node drag interaction.
    run_editor_frame(true, false);
    ImNodes::SelectNode(101);
    editor->ClickInteraction.Type = ImNodesClickInteractionType_Node;
    REQUIRE(ImNodes::NumSelectedNodes() == 1);
    int sel_id = 0;
    ImNodes::GetSelectedNodes(&sel_id);
    CHECK(sel_id == 101);

    // Frame 2: drop node 101 and link 301 without calling ClearNodeSelection.
    run_editor_frame(false, false);
    CHECK(ImNodes::NumSelectedNodes() == 0);
    CHECK(editor->ClickInteraction.Type == ImNodesClickInteractionType_None);

    // Frame 3: submit node 103 and link 302, reusing freed slot 0; neither may be selected.
    run_editor_frame(false, true);
    CHECK(ImNodes::NumSelectedNodes() == 0);
    CHECK(ImNodes::NumSelectedLinks() == 0);
    CHECK_FALSE(ImNodes::IsNodeSelected(103));
    CHECK_FALSE(ImNodes::IsLinkSelected(302));

    // Also verify link selection and ClickInteractionType_Link cleanup on pool destruction.
    ImNodes::SelectLink(302);
    editor->ClickInteraction.Type = ImNodesClickInteractionType_Link;
    REQUIRE(ImNodes::NumSelectedLinks() == 1);
    run_editor_frame(false, false);
    CHECK(ImNodes::NumSelectedLinks() == 0);
    CHECK(editor->ClickInteraction.Type == ImNodesClickInteractionType_None);

    run_editor_frame(true, false);
    CHECK(ImNodes::NumSelectedLinks() == 0);
    CHECK_FALSE(ImNodes::IsLinkSelected(301));

    ImNodes::EditorContextFree(editor);
    ImNodes::DestroyContext(ctx);
    ImNodes::SetCurrentContext(nullptr);
}

TEST_CASE("node_editor: blueprint switch clears selection, preserves external focus sync, and reuses slots cleanly") {
    const std::string toml_a = R"toml(
caliper_blueprint = 4
[instrument]
title = "Blueprint A"
[[panel]]
id = "a1"
primitive = "text"
options = { text = "A1" }
[[panel]]
id = "a2"
primitive = "text"
options = { text = "A2" }
)toml";

    const std::string toml_b = R"toml(
caliper_blueprint = 4
[instrument]
title = "Blueprint B"
[[panel]]
id = "b1"
primitive = "text"
options = { text = "B1" }
[[panel]]
id = "b2"
primitive = "text"
options = { text = "B2" }
)toml";

    const std::string toml_c = R"toml(
caliper_blueprint = 4
[instrument]
title = "Blueprint C"
[[panel]]
id = "c1"
primitive = "text"
options = { text = "C1" }
[[panel]]
id = "c2"
primitive = "text"
options = { text = "C2" }
)toml";

    const auto pa = blueprint::parse_toml(toml_a);
    const auto pb = blueprint::parse_toml(toml_b);
    const auto pc = blueprint::parse_toml(toml_c);
    REQUIRE(pa.ok());
    REQUIRE(pb.ok());
    REQUIRE(pc.ok());

    auto port = std::make_unique<ReadOnlyMemoryPort>(pa.blueprint, "bp_a");
    auto* raw = port.get();
    BuilderPane::Options opts;
    opts.node_editor = true;
    BuilderPane pane(std::move(port), opts);
    pane.set_build_mode(true);
    pane.set_graph_mode(true);

    HeadlessImGui ui(1280.0f, 800.0f);
    ui.draw_frame(pane);
    ui.draw_frame(pane);

    // Select panel:a1 in Blueprint A.
    BlueprintRect a1_rect;
    REQUIRE(pane.item_rect("graph:node:panel:a1", &a1_rect));
    ui.click_point(pane, a1_rect.x + a1_rect.w * 0.5f, a1_rect.y + 12.0f);
    CHECK(pane.focused_panel() == "a1");
    CHECK(pane.selected_graph_node() == "panel:a1");

    // Switch to Blueprint B: selection must clear cleanly with no INT_MIN leak.
    raw->set_blueprint(pb.blueprint, "bp_b");
    ui.draw_frame(pane);
    ui.draw_frame(pane);
    CHECK(pane.focused_panel().empty());
    CHECK(pane.selected_graph_node().empty());

    // External focus sync must still select panel:b2 on Blueprint B.
    pane.focus_panel("b2");
    ui.draw_frame(pane);
    CHECK(pane.selected_graph_node() == "panel:b2");

    // Clear focus, then switch to Blueprint C whose nodes reuse freed pool slots from A.
    pane.clear_focus();
    ui.draw_frame(pane);
    CHECK(pane.selected_graph_node().empty());

    raw->set_blueprint(pc.blueprint, "bp_c");
    ui.draw_frame(pane);
    ui.draw_frame(pane);
    CHECK(pane.focused_panel().empty());
    CHECK(pane.selected_graph_node().empty());

    // Clicking a node in Blueprint C still syncs focus cleanly.
    BlueprintRect c1_rect;
    REQUIRE(pane.item_rect("graph:node:panel:c1", &c1_rect));
    ui.click_point(pane, c1_rect.x + c1_rect.w * 0.5f, c1_rect.y + 12.0f);
    CHECK(pane.focused_panel() == "c1");
    CHECK(pane.selected_graph_node() == "panel:c1");
    CHECK(pane.sent().empty());
    CHECK(raw->mutating_calls == 0);
}

TEST_CASE("node_editor: column sort preserves strict weak order on close barycenters") {
    // Construct three connected sources in column 1 with barycenters 101.2 (decl 1),
    // 100.6 (decl 2), and 100.0 (decl 3) using saved predecessor positions in column 0.
    // Default single-pin catalog node height at scale 1.0 is 46 + 22 + 16 = 84 (half = 42).
    const std::string toml = R"toml(
caliper_blueprint = 4
x = { node_editor = { version = 1, pos = { "catalog:table:pc" = [-900.0, 59.2], "catalog:table:pb" = [-700.0, 58.6], "catalog:table:pa" = [-500.0, 58.0] } } }

[[source]]
id = "node_c"
catalog = "table:pc"

[[source]]
id = "node_b"
catalog = "table:pb"

[[source]]
id = "node_a"
catalog = "table:pa"
)toml";

    const auto parsed = blueprint::parse_toml(toml);
    std::string diags;
    for (const auto& d : parsed.diagnostics) diags += d.code + ": " + d.message + " at " + d.path + "\n";
    REQUIRE_MESSAGE(parsed.ok(), diags);

    const NodeGraphModel g = build_node_graph(parsed.blueprint);
    const NodeGraphLayout lay = compute_node_graph_layout(g, parsed.blueprint.x, NodeLayoutMetrics::for_text_scale(1.0f));
    check_no_overlaps(lay, "strict-weak-order-barycenters");

    const NodePlacement* pa = lay.find("source:node_a");
    const NodePlacement* pb = lay.find("source:node_b");
    const NodePlacement* pc = lay.find("source:node_c");
    REQUIRE(pa != nullptr);
    REQUIRE(pb != nullptr);
    REQUIRE(pc != nullptr);
    CHECK(pa->column == pb->column);
    CHECK(pb->column == pc->column);
    // Quantized barycenters: llround(100.0) = 100 (a), llround(100.6) = 101 (b, decl 2),
    // llround(101.2) = 101 (c, decl 1) -> deterministic strict total order a < c < b.
    CHECK(pa->y < pc->y);
    CHECK(pc->y < pb->y);
}

TEST_CASE("node_editor: rejects overflowing saved positions, sanitizes NaN scale, and handles source cycles") {
    // 1. Overflowing saved coordinates (1e100) and out-of-range coordinates (> 1e6).
    {
        const std::string toml = R"toml(
caliper_blueprint = 4
[[source]]
id = "s1"
catalog = "table:t1"
[[source]]
id = "s2"
from = "s1"
[[source]]
id = "s3"
from = "s2"
)toml";
        const auto parsed = blueprint::parse_toml(toml);
        REQUIRE(parsed.ok());

        const NodeGraphModel g = build_node_graph(parsed.blueprint);
        const json bp_x = {
            {"node_editor",
             {{"pos",
               {{"source:s1", {1e100, 10.0}},
                {"source:s2", {10.0, -1e100}},
                {"source:s3", {2.0e6, 20.0}},
                {"catalog:table:t1", {50.0, 60.0}}}}}}};

        const NodeGraphLayout lay = compute_node_graph_layout(g, bp_x);
        check_no_overlaps(lay, "overflow-saved-pos");
        CHECK(std::isfinite(lay.min_x));
        CHECK(std::isfinite(lay.min_y));
        CHECK(std::isfinite(lay.max_x));
        CHECK(std::isfinite(lay.max_y));
        CHECK_FALSE(lay.find("source:s1")->from_saved);
        CHECK_FALSE(lay.find("source:s2")->from_saved);
        CHECK_FALSE(lay.find("source:s3")->from_saved);
        CHECK(lay.find("catalog:table:t1")->from_saved);
        CHECK(lay.find("catalog:table:t1")->x == doctest::Approx(50.0f));
        CHECK(lay.find("catalog:table:t1")->y == doctest::Approx(60.0f));
    }

    // 2. NaN and infinite text_scale in NodeLayoutMetrics and headless draw.
    {
        const float nan_scale = std::numeric_limits<float>::quiet_NaN();
        const float inf_scale = std::numeric_limits<float>::infinity();
        const NodeLayoutMetrics m_def = NodeLayoutMetrics::for_text_scale(1.0f);
        const NodeLayoutMetrics m_nan = NodeLayoutMetrics::for_text_scale(nan_scale);
        const NodeLayoutMetrics m_inf = NodeLayoutMetrics::for_text_scale(inf_scale);
        const NodeLayoutMetrics m_ninf = NodeLayoutMetrics::for_text_scale(-inf_scale);
        CHECK(m_nan.node_width == doctest::Approx(m_def.node_width));
        CHECK(m_nan.column_gap == doctest::Approx(m_def.column_gap));
        CHECK(m_inf.node_width == doctest::Approx(m_def.node_width));
        CHECK(m_ninf.node_width == doctest::Approx(m_def.node_width));

        const std::string toml = R"toml(
caliper_blueprint = 4
[[panel]]
id = "p1"
primitive = "text"
options = { text = "Hello" }
)toml";
        const auto parsed = blueprint::parse_toml(toml);
        REQUIRE(parsed.ok());

        HeadlessImGui ui(800.0f, 600.0f);
        BlueprintLook nan_look = ui.look;
        nan_look.text_scale = nan_scale;
        NodeEditorState state;
        std::map<std::string, BlueprintRect> items;
        NodeEditorCallbacks callbacks;

        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(800.0f, 600.0f));
        ImGui::Begin("##nan_scale_test", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
        const NodeEditorBarResult bar = draw_node_editor_mode_bar({0.0f, 0.0f, 800.0f, 600.0f}, nan_look, true, 1, 0,
                                                                  items);
        CHECK(std::isfinite(bar.body.x));
        CHECK(std::isfinite(bar.body.y));
        CHECK(std::isfinite(bar.body.w));
        CHECK(std::isfinite(bar.body.h));
        draw_node_editor_graph(state, &parsed.blueprint, blueprint::to_toml(parsed.blueprint), nullptr, 0, bar.body,
                               nan_look, "", "", callbacks, items);
        ImGui::End();
        ImGui::Render();

        const auto it = items.find("graph:node:panel:p1");
        REQUIRE(it != items.end());
        CHECK(std::isfinite(it->second.x));
        CHECK(std::isfinite(it->second.y));
        CHECK(std::isfinite(it->second.w));
        CHECK(std::isfinite(it->second.h));
        CHECK(it->second.w > 40.0f);
    }

    // 3. Cyclic source graph (A -> B -> A).
    {
        const std::string toml = R"toml(
caliper_blueprint = 4
[[source]]
id = "a"
from = "b"
[[source]]
id = "b"
from = "a"
[[panel]]
id = "view"
primitive = "series"
bind = { x = "a", y = "b" }
)toml";
        const auto parsed = blueprint::parse_toml(toml);
        REQUIRE(parsed.ok());

        const NodeGraphModel g = build_node_graph(parsed.blueprint);
        check_unique_imnodes_ids(g);
        CHECK(g.has_edge("source:b", "out", "source:a", "in"));
        CHECK(g.has_edge("source:a", "out", "source:b", "in"));
        CHECK(g.has_edge("source:a", "out", "panel:view", "x"));
        CHECK(g.has_edge("source:b", "out", "panel:view", "y"));

        const NodeGraphLayout lay = compute_node_graph_layout(g, parsed.blueprint.x);
        check_no_overlaps(lay, "cyclic-sources");
        CHECK(std::isfinite(lay.min_x));
        CHECK(std::isfinite(lay.max_x));
    }
}

TEST_CASE("node_editor: workspace piece outputs, live_bridge filtering, and scene piece publishing ui resource") {
    const std::string toml = R"toml(
caliper_blueprint = 4
[instrument]
title = "Piece And Bridge Edge Cases"

[[piece]]
name = "scene_with_ui_res"
version = 1
description = "Scene piece publishing a buffer named ui"
[[piece.resources]]
id = "ui"
kind = "buffer"
element = "vec4<f32>"
count = 16
publish = true
[piece.derive]
passes = [{ entry = "run", workgroups = [1, 1, 1], writes = ["ui"] }]
[piece.draw]
passes = [{ kind = "render", fragment = "fs" }]

[[piece]]
name = "res_consumer"
version = 1
description = "Consumes a published buffer"
[[piece.inputs]]
name = "buf_in"
kind = "buffer"
element = "vec4<f32>"
[piece.draw]
passes = [{ kind = "render", fragment = "fs" }]

[[program]]
id = "ws_prod"
piece = { name = "ws_producer", version = 1, from = "workspace", hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000" }

[[program]]
id = "ws_legacy"
piece = { name = "ws_legacy_piece", version = 1, from = "workspace", hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000" }

[[program]]
id = "tensor_prog"
inputs = [{ var = "x", source = "live:in_tensor" }]
output = { kind = "tensor", shape = [8] }
wgsl = "@compute @workgroup_size(1) fn main() {}"

[[program]]
id = "pixels_prog"
inputs = [{ var = "x", source = "live:in_pixels" }]
output = { kind = "pixels", width = 16, height = 16 }
wgsl = "@compute @workgroup_size(1) fn main() {}"

[[program]]
id = "geom_prog"
inputs = [{ var = "x", source = "live:in_geom" }]
output = { kind = "geometry", part = "points", panel = "scene3d", max_count = 16, arrays = ["positions"] }
wgsl = "@compute @workgroup_size(1) fn main() {}"

[[program]]
id = "scene_prod"
piece = { name = "scene_with_ui_res", version = 1, from = "inline", hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000" }
panel = "scene3d"

[[program]]
id = "scene_cons"
piece = { name = "res_consumer", version = 1, from = "inline", hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000" }
bind = { buf_in = "program:scene_prod/ui" }
panel = "scene3d"

[[source]]
id = "from_tensor"
catalog = "live:program.tensor_prog"

[[source]]
id = "from_pixels"
catalog = "live:program.pixels_prog"

[[source]]
id = "from_geom"
catalog = "live:program.geom_prog"

[[source]]
id = "from_piece"
catalog = "live:program.ws_prod"

[[panel]]
id = "scene3d"
primitive = "scene"
)toml";

    const auto parsed = blueprint::parse_toml(toml);
    std::string diags;
    for (const auto& d : parsed.diagnostics) diags += d.code + ": " + d.message + " at " + d.path + "\n";
    REQUIRE_MESSAGE(parsed.ok(), diags);

    const json piece_list = {
        {"pieces",
         {{{"name", "ws_producer"},
           {"version", 1},
           {"from", "workspace"},
           {"draws", true},
           {"derives", true},
           {"inputs", {"raw_in"}},
           {"params", {"gain"}},
           {"outputs", {"mesh_verts", {{"id", "normals"}, {"kind", "texture"}}}}},
          {{"name", "ws_legacy_piece"},
           {"version", 1},
           {"from", "workspace"},
           {"draws", false},
           {"resources", {"legacy_buf"}}}}}};

    const NodeGraphModel g = build_node_graph(parsed.blueprint, make_default_piece_lookup(parsed.blueprint, &piece_list));
    check_unique_imnodes_ids(g);

    // Workspace piece "outputs" key populates published resource pins without any consumer.
    const GraphNode* ws = g.find_node("program:ws_prod");
    REQUIRE(ws != nullptr);
    CHECK(ws->find_pin("raw_in", PinDirection::input) != nullptr);
    CHECK(ws->find_pin("param:gain", PinDirection::input) != nullptr);
    CHECK(ws->find_pin("mesh_verts", PinDirection::output) != nullptr);
    CHECK(ws->find_pin("normals", PinDirection::output) != nullptr);

    // Fallback to "resources" works only when "outputs" is absent.
    const GraphNode* ws_leg = g.find_node("program:ws_legacy");
    REQUIRE(ws_leg != nullptr);
    CHECK(ws_leg->find_pin("legacy_buf", PinDirection::output) != nullptr);

    // live_bridge_program_id bridges standalone tensor and pixels programs only.
    CHECK(g.has_edge("program:tensor_prog", "out", "source:from_tensor", "in"));
    CHECK(g.find_node("catalog:live:program.tensor_prog") == nullptr);
    CHECK(g.has_edge("program:pixels_prog", "out", "source:from_pixels", "in"));
    CHECK(g.find_node("catalog:live:program.pixels_prog") == nullptr);

    // Geometry programs and piece instances stay as catalog origins so edges are not dropped.
    CHECK(g.find_node("catalog:live:program.geom_prog") != nullptr);
    CHECK(g.has_edge("catalog:live:program.geom_prog", "out", "source:from_geom", "in"));
    CHECK(g.find_node("catalog:live:program.ws_prod") != nullptr);
    CHECK(g.has_edge("catalog:live:program.ws_prod", "out", "source:from_piece", "in"));

    // Scene piece publishing a resource named "ui" still wires "draw" to its scene panel
    // and keeps "ui" wired to downstream resource consumers.
    const GraphNode* scene_prod = g.find_node("program:scene_prod");
    REQUIRE(scene_prod != nullptr);
    CHECK(scene_prod->find_pin("ui", PinDirection::output) != nullptr);
    CHECK(scene_prod->find_pin("draw", PinDirection::output) != nullptr);
    CHECK(g.has_edge("program:scene_prod", "draw", "panel:scene3d", "program"));
    CHECK_FALSE(g.has_edge("program:scene_prod", "ui", "panel:scene3d", "program"));
    CHECK(g.has_edge("program:scene_prod", "ui", "program:scene_cons", "buf_in"));
}

TEST_CASE("node_editor: pieces_revision re-projects async workspace pieces and set_graph_mode resets divider drag") {
    // 1. Async piece.list update re-projects workspace piece outputs via pieces_revision_.
    {
        const std::string toml = R"toml(
caliper_blueprint = 4
[[program]]
id = "ws_node"
piece = { name = "late_piece", version = 1, from = "workspace", hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000" }
[[panel]]
id = "p_left"
primitive = "text"
options = { text = "Left" }
[[panel]]
id = "p_right"
primitive = "text"
options = { text = "Right" }
[layout]
split = "horizontal"
ratio = 0.5
children = ["p_left", "p_right"]
)toml";
        const auto parsed = blueprint::parse_toml(toml);
        REQUIRE(parsed.ok());

        auto port = std::make_unique<ReadOnlyMemoryPort>(parsed.blueprint, "async_ws");
        auto* raw = port.get();
        BuilderPane::Options opts;
        opts.node_editor = true;
        BuilderPane pane(std::move(port), opts);
        pane.set_build_mode(true);
        pane.set_graph_mode(true);

        HeadlessImGui ui(1280.0f, 800.0f);
        ui.draw_frame(pane);
        BlueprintRect pin_rect;
        CHECK_FALSE(pane.item_rect("graph:pin:program:ws_node:late_out", &pin_rect));

        // Deliver piece.list result after Frame 1.
        raw->set_piece_list({{"pieces",
                              {{{"name", "late_piece"},
                                {"version", 1},
                                {"from", "workspace"},
                                {"draws", false},
                                {"outputs", {"late_out"}}}}}});
        ui.draw_frame(pane);
        ui.draw_frame(pane);
        REQUIRE(pane.item_rect("graph:pin:program:ws_node:late_out", &pin_rect));
        CHECK(pin_rect.w > 0.0f);

        // 2. Switching to graph mode cancels an active canvas divider drag cleanly.
        pane.set_graph_mode(false);
        ui.draw_frame(pane);
        BlueprintRect div_rect;
        REQUIRE(pane.item_rect("divider:", &div_rect));

        ImGuiIO& io = ImGui::GetIO();
        const float dx = div_rect.x + div_rect.w * 0.5f;
        const float dy = div_rect.y + div_rect.h * 0.5f;
        io.AddMousePosEvent(dx, dy);
        ui.draw_frame(pane);
        io.AddMouseButtonEvent(0, true);
        ui.draw_frame(pane);
        CHECK(pane.in_gesture());

        // Enter graph mode mid-drag (mouse still down).
        pane.set_graph_mode(true);
        CHECK_FALSE(pane.in_gesture());
        ui.draw_frame(pane);

        // Return to canvas mode while still moving mouse: drag must NOT resume.
        pane.set_graph_mode(false);
        io.AddMousePosEvent(dx + 80.0f, dy);
        ui.draw_frame(pane);
        io.AddMouseButtonEvent(0, false);
        ui.draw_frame(pane);
        CHECK(pane.sent().empty());
        CHECK(raw->mutating_calls == 0);
    }
}

// ============================================================================
// Step 2: Graph Editing, Undo/Redo, Lossless Round-Trip, and Mouse Interaction
// ============================================================================

namespace {

namespace fs = std::filesystem;

std::string fresh_step2_dir(const std::string& name) {
    const fs::path dir = fs::path(CALIPER_NODE_EDITOR_TEST_TMP) / name;
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    return fs::canonical(dir).string();
}

void write_test_metrics_csv(const std::string& path, int rows) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "step,loss,accuracy\n";
    for (int i = 0; i < rows; ++i) {
        const double loss = 0.1 + 2.0 * std::exp(-static_cast<double>(i) / 50.0);
        const double acc = 0.1 + 0.8 * (1.0 - std::exp(-static_cast<double>(i) / 40.0));
        out << i << "," << loss << "," << acc << "\n";
    }
    REQUIRE(out.good());
}

void write_test_safetensors(const std::string& path, const std::string& name, const std::string& dtype,
                            const std::vector<int64_t>& shape, const void* data, size_t nbytes) {
    fs::create_directories(fs::path(path).parent_path());
    json header;
    header[name] = {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {0, nbytes}}};
    std::string h = header.dump();
    while (h.size() % 8 != 0) h += ' ';
    std::vector<char> bytes(8 + h.size() + nbytes);
    const std::uint64_t n = h.size();
    for (int i = 0; i < 8; ++i) bytes[static_cast<size_t>(i)] = static_cast<char>((n >> (8 * i)) & 0xFF);
    std::memcpy(bytes.data() + 8, h.data(), h.size());
    if (nbytes > 0) std::memcpy(bytes.data() + 8 + h.size(), data, nbytes);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    REQUIRE(out.good());
}

void copy_mnist_pieces(const std::string& ws) {
    const fs::path src = fs::path(CALIPER_MNIST_INSTRUMENTS).parent_path() / "pieces";
    const fs::path dst = fs::path(ws) / "pieces";
    std::error_code ec;
    fs::create_directories(dst, ec);
    fs::copy(src, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    REQUIRE_MESSAGE(!ec, "copy_mnist_pieces failed: " << ec.message());
}

struct SessionGraphRig {
    std::string root;
    std::string ws;
    std::string data;
    std::unique_ptr<cb::Session> session;
    std::unique_ptr<BuilderPane> pane;

    size_t undo_steps() const { return session->registry().history_state(200).undo.size(); }
    size_t redo_steps() const { return session->registry().history_state(200).redo.size(); }

    blueprint::Blueprint current_bp() const {
        auto open = pane->open_blueprint();
        REQUIRE(open.has_value());
        return open->blueprint;
    }

    std::string current_toml() const {
        auto open = pane->open_blueprint();
        REQUIRE(open.has_value());
        return blueprint::to_toml(open->blueprint);
    }

    cb::CommandResult invoke(const std::string& name, json args = json::object(),
                             cb::CommandOrigin origin = cb::CommandOrigin::builder) {
        cb::CommandInvocation inv;
        inv.name = name;
        inv.args = std::move(args);
        inv.origin = origin;
        return session->invoke(std::move(inv));
    }

    void load_toml(const std::string& toml, const std::string& file_stem = "test_blueprint") {
        const std::string rel = file_stem + ".blueprint.toml";
        const std::string full = ws + "/" + rel;
        {
            std::ofstream out(full, std::ios::binary | std::ios::trunc);
            out.write(toml.data(), static_cast<std::streamsize>(toml.size()));
            REQUIRE(out.good());
        }
        const auto r_open = invoke("blueprint.open", {{"path", rel}});
        REQUIRE_MESSAGE(r_open.ok, r_open.error.code << ": " << r_open.error.message);
        session->queue().drain();
        pane->update();
    }
};

SessionGraphRig open_session_rig(const std::string& name, bool with_mnist_pieces = false, bool with_sample_data = false) {
    SessionGraphRig rig;
    rig.root = fresh_step2_dir(name);
    rig.ws = rig.root + "/ws";
    rig.data = rig.root + "/data";
    if (with_mnist_pieces) copy_mnist_pieces(rig.ws);

    cb::SessionOptions opts;
    opts.registry.check_results = true;
    auto opened = cb::Session::open(rig.ws, opts);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    rig.session = std::move(opened.session);

    if (with_sample_data) {
        write_test_metrics_csv(rig.data + "/run42_metrics.csv", 32);
        std::vector<float> weights(2 * 3 * 4 * 4, 0.25f);
        write_test_safetensors(rig.data + "/attn.safetensors", "weights", "F32", {2, 3, 4, 4}, weights.data(),
                               weights.size() * sizeof(float));
        std::vector<int32_t> bad_ids = {1, 2, 3, 4};
        write_test_safetensors(rig.data + "/bad_i32.safetensors", "ids", "I32", {4}, bad_ids.data(),
                               bad_ids.size() * sizeof(int32_t));
        const auto imp = rig.invoke("data.import",
                                    {{"paths",
                                      {rig.data + "/run42_metrics.csv", rig.data + "/attn.safetensors",
                                       rig.data + "/bad_i32.safetensors"}},
                                     {"run", true}});
        REQUIRE_MESSAGE(imp.ok, imp.error.code << ": " << imp.error.message);
        REQUIRE(imp.result["refused"].empty());
    }

    BuilderPane::Options po;
    po.group_prefix = "ne2";
    po.node_editor = true;
    rig.pane = std::make_unique<BuilderPane>(std::make_unique<SessionBuilderPort>(*rig.session), po);
    rig.pane->set_build_mode(true);
    rig.pane->set_graph_mode(true);
    return rig;
}

// Verifies Blueprint v4 `$defs/extension` rules recursively: no nulls, finite numbers.
void check_extension_schema(const json& v, const std::string& path = "x") {
    INFO("extension path: " << path);
    CHECK_FALSE(v.is_null());
    if (v.is_number_float()) {
        CHECK(std::isfinite(v.get<double>()));
    } else if (v.is_array()) {
        for (size_t i = 0; i < v.size(); ++i) {
            check_extension_schema(v[i], path + "[" + std::to_string(i) + "]");
        }
    } else if (v.is_object()) {
        for (const auto& [k, child] : v.items()) {
            check_extension_schema(child, path + "." + k);
        }
    }
}

void check_node_editor_ext_valid(const json& x) {
    REQUIRE(x.is_object());
    check_extension_schema(x);
    REQUIRE(x.contains("node_editor"));
    const json& ne = x["node_editor"];
    REQUIRE(ne.is_object());
    CHECK(ne.value("version", 0) == 1);
    REQUIRE(ne.contains("pos"));
    REQUIRE(ne["pos"].is_object());
    for (const auto& item : ne["pos"].items()) {
        const std::string& pos_key = item.key();
        const json& arr = item.value();
        INFO("pos key: " << pos_key);
        REQUIRE(arr.is_array());
        REQUIRE(arr.size() == 2);
        const double px = arr[0].get<double>();
        const double py = arr[1].get<double>();
        CHECK(std::isfinite(px));
        CHECK(std::isfinite(py));
        CHECK(px >= -1.0e6);
        CHECK(px <= 1.0e6);
        CHECK(py >= -1.0e6);
        CHECK(py <= 1.0e6);
    }
}

void drag_mouse(HeadlessImGui& ui, BuilderPane& pane, float x0, float y0, float x1, float y1, int steps = 12) {
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(x0, y0);
    ui.draw_frame(pane);
    io.AddMouseButtonEvent(0, true);
    ui.draw_frame(pane);
    for (int i = 1; i <= steps; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(steps);
        io.AddMousePosEvent(std::round(x0 + (x1 - x0) * t), std::round(y0 + (y1 - y0) * t));
        ui.draw_frame(pane);
    }
    io.AddMouseButtonEvent(0, false);
    ui.draw_frame(pane);
    ui.draw_frame(pane);
}

void press_key(HeadlessImGui& ui, BuilderPane& pane, ImGuiKey key, ImGuiKeyChord mods = 0) {
    ImGuiIO& io = ImGui::GetIO();
    const ImGuiKey cmd = io.ConfigMacOSXBehaviors ? ImGuiMod_Super : ImGuiMod_Ctrl;
    if (mods & ImGuiMod_Ctrl) io.AddKeyEvent(cmd, true);
    if (mods & ImGuiMod_Shift) io.AddKeyEvent(ImGuiMod_Shift, true);
    io.AddKeyEvent(key, true);
    ui.draw_frame(pane, true);
    io.AddKeyEvent(key, false);
    if (mods & ImGuiMod_Shift) io.AddKeyEvent(ImGuiMod_Shift, false);
    if (mods & ImGuiMod_Ctrl) io.AddKeyEvent(cmd, false);
    ui.draw_frame(pane, true);
    ui.draw_frame(pane);
}

}  // namespace

TEST_CASE("node_editor: lossless round-trip across all 5 MNIST blueprints and all 7 fixtures with Undo, Redo, and Auto Layout") {
    struct Entry {
        std::string name;
        std::string path;
        bool mnist;
    };
    const std::vector<Entry> all_blueprints = {
        {"mnist_class_separation", mnist_path("class_separation"), true},
        {"mnist_decision_boundary", mnist_path("decision_boundary"), true},
        {"mnist_digit_occlusion", mnist_path("digit_occlusion"), true},
        {"mnist_spatial_robustness", mnist_path("spatial_robustness"), true},
        {"mnist_stroke_evidence", mnist_path("stroke_evidence"), true},
        {"fixture_attention_entropy", fixture_path("attention-entropy.blueprint.toml"), false},
        {"fixture_dashboard", fixture_path("dashboard.blueprint.toml"), false},
        {"fixture_every_primitive", fixture_path("every-primitive.blueprint.toml"), false},
        {"fixture_instruments", fixture_path("instruments.blueprint.toml"), false},
        {"fixture_minimal", fixture_path("minimal.blueprint.toml"), false},
        {"fixture_programs", fixture_path("programs.blueprint.toml"), false},
        {"fixture_ui_piece", fixture_path("ui-piece.blueprint.toml"), false},
    };

    const json custom_ext = {{"vendor", "step2_roundtrip"}, {"flags", {1, 2, 3}}, {"nested", {{"ok", true}}}};

    for (const auto& entry : all_blueprints) {
        CAPTURE(entry.name);
        blueprint::Blueprint original = parse_file(entry.path);
        json root_x = original.x.is_object() ? original.x : json::object();
        root_x["custom_ext"] = custom_ext;
        original.x = root_x;

        const std::string pre_toml = blueprint::to_toml(original);
        const auto pre_reparsed = blueprint::parse_toml(pre_toml);
        REQUIRE(pre_reparsed.ok());

        SessionGraphRig rig = open_session_rig("rt_" + entry.name, entry.mnist, false);
        rig.load_toml(pre_toml);

        const blueprint::Blueprint pre_bp = rig.current_bp();
        const std::string pre_session_toml = rig.current_toml();
        const size_t steps_before = rig.undo_steps();

        // Project graph and simulate dragging up to 3 nodes in one multi-node gesture.
        // (`minimal.blueprint.toml` intentionally has 0 nodes, so use a synthetic saved key there.)
        const NodeGraphModel g = build_node_graph(pre_bp);
        const NodeGraphLayout lay = compute_node_graph_layout(g, pre_bp.x);

        std::map<std::string, std::pair<double, double>> moved;
        if (!g.nodes.empty()) {
            const size_t move_count = std::min<size_t>(3, g.nodes.size());
            for (size_t i = 0; i < move_count; ++i) {
                const NodePlacement& pl = lay.placements[i];
                moved[g.nodes[i].key] = {static_cast<double>(pl.x) + 123.45, static_cast<double>(pl.y) - 42.75};
            }
        } else {
            moved["panel:empty_placeholder"] = {123.45, -42.75};
        }

        REQUIRE_MESSAGE(rig.pane->graph_commit_positions(moved), rig.pane->error().message);
        // Multi-node drag must coalesce into exactly ONE undo step.
        CHECK(rig.undo_steps() == steps_before + 1);

        const blueprint::Blueprint moved_bp = rig.current_bp();
        const std::string moved_toml = rig.current_toml();

        // Validate schema rules on Blueprint::x and preserve custom sibling extension.
        check_node_editor_ext_valid(moved_bp.x);
        REQUIRE(moved_bp.x.contains("custom_ext"));
        CHECK(moved_bp.x["custom_ext"] == custom_ext);

        // Serialize -> re-parse -> validate -> assert full semantic Blueprint equality.
        const auto reparsed = blueprint::parse_toml(moved_toml);
        std::string parse_diags;
        for (const auto& d : reparsed.diagnostics) parse_diags += d.code + ": " + d.message + "\n";
        REQUIRE_MESSAGE(reparsed.ok(), parse_diags);
        const auto val = blueprint::validate(reparsed.blueprint);
        std::string val_diags;
        for (const auto& d : val.diagnostics)
            if (d.severity == blueprint::Severity::error) val_diags += d.code + ": " + d.message + "\n";
        CHECK_MESSAGE(val.ok(), val_diags);
        CHECK(reparsed.blueprint == moved_bp);

        // Every non-x section must remain 100% identical to pre-edit blueprint.
        blueprint::Blueprint moved_without_ne = moved_bp;
        moved_without_ne.x.erase("node_editor");
        CHECK(moved_without_ne == pre_bp);
        CHECK(moved_bp.instrument == pre_bp.instrument);
        CHECK(moved_bp.layout == pre_bp.layout);
        CHECK(moved_bp.provenance == pre_bp.provenance);
        CHECK(moved_bp.pieces == pre_bp.pieces);
        CHECK(moved_bp.sources == pre_bp.sources);
        CHECK(moved_bp.panels == pre_bp.panels);
        CHECK(moved_bp.controls == pre_bp.controls);
        CHECK(moved_bp.states == pre_bp.states);
        CHECK(moved_bp.programs == pre_bp.programs);

        // Undo restores pre-edit Blueprint and TOML byte-for-byte.
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp() == pre_bp);
        CHECK(rig.current_toml() == pre_session_toml);

        // Redo brings moved coordinates and sibling x right back.
        REQUIRE(rig.pane->redo());
        CHECK(rig.current_bp() == moved_bp);
        CHECK(rig.current_toml() == moved_toml);

        // Auto Layout removes x.node_editor while preserving custom_ext, in one undoable step.
        const size_t before_auto = rig.undo_steps();
        REQUIRE_MESSAGE(rig.pane->graph_auto_layout(), rig.pane->error().message);
        CHECK(rig.undo_steps() == before_auto + 1);
        const blueprint::Blueprint after_auto = rig.current_bp();
        CHECK_FALSE(blueprint_has_node_editor_layout(after_auto));
        REQUIRE(after_auto.x.is_object());
        CHECK(after_auto.x["custom_ext"] == custom_ext);
        CHECK(after_auto == pre_bp);

        // Undo Auto Layout restores saved node positions.
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp() == moved_bp);
    }
}

TEST_CASE("node_editor: all 8 edge mechanisms connect, disconnect, undo, redo, and refuse invalid wires through real Session") {
    SessionGraphRig rig = open_session_rig("all8_edges", false, true);

    // Register typed live tensors in Session's Catalog so complete_instance() validates real dtype/rank.
    class TestLiveCatalogProvider : public cb::CatalogProvider {
    public:
        TestLiveCatalogProvider() {
            auto add = [&](std::string name, cb::CatalogDtype dt, std::vector<std::int64_t> shape) {
                cb::CatalogEntry e;
                e.name = name;
                e.id = "live:" + name;
                e.title = name;
                e.kind = cb::CatalogKind::live;
                e.origin.session = "test";
                e.dtype = dt;
                e.shape = std::move(shape);
                entries_.push_back(std::move(e));
            };
            add("good_f32", cb::CatalogDtype::f32, {2, 3, 4, 4});
            add("good_f32_alt", cb::CatalogDtype::f32, {4, 4});
            add("bad_i32", cb::CatalogDtype::i32, {4});
        }
        cb::CatalogListResult list(const cb::CatalogFilter& f) override {
            cb::CatalogListResult r;
            for (const auto& e : entries_) {
                if (f.prefix.empty() || e.id.rfind(f.prefix, 0) == 0) r.entries.push_back(e);
            }
            return r;
        }
        cb::CatalogDescribeResult describe(const std::string& id) override {
            cb::CatalogDescribeResult r;
            for (const auto& e : entries_) {
                if (e.id == id) {
                    r.entry = e;
                    break;
                }
            }
            return r;
        }
        cb::CatalogSampleResult sample(const std::string&, const cb::CatalogSampleRequest&) override { return {}; }
        std::uint64_t revision() const override { return 1; }

    private:
        std::vector<cb::CatalogEntry> entries_;
    };
    REQUIRE(rig.session->catalog().add_provider("test_live", std::make_shared<TestLiveCatalogProvider>()).ok());

    // Compute exact content hashes for inline pieces used to test tensor/buffer validation.
    const std::string inline_pieces_toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "All 8 Mechanisms Test"

[[piece]]
name = "buf_producer"
version = 1
description = "Publishes a vec4<f32> buffer and an f32 buffer"
[[piece.resources]]
id = "buf_good"
kind = "buffer"
element = "vec4<f32>"
count = 16
publish = true
[[piece.resources]]
id = "buf_bad"
kind = "buffer"
element = "f32"
count = 16
publish = true
[piece.derive]
passes = [{ entry = "run", workgroups = [1, 1, 1], writes = ["buf_good", "buf_bad"] }]
[piece.files]
derive = "@compute @workgroup_size(1) fn run() {}"

[[piece]]
name = "typed_consumer"
version = 1
description = "Consumes a rank 2..4 f32 tensor and a vec4<f32> buffer"
[[piece.inputs]]
name = "t_in"
kind = "tensor"
dtype = "f32"
rank_min = 2
rank_max = 4
[[piece.inputs]]
name = "b_in"
kind = "buffer"
element = "vec4<f32>"
optional = true
[[piece.params]]
name = "gain"
type = "f32"
default = 1.0
min = 0.0
max = 10.0
[piece.draw]
passes = [{ kind = "render", fragment = "fs" }]
[piece.files]
draw = "@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"

[[piece]]
name = "mini_ui"
version = 1
description = "Minimal inline UI piece"
[piece.ui]
frame_ms = 4.0
[piece.files]
ui = "local function draw(ctx) ui.text('ok') end\nreturn { draw = draw }\n"
)toml";

    auto pieces_parsed = blueprint::parse_toml(inline_pieces_toml);
    REQUIRE(pieces_parsed.ok());
    REQUIRE(pieces_parsed.blueprint.pieces.size() == 3);
    const std::string h_prod = cb::programs::piece_hash(pieces_parsed.blueprint.pieces[0]);
    const std::string h_cons = cb::programs::piece_hash(pieces_parsed.blueprint.pieces[1]);
    const std::string h_ui = cb::programs::piece_hash(pieces_parsed.blueprint.pieces[2]);

    std::string toml = inline_pieces_toml + R"toml(
[[state]]
id = "threshold"
title = "Threshold"
type = "number"
default = 0.5
min = 0.0
max = 2.0

[[state]]
id = "idx_state"
title = "Index"
type = "integer"
default = 0
min = 0
max = 10

[[state]]
id = "picked_idx"
title = "Picked Index"
type = "integer"
default = 0

[[state]]
id = "lo_bound"
title = "Min Bound"
type = "number"
default = 0.0

[[state]]
id = "cmap_state"
title = "Colormap"
type = "text"
default = "viridis"
choices = ["viridis", "magma", "plasma"]

[[control]]
id = "val_slider"
kind = "slider"
title = "Gain Slider"
bind = "value"
options = { min = 0.0, max = 2.0, value = 0.5 }

[[control]]
id = "other_slider"
kind = "slider"
title = "Other Slider"
bind = "value"
options = { min = 0.0, max = 5.0, value = 1.0 }

[[source]]
id = "s_cat"
catalog = "table:run42_metrics"

[[source]]
id = "s_tens"
catalog = "tensor:attn/weights"

[[source]]
id = "s_bad_tens"
catalog = "live:bad_i32"

[[source]]
id = "s_alt_tens"
catalog = "live:good_f32_alt"

[[source]]
id = "s_chain"
from = "s_cat"

[[source]]
id = "s_sliced"
from = "s_tens"
transform = [{ op = "slice", axis = 0, index = 0 }]

[[source]]
id = "s_live"
catalog = "live:placeholder"

[[program]]
id = "wgsl_pixels"
inputs = [{ var = "x", source = "live:a" }]
params = { gain = 1.0 }
output = { kind = "pixels", width = 16, height = 16 }
wgsl = """
struct Params { gain: f32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(1) fn run() { pixels[0] = u32(x[0] * params.gain); }
"""

[[program]]
id = "wgsl_geom"
inputs = [{ var = "x", source = "live:a" }]
output = { kind = "geometry", part = "points", panel = "scene_a", max_count = 16, arrays = ["positions"] }
wgsl = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> count: atomic<u32>;
@compute @workgroup_size(1) fn run() { positions[0] = x[0]; atomicAdd(&count, 1u); }
"""

[[program]]
id = "piece_prod"
piece = { name = "buf_producer", version = 1, from = "inline", hash = ")toml" + h_prod + R"toml(" }

[[program]]
id = "piece_cons"
piece = { name = "typed_consumer", version = 1, from = "inline", hash = ")toml" + h_cons + R"toml(" }
bind = { t_in = "live:good_f32" }
panel = "scene_a"

[[program]]
id = "ui_prog"
piece = { name = "mini_ui", version = 1, from = "inline", hash = ")toml" + h_ui + R"toml(" }
panel = "ui_panel"

[[panel]]
id = "chart"
primitive = "series"
title = "Metrics"
bind = { y = "s_cat.loss" }

[[panel]]
id = "hm"
primitive = "heatmap"
title = "Heatmap"
bind = { values = "s_sliced" }

[[panel]]
id = "scene_a"
primitive = "scene"
title = "Scene A"
bind = { scene = "live:scene" }

[[panel.entity]]
path = "pts"
draw = "points"
bind = { positions = "s_tens" }

[[panel]]
id = "scene_b"
primitive = "scene"
title = "Scene B"
bind = { scene = "live:scene" }

[[panel]]
id = "ui_panel"
primitive = "ui"
title = "UI Panel"

[[panel]]
id = "ui_panel_b"
primitive = "ui"
title = "UI Panel B"

[layout]
split = "vertical"
children = [
  { split = "horizontal", children = ["chart", "hm", "ui_panel", "ui_panel_b"] },
  { split = "horizontal", children = ["scene_a", "scene_b", "val_slider", "other_slider"] }
]
)toml";

    rig.load_toml(toml);
    auto check_graph_has = [&](const std::string& fn, const std::string& fp, const std::string& tn,
                               const std::string& tp) {
        const NodeGraphModel g = build_node_graph(rig.current_bp());
        return g.has_edge(fn, fp, tn, tp);
    };

    // ------------------------------------------------------------------------
    // Mechanism 1: Catalog Origin (catalog -> source.in)
    // ------------------------------------------------------------------------
    {
        REQUIRE_MESSAGE(rig.pane->graph_connect("catalog:tensor:attn/weights", "out", "source:s_live", "in"),
                        rig.pane->error().message);
        const auto bp1 = rig.current_bp();
        REQUIRE(bp1.find_source("s_live")->catalog.has_value());
        CHECK(*bp1.find_source("s_live")->catalog == "tensor:attn/weights");
        CHECK(check_graph_has("catalog:tensor:attn/weights", "out", "source:s_live", "in"));

        // Disconnecting a source's sole origin is refused by blueprint.source_form, leaving blueprint untouched.
        const std::string before_fail = rig.current_toml();
        CHECK_FALSE(rig.pane->graph_disconnect("catalog:tensor:attn/weights", "out", "source:s_live", "in"));
        CHECK_FALSE(rig.pane->error().code.empty());
        CHECK(rig.current_toml() == before_fail);

        REQUIRE(rig.pane->undo());
        CHECK(*rig.current_bp().find_source("s_live")->catalog == "live:placeholder");
        REQUIRE(rig.pane->redo());
        CHECK(*rig.current_bp().find_source("s_live")->catalog == "tensor:attn/weights");
    }

    // ------------------------------------------------------------------------
    // Mechanism 2: Source Chain (source -> source.in) + cycle refusal
    // ------------------------------------------------------------------------
    {
        REQUIRE_MESSAGE(rig.pane->graph_connect("source:s_tens", "out", "source:s_chain", "in"),
                        rig.pane->error().message);
        CHECK(*rig.current_bp().find_source("s_chain")->from == "s_tens");
        CHECK(check_graph_has("source:s_tens", "out", "source:s_chain", "in"));

        // Attempting a cycle s_chain -> s_tens must be refused (blueprint.cycle) and leave blueprint untouched.
        const std::string before_cycle = rig.current_toml();
        CHECK_FALSE(rig.pane->graph_connect("source:s_chain", "out", "source:s_tens", "in"));
        CHECK(rig.pane->error().code == "blueprint.cycle");
        CHECK(rig.current_toml() == before_cycle);

        REQUIRE(rig.pane->undo());
        CHECK(*rig.current_bp().find_source("s_chain")->from == "s_cat");
        REQUIRE(rig.pane->redo());
        CHECK(*rig.current_bp().find_source("s_chain")->from == "s_tens");
    }

    // ------------------------------------------------------------------------
    // Mechanism 3: Program Input (WGSL + Piece tensor dtype/rank + buffer ElementLayout)
    // ------------------------------------------------------------------------
    {
        // 3a. Standalone WGSL program input rewired to another catalog.
        REQUIRE_MESSAGE(rig.pane->graph_connect("catalog:live:scene", "out", "program:wgsl_pixels", "x"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_program("wgsl_pixels")->inputs[0].source == "live:scene");
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp().find_program("wgsl_pixels")->inputs[0].source == "live:a");
        REQUIRE(rig.pane->redo());

        // 3b. Piece instance buffer port: valid vec4<f32> succeeds; incompatible f32 refused.
        REQUIRE_MESSAGE(rig.pane->graph_connect("program:piece_prod", "buf_good", "program:piece_cons", "b_in"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_program("piece_cons")->bind.at("b_in") == "program:piece_prod/buf_good");
        CHECK(check_graph_has("program:piece_prod", "buf_good", "program:piece_cons", "b_in"));

        // Incompatible buffer ElementLayout (f32 into vec4<f32>) must be refused by complete_instance().
        const std::string before_bad_buf = rig.current_toml();
        CHECK_FALSE(rig.pane->graph_connect("program:piece_prod", "buf_bad", "program:piece_cons", "b_in"));
        CHECK_FALSE(rig.pane->error().code.empty());
        CHECK(rig.current_toml() == before_bad_buf);

        // Valid tensor rewire (f32 rank 2 into f32 rank 2..4) succeeds!
        REQUIRE_MESSAGE(rig.pane->graph_connect("catalog:live:good_f32_alt", "out", "program:piece_cons", "t_in"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_program("piece_cons")->bind.at("t_in") == "live:good_f32_alt");
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp().find_program("piece_cons")->bind.at("t_in") == "live:good_f32");

        // Incompatible tensor dtype/rank (i32 rank 1 into f32 rank 2..4) must be refused by complete_instance()!
        const std::string before_bad_tens = rig.current_toml();
        CHECK_FALSE(rig.pane->graph_connect("catalog:live:bad_i32", "out", "program:piece_cons", "t_in"));
        CHECK(rig.pane->error().code == "piece.bad_binding");
        CHECK(rig.current_toml() == before_bad_tens);

        // Disconnect optional buffer input b_in, then Undo and Redo.
        REQUIRE_MESSAGE(rig.pane->graph_disconnect("program:piece_prod", "buf_good", "program:piece_cons", "b_in"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_program("piece_cons")->bind.count("b_in") == 0);
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp().find_program("piece_cons")->bind.at("b_in") == "program:piece_prod/buf_good");
        REQUIRE(rig.pane->redo());
        CHECK(rig.current_bp().find_program("piece_cons")->bind.count("b_in") == 0);
    }

    // ------------------------------------------------------------------------
    // Mechanism 4: Live Bridge (standalone pixels/tensor program.out -> source.in)
    // ------------------------------------------------------------------------
    {
        REQUIRE_MESSAGE(rig.pane->graph_connect("program:wgsl_pixels", "out", "source:s_live", "in"),
                        rig.pane->error().message);
        CHECK(*rig.current_bp().find_source("s_live")->catalog == "live:program.wgsl_pixels");
        const NodeGraphModel g = build_node_graph(rig.current_bp());
        CHECK(g.has_edge("program:wgsl_pixels", "out", "source:s_live", "in"));
        bool found_live_bridge = false;
        for (const auto& e : g.edges) {
            if (e.from_node == "program:wgsl_pixels" && e.to_node == "source:s_live" &&
                e.kind == EdgeKind::live_bridge) {
                found_live_bridge = true;
            }
        }
        CHECK(found_live_bridge);
        REQUIRE(rig.pane->undo());
        CHECK(*rig.current_bp().find_source("s_live")->catalog == "tensor:attn/weights");
        REQUIRE(rig.pane->redo());
    }

    // ------------------------------------------------------------------------
    // Mechanism 5: Program Panel (piece.draw / piece.ui / wgsl_geom.geometry -> panel.program)
    // ------------------------------------------------------------------------
    {
        // Unbound draw/ui pins are exposed even when Program::panel is unset.
        {
            blueprint::Blueprint draft_bp = rig.current_bp();
            for (auto& pr : draft_bp.programs) {
                if (pr.id == "piece_cons" || pr.id == "ui_prog") pr.panel.reset();
            }
            const NodeGraphModel draft_g = build_node_graph(draft_bp);
            REQUIRE(draft_g.find_node("program:piece_cons") != nullptr);
            CHECK(draft_g.find_node("program:piece_cons")->find_pin("draw", PinDirection::output) != nullptr);
            REQUIRE(draft_g.find_node("program:ui_prog") != nullptr);
            CHECK(draft_g.find_node("program:ui_prog")->find_pin("ui", PinDirection::output) != nullptr);
        }

        // Scene drawing piece rewired scene_a -> scene_b (disconnect refused by blueprint.missing_key).
        REQUIRE_MESSAGE(rig.pane->graph_connect("program:piece_cons", "draw", "panel:scene_b", "program"),
                        rig.pane->error().message);
        REQUIRE(rig.current_bp().find_program("piece_cons")->panel.has_value());
        CHECK(*rig.current_bp().find_program("piece_cons")->panel == "scene_b");
        CHECK(check_graph_has("program:piece_cons", "draw", "panel:scene_b", "program"));
        CHECK_FALSE(rig.pane->graph_disconnect("program:piece_cons", "draw", "panel:scene_b", "program"));
        CHECK_FALSE(rig.pane->error().code.empty());
        REQUIRE(rig.pane->undo());
        CHECK(*rig.current_bp().find_program("piece_cons")->panel == "scene_a");
        REQUIRE(rig.pane->redo());
        CHECK(*rig.current_bp().find_program("piece_cons")->panel == "scene_b");

        // UI piece rewired from ui_panel -> ui_panel_b (and disconnecting a UI piece's panel is refused).
        REQUIRE_MESSAGE(rig.pane->graph_connect("program:ui_prog", "ui", "panel:ui_panel_b", "program"),
                        rig.pane->error().message);
        CHECK(*rig.current_bp().find_program("ui_prog")->panel == "ui_panel_b");
        CHECK(check_graph_has("program:ui_prog", "ui", "panel:ui_panel_b", "program"));
        CHECK_FALSE(rig.pane->graph_disconnect("program:ui_prog", "ui", "panel:ui_panel_b", "program"));
        CHECK_FALSE(rig.pane->error().code.empty());
        REQUIRE(rig.pane->undo());
        CHECK(*rig.current_bp().find_program("ui_prog")->panel == "ui_panel");

        // Standalone geometry program moved from scene_a -> scene_b.
        REQUIRE_MESSAGE(rig.pane->graph_connect("program:wgsl_geom", "geometry", "panel:scene_b", "program"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_program("wgsl_geom")->output.panel == "scene_b");
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp().find_program("wgsl_geom")->output.panel == "scene_a");
        REQUIRE(rig.pane->redo());
    }

    // ------------------------------------------------------------------------
    // Mechanism 6: Panel & Entity Binding (including compound catalog -> panel!)
    // ------------------------------------------------------------------------
    {
        // 6a. Direct source -> panel.x connect & disconnect.
        REQUIRE_MESSAGE(rig.pane->graph_connect("source:s_cat", "out", "panel:chart", "x"),
                        rig.pane->error().message);
        REQUIRE(rig.current_bp().find_panel("chart")->bind.count("x") == 1);
        CHECK(rig.current_bp().find_panel("chart")->bind.at("x").bindings.front() == "s_cat.step");
        REQUIRE_MESSAGE(rig.pane->graph_disconnect("source:s_cat", ".step", "panel:chart", "x"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_panel("chart")->bind.count("x") == 0);
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp().find_panel("chart")->bind.count("x") == 1);

        // 6b. Compound catalog -> panel: create a fresh catalog node not yet wrapped by any source.
        // Remove s_bad_tens first so catalog:tensor:bad_i32/ids has no wrapper source, then connect
        // catalog:table:run42_metrics? Wait: s_cat already wraps table:run42_metrics, so let's add a
        // second parquet file or remove s_cat -> test on a fresh panel bind with a new catalog!
        // Even cleaner: remove s_bad_tens -> no source wraps tensor:bad_i32/ids, then wire
        // catalog:tensor:bad_i32/ids directly to panel:ui_panel.+bind!
        REQUIRE_MESSAGE(rig.pane->graph_delete_nodes({"source:s_bad_tens"}), rig.pane->error().message);
        // Wire catalog:live:scene (referenced by scene_a.bind.scene, with NO [[source]] wrapper)
        // directly to panel:ui_panel.+bind -> creates a new [[source]] AND binds panel:ui_panel
        // in ONE atomic undo group!
        const size_t sources_before = rig.current_bp().sources.size();
        const size_t steps_before = rig.undo_steps();
        REQUIRE_MESSAGE(rig.pane->graph_connect("catalog:live:scene", "out", "panel:ui_panel", "+bind"),
                        rig.pane->error().message);
        CHECK(rig.undo_steps() == steps_before + 1);
        CHECK(rig.current_bp().sources.size() == sources_before + 1);
        CHECK_FALSE(rig.current_bp().find_panel("ui_panel")->bind.empty());
        // Single Undo reverts BOTH panel.patch AND source.add!
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp().sources.size() == sources_before);
        CHECK(rig.current_bp().find_panel("ui_panel")->bind.empty());
        REQUIRE(rig.pane->redo());
        CHECK(rig.current_bp().sources.size() == sources_before + 1);
        CHECK_FALSE(rig.current_bp().find_panel("ui_panel")->bind.empty());

        // 6c. Entity slot binding & moving entity to scene_b via entity.scene -> panel:scene_b.entities.
        REQUIRE_MESSAGE(rig.pane->graph_connect("source:s_sliced", "out", "entity:scene_a/pts", "values"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_panel("scene_a")->entities[0].slots.count("values") == 1);
        REQUIRE_MESSAGE(rig.pane->graph_disconnect("source:s_sliced", "out", "entity:scene_a/pts", "values"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_panel("scene_a")->entities[0].slots.count("values") == 0);

        REQUIRE_MESSAGE(rig.pane->graph_connect("entity:scene_a/pts", "scene", "panel:scene_b", "entities"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_panel("scene_a")->entities.empty());
        REQUIRE(rig.current_bp().find_panel("scene_b")->entities.size() == 1);
        REQUIRE(rig.pane->undo());
        REQUIRE(rig.current_bp().find_panel("scene_a")->entities.size() == 1);
        CHECK(rig.current_bp().find_panel("scene_b")->entities.empty());
    }

    // ------------------------------------------------------------------------
    // Mechanism 7: State Write (control.write -> state.write & panel.pick -> state.write)
    // ------------------------------------------------------------------------
    {
        // 7a. Slider (initially bind = "value" with options.value = 0.5) -> state:threshold.write.
        REQUIRE_MESSAGE(rig.pane->graph_connect("control:val_slider", "write", "state:threshold", "write"),
                        rig.pane->error().message);
        const auto bp_ctrl = rig.current_bp();
        const auto* ctrl = bp_ctrl.find_control("val_slider");
        REQUIRE(ctrl != nullptr);
        CHECK(ctrl->bind == "state:threshold");
        CHECK_FALSE(ctrl->options.value.has_value());
        CHECK(check_graph_has("control:val_slider", "write", "state:threshold", "write"));

        REQUIRE_MESSAGE(rig.pane->graph_disconnect("control:val_slider", "write", "state:threshold", "write"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_control("val_slider")->bind == "value");
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp().find_control("val_slider")->bind == "state:threshold");

        // 7b. Scene panel pick -> state:picked_idx.write.
        REQUIRE_MESSAGE(rig.pane->graph_connect("panel:scene_b", "pick", "state:picked_idx", "write"),
                        rig.pane->error().message);
        const auto bp_sel = rig.current_bp();
        REQUIRE(bp_sel.find_panel("scene_b")->options.select.has_value());
        CHECK(bp_sel.find_panel("scene_b")->options.select->state == "picked_idx");
        CHECK(bp_sel.find_panel("scene_b")->options.select->field == "index");

        REQUIRE_MESSAGE(rig.pane->graph_disconnect("panel:scene_b", "pick", "state:picked_idx", "write"),
                        rig.pane->error().message);
        CHECK_FALSE(rig.current_bp().find_panel("scene_b")->options.select.has_value());
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp().find_panel("scene_b")->options.select.has_value());
    }

    // ------------------------------------------------------------------------
    // Mechanism 8: Reference (state/control/selection -> transform, control option, param, panel option, entity)
    // ------------------------------------------------------------------------
    {
        // 8a. state:idx_state.value -> source:s_sliced.step[0].index
        REQUIRE_MESSAGE(rig.pane->graph_connect("state:idx_state", "value", "source:s_sliced", "step[0].index"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_source("s_sliced")->transforms[0].references.count("index") == 1);
        REQUIRE_MESSAGE(rig.pane->graph_disconnect("state:idx_state", "value", "source:s_sliced", "step[0].index"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_source("s_sliced")->transforms[0].references.count("index") == 0);
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp().find_source("s_sliced")->transforms[0].references.count("index") == 1);

        // 8b. state:lo_bound.value -> control:other_slider.ref:min (and self-reference cycle refusal).
        REQUIRE_MESSAGE(rig.pane->graph_connect("state:lo_bound", "value", "control:other_slider", "ref:min"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_control("other_slider")->options.references.count("min") == 1);
        // Self-reference control:other_slider.value -> control:other_slider.ref:max must be refused!
        const std::string before_ref_cycle = rig.current_toml();
        CHECK_FALSE(rig.pane->graph_connect("control:other_slider", "value", "control:other_slider", "ref:max"));
        CHECK_FALSE(rig.pane->error().code.empty());
        CHECK(rig.current_toml() == before_ref_cycle);
        REQUIRE_MESSAGE(rig.pane->graph_disconnect("state:lo_bound", "value", "control:other_slider", "ref:min"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_control("other_slider")->options.references.count("min") == 0);

        // 8c. state:threshold.value -> program:wgsl_pixels.param:gain
        REQUIRE_MESSAGE(rig.pane->graph_connect("state:threshold", "value", "program:wgsl_pixels", "param:gain"),
                        rig.pane->error().message);
        CHECK(blueprint::is_reference(rig.current_bp().find_program("wgsl_pixels")->params.at("gain")));
        REQUIRE_MESSAGE(rig.pane->graph_disconnect("state:threshold", "value", "program:wgsl_pixels", "param:gain"),
                        rig.pane->error().message);
        CHECK_FALSE(blueprint::is_reference(rig.current_bp().find_program("wgsl_pixels")->params.at("gain")));

        // 8d. state:cmap_state.value -> panel:hm.ref:colormap
        REQUIRE_MESSAGE(rig.pane->graph_connect("state:cmap_state", "value", "panel:hm", "ref:colormap"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_panel("hm")->options.references.count("colormap") == 1);
        REQUIRE_MESSAGE(rig.pane->graph_disconnect("state:cmap_state", "value", "panel:hm", "ref:colormap"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_panel("hm")->options.references.count("colormap") == 0);

        // 8e. panel:scene_a.pick -> entity:scene_a/pts.ref:highlight
        REQUIRE_MESSAGE(rig.pane->graph_connect("panel:scene_a", "pick", "entity:scene_a/pts", "ref:highlight"),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_panel("scene_a")->entities[0].options.contains("highlight"));
        REQUIRE_MESSAGE(rig.pane->graph_disconnect("panel:scene_a", "pick", "entity:scene_a/pts", "ref:highlight"),
                        rig.pane->error().message);
        CHECK_FALSE(rig.current_bp().find_panel("scene_a")->entities[0].options.contains("highlight"));
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_bp().find_panel("scene_a")->entities[0].options.contains("highlight"));
    }
}

TEST_CASE("node_editor: node add, layout-safe delete, refusals, and interleaved Canvas + Agent + Graph undo/redo") {
    SessionGraphRig rig = open_session_rig("add_delete_interleaved", false, true);

    const std::string base_toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Node Add Delete Test"

[[piece]]
name = "simple_ui"
version = 1
description = "Inline piece with no required inputs"
[piece.ui]
frame_ms = 4.0
[piece.files]
ui = "local function draw(ctx) ui.text('hi') end\nreturn { draw = draw }\n"

[[source]]
id = "metrics"
catalog = "table:run42_metrics"

[[panel]]
id = "curves"
primitive = "series"
title = "Curves"
bind = { x = "metrics.step", y = "metrics.loss" }

[layout]
panel = "curves"
)toml";
    rig.load_toml(base_toml);

    // 1. Add Source (from catalog and derived from existing source, verifying collision-free IDs).
    {
        NodeAddRequest req;
        req.kind = NodeAddRequest::Kind::source_catalog;
        req.arg = "tensor:attn/weights";
        REQUIRE_MESSAGE(rig.pane->graph_add_node(req), rig.pane->error().message);
        CHECK(rig.current_bp().sources.size() == 2);

        NodeAddRequest req2;
        req2.kind = NodeAddRequest::Kind::source_from;
        req2.arg = "metrics";
        REQUIRE_MESSAGE(rig.pane->graph_add_node(req2), rig.pane->error().message);
        CHECK(rig.current_bp().sources.size() == 3);
    }

    // 2. Add State for all 5 types: number, integer, boolean, text, range.
    for (const char* st : {"number", "integer", "boolean", "text", "range"}) {
        NodeAddRequest req;
        req.kind = NodeAddRequest::Kind::state;
        req.arg = st;
        REQUIRE_MESSAGE(rig.pane->graph_add_node(req), "state " << st << ": " << rig.pane->error().message);
    }
    CHECK(rig.current_bp().states.size() == 5);

    // 3. Add Control (placed in [layout] so blueprint validates cleanly).
    {
        NodeAddRequest req;
        req.kind = NodeAddRequest::Kind::control_slider;
        req.arg = "";
        REQUIRE_MESSAGE(rig.pane->graph_add_node(req), rig.pane->error().message);
        CHECK(rig.current_bp().controls.size() == 1);
        CHECK(blueprint::validate(rig.current_bp()).ok());
    }

    // 4. Add Panels (scene + ui), verifying [layout] remains valid.
    {
        NodeAddRequest req_scene;
        req_scene.kind = NodeAddRequest::Kind::panel;
        req_scene.arg = "scene";
        REQUIRE_MESSAGE(rig.pane->graph_add_node(req_scene), rig.pane->error().message);

        NodeAddRequest req_ui;
        req_ui.kind = NodeAddRequest::Kind::panel;
        req_ui.arg = "ui";
        REQUIRE_MESSAGE(rig.pane->graph_add_node(req_ui), rig.pane->error().message);
        CHECK(rig.current_bp().panels.size() == 3);
        CHECK(blueprint::validate(rig.current_bp()).ok());
    }

    // 5. Add inline Piece (auto-binds to UI panel).
    {
        NodeAddRequest req;
        req.kind = NodeAddRequest::Kind::piece;
        req.arg = "inline/simple_ui@1";
        REQUIRE_MESSAGE(rig.pane->graph_add_node(req), rig.pane->error().message);
        REQUIRE(rig.current_bp().programs.size() == 1);
        CHECK(rig.current_bp().programs[0].panel.has_value());
        CHECK(blueprint::validate(rig.current_bp()).ok());
    }

    // 6. Add Scene Entity into the newly created scene panel.
    std::string scene_panel_id;
    for (const auto& p : rig.current_bp().panels)
        if (p.primitive == blueprint::Primitive::scene) scene_panel_id = p.id;
    REQUIRE_FALSE(scene_panel_id.empty());
    {
        NodeAddRequest req;
        req.kind = NodeAddRequest::Kind::entity;
        req.arg = "points";
        req.target_panel = scene_panel_id;
        REQUIRE_MESSAGE(rig.pane->graph_add_node(req), rig.pane->error().message);
        REQUIRE(rig.current_bp().find_panel(scene_panel_id)->entities.size() == 1);
        CHECK(blueprint::validate(rig.current_bp()).ok());
    }

    // 7. Refusals: virtual nodes cannot be deleted; referenced source cannot be deleted.
    {
        const std::string before = rig.current_toml();
        CHECK_FALSE(rig.pane->graph_delete_nodes({"catalog:table:run42_metrics"}));
        CHECK_FALSE(rig.pane->error().code.empty());
        CHECK_FALSE(rig.pane->graph_delete_nodes({"state:cursor"}));
        CHECK_FALSE(rig.pane->error().code.empty());
        // Source `metrics` is still referenced by `curves` and derived source -> source.in_use refusal.
        CHECK_FALSE(rig.pane->graph_delete_nodes({"source:metrics"}));
        CHECK_FALSE(rig.pane->error().code.empty());
        CHECK(rig.current_toml() == before);
    }

    // 8. Delete panel & control cleanly removes them from [layout] and passes blueprint::validate!
    {
        const std::string ctrl_id = rig.current_bp().controls[0].id;
        const std::string ent_path = rig.current_bp().find_panel(scene_panel_id)->entities[0].path;
        REQUIRE_MESSAGE(rig.pane->graph_delete_nodes({"entity:" + scene_panel_id + "/" + ent_path}),
                        rig.pane->error().message);
        CHECK(rig.current_bp().find_panel(scene_panel_id)->entities.empty());

        REQUIRE_MESSAGE(rig.pane->graph_delete_nodes({"panel:" + scene_panel_id}), rig.pane->error().message);
        CHECK(rig.current_bp().find_panel(scene_panel_id) == nullptr);
        CHECK(blueprint::validate(rig.current_bp()).ok());

        REQUIRE_MESSAGE(rig.pane->graph_delete_nodes({"control:" + ctrl_id}), rig.pane->error().message);
        CHECK(rig.current_bp().find_control(ctrl_id) == nullptr);
        CHECK(blueprint::validate(rig.current_bp()).ok());

        // Entity add with no scene panel left must cleanly refuse.
        NodeAddRequest bad_ent;
        bad_ent.kind = NodeAddRequest::Kind::entity;
        bad_ent.arg = "points";
        CHECK_FALSE(rig.pane->graph_add_node(bad_ent));
        CHECK_FALSE(rig.pane->error().code.empty());
    }

    // 9. Interleaved Canvas + Agent + Graph Undo/Redo on shared workspace history.
    {
        const std::string snap0 = rig.current_toml();
        const size_t base_steps = rig.undo_steps();

        // Step A (Canvas): edit panel title via Canvas Properties (BuilderPane::set_title).
        rig.pane->focus_panel("curves");
        REQUIRE_MESSAGE(rig.pane->set_title("Loss Plot"), rig.pane->error().message);
        const std::string snap1 = rig.current_toml();
        CHECK(rig.undo_steps() == base_steps + 1);

        // Step B (Agent): invoke state.create directly from CommandOrigin::agent.
        rig.session->set_review(cb::CommandOrigin::agent, false);
        const auto ag = rig.invoke("state.create",
                                   {{"id", "agent_gain"}, {"type", "number"}, {"default", 1.5}},
                                   cb::CommandOrigin::agent);
        REQUIRE_MESSAGE(ag.ok, ag.error.message);
        rig.pane->update();
        const std::string snap2 = rig.current_toml();
        CHECK(rig.undo_steps() == base_steps + 2);

        // Step C (Graph): commit node position drag.
        REQUIRE_MESSAGE(rig.pane->graph_commit_positions({{"panel:curves", {320.0, 140.0}}}),
                        rig.pane->error().message);
        const std::string snap3 = rig.current_toml();
        CHECK(rig.undo_steps() == base_steps + 3);

        // Step D (Graph): delete the agent-created state node.
        REQUIRE_MESSAGE(rig.pane->graph_delete_nodes({"state:agent_gain"}), rig.pane->error().message);
        const std::string snap4 = rig.current_toml();
        CHECK(rig.undo_steps() == base_steps + 4);
        CHECK(rig.current_bp().find_state("agent_gain") == nullptr);

        // Undo all 4 interleaved steps and check every snapshot byte-for-byte.
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_toml() == snap3);
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_toml() == snap2);
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_toml() == snap1);
        REQUIRE(rig.pane->undo());
        CHECK(rig.current_toml() == snap0);

        // Redo all 4 interleaved steps back to snap4.
        REQUIRE(rig.pane->redo());
        CHECK(rig.current_toml() == snap1);
        REQUIRE(rig.pane->redo());
        CHECK(rig.current_toml() == snap2);
        REQUIRE(rig.pane->redo());
        CHECK(rig.current_toml() == snap3);
        REQUIRE(rig.pane->redo());
        CHECK(rig.current_toml() == snap4);
    }
}

TEST_CASE("node_editor: headless ImGui mouse pin-drag wiring, node drag persistence, pure click, Delete key, and Undo/Redo snap-back") {
    SessionGraphRig rig = open_session_rig("headless_mouse_edit", false, true);

    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Mouse Interaction Blueprint"

[[state]]
id = "unused_flag"
title = "Unused Flag"
type = "boolean"
default = false

[[source]]
id = "metrics"
catalog = "table:run42_metrics"

[[panel]]
id = "chart"
primitive = "series"
title = "Metrics Chart"
bind = { y = "metrics.loss" }

[layout]
panel = "chart"
)toml";
    rig.load_toml(toml, "mouse_test");
    REQUIRE(rig.pane->open_blueprint().has_value());
    REQUIRE_FALSE(rig.pane->open_blueprint()->dirty);

    HeadlessImGui ui(1440.0f, 900.0f);
    ui.draw_frame(*rig.pane);
    ui.draw_frame(*rig.pane);

    // 1. Mode bar exposes + Add, Auto Layout, and Reset View.
    BlueprintRect add_rect, auto_rect, reset_rect;
    CHECK(rig.pane->item_rect("graph:add", &add_rect));
    CHECK(rig.pane->item_rect("graph:auto_layout", &auto_rect));
    CHECK(rig.pane->item_rect("graph:reset_view", &reset_rect));

    // 2. Pure click selection emits zero commands and keeps Document::dirty() false.
    BlueprintRect chart_rect0;
    REQUIRE(rig.pane->item_rect("graph:node:panel:chart", &chart_rect0));
    const size_t steps_after_load = rig.undo_steps();
    ui.click_point(*rig.pane, chart_rect0.x + chart_rect0.w * 0.5f, chart_rect0.y + 12.0f);
    CHECK(rig.pane->selected_graph_node() == "panel:chart");
    CHECK(rig.pane->focused_panel() == "chart");
    CHECK(rig.undo_steps() == steps_after_load);
    CHECK_FALSE(rig.pane->open_blueprint()->dirty);

    // 3. Mouse drag from output pin source:metrics:out -> input pin panel:chart:x creates a wire.
    BlueprintRect src_out_pin, dst_x_pin;
    REQUIRE(rig.pane->item_rect("graph:pin:source:metrics:out", &src_out_pin));
    REQUIRE(rig.pane->item_rect("graph:pin:panel:chart:x", &dst_x_pin));
    drag_mouse(ui, *rig.pane, src_out_pin.x + src_out_pin.w * 0.5f, src_out_pin.y + src_out_pin.h * 0.5f,
               dst_x_pin.x + dst_x_pin.w * 0.5f, dst_x_pin.y + dst_x_pin.h * 0.5f, 14);

    REQUIRE(rig.current_bp().find_panel("chart")->bind.count("x") == 1);
    CHECK(rig.current_bp().find_panel("chart")->bind.at("x").bindings.front() == "metrics.step");
    CHECK(rig.undo_steps() == steps_after_load + 1);
    CHECK(rig.pane->open_blueprint()->dirty);

    // 4. Mouse drag of node panel:chart persists coordinates in x.node_editor in ONE undo step.
    BlueprintRect chart_before_drag;
    REQUIRE(rig.pane->item_rect("graph:node:panel:chart", &chart_before_drag));
    const float drag_x0 = chart_before_drag.x + chart_before_drag.w * 0.5f;
    const float drag_y0 = chart_before_drag.y + 12.0f;
    drag_mouse(ui, *rig.pane, drag_x0, drag_y0, drag_x0 + 110.0f, drag_y0 + 75.0f, 12);

    CHECK(rig.undo_steps() == steps_after_load + 2);
    REQUIRE(blueprint_has_node_editor_layout(rig.current_bp()));
    check_node_editor_ext_valid(rig.current_bp().x);
    CHECK(rig.current_bp().x["node_editor"]["pos"].contains("panel:chart"));

    BlueprintRect chart_after_drag;
    REQUIRE(rig.pane->item_rect("graph:node:panel:chart", &chart_after_drag));
    CHECK(std::fabs((chart_after_drag.x - chart_before_drag.x) - 110.0f) < 12.0f);
    CHECK(std::fabs((chart_after_drag.y - chart_before_drag.y) - 75.0f) < 12.0f);

    // 5. Cmd/Ctrl+Z undoes node drag and snaps node immediately back to pre-drag coordinates!
    press_key(ui, *rig.pane, ImGuiKey_Z, ImGuiMod_Ctrl);
    CHECK(rig.undo_steps() == steps_after_load + 1);
    CHECK_FALSE(blueprint_has_node_editor_layout(rig.current_bp()));
    BlueprintRect chart_after_undo;
    REQUIRE(rig.pane->item_rect("graph:node:panel:chart", &chart_after_undo));
    CHECK(std::fabs(chart_after_undo.x - chart_before_drag.x) < 2.0f);
    CHECK(std::fabs(chart_after_undo.y - chart_before_drag.y) < 2.0f);

    // 6. Shift+Cmd/Ctrl+Z redoes node drag and moves node back to dragged coordinates!
    press_key(ui, *rig.pane, ImGuiKey_Z, ImGuiMod_Ctrl | ImGuiMod_Shift);
    CHECK(rig.undo_steps() == steps_after_load + 2);
    CHECK(blueprint_has_node_editor_layout(rig.current_bp()));
    BlueprintRect chart_after_redo;
    REQUIRE(rig.pane->item_rect("graph:node:panel:chart", &chart_after_redo));
    CHECK(std::fabs(chart_after_redo.x - chart_after_drag.x) < 2.0f);
    CHECK(std::fabs(chart_after_redo.y - chart_after_drag.y) < 2.0f);

    // 7. Clicking Auto Layout in the mode bar clears x.node_editor and restores automatic layout.
    REQUIRE(rig.pane->item_rect("graph:auto_layout", &auto_rect));
    ui.click_point(*rig.pane, auto_rect.x + auto_rect.w * 0.5f, auto_rect.y + auto_rect.h * 0.5f);
    ui.draw_frame(*rig.pane);
    CHECK_FALSE(blueprint_has_node_editor_layout(rig.current_bp()));

    // 8. Select wire and press Delete key to disconnect it, then Cmd/Ctrl+Z restores it.
    BlueprintRect edge_rect;
    REQUIRE(rig.pane->item_rect("graph:edge:source:metrics:.step->panel:chart:x", &edge_rect));
    ui.click_point(*rig.pane, edge_rect.x + edge_rect.w * 0.5f, edge_rect.y + edge_rect.h * 0.5f);
    press_key(ui, *rig.pane, ImGuiKey_Delete);
    CHECK(rig.current_bp().find_panel("chart")->bind.count("x") == 0);
    press_key(ui, *rig.pane, ImGuiKey_Z, ImGuiMod_Ctrl);
    CHECK(rig.current_bp().find_panel("chart")->bind.count("x") == 1);

    // 9. Select unused state node and press Delete key to remove it, then Cmd/Ctrl+Z restores it.
    BlueprintRect state_rect;
    REQUIRE(rig.pane->item_rect("graph:node:state:unused_flag", &state_rect));
    ui.click_point(*rig.pane, state_rect.x + state_rect.w * 0.5f, state_rect.y + 12.0f);
    CHECK(rig.pane->selected_graph_node() == "state:unused_flag");
    press_key(ui, *rig.pane, ImGuiKey_Delete);
    CHECK(rig.current_bp().find_state("unused_flag") == nullptr);
    press_key(ui, *rig.pane, ImGuiKey_Z, ImGuiMod_Ctrl);
    CHECK(rig.current_bp().find_state("unused_flag") != nullptr);
}

TEST_CASE("node_editor: F1 merge patch reference rewire clears stale keys across all patch sites") {
    SessionGraphRig rig = open_session_rig("f1_ref_rewire", false, true);

    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "F1 Merge Patch Reference Rewire"

[[state]]
id = "s_gain"
type = "number"
default = 1.5
min = 0.0
max = 5.0

[[state]]
id = "rng_a"
type = "range"
default = [0.0, 2.0]
min = 0.0
max = 10.0

[[state]]
id = "rng_b"
type = "range"
default = [1.0, 4.0]
min = 0.0
max = 10.0

[[state]]
id = "src_sel_a"
type = "text"
default = "s_tens"
choices = ["s_tens", "s_tens_b"]

[[state]]
id = "src_sel_b"
type = "text"
default = "s_tens_b"
choices = ["s_tens", "s_tens_b"]

[[control]]
id = "c_gain"
kind = "slider"
bind = "value"
options = { min = 0.0, max = 5.0, value = 1.0 }

[[control]]
id = "c_target"
kind = "slider"
bind = "value"
options = { min = { control = "c_gain", default = 0.0 }, max = 10.0, value = 2.0 }

[[control]]
id = "transport"
kind = "transport"
bind = "cursor"

[[source]]
id = "s_cat"
catalog = "table:run42_metrics"

[[source]]
id = "s_tens"
catalog = "tensor:attn/weights"
transform = [{ op = "slice", axis = 0, index = 0 }, { op = "slice", axis = 0, index = 0 }]

[[source]]
id = "s_tens_b"
catalog = "tensor:attn/weights"
transform = [{ op = "slice", axis = 0, index = 1 }, { op = "slice", axis = 0, index = 0 }]

[[program]]
id = "wgsl_p"
inputs = [{ var = "x", source = "live:a" }]
params = { gain = { control = "c_gain", default = 1.0 } }
output = { kind = "pixels", width = 16, height = 16 }
wgsl = """
struct Params { gain: f32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(1) fn run() { pixels[0] = u32(x[0] * params.gain); }
"""

[[panel]]
id = "txt"
primitive = "text"
options = { format = "v={v}", fields = { v = { control = "c_gain", default = 1.0 } } }

[[panel]]
id = "hm"
primitive = "heatmap"
bind = { values = { state = "src_sel_a", default = "s_tens" } }
options = { range = { state = "rng_a", default = [0.0, 2.0] } }

[[panel]]
id = "chart"
primitive = "series"
bind = { x = "s_cat.step", y = "s_cat.loss" }
options = { x_range = { state = "rng_a", default = [0.0, 2.0] } }

[[panel]]
id = "scene_p"
primitive = "scene"
bind = { scene = "live:scene" }

[layout]
split = "vertical"
children = [
  { split = "horizontal", children = ["txt", "hm", "chart", "scene_p"] },
  { split = "horizontal", children = ["c_gain", "c_target", "transport"] }
]
)toml";
    rig.load_toml(toml, "f1_rewire");

    // 1. program.params: control(+default) -> state:cursor(+field) -> plain state -> selection(+field) -> control
    REQUIRE_MESSAGE(rig.pane->graph_connect("state:cursor", "value", "program:wgsl_p", "param:gain"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& pv = bp.find_program("wgsl_p")->params.at("gain");
        REQUIRE(blueprint::is_reference(pv));
        const auto& r = std::get<blueprint::Reference>(pv);
        CHECK(r.kind == blueprint::Reference::Kind::state);
        CHECK(r.target == "cursor");
        REQUIRE(r.field.has_value());
        CHECK(*r.field == "step");
        CHECK(r.fallback.is_null());
    }
    REQUIRE_MESSAGE(rig.pane->graph_connect("state:s_gain", "value", "program:wgsl_p", "param:gain"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& r = std::get<blueprint::Reference>(bp.find_program("wgsl_p")->params.at("gain"));
        CHECK(r.kind == blueprint::Reference::Kind::state);
        CHECK(r.target == "s_gain");
        CHECK_FALSE(r.field.has_value());
        CHECK(r.fallback.is_null());
    }
    REQUIRE_MESSAGE(rig.pane->graph_connect("panel:scene_p", "pick", "program:wgsl_p", "param:gain"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& r = std::get<blueprint::Reference>(bp.find_program("wgsl_p")->params.at("gain"));
        CHECK(r.kind == blueprint::Reference::Kind::selection);
        CHECK(r.target == "scene_p");
        REQUIRE(r.field.has_value());
        CHECK(*r.field == "index");
    }
    REQUIRE_MESSAGE(rig.pane->graph_connect("control:c_gain", "value", "program:wgsl_p", "param:gain"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& r = std::get<blueprint::Reference>(bp.find_program("wgsl_p")->params.at("gain"));
        CHECK(r.kind == blueprint::Reference::Kind::control);
        CHECK(r.target == "c_gain");
        CHECK_FALSE(r.field.has_value());
    }

    // 2. panel.options.fields: control(+default) -> state:cursor(+field) -> plain state -> selection
    REQUIRE_MESSAGE(rig.pane->graph_connect("state:cursor", "value", "panel:txt", "ref:text.v"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& fv = bp.find_panel("txt")->options.bound_text->fields.at("v");
        const auto& r = std::get<blueprint::Reference>(fv);
        CHECK(r.kind == blueprint::Reference::Kind::state);
        CHECK(r.target == "cursor");
        REQUIRE(r.field.has_value());
        CHECK(*r.field == "step");
        CHECK(r.fallback.is_null());
    }
    REQUIRE_MESSAGE(rig.pane->graph_connect("state:s_gain", "value", "panel:txt", "ref:text.v"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& r = std::get<blueprint::Reference>(bp.find_panel("txt")->options.bound_text->fields.at("v"));
        CHECK(r.kind == blueprint::Reference::Kind::state);
        CHECK(r.target == "s_gain");
        CHECK_FALSE(r.field.has_value());
    }
    REQUIRE_MESSAGE(rig.pane->graph_connect("panel:scene_p", "pick", "panel:txt", "ref:text.v"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& r = std::get<blueprint::Reference>(bp.find_panel("txt")->options.bound_text->fields.at("v"));
        CHECK(r.kind == blueprint::Reference::Kind::selection);
        CHECK(r.target == "scene_p");
        REQUIRE(r.field.has_value());
        CHECK(*r.field == "index");
    }

    // 3. panel.options.range and x_range: state(+default) -> another state clears stale default
    REQUIRE_MESSAGE(rig.pane->graph_connect("state:rng_b", "value", "panel:hm", "ref:range"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& r = bp.find_panel("hm")->options.references.at("range");
        CHECK(r.kind == blueprint::Reference::Kind::state);
        CHECK(r.target == "rng_b");
        CHECK(r.fallback.is_null());
    }
    REQUIRE_MESSAGE(rig.pane->graph_connect("state:rng_b", "value", "panel:chart", "ref:x_range"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& r = bp.find_panel("chart")->options.references.at("x_range");
        CHECK(r.kind == blueprint::Reference::Kind::state);
        CHECK(r.target == "rng_b");
        CHECK(r.fallback.is_null());
    }

    // 4. panel.bind: state(+default) -> another state clears stale default
    REQUIRE_MESSAGE(rig.pane->graph_connect("state:src_sel_b", "value", "panel:hm", "values"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& b = bp.find_panel("hm")->bind.at("values");
        REQUIRE(b.reference.has_value());
        CHECK(b.reference->kind == blueprint::Reference::Kind::state);
        CHECK(b.reference->target == "src_sel_b");
        CHECK(b.reference->fallback.is_null());
    }

    // 5. control.options.min: control(+default) -> state:cursor(+field) -> plain state
    REQUIRE_MESSAGE(rig.pane->graph_connect("state:cursor", "value", "control:c_target", "ref:min"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& r = bp.find_control("c_target")->options.references.at("min");
        CHECK(r.kind == blueprint::Reference::Kind::state);
        CHECK(r.target == "cursor");
        REQUIRE(r.field.has_value());
        CHECK(*r.field == "first");
        CHECK(r.fallback.is_null());
    }
    REQUIRE_MESSAGE(rig.pane->graph_connect("state:s_gain", "value", "control:c_target", "ref:min"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto& r = bp.find_control("c_target")->options.references.at("min");
        CHECK(r.kind == blueprint::Reference::Kind::state);
        CHECK(r.target == "s_gain");
        CHECK_FALSE(r.field.has_value());
    }
}

TEST_CASE("node_editor: F2 preserves Entity::x, Annotation::x, and Transform::x across wire edits") {
    SessionGraphRig rig = open_session_rig("f2_preserve_x", false, true);

    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "F2 Extension Preservation"

[[state]]
id = "idx"
type = "integer"
default = 0
min = 0
max = 3

[[state]]
id = "thr_val"
type = "number"
default = 0.5

[[source]]
id = "s_cat"
catalog = "table:run42_metrics"

[[source]]
id = "s_alt"
catalog = "table:run42_metrics"

[[source]]
id = "s_tens"
catalog = "tensor:attn/weights"
[[source.transform]]
op = "slice"
axis = 0
index = 0
[source.transform.x]
vendor = "tr_keep"
tags = ["a", "b"]

[[panel]]
id = "chart"
primitive = "series"
bind = { x = "s_cat.step", y = "s_cat.loss" }
[[panel.annotation]]
id = "thr"
kind = "threshold"
axis = "y"
value = { state = "thr_val", default = 0.25 }
[panel.annotation.x]
vendor = "ann_thr_keep"
rank = 4
[[panel.annotation]]
id = "lbl"
kind = "label"
at = [1.0, 2.0]
text = "v={v}"
fields = { v = "s_cat.loss" }
[panel.annotation.x]
vendor = "ann_lbl_keep"
nested = { ok = true }

[[panel]]
id = "scene_a"
primitive = "scene"
bind = { scene = "live:scene" }
[[panel.entity]]
path = "cloud"
draw = "points"
bind = { positions = "s_tens" }
[panel.entity.x]
vendor = "ent_keep"
count = 7

[[panel]]
id = "scene_b"
primitive = "scene"
bind = { scene = "live:scene" }

[layout]
split = "horizontal"
children = ["chart", "scene_a", "scene_b"]
)toml";
    rig.load_toml(toml, "f2_x");

    const json want_tr_x = {{"vendor", "tr_keep"}, {"tags", {"a", "b"}}};
    const json want_ent_x = {{"vendor", "ent_keep"}, {"count", 7}};
    const json want_ann_thr_x = {{"vendor", "ann_thr_keep"}, {"rank", 4}};
    const json want_ann_lbl_x = {{"vendor", "ann_lbl_keep"}, {"nested", {{"ok", true}}}};

    // 1. Transform::x survives reference connect and disconnect (via blueprint.set_text fallback).
    REQUIRE_MESSAGE(rig.pane->graph_connect("state:idx", "value", "source:s_tens", "step[0].index"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_source("s_tens")->transforms[0].references.count("index") == 1);
    CHECK(rig.current_bp().find_source("s_tens")->transforms[0].x == want_tr_x);
    REQUIRE_MESSAGE(rig.pane->graph_disconnect("state:idx", "value", "source:s_tens", "step[0].index"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_source("s_tens")->transforms[0].references.empty());
    CHECK(rig.current_bp().find_source("s_tens")->transforms[0].x == want_tr_x);
    REQUIRE(rig.pane->undo());
    CHECK(rig.current_bp().find_source("s_tens")->transforms[0].x == want_tr_x);

    // 2. Entity::x survives slot connect, reference connect, and moving to another scene panel.
    REQUIRE_MESSAGE(rig.pane->graph_connect("source:s_tens", "out", "entity:scene_a/cloud", "values"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_panel("scene_a")->entities[0].x == want_ent_x);
    REQUIRE_MESSAGE(rig.pane->graph_connect("panel:scene_a", "pick", "entity:scene_a/cloud", "ref:highlight"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_panel("scene_a")->entities[0].x == want_ent_x);
    REQUIRE_MESSAGE(rig.pane->graph_connect("entity:scene_a/cloud", "scene", "panel:scene_b", "entities"),
                    rig.pane->error().message);
    REQUIRE(rig.current_bp().find_panel("scene_b")->entities.size() == 1);
    CHECK(rig.current_bp().find_panel("scene_b")->entities[0].x == want_ent_x);

    // 3. Annotation::x survives reference disconnect and text-field source rewire.
    REQUIRE_MESSAGE(rig.pane->graph_disconnect("state:thr_val", "value", "panel:chart", "ref:ann.thr.value"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_panel("chart")->annotations[0].value == 0.25);
    CHECK(rig.current_bp().find_panel("chart")->annotations[0].x == want_ann_thr_x);

    REQUIRE_MESSAGE(rig.pane->graph_connect("source:s_alt", "out", "panel:chart", "ann.lbl.text.v"),
                    rig.pane->error().message);
    CHECK(std::get<std::string>(rig.current_bp().find_panel("chart")->annotations[1].text->fields.at("v")) == "s_alt");
    CHECK(rig.current_bp().find_panel("chart")->annotations[1].x == want_ann_lbl_x);
}

TEST_CASE("node_editor: F3 annotation wires, piece ui/draw resources, and multi-segment entity paths") {
    SessionGraphRig rig = open_session_rig("f3_ann_piece_entity", false, true);

    const std::string pieces_toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "F3 Edge Cases"

[[piece]]
name = "scene_pub_ui"
version = 1
description = "Scene draw piece publishing a buffer named ui"
[[piece.resources]]
id = "ui"
kind = "buffer"
element = "vec4<f32>"
count = 16
publish = true
[piece.derive]
passes = [{ entry = "run", workgroups = [1, 1, 1], writes = ["ui"] }]
[piece.draw]
passes = [{ kind = "render", fragment = "fs" }]
[piece.files]
derive = "@compute @workgroup_size(1) fn run() {}"
draw = "@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"

[[piece]]
name = "ui_pub_draw"
version = 1
description = "UI piece publishing a buffer named draw"
[[piece.resources]]
id = "draw"
kind = "buffer"
element = "vec4<f32>"
count = 16
publish = true
[piece.derive]
passes = [{ entry = "run", workgroups = [1, 1, 1], writes = ["draw"] }]
[piece.ui]
frame_ms = 4.0
[piece.files]
derive = "@compute @workgroup_size(1) fn run() {}"
ui = "local function draw(ctx) ui.text('ok') end\nreturn { draw = draw }\n"

[[piece]]
name = "buf_reader"
version = 1
description = "Consumes a vec4<f32> buffer"
[[piece.inputs]]
name = "buf_in"
kind = "buffer"
element = "vec4<f32>"
optional = true
[piece.draw]
passes = [{ kind = "render", fragment = "fs" }]
[piece.files]
draw = "@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"
)toml";

    auto parsed = blueprint::parse_toml(pieces_toml);
    REQUIRE(parsed.ok());
    const std::string h_scene_ui = cb::programs::piece_hash(parsed.blueprint.pieces[0]);
    const std::string h_ui_draw = cb::programs::piece_hash(parsed.blueprint.pieces[1]);
    const std::string h_reader = cb::programs::piece_hash(parsed.blueprint.pieces[2]);

    const std::string toml = pieces_toml + R"toml(
[[state]]
id = "s_lo"
type = "number"
default = 2.0

[[state]]
id = "s_hi"
type = "number"
default = 8.0

[[source]]
id = "s_cat"
catalog = "table:run42_metrics"

[[source]]
id = "s_alt"
catalog = "table:run42_metrics"

[[source]]
id = "s_tens"
catalog = "tensor:attn/weights"

[[program]]
id = "scene_prod"
piece = { name = "scene_pub_ui", version = 1, from = "inline", hash = ")toml" + h_scene_ui + R"toml(" }
panel = "scene_a"

[[program]]
id = "ui_prod"
piece = { name = "ui_pub_draw", version = 1, from = "inline", hash = ")toml" + h_ui_draw + R"toml(" }
panel = "ui_p"

[[program]]
id = "cons"
piece = { name = "buf_reader", version = 1, from = "inline", hash = ")toml" + h_reader + R"toml(" }
panel = "scene_a"

[[panel]]
id = "chart"
primitive = "series"
bind = { x = "s_cat.step", y = "s_cat.loss" }
[[panel.annotation]]
id = "band_fb"
kind = "band"
axis = "y"
range = [{ state = "s_lo", default = 2.0 }, 5.0]
[[panel.annotation]]
id = "band_hi"
kind = "band"
axis = "y"
range = [5.0, { state = "s_hi" }]
[[panel.annotation]]
id = "band_lo"
kind = "band"
axis = "y"
range = [{ state = "s_lo" }, -5.0]
[[panel.annotation]]
id = "lbl"
kind = "label"
at = [1.0, 2.0]
text = "label"
fields = { extra = "s_cat.loss" }

[[panel]]
id = "scene_a"
primitive = "scene"
bind = { scene = "live:scene" }
[[panel.annotation]]
id = "m_plain"
kind = "marker"
at = { selection = "scene_a" }
[[panel.annotation]]
id = "m_fb"
kind = "marker"
at = { selection = "scene_a", default = [1.0, 2.0, 3.0] }
[[panel.entity]]
path = "model/cloud"
draw = "points"
bind = { positions = "s_tens" }
[[panel.entity]]
path = "0/pts"
draw = "points"
bind = { positions = "s_tens" }

[[panel]]
id = "scene_b"
primitive = "scene"
bind = { scene = "live:scene" }
[[panel.entity]]
path = "existing/dup"
draw = "points"
bind = { positions = "s_tens" }

[[panel]]
id = "ui_p"
primitive = "ui"

[layout]
split = "horizontal"
children = ["chart", "scene_a", "scene_b", "ui_p"]
)toml";
    rig.load_toml(toml, "f3_cases");

    // 1. ref:ann.<aid>.at disconnect on scene panel writes [0,0,0] or valid fallback [1,2,3].
    REQUIRE_MESSAGE(rig.pane->graph_disconnect("panel:scene_a", "pick", "panel:scene_a", "ref:ann.m_plain.at"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_panel("scene_a")->annotations[0].at == json::array({0.0, 0.0, 0.0}));

    REQUIRE_MESSAGE(rig.pane->graph_disconnect("panel:scene_a", "pick", "panel:scene_a", "ref:ann.m_fb.at"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_panel("scene_a")->annotations[1].at == json::array({1.0, 2.0, 3.0}));

    // 2. ref:ann.<aid>.range[0] / range[1] preserve fallback and lo <= hi ordering.
    REQUIRE_MESSAGE(rig.pane->graph_disconnect("state:s_lo", "value", "panel:chart", "ref:ann.band_fb.range[0]"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_panel("chart")->annotations[0].range == json::array({2.0, 5.0}));

    REQUIRE_MESSAGE(rig.pane->graph_disconnect("state:s_hi", "value", "panel:chart", "ref:ann.band_hi.range[1]"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const json& rng = bp.find_panel("chart")->annotations[1].range;
        REQUIRE(rng.is_array());
        REQUIRE(rng.size() == 2);
        CHECK(rng[0].get<double>() == 5.0);
        CHECK(rng[1].get<double>() >= 5.0);
    }

    REQUIRE_MESSAGE(rig.pane->graph_disconnect("state:s_lo", "value", "panel:chart", "ref:ann.band_lo.range[0]"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const json& rng = bp.find_panel("chart")->annotations[2].range;
        REQUIRE(rng.is_array());
        REQUIRE(rng.size() == 2);
        CHECK(rng[0].get<double>() <= -5.0);
        CHECK(rng[1].get<double>() == -5.0);
    }

    // 3. ann.<aid>.text.<fname> source field connect and disconnect.
    REQUIRE_MESSAGE(rig.pane->graph_connect("source:s_alt", "out", "panel:chart", "ann.lbl.text.extra"),
                    rig.pane->error().message);
    CHECK(std::get<std::string>(rig.current_bp().find_panel("chart")->annotations[3].text->fields.at("extra")) ==
          "s_alt");
    REQUIRE_MESSAGE(rig.pane->graph_disconnect("source:s_alt", "out", "panel:chart", "ann.lbl.text.extra"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_panel("chart")->annotations[3].text->fields.count("extra") == 0);

    // 4. Published piece resources named "ui" and "draw" work as piece inputs and do NOT alias panel outputs.
    REQUIRE_MESSAGE(rig.pane->graph_connect("program:scene_prod", "ui", "program:cons", "buf_in"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_program("cons")->bind.at("buf_in") == "program:scene_prod/ui");

    REQUIRE_MESSAGE(rig.pane->graph_connect("program:ui_prod", "draw", "program:cons", "buf_in"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_program("cons")->bind.at("buf_in") == "program:ui_prod/draw");

    CHECK_FALSE(rig.pane->graph_connect("program:scene_prod", "ui", "panel:scene_b", "program"));
    CHECK(rig.pane->error().code == "program.bad_target");
    CHECK_FALSE(rig.pane->graph_connect("program:ui_prod", "draw", "panel:scene_b", "program"));
    CHECK(rig.pane->error().code == "program.bad_target");
    REQUIRE_MESSAGE(rig.pane->graph_connect("program:scene_prod", "draw", "panel:scene_b", "program"),
                    rig.pane->error().message);
    CHECK(*rig.current_bp().find_program("scene_prod")->panel == "scene_b");

    // 5. Multi-segment and digit-leading entity paths survive panel move unchanged (and suffix on collision).
    REQUIRE_MESSAGE(rig.pane->graph_connect("entity:scene_a/model/cloud", "scene", "panel:scene_b", "entities"),
                    rig.pane->error().message);
    REQUIRE_MESSAGE(rig.pane->graph_connect("entity:scene_a/0/pts", "scene", "panel:scene_b", "entities"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto* sb = bp.find_panel("scene_b");
        REQUIRE(sb != nullptr);
        std::set<std::string> paths;
        for (const auto& e : sb->entities) paths.insert(e.path);
        CHECK(paths.count("model/cloud") == 1);
        CHECK(paths.count("0/pts") == 1);
    }

    // Colliding path on destination appends _2 while keeping slash segments intact.
    const auto r_dup = rig.invoke(
        "entity.set",
        {{"panel", "scene_a"}, {"entity", {{"path", "existing/dup"}, {"draw", "points"}, {"bind", {{"positions", "s_tens"}}}}}});
    REQUIRE_MESSAGE(r_dup.ok, r_dup.error.message);
    rig.pane->update();
    REQUIRE_MESSAGE(rig.pane->graph_connect("entity:scene_a/existing/dup", "scene", "panel:scene_b", "entities"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto* sb = bp.find_panel("scene_b");
        bool has_orig = false, has_suffixed = false;
        for (const auto& e : sb->entities) {
            if (e.path == "existing/dup") has_orig = true;
            if (e.path == "existing/dup_2") has_suffixed = true;
        }
        CHECK(has_orig);
        CHECK(has_suffixed);
    }
}

TEST_CASE("node_editor: F4 UI +bind avoids reserved keys and rows for both source columns and state references") {
    SessionGraphRig rig = open_session_rig("f4_ui_bind_reserved", false, true);

    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "F4 UI Bind Reserved Keys"

[[source]]
id = "s_tbl"
sql = "SELECT 1 AS rows, 2 AS val"

[[source]]
id = "s_cat"
catalog = "table:run42_metrics"

[[state]]
id = "scene"
type = "text"
default = "s_cat"
choices = ["s_cat"]

[[state]]
id = "rows"
type = "text"
default = "s_cat"
choices = ["s_cat"]

[[state]]
id = "program"
type = "text"
default = "s_cat"
choices = ["s_cat"]

[[state]]
id = "pick"
type = "text"
default = "s_cat"
choices = ["s_cat"]

[[state]]
id = "entities"
type = "text"
default = "s_cat"
choices = ["s_cat"]

[[panel]]
id = "chart"
primitive = "series"
bind = { y = "s_tbl.rows" }

[[panel]]
id = "ui_p"
primitive = "ui"

[layout]
split = "horizontal"
children = ["chart", "ui_p"]
)toml";
    rig.load_toml(toml, "f4_ui");

    // Wiring column `.rows` into UI `+bind` must NOT use the reserved `rows` slot (whose schema forbids dots).
    REQUIRE_MESSAGE(rig.pane->graph_connect("source:s_tbl", ".rows", "panel:ui_p", "+bind"),
                    rig.pane->error().message);
    {
        const auto bp = rig.current_bp();
        const auto* ui = bp.find_panel("ui_p");
        REQUIRE(ui != nullptr);
        CHECK(ui->bind.count("rows") == 0);
        REQUIRE(ui->bind.count("data_rows") == 1);
        CHECK(ui->bind.at("data_rows").bindings.front() == "s_tbl.rows");
    }

    // Wiring Reference states named scene/rows/program/pick/entities into UI `+bind` allocates safe slots.
    for (const char* st : {"scene", "rows", "program", "pick", "entities"}) {
        CAPTURE(st);
        REQUIRE_MESSAGE(rig.pane->graph_connect(std::string("state:") + st, "value", "panel:ui_p", "+bind"),
                        rig.pane->error().message);
    }
    const auto bp_after = rig.current_bp();
    const auto* ui = bp_after.find_panel("ui_p");
    REQUIRE(ui != nullptr);
    CHECK(ui->bind.count("scene") == 0);
    CHECK(ui->bind.count("rows") == 0);
    CHECK(ui->bind.count("program") == 0);
    CHECK(ui->bind.count("pick") == 0);
    CHECK(ui->bind.count("entities") == 0);
    CHECK(ui->bind.size() == 6);
    CHECK(blueprint::validate(bp_after).ok());
}

TEST_CASE("node_editor: F5 post-add popup selection persists to next frame and slider bounds stay ordered") {
    SessionGraphRig rig = open_session_rig("f5_popup_and_slider", false, true);

    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "F5 Popup And Slider Bounds"

[[state]]
id = "hi_min"
type = "number"
default = 25.0
min = 20.0

[[state]]
id = "neg_max"
type = "number"
default = -10.0
max = -5.0

[[state]]
id = "unbounded_hi"
type = "number"
default = 50.0

[[source]]
id = "metrics"
catalog = "table:run42_metrics"

[[panel]]
id = "chart"
primitive = "series"
bind = { x = "metrics.step", y = "metrics.loss" }

[layout]
panel = "chart"
)toml";
    rig.load_toml(toml, "f5_test");

    // 1. Slider bounds derived relative to whichever state bound is present so min < max always holds.
    {
        REQUIRE_MESSAGE(rig.pane->graph_add_node({NodeAddRequest::Kind::control_slider, "hi_min", {}}),
                        rig.pane->error().message);
        const auto bp1 = rig.current_bp();
        const auto* c1 = bp1.find_control("hi_min_slider");
        REQUIRE(c1 != nullptr);
        REQUIRE(c1->options.min.has_value());
        REQUIRE(c1->options.max.has_value());
        CHECK(*c1->options.min == 20.0);
        CHECK(*c1->options.min < *c1->options.max);

        REQUIRE_MESSAGE(rig.pane->graph_add_node({NodeAddRequest::Kind::control_slider, "neg_max", {}}),
                        rig.pane->error().message);
        const auto bp2 = rig.current_bp();
        const auto* c2 = bp2.find_control("neg_max_slider");
        REQUIRE(c2 != nullptr);
        REQUIRE(c2->options.min.has_value());
        REQUIRE(c2->options.max.has_value());
        CHECK(*c2->options.max == -5.0);
        CHECK(*c2->options.min < *c2->options.max);

        REQUIRE_MESSAGE(rig.pane->graph_add_node({NodeAddRequest::Kind::control_slider, "unbounded_hi", {}}),
                        rig.pane->error().message);
        const auto bp3 = rig.current_bp();
        const auto* c3 = bp3.find_control("unbounded_hi_slider");
        REQUIRE(c3 != nullptr);
        REQUIRE(c3->options.min.has_value());
        REQUIRE(c3->options.max.has_value());
        CHECK(*c3->options.min < *c3->options.max);
        CHECK(*c3->options.max >= 50.0);
    }

    // 2. Real + Add popup flow: clicking + Add -> State -> Number selects state:number on the next frame!
    HeadlessImGui ui(1440.0f, 900.0f);
    ui.draw_frame(*rig.pane);
    ui.draw_frame(*rig.pane);

    // Select panel:chart first so we verify post-add selection actually moves to the newly created state.
    BlueprintRect chart_rect;
    REQUIRE(rig.pane->item_rect("graph:node:panel:chart", &chart_rect));
    ui.click_point(*rig.pane, chart_rect.x + chart_rect.w * 0.5f, chart_rect.y + 12.0f);
    CHECK(rig.pane->selected_graph_node() == "panel:chart");

    // Click "+ Add" in the mode bar to open ##graph.add_popup.
    BlueprintRect add_btn;
    REQUIRE(rig.pane->item_rect("graph:add", &add_btn));
    ui.click_point(*rig.pane, add_btn.x + add_btn.w * 0.5f, add_btn.y + add_btn.h * 0.5f);
    ui.draw_frame(*rig.pane);

    // Move mouse over "State" menu item inside ##graph.add_popup (second row, ~32px down from popup top).
    ImGuiIO& io = ImGui::GetIO();
    const float state_x = add_btn.x + 28.0f;
    const float state_y = add_btn.y + add_btn.h + 32.0f;
    io.AddMousePosEvent(state_x, state_y);
    ui.draw_frame(*rig.pane);
    ui.draw_frame(*rig.pane);

    // Click "Number" in the opened State submenu (to the right of the popup, top row of submenu).
    ImGuiWindow* sub = ImGui::FindWindowByName("State");
    if (!sub) {
        // Fallback: search active popup windows for the submenu opened by BeginMenu("State").
        for (ImGuiWindow* w : ImGui::GetCurrentContext()->Windows) {
            if (w && w->Active && (w->Flags & ImGuiWindowFlags_Popup) && std::string(w->Name).find("State") != std::string::npos) {
                sub = w;
                break;
            }
        }
    }
    REQUIRE(sub != nullptr);
    const float num_x = sub->Pos.x + sub->Size.x * 0.5f;
    const float num_y = sub->Pos.y + 14.0f;
    ui.click_point(*rig.pane, num_x, num_y);
    // Next frame projects state:number into state.model and applies pending_select_node!
    ui.draw_frame(*rig.pane);
    ui.draw_frame(*rig.pane);

    REQUIRE(rig.current_bp().find_state("number") != nullptr);
    CHECK(rig.pane->selected_graph_node() == "state:number");

    // Pressing Delete immediately removes the newly selected state node!
    press_key(ui, *rig.pane, ImGuiKey_Delete);
    CHECK(rig.current_bp().find_state("number") == nullptr);
}

TEST_CASE("node_editor: F6 topological multi-node delete, error codes, reversed pin swap, and piece precheck") {
    SessionGraphRig rig = open_session_rig("f6_delete_and_cleanups", false, true);

    const std::string pieces_toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "F6 Topological Delete And Cleanups"

[[piece]]
name = "prod_piece"
version = 1
description = "Publishes buffer buf"
[[piece.resources]]
id = "buf"
kind = "buffer"
element = "vec4<f32>"
count = 16
publish = true
[piece.derive]
passes = [{ entry = "run", workgroups = [1, 1, 1], writes = ["buf"] }]
[piece.files]
derive = "@compute @workgroup_size(1) fn run() {}"

[[piece]]
name = "cons_piece"
version = 1
description = "Scene draw piece with input also named draw"
[[piece.inputs]]
name = "draw"
kind = "buffer"
element = "vec4<f32>"
optional = true
[piece.draw]
passes = [{ kind = "render", fragment = "fs" }]
[piece.files]
draw = "@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"

[[piece]]
name = "ui_needs_buf"
version = 1
description = "UI piece with required f32 buffer input"
[[piece.inputs]]
name = "b_req"
kind = "buffer"
element = "f32"
[piece.draw]
passes = [{ kind = "render", fragment = "fs" }]
[piece.ui]
frame_ms = 4.0
[piece.files]
draw = "@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"
ui = "local function draw(ctx) ui.text('ok') end\nreturn { draw = draw }\n"
)toml";

    auto parsed = blueprint::parse_toml(pieces_toml);
    REQUIRE(parsed.ok());
    const std::string h_prod = cb::programs::piece_hash(parsed.blueprint.pieces[0]);
    const std::string h_cons = cb::programs::piece_hash(parsed.blueprint.pieces[1]);

    // Note declaration orders intentionally put dependents BEFORE providers:
    // - source:child declared BEFORE source:parent
    // - program:cons declared BEFORE program:prod
    // - control:c_dep declared BEFORE control:c_prov
    // - source:s_ref_ctl reads control:c_dep and panel:p_pick via transform references
    const std::string toml = pieces_toml + R"toml(
[[control]]
id = "c_dep"
kind = "slider"
bind = "value"
options = { min = { control = "c_prov" }, max = 10.0, value = 2.0 }

[[control]]
id = "c_prov"
kind = "slider"
bind = "value"
options = { min = 0.0, max = 5.0, value = 1.0 }

[[source]]
id = "child"
from = "parent"

[[source]]
id = "parent"
catalog = "table:run42_metrics"

[[source]]
id = "s_ref_ctl"
catalog = "tensor:attn/weights"
transform = [{ op = "slice", axis = 0, index = { control = "c_dep" } }, { op = "slice", axis = 0, index = { selection = "p_pick", field = "index" } }]

[[program]]
id = "cons"
piece = { name = "cons_piece", version = 1, from = "inline", hash = ")toml" + h_cons + R"toml(" }
bind = { draw = "program:prod/buf" }
panel = "p_pick"

[[program]]
id = "prod"
piece = { name = "prod_piece", version = 1, from = "inline", hash = ")toml" + h_prod + R"toml(" }

[[program]]
id = "wgsl_p"
inputs = [{ var = "x", source = "live:a" }]
output = { kind = "pixels", width = 16, height = 16 }
wgsl = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@compute @workgroup_size(1) fn run() { pixels[0] = u32(x[0]); }
"""

[[panel]]
id = "p_pick"
primitive = "scene"
bind = { scene = "live:scene" }

[[panel]]
id = "keep_txt"
primitive = "text"
options = { text = "Keep" }

[layout]
split = "vertical"
children = [
  { split = "horizontal", children = ["p_pick", "keep_txt"] },
  { split = "horizontal", children = ["c_dep", "c_prov"] }
]
)toml";
    rig.load_toml(toml, "f6_test");

    // 1. Reversed pin swap works even when destination node has both an input and output named "draw".
    REQUIRE_MESSAGE(rig.pane->graph_disconnect("program:prod", "buf", "program:cons", "draw"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_program("cons")->bind.count("draw") == 0);
    // Pass reversed (input_node, "draw", output_node, "buf") — cons has BOTH input "draw" and output "draw",
    // while prod has ONLY output "buf"!
    REQUIRE_MESSAGE(rig.pane->graph_connect("program:cons", "draw", "program:prod", "buf"),
                    rig.pane->error().message);
    CHECK(rig.current_bp().find_program("cons")->bind.at("draw") == "program:prod/buf");

    // 2. Invalid standalone WGSL input refuses with blueprint.bad_binding (not program.over_limits).
    CHECK_FALSE(rig.pane->graph_connect("source:parent", "out", "program:wgsl_p", "x"));
    CHECK(rig.pane->error().code == "blueprint.bad_binding");

    // 3. Adding a UI piece with an unbound required buffer input refuses BEFORE creating any UI panel
    //    and leaves the Redo stack clean!
    const size_t panels_before = rig.current_bp().panels.size();
    const size_t redo_before = rig.redo_steps();
    CHECK_FALSE(rig.pane->graph_add_node({NodeAddRequest::Kind::piece, "inline/ui_needs_buf@1", {}}));
    CHECK(rig.pane->error().code == "piece.bad_binding");
    CHECK(rig.current_bp().panels.size() == panels_before);
    CHECK(rig.redo_steps() == redo_before);

    // 4. Topological multi-node delete succeeds when child source, consumer piece, dependent control,
    //    and transform-referencing source are all selected together in provider-first order!
    REQUIRE_MESSAGE(
        rig.pane->graph_delete_nodes(
            {"source:parent", "source:child", "program:prod", "program:cons", "control:c_prov", "control:c_dep",
             "panel:p_pick", "source:s_ref_ctl"}),
        rig.pane->error().message);
    const auto after = rig.current_bp();
    CHECK(after.find_source("parent") == nullptr);
    CHECK(after.find_source("child") == nullptr);
    CHECK(after.find_source("s_ref_ctl") == nullptr);
    CHECK(after.find_program("prod") == nullptr);
    CHECK(after.find_program("cons") == nullptr);
    CHECK(after.find_control("c_prov") == nullptr);
    CHECK(after.find_control("c_dep") == nullptr);
    CHECK(after.find_panel("p_pick") == nullptr);
    CHECK(after.find_panel("keep_txt") != nullptr);
    CHECK(blueprint::validate(after).ok());
}

// ============================================================================
// Step 4: Four-Phase Port-Aware Sugiyama Layered Auto-Layout
// ============================================================================

TEST_CASE("node_editor: Sugiyama crossing minimization untangles scrambled multi-pin panel and bipartite graphs") {
    // 1. Multi-pin panel with 5 inputs declared in reverse order relative to alphabetical bind pins
    //    (10 crossings in declaration order -> 0 crossings after port-aware Sugiyama sweeps).
    {
        const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Scrambled Multi-Pin Panel"

[[source]]
id = "s_e"
catalog = "live:ce"

[[source]]
id = "s_d"
catalog = "live:cd"

[[source]]
id = "s_c"
catalog = "live:cc"

[[source]]
id = "s_b"
catalog = "live:cb"

[[source]]
id = "s_a"
catalog = "live:ca"

[[panel]]
id = "hub"
primitive = "ui"
title = "Hub"
bind = { a = "s_a", b = "s_b", c = "s_c", d = "s_d", e = "s_e" }
)toml";
        const auto parsed = blueprint::parse_toml(toml);
        REQUIRE(parsed.ok());
        const NodeGraphModel g = build_node_graph(parsed.blueprint);
        const NodeGraphLayout lay = compute_node_graph_layout(g, parsed.blueprint.x);
        check_no_overlaps(lay, "sugiyama-scrambled-multi-pin");
        CHECK(lay.edge_crossings == 0);

        const NodePlacement* sa = lay.find("source:s_a");
        const NodePlacement* sb = lay.find("source:s_b");
        const NodePlacement* sc = lay.find("source:s_c");
        const NodePlacement* sd = lay.find("source:s_d");
        const NodePlacement* se = lay.find("source:s_e");
        REQUIRE(sa != nullptr);
        REQUIRE(sb != nullptr);
        REQUIRE(sc != nullptr);
        REQUIRE(sd != nullptr);
        REQUIRE(se != nullptr);
        CHECK(sa->y < sb->y);
        CHECK(sb->y < sc->y);
        CHECK(sc->y < sd->y);
        CHECK(sd->y < se->y);

        CHECK(lay.find("catalog:live:ca")->y < lay.find("catalog:live:cb")->y);
        CHECK(lay.find("catalog:live:cb")->y < lay.find("catalog:live:cc")->y);
        CHECK(lay.find("catalog:live:cc")->y < lay.find("catalog:live:cd")->y);
        CHECK(lay.find("catalog:live:cd")->y < lay.find("catalog:live:ce")->y);
    }

    // 2. Single-component scrambled multi-panel staircase (s0->p0, s0->p1, s1->p1, s1->p2, s2->p2, s2->p3, s3->p3
    //    with panels declared out of order p3, p1, p0, p2 -> Phase 3 untangles to 0 crossings and orders panels).
    {
        const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Scrambled Connected Multi-Panel Staircase"

[[source]]
id = "s0"
catalog = "live:c0"

[[source]]
id = "s1"
catalog = "live:c1"

[[source]]
id = "s2"
catalog = "live:c2"

[[source]]
id = "s3"
catalog = "live:c3"

[[panel]]
id = "p3"
primitive = "series"
bind = { x = "s2", y = "s3" }

[[panel]]
id = "p1"
primitive = "series"
bind = { x = "s0", y = "s1" }

[[panel]]
id = "p0"
primitive = "series"
bind = { y = "s0" }

[[panel]]
id = "p2"
primitive = "series"
bind = { x = "s1", y = "s2" }
)toml";
        const auto parsed = blueprint::parse_toml(toml);
        REQUIRE(parsed.ok());
        const NodeGraphModel g = build_node_graph(parsed.blueprint);
        const NodeGraphLayout lay = compute_node_graph_layout(g, parsed.blueprint.x);
        check_no_overlaps(lay, "sugiyama-scrambled-connected-panels");
        CHECK(lay.edge_crossings == 0);
        const float y0 = lay.find("panel:p0")->y;
        const float y1 = lay.find("panel:p1")->y;
        const float y2 = lay.find("panel:p2")->y;
        const float y3 = lay.find("panel:p3")->y;
        const bool ascending = (y0 < y1 && y1 < y2 && y2 < y3);
        const bool descending = (y0 > y1 && y1 > y2 && y2 > y3);
        CHECK((ascending || descending));

        // Sub-pixel custom row_gap (< 0.333f) respects std::clamp preconditions safely.
        NodeLayoutMetrics tiny_gap = NodeLayoutMetrics::for_text_scale(1.0f);
        tiny_gap.row_gap = 0.2f;
        const NodeGraphLayout lay_tiny = compute_node_graph_layout(g, parsed.blueprint.x, tiny_gap);
        check_no_overlaps(lay_tiny, "sugiyama-subpixel-row-gap");
        CHECK(lay_tiny.edge_crossings == 0);
    }
}

TEST_CASE("node_editor: Sugiyama multi-span edges insert virtual dummy corridors with zero overlap") {
    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Multi-Span Dummy Corridors"

[[state]]
id = "picked"
type = "integer"
default = 0

[[source]]
id = "s_a"
catalog = "live:root"

[[source]]
id = "s_b"
from = "s_a"
  [[source.transform]]
  op = "window"

[[source]]
id = "s_c"
from = "s_b"
  [[source.transform]]
  op = "window"

[[source]]
id = "s_mid"
from = "s_a"
  [[source.transform]]
  op = "slice"
  axis = 0
  index = { state = "picked" }

[[panel]]
id = "scene_view"
primitive = "scene"
bind = { scene = "live:root" }
options = { select = { state = "picked", field = "index" } }
  [[panel.entity]]
  path = "pts"
  draw = "points"
  bind = { positions = "s_c" }

[[panel]]
id = "summary_ui"
primitive = "ui"
bind = { a = "s_a", c = "s_c", mid = "s_mid" }
)toml";

    const auto parsed = blueprint::parse_toml(toml);
    std::string diags;
    for (const auto& d : parsed.diagnostics) diags += d.code + ": " + d.message + "\n";
    REQUIRE_MESSAGE(parsed.ok(), diags);

    const NodeGraphModel g = build_node_graph(parsed.blueprint);
    const NodeGraphLayout lay = compute_node_graph_layout(g, parsed.blueprint.x);
    check_no_overlaps(lay, "sugiyama-multi-span-dummies");

    // Direct catalog:live:root -> panel:scene_view and s_a -> panel:summary_ui span 3+ ranks.
    CHECK(lay.dummy_nodes >= 3);
    CHECK(lay.find("catalog:live:root")->column < lay.find("source:s_a")->column);
    CHECK(lay.find("source:s_a")->column < lay.find("source:s_b")->column);
    CHECK(lay.find("source:s_b")->column < lay.find("source:s_c")->column);
    CHECK(lay.find("source:s_c")->column < lay.find("panel:scene_view")->column);
    // Semantic feedback edge panel:scene_view.pick -> state:picked.write keeps state left of panel.
    CHECK(lay.find("state:picked")->column < lay.find("panel:scene_view")->column);
}

TEST_CASE("node_editor: Brandes-Kopf aligns connected pins horizontally across tall and compact nodes") {
    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Brandes-Kopf Pin Alignment"

[[piece]]
name = "tall_producer"
version = 1
description = "Publishes seven buffers so r6 sits at output pin index 6"
[[piece.resources]]
id = "r0"
kind = "buffer"
element = "vec4<f32>"
count = 8
publish = true
[[piece.resources]]
id = "r1"
kind = "buffer"
element = "vec4<f32>"
count = 8
publish = true
[[piece.resources]]
id = "r2"
kind = "buffer"
element = "vec4<f32>"
count = 8
publish = true
[[piece.resources]]
id = "r3"
kind = "buffer"
element = "vec4<f32>"
count = 8
publish = true
[[piece.resources]]
id = "r4"
kind = "buffer"
element = "vec4<f32>"
count = 8
publish = true
[[piece.resources]]
id = "r5"
kind = "buffer"
element = "vec4<f32>"
count = 8
publish = true
[[piece.resources]]
id = "r6"
kind = "buffer"
element = "vec4<f32>"
count = 8
publish = true
[piece.derive]
passes = [{ entry = "run", workgroups = [1, 1, 1], writes = ["r0", "r1", "r2", "r3", "r4", "r5", "r6"] }]

[[piece]]
name = "compact_consumer"
version = 1
description = "Single-input UI consumer"
[[piece.inputs]]
name = "mesh"
kind = "buffer"
element = "vec4<f32>"
[piece.ui]
frame_ms = 4.0

[[program]]
id = "tall"
piece = { name = "tall_producer", version = 1, from = "inline", hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000" }

[[program]]
id = "compact"
piece = { name = "compact_consumer", version = 1, from = "inline", hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000" }
bind = { mesh = "program:tall/r6" }
panel = "view"

[[panel]]
id = "view"
primitive = "ui"
title = "Compact Output"
)toml";

    const auto parsed = blueprint::parse_toml(toml);
    std::string diags;
    for (const auto& d : parsed.diagnostics) diags += d.code + ": " + d.message + "\n";
    REQUIRE_MESSAGE(parsed.ok(), diags);

    const NodeLayoutMetrics m = NodeLayoutMetrics::for_text_scale(1.0f);
    const NodeGraphModel g = build_node_graph(parsed.blueprint);
    const NodeGraphLayout lay = compute_node_graph_layout(g, parsed.blueprint.x, m);
    check_no_overlaps(lay, "brandes-kopf-pin-alignment");

    const GraphNode* n_tall = g.find_node("program:tall");
    const GraphNode* n_compact = g.find_node("program:compact");
    const GraphNode* n_view = g.find_node("panel:view");
    const NodePlacement* p_tall = lay.find("program:tall");
    const NodePlacement* p_compact = lay.find("program:compact");
    const NodePlacement* p_view = lay.find("panel:view");
    REQUIRE(n_tall != nullptr);
    REQUIRE(n_compact != nullptr);
    REQUIRE(n_view != nullptr);
    REQUIRE(p_tall != nullptr);
    REQUIRE(p_compact != nullptr);
    REQUIRE(p_view != nullptr);

    auto pin_off = [&](const GraphNode& node, const NodePlacement& pl, std::string_view port, PinDirection dir) {
        const auto& pins = (dir == PinDirection::input) ? node.inputs : node.outputs;
        for (size_t k = 0; k < pins.size(); ++k) {
            if (pins[k].port == port) {
                return std::clamp(m.header_height + (static_cast<float>(k) + 0.5f) * m.pin_row_height, 0.0f,
                                  pl.height);
            }
        }
        FAIL("missing pin " << port);
        return 0.0f;
    };

    const float tall_out_off = pin_off(*n_tall, *p_tall, "r6", PinDirection::output);
    const float compact_in_off = pin_off(*n_compact, *p_compact, "mesh", PinDirection::input);
    const float compact_out_off = pin_off(*n_compact, *p_compact, "ui", PinDirection::output);
    const float view_in_off = pin_off(*n_view, *p_view, "program", PinDirection::input);

    // Naive margin_y top-stacking would leave a >= 132 px vertical pin mismatch.
    const float naive_delta = std::fabs(tall_out_off - compact_in_off);
    REQUIRE(naive_delta > 100.0f);

    const float aligned_delta = std::fabs((p_tall->y + tall_out_off) - (p_compact->y + compact_in_off));
    const float panel_delta = std::fabs((p_compact->y + compact_out_off) - (p_view->y + view_in_off));
    CHECK(aligned_delta < 2.0f);
    CHECK(panel_delta < 2.0f);
    CHECK(p_compact->y > m.margin_y + 80.0f);
    CHECK(p_view->y > m.margin_y + 80.0f);
}

TEST_CASE("node_editor: Auto Layout button is always enabled, frames without commands when unsaved, and clears saved positions after drag") {
    SessionGraphRig rig = open_session_rig("auto_layout_always_enabled", false, true);

    const std::string toml = R"toml(
caliper_blueprint = 4

[instrument]
title = "Always-On Auto Layout"

[[source]]
id = "metrics"
catalog = "table:run42_metrics"

[[panel]]
id = "chart"
primitive = "series"
title = "Loss"
bind = { x = "metrics.step", y = "metrics.loss" }

[layout]
panel = "chart"
)toml";
    rig.load_toml(toml, "auto_layout_test");
    REQUIRE(rig.pane->open_blueprint().has_value());
    REQUIRE_FALSE(rig.pane->open_blueprint()->dirty);
    REQUIRE_FALSE(blueprint_has_node_editor_layout(rig.current_bp()));

    HeadlessImGui ui(1440.0f, 900.0f);
    ui.draw_frame(*rig.pane);
    ui.draw_frame(*rig.pane);

    BlueprintRect auto_rect, canvas_rect, chart_initial;
    REQUIRE(rig.pane->item_rect("graph:auto_layout", &auto_rect));
    REQUIRE(rig.pane->item_rect("graph:canvas", &canvas_rect));
    REQUIRE(rig.pane->item_rect("graph:node:panel:chart", &chart_initial));

    // 1. Pan the canvas using middle-button drag on empty space so the node moves on screen.
    {
        ImGuiIO& io = ImGui::GetIO();
        const float px0 = canvas_rect.x + 24.0f;
        const float py0 = canvas_rect.bottom() - 24.0f;
        io.AddMousePosEvent(px0, py0);
        ui.draw_frame(*rig.pane);
        io.AddMouseButtonEvent(2, true);
        ui.draw_frame(*rig.pane);
        io.AddMousePosEvent(px0 + 140.0f, py0 + 60.0f);
        ui.draw_frame(*rig.pane);
        io.AddMouseButtonEvent(2, false);
        ui.draw_frame(*rig.pane);
        ui.draw_frame(*rig.pane);
    }
    BlueprintRect chart_panned;
    REQUIRE(rig.pane->item_rect("graph:node:panel:chart", &chart_panned));
    CHECK(std::fabs(chart_panned.x - chart_initial.x) > 40.0f);

    // 2. Clicking Auto Layout with NO saved x.node_editor succeeds, frames back to initial view,
    //    emits 0 blueprint commands, and keeps Document::dirty() == false.
    const size_t steps_before = rig.undo_steps();
    ui.click_point(*rig.pane, auto_rect.x + auto_rect.w * 0.5f, auto_rect.y + auto_rect.h * 0.5f);
    ui.draw_frame(*rig.pane);
    CHECK(rig.undo_steps() == steps_before);
    CHECK_FALSE(rig.pane->open_blueprint()->dirty);
    CHECK_FALSE(blueprint_has_node_editor_layout(rig.current_bp()));
    BlueprintRect chart_reframed;
    REQUIRE(rig.pane->item_rect("graph:node:panel:chart", &chart_reframed));
    CHECK(std::fabs(chart_reframed.x - chart_initial.x) < 2.0f);
    CHECK(std::fabs(chart_reframed.y - chart_initial.y) < 2.0f);

    // 3. Drag panel:chart to persist x.node_editor, then click Auto Layout to clear it in 1 undoable step.
    const float dx0 = chart_reframed.x + chart_reframed.w * 0.5f;
    const float dy0 = chart_reframed.y + 12.0f;
    drag_mouse(ui, *rig.pane, dx0, dy0, dx0 + 95.0f, dy0 + 65.0f, 12);
    REQUIRE(blueprint_has_node_editor_layout(rig.current_bp()));
    CHECK(rig.undo_steps() == steps_before + 1);

    REQUIRE(rig.pane->item_rect("graph:auto_layout", &auto_rect));
    ui.click_point(*rig.pane, auto_rect.x + auto_rect.w * 0.5f, auto_rect.y + auto_rect.h * 0.5f);
    ui.draw_frame(*rig.pane);
    CHECK_FALSE(blueprint_has_node_editor_layout(rig.current_bp()));
    CHECK(rig.undo_steps() == steps_before + 2);
    REQUIRE(rig.pane->undo());
    CHECK(blueprint_has_node_editor_layout(rig.current_bp()));
}

TEST_CASE("node_editor: Sugiyama determinism, non-overlap across full corpus, and Class Separation 1600x1100 framing") {
    struct Entry {
        std::string name;
        std::string path;
    };
    const std::vector<Entry> corpus = {
        {"mnist_class_separation", mnist_path("class_separation")},
        {"mnist_decision_boundary", mnist_path("decision_boundary")},
        {"mnist_digit_occlusion", mnist_path("digit_occlusion")},
        {"mnist_spatial_robustness", mnist_path("spatial_robustness")},
        {"mnist_stroke_evidence", mnist_path("stroke_evidence")},
        {"fixture_attention_entropy", fixture_path("attention-entropy.blueprint.toml")},
        {"fixture_dashboard", fixture_path("dashboard.blueprint.toml")},
        {"fixture_every_primitive", fixture_path("every-primitive.blueprint.toml")},
        {"fixture_instruments", fixture_path("instruments.blueprint.toml")},
        {"fixture_minimal", fixture_path("minimal.blueprint.toml")},
        {"fixture_programs", fixture_path("programs.blueprint.toml")},
        {"fixture_ui_piece", fixture_path("ui-piece.blueprint.toml")},
    };

    for (const auto& entry : corpus) {
        CAPTURE(entry.name);
        const blueprint::Blueprint bp = parse_file(entry.path);
        const NodeGraphModel g = build_node_graph(bp);
        const NodeGraphLayout lay1 = compute_node_graph_layout(g, bp.x);
        const NodeGraphLayout lay2 = compute_node_graph_layout(g, bp.x);

        check_no_overlaps(lay1, entry.name);
        CHECK(lay1.columns == lay2.columns);
        CHECK(lay1.dummy_nodes == lay2.dummy_nodes);
        CHECK(lay1.edge_crossings == lay2.edge_crossings);
        CHECK(lay1.min_x == lay2.min_x);
        CHECK(lay1.min_y == lay2.min_y);
        CHECK(lay1.max_x == lay2.max_x);
        CHECK(lay1.max_y == lay2.max_y);
        REQUIRE(lay1.placements.size() == lay2.placements.size());
        for (size_t i = 0; i < lay1.placements.size(); ++i) {
            CHECK(lay1.placements[i].x == lay2.placements[i].x);
            CHECK(lay1.placements[i].y == lay2.placements[i].y);
            CHECK(lay1.placements[i].column == lay2.placements[i].column);
        }
        if (!g.nodes.empty()) {
            CHECK(std::isfinite(lay1.min_x));
            CHECK(std::isfinite(lay1.min_y));
            CHECK(std::isfinite(lay1.max_x));
            CHECK(std::isfinite(lay1.max_y));
            CHECK(lay1.max_x > lay1.min_x);
            CHECK(lay1.max_y > lay1.min_y);
        }
    }

    // Class Separation with added live_curve panel must stay compact inside 1600x1100 without panning.
    {
        blueprint::Blueprint bp = parse_file(mnist_path("class_separation"));
        blueprint::Panel live_curve;
        live_curve.id = "live_curve";
        live_curve.primitive = blueprint::Primitive::series;
        live_curve.title = "Live Training Curve";
        blueprint::SlotValue y_bind;
        y_bind.bindings = {"loss_history"};
        live_curve.bind["y"] = std::move(y_bind);
        bp.panels.push_back(std::move(live_curve));

        const NodeLayoutMetrics m = NodeLayoutMetrics::for_text_scale(1.0f);
        const NodeGraphModel g = build_node_graph(bp);
        const NodeGraphLayout lay = compute_node_graph_layout(g, bp.x, m);
        check_no_overlaps(lay, "class_separation_plus_live_curve");
        CHECK(lay.min_y == doctest::Approx(m.margin_y));

        auto port = std::make_unique<ReadOnlyMemoryPort>(bp, "class_sep_live_curve");
        BuilderPane::Options opts;
        opts.node_editor = true;
        BuilderPane pane(std::move(port), opts);
        pane.set_build_mode(true);
        pane.set_graph_mode(true);

        HeadlessImGui ui(1600.0f, 1100.0f);
        ui.draw_frame(pane);
        ui.draw_frame(pane);

        BlueprintRect canvas;
        REQUIRE(pane.item_rect("graph:canvas", &canvas));
        auto check_visible = [&](const char* item_key) {
            BlueprintRect r;
            const std::string key_str(item_key);
            REQUIRE(pane.item_rect(item_key, &r));
            INFO("item: " << key_str << " rect=[" << r.x << "," << r.y << ".." << r.right() << "," << r.bottom()
                          << "] canvas=[" << canvas.x << "," << canvas.y << ".." << canvas.right() << ","
                          << canvas.bottom() << "]");
            CAPTURE(key_str);
            CAPTURE(r.x);
            CAPTURE(r.y);
            CAPTURE(r.right());
            CAPTURE(r.bottom());
            CAPTURE(canvas.x);
            CAPTURE(canvas.y);
            CAPTURE(canvas.right());
            CAPTURE(canvas.bottom());
            CHECK(r.x >= canvas.x);
            CHECK(r.y >= canvas.y);
            CHECK(r.right() <= canvas.right());
            CHECK(r.bottom() <= canvas.bottom());
        };
        check_visible("graph:node:catalog:live:loss");
        check_visible("graph:pin:source:accuracy_history:out");
        check_visible("graph:pin:panel:live_curve:y");
        check_visible("graph:node:state:selected_digit");
    }
}
