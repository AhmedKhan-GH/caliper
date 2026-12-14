// test_node_editor.cpp: Step 1 tests for the M19 Node Editor —
// feature gate, Blueprint v4 graph projection on all five MNIST instruments
// and v4 fixtures, all eight edge mechanisms, deterministic column layout,
// x.node_editor saved coordinate overrides, and headless ImGui rendering with
// item_rect() registration and node-click focus sync.
#include "builder/builder_pane.h"
#include "builder/node_editor_layout.h"
#include "builder/node_editor_model.h"

#include "blueprint_runtime/blueprint_runtime.h"
#include "env_gen.h"

#include <caliper_builder/blueprint/format.h>

#include <doctest/doctest.h>
#include <imgui.h>
#include <imgui_internal.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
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
        cb::OpenBlueprint ob;
        ob.id = std::move(id);
        ob.blueprint = std::move(bp);
        ob.text = blueprint::to_toml(ob.blueprint);
        ob.dirty = false;
        open_ = std::move(ob);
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
            r.result = {{"pieces", json::array()}};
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
    uint64_t version() const override { return 1; }
    bool can_undo() const override { return false; }
    bool can_redo() const override { return false; }

    int mutating_calls = 0;

private:
    std::optional<cb::OpenBlueprint> open_;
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

TEST_CASE("node_editor: default off gate and CALIPER_NODE_EDITOR toggle") {
    const blueprint::Blueprint bp = parse_file(mnist_path("class_separation"));

    {
        ScopedEnvVar unset_gate(caliper_env::kNodeEditor, std::nullopt);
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
        BuilderPane pane(std::make_unique<ReadOnlyMemoryPort>(bp));
        CHECK_FALSE(pane.node_editor_enabled());
    }

    {
        ScopedEnvVar on_gate(caliper_env::kNodeEditor, "1");
        BuilderPane pane(std::make_unique<ReadOnlyMemoryPort>(bp));
        CHECK(pane.node_editor_enabled());
        pane.set_graph_mode(true);
        CHECK(pane.graph_mode());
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
        CHECK(g.count_category(NodeCategory::source) == 9);
        CHECK(g.count_category(NodeCategory::state) == 4);  // 3 declared + state:cursor
        CHECK(g.count_category(NodeCategory::control) == 2);
        CHECK(g.count_category(NodeCategory::piece) == 2);
        CHECK(g.count_category(NodeCategory::panel) == 2);
        CHECK(g.find_node("state:cursor") != nullptr);
        CHECK(g.has_edge("catalog:live:probe.class_separation.logits", "out", "source:probe_logits", "in"));
        CHECK(g.has_edge("source:probe_logits", "out", "source:digit_trajectory", "in"));
        CHECK(g.has_edge("state:selected_digit", "value", "source:digit_trajectory", "step[1].index"));
        CHECK(g.has_edge("control:step_transport", "write", "state:cursor", "write"));
        CHECK(g.has_edge("program:class_axes_ui", "ui", "panel:class_projection", "program"));
        CHECK(g.has_edge("source:digit_trajectory", "out", "panel:class_projection", "trajectory"));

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
        CHECK(g.count_category(NodeCategory::catalog) == 11);
        CHECK(g.count_category(NodeCategory::source) == 11);
        CHECK(g.count_category(NodeCategory::state) == 10);
        CHECK(g.count_category(NodeCategory::piece) == 5);
        CHECK(g.count_category(NodeCategory::panel) == 5);
        CHECK(g.count_edges(EdgeKind::program_panel) == 5);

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
