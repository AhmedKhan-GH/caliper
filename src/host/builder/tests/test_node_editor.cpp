// test_node_editor.cpp: Step 1 tests for the M19 Node Editor —
// feature gate, Blueprint v4 graph projection on all five MNIST instruments
// and v4 fixtures, all eight edge mechanisms, deterministic column layout,
// x.node_editor saved coordinate overrides, and headless ImGui rendering with
// item_rect() registration and node-click focus sync.
#include "builder/builder_pane.h"
#include "builder/node_editor_draw.h"
#include "builder/node_editor_layout.h"
#include "builder/node_editor_model.h"

#include "blueprint_runtime/blueprint_runtime.h"
#include "env_gen.h"

#include <caliper_builder/blueprint/format.h>

#include <doctest/doctest.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <imnodes_internal.h>

#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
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
        CHECK(g.count_category(NodeCategory::source) == 11);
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
