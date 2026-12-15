// The panel frame model at the host: each data panel's stored state in its scope (the run
// identity, the instrument and the panel id) and the page cover of the instrument scope. The page
// opens in the first frame in which no visible data panel is Loading and never covers again in
// that scope; explicit states are answers; a busy loader never keeps the old scope's frame.
// Test suite "gpu": the ctest entry caliper_blueprint_runtime_gpu.
#include "../../../caliper_codes.gen.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "pages/view_loading.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_data.h"

#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/session/values.h>

#include <doctest/doctest.h>

#include <chrono>
#include <map>
#include <memory>
#include <string>

using namespace caliper_host;
using namespace blueprint_test;

namespace {

// Each panel's data as the session would resolve it now; a busy loader answers resolve.busy.
struct Answers final : BlueprintPanelSource {
    std::map<std::string, PanelData> by_panel;
    bool busy = false;
    std::uint64_t rev = 1;
    caliper_builder::DataSources* served = nullptr;
    caliper_builder::DataSources* frame_sources() override { return busy ? nullptr : served; }
    bool frame_held() const override { return busy; }
    PanelData resolve(const blueprint::Blueprint&, std::string_view id) override {
        if (busy) {
            PanelData d;
            d.panel = std::string(id);
            d.error = caliper_builder::Error(caliper_codes::kResolveBusy, "A loader is running.", "worker");
            return d;
        }
        const auto it = by_panel.find(std::string(id));
        return it == by_panel.end() ? failed(caliper_codes::kPanelNotFound, std::string(id), std::string(id)) : it->second;
    }
    std::uint64_t revision() const override { return rev; }
};

// A heatmap of one live source: waiting for its step, or its data at that step.
PanelData waiting(const std::string& panel) {
    PanelData d = data({}, blueprint::Primitive::heatmap, panel);
    d.sources = {{"values", "live", caliper::SourceState::pending, {}}};
    return d;
}
PanelData arrived(const std::string& panel, std::int64_t step, float value = 1.0f) {
    std::vector<float> v(16 * 16);
    for (int i = 0; i < 256; ++i) v[i] = (i % 17 == 0) ? value : 0.0f;
    PanelData d = data({f32("values", "live", {16, 16}, v)}, blueprint::Primitive::heatmap, panel);
    d.sources = {{"values", "live", caliper::SourceState::ready, step}};
    return d;
}

// A series with no values: the panel's empty state.
PanelData empty_series(const std::string& panel) {
    return data({column("x", "m.step", json::array()), column("y", "m.loss", json::array())},
                blueprint::Primitive::series, panel);
}

blueprint::Piece inline_piece(const std::string& name, const std::string& luau) {
    blueprint::Piece p;
    p.name = name;
    p.version = 1;
    p.ui = blueprint::Ui{16.0};
    p.files["ui.luau"] = luau;
    p.hash = caliper_builder::programs::piece_hash(p);
    return p;
}

void add_ui_program(blueprint::Blueprint& bp, const blueprint::Piece& piece, const std::string& panel,
                    const std::string& pinned_hash) {
    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "p_" + panel;
    prog.panel = panel;
    prog.piece = blueprint::PieceRef{piece.name, piece.version, pinned_hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);
}

// The page's frame: while the page cover is on, the panels leave their loading surfaces to the
// page (ViewLoading's project mode), as blueprint_page.cpp draws them.
struct Page {
    BlueprintOffscreen* c;
    BlueprintRuntime& rt;
    int openings = 0;
    bool was_covered = true;
    Image frame(int w = 960, int h = 600) {
        const Image img = render(w, h, [&](const ImRect& area) {
            ViewLoading loading(true, rt.page_covered());
            rt.draw(area, c->look());
        }, 1);
        if (was_covered && !rt.page_covered()) ++openings;
        was_covered = rt.page_covered();
        return img;
    }
};

const char* kTwoControls = R"(caliper_blueprint = 4
[[source]]
id = "live"
catalog = "live:act"
[[source]]
id = "m"
catalog = "table:run"
[[panel]]
id = "live"
primitive = "heatmap"
bind = { values = "live" }
[[panel]]
id = "empty"
primitive = "series"
bind = { x = "m.step", y = ["m.loss"] }
[[control]]
id = "lr"
kind = "slider"
title = "Learning rate"
bind = "param:lr"
options = { max = 0.1, min = 0.001 }
[[control]]
id = "pause"
kind = "button"
bind = "run:pause"
[layout]
split = "vertical"
children = ["live", "empty", { split = "horizontal", children = ["lr", "pause"] }]
)";

}  // namespace

TEST_SUITE("gpu") {

TEST_CASE("frame model: with two controls, an empty panel and a panel that waits for each live step, the page opens once") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    Answers source;
    source.by_panel["live"] = waiting("live");
    source.by_panel["empty"] = empty_series("empty");
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_source(&source);
    rt->set_blueprint(parse(kTwoControls));
    Page page{c, *rt};
    CHECK(rt->page_covered());
    page.frame();
    // The empty state is an answer; the live panel has no frame yet, so the page stays covered.
    CHECK(rt->page_covered());
    REQUIRE(rt->prepared("empty"));
    CHECK(rt->prepared("empty")->state.kind == PanelStateKind::empty);
    CHECK(rt->panel_phase("empty") == BlueprintPanelPhase::settled);
    CHECK(rt->panel_phase("live") == BlueprintPanelPhase::loading);
    source.by_panel["live"] = arrived("live", 1);
    ++source.rev;
    page.frame();
    CHECK_FALSE(rt->page_covered());
    CHECK(rt->panel_phase("live") == BlueprintPanelPhase::settled);
    // Each live step waits, then arrives; no later frame covers a settled panel.
    for (std::int64_t step = 2; step <= 5; ++step) {
        CAPTURE(step);
        source.by_panel["live"] = waiting("live");
        ++source.rev;
        page.frame();
        CHECK_FALSE(rt->page_covered());
        CHECK(rt->panel_phase("live") == BlueprintPanelPhase::held);
        CHECK(rt->panel_phase("empty") == BlueprintPanelPhase::settled);
        source.by_panel["live"] = arrived("live", step);
        ++source.rev;
        page.frame();
        CHECK_FALSE(rt->page_covered());
        CHECK(rt->panel_phase("live") == BlueprintPanelPhase::settled);
    }
    CHECK(page.openings == 1);
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("frame model: a second instrument opened in the same run starts covered and opens once") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    caliper_builder::StepHistory history;
    caliper_builder::ValueStore values;
    history.select_run("run-a");
    Answers source;
    source.by_panel["live"] = arrived("live", 1);
    source.by_panel["empty"] = empty_series("empty");
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_source(&source);
    rt->set_instrument_state(&values, &history);
    rt->set_blueprint(parse(kTwoControls));
    Page page{c, *rt};
    page.frame();
    CHECK_FALSE(rt->page_covered());
    // The page reuses its runtime for the next instrument: clear_blueprint, then the new blueprint.
    rt->clear_blueprint();
    blueprint::Blueprint second = parse(kTwoControls);
    second.instrument.title = "Second";
    source.by_panel["live"] = waiting("live");
    ++source.rev;
    rt->set_blueprint(second);
    CHECK(rt->page_covered());
    page.was_covered = true;
    page.openings = 0;
    page.frame();
    CHECK(rt->page_covered());
    CHECK(rt->panel_phase("live") == BlueprintPanelPhase::loading);
    source.by_panel["live"] = arrived("live", 2);
    ++source.rev;
    page.frame();
    CHECK_FALSE(rt->page_covered());
    for (int i = 0; i < 3; ++i) {
        source.by_panel["live"] = i % 2 ? arrived("live", 3 + i) : waiting("live");
        ++source.rev;
        page.frame();
    }
    CHECK(page.openings == 1);
    CHECK_FALSE(rt->page_covered());
    rt->set_instrument_state(nullptr, nullptr);
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("frame model: an error card, a refusal and Source Unavailable do not keep the page covered") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    blueprint::Blueprint bp = parse(R"(caliper_blueprint = 4
[[source]]
id = "live"
catalog = "live:act"
[[source]]
id = "gone"
catalog = "live:gone"
[[panel]]
id = "live"
primitive = "heatmap"
bind = { values = "live" }
[[panel]]
id = "gone"
primitive = "heatmap"
bind = { values = "gone" }
[[panel]]
id = "broken"
primitive = "ui"
[[panel]]
id = "refused"
primitive = "ui"
[layout]
split = "horizontal"
children = ["live", "gone", "broken", "refused"]
)");
    const blueprint::Piece broken = inline_piece("broken_piece", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    error("the piece fails")
end }
)luau");
    const blueprint::Piece pinned = inline_piece("pinned_piece", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    ui.text("never drawn")
end }
)luau");
    add_ui_program(bp, broken, "broken", broken.hash);
    // A pin whose hash is not the piece's: the host refuses the program and shows the refusal.
    add_ui_program(bp, pinned, "refused", "sha256:" + std::string(64, '0'));
    Answers source;
    source.by_panel["live"] = waiting("live");
    PanelData gone = data({}, blueprint::Primitive::heatmap, "gone");
    gone.sources = {{"values", "gone", caliper::SourceState::unavailable, {}}};
    source.by_panel["gone"] = gone;
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_source(&source);
    rt->set_blueprint(bp);
    Page page{c, *rt};
    page.frame(1440, 600);
    CHECK(rt->page_covered());
    for (const char* id : {"gone", "broken", "refused"}) {
        CAPTURE(id);
        CHECK(rt->panel_phase(id) == BlueprintPanelPhase::settled);
    }
    REQUIRE(rt->ui_panel_output("broken"));
    CHECK(rt->ui_panel_output("broken")->error_card);
    REQUIRE(rt->ui_panel_output("refused"));
    CHECK(rt->ui_panel_output("refused")->error.code == caliper_builder::programs::kPieceHashMismatch);
    CHECK(rt->prepared("gone")->state.kind != PanelStateKind::waiting);
    source.by_panel["live"] = arrived("live", 1);
    ++source.rev;
    page.frame(1440, 600);
    CHECK_FALSE(rt->page_covered());
    for (int i = 0; i < 3; ++i) {
        source.by_panel["live"] = i % 2 ? arrived("live", 2 + i) : waiting("live");
        ++source.rev;
        page.frame(1440, 600);
        CHECK_FALSE(rt->page_covered());
    }
    CHECK(page.openings == 1);
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("frame model: Lock Layout and unlock keep the live piece frame and script state") {
    auto* c = canvas();
    if (!c) return;
    auto bp = parse(R"(caliper_blueprint = 4
[[panel]]
id = "main"
primitive = "ui"
)");
    const auto piece = inline_piece("layout_state", R"luau(
local color = 0xffbe9628
return { draw = function(_ctx: UiContext)
    canvas.begin("mark", 80, 60)
    canvas.rect_filled(0, 0, 80, 60, color)
    canvas.finish()
    color = 0xff2864dc
end }
)luau");
    add_ui_program(bp, piece, "main", piece.hash);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures(), /*live_pieces=*/true); });
    rt->set_blueprint(bp);
    Page page{c, *rt};
    const auto next_publication = [&] {
        // Use the GPU fixture's hang guard while the live piece draws.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        for (;;) {
            auto image = page.frame();
            const auto output = rt->ui_panel_output("main");
            REQUIRE(output);
            REQUIRE_MESSAGE(output->error.ok(), output->error.message);
            if (output->published) return image;
            REQUIRE(std::chrono::steady_clock::now() < deadline);
        }
    };
    REQUIRE(next_publication().count(near(0xffbe9628u)).n > 0);
    const auto changed = near(0xff2864dcu);
    REQUIRE(next_publication().count(changed).n > 0);
    const auto* host = rt->ui_panel_host("main");
    REQUIRE(host);
    for (bool locked : {true, false}) {
        CAPTURE(locked);
        if (locked) bp.instrument.layout_locked = true;
        else bp.instrument.layout_locked.reset();
        rt->set_blueprint(bp);
        CHECK(rt->blueprint()->instrument.layout_locked == bp.instrument.layout_locked);
        REQUIRE(rt->ui_panel_host("main") == host);
        CHECK(page.frame().count(changed).n > 0);
        CHECK_FALSE(rt->page_covered());
        CHECK(next_publication().count(changed).n > 0);
    }
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("frame model: a new panel after the page opened shows its own loading surface and the others keep their frames") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    Answers source;
    source.by_panel["live"] = arrived("live", 1);
    source.by_panel["empty"] = empty_series("empty");
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_source(&source);
    const blueprint::Blueprint first = parse(kTwoControls);
    rt->set_blueprint(first);
    Page page{c, *rt};
    const Image before = page.frame();
    REQUIRE_FALSE(rt->page_covered());
    const BlueprintLayoutPanel* live_before = rt->layout().find("live");
    REQUIRE(live_before);
    const BlueprintRect live_rect = live_before->rect;
    // The person adds a panel whose source has no data yet.
    blueprint::Blueprint added = first;
    blueprint::Panel extra = *first.find_panel("live");
    extra.id = "extra";
    added.panels.push_back(extra);
    added.layout = parse(R"(caliper_blueprint = 4
[[panel]]
id = "live"
primitive = "text"
[[panel]]
id = "empty"
primitive = "text"
[[panel]]
id = "extra"
primitive = "text"
[[control]]
id = "lr"
kind = "slider"
bind = "param:lr"
[[control]]
id = "pause"
kind = "button"
bind = "run:pause"
[layout]
split = "vertical"
children = [{ split = "horizontal", children = ["live", "extra"] }, "empty", { split = "horizontal", children = ["lr", "pause"] }]
)").layout;
    source.by_panel["extra"] = waiting("extra");
    rt->set_blueprint(added);
    ViewLoading::Reports reported{};
    bool project = true;
    const Image after = render(960, 600, [&](const ImRect& area) {
        ViewLoading loading(true, rt->page_covered());
        project = ViewLoading::project();
        reported = ViewLoading::reports();
        rt->draw(area, c->look());
    }, 1);
    CHECK_FALSE(rt->page_covered());
    CHECK_FALSE(project);   // the panels draw their own loading surfaces
    CHECK(ViewLoading::reports().waits > reported.waits);
    CHECK(rt->panel_phase("extra") == BlueprintPanelPhase::loading);
    CHECK(rt->panel_phase("live") == BlueprintPanelPhase::settled);
    CHECK(rt->panel_phase("empty") == BlueprintPanelPhase::settled);
    // The new panel's own surface: its loading bar in the accent colour inside its rectangle.
    const BlueprintLayoutPanel* extra_panel = rt->layout().find("extra");
    REQUIRE(extra_panel);
    const BlueprintRect er = extra_panel->rect;
    CHECK(after.count(near(c->look().accent & 0xffffff, 8), (int)er.x, (int)er.y, (int)er.right(), (int)er.bottom()).n > 0);
    // The settled panel keeps its frame at full strength: its key colours in its rectangle.
    const BlueprintLayoutPanel* live_after = rt->layout().find("live");
    REQUIRE(live_after);
    const BlueprintRect lr = live_after->rect;
    CHECK(after.count(bright, (int)lr.x, (int)lr.y, (int)lr.right(), (int)lr.bottom()).n > 50);
    CHECK(before.count(bright, (int)live_rect.x, (int)live_rect.y, (int)live_rect.right(), (int)live_rect.bottom()).n > 50);
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("frame model: a busy loader at a run switch draws no frame of the old run in the new scope") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    caliper_builder::StepHistory history;
    caliper_builder::ValueStore values;
    history.select_run("run-a");
    Answers source;
    source.by_panel["live"] = arrived("live", 1, 1.0f);
    source.by_panel["empty"] = empty_series("empty");
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_source(&source);
    rt->set_instrument_state(&values, &history);
    rt->set_blueprint(parse(kTwoControls));
    Page page{c, *rt};
    const Image run_a = page.frame();
    REQUIRE_FALSE(rt->page_covered());
    REQUIRE(rt->prepared("live"));
    REQUIRE(rt->prepared("live")->state.ready());
    const BlueprintRect lr = rt->layout().find("live")->rect;
    const auto old_pixels = run_a.count(bright, (int)lr.x, (int)lr.y, (int)lr.right(), (int)lr.bottom()).n;
    REQUIRE(old_pixels > 50);
    // Within the old scope a busy loader holds the settled frame.
    source.busy = true;
    ++source.rev;
    page.frame();
    CHECK(rt->panel_phase("live") == BlueprintPanelPhase::held);
    CHECK(rt->prepared("live")->state.ready());
    // Another run while the loader is still busy: a new scope, which wins over the busy loader.
    history.select_run("run-b");
    ++source.rev;
    page.frame();
    CHECK(rt->page_covered());
    CHECK(rt->panel_phase("live") == BlueprintPanelPhase::loading);
    REQUIRE(rt->prepared("live"));
    CHECK(rt->prepared("live")->state.kind == PanelStateKind::waiting);
    // Drawn without the page cover, the panel shows its loading surface and no data of run-a.
    const Image uncovered = render(960, 600, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
    const BlueprintRect lr_b = rt->layout().find("live")->rect;
    // The heatmap's bright diagonal of run-a is gone: only the surface's text stays bright.
    CHECK(uncovered.count(bright, (int)lr_b.x, (int)lr_b.y, (int)lr_b.right(), (int)lr_b.bottom()).n < old_pixels / 4);
    CHECK(rt->prepared("live")->state.kind == PanelStateKind::waiting);
    rt->set_instrument_state(nullptr, nullptr);
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("frame model: a worker keeps the evaluation text only at its drawn cursor") {
    auto* c = canvas();
    if (!c) return;
    namespace cb = caliper_builder;
    const auto bp = parse(R"(caliper_blueprint = 4
[[source]]
id = "score"
catalog = "live:eval.score"
transform = [{ op = "slice", axis = 0, index = 0 }]
[[source]]
id = "clock"
catalog = "live:clock"
history = 4
[[state]]
id = "count"
type = "number"
default = 1.0
[[panel]]
id = "answer"
primitive = "text"
options = { format = "{score:.0f} {count:.0f}", fields = { score = "score", count = { state = "count" } } }
[layout]
panel = "answer"
)");
    struct Reply final : cb::CatalogDataSource {
        cb::TensorData value;
        std::uint64_t generation(const std::string&) override { return 1; }
        cb::ServedData read(const std::string&, const cb::ServedRequest&) override {
            cb::ServedData result;
            result.tensor = value;
            return result;
        }
    };
    auto reply = std::make_shared<Reply>();
    auto raw = cb::TensorData::allocate(cb::DType::f32, {32});
    REQUIRE(raw.error.ok());
    auto* score = reinterpret_cast<float*>(raw.tensor.mutable_data());
    *score = 888888;
    reply->value = raw.tensor;
    cb::DataSources served;
    REQUIRE(served.set(cb::CatalogKind::live, reply));
    cb::StepHistory history(64);
    auto tick = cb::TensorData::allocate(cb::DType::f32, {1});
    REQUIRE(tick.error.ok());
    history.configure(bp);
    history.append_view("live:clock", 10, tick.tensor);
    history.append_view("live:clock", 20, tick.tensor);
    history.append_view("live:eval.score", 20, raw.tensor);
    REQUIRE_FALSE(history.at("live:eval.score", 20));
    cb::CursorState held;
    held.live = false;
    held.step = 10;
    REQUIRE(history.set_cursor(held).step == 10);
    Answers source;
    source.served = &served;
    source.by_panel["answer"] = data({}, blueprint::Primitive::text, "answer");
    cb::ValueStore values;
    values.reset(bp);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_source(&source);
    rt->set_instrument_state(&values, &history);
    rt->set_blueprint(bp);
    ImRect content;
    rt->set_overlay([&](const BlueprintPanelFrame& frame) { content = frame.content; });
    Page page{c, *rt};
    const auto ink = [&](const Image& image) {
        return image.count(bright, int(content.Min.x), int(content.Min.y), int(content.Min.x) + 180,
                           int(content.Min.y) + 60).n;
    };
    const auto before = ink(page.frame());
    REQUIRE(before > 0);
    source.busy = true;
    ++source.rev;
    *score = 222222;
    CHECK(ink(page.frame()) == before);
    REQUIRE(values.set_state("count", 88888, "test", cb::CommandOrigin::ui, nullptr).ok());
    const auto changed = ink(page.frame());
    CHECK(changed > before);
    held.step = 20;
    REQUIRE(history.set_cursor(held).step == 20);
    const auto waiting = ink(page.frame());
    CHECK(waiting < changed);
    source.busy = false;
    ++source.rev;
    CHECK(ink(page.frame()) > waiting);
    c->with_context([&] { rt.reset(); });
}

// An evaluation that states no history answers the present model, so at a held cursor the resolver
// gives its newest reply with no step for the gate (test_resolve.cpp). The panel that shows it with a
// timed source at the cursor is Settled, with no held mark and no wait for the evaluation.
TEST_CASE("frame model: a newest evaluation reply at a held cursor settles its panel without a held mark") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    blueprint::Blueprint bp = parse(R"(caliper_blueprint = 4
[[source]]
id = "left"
catalog = "live:left"
[[source]]
id = "eval_probs"
catalog = "live:eval.probs"
[[panel]]
id = "scores"
primitive = "ui"
bind = { left = "left", probs = "eval_probs" }
[layout]
panel = "scores"
)");
    const blueprint::Piece piece = inline_piece("scores_piece", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local probs = sources.tensor("probs")
    local left = sources.tensor("left")
    ui.text(if probs then "Evaluated" else "Awaiting evaluation")
    state.set("shown_reply", if probs then probs.values[1] else -1)
    state.set("shown_left", if left then left.values[1] else -1)
end }
)luau");
    add_ui_program(bp, piece, "scores", piece.hash);
    caliper_builder::StepHistory history;
    caliper_builder::ValueStore values;
    history.configure(bp);
    for (std::int64_t step : {10, 30}) {
        caliper_builder::TensorResult t = caliper_builder::TensorData::allocate(caliper_builder::DType::f32, {1});
        REQUIRE(t.error.ok());
        *reinterpret_cast<float*>(t.tensor.mutable_data()) = float(step);
        history.append_view("live:left", step, t.tensor);
    }
    caliper_builder::CursorState hold;
    hold.live = false;
    hold.step = 10;
    REQUIRE(history.set_cursor(hold).step == 10);
    values.set_cursor(history.cursor());
    // What the resolver gives at the held cursor: the timed source at step 10 and the newest reply,
    // stamped step 30, with no step for the gate.
    PanelData held = data({f32("left", "left", {1}, {10.0f}), f32("probs", "eval_probs", {1}, {30.0f})},
                          blueprint::Primitive::ui, "scores");
    held.sources = {{"left", "left", caliper::SourceState::ready, 10},
                    {"eval_probs", "probs", caliper::SourceState::ready, std::nullopt, true}};
    held.slots[1].snapshot_step = 30;
    held.slots[1].live_only = true;
    Answers source;
    source.by_panel["scores"] = held;
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_source(&source);
    rt->set_instrument_state(&values, &history);
    rt->set_blueprint(bp);
    Page page{c, *rt};
    for (int frame = 0; frame < 3; ++frame) page.frame();
    CHECK_FALSE(rt->page_covered());
    CHECK(rt->panel_phase("scores") == BlueprintPanelPhase::settled);
    const auto out = rt->ui_panel_output("scores");
    REQUIRE(out);
    CHECK_FALSE(out->loading);
    CHECK_FALSE(out->held_mark);
    CHECK(out->source_gate.complete());
    CHECK(out->source_gate.step == 10);
    rt->set_instrument_state(nullptr, nullptr);
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("frame model: a builder preview open across a run change shows no data of the old run") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    caliper_builder::StepHistory history;
    caliper_builder::ValueStore values;
    history.select_run("run-a");
    Answers source;
    source.by_panel["live"] = waiting("live");
    source.by_panel["empty"] = empty_series("empty");
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_source(&source);
    rt->set_instrument_state(&values, &history);
    const blueprint::Blueprint bp = parse(kTwoControls);
    rt->set_blueprint(bp);
    // The builder shows a preview of the live panel with run-a's data.
    blueprint::Panel edited = *bp.find_panel("live");
    edited.title = "Edited";
    rt->set_preview(edited, arrived("live", 1, 1.0f), &bp);
    const Image run_a = render(960, 600, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
    const BlueprintRect lr = rt->layout().find("live")->rect;
    const auto old_pixels = run_a.count(bright, (int)lr.x, (int)lr.y, (int)lr.right(), (int)lr.bottom()).n;
    REQUIRE(old_pixels > 50);
    // Another run while the preview stays open: the new run has no data for the panel yet.
    history.select_run("run-b");
    ++source.rev;
    const Image run_b = render(960, 600, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
    const BlueprintRect lr_b = rt->layout().find("live")->rect;
    CHECK(run_b.count(bright, (int)lr_b.x, (int)lr_b.y, (int)lr_b.right(), (int)lr_b.bottom()).n < old_pixels / 4);
    CHECK(rt->panel_phase("live") == BlueprintPanelPhase::loading);
    // The new run's data arrives, and the preview shows it.
    source.by_panel["live"] = arrived("live", 1, 1.0f);
    ++source.rev;
    rt->clear_preview("live");
    rt->set_preview(edited, arrived("live", 1, 1.0f), &bp);
    render(960, 600, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
    CHECK(rt->panel_phase("live") == BlueprintPanelPhase::settled);
    rt->set_instrument_state(nullptr, nullptr);
    c->with_context([&] { rt.reset(); });
}

}  // TEST_SUITE("gpu")
