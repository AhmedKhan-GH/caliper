#include "exemplar_test_support.h"
using namespace exemplar_test;

TEST_SUITE("gpu") {

TEST_CASE("spike1: offscreen input injection across ImGui, ImPlot, VectorSurface, UiSceneHost, and keys") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    REQUIRE(c->resize(800, 600));

    const std::string luau = R"luau(
--!strict
local clicks = 0
local knob_x = 60.0
local dragging_knob = false
local wheel_sum = 0.0
local line_x = 0.5
local pick_count = 0

return {
    draw = function(ctx: UiContext): ()
        state.set("last_dt", ctx.dt)
        if ui.button("Act", 120, 28) then
            clicks += 1
            state.set("btn_clicks", clicks)
        end

        local inp = canvas.begin("vec", 320, 120)
        canvas.rect_filled(0, 0, 320, 120, theme.deep)
        if inp.wheel ~= 0 then
            wheel_sum += inp.wheel
            state.set("wheel_sum", wheel_sum)
        end
        local lp = canvas.local_pointer()
        if lp.pressed and inp.hit == "knob" then
            dragging_knob = true
        end
        if dragging_knob and lp.dragging then
            knob_x = math.clamp(lp.x, 12, 308)
            state.set("knob_x", knob_x)
        elseif dragging_knob and lp.released then
            dragging_knob = false
        end
        canvas.circle_filled(knob_x, 60, 14, theme.accent, { id = "knob", hit_padding = 4 })
        canvas.finish()

        if plot.begin("P", { width = 320, height = 140, x_min = 0, x_max = 1, y_min = 0, y_max = 1, legend = false }) then
            plot.line("s", { 0, 1 }, { 0.2, 0.8 })
            local nx, changed = plot.drag_line_x(1, line_x)
            if changed then
                line_x = nx
                state.set("line_x", line_x)
            end
            plot.finish()
        end

        if scene.begin("sc2d", 200, 160, { center_x = 0, center_y = 0, half_height = 1, interactive = false }) then
            scene.points("pts", { xs = { 0.0 }, ys = { 0.0 }, color = theme.accent, size = 32.0 })
            local r = scene.rect()
            state.set("sc_rx", r.x)
            state.set("sc_ry", r.y)
            local si = scene.finish()
            if si.pick and si.pick.entity == "pts" then
                pick_count += 1
                state.set("pick_count", pick_count)
            end
        end
        ui.same_line()
        if scene.begin("sc3d", 200, 160, { camera = "orbit", distance = 3.0, interactive = true }) then
            scene.points("pts3", { xs = { 0.0 }, ys = { 0.0 }, zs = { 0.0 }, color = theme.accent, size = 18.0 })
            local r = scene.rect()
            state.set("sc3_rx", r.x)
            state.set("sc3_ry", r.y)
            scene.finish()
        end
    end,
}
)luau";

    blueprint::Piece piece = make_inline_ui_piece("spike1_piece", luau);
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel p;
    p.id = "main";
    p.primitive = blueprint::Primitive::ui;
    p.title = "Spike 1";
    bp.panels.push_back(p);
    for (const char* sid : {"last_dt", "btn_clicks", "knob_x", "wheel_sum", "line_x",
                            "sc_rx", "sc_ry", "pick_count", "sc3_rx", "sc3_ry"}) {
        bp.states.push_back(
            make_num_state(sid, sid == std::string("knob_x") ? 60.0 : (sid == std::string("line_x") ? 0.5 : 0.0)));
    }
    blueprint::Control tr;
    tr.id = "transport";
    tr.kind = blueprint::ControlKind::transport;
    tr.bind = "cursor";
    bp.controls.push_back(tr);

    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "spike1_ui";
    prog.panel = "main";
    prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    caliper_builder::ValueStore values;
    values.reset(bp);
    caliper_builder::StepHistory history;
    blueprint::Source dummy_src;
    dummy_src.id = "s";
    dummy_src.catalog = "live:s";
    dummy_src.history = 16;
    bp.sources.push_back(dummy_src);
    history.configure(bp);
    auto t = caliper_builder::TensorData::allocate(caliper_builder::DType::f32, {1}).tensor;
    for (int step = 10; step <= 40; step += 10) history.append("live:s", step, t);

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_isolated();
        rt->set_instrument_state(&values, &history);
#if defined(__APPLE__)
        attach_metal(*rt, c);
#endif
        rt->set_blueprint(bp);
    });

    auto step_frame = [&](float dt, const std::function<void(ImGuiIO&)>& in) {
        std::string why;
        REQUIRE_MESSAGE(
            c->render_step(dt, in, [&](const ImRect& area) { rt->draw(area, c->look()); }, nullptr, &why),
            why);
    };

    for (int i = 0; i < 3; ++i) {
        step_frame(1.0f / 60.0f, [](ImGuiIO& io) {
            io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
            io.AddMouseButtonEvent(0, false);
            io.AddMouseButtonEvent(1, false);
            io.AddMouseButtonEvent(2, false);
        });
    }

    step_frame(0.05f, nullptr);
    CHECK(state_num(values, "last_dt") == doctest::Approx(0.05).epsilon(1e-4));

    const auto out0 = rt->ui_panel_output("main");
    REQUIRE(out0.has_value());
    REQUIRE_MESSAGE(out0->error.ok(), out0->error.code << ": " << out0->error.message);
    float btn_x = 0, btn_y = 0, vec_x = 0, vec_y = 0;
    for (const auto& w : out0->widgets) {
        if (w.label == "Act") { btn_x = w.rect[0] + w.rect[2] * 0.5f; btn_y = w.rect[1] + w.rect[3] * 0.5f; }
        if (w.kind == "canvas" && w.label == "vec") { vec_x = w.rect[0]; vec_y = w.rect[1]; }
    }
    REQUIRE(btn_x > 0.0f);
    REQUIRE(vec_x >= 0.0f);

    // Pre-hover frame before button-down hits VectorSurface knob cleanly.
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(vec_x + 60.0f, vec_y + 60.0f); });
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(vec_x + 180.0f, vec_y + 60.0f); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
    CHECK(state_num(values, "knob_x") == doctest::Approx(180.0).epsilon(2.0));

    // Wheel on VectorSurface canvas.
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMouseWheelEvent(0.0f, 2.0f); });
    CHECK(state_num(values, "wheel_sum") == doctest::Approx(2.0).epsilon(0.01));

    // ImGui button click.
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(btn_x, btn_y); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
    CHECK(state_num(values, "btn_clicks") == 1.0);

    // ImPlot drag_line_x.
    float plot_x = vec_x + 160.0f;
    float plot_y = vec_y + 120.0f + 70.0f;
    double line_before = state_num(values, "line_x");
    for (float off = -20.0f; off <= 40.0f && std::fabs(state_num(values, "line_x") - line_before) < 0.05; off += 6.0f) {
        step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(plot_x + off, plot_y); });
        step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
        step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(plot_x + off + 50.0f, plot_y); });
        step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
    }
    CHECK(state_num(values, "line_x") > line_before + 0.1);

#if defined(__APPLE__)
    // UiSceneHost 2D GPU click pick (delivers on +1 extra frame).
    const float sc_cx = static_cast<float>(state_num(values, "sc_rx")) + 100.0f;
    const float sc_cy = static_cast<float>(state_num(values, "sc_ry")) + 80.0f;
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(sc_cx, sc_cy); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
    int extra_frames = 0;
    while (state_num(values, "pick_count") < 1.0 && extra_frames < 5) {
        ++extra_frames;
        step_frame(1.0f / 60.0f, nullptr);
    }
    CHECK(state_num(values, "pick_count") == 1.0);
    CHECK(extra_frames == 1);

    // UiSceneHost 3D orbit drag.
    const float sc3_cx = static_cast<float>(state_num(values, "sc3_rx")) + 100.0f;
    const float sc3_cy = static_cast<float>(state_num(values, "sc3_ry")) + 80.0f;
    caliper_live_views::SceneView* sv3 = rt->ui_viewport_scene("main", "sc3d");
    REQUIRE(sv3 != nullptr);
    const auto* orb_before = std::get_if<caliper_scene::Orbit>(&sv3->camera());
    REQUIRE(orb_before != nullptr);
    const double az0 = orb_before->azimuth;
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(sc3_cx, sc3_cy); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(sc3_cx + 45.0f, sc3_cy - 20.0f); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
    const auto* orb_after = std::get_if<caliper_scene::Orbit>(&sv3->camera());
    REQUIRE(orb_after != nullptr);
    CHECK(std::fabs(orb_after->azimuth - az0) > 0.05);
#endif

    // Keyboard LeftArrow steps cursor from 40 -> 30.
    CHECK(history.cursor().step == 40);
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddKeyEvent(ImGuiKey_LeftArrow, true); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddKeyEvent(ImGuiKey_LeftArrow, false); });
    CHECK(history.cursor().step == 30);

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("gesture_replay: Class Separation replayed drag updates linked panels in same frame without mutating session") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const fs::path mnist_dir = fs::path(CALIPER_EXAMPLES_DIR) / "mnist";
    const fs::path gt_path = mnist_dir / "instruments/class_separation/class_separation.blueprint.toml";
    REQUIRE(fs::exists(gt_path));

    const std::string ws = fresh_dir("class_separation_replay");
    copy_pieces_dir(mnist_dir, ws);

    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto live = make_synthetic_mnist_source();
    s.data_sources().set(caliper_builder::CatalogKind::live, live);

    const std::string gt_toml = read_text_file(gt_path);
    REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Projection Replay"}}).contains("text"));
    REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", gt_toml}}).contains("diff"));
    const auto open_bp = s.open_blueprint();
    REQUIRE(open_bp.has_value());
    seed_class_separation_history(s.history(), open_bp->blueprint);
    s.values().set_cursor(s.history().cursor());

    auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    // Record live session state before replay to confirm blueprint.check is strictly non-mutating.
    const caliper_builder::CursorState live_cur_before = s.history().cursor();
    const double live_digit_before = state_num(s.values(), "selected_digit", -1.0);
    REQUIRE(live_cur_before.step == 40);
    REQUIRE(live_cur_before.live == true);
    REQUIRE(live_digit_before == 259.0);

    // Replay:
    //  step 0: drag class 2 axis handle inside class_projection (direct vector/scene interaction)
    //  step 1: step back via LeftArrow transport key -> updates cursor -> both class_projection and digit_inspector change on same frame
    //  step 2: drag step timeline / step back again -> updates both panels on same frame
    const json gestures = json::array({
        {{"op", "drag"}, {"panel", "class_projection"}, {"fx", 0.784}, {"fy", 0.472}, {"fx2", 0.66}, {"fy2", 0.56}, {"frames", 4}},   // the handle of class 2 at 1440x900
        {{"op", "key"}, {"key", "LeftArrow"}, {"expect_linked_change", true}},
        {{"op", "key"}, {"key", "LeftArrow"}, {"expect_linked_change", true}},
    });

    const json res = invoke_ok(s, "blueprint.check", {{"width", 1440}, {"height", 900}, {"gestures", gestures}});
    INFO("class_separation_replay=" << res["lint"].dump());
    CHECK(res["ok"] == true);
    CHECK(res["lint"].empty());
    REQUIRE(res["replay"].is_array());
    REQUIRE(res["replay"].size() == 3);

    // Step 0: Class-axis drag moves points inside class_projection without breaking any links.
    CHECK(res["replay"][0]["op"] == "drag");
    CHECK(res["replay"][0]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][0]["changed_panels"], "class_projection"));

    // Steps 1 and 2: Linked cursor scrub updates both class_projection and digit_inspector on the exact same frame.
    for (int step_idx : {1, 2}) {
        const json& sr = res["replay"][step_idx];
        CHECK(sr["mutated_links"] == true);
        CHECK(sr["linked_changed"] == true);
        CHECK(contains_str(sr["changed_panels"], "class_projection"));
        CHECK(contains_str(sr["changed_panels"], "digit_inspector"));

        int w = 0, h = 0;
        std::vector<uint8_t> rgba;
        const std::string png = decode_base64(sr["png_base64"].get<std::string>());
        REQUIRE(decode_png_rgba(png, &w, &h, &rgba));
        CHECK(w == 1440);
        CHECK(h == 900);
    }

    // Live session state must remain completely untouched after blueprint.check replay.
    const caliper_builder::CursorState live_cur_after = s.history().cursor();
    CHECK(live_cur_after.step == live_cur_before.step);
    CHECK(live_cur_after.live == live_cur_before.live);
    CHECK(state_num(s.values(), "selected_digit", -1.0) == live_digit_before);

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("gesture_replay: broken-link pieces fail with blueprint.lint_broken_link") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("broken_link_replay");
    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string driver_writes_luau = R"luau(
--!strict
local dragging = false
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        local _ = canvas.begin("drv", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.deep)
        local lp = canvas.local_pointer()
        if lp.pressed then
            dragging = true
        end
        if dragging and lp.down then
            local nv = math.clamp(lp.x / cw, 0.0, 1.0)
            if math.abs(nv - v) > 1e-4 then
                v = nv
                state.set("target_val", v)
            end
        elseif not lp.down then
            dragging = false
        end
        canvas.rect_filled(16, ch * 0.5 - 12, (cw - 32) * v, 24, theme.accent)
        canvas.circle_filled(16 + (cw - 32) * v, ch * 0.5, 10, theme.text)
        canvas.finish()
    end,
}
)luau";

    // Case A: viewer reads state.get("target_val") statically, but ignores it when drawing (auto-flagged!).
    {
        const std::string broken_viewer_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _ignored = state.get("target_val")
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("brk", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)
        canvas.rect_filled(20, 40, 80, 30, theme.line)
        canvas.text(20, 14, "Static Broken Readout", theme.text, { mono = true })
        canvas.finish()
    end,
}
)luau";
        const std::string toml = make_two_panel_inline_blueprint(
            "Broken Link Ignored", "target_val", 0.2, "drv_ok", driver_writes_luau, "vw_broken", broken_viewer_luau);
        const json gestures = json::array({
            {{"op", "drag"}, {"panel", "driver"}, {"fx", 0.20}, {"fy", 0.50}, {"fx2", 0.80}, {"fy2", 0.50}, {"frames", 4}},
        });
        const json res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});
        INFO("caseA=" << res["lint"].dump());
        CHECK(res["ok"] == false);
        REQUIRE(res["replay"].size() == 1);
        CHECK(res["replay"][0]["mutated_links"] == true);
        CHECK(res["replay"][0]["linked_changed"] == false);
        CHECK(lint_has_code(res["lint"], "blueprint.lint_broken_link"));
    }

    // Case B: viewer deliberately lags behind by 1 frame (auto-flagged on first mutated frame!).
    {
        const std::string lagged_viewer_luau = R"luau(
--!strict
local delayed_val = 0.2
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local cur = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("lag", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)
        canvas.rect_filled(16, 48, (cw - 32) * delayed_val, 28, theme.accent)
        canvas.text(16, 14, string.format("Lagged %.2f", delayed_val), theme.text, { mono = true })
        canvas.finish()
        delayed_val = cur
    end,
}
)luau";
        const std::string toml = make_two_panel_inline_blueprint(
            "Broken Link 1-Frame Lag", "target_val", 0.2, "drv_ok2", driver_writes_luau, "vw_lag", lagged_viewer_luau);
        const json gestures = json::array({
            {{"op", "drag"}, {"panel", "driver"}, {"fx", 0.20}, {"fy", 0.50}, {"fx2", 0.80}, {"fy2", 0.50}, {"frames", 4}},
        });
        const json res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});
        INFO("caseB=" << res["lint"].dump());
        CHECK(res["ok"] == false);
        REQUIRE(res["replay"].size() == 1);
        CHECK(res["replay"][0]["mutated_links"] == true);
        CHECK(res["replay"][0]["linked_changed"] == false);
        CHECK(lint_has_code(res["lint"], "blueprint.lint_broken_link"));
    }

    // Case C: driver forgets to call state.set (updates only a local variable), caught by expect_linked_change=true.
    {
        const std::string local_only_driver_luau = R"luau(
--!strict
local dragging = false
local local_v = 0.2
return {
    draw = function(_ctx: UiContext): ()
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("loc", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.deep)
        local lp = canvas.local_pointer()
        if lp.pressed then dragging = true end
        if dragging and lp.down then
            local_v = math.clamp(lp.x / cw, 0.0, 1.0)
        elseif not lp.down then
            dragging = false
        end
        canvas.rect_filled(16, ch * 0.5 - 12, (cw - 32) * local_v, 24, theme.accent)
        canvas.finish()
    end,
}
)luau";
        const std::string good_viewer_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("okv", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)
        canvas.rect_filled(16, 48, (cw - 32) * v, 28, theme.accent)
        canvas.text(16, 14, string.format("Val %.2f", v), theme.text, { mono = true })
        canvas.finish()
    end,
}
)luau";
        const std::string toml = make_two_panel_inline_blueprint(
            "Broken Link Local Only", "target_val", 0.2, "drv_local", local_only_driver_luau, "vw_good", good_viewer_luau);
        const json gestures = json::array({
            {{"op", "drag"}, {"panel", "driver"}, {"fx", 0.20}, {"fy", 0.50}, {"fx2", 0.80}, {"fy2", 0.50}, {"frames", 4}, {"expect_linked_change", true}},
        });
        const json res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});
        INFO("caseC=" << res["lint"].dump());
        CHECK(res["ok"] == false);
        REQUIRE(res["replay"].size() == 1);
        CHECK(res["replay"][0]["mutated_links"] == false);
        CHECK(res["replay"][0]["linked_changed"] == false);
        CHECK(lint_has_code(res["lint"], "blueprint.lint_broken_link"));
    }

    // Case D: fractional areas are linked views within one panel. The four
    // frames below are the replay API's default drag length, not a time bound.
    for (const std::string reader : {"state", "count", "mask", "is_selected"})
    for (const std::string mode : {"immediate", "lagged", "middle", "ignored", "partial"}) {
        CAPTURE(reader);
        CAPTURE(mode);
        const std::string area_luau = "local mode = \"" + mode + "\"\nlocal reader = \"" + reader + "\"\n" + R"luau(
local cached = 0.2
local changes = 0
local tick = 0
local function read_link()
    if reader == "count" then
        return if picks.count("rows") == 2 then 0.8 else 0.2
    elseif reader == "mask" then
        local bits = picks.mask("rows")
        return if bits ~= nil and buffer.len(bits) > 0 and buffer.readu8(bits, 0) == 6 then 0.8 else 0.2
    elseif reader == "is_selected" then
        return if picks.is_selected(2, "rows") then 0.8 else 0.2
    end
    return state.get("target_val")
end
return {draw = function(ctx: UiContext)
    tick += 1
    ui.area("outer", 0, 0, 1, 1, function()
        ui.area("control", 0, 0, 0.5, 1, function()
            local w, h = ui.avail_size()
            canvas.begin("handle", w, h)
            local raw = state.get("target_val")
            local v = if type(raw) == "number" then raw else 0.2
            canvas.rect_filled(0, 0, w, h, theme.deep, {id = "handle"})
            local x, _, drag = canvas.drag("handle", v * w, h * 0.5, {axis = "x"})
            if drag.changed then
                changes += 1
                state.set("target_val", x / w)
                if reader ~= "state" then
                    picks.select({keys = if changes % 2 == 1 then {1, 2} else {1}, space = "rows"})
                end
            end
            canvas.rect_filled(0, 0, x, h * 0.5, theme.accent)
            canvas.finish()
        end)
        local shared = read_link()
        local companion = if type(shared) == "number" then shared else 0.2
        ui.area("detail", 0.5, 0, 0.5, 0.4, function()
            local raw = read_link()
            local v = if type(raw) == "number" then raw else 0.2
            local shown = if mode == "lagged" or (mode == "middle" and changes == 2) then cached
                elseif mode == "ignored" then 0.2 else v
            local w, h = ui.avail_size()
            canvas.begin("response", w, h)
            canvas.rect_filled(0, 0, w * shown, h * 0.5, theme.accent)
            canvas.finish()
            cached = v
        end)
        ui.area("second", 0.5, 0.4, 0.5, 0.4, function()
            local v = companion
            local w, h = ui.avail_size()
            canvas.begin("second_response", w, h)
            canvas.rect_filled(0, 0, w * (if mode == "partial" then 0.2 else v), h * 0.5, theme.accent)
            canvas.finish()
        end)
        ui.area("animation", 0.5, 0.8, 0.5, 0.2, function()
            local w, h = ui.avail_size()
            canvas.begin("unrelated_animation", w, h)
            canvas.rect_filled(0, 0, w * (0.2 + (tick % 20) * 0.01), h * 0.5, theme.accent)
            canvas.finish()
        end)
    end)
end}
)luau";
        const auto piece = make_inline_ui_piece("area_link", area_luau);
        blueprint::Blueprint bp;
        bp.version = blueprint::kFormatVersion;
        bp.instrument.title = "Linked Areas";
        bp.states.push_back(make_num_state("target_val", 0.2));
        blueprint::Panel panel;
        panel.id = "areas";
        panel.primitive = blueprint::Primitive::ui;
        bp.panels.push_back(panel);
        bp.pieces.push_back(piece);
        blueprint::Program program;
        program.id = "areas_ui";
        program.panel = panel.id;
        program.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(program);
        const auto gestures = json::array({{{"op", "drag"}, {"panel", "areas"},
            {"fx", 0.1}, {"fy", 0.5}, {"fx2", 0.4}, {"fy2", 0.5}, {"expect_linked_change", true}}});
        const auto result = invoke_ok(s, "blueprint.check", {{"text", blueprint::to_toml(bp)},
            {"width", 760}, {"height", 420}, {"gestures", gestures}});
        INFO(result["runtime_errors"].dump(), result["lint"].dump());
        REQUIRE(result["runtime_errors"].empty());
        REQUIRE(result["replay"].size() == 1);
        CHECK(result["replay"][0]["mutated_links"] == true);
        CHECK(result["replay"][0]["linked_changed"] == (mode == "immediate"));
        CHECK(lint_has_code(result["lint"], "blueprint.lint_broken_link") == (mode != "immediate"));
    }

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("gesture_replay: click-only Luau error fails blueprint.check and populates runtime_errors") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("click_error_replay");
    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string click_throws_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("clk_err", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.deep)
        local lp = canvas.local_pointer()
        local clicked = lp.pressed
        if lp.dragging then
            state.set("target_val", math.clamp(lp.x / cw, 0.0, 1.0))
        end
        canvas.rect_filled(16, ch * 0.5 - 12, (cw - 32) * v, 24, theme.accent)
        canvas.finish()
        if clicked then
            error("click_boom")
        end
    end,
}
)luau";

    const std::string viewer_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("clk_vw", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)
        canvas.rect_filled(16, 48, (cw - 32) * v, 28, theme.accent)
        canvas.text(16, 14, string.format("Val %.2f", v), theme.text, { mono = true })
        canvas.finish()
    end,
}
)luau";

    const std::string toml = make_two_panel_inline_blueprint(
        "Click Runtime Error", "target_val", 0.2, "drv_click_err", click_throws_luau, "vw_click_err", viewer_luau);

    // Without gestures, the piece renders cleanly.
    const json static_res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}});
    INFO("static_lint=" << static_res["lint"].dump());
    CHECK(static_res["ok"] == true);
    CHECK(static_res["runtime_errors"].empty());

    // Replaying a click triggers the Luau error and fails blueprint.check via runtime_errors.
    const json gestures = json::array({
        {{"op", "click"}, {"panel", "driver"}, {"fx", 0.50}, {"fy", 0.50}},
    });
    const json res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});
    INFO("click_runtime_errors=" << res["runtime_errors"].dump());
    CHECK(res["ok"] == false);
    CHECK(res["lint"].empty());
    REQUIRE(res["runtime_errors"].is_array());
    REQUIRE_FALSE(res["runtime_errors"].empty());
    bool found_boom = false;
    for (const auto& entry : res["runtime_errors"]) {
        if (entry.is_string() && entry.get_ref<const std::string&>().find("click_boom") != std::string::npos) {
            found_boom = true;
            break;
        }
    }
    CHECK(found_boom);

    bool found_panel_err = false;
    for (const auto& p : res["panels"]) {
        if (p.is_object() && p.value("id", std::string()) == "driver") {
            const std::string pe = p.value("runtime_error", std::string());
            if (pe.find("click_boom") != std::string::npos) found_panel_err = true;
        }
    }
    CHECK(found_panel_err);

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("gesture_replay: drag across control leaf preserves UI release priority for same-frame link updates") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("drag_release_priority");
    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string release_driver_luau = R"luau(
--!strict
local dragging = false
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("rel_drv", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.deep)
        local lp = canvas.local_pointer()
        if lp.pressed then
            dragging = true
        end
        if dragging and lp.released then
            dragging = false
            v = 0.85
            state.set("target_val", v)
        elseif dragging and not lp.down then
            dragging = false
        end
        canvas.rect_filled(16, ch * 0.5 - 12, (cw - 32) * v, 24, theme.accent)
        canvas.finish()
    end,
}
)luau";

    const std::string viewer_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("rel_vw", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)
        canvas.rect_filled(16, 48, (cw - 32) * v, 28, theme.accent)
        canvas.text(16, 14, string.format("Val %.2f", v), theme.text, { mono = true })
        canvas.finish()
    end,
}
)luau";

    blueprint::Piece p_vw = make_inline_ui_piece("rel_viewer", viewer_luau);
    blueprint::Piece p_drv = make_inline_ui_piece("rel_driver", release_driver_luau);
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "Release Priority";
    bp.states.push_back(make_num_state("target_val", 0.2));
    bp.states.push_back(make_num_state("other_val", 0.5));

    blueprint::Panel pv;
    pv.id = "viewer";
    pv.primitive = blueprint::Primitive::ui;
    pv.title = "Viewer";
    bp.panels.push_back(pv);

    blueprint::Panel pd;
    pd.id = "driver";
    pd.primitive = blueprint::Primitive::ui;
    pd.title = "Driver";
    bp.panels.push_back(pd);

    blueprint::Control ctrl;
    ctrl.id = "other_slider";
    ctrl.kind = blueprint::ControlKind::slider;
    ctrl.bind = "state:other_val";
    ctrl.title = "Other";
    ctrl.options.min = 0.0;
    ctrl.options.max = 1.0;
    bp.controls.push_back(ctrl);

    bp.pieces.push_back(p_vw);
    bp.pieces.push_back(p_drv);

    blueprint::Program prog_vw;
    prog_vw.id = "viewer_ui";
    prog_vw.panel = "viewer";
    prog_vw.piece = blueprint::PieceRef{p_vw.name, p_vw.version, p_vw.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog_vw);

    blueprint::Program prog_drv;
    prog_drv.id = "driver_ui";
    prog_drv.panel = "driver";
    prog_drv.piece = blueprint::PieceRef{p_drv.name, p_drv.version, p_drv.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog_drv);

    // Put viewer first, control in the middle, driver last: dragging driver across the control
    // and releasing on top of the control must still run driver before viewer on the release frame.
    blueprint::LayoutNode root;
    root.kind = blueprint::LayoutNode::Kind::split;
    root.split = blueprint::SplitDirection::horizontal;
    root.shares = {35.0, 20.0, 45.0};
    root.children = {
        blueprint::LayoutNode::of_panel("viewer"),
        blueprint::LayoutNode::of_panel("other_slider"),
        blueprint::LayoutNode::of_panel("driver"),
    };
    bp.layout = std::move(root);

    const std::string toml = blueprint::to_toml(bp);
    const json gestures = json::array({
        {{"op", "drag"}, {"panel", "driver"}, {"fx", 0.50}, {"fy", 0.50}, {"x2", 340.0}, {"y2", 210.0}, {"frames", 4}, {"expect_linked_change", true}},
    });
    const json res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});
    INFO("release_priority_lint=" << res["lint"].dump());
    CHECK(res["ok"] == true);
    CHECK(res["lint"].empty());
    REQUIRE(res["replay"].size() == 1);
    CHECK(res["replay"][0]["mutated_links"] == true);
    CHECK(res["replay"][0]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][0]["changed_panels"], "viewer"));

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("gallery: reference PNGs match at 960x600 within 0.5% pixel tolerance") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const char* upd_env = std::getenv(caliper_env::kTestUpdateGallery);
    const bool update_mode = (upd_env != nullptr && std::string(upd_env) == "1");

    const fs::path gallery_dir = fs::path(CALIPER_GALLERY_DIR);
    // Showcase gesture_replay blueprint and its before/after reference PNGs at 960x600.
    {
        const fs::path gr_dir = gallery_dir / "gesture_replay";
        const std::string ws = fresh_dir("gallery_gesture_replay");
        copy_pieces_dir(gr_dir, ws);

        if (update_mode) {
            // Print canonical hashes for the two gallery pieces when regenerating.
            blueprint::Blueprint empty_bp;
            for (const char* pname : {"replay_probe_stage", "replay_probe_readout"}) {
                const auto fp = caliper_builder::find_piece(
                    caliper_builder::PieceLibrary::builtin(), ws, empty_bp,
                    blueprint::PieceFrom::workspace, pname, 1);
                if (!fp.error) {
                    std::fprintf(stderr, "[GALLERY] piece %s@1 hash = %s\n", pname, pg::piece_hash(fp.piece).c_str());
                } else {
                    std::fprintf(stderr, "[GALLERY] piece %s@1 error = %s: %s\n", pname, fp.error.code.c_str(),
                                 fp.error.message.c_str());
                }
            }
        }

        auto sp = open_test_session(ws);
        auto& s = *sp;
        auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
        s.set_host(host);

        const std::string bp_toml = read_text_file(gr_dir / "gesture_replay.blueprint.toml");
        const json gestures = json::parse(read_text_file(gr_dir / "gestures.json"));
        REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Gesture Replay Probe"}}).contains("text"));
        REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", bp_toml}}).contains("diff"));

        const json res = invoke_ok(s, "blueprint.check", {{"width", 960}, {"height", 600}, {"gestures", gestures}});
        INFO("gesture_replay_gallery=" << res["lint"].dump());
        CHECK(res["ok"] == true);
        CHECK(res["lint"].empty());
        REQUIRE(res["replay"].size() == 2);
        CHECK(res["replay"][0]["op"] == "wait");
        CHECK(res["replay"][0]["linked_changed"] == true);
        CHECK(res["replay"][1]["op"] == "drag");
        CHECK(res["replay"][1]["mutated_links"] == true);
        CHECK(res["replay"][1]["linked_changed"] == true);
        CHECK(contains_str(res["replay"][1]["changed_panels"], "probe_stage"));
        CHECK(contains_str(res["replay"][1]["changed_panels"], "probe_readout"));

        const std::string before_png = decode_base64(res["replay"][0]["png_base64"].get<std::string>());
        const std::string after_png = decode_base64(res["replay"][1]["png_base64"].get<std::string>());
        verify_or_update_gallery_png(gr_dir / "before.png", before_png, 960, 600, update_mode);
        verify_or_update_gallery_png(gr_dir / "after.png", after_png, 960, 600, update_mode);

        // Ensure before and after actually differ visually.
        int bw = 0, bh = 0, aw = 0, ah = 0;
        std::vector<uint8_t> b_rgba, a_rgba;
        REQUIRE(decode_png_rgba(before_png, &bw, &bh, &b_rgba));
        REQUIRE(decode_png_rgba(after_png, &aw, &ah, &a_rgba));
        CHECK(image_diff_ratio(b_rgba, a_rgba, 4) > 0.01);

        s.set_host(nullptr);
        s.close();
    }
}

}  // TEST_SUITE("gpu")
