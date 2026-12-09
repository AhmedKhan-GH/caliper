// The blueprint page's rectangles from one function (blueprint_page_layout.h), at
// 2560x1440 and 1440x900 points, for every combination of build mode, the
// blueprint text strip and the side chat: each region inside the work area the
// host's strips leave, on whole pixels, none overlapping another; the canvas
// the largest; the chat's column as wide in build mode as outside it, with
// Properties above it; and outside build mode the chat's own column.
#include "builder/app_session.h"
#include "builder/blueprint_page.h"
#include "builder/blueprint_page_layout.h"
#include "builder/builder_pane.h"
#include "builder/side_chat.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <caliper_builder/session/session.h>

#include <doctest/doctest.h>

#include <imgui.h>
#include <imgui_internal.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <thread>
#include <vector>

// BlueprintPage::draw_bars() writes the host status bar via draw_host_status_items() (normally in landing_screen.cpp).
void draw_host_status_items(const char*) {}

using namespace caliper_host;

namespace {

bool inside(const BlueprintRect& outer, const BlueprintRect& r) {
    return r.x >= outer.x && r.y >= outer.y && r.right() <= outer.right() && r.bottom() <= outer.bottom();
}

bool apart(const BlueprintRect& a, const BlueprintRect& b) {
    return a.right() <= b.x || b.right() <= a.x || a.bottom() <= b.y || b.bottom() <= a.y;
}

bool whole(const BlueprintRect& r) {
    return r.x == std::round(r.x) && r.y == std::round(r.y) && r.w == std::round(r.w) && r.h == std::round(r.h);
}

double area_of(const BlueprintRect& r) { return (double)r.w * r.h; }

}  // namespace

TEST_CASE("blueprint page layout: every combination of Build, Text and Chat at two sizes") {
    for (const auto& size : {std::pair<float, float>{2560, 1440}, {1440, 900}}) {
        // The page bar (28) above, the status bar (22) and an approval
        // strip (96) below: the work area they leave.
        const BlueprintRect area{0.0f, 28.0f, size.first, size.second - 28.0f - 22.0f - 96.0f};
        for (int mask = 0; mask < 8; ++mask) {
            BlueprintPageLayoutInput in;
            in.area = area;
            in.build = mask & 1;
            in.text_open = mask & 2;
            in.chat = mask & 4;
            CAPTURE(size.first);
            CAPTURE(in.build);
            CAPTURE(in.text_open);
            CAPTURE(in.chat);
            const BuilderPaneLayout l = layout_blueprint_page(in);
            std::vector<BlueprintRect> regions = {l.canvas};
            if (l.left) regions.insert(regions.end(), {l.sources, l.primitives});
            if (l.right) regions.push_back(l.properties);
            if (l.strip) regions.push_back(l.strip_rect);
            if (l.chat) regions.push_back(l.chat_rect);
            for (const auto& r : regions) {
                CHECK(inside(area, r));
                CHECK(whole(r));
                CHECK(r.w > 0.0f);
                CHECK(r.h > 0.0f);
            }
            for (size_t i = 0; i < regions.size(); ++i)
                for (size_t j = i + 1; j < regions.size(); ++j) CHECK(apart(regions[i], regions[j]));
            for (const auto& r : regions) CHECK(area_of(l.canvas) >= area_of(r));
            CHECK(l.chat == in.chat);

            // The chat's column outside build mode, which ChatPane::draw_column() takes.
            ChatColumnInput ci;
            ci.window = {area.x, area.y, area.w, area.h};
            const ChatColumnLayout c = layout_chat_column(ci, ChatLayoutMetrics::for_text_scale(1.0f));
            if (!in.build) {
                CHECK_FALSE(l.left);
                CHECK_FALSE(l.right);
                CHECK_FALSE(l.strip);   // the text strip is build mode's
                if (in.chat) {
                    CHECK(l.chat_rect.x == c.column.x);
                    CHECK(l.chat_rect.w == c.column.w);
                    CHECK(l.canvas.w + l.chat_rect.w == area.w);
                } else {
                    CHECK(l.canvas.w == area.w);
                    CHECK(l.canvas.h == area.h);
                }
                continue;
            }
            REQUIRE(l.left);
            REQUIRE(l.right);
            CHECK(l.strip == in.text_open);
            if (in.text_open) {
                CHECK(l.strip_rect.y == l.canvas.bottom() + 1.0f);
                CHECK(l.strip_rect.w == l.canvas.w);
            }
            if (in.chat) {
                // The chat keeps its width, under Properties in the right column.
                CHECK(l.right_column.w == c.column.w);
                CHECK(l.right_column.right() == area.right());
                CHECK(l.chat_rect.x == l.properties.x);
                CHECK(l.chat_rect.w == l.properties.w);
                CHECK(l.chat_rect.y == l.properties.bottom() + 1.0f);
                CHECK(l.chat_rect.bottom() == area.bottom());
                CHECK(l.chat_rect.h >= ChatLayoutMetrics::for_text_scale(1.0f).min_height);
            } else {
                CHECK(l.properties.h == area.h);
            }
        }
    }
}

TEST_CASE("blueprint page layout: the builder pane's rule is the page's") {
    BuilderPaneLayoutInput in;
    in.area = {0, 28, 1440, 850};
    in.build = true;
    in.chat = true;
    BlueprintPageLayoutInput p;
    p.area = in.area;
    p.build = true;
    p.chat = true;
    const BuilderPaneLayout a = blueprint_page_layout_rule(in, 1.0f), b = layout_blueprint_page(p);
    CHECK(a.canvas.x == b.canvas.x);
    CHECK(a.canvas.w == b.canvas.w);
    CHECK(a.chat_rect.y == b.chat_rect.y);
}

TEST_CASE("blueprint page: Run Again sits to the left of New Instrument and Open in browser, invokes its callback, and hides when cleared") {
    namespace fs = std::filesystem;
    const fs::path ws = fs::path(CALIPER_BLUEPRINT_TEST_TMP) / "blueprint-page-run-again";
    std::error_code ec;
    fs::remove_all(ws, ec);
    fs::create_directories(ws / "instruments" / "demo");
    {
        std::ofstream(ws / "instruments" / "demo" / "demo.caliper.toml", std::ios::binary)
            << "[instrument]\nid = 'test.demo'\nname = 'Demo'\nversion = '1.0.0'\nkind = 'blueprint'\nblueprint = 'demo.blueprint.toml'\n";
        std::ofstream(ws / "instruments" / "demo" / "demo.blueprint.toml", std::ios::binary)
            << "caliper_blueprint = 4\n[instrument]\ntitle = 'Demo'\n";
    }
    const fs::path foreign = ws / "foreign.blueprint.toml";
    {
        std::ofstream(foreign, std::ios::binary) << "caliper_blueprint = 4\n[instrument]\ntitle = 'Foreign'\n";
    }

    struct HeadlessPageUi {
        ImGuiContext* prev = ImGui::GetCurrentContext();
        ImGuiContext* ctx = ImGui::CreateContext();

        HeadlessPageUi() {
            ImGui::SetCurrentContext(ctx);
            ImGuiIO& io = ImGui::GetIO();
            io.IniFilename = nullptr;
            io.LogFilename = nullptr;
            io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
            io.DisplaySize = ImVec2(1440.0f, 900.0f);
            io.DeltaTime = 1.0f / 60.0f;
            sternbild::FontPaths paths = sternbild::default_font_paths();
            paths.display_font.clear();
            REQUIRE(sternbild::load_fonts(paths));
            sternbild::apply_style();
        }
        ~HeadlessPageUi() {
            sternbild::load_fonts_from_memory(nullptr, 0, nullptr, 0);
            ImGui::DestroyContext(ctx);
            ImGui::SetCurrentContext(prev);
        }
        void frame(const std::function<void()>& draw) {
            ImGui::NewFrame();
            draw();
            ImGui::Render();
            for (ImTextureData* tex : ImGui::GetPlatformIO().Textures) {
                if (tex->Status == ImTextureStatus_WantCreate || tex->Status == ImTextureStatus_WantUpdates) {
                    tex->SetTexID(static_cast<ImTextureID>(static_cast<intptr_t>(1)));
                    tex->SetStatus(ImTextureStatus_OK);
                } else if (tex->Status == ImTextureStatus_WantDestroy) {
                    tex->SetTexID(ImTextureID_Invalid);
                    tex->SetStatus(ImTextureStatus_Destroyed);
                }
            }
        }
    } ui;

    AppSession app;
    std::ostringstream err;
    AppSession::Options opts;
    opts.workspace = fs::canonical(ws).string();
    opts.chosen = true;
    opts.from = "--workspace";
    AppSession::Hooks hooks;
    hooks.err = &err;
    app.start(opts, hooks);
    struct SessionGuard {
        AppSession& app;
        BlueprintPage& page;
        ~SessionGuard() {
            app.close();
            page.shutdown();
        }
    };

    BlueprintPage page;
    SessionGuard guard{app, page};
    app.ensure_open();
    // Same 20 s session-open hang guard as adopt() in tests/test_app_session.cpp.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!app.session() && std::chrono::steady_clock::now() < deadline) {
        app.frame();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    REQUIRE_MESSAGE(app.session() != nullptr, app.open_error());

    page.set_new_instrument([] {});
    page.set_open_in_browser([](const std::string&) { return std::string(); });
    page.set_project_name("Demo");

    // Open the workspace blueprint via the real command queue.
    REQUIRE(page.request_open(app, "demo"));
    std::string open_err;
    while (!page.request_answered(&open_err) && std::chrono::steady_clock::now() < deadline) {
        app.frame();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    REQUIRE_MESSAGE(open_err.empty(), open_err);
    page.enter(app);

    auto draw_once = [&] {
        app.frame();
        ui.frame([&] { page.draw(app, "headless", nullptr); });
    };

    // Absent by default.
    draw_once();
    float run_rect[4] = {}, new_rect[4] = {}, browser_rect[4] = {};
    CHECK_FALSE(page.item_rect("page:run-again", run_rect));
    REQUIRE(page.item_rect("page:new-instrument", new_rect));
    REQUIRE(page.item_rect("page:browser", browser_rect));

    // Present in the page bar to the left of New Instrument and Open in browser without overlap.
    int clicks = 0;
    page.set_run_again([&] { ++clicks; });
    draw_once();
    REQUIRE(page.item_rect("page:run-again", run_rect));
    REQUIRE(page.item_rect("page:new-instrument", new_rect));
    REQUIRE(page.item_rect("page:browser", browser_rect));
    CHECK(run_rect[2] > 0.0f);
    CHECK(run_rect[3] > 0.0f);
    CHECK(run_rect[0] + run_rect[2] <= new_rect[0]);
    CHECK(new_rect[0] + new_rect[2] <= browser_rect[0]);
    CHECK(run_rect[1] < new_rect[1] + new_rect[3]);
    CHECK(new_rect[1] < run_rect[1] + run_rect[3]);

    // In build mode, builder page-bar items yield room and do not overlap Run Again.
    page.set_build_mode(true);
    draw_once();
    REQUIRE(page.item_rect("page:run-again", run_rect));
    REQUIRE(page.item_rect("page:new-instrument", new_rect));
    CHECK(run_rect[0] + run_rect[2] <= new_rect[0]);
    if (BuilderPane* b = page.builder()) {
        BlueprintRect build_btn;
        if (b->item_rect("bar:build", &build_btn)) CHECK(build_btn.right() <= run_rect[0]);
        BlueprintRect save_btn;
        if (b->item_rect("bar:save", &save_btn)) CHECK(save_btn.right() <= run_rect[0]);
    }
    page.set_build_mode(false);
    draw_once();
    REQUIRE(page.item_rect("page:run-again", run_rect));

    // Clicking Run Again invokes the callback once.
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(run_rect[0] + run_rect[2] * 0.5f, run_rect[1] + run_rect[3] * 0.5f);
    draw_once();
    io.AddMouseButtonEvent(0, true);
    draw_once();
    io.AddMouseButtonEvent(0, false);
    draw_once();
    CHECK(clicks == 1);

    // Clearing set_run_again removes the button on the next frame.
    page.set_run_again({});
    draw_once();
    CHECK_FALSE(page.item_rect("page:run-again", run_rect));

    // Foreign instrument files never offer Run Again even when a callback is set.
    page.set_run_again([&] { ++clicks; });
    std::string file_err;
    REQUIRE_MESSAGE(page.enter_file(app, foreign.string(), &file_err), file_err);
    draw_once();
    CHECK_FALSE(page.item_rect("page:run-again", run_rect));
    CHECK(clicks == 1);
}
