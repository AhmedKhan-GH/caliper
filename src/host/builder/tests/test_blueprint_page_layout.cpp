// The blueprint page's rectangles from one function (blueprint_page_layout.h), at
// 2560x1440 and 1440x900 points, for every combination of build mode, the
// blueprint text strip and the side chat: each region inside the work area the
// host's strips leave, on whole pixels, none overlapping another; the canvas
// the largest; the chat's column as wide in build mode as outside it, with
// Properties above it; and outside build mode the chat's own column.
#include "builder/app_session.h"
#include "builder/blueprint_page.h"
#include "builder/blueprint_page_layout.h"
#include "builder/blueprint_ui_driver.h"
#include "builder/builder_pane.h"
#include "builder/chat_pane.h"
#include "builder/save_prompt.h"
#include "instrument_loader.h"
#include "pages/instrument_page.h"
#include "builder/side_chat.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <caliper_builder/session/session.h>

#include <doctest/doctest.h>

#include <imgui.h>
#include <imgui_internal.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <vector>

// BlueprintPage::draw_bars() writes the host status bar via draw_host_status_items() (normally in landing_screen.cpp).
void draw_host_status_items(const char*) {}

// The headless target does not draw Landing. The Live script uses its page items.
bool LandingScreen::item_rect(const std::string&, float[4]) const {
    return false;
}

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

struct HeadlessPageUi {
    ImGuiContext* prev = ImGui::GetCurrentContext();
    ImGuiContext* ctx = ImGui::CreateContext();

    HeadlessPageUi() {
        ImGui::SetCurrentContext(ctx);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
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
    void click(float x, float y, const std::function<void()>& draw) {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(x, y);
        draw();
        io.AddMouseButtonEvent(0, true);
        draw();
        io.AddMouseButtonEvent(0, false);
        draw();
    }
    void key(ImGuiKey key, const std::function<void()>& draw, bool command = false) {
        ImGuiIO& io = ImGui::GetIO();
        const auto mod = io.ConfigMacOSXBehaviors ? ImGuiMod_Super : ImGuiMod_Ctrl;
        if (command) io.AddKeyEvent(mod, true);
        io.AddKeyEvent(key, true);
        draw();
        io.AddKeyEvent(key, false);
        if (command) io.AddKeyEvent(mod, false);
        draw();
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
};


// This fixture supplies the app's existing job hook. Jobs complete when the
// test calls them, and the command queue advances only when the test pumps it.
struct PageSession {
    std::ostringstream err;
    AppSession app;
    BlueprintPage page;
    std::function<void()> during_scan;

    explicit PageSession(const std::filesystem::path& ws) {
        AppSession::Options opts;
        opts.workspace = std::filesystem::canonical(ws).string();
        opts.chosen = true;
        opts.from = "--workspace";
        AppSession::Hooks hooks;
        hooks.err = &err;
        hooks.run_job = [this](const std::string& label, std::function<void()> work) {
            if (during_scan && label == "instrument.list" && app.worker_busy()) during_scan();
            work();
            return std::string();
        };
        app.start(opts, hooks);
        app.ensure_open();
        app.frame();
        REQUIRE_MESSAGE(app.session(), app.open_error());
    }
    ~PageSession() {
        app.close();
        page.shutdown();
    }
    void open(const std::string& id) {
        REQUIRE(page.request_open(app, id));
        app.frame();
        std::string error;
        REQUIRE(page.request_answered(&error));
        REQUIRE_MESSAGE(error.empty(), error);
        REQUIRE(page.take_open(app));
        page.enter(app);
    }
};

void write_instrument(const std::filesystem::path& ws, const std::string& id, const std::string& title) {
    const auto folder = ws / "instruments" / id;
    std::filesystem::create_directories(folder);
    std::ofstream(folder / (id + ".caliper.toml"))
        << "[instrument]\nid = 'test." << id << "'\nname = '" << title
        << "'\nversion = '1.0.0'\nkind = 'blueprint'\nblueprint = '" << id << ".blueprint.toml'\n";
    std::ofstream(folder / (id + ".blueprint.toml"))
        << "caliper_blueprint = 4\n[instrument]\ntitle = '" << title << "'\n";
}

}  // namespace

TEST_CASE("live click driver: Detach uses the verified position for the press") {
    HeadlessPageUi ui;
    BlueprintPage page;
    AppSession app;
    BlueprintUiDriver driver("click page:detach", "");
    driver.set_page("live");

    ImVec2 home;
    bool detach_hovered = false;
    int presses = 0, releases = 0;
    int home_activations = 0, detach_activations = 0;
    auto& io = ImGui::GetIO();
    const auto draw = [&] {
        ui.frame([&] {
            presses += io.MouseClicked[0];
            releases += io.MouseReleased[0];
            REQUIRE(sternbild::page_bar_begin());
            if (sternbild::key_button("", "Home")) ++home_activations;
            home = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()).GetCenter();
            driver.remember_page_item("page:home");
            if (sternbild::key_button("", "Detach")) ++detach_activations;
            detach_hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_NoNavOverride);
            driver.remember_page_item("page:detach");
            ImGui::EndMainMenuBar();
        });
    };
    const auto feed = [&] {
        driver.feed(page, app);
        driver.clear_page_items();
    };

    draw();
    feed();  // Queue the move to Detach.
    draw();
    REQUIRE(detach_hovered);

    // Queue another move after the hover draw and before the driver's press.
    const ImU32 move_id = ui.ctx->InputEventsNextEventId;
    io.AddMousePosEvent(home.x, home.y);
    REQUIRE(ui.ctx->InputEventsNextEventId != move_id);
    feed();
    draw();
    SUBCASE("A lost capture fails after one release") {
        REQUIRE(io.MouseDown[0]);
        const ImGuiID detach_id = ui.ctx->ActiveId;
        REQUIRE(detach_id != 0);
        ImGui::ClearActiveID();
        const std::string failure = "click page:detach: the button did not capture the press";
        const auto next_event = ui.ctx->InputEventsNextEventId;
        SUBCASE("Input resumes with the button held") {
            io.SetAppAcceptingEvents(false);
            feed();
            CHECK(driver.error() == failure);
            CHECK_FALSE(driver.released());
            draw();
            feed();
            CHECK(io.MouseDown[0]);
            CHECK_FALSE(driver.released());
            CHECK(ui.ctx->InputEventsNextEventId == next_event);
            io.SetAppAcceptingEvents(true);
        }
        SUBCASE("A release is already queued") { io.AddMouseButtonEvent(0, false); }
        SUBCASE("ImGui accepts the release immediately") { REQUIRE(io.AppAcceptingEvents); }
        feed();
        CHECK(ui.ctx->InputEventsNextEventId == next_event + 1);
        CHECK(driver.error() == failure);
        const auto diagnostic = driver.take_log();
        REQUIRE(diagnostic.size() == 1);
        CHECK(diagnostic[0].find("click page:detach capture diagnostic: lost capture;") != std::string::npos);
        CHECK(diagnostic[0].find("registration target=" + std::to_string(detach_id) +
                                 " active=" + std::to_string(detach_id)) != std::string::npos);
        CHECK(diagnostic[0].find("check target=" + std::to_string(detach_id) + " active=0") != std::string::npos);
        CHECK_FALSE(driver.released());
        draw();
        feed();
        CHECK(driver.released());
        CHECK_FALSE(io.MouseDown[0]);
        CHECK(driver.error() == failure);
        CHECK(driver.take_log().empty());
        CHECK(presses == 1);
        CHECK(releases == 1);
        CHECK(detach_activations == 0);
    }
    SUBCASE("Focus loss clears the held button while input is off") {
        REQUIRE(io.MouseDown[0]);
        io.SetAppAcceptingEvents(false);
        feed();
        const std::string failure = "click page:detach: ImGui rejected the release";
        CHECK(driver.error() == failure);
        CHECK_FALSE(driver.released());
        io.AddFocusEvent(false);
        draw();
        REQUIRE_FALSE(io.MouseDown[0]);
        feed();
        io.SetAppAcceptingEvents(true);
        CHECK(driver.released());
        CHECK(driver.error() == failure);
        CHECK(driver.take_log().empty());
        CHECK(presses == 1);
        CHECK(releases == 0);
        CHECK(detach_activations == 0);
    }
    SUBCASE("The captured press activates Detach") {
        feed();  // Check capture and queue the release.
        REQUIRE_MESSAGE(driver.error().empty(), driver.error());
        draw();
        feed();  // Check activation.

        REQUIRE_MESSAGE(driver.error().empty(), driver.error());
        CHECK(driver.done());
        CHECK(driver.take_log() == std::vector<std::string>{"clicked page:detach"});
        CHECK(presses == 1);
        CHECK(releases == 1);
        CHECK(home_activations == 0);
        CHECK(detach_activations == 1);
    }
}

TEST_CASE("live click driver: a jobs tray preserves the Detach press") {
    const auto ws = std::filesystem::path(CALIPER_BLUEPRINT_TEST_TMP) / "driver-live-jobs-tray";
    std::filesystem::create_directories(ws);
    HeadlessPageUi ui;
    PageSession fixture(ws);
    auto& app = fixture.app;
    auto& page = fixture.page;
    BlueprintUiDriver driver("worker busy", "");
    driver.set_page("live");

    JobsTray tray;
    JobSystem::JobView job;
    job.id = 1;
    job.label = "instrument.list";
    job.running = true;
    double now = 0.0;
    ImVec2 detach_point;
    int presses = 0, releases = 0, detach_activations = 0;
    auto& io = ImGui::GetIO();
    const auto draw = [&] {
        tray.begin_frame({job}, now);
        ui.frame([&] {
            presses += io.MouseClicked[0];
            releases += io.MouseReleased[0];
            const bool bar = sternbild::page_bar_begin();
            CHECK(bar);
            if (!bar) return;
            if (sternbild::key_button("", "Detach")) ++detach_activations;
            detach_point = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()).GetCenter();
            driver.remember_page_item("page:detach");
            ImGui::EndMainMenuBar();
            tray.draw();
        });
    };
    const auto feed = [&] {
        driver.feed(page, app);
        driver.clear_page_items();
    };
    const auto scan = [&](const std::function<void()>& sequence) {
        bool ran = false;
        fixture.during_scan = [&] {
            ran = true;
            sequence();
        };
        caliper_builder::CommandInvocation list;
        list.name = "instrument.list";
        auto result = app.session()->queue().submit(std::move(list));
        auto& queue = app.session()->queue();
        while (queue.peek()) app.frame();
        CHECK(ran);
        CHECK(result.get().ok);
    };

    SUBCASE("The scripted press survives the first tray draw") {
        driver = BlueprintUiDriver("worker busy;click page:detach", "");
        driver.set_page("live");
        scan([&] {
            feed();
            draw();
            feed();  // Move to the drawn Detach button.
            draw();
            feed();  // Press before the tray opens.
            now = JobsTrayPresence::kOpenDelay;
            draw();  // The tray appears after Detach captures the press.
            CHECK(tray.open());
            CHECK(io.MouseDown[0]);
            const ImGuiID detach_id = ui.ctx->ActiveId;
            CHECK(detach_id != 0);
            CHECK(ImGui::GetKeyOwner(ImGuiKey_MouseLeft) == detach_id);
            feed();  // Check capture and queue the release.
            CHECK_MESSAGE(driver.error().empty(), driver.error());
            draw();
            CHECK(detach_activations == 1);
            CHECK(app.worker_busy());
            feed();  // Verify the release.
            CHECK(driver.done());
            CHECK(driver.released());
            CHECK(driver.error().empty());
            CHECK(presses == 1);
            CHECK(releases == 1);
        });
    }

    SUBCASE("A held press spans the first tray draw") {
        scan([&] {
            feed();
            draw();
            io.AddMousePosEvent(detach_point.x, detach_point.y);
            draw();
            io.AddMouseButtonEvent(0, true);
            draw();
            const ImGuiID detach_id = ui.ctx->ActiveId;
            CHECK(detach_id != 0);
            now = JobsTrayPresence::kOpenDelay;
            draw();
            CHECK(tray.open());
            CHECK(io.MouseDown[0]);
            CHECK(ui.ctx->ActiveId == detach_id);
            CHECK(ui.ctx->ActiveIdMouseButton == 0);
            CHECK(ImGui::GetKeyOwner(ImGuiKey_MouseLeft) == detach_id);
            CHECK(detach_activations == 0);
            CHECK(app.worker_busy());
            io.AddMouseButtonEvent(0, false);
            draw();
            CHECK(detach_activations == 1);
            CHECK(presses == 1);
            CHECK(releases == 1);
        });
    }
}

TEST_CASE("live click driver: an earlier press cannot register a missing scripted target") {
    HeadlessPageUi ui;
    BlueprintPage page;
    AppSession app;
    BlueprintUiDriver driver("click page:detach", "");
    driver.set_page("live");

    ImVec2 home;
    bool detach_hovered = false, show_detach = true;
    int presses = 0, releases = 0, detach_activations = 0;
    auto& io = ImGui::GetIO();
    const auto draw = [&] {
        ui.frame([&] {
            presses += io.MouseClicked[0];
            releases += io.MouseReleased[0];
            REQUIRE(sternbild::page_bar_begin());
            sternbild::key_button("", "Home");
            home = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()).GetCenter();
            driver.remember_page_item("page:home");
            if (show_detach) {
                if (sternbild::key_button("", "Detach")) ++detach_activations;
                detach_hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_NoNavOverride);
                driver.remember_page_item("page:detach");
            }
            ImGui::EndMainMenuBar();
        });
    };
    const auto feed = [&] {
        driver.feed(page, app);
        driver.clear_page_items();
    };

    draw();
    feed();
    draw();
    REQUIRE(detach_hovered);
    io.AddMousePosEvent(home.x, home.y);
    io.AddMouseButtonEvent(0, true);
    io.AddMouseButtonEvent(0, false);
    feed();  // Queue the scripted press behind the earlier pair.
    draw();  // The earlier press registers with Detach present.
    feed();
    draw();  // The earlier release precedes the scripted move.
    show_detach = false;
    feed();
    draw();  // The scripted press has no Detach registration.
    feed();  // Check capture and queue its one release.

    const std::string failure = "click page:detach: the button did not capture the press";
    CHECK(driver.error() == failure);
    const auto diagnostic = driver.take_log();
    REQUIRE(diagnostic.size() == 1);
    CHECK(diagnostic[0].find("capture diagnostic: no registration;") != std::string::npos);
    CHECK(diagnostic[0].find("same=0") != std::string::npos);
    CHECK_FALSE(driver.released());
    draw();
    feed();
    CHECK(driver.released());
    CHECK(driver.error() == failure);
    CHECK(driver.take_log().empty());
    CHECK(presses == 2);
    CHECK(releases == 2);
    CHECK(detach_activations == 0);
}

TEST_CASE("click driver: Home requires a current draw and an idle worker only before the press") {
    const auto ws = std::filesystem::path(CALIPER_BLUEPRINT_TEST_TMP) / "driver-home";
    std::filesystem::create_directories(ws);
    HeadlessPageUi ui;
    PageSession fixture(ws);
    auto& app = fixture.app;
    auto& page = fixture.page;
    BlueprintUiDriver driver("click page:home", "");
    driver.set_page("blueprint");
    const auto feed = [&] {
        driver.feed(page, app);
        driver.clear_page_items();
    };
    bool home = false;
    const auto draw = [&] { ui.frame([&] { home = page.draw(app, "headless", nullptr).home; }); };
    feed();
    CHECK(driver.released());
    draw();
    float rect[4];
    REQUIRE(page.item_rect("page:home", rect));

    SUBCASE("The instrument has no Home rectangle yet") {
        driver.set_page("instrument");
        feed();
        CHECK(driver.released());
        CHECK_FALSE(driver.done());
    }
    SUBCASE("ImGui rejects the press") {
        feed();
        draw();
        ImGui::GetIO().SetAppAcceptingEvents(false);
        feed();
        ImGui::GetIO().SetAppAcceptingEvents(true);
        CHECK(driver.error() == "click page:home: ImGui rejected the press");
        CHECK(driver.take_log().empty());
        CHECK(driver.released());
    }
    SUBCASE("Home loses capture before release") {
        feed();
        draw();
        feed();
        draw();
        REQUIRE(ImGui::GetIO().MouseDown[0]);
        REQUIRE(ui.ctx->ActiveId != 0);
        std::string expected;
        SUBCASE("Before the driver checks capture") {
            ImGui::ClearActiveID();
            feed();
            expected = "click page:home: the button did not capture the press";
            CHECK(driver.error() == expected);
        }
        SUBCASE("Another item takes capture before the driver checks the press") {
            const ImGuiID home_id = ui.ctx->ActiveId;
            auto* window = ui.ctx->ActiveIdWindow;
            REQUIRE(window != nullptr);
            const ImGuiID other_id = window->GetID("##capture-transfer");
            REQUIRE(other_id != 0);
            REQUIRE(other_id != home_id);
            ImGui::SetActiveID(other_id, window);
            REQUIRE(ui.ctx->ActiveId == other_id);
            REQUIRE(ui.ctx->HoveredId == home_id);
            REQUIRE(ImGui::GetKeyOwner(ImGuiKey_MouseLeft) == home_id);
            const auto next_event = ui.ctx->InputEventsNextEventId;
            feed();
            CHECK(ui.ctx->InputEventsNextEventId == next_event + 1);
            expected = "click page:home: the button did not capture the press";
            CHECK(driver.error() == expected);
        }
        SUBCASE("After the driver queues the release") {
            feed();
            REQUIRE(driver.error().empty());
            ImGui::ClearActiveID();
            expected = "click page:home: the release did not activate the button";
        }
        CHECK_FALSE(driver.released());
        draw();
        CHECK(ImGui::GetIO().MouseReleased[0]);
        CHECK_FALSE(home);
        feed();
        CHECK(driver.released());
        CHECK(driver.error() == expected);
        CHECK(driver.take_log().empty());
    }
    SUBCASE("A scan blocks the press but not the release") {
        driver = BlueprintUiDriver("worker busy;click page:home", "");
        driver.set_page("blueprint");
        int scans = 0;
        fixture.during_scan = [&] {
            ++scans;
            feed();
        };
        const auto scan = [&] {
            caliper_builder::CommandInvocation list;
            list.name = "instrument.list";
            auto& queue = app.session()->queue();
            auto result = queue.submit(std::move(list));
            // The page can have other work ahead of this scan.
            while (queue.peek()) app.frame();
            REQUIRE(result.get().ok);
        };
        scan();  // Satisfy "worker busy". Home still needs idle.
        REQUIRE(scans == 1);
        draw();
        scan();
        CHECK(driver.released());
        draw();
        CHECK_FALSE(ImGui::GetIO().MouseClicked[0]);
        feed();  // Move.
        draw();
        scan();  // The worker became busy after hover.
        draw();
        CHECK_FALSE(ImGui::GetIO().MouseClicked[0]);
        REQUIRE(driver.take_log() == std::vector<std::string>{"the worker is busy", "waiting for an idle worker"});
        feed();
        draw();
        CHECK(ImGui::GetIO().MouseClicked[0]);
        CHECK_FALSE(driver.done());
        CHECK(driver.take_log().empty());
        scan();  // Release during work.
        REQUIRE(scans == 4);
        draw();
        CHECK(ImGui::GetIO().MouseReleased[0]);
        CHECK(home);
        CHECK_FALSE(driver.done());
        CHECK(driver.take_log().empty());
        feed();  // Verify the release before the driver retires.
        CHECK(driver.done());
        CHECK(driver.released());
        CHECK(driver.error().empty());
        CHECK(driver.take_log() == std::vector<std::string>{"clicked page:home"});
    }
}

TEST_CASE("click driver: a visible disabled tab cannot receive a click") {
    const auto ws = std::filesystem::path(CALIPER_BLUEPRINT_TEST_TMP) / "driver-tab";
    write_instrument(ws, "board", "Board");
    HeadlessPageUi ui;
    PageSession fixture(ws);
    InstrumentLoader loader({}, (ws / "data").string());
    loader.set_workspace(fixture.app.workspace());
    loader.scan((ws / "instruments").string());
    SavePrompt prompt;
    prompt.instruments.set_catalog(loader, nullptr);
    fixture.open("board");
    REQUIRE(prompt.ask("close", [] {}));
    BlueprintUiDriver driver("click tab:board", "");
    driver.set_save_prompt(&prompt);
    driver.set_page("blueprint");
    const auto draw = [&] {
        driver.clear_page_items();
        ui.frame([&] { fixture.page.draw(fixture.app, "headless", nullptr, false, &prompt); });
    };
    draw();
    fixture.app.session()->queue().drain();
    draw();
    float rect[4];
    REQUIRE(fixture.page.item_rect("tab:board", rect));
    driver.feed(fixture.page, fixture.app);
    draw();
    driver.feed(fixture.page, fixture.app);
    CHECK_FALSE(driver.error().empty());
    CHECK(driver.released());
    CHECK(driver.take_log().empty());
}

TEST_CASE("click driver: Graph omits the previous canvas targets") {
    const auto ws = std::filesystem::path(CALIPER_BLUEPRINT_TEST_TMP) / "driver-graph";
    write_instrument(ws, "board", "Board");
    std::ofstream(ws / "instruments/board/board.blueprint.toml", std::ios::app)
        << "[[panel]]\nid = 'note'\nprimitive = 'text'\noptions = { text = 'Note' }\n";
    HeadlessPageUi ui;
    PageSession fixture(ws);
    fixture.open("board");
    auto& page = fixture.page;
    page.set_build_mode(true);
    const auto draw = [&] { ui.frame([&] { page.draw(fixture.app, "headless", nullptr); }); };
    draw();
    float rect[4];
    REQUIRE(page.item_rect("panel:note", rect));
    REQUIRE(page.builder());
    page.builder()->set_graph_mode(true);
    draw();
    REQUIRE(page.builder()->item_rect("graph:canvas", nullptr));
    CHECK_FALSE(page.item_rect("panel:note", rect));
    CHECK_FALSE(page.builder()->item_rect("panel:note", nullptr));
}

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
    write_instrument(ws, "demo", "Demo");
    const fs::path foreign = ws / "foreign.blueprint.toml";
    {
        std::ofstream(foreign, std::ios::binary) << "caliper_blueprint = 4\n[instrument]\ntitle = 'Foreign'\n";
    }

    HeadlessPageUi ui;
    PageSession fixture(ws);
    auto& app = fixture.app;
    auto& page = fixture.page;
    page.set_new_instrument([] {});
    page.set_open_in_browser([](const std::string&) { return std::string(); });
    page.set_project_name("Demo");
    fixture.open("demo");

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
    ui.click(run_rect[0] + run_rect[2] * 0.5f, run_rect[1] + run_rect[3] * 0.5f, draw_once);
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

TEST_CASE("blueprint page: Home cancels a tab open queued by Don't Save") {
    namespace fs = std::filesystem;
    namespace cb = caliper_builder;
    const fs::path ws = fs::path(CALIPER_BLUEPRINT_TEST_TMP) / "blueprint-page-tab-home";
    std::error_code ec;
    fs::remove_all(ws, ec);
    write_instrument(ws, "meter", "Meter");
    write_instrument(ws, "meter_copy", "Meter Copy");

    HeadlessPageUi ui;
    PageSession fixture(ws);
    auto& app = fixture.app;
    auto& page = fixture.page;
    InstrumentLoader loader({}, (ws / "data").string());
    loader.set_workspace(app.workspace());
    loader.scan((fs::path(app.workspace()) / "instruments").string());
    SavePrompt prompt;
    prompt.instruments.set_catalog(loader, nullptr);
    fixture.open("meter_copy");

    auto& session = *app.session();
    cb::CommandInvocation edit;
    edit.name = "blueprint.set_text";
    edit.args = {{"text", "caliper_blueprint = 4\n[instrument]\ntitle = 'Meter Copy'\ndescription = 'Unsaved'\n"}};
    REQUIRE(session.invoke(std::move(edit)).ok);
    REQUIRE(SavePrompt::state(app) == SavePrompt::Unsaved::yes);

    bool home = false;
    const auto draw = [&] {
        ui.frame([&] {
            home = page.draw(app, "headless", nullptr, false, &prompt).home;
            if (!home) page.finish_tab_input(app, prompt);
        });
    };
    draw();
    session.queue().drain();   // complete the catalog reads before selecting a tab
    draw();
    float rect[4] = {};
    REQUIRE(page.item_rect("tab:meter", rect));
    ui.click(rect[0] + rect[2] * 0.5f, rect[1] + rect[3] * 0.5f, draw);
    prompt.frame(app);
    REQUIRE(prompt.is_open());
    REQUIRE(prompt.answer("dont-save"));
    prompt.frame(app);

    const auto queued = session.queue().peek();
    REQUIRE(queued);
    CHECK(queued->invocation.name == "instrument.open");
    CHECK(queued->invocation.args.at("id") == "meter");
    std::string error;
    CHECK_FALSE(page.request_answered(&error));

    REQUIRE(page.item_rect("page:home", rect));
    ui.click(rect[0] + rect[2] * 0.5f, rect[1] + rect[3] * 0.5f, draw);
    REQUIRE(home);
    page.leave();
    app.frame();   // release the tab open only after Home
    REQUIRE(page.request_answered(&error));
    CHECK(error.empty());
    CHECK_FALSE(page.take_open(app));

    page.enter(app);   // reopen the project from Home
    draw();
    CHECK(page.instrument_id() == "meter_copy");
    CHECK(page.item_rect("selected-tab:meter_copy", rect));
    CHECK_FALSE(page.item_rect("selected-tab:meter", rect));
    CHECK(prompt.instruments.tabs.marks("meter_copy") == "unsaved");
}

TEST_CASE("blueprint page: overflow popups keep their keys and leave room for typed commands") {
    namespace fs = std::filesystem;
    const fs::path ws = fs::path(CALIPER_BLUEPRINT_TEST_TMP) / "blueprint-page-command-overflow";
    std::error_code ec;
    fs::remove_all(ws, ec);
    write_instrument(ws, "demo", "Demo");

    HeadlessPageUi ui;
    ChatPane chat;
    chat.start({}, {});
    PageSession fixture(ws);
    auto& app = fixture.app;
    auto& page = fixture.page;
    page.set_chat(&chat);
    page.set_new_instrument([] {});
    page.set_open_in_browser([](const std::string&) { return std::string(); });
    page.set_run_again([] {});
    fixture.open("demo");
    page.set_build_mode(true);

    bool popup = false;
    const auto draw = [&] {
        ui.frame([&] {
            page.draw(app, "headless", nullptr, false, nullptr, popup);
            popup = ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
        });
    };
    const auto resize = [&](float width, int step) {
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(width, 600.0f);
        io.DisplayFramebufferScale = ImVec2(1.0f, 1.0f);
        sternbild::DesktopZoom zoom;
        zoom.half_steps = step;
        zoom.apply(io);
        draw();
    };
    auto click = [&](const char* name) {
        float rect[4] = {};
        REQUIRE(page.item_rect(name, rect));
        ui.click(rect[0] + rect[2] * 0.5f, rect[1] + rect[3] * 0.5f, draw);
    };
    const auto open_actions = [&] {
        click("page:actions");
        const auto& popups = ImGui::GetCurrentContext()->OpenPopupStack;
        REQUIRE(popups.Size == 1);
        const ImGuiWindow* actions = popups.back().Window;
        REQUIRE(actions != nullptr);
        // ImGui submits items while the popup is hidden for measurement.
        // Read their rectangles after ImGui places and shows the popup.
        while (actions->Hidden) {
            draw();
            REQUIRE(popups.Size == 1);
            REQUIRE(popups.back().Window == actions);
        }
        REQUIRE(actions->Active);
    };

    // Use the real zoom transforms on the documented test window and a
    // narrower window. A typed field must fit between the visible controls.
    for (int step = sternbild::DesktopZoom::minimum; step <= sternbild::DesktopZoom::maximum; ++step) {
        resize(960.0f, step);
        ui.key(ImGuiKey_F, draw, true);
        for (float width : {960.0f, 480.0f}) {
            resize(width, step);
            CAPTURE(width);
            CAPTURE(step);
            float home[4] = {}, field[4] = {}, actions[4] = {};
            REQUIRE(page.item_rect("page:home", home));
            REQUIRE(page.item_rect("page:command-input", field));
            CHECK(home[0] + home[2] <= field[0]);
            CHECK(field[2] >= ImGui::CalcTextSize("Panel").x + 2.0f * ImGui::GetStyle().FramePadding.x);
            if (page.item_rect("page:actions", actions)) {
                CHECK(field[0] + field[2] <= actions[0]);
                CHECK(actions[0] + actions[2] <= ImGui::GetIO().DisplaySize.x);
                BlueprintRect build;
                if (page.builder()->item_rect("bar:build", &build)) {
                    CHECK(field[0] + field[2] <= build.x);
                    CHECK(build.right() <= actions[0]);
                }
                BlueprintRect more;
                if (page.builder()->item_rect("bar:more", &more)) CHECK(more.right() <= actions[0]);
            } else {
                REQUIRE(page.item_rect("page:run-again", actions));
                CHECK(field[0] + field[2] <= actions[0]);
            }
        }
        ui.key(ImGuiKey_Escape, draw);
    }

    resize(480.0f, sternbild::DesktopZoom::maximum);
    float field[4] = {};
    BlueprintRect more;
    REQUIRE(page.builder()->item_rect("bar:more", &more));
    ui.click(more.x + more.w * 0.5f, more.y + more.h * 0.5f, draw);
    REQUIRE(popup);
    ui.key(ImGuiKey_K, draw, true);
    CHECK_FALSE(page.item_rect("page:command-input", field));
    REQUIRE(popup);
    ui.key(ImGuiKey_Escape, draw);
    CHECK_FALSE(popup);

    open_actions();
    REQUIRE(popup);
    ui.key(ImGuiKey_K, draw, true);
    CHECK_FALSE(page.item_rect("page:command-input", field));
    REQUIRE(popup);
    click("page:command");
    CHECK_FALSE(popup);
    draw();   // Submit the field opened on the popup button's release.
    REQUIRE(page.item_rect("page:command-input", field));
    click("page:command-input");
    ImGui::GetIO().AddInputCharactersUTF8("Meter");
    draw();

    open_actions();
    REQUIRE(popup);
    BlueprintRect build;
    REQUIRE(page.builder()->item_rect("bar:build", &build));
    ui.key(ImGuiKey_Escape, draw);
    CHECK_FALSE(popup);
    REQUIRE(page.item_rect("page:command-input", field));
    click("page:command-input");
    const auto* input = ImGui::GetInputTextState(ImGui::GetActiveID());
    REQUIRE(input != nullptr);
    REQUIRE(input->TextA.Data);
    CHECK(std::string(input->TextA.Data) == "Meter");

    open_actions();
    click("page:chat");
    CHECK(chat.open());
    CHECK_FALSE(popup);
}
