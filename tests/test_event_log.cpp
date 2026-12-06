// The start screen's Event Log (src/host/pages/landing_screen.h): the newest
// event at the status bar's left, and the window that a click on it opens,
// headless with no GPU.
#include <doctest/doctest.h>

#include "headless_landing_ui.h"
#include "pages/landing_screen.h"

TEST_CASE("landing screen: the status bar shows the newest event, and a click on it opens and closes the Event Log") {
    HeadlessLandingUi ui;
    LandingScreen landing;
    LandingScreen::Context ctx;
    ctx.renderer_name = "metal";
    auto draw = [&] { landing.draw(ctx); };
    float r[4] = {};
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    CHECK_FALSE(landing.item_rect("status:event", r));   // nothing to show yet
    landing.log("scanned", "instruments", "2 found");
    landing.log("launch failed", "Probe", "the library did not load");
    for (int i = 0; i < 2; ++i) ui.frame(draw);
    REQUIRE(landing.item_rect("status:event", r));
    CHECK_FALSE(landing.item_rect("event-log", r));
    REQUIRE(landing.item_rect("status:event", r));
    ui.click_center(r, draw);
    ui.frame(draw);
    REQUIRE(landing.item_rect("event-log", r));
    REQUIRE(landing.item_rect("status:event", r));
    ui.click_center(r, draw);
    ui.frame(draw);
    CHECK_FALSE(landing.item_rect("event-log", r));
}

TEST_CASE("landing screen: the status bar skips the person's own navigation, which the Event Log keeps") {
    HeadlessLandingUi ui;
    LandingScreen landing;
    LandingScreen::Context ctx;
    ctx.renderer_name = "metal";
    auto draw = [&] { landing.draw(ctx); };
    float r[4] = {};
    // Only navigation: the left of the bar stays empty.
    landing.log_navigation("open", "Attention Map", "blueprint");
    landing.log_navigation("home", "Attention Map");
    for (int i = 0; i < 2; ++i) ui.frame(draw);
    CHECK(landing.status_event().empty());
    CHECK_FALSE(landing.item_rect("status:event", r));
    CHECK(landing.log_size() == 2);
    // An event before them shows, and the navigation after it does not hide it.
    landing.log("saved", "run-42");
    landing.log_navigation("open", "Run 42", "blueprint");
    landing.log_navigation("home", "Run 42");
    for (int i = 0; i < 2; ++i) ui.frame(draw);
    CHECK(landing.status_event() == "saved  run-42");
    REQUIRE(landing.item_rect("status:event", r));
    CHECK(landing.log_size() == 5);
}
