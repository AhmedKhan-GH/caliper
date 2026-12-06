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
