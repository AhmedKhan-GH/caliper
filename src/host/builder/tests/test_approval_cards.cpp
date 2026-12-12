// The approval cards without a window: their logic over a real builder
// Session with review on, as the app's frame loop drives it (the queue
// drained, then the cards synced), on a hand-moved clock for the queue's time
// limits; and the strip's layout as plain rectangles at two window sizes with
// one, three and eight cards, at two text scales.
#include "builder/approval_cards.h"

#include "blueprint_runtime/blueprint_runtime.h"
#include "blueprint_test_workspace.h"
#include "runs_panel_fake_runner.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/commands/queue.h>
#include <caliper_builder/commands/registry.h>
#include <caliper_builder/programs/pieces.h>

#include <doctest/doctest.h>
#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace caliper_host;
using namespace blueprint_test;
using caliper_builder::CommandInvocation;
using caliper_builder::CommandOrigin;
using caliper_builder::CommandResult;
using nlohmann::json;
using namespace std::chrono_literals;

namespace {

bool ready(std::future<CommandResult>& f) { return f.wait_for(0s) == std::future_status::ready; }

// A workspace with one table and an open blueprint of one series panel, a
// session whose queue runs on a hand-moved clock, and the cards over it.
struct Rig {
    std::string root, ws;
    std::chrono::steady_clock::time_point clock{};
    std::unique_ptr<caliper_builder::Session> s;
    std::vector<std::array<std::string, 3>> activity;
    std::ostringstream err;
    std::unique_ptr<ApprovalCards> cards;
    double now = 0.0;

    explicit Rig(const std::string& name) {
        root = fresh_dir("cards-" + name);
        ws = root + "/ws";
        write_parquet(root + "/data/m.parquet",
                      "SELECT range AS step, 0.1 + 2.0 * exp(-range / 50.0) AS loss, "
                      "0.1 + 0.8 * (1 - exp(-range / 40.0)) AS accuracy FROM range(100)");
        caliper_builder::SessionOptions o;
        o.registry.check_results = true;
        o.queue.now = [this] { return clock; };
        auto opened = caliper_builder::Session::open(ws, o);
        REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
        s = std::move(opened.session);
        ok(*s, "data.import", {{"paths", {root + "/data/m.parquet"}}, {"run", true}});
        ok(*s, "blueprint.new", {{"title", "Board"}});
        ok(*s, "source.add", {{"id", "m"}, {"catalog", "table:m"}});
        ok(*s, "panel.create",
           {{"id", "curves"}, {"primitive", "series"}, {"title", "Loss and accuracy"},
            {"bind", {{"x", "m.step"}, {"y", {"m.loss", "m.accuracy"}}}}, {"options", {{"y_log", true}}}});
        ApprovalCards::Hooks h;
        h.log = [this](const std::string& e, const std::string& o, const std::string& d) {
            activity.push_back({e, o, d});
        };
        h.err = &err;
        cards = std::make_unique<ApprovalCards>(h);
    }
    ~Rig() {
        cards.reset();
        s->close();
    }

    // A call as Caliper API submits one from mcp or agent: held for the
    // person's decision for up to 120 seconds.
    std::future<CommandResult> submit(const std::string& name, json args, CommandOrigin origin = CommandOrigin::mcp,
                                      std::string preview = {}) {
        CommandInvocation inv;
        inv.name = name;
        inv.args = std::move(args);
        inv.origin = origin;
        inv.preview = std::move(preview);
        caliper_builder::SubmitOptions so;
        so.approval_timeout = 120s;
        return s->queue().submit(std::move(inv), so);
    }
    // One frame of the app: the queue drained, then the cards synced.
    void frame(double dt = 0.2, bool busy = false) {
        now += dt;
        if (!busy) s->queue().drain();
        cards->sync(s.get(), busy, now);
    }
    json open_json() { return caliper_builder::blueprint::to_json(s->open_blueprint()->blueprint); }
    json y_log() {
        const std::optional<caliper_builder::OpenBlueprint> open = s->open_blueprint();
        REQUIRE(open);
        const auto* p = open->blueprint.find_panel("curves");
        REQUIRE(p);
        return caliper_builder::blueprint::to_json(*p)["options"]["y_log"];
    }
    const ApprovalCard& only() {
        REQUIRE(cards->cards().size() == 1);
        return cards->cards().front();
    }
};

json y_log_patch(bool on) { return {{"id", "curves"}, {"patch", {{"options", {{"y_log", on}}}}}}; }

const WidgetDiffLine* line_for(const ApprovalCard& c, const std::string& key) {
    for (const WidgetDiffLine& l : c.diff)
        if (l.key == key) return &l;
    return nullptr;
}

}  // namespace

TEST_CASE("approval cards: an mcp blueprint edit waits as a card with its diff, and Approve applies it") {
    Rig r("approve");
    auto f = r.submit("panel.patch", y_log_patch(false));
    r.frame();
    const ApprovalCard& c = r.only();
    CHECK(c.state == ApprovalState::waiting);
    CHECK(c.who == "Caliper MCP");
    CHECK(c.origin == "mcp");
    CHECK(c.what == "panel.patch \xC2\xB7 Loss and accuracy");
    CHECK(c.review);
    CHECK(c.loss.empty());
    const WidgetDiffLine* l = line_for(c, "y_log");
    REQUIRE(l);
    CHECK(l->before == "true");
    CHECK(l->after == "false");
    INFO(c.full_diff);
    CHECK(c.full_diff.find("y_log = true") != std::string::npos);
    CHECK(c.full_diff.find("y_log = false") != std::string::npos);
    CHECK(c.panels == std::vector<std::string>{"curves"});
    REQUIRE(c.time_left);
    CHECK(*c.time_left == 120s);
    CHECK(r.cards->card_for_panel("curves") == &c);
    CHECK(r.cards->waiting() == 1);
    REQUIRE(r.activity.size() == 1);
    CHECK(r.activity[0] == std::array<std::string, 3>{"mcp approval", "panel.patch \xC2\xB7 Loss and accuracy", "waiting"});
    CHECK(r.err.str().find("[approval] ap-1 panel.patch (mcp) waiting") != std::string::npos);
    CHECK_FALSE(ready(f));

    // The time left follows the queue's clock.
    r.clock += 30s;
    r.frame();
    CHECK(*r.only().time_left == 90s);
    CHECK(r.activity.size() == 1);

    // Approve goes through the queue; the decision runs at the next drain.
    CHECK(r.cards->approve(c.id));
    CHECK(r.only().state == ApprovalState::deciding);
    CHECK_FALSE(r.cards->approve(c.id));
    CHECK_FALSE(r.cards->deny(c.id));
    CHECK(r.y_log() == true);
    r.frame();
    REQUIRE(ready(f));
    const CommandResult res = f.get();
    CHECK_MESSAGE(res.ok, res.error.code);
    CHECK(r.y_log() == false);
    CHECK(r.only().state == ApprovalState::approved);
    CHECK(r.cards->waiting() == 0);
    CHECK(r.cards->card_for_panel("curves") == nullptr);
    REQUIRE(r.activity.size() == 2);
    CHECK(r.activity[1] == std::array<std::string, 3>{"mcp approval", "panel.patch \xC2\xB7 Loss and accuracy", "approved"});
    // The decided card stays a moment with its outcome, then goes.
    r.frame(1.0);
    CHECK(r.cards->cards().size() == 1);
    r.frame(1.1);
    CHECK(r.cards->cards().empty());
}

TEST_CASE("approval cards: a governed agent's card offers its rules; Always allow saves one and approves") {
    Rig r("rules");
    // An mcp client's edit: the card offers the three answers.
    auto f = r.submit("panel.patch", y_log_patch(false));
    r.frame();
    CHECK(r.only().rules);
    CHECK(std::string(approval_approve_label(true)) == "Allow once");
    CHECK(approval_always_label("panel.patch") == "Always allow panel.patch");
    CHECK(r.cards->allow_always(r.only().id, true));
    r.frame();
    REQUIRE(ready(f));
    CHECK(f.get().ok);
    CHECK(r.s->saved_agent_rules() == std::vector<caliper_builder::AgentRule>{{"mcp", "panel.patch"}});
    // The next one runs without a card.
    auto g = r.submit("panel.patch", y_log_patch(true));
    r.frame(1.5);
    REQUIRE(ready(g));
    CHECK(g.get().ok);
    // The widget agent's card (an edit into nothing but the open blueprint, client
    // widget) offers none, and its rule answer is refused.
    CommandInvocation w;
    w.name = "panel.patch";
    w.args = y_log_patch(false);
    w.origin = CommandOrigin::agent;
    w.client = "widget";
    caliper_builder::SubmitOptions so;
    so.approval_timeout = 120s;
    auto h = r.s->queue().submit(std::move(w), so);
    r.frame(1.5);
    REQUIRE(r.cards->waiting() == 1);
    const ApprovalCard* wc = nullptr;
    for (const ApprovalCard& c : r.cards->cards())
        if (c.state == ApprovalState::waiting) wc = &c;
    REQUIRE(wc);
    CHECK_FALSE(wc->rules);
    CHECK_FALSE(r.cards->allow_always(wc->id, false));
    CHECK(r.cards->deny(wc->id));
    r.frame();
    CHECK(h.get().error.code == "command.denied");
    // The layout gives the rule answers a row of their own above the buttons.
    ApprovalLayoutInput in;
    in.width = 1440;
    in.window_h = 900;
    ApprovalCardShape shape;
    shape.who = "Caliper MCP";
    shape.rules = true;
    shape.what_command = "panel.patch";
    in.cards = {shape};
    const WidgetMeasure measure = [](const std::string& t, WidgetFont) { return 7.0f * (float)t.size(); };
    const ApprovalStripLayout lay = layout_approval_strip(in, ApprovalLayoutMetrics{}, measure);
    REQUIRE(lay.cards.size() == 1);
    const ApprovalCardLayout& cl = lay.cards[0];
    CHECK_FALSE(cl.session.empty());
    CHECK_FALSE(cl.always.empty());
    CHECK(cl.session.bottom() <= cl.approve.y);
    CHECK(cl.always.x >= cl.session.right());
    CHECK(cl.always.right() <= cl.card.right());
}

TEST_CASE("approval cards: Deny answers command.denied and leaves the blueprint") {
    Rig r("deny");
    auto f = r.submit("panel.patch", y_log_patch(false));
    r.frame();
    CHECK(r.cards->deny(r.only().id));
    r.frame();
    REQUIRE(ready(f));
    CHECK(f.get().error.code == "command.denied");
    CHECK(r.y_log() == true);
    CHECK(r.only().state == ApprovalState::denied);
    CHECK(r.activity.back()[2] == "denied");
    CHECK(std::string(approval_state_tag(r.only().state)) == "DENIED");
}

TEST_CASE("approval cards: a request that times out leaves the strip") {
    Rig r("timeout");
    auto f = r.submit("panel.patch", y_log_patch(false));
    r.frame();
    REQUIRE(r.cards->waiting() == 1);
    r.clock += 119s;
    r.frame();
    CHECK(r.cards->waiting() == 1);
    CHECK(*r.only().time_left == 1s);
    r.clock += 2s;
    r.frame();   // the drain withdraws it, then the card settles
    REQUIRE(ready(f));
    CHECK(f.get().error.code == "command.approval_timeout");
    CHECK(r.cards->waiting() == 0);
    CHECK(r.only().state == ApprovalState::timed_out);
    CHECK(r.activity.back()[2] == "timed out");
    r.frame(2.1);
    CHECK(r.cards->cards().empty());
    CHECK(r.y_log() == true);
}

TEST_CASE("approval cards: an edit that conflicts after the blueprint changed underneath answers history.conflict") {
    Rig r("conflict");
    auto f = r.submit("panel.patch", y_log_patch(false));
    r.frame();
    const std::string id = r.only().id;
    // The person makes the same change first, so the shown change no longer
    // applies as it was shown.
    ok(*r.s, "panel.patch", y_log_patch(false));
    CHECK(r.cards->approve(id));
    r.frame();
    REQUIRE(ready(f));
    CHECK(f.get().error.code == "history.conflict");
    CHECK(r.only().state == ApprovalState::conflict);
    CHECK(r.only().error == "history.conflict");
    CHECK(r.activity.back()[2] == "history.conflict");
    CHECK(std::string(approval_state_tag(ApprovalState::conflict)) == "CONFLICT");
    r.frame(2.1);
    CHECK(r.cards->cards().empty());
}

TEST_CASE("approval cards: a destructive command's card says what is lost, and an api call has no time limit") {
    Rig r("destructive");
    ok(*r.s, "instrument.save");
    auto f = r.submit("instrument.save", {{"overwrite", true}});
    // loader.delete from the api origin answers at once and stays pending.
    CommandInvocation del;
    del.name = "loader.delete";
    del.args = {{"id", "m"}};
    del.origin = CommandOrigin::api;
    caliper_builder::SubmitOptions now;
    now.wait_for_approval = false;
    auto g = r.s->queue().submit(del, now);
    r.frame();
    REQUIRE(ready(g));
    CHECK(g.get().error.code == "command.needs_approval");
    REQUIRE(r.cards->cards().size() == 2);
    const ApprovalCard& save = r.cards->cards()[0];
    const ApprovalCard& gone = r.cards->cards()[1];
    CHECK(save.what == "instrument.save \xC2\xB7 board");
    // An overwrite is approved by its content: the card shows the diff of the
    // file it would write (empty here, the same content), not a loss line.
    CHECK(save.review);
    CHECK(save.loss.empty());
    CHECK(save.diff.empty());
    CHECK(save.time_left);
    CHECK(gone.who == "Caliper API");
    CHECK(gone.what == "loader.delete \xC2\xB7 m");
    CHECK(gone.loss == "Loader m and its tables deleted");
    CHECK_FALSE(gone.time_left);
    CHECK(r.cards->waiting() == 2);
    CHECK(r.cards->approve(save.id));
    CHECK(r.cards->deny(gone.id));
    r.frame();
    REQUIRE(ready(f));
    CHECK(f.get().ok);
    CHECK(r.cards->waiting() == 0);
    CHECK(r.s->queue().approval_outcome(r.cards->cards()[1].id)->error.code == "command.denied");
    CHECK(r.activity.size() == 4);
}

TEST_CASE("approval cards: an approval made void by a change of what the card showed is reissued, not failed") {
    Rig r("reissued");
    ok(*r.s, "instrument.save");
    // An outside agent overwrites the saved instrument: held, with the content.
    auto f = r.submit("instrument.save", {{"overwrite", true}});
    r.frame();
    const std::string first = r.only().id;
    // The open blueprint changes while the card waits; the person approves the card.
    ok(*r.s, "panel.patch", {{"id", "curves"}, {"patch", {{"title", "Changed"}}}});
    CHECK(r.cards->approve(first));
    r.frame();
    // The old card is gone without an outcome; a new card waits for the new
    // content, and the call still waits.
    REQUIRE(r.cards->cards().size() == 1);
    const ApprovalCard& second = r.only();
    CHECK(second.id != first);
    CHECK(second.state == ApprovalState::waiting);
    CHECK(second.name == "instrument.save");
    CHECK(r.cards->waiting() == 1);
    CHECK_FALSE(ready(f));
    CHECK(r.err.str().find("[approval] " + first + " instrument.save (mcp) reissued as " + second.id) != std::string::npos);
    CHECK(r.err.str().find("failed") == std::string::npos);
    CHECK(r.err.str().find("history.conflict") == std::string::npos);
    // Approving the new card completes the call.
    const std::string second_id = second.id;
    CHECK(r.cards->approve(second_id));
    r.frame();
    REQUIRE(ready(f));
    CHECK(f.get().ok);
    CHECK(r.cards->waiting() == 0);
}

TEST_CASE("approval cards: a new panel's card lists its keys, and the origins read as nouns") {
    Rig r("create");
    auto f = r.submit("panel.create", {{"id", "rows"}, {"primitive", "table"}, {"title", "Rows"},
                                       {"bind", {{"rows", "m"}}}});
    r.frame();
    const ApprovalCard& c = r.only();
    CHECK(c.what == "panel.create \xC2\xB7 Rows");
    const WidgetDiffLine* p = line_for(c, "primitive");
    REQUIRE(p);
    CHECK(p->kind == WidgetDiffLine::Kind::added);
    CHECK(p->after == "\"table\"");
    CHECK(line_for(c, "bind.rows"));
    CHECK(line_for(c, "panel rows") == nullptr);
    CHECK(c.panels.empty());   // no panel of the open blueprint changes
    r.cards->approve(c.id);
    r.frame();
    REQUIRE(ready(f));
    CHECK(f.get().ok);
    CHECK(r.open_json().dump().find("\"rows\"") != std::string::npos);

    CommandInvocation inv;
    inv.origin = CommandOrigin::agent;
    CHECK(approval_who(inv) == "Side chat");
    inv.preview = "widget-1";
    CHECK(approval_who(inv) == "Caliper AI");
    inv.origin = CommandOrigin::api;
    CHECK(approval_who(inv) == "Caliper API");
    // The app's own UI, and its browser page (client browser) by the product's name.
    CommandInvocation person;
    person.origin = CommandOrigin::ui;
    CHECK(approval_who(person) == "App");
    person.client = "browser";
    CHECK(approval_who(person) == "Caliper Web");
    inv.name = "history.undo";
    inv.args = {{"steps", 2}};
    CHECK(approval_what(inv, nullptr) == "history.undo \xC2\xB7 2 steps");
    CHECK(approval_loss(inv) == "2 steps undone");
    inv.name = "loader.run";
    inv.args = {{"id", "rows"}};
    CHECK(approval_loss(inv) == "Tables of loader rows replaced");
}

TEST_CASE("approval cards: nothing is read while a long command holds the registry") {
    Rig r("busy");
    auto f = r.submit("panel.patch", y_log_patch(false));
    r.s->queue().drain();
    r.frame(0.2, true);
    CHECK(r.cards->cards().empty());
    r.frame(0.2, false);
    CHECK(r.cards->waiting() == 1);
    // The time left still moves while busy, and a decision still queues.
    r.clock += 10s;
    r.frame(0.2, true);
    CHECK(*r.only().time_left == 110s);
    CHECK(r.cards->approve(r.only().id));
    r.frame(0.2, true);
    CHECK(r.only().state == ApprovalState::deciding);
    r.frame(0.2, false);
    CHECK(r.only().state == ApprovalState::approved);
    REQUIRE(ready(f));
    // Without a session the cards go, silently.
    const size_t lines = r.activity.size();
    r.cards->sync(nullptr, false, r.now + 1.0);
    CHECK(r.cards->cards().empty());
    CHECK(r.activity.size() == lines);
}

TEST_CASE("approval cards: the test decisions file decides the oldest matching card") {
    Rig r("decisions");
    const std::string path = r.root + "/decisions.txt";
    { std::ofstream(path) << "approve panel.patch mcp\nbogus line\n"; }
    r.cards->set_decisions(path);
    auto a = r.submit("panel.patch", y_log_patch(false));
    r.frame();   // the card appears, the decision applies
    CHECK(r.only().state == ApprovalState::deciding);
    r.frame();
    REQUIRE(ready(a));
    CHECK(a.get().ok);
    CHECK(r.err.str().find("decision line ignored: bogus line") != std::string::npos);
    // A decision for another origin waits for a card of that origin.
    auto b = r.submit("panel.patch", y_log_patch(true));
    { std::ofstream(path, std::ios::app) << "deny panel.patch agent\ndeny panel.patch\n"; }
    r.frame();
    r.frame();
    r.frame();
    REQUIRE(ready(b));
    CHECK(b.get().error.code == "command.denied");
}

TEST_CASE("approval cards: the compact lines of a unified diff pair a removed and an added key") {
    const std::string diff = "--- a/x.blueprint.toml\n+++ b/x.blueprint.toml\n@@ -3,2 +3,3 @@\n [panels.options]\n"
                             "-y_log = true\n+y_log = false\n+x_label = \"Step\"\n-title = \"Old\"\n";
    const std::vector<WidgetDiffLine> lines = approval_diff_from_unified(diff);
    REQUIRE(lines.size() == 3);
    CHECK(lines[0].kind == WidgetDiffLine::Kind::changed);
    CHECK(lines[0].key == "y_log");
    CHECK(lines[0].before == "true");
    CHECK(lines[0].after == "false");
    CHECK(lines[1].kind == WidgetDiffLine::Kind::added);
    CHECK(lines[1].key == "x_label");
    CHECK(lines[2].kind == WidgetDiffLine::Kind::removed);
    CHECK(lines[2].before == "\"Old\"");
}

// ---- the layout ---------------------------------------------------------------------------

namespace {

// Fixed advances: 7 px a character in the UI face and in mono, 8 in tags.
WidgetMeasure measure(float scale = 1.0f) {
    return [scale](const std::string& s, WidgetFont f) {
        size_t n = 0;
        for (unsigned char c : s) n += (c & 0xC0) != 0x80;
        return (float)n * (f == WidgetFont::tag ? 8.0f : 7.0f) * scale;
    };
}

ApprovalCardShape review_shape(int lines = 3, bool warnings = true) {
    ApprovalCardShape s;
    s.who = "Caliper MCP";
    s.review = true;
    s.diff_lines = lines;
    s.warnings = warnings;
    return s;
}

ApprovalCardShape loss_shape() {
    ApprovalCardShape s;
    s.who = "Caliper API";
    return s;
}

ApprovalLayoutInput input(float w, float h, int n) {
    ApprovalLayoutInput in;
    in.width = w;
    in.window_h = h;
    in.waiting = n;
    for (int i = 0; i < n; ++i) in.cards.push_back(i % 3 == 2 ? loss_shape() : review_shape());
    return in;
}

void check_strip(const ApprovalStripLayout& L, const ApprovalLayoutInput& in, const ApprovalLayoutMetrics& m) {
    const WidgetRect strip{0, 0, in.width, L.height};
    CHECK(L.height > 0.0f);
    CHECK(L.height <= std::floor(in.window_h * m.max_share));
    CHECK(L.cards.size() + (size_t)L.hidden == in.cards.size());
    CHECK(!L.cards.empty());
    CHECK((L.hidden == 0) == L.more.empty());
    if (!L.more.empty()) {
        CHECK(strip.contains(L.more));
        CHECK(L.more.x >= L.cards.back().card.right());
    }
    if (!L.label.empty()) {
        CHECK(strip.contains(L.label));
        CHECK(L.label.right() <= L.cards.front().card.x);
    }
    // The count stands under the label, when several wait.
    if (!L.label.empty()) {
        CHECK((in.waiting > 1) == !L.count.empty());
    } else {
        CHECK(L.count.empty());
    }
    for (size_t i = 0; i < L.cards.size(); ++i) {
        const ApprovalCardLayout& c = L.cards[i];
        INFO("card " << i << " at " << c.card.x << "," << c.card.y << " " << c.card.w << "x" << c.card.h);
        CHECK(strip.contains(c.card));
        CHECK(c.card.w <= m.max_card);
        if (i + 1 < L.cards.size()) {
            CHECK_FALSE(c.card.overlaps(L.cards[i + 1].card));
            CHECK(L.cards[i + 1].card.x > c.card.x);
        }
        std::vector<WidgetRect> parts = {c.who, c.what, c.time, c.body, c.warnings, c.approve, c.deny, c.diff};
        for (const WidgetRect& p : parts) {
            if (p.empty()) continue;
            INFO("part at " << p.x << "," << p.y << " " << p.w << "x" << p.h);
            CHECK(c.card.contains(p));
        }
        std::vector<WidgetRect> row = {c.who, c.what, c.time};
        std::vector<WidgetRect> buttons = {c.approve, c.deny, c.diff};
        for (auto* group : {&row, &buttons})
            for (size_t a = 0; a < group->size(); ++a)
                for (size_t b = a + 1; b < group->size(); ++b) CHECK_FALSE((*group)[a].overlaps((*group)[b]));
        CHECK(c.body.y >= c.what.bottom());
        if (!c.warnings.empty()) CHECK(c.warnings.y >= c.body.bottom());
        if (!c.approve.empty()) CHECK(c.approve.y >= c.body.bottom());
    }
}

}  // namespace

TEST_CASE("approval cards: the strip's layout at two window sizes with one, three and eight cards") {
    const ApprovalLayoutMetrics m = ApprovalLayoutMetrics::for_text_scale(1.0f);
    struct Case {
        float w, h;
        int n, shown;
        float card_w;
    };
    // The label takes 72 px and its margins; a card is at least 340 px wide
    // and at most 620.
    const Case cases[] = {
        {2560, 1440, 1, 1, 620}, {2560, 1440, 3, 3, 620}, {2560, 1440, 8, 7, 0},
        {1440, 900, 1, 1, 620},  {1440, 900, 3, 3, 441},  {1440, 900, 8, 3, 0},
    };
    for (const Case& k : cases) {
        INFO(k.w << "x" << k.h << " with " << k.n);
        const ApprovalLayoutInput in = input(k.w, k.h, k.n);
        const ApprovalStripLayout L = layout_approval_strip(in, m, measure());
        check_strip(L, in, m);
        CHECK((int)L.cards.size() == k.shown);
        CHECK(L.hidden == k.n - k.shown);
        if (k.card_w > 0) CHECK(L.cards[0].card.w == doctest::Approx(k.card_w));
        CHECK(L.cards[0].card.w >= m.min_card);
        // A review of three changed keys with warnings: the header, three
        // lines, the warnings and the buttons.
        CHECK(L.height == 2 * m.pad + m.gap + m.line + 3 * m.line + m.line + m.gap + m.button + m.gap);
        CHECK(L.cards[0].diff_shown == 3);
        CHECK_FALSE(L.cards[0].diff_folded);
        CHECK(!L.cards[0].warnings.empty());
        CHECK(!L.cards[0].time.empty());
        CHECK(!L.cards[0].diff.empty());
        CHECK(!L.label.empty());
        if (k.n >= 3) {
            // The third card is a destructive one: one line, no Diff button.
            CHECK(L.cards[2].diff.empty());
            CHECK(L.cards[2].body.h == m.line);
        }
    }
}

TEST_CASE("approval cards: what collapses as the window shrinks, and the minimums grow with the text scale") {
    const ApprovalLayoutMetrics m = ApprovalLayoutMetrics::for_text_scale(1.0f);
    // A short window: the strip keeps to its share; the compact lines past
    // the first fold into "+N", then the warnings row goes.
    {
        ApprovalLayoutInput in = input(1440, 300, 1);
        in.cards[0] = review_shape(6, true);
        const ApprovalStripLayout L = layout_approval_strip(in, m, measure());
        check_strip(L, in, m);
        CHECK(L.cards[0].diff_shown == 1);
        CHECK(L.cards[0].diff_folded);
        CHECK(L.cards[0].warnings.empty());
    }
    // More lines than the most: four rows, three lines and "+3".
    {
        ApprovalLayoutInput in = input(1440, 900, 1);
        in.cards[0] = review_shape(6, false);
        const ApprovalStripLayout L = layout_approval_strip(in, m, measure());
        CHECK(L.cards[0].diff_shown == 3);
        CHECK(L.cards[0].diff_folded);
        CHECK(L.cards[0].body.h == 4 * m.line);
    }
    // A narrow window: the label goes, one card shows and the rest fold.
    {
        const ApprovalLayoutInput in = input(300, 900, 3);
        const ApprovalStripLayout L = layout_approval_strip(in, m, measure());
        check_strip(L, in, m);
        CHECK(L.label.empty());
        CHECK(L.cards.size() == 1);
        CHECK(L.hidden == 2);
    }
    // At text scale 2 every minimum doubles: at 1440 one card fits beside the label.
    {
        const ApprovalLayoutMetrics m2 = ApprovalLayoutMetrics::for_text_scale(2.0f);
        CHECK(m2.min_card == 2 * m.min_card);
        CHECK(m2.line == 2 * m.line);
        const ApprovalLayoutInput in = input(1440, 900, 3);
        const ApprovalStripLayout L = layout_approval_strip(in, m2, measure(2.0f));
        check_strip(L, in, m2);
        CHECK(L.cards.size() == 1);
        CHECK(L.hidden == 2);
        CHECK(L.cards[0].card.w >= m2.min_card);
        CHECK(L.height == doctest::Approx(2 * layout_approval_strip(input(1440, 900, 3), m, measure()).height));
    }
    // A decided card: its outcome on one line and no buttons.
    {
        ApprovalLayoutInput in = input(1440, 900, 1);
        in.cards[0].decided = true;
        in.waiting = 0;
        const ApprovalStripLayout L = layout_approval_strip(in, m, measure());
        check_strip(L, in, m);
        CHECK(L.cards[0].approve.empty());
        CHECK(L.cards[0].deny.empty());
        CHECK(L.cards[0].diff.empty());
        CHECK(L.cards[0].body.h == m.line);
    }
    // No card, no strip.
    ApprovalLayoutInput none;
    none.width = 1440;
    none.window_h = 900;
    CHECK(layout_approval_strip(none, m, measure()).height == 0.0f);
}

TEST_CASE("approval cards: a short strip fits a warning beside interpreter details") {
    const ApprovalLayoutMetrics m = ApprovalLayoutMetrics::for_text_scale(1.0f);
    ApprovalLayoutInput in = input(900.0f, 320.0f, 2);
    in.cards[0] = review_shape(1, true);
    in.cards[0].warning_texts = {"Use a theme color token."};
    in.cards[1] = loss_shape();
    in.cards[1].body_lines = 3;
    in.cards[1].details = true;

    const ApprovalStripLayout lay = layout_approval_strip(in, m, measure());
    check_strip(lay, in, m);
    REQUIRE(lay.cards.size() == 2);
    const ApprovalCardLayout& review = lay.cards[0];
    CHECK(review.diff_shown == 1);
    CHECK(review.warnings.y == review.body.bottom());
    CHECK(review.warnings.h == m.line);
    CHECK(review.warnings.bottom() <= review.approve.y);
    CHECK_FALSE(review.diff.empty());
    const ApprovalCardLayout& run = lay.cards[1];
    CHECK(run.body.h >= 2.0f * m.line);
    CHECK_FALSE(run.diff.empty());
    CHECK(approval_detail_label(in.cards[0].review, in.cards[0].details) == std::string("Diff"));
    CHECK(approval_detail_label(in.cards[1].review, in.cards[1].details) == std::string("Details"));
}

TEST_CASE("approval cards: the strip's height changes while open only after the strips' delays") {
    ApprovalStripHeight h;
    CHECK(h.update(0.0, false, 100) == 0);
    CHECK(h.update(1.0, true, 100) == 100);   // opening takes it at once
    CHECK(h.update(1.1, true, 160) == 100);   // taller: after the open delay
    CHECK(h.update(1.5, true, 160) == 100);
    CHECK(h.update(1.61, true, 160) == 160);
    CHECK(h.update(2.0, true, 100) == 160);   // lower: after the close delay
    CHECK(h.update(3.9, true, 100) == 160);
    CHECK(h.update(4.01, true, 100) == 100);
    CHECK(h.update(4.1, false, 100) == 0);
}

TEST_CASE("approval cards: a run command's card states the change and the script, and its rules name the target") {
    CommandInvocation set;
    set.name = "run.set_param";
    set.args = {{"name", "lr"}, {"value", 0.001}};
    set.origin = CommandOrigin::mcp;
    CHECK(approval_what(set, nullptr) == "run.set_param \xC2\xB7 lr");
    CHECK(approval_run_text(set, "train.py") == "Set parameter lr to 0.001 in train.py. The change applies at the next step.");
    CommandInvocation act;
    act.name = "run.action";
    act.args = {{"name", "save"}};
    CHECK(approval_run_text(act, "train.py") == "Run action save in train.py at the next step.");
    CommandInvocation p;
    p.name = "run.pause";
    p.args = {{"op", "pause"}};
    CHECK(approval_run_text(p, "train.py") == "Pause train.py at the next step.");
    p.args = {{"op", "resume"}};
    CHECK(approval_run_text(p, "") == "Resume the attached script.");
    p.args = {{"op", "step"}, {"count", 5}};
    CHECK(approval_run_text(p, "train.py") == "Run 5 steps of train.py, then pause.");
    CHECK(approval_run_text(act, "x").size() > 0);
    CHECK(approval_always_label("run.set_param:lr") == "Always allow changes of lr");
    CHECK(approval_session_label("run.set_param:lr") == "Allow changes of lr for this session");
    CHECK(approval_always_label("run.action:save") == "Always allow action save");
    CHECK(approval_always_label("run.pause") == "Always allow run.pause");
    CHECK(approval_session_label("panel.patch") == "Allow always for this session");
}

TEST_CASE("approval cards: an intervention's card states the point and the script, and its rule names the point") {
    CommandInvocation set;
    set.name = "intervene.set";
    set.args = {{"point", "head"}, {"op", "ablate"}};
    set.origin = CommandOrigin::mcp;
    CHECK(approval_run_text(set, "train.py") == "Ablate head in train.py from the next step.");
    CommandInvocation clear;
    clear.name = "intervene.clear";
    clear.args = {{"all", true}};
    CHECK(approval_run_text(clear, "") == "Clear every intervention in the attached script at the next step.");
    CHECK(approval_session_label("intervene.set:head") == "Allow interventions on head for this session");
}

TEST_CASE("approval cards: a start, a fork and a stop of a managed run state the script, its arguments and parameters") {
    CommandInvocation start;
    start.name = "run.start";
    start.origin = CommandOrigin::mcp;
    start.args = {{"script", "scripts/train.py"},
                  {"args", {"--epochs", "5"}},
                  {"params", json::array({{{"name", "lr"}, {"value", 0.01}}, {{"name", "opt"}, {"value", "adam"}}})}};
    CHECK(approval_what(start, nullptr) == "run.start \xC2\xB7 scripts/train.py");
    CHECK(approval_run_text(start, "") ==
          "Start scripts/train.py as a new managed run, with the arguments --epochs 5 and the parameters lr=0.01 "
          "opt=adam. The script runs as Python code on this computer.");
    start.args = {{"script", "train.py"}, {"id", "base"}};
    CHECK(approval_run_text(start, "") ==
          "Start train.py as the managed run base, with no arguments and no parameters. The script runs as Python code "
          "on this computer.");
    CommandInvocation fork;
    fork.name = "run.fork";
    fork.args = {{"run", "base"}, {"params", json::array({{{"name", "lr"}, {"value", 0.001}}})}};
    CHECK(approval_what(fork, nullptr) == "run.fork \xC2\xB7 base");
    CHECK(approval_run_text(fork, "train.py") ==
          "Fork the run base at its next checkpoint, with the parameters lr=0.001. The fork runs train.py as Python "
          "code beside its parent.");
    fork.args = {{"run", "base"}};
    CHECK(approval_run_text(fork, "") ==
          "Fork the run base at its next checkpoint, with no changed parameters. The fork runs its script as Python "
          "code beside its parent.");
    CommandInvocation stop;
    stop.name = "run.stop";
    stop.args = {{"run", "base"}};
    CHECK(approval_run_text(stop, "") == "Stop the run base at its next checkpoint, and end its process after 10 seconds.");
    stop.args = {{"run", "base"}, {"kill_after_s", 2.5}};
    CHECK(approval_run_text(stop, "") == "Stop the run base at its next checkpoint, and end its process after 2.5 seconds.");
}

TEST_CASE("approval cards: the card of run.start names the interpreter and who chose it") {
    CommandInvocation start;
    start.name = "run.start";
    start.args = json{{"script", "train.py"}};
    const auto text = [&](const caliper_builder::RunInterpreter& interpreter) { return approval_run_text(start, "", &interpreter); };
    const std::string tail = "The script runs as Python code on this computer.";
    CHECK(text({"/app/python/bin/python", "managed"}).find(tail + " It runs with the Python at "
          "/app/python/bin/python. Caliper chose its managed Python.") != std::string::npos);
    CHECK(text({"/usr/bin/python3", "path"}).find("It runs with the Python at /usr/bin/python3. The PATH lookup "
          "for python3 chose it.") != std::string::npos);
    CHECK(text({"/demo/venv/bin/python", "demo"}).find("It runs with the Python at /demo/venv/bin/python. "
          "The demo environment chose it.") != std::string::npos);
    CHECK(text({"/ws/.venv/bin/python", "workspace"}).find("It runs with the Python at /ws/.venv/bin/python. "
          "The workspace chose it with its .venv folder.") != std::string::npos);
    CHECK(text({"/opt/py/bin/python", "environment"}).find("It runs with the Python at /opt/py/bin/python. The "
          "environment variable CALIPER_RUN_PYTHON chose it.") != std::string::npos);
    CHECK(text({"/opt/py/bin/python", "option"}).find("It runs with the Python at /opt/py/bin/python. "
          "The app option for the run Python chose it.") != std::string::npos);
    CHECK(text({}) == approval_run_text(start, "") + " No Python interpreter was found.");
}

TEST_CASE("approval cards: Details shows when no Python interpreter was found") {
    runs_panel_test::FakeRunner runner;
    Rig r("missing-interpreter");
    std::ofstream(r.ws + "/train.py") << "print('x')\n";
    r.s->set_model_runner(&runner);
    auto result = r.submit("run.start", {{"script", "train.py"}}, CommandOrigin::mcp);
    r.frame();

    const ApprovalCard& card = r.only();
    REQUIRE_FALSE(card.body_lines.empty());
    CHECK(card.body_lines.front() == "No Python interpreter was found.");
    CHECK(card.detail.find("No Python interpreter was found.\nStart train.py") == 0);
    REQUIRE(r.cards->deny(card.id));
    r.frame();
    CHECK(result.get().error.code == "command.denied");
}

TEST_CASE("approval cards: desktop tray card and +N overflow expose full interpreter path and source before approval") {
    Rig r("tray-overflow-interpreter");
    std::ofstream(r.ws + "/scripts_train_very_long_experiment_name.py") << "print('x')\n";
    std::filesystem::create_directories(r.ws + "/resources/dict");
    runs_panel_test::FakeRunner runner;
    r.s->set_model_runner(&runner);
    struct Guard {
        caliper_builder::Session& s;
        ~Guard() { s.set_model_runner(nullptr); }
    } guard{*r.s};

    const std::string long_path =
        "/opt/deeply/nested/workspace/environment/with/a/very/long/directory/hierarchy/for/testing/.venv/bin/python";
    runner.interp = {long_path, "workspace"};

    // Long script arguments and parameters must not push the interpreter path or source out of the tray card or +N menu.
    json long_args = json::array();
    for (int i = 0; i < 12; ++i) long_args.push_back("--experiment-flag-number-" + std::to_string(i));
    json long_params = json::array({
        {{"name", "learning_rate_schedule"}, {"value", "cosine_with_long_warmup_and_restarts"}},
        {{"name", "checkpoint_label"}, {"value", "very_long_checkpoint_identifier_string_for_clipping_test"}},
    });
    auto f_script = r.submit("run.start",
                             {{"script", "scripts_train_very_long_experiment_name.py"},
                              {"args", long_args},
                              {"params", long_params}},
                             CommandOrigin::mcp);
    r.frame();

    // Also park a second run.start (inference with a long prompt) plus two blueprint edits so cards overflow into "+N".
    runner.interp = {"/opt/demo/env/very/long/\xE2\x80\xAE" R"(\u202e/runtime/venv/bin/python)", "demo"};
    const std::string infer_path_line = R"(Python: "/opt/demo/env/very/long/\u202e\\u202e/runtime/venv/bin/python")";
    const std::string long_prompt(400, 'p');
    auto f_infer = r.submit("run.start",
                            {{"kind", "inference"},
                             {"model", "tiny-lm"},
                             {"dictionary", "resources/dict"},
                             {"prompt", long_prompt}},
                            CommandOrigin::mcp);
    auto f_edit1 = r.submit("panel.patch", y_log_patch(false), CommandOrigin::mcp);
    auto f_edit2 =
        r.submit("panel.patch", {{"id", "curves"}, {"patch", {{"title", "Updated title"}}}}, CommandOrigin::mcp);
    r.frame();

    REQUIRE(r.cards->waiting() == 4);
    const ApprovalCard& script_card = r.cards->cards()[0];
    const ApprovalCard& infer_card = r.cards->cards()[1];

    // Tray card body puts interpreter path FIRST and source SECOND (ahead of long args/params/prompt).
    CHECK_FALSE(script_card.review);
    REQUIRE(script_card.body_lines.size() >= 3);
    CHECK(script_card.body_lines[0] == "Python: " + long_path);
    CHECK(script_card.body_lines[1] == "The workspace chose it with its .venv folder.");
    CHECK(script_card.detail.find("Python: " + long_path + "\n") != std::string::npos);
    CHECK(script_card.detail.find("Source: workspace (The workspace chose it with its .venv folder.)\n") !=
          std::string::npos);

    CHECK_FALSE(infer_card.review);
    REQUIRE(infer_card.body_lines.size() >= 3);
    CHECK(infer_card.body_lines[0] == infer_path_line);
    CHECK(infer_card.body_lines[1] == "The demo environment chose it.");
    CHECK(infer_card.detail.find(infer_path_line + "\n") == 0);
    CHECK(infer_card.detail.find("Source: demo (The demo environment chose it.)\n") != std::string::npos);
    CHECK(infer_card.detail.find(long_prompt) != std::string::npos);

    // Strip layout at narrow width folds cards into "+N" AND gives visible run.start cards a multi-line body and Details button.
    const ApprovalLayoutMetrics m = ApprovalLayoutMetrics::for_text_scale(1.0f);
    const ApprovalLayoutInput in = approval_layout_input(*r.cards, 600.0f, 900.0f);
    const ApprovalStripLayout lay = layout_approval_strip(in, m, measure());
    check_strip(lay, in, m);
    CHECK(lay.hidden == 3);
    CHECK_FALSE(lay.more.empty());
    REQUIRE(lay.cards.size() == 1);
    CHECK(lay.cards[0].body.h >= 3.0f * m.line);
    CHECK_FALSE(lay.cards[0].diff.empty());
    CHECK(std::string(approval_detail_label(script_card.review, !script_card.detail.empty())) == "Details");

    for (const float width : {600.0f, 320.0f}) {
        CAPTURE(width);
        struct ImGuiScope {
            ImGuiContext* context = ImGui::CreateContext();
            ~ImGuiScope() { ImGui::DestroyContext(context); }
        } gui;
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.DisplaySize = ImVec2(width, 900.0f);
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        ApprovalTray tray;
        tray.start({{}, &r.err, {}});
        const auto draw = [&] {
            tray.frame(r.s.get(), false, r.now += 0.2);
            ImGui::NewFrame();
            tray.draw_strip();
            ImGui::Render();
            for (ImTextureData* tex : ImGui::GetPlatformIO().Textures) {
                if (tex->Status == ImTextureStatus_WantCreate || tex->Status == ImTextureStatus_WantUpdates) {
                    tex->SetTexID((ImTextureID)(intptr_t)1);
                    tex->SetStatus(ImTextureStatus_OK);
                } else if (tex->Status == ImTextureStatus_WantDestroy) {
                    tex->SetTexID(ImTextureID_Invalid);
                    tex->SetStatus(ImTextureStatus_Destroyed);
                }
            }
        };
        for (int i = 0; i < 4; ++i) draw();
        const auto* strip = ImGui::FindWindowByName("##caliper_approvals");
        REQUIRE(strip);
        io.AddMousePosEvent(width - 20.0f, strip->Pos.y + m.pad + m.gap + m.button / 2.0f);
        draw();
        io.AddMouseButtonEvent(0, true);
        draw();
        io.AddMouseButtonEvent(0, false);
        draw();
        draw();

        REQUIRE(gui.context->OpenPopupStack.Size == 1);
        const ImGuiWindow* popup = gui.context->OpenPopupStack[0].Window;
        REQUIRE(popup);
        // Hover the three controls in the first rendered row. ImGui only returns
        // the expected control ID if the pointer reaches its visible hit box.
        const float y = popup->DC.CursorStartPos.y + 24.0f + 18.0f * script_card.body_lines.size() + 11.0f;
        const ImGuiID row = ImHashStr(script_card.id.c_str(), 0, popup->ID);
        const char* labels[] = {"Deny", "Approve", "Details"};
        for (int i = 0; i < 3; ++i) {
            io.AddMousePosEvent(popup->WorkRect.Max.x - 42.0f - 90.0f * i, y);
            draw();
            CHECK(gui.context->HoveredId == ImHashStr(labels[i], 0, row));
        }
        const float next_y = y + 24.0f + 18.0f * infer_card.body_lines.size() + 22.0f + ImGui::GetStyle().ItemSpacing.y;
        io.AddMousePosEvent(popup->WorkRect.Max.x - 42.0f - 90.0f * 2.0f, next_y);
        draw();
        const ImGuiID infer_row = ImHashStr(infer_card.id.c_str(), 0, popup->ID);
        CHECK(gui.context->HoveredId == ImHashStr("Details", 0, infer_row));

        io.AddMouseButtonEvent(0, true);
        draw();
        io.AddMouseButtonEvent(0, false);
        draw();
        draw();
        const ImGuiWindow* detail = nullptr;
        for (const ImGuiWindow* child : popup->DC.ChildWindows) {
            if (child->WasActive && std::string(child->Name).find("##approval.more.detail") != std::string::npos)
                detail = child;
        }
        REQUIRE(detail);
        const BlueprintLook look = house_blueprint_look();
        const float path_w = card_text_extent(look.mono, look.mono_size, infer_path_line).x;
        const auto detail_rows = 1 + std::count(infer_card.detail.begin(), infer_card.detail.end(), '\n');
        CHECK(detail->ContentSize.x >= path_w);
        CHECK(detail->ContentSize.y >= detail_rows * m.line);
    }

    for (const ApprovalCard& c : r.cards->cards()) r.cards->deny(c.id);
    r.frame();
    CHECK(f_script.get().error.code == "command.denied");
    CHECK(f_infer.get().error.code == "command.denied");
    CHECK(f_edit1.get().error.code == "command.denied");
    CHECK(f_edit2.get().error.code == "command.denied");
}

TEST_CASE("approval cards: a cached or pending run.start card keeps its bound interpreter and invalidates on path or source changes") {
    Rig r("run-start-interpreter");
    std::ofstream(r.ws + "/train.py") << "print('x')\n";
    runs_panel_test::FakeRunner runner;
    r.s->set_model_runner(&runner);
    struct Guard {
        caliper_builder::Session& s;
        ~Guard() { s.set_model_runner(nullptr); }
    } guard{*r.s};

    const caliper_builder::RunInterpreter initial{r.ws + "/python-a", "workspace"};
    const std::string other_path = r.ws + "/python-b";
    std::ofstream(std::filesystem::u8path(initial.path)) << "# Interpreter fixture\n";
    std::ofstream(std::filesystem::u8path(other_path)) << "# Interpreter fixture\n";
    const std::vector<std::pair<std::string, caliper_builder::RunInterpreter>> mutations = {
        {"source->environment", {initial.path, "environment"}},
        {"path", {other_path, "workspace"}},
    };

    // Cached card path (wait_for_approval = true): card shows the initial interpreter, then interpreter changes
    // before approval. Approving starts nothing and reissues a card naming the updated interpreter.
    for (const auto& item : mutations) {
        const std::string& label = item.first;
        const caliper_builder::RunInterpreter& changed = item.second;
        CAPTURE(label);
        runner.interp = initial;
        auto fut = r.submit("run.start", {{"script", "train.py"}}, CommandOrigin::mcp);
        r.frame();
        const ApprovalCard first = r.only();
        CHECK(first.detail.find("Python: " + caliper_builder::run_card_field_text(initial.path) + "\nSource: workspace "
                                "(The workspace chose it with its .venv folder.)\n") == 0);

        runner.interp = changed;
        REQUIRE(r.cards->approve(first.id));
        r.frame();
        CHECK_FALSE(ready(fut));
        CHECK(runner.starts.empty());
        const ApprovalCard reissued = r.only();
        CHECK(reissued.id != first.id);
        CHECK(reissued.state == ApprovalState::waiting);
        CHECK(reissued.detail.find(caliper_builder::run_card_field_text(changed.path)) != std::string::npos);
        CHECK(reissued.detail.find(caliper_builder::run_interpreter_source_text(changed.source)) != std::string::npos);

        REQUIRE(r.cards->approve(reissued.id));
        r.frame();
        REQUIRE(ready(fut));
        CHECK(fut.get().ok);
        REQUIRE(runner.starts.size() == 1);
        CHECK(runner.starts[0].reviewed_interpreter == std::optional<caliper_builder::RunInterpreter>(changed));
        runner.starts.clear();
        r.frame(ApprovalCards::kKeepDecided + 0.1);
        CHECK(r.cards->cards().empty());
    }

    // Uncached card path (interpreter mutates after park but before ApprovalCards::sync builds the card,
    // and wait_for_approval = false): the card still shows the parked interpreter, and approving yields conflict.
    runner.interp = initial;
    CommandInvocation inv;
    inv.name = "run.start";
    inv.origin = CommandOrigin::api;
    inv.args = {{"script", "train.py"}};
    caliper_builder::SubmitOptions unheld;
    unheld.wait_for_approval = false;
    auto parked = r.s->queue().submit(inv, unheld);
    r.s->queue().drain();
    REQUIRE(ready(parked));
    REQUIRE(parked.get().error.code == "command.needs_approval");

    // Mutate interpreter BEFORE the card is even read by ApprovalCards.
    runner.interp = {initial.path, "environment"};
    r.cards->sync(r.s.get(), false, r.now += 0.2);
    const ApprovalCard shown = r.only();
    CHECK(shown.detail.find("The workspace chose it with its .venv folder.") != std::string::npos);
    CHECK(shown.detail.find("CALIPER_RUN_PYTHON") == std::string::npos);

    REQUIRE(r.cards->approve(shown.id));
    r.frame();
    CHECK(runner.starts.empty());
    const ApprovalCard settled = r.only();
    CHECK(settled.state == ApprovalState::conflict);
    CHECK(settled.error == "history.conflict");
}

TEST_CASE("approval cards: narrow cards wrap multiple design-lint warnings and expose every remedy") {
    const std::string w1 =
        "piece.ui_lint_stock_chart_stack: UI piece stacks 3 simultaneous stock ImPlot charts (limit 2) without "
        "custom canvas, scene, or plot drag geometry; merge series into at most 2 plots or draw custom geometry "
        "with canvas or scene (source: docs/agents/instrument-design.md).";
    const std::string w2 =
        "piece.ui_lint_raw_color: UI piece passes constant numeric color in a draw position; replace raw color "
        "literals with Sternbild theme tokens such as theme.accent or theme.series_color "
        "(source: docs/agents/instrument-design.md).";
    const std::string remedy1 = "merge series into at most 2 plots or draw custom geometry with canvas or scene";
    const std::string remedy2 = "replace raw color literals with Sternbild theme tokens";

    // 1. Pure wrapping and narrow-strip layout allocate multi-line height and never drop characters.
    {
        const auto m = ApprovalLayoutMetrics::for_text_scale(1.0f);
        const WidgetMeasure wm = measure(1.0f);
        const auto mw = [&](const std::string& t) { return wm(t, WidgetFont::label); };
        const float narrow_iw = 240.0f;
        for (const auto& [full, remedy] :
             std::vector<std::pair<std::string, std::string>>{{w1, remedy1}, {w2, remedy2}}) {
            const std::vector<std::string> lines = wrap_card_text(full, narrow_iw, mw);
            REQUIRE(lines.size() > 2);
            std::string joined;
            for (size_t i = 0; i < lines.size(); ++i) {
                CHECK(mw(lines[i]) <= narrow_iw + 0.01f);
                if (i > 0) joined += ' ';
                joined += lines[i];
            }
            CHECK(joined == full);
            CHECK(joined.find(remedy) != std::string::npos);
        }

        ApprovalLayoutInput in;
        in.width = 360.0f;
        in.window_h = 900.0f;
        in.waiting = 1;
        ApprovalCardShape shape = review_shape(1, true);
        shape.warning_texts = {w1, w2};
        in.cards = {shape};
        const ApprovalStripLayout lay = layout_approval_strip(in, m, wm);
        check_strip(lay, in, m);
        REQUIRE(lay.cards.size() == 1);
        CHECK(lay.cards[0].warnings.h > 2.0f * m.line);
        CHECK(lay.cards[0].warnings.bottom() <= lay.cards[0].approve.y);
    }

    // 2. The narrow tray exposes every warning through both paths to the Diff.
    {
        bool folded = false;
        bool tight_row = false;
        SUBCASE("Visible Card") {}
        SUBCASE("Folded Card") { folded = true; }
        SUBCASE("Tight Single-Row Warnings") { tight_row = true; }

        Rig r("narrow-warnings");
        std::future<CommandResult> first_call;
        if (folded) {
            first_call = r.submit("panel.patch", y_log_patch(false));
            r.frame();
            REQUIRE_FALSE(ready(first_call));
        }
        caliper_builder::blueprint::Piece piece;
        piece.name = "lint_warn_piece";
        piece.version = 1;
        piece.ui = caliper_builder::blueprint::Ui{16.0};
        piece.files["ui.luau"] = R"luau(
return {
    draw = function(_ctx: UiContext)
        local xs = { 0, 1, 2 }
        local ys = { 1, 2, 3 }
        if plot.begin("p1") then plot.line("a", xs, ys, { color = 0xff0000 }); plot.finish() end
        if plot.begin("p2") then plot.line("b", xs, ys); plot.finish() end
        if plot.begin("p3") then plot.line("c", xs, ys); plot.finish() end
    end,
}
)luau";
        piece.hash = caliper_builder::programs::piece_hash(piece);

        caliper_builder::blueprint::Blueprint bp = r.s->open_blueprint()->blueprint;
        caliper_builder::blueprint::Panel panel;
        panel.id = "warn_panel";
        panel.primitive = caliper_builder::blueprint::Primitive::ui;
        panel.title = "Warn Panel";
        bp.panels.push_back(panel);
        bp.pieces.push_back(piece);
        caliper_builder::blueprint::Program prog;
        prog.id = "warn_prog";
        prog.panel = "warn_panel";
        prog.piece = caliper_builder::blueprint::PieceRef{
            piece.name, piece.version, piece.hash, caliper_builder::blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(prog);

        auto pending_call = r.submit("blueprint.set_text", {{"text", caliper_builder::blueprint::to_toml(bp)}});
        r.s->queue().drain();
        if (ready(pending_call)) {
            const CommandResult unexpected = pending_call.get();
            FAIL_CHECK("blueprint.set_text was not parked for approval: " << unexpected.error.code << ": "
                                                                          << unexpected.error.message);
        }

        ImGuiContext* ctx = ImGui::CreateContext();
        struct CtxGuard {
            ImGuiContext* c;
            ~CtxGuard() { ImGui::DestroyContext(c); }
        } guard{ctx};
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        constexpr float kNarrowW = 360.0f;
        const float kNarrowH = tight_row ? 380.0f : 560.0f;
        io.DisplaySize = ImVec2(kNarrowW, kNarrowH);
        io.DeltaTime = 1.0f / 60.0f;

        ApprovalTray tray;
        ApprovalTray::Hooks hooks;
        std::ostringstream tray_err;
        hooks.err = &tray_err;
        tray.start(hooks);

        double t = 0.0;
        auto step_frame = [&](double dt) {
            t += dt;
            r.s->queue().drain();
            tray.frame(r.s.get(), false, t);
            ImGui::NewFrame();
            tray.draw_strip();
            ImGui::Render();
            for (ImTextureData* tex : ImGui::GetPlatformIO().Textures) {
                if (tex->Status == ImTextureStatus_WantCreate || tex->Status == ImTextureStatus_WantUpdates) {
                    tex->SetTexID((ImTextureID)(intptr_t)1);
                    tex->SetStatus(ImTextureStatus_OK);
                } else if (tex->Status == ImTextureStatus_WantDestroy) {
                    tex->SetTexID(ImTextureID_Invalid);
                    tex->SetStatus(ImTextureStatus_Destroyed);
                }
            }
        };

        // Advance past tray presence open delay so the narrow approval strip renders at full height.
        for (int i = 0; i < 6; ++i) step_frame(0.2);
        INFO(tray_err.str());
        REQUIRE(tray.shown_waiting() == (folded ? 2 : 1));

        // Read back the real card's warnings from the session's pending review to verify multiple long remedies.
        r.cards->sync(r.s.get(), false, t);
        REQUIRE(r.cards->cards().size() == (folded ? 2 : 1));
        const ApprovalCard& card = r.cards->cards().back();
        REQUIRE(card.name == "blueprint.set_text");
        REQUIRE(card.warnings.size() >= 2);
        bool has_chart_remedy = false;
        bool has_color_remedy = false;
        for (const std::string& w : card.warnings) {
            if (w.find("merge series into at most 2 plots") != std::string::npos) has_chart_remedy = true;
            if (w.find("Use a theme color token") != std::string::npos) has_color_remedy = true;
        }
        CHECK(has_chart_remedy);
        CHECK(has_color_remedy);

        auto find_window_containing = [&](const char* substr) -> ImGuiWindow* {
            ImGuiContext* g = ImGui::GetCurrentContext();
            for (ImGuiWindow* win : g->Windows) {
                if (win && win->WasActive && std::string(win->Name).find(substr) != std::string::npos) return win;
            }
            return nullptr;
        };

        const BlueprintLook look = house_blueprint_look();
        const auto measure_small = [&](const std::string& s) {
            return card_text_extent(look.ui, look.small_size, s).x;
        };
        const float row_h = std::round(20.0f * look.text_scale);
        auto strip_spaces = [](const std::string& s) {
            std::string out;
            out.reserve(s.size());
            for (char ch : s)
                if (ch != ' ') out.push_back(ch);
            return out;
        };

        if (!folded && !tight_row) {
            // Verify the compact narrow card renders all wrapped warnings inside ##approval.card.warnings
            // with every line fitting within visible width + ScrollMax.x and total height reachable via ScrollMax.y.
            ImGuiWindow* compact_warn = find_window_containing("##approval.card.warnings");
            REQUIRE(compact_warn != nullptr);
            CHECK(compact_warn->Size.x <= kNarrowW);
            const float compact_avail_w = std::max(1.0f, compact_warn->ContentRegionRect.GetWidth());
            float compact_expected_h = 0.0f;
            std::string compact_all_text;
            for (const std::string& w : card.warnings) {
                const std::vector<std::string> wrapped = wrap_card_text(w, compact_avail_w, measure_small);
                REQUIRE(wrapped.size() >= 2);
                std::string joined;
                for (size_t i = 0; i < wrapped.size(); ++i) {
                    const float lw = measure_small(wrapped[i]);
                    CHECK(lw <= compact_avail_w + compact_warn->ScrollMax.x + 1.0f);
                    if (i > 0) joined += ' ';
                    joined += wrapped[i];
                }
                CHECK(strip_spaces(joined) == strip_spaces(w));
                compact_all_text += joined + "\n";
                compact_expected_h += row_h * static_cast<float>(wrapped.size());
            }
            CHECK(compact_all_text.find("merge series into at most 2 plots or draw custom geometry with canvas or scene") !=
                  std::string::npos);
            CHECK(compact_all_text.find("Use a theme color token, theme.series_color, or theme.colormap instead of a constant color") !=
                  std::string::npos);
            CHECK(compact_all_text.find("add a slider or the step transport and link it to a view") != std::string::npos);
            CHECK(compact_warn->ContentSize.y >= compact_expected_h - 1.0f);
            CHECK(compact_warn->InnerRect.GetHeight() + compact_warn->ScrollMax.y >= compact_expected_h - 1.0f);
        }

        // Open the visible or folded card's Diff.
        ImGuiWindow* strip_win = find_window_containing("##caliper_approvals");
        REQUIRE(strip_win != nullptr);
        const ApprovalLayoutMetrics lm = ApprovalLayoutMetrics::for_text_scale(look.text_scale);
        const WidgetMeasure wm = [&](const std::string& s, WidgetFont f) {
            switch (f) {
                case WidgetFont::label: return card_text_extent(look.ui, look.ui_size, s).x;
                case WidgetFont::key:
                case WidgetFont::mono: return card_text_extent(look.mono, look.mono_size, s).x;
                case WidgetFont::tag:
                    return sternbild::text_tracked_width(look.ui, look.small_size, s.c_str(),
                                                         std::round(look.small_size * 0.08f));
            }
            return 0.0f;
        };
        ApprovalLayoutInput lin = approval_layout_input(*r.cards, kNarrowW, kNarrowH);
        lin.max_height = strip_win->Size.y;
        lin.fill_height = strip_win->Size.y;
        const ApprovalStripLayout lay = layout_approval_strip(lin, lm, wm);
        REQUIRE(lay.cards.size() == 1);
        if (tight_row) {
            INFO("diff_lines=" << card.diff.size() << " rules=" << card.rules << " strip_h=" << strip_win->Size.y);
            CHECK(find_window_containing("##approval.card.warnings") == nullptr);
            CHECK(lay.cards[0].warnings.h == doctest::Approx(row_h));

            const float tag_w = wm(std::to_string(card.warnings.size()) + " WARNINGS", WidgetFont::tag);
            const float inline_gap = std::round(12.0f * look.text_scale);
            const ApprovalLayoutInput ultra_in = approval_layout_input(*r.cards, 120.0f, kNarrowH);
            const ApprovalStripLayout ultra_lay = layout_approval_strip(ultra_in, lm, wm);
            REQUIRE(ultra_lay.cards.size() == 1);
            CHECK(ultra_lay.cards[0].warnings.h == doctest::Approx(row_h));
            CHECK(tag_w + inline_gap >= ultra_lay.cards[0].warnings.w);

            io.DisplaySize = ImVec2(120.0f, kNarrowH);
            step_frame(0.05);
            CHECK(tray.shown_waiting() == 1);
            CHECK(find_window_containing("##approval.card.warnings") == nullptr);

            io.DisplaySize = ImVec2(kNarrowW, kNarrowH);
            step_frame(0.05);
            strip_win = find_window_containing("##caliper_approvals");
            REQUIRE(strip_win != nullptr);
        }
        const auto click = [&](float x, float y) {
            io.AddMousePosEvent(x, y);
            step_frame(0.05);
            io.AddMouseButtonEvent(0, true);
            step_frame(0.05);
            io.AddMouseButtonEvent(0, false);
            step_frame(0.05);
            step_frame(0.05);
        };

        if (folded) {
            REQUIRE(lay.hidden == 1);
            REQUIRE_FALSE(lay.more.empty());
            click(strip_win->Pos.x + lay.more.x + lay.more.w * 0.5f,
                  strip_win->Pos.y + lay.more.y + lay.more.h * 0.5f);
            const auto& popups = ctx->OpenPopupStack;
            REQUIRE(popups.Size == 1);
            ImGuiWindow* more = popups.back().Window;
            REQUIRE(more != nullptr);
            CHECK(more->Pos.x >= 0.0f);
            CHECK(more->Pos.x + more->Size.x <= kNarrowW);
            CHECK(more->Pos.y + more->Size.y <= strip_win->Pos.y);
            const float scale = look.text_scale;
            const float gap = std::round(6.0f * scale);
            const float header_h = std::round(24.0f * scale);
            const float summary_h = std::round(18.0f * scale);
            const float button_h = std::round(22.0f * scale);
            const ImVec2 start = more->DC.CursorStartPos;
            const float right = more->WorkRect.Max.x;
            const float button_w =
                std::min(std::round(84.0f * scale), std::floor((right - start.x - 2.0f * gap) / 3.0f));
            const ApprovalCard& first = r.cards->cards().front();
            const int summaries = (first.diff.empty() ? 0 : 1) + (card.diff.empty() ? 0 : 1);
            click(right - 2.5f * button_w - 2.0f * gap, start.y + 2.0f * header_h + summaries * summary_h +
                      1.5f * button_h + ImGui::GetStyle().ItemSpacing.y);
        } else {
            const WidgetRect& diff = lay.cards[0].diff;
            REQUIRE_FALSE(diff.empty());
            click(strip_win->Pos.x + diff.x + diff.w * 0.5f, strip_win->Pos.y + diff.y + diff.h * 0.5f);
        }
        step_frame(0.05);

        ImGuiWindow* diff_child = find_window_containing(folded ? "##approval.more.detail" : "##approval.diff.text");
        REQUIRE(diff_child != nullptr);
        CHECK(diff_child->ParentWindow->Size.x <= kNarrowW);
        const float diff_avail_w = std::max(1.0f, diff_child->ContentRegionRect.GetWidth());
        float diff_warn_h = 0.0f;
        std::string diff_all_text;
        for (const std::string& w : card.warnings) {
            const std::vector<std::string> wrapped = wrap_card_text(w, diff_avail_w, measure_small);
            REQUIRE(wrapped.size() >= 2);
            std::string joined;
            for (size_t i = 0; i < wrapped.size(); ++i) {
                const float lw = measure_small(wrapped[i]);
                CHECK(lw <= diff_avail_w + diff_child->ScrollMax.x + 1.0f);
                if (i > 0) joined += ' ';
                joined += wrapped[i];
            }
            CHECK(strip_spaces(joined) == strip_spaces(w));
            diff_all_text += joined + "\n";
            diff_warn_h += row_h * static_cast<float>(wrapped.size());
        }
        CHECK(diff_all_text.find("merge series into at most 2 plots or draw custom geometry with canvas or scene") !=
              std::string::npos);
        CHECK(diff_all_text.find("Use a theme color token, theme.series_color, or theme.colormap instead of a constant color") !=
              std::string::npos);
        CHECK(diff_all_text.find("add a slider or the step transport and link it to a view") != std::string::npos);
        REQUIRE_FALSE(card.full_diff.empty());
        const auto diff_lines = std::count(card.full_diff.begin(), card.full_diff.end(), '\n') +
                                (card.full_diff.back() != '\n');
        const float diff_height = static_cast<float>(diff_lines) * (row_h + ImGui::GetStyle().ItemSpacing.y);
        const float warning_gaps = std::round(6.0f * look.text_scale) +
                                   static_cast<float>(card.warnings.size() - 1) * std::round(4.0f * look.text_scale);
        CHECK(diff_child->ContentSize.y == doctest::Approx(diff_height + row_h + warning_gaps + diff_warn_h));
        CHECK(diff_child->InnerRect.GetHeight() + diff_child->ScrollMax.y >= diff_child->ContentSize.y - 1.0f);

        tray.close();
        if (folded) CHECK(r.cards->deny(r.cards->cards().front().id));
        CHECK(r.cards->deny(card.id));
        r.frame();
        REQUIRE(ready(pending_call));
        CHECK(pending_call.get().error.code == "command.denied");
        if (folded) {
            REQUIRE(ready(first_call));
            CHECK(first_call.get().error.code == "command.denied");
        }
    }
}

namespace {

void append_utf8(std::string& out, unsigned int cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

struct RenderedGlyph {
    unsigned int codepoint = 0;
    float y_origin = 0.0f;
    float pen_x_start = 0.0f;
    float pen_x_end = 0.0f;
    float space_advance = 0.0f;
};

struct GlyphCapture {
    int fallback_quads = 0;
    int matched_quads = 0;
    std::vector<RenderedGlyph> glyphs;
};

void inspect_draw_list_quads(const ImDrawList* dl, const std::vector<std::pair<ImFont*, float>>& bakes,
                             int capture_bake_index, float scroll_x, GlyphCapture* out) {
    REQUIRE(dl != nullptr);
    const auto& vtx = dl->VtxBuffer;
    const auto& idx = dl->IdxBuffer;
    std::vector<ImFontBaked*> baked_list;
    baked_list.reserve(bakes.size());
    for (const auto& [font, size] : bakes) {
        REQUIRE(font != nullptr);
        ImFontBaked* baked = font->GetFontBaked(size);
        REQUIRE(baked != nullptr);
        baked_list.push_back(baked);
    }

    for (int i = 0; i + 2 < idx.Size;) {
        bool is_quad = false;
        ImDrawIdx base = 0;
        if (i + 5 < idx.Size) {
            base = idx[i];
            if (idx[i + 1] == base + 1 && idx[i + 2] == base + 2 && idx[i + 3] == base &&
                idx[i + 4] == base + 2 && idx[i + 5] == base + 3 && static_cast<int>(base) + 3 < vtx.Size) {
                is_quad = true;
            }
        }
        if (!is_quad) {
            i += 3;
            continue;
        }
        i += 6;

        const ImDrawVert& v0 = vtx[base + 0];
        const ImDrawVert& v1 = vtx[base + 1];
        const ImDrawVert& v2 = vtx[base + 2];
        const ImDrawVert& v3 = vtx[base + 3];
        const float u0 = v0.uv.x;
        const float v0_uv = v0.uv.y;
        const float u1 = v2.uv.x;
        const float v1_uv = v2.uv.y;
        // Skip white-pixel solid rectangles and non-axis-aligned primitives.
        if (std::fabs(u1 - u0) < 1e-6f && std::fabs(v1_uv - v0_uv) < 1e-6f) continue;
        if (std::fabs(v0.uv.x - v3.uv.x) > 1e-5f || std::fabs(v1.uv.x - v2.uv.x) > 1e-5f ||
            std::fabs(v0.uv.y - v1.uv.y) > 1e-5f || std::fabs(v2.uv.y - v3.uv.y) > 1e-5f) {
            continue;
        }

        for (size_t bi = 0; bi < baked_list.size(); ++bi) {
            ImFontBaked* baked = baked_list[bi];
            if (baked->FallbackGlyphIndex >= 0 && baked->FallbackGlyphIndex < baked->Glyphs.Size) {
                const ImFontGlyph& fb = baked->Glyphs[baked->FallbackGlyphIndex];
                if (fb.Visible && fb.U1 > fb.U0 && fb.V1 > fb.V0 && u0 >= fb.U0 - 1e-5f && u1 <= fb.U1 + 1e-5f &&
                    v0_uv >= fb.V0 - 1e-5f && v1_uv <= fb.V1 + 1e-5f) {
                    ++out->fallback_quads;
                }
            }
            for (int gi = 0; gi < baked->Glyphs.Size; ++gi) {
                const ImFontGlyph& g = baked->Glyphs[gi];
                if (!g.Visible || !(g.U1 > g.U0) || !(g.V1 > g.V0)) continue;
                if (u0 >= g.U0 - 1e-5f && u1 <= g.U1 + 1e-5f && v0_uv >= g.V0 - 1e-5f && v1_uv <= g.V1 + 1e-5f &&
                    u1 > u0 && v1_uv > v0_uv) {
                    if (gi == baked->FallbackGlyphIndex ||
                        g.Codepoint == static_cast<unsigned int>(IM_UNICODE_CODEPOINT_INVALID)) {
                        ++out->fallback_quads;
                    }
                    if (capture_bake_index < 0 || static_cast<int>(bi) == capture_bake_index) {
                        const float scale = bakes[bi].second / baked->Size;
                        const float dx_clip = ((u0 - g.U0) / (g.U1 - g.U0)) * (g.X1 - g.X0) * scale;
                        const float dy_clip = ((v0_uv - g.V0) / (g.V1 - g.V0)) * (g.Y1 - g.Y0) * scale;
                        const float pen_x = (v0.pos.x - dx_clip) - g.X0 * scale + scroll_x;
                        out->glyphs.push_back(RenderedGlyph{
                            g.Codepoint,
                            (v0.pos.y - dy_clip) - g.Y0 * scale,
                            pen_x,
                            pen_x + g.AdvanceX * scale,
                            baked->GetCharAdvance(' ') * scale,
                        });
                        ++out->matched_quads;
                    }
                    break;
                }
            }
        }
    }
}

std::vector<std::string> reconstruct_lines(std::vector<RenderedGlyph> glyphs) {
    if (glyphs.empty()) return {};
    std::sort(glyphs.begin(), glyphs.end(), [](const RenderedGlyph& a, const RenderedGlyph& b) {
        if (std::fabs(a.y_origin - b.y_origin) > 2.0f) return a.y_origin < b.y_origin;
        return a.pen_x_start < b.pen_x_start;
    });
    struct Bucket {
        float y_origin = 0.0f;
        std::vector<RenderedGlyph> items;
    };
    std::vector<Bucket> buckets;
    for (const RenderedGlyph& g : glyphs) {
        if (buckets.empty() || std::fabs(g.y_origin - buckets.back().y_origin) > 2.0f) {
            buckets.push_back(Bucket{g.y_origin, {g}});
        } else {
            buckets.back().items.push_back(g);
        }
    }
    std::vector<std::string> lines;
    lines.reserve(buckets.size());
    for (Bucket& b : buckets) {
        std::sort(b.items.begin(), b.items.end(),
                  [](const RenderedGlyph& a, const RenderedGlyph& c) { return a.pen_x_start < c.pen_x_start; });
        std::string line;
        const RenderedGlyph* prev = nullptr;
        for (const RenderedGlyph& cur : b.items) {
            if (prev && cur.codepoint == prev->codepoint && std::fabs(cur.pen_x_start - prev->pen_x_start) < 1.0f) {
                continue;
            }
            if (prev && cur.space_advance > 0.0f && (cur.pen_x_start - prev->pen_x_end) >= 0.4f * cur.space_advance) {
                line.push_back(' ');
            }
            append_utf8(line, cur.codepoint);
            prev = &cur;
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

std::vector<std::string> extract_all_quoted_json_after(const std::string& line, const std::string& prefix) {
    std::vector<std::string> out;
    size_t search = 0;
    while (true) {
        const size_t pos = line.find(prefix, search);
        if (pos == std::string::npos) break;
        const size_t start = pos + prefix.size();
        search = start;
        if (start >= line.size() || line[start] != '"') continue;
        bool escaped = false;
        for (size_t i = start + 1; i < line.size(); ++i) {
            if (escaped) {
                escaped = false;
                continue;
            }
            if (line[i] == '\\') {
                escaped = true;
            } else if (line[i] == '"') {
                out.push_back(line.substr(start, i - start + 1));
                break;
            }
        }
    }
    return out;
}

}  // namespace

TEST_CASE("approval cards: native views escape interpreter glyphs missing from bundled fonts without altering review data") {
    Rig r("glyph-escapes");
    const std::string script_rel = "caf\xC3\xA9/\xE9\xA1\xB9\xE7\x9B\xAE/train.py";
    const std::filesystem::path script_fs = std::filesystem::u8path(r.ws + "/" + script_rel);
    std::filesystem::create_directories(script_fs.parent_path());
    std::ofstream(script_fs) << "print('x')\n";

    const std::string raw_path =
        r.ws + "/caf\xC3\xA9/" + std::string(R"(\u9879)") + "/\xE9\xA1\xB9\xE7\x9B\xAE/\xF0\x9F\xA7\xAA/.venv/bin/python";
    const std::filesystem::path raw_fs = std::filesystem::u8path(raw_path);
    std::filesystem::create_directories(raw_fs.parent_path());
    std::ofstream(raw_fs) << "# Interpreter fixture\n";
    REQUIRE_FALSE(caliper_builder::run_interpreter_identity(raw_path).empty());

    const std::string short_path =
        "/caf\xC3\xA9/" + std::string(R"(\u9879)") + "/\xE9\xA1\xB9\xE7\x9B\xAE/\xF0\x9F\xA7\xAA/py";

    runs_panel_test::FakeRunner runner;
    r.s->set_model_runner(&runner);
    struct RunnerGuard {
        caliper_builder::Session& s;
        ~RunnerGuard() { s.set_model_runner(nullptr); }
    } runner_guard{*r.s};

    runner.interp = {raw_path, "workspace"};
    auto f_raw = r.submit("run.start", {{"script", script_rel}}, CommandOrigin::mcp);
    r.frame();

    runner.interp = {short_path, "demo"};
    auto f_short = r.submit("run.start", {{"script", script_rel}}, CommandOrigin::mcp);
    auto f_edit1 = r.submit("panel.patch", y_log_patch(false), CommandOrigin::mcp);
    auto f_edit2 =
        r.submit("panel.patch", {{"id", "curves"}, {"patch", {{"title", "Updated title"}}}}, CommandOrigin::mcp);
    r.frame();

    const auto pending = r.s->registry().pending_approvals();
    REQUIRE(pending.size() == 4);
    // Review data preserves the exact raw path without display escaping.
    CHECK(pending[0].review["interpreter"]["path"] == raw_path);
    CHECK(pending[1].review["interpreter"]["path"] == short_path);

    const ApprovalCard& card0 = r.cards->cards()[0];
    const ApprovalCard& card1 = r.cards->cards()[1];
    CHECK(card0.what == "run.start \xC2\xB7 \"" + script_rel + "\"");
    CHECK(card0.body_lines.front().find("\xE9\xA1\xB9\xE7\x9B\xAE") != std::string::npos);

    struct HeadlessFontScope {
        ImGuiContext* prev = ImGui::GetCurrentContext();
        ImGuiContext* ctx = ImGui::CreateContext();

        explicit HeadlessFontScope(ImVec2 display_size) {
            ImGui::SetCurrentContext(ctx);
            ImGuiIO& io = ImGui::GetIO();
            io.IniFilename = nullptr;
            io.LogFilename = nullptr;
            io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
            io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
            io.DisplaySize = display_size;
            io.DeltaTime = 1.0f / 60.0f;
            REQUIRE(sternbild::load_fonts(sternbild::default_font_paths()));
            sternbild::apply_style();
        }

        ~HeadlessFontScope() {
            sternbild::load_fonts_from_memory(nullptr, 0, nullptr, 0);
            ImGui::DestroyContext(ctx);
            ImGui::SetCurrentContext(prev);
        }

        void complete_textures() {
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

    const auto find_active_window = [](const char* substr) -> ImGuiWindow* {
        ImGuiContext* g = ImGui::GetCurrentContext();
        for (ImGuiWindow* win : g->Windows) {
            if (win && win->WasActive && std::string(win->Name).find(substr) != std::string::npos) return win;
        }
        return nullptr;
    };

    const auto check_escaped_detail_window = [&](ImGuiWindow* child, const BlueprintLook& look,
                                                 const std::function<void()>& draw_frame) {
        REQUIRE(child != nullptr);
        const std::vector<std::pair<ImFont*, float>> mono_bakes = {{look.mono, look.mono_size}};
        GlyphCapture capture;
        const float step = std::max(1.0f, std::floor(child->InnerClipRect.GetWidth() * 0.5f));
        const float max_scroll = child->ScrollMax.x;
        for (float sx = 0.0f;; sx = std::min(max_scroll, sx + step)) {
            ImGui::SetScrollX(child, sx);
            draw_frame();
            draw_frame();
            inspect_draw_list_quads(child->DrawList, mono_bakes, 0, child->Scroll.x, &capture);
            if (sx >= max_scroll - 0.5f) break;
        }
        CHECK(capture.fallback_quads == 0);
        CHECK(capture.matched_quads > 0);
        ImFontBaked* mono_baked = look.mono->GetFontBaked(look.mono_size);
        REQUIRE(mono_baked != nullptr);
        CHECK(mono_baked->FallbackGlyphIndex == -1);

        const std::vector<std::string> lines = reconstruct_lines(capture.glyphs);
        REQUIRE_FALSE(lines.empty());
        std::string quoted_token;
        for (const std::string& line : lines) {
            for (const std::string& tok : extract_all_quoted_json_after(line, "Python: ")) {
                quoted_token = tok;
                break;
            }
            if (!quoted_token.empty()) break;
        }
        REQUIRE_FALSE(quoted_token.empty());
        CHECK(quoted_token.find("caf\xC3\xA9") != std::string::npos);
        CHECK(quoted_token.find(R"(\\u9879)") != std::string::npos);
        CHECK(quoted_token.find(R"(\u9879\u76ee)") != std::string::npos);
        CHECK(quoted_token.find(R"(\ud83e\uddea)") != std::string::npos);
        CHECK(json::parse(quoted_token).get<std::string>() == raw_path);
    };

    // (a) Wide Tray (1440 x 900) and Tray Details popup (##approval.diff / ##approval.diff.text).
    {
        HeadlessFontScope gui(ImVec2(1440.0f, 900.0f));
        const BlueprintLook look = house_blueprint_look();
        REQUIRE(look.ui != nullptr);
        REQUIRE(look.mono != nullptr);
        ApprovalTray tray;
        tray.start({{}, &r.err, {}});
        const auto draw = [&] {
            tray.frame(r.s.get(), false, r.now += 0.2);
            ImGui::NewFrame();
            tray.draw_strip();
            ImGui::Render();
            gui.complete_textures();
        };
        for (int i = 0; i < 6; ++i) draw();

        ImGuiWindow* strip = ImGui::FindWindowByName("##caliper_approvals");
        REQUIRE(strip != nullptr);
        const std::vector<std::pair<ImFont*, float>> tray_bakes = {
            {look.ui, look.ui_size},
            {look.ui, look.small_size},
            {look.mono, look.mono_size},
        };
        GlyphCapture tray_cap;
        inspect_draw_list_quads(strip->DrawList, tray_bakes, 0, 0.0f, &tray_cap);
        CHECK(tray_cap.fallback_quads == 0);
        CHECK(tray_cap.matched_quads > 0);
        const std::vector<std::string> tray_lines = reconstruct_lines(tray_cap.glyphs);
        std::string tray_short_token;
        bool saw_escaped_what = false;
        for (const std::string& line : tray_lines) {
            if (line.find(R"("caf)" "\xC3\xA9" R"(/\u9879\u76ee/train.py")") != std::string::npos) {
                saw_escaped_what = true;
            }
            for (const std::string& tok : extract_all_quoted_json_after(line, "Python: ")) {
                if (tok.find("/caf\xC3\xA9/") == 1) tray_short_token = tok;
            }
        }
        CHECK(saw_escaped_what);
        REQUIRE_FALSE(tray_short_token.empty());
        CHECK(tray_short_token.find(R"(\\u9879)") != std::string::npos);
        CHECK(tray_short_token.find(R"(\u9879\u76ee)") != std::string::npos);
        CHECK(tray_short_token.find(R"(\ud83e\uddea)") != std::string::npos);
        CHECK(json::parse(tray_short_token).get<std::string>() == short_path);

        // Click Details on Card 0 to open ##approval.diff / ##approval.diff.text.
        const ApprovalLayoutMetrics lm = ApprovalLayoutMetrics::for_text_scale(look.text_scale);
        const WidgetMeasure wm = [&](const std::string& s, WidgetFont f) {
            switch (f) {
                case WidgetFont::label: return card_text_extent(look.ui, look.ui_size, s).x;
                case WidgetFont::key:
                case WidgetFont::mono: return card_text_extent(look.mono, look.mono_size, s).x;
                case WidgetFont::tag:
                    return sternbild::text_tracked_width(look.ui, look.small_size, s.c_str(),
                                                         std::round(look.small_size * 0.08f));
            }
            return 0.0f;
        };
        ApprovalLayoutInput lin = approval_layout_input(*r.cards, 1440.0f, 900.0f);
        lin.max_height = strip->Size.y;
        lin.fill_height = strip->Size.y;
        const ApprovalStripLayout lay = layout_approval_strip(lin, lm, wm);
        REQUIRE(lay.cards.size() >= 2);
        const WidgetRect& diff_btn = lay.cards[0].diff;
        REQUIRE_FALSE(diff_btn.empty());

        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(strip->Pos.x + diff_btn.x + diff_btn.w * 0.5f,
                            strip->Pos.y + diff_btn.y + diff_btn.h * 0.5f);
        draw();
        io.AddMouseButtonEvent(0, true);
        draw();
        io.AddMouseButtonEvent(0, false);
        draw();
        draw();

        REQUIRE(gui.ctx->OpenPopupStack.Size == 1);
        ImGuiWindow* diff_popup = gui.ctx->OpenPopupStack[0].Window;
        REQUIRE(diff_popup != nullptr);
        GlyphCapture diff_header_cap;
        inspect_draw_list_quads(diff_popup->DrawList, tray_bakes, 0, 0.0f, &diff_header_cap);
        CHECK(diff_header_cap.fallback_quads == 0);
        const std::vector<std::string> diff_header_lines = reconstruct_lines(diff_header_cap.glyphs);
        bool saw_diff_what = false;
        for (const std::string& line : diff_header_lines) {
            if (line.find(R"("caf)" "\xC3\xA9" R"(/\u9879\u76ee/train.py")") != std::string::npos) {
                saw_diff_what = true;
            }
        }
        CHECK(saw_diff_what);

        ImGuiWindow* diff_text = find_active_window("##approval.diff.text");
        check_escaped_detail_window(diff_text, look, draw);
        for (const auto& [font, size] : tray_bakes) {
            CHECK(font->GetFontBaked(size)->FallbackGlyphIndex == -1);
        }
        tray.close();
    }

    // (b) Narrow Tray (420 x 900): open +N (##approval.more) and expand Details (##approval.more.detail).
    {
        HeadlessFontScope gui(ImVec2(420.0f, 900.0f));
        const BlueprintLook look = house_blueprint_look();
        ApprovalTray tray;
        tray.start({{}, &r.err, {}});
        const auto draw = [&] {
            tray.frame(r.s.get(), false, r.now += 0.2);
            ImGui::NewFrame();
            tray.draw_strip();
            ImGui::Render();
            gui.complete_textures();
        };
        for (int i = 0; i < 6; ++i) draw();

        ImGuiWindow* strip = ImGui::FindWindowByName("##caliper_approvals");
        REQUIRE(strip != nullptr);
        const ApprovalLayoutMetrics lm = ApprovalLayoutMetrics::for_text_scale(look.text_scale);
        const WidgetMeasure wm = [&](const std::string& s, WidgetFont f) {
            switch (f) {
                case WidgetFont::label: return card_text_extent(look.ui, look.ui_size, s).x;
                case WidgetFont::key:
                case WidgetFont::mono: return card_text_extent(look.mono, look.mono_size, s).x;
                case WidgetFont::tag:
                    return sternbild::text_tracked_width(look.ui, look.small_size, s.c_str(),
                                                         std::round(look.small_size * 0.08f));
            }
            return 0.0f;
        };
        ApprovalLayoutInput lin = approval_layout_input(*r.cards, 420.0f, 900.0f);
        lin.max_height = strip->Size.y;
        lin.fill_height = strip->Size.y;
        const ApprovalStripLayout lay = layout_approval_strip(lin, lm, wm);
        REQUIRE(lay.hidden >= 3);
        REQUIRE_FALSE(lay.more.empty());

        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(strip->Pos.x + lay.more.x + lay.more.w * 0.5f,
                            strip->Pos.y + lay.more.y + lay.more.h * 0.5f);
        draw();
        io.AddMouseButtonEvent(0, true);
        draw();
        io.AddMouseButtonEvent(0, false);
        draw();
        draw();

        REQUIRE(gui.ctx->OpenPopupStack.Size == 1);
        ImGuiWindow* more = gui.ctx->OpenPopupStack[0].Window;
        REQUIRE(more != nullptr);

        const std::vector<std::pair<ImFont*, float>> more_bakes = {
            {look.ui, look.ui_size},
            {look.ui, look.small_size},
            {look.mono, look.mono_size},
        };
        GlyphCapture more_small_cap;
        inspect_draw_list_quads(more->DrawList, more_bakes, 1, 0.0f, &more_small_cap);
        CHECK(more_small_cap.fallback_quads == 0);
        CHECK(more_small_cap.matched_quads > 0);
        std::string more_short_token;
        for (const std::string& line : reconstruct_lines(more_small_cap.glyphs)) {
            for (const std::string& tok : extract_all_quoted_json_after(line, "Python: ")) {
                if (tok.find("/caf\xC3\xA9/") == 1) more_short_token = tok;
            }
        }
        REQUIRE_FALSE(more_short_token.empty());
        CHECK(more_short_token.find(R"(\\u9879)") != std::string::npos);
        CHECK(more_short_token.find(R"(\u9879\u76ee)") != std::string::npos);
        CHECK(more_short_token.find(R"(\ud83e\uddea)") != std::string::npos);
        CHECK(json::parse(more_short_token).get<std::string>() == short_path);

        GlyphCapture more_ui_cap;
        inspect_draw_list_quads(more->DrawList, more_bakes, 0, 0.0f, &more_ui_cap);
        CHECK(more_ui_cap.fallback_quads == 0);
        bool saw_more_what = false;
        for (const std::string& line : reconstruct_lines(more_ui_cap.glyphs)) {
            if (line.find(R"("caf)" "\xC3\xA9" R"(/\u9879\u76ee/train.py")") != std::string::npos) {
                saw_more_what = true;
            }
        }
        CHECK(saw_more_what);

        // Click Details on Card 0 inside +N to open ##approval.more.detail.
        const float s = look.text_scale;
        const float gap = std::round(6.0f * s);
        const float lh = std::round(24.0f * s);
        const float sub_h = std::round(18.0f * s);
        const float bh = std::round(22.0f * s);
        const float row_w = more->WorkRect.Max.x - more->DC.CursorStartPos.x;
        const float bw = std::min(std::round(84.0f * s), std::floor((row_w - 2.0f * gap) / 3.0f));
        const float btn_x = more->WorkRect.Max.x - 2.5f * bw - 2.0f * gap;
        const float btn_y = more->DC.CursorStartPos.y + lh + sub_h * static_cast<float>(card0.body_lines.size()) + bh * 0.5f;
        io.AddMousePosEvent(btn_x, btn_y);
        draw();
        const ImGuiID row0_id = ImHashStr(card0.id.c_str(), 0, more->ID);
        REQUIRE(gui.ctx->HoveredId == ImHashStr("Details", 0, row0_id));
        io.AddMouseButtonEvent(0, true);
        draw();
        io.AddMouseButtonEvent(0, false);
        draw();
        draw();

        ImGuiWindow* more_detail = find_active_window("##approval.more.detail");
        check_escaped_detail_window(more_detail, look, draw);
        for (const auto& [font, size] : more_bakes) {
            CHECK(font->GetFontBaked(size)->FallbackGlyphIndex == -1);
        }
        tray.close();
    }

    // Restore runner.interp to raw_path, approve Card 0, and verify launch receives the exact unescaped path.
    runner.interp = {raw_path, "workspace"};
    REQUIRE(r.cards->approve(card0.id));
    REQUIRE(r.cards->deny(card1.id));
    REQUIRE(r.cards->deny(r.cards->cards()[2].id));
    REQUIRE(r.cards->deny(r.cards->cards()[3].id));
    r.frame();
    REQUIRE(ready(f_raw));
    CHECK(f_raw.get().ok);
    REQUIRE(runner.starts.size() == 1);
    REQUIRE(runner.starts[0].reviewed_interpreter.has_value());
    CHECK(runner.starts[0].reviewed_interpreter->path == raw_path);
    CHECK(f_short.get().error.code == "command.denied");
    CHECK(f_edit1.get().error.code == "command.denied");
    CHECK(f_edit2.get().error.code == "command.denied");
}
