// The start screen's recent projects (src/host/pages/recent_projects.h) and the
// Projects section that lists them (src/host/pages/landing_screen.h): the list
// file, New Project's folder, the workspace at launch, and the rows, search,
// menu, form, folder chooser and empty state as a person uses them, headless
// with no GPU.
#include <doctest/doctest.h>

#include "headless_landing_ui.h"
#include "pages/landing_screen.h"
#include "pages/recent_projects.h"
#include "ui/sternbild_theme.h"

#include <ImGuiFileDialog.h>

#include <atomic>
#include <cmath>
#include <filesystem>
#include <functional>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using caliper_host::RecentProject;
using caliper_host::RecentProjects;

namespace {

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& name) {
        static std::atomic<unsigned long long> seq{0};
#ifdef _WIN32
        const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
        path = fs::temp_directory_path() /
               ("caliper_recent_projects_tests_" + std::to_string(pid) + "_" + std::to_string(++seq) + "_" + name);
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
        // The same folder as the app will name it (macOS's temp folder is a link).
        path = fs::canonical(path);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string str(const std::string& rel) const { return (path / rel).string(); }
};

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

std::vector<std::string> paths_of(const RecentProjects& list) {
    std::vector<std::string> out;
    for (const RecentProject& p : list.projects()) out.push_back(p.path);
    return out;
}

}  // namespace

TEST_CASE("recent projects: an opened folder goes first, once, and the list reads back from its file") {
    TempDir t("order");
    fs::create_directories(t.str("alpha"));
    fs::create_directories(t.str("beta"));
    const std::string file = t.str("data/recent-projects.json");
    RecentProjects list(file);
    REQUIRE(list.load());
    CHECK(list.projects().empty());
    REQUIRE(list.add(t.str("alpha"), 1000));
    REQUIRE(list.add(t.str("beta/"), 2000));   // a trailing separator names the same folder
    REQUIRE(list.add(t.str("alpha"), 3000));   // opened again: first, not twice
    CHECK(paths_of(list) == std::vector<std::string>{t.str("alpha"), t.str("beta")});
    CHECK(list.projects()[0].opened_unix_ms == 3000);

    RecentProjects again(file);
    REQUIRE(again.load());
    CHECK(paths_of(again) == paths_of(list));
    CHECK(again.projects()[1].opened_unix_ms == 2000);
    // One file, in the shape the header documents.
    CHECK(read_file(file).find("\"opened_unix_ms\": 3000") != std::string::npos);
    CHECK_FALSE(fs::exists(file + ".tmp"));
}

TEST_CASE("recent projects: Remove from Recent Projects takes the project off the list and leaves its folder") {
    TempDir t("remove");
    fs::create_directories(t.str("keep"));
    fs::create_directories(t.str("drop"));
    std::ofstream(t.str("drop/notes.txt"), std::ios::binary) << "kept\n";
    RecentProjects list(t.str("recent-projects.json"));
    REQUIRE(list.add(t.str("keep"), 1));
    REQUIRE(list.add(t.str("drop"), 2));
    const uint64_t before = list.revision();
    REQUIRE(list.remove(t.str("drop")));
    CHECK(paths_of(list) == std::vector<std::string>{t.str("keep")});
    CHECK(list.revision() > before);
    CHECK(read_file(t.str("drop/notes.txt")) == "kept\n");
    RecentProjects again(t.str("recent-projects.json"));
    REQUIRE(again.load());
    CHECK(paths_of(again) == std::vector<std::string>{t.str("keep")});
}

TEST_CASE("recent projects: stale instances preserve additions and removals") {
    TempDir t("concurrent");
    const std::string file = t.str("data/recent-projects.json");
    RecentProjects a(file), b(file);
    REQUIRE(a.load());
    REQUIRE(b.load());
    REQUIRE(a.add(t.str("alpha"), 1));
    REQUIRE(b.add(t.str("beta"), 2));
    REQUIRE(a.remove(t.str("beta")));
    REQUIRE(b.add(t.str("gamma"), 3));
    RecentProjects result(file);
    REQUIRE(result.load());
    CHECK(paths_of(result) == std::vector<std::string>{t.str("gamma"), t.str("alpha")});
    CHECK_FALSE(fs::exists(file + ".tmp"));
}

TEST_CASE("recent projects: simultaneous writers keep both entries") {
    TempDir t("parallel");
    const std::string file = t.str("data/recent-projects.json");
    RecentProjects a(file), b(file);
    std::atomic<int> ready{0};
    bool ok_a = false, ok_b = false;
    auto add = [&](RecentProjects& list, const std::string& name, bool& ok) {
        ++ready;
        while (ready.load() != 2) std::this_thread::yield();
        ok = list.add(t.str(name), 1);
    };
    std::thread first(add, std::ref(a), "alpha", std::ref(ok_a));
    std::thread second(add, std::ref(b), "beta", std::ref(ok_b));
    first.join();
    second.join();
    CHECK(ok_a);
    CHECK(ok_b);
    RecentProjects result(file);
    REQUIRE(result.load());
    CHECK(result.projects().size() == 2);
}

TEST_CASE("recent projects: delayed updates preserve the newest opens") {
    TempDir t("delayed");
    const std::string file = t.str("recent-projects.json");
    RecentProjects a(file), b(file);
    REQUIRE(a.add(t.str("newer"), 30));
    REQUIRE(b.add(t.str("older"), 10));
    CHECK(paths_of(b) == std::vector<std::string>{t.str("newer"), t.str("older")});
    REQUIRE(b.add(t.str("newer"), 5));
    REQUIRE(b.projects().size() == 2);
    CHECK(b.projects().front().opened_unix_ms == 30);
    REQUIRE(a.load());
    CHECK(paths_of(a) == paths_of(b));
    CHECK(a.projects().front().opened_unix_ms == 30);
}

#ifndef _WIN32
TEST_CASE("recent projects: a nonblocking update reports an occupied lock") {
    TempDir t("busy");
    const int fd = ::open(t.path.c_str(), O_RDONLY);
    REQUIRE(fd >= 0);
    REQUIRE(::flock(fd, LOCK_EX) == 0);
    RecentProjects list(t.str("recent-projects.json"));
    bool busy = false;
    CHECK_FALSE(list.add(t.str("alpha"), 1, nullptr, &busy));
    CHECK(busy);
    ::flock(fd, LOCK_UN);
    ::close(fd);
    REQUIRE(list.add(t.str("alpha"), 1, nullptr, &busy));
    CHECK_FALSE(busy);
}
#endif

TEST_CASE("recent projects: a missing folder stays on the list, and a file that does not read is an empty list") {
    TempDir t("missing");
    RecentProjects list(t.str("recent-projects.json"));
    REQUIRE(list.add(t.str("gone"), 5));   // never made: the list keeps it, the screen marks it
    RecentProjects again(t.str("recent-projects.json"));
    REQUIRE(again.load());
    CHECK(paths_of(again) == std::vector<std::string>{t.str("gone")});

    std::ofstream(t.str("broken.json")) << "{\"projects\": [{\"path\": 3}]}";
    RecentProjects broken(t.str("broken.json"));
    std::string why;
    CHECK_FALSE(broken.load(&why));
    CHECK(broken.projects().empty());
    CHECK(why.find("broken.json") != std::string::npos);
}

TEST_CASE("launch: the newer of the newest project and the last demo reopens, a missing project leaves the start screen") {
    TempDir t("launch");
    fs::create_directories(t.str("alpha"));
    const std::string demos = t.str("demos"), fallback = t.str("default");
    using caliper_host::LastDemo;
    using caliper_host::launch_choice;
    const std::vector<RecentProject> recent = {{t.str("alpha"), 2000}, {t.str("beta"), 1000}};

    // A workspace that the command line names opens as it is, with the start screen.
    auto c = launch_choice(true, t.str("named"), fallback, recent, LastDemo{"mnist", 9000}, demos);
    CHECK(c.workspace == t.str("named"));
    CHECK_FALSE(c.reopen);
    CHECK(c.missing.empty());

    // Nothing to reopen: the start screen over the default workspace.
    c = launch_choice(false, {}, fallback, {}, LastDemo{}, demos);
    CHECK(c.workspace == fallback);
    CHECK_FALSE(c.reopen);

    // The newest project, newer than the last demo, reopens.
    c = launch_choice(false, {}, fallback, recent, LastDemo{"mnist", 1500}, demos);
    CHECK(c.workspace == t.str("alpha"));
    CHECK(c.reopen);
    CHECK(c.demo.empty());

    // The last demo, newer than the newest project, reopens in its own workspace.
    c = launch_choice(false, {}, fallback, recent, LastDemo{"mnist", 2500}, demos);
    CHECK(c.reopen);
    CHECK(c.demo == "mnist");
    CHECK(fs::path(c.workspace) == fs::path(demos) / "mnist" / "workspace");

    // A newest project whose folder is gone leaves the start screen, with it.
    const std::vector<RecentProject> gone = {{t.str("gone"), 3000}, {t.str("alpha"), 2000}};
    c = launch_choice(false, {}, fallback, gone, LastDemo{"mnist", 1000}, demos);
    CHECK_FALSE(c.reopen);
    CHECK(c.workspace == fallback);
    CHECK(c.missing == t.str("gone"));
}

TEST_CASE("new project: Create makes <location>/<name> and refuses what would touch an existing folder") {
    TempDir t("create");
    std::string folder, why;
    REQUIRE(caliper_host::create_project_folder("Gamma", t.str(""), &folder, &why));
    CHECK(fs::is_directory(folder));
    CHECK(fs::path(folder).filename() == "Gamma");
    CHECK(fs::equivalent(fs::path(folder).parent_path(), t.path));
    CHECK_FALSE(caliper_host::create_project_folder("Gamma", t.str(""), &folder, &why));
    CHECK(why.find("already") != std::string::npos);
    CHECK_FALSE(caliper_host::create_project_folder("a/b", t.str(""), &folder, &why));
    CHECK_FALSE(caliper_host::create_project_folder("..", t.str(""), &folder, &why));
#ifdef _WIN32
    CHECK_FALSE(caliper_host::create_project_folder("D:Example", t.str(""), &folder, &why));
#endif
    CHECK_FALSE(caliper_host::create_project_folder("", t.str(""), &folder, &why));
    CHECK_FALSE(caliper_host::create_project_folder("Delta", t.str("nowhere"), &folder, &why));
    CHECK_FALSE(fs::exists(t.str("nowhere")));
    // The checks alone, which New Project runs before "Save changes?": the path,
    // and no folder yet.
    REQUIRE(caliper_host::check_project_folder("Epsilon", t.str(""), &folder, &why));
    CHECK(fs::path(folder).filename() == "Epsilon");
    CHECK_FALSE(fs::exists(folder));
    CHECK_FALSE(caliper_host::check_project_folder("Gamma", t.str(""), &folder, &why));
    CHECK(why.find("already") != std::string::npos);
}

namespace {

// The Projects section of a landing with three recent projects: the open one,
// another, and one whose folder is gone.
struct ProjectsFixture {
    TempDir t{"landing"};
    std::vector<RecentProject> recent;
    LandingScreen landing;
    LandingScreen::Context ctx;
    std::vector<std::string> opened, removed;
    std::vector<std::pair<std::string, std::string>> created;
    bool create_ok = true;

    ProjectsFixture() {
        fs::create_directories(t.str("alpha"));
        fs::create_directories(t.str("beta"));
        recent = {{t.str("alpha"), 3}, {t.str("beta"), 2}, {t.str("gone"), 1}};
        ctx.renderer_name = "metal";
        ctx.recent = &recent;
        ctx.recent_revision = 1;
        ctx.open_project = t.str("alpha");
        ctx.open_project_folder = [this](const std::string& f) { opened.push_back(f); };
        ctx.remove_recent = [this](const std::string& f) { removed.push_back(f); };
        ctx.new_project = [this](const std::string& name, const std::string& location, std::string* why) {
            created.emplace_back(name, location);
            if (!create_ok) *why = "A folder named " + name + " is already there.";
            return create_ok;
        };
    }
    void draw() { landing.draw(ctx); }
    bool rect(const std::string& name, float r[4]) const { return landing.item_rect(name, r); }
};

// The platform's folder chooser as a test sees it: it keeps each request and
// its answer, and shows nothing.
struct FakeChooser {
    std::vector<caliper_host::FolderRequest> requests;
    std::function<void(const std::string&)> answer;
    caliper_host::FolderChooser chooser() {
        return [this](const caliper_host::FolderRequest& r, std::function<void(const std::string&)> done) {
            requests.push_back(r);
            answer = std::move(done);
        };
    }
};

// ⌘K, which focuses the command line (ImGui swaps Cmd and Ctrl at the event
// level on macOS).
void command_key(HeadlessLandingUi& ui, const std::function<void()>& draw) {
    ImGuiIO& io = ImGui::GetIO();
    const ImGuiKey cmd = io.ConfigMacOSXBehaviors ? ImGuiMod_Super : ImGuiMod_Ctrl;
    io.AddKeyEvent(cmd, true);
    io.AddKeyEvent(ImGuiKey_K, true);
    ui.frame(draw);
    io.AddKeyEvent(ImGuiKey_K, false);
    io.AddKeyEvent(cmd, false);
    ui.frame(draw);
    ui.frame(draw);
}

}  // namespace

TEST_CASE("landing screen: the search and named actions stay clickable when the command bar wraps") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    const LandingScreen::LiveSession live{"live-session", "train.py"};
    int live_clicks = 0, agent_clicks = 0;
    f.ctx.live = &live;
    f.ctx.show_live = [&] { ++live_clicks; };
    f.ctx.agent_settings = [&] { ++agent_clicks; };
    auto draw = [&] { f.draw(); };

    float narrow_width = 0.0f, live_width = 0.0f, agent_width = 0.0f, hint_width = 0.0f;
    ui.frame([&] {
        draw();
        live_width = sternbild::key_button_width("Live Page");
        agent_width = sternbild::key_button_width("Agent");
        const float insets = ImGui::GetIO().DisplaySize.x - sternbild::command_bar_width();
        const float actions_width = live_width + sternbild::metric::gap +
                                    sternbild::key_button_width("Command") + sternbild::metric::pad +
                                    sternbild::key_button_width("Clear") + sternbild::metric::pad + agent_width;
        narrow_width = insets + actions_width - sternbild::metric::pad;
        ImGui::PushFont(sternbild::fonts().mono, sternbild::font_size::mono);
        hint_width = ImGui::CalcTextSize("Search Projects").x;
        ImGui::PopFont();
    });
    float search[4] = {}, session[4] = {}, agent[4] = {};
    REQUIRE(f.rect("command:search", search));
    REQUIRE(f.rect("command:live", session));
    REQUIRE(f.rect("command:agent", agent));
    CHECK(session[1] < search[1] + search[3]);
    CHECK(agent[1] < search[1] + search[3]);

    // The measured width fits the action names individually and needs more
    // than one row for the full group.
    ImGui::GetIO().DisplaySize.x = narrow_width;
    ui.frame(draw);
    REQUIRE(f.rect("command:search", search));
    REQUIRE(f.rect("command:live", session));
    REQUIRE(f.rect("command:agent", agent));
    CHECK(search[2] >= hint_width);
    CHECK(session[2] == live_width);
    CHECK(agent[2] == agent_width);
    CHECK(session[1] >= search[1] + search[3]);
    CHECK(agent[1] >= session[1] + session[3]);

    ui.click_center(search, draw);
    ui.type("beta", draw);
    CHECK(f.landing.command_text() == "beta");
    ui.click_center(session, draw);
    ui.click_center(agent, draw);
    CHECK(live_clicks == 1);
    CHECK(agent_clicks == 1);
}

TEST_CASE("landing screen: Projects lists the recent projects with OPEN and NOT FOUND, and a missing one does not open") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    auto draw = [&] { f.draw(); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    CHECK(f.landing.section() == LandingScreen::Section::projects);
    CHECK(f.landing.recent_rows() == "alpha:OPEN,beta,gone:NOT FOUND");
    CHECK(f.landing.selected_project() == f.t.str("alpha"));   // the open project is selected first

    float r[4] = {};
    REQUIRE(f.rect("recent:gone", r));
    ui.double_click_center(r, draw);
    CHECK(f.landing.selected_project() == f.t.str("gone"));
    CHECK(f.opened.empty());
    // The open project shows its workspace again; the app decides how.
    REQUIRE(f.rect("recent:alpha", r));
    ui.double_click_center(r, draw);
    CHECK(f.opened == std::vector<std::string>{f.t.str("alpha")});
    REQUIRE(f.rect("recent:beta", r));
    ui.double_click_center(r, draw);
    CHECK(f.opened == std::vector<std::string>{f.t.str("alpha"), f.t.str("beta")});
}

TEST_CASE("landing screen: the command line searches the projects as the person types, and Enter opens the match") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    auto draw = [&] { f.draw(); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    command_key(ui, draw);
    ui.type("bet", draw);
    ui.frame(draw);
    CHECK(f.landing.recent_rows() == "beta");
    CHECK(f.landing.command_text() == "bet");
    ui.type("x", draw);
    ui.frame(draw);
    CHECK(f.landing.recent_rows().empty());   // "No projects match" says so in the list
    ImGuiIO& io = ImGui::GetIO();
    io.AddKeyEvent(ImGuiKey_Backspace, true);
    ui.frame(draw);
    io.AddKeyEvent(ImGuiKey_Backspace, false);
    ui.frame(draw);
    CHECK(f.landing.recent_rows() == "beta");
    io.AddKeyEvent(ImGuiKey_Enter, true);
    ui.frame(draw);
    io.AddKeyEvent(ImGuiKey_Enter, false);
    ui.frame(draw);
    CHECK(f.opened == std::vector<std::string>{f.t.str("beta")});
    // The search ends with the opening, so Home shows the whole list.
    ui.frame(draw);
    CHECK(f.landing.command_text().empty());
    CHECK(f.landing.recent_rows() == "alpha:OPEN,beta,gone:NOT FOUND");
}

TEST_CASE("landing screen: a missing project chosen at launch shows selected in Projects") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    f.landing.show_section(LandingScreen::Section::demos);
    f.landing.select_project(f.t.str("gone"));
    auto draw = [&] { f.draw(); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    CHECK(f.landing.section() == LandingScreen::Section::projects);
    CHECK(f.landing.selected_project() == f.t.str("gone"));
    CHECK(f.landing.recent_rows() == "alpha:OPEN,beta,gone:NOT FOUND");
}

TEST_CASE("landing screen: Remove from Recent Projects in a row's menu asks the app to remove that project only") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    auto draw = [&] { f.draw(); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    float r[4] = {};
    REQUIRE(f.rect("recent:beta", r));
    ui.right_click_center(r, draw);
    ui.frame(draw);   // a popup is hidden on its first frame, while it sizes itself
    REQUIRE(f.rect("menu:remove-recent", r));
    ui.click_center(r, draw);
    CHECK(f.removed == std::vector<std::string>{f.t.str("beta")});
    CHECK(f.opened.empty());
    CHECK(fs::is_directory(f.t.str("beta")));
}

// The list's child pushes its own window padding; the row's menu still takes
// the theme's menu padding, as the project tab menu does, so every menu has the
// same space around its items.
TEST_CASE("landing screen: a row's menu has the theme's menu padding") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    auto draw = [&] { f.draw(); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    float r[4] = {};
    REQUIRE(f.rect("recent:beta", r));
    ui.right_click_center(r, draw);
    ui.frame(draw);   // a popup is hidden on its first frame, while it sizes itself
    REQUIRE(f.rect("menu:open", r));
    ImGuiContext& g = *ImGui::GetCurrentContext();
    REQUIRE_FALSE(g.OpenPopupStack.empty());
    const ImGuiWindow* menu = g.OpenPopupStack.back().Window;
    REQUIRE(menu != nullptr);
    CHECK(menu->WindowPadding.x == sternbild::menu_padding().x);
    CHECK(menu->WindowPadding.y == sternbild::menu_padding().y);
}

TEST_CASE("landing screen: with no recent projects Projects is one sentence, New Project and Open Project") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    f.recent.clear();
    f.ctx.recent_revision = 2;
    f.ctx.open_project.clear();
    float open_width = 0.0f;
    auto draw = [&] {
        f.draw();
        ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui);
        open_width = std::ceil(ImGui::CalcTextSize("Open Project").x + 2.0f * sternbild::tokens::space::s2);
        ImGui::PopFont();
    };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    CHECK(f.landing.recent_rows().empty());
    float r[4] = {};
    CHECK(f.rect("empty:sentence", r));
    // New Project and Open Project, as the empty JetBrains Welcome screen
    // offers them; no heading buttons and no list.
    CHECK_FALSE(f.rect("button:new-project", r));
    CHECK_FALSE(f.rect("button:open-project", r));
    CHECK_FALSE(f.rect("button:attach-session", r));
    REQUIRE(f.rect("empty:open-project", r));
    CHECK(r[2] == open_width);
    ui.click_center(r, draw);
    ui.frame(draw);
    CHECK(f.rect("folder-dialog", r));   // no native chooser in this test: the in-app dialog
    REQUIRE(f.landing.choose_folder(f.t.str("beta")));
    ui.frame(draw);
    ui.frame(draw);
    CHECK(f.opened == std::vector<std::string>{f.t.str("beta")});
    REQUIRE(f.rect("empty:new-project", r));
    ui.click_center(r, draw);
    ui.frame(draw);
    CHECK(f.rect("new-project", r));   // its form
}

TEST_CASE("landing screen: a row's menu opens the project, shows it in Finder and removes it from the list, and a "
          "missing project's Open and Show in Finder do nothing") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    std::vector<std::string> shown;
    f.ctx.show_in_finder = [&](const std::string& folder) { shown.push_back(folder); };
    auto draw = [&] { f.draw(); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    float r[4] = {};
    auto menu_item = [&](const std::string& row, const std::string& item) {
        REQUIRE(f.rect("recent:" + row, r));
        ui.right_click_center(r, draw);
        ui.frame(draw);   // a popup is hidden on its first frame, while it sizes itself
        REQUIRE(f.rect(item, r));
        ui.click_center(r, draw);
        ui.frame(draw);
    };
    menu_item("beta", "menu:open");
    CHECK(f.opened == std::vector<std::string>{f.t.str("beta")});
    menu_item("beta", "menu:show-in-finder");
    CHECK(shown == std::vector<std::string>{f.t.str("beta")});
    // A folder that is gone: both items are disabled.
    menu_item("gone", "menu:open");
    menu_item("gone", "menu:show-in-finder");
    CHECK(f.opened == std::vector<std::string>{f.t.str("beta")});
    CHECK(shown == std::vector<std::string>{f.t.str("beta")});
    // Remove from Recent Projects takes the row off the list only.
    menu_item("gone", "menu:remove-recent");
    CHECK(f.removed == std::vector<std::string>{f.t.str("gone")});
    CHECK(fs::is_directory(f.t.str("beta")));
}

TEST_CASE("landing screen: New Project's Create passes the name and the location, and a refusal keeps the form") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    auto draw = [&] { f.draw(); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    float r[4] = {};
    REQUIRE(f.rect("button:new-project", r));
    ui.click_center(r, draw);
    ui.frame(draw);
    REQUIRE(f.rect("new-project", r));
    REQUIRE(f.rect("new-project:name", r));
    ui.click_center(r, draw);
    ui.type("Gamma", draw);
    REQUIRE(f.rect("new-project:location", r));
    ui.click_center(r, draw);
    ui.type(f.t.path.string().c_str(), draw);

    f.create_ok = false;
    REQUIRE(f.rect("new-project:create", r));
    ui.click_center(r, draw);
    REQUIRE(f.created.size() == 1);
    CHECK(f.created[0] == std::make_pair(std::string("Gamma"), f.t.path.string()));
    ui.frame(draw);
    CHECK(f.rect("new-project", r));   // still open, with the reason, which moves Create down

    f.create_ok = true;
    REQUIRE(f.rect("new-project:create", r));
    ui.click_center(r, draw);
    ui.frame(draw);
    CHECK(f.created.size() == 2);
    CHECK_FALSE(f.rect("new-project", r));
}

TEST_CASE("landing screen: Open Project asks the platform's folder chooser, and its folder goes to the app") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    FakeChooser chooser;
    f.ctx.choose_folder = chooser.chooser();
    auto draw = [&] { f.draw(); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    float r[4] = {};
    REQUIRE(f.rect("button:open-project", r));
    ui.click_center(r, draw);
    ui.frame(draw);
    REQUIRE(chooser.requests.size() == 1);
    CHECK(chooser.requests[0].prompt == "Open");
    CHECK_FALSE(f.rect("folder-dialog", r));
    // A second Open Project while the chooser is up asks nothing more.
    REQUIRE(f.rect("button:open-project", r));
    ui.click_center(r, draw);
    CHECK(chooser.requests.size() == 1);
    // Cancel opens nothing.
    chooser.answer("");
    ui.frame(draw);
    ui.frame(draw);
    CHECK_FALSE(f.rect("folder-dialog", r));
    CHECK(f.opened.empty());
    // The next request's folder opens.
    REQUIRE(f.rect("button:open-project", r));
    ui.click_center(r, draw);
    ui.frame(draw);
    REQUIRE(chooser.requests.size() == 2);
    chooser.answer(f.t.str("beta"));
    ui.frame(draw);
    ui.frame(draw);
    CHECK(f.opened == std::vector<std::string>{f.t.str("beta")});
}

TEST_CASE("landing screen: New Project's Browse asks the folder chooser for the location, with New Folder") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    FakeChooser chooser;
    f.ctx.choose_folder = chooser.chooser();
    auto draw = [&] { f.draw(); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    float r[4] = {};
    REQUIRE(f.rect("button:new-project", r));
    ui.click_center(r, draw);
    ui.frame(draw);
    REQUIRE(f.rect("new-project:browse", r));
    ui.click_center(r, draw);
    ui.frame(draw);
    REQUIRE(chooser.requests.size() == 1);
    CHECK(chooser.requests[0].prompt == "Choose");
    CHECK(chooser.requests[0].can_create);
    // The driver's answer, as a hidden app's: the held request takes it.
    REQUIRE(f.landing.choose_folder(f.t.path.string()));
    ui.frame(draw);
    REQUIRE(chooser.requests[0].unavailable);
    chooser.requests[0].unavailable();
    ui.frame(draw);
    CHECK_FALSE(f.rect("folder-dialog", r));
    REQUIRE(f.rect("new-project:name", r));
    ui.click_center(r, draw);
    ui.type("Gamma", draw);
    REQUIRE(f.rect("new-project:create", r));
    ui.click_center(r, draw);
    REQUIRE(f.created.size() == 1);
    CHECK(f.created[0] == std::make_pair(std::string("Gamma"), f.t.path.string()));
    CHECK(f.opened.empty());   // the location is not a project to open
}

TEST_CASE("Landing Screen Folder Chooser Fallback") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    FakeChooser chooser;
    f.ctx.choose_folder = chooser.chooser();
    auto draw = [&] { f.draw(); };
    ui.frame(draw);   // measure the Projects buttons
    ui.frame(draw);   // place the buttons with the measured width
    float r[4] = {};

    auto choose_fallback = [&](const char* key, const std::string& start) {
        REQUIRE(chooser.requests.size() == 1);
        CHECK(chooser.requests[0].start == start);
        REQUIRE(chooser.requests[0].unavailable);
        const auto* parent_modal = ImGui::GetTopMostPopupModal();
        auto* dialog = ImGuiFileDialog::Instance();
        chooser.requests[0].unavailable();
        CHECK_FALSE(dialog->isOpened(key));
        ui.frame(draw);
        REQUIRE(f.rect("folder-dialog", r));
        REQUIRE(dialog->isOpened(key));
        const auto* folder_modal = ImGui::GetTopMostPopupModal();
        REQUIRE(folder_modal != nullptr);
        REQUIRE(folder_modal != parent_modal);
        std::error_code ec;
        CHECK(fs::equivalent(dialog->getCurrentPath(), start, ec));

        REQUIRE(f.landing.choose_folder(f.t.str("beta")));
        ui.frame(draw);
        CHECK_FALSE(dialog->isOpened(key));
        REQUIRE_MESSAGE(ImGui::GetTopMostPopupModal() == parent_modal,
                        "The folder chooser popup must close after folder selection.");
    };

    SUBCASE("Open Project") {
        REQUIRE(f.rect("button:open-project", r));
        ui.click_center(r, draw);
        ui.frame(draw);   // submit the Open Project request after the button click
        choose_fallback("open_project", f.t.path.string());
        CHECK(f.opened == std::vector<std::string>{f.t.str("beta")});
    }
    SUBCASE("New Project Location") {
        REQUIRE(f.rect("button:new-project", r));
        ui.click_center(r, draw);
        ui.frame(draw);   // place the New Project popup after ImGui measures it
        REQUIRE(f.rect("new-project:location", r));
        ui.click_center(r, draw);
        const std::string start = f.t.str("alpha");
        ui.type(start.c_str(), draw);
        REQUIRE(f.rect("new-project:browse", r));
        ui.click_center(r, draw);
        choose_fallback("location", start);

        REQUIRE(f.rect("new-project:name", r));
        ui.click_center(r, draw);
        ui.type("Gamma", draw);
        REQUIRE(f.rect("new-project:create", r));
        ui.click_center(r, draw);
        REQUIRE(f.created.size() == 1);
        CHECK(f.created.front().first == "Gamma");
        CHECK(f.created.front().second == f.t.str("beta"));
        CHECK(f.opened.empty());
    }
}

TEST_CASE("landing screen: without a native chooser Open Project opens the in-app folder dialog, and its folder goes to the app") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    auto draw = [&] { f.draw(); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    CHECK_FALSE(f.landing.choose_folder(f.t.str("beta")));   // no dialog yet
    float r[4] = {};
    REQUIRE(f.rect("button:open-project", r));
    ui.click_center(r, draw);
    ui.frame(draw);
    REQUIRE(f.rect("folder-dialog", r));
    REQUIRE(f.landing.choose_folder(f.t.str("beta")));
    ui.frame(draw);
    ui.frame(draw);
    CHECK(f.opened == std::vector<std::string>{f.t.str("beta")});
    CHECK_FALSE(f.rect("folder-dialog", r));
}

TEST_CASE("landing screen: the rail's sections show Demos, Instruments and Sessions, and Cmd-1 returns to Projects") {
    HeadlessLandingUi ui;
    ProjectsFixture f;
    auto draw = [&] { f.draw(); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    float r[4] = {};
    for (const auto& [id, section] : {std::make_pair("demos", LandingScreen::Section::demos),
                                      std::make_pair("instruments", LandingScreen::Section::instruments),
                                      std::make_pair("sessions", LandingScreen::Section::sessions)}) {
        REQUIRE(f.rect(std::string("section:") + id, r));
        ui.click_center(r, draw);
        CHECK(f.landing.section() == section);
    }
    // ⌘ on macOS: ImGui swaps Cmd and Ctrl at the event level there.
    ImGuiIO& io = ImGui::GetIO();
    const ImGuiKey cmd = io.ConfigMacOSXBehaviors ? ImGuiMod_Super : ImGuiMod_Ctrl;
    io.AddKeyEvent(cmd, true);
    io.AddKeyEvent(ImGuiKey_1, true);
    ui.frame(draw);
    io.AddKeyEvent(ImGuiKey_1, false);
    io.AddKeyEvent(cmd, false);
    ui.frame(draw);
    CHECK(f.landing.section() == LandingScreen::Section::projects);
}

TEST_CASE("landing screen: the start screen uses the shared accent roles and restores the caller's roles") {
    const auto check_shared_roles = [](const sternbild::AccentRoles& roles) {
        CHECK(roles.focus == sternbild::col::focus_indicator);
        CHECK(roles.key == sternbild::col::secondary);
        CHECK(roles.mark == sternbild::col::selection_mark);
    };
    check_shared_roles(sternbild::kHouseAccent);
    check_shared_roles(sternbild::kCaliperAccent);
    check_shared_roles(sternbild::accent());

    HeadlessLandingUi ui;
    ProjectsFixture f;
    int draws = 0;
    f.ctx.after_bars = [&] {
        check_shared_roles(sternbild::accent());
        ++draws;
    };

    // Both overrides differ from the defaults, so a reset to the house roles cannot pass for a restore.
    constexpr sternbild::AccentRoles caller{sternbild::col::primary_action, sternbild::col::parchment,
                                           sternbild::col::faint};
    constexpr sternbild::AccentRoles nested{sternbild::col::parchment, sternbild::col::faint,
                                           sternbild::col::primary_action};
    const auto check_active_roles = [](const sternbild::AccentRoles& expected) {
        CHECK(sternbild::accent().focus == expected.focus);
        CHECK(sternbild::accent().key == expected.key);
        CHECK(sternbild::accent().mark == expected.mark);
    };
    {
        const sternbild::AccentScope outer(caller);
        check_active_roles(caller);
        {
            const sternbild::AccentScope inner(nested);
            check_active_roles(nested);
        }
        check_active_roles(caller);
        for (int i = 0; i < 2; ++i) {
            ui.frame([&] { f.draw(); });
            CHECK(draws == i + 1);
            check_active_roles(caller);
        }
    }
    check_shared_roles(sternbild::accent());
}

// The rail shows the release version from registry/versions.toml, not the host
// compatibility version that a manifest's min_host checks (VS Code shows its
// product version while extensions check a separate engines.vscode range).
TEST_CASE("landing screen: the rail shows the product version from the registry") {
    LandingScreen::Context ctx;
    CHECK(std::string(ctx.version) == CALIPER_VERSION_PRODUCT);
}
