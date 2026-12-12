// What instrument.save writes is what the loader accepts: an instrument is built and
// saved through a builder Session over a temporary workspace
// (design/builder-session.md), and the loader, told the workspace, lists it
// as a Ready kind = "blueprint" instrument, validates it in full and reads back the same blueprint
// (src/host/instrument_blueprint.h). Built with CALIPER_WITH_BUILDER only.
#include <doctest/doctest.h>
#include "demo_workspace.h"
#include "instrument_loader.h"
#include "instrument_blueprint.h"
#include "test_temp.h"
#include <caliper_builder/commands/command.h>
#include <caliper_builder/session/session.h>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
namespace fs = std::filesystem;
using nlohmann::json;
using namespace caliper_host;

namespace {

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& name)
        : path(caliper_test::unique_temp_path("caliper-blueprint-session-" + name)) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

json run(caliper_builder::Session& s, const std::string& name, json args = json::object(),
         const std::string& preview = {}) {
    caliper_builder::CommandInvocation inv;
    inv.name = name;
    inv.args = std::move(args);
    inv.origin = caliper_builder::CommandOrigin::ui;
    inv.preview = preview;
    auto r = s.invoke(std::move(inv));
    INFO(name << ": " << r.error.code << " at " << r.error.where << ": " << r.error.message);
    REQUIRE(r.ok);
    return r.result;
}

int entry_of(const InstrumentLoader& L, const std::string& id) {
    for (int i = 0; i < L.count(); i++)
        if (L.at(i).manifest.id == id) return i;
    return -1;
}

} // namespace

TEST_CASE("a restored instrument adopts only a verified bundled replacement") {
    TempDir t("bundled-refresh");
    const auto demos = (t.path / "demos").string();
    const auto source = t.path / "bundle";
    const auto rel = fs::path("instruments/meter/meter.blueprint.toml");
    auto blueprint_text = [](const std::string& title) {
        return "# Bundled file\ncaliper_blueprint = 4\n[instrument]\ntitle = '" + title + "'\n";
    };
    fs::create_directories((source / rel).parent_path());
    std::ofstream(source / "demo.toml") << "caliper_demo = 1\n";
    std::ofstream(source / rel.parent_path() / "meter.caliper.toml")
        << "[instrument]\nid = 'test.meter'\nname = 'Meter'\nversion = '1.0.0'\n"
           "kind = 'blueprint'\nblueprint = 'meter.blueprint.toml'\n";
    std::ofstream(source / rel) << blueprint_text("Original");
    BuiltInDemo demo;
    demo.id = "meter";
    demo.source_dir = source.string();
    std::string workspace, error;
    auto publish = [&] {
        REQUIRE_MESSAGE(materialize_demo_workspace(demo, demos, &workspace, &error), error);
    };
    publish();
    auto open = [&] {
        auto opened = caliper_builder::Session::open(workspace);
        REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
        REQUIRE(opened.session);
        return std::move(opened.session);
    };
    auto session = open();
    run(*session, "blueprint.new", {{"title", "Previous document"}});
    run(*session, "instrument.open", {{"id", "meter"}});
    REQUIRE_FALSE(session->open_blueprint()->dirty);
    const auto before = session->registry().history_snapshot();

    bool updated = false;
    bool dirty = true;
    bool staged = false;
    bool redo_edit = false;
    bool has_preview = false;
    std::string instrument = "meter";
    std::string title = "Original";
    SUBCASE("two updates and another launch preserve the document identity and undo and redo") {
        session.reset();
        std::ofstream(source / rel) << blueprint_text("Intermediate");
        publish();
        std::ofstream(source / rel) << blueprint_text("Updated");
        publish();
        publish();
        updated = true;
        dirty = false;
        title = "Updated";
    }
    SUBCASE("a draft stays open") {
        run(*session, "blueprint.set_text", {{"text", blueprint_text("Draft")}});
        title = "Draft";
    }
    SUBCASE("an undone edit stays available for redo") {
        run(*session, "blueprint.set_text", {{"text", blueprint_text("Redone draft")}});
        run(*session, "history.undo");
        REQUIRE_FALSE(session->open_blueprint()->dirty);
        redo_edit = true;
    }
    SUBCASE("a staged draft keeps the visible blueprint") {
        run(*session, "blueprint.set_text", {{"text", blueprint_text("Staged draft")}, {"staged", true}});
        REQUIRE(session->open_blueprint_staged());
        staged = true;
        title = "Staged draft";
    }
    SUBCASE("a saved copy stays open") {
        run(*session, "instrument.copy", {{"from", "meter"}, {"id", "my_meter"}});
        run(*session, "instrument.open", {{"id", "my_meter"}});
        instrument = "my_meter";
        dirty = false;
    }
    SUBCASE("an open preview keeps its base and edits") {
        run(*session, "preview.begin", {{"id", "work"}});
        run(*session, "panel.create", {{"id", "note"}, {"primitive", "text"}, {"options", {{"text", "Note"}}}}, "work");
        has_preview = true;
    }
    SUBCASE("an external edit after a verified update stays an external edit") {
        session.reset();
        std::ofstream(source / rel) << blueprint_text("Updated");
        publish();
        std::ofstream(fs::path(workspace) / rel) << blueprint_text("External edit");
        updated = true;
    }
    SUBCASE("a checkpoint of different bytes cannot adopt a verified replacement") {
        std::ofstream(fs::path(workspace) / rel) << blueprint_text("External baseline");
        run(*session, "instrument.open", {{"id", "meter"}});
        REQUIRE_FALSE(session->open_blueprint()->dirty);
        std::ofstream(fs::path(workspace) / rel) << blueprint_text("Original");
        title = "External baseline";
    }
    SUBCASE("new bytes left by an interrupted update do not prove the old draft was stock") {
        std::ofstream(fs::path(workspace) / rel) << blueprint_text("Updated");
    }
    SUBCASE("an update skips a locally changed file") {
        std::ofstream(fs::path(workspace) / rel) << blueprint_text("External edit");
    }
    session.reset();
    if (!updated) {
        std::ofstream(source / rel) << blueprint_text("Updated");
        publish();
    }
    session = open();
    const auto restored = session->open_blueprint();
    REQUIRE(restored);
    CHECK(restored->id == instrument);
    CHECK(restored->dirty == dirty);
    CHECK(restored->blueprint.instrument.title == title);
    CHECK(session->open_blueprint_staged() == staged);
    if (staged) CHECK(session->displayed_open_blueprint()->blueprint.instrument.title == "Original");
    if (redo_edit) {
        run(*session, "history.redo");
        CHECK(session->open_blueprint()->blueprint.instrument.title == "Redone draft");
        CHECK(session->open_blueprint()->dirty);
    }
    if (has_preview) {
        const auto preview = session->preview("work");
        REQUIRE(preview.error.ok());
        CHECK(preview.blueprint.blueprint.instrument.title == "Original");
        CHECK(preview.blueprint.blueprint.find_panel("note"));
        CHECK(preview.edits == 1);
    }
    if (title == "Updated") {
        const auto after = session->registry().history_snapshot();
        REQUIRE(after.can_undo());
        CHECK(after.undo_stack().back().id == before.undo_stack().back().id);
        CHECK(after.undo_stack().size() == before.undo_stack().size());
        CHECK(session->displayed_open_blueprint()->text == restored->text);
        run(*session, "history.undo");
        CHECK(session->open_blueprint()->blueprint.instrument.title == "Previous document");
        run(*session, "history.redo");
        CHECK(session->open_blueprint()->text == restored->text);
        CHECK_FALSE(session->open_blueprint()->dirty);
    }
}

TEST_CASE("a demo update preserves the local piece version and the hash pin of a saved copy") {
    TempDir t("demo-update");
    BuiltInDemo demo;
    demo.id = "mnist";
    demo.source_dir = (fs::path(CALIPER_TEST_SOURCE_ROOT) / "examples/mnist").string();
    const auto demos = (t.path / "demos").string();
    std::string ws, error;
    REQUIRE_MESSAGE(materialize_demo_workspace(demo, demos, &ws, &error), error);
    const auto bundle = t.path / "new-bundle";
    fs::copy(ws, bundle, fs::copy_options::recursive);
    demo.source_dir = bundle.string();
    auto local = caliper_builder::Session::open(ws);
    REQUIRE(local.session);
    auto& s = *local.session;
    run(s, "instrument.copy", {{"from", "digit_occlusion"}, {"id", "tour_copy"}});
    run(s, "instrument.open", {{"id", "tour_copy"}});
    const auto original = s.open_blueprint();
    REQUIRE(original);
    const auto* scores = original->blueprint.find_program("probe_scores_ui");
    REQUIRE(scores);
    REQUIRE(scores->piece);
    const auto base_version = scores->piece->version;
    json pin{{"name", "mnist_probe_scores"}, {"version", base_version}, {"from", "workspace"}};
    auto piece = run(s, "piece.show", pin).at("piece");
    piece.erase("hash");
    piece.erase("version");
    piece["description"] = "Local version";
    const auto update = run(s, "piece.update", {{"piece", piece}, {"base_version", base_version}});
    const auto local_hash = update.at("hash").get<std::string>();
    const auto new_version = update.at("version").get<int>();
    run(s, "instrument.save", {{"id", "tour_copy"}, {"overwrite", true}});

    auto incoming = caliper_builder::Session::open(bundle.string());
    REQUIRE(incoming.session);
    piece["description"] = "Bundled version";
    const auto incoming_update = run(*incoming.session, "piece.update", {{"piece", piece}});
    REQUIRE(incoming_update.at("hash").get<std::string>() != local_hash);
    const std::string piece_dir = "pieces/mnist_probe_scores/" + std::to_string(new_version);
    std::ofstream(bundle / piece_dir / "NOTICE.txt") << "Bundled addition\n";
    std::vector<std::string> skipped;
    REQUIRE_MESSAGE(materialize_demo_workspace(demo, demos, &ws, &error,
                    [&](const std::string& path) { skipped.push_back(path); }), error);
    CHECK(skipped == std::vector<std::string>{piece_dir});
    CHECK_FALSE(fs::exists(fs::path(ws) / piece_dir / "NOTICE.txt"));
    run(s, "instrument.open", {{"id", "tour_copy"}});
    const auto open = s.open_blueprint();
    REQUIRE(open);
    const auto* program = open->blueprint.find_program("probe_scores_ui");
    REQUIRE(program);
    REQUIRE(program->piece);
    CHECK(program->piece->hash == local_hash);
    CHECK(program->piece->version == new_version);
    pin["version"] = new_version;
    const auto shown = run(s, "piece.show", pin);
    CHECK(shown.at("piece").at("hash").get<std::string>() == local_hash);
}

TEST_CASE("instrument.save writes what the loader lists, validates and reads back") {
    TempDir t("round-trip");
    const fs::path ws = t.path / "workspace";
    fs::create_directories(ws / "data");
    std::ofstream(ws / "data" / "metrics.csv") << "step,loss\n0,1.0\n1,0.5\n2,0.25\n";

    auto opened = caliper_builder::Session::open(ws.string());
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.code << ": " << opened.error.message);
    caliper_builder::Session& s = *opened.session;
    run(s, "data.import", {{"paths", {"data/metrics.csv"}}});
    run(s, "blueprint.new", {{"title", "Loss view"}, {"description", "Loss over steps."}});
    run(s, "source.add", {{"id", "m"}, {"catalog", "table:metrics"}});
    run(s, "panel.create", {{"id", "p"}, {"primitive", "series"}, {"bind", {{"x", "m.step"}, {"y", "m.loss"}}}});
    run(s, "instrument.save", {{"id", "loss_view"}});
    // A copy under a second id, and a library instrument's files dropped into
    // the workspace's folder beside them, which the loader must refuse.
    run(s, "instrument.save", {{"id", "copy"}});
    std::ofstream(ws / "instruments" / "intruder.caliper.toml")
        << "[instrument]\nid=\"local.intruder\"\nname=\"I\"\nversion=\"0.1.0\"\n[compat]\nabi_epoch=4\n";
    const caliper_builder::blueprint::Blueprint saved = s.open_blueprint()->blueprint;
    opened.session.reset();

    InstrumentLoader L(host_caps(), (t.path / "data").string());
    L.set_workspace(ws.string());
    L.scan(instrument_search_dirs({}, nullptr, "", "", ws.string()));
    REQUIRE(L.count() == 3);

    // The workspace id loss_view is the manifest id local.loss-view.
    const int i = entry_of(L, "local.loss-view");
    REQUIRE(i >= 0);
    const InstrumentEntry& a = L.at(i);
    CHECK(a.manifest.kind == InstrumentKind::Blueprint);
    CHECK(a.status == InstrumentStatus::Ready);
    CHECK(a.status_text.empty());
    CHECK(a.manifest.name == "Loss view");
    CHECK(a.manifest.version == "0.1.0");
    CHECK(a.manifest.summary == "Loss over steps.");
    CHECK(fs::path(a.folder) == ws / "instruments" / "loss_view");
    CHECK(fs::path(a.blueprint_path) == ws / "instruments" / "loss_view" / "loss_view.blueprint.toml");

    std::vector<BlueprintDiagnostic> found;
    CHECK(L.check_blueprint(i, &found));
    for (const BlueprintDiagnostic& d : found) CHECK_FALSE(d.error);
    const BlueprintFile file = read_blueprint_file(a.blueprint_path);
    REQUIRE(file.ok);
    CHECK(file.blueprint == saved);
    CHECK(file.reason.empty());

    const int copy = entry_of(L, "local.copy");
    REQUIRE(copy >= 0);
    CHECK(L.at(copy).status == InstrumentStatus::Ready);
    CHECK(L.check_blueprint(copy));
    const BlueprintFile copy_file = read_blueprint_file(L.at(copy).blueprint_path);
    REQUIRE(copy_file.ok);
    CHECK(copy_file.blueprint == saved);

    const int intruder = entry_of(L, "local.intruder");
    REQUIRE(intruder >= 0);
    CHECK(L.at(intruder).status == InstrumentStatus::Refused);
    CHECK(L.at(intruder).status_text == workspace_library_reason());

    // Launching opens nothing: the page belongs to the app.
    CHECK_FALSE(L.launch(i, CaliperHost{}));
    CHECK(L.at(i).status == InstrumentStatus::Ready);
    CHECK(L.at(i).status_text == kBlueprintPageUnavailable);
}

TEST_CASE("rescan_workspace lists an instrument saved after the scan, at the workspace's place, and drops a deleted one") {
    TempDir t("rescan");
    const fs::path ws = t.path / "workspace";
    const fs::path user = t.path / "user";
    fs::create_directories(user);
    auto opened = caliper_builder::Session::open(ws.string());
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    caliper_builder::Session& s = *opened.session;
    run(s, "blueprint.new", {{"title", "First"}});
    run(s, "panel.create", {{"id", "t"}, {"primitive", "text"}, {"options", {{"text", "one"}}}});
    run(s, "instrument.save");

    InstrumentLoader L(host_caps(), (t.path / "data").string());
    // Without a workspace there is nothing to list again.
    CHECK(L.rescan_workspace() == 0);
    L.set_workspace(ws.string());
    L.scan(instrument_search_dirs({}, nullptr, user.string(), "", ws.string()));
    REQUIRE(L.count() == 1);
    // A kind = "blueprint" instrument the app marked Active is listed again as Ready.
    L.at(0).status = InstrumentStatus::Active;

    // A second instrument saved during the session appears without a new scan;
    // the first is not listed twice.
    run(s, "blueprint.new", {{"title", "Second"}});
    run(s, "panel.create", {{"id", "t"}, {"primitive", "text"}, {"options", {{"text", "two"}}}});
    run(s, "instrument.save");
    CHECK(L.rescan_workspace() == 2);
    REQUIRE(L.count() == 2);
    REQUIRE(entry_of(L, "local.first") >= 0);
    REQUIRE(entry_of(L, "local.second") >= 0);
    CHECK(L.at(entry_of(L, "local.first")).status == InstrumentStatus::Ready);
    CHECK(L.at(entry_of(L, "local.second")).status == InstrumentStatus::Ready);

    // A copy of the same id in the user folder, which comes after the
    // workspace in the search order, stays shadowed after a rescan.
    fs::create_directories(user / "second");
    fs::copy_file(ws / "instruments" / "second" / "second.blueprint.toml", user / "second" / "second.blueprint.toml");
    fs::copy_file(ws / "instruments" / "second" / "second.caliper.toml", user / "second" / "second.caliper.toml");
    InstrumentLoader M(host_caps(), (t.path / "data").string());
    M.set_workspace(ws.string());
    M.scan(instrument_search_dirs({}, nullptr, user.string(), "", ws.string()));
    REQUIRE(M.count() == 3);
    CHECK(M.rescan_workspace() == 2);
    REQUIRE(M.count() == 3);
    const int chosen = M.find("local.second");
    REQUIRE(chosen >= 0);
    CHECK(fs::path(M.at(chosen).folder).parent_path() == ws / "instruments");
    int shadowed = 0;
    for (int i = 0; i < M.count(); i++) shadowed += M.at(i).status == InstrumentStatus::Shadowed;
    CHECK(shadowed == 1);

    // A deleted instrument goes.
    fs::remove_all(ws / "instruments" / "first");
    CHECK(L.rescan_workspace() == 1);
    CHECK(L.count() == 1);
    CHECK(entry_of(L, "local.first") < 0);
}
