// Tests of Session's handlers through the command registry: the catalog and
// data commands, the loader commands with their undo and the path rules for
// each origin, the open blueprint with dry runs, diffs, undo and merging, the
// instrument files and the approval policy, the SessionHost binding, and the
// failure paths of each.
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/history.h>

#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/commands/sha256.h>
#include <caliper_builder/session/blueprint_edit.h>
#include <caliper_builder/blueprint/format.h>

#include <doctest/doctest.h>

#include <chrono>
#include <set>
#include <thread>

#include "../../../caliper_versions.gen.h"
#include "helpers.h"

#ifdef __APPLE__
#include <sys/stat.h>
#endif

using namespace caliper_builder;
using namespace session_test;
using nlohmann::json;

namespace {

const CommandOrigin kUi = CommandOrigin::ui;
const CommandOrigin kMcp = CommandOrigin::mcp;
const CommandOrigin kAgent = CommandOrigin::agent;
CommandOrigin kApi() { return CommandOrigin::api; }

// A workspace with a CSV file inside it and one outside it.
struct Fixture {
    std::string root;
    std::string ws;
    std::string outside;
    std::unique_ptr<Session> s;

    explicit Fixture(const std::string& name) {
        root = fresh_dir(name);
        ws = root + "/workspace";
        outside = root + "/outside";
        write_text(ws + "/data/metrics.csv", "step,loss\n0,1.0\n1,0.5\n2,0.25\n3,nan\n");
        write_text(outside + "/other.csv", "a,b\n1,2\n3,4\n");
        write_safetensors_f32(ws + "/data/heat.safetensors", "w", {2, 3}, {1, 2, 3, 4, 5, 6});
        s = open_session(ws);
    }

    void reopen(SessionOptions options = {}) {
        s.reset();
        s = open_session(ws, std::move(options));
    }
};

class FakeHost : public SessionHost {
public:
    int renders = 0;
    PanelData last;
    CommandOutput app_info() override {
        return CommandOutput::ok({{"abi_epoch", caliper_versions::kAbiEpoch},
                                  {"host", "0.0.0-test"},
                                  {"libtorch", nullptr},
                                  {"sdk", nullptr},
                                  {"services", json::array()},
                                  {"ui_stack", nullptr},
                                  {"version", "0.0.0-test"}});
    }
    CommandOutput app_instruments() override { return CommandOutput::ok({{"instruments", json::array()}}); }
    CommandOutput app_launch(const std::string& id) override {
        if (id != "com.example.viewer") return CommandOutput::fail(Error("app.instrument_not_found", "No such instrument."));
        return CommandOutput::ok({{"already_open", false}, {"id", id}, {"status", "ACTIVE"}, {"version", "0.1.0"}});
    }
    CommandOutput render_panel(const blueprint::Blueprint&, const PanelData& data, int width, int height) override {
        ++renders;
        last = data;
        return CommandOutput::ok({{"png_base64", "iVBORw0KGgo="}, {"width", width}, {"height", height}});
    }
    CommandOutput capture_frame() override {
        return CommandOutput::fail(Error("capture.unavailable", "The fake host draws no frame."));
    }
};

}  // namespace

TEST_CASE("opening a workspace makes its folders, binds every windowless command and leaves the app's unbound") {
    Fixture f("open");
    auto second = Session::open(f.ws + "/.");
    CHECK_FALSE(second.session);
    CHECK(second.error.code == caliper_codes::kSessionStateOwned);
    for (const char* dir : {"loaders", "instruments", "journal", "tensors"}) CHECK(fs::is_directory(f.ws + "/" + dir));
    CHECK(fs::exists(f.ws + "/workspace.duckdb"));
    CHECK(f.s->registry().descriptors().size() == command_table().size() + 1);
    CHECK(f.s->registry().is_bound("provenance.approve"));
    CHECK(find_command_descriptor("provenance.approve") == nullptr);
    const auto prov = f.s->registry().descriptor("provenance.approve");
    REQUIRE(prov.has_value());
    CHECK_FALSE(prov->agents);
    CHECK(prov->brief.find("piece or program") != std::string::npos);
    for (const auto& d : command_table()) {
        CAPTURE(d.name);
        const bool app = std::find(session_host_commands().begin(), session_host_commands().end(), d.name) !=
                         session_host_commands().end();
        CHECK(f.s->registry().is_bound(d.name) == !app);
    }
    CHECK(err(*f.s, "app.info") == "command.not_bound");
    // A first look with no blueprint open is a plain read, not a failure.
    CHECK(ok(*f.s, "blueprint.get") == json({{"open", false}}));
    CHECK(err(*f.s, "source.add", {{"id", "a"}, {"sql", "SELECT 1"}}) == "blueprint.no_open_blueprint");
    CHECK(err(*f.s, "instrument.save") == "blueprint.no_open_blueprint");
    CHECK(!f.s->open_blueprint());
}

TEST_CASE("a raw ring keeps the depth that a saved instrument asks for while another instrument is open") {
    // Rule G3. Kept Frames asks for 200 steps of live:probe.logits. The person shows another
    // instrument while the run passes the default depth of a raw ring (kDefaultLiveDepth, 64), then
    // opens Kept Frames: it holds every step from the first, also after a switch away and back.
    const std::string ws = fresh_dir("session-saved-depths");
    auto value = [](int step) {
        TensorResult r = TensorData::allocate(DType::f32, {2});
        REQUIRE(r.error.ok());
        auto* p = reinterpret_cast<float*>(r.tensor.mutable_data());
        p[0] = p[1] = float(step);
        return r.tensor;
    };
    auto run = [&](Session& s, int first, int last) {
        for (int step = first; step <= last; ++step) s.history().append_view("live:probe.logits", step, value(step));
    };
    {
        // The depth follows a save of the instrument.
        auto s = open_session(ws);
        ok(*s, "blueprint.new", {{"title", "Other"}});
        ok(*s, "source.add", {{"id", "accuracy"}, {"catalog", "live:accuracy"}});
        ok(*s, "instrument.save", {{"id", "other"}});
        ok(*s, "blueprint.new", {{"title", "Kept Frames"}});
        ok(*s, "source.add", {{"id", "logits"}, {"catalog", "live:probe.logits"}, {"history", 200}});
        ok(*s, "instrument.save", {{"id", "kept_frames"}});
        ok(*s, "instrument.open", {{"id", "other"}});
        run(*s, 1, 150);
        ok(*s, "instrument.open", {{"id", "kept_frames"}});
        CHECK(s->history().window("logits", 0, 150).size() == 150);
    }
    // A session that opens the workspace takes the depth from the saved instruments before a run attaches.
    auto s = open_session(ws);
    ok(*s, "instrument.open", {{"id", "other"}});
    run(*s, 1, 150);
    ok(*s, "instrument.open", {{"id", "kept_frames"}});
    auto kept = s->history().window("logits", 0, 150);
    REQUIRE(kept.size() == 150);
    CHECK(kept.front().first == 1);
    ok(*s, "instrument.open", {{"id", "other"}});
    run(*s, 151, 180);
    ok(*s, "instrument.open", {{"id", "kept_frames"}});
    kept = s->history().window("logits", 0, 180);
    REQUIRE(kept.size() == 180);
    CHECK(kept.front().first == 1);
    CHECK(kept.back().first == 180);
}

TEST_CASE("data.import refuses an outside path from an agent and grants it from the person") {
    Fixture f("import");
    const json from_agent = ok(*f.s, "data.import", {{"paths", {f.outside + "/other.csv", "data/metrics.csv"}}}, kMcp);
    REQUIRE(from_agent["refused"].size() == 1);
    CHECK(from_agent["refused"][0]["code"] == "loader.path_refused");
    REQUIRE(from_agent["loaders"].size() == 1);
    CHECK(from_agent["loaders"][0]["id"] == "metrics");
    CHECK(from_agent["loaders"][0]["reader"] == "csv");
    CHECK(from_agent["loaders"][0]["ran"] == true);
    CHECK(from_agent["loaders"][0]["outputs"] == json{"table:metrics"});
    CHECK(f.s->store().granted_files().empty());

    const json from_ui = ok(*f.s, "data.import", {{"paths", {f.outside + "/other.csv", "data/missing.csv"}}, {"run", false}}, kUi);
    REQUIRE(from_ui["loaders"].size() == 1);
    CHECK(from_ui["loaders"][0]["ran"] == false);
    CHECK(from_ui["refused"][0]["code"] == "loader.io");
    CHECK(f.s->store().granted_files().size() == 1);

    // Pickles are refused one by one, and the rest goes on.
    write_text(f.ws + "/data/model.pkl", "not really a pickle");
    const json mixed = ok(*f.s, "data.import", {{"paths", {"data/model.pkl", "data/heat.safetensors"}}}, kAgent);
    CHECK(mixed["refused"][0]["code"] == "loader.pickle_refused");
    CHECK(mixed["loaders"][0]["outputs"] == json{"tensor:heat_w"});

    // Undo deletes the loaders of the last import; redo makes them again.
    ok(*f.s, "history.undo");
    CHECK(err(*f.s, "loader.describe", {{"id", "heat"}}) == "loader.not_found");
    CHECK(err(*f.s, "catalog.describe", {{"id", "tensor:heat_w"}}) == "catalog.not_found");
    ok(*f.s, "history.redo");
    CHECK(ok(*f.s, "loader.describe", {{"id", "heat"}})["status"] == "ok");
}

TEST_CASE("the catalog and data commands read the loader outputs") {
    Fixture f("catalog");
    ok(*f.s, "data.import", {{"paths", {"data/metrics.csv", "data/heat.safetensors"}}});
    const json all = ok(*f.s, "catalog.list");
    REQUIRE(all["entries"].size() == 2);
    CHECK(all["entries"][0]["id"] == "table:metrics");
    CHECK(all["entries"][1]["id"] == "tensor:heat_w");
    CHECK(ok(*f.s, "catalog.list", {{"kind", "tensor"}})["entries"].size() == 1);
    CHECK(ok(*f.s, "catalog.list", {{"kind", "live"}})["entries"].empty());
    const json limited = ok(*f.s, "catalog.list", {{"limit", 1}});
    CHECK(limited["entries"].size() == 1);
    CHECK(limited["truncated"] == true);
    CHECK(ok(*f.s, "catalog.list", {{"prefix", "heat"}})["entries"].size() == 1);

    const json table = ok(*f.s, "catalog.describe", {{"id", "table:metrics"}})["entry"];
    CHECK(table["rows"] == 4);
    CHECK(table["origin"]["loader"] == "metrics");
    CHECK(table["columns"][1]["name"] == "loss");
    CHECK(err(*f.s, "catalog.describe", {{"id", "table:none"}}) == "catalog.not_found");
    CHECK(err(*f.s, "catalog.describe", {{"id", "nokind:x"}}) == "command.invalid_args");

    const json rows = ok(*f.s, "catalog.sample", {{"id", "table:metrics"}, {"limit", 2}});
    CHECK(rows["rows"].size() == 2);
    CHECK(rows["truncated"] == true);
    CHECK(rows["total_rows"] == 4);
    const json tensor = ok(*f.s, "catalog.sample", {{"id", "tensor:heat_w"}});
    CHECK(tensor["shape"] == json{2, 3});
    CHECK(tensor["stats"]["max"] == 6.0);
    CHECK(tensor["slice"]["values"] == json{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    CHECK(ok(*f.s, "catalog.sample", {{"id", "tensor:heat_w"}, {"start", {1, 1}}, {"count", {1, 2}}})["slice"]["values"] ==
          json{5.0, 6.0});
    CHECK(err(*f.s, "catalog.sample", {{"id", "tensor:heat_w"}, {"start", {2, 0}}, {"count", {1, 1}}}) ==
          "catalog.bad_request");

    const json q = ok(*f.s, "data.query", {{"sql", "SELECT step, loss FROM metrics ORDER BY step"}, {"limit", 3}});
    CHECK(q["rows"].size() == 3);
    CHECK(q["total_rows"] == 4);
    CHECK(q["next_cursor"] == 3);
    CHECK(q["truncated"] == true);
    CHECK(q["columns"][0]["name"] == "step");
    const json nan = ok(*f.s, "data.query", {{"sql", "SELECT loss FROM metrics WHERE step = 3"}});
    CHECK(nan["rows"][0][0] == "nan");
    CHECK(nan["total_rows"] == 1);
    CHECK(nan["next_cursor"].is_null());
    CHECK(nan["truncated"] == false);
    CHECK(err(*f.s, "data.query", {{"sql", "DELETE FROM metrics"}}) == "data.not_select");
    CHECK(err(*f.s, "data.query", {{"sql", "SELECT * FROM nowhere"}}) == "data.sql_error");
    CHECK(err(*f.s, "data.query", {{"sql", "SELECT 1; SELECT 2"}}) == "data.not_select");
    CHECK(err(*f.s, "data.query", {{"sql", "SELECT * FROM read_csv('" + f.outside + "/other.csv')"}}) == "data.sql_error");
    CHECK(err(*f.s, "data.query", {{"sql", "SELECT 1"}, {"limit", 0}}) == "command.invalid_args");
    CHECK(err(*f.s, "data.query", {{"sql", "SELECT 1"}, {"cursor", -1}}) == "command.invalid_args");
}

TEST_CASE("data.query cursor paging, past-end cursor, and 8 MiB JSON page limit") {
    Fixture f("query-paging");
    ok(*f.s, "data.import", {{"paths", {"data/metrics.csv"}}});

    // Page across multiple pages with limit = 2 until next_cursor is null.
    const std::string sql = "SELECT i FROM range(5) t(i)";
    std::vector<int64_t> collected;
    json cursor = 0;
    int pages = 0;
    while (!cursor.is_null()) {
        const json page = ok(*f.s, "data.query", {{"sql", sql}, {"limit", 2}, {"cursor", cursor}});
        CHECK(page["total_rows"] == 5);
        for (const auto& row : page["rows"]) collected.push_back(row[0].get<int64_t>());
        cursor = page["next_cursor"];
        CHECK(page["truncated"] == !cursor.is_null());
        ++pages;
        REQUIRE(pages <= 5);
    }
    CHECK(pages == 3);
    CHECK(collected == std::vector<int64_t>{0, 1, 2, 3, 4});

    // Cursor at or past total_rows returns an empty page with total_rows and null next_cursor.
    for (int off : {5, 50}) {
        const json past = ok(*f.s, "data.query", {{"sql", sql}, {"limit", 2}, {"cursor", off}});
        CHECK(past["rows"] == json::array());
        CHECK(past["total_rows"] == 5);
        CHECK(past["truncated"] == false);
        CHECK(past["next_cursor"].is_null());
    }

    // Requesting > 100,000 rows in one page is allowed without a fixed row cap.
    const json large_rows =
        ok(*f.s, "data.query", {{"sql", "SELECT i FROM range(120000) t(i)"}, {"limit", 120000}});
    CHECK(large_rows["rows"].size() == 120000);
    CHECK(large_rows["total_rows"] == 120000);
    CHECK(large_rows["truncated"] == false);
    CHECK(large_rows["next_cursor"].is_null());

    // A result exceeding 8 MiB of serialized JSON stops cleanly and advances via next_cursor.
    const std::string wide_sql = "SELECT i, repeat('x', 200000) AS pad FROM range(60) t(i)";
    std::vector<int64_t> wide_ids;
    json wide_cursor = 0;
    int wide_pages = 0;
    while (!wide_cursor.is_null()) {
        const json page = ok(*f.s, "data.query", {{"sql", wide_sql}, {"limit", 100}, {"cursor", wide_cursor}});
        CHECK(page["total_rows"] == 60);
        REQUIRE(!page["rows"].empty());
        for (const auto& row : page["rows"]) wide_ids.push_back(row[0].get<int64_t>());
        if (wide_pages == 0) {
            CHECK(page["rows"].size() < 60);
            CHECK(page["truncated"] == true);
            CHECK(page["next_cursor"] == page["rows"].size());
        }
        wide_cursor = page["next_cursor"];
        CHECK(page["truncated"] == !wide_cursor.is_null());
        ++wide_pages;
        REQUIRE(wide_pages <= 10);
    }
    CHECK(wide_pages >= 2);
    REQUIRE(wide_ids.size() == 60);
    for (int64_t i = 0; i < 60; ++i) CHECK(wide_ids[static_cast<std::size_t>(i)] == i);

    // Even when a single row exceeds 8 MiB, the page returns it so next_cursor strictly advances.
    const std::string huge_row_sql = "SELECT i, repeat('a', 9000000) AS big FROM range(2) t(i)";
    const json h1 = ok(*f.s, "data.query", {{"sql", huge_row_sql}, {"limit", 10}, {"cursor", 0}});
    REQUIRE(h1["rows"].size() == 1);
    CHECK(h1["rows"][0][0] == 0);
    CHECK(h1["total_rows"] == 2);
    CHECK(h1["truncated"] == true);
    CHECK(h1["next_cursor"] == 1);
    const json h2 = ok(*f.s, "data.query", {{"sql", huge_row_sql}, {"limit", 10}, {"cursor", h1["next_cursor"]}});
    REQUIRE(h2["rows"].size() == 1);
    CHECK(h2["rows"][0][0] == 1);
    CHECK(h2["total_rows"] == 2);
    CHECK(h2["truncated"] == false);
    CHECK(h2["next_cursor"].is_null());
}

TEST_CASE("the loader commands save, run, update and delete loaders with exact undo") {
    Fixture f("loaders");
    const std::string recipe =
        "caliper_loader = 0\n[loader]\nid = \"m\"\n[input]\npath = \"data/metrics.csv\"\n[[output]]\nname = \"m\"\n";
    CHECK(err(*f.s, "loader.create", {{"text", "caliper_loader = 0\n[loader]\nid = \"Bad\"\n"}}) == "loader.invalid");
    const json created = ok(*f.s, "loader.create", {{"text", recipe}, {"run", true}});
    CHECK(created == json{{"id", "m"}, {"outputs", {"table:m"}}});
    CHECK(err(*f.s, "loader.create", {{"text", recipe}}) == "loader.exists");

    const json list = ok(*f.s, "loader.list");
    REQUIRE(list["loaders"].size() == 1);
    CHECK(list["loaders"][0]["status"] == "ok");
    CHECK(list["loaders"][0]["path"] == "data/metrics.csv");
    CHECK(list["loaders"][0]["outputs"] == json{"table:m"});
    const json described = ok(*f.s, "loader.describe", {{"id", "m"}});
    CHECK(described["last_run"]["ok"] == true);
    CHECK(described["last_run"]["elapsed_ms"].is_number());
    CHECK(described["text"].get<std::string>().find("data/metrics.csv") != std::string::npos);

    const std::string updated =
        "caliper_loader = 0\n[loader]\nid = \"m\"\n[input]\npath = \"data/metrics.csv\"\n[[output]]\nname = \"m\"\n"
        "sql = \"SELECT step FROM input\"\n";
    CHECK(err(*f.s, "loader.update", {{"id", "zz"}, {"text", updated}}) == "loader.not_found");
    CHECK(err(*f.s, "loader.update", {{"id", "m"}, {"text", "caliper_loader = 0\n[loader]\nid = \"n\"\n[input]\npath = "
                                                            "\"data/metrics.csv\"\n[[output]]\nname = \"m\"\n"}}) ==
          "loader.id_mismatch");
    ok(*f.s, "loader.update", {{"id", "m"}, {"text", updated}, {"run", true}});
    CHECK(ok(*f.s, "catalog.describe", {{"id", "table:m"}})["entry"]["columns"].size() == 1);
    ok(*f.s, "history.undo");
    CHECK(ok(*f.s, "loader.describe", {{"id", "m"}})["text"].get<std::string>().find("sql") == std::string::npos);
    // The tables stay as the last run made them until the loader runs again.
    CHECK(ok(*f.s, "catalog.describe", {{"id", "table:m"}})["entry"]["columns"].size() == 1);
    const json ran = ok(*f.s, "loader.run", {{"id", "m"}});
    CHECK(ran["outputs"][0] == json{{"id", "table:m"}, {"rows", 4}, {"shape", nullptr}});
    CHECK(ok(*f.s, "catalog.describe", {{"id", "table:m"}})["entry"]["columns"].size() == 2);
    CHECK(err(*f.s, "loader.run", {{"id", "zz"}}) == "loader.not_found");

    CHECK(err(*f.s, "loader.delete", {{"id", "m"}, {"keep_outputs", true}}) == "loader.unsupported");
    CHECK(ok(*f.s, "loader.delete", {{"id", "m"}})["removed"] == json{"table:m"});
    CHECK(ok(*f.s, "loader.list")["loaders"].empty());
    ok(*f.s, "history.undo");
    CHECK(ok(*f.s, "loader.describe", {{"id", "m"}})["status"] == "never_run");
    CHECK(err(*f.s, "loader.delete", {{"id", "zz"}}) == "loader.not_found");

    // A loader whose first run fails is not kept.
    const std::string broken =
        "caliper_loader = 0\n[loader]\nid = \"b\"\n[input]\npath = \"data/none.csv\"\n[[output]]\nname = \"b\"\n";
    CHECK(err(*f.s, "loader.create", {{"text", broken}, {"run", true}}) == "loader.no_match");
    CHECK(err(*f.s, "loader.describe", {{"id", "b"}}) == "loader.not_found");
}

TEST_CASE("a loader's input outside the workspace is the person's to grant") {
    Fixture f("loader-paths");
    const std::string outside_recipe = "caliper_loader = 0\n[loader]\nid = \"o\"\n[input]\npath = \"" + f.outside +
                                       "/other.csv\"\n[[output]]\nname = \"o\"\n";
    CHECK(err(*f.s, "loader.create", {{"text", outside_recipe}}, kMcp) == "loader.path_refused");
    CHECK(err(*f.s, "loader.create", {{"text", outside_recipe}}, kAgent) == "loader.path_refused");
    const std::string glob = "caliper_loader = 0\n[loader]\nid = \"g\"\n[input]\npath = \"" + f.outside +
                             "/*.csv\"\n[[output]]\nname = \"g\"\n";
    CHECK(err(*f.s, "loader.create", {{"text", glob}}, CommandOrigin::api) == "loader.path_refused");
    const std::string escape = "caliper_loader = 0\n[loader]\nid = \"e\"\n[input]\npath = \"../outside/other.csv\"\n"
                               "[[output]]\nname = \"e\"\n";
    CHECK(err(*f.s, "loader.create", {{"text", escape}}, kUi) == "loader.path_refused");
    CHECK(f.s->store().granted_files().empty());

    ok(*f.s, "loader.create", {{"text", outside_recipe}, {"run", true}}, kUi);
    CHECK(f.s->store().granted_files().size() == 1);
    // Once granted, an agent may make another loader over the same file.
    const std::string again = "caliper_loader = 0\n[loader]\nid = \"o2\"\n[input]\npath = \"" + f.outside +
                              "/other.csv\"\n[[output]]\nname = \"o2\"\n";
    ok(*f.s, "loader.create", {{"text", again}}, kMcp);
    // A glob from the person grants its folder.
    ok(*f.s, "loader.create", {{"text", glob}}, kUi);
    CHECK(f.s->store().granted_folders().size() == 1);
}

TEST_CASE("the destructive loader commands ask an agent for approval") {
    Fixture f("loader-approval");
    ok(*f.s, "data.import", {{"paths", {"data/metrics.csv"}}, {"run", false}}, kMcp);
    const auto asked = invoke(*f.s, "loader.run", {{"id", "metrics"}}, kMcp);
    CHECK(asked.error.code == "command.needs_approval");
    REQUIRE(!asked.approval.empty());
    const auto approved = f.s->registry().approve(asked.approval);
    CHECK(approved.ok);
    const auto denied = invoke(*f.s, "loader.delete", {{"id", "metrics"}}, kAgent);
    CHECK(denied.error.code == "command.needs_approval");
    CHECK(f.s->registry().deny(denied.approval).error.code == "command.denied");
    CHECK(ok(*f.s, "loader.list")["loaders"].size() == 1);
}

TEST_CASE("the open blueprint is edited with dry runs, diffs, warnings and exact undo") {
    Fixture f("blueprint");
    ok(*f.s, "data.import", {{"paths", {"data/metrics.csv", "data/heat.safetensors"}}});
    CHECK(err(*f.s, "blueprint.new", {{"id", "Bad id"}}) == "command.invalid_args");
    const json made = ok(*f.s, "blueprint.new", {{"title", "One"}});
    CHECK(made["text"] == "caliper_blueprint = 4\n\n[instrument]\ntitle = \"One\"\n");
    json got = ok(*f.s, "blueprint.get");
    CHECK(got["id"].is_null());
    CHECK(got["path"].is_null());
    CHECK(got["dirty"] == true);
    CHECK(got["json"]["instrument"]["title"] == "One");

    // A dry run says what would change and changes nothing.
    const json dry = ok(*f.s, "source.add", {{"id", "m"}, {"catalog", "table:metrics"}, {"dry_run", true}});
    CHECK(dry["applied"] == false);
    CHECK(dry["diff"].get<std::string>().find("+catalog = \"table:metrics\"") != std::string::npos);
    CHECK(ok(*f.s, "blueprint.get")["json"].count("source") == 0);

    const json added = ok(*f.s, "source.add", {{"id", "m"}, {"catalog", "table:metrics"}});
    CHECK(added["applied"] == true);
    CHECK(added["diff"] == dry["diff"]);
    CHECK(added["warnings"][0]["code"] == "blueprint.unused_source");
    // A catalog id that nothing knows is a warning, so a loader can run later.
    const json unknown = ok(*f.s, "source.add", {{"id", "later"}, {"catalog", "tensor:not_yet"}});
    bool unresolved = false;
    for (const auto& w : unknown["warnings"]) unresolved = unresolved || w["code"] == "blueprint.unresolved_source";
    CHECK(unresolved);
    ok(*f.s, "source.remove", {{"id", "later"}});

    // The resolver knows the columns, so a wrong one is refused.
    CHECK(err(*f.s, "panel.create", {{"id", "p"}, {"primitive", "series"}, {"bind", {{"y", "m.nope"}}}}) ==
          "blueprint.unknown_column");
    ok(*f.s, "panel.create", {{"id", "p"}, {"primitive", "series"}, {"bind", {{"x", "m.step"}, {"y", "m.loss"}}}});
    ok(*f.s, "source.add", {{"id", "h"}, {"catalog", "tensor:heat_w"}});
    CHECK(err(*f.s, "panel.create", {{"id", "q"}, {"primitive", "heatmap"}, {"bind", {{"values", "m"}}}}) ==
          "blueprint.slot_mismatch");
    ok(*f.s, "panel.create",
       {{"id", "q"}, {"primitive", "heatmap"}, {"bind", {{"values", "h"}}}, {"place", {{"target", "p"}, {"where", "below"}}}});
    const json placed = ok(*f.s, "layout.place", {{"panel", "q"}, {"target", "p"}, {"where", "beside"}, {"ratio", 0.25}});
    CHECK(placed["layout"] == json{{"root", "n1"},
                                   {"nodes", {{{"id", "n1"}, {"split", "horizontal"}, {"ratio", 0.75}, {"children", {"p", "q"}}}}}});
    CHECK(err(*f.s, "source.remove", {{"id", "m"}}) == "source.in_use");

    // Undo walks back one step at a time; redo comes forward again.
    const std::string before_undo = f.s->open_blueprint()->text;
    ok(*f.s, "history.undo");
    CHECK(f.s->open_blueprint()->text != before_undo);
    ok(*f.s, "history.redo");
    CHECK(f.s->open_blueprint()->text == before_undo);

    // A run of edits with one merge key undoes as one step.
    for (const char* t : {"A", "AB", "ABC"}) {
        const auto r = invoke(*f.s, "panel.patch", {{"id", "p"}, {"patch", {{"title", t}}}}, kUi, {}, "title-drag");
        REQUIRE(r.ok);
    }
    CHECK(f.s->open_blueprint()->blueprint.find_panel("p")->title == std::optional<std::string>("ABC"));
    ok(*f.s, "history.undo");
    CHECK(!f.s->open_blueprint()->blueprint.find_panel("p")->title);
    ok(*f.s, "history.redo");
    CHECK(f.s->open_blueprint()->blueprint.find_panel("p")->title == std::optional<std::string>("ABC"));

    // A group of an agent's edits, each reviewed and approved in turn, undoes
    // as one step.
    for (const json& args : {json{{"id", "p"}, {"patch", {{"options", {{"x_label", "Step"}}}}}},
                             json{{"id", "q"}, {"patch", {{"options", {{"colormap", "magma"}}}}}}}) {
        const auto parked = invoke(*f.s, "panel.patch", args, kAgent, "turn-1");
        REQUIRE(parked.error.code == "command.needs_approval");
        REQUIRE(f.s->registry().approve(parked.approval).ok);
    }
    CHECK(err(*f.s, "history.undo", json::object(), kAgent) == "command.not_allowed");  // the person's tool
    ok(*f.s, "history.undo");
    CHECK(f.s->open_blueprint()->blueprint.find_panel("p")->options.x_label == std::nullopt);
    CHECK(f.s->open_blueprint()->blueprint.find_panel("q")->options.colormap == std::nullopt);

    // blueprint.set_text replaces the whole blueprint and refuses an invalid one.
    CHECK(err(*f.s, "blueprint.set_text", {{"text", "caliper_blueprint = 5\n"}}) == "blueprint.unsupported_version");
    CHECK(err(*f.s, "blueprint.set_text", {{"text", "caliper_blueprint = 3\n[instrument]\nid = \"x\"\n"}}) == "blueprint.unsupported_version");
    const json replaced = ok(*f.s, "blueprint.set_text", {{"text", read_text(fixture_path("minimal.blueprint.toml"))}});
    CHECK(replaced["applied"] == true);
    ok(*f.s, "history.undo");
    CHECK(f.s->open_blueprint()->blueprint.instrument.title == std::optional<std::string>("One"));

    const json v = ok(*f.s, "blueprint.validate", {{"text", "caliper_blueprint = 4\n[[panel]]\nid = \"p\"\nprimitive = \"series\"\n"}});
    CHECK(v["valid"] == false);
    CHECK(v["errors"][0]["code"] == "blueprint.missing_slot");
    CHECK(ok(*f.s, "blueprint.validate")["valid"] == true);

    // This whole-valued float exceeds the safe integer range of the blueprint format.
    const auto previous = f.s->open_blueprint()->blueprint;
    const std::string with_piece = R"(caliper_blueprint = 4
[[piece]]
name = "large_gain"
version = 1
[[piece.params]]
name = "gain"
default = 1.0e16
[piece.ui]
frame_ms = 4.0
[piece.files]
ui = "return { draw = function(ctx) end }"
)";
    ok(*f.s, "blueprint.set_text", {{"text", with_piece}});
    ok(*f.s, "history.undo");
    CHECK(f.s->open_blueprint()->blueprint == previous);
    ok(*f.s, "history.redo");
    const auto restored = f.s->open_blueprint()->blueprint;
    REQUIRE(restored.pieces.size() == 1);
    REQUIRE(restored.pieces.front().params.size() == 1);
    CHECK(restored.pieces.front().params.front().default_value == 1.0e16);
    ok(*f.s, "history.undo");

    // Opening another blueprint, then undoing, returns to this one with its changes.
    const std::string mine = f.s->open_blueprint()->text;
    ok(*f.s, "blueprint.new", {{"title", "Two"}});
    CHECK(f.s->open_blueprint()->blueprint.instrument.title == std::optional<std::string>("Two"));
    ok(*f.s, "history.undo");
    CHECK(f.s->open_blueprint()->text == mine);
    ok(*f.s, "history.redo");
    CHECK(f.s->open_blueprint()->blueprint.instrument.title == std::optional<std::string>("Two"));
    ok(*f.s, "history.undo");
}

TEST_CASE("a document replacement reserves redo space before undo and restores a later save") {
    const std::string ws = fresh_dir("document-undo-budget");
    const std::string text = read_text(fixture_path("ui-piece.blueprint.toml"));
    write_text(ws + "/next.blueprint.toml", text);
    auto open_pair = [](Session& s) {
        ok(s, "blueprint.new", {{"title", "First"}});
        ok(s, "blueprint.open", {{"path", "next.blueprint.toml"}});
    };
    auto sample = open_session(ws);
    open_pair(*sample);
    // Use the measured cost of these two records as the exact budget for the replay.
    SessionOptions options;
    options.registry.history.max_bytes = sample->registry().history_state().bytes;
    REQUIRE(options.registry.history.max_bytes >= text.size());
    sample.reset();
    auto opened = Session::open(ws, options);
    REQUIRE(opened.error.ok());
    Session& s = *opened.session;
    REQUIRE(s.registry().history_state().undo.size() == 2);
    ok(s, "instrument.save", {{"id", "saved_later"}});
    ok(s, "history.undo");
    CHECK(ok(s, "blueprint.get")["json"]["instrument"]["title"] == "First");
    ok(s, "history.undo");
    CHECK(ok(s, "blueprint.get")["open"] == false);
    ok(s, "history.redo");
    ok(s, "history.redo");
    const json restored = ok(s, "blueprint.get");
    CHECK(restored["id"] == "saved_later");
    CHECK(restored["dirty"] == false);
    CHECK(s.registry().history_state().bytes == options.registry.history.max_bytes);
    opened.session.reset();
    auto again = Session::open(ws, options);
    REQUIRE(again.session);
    CHECK(again.session->registry().history_state().undo.size() == 2);
    CHECK(again.session->registry().history_state().bytes == options.registry.history.max_bytes);
}

TEST_CASE("instruments are saved atomically, listed, opened, and overwritten only with approval for an agent") {
    Fixture f("instruments");
    ok(*f.s, "data.import", {{"paths", {"data/metrics.csv"}}});
    ok(*f.s, "blueprint.new", {{"title", "My view"}, {"description", "Loss over steps."}});
    ok(*f.s, "source.add", {{"id", "m"}, {"catalog", "table:metrics"}});
    ok(*f.s, "panel.create", {{"id", "p"}, {"primitive", "series"}, {"bind", {{"y", "m.loss"}}}});

    // A new instrument from an agent needs no approval: nothing is overwritten.
    const json saved = ok(*f.s, "instrument.save", {{"id", "my_view"}}, kMcp);
    CHECK(saved == json{{"id", "my_view"},
                        {"manifest", "instruments/my_view/my_view.caliper.toml"},
                        {"blueprint", "instruments/my_view/my_view.blueprint.toml"}});
    CHECK(read_text(f.ws + "/instruments/my_view/my_view.caliper.toml") ==
          "[instrument]\nid = \"local.my-view\"\nname = \"My view\"\nversion = \"0.1.0\"\nsummary = \"Loss over "
          "steps.\"\nkind = \"blueprint\"\nblueprint = \"my_view.blueprint.toml\"\n");
    CHECK(read_text(f.ws + "/instruments/my_view/my_view.blueprint.toml") == f.s->open_blueprint()->text);
    auto state = f.s->open_blueprint();
    CHECK(state->dirty == false);
    CHECK(state->id == std::optional<std::string>("my_view"));
    CHECK(state->path == std::optional<std::string>("instruments/my_view/my_view.blueprint.toml"));
    for (const auto& entry : fs::directory_iterator(f.ws + "/instruments/my_view"))
        CHECK(entry.path().filename().string().find(".tmp") == std::string::npos);

    CHECK(err(*f.s, "instrument.save", json::object(), kMcp) == "instrument.exists");
    ok(*f.s, "panel.patch", {{"id", "p"}, {"patch", {{"title", "Loss"}}}});
    CHECK(f.s->open_blueprint()->dirty == true);
    const auto asked = invoke(*f.s, "instrument.save", {{"overwrite", true}}, kMcp);
    CHECK(asked.error.code == "command.needs_approval");
    CHECK(f.s->registry().approve(asked.approval).ok);
    CHECK(f.s->open_blueprint()->dirty == false);
    ok(*f.s, "instrument.save", {{"overwrite", true}}, kUi);

    // Saving under another id writes a copy and leaves the open blueprint's home.
    ok(*f.s, "instrument.save", {{"id", "copy"}}, kUi);
    CHECK(f.s->open_blueprint()->id == std::optional<std::string>("my_view"));
    CHECK(f.s->open_blueprint()->path == std::optional<std::string>("instruments/my_view/my_view.blueprint.toml"));
    CHECK(read_text(f.ws + "/instruments/copy/copy.caliper.toml").find("id = \"local.copy\"") != std::string::npos);
    CHECK(read_text(f.ws + "/instruments/copy/copy.blueprint.toml") == f.s->open_blueprint()->text);
    // An id that maps to a taken manifest id is refused.
    ok(*f.s, "blueprint.new");
    CHECK(err(*f.s, "instrument.save", {{"id", "my-view"}}) == "instrument.exists");

    const json listed = ok(*f.s, "instrument.list");
    REQUIRE(listed["instruments"].size() == 2);
    CHECK(listed["instruments"][0]["id"] == "copy");
    CHECK(listed["instruments"][1]["title"] == "My view");
    CHECK(listed["instruments"][1]["updated_at"].is_string());

    const json opened = ok(*f.s, "instrument.open", {{"id", "my_view"}});
    CHECK(opened["title"] == "My view");
    CHECK(f.s->open_blueprint()->id == std::optional<std::string>("my_view"));
    CHECK(f.s->open_blueprint()->blueprint.find_panel("p")->title == std::optional<std::string>("Loss"));
    CHECK(err(*f.s, "instrument.open", {{"id", "none"}}) == "instrument.not_found");
    write_text(f.ws + "/instruments/lib/lib.caliper.toml", "[instrument]\nid = \"local.lib\"\nname = \"Lib\"\nversion = \"1.0.0\"\n");
    CHECK(err(*f.s, "instrument.open", {{"id", "lib"}}) == "instrument.not_blueprint");
    write_text(f.ws + "/instruments/bad/bad.caliper.toml", "[instrument]\nkind = \"blueprint\"\nblueprint = \"../../x.blueprint.toml\"\n");
    CHECK(err(*f.s, "instrument.open", {{"id", "bad"}}) == "instrument.not_blueprint");
    write_text(f.ws + "/instruments/broken/broken.caliper.toml", "[instrument]\nkind = \"blueprint\"\nblueprint = \"broken.blueprint.toml\"\n");
    write_text(f.ws + "/instruments/broken/broken.blueprint.toml", "caliper_blueprint = 4\n[instrument]\nnope = 1\n");
    CHECK(err(*f.s, "instrument.open", {{"id", "broken"}}) == "blueprint.unknown_key");
    CHECK(ok(*f.s, "instrument.list")["instruments"].size() == 3);  // the broken one still lists; lib is not a blueprint

    CHECK(ok(*f.s, "blueprint.open", {{"path", "instruments/copy/copy.blueprint.toml"}})["path"] ==
          "instruments/copy/copy.blueprint.toml");
    CHECK(f.s->open_blueprint()->id == std::optional<std::string>("copy"));
    CHECK(err(*f.s, "blueprint.open", {{"path", "../outside/x.blueprint.toml"}}) == "blueprint.path_refused");
    CHECK(err(*f.s, "blueprint.open", {{"path", f.ws + "/instruments/copy/copy.blueprint.toml"}}) == "blueprint.path_refused");
    CHECK(err(*f.s, "blueprint.open", {{"path", "instruments/none.blueprint.toml"}}) == "blueprint.not_found");
    CHECK(err(*f.s, "blueprint.open", {{"path", "instruments/copy/copy.caliper.toml"}}) == "command.invalid_args");
#ifndef _WIN32
    fs::create_symlink(f.outside, f.ws + "/link");
    write_text(f.outside + "/evil.blueprint.toml", "caliper_blueprint = 4\n");
    CHECK(err(*f.s, "blueprint.open", {{"path", "link/evil.blueprint.toml"}}) == "blueprint.path_refused");
#endif
    write_text(f.ws + "/big.blueprint.toml", std::string(600 * 1024, '#'));
    CHECK(err(*f.s, "blueprint.open", {{"path", "big.blueprint.toml"}}) == "blueprint.too_large");
}

TEST_CASE("a named first save changes the draft only after its files are written") {
    Fixture f("named-save-failure");
    ok(*f.s, "blueprint.new", {{"title", "Draft"}});
    const auto before = f.s->open_blueprint()->text;
    const auto staging = fs::path(f.ws) / "instruments/.staging";
    write_text(staging.string(), "occupied");
    CommandInvocation save;
    save.name = "instrument.save";
    save.args = {{"id", "named"}, {"document_id", f.s->open_blueprint()->document_id}};
    save.origin = kUi;
    save.instrument_save_title = "Named";
    CHECK(f.s->invoke(save).error.code == "instrument.write_failed");
    CHECK(f.s->open_blueprint()->text == before);
    CHECK_FALSE(fs::exists(fs::path(f.ws) / "instruments/named"));
    fs::remove(staging);
    REQUIRE(f.s->invoke(save).ok);
    CHECK(f.s->open_blueprint()->blueprint.instrument.title == "Named");
    CHECK(read_text(f.ws + "/instruments/named/named.blueprint.toml") == f.s->open_blueprint()->text);
}

TEST_CASE("a save refuses a document that replaced the named draft") {
    Fixture f("save-document-identity");
    ok(*f.s, "blueprint.new", {{"title", "First"}});
    const auto identity = f.s->open_blueprint()->document_id;
    ok(*f.s, "blueprint.new", {{"title", "Second"}});
    CHECK(err(*f.s, "instrument.save", {{"id", "first"}, {"document_id", identity}}, kUi) ==
          "history.conflict");
    CHECK(f.s->open_blueprint()->blueprint.instrument.title == "Second");
    CHECK_FALSE(fs::exists(fs::path(f.ws) / "instruments/first"));
}

TEST_CASE("a queued open leaves a saved copy on disk when the open document changes") {
    Fixture f("open-copy-document-identity");
    ok(*f.s, "blueprint.new", {{"title", "Original"}});
    ok(*f.s, "instrument.save", {{"id", "original"}});
    const auto identity = f.s->open_blueprint()->document_id;
    ok(*f.s, "instrument.copy", {{"from", "original"}, {"id", "copy"}});

    CommandInvocation replacement;
    replacement.name = "blueprint.new";
    replacement.args = {{"title", "Replacement"}};
    auto replaced = f.s->queue().submit(std::move(replacement));
    CommandInvocation open;
    open.name = "instrument.open";
    open.args = {{"id", "copy"}};
    open.expected_document = identity;
    auto opened = f.s->queue().submit(open);
    f.s->queue().drain();

    REQUIRE(replaced.get().ok);
    CHECK(opened.get().error.code == "history.conflict");
    CHECK(f.s->open_blueprint()->blueprint.instrument.title == "Replacement");
    CHECK(fs::is_regular_file(fs::path(f.ws) / "instruments/copy/copy.blueprint.toml"));
    open.expected_document = f.s->open_blueprint()->document_id;
    REQUIRE(f.s->invoke(open).ok);
    CHECK(f.s->open_blueprint()->id == "copy");
}

TEST_CASE("a bundled instrument stays read-only and its saved files can be copied with approval") {
    Fixture f("bundled-instrument");
    ok(*f.s, "blueprint.new", {{"title", "Tour"}});
    ok(*f.s, "instrument.save", {{"id", "tour"}});
    const auto path = "instruments/tour/tour.blueprint.toml";
    const auto saved = read_text(f.ws + "/" + path);
    write_text(f.ws + "/.caliper-bundled-files.json", json{{path, command_sha256_hex(saved)}}.dump());
    ok(*f.s, "blueprint.set_text", {{"text", "caliper_blueprint = 4\n[instrument]\ntitle = 'Edited'\n"}});
    CHECK(err(*f.s, "instrument.save", {{"overwrite", true}}) == "instrument.read_only");
    CHECK(err(*f.s, "instrument.rename", {{"id", "tour"}, {"to", "other"}}) == "instrument.read_only");
    CHECK(err(*f.s, "instrument.remove", {{"id", "tour"}}) == "instrument.read_only");

    const auto staging = fs::path(f.ws) / "instruments/.staging";
    fs::rename(staging, staging.string() + "-old");
    write_text(staging.string(), "occupied");
    CHECK(err(*f.s, "instrument.save", {{"id", "draft"}}) == "instrument.write_failed");
    CHECK_FALSE(fs::exists(fs::path(f.ws) / "instruments/draft"));
    fs::remove(staging);
    fs::rename(staging.string() + "-old", staging);
    ok(*f.s, "instrument.save", {{"id", "draft"}});
    CHECK(read_text(f.ws + "/instruments/draft/draft.blueprint.toml").find("Edited") != std::string::npos);
    ok(*f.s, "instrument.remove", {{"id", "draft"}});

    REQUIRE(f.s->set_agent_mode(AgentPrincipal::mcp, AgentMode::allow_all).ok());
    const auto asked = invoke(*f.s, "instrument.copy", {{"from", "tour"}, {"id", "copy"}, {"title", "Tour Copy"}}, kMcp);
    REQUIRE(asked.error.code == "command.needs_approval");
    REQUIRE(f.s->registry().approve(asked.approval).ok);
    const auto copied = read_text(f.ws + "/instruments/copy/copy.blueprint.toml");
    CHECK(blueprint::parse_toml(copied).blueprint.instrument.title == "Tour Copy");
    CHECK(read_text(f.ws + "/instruments/copy/copy.caliper.toml").find("Tour Copy") != std::string::npos);
    CHECK(f.s->open_blueprint()->id == "tour");
    const auto rows = ok(*f.s, "instrument.list")["instruments"];
    REQUIRE(rows.size() == 2);
    CHECK(rows[0]["origin"] == "user");
    CHECK(rows[0]["read_only"] == false);
    CHECK(rows[0]["dirty"] == false);
    CHECK(rows[1]["origin"] == "bundled");
    CHECK(rows[1]["read_only"] == true);
    CHECK(rows[1]["dirty"] == true);
    CHECK(err(*f.s, "instrument.copy", {{"from", "tour"}, {"id", "copy"}}) == "instrument.exists");
    ok(*f.s, "history.undo");
    CHECK_FALSE(fs::exists(f.ws + "/instruments/copy"));
    ok(*f.s, "history.redo");
    const auto copy_file = f.ws + "/instruments/copy/copy.blueprint.toml";
    CHECK(read_text(copy_file) == copied);
    write_text(copy_file, copied + "# External edit.\n");
    CHECK(err(*f.s, "history.undo") == "history.undo_failed");
    CHECK(read_text(copy_file) == copied + "# External edit.\n");
    write_text(f.ws + "/.caliper-bundled-files.json", "{");
    CHECK(err(*f.s, "instrument.save", {{"overwrite", true}}) == "session.io");
    CHECK(read_text(f.ws + "/" + path) == saved);
}

TEST_CASE("rename and remove restore both saved files and preserve the open draft across undo and redo") {
    Fixture f("instrument-file-history");
    ok(*f.s, "blueprint.new", {{"title", "First"}});
    ok(*f.s, "instrument.save", {{"id", "first"}});
    const auto root = f.ws + "/instruments/";
    auto manifest = read_text(root + "first/first.caliper.toml") + "# Keep this comment on undo.\n";
    write_text(root + "first/first.caliper.toml", manifest);
    const auto saved = read_text(root + "first/first.blueprint.toml");
    ok(*f.s, "blueprint.set_text", {{"text", "caliper_blueprint = 4\n[instrument]\ntitle = 'Draft'\n"}});
    const auto draft = f.s->open_blueprint()->text;
    const auto rename = invoke(*f.s, "instrument.rename", {{"id", "first"}, {"to", "second"}}, kMcp);
    REQUIRE(rename.error.code == "command.needs_approval");
    REQUIRE(f.s->registry().approve(rename.approval).ok);
    CHECK(f.s->open_blueprint()->id == "second");
    CHECK_FALSE(fs::exists(root + "first"));
    const auto renamed = read_text(root + "second/second.caliper.toml");
    CHECK(renamed.find("local.first") != std::string::npos);
    CHECK(err(*f.s, "instrument.rename", {{"id", "second"}, {"to", "second"}}) == "instrument.exists");
    const auto remove = invoke(*f.s, "instrument.remove", {{"id", "second"}}, kMcp);
    REQUIRE(remove.error.code == "command.needs_approval");
    REQUIRE(f.s->registry().approve(remove.approval).ok);
    CHECK_FALSE(fs::exists(root + "second"));
    CHECK_FALSE(f.s->open_blueprint()->id);
    CHECK(f.s->open_blueprint()->text == draft);
    ok(*f.s, "history.undo");
    CHECK(read_text(root + "second/second.caliper.toml") == renamed);
    CHECK(read_text(root + "second/second.blueprint.toml") == saved);
    CHECK(f.s->open_blueprint()->id == "second");
    ok(*f.s, "history.undo");
    CHECK(read_text(root + "first/first.caliper.toml") == manifest);
    CHECK(read_text(root + "first/first.blueprint.toml") == saved);
    CHECK(f.s->open_blueprint()->id == "first");
    CHECK(f.s->open_blueprint()->dirty);
    ok(*f.s, "history.redo");
    CHECK(read_text(root + "second/second.caliper.toml") == renamed);
    ok(*f.s, "history.redo");
    CHECK_FALSE(fs::exists(root + "second"));
    CHECK(f.s->open_blueprint()->text == draft);
}

TEST_CASE("two removes with the same merge key restore each instrument in its own undo step") {
    Fixture f("instrument-remove-merge");
    SessionOptions options;
    options.registry.steady_now = [] { return std::chrono::steady_clock::time_point{}; };
    f.reopen(std::move(options));
    ok(*f.s, "blueprint.new", {{"title", "First"}});
    ok(*f.s, "instrument.save", {{"id", "first"}});
    ok(*f.s, "instrument.copy", {{"from", "first"}, {"id", "second"}});
    const auto root = f.ws + "/instruments/";
    const auto first = read_text(root + "first/first.caliper.toml");
    const auto second = read_text(root + "second/second.caliper.toml");
    for (const auto id : {"first", "second"})
        REQUIRE(invoke(*f.s, "instrument.remove", {{"id", id}}, kUi, {}, "delete").ok);
    ok(*f.s, "history.undo");
    CHECK(read_text(root + "second/second.caliper.toml") == second);
    CHECK_FALSE(fs::exists(root + "first"));
    ok(*f.s, "history.undo");
    CHECK(read_text(root + "first/first.caliper.toml") == first);
    CHECK(read_text(root + "second/second.caliper.toml") == second);
}

TEST_CASE("file commands preserve both files when either contains invalid UTF-8") {
    Fixture f("instrument-file-encoding");
    ok(*f.s, "blueprint.new", {{"title", "First"}});
    ok(*f.s, "instrument.save", {{"id", "first"}});
    const auto root = f.ws + "/instruments/";
    const auto manifest = root + "first/first.caliper.toml";
    const auto blueprint = root + "first/first.blueprint.toml";
    const std::string bad = "# invalid byte: \xff\n";
    SUBCASE("invalid manifest") { write_text(manifest, read_text(manifest) + bad); }
    SUBCASE("invalid blueprint") { write_text(blueprint, read_text(blueprint) + bad); }
    const auto before_manifest = read_text(manifest);
    const auto before_blueprint = read_text(blueprint);
    CHECK(err(*f.s, "instrument.copy", {{"from", "first"}, {"id", "second"}}) == "instrument.invalid_utf8");
    CHECK(err(*f.s, "instrument.rename", {{"id", "first"}, {"to", "second"}}) == "instrument.invalid_utf8");
    CHECK(err(*f.s, "instrument.remove", {{"id", "first"}}) == "instrument.invalid_utf8");
    CHECK(err(*f.s, "instrument.save", {{"id", "first"}, {"overwrite", true}}) == "instrument.invalid_utf8");
    CHECK(read_text(manifest) == before_manifest);
    CHECK(read_text(blueprint) == before_blueprint);
    CHECK_FALSE(fs::exists(root + "second"));
}

TEST_CASE("restart after rename publication preserves both readable instruments") {
    Fixture f("instrument-published");
    ok(*f.s, "blueprint.new", {{"title", "Original"}});
    ok(*f.s, "instrument.save", {{"id", "first"}});
    const fs::path root = fs::path(f.ws) / "instruments";
    const auto manifest = read_text((root / "first/first.caliper.toml").string());
    const auto blueprint = read_text((root / "first/first.blueprint.toml").string());
#ifdef __APPLE__
    int changes = 0;
    std::string warning;
    SessionOptions options;
    options.on_instruments_changed = [&] { ++changes; };
    options.on_instrument_warning = [&](const std::string& message) { warning = message; };
    f.reopen(std::move(options));
    // An immutable source stops the real rename at its second directory move.
    REQUIRE(::chflags((root / "first").c_str(), UF_IMMUTABLE) == 0);
    const auto result = invoke(*f.s, "instrument.rename", {{"id", "first"}, {"to", "second"}});
    REQUIRE(::chflags((root / "first").c_str(), 0) == 0);
    REQUIRE(result.error.code == "instrument.write_failed");
    CHECK(changes == 1);
    CHECK(warning.find("published second") != std::string::npos);
    CHECK(warning.find("could not remove first") != std::string::npos);
#else
    // Recreate the same on-disk state using the actual published destination.
    ok(*f.s, "instrument.rename", {{"id", "first"}, {"to", "second"}});
    write_text((root / "first/first.caliper.toml").string(), manifest);
    write_text((root / "first/first.blueprint.toml").string(), blueprint);
#endif
    write_text((root / ".staging/other/note").string(), "user file");
    const auto user_stage = root / ".staging/caliper-0123456789abcdef0123456789abcdef";
    write_text((user_stage / "note").string(), "user file");
    const auto owned_stage = root / ".staging/caliper-abcdef0123456789abcdef0123456789";
    write_text((owned_stage / ".caliper-owner").string(), "Caliper instrument staging\n");
    write_text((owned_stage / "files/first.blueprint.toml").string(), blueprint);
    f.reopen();
    CHECK(read_text((user_stage / "note").string()) == "user file");
    CHECK_FALSE(fs::exists(owned_stage));
    for (const std::string id : {"first", "second"}) {
        ok(*f.s, "instrument.open", {{"id", id}});
        CHECK(f.s->open_blueprint()->text == blueprint);
    }
    CHECK(read_text((root / ".staging/other/note").string()) == "user file");
}

#ifndef _WIN32
TEST_CASE("saved instrument operations refuse a linked folder or manifest") {
    Fixture f("instrument-links");
    ok(*f.s, "blueprint.new", {{"title", "Local"}});
    ok(*f.s, "instrument.save", {{"id", "local"}});
    const fs::path folder = fs::path(f.ws) / "instruments/local";
    const fs::path external = fs::path(f.outside) / "original.toml";
    const auto text = read_text((folder / "local.caliper.toml").string());
    write_text(external.string(), text);
    fs::remove(folder / "local.caliper.toml");
    fs::create_symlink(external, folder / "local.caliper.toml");
    CHECK(err(*f.s, "instrument.save", {{"id", "local"}, {"overwrite", true}}) == "instrument.write_failed");
    CHECK(err(*f.s, "instrument.save", {{"id", "another"}}) == "instrument.write_failed");
    fs::remove(folder / "local.caliper.toml");
    fs::create_directory_symlink(f.outside, folder.parent_path() / "linked");
    CHECK(err(*f.s, "instrument.save", {{"id", "another"}}) == "instrument.write_failed");
    fs::remove(folder.parent_path() / "linked");
    write_text((folder / "local.caliper.toml").string(), text);
    fs::remove(folder.parent_path() / ".staging");  // The initial save used this empty staging folder.
    fs::create_directory_symlink(f.outside, folder.parent_path() / ".staging");
    CHECK(err(*f.s, "instrument.copy", {{"from", "local"}, {"id", "another"}}) == "instrument.write_failed");
    CHECK_FALSE(fs::exists(folder.parent_path() / "another"));
    CHECK(read_text(external.string()) == text);
}
#endif

TEST_CASE("instrument.save writes the manifest id the caller names, and an overwrite keeps it") {
    Fixture f("manifest-id");
    auto manifest_id = [&](const std::string& id) {
        const std::string text = read_text(f.ws + "/instruments/" + id + "/" + id + ".caliper.toml");
        const std::size_t at = text.find("id = \"");
        return at == std::string::npos ? std::string() : text.substr(at + 6, text.find('"', at + 6) - at - 6);
    };
    ok(*f.s, "blueprint.new", {{"title", "Circuit Trace"}});
    ok(*f.s, "instrument.save", {{"id", "circuit_trace"}, {"manifest_id", "ai.caliperapp.circuit-trace"}});
    CHECK(manifest_id("circuit_trace") == "ai.caliperapp.circuit-trace");
    // An overwrite without manifest_id, as the app's Save sends, keeps it.
    ok(*f.s, "instrument.save", {{"overwrite", true}});
    CHECK(manifest_id("circuit_trace") == "ai.caliperapp.circuit-trace");

    // The manifest's grammar: [a-z0-9.-], dot-separated segments, none empty, at most 128 characters.
    // An empty string on an optional argument is treated as omitted and keeps the saved manifest id.
    for (const std::string& bad : std::vector<std::string>{"Ai.Caliperapp.x", "ai.caliperapp.circuit_trace", "a..b", ".lead",
                                                          "trail.", "../x", "a/b", std::string(129, 'a')})
        CHECK(err(*f.s, "instrument.save", {{"overwrite", true}, {"manifest_id", bad}}) == "command.invalid_args");
    ok(*f.s, "instrument.save", {{"overwrite", true}, {"manifest_id", ""}});
    CHECK(manifest_id("circuit_trace") == "ai.caliperapp.circuit-trace");
    ok(*f.s, "instrument.save", {{"overwrite", true}, {"manifest_id", std::string(128, 'a')}});
    CHECK(manifest_id("circuit_trace") == std::string(128, 'a'));
    ok(*f.s, "instrument.save", {{"overwrite", true}, {"manifest_id", "ai.caliperapp.circuit-trace"}});

    // Another instrument may not take a manifest id in use; without one, a new instrument is local.<id>.
    ok(*f.s, "blueprint.new");
    CHECK(err(*f.s, "instrument.save", {{"id", "other_view"}, {"manifest_id", "ai.caliperapp.circuit-trace"}}) ==
          "instrument.exists");
    ok(*f.s, "instrument.save", {{"id", "other_view"}});
    CHECK(manifest_id("other_view") == "local.other-view");
}

TEST_CASE("a SessionHost serves the app's commands, and panel.render draws resolved data") {
    Fixture f("host");
    auto host = std::make_shared<FakeHost>();
    f.s->set_host(host);
    for (const auto& name : session_host_commands()) CHECK(f.s->registry().is_bound(name));
    CHECK(ok(*f.s, "app.info")["host"] == "0.0.0-test");
    CHECK(ok(*f.s, "app.instruments")["instruments"].empty());
    CHECK(ok(*f.s, "app.launch", {{"id", "com.example.viewer"}})["status"] == "ACTIVE");
    CHECK(err(*f.s, "app.launch", {{"id", "com.example.other"}}) == "app.instrument_not_found");
    CHECK(err(*f.s, "capture.frame") == "capture.unavailable");
    CHECK(err(*f.s, "panel.render", {{"id", "p"}}) == "blueprint.no_open_blueprint");

    ok(*f.s, "data.import", {{"paths", {"data/heat.safetensors"}}});
    ok(*f.s, "blueprint.new");
    ok(*f.s, "source.add", {{"id", "h"}, {"catalog", "tensor:heat_w"}});
    ok(*f.s, "panel.create", {{"id", "p"}, {"primitive", "heatmap"}, {"bind", {{"values", "h"}}}});
    CHECK(err(*f.s, "panel.render", {{"id", "zz"}}) == "panel.not_found");
    const json png = ok(*f.s, "panel.render", {{"id", "p"}, {"width", 320}, {"height", 200}});
    CHECK(png["width"] == 320);
    CHECK(host->renders == 1);
    REQUIRE(host->last.slots.size() == 1);
    CHECK(host->last.slots[0].tensor.shape() == std::vector<int64_t>{2, 3});
    // A panel whose source is offline reaches the host with its resolve
    // error, so the host draws it in that state.
    ok(*f.s, "source.add", {{"id", "live"}, {"catalog", "live:attn"}});
    ok(*f.s, "panel.create", {{"id", "q"}, {"primitive", "heatmap"}, {"bind", {{"values", "live"}}}});
    CHECK(ok(*f.s, "panel.render", {{"id", "q"}})["width"] == 800);
    CHECK(host->renders == 2);
    CHECK(host->last.error.code == "resolve.unavailable");

    f.s->set_host(nullptr);
    CHECK(err(*f.s, "app.info") == "command.not_bound");
}

TEST_CASE("the journal records the session, and a replay rebuilds the open blueprint") {
    Fixture f("journal");
    ok(*f.s, "data.import", {{"paths", {"data/metrics.csv"}}});
    ok(*f.s, "blueprint.new");
    ok(*f.s, "source.add", {{"id", "m"}, {"catalog", "table:metrics"}});
    ok(*f.s, "source.add", {{"id", "x"}, {"sql", "SELECT 1 AS one"}, {"dry_run", true}});
    ok(*f.s, "panel.create", {{"id", "p"}, {"primitive", "table"}, {"bind", {{"rows", "m"}}}});
    ok(*f.s, "panel.patch", {{"id", "p"}, {"patch", {{"title", "Rows"}}}});
    ok(*f.s, "history.undo");
    err(*f.s, "panel.create", {{"id", "p"}, {"primitive", "series"}, {"bind", {{"y", "m.loss"}}}});
    const blueprint::Blueprint expected = f.s->open_blueprint()->blueprint;
    const JournalRead read = read_journal(f.ws + "/journal/commands.jsonl");
    REQUIRE(read.error.ok());
    CHECK(read.problems.empty());
    CHECK(read.events.size() == 7);  // five do events, one failure, one undo; the dry run left no line
    f.s->close();
    CHECK(invoke(*f.s, "blueprint.get").error.code == "command.shutdown");

    const BlueprintReplay replay = replay_blueprint_journal(f.ws);
    REQUIRE_MESSAGE(replay.error.ok(), replay.error.message);
    REQUIRE(replay.blueprint);
    CHECK(*replay.blueprint == expected);
}

// camera.save asks the app for its orbit; the journal keeps that orbit, so
// that a replay rebuilds the saved view without an app.
class OrbitHost : public FakeHost {
public:
    CommandOutput camera_command(const std::string& name, const json& args) override {
        if (name != "camera.get") return CommandOutput::fail(Error("command.not_bound", "Only camera.get here."));
        return CommandOutput::ok({{"panel", args.value("panel", "")},
                                  {"orbit", {{"target", {0.5, 0.25, 0.0}}, {"distance", 3.5}, {"azimuth", 40.0},
                                             {"elevation", 25.0}}},
                                  {"views", json::array()}});
    }
};

TEST_CASE("the journal keeps the orbit that camera.save saved, and a replay needs no app") {
    Fixture f("camera");
    f.s->set_host(std::make_shared<OrbitHost>());
    ok(*f.s, "blueprint.new");
    ok(*f.s, "panel.create", {{"id", "world"}, {"primitive", "scene"}, {"bind", {{"scene", "live:model"}}}});
    ok(*f.s, "camera.save", {{"panel", "world"}, {"name", "side"}});
    const blueprint::Blueprint expected = f.s->open_blueprint()->blueprint;
    REQUIRE(expected.find_panel("world"));
    REQUIRE(expected.find_panel("world")->options.views.size() == 1);
    CHECK(expected.find_panel("world")->options.views[0].azimuth == doctest::Approx(40.0));
    const JournalRead read = read_journal(f.ws + "/journal/commands.jsonl");
    REQUIRE(read.error.ok());
    bool saw = false;
    for (const auto& e : read.events)
        if (e.name == "camera.save") {
            saw = true;
            CHECK(e.args.contains("orbit"));
            CHECK(e.args["orbit"]["distance"] == 3.5);
        }
    CHECK(saw);
    f.s->set_host(nullptr);
    f.s->close();
    const BlueprintReplay replay = replay_blueprint_journal(f.ws);
    REQUIRE_MESSAGE(replay.error.ok(), replay.error.message);
    REQUIRE(replay.blueprint);
    CHECK(*replay.blueprint == expected);
}

TEST_CASE("running a Python loader asks every origin but the person's own, per invocation") {
    Fixture f("python");
    const std::string python = CALIPER_BUILDER_TEST_PYTHON;
    write_text(f.ws + "/scripts/s.py", "def load(path, out):\n    out.tensor('w', [1.0, 2.0, 3.0])\n");
    write_text(f.ws + "/data/in.bin", "anything");
    auto recipe = [&](const std::string& id) {
        return "caliper_loader = 0\n[loader]\nid = \"" + id +
               "\"\n[input]\npath = \"data/in.bin\"\nreader = \"python\"\n[reader]\nscript = \"scripts/s.py\"\n" +
               (python.empty() ? std::string() : "python = \"" + python + "\"\n") + "[[output]]\nname = \"" + id +
               "_w\"\ntensor = \"w\"\n";
    };
    // Saving a Python loader runs nothing, so it needs nothing.
    ok(*f.s, "loader.create", {{"text", recipe("py")}}, kMcp);

    // loader.run from mcp asks; a denial runs nothing and records no status.
    const auto asked = invoke(*f.s, "loader.run", {{"id", "py"}}, kMcp);
    CHECK(asked.error.code == "command.needs_approval");
    CHECK(f.s->registry().deny(asked.approval).error.code == "command.denied");
    CHECK(ok(*f.s, "loader.describe", {{"id", "py"}})["status"] == "never_run");
    // loader.create with run asks too, though loader.create is not destructive.
    const auto create_asked = invoke(*f.s, "loader.create", {{"text", recipe("py2")}, {"run", true}}, kAgent);
    CHECK(create_asked.error.code == "command.needs_approval");
    CHECK(f.s->registry().deny(create_asked.approval).error.code == "command.denied");
    CHECK(err(*f.s, "loader.describe", {{"id", "py2"}}) == "loader.not_found");
    // loader.update with run of a Python loader asks, as every loader.update does.
    CHECK(invoke(*f.s, "loader.update", {{"id", "py"}, {"text", recipe("py")}, {"run", true}}, kApi()).error.code ==
          "command.needs_approval");

    // A policy that lets everything through does not give the permission: only
    // an approval of the session's own question does, so the store refuses.
    f.s->registry().set_approval_policy([](const CommandDescriptor&, const CommandInvocation&) {
        return ApprovalDecision::allow;
    });
    CHECK(err(*f.s, "loader.run", {{"id", "py"}}, kMcp) == "loader.python_needs_approval");
    f.reopen();

    if (python.empty()) {
        MESSAGE("Skipped: CALIPER_BUILDER_TEST_PYTHON is not set, so the approved runs do not run Python.");
        return;
    }
    // Approved, the script runs once.
    const auto again = invoke(*f.s, "loader.run", {{"id", "py"}}, kMcp);
    REQUIRE(again.error.code == "command.needs_approval");
    const auto approved = f.s->registry().approve(again.approval);
    INFO(approved.error.code << ": " << approved.error.message);
    REQUIRE(approved.ok);
    CHECK(approved.result["outputs"][0]["id"] == "tensor:py_w");
    CHECK(ok(*f.s, "catalog.sample", {{"id", "tensor:py_w"}})["slice"]["values"] == json{1.0, 2.0, 3.0});
    // The same invocation sent again asks again.
    CHECK(invoke(*f.s, "loader.run", {{"id", "py"}}, kMcp).error.code == "command.needs_approval");
    // The person's own run needs no question.
    CHECK(ok(*f.s, "loader.run", {{"id", "py"}}, kUi)["outputs"][0]["id"] == "tensor:py_w");
    const auto created = invoke(*f.s, "loader.create", {{"text", recipe("py3")}, {"run", true}}, kAgent);
    REQUIRE(created.error.code == "command.needs_approval");
    REQUIRE(f.s->registry().approve(created.approval).ok);
    CHECK(ok(*f.s, "loader.describe", {{"id", "py3"}})["status"] == "ok");
    // A redo puts the recipe back but never runs the script.
    ok(*f.s, "history.undo");
    CHECK(err(*f.s, "loader.describe", {{"id", "py3"}}) == "loader.not_found");
    ok(*f.s, "history.redo");
    CHECK(ok(*f.s, "loader.describe", {{"id", "py3"}})["status"] == "never_run");
}

TEST_CASE("a dry run and an edit that changes nothing leave no trace in the history or the journal") {
    Fixture f("no-effect");
    ok(*f.s, "data.import", {{"paths", {"data/metrics.csv"}}});
    ok(*f.s, "blueprint.new");
    ok(*f.s, "source.add", {{"id", "m"}, {"catalog", "table:metrics"}});
    ok(*f.s, "panel.create", {{"id", "p"}, {"primitive", "series"}, {"bind", {{"y", "m.loss"}}}});
    ok(*f.s, "panel.patch", {{"id", "p"}, {"patch", {{"title", "A"}}}});
    ok(*f.s, "history.undo");
    const std::string journal = f.ws + "/journal/commands.jsonl";
    const std::size_t lines = read_journal(journal).events.size();
    const std::size_t steps = f.s->registry().history_state().undo.size();

    // An agent previews two changes, one of them refused; the person's redo survives.
    const json preview = ok(*f.s, "panel.patch", {{"id", "p"}, {"patch", {{"title", "B"}}}, {"dry_run", true}}, kAgent);
    CHECK(preview["applied"] == false);
    CHECK(preview["diff"].get<std::string>().find("+title = \"B\"") != std::string::npos);
    CHECK(err(*f.s, "panel.remove", {{"id", "zz"}, {"dry_run", true}}, kAgent) == "panel.not_found");
    CHECK(err(*f.s, "source.add", {{"id", "m"}, {"sql", "SELECT 1"}, {"dry_run", true}}, kMcp) == "source.exists");
    CHECK(read_journal(journal).events.size() == lines);
    CHECK(f.s->registry().history_state().can_redo);
    CHECK(f.s->registry().history_state().undo.size() == steps);
    ok(*f.s, "history.redo");
    CHECK(f.s->open_blueprint()->blueprint.find_panel("p")->title == std::optional<std::string>("A"));

    // An edit whose diff is empty files no step and writes no line either.
    const std::size_t lines_after_redo = read_journal(journal).events.size();
    const std::size_t steps_after_redo = f.s->registry().history_state().undo.size();
    const json same = ok(*f.s, "panel.patch", {{"id", "p"}, {"patch", {{"title", "A"}}}});
    CHECK(same["applied"] == true);
    CHECK(same["diff"] == "");
    CHECK(f.s->registry().history_state().undo.size() == steps_after_redo);
    CHECK(read_journal(journal).events.size() == lines_after_redo);
    // A real edit after them is journaled and undone as usual.
    ok(*f.s, "panel.patch", {{"id", "p"}, {"patch", {{"title", "C"}}}});
    CHECK(read_journal(journal).events.size() == lines_after_redo + 1);
    ok(*f.s, "history.undo");
    CHECK(f.s->open_blueprint()->blueprint.find_panel("p")->title == std::optional<std::string>("A"));

    // Replay still gives the open blueprint.
    const blueprint::Blueprint expected = f.s->open_blueprint()->blueprint;
    f.s->close();
    const BlueprintReplay replay = replay_blueprint_journal(f.ws);
    REQUIRE(replay.error.ok());
    REQUIRE(replay.blueprint);
    CHECK(*replay.blueprint == expected);
}

namespace {

// A program host that records what the session gives it.
struct RecordingProgramHost : ProgramHost {
    std::vector<std::size_t> programs;   // the program count of each reconciled blueprint
    void reconcile(const blueprint::Blueprint& s) override { programs.push_back(s.programs.size()); }
    std::vector<ProgramStatus> status() const override { return {}; }
};

const char* const kPixels =
    "@group(0) @binding(0) var<storage, read_write> pixels: array<u32>;\n"
    "@compute @workgroup_size(8, 8) fn fill(@builtin(global_invocation_id) id: vec3<u32>) {\n"
    "  if (id.x < 8u && id.y < 8u) { pixels[id.y * 8u + id.x] = 0xffffffffu; }\n"
    "}\n";

}  // namespace

TEST_CASE("session: the program host reconciles after each change of the open blueprint, and not after a read or a refusal") {
    auto s = open_session(fresh_dir("session_reconcile") + "/workspace");
    RecordingProgramHost programs;
    s->set_program_host(&programs);
    ok(*s, "blueprint.new");
    CHECK(programs.programs == std::vector<std::size_t>{0});
    ok(*s, "panel.create", {{"id", "world"}, {"primitive", "scene"}, {"bind", {{"scene", "live:model"}}}});
    const json image = {{"id", "image"},
                        {"wgsl", kPixels},
                        {"inputs", json::array()},
                        {"output", {{"kind", "pixels"}, {"width", 8}, {"height", 8}}}};
    ok(*s, "program.create", image);
    CHECK(programs.programs == std::vector<std::size_t>{0, 0, 1});
    // A dry run, a read and a refused edit change nothing.
    json dry = image;
    dry["id"] = "other";
    dry["dry_run"] = true;
    ok(*s, "program.create", dry);
    ok(*s, "program.status");
    ok(*s, "blueprint.get");
    CHECK(err(*s, "program.create", image) == "program.exists");
    CHECK(programs.programs.size() == 3);
    // Undo and redo are changes too.
    ok(*s, "history.undo");
    CHECK(programs.programs.back() == 0);
    ok(*s, "history.redo");
    CHECK(programs.programs.back() == 1);
    s->set_program_host(nullptr);
    ok(*s, "program.remove", {{"id", "image"}});
    CHECK(programs.programs.back() == 1);   // no host, no call
}

TEST_CASE("session: a worker journal leaves program host reconciliation to the frame thread") {
    Fixture f("session_worker_reconcile");
    RecordingProgramHost programs;
    f.s->set_program_host(&programs);
    f.s->registry().set_frame_thread(std::this_thread::get_id());

    CommandResult imported;
    std::thread worker([&] {
        imported = invoke(*f.s, "data.import", {{"paths", {"data/metrics.csv"}}, {"run", false}});
    });
    worker.join();
    REQUIRE(imported.ok);
    CHECK(programs.programs.empty());

    f.s->reconcile_hosts();
    CHECK(programs.programs == std::vector<std::size_t>{0});
}

TEST_CASE("each registered undo record preserves its fields through JSON text") {
    Fixture f("undo-record-text");
    const std::string recipe =
        "caliper_loader = 0\n[loader]\nid = \"m\"\n[input]\npath = \"data/metrics.csv\"\n[[output]]\nname = \"m\"\n";
    auto visible = [&] {
        const auto loader = invoke(*f.s, "loader.describe", {{"id", "m"}});
        return json{ok(*f.s, "blueprint.get"), loader.ok ? loader.result.at("text") : json(nullptr),
                    fs::exists(f.ws + "/instruments/copy"), fs::exists(f.ws + "/instruments/moved")};
    };
    std::vector<json> checkpoints{visible()};
    auto restart = [&] {
        const json stacks = ok(*f.s, "history.list");
        checkpoints.push_back(visible());
        f.s.reset();  // Closing the workspace flushes its last edit.
        const json state = json::parse(read_text(f.ws + "/session/state.json"));
        CHECK(state.at("undo").size() == stacks.at("undo").size());
        CHECK(state.at("redo").size() == stacks.at("redo").size());
        f.s = open_session(f.ws);
        CHECK(visible() == checkpoints.back());
        CHECK(ok(*f.s, "history.list") == stacks);
    };
    ok(*f.s, "loader.create", {{"text", recipe}});
    restart();
    ok(*f.s, "loader.update", {{"id", "m"}, {"text", recipe + "sql = \"SELECT step FROM input\"\n"}});
    restart();
    ok(*f.s, "loader.delete", {{"id", "m"}});
    restart();
    ok(*f.s, "blueprint.new");
    ok(*f.s, "instrument.save", {{"id", "source"}});
    restart();
    ok(*f.s, "instrument.copy", {{"from", "source"}, {"id", "copy"}});
    restart();
    ok(*f.s, "instrument.rename", {{"id", "copy"}, {"to", "moved"}});
    restart();
    ok(*f.s, "instrument.remove", {{"id", "moved"}});
    restart();
    for (const std::string title : {"First", "Second"}) {
        const std::string text = "caliper_blueprint = " + std::to_string(blueprint::kFormatVersion) +
                                 "\n[instrument]\ntitle = '" + title + "'";
        REQUIRE(invoke(*f.s, "blueprint.set_text", {{"text", text}}, kUi, {}, "title").ok);
    }
    restart();
    ok(*f.s, "blueprint.new");
    restart();
    ok(*f.s, "history.undo");  // The redo snapshot now holds the document that was open.

    const auto split = ok(*f.s, "history.list");
    f.reopen();
    CHECK(ok(*f.s, "history.list") == split);
    for (std::size_t i = checkpoints.size() - 2; i > 0; --i) {
        ok(*f.s, "history.undo");
        CHECK(visible() == checkpoints[i - 1]);
    }
    CHECK_FALSE(ok(*f.s, "history.list")["can_undo"].get<bool>());
    for (std::size_t i = 1; i < checkpoints.size(); ++i) {
        ok(*f.s, "history.redo");
        CHECK(visible() == checkpoints[i]);
    }
    CHECK_FALSE(ok(*f.s, "history.list")["can_redo"].get<bool>());
    ok(*f.s, "history.undo");
    const auto history = f.s->registry().history_snapshot();
    std::set<std::string> seen;
    for (const auto* stack : {&history.undo_stack(), &history.redo_stack()}) {
        for (const auto& step : *stack) {
            for (const auto& item : step.records) {
                const UndoRecord& record = item.undo;
                CAPTURE(record.kind);
                const json wire = json::parse(record.to_json().dump());
                auto decoded = f.s->registry().decode_undo_record(wire);
                REQUIRE(decoded);
                CHECK(decoded->kind == record.kind);
                CHECK(decoded->fields == record.fields);
                CHECK(decoded->merged_redo == record.merged_redo);
                json newer = wire;
                newer["version"] = wire.at("version").get<int>() + 1;
                CHECK_FALSE(f.s->registry().decode_undo_record(newer));
                json invalid = wire;
                invalid["kind"] = "unregistered";
                std::string refusal;
                CHECK_FALSE(f.s->registry().decode_undo_record(invalid, &refusal));
                CHECK_FALSE(refusal.empty());
                invalid = wire;
                invalid["fields"] = json::object();
                CHECK_FALSE(f.s->registry().decode_undo_record(invalid));
                invalid = wire;
                invalid["merged_redo"] = json::object();
                CHECK_FALSE(f.s->registry().decode_undo_record(invalid));
                if (record.kind == "document_replace") {
                    json earlier = wire;
                    earlier["fields"]["redo"] = nullptr;
                    CHECK(f.s->registry().decode_undo_record(earlier).has_value());
                }
                if (record.kind == "instrument_files") {
                    invalid = wire;
                    auto& files = invalid["fields"][record.fields.at("before").is_null() ? "after" : "before"];
                    files["id"] = "../outside";
                    CHECK_FALSE(f.s->registry().decode_undo_record(invalid));
                }
                if (record.kind == "loader_create") {
                    invalid = wire;
                    invalid["fields"]["loaders"][0]["id"] = "different_recipe";
                    CHECK_FALSE(f.s->registry().decode_undo_record(invalid));
                }
                if (!record.merged_redo.is_null()) {
                    invalid = wire;
                    invalid["merged_redo"]["after"] = "invalid blueprint";
                    CHECK_FALSE(f.s->registry().decode_undo_record(invalid));
                }
                seen.insert(record.kind);
            }
        }
    }
    const auto kinds = f.s->registry().undo_kinds();
    CHECK(seen == std::set<std::string>(kinds.begin(), kinds.end()));

    // Use the decoded records against the live session through the registry.
    ok(*f.s, "history.redo");
    const auto applied = f.s->registry().history_snapshot();
    CommandDescriptor replay;
    replay.name = "test.record";
    replay.brief = "Installs a record from its JSON text.";
    replay.summary = "Install a record from its JSON text.";
    replay.args = replay.result = {{"type", "object"}};
    replay.mutates = true;
    UndoRecord decoded;
    REQUIRE(f.s->registry().add(replay, [&](const CommandContext&) {
        return CommandOutput::ok(json::object(), decoded);
    }).ok());
    for (auto step = applied.undo_stack().rbegin(); step != applied.undo_stack().rend(); ++step) {
        for (auto item = step->records.rbegin(); item != step->records.rend(); ++item) {
            const auto wire = json::parse(item->undo.to_json().dump());
            auto restored = f.s->registry().decode_undo_record(wire);
            REQUIRE(restored);
            decoded = std::move(*restored);
            CAPTURE(decoded.kind);
            ok(*f.s, "test.record");
            ok(*f.s, "history.undo");
            ok(*f.s, "history.redo");
            ok(*f.s, "history.undo");
        }
    }
}

TEST_CASE("session recovery reports damaged checkpoints and keeps valid work") {
    Fixture f("session-recovery");
    ok(*f.s, "blueprint.new", {{"title", "Original"}});
    ok(*f.s, "instrument.save", {{"id", "original"}});
    SUBCASE("a compacted blueprint group survives a restart") {
        SessionOptions options;
        options.registry.history.max_merged = 1;  // Make two grouped edits exceed the keyed merge limit.
        f.reopen(options);
        const auto before = f.s->open_blueprint()->text;
        ok(*f.s, "source.add", {{"id", "one"}, {"sql", "SELECT 1"}}, kUi, "sources");
        const auto first = f.s->registry().history_snapshot();
        const auto manifest = f.ws + "/session/state.json";
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);  // Hang guard.
        while (json::parse(read_text(manifest)).at("undo").back().at("group") != "sources") {
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ok(*f.s, "source.add", {{"id", "two"}, {"sql", "SELECT 2"}}, kUi, "sources");
        CHECK(first.undo_stack().back().count() == 1);
        const auto after = f.s->open_blueprint()->text;
        const auto bytes = f.s->registry().history_snapshot().bytes();
        f.reopen(options);
        const auto restored = f.s->registry().history_snapshot();
        REQUIRE(restored.can_undo());
        CHECK(restored.undo_stack().back().records.size() == 1);
        CHECK(restored.bytes() == bytes);
        CHECK(ok(*f.s, "history.undo")["steps"][0]["count"] == 2);
        CHECK(f.s->open_blueprint()->text == before);
        ok(*f.s, "history.redo");
        CHECK(f.s->open_blueprint()->text == after);
        return;
    }
    SUBCASE("the frame and its command return while the writer holds the checkpoint") {
        std::promise<void> reached, release;
        auto gate = release.get_future().share();
        SessionOptions options;
        options.before_checkpoint_publish = [&] {
            reached.set_value();
            gate.wait_for(std::chrono::seconds(20));  // hang guard
        };
        f.s.reset();
        f.s = open_session(f.ws, options);
        f.s->registry().set_frame_thread(std::this_thread::get_id());
        CommandInvocation add;
        add.name = "source.add";
        add.args = {{"id", "rows"}, {"sql", "SELECT 1"}};
        auto reply = f.s->queue().submit(add);
        CHECK(f.s->queue().drain() == 1);
        CHECK(reached.get_future().wait_for(std::chrono::seconds(20)) == std::future_status::ready);
        CHECK(reply.wait_for(std::chrono::seconds(0)) == std::future_status::ready);
        CHECK(f.s->open_blueprint()->blueprint.find_source("rows") != nullptr);
        release.set_value();
        REQUIRE(reply.get().ok);
        f.s.reset();
        CHECK(json::parse(read_text(f.ws + "/session/state.json")).at("undo").size() == 2);
        return;
    }
    SUBCASE("a failed publication reports the error and keeps the edit for the next checkpoint") {
        std::promise<Error> failure;
        auto reported = failure.get_future();
        SessionOptions options;
        options.on_state_problem = [&](const Error& e) { failure.set_value(e); };
        f.reopen(options);
        const auto manifest = fs::path(f.ws) / "session/state.json";
        const auto previous = manifest.parent_path() / "previous";
        fs::rename(manifest, previous);
        fs::create_directory(manifest);
        const json args = {{"text", "caliper_blueprint = 4\n[instrument]\ntitle = 'Retry'\n"}};
        ok(*f.s, "blueprint.set_text", args);
        REQUIRE(reported.wait_for(std::chrono::seconds(20)) == std::future_status::ready);
        CHECK(reported.get().code == caliper_codes::kSessionStateWrite);
        CHECK(f.s->open_blueprint()->text.find("Retry") != std::string::npos);
        fs::remove(manifest);
        fs::rename(previous, manifest);
        ok(*f.s, "blueprint.set_text", args);  // The identical edit must retry the failed write.
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (json::parse(read_text(manifest.string())).at("undo").size() != 2) {
            REQUIRE(std::chrono::steady_clock::now() < end);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        f.reopen();
        CHECK(f.s->open_blueprint()->text.find("Retry") != std::string::npos);
        return;
    }
    const auto path = f.s->open_blueprint()->path.value();
    const auto original = f.s->open_blueprint()->text;
    ok(*f.s, "source.add", {{"id", "rows"}, {"sql", "SELECT 1"}});
    ok(*f.s, "history.undo");
    f.s.reset();
    const std::string manifest = f.ws + "/session/state.json";
    json state = json::parse(read_text(manifest));
    std::vector<Error> problems;
    SessionOptions options;
    options.on_state_problem = [&](const Error& e) { problems.push_back(e); };
    std::string expected_code = caliper_codes::kSessionStateInvalid;
    SUBCASE("cut JSON") { write_text(manifest, "{"); }
    SUBCASE("missing blob") {
        const auto blob = fs::directory_iterator(f.ws + "/session/blobs")->path();
        REQUIRE(fs::remove(blob));
    }
    SUBCASE("unsupported version") {
        state["version"] = caliper_versions::kSessionState + 1;
        write_text(manifest, state.dump());
    }
    SUBCASE("unknown record kind") {
        state["undo"].back()["records"][0]["undo"]["kind"] = "unknown";
        write_text(manifest, state.dump());
        expected_code = caliper_codes::kSessionStateHistory;
    }
    SUBCASE("saved file changed") {
        write_text(f.ws + "/" + path, blueprint::to_toml(parse_fixture("minimal.blueprint.toml")));
        expected_code.clear();
    }
    auto opened = Session::open(f.ws, options);
    REQUIRE(opened.session);
    if (!expected_code.empty()) {
        REQUIRE(!problems.empty());
        CHECK(problems.front().code == expected_code);
    } else {
        CHECK(problems.empty());
    }
    if (expected_code == caliper_codes::kSessionStateInvalid) {
        CHECK_FALSE(opened.session->open_blueprint());
        CHECK_FALSE(ok(*opened.session, "history.list")["can_undo"].get<bool>());
        CHECK(fs::exists(manifest + ".bad"));
    } else {
        REQUIRE(opened.session->open_blueprint());
        CHECK(opened.session->open_blueprint()->text == original);
        if (expected_code.empty()) {
            CHECK(opened.session->open_blueprint()->dirty);
            CHECK(ok(*opened.session, "blueprint.get")["dirty"] == true);
        } else {
            CHECK_FALSE(ok(*opened.session, "history.list")["can_undo"].get<bool>());
        }
        ok(*opened.session, "history.redo");
        CHECK(opened.session->open_blueprint()->blueprint.find_source("rows") != nullptr);
    }
}

TEST_CASE("a restart after a demo update deleted the unedited open blueprint opens none, notes it, and undo reaches earlier steps") {
    Fixture f("restore-deleted");
    ok(*f.s, "blueprint.new", {{"title", "Other"}});
    ok(*f.s, "instrument.save", {{"id", "other"}});
    ok(*f.s, "instrument.copy", {{"from", "other"}, {"id", "other_copy"}});
    ok(*f.s, "blueprint.new", {{"title", "Cut"}});
    ok(*f.s, "instrument.save", {{"id", "cut"}});
    f.s.reset();
    const auto folder = fs::path(f.ws) / "instruments/cut";
    fs::remove_all(folder);
    write_text(f.ws + "/.caliper-bundled-files.json", json{{".caliper-removed/cut", command_sha256_hex("cut")}}.dump());
    std::vector<std::string> notes;
    SessionOptions options;
    options.on_instrument_warning = [&](const std::string& note) { notes.push_back(note); };
    f.reopen(std::move(options));
    CHECK_FALSE(f.s->open_blueprint());
    REQUIRE(notes.size() == 1);
    CHECK(notes[0].find("cut") != std::string::npos);
    CHECK(notes[0].find("deleted the instrument") != std::string::npos);
    ok(*f.s, "history.undo");
    CHECK_FALSE(fs::exists(fs::path(f.ws) / "instruments/other_copy"));
    CHECK_FALSE(fs::exists(folder));
}

TEST_CASE("a restart after an unedited blueprint's folder was deleted outside Caliper keeps the blueprint to save again") {
    Fixture f("restore-file-deleted");
    ok(*f.s, "blueprint.new", {{"title", "Deleted"}});
    ok(*f.s, "instrument.save", {{"id", "deleted"}});
    const auto text = f.s->open_blueprint()->text;
    f.s.reset();
    fs::remove_all(fs::path(f.ws) / "instruments/deleted");
    f.reopen();
    REQUIRE(f.s->open_blueprint());
    CHECK(f.s->open_blueprint()->text == text);
    CHECK(f.s->open_blueprint()->dirty);
}

TEST_CASE("a restart after another instrument was deleted by a demo update keeps a blueprint whose folder the person deleted") {
    Fixture f("restore-other-removed");
    ok(*f.s, "blueprint.new", {{"title", "Mine"}});
    ok(*f.s, "instrument.save", {{"id", "mine"}});
    const auto text = f.s->open_blueprint()->text;
    f.s.reset();
    fs::remove_all(fs::path(f.ws) / "instruments/mine");
    write_text(f.ws + "/.caliper-bundled-files.json", json{{".caliper-removed/other", command_sha256_hex("other")}}.dump());
    f.reopen();
    REQUIRE(f.s->open_blueprint());
    CHECK(f.s->open_blueprint()->text == text);
    CHECK(f.s->open_blueprint()->dirty);
}

TEST_CASE("a restart after a demo update deleted the instrument of an edited open blueprint keeps the edits as unsaved changes") {
    Fixture f("restore-deleted-edited");
    ok(*f.s, "blueprint.new", {{"title", "Cut"}});
    ok(*f.s, "instrument.save", {{"id", "cut"}});
    ok(*f.s, "source.add", {{"id", "rows"}, {"sql", "SELECT 1"}});
    const auto edited = f.s->open_blueprint()->text;
    f.s.reset();
    fs::remove_all(fs::path(f.ws) / "instruments/cut");
    write_text(f.ws + "/.caliper-bundled-files.json", json{{".caliper-removed/cut", command_sha256_hex("cut")}}.dump());
    f.reopen();
    REQUIRE(f.s->open_blueprint());
    CHECK(f.s->open_blueprint()->text == edited);
    CHECK(f.s->open_blueprint()->dirty);
}

TEST_CASE("a restart after a demo update renamed Morph to Decision Boundary migrates the open document and history cleanly") {
    auto write_instrument = [](const std::string& ws, const std::string& id, const std::string& manifest_id,
                               const std::string& title) -> std::pair<std::string, std::string> {
        const std::string manifest = "[instrument]\nid = \"" + manifest_id + "\"\nname = \"" + title +
                                     "\"\nversion = \"0.1.0\"\nkind = \"blueprint\"\nblueprint = \"" + id +
                                     ".blueprint.toml\"\n";
        const std::string bp = "caliper_blueprint = 4\n\n[instrument]\ntitle = \"" + title + "\"\n";
        write_text(ws + "/instruments/" + id + "/" + id + ".caliper.toml", manifest);
        write_text(ws + "/instruments/" + id + "/" + id + ".blueprint.toml", bp);
        return {manifest, bp};
    };

    {
        Fixture f("restore-renamed-morph-open");
        const auto [other_m, other_b] = write_instrument(f.ws, "other", "ai.caliperapp.other", "Other");
        write_instrument(f.ws, "morph", "ai.caliperapp.morph", "Morph");
        ok(*f.s, "instrument.open", {{"id", "other"}});
        ok(*f.s, "instrument.open", {{"id", "morph"}});
        REQUIRE(f.s->open_blueprint());
        REQUIRE(f.s->open_blueprint()->id == std::optional<std::string>("morph"));
        f.s.reset();

        fs::remove_all(fs::path(f.ws) / "instruments/morph");
        const auto [db_m, db_b] =
            write_instrument(f.ws, "decision_boundary", "ai.caliperapp.decision-boundary", "Decision Boundary");
        write_text(f.ws + "/.caliper-bundled-files.json",
                   json{{".caliper-removed/morph", command_sha256_hex("morph")},
                        {"instruments/other/other.caliper.toml", command_sha256_hex(other_m)},
                        {"instruments/other/other.blueprint.toml", command_sha256_hex(other_b)},
                        {"instruments/decision_boundary/decision_boundary.caliper.toml", command_sha256_hex(db_m)},
                        {"instruments/decision_boundary/decision_boundary.blueprint.toml", command_sha256_hex(db_b)}}
                       .dump());

        std::vector<std::string> notes;
        SessionOptions options;
        options.on_instrument_warning = [&](const std::string& note) { notes.push_back(note); };
        f.reopen(std::move(options));
        CHECK(notes.empty());
        REQUIRE(f.s->open_blueprint());
        CHECK(f.s->open_blueprint()->id == std::optional<std::string>("decision_boundary"));
        CHECK(f.s->open_blueprint()->path ==
              std::optional<std::string>("instruments/decision_boundary/decision_boundary.blueprint.toml"));
        CHECK(f.s->open_blueprint()->blueprint.instrument.title == std::optional<std::string>("Decision Boundary"));
        CHECK_FALSE(f.s->open_blueprint()->dirty);

        ok(*f.s, "history.undo");
        REQUIRE(f.s->open_blueprint());
        CHECK(f.s->open_blueprint()->id == std::optional<std::string>("other"));
        CHECK_FALSE(f.s->open_blueprint()->dirty);

        ok(*f.s, "history.redo");
        REQUIRE(f.s->open_blueprint());
        CHECK(f.s->open_blueprint()->id == std::optional<std::string>("decision_boundary"));
        CHECK(f.s->open_blueprint()->blueprint.instrument.title == std::optional<std::string>("Decision Boundary"));
        CHECK_FALSE(f.s->open_blueprint()->dirty);
    }

    {
        Fixture f("restore-renamed-morph-history");
        const auto [other_m, other_b] = write_instrument(f.ws, "other", "ai.caliperapp.other", "Other");
        write_instrument(f.ws, "morph", "ai.caliperapp.morph", "Morph");
        ok(*f.s, "instrument.open", {{"id", "morph"}});
        ok(*f.s, "instrument.open", {{"id", "other"}});
        f.s.reset();

        fs::remove_all(fs::path(f.ws) / "instruments/morph");
        const auto [db_m, db_b] =
            write_instrument(f.ws, "decision_boundary", "ai.caliperapp.decision-boundary", "Decision Boundary");
        write_text(f.ws + "/.caliper-bundled-files.json",
                   json{{".caliper-removed/morph", command_sha256_hex("morph")},
                        {"instruments/other/other.caliper.toml", command_sha256_hex(other_m)},
                        {"instruments/other/other.blueprint.toml", command_sha256_hex(other_b)},
                        {"instruments/decision_boundary/decision_boundary.caliper.toml", command_sha256_hex(db_m)},
                        {"instruments/decision_boundary/decision_boundary.blueprint.toml", command_sha256_hex(db_b)}}
                       .dump());

        std::vector<std::string> notes;
        SessionOptions options;
        options.on_instrument_warning = [&](const std::string& note) { notes.push_back(note); };
        f.reopen(std::move(options));
        CHECK(notes.empty());
        REQUIRE(f.s->open_blueprint());
        CHECK(f.s->open_blueprint()->id == std::optional<std::string>("other"));
        CHECK_FALSE(f.s->open_blueprint()->dirty);

        ok(*f.s, "history.undo");
        REQUIRE(f.s->open_blueprint());
        CHECK(f.s->open_blueprint()->id == std::optional<std::string>("decision_boundary"));
        CHECK(f.s->open_blueprint()->blueprint.instrument.title == std::optional<std::string>("Decision Boundary"));
        CHECK_FALSE(f.s->open_blueprint()->dirty);

        ok(*f.s, "history.redo");
        REQUIRE(f.s->open_blueprint());
        CHECK(f.s->open_blueprint()->id == std::optional<std::string>("other"));
        CHECK_FALSE(f.s->open_blueprint()->dirty);
    }

    {
        Fixture f("restore-renamed-morph-edited");
        write_instrument(f.ws, "morph", "ai.caliperapp.morph", "Morph");
        ok(*f.s, "instrument.open", {{"id", "morph"}});
        ok(*f.s, "source.add", {{"id", "rows"}, {"sql", "SELECT 1"}});
        const auto edited = f.s->open_blueprint()->text;
        f.s.reset();

        fs::remove_all(fs::path(f.ws) / "instruments/morph");
        const auto [db_m, db_b] =
            write_instrument(f.ws, "decision_boundary", "ai.caliperapp.decision-boundary", "Decision Boundary");
        write_text(f.ws + "/.caliper-bundled-files.json",
                   json{{".caliper-removed/morph", command_sha256_hex("morph")},
                        {"instruments/decision_boundary/decision_boundary.caliper.toml", command_sha256_hex(db_m)},
                        {"instruments/decision_boundary/decision_boundary.blueprint.toml", command_sha256_hex(db_b)}}
                       .dump());

        std::vector<std::string> notes;
        SessionOptions options;
        options.on_instrument_warning = [&](const std::string& note) { notes.push_back(note); };
        f.reopen(std::move(options));
        CHECK(notes.empty());
        REQUIRE(f.s->open_blueprint());
        CHECK(f.s->open_blueprint()->id == std::optional<std::string>("morph"));
        CHECK(f.s->open_blueprint()->text == edited);
        CHECK(f.s->open_blueprint()->dirty);
    }
}
