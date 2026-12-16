// Tests of the stand-in's HTTP server, in process: the two endpoints, every
// check of the request in its order with its status, hostile heads and
// bodies, the origins and the approval waits, the connection bound, and the
// API file and the token helpers.
#include <caliper_builder/session/command_server.h>
#include <caliper_builder/session/session.h>

#include <caliper_builder/commands/journal.h>
#include <caliper_builder/mcp/loopback_http.h>

#include <doctest/doctest.h>

#include <atomic>
#include <thread>

#include "helpers.h"

#ifndef _WIN32
#include <sys/stat.h>
#endif

using namespace caliper_builder;
using namespace session_test;
using nlohmann::json;

#ifndef _WIN32

namespace {

// A session, a drain loop on a thread of its own and a server.
struct Served {
    std::unique_ptr<Session> s;
    std::unique_ptr<CommandServer> server;
    std::atomic<bool> stop{false};
    std::thread drainer;
    std::string token = generate_session_token();
    int port = 0;

    explicit Served(const std::string& name, CommandServerOptions options = {}, bool auto_drain = true,
                    SessionOptions session_options = {}) {
        s = open_session(fresh_dir(name) + "/workspace", std::move(session_options));
        options.token = token;
        server = std::make_unique<CommandServer>(s->queue(), options);
        REQUIRE(server->start().ok());
        port = server->port();
        if (auto_drain) drainer = std::thread([this] {
            while (!stop.load()) {
                s->queue().drain();
                std::this_thread::yield();
            }
        });
    }
    ~Served() {
        s->queue().shutdown();
        server->stop();
        stop.store(true);
        if (drainer.joinable()) drainer.join();
    }

    HttpReply post(const std::string& name, const json& args, const std::vector<std::string>& extra = {}) {
        return http(port, "POST", "/v0/commands/" + name, token, args.dump(), extra);
    }
};

bool has_header(const HttpReply& r, const std::string& line) { return r.head.find(line) != std::string::npos; }

}  // namespace

TEST_CASE("GET /v0/commands gives the descriptor table and POST runs a command") {
    Served sv("server-basic");
    const HttpReply list = http(sv.port, "GET", "/v0/commands", sv.token);
    CHECK(list.status == 200);
    // The token is mcp's: the table without the person's undo and redo.
    json shown = command_table_to_json();
    json kept = json::array();
    for (const auto& c : shown["commands"])
        if (c["agents"] == true) kept.push_back(c);
    shown["commands"] = kept;
    CHECK(list.json_body() == shown);
    CHECK(has_header(list, "Cache-Control: no-store"));
    CHECK(has_header(list, "X-Content-Type-Options: nosniff"));
    CHECK(has_header(list, "Connection: close"));
    CHECK(list.body.find(sv.token) == std::string::npos);
    // A GET may carry the token in its query; a POST may not.
    CHECK(http(sv.port, "GET", "/v0/commands?token=" + sv.token, "").status == 200);
    CHECK(http(sv.port, "POST", "/v0/commands/blueprint.get?token=" + sv.token, "", "{}").status == 401);

    const HttpReply made = sv.post("blueprint.new", {{"title", "Web"}}, {"X-Caliper-Origin: mcp", "X-Caliper-Group: turn-1"});
    CHECK(made.status == 200);
    const json env = made.json_body();
    CHECK(env["ok"] == true);
    CHECK(env["id"].get<std::string>().rfind("http-", 0) == 0);
    CHECK(env["result"]["text"].get<std::string>().find("title = \"Web\"") != std::string::npos);
    const HttpReply got = sv.post("blueprint.get", json::object());
    CHECK(got.json_body()["result"]["id"].is_null());
    CHECK(got.json_body()["result"]["json"]["instrument"]["title"] == "Web");
    // A failure is still HTTP 200, with the envelope.
    const HttpReply failed = sv.post("panel.remove", {{"id", "none"}});
    CHECK(failed.status == 200);
    CHECK(failed.json_body()["error"]["code"] == "panel.not_found");
    const HttpReply unknown = sv.post("panel.explode", json::object());
    CHECK(unknown.status == 200);
    CHECK(unknown.json_body()["error"]["code"] == "command.unknown");
    const HttpReply journal = sv.post("history.list", json::object());
    CHECK(journal.json_body()["result"]["undo"][0]["origin"] == "mcp");
    CHECK(journal.json_body()["result"]["undo"][0]["group"] == "turn-1");
}

TEST_CASE("one Undo removes the consecutive edits of an agent turn") {
    Served sv("server-turn");
    sv.s->set_review(CommandOrigin::mcp, false);
    ok(*sv.s, "blueprint.new", {{"title", "Turn"}});
    const auto before = sv.s->open_blueprint()->text;
    const auto panel = [](const std::string& id) {
        return json{{"id", id}, {"primitive", "text"}, {"options", {{"text", id}}}};
    };
    const auto shared = sv.token;
    mcp::HttpRequest open;
    open.target = "/v0/mcp/connection";
    open.headers.push_back({"Authorization", "Bearer " + shared});
    const auto connect = [&](mcp::HttpConnection& socket) {
        const auto r = mcp::loopback_http_request("127.0.0.1", sv.port, open, {}, nullptr, &socket);
        REQUIRE(r.status == 200);
        return r.body;
    };
    mcp::HttpConnection socket;
    sv.token = connect(socket);
    const std::vector<std::string> turn{"X-Caliper-Turn: prompt"};
    REQUIRE(sv.post("panel.create", panel("first"), turn).json_body()["ok"] == true);
    REQUIRE(sv.post("panel.create", panel("second"), turn).json_body()["ok"] == true);
    SUBCASE("three edits make one step") {
        REQUIRE(sv.post("panel.create", panel("third"), turn).json_body()["ok"] == true);
        const auto after = sv.s->open_blueprint()->text;
        const auto history = sv.s->registry().history_snapshot();
        const auto& step = history.undo_stack().back();
        REQUIRE(step.records.size() == 1);
        CHECK(step.records.front().undo.kind == UndoRecord::kBlueprintChange);
        CHECK(step.records.front().undo.merged_redo.is_null());
        CHECK(step.seqs().size() == 3);
        CHECK(ok(*sv.s, "history.undo")["steps"][0]["count"] == 3);
        CHECK(sv.s->open_blueprint()->text == before);
        CHECK(ok(*sv.s, "history.redo")["steps"][0]["count"] == 3);
        CHECK(sv.s->open_blueprint()->text == after);
    }
    SUBCASE("a person's edit splits the turn") {
        ok(*sv.s, "panel.create", panel("person"));
        REQUIRE(sv.post("panel.create", panel("third"), turn).json_body()["ok"] == true);
        CHECK(ok(*sv.s, "history.undo")["steps"][0]["count"] == 1);
        CHECK(sv.s->open_blueprint()->blueprint.panels.size() == 3);
        CHECK(ok(*sv.s, "history.undo")["steps"][0]["origin"] == "ui");
        CHECK(ok(*sv.s, "history.undo")["steps"][0]["count"] == 2);
    }
    SUBCASE("the same hint on another connection starts a separate step") {
        mcp::HttpConnection other;
        sv.token = connect(other);
        REQUIRE(sv.post("panel.create", panel("other"), turn).json_body()["ok"] == true);
        CHECK(ok(*sv.s, "history.undo")["steps"][0]["count"] == 1);
        CHECK(ok(*sv.s, "history.undo")["steps"][0]["count"] == 2);
    }
    SUBCASE("raw HTTP requests with a shared token have separate steps") {
        sv.token = shared;
        REQUIRE(sv.post("panel.create", panel("raw-one"), turn).json_body()["ok"] == true);
        REQUIRE(sv.post("panel.create", panel("raw-two"), turn).json_body()["ok"] == true);
        const std::vector<std::string> group{"X-Caliper-Group: raw"};
        REQUIRE(sv.post("panel.create", panel("raw-three"), group).json_body()["ok"] == true);
        REQUIRE(sv.post("panel.create", panel("raw-four"), group).json_body()["ok"] == true);
        const auto steps = ok(*sv.s, "history.list")["undo"];
        for (unsigned i = 0; i < 4; ++i) CHECK(steps[i]["count"] == 1);
        CHECK(steps[4]["count"] == 2);
    }
    SUBCASE("an explicit label is local to one connection") {
        const std::vector<std::string> group{"X-Caliper-Group: named"};
        REQUIRE(sv.post("panel.create", panel("a"), group).json_body()["ok"] == true);
        REQUIRE(sv.post("panel.create", panel("b"), {"X-Caliper-Group: named", "X-Caliper-Turn: next"}).json_body()["ok"] == true);
        mcp::HttpConnection other;
        sv.token = connect(other);
        REQUIRE(sv.post("panel.create", panel("c"), group).json_body()["ok"] == true);
        const auto steps = ok(*sv.s, "history.list")["undo"];
        CHECK(steps[0]["group"] == "named");
        CHECK(steps[0]["count"] == 1);
        CHECK(steps[1]["group"] == "named");
        CHECK(steps[1]["count"] == 2);
    }
    SUBCASE("an explicit group ends the outside run") {
        REQUIRE(sv.post("panel.create", panel("explicit"), {"X-Caliper-Group: named"}).json_body()["ok"] == true);
        REQUIRE(sv.post("panel.create", panel("third"), turn).json_body()["ok"] == true);
        const auto steps = ok(*sv.s, "history.list")["undo"];
        CHECK(steps[0]["count"] == 1);
        CHECK(steps[1]["group"] == "named");
        CHECK(steps[2]["count"] == 2);
    }
}

TEST_CASE("each check of a request answers with its status") {
    Served sv("server-checks");
    const std::string host = "Host: 127.0.0.1:" + std::to_string(sv.port) + "\r\n";
    const std::string auth = "Authorization: Bearer " + sv.token + "\r\n";

    const HttpReply no_token = http(sv.port, "GET", "/v0/commands", "");
    CHECK(no_token.status == 401);
    CHECK(has_header(no_token, "WWW-Authenticate: Bearer"));
    CHECK(http(sv.port, "GET", "/v0/commands", sv.token + "x").status == 401);
    CHECK(http(sv.port, "GET", "/v0/commands", sv.token.substr(1)).status == 401);
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/1.1\r\nHost: example.com:" + std::to_string(sv.port) + "\r\n" + auth + "\r\n")
              .status == 403);
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/1.1\r\nHost: 127.0.0.1:1\r\n" + auth + "\r\n").status == 403);
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/1.1\r\n" + auth + "\r\n").status == 403);
    CHECK(http(sv.port, "GET", "/v0/commands", sv.token, "", {"Origin: https://evil.example"}).status == 403);
    CHECK(http(sv.port, "GET", "/v0/commands", sv.token, "", {"Origin: http://localhost.evil.example"}).status == 403);
    CHECK(http(sv.port, "GET", "/v0/commands", sv.token, "", {"Origin: http://localhost:5173"}).status == 200);
    CHECK(http(sv.port, "GET", "/v0/commands", sv.token, "", {"Origin: null"}).status == 200);
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/1.1\r\nHost: LOCALHOST:" + std::to_string(sv.port) + "\r\n" + auth +
                                "\r\n")
              .status == 200);

    CHECK(http(sv.port, "GET", "/v0/info", sv.token).status == 404);
    CHECK(http(sv.port, "POST", "/v0/commands/a/b", sv.token, "{}").status == 404);
    CHECK(http(sv.port, "POST", "/v0/commands/", sv.token, "{}").status == 404);
    const HttpReply wrong_method = http(sv.port, "GET", "/v0/commands/blueprint.get", sv.token);
    CHECK(wrong_method.status == 405);
    CHECK(has_header(wrong_method, "Allow: POST"));
    CHECK(http(sv.port, "POST", "/v0/commands", sv.token, "{}").status == 405);

    CHECK(http_raw(sv.port, "POST /v0/commands/blueprint.get HTTP/1.1\r\n" + host + auth + "Content-Type: application/json\r\n\r\n{}")
              .status == 411);
    CHECK(http(sv.port, "POST", "/v0/commands/blueprint.get", sv.token, "{}", {}).status == 200);
    CHECK(http_raw(sv.port, "POST /v0/commands/blueprint.get HTTP/1.1\r\n" + host + auth +
                                "Content-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}")
              .status == 415);
    CHECK(http_raw(sv.port, "POST /v0/commands/blueprint.get HTTP/1.1\r\n" + host + auth +
                                "Content-Type: Application/JSON; charset=utf-8\r\nContent-Length: 2\r\n\r\n{}")
              .status == 200);
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/1.1\r\n" + host + auth + "Content-Length: 2\r\n\r\n{}").status == 413);
    const std::string big(std::size_t(1) << 20 | 1, ' ');
    CHECK(http(sv.port, "POST", "/v0/commands/blueprint.get", sv.token, big).status == 413);
    CHECK(http_raw(sv.port, "POST /v0/commands/blueprint.get HTTP/1.1\r\n" + host + auth +
                                "Content-Type: application/json\r\nContent-Length: 99999999999999999999\r\n\r\n")
              .status == 413);
    CHECK(http_raw(sv.port, "POST /v0/commands/blueprint.get HTTP/1.1\r\n" + host + auth +
                                "Content-Type: application/json\r\nContent-Length: -1\r\n\r\n")
              .status == 400);
    CHECK(http(sv.port, "POST", "/v0/commands/blueprint.get", sv.token, "{nope").status == 400);
    const HttpReply array = http(sv.port, "POST", "/v0/commands/blueprint.get", sv.token, "[1, 2]");
    CHECK(array.status == 200);
    CHECK(array.json_body()["error"]["code"] == "command.invalid_args");
    const HttpReply deep = http(sv.port, "POST", "/v0/commands/blueprint.get", sv.token,
                                "{\"a\":" + std::string(100000, '[') + std::string(100000, ']') + "}");
    CHECK(deep.status == 200);
    CHECK(deep.json_body()["error"]["code"] == "command.invalid_args");
    const HttpReply bad_args = sv.post("catalog.list", {{"limit", 5000}});
    CHECK(bad_args.json_body()["error"]["where"] == "args.limit");
    CHECK(sv.post("blueprint.get", json::object(), {"X-Caliper-Origin: ui"}).status == 400);
    CHECK(sv.post("blueprint.get", json::object(), {"X-Caliper-Origin: builder"}).status == 400);
    CHECK(sv.post("blueprint.get", json::object(), {"X-Caliper-Group: bad group"}).json_body()["error"]["code"] ==
          "command.invalid_invocation");

    // Hostile heads.
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/1.1\r\n" + host + auth + "X-Big: " + std::string(20000, 'a') + "\r\n\r\n")
              .status == 431);
    CHECK(http_raw(sv.port, "GET  /v0/commands HTTP/1.1\r\n" + host + auth + "\r\n").status == 400);
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/2.0\r\n" + host + auth + "\r\n").status == 400);
    CHECK(http_raw(sv.port, "get /v0/commands HTTP/1.1\r\n" + host + auth + "\r\n").status == 400);
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/1.1\r\n" + host + host + auth + "\r\n").status == 400);
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/1.1\r\n" + host + auth + " folded\r\n\r\n").status == 400);
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/1.1\r\n" + host + auth + "Bad\x01Header: x\r\n\r\n").status == 400);
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/1.1\n" + host + auth + "\r\n").status == 400);
    CHECK(http_raw(sv.port, "POST /v0/commands/blueprint.get HTTP/1.1\r\n" + host + auth +
                                "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n")
              .status == 501);
    // A client that goes away before its head is complete gets nothing.
    CHECK(http_raw(sv.port, "GET /v0/commands HTTP/1.1\r\n" + host).status == 0);
    // Every request of this test got an answer but the last, whose client went
    // away before its head was complete: 40 of the 41.
    CHECK(sv.server->served() == 40);
}

TEST_CASE("HTTP input expiry answers 408 and output expiry closes the connection") {
    CommandServerOptions options;
    SUBCASE("the complete head has one limit") { options.head_timeout_ms = 0; }
    SUBCASE("an incomplete body exhausts its read interval") { options.body_timeout_ms = 0; }
    SUBCASE("an exhausted output interval sends no response") { options.write_timeout_ms = 0; }
    Served sv("server-io-expiry", options);
    const std::string host = "Host: 127.0.0.1:" + std::to_string(sv.port) + "\r\n";
    const std::string request = options.head_timeout_ms == 0
                                    ? "GET /v0/commands HTTP/1.1\r\n" + host
                                    : "POST /v0/commands/blueprint.get HTTP/1.1\r\n" + host +
                                          "Authorization: Bearer " + sv.token +
                                          "\r\nContent-Type: application/json\r\nContent-Length: 10\r\n\r\n{}";
    // A zero interval is already exhausted. The test waits for the response or close event.
    if (options.write_timeout_ms == 0) {
        const auto reply = http(sv.port, "GET", "/v0/commands", sv.token);
        CHECK(reply.status == 0);
        CHECK(reply.body.empty());
    } else {
        const auto reply = http_raw(sv.port, request, -1, false);
        CHECK(reply.status == 408);
        CHECK(reply.json_body()["error"] == (options.head_timeout_ms == 0 ? "The request did not arrive in time."
                                                                        : "The body did not arrive in time."));
    }
}

TEST_CASE("a call that needs approval waits for mcp and agent and answers at once for api") {
    // The queue's existing clock tests an explicit approval wait without a real delay.
    std::atomic<std::int64_t> clock_ms{0};
    SessionOptions session_options;
    session_options.queue.now = [&] {
        return std::chrono::steady_clock::time_point(std::chrono::milliseconds(clock_ms.load()));
    };
    Served sv("server-approval", {}, true, std::move(session_options));
    auto extra = [&](CommandOrigin origin, std::chrono::milliseconds wait) {
        CommandServerOptions o;
        o.token = generate_session_token();
        o.origin = origin;
        o.approval_wait = wait;
        auto server = std::make_unique<CommandServer>(sv.s->queue(), o);
        REQUIRE(server->start().ok());
        return std::make_pair(std::move(server), o.token);
    };
    const auto approval_wait = CommandServerOptions{}.approval_wait;
    auto api = extra(CommandOrigin::api, approval_wait);
    auto agent = extra(CommandOrigin::agent, approval_wait);
    auto post_to = [](const std::pair<std::unique_ptr<CommandServer>, std::string>& to, const std::string& name,
                      const json& args) {
        return http(to.first->port(), "POST", "/v0/commands/" + name, to.second, args.dump()).json_body();
    };
    write_text(sv.s->workspace() + "/data/a.csv", "x\n1\n");
    REQUIRE(sv.post("data.import", {{"paths", {"data/a.csv"}}, {"run", false}}).json_body()["ok"] == true);

    // api: command.needs_approval with the id, at once.
    const json now = post_to(api, "loader.run", {{"id", "a"}});
    CHECK(now["error"]["code"] == "command.needs_approval");
    CHECK(now["error"]["approval"].is_string());

    // mcp: held until the person decides, first approved, then denied.
    auto decide_mcp = [&](bool allow) {
        for (;;) {
            for (const auto& p : sv.s->registry().pending_approvals())
                if (p.invocation.origin == CommandOrigin::mcp) {
                    if (allow) sv.s->queue().approve(p.approval);
                    else sv.s->queue().deny(p.approval);
                    return true;
                }
            std::this_thread::yield();
        }
    };
    bool decided = false;
    std::thread approver([&] { decided = decide_mcp(true); });
    const json held = sv.post("loader.run", {{"id", "a"}}).json_body();
    approver.join();
    CHECK(decided);
    CHECK(held["ok"] == true);
    CHECK(held["result"]["outputs"][0]["id"] == "table:a");
    std::thread denier([&] { decided = decide_mcp(false); });
    const json denied = sv.post("loader.delete", {{"id", "a"}}).json_body();
    denier.join();
    CHECK(decided);
    CHECK(denied["error"]["code"] == "command.denied");

    // agent: the explicit caller wait expires after the queue registers it.
    std::thread expire([&] {
        for (;;) {
            for (const auto& p : sv.s->registry().pending_approvals()) {
                if (p.invocation.origin != CommandOrigin::agent) continue;
                if (!sv.s->queue().approval_time_left(p.approval)) continue;
                clock_ms.fetch_add(approval_wait.count());
                return;
            }
            std::this_thread::yield();
        }
    });
    const json late = post_to(agent, "loader.delete", {{"id", "a"}});
    expire.join();
    CHECK(late["error"]["code"] == "command.approval_timeout");
    api.first->stop();
    agent.first->stop();
}

TEST_CASE("the server's origin is fixed when it starts, and X-Caliper-Origin cannot change it") {
    Served sv("server-origin");
    {
        // A server for ui, builder or viewer is refused: no token is theirs.
        CommandServerOptions o;
        o.token = generate_session_token();
        for (CommandOrigin bad : {CommandOrigin::ui, CommandOrigin::builder, CommandOrigin::viewer}) {
            o.origin = bad;
            CommandServer refused(sv.s->queue(), o);
            CHECK(refused.start().code == "server.bad_origin");
        }
    }
    // A call without the header runs under the server's origin, mcp by default.
    REQUIRE(sv.post("blueprint.new", json::object()).json_body()["ok"] == true);
    const JournalRead read = read_journal(sv.s->workspace() + "/journal/commands.jsonl");
    REQUIRE(!read.events.empty());
    CHECK(read.events.back().origin == CommandOrigin::mcp);
    // A header that names another origin is refused; the server's own is accepted.
    CHECK(sv.post("blueprint.get", json::object(), {"X-Caliper-Origin: agent"}).status == 400);
    CHECK(sv.post("blueprint.get", json::object(), {"X-Caliper-Origin: api"}).status == 400);
    CHECK(sv.post("blueprint.get", json::object(), {"X-Caliper-Origin: mcp"}).status == 200);
}

TEST_CASE("connections beyond the bound get 503") {
    CommandServerOptions options;
    options.max_connections = 1;
    Served sv("server-busy", options, false);
    // The queued command proves that the first connection holds the one slot.
    HttpReply first;
    std::thread held([&] { first = sv.post("blueprint.new", {{"title", "Held"}}); });
    while (!sv.s->queue().peek()) std::this_thread::yield();
    const HttpReply busy = http(sv.port, "GET", "/v0/commands", sv.token);
    CHECK(busy.status == 503);
    CHECK(busy.json_body()["error"] == "Too many connections; try again.");
    CHECK(has_header(busy, "Retry-After: 1"));
    sv.s->queue().drain();
    held.join();
    CHECK(first.status == 200);
    CHECK(first.json_body()["ok"] == true);
    CHECK(first.json_body()["result"]["text"].get<std::string>().find("title = \"Held\"") != std::string::npos);
}

TEST_CASE("the API file is private and removed only by its owner, and tokens are well formed") {
    const std::string dir = fresh_dir("api-file") + "/data";
    std::string path;
    REQUIRE(write_api_file(dir, 4242, "tok", &path).ok());
    struct stat st;
    REQUIRE(::stat(path.c_str(), &st) == 0);
    CHECK((st.st_mode & 0777) == 0600);
    const json api = json::parse(read_text(path));
    CHECK(api["version"] == 1);
    CHECK(api["port"] == 4242);
    CHECK(api["token"] == "tok");
    CHECK(api["url"] == "http://127.0.0.1:4242/v0");
    CHECK(api["pid"] == static_cast<std::int64_t>(::getpid()));
    // Another process's file is left alone.
    write_text(path, json{{"version", 1}, {"pid", 1}, {"port", 1}, {"token", "x"}, {"url", "u"}}.dump());
    remove_api_file(path);
    CHECK(fs::exists(path));
    REQUIRE(write_api_file(dir, 4242, "tok", &path).ok());
    remove_api_file(path);
    CHECK(!fs::exists(path));
    CHECK(write_api_file(path + "/sub/deeper", 1, "t", &path).code == "server.io");

    const std::string a = generate_session_token();
    const std::string b = generate_session_token();
    CHECK(a.size() == 32);
    CHECK(a != b);
    for (char c : a) CHECK((std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_'));
    CHECK(token_equal(a, a));
    CHECK(!token_equal(a, b));
    CHECK(!token_equal(a, a.substr(0, 31)));
    CHECK(!token_equal("", a));

    CommandServerOptions options;  // no token
    auto s = open_session(fresh_dir("server-no-token") + "/workspace");
    CommandServer server(s->queue(), options);
    CHECK(server.start().code == "server.no_token");
}

#endif
