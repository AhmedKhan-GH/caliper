// Progress-watchdog tests for caliper_builder::mcp::AppClient and ServerOptions.
// POSIX only.
#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/mcp/app_client.h>
#include <caliper_builder/mcp/server.h>

#include "fake_http.h"
#include "schema_sample.h"

#include <doctest/doctest.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <unistd.h>

using namespace caliper_builder;
using namespace caliper_builder::mcp;
using caliper_builder::mcp::test::FakeConnection;
using caliper_builder::mcp::test::FakeHttpServer;
using caliper_builder::mcp::test::FakeRequest;
using nlohmann::json;
namespace fs = std::filesystem;

namespace {

struct ScopedEnv {
    std::string name;
    bool had_value = false;
    std::string old_value;

    explicit ScopedEnv(const char* key) : name(key) {
        if (const char* v = std::getenv(key)) {
            had_value = true;
            old_value = v;
        }
    }
    ~ScopedEnv() { restore(); }

    void set(const char* value) const { ::setenv(name.c_str(), value, 1); }
    void unset() const { ::unsetenv(name.c_str()); }

    void restore() const {
        if (had_value) ::setenv(name.c_str(), old_value.c_str(), 1);
        else ::unsetenv(name.c_str());
    }
};

const CommandDescriptor* find_command(const std::string& name) {
    for (const auto& d : command_table()) {
        if (d.name == name) return &d;
    }
    return nullptr;
}

void write_chunks(FakeConnection& c, const std::string& body, int parts, int interval_ms) {
    if (!c.write("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n")) return;
    const std::size_t chunk_size = (body.size() + static_cast<std::size_t>(parts) - 1) / static_cast<std::size_t>(parts);
    std::size_t offset = 0;
    for (int i = 0; i < parts && offset < body.size(); ++i) {
        c.sleep_ms(interval_ms);
        const std::size_t take = std::min(chunk_size, body.size() - offset);
        if (!c.write(body.substr(offset, take))) return;
        offset += take;
    }
}

}  // namespace

TEST_CASE("AppClientOptions and ServerOptions default to default_mcp_silence_ms") {
    ScopedEnv mcp_env("CALIPER_MCP_SILENCE_MS");
    ScopedEnv global_env("CALIPER_WATCHDOG_SILENCE_MS");
    mcp_env.unset();
    global_env.unset();

    const AppClientOptions ao;
    CHECK(ao.app_timeout_ms == 30000);
    CHECK(ao.table_timeout_ms == 30000);
    const ServerOptions so;
    CHECK(so.app_timeout_ms == 30000);
    CHECK(so.table_timeout_ms == 30000);

    mcp_env.set("21000");
    const AppClientOptions ao_env;
    CHECK(ao_env.app_timeout_ms == 21000);
    CHECK(ao_env.table_timeout_ms == 21000);
    const ServerOptions so_env;
    CHECK(so_env.app_timeout_ms == 21000);
    CHECK(so_env.table_timeout_ms == 21000);
}

TEST_CASE("AppClient streams responses past silence limit and reports mcp.timeout on silence") {
    const CommandDescriptor* info = find_command("app.info");
    REQUIRE(info != nullptr);
    const json info_payload = test::sample_for_schema(info->result);
    const std::string info_body = info_payload.dump();
    const std::string table_body = command_table_to_json().dump();
    const std::string token = "abcdefghijklmnopqrstuvwxyz012345";

    std::promise<void> handshake;
    std::atomic<bool> stall_info{false};
    FakeHttpServer server;
    REQUIRE(server.start([&](const FakeRequest& req, FakeConnection& c) {
        if (req.header("authorization") != "Bearer " + token) {
            c.write(test::http_response(401, "application/json", "{\"error\":\"unauthorized\"}"));
            return;
        }
        if (req.target == "/v0/mcp/connection") {
            handshake.set_value();
            while (!c.peer_closed()) c.sleep_ms(10);
            return;
        }
        if (req.method == "GET" && req.target == "/v0/commands") {
            write_chunks(c, table_body, 20, 35);
            return;
        }
        if (req.method == "GET" && req.target == "/v0/info") {
            if (stall_info.load()) {
                c.sleep_ms(2000);
                return;
            }
            write_chunks(c, info_body, 20, 35);
            return;
        }
        c.write(test::http_response(404, "application/json", "{\"error\":\"not found\"}"));
    }));

    const fs::path dir = fs::path(CALIPER_BUILDER_TEST_TMP) / "app_client_watchdog";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const fs::path api_path = dir / "api.json";
    {
        const json api_doc = {{"version", 1},
                              {"pid", int(::getpid())},
                              {"port", server.port()},
                              {"token", token},
                              {"url", "http://127.0.0.1:" + std::to_string(server.port()) + "/v0"}};
        std::ofstream out(api_path);
        out << api_doc.dump();
    }

    AppClientOptions opts;
    opts.api_file = api_path.string();
    opts.app_timeout_ms = 450;
    opts.table_timeout_ms = 450;
    AppClient client(opts, [](const std::string&) {});

    // Streamed command table (> 250 ms across 7 chunks, > 120 ms silence limit) succeeds.
    const auto table = client.table();
    REQUIRE(table != nullptr);
    CHECK(table->source == "app");

    // Streamed app.info response (> 250 ms across 7 chunks, > 120 ms silence limit) succeeds.
    const json ok_result = client.call(*info, json::object());
    REQUIRE_MESSAGE(ok_result.value("isError", true) == false, ok_result.dump());
    CHECK(ok_result["structuredContent"] == info_payload);

    // Silently stalled app.info response fails with mcp.timeout and reports the silence limit.
    stall_info.store(true);
    const json err_result = client.call(*info, json::object());
    REQUIRE(err_result.value("isError", false) == true);
    const json err_body = json::parse(err_result["content"][0]["text"].get<std::string>());
    CHECK(err_body["error"]["code"] == "mcp.timeout");
    const std::string msg = err_body["error"]["message"].get<std::string>();
    CHECK(msg.find("0 seconds") == std::string::npos);
    CHECK(msg.find("1 second") != std::string::npos);

    // Closing the client interrupts a credential request even without a per-call cancel flag.
    json api_doc = json::parse(std::ifstream(api_path));
    api_doc["mcp_connection"] = true;
    std::ofstream(api_path) << api_doc;
    AppClientOptions held_options;
    held_options.api_file = api_path.string();
    AppClient held(held_options, {});
    auto call = std::async(std::launch::async, [&] { return held.call(*info, json::object()); });
    REQUIRE(handshake.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    held.close_connection();
    const json closed = call.get();
    CHECK(json::parse(closed.at("content").at(0).at("text").get<std::string>()).at("error").at("code") == "mcp.cancelled");
}
