// Progress-watchdog tests for caliper_builder::mcp::loopback_http_request and
// default_mcp_silence_ms(). POSIX only.
#include <caliper_builder/mcp/loopback_http.h>

#include "fake_http.h"

#include <doctest/doctest.h>

#include <chrono>
#include <cstdlib>
#include <string>

using namespace caliper_builder::mcp;
using caliper_builder::mcp::test::FakeConnection;
using caliper_builder::mcp::test::FakeHttpServer;
using caliper_builder::mcp::test::FakeRequest;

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

}  // namespace

TEST_CASE("default_mcp_silence_ms uses 30 s default and honors environment overrides") {
    ScopedEnv mcp_env("CALIPER_MCP_SILENCE_MS");
    ScopedEnv global_env("CALIPER_WATCHDOG_SILENCE_MS");
    mcp_env.unset();
    global_env.unset();

    CHECK(default_mcp_silence_ms() == 30000);
    const HttpLimits defaults;
    CHECK(defaults.read_timeout_ms == 30000);
    CHECK(defaults.total_timeout_ms == 0);

    global_env.set("45000");
    CHECK(default_mcp_silence_ms() == 45000);

    mcp_env.set("12345");
    CHECK(default_mcp_silence_ms() == 12345);
    const HttpLimits overridden;
    CHECK(overridden.read_timeout_ms == 12345);
    CHECK(overridden.total_timeout_ms == 0);
}

TEST_CASE("loopback_http_request streams past read_timeout_ms while chunks arrive and fails on silence") {
    FakeHttpServer server;
    std::string expected;
    for (int i = 0; i < 20; ++i) expected += "chunk" + std::to_string(i) + "\n";
    REQUIRE(server.start([](const FakeRequest& req, FakeConnection& c) {
        if (req.target == "/stream") {
            if (!c.write("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\n")) return;
            for (int i = 0; i < 20; ++i) {
                c.sleep_ms(35);
                if (!c.write("chunk" + std::to_string(i) + "\n")) return;
            }
            return;
        }
        if (req.target == "/stall") {
            if (!c.write("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\nstart")) return;
            c.sleep_ms(2000);
        }
    }));

    HttpLimits limits;
    limits.read_timeout_ms = 450;
    REQUIRE(limits.total_timeout_ms == 0);

    HttpRequest stream_req;
    stream_req.target = "/stream";
    const auto t0 = std::chrono::steady_clock::now();
    const HttpResponse streamed = loopback_http_request("127.0.0.1", server.port(), stream_req, limits);
    const auto stream_elapsed = std::chrono::steady_clock::now() - t0;
    REQUIRE_MESSAGE(streamed.ok(), streamed.error.code << ": " << streamed.error.message);
    CHECK(streamed.status == 200);
    CHECK(streamed.body == expected);
    CHECK(stream_elapsed >= std::chrono::milliseconds(600));

    HttpRequest stall_req;
    stall_req.target = "/stall";
    const auto t1 = std::chrono::steady_clock::now();
    const HttpResponse stalled = loopback_http_request("127.0.0.1", server.port(), stall_req, limits);
    const auto stall_elapsed = std::chrono::steady_clock::now() - t1;
    CHECK(stalled.error.code == "http.read_timeout");
    CHECK(stall_elapsed < std::chrono::milliseconds(1800));
}
