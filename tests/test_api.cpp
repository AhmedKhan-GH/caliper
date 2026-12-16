// Caliper API v0 (src/host/api/api_server.h). The routes, the token and the
// checks of a plain request as functions; the server in ONE process on
// 127.0.0.1 with a fake frame thread; and, when the ctest entry
// caliper_cli_api names the executable, `caliper shot --api` as a process,
// which is the app's windowless mode: every endpoint, a capture that is a PNG
// of the shot's size, the stream's handshake, and a clean stop on SIGTERM.
// Nothing here opens a window.
#include <doctest/doctest.h>

#include "api/api_server.h"
#include "api/window_captures.h"
#include "caliper/abi.h"
#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#include "net/ws.h"
#include "test_proc.h"
#include "test_temp.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
using api_sock = SOCKET;
#  define api_close closesocket
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <poll.h>
#  include <sys/socket.h>
#  include <sys/time.h>
#  include <unistd.h>
using api_sock = int;
#  define api_close ::close
#endif

namespace fs = std::filesystem;
namespace wire = caliper_net::wire;
using caliper_api::Route;
using caliper_net::HttpRequest;
using caliper_net::Json;

namespace {

const std::string kToken = "api_test_token-0123456789abcdef";

HttpRequest req(const std::string& method, const std::string& target,
                std::vector<std::pair<std::string, std::string>> headers = {}) {
    HttpRequest r;
    r.method = method;
    r.target = target;
    const size_t q = target.find('?');
    r.path = target.substr(0, q);
    r.query = q == std::string::npos ? std::string() : target.substr(q + 1);
    for (const auto& h : headers) {
        if (h.first == "origin") {
            r.has_origin = true;
            r.origin = h.second;
        }
        if (h.first == "host") r.host = h.second;
    }
    r.headers = std::move(headers);
    return r;
}

// ---- raw HTTP -----------------------------------------------------------------------------
struct Response {
    int status = 0;
    std::map<std::string, std::string> headers;   // names lower-cased
    std::string body;
};

Response parse_response(const std::string& raw) {
    Response r;
    const size_t end = raw.find("\r\n\r\n");
    if (raw.size() < 12 || end == std::string::npos) return r;
    r.status = std::atoi(raw.substr(9, 3).c_str());
    std::istringstream head(raw.substr(0, end));
    std::string line;
    std::getline(head, line);
    while (std::getline(head, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t c = line.find(':');
        if (c == std::string::npos) continue;
        std::string name = line.substr(0, c);
        for (char& ch : name) ch = (char)std::tolower((unsigned char)ch);
        size_t v = c + 1;
        while (v < line.size() && line[v] == ' ') ++v;
        r.headers[name] = line.substr(v);
    }
    r.body = raw.substr(end + 4);
    return r;
}

api_sock open_socket(uint16_t port) {
    api_sock fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (::connect(fd, (sockaddr*)&a, sizeof a) != 0) {
        api_close(fd);
        return (api_sock)-1;
    }
    return fd;
}

// True when a read on `fd` would not block: an answer, EOF or an error is there.
bool sock_readable(api_sock fd) {
    if (fd == (api_sock)-1) return true;   // a socket that did not open has no answer to wait for
#ifdef _WIN32
    WSAPOLLFD p{fd, POLLRDNORM, 0};
    return ::WSAPoll(&p, 1, 0) > 0;
#else
    pollfd p{fd, POLLIN, 0};
    return ::poll(&p, 1, 0) > 0;
#endif
}

std::string read_all(api_sock fd) {
    std::string out;
    char buf[65536];
    for (;;) {
        const int r = (int)::recv(fd, buf, sizeof buf, 0);
        if (r <= 0) break;
        out.append(buf, (size_t)r);
    }
    return out;
}

// One request; `host` replaces the Host header, `extra` ends with "\r\n" per
// line, and `body` follows the head as it is.
Response http(uint16_t port, const std::string& method, const std::string& target,
              const std::string& extra = {}, const std::string& host = {}, const std::string& body = {}) {
    const api_sock fd = open_socket(port);
    if (fd == (api_sock)-1) return {};
    const std::string h = host.empty() ? "127.0.0.1:" + std::to_string(port) : host;
    const std::string request = method + " " + target + " HTTP/1.1\r\nHost: " + h + "\r\n" + extra + "\r\n" + body;
    ::send(fd, request.data(), (int)request.size(), 0);
    const std::string raw = read_all(fd);
    api_close(fd);
    return parse_response(raw);
}

std::string bearer(const std::string& token = kToken) { return "Authorization: Bearer " + token + "\r\n"; }

Json parse_json(const std::string& text) {
    Json j;
    std::string err;
    const bool ok = Json::parse(text.data(), text.size(), &j, &err);
    REQUIRE_MESSAGE(ok, std::string(err + ": " + text));
    return j;
}

// ---- a viewer's handshake on the stream ------------------------------------------------------
// HELLO as a viewer; true once WELCOME arrives, with its role in *role.
bool viewer_handshake(const std::string& url, std::string* role, std::string* why) {
    caliper_net::Client c;
    if (!c.connect(url, why)) return false;
    bool open = false;
    // The wait ends with WELCOME, or with a close of the connection.
    for (;;) {
        for (auto& e : c.poll(10)) {
            using T = caliper_net::Event::Type;
            if (e.type == T::Closed) {
                *why = "closed: " + std::to_string(e.http_status ? e.http_status : e.code) + " " + e.reason;
                return false;
            }
            if (e.type == T::Open && !open) {
                open = true;
                wire::Hello h;
                h.role = CALIPER_NET_ROLE_VIEWER;
                std::vector<uint8_t> b;
                REQUIRE(wire::encode(h, &b));
                c.send(b.data(), b.size());
            }
            if (e.type == T::Message) {
                wire::Message m;
                if (!wire::decode(e.data.data(), e.data.size(), &m).ok()) continue;
                if (auto* w = std::get_if<wire::Welcome>(&m)) {
                    *role = w->role;
                    c.close();
                    return true;
                }
            }
        }
    }
}

// A producer that streams one 8 x 8 heatmap view, "heat", into the app's hub:
// it answers SUBSCRIBE and sends a snapshot every 30 ms for each open
// subscription. Pumped from the test thread.
struct TinyProducer {
    caliper_net::Client c;
    bool open = false, welcomed = false, closed = false;
    int subscribes = 0;
    std::map<uint32_t, Json> subs;   // sub -> resolved data view
    uint64_t seq = 0;
    std::chrono::steady_clock::time_point next = std::chrono::steady_clock::now();

    bool connect(const std::string& url) {
        std::string err;
        return c.connect(url, &err);
    }
    void send(const wire::Message& m) {
        std::vector<uint8_t> b;
        REQUIRE(wire::encode(m, &b));
        c.send(b.data(), b.size());
    }
    void pump(int ms) {
        for (auto& e : c.poll(ms)) {
            using T = caliper_net::Event::Type;
            if (e.type == T::Open && !open) {
                open = true;
                wire::Hello h;
                h.role = CALIPER_NET_ROLE_PRODUCER;
                h.session = wire::Identity{"tiny-producer", "tiny.py", 7, 1}.to_json();
                send(h);
            }
            if (e.type == T::Closed) closed = true;
            if (e.type != T::Message) continue;
            wire::Message m;
            if (!wire::decode(e.data.data(), e.data.size(), &m).ok()) continue;
            if (std::holds_alternative<wire::Welcome>(m)) {
                welcomed = true;
                wire::Views v;
                Json views = Json::array(), heat = Json::object(), src = Json::object(), dims = Json::array();
                for (const char* d : {"rows", "cols"}) {
                    Json dim = Json::object();
                    dim.set("name", d);
                    dim.set("size", 8);
                    dims.push(dim);
                }
                src.set("name", "w");
                src.set("dims", dims);
                Json sources = Json::array();
                sources.push(src);
                heat.set("id", 1);
                heat.set("name", "heat");
                heat.set("kind", (int)CALIPER_NET_KIND_HEATMAP);
                heat.set("sources", sources);
                views.push(heat);
                v.views = views;
                send(v);
            } else if (auto* s = std::get_if<wire::Subscribe>(&m)) {
                ++subscribes;
                wire::ViewReply r;
                r.request_id = s->request_id;
                r.sub = s->sub;
                r.view = s->view;
                Json dv = Json::object();
                dv.set("source", "w");
                r.data_view = dv;
                subs[s->sub] = dv;
                send(r);
            } else if (auto* u = std::get_if<wire::Unsubscribe>(&m)) {
                subs.erase(u->sub);
            } else if (auto* pi = std::get_if<wire::Ping>(&m)) {
                send(wire::Pong{pi->nonce});
            }
        }
        if (std::chrono::steady_clock::now() < next || subs.empty()) return;
        next = std::chrono::steady_clock::now() + std::chrono::milliseconds(30);
        std::vector<float> data(64);
        ++seq;
        for (size_t i = 0; i < data.size(); ++i) data[i] = (float)((i + seq) % 9);
        for (const auto& kv : subs) {
            wire::Snapshot s;
            s.sub = kv.first;
            s.view = "heat";
            s.seq = seq;
            s.kind = CALIPER_NET_KIND_HEATMAP;
            s.data_view = kv.second;
            s.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {8, 8}, data.data(), data.size() * 4);
            s.flags = CALIPER_NET_SNAP_AUTO_VMIN | CALIPER_NET_SNAP_AUTO_VMAX;
            s.stats = {0.0, 8.0};
            send(s);
        }
    }
};

// ---- the server with a fake frame thread ------------------------------------------------
struct FakeApp {
    std::unique_ptr<caliper_api::Server> server;
    std::thread frame;
    std::atomic<bool> stop{false};
    std::atomic<bool> frames_on{true};   // false: the frame thread takes nothing
    std::atomic<int> launches{0};

    explicit FakeApp(caliper_api::Options o = caliper_api::Options()) {
        o.port = 0;
        if (o.token.empty()) o.token = kToken;
        if (o.info_json.empty()) o.info_json = "{\"host\":\"0.6.0\"}";
        if (!o.encode_png)
            o.encode_png = [](const uint8_t* px, uint32_t w, uint32_t h, std::string* out) {
                *out = "PNG " + std::to_string(w) + "x" + std::to_string(h) + " " + std::to_string(px[0]);
                return true;
            };
        server = std::make_unique<caliper_api::Server>(std::move(o));
        std::string err;
        REQUIRE_MESSAGE(server->start(&err), err);
        frame = std::thread([this] {
            while (!stop.load()) {
                if (frames_on.load()) {
                    for (const caliper_api::Call& c : server->take()) {
                        using K = caliper_api::Call::Kind;
                        if (c.kind == K::Instruments) {
                            server->reply(c.ticket, 200, "{\"instruments\":[]}");
                        } else if (c.kind == K::Launch) {
                            ++launches;
                            if (c.instrument_id == "ai.caliperapp.hello-world")
                                server->reply(c.ticket, 200, "{\"id\":\"ai.caliperapp.hello-world\"}");
                            else
                                server->reply(c.ticket, 404, caliper_api::error_json("no instrument " + c.instrument_id));
                        } else {
                            server->reply_capture(c.ticket, 2, 2, std::vector<uint8_t>(16, 7));
                        }
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
    }
    ~FakeApp() {
        stop.store(true);
        if (frame.joinable()) frame.join();
        server->stop();
    }
    uint16_t port() const { return server->port(); }
};

// A new folder of this run's own (test_temp.h), removed when the case ends.
struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& name) : path(caliper_test::unique_temp_path("caliper-api-" + name)) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string str(const std::string& sub) const { return (path / sub).string(); }
};

}  // namespace

// ---- routing, the token and the checks --------------------------------------------------------

TEST_CASE("api: the routes of v0 and the method each takes") {
    CHECK(caliper_api::route("GET", "/v0/info").route == Route::Info);
    CHECK(caliper_api::route("GET", "/v0/instruments").route == Route::Instruments);
    CHECK(caliper_api::route("GET", "/v0/capture.png").route == Route::Capture);
    CHECK(caliper_api::route("GET", "/v3/stream").route == Route::Stream);
    CHECK(caliper_api::route("GET", "/v0/stream").route == Route::Stream);
    auto launch = caliper_api::route("POST", "/v0/instruments/ai.caliperapp.hello-world/launch");
    CHECK(launch.route == Route::Launch);
    CHECK(launch.method_ok);
    CHECK(launch.instrument_id == "ai.caliperapp.hello-world");
    auto wrong = caliper_api::route("GET", "/v0/instruments/x/launch");
    CHECK(wrong.route == Route::Launch);
    CHECK_FALSE(wrong.method_ok);
    CHECK(std::string(wrong.allow) == "POST");
    CHECK_FALSE(caliper_api::route("POST", "/v0/info").method_ok);
    CHECK_FALSE(caliper_api::route("HEAD", "/v0/capture.png").method_ok);
    for (const char* none : {"/", "/v0", "/v0/", "/v0/info/", "/v1/info", "/v3/stream/", "/v3/", "/v0/instruments/",
                             "/v0/instruments//launch", "/v0/instruments/a/b/launch", "/v0/instruments/x/launch/",
                             "/v0/instruments/x", "/V0/info", "/v0/capture", "/index.html"}) {
        CAPTURE(none);
        CHECK(caliper_api::route("GET", none).route == Route::None);
        CHECK(caliper_api::route("POST", none).route == Route::None);
    }
}

TEST_CASE("api: an instrument id in the path is 1 to 128 characters of lowercase [a-z0-9.-] in non-empty segments") {
    CHECK(caliper_api::plausible_instrument_id("ai.caliperapp.hello-world"));
    CHECK(caliper_api::plausible_instrument_id("ai.caliperapp.mnist"));
    CHECK(caliper_api::plausible_instrument_id("com.example.my-viewer-2"));
    CHECK(caliper_api::plausible_instrument_id(std::string(128, 'a')));
    for (const std::string bad : {std::string(), std::string(129, 'a'), std::string("a%2Fb"),
                                  std::string("a b"), std::string("a\\b"), std::string("a:b"),
                                  std::string("caf\xc3\xa9"), std::string("Com.Example.Viewer"),
                                  std::string("com.example.my_viewer"), std::string(".."),
                                  std::string(".a"), std::string("a."), std::string("a..b")}) {
        CAPTURE(bad);
        CHECK_FALSE(caliper_api::plausible_instrument_id(bad));
    }
}

TEST_CASE("api: the token travels in the Authorization header, or in the query of a GET") {
    using caliper_api::token_ok;
    CHECK(token_ok(req("GET", "/v0/info", {{"authorization", "Bearer " + kToken}}), kToken, true));
    CHECK(token_ok(req("POST", "/v0/info", {{"authorization", "bearer  " + kToken + " "}}), kToken, false));
    CHECK(token_ok(req("GET", "/v0/info?token=" + kToken), kToken, true));
    CHECK_FALSE(token_ok(req("POST", "/v0/info?token=" + kToken), kToken, false));
    CHECK_FALSE(token_ok(req("GET", "/v0/info"), kToken, true));
    CHECK_FALSE(token_ok(req("GET", "/v0/info", {{"authorization", "Bearer " + kToken + "x"}}), kToken, true));
    CHECK_FALSE(token_ok(req("GET", "/v0/info", {{"authorization", "Basic " + kToken}}), kToken, true));
    CHECK_FALSE(token_ok(req("GET", "/v0/info", {{"authorization", kToken}}), kToken, true));
    CHECK_FALSE(token_ok(req("GET", "/v0/info", {{"authorization", "Bearer"}}), kToken, true));
    // A wrong header is not rescued by a right query parameter.
    CHECK_FALSE(token_ok(req("GET", "/v0/info?token=" + kToken, {{"authorization", "Bearer nope"}}), kToken, true));
    CHECK_FALSE(token_ok(req("GET", "/v0/info?token="), kToken, true));
    CHECK_FALSE(token_ok(req("GET", "/v0/info?token=" + kToken), "", true));
}

TEST_CASE("api: a plain request is checked for Origin, route, method, token, body and id, in order") {
    using caliper_api::check;
    const auto auth = std::make_pair(std::string("authorization"), "Bearer " + kToken);
    CHECK(check(req("GET", "/v0/info", {auth}), kToken).status == 0);
    CHECK(check(req("GET", "/v0/info", {auth, {"origin", "http://localhost:8888"}}), kToken).status == 0);
    CHECK(check(req("GET", "/v0/info", {auth, {"origin", "null"}}), kToken).status == 0);
    CHECK(check(req("GET", "/nope", {{"origin", "https://evil.example"}}), kToken).status == 403);
    CHECK(check(req("GET", "/v0/info", {auth, {"origin", "http://127.0.0.1.evil.example"}}), kToken).status == 403);
    CHECK(check(req("GET", "/nope"), kToken).status == 404);
    CHECK(check(req("POST", "/v0/info"), kToken).status == 405);
    CHECK(check(req("GET", "/v0/info"), kToken).status == 401);
    CHECK(check(req("POST", "/v0/instruments/x/launch?token=" + kToken), kToken).status == 401);
    CHECK(check(req("POST", "/v0/instruments/x/launch", {auth, {"content-length", "4"}}), kToken).status == 413);
    CHECK(check(req("POST", "/v0/instruments/x/launch", {auth, {"transfer-encoding", "chunked"}}), kToken).status == 413);
    CHECK(check(req("POST", "/v0/instruments/x/launch", {auth, {"content-length", "0"}}), kToken).status == 0);
    CHECK(check(req("POST", "/v0/instruments/a%2Fb/launch", {auth}), kToken).status == 400);
    const caliper_api::Verdict ok = check(req("POST", "/v0/instruments/x.y/launch", {auth}), kToken);
    CHECK(ok.status == 0);
    CHECK(ok.routed.instrument_id == "x.y");
}

// ---- the server in this process ----------------------------------------------------------------

TEST_CASE("api: the server answers every endpoint, through the frame thread where it must") {
    FakeApp app;
    const uint16_t port = app.port();
    REQUIRE(port != 0);
    CHECK(app.server->base_url() == "http://127.0.0.1:" + std::to_string(port) + "/v0");
    CHECK(app.server->stream_url() == "ws://127.0.0.1:" + std::to_string(port) + "/v3/stream");

    Response info = http(port, "GET", "/v0/info", bearer());
    CHECK(info.status == 200);
    CHECK(info.body == "{\"host\":\"0.6.0\"}");
    CHECK(info.headers["content-type"] == "application/json");
    CHECK(info.headers["cache-control"] == "no-store");
    CHECK(info.headers["x-content-type-options"] == "nosniff");
    CHECK(http(port, "GET", "/v0/info?token=" + kToken).status == 200);

    Response instruments = http(port, "GET", "/v0/instruments", bearer());
    CHECK(instruments.status == 200);
    CHECK(instruments.body == "{\"instruments\":[]}");

    Response launch = http(port, "POST", "/v0/instruments/ai.caliperapp.hello-world/launch", bearer());
    CHECK(launch.status == 200);
    CHECK(launch.body == "{\"id\":\"ai.caliperapp.hello-world\"}");
    CHECK(http(port, "POST", "/v0/instruments/no.such/launch", bearer()).status == 404);
    CHECK(app.launches.load() == 2);

    Response capture = http(port, "GET", "/v0/capture.png?token=" + kToken);
    CHECK(capture.status == 200);
    CHECK(capture.headers["content-type"] == "image/png");
    CHECK(capture.body == "PNG 2x2 7");

    // Refusals.
    Response anon = http(port, "GET", "/v0/info");
    CHECK(anon.status == 401);
    CHECK(anon.headers["www-authenticate"].rfind("Bearer", 0) == 0);
    CHECK(http(port, "GET", "/v0/info", bearer("api_test_token-0123456789abcdeX")).status == 401);
    Response post_query = http(port, "POST", "/v0/instruments/ai.caliperapp.hello-world/launch?token=" + kToken);
    CHECK(post_query.status == 401);
    Response method = http(port, "DELETE", "/v0/instruments", bearer());
    CHECK(method.status == 405);
    CHECK(method.headers["allow"] == "GET");
    CHECK(http(port, "GET", "/", bearer()).status == 404);
    CHECK(http(port, "GET", "/index.html", bearer()).status == 404);
    CHECK(http(port, "GET", "/v3/info?token=" + kToken).status == 404);
    CHECK(http(port, "POST", "/v0/instruments/ai.caliperapp.hello-world/launch", bearer() + "Content-Length: 2\r\n").status == 413);
    CHECK(app.launches.load() == 2);   // refused requests never reached the app

    const caliper_api::Stats st = app.server->stats();
    CHECK(st.answered == 5);
    CHECK(st.pending == 0);
}

TEST_CASE("api: Host and Origin are refused on every path, the stream included") {
    FakeApp app;
    const uint16_t port = app.port();
    for (const char* target : {"/v0/info", "/v0/instruments", "/v0/capture.png", "/v3/stream?token=api_test_token-0123456789abcdef",
                               "/v0/stream?token=api_test_token-0123456789abcdef", "/v0/session"}) {
        CAPTURE(target);
        CHECK(http(port, "GET", target, bearer(), "evil.example:" + std::to_string(port)).status == 403);
        CHECK(http(port, "GET", target, bearer(), "127.0.0.1:1").status == 403);
        CHECK(http(port, "GET", target, bearer() + "Origin: https://evil.example\r\n").status == 403);
    }
    CHECK(http(port, "GET", "/v0/info", bearer(), "localhost:" + std::to_string(port)).status == 200);
    CHECK(app.launches.load() == 0);
}

TEST_CASE("api: /v3/stream, and /v0/stream as its alias, is wire protocol v3 with the app as the hub") {
    FakeApp app;
    for (const char* path : {"/v3/stream", "/v0/stream"}) {
        CAPTURE(path);
        const std::string base = "ws://127.0.0.1:" + std::to_string(app.port()) + path + "?token=";
        std::string role, why;
        REQUIRE_MESSAGE(viewer_handshake(base + kToken, &role, &why), why);
        CHECK(role == CALIPER_NET_ROLE_HUB);
        CHECK_FALSE(viewer_handshake(base + "api_test_token-0123456789abcdeX", &role, &why));
        CHECK(why.find("403") != std::string::npos);
        // A plain GET of the stream path is not an upgrade.
        CHECK(http(app.port(), "GET", std::string(path) + "?token=" + kToken).status == 426);
    }
    // Other paths under /v3/ are not the API's.
    CHECK(http(app.port(), "GET", "/v3/other", bearer()).status == 404);
}

TEST_CASE("api: a call the frame thread does not answer times out, and waiting calls are bounded") {
    caliper_api::Options o;
    o.frame_timeout_ms = 300;
    o.max_pending = 2;
    FakeApp app(o);
    app.frames_on.store(false);
    const uint16_t port = app.port();
    // Two calls wait; the third is refused at once.
    const api_sock a = open_socket(port), b = open_socket(port);
    const std::string get = "GET /v0/instruments HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n" + bearer() + "\r\n";
    const auto sent = std::chrono::steady_clock::now();
    ::send(a, get.data(), (int)get.size(), 0);
    ::send(b, get.data(), (int)get.size(), 0);
    // Wait until the server holds both calls. An answer or a close before that ends the wait.
    while (app.server->stats().pending < 2 && !sock_readable(a) && !sock_readable(b))
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    REQUIRE_MESSAGE(app.server->stats().pending == 2, "a call was answered or closed before both were held");
    Response busy = http(port, "GET", "/v0/instruments", bearer());
    CHECK(busy.status == 503);
    CHECK(busy.headers["retry-after"] == "1");
    CHECK(http(port, "GET", "/v0/info", bearer()).status == 200);   // info needs no frame
    const Response ra = parse_response(read_all(a)), rb = parse_response(read_all(b));
    api_close(a);
    api_close(b);
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - sent).count();
    CHECK(ra.status == 504);
    CHECK(rb.status == 504);
    // A call's deadline is frame_timeout_ms after the server gets it, in whole
    // milliseconds of monotonic_ms(), thus at most 1 ms early. The 504 status
    // proves that the deadline fired, thus no upper time bound.
    CHECK(waited >= (o.frame_timeout_ms - 1) / 1000.0);
    // A late answer is dropped, and the next call is served.
    app.frames_on.store(true);
    CHECK(http(port, "GET", "/v0/instruments", bearer()).status == 200);
    const caliper_api::Stats st = app.server->stats();
    CHECK(st.timeouts == 2);
    CHECK(st.busy == 1);
}

TEST_CASE("api: stopping answers the calls still waiting with 503") {
    auto app = std::make_unique<FakeApp>();
    app->frames_on.store(false);
    const uint16_t port = app->port();
    const api_sock a = open_socket(port);
    const std::string get = "GET /v0/capture.png?token=" + kToken + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n\r\n";
    ::send(a, get.data(), (int)get.size(), 0);
    // Wait until the server holds the call. An answer or a close before that ends the wait.
    while (app->server->stats().pending < 1 && !sock_readable(a))
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    REQUIRE_MESSAGE(app->server->stats().pending == 1, "the call was answered or closed before the stop");
    app.reset();
    const Response r = parse_response(read_all(a));
    api_close(a);
    CHECK(r.status == 503);
    CHECK(r.body.find("closing") != std::string::npos);
}

TEST_CASE("api: capture answers 501 where the app cannot read its frame back") {
    caliper_api::Options o;
    o.capture_unavailable = "the window cannot be read back";
    FakeApp app(o);
    Response r = http(app.port(), "GET", "/v0/capture.png", bearer());
    CHECK(r.status == 501);
    CHECK(r.body == caliper_api::error_json("the window cannot be read back"));
}

TEST_CASE("api: the server refuses a token that is not a session token, and a port in use") {
    caliper_api::Options o;
    o.port = 0;
    o.token = "short";
    caliper_api::Server s(o);
    std::string err;
    CHECK_FALSE(s.start(&err));
    CHECK(err.find("session token") != std::string::npos);
    FakeApp app;
    caliper_api::Options same;
    same.port = app.port();
    same.token = kToken;
    caliper_api::Server second(same);
    CHECK_FALSE(second.start(&err));
}

// ---- the command layer's endpoints, with a gateway of the test's own ----------------------

namespace {

// A command the test lets finish: ready() once `release` is set.
struct FakePending final : caliper_api::PendingCommand {
    std::shared_ptr<std::atomic<bool>> release;
    std::string text;
    bool ready() override { return release->load(); }
    std::string envelope() override { return text; }
};

// Records what reaches the command layer and answers each command with its
// own fields: {"id", "ok": true, "result": {"name", "origin", "group", "args"}}.
struct FakeGateway final : caliper_api::CommandGateway {
    std::mutex mu;
    std::vector<caliper_api::CommandRequest> requests;
    std::vector<std::string> lookups;
    std::vector<std::thread::id> threads;   // where submit() and approval_json() ran
    std::shared_ptr<std::atomic<bool>> release = std::make_shared<std::atomic<bool>>(true);

    std::string table_json() const override { return "{\"commands\":[],\"version\":0}"; }
    std::unique_ptr<caliper_api::PendingCommand> submit(caliper_api::CommandRequest r) override {
        auto p = std::make_unique<FakePending>();
        p->release = release;
        Json result = Json::object(), env = Json::object();
        result.set("name", r.name);
        result.set("origin", r.origin);
        result.set("group", r.group);
        result.set("preview", r.preview);
        result.set("args", r.args);
        env.set("id", r.id);
        env.set("ok", true);
        env.set("result", result);
        p->text = env.dump();
        std::lock_guard<std::mutex> g(mu);
        requests.push_back(std::move(r));
        threads.push_back(std::this_thread::get_id());
        return p;
    }
    std::string approval_json(const std::string& id, const std::string&) override {
        std::lock_guard<std::mutex> g(mu);
        lookups.push_back(id);
        threads.push_back(std::this_thread::get_id());
        return "{\"approval\":\"" + id + "\",\"result\":null,\"state\":\"unknown\"}";
    }
    size_t submitted() {
        std::lock_guard<std::mutex> g(mu);
        return requests.size();
    }
};

std::string json_head(size_t n, const std::string& extra = {}) {
    return bearer() + "Content-Type: application/json\r\nContent-Length: " + std::to_string(n) + "\r\n" + extra;
}

// POST /v0/commands/<name> with a JSON body.
Response post_command(uint16_t port, const std::string& name, const std::string& body,
                      const std::string& extra = {}) {
    return http(port, "POST", "/v0/commands/" + name, json_head(body.size(), extra), {}, body);
}

// Sends a command on a socket of its own and returns the socket, to read later.
api_sock send_command(uint16_t port, const std::string& name, const std::string& body, const std::string& extra) {
    const api_sock fd = open_socket(port);
    const std::string r = "POST /v0/commands/" + name + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                          "\r\n" + json_head(body.size(), extra) + "\r\n" + body;
    ::send(fd, r.data(), (int)r.size(), 0);
    return fd;
}

// Waits until `done` holds. False when `dead` holds first: the event can then no longer come.
bool wait_until(const std::function<bool()>& done, const std::function<bool()>& dead) {
    for (;;) {
        if (done()) return true;
        if (dead()) return done();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

}  // namespace

TEST_CASE("api: the command layer's routes and the methods they take") {
    const auto table = caliper_api::route("GET", "/v0/commands");
    CHECK(table.route == Route::Commands);
    CHECK(table.method_ok);
    const auto cmd = caliper_api::route("POST", "/v0/commands/blueprint.new");
    CHECK(cmd.route == Route::Command);
    CHECK(cmd.method_ok);
    CHECK(cmd.name == "blueprint.new");
    CHECK_FALSE(caliper_api::route("GET", "/v0/commands/blueprint.new").method_ok);
    CHECK(std::string(caliper_api::route("GET", "/v0/commands/blueprint.new").allow) == "POST");
    CHECK_FALSE(caliper_api::route("POST", "/v0/commands").method_ok);
    const auto ap = caliper_api::route("GET", "/v0/approvals/ap-3");
    CHECK(ap.route == Route::Approval);
    CHECK(ap.method_ok);
    CHECK(ap.name == "ap-3");
    CHECK_FALSE(caliper_api::route("POST", "/v0/approvals/ap-3").method_ok);
    // An unknown name is routed: the command layer answers command.unknown.
    CHECK(caliper_api::route("POST", "/v0/commands/no.such").route == Route::Command);
    for (const std::string none : {std::string("/v0/commands/"), std::string("/v0/commands/a/b"),
                                   std::string("/v0/commands/x/"), "/v0/commands/" + std::string(129, 'a'),
                                   std::string("/v0/approvals/"), std::string("/v0/approvals/a/b"),
                                   std::string("/v0/approvals"), std::string("/v0/command/x")}) {
        CAPTURE(none);
        CHECK(caliper_api::route("POST", none).route == Route::None);
        CHECK(caliper_api::route("GET", none).route == Route::None);
    }
    CHECK(caliper_api::plausible_approval_id("ap-12"));
    CHECK(caliper_api::plausible_approval_id("a.b_c:d-1"));
    CHECK_FALSE(caliper_api::plausible_approval_id(""));
    CHECK_FALSE(caliper_api::plausible_approval_id(std::string(129, 'a')));
    CHECK_FALSE(caliper_api::plausible_approval_id("ap%2D1"));
}

TEST_CASE("api: a command request is checked for its headers and its body's length and type, in order") {
    using caliper_api::check;
    const auto auth = std::make_pair(std::string("authorization"), "Bearer " + kToken);
    const auto json = std::make_pair(std::string("content-type"), std::string("application/json"));
    const auto len = std::make_pair(std::string("content-length"), std::string("2"));
    const std::string path = "/v0/commands/blueprint.get";
    // Without a command layer the three endpoints are 404, before the token.
    CHECK(check(req("POST", path, {auth, json, len}), kToken).status == 404);
    CHECK(check(req("GET", "/v0/commands", {auth}), kToken).status == 404);
    CHECK(check(req("GET", "/v0/approvals/ap-1", {auth}), kToken).status == 404);
    CHECK(check(req("GET", "/v0/commands"), kToken, true).status == 401);
    CHECK(check(req("GET", "/v0/commands", {auth}), kToken, true).status == 0);
    CHECK(check(req("GET", "/v0/commands", {auth, {"content-length", "3"}}), kToken, true).status == 413);
    CHECK(check(req("GET", "/v0/approvals/ap-1", {auth}), kToken, true).status == 0);
    CHECK(check(req("GET", "/v0/approvals/a%2Fb", {auth}), kToken, true).status == 400);

    const caliper_api::Verdict ok = check(req("POST", path, {auth, json, len}), kToken, true);
    CHECK(ok.status == 0);
    CHECK(ok.origin == "api");
    CHECK(ok.routed.name == "blueprint.get");
    CHECK(check(req("POST", path, {{"origin", "https://evil.example"}, auth, json, len}), kToken, true).status == 403);
    CHECK(check(req("GET", path, {auth, json, len}), kToken, true).status == 405);
    CHECK(check(req("POST", path, {json, len}), kToken, true).status == 401);
    CHECK(check(req("POST", path + "?token=" + kToken, {json, len}), kToken, true).status == 401);
    CHECK(check(req("POST", path, {auth, json, len, len}), kToken, true).status == 400);
    CHECK(check(req("POST", path, {auth, json, json, len}), kToken, true).status == 400);
    // X-Caliper-Origin is ignored, repeated or not: the origin is the token's.
    CHECK(check(req("POST", path, {auth, json, len, {"x-caliper-origin", "mcp"}, {"x-caliper-origin", "mcp"}}),
                kToken, true).status == 0);
    CHECK(check(req("POST", path, {auth, json, len, {"x-caliper-preview", "a"}, {"x-caliper-preview", "b"}}), kToken,
                true).status == 400);
    CHECK(check(req("POST", path, {auth, json, len, {"x-caliper-preview", "a"}}), kToken, true).status == 0);
    CHECK(check(req("POST", path, {auth, json, len, {"transfer-encoding", "chunked"}}), kToken, true).status == 501);
    CHECK(check(req("POST", path, {auth, json}), kToken, true).status == 411);
    CHECK(check(req("POST", path, {auth, json, {"content-length", "1e3"}}), kToken, true).status == 400);
    CHECK(check(req("POST", path, {auth, json, {"content-length", "1048577"}}), kToken, true).status == 413);
    CHECK(check(req("POST", path, {auth, json, {"content-length", "1048576"}}), kToken, true).status == 0);
    CHECK(check(req("POST", path, {auth, json, {"content-length", std::string(30, '9')}}), kToken, true).status == 413);
    CHECK(check(req("POST", path, {auth, len}), kToken, true).status == 415);
    CHECK(check(req("POST", path, {auth, len, {"content-type", "text/plain"}}), kToken, true).status == 415);
    CHECK(check(req("POST", path, {auth, len, {"content-type", "Application/JSON; charset=utf-8"}}), kToken, true)
              .status == 0);
    // The origin is the token's, whatever X-Caliper-Origin claims: the
    // session token runs as api, the API file's as mcp, an agent's as agent.
    const std::string mcp = "api_mcp_token-0123456789abcdefghij";
    const std::string agent = "api_agent_token-0123456789abcdefgh";
    caliper_api::TokenTable tokens;
    tokens.entries = {{kToken, "api"}, {mcp, "mcp"}, {agent, "agent"}};
    for (const char* claim : {"", "api", "mcp", "agent", "ui", "builder", "viewer", "MCP", "mcp, agent"}) {
        CAPTURE(claim);
        for (const auto& entry : tokens.entries) {
            CAPTURE(entry.origin);
            std::vector<std::pair<std::string, std::string>> h = {{"authorization", "Bearer " + entry.token}, json, len};
            if (*claim) h.push_back({"x-caliper-origin", claim});
            const caliper_api::Verdict v = check(req("POST", path, h), tokens, true);
            CHECK(v.status == 0);
            CHECK(v.origin == entry.origin);
        }
    }
    // A token the table does not hold is 401.
    CHECK(check(req("POST", path, {{"authorization", "Bearer api_other_token-0123456789abcdefg"}, json, len}), tokens,
                true).status == 401);
}

TEST_CASE("api: the viewer token passes only the blueprint page and the page's reads, from the viewer origin") {
    using caliper_api::check;
    const std::string vt = "api_viewer_token-0123456789abcdefgh";
    const auto as_viewer = std::make_pair(std::string("authorization"), "Bearer " + vt);
    const auto json = std::make_pair(std::string("content-type"), std::string("application/json"));
    const auto len = std::make_pair(std::string("content-length"), std::string("2"));
    CHECK(caliper_api::route("GET", "/v0/blueprint").route == Route::BlueprintPage);
    CHECK_FALSE(caliper_api::route("POST", "/v0/blueprint").method_ok);
    CHECK(caliper_api::route("GET", "/v0/blueprint/").route == Route::None);
    // The WebAssembly views' three files beside the page, by those names only.
    for (const char* name : caliper_api::kBlueprintAssets) {
        CAPTURE(name);
        const caliper_api::Routed a = caliper_api::route("GET", std::string("/v0/blueprint/") + name);
        CHECK(a.route == Route::BlueprintAsset);
        CHECK(a.name == name);
        CHECK(a.method_ok);
        CHECK(check(req("GET", std::string("/v0/blueprint/") + name + "?token=" + vt), kToken, true, vt).status == 0);
        CHECK(check(req("GET", std::string("/v0/blueprint/") + name + "?token=" + vt), kToken, true, vt).viewer);
        CHECK(check(req("GET", std::string("/v0/blueprint/") + name), kToken, true, vt).status == 401);
        CHECK_FALSE(caliper_api::route("POST", std::string("/v0/blueprint/") + name).method_ok);
    }
    for (const char* bad : {"/v0/blueprint/../api.json", "/v0/blueprint/caliper-views.js/x", "/v0/blueprint/blueprint.html", "/v0/blueprint/api.json",
                            "/v0/blueprint/caliper-views.wasm.map", "/v0/blueprint//caliper-views.js", "/v0/blueprint/%2e%2e%2fapi.json"}) {
        CAPTURE(bad);
        CHECK(caliper_api::route("GET", bad).route == Route::None);
    }
    CHECK(caliper_api::viewer_command("panel.data"));
    CHECK(caliper_api::viewer_command("blueprint.get"));
    CHECK(caliper_api::viewer_command("instrument.list"));
    CHECK_FALSE(caliper_api::viewer_command("panel.remove"));
    CHECK_FALSE(caliper_api::viewer_command("data.query"));

    // The page, with either token in its address; without a viewer token the
    // viewer's is just a wrong token.
    CHECK(check(req("GET", "/v0/blueprint?token=" + vt), kToken, true, vt).status == 0);
    CHECK(check(req("GET", "/v0/blueprint?token=" + vt), kToken, true, vt).viewer);
    CHECK(check(req("GET", "/v0/blueprint?token=" + kToken), kToken, true, vt).status == 0);
    CHECK_FALSE(check(req("GET", "/v0/blueprint?token=" + kToken), kToken, true, vt).viewer);
    CHECK(check(req("GET", "/v0/blueprint?token=" + vt), kToken, true).status == 401);
    CHECK(check(req("GET", "/v0/blueprint"), kToken, true, vt).status == 401);

    // Its commands come from the viewer origin; the rest is 403.
    const caliper_api::Verdict v = check(req("POST", "/v0/commands/panel.data", {as_viewer, json, len}), kToken, true, vt);
    CHECK(v.status == 0);
    CHECK(v.origin == "viewer");
    CHECK(check(req("POST", "/v0/commands/panel.data", {as_viewer, json, len, {"x-caliper-origin", "viewer"}}), kToken,
                true, vt).status == 0);
    CHECK(check(req("POST", "/v0/commands/panel.data", {as_viewer, json, len, {"x-caliper-origin", "mcp"}}), kToken,
                true, vt).status == 400);
    CHECK(check(req("POST", "/v0/commands/panel.data?token=" + vt, {json, len}), kToken, true, vt).status == 401);
    for (const char* path : {"/v0/commands/panel.remove", "/v0/commands/data.query", "/v0/instruments/x/launch"}) {
        CAPTURE(path);
        CHECK(check(req("POST", path, {as_viewer, json, len}), kToken, true, vt).status == 403);
    }
    for (const char* path : {"/v0/info", "/v0/instruments", "/v0/capture.png", "/v0/commands", "/v0/approvals/ap-1"}) {
        CAPTURE(path);
        CHECK(check(req("GET", path, {as_viewer}), kToken, true, vt).status == 403);
    }
    // The session token's commands run as api, a claim of viewer included.
    const auto auth = std::make_pair(std::string("authorization"), "Bearer " + kToken);
    const caliper_api::Verdict claimed =
        check(req("POST", "/v0/commands/panel.remove", {auth, json, len, {"x-caliper-origin", "viewer"}}), kToken, true, vt);
    CHECK(claimed.status == 0);
    CHECK(claimed.origin == "api");
    CHECK_FALSE(claimed.viewer);

    // The server refuses a viewer token that is not a token, or is the session token.
    for (const std::string bad : {std::string("short"), kToken}) {
        caliper_api::Options o;
        o.port = 0;
        o.token = kToken;
        o.viewer_token = bad;
        caliper_api::Server server(o);
        std::string err;
        CHECK_FALSE(server.start(&err));
        CHECK(err.find("viewer token") != std::string::npos);
    }
}

// ---- the browser session (api_server.h, THE BROWSER SESSION) -------------------------------

namespace {

const std::string kLaunch = "api_launch_code-0123456789abcdefgh";    // the link's launch code
const std::string kSession = "api_session_token-0123456789abcdef";   // the browser session token
const std::string kAsset = "api_asset_token-0123456789abcdefghi";     // its asset token

// The commands of the app's own instrument page, Runs panel, project tabs and
// review cards, which the browser session runs as the person does in the app.
const std::vector<std::string> kPersonUiCommands = {
    "cursor.get", "cursor.set", "cursor.step", "run.state", "run.pause", "run.set_param", "run.action",
    "state.get", "state.set", "control.set", "selection.get", "selection.set", "blueprint.get", "panel.data",
    "run.eval", "run.list", "run.start", "run.fork", "run.stop", "instrument.list", "instrument.open",
    "approval.decide"};

const std::string kUsed = "api_used_launch_code-0123456789abcd";  // the code the live session came from

caliper_api::TokenTable browser_tokens(uint16_t port = 7341) {
    caliper_api::TokenTable t;
    t.entries = {{kToken, "api"}, {kLaunch, "launch"}, {kSession, "ui", "browser"}, {kAsset, "asset"}, {kUsed, "used"}};
    t.port = port;
    return t;
}

// The page's exchange: POST /v0/session with the launch code.
struct Exchanged {
    int status = 0;
    std::string token, asset_token, origin;
};
Exchanged exchange_code(uint16_t port, const std::string& code, const std::string& extra = {}, const std::string& host = {}) {
    const Response r = http(port, "POST", "/v0/session", "Authorization: Bearer " + code + "\r\nContent-Length: 0\r\n" + extra, host);
    Exchanged e;
    e.status = r.status;
    if (r.status != 200) return e;
    const Json j = parse_json(r.body);
    e.token = j.find("token")->as_string();
    e.asset_token = j.find("asset_token")->as_string();
    e.origin = j.find("origin")->as_string();
    return e;
}

// The page itself with the session token in the Authorization header: 200
// while the session lives, 401 once it ended.
int page_with(uint16_t port, const std::string& token) {
    return http(port, "GET", "/v0/blueprint", "Authorization: Bearer " + token + "\r\n").status;
}

caliper_api::Options page_options() {
    caliper_api::Options o;
    o.blueprint_page_html = "<html>page</html>";
    return o;
}

}  // namespace

TEST_CASE("api: the launch code opens only the page and its exchange") {
    using caliper_api::check;
    const caliper_api::TokenTable t = browser_tokens();
    CHECK(caliper_api::route("POST", "/v0/session").route == Route::Session);
    CHECK(caliper_api::route("DELETE", "/v0/session").method_ok);
    CHECK_FALSE(caliper_api::route("GET", "/v0/session").method_ok);
    CHECK(std::string(caliper_api::route("GET", "/v0/session").allow) == "POST, DELETE");
    CHECK(check(req("GET", "/v0/blueprint?token=" + kLaunch), t).status == 0);
    const caliper_api::Verdict ex = check(req("POST", "/v0/session", {{"authorization", "Bearer " + kLaunch}}), t);
    CHECK(ex.status == 0);
    CHECK(ex.session_credential == kLaunch);
    // A POST takes it in the header only, as every POST does.
    CHECK(check(req("POST", "/v0/session?token=" + kLaunch), t).status == 401);
    const auto as_code = std::make_pair(std::string("authorization"), "Bearer " + kLaunch);
    CHECK(check(req("DELETE", "/v0/session", {as_code}), t).status == 403);
    CHECK(check(req("POST", "/v0/commands/panel.data", {as_code, {"content-type", "application/json"},
                                                        {"content-length", "2"}}), t, true).status == 403);
    for (const char* path : {"/v0/info", "/v0/instruments", "/v0/approvals/ap-1", "/v0/blueprint/caliper-views.js"}) {
        CAPTURE(path);
        CHECK(check(req("GET", std::string(path) + "?token=" + kLaunch), t, true).status == 403);
    }
    // The used code reaches only the exchange, which revokes its session.
    const caliper_api::Verdict reuse = check(req("POST", "/v0/session", {{"authorization", "Bearer " + kUsed}}), t);
    CHECK(reuse.status == 0);
    CHECK(reuse.session_credential == kUsed);
    CHECK(check(req("GET", "/v0/blueprint?token=" + kUsed), t).status == 401);
    CHECK(check(req("DELETE", "/v0/session", {{"authorization", "Bearer " + kUsed}}), t).status == 401);
    CHECK(check(req("POST", "/v0/commands/panel.data", {{"authorization", "Bearer " + kUsed},
                                                        {"content-type", "application/json"}, {"content-length", "2"}}),
                t, true).status == 401);
    // /v0/session takes no other token, but tells the read-only link's page
    // that its viewer token reads as the viewer (on_request answers it).
    for (const std::string& other : {kToken, kAsset}) {
        CAPTURE(other);
        CHECK(check(req("POST", "/v0/session", {{"authorization", "Bearer " + other}}), t).status == 403);
    }
    caliper_api::TokenTable with_viewer = t;
    with_viewer.entries.push_back({"api_viewer_token-0123456789abcdefgh", "viewer"});
    const caliper_api::Verdict asks =
        check(req("POST", "/v0/session", {{"authorization", "Bearer api_viewer_token-0123456789abcdefgh"}}), with_viewer);
    CHECK(asks.status == 0);
    CHECK(asks.viewer);
    CHECK(check(req("DELETE", "/v0/session", {{"authorization", "Bearer api_viewer_token-0123456789abcdefgh"}}),
                with_viewer).status == 403);
}

TEST_CASE("api: the browser session token runs only the commands of the person's own instrument page, Runs panel, tabs and cards") {
    using caliper_api::check;
    const caliper_api::TokenTable t = browser_tokens();
    const auto as_session = std::make_pair(std::string("authorization"), "Bearer " + kSession);
    const auto json = std::make_pair(std::string("content-type"), std::string("application/json"));
    const auto len = std::make_pair(std::string("content-length"), std::string("2"));
    for (const std::string& name : kPersonUiCommands) {
        CAPTURE(name);
        const caliper_api::Verdict v = check(req("POST", "/v0/commands/" + name, {as_session, json, len}), t, true);
        CHECK(v.status == 0);
        CHECK(v.origin == "ui");
        CHECK(v.client == "browser");
    }
    // Builder and agent commands, file and workspace writes, and what only a
    // piece or an agent sends.
    for (const char* name : {"blueprint.set_text", "blueprint.new", "panel.create", "layout.lock", "camera.save",
                             "instrument.save", "instrument.remove", "loader.run", "data.import", "data.query",
                             "catalog.sample", "piece.save", "history.undo", "history.list", "intervene.set",
                             "trace.run", "patch.sweep", "capture.frame", "app.launch", "app.stop_instrument",
                             "events.wait", "review.status", "camera.set", "provenance.approve"}) {
        CAPTURE(name);
        CHECK(check(req("POST", std::string("/v0/commands/") + name, {as_session, json, len}), t, true).status == 403);
    }
    // It reads a card's outcome and the page, and ends its session.
    CHECK(check(req("GET", "/v0/approvals/ap-1", {as_session}), t, true).status == 0);
    CHECK(check(req("GET", "/v0/blueprint", {as_session}), t, true).status == 0);
    const caliper_api::Verdict end = check(req("DELETE", "/v0/session", {as_session}), t, true);
    CHECK(end.status == 0);
    CHECK(end.session_credential == kSession);
    CHECK(check(req("POST", "/v0/session", {as_session}), t, true).status == 403);
    for (const char* path : {"/v0/info", "/v0/instruments", "/v0/capture.png", "/v0/commands", "/v0/blueprint/caliper-views.js"}) {
        CAPTURE(path);
        CHECK(check(req("GET", path, {as_session}), t, true).status == 403);
    }
    CHECK(check(req("POST", "/v0/instruments/x/launch", {as_session}), t, true).status == 403);
    // It never travels in an address.
    for (const char* path : {"/v0/blueprint", "/v0/approvals/ap-1", "/v0/blueprint/caliper-views.js"}) {
        CAPTURE(path);
        CHECK(check(req("GET", std::string(path) + "?token=" + kSession), t, true).status == 401);
    }
    // The asset token opens the views' files only, in their addresses.
    for (const char* name : caliper_api::kBlueprintAssets) {
        CAPTURE(name);
        CHECK(check(req("GET", std::string("/v0/blueprint/") + name + "?token=" + kAsset), t, true).status == 0);
    }
    CHECK(check(req("GET", "/v0/blueprint?token=" + kAsset), t, true).status == 403);
    CHECK(check(req("POST", "/v0/commands/panel.data", {{"authorization", "Bearer " + kAsset}, json, len}), t, true).status == 403);
}

TEST_CASE("api: the browser session's tokens are refused with the Origin of any page but the server's own") {
    using caliper_api::check;
    const caliper_api::TokenTable t = browser_tokens(7341);
    const auto as_session = std::make_pair(std::string("authorization"), "Bearer " + kSession);
    const auto as_code = std::make_pair(std::string("authorization"), "Bearer " + kLaunch);
    for (const char* own : {"http://127.0.0.1:7341", "http://localhost:7341"}) {
        CAPTURE(own);
        CHECK(check(req("POST", "/v0/session", {as_code, {"origin", own}}), t).status == 0);
        CHECK(check(req("GET", "/v0/approvals/ap-1", {as_session, {"origin", own}}), t, true).status == 0);
    }
    for (const char* other : {"http://127.0.0.1:8888", "http://localhost:8888", "http://127.0.0.1", "https://127.0.0.1:7341", "null"}) {
        CAPTURE(other);
        CHECK(check(req("POST", "/v0/session", {as_code, {"origin", other}}), t).status == 403);
        CHECK(check(req("GET", "/v0/approvals/ap-1", {as_session, {"origin", other}}), t, true).status == 403);
        CHECK(check(req("GET", "/v0/blueprint/caliper-views.js?token=" + kAsset, {{"origin", other}}), t).status == 403);
    }
    CHECK(check(req("POST", "/v0/session", {as_code, {"origin", "https://evil.example"}}), t).status == 403);
    // Without the server's port no Origin header passes with them.
    CHECK(check(req("POST", "/v0/session", {as_code, {"origin", "http://127.0.0.1:7341"}}), browser_tokens(0)).status == 403);
}

TEST_CASE("api: the page exchanges its launch code once, and a second exchange ends the session it opened") {
    FakeApp app(page_options());
    const uint16_t port = app.port();
    const std::string code = app.server->issue_launch_code();
    CHECK(code.size() == 32);   // caliper_net::random_token(): 24 random bytes in base64url
    CHECK_FALSE(app.server->session_open());
    // The page loads with the code in its address, which does not use it up.
    CHECK(http(port, "GET", "/v0/blueprint?token=" + code).status == 200);
    CHECK(http(port, "GET", "/v0/blueprint?token=" + code).status == 200);
    const Exchanged first = exchange_code(port, code, "Origin: http://127.0.0.1:" + std::to_string(port) + "\r\n");
    REQUIRE(first.status == 200);
    CHECK(first.origin == "ui");
    CHECK(first.token.size() == 32);
    CHECK(first.asset_token.size() == 32);
    CHECK(first.token != first.asset_token);
    CHECK(app.server->session_open());
    CHECK(page_with(port, first.token) == 200);
    // A page that replays the link is refused, and leaves the session alone.
    CHECK(http(port, "GET", "/v0/blueprint?token=" + code).status == 401);
    CHECK(page_with(port, first.token) == 200);
    // A second exchange is refused, and it ends the session that the code
    // opened (RFC 6749, section 4.1.2), whoever made the first.
    CHECK(exchange_code(port, code).status == 401);
    CHECK_FALSE(app.server->session_open());
    CHECK(page_with(port, first.token) == 401);
    CHECK(http(port, "GET", "/v0/blueprint/caliper-views.js?token=" + first.asset_token).status == 401);
    // Once it ended, the code is only a wrong token.
    CHECK(exchange_code(port, code).status == 401);
}

TEST_CASE("api: an exchange with a wrong Host or another page's Origin is refused and leaves the code unused") {
    FakeApp app(page_options());
    const uint16_t port = app.port();
    const std::string code = app.server->issue_launch_code();
    CHECK(exchange_code(port, code, {}, "evil.example:" + std::to_string(port)).status == 403);
    CHECK(exchange_code(port, code, {}, "127.0.0.1:1").status == 403);
    CHECK(exchange_code(port, code, "Origin: https://evil.example\r\n").status == 403);
    CHECK(exchange_code(port, code, "Origin: http://127.0.0.1:8888\r\n").status == 403);
    CHECK(http(port, "GET", "/v0/blueprint?token=" + code, {}, "evil.example:" + std::to_string(port)).status == 403);
    CHECK_FALSE(app.server->session_open());
    CHECK(exchange_code(port, code, "Origin: http://localhost:" + std::to_string(port) + "\r\n").status == 200);
}

TEST_CASE("api: the read-only link's page learns at /v0/session that its viewer token reads as the viewer") {
    caliper_api::Options o = page_options();
    o.viewer_token = "api_viewer_token-0123456789abcdefgh";
    FakeApp app(o);
    const Response r = http(app.port(), "POST", "/v0/session",
                            "Authorization: Bearer " + o.viewer_token + "\r\nContent-Length: 0\r\n");
    CHECK(r.status == 200);
    CHECK(r.body == "{\"origin\":\"viewer\"}");
    CHECK_FALSE(app.server->session_open());
    CHECK(http(app.port(), "DELETE", "/v0/session", "Authorization: Bearer " + o.viewer_token + "\r\n").status == 403);
}

TEST_CASE("api: an expired launch code is refused") {
    std::atomic<uint64_t> clock{1000};
    caliper_api::Options o = page_options();
    o.now_ms = [&clock] { return clock.load(); };
    FakeApp app(o);
    const uint16_t port = app.port();
    const std::string code = app.server->issue_launch_code();
    clock.store(1000 + (uint64_t)o.launch_code_life_ms);
    CHECK(http(port, "GET", "/v0/blueprint?token=" + code).status == 401);
    CHECK(exchange_code(port, code).status == 401);
    CHECK_FALSE(app.server->session_open());
    // A code one millisecond inside its life is exchanged.
    const std::string fresh = app.server->issue_launch_code();
    clock.store(clock.load() + (uint64_t)o.launch_code_life_ms - 1);
    CHECK(exchange_code(port, fresh).status == 200);
}

TEST_CASE("api: a second exchange after the code's life is refused and leaves the session alive") {
    std::atomic<uint64_t> clock{1000};
    caliper_api::Options o = page_options();
    o.now_ms = [&clock] { return clock.load(); };
    FakeApp app(o);
    const uint16_t port = app.port();
    const std::string code = app.server->issue_launch_code();
    const Exchanged s = exchange_code(port, code);
    REQUIRE(s.status == 200);
    // A history's link or a preload after the code's life: refused, and the session goes on.
    clock.store(1000 + (uint64_t)o.launch_code_life_ms);
    CHECK(exchange_code(port, code).status == 401);
    CHECK(app.server->session_open());
    CHECK(page_with(port, s.token) == 200);
}

TEST_CASE("api: the browser session ends at once when the page comes back to the app") {
    FakeApp app(page_options());
    auto gw = std::make_shared<FakeGateway>();
    app.server->set_command_gateway(gw);
    const uint16_t port = app.port();
    const std::string code = app.server->issue_launch_code();
    const Exchanged s = exchange_code(port, code);
    REQUIRE(s.status == 200);
    app.server->end_session("the page came back to the app");
    CHECK_FALSE(app.server->session_open());
    CHECK(page_with(port, s.token) == 401);
    CHECK(http(port, "GET", "/v0/approvals/ap-1", "Authorization: Bearer " + s.token + "\r\n").status == 401);
    CHECK(http(port, "DELETE", "/v0/session", "Authorization: Bearer " + s.token + "\r\n").status == 401);
    CHECK(http(port, "GET", "/v0/blueprint/caliper-views.js?token=" + s.asset_token).status == 401);
    CHECK(gw->lookups.empty());
    // An unused code ends with it.
    const std::string unused = app.server->issue_launch_code();
    app.server->end_session("the page came back to the app");
    CHECK(exchange_code(port, unused).status == 401);
    app.server->set_command_gateway(nullptr);
}

TEST_CASE("api: the page's DELETE /v0/session ends the browser session as the page closes") {
    FakeApp app(page_options());
    const uint16_t port = app.port();
    const Exchanged s = exchange_code(port, app.server->issue_launch_code());
    REQUIRE(s.status == 200);
    const Response bye = http(port, "DELETE", "/v0/session", "Authorization: Bearer " + s.token + "\r\n");
    CHECK(bye.status == 200);
    CHECK_FALSE(app.server->session_open());
    CHECK(page_with(port, s.token) == 401);
}

TEST_CASE("api: a new browser link replaces the session it finds, whose tokens are then refused") {
    FakeApp app(page_options());
    const uint16_t port = app.port();
    const std::string first_code = app.server->issue_launch_code();
    const Exchanged first = exchange_code(port, first_code);
    REQUIRE(first.status == 200);
    const std::string second_code = app.server->issue_launch_code();
    CHECK_FALSE(app.server->session_open());
    CHECK(page_with(port, first.token) == 401);
    const Exchanged second = exchange_code(port, second_code);
    REQUIRE(second.status == 200);
    CHECK(page_with(port, second.token) == 200);
    CHECK(page_with(port, first.token) == 401);
    // A link replaced before its page opened is dead too.
    const std::string unused = app.server->issue_launch_code();
    const std::string newest = app.server->issue_launch_code();
    CHECK(exchange_code(port, unused).status == 401);
    CHECK(exchange_code(port, newest).status == 200);
}

TEST_CASE("api: the browser session ends when the server stops, as the app quits") {
    caliper_api::Options o = page_options();
    o.port = 0;
    o.token = kToken;
    caliper_api::Server server(o);
    std::string err;
    REQUIRE_MESSAGE(server.start(&err), err);
    const Exchanged s = exchange_code(server.port(), server.issue_launch_code());
    REQUIRE(s.status == 200);
    server.stop();
    CHECK_FALSE(server.session_open());
    REQUIRE_MESSAGE(server.start(&err), err);
    CHECK(page_with(server.port(), s.token) == 401);
    server.stop();
}

TEST_CASE("api: a command of a browser session that ended while it waited for the frame thread never runs") {
    FakeApp app(page_options());
    auto gw = std::make_shared<FakeGateway>();
    app.server->set_command_gateway(gw);
    const uint16_t port = app.port();
    const Exchanged s = exchange_code(port, app.server->issue_launch_code());
    REQUIRE(s.status == 200);
    app.frames_on.store(false);
    const std::string body = "{}";
    const api_sock fd = open_socket(port);
    const std::string r = "POST /v0/commands/run.pause HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                          "\r\nAuthorization: Bearer " + s.token + "\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
    ::send(fd, r.data(), (int)r.size(), 0);
    REQUIRE_MESSAGE(wait_until([&] { return app.server->stats().pending == 1; }, [&] { return sock_readable(fd); }),
                    "the call was answered or closed before the server held it");
    app.server->end_session("the page came back to the app");
    app.frames_on.store(true);
    const Response late = parse_response(read_all(fd));
    api_close(fd);
    CHECK(late.status == 401);
    CHECK(gw->submitted() == 0);
    app.server->set_command_gateway(nullptr);
}

TEST_CASE("api: the stream refuses the browser session's tokens") {
    FakeApp app(page_options());
    const Exchanged s = exchange_code(app.port(), app.server->issue_launch_code());
    REQUIRE(s.status == 200);
    const auto refused = [&](const std::string& t) {
        std::string role, why;
        const bool opened = viewer_handshake(app.server->stream_url() + "?token=" + t, &role, &why);
        return !opened && why.find("403") != std::string::npos;
    };
    CHECK(refused(s.token));
    CHECK(refused(s.asset_token));
    CHECK(refused(app.server->issue_launch_code()));
}

TEST_CASE("api: a command's body is a JSON object, checked without building it") {
    using caliper_api::BodyShape;
    using caliper_api::body_shape;
    for (const char* obj : {"{}", " { } ", "{\"a\":1}", "{\"a\":[1,-2.5e+3,true,false,null,\"x\\u00e9\\n\"]}",
                            "{\"emoji\":\"\\ud83d\\ude00\"}", "{\"a\":{\"b\":{}}}", "\t{\"k\":0}\r\n"}) {
        CAPTURE(obj);
        CHECK(body_shape(obj) == BodyShape::Object);
    }
    for (const char* other : {"[]", "1", "\"s\"", "null", "true", "[{}]"}) {
        CAPTURE(other);
        CHECK(body_shape(other) == BodyShape::NotObject);
    }
    for (const char* bad : {"", " ", "{", "{\"a\"}", "{\"a\":}", "{\"a\":1,}", "{'a':1}", "{\"a\":01}", "{\"a\":1.}",
                            "{\"a\":.5}", "{\"a\":+1}", "{\"a\":NaN}", "{\"a\":tru}", "{} {}", "{\"a\":\"\\x\"}",
                            "{\"a\":\"\\ud800\"}", "{\"a\":\"\\udc00\"}", "{\"a\":\"\\u12g4\"}", "{a:1}",
                            "{\"a\":[1 2]}"}) {
        CAPTURE(bad);
        CHECK(body_shape(bad) == BodyShape::NotJson);
    }
    CHECK(body_shape(std::string("{\"a\":\"\x01\"}")) == BodyShape::NotJson);    // a raw control character
    CHECK(body_shape(std::string("{\"a\":\"\xff\"}")) == BodyShape::NotJson);    // not UTF-8
    std::string deep(64, '[');
    deep += std::string(64, ']');
    CHECK(body_shape("{\"a\":" + std::string(63, '[') + std::string(63, ']') + "}") == BodyShape::Object);
    CHECK(body_shape("{\"a\":" + deep + "}") == BodyShape::TooDeep);
}

TEST_CASE("api: the command endpoints hand requests to the gateway on the frame thread, with every refusal") {
    caliper_api::Options o;
    o.command_approval_wait_ms = 4321;
    o.mcp_token = "api_mcp_token-0123456789abcdefghij";
    const std::string mcp = o.mcp_token;
    FakeApp app(o);
    const uint16_t port = app.port();
    const std::string agent = app.server->issue_token("agent");
    // A command with another token than the session token.
    auto post_as = [&](const std::string& token, const std::string& name, const std::string& b,
                       const std::string& extra = {}) {
        return http(port, "POST", "/v0/commands/" + name,
                    bearer(token) + "Content-Type: application/json\r\nContent-Length: " + std::to_string(b.size()) +
                        "\r\n" + extra,
                    {}, b);
    };
    // No gateway: 404, as for any path the API does not serve.
    CHECK(http(port, "GET", "/v0/commands", bearer()).status == 404);
    CHECK(post_command(port, "blueprint.get", "{}").status == 404);
    CHECK(http(port, "GET", "/v0/approvals/ap-1", bearer()).status == 404);

    auto gw = std::make_shared<FakeGateway>();
    app.server->set_command_gateway(gw);
    Response table = http(port, "GET", "/v0/commands", bearer());
    CHECK(table.status == 200);
    CHECK(table.body == "{\"commands\":[],\"version\":0}");
    CHECK(http(port, "GET", "/v0/commands?token=" + kToken).status == 200);

    const std::string args = "{\"id\": \"heat\", \"patch\": {\"title\": \"Entropy\"}}";
    Response r = post_as(mcp, "panel.patch", args, "X-Caliper-Group: turn-7\r\nX-Caliper-Preview: try-2\r\n");
    CHECK(r.status == 200);
    CHECK(r.headers["content-type"] == "application/json");
    Json env = parse_json(r.body);
    CHECK(env.find("ok")->as_bool());
    CHECK(env.find("id")->as_string().rfind("api-", 0) == 0);
    CHECK(env.find("result")->find("name")->as_string() == "panel.patch");
    CHECK(env.find("result")->find("origin")->as_string() == "mcp");
    CHECK(env.find("result")->find("group")->as_string() == "turn-7");
    CHECK(env.find("result")->find("preview")->as_string() == "try-2");
    CHECK(env.find("result")->find("args")->as_string() == args);
    REQUIRE(gw->submitted() == 1);
    CHECK(gw->requests[0].approval_wait_ms == 4321);
    CHECK(gw->threads[0] == app.frame.get_id());
    // From api the command answers at once when it needs approval; agent waits as mcp does.
    CHECK(post_command(port, "blueprint.get", "{}").status == 200);
    CHECK(post_as(agent, "blueprint.get", "{}").status == 200);
    REQUIRE(gw->submitted() == 3);
    CHECK(gw->requests[1].origin == "api");
    CHECK(gw->requests[1].approval_wait_ms == 0);
    CHECK(gw->requests[1].group.empty());
    CHECK(gw->requests[1].preview.empty());
    CHECK(gw->requests[2].origin == "agent");
    CHECK(gw->requests[2].approval_wait_ms == 4321);
    // A body that is JSON but not an object, or too deep, is the command layer's
    // invalid_args with 200; the gateway never sees it.
    for (const std::string& body : {std::string("[1,2]"), "{\"a\":" + std::string(70, '[') + std::string(70, ']') + "}"}) {
        Response bad = post_command(port, "blueprint.get", body);
        CHECK(bad.status == 200);
        Json e = parse_json(bad.body);
        CHECK_FALSE(e.find("ok")->as_bool());
        CHECK(e.find("error")->find("code")->as_string() == "command.invalid_args");
        CHECK(e.find("error")->find("where")->as_string() == "args");
    }
    // The approval of an api call.
    Response look = http(port, "GET", "/v0/approvals/ap-9", bearer());
    CHECK(look.status == 200);
    CHECK(look.body == "{\"approval\":\"ap-9\",\"result\":null,\"state\":\"unknown\"}");
    CHECK(gw->lookups.size() == 1);
    CHECK(http(port, "GET", "/v0/approvals/a%2Fb", bearer()).status == 400);

    // Refusals; none reaches the command layer. A request with the token and
    // a length within 1 MiB has its body read before it is refused; the others
    // are refused from the head, and these tests send no body with them.
    const std::string body = "{}";
    // A claim of the app's own origins is ignored: the command runs as its
    // token's, api here, and reaches the gateway as such.
    CHECK(post_command(port, "blueprint.get", body, "X-Caliper-Origin: ui\r\n").status == 200);
    CHECK(post_command(port, "blueprint.get", body, "X-Caliper-Origin: builder\r\n").status == 200);
    REQUIRE(gw->submitted() == 5);
    CHECK(gw->requests[3].origin == "api");
    CHECK(gw->requests[4].origin == "api");
    CHECK(post_command(port, "blueprint.get", body, "X-Caliper-Preview: a\r\nX-Caliper-Preview: b\r\n").status == 400);
    CHECK(http(port, "POST", "/v0/commands/blueprint.get", bearer() + "Content-Type: text/plain\r\nContent-Length: 2\r\n",
               {}, body).status == 415);
    CHECK(http(port, "POST", "/v0/commands/blueprint.get", "Content-Type: application/json\r\nContent-Length: 2\r\n")
              .status == 401);
    CHECK(http(port, "POST", "/v0/commands/blueprint.get", bearer() + "Content-Type: application/json\r\n", {}, "").status ==
          411);
    CHECK(http(port, "POST", "/v0/commands/blueprint.get",
               bearer() + "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n", {}, "").status == 501);
    // Over 1 MiB: refused from the head, without reading the body.
    Response big = http(port, "POST", "/v0/commands/blueprint.get", json_head(size_t(1) << 21));
    CHECK(big.status == 413);
    CHECK(parse_json(big.body).find("error")->as_string().find("1 MiB") != std::string::npos);
    CHECK(post_command(port, "blueprint.get", "{\"a\":").status == 400);
    CHECK(post_command(port, "blueprint.get", "").status == 400);
    CHECK(http(port, "POST", "/v0/commands/blueprint.get", json_head(2), "evil.example:1").status == 403);
    CHECK(http(port, "POST", "/v0/commands/blueprint.get", json_head(2, "Origin: https://evil.example\r\n")).status == 403);
    CHECK(http(port, "GET", "/v0/commands/blueprint.get", bearer()).status == 405);
    CHECK(gw->submitted() == 5);
    // A body of exactly 1 MiB is read and handed over.
    std::string mib = "{\"text\":\"" + std::string((size_t(1) << 20) - 11, 'x') + "\"}";
    REQUIRE(mib.size() == size_t(1) << 20);
    CHECK(post_command(port, "blueprint.set_text", mib).status == 200);
    REQUIRE(gw->submitted() == 6);
    CHECK(gw->requests[5].args == mib);
    // Other endpoints still refuse a body.
    CHECK(http(port, "POST", "/v0/instruments/ai.caliperapp.hello-world/launch", bearer() + "Content-Length: 2\r\n", {}, body)
              .status == 413);

    // An incomplete request belongs to the workspace that accepted its head.
    const auto partial = open_socket(port);
    REQUIRE(partial != (api_sock)-1);
    const std::string head = "POST /v0/commands/blueprint.new HTTP/1.1\r\nHost: 127.0.0.1:" +
                             std::to_string(port) + "\r\n" + json_head(body.size()) + "\r\n{";
    REQUIRE(::send(partial, head.data(), (int)head.size(), 0) == (int)head.size());
    // The hub serves this later request while it waits for the first body.
    REQUIRE(http(port, "GET", "/v0/info", bearer()).status == 200);
    auto replacement = std::make_shared<FakeGateway>();
    app.server->set_command_gateway(replacement);
    REQUIRE(::send(partial, "}", 1, 0) == 1);
    const auto changed = parse_response(read_all(partial));
    api_close(partial);
    CHECK(changed.status == 409);
    CHECK(replacement->submitted() == 0);

    // Clearing the gateway makes the endpoints 404 again.
    app.server->set_command_gateway(nullptr);
    CHECK(post_command(port, "blueprint.get", body).status == 404);
}

TEST_CASE("api: a held command blocks neither the stream nor API v0, and held commands are bounded") {
    caliper_api::Options o;
    o.max_commands = 2;
    o.command_timeout_ms = 600;
    FakeApp app(o);
    const uint16_t port = app.port();
    auto gw = std::make_shared<FakeGateway>();
    gw->release->store(false);
    app.server->set_command_gateway(gw);

    const api_sock a = send_command(port, "loader.delete", "{\"id\":\"x\"}", "X-Caliper-Origin: mcp\r\n");
    const api_sock b = send_command(port, "loader.delete", "{\"id\":\"y\"}", "X-Caliper-Origin: agent\r\n");
    REQUIRE_MESSAGE(wait_until([&] { return app.server->stats().commands_held == 2; },
                               [&] { return sock_readable(a) || sock_readable(b); }),
                    "a command was answered or closed before both were held");
    // Everything else is served meanwhile.
    CHECK(http(port, "GET", "/v0/info", bearer()).status == 200);
    CHECK(http(port, "GET", "/v0/instruments", bearer()).status == 200);
    CHECK(http(port, "GET", "/v0/commands", bearer()).status == 200);
    CHECK(http(port, "GET", "/v0/approvals/ap-1", bearer()).status == 200);
    std::string role, why;
    CHECK_MESSAGE(viewer_handshake("ws://127.0.0.1:" + std::to_string(port) + "/v3/stream?token=" + kToken, &role, &why),
                  why);
    // A third command is refused while two are held.
    Response busy = post_command(port, "blueprint.get", "{}");
    CHECK(busy.status == 503);
    CHECK(busy.headers["retry-after"] == "1");
    // Released, both are answered.
    gw->release->store(true);
    const Response ra = parse_response(read_all(a)), rb = parse_response(read_all(b));
    api_close(a);
    api_close(b);
    CHECK(ra.status == 200);
    CHECK(rb.status == 200);
    CHECK(parse_json(ra.body).find("result")->find("args")->as_string() == "{\"id\":\"x\"}");
    CHECK(app.server->stats().commands_held == 0);

    // A held command with no answer within command_timeout_ms gets 504.
    gw->release = std::make_shared<std::atomic<bool>>(false);
    const auto t0 = std::chrono::steady_clock::now();
    Response late = post_command(port, "blueprint.get", "{}", "X-Caliper-Origin: mcp\r\n");
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(late.status == 504);
    CHECK(parse_json(late.body).find("error")->as_string().find("may still complete") != std::string::npos);
    // A held command's deadline is command_timeout_ms after the frame thread
    // takes it, in whole milliseconds of monotonic_ms(), thus at most 1 ms
    // early. The 504 status and its message prove that this deadline fired,
    // thus no upper time bound.
    CHECK(waited >= (o.command_timeout_ms - 1) / 1000.0);
    CHECK(app.server->stats().commands_held == 0);
}

TEST_CASE("api: a command waits for the frame thread like every call, and stopping answers held commands") {
    caliper_api::Options o;
    o.frame_timeout_ms = 300;
    auto app = std::make_unique<FakeApp>(o);
    const uint16_t port = app->port();
    auto gw = std::make_shared<FakeGateway>();
    gw->release->store(false);
    app->server->set_command_gateway(gw);
    // The frame thread takes nothing: 504 after frame_timeout_ms, never submitted.
    app->frames_on.store(false);
    CHECK(post_command(port, "blueprint.get", "{}").status == 504);
    CHECK(http(port, "GET", "/v0/approvals/ap-1", bearer()).status == 504);
    CHECK(gw->submitted() == 0);
    // Taken and held past frame_timeout_ms; the server's stop answers it with 503.
    app->frames_on.store(true);
    const api_sock a = send_command(port, "loader.delete", "{\"id\":\"x\"}", "X-Caliper-Origin: mcp\r\n");
    REQUIRE_MESSAGE(wait_until([&] { return app->server->stats().commands_held == 1; }, [&] { return sock_readable(a); }),
                    "the command was answered or closed before it was held");
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    CHECK(app->server->stats().commands_held == 1);
    app.reset();
    const Response r = parse_response(read_all(a));
    api_close(a);
    CHECK(r.status == 503);
    CHECK(r.body.find("closing") != std::string::npos);
}

// ---- the window's captures (api/window_captures.h) --------------------------------------
namespace {
// A renderer whose window read-back the test scripts: requests are counted, and
// poll() returns what `next` says.
struct ScriptedRenderer final : caliper_host::HostRenderer {
    bool supported = true;
    int requests = 0;
    WindowCapture next = WindowCapture::Pending;
    int w = 3, h = 2;
    bool init(GLFWwindow*) override { return true; }
    void new_frame() override {}
    void render(int, int) override {}
    void shutdown() override {}
    const char* name() const override { return "scripted"; }
    uint64_t tex_create_rgba8(int, int) override { return 0; }
    bool tex_upload_rgba8(uint64_t, const void*, int, int) override { return false; }
    void tex_release(uint64_t) override {}
    uint64_t tex_imtexture_id(uint64_t) override { return 0; }
    bool tex_update_from_device(uint64_t, const CaliperTensor&, const uint32_t*, float, float) override {
        return false;
    }
    void window_hints() override {}
    bool window_capture_supported() const override { return supported; }
    bool window_capture_request() override {
        if (!supported) return false;
        ++requests;
        return true;
    }
    WindowCapture window_capture_poll(std::vector<uint8_t>* rgba, int* pw, int* ph) override {
        if (next == WindowCapture::Ready) {
            rgba->assign((size_t)w * (size_t)h * 4, 7);
            *pw = w;
            *ph = h;
        }
        return next;
    }
};
}  // namespace

TEST_CASE("api: a capture in the window waits for the read-back of a presented frame, never the frame loop") {
    ScriptedRenderer r;
    caliper_host::WindowCaptures caps;
    std::vector<std::pair<uint64_t, std::string>> answers;   // ticket, "WxH" or "status: reason"
    auto done = [&](uint64_t t, uint32_t w, uint32_t h, std::vector<uint8_t> rgba) {
        CHECK(rgba.size() == (size_t)w * h * 4);
        answers.emplace_back(t, std::to_string(w) + "x" + std::to_string(h));
    };
    auto fail = [&](uint64_t t, int status, const std::string& why) {
        answers.emplace_back(t, std::to_string(status) + ": " + why);
    };
    // Two calls of one frame arm one read-back.
    caps.add(1);
    caps.add(2);
    caps.before_frame(r, fail);
    CHECK(r.requests == 1);
    caps.after_frame(r, done, fail);   // still copying: nothing answered, nothing waited for
    CHECK(answers.empty());
    // A call while that copy is in flight waits for the next read-back.
    caps.add(3);
    caps.before_frame(r, fail);
    CHECK(r.requests == 1);
    r.next = caliper_host::HostRenderer::WindowCapture::Ready;
    caps.after_frame(r, done, fail);
    REQUIRE(answers.size() == 2);
    CHECK(answers[0] == std::make_pair(uint64_t(1), std::string("3x2")));
    CHECK(answers[1] == std::make_pair(uint64_t(2), std::string("3x2")));
    CHECK(caps.pending() == 1);
    caps.before_frame(r, fail);
    CHECK(r.requests == 2);
    r.next = caliper_host::HostRenderer::WindowCapture::Failed;
    caps.after_frame(r, done, fail);
    REQUIRE(answers.size() == 3);
    CHECK(answers[2].first == 3);
    CHECK(answers[2].second.rfind("500: could not read the window's frame back from the scripted renderer", 0) == 0);
    CHECK(caps.pending() == 0);
    // A renderer that cannot read its window back answers 501 with the reason.
    r.supported = false;
    caps.add(4);
    caps.before_frame(r, fail);
    REQUIRE(answers.size() == 4);
    CHECK(answers[3].second == "501: " + caliper_host::WindowCaptures::unsupported("scripted"));
    CHECK(answers[3].second.find("caliper shot --api") != std::string::npos);
    CHECK(caps.pending() == 0);
}

// ---- caliper shot --api as a process ------------------------------------------------------
// Runs the caliper executable named by CALIPER_TEST_CALIPER_EXE (the ctest
// entry caliper_cli_api sets it, and CALIPER_TEST_INSTRUMENTS to the build's
// instruments folder) as `caliper shot --api`: no window, the page drawn into the
// offscreen canvas. Without a GPU, shot cannot draw and the run is reported
// as skipped, as the shot tests do. POSIX only (it sends a signal).
#ifndef _WIN32
TEST_CASE("api: caliper shot --api serves every endpoint as a process and stops on SIGTERM") {
    const char* exe = std::getenv("CALIPER_TEST_CALIPER_EXE");
    const char* instruments = std::getenv("CALIPER_TEST_INSTRUMENTS");
    if (!exe || !*exe || !instruments || !*instruments) {
        MESSAGE("CALIPER_TEST_CALIPER_EXE or CALIPER_TEST_INSTRUMENTS is not set: run the ctest entry caliper_cli_api");
        return;
    }
    TempDir t("process");
    const std::string data = t.str("data");
    const std::string out_png = t.str("shot.png");
    // The person's session token comes from a file only its owner can read
    // (--api-token-file), and the process never prints it.
    const std::string token_file = t.str("api-token");
    const std::string person = caliper_net::random_token();
    std::ofstream(token_file) << person << "\n";
    fs::permissions(token_file, fs::perms::owner_read | fs::perms::owner_write);
    Proc p;
    REQUIRE(p.start(exe,
                    {"shot", "--instruments", instruments, "--launch", "ai.caliperapp.hello-world", "--size", "640x400",
                     "--frames", "36000", "--out", out_png, "--api", "--api-port", "0", "--api-token-file", token_file},
                    {"CALIPER_DATA_DIR=" + data}));
    while (p.text.find("[api] Caliper API on ") == std::string::npos &&
           p.text.find("shot cannot draw offscreen") == std::string::npos && !p.eof && !p.exited()) {
        p.read_some(20);
    }
    p.read_some(0);
    if (p.text.find("shot cannot draw offscreen") != std::string::npos) {
        const char* require = std::getenv("CALIPER_REQUIRE_GPU");
        REQUIRE_MESSAGE(!(require && std::string(require) == "1"), p.text);
        MESSAGE("caliper shot --api: run skipped: no GPU");
        return;
    }
    REQUIRE_MESSAGE(p.text.find("[api] Caliper API on ") != std::string::npos, p.text);

    // The API file: owner only, with the port and the outside agents' token
    // (mcp), never the person's token.
    const std::string api_file = (fs::path(data) / "api.json").string();
    REQUIRE(fs::exists(api_file));
    CHECK((fs::status(api_file).permissions() & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
    std::ifstream af(api_file);
    const std::string api_text((std::istreambuf_iterator<char>(af)), std::istreambuf_iterator<char>());
    const Json api = parse_json(api_text);
    uint64_t port64 = 0;
    REQUIRE(api.find("port")->get_u64(&port64));
    const uint16_t port = (uint16_t)port64;
    const std::string token = api.find("token")->as_string();
    CHECK(caliper_net::valid_token(token));
    CHECK(api.find("url")->as_string() == "http://127.0.0.1:" + std::to_string(port) + "/v0");
    CHECK(api.find("stream_url")->as_string() == "ws://127.0.0.1:" + std::to_string(port) + "/v3/stream");
    // The start line names the token's file, not the token.
    const std::string line = "[api] Caliper API on http://127.0.0.1:" + std::to_string(port) +
                             "/v0 with the session token from " + token_file + " (agents read " + api_file +
                             ", whose commands are reviewed)";
    CHECK_MESSAGE(p.text.find(line) != std::string::npos, p.text);
    CHECK(person != token);
    CHECK(api_text.find(person) == std::string::npos);

    // info
    Response info = http(port, "GET", "/v0/info", bearer(token));
    REQUIRE(info.status == 200);
    const Json ij = parse_json(info.body);
    CHECK_FALSE(ij.find("host")->as_string().empty());
    int64_t epoch = 0;
    CHECK(ij.find("abi_epoch")->get_i64(&epoch));
    CHECK(epoch == CALIPER_ABI_EPOCH);
    CHECK(ij.find("services")->size() > 0);
    CHECK(ij.has("sdk"));

    // instruments: the shot's instrument is ACTIVE, the other one READY.
    auto status_of = [&](const std::string& id) {
        Response r = http(port, "GET", "/v0/instruments", bearer(token));
        REQUIRE(r.status == 200);
        const Json j = parse_json(r.body);
        for (const Json& e : j.find("instruments")->items())
            if (e.find("id")->as_string() == id) return e.find("status")->as_string();
        return std::string("absent");
    };
    CHECK(status_of("ai.caliperapp.hello-world") == "ACTIVE");
#ifndef CALIPER_TESTS_NO_TORCH_INSTRUMENTS
    CHECK(status_of("ai.caliperapp.mnist") == "READY");
#endif

    // capture: a PNG of the shot's size that is not one flat colour.
    auto capture = [&] {
        Response r = http(port, "GET", "/v0/capture.png?token=" + token);
        REQUIRE(r.status == 200);
        CHECK(r.headers["content-type"] == "image/png");
        int w = 0, h = 0, n = 0;
        unsigned char* px = stbi_load_from_memory((const unsigned char*)r.body.data(), (int)r.body.size(), &w, &h, &n, 4);
        REQUIRE_MESSAGE(px != nullptr, stbi_failure_reason());
        std::unordered_set<uint32_t> colours;
        for (size_t i = 0; i < (size_t)w * (size_t)h; ++i) {
            const unsigned char* q = px + i * 4;
            colours.insert((uint32_t)q[0] | (uint32_t)q[1] << 8 | (uint32_t)q[2] << 16 | (uint32_t)q[3] << 24);
        }
        stbi_image_free(px);
        CHECK(w == 640);
        CHECK(h == 400);
        CHECK(colours.size() > 1);
        return colours.size();
    };
    capture();

    // launch: another instrument, the same one again, an unknown one.
#ifndef CALIPER_TESTS_NO_TORCH_INSTRUMENTS
    Response launched = http(port, "POST", "/v0/instruments/ai.caliperapp.mnist/launch", bearer(token));
    REQUIRE_MESSAGE(launched.status == 200, launched.body);
    const Json lj = parse_json(launched.body);
    CHECK(lj.find("id")->as_string() == "ai.caliperapp.mnist");
    CHECK_FALSE(lj.find("already_open")->as_bool());
    CHECK(status_of("ai.caliperapp.mnist") == "ACTIVE");
    CHECK(status_of("ai.caliperapp.hello-world") == "READY");
    Response again = http(port, "POST", "/v0/instruments/ai.caliperapp.mnist/launch", bearer(token));
    CHECK(again.status == 200);
    CHECK(parse_json(again.body).find("already_open")->as_bool());
#else
    Response again = http(port, "POST", "/v0/instruments/ai.caliperapp.hello-world/launch", bearer(token));
    CHECK(again.status == 200);
    CHECK(parse_json(again.body).find("already_open")->as_bool());
#endif
    CHECK(http(port, "POST", "/v0/instruments/dev.example.nowhere/launch", bearer(token)).status == 404);
    CHECK(http(port, "POST", "/v0/instruments/ai.caliperapp.hello-world/launch?token=" + token).status == 401);
    CHECK(http(port, "GET", "/v0/instruments/ai.caliperapp.hello-world/launch", bearer(token)).status == 405);
    capture();

    // The stream's handshake on both paths: the app answers as the hub, to
    // the start line's token and to the API file's, which watches the stream
    // and may not control a run.
    for (const char* path : {"/v3/stream", "/v0/stream"}) {
        std::string role, why;
        REQUIRE_MESSAGE(viewer_handshake("ws://127.0.0.1:" + std::to_string(port) + path + "?token=" + person, &role, &why), why);
        CHECK(role == CALIPER_NET_ROLE_HUB);
        CHECK_MESSAGE(viewer_handshake("ws://127.0.0.1:" + std::to_string(port) + path + "?token=" + token, &role, &why), why);
    }

    // The native viewer (caliper-viewer --headless, the app's NetSource)
    // attaches through /v3/stream on the API port, unchanged, to a session that
    // a fake producer streams into the app.
    if (const char* viewer = std::getenv("CALIPER_TEST_VIEWER_EXE"); viewer && *viewer) {
        TinyProducer prod;
        REQUIRE(prod.connect("ws://127.0.0.1:" + std::to_string(port) + "/v3/stream?token=" + person));
        while (!prod.welcomed && !prod.closed) prod.pump(10);
        REQUIRE(prod.welcomed);
        // The viewer writes the heat view to its dump folder at each new update. After the first
        // one, SIGTERM ends it gracefully, and it prints what it received.
        const std::string dump = t.str("viewer-dump");
        fs::create_directories(dump);
        Proc v;
        REQUIRE(v.start(viewer, {"--headless", "--url", "ws://127.0.0.1:" + std::to_string(port) + "/v3/stream?token=" + person,
                                 "--stats", "--data-dir", t.str("viewer-data"), "--dump-dir", dump}, {}));
        const std::string heat = dump + "/heat.json";
        while (!fs::exists(heat) && !v.exited() && !prod.closed) {
            prod.pump(5);
            v.read_some(0);
        }
        REQUIRE_MESSAGE(fs::exists(heat), v.text);
        REQUIRE(v.stop());
        while (!v.exited() && !prod.closed) {   // the producer serves the viewer until it ends
            prod.pump(5);
            v.read_some(0);
        }
        const int code = v.wait();
        CHECK_MESSAGE(code == 0, v.text);
        CHECK_MESSAGE(v.text.find("received session=tiny-producer ") != std::string::npos, v.text);
        const size_t at = v.text.find("received view=heat kind=heatmap updates=");
        REQUIRE_MESSAGE(at != std::string::npos, v.text);
        CHECK(std::atoi(v.text.c_str() + at + std::strlen("received view=heat kind=heatmap updates=")) > 0);
        CHECK(prod.subscribes >= 1);
        // A bad link fails the viewer, and nothing it prints repeats the token.
        for (const std::string bad : {"ws:///v3/stream?token=", "ws://127.0.0.1:99999/v3/stream?token="}) {
            Proc b;
            REQUIRE(b.start(viewer, {"--headless", "--url", bad + person, "--exit-after", "3",
                                     "--data-dir", t.str("viewer-data")}, {}));
            const int bad_code = b.wait();
            CHECK_MESSAGE(bad_code == 2, b.text);
            CHECK_MESSAGE(b.text.find(person) == std::string::npos, b.text);
            CHECK_MESSAGE(b.text.find(bad.substr(0, bad.find('?'))) != std::string::npos, b.text);
        }
    } else {
        MESSAGE("CALIPER_TEST_VIEWER_EXE is not set: the native viewer's attach through /v3/stream is not run");
    }

    // Refusals.
    CHECK(http(port, "GET", "/v0/info").status == 401);
    CHECK(http(port, "GET", "/v0/info", bearer(token), "evil.example:" + std::to_string(port)).status == 403);
    CHECK(http(port, "GET", "/v0/info", bearer(token) + "Origin: https://evil.example\r\n").status == 403);
    CHECK(http(port, "GET", "/", bearer(token)).status == 404);

    // SIGTERM ends the frames; the shot writes its image of the instrument it
    // shows and leaves neither the API file nor a listening socket.
    REQUIRE(p.stop());   // the app still runs when the test stops it
    CHECK(p.wait() == 0);
#ifndef CALIPER_TESTS_NO_TORCH_INSTRUMENTS
    const std::string expected_shot_id = "ai.caliperapp.mnist";
#else
    const std::string expected_shot_id = "ai.caliperapp.hello-world";
#endif
    CHECK_MESSAGE(p.text.find("wrote " + out_png + ": " + expected_shot_id + " at 640x400 after ") != std::string::npos, p.text);
    CHECK(fs::exists(out_png));
    CHECK_FALSE(fs::exists(api_file));
    CHECK(open_socket(port) == (api_sock)-1);
    CHECK(p.text.find(token) == std::string::npos);    // the API file's token is never printed
    CHECK(p.text.find(person) == std::string::npos);   // nor the person's, on standard output or error

    // A token file that other users can read is refused, as serve's
    // --token-file is, and the shot exits before it serves.
    fs::permissions(token_file, fs::perms::owner_read | fs::perms::owner_write | fs::perms::others_read);
    Proc q;
    REQUIRE(q.start(exe,
                    {"shot", "--instruments", instruments, "--launch", "ai.caliperapp.hello-world", "--size", "640x400",
                     "--frames", "36000", "--out", t.str("refused.png"), "--api", "--api-port", "0",
                     "--api-token-file", token_file},
                    {"CALIPER_DATA_DIR=" + data}));
    CHECK(q.wait() == 1);
    CHECK_MESSAGE(q.text.find("chmod 600") != std::string::npos, q.text);
    CHECK(q.text.find(person) == std::string::npos);
    CHECK_FALSE(fs::exists(api_file));
}

// ---- the app itself, hidden (--hidden), as a process -------------------------------------
// Runs the caliper executable as the app with its window never shown
// (--hidden: no Dock icon, no menu bar, no focus) and Caliper API on, with
// its data folder, user instruments folder and window size set for the test. A
// client reads the token from the API file and uses every endpoint; the
// capture is the frame the hidden window presents, read back on Metal. SIGTERM
// closes the app normally. Without a Metal device the app falls back to GL,
// which cannot read its window back, and the run is reported as skipped.
namespace {
bool decode_png(const std::string& body, int* w, int* h, std::vector<uint8_t>* px) {
    int n = 0;
    unsigned char* p = stbi_load_from_memory((const unsigned char*)body.data(), (int)body.size(), w, h, &n, 4);
    if (!p) return false;
    px->assign(p, p + (size_t)*w * (size_t)*h * 4);
    stbi_image_free(p);
    return true;
}
}  // namespace

TEST_CASE("api: the hidden app serves every endpoint through its window and stops on SIGTERM") {
    const char* exe = std::getenv("CALIPER_TEST_CALIPER_EXE");
    const char* instruments = std::getenv("CALIPER_TEST_INSTRUMENTS");
    if (!exe || !*exe || !instruments || !*instruments) {
        MESSAGE("CALIPER_TEST_CALIPER_EXE or CALIPER_TEST_INSTRUMENTS is not set: run the ctest entry caliper_cli_app_hidden");
        return;
    }
    TempDir t("app-hidden");
    const std::string data = t.str("data");
    fs::create_directories(t.str("user-instruments"));
    Proc p;
    const auto build_dir = fs::path(exe).parent_path();
    const auto fixtures = t.str("fixtures");
    fs::copy(build_dir / "test-instruments", fixtures, fs::copy_options::recursive);
    REQUIRE(p.start(exe, {"--hidden", "--instruments", instruments, "--instruments", fixtures,
                          "--api", "--api-port", "0"},
                    {"CALIPER_DATA_DIR=" + data, "CALIPER_USER_INSTRUMENTS_DIR=" + t.str("user-instruments"),
                     "CALIPER_WINDOW_SIZE=640x400", "CALIPER_THROWING_WHERE=frame"}));
    while (p.text.find("[api] Caliper API on ") == std::string::npos && !p.eof && !p.exited()) {
        p.read_some(20);
    }
    p.read_some(0);
    REQUIRE_MESSAGE(p.text.find("[api] Caliper API on ") != std::string::npos, p.text);
    if (p.text.find("[renderer] metal") == std::string::npos) {
        const char* require = std::getenv("CALIPER_REQUIRE_GPU");
        REQUIRE_MESSAGE(!(require && std::string(require) == "1"), p.text);
        MESSAGE("caliper --hidden --api: run skipped: no GPU (no Metal device)");
        return;
    }
    // Never shown, never focused, no Dock icon or menu bar.
    CHECK_MESSAGE(p.text.find("[hidden] the window is not shown (visible 0, focused 0, background policy 1") !=
                      std::string::npos,
                  p.text);

    // The token, read from the API file as a client reads it.
    const std::string api_file = (fs::path(data) / "api.json").string();
    REQUIRE(fs::exists(api_file));
    std::ifstream af(api_file);
    const Json api = parse_json(std::string((std::istreambuf_iterator<char>(af)), std::istreambuf_iterator<char>()));
    uint64_t port64 = 0;
    REQUIRE(api.find("port")->get_u64(&port64));
    const uint16_t port = (uint16_t)port64;
    const std::string token = api.find("token")->as_string();
    CHECK(api.find("stream_url")->as_string() == "ws://127.0.0.1:" + std::to_string(port) + "/v3/stream");

    Response info = http(port, "GET", "/v0/info", bearer(token));
    REQUIRE(info.status == 200);
    CHECK(parse_json(info.body).find("services")->size() > 0);
    auto status_of = [&](const std::string& id, std::string* reason = nullptr) {
        Response r = http(port, "GET", "/v0/instruments", bearer(token));
        REQUIRE(r.status == 200);
        const Json j = parse_json(r.body);
        for (const Json& e : j.find("instruments")->items()) {
            if (e.find("id")->as_string() != id) continue;
            if (reason) *reason = e.find("reason")->as_string();
            return e.find("status")->as_string();
        }
        return std::string("absent");
    };
    CHECK(status_of("ai.caliperapp.hello-world") == "READY");

    // A capture: the frame the hidden window presents, at its framebuffer's
    // size (640 x 400 points, one or two pixels per point), not one colour.
    auto capture = [&](std::vector<uint8_t>* px) {
        Response r = http(port, "GET", "/v0/capture.png?token=" + token);
        REQUIRE_MESSAGE(r.status == 200, r.body);
        CHECK(r.headers["content-type"] == "image/png");
        int w = 0, h = 0;
        REQUIRE(decode_png(r.body, &w, &h, px));
        CHECK(((w == 640 && h == 400) || (w == 1280 && h == 800)));
        std::unordered_set<uint32_t> colours;
        for (size_t i = 0; i < (size_t)w * (size_t)h; ++i) {
            uint32_t c;
            std::memcpy(&c, px->data() + 4 * i, 4);
            colours.insert(c);
        }
        CHECK(colours.size() > 1);
    };
    std::vector<uint8_t> landing, page;
    capture(&landing);

    // Launch the hello_world fixture: the window then shows its page.
    Response launched = http(port, "POST", "/v0/instruments/ai.caliperapp.hello-world/launch", bearer(token));
    REQUIRE_MESSAGE(launched.status == 200, launched.body);
    CHECK(parse_json(launched.body).find("id")->as_string() == "ai.caliperapp.hello-world");
    // Waits until `done` holds. The app ending (exit or closed output) ends the wait with a failure.
    auto poll_until = [&](const auto& done) {
        for (;;) {
            if (done()) return true;
            if (p.eof || p.exited()) {
                p.read_some(0);
                REQUIRE_MESSAGE(done(), p.text);
                return true;
            }
            p.read_some(20);
        }
    };
    // Each wait follows a launch, so only PENDING, ACTIVE and CLOSING can still lead to the
    // target. Any other status ends the wait, because the target can then no longer come.
    auto reaches = [&](const std::string& id, const std::string& status, std::string* reason = nullptr) {
        return poll_until([&] {
            const std::string now = status_of(id, reason);
            REQUIRE_MESSAGE((now == status || now == "PENDING" || now == "ACTIVE" || now == "CLOSING"),
                            id << " is " << now);
            return now == status;
        });
    };
    REQUIRE(reaches("ai.caliperapp.hello-world", "ACTIVE"));
    capture(&page);
    CHECK(page.size() == landing.size());
    CHECK(page != landing);

    // The stream's handshake on the protocol's path, with the person's token
    // from the start line and with the API file's, which watches it.
    const std::string mark = "with the session token ";
    const size_t ts = p.text.find(mark) + mark.size();
    const std::string person = p.text.substr(ts, p.text.find(' ', ts) - ts);
    CHECK(caliper_net::valid_token(person));
    CHECK(person != token);
    std::string role, why;
    REQUIRE_MESSAGE(viewer_handshake("ws://127.0.0.1:" + std::to_string(port) + "/v3/stream?token=" + person, &role, &why),
                    why);
    CHECK(role == CALIPER_NET_ROLE_HUB);
    CHECK_MESSAGE(viewer_handshake("ws://127.0.0.1:" + std::to_string(port) + "/v3/stream?token=" + token, &role, &why),
                  why);

#ifdef __APPLE__
    // A library fault ends its process. The API reports the fault and accepts a new launch.
    const std::string throwing = "ai.caliperapp.test.throwing";
    const auto launch = [&](const std::string& id) {
        return http(port, "POST", "/v0/instruments/" + id + "/launch", bearer(token));
    };
    const auto first = launch(throwing);
    REQUIRE_MESSAGE(first.status == 200, first.body);
    std::string reason;
    REQUIRE(reaches(throwing, "QUARANTINED", &reason));
    REQUIRE(reason == "crashed in frame(): C++ exception: throwing_instrument.frame");
    // Replace only this app's copy. The rebuilt library keeps the descriptor
    // and draws successfully where the original always throws.
    const auto replacement = fs::path(fixtures) / "replacement.dylib";
    fs::copy_file(build_dir / "test-rebuilt/libthrowing.dylib", replacement);
    fs::rename(replacement, fs::path(fixtures) / "libthrowing.dylib");
    const std::string closing = caliper_api::error_json("The previous instrument process is still closing.");
    Response restart;
    const bool finished = poll_until([&] {
        restart = launch(throwing);
        return restart.status != 409 || restart.body != closing;
    });
    REQUIRE_MESSAGE(finished, restart.body);
    REQUIRE_MESSAGE(restart.status == 200, restart.body);
    const Json reply = parse_json(restart.body);
    const Json* status = reply.find("status");
    REQUIRE(status);
    REQUIRE(status->as_string() == "PENDING");
    REQUIRE(reaches(throwing, "ACTIVE"));
    REQUIRE_MESSAGE(p.read_until("The rebuilt instrument drew its first frame."), p.text);
#endif

    // SIGTERM closes the hidden window as a click would: the teardown runs, the
    // API file goes, nothing listens, no layout was written.
    REQUIRE(p.stop());   // the app still runs when the test stops it
    CHECK_MESSAGE(p.wait() == 0, p.text);
    CHECK_FALSE(fs::exists(api_file));
    CHECK_FALSE(fs::exists(fs::path(data) / "imgui.ini"));
    CHECK(open_socket(port) == (api_sock)-1);
    CHECK(p.text.find("the window became visible") == std::string::npos);
    // Without --api-token-file, the token that the app made is on its start
    // line once, and nowhere else in its standard output and error.
    CHECK(p.text.find(person, p.text.find(person) + 1) == std::string::npos);
}

// A relative --api-token-file names a file in the folder that the command
// started in. The bundled app (Caliper.app, which every macOS build
// assembles) moves into Contents/Resources when GLFW starts
// (GLFW_COCOA_CHDIR_RESOURCES), before Caliper API reads the file, so the
// command line makes the file absolute first.
TEST_CASE("api: the hidden app serves with a relative --api-token-file from another working folder") {
    const char* exe = std::getenv("CALIPER_TEST_CALIPER_EXE");
    if (!exe || !*exe) {
        MESSAGE("CALIPER_TEST_CALIPER_EXE is not set: run the ctest entry caliper_cli_app_hidden");
        return;
    }
#ifdef __APPLE__
    const fs::path app = fs::path(exe).parent_path() / "Caliper.app" / "Contents" / "MacOS" / "caliper";
#else
    const fs::path app = exe;
#endif
    REQUIRE_MESSAGE(fs::exists(app), app.string());
    TempDir t("app-token-file");
    const std::string data = t.str("data");
    fs::create_directories(t.str("user-instruments"));
    const std::string person = caliper_net::random_token();
    std::ofstream(t.str("api-token")) << person << "\n";
    fs::permissions(t.str("api-token"), fs::perms::owner_read | fs::perms::owner_write);
    // The app starts in the test's folder, the only folder that holds "api-token".
    const fs::path here = fs::current_path();
    fs::current_path(t.path);
    Proc p;
    const bool started =
        p.start(app.string(), {"--hidden", "--api", "--api-port", "0", "--api-token-file", "api-token"},
                {"CALIPER_DATA_DIR=" + data, "CALIPER_USER_INSTRUMENTS_DIR=" + t.str("user-instruments"),
                 "CALIPER_WINDOW_SIZE=640x400"});
    fs::current_path(here);
    REQUIRE(started);
    while (p.text.find("[api] Caliper API on ") == std::string::npos &&
           p.text.find("[api] not started") == std::string::npos && !p.eof && !p.exited()) {
        p.read_some(20);
    }
    p.read_some(0);
    REQUIRE_MESSAGE(p.text.find("[api] Caliper API on ") != std::string::npos, p.text);
    if (p.text.find("[renderer] metal") == std::string::npos) {
        const char* require = std::getenv("CALIPER_REQUIRE_GPU");
        REQUIRE_MESSAGE(!(require && std::string(require) == "1"), p.text);
        MESSAGE("caliper --hidden --api: run skipped: no GPU (no Metal device)");
        return;
    }
    // The start line names the file by its absolute path from the starting
    // folder, as the operating system reports that folder.
    const std::string file = (fs::canonical(t.path) / "api-token").lexically_normal().string();
    CHECK_MESSAGE(p.text.find("with the session token from " + file + " (agents read ") != std::string::npos, p.text);
    const std::string api_file = (fs::path(data) / "api.json").string();
    REQUIRE(fs::exists(api_file));
    std::ifstream af(api_file);
    const Json api = parse_json(std::string((std::istreambuf_iterator<char>(af)), std::istreambuf_iterator<char>()));
    uint64_t port64 = 0;
    REQUIRE(api.find("port")->get_u64(&port64));
    const uint16_t port = (uint16_t)port64;
    CHECK(http(port, "GET", "/v0/info", bearer(person)).status == 200);   // the file's token is the session token

    REQUIRE(p.stop());   // the app still runs when the test stops it
    CHECK_MESSAGE(p.wait() == 0, p.text);
    CHECK(p.text.find(person) == std::string::npos);   // never in its standard output or error
}
#endif
