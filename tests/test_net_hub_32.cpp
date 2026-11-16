// The hub (src/host/net/hub.h) with the scenes subset of the protocol 3.2
// draft, in one process: a Hub on its own thread, a fake producer that serves
// one scene as caliper.serve() does (the scene's state on SUBSCRIBE: a reset,
// then its batches, each with "state"), and fake viewers with and without the
// capability "scenes". It checks that the hub forwards SCENE_UPDATE and
// SCENE_CLEAR with each viewer's sub and shared sections, keeps the newest
// batch of each entity part with clears applied and sends it as the state of
// a late viewer after a reset of its own, coalesces a slow viewer's batches per
// entity part, and hides scenes from a viewer that did not announce them.
#include <doctest/doctest.h>

#include "caliper/live_net.h"
#include "net/hub.h"
#include "net/wire.h"
#include "net/ws.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace wire = caliper_net::wire;
using caliper_net::Bytes;
using caliper_net::Hub;
using caliper_net::HubOptions;
using caliper_net::Json;

namespace {

const std::string kToken32 = "hub_scene_token-0123456789abcdef";

uint64_t mono_ns32() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

struct Runner {
    std::unique_ptr<Hub> hub;
    std::thread thread;
    explicit Runner(size_t max_retained_bytes = size_t(1) << 30) {
        HubOptions o;
        o.token = kToken32;
        o.max_retained_bytes = max_retained_bytes;
        hub = std::make_unique<Hub>(std::move(o));
        std::string err;
        REQUIRE_MESSAGE(hub->listen(&err), err);
        thread = std::thread([this] { hub->run(); });
    }
    ~Runner() {
        hub->stop();
        thread.join();
    }
    std::string url() const { return "ws://127.0.0.1:" + std::to_string(hub->port()) + "/v3/stream?token=" + kToken32; }
};

struct In {
    std::shared_ptr<Bytes> buf;
    wire::Message m;
};

class Client {
public:
    virtual ~Client() = default;
    bool connect(const std::string& url) {
        std::string err;
        return client_.connect(url, &err);
    }
    void send(const wire::Message& m) {
        std::vector<uint8_t> b;
        REQUIRE(wire::encode(m, &b));
        client_.send(b.data(), b.size());
    }
    void poll() {
        for (auto& e : client_.poll(0)) {
            using T = caliper_net::Event::Type;
            if (e.type == T::Open) {
                open = true;
                on_open();
            } else if (e.type == T::Message) {
                In in;
                in.buf = std::make_shared<Bytes>(std::move(e.data));
                const wire::DecodeResult r = wire::decode(in.buf->data(), in.buf->size(), &in.m);
                if (!r.ok()) continue;
                if (auto* pi = std::get_if<wire::Ping>(&in.m)) send(wire::Pong{pi->nonce});
                inbox.push_back(in);
                on(inbox.back());
            }
        }
    }
    template <typename T>
    std::vector<const T*> all() const {
        std::vector<const T*> v;
        for (const auto& x : inbox)
            if (auto* p = std::get_if<T>(&x.m)) v.push_back(p);
        return v;
    }
    template <typename T>
    const T* last() const {
        for (auto it = inbox.rbegin(); it != inbox.rend(); ++it)
            if (auto* p = std::get_if<T>(&it->m)) return p;
        return nullptr;
    }
    // The scene messages of `sub`, in arrival order: SCENE_CLEAR as "clear", SCENE_UPDATE as its path.
    std::vector<std::string> scene_log(uint32_t sub, bool states_only = false) const {
        std::vector<std::string> out;
        for (const auto& x : inbox) {
            if (auto* u = std::get_if<wire::SceneUpdate>(&x.m)) {
                if (u->sub == sub && (!states_only || u->state)) out.push_back(u->path + ":" + u->part);
            } else if (auto* c = std::get_if<wire::SceneClear>(&x.m)) {
                if (c->sub == sub && (!states_only || c->state)) out.push_back(c->reset ? "reset" : "clear " + c->path);
            }
        }
        return out;
    }
    std::deque<In> inbox;
    bool open = false;

protected:
    virtual void on_open() {}
    virtual void on(In&) {}
    caliper_net::Client client_;
};

// One scene "world" (3-D, up +z) and a series "loss". The scene's batches are
// kept here, as Caliper LIB keeps them, and sent as its state on SUBSCRIBE.
class SceneProducer : public Client {
public:
    bool welcomed = false;
    std::vector<std::string> hub_caps;
    std::map<uint32_t, std::string> subs;     // sub -> view
    int subscribes = 0, scene_subscribes = 0;
    uint64_t seq = 0;
    std::vector<float> frame = {-1, -1, -1, 1, -1, -1};   // a segment, static
    std::map<std::string, std::vector<float>> clouds;    // path -> positions of a points batch

    wire::SceneUpdate update(uint32_t sub, const std::string& path, const std::vector<float>& pos, bool is_static,
                             bool state, const char* part = CALIPER_NET_PART_POINTS) {
        wire::SceneUpdate u;
        u.sub = sub;
        u.view = "world";
        u.seq = ++seq;
        u.stamp_ns = mono_ns32();
        u.path = path;
        u.part = part;
        u.is_static = is_static;
        u.state = state;
        if (std::string(part) == CALIPER_NET_PART_LINES) u.params.set("mode", CALIPER_NET_LINES_SEGMENTS);
        u.arrays.push_back(wire::Section::make("positions", CALIPER_NET_DTYPE_F32, {(int64_t)pos.size() / 3, 3},
                                               pos.data(), pos.size() * 4));
        return u;
    }
    std::vector<uint32_t> scene_subs() const {
        std::vector<uint32_t> v;
        for (auto& kv : subs)
            if (kv.second == "world") v.push_back(kv.first);
        return v;
    }
    void points(const std::string& path, std::vector<float> pos) {
        clouds[path] = pos;
        for (uint32_t sub : scene_subs()) send(update(sub, path, clouds[path], false, false));
    }
    void clear(const std::string& path) {
        clouds.erase(path);
        for (uint32_t sub : scene_subs()) {
            wire::SceneClear c;
            c.sub = sub;
            c.view = "world";
            c.seq = ++seq;
            c.stamp_ns = mono_ns32();
            c.path = path;
            send(c);
        }
    }

protected:
    void on_open() override {
        wire::Hello h;
        h.role = CALIPER_NET_ROLE_PRODUCER;
        h.capabilities = {CALIPER_NET_CAP_EVENTS, CALIPER_NET_CAP_SCENES};
        wire::Identity id;
        id.id = "clp-scene";
        id.script = "scene.py";
        id.pid = 7;
        id.start_unix_ms = 1763200000000ull;
        h.session = id.to_json();
        send(h);
    }
    void on(In& in) override {
        if (auto* w = std::get_if<wire::Welcome>(&in.m)) {
            welcomed = true;
            hub_caps = w->capabilities;
            wire::Views v;
            Json world = Json::object();
            world.set("id", 1);
            world.set("name", "world");
            world.set("kind", (int)CALIPER_NET_KIND_SCENE);
            world.set("sources", Json::array());
            Json sc = Json::object();
            sc.set("space", "3d");
            sc.set("up", "+z");
            sc.set("units", "m");
            world.set("scene", sc);
            v.views.push(world);
            Json loss = Json::object();
            loss.set("id", 2);
            loss.set("name", "loss");
            loss.set("kind", (int)CALIPER_NET_KIND_SERIES);
            loss.set("sources", Json::array());
            v.views.push(loss);
            send(v);
        } else if (auto* s = std::get_if<wire::Subscribe>(&in.m)) {
            ++subscribes;
            wire::ViewReply r;
            r.request_id = s->request_id;
            r.sub = s->sub;
            r.view = s->view;
            if (s->view == "world") {
                r.data_view = wire::scene_data_view();
            } else {
                Json b = Json::object();
                b.set("max_backfill", 4096);
                Json dv = Json::object();
                dv.set("budget", b);
                r.data_view = dv;
            }
            subs[s->sub] = s->view;
            send(r);
            if (s->view != "world") return;
            ++scene_subscribes;
            wire::SceneClear reset;
            reset.sub = s->sub;
            reset.view = "world";
            reset.seq = seq;
            reset.stamp_ns = mono_ns32();
            reset.reset = true;
            reset.state = true;
            send(reset);
            send(update(s->sub, "", frame, true, true, CALIPER_NET_PART_LINES));
            for (auto& kv : clouds) send(update(s->sub, kv.first, kv.second, false, true));
        } else if (auto* u = std::get_if<wire::Unsubscribe>(&in.m)) {
            subs.erase(u->sub);
        }
    }
};

struct World32 {
    std::vector<Client*> peers;
    bool until(const std::function<bool()>& done, int ms = 5000) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        while (std::chrono::steady_clock::now() < end) {
            for (Client* p : peers) p->poll();
            if (done()) return true;
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
        return done();
    }
    void spin(int ms) { until([] { return false; }, ms); }
};

std::unique_ptr<Client> scene_viewer(World32& w, const Runner& h, std::vector<std::string> caps) {
    auto v = std::make_unique<Client>();
    REQUIRE(v->connect(h.url()));
    w.peers.push_back(v.get());
    REQUIRE(w.until([&] { return v->open; }));
    wire::Hello hello;
    hello.role = CALIPER_NET_ROLE_VIEWER;
    hello.capabilities = std::move(caps);
    v->send(hello);
    REQUIRE(w.until([&] { return v->last<wire::Views>() && v->last<wire::Views>()->session; }));
    return v;
}

void subscribe(Client& v, uint32_t sub, const std::string& view, double rate = 0) {
    wire::Subscribe s;
    s.sub = sub;
    s.view = view;
    s.request_id = 100 + sub;
    if (rate > 0) s.max_rate = rate;
    v.send(s);
}

const wire::ViewReply* reply_of(const Client& v, uint32_t sub) {
    for (auto* r : v.all<wire::ViewReply>())
        if (r->request_id == 100 + sub) return r;
    return nullptr;
}

bool has_view(const Client& v, const std::string& name) {
    const wire::Views* views = v.last<wire::Views>();
    if (!views) return false;
    for (const auto& e : views->list)
        if (e.name == name) return true;
    return false;
}

std::vector<float> floats(const wire::Section& s) {
    std::vector<float> out(s.size / 4);
    std::memcpy(out.data(), s.data, s.size);
    return out;
}

}  // namespace

TEST_CASE("net/hub 3.2: scene messages reach the subscription's viewers; a late viewer gets the hub's state") {
    Runner h;
    World32 w;
    auto p = std::make_unique<SceneProducer>();
    REQUIRE(p->connect(h.url()));
    w.peers.push_back(p.get());
    REQUIRE(w.until([&] { return p->welcomed; }));
    CHECK(std::find(p->hub_caps.begin(), p->hub_caps.end(), CALIPER_NET_CAP_SCENES) != p->hub_caps.end());
    p->clouds["world/cloud"] = {0, 0, 0, 1, 0, 0.5f};

    auto a = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    REQUIRE(w.until([&] { return has_view(*a, "world"); }));
    const wire::Views* va = a->last<wire::Views>();
    for (const auto& e : va->list)
        if (e.name == "world") {
            wire::SceneView sv;
            std::string err;
            REQUIRE(wire::scene_view_info(va->views.at(0), &sv, &err));
            CHECK(sv.up == "+z");
        }
    subscribe(*a, 5, "world");
    REQUIRE(w.until([&] { return a->scene_log(5).size() == 3; }));
    CHECK(reply_of(*a, 5)->data_view == wire::scene_data_view());
    CHECK(a->scene_log(5) == std::vector<std::string>{"reset", ":lines", "world/cloud:points"});
    CHECK(a->scene_log(5, true).size() == 3);
    // A new batch reaches the viewer with its own sub and the producer's arrays.
    p->points("world/cloud", {2, 2, 2});
    REQUIRE(w.until([&] { return a->scene_log(5).size() == 4; }));
    const wire::SceneUpdate* u = a->last<wire::SceneUpdate>();
    CHECK(u->sub == 5);
    CHECK(!u->state);
    CHECK(floats(*u->array("positions")) == std::vector<float>{2, 2, 2});
    p->points("world/marker", {9, 9, 9});
    REQUIRE(w.until([&] { return a->scene_log(5).size() == 5; }));

    // A late viewer shares the producer subscription and gets the hub's own state.
    auto b = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*b, 9, "world");
    REQUIRE(w.until([&] { return b->scene_log(9).size() == 4; }));
    CHECK(b->scene_log(9) == std::vector<std::string>{"reset", ":lines", "world/cloud:points", "world/marker:points"});
    CHECK(b->scene_log(9, true).size() == 4);
    const auto ups = b->all<wire::SceneUpdate>();
    CHECK(ups.back()->sub == 9);
    CHECK(floats(*ups[1]->array("positions")) == std::vector<float>{2, 2, 2});   // the newest batch
    CHECK(ups[0]->is_static);
    CHECK(p->scene_subscribes == 1);

    // A clear reaches both viewers in order and leaves the hub's state.
    p->clear("world/marker");
    REQUIRE(w.until([&] {
        return a->scene_log(5).back() == "clear world/marker" && b->scene_log(9).back() == "clear world/marker";
    }));
    auto c = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*c, 1, "world");
    REQUIRE(w.until([&] { return c->scene_log(1).size() == 3; }));
    // The hub publishes its counters at the end of a loop round: wait for them, not for a time.
    REQUIRE(w.until([&] { return h.hub->stats().scenes_out >= 14; }));
    CHECK(c->scene_log(1) == std::vector<std::string>{"reset", ":lines", "world/cloud:points"});
    const caliper_net::HubStats st = h.hub->stats();
    CHECK(st.scenes_in == 6);
    CHECK(st.scenes_out == 14);
    CHECK(st.retained_scene_bytes > 0);
}

TEST_CASE("net/hub 3.2: a viewer without scenes sees no scene and cannot subscribe to one") {
    Runner h;
    World32 w;
    auto p = std::make_unique<SceneProducer>();
    REQUIRE(p->connect(h.url()));
    w.peers.push_back(p.get());
    REQUIRE(w.until([&] { return p->welcomed; }));
    auto v = scene_viewer(w, h, {});
    REQUIRE(w.until([&] { return has_view(*v, "loss"); }));
    CHECK(!has_view(*v, "world"));
    subscribe(*v, 3, "world");
    REQUIRE(w.until([&] { return reply_of(*v, 3) != nullptr; }));
    CHECK(reply_of(*v, 3)->error.find("code")->as_string() == CALIPER_NET_ERR_UNKNOWN_VIEW);
    w.spin(50);
    CHECK(p->scene_subscribes == 0);
    CHECK(v->all<wire::SceneUpdate>().empty());
}

// The hub sends each entity part of a subscription at most once per 1/max_rate and keeps
// one batch of it waiting, which a newer one replaces. The test asserts on what is sent and
// on the hub's counters, never on how many batches arrive per second, so it holds on a
// runner of any speed: the slow subscription's interval (1,000 s) is far longer than the
// test, so after its first batch of each part the 39 that follow can only wait as one, and
// the paced one (4 a second) receives each part in order, the newest last, with every batch
// it did not receive replaced by a newer one.
TEST_CASE("net/hub 3.2: a slow viewer's batches coalesce per entity part, the newest last") {
    Runner h;
    World32 w;
    auto p = std::make_unique<SceneProducer>();
    REQUIRE(p->connect(h.url()));
    w.peers.push_back(p.get());
    REQUIRE(w.until([&] { return p->welcomed; }));
    auto paced = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    auto slow = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*paced, 2, "world", 4.0);   // 4 batches a second per entity part
    REQUIRE(w.until([&] { return paced->scene_log(2).size() == 2; }));
    subscribe(*slow, 3, "world", 0.001);  // 1 batch per entity part every 1,000 s
    REQUIRE(w.until([&] { return slow->scene_log(3).size() == 2; }));
    // The value of each batch of "a" or "b", in arrival order.
    const auto got = [](const Client& v, const std::string& path) {
        std::vector<float> out;
        for (auto* u : v.all<wire::SceneUpdate>())
            if (u->path == path) out.push_back(floats(*u->array("positions"))[path == "a" ? 0 : 1]);
        return out;
    };
    // The first batch of each part goes to both viewers at once.
    p->points("a", {0, 0, 0});
    p->points("b", {0, 0, 0});
    REQUIRE(w.until([&] {
        for (const Client* v : {paced.get(), slow.get()})
            if (got(*v, "a").size() != 1 || got(*v, "b").size() != 1) return false;
        return true;
    }));
    for (int i = 1; i < 40; ++i) {
        p->points("a", {(float)i, 0, 0});
        p->points("b", {0, (float)i, 0});
    }
    REQUIRE(w.until([&] {
        const std::vector<float> a = got(*paced, "a"), b = got(*paced, "b");
        return a.back() == 39.0f && b.back() == 39.0f;
    }, 20000));
    size_t paced_n = 0;
    for (const std::string path : {"a", "b"}) {
        INFO(path);
        const std::vector<float> pv = got(*paced, path);
        paced_n += pv.size();
        CHECK(pv.front() == 0.0f);
        CHECK(std::adjacent_find(pv.begin(), pv.end(), std::greater_equal<float>()) == pv.end());   // newer each time
        CHECK(got(*slow, path) == std::vector<float>{0.0f});   // the rest wait as one
    }
    // Every batch is sent or replaced by a newer one: the paced viewer's that it did not
    // receive, and 38 of each part's 39 that wait for the slow one, which keeps the newest.
    CHECK(p->scene_subscribes == 1);                   // both viewers share one producer subscription
    REQUIRE(w.until([&] { return h.hub->stats().scenes_in == 2 + 80; }));   // its state, then the batches
    CHECK(h.hub->stats().scenes_superseded == (80 - paced_n) + 2 * 38);
}

// The hub keeps a watched scene's state within its budget of retained bytes: past it, it forgets
// the state (the viewers watching keep receiving every message), and a later viewer gets a fresh
// state from the producer, for which the hub subscribes again.
TEST_CASE("net/hub 3.2: a watched scene's state stays within the hub's budget; a late viewer gets a fresh state") {
    const size_t budget = size_t(64) << 10;
    Runner h(budget);
    World32 w;
    auto p = std::make_unique<SceneProducer>();
    REQUIRE(p->connect(h.url()));
    w.peers.push_back(p.get());
    REQUIRE(w.until([&] { return p->welcomed; }));
    auto a = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*a, 5, "world");
    REQUIRE(w.until([&] { return a->scene_log(5).size() == 2; }));
    // 40 entities of 1,024 points (12 KiB) each: 480 KiB, past the budget of 64 KiB.
    std::vector<float> cloud(3 * 1024, 0.5f);
    for (int i = 0; i < 40; ++i) p->points("step/" + std::to_string(i), cloud);
    REQUIRE(w.until([&] { return h.hub->stats().scenes_in == 2 + 40; }));
    REQUIRE(w.until([&] { return a->scene_log(5).size() == 2 + 40; }));   // the viewer missed nothing
    CHECK(h.hub->stats().retained_scene_bytes <= budget);
    // A late viewer: the hub subscribes again, and the producer's own state reaches it whole.
    auto b = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*b, 9, "world");
    REQUIRE(w.until([&] { return b->scene_log(9).size() == 2 + 40; }));
    CHECK(p->scene_subscribes == 2);
    const std::vector<std::string> got = b->scene_log(9, true);
    REQUIRE(got.size() == 2 + 40);
    CHECK(got[0] == "reset");
    CHECK(got[1] == ":lines");
    CHECK(got.back() == "step/9:points");   // the producer's state, in the byte order of the paths
    REQUIRE(w.until([&] { return h.hub->stats().scenes_in == 2 + 40 + 2 + 40; }));
    CHECK(h.hub->stats().retained_scene_bytes <= budget);
}

// A producer that sends more batches than a scene holds (CALIPER_NET_MAX_BATCHES) makes the hub
// forget the scene's state rather than keep every batch; a late viewer gets the producer's state.
TEST_CASE("net/hub 3.2: past CALIPER_NET_MAX_BATCHES batches the hub forgets a scene's state") {
    Runner h;
    World32 w;
    auto p = std::make_unique<SceneProducer>();
    REQUIRE(p->connect(h.url()));
    w.peers.push_back(p.get());
    REQUIRE(w.until([&] { return p->welcomed; }));
    auto a = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*a, 5, "world");
    REQUIRE(w.until([&] { return a->scene_log(5).size() == 2; }));
    const int n = (int)CALIPER_NET_MAX_BATCHES + 8;
    for (int i = 0; i < n; ++i) p->points("e/" + std::to_string(i), {(float)i, 0, 0});
    REQUIRE(w.until([&] { return h.hub->stats().scenes_in == 2 + (uint64_t)n; }, 20000));
    REQUIRE(w.until([&] { return a->scene_log(5).size() == 2 + (size_t)n; }, 20000));
    // The hub holds at most CALIPER_NET_MAX_BATCHES batches of the scene (each frame is under 512 bytes).
    CHECK(h.hub->stats().retained_scene_bytes <= (uint64_t)CALIPER_NET_MAX_BATCHES * 512);
    auto b = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*b, 9, "world");
    REQUIRE(w.until([&] { return b->scene_log(9).size() == 2 + (size_t)n; }, 20000));
    CHECK(p->scene_subscribes == 2);
    CHECK(b->scene_log(9, true).front() == "reset");
}

// A viewer that stops reading: its connection holds one batch of 24 MB that its socket cannot
// take, so every later scene message waits in the hub's queue for it. Returns the scene log of
// `sub` the viewer had before it stopped.
namespace {
size_t stall(World32& w, const Runner& h, SceneProducer& p, Client& slow, uint32_t sub) {
    w.peers.erase(std::find(w.peers.begin(), w.peers.end(), &slow));
    const uint64_t out = h.hub->stats().scenes_out;
    p.points("big", std::vector<float>(3 * 2000000, 0.25f));
    REQUIRE(w.until([&] { return h.hub->stats().scenes_out > out && h.hub->stats().queued_bytes > (8u << 20); }));
    return slow.scene_log(sub).size();
}
// Reads `slow` again until `done` holds for its scene log of `sub`.
bool resume(Client& slow, uint32_t sub, const std::function<bool(const std::vector<std::string>&)>& done) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (std::chrono::steady_clock::now() < end) {
        slow.poll();
        if (done(slow.scene_log(sub))) return true;
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    return false;
}
size_t clears_in(const std::vector<std::string>& log, size_t from) {
    size_t n = 0;
    for (size_t i = from; i < log.size(); ++i) n += log[i].rfind("clear ", 0) == 0;
    return n;
}
}  // namespace

// The hub's in-order queue of a viewer that stopped reading stays bounded: past 2 ×
// CALIPER_NET_MAX_BATCHES messages, the hub's own state (a reset and every batch it keeps, which
// hold the effect of every message so far) replaces what waits.
TEST_CASE("net/hub 3.2: a viewer that stopped reading while the producer clears gets the hub's state") {
    Runner h;
    World32 w;
    auto p = std::make_unique<SceneProducer>();
    REQUIRE(p->connect(h.url()));
    w.peers.push_back(p.get());
    REQUIRE(w.until([&] { return p->welcomed; }));
    auto slow = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*slow, 4, "world");
    REQUIRE(w.until([&] { return slow->scene_log(4).size() == 2; }));
    const size_t before = stall(w, h, *p, *slow, 4);
    const int n = 2 * (int)CALIPER_NET_MAX_BATCHES + 900;
    const uint64_t in = h.hub->stats().scenes_in;
    for (int i = 0; i < n; ++i) p->clear("c/" + std::to_string(i));
    REQUIRE(w.until([&] { return h.hub->stats().scenes_in == in + (uint64_t)n; }, 20000));
    const std::string last = "clear c/" + std::to_string(n - 1);
    REQUIRE(resume(*slow, 4, [&](const std::vector<std::string>& log) { return !log.empty() && log.back() == last; }));
    const std::vector<std::string> log = slow->scene_log(4);
    CHECK(clears_in(log, before) < 2 * CALIPER_NET_MAX_BATCHES);
    CHECK(std::find(log.begin() + (long)before, log.end(), "reset") != log.end());
}

// A reset opens a new state of the scene and drops what a viewer has queued before it.
TEST_CASE("net/hub 3.2: a reset drops what a viewer that stopped reading has queued before it") {
    Runner h;
    World32 w;
    auto p = std::make_unique<SceneProducer>();
    REQUIRE(p->connect(h.url()));
    w.peers.push_back(p.get());
    REQUIRE(w.until([&] { return p->welcomed; }));
    auto slow = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*slow, 4, "world");
    REQUIRE(w.until([&] { return slow->scene_log(4).size() == 2; }));
    const size_t before = stall(w, h, *p, *slow, 4);
    const uint64_t in = h.hub->stats().scenes_in;
    for (int i = 0; i < 100; ++i) p->clear("c/" + std::to_string(i));
    REQUIRE(w.until([&] { return h.hub->stats().scenes_in == in + 100; }));
    // A viewer at a higher rate makes the hub subscribe again, and the producer sends its state.
    auto fast = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*fast, 6, "world", 120.0);
    REQUIRE(w.until([&] { return p->scene_subscribes == 2 && fast->scene_log(6).size() >= 3; }));
    REQUIRE(resume(*slow, 4, [&](const std::vector<std::string>& log) {
        return log.size() >= before + 4 && log.back() == "big:points" && log[log.size() - 3] == "reset";
    }));
    const std::vector<std::string> log = slow->scene_log(4);
    CHECK(clears_in(log, before) == 0);
    CHECK(std::vector<std::string>(log.begin() + (long)before, log.end()) ==
          std::vector<std::string>{"big:points", "reset", ":lines", "big:points"});
}

namespace {
// Every scene message of `sub` in arrival order, the new ones included: "classes", "transforms
// static|stamped p1,p2" and "path:part" (with "#k" for a piece of a split update).
std::vector<std::string> scene_all(const Client& c, uint32_t sub) {
    std::vector<std::string> out;
    for (const auto& x : c.inbox) {
        if (auto* u = std::get_if<wire::SceneUpdate>(&x.m)) {
            if (u->sub != sub) continue;
            std::string s = u->path + ":" + u->part;
            if (!u->split.is_null()) s += "#" + std::to_string((int)u->split.find("piece")->as_double());
            out.push_back(s);
        } else if (auto* cl = std::get_if<wire::SceneClear>(&x.m)) {
            if (cl->sub == sub) out.push_back(cl->reset ? "reset" : "clear " + cl->path);
        } else if (auto* t = std::get_if<wire::SceneTransforms>(&x.m)) {
            if (t->sub != sub) continue;
            std::string s = std::string("transforms ") + (t->is_static ? "static " : "stamped ");
            for (size_t i = 0; i < t->paths.size(); ++i) s += (i ? "," : "") + t->paths[i];
            out.push_back(s);
        } else if (auto* k = std::get_if<wire::SceneClasses>(&x.m)) {
            if (k->sub == sub) out.push_back("classes");
        }
    }
    return out;
}

float translation_x(const wire::SceneTransforms& t, size_t k) {
    float x = 0;
    std::memcpy(&x, t.matrices.data + 64 * k + 48, 4);   // column-major: element 12
    return x;
}
}  // namespace

TEST_CASE("net/hub 3.2: class tables, entity transforms, cameras and split updates are kept, merged and forwarded") {
    Runner h;
    World32 w;
    auto p = std::make_unique<SceneProducer>();
    REQUIRE(p->connect(h.url()));
    w.peers.push_back(p.get());
    REQUIRE(w.until([&] { return p->welcomed; }));
    auto a = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*a, 5, "world");
    REQUIRE(w.until([&] { return scene_all(*a, 5).size() == 2; }));   // reset, the static frame
    const uint32_t up = p->scene_subs().at(0);

    std::vector<float> eye(16, 0.f);
    eye[0] = eye[5] = eye[10] = eye[15] = 1.f;
    auto transforms = [&](std::vector<std::string> paths, float x, bool is_static) {
        static std::vector<float> mats;
        mats.clear();
        for (size_t k = 0; k < paths.size(); ++k) {
            std::vector<float> m = eye;
            m[12] = x;
            mats.insert(mats.end(), m.begin(), m.end());
        }
        wire::SceneTransforms t;
        t.sub = up;
        t.view = "world";
        t.seq = ++p->seq;
        t.stamp_ns = mono_ns32();
        t.paths = std::move(paths);
        t.is_static = is_static;
        t.matrices = wire::Section::make("matrices", CALIPER_NET_DTYPE_F32, {(int64_t)t.paths.size(), 16}, mats.data(),
                                         mats.size() * 4);
        p->send(t);
    };
    wire::SceneClasses k;
    k.sub = up;
    k.view = "world";
    k.seq = ++p->seq;
    k.stamp_ns = mono_ns32();
    k.is_static = true;
    Json entry = Json::object();
    entry.set("id", 1);
    entry.set("label", "obstacle");
    Json color = Json::array();
    for (int c : {230, 80, 60, 255}) color.push(c);
    entry.set("color", color);
    k.classes.push(entry);
    p->send(k);
    transforms({"rig"}, 7.f, true);
    transforms({"a", "b"}, 1.f, false);
    transforms({"a"}, 2.f, false);
    wire::SceneUpdate cam;
    cam.sub = up;
    cam.view = "world";
    cam.seq = ++p->seq;
    cam.stamp_ns = mono_ns32();
    cam.path = "rig/cam";
    cam.part = CALIPER_NET_PART_CAMERA;
    for (const char* key : {"fx", "fy", "cx", "cy"}) cam.params.set(key, 2.0);
    cam.params.set("width", 4);
    cam.params.set("height", 4);
    cam.params.set("convention", "rdf");
    p->send(cam);
    // A split update of four points in two pieces.
    static const float big[12] = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3};
    auto piece = [&](int num, uint64_t update) {
        wire::SceneUpdate u;
        u.sub = up;
        u.view = "world";
        u.seq = 99;
        u.stamp_ns = 1;
        u.path = "big";
        u.part = CALIPER_NET_PART_POINTS;
        Json sp = Json::object(), first = Json::object();
        sp.set("update", update);
        sp.set("piece", num);
        sp.set("pieces", 2);
        first.set("positions", (uint64_t)(2 * num));
        sp.set("first", first);
        if (num == 0) {
            Json rows = Json::object();
            rows.set("positions", (uint64_t)4);
            sp.set("rows", rows);
        }
        u.split = sp;
        u.arrays.push_back(wire::Section::make("positions", CALIPER_NET_DTYPE_F32, {2, 3}, big + 6 * num, 24));
        p->send(u);
    };
    piece(0, 1);
    piece(1, 1);
    piece(1, 7);   // a piece of an update whose piece 0 never came: dropped
    REQUIRE(w.until([&] {
        const auto log = scene_all(*a, 5);
        return std::count(log.begin(), log.end(), "big:points#1") == 1 && log.size() >= 7;
    }));
    {
        const auto log = scene_all(*a, 5);
        CHECK(std::count(log.begin(), log.end(), "classes") == 1);
        CHECK(std::count(log.begin(), log.end(), "rig/cam:camera") == 1);
        // the pieces go together and in order
        const auto p0 = std::find(log.begin(), log.end(), "big:points#0");
        REQUIRE(p0 != log.end());
        CHECK(*(p0 + 1) == "big:points#1");
        // the transforms reached the viewer, merged where they waited: "a" at its newest
        float ax = 0;
        for (auto* t : a->all<wire::SceneTransforms>())
            for (size_t i = 0; i < t->paths.size(); ++i)
                if (t->paths[i] == "a") ax = translation_x(*t, i);
        CHECK(ax == 2.f);
    }
    REQUIRE(w.until([&] { return h.hub->stats().scene_pieces_dropped == 1; }));

    // A late viewer gets the hub's state in the draft's order.
    auto b = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*b, 9, "world");
    const std::vector<std::string> want = {"reset", "classes", "transforms static rig", "transforms stamped a,b",
                                           ":lines", "big:points#0", "big:points#1", "rig/cam:camera"};
    REQUIRE(w.until([&] { return scene_all(*b, 9).size() == want.size(); }));
    CHECK(scene_all(*b, 9) == want);
    for (auto* t : b->all<wire::SceneTransforms>()) {
        CHECK(t->state);
        if (t->paths.size() == 2) {
            CHECK(translation_x(*t, 0) == 2.f);   // "a", the newest
            CHECK(translation_x(*t, 1) == 1.f);
        }
    }

    // A clear of "a" removes its transform from what the hub keeps; the static one stays.
    p->clear("a");
    REQUIRE(w.until([&] { return scene_all(*b, 9).back() == "clear a"; }));
    auto c = scene_viewer(w, h, {CALIPER_NET_CAP_SCENES});
    subscribe(*c, 3, "world");
    REQUIRE(w.until([&] { return scene_all(*c, 3).size() == want.size(); }));
    CHECK(scene_all(*c, 3)[3] == "transforms stamped b");
    CHECK(p->scene_subscribes == 1);
}

// ============================================================================
// Timelines through the hub (3.2 draft, capability "timelines"): a producer that
// declares step, time and a timeline of its own and stamps every item; viewers
// with and without "timelines", and one that announces only what 3.1 knows.
// ============================================================================
namespace {

const std::vector<int64_t> kStampA = {7, 1763200000123456789LL, 2};
const std::vector<int64_t> kStampB = {8, 1763200000223456789LL, 2};

wire::Section i64s(const char* name, const std::vector<int64_t>& v, std::vector<int64_t> shape) {
    return wire::Section::make(name, CALIPER_NET_DTYPE_I64, std::move(shape), v.data(), v.size() * 8);
}

std::vector<int64_t> ints(const wire::Section& s) {
    std::vector<int64_t> out(s.size / 8);
    std::memcpy(out.data(), s.data, s.size);
    return out;
}

Json view_entry(int id, const char* name, int kind) {
    Json e = Json::object();
    e.set("id", id);
    e.set("name", name);
    e.set("kind", kind);
    e.set("sources", Json::array());
    if (kind == CALIPER_NET_KIND_SCENE) e.set("scene", Json::object());
    return e;
}

// A heatmap "h", points "p", a series "loss" and a scene "world", every item stamped on the
// timelines step, time and epoch; CONTROLS with a stamp. The points snapshot puts its stamp
// between data and aux, which the protocol allows, so that the hub's copy path is exercised.
class TimelineProducer : public Client {
public:
    bool welcomed = false;
    std::vector<std::string> hub_caps;
    std::map<std::string, uint32_t> sub_of;   // view -> the hub's sub
    uint64_t seq = 0;
    std::vector<float> grid = {0.f, 1.f, 2.f, 3.f};
    std::vector<float> pts = {0, 0, 0, 1, 1, 1}, aux = {0.25f, 0.75f};

    void snapshot(bool is_static) {
        wire::Snapshot m;
        m.sub = sub_of.at("h");
        m.view = "h";
        m.seq = ++seq;
        m.stamp_ns = mono_ns32();
        m.kind = CALIPER_NET_KIND_HEATMAP;
        m.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {2, 2}, grid.data(), 16);
        m.is_static = is_static;
        if (!is_static) m.stamp = i64s("stamp", kStampA, {3});
        send(m);
    }
    void points() {   // sections data, stamp, aux: the stamp in the middle
        Json meta = Json::object();
        meta.set("sub", sub_of.at("p"));
        meta.set("view", "p");
        meta.set("seq", ++seq);
        meta.set("stamp_ns", mono_ns32());
        meta.set("kind", (int)CALIPER_NET_KIND_POINTS);
        meta.set("data_view", Json::object());
        std::vector<uint8_t> b;
        REQUIRE(wire::encode_frame(CALIPER_NET_MSG_SNAPSHOT, meta,
                                   {wire::Section::make("data", CALIPER_NET_DTYPE_F32, {2, 3}, pts.data(), 24),
                                    i64s("stamp", kStampB, {3}),
                                    wire::Section::make("aux", CALIPER_NET_DTYPE_F32, {2}, aux.data(), 8)},
                                   &b));
        client_.send(b.data(), b.size());
    }
    void series_values() {
        const std::vector<float> v = {1.f, 2.f, 3.f};
        std::vector<int64_t> two = kStampA;
        two.insert(two.end(), kStampB.begin(), kStampB.end());
        wire::Series a;
        a.sub = sub_of.at("loss");
        a.view = "loss";
        a.start = 0;
        a.total = 2;
        a.stamp_ns = mono_ns32();
        a.values = wire::Section::make("values", CALIPER_NET_DTYPE_F32, {2}, v.data(), 8);
        a.stamps = i64s("stamps", two, {2, 3});
        send(a);
        wire::Series b;
        b.sub = a.sub;
        b.view = "loss";
        b.start = 2;
        b.total = 3;
        b.stamp_ns = mono_ns32();
        b.values = wire::Section::make("values", CALIPER_NET_DTYPE_F32, {1}, v.data() + 2, 4);
        b.stamp = i64s("stamp", kStampB, {3});
        send(b);
    }
    void controls() {
        wire::Controls c;
        c.run.set("state", CALIPER_NET_RUN_RUNNING);
        c.run.set("step", 7);
        c.stamp = i64s("stamp", kStampA, {3});
        send(c);
    }
    void scene_clear(const std::string& path) {
        wire::SceneClear c;
        c.sub = sub_of.at("world");
        c.view = "world";
        c.seq = ++seq;
        c.stamp_ns = mono_ns32();
        c.path = path;
        c.stamp = i64s("stamp", kStampB, {3});   // the only section
        send(c);
    }

protected:
    void on_open() override {
        wire::Hello h;
        h.role = CALIPER_NET_ROLE_PRODUCER;
        h.capabilities = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_EVENTS, CALIPER_NET_CAP_SCENES,
                          CALIPER_NET_CAP_TIMELINES};
        wire::Identity id;
        id.id = "clp-timelines";
        id.script = "timelines.py";
        id.pid = 9;
        id.start_unix_ms = 1763200000000ull;
        h.session = id.to_json();
        send(h);
    }
    void on(In& in) override {
        if (auto* w = std::get_if<wire::Welcome>(&in.m)) {
            welcomed = true;
            hub_caps = w->capabilities;
            wire::Views v;
            v.views.push(view_entry(1, "h", CALIPER_NET_KIND_HEATMAP));
            v.views.push(view_entry(2, "p", CALIPER_NET_KIND_POINTS));
            v.views.push(view_entry(3, "loss", CALIPER_NET_KIND_SERIES));
            v.views.push(view_entry(4, "world", CALIPER_NET_KIND_SCENE));
            v.views.push(view_entry(5, "log", CALIPER_NET_KIND_TEXT));
            v.views.push(view_entry(6, "bars", CALIPER_NET_KIND_BARS));
            Json tl = Json::array();
            for (auto [name, kind] : {std::pair<const char*, const char*>{"step", "sequence"},
                                      {"time", "time"}, {"epoch", "sequence"}}) {
                Json t = Json::object();
                t.set("name", name);
                t.set("kind", kind);
                if (std::string(kind) == "time") t.set("epoch", true);
                tl.push(t);
            }
            v.timelines = tl;
            send(v);
            controls();
        } else if (auto* s = std::get_if<wire::Subscribe>(&in.m)) {
            wire::ViewReply r;
            r.request_id = s->request_id;
            r.sub = s->sub;
            r.view = s->view;
            r.data_view = s->view == "world" ? wire::scene_data_view() : Json::object();
            if (s->view == "loss") {
                Json b = Json::object();
                b.set("max_backfill", 4096);
                r.data_view.set("budget", b);
            }
            sub_of[s->view] = s->sub;
            send(r);
            if (s->view == "h") snapshot(false);
            if (s->view == "p") points();
            if (s->view == "loss") series_values();
            if (s->view != "world") return;
            wire::SceneClear reset;
            reset.sub = s->sub;
            reset.view = "world";
            reset.seq = seq;
            reset.stamp_ns = mono_ns32();
            reset.reset = true;
            reset.state = true;
            send(reset);
            std::vector<float> pos = {0, 0, 0, 1, 0, 0};
            wire::SceneUpdate u;
            u.sub = s->sub;
            u.view = "world";
            u.seq = ++seq;
            u.stamp_ns = mono_ns32();
            u.path = "arm";
            u.part = CALIPER_NET_PART_POINTS;
            u.state = true;
            u.arrays.push_back(wire::Section::make("positions", CALIPER_NET_DTYPE_F32, {2, 3}, pos.data(), 24));
            u.stamp = i64s("stamp", kStampA, {3});
            send(u);
            std::vector<float> m(16, 0.f);
            m[0] = m[5] = m[10] = m[15] = 1.f;
            wire::SceneTransforms t;
            t.sub = s->sub;
            t.view = "world";
            t.seq = ++seq;
            t.stamp_ns = mono_ns32();
            t.paths = {"arm"};
            t.matrices = wire::Section::make("matrices", CALIPER_NET_DTYPE_F32, {1, 16}, m.data(), 64);
            t.state = true;
            t.stamp = i64s("stamp", kStampA, {3});
            send(t);
        }
    }
};

// The checks of a frame that a viewer without the 3.2 capabilities may receive: a type 3.1
// knows, no stamp section, none of the 3.2 keys, and no view of a 3.2 kind.
void expect_31(const In& in) {
    wire::Frame f;
    wire::FrameError fe;
    REQUIRE(wire::decode_frame(in.buf->data(), in.buf->size(), &f, &fe));
    CHECK(f.type < CALIPER_NET_MSG_SCENE_UPDATE);
    for (const auto& s : f.sections) {
        CHECK(s.name != "stamp");
        CHECK(s.name != "stamps");
    }
    for (const char* key : {"timelines", "static", "cursor", "empty", "recorded", "decimated", "state"})
        CHECK_MESSAGE(!f.meta.has(key), key);
    if (auto* v = std::get_if<wire::Views>(&in.m))
        for (const auto& e : v->list) CHECK(e.kind <= CALIPER_NET_KIND_HISTOGRAM);
}

}  // namespace

TEST_CASE("net/hub 3.2: stamps and timelines reach a viewer with timelines and nothing of them reaches another") {
    Runner h;
    World32 w;
    auto p = std::make_unique<TimelineProducer>();
    REQUIRE(p->connect(h.url()));
    w.peers.push_back(p.get());
    REQUIRE(w.until([&] { return p->welcomed; }));
    CHECK(std::find(p->hub_caps.begin(), p->hub_caps.end(), CALIPER_NET_CAP_TIMELINES) != p->hub_caps.end());

    const std::vector<std::string> v31 = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_SELECTION};
    auto a = scene_viewer(w, h, {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_SCENES, CALIPER_NET_CAP_TIMELINES});
    auto b = scene_viewer(w, h, {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_SCENES});
    auto c = scene_viewer(w, h, v31);
    REQUIRE(w.until([&] { return has_view(*a, "world") && has_view(*b, "world") && has_view(*c, "loss"); }));
    const wire::Welcome* wa = a->last<wire::Welcome>();
    REQUIRE(wa);
    CHECK(std::find(wa->capabilities.begin(), wa->capabilities.end(), CALIPER_NET_CAP_TIMELINES) !=
          wa->capabilities.end());

    // VIEWS: the timelines to a only; the text log and the bar chart to nobody; the scene not to c.
    const wire::Views* va = a->last<wire::Views>();
    REQUIRE(va->timelines.is_array());
    CHECK(va->timelines.size() == 3);
    CHECK(b->last<wire::Views>()->timelines.is_null());
    CHECK(c->last<wire::Views>()->timelines.is_null());
    CHECK(!has_view(*a, "log"));
    CHECK(!has_view(*a, "bars"));
    CHECK(!has_view(*c, "world"));

    // CONTROLS: the stamp to a only.
    REQUIRE(w.until([&] { return a->last<wire::Controls>() && b->last<wire::Controls>() && c->last<wire::Controls>(); }));
    REQUIRE(a->last<wire::Controls>()->stamp);
    CHECK(ints(*a->last<wire::Controls>()->stamp) == kStampA);
    CHECK(!b->last<wire::Controls>()->stamp);
    CHECK(!c->last<wire::Controls>()->stamp);

    // A subscription to the text log or the bar chart is unknown_view: neither is listed.
    subscribe(*a, 9, "log");
    REQUIRE(w.until([&] { return reply_of(*a, 9); }));
    REQUIRE(reply_of(*a, 9)->error.is_object());
    CHECK(reply_of(*a, 9)->error.find("code")->as_string() == CALIPER_NET_ERR_UNKNOWN_VIEW);

    // SNAPSHOT: the stamp to a, the same payload to b and c without it.
    for (Client* v : {a.get(), b.get(), c.get()}) {
        subscribe(*v, 1, "h");
        subscribe(*v, 2, "p");
        subscribe(*v, 3, "loss");
    }
    auto snaps = [](const Client& v, const char* view) {
        std::vector<const wire::Snapshot*> out;
        for (auto* s : v.all<wire::Snapshot>())
            if (s->view == view) out.push_back(s);
        return out;
    };
    REQUIRE(w.until([&] {
        for (Client* v : {a.get(), b.get(), c.get()})
            if (snaps(*v, "h").empty() || snaps(*v, "p").empty()) return false;
        return true;
    }));
    REQUIRE(snaps(*a, "h")[0]->stamp);
    CHECK(ints(*snaps(*a, "h")[0]->stamp) == kStampA);
    REQUIRE(snaps(*a, "p")[0]->stamp);
    CHECK(ints(*snaps(*a, "p")[0]->stamp) == kStampB);
    for (Client* v : {b.get(), c.get()}) {
        CHECK(!snaps(*v, "h")[0]->stamp);
        const wire::Snapshot* sp = snaps(*v, "p")[0];
        CHECK(!sp->stamp);
        CHECK(floats(sp->data) == p->pts);           // data and aux intact around the left-out stamp
        REQUIRE(sp->aux);
        CHECK(floats(*sp->aux) == p->aux);
    }
    p->snapshot(true);                                // a static snapshot: `static` to a only
    REQUIRE(w.until([&] { return snaps(*a, "h").size() == 2 && snaps(*b, "h").size() == 2; }));
    CHECK(snaps(*a, "h")[1]->is_static);
    CHECK(!snaps(*b, "h")[1]->is_static);

    // SERIES from the hub's history: each value's stamp to a, as `stamps` when they differ.
    auto values = [](const Client& v) {
        std::vector<float> out;
        std::vector<int64_t> st;
        for (auto* s : v.all<wire::Series>()) {
            const std::vector<float> f = floats(s->values);
            out.insert(out.end(), f.begin(), f.end());
            for (size_t i = 0; i < f.size(); ++i) {
                std::vector<int64_t> row = s->stamps ? ints(*s->stamps) : s->stamp ? ints(*s->stamp) : std::vector<int64_t>();
                if (s->stamps) row = std::vector<int64_t>(row.begin() + (ptrdiff_t)(3 * i), row.begin() + (ptrdiff_t)(3 * i + 3));
                st.insert(st.end(), row.begin(), row.end());
            }
        }
        return std::make_pair(out, st);
    };
    REQUIRE(w.until([&] { return values(*a).first.size() == 3 && values(*c).first.size() == 3; }));
    std::vector<int64_t> want = kStampA;
    for (int k = 0; k < 2; ++k) want.insert(want.end(), kStampB.begin(), kStampB.end());
    CHECK(values(*a).second == want);
    CHECK(values(*b).second.empty());
    CHECK(values(*c).second.empty());
    // A late viewer's backfill comes from the history with the stamps.
    auto d = scene_viewer(w, h, {CALIPER_NET_CAP_TIMELINES});
    subscribe(*d, 3, "loss");
    REQUIRE(w.until([&] { return values(*d).first.size() == 3; }));
    CHECK(values(*d).second == want);

    // Scene messages: stamps to a; b gets them without, a clear whose only section was its stamp too.
    subscribe(*a, 4, "world");
    subscribe(*b, 4, "world");
    auto updates = [](const Client& v) { return v.all<wire::SceneUpdate>(); };
    REQUIRE(w.until([&] { return !updates(*a).empty() && !updates(*b).empty() &&
                                 !a->all<wire::SceneTransforms>().empty() && !b->all<wire::SceneTransforms>().empty(); }));
    REQUIRE(updates(*a)[0]->stamp);
    CHECK(ints(*updates(*a)[0]->stamp) == kStampA);
    CHECK(!updates(*b)[0]->stamp);
    const wire::SceneTransforms* ta = a->all<wire::SceneTransforms>()[0];
    const wire::SceneTransforms* tb = b->all<wire::SceneTransforms>()[0];
    CHECK(((ta->stamp && ints(*ta->stamp) == kStampA) || (ta->stamps && ints(*ta->stamps) == kStampA)));
    CHECK((!tb->stamp && !tb->stamps));
    p->scene_clear("arm");
    auto clears = [](const Client& v) {
        std::vector<const wire::SceneClear*> out;
        for (auto* x : v.all<wire::SceneClear>())
            if (!x->reset) out.push_back(x);
        return out;
    };
    REQUIRE(w.until([&] { return !clears(*a).empty() && !clears(*b).empty(); }));
    REQUIRE(clears(*a)[0]->stamp);
    CHECK(ints(*clears(*a)[0]->stamp) == kStampB);
    CHECK(!clears(*b)[0]->stamp);
    CHECK(clears(*b)[0]->path == "arm");

    // Every frame the viewer that announced only 3.1's capabilities received is 3.1 as is.
    CHECK(c->inbox.size() >= 6);
    for (const In& in : c->inbox) expect_31(in);
}
