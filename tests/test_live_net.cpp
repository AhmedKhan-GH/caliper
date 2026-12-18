// caliper_live_tests, network part: the native viewer of wire protocol v3
// (src/host/live/live_net_source.h, caliper_core_live_attach_url) end to end in
// ONE process. A fake producer (the WebSocket server of net/ws.h and the
// encoder of net/wire.h, on its own thread, behaving as caliper.serve() does)
// streams a heatmap, an image, a points view, a series and a histogram; an
// OFFSCREEN embed core attaches by URL and the caliper_core_live_view_* probes
// and texture readbacks check what it drew: heatmap pixels against the CPU
// colormap reference, image bytes, points in their palette colours, series and
// histogram values. GPU cases skip without a device (gpu_skip.h).
#include <doctest/doctest.h>
#include "gpu_skip.h"

#include <caliper/embed.h>
#include <caliper/live.h>
#include <caliper/live_views.h>

#include "core_lifecycle.h"            // the app-like host of the Attachment case
#include "host_services.h"
#include "draw/draw_runtime_impl.h"   // the resource versions that a scene frame showed
#include "embed/embed_core.h"        // caliper_live_controls, the views' event sink
#include "embed/render_stats.h"      // copy counters (white-box)
#include "live/live_attach.h"
#include "live/live_controls.h"
#include "live/live_ui_driver.h"
#include "live/live_net_source.h"      // parse_stream_url
#include "live/live_programs.h"         // ProgramSync (GPU programs, protocol 3.2 draft)
#include "live/live_scene.h"           // the scene view (protocol 3.2 draft)
#include "live/live_views_scene.h"
#include "live/live_views_state.h"     // kPalette (the exact categorical colours)
#include "live/probe_history_series.h"
#include "live/scene_piece_form.h"     // the piece form of scene batches (protocol 3.2 draft)
#include "live/scene_queue.h"          // what a source keeps of a scene while the display is paused
#include "net/net_sender.h"
#include "net/sha1.h"
#include "net/wire.h"
#include "net/ws.h"
#include "tensor_bridge.h"             // map_f32_to_rgba8 / colormap_lut (CPU reference)

#include <imgui.h>
#include <imgui_internal.h>
#ifdef CALIPER_TEST_ALIVE_NETWORK
#include "alive/alive_host.h"
#else
#include <objc/message.h>
#include <objc/runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <fstream>
#include <future>
#include <map>
#include <tuple>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <variant>
#include <vector>
#include "test_wait.h"

#ifndef CALIPER_TEST_ALIVE_NETWORK
extern "C" id MTLCreateSystemDefaultDevice();
#endif

namespace wire = caliper_net::wire;
using caliper_net::Json;

namespace {

// ---- the fake producer -------------------------------------------------------------------
// One thread owns the server; the test hands it work through call(), which
// runs a function on that thread and returns its result.
class FakeProducer {
public:
    std::string token = "fake_token-0123456789abcdef";
    wire::Identity id{"clp-test-4242", "fake_train.py", 4242, 1763200000000ull};
    Json views = Json::array();
    Json timelines;                     // 3.2: VIEWS "timelines" when not null
    uint16_t minor = CALIPER_NET_PROTOCOL_MINOR;   // the minor of the frames it sends
    bool empty_hub = false;              // WELCOME and SESSIONS with no producer
    std::shared_ptr<std::promise<void>> hello_answered;
    bool auto_attach = true;            // as caliper.serve(): attach a viewer to its one session
    bool exited = false;                // the script ended: a viewer that connects again finds the session ended
    std::string close_on_hello;         // a refusal before WELCOME
    bool drop_on_hello = false;
    bool malformed_upgrade = false;
    bool answer_pings = true;
    std::shared_future<void> hold_welcome;

    // Producer-thread state (read through call()).
    caliper_net::ConnId conn = 0;
    int hellos = 0;
    std::vector<std::string> hello_caps;      // the capabilities of the last HELLO
    std::map<std::string, uint32_t> sub_of;   // view -> its open subscription
    std::map<std::string, int> subscribes;    // view -> SUBSCRIBEs received for it
    std::vector<uint32_t> unsubscribed;       // the subs of the UNSUBSCRIBEs received
    std::vector<float> series;                // the retained values of "loss"
    std::vector<std::string> errors;          // ERROR codes the viewer sent
    std::vector<uint16_t> closes;             // close codes of ended connections
    std::vector<std::string> byes;            // BYE reasons the viewer sent
    std::vector<uint32_t> pongs;              // nonces of the viewer's PONGs
    uint64_t seq = 0;

    // ---- 3.1 ------------------------------------------------------------------
    std::vector<std::string> welcome_caps;    // WELCOME's capabilities
    std::optional<bool> welcome_control;      // WELCOME's control
    // As a script that calls a checkpoint and registered "lr" and "save": its
    // views name item spaces ("samples": the rows of "heat" and the points of
    // "pts"; "step": the series "loss"), CONTROLS follows VIEWS, a CONTROL is
    // answered and applied at once, and a select event with a space becomes
    // that space's SELECTION, with details.
    bool script31 = false;
    bool defer_controls = false;
    std::string refuse_subscription;
    std::shared_ptr<std::promise<void>> control_received;
    std::string run_state = CALIPER_NET_RUN_RUNNING;
    double lr = 0.001;
    int saves = 0;
    std::vector<wire::Control> controls_in;   // every CONTROL received
    std::vector<wire::Event> events;          // every EVENT received
    std::vector<wire::ViewRequest> view_requests;   // every VIEW_REQUEST received

    FakeProducer() {
        std::string err;
        REQUIRE(server_->listen(0, &err));
        port_ = server_->port();
        add_view(1, "heat", CALIPER_NET_KIND_HEATMAP, {{"rows", 4}, {"cols", 8}});
        add_view(2, "img", CALIPER_NET_KIND_IMAGE, {{"h", 4}, {"w", 4}});
        add_view(3, "pts", CALIPER_NET_KIND_POINTS, {{"point", 6}});
        add_view(4, "loss", CALIPER_NET_KIND_SERIES, {});
        add_view(5, "hist", CALIPER_NET_KIND_HISTOGRAM, {{"x", 100}});
    }
    void start() { thread_ = std::thread([this] { loop(); }); }
    ~FakeProducer() {
        stop_ = true;
        if (!drop_on_hello) server_->wake();
        if (thread_.joinable()) thread_.join();
    }

    uint16_t port() const { return port_; }
    std::string url() const {
        return "ws://127.0.0.1:" + std::to_string(port()) + "/v3/stream?token=" + token;
    }

    template <typename F>
    auto call(F f) -> decltype(f(*this)) {
        using R = decltype(f(*this));
        auto task = std::make_shared<std::packaged_task<R()>>([this, f]() mutable { return f(*this); });
        std::future<R> fut = task->get_future();
        {
            std::lock_guard<std::mutex> g(mu_);
            tasks_.push_back([task] { (*task)(); });
        }
        server_->wake();
        return fut.get();
    }

    // Wait for a protocol event, independent of display and device speed.
    bool fence(int attempt) {
        auto done = std::make_shared<std::promise<bool>>();
        auto result = done->get_future();
        call([&](FakeProducer& f) {
            const uint32_t nonce = ++f.fence_nonce_;
            if (f.attempts_ == attempt && f.conn == f.attempt_conn_ && f.send(wire::Ping{nonce})) {
                f.fence_conn_ = f.conn;
                f.pong_received_ = done;
            } else {
                done->set_value(false);
            }
        });
        return result.get();
    }

    std::future<std::optional<uint32_t>> next_ping(int attempt) {
        auto done = std::make_shared<std::promise<std::optional<uint32_t>>>();
        auto result = done->get_future();
        call([&](FakeProducer& f) {
            f.ping_received_ = done;
            f.ping_attempt_ = attempt;
        });
        return result;
    }

    // ---- producer-thread actions (inside call()) ----------------------------------------
    void replace_views(Json next) {
        views = std::move(next);
        send_views();
    }

    bool send(const wire::Message& m) {
        std::vector<uint8_t> b;
        REQUIRE(wire::encode(m, &b, nullptr, minor));
        return conn && server_->send(conn, b.data(), b.size());
    }
    void send_raw(const std::vector<uint8_t>& b, bool binary = true) {
        if (conn) server_->send(conn, b.data(), b.size(), binary);
    }
    void close(uint16_t code) {
        if (conn) server_->close(conn, code, "test");
    }

    wire::Snapshot snap(const std::string& view, int64_t kind) {
        wire::Snapshot s;
        s.sub = sub_of.at(view);
        s.view = view;
        s.seq = ++seq;
        s.stamp_ns = stamp_now();
        s.kind = kind;
        return s;
    }

    void heatmap(const std::vector<float>& v, int H, int W, int cm, double vmin, double vmax, uint64_t flags,
                 std::vector<double> stats = {}) {
        wire::Snapshot s = snap("heat", CALIPER_NET_KIND_HEATMAP);
        // The payload axes: every row and column of the source, unpooled.
        s.axes = Json::array();
        for (auto [dim, n] : {std::pair<const char*, int>{"rows", H}, {"cols", W}}) {
            Json a = Json::object();
            a.set("dim", dim);
            a.set("start", 0);
            a.set("step", 1);
            a.set("count", n);
            a.set("size", n);
            s.axes.push(a);
        }
        s.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {H, W}, v.data(), v.size() * 4);
        s.colormap = cm;
        s.vmin = vmin;
        s.vmax = vmax;
        s.flags = flags;
        s.stats = std::move(stats);
        send(s);
    }

    // "world" (add_scene): a scene of the protocol 3.2 draft, 3-D with +z up.
    void add_scene() {
        Json v = Json::object();
        v.set("id", 7);
        v.set("name", "world");
        v.set("kind", CALIPER_NET_KIND_SCENE);
        v.set("sources", Json::array());
        Json sc = Json::object();
        sc.set("space", CALIPER_NET_SPACE_3D);
        sc.set("up", "+z");
        sc.set("units", "m");
        v.set("scene", sc);
        views.push(v);
    }
    wire::SceneUpdate scene_update(const std::string& path, const char* part, const std::vector<float>& pos,
                                   bool is_static) {
        wire::SceneUpdate u;
        u.sub = sub_of.at("world");
        u.view = "world";
        u.seq = ++seq;
        u.stamp_ns = stamp_now();
        u.path = path;
        u.part = part;
        u.is_static = is_static;
        if (std::string(part) == CALIPER_NET_PART_LINES) u.params.set("mode", CALIPER_NET_LINES_SEGMENTS);
        u.arrays.push_back(wire::Section::make("positions", CALIPER_NET_DTYPE_F32, {(int64_t)pos.size() / 3, 3},
                                               pos.data(), pos.size() * 4));
        return u;
    }

    // "attn" (add_attention): attention maps of 4 heads, 8 queries by 6 keys.
    void add_attention() {
        add_view(6, "attn", CALIPER_NET_KIND_HEATMAP, {{"head", 4}, {"query", 8}, {"key", 6}});
    }
    static Json attn_default() {
        Json dv = Json::object(), index = Json::object();
        dv.set("source", "src");
        index.set("head", 0);
        dv.set("index", index);
        dv.set("reduce", Json::object());
        return dv;
    }
    // One snapshot of "attn" for the data view `dv`: one head (8 x 6), or with
    // the heads tiled, a 2 x 2 mosaic of them (16 x 12).
    void attention(const Json& dv) {
        const bool mosaic = dv.find("tile") != nullptr;
        const int H = mosaic ? 16 : 8, W = mosaic ? 12 : 6;
        wire::Snapshot s = snap("attn", CALIPER_NET_KIND_HEATMAP);
        std::vector<float> v((size_t)W * H);
        for (int i = 0; i < W * H; ++i) v[(size_t)i] = (float)i / (float)(W * H - 1);
        s.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {H, W}, v.data(), v.size() * 4);
        s.data_view = dv;
        s.axes = Json::array();
        auto axis = [&](const char* dim, int n, int size) {
            Json a = Json::object();
            a.set("dim", dim);
            a.set("start", 0);
            a.set("step", 1);
            a.set("count", n);
            a.set("size", size);
            s.axes.push(a);
        };
        if (mosaic) {
            axis("head", 4, 4);
            Json tile = Json::object();
            tile.set("dim", "head");
            tile.set("rows", 2);
            tile.set("cols", 2);
            s.tile = tile;
        }
        axis("query", 8, 8);
        axis("key", 6, 6);
        s.flags = CALIPER_NET_SNAP_AUTO_VMIN | CALIPER_NET_SNAP_AUTO_VMAX;
        s.stats = {0.0, 1.0};
        send(s);
    }

    void append(const std::vector<float>& v) {
        const uint64_t start = series.size();
        series.insert(series.end(), v.begin(), v.end());
        send_series(start, v);
    }

    // Retained values reach a later subscriber as its backfill (on SUBSCRIBE).
    void send_series(uint64_t start, const std::vector<float>& v) {
        if (!sub_of.count("loss")) return;
        wire::Series s;
        s.sub = sub_of.at("loss");
        s.view = "loss";
        s.start = start;
        s.total = std::max<uint64_t>(series.size(), start + v.size());
        s.stamp_ns = stamp_now();
        s.values = wire::Section::make("values", CALIPER_NET_DTYPE_F32, {(int64_t)v.size()}, v.data(), v.size() * 4);
        send(s);
    }

private:
    static uint64_t stamp_now() {
#ifdef __APPLE__
        return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
        using namespace std::chrono;
        return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
#endif
    }

    void add_view(uint64_t vid, const char* name, int kind, std::vector<std::pair<const char*, int>> dims) {
        Json v = Json::object();
        v.set("id", vid);
        v.set("name", name);
        v.set("kind", kind);
        Json sources = Json::array();
        if (!dims.empty()) {
            Json src = Json::object();
            src.set("name", "src");
            src.set("dtype", "f32");
            Json d = Json::array();
            for (auto& x : dims) {
                Json e = Json::object();
                e.set("name", x.first);
                e.set("size", x.second);
                d.push(e);
            }
            src.set("dims", d);
            sources.push(src);
        }
        v.set("sources", sources);
        views.push(v);
    }

    void send_views() {
        wire::Views v;
        v.session = id.id;
        v.views = script31 ? views_with_items() : views;
        v.timelines = timelines;
        send(v);
        if (script31) send_controls();
    }

    Json views_with_items() const {
        Json with = Json::array();
        for (const Json& e : views.items()) {
            Json x = e;
            const std::string name = x.find("name")->as_string();
            if (name == "loss") x.set("items", "step");
            if (name == "heat" || name == "pts") {
                Json src = x.find("sources")->at(0);
                Json dims = Json::array();
                for (size_t i = 0; i < src.find("dims")->size(); ++i) {
                    Json d = src.find("dims")->at(i);
                    if (i == 0) d.set("items", "samples");   // heat: rows; pts: the point dim
                    dims.push(d);
                }
                src.set("dims", dims);
                Json srcs = Json::array();
                srcs.push(src);
                x.set("sources", srcs);
            }
            with.push(x);
        }
        return with;
    }

public:
    void send_controls() {
        wire::Controls c;
        c.run.set("state", run_state);
        c.run.set("step", 7);
        Json param = Json::object();
        param.set("name", "lr");
        param.set("type", CALIPER_NET_PARAM_NUMBER);
        param.set("value", lr);
        param.set("min", 1e-05);
        param.set("max", 0.1);
        param.set("log", true);
        c.params.push(param);
        Json action = Json::object();
        action.set("name", "save");
        action.set("running", false);
        action.set("queued", false);
        c.actions.push(action);
        send(c);
    }

private:
    void finish_ping(std::optional<uint32_t> nonce) {
        if (ping_received_) {
            ping_received_->set_value(nonce);
            ping_received_.reset();
        }
    }

    void finish_fence(bool replied) {
        if (pong_received_) {
            pong_received_->set_value(replied);
            pong_received_.reset();
        }
    }

    void on_control(const wire::Control& c) {
        controls_in.push_back(c);
        if (control_received) {
            control_received->set_value();
            control_received.reset();
        }
        if (defer_controls) return;
        wire::ControlReply r;
        r.request_id = c.request_id;
        r.op = c.op;
        r.name = c.name;
        r.status = CALIPER_NET_STATUS_OK;
        auto refuse = [&](const char* code, const char* msg) {
            r.status = CALIPER_NET_STATUS_ERROR;
            Json e = Json::object();
            e.set("code", code);
            e.set("message", msg);
            r.error = e;
            send(r);
        };
        if (c.op == CALIPER_NET_OP_PAUSE) {
            run_state = CALIPER_NET_RUN_PAUSED;
        } else if (c.op == CALIPER_NET_OP_RESUME) {
            run_state = CALIPER_NET_RUN_RUNNING;
        } else if (c.op == CALIPER_NET_OP_STEP) {
            run_state = CALIPER_NET_RUN_PAUSED;   // the step ran at once
        } else if (c.op == CALIPER_NET_OP_SET) {
            if (c.name != std::string("lr")) return refuse(CALIPER_NET_ERR_UNKNOWN_CONTROL, "no such parameter");
            if (!c.value.is_number()) return refuse(CALIPER_NET_ERR_BAD_VALUE, "lr is a number");
            lr = std::min(0.1, std::max(1e-05, c.value.as_double()));
            r.value = Json(lr);
        } else if (c.op == CALIPER_NET_OP_RUN) {
            if (c.name != std::string("save")) return refuse(CALIPER_NET_ERR_UNKNOWN_CONTROL, "no such action");
            r.status = CALIPER_NET_STATUS_QUEUED;
            send(r);
            ++saves;
            r.status = CALIPER_NET_STATUS_OK;
            r.message = "saved checkpoint " + std::to_string(saves);
        }
        send(r);
        send_controls();
    }

    void on_event(const wire::Event& e) {
        events.push_back(e);
        const Json* space = e.detail.find("space");
        if (!script31 || e.type != "select" || !space || !space->is_string()) return;
        wire::Selection sel;
        sel.space = space->as_string();
        sel.view = e.view;
        Json ids = Json::array(), rows = Json::array();
        if (const Json* items = e.detail.find("items"); items && items->is_array())
            for (const Json& x : items->items()) {
                sel.items.push(x);
                if (ids.size() < CALIPER_NET_MAX_DETAIL_ITEMS) {
                    ids.push(x);
                    Json row = Json::array();
                    row.push(x.as_double() * 0.5);
                    row.push(std::string("sample ") + std::to_string((int)x.as_double()));
                    rows.push(row);
                }
            }
        if (sel.items.size() > 0) {
            Json fields = Json::array();
            fields.push("score");
            fields.push("label");
            Json d = Json::object();
            d.set("fields", fields);
            d.set("items", ids);
            d.set("values", rows);
            sel.details = d;
        }
        send(sel);
    }

    void on_message(const caliper_net::Bytes& data) {
        wire::Message m;
        const wire::DecodeResult r = wire::decode(data.data(), data.size(), &m);
        if (!r.ok()) return;
        if (auto* hh = std::get_if<wire::Hello>(&m)) {
            ++hellos;
            hello_caps = hh->capabilities;
            if (hold_welcome.valid()) {
                hold_welcome.wait();
                return;
            }
            if (drop_on_hello) {
                server_.reset();   // Destroy the transport without a WebSocket close frame.
                conn = 0;
                return;
            }
            if (!close_on_hello.empty()) {
                server_->close(conn, caliper_net::kClosePolicy, close_on_hello);
                return;
            }
            wire::Welcome w;
            w.role = empty_hub ? CALIPER_NET_ROLE_HUB : CALIPER_NET_ROLE_PRODUCER;
            if (!empty_hub) w.session = id.to_json();
            w.capabilities = welcome_caps;
            w.control = welcome_control;
            send(w);
            wire::Sessions s;
            if (!empty_hub) {
                wire::SessionInfo si{id, exited ? CALIPER_NET_SESSION_ENDED : CALIPER_NET_SESSION_LIVE, views.size()};
                Json entry = si.to_json();
                if (!welcome_caps.empty()) {
                    Json caps = Json::array();
                    for (const auto& c : welcome_caps) caps.push(c);
                    entry.set("capabilities", caps);
                }
                s.sessions.push(entry);
            }
            send(s);
            if (!empty_hub && auto_attach && !exited) send_views();
            if (hello_answered) {
                hello_answered->set_value();
                hello_answered.reset();
            }
        } else if (auto* a = std::get_if<wire::Attach>(&m)) {
            if (a->session == id.id && !exited) {
                send_views();
            } else {
                wire::Error e;
                e.code = CALIPER_NET_ERR_UNKNOWN_SESSION;
                send(e);
            }
        } else if (auto* s = std::get_if<wire::Subscribe>(&m)) {
            sub_of[s->view] = s->sub;
            ++subscribes[s->view];
            wire::ViewReply rep;
            rep.request_id = s->request_id;
            rep.sub = s->sub;
            rep.view = s->view;
            rep.data_view = Json::object();
            if (s->view == "attn") rep.data_view = attn_default();
            if (s->view == refuse_subscription) {
                // This answer to a different request must not open the route.
                auto other = rep;
                ++other.request_id;
                send(other);
                rep.data_view = Json();
                rep.error = Json::object();
                rep.error.set("code", CALIPER_NET_ERR_BAD_REQUEST);
            }
            send(rep);
            if (s->view == "loss" && !series.empty()) send_series(0, series);   // the backfill
        } else if (auto* un = std::get_if<wire::Unsubscribe>(&m)) {
            unsubscribed.push_back(un->sub);   // sub_of keeps it: what is in flight still goes
        } else if (auto* p = std::get_if<wire::Ping>(&m)) {
            if (conn == attempt_conn_ && attempts_ == ping_attempt_) finish_ping(p->nonce);
            if (answer_pings) send(wire::Pong{p->nonce});
        } else if (auto* po = std::get_if<wire::Pong>(&m)) {
            pongs.push_back(po->nonce);
            if (conn == fence_conn_ && po->nonce == fence_nonce_) finish_fence(true);
        } else if (auto* vr = std::get_if<wire::ViewRequest>(&m)) {
            // Resolved as asked, the source named or the first.
            view_requests.push_back(*vr);
            wire::ViewReply rep;
            rep.request_id = vr->request_id;
            rep.sub = vr->sub;
            rep.view = vr->view;
            rep.data_view = vr->data_view;
            if (!rep.data_view.has("source")) rep.data_view.set("source", "src");
            send(rep);
        } else if (auto* c = std::get_if<wire::Control>(&m)) {
            on_control(*c);
        } else if (auto* ev = std::get_if<wire::Event>(&m)) {
            on_event(*ev);
        } else if (auto* e = std::get_if<wire::Error>(&m)) {
            errors.push_back(e->code);
        } else if (auto* b = std::get_if<wire::Bye>(&m)) {
            byes.push_back(b->reason);
        }
    }

    void loop() {
        while (!stop_) {
            for (auto& e : server_->poll(5)) {
                using T = caliper_net::Event::Type;
                if (e.type == T::Request) {
                    attempt_conn_ = e.conn;
                    ++attempts_;
                    const int st = wire::upgrade_status(e.request, token, port());
                    if (st) server_->reject(e.conn, st);
                    else if (malformed_upgrade) server_->accept(e.conn, {{"bad header", "test"}});
                    else server_->accept(e.conn);
                } else if (e.type == T::Open) {
                    conn = e.conn;
                    sub_of.clear();
                } else if (e.type == T::Message && e.conn == conn) {
                    on_message(e.data);
                    if (!server_) {
                        finish_ping(std::nullopt);
                        finish_fence(false);
                        return;
                    }
                } else if (e.type == T::Closed) {
                    closes.push_back(e.code);
                    if (e.conn == attempt_conn_ && attempts_ == ping_attempt_) finish_ping(std::nullopt);
                    if (e.conn == fence_conn_) finish_fence(false);
                    if (e.conn == conn) conn = 0;
                }
            }
            std::deque<std::function<void()>> todo;
            {
                std::lock_guard<std::mutex> g(mu_);
                todo.swap(tasks_);
            }
            for (auto& t : todo) t();
        }
        finish_ping(std::nullopt);
        finish_fence(false);
    }

    caliper_net::ConnId attempt_conn_ = 0, fence_conn_ = 0;
    int attempts_ = 0, ping_attempt_ = 0;
    uint32_t fence_nonce_ = 0;
    std::shared_ptr<std::promise<std::optional<uint32_t>>> ping_received_;
    std::shared_ptr<std::promise<bool>> pong_received_;
    std::unique_ptr<caliper_net::Server> server_ = std::make_unique<caliper_net::Server>();
    uint16_t port_ = 0;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::deque<std::function<void()>> tasks_;
};

// ---- the viewer side ------------------------------------------------------------------------

// The core's log lines (CaliperCoreDesc::log_fn), for a test that waits on one.
struct LogLines {
    std::mutex mu;
    std::vector<std::string> lines;
    static void fn(void* self, int, const char* m) {
        auto* l = static_cast<LogLines*>(self);
        std::lock_guard<std::mutex> g(l->mu);
        l->lines.push_back(m);
    }
    bool has(const std::string& s) {
        std::lock_guard<std::mutex> g(mu);
        for (const auto& x : lines)
            if (x.find(s) != std::string::npos) return true;
        return false;
    }
};

CaliperCore* net_core(int W, int H, std::string* why, LogLines* log = nullptr) {
    CaliperCoreDesc d{};
    d.struct_size = sizeof d;
    d.renderer = CALIPER_RENDERER_DEFAULT;
    if (log) {
        d.log_fn = &LogLines::fn;
        d.userdata = log;
    }
    CaliperCore* core = caliper_core_create(&d);
    REQUIRE(core != nullptr);
    CaliperCanvasDesc c{};
    c.struct_size = sizeof c;
    c.mode = CALIPER_CANVAS_OFFSCREEN;
    c.width = W;
    c.height = H;
    c.content_scale = 1.0f;
    if (caliper_test::force_no_gpu() || !caliper_core_attach_canvas(core, nullptr, &c)) {
        *why = caliper_core_last_error(core);
        caliper_core_shutdown(core);
        return nullptr;
    }
    return core;
}

// Shuts the core of a case down when the case ends, also when a failed REQUIRE ends it early. A process
// holds one core at a time (caliper_core_create), thus a core that a failed case left alive made every
// later case fail at its create.
struct CoreGuard {
    CaliperCore* core;
    explicit CoreGuard(CaliperCore* c) : core(c) {}
    CoreGuard(const CoreGuard&) = delete;
    CoreGuard& operator=(const CoreGuard&) = delete;
    ~CoreGuard() { close(); }
    void close() {
        if (core) caliper_core_shutdown(core);
        core = nullptr;
    }
};

CaliperLiveStatus status(CaliperCore* core) {
    CaliperLiveStatus st{};
    st.struct_size = sizeof st;
    caliper_core_live_status(core, &st, 0);
    return st;
}

#ifdef CALIPER_TEST_ALIVE_NETWORK
}  // namespace

TEST_CASE("live/net: an orderly hub restart waits for a new producer") {
    using NetAttachment = caliper_live::NetSource::AttachmentState;
    using Route = caliper_alive::ConnectionRouteState;
    std::string no_gpu;
    CoreGuard guard{net_core(64, 64, &no_gpu)};
    auto* core = guard.core;
    REQUIRE_MESSAGE(core, no_gpu);
    FakeProducer producer;
    caliper_alive::AliveHost host;
    caliper_alive::AliveHostFrameInput in;
    in.live_url = producer.url();
    auto sample = [&] {
        caliper_core_live_poll(core);
        const auto st = status(core);
        in.attached = st.attached != 0;
        in.live_pending = st.pending != 0;
        in.producer_alive = st.client_alive != 0;
        in.live_session = st.session ? st.session : "";
        in.read_network_attachment(core);
        host.sync(in);
    };

    auto first_hello = std::make_shared<std::promise<void>>();
    auto first_answer = first_hello->get_future();
    producer.hello_answered = first_hello;
    producer.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, in.live_url.c_str()) == 1, caliper_core_last_error(core));
    first_answer.get();
    REQUIRE(producer.fence(1));
    sample();
    REQUIRE(in.net_attachment == NetAttachment::attached);
    CHECK(host.connection().state == Route::live);

    producer.call([](FakeProducer& peer) { peer.send(wire::Bye{CALIPER_NET_BYE_SHUTDOWN, "hub shutdown"}); });
    REQUIRE(producer.fence(1));
    sample();
    CHECK(in.net_attachment == NetAttachment::ended);
    CHECK(host.heartbeat().run_state == "finished");
    CHECK(host.connection().state == Route::ended);

    auto announced = std::make_shared<std::promise<void>>();
    auto welcome = announced->get_future();
    producer.call([&](FakeProducer& peer) {
        peer.empty_hub = true;
        peer.hello_answered = announced;
        peer.close(CALIPER_NET_CLOSE_GOING_AWAY);
    });
    welcome.get();
    REQUIRE(producer.fence(2));
    sample();
    CHECK_FALSE(in.live_pending);
    CHECK_FALSE(in.producer_alive);
    CHECK(in.net_problem == "the server holds no live session yet");
    CHECK(in.net_attachment == NetAttachment::reconnecting);
    CHECK(host.heartbeat().run_state == "disconnected");
    CHECK(host.connection().state == Route::reconnecting);

    producer.call([](FakeProducer& peer) {
        peer.id.id = "clp-test-replacement";
        wire::Sessions sessions;
        sessions.sessions.push(wire::SessionInfo{peer.id, CALIPER_NET_SESSION_LIVE, peer.views.size()}.to_json());
        peer.send(sessions);
        peer.replace_views(peer.views);
    });
    REQUIRE(producer.fence(2));
    sample();
    CHECK(in.live_session == "clp-test-replacement");
    CHECK(in.net_attachment == NetAttachment::attached);
    CHECK(host.connection().state == Route::live);

    producer.call([](FakeProducer& peer) {
        wire::Sessions sessions;
        sessions.sessions.push(wire::SessionInfo{peer.id, CALIPER_NET_SESSION_ENDED, peer.views.size()}.to_json());
        peer.send(sessions);
    });
    REQUIRE(producer.fence(2));
    sample();
    CHECK(in.net_attachment == NetAttachment::ended);
    CHECK(host.heartbeat().run_state == "finished");
    CHECK(host.connection().state == Route::ended);
}
#else
CaliperLiveViewStatus view_status(CaliperCore* core, const std::string& name) {
    const CaliperLiveStatus st = status(core);
    for (int i = 0; i < st.views; ++i) {
        CaliperLiveViewStatus vs{};
        vs.struct_size = sizeof vs;
        if (caliper_core_live_view_status(core, i, &vs) && name == vs.name) return vs;
    }
    CaliperLiveViewStatus none{};
    none.name = "";
    none.error = "";
    return none;
}

CaliperLiveViewInfo view_info(CaliperCore* core, const char* name) {
    CaliperLiveViewInfo vi{};
    vi.struct_size = sizeof vi;
    caliper_core_live_view_info(core, name, &vi);
    return vi;
}

std::vector<float> values(CaliperCore* core, const char* name) {
    size_t n = 0;
    caliper_core_live_view_values(core, name, nullptr, 0, &n);
    std::vector<float> v(n);
    if (n) caliper_core_live_view_values(core, name, v.data(), v.size(), &n);
    return v;
}

std::vector<uint8_t> readback(CaliperCore* core, const char* name, int W, int H) {
    std::vector<uint8_t> px((size_t)W * H * 4, 0);
    if (!caliper_core_live_view_readback(core, name, px.data(), px.size())) px.clear();
    return px;
}

std::vector<uint8_t> map_ref(const std::vector<float>& v, int W, int H, int32_t cm, float lo, float hi) {
    std::vector<uint8_t> out((size_t)W * H * 4);
    caliper_host::map_f32_to_rgba8(v.data(), W, H, caliper_host::colormap_lut(cm), lo, hi, out.data());
    return out;
}

// Waits until `done` holds without polling the core, so nothing is drawn meanwhile.
bool wait_until(const std::function<bool()>& done, int ms = 10000) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(caliper_test::scaled_wait(ms));
    while (std::chrono::steady_clock::now() < end) {
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return done();
}

// The producer pings the viewer and waits for the PONG, which the viewer's
// network thread sends only after it has handled every message the producer
// sent before the PING: then those snapshots sit in its slots and any ERROR
// it sent back has reached the producer.
bool viewer_caught_up(FakeProducer& p) {
    static uint32_t nonce = 7000;
    const uint32_t n = ++nonce;
    p.call([n](FakeProducer& f) {
        f.send(wire::Ping{n});
        return 0;
    });
    return wait_until([&] {
        return p.call([n](FakeProducer& f) { return std::count(f.pongs.begin(), f.pongs.end(), n) > 0; });
    });
}

// The receiver calls only this allocation method on the device for heatmaps.
class FailSecondMetalAllocation {
public:
    FailSecondMetalAllocation() {
        if (caliper_test::force_no_gpu()) return;
        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) return;
        type_ = objc_allocateClassPair(objc_lookUpClass("NSObject"), "CaliperFailSecondMetalAllocation", 0);
        if (!type_ || !class_addMethod(type_, sel_registerName("newBufferWithLength:options:"),
                                       reinterpret_cast<IMP>(allocate), "@@:QQ")) return;
        objc_registerClassPair(type_);
        proxy_ = class_createInstance(type_, sizeof(State));
        if (proxy_) new (object_getIndexedIvars(proxy_)) State{device_};
    }

    ~FailSecondMetalAllocation() {
        release(proxy_);
        if (type_) objc_disposeClassPair(type_);
        release(device_);
    }

    bool has_gpu() const { return device_ != nil; }
    void* get() const { return proxy_; }

private:
    struct State {
        id device;
        unsigned allocations = 0;
    };

    static id allocate(id self, SEL method, unsigned long length, unsigned long options) {
        auto& state = *static_cast<State*>(object_getIndexedIvars(self));
        if (++state.allocations == 2) return nil;
        using Allocate = id (*)(id, SEL, unsigned long, unsigned long);
        return reinterpret_cast<Allocate>(objc_msgSend)(state.device, method, length, options);
    }

    static void release(id object) {
        using Release = void (*)(id, SEL);
        if (object) reinterpret_cast<Release>(objc_msgSend)(object, sel_registerName("release"));
    }

    Class type_ = Nil;
    id device_ = nil;
    id proxy_ = nil;
};

// Polls and draws until `done` holds (the producer runs on its own thread).
bool poll_until(CaliperCore* core, const std::function<bool()>& done, int ms = 5000) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(caliper_test::scaled_wait(ms));
    while (std::chrono::steady_clock::now() < end) {
        caliper_core_live_poll(core);
        caliper_core_frame(core);
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}

std::vector<float> ramp(int W, int H, float scale) {
    std::vector<float> v((size_t)W * H);
    for (int i = 0; i < W * H; ++i) v[(size_t)i] = scale * (float)i / (float)(W * H - 1);
    return v;
}

bool same_values(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::isnan(want[i]) ? !std::isnan(got[i]) : got[i] != want[i]) return false;
    }
    return true;
}

}  // namespace

TEST_CASE("live/net: stream links are checked and normalised") {
    caliper_live::StreamUrl u;
    std::string err;
    const std::string tok = "abcdefghijklmnopqrstuv";
    REQUIRE(caliper_live::parse_stream_url("ws://127.0.0.1:8765/v3/stream?token=" + tok, &u, &err));
    CHECK(u.port == 8765);
    CHECK(u.token == tok);
    CHECK(u.session.empty());
    CHECK(u.ws_url == "ws://127.0.0.1:8765/v3/stream?token=" + tok);
    CHECK(u.display == "ws://127.0.0.1:8765/v3/stream");
    REQUIRE(caliper_live::parse_stream_url(" http://localhost:9/?token=" + tok + "&session=clp-1-a \n", &u, &err));
    CHECK(u.host == "localhost");
    CHECK(u.session == "clp-1-a");
    CHECK(u.ws_url == "ws://localhost:9/v3/stream?token=" + tok);
    CHECK_FALSE(caliper_live::parse_stream_url("ws://10.0.0.2:9/v3/stream?token=" + tok, &u, &err));
    CHECK(err.find("loopback") != std::string::npos);
    CHECK_FALSE(caliper_live::parse_stream_url("ws://127.0.0.1:9/v3/stream?token=short", &u, &err));
    CHECK_FALSE(caliper_live::parse_stream_url("ws://127.0.0.1:9/v3/stream", &u, &err));
    CHECK_FALSE(caliper_live::parse_stream_url("ws://127.0.0.1:9/other?token=" + tok, &u, &err));
    CHECK_FALSE(caliper_live::parse_stream_url("wss://127.0.0.1:9/v3/stream?token=" + tok, &u, &err));
    CHECK_FALSE(caliper_live::parse_stream_url("ws://127.0.0.1:9/v3/stream?token=" + tok + "&session=a/b", &u, &err));
    // No error repeats the token, whatever is wrong with the link.
    for (const std::string bad : {"ftp://127.0.0.1:9/v3/stream?token=", "ws:///v3/stream?token=",
                                  "ws://127.0.0.1:99999/v3/stream?token=", "http://127.0.0.1:0/?token=",
                                  "ws://[::1]:9/v3/stream?token=", "ws://10.0.0.2:9/v3/stream?token=",
                                  "ws://127.0.0.1:9/other?token=", "wss://127.0.0.1:9/v3/stream?token="}) {
        CAPTURE(bad);
        err.clear();
        CHECK_FALSE(caliper_live::parse_stream_url(bad + tok, &u, &err));
        CHECK_FALSE(err.empty());
        CHECK(err.find(tok) == std::string::npos);
    }
}

TEST_CASE("live/net: a scene view (protocol 3.2 draft) takes the scene's messages in order through the app's "
          "source, applies every part, transforms and class tables, refuses an encoded image, and draws") {
    std::string no_gpu;
    CaliperCore* core = net_core(320, 240, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.add_scene();
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.count("world"); }) == 1; }));
    const std::vector<std::string> caps = p.call([](FakeProducer& f) { return f.hello_caps; });
    CHECK(std::find(caps.begin(), caps.end(), CALIPER_NET_CAP_SCENES) != caps.end());

    // The state of a subscription, then two updates of one part (the newer wins wherever they
    // are taken), arrows, an entity transform, a class table, and an encoded image, the one form
    // this viewer does not draw yet.
    const std::vector<float> frame = {-1, -1, -1, 1, 1, 1}, a = {0, 0, 0, 1, 0, 0}, b = {0, 0, 0, 0, 1, 0, 0, 0, 1};
    static const uint8_t jpeg[4] = {0xff, 0xd8, 0xff, 0xd9};
    p.call([&](FakeProducer& f) {
        wire::SceneClear reset;
        reset.sub = f.sub_of.at("world");
        reset.view = "world";
        reset.seq = ++f.seq;
        reset.path = "";
        reset.reset = true;
        reset.state = true;
        f.send(reset);
        wire::SceneUpdate fr = f.scene_update("", CALIPER_NET_PART_LINES, frame, true);
        fr.state = true;
        f.send(fr);
        f.send(f.scene_update("cloud", CALIPER_NET_PART_POINTS, a, false));
        f.send(f.scene_update("cloud", CALIPER_NET_PART_POINTS, b, false));
        wire::SceneUpdate arrows = f.scene_update("arrows", CALIPER_NET_PART_POINTS, a, false);
        arrows.part = CALIPER_NET_PART_ARROWS;
        arrows.arrays.at(0).name = "origins";
        wire::Section vec = arrows.arrays.at(0);
        vec.name = "vectors";
        arrows.arrays.push_back(vec);
        f.send(arrows);
        static const float shift[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1};
        wire::SceneTransforms tr;
        tr.sub = f.sub_of.at("world");
        tr.view = "world";
        tr.seq = ++f.seq;
        tr.paths = {"cloud"};
        tr.matrices = wire::Section::make("matrices", CALIPER_NET_DTYPE_F32, {1, 16}, shift, sizeof shift);
        f.send(tr);
        // A points update in two pieces of a split update, which the source puts together.
        static const float four[12] = {0, 0, 0, 1, 1, 1, 2, 0, 0, 0, 2, 0};
        wire::SceneUpdate p0 = f.scene_update("split", CALIPER_NET_PART_POINTS, {}, false);
        wire::SceneUpdate p1 = p0;
        Json first0 = Json::object(), first1 = Json::object(), rows = Json::object();
        first0.set("positions", (uint64_t)0);
        first1.set("positions", (uint64_t)2);
        rows.set("positions", (uint64_t)4);
        Json sp0 = Json::object(), sp1 = Json::object();
        sp0.set("update", (uint64_t)1);
        sp0.set("piece", (uint64_t)0);
        sp0.set("pieces", (uint64_t)2);
        sp0.set("first", first0);
        sp0.set("rows", rows);
        sp1.set("update", (uint64_t)1);
        sp1.set("piece", (uint64_t)1);
        sp1.set("pieces", (uint64_t)2);
        sp1.set("first", first1);
        p0.split = sp0;
        p1.split = sp1;
        p0.arrays = {wire::Section::make("positions", CALIPER_NET_DTYPE_F32, {2, 3}, four, 24)};
        p1.arrays = {wire::Section::make("positions", CALIPER_NET_DTYPE_F32, {2, 3}, four + 6, 24)};
        f.send(p0);
        f.send(p1);
        wire::SceneClasses cl;
        cl.sub = f.sub_of.at("world");
        cl.view = "world";
        cl.seq = ++f.seq;
        Json entry = Json::object();
        entry.set("id", Json(3));
        entry.set("label", Json("rock"));
        Json col = Json::array();
        for (int c : {10, 20, 30, 255}) col.push(Json(c));
        entry.set("color", col);
        cl.classes.push(entry);
        f.send(cl);
        wire::SceneUpdate enc = f.scene_update("photo", CALIPER_NET_PART_POINTS, a, false);
        enc.part = CALIPER_NET_PART_IMAGE;
        enc.params = Json::object();
        enc.params.set("form", Json(CALIPER_NET_FORM_ENCODED));
        enc.params.set("format", Json(CALIPER_NET_FORMAT_JPEG));
        enc.arrays = {wire::Section::make("pixels", CALIPER_NET_DTYPE_U8, {4}, jpeg, sizeof jpeg)};
        f.send(enc);
        return 0;
    });
    caliper_live_views::SceneView* sv = nullptr;
    REQUIRE(poll_until(core, [&] {
        sv = caliper_live_views::scene_view(core, "world");
        return sv && sv->counts().batches == 4 && !sv->tree().classes().empty() && !sv->notes().empty() &&
               sv->has_target();
    }));
    CHECK(sv->tree().up() == caliper_scene::Axis::PosZ);
    const caliper_scene::EntityId cl = sv->tree().find("cloud");
    const caliper_scene::Batch* cloud = sv->tree().batch(cl, caliper_scene::Primitive::Points);
    REQUIRE(cloud != nullptr);
    CHECK(cloud->count() == 3);   // the newer update
    CHECK(sv->tree().batch_static(sv->tree().root(), caliper_scene::Primitive::Lines));
    REQUIRE(sv->tree().batch(sv->tree().find("arrows"), caliper_scene::Primitive::Arrows));
    REQUIRE(sv->tree().transform(cl));
    CHECK(sv->tree().transform(cl)->at(0, 3) == 2.0);
    CHECK(sv->tree().class_label(3) == "rock");
    const caliper_scene::EntityId photo = sv->tree().find("photo");
    CHECK((!photo || sv->tree().batch(photo, caliper_scene::Primitive::Image) == nullptr));
    const auto noted = [&](const char* what) {
        for (const std::string& n : sv->notes())
            if (n.find(what) != std::string::npos) return true;
        return false;
    };
    CHECK_MESSAGE(noted("encoded images (JPEG or PNG) are not drawn yet"), sv->notes().front());
    REQUIRE(poll_until(core, [&] {
        const caliper_scene::EntityId e = sv->tree().find("split");
        const caliper_scene::Batch* b = e ? sv->tree().batch(e, caliper_scene::Primitive::Points) : nullptr;
        return b && b->count() == 4;
    }));
    REQUIRE(poll_until(core, [&] {
        const auto errs = p.call([](FakeProducer& f) { return f.errors; });
        return std::find(errs.begin(), errs.end(), CALIPER_NET_ERR_UNSUPPORTED) != errs.end();
    }));
    // The view in the registry: kind 6, its items (three points, one segment, two arrows and the
    // split update's four points), its target and a readback of it.
    CaliperLiveViewInfo vi = view_info(core, "world");
    CHECK(vi.kind == CALIPER_NET_KIND_SCENE);
    CHECK(vi.count == 3 + 1 + 2 + 4);
    CHECK(std::string(vi.path) == "copied-from-host");
    REQUIRE(vi.width > 0);
    std::vector<uint8_t> px((size_t)vi.width * vi.height * 4);
    CHECK(caliper_core_live_view_readback(core, "world", px.data(), px.size()) == 1);
    // Scene copy counters cover decoded arrays. The earlier cloud update can reach the viewer
    // before its replacement. The class table has no separate texture in the piece draw route.
    caliper_stats::ViewCopies vc{};
    CHECK(caliper_stats::view_copies(core, "world", &vc));
    const uint64_t array_bytes = (frame.size() + b.size() + 2 * a.size() + 12) * sizeof(float);
    CHECK(vc.total.bytes >= array_bytes);
    CHECK(vc.total.bytes <= array_bytes + a.size() * sizeof(float));
    CHECK(vc.total.bytes == sv->counts().bytes_total);
    CHECK(sv->counts().arrays_live == 5);

    // The four pieces must show their current resource versions: one line (32 + 8 + 12 bytes),
    // seven points (32 bytes each), and two arrows (32 bytes each, plus 12 bytes of info).
    uint64_t resource_bytes = 0;
    size_t resource_count = 0;
    CHECK(poll_until(core, [&] {
        resource_bytes = 0;
        resource_count = 0;
        const auto runtimes = sv->shape_runtimes();
        bool shown = runtimes.size() == 4;
        for (const auto* runtime : runtimes) {
            shown = shown && runtime->status().frames > 0;
            for (const auto& slot : runtime->internals().slots) {
                shown = shown && !slot.texture && slot.has_version && slot.shown &&
                        slot.drawn_serial == slot.serial && slot.shown->count == slot.count;
                resource_bytes += uint64_t(slot.count) * slot.layout.stride;
                ++resource_count;
            }
        }
        return shown;
    }));
    CHECK(resource_count == 7);
    CHECK(resource_bytes == (32 + 8 + 12) + 7 * 32 + (2 * 32 + 12));
    caliper_core_live_detach(core);
    guard.close();
}

// A view's status says "" when its last update succeeded (CaliperLiveViewStatus.error): a scene
// update the view refuses shows its reason, and the next one it applies clears it.
TEST_CASE("live/net: a scene view's error clears once an update applies again") {
    std::string no_gpu;
    CaliperCore* core = net_core(320, 240, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.add_scene();
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.count("world"); }) == 1; }));
    p.call([&](FakeProducer& f) {
        wire::SceneClear reset;
        reset.sub = f.sub_of.at("world");
        reset.view = "world";
        reset.seq = ++f.seq;
        reset.reset = true;
        reset.state = true;
        f.send(reset);
        // 2-D positions in a 3-D scene: the view refuses the batch.
        wire::SceneUpdate flat = f.scene_update("flat", CALIPER_NET_PART_POINTS, {}, false);
        const std::vector<float> xy = {0, 0, 1, 1};
        flat.arrays.clear();
        flat.arrays.push_back(wire::Section::make("positions", CALIPER_NET_DTYPE_F32, {2, 2}, xy.data(), xy.size() * 4));
        f.send(flat);
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return std::string(view_status(core, "world").error).find("flat") != std::string::npos; }));
    const uint64_t updates = view_status(core, "world").updates;
    p.call([&](FakeProducer& f) {
        f.send(f.scene_update("cloud", CALIPER_NET_PART_POINTS, {0, 0, 0, 1, 1, 1}, false));
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return view_status(core, "world").updates > updates; }));
    CHECK(std::string(view_status(core, "world").error).empty());
    caliper_core_live_detach(core);
    guard.close();
}

// A scene view the core refuses for good (its name is taken by an embed v1.2 view) stops its
// subscription: the source unsubscribes and drops what still arrives, rather than queueing it
// until the queue's bound and subscribing again, over and over.
TEST_CASE("live/net: a scene view refused for good unsubscribes instead of queueing its messages") {
    std::string no_gpu;
    CaliperCore* core = net_core(320, 240, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    // An embed v1.2 view named "world", from the host's CPU memory.
    std::vector<float> px(4 * 4, 0.5f);
    CaliperTensor t{};
    t.struct_size = sizeof t;
    t.data = px.data();
    t.dtype = CALIPER_DT_F32;
    t.ndim = 2;
    t.shape[0] = t.shape[1] = 4;
    t.strides[0] = 4;
    t.strides[1] = 1;
    t.device = CALIPER_DEV_CPU;
    CaliperViewDesc vd{};
    vd.struct_size = sizeof vd;
    vd.name = "world";
    vd.tensor = &t;
    vd.vmax = 1.0f;
    REQUIRE_MESSAGE(caliper_core_view_tensor(core, &vd) == 1, caliper_core_last_error(core));
    FakeProducer p;
    p.add_scene();
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    REQUIRE(poll_until(core, [&] {
        return p.call([](FakeProducer& f) { return f.sub_of.count("world") + f.sub_of.count("loss"); }) == 2;
    }));
    REQUIRE(poll_until(core, [&] { return std::string(view_status(core, "world").error).find("taken") != std::string::npos; }));
    const uint32_t sub = p.call([](FakeProducer& f) { return f.sub_of.at("world"); });
    // What still arrives for it is dropped, past the queue's bound too, and asks for nothing.
    p.call([&](FakeProducer& f) {
        for (size_t i = 0; i < caliper_live::kSceneQueueMax + 10; ++i) {
            wire::SceneClear c;
            c.sub = sub;
            c.view = "world";
            c.seq = ++f.seq;
            c.path = "c/" + std::to_string(i);
            f.send(c);
        }
        f.append({1.0f});   // after them on the connection: once it arrives, so have they
        return 0;
    });
    // The one value is the only one that the producer appended.
    REQUIRE(poll_until(core, [&] { return view_status(core, "loss").series_total == 1; }));
    CHECK(p.call([](FakeProducer& f) { return f.subscribes["world"]; }) == 1);
    REQUIRE(poll_until(core, [&] {
        const auto un = p.call([](FakeProducer& f) { return f.unsubscribed; });
        return std::find(un.begin(), un.end(), sub) != un.end();
    }));
    caliper_core_live_detach(core);
    guard.close();
}

// ---- the scene queue (live/scene_queue.h) --------------------------------------------------------
namespace {
using SceneQ = caliper_live::SceneQueue;
bool qpush(SceneQ& q, caliper_live::SceneItem it) { return caliper_live::scene_queue_push(q, std::move(it)); }
const SceneQ::Items& qitems(const SceneQ& q) { return q.items(); }
bool qwaits(const SceneQ& q) { return q.resync; }

caliper_live::SceneItem sq_update(const std::string& path, const char* part, bool is_static = false) {
    wire::SceneUpdate u;
    u.sub = 1;
    u.view = "world";
    u.path = path;
    u.part = part;
    u.is_static = is_static;
    return caliper_live::SceneItem{nullptr, std::move(u)};
}
caliper_live::SceneItem sq_clear(const std::string& path, bool recursive = false, bool is_static = false,
                                 std::optional<std::vector<std::string>> parts = std::nullopt, bool reset = false) {
    wire::SceneClear c;
    c.sub = 1;
    c.view = "world";
    c.path = path;
    c.recursive = recursive;
    c.is_static = is_static;
    c.parts = std::move(parts);
    c.reset = reset;
    return caliper_live::SceneItem{nullptr, std::move(c)};
}
caliper_live::SceneItem sq_reset() { return sq_clear("", false, false, std::nullopt, true); }
// The queue as text: "reset", "clear <path>", "<path>:<part>", with " static" for a static item.
std::vector<std::string> sq_log(SceneQ& q) {
    std::vector<std::string> out;
    for (const auto& it : qitems(q)) {
        if (const auto* u = std::get_if<wire::SceneUpdate>(&it.msg))
            out.push_back(u->path + ":" + u->part + (u->is_static ? " static" : ""));
        else if (const auto* c = std::get_if<wire::SceneClear>(&it.msg))
            out.push_back(c->reset ? "reset" : "clear " + (c->path.empty() ? std::string("<root>") : c->path));
        else if (const auto* t = std::get_if<wire::SceneTransforms>(&it.msg)) {
            std::string paths;
            for (const std::string& p : t->paths) paths += (paths.empty() ? "" : ",") + p;
            out.push_back("transforms " + paths + (t->is_static ? " static" : ""));
        } else if (const auto* k = std::get_if<wire::SceneClasses>(&it.msg))
            out.push_back(std::string("classes") + (k->is_static ? " static" : "") + " " + std::to_string(k->seq));
        else
            out.push_back(std::get<std::string>(it.msg));
    }
    return out;
}
caliper_live::SceneItem sq_transforms(std::vector<std::string> paths, bool is_static = false) {
    wire::SceneTransforms t;
    t.sub = 1;
    t.view = "world";
    t.paths = std::move(paths);
    t.is_static = is_static;
    return caliper_live::SceneItem{nullptr, std::move(t)};
}
caliper_live::SceneItem sq_classes(uint64_t seq, bool is_static = true) {
    wire::SceneClasses c;
    c.sub = 1;
    c.view = "world";
    c.seq = seq;
    c.is_static = is_static;
    return caliper_live::SceneItem{nullptr, std::move(c)};
}
}  // namespace

// Entity transforms replace a queued message of the same layer whose every path they set again,
// and a class table replaces a queued one of the same layer, so that an arm whose joints move
// every step keeps one message while the display is paused.
TEST_CASE("live/scene queue: entity transforms and class tables keep the newest of each layer") {
    SceneQ q;
    qpush(q, sq_reset());
    qpush(q, sq_transforms({"rig/left", "rig/right"}, true));
    for (int i = 0; i < 9000; ++i) {
        qpush(q, sq_transforms({"arm/link0", "arm/link0/link1"}));
        qpush(q, sq_classes(uint64_t(i), false));
    }
    CHECK(sq_log(q) == std::vector<std::string>{"reset", "transforms rig/left,rig/right static",
                                                "transforms arm/link0,arm/link0/link1", "classes 8999"});
    CHECK_FALSE(qwaits(q));
    // A message that sets only some of a queued one's paths keeps it; a static table stays beside a
    // stamped one; a reset drops both.
    qpush(q, sq_transforms({"arm/link0"}));
    qpush(q, sq_classes(1, true));
    CHECK(sq_log(q) == std::vector<std::string>{"reset", "transforms rig/left,rig/right static",
                                                "transforms arm/link0,arm/link0/link1", "classes 8999",
                                                "transforms arm/link0", "classes static 1"});
    qpush(q, sq_reset());
    CHECK(sq_log(q) == std::vector<std::string>{"reset"});
}

TEST_CASE("live/scene queue: replacements keep order across a view move and a drain") {
    SceneQ original;
    qpush(original, sq_update("arm-2", CALIPER_NET_PART_POINTS));
    qpush(original, sq_update("arm/joint", CALIPER_NET_PART_LINES));
    qpush(original, sq_transforms({"arm", "left"}));
    qpush(original, sq_transforms({"arm", "right"}));
    qpush(original, sq_classes(1));

    SceneQ q = std::move(original);
    qpush(q, sq_clear("arm", true));
    qpush(q, sq_update("arm-2", CALIPER_NET_PART_POINTS));
    qpush(q, sq_transforms({"left", "arm"}));
    qpush(q, sq_classes(2));
    CHECK(sq_log(q) == std::vector<std::string>{"transforms arm,right", "clear arm", "arm-2:points",
                                                "transforms left,arm", "classes static 2"});

    auto taken = q.take_items();
    CHECK(taken.items.size() == 5);
    CHECK(qitems(q).empty());
    qpush(q, sq_update("arm-2", CALIPER_NET_PART_POINTS));
    qpush(q, sq_transforms({"arm", "right", "left"}));
    qpush(q, sq_classes(3));
    CHECK(sq_log(q) == std::vector<std::string>{"arm-2:points", "transforms arm,right,left", "classes static 3"});
    CHECK(taken.items.size() == 5);

    // A partial match on "arm" must not hide later subsets of the new batch.
    qpush(q, sq_transforms({"arm", "wrist"}));
    qpush(q, sq_transforms({"left"}));
    qpush(q, sq_transforms({"right"}));
    qpush(q, sq_transforms({"right", "arm", "left"}));
    CHECK(sq_log(q) == std::vector<std::string>{"arm-2:points", "classes static 3", "transforms arm,wrist",
                                                "transforms right,arm,left"});
}

// While the display is paused a source keeps what SceneView::apply would leave: a clear removes
// the queued updates it removes and the clears it covers, so that clearing and logging one entity
// every step keeps one clear and one update; resets and clears are never dropped.
TEST_CASE("live/scene queue: a clear drops the queued updates it removes and the clears it covers; resets stay") {
    SceneQ q;
    qpush(q, sq_reset());
    qpush(q, sq_update("", CALIPER_NET_PART_LINES, true));
    for (int i = 0; i < 9000; ++i) {
        qpush(q, sq_clear("cloud"));
        qpush(q, sq_update("cloud", CALIPER_NET_PART_POINTS));
    }
    CHECK(sq_log(q) == std::vector<std::string>{"reset", ":lines static", "clear cloud", "cloud:points"});
    CHECK_FALSE(qwaits(q));
    // What a clear keeps: a static item (unless it is static itself), a part it does not name, a
    // path it does not reach.
    SceneQ k;
    qpush(k, sq_update("a", CALIPER_NET_PART_POINTS, true));
    qpush(k, sq_update("a", CALIPER_NET_PART_MESH));
    qpush(k, sq_update("ab", CALIPER_NET_PART_POINTS));
    qpush(k, sq_update("a/b", CALIPER_NET_PART_POINTS));
    qpush(k, sq_clear("a", true, false, std::vector<std::string>{CALIPER_NET_PART_POINTS}));
    CHECK(sq_log(k) == std::vector<std::string>{"a:points static", "a:mesh", "ab:points", "clear a"});
    // A static recursive clear of the root removes everything queued, the earlier clear included.
    qpush(k, sq_clear("", true, true));
    CHECK(sq_log(k) == std::vector<std::string>{"clear <root>"});
    // A recursive clear reaches a descendant whose parent has no queued update.
    qpush(k, sq_update("arm/joint", CALIPER_NET_PART_POINTS));
    qpush(k, sq_update("arms/joint", CALIPER_NET_PART_POINTS));
    qpush(k, sq_clear("arm", true));
    CHECK(sq_log(k) == std::vector<std::string>{"clear <root>", "arms/joint:points", "clear arm"});
}

// A sender that clears ever new paths while the display is paused: past kSceneQueueMax messages
// the queue empties and waits for the scene's next state, which the source asks for; nothing but
// that state's reset is queued meanwhile.
TEST_CASE("live/scene queue: past kSceneQueueMax messages the queue waits for the scene's next state") {
    SceneQ q;
    qpush(q, sq_reset());
    qpush(q, sq_update("", CALIPER_NET_PART_LINES, true));
    bool asked = false;
    for (size_t i = 0; i < caliper_live::kSceneQueueMax + 10; ++i) asked = qpush(q, sq_clear("c/" + std::to_string(i))) || asked;
    CHECK(asked);
    CHECK(qwaits(q));
    CHECK(qitems(q).empty());
    CHECK_FALSE(qpush(q, sq_update("x", CALIPER_NET_PART_POINTS)));
    CHECK(qitems(q).empty());
    qpush(q, sq_reset());
    CHECK_FALSE(qwaits(q));
    CHECK(sq_log(q) == std::vector<std::string>{"reset"});
}

// The app's source: a paused scene view whose queue passes kSceneQueueMax subscribes again on the
// same sub, and the producer's new state is what the view shows once the display resumes.
TEST_CASE("live/net: a paused scene view whose queue passes its bound asks for the scene's state again") {
    std::string no_gpu;
    CaliperCore* core = net_core(320, 240, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.add_scene();
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.count("world"); }) == 1; }));
    const std::vector<float> frame = {-1, -1, -1, 1, 1, 1}, cloud = {0, 0, 0, 1, 0, 0};
    auto state = [&](const std::string& path, const char* part, const std::vector<float>& pos, bool is_static) {
        p.call([&](FakeProducer& f) {
            wire::SceneClear reset;
            reset.sub = f.sub_of.at("world");
            reset.view = "world";
            reset.seq = ++f.seq;
            reset.reset = true;
            reset.state = true;
            f.send(reset);
            wire::SceneUpdate u = f.scene_update(path, part, pos, is_static);
            u.state = true;
            f.send(u);
            return 0;
        });
    };
    state("", CALIPER_NET_PART_LINES, frame, true);
    caliper_live_views::SceneView* sv = nullptr;
    REQUIRE(poll_until(core, [&] {
        sv = caliper_live_views::scene_view(core, "world");
        return sv && sv->counts().batches == 1;
    }));
    const uint32_t sub = p.call([](FakeProducer& f) { return f.sub_of.at("world"); });
    caliper_core_live_set_paused(core, 1);
    p.call([&](FakeProducer& f) {
        for (size_t i = 0; i < caliper_live::kSceneQueueMax + 10; ++i) {
            wire::SceneClear c;
            c.sub = f.sub_of.at("world");
            c.view = "world";
            c.seq = ++f.seq;
            c.path = "c/" + std::to_string(i);
            f.send(c);
        }
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.subscribes["world"]; }) == 2; }));
    CHECK(p.call([](FakeProducer& f) { return f.sub_of.at("world"); }) == sub);
    // The producer answers with the scene's state, which the view takes once the display resumes.
    state("cloud", CALIPER_NET_PART_POINTS, cloud, false);
    caliper_core_live_set_paused(core, 0);
    REQUIRE(poll_until(core, [&] {
        sv = caliper_live_views::scene_view(core, "world");
        return sv && sv->tree().find("cloud") &&
               sv->tree().batch(sv->tree().find("cloud"), caliper_scene::Primitive::Points) != nullptr;
    }));
    CHECK(sv->counts().batches == 1);   // the reset of the new state removed the frame
    caliper_core_live_detach(core);
    guard.close();
}

// The scene view reads a batch's colormap and flags as the integers they are: a flag far above
// the known ones keeps AUTO_VMIN (2^60 + 1 is not a double, and through one it loses bit 0), and
// a colormap id past 32 bits, or below 0, is no colormap.
TEST_CASE("live/net: a scene batch's colormap and flags are read as integers, whatever their size") {
    std::string no_gpu;
    CaliperCore* core = net_core(320, 240, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.add_scene();
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.count("world"); }) == 1; }));
    const std::vector<float> two = {0, 0, 0, 1, 1, 1};
    p.call([&](FakeProducer& f) {
        wire::SceneClear reset;
        reset.sub = f.sub_of.at("world");
        reset.view = "world";
        reset.seq = ++f.seq;
        reset.reset = true;
        reset.state = true;
        f.send(reset);
        Json stats = Json::array();
        for (double x : {5.0, 9.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0}) stats.push(x);
        wire::SceneUpdate a = f.scene_update("auto", CALIPER_NET_PART_POINTS, two, false);
        a.params.set("flags", (uint64_t(1) << 60) | (uint64_t)CALIPER_NET_SNAP_AUTO_VMIN);
        a.params.set("vmin", 0.0);
        a.params.set("vmax", 1.0);
        a.params.set("stats", stats);
        f.send(a);
        wire::SceneUpdate big = f.scene_update("big", CALIPER_NET_PART_POINTS, two, false);
        big.params.set("colormap", (int64_t)((uint64_t(1) << 40) | 2u));
        f.send(big);
        wire::SceneUpdate neg = f.scene_update("negative", CALIPER_NET_PART_POINTS, two, false);
        neg.params.set("colormap", (int64_t)-2);
        f.send(neg);
        return 0;
    });
    caliper_live_views::SceneView* sv = nullptr;
    REQUIRE(poll_until(core, [&] {
        sv = caliper_live_views::scene_view(core, "world");
        return sv && sv->counts().batches == 3;
    }));
    using caliper_scene::Primitive;
    const caliper_scene::Batch* a = sv->tree().batch(sv->tree().find("auto"), Primitive::Points);
    const caliper_scene::Batch* big = sv->tree().batch(sv->tree().find("big"), Primitive::Points);
    const caliper_scene::Batch* neg = sv->tree().batch(sv->tree().find("negative"), Primitive::Points);
    REQUIRE((a && big && neg));
    CHECK(a->vmin == 5.0f);   // AUTO_VMIN: the producer's stats
    CHECK(a->vmax == 1.0f);   // fixed
    CHECK(big->colormap == 0u);
    CHECK(neg->colormap == 0u);
    caliper_core_live_detach(core);
    guard.close();
}

TEST_CASE("live/net: a producer streams a heatmap, an image, points, a series and a histogram to "
          "an offscreen core attached by URL") {
    std::string no_gpu;
    CaliperCore* core = net_core(96, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.start();

    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    CHECK(caliper_core_live_attach_url(core, p.url().c_str()) == 0);   // already attached
    CaliperLiveStatus st = status(core);
    CHECK(st.attached == 1);
    CHECK(st.pending == 0);
    CHECK(st.client_alive == 1);
    CHECK(std::string(st.session) == "clp-test-4242");   // the session id, never the token
    CHECK(std::string(st.script) == "fake_train.py");
    CHECK(st.client_pid == 4242);
    CHECK(st.start_unix_ms == 1763200000000ull);
    // Every view of VIEWS is subscribed with its default data view.
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == 5; }));
    CHECK(status(core).views == 5);

    // One snapshot of every kind.
    const int HW = 4, HH = 4 * 1;   // heat is 4 rows x 8 columns
    const std::vector<float> heat = ramp(8, HH, 1.0f);
    std::vector<uint8_t> img(4 * 4 * 4);
    for (size_t i = 0; i < img.size(); ++i) img[i] = (uint8_t)(i * 13 + 7);
    const int N = 6;
    std::vector<float> xy, labels;
    for (int i = 0; i < N; ++i) {
        xy.push_back((float)(i % 3));
        xy.push_back((float)(i / 3));
        labels.push_back((float)i);
    }
    const std::vector<float> bins = {1, 4, 9, 16, 25, 16, 9, 4};
    const std::vector<float> loss = {2.5f, 2.0f, 1.5f, 1.25f, 1.0f, 0.9f, 0.8f, 0.7f, 0.65f, 0.6f};
    (void)HW;
    p.call([&](FakeProducer& f) {
        f.heatmap(heat, HH, 8, CALIPER_NET_COLORMAP_MAGMA, 0.0, 1.0, CALIPER_NET_SNAP_RAW, {0.0, 1.0});
        wire::Snapshot i = f.snap("img", CALIPER_NET_KIND_IMAGE);
        i.data = wire::Section::make("data", CALIPER_NET_DTYPE_U8, {4, 4, 4}, img.data(), img.size());
        i.flags = CALIPER_NET_SNAP_RAW;
        f.send(i);
        wire::Snapshot pt = f.snap("pts", CALIPER_NET_KIND_POINTS);
        pt.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {N, 2}, xy.data(), xy.size() * 4);
        pt.aux = wire::Section::make("aux", CALIPER_NET_DTYPE_F32, {N}, labels.data(), labels.size() * 4);
        pt.points_dims = 2;
        pt.label_count = (uint64_t)N;
        pt.stats = {0, 5, 0, 2, 0, 1, 0, 0};
        f.send(pt);
        wire::Snapshot h = f.snap("hist", CALIPER_NET_KIND_HISTOGRAM);
        h.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {(int64_t)bins.size()}, bins.data(), bins.size() * 4);
        h.stats = {-2.0, 2.0};
        f.send(h);
        f.append(loss);
        return 0;
    });
    REQUIRE(poll_until(core, [&] {
        return caliper_core_live_view_count(core) == 5 && view_status(core, "heat").updates >= 1 &&
               view_status(core, "img").updates >= 1 && view_status(core, "pts").updates >= 1 &&
               view_status(core, "hist").updates >= 1 && view_status(core, "loss").updates >= 1;
    }));
    for (const char* n : {"heat", "img", "pts", "loss", "hist"}) {
        CAPTURE(std::string(n));
        CHECK(std::string(view_status(core, n).error).empty());
        CHECK(std::string(view_status(core, n).apply) == "live_views");
    }

    // Heatmap: byte-exact against the CPU colormap over the fixed range.
    CaliperLiveViewInfo vi = view_info(core, "heat");
    CHECK(vi.kind == CALIPER_LIVE_KIND_HEATMAP);
    CHECK(vi.width == 8);
    CHECK(vi.height == HH);
    CHECK(vi.imported == 1);   // read in place from the slot's MTLBuffer
    CHECK(readback(core, "heat", 8, HH) == map_ref(heat, 8, HH, CALIPER_NET_COLORMAP_MAGMA, 0.0f, 1.0f));
    // Image: the bytes as sent.
    CHECK(readback(core, "img", 4, 4) == img);
    // Copy counters (embed/render_stats.h): a network snapshot is copied once,
    // into its slot as it arrives, and the view then reads the slot in place.
    // A series and a histogram also copy their values at apply, as on every route.
    for (const auto& [n, bytes, per] : std::vector<std::tuple<const char*, uint64_t, uint64_t>>{
             {"heat", 8u * HH * 4u, 1}, {"img", 4u * 4u * 4u, 1}, {"pts", N * 12u + N * 4u, 1},
             {"hist", 2u * 8u * 4u, 2}, {"loss", 2u * 10u * 4u, 2}}) {
        CAPTURE(std::string(n));
        caliper_stats::ViewCopies vc{};
        REQUIRE(caliper_stats::view_copies(core, n, &vc));
        const uint64_t upd = view_status(core, n).updates;
        CHECK(upd == 1);
        CHECK(vc.total.copies == per * upd);
        CHECK(vc.total.bytes == bytes * upd);
    }
    // Points: (N, 2) arrived as the (N, 3) the view draws, in palette colours.
    CaliperLiveViewStatus ps = view_status(core, "pts");
    CHECK(ps.points_dims == 2);
    CHECK(ps.label_count == N);
    CHECK(ps.stats_count == 8);
    vi = view_info(core, "pts");
    CHECK(vi.count == N);
    CHECK(std::string(vi.path) == "points-imported");
    for (int i = 0; i < 3; ++i) caliper_core_frame(core);
    vi = view_info(core, "pts");
    REQUIRE(vi.width > 0);
    const std::vector<uint8_t> px = readback(core, "pts", vi.width, vi.height);
    std::set<uint32_t> seen;
    for (size_t i = 0; i + 4 <= px.size(); i += 4) {
        uint32_t c;
        std::memcpy(&c, &px[i], 4);
        seen.insert(c);
    }
    int hits = 0;
    for (int i = 0; i < N; ++i) hits += seen.count(caliper_live_views::kPalette[i]) ? 1 : 0;
    CHECK(hits == N);
    // Histogram and series: the values as sent.
    CHECK(values(core, "hist") == bins);
    CHECK(values(core, "loss") == loss);
    CHECK(view_status(core, "loss").series_total == loss.size());

    // Updates: an autoscaled heatmap replaces the first; the range is the stats.
    const std::vector<float> heat2 = ramp(8, HH, -3.0f);
    p.call([&](FakeProducer& f) {
        f.heatmap(heat2, HH, 8, CALIPER_NET_COLORMAP_RDBU, 0.0, 0.0,
                  CALIPER_NET_SNAP_RAW | CALIPER_NET_SNAP_AUTO_VMIN | CALIPER_NET_SNAP_AUTO_VMAX, {-3.0, 0.0});
        return 0;
    });
    // The second snapshot of the heatmap: each one is waited for before the next.
    REQUIRE(poll_until(core, [&] { return view_status(core, "heat").updates == 2; }));
    CHECK(readback(core, "heat", 8, HH) == map_ref(heat2, 8, HH, CALIPER_NET_COLORMAP_RDBU, -3.0f, 0.0f));
    CHECK(view_info(core, "heat").creates == 1);   // in place

    // Series deltas append; a message past the end leaves a gap of NaN.
    p.call([&](FakeProducer& f) {
        f.append({0.5f, 0.45f});
        f.send_series(15, {0.3f, 0.2f});   // indices 12..14 never arrive
        f.series.resize(17, 0.0f);
        return 0;
    });
    std::vector<float> want = loss;
    want.push_back(0.5f);
    want.push_back(0.45f);
    for (int i = 0; i < 3; ++i) want.push_back(NAN);
    want.push_back(0.3f);
    want.push_back(0.2f);
    REQUIRE(poll_until(core, [&] { return values(core, "loss").size() == want.size(); }));
    CHECK(same_values(values(core, "loss"), want));
    CHECK(view_status(core, "loss").series_total == 17);

    // Several snapshots between two polls: the newest wins and the skipped ones count.
    p.call([&](FakeProducer& f) {
        for (int k = 1; k <= 4; ++k)
            f.heatmap(std::vector<float>((size_t)8 * HH, 0.2f * (float)k), HH, 8, CALIPER_NET_COLORMAP_VIRIDIS, 0.0,
                      1.0, CALIPER_NET_SNAP_RAW);
        return 0;
    });
    REQUIRE(viewer_caught_up(p));   // all four are in the viewer's slots before the next poll
    REQUIRE(poll_until(core, [&] {
        return readback(core, "heat", 8, HH) ==
               map_ref(std::vector<float>((size_t)8 * HH, 0.8f), 8, HH, CALIPER_NET_COLORMAP_VIRIDIS, 0.0f, 1.0f);
    }));
    CHECK(view_status(core, "heat").skipped >= 1);
    st = status(core);
    CHECK(st.client_alive == 1);
    CHECK(st.errors == 0);
    CHECK(p.call([](FakeProducer& f) { return f.errors.size(); }) == 0);   // the viewer had no complaint

    // The producer ends: the views keep their last pixels. The viewer connects again after its first
    // wait, and the fake producer still listens. It then lists the session as ended, thus the end is
    // a lasting state and not one that a slow frame can miss.
    p.call([](FakeProducer& f) {
        f.exited = true;
        f.send(wire::Bye{CALIPER_NET_BYE_SHUTDOWN, "the producer is exiting"});
        f.close(CALIPER_NET_CLOSE_GOING_AWAY);
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return status(core).client_alive == 0; }));
    CHECK(status(core).views == 5);
    CHECK(caliper_core_live_view_count(core) == 5);
    CHECK(readback(core, "heat", 8, HH) ==
          map_ref(std::vector<float>((size_t)8 * HH, 0.8f), 8, HH, CALIPER_NET_COLORMAP_VIRIDIS, 0.0f, 1.0f));
    CHECK(same_values(values(core, "loss"), want));

    caliper_core_live_detach(core);
    CHECK(caliper_core_live_poll(core) == -1);
    guard.close();
}

// The receiver thread fills a slot that no frame holds while the frame thread reads the slot it
// claimed. Here the producer sends each snapshot directly before a frame, thus both threads work on
// the slots of one view at the same time. Under ThreadSanitizer this case checks that access
// pattern: the receiver writes the payload and the statistics, and the frame reads both. The
// second half of the snapshots is larger than one slot grain (NetSource::kSlotGrain). Thus the
// slots get new buffers while frames run.
TEST_CASE("live/net: frames read complete histograms while the receiver fills the other slots") {
    std::string no_gpu;
    CaliperCore* core = net_core(96, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == 5; }));

    // Each size has more snapshots than a view has slots. Snapshot k holds k in every bin, and its
    // statistics give the range [k, k + 1]. The small size is that of the histogram in the case above.
    const int per_size = (int)caliper_live::NetSource::kSlots + 1;
    const size_t small_bins = 8;
    const size_t large_bins = caliper_live::NetSource::kSlotGrain / sizeof(float) + small_bins;   // past one grain
    const int last = 2 * per_size;
    // Every frame shows one whole snapshot with its own range, and never an older one than the frame before.
    float shown = 0.0f;
    bool whole = true, ranged = true, in_order = true, sized = true;
    const auto look = [&] {
        const caliper_live_views::View* view = caliper_live_views::find(core, "hist");
        if (!view) return;   // no snapshot applied yet
        const std::vector<float> v = values(core, "hist");
        if (v.empty()) return;
        whole = whole && std::all_of(v.begin(), v.end(), [&](float x) { return x == v[0]; });
        ranged = ranged && view->lo == v[0] && view->hi == v[0] + 1.0f;
        in_order = in_order && v[0] >= shown;
        sized = sized && v.size() == (v[0] <= (float)per_size ? small_bins : large_bins);
        shown = v[0];
    };
    // The producer sends one snapshot, and the frame thread polls and draws at once. Thus the
    // receiver fills a slot for snapshot k while the frame takes snapshot k or an earlier one.
    for (int k = 1; k <= last; ++k) {
        p.call([&](FakeProducer& f) {
            const std::vector<float> bins(k <= per_size ? small_bins : large_bins, (float)k);
            wire::Snapshot h = f.snap("hist", CALIPER_NET_KIND_HISTOGRAM);
            h.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {(int64_t)bins.size()}, bins.data(),
                                         bins.size() * 4);
            h.stats = {(double)k, (double)k + 1.0};
            f.send(h);
            return 0;
        });
        caliper_core_live_poll(core);
        caliper_core_frame(core);
        look();
    }
    REQUIRE(poll_until(core, [&] {
        look();
        return shown == (float)last;
    }));
    CHECK(whole);
    CHECK(ranged);
    CHECK(in_order);
    CHECK(sized);
    CHECK(std::string(view_status(core, "hist").error).empty());
    CHECK(status(core).errors == 0);
    CHECK(p.call([](FakeProducer& f) { return f.errors.size(); }) == 0);

    caliper_core_live_detach(core);
    guard.close();
}

// A heatmap view keeps a pointer into the slot it shows, and the hover tooltip reads the values
// there. The source must thus keep that slot claimed until the view adopts another snapshot. A
// paused display and a failed apply adopt none.
TEST_CASE("live/net: a heatmap that adopts no new snapshot keeps the values of the one it shows") {
    std::string no_gpu;
    CaliperCore* core = net_core(96, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == 5; }));

    const int W = 8, H = 4;
    const std::vector<float> first = ramp(W, H, 1.0f);
    p.call([&](FakeProducer& f) {
        f.heatmap(first, H, W, CALIPER_NET_COLORMAP_MAGMA, 0.0, 1.0, CALIPER_NET_SNAP_RAW, {0.0, 1.0});
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return view_info(core, "heat").updates == 1; }));
    // The values that the view shows, as the hover tooltip reads them.
    const auto shown_values = [&] {
        const caliper_live_views::View* view = caliper_live_views::find(core, "heat");
        std::vector<float> v;
        if (view && view->tex_cpu) {
            v.resize(first.size());
            std::memcpy(v.data(), view->tex_cpu, v.size() * sizeof(float));
        }
        return v;
    };
    REQUIRE(shown_values() == first);

    // More snapshots than a view has slots. Without the claim, the network thread takes the shown slot
    // for one of them (it takes the lowest free slot, thus for the second one).
    const uint64_t later = caliper_live::NetSource::kSlots + 1;
    const auto send_flat = [&](uint64_t k, uint64_t flags) {
        p.call([&](FakeProducer& f) {
            f.heatmap(std::vector<float>((size_t)W * H, (float)k / (float)(later + 1)), H, W,
                      CALIPER_NET_COLORMAP_MAGMA, 0.0, 1.0, flags);
            return 0;
        });
        REQUIRE(viewer_caught_up(p));   // the snapshot is in a slot of the viewer
    };

    SUBCASE("while the display is paused") {
        caliper_core_live_set_paused(core, 1);
        for (uint64_t k = 1; k <= later; ++k) {
            send_flat(k, CALIPER_NET_SNAP_RAW);
            REQUIRE(poll_until(core, [&] { return view_info(core, "heat").dropped == k; }));
            CHECK(shown_values() == first);
        }
        CHECK(view_info(core, "heat").updates == 1);
    }
    SUBCASE("after applies that fail") {
        // An automatic lower bound needs the statistics, and these snapshots carry none.
        for (uint64_t k = 1; k <= later; ++k) {
            send_flat(k, CALIPER_NET_SNAP_RAW | CALIPER_NET_SNAP_AUTO_VMIN);
            REQUIRE(poll_until(core, [&] { return status(core).errors == k; }));
            CHECK(shown_values() == first);
        }
        CHECK(view_info(core, "heat").updates == 1);
    }
    CHECK(readback(core, "heat", W, H) == map_ref(first, W, H, CALIPER_NET_COLORMAP_MAGMA, 0.0f, 1.0f));

    caliper_core_live_detach(core);
    guard.close();
}

TEST_CASE("live/net: a snapshot's step stamp reaches the view info when VIEWS listed timelines, step first") {
    std::string no_gpu;
    CaliperCore* core = net_core(96, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    Json step = Json::object(), time = Json::object();
    step.set("name", "step");
    step.set("kind", CALIPER_NET_TIMELINE_SEQUENCE);
    time.set("name", "time");
    time.set("kind", CALIPER_NET_TIMELINE_TIME);
    p.timelines = Json::array();
    p.timelines.push(step);
    p.timelines.push(time);
    p.minor = CALIPER_NET_MINOR_3_2;
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    {
        const std::vector<std::string> caps = p.call([](FakeProducer& f) { return f.hello_caps; });
        CHECK(std::find(caps.begin(), caps.end(), std::string(CALIPER_NET_CAP_TIMELINES)) != caps.end());
    }
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == 5; }));

    const std::vector<float> heat = ramp(8, 4, 1.0f);
    auto send_heat = [&](bool stamped, int64_t step_value) {
        p.call([&](FakeProducer& f) {
            wire::Snapshot s = f.snap("heat", CALIPER_NET_KIND_HEATMAP);
            s.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {4, 8}, heat.data(), heat.size() * 4);
            s.flags = CALIPER_NET_SNAP_RAW;
            s.stats = {0.0, 1.0};
            const int64_t stamp[2] = {step_value, 123456};
            if (stamped) s.stamp = wire::Section::make("stamp", CALIPER_NET_DTYPE_I64, {2}, stamp, sizeof stamp);
            f.send(s);
            return 0;
        });
    };
    // Each wait counts the snapshots sent so far, and each one is waited for before the next.
    send_heat(false, 0);
    REQUIRE(poll_until(core, [&] { return view_status(core, "heat").updates == 1; }));
    CHECK(view_info(core, "heat").step == INT64_MIN);
    send_heat(true, 42);
    REQUIRE(poll_until(core, [&] { return view_status(core, "heat").updates == 2; }));
    CHECK(view_info(core, "heat").step == 42);
    send_heat(true, CALIPER_NET_STAMP_ABSENT);   // absent on the step timeline
    REQUIRE(poll_until(core, [&] { return view_status(core, "heat").updates == 3; }));
    CHECK(view_info(core, "heat").step == INT64_MIN);
    send_heat(true, 43);
    REQUIRE(poll_until(core, [&] { return view_status(core, "heat").updates == 4; }));
    CHECK(view_info(core, "heat").step == 43);
    send_heat(false, 0);
    REQUIRE(poll_until(core, [&] { return view_status(core, "heat").updates == 5; }));
    CHECK(view_info(core, "heat").step == INT64_MIN);
    caliper_core_live_detach(core);
    guard.close();
}

TEST_CASE("live/net: only the selected probe history offer is hidden from Live views") {
    std::string no_gpu;
    CaliperCore* core = net_core(96, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    auto retention = std::make_shared<caliper_live::Retention>();
    const std::string prefix = "probe.class_separation.logits_history.";
    const std::string probe = prefix + "128.0";
    std::vector<float> retained;
    std::vector<int64_t> retained_steps;
    std::string announced_session;
    std::optional<std::size_t> announced_rows;
    std::map<std::string, std::uint64_t> announced_series;
    std::optional<std::uint64_t> retained_id;
    CoreGuard guard(core);
    retention->session = [&](const std::string& session, std::optional<std::size_t> rows,
                             const std::map<std::string, std::uint64_t>& series_ids) {
        announced_session = session;
        announced_rows = rows;
        announced_series = series_ids;
    };
    retention->series = [&](const std::string&, const std::string& name, uint64_t view_id, uint64_t, uint64_t,
                            const std::vector<float>& values, const std::vector<int64_t>& steps) {
        if (name != probe) return;
        retained = values;
        retained_steps = steps;
        retained_id = view_id;
    };
    core->live_retention = retention;
    FakeProducer p;
    const auto add_series = [&](const std::string& name) {
        Json entry = p.views.at(3);
        entry.set("id", p.views.size() + 1);
        entry.set("name", name);
        p.views.push(std::move(entry));
    };
    add_series(probe);
    std::vector<std::string> ordinary{prefix + "summary", prefix + "512.0"};
    bool complete = true;
    bool step_listed = true;
    bool other_offer = false;
    bool changing = false;
    SUBCASE("a complete group changes within the session") { changing = true; }
    SUBCASE("the last complete group is selected") { other_offer = true; }
    SUBCASE("the last column has a different row count") { complete = false; }
    SUBCASE("a complete group has no step timeline") { step_listed = false; }
    const bool recognized = complete && step_listed;
    if (other_offer)
        for (std::size_t col = 0; col < caliper_live::kProbeClasses; ++col)
            ordinary.push_back(prefix + "64." + std::to_string(col));
    for (const auto& name : ordinary) add_series(name);
    std::vector<std::string> probe_columns{probe};
    for (std::size_t col = 1; col < caliper_live::kProbeClasses; ++col) {
        const bool other_rows = !complete && col + 1 == caliper_live::kProbeClasses;
        probe_columns.push_back(prefix + (other_rows ? "64." : "128.") + std::to_string(col));
        add_series(probe_columns.back());
    }
    if (step_listed) {
        Json step = Json::object();
        step.set("name", "step");
        step.set("kind", CALIPER_NET_TIMELINE_SEQUENCE);
        Json time = Json::object();
        time.set("name", "time");
        time.set("kind", CALIPER_NET_TIMELINE_TIME);
        p.timelines = Json::array();
        p.timelines.push(std::move(step));
        p.timelines.push(std::move(time));
    }
    const auto view_count = p.views.size();
    p.minor = CALIPER_NET_MINOR_3_2;
    p.welcome_caps = {CALIPER_NET_CAP_TIMELINES};
    p.start();
    REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 1);
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == view_count; }));
    {
        std::lock_guard<std::mutex> lock(retention->mutex);
        CHECK(announced_session == p.id.id);
        REQUIRE(announced_series.count(probe) == 1);
        CHECK(announced_series.at(probe) == 6);
        if (recognized) CHECK(announced_rows == 128);
        else CHECK_FALSE(announced_rows);
        CHECK(announced_series.size() == 1 + ordinary.size() + probe_columns.size());
    }
    const auto hidden_count = recognized ? caliper_live::kProbeClasses : 0;
    REQUIRE(poll_until(core, [&] { return status(core).views == static_cast<int>(view_count - hidden_count); }));
    CHECK(std::string(view_status(core, "loss").name) == "loss");
    for (const auto& name : ordinary) CHECK(std::string(view_status(core, name).name) == name);
    for (const auto& name : probe_columns)
        CHECK(std::string(view_status(core, name).name) == (recognized ? "" : name));
    p.call([&](FakeProducer& f) {
        const float value = 3.5f;
        const int64_t stamps[2] = {7, 1000};
        wire::Series s;
        s.sub = f.sub_of.at(probe);
        s.view = probe;
        s.total = 1;
        s.stamp_ns = 1000;
        s.values = wire::Section::make("values", CALIPER_NET_DTYPE_F32, {1}, &value, sizeof value);
        if (step_listed)
            s.stamps = wire::Section::make("stamps", CALIPER_NET_DTYPE_I64, {1, 2}, stamps, sizeof stamps);
        f.send(s);
        return 0;
    });
    if (!recognized) REQUIRE(poll_until(core, [&] { return view_status(core, probe).updates == 1; }));
    if (recognized) {
        REQUIRE(wait_until([&] {
            std::lock_guard<std::mutex> lock(retention->mutex);
            return !retained.empty();
        }));
        std::lock_guard<std::mutex> lock(retention->mutex);
        CHECK(retained == std::vector<float>{3.5f});
        CHECK(retained_steps == std::vector<int64_t>{7});
        CHECK(retained_id == 6);
    }
    if (changing) {
        const auto previous_subs = p.call([](FakeProducer& f) { return f.sub_of; });
        p.call([&](FakeProducer& f) {
            Json next = Json::array();
            for (auto entry : f.views.items()) {
                if (entry.find("name")->as_string() == probe) entry.set("id", view_count + 1);
                next.push(std::move(entry));
            }
            f.replace_views(std::move(next));
        });
        REQUIRE(poll_until(core, [&] {
            return p.call([&](FakeProducer& f) {
                return std::all_of(probe_columns.begin(), probe_columns.end(),
                                   [&](const auto& col) { return f.subscribes.at(col) == 2; });
            });
        }));
        {
            std::lock_guard<std::mutex> lock(retention->mutex);
            CHECK(announced_rows == 128);
            CHECK(announced_series.at(probe) == view_count + 1);
        }
        p.call([&](FakeProducer& f) {
            for (const auto& col : probe_columns) {
                CHECK(f.sub_of.at(col) != previous_subs.at(col));
                if (col != probe)
                    CHECK(std::count(f.unsubscribed.begin(), f.unsubscribed.end(), previous_subs.at(col)) == 1);
            }
            CHECK(f.sub_of.at("loss") == previous_subs.at("loss"));
            Json next = Json::array();
            for (const auto& entry : f.views.items())
                if (entry.find("name")->as_string() != probe) next.push(entry);
            f.replace_views(std::move(next));
        });
        REQUIRE(poll_until(core, [&] {
            return status(core).views == static_cast<int>(view_count - 1) &&
                   p.call([&](FakeProducer& f) {
                       return f.subscribes.at(probe_columns.back()) == 3;
                   });
        }));
        CHECK(std::string(view_status(core, probe_columns.back()).name) == probe_columns.back());
        std::lock_guard<std::mutex> lock(retention->mutex);
        CHECK_FALSE(announced_rows);
        CHECK(announced_series.count(probe) == 0);
    }
    caliper_core_live_detach(core);
    guard.close();
}

TEST_CASE("live/net: stamped arrivals reach retention before a frame consumes them") {
    std::string no_gpu;
    CaliperCore* core = net_core(96, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    std::vector<std::pair<int64_t, float>> snapshots, resources;
    auto retention = std::make_shared<caliper_live::Retention>();
    CoreGuard guard(core);
    retention->snapshot = [&](const std::string& name, const caliper_live::Snapshot& snapshot) {
        if (name == "heat") snapshots.emplace_back(snapshot.step, *static_cast<float*>(snapshot.host_base));
    };
    retention->resource = [&](const caliper_live::ReceivedResource& resource) {
        float value = 0;
        std::memcpy(&value, resource.bytes->data(), sizeof value);
        resources.emplace_back(resource.step, value);
    };
    core->live_retention = retention;
    FakeProducer p;
    Json step = Json::object(), time = Json::object();
    step.set("name", "step");
    step.set("kind", CALIPER_NET_TIMELINE_SEQUENCE);
    p.timelines = Json::array();
    p.timelines.push(step);
    time.set("name", "time");
    time.set("kind", CALIPER_NET_TIMELINE_TIME);
    p.timelines.push(time);
    p.minor = CALIPER_NET_MINOR_3_2;
    p.welcome_caps = {CALIPER_NET_CAP_RESOURCES, CALIPER_NET_CAP_TIMELINES};
    p.start();
    REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 1);
    REQUIRE(wait_until([&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == 5; }));
    // Deliver several evaluations without a poll, a take, or a rendered frame.
    p.call([](FakeProducer& f) {
        for (int64_t step = 1; step <= 8; ++step) {
            const float value = float(step);
            wire::Snapshot snapshot = f.snap("heat", CALIPER_NET_KIND_HEATMAP);
            snapshot.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {1, 1}, &value, sizeof value);
            const int64_t stamp[] = {step, 123456};
            snapshot.stamp = wire::Section::make("stamp", CALIPER_NET_DTYPE_I64, {2}, stamp, sizeof stamp);
            snapshot.flags = CALIPER_NET_SNAP_RAW;
            snapshot.stats = {0.0, 8.0};
            f.send(snapshot);
            wire::Resource resource;
            resource.program = "capture";
            resource.resource = "values";
            resource.step = step;
            resource.count = 1;
            resource.stride = 4;
            resource.data = wire::Section::make("data", CALIPER_NET_DTYPE_U8, {4}, &value, sizeof value);
            f.send(resource);
        }
        return 0;
    });
    REQUIRE(wait_until([&] {
        std::lock_guard<std::mutex> lock(retention->mutex);
        return snapshots.size() == 8 && resources.size() == 8;
    }));
    {
        std::lock_guard<std::mutex> lock(retention->mutex);
        for (int step = 1; step <= 8; ++step) {
            CHECK(snapshots[step - 1].first == step);
            CHECK(snapshots[step - 1].second == float(step));
            CHECK(resources[step - 1] == snapshots[step - 1]);
        }
    }
    CHECK(caliper_live_stream(core)->take_resources().empty());
    caliper_core_live_detach(core);
    retention->close();
    guard.close();
}

TEST_CASE("live/net: a slot allocation loss preserves the last snapshot and the subscription") {
    FailSecondMetalAllocation device;
    if (!device.has_gpu()) CALIPER_SKIP_NO_GPU("no Metal device for the receiver's snapshot slots");
    REQUIRE(device.get());
    FakeProducer producer;
    producer.start();
    std::string error;
    auto source = caliper_live::open_net_source(producer.url(), device.get(), &error);
    INFO(error);
    REQUIRE(source);
    REQUIRE(wait_until([&] { return producer.call([](FakeProducer& f) { return f.sub_of.count("heat"); }); }));

    std::vector<caliper_live::SourceView> views;
    REQUIRE(source->sync(&views));
    const auto heat = std::find_if(views.begin(), views.end(), [](const auto& v) { return v.name == "heat"; });
    const auto image = std::find_if(views.begin(), views.end(), [](const auto& v) { return v.name == "img"; });
    REQUIRE(heat != views.end());
    REQUIRE(image != views.end());
    const auto send_heat = [&](float value) {
        return producer.call([value](FakeProducer& f) {
            f.heatmap({value}, 1, 1, 0, 0, 1, CALIPER_NET_SNAP_RAW);
            return caliper_live::SnapshotLoss{f.sub_of.at("heat"), f.seq};
        });
    };

    const auto first = send_heat(1.0f);
    REQUIRE(viewer_caught_up(producer));
    caliper_live::Snapshot good;
    REQUIRE(source->take(heat->key, 0, &good));
    CHECK(*static_cast<float*>(good.host_base) == 1.0f);
    CHECK_FALSE(source->last_snapshot_loss(heat->key).has_value());

    const auto failed = send_heat(2.0f);
    REQUIRE(viewer_caught_up(producer));
    const auto loss = source->last_snapshot_loss(heat->key);
    REQUIRE(loss.has_value());
    CHECK(loss->sub == failed.sub);
    CHECK(loss->seq == failed.seq);
    CHECK_FALSE(source->last_snapshot_loss(image->key).has_value());
    std::vector<caliper_live::SourceView> changed;
    const auto& offered = source->sync(&changed) ? changed : views;
    REQUIRE(std::any_of(offered.begin(), offered.end(), [&](const auto& v) {
        return v.name == heat->name && v.key == heat->key && v.kind == heat->kind;
    }));
    CHECK(source->data_view_of(heat->key, nullptr, nullptr));
    caliper_live::Snapshot next;
    CHECK_FALSE(source->take(heat->key, good.seq, &next));
    CHECK(*static_cast<float*>(good.host_base) == 1.0f);

    // Drop the original claim before reading the published snapshot again.
    source->unclaim(heat->key);
    caliper_live::Snapshot published;
    REQUIRE(source->take(heat->key, 0, &published));
    CHECK(published.seq == good.seq);
    CHECK(published.slot == good.slot);
    CHECK(*static_cast<float*>(published.host_base) == 1.0f);

    const auto recovered = send_heat(3.0f);
    REQUIRE(viewer_caught_up(producer));
    CHECK(recovered.sub == first.sub);
    CHECK(failed.sub == first.sub);
    REQUIRE(source->take(heat->key, good.seq, &next));
    CHECK(next.seq == good.seq + 1);
    CHECK(*static_cast<float*>(next.host_base) == 3.0f);
}

TEST_CASE("live/net: a snapshot's cadence (protocol 3.2 draft) reaches the source's view cadences") {
    std::string no_gpu;
    CaliperCore* core = net_core(96, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.minor = CALIPER_NET_MINOR_3_2;
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == 5; }));
    caliper_live::Source* src = caliper_live_stream(core);
    REQUIRE(src != nullptr);
    const std::vector<float> heat = ramp(8, 4, 1.0f);
    auto send_heat = [&](bool with_cadence) {
        p.call([&](FakeProducer& f) {
            wire::Snapshot s = f.snap("heat", CALIPER_NET_KIND_HEATMAP);
            s.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {4, 8}, heat.data(), heat.size() * 4);
            s.flags = CALIPER_NET_SNAP_RAW;
            s.stats = {0.0, 1.0};
            if (with_cadence) {
                Json c = Json::object();
                c.set("every", 59);
                c.set("limit", "budget");
                s.cadence = c;
            }
            f.send(s);
            return 0;
        });
    };
    // Each wait counts the snapshots sent so far, and each one is waited for before the next.
    send_heat(false);
    REQUIRE(poll_until(core, [&] { return view_status(core, "heat").updates == 1; }));
    CHECK(src->view_cadences().count("heat") == 0);
    send_heat(true);
    REQUIRE(poll_until(core, [&] { return view_status(core, "heat").updates == 2; }));
    const auto cadences = src->view_cadences();
    REQUIRE(cadences.count("heat") == 1);
    Json c;
    REQUIRE(Json::parse(cadences.at("heat").data(), cadences.at("heat").size(), &c, nullptr));
    CHECK(c.find("limit")->as_string() == "budget");
    caliper_core_live_detach(core);
    guard.close();
}

TEST_CASE("live/net: refusals and bad links fail the attach with the reason") {
    std::string no_gpu;
    CaliperCore* core = net_core(64, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.start();
    const std::string port = std::to_string(p.port());
    auto refused = [&](const std::string& url) {
        CAPTURE(url);
        const int ok = caliper_core_live_attach_url(core, url.c_str());
        const std::string why = caliper_core_last_error(core);
        if (ok) caliper_core_live_detach(core);
        return ok ? std::string() : why;
    };
    std::string why = refused("ws://127.0.0.1:" + port + "/v3/stream?token=wrong-token-0123456789abc");
    CHECK(why.find("403") != std::string::npos);
    CHECK(why.find("wrong-token") == std::string::npos);   // the token is never repeated
    // Nothing listens on a port the producer's server gave back.
    uint16_t dead = 0;
    {
        caliper_net::Server s;
        std::string err;
        REQUIRE(s.listen(0, &err));
        dead = s.port();
    }
    why = refused("ws://127.0.0.1:" + std::to_string(dead) + "/v3/stream?token=" + p.token);
    CHECK(why.find("cannot connect") != std::string::npos);
    CHECK(why.find("Connection refused") != std::string::npos);
    CHECK(why.find(p.token) == std::string::npos);
    why = refused("ws://192.168.1.2:" + port + "/v3/stream?token=" + p.token);
    CHECK(why.find("loopback") != std::string::npos);
    why = refused("ws://127.0.0.1:" + port + "/v3/stream?token=short");
    CHECK(why.find("token") != std::string::npos);
    // What the app's attach pane and caliper-viewer print for a bad link
    // (caliper_core_last_error) never repeats its token.
    for (const std::string bad : {std::string("ws:///v3/stream?token="), std::string("ws://127.0.0.1:99999/v3/stream?token="),
                                  "ftp://127.0.0.1:" + port + "/v3/stream?token=", std::string("ws://[::1]:9/v3/stream?token=")}) {
        why = refused(bad + p.token);
        CHECK_FALSE(why.empty());
        CHECK(why.find(p.token) == std::string::npos);
    }
    CHECK(caliper_core_live_attach_url(core, nullptr) == 0);
    CHECK(caliper_core_live_poll(core) == -1);   // nothing attached

    // The page link that caliper.serve() prints attaches as well.
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, ("http://127.0.0.1:" + port + "/?token=" + p.token).c_str()) == 1,
                    caliper_core_last_error(core));
    CHECK(poll_until(core, [&] { return status(core).views == 5; }));   // listed from the first poll
    caliper_core_live_detach(core);
    // Detaching says goodbye before it closes.
    REQUIRE(poll_until(core, [&] {
        return p.call([](FakeProducer& f) { return f.byes.size() == 1 && f.conn == 0; });
    }));
    CHECK(p.call([](FakeProducer& f) { return f.byes[0]; }) == CALIPER_NET_BYE_NORMAL);

    // A named session is attached with ATTACH when the server does not attach by itself.
    p.call([](FakeProducer& f) {
        f.auto_attach = false;
        return 0;
    });
    REQUIRE_MESSAGE(caliper_core_live_attach_url(
                        core, (p.url() + "&session=" + p.id.id).c_str()) == 1, caliper_core_last_error(core));
    CHECK(status(core).pending == 0);
    CHECK(status(core).session == p.id.id);
    CHECK(poll_until(core, [&] { return status(core).views == 5; }));
    guard.close();
}

TEST_CASE("live/net: stream diagnostics keep private link data out of the core log") {
    std::string no_gpu;
    LogLines log;
    FakeProducer p;
    p.auto_attach = false;
    CaliperCore* core = net_core(640, 480, &no_gpu, &log);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};

    SUBCASE("a malformed upgrade reports the local cause and endpoint") {
        p.malformed_upgrade = true;
        p.start();
        REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 0);
        const std::string why = caliper_core_last_error(core);
        CHECK(why.find(p.url().substr(0, p.url().find('?')) + ": malformed upgrade response") != std::string::npos);
        CHECK(log.has(why));
    }
    SUBCASE("the connection drops after HELLO without a close frame") {
        p.drop_on_hello = true;
        p.start();
        REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 0);
        const std::string why = caliper_core_last_error(core);
        CHECK(why.find("without a close frame") != std::string::npos);
        CHECK(why.find("the server closed") == std::string::npos);
        CHECK(log.has(why));
    }
    SUBCASE("a local WELCOME timeout survives an incomplete peer close") {
        // Destruction also releases the producer if an assertion fails.
        std::promise<void> release_peer;
        p.hold_welcome = release_peer.get_future().share();
        p.start();
        REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 1);
        do {
            caliper_core_live_poll(core);
            std::this_thread::yield();
        } while (status(core).client_alive);

        CHECK(log.has("The peer did not complete the handshake."));
        CHECK(log.has("WebSocket close code 1006"));
        CHECK(log.has("the peer did not complete the close"));
        release_peer.set_value();
    }
    SUBCASE("the peer quotes the request target before attachment") {
        p.close_on_hello = "refused /v3/stream?token=" + p.token;
        p.start();
        REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 0);
        CHECK(caliper_live_stream(core) == nullptr);
        const std::string why = caliper_core_last_error(core);
        CHECK(why.find("code 1008") != std::string::npos);
        CHECK(why.find("the server closed") != std::string::npos);
        CHECK(why.find("without a close frame") == std::string::npos);
        CHECK(why.find(p.token) == std::string::npos);
        CHECK(log.has(why));
    }
    SUBCASE("a peer close reason that resembles a socket error stays private") {
        p.close_on_hello = "recv: synthetic peer text";
        p.start();
        REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 0);
        const std::string why = caliper_core_last_error(core);
        CHECK(why.find("code 1008") != std::string::npos);
        CHECK(why.find("the server closed") != std::string::npos);
        CHECK(why.find("without a close frame") == std::string::npos);
        CHECK(why.find("synthetic peer text") == std::string::npos);
        CHECK_FALSE(log.has("synthetic peer text"));
    }
    SUBCASE("control results retain literal query markers while the App filters its log") {
        p.auto_attach = true;
        p.welcome_caps = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_INTERPRETATION};
        p.welcome_control = true;
        p.script31 = true;
        p.defer_controls = true;
        p.start();
        REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 1);
        auto* rc = caliper_live_controls(core);
        REQUIRE(rc != nullptr);
        REQUIRE(poll_until(core, [&] { return rc->have(); }));
        REQUIRE(rc->pause());
        REQUIRE(rc->step(1));
        REQUIRE(rc->run("save"));
        const auto queued = rc->interpret("trace.status", Json::object(), 0);
        REQUIRE(queued.find("request_id"));
        const auto request = uint32_t(queued.find("request_id")->as_double());
        REQUIRE(wait_until([&] { return p.call([](FakeProducer& f) { return f.controls_in.size() == 4; }); }));
        const std::string saved = "saved the example with the literal ?token=";
        const auto error = Json::object_of({{"code", "missing&token="}, {"message", "expected the label ?token="}});
        p.call([&](FakeProducer& f) {
            wire::ControlReply pause;
            pause.request_id = f.controls_in[0].request_id;
            pause.op = CALIPER_NET_OP_PAUSE;
            pause.status = CALIPER_NET_STATUS_ERROR;
            pause.error = Json::object();
            pause.error.set("code", CALIPER_NET_ERR_FORBIDDEN);
            pause.error.set("message", "cannot pause " + f.url());
            f.send(pause);

            wire::Error step;
            step.in_reply_to = CALIPER_NET_MSG_CONTROL;
            step.request_id = f.controls_in[1].request_id;
            step.code = f.token;
            step.message = "cannot step " + f.url();
            f.send(step);

            wire::ControlReply trace;
            trace.request_id = f.controls_in[3].request_id;
            trace.op = CALIPER_NET_OP_INTERPRET;
            trace.status = CALIPER_NET_STATUS_ERROR;
            trace.error = error;
            f.send(trace);

            wire::ControlReply save;
            save.request_id = f.controls_in[2].request_id;
            save.op = CALIPER_NET_OP_RUN;
            save.status = CALIPER_NET_STATUS_OK;
            save.message = saved;
            f.send(save);
        });
        REQUIRE(poll_until(core, [&] { return rc->action_result("save") != nullptr; }));
        CHECK(rc->counts().refused == 2);
        CHECK(rc->notice().text == "step: " + p.token + ": cannot step " + p.url());
        CHECK_FALSE(rc->action_result("save")->error);
        CHECK(rc->action_result("save")->text == saved);
        const auto result = rc->interpret("trace.status", Json::object(), request);
        REQUIRE(result.find("error"));
        CHECK(*result.find("error") == error);

        const auto* net = dynamic_cast<caliper_live::NetSource*>(caliper_live_stream(core));
        REQUIRE(net != nullptr);
        auto lines = rc->take_log();
        CHECK(std::count(lines.begin(), lines.end(), "refused pause: forbidden: cannot pause " + p.url()) == 1);
        CHECK(std::count(lines.begin(), lines.end(), "refused " + rc->notice().text) == 1);
        CHECK(std::count(lines.begin(), lines.end(), "save: " + saved) == 1);
        for (auto& line : lines) line = net->display_text(line, "control update (private)");
        CHECK(std::count(lines.begin(), lines.end(), "control update (private)") == 3);
        for (const auto& line : lines) {
            CHECK(line.find(p.token) == std::string::npos);
            CHECK(line.find("?token=") == std::string::npos);
        }
    }
    SUBCASE("selection details and program refusals retain literal query markers") {
        p.auto_attach = true;
        p.welcome_caps = {CALIPER_NET_CAP_SELECTION, CALIPER_NET_CAP_PROGRAMS};
        p.start();
        REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 1);
        auto* net = dynamic_cast<caliper_live::NetSource*>(caliper_live_stream(core));
        auto* rc = caliper_live_controls(core);
        REQUIRE(net != nullptr);
        REQUIRE(rc != nullptr);
        wire::Error refusal;
        refusal.in_reply_to = CALIPER_NET_MSG_PROGRAM;
        refusal.request_id = 1;
        refusal.code = "unknown&token=";
        refusal.message = "unknown label ?token=";
        p.call([&](FakeProducer& f) {
            f.send(refusal);
            wire::Selection selection;
            selection.space = "samples";
            selection.items.push(1);
            selection.details_error = "no details for the label ?token=";
            f.send(selection);
        });
        REQUIRE(poll_until(core, [&] { return rc->details() != nullptr; }));
        CHECK(rc->details()->details_error == "no details for the label ?token=");
        const auto answers = net->take_program_answers();
        REQUIRE(answers.size() == 1);
        CHECK(answers.front().request_id == refusal.request_id);
        CHECK(answers.front().error_code == refusal.code);
        CHECK(answers.front().error_message == refusal.message);
    }
    SUBCASE("text controls keep their values while the App omits private log text") {
        p.auto_attach = true;
        p.welcome_caps = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_TEXT_PARAMS};
        p.welcome_control = true;
        p.defer_controls = true;
        p.start();
        REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 1);
        auto* rc = caliper_live_controls(core);
        REQUIRE(rc != nullptr);
        const std::string current = "run-" + p.token;
        const std::string pending = "next&token=another-synthetic-marker";
        p.call([&](FakeProducer& f) {
            wire::Controls c;
            c.run.set("state", CALIPER_NET_RUN_RUNNING);
            Json param = Json::object();
            param.set("name", "prompt");
            param.set("type", CALIPER_NET_PARAM_TEXT);
            param.set("value", current);
            param.set("pending", pending);
            c.params.push(param);
            param.set("name", "caption");
            param.set("value", "ordinary text");
            param.set("pending", "next caption");
            c.params.push(param);
            f.send(c);
        });
        REQUIRE(poll_until(core, [&] { return rc->have(); }));
        REQUIRE(rc->state().params.size() == 2);
        CHECK(rc->state().params.front().value == Json(current));
        CHECK(rc->state().params.front().pending == Json(pending));
        REQUIRE(rc->set("prompt", Json("new text")));
        REQUIRE(rc->set("caption", Json("new caption")));
        REQUIRE(wait_until([&] { return p.call([](FakeProducer& f) { return f.controls_in.size() == 2; }); }));
        p.call([](FakeProducer& f) {
            for (const auto& request : f.controls_in) {
                wire::ControlReply reply;
                reply.request_id = request.request_id;
                reply.op = request.op;
                reply.status = CALIPER_NET_STATUS_OK;
                reply.value = request.name == "prompt" ? Json(f.url()) : request.value;
                f.send(reply);
            }
        });
        REQUIRE(poll_until(core, [&] { return rc->counts().replies == 2; }));
        CHECK(rc->shown_value(rc->state().params.front()) == Json(p.url()));

        const auto* net = dynamic_cast<caliper_live::NetSource*>(caliper_live_stream(core));
        REQUIRE(net != nullptr);
        auto lines = rc->take_log();
        for (auto& line : lines) line = net->display_text(line, "control update (private)");
        CHECK(std::count(lines.begin(), lines.end(), "control update (private)") == 3);
        CHECK(std::count(lines.begin(), lines.end(), "param caption = ordinary text") == 1);
        CHECK(std::count(lines.begin(), lines.end(), "param caption pending next caption") == 1);
        CHECK(std::count(lines.begin(), lines.end(), "set caption = new caption") == 1);
        for (const auto& line : lines) {
            CHECK(line.find(p.token) == std::string::npos);
            CHECK(line.find("token=") == std::string::npos);
        }
    }
    SUBCASE("the requested session is absent and the server quotes it in an error") {
        const std::string missing = "private-missing-run";
        p.start();
        REQUIRE(caliper_core_live_attach_url(core, (p.url() + "&session=" + missing).c_str()) == 1);
        REQUIRE(poll_until(core, [&] { return log.has("the server does not have the requested session"); }));
        CHECK(status(core).pending == 1);
        wire::Error e;
        e.in_reply_to = CALIPER_NET_MSG_ATTACH;
        e.code = CALIPER_NET_ERR_UNKNOWN_SESSION;
        e.message = "no session '" + missing + "'";
        p.call([&](FakeProducer& f) { f.send(e); });
        REQUIRE(poll_until(core, [&] { return log.has(CALIPER_NET_ERR_UNKNOWN_SESSION); }));
        e.code = missing;   // Even the code can contain peer text.
        p.call([&](FakeProducer& f) { f.send(e); });
        REQUIRE(poll_until(core, [&] { return log.has("the server reported a stream error"); }));
        CHECK_FALSE(log.has(missing));
    }
    SUBCASE("session status and display names through Detach") {
        std::string logged_id, app_name;
        SUBCASE("the selected session ID contains the token") {
            p.id.id = "run-" + p.token + "-1";
            p.id.script = p.id.id + ".py";
            logged_id = app_name = p.url().substr(0, p.url().find('?'));
        }
        SUBCASE("ordinary session and script names stay visible") {
            logged_id = p.id.id;
            app_name = p.id.script;
        }
        // Only an ATTACH with the exact ID makes this producer send VIEWS.
        p.views = Json::array();
        p.start();
        REQUIRE(caliper_core_live_attach_url(core, (p.url() + "&session=" + p.id.id).c_str()) == 1);
        REQUIRE(poll_until(core, [&] { return !status(core).pending; }));
        const auto st = status(core);
        CHECK(st.session == p.id.id);
        CHECK(st.script == p.id.script);

        const auto* net = dynamic_cast<caliper_live::NetSource*>(caliper_live_stream(core));
        REQUIRE(net != nullptr);
        CHECK(net->display_text(st.script, st.session) == app_name);
        CHECK(net->display_text("", st.session) == logged_id);
        CHECK(log.has("attached to the stream of session '" + logged_id + "'"));

        // The API detach is silent. Draw the status controls on the offscreen
        // canvas and press Detach to exercise the core's detach log.
        core->canvas_mode = caliper_host::HostRenderer::CANVAS_WINDOW;
        caliper_core_frame(core);
        auto* window = ImGui::FindWindowByName("live###caliper.live.status");
        REQUIRE(window != nullptr);
        ImGui::ActivateItemByID(window->GetID("Detach"));
        caliper_core_frame(core);
        core->canvas_mode = caliper_host::HostRenderer::CANVAS_OFFSCREEN;
        CHECK(status(core).session == p.id.id);
        REQUIRE(caliper_core_live_poll(core) == -1);
        CHECK(status(core).attached == 0);
        CHECK(std::string(status(core).session).empty());
        CHECK(log.has("detached from session '" + logged_id + "'"));
    }
    CHECK_FALSE(log.has(p.token));
    CHECK_FALSE(log.has("?token="));
}

TEST_CASE("live/net: round-trip time uses matching replies on the current connection") {
    std::string no_gpu;
    CaliperCore* core = net_core(64, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.answer_pings = false;
    p.start();
    auto first_ping = p.next_ping(1);
    REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 1);
    const auto* net = dynamic_cast<caliper_live::NetSource*>(caliper_live_stream(core));
    REQUIRE(net != nullptr);
    while (!p.call([](FakeProducer& f) { return f.sub_of.count("loss") != 0; })) {
        REQUIRE(caliper_core_live_poll(core) >= 0);
        REQUIRE(status(core).client_alive);
        caliper_core_frame(core);
        std::this_thread::yield();
    }
    const auto first_reply = first_ping.get();
    REQUIRE(first_reply.has_value());
    const uint32_t first = *first_reply;
    CHECK_FALSE(caliper_live_rtt_ms(core).has_value());

    p.call([&](FakeProducer& f) {
        f.send(wire::Pong{first + 1});
        const float value = 1.0f;
        f.series.push_back(value);
        wire::Series series;
        series.sub = f.sub_of.at("loss");
        series.view = "loss";
        series.total = 1;
        series.stamp_ns = 1000;   // A producer clock with a different origin.
        series.values = wire::Section::make("values", CALIPER_NET_DTYPE_F32, {1}, &value, sizeof value);
        f.send(series);
    });
    REQUIRE(p.fence(1));
    caliper_core_live_poll(core);
    caliper_core_frame(core);
    CHECK(view_status(core, "loss").updates == 1);
    CHECK_FALSE(caliper_live_rtt_ms(core).has_value());
    CHECK(view_info(core, "loss").updates == 1);
    CHECK(view_info(core, "loss").stamp_ns == 0);
    CHECK(view_info(core, "loss").latency_ms == 0.0);
    CHECK(view_status(core, "loss").latency_ms_last == 0.0);
    const auto st = status(core);
    CHECK(st.latency_samples == 0);
    CHECK(st.latency_ms_median == 0.0);
    CHECK(st.latency_ms_p95 == 0.0);
    CHECK(st.latency_ms_max == 0.0);
    CHECK(caliper_core_live_window_latencies(core, nullptr, nullptr, 0) == 0);

    p.call([&](FakeProducer& f) { f.send(wire::Pong{first}); });
    REQUIRE(p.fence(1));
    const auto sample = caliper_live_rtt_ms(core);
    REQUIRE(sample.has_value());
    p.call([&](FakeProducer& f) { f.send(wire::Pong{first}); });
    REQUIRE(p.fence(1));
    CHECK(caliper_live_rtt_ms(core) == sample);

    auto reconnected_ping = p.next_ping(2);
    REQUIRE(p.call([](FakeProducer& f) {
        if (!f.conn) return false;
        f.close(CALIPER_NET_CLOSE_GOING_AWAY);
        return true;
    }));
    // The peer can settle the wait once it sees the second request. Until
    // then, the viewer may report the deliberate close or a new failure.
    const std::string expected_close = "disconnected (code " + std::to_string(CALIPER_NET_CLOSE_GOING_AWAY) +
                                       "); reconnecting";
    while (reconnected_ping.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        REQUIRE(caliper_core_live_poll(core) >= 0);
        const std::string problem = net->problem();
        REQUIRE_MESSAGE((problem.empty() || problem == expected_close), problem);
        std::this_thread::yield();
    }
    const auto next_reply = reconnected_ping.get();
    REQUIRE(next_reply.has_value());
    const uint32_t next = *next_reply;
    CHECK(next != first);
    CHECK_FALSE(caliper_live_rtt_ms(core).has_value());
    p.call([&](FakeProducer& f) { f.send(wire::Pong{first}); });
    REQUIRE(p.fence(2));
    CHECK_FALSE(caliper_live_rtt_ms(core).has_value());
    p.call([&](FakeProducer& f) { f.send(wire::Pong{next}); });
    REQUIRE(p.fence(2));
    CHECK(caliper_live_rtt_ms(core).has_value());
    caliper_core_live_detach(core);
    CHECK_FALSE(caliper_live_rtt_ms(core).has_value());
}

TEST_CASE("live/net: after a dropped connection the stream reconnects; views and the series continue") {
    std::string no_gpu;
    CaliperCore* core = net_core(64, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == 5; }));
    const std::vector<float> first = {1, 2, 3, 4, 5};
    p.call([&](FakeProducer& f) {
        f.append(first);
        f.heatmap(ramp(8, 4, 1.0f), 4, 8, 0, 0.0, 1.0, CALIPER_NET_SNAP_RAW);
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return values(core, "loss").size() == 5 && view_status(core, "heat").updates == 1; }));

    // The connection drops without a goodbye; the producer keeps appending.
    p.call([](FakeProducer& f) {
        f.close(CALIPER_NET_CLOSE_GOING_AWAY);
        f.series.insert(f.series.end(), {6, 7, 8});
        return 0;
    });
    // The viewer is without a producer only until it connects again (its first wait is 250 ms), thus
    // a slow frame can miss that state. The second HELLO is the lasting proof of the new connection.
    REQUIRE(poll_until(core, [&] {
        return p.call([](FakeProducer& f) { return f.hellos == 2 && f.sub_of.size() == 5; }) &&
               status(core).client_alive == 1;
    }));
    // The backfill of the new subscription overlaps what the view holds and adds what it missed.
    REQUIRE(poll_until(core, [&] { return values(core, "loss").size() == 8; }));
    CHECK(values(core, "loss") == std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8});
    // Same session: the views kept their identity (no rebuild) and update again.
    CHECK(status(core).views == 5);
    CHECK(caliper_core_live_view_count(core) == 2);   // the two that received data
    p.call([&](FakeProducer& f) {
        f.heatmap(ramp(8, 4, 0.5f), 4, 8, 0, 0.0, 1.0, CALIPER_NET_SNAP_RAW);
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return view_status(core, "heat").updates == 2; }));
    CHECK(view_info(core, "heat").creates == 1);
    CHECK(readback(core, "heat", 8, 4) == map_ref(ramp(8, 4, 0.5f), 8, 4, 0, 0.0f, 1.0f));
    guard.close();
}

// Protocol 3.1: the native source announces `controls` and `selection`. A
// script's CONTROLS, its CONTROL_REPLYs and SELECTIONs reach the page's
// RunControls (live_controls.h), and its requests reach the script. The 3.1
// golden frames, sent at any moment, never disturb the stream.
TEST_CASE("live/net: the native source announces controls and selection, and a script's controls reach the page") {
    std::string no_gpu;
    CaliperCore* core = net_core(64, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.welcome_caps = {CALIPER_NET_CAP_EVENTS, CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_SELECTION};
    p.welcome_control = true;
    p.script31 = true;
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    caliper_live::RunControls* rc = caliper_live_controls(core);
    REQUIRE(rc != nullptr);
    REQUIRE(poll_until(core, [&] { return rc->have() && rc->state().run_state == "running"; }));
    CHECK(p.call([](FakeProducer& f) { return f.hello_caps; }) ==
          std::vector<std::string>{CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_SELECTION, CALIPER_NET_CAP_SCENES,
                                   CALIPER_NET_CAP_PROGRAMS, CALIPER_NET_CAP_INTERVENTIONS,
                                   CALIPER_NET_CAP_INTERPRETATION, CALIPER_NET_CAP_TEXT_PARAMS,
                                   CALIPER_NET_CAP_TIMELINES, CALIPER_NET_CAP_RESOURCES, CALIPER_NET_CAP_SCENE_PIECES,
                                   CALIPER_NET_CAP_FINISHED_RUNS});
    CHECK(rc->access().allowed);
    CHECK(rc->why_not(CALIPER_NET_OP_PAUSE).empty());
    REQUIRE(rc->state().params.size() == 1);
    CHECK(rc->state().params[0].name == "lr");
    CHECK(rc->state().params[0].log);
    CHECK(rc->state().params[0].max == doctest::Approx(0.1));
    REQUIRE(rc->state().actions.size() == 1);
    CHECK(rc->state().has_step);
    CHECK(rc->state().step == 7);

    // Pause, then a value above the range (clamped), then an action.
    CHECK(rc->pause());
    REQUIRE(poll_until(core, [&] { return rc->state().run_state == "paused"; }));
    CHECK(rc->set("lr", Json(0.5)));
    CHECK(rc->param_waiting(rc->state().params[0]));
    REQUIRE(poll_until(core, [&] { return !rc->param_waiting(rc->state().params[0]); }));
    CHECK(rc->state().params[0].value.as_double() == doctest::Approx(0.1));
    CHECK(rc->run("save"));
    CHECK(rc->action_busy(rc->state().actions[0]));
    REQUIRE(poll_until(core, [&] { return rc->action_result("save") != nullptr; }));
    CHECK(rc->action_result("save")->text == "saved checkpoint 1");
    CHECK_FALSE(rc->action_result("save")->error);
    CHECK_FALSE(rc->action_busy(rc->state().actions[0]));
    // A refusal is shown and changes nothing.
    CHECK(rc->set("lr", Json("fast")));
    REQUIRE(poll_until(core, [&] { return !rc->notice().text.empty(); }));
    CHECK(rc->notice().text.find("bad_value") != std::string::npos);
    CHECK(rc->state().params[0].value.as_double() == doctest::Approx(0.1));
    const auto in = p.call([](FakeProducer& f) { return f.controls_in; });
    REQUIRE(in.size() == 4);
    CHECK(in[0].op == "pause");
    CHECK(in[1].op == "set");
    CHECK(in[1].value.as_double() == doctest::Approx(0.5));
    CHECK(in[2].op == "run");
    CHECK(*in[2].name == "save");
    CHECK(in[0].request_id != in[1].request_id);

    // The golden frames of 3.1 at any moment: tolerated, the views keep drawing.
    p.call([](FakeProducer& f) {
        for (const char* name : {"controls", "control_reply_queued", "selection", "selection_clear"}) {
            std::ifstream in(std::string(CALIPER_TEST_SOURCE_ROOT) + "/tests/fixtures/wire_v3/v3_1/" + name + ".bin",
                             std::ios::binary);
            f.send_raw(std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
        }
        f.heatmap(ramp(8, 4, 1.0f), 4, 8, 0, 0.0, 1.0, CALIPER_NET_SNAP_RAW);
        return 0;
    });
    // The one heatmap above is the only snapshot of this test.
    REQUIRE(poll_until(core, [&] { return view_status(core, "heat").updates == 1; }));
    REQUIRE(viewer_caught_up(p));   // an ERROR or a close for any frame above would be in by now
    caliper_core_live_poll(core);
    CHECK(status(core).client_alive == 1);
    CHECK(p.call([](FakeProducer& f) { return f.errors.empty() && f.closes.empty() && f.hellos == 1; }));
    CHECK(readback(core, "heat", 8, 4) == map_ref(ramp(8, 4, 1.0f), 8, 4, 0, 0.0f, 1.0f));
    guard.close();
}

// Who may control: a server that does not let this viewer control (WELCOME's
// `control` false, as a hub without --allow-control) or a script without
// `controls` leaves every control off with the reason, and nothing is sent.
TEST_CASE("live/net: without WELCOME's control, or without the script's controls, the page sends no control") {
    std::string no_gpu;
    CaliperCore* core = net_core(64, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    {
        FakeProducer p;
        p.welcome_caps = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_SELECTION};
        p.welcome_control = false;
        p.script31 = true;
        p.start();
        REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
        caliper_live::RunControls* rc = caliper_live_controls(core);
        REQUIRE(poll_until(core, [&] { return rc->have(); }));
        CHECK_FALSE(rc->access().allowed);
        CHECK(rc->why_not(CALIPER_NET_OP_PAUSE).find("--allow-control") != std::string::npos);
        CHECK_FALSE(rc->pause());
        CHECK_FALSE(rc->set("lr", Json(0.01)));
        CHECK(rc->notice().text.find("pause") == std::string::npos);   // the last refusal is the set
        CHECK(rc->notice().text.find("set lr") != std::string::npos);
        poll_until(core, [] { return false; }, 200);
        CHECK(p.call([](FakeProducer& f) { return f.controls_in.size(); }) == 0);
        caliper_core_live_detach(core);
    }
    {
        FakeProducer p;   // a 3.1 server whose script registered no controls
        p.welcome_caps = {CALIPER_NET_CAP_SELECTION};
        p.welcome_control = true;
        p.start();
        REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
        caliper_live::RunControls* rc = caliper_live_controls(core);
        REQUIRE(rc != nullptr);
        REQUIRE(poll_until(core, [&] { return view_status(core, "heat").name[0] != 0; }));
        CHECK_FALSE(rc->have());
        CHECK(rc->why_not(CALIPER_NET_OP_SET).find("server takes no controls") != std::string::npos);
        CHECK_FALSE(rc->step());
        poll_until(core, [] { return false; }, 100);
        CHECK(p.call([](FakeProducer& f) { return f.controls_in.size(); }) == 0);
    }
    guard.close();
}

// A data view request goes out on the view's own subscription from the frame
// thread without waiting, and the producer's resolved form is kept with the
// view's offer from VIEWS (what a data view picker reads).
TEST_CASE("live/net: request_data_view sends VIEW_REQUEST on the view's subscription; the resolved form is kept") {
    std::string no_gpu;
    CaliperCore* core = net_core(64, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == 5; }));
    caliper_live::Source* src = caliper_live_stream(core);
    REQUIRE(src != nullptr);
    const uint64_t key = caliper_live_view_key(core, "heat");
    REQUIRE(key != 0);
    CHECK(caliper_live_view_key(core, "nope") == 0);
    std::string err;
    CHECK_FALSE(src->request_data_view(key, "[1]", &err));
    CHECK(err.find("JSON object") != std::string::npos);
    CHECK_FALSE(src->request_data_view(key + 999, "{}", &err));
    REQUIRE(src->request_data_view(key, R"({"index":{"rows":[0,2]}})", &err));
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.view_requests.size(); }) == 1; }));
    const auto vr = p.call([](FakeProducer& f) { return f.view_requests[0]; });
    CHECK(vr.view == "heat");
    CHECK(vr.sub == p.call([](FakeProducer& f) { return f.sub_of.at("heat"); }));
    CHECK(vr.data_view.find("index")->find("rows")->size() == 2);
    Json resolved, offer;
    REQUIRE(poll_until(core, [&] {
        return src->data_view_of(key, &resolved, &offer) && resolved.is_object() && resolved.has("index");
    }));
    CHECK(resolved.find("source")->as_string() == "src");
    CHECK(offer.find("name")->as_string() == "heat");
    CHECK(offer.find("sources")->at(0).find("dims")->size() == 2);
    guard.close();
}

// Linked selection: a select event of a view whose axis indexes an item space
// carries `space` and `items` (wire protocol 3.1, "Selecting"): the source rows
// of a heatmap, the row ids of points, the steps of a series; a clear clears
// the space. The script's SELECTION then reaches the page with its details.
TEST_CASE("live/net: a select event names its item space and items, and the SELECTION comes back with details") {
    std::string no_gpu;
    CaliperCore* core = net_core(96, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.welcome_caps = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_SELECTION};
    p.welcome_control = false;   // a selection is not a control
    p.script31 = true;
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    caliper_live::RunControls* rc = caliper_live_controls(core);
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == 5; }));
    p.call([](FakeProducer& f) {
        f.heatmap(ramp(8, 4, 1.0f), 4, 8, 0, 0.0, 1.0, CALIPER_NET_SNAP_RAW);
        return 0;
    });
    // The one heatmap above is the only snapshot of this test.
    REQUIRE(poll_until(core, [&] { return view_status(core, "heat").updates == 1; }));
    // The item axes the views declared.
    REQUIRE(poll_until(core, [&] { return rc->item_axes().size() == 3; }));

    // Events as the view layer reports them, through the core's event sink.
    auto emit = [&](const char* view, const char* detail) {
        caliper_live_views::LiveEvent e;
        e.view = view;
        e.type = "select";
        e.detail = detail;
        REQUIRE(core->live_views);
        REQUIRE(core->live_views->events);
        core->live_views->events(e);
    };
    emit("heat", R"({"rows":[1,3],"cols":[0,8]})");
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.events.size(); }) == 1; }));
    REQUIRE(poll_until(core, [&] { return rc->details() != nullptr; }));
    const caliper_live::LinkedSelection* d = rc->details();
    CHECK(d->space == "samples");
    CHECK(d->view == "heat");
    CHECK(d->items == std::vector<uint64_t>{1, 2});
    CHECK(d->details.find("fields")->size() == 2);
    CHECK(d->details.find("values")->at(1).at(1).as_string() == "sample 2");

    emit("pts", R"({"indices":[0,1,2],"row_ids":[4,2,4]})");
    emit("loss", R"({"steps":[2,5]})");
    emit("hist", R"({"range":[0.0,1.0]})");   // no item space: unchanged
    emit("heat", "{}");                        // clears "samples"
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.events.size(); }) == 5; }));
    const auto ev = p.call([](FakeProducer& f) { return f.events; });
    auto items_of = [](const wire::Event& e) {
        std::vector<uint64_t> v;
        if (const Json* it = e.detail.find("items"))
            for (const Json& x : it->items()) v.push_back((uint64_t)x.as_double());
        return v;
    };
    CHECK(ev[0].detail.find("space")->as_string() == "samples");
    CHECK(ev[0].sub.has_value());
    CHECK(ev[0].data_view.is_object());
    CHECK(ev[1].detail.find("space")->as_string() == "samples");
    CHECK(items_of(ev[1]) == std::vector<uint64_t>{2, 4});
    CHECK(ev[1].detail.find("row_ids")->size() == 3);   // the view layer's keys stay
    CHECK(ev[2].detail.find("space")->as_string() == "step");
    CHECK(items_of(ev[2]) == std::vector<uint64_t>{2, 3, 4});
    CHECK(ev[3].detail.find("space") == nullptr);
    CHECK(ev[4].detail.find("space")->as_string() == "samples");
    CHECK(ev[4].detail.find("items")->size() == 0);
    REQUIRE(poll_until(core, [&] {
        for (const auto& s : rc->selections())
            if (s.space == "step" && s.items.size() == 3) return true;
        return false;
    }));
    // "samples" was cleared last; its details go with it.
    REQUIRE(poll_until(core, [&] {
        for (const auto& s : rc->selections())
            if (s.space == "samples") return s.items.empty();
        return false;
    }));
    CHECK(rc->details() == nullptr);
    guard.close();
}

TEST_CASE("live/net: a bad frame closes with the decoder's code, a bad message is answered with ERROR") {
    std::string no_gpu;
    LogLines log;
    CaliperCore* core = net_core(64, 64, &no_gpu, &log);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer p;
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == 5; }));

    // A snapshot without its data section: well formed, invalid -> ERROR bad_request.
    p.call([](FakeProducer& f) {
        Json meta = Json::object();
        meta.set("sub", f.sub_of.at("heat"));
        meta.set("view", "heat");
        meta.set("seq", 1);
        meta.set("stamp_ns", 1);
        meta.set("kind", 1);
        meta.set("data_view", Json::object());
        std::vector<uint8_t> b;
        wire::encode_frame(CALIPER_NET_MSG_SNAPSHOT, meta, {}, &b);
        f.send_raw(b);
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.errors.size(); }) == 1; }));
    CHECK(p.call([](FakeProducer& f) { return f.errors[0]; }) == CALIPER_NET_ERR_BAD_REQUEST);
    CHECK(status(core).client_alive == 1);   // the connection stays

    // A frame with another major version: the viewer closes with 4001 and
    // does not come back (the server speaks another protocol).
    p.call([](FakeProducer& f) {
        std::vector<uint8_t> b;
        wire::encode(wire::Ping{1}, &b);
        b[4] = 4;
        f.send_raw(b);
        return 0;
    });
    REQUIRE(poll_until(core, [&] {
        return p.call([](FakeProducer& f) { return !f.closes.empty(); });
    }));
    CHECK(p.call([](FakeProducer& f) { return f.closes.back(); }) == CALIPER_NET_CLOSE_UNSUPPORTED_MAJOR);
    REQUIRE(poll_until(core, [&] { return status(core).client_alive == 0; }));
    // The source gave up for good: it says why, and its thread then ends
    // without another attempt, whatever its back-off.
    REQUIRE(poll_until(core, [&] { return log.has("live: the server speaks another major version of the protocol"); }));
    const auto* net = dynamic_cast<const caliper_live::NetSource*>(caliper_live_stream(core));
    REQUIRE(net);
    CHECK(net->attachment_state() == caliper_live::NetSource::AttachmentState::ended);
    CHECK(p.call([](FakeProducer& f) { return f.hellos; }) == 1);   // no reconnect

    // A text message closes with 1003.
    caliper_core_live_detach(core);
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    p.call([](FakeProducer& f) {
        f.send_raw({'h', 'i'}, /*binary=*/false);
        return 0;
    });
    REQUIRE(poll_until(core, [&] {
        return p.call([](FakeProducer& f) { return f.closes.size() >= 2; });
    }));
    CHECK(p.call([](FakeProducer& f) { return f.closes.back(); }) == CALIPER_NET_CLOSE_UNSUPPORTED_DATA);
    guard.close();
}

TEST_CASE("live/app: Attachment::attach_url through a hosted core, as the Caliper app attaches") {
    caliper_host::core_create_ui_context();
    std::unique_ptr<caliper_host::HostRenderer> renderer = caliper_host::make_metal_renderer();
    const bool ok = !caliper_test::force_no_gpu() && renderer &&
                    renderer->canvas_init(nullptr, caliper_host::HostRenderer::CANVAS_OFFSCREEN, 320, 240);
    caliper_host::services_set_renderer(renderer.get());
    struct Cleanup {
        std::unique_ptr<caliper_host::HostRenderer>& r;
        ~Cleanup() {
            caliper_host::services_set_renderer(nullptr);
            if (r) r->canvas_shutdown();
            r.reset();
            caliper_host::core_destroy_ui_context();
        }
    } cleanup{renderer};
    if (!ok) CALIPER_SKIP_NO_GPU("no Metal device for the host's offscreen canvas");

    FakeProducer p;
    p.start();
    caliper_live::Attachment a;
    std::string err;
    CHECK_FALSE(a.attach_url(renderer.get(), "ws://127.0.0.1:" + std::to_string(p.port()) +
                                                 "/v3/stream?token=wrong-token-0123456789abc", &err));
    CHECK(err.find("403") != std::string::npos);
    CHECK_FALSE(a.attached());
    REQUIRE_MESSAGE(a.attach_url(renderer.get(), p.url(), &err), err);
    CHECK(a.status().attached);
    CHECK(a.status().session == "clp-test-4242");
    CHECK(a.status().script == "fake_train.py");
    p.call([&](FakeProducer& f) {
        f.append({3.0f, 2.0f, 1.0f});
        return 0;
    });
    bool got = false;
    for (int i = 0; i < 2000 && !got; ++i) {
        a.poll();
        ImGuiIO& io = ImGui::GetIO();
        io.DisplayFramebufferScale = ImVec2(1.0f, 1.0f);
        io.DisplaySize = ImVec2(320.0f, 240.0f);
        io.DeltaTime = 1.0f / 60.0f;
        renderer->canvas_new_frame();
        a.draw(0.0f, 0.0f, 320.0f, 240.0f, 1.0f);
        renderer->canvas_render();
        got = values(a.core(), "loss") == std::vector<float>{3.0f, 2.0f, 1.0f};
        if (!got) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(got);
    CHECK(a.status().views == 5);
    a.detach();
    CHECK_FALSE(a.attached());
}

// The run bar as the app draws it, driven by real ImGui input (live_ui_driver.h):
// clicks on Pause and on an action, a typed parameter value and a shift-drag
// across a heatmap reach the script, and the bar shows what the script echoes.
// Then, against a server that refuses controls, the same clicks send nothing
// while a selection still goes out.
namespace {
struct HostFrame {
    std::unique_ptr<caliper_host::HostRenderer> renderer;
    bool ok = false;
    HostFrame() {
        caliper_host::core_create_ui_context();
        renderer = caliper_host::make_metal_renderer();
        ok = !caliper_test::force_no_gpu() && renderer &&
             renderer->canvas_init(nullptr, caliper_host::HostRenderer::CANVAS_OFFSCREEN, 1000, 480);
        caliper_host::services_set_renderer(renderer.get());
    }
    ~HostFrame() {
        caliper_host::services_set_renderer(nullptr);
        if (renderer) renderer->canvas_shutdown();
        renderer.reset();
        caliper_host::core_destroy_ui_context();
    }
    // One frame of a live page: the run bar on top, the views below, the
    // shared selection over them. The driver's input goes in first.
    void frame(caliper_live::Attachment& a, caliper_live::UiDriver* driver) {
        a.poll();
        if (driver) driver->feed(a.core(), a.controls());
        ImGuiIO& io = ImGui::GetIO();
        io.DisplayFramebufferScale = ImVec2(1.0f, 1.0f);
        io.DisplaySize = ImVec2(1000.0f, 480.0f);
        io.DeltaTime = 1.0f / 60.0f;
        renderer->canvas_new_frame();
        const caliper_live::ControlsLook look;
        if (caliper_live::RunControls* rc = a.controls()) {
            ImGui::SetNextWindowPos(ImVec2(0, 0));
            ImGui::SetNextWindowSize(ImVec2(1000, 40));
            ImGui::Begin("##bar", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
            caliper_live::draw_run_bar(*rc, look, 980.0f);
            ImGui::End();
        }
        a.draw(0.0f, 44.0f, 1000.0f, 436.0f, 1.0f);
        renderer->canvas_render();
    }
};
}  // namespace

TEST_CASE("live/app: clicks on the run bar and a shift-drag in a view reach the script; the bar shows its echo") {
    HostFrame host;
    if (!host.ok) CALIPER_SKIP_NO_GPU("no Metal device for the host's offscreen canvas");
    FakeProducer p;
    p.welcome_caps = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_SELECTION};
    p.welcome_control = true;
    p.script31 = true;
    p.start();
    caliper_live::Attachment a;
    std::string err;
    REQUIRE_MESSAGE(a.attach_url(host.renderer.get(), p.url(), &err), err);
    REQUIRE(a.controls() != nullptr);
    // The heatmap's rows index "samples"; it needs pixels to be selected in.
    // The fake script's CONTROLS carry step 7, the step of its last change: the
    // bar names it only once the run is paused there.
    caliper_live::UiDriver driver("state running; bar running; click pause; state paused; bar paused; "
                                  "set lr 0.02; wait 5; click action:save; wait 5; select heat; wait 5");
    bool sent_heat = false;
    std::vector<std::string> steps;
    for (int i = 0; i < 3000 && !driver.done(); ++i) {
        if (!sent_heat && p.call([](FakeProducer& f) { return f.sub_of.count("heat"); })) {
            p.call([](FakeProducer& f) {
                f.heatmap(ramp(8, 4, 1.0f), 4, 8, 0, 0.0, 1.0, 0);   // with chrome: RAW views take no gestures
                return 0;
            });
            sent_heat = true;
        }
        host.frame(a, &driver);
        for (auto& line : driver.take_log()) steps.push_back(line);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    INFO("driver: " << driver.error());
    for (const auto& s : steps) INFO(s);
    REQUIRE(driver.done());
    REQUIRE(driver.error().empty());
    CHECK(std::find(steps.begin(), steps.end(), "bar shows 'running'") != steps.end());
    CHECK(std::find(steps.begin(), steps.end(), "bar shows 'paused at step 7'") != steps.end());
    caliper_live::RunControls* rc = a.controls();
    // Let the last echoes arrive.
    const auto echoes_by = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!(rc->details() && rc->action_result("save")) && std::chrono::steady_clock::now() < echoes_by) {
        host.frame(a, nullptr);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    REQUIRE(rc->details());
    REQUIRE(rc->action_result("save"));
    const auto in = p.call([](FakeProducer& f) { return f.controls_in; });
    REQUIRE(in.size() == 3);
    CHECK(in[0].op == "pause");
    CHECK(in[1].op == "set");
    CHECK(*in[1].name == "lr");
    CHECK(in[1].value.as_double() == doctest::Approx(0.02));
    CHECK(in[2].op == "run");
    CHECK(*in[2].name == "save");
    // The echo: paused, the value confirmed, the action's result.
    CHECK(rc->state().run_state == "paused");
    CHECK(rc->state().params[0].value.as_double() == doctest::Approx(0.02));
    CHECK_FALSE(rc->param_waiting(rc->state().params[0]));
    REQUIRE(rc->action_result("save") != nullptr);
    CHECK(rc->action_result("save")->text == "saved checkpoint 1");
    // The shift-drag selected the top rows of "heat" in source indices.
    const auto ev = p.call([](FakeProducer& f) { return f.events; });
    const wire::Event* sel = nullptr;
    for (const auto& e : ev)
        if (e.type == "select" && e.view == "heat") sel = &e;
    REQUIRE(sel != nullptr);
    CHECK(sel->detail.find("space")->as_string() == "samples");
    REQUIRE(sel->detail.find("items")->size() >= 1);
    CHECK(sel->detail.find("items")->at(0).as_double() == 0.0);
    REQUIRE(rc->details() != nullptr);
    CHECK(rc->details()->space == "samples");
    CHECK(rc->details()->view == "heat");
    a.detach();
}

namespace {
// Three points on the x axis of the scene view "world", a tenth of a unit wide, the middle one at the
// bounds' centre, which the fitted orbit puts at the picture's centre; the producer sampled them, every
// tenth of 30 units.
constexpr double kDiscRadius = 0.12;   // the radius of each point's disc

void send_three_points(FakeProducer& p) {
    const std::vector<float> pos = {-1, 0, 0, 0, 0, 0, 1, 0, 0};
    p.call([&](FakeProducer& f) {
        wire::SceneClear reset;
        reset.sub = f.sub_of.at("world");
        reset.view = "world";
        reset.seq = ++f.seq;
        reset.reset = true;
        reset.state = true;
        f.send(reset);
        wire::SceneUpdate u = f.scene_update("cloud", CALIPER_NET_PART_POINTS, pos, false);
        u.params.set("radius", Json(kDiscRadius));
        u.items = std::string("units");
        Json ax = Json::object();
        ax.set("dim", "unit");
        ax.set("start", 0);
        ax.set("step", 1);
        ax.set("count", 30);
        ax.set("size", 3);
        Json axes = Json::array();
        axes.push(ax);
        u.axes = axes;
        f.send(u);
        return 0;
    });
}
}  // namespace

// A scene view picks, hovers and selects through ImGui's input queue: a click on the point at the
// picture's centre reaches the script as a pick with its entity, index, row id through the batch's
// payload axes and world position; resting the pointer there sends a hover; a shift+alt drag around it
// selects it, with the batch's item space; the producer shares that selection back, and a selection of
// the same space from elsewhere highlights the batch's matching points.
TEST_CASE("live/app: a scene view's picks, hovers and selections reach the script, and linked selections highlight") {
    HostFrame host;
    if (!host.ok) CALIPER_SKIP_NO_GPU("no Metal device for the host's offscreen canvas");
    FakeProducer p;
    p.welcome_caps = {CALIPER_NET_CAP_SELECTION};
    p.script31 = true;
    p.add_scene();
    p.start();
    caliper_live::Attachment a;
    std::string err;
    REQUIRE_MESSAGE(a.attach_url(host.renderer.get(), p.url(), &err), err);
    auto frames_until = [&](const std::function<bool()>& done, caliper_live::UiDriver* d = nullptr) {
        for (int i = 0; i < 3000; ++i) {
            host.frame(a, d);
            if (done()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };
    REQUIRE(frames_until([&] { return p.call([](FakeProducer& f) { return f.sub_of.count("world"); }) == 1; }));
    send_three_points(p);
    caliper_live_views::SceneView* sv = nullptr;
    REQUIRE(frames_until([&] {
        sv = caliper_live_views::scene_view(a.core(), "world");
        return sv && sv->counts().batches == 1 && sv->has_target();
    }));
    caliper_live::UiDriver driver("hover world 0.5 0.5; wait 10; pick world 0.5 0.5; wait 10; rect world 0.4 0.4 0.6 0.6; wait 10");
    std::vector<std::string> steps;
    REQUIRE(frames_until([&] {
        for (auto& line : driver.take_log()) steps.push_back(line);
        return driver.done();
    }, &driver));
    for (const auto& st : steps) INFO(st);
    REQUIRE(driver.error().empty());
    auto event = [&](const char* type) {
        const auto ev = p.call([](FakeProducer& f) { return f.events; });
        for (const auto& e : ev)
            if (e.type == type && e.view == "world") return std::optional<wire::Event>(e);
        return std::optional<wire::Event>();
    };
    REQUIRE(frames_until([&] { return event("hover") && event("pick") && event("select"); }));
    // The hover and the pick: the middle point, index 1, source row 10 through the axes.
    for (const char* type : {"hover", "pick"}) {
        CAPTURE(type);
        const wire::Event e = *event(type);
        CHECK(e.detail.find("entity")->as_string() == "cloud");
        CHECK(e.detail.find("primitive")->as_string() == "points");
        CHECK(e.detail.find("index")->as_double() == 1.0);
        CHECK(e.detail.find("row_id")->as_double() == 10.0);
        REQUIRE(e.detail.find("position"));
        const Json& at = *e.detail.find("position");
        // The disc's centre is at the origin; the hit lies on the disc, facing the camera.
        CHECK(std::hypot(at.at(0).as_double(), at.at(1).as_double(), at.at(2).as_double()) <= kDiscRadius);
    }
    // The rectangle selected the middle point alone, with the batch's item space.
    const wire::Event sel = *event("select");
    const Json& ents = *sel.detail.find("entities");
    REQUIRE(ents.size() == 1);
    CHECK(ents.at(0).find("entity")->as_string() == "cloud");
    CHECK(ents.at(0).find("indices")->size() == 1);
    CHECK(ents.at(0).find("indices")->at(0).as_double() == 1.0);
    CHECK(ents.at(0).find("row_ids")->at(0).as_double() == 10.0);
    CHECK(sel.detail.find("space")->as_string() == "units");
    CHECK(sel.detail.find("items")->at(0).as_double() == 10.0);
    CHECK(sv->selected_count() == 1);
    REQUIRE(frames_until([&] { return sv->highlighted() == 1; }));
    // A selection of the same space from another view: units 0 and 20, the outer points, highlight
    // beside the view's own.
    p.call([&](FakeProducer& f) {
        wire::Selection other;
        other.space = "units";
        other.view = "table";
        other.items.push(Json(0));
        other.items.push(Json(20));
        f.send(other);
        return 0;
    });
    REQUIRE(frames_until([&] { return sv->highlighted() == 3; }));
    // The pointer at rest leaves the frame and completed pick unchanged.
    REQUIRE(frames_until([&] { return !sv->pick_pending(); }));
    const uint64_t frame = sv->generation();
    for (int i = 0; i < 20; ++i) host.frame(a, nullptr);
    CHECK(sv->generation() == frame);
    CHECK_FALSE(sv->pick_pending());
    a.detach();
}

// A scene view's camera follows the pointer from the first point of motion after a press
// (live/camera_drag.h), so a drag of a point a frame moves the camera on its first frame of motion
// and as far as the pointer went. A click, and a press that wobbles one point before its release,
// pick and put the camera back exactly; a drag that goes 30 points out and comes back within a
// point stays a drag.
namespace {
// The numbers of the view's orbit: target x, y, z, distance, azimuth and elevation.
std::vector<double> orbit_numbers(const caliper_live_views::SceneView& sv) {
    const caliper_scene::Orbit* o = std::get_if<caliper_scene::Orbit>(&sv.camera());
    if (!o) return {};
    return {o->target[0], o->target[1], o->target[2], o->distance, o->azimuth, o->elevation};
}
double camera_distance(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0;
    for (size_t k = 0; k < a.size() && k < b.size(); ++k) d += (a[k] - b[k]) * (a[k] - b[k]);
    return std::sqrt(d);
}
}  // namespace

TEST_CASE("live/app: a scene view's slow orbit and pans move the camera on their first frame of motion by the "
          "pointer's whole way; a click and a press that wobbles one point pick and put the camera back") {
    HostFrame host;
    if (!host.ok) CALIPER_SKIP_NO_GPU("no Metal device for the host's offscreen canvas");
    FakeProducer p;
    p.welcome_caps = {CALIPER_NET_CAP_SELECTION};
    p.script31 = true;
    p.add_scene();
    p.start();
    caliper_live::Attachment a;
    std::string err;
    REQUIRE_MESSAGE(a.attach_url(host.renderer.get(), p.url(), &err), err);
    auto frames_until = [&](const std::function<bool()>& done) {
        for (int i = 0; i < 3000; ++i) {
            host.frame(a, nullptr);
            if (done()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };
    REQUIRE(frames_until([&] { return p.call([](FakeProducer& f) { return f.sub_of.count("world"); }) == 1; }));
    send_three_points(p);
    caliper_live_views::SceneView* sv = nullptr;
    REQUIRE(frames_until([&] {
        sv = caliper_live_views::scene_view(a.core(), "world");
        return sv && sv->counts().batches == 1 && sv->has_target();
    }));
    const caliper_live_views::View* v = caliper_live_views::find(a.core(), "world");
    REQUIRE(v != nullptr);
    REQUIRE(v->geo_valid);
    const float cx = std::round(v->geo_area[0] + 0.5f * v->geo_area[2]);
    const float cy = std::round(v->geo_area[1] + 0.5f * v->geo_area[3]);
    const float view_h = v->geo_area[3];
    REQUIRE(!orbit_numbers(*sv).empty());
    ImGuiIO& io = ImGui::GetIO();
    auto frame = [&] { host.frame(a, nullptr); };

    // A click, then a press that moves one point before its release: each picks the middle point at the
    // picture's centre and leaves the camera.
    auto picks = [&] {
        int n = 0;
        for (const wire::Event& e : p.call([](FakeProducer& f) { return f.events; }))
            if (e.type == "pick" && e.view == "world") ++n;
        return n;
    };
    for (const int moved : {0, 1}) {
        CAPTURE(moved);
        const int before = picks();
        io.AddMousePosEvent(cx, cy);
        frame();
        const std::vector<double> cam = orbit_numbers(*sv);
        io.AddMouseButtonEvent(0, true);
        frame();
        if (moved) {
            io.AddMousePosEvent(cx + 1.0f, cy);
            frame();
            CHECK(orbit_numbers(*sv) != cam);   // the wobble turned the camera on its first point
        }
        io.AddMouseButtonEvent(0, false);
        frame();
        CHECK(orbit_numbers(*sv) == cam);   // and the click put it back exactly
        CHECK(frames_until([&] { return picks() == before + 1; }));
        // Past the double-click time, so that the next press is a click of its own.
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        for (int k = 0; k < 40; ++k) frame();
    }

    // A drag with each button from the centre, one point to the right each frame.
    constexpr int kMoves = 30;
    for (const int button : {0, 1, 2}) {
        CAPTURE(button);
        io.AddMousePosEvent(cx, cy);
        frame();
        const caliper_scene::ViewCamera before = sv->camera();
        io.AddMouseButtonEvent(button, true);
        frame();
        std::vector<std::vector<double>> cams = {orbit_numbers(*sv)};
        for (int k = 1; k <= kMoves; ++k) {
            io.AddMousePosEvent(cx + float(k), cy);
            frame();
            cams.push_back(orbit_numbers(*sv));
        }
        io.AddMouseButtonEvent(button, false);
        frame();
        int first = 0;
        std::vector<double> steps;
        for (int k = 1; k <= kMoves; ++k) {
            const double d = camera_distance(cams[size_t(k)], cams[size_t(k) - 1]);
            if (d > 0 && !first) first = k;
            if (d > 0) steps.push_back(d);
        }
        MESSAGE("button " << button << ": the camera first moved " << first - 1 << " frames after the first move");
        CHECK(first == 1);
        REQUIRE(steps.size() == std::size_t(kMoves));
        // camera_drag.h moves the camera from the first point of motion with no
        // dead-zone threshold; every 1-point step equals the analytic orbit/pan step
        // within float64 round-off.
        const double want_step = button == 0
            ? 0.01
            : 2.0 * std::get<caliper_scene::Orbit>(before).distance *
                  std::tan(caliper_scene::kOrbitFovY * 0.5) / double(view_h);
        for (size_t k = 0; k < steps.size(); ++k) {
            CAPTURE(k);
            CHECK(std::fabs(steps[k] - want_step) <= 64.0 * DBL_EPSILON);
        }
        // The same drag with no tolerance: a step of one point at each move.
        const caliper_scene::ViewCamera after = sv->camera();
        sv->camera() = before;
        for (int k = 0; k < kMoves; ++k) {
            if (button == 0) sv->orbit(1.0f, 0.0f);
            else sv->pan(1.0f, 0.0f, view_h);
        }
        const std::vector<double> want = orbit_numbers(*sv);
        sv->camera() = after;
        REQUIRE(want.size() == 6);
        for (size_t k = 0; k < 6; ++k) {
            CAPTURE(k);
            CHECK(cams.back()[k] == want[k]);
        }
        CHECK(orbit_numbers(*sv) == cams.back());   // a drag: the release keeps the camera
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        for (int k = 0; k < 40; ++k) frame();
    }

    // A drag 30 points out and 29 back: a drag, which picks nothing and keeps its camera.
    const int picked = picks();
    io.AddMousePosEvent(cx, cy);
    frame();
    const std::vector<double> out_from = orbit_numbers(*sv);
    io.AddMouseButtonEvent(0, true);
    frame();
    for (int k = 1; k <= 30; ++k) {
        io.AddMousePosEvent(cx + float(k), cy);
        frame();
    }
    for (int k = 29; k >= 1; --k) {
        io.AddMousePosEvent(cx + float(k), cy);
        frame();
    }
    io.AddMouseButtonEvent(0, false);
    for (int k = 0; k < 20; ++k) frame();
    CHECK(picks() == picked);
    CHECK(orbit_numbers(*sv) != out_from);
    // 30 steps of +0.01 and 29 of -0.01 leave one point of orbit within float64 round-off.
    CHECK(orbit_numbers(*sv)[4] == doctest::Approx(out_from[4] + 0.01).epsilon(64.0 * DBL_EPSILON));   // one point of orbit
    a.detach();
}

// New data that reframes a live scene during a click stays: the click undoes only its own wobble,
// leaves moved() false and the view following its data. Before the first motion the view frames
// the new data at once; after it the wobble holds the framing until the release, which puts the
// camera of the press back and frames the new data in the same frame.
namespace {
// The scene's points cloud again, wider: an update without a reset, which grows the bounds.
void send_wider_cloud(FakeProducer& p, float half_width) {
    const std::vector<float> pos = {-half_width, 0, 0, 0, 0, 0, half_width, 0, 0};
    p.call([&](FakeProducer& f) {
        wire::SceneUpdate u = f.scene_update("cloud", CALIPER_NET_PART_POINTS, pos, false);
        u.params.set("radius", Json(0.12));
        f.send(u);
        return 0;
    });
}
}  // namespace

TEST_CASE("live/app: new data that reframes a live scene during a click stays, and the view keeps following its data; "
          "a starting camera that arrives during a click applies") {
    HostFrame host;
    if (!host.ok) CALIPER_SKIP_NO_GPU("no Metal device for the host's offscreen canvas");
    FakeProducer p;
    p.welcome_caps = {CALIPER_NET_CAP_SELECTION};
    p.script31 = true;
    p.add_scene();
    p.start();
    caliper_live::Attachment a;
    std::string err;
    REQUIRE_MESSAGE(a.attach_url(host.renderer.get(), p.url(), &err), err);
    auto frames_until = [&](const std::function<bool()>& done) {
        for (int i = 0; i < 3000; ++i) {
            host.frame(a, nullptr);
            if (done()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };
    REQUIRE(frames_until([&] { return p.call([](FakeProducer& f) { return f.sub_of.count("world"); }) == 1; }));
    send_three_points(p);
    caliper_live_views::SceneView* sv = nullptr;
    REQUIRE(frames_until([&] {
        sv = caliper_live_views::scene_view(a.core(), "world");
        return sv && sv->counts().batches == 1 && sv->has_target();
    }));
    REQUIRE_FALSE(sv->moved());
    const caliper_live_views::View* v = caliper_live_views::find(a.core(), "world");
    REQUIRE(v != nullptr);
    const float cx = std::round(v->geo_area[0] + 0.5f * v->geo_area[2]);
    const float cy = std::round(v->geo_area[1] + 0.5f * v->geo_area[3]);
    ImGuiIO& io = ImGui::GetIO();
    auto frame = [&] { host.frame(a, nullptr); };
    auto angles = [&] {
        const std::vector<double> n = orbit_numbers(*sv);
        return std::vector<double>{n[4], n[5]};
    };
    auto distance = [&] { return orbit_numbers(*sv)[3]; };
    float half_width = 1.0f;
    for (const bool before_motion : {true, false}) {
        CAPTURE(before_motion);
        io.AddMousePosEvent(cx, cy);
        frame();
        const std::vector<double> press_angles = angles();
        const double press_distance = distance();
        io.AddMouseButtonEvent(0, true);
        frame();
        if (!before_motion) {
            io.AddMousePosEvent(cx + 1.0f, cy);
            frame();
        }
        half_width *= 2.0f;
        send_wider_cloud(p, half_width);
        if (before_motion) {
            REQUIRE(frames_until([&] { return distance() > press_distance * 1.2; }));   // framed at once
            io.AddMousePosEvent(cx + 1.0f, cy);
            frame();
        } else {
            for (int k = 0; k < 20; ++k) frame();
            CHECK(distance() < press_distance * 1.2);   // the wobble holds the framing
        }
        CHECK(angles() != press_angles);
        io.AddMouseButtonEvent(0, false);
        frame();
        REQUIRE(frames_until([&] { return distance() > press_distance * 1.2; }));
        CHECK(angles() == press_angles);
        CHECK_FALSE(sv->moved());
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        for (int k = 0; k < 40; ++k) frame();
    }
    // The view still follows its data.
    const double followed = distance();
    send_wider_cloud(p, half_width * 2.0f);
    CHECK(frames_until([&] { return distance() > followed * 1.2; }));
    CHECK_FALSE(sv->moved());
    // A starting camera that arrives during a click applies: before the first motion at once, after
    // it at the release, which a view that the wobble left moved would not do.
    for (const bool before_motion : {true, false}) {
        CAPTURE(before_motion);
        caliper_scene::StartingCamera start;
        start.form = caliper_scene::StartingCamera::Form::Orbit;
        start.azimuth_deg = before_motion ? 30.0 : -40.0;
        start.elevation_deg = before_motion ? 20.0 : 35.0;
        io.AddMousePosEvent(cx, cy);
        frame();
        io.AddMouseButtonEvent(0, true);
        frame();
        if (before_motion) {
            sv->set_starting(start);
            frame();
        }
        io.AddMousePosEvent(cx + 1.0f, cy);
        frame();
        if (!before_motion) {
            sv->set_starting(start);
            frame();
        }
        io.AddMouseButtonEvent(0, false);
        frame();
        const std::vector<double> got = angles();
        // starting_camera() sets azimuth and elevation from the same double expression.
        CHECK(got[0] == *start.azimuth_deg * caliper_scene::kPi / 180.0);
        CHECK(got[1] == *start.elevation_deg * caliper_scene::kPi / 180.0);
        CHECK_FALSE(sv->moved());
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        for (int k = 0; k < 40; ++k) frame();
    }
    a.detach();
}

TEST_CASE("live/app: against a server that refuses controls the bar's clicks send nothing; a selection still goes") {
    HostFrame host;
    if (!host.ok) CALIPER_SKIP_NO_GPU("no Metal device for the host's offscreen canvas");
    FakeProducer p;
    p.welcome_caps = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_SELECTION};
    p.welcome_control = false;
    p.script31 = true;
    p.start();
    caliper_live::Attachment a;
    std::string err;
    REQUIRE_MESSAGE(a.attach_url(host.renderer.get(), p.url(), &err), err);
    caliper_live::UiDriver driver("state running; click pause; wait 10; click step; wait 10; "
                                  "click action:save; wait 10; select heat; wait 10");
    bool sent_heat = false;
    for (int i = 0; i < 3000 && !driver.done(); ++i) {
        if (!sent_heat && p.call([](FakeProducer& f) { return f.sub_of.count("heat"); })) {
            p.call([](FakeProducer& f) {
                f.heatmap(ramp(8, 4, 1.0f), 4, 8, 0, 0.0, 1.0, 0);   // with chrome: RAW views take no gestures
                return 0;
            });
            sent_heat = true;
        }
        host.frame(a, &driver);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    INFO("driver: " << driver.error());
    REQUIRE(driver.done());
    REQUIRE(driver.error().empty());
    caliper_live::RunControls* rc = a.controls();
    // The selection's details come back after the select event, so a control
    // sent before it would have reached the script by then.
    const auto details_by = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!rc->details() && std::chrono::steady_clock::now() < details_by) {
        host.frame(a, nullptr);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    REQUIRE(rc->details());
    CHECK(p.call([](FakeProducer& f) { return f.controls_in.size(); }) == 0);
    CHECK(rc->state().run_state == "running");
    CHECK(rc->why_not(CALIPER_NET_OP_PAUSE).find("does not let this viewer control") != std::string::npos);
    CHECK(rc->counts().sent == 0);
    REQUIRE(rc->details() != nullptr);
    CHECK(rc->details()->space == "samples");
    a.detach();
}

// ---- RunControls on a scripted source (no network, no GPU) -----------------------------------
namespace {
// A Source whose 3.1 side the test scripts: what it allows, its CONTROLS, the
// replies it hands over, and every CONTROL it was asked to send (with the
// test's clock at the time).
struct EvaluationProbe final : caliper_live::EvaluationControl {
    std::atomic<bool> live{true};
    std::atomic<uint32_t> request{0};
    std::atomic<int> terminal{0};
    bool active() const override { return live; }
    bool can_issue(uint64_t) const override { return live && terminal == 0; }
    bool issue(uint64_t connection, uint32_t id, const std::function<bool()>& send) override {
        if (!can_issue(connection) || !send()) return false;
        request = id;
        return true;
    }
    void finish(bool success, const std::string&) override {
        int waiting = 0;
        terminal.compare_exchange_strong(waiting, success ? 1 : -1);
    }
};

class ScriptedSource : public caliper_live::Source {
public:
    caliper_live::ControlAccess access{true, ""};
    bool have = true;
    bool interpretation = true;
    bool alive = true;
    caliper_live::Controls ctl;
    std::vector<caliper_live::ControlReply> replies;
    struct Sent {
        std::string op, name;
        Json value;
        uint32_t id = 0;
        uint64_t at_ns = 0;
    };
    std::vector<Sent> sent;
    uint64_t clock_ns = 0;
    std::vector<caliper_live::LinkedSelection> sel;
    uint64_t sel_version = 0;
    std::string send_failure;
    uint64_t started = 0;
    std::string session = "scripted";

    std::string label() const override { return session; }
    std::string script() const override { return "train.py"; }
    uint64_t start_unix_ms() const override { return started; }
    int32_t producer_pid() const override { return 0; }
    bool producer_alive() override { return alive; }
    bool sync(std::vector<caliper_live::SourceView>*) override { return false; }
    bool take(uint64_t, uint64_t, caliper_live::Snapshot*) override { return false; }
    void release_prev(uint64_t) override {}
    void unclaim(uint64_t) override {}
    void drew(uint64_t, uint64_t, uint64_t) override {}
    uint64_t producer_dropped(uint64_t) override { return 0; }
    void heartbeat() override {}

    bool controls(caliper_live::Controls* out) override {
        if (!have) return false;
        *out = ctl;
        return true;
    }
    caliper_live::ControlAccess control_access() override { return access; }
    bool supports_interpretation() override { return interpretation; }
    bool occlusion = false;
    uint64_t connection = 0;
    std::shared_ptr<EvaluationProbe> evaluation = std::make_shared<EvaluationProbe>();
    uint64_t control_connection() const override { return connection; }
    bool supports_full_occlusion() override { return occlusion; }
    std::shared_ptr<caliper_live::EvaluationControl> evaluation_control(const std::string&, const std::string&) override {
        return evaluation;
    }
    uint32_t send_control(const std::string& op, const std::string& name, const Json& value, uint32_t,
                          std::string* error) override {
        if (!send_failure.empty()) {
            if (error) *error = send_failure;
            return 0;
        }
        sent.push_back({op, name, value, (uint32_t)sent.size() + 1, clock_ns});
        return (uint32_t)sent.size();
    }
    std::vector<caliper_live::ControlReply> take_control_replies() override {
        std::vector<caliper_live::ControlReply> out;
        out.swap(replies);
        return out;
    }
    uint64_t selections(std::vector<caliper_live::LinkedSelection>* out) override {
        *out = sel;
        return sel_version;
    }

    // A reply to request `id`, as it arrives after the current CONTROLS.
    void reply(uint32_t id, const char* status, Json value = Json(), const char* code = "", std::string message = "") {
        caliper_live::ControlReply r;
        r.request_id = id;
        r.op = sent.at(id - 1).op;
        r.name = sent.at(id - 1).name;
        r.status = status;
        r.value = value;
        r.message = std::move(message);
        if (*code) {
            r.error_code = code;
            r.error_message = "refused";
        }
        r.controls_version = ctl.version;
        replies.push_back(r);
    }
    // A new CONTROLS with lr's value and pending value.
    void controls_now(const char* state, double lr, Json pending = Json()) {
        ctl.run_state = state;
        ctl.params.resize(1);
        ctl.params[0].name = "lr";
        ctl.params[0].type = CALIPER_NET_PARAM_NUMBER;
        ctl.params[0].value = Json(lr);
        ctl.params[0].pending = pending;
        ctl.actions.resize(1);
        ctl.actions[0].name = "save";
        ++ctl.version;
    }
};

constexpr uint64_t kMs = 1000000ull;

// ImGui produces CPU draw data only. No window, renderer, or device exists.
struct ControlsUi {
    ImGuiContext* previous = ImGui::GetCurrentContext();
    ImGuiContext* context = ImGui::CreateContext();
    ScriptedSource source;
    caliper_live::RunControls controls;
    ControlsUi(std::string value = {}) {
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.DisplaySize = ImVec2(1100, 200);
        io.DeltaTime = 1.0f / 60.0f;
        source.controls_now(CALIPER_NET_RUN_RUNNING, 0);
        auto& param = source.ctl.params.front();
        param.name = "prompt"; param.type = CALIPER_NET_PARAM_TEXT; param.value = Json(std::move(value));
        frame();
        frame();
    }
    ~ControlsUi() {
        ImGui::DestroyContext(context);
        ImGui::SetCurrentContext(previous);
    }
    void frame() {
        source.clock_ns += 100 * kMs;
        controls.update(&source, source.clock_ns);
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(1100, 200));
        ImGui::Begin("controls", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        caliper_live::draw_run_bar(controls, {}, 1080);
        ImGui::SetCursorPos(ImVec2(10, 100));
        ImGui::Button("Outside");
        ImGui::End();
        ImGui::Render();
    }
    void click(float x, float y) {
        ImGui::GetIO().AddMousePosEvent(x, y); frame();
        ImGui::GetIO().AddMouseButtonEvent(0, true); frame();
        ImGui::GetIO().AddMouseButtonEvent(0, false); frame();
    }
    void focus() {
        const auto widget = caliper_live::bar_widgets().at("param:prompt");
        click((widget.x0 + widget.x1) / 2, (widget.y0 + widget.y1) / 2);
    }
    void enter() {
        ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, true); frame();
        ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, false); frame();
    }
};
}  // namespace

TEST_CASE("live/controls: why a control is off, and what a checkpoint unlocks") {
    ScriptedSource src;
    caliper_live::RunControls rc;
    rc.update(nullptr, 0);
    CHECK(rc.why_not(CALIPER_NET_OP_SET) == "not attached to a session");
    src.access = {false, "the session has ended"};
    src.controls_now(CALIPER_NET_RUN_RUNNING, 0.001);
    rc.update(&src, 1);
    CHECK(rc.why_not(CALIPER_NET_OP_PAUSE) == "the session has ended");
    CHECK_FALSE(rc.set("lr", Json(0.01)));
    CHECK(rc.notice().text == "set lr: the session has ended");
    CHECK(src.sent.empty());
    src.access = {true, ""};
    src.have = false;
    rc.update(&src, 2);
    CHECK(rc.why_not(CALIPER_NET_OP_PAUSE) == "the script has sent no controls");
    src.have = true;
    src.controls_now(CALIPER_NET_RUN_NONE, 0.001);
    rc.update(&src, 3);
    // Before the first checkpoint: pause, step and actions wait for it, a value may be set.
    CHECK(rc.why_not(CALIPER_NET_OP_PAUSE) == "the script has called no checkpoint yet");
    CHECK(rc.why_not(CALIPER_NET_OP_STEP) == "the script has called no checkpoint yet");
    CHECK(rc.why_not(CALIPER_NET_OP_RUN) == "the script has called no checkpoint yet");
    CHECK(rc.why_not(CALIPER_NET_OP_SET).empty());
    src.controls_now(CALIPER_NET_RUN_RUNNING, 0.001);
    rc.update(&src, 4);
    for (const char* op : {"pause", "resume", "step", "set", "run"}) CHECK(rc.why_not(op).empty());
    src.controls_now(CALIPER_NET_RUN_FINISHED, 0.001);
    rc.update(&src, 5);
    const std::string finished = "The run finished. Start a new run.";
    for (const char* op : {"pause", "resume", "step", "set", "intervene", "interpret"}) {
        CHECK(rc.why_not(op) == finished);
    }
    CHECK(rc.why_not(CALIPER_NET_OP_RUN, "save") == finished);
    CHECK(rc.why_not(CALIPER_NET_OP_RUN, "caliper.checkpoint").empty());
    CHECK(rc.why_not(CALIPER_NET_OP_RUN, "caliper.stop").empty());
    const auto log = rc.take_log();
    CHECK(std::find(log.begin(), log.end(), "controls off: the session has ended") != log.end());
    CHECK(std::find(log.begin(), log.end(), "controls on") != log.end());
    CHECK(std::find(log.begin(), log.end(), "run running") != log.end());
}

// The run object's `step` is the script's step where the state last changed
// (wire protocol 3.1, controls), not its current step: a loop that calls
// caliper.step(step) up to 1,999 sends {"state": "running", "step": 0} once
// and no CONTROLS after it. The bar and the log name a step for a paused or
// finished run, which stands at that step.
TEST_CASE("live/controls: Stop cancels a pending pause and waits for the producer reply") {
    ScriptedSource source;
    source.ctl.run_state = CALIPER_NET_RUN_PAUSING;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    REQUIRE(controls.resume());
    REQUIRE(source.sent.size() == 1);
    CHECK(source.sent[0].op == CALIPER_NET_OP_RESUME);
    CHECK(controls.notice().text == "Stop requested.");
    source.reply(1, CALIPER_NET_STATUS_QUEUED);
    controls.update(&source, 0);
    CHECK_FALSE(controls.why_not(CALIPER_NET_OP_RESUME).empty());
    CHECK_FALSE(controls.why_not(CALIPER_NET_OP_STEP).empty());
    CHECK_FALSE(controls.resume());
    CHECK_FALSE(controls.step(1));
    CHECK_FALSE(controls.pause());
    CHECK(source.sent.size() == 1);
    CHECK(controls.notice().text == "Stop requested.");
    source.reply(1, CALIPER_NET_STATUS_OK);
    controls.update(&source, 0);
    CHECK(controls.notice().text == "Stopped.");
    CHECK(controls.why_not(CALIPER_NET_OP_RESUME).empty());
    REQUIRE(controls.resume());
    source.session = "another-session";
    controls.update(&source, 0);
    CHECK(controls.notice().text.empty());
    source.reply(2, CALIPER_NET_STATUS_OK);
    controls.update(&source, 0);
    CHECK(controls.notice().text.empty());
}

TEST_CASE("live/controls: the run state names a step where a paused or finished run stands") {
    caliper_live::Controls c;
    c.run_state = CALIPER_NET_RUN_RUNNING;
    c.has_step = true;
    c.step = 0;
    CHECK(caliper_live::run_state_text(c) == "running");
    c.step = 1500;   // resumed at step 1,500
    CHECK(caliper_live::run_state_text(c) == "running");
    c.run_state = CALIPER_NET_RUN_PAUSING;   // still the step of the last change
    CHECK(caliper_live::run_state_text(c) == "Waiting for data before pause.");
    c.run_state = CALIPER_NET_RUN_PAUSED;
    c.step = 1999;
    CHECK(caliper_live::run_state_text(c) == "paused at step 1999");
    c.has_step = false;
    CHECK(caliper_live::run_state_text(c) == "paused");
    c.run_state = CALIPER_NET_RUN_FINISHED;
    c.has_step = true;
    CHECK(caliper_live::run_state_text(c) == "finished at step 1999");
    c.run_state = CALIPER_NET_RUN_STEPPING;
    c.has_step = true;
    c.steps_left = 3;
    CHECK(caliper_live::run_state_text(c) == "stepping, 3 left");
    c.run_state = CALIPER_NET_RUN_NONE;
    CHECK(caliper_live::run_state_text(c) == "no checkpoint yet");

    // The page through 2,000 frames of a run whose only CONTROLS says running at step 0.
    ScriptedSource src;
    caliper_live::RunControls rc;
    src.controls_now(CALIPER_NET_RUN_RUNNING, 0.001);
    src.ctl.has_step = true;
    src.ctl.step = 0;
    for (uint64_t frame = 1; frame <= 2000; ++frame) rc.update(&src, frame * kMs);
    CHECK(caliper_live::run_state_text(rc.state()) == "running");
    src.controls_now(CALIPER_NET_RUN_PAUSED, 0.001);
    src.ctl.step = 1999;
    rc.update(&src, 2001 * kMs);
    CHECK(caliper_live::run_state_text(rc.state()) == "paused at step 1999");
    const auto log = rc.take_log();
    CHECK(std::find(log.begin(), log.end(), "run running") != log.end());
    CHECK(std::find(log.begin(), log.end(), "run paused at step 1999") != log.end());
}

TEST_CASE("live/controls: set goes out at most 30 times a second, and the value where a drag stops goes last") {
    ScriptedSource src;
    src.controls_now(CALIPER_NET_RUN_RUNNING, 0.001);
    caliper_live::RunControls rc;
    // A drag: a new value every millisecond for 100 ms.
    double v = 0.0;
    for (uint64_t t = 0; t < 100; ++t) {
        src.clock_ns = t * kMs;
        rc.update(&src, src.clock_ns);
        v = 0.001 + 0.0001 * (double)t;
        CHECK(rc.set("lr", Json(v)));
    }
    // Then nothing for 50 ms: the last value goes out when its turn comes.
    for (uint64_t t = 100; t < 150; ++t) {
        src.clock_ns = t * kMs;
        rc.update(&src, src.clock_ns);
    }
    REQUIRE(src.sent.size() >= 2);
    CHECK(src.sent.size() <= 5);
    for (size_t i = 1; i < src.sent.size(); ++i)
        CHECK(src.sent[i].at_ns - src.sent[i - 1].at_ns >= 1000000000ull / CALIPER_NET_CONTROL_RATE_HZ);
    CHECK(src.sent.back().value.as_double() == doctest::Approx(v));
    CHECK(rc.counts().sets == src.sent.size());
}

TEST_CASE("live/controls: a value set here is pending until a CONTROLS after its reply confirms it") {
    ScriptedSource src;
    src.controls_now(CALIPER_NET_RUN_RUNNING, 0.001);
    caliper_live::RunControls rc;
    rc.update(&src, 0);
    CHECK(rc.set("lr", Json(0.02)));
    REQUIRE(src.sent.size() == 1);
    const caliper_live::ControlParam* lr = &rc.state().params[0];
    CHECK(rc.shown_value(*lr).as_double() == doctest::Approx(0.02));
    CHECK(rc.param_waiting(*lr));
    // A CONTROLS that crossed the request changes nothing yet.
    src.controls_now(CALIPER_NET_RUN_RUNNING, 0.001);
    rc.update(&src, 100 * kMs);
    lr = &rc.state().params[0];
    CHECK(rc.param_waiting(*lr));
    CHECK(rc.shown_value(*lr).as_double() == doctest::Approx(0.02));
    // The reply, then the CONTROLS that follows it with the script's pending value.
    src.reply(1, CALIPER_NET_STATUS_OK, Json(0.02));
    rc.update(&src, 200 * kMs);
    lr = &rc.state().params[0];
    CHECK(rc.param_waiting(*lr));
    src.controls_now(CALIPER_NET_RUN_RUNNING, 0.001, Json(0.02));
    rc.update(&src, 300 * kMs);
    lr = &rc.state().params[0];
    CHECK_FALSE(rc.param_waiting(*lr));
    CHECK(rc.param_pending(*lr));
    CHECK(rc.shown_value(*lr).as_double() == doctest::Approx(0.02));
    // The value the control already shows is not sent again.
    CHECK(rc.set("lr", Json(0.02)));
    CHECK(src.sent.size() == 1);
    // Clamped: the reply's value shows until confirmed.
    CHECK(rc.set("lr", Json(0.5)));
    src.reply(2, CALIPER_NET_STATUS_OK, Json(0.1));
    rc.update(&src, 400 * kMs);
    lr = &rc.state().params[0];
    CHECK(rc.shown_value(*lr).as_double() == doctest::Approx(0.1));
    // Refused: dropped, the script's value shows again, and the reason.
    src.controls_now(CALIPER_NET_RUN_RUNNING, 0.1);
    rc.update(&src, 500 * kMs);
    CHECK(rc.set("lr", Json("fast")));
    src.reply(3, CALIPER_NET_STATUS_ERROR, Json(), CALIPER_NET_ERR_BAD_VALUE);
    rc.update(&src, 600 * kMs);
    lr = &rc.state().params[0];
    CHECK_FALSE(rc.param_waiting(*lr));
    CHECK(rc.shown_value(*lr).as_double() == doctest::Approx(0.1));
    CHECK(rc.notice().text == "set lr: bad_value: refused");
    CHECK(rc.notice().error);
}

TEST_CASE("live/controls: an action is busy until its final reply and keeps its result; a refused pause is shown") {
    ScriptedSource src;
    src.controls_now(CALIPER_NET_RUN_RUNNING, 0.001);
    caliper_live::RunControls rc;
    rc.update(&src, 0);
    CHECK(rc.run("save"));
    CHECK(rc.action_busy(rc.state().actions[0]));
    src.reply(1, CALIPER_NET_STATUS_QUEUED);
    rc.update(&src, 1);
    CHECK(rc.action_busy(rc.state().actions[0]));
    CHECK(rc.action_result("save") == nullptr);
    src.reply(1, CALIPER_NET_STATUS_OK, Json(), "", "saved at step 9");
    rc.update(&src, 2);
    CHECK_FALSE(rc.action_busy(rc.state().actions[0]));
    REQUIRE(rc.action_result("save") != nullptr);
    CHECK(rc.action_result("save")->text == "saved at step 9");
    // The script says it runs: busy again, without a request of ours.
    src.ctl.actions[0].running = true;
    ++src.ctl.version;
    rc.update(&src, 3);
    CHECK(rc.action_busy(rc.state().actions[0]));
    src.ctl.actions[0].running = false;
    ++src.ctl.version;
    CHECK(rc.run("save"));
    src.reply(2, CALIPER_NET_STATUS_ERROR, Json(), CALIPER_NET_ERR_ACTION_FAILED);
    rc.update(&src, 4);
    REQUIRE(rc.action_result("save") != nullptr);
    CHECK(rc.action_result("save")->error);
    CHECK(rc.action_result("save")->text == "action_failed: refused");
    CHECK(rc.pause());
    src.reply(3, CALIPER_NET_STATUS_ERROR, Json(), CALIPER_NET_ERR_FORBIDDEN);
    rc.update(&src, 5);
    CHECK(rc.notice().text == "pause: forbidden: refused");
    CHECK(rc.counts().refused == 2);
}

TEST_CASE("live/controls: the details shown are those of the selection that changed last") {
    ScriptedSource src;
    caliper_live::RunControls rc;
    caliper_live::LinkedSelection a;
    a.space = "samples";
    a.view = "emb";
    a.items = {1, 2};
    a.details = Json::object();
    a.seq = 1;
    src.sel = {a};
    src.sel_version = 1;
    rc.update(&src, 0);
    REQUIRE(rc.details() != nullptr);
    CHECK(rc.details()->space == "samples");
    caliper_live::LinkedSelection b;
    b.space = "step";
    b.items = {3};
    b.seq = 2;
    src.sel = {a, b};
    src.sel_version = 2;
    rc.update(&src, 1);
    CHECK(rc.details() == nullptr);   // "step" changed last and has none
    b.details_error = "the details function timed out";
    b.seq = 3;
    src.sel = {a, b};
    src.sel_version = 3;
    rc.update(&src, 2);
    REQUIRE(rc.details() != nullptr);
    CHECK(rc.details()->space == "step");
    const auto log = rc.take_log();
    CHECK(std::find(log.begin(), log.end(), "selection samples: 2 items, with details") != log.end());
    CHECK(std::find(log.begin(), log.end(), "selection step: 1 item, details failed") != log.end());
}

// The data view picker under a view's header, clicked through ImGui's input
// queue as the run bar is: a heatmap of attention maps (head x query x key)
// shows one head; picking another head, then "all" heads, sends VIEW_REQUEST
// with the data view the menus describe, and the producer's resolved data
// view and the snapshots of its new shape (a 2 x 2 mosaic of the heads) arrive
// in the view.
TEST_CASE("live/app: the data view picker changes the head of an attention map, and the new shape arrives") {
    HostFrame host;
    if (!host.ok) CALIPER_SKIP_NO_GPU("no Metal device for the host's offscreen canvas");
    FakeProducer p;
    p.add_attention();
    p.start();
    caliper_live::Attachment a;
    std::string err;
    REQUIRE_MESSAGE(a.attach_url(host.renderer.get(), p.url(), &err), err);
    auto frames_until = [&](const std::function<bool()>& done, caliper_live::UiDriver* d = nullptr) {
        for (int i = 0; i < 3000; ++i) {
            host.frame(a, d);
            if (done()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };
    REQUIRE(frames_until([&] { return p.call([](FakeProducer& f) { return f.sub_of.count("attn"); }) == 1; }));
    p.call([](FakeProducer& f) {
        f.attention(FakeProducer::attn_default());
        return 0;
    });
    CaliperViewInfo vi{};
    vi.struct_size = sizeof vi;
    const bool shown = frames_until([&] { return caliper_core_view_info(a.core(), "attn", &vi) == 1 && vi.height == 8; });
    INFO("attn: updates " << view_status(a.core(), "attn").updates << ", error " << view_status(a.core(), "attn").error
                          << ", info " << vi.width << "x" << vi.height);
    REQUIRE(shown);
    CHECK(vi.width == 6);
    // The menus: one per dimension (a heatmap keeps two of three), no source menu.
    REQUIRE(frames_until([&] { return caliper_live::bar_widgets().count("picker:attn:head") == 1; }));
    CHECK(caliper_live::bar_widgets().count("picker:attn:query") == 1);
    CHECK(caliper_live::bar_widgets().count("picker:attn:source") == 0);

    caliper_live::UiDriver pick("click picker:attn:head; wait 3; click picker:attn:head=2; wait 3");
    REQUIRE(frames_until([&] { return pick.done(); }, &pick));
    INFO("driver: " << pick.error());
    REQUIRE(pick.error().empty());
    REQUIRE(frames_until([&] { return p.call([](FakeProducer& f) { return f.view_requests.size(); }) == 1; }));
    wire::ViewRequest vr = p.call([](FakeProducer& f) { return f.view_requests[0]; });
    CHECK(vr.view == "attn");
    CHECK(vr.data_view.find("source")->as_string() == "src");
    int64_t head = -1;
    REQUIRE(vr.data_view.find("index")->find("head")->get_i64(&head));
    CHECK(head == 2);
    CHECK(vr.data_view.find("tile") == nullptr);
    caliper_live::Source* src = caliper_live_stream(a.core());
    const uint64_t key = caliper_live_view_key(a.core(), "attn");
    Json resolved, offer;
    REQUIRE(frames_until([&] {
        return src->data_view_of(key, &resolved, &offer) && resolved.find("index") &&
               resolved.find("index")->find("head") && resolved.find("index")->find("head")->as_double() == 2.0;
    }));

    // All heads: the heatmap keeps three dims, so the first becomes the mosaic.
    caliper_live::UiDriver all("click picker:attn:head; wait 3; click picker:attn:head=all; wait 3");
    REQUIRE(frames_until([&] { return all.done(); }, &all));
    REQUIRE(all.error().empty());
    REQUIRE(frames_until([&] { return p.call([](FakeProducer& f) { return f.view_requests.size(); }) == 2; }));
    vr = p.call([](FakeProducer& f) { return f.view_requests[1]; });
    REQUIRE(vr.data_view.find("tile") != nullptr);
    CHECK(vr.data_view.find("tile")->as_string() == "head");
    CHECK(vr.data_view.find("index")->find("head") == nullptr);
    p.call([vr](FakeProducer& f) {
        f.attention(vr.data_view);
        return 0;
    });
    REQUIRE(frames_until([&] { return caliper_core_view_info(a.core(), "attn", &vi) == 1 && vi.height == 16; }));
    CHECK(vi.width == 12);
    REQUIRE(frames_until([&] { return src->data_view_of(key, &resolved, &offer) && resolved.find("tile"); }));
    // The view's payload map now names the mosaic's tile axis.
    const caliper_live_views::View* v = caliper_live_views::find(a.core(), "attn");
    REQUIRE(v != nullptr);
    CHECK(v->map.tile_cols == 2);
    a.detach();
}

// ---- GPU programs (protocol 3.2 draft): ProgramSync against a fake link ------------------------

namespace {

// A ProgramLink that records what goes out and hands back the answers a test queues.
struct FakeProgramLink final : caliper_live::ProgramLink {
    bool up = true;
    uint64_t ep = 1;
    uint32_t next = 1;
    std::vector<caliper_net::wire::Program> sent;
    std::vector<caliper_live::ProgramAnswer> answers;
    bool ready() override { return up; }
    uint64_t epoch() override { return ep; }
    uint32_t send(caliper_net::wire::Program m) override {
        m.request_id = next++;
        sent.push_back(std::move(m));
        return sent.back().request_id;
    }
    std::vector<caliper_live::ProgramAnswer> take() override {
        std::vector<caliper_live::ProgramAnswer> out;
        out.swap(answers);
        return out;
    }
};

caliper_live::WantedProgram wanted(const std::string& id, const std::string& sha) {
    caliper_live::WantedProgram w;
    w.id = id;
    w.kind = "pixels";
    w.wgsl = "fn main() {}";
    w.sha256 = sha;
    w.declaration = caliper_net::Json::object();
    return w;
}

caliper_net::Json item(const std::string& id, const std::string& state, const std::string& sha,
                       const std::string& code = "") {
    caliper_net::Json o = caliper_net::Json::object();
    o.set("id", id);
    o.set("kind", "pixels");
    o.set("state", state);
    o.set("sha256", sha);
    if (!code.empty()) {
        caliper_net::Json e = caliper_net::Json::object();
        e.set("code", code);
        e.set("message", "why");
        e.set("line", 3);
        e.set("column", 7);
        o.set("error", e);
    }
    return o;
}

caliper_live::ProgramAnswer state(std::optional<uint32_t> rid, std::vector<caliper_net::Json> items) {
    caliper_live::ProgramAnswer a;
    a.request_id = rid;
    a.programs = caliper_net::Json::array();
    for (auto& x : items) a.programs.push(std::move(x));
    return a;
}

const std::string kShaA(64, 'a'), kShaB(64, 'b');

}  // namespace

TEST_CASE("live/programs: a failed pass and a lost device each give the change failed once") {
    caliper_live::ProgramSync sync;
    FakeProgramLink link;
    sync.want({wanted("img", kShaA)});
    sync.poll(link);
    link.answers.push_back(state(1, {item("img", "running", kShaA)}));
    sync.poll(link);
    REQUIRE(sync.take_changes().size() == 1);   // compiled

    // A failed pass: the program keeps running with the error of that pass.
    link.answers.push_back(state(std::nullopt, {item("img", "running", kShaA, "program.pass_failed")}));
    sync.poll(link);
    auto ch = sync.take_changes();
    REQUIRE(ch.size() == 1);
    CHECK(ch[0].id == "img");
    CHECK(ch[0].change == "failed");
    CHECK(sync.records().at(0).state == "running");
    CHECK(sync.records().at(0).error_code == "program.pass_failed");
    link.answers.push_back(state(std::nullopt, {item("img", "running", kShaA, "program.pass_failed")}));
    sync.poll(link);
    CHECK(sync.take_changes().empty());          // the same error again: no new event
    link.answers.push_back(state(std::nullopt, {item("img", "running", kShaA)}));
    sync.poll(link);
    CHECK(sync.take_changes().empty());          // a good pass clears it without an event

    link.answers.push_back(state(std::nullopt, {item("img", "running", kShaA, "program.params_mismatch")}));
    sync.poll(link);
    CHECK(sync.take_changes().empty());

    // A lost device: the program waits to compile again on a new runtime, then compiles.
    link.answers.push_back(state(std::nullopt, {item("img", "waiting", kShaA, "program.device_lost")}));
    sync.poll(link);
    ch = sync.take_changes();
    REQUIRE(ch.size() == 1);
    CHECK(ch[0].change == "failed");
    CHECK(sync.records().at(0).error_code == "program.device_lost");
    link.answers.push_back(state(std::nullopt, {item("img", "compiled", kShaA)}));
    sync.poll(link);
    ch = sync.take_changes();
    REQUIRE(ch.size() == 1);
    CHECK(ch[0].change == "compiled");
}

TEST_CASE("live/programs: a recovered GPU pass still reports its failure and repeat failures stay distinct") {
    caliper_live::ProgramSync sync;
    FakeProgramLink link;
    sync.want({wanted("img", kShaA)});
    sync.poll(link);
    link.answers.push_back(state(1, {item("img", "running", kShaA)}));
    sync.poll(link);
    REQUIRE(sync.take_changes().size() == 1);

    for (uint64_t count : {1, 2}) {
        auto failed = item("img", "running", kShaA, "program.pass_failed");
        const auto diagnostic = *failed.find("error");
        failed.set("failed_passes", count);
        failed.set("last_failure", diagnostic);
        auto recovered = item("img", "running", kShaA);
        recovered.set("failed_passes", count);
        recovered.set("last_failure", diagnostic);
        if (count == 1) link.answers.push_back(state(std::nullopt, {failed}));
        link.answers.push_back(state(std::nullopt, {recovered}));
        sync.poll(link);
        auto changes = sync.take_changes();
        REQUIRE(changes.size() == 1);
        CHECK(changes[0].change == "failed");
        REQUIRE(changes[0].failure.find("message"));
        CHECK(changes[0].failure.find("message")->as_string() == "why");
        CHECK(sync.records().at(0).error_code.empty());
    }
}

TEST_CASE("live/programs: a second device loss reports a peer failure after recovery") {
    caliper_live::ProgramSync sync;
    FakeProgramLink link;
    sync.want({wanted("img", kShaA)});
    sync.poll(link);
    link.answers.push_back(state(1, {item("img", "running", kShaA)}));
    sync.poll(link);
    REQUIRE(sync.take_changes().size() == 1);

    for (uint64_t occurrence : {1, 2}) {
        auto lost = item("img", "waiting", kShaA, "program.device_lost");
        auto failure = *lost.find("error");
        failure.set("occurrence", occurrence);
        auto recovered = item("img", "running", kShaA);
        recovered.set("last_failure", failure);
        recovered.set("failed_passes", uint64_t{0});
        link.answers.push_back(state(std::nullopt, {recovered}));
        sync.poll(link);
        auto changes = sync.take_changes();
        REQUIRE(changes.size() == 1);
        CHECK(changes[0].change == "failed");
        REQUIRE(changes[0].failure.find("code"));
        CHECK(changes[0].failure.find("code")->as_string() == "program.device_lost");
    }
}

TEST_CASE("live/programs: the script's programs follow the wanted ones by id and hash") {
    caliper_live::ProgramSync sync;
    FakeProgramLink link;
    sync.want({wanted("img", kShaA)});
    sync.poll(link);
    REQUIRE(link.sent.size() == 1);
    CHECK(link.sent[0].op == CALIPER_NET_PROGRAM_SET);
    CHECK(link.sent[0].id == "img");
    CHECK(link.sent[0].sha256.value_or("") == kShaA);
    CHECK(sync.records().at(0).state == "waiting");
    sync.poll(link);
    CHECK(link.sent.size() == 1);   // nothing differs: nothing goes out

    link.answers.push_back(state(1, {item("img", "compiled", kShaA)}));
    sync.poll(link);
    auto r = sync.records();
    CHECK(r.at(0).host == "script");
    CHECK(r.at(0).state == "compiled");
    auto ch = sync.take_changes();
    REQUIRE(ch.size() == 1);
    CHECK(ch[0].change == "compiled");

    link.answers.push_back(state(std::nullopt, {item("img", "running", kShaA)}));
    sync.poll(link);
    CHECK(sync.take_changes().empty());   // compiled to running is no new event

    sync.want({wanted("img", kShaB)});    // a changed source goes out again
    sync.poll(link);
    REQUIRE(link.sent.size() == 2);
    CHECK(link.sent[1].sha256.value_or("") == kShaB);
    link.answers.push_back(state(2, {item("img", "running", kShaB)}));
    sync.poll(link);
    CHECK(sync.take_changes().size() == 1);   // the replaced program compiled

    sync.want({});                         // removed from the blueprint: removed from the script
    sync.poll(link);
    REQUIRE(link.sent.size() == 3);
    CHECK(link.sent[2].op == CALIPER_NET_PROGRAM_REMOVE);
    CHECK(link.sent[2].id == "img");
    CHECK(sync.records().empty());
}

TEST_CASE("live/programs: an attachment sends each program again unless the script runs its source") {
    caliper_live::ProgramSync sync;
    FakeProgramLink link;
    sync.want({wanted("a", kShaA), wanted("b", kShaB)});
    sync.poll(link);
    CHECK(link.sent.size() == 2);
    link.ep = 2;                          // a new connection: the script told nothing yet
    link.answers.push_back(state(std::nullopt, {item("a", "stopped", kShaA, "program.device_lost"),
                                                item("zombie", "running", kShaA)}));
    sync.poll(link);
    // a still runs (stopped) with the same source: not sent again; b goes again; the
    // script's program that the app does not want is removed.
    REQUIRE(link.sent.size() == 4);
    CHECK((link.sent[2].id == "b" && link.sent[2].op == CALIPER_NET_PROGRAM_SET));
    CHECK((link.sent[3].id == "zombie" && link.sent[3].op == CALIPER_NET_PROGRAM_REMOVE));
    auto r = sync.records();
    CHECK(r.at(0).state == "stopped");
    CHECK(r.at(0).error_code == "program.device_lost");
    CHECK(r.at(0).line == 3);
    auto ch = sync.take_changes();
    REQUIRE(ch.size() == 1);
    CHECK(ch[0].change == "stopped");

    link.up = false;                      // detached: every program waits, with host none
    sync.poll(link);
    r = sync.records();
    CHECK((r.at(0).host == "none" && r.at(0).state == "waiting"));
    link.up = true;
    sync.poll(link);
    CHECK(link.sent.size() == 6);         // both again once a script takes programs
}

TEST_CASE("live/programs: a refusal and a program the app refuses become refused records") {
    caliper_live::ProgramSync sync;
    FakeProgramLink link;
    auto bad = wanted("far", kShaA);
    bad.refused_code = "program.bad_target";
    bad.refused_message = "not a scene panel";
    sync.want({wanted("img", kShaA), bad});
    sync.poll(link);
    REQUIRE(link.sent.size() == 1);       // the refused one never goes out
    caliper_live::ProgramAnswer no;
    no.request_id = link.sent[0].request_id;
    no.error_code = CALIPER_NET_ERR_FORBIDDEN;
    no.error_message = "this server does not allow control";
    link.answers.push_back(no);
    sync.poll(link);
    auto r = sync.records();
    CHECK(r.at(0).state == "refused");
    CHECK(r.at(0).error_code == "program.unavailable");
    CHECK(r.at(1).state == "refused");
    CHECK(r.at(1).error_code == "program.bad_target");
    auto ch = sync.take_changes();
    CHECK(ch.size() == 2);
    for (const auto& c : ch) CHECK(c.change == "refused");
}

TEST_CASE("live/programs: a script that keeps dropping a program gets it a few times at most") {
    caliper_live::ProgramSync sync;
    FakeProgramLink link;
    sync.want({wanted("img", kShaA)});
    for (int i = 0; i < 10; ++i) {
        sync.poll(link);
        const uint32_t last = link.sent.back().request_id;
        link.answers.push_back(state(last, {item("img", "compiled", kShaA)}));
        sync.poll(link);
        link.answers.push_back(state(std::nullopt, {}));   // gone again
    }
    CHECK(link.sent.size() == size_t(caliper_live::ProgramSync::kMaxSends));
}



// The piece form of SCENE_UPDATE on the receiving side: a scene program's RESOURCE waits in the inbox
// for the update that names it with the same count; another program's goes past; a missing or
// mismatched version drops the update; the arrays come back from points@1's and image@1's bytes.
TEST_CASE("live/net: the piece form's inbox pairs a scene program's versions with its update") {
    namespace wire = caliper_net::wire;
    caliper_live::ScenePieceInbox inbox;
    auto resource = [](const std::string& program, const std::string& id, uint32_t count, uint32_t stride) {
        wire::Resource r;
        r.program = program;
        r.resource = id;
        r.count = count;
        r.stride = stride;
        return r;
    };
    // Three points (0, 1, 2), (3, 4, 5), (6, 7, 8) with radius 0.5 and values 10, 11, 12.
    auto bytes = std::make_shared<std::vector<uint8_t>>(3 * 32, 0);
    for (uint32_t i = 0; i < 3; ++i) {
        const float p[4] = {float(3 * i), float(3 * i + 1), float(3 * i + 2), 0.5f};
        const float v = 10.0f + float(i);
        std::memcpy(bytes->data() + i * 32, p, 16);
        std::memcpy(bytes->data() + i * 32 + 16, &v, 4);
        std::memcpy(bytes->data() + i * 32 + 20, &i, 4);
    }
    CHECK_FALSE(inbox.take(resource("bars", "points", 3, 32), bytes));
    CHECK(inbox.held() == 0);
    CHECK(inbox.take(resource("scene.7", "points", 3, 32), bytes));
    wire::SceneUpdate u;
    u.part = CALIPER_NET_PART_POINTS;
    u.program = std::string("scene.7");
    u.piece = caliper_net::Json::object();
    u.piece.set("name", "points");
    u.piece.set("version", 1);
    u.resources = caliper_net::Json::object();
    u.resources.set("points", caliper_net::Json(uint64_t(4)));
    u.names = {"positions", "values", "radii"};
    std::string why;
    CHECK_FALSE(inbox.pair(u, nullptr, &why));   // another count
    CHECK(why.find("another count") != std::string::npos);
    u.resources.set("points", caliper_net::Json(uint64_t(3)));
    std::shared_ptr<const void> owner = inbox.pair(u, nullptr, &why);
    REQUIRE(owner);
    CHECK(inbox.held() == 0);
    REQUIRE(u.paired.size() == 1);
    CHECK(u.paired[0].shape == std::vector<int64_t>{3, 32});
    std::vector<wire::Section> arrays;
    std::vector<std::vector<uint8_t>> owned;
    REQUIRE_MESSAGE(caliper_live::scene_piece_arrays(u, 2, &arrays, &owned, &why), why);
    REQUIRE(arrays.size() == 3);
    CHECK(arrays[0].name == "positions");
    CHECK(arrays[0].shape == std::vector<int64_t>{3, 2});
    const float* pos = reinterpret_cast<const float*>(arrays[0].data);
    CHECK(pos[0] == 0.0f);
    CHECK(pos[1] == 1.0f);
    CHECK(pos[2] == 3.0f);
    CHECK(pos[5] == 7.0f);
    CHECK(reinterpret_cast<const float*>(arrays[1].data)[2] == 12.0f);
    CHECK(reinterpret_cast<const float*>(arrays[2].data)[1] == 0.5f);
    wire::SceneUpdate again = u;
    again.paired.clear();
    CHECK_FALSE(inbox.pair(again, nullptr, &why));   // its version went with the first update
    CHECK(why.find("did not arrive") != std::string::npos);
    // A grey image of 2 x 3 pixels: image@1's pixels repeat the value; info holds 3, 2 and 1 channel.
    auto px = std::make_shared<std::vector<uint8_t>>(6 * 4, 0);
    for (uint32_t i = 0; i < 6; ++i) {
        const uint32_t g = 40 * i, rgba = 0xff000000u | g | (g << 8) | (g << 16);
        std::memcpy(px->data() + i * 4, &rgba, 4);
    }
    auto info = std::make_shared<std::vector<uint8_t>>(80, 0);
    const uint32_t size[4] = {3, 2, 1, 0};
    std::memcpy(info->data(), size, 16);
    // The pixels travel as an rgba8unorm texture of the image's size.
    wire::Resource texels = resource("scene.8", "pixels", 6, 4);
    texels.width = 3;
    texels.height = 2;
    CHECK(inbox.take(texels, px));
    CHECK(inbox.take(resource("scene.8", "info", 1, 80), info));
    wire::SceneUpdate im;
    im.part = CALIPER_NET_PART_IMAGE;
    im.program = std::string("scene.8");
    im.piece = caliper_net::Json::object();
    im.piece.set("name", "image");
    im.piece.set("version", 1);
    im.resources = caliper_net::Json::object();
    im.resources.set("pixels", caliper_net::Json(uint64_t(6)));
    im.resources.set("info", caliper_net::Json(uint64_t(1)));
    im.names = {"pixels"};
    REQUIRE(inbox.pair(im, nullptr, &why));
    REQUIRE(im.paired.size() == 2);
    CHECK(im.paired[0].shape == std::vector<int64_t>{2, 3, 4});   // the texture's rows of texels
    arrays.clear();
    owned.clear();
    REQUIRE_MESSAGE(caliper_live::scene_piece_arrays(im, 0, &arrays, &owned, &why), why);
    REQUIRE(arrays.size() == 1);
    CHECK(arrays[0].shape == std::vector<int64_t>{2, 3});
    CHECK(arrays[0].data[5] == 200);
    // A piece of another version is not read.
    im.piece.set("version", 2);
    CHECK_FALSE(caliper_live::scene_piece_arrays(im, 0, &arrays, &owned, &why));
    // Pixels sent as a buffer, without the texture's size, are of another layout.
    im.piece.set("version", 1);
    CHECK(inbox.take(resource("scene.8", "pixels", 6, 4), px));
    CHECK(inbox.take(resource("scene.8", "info", 1, 80), info));
    im.paired.clear();
    REQUIRE(inbox.pair(im, nullptr, &why));
    CHECK_FALSE(caliper_live::scene_piece_arrays(im, 0, &arrays, &owned, &why));
    CHECK(why.find("another layout") != std::string::npos);
}


TEST_CASE("live/net: every scene piece restores its source arrays and rejects malformed resources") {
    namespace wire = caliper_net::wire;
    for (const char* suffix : {"lines_segments", "lines_strip", "lines_strips", "lines_edges", "lines_unused",
                              "lines_singletons", "arrows", "boxes", "boxes_2d", "mesh", "mesh_normals",
                              "mesh_textured", "mesh_colors", "image_depth", "image_depth_f32",
                              "image_segmentation", "image_segmentation_u16"}) {
        CAPTURE(suffix);
        std::vector<std::vector<uint8_t>> frames;
        auto load = [&](const std::string& name) {
            std::ifstream in(std::string(CALIPER_TEST_SOURCE_ROOT) + "/tests/fixtures/wire_v3/v3_2/" + name + ".bin",
                             std::ios::binary);
            REQUIRE(in.good());
            frames.emplace_back(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            wire::Message out;
            REQUIRE(wire::decode(frames.back().data(), frames.back().size(), &out).ok());
            return out;
        };
        auto source_message = load(std::string("scene_update_") + suffix);
        auto piece_message = load(std::string("scene_update_") + suffix + "_bundle");
        const auto& source = std::get<wire::SceneUpdate>(source_message);
        auto& piece = std::get<wire::SceneUpdate>(piece_message);
        caliper_live::ScenePieceInbox inbox;
        for (const auto& resource : piece.resources.members()) {
            const auto message = load(std::string("resource_scene_") + suffix + "_bundle_" + resource.first);
            const auto& r = std::get<wire::Resource>(message);
            REQUIRE(inbox.take(r, std::make_shared<const std::vector<uint8_t>>(r.data.data, r.data.data + r.data.size)));
        }
        std::string why;
        auto owner = inbox.pair(piece, nullptr, &why);
        REQUIRE_MESSAGE(owner, why);
        std::vector<wire::Section> arrays;
        std::vector<std::vector<uint8_t>> owned;
        const uint32_t dims = source.part == "image" ? 3u : uint32_t(source.arrays[0].shape[1]);
        REQUIRE_MESSAGE(caliper_live::scene_piece_arrays(piece, dims, &arrays, &owned, &why), why);
        REQUIRE(arrays.size() == source.arrays.size());
        for (const auto& before : source.arrays) {
            const auto after = std::find_if(arrays.begin(), arrays.end(), [&](const auto& a) { return a.name == before.name; });
            REQUIRE(after != arrays.end());
            CHECK(before.shape == after->shape);
            if (piece.piece.find("name")->as_string() == "depth") {
                CHECK(after->dtype == CALIPER_NET_DTYPE_F32);
                const size_t n = size_t(before.shape[0] * before.shape[1]);
                REQUIRE(after->size == n * 4);
                const auto* scale_key = source.params.find("scale");
                const float scale = scale_key ? float(scale_key->as_double()) : before.dtype == CALIPER_NET_DTYPE_U16 ? .001f : 1.f;
                for (size_t i = 0; i < n; ++i) {
                    float raw;
                    if (before.dtype == CALIPER_NET_DTYPE_U16) { uint16_t v; std::memcpy(&v, before.data + i * 2, 2); raw = float(v); }
                    else std::memcpy(&raw, before.data + i * 4, 4);
                    float depth; std::memcpy(&depth, after->data + i * 4, 4);
                    CHECK(depth == raw * scale);
                }
            } else {
                CHECK(before.dtype == after->dtype);
                REQUIRE(before.size == after->size);
                CHECK(std::memcmp(before.data, after->data, before.size) == 0);
            }
        }
        // A forbidden optional column must fail before it can address bytes past a compact row.
        if (piece.part == "mesh" || piece.part == "arrows") {
            auto malformed = piece;
            malformed.names.push_back("rotations");
            arrays.clear(); owned.clear();
            CHECK_FALSE(caliper_live::scene_piece_arrays(malformed, dims, &arrays, &owned, &why));
            CHECK(owned.empty());
        }
        // The first drawing buffer is mandatory and its stride must match the library layout.
        const std::string name = piece.piece.find("name")->as_string();
        const std::string buffer = name == "lines" ? "segments" : name == "mesh" ? "vertices" :
                                   name == "depth" || name == "segmentation" ? "pixels" : name;
        for (auto& r : piece.paired) if (r.name == buffer) r.shape.back() += 4;
        arrays.clear(); owned.clear();
        CHECK_FALSE(caliper_live::scene_piece_arrays(piece, dims, &arrays, &owned, &why));
        CHECK_FALSE(why.empty());
    }
}

TEST_CASE("live/net: malformed replies without an operation resolve their known request") {
    std::string no_gpu;
    CaliperCore* core = net_core(64, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer producer;
    producer.welcome_caps = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_INTERPRETATION};
    producer.welcome_control = true;
    producer.script31 = true;
    producer.defer_controls = true;
    producer.start();
    REQUIRE(caliper_core_live_attach_url(core, producer.url().c_str()) == 1);
    auto* controls = caliper_live_controls(core);
    REQUIRE(controls != nullptr);
    REQUIRE(poll_until(core, [&] { return controls->have(); }));
    for (int form = 0; form < 3; ++form) {
        const auto queued = controls->interpret("trace.status", Json::object(), 0);
        REQUIRE(queued.find("request_id"));
        const auto request = uint32_t(queued.find("request_id")->as_double());
        REQUIRE(poll_until(core, [&] {
            return producer.call([&](FakeProducer& f) {
                return !f.controls_in.empty() && f.controls_in.back().request_id == request;
            });
        }));
        producer.call([&](FakeProducer& f) {
            auto meta = Json::object();
            meta.set("request_id", request); meta.set("status", "ok");
            if (form == 1) meta.set("op", 7);
            if (form == 2) meta.set("op", "");
            std::vector<uint8_t> bytes;
            REQUIRE(wire::encode_frame(CALIPER_NET_MSG_CONTROL_REPLY, meta, {}, &bytes));
            f.send_raw(bytes);
            return 0;
        });
        REQUIRE(poll_until(core, [&] {
            return controls->interpret("trace.status", Json::object(), request).find("error") != nullptr;
        }));
        const auto result = controls->interpret("trace.status", Json::object(), request);
        CHECK(result.find("error")->find("code")->as_string() == CALIPER_NET_ERR_BAD_REQUEST);
    }
    guard.close();
}

TEST_CASE("live/controls: interpretation final replies survive late queued and duplicate replies") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    for (const bool refused : {false, true}) {
        auto result = controls.interpret("feature.dictionary", Json::object(), 0);
        REQUIRE(result.find("request_id"));
        const auto request = static_cast<uint32_t>(result.find("request_id")->as_double());
        source.reply(request, refused ? "error" : "ok", Json(), refused ? "interpret.missing_dictionary" : "");
        source.replies.back().result = Json::object();
        source.replies.back().result.set("metadata", "fixture");
        controls.update(&source, 1);
        const auto final = controls.interpret("feature.dictionary", Json::object(), request).dump();
        source.reply(request, "queued");
        source.reply(request, refused ? "ok" : "error", Json(), "interpret.closed");
        controls.update(&source, 2);
        CHECK(controls.interpret("feature.dictionary", Json::object(), request).dump() == final);
        if (refused) {
            CHECK(controls.interpret("feature.dictionary", Json::object(), request)
                      .find("error")->find("code")->as_string() == "interpret.missing_dictionary");
        } else {
            CHECK_FALSE(controls.interpret("feature.dictionary", Json::object(), request).find("pending")->as_bool());
        }
    }
}

TEST_CASE("live/controls: malformed interpretation text never reaches the source") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    std::string multibyte;
    for (unsigned i = 0; i < 2048; ++i) multibyte += "\xc3\xa9";
    for (const auto& prompt : {std::string("a\0b", 3), multibyte + "\xc3\xa9", std::string("\xc3\x28", 2)}) {
        Json params = Json::object();
        params.set("prompt", prompt);
        const auto result = controls.interpret("trace.run", params, 0);
        REQUIRE(result.find("error"));
        CHECK(result.find("error")->find("code")->as_string() == "command.invalid_args");
        CHECK(result.find("error")->find("message")->as_string().size() <= CALIPER_NET_TEXT_MAX);
        CHECK(source.sent.empty());
    }
    Json params = Json::object(); params.set("prompt", multibyte);
    CHECK(controls.interpret("trace.run", params, 0).find("request_id"));
    CHECK(source.sent.size() == 1);
}

TEST_CASE("live/controls: send failures retain a bounded transport error") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    source.send_failure = "The connection is closed.";
    SUBCASE("queue refusal") { source.send_failure = "Too many controls wait to be sent."; }
    SUBCASE("long UTF-8 reason") { source.send_failure = std::string(1023, 'x') + "\xc3\xa9"; }
    const auto result = controls.interpret("trace.status", Json::object(), 0);
    REQUIRE(result.find("error"));
    CHECK(result.find("error")->find("code")->as_string() == "interpret.refused");
    const auto& reason = result.find("error")->find("message")->as_string();
    CHECK_FALSE(reason.empty());
    CHECK(reason.size() <= CALIPER_NET_TEXT_MAX);
    CHECK(caliper_net::valid_utf8(reason.data(), reason.size()));
    CHECK(source.sent.empty());
}

TEST_CASE("live/controls: interpretation capability refusal preserves completed replies") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    const auto queued = controls.interpret("trace.status", Json::object(), 0);
    REQUIRE(queued.find("request_id"));
    const auto id = static_cast<uint32_t>(queued.find("request_id")->as_double());
    source.reply(id, "ok");
    source.replies.back().result = Json::object();
    controls.update(&source, 1);
    const auto completed = controls.interpret("trace.status", Json::object(), id);
    source.interpretation = false;
    const auto refused = controls.interpret("trace.status", Json::object(), 0);
    REQUIRE(refused.find("error"));
    CHECK(refused.find("error")->find("code")->as_string() == "interpret.unsupported");
    CHECK(source.sent.size() == 1);
    CHECK(controls.interpret("trace.status", Json::object(), id) == completed);
}

TEST_CASE("live/controls: protocol errors complete interpretation requests by ID") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    const auto result = controls.interpret("trace.status", Json::object(), 0);
    const auto id = static_cast<uint32_t>(result.find("request_id")->as_double());
    source.reply(id, "error", Json(), "bad_request");
    source.replies.back().op.clear(); // ERROR identifies CONTROL and request ID, without an operation.
    controls.update(&source, 1);
    const auto final = controls.interpret("trace.status", Json::object(), id);
    REQUIRE(final.find("error"));
    CHECK(final.find("error")->find("code")->as_string() == "bad_request");
    source.reply(id, "queued");
    controls.update(&source, 2);
    CHECK(controls.interpret("trace.status", Json::object(), id) == final);
}

TEST_CASE("live/controls: protocol errors complete parameter and action requests by ID") {
    ScriptedSource source;
    source.controls_now(CALIPER_NET_RUN_RUNNING, 0.001);
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    REQUIRE(controls.set("lr", Json(0.02)));
    REQUIRE(controls.run("save"));
    const auto queued = controls.interpret("trace.status", Json::object(), 0);
    const auto interpretation_id = static_cast<uint32_t>(queued.find("request_id")->as_double());
    source.reply(2, CALIPER_NET_STATUS_QUEUED);
    controls.update(&source, 1);
    REQUIRE(controls.param_waiting(controls.state().params[0]));
    REQUIRE(controls.action_busy(controls.state().actions[0]));
    source.reply(2, CALIPER_NET_STATUS_ERROR, Json(), CALIPER_NET_ERR_ACTION_FAILED);
    source.replies.back().op.clear();
    source.replies.back().name.clear();
    controls.update(&source, 2);
    CHECK_FALSE(controls.action_busy(controls.state().actions[0]));
    REQUIRE(controls.action_result("save"));
    CHECK(controls.action_result("save")->error);
    CHECK(controls.action_result("save")->text == "action_failed: refused");
    CHECK(controls.param_waiting(controls.state().params[0]));
    CHECK(controls.interpret("trace.status", Json::object(), interpretation_id) == queued);
    source.reply(1, CALIPER_NET_STATUS_ERROR, Json(), CALIPER_NET_ERR_BAD_VALUE);
    source.replies.back().op.clear();
    source.replies.back().name.clear();
    controls.update(&source, 3);
    CHECK_FALSE(controls.param_waiting(controls.state().params[0]));
    CHECK(controls.shown_value(controls.state().params[0]).as_double() == 0.001);
    CHECK(controls.notice().text == "set lr: bad_value: refused");
    CHECK(controls.counts().replies == 3);
    CHECK(controls.counts().refused == 2);
    CHECK(controls.interpret("trace.status", Json::object(), interpretation_id) == queued);
}

TEST_CASE("live/controls: protocol errors preserve newer parameter edits") {
    ScriptedSource source;
    source.controls_now(CALIPER_NET_RUN_RUNNING, 0.001);
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    REQUIRE(controls.set("lr", Json(0.02)));
    controls.update(&source, kMs);
    REQUIRE(controls.set("lr", Json(0.03)));
    REQUIRE(source.sent.size() == 1);
    source.reply(1, CALIPER_NET_STATUS_ERROR, Json(), CALIPER_NET_ERR_BAD_VALUE);
    source.replies.back().op.clear();
    controls.update(&source, 2 * kMs);
    CHECK(controls.param_waiting(controls.state().params[0]));
    CHECK(controls.shown_value(controls.state().params[0]).as_double() == 0.03);
    controls.update(&source, 40 * kMs);
    REQUIRE(source.sent.size() == 2);
    CHECK(source.sent.back().value.as_double() == 0.03);
    source.reply(1, CALIPER_NET_STATUS_ERROR, Json(), CALIPER_NET_ERR_BAD_VALUE);
    source.replies.back().op.clear();
    controls.update(&source, 41 * kMs);
    CHECK(controls.param_waiting(controls.state().params[0]));
    source.reply(2, CALIPER_NET_STATUS_OK, Json(0.03));
    controls.update(&source, 42 * kMs);
    source.controls_now(CALIPER_NET_RUN_RUNNING, 0.03);
    controls.update(&source, 43 * kMs);
    CHECK_FALSE(controls.param_waiting(controls.state().params[0]));
    CHECK(controls.shown_value(controls.state().params[0]).as_double() == 0.03);
}

TEST_CASE("live/controls: protocol errors retain transport operation names") {
    ScriptedSource source;
    source.controls_now(CALIPER_NET_RUN_RUNNING, 0.001);
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    REQUIRE(controls.pause());
    REQUIRE(controls.resume());
    REQUIRE(controls.step(1));
    Json body = Json::object();
    body.set("clear", "head");
    REQUIRE(controls.intervene(body));
    const char* expected[] = {"pause", "resume", "step", "intervene head"};
    for (uint32_t id = 1; id <= 4; ++id) {
        source.reply(id, CALIPER_NET_STATUS_ERROR, Json(), CALIPER_NET_ERR_FORBIDDEN);
        source.replies.back().op.clear();
        controls.update(&source, id);
        CHECK(controls.notice().text == std::string(expected[id - 1]) + ": forbidden: refused");
        CHECK(controls.notice().error);
    }
    CHECK(controls.counts().refused == 4);
}

TEST_CASE("live/controls: text drafts submit once on Return or focus loss") {
    ControlsUi ui;
    ui.focus();
    ImGui::GetIO().AddInputCharactersUTF8("A caf"); ui.frame();
    CHECK(ui.source.sent.empty());
    ImGui::GetIO().AddInputCharactersUTF8("\xc3\xa9"); ui.frame();
    CHECK(ui.source.sent.empty());
    SUBCASE("Return") { ui.enter(); }
    SUBCASE("focus loss") { ui.click(30, 110); }
    REQUIRE(ui.source.sent.size() == 1);
    CHECK(ui.source.sent.front().op == CALIPER_NET_OP_SET);
    CHECK(ui.source.sent.front().name == "prompt");
    CHECK(ui.source.sent.front().value.as_string() == "A caf\xc3\xa9");
    ui.click(30, 110);
    CHECK(ui.source.sent.size() == 1);
}

TEST_CASE("live/controls: text byte caps refuse oversized UTF-8 edits without truncation") {
    std::string prefix(CALIPER_NET_PARAM_TEXT_MAX - 1, 'x');
    std::string suffix = "\xc3\xa9";
    SUBCASE("two byte character") {}
    SUBCASE("three byte character") { prefix.pop_back(); suffix = "\xe2\x82\xac"; }
    ControlsUi ui;
    ui.focus();
    ImGui::GetIO().AddInputCharactersUTF8((prefix + suffix).c_str());
    ui.frame();
    CHECK(ui.source.sent.empty());
    ui.enter();
    CHECK(ui.source.sent.empty());
    CHECK(ui.controls.notice().error);
    CHECK(ui.controls.notice().text.find("draft was retained") != std::string::npos);
    ui.click(30, 110);
    CHECK(ui.source.sent.empty());
    CHECK(ui.source.ctl.params.front().value.as_string().empty());
    ui.focus();
    REQUIRE(ImGui::GetCurrentContext()->InputTextState.TextA.Data);
    CHECK(std::string(ImGui::GetCurrentContext()->InputTextState.TextA.Data) == prefix + suffix);
    ImGui::GetIO().AddKeyEvent(ImGuiKey_End, true); ui.frame();
    ImGui::GetIO().AddKeyEvent(ImGuiKey_End, false); ui.frame();
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Backspace, true); ui.frame();
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Backspace, false); ui.frame();
    ui.enter();
    REQUIRE(ui.source.sent.size() == 1);
    CHECK(ui.source.sent.back().value.as_string() == prefix);
}

TEST_CASE("live/controls: a session switch discards the active text draft") {
    ControlsUi ui;
    ui.focus();
    ImGui::GetIO().AddInputCharactersUTF8("old draft"); ui.frame();
    REQUIRE(ui.source.sent.empty());
    SUBCASE("session switch with the same controls version") { ui.source.session = "other"; }
    SUBCASE("reset") { ui.controls.reset(); }
    SUBCASE("detach") { ui.controls.update(nullptr, ui.source.clock_ns); }
    ui.source.ctl.params.front().value = Json("new prompt");
    ui.frame();
    ui.enter();
    ui.click(30, 110);
    CHECK(ui.source.sent.empty());
    CHECK(ui.controls.shown_value(ui.controls.state().params.front()).as_string() == "new prompt");
    ui.focus();
    ui.enter();
    CHECK(ui.source.sent.empty());
}

TEST_CASE("live/controls: full text values survive focus and commit unchanged") {
    std::string value;
    for (unsigned i = 0; i < 2048; ++i) value += "\xc3\xa9";
    SUBCASE("UTF-8 byte limit") {}
    SUBCASE("existing multiline value") { value = "first line\nsecond line"; }
    ControlsUi ui(value);
    ui.focus();
    ui.enter();
    ui.click(30, 110);
    CHECK(ui.source.sent.empty());
    CHECK(ui.source.ctl.params.front().value.as_string() == value);
}

TEST_CASE("live/controls: text drafts survive local and producer refusals") {
    ControlsUi ui;
    bool asynchronous = false;
    SUBCASE("local refusal") { ui.source.send_failure = "queue full"; }
    SUBCASE("producer refusal") { asynchronous = true; }
    ui.focus();
    ImGui::GetIO().AddInputCharactersUTF8("A caf\xc3\xa9");
    ui.frame();
    ui.enter();
    if (asynchronous) {
        REQUIRE(ui.source.sent.size() == 1);
        ui.source.reply(1, CALIPER_NET_STATUS_ERROR, {}, CALIPER_NET_ERR_BAD_VALUE);
    }
    ui.click(30, 110);
    CHECK(ui.controls.notice().error);
    CHECK_FALSE(ui.controls.param_error("prompt").empty());
    CHECK_FALSE(ui.controls.param_waiting(ui.controls.state().params.front()));
    ui.source.ctl.params.front().value = Json("A caf\xc3\xa9");
    ++ui.source.ctl.version;
    ui.frame();
    ui.source.ctl.params.front().value = Json("background");
    ++ui.source.ctl.version;
    ui.frame();
    ui.focus();
    REQUIRE(ImGui::GetCurrentContext()->InputTextState.TextA.Data);
    CHECK(std::string(ImGui::GetCurrentContext()->InputTextState.TextA.Data) == "A caf\xc3\xa9");
    ui.source.send_failure.clear();
    ui.enter();
    REQUIRE(ui.source.sent.size() == (asynchronous ? 2 : 1));
    CHECK(ui.source.sent.back().value.as_string() == "A caf\xc3\xa9");
    CHECK(ui.controls.param_error("prompt").empty());
    ui.click(30, 110);
    ui.focus();
    ui.enter();
    CHECK(ui.source.sent.size() == (asynchronous ? 2 : 1));
    ui.click(30, 110);
    ui.source.reply(ui.source.sent.back().id, CALIPER_NET_STATUS_OK, Json("A caf\xc3\xa9"));
    ui.frame();
    ui.source.ctl.params.front().pending = Json("A caf\xc3\xa9");
    ++ui.source.ctl.version;
    ui.frame();
    ui.source.ctl.params.front().pending = {};
    ui.source.ctl.params.front().value = Json("accepted then changed");
    ++ui.source.ctl.version;
    ui.frame();
    ui.focus();
    REQUIRE(ImGui::GetCurrentContext()->InputTextState.TextA.Data);
    CHECK(std::string(ImGui::GetCurrentContext()->InputTextState.TextA.Data) == "accepted then changed");
}

TEST_CASE("live/controls: a local send refusal returns failure without a pending value") {
    ScriptedSource source;
    source.controls_now(CALIPER_NET_RUN_RUNNING, 0.001);
    source.send_failure = "queue full";
    caliper_live::RunControls controls;
    controls.update(&source, kMs);
    CHECK_FALSE(controls.set("lr", Json(0.02)));
    CHECK_FALSE(controls.param_waiting(controls.state().params.front()));
    CHECK(controls.param_error("lr") == "set lr: queue full");
}

TEST_CASE("live/controls: unnamed sources retain text drafts across frames") {
    ControlsUi ui;
    ui.source.session.clear();
    ui.frame();
    ui.focus();
    ImGui::GetIO().AddInputCharactersUTF8("draft");
    ui.frame();
    ui.frame();
    ui.enter();
    REQUIRE(ui.source.sent.size() == 1);
    CHECK(ui.source.sent.back().value.as_string() == "draft");
}

TEST_CASE("live/controls: reply queries stay within their admitted method and run") {
    ScriptedSource source, other;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    Json params = Json::object(); params.set("prompt", "fixture");
    const auto queued = controls.interpret("trace.run", params, 0);
    const auto id = static_cast<uint32_t>(queued.find("request_id")->as_double());
    const auto code = [](const Json& result) { return result.find("error")->find("code")->as_string(); };
    CHECK(code(controls.interpret("trace.run", Json::object(), id + 1)) == "interpret.unknown_request");
    CHECK(code(controls.interpret("trace.validate", Json::object(), id)) == "interpret.unknown_request");
    CHECK(code(controls.interpret("trace.run", params, id)) == "command.invalid_args");
    CHECK(controls.interpret("trace.run", Json::object(), id).find("pending")->as_bool());
    CHECK(source.sent.size() == 1);
    SUBCASE("different source") { controls.update(&other, 1); }
    SUBCASE("new run on the same source") { ++source.started; controls.update(&source, 1); }
    SUBCASE("different session with the same start and process") { source.session = "other"; controls.update(&source, 1); }
    CHECK(code(controls.interpret("trace.run", Json::object(), id)) == "interpret.unknown_request");
    CHECK(source.sent.size() == 1);
    CHECK(other.sent.empty());
}

TEST_CASE("live/controls: completed replies require the same concrete session") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    const auto queued = controls.interpret("trace.status", Json::object(), 0);
    const auto id = static_cast<uint32_t>(queued.find("request_id")->as_double());
    source.reply(id, "ok");
    source.replies.back().result = Json::object();
    controls.update(&source, 1);
    const auto final = controls.interpret("trace.status", Json::object(), id);
    REQUIRE_FALSE(final.find("pending")->as_bool());
    controls.update(&source, 2);
    CHECK(controls.interpret("trace.status", Json::object(), id) == final);
    SUBCASE("session switch before update") { source.session = "other"; }
    SUBCASE("unknown session before update") { source.session.clear(); }
    SUBCASE("session switch after update") { source.session = "other"; controls.update(&source, 3); }
    const auto result = controls.interpret("trace.status", Json::object(), id);
    CHECK(result.find("error")->find("code")->as_string() == "interpret.unknown_request");
    CHECK(source.sent.size() == 1);
}

TEST_CASE("live/controls: only interpretation errors without IDs end queued interpretation requests") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    const auto finished = controls.interpret("trace.status", Json::object(), 0);
    const auto first = static_cast<uint32_t>(finished.find("request_id")->as_double());
    source.reply(first, "ok");
    source.replies.back().result = Json::object();
    controls.update(&source, 1);
    const auto final = controls.interpret("trace.status", Json::object(), first);
    const auto waiting = controls.interpret("trace.status", Json::object(), 0);
    const auto second = static_cast<uint32_t>(waiting.find("request_id")->as_double());
    const auto another = controls.interpret("feature.dictionary", Json::object(), 0);
    const auto third = static_cast<uint32_t>(another.find("request_id")->as_double());
    caliper_live::ControlReply error;
    error.status = CALIPER_NET_STATUS_ERROR;
    error.error_code = CALIPER_NET_ERR_BAD_REQUEST;
    error.error_message = "The producer decoder refused a message.";
    source.replies.push_back(error);
    controls.update(&source, 2);
    CHECK(controls.interpret("trace.status", Json::object(), first) == final);
    CHECK(controls.interpret("trace.status", Json::object(), second) == waiting);
    CHECK(controls.interpret("feature.dictionary", Json::object(), third) == another);
    error.op = CALIPER_NET_OP_INTERPRET;
    source.replies.push_back(error);
    controls.update(&source, 3);
    const auto result = controls.interpret("trace.status", Json::object(), second);
    REQUIRE(result.find("error"));
    CHECK(result.find("error")->find("code")->as_string() == CALIPER_NET_ERR_BAD_REQUEST);
    CHECK(controls.interpret("feature.dictionary", Json::object(), third) == result);
    source.reply(second, "queued");
    controls.update(&source, 3);
    CHECK(controls.interpret("trace.status", Json::object(), second) == result);
}

TEST_CASE("live/controls: session exit ends pending queries and retains final replies") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    const auto completed = controls.interpret("trace.status", Json::object(), 0);
    const auto first = static_cast<uint32_t>(completed.find("request_id")->as_double());
    const auto pending = controls.interpret("feature.dictionary", Json::object(), 0);
    const auto second = static_cast<uint32_t>(pending.find("request_id")->as_double());
    source.reply(first, "ok");
    source.replies.back().result = Json::object();
    source.alive = false;
    SUBCASE("frame update") { controls.update(&source, 1); }
    SUBCASE("direct query") {}
    const auto final = controls.interpret("trace.status", Json::object(), first);
    REQUIRE(final.find("pending"));
    CHECK_FALSE(final.find("pending")->as_bool());
    const auto closed = controls.interpret("feature.dictionary", Json::object(), second);
    REQUIRE(closed.find("error"));
    CHECK(closed.find("error")->find("code")->as_string() == CALIPER_NET_ERR_NOT_ATTACHED);
    CHECK(controls.interpret("trace.status", Json::object(), 0).find("error"));
    source.alive = true;
    source.reply(second, "queued");
    controls.update(&source, 2);
    CHECK(controls.interpret("feature.dictionary", Json::object(), second) == closed);
}

TEST_CASE("live/controls: run.eval coalesces rapid calls latest-wins without interpret.busy") {
    auto eval_params = [](float value) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, 4);
        const uint8_t raw[4] = {uint8_t(bits & 0xffu), uint8_t((bits >> 8) & 0xffu),
                                uint8_t((bits >> 16) & 0xffu), uint8_t((bits >> 24) & 0xffu)};
        Json params = Json::object();
        Json shape = Json::array();
        shape.push(1);
        Json chunks = Json::array();
        chunks.push(caliper_net::base64_encode(raw, 4));
        params.set("shape", shape);
        params.set("data_b64", chunks);
        return params;
    };

    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);

    // First call dispatches immediately onto the wire.
    const Json p0 = eval_params(0.0f);
    const auto first = controls.interpret("run.eval", p0, 0);
    REQUIRE(first.find("request_id"));
    CHECK(first.find("pending")->as_bool());
    const auto wire_id_1 = static_cast<uint32_t>(first.find("request_id")->as_double());
    REQUIRE(source.sent.size() == 1);

    // A queued wire acknowledgement keeps request 1 in flight.
    source.reply(wire_id_1, CALIPER_NET_STATUS_QUEUED);
    controls.update(&source, 1);
    CHECK(source.sent.size() == 1);

    // 1,000 rapid frames coalesce into a single pending slot with zero extra wire frames and zero interpret.busy.
    uint32_t prev_alias = 0;
    uint32_t last_alias = 0;
    Json last_params;
    for (int i = 1; i <= 1000; ++i) {
        last_params = eval_params(static_cast<float>(i));
        const auto res = controls.interpret("run.eval", last_params, 0);
        REQUIRE_FALSE(res.find("error"));
        REQUIRE(res.find("request_id"));
        CHECK(res.find("pending")->as_bool());
        if (i == 999) prev_alias = static_cast<uint32_t>(res.find("request_id")->as_double());
        last_alias = static_cast<uint32_t>(res.find("request_id")->as_double());
    }
    CHECK(source.sent.size() == 1);
    // Polling the aliased IDs reports pending before wire_id_1 finishes.
    const auto polled_prev = controls.interpret("run.eval", Json::object(), prev_alias);
    REQUIRE(polled_prev.find("pending"));
    CHECK(polled_prev.find("pending")->as_bool());
    CHECK(static_cast<uint32_t>(polled_prev.find("request_id")->as_double()) == last_alias);
    // Wrong method cannot poll an eval alias.
    CHECK(controls.interpret("feature.dictionary", Json::object(), last_alias)
              .find("error")->find("code")->as_string() == "interpret.unknown_request");

    // Completing wire_id_1 immediately dispatches the latest pending payload (frame 1000) onto the wire.
    source.reply(wire_id_1, CALIPER_NET_STATUS_OK);
    source.replies.back().result = Json::object();
    source.replies.back().result.set("frame", 0);
    controls.update(&source, 2);
    REQUIRE(source.sent.size() == 2);
    CHECK(*source.sent.back().value.find("params") == last_params);

    const auto polled_after_dispatch = controls.interpret("run.eval", Json::object(), last_alias);
    REQUIRE(polled_after_dispatch.find("request_id"));
    CHECK(polled_after_dispatch.find("pending")->as_bool());
    const auto wire_id_2 = static_cast<uint32_t>(polled_after_dispatch.find("request_id")->as_double());
    CHECK(wire_id_2 != wire_id_1);
    CHECK(static_cast<uint32_t>(
              controls.interpret("run.eval", Json::object(), prev_alias).find("request_id")->as_double()) == wire_id_2);

    // Completing wire_id_2 resolves both the wire ID and aliased IDs with the latest result.
    source.reply(wire_id_2, CALIPER_NET_STATUS_OK);
    source.replies.back().result = Json::object();
    source.replies.back().result.set("frame", 1000);
    controls.update(&source, 3);
    const auto final_last = controls.interpret("run.eval", Json::object(), last_alias);
    REQUIRE_FALSE(final_last.find("error"));
    CHECK_FALSE(final_last.find("pending")->as_bool());
    CHECK(final_last.find("result")->find("frame")->as_double() == 1000.0);
    CHECK(controls.interpret("run.eval", Json::object(), prev_alias) == final_last);
    CHECK(controls.interpret("run.eval", Json::object(), wire_id_2) == final_last);

    // After wire_id_2 completes, the next run.eval dispatches immediately as frame 3.
    const auto next = controls.interpret("run.eval", eval_params(2000.0f), 0);
    REQUIRE_FALSE(next.find("error"));
    CHECK(source.sent.size() == 3);
}

TEST_CASE("live/controls: eval eviction prefers failed alias keys over completed wire entries") {
    auto eval_params = [](float value) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, 4);
        const uint8_t raw[4] = {uint8_t(bits & 0xffu), uint8_t((bits >> 8) & 0xffu),
                                uint8_t((bits >> 16) & 0xffu), uint8_t((bits >> 24) & 0xffu)};
        Json params = Json::object();
        Json shape = Json::array();
        shape.push(1);
        Json chunks = Json::array();
        chunks.push(caliper_net::base64_encode(raw, 4));
        params.set("shape", shape);
        params.set("data_b64", chunks);
        return params;
    };

    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);

    // Trigger a failed pending eval so a >= 0x80000000u alias entry is stored alongside wire_id_1.
    const auto first = controls.interpret("run.eval", eval_params(1.0f), 0);
    const auto wire_id_1 = static_cast<uint32_t>(first.find("request_id")->as_double());
    const auto aliased = controls.interpret("run.eval", eval_params(2.0f), 0);
    const auto alias_id = static_cast<uint32_t>(aliased.find("request_id")->as_double());
    REQUIRE(alias_id >= 0x80000000u);

    source.send_failure = "temporary send failure";
    source.reply(wire_id_1, CALIPER_NET_STATUS_OK);
    source.replies.back().result = Json::object();
    source.replies.back().result.set("frame", 1);
    controls.update(&source, 1);
    REQUIRE(controls.interpret("run.eval", Json::object(), alias_id).find("error") != nullptr);

    // Fill the remaining 62 slots with completed wire entries (64 total: wire 1..63 + alias_id).
    source.send_failure.clear();
    for (int i = 0; i < 62; ++i) {
        const auto res = controls.interpret("feature.dictionary", Json::object(), 0);
        REQUIRE_FALSE(res.find("error"));
        const auto wid = static_cast<uint32_t>(res.find("request_id")->as_double());
        source.reply(wid, CALIPER_NET_STATUS_OK);
        source.replies.back().result = Json::object();
        controls.update(&source, static_cast<uint64_t>(2 + i));
    }

    // The 65th request must evict the failed alias entry (>= 0x80000000u) before wire_id_1.
    const auto extra = controls.interpret("run.eval", eval_params(3.0f), 0);
    REQUIRE_FALSE(extra.find("error"));
    CHECK(controls.interpret("run.eval", Json::object(), alias_id)
              .find("error")->find("code")->as_string() == "interpret.unknown_request");
    const auto kept = controls.interpret("run.eval", Json::object(), wire_id_1);
    REQUIRE_FALSE(kept.find("error"));
    CHECK(kept.find("result")->find("frame")->as_double() == 1.0);
}

namespace {
// A run.eval of one float32 value: Draw's full form without a key, a scores request with `key` (empty: none).
Json eval_of(float value, const char* reply = nullptr, const char* key = "") {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const uint8_t raw[4] = {uint8_t(bits & 0xffu), uint8_t((bits >> 8) & 0xffu), uint8_t((bits >> 16) & 0xffu),
                            uint8_t((bits >> 24) & 0xffu)};
    Json params = Json::object();
    Json shape = Json::array();
    shape.push(1);
    Json chunks = Json::array();
    chunks.push(caliper_net::base64_encode(raw, 4));
    params.set("shape", shape);
    params.set("data_b64", chunks);
    if (reply) params.set("reply", reply);
    if (*key) params.set("key", key);
    return params;
}

Json full_request() {
    auto params = eval_of(0, "full", "stroke");
    Json shape = Json::array();
    for (int n : {1, 1, 2, 2}) shape.push(n);
    Json chunks = Json::array();
    chunks.push("AAAAAAAAAAAAAAAAAAAAAA==");
    Json expand = Json::object(), occlude = Json::object();
    occlude.set("size", 1);
    occlude.set("stride", 1);
    occlude.set("fill", -0.25);
    expand.set("occlude", occlude);
    params.set("shape", shape);
    params.set("data_b64", chunks);
    params.set("eval_id", "0123456789abcdef0123456789abcdef");
    params.set("expand", expand);
    return params;
}

uint32_t request_of(const Json& out) {
    REQUIRE_MESSAGE(!out.find("error"), out.dump());
    return static_cast<uint32_t>(out.find("request_id")->as_double());
}

void finish(ScriptedSource& source, uint32_t wire_id, double frame) {
    source.reply(wire_id, CALIPER_NET_STATUS_OK);
    source.replies.back().result = Json::object();
    source.replies.back().result.set("frame", frame);
}
}  // namespace

TEST_CASE("live/controls: run.eval keeps one request in flight and one waiting for each key") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);

    // Two keys go on the wire at once: neither waits behind the other.
    const uint32_t a1 = request_of(controls.interpret("run.eval", eval_of(1, "scores", "a"), 0));
    const uint32_t b1 = request_of(controls.interpret("run.eval", eval_of(2, "scores", "b"), 0));
    REQUIRE(source.sent.size() == 2);
    CHECK(a1 == 1);
    CHECK(b1 == 2);

    // A newer request of key a replaces the waiting request of key a only.
    const auto waiting_a = controls.interpret("run.eval", eval_of(3, "scores", "a"), 0);
    CHECK(waiting_a.find("pending")->as_bool());
    const uint32_t a2 = request_of(waiting_a);
    const uint32_t b2 = request_of(controls.interpret("run.eval", eval_of(4, "scores", "b"), 0));
    const uint32_t a3 = request_of(controls.interpret("run.eval", eval_of(5, "scores", "a"), 0));
    CHECK(source.sent.size() == 2);
    CHECK(request_of(controls.interpret("run.eval", Json::object(), a2)) == a3);
    CHECK(request_of(controls.interpret("run.eval", Json::object(), b2)) == b2);

    // The reply of key b sends the waiting request of key b, and the reply of key a the newest of key a.
    finish(source, b1, 2);
    controls.update(&source, 1);
    REQUIRE(source.sent.size() == 3);
    CHECK(*source.sent.back().value.find("params") == eval_of(4, "scores", "b"));
    finish(source, a1, 1);
    controls.update(&source, 2);
    REQUIRE(source.sent.size() == 4);
    CHECK(*source.sent.back().value.find("params") == eval_of(5, "scores", "a"));

    // The alias of a replaced request resolves to the newer request of its own key, never to another key.
    CHECK(request_of(controls.interpret("run.eval", Json::object(), a2)) == 4);
    CHECK(request_of(controls.interpret("run.eval", Json::object(), a3)) == 4);
    CHECK(request_of(controls.interpret("run.eval", Json::object(), b2)) == 3);
    finish(source, 3, 40);
    finish(source, 4, 50);
    controls.update(&source, 3);
    for (const auto& [alias, frame] : {std::pair{a2, 50.0}, {a3, 50.0}, {b2, 40.0}}) {
        const auto done = controls.interpret("run.eval", Json::object(), alias);
        REQUIRE_FALSE(done.find("error"));
        CHECK_FALSE(done.find("pending")->as_bool());
        CHECK(done.find("result")->find("frame")->as_double() == frame);
    }
    // Each key is free again: its next request goes on the wire at once.
    request_of(controls.interpret("run.eval", eval_of(6, "scores", "b"), 0));
    CHECK(source.sent.size() == 5);
}

TEST_CASE("live/net: owned delivery follows the subscription and reserves the terminal control") {
    using Signal = caliper_live::EvaluationEvent;
    FailSecondMetalAllocation device;
    if (!device.has_gpu()) CALIPER_SKIP_NO_GPU("no Metal device for the receiver's snapshot slots");
    REQUIRE(device.get());
    const std::string name = "eval.own1.stroke";
    FakeProducer producer;
    auto offer = producer.views.at(0);
    offer.set("name", name);
    producer.views = Json::array();
    producer.views.push(offer);
    producer.welcome_caps = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_INTERPRETATION,
                             CALIPER_NET_CAP_EVAL_FULL_OCCLUDE};
    producer.refuse_subscription = name;
    producer.defer_controls = true;
    producer.start();

    auto sink = std::make_shared<caliper_live::Retention>();
    auto watch = std::make_shared<EvaluationProbe>();
    std::condition_variable changed;
    std::deque<Signal::Kind> routes;
    std::vector<std::pair<uint64_t, bool>> packets;
    sink->evaluation = [&](const Signal& event) {
        if (event.kind == Signal::Packet)
            packets.emplace_back(event.seq, event.snapshot != nullptr);
        else if (event.kind != Signal::Connection) {
            routes.push_back(event.kind);
            changed.notify_all();
        }
        return true;
    };
    sink->evaluation_control = [&](const std::string& view, const std::string& id) {
        return view == name && id == "0123456789abcdef0123456789abcdef" ? watch : nullptr;
    };
    std::string why;
    auto source = caliper_live::open_net_source(producer.url(), device.get(), &why, sink);
    REQUIRE_MESSAGE(source, why);
    const auto expect = [&](Signal::Kind expected) {
        std::unique_lock<std::mutex> lock(sink->mutex);
        changed.wait(lock, [&] { return !routes.empty(); });
        REQUIRE(routes.front() == expected);
        routes.pop_front();
    };
    expect(Signal::Pending);
    expect(Signal::Refused);
    REQUIRE(source->supports_full_occlusion());
    const auto first = producer.call([&](FakeProducer& f) {
        f.replace_views(f.views);
        return f.sub_of.at(name);
    });
    REQUIRE(producer.fence(1));
    producer.call([&](FakeProducer& f) {
        CHECK(f.subscribes.at(name) == 1);
        CHECK(std::count(f.hello_caps.begin(), f.hello_caps.end(), CALIPER_NET_CAP_EVAL_FULL_OCCLUDE) == 1);
        f.refuse_subscription.clear();
        offer.set("id", 2);
        Json next = Json::array();
        next.push(offer);
        f.replace_views(next);
        return 0;
    });
    expect(Signal::Removed);
    expect(Signal::Pending);
    expect(Signal::Open);
    const auto second = producer.call([&](FakeProducer& f) {
        auto snap = f.snap(name, CALIPER_NET_KIND_HEATMAP);
        float values[] = {1, 2, 3, 4};
        snap.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {2, 2}, values, sizeof(values));
        const auto sub = snap.sub;
        snap.sub = first;
        f.send(snap);
        snap.sub = sub;
        for (uint64_t seq : {1, 2, 3}) {
            snap.seq = seq;
            f.send(snap);
        }
        // The codec rejects this rank. The receiver still has the raw section and route.
        Json meta = Json::object();
        meta.set("sub", sub);
        meta.set("view", name);
        meta.set("seq", 4);
        meta.set("stamp_ns", 1);
        meta.set("kind", (int)CALIPER_NET_KIND_HEATMAP);
        meta.set("data_view", Json::object());
        snap.data.shape = {4};
        std::vector<uint8_t> bytes;
        REQUIRE(wire::encode_frame(CALIPER_NET_MSG_SNAPSHOT, meta, {snap.data}, &bytes));
        f.send_raw(bytes);
        wire::Error loss;
        loss.in_reply_to = CALIPER_NET_MSG_SNAPSHOT;
        loss.code = CALIPER_NET_ERR_INTERNAL;
        loss.sub = sub;
        loss.view = "eval.own1.foreign";
        f.send(loss);
        loss.view = name;
        f.send(loss);
        return sub;
    });
    REQUIRE(second != first);
    expect(Signal::Broken);
    {
        std::lock_guard<std::mutex> lock(sink->mutex);
        CHECK(packets == std::vector<std::pair<uint64_t, bool>>{{1, true}, {2, false}, {3, true}, {4, false}});
    }

    // Only new demand repairs the subscription. Exercise both transport forms.
    auto sent = std::make_shared<std::promise<void>>();
    producer.call([&](FakeProducer& f) {
        f.control_received = sent;
        return 0;
    });
    caliper_live::RunControls controls;
    controls.update(source.get(), 0);
    auto params = full_request();
    bool section = false;
    SUBCASE("inline control with an identified error") {}
    SUBCASE("binary control with a successful result") { section = true; }
    if (section) {
        params.erase("data_b64");
        params.set("section", "input");
    }
    const auto queued = section
        ? controls.interpret("run.eval", params, 0, {1, 1, 2, 2}, std::make_shared<std::vector<uint8_t>>(16))
        : controls.interpret("run.eval", params, 0);
    const auto request = request_of(queued);
    sent->get_future().get();
    expect(Signal::Pending);
    expect(Signal::Open);
    REQUIRE(watch->request.load() == request);
    producer.call([&](FakeProducer& f) {
        REQUIRE(f.controls_in.size() == 1);
        CHECK(f.controls_in.front().request_id == request);
        CHECK(f.controls_in.front().eval_section.has_value() == section);
        CHECK(f.sub_of.at(name) != second);
        CHECK(std::count(f.unsubscribed.begin(), f.unsubscribed.end(), second) == 1);
        wire::ControlReply reply;
        reply.op = CALIPER_NET_OP_INTERPRET;
        reply.request_id = request;
        reply.status = CALIPER_NET_STATUS_QUEUED;
        f.send(reply);
        wire::Error refused;
        refused.code = CALIPER_NET_ERR_BAD_REQUEST;
        refused.in_reply_to = CALIPER_NET_MSG_CONTROL;
        refused.request_id = request;
        if (section) {
            reply.status = CALIPER_NET_STATUS_OK;
            reply.result = Json::object();
            reply.result.set("eval_id", "0123456789abcdef0123456789abcdef");
            f.send(reply);
        }
        f.send(refused);
        // Fill the receiver's ordinary kMaxReplies queue before its first drain.
        reply.status = CALIPER_NET_STATUS_QUEUED;
        reply.result = Json();
        for (uint32_t i = 1; i <= 256; ++i) {
            reply.request_id = request + i;
            f.send(reply);
        }
        return 0;
    });
    REQUIRE(producer.fence(1));
    CHECK(watch->terminal.load() == (section ? 1 : -1));
    controls.update(source.get(), 1);
    const auto done = controls.interpret("run.eval", Json::object(), request);
    if (section) {
        REQUIRE(done.find("pending"));
        CHECK_FALSE(done.find("pending")->as_bool());
        CHECK(*done.find("result")->find("eval_id") == *params.find("eval_id"));
    } else {
        REQUIRE(done.find("error"));
        CHECK(done.find("error")->find("code")->as_string() == CALIPER_NET_ERR_BAD_REQUEST);
    }
    CHECK(source->take_control_replies().empty());
    const auto connection = source->control_connection();
    producer.call([&](FakeProducer& f) {
        f.send(wire::Views{});
        f.replace_views(f.views);
        return 0;
    });
    expect(Signal::Pending);
    expect(Signal::Open);
    CHECK(source->control_connection() != connection);
}

TEST_CASE("live/controls: full occlusion checks support and the deferred watch at dispatch") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    source.connection = 7;
    controls.update(&source, 0);
    const auto unsupported = controls.interpret("run.eval", full_request(), 0);
    REQUIRE(unsupported.find("error"));
    CHECK(unsupported.find("error")->find("code")->as_string() == "program.resources_unavailable");
    CHECK(unsupported.find("error")->find("message")->as_string() ==
          "This model cannot show live stroke evidence. Your drawing is still here.");
    REQUIRE(source.sent.empty());
    source.occlusion = true;
    auto previous = eval_of(1, "full", "stroke");
    previous.set("eval_id", std::string(32, 'b'));
    const auto first = request_of(controls.interpret("run.eval", previous, 0));
    const auto alias = request_of(controls.interpret("run.eval", full_request(), 0));
    REQUIRE(source.sent.size() == 1);
    SUBCASE("revoked worker") { source.evaluation->live = false; }
    SUBCASE("withdrawn capability") { source.occlusion = false; }
    SUBCASE("withdrawn interpretation support") { source.interpretation = false; source.occlusion = false; }
    SUBCASE("reconnected session with unchanged metadata") { ++source.connection; }
    SUBCASE("dispatch uses the actual control ID and retains the reply until poll") {
        finish(source, first, 1);
        controls.update(&source, 1);
        REQUIRE(source.sent.size() == 2);
        const auto id = source.sent.back().id;
        CHECK(id != alias);
        CHECK(request_of(controls.interpret("run.eval", Json::object(), alias)) == id);
        source.reply(id, CALIPER_NET_STATUS_QUEUED);
        controls.update(&source, 2);
        CHECK(source.evaluation->terminal.load() == 0);
        source.reply(id, CALIPER_NET_STATUS_ERROR, {}, CALIPER_NET_ERR_BAD_REQUEST);
        source.replies.back().op.clear();
        controls.update(&source, 3);
        CHECK(source.evaluation->terminal.load() == -1);
        for (std::size_t i = 0; i < caliper_live::kMaxInterpretations; ++i) {
            const auto other = request_of(controls.interpret("trace.status", Json::object(), 0));
            finish(source, other, 2);
            controls.update(&source, 4 + i);
        }
        const auto result = controls.interpret("run.eval", Json::object(), alias);
        REQUIRE(result.find("error"));
        CHECK(result.find("error")->find("code")->as_string() == CALIPER_NET_ERR_BAD_REQUEST);
        return;
    }
    finish(source, first, 1);
    source.replies.back().connection = 7;
    controls.update(&source, 1);
    CHECK(source.sent.size() == 1);
    const auto failed = controls.interpret("run.eval", Json::object(), alias);
    REQUIRE(failed.find("error"));
    if (!source.occlusion) CHECK(*failed.find("error") == *unsupported.find("error"));
    CHECK(source.evaluation->terminal.load() == -1);
}

TEST_CASE("live/controls: a retired display still drains its wire request before the next issue") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    source.occlusion = true;
    source.connection = 4;
    controls.update(&source, 0);
    const auto first = request_of(controls.interpret("run.eval", full_request(), 0));
    source.evaluation->live = false;
    auto next = full_request();
    next.set("eval_id", std::string(32, 'b'));
    source.evaluation = std::make_shared<EvaluationProbe>();
    const auto alias = request_of(controls.interpret("run.eval", next, 0));
    caliper_live::ControlReply stale;
    stale.connection = 3;
    stale.status = CALIPER_NET_STATUS_ERROR;
    stale.op = CALIPER_NET_OP_INTERPRET;
    source.replies.push_back(stale);
    source.reply(first, CALIPER_NET_STATUS_QUEUED);
    controls.update(&source, 1);
    CHECK(source.sent.size() == 1);
    finish(source, first, 1);
    controls.update(&source, 2);
    REQUIRE(source.sent.size() == 2);
    CHECK(*source.sent.back().value.find("params") == next);
    CHECK(request_of(controls.interpret("run.eval", Json::object(), alias)) == source.sent.back().id);
}

TEST_CASE("live/controls: an owned evaluation poll reports a refusal after acknowledgment") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);

    Json params = eval_of(1, "full", "canvas");
    params.set("eval_id", std::string(32, 'a'));
    const auto submitted = controls.interpret("run.eval", params, 0);
    const auto request = request_of(submitted);
    CHECK(submitted.find("pending")->as_bool());
    REQUIRE(source.sent.size() == 1);

    // A producer that accepts the transport request can still refuse its evaluation.
    source.reply(request, CALIPER_NET_STATUS_ERROR);
    source.replies.back().op = CALIPER_NET_OP_INTERPRET;
    source.replies.back().error_code = caliper_codes::kInterpretBadRequest;
    source.replies.back().error_message = "The producer does not support this evaluation format.";
    controls.update(&source, 1);
    const auto polled = controls.interpret("run.eval", Json::object(), request);
    REQUIRE(polled.find("error"));
    CHECK(polled.find("error")->find("code")->as_string() == caliper_codes::kInterpretBadRequest);
    CHECK(source.sent.size() == 1);

    Json evidence = eval_of(1, "scores", "evidence");
    evidence.set("eval_id", std::string(32, 'b'));
    evidence.set("parent_eval_id", std::string(32, 'a'));
    const auto scored = controls.interpret("run.eval", evidence, 0);
    REQUIRE_FALSE(scored.find("error"));
    CHECK(scored.find("pending")->as_bool());
    REQUIRE(source.sent.size() == 2);
    CHECK(*source.sent.back().value.find("params") == evidence);
}

TEST_CASE("live/controls: an unkeyed run.eval and a keyed run.eval do not replace each other") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);

    // Draw's full form, unkeyed, and a keyed scores request are in flight together.
    const uint32_t draw1 = request_of(controls.interpret("run.eval", eval_of(1), 0));
    const uint32_t scan1 = request_of(controls.interpret("run.eval", eval_of(2, "scores", "scan"), 0));
    REQUIRE(source.sent.size() == 2);
    const uint32_t draw2 = request_of(controls.interpret("run.eval", eval_of(3), 0));
    const uint32_t scan2 = request_of(controls.interpret("run.eval", eval_of(4, "scores", "scan"), 0));
    // Without a key, a scores request is the requester of the full form, as before keys: it replaces draw2.
    const uint32_t draw3 = request_of(controls.interpret("run.eval", eval_of(5, "scores"), 0));
    CHECK(source.sent.size() == 2);
    CHECK(request_of(controls.interpret("run.eval", Json::object(), draw2)) == draw3);
    CHECK(request_of(controls.interpret("run.eval", Json::object(), scan2)) == scan2);

    finish(source, draw1, 1);
    controls.update(&source, 1);
    REQUIRE(source.sent.size() == 3);
    CHECK(*source.sent.back().value.find("params") == eval_of(5, "scores"));
    finish(source, scan1, 2);
    controls.update(&source, 2);
    REQUIRE(source.sent.size() == 4);
    CHECK(*source.sent.back().value.find("params") == eval_of(4, "scores", "scan"));
    CHECK(request_of(controls.interpret("run.eval", Json::object(), draw2)) == 3);
    CHECK(request_of(controls.interpret("run.eval", Json::object(), scan2)) == 4);
}

TEST_CASE("live/controls: the keys of run.eval in flight keep the bound of retained requests") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    // live_eval_aliases_max: 64 keys are in flight, and each holds one retained request.
    for (int i = 0; i < 64; ++i) {
        const std::string key = "k" + std::to_string(i);
        request_of(controls.interpret("run.eval", eval_of(float(i), "scores", key.c_str()), 0));
    }
    REQUIRE(source.sent.size() == 64);
    // A new key gets the busy refusal; a key in flight still waits with its newer request.
    const auto busy = controls.interpret("run.eval", eval_of(64, "scores", "k64"), 0);
    REQUIRE(busy.find("error"));
    CHECK(busy.find("error")->find("code")->as_string() == "interpret.busy");
    CHECK(controls.interpret("run.eval", eval_of(65, "scores", "k0"), 0).find("pending")->as_bool());
    CHECK(source.sent.size() == 64);
    // When key k0 is answered, its waiting request goes out, and a new key fits only after another key ends.
    finish(source, 1, 0);
    controls.update(&source, 1);
    REQUIRE(source.sent.size() == 65);
    CHECK(*source.sent.back().value.find("params") == eval_of(65, "scores", "k0"));
    CHECK(controls.interpret("run.eval", eval_of(66, "scores", "k64"), 0).find("error"));
    finish(source, 2, 0);
    controls.update(&source, 2);
    request_of(controls.interpret("run.eval", eval_of(67, "scores", "k64"), 0));
    CHECK(source.sent.size() == 66);
}

namespace {
// The error code of a polled run.eval request, "" when it has none.
std::string eval_error(caliper_live::RunControls& controls, uint32_t id) {
    const auto out = controls.interpret("run.eval", Json::object(), id);
    const Json* error = out.find("error");
    return error ? error->find("code")->as_string() : std::string();
}

// `lanes` keys in flight, each with a waiting request; returns the wire IDs and the waiting aliases.
std::pair<std::vector<uint32_t>, std::vector<uint32_t>> lanes_in_flight(caliper_live::RunControls& controls, int lanes) {
    std::vector<uint32_t> wire, waiting;
    for (int i = 0; i < lanes; ++i) {
        const std::string key = "k" + std::to_string(i);
        wire.push_back(request_of(controls.interpret("run.eval", eval_of(float(i), "scores", key.c_str()), 0)));
    }
    for (int i = 0; i < lanes; ++i) {
        const std::string key = "k" + std::to_string(i);
        waiting.push_back(request_of(controls.interpret("run.eval", eval_of(float(100 + i), "scores", key.c_str()), 0)));
    }
    return {wire, waiting};
}
}  // namespace

TEST_CASE("live/controls: a closed connection ends the requests of every key with an error each can read") {
    // Two keys, and 64 keys, which fill the 64 retained requests: no failure may evict another.
    for (const int lanes : {2, 64}) {
        INFO("lanes " << lanes);
        ScriptedSource source;
        caliper_live::RunControls controls;
        controls.update(&source, 0);
        const auto [wire, waiting] = lanes_in_flight(controls, lanes);
        REQUIRE(source.sent.size() == size_t(lanes));
        source.alive = false;
        controls.update(&source, 1);
        for (int i = 0; i < lanes; ++i) {
            INFO("key k" << i);
            CHECK(eval_error(controls, wire[size_t(i)]) == CALIPER_NET_ERR_NOT_ATTACHED);
            CHECK(eval_error(controls, waiting[size_t(i)]) == CALIPER_NET_ERR_NOT_ATTACHED);
        }
    }
}

TEST_CASE("live/controls: an interpretation error without an ID ends the requests of every key with that error") {
    for (const int lanes : {2, 64}) {
        INFO("lanes " << lanes);
        ScriptedSource source;
        caliper_live::RunControls controls;
        controls.update(&source, 0);
        const auto [wire, waiting] = lanes_in_flight(controls, lanes);
        caliper_live::ControlReply error;
        error.op = CALIPER_NET_OP_INTERPRET;
        error.status = CALIPER_NET_STATUS_ERROR;
        error.error_code = CALIPER_NET_ERR_BAD_REQUEST;
        error.error_message = "The producer decoder refused a message.";
        source.replies.push_back(error);
        controls.update(&source, 1);
        for (int i = 0; i < lanes; ++i) {
            INFO("key k" << i);
            CHECK(eval_error(controls, wire[size_t(i)]) == CALIPER_NET_ERR_BAD_REQUEST);
            CHECK(eval_error(controls, waiting[size_t(i)]) == CALIPER_NET_ERR_BAD_REQUEST);
        }
        // Every key is free again.
        request_of(controls.interpret("run.eval", eval_of(1, "scores", "k0"), 0));
        CHECK(source.sent.size() == size_t(lanes) + 1);
    }
}

TEST_CASE("live/controls: the aliases of all keys share one table of the newest 64") {
    ScriptedSource source;
    caliper_live::RunControls controls;
    controls.update(&source, 0);
    request_of(controls.interpret("run.eval", eval_of(1, "scores", "a"), 0));
    const uint32_t b_wire = request_of(controls.interpret("run.eval", eval_of(2, "scores", "b"), 0));
    const uint32_t b1 = request_of(controls.interpret("run.eval", eval_of(3, "scores", "b"), 0));
    const uint32_t b2 = request_of(controls.interpret("run.eval", eval_of(4, "scores", "b"), 0));
    CHECK(request_of(controls.interpret("run.eval", Json::object(), b1)) == b2);
    // 65 replacements of key a fill the table with newer aliases of key a.
    for (int i = 0; i < 66; ++i) request_of(controls.interpret("run.eval", eval_of(float(10 + i), "scores", "a"), 0));
    // The waiting request of key b stays readable; its replaced alias is past the newest 64, as one key's
    // alias is today when 64 newer aliases follow it.
    CHECK(request_of(controls.interpret("run.eval", Json::object(), b2)) == b2);
    CHECK(eval_error(controls, b1) == "interpret.unknown_request");
    finish(source, b_wire, 2);
    controls.update(&source, 1);
    REQUIRE(source.sent.size() == 3);
    CHECK(*source.sent.back().value.find("params") == eval_of(4, "scores", "b"));
    CHECK(request_of(controls.interpret("run.eval", Json::object(), b2)) == 3);
}

TEST_CASE("live/net: read-only connection without WELCOME control still sends run.eval") {
    std::string no_gpu;
    CaliperCore* core = net_core(64, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};
    FakeProducer producer;
    producer.welcome_caps = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_INTERPRETATION};
    producer.welcome_control = false;
    producer.script31 = true;
    producer.defer_controls = true;
    producer.start();
    REQUIRE(caliper_core_live_attach_url(core, producer.url().c_str()) == 1);
    auto* controls = caliper_live_controls(core);
    REQUIRE(controls != nullptr);
    REQUIRE(poll_until(core, [&] { return controls->have(); }));
    CHECK_FALSE(controls->access().allowed);

    Json params = Json::object();
    Json shape = Json::array();
    shape.push(1);
    Json chunks = Json::array();
    chunks.push("AACAPw==");  // little-endian float32 1.0f
    params.set("shape", shape);
    params.set("data_b64", chunks);

    const auto queued = controls->interpret("run.eval", params, 0);
    REQUIRE_FALSE(queued.find("error"));
    REQUIRE(queued.find("request_id"));
    const auto request = static_cast<uint32_t>(queued.find("request_id")->as_double());
    REQUIRE(poll_until(core, [&] {
        return producer.call([&](FakeProducer& f) {
            return !f.controls_in.empty() && f.controls_in.back().request_id == request;
        });
    }));
    const std::string sent_method = producer.call([&](FakeProducer& f) {
        return f.controls_in.back().interpretation.find("method")->as_string();
    });
    CHECK(sent_method == "run.eval");
    guard.close();
}

TEST_CASE("live/net: stamped series deltas fill per-value steps and view step while unstamped series do not") {
    std::string no_gpu;
    CaliperCore* core = net_core(96, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    std::unique_ptr<CaliperCore, decltype(&caliper_core_shutdown)> cleanup(core, &caliper_core_shutdown);

    {
        FakeProducer plain;
        plain.start();
        REQUIRE(caliper_core_live_attach_url(core, plain.url().c_str()) == 1);
        REQUIRE(poll_until(core, [&] { return plain.call([](FakeProducer& f) { return f.sub_of.count("loss"); }) == 1; }));
        plain.call([](FakeProducer& f) {
            f.append({1.0f, 2.0f, 3.0f});
            return 0;
        });
        REQUIRE(poll_until(core, [&] { return values(core, "loss").size() == 3; }));
        std::vector<int64_t> steps;
        REQUIRE(caliper_live_stream(core) != nullptr);
        CHECK_FALSE(caliper_live_stream(core)->series_steps("loss", 0, 3, &steps));
        CHECK(view_info(core, "loss").step == INT64_MIN);
        caliper_core_live_detach(core);
    }

    FakeProducer p;
    Json step = Json::object(), time_tl = Json::object();
    step.set("name", "step");
    step.set("kind", CALIPER_NET_TIMELINE_SEQUENCE);
    time_tl.set("name", "time");
    time_tl.set("kind", CALIPER_NET_TIMELINE_TIME);
    p.timelines = Json::array();
    p.timelines.push(step);
    p.timelines.push(time_tl);
    p.minor = CALIPER_NET_MINOR_3_2;
    p.welcome_caps = {CALIPER_NET_CAP_TIMELINES};
    p.start();
    REQUIRE(caliper_core_live_attach_url(core, p.url().c_str()) == 1);
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.count("loss"); }) == 1; }));

    p.call([](FakeProducer& f) {
        auto send_delta = [&](uint64_t start, uint64_t total, const std::vector<float>& vals,
                              const std::vector<int64_t>& stamps) {
            wire::Series s;
            s.sub = f.sub_of.at("loss");
            s.view = "loss";
            s.start = start;
            s.total = total;
            s.stamp_ns = 1000;
            s.values = wire::Section::make("values", CALIPER_NET_DTYPE_F32, {(int64_t)vals.size()},
                                           vals.data(), vals.size() * sizeof(float));
            s.stamps = wire::Section::make("stamps", CALIPER_NET_DTYPE_I64, {(int64_t)vals.size(), 2},
                                           stamps.data(), stamps.size() * sizeof(int64_t));
            f.send(s);
        };
        send_delta(0, 3, {10.0f, 20.0f, 30.0f}, {0, 100, 1, 200, 4, 400});
        send_delta(2, 4, {35.0f, 40.0f}, {5, 500, 8, 800});
        send_delta(6, 8, {70.0f, 80.0f}, {CALIPER_NET_STAMP_ABSENT, 900, 12, 1200});
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return values(core, "loss").size() == 8; }));

    std::vector<int64_t> steps;
    REQUIRE(caliper_live_stream(core) != nullptr);
    REQUIRE(caliper_live_stream(core)->series_steps("loss", 0, 8, &steps));
    CHECK(steps == std::vector<int64_t>{0, 1, 5, 8, INT64_MIN, INT64_MIN, INT64_MIN, 12});
    CHECK(view_info(core, "loss").step == 12);
}

TEST_CASE("live/net: compact CONTROLS retains session intervention points and clears them on session change") {
    std::string no_gpu;
    CaliperCore* core = net_core(96, 64, &no_gpu);
    if (!core) CALIPER_SKIP_NO_GPU("no embeddable GPU: " << no_gpu);
    CoreGuard guard{core};

    FakeProducer p;
    p.minor = CALIPER_NET_MINOR_3_2;
    p.welcome_caps = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_INTERVENTIONS};
    p.welcome_control = true;
    p.start();
    REQUIRE_MESSAGE(caliper_core_live_attach_url(core, p.url().c_str()) == 1, caliper_core_last_error(core));
    caliper_live::Source* src = caliper_live_stream(core);
    REQUIRE(src != nullptr);
    REQUIRE(poll_until(core, [&] { return p.call([](FakeProducer& f) { return f.sub_of.size(); }) == 5; }));

    auto make_point = [](const char* name) {
        Json pt = Json::object();
        pt.set("point", name);
        pt.set("module", name);
        pt.set("kind", "module");
        return pt;
    };
    auto make_active = [](const char* name, uint64_t since) {
        Json act = Json::object();
        act.set("point", name);
        act.set("op", "ablate");
        act.set("state", "active");
        act.set("since_step", since);
        return act;
    };

    // 1. Full CONTROLS with 2 points.
    p.call([&](FakeProducer& f) {
        wire::Controls c;
        c.run = Json::object();
        c.run.set("state", CALIPER_NET_RUN_RUNNING);
        c.run.set("step", uint64_t(1));
        c.params = Json::array();
        c.actions = Json::array();
        c.interventions = Json::object();
        Json pts = Json::array();
        pts.push(make_point("conv1"));
        pts.push(make_point("fc1"));
        c.interventions.set("points", pts);
        c.interventions.set("active", Json::array());
        f.send(c);
        return 0;
    });
    caliper_live::Controls st;
    REQUIRE(poll_until(core, [&] { return src->controls(&st) && st.step == 1; }));
    REQUIRE(st.interventions.is_object());
    REQUIRE(st.interventions.find("points") != nullptr);
    CHECK(st.interventions.find("points")->size() == 2);

    // 2. Compact CONTROLS omitting points retains prior points and updates active/step.
    p.call([&](FakeProducer& f) {
        wire::Controls c;
        c.run = Json::object();
        c.run.set("state", CALIPER_NET_RUN_RUNNING);
        c.run.set("step", uint64_t(2));
        c.params = Json::array();
        c.actions = Json::array();
        c.interventions = Json::object();
        Json act = Json::array();
        act.push(make_active("conv1", 2));
        c.interventions.set("active", act);
        f.send(c);
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return src->controls(&st) && st.step == 2; }));
    REQUIRE(st.interventions.is_object());
    REQUIRE(st.interventions.find("points") != nullptr);
    CHECK(st.interventions.find("points")->size() == 2);
    CHECK(st.interventions.find("points")->at(0).find("point")->as_string() == "conv1");
    REQUIRE(st.interventions.find("active") != nullptr);
    CHECK(st.interventions.find("active")->size() == 1);

    // 3. Explicit empty points replaces retained points.
    p.call([&](FakeProducer& f) {
        wire::Controls c;
        c.run = Json::object();
        c.run.set("state", CALIPER_NET_RUN_RUNNING);
        c.run.set("step", uint64_t(3));
        c.params = Json::array();
        c.actions = Json::array();
        c.interventions = Json::object();
        c.interventions.set("points", Json::array());
        c.interventions.set("active", Json::array());
        f.send(c);
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return src->controls(&st) && st.step == 3; }));
    REQUIRE(st.interventions.is_object());
    REQUIRE(st.interventions.find("points") != nullptr);
    CHECK(st.interventions.find("points")->size() == 0);

    // 4. Populate points again, reconnect to the same session ID, and verify no UI flicker and no stale points.
    p.call([&](FakeProducer& f) {
        wire::Controls c;
        c.run = Json::object();
        c.run.set("state", CALIPER_NET_RUN_RUNNING);
        c.run.set("step", uint64_t(4));
        c.params = Json::array();
        c.actions = Json::array();
        c.interventions = Json::object();
        Json pts = Json::array();
        pts.push(make_point("conv1"));
        c.interventions.set("points", pts);
        c.interventions.set("active", Json::array());
        f.send(c);
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return src->controls(&st) && st.step == 4; }));
    REQUIRE(st.interventions.find("points")->size() == 1);

    p.call([](FakeProducer& f) {
        f.close(CALIPER_NET_CLOSE_GOING_AWAY);
        return 0;
    });
    REQUIRE(poll_until(core, [&] {
        return p.call([](FakeProducer& f) { return f.hellos == 2 && f.sub_of.size() == 5; }) &&
               status(core).client_alive == 1;
    }));
    // Before the first post-reconnect CONTROLS arrives, controls remain visible without UI flicker.
    REQUIRE(src->controls(&st));
    REQUIRE(st.interventions.is_object());
    REQUIRE(st.interventions.find("points") != nullptr);
    CHECK(st.interventions.find("points")->size() == 1);

    // If the first post-reconnect CONTROLS omits points, it must not inherit pre-disconnect points.
    p.call([&](FakeProducer& f) {
        wire::Controls c;
        c.run = Json::object();
        c.run.set("state", CALIPER_NET_RUN_RUNNING);
        c.run.set("step", uint64_t(5));
        c.params = Json::array();
        c.actions = Json::array();
        c.interventions = Json::object();
        c.interventions.set("active", Json::array());
        f.send(c);
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return src->controls(&st) && st.step == 5; }));
    REQUIRE(st.interventions.is_object());
    REQUIRE(st.interventions.find("points") != nullptr);
    CHECK(st.interventions.find("points")->size() == 0);

    // 5. Repopulate points, then switch sessions via VIEWS: stale points must not carry over.
    p.call([&](FakeProducer& f) {
        wire::Controls c;
        c.run = Json::object();
        c.run.set("state", CALIPER_NET_RUN_RUNNING);
        c.run.set("step", uint64_t(6));
        c.params = Json::array();
        c.actions = Json::array();
        c.interventions = Json::object();
        Json pts = Json::array();
        pts.push(make_point("conv1"));
        c.interventions.set("points", pts);
        c.interventions.set("active", Json::array());
        f.send(c);
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return src->controls(&st) && st.step == 6; }));
    REQUIRE(st.interventions.find("points")->size() == 1);

    p.call([&](FakeProducer& f) {
        wire::Views next;
        next.session = "clp-test-next";
        next.views = f.views;
        f.send(next);
        wire::Controls c;
        c.run = Json::object();
        c.run.set("state", CALIPER_NET_RUN_RUNNING);
        c.run.set("step", uint64_t(1));
        c.params = Json::array();
        c.actions = Json::array();
        c.interventions = Json::object();
        c.interventions.set("active", Json::array());
        f.send(c);
        return 0;
    });
    REQUIRE(poll_until(core, [&] { return src->controls(&st) && st.step == 1 && st.interventions.is_object(); }));
    REQUIRE(st.interventions.find("points") != nullptr);
    CHECK(st.interventions.find("points")->size() == 0);
    guard.close();
}

TEST_CASE("live/net: NetSender coalescing compact CONTROLS onto unsent full CONTROLS preserves points") {
    const std::string token = "sender_coalesce_token-0123456789";
    caliper_net::NetSender sender(
        0, token, R"({"id":"clp-sender-coalesce","script":"train.py","pid":123,"start_unix_ms":1763200000000})",
        R"({"name":"caliper","version":"0"})", {}, 4, 1024, 5000, 30000, 60000);
    sender.enable_controls(true);
    sender.enable_interventions(true);

    Json views = Json::array();
    {
        Json heat = Json::object();
        heat.set("id", 1);
        heat.set("name", "heat");
        heat.set("kind", (int)CALIPER_NET_KIND_HEATMAP);
        Json src = Json::object();
        src.set("name", "w");
        src.set("dtype", "f32");
        Json dims = Json::array();
        for (const char* d : {"rows", "cols"}) {
            Json e = Json::object();
            e.set("name", d);
            e.set("size", 256);
            dims.push(e);
        }
        src.set("dims", dims);
        Json sources = Json::array();
        sources.push(src);
        heat.set("sources", sources);
        views.push(heat);
    }
    sender.set_views_json(views);

    const std::string url =
        "ws://127.0.0.1:" + std::to_string(sender.port()) + "/v3/stream?token=" + token;

    struct TestViewer {
        caliper_net::Client client;
        bool open = false;
        std::vector<wire::Message> inbox;
        void poll() {
            for (auto& e : client.poll(0)) {
                if (e.type == caliper_net::Event::Type::Open) {
                    open = true;
                } else if (e.type == caliper_net::Event::Type::Message) {
                    wire::Message m;
                    if (wire::decode(e.data.data(), e.data.size(), &m).ok()) inbox.push_back(std::move(m));
                }
            }
        }
        void send(const wire::Message& m) {
            std::vector<uint8_t> b;
            REQUIRE(wire::encode(m, &b));
            client.send(b.data(), b.size());
        }
        size_t count_views() const {
            size_t n = 0;
            for (const auto& m : inbox)
                if (std::holds_alternative<wire::Views>(m)) ++n;
            return n;
        }
        const wire::ControlReply* find_reply(uint32_t rid) const {
            for (const auto& m : inbox)
                if (const auto* r = std::get_if<wire::ControlReply>(&m); r && r->request_id == rid) return r;
            return nullptr;
        }
    };

    auto connect_viewer = [&](TestViewer& tv) {
        std::string err;
        REQUIRE_MESSAGE(tv.client.connect(url, &err), err);
        REQUIRE(wait_until([&] {
            tv.poll();
            return tv.open;
        }));
        wire::Hello hello;
        hello.role = CALIPER_NET_ROLE_VIEWER;
        hello.capabilities = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_INTERVENTIONS};
        tv.send(hello);
        REQUIRE(wait_until([&] {
            tv.poll();
            return tv.count_views() >= 1;
        }));
    };

    // Connect slow before probe so slow_conn < probe_conn; NetSender::loop pumps slow before probe.
    TestViewer slow, probe;
    std::vector<caliper_net::ConnId> attached;
    auto drain_attached = [&] {
        for (auto& c : sender.wait_control(0))
            if (c.kind == "attached") attached.push_back(c.conn);
    };
    connect_viewer(slow);
    REQUIRE(wait_until([&] {
        drain_attached();
        return attached.size() == 1;
    }));
    const caliper_net::ConnId slow_conn = attached[0];

    connect_viewer(probe);
    REQUIRE(wait_until([&] {
        drain_attached();
        return attached.size() == 2;
    }));
    const caliper_net::ConnId probe_conn = attached[1];
    REQUIRE(slow_conn < probe_conn);

    uint32_t fence_id = 0;
    auto probe_fence = [&] {
        wire::ControlReply rep;
        rep.request_id = ++fence_id;
        rep.op = CALIPER_NET_OP_PAUSE;
        rep.status = CALIPER_NET_STATUS_OK;
        REQUIRE(sender.send_message(probe_conn, rep));
        REQUIRE(wait_until([&] {
            probe.poll();
            return probe.find_reply(fence_id) != nullptr;
        }));
    };

    // Stop polling slow and fill its socket queue past kRoom (64 KiB) with 256 KiB snapshots.
    REQUIRE(sender.sub_open_json(slow_conn, 1, "heat", CALIPER_NET_KIND_HEATMAP, 1, Json::object(), 1e9, 0));
    auto make_snap = [](uint64_t seq) {
        auto s = std::make_shared<caliper_net::NetSender::Snap>();
        s->view = "heat";
        s->seq = seq;
        s->stamp_ns = seq;
        s->kind = CALIPER_NET_KIND_HEATMAP;
        s->flags = CALIPER_NET_SNAP_AUTO_VMIN | CALIPER_NET_SNAP_AUTO_VMAX;
        s->stats = {0.0, 0.0};
        s->dtype = CALIPER_NET_DTYPE_F32;
        s->shape = {256, 256};
        s->data.assign(256u * 256u * 4u, 0u);
        return s;
    };
    for (uint64_t seq = 1; seq <= 256; ++seq) {
        sender.publish_snap(1, make_snap(seq));
        probe_fence();
        if (sender.data_pending()) break;
    }
    REQUIRE(sender.data_pending());

    auto make_point = [](const char* name) {
        Json pt = Json::object();
        pt.set("point", name);
        pt.set("module", name);
        pt.set("kind", "module");
        return pt;
    };
    auto encode_controls = [](const wire::Controls& c) {
        std::vector<uint8_t> b;
        REQUIRE(wire::encode(wire::Message(c), &b));
        return std::string(reinterpret_cast<const char*>(b.data()), b.size());
    };

    // Queue a full CONTROLS via send_after_views, then coalesce a compact CONTROLS via send before drain.
    sender.set_views_json(views);
    wire::Controls full;
    full.run = Json::object();
    full.run.set("state", CALIPER_NET_RUN_RUNNING);
    full.run.set("step", uint64_t(10));
    full.params = Json::array();
    full.actions = Json::array();
    full.interventions = Json::object();
    Json pts = Json::array();
    pts.push(make_point("conv1"));
    pts.push(make_point("fc1"));
    full.interventions.set("points", pts);
    full.interventions.set("active", Json::array());
    const std::string full_frame = encode_controls(full);

    wire::Controls compact;
    compact.run = Json::object();
    compact.run.set("state", CALIPER_NET_RUN_RUNNING);
    compact.run.set("step", uint64_t(11));
    compact.params = Json::array();
    compact.actions = Json::array();
    compact.interventions = Json::object();
    Json act = Json::array();
    Json active_item = Json::object();
    active_item.set("point", "conv1");
    active_item.set("op", "ablate");
    active_item.set("state", "active");
    active_item.set("since_step", uint64_t(11));
    act.push(active_item);
    compact.interventions.set("active", act);
    const std::string compact_frame = encode_controls(compact);

    REQUIRE(sender.send_after_views(slow_conn, full_frame));
    probe_fence();
    REQUIRE(sender.queued(slow_conn) == 1);

    REQUIRE(sender.send(slow_conn, compact_frame));
    probe_fence();
    CHECK(sender.queued(slow_conn) == 1);
    CHECK(sender.control_bytes(slow_conn) > compact_frame.size());

    // Stop streaming snapshots and drain slow; it must receive the merged step-11 CONTROLS with points.
    sender.sub_close(slow_conn, 1);
    const size_t views_before = slow.count_views();
    REQUIRE(wait_until([&] {
        slow.poll();
        for (const auto& m : slow.inbox)
            if (const auto* c = std::get_if<wire::Controls>(&m))
                if (const Json* st = c->run.find("step"); st && st->as_double() == 11.0) return true;
        return false;
    }, 15000));

    std::vector<const wire::Controls*> controls_seen;
    size_t views_seen = 0;
    size_t views2_idx = slow.inbox.size();
    size_t ctl11_idx = slow.inbox.size();
    for (size_t i = 0; i < slow.inbox.size(); ++i) {
        if (std::holds_alternative<wire::Views>(slow.inbox[i])) {
            ++views_seen;
            if (views_seen == views_before + 1) views2_idx = i;
        } else if (const auto* c = std::get_if<wire::Controls>(&slow.inbox[i])) {
            controls_seen.push_back(c);
            if (const Json* st = c->run.find("step"); st && st->as_double() == 11.0) ctl11_idx = i;
        }
    }
    REQUIRE(views2_idx < slow.inbox.size());
    REQUIRE(ctl11_idx < slow.inbox.size());
    CHECK(views2_idx < ctl11_idx);
    REQUIRE(controls_seen.size() == 1);
    REQUIRE(controls_seen[0]->interventions.is_object());
    REQUIRE(controls_seen[0]->interventions.find("points") != nullptr);
    REQUIRE(controls_seen[0]->interventions.find("points")->size() == 2);
    CHECK(controls_seen[0]->interventions.find("points")->at(0).find("point")->as_string() == "conv1");
    CHECK(controls_seen[0]->interventions.find("points")->at(1).find("point")->as_string() == "fc1");
    REQUIRE(controls_seen[0]->interventions.find("active") != nullptr);
    CHECK(controls_seen[0]->interventions.find("active")->size() == 1);

    // Once drained, a standalone compact CONTROLS stays compact without points.
    REQUIRE(wait_until([&] {
        slow.poll();
        return sender.queued(slow_conn) == 0;
    }));
    compact.run.set("step", uint64_t(12));
    REQUIRE(sender.send(slow_conn, encode_controls(compact)));
    REQUIRE(wait_until([&] {
        slow.poll();
        for (const auto& m : slow.inbox)
            if (const auto* c = std::get_if<wire::Controls>(&m))
                if (const Json* st = c->run.find("step"); st && st->as_double() == 12.0) return true;
        return false;
    }));
    const wire::Controls* ctl12 = nullptr;
    for (const auto& m : slow.inbox)
        if (const auto* c = std::get_if<wire::Controls>(&m))
            if (const Json* st = c->run.find("step"); st && st->as_double() == 12.0) ctl12 = c;
    REQUIRE(ctl12 != nullptr);
    REQUIRE(ctl12->interventions.is_object());
    CHECK(ctl12->interventions.find("points") == nullptr);
    sender.close();
}

#endif  // CALIPER_TEST_ALIVE_NETWORK
