#pragma once
// test_viewer_helper.h: minimal wire protocol v3 WebSocket viewer client for
// testing Caliper::Caliper in cpp/tests/.
#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#include "net/ws.h"

#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace caliper_test {

namespace wire = caliper_net::wire;

inline std::string controls_run_state(const wire::Controls& c) {
    const auto* st = c.run.find("state");
    return (st && st->is_string()) ? st->as_string() : std::string();
}

inline std::optional<int64_t> controls_run_step(const wire::Controls& c) {
    const auto* step = c.run.find("step");
    int64_t value = 0;
    if (step && step->is_int() && step->get_i64(&value)) return value;
    return std::nullopt;
}

inline std::vector<int64_t> json_i64_vec(const caliper_net::Json& arr) {
    std::vector<int64_t> out;
    if (!arr.is_array()) return out;
    for (const auto& item : arr.items()) {
        int64_t v = 0;
        if (item.get_i64(&v)) out.push_back(v);
    }
    return out;
}

struct ReceivedFrame {
    std::shared_ptr<const caliper_net::Bytes> raw;
    wire::Message msg;
};

class TestViewer {
public:
    explicit TestViewer(std::vector<std::string> caps = {
                            CALIPER_NET_CAP_CONTROLS,
                            CALIPER_NET_CAP_SELECTION,
                            CALIPER_NET_CAP_SCENES,
                            CALIPER_NET_CAP_SCENE_PIECES,
                            CALIPER_NET_CAP_TIMELINES,
                            CALIPER_NET_CAP_PROGRAMS,
                            CALIPER_NET_CAP_RESOURCES,
                            CALIPER_NET_CAP_TEXT_PARAMS,
                        })
        : caps_(std::move(caps)) {
        caliper_net::Options opt;
        opt.max_message_bytes = CALIPER_NET_MAX_FRAME_BYTES;
        opt.header_timeout_ms = std::numeric_limits<int>::max();  // the handshake ends on its reply, not a limit
        client_ = std::make_unique<caliper_net::Client>(opt);
    }

    ~TestViewer() { close(); }

    bool connect(const std::string& ws_url, wire::Welcome* out_welcome = nullptr) {
        std::string err;
        if (!client_ || !client_->connect(ws_url, &err, {}, {}, std::numeric_limits<int>::max())) return false;
        while (!welcomed_) {
            if (!pump()) return false;
        }
        if (terminal_) return false;
        if (out_welcome) *out_welcome = welcome_;
        return true;
    }

    bool send(const wire::Message& m) {
        std::vector<uint8_t> bytes;
        std::string err;
        if (!wire::encode(m, &bytes, &err)) return false;
        return client_ && client_->send(std::make_shared<const caliper_net::Bytes>(std::move(bytes)));
    }

    void close() {
        if (!client_) return;
        client_->close(CALIPER_NET_CLOSE_GOING_AWAY, "test done");
        while (client_->state() == caliper_net::Client::State::Closing) client_->poll(-1);
        client_.reset();
    }

    template <typename MsgT>
    bool wait_for(MsgT* out, std::function<bool(const MsgT&)> pred = nullptr,
                  std::shared_ptr<const caliper_net::Bytes>* keep_raw = nullptr) {
        for (;;) {
            for (auto it = inbox_.begin(); it != inbox_.end(); ++it) {
                if (auto* p = std::get_if<MsgT>(&it->msg)) {
                    if (!pred || pred(*p)) {
                        if (keep_raw) *keep_raw = it->raw;
                        if (out) *out = *p;
                        inbox_.erase(it);
                        return true;
                    }
                }
            }
            if (!pump()) return false;
        }
    }

    bool wait_for_any(ReceivedFrame* out) {
        while (inbox_.empty()) {
            if (!pump()) return false;
        }
        if (out) *out = std::move(inbox_.front());
        inbox_.pop_front();
        return true;
    }

    const wire::Welcome& welcome() const { return welcome_; }

private:
    bool pump() {
        using State = caliper_net::Client::State;
        using EventType = caliper_net::Event::Type;
        if (terminal_ || !client_ || client_->state() == State::Idle || client_->state() == State::Closed)
            return false;

        for (auto& e : client_->poll(-1)) {
            if (e.type == EventType::Closed) {
                terminal_ = true;
                break;
            }
            if (e.type == EventType::Open) {
                wire::Hello hello;
                hello.role = CALIPER_NET_ROLE_VIEWER;
                hello.capabilities = caps_;
                hello.software = caliper_net::Json::object();
                hello.software.set("name", "caliper-cpp-test-viewer");
                hello.software.set("version", "0.1.0");
                if (send(hello)) continue;
                terminal_ = true;
                break;
            }
            if (e.type != EventType::Message) continue;

            auto raw = std::make_shared<const caliper_net::Bytes>(std::move(e.data));
            wire::Message msg;
            if (!e.binary || !wire::decode(raw->data(), raw->size(), &msg).ok()) {
                terminal_ = true;
                break;
            }
            if (!welcomed_) {
                if (auto* w = std::get_if<wire::Welcome>(&msg)) {
                    welcome_ = std::move(*w);
                    welcomed_ = true;
                    continue;
                }
                terminal_ = true;
                break;
            }
            // Leave the heartbeat in the inbox for tests that check wire order.
            // A close in this batch can already make a reply impossible.
            if (const auto* ping = std::get_if<wire::Ping>(&msg); ping && client_->state() == State::Open) {
                terminal_ = !send(wire::Pong{ping->nonce});
            }
            const auto* error = std::get_if<wire::Error>(&msg);
            terminal_ = terminal_ || (error && error->fatal) || std::holds_alternative<wire::Bye>(msg);
            inbox_.push_back({std::move(raw), std::move(msg)});
            if (terminal_) break;
        }
        return true;
    }

    std::vector<std::string> caps_;
    std::unique_ptr<caliper_net::Client> client_;
    bool welcomed_ = false;
    bool terminal_ = false;
    wire::Welcome welcome_;
    std::deque<ReceivedFrame> inbox_;
};

}  // namespace caliper_test
