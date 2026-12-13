#pragma once
// test_viewer_helper.h: minimal wire protocol v3 WebSocket viewer client for
// testing Caliper::Caliper in cpp/tests/.
#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#include "net/ws.h"

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../tests/test_wait.h"

namespace caliper_test {

namespace wire = caliper_net::wire;

inline std::string controls_run_state(const wire::Controls& c) {
    const auto* st = c.run.find("state");
    return (st && st->is_string()) ? st->as_string() : std::string();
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
        client_ = std::make_unique<caliper_net::Client>(opt);
    }

    ~TestViewer() { close(); }

    bool connect(const std::string& ws_url, int timeout_ms = 5000, wire::Welcome* out_welcome = nullptr) {
        std::string err;
        if (!client_->connect(ws_url, &err)) return false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms));
        bool sent_hello = false;
        while (std::chrono::steady_clock::now() < deadline) {
            auto evs = client_->poll(20);
            for (auto& e : evs) {
                if (e.type == caliper_net::Event::Type::Open && !sent_hello) {
                    wire::Hello h;
                    h.role = CALIPER_NET_ROLE_VIEWER;
                    h.capabilities = caps_;
                    caliper_net::Json sw = caliper_net::Json::object();
                    sw.set("name", "caliper-cpp-test-viewer");
                    sw.set("version", "0.1.0");
                    h.software = sw;
                    send(h);
                    sent_hello = true;
                } else if (e.type == caliper_net::Event::Type::Message) {
                    auto buf = std::make_shared<const caliper_net::Bytes>(std::move(e.data));
                    wire::Message m;
                    auto r = wire::decode(buf->data(), buf->size(), &m);
                    if (!r.ok()) return false;
                    if (!welcomed_) {
                        if (auto* w = std::get_if<wire::Welcome>(&m)) {
                            welcomed_ = true;
                            welcome_ = *w;
                            if (out_welcome) *out_welcome = *w;
                            continue;
                        }
                        return false;
                    }
                    inbox_.push_back({std::move(buf), std::move(m)});
                } else if (e.type == caliper_net::Event::Type::Closed) {
                    closed_ = true;
                    return false;
                }
            }
            if (welcomed_) return true;
        }
        return false;
    }

    bool send(const wire::Message& m) {
        std::vector<uint8_t> bytes;
        std::string err;
        if (!wire::encode(m, &bytes, &err)) return false;
        return client_->send(std::make_shared<const caliper_net::Bytes>(std::move(bytes)));
    }

    void close() {
        if (client_) {
            client_->close(CALIPER_NET_CLOSE_GOING_AWAY, "test done");
            const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
            while (client_->state() != caliper_net::Client::State::Closed &&
                   std::chrono::steady_clock::now() < end) {
                client_->poll(10);
            }
            client_.reset();
        }
    }

    void pump(int wait_ms = 20) {
        if (!client_) return;
        auto evs = client_->poll(wait_ms);
        for (auto& e : evs) {
            if (e.type == caliper_net::Event::Type::Message) {
                auto buf = std::make_shared<const caliper_net::Bytes>(std::move(e.data));
                wire::Message m;
                auto r = wire::decode(buf->data(), buf->size(), &m);
                if (r.ok()) inbox_.push_back({std::move(buf), std::move(m)});
            } else if (e.type == caliper_net::Event::Type::Closed) {
                closed_ = true;
            }
        }
    }

    template <typename MsgT>
    bool wait_for(MsgT* out, std::function<bool(const MsgT&)> pred = nullptr, int timeout_ms = 5000,
                  std::shared_ptr<const caliper_net::Bytes>* keep_raw = nullptr) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms));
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
            if (std::chrono::steady_clock::now() >= deadline || closed_) return false;
            pump(15);
        }
    }

    bool wait_for_any(ReceivedFrame* out, int timeout_ms = 5000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms));
        for (;;) {
            if (!inbox_.empty()) {
                if (out) *out = std::move(inbox_.front());
                inbox_.pop_front();
                return true;
            }
            if (std::chrono::steady_clock::now() >= deadline || closed_) return false;
            pump(15);
        }
    }

    const wire::Welcome& welcome() const { return welcome_; }
    bool closed() const { return closed_; }

private:
    std::vector<std::string> caps_;
    std::unique_ptr<caliper_net::Client> client_;
    bool welcomed_ = false;
    bool closed_ = false;
    wire::Welcome welcome_;
    std::deque<ReceivedFrame> inbox_;
};

}  // namespace caliper_test
