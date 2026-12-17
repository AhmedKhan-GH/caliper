#pragma once

#include "wire.h"
#include "ws.h"

namespace caliper_net {

inline constexpr char kPeerHandshakeTimeout[] = "The peer did not complete the handshake.";
inline constexpr char kPeerPongTimeout[] = "The peer did not answer the ping.";

// One application PING at a time. A queued PING has no response deadline.
class PeerHeartbeat {
public:
    void start(uint64_t now) { interval_start_ms_ = now; }

    bool due(uint64_t now, int interval_ms) const {
        return !ping_ && now >= interval_start_ms_ && now - interval_start_ms_ >= static_cast<uint64_t>(interval_ms);
    }

    template <class Send>
    void send_ping(Send&& send) {
        auto bytes = std::make_shared<Bytes>();
        const uint32_t nonce = nonce_ + 1;
        if (!wire::encode(wire::Ping{nonce}, bytes.get())) return;
        auto receipt = std::make_shared<SendReceipt>();
        if (send(std::move(bytes), receipt)) {
            nonce_ = nonce;
            ping_ = std::move(receipt);
        }
    }

    bool expired(uint64_t now, int timeout_ms) const {
        const auto sent = ping_ ? ping_->sent_ms() : std::nullopt;
        return sent && now >= *sent && now - *sent >= static_cast<uint64_t>(timeout_ms);
    }

    template <class Snapshot>
    bool expired_after_input(uint64_t now, int timeout_ms, Snapshot&& snapshot) {
        if (!expired(now, timeout_ms)) return false;
        // New input cannot extend the finite prefix that was ready at expiry.
        if (!expiry_input_) expiry_input_ = snapshot();
        return !expiry_input_ || !expiry_input_->pending();
    }

    std::optional<std::chrono::steady_clock::time_point> pong(uint32_t nonce) {
        if (!ping_ || nonce != nonce_ || !ping_->sent_at) return std::nullopt;
        const auto sent = ping_->sent_at;
        interval_start_ms_ = *ping_->sent_ms();
        discard_ping();
        return sent;
    }

    void discard_ping() {
        ping_.reset();
        expiry_input_.reset();
    }

private:
    uint64_t interval_start_ms_ = 0;
    uint32_t nonce_ = 0;
    std::shared_ptr<SendReceipt> ping_;
    std::shared_ptr<const InputReceipt> expiry_input_;
};

}  // namespace caliper_net
