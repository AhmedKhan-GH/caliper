// live_net_source.h: a caliper_live::Source over wire protocol v3 (caliper/
// live_net.h): the native app as a viewer of a producer (caliper.serve()) or
// a hub (`caliper serve`) on the loopback interface. The renderer reads
// shared Metal buffers on Apple and host memory on Linux.
//
// THE CONNECTION. A network thread, created by open_net_source() and joined by
// the destructor, owns the WebSocket (net/ws.h). It sends HELLO as a viewer,
// expects WELCOME, follows SESSIONS (the server attaches it to its one live
// session; with `session` set it sends ATTACH for that one), subscribes to
// every view of the VIEWS list with the view's default data view, answers
// PING, sends a probe every 20 s after WELCOME, and allows 20 s for its matching
// PONG after the probe leaves the queue (4004). Frames that break the protocol
// close the connection with the decoder's code. An invalid message gets ERROR
// and the connection stays open. After a
// connection that was attached ends without a refusal, the thread reconnects
// (every 0.25 s growing to 2 s): views of the same session keep their keys and
// last pixels, series continue from the backfill, and a new session id starts
// new views. A failure before the first WELCOME is final.
//
// WIRE PROTOCOL 3.1. HELLO announces `controls` and `selection`. The network
// thread keeps the session's latest CONTROLS, its CONTROL_REPLYs, the current
// SELECTION of every item space and the views' item axes, under the same mutex,
// and the frame thread reads them through Source's 3.1 seam (controls(),
// take_control_replies(), selections(), item_axes()). Whether this viewer may
// control follows the protocol's "Who may control" (control_access()). What
// the frame thread sends (CONTROL, select events, VIEW_REQUEST) goes into a
// bounded queue that the network thread drains between polls, so the frame
// thread never touches the socket and never waits. A select event of a view
// whose axis indexes an item space gets the event's `space` and `items` here,
// from the view's offer and the payload axes of the snapshot it shows.
//
// PROTOCOL 3.2 DRAFT: SCENES. HELLO also announces `scenes`, so the producer
// lists its scene views (kind 6) and sends their SCENE_UPDATE and SCENE_CLEAR
// messages. The network thread queues each one decoded, with the frame its
// sections point into, keeping only what still matters (live/scene_queue.h),
// and the frame thread takes them with take_scene() and applies them to the
// scene view in order. A part, mode or section this viewer does not build is
// answered as the versioning rules say and becomes a note in the view.
//
// PROTOCOL 3.2 DRAFT: GPU PROGRAMS. HELLO also announces `programs` and
// `interventions` (design/gpu-programs.md, Wire Path). The frame thread queues
// a PROGRAM with send_program() when programs_ready(), and takes the script's
// PROGRAM_STATE messages, and the ERRORs that refused a PROGRAM, with
// take_program_answers(). program_epoch() grows with each attachment of a new
// connection or another session, after which the script may hold none of the
// programs sent before.
//
// THE HAND-OVER (the claim rules of live_source.h). Every method of Source is
// called on the frame thread. Each view of a texture or points kind owns
// kSlots buffers with host access. The network thread
// copies a received payload into a slot that is neither claimed (current or
// previous) nor the newest completed one, then publishes it; take() claims the
// newest completed slot. With two claims and one published slot at most, a
// fourth slot is always free, so a snapshot is never dropped for want of a slot
// and the newest one always reaches the view. One mutex guards the slot words
// and is held only for those few loads and stores, never across a copy or an
// allocation. Points travel as (N, D) and are written as the (N, 3) the points
// view draws, z = 0 when D = 2. A series view keeps an append-only ring of
// kSeriesRing values that only the frame thread writes: the network thread
// queues the SERIES deltas, take() applies them (gaps become NaN, overlaps
// replace values) and hands the ring over, never claimed.
#pragma once

#include "live/live_source.h"
#include "net/wire.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace caliper_live {

// A stream URL, checked and normalised. Accepted forms:
//   ws://127.0.0.1:<port>/v3/stream?token=<token>     what a viewer connects to
//   http://127.0.0.1:<port>/?token=<token>            the page link caliper.serve() prints
// with "localhost" for 127.0.0.1, and an optional `session=<id>` parameter that
// names the session to attach to. The host must be loopback and the token
// 22 to 128 characters of [A-Za-z0-9_-] (the protocol's rules).
struct StreamUrl {
    std::string host;        // "127.0.0.1" or "localhost"
    uint16_t    port = 0;
    std::string token;
    std::string session;     // "" = the server's default
    std::string ws_url;      // ws://<host>:<port>/v3/stream?token=<token>
    std::string display;     // ws://<host>:<port>/v3/stream (no token: safe to show and log)
};
bool parse_stream_url(const std::string& url, StreamUrl* out, std::string* err);

// One message of the script about its GPU programs: a PROGRAM_STATE, which
// answers a PROGRAM (request_id set) or reports on its own, or an ERROR that
// refused a PROGRAM (error_code set, programs null).
struct ProgramAnswer {
    std::optional<uint32_t> request_id;
    caliper_net::Json programs;        // the status items, an array; null for a refusal
    std::optional<uint64_t> step;      // the script's step
    std::optional<double> step_ms;     // its base step time b (design/gpu-programs.md, Cadence)
    std::string error_code;            // a refusal: the ERROR's code and message
    std::string error_message;
};

class NetSource : public Source {
public:
    static constexpr uint32_t kSlots = 4;
    static constexpr uint64_t kSlotGrain = 64 * 1024;   // a slot's capacity is a multiple of this
    static constexpr uint32_t kSeriesRing = 65536;   // series values a view holds

    enum class Ready { Attached, Pending, Failed };
    // Waits up to timeout_ms for the first attachment (VIEWS of a session) or a
    // final failure. Pending: connected, but no session yet, or still
    // connecting. Failed: *err says why (unreachable, refused with an HTTP
    // status, a protocol error).
    virtual Ready wait_ready(int timeout_ms, std::string* err) = 0;
    // True until the first attachment or a final failure.
    virtual bool pending() const = 0;
    enum class AttachmentState { pending, attached, reconnecting, ended };
    // A single snapshot of producer attachment, independent of diagnostic text.
    virtual AttachmentState attachment_state() const = 0;
    // What the connection is doing, for a status line ("" when all is well).
    virtual std::string problem() const = 0;
    // Last matched PING/PONG duration, or no sample on this connection yet.
    virtual std::optional<double> rtt_ms() const = 0;
    // For display only. Use the first nonempty, public text or the endpoint without its query.
    virtual std::string display_text(const std::string& text, const std::string& fallback = {}) const = 0;

    // 3.2 draft, GPU programs. Whether a PROGRAM may go out now: attached to
    // a session whose server and producer announced `programs`; *why says
    // why not. Frame thread.
    virtual bool programs_ready(std::string* why) {
        if (why) *why = "this stream takes no programs";
        return false;
    }
    // Grows with each attachment on a new connection or to another session.
    virtual uint64_t program_epoch() { return 0; }
    // Queues `msg` with a new request id, which it returns; 0 when it was not
    // queued (not ready, or the queue is full). Frame thread.
    virtual uint32_t send_program(caliper_net::wire::Program msg) {
        (void)msg;
        return 0;
    }
    // The answers since the last call, oldest first. Frame thread.
    virtual std::vector<ProgramAnswer> take_program_answers() { return {}; }
};

// Starts the network thread. NULL with *err for a bad URL or a missing device.
std::unique_ptr<NetSource> open_net_source(const std::string& url, void* device, std::string* err,
                                            std::shared_ptr<Retention> retention = {});

}  // namespace caliper_live
