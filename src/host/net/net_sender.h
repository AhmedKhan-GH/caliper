#pragma once
// net_sender.h: portable C++17 producer network sender (wire protocol v3),
// shared by python/src/_netio.cpp (caliper._netio) and cpp/ (Caliper::Caliper).
//
// Runs a loopback WebSocket + HTTP server (caliper_net::Server) and/or an
// upstream hub connection (caliper_net::Client) on background I/O threads:
// HELLO/WELCOME/SESSIONS/ATTACH/VIEWS, PING/PONG and timeouts, latest-wins
// snapshots per subscription group, coalesced series histories, and bounded
// control/scene queues. Inbound SUBSCRIBE, UNSUBSCRIBE, VIEW_REQUEST, EVENT,
// CONTROL, and PROGRAM frames are queued for the session's pump via wait_control().
#include "caliper/live_net.h"
#include "machine_budget.h"
#include "net/json.h"
#include "net/peer_heartbeat.h"
#include "net/wire.h"
#include "net/ws.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace caliper_net {

constexpr size_t kRoom = 64 * 1024;          // send the next frame when less than this is queued
constexpr size_t kMaxControlPerConn = 256;   // inbound messages waiting per connection
// Control frames waiting to be sent on one connection (replies, state, errors;
// a PONG is kept apart, at most one). Past either limit the connection closes
// with 1008.
constexpr size_t kMaxControlFrames = 65536;
// Scene frames travel in order with control frames, bounded apart by
// kMaxSceneBytes so valid scene frames never trigger overflow close.
constexpr size_t kSceneBacklog = 2;
constexpr size_t kMaxSceneBytes = kSceneBacklog * size_t(CALIPER_NET_MAX_FRAME_BYTES);
constexpr uint16_t kCloseOverflow = 1008;
constexpr int kMaxPollMs = 50;

// Control-frame queue budget per connection: 0.1% of physical RAM with a
// 16 MiB floor; override with CALIPER_CONTROL_QUEUE_BYTES.
inline size_t max_control_bytes() {
    static const size_t limit = static_cast<size_t>(std::min<uint64_t>(
        caliper_host::control_queue_budget_bytes(), std::numeric_limits<size_t>::max()));
    return limit;
}

class NetSender {
public:
    struct Snap {
        std::string view;
        uint64_t seq = 0, stamp_ns = 0;
        int64_t kind = 0;
        int64_t colormap = 0;
        uint64_t flags = 0;
        double vmin = 0.0, vmax = 1.0;
        std::vector<double> stats;
        Json axes = Json::array();
        Json tile;
        std::optional<int64_t> points_dims;
        std::optional<uint64_t> label_count;
        int64_t dtype = CALIPER_NET_DTYPE_F32;
        std::vector<int64_t> shape;
        std::vector<uint8_t> data;
        bool has_aux = false;
        std::vector<uint8_t> aux;
        Json cadence;
        bool has_stamp = false;
        int64_t stamp[2] = {CALIPER_NET_STAMP_ABSENT, 0};
        uint32_t sample_rate = 0;
    };
    using Snapshot = std::shared_ptr<const Snap>;

    struct Ctl {
        std::string kind;          // "opened", "msg", "attached", "detached", "closed"
        ConnId conn = 0;
        std::vector<uint8_t> frame;
        bool is_event = false;
    };

    struct UpState {
        std::string state, session, error, url;
        uint64_t attempts = 0, connects = 0;
        bool connected = false;
    };

    struct Stats {
        std::vector<std::tuple<uint64_t, bool, size_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t>> ls;
        std::vector<std::pair<size_t, size_t>> queued;
        uint64_t published = 0, http = 0, refused = 0, values = 0, overflow = 0;
        std::map<std::string, uint64_t> totals;
    };

    static void set_global_watch_capabilities(bool on);
    static bool global_watch_capabilities();
    static uint64_t encode_failed_count();
    static SharedBytes encode_message(const wire::Message& m);
    static void host_stats(Snap& s);
    static Json without_scenes(const Json& views);
    static Json without_audio(const Json& views);

    NetSender(int port, std::string token, std::string identity_json, std::string software_json,
              std::vector<std::tuple<std::string, std::string, std::string>> assets, int max_connections,
              size_t series_retain, int handshake_ms, int ping_ms, int idle_ms);
    ~NetSender();

    NetSender(const NetSender&) = delete;
    NetSender& operator=(const NetSender&) = delete;

    uint16_t port() const;
    bool listening() const;
    uint16_t listen(int port);

    void connect_upstream(std::string url, std::string identity_json);
    void disconnect_upstream();
    UpState upstream();
    int attached() const { return attached_.load(std::memory_order_relaxed); }

    void close();
    void wake();
    std::vector<Ctl> wait_control(int timeout_ms);

    void set_views(std::string views_json, std::string selection_json = "");
    void set_views_json(Json views, Json selection_views = Json());

    bool send(ConnId c, std::string frame, bool scene = false);
    bool send_bytes(ConnId c, const uint8_t* data, size_t size, bool scene = false);
    bool send_message(ConnId c, const wire::Message& m, bool scene = false);
    bool send_after_views(ConnId c, std::string frame);
    bool send_after_views_bytes(ConnId c, const uint8_t* data, size_t size);
    bool send_after_views_message(ConnId c, const wire::Message& m);
    bool send_required(ConnId c, std::string frame, std::string view, uint64_t view_id,
                       uint32_t request_id);
    void close_link(ConnId c);
    void broadcast_bytes(const uint8_t* data, size_t size, const std::string& required_cap = "",
                         bool after_views = false, bool scene = false);
    void broadcast_message(const wire::Message& m, const std::string& required_cap = "",
                           bool after_views = false, bool scene = false);

    size_t queued(ConnId c);
    size_t control_bytes(ConnId c);
    void begin_data_wait(const std::optional<std::map<std::string, uint64_t>>& series_ends = std::nullopt);
    bool data_pending(bool ordered = false);
    void reset_data_wait();
    int controllers_count();
    bool has_capability_peer(const std::string& cap);
    std::vector<ConnId> peers_with_capability(const std::string& cap);
    bool peer_may_control(ConnId c);

    void enable_interpretation(bool enabled);
    void enable_eval_full_occlude(bool enabled);
    void enable_controls(bool allow);
    void enable_programs(bool enabled);
    void enable_interventions(bool enabled);
    void enable_audio(bool enabled);

    bool sub_open(ConnId c, uint32_t sub, std::string view, int64_t kind, int64_t group,
                  std::string data_view_json, double max_rate, int64_t backfill, const Snapshot* initial = nullptr,
                  std::string confirmation = {});
    bool sub_open_json(ConnId c, uint32_t sub, std::string view, int64_t kind, int64_t group,
                       Json data_view, double max_rate, int64_t backfill, Snapshot initial = {},
                       std::string confirmation = {});
    void sub_close(ConnId c, uint32_t sub);
    void series_drop(const std::string& view);

    void publish(int64_t group, std::string view, uint64_t seq, uint64_t stamp_ns, int64_t kind,
                 std::string axes_json, std::string tile_json, int64_t colormap, uint64_t flags, double vmin,
                 double vmax, uint64_t stats_ptr, size_t stats_n, int64_t points_dims, int64_t label_count,
                 int64_t dtype, std::vector<int64_t> shape, uint64_t data_ptr, size_t data_nbytes,
                 uint64_t aux_ptr, size_t aux_n, std::string cadence_json, bool has_stamp, int64_t stamp_step,
                 int64_t stamp_wall_ns);
    void publish(int64_t group, std::string view, uint64_t seq, uint64_t stamp_ns, int64_t kind,
                 std::string axes_json, std::string tile_json, int64_t colormap, uint64_t flags, double vmin,
                 double vmax, uint64_t stats_ptr, size_t stats_n, int64_t points_dims, int64_t label_count,
                 int64_t dtype, std::vector<int64_t> shape, uint64_t data_ptr, size_t data_nbytes,
                 uint64_t aux_ptr, size_t aux_n, std::string cadence_json, bool has_stamp, int64_t stamp_step,
                 int64_t stamp_wall_ns, uint32_t sample_rate);
    static Snapshot copy_snapshot(std::string view, uint64_t seq, uint64_t stamp_ns, int64_t kind,
                                  std::string axes_json, std::string tile_json, int64_t colormap, uint64_t flags,
                                  double vmin, double vmax, uint64_t stats_ptr, size_t stats_n,
                                  int64_t points_dims, int64_t label_count, int64_t dtype,
                                  std::vector<int64_t> shape, uint64_t data_ptr, size_t data_nbytes,
                                  uint64_t aux_ptr, size_t aux_n, std::string cadence_json,
                                  bool has_stamp, int64_t stamp_step, int64_t stamp_wall_ns, uint32_t sample_rate);
    bool publish_snap(int64_t group, Snapshot snap, const std::string& eval_id = {});

    void series_append(const std::string& view, uint64_t ptr, size_t n, uint64_t stamp_ns, uint64_t stamps_ptr = 0);
    void series_append_values(const std::string& view, const float* values, size_t n, uint64_t stamp_ns,
                              const int64_t* stamps = nullptr);

    Stats collect();

private:
    struct Group {
        Json data_view = Json::object();
        std::set<std::pair<ConnId, uint32_t>> members;
    };

    struct History {
        std::vector<float> buf = std::vector<float>(4096);
        std::vector<int64_t> stamps = std::vector<int64_t>(4096 * 2);
        bool has_stamps = false;
        uint64_t total = 0, stamp_ns = 0;
        size_t retain = 1 << 20;
        uint64_t first() const { return total > buf.size() ? total - buf.size() : 0; }
        void append(const float* v, size_t n, uint64_t stamp, const int64_t* s = nullptr);
        void values(uint64_t start, uint64_t stop, std::vector<float>* out) const;
        void stamps_slice(uint64_t start, uint64_t stop, std::vector<int64_t>* out) const;
    };

    struct Sub {
        uint32_t sub = 0;
        std::string view;
        int64_t kind = 0;
        int64_t group = -1;
        bool series = false;
        uint64_t interval_ns = 16666667;
        uint64_t last_sent_ns = 0;
        std::shared_ptr<const Snap> snap;
        uint64_t snapshots_sent = 0;
        std::string eval_id;
        uint64_t next = 0;
    };

    struct Link {
        ConnId id = 0;
        bool upstream = false;
        uint64_t opened_ms = 0;
        bool helloed = false;
        bool attached = false;
        bool follows_default = true;
        bool closing = false;
        PeerHeartbeat heartbeat;
        struct QueuedFrame {
            SharedBytes bytes;
            bool scene = false;
            std::string coalesce_key;
            bool terminal = false;
            std::string view;
            uint64_t view_id = 0;
            uint32_t request_id = 0;
            std::shared_ptr<SendReceipt> receipt = {};
        };
        std::deque<QueuedFrame> control;
        bool views_pending = false;
        bool views_sent = false;
        bool scoped_delivery = false;
        bool cap_controls = false;
        bool cap_finished_runs = false;
        bool cap_selection = false;
        bool cap_scenes = false;
        bool cap_timelines = false;
        bool cap_programs = false;
        bool cap_resources = false;
        bool cap_scene_pieces = false;
        bool cap_text_params = false;
        bool cap_interpretation = false;
        bool cap_eval_full_occlude = false;
        bool cap_interventions = false;
        bool cap_audio = false;
        bool may_control = false;
        std::deque<QueuedFrame> after_views;
        std::map<std::string, SharedBytes> coalesced;
        size_t control_bytes = 0;
        size_t scene_bytes = 0;
        bool overflow = false;
        bool pong_pending = false;
        uint32_t pong_nonce = 0;
        std::map<uint32_t, Sub> subs;
        uint64_t frames_out = 0, bytes_out = 0, superseded = 0, snapshots_sent = 0, series_sent = 0;
    };

    struct DataWait {
        std::string view;
        std::optional<uint64_t> snapshot_end;
        uint64_t series_end = 0;
    };
    std::optional<std::map<std::pair<ConnId, uint32_t>, DataWait>> data_wait_;
    void capture_data_wait(const std::optional<std::map<std::string, uint64_t>>& series_ends);

    struct Asset {
        std::string content_type;
        std::string path;
    };

    static std::string coalesce_key(const caliper_net::Bytes& b);
    static bool scene_frame(const caliper_net::Bytes& b);
    static const Json& timelines();
    static bool announces(const std::vector<std::string>& caps, const char* cap);
    static std::vector<uint8_t> link_info(const Link& l);
    static bool link_has_cap(const Link& l, const std::string& cap);

    bool programs_enabled() const;
    bool interventions_enabled() const;
    std::vector<std::string> capabilities(bool allow_full_occlusion) const;

    void loop();
    void up_loop();
    int next_timeout_ms();
    bool xsend(Link& l, const SharedBytes& f, const std::shared_ptr<SendReceipt>& receipt = {});
    void xclose(Link& l, uint16_t code, const std::string& reason);
    size_t xqueued(const Link& l) const;
    bool xopen(const Link& l) const;
    void wake_all();
    void push_ctl(const char* kind, ConnId c, std::vector<uint8_t> frame = {});
    void set_attached(Link& l, bool on);
    void queue(Link& l, const wire::Message& m, bool terminal = false);
    bool push_control(Link& l, SharedBytes b, bool after_views = false, bool scene_hint = false,
                      bool terminal = false, std::string view = {}, uint64_t view_id = 0,
                      uint32_t request_id = 0);
    void fatal(Link& l, const std::string& code, const std::string& msg, uint16_t close_code);
    void drop_sub(Link& l, uint32_t sub);
    void respond_static(ConnId c, const HttpRequest& r);
    void handle(Event& e);
    void on_message(Link& l, Event& e);
    void to_consumer(Link& l, const wire::Message& m, Bytes& data);
    void attach(Link& l, const std::string& session);
    void timers();
    void timer(Link& l, uint64_t now);
    void pump(Link& l, bool final = false);
    SharedBytes next_data(Link& l, uint64_t now, bool final, bool& required, std::string& eval_id);

    Options opt_;
    std::unique_ptr<Client> client_;
    std::thread up_thread_;
    std::atomic<bool> up_stop_{false};
    std::atomic<bool> up_replaced_{false};
    std::mutex up_mu_;
    std::condition_variable up_cv_;
    std::string up_url_, up_state_ = "closed", up_error_, up_session_;
    Json up_identity_;
    uint64_t up_attempts_ = 0, up_connects_ = 0;
    ConnId next_up_id_ = ConnId(1) << 62;
    int listen_port_ = 0;
    std::promise<std::string>* listen_done_ = nullptr;
    bool loop_done_ = false;
    std::mutex join_mu_, up_join_mu_;

    std::unique_ptr<Server> server_;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::atomic<int> attached_{0};
    std::string token_;
    Json identity_;
    wire::Identity ident_;
    Json software_;
    size_t retain_;
    int max_conns_;
    int handshake_ms_, ping_ms_, pong_ms_;
    std::map<std::string, Asset> assets_;

    mutable std::mutex mu_;
    std::map<ConnId, Link> links_;
    std::map<int64_t, Group> groups_;
    std::map<std::string, History> histories_;
    Json views_ = Json::array();
    Json views_sel_;
    Json views_plain_ = Json::array();
    Json views_sel_plain_;
    bool interpretation_ = false;
    bool eval_full_occlude_ = false;
    bool controls_ = false;
    bool allow_control_ = false;
    bool programs_ = false;
    bool interventions_ = false;
    bool audio_ = false;
    std::vector<float> scratch_;
    std::vector<int64_t> stamps_scratch_;
    uint64_t published_ = 0, http_requests_ = 0, refused_ = 0, series_values_ = 0;
    uint64_t overflow_closed_ = 0;

    std::mutex cmu_;
    std::condition_variable ccv_;
    std::deque<Ctl> ctl_;
    std::map<ConnId, size_t> ctl_per_conn_;
    bool ctl_wake_ = false;
};

}  // namespace caliper_net
