// net_sender.cpp: portable C++17 producer network sender (wire protocol v3),
// shared by caliper._netio and Caliper::Caliper.
#include "net/net_sender.h"

#include "../../builder/load_log.h"
#include "../../caliper_codes.gen.h"

#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(_WIN32)
#include <arm_neon.h>
#endif

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace caliper_net {

namespace {

std::atomic<bool> g_watch_caps{false};
std::atomic<uint64_t> g_encode_failed{0};

uint64_t now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

const char* kNotBuilt =
    "<!doctype html><meta charset=utf-8><title>Caliper</title>"
    "<p>The Caliper viewer assets are not built.</p>\n";

}  // namespace

void NetSender::set_global_watch_capabilities(bool on) { g_watch_caps.store(on); }
bool NetSender::global_watch_capabilities() { return g_watch_caps.load(); }
uint64_t NetSender::encode_failed_count() { return g_encode_failed.load(std::memory_order_relaxed); }

SharedBytes NetSender::encode_message(const wire::Message& m) {
    auto out = std::make_shared<Bytes>();
    if (!wire::encode(m, out.get())) {
        g_encode_failed.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    return out;
}

void NetSender::History::append(const float* v, size_t n, uint64_t stamp, const int64_t* s) {
    if (!n) return;
    size_t cap = buf.size();
    if (total + n > cap && cap < retain) {
        size_t nc = cap;
        while (nc < total + n && nc < retain) nc *= 2;
        nc = std::min(nc, retain);
        buf.resize(nc);
        stamps.resize(nc * 2);
        cap = nc;
    }
    if (s && !has_stamps) {
        const size_t prior = (size_t)std::min<uint64_t>(total, cap);
        for (size_t j = 0; j < prior; ++j) {
            stamps[j * 2] = CALIPER_NET_STAMP_ABSENT;
            stamps[j * 2 + 1] = 0;
        }
        has_stamps = true;
    }
    if (n > cap) {
        v += n - cap;
        if (s) s += (n - cap) * 2;
        total += n - cap;
        n = cap;
    }
    const size_t i = (size_t)(total % cap);
    const size_t k = std::min(n, cap - i);
    std::memcpy(buf.data() + i, v, k * 4);
    if (k < n) std::memcpy(buf.data(), v + k, (n - k) * 4);
    if (s) {
        std::memcpy(stamps.data() + i * 2, s, k * 16);
        if (k < n) std::memcpy(stamps.data(), s + k * 2, (n - k) * 16);
    } else if (has_stamps) {
        for (size_t j = 0; j < k; ++j) {
            stamps[(i + j) * 2] = CALIPER_NET_STAMP_ABSENT;
            stamps[(i + j) * 2 + 1] = 0;
        }
        for (size_t j = 0; j < n - k; ++j) {
            stamps[j * 2] = CALIPER_NET_STAMP_ABSENT;
            stamps[j * 2 + 1] = 0;
        }
    }
    total += n;
    stamp_ns = stamp;
}

void NetSender::History::values(uint64_t start, uint64_t stop, std::vector<float>* out) const {
    const size_t cap = buf.size();
    out->resize((size_t)(stop - start));
    for (uint64_t a = start, j = 0; a < stop;) {
        const size_t i = (size_t)(a % cap);
        const size_t k = std::min<size_t>((size_t)(stop - a), cap - i);
        std::memcpy(out->data() + j, buf.data() + i, k * 4);
        a += k;
        j += k;
    }
}

void NetSender::History::stamps_slice(uint64_t start, uint64_t stop, std::vector<int64_t>* out) const {
    const size_t cap = buf.size();
    out->resize((size_t)(stop - start) * 2);
    for (uint64_t a = start, j = 0; a < stop;) {
        const size_t i = (size_t)(a % cap);
        const size_t k = std::min<size_t>((size_t)(stop - a), cap - i);
        std::memcpy(out->data() + j * 2, stamps.data() + i * 2, k * 16);
        a += k;
        j += k;
    }
}

NetSender::NetSender(int port, std::string token, std::string identity_json, std::string software_json,
                     std::vector<std::tuple<std::string, std::string, std::string>> assets, int max_connections,
                     size_t series_retain, int handshake_ms, int ping_ms, int idle_ms)
    : token_(std::move(token)),
      retain_(series_retain),
      max_conns_(max_connections),
      handshake_ms_(handshake_ms),
      ping_ms_(ping_ms),
      pong_ms_(idle_ms) {
    std::string err;
    if (!Json::parse(identity_json.data(), identity_json.size(), &identity_, &err) ||
        !wire::Identity::parse(identity_, &ident_))
        throw std::invalid_argument("identity: " + err);
    if (!software_json.empty() && !Json::parse(software_json.data(), software_json.size(), &software_, &err))
        throw std::invalid_argument("software: " + err);
    for (auto& a : assets) assets_[std::get<0>(a)] = Asset{std::get<1>(a), std::get<2>(a)};
    Options opt;
    opt.max_message_bytes = CALIPER_NET_MAX_FRAME_BYTES;
    opt.max_connections = (size_t)std::max(max_connections, 1) * 2 + 16;
    opt_ = opt;
    server_ = std::make_unique<Server>(opt);
    if (port >= 0 && !server_->listen((uint16_t)port, &err)) throw std::runtime_error("listen: " + err);
    thread_ = std::thread([this] { loop(); });
}

NetSender::~NetSender() { close(); }

uint16_t NetSender::port() const { return server_->port(); }
bool NetSender::listening() const { return server_->listening(); }

uint16_t NetSender::listen(int port) {
    std::promise<std::string> done;
    std::future<std::string> f = done.get_future();
    {
        std::lock_guard<std::mutex> g(mu_);
        if (loop_done_) throw std::runtime_error("listen: the server is closed");
        listen_port_ = port;
        listen_done_ = &done;
    }
    server_->wake();
    const std::string err = f.get();
    if (!err.empty()) throw std::runtime_error("listen: " + err);
    return server_->port();
}

void NetSender::connect_upstream(std::string url, std::string identity_json) {
    Json id;
    std::string err;
    if (!Json::parse(identity_json.data(), identity_json.size(), &id, &err) || !id.is_object())
        throw std::invalid_argument("identity: " + err);
    disconnect_upstream();
    {
        std::lock_guard<std::mutex> g(mu_);
        up_url_ = std::move(url);
        up_identity_ = std::move(id);
        up_state_ = "connecting";
        up_error_.clear();
        up_attempts_ = 0;
        up_replaced_ = false;
    }
    std::lock_guard<std::mutex> j(up_join_mu_);
    up_stop_ = false;
    up_thread_ = std::thread([this] { up_loop(); });
}

void NetSender::disconnect_upstream() {
    std::lock_guard<std::mutex> j(up_join_mu_);
    if (!up_thread_.joinable()) return;
    up_stop_ = true;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (client_) client_->wake();
    }
    up_cv_.notify_all();
    up_thread_.join();
    // A disconnect can wake the reconnect wait after the loop set the state to "waiting".
    std::lock_guard<std::mutex> g(mu_);
    if (up_state_ != "replaced") up_state_ = "closed";
}

NetSender::UpState NetSender::upstream() {
    std::lock_guard<std::mutex> g(mu_);
    UpState u;
    u.state = up_state_;
    u.session = up_session_;
    u.error = up_error_;
    u.attempts = up_attempts_;
    u.connects = up_connects_;
    u.connected = up_state_ == "connected";
    u.url = up_url_;
    return u;
}

void NetSender::close() {
    disconnect_upstream();
    std::lock_guard<std::mutex> j(join_mu_);
    stop_ = true;
    server_->wake();
    if (thread_.joinable()) thread_.join();
    std::lock_guard<std::mutex> g(cmu_);
    ctl_wake_ = true;
    ccv_.notify_all();
}

void NetSender::wake() {
    std::lock_guard<std::mutex> g(cmu_);
    ctl_wake_ = true;
    ccv_.notify_all();
}

std::vector<NetSender::Ctl> NetSender::wait_control(int timeout_ms) {
    std::unique_lock<std::mutex> lk(cmu_);
    auto ready = [this] { return !ctl_.empty() || ctl_wake_ || stop_.load(); };
    if (timeout_ms < 0) ccv_.wait(lk, ready);
    else ccv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    ctl_wake_ = false;
    std::vector<Ctl> out(std::make_move_iterator(ctl_.begin()), std::make_move_iterator(ctl_.end()));
    ctl_.clear();
    ctl_per_conn_.clear();
    return out;
}

void NetSender::set_views(std::string views_json, std::string selection_json) {
    Json v, sv;
    std::string err;
    if (!Json::parse(views_json.data(), views_json.size(), &v, &err, 64) || !v.is_array())
        throw std::invalid_argument("views: " + err);
    if (!selection_json.empty() &&
        (!Json::parse(selection_json.data(), selection_json.size(), &sv, &err, 64) || !sv.is_array()))
        throw std::invalid_argument("selection views: " + err);
    set_views_json(std::move(v), std::move(sv));
}

void NetSender::set_views_json(Json views, Json selection_views) {
    std::lock_guard<std::mutex> g(mu_);
    views_ = std::move(views);
    views_sel_ = std::move(selection_views);
    views_plain_ = without_scenes(views_);
    views_sel_plain_ = views_sel_.is_array() ? without_scenes(views_sel_) : Json();
    for (auto& [id, l] : links_)
        if (l.attached) l.views_pending = true;
    wake_all();
}

bool NetSender::send(ConnId c, std::string frame, bool scene) {
    return send_bytes(c, reinterpret_cast<const uint8_t*>(frame.data()), frame.size(), scene);
}

bool NetSender::send_bytes(ConnId c, const uint8_t* data, size_t size, bool scene) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = links_.find(c);
    if (it == links_.end()) return false;
    const bool ok = push_control(it->second, std::make_shared<Bytes>(data, data + size), false, scene);
    wake_all();
    return ok;
}

bool NetSender::send_message(ConnId c, const wire::Message& m, bool scene) {
    SharedBytes b = encode_message(m);
    if (!b) return false;
    std::lock_guard<std::mutex> g(mu_);
    auto it = links_.find(c);
    if (it == links_.end()) return false;
    const bool ok = push_control(it->second, std::move(b), false, scene);
    wake_all();
    return ok;
}

bool NetSender::send_after_views(ConnId c, std::string frame) {
    return send_after_views_bytes(c, reinterpret_cast<const uint8_t*>(frame.data()), frame.size());
}

bool NetSender::send_after_views_bytes(ConnId c, const uint8_t* data, size_t size) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = links_.find(c);
    if (it == links_.end()) return false;
    Link& l = it->second;
    const bool ok = push_control(l, std::make_shared<Bytes>(data, data + size), l.views_pending);
    wake_all();
    return ok;
}

bool NetSender::send_after_views_message(ConnId c, const wire::Message& m) {
    SharedBytes b = encode_message(m);
    if (!b) return false;
    std::lock_guard<std::mutex> g(mu_);
    auto it = links_.find(c);
    if (it == links_.end()) return false;
    Link& l = it->second;
    const bool ok = push_control(l, std::move(b), l.views_pending);
    wake_all();
    return ok;
}

static bool offers_view(const Json& views, const std::string& view, uint64_t view_id) {
    for (const Json& entry : views.items()) {
        const Json* name = entry.find("name");
        const Json* id = entry.find("id");
        uint64_t found = 0;
        if (name && name->is_string() && name->as_string() == view &&
            id && id->get_u64(&found) && found == view_id) return true;
    }
    return false;
}

bool NetSender::send_required(ConnId c, std::string frame, std::string view, uint64_t view_id,
                              uint32_t request_id) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = links_.find(c);
    if (it == links_.end()) return false;
    Link& l = it->second;
    const bool ordered = !view.empty();
    if (ordered) l.scoped_delivery = true;
    if (ordered && !l.views_sent) l.views_pending = true;
    if (ordered && !l.views_pending && l.attached && offers_view(views_, view, view_id))
        view.clear();
    const bool ok = push_control(l, std::make_shared<Bytes>(frame.begin(), frame.end()),
                                 ordered && l.views_pending, false, true, std::move(view),
                                 view_id, request_id);
    wake_all();
    return ok;
}

void NetSender::close_link(ConnId c) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = links_.find(c);
    if (it == links_.end() || it->second.closing || it->second.overflow) return;
    xclose(it->second, CALIPER_NET_CLOSE_PROTOCOL_ERROR, "cannot deliver evaluation outcome");
    wake_all();
}

bool NetSender::link_has_cap(const Link& l, const std::string& cap) {
    if (cap.empty()) return true;
    if (cap == CALIPER_NET_CAP_CONTROLS) return l.cap_controls;
    if (cap == CALIPER_NET_CAP_FINISHED_RUNS) return l.cap_finished_runs;
    if (cap == CALIPER_NET_CAP_SELECTION) return l.cap_selection;
    if (cap == CALIPER_NET_CAP_SCENES) return l.cap_scenes;
    if (cap == CALIPER_NET_CAP_SCENE_PIECES) return l.cap_scene_pieces;
    if (cap == CALIPER_NET_CAP_TIMELINES) return l.cap_timelines;
    if (cap == CALIPER_NET_CAP_PROGRAMS) return l.cap_programs;
    if (cap == CALIPER_NET_CAP_RESOURCES) return l.cap_resources;
    if (cap == CALIPER_NET_CAP_INTERVENTIONS) return l.cap_interventions;
    if (cap == CALIPER_NET_CAP_INTERPRETATION) return l.cap_interpretation;
    if (cap == CALIPER_NET_CAP_EVAL_FULL_OCCLUDE) return l.cap_eval_full_occlude;
    if (cap == CALIPER_NET_CAP_TEXT_PARAMS) return l.cap_text_params;
    if (cap == CALIPER_NET_CAP_AUDIO) return l.cap_audio;
    return false;
}

void NetSender::broadcast_bytes(const uint8_t* data, size_t size, const std::string& required_cap,
                                bool after_views, bool scene) {
    auto shared = std::make_shared<Bytes>(data, data + size);
    std::lock_guard<std::mutex> g(mu_);
    for (auto& [id, l] : links_) {
        if (!l.attached || l.closing) continue;
        if (!link_has_cap(l, required_cap)) continue;
        push_control(l, shared, after_views && l.views_pending, scene);
    }
    wake_all();
}

void NetSender::broadcast_message(const wire::Message& m, const std::string& required_cap,
                                  bool after_views, bool scene) {
    SharedBytes b = encode_message(m);
    if (!b) return;
    const auto* controls = std::get_if<wire::Controls>(&m);
    const Json* state = controls ? controls->run.find("state") : nullptr;
    const bool finished = state && state->is_string() && state->as_string() == CALIPER_NET_RUN_FINISHED;
    SharedBytes paused;
    if (finished) {
        wire::Controls held = *controls;
        held.run.set("state", CALIPER_NET_RUN_PAUSED);
        paused = encode_message(std::move(held));
    }
    std::lock_guard<std::mutex> g(mu_);
    for (auto& [id, l] : links_) {
        if (!l.attached || l.closing) continue;
        if (!link_has_cap(l, required_cap)) continue;
        const SharedBytes& frame = finished && !l.cap_finished_runs ? paused : b;
        if (frame) push_control(l, frame, after_views && l.views_pending, scene);
    }
    wake_all();
}

size_t NetSender::queued(ConnId c) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = links_.find(c);
    return it == links_.end() ? 0 : it->second.control.size() + it->second.after_views.size();
}

size_t NetSender::control_bytes(ConnId c) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = links_.find(c);
    return it == links_.end() ? 0 : it->second.control_bytes;
}

Json NetSender::without_scenes(const Json& views) {
    Json out = Json::array();
    for (const Json& e : views.items()) {
        const Json* k = e.find("kind");
        int64_t kind = 0;
        if (!(k && k->get_i64(&kind) && kind == CALIPER_NET_KIND_SCENE)) out.push(e);
    }
    return out;
}

Json NetSender::without_audio(const Json& views) {
    Json out = Json::array();
    for (const Json& e : views.items()) {
        const Json* k = e.find("kind");
        int64_t kind = 0;
        if (!(k && k->get_i64(&kind) && kind == CALIPER_NET_KIND_AUDIO)) out.push(e);
    }
    return out;
}

void NetSender::capture_data_wait(const std::optional<std::map<std::string, uint64_t>>& series_ends) {
    data_wait_.emplace();
    for (const auto& [id, link] : links_) {
        if (link.closing) continue;
        for (const auto& [n, sub] : link.subs) {
            uint64_t series_end = 0;
            if (sub.series) {
                if (series_ends) {
                    auto it = series_ends->find(sub.view);
                    if (it != series_ends->end()) series_end = it->second;
                } else {
                    auto it = histories_.find(sub.view);
                    if (it != histories_.end()) series_end = it->second.total;
                }
            }
            data_wait_->emplace(std::make_pair(id, n), DataWait{sub.view, std::nullopt, series_end});
        }
    }
}

void NetSender::begin_data_wait(const std::optional<std::map<std::string, uint64_t>>& series_ends) {
    std::lock_guard<std::mutex> g(mu_);
    capture_data_wait(series_ends);
}

bool NetSender::data_pending(bool ordered) {
    std::lock_guard<std::mutex> g(mu_);
    if (ordered) {
        if (!data_wait_) capture_data_wait(std::nullopt);
        bool pending = false;
        for (auto& [key, target] : *data_wait_) {
            auto link = links_.find(key.first);
            if (link == links_.end() || link->second.closing) continue;
            auto sub = link->second.subs.find(key.second);
            if (sub == link->second.subs.end() || sub->second.view != target.view) continue;
            // The caller checks transport progress after the earlier snapshots are ready for delivery.
            if (!target.snapshot_end)
                target.snapshot_end = sub->second.snapshots_sent + (sub->second.snap ? 1 : 0);
            pending |= (sub->second.snap && sub->second.snapshots_sent < *target.snapshot_end) ||
                       (sub->second.series && sub->second.next < target.series_end);
        }
        return pending;
    }
    for (const auto& [id, l] : links_) {
        if (l.closing) continue;
        for (const auto& [n, sub] : l.subs) {
            if (sub.snap) return true;
            if (!sub.series) continue;
            auto h = histories_.find(sub.view);
            if (h != histories_.end() && sub.next < h->second.total) return true;
        }
    }
    return false;
}

void NetSender::reset_data_wait() {
    std::lock_guard<std::mutex> g(mu_);
    data_wait_.reset();
}

int NetSender::controllers_count() {
    std::lock_guard<std::mutex> g(mu_);
    int n = 0;
    for (const auto& [id, l] : links_) {
        if (!l.closing && l.attached && l.may_control) ++n;
    }
    return n;
}

bool NetSender::has_capability_peer(const std::string& cap) {
    std::lock_guard<std::mutex> g(mu_);
    for (const auto& [id, l] : links_) {
        if (!l.closing && l.attached && link_has_cap(l, cap)) return true;
    }
    return false;
}

std::vector<ConnId> NetSender::peers_with_capability(const std::string& cap) {
    std::lock_guard<std::mutex> g(mu_);
    std::vector<ConnId> out;
    for (const auto& [id, l] : links_) {
        if (!l.closing && l.attached && link_has_cap(l, cap)) out.push_back(id);
    }
    return out;
}

bool NetSender::peer_may_control(ConnId c) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = links_.find(c);
    return it != links_.end() && !it->second.closing && it->second.may_control;
}

void NetSender::enable_interpretation(bool enabled) {
    std::lock_guard<std::mutex> g(mu_);
    interpretation_ = enabled;
}

void NetSender::enable_eval_full_occlude(bool enabled) {
    std::lock_guard<std::mutex> g(mu_);
    eval_full_occlude_ = enabled;
}

void NetSender::enable_controls(bool allow) {
    std::lock_guard<std::mutex> g(mu_);
    controls_ = true;
    allow_control_ = allow;
}

void NetSender::enable_programs(bool enabled) {
    std::lock_guard<std::mutex> g(mu_);
    programs_ = enabled;
}

void NetSender::enable_interventions(bool enabled) {
    std::lock_guard<std::mutex> g(mu_);
    interventions_ = enabled;
}

void NetSender::enable_audio(bool enabled) {
    std::lock_guard<std::mutex> g(mu_);
    audio_ = enabled;
}

bool NetSender::sub_open(ConnId c, uint32_t sub, std::string view, int64_t kind, int64_t group,
                         std::string data_view_json, double max_rate, int64_t backfill, const Snapshot* initial,
                         std::string confirmation) {
    Json dv;
    std::string err;
    if (!Json::parse(data_view_json.data(), data_view_json.size(), &dv, &err, 32))
        throw std::invalid_argument("data_view: " + err);
    return sub_open_json(c, sub, std::move(view), kind, group, std::move(dv), max_rate, backfill,
                         initial ? *initial : Snapshot{}, std::move(confirmation));
}

bool NetSender::sub_open_json(ConnId c, uint32_t sub, std::string view, int64_t kind, int64_t group,
                              Json data_view, double max_rate, int64_t backfill, Snapshot initial,
                              std::string confirmation) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = links_.find(c);
    if (it == links_.end()) return false;
    Link& l = it->second;
    if (kind == CALIPER_NET_KIND_AUDIO) {
        if (!(audio_ && l.cap_audio)) return false;
        if (!data_view.is_null() && (!data_view.is_object() || data_view.size() > 0)) return false;
    }
    if (!confirmation.empty() && (!l.attached || l.closing || l.overflow)) return false;
    drop_sub(l, sub);
    Sub s;
    s.sub = sub;
    s.view = std::move(view);
    s.kind = kind;
    s.interval_ns = (uint64_t)(1e9 / std::max(max_rate, 1e-3));
    if (kind == CALIPER_NET_KIND_SERIES) {
        s.series = true;
        History& h = histories_[s.view];
        h.retain = retain_;
        const uint64_t back = backfill < 0 ? h.total : (uint64_t)backfill;
        s.next = std::max(h.first(), h.total > back ? h.total - back : 0);
    } else {
        s.group = group;
        s.snap = std::move(initial);
        Group& gr = groups_[group];
        gr.data_view = std::move(data_view);
        gr.members.insert({c, sub});
    }
    l.subs[sub] = std::move(s);
    if (!confirmation.empty()) {
        l.scoped_delivery = true;
        if (!push_control(l, std::make_shared<Bytes>(confirmation.begin(), confirmation.end()),
                          false, false, true)) {
            drop_sub(l, sub);
            return false;
        }
    }
    wake_all();
    return true;
}

void NetSender::sub_close(ConnId c, uint32_t sub) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = links_.find(c);
    if (it != links_.end()) drop_sub(it->second, sub);
}

void NetSender::series_drop(const std::string& view) {
    std::lock_guard<std::mutex> g(mu_);
    histories_.erase(view);
}

void NetSender::publish(int64_t group, std::string view, uint64_t seq, uint64_t stamp_ns, int64_t kind,
                        std::string axes_json, std::string tile_json, int64_t colormap, uint64_t flags,
                        double vmin, double vmax, uint64_t stats_ptr, size_t stats_n, int64_t points_dims,
                        int64_t label_count, int64_t dtype, std::vector<int64_t> shape, uint64_t data_ptr,
                        size_t data_nbytes, uint64_t aux_ptr, size_t aux_n, std::string cadence_json,
                        bool has_stamp, int64_t stamp_step, int64_t stamp_wall_ns) {
    publish(group, std::move(view), seq, stamp_ns, kind, std::move(axes_json), std::move(tile_json), colormap,
            flags, vmin, vmax, stats_ptr, stats_n, points_dims, label_count, dtype, std::move(shape), data_ptr,
            data_nbytes, aux_ptr, aux_n, std::move(cadence_json), has_stamp, stamp_step, stamp_wall_ns, 0);
}

void NetSender::publish(int64_t group, std::string view, uint64_t seq, uint64_t stamp_ns, int64_t kind,
                        std::string axes_json, std::string tile_json, int64_t colormap, uint64_t flags,
                        double vmin, double vmax, uint64_t stats_ptr, size_t stats_n, int64_t points_dims,
                        int64_t label_count, int64_t dtype, std::vector<int64_t> shape, uint64_t data_ptr,
                        size_t data_nbytes, uint64_t aux_ptr, size_t aux_n, std::string cadence_json,
                        bool has_stamp, int64_t stamp_step, int64_t stamp_wall_ns, uint32_t sample_rate) {
    publish_snap(group, copy_snapshot(std::move(view), seq, stamp_ns, kind, std::move(axes_json),
                                     std::move(tile_json), colormap, flags, vmin, vmax, stats_ptr, stats_n,
                                     points_dims, label_count, dtype, std::move(shape), data_ptr, data_nbytes,
                                     aux_ptr, aux_n, std::move(cadence_json), has_stamp, stamp_step, stamp_wall_ns,
                                     sample_rate));
}

NetSender::Snapshot NetSender::copy_snapshot(std::string view, uint64_t seq, uint64_t stamp_ns, int64_t kind,
                                              std::string axes_json, std::string tile_json, int64_t colormap,
                                              uint64_t flags, double vmin, double vmax, uint64_t stats_ptr,
                                              size_t stats_n, int64_t points_dims, int64_t label_count, int64_t dtype,
                                              std::vector<int64_t> shape, uint64_t data_ptr, size_t data_nbytes,
                                              uint64_t aux_ptr, size_t aux_n, std::string cadence_json,
                                              bool has_stamp, int64_t stamp_step, int64_t stamp_wall_ns,
                                              uint32_t sample_rate) {
    auto s = std::make_shared<Snap>();
    s->has_stamp = has_stamp;
    s->stamp[0] = stamp_step;
    s->stamp[1] = stamp_wall_ns;
    s->sample_rate = sample_rate;
    s->view = std::move(view);
    s->seq = seq;
    s->stamp_ns = stamp_ns;
    s->kind = kind;
    s->colormap = colormap;
    s->flags = flags;
    s->vmin = vmin;
    s->vmax = vmax;
    std::string err;
    if (!axes_json.empty()) Json::parse(axes_json.data(), axes_json.size(), &s->axes, &err, 8);
    if (!tile_json.empty()) Json::parse(tile_json.data(), tile_json.size(), &s->tile, &err, 8);
    if (!cadence_json.empty()) Json::parse(cadence_json.data(), cadence_json.size(), &s->cadence, &err, 8);
    if (stats_ptr && stats_n) {
        const float* f = reinterpret_cast<const float*>(stats_ptr);
        s->stats.assign(f, f + std::min<size_t>(stats_n, CALIPER_NET_MAX_STATS));
    }
    if (points_dims > 0) s->points_dims = points_dims;
    if (label_count >= 0 && kind == CALIPER_NET_KIND_POINTS) s->label_count = (uint64_t)label_count;
    s->dtype = dtype;
    s->shape = std::move(shape);
    s->data.resize(data_nbytes);
    if (data_nbytes) std::memcpy(s->data.data(), reinterpret_cast<const void*>(data_ptr), data_nbytes);
    if (aux_ptr) {
        s->has_aux = true;
        s->aux.resize(aux_n * 4);
        std::memcpy(s->aux.data(), reinterpret_cast<const void*>(aux_ptr), aux_n * 4);
    }
    if (stats_ptr == 0) host_stats(*s);
    return s;
}

bool NetSender::publish_snap(int64_t group, Snapshot snap, const std::string& eval_id) {
    std::lock_guard<std::mutex> g(mu_);
    ++published_;
    auto it = groups_.find(group);
    if (it == groups_.end()) return false;
    bool delivered = false;
    for (auto& [conn, sub] : it->second.members) {
        auto lt = links_.find(conn);
        if (lt == links_.end()) continue;
        if (!eval_id.empty() && (!lt->second.attached || lt->second.closing || lt->second.overflow))
            continue;
        auto st = lt->second.subs.find(sub);
        if (st == lt->second.subs.end()) continue;
        if (st->second.snap) ++lt->second.superseded;
        st->second.snap = snap;
        st->second.eval_id = eval_id;
        delivered = true;
    }
    wake_all();
    return delivered;
}

void NetSender::host_stats(Snap& s) {
    const double nan = std::nan("");
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -pos_inf;
    auto range = [&](const float* p, size_t n, double* lo, double* hi) {
        float a = pos_inf, b = neg_inf;
        size_t i = 0;
#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(_WIN32)
        if (n >= 8) {
            float32x4_t a0 = vdupq_n_f32(pos_inf), a1 = a0, b0 = vdupq_n_f32(neg_inf), b1 = b0;
            for (; i + 8 <= n; i += 8) {
                const float32x4_t x = vld1q_f32(p + i), y = vld1q_f32(p + i + 4);
                a0 = vminnmq_f32(a0, x);
                b0 = vmaxnmq_f32(b0, x);
                a1 = vminnmq_f32(a1, y);
                b1 = vmaxnmq_f32(b1, y);
            }
            a = vminnmvq_f32(vminnmq_f32(a0, a1));
            b = vmaxnmvq_f32(vmaxnmq_f32(b0, b1));
        }
#endif
        for (; i < n; ++i) {
            const float v = p[i];
            a = v < a ? v : a;
            b = v > b ? v : b;
        }
        *lo = a <= b ? (double)a : nan;
        *hi = a <= b ? (double)b : nan;
    };
    const float* f = reinterpret_cast<const float*>(s.data.data());
    if (s.kind == CALIPER_NET_KIND_HEATMAP && s.dtype == CALIPER_NET_DTYPE_F32) {
        s.stats.assign(2, nan);
        range(f, s.data.size() / 4, &s.stats[0], &s.stats[1]);
    } else if (s.kind == CALIPER_NET_KIND_POINTS && s.dtype == CALIPER_NET_DTYPE_F32 && s.shape.size() == 2) {
        const size_t n = (size_t)s.shape[0], d = (size_t)s.shape[1];
        s.stats.assign(8, 0.0);
        if (s.has_aux)
            range(reinterpret_cast<const float*>(s.aux.data()), s.aux.size() / 4, &s.stats[0], &s.stats[1]);
        if (d < 1 || d > 3 || n * d * 4 > s.data.size()) return;
        float a[3] = {pos_inf, pos_inf, pos_inf}, b[3] = {neg_inf, neg_inf, neg_inf};
        size_t i = 0;
#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(_WIN32)
        if (d == 3 || d == 2) {
            const float32x4_t inf = vdupq_n_f32(pos_inf), ninf = vdupq_n_f32(neg_inf);
            float32x4_t lx = inf, ly = inf, lz = inf, hx = ninf, hy = ninf, hz = ninf;
            if (d == 3) {
                for (; i + 4 <= n; i += 4) {
                    const float32x4x3_t v = vld3q_f32(f + i * 3);
                    lx = vminnmq_f32(lx, v.val[0]);
                    hx = vmaxnmq_f32(hx, v.val[0]);
                    ly = vminnmq_f32(ly, v.val[1]);
                    hy = vmaxnmq_f32(hy, v.val[1]);
                    lz = vminnmq_f32(lz, v.val[2]);
                    hz = vmaxnmq_f32(hz, v.val[2]);
                }
                a[2] = vminnmvq_f32(lz);
                b[2] = vmaxnmvq_f32(hz);
            } else {
                for (; i + 4 <= n; i += 4) {
                    const float32x4x2_t v = vld2q_f32(f + i * 2);
                    lx = vminnmq_f32(lx, v.val[0]);
                    hx = vmaxnmq_f32(hx, v.val[0]);
                    ly = vminnmq_f32(ly, v.val[1]);
                    hy = vmaxnmq_f32(hy, v.val[1]);
                }
            }
            a[0] = vminnmvq_f32(lx);
            b[0] = vmaxnmvq_f32(hx);
            a[1] = vminnmvq_f32(ly);
            b[1] = vmaxnmvq_f32(hy);
        }
#endif
        for (; i < n; ++i) {
            const float* q = f + i * d;
            for (size_t k = 0; k < d; ++k) {
                a[k] = q[k] < a[k] ? q[k] : a[k];
                b[k] = q[k] > b[k] ? q[k] : b[k];
            }
        }
        for (size_t k = 0; k < d; ++k) {
            s.stats[2 + 2 * k] = a[k] <= b[k] ? (double)a[k] : nan;
            s.stats[3 + 2 * k] = a[k] <= b[k] ? (double)b[k] : nan;
        }
    } else if (s.kind == CALIPER_NET_KIND_AUDIO && s.dtype == CALIPER_NET_DTYPE_F32) {
        const size_t n = s.data.size() / 4;
        if (n > 0) {
            double lo = nan, hi = nan, sum_sq = 0.0;
            range(f, n, &lo, &hi);
            for (size_t i = 0; i < n; ++i) {
                const double v = (double)f[i];
                sum_sq += v * v;
            }
            const double rms = std::sqrt(sum_sq / (double)n);
            if (std::isfinite(lo) && std::isfinite(hi) && std::isfinite(rms)) s.stats = {lo, hi, rms};
        }
    }
}

void NetSender::series_append(const std::string& view, uint64_t ptr, size_t n, uint64_t stamp_ns,
                              uint64_t stamps_ptr) {
    series_append_values(view, reinterpret_cast<const float*>(ptr), n, stamp_ns,
                         reinterpret_cast<const int64_t*>(stamps_ptr));
}

void NetSender::series_append_values(const std::string& view, const float* values, size_t n, uint64_t stamp_ns,
                                     const int64_t* stamps) {
    std::lock_guard<std::mutex> g(mu_);
    History& h = histories_[view];
    h.retain = retain_;
    h.append(values, n, stamp_ns, stamps);
    series_values_ += n;
    wake_all();
}

NetSender::Stats NetSender::collect() {
    Stats st;
    std::lock_guard<std::mutex> g(mu_);
    for (auto& [id, l] : links_) {
        st.ls.emplace_back(id, l.attached, l.subs.size(), l.frames_out, l.bytes_out, l.superseded,
                           l.snapshots_sent, l.series_sent);
        st.queued.emplace_back(l.control.size() + l.after_views.size(), l.control_bytes);
    }
    st.overflow = overflow_closed_;
    st.published = published_;
    st.http = http_requests_;
    st.refused = refused_;
    st.values = series_values_;
    for (auto& [v, h] : histories_) st.totals[v] = h.total;
    return st;
}

void NetSender::loop() {
    while (!stop_.load()) {
        const int timeout = next_timeout_ms();
        std::vector<Event> evs = server_->poll(timeout);
        std::lock_guard<std::mutex> g(mu_);
        if (listen_done_) {
            std::string err;
            if (!server_->listening() && !server_->listen((uint16_t)listen_port_, &err) && err.empty())
                err = "listen failed";
            listen_done_->set_value(err);
            listen_done_ = nullptr;
        }
        for (auto& e : evs) handle(e);
        timers();
        for (auto& [id, l] : links_)
            if (!l.upstream) pump(l);
    }
    {
        std::lock_guard<std::mutex> g(mu_);
        wire::Bye bye;
        bye.reason = CALIPER_NET_BYE_SHUTDOWN;
        bye.message = "the producer is closing";
        SharedBytes b = encode_message(bye);
        for (auto& [id, l] : links_) {
            if (l.upstream) continue;
            pump(l, /*final=*/true);
            if (b && server_->is_open(id)) server_->send(id, b);
        }
    }
    server_->shutdown(CALIPER_NET_CLOSE_GOING_AWAY);
    std::lock_guard<std::mutex> g(mu_);
    loop_done_ = true;
    if (listen_done_) {
        listen_done_->set_value("closed");
        listen_done_ = nullptr;
    }
    for (auto it = links_.begin(); it != links_.end();) {
        if (it->second.upstream) {
            ++it;
            continue;
        }
        push_ctl("closed", it->first);
        if (it->second.attached) attached_.fetch_sub(1);
        it = links_.erase(it);
    }
}

int NetSender::next_timeout_ms() {
    std::lock_guard<std::mutex> g(mu_);
    if (links_.empty()) return kMaxPollMs * 4;
    const uint64_t now = now_ns();
    uint64_t wait = (uint64_t)kMaxPollMs * 1000000ull;
    for (auto& [id, l] : links_) {
        if (l.upstream || server_->queued_bytes(id) >= kRoom) continue;
        for (auto& [n, s] : l.subs) {
            bool has = s.snap != nullptr;
            if (s.series) {
                auto h = histories_.find(s.view);
                has = h != histories_.end() && s.next < h->second.total;
            }
            if (!has) continue;
            const uint64_t due = s.last_sent_ns + s.interval_ns;
            wait = std::min(wait, due > now ? due - now : 0);
        }
    }
    return (int)((wait + 999999ull) / 1000000ull);
}

bool NetSender::xsend(Link& l, const SharedBytes& f, const std::shared_ptr<SendReceipt>& receipt) {
    return l.upstream ? (client_ && client_->send(f, receipt)) : server_->send(l.id, f, receipt);
}

void NetSender::xclose(Link& l, uint16_t code, const std::string& reason) {
    if (!l.upstream) server_->close(l.id, code, reason);
    else if (client_) client_->close(code, reason);
    l.closing = true;
}

size_t NetSender::xqueued(const Link& l) const {
    return l.upstream ? (client_ ? client_->queued_bytes() : 0) : server_->queued_bytes(l.id);
}

bool NetSender::xopen(const Link& l) const {
    return l.upstream ? (client_ && client_->state() == Client::State::Open) : server_->is_open(l.id);
}

void NetSender::wake_all() {
    server_->wake();
    if (client_) client_->wake();
}

void NetSender::push_ctl(const char* kind, ConnId c, std::vector<uint8_t> frame) {
    std::lock_guard<std::mutex> g(cmu_);
    ctl_.push_back(Ctl{kind, c, std::move(frame), false});
    ccv_.notify_all();
}

void NetSender::set_attached(Link& l, bool on) {
    if (l.attached == on) return;
    l.attached = on;
    attached_.fetch_add(on ? 1 : -1);
    push_ctl(on ? "attached" : "detached", l.id);
}

void NetSender::queue(Link& l, const wire::Message& m, bool terminal) {
    if (SharedBytes b = encode_message(m)) {
        push_control(l, std::move(b), false, false, terminal);
    } else if (terminal) {
        xclose(l, CALIPER_NET_CLOSE_PROTOCOL_ERROR, "cannot encode required outcome");
    }
}

bool NetSender::scene_frame(const Bytes& b) {
    if (b.size() < 10) return false;
    const uint16_t type = uint16_t(b[8] | (b[9] << 8));
    return type == CALIPER_NET_MSG_SCENE_UPDATE || type == CALIPER_NET_MSG_SCENE_CLEAR;
}

std::string NetSender::coalesce_key(const caliper_net::Bytes& b) {
    if (b.size() < 24) return {};
    const uint32_t magic =
        uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
    if (magic != CALIPER_NET_MAGIC) return {};
    const uint16_t type = uint16_t(b[8] | (b[9] << 8));
    if (type == CALIPER_NET_MSG_CONTROLS) return "C";
    if (type == CALIPER_NET_MSG_SESSIONS) return "S";
    if (type == CALIPER_NET_MSG_VIEWS) return "V";
    if (type != CALIPER_NET_MSG_SELECTION && type != CALIPER_NET_MSG_PROGRAM_STATE) return {};
    const uint32_t meta_len =
        uint32_t(b[16]) | (uint32_t(b[17]) << 8) | (uint32_t(b[18]) << 16) | (uint32_t(b[19]) << 24);
    const uint16_t sec_count = uint16_t(b[20] | (b[21] << 8));
    const size_t meta_off = 24 + 4 * size_t(sec_count);
    if (meta_off > b.size() || meta_len > b.size() - meta_off) return {};
    Json meta;
    std::string err;
    if (!Json::parse(reinterpret_cast<const char*>(b.data() + meta_off), meta_len, &meta, &err, 16) ||
        !meta.is_object())
        return {};
    if (type == CALIPER_NET_MSG_SELECTION) {
        const Json* sp = meta.find("space");
        if (sp && sp->is_string()) return "L:" + sp->as_string();
        return {};
    }
    const Json* req = meta.find("request_id");
    if (!req || req->is_null()) return "P";
    return {};
}

static SharedBytes merge_controls_points(const SharedBytes& older, const SharedBytes& newer) {
    if (!older || !newer || newer->size() < 24) return newer;
    wire::Message nm;
    if (wire::decode(newer->data(), newer->size(), &nm).status != wire::DecodeResult::Status::Ok) return newer;
    auto* nc = std::get_if<wire::Controls>(&nm);
    if (!nc || !nc->interventions.is_object() || nc->interventions.find("points") != nullptr) return newer;
    wire::Message om;
    if (wire::decode(older->data(), older->size(), &om).status != wire::DecodeResult::Status::Ok) return newer;
    auto* oc = std::get_if<wire::Controls>(&om);
    if (!oc || !oc->interventions.is_object()) return newer;
    const Json* pts = oc->interventions.find("points");
    if (!pts) return newer;
    nc->interventions.set("points", *pts);
    const uint16_t minor = uint16_t((*newer)[6] | ((*newer)[7] << 8));
    Bytes out;
    if (!wire::encode(nm, &out, nullptr, minor)) return newer;
    return std::make_shared<const Bytes>(std::move(out));
}

bool NetSender::push_control(Link& l, SharedBytes b, bool after_views, bool scene_hint, bool terminal,
                             std::string view, uint64_t view_id, uint32_t request_id) {
    if (l.overflow || l.closing) return false;
    const bool scene = scene_hint || scene_frame(*b);
    const std::string key = scene ? std::string() : coalesce_key(*b);
    if (!key.empty()) {
        auto it = l.coalesced.find(key);
        if (it != l.coalesced.end()) {
            if (key == "C") b = merge_controls_points(it->second, b);
            l.control_bytes = l.control_bytes - std::min(l.control_bytes, it->second->size()) + b->size();
            it->second = std::move(b);
            return true;
        }
        l.control_bytes += b->size();
        l.coalesced.emplace(key, std::move(b));
        (after_views ? l.after_views : l.control).push_back({nullptr, false, key, false, {}, 0, 0});
        return true;
    }
    size_t& bytes = scene ? l.scene_bytes : l.control_bytes;
    if (l.control.size() + l.after_views.size() >= kMaxControlFrames ||
        bytes + b->size() > (scene ? kMaxSceneBytes : max_control_bytes())) {
        l.overflow = true;
        ++overflow_closed_;
        l.control.clear();
        l.after_views.clear();
        l.coalesced.clear();
        l.control_bytes = 0;
        l.scene_bytes = 0;
        wake_all();
        return false;
    }
    bytes += b->size();
    auto& queue = after_views ? l.after_views : l.control;
    queue.push_back({std::move(b), scene, {}, terminal, std::move(view), view_id, request_id});
    return true;
}

bool NetSender::programs_enabled() const { return programs_ || g_watch_caps.load(); }
bool NetSender::interventions_enabled() const { return interventions_ || g_watch_caps.load(); }

std::vector<std::string> NetSender::capabilities(bool allow_full_occlusion) const {
    std::vector<std::string> caps = {CALIPER_NET_CAP_EVENTS, CALIPER_NET_CAP_SCENE_PIECES,
                                     CALIPER_NET_CAP_SCENES, CALIPER_NET_CAP_TIMELINES};
    if (audio_) caps.push_back(CALIPER_NET_CAP_AUDIO);
    if (controls_) {
        caps.push_back(CALIPER_NET_CAP_TEXT_PARAMS);
        caps.push_back(CALIPER_NET_CAP_CONTROLS);
        caps.push_back(CALIPER_NET_CAP_FINISHED_RUNS);
        caps.push_back(CALIPER_NET_CAP_SELECTION);
        if (interpretation_) caps.push_back(CALIPER_NET_CAP_INTERPRETATION);
        if (interpretation_ && eval_full_occlude_ && allow_full_occlusion)
            caps.push_back(CALIPER_NET_CAP_EVAL_FULL_OCCLUDE);
        if (interventions_enabled()) caps.push_back(CALIPER_NET_CAP_INTERVENTIONS);
        if (programs_enabled()) {
            caps.push_back(CALIPER_NET_CAP_PROGRAMS);
            caps.push_back(CALIPER_NET_CAP_RESOURCES);
        }
    }
    return caps;
}

const Json& NetSender::timelines() {
    static const Json t = [] {
        const std::string text =
            "[{\"kind\":\"sequence\",\"name\":\"step\"},{\"epoch\":true,\"kind\":\"time\",\"name\":\"time\"}]";
        Json v;
        std::string err;
        Json::parse(text.data(), text.size(), &v, &err, 8);
        return v;
    }();
    return t;
}

bool NetSender::announces(const std::vector<std::string>& caps, const char* cap) {
    return std::find(caps.begin(), caps.end(), cap) != caps.end();
}

std::vector<uint8_t> NetSender::link_info(const Link& l) {
    Json o = Json::object();
    o.set("controls", l.cap_controls);
    o.set("finished_runs", l.cap_finished_runs);
    o.set("selection", l.cap_selection);
    o.set("scenes", l.cap_scenes);
    o.set("programs", l.cap_programs);
    o.set("resources", l.cap_resources);
    o.set("scene_pieces", l.cap_scene_pieces);
    o.set("interventions", l.cap_interventions);
    o.set("interpretation", l.cap_interpretation);
    o.set(CALIPER_NET_CAP_EVAL_FULL_OCCLUDE, l.cap_eval_full_occlude);
    o.set("text_params", l.cap_text_params);
    o.set("audio", l.cap_audio);
    o.set("control", l.may_control);
    o.set("upstream", l.upstream);
    const std::string t = o.dump();
    return std::vector<uint8_t>(t.begin(), t.end());
}

void NetSender::fatal(Link& l, const std::string& code, const std::string& msg, uint16_t close_code) {
    wire::Error e;
    e.code = code;
    e.message = msg;
    e.fatal = true;
    if (SharedBytes b = encode_message(e)) xsend(l, b);
    xclose(l, close_code, msg.substr(0, 120));
}

void NetSender::drop_sub(Link& l, uint32_t sub) {
    auto it = l.subs.find(sub);
    if (it == l.subs.end()) return;
    if (it->second.group >= 0) {
        auto g = groups_.find(it->second.group);
        if (g != groups_.end()) {
            g->second.members.erase({l.id, sub});
            if (g->second.members.empty()) groups_.erase(g);
        }
    }
    if (data_wait_) data_wait_->erase({l.id, sub});
    l.subs.erase(it);
}

void NetSender::respond_static(ConnId c, const HttpRequest& r) {
    std::string path;
    if (!url_decode(r.path, &path)) path = r.path;
    std::string name = path.size() > 1 ? path.substr(1) : "index.html";
    if (!name.empty() && name.back() == '/') name += "index.html";
    std::vector<std::pair<std::string, std::string>> h = {{"Cache-Control", "no-store"},
                                                          {"X-Content-Type-Options", "nosniff"}};
    if (r.has_origin && wire::origin_allowed(r.origin)) {
        h.emplace_back("Access-Control-Allow-Origin", r.origin);
        h.emplace_back("Vary", "Origin");
    }
    auto it = assets_.find(name);
    if (it == assets_.end()) {
        if (name == "index.html" && (assets_.empty() || !assets_.count("index.html"))) {
            server_->respond(c, 200, "text/html; charset=utf-8", kNotBuilt, h);
            return;
        }
        server_->respond(c, 404, "text/plain; charset=utf-8", "Not Found\n", h);
        return;
    }
    std::ifstream f(it->second.path, std::ios::binary);
    if (!f) {
        server_->respond(c, 404, "text/plain; charset=utf-8", "Not Found\n", h);
        return;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    server_->respond(c, 200, it->second.content_type, ss.str(), h);
}

void NetSender::handle(Event& e) {
    using T = Event::Type;
    switch (e.type) {
        case T::Request: {
            ++http_requests_;
            const auto& r = e.request;
            if (!wire::host_allowed(r.host, port())) {
                ++refused_;
                server_->respond(e.conn, 403, "text/plain; charset=utf-8", "Forbidden: Host\n",
                                 {{"Cache-Control", "no-store"}});
            } else if (r.method != "GET") {
                server_->respond(e.conn, 405, "text/plain; charset=utf-8", "Method Not Allowed\n",
                                 {{"Allow", "GET"}, {"Cache-Control", "no-store"}});
            } else if (r.path == CALIPER_NET_PATH) {
                const int st = wire::upgrade_status(r, token_, port());
                if (st) {
                    ++refused_;
                    server_->reject(e.conn, st);
                } else if (!r.websocket) {
                    server_->respond(e.conn, 426, "text/plain; charset=utf-8", "Upgrade Required\n",
                                     {{"Cache-Control", "no-store"}});
                } else {
                    server_->accept(e.conn);
                }
            } else {
                respond_static(e.conn, r);
            }
            break;
        }
        case T::Open: {
            Link l;
            l.id = e.conn;
            l.opened_ms = monotonic_ms();
            links_[e.conn] = std::move(l);
            break;
        }
        case T::Message: {
            auto it = links_.find(e.conn);
            if (it != links_.end()) on_message(it->second, e);
            break;
        }
        case T::Writable:
        case T::Pong:
            break;
        case T::Closed: {
            auto it = links_.find(e.conn);
            if (it != links_.end()) {
                Link& l = it->second;
                for (auto sub = l.subs.begin(); sub != l.subs.end();) drop_sub(l, (sub++)->first);
                if (l.attached) attached_.fetch_sub(1);
                if (l.helloed) push_ctl("closed", l.id);
                links_.erase(it);
            }
            break;
        }
    }
}

void NetSender::on_message(Link& l, Event& e) {
    if (l.closing) return;
    if (!e.binary) {
        xclose(l, CALIPER_NET_CLOSE_UNSUPPORTED_DATA, "binary frames only");
        return;
    }
    wire::Message m;
    const wire::DecodeResult r = wire::decode(e.data.data(), e.data.size(), &m);
    if (r.status == wire::DecodeResult::Status::BadFrame) {
        xclose(l, (uint16_t)r.close_code, r.reason);
        return;
    }
    if (!l.helloed) {
        if (r.status == wire::DecodeResult::Status::BadMessage) {
            fatal(l, r.error_code, r.message, CALIPER_NET_CLOSE_PROTOCOL_ERROR);
            return;
        }
        if (std::holds_alternative<wire::Bye>(m)) {
            xclose(l, CALIPER_NET_CLOSE_NORMAL, "");
            return;
        }
        auto* h = std::get_if<wire::Hello>(&m);
        if (!h) {
            fatal(l, CALIPER_NET_ERR_BAD_REQUEST, "the first message is hello",
                  CALIPER_NET_CLOSE_PROTOCOL_ERROR);
            return;
        }
        if (h->role != CALIPER_NET_ROLE_VIEWER) {
            fatal(l, CALIPER_NET_ERR_UNSUPPORTED,
                  "caliper.serve() accepts viewers only; producers connect to a hub",
                  CALIPER_NET_CLOSE_ROLE_REFUSED);
            return;
        }
        size_t helloed = 0;
        for (auto& [id, x] : links_) helloed += x.helloed;
        if ((int)helloed >= max_conns_) {
            fatal(l, CALIPER_NET_ERR_LIMIT, "the server has reached its connection limit",
                  CALIPER_NET_CLOSE_SERVER_FULL);
            return;
        }
        l.helloed = true;
        l.heartbeat.start(monotonic_ms());
        l.cap_text_params = controls_ && announces(h->capabilities, CALIPER_NET_CAP_TEXT_PARAMS);
        l.cap_interpretation = interpretation_ && announces(h->capabilities, CALIPER_NET_CAP_INTERPRETATION);
        l.cap_controls = controls_ && announces(h->capabilities, CALIPER_NET_CAP_CONTROLS);
        l.cap_eval_full_occlude = l.cap_controls && l.cap_interpretation && eval_full_occlude_ &&
                                  announces(h->capabilities, CALIPER_NET_CAP_EVAL_FULL_OCCLUDE);
        l.cap_finished_runs = controls_ && announces(h->capabilities, CALIPER_NET_CAP_FINISHED_RUNS);
        l.cap_selection = controls_ && announces(h->capabilities, CALIPER_NET_CAP_SELECTION);
        l.cap_scenes = announces(h->capabilities, CALIPER_NET_CAP_SCENES);
        l.cap_scene_pieces = l.cap_scenes && announces(h->capabilities, CALIPER_NET_CAP_SCENE_PIECES);
        l.cap_timelines = announces(h->capabilities, CALIPER_NET_CAP_TIMELINES);
        l.cap_programs = controls_ && programs_enabled() && announces(h->capabilities, CALIPER_NET_CAP_PROGRAMS);
        l.cap_resources = l.cap_programs && announces(h->capabilities, CALIPER_NET_CAP_RESOURCES);
        l.cap_interventions =
            controls_ && interventions_enabled() && announces(h->capabilities, CALIPER_NET_CAP_INTERVENTIONS);
        l.cap_audio = audio_ && announces(h->capabilities, CALIPER_NET_CAP_AUDIO);
        l.may_control = l.cap_controls && allow_control_;
        wire::Welcome w;
        w.role = CALIPER_NET_ROLE_PRODUCER;
        w.capabilities = capabilities(l.cap_eval_full_occlude);
        w.software = software_;
        w.session = identity_;
        if (l.cap_controls) w.control = allow_control_;
        queue(l, w);
        wire::Sessions s;
        Json entry = identity_;
        entry.set("state", CALIPER_NET_SESSION_LIVE);
        entry.set("views", (uint64_t)views_.size());
        Json caps = Json::array();
        for (const auto& c : w.capabilities) caps.push(c);
        entry.set("capabilities", caps);
        s.sessions.push(entry);
        queue(l, s);
        push_ctl("opened", l.id, link_info(l));
        attach(l, ident_.id);
        return;
    }
    if (r.status == wire::DecodeResult::Status::BadMessage) {
        wire::Error err;
        err.code = r.error_code;
        if (l.cap_eval_full_occlude && r.type == CALIPER_NET_MSG_CONTROL) {
            const auto* op = r.frame.meta.find("op");
            const auto* request = r.frame.meta.find("interpretation");
            if (op && *op == Json(CALIPER_NET_OP_INTERPRET) &&
                request && wire::is_full_occlusion_request(*request)) {
                err.request_id = wire::control_request_id(r.frame);
                if (!err.request_id) {
                    xclose(l, CALIPER_NET_CLOSE_PROTOCOL_ERROR, "CONTROL has no valid request ID");
                    return;
                }
                err.in_reply_to = r.type;
                err.message = "Invalid CONTROL request.";
                queue(l, err, /*terminal=*/true);
                return;
            }
        }
        err.message = r.message;
        queue(l, err);
        return;
    }
    if (auto* p = std::get_if<wire::Ping>(&m)) {
        l.pong_pending = true;
        l.pong_nonce = p->nonce;
    } else if (auto* pong = std::get_if<wire::Pong>(&m)) {
        l.heartbeat.pong(pong->nonce);
    } else if (std::holds_alternative<wire::Unknown>(m)) {
    } else if (auto* a = std::get_if<wire::Attach>(&m)) {
        l.follows_default = false;
        if (a->session && *a->session != ident_.id) {
            wire::Error err;
            err.code = CALIPER_NET_ERR_UNKNOWN_SESSION;
            err.message = "no session " + *a->session;
            err.in_reply_to = CALIPER_NET_MSG_ATTACH;
            err.session = *a->session;
            queue(l, err);
        } else {
            attach(l, a->session ? *a->session : std::string());
        }
    } else if (auto* bye = std::get_if<wire::Bye>(&m)) {
        if (l.upstream && bye->reason == CALIPER_NET_BYE_REPLACED) up_replaced_ = true;
        xclose(l, CALIPER_NET_CLOSE_NORMAL, "bye");
    } else if (auto* er = std::get_if<wire::Error>(&m)) {
        if (er->fatal) xclose(l, CALIPER_NET_CLOSE_NORMAL, "peer error");
    } else if (std::holds_alternative<wire::Subscribe>(m) || std::holds_alternative<wire::Unsubscribe>(m) ||
               std::holds_alternative<wire::ViewRequest>(m) || std::holds_alternative<wire::Event>(m)) {
        to_consumer(l, m, e.data);
    } else if (auto* c = std::get_if<wire::Control>(&m)) {
        if (wire::is_full_occlusion_request(c->interpretation)) {
            if (!c->request_id) {
                xclose(l, CALIPER_NET_CLOSE_PROTOCOL_ERROR, "CONTROL has no valid request ID");
                return;
            }
            if (!l.cap_eval_full_occlude || !eval_full_occlude_) {
                wire::ControlReply rep;
                rep.request_id = c->request_id;
                rep.op = c->op;
                rep.status = CALIPER_NET_STATUS_ERROR;
                rep.error = Json::object();
                rep.error.set("code", caliper_codes::kInterpretUnsupported);
                rep.error.set("message", "Full occlusion is unavailable on this connection.");
                queue(l, rep, /*terminal=*/true);
                return;
            }
        }
        if (l.cap_controls) {
            to_consumer(l, m, e.data);
        } else {
            wire::Error err;
            err.code = CALIPER_NET_ERR_BAD_REQUEST;
            err.message = "a CONTROL needs the capability controls in HELLO";
            err.in_reply_to = CALIPER_NET_MSG_CONTROL;
            err.request_id = c->request_id;
            queue(l, err);
        }
    } else if (auto* pg = std::get_if<wire::Program>(&m)) {
        if (l.cap_programs) {
            to_consumer(l, m, e.data);
        } else {
            wire::Error err;
            err.code = CALIPER_NET_ERR_UNSUPPORTED;
            err.message = "a PROGRAM needs the capability programs in HELLO";
            err.in_reply_to = CALIPER_NET_MSG_PROGRAM;
            err.request_id = pg->request_id;
            queue(l, err);
        }
    } else {
        fatal(l, CALIPER_NET_ERR_BAD_REQUEST,
              std::string("a producer does not accept ") + wire::type_name(r.type),
              CALIPER_NET_CLOSE_PROTOCOL_ERROR);
    }
}

void NetSender::to_consumer(Link& l, const wire::Message& m, Bytes& data) {
    const bool is_event = std::holds_alternative<wire::Event>(m);
    bool queued = false;
    {
        std::lock_guard<std::mutex> g(cmu_);
        size_t& n = ctl_per_conn_[l.id];
        if (n < kMaxControlPerConn) {
            ++n;
            ctl_.push_back(Ctl{"msg", l.id, std::move(data), is_event});
            ccv_.notify_all();
            queued = true;
        } else if (is_event) {
            auto it = std::find_if(ctl_.begin(), ctl_.end(),
                                   [&](const Ctl& c) { return c.conn == l.id && c.is_event; });
            if (it != ctl_.end()) {
                ctl_.erase(it);
                ctl_.push_back(Ctl{"msg", l.id, std::move(data), true});
                ccv_.notify_all();
                queued = true;
            }
        }
    }
    if (queued) return;
    ++refused_;
    if (auto* s = std::get_if<wire::Subscribe>(&m)) {
        wire::ViewReply rep;
        rep.request_id = s->request_id;
        rep.sub = s->sub;
        rep.view = s->view;
        Json err = Json::object();
        err.set("code", CALIPER_NET_ERR_LIMIT);
        err.set("message", "too many requests waiting");
        rep.error = err;
        queue(l, rep, l.scoped_delivery && s->view.rfind("eval.own1.", 0) == 0);
    } else if (auto* v = std::get_if<wire::ViewRequest>(&m)) {
        wire::ViewReply rep;
        rep.request_id = v->request_id;
        rep.sub = v->sub;
        rep.view = v->view;
        Json err = Json::object();
        err.set("code", CALIPER_NET_ERR_LIMIT);
        err.set("message", "too many requests waiting");
        rep.error = err;
        queue(l, rep);
    } else if (auto* c = std::get_if<wire::Control>(&m)) {
        wire::ControlReply rep;
        rep.request_id = c->request_id;
        rep.op = c->op;
        rep.status = CALIPER_NET_STATUS_ERROR;
        rep.name = c->name;
        Json err = Json::object();
        err.set("code", CALIPER_NET_ERR_LIMIT);
        err.set("message", "too many requests waiting");
        rep.error = err;
        queue(l, rep, wire::is_full_occlusion_request(c->interpretation));
    } else if (auto* pg = std::get_if<wire::Program>(&m)) {
        wire::Error err;
        err.code = CALIPER_NET_ERR_LIMIT;
        err.message = "too many requests waiting";
        err.in_reply_to = CALIPER_NET_MSG_PROGRAM;
        err.request_id = pg->request_id;
        queue(l, err);
    }
}

void NetSender::attach(Link& l, const std::string& session) {
    if (session.empty()) {
        for (auto it = l.subs.begin(); it != l.subs.end();) drop_sub(l, (it++)->first);
        set_attached(l, false);
    } else {
        set_attached(l, true);
    }
    l.views_pending = true;
}

void NetSender::timers() {
    const uint64_t now = monotonic_ms();
    for (auto& [id, l] : links_)
        if (!l.upstream) timer(l, now);
}

void NetSender::timer(Link& l, uint64_t now) {
    // The pump owns the close for an overflow already found during dispatch.
    if (l.overflow || l.closing || !xopen(l)) return;
    if (!l.helloed) {
        if (now - l.opened_ms >= (uint64_t)handshake_ms_)
            xclose(l, CALIPER_NET_CLOSE_HANDSHAKE_TIMEOUT, kPeerHandshakeTimeout);
        return;
    }
    if (l.heartbeat.expired_after_input(now, pong_ms_, [&] {
            return l.upstream ? client_->snapshot_input() : server_->snapshot_input(l.id);
        })) {
        xclose(l, CALIPER_NET_CLOSE_IDLE_TIMEOUT, kPeerPongTimeout);
    } else if (l.heartbeat.due(now, ping_ms_)) {
        l.heartbeat.send_ping([&](SharedBytes frame, const auto& receipt) {
            if (!push_control(l, std::move(frame))) return false;
            l.control.back().receipt = receipt;
            return true;
        });
    }
}

void NetSender::pump(Link& l, bool final) {
    if (l.overflow && !l.closing) {
        xclose(l, kCloseOverflow, "control queue full");
        return;
    }
    if (l.closing || !xopen(l)) return;
    const uint64_t now = now_ns();
    while (final || xqueued(l) < kRoom) {
        SharedBytes f;
        std::shared_ptr<SendReceipt> receipt;
        std::string eval_id;
        bool terminal = false, sending_views = false;
        if (l.pong_pending) {
            f = encode_message(wire::Pong{l.pong_nonce});
            l.pong_pending = false;
        } else if (l.views_pending && l.control.empty()) {
            wire::Views v;
            if (l.attached) {
                v.session = l.upstream && !up_session_.empty() ? up_session_ : ident_.id;
                Json list = l.cap_scenes
                                ? (l.cap_selection && views_sel_.is_array() ? views_sel_ : views_)
                                : (l.cap_selection && views_sel_.is_array() ? views_sel_plain_ : views_plain_);
                if (!(audio_ && l.cap_audio)) list = without_audio(list);
                v.views = std::move(list);
                if (l.cap_timelines) v.timelines = timelines();
            }
            f = encode_message(v);
            l.views_pending = false;
            sending_views = true;
            l.views_sent = false;
            terminal = l.scoped_delivery;
            for (auto& q : l.after_views) {
                if (q.view.empty()) continue;
                terminal = true;
                if (f && offers_view(v.views, q.view, q.view_id)) q.view.clear();
            }
            l.control.swap(l.after_views);
        } else if (!l.control.empty()) {
            Link::QueuedFrame qf = std::move(l.control.front());
            l.control.pop_front();
            receipt = std::move(qf.receipt);
            terminal = qf.terminal;
            if (!qf.coalesce_key.empty()) {
                auto it = l.coalesced.find(qf.coalesce_key);
                if (it == l.coalesced.end()) continue;
                f = std::move(it->second);
                l.coalesced.erase(it);
                l.control_bytes -= std::min(l.control_bytes, f->size());
            } else {
                f = std::move(qf.bytes);
                size_t& bytes = qf.scene ? l.scene_bytes : l.control_bytes;
                bytes -= std::min(bytes, f->size());
                if (!qf.view.empty()) {
                    wire::Error e;
                    e.code = CALIPER_NET_ERR_INTERNAL;
                    e.message = "The evaluation view is unavailable.";
                    e.in_reply_to = CALIPER_NET_MSG_CONTROL;
                    e.request_id = qf.request_id;
                    f = encode_message(e);
                }
            }
        } else {
            f = next_data(l, now, final, terminal, eval_id);
        }
        if (!f) {
            if (terminal) xclose(l, CALIPER_NET_CLOSE_PROTOCOL_ERROR, "cannot encode required outcome");
            break;
        }
        const auto start = caliper_load::file && !eval_id.empty() ? caliper_load::now() : 0;
        if (!xsend(l, f, receipt)) {
            if (receipt) l.heartbeat.discard_ping();
            if (terminal) xclose(l, kCloseOverflow, "cannot send required outcome");
            break;
        }
        if (start) caliper_load::record("pen.sender", eval_id, start, caliper_load::now());
        if (sending_views) l.views_sent = true;
        ++l.frames_out;
        l.bytes_out += f->size();
    }
}

SharedBytes NetSender::next_data(Link& l, uint64_t now, bool final, bool& required, std::string& eval_id) {
    for (auto& [n, s] : l.subs) {
        if (!s.series) continue;
        auto h = histories_.find(s.view);
        if (h == histories_.end() || s.next >= h->second.total) continue;
        if (!final && s.last_sent_ns && now < s.last_sent_ns + s.interval_ns) continue;
        const uint64_t start = std::max(s.next, h->second.first());
        const uint64_t stop = std::min<uint64_t>(h->second.total, start + CALIPER_NET_SERIES_MAX_VALUES);
        h->second.values(start, stop, &scratch_);
        wire::Series m;
        m.sub = s.sub;
        m.view = s.view;
        m.start = start;
        m.total = h->second.total;
        m.stamp_ns = h->second.stamp_ns;
        m.values = wire::Section::make("values", CALIPER_NET_DTYPE_F32, {(int64_t)(stop - start)},
                                       scratch_.data(), (stop - start) * 4);
        if (l.cap_timelines && h->second.has_stamps) {
            h->second.stamps_slice(start, stop, &stamps_scratch_);
            m.stamps = wire::Section::make("stamps", CALIPER_NET_DTYPE_I64, {(int64_t)(stop - start), 2},
                                           stamps_scratch_.data(), (stop - start) * 16);
        }
        s.next = stop;
        s.last_sent_ns = now;
        ++l.series_sent;
        return encode_message(m);
    }
    for (;;) {
        Sub* best = nullptr;
        for (auto& [n, s] : l.subs) {
            if (!s.snap) continue;
            if (!final && s.last_sent_ns && now < s.last_sent_ns + s.interval_ns) continue;
            if (!best || s.last_sent_ns < best->last_sent_ns) best = &s;
        }
        if (!best) return nullptr;
        std::shared_ptr<const Snap> sn = std::move(best->snap);
        best->snap.reset();
        if (sn->kind == CALIPER_NET_KIND_AUDIO && !(audio_ && l.cap_audio)) continue;
        best->last_sent_ns = now;
        ++l.snapshots_sent;
        wire::Snapshot m;
        m.sub = best->sub;
        m.view = sn->view;
        m.seq = sn->seq;
        m.stamp_ns = sn->stamp_ns;
        m.kind = sn->kind;
        m.sample_rate = sn->sample_rate;
        auto g = groups_.find(best->group);
        m.data_view = g != groups_.end() ? g->second.data_view : Json::object();
        m.data = wire::Section::make("data", sn->dtype, sn->shape, sn->data.data(), sn->data.size());
        if (sn->has_aux)
            m.aux = wire::Section::make("aux", CALIPER_NET_DTYPE_F32, {(int64_t)(sn->aux.size() / 4)},
                                        sn->aux.data(), sn->aux.size());
        m.colormap = sn->colormap;
        m.flags = sn->flags;
        m.vmin = sn->vmin;
        m.vmax = sn->vmax;
        m.stats = sn->stats;
        m.axes = sn->axes;
        m.tile = sn->tile;
        m.points_dims = sn->points_dims;
        m.label_count = sn->label_count;
        if (l.cap_programs && sn->cadence.is_object()) m.cadence = sn->cadence;
        if (l.cap_timelines && sn->has_stamp)
            m.stamp = wire::Section::make("stamp", CALIPER_NET_DTYPE_I64, {2}, sn->stamp, sizeof sn->stamp);
        required = l.cap_eval_full_occlude && !best->eval_id.empty();
        if (SharedBytes f = encode_message(m)) {
            ++best->snapshots_sent;
            if (required) eval_id = std::move(best->eval_id);
            return f;
        }
        --l.snapshots_sent;
        if (required) {
            wire::Error e;
            e.code = CALIPER_NET_ERR_INTERNAL;
            e.message = "The evaluation snapshot could not be encoded.";
            e.in_reply_to = CALIPER_NET_MSG_SNAPSHOT;
            e.sub = best->sub;
            e.view = best->view;
            drop_sub(l, best->sub);
            return encode_message(e);
        }
    }
}

void NetSender::up_loop() {
    int backoff_ms = 500;
    while (!up_stop_.load()) {
        std::string url;
        Json hello_id;
        {
            std::lock_guard<std::mutex> g(mu_);
            client_ = std::make_unique<Client>(opt_);
            url = up_url_;
            hello_id = up_identity_;
            if (!up_session_.empty()) hello_id.set("id", up_session_);
            ++up_attempts_;
            up_state_ = "connecting";
        }
        std::string err;
        bool ok = client_->connect(url, &err);
        const ConnId cid = next_up_id_++;
        auto hello_sent = std::make_shared<SendReceipt>();
        bool helloed = false, closed = !ok;
        bool announced_full_occlusion = false;
        while (ok && !closed && !up_stop_.load()) {
            int timeout = kMaxPollMs;
            std::vector<Event> evs = client_->poll(timeout);
            std::lock_guard<std::mutex> g(mu_);
            for (auto& e : evs) {
                using T = Event::Type;
                if (e.type == T::Open) {
                    wire::Hello h;
                    h.role = CALIPER_NET_ROLE_PRODUCER;
                    h.capabilities = capabilities(true);
                    announced_full_occlusion = announces(h.capabilities, CALIPER_NET_CAP_EVAL_FULL_OCCLUDE);
                    h.software = software_;
                    h.session = hello_id;
                    const SharedBytes frame = encode_message(h);
                    if (client_->state() == Client::State::Open && (!frame || !client_->send(frame, hello_sent))) {
                        err = "could not send HELLO to the hub";
                        client_->close(CALIPER_NET_CLOSE_PROTOCOL_ERROR, err);
                    }
                } else if (e.type == T::Message && !helloed && err.empty()) {
                    wire::Message m;
                    const wire::DecodeResult r = wire::decode(e.data.data(), e.data.size(), &m);
                    auto* w = e.binary && r.ok() ? std::get_if<wire::Welcome>(&m) : nullptr;
                    wire::Identity got;
                    if (!w || w->role != CALIPER_NET_ROLE_HUB || !wire::Identity::parse(w->session, &got)) {
                        err = "the hub's first message was not a WELCOME with a session";
                        client_->close(CALIPER_NET_CLOSE_PROTOCOL_ERROR, err);
                        continue;
                    }
                    helloed = true;
                    up_session_ = got.id;
                    up_state_ = "connected";
                    ++up_connects_;
                    backoff_ms = 500;
                    Link l;
                    l.id = cid;
                    l.upstream = true;
                    l.helloed = true;
                    l.follows_default = false;
                    l.heartbeat.start(monotonic_ms());
                    l.cap_text_params = controls_ && announces(w->capabilities, CALIPER_NET_CAP_TEXT_PARAMS);
                    l.cap_interpretation =
                        interpretation_ && announces(w->capabilities, CALIPER_NET_CAP_INTERPRETATION);
                    l.cap_controls = controls_ && announces(w->capabilities, CALIPER_NET_CAP_CONTROLS);
                    l.cap_eval_full_occlude = l.cap_controls && l.cap_interpretation && announced_full_occlusion &&
                                              announces(w->capabilities, CALIPER_NET_CAP_EVAL_FULL_OCCLUDE);
                    l.cap_finished_runs = controls_ && announces(w->capabilities, CALIPER_NET_CAP_FINISHED_RUNS);
                    l.cap_selection = controls_ && announces(w->capabilities, CALIPER_NET_CAP_SELECTION);
                    l.cap_scenes = announces(w->capabilities, CALIPER_NET_CAP_SCENES);
                    l.cap_scene_pieces = l.cap_scenes && announces(w->capabilities, CALIPER_NET_CAP_SCENE_PIECES);
                    l.cap_timelines = announces(w->capabilities, CALIPER_NET_CAP_TIMELINES);
                    l.cap_programs =
                        controls_ && programs_enabled() && announces(w->capabilities, CALIPER_NET_CAP_PROGRAMS);
                    l.cap_resources = l.cap_programs && announces(w->capabilities, CALIPER_NET_CAP_RESOURCES);
                    l.cap_interventions = controls_ && interventions_enabled() &&
                                          announces(w->capabilities, CALIPER_NET_CAP_INTERVENTIONS);
                    l.cap_audio = audio_ && announces(w->capabilities, CALIPER_NET_CAP_AUDIO);
                    l.may_control = l.cap_controls && w->control.value_or(false);
                    std::vector<uint8_t> info = link_info(l);
                    links_[cid] = std::move(l);
                    push_ctl("opened", cid, std::move(info));
                    set_attached(links_[cid], true);
                    links_[cid].views_pending = true;
                } else if (e.type == T::Message) {
                    auto it = links_.find(cid);
                    if (it != links_.end()) on_message(it->second, e);
                } else if (e.type == T::Closed) {
                    closed = true;
                    if (!e.reason.empty()) err = e.reason;
                    else if (err.empty()) err = "closed with " + std::to_string(e.code);
                }
            }
            if (closed) break;
            const auto sent = hello_sent->sent_ms();
            if (!helloed && client_->state() == Client::State::Open && sent &&
                monotonic_ms() - *sent >= (uint64_t)handshake_ms_) {
                err = kPeerHandshakeTimeout;
                client_->close(CALIPER_NET_CLOSE_HANDSHAKE_TIMEOUT, err);
            }
            auto it = links_.find(cid);
            if (it != links_.end()) {
                timer(it->second, monotonic_ms());
                pump(it->second);
            }
        }
        if (up_stop_.load() && client_ && client_->state() == Client::State::Open) {
            std::lock_guard<std::mutex> g(mu_);
            auto it = links_.find(cid);
            if (it != links_.end()) pump(it->second, /*final=*/true);
            wire::Bye bye;
            bye.reason = CALIPER_NET_BYE_SHUTDOWN;
            bye.message = "the producer is closing";
            if (SharedBytes b = encode_message(bye)) client_->send(b);
            client_->close(CALIPER_NET_CLOSE_GOING_AWAY, "shutdown");
        }
        if (up_stop_.load()) {
            // A stop during setup must also finish the opening connection.
            client_->close(CALIPER_NET_CLOSE_GOING_AWAY, "shutdown");
            // A synchronous connect failure leaves no connection to drain.
            while (client_->state() == Client::State::Closing) client_->poll(-1);
        }
        {
            std::lock_guard<std::mutex> g(mu_);
            auto it = links_.find(cid);
            if (it != links_.end()) {
                for (auto sub = it->second.subs.begin(); sub != it->second.subs.end();)
                    drop_sub(it->second, (sub++)->first);
                if (it->second.attached) attached_.fetch_sub(1);
                push_ctl("closed", cid);
                links_.erase(it);
            }
            client_.reset();
            if (!err.empty()) up_error_ = err;
            up_state_ = up_stop_.load() ? "closed" : up_replaced_ ? "replaced" : "waiting";
        }
        if (up_stop_.load() || up_replaced_) break;
        std::unique_lock<std::mutex> lk(up_mu_);
        up_cv_.wait_for(lk, std::chrono::milliseconds(backoff_ms), [this] { return up_stop_.load(); });
        backoff_ms = std::min(backoff_ms * 2, 30000);
    }
}

}  // namespace caliper_net
