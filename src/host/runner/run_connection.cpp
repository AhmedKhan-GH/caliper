// The model runner's viewer connection to one managed run (run_connection.h).
#include "run_connection.h"

#include "../../caliper_codes.gen.h"
#include "live/probe_history_series.h"
#include "net/wire.h"
#include "net/ws.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <variant>

namespace caliper_runner {

namespace wire = caliper_net::wire;
using caliper_net::Json;
using nlohmann::json;

namespace {

Json to_net(const json& v) {
    Json out;
    const std::string text = v.dump();
    std::string err;
    if (!Json::parse(text.data(), text.size(), &out, &err)) return Json();
    return out;
}

json from_net(const Json& v) {
    json out = json::parse(v.dump(), nullptr, false);
    return out.is_discarded() ? json() : out;
}

bool token_char(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

}  // namespace

std::string stream_url_of(const std::string& link, std::string* error) {
    auto fail = [&](const std::string& why) {
        if (error) *error = "The stream link " + link.substr(0, link.find('?')) + " is not a link of this computer: " + why;
        return std::string();
    };
    std::string rest;
    if (link.rfind("http://", 0) == 0) {
        rest = link.substr(7);
    } else if (link.rfind("ws://", 0) == 0) {
        rest = link.substr(5);
    } else {
        return fail("it starts with neither http:// nor ws://.");
    }
    const std::size_t slash = rest.find_first_of("/?");
    const std::string authority = rest.substr(0, slash);
    const std::size_t colon = authority.rfind(':');
    if (colon == std::string::npos) return fail("it names no port.");
    const std::string host = authority.substr(0, colon);
    const std::string port = authority.substr(colon + 1);
    if (host != "127.0.0.1" && host != "localhost") return fail("its host is not 127.0.0.1.");
    if (port.empty() || port.size() > 5 || !std::all_of(port.begin(), port.end(), [](char c) { return c >= '0' && c <= '9'; }))
        return fail("its port is not a number.");
    const std::size_t q = link.find("token=");
    if (q == std::string::npos) return fail("it carries no token.");
    std::string token = link.substr(q + 6);
    token = token.substr(0, token.find('&'));
    if (token.size() < 22 || token.size() > 128 || !std::all_of(token.begin(), token.end(), token_char))
        return fail("its token is not valid.");
    return "ws://" + host + ":" + port + CALIPER_NET_PATH + "?token=" + token;
}

bool RunConnection::Snapshot::uniform_history() const {
    if (history.empty()) return false;
    const StampedSnapshot& first = history.front();
    if (first.shape.empty() || first.bytes.empty()) return false;
    for (const StampedSnapshot& entry : history) {
        if (entry.dtype != first.dtype || entry.shape != first.shape || entry.bytes.size() != first.bytes.size())
            return false;
    }
    return true;
}

RunConnection::RunConnection(std::size_t max_values)
    : RunConnection(max_values, kMaxSnapshotsPerView, kMaxSnapshotHistoryBytes) {}

RunConnection::RunConnection(std::size_t max_values, std::size_t max_snapshots_per_view,
                             std::size_t max_snapshot_history_bytes)
    : max_values_(std::max<std::size_t>(1, max_values)),
      max_snapshots_per_view_(max_snapshots_per_view),
      max_snapshot_history_bytes_(max_snapshot_history_bytes) {}

RunConnection::~RunConnection() = default;

bool RunConnection::open(const std::string& link, std::string* error) {
    const std::string url = stream_url_of(link, error);
    if (url.empty()) return false;
    interpretation_ = false;
    text_params_ = false;
    timelines_listed_ = false;
    session_.clear();
    controls_ = json();
    interpretation_replies_.clear();
    subscribed_.clear();
    sub_views_.clear();
    probe_offer_rows_.reset();
    snapshots_.clear();
    snapshot_history_bytes_ = 0;
    next_history_order_ = 0;
    client_ = std::make_unique<caliper_net::Client>();
    std::string err;
    if (!client_->connect(url, &err)) {
        if (error) *error = "The runner could not connect to the run's stream: " + err;
        client_.reset();
        state_ = State::closed;
        close_reason_ = "The connection failed: " + err;
        return false;
    }
    state_ = State::connecting;
    return true;
}

void RunConnection::wake() {
    if (client_) client_->wake();
}

void RunConnection::close() {
    if (client_ && state_ != State::closed) client_->close();
    client_.reset();
    if (state_ != State::closed) {
        state_ = State::closed;
        if (close_reason_.empty()) close_reason_ = "The runner closed the connection.";
    }
}

void RunConnection::send_bytes(const std::vector<std::uint8_t>& bytes) {
    if (client_) client_->send(bytes.data(), bytes.size(), true);
}

bool RunConnection::poll(int timeout_ms) {
    if (!client_ || state_ == State::closed) return false;
    bool changed = false;
    for (caliper_net::Event& e : client_->poll(timeout_ms)) {
        switch (e.type) {
            case caliper_net::Event::Type::Open: {
                state_ = State::open;
                changed = true;
                wire::Hello hello;
                hello.role = CALIPER_NET_ROLE_VIEWER;
                hello.capabilities = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_INTERVENTIONS,
                                      CALIPER_NET_CAP_INTERPRETATION, CALIPER_NET_CAP_TEXT_PARAMS,
                                      CALIPER_NET_CAP_TIMELINES, CALIPER_NET_CAP_FINISHED_RUNS};
                Json software = Json::object();
                software.set("name", "caliper-runner");
                software.set("version", "1");
                hello.software = software;
                std::vector<std::uint8_t> bytes;
                if (wire::encode(hello, &bytes)) send_bytes(bytes);
                break;
            }
            case caliper_net::Event::Type::Message:
                if (e.binary) {
                    const State previous_state = state_;
                    const std::size_t before = replies_.size();
                    const auto revision = interpretation_revision_;
                    const json old_controls = controls_;
                    std::uint64_t totals = 0;
                    for (const auto& s : series_) totals += s.second.total;
                    std::uint64_t snap_before = 0;
                    for (const auto& s : snapshots_) snap_before += s.second.generation;
                    on_message(e.data);
                    std::uint64_t after = 0;
                    for (const auto& s : series_) after += s.second.total;
                    std::uint64_t snap_after = 0;
                    for (const auto& s : snapshots_) snap_after += s.second.generation;
                    if (state_ != previous_state || interpretation_revision_ != revision ||
                        replies_.size() != before || controls_ != old_controls ||
                        after != totals || snap_after != snap_before) changed = true;
                }
                break;
            case caliper_net::Event::Type::Closed:
                state_ = State::closed;
                close_reason_ = e.reason.empty() ? "The run's stream closed (code " + std::to_string(e.code) + ")."
                                                 : "The run's stream closed: " + e.reason;
                changed = true;
                break;
            default:
                break;
        }
        if (!client_) break;
    }
    if (state_ == State::closed) client_.reset();
    return changed;
}

void RunConnection::on_message(const std::vector<std::uint8_t>& bytes) {
    wire::Message msg;
    const wire::DecodeResult r = wire::decode(bytes.data(), bytes.size(), &msg);
    if (!r.ok()) {
        const auto* op = r.frame.meta.find("op");
        const bool interpretation = op && op->is_string() && op->as_string() == CALIPER_NET_OP_INTERPRET;
        const bool missing_operation = !op || !op->is_string() || op->as_string().empty();
        if (r.type == CALIPER_NET_MSG_CONTROL_REPLY && (interpretation || missing_operation)) {
            const auto* id = r.frame.meta.find("request_id");
            std::uint64_t request = 0;
            const bool identified = id && id->get_u64(&request) && request <= std::numeric_limits<std::uint32_t>::max();
            // Only a known request ID can identify a reply without an operation.
            if (!identified && !interpretation) return;
            for (auto& [pending_id, entry] : interpretation_replies_) {
                auto& reply = entry.second;
                if ((identified && pending_id != request) || reply.status != CALIPER_NET_STATUS_QUEUED) continue;
                reply.status = CALIPER_NET_STATUS_ERROR;
                reply.error_code = CALIPER_NET_ERR_BAD_REQUEST;
                reply.error_message = "The producer sent an invalid interpretation reply. Check its protocol version.";
                ++interpretation_revision_;
            }
        }
        return;
    }
    if (const auto* w = std::get_if<wire::Welcome>(&msg)) {
        control_allowed_ = w->control.value_or(false);
        interpretation_ = std::find(w->capabilities.begin(), w->capabilities.end(), CALIPER_NET_CAP_INTERPRETATION) != w->capabilities.end();
        text_params_ = std::find(w->capabilities.begin(), w->capabilities.end(), CALIPER_NET_CAP_TEXT_PARAMS) != w->capabilities.end();
        if (const Json* id = w->session.find("id"); id && id->is_string()) session_ = id->as_string();
    } else if (const auto* v = std::get_if<wire::Views>(&msg)) {
        const std::string next_session = v->session.value_or("");
        if (!v->session || next_session != session_) controls_ = json();
        session_ = next_session;
        const Json* first = v->timelines.is_array() && !v->timelines.items().empty() ? &v->timelines.items().front() : nullptr;
        const Json* kind = first && first->is_object() ? first->find("kind") : nullptr;
        const Json* name = first && first->is_object() ? first->find("name") : nullptr;
        timelines_listed_ = kind && kind->is_string() && kind->as_string() == CALIPER_NET_TIMELINE_SEQUENCE &&
                            name && name->is_string() && name->as_string() == "step";
        probe_offer_rows_ = caliper_live::probe_history_offer_rows(*v, timelines_listed_);
        for (const wire::ViewInfo& info : v->list) {
            const bool is_series = info.kind == CALIPER_NET_KIND_SERIES;
            const bool is_snapshot = info.kind == CALIPER_NET_KIND_HEATMAP || info.kind == CALIPER_NET_KIND_IMAGE;
            if (is_series && caliper_live::is_probe_history_series(info.name, probe_offer_rows_)) {
                series_.erase(info.name);
                if (const auto sub = subscribed_.find(info.name); sub != subscribed_.end()) {
                    std::vector<std::uint8_t> out;
                    if (wire::encode(wire::Unsubscribe{sub->second}, &out)) send_bytes(out);
                    sub_views_.erase(sub->second);
                    subscribed_.erase(sub);
                }
                continue;
            }
            if ((!is_series && !is_snapshot) || subscribed_.count(info.name)) continue;
            wire::Subscribe sub;
            sub.sub = next_sub_++;
            sub.view = info.name;
            sub.request_id = next_request_++;
            if (is_snapshot) sub.max_rate = static_cast<double>(CALIPER_NET_DEFAULT_RATE_HZ);
            std::vector<std::uint8_t> out;
            if (!wire::encode(sub, &out)) continue;
            subscribed_[info.name] = sub.sub;
            sub_views_[sub.sub] = info.name;
            send_bytes(out);
        }
    } else if (const auto* sn = std::get_if<wire::Snapshot>(&msg)) {
        const auto it = sub_views_.find(sn->sub);
        const std::string name = it != sub_views_.end() ? it->second : sn->view;
        if (name.empty() || sn->empty || !sn->data.data || sn->data.encoding != CALIPER_NET_ENCODING_RAW) return;
        SnapshotDtype dtype = SnapshotDtype::f32;
        std::size_t item_bytes = 0;
        if (sn->kind == CALIPER_NET_KIND_HEATMAP) {
            if (sn->data.dtype != CALIPER_NET_DTYPE_F32 || sn->data.shape.size() != 2) return;
            dtype = SnapshotDtype::f32;
            item_bytes = sizeof(float);
        } else if (sn->kind == CALIPER_NET_KIND_IMAGE) {
            if (sn->data.dtype != CALIPER_NET_DTYPE_U8 || sn->data.shape.size() != 3 || sn->data.shape[2] != 4) return;
            dtype = SnapshotDtype::u8;
            item_bytes = 1;
        } else {
            return;
        }
        for (std::int64_t dim : sn->data.shape)
            if (dim <= 0) return;
        const std::int64_t count = sn->data.count();
        if (count <= 0 || static_cast<std::uint64_t>(count) > std::numeric_limits<std::size_t>::max() / item_bytes) return;
        const std::size_t expected_bytes = static_cast<std::size_t>(count) * item_bytes;
        if (sn->data.size != expected_bytes) return;

        std::optional<std::int64_t> step;
        if (timelines_listed_ && sn->stamp && sn->stamp->encoding == CALIPER_NET_ENCODING_RAW &&
            sn->stamp->is(CALIPER_NET_DTYPE_I64, 1) && sn->stamp->shape[0] >= 1 &&
            sn->stamp->data && sn->stamp->size >= sizeof(std::int64_t)) {
            std::int64_t raw = 0;
            std::memcpy(&raw, sn->stamp->data, sizeof raw);
            if (raw != CALIPER_NET_STAMP_ABSENT) step = raw;
        }

        Snapshot& snap = snapshots_[name];
        snap.kind = sn->kind;
        snap.dtype = dtype;
        snap.shape = sn->data.shape;
        snap.bytes.assign(sn->data.data, sn->data.data + sn->data.size);
        snap.step = step;
        ++snap.generation;

        if (step && max_snapshots_per_view_ > 0 && max_snapshot_history_bytes_ > 0 &&
            snap.bytes.size() <= max_snapshot_history_bytes_) {
            const std::uint64_t order = ++next_history_order_;
            if (!snap.history.empty() && snap.history.back().step == *step) {
                StampedSnapshot& back = snap.history.back();
                snapshot_history_bytes_ -= back.bytes.size();
                back.dtype = dtype;
                back.shape = snap.shape;
                back.bytes = snap.bytes;
                back.order = order;
                snapshot_history_bytes_ += back.bytes.size();
                ++snap.history_generation;
            } else {
                while (snap.history.size() >= max_snapshots_per_view_) {
                    snapshot_history_bytes_ -= snap.history.front().bytes.size();
                    snap.history.pop_front();
                }
                snap.history.push_back(StampedSnapshot{*step, dtype, snap.shape, snap.bytes, order});
                snapshot_history_bytes_ += snap.bytes.size();
                ++snap.history_generation;
            }
            while (snapshot_history_bytes_ > max_snapshot_history_bytes_) {
                Snapshot* oldest_view = nullptr;
                for (auto& [vname, vsnap] : snapshots_) {
                    if (vsnap.history.empty()) continue;
                    if (!oldest_view || vsnap.history.front().order < oldest_view->history.front().order)
                        oldest_view = &vsnap;
                }
                if (!oldest_view) break;
                snapshot_history_bytes_ -= oldest_view->history.front().bytes.size();
                oldest_view->history.pop_front();
                ++oldest_view->history_generation;
            }
        }
    } else if (const auto* s = std::get_if<wire::Series>(&msg)) {
        const auto it = sub_views_.find(s->sub);
        const std::string name = it != sub_views_.end() ? it->second : s->view;
        if (caliper_live::is_probe_history_series(name, probe_offer_rows_)) return;
        if (name.empty() || !s->values.data || s->values.size % sizeof(float) != 0) return;
        const std::size_t m = s->values.size / sizeof(float);
        std::vector<float> vals(m);
        if (m) std::memcpy(vals.data(), s->values.data, s->values.size);
        Series& ser = series_[name];
        std::uint64_t start = s->start;
        std::size_t skip = 0;
        if (ser.values.empty()) ser.first = start;
        std::uint64_t end = ser.first + ser.values.size();
        if (start > end && start - end > max_values_) {   // a gap past what is kept: begin again
            ser.values.clear();
            ser.first = start;
            end = start;
        }
        if (start < ser.first) {
            skip = static_cast<std::size_t>(std::min<std::uint64_t>(m, ser.first - start));
            start = ser.first;
        }
        if (start > end) ser.values.resize(ser.values.size() + (start - end), std::numeric_limits<float>::quiet_NaN());
        for (std::size_t i = skip; i < m; ++i) {
            const std::uint64_t idx = s->start + i;
            if (idx < ser.first + ser.values.size())
                ser.values[static_cast<std::size_t>(idx - ser.first)] = vals[i];
            else
                ser.values.push_back(vals[i]);
        }
        ser.total = std::max<std::uint64_t>(ser.total, std::max<std::uint64_t>(s->total, ser.first + ser.values.size()));
        if (ser.values.size() > max_values_) {
            const std::size_t drop = ser.values.size() - max_values_;
            ser.values.erase(ser.values.begin(), ser.values.begin() + static_cast<std::ptrdiff_t>(drop));
            ser.first += drop;
        }
    } else if (const auto* c = std::get_if<wire::Controls>(&msg)) {
        json prev_points;
        if (controls_.is_object() && controls_.contains("interventions") &&
            controls_["interventions"].is_object() && controls_["interventions"].contains("points") &&
            controls_["interventions"]["points"].is_array()) {
            prev_points = controls_["interventions"]["points"];
        }
        controls_ = json{{"run", from_net(c->run)}, {"params", from_net(c->params)}, {"actions", from_net(c->actions)}};
        if (!c->interventions.is_null()) {
            json iv = from_net(c->interventions);
            if (iv.is_object() && !iv.contains("points"))
                iv["points"] = prev_points.is_array() ? std::move(prev_points) : json::array();
            controls_["interventions"] = std::move(iv);
        }
    } else if (const auto* cr = std::get_if<wire::ControlReply>(&msg)) {
        Reply rep;
        rep.request_id = cr->request_id;
        rep.op = cr->op;
        rep.status = cr->status;
        rep.name = cr->name.value_or("");
        rep.message = cr->message.value_or("");
        rep.result = from_net(cr->result);
        if (cr->error.is_object()) {
            if (const Json* code = cr->error.find("code"); code && code->is_string()) rep.error_code = code->as_string();
            if (const Json* m = cr->error.find("message"); m && m->is_string()) rep.error_message = m->as_string();
        }
        if (rep.op == CALIPER_NET_OP_INTERPRET) {
            auto it = interpretation_replies_.find(rep.request_id);
            if (it != interpretation_replies_.end() && it->second.second.status == CALIPER_NET_STATUS_QUEUED) {
                it->second.second = rep;
                ++interpretation_revision_;
            }
        } else replies_.push_back(std::move(rep));
    } else if (const auto* p = std::get_if<wire::Ping>(&msg)) {
        std::vector<std::uint8_t> out;
        if (wire::encode(wire::Pong{p->nonce}, &out)) send_bytes(out);
    } else if (const auto* e = std::get_if<wire::Error>(&msg)) {
        if (e->sub) {   // a refused subscription: the next VIEWS tries again
            const auto it = sub_views_.find(*e->sub);
            if (it != sub_views_.end()) {
                subscribed_.erase(it->second);
                sub_views_.erase(it);
            }
        }
        if (e->request_id && e->in_reply_to && *e->in_reply_to == CALIPER_NET_MSG_CONTROL &&
            !e->sub && !e->view && !e->session) {
            Reply rep;
            rep.request_id = *e->request_id;
            rep.status = "error";
            rep.error_code = e->code;
            rep.error_message = e->message;
            auto it = interpretation_replies_.find(rep.request_id);
            if (it != interpretation_replies_.end()) {
                if (it->second.second.status == CALIPER_NET_STATUS_QUEUED) {
                    rep.op = CALIPER_NET_OP_INTERPRET;
                    it->second.second = rep;
                    ++interpretation_revision_;
                }
            } else replies_.push_back(std::move(rep));
        }
    } else if (std::get_if<wire::Bye>(&msg)) {
        close_reason_ = "The run's stream said goodbye.";
        close();
    }
}

std::uint32_t RunConnection::send_control(const std::string& op, const std::string& name, const json& value,
                                          std::uint32_t count, std::string* error,
                                          const std::vector<std::int64_t>& section_shape,
                                          std::shared_ptr<const std::vector<std::uint8_t>> section_bytes) {
    if (!client_ || state_ != State::open) {
        if (error) *error = "The runner's connection to the run is not open.";
        return 0;
    }
    if (op == CALIPER_NET_OP_SET && !text_params_) {
        bool text_parameter = false;
        if (controls_.contains("params"))
            for (const auto& param : controls_["params"])
                if (param.value("name", "") == name && param.value("type", "") == CALIPER_NET_PARAM_TEXT)
                    text_parameter = true;
        if (text_parameter || (value.is_string() &&
            (value.get_ref<const std::string&>().empty() || value.get_ref<const std::string&>().size() > CALIPER_NET_NAME_MAX))) {
            if (error) *error = "The producer did not announce text_params.";
            return 0;
        }
    }
    wire::Control c;
    c.request_id = next_request_++;
    c.op = op;
    if (!name.empty()) c.name = name;
    if (op == CALIPER_NET_OP_SET) {
        try {
            c.value = to_net(value);
        } catch (const json::exception&) {
            if (error) *error = "The parameter value must contain valid UTF-8.";
            return 0;
        }
    }
    if (op == CALIPER_NET_OP_STEP) c.count = std::max<std::uint32_t>(1, count);
    if (op == CALIPER_NET_OP_INTERVENE) c.intervene = to_net(value);
    if (op == CALIPER_NET_OP_INTERPRET) {
        try {
            c.interpretation = to_net(value);
        } catch (const json::exception&) {
            if (error) *error = "The interpretation request must contain valid UTF-8.";
            return 0;
        }
        if (section_bytes && !section_bytes->empty()) {
            wire::Section sec;
            sec.name = "input";
            sec.dtype = CALIPER_NET_DTYPE_F32;
            sec.shape = section_shape;
            sec.encoding = CALIPER_NET_ENCODING_RAW;
            sec.data = section_bytes->data();
            sec.size = section_bytes->size();
            c.eval_section = std::move(sec);
            c.eval_section_owner = std::move(section_bytes);
        }
    }
    std::vector<std::uint8_t> out;
    std::string err;
    if (!wire::encode(c, &out, &err)) {
        if (error) *error = "The request breaks a limit of the protocol: " + err;
        return 0;
    }
    if (!client_->send(out.data(), out.size(), true)) {
        if (error) *error = "The transport refused the request; check the connection and retry.";
        return 0;
    }
    return c.request_id;
}

json RunConnection::interpret(const std::string& method, const json& params, std::uint32_t request,
                              const std::vector<std::int64_t>& section_shape,
                              std::shared_ptr<const std::vector<std::uint8_t>> section_bytes) {
    auto error = [](const std::string& code, const std::string& message) {
        return json{{"error", {{"code",code},{"message",message}}}};
    };
    if (request && (!params.is_object() || !params.empty()))
        return error(caliper_codes::kCommandInvalidArgs, "A reply query accepts only request_id.");
    if (state_ != State::open) return error(caliper_codes::kRunNotAttached, "The run connection is closed.");
    if (!interpretation_) return error(caliper_codes::kInterpretUnsupported, "The producer did not announce interpretation.");
    const bool read = method.rfind("feature.",0) == 0 || method == "trace.read" ||
        method == "trace.status" || method == "run.eval";
    if (!read && !control_allowed_) return error(caliper_codes::kRunControlNotAllowed, "The connection cannot change the run.");
    if (!request) {
        if (interpretation_replies_.size() >= 64) {
            auto it = std::find_if(interpretation_replies_.begin(), interpretation_replies_.end(), [](const auto& x) {
                return x.second.second.status != "queued";
            });
            if (it == interpretation_replies_.end())
                return error(caliper_codes::kInterpretBusy, "Too many requests await completion.");
            interpretation_replies_.erase(it);
        }
        std::string reason;
        request = send_control(CALIPER_NET_OP_INTERPRET, "", {{"version",1},{"method",method},{"params",params}}, 0,
                               &reason, section_shape, std::move(section_bytes));
        if (!request) return error(caliper_codes::kInterpretRefused, reason);
        Reply pending;
        pending.request_id = request; pending.status = "queued";
        interpretation_replies_[request] = {method,pending};
    }
    auto it = interpretation_replies_.find(request);
    if (it == interpretation_replies_.end() || it->second.first != method)
        return error(caliper_codes::kInterpretUnknownRequest, "No matching request is retained.");
    const auto& reply = it->second.second;
    if (reply.status == "error") return error(reply.error_code, reply.error_message);
    return {{"request_id",request},{"pending",reply.status == "queued"},{"result",reply.result}};
}

std::vector<RunConnection::Reply> RunConnection::take_replies() {
    std::vector<Reply> out;
    out.swap(replies_);
    return out;
}

}  // namespace caliper_runner
