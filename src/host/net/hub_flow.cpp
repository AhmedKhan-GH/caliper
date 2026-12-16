// hub_flow.cpp: per-viewer flow control, CONTROLS/SELECTION coalescing and
// ordering holds, RESOURCE send queues, rate limiting, and snapshot/series/
// scene draining for the wire protocol v3 hub.
#include "net/hub_internal.h"

#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#include "net/ws.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace caliper_net {

using namespace hub_detail;

// ---- server-pushed meta & state to viewers -----------------------------------------
// State and control messages go in order before data; when a slow viewer's
// send queue lacks room they coalesce in place and wait for Event::Writable
// instead of disconnecting the viewer with 1008.
bool Hub::Impl::has_pending_meta(const Peer& p) {
    return p.pending_sessions || p.pending_views || !p.evaluation_replies.empty() ||
           p.pending_controls || p.pending_program_state ||
           !p.pending_selections.empty() || !p.pending_draw_halves.empty();
}

void Hub::Impl::offer_sessions(Peer& p, const SharedBytes& frame) {
    if (p.closing || !frame) return;
    if (!p.pending_sessions && server.queued_bytes(p.conn) < kMetaQueueLimit &&
        can_queue(p.conn, frame->size()) && server.send(p.conn, frame))
        return;
    p.pending_sessions = true;
    if (server.queued_bytes(p.conn) == 0 && can_queue(p.conn, frame->size())) p.dirty = true;
    ++c.backpressured;
}

void Hub::Impl::offer_views(Peer& p, const SharedBytes& frame, uint64_t revision) {
    if (p.closing || !frame) return;
    if (!p.pending_sessions && !p.pending_views && server.queued_bytes(p.conn) < kMetaQueueLimit &&
        can_queue(p.conn, frame->size()) && server.send(p.conn, frame)) {
        p.sent_views_revision = revision;
        return;
    }
    p.pending_views = true;
    if (server.queued_bytes(p.conn) == 0 && can_queue(p.conn, frame->size())) p.dirty = true;
    ++c.backpressured;
}

void Hub::Impl::offer_views(Peer& p, const Session* s) {
    std::vector<uint8_t> b;
    if (!wire::encode(views_msg(s, p.cap_selection, p.cap_scenes, p.cap_timelines, p.cap_audio), &b)) return;
    offer_views(p, std::make_shared<const Bytes>(std::move(b)), s ? s->views_revision : 0);
}

void Hub::Impl::offer_controls(Peer& p, const SharedBytes& frame, uint64_t points_rev) {
    if (!p.cap_controls || p.closing || !frame) return;
    if (!p.pending_sessions && !p.pending_views && !p.pending_controls &&
        server.queued_bytes(p.conn) < kMetaQueueLimit && can_queue(p.conn, frame->size()) &&
        server.send(p.conn, frame)) {
        p.sent_points_rev = points_rev;
        ++c.controls_out;
        return;
    }
    p.pending_controls = frame;
    p.pending_controls_rev = points_rev;
    if (server.queued_bytes(p.conn) == 0 && can_queue(p.conn, frame->size())) p.dirty = true;
    ++c.backpressured;
}

void Hub::Impl::offer_program_state(Peer& p, const SharedBytes& frame) {
    if (!p.cap_programs || p.closing || !frame) return;
    if (!p.pending_sessions && !p.pending_views && !p.pending_program_state &&
        server.queued_bytes(p.conn) < kMetaQueueLimit && can_queue(p.conn, frame->size()) &&
        server.send(p.conn, frame)) {
        ++c.program_states_out;
        return;
    }
    p.pending_program_state = frame;
    if (server.queued_bytes(p.conn) == 0 && can_queue(p.conn, frame->size())) p.dirty = true;
    ++c.backpressured;
}

void Hub::Impl::offer_selection(Peer& p, const std::string& space, const SharedBytes& frame) {
    if (!p.cap_selection || p.closing || !frame) return;
    if (!p.pending_sessions && !p.pending_views && !p.pending_selections.count(space) &&
        server.queued_bytes(p.conn) < kMetaQueueLimit && can_queue(p.conn, frame->size()) &&
        server.send(p.conn, frame)) {
        ++c.selections_out;
        return;
    }
    p.pending_selections[space] = frame;
    if (server.queued_bytes(p.conn) == 0 && can_queue(p.conn, frame->size())) p.dirty = true;
    ++c.backpressured;
}

void Hub::Impl::offer_draw_half(Peer& p, const std::string& id, const SharedBytes& frame) {
    if (!p.cap_resources || p.closing || !frame) return;
    if (!p.pending_sessions && !p.pending_views && p.pending_draw_halves.empty() &&
        server.queued_bytes(p.conn) < kMetaQueueLimit && can_queue(p.conn, frame->size()) &&
        server.send(p.conn, frame)) {
        ++c.program_relays_out;
        return;
    }
    if (!p.pending_draw_halves.count(id)) p.pending_draw_order.push_back(id);
    p.pending_draw_halves[id] = frame;
    if (server.queued_bytes(p.conn) == 0 && can_queue(p.conn, frame->size())) p.dirty = true;
    ++c.backpressured;
}

// In pump(), before data: drain coalesced meta and state frames in protocol
// order once the send queue has room.
void Hub::Impl::flush_meta(Peer& p) {
    if (p.closing || !server.is_open(p.conn)) return;
    if (server.queued_bytes(p.conn) >= kMetaQueueLimit) return;
    const bool required = !p.evaluation_replies.empty();
    if (p.pending_sessions) {
        std::vector<uint8_t> b;
        if (wire::encode(sessions_msg(), &b)) {
            if (!can_queue(p.conn, b.size()) || !server.send(p.conn, std::make_shared<const Bytes>(std::move(b)))) {
                if (required && server.queued_bytes(p.conn) == 0) overflow(p.conn);
                ++c.backpressured;
                return;
            }
        }
        p.pending_sessions = false;
    }
    if (p.pending_views) {
        if (server.queued_bytes(p.conn) >= kMetaQueueLimit) return;
        std::vector<uint8_t> b;
        const Session* s = session_of(p);
        if (wire::encode(views_msg(s, p.cap_selection, p.cap_scenes, p.cap_timelines, p.cap_audio), &b)) {
            if (!can_queue(p.conn, b.size()) || !server.send(p.conn, std::make_shared<const Bytes>(std::move(b)))) {
                if (required && server.queued_bytes(p.conn) == 0) overflow(p.conn);
                ++c.backpressured;
                return;
            }
            p.sent_views_revision = s ? s->views_revision : 0;
        } else if (required) {
            close(p.conn, CALIPER_NET_CLOSE_PROTOCOL_ERROR, "could not send evaluation offer");
            return;
        }
        p.pending_views = false;
    }
    if (!flush_evaluation_replies(p)) return;
    if (p.pending_controls) {
        if (server.queued_bytes(p.conn) >= kMetaQueueLimit) return;
        if (!can_queue(p.conn, p.pending_controls->size()) || !server.send(p.conn, p.pending_controls)) {
            ++c.backpressured;
            return;
        }
        p.sent_points_rev = p.pending_controls_rev;
        p.pending_controls_rev = 0;
        p.pending_controls.reset();
        ++c.controls_out;
    }
    if (p.pending_program_state) {
        if (server.queued_bytes(p.conn) >= kMetaQueueLimit) return;
        if (!can_queue(p.conn, p.pending_program_state->size()) || !server.send(p.conn, p.pending_program_state)) {
            ++c.backpressured;
            return;
        }
        p.pending_program_state.reset();
        ++c.program_states_out;
    }
    for (auto it = p.pending_selections.begin(); it != p.pending_selections.end();) {
        if (server.queued_bytes(p.conn) >= kMetaQueueLimit) return;
        if (!can_queue(p.conn, it->second->size()) || !server.send(p.conn, it->second)) {
            ++c.backpressured;
            return;
        }
        ++c.selections_out;
        it = p.pending_selections.erase(it);
    }
    while (!p.pending_draw_order.empty()) {
        const std::string id = p.pending_draw_order.front();
        auto it = p.pending_draw_halves.find(id);
        if (it == p.pending_draw_halves.end()) {
            p.pending_draw_order.erase(p.pending_draw_order.begin());
            continue;
        }
        if (server.queued_bytes(p.conn) >= kMetaQueueLimit) return;
        if (!can_queue(p.conn, it->second->size()) || !server.send(p.conn, it->second)) {
            ++c.backpressured;
            return;
        }
        p.pending_draw_halves.erase(it);
        p.pending_draw_order.erase(p.pending_draw_order.begin());
        ++c.program_relays_out;
    }
}

// VIEWS coalesces under load. Check that its latest list still contains the
// exact offer before forwarding a success that waited behind it.
bool Hub::Impl::flush_evaluation_replies(Peer& p) {
    Session* s = session_of(p);
    while (!p.evaluation_replies.empty()) {
        const EvaluationReply& pending = p.evaluation_replies.front();
        const ViewInfo* offer = nullptr;
        if (s && s->live && s->producer == pending.producer && !s->resubscribe) {
            auto it = s->view_index.find(pending.route.evaluation_view);
            if (it != s->view_index.end()) offer = &it->second;
        }
        if (!offer || offer->id != pending.view_id || offer->kind != CALIPER_NET_KIND_HEATMAP) {
            answer_route(pending.route, CALIPER_NET_ERR_UNKNOWN_VIEW, "the evaluation offer ended before delivery");
        } else {
            Bytes bytes;
            if (!wire::encode(pending.reply, &bytes)) {
                close(p.conn, CALIPER_NET_CLOSE_PROTOCOL_ERROR, "could not encode evaluation reply");
                return false;
            }
            if (!can_queue(p.conn, bytes.size())) {
                if (server.queued_bytes(p.conn) == 0) overflow(p.conn);
                ++c.backpressured;
                return false;
            }
            if (!send_bytes(p.conn, std::move(bytes))) return false;
            --p.controls_waiting;
            ++c.control_replies;
        }
        p.evaluation_replies.pop_front();
        if (s) --s->evaluation_replies_waiting;
        if (p.closing) return false;
    }
    return true;
}

// A hub delivers a run state after the data it received before it, or
// after 2 s, so that a paused view shows the step the run stopped at. A
// CONTROLS for a viewer waits until each of its subscriptions has sent, or
// replaced with a newer one, the snapshot that was pending when the
// CONTROLS came, and has sent its series up to where they then ended. It
// never waits for the viewer to drain: while data streams, an echo waits
// for at most one message per subscription. kOrderWaitUs after the first
// CONTROLS held for a viewer it goes anyway, with any newer one in its place.
void Hub::Impl::deliver_controls(Peer& p, const SharedBytes& frame, uint64_t points_rev) {
    if (!p.cap_controls || !frame) return;
    if (Session* s = session_of(p))
        for (const auto& kv : p.subs) {
            const VSub& v = kv.second;
            if (v.series) {
                auto h = s->series.find(v.view);
                if (h != s->series.end() && std::max(v.next, h->second.first) < h->second.end()) {
                    uint64_t& need = p.held_series[kv.first];
                    need = std::max(need, h->second.end());
                }
            } else if (v.pending) {
                p.held_snaps[kv.first] = v.pending_n;
            }
        }
    if (!p.held_controls && p.held_snaps.empty() && p.held_series.empty()) {
        offer_controls(p, frame, points_rev);
        return;
    }
    if (!p.held_controls) {
        p.held_since_us = now_us();
        ++c.controls_held;
    }
    p.held_controls = frame;
    p.held_controls_rev = points_rev;
    p.dirty = true;
}

// In pump(): sends a held CONTROLS once what it waits for has gone out or
// been replaced, or its time is up.
void Hub::Impl::release_controls(Peer& p, uint64_t now) {
    if (!p.held_controls) return;
    Session* s = session_of(p);
    for (auto it = p.held_snaps.begin(); it != p.held_snaps.end();) {
        auto v = p.subs.find(it->first);
        const bool waits = v != p.subs.end() && v->second.pending && v->second.pending_n == it->second;
        it = waits ? std::next(it) : p.held_snaps.erase(it);
    }
    for (auto it = p.held_series.begin(); it != p.held_series.end();) {
        auto v = p.subs.find(it->first);
        bool waits = false;
        if (s && v != p.subs.end() && v->second.series) {
            auto h = s->series.find(v->second.view);
            if (h != s->series.end())
                waits = std::max(v->second.next, h->second.first) < std::min(it->second, h->second.end());
        }
        it = waits ? std::next(it) : p.held_series.erase(it);
    }
    const bool waits = !p.held_snaps.empty() || !p.held_series.empty();
    if (waits && now < p.held_since_us + kOrderWaitUs) return;
    if (waits) ++c.controls_hold_expired;
    SharedBytes frame = std::move(p.held_controls);
    const uint64_t rev = p.held_controls_rev;
    drop_held_controls(p);
    offer_controls(p, frame, rev);
}

void Hub::Impl::drop_held_controls(Peer& p) {
    p.held_controls.reset();
    p.held_controls_rev = 0;
    p.held_snaps.clear();
    p.held_series.clear();
    p.held_since_us = 0;
}

// The session's latest CONTROLS as one viewer may see it, limited to its capabilities.
SharedBytes Hub::Impl::controls_for(const Peer& p, const Session& s, const SharedBytes& compact) {
    SharedBytes frame;
    if (!p.cap_interventions && s.controls_plain) {
        frame = s.controls_plain;
    } else if (p.cap_interventions && compact &&
               s.has_controls_points && p.sent_points_rev == s.controls_points_rev) {
        frame = compact;
    } else {
        frame = s.controls;
    }
    if ((p.cap_text_params && p.cap_finished_runs) || !frame) return frame;
    wire::Message message;
    if (wire::decode(frame->data(), frame->size(), &message).status != wire::DecodeResult::Status::Ok) return {};
    auto* controls = std::get_if<wire::Controls>(&message);
    if (!controls) return {};
    const Json* state = controls->run.find("state");
    if (!p.cap_finished_runs && state && state->is_string() && state->as_string() == CALIPER_NET_RUN_FINISHED)
        controls->run.set("state", CALIPER_NET_RUN_PAUSED);
    if (!p.cap_text_params) {
        Json params = Json::array();
        for (const auto& param : controls->params.items())
            if (param.find("type")->as_string() != CALIPER_NET_PARAM_TEXT) params.push(param);
        controls->params = std::move(params);
    }
    Bytes bytes;
    if (!wire::encode(message, &bytes)) return {};
    return std::make_shared<const Bytes>(std::move(bytes));
}

// Right after the VIEWS of an attachment: the session's latest CONTROLS and
// every item space's selection that is not empty. A new attachment has no
// data pending, so its CONTROLS goes at once, before any SUBSCRIBE.
void Hub::Impl::send_state(Peer& p, const Session& s) {
    const uint64_t rev = p.cap_interventions ? s.controls_points_rev : 0;
    if (p.cap_controls && s.controls) deliver_controls(p, controls_for(p, s), rev);
    if (p.cap_programs && s.program_state) offer_program_state(p, s.program_state);
    if (p.cap_selection)
        for (const auto& kv : s.selections)
            if (!kv.second.empty) offer_selection(p, kv.first, kv.second.frame);
    if (p.cap_resources) {   // 3.2 draft: the draw halves first, then their resources as data
        for (const auto& kv : s.draw_halves) offer_draw_half(p, kv.first, kv.second.frame);
        for (const auto& kv : s.kept_resources) offer_resource(p, kv.first, kv.second);
    }
}

// ---- 3.2 draft: resources (capability "resources") ----------------------------------------
// One RESOURCE for a viewer: it replaces a waiting version of the same resource and keeps that
// version's place; a new resource past kResourcesMax waiting ones is dropped.
void Hub::Impl::offer_resource(Peer& p, const std::string& key, const ResourceVersion& buf) {
    auto it = p.pending_resources.find(key);
    if (it != p.pending_resources.end()) {
        ++c.resources_superseded;
        it->second.second = buf;
    } else if (p.pending_resources.size() >= kResourcesMax) {
        ++c.resources_dropped;
        return;
    } else {
        p.pending_resources[key] = {++p.resource_order, buf};
    }
    p.dirty = true;
}

void Hub::Impl::stop_sending_resource(Peer& p) {
    p.sending_resource.reset();
    p.sending_key.clear();
    p.sending_next = 0;
    p.sent_part = false;
}

// ---- delivery --------------------------------------------------------------------------
// A held CONTROLS goes right behind the data it waited for, in the same
// send queue; until then the viewer is due again when its wait runs out.
void Hub::Impl::pump(Peer& p, uint64_t now) {
    p.due_us = 0;
    if (p.closing) return;
    release_controls(p, now);
    pump_data(p, now);
    if (!p.held_controls) return;
    release_controls(p, now);
    if (!p.held_controls) return;
    const uint64_t until = p.held_since_us + kOrderWaitUs;
    if (!p.due_us || until < p.due_us) p.due_us = until;
}

// Hands the next data message of one viewer to its socket, if the last one
// has drained: series before snapshots, the subscription that waited
// longest first, each at most at its max_rate.
void Hub::Impl::pump_data(Peer& p, uint64_t now) {
    if (has_pending_meta(p)) {
        flush_meta(p);   // control, views, sessions, and draw halves before data/resources
        if (p.closing || has_pending_meta(p)) return;
    }
    if (p.in_flight) return;
    Session* s = session_of(p);
    if (!s) return;
    if (!p.sending_scene.empty()) {
        auto it = p.subs.find(p.sending_scene_sub);
        if (it != p.subs.end() && it->second.ticket == p.sending_scene_ticket) {
            if (send_scene_part(p, it->second)) {
                it->second.last_us = now;
                it->second.sent_any = true;
                p.in_flight = true;
            }
            return;
        }
        p.sending_scene.clear();
    }
    VSub* best = nullptr;
    bool best_series = false;
    uint64_t due_min = 0;
    VSub* scene_v = nullptr;           // 3.2 draft: the scene message to send next, if any
    bool scene_head = false;           // from the in-order queue (else a pending batch)
    SceneKey scene_key;
    for (auto& kv : p.subs) {
        VSub& v = kv.second;
        if (v.scene) {
            // In-order messages and pending entity transforms go now; a pending batch at most
            // at `rate` per entity part, a camera and a class table at once.
            if (!v.scene_first.empty() || !v.transforms_pending.empty()) {
                if (!scene_v || !scene_head || v.last_us < scene_v->last_us) {
                    scene_v = &v;
                    scene_head = true;
                }
            } else if (!scene_head) {
                const uint64_t iv = (uint64_t)(1e6 / v.rate);
                for (const auto& q : v.scene_pending) {
                    auto lt = v.scene_last_us.find(q.first);
                    const bool unlimited = q.first.second < 0 || q.first.second == kCameraOrder;
                    const uint64_t due = lt == v.scene_last_us.end() || unlimited ? 0 : lt->second + iv;
                    if (due <= now) {
                        if (!scene_v || v.last_us < scene_v->last_us) {
                            scene_v = &v;
                            scene_key = q.first;
                        }
                        break;
                    }
                    if (!due_min || due < due_min) due_min = due;
                }
            }
            continue;
        }
        bool has = false;
        if (v.series) {
            auto h = s->series.find(v.view);
            has = h != s->series.end() && (std::max(v.next, h->second.first) < h->second.end());
        } else {
            has = (bool)v.pending;
        }
        if (!has) continue;
        if (!v.refill_us) v.tokens = kBurst;
        else v.tokens = std::min(kBurst, v.tokens + (double)(now - v.refill_us) * v.rate / 1e6);
        v.refill_us = now;
        if (v.tokens < 1.0) {
            const uint64_t due = now + (uint64_t)std::ceil((1.0 - v.tokens) * 1e6 / v.rate);
            if (!due_min || due < due_min) due_min = due;
            continue;
        }
        if (!best || (v.series && !best_series) ||
            (v.series == best_series && v.last_us < best->last_us)) {
            best = &v;
            best_series = v.series;
        }
    }
    p.due_us = due_min;
    if (scene_v && !(best && best->series)) {   // 3.2 draft: scenes after series, before snapshots
        bool ok;
        if (scene_head && !scene_v->scene_first.empty()) {
            auto item = scene_v->scene_first.front();
            scene_v->scene_first.pop_front();
            ok = send_scene(p, *scene_v, item.first, item.second);
        } else if (scene_head) {   // the pending entity transforms, merged
            auto set = std::make_shared<SceneMsg>();
            set->type = CALIPER_NET_MSG_SCENE_TRANSFORMS;
            set->rows = std::make_shared<const TransformRows>(std::move(scene_v->transforms_pending));
            scene_v->transforms_pending.clear();
            ok = send_scene(p, *scene_v, set, false);
        } else {
            auto q = scene_v->scene_pending.find(scene_key);
            ScenePtr msg = q->second;
            scene_v->scene_pending.erase(q);
            scene_v->scene_last_us[scene_key] = now;
            ok = send_scene(p, *scene_v, msg, false);
        }
        if (!ok) return;
        scene_v->last_us = now;
        scene_v->sent_any = true;
        p.in_flight = true;
        return;
    }
    // 3.2 draft: resources after series and scenes, before snapshots; the one that waited longest.
    // The parts of a version in parts go in order, one at a time; between two of them at most one
    // waiting version in one frame goes, and another version in parts waits for the end of this one.
    if ((p.sending_resource || !p.pending_resources.empty()) && !(best && best->series)) {
        auto oldest = p.pending_resources.end(), single = p.pending_resources.end();
        for (auto it = p.pending_resources.begin(); it != p.pending_resources.end(); ++it) {
            if (oldest == p.pending_resources.end() || it->second.first < oldest->second.first) oldest = it;
            if (it->second.second->size() == 1 &&
                (single == p.pending_resources.end() || it->second.first < single->second.first))
                single = it;
        }
        const bool from_sending = p.sending_resource && (!p.sent_part || single == p.pending_resources.end());
        auto next = p.sending_resource ? single : oldest;
        if (!from_sending && next == p.pending_resources.end()) return;
        const SharedBytes& buf = from_sending ? (*p.sending_resource)[p.sending_next] : (*next->second.second)[0];
        if (!can_queue(p.conn, buf->size()) || !server.send(p.conn, buf)) {
            ++c.backpressured;
            return;
        }
        if (from_sending) {
            ++p.sending_next;
            p.sent_part = true;
            if (p.sending_next == p.sending_resource->size()) stop_sending_resource(p);
        } else {
            ResourceVersion v = std::move(next->second.second);
            const std::string key = next->first;
            p.pending_resources.erase(next);
            p.sent_part = false;
            if (v->size() > 1) {
                p.sending_resource = std::move(v);
                p.sending_key = key;
                p.sending_next = 1;
                p.sent_part = true;
            }
        }
        ++c.resources_out;
        p.in_flight = true;
        return;
    }
    if (!best) return;
    bool ok;
    if (best->series) ok = send_series(p, *s, *best);
    else ok = send_snapshot(p, *best);
    if (!ok) return;
    best->last_us = now;
    best->sent_any = true;
    best->tokens -= 1.0;
    p.in_flight = true;
}

bool Hub::Impl::send_series(Peer& p, Session& s, VSub& v) {
    History& h = s.series.at(v.view);
    uint64_t start = std::max(v.next, h.first);
    if (!v.sent_any && v.backfill != std::numeric_limits<uint64_t>::max())
        start = std::max(start, h.end() > v.backfill ? h.end() - v.backfill : 0);
    if (h.end() <= start) return false;
    constexpr size_t kSeriesMetaSlack = 1024;
    const bool send_stamps = p.cap_timelines && h.stamp_width > 0;
    const size_t elem_bytes = sizeof(float) + (send_stamps ? h.stamp_width * sizeof(int64_t) : 0);
    const size_t max_payload = opt.max_queued_bytes > kSeriesMetaSlack + kWsFrameOverhead
                                   ? opt.max_queued_bytes - kSeriesMetaSlack - kWsFrameOverhead
                                   : elem_bytes;
    uint64_t max_vals = std::min<uint64_t>(CALIPER_NET_SERIES_MAX_VALUES,
                                           std::max<size_t>(1, max_payload / elem_bytes));
    for (;;) {
        const uint64_t stop = std::min<uint64_t>(h.end(), start + max_vals);
        if (stop <= start) return false;
        const size_t count = (size_t)(stop - start);
        std::vector<float> vals(count);
        for (size_t i = 0; i < count; ++i) vals[i] = h.v[(size_t)(start - h.first) + i];
        std::vector<int64_t> stamps;
        wire::Series m;
        m.sub = v.sub;
        m.view = v.view;
        m.start = start;
        m.total = std::max(h.total, stop);
        m.stamp_ns = h.stamp_ns;
        m.values = wire::Section::make("values", CALIPER_NET_DTYPE_F32, {(int64_t)count}, vals.data(),
                                       count * sizeof(float));
        if (send_stamps) {
            stamps.resize(count * h.stamp_width);
            const size_t base = (size_t)(start - h.first) * h.stamp_width;
            for (size_t i = 0; i < stamps.size(); ++i) stamps[i] = h.stamps[base + i];
            m.stamps = wire::Section::make("stamps", CALIPER_NET_DTYPE_I64,
                                           {(int64_t)count, (int64_t)h.stamp_width}, stamps.data(),
                                           stamps.size() * sizeof(int64_t));
        }
        std::vector<uint8_t> b;
        if (!wire::encode(m, &b)) return false;
        if (b.size() + kWsFrameOverhead > opt.max_queued_bytes && stop - start > 1) {
            max_vals = std::max<uint64_t>(1, (stop - start) / 2);
            continue;
        }
        if (!can_queue(p.conn, b.size()) || !server.send(p.conn, std::make_shared<const Bytes>(std::move(b)))) {
            ++c.backpressured;
            return false;
        }
        v.next = stop;
        ++c.series_out;
        c.series_values_out += stop - start;
        return true;
    }
}

bool Hub::Impl::send_snapshot(Peer& p, VSub& v) {
    if (!v.pending) return false;
    const SnapPtr& snap = v.pending;
    Json meta = snap->meta;
    meta.set("sub", v.sub);
    if (!p.cap_timelines) meta.erase("static");
    std::vector<uint8_t> head;
    size_t tail_len = snap->tail_len();
    bool encoded = false;
    if (!p.cap_timelines && !snap->sections.empty()) {
        const auto& sections = snap->sections;
        if (sections.back().name == "stamp") {
            // Normal senders put the stamp last. Forward the shared data without copying it.
            const auto& last = sections[sections.size() - 2];
            tail_len = last.offset + last.size - snap->tail;
            std::vector<uint32_t> lens(snap->lens.begin(), snap->lens.end() - 1);
            Json descs = Json::array();
            const Json& original = *meta.find("sections");
            for (size_t i = 0; i < lens.size(); ++i) descs.push(original.at(i));
            meta.set("sections", std::move(descs));
            encoded = wire::encode_head(CALIPER_NET_MSG_SNAPSHOT, meta, lens, tail_len, &head, nullptr,
                                        CALIPER_NET_PROTOCOL_MINOR, snap->flags);
        } else {
            std::vector<wire::Section> plain;
            for (const auto& section : sections)
                if (section.name != "stamp") plain.push_back(section);
            meta.erase("sections");
            tail_len = 0;
            encoded = wire::encode_frame(CALIPER_NET_MSG_SNAPSHOT, meta, plain, &head, nullptr,
                                         CALIPER_NET_PROTOCOL_MINOR, snap->flags);
        }
    } else {
        encoded = wire::encode_head(CALIPER_NET_MSG_SNAPSHOT, meta, snap->lens, tail_len, &head, nullptr,
                                    CALIPER_NET_PROTOCOL_MINOR, snap->flags);
    }
    const size_t frame_bytes = head.size() + tail_len;
    if (p.cap_eval_full_occlude && is_owned_single_eval(v.view) &&
        (!encoded || (server.queued_bytes(p.conn) == 0 && !can_queue(p.conn, frame_bytes)))) {
        const Session* s = session_of(p);
        const bool paired = s && (s->paired_views.count(v.view) ||
            std::any_of(s->routes.begin(), s->routes.end(), [&](const auto& entry) {
                return entry.second.evaluation_view == v.view;
            }));
        if (paired) {
            wire::Error error;
            error.code = CALIPER_NET_ERR_LIMIT;
            error.message = "the hub could not send the evaluation snapshot";
            error.in_reply_to = CALIPER_NET_MSG_SNAPSHOT;
            error.sub = v.sub;
            error.view = v.view;
            send_required(p.conn, error);
            end_vsub(p, v.sub);
            return false;
        }
    }
    if (!encoded) {
        v.pending.reset();
        return false;
    }
    if (!can_queue(p.conn, frame_bytes) ||
        !server.send(p.conn, std::move(head), snap->frame, snap->tail, tail_len)) {
        ++c.backpressured;
        return false;
    }
    v.pending.reset();
    ++c.snapshots_out;
    return true;
}

}  // namespace caliper_net
