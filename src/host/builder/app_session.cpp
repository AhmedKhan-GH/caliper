// The builder session in the app (app_session.h).
#include "builder/app_session.h"
#include "stderr_line.h"
#include "../../caliper_codes.gen.h"
#include "env_gen.h"

#if defined(__APPLE__) && defined(CALIPER_HAVE_METAL)
#include "gfx/metal_backend.h"
#endif

#if CALIPER_WITH_BUILDER
#include "api/session_gateway.h"
#include "api/snapshot_encoder.h"
#include "builder/panel_renderer.h"

#include <caliper_builder/commands/command.h>
#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/commands/journal.h>
#include <caliper_builder/commands/queue.h>
#include <caliper_builder/session/program_host.h>
#include <caliper_builder/session/session.h>

#include "caliper/live_net.h"   // the ops and run states of wire protocol 3.1
#include "live/live_attach.h"     // RunLink, Controls

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <filesystem>
#include <limits>
#include <fstream>
#include <optional>
#include <set>
#include <thread>
#endif

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <system_error>
#include <utility>

namespace caliper_host {

namespace {

// `path` with the home folder written as "~", as the Activity pane shows paths.
std::string shown_path(const std::string& path) {
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (!home || !*home) return path;
    std::string h = home;
    while (h.size() > 1 && (h.back() == '/' || h.back() == '\\')) h.pop_back();
    if (path.compare(0, h.size(), h) != 0) return path;
    if (path.size() == h.size()) return "~";
    const char next = path[h.size()];
    if (next != '/' && next != '\\') return path;
    return "~" + path.substr(h.size());
}

}  // namespace

#if CALIPER_WITH_BUILDER

namespace cb = caliper_builder;
using nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {

std::string base64(const std::string& in) {
    static const char* k = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        const uint32_t v = (uint32_t)(uint8_t)in[i] << 16 | (uint32_t)(uint8_t)in[i + 1] << 8 | (uint8_t)in[i + 2];
        out += k[v >> 18 & 63];
        out += k[v >> 12 & 63];
        out += k[v >> 6 & 63];
        out += k[v & 63];
    }
    if (i + 1 == in.size()) {
        const uint32_t v = (uint32_t)(uint8_t)in[i] << 16;
        out += k[v >> 18 & 63];
        out += k[v >> 12 & 63];
        out += "==";
    } else if (i + 2 == in.size()) {
        const uint32_t v = (uint32_t)(uint8_t)in[i] << 16 | (uint32_t)(uint8_t)in[i + 1] << 8;
        out += k[v >> 18 & 63];
        out += k[v >> 12 & 63];
        out += k[v >> 6 & 63];
        out += '=';
    }
    return out;
}

cb::CommandOutput failed(const std::string& code, const std::string& message, const std::string& where = {}) {
    return cb::CommandOutput::fail(cb::Error(code, message, where));
}

enum class WorkerTask { none, workspace_scan, other_command };

// The commands that may take long enough to hold a frame: they read files or
// run queries. history.redo of an import runs its loaders again, but the
// history commands must run on the frame thread (design/command-layer.md).
WorkerTask worker_task(const cb::CommandInvocation& inv) {
    const std::string& n = inv.name;
    if (n == "instrument.list" || n == "piece.list") return WorkerTask::workspace_scan;
    if (n == "instrument.save" || n == "instrument.copy" || n == "instrument.rename" || n == "instrument.remove")
        return WorkerTask::other_command;
    if (n == "data.import" || n == "data.query" || n == "loader.run" || n == "piece.remove")
        return WorkerTask::other_command;
    if (n == "loader.create" || n == "loader.update") {
        const auto it = inv.args.find("run");
        if (it != inv.args.end() && it->is_boolean() && it->get<bool>()) return WorkerTask::other_command;
    }
    return WorkerTask::none;
}

// The jobs tray's label of a command on the worker: its name and, when it
// names one, the loader.
std::string job_label(const cb::CommandInvocation& inv) {
    const auto it = inv.args.find("id");
    if (it != inv.args.end() && it->is_string()) return inv.name + " " + it->get<std::string>();
    return inv.name;
}

json parse_object(const std::string& text) {
    json j = json::parse(text, nullptr, false);
    return j.is_object() ? j : json();
}

}  // namespace

// What the API's gateway and its held commands reach the session through:
// null once the session closes, so a command held by the server after that
// answers command.shutdown instead of touching a closed session.
struct GatewayCore {
    std::mutex m;
    AppSession::Impl* im = nullptr;
    // page.snapshot's writer (snapshot_encoder.h): its thread starts with the first snapshot and is
    // joined when the session detaches.
    caliper_api::SnapshotEncoder encoder;
};

// ---- the app's run control ------------------------------------------------------------

namespace {

// A scalar of wire protocol 3.1 as the command table's JSON, and back.
json from_net(const caliper_net::Json& v) {
    using T = caliper_net::Json::Type;
    switch (v.type()) {
        case T::Bool: return v.as_bool();
        case T::Int: {
            int64_t i = 0;
            return v.get_i64(&i) ? json(i) : json(v.as_double());
        }
        case T::UInt: {
            uint64_t u = 0;
            return v.get_u64(&u) ? json(u) : json(v.as_double());
        }
        case T::Double: return v.as_double();
        case T::String: return v.as_string();
        default: return nullptr;
    }
}

caliper_net::Json to_net(const json& v) {
    if (v.is_boolean()) return caliper_net::Json(v.get<bool>());
    if (v.is_number_unsigned()) return caliper_net::Json(v.get<uint64_t>());
    if (v.is_number_integer()) return caliper_net::Json(v.get<int64_t>());
    if (v.is_number_float()) return caliper_net::Json(v.get<double>());
    if (v.is_string()) return caliper_net::Json(v.get<std::string>());
    return caliper_net::Json();
}

// RunControls' reasons are lower-case clauses; a command's message is a sentence.
std::string sentence(std::string why) {
    if (why.empty()) return why;
    why[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(why[0])));
    if (why.back() != '.') why += '.';
    return why;
}

// The CONTROL op of an intervention (caliper_live::kOpIntervene, which this
// file does not include because live_controls.h needs ImGui).
constexpr const char* kOpIntervene = "intervene";

// Any JSON value between the wire's Json and the command table's JSON.
json from_net_json(const caliper_net::Json& v) {
    if (v.is_null()) return json();
    json out = json::parse(v.dump(), nullptr, false);
    return out.is_discarded() ? json() : out;
}

caliper_net::Json to_net_json(const json& v) {
    const std::string text = v.dump();
    caliper_net::Json out;
    std::string err;
    if (!caliper_net::Json::parse(text.data(), text.size(), &out, &err)) return caliper_net::Json();
    return out;
}

// The CONTROLS key "interventions" of the attached script ({points, active})
// as the command table's JSON, or null when the script sent none.
json interventions_json(const caliper_live::Controls* c) {
    return c ? from_net_json(c->interventions) : json();
}

std::optional<std::int64_t> opt_int(const json& o, const char* key) {
    const auto it = o.find(key);
    if (it == o.end() || !it->is_number_integer()) return std::nullopt;
    return it->get<std::int64_t>();
}

void push_run(cb::EventSink& sink, json fields) {
    cb::Event e;
    e.kind = cb::EventKind::run;
    e.origin = "script";
    e.fields = std::move(fields);
    sink.push(std::move(e));
}

}  // namespace

cb::RunState AppRunControl::state() {
    cb::RunState st;
    if (!link_ || !link_->attached()) return st;
    st.attached = true;
    st.script = link_->script();
    const caliper_live::ControlAccess access = link_->access();
    const caliper_live::Controls* c = link_->controls();
    st.control = access.allowed && c != nullptr;
    if (!access.allowed)
        st.why_not = sentence(access.why.empty() ? "the connection takes no control" : access.why);
    else if (!c)
        st.why_not = "The script has sent no controls yet.";
    if (!c) return st;
    st.state = c->run_state;
    if (c->has_step) st.step = static_cast<std::int64_t>(c->step);
    if (c->run_state == CALIPER_NET_RUN_STEPPING) st.steps_left = static_cast<std::int64_t>(c->steps_left);
    for (const caliper_live::ControlParam& p : c->params) {
        cb::RunParam r;
        r.name = p.name;
        r.type = p.type;
        r.value = from_net(p.value);
        r.pending = from_net(p.pending);
        if (p.has_min) r.min = p.min;
        if (p.has_max) r.max = p.max;
        r.log = p.log;
        r.choices = p.choices;
        r.help = p.help;
        st.params.push_back(std::move(r));
    }
    for (const caliper_live::ControlAction& a : c->actions) {
        cb::RunAction r;
        r.name = a.name;
        r.help = a.help;
        r.running = a.running;
        r.queued = a.queued;
        st.actions.push_back(std::move(r));
    }
    return st;
}

json AppRunControl::progress_state() {
    json prog = cb::RunControl::progress_state();
    if (prog.is_object()) return prog;
    if (!runner_) return nullptr;
    const std::vector<cb::RunEntry> runs = runner_->list();
    const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    for (const cb::RunEntry& r : runs) {
        if (r.state != "starting") continue;
        auto [it, inserted] = starting_since_.emplace(r.id, now);
        (void)inserted;
        return json{{"state", "starting"},
                    {"stage", "starting"},
                    {"label", "Starting model process"},
                    {"done", nullptr},
                    {"total", nullptr},
                    {"started_at", it->second},
                    {"elapsed_s", std::max(0.0, now - it->second)},
                    {"error", nullptr},
                    {"panels", json::object()}};
    }
    starting_since_.clear();
    if (!link_ || !link_->attached()) {
        for (auto it = runs.rbegin(); it != runs.rend(); ++it) {
            if (it->state == "running" || it->state == "paused" || it->state == "finished") break;
            if (it->state == "failed") {
                const std::string err = it->error && !it->error->empty() ? *it->error : "The managed run failed.";
                return json{{"state", "error"},
                            {"stage", "error"},
                            {"label", "Run failed"},
                            {"done", nullptr},
                            {"total", nullptr},
                            {"started_at", nullptr},
                            {"elapsed_s", 0.0},
                            {"error", err},
                            {"panels", json::object()}};
            }
        }
    }
    return nullptr;
}

cb::Error AppRunControl::send(const std::string& op, const std::string& name, const json& value, std::int64_t count) {
    return send_net(op, name, to_net(value), count);
}

cb::Error AppRunControl::send_net(const std::string& op, const std::string& name, const caliper_net::Json& value,
                                  std::int64_t count) {
    if (!link_ || !link_->attached())
        return cb::Error(cb::kRunNotAttached, "No script is attached to Caliper.");
    const caliper_live::ControlAccess access = link_->access();
    if (!access.allowed)
        return cb::Error(cb::kRunControlNotAllowed,
                         sentence(access.why.empty() ? "the connection takes no control" : access.why));
    const auto n = static_cast<uint32_t>(
        std::min<std::int64_t>(std::max<std::int64_t>(count, 1), std::numeric_limits<uint32_t>::max()));
    const std::string why = link_->send(op, name, value, n);
    if (why.empty()) return {};
    const caliper_live::Controls* c = link_->controls();
    if (op != CALIPER_NET_OP_SET && c && c->run_state == CALIPER_NET_RUN_NONE)
        return cb::Error(cb::kRunNoStep, "The script " + link_->script() +
                                             " has not made its first step, and it takes this request only at a step.");
    return cb::Error(cb::kRunRefused, sentence(why));
}

cb::Error AppRunControl::set_param(const std::string& name, const json& value) {
    return send(CALIPER_NET_OP_SET, name, value, 0);
}

cb::Error AppRunControl::run_action(const std::string& name) { return send(CALIPER_NET_OP_RUN, name, json(), 0); }

cb::Error AppRunControl::pause(cb::RunPauseOp op, std::int64_t count) {
    switch (op) {
        case cb::RunPauseOp::pause: return send(CALIPER_NET_OP_PAUSE, "", json(), 0);
        case cb::RunPauseOp::resume: return send(CALIPER_NET_OP_RESUME, "", json(), 0);
        case cb::RunPauseOp::step: return send(CALIPER_NET_OP_STEP, "", json(), count);
    }
    return send(CALIPER_NET_OP_PAUSE, "", json(), 0);
}

std::vector<cb::InterventionPoint> intervention_points_of(const json& interventions) {
    std::vector<cb::InterventionPoint> out;
    if (!interventions.is_object() || !interventions.contains("points") || !interventions["points"].is_array())
        return out;
    for (const json& p : interventions["points"]) {
        if (!p.is_object()) continue;
        cb::InterventionPoint q;
        q.point = p.value("point", std::string());
        q.kind = p.value("kind", std::string("module"));
        q.module = p.value("module", q.point);
        q.head = opt_int(p, "head");
        if (p.contains("probe") && p["probe"].is_string()) q.probe = p["probe"].get<std::string>();
        q.layer = opt_int(p, "layer");
        if (p.contains("pattern")) {
            if (p["pattern"].is_null()) q.pattern.emplace(std::nullopt);
            else if (p["pattern"].is_string()) q.pattern.emplace(p["pattern"].get<std::string>());
        }
        q.type = p.is_object() && p.contains("type") && p["type"].is_string() ? p["type"].get<std::string>() : "";
        if (p.contains("shape") && p["shape"].is_array()) {
            std::vector<std::int64_t> shape;
            for (const json& d : p["shape"])
                if (d.is_number_integer()) shape.push_back(d.get<std::int64_t>());
            q.shape = std::move(shape);
        }
        if (!q.point.empty()) out.push_back(std::move(q));
    }
    return out;
}

std::vector<cb::Intervention> interventions_of(const json& interventions) {
    std::vector<cb::Intervention> pending, rest;
    if (!interventions.is_object() || !interventions.contains("active") || !interventions["active"].is_array())
        return pending;
    for (const json& a : interventions["active"]) {
        if (!a.is_object()) continue;
        cb::Intervention i;
        i.specification = a;
        i.point = a.value("point", std::string());
        i.op = cb::intervention_op(a);
        i.from_step = opt_int(a, "from_step");
        i.until_step = opt_int(a, "until_step");
        i.since_step = opt_int(a, "since_step");
        i.state = a.value("state", std::string("pending"));
        if (i.point.empty()) continue;
        (i.state == "pending" ? pending : rest).push_back(std::move(i));
    }
    pending.insert(pending.end(), std::make_move_iterator(rest.begin()), std::make_move_iterator(rest.end()));
    return pending;
}

cb::CommandOutput AppRunControl::interpret(const std::string& method, const json& params, std::uint32_t request) {
    if (!link_ || !link_->attached()) return cb::CommandOutput::fail(cb::Error(cb::kRunNotAttached, "No stream is attached."));
    const auto result = from_net_json(link_->interpret(method, to_net_json(params), request));
    if (result.contains("error")) {
        const auto& error = result["error"];
        return cb::CommandOutput::fail(
            cb::Error(error.value("code", caliper_codes::kInterpretRefused), error.value("message", "The request failed.")));
    }
    return cb::CommandOutput::ok(result);
}

cb::CommandOutput AppRunControl::interpret_with_binary(
    const std::string& method,
    const json& params,
    std::uint32_t request,
    const cb::EvalBinaryPayload& payload) {
    if (!payload.bytes || payload.bytes->empty())
        return interpret(method, params, request);
    if (!link_ || !link_->attached()) return cb::CommandOutput::fail(cb::Error(cb::kRunNotAttached, "No stream is attached."));
    const auto result = from_net_json(
        link_->interpret_with_section(method, to_net_json(params), request, payload.shape, payload.bytes));
    if (result.contains("error")) {
        const auto& error = result["error"];
        return cb::CommandOutput::fail(
            cb::Error(error.value("code", caliper_codes::kInterpretRefused), error.value("message", "The request failed.")));
    }
    return cb::CommandOutput::ok(result);
}

bool AppRunControl::interventions_supported() {
    return link_ && link_->attached() && interventions_json(link_->controls()).is_object();
}

std::vector<cb::InterventionPoint> AppRunControl::intervention_points() {
    if (!link_ || !link_->attached()) return {};
    return intervention_points_of(interventions_json(link_->controls()));
}

std::vector<cb::Intervention> AppRunControl::interventions() {
    if (!link_ || !link_->attached()) return {};
    return interventions_of(interventions_json(link_->controls()));
}

cb::Error AppRunControl::intervene_set(const cb::Intervention& i) {
    if (link_ && link_->attached() && !interventions_supported())
        return cb::Error(cb::kInterveneNotSupported, "The script " + link_->script() + " takes no interventions.");
    json set = cb::intervention_set_spec(i);
    return send_net(kOpIntervene, "", to_net_json(json{{"set", std::move(set)}}), 0);
}

cb::Error AppRunControl::intervene_clear(const std::string& point) {
    if (link_ && link_->attached() && !interventions_supported())
        return cb::Error(cb::kInterveneNotSupported, "The script " + link_->script() + " takes no interventions.");
    const json body = point.empty() ? json{{"clear_all", true}} : json{{"clear", point}};
    return send_net(kOpIntervene, "", to_net_json(body), 0);
}

void AppRunControl::feed_interventions(const json& interventions, const json& step, bool baseline,
                                       cb::EventSink& sink) {
    std::map<std::string, json> now;
    for (const cb::Intervention& i : interventions_of(interventions)) {
        if (i.state != "active") continue;
        json key = json::array({i.point, i.op});
        if ((i.op == "clamp" || i.op == "scale") && i.specification.contains("positions")) {
            auto positions = i.specification.at("positions").get<std::vector<std::int64_t>>();
            std::sort(positions.begin(), positions.end());
            key.push_back(i.specification.at("feature"));
            key.push_back(positions);
        }
        now[key.dump()] = {{"point", i.point}, {"op", i.op}, {"step", i.since_step ? json(*i.since_step) : step}};
    }
    if (!baseline) {
        for (const auto& [key, fields] : now) {
            const auto it = applied_.find(key);
            if (it == applied_.end() || it->second != fields) {
                auto event = fields;
                event["change"] = "intervene";
                push_run(sink, std::move(event));
            }
        }
    }
    // A baseline also reports effects that ended while the link was absent.
    for (const auto& [key, fields] : applied_)
        if (!now.count(key))
            push_run(sink, json{{"change", "intervene"}, {"point", fields.at("point")}, {"op", nullptr}, {"step", step}});
    applied_ = std::move(now);
}

void AppRunControl::feed(cb::EventSink& sink) {
    const bool attached = link_ && link_->attached();
    const std::string script = attached ? link_->script() : std::string();
    if (attached != attached_ || (attached && script != script_)) {
        push_run(sink, json{{"change", "attach"}, {"attached", attached}, {"script", attached ? script : script_}});
        if (attached_ && !attached) {   // what the script applied stays known for its return
            dropped_script_ = script_;
            dropped_ = std::move(applied_);
        }
        attached_ = attached;
        script_ = attached ? script : std::string();
        have_ = false;
        version_ = 0;
        run_state_ = CALIPER_NET_RUN_NONE;
        params_.clear();
        results_.clear();
        applied_.clear();
        if (attached) {
            if (script == dropped_script_) applied_ = std::move(dropped_);
            dropped_.clear();
            dropped_script_.clear();
        }
    }
    if (!attached) return;
    const caliper_live::Controls* c = link_->controls();
    if (!c) return;
    const bool baseline = !have_;
    if (baseline || c->version != version_) {
        const json step = c->has_step ? json(c->step) : json();
        if (c->run_state != run_state_)
            push_run(sink, json{{"change", "state"}, {"state", c->run_state}, {"step", step}});
        std::map<std::string, std::pair<json, json>> now;
        for (const caliper_live::ControlParam& p : c->params) {
            json value = from_net(p.value);
            json pending = from_net(p.pending);
            const auto it = params_.find(p.name);
            // A value the script applied: it changed, or the pending value it
            // held has gone. The baseline's values are registrations.
            if (!baseline && it != params_.end() &&
                (it->second.first != value || (!it->second.second.is_null() && pending.is_null())))
                push_run(sink, json{{"change", "param"}, {"name", p.name}, {"value", value}, {"step", step}});
            now[p.name] = {std::move(value), std::move(pending)};
        }
        params_ = std::move(now);
        feed_interventions(interventions_json(c), step, baseline, sink);
        run_state_ = c->run_state;
        version_ = c->version;
        have_ = true;
    }
    for (const caliper_live::ControlAction& a : c->actions) {
        const caliper_live::RunLink::ActionResult r = link_->action_result(a.name);
        std::uint64_t& seen = results_[a.name];
        if (r.at_ns == 0 || r.at_ns == seen) continue;
        if (!baseline)
            push_run(sink, json{{"change", "action"}, {"name", a.name}, {"status", r.error ? "error" : "ok"},
                                {"text", r.text}});
        seen = r.at_ns;
    }
}

struct AppSession::Impl {
    enum class State { idle, opening, opened, ready, failed, closed };
    enum class Capture { none, armed, ready, failed };
    struct Line {
        std::string name, origin, error, allowed_by;
        bool ok = true;
        bool own = false;   // from the "ui" origin and done: the person's own action
    };
    struct ActivityLog {
        std::string event, object, detail;
    };

    Impl() : pressure_monitor(std::make_unique<MemoryPressureMonitor>()) {
        pressure_sub_id = pressure_monitor->subscribe([this](MemoryPressureLevel level) {
            on_memory_pressure(level);
        });
    }

    ~Impl() {
        stop_pressure_monitor();
    }

    // SessionHost for the session, alive while the session holds it.
    struct HostBinding final : cb::SessionHost {
        Impl* im;
        explicit HostBinding(Impl* i) : im(i) {}
        cb::CommandOutput app_info() override { return im->app_info(); }
        cb::CommandOutput app_stop_instrument(const std::string& id) override {
            if (!im->hooks.stop_instrument || !im->hooks.stop_instrument(id))
                return failed(caliper_codes::kCommandNotAvailable, "This instrument has no active process.", "args.id");
            return cb::CommandOutput::ok({{"stopped", true}});
        }
        cb::CommandOutput app_instruments() override { return im->app_instruments(); }
        // The session always says who asked (app_launch(id, inv) below);
        // a launch with no origin is refused rather than taken as the person's.
        cb::CommandOutput app_launch(const std::string&) override {
            return failed(caliper_codes::kCommandNotAvailable, "app.launch needs the origin of whoever asked.");
        }
        cb::CommandOutput app_launch(const std::string& id, const cb::CommandInvocation& inv) override {
            return im->app_launch(id, {cb::command_origin_name(inv.origin), inv.client, inv.agent_turn, inv.group, inv.turn_open});
        }
        cb::CommandOutput render_panel(const cb::blueprint::Blueprint& blueprint, const cb::PanelData& data, int width,
                                       int height) override {
            return im->render_panel(blueprint, data, width, height);
        }
        cb::CommandOutput check_blueprint(const cb::blueprint::Blueprint& blueprint,
                                          const std::vector<cb::PanelData>& panels, int width, int height) override {
            return im->check_blueprint(blueprint, panels, width, height, cb::BlueprintCheckOptions{});
        }
        cb::CommandOutput check_blueprint(const cb::blueprint::Blueprint& blueprint,
                                          const std::vector<cb::PanelData>& panels, int width, int height,
                                          const cb::BlueprintCheckOptions& options) override {
            return im->check_blueprint(blueprint, panels, width, height, options);
        }
        cb::CommandOutput capture_frame() override { return im->capture_frame(); }
        cb::CommandOutput camera_command(const std::string& name, const json& args) override {
            return im->camera_command(name, args);
        }
    };

    std::unique_ptr<AppSession> previous;
    Options opt;
    Hooks hooks;
    std::thread::id frame_thread;
    uint64_t frames = 0;

    mutable std::mutex m;   // everything up to `in_flight`
    std::condition_variable cv;
    bool started = false;
    State state = State::idle;
    std::unique_ptr<cb::Session> opened;    // made on the worker, not adopted yet
    std::unique_ptr<cb::Session> session;   // adopted by the frame thread
    std::string error;
    bool restored = false;
    double open_ms = 0.0;
    bool failure_reported = false;
    int in_flight = 0;   // worker jobs that make or use the session
    std::atomic<WorkerTask> worker{WorkerTask::none};
    std::shared_ptr<HostBinding> binding;
    AppRunControl run_ctl;   // the session's run control from its adoption until close()
    std::mutex runner_m;     // coordinates set_model_runner() with critical-pressure stops
    std::atomic<cb::ModelRunner*> runner{nullptr};   // the session's model runner from its adoption until close()
    std::atomic<cb::ProgramHost*> program_host{nullptr};   // the hosts of GPU programs and draw halves, likewise
    std::atomic<cb::DrawStatusHost*> draw_host{nullptr};

    std::mutex lines_m;
    std::vector<Line> lines;   // from the journal, any thread
    std::vector<ActivityLog> activity_logs;   // from worker callbacks, flushed on the frame thread
    std::vector<AppSession::Applied> applied;   // under lines_m: what a mode or a rule let run, the newest 64
    std::atomic<uint64_t> journaled{0};        // every journaled command
    std::atomic<uint64_t> piece_files_revision{0};
    std::atomic<uint64_t> blueprints_opened{0};       // every instrument.open, and an agent's blueprint.new or blueprint.open, that succeeded
    std::atomic<uint64_t> agent_blueprints_opened{0};   // of those, the ones an agent sent
    std::atomic<uint64_t> documents_opened{0};   // every replacement of the open document, from any origin
    std::atomic<uint64_t> instruments_saved{0};  // saved file changes, including history

    // Caliper API's gateway (command_gateway()), and the pending approvals as
    // the last frame without a worker read them, for its approval lookups.
    std::shared_ptr<GatewayCore> gateway;
    std::mutex pending_m;
    std::vector<cb::PendingApproval> pending;

    // capture.frame: touched on the frame thread only.
    Capture cap = Capture::none;
    Clock::time_point armed_at;
    uint32_t cap_w = 0, cap_h = 0;
    std::vector<uint8_t> cap_px;
    std::string cap_why;

    std::mutex renderer_m;
    std::shared_ptr<PanelRenderSeam> renderer;
    AppSession::CameraSeam camera_seam;   // under renderer_m

    std::thread script;
    std::atomic<bool> script_on{false};

    std::mutex err_m;
    std::mutex pressure_mu;
    std::unique_ptr<MemoryPressureMonitor> pressure_monitor;
    uint64_t pressure_sub_id = 0;

    void stop_pressure_monitor() {
        std::unique_ptr<MemoryPressureMonitor> mon;
        {
            std::lock_guard<std::mutex> lock(pressure_mu);
            if (pressure_monitor && pressure_sub_id != 0) {
                pressure_monitor->unsubscribe(pressure_sub_id);
                pressure_sub_id = 0;
            }
            mon = std::move(pressure_monitor);
        }
        mon.reset();
    }

    void queue_activity_log(std::string event, std::string object, std::string detail) {
        std::lock_guard<std::mutex> lock(lines_m);
        activity_logs.push_back({std::move(event), std::move(object), std::move(detail)});
    }

    struct InFlightGuard {
        Impl* im;
        bool owns_worker = false;
        explicit InFlightGuard(Impl* im, bool owns_worker = false) : im(im), owns_worker(owns_worker) {}
        InFlightGuard(const InFlightGuard&) = delete;
        InFlightGuard& operator=(const InFlightGuard&) = delete;
        ~InFlightGuard() {
            std::lock_guard<std::mutex> lock(im->m);
            if (owns_worker) im->worker.store(WorkerTask::none, std::memory_order_release);
            --im->in_flight;
            im->cv.notify_all();
        }
    };

    void on_memory_pressure(MemoryPressureLevel level) {
        cb::Session* s = nullptr;
        {
            std::lock_guard<std::mutex> lock(m);
            if (state == State::closed) return;
            if (state == State::ready) s = session.get();
            ++in_flight;
        }
        InFlightGuard guard{this};

        if (level == MemoryPressureLevel::kNormal) {
            // The step history refills the series that the pressure cut.
            if (s) s->history().resume_after_pressure();
            return;
        }
        if (s) s->history().shrink_for_pressure();
#if defined(__APPLE__) && defined(CALIPER_HAVE_METAL)
        caliper_gfx::metal_shrink_caches();
#endif
        if (level == MemoryPressureLevel::kWarning) {
            say("system memory pressure warning: shrank step history and shader caches");
            queue_activity_log("memory pressure", "caches", "warning: shrank caches");
            return;
        }

        // kCritical: shrink caches (done above), refuse/stop active managed runs,
        // and emit a clear diagnostic.
        say("critical system memory pressure: shrank caches and refusing active managed runs");
        queue_activity_log("memory pressure", "system", "refused: critical system memory pressure");
        std::lock_guard<std::mutex> rl(runner_m);
        if (cb::ModelRunner* r = runner.load(std::memory_order_acquire)) {
            const std::vector<cb::RunEntry> runs = r->list();
            for (const cb::RunEntry& entry : runs) {
                if (!entry.managed || entry.stopping) continue;
                if (entry.state != "running" && entry.state != "starting" && entry.state != "paused" && entry.state != "finished") continue;
                cb::RunEntry stopped;
                const cb::Error err = r->stop(entry.id, 2.0, &stopped);
                if (err.ok()) {
                    say("critical system memory pressure: refused managed run " + entry.id + "; stopping it");
                    queue_activity_log("memory pressure", entry.id,
                                       "refused: stopped due to critical system memory pressure");
                } else {
                    say("critical system memory pressure: failed to stop managed run " + entry.id + ": " +
                        err.message);
                }
            }
        }
    }

    void say(const std::string& line) {
        std::lock_guard<std::mutex> lock(err_m);
        if (!hooks.err) {
            write_stderr_line("[session] " + line);
            return;
        }
        *hooks.err << "[session] " << line << std::endl;
    }

    void log(const std::string& event, const std::string& object, const std::string& detail) {
        if (hooks.log) hooks.log(event, object, detail);
    }

    std::string run(const std::string& label, std::function<void()> fn) {
        if (hooks.run_job) return hooks.run_job(label, std::move(fn));
        std::thread thread;
        try {
            thread = std::thread(std::move(fn));
        } catch (const std::system_error&) {
            return "The job could not start a worker thread.";
        }
        thread.detach();
        return {};
    }

    // ---- opening ---------------------------------------------------------

    void ensure_open() {
        {
            std::lock_guard<std::mutex> lock(m);
            if (!started || state != State::idle) return;
            state = State::opening;
            ++in_flight;
        }
        std::string refusal = run("workspace", [this] {
            InFlightGuard guard{this};
            const auto t0 = Clock::now();
            // Release the previous workspace lock before opening even the same folder again.
            if (previous) {
                previous->close();
                for (auto& item : previous->impl_->activity_logs)
                    queue_activity_log(std::move(item.event), std::move(item.object), std::move(item.detail));
                previous.reset();
            }
            cb::SessionOptions so;
            so.scope_instrument_evaluations = true;
            so.on_instruments_changed = [this] {
                instruments_saved.fetch_add(1, std::memory_order_acq_rel);
                piece_files_revision.fetch_add(1, std::memory_order_acq_rel);
            };
            so.on_instrument_warning = [this](const std::string& detail) {
                queue_activity_log("instrument warning", "workspace", detail);
            };
            so.journal.on_append = [this](const cb::JournalEvent& e) { note(e); };
            so.on_blueprint_revealed = [this](cb::CommandOrigin origin) {
                const bool agent = origin == cb::CommandOrigin::agent || origin == cb::CommandOrigin::mcp;
                if (agent) agent_blueprints_opened.fetch_add(1, std::memory_order_acq_rel);
                blueprints_opened.fetch_add(1, std::memory_order_acq_rel);
            };
            so.on_state_problem = [this](const cb::Error& e) { queue_activity_log("session", e.code, e.message); };
            so.permissions_file = opt.permissions_file;
            so.protected_files = opt.protected_files;
            cb::Session::Open o = cb::Session::open(opt.workspace, std::move(so));
            const bool recovered_document = o.session && o.session->displayed_open_blueprint().has_value();
            std::lock_guard<std::mutex> lock(m);
            open_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (o.session) {
                restored = recovered_document;
                opened = std::move(o.session);
                if (state == State::opening) state = State::opened;
            } else {
                error = o.error.message.empty() ? o.error.code : o.error.message;
                if (state == State::opening) state = State::failed;
            }
        });
        if (!refusal.empty()) {
            InFlightGuard guard{this};
            std::lock_guard<std::mutex> lock(m);
            if (state == State::opening) {
                error = std::move(refusal);
                state = State::failed;
            }
        }
    }

    // The frame thread takes the session the worker opened, or reports why
    // it could not.
    void adopt() {
        std::unique_ptr<cb::Session> s;
        std::string why;
        double ms = 0.0;
        {
            std::lock_guard<std::mutex> lock(m);
            if (state == State::opened) {
                s = std::move(opened);
                ms = open_ms;
            } else if (state == State::failed && !failure_reported) {
                failure_reported = true;
                why = error;
            }
        }
        if (!why.empty()) {
            say("workspace not opened: " + opt.workspace + ": " + why);
            log("workspace not opened", shown_path(opt.workspace), why);
            if (!opt.script.empty()) {
                write_results_failure("the workspace could not be opened: " + why);
                script_on.store(false);
            }
            return;
        }
        if (!s) return;
        s->registry().set_frame_thread(frame_thread);
        binding = std::make_shared<HostBinding>(this);
        s->set_host(binding);
        s->set_run_control(&run_ctl);
        run_ctl.set_model_runner(runner.load());
        s->set_model_runner(runner.load());
        if (!restored) s->set_program_host(program_host.load());
        s->set_draw_host(draw_host.load());
        cb::Session* raw = s.get();
        {
            std::lock_guard<std::mutex> lock(m);
            session = std::move(s);
            state = State::ready;
            cv.notify_all();
        }
        char took[32];
        std::snprintf(took, sizeof took, "%.0f ms", ms);
        say("workspace " + opt.workspace + " (" + opt.from + ") opened in " + took);
        log("workspace", shown_path(opt.workspace), opt.from);
        // Said once where it shows in every run, also one with no status bar.
        if (const std::string allow_all = allow_all_status(*raw); !allow_all.empty()) {
            say(allow_all + ", as saved in agent-permissions.json");
            log("allow all", allow_all, "");
        }
        if (!opt.script.empty()) script = std::thread([this, raw] { run_script(*raw); });
    }

    // ---- the frame loop ----------------------------------------------------

    // Said once for each reload of the permissions file, as at open: Allow
    // all while it is on, and the count of errors while the file has any.
    void say_permissions_reloaded(const cb::Session& s) {
        std::string detail = "reloaded";
        if (const std::string allow_all = allow_all_status(s); !allow_all.empty()) detail += ", " + allow_all;
        if (const std::size_t n = s.permission_errors().count; n > 0)
            detail += ", " + std::to_string(n) + (n == 1 ? " error" : " errors") + ", so it grants nothing";
        say("agent-permissions.json " + detail);
        log("permissions", "agent-permissions.json", detail);
    }

    void note(const cb::JournalEvent& e) {
        const bool agent = e.origin == cb::CommandOrigin::agent || e.origin == cb::CommandOrigin::mcp;
        bool staged_new = false;
        if (e.ok && e.name == "blueprint.new") {
            if (e.args.is_object()) {
                const auto it = e.args.find("staged");
                if (it != e.args.end() && it->is_boolean() && it->get<bool>()) {
                    staged_new = true;
                }
            }
            if (!staged_new) {
                if (cb::Session* s = ready_session()) {
                    staged_new = s->open_blueprint_staged();
                }
            }
        }
        if (e.ok && (e.name == "instrument.open" || (e.name == "blueprint.new" && !staged_new) || e.name == "blueprint.open"))
            documents_opened.fetch_add(1, std::memory_order_acq_rel);
        if (e.ok && (e.name == "instrument.open" ||
                     (agent && ((e.name == "blueprint.new" && !staged_new) || e.name == "blueprint.open")))) {
            if (agent) agent_blueprints_opened.fetch_add(1, std::memory_order_acq_rel);
            blueprints_opened.fetch_add(1, std::memory_order_acq_rel);
        }
        if (e.ok && (e.name == "piece.copy" || e.name == "piece.update" || e.name == "piece.save" || e.name == "piece.remove"))
            piece_files_revision.fetch_add(1, std::memory_order_acq_rel);
        journaled.fetch_add(1, std::memory_order_acq_rel);
        Line l;
        l.name = e.name;
        l.origin = cb::command_origin_name(e.origin);
        // A failure is news, also of the person's own command: it goes to log.
        l.own = e.origin == cb::CommandOrigin::ui && e.ok;
        l.ok = e.ok;
        l.error = e.error;
        l.allowed_by = e.allowed_by;
        std::lock_guard<std::mutex> lock(lines_m);
        lines.push_back(std::move(l));
        if (e.ok && !e.allowed_by.empty()) {
            applied.push_back({e.seq, e.name, cb::command_origin_name(e.origin), e.allowed_by});
            if (applied.size() > 64) applied.erase(applied.begin());
        }
    }

    void flush_lines() {
        std::vector<Line> ls;
        std::vector<ActivityLog> activity;
        {
            std::lock_guard<std::mutex> lock(lines_m);
            ls.swap(lines);
            activity.swap(activity_logs);
        }
        for (const Line& l : ls) {
            // The origin leads, so it stays in view when a long path widens
            // the OBJECT column; DETAIL holds the error code of a failure.
            // A command a mode or a rule let run without a card says what did.
            const std::string detail = !l.ok ? l.error : l.allowed_by.empty() ? std::string() : "allowed by " + l.allowed_by;
            if (l.own && hooks.log_own) hooks.log_own(l.origin + " command", l.name, detail);
            else log(l.origin + " command", l.name, detail);
            say("command " + l.name + " (" + l.origin + ")" + (detail.empty() ? std::string() : ": " + detail));
        }
        for (const ActivityLog& p : activity) {
            log(p.event, p.object, p.detail);
        }
    }

    WorkerTask queued_worker_task(cb::Session& s, const cb::QueuedItem& item) {
        if (item.kind == cb::QueuedItem::Kind::invoke) return worker_task(item.invocation);
        if (item.kind == cb::QueuedItem::Kind::deny) return WorkerTask::none;
        for (const cb::PendingApproval& p : s.registry().pending_approvals())
            if (p.approval == item.approval) return worker_task(p.invocation);
        return WorkerTask::none;
    }

    bool worker_busy() const { return worker.load(std::memory_order_acquire) != WorkerTask::none; }

    void start_worker(cb::CommandQueue& q, const std::string& label, WorkerTask task) {
        {
            std::lock_guard<std::mutex> lock(m);
            if (state != State::ready) return;
            ++in_flight;
            worker.store(task, std::memory_order_release);
        }
        std::string refusal = run(label, [this, &q] {
            InFlightGuard guard{this, true};
            q.drain(1);
        });
        if (!refusal.empty()) {
            InFlightGuard guard{this, true};
            q.reject_next(cb::Error(caliper_codes::kCommandFailed, std::move(refusal), label));
        }
    }

    void pump(cb::Session& s) {
        cb::CommandQueue& q = s.queue();
        q.drain(0);   // withdraws the approvals whose wait ran out
        if (cap == Capture::armed) {
            const double waited = std::chrono::duration<double>(Clock::now() - armed_at).count();
            if (waited < opt.capture_timeout_s) return;
            cap = Capture::failed;
            cap_why = "No frame was read back within the capture's time limit.";
        }
        const auto deadline =
            Clock::now() + std::chrono::microseconds((int64_t)(opt.budget_ms * 1000.0));
        std::size_t ran = 0;
        while (ran < opt.max_per_frame) {
            const std::optional<cb::QueuedItem> next = q.peek();
            if (!next) break;
            const WorkerTask task = queued_worker_task(s, *next);
            if (task != WorkerTask::none) {
                const auto label = next->kind == cb::QueuedItem::Kind::invoke
                                     ? job_label(next->invocation) : "approved command";
                start_worker(q, label, task);
                break;
            }
            if (next->kind == cb::QueuedItem::Kind::invoke && next->invocation.name == "capture.frame" &&
                cap == Capture::none && hooks.capture_unavailable.empty() && hooks.request_capture) {
                cap = Capture::armed;
                armed_at = Clock::now();
                hooks.request_capture();
                break;
            }
            q.drain(1);
            ++ran;
            if (Clock::now() >= deadline) break;
        }
    }

    std::set<std::string> requested_stops;

    void frame() {
        {
            std::lock_guard<std::mutex> lock(m);
            if (!started || state == State::closed) return;
        }
        ++frames;
        // A chosen workspace opens once the first frame has been drawn.
        if (frames == 2) {
            std::error_code ec;
            if (opt.chosen || !opt.script.empty() ||
                std::filesystem::is_regular_file(std::filesystem::path(opt.workspace) / "session/state.json", ec))
                ensure_open();
        }
        adopt();
        flush_lines();
        cb::Session* s = nullptr;
        {
            std::lock_guard<std::mutex> lock(m);
            if (state == State::ready) s = session.get();
        }
        // The run events of what the attached script changed; the ring is
        // safe while a worker holds the registry.
        if (s) run_ctl.feed(s->events());
        // A change of agent-permissions.json on disk shows in Settings, the
        // chat header, the banner and the status bar from this frame on.
        if (s && s->refresh_permissions()) say_permissions_reloaded(*s);
        if (!s || worker_busy()) return;
        s->reconcile_hosts();
        for (const auto& id : requested_stops) {
            cb::CommandInvocation invocation;
            invocation.name = "app.stop_instrument";
            invocation.args = {{"id", id}};
            invocation.origin = cb::CommandOrigin::ui;
            s->queue().submit(std::move(invocation));
        }
        requested_stops.clear();
        pump(*s);
        flush_lines();
        // The approvals Caliper API's lookups read, while the registry is free.
        std::shared_ptr<GatewayCore> current_gateway;
        {
            std::lock_guard<std::mutex> lock(m);
            current_gateway = gateway;
        }
        if (current_gateway && !worker_busy()) {
            std::vector<cb::PendingApproval> p = s->registry().pending_approvals();
            std::lock_guard<std::mutex> lock(pending_m);
            pending = std::move(p);
        }
    }

    // The adopted session, or null; any thread.
    cb::Session* ready_session() {
        std::lock_guard<std::mutex> lock(m);
        return state == State::ready ? session.get() : nullptr;
    }

    // Why the workspace could not be opened, once that is known; any thread.
    std::string open_failure() {
        std::lock_guard<std::mutex> lock(m);
        return state == State::failed ? (error.empty() ? std::string("unknown") : error) : std::string();
    }

    // ---- SessionHost --------------------------------------------------------

    cb::CommandOutput app_info() {
        if (!hooks.info_json) return failed(caliper_codes::kCommandNotAvailable, "app.info is not available here.");
        json j = parse_object(hooks.info_json());
        if (j.is_null()) return failed(caliper_codes::kCommandFailed, "The app's information could not be read.");
        return cb::CommandOutput::ok(std::move(j));
    }

    cb::CommandOutput app_instruments() {
        if (!hooks.instruments_json) return failed(caliper_codes::kCommandNotAvailable, "app.instruments is not available here.");
        json j = parse_object(hooks.instruments_json());
        if (j.is_null()) return failed(caliper_codes::kCommandFailed, "The app's instruments could not be listed.");
        return cb::CommandOutput::ok(std::move(j));
    }

    cb::CommandOutput app_launch(const std::string& id, const caliper_api::CommandSource& source) {
        if (!hooks.launch) return failed(caliper_codes::kCommandNotAvailable, "app.launch is not available here.");
        const LaunchOutcome o = hooks.launch(id, source);
        if (o.status == 200) {
            json j = parse_object(o.body);
            if (j.is_null()) return failed(caliper_codes::kAppLaunchFailed, "The launch gave no result.", "args.id");
            return cb::CommandOutput::ok(std::move(j));
        }
        return failed(o.code.empty() ? caliper_codes::kAppLaunchFailed : o.code, o.body, "args.id");
    }

    cb::CommandOutput render_panel(const cb::blueprint::Blueprint& blueprint, const cb::PanelData& data, int width, int height) {
        std::shared_ptr<PanelRenderSeam> r;
        {
            std::lock_guard<std::mutex> lock(renderer_m);
            r = renderer;
        }
        if (!r)
            return failed(caliper_codes::kCommandNotAvailable,
                          "panel.render needs the blueprint runtime, which this build of the app does not have yet.");
        return r->render_panel(blueprint, data, width, height);
    }

    cb::CommandOutput check_blueprint(const cb::blueprint::Blueprint& blueprint, const std::vector<cb::PanelData>& panels,
                                      int width, int height, const cb::BlueprintCheckOptions& options) {
        std::shared_ptr<PanelRenderSeam> r;
        {
            std::lock_guard<std::mutex> lock(renderer_m);
            r = renderer;
        }
        if (!r)
            return failed(caliper_codes::kCommandNotAvailable,
                          "blueprint.check needs the blueprint runtime, which this build of the app does not have yet.");
        return r->check_blueprint(blueprint, panels, width, height, options);
    }

    cb::CommandOutput camera_command(const std::string& name, const json& args) {
        AppSession::CameraSeam seam;
        {
            std::lock_guard<std::mutex> lock(renderer_m);
            seam = camera_seam;
        }
        if (!seam)
            return failed(caliper_codes::kCommandNotAvailable, name + " needs the blueprint page of the app, which is not open.");
        return seam(name, args);
    }

    cb::CommandOutput capture_frame() {
        const Capture c = cap;
        cap = Capture::none;
        if (c == Capture::ready) {
            std::string png;
            const std::vector<uint8_t> px = std::move(cap_px);
            cap_px.clear();
            if (!hooks.encode_png || !hooks.encode_png(px.data(), cap_w, cap_h, &png))
                return failed(caliper_codes::kCaptureUnavailable, "The frame could not be encoded as a PNG.");
            return cb::CommandOutput::ok({{"png_base64", base64(png)}, {"width", cap_w}, {"height", cap_h}});
        }
        if (c == Capture::failed) return failed(caliper_codes::kCaptureUnavailable, cap_why);
        if (!hooks.capture_unavailable.empty()) return failed(caliper_codes::kCaptureUnavailable, hooks.capture_unavailable);
        return failed(caliper_codes::kCaptureUnavailable,
                      "capture.frame waits for the next frame, so it runs only through the command queue.");
    }

    // ---- the command script ---------------------------------------------------

    void write_results_failure(const std::string& why) {
        if (opt.results.empty()) return;
        std::ofstream out(opt.results, std::ios::binary | std::ios::trunc);
        out << json{{"done", true}, {"commands", 0}, {"failed", 0}, {"error", why}}.dump() << "\n";
    }

    void run_script(cb::Session& s) {
        std::ifstream in(opt.script, std::ios::binary);
        std::ofstream out;
        if (!opt.results.empty()) out.open(opt.results, std::ios::binary | std::ios::trunc);
        auto write = [&](const json& j) {
            if (!out) return;
            out << j.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
            out.flush();
        };
        int count = 0, failures = 0, line_no = 0;
        if (!in) {
            say("cannot read the command script " + opt.script);
            write({{"done", true}, {"commands", 0}, {"failed", 0}, {"error", "the command script cannot be read"}});
            script_on.store(false);
            return;
        }
        std::string text;
        while (std::getline(in, text)) {
            ++line_no;
            while (!text.empty() && (text.back() == '\r' || text.back() == ' ' || text.back() == '\t'))
                text.pop_back();
            size_t first = text.find_first_not_of(" \t");
            if (first == std::string::npos || text[first] == '#') continue;
            json j = json::parse(text, nullptr, false);
            std::string name;
            std::string approved;   // the approval the script gave, for "approve": true
            cb::CommandResult r;
            if (j.is_discarded() || !j.is_object()) {
                r = cb::CommandResult::failure(
                    "", cb::Error(caliper_codes::kCommandInvalidInvocation, "The line is not a JSON object.", ""));
            } else {
                if (!j.contains("origin")) j["origin"] = "ui";
                if (j.contains("name") && j["name"].is_string()) name = j["name"].get<std::string>();
                // "approve": true approves the line's command, as the person
                // would, when it asks; without it a command that asks answers
                // command.needs_approval and the script goes on, so a script
                // never waits for a decision that nobody can make.
                bool approve = false;
                if (const auto a = j.find("approve"); a != j.end()) {
                    approve = a->is_boolean() && a->get<bool>();
                    j.erase(a);
                }
                cb::CommandInvocationParse p = cb::command_invocation_from_json(j);
                if (p.error) {
                    r = cb::CommandResult::failure("", p.error);
                } else {
                    cb::SubmitOptions so;
                    so.wait_for_approval = false;
                    r = s.queue().submit(std::move(p.invocation), so).get();
                    if (approve && !r.ok && r.error.code == caliper_codes::kCommandNeedsApproval && !r.approval.empty()) {
                        approved = r.approval;
                        r = s.queue().approve(approved).get();
                    }
                }
            }
            ++count;
            if (!r.ok) {
                ++failures;
                say("script line " + std::to_string(line_no) + ": " + name + ": " + r.error.code + ": " +
                    r.error.message);
            }
            json line = cb::command_result_to_json(r);
            line["line"] = line_no;
            line["name"] = name;
            if (!approved.empty()) line["approved"] = approved;
            write(line);
            if (r.error.code == caliper_codes::kCommandShutdown) break;
        }
        write({{"done", true}, {"commands", count}, {"failed", failures}});
        say("script done: " + std::to_string(count) + " commands, " + std::to_string(failures) + " failed");
        script_on.store(false);
    }

    // ---- shutdown ----------------------------------------------------------

    void detach() {
        stop_pressure_monitor();
        // Commands the API still holds answer command.shutdown from now on.
        std::shared_ptr<GatewayCore> current_gateway;
        {
            std::lock_guard<std::mutex> lock(m);
            current_gateway = gateway;
        }
        if (current_gateway) {
            {
                std::lock_guard<std::mutex> lock(current_gateway->m);
                current_gateway->im = nullptr;
            }
            // The snapshot writes that wait answer command.shutdown; the one that runs ends first.
            current_gateway->encoder.shutdown();
        }
        cb::Session* s = nullptr;
        {
            std::lock_guard<std::mutex> lock(m);
            if (!started || state == State::closed) return;
            state = State::closed;
            s = session.get();
            cv.notify_all();
        }
        // Waiting calls and approvals get command.shutdown; a command running
        // on the worker finishes first, since it holds the registry.
        if (s) s->queue().shutdown();
        if (script.joinable()) script.join();
        script_on.store(false);
        {
            std::unique_lock<std::mutex> lock(m);
            if (in_flight > 0 && !cv.wait_for(lock, std::chrono::milliseconds(500), [&] { return in_flight == 0; })) {
                lock.unlock();
                say("waiting for the workspace's worker to finish");
                lock.lock();
            }
            cv.wait(lock, [&] { return in_flight == 0; });
            if (!session && opened) session = std::move(opened);
        }
        if (session) {
            session->set_host(nullptr);
            session->set_run_control(nullptr);
            session->set_model_runner(nullptr);
            session->set_program_host(nullptr);
            session->set_draw_host(nullptr);
        }
        binding.reset();
    }

    void close() {
        detach();
        if (session) {
            session->close();
            session.reset();
            say("workspace " + opt.workspace + " closed");
        }
    }
};

namespace {

std::string shutdown_envelope(const std::string& id) {
    return caliper_api::command_error_json(id, caliper_codes::kCommandShutdown, "The app's builder session has closed.", "");
}

// A command from Caliper API: handed to the session's queue as soon as the
// session is there, by whichever thread asks first whether it is ready.
class AppCommand final : public caliper_api::PendingCommand {
public:
    AppCommand(std::shared_ptr<GatewayCore> core, cb::CommandInvocation inv, cb::SubmitOptions options)
        : core_(std::move(core)), inv_(std::move(inv)), options_(options) {}

    bool ready() override {
        std::lock_guard<std::mutex> lock(m_);
        if (!inner_) {
            std::lock_guard<std::mutex> c(core_->m);
            if (!core_->im) {
                inner_ = caliper_api::ready_command(shutdown_envelope(inv_.id));
            } else if (cb::Session* s = core_->im->ready_session()) {
                // events.wait: a long poll; page.snapshot: written on the encoder's thread
                inner_ = caliper_api::session_command(*s, std::move(inv_), options_, &core_->encoder);
            } else {
                const std::string why = core_->im->open_failure();
                if (why.empty()) return false;   // still opening
                inner_ = caliper_api::ready_command(caliper_api::command_error_json(
                    inv_.id, caliper_codes::kCommandNotAvailable, "The workspace could not be opened: " + why, ""));
            }
        }
        return inner_->ready();
    }

    std::string envelope() override {
        std::lock_guard<std::mutex> lock(m_);
        return inner_ ? inner_->envelope() : shutdown_envelope(inv_.id);
    }

private:
    std::mutex m_;
    std::shared_ptr<GatewayCore> core_;
    cb::CommandInvocation inv_;
    cb::SubmitOptions options_;
    std::unique_ptr<caliper_api::PendingCommand> inner_;
};

class AppGateway final : public caliper_api::CommandGateway {
public:
    explicit AppGateway(std::shared_ptr<GatewayCore> core)
        : core_(std::move(core)),
          table_(caliper_builder::command_table_to_json().dump(-1, ' ', false, json::error_handler_t::replace)),
          agent_table_(agent_table()) {}

    std::string table_json() const override { return table_; }
    // An agent's token is not shown the person's own commands (agents: false):
    // history.undo, history.redo and approval.decide.
    std::string agent_table_json() const override { return agent_table_; }

    // On the frame thread.
    std::unique_ptr<caliper_api::PendingCommand> submit(caliper_api::CommandRequest request) override {
        caliper_api::RequestInvocation r = caliper_api::request_invocation(std::move(request));
        if (!r.refused.empty()) return caliper_api::ready_command(std::move(r.refused));
        {
            std::lock_guard<std::mutex> lock(core_->m);
            if (!core_->im) return caliper_api::ready_command(shutdown_envelope(r.invocation.id));
            core_->im->ensure_open();
        }
        auto cmd = std::make_unique<AppCommand>(core_, std::move(r.invocation), r.options);
        cmd->ready();   // to the queue now when the session is there
        return cmd;
    }

    // On the frame thread: the queue's outcomes and the pending approvals of
    // the last frame without a worker, never the registry itself.
    std::string approval_json(const std::string& approval_id, const std::string& browser_session) override {
        std::optional<cb::CommandResult> outcome;
        std::vector<cb::PendingApproval> pending;
        {
            std::lock_guard<std::mutex> lock(core_->m);
            if (core_->im) {
                if (cb::Session* s = core_->im->ready_session()) outcome = s->queue().approval_outcome(approval_id);
                std::lock_guard<std::mutex> p(core_->im->pending_m);
                pending = core_->im->pending;
            }
        }
        return caliper_api::approval_state_json(approval_id, outcome, pending, browser_session);
    }

private:
    std::shared_ptr<GatewayCore> core_;
    const std::string table_;
    const std::string agent_table_;

    static std::string agent_table() {
        json table = caliper_builder::command_table_to_json();
        json kept = json::array();
        for (auto& c : table["commands"])
            if (c.value("agents", true)) kept.push_back(std::move(c));
        table["commands"] = std::move(kept);
        return table.dump(-1, ' ', false, json::error_handler_t::replace);
    }
};

}  // namespace

AppSession::AppSession(std::unique_ptr<AppSession> previous) : impl_(std::make_unique<Impl>()) {
    if (previous) previous->impl_->detach();
    impl_->previous = std::move(previous);
}

AppSession::~AppSession() { close(); }

void AppSession::start(Options options, Hooks hooks) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.m);
    if (im.started) return;
    im.opt = std::move(options);
    {
        std::lock_guard<std::mutex> el(im.err_m);
        im.hooks = std::move(hooks);
    }
    if (im.opt.from.empty()) im.opt.from = im.opt.chosen ? "--workspace" : "default";
    if (im.opt.budget_ms <= 0.0) im.opt.budget_ms = 4.0;
    if (im.opt.max_per_frame == 0) im.opt.max_per_frame = 8;
    im.frame_thread = std::this_thread::get_id();
    // A command script counts as running from now until it is done, or until
    // the workspace fails to open, so `caliper shot` keeps drawing for it.
    im.script_on.store(!im.opt.script.empty());
    im.started = true;
}

void AppSession::frame() { impl_->frame(); }

void AppSession::request_instrument_stop(const std::string& id) {
    impl_->requested_stops.insert(id);
    ensure_open();
}

void AppSession::capture_ready(uint32_t w, uint32_t h, std::vector<uint8_t> rgba) {
    Impl& im = *impl_;
    if (im.cap != Impl::Capture::armed) return;
    im.cap = Impl::Capture::ready;
    im.cap_w = w;
    im.cap_h = h;
    im.cap_px = std::move(rgba);
}

void AppSession::capture_failed(const std::string& why) {
    Impl& im = *impl_;
    if (im.cap != Impl::Capture::armed) return;
    im.cap = Impl::Capture::failed;
    im.cap_why = why;
}

void AppSession::close() {
    impl_->close();
    if (std::this_thread::get_id() == impl_->frame_thread) impl_->flush_lines();
}

void AppSession::on_memory_pressure(MemoryPressureLevel level) { impl_->on_memory_pressure(level); }

void AppSession::ensure_open() { impl_->ensure_open(); }

caliper_builder::Session* AppSession::wait_open(std::chrono::milliseconds limit) {
    Impl& im = *impl_;
    im.ensure_open();
    std::unique_lock<std::mutex> lock(im.m);
    if (!im.started) return nullptr;
    if (std::this_thread::get_id() != im.frame_thread)
        im.cv.wait_for(lock, limit, [&] {
            return im.state == Impl::State::ready || im.state == Impl::State::failed ||
                   im.state == Impl::State::closed;
        });
    return im.state == Impl::State::ready ? im.session.get() : nullptr;
}

caliper_builder::Session* AppSession::session() {
    std::lock_guard<std::mutex> lock(impl_->m);
    return impl_->state == Impl::State::ready ? impl_->session.get() : nullptr;
}

bool AppSession::opening() const {
    std::lock_guard<std::mutex> lock(impl_->m);
    return impl_->state == Impl::State::opening || impl_->state == Impl::State::opened;
}

bool AppSession::restored_document() const {
    std::lock_guard<std::mutex> lock(impl_->m);
    return impl_->state == Impl::State::ready && impl_->restored;
}

bool AppSession::activate_restored_document(const cb::blueprint::Blueprint& blueprint) {
    cb::ProgramHost* host;
    {
        std::lock_guard<std::mutex> lock(impl_->m);
        if (!impl_->restored || !impl_->session) return false;
        impl_->restored = false;
        host = impl_->program_host.load();
        impl_->session->set_program_host(host);
    }
    if (host) host->reconcile(blueprint);
    return true;
}

std::string AppSession::open_error() const {
    std::lock_guard<std::mutex> lock(impl_->m);
    return impl_->error;
}

const std::string& AppSession::workspace() const { return impl_->opt.workspace; }

bool AppSession::worker_busy() const { return impl_->worker_busy(); }

bool AppSession::worker_blocks_open_review() const {
    return impl_->worker.load(std::memory_order_acquire) == WorkerTask::other_command;
}

bool AppSession::script_running() const { return impl_->script_on.load(); }

void AppSession::set_panel_renderer(std::shared_ptr<PanelRenderSeam> renderer) {
    std::lock_guard<std::mutex> lock(impl_->renderer_m);
    impl_->renderer = std::move(renderer);
}

void AppSession::set_camera_seam(CameraSeam seam) {
    std::lock_guard<std::mutex> lock(impl_->renderer_m);
    impl_->camera_seam = std::move(seam);
}

void AppSession::set_run_link(caliper_live::RunLink* link) { impl_->run_ctl.set_link(link); }

caliper_builder::RunControl* AppSession::run_control() { return &impl_->run_ctl; }

void AppSession::set_model_runner(caliper_builder::ModelRunner* runner) {
    {
        std::lock_guard<std::mutex> rl(impl_->runner_m);
        impl_->runner.store(runner, std::memory_order_release);
    }
    impl_->run_ctl.set_model_runner(runner);
    std::lock_guard<std::mutex> lock(impl_->m);
    if (impl_->session) impl_->session->set_model_runner(runner);
}

void AppSession::set_program_host(caliper_builder::ProgramHost* host) {
    impl_->program_host.store(host);
    std::lock_guard<std::mutex> lock(impl_->m);
    if (impl_->session && !impl_->restored) impl_->session->set_program_host(host);
}

void AppSession::set_draw_host(caliper_builder::DrawStatusHost* host) {
    impl_->draw_host.store(host);
    std::lock_guard<std::mutex> lock(impl_->m);
    if (impl_->session) impl_->session->set_draw_host(host);
}

uint64_t AppSession::journaled() const { return impl_->journaled.load(std::memory_order_acquire); }
uint64_t AppSession::piece_files_revision() const { return impl_->piece_files_revision.load(std::memory_order_acquire); }

uint64_t AppSession::blueprints_opened() const { return impl_->blueprints_opened.load(std::memory_order_acquire); }
uint64_t AppSession::agent_blueprints_opened() const {
    return impl_->agent_blueprints_opened.load(std::memory_order_acquire);
}
uint64_t AppSession::documents_opened() const { return impl_->documents_opened.load(std::memory_order_acquire); }

uint64_t AppSession::instruments_saved() const { return impl_->instruments_saved.load(std::memory_order_acquire); }

std::vector<AppSession::Applied> AppSession::take_applied() {
    std::lock_guard<std::mutex> lock(impl_->lines_m);
    std::vector<Applied> out;
    out.swap(impl_->applied);
    return out;
}

std::shared_ptr<caliper_api::CommandGateway> AppSession::command_gateway() {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.m);
    if (!im.started || im.state == Impl::State::closed) return nullptr;
    if (!im.gateway) {
        im.gateway = std::make_shared<GatewayCore>();
        im.gateway->im = &im;
    }
    return std::make_shared<AppGateway>(im.gateway);
}

namespace {

// The words of a rule, as the notice and the Settings note name it.
std::string rule_words(const caliper_builder::AgentRule& r) {
    return r.command + " for " + (r.agent == "mcp" ? std::string("MCP clients") : r.agent);
}

// The notice's lines from one change, in the order of
// permission_notice(): the modes, the rules added, the rules removed. End
// and Revoke show only on a line that the file still holds.
std::vector<std::pair<std::string, std::string>> notice_lines(const caliper_builder::AgentPermissionsChange& c) {
    namespace cb = caliper_builder;
    auto who = [](cb::AgentPrincipal p) { return p == cb::AgentPrincipal::mcp ? "MCP clients" : "Side chat"; };
    std::vector<std::pair<std::string, std::string>> out;
    for (std::size_t i = 0; i < c.modes.size(); ++i) {
        const cb::AgentPermissionsChange::Mode& m = c.modes[i];
        const bool held = i < c.modes_held.size() && c.modes_held[i];
        out.emplace_back(std::string(who(m.who)) + ": " + cb::agent_mode_label(m.after) + ", was " +
                             cb::agent_mode_label(m.before),
                         held && m.after == cb::AgentMode::allow_all ? "End" : "");
    }
    for (std::size_t i = 0; i < c.added.size(); ++i) {
        const cb::AgentRule& r = c.added[i];
        const bool held = i < c.added_held.size() && c.added_held[i];
        out.emplace_back(cb::rule_runs_code(r.command)
                             ? "Rule error: Always allow " + rule_words(r) + " never applies, because it " +
                                   (r.command.rfind("run.", 0) == 0 ? "starts a run" : "can run Python")
                             : "Always allow " + rule_words(r),
                         held ? "Revoke" : "");
    }
    for (const cb::AgentRule& r : c.removed) out.emplace_back("Removed: Always allow " + rule_words(r), "");
    return out;
}

}  // namespace

std::string allow_all_status(const caliper_builder::Session& s) {
    namespace cb = caliper_builder;
    std::vector<std::string> on, kept;
    for (const auto& who : {std::pair<cb::AgentPrincipal, const char*>{cb::AgentPrincipal::chat, "side chat"},
                            std::pair<cb::AgentPrincipal, const char*>{cb::AgentPrincipal::mcp, "MCP clients"}}) {
        if (s.agent_mode(who.first) == cb::AgentMode::allow_all) on.push_back(who.second);
        else if (s.saved_agent_mode(who.first) == cb::AgentMode::allow_all) kept.push_back(who.second);
    }
    auto names = [](const std::vector<std::string>& v) { return v.size() == 2 ? v[0] + " and " + v[1] : v[0]; };
    std::string out;
    if (!on.empty()) out = "allow all for " + names(on);
    if (!kept.empty()) out += (out.empty() ? "" : "  \xc2\xb7  ") + ("allow all in the saved file for " + names(kept));
    return out;
}

std::string permission_save_note(const caliper_builder::Session& s) {
    namespace cb = caliper_builder;
    // The count and the first error only: the note is measured on each
    // frame, and a reload shows the next error at once after each fix.
    std::string errors;
    if (const cb::PermissionErrors e = s.permission_errors(); e.count > 0) {
        errors = "The agent permissions file has " + std::to_string(e.count) + (e.count == 1 ? " error" : " errors") +
                 ", so it grants nothing until you fix them. First error: " + e.first;
        if (errors.back() != '.') errors += '.';
    }
    // Rules that the file holds for a command that can run Python code: no
    // error of the file, but none of them applies (permissions.h).
    if (const cb::PermissionCodeRules code = s.permission_code_rules(); code.count > 0)
        errors += std::string(errors.empty() ? "" : " ") +
                  (code.count == 1 ? std::string("A rule of the agent permissions file has an error: ")
                                   : std::to_string(code.count) +
                                         " rules of the agent permissions file have an error. First: ") +
                  "Always allow " + rule_words(code.first) +
                  " never applies, because no rule lets a Python loader or a run start run without a card. The "
                  "other rules apply.";
    std::string save = s.permission_save_error();
    if (!save.empty() && save.back() != '.') save += '.';
    // A mode in use that the file does not hold: after a failed save, and
    // also once a reload cleared the message of a save that errors refused.
    std::string kept;
    for (const auto& who : {std::pair<cb::AgentPrincipal, const char*>{cb::AgentPrincipal::chat, "Side chat"},
                            std::pair<cb::AgentPrincipal, const char*>{cb::AgentPrincipal::mcp, "MCP clients"}}) {
        const cb::AgentMode saved = s.saved_agent_mode(who.first);
        if (saved != s.agent_mode(who.first))
            kept += std::string(" The file still says ") + cb::agent_mode_label(saved) + " for " + who.second +
                    ", which returns at the next launch.";
    }
    std::string out = errors;
    for (const std::string& part : {save, kept.empty() ? kept : kept.substr(1)})
        if (!part.empty()) out += (out.empty() ? "" : " ") + part;
    if (!save.empty() || !kept.empty()) out += " Choose the mode again to save it.";
    return out;
}

std::vector<std::pair<std::string, std::string>> permission_notice(const caliper_builder::Session& s) {
    return notice_lines(s.permission_change());
}

bool permission_notice_act(caliper_builder::Session& s, std::size_t line, const std::string& text) {
    namespace cb = caliper_builder;
    // The line is read again from the same change that the act uses, so that
    // a reload since the person's click never makes the button act on another line.
    const cb::AgentPermissionsChange c = s.permission_change();
    const std::vector<std::pair<std::string, std::string>> lines = notice_lines(c);
    if (line >= lines.size() || lines[line].first != text || lines[line].second.empty()) return false;
    if (line < c.modes.size()) {
        // As the banner's End: Ask, or after a failed save the mode in use
        // saved again, never a looser one.
        const cb::AgentPrincipal who = c.modes[line].who;
        const cb::AgentMode now = s.agent_mode(who);
        return s.set_agent_mode(who, now == cb::AgentMode::allow_all ? cb::AgentMode::ask : now).ok();
    }
    line -= c.modes.size();
    return line < c.added.size() && s.revoke_agent_rule(c.added[line]);
}

#else  // !CALIPER_WITH_BUILDER

// Without the builder there is no session: a chosen workspace and a command
// script are reported once, and the rest does nothing.
struct AppSession::Impl {
    std::function<bool(const std::string&)> stop_instrument;
    Options opt;
    std::unique_ptr<MemoryPressureMonitor> pressure_monitor;
    uint64_t pressure_sub_id = 0;

    Impl() : pressure_monitor(std::make_unique<MemoryPressureMonitor>()) {
        pressure_sub_id = pressure_monitor->subscribe([this](MemoryPressureLevel level) {
            on_memory_pressure(level);
        });
    }

    ~Impl() {
        if (pressure_monitor && pressure_sub_id != 0) {
            pressure_monitor->unsubscribe(pressure_sub_id);
            pressure_sub_id = 0;
        }
        pressure_monitor.reset();
    }

    void on_memory_pressure(MemoryPressureLevel level) {
        if (level == MemoryPressureLevel::kNormal) return;
#if defined(__APPLE__) && defined(CALIPER_HAVE_METAL)
        caliper_gfx::metal_shrink_caches();
#endif
        if (level == MemoryPressureLevel::kCritical) {
            caliper_host::StderrLine() << "[session] critical system memory pressure: shrank caches";
        }
    }
};

AppSession::AppSession(std::unique_ptr<AppSession>) : impl_(std::make_unique<Impl>()) {}
AppSession::~AppSession() = default;

void AppSession::start(Options options, Hooks hooks) {
    impl_->opt = std::move(options);
    impl_->stop_instrument = std::move(hooks.stop_instrument);
    if (!impl_->opt.chosen && impl_->opt.script.empty()) return;
    const std::string why = "the builder is not in this build";
    std::ostream& o = hooks.err ? *hooks.err : std::cerr;
    o << "[session] workspace not opened: " << impl_->opt.workspace << ": " << why << std::endl;
    if (hooks.log) hooks.log("workspace not opened", shown_path(impl_->opt.workspace), why);
}

void AppSession::frame() {}
void AppSession::request_instrument_stop(const std::string& id) {
    // This build has no command registry.
    if (impl_->stop_instrument) impl_->stop_instrument(id);
}
void AppSession::capture_ready(uint32_t, uint32_t, std::vector<uint8_t>) {}
void AppSession::capture_failed(const std::string&) {}
void AppSession::close() {
    if (impl_->pressure_monitor && impl_->pressure_sub_id != 0) {
        impl_->pressure_monitor->unsubscribe(impl_->pressure_sub_id);
        impl_->pressure_sub_id = 0;
    }
    impl_->pressure_monitor.reset();
}
void AppSession::on_memory_pressure(MemoryPressureLevel level) { impl_->on_memory_pressure(level); }
void AppSession::ensure_open() {}
caliper_builder::Session* AppSession::wait_open(std::chrono::milliseconds) { return nullptr; }
caliper_builder::Session* AppSession::session() { return nullptr; }
bool AppSession::opening() const { return false; }
bool AppSession::restored_document() const { return false; }
std::string AppSession::open_error() const { return "the builder is not in this build"; }
const std::string& AppSession::workspace() const { return impl_->opt.workspace; }
bool AppSession::worker_busy() const { return false; }
bool AppSession::worker_blocks_open_review() const { return false; }
bool AppSession::script_running() const { return false; }
void AppSession::set_panel_renderer(std::shared_ptr<PanelRenderSeam>) {}
void AppSession::set_run_link(caliper_live::RunLink*) {}
caliper_builder::RunControl* AppSession::run_control() { return nullptr; }
void AppSession::set_model_runner(caliper_builder::ModelRunner*) {}
void AppSession::set_program_host(caliper_builder::ProgramHost*) {}
void AppSession::set_draw_host(caliper_builder::DrawStatusHost*) {}
uint64_t AppSession::journaled() const { return 0; }
uint64_t AppSession::piece_files_revision() const { return 0; }
uint64_t AppSession::blueprints_opened() const { return 0; }
uint64_t AppSession::agent_blueprints_opened() const { return 0; }
uint64_t AppSession::documents_opened() const { return 0; }
uint64_t AppSession::instruments_saved() const { return 0; }
std::vector<AppSession::Applied> AppSession::take_applied() { return {}; }
std::shared_ptr<caliper_api::CommandGateway> AppSession::command_gateway() { return nullptr; }

#endif

void gate_command_script(AppSession::Options* o, bool scripts_allowed, std::string* refused) {
    if (scripts_allowed || o->script.empty()) return;
    o->script.clear();
    o->results.clear();
    if (refused) *refused = std::string(caliper_env::kCommandScript) + " runs only in the hidden app (--hidden) and in caliper shot; ignored";
}

}  // namespace caliper_host
