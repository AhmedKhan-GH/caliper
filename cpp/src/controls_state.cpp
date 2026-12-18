// controls_state.cpp: run control state machine, parameters, actions, and selection.
#include "controls_state.h"

#include "net/wire_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <future>
#include <set>
#include <stdexcept>
#include <thread>

namespace caliper::detail {

using caliper_net::ConnId;
using caliper_net::Json;
namespace wire = caliper_net::wire;

namespace {

constexpr int64_t kInt53Max = int64_t(1) << 53;
constexpr int kControlsOrderPollMs = 5;
constexpr int kControlsPausePollMs = 25;
constexpr int kControlsStepReportMs = 100;

bool in_int53_range(int64_t v) { return v >= -kInt53Max && v <= kInt53Max; }

bool valid_utf8_no_nul(const std::string& s, size_t max_bytes) {
    return s.size() <= max_bytes && s.find('\0') == std::string::npos &&
           wire::detail::utf8_ok(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

bool valid_name(const std::string& s) {
    return !s.empty() && s.size() <= CALIPER_NET_NAME_MAX && s.find('\0') == std::string::npos;
}

bool validate_selection_details(const Json& d, std::string* err) {
    if (!d.is_object()) {
        *err = "selection details must be a JSON object";
        return false;
    }
    const Json* fields = d.find("fields");
    const Json* items = d.find("items");
    const Json* values = d.find("values");
    if (!fields || !fields->is_array() || fields->size() > CALIPER_NET_MAX_DETAIL_FIELDS) {
        *err = "selection details requires a 'fields' array of at most 16 field names";
        return false;
    }
    std::set<std::string> seen;
    for (const Json& f : fields->items()) {
        if (!f.is_string() || !valid_name(f.as_string()) || !seen.insert(f.as_string()).second) {
            *err = "selection details 'fields' entries must be unique 1..63 byte names";
            return false;
        }
    }
    if (!items || !items->is_array() || items->size() > CALIPER_NET_MAX_DETAIL_ITEMS) {
        *err = "selection details requires an 'items' array of at most 32 non-negative integers";
        return false;
    }
    for (const Json& x : items->items()) {
        uint64_t u = 0;
        if (x.is_bool() || !x.is_int() || !x.get_u64(&u)) {
            *err = "selection details 'items' entries must be non-negative integers";
            return false;
        }
    }
    if (!values || !values->is_array() || values->size() != items->size()) {
        *err = "selection details 'values' must have one row per item";
        return false;
    }
    for (const Json& row : values->items()) {
        if (!row.is_array() || row.size() != fields->size()) {
            *err = "selection details row length must match 'fields' length";
            return false;
        }
        for (const Json& c : row.items()) {
            if (c.is_null() || c.is_bool()) continue;
            if (c.is_number() && std::isfinite(c.as_double())) continue;
            if (c.is_string() && c.as_string().size() <= CALIPER_NET_DETAIL_TEXT_MAX) continue;
            *err = "selection details cell must be null, bool, finite number, or string <= 256 bytes";
            return false;
        }
    }
    return true;
}

std::string truncate_utf8(const std::string& s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t end = max_bytes;
    while (end > 0 && (static_cast<unsigned char>(s[end]) & 0xC0u) == 0x80u) --end;
    return s.substr(0, end);
}

wire::ControlReply make_error_reply(uint32_t rid, const std::string& op, const std::optional<std::string>& name,
                                    const std::string& code, const std::string& message) {
    wire::ControlReply r;
    r.request_id = rid;
    r.op = op;
    r.status = CALIPER_NET_STATUS_ERROR;
    r.name = name;
    Json err = Json::object();
    err.set("code", code);
    err.set("message", truncate_utf8(message, CALIPER_NET_TEXT_MAX));
    r.error = std::move(err);
    return r;
}

}  // namespace

Json ParamImpl::to_entry_json() const {
    Json e = Json::object();
    e.set("name", name);
    e.set("type", type);
    e.set("value", value);
    if (has_pending) e.set("pending", pending);
    if (min_val.has_value()) {
        if (type == CALIPER_NET_PARAM_INTEGER) e.set("min", static_cast<int64_t>(*min_val));
        else e.set("min", *min_val);
    }
    if (max_val.has_value()) {
        if (type == CALIPER_NET_PARAM_INTEGER) e.set("max", static_cast<int64_t>(*max_val));
        else e.set("max", *max_val);
    }
    if (is_log) e.set("log", true);
    if (!choices.empty()) {
        Json ch = Json::array();
        for (const auto& c : choices) ch.push(c);
        e.set("choices", std::move(ch));
    }
    if (!help.empty()) e.set("help", help);
    return e;
}

Json ActionImpl::to_entry_json() const {
    Json e = Json::object();
    e.set("name", name);
    e.set("running", running);
    e.set("queued", queued);
    if (!help.empty()) e.set("help", help);
    return e;
}

ControlsState::ControlsState() = default;
ControlsState::~ControlsState() { notify_shutdown(); }

void ControlsState::set_hooks(ControlsTransportHooks hooks) {
    std::lock_guard<std::mutex> lk(mu_);
    hooks_ = std::move(hooks);
}

void ControlsState::set_release_grace_ms(int ms) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        release_grace_ms_ = std::max(0, ms);
    }
    cv_.notify_all();
}

void ControlsState::notify_shutdown() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        shutting_down_ = true;
        if (state_ == CALIPER_NET_RUN_PAUSED || state_ == CALIPER_NET_RUN_PAUSING ||
            state_ == CALIPER_NET_RUN_STEPPING) {
            state_ = CALIPER_NET_RUN_RUNNING;
            steps_left_ = 0;
        }
    }
    cv_.notify_all();
}

void ControlsState::notify_transport_change() { cv_.notify_all(); }

bool ControlsState::validate_and_coerce_param_value(const ParamImpl& p, const Json& raw, Json* out,
                                                    std::string* err_code, std::string* err_msg) {
    if (p.type == CALIPER_NET_PARAM_NUMBER) {
        if (!raw.is_number() || raw.is_bool() || !std::isfinite(raw.as_double())) {
            *err_code = CALIPER_NET_ERR_BAD_VALUE;
            *err_msg = "parameter '" + p.name + "' expects a finite number";
            return false;
        }
        double v = raw.as_double();
        if (p.min_val.has_value() && v < *p.min_val) v = *p.min_val;
        if (p.max_val.has_value() && v > *p.max_val) v = *p.max_val;
        *out = Json(v);
        return true;
    }
    if (p.type == CALIPER_NET_PARAM_INTEGER) {
        int64_t iv = 0;
        if (raw.is_bool() || !raw.is_int() || !raw.get_i64(&iv) || !in_int53_range(iv)) {
            *err_code = CALIPER_NET_ERR_BAD_VALUE;
            *err_msg = "parameter '" + p.name + "' expects an integer within +-2^53";
            return false;
        }
        if (p.min_val.has_value() && iv < static_cast<int64_t>(*p.min_val))
            iv = static_cast<int64_t>(*p.min_val);
        if (p.max_val.has_value() && iv > static_cast<int64_t>(*p.max_val))
            iv = static_cast<int64_t>(*p.max_val);
        *out = Json(iv);
        return true;
    }
    if (p.type == CALIPER_NET_PARAM_BOOLEAN) {
        if (!raw.is_bool()) {
            *err_code = CALIPER_NET_ERR_BAD_VALUE;
            *err_msg = "parameter '" + p.name + "' expects a boolean";
            return false;
        }
        *out = raw;
        return true;
    }
    if (p.type == CALIPER_NET_PARAM_CHOICE) {
        if (!raw.is_string() ||
            std::find(p.choices.begin(), p.choices.end(), raw.as_string()) == p.choices.end()) {
            *err_code = CALIPER_NET_ERR_BAD_VALUE;
            *err_msg = "parameter '" + p.name + "' value is not one of the allowed choices";
            return false;
        }
        *out = raw;
        return true;
    }
    if (p.type == CALIPER_NET_PARAM_TEXT) {
        if (!raw.is_string() || !valid_utf8_no_nul(raw.as_string(), CALIPER_NET_PARAM_TEXT_MAX)) {
            *err_code = CALIPER_NET_ERR_BAD_VALUE;
            *err_msg = "parameter '" + p.name + "' expects UTF-8 text without NUL within 4096 bytes";
            return false;
        }
        *out = raw;
        return true;
    }
    *err_code = CALIPER_NET_ERR_BAD_VALUE;
    *err_msg = "unknown parameter type";
    return false;
}

std::shared_ptr<ParamImpl> ControlsState::register_number(const std::string& name, double value,
                                                          const ParamOptions& opts) {
    if (!valid_name(name)) throw std::invalid_argument("invalid parameter name: " + name);
    if (!std::isfinite(value)) throw std::invalid_argument("parameter value must be finite");
    if (!opts.choices.empty()) throw std::invalid_argument("number parameter takes no choices");
    if (opts.min.has_value() && !std::isfinite(*opts.min)) throw std::invalid_argument("min must be finite");
    if (opts.max.has_value() && !std::isfinite(*opts.max)) throw std::invalid_argument("max must be finite");
    if (opts.min.has_value() && opts.max.has_value() && *opts.min > *opts.max)
        throw std::invalid_argument("min must be <= max");
    if ((opts.min.has_value() && value < *opts.min) || (opts.max.has_value() && value > *opts.max))
        throw std::invalid_argument("parameter value outside [min, max]");
    if (opts.log && !(opts.min.has_value() && *opts.min > 0.0 && opts.max.has_value()))
        throw std::invalid_argument("log=true requires min > 0 and max");
    if (opts.help.size() > CALIPER_NET_TEXT_MAX) throw std::invalid_argument("help text too long");

    auto p = std::make_shared<ParamImpl>();
    p->owner = weak_from_this();
    p->name = name;
    p->type = CALIPER_NET_PARAM_NUMBER;
    p->value = Json(value);
    p->min_val = opts.min;
    p->max_val = opts.max;
    p->is_log = opts.log;
    p->help = opts.help;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = params_.find(name);
        if (it == params_.end()) {
            if (params_.size() >= CALIPER_NET_MAX_PARAMS)
                throw std::invalid_argument("at most 64 parameters");
            param_order_.push_back(name);
        } else {
            it->second->removed = true;
            if (it->second->has_pending && pending_count_ > 0) --pending_count_;
        }
        params_[name] = p;
    }
    broadcast_controls();
    return p;
}

std::shared_ptr<ParamImpl> ControlsState::register_integer(const std::string& name, int64_t value,
                                                           const ParamOptions& opts) {
    if (!valid_name(name)) throw std::invalid_argument("invalid parameter name: " + name);
    if (!in_int53_range(value)) throw std::invalid_argument("integer parameter outside +-2^53");
    if (!opts.choices.empty()) throw std::invalid_argument("integer parameter takes no choices");
    const double kMaxD = static_cast<double>(kInt53Max);
    std::optional<int64_t> min_i;
    std::optional<int64_t> max_i;
    if (opts.min.has_value()) {
        const double v = *opts.min;
        if (!std::isfinite(v) || v < -kMaxD || v > kMaxD || std::trunc(v) != v)
            throw std::invalid_argument("integer parameter min must be a finite integer within +-2^53");
        min_i = static_cast<int64_t>(v);
    }
    if (opts.max.has_value()) {
        const double v = *opts.max;
        if (!std::isfinite(v) || v < -kMaxD || v > kMaxD || std::trunc(v) != v)
            throw std::invalid_argument("integer parameter max must be a finite integer within +-2^53");
        max_i = static_cast<int64_t>(v);
    }
    if (min_i.has_value() && max_i.has_value() && *min_i > *max_i)
        throw std::invalid_argument("min must be <= max");
    if ((min_i.has_value() && value < *min_i) || (max_i.has_value() && value > *max_i))
        throw std::invalid_argument("parameter value outside [min, max]");
    if (opts.log && !(min_i.has_value() && *min_i > 0 && max_i.has_value()))
        throw std::invalid_argument("log=true requires min > 0 and max");
    if (opts.help.size() > CALIPER_NET_TEXT_MAX) throw std::invalid_argument("help text too long");

    auto p = std::make_shared<ParamImpl>();
    p->owner = weak_from_this();
    p->name = name;
    p->type = CALIPER_NET_PARAM_INTEGER;
    p->value = Json(value);
    p->min_val = min_i.has_value() ? std::optional<double>(static_cast<double>(*min_i)) : std::nullopt;
    p->max_val = max_i.has_value() ? std::optional<double>(static_cast<double>(*max_i)) : std::nullopt;
    p->is_log = opts.log;
    p->help = opts.help;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = params_.find(name);
        if (it == params_.end()) {
            if (params_.size() >= CALIPER_NET_MAX_PARAMS)
                throw std::invalid_argument("at most 64 parameters");
            param_order_.push_back(name);
        } else {
            it->second->removed = true;
            if (it->second->has_pending && pending_count_ > 0) --pending_count_;
        }
        params_[name] = p;
    }
    broadcast_controls();
    return p;
}

std::shared_ptr<ParamImpl> ControlsState::register_boolean(const std::string& name, bool value,
                                                           const ParamOptions& opts) {
    if (!valid_name(name)) throw std::invalid_argument("invalid parameter name: " + name);
    if (opts.min.has_value() || opts.max.has_value() || opts.log || !opts.choices.empty())
        throw std::invalid_argument("boolean parameter takes no min, max, log, or choices");
    if (opts.help.size() > CALIPER_NET_TEXT_MAX) throw std::invalid_argument("help text too long");

    auto p = std::make_shared<ParamImpl>();
    p->owner = weak_from_this();
    p->name = name;
    p->type = CALIPER_NET_PARAM_BOOLEAN;
    p->value = Json(value);
    p->help = opts.help;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = params_.find(name);
        if (it == params_.end()) {
            if (params_.size() >= CALIPER_NET_MAX_PARAMS)
                throw std::invalid_argument("at most 64 parameters");
            param_order_.push_back(name);
        } else {
            it->second->removed = true;
            if (it->second->has_pending && pending_count_ > 0) --pending_count_;
        }
        params_[name] = p;
    }
    broadcast_controls();
    return p;
}

std::shared_ptr<ParamImpl> ControlsState::register_string(const std::string& name, const std::string& value,
                                                          const ParamOptions& opts) {
    if (!valid_name(name)) throw std::invalid_argument("invalid parameter name: " + name);
    if (opts.min.has_value() || opts.max.has_value() || opts.log)
        throw std::invalid_argument("string/choice parameter takes no min, max, or log");
    if (opts.help.size() > CALIPER_NET_TEXT_MAX) throw std::invalid_argument("help text too long");

    auto p = std::make_shared<ParamImpl>();
    p->owner = weak_from_this();
    p->name = name;
    p->help = opts.help;
    if (!opts.choices.empty()) {
        if (opts.choices.size() > CALIPER_NET_MAX_CHOICES)
            throw std::invalid_argument("at most 64 choices");
        std::set<std::string> seen;
        for (const auto& c : opts.choices) {
            if (!valid_name(c) || !seen.insert(c).second)
                throw std::invalid_argument("choices must be distinct 1..63 byte strings");
        }
        if (!seen.count(value)) throw std::invalid_argument("initial value not in choices");
        p->type = CALIPER_NET_PARAM_CHOICE;
        p->choices = opts.choices;
        p->value = Json(value);
    } else {
        if (!valid_utf8_no_nul(value, CALIPER_NET_PARAM_TEXT_MAX))
            throw std::invalid_argument("text parameter must be UTF-8 without NUL within 4096 bytes");
        p->type = CALIPER_NET_PARAM_TEXT;
        p->value = Json(value);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = params_.find(name);
        if (it == params_.end()) {
            if (params_.size() >= CALIPER_NET_MAX_PARAMS)
                throw std::invalid_argument("at most 64 parameters");
            param_order_.push_back(name);
        } else {
            it->second->removed = true;
            if (it->second->has_pending && pending_count_ > 0) --pending_count_;
        }
        params_[name] = p;
    }
    broadcast_controls();
    return p;
}

Json ControlsState::read_param_value(const ParamImpl& p) const {
    std::lock_guard<std::mutex> lk(mu_);
    return p.value;
}

std::optional<Json> ControlsState::read_param_pending(const ParamImpl& p) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!p.has_pending) return std::nullopt;
    return p.pending;
}

uint64_t ControlsState::read_param_version(const ParamImpl& p) const {
    std::lock_guard<std::mutex> lk(mu_);
    return p.version;
}

bool ControlsState::read_param_removed(const ParamImpl& p) const {
    std::lock_guard<std::mutex> lk(mu_);
    return p.removed;
}

Json ControlsState::script_set_param(ParamImpl& p, const Json& val) {
    Json coerced;
    std::string code, msg;
    if (!validate_and_coerce_param_value(p, val, &coerced, &code, &msg))
        throw std::invalid_argument(msg);
    bool publish = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        p.value = coerced;
        ++p.version;
        if (p.has_pending) {
            p.has_pending = false;
            p.pending = Json();
            if (pending_count_ > 0) --pending_count_;
        }
        publish = !p.removed;
    }
    if (publish) broadcast_controls();
    return coerced;
}

bool ControlsState::remove_param(ParamImpl& p) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = params_.find(p.name);
        if (it == params_.end() || it->second.get() != &p) return false;
        params_.erase(it);
        param_order_.erase(std::remove(param_order_.begin(), param_order_.end(), p.name), param_order_.end());
        p.removed = true;
        if (p.has_pending) {
            p.value = std::move(p.pending);
            p.pending = Json();
            p.has_pending = false;
            ++p.version;
            if (pending_count_ > 0) --pending_count_;
        }
    }
    broadcast_controls();
    return true;
}

std::shared_ptr<ActionImpl> ControlsState::register_action(const std::string& name,
                                                           std::function<std::string()> fn,
                                                           const ActionOptions& opts) {
    if (!valid_name(name)) throw std::invalid_argument("invalid action name: " + name);
    if (!fn) throw std::invalid_argument("action requires a callable");
    if (opts.help.size() > CALIPER_NET_TEXT_MAX) throw std::invalid_argument("help text too long");

    auto a = std::make_shared<ActionImpl>();
    a->owner = weak_from_this();
    a->name = name;
    a->fn = std::move(fn);
    a->help = opts.help;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = actions_.find(name);
        if (it == actions_.end()) {
            if (actions_.size() >= CALIPER_NET_MAX_ACTIONS)
                throw std::invalid_argument("at most 64 actions");
            action_order_.push_back(name);
        } else {
            auto old = it->second;
            old->removed = true;
            if (old->queued) {
                a->queued = true;
                a->waiters = std::move(old->waiters);
                old->queued = false;
                for (auto& q : action_queue_) {
                    if (q.get() == old.get()) q = a;
                }
            }
        }
        actions_[name] = a;
    }
    broadcast_controls();
    return a;
}

bool ControlsState::remove_action(ActionImpl& a) {
    std::vector<std::pair<ConnId, uint32_t>> waiters;
    std::function<void(ConnId, const wire::Message&)> reply_fn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = actions_.find(a.name);
        if (it == actions_.end() || it->second.get() != &a) return false;
        actions_.erase(it);
        action_order_.erase(std::remove(action_order_.begin(), action_order_.end(), a.name),
                            action_order_.end());
        a.removed = true;
        if (a.queued) {
            a.queued = false;
            waiters = std::move(a.waiters);
            action_queue_.erase(
                std::remove_if(action_queue_.begin(), action_queue_.end(),
                               [&](const auto& x) { return x.get() == &a; }),
                action_queue_.end());
        }
        reply_fn = hooks_.reply;
    }
    broadcast_controls();
    if (!waiters.empty() && reply_fn) {
        for (const auto& [conn, rid] : waiters) {
            reply_fn(conn, make_error_reply(rid, CALIPER_NET_OP_RUN, a.name, CALIPER_NET_ERR_UNKNOWN_CONTROL,
                                            "the action '" + a.name + "' was removed"));
        }
    }
    return true;
}

bool ControlsState::read_action_removed(const ActionImpl& a) const {
    std::lock_guard<std::mutex> lk(mu_);
    return a.removed;
}

std::shared_ptr<ItemSpaceImpl> ControlsState::register_items(const std::string& name,
                                                             const ItemSpaceOptions& opts) {
    if (!valid_name(name)) throw std::invalid_argument("invalid item space name: " + name);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = spaces_.find(name);
    if (it == spaces_.end()) {
        if (spaces_.size() >= CALIPER_NET_MAX_ITEM_SPACES)
            throw std::invalid_argument("at most 16 item spaces");
        auto sp = std::make_shared<ItemSpaceImpl>();
        sp->owner = weak_from_this();
        sp->name = name;
        sp->on_select = opts.on_select;
        sp->details_json = opts.details_json;
        spaces_[name] = sp;
        return sp;
    }
    it->second->on_select = opts.on_select;
    it->second->details_json = opts.details_json;
    return it->second;
}

std::vector<int64_t> ControlsState::read_selection(const ItemSpaceImpl& sp) const {
    std::lock_guard<std::mutex> lk(mu_);
    return sp.selection;
}

bool ControlsState::read_truncated(const ItemSpaceImpl& sp) const {
    std::lock_guard<std::mutex> lk(mu_);
    return sp.truncated;
}

std::vector<int64_t> ControlsState::script_select(ItemSpaceImpl& sp, const std::vector<int64_t>& ids) {
    for (int64_t id : ids) {
        if (id < 0) throw std::invalid_argument("item ids must be non-negative integers");
    }
    set_selection_internal(sp.name, ids, std::nullopt, false);
    return read_selection(sp);
}

void ControlsState::set_selection_internal(const std::string& space_name, const std::vector<int64_t>& raw_ids,
                                           std::optional<std::string> view, bool input_truncated) {
    std::vector<int64_t> sorted;
    sorted.reserve(raw_ids.size());
    for (int64_t id : raw_ids) {
        if (id >= 0) sorted.push_back(id);
    }
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    bool cut = input_truncated;
    if (sorted.size() > CALIPER_NET_MAX_EVENT_INDICES) {
        sorted.resize(CALIPER_NET_MAX_EVENT_INDICES);
        cut = true;
    }

    wire::Selection msg;
    uint64_t seq = 0;
    std::function<void(const std::vector<int64_t>&)> cb;
    std::function<std::string(const std::vector<int64_t>&)> details_cb;
    std::function<void(const wire::Message&, const std::string&)> broadcast_fn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = spaces_.find(space_name);
        std::shared_ptr<ItemSpaceImpl> sp;
        if (it == spaces_.end()) {
            if (spaces_.size() >= CALIPER_NET_MAX_ITEM_SPACES) return;
            sp = std::make_shared<ItemSpaceImpl>();
            sp->owner = weak_from_this();
            sp->name = space_name;
            spaces_[space_name] = sp;
        } else {
            sp = it->second;
        }
        sp->selection = sorted;
        sp->truncated = cut;
        sp->last_view = view;
        seq = ++selection_seq_;
        cb = sp->on_select;
        details_cb = sp->details_json;
        broadcast_fn = hooks_.broadcast;
        msg = build_selection_msg_locked(*sp);
    }

    if (details_cb && !sorted.empty()) {
        std::vector<int64_t> sub(
            sorted.begin(),
            sorted.begin() + static_cast<std::ptrdiff_t>(std::min<size_t>(sorted.size(), CALIPER_NET_MAX_DETAIL_ITEMS)));
        auto prom = std::make_shared<std::promise<SelectionDetailsOutcome>>();
        auto fut = prom->get_future();
        std::thread([cb_copy = std::move(details_cb), sub = std::move(sub), prom = std::move(prom)]() mutable {
            SelectionDetailsOutcome out;
            try {
                out.payload = cb_copy(sub);
            } catch (const std::exception& e) {
                out.ok = false;
                out.payload = e.what();
            } catch (...) {
                out.ok = false;
                out.payload = "details callback raised an unknown exception";
            }
            prom->set_value(std::move(out));
        }).detach();

        if (!await_selection_details(fut)) {
            msg.details_error = "details callback timed out";
        } else {
            SelectionDetailsOutcome res = fut.get();
            if (!res.ok) {
                msg.details_error = truncate_utf8(res.payload, CALIPER_NET_TEXT_MAX);
            } else if (!res.payload.empty()) {
                Json d;
                std::string err;
                if (!Json::parse(res.payload.data(), res.payload.size(), &d, &err, CALIPER_NET_MAX_JSON_DEPTH)) {
                    msg.details_error = truncate_utf8("invalid selection details JSON: " + err, CALIPER_NET_TEXT_MAX);
                } else if (!validate_selection_details(d, &err)) {
                    msg.details_error = truncate_utf8(err, CALIPER_NET_TEXT_MAX);
                } else {
                    msg.details = std::move(d);
                }
            }
        }
    }

    // Another thread can set and hand off a newer selection of this space while the details callback runs. The
    // transport keeps the last frame that it receives for a space, thus a frame older than the last hand-off stays
    // here, and the viewers keep the newer selection.
    {
        std::lock_guard<std::mutex> publish(publish_mu_);
        PublishedSelection& last = published_selections_[space_name];
        if (seq > last.seq) {
            last.seq = seq;
            last.msg = std::move(msg);
            if (broadcast_fn) broadcast_fn(last.msg, CALIPER_NET_CAP_SELECTION);
        }
    }
    if (cb) cb(sorted);
}

void ControlsState::set_view_items(const std::string& view, int64_t kind, const std::string& single_space,
                                   const std::map<std::string, std::string>& dim_spaces) {
    if (single_space.empty() && dim_spaces.empty()) return;
    bool changed = false;
    std::function<void()> views_changed_fn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        ViewItemsDesc desc;
        desc.kind = kind;
        desc.single_space = single_space;
        desc.dim_spaces = dim_spaces;
        auto it = view_items_.find(view);
        if (it == view_items_.end() || it->second.kind != desc.kind ||
            it->second.single_space != desc.single_space || it->second.dim_spaces != desc.dim_spaces) {
            view_items_[view] = std::move(desc);
            changed = true;
            views_changed_fn = hooks_.views_changed;
        }
    }
    if (changed && views_changed_fn) views_changed_fn();
}

void ControlsState::forget_view_items(const std::string& view) {
    std::lock_guard<std::mutex> lk(mu_);
    view_items_.erase(view);
}

Json ControlsState::annotate_view_entry(const Json& entry) const {
    std::lock_guard<std::mutex> lk(mu_);
    const Json* name_v = entry.find("name");
    if (!name_v || !name_v->is_string()) return entry;
    auto it = view_items_.find(name_v->as_string());
    if (it == view_items_.end()) return entry;

    const ViewItemsDesc& desc = it->second;
    Json out = entry;
    int64_t kind = 0;
    if (const Json* kv = entry.find("kind")) kv->get_i64(&kind);
    if (kind == CALIPER_NET_KIND_SERIES && !desc.single_space.empty()) {
        out.set("items", desc.single_space);
        return out;
    }
    const Json* srcs = entry.find("sources");
    if (!srcs || !srcs->is_array()) return out;
    Json new_srcs = Json::array();
    for (const Json& s : srcs->items()) {
        Json ns = s;
        const Json* dims = s.find("dims");
        if (dims && dims->is_array()) {
            Json ndims = Json::array();
            const size_t n = dims->size();
            for (size_t i = 0; i < n; ++i) {
                Json d = dims->at(i);
                const Json* dn = d.find("name");
                std::string sp;
                if (dn && dn->is_string()) {
                    auto dit = desc.dim_spaces.find(dn->as_string());
                    if (dit != desc.dim_spaces.end()) sp = dit->second;
                }
                if (sp.empty() && !desc.single_space.empty()) {
                    if (kind == CALIPER_NET_KIND_POINTS && i + 1 == n) sp = desc.single_space;
                    else if (kind != CALIPER_NET_KIND_POINTS && i == 0) sp = desc.single_space;
                }
                if (!sp.empty()) d.set("items", sp);
                ndims.push(std::move(d));
            }
            ns.set("dims", std::move(ndims));
        }
        new_srcs.push(std::move(ns));
    }
    out.set("sources", std::move(new_srcs));
    return out;
}

bool ControlsState::pause() {
    std::function<bool()> has_transport_fn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        has_transport_fn = hooks_.has_transport;
    }
    if (!has_transport_fn || !has_transport_fn()) return false;
    bool changed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (state_ == CALIPER_NET_RUN_NONE || state_ == CALIPER_NET_RUN_RUNNING ||
            state_ == CALIPER_NET_RUN_STEPPING) {
            state_ = CALIPER_NET_RUN_PAUSING;
            steps_left_ = 0;
            changed = true;
        }
    }
    if (changed) broadcast_controls();
    return true;
}

void ControlsState::resume() {
    bool changed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (state_ == CALIPER_NET_RUN_PAUSING || state_ == CALIPER_NET_RUN_PAUSED ||
            state_ == CALIPER_NET_RUN_STEPPING) {
            state_ = CALIPER_NET_RUN_RUNNING;
            steps_left_ = 0;
            changed = true;
        }
    }
    cv_.notify_all();
    if (changed) broadcast_controls();
}

bool ControlsState::paused() const {
    std::lock_guard<std::mutex> lk(mu_);
    return state_ == CALIPER_NET_RUN_PAUSED || state_ == CALIPER_NET_RUN_PAUSING;
}

int64_t ControlsState::current_step() const {
    std::lock_guard<std::mutex> lk(mu_);
    return step_n_;
}

bool ControlsState::apply_pending_locked() {
    if (pending_count_ == 0) return false;
    for (auto& [name, p] : params_) {
        if (p->has_pending) {
            p->value = std::move(p->pending);
            p->pending = Json();
            p->has_pending = false;
            ++p->version;
        }
    }
    pending_count_ = 0;
    return true;
}

void ControlsState::service_work() {
    bool changed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        changed = apply_pending_locked();
    }
    if (changed) broadcast_controls();

    for (;;) {
        std::shared_ptr<ActionImpl> act;
        std::vector<std::pair<ConnId, uint32_t>> waiters;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (action_queue_.empty()) break;
            act = action_queue_.front();
            action_queue_.pop_front();
            act->queued = false;
            act->running = true;
            waiters = std::move(act->waiters);
        }
        broadcast_controls();

        bool ok = true;
        std::string text;
        try {
            text = truncate_utf8(act->fn(), CALIPER_NET_TEXT_MAX);
        } catch (const std::exception& e) {
            ok = false;
            text = truncate_utf8(e.what(), CALIPER_NET_TEXT_MAX);
        } catch (...) {
            ok = false;
            text = "action raised an unknown exception";
        }

        std::function<void(ConnId, const wire::Message&)> reply_fn;
        {
            std::lock_guard<std::mutex> lk(mu_);
            act->running = false;
            reply_fn = hooks_.reply;
        }
        broadcast_controls();

        if (reply_fn) {
            for (const auto& [conn, rid] : waiters) {
                wire::ControlReply rep;
                rep.request_id = rid;
                rep.op = CALIPER_NET_OP_RUN;
                rep.status = ok ? CALIPER_NET_STATUS_OK : CALIPER_NET_STATUS_ERROR;
                rep.name = act->name;
                if (ok) {
                    if (!text.empty()) rep.message = text;
                } else {
                    Json err = Json::object();
                    err.set("code", CALIPER_NET_ERR_ACTION_FAILED);
                    err.set("message", text);
                    rep.error = std::move(err);
                }
                reply_fn(conn, rep);
            }
        }
    }
}

void ControlsState::wait_while_paused() {
    bool announced = false;
    bool data_notice = false;
    bool controller_notice = false;
    std::optional<std::chrono::steady_clock::time_point> controller_absent_since;
    std::function<void()> data_wait_begin;
    std::function<void()> data_wait_done;
    {
        std::lock_guard<std::mutex> lk(mu_);
        data_wait_begin = hooks_.data_wait_begin;
        data_wait_done = hooks_.data_wait_done;
    }
    struct DataWaitGuard {
        std::function<void()> done;
        ~DataWaitGuard() { if (done) done(); }
    } data_wait{data_wait_done};
    if (data_wait_begin) data_wait_begin();
    for (;;) {
        service_work();
        ControlsTransportHooks hooks;
        std::optional<int> release_grace_ms;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if ((state_ != CALIPER_NET_RUN_PAUSING && state_ != CALIPER_NET_RUN_PAUSED) || shutting_down_) return;
            hooks = hooks_;
            release_grace_ms = release_grace_ms_;
        }
        // By default, a listening server or hub route holds the pause through controller absence.
        if (!hooks.has_transport || !hooks.has_transport()) {
            resume();
            return;
        }
        if (!announced) {
            if (hooks.data_pending && hooks.data_pending()) {
                if (!data_notice) {
                    std::fputs("Waiting for data before pause. Press CTRL+C to quit.\n", stderr);
                    data_notice = true;
                }
            } else {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (state_ != CALIPER_NET_RUN_PAUSING || shutting_down_) return;
                    state_ = CALIPER_NET_RUN_PAUSED;
                }
                broadcast_controls();
                announced = true;
            }
        }
        if (hooks.controllers_count && hooks.controllers_count() > 0) {
            controller_absent_since.reset();
            controller_notice = false;
        } else {
            const auto now = std::chrono::steady_clock::now();
            if (!controller_absent_since) controller_absent_since = now;
            if (release_grace_ms && now - *controller_absent_since >= std::chrono::milliseconds(*release_grace_ms)) {
                resume();
                return;
            }
            if (!controller_notice) {
                std::fputs("Waiting for a controller. Press CTRL+C to quit.\n", stderr);
                controller_notice = true;
            }
        }
        std::unique_lock<std::mutex> lk(mu_);
        const auto held_state = announced ? CALIPER_NET_RUN_PAUSED : CALIPER_NET_RUN_PAUSING;
        if (state_ != held_state || shutting_down_) return;
        if (pending_count_ == 0 && action_queue_.empty()) {
            // Poll device and transport progress without imposing a deadline. Resume and close wake this wait.
            cv_.wait_for(lk, std::chrono::milliseconds(announced ? kControlsPausePollMs : kControlsOrderPollMs));
        }
    }
}

void ControlsState::step(std::optional<int64_t> step_number, const std::function<void()>& after_step) {
    bool publish = false;
    bool should_pause = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        step_n_ = step_number.has_value() ? *step_number : (step_n_ + 1);
        const auto now = std::chrono::steady_clock::now();
        if (state_ == CALIPER_NET_RUN_NONE) {
            state_ = CALIPER_NET_RUN_RUNNING;
            publish = true;
        } else if (state_ == CALIPER_NET_RUN_STEPPING) {
            if (steps_left_ > 0) --steps_left_;
            if (steps_left_ == 0) {
                state_ = CALIPER_NET_RUN_PAUSING;
            }
            publish = true;
        } else if (state_ == CALIPER_NET_RUN_RUNNING) {
            if ((!reported_step_.has_value() || *reported_step_ != step_n_) &&
                (!last_step_broadcast_.has_value() ||
                 now - *last_step_broadcast_ >= std::chrono::milliseconds(kControlsStepReportMs))) {
                publish = true;
            }
        }
    }
    if (publish) broadcast_controls();
    service_work();
    {
        std::lock_guard<std::mutex> lk(mu_);
        should_pause = (state_ == CALIPER_NET_RUN_PAUSING);
    }
    if (should_pause) wait_while_paused();
    if (after_step) after_step();
}

void ControlsState::flush_step_if_due(bool force) {
    bool publish = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (state_ == CALIPER_NET_RUN_NONE) return;
        if (reported_step_.has_value() && *reported_step_ == step_n_) return;
        if (force) {
            publish = true;
        } else if (state_ == CALIPER_NET_RUN_RUNNING) {
            const auto now = std::chrono::steady_clock::now();
            if (!last_step_broadcast_.has_value() ||
                now - *last_step_broadcast_ >= std::chrono::milliseconds(kControlsStepReportMs)) {
                publish = true;
            }
        }
    }
    if (publish) broadcast_controls();
}

void ControlsState::on_control(ConnId conn, const wire::Control& msg) {
    std::function<void(ConnId, const wire::Message&)> reply_fn;
    std::function<bool(ConnId)> may_control_fn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        reply_fn = hooks_.reply;
        may_control_fn = hooks_.peer_may_control;
    }
    auto reply = [&](const wire::ControlReply& r) {
        if (reply_fn) reply_fn(conn, r);
    };
    const bool allowed = may_control_fn ? may_control_fn(conn) : false;
    if (!allowed) {
        reply(make_error_reply(msg.request_id, msg.op, msg.name, CALIPER_NET_ERR_FORBIDDEN,
                               "this connection may not control the run"));
        return;
    }

    wire::ControlReply out;
    out.request_id = msg.request_id;
    out.op = msg.op;
    out.status = CALIPER_NET_STATUS_OK;
    out.name = msg.name;
    bool should_publish = false;
    bool should_notify = false;

    {
        std::lock_guard<std::mutex> lk(mu_);
        if ((msg.op == CALIPER_NET_OP_PAUSE || msg.op == CALIPER_NET_OP_STEP) &&
            state_ == CALIPER_NET_RUN_NONE) {
            out = make_error_reply(msg.request_id, msg.op, msg.name, CALIPER_NET_ERR_UNSUPPORTED,
                                   "the script has called no checkpoint (step()) yet");
        } else if (msg.op == CALIPER_NET_OP_PAUSE) {
            if (state_ == CALIPER_NET_RUN_RUNNING || state_ == CALIPER_NET_RUN_STEPPING) {
                state_ = CALIPER_NET_RUN_PAUSING;
                steps_left_ = 0;
            }
            should_publish = true;
            should_notify = true;
        } else if (msg.op == CALIPER_NET_OP_RESUME) {
            if (state_ == CALIPER_NET_RUN_PAUSING || state_ == CALIPER_NET_RUN_PAUSED ||
                state_ == CALIPER_NET_RUN_STEPPING) {
                state_ = CALIPER_NET_RUN_RUNNING;
                steps_left_ = 0;
            }
            should_publish = true;
            should_notify = true;
        } else if (msg.op == CALIPER_NET_OP_STEP) {
            state_ = CALIPER_NET_RUN_STEPPING;
            steps_left_ = msg.count.value_or(1u);
            should_publish = true;
            should_notify = true;
        } else if (msg.op == CALIPER_NET_OP_SET) {
            const std::string pname = msg.name.value_or("");
            auto it = params_.find(pname);
            if (it == params_.end()) {
                out = make_error_reply(msg.request_id, msg.op, msg.name, CALIPER_NET_ERR_UNKNOWN_CONTROL,
                                       "no parameter '" + pname + "'");
            } else {
                Json coerced;
                std::string code, emsg;
                if (!validate_and_coerce_param_value(*it->second, msg.value, &coerced, &code, &emsg)) {
                    out = make_error_reply(msg.request_id, msg.op, msg.name, code, emsg);
                } else {
                    if (state_ == CALIPER_NET_RUN_NONE) {
                        it->second->value = coerced;
                        ++it->second->version;
                        if (it->second->has_pending) {
                            it->second->has_pending = false;
                            it->second->pending = Json();
                            if (pending_count_ > 0) --pending_count_;
                        }
                    } else {
                        if (!it->second->has_pending) ++pending_count_;
                        it->second->has_pending = true;
                        it->second->pending = coerced;
                    }
                    out.value = coerced;
                    should_publish = true;
                    should_notify = true;
                }
            }
        } else if (msg.op == CALIPER_NET_OP_RUN) {
            const std::string aname = msg.name.value_or("");
            auto it = actions_.find(aname);
            if (it == actions_.end()) {
                out = make_error_reply(msg.request_id, msg.op, msg.name, CALIPER_NET_ERR_UNKNOWN_CONTROL,
                                       "no action '" + aname + "'");
            } else {
                auto act = it->second;
                if (!act->queued) {
                    act->queued = true;
                    action_queue_.push_back(act);
                }
                act->waiters.push_back({conn, msg.request_id});
                out.status = CALIPER_NET_STATUS_QUEUED;
                should_publish = true;
                should_notify = true;
            }
        } else {
            out = make_error_reply(msg.request_id, msg.op, msg.name, CALIPER_NET_ERR_UNSUPPORTED,
                                   "unsupported control op '" + msg.op + "'");
        }
    }

    if (should_notify) cv_.notify_all();
    if (should_publish) broadcast_controls();
    reply(out);
}

void ControlsState::on_select_event(const wire::Event& ev) {
    if (ev.type != CALIPER_NET_EVENT_SELECT) return;
    if (!ev.detail.is_object()) return;

    const Json* sp_v = ev.detail.find("space");
    const Json* items_v = ev.detail.find("items");
    const Json* trunc_v = ev.detail.find("truncated");
    const bool trunc = trunc_v && trunc_v->is_bool() && trunc_v->as_bool();

    if (sp_v && sp_v->is_string() && items_v && items_v->is_array()) {
        std::vector<int64_t> ids;
        ids.reserve(items_v->size());
        for (const Json& x : items_v->items()) {
            int64_t id = 0;
            if (x.is_int() && x.get_i64(&id) && id >= 0) ids.push_back(id);
        }
        set_selection_internal(sp_v->as_string(), ids, ev.view, trunc);
        return;
    }

    // Fallback: view-mapped spaces (row_ids / steps / rows / cols / empty detail clear).
    std::string target_space;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = view_items_.find(ev.view);
        if (it == view_items_.end()) return;
        target_space = it->second.single_space;
        if (target_space.empty() && !it->second.dim_spaces.empty())
            target_space = it->second.dim_spaces.begin()->second;
    }
    if (target_space.empty()) return;

    if (ev.detail.size() == 0) {
        set_selection_internal(target_space, {}, ev.view, false);
        return;
    }
    for (const char* list_key : {"items", "row_ids", "indices"}) {
        if (const Json* rids = ev.detail.find(list_key); rids && rids->is_array()) {
            std::vector<int64_t> ids;
            for (const Json& x : rids->items()) {
                int64_t id = 0;
                if (x.is_int() && x.get_i64(&id) && id >= 0) ids.push_back(id);
            }
            set_selection_internal(target_space, ids, ev.view, trunc);
            return;
        }
    }
    for (const char* range_key : {"steps", "rows", "cols"}) {
        if (const Json* rng = ev.detail.find(range_key); rng && rng->is_array() && rng->size() == 2) {
            int64_t a = 0, b = 0;
            if (rng->at(0).get_i64(&a) && rng->at(1).get_i64(&b)) {
                a = std::max<int64_t>(0, a);
                std::vector<int64_t> ids;
                const int64_t cap = std::min<int64_t>(b, a + static_cast<int64_t>(CALIPER_NET_MAX_EVENT_INDICES));
                for (int64_t i = a; i < cap; ++i) ids.push_back(i);
                set_selection_internal(target_space, ids, ev.view, trunc || b > cap);
                return;
            }
        }
    }
}

wire::Controls ControlsState::build_controls_msg_locked() const {
    wire::Controls m;
    Json run = Json::object();
    run.set("state", state_);
    if (state_ != CALIPER_NET_RUN_NONE && step_n_ >= 0) run.set("step", static_cast<uint64_t>(step_n_));
    if (state_ == CALIPER_NET_RUN_STEPPING) run.set("steps_left", static_cast<uint64_t>(steps_left_));
    m.run = std::move(run);

    Json params = Json::array();
    for (const auto& name : param_order_) {
        auto it = params_.find(name);
        if (it != params_.end()) params.push(it->second->to_entry_json());
    }
    m.params = std::move(params);

    Json actions = Json::array();
    for (const auto& name : action_order_) {
        auto it = actions_.find(name);
        if (it != actions_.end()) actions.push(it->second->to_entry_json());
    }
    m.actions = std::move(actions);
    return m;
}

void ControlsState::deliver_controls_snapshot(const std::function<void(const wire::Controls&)>& deliver) {
    std::lock_guard<std::mutex> publish(publish_mu_);
    wire::Controls msg;
    {
        std::lock_guard<std::mutex> lk(mu_);
        msg = build_controls_msg_locked();
    }
    deliver(msg);
}

wire::Selection ControlsState::build_selection_msg_locked(const ItemSpaceImpl& sp) const {
    wire::Selection m;
    m.space = sp.name;
    Json arr = Json::array();
    for (int64_t id : sp.selection) arr.push(static_cast<uint64_t>(id));
    m.items = std::move(arr);
    m.view = sp.last_view;
    m.truncated = sp.truncated;
    return m;
}

void ControlsState::deliver_selection_snapshot(const std::function<void(const wire::Selection&)>& deliver) {
    // The frames that every other viewer got last. A selection whose details callback still runs reaches this
    // viewer when its publisher hands it off, which happens under the same lock.
    std::lock_guard<std::mutex> publish(publish_mu_);
    for (const auto& [name, last] : published_selections_) {
        if (last.msg.items.size() > 0) deliver(last.msg);
    }
}

void ControlsState::broadcast_controls() {
    std::lock_guard<std::mutex> publish(publish_mu_);
    std::function<void(const wire::Message&, const std::string&)> broadcast_fn;
    wire::Controls msg;
    {
        std::lock_guard<std::mutex> lk(mu_);
        broadcast_fn = hooks_.broadcast;
        if (!broadcast_fn) return;
        msg = build_controls_msg_locked();
        last_step_broadcast_ = std::chrono::steady_clock::now();
        if (state_ != CALIPER_NET_RUN_NONE) {
            reported_step_ = step_n_;
        }
    }
    broadcast_fn(msg, CALIPER_NET_CAP_CONTROLS);
}

}  // namespace caliper::detail
