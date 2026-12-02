#include "ui_piece/ui_anim.h"
#include "ui_piece/ui_vm_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

namespace caliper_ui {
namespace {

constexpr double kSettleTimeTolerance = 1e-9;

double clamp01(double t) {
    if (!std::isfinite(t))
        return (t > 0.0) ? 1.0 : 0.0;
    if (t <= 0.0)
        return 0.0;
    if (t >= 1.0)
        return 1.0;
    return t;
}

double sanitize_dt(double dt) {
    if (!std::isfinite(dt) || dt < 0.0)
        return 0.0;
    return dt;
}

double sanitize_duration(double d) {
    if (!std::isfinite(d) || d <= 0.0)
        return 0.0;
    return d;
}

double sanitize_epsilon(double eps) {
    if (!std::isfinite(eps) || eps < 0.0)
        return AnimOptions::kDefaultEpsilon;
    return eps;
}

bool parse_anim_curve(std::string_view name, AnimCurve* out) {
    if (name == "smooth") {
        *out = AnimCurve::Smooth;
        return true;
    }
    if (name == "out_cubic") {
        *out = AnimCurve::OutCubic;
        return true;
    }
    if (name == "linear") {
        *out = AnimCurve::Linear;
        return true;
    }
    return false;
}

AnimOptions parse_anim_options(lua_State* state, int idx) {
    AnimOptions opts;
    if (lua_isnoneornil(state, idx))
        return opts;
    if (!lua_istable(state, idx))
        luaL_argerror(state, idx, "expected AnimOpts table or nil");

    const int tbl = lua_absindex(state, idx);
    lua_pushnil(state);
    while (lua_next(state, tbl) != 0) {
        if (lua_type(state, -2) != LUA_TSTRING) {
            lua_pop(state, 2);
            luaL_error(state, "anim options keys must be strings");
        }
        std::size_t klen = 0;
        const char* k = lua_tolstring(state, -2, &klen);
        const std::string_view key(k, klen);
        if (key == "duration") {
            if (lua_type(state, -1) != LUA_TNUMBER) {
                lua_pop(state, 2);
                luaL_error(state, "anim option 'duration' must be a number");
            }
            opts.duration = sanitize_duration(lua_tonumber(state, -1));
        } else if (key == "curve") {
            if (lua_type(state, -1) != LUA_TSTRING) {
                lua_pop(state, 2);
                luaL_error(state, "anim option 'curve' must be 'smooth', 'out_cubic', or 'linear'");
            }
            std::size_t vlen = 0;
            const char* v = lua_tolstring(state, -1, &vlen);
            AnimCurve parsed = AnimCurve::OutCubic;
            if (!parse_anim_curve(std::string_view(v, vlen), &parsed)) {
                const std::string bad(v, vlen);
                lua_pop(state, 2);
                luaL_error(state, "anim unknown curve '%s' (expected 'smooth', 'out_cubic', or 'linear')",
                           bad.c_str());
            }
            opts.curve = parsed;
        } else if (key == "from") {
            if (lua_type(state, -1) != LUA_TNUMBER) {
                lua_pop(state, 2);
                luaL_error(state, "anim option 'from' must be a number");
            }
            const double v = lua_tonumber(state, -1);
            if (std::isfinite(v))
                opts.from = v;
        } else if (key == "epsilon") {
            if (lua_type(state, -1) != LUA_TNUMBER) {
                lua_pop(state, 2);
                luaL_error(state, "anim option 'epsilon' must be a number");
            }
            opts.epsilon = sanitize_epsilon(lua_tonumber(state, -1));
        } else {
            const std::string unknown(key);
            lua_pop(state, 2);
            luaL_error(state, "anim unknown option '%s'", unknown.c_str());
        }
        lua_pop(state, 1);
    }
    return opts;
}

std::string_view check_anim_id(lua_State* state, int idx) {
    std::size_t len = 0;
    const char* s = luaL_checklstring(state, idx, &len);
    if (len == 0 || len > limits::kInputTextBytesMax)
        luaL_argerror(state, idx, "anim id must be a non-empty string within byte limit");
    return std::string_view(s, len);
}

int l_anim_value(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const std::string_view id = check_anim_id(state, 1);
    const double target = luaL_checknumber(state, 2);
    const AnimOptions opts = parse_anim_options(state, 3);
    const double val = self->anim.value(id, target, opts);
    lua_pushnumber(state, val);
    return 1;
}

int l_anim_vec2(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const std::string_view id = check_anim_id(state, 1);
    const double tx = luaL_checknumber(state, 2);
    const double ty = luaL_checknumber(state, 3);
    const AnimOptions opts = parse_anim_options(state, 4);
    const auto [vx, vy] = self->anim.vec2(id, tx, ty, opts);
    lua_pushnumber(state, vx);
    lua_pushnumber(state, vy);
    return 2;
}

int l_anim_settled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    if (lua_isnoneornil(state, 1)) {
        lua_pushboolean(state, self->anim.all_settled_recent() ? 1 : 0);
        return 1;
    }
    if (lua_type(state, 1) != LUA_TSTRING)
        luaL_argerror(state, 1, "expected string or nil");
    std::size_t len = 0;
    const char* s = lua_tolstring(state, 1, &len);
    lua_pushboolean(state, self->anim.is_settled(std::string_view(s, len)) ? 1 : 0);
    return 1;
}

}  // namespace

double eval_easing_smooth(double t) {
    const double x = clamp01(t);
    return x * x * (3.0 - 2.0 * x);
}

double eval_easing_out_cubic(double t) {
    const double x = 1.0 - clamp01(t);
    return 1.0 - x * x * x;
}

double eval_easing_linear(double t) {
    return clamp01(t);
}

double eval_anim_curve(AnimCurve curve, double t) {
    switch (curve) {
        case AnimCurve::Smooth:
            return eval_easing_smooth(t);
        case AnimCurve::OutCubic:
            return eval_easing_out_cubic(t);
        case AnimCurve::Linear:
            return eval_easing_linear(t);
    }
    return eval_easing_out_cubic(t);
}

UiAnimTable::UiAnimTable(std::size_t max_channels) : max_channels_(max_channels) {}

void UiAnimTable::set_max_channels(std::size_t max_channels) {
    max_channels_ = max_channels;
    evict_to_fit(max_channels_);
}

void UiAnimTable::clear() {
    index_.clear();
    lru_.clear();
    frame_seq_ = 0;
    frame_dt_ = 0.0;
    unsettled_curr_ = 0;
    unsettled_prev_ = 0;
}

void UiAnimTable::begin_frame(double dt) {
    ++frame_seq_;
    frame_dt_ = sanitize_dt(dt);
    unsettled_prev_ = unsettled_curr_;
    unsettled_curr_ = 0;
}

void UiAnimTable::remove_from_unsettled(const Channel& ch) {
    if (ch.settled)
        return;
    if (ch.last_touched_frame == frame_seq_ && unsettled_curr_ > 0) {
        --unsettled_curr_;
    } else if (frame_seq_ > 1 && ch.last_touched_frame == frame_seq_ - 1 && unsettled_prev_ > 0) {
        --unsettled_prev_;
    }
}

void UiAnimTable::add_to_unsettled(const Channel& ch) {
    if (ch.settled)
        return;
    if (ch.last_touched_frame == frame_seq_) {
        ++unsettled_curr_;
    } else if (frame_seq_ > 1 && ch.last_touched_frame == frame_seq_ - 1) {
        ++unsettled_prev_;
    }
}

void UiAnimTable::evict_to_fit(std::size_t target_capacity) {
    while (index_.size() > target_capacity && !lru_.empty()) {
        const Channel& victim = lru_.back();
        remove_from_unsettled(victim);
        index_.erase(victim.id);
        lru_.pop_back();
    }
}

void UiAnimTable::advance_channel(Channel& ch) {
    if (ch.settled) {
        ch.current = ch.target;
        ch.last_advanced_frame = frame_seq_;
        return;
    }
    if (ch.duration <= 0.0 || std::fabs(ch.target - ch.start) <= ch.epsilon) {
        ch.current = ch.target;
        ch.elapsed = ch.duration;
        ch.settled = true;
        ch.last_advanced_frame = frame_seq_;
        return;
    }
    if (ch.last_advanced_frame == frame_seq_)
        return;

    ch.elapsed += frame_dt_;
    ch.last_advanced_frame = frame_seq_;

    if (ch.elapsed + kSettleTimeTolerance >= ch.duration) {
        ch.elapsed = ch.duration;
        ch.current = ch.target;
        ch.settled = true;
        return;
    }

    const double t = clamp01(ch.elapsed / ch.duration);
    const double eased = eval_anim_curve(ch.curve, t);
    ch.current = ch.start + (ch.target - ch.start) * eased;
    if (!std::isfinite(ch.current)) {
        ch.current = ch.target;
        ch.settled = true;
    }
}

double UiAnimTable::value(std::string_view id, double target, const AnimOptions& opts) {
    if (frame_seq_ == 0)
        begin_frame(0.0);

    const double duration = sanitize_duration(opts.duration);
    const double epsilon = sanitize_epsilon(opts.epsilon);
    const std::optional<double> from =
        (opts.from.has_value() && std::isfinite(*opts.from)) ? opts.from : std::nullopt;

    if (max_channels_ == 0) {
        if (std::isfinite(target))
            return target;
        return from.value_or(0.0);
    }

    const auto it = index_.find(id);
    if (it == index_.end()) {
        evict_to_fit(max_channels_ - 1);

        Channel ch;
        ch.id.assign(id.data(), id.size());
        ch.duration = duration;
        ch.epsilon = epsilon;
        ch.curve = opts.curve;
        ch.last_touched_frame = frame_seq_;
        ch.last_advanced_frame = frame_seq_;

        const double safe_target = std::isfinite(target) ? target : from.value_or(0.0);
        const double init_val = from.value_or(safe_target);
        ch.start = init_val;
        ch.target = safe_target;

        if (duration <= 0.0 || std::fabs(ch.target - ch.start) <= ch.epsilon) {
            ch.current = ch.target;
            ch.elapsed = duration;
            ch.settled = true;
        } else {
            ch.current = init_val;
            ch.elapsed = 0.0;
            ch.settled = false;
        }

        lru_.push_front(std::move(ch));
        auto node_it = lru_.begin();
        index_.emplace(std::string_view(node_it->id), node_it);
        add_to_unsettled(*node_it);
        return node_it->current;
    }

    auto node_it = it->second;
    if (node_it != lru_.begin())
        lru_.splice(lru_.begin(), lru_, node_it);

    Channel& ch = *node_it;
    remove_from_unsettled(ch);

    ch.epsilon = epsilon;
    if (std::isfinite(target) && std::fabs(target - ch.target) > ch.epsilon) {
        ch.start = ch.current;
        ch.target = target;
        ch.duration = duration;
        ch.curve = opts.curve;
        ch.elapsed = 0.0;
        if (duration <= 0.0 || std::fabs(ch.target - ch.start) <= ch.epsilon) {
            ch.current = ch.target;
            ch.elapsed = duration;
            ch.settled = true;
            ch.last_advanced_frame = frame_seq_;
        } else {
            ch.settled = false;
        }
    } else if (!ch.settled && duration <= 0.0) {
        ch.duration = 0.0;
        ch.elapsed = 0.0;
        ch.current = ch.target;
        ch.settled = true;
        ch.last_advanced_frame = frame_seq_;
    }

    advance_channel(ch);
    ch.last_touched_frame = frame_seq_;
    add_to_unsettled(ch);
    return ch.current;
}

std::pair<double, double> UiAnimTable::vec2(
    std::string_view id,
    double tx,
    double ty,
    const AnimOptions& opts) {
    std::string key;
    key.reserve(id.size() + 2);
    key.assign(id.data(), id.size());
    key += ":x";
    const double vx = value(key, tx, opts);
    key.back() = 'y';
    const double vy = value(key, ty, opts);
    return {vx, vy};
}

bool UiAnimTable::is_settled(std::string_view id) const {
    if (id.empty() || id.size() > limits::kInputTextBytesMax)
        return true;

    const auto it = index_.find(id);
    if (it != index_.end())
        return it->second->settled;

    std::string key;
    key.reserve(id.size() + 2);
    key.assign(id.data(), id.size());
    key += ":x";
    const auto ix = index_.find(key);
    key.back() = 'y';
    const auto iy = index_.find(key);
    if (ix != index_.end() || iy != index_.end()) {
        const bool sx = (ix == index_.end()) || ix->second->settled;
        const bool sy = (iy == index_.end()) || iy->second->settled;
        return sx && sy;
    }
    return true;
}

bool UiAnimTable::all_settled_recent() const {
    return unsettled_curr_ == 0 && unsettled_prev_ == 0;
}

bool UiAnimTable::all_settled_current_frame() const {
    return unsettled_curr_ == 0;
}

void register_anim_module(lua_State* L) {
    static const luaL_Reg kAnimFuncs[] = {
        {"value", &l_anim_value},
        {"vec2", &l_anim_vec2},
        {"settled", &l_anim_settled},
        {nullptr, nullptr},
    };
    register_table_funcs(L, "anim", kAnimFuncs);
}

}  // namespace caliper_ui
