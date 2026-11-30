#include "ui_piece/ui_vm_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace caliper_ui {
namespace {

double check_finite_number(lua_State* state, int idx, const char* what) {
    const double v = luaL_checknumber(state, idx);
    if (!std::isfinite(v))
        luaL_error(state, "%s must be a finite number", what);
    return v;
}

double opt_finite_number(lua_State* state, int idx, double def, const char* what) {
    if (lua_isnoneornil(state, idx))
        return def;
    return check_finite_number(state, idx, what);
}

std::uint32_t double_to_color_u32(double d) {
    constexpr double kExactIntLimit = 4503599627370496.0;  // 2^52
    if (d <= -kExactIntLimit || d >= kExactIntLimit) {
        const double wrapped = std::fmod(d, 4294967296.0);
        return static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(static_cast<std::int64_t>(std::llround(wrapped))) & 0xffffffffull);
    }
    return static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(static_cast<std::int64_t>(std::llround(d))) & 0xffffffffull);
}

std::uint32_t check_color_u32(lua_State* state, int idx) {
    const double d = check_finite_number(state, idx, "color");
    return double_to_color_u32(d);
}

std::uint32_t clamp_u8(double v) {
    if (v <= 0.0)
        return 0u;
    if (v >= 255.0)
        return 255u;
    return static_cast<std::uint32_t>(std::llround(v));
}

bool is_valid_marker_name(std::string_view name) {
    return name == "none" ||
           name == "circle" ||
           name == "square" ||
           name == "diamond" ||
           name == "up" ||
           name == "down" ||
           name == "left" ||
           name == "right" ||
           name == "cross" ||
           name == "plus" ||
           name == "asterisk";
}

bool is_plot_style_table(lua_State* state, int idx) {
    if (!lua_istable(state, idx))
        return false;
    const int abs_idx = lua_absindex(state, idx);
    if (lua_objlen(state, abs_idx) != 0)
        return false;

    bool found_string_key = false;
    lua_pushnil(state);
    while (lua_next(state, abs_idx) != 0) {
        if (lua_type(state, -2) == LUA_TSTRING) {
            found_string_key = true;
            lua_pop(state, 2);
            break;
        }
        lua_pop(state, 1);
    }
    return found_string_key;
}

UiPlotSpec parse_plot_style(lua_State* state, int idx) {
    luaL_checktype(state, idx, LUA_TTABLE);
    const int abs_idx = lua_absindex(state, idx);
    UiPlotSpec out;

    auto read_opt_color = [&](const char* key, std::optional<std::uint32_t>& target) {
        lua_pushstring(state, key);
        lua_rawget(state, abs_idx);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(v))
                luaL_error(state, "plot style '%s' must be a finite number", key);
            target = double_to_color_u32(v);
            return;
        }
        lua_pop(state, 1);
    };

    auto read_opt_pos_float = [&](const char* key, std::optional<float>& target) {
        lua_pushstring(state, key);
        lua_rawget(state, abs_idx);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(v) || v <= 0.0)
                luaL_error(state, "plot style '%s' must be a finite positive number", key);
            target = static_cast<float>(v);
            return;
        }
        lua_pop(state, 1);
    };

    read_opt_color("color", out.color);
    read_opt_pos_float("line_weight", out.line_weight);
    read_opt_color("fill_color", out.fill_color);

    lua_pushstring(state, "fill_alpha");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !std::isfinite(v))
            luaL_error(state, "plot style 'fill_alpha' must be a finite number");
        out.fill_alpha = static_cast<float>(std::max(0.0, std::min(1.0, v)));
    } else {
        lua_pop(state, 1);
    }

    lua_pushstring(state, "marker");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "plot style 'marker' must be a string");
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        const std::string marker_name(s, slen);
        lua_pop(state, 1);
        if (!is_valid_marker_name(marker_name))
            luaL_error(state, "unknown plot marker '%s'", marker_name.c_str());
        out.marker = marker_name;
    } else {
        lua_pop(state, 1);
    }

    read_opt_pos_float("marker_size", out.marker_size);

    lua_pushstring(state, "bar_size");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !std::isfinite(v) || v <= 0.0)
            luaL_error(state, "plot style 'bar_size' must be a finite positive number");
        out.bar_size = v;
    } else {
        lua_pop(state, 1);
    }

    lua_pushstring(state, "horizontal");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "plot style 'horizontal' must be a boolean");
        }
        out.horizontal = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    return out;
}

void read_number_array(
    lua_State* state,
    int idx,
    std::size_t count,
    std::vector<double>& out,
    const char* what,
    bool require_finite = false) {
    out.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        lua_rawgeti(state, idx, static_cast<int>(i) + 1);
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || (require_finite && !std::isfinite(v))) {
            luaL_error(
                state,
                require_finite ? "%s element %d must be a finite number" : "%s element %d must be a number",
                what,
                static_cast<int>(i) + 1);
        }
        out[i] = v;
    }
}

void fill_index_xs(std::size_t count, std::vector<double>& xs) {
    xs.resize(count);
    for (std::size_t i = 0; i < count; ++i)
        xs[i] = static_cast<double>(i);
}

// ---- plot module -----------------------------------------------------------

int l_plot_begin(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->consume_widget(state);
    if (self->plot_open)
        luaL_error(state, "nested plot begin is not allowed");

    std::size_t len = 0;
    const char* title = luaL_checklstring(state, 1, &len);

    UiPlotOptions opts;
    if (!lua_isnoneornil(state, 2)) {
        luaL_checktype(state, 2, LUA_TTABLE);

        auto read_opt_float = [&](const char* key, float& target) {
            lua_pushstring(state, key);
            lua_rawget(state, 2);
            if (!lua_isnil(state, -1)) {
                int isnum = 0;
                const double v = lua_tonumberx(state, -1, &isnum);
                lua_pop(state, 1);
                if (!isnum || !std::isfinite(v))
                    luaL_error(state, "plot option '%s' must be a finite number", key);
                target = static_cast<float>(v);
                return;
            }
            lua_pop(state, 1);
        };

        auto read_opt_double = [&](const char* key, std::optional<double>& target) {
            lua_pushstring(state, key);
            lua_rawget(state, 2);
            if (!lua_isnil(state, -1)) {
                int isnum = 0;
                const double v = lua_tonumberx(state, -1, &isnum);
                lua_pop(state, 1);
                if (!isnum || !std::isfinite(v))
                    luaL_error(state, "plot option '%s' must be a finite number", key);
                target = v;
                return;
            }
            lua_pop(state, 1);
        };

        auto read_opt_string = [&](const char* key, std::string& target) {
            lua_pushstring(state, key);
            lua_rawget(state, 2);
            if (!lua_isnil(state, -1)) {
                if (lua_type(state, -1) != LUA_TSTRING) {
                    lua_pop(state, 1);
                    luaL_error(state, "plot option '%s' must be a string", key);
                }
                std::size_t slen = 0;
                const char* s = lua_tolstring(state, -1, &slen);
                target.assign(s, slen);
            }
            lua_pop(state, 1);
        };

        auto read_opt_bool = [&](const char* key, bool& target) {
            lua_pushstring(state, key);
            lua_rawget(state, 2);
            if (!lua_isnil(state, -1)) {
                if (lua_type(state, -1) != LUA_TBOOLEAN) {
                    lua_pop(state, 1);
                    luaL_error(state, "plot option '%s' must be a boolean", key);
                }
                target = (lua_toboolean(state, -1) != 0);
            }
            lua_pop(state, 1);
        };

        auto read_opt_tribool = [&](const char* key, std::optional<bool>& target) {
            lua_pushstring(state, key);
            lua_rawget(state, 2);
            if (!lua_isnil(state, -1)) {
                if (lua_type(state, -1) != LUA_TBOOLEAN) {
                    lua_pop(state, 1);
                    luaL_error(state, "plot option '%s' must be a boolean", key);
                }
                target = (lua_toboolean(state, -1) != 0);
            }
            lua_pop(state, 1);
        };

        read_opt_float("width", opts.width);
        read_opt_float("height", opts.height);
        read_opt_string("x_label", opts.x_label);
        read_opt_string("y_label", opts.y_label);
        read_opt_double("x_min", opts.x_min);
        read_opt_double("x_max", opts.x_max);
        read_opt_double("y_min", opts.y_min);
        read_opt_double("y_max", opts.y_max);
        read_opt_bool("x_log", opts.x_log);
        read_opt_bool("y_log", opts.y_log);
        read_opt_tribool("legend", opts.legend);
    }

    const bool opened = self->active_backend->plot_begin(std::string_view(title, len), opts);
    self->plot_open = opened;
    lua_pushboolean(state, opened ? 1 : 0);
    return 1;
}

int l_plot_line(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    luaL_checktype(state, 2, LUA_TTABLE);

    bool has_two_arrays = false;
    bool has_style = false;
    UiPlotSpec style;

    if (!lua_isnoneornil(state, 4)) {
        has_two_arrays = true;
        luaL_checktype(state, 3, LUA_TTABLE);
        style = parse_plot_style(state, 4);
        has_style = true;
    } else if (!lua_isnoneornil(state, 3)) {
        if (is_plot_style_table(state, 3)) {
            style = parse_plot_style(state, 3);
            has_style = true;
        } else {
            has_two_arrays = true;
            luaL_checktype(state, 3, LUA_TTABLE);
        }
    }

    std::vector<double> xs;
    std::vector<double> ys;
    if (has_two_arrays) {
        const int nx = lua_objlen(state, 2);
        const int ny = lua_objlen(state, 3);
        const std::size_t count = static_cast<std::size_t>(std::max(0, std::min(nx, ny)));
        self->consume_plot_points(state, count);
        read_number_array(state, 2, count, xs, "plot line x array");
        read_number_array(state, 3, count, ys, "plot line y array");
    } else {
        const int ny = lua_objlen(state, 2);
        const std::size_t count = static_cast<std::size_t>(std::max(0, ny));
        self->consume_plot_points(state, count);
        fill_index_xs(count, xs);
        read_number_array(state, 2, count, ys, "plot line y array");
    }

    const std::string_view label_sv(label, len);
    auto emit = [&]() {
        if (has_style)
            self->active_backend->plot_line_ex(label_sv, xs.data(), ys.data(), ys.size(), style);
        else
            self->active_backend->plot_line(label_sv, xs.data(), ys.data(), ys.size());
    };

    if (!self->plot_open) {
        self->consume_widget(state);
        UiPlotOptions default_opts;
        if (self->active_backend->plot_begin(label_sv, default_opts)) {
            emit();
            self->active_backend->plot_finish();
        }
    } else {
        emit();
    }
    return 0;
}

int l_plot_scatter(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    luaL_checktype(state, 2, LUA_TTABLE);
    luaL_checktype(state, 3, LUA_TTABLE);

    UiPlotSpec style;
    if (!lua_isnoneornil(state, 4))
        style = parse_plot_style(state, 4);

    const int nx = lua_objlen(state, 2);
    const int ny = lua_objlen(state, 3);
    const std::size_t count = static_cast<std::size_t>(std::max(0, std::min(nx, ny)));
    self->consume_plot_points(state, count);

    std::vector<double> xs;
    std::vector<double> ys;
    read_number_array(state, 2, count, xs, "plot scatter x array");
    read_number_array(state, 3, count, ys, "plot scatter y array");

    const std::string_view label_sv(label, len);
    if (!self->plot_open) {
        self->consume_widget(state);
        UiPlotOptions default_opts;
        if (self->active_backend->plot_begin(label_sv, default_opts)) {
            self->active_backend->plot_scatter(label_sv, xs.data(), ys.data(), count, style);
            self->active_backend->plot_finish();
        }
    } else {
        self->active_backend->plot_scatter(label_sv, xs.data(), ys.data(), count, style);
    }
    return 0;
}

int l_plot_bars(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    luaL_checktype(state, 2, LUA_TTABLE);

    bool has_two_arrays = false;
    UiPlotSpec style;

    if (!lua_isnoneornil(state, 4)) {
        has_two_arrays = true;
        luaL_checktype(state, 3, LUA_TTABLE);
        style = parse_plot_style(state, 4);
    } else if (!lua_isnoneornil(state, 3)) {
        if (is_plot_style_table(state, 3)) {
            style = parse_plot_style(state, 3);
        } else {
            has_two_arrays = true;
            luaL_checktype(state, 3, LUA_TTABLE);
        }
    }

    std::vector<double> xs;
    std::vector<double> ys;
    if (has_two_arrays) {
        const int nx = lua_objlen(state, 2);
        const int ny = lua_objlen(state, 3);
        const std::size_t count = static_cast<std::size_t>(std::max(0, std::min(nx, ny)));
        self->consume_plot_points(state, count);
        read_number_array(state, 2, count, xs, "plot bars x array");
        read_number_array(state, 3, count, ys, "plot bars y array");
    } else {
        const int ny = lua_objlen(state, 2);
        const std::size_t count = static_cast<std::size_t>(std::max(0, ny));
        self->consume_plot_points(state, count);
        fill_index_xs(count, xs);
        read_number_array(state, 2, count, ys, "plot bars value array");
    }

    const std::string_view label_sv(label, len);
    if (!self->plot_open) {
        self->consume_widget(state);
        UiPlotOptions default_opts;
        if (self->active_backend->plot_begin(label_sv, default_opts)) {
            self->active_backend->plot_bars(label_sv, xs.data(), ys.data(), ys.size(), style);
            self->active_backend->plot_finish();
        }
    } else {
        self->active_backend->plot_bars(label_sv, xs.data(), ys.data(), ys.size(), style);
    }
    return 0;
}

int l_plot_shaded(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    luaL_checktype(state, 2, LUA_TTABLE);
    luaL_checktype(state, 3, LUA_TTABLE);

    bool has_y2_array = false;
    double yref = 0.0;
    UiPlotSpec style;

    if (lua_isnoneornil(state, 4)) {
        if (!lua_isnoneornil(state, 5))
            style = parse_plot_style(state, 5);
    } else if (lua_type(state, 4) == LUA_TNUMBER) {
        yref = lua_tonumber(state, 4);
        if (std::isnan(yref))
            luaL_error(state, "plot shaded reference y value must not be NaN");
        if (!lua_isnoneornil(state, 5))
            style = parse_plot_style(state, 5);
    } else if (lua_istable(state, 4)) {
        if (!lua_isnoneornil(state, 5)) {
            has_y2_array = true;
            style = parse_plot_style(state, 5);
        } else if (is_plot_style_table(state, 4)) {
            style = parse_plot_style(state, 4);
        } else {
            has_y2_array = true;
        }
    } else {
        luaL_error(state, "plot shaded argument 4 must be a number, number array, or plot style table");
    }

    const int nx = lua_objlen(state, 2);
    const int ny1 = lua_objlen(state, 3);
    int min_len = std::min(nx, ny1);
    if (has_y2_array)
        min_len = std::min(min_len, lua_objlen(state, 4));
    const std::size_t count = static_cast<std::size_t>(std::max(0, min_len));
    self->consume_plot_points(state, count);

    std::vector<double> xs;
    std::vector<double> ys1;
    std::vector<double> ys2;
    read_number_array(state, 2, count, xs, "plot shaded x array");
    read_number_array(state, 3, count, ys1, "plot shaded y1 array");
    if (has_y2_array)
        read_number_array(state, 4, count, ys2, "plot shaded y2 array");

    const double* ys2_ptr = has_y2_array ? ys2.data() : nullptr;
    const std::string_view label_sv(label, len);
    if (!self->plot_open) {
        self->consume_widget(state);
        UiPlotOptions default_opts;
        if (self->active_backend->plot_begin(label_sv, default_opts)) {
            self->active_backend->plot_shaded(label_sv, xs.data(), ys1.data(), ys2_ptr, yref, count, style);
            self->active_backend->plot_finish();
        }
    } else {
        self->active_backend->plot_shaded(label_sv, xs.data(), ys1.data(), ys2_ptr, yref, count, style);
    }
    return 0;
}

int l_plot_inf_lines_impl(lua_State* state, bool horizontal) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);

    UiPlotSpec style;
    if (!lua_isnoneornil(state, 3))
        style = parse_plot_style(state, 3);

    const char* fn_name = horizontal ? "plot hline" : "plot vline";
    std::vector<double> coords;
    const int arg2_type = lua_type(state, 2);
    if (arg2_type == LUA_TNUMBER) {
        const double v = lua_tonumber(state, 2);
        if (!std::isfinite(v))
            luaL_error(state, "%s coordinate must be a finite number", fn_name);
        self->consume_plot_points(state, 1);
        coords.push_back(v);
    } else if (arg2_type == LUA_TTABLE) {
        const int n = lua_objlen(state, 2);
        const std::size_t count = static_cast<std::size_t>(std::max(0, n));
        self->consume_plot_points(state, count);
        read_number_array(
            state,
            2,
            count,
            coords,
            horizontal ? "plot hline coordinate array" : "plot vline coordinate array",
            /*require_finite=*/true);
    } else {
        luaL_error(state, "%s coordinates must be a finite number or number array", fn_name);
    }

    const std::string_view label_sv(label, len);
    if (!self->plot_open) {
        self->consume_widget(state);
        UiPlotOptions default_opts;
        if (self->active_backend->plot_begin(label_sv, default_opts)) {
            self->active_backend->plot_inf_lines(label_sv, coords.data(), coords.size(), horizontal, style);
            self->active_backend->plot_finish();
        }
    } else {
        self->active_backend->plot_inf_lines(label_sv, coords.data(), coords.size(), horizontal, style);
    }
    return 0;
}

int l_plot_vline(lua_State* state) {
    return l_plot_inf_lines_impl(state, false);
}

int l_plot_hline(lua_State* state) {
    return l_plot_inf_lines_impl(state, true);
}

int check_pos_int(lua_State* state, double v, const char* what) {
    constexpr double kMaxInt = static_cast<double>(std::numeric_limits<int>::max());
    if (!std::isfinite(v) || std::floor(v) != v || v < 1.0 || v > kMaxInt)
        luaL_error(state, "%s must be a positive integer", what);
    return static_cast<int>(v);
}

int parse_plot_mouse_button(lua_State* state, int idx) {
    if (lua_isnoneornil(state, idx))
        return 0;
    const int t = lua_type(state, idx);
    if (t == LUA_TSTRING) {
        std::size_t len = 0;
        const char* s = lua_tolstring(state, idx, &len);
        const std::string_view sv(s, len);
        if (sv == "left")
            return 0;
        if (sv == "right")
            return 1;
        if (sv == "middle")
            return 2;
        const std::string bad(sv);
        luaL_error(
            state,
            "unknown plot mouse button '%s' (expected 'left', 'right', 'middle', or 0..2)",
            bad.c_str());
    }
    if (t == LUA_TNUMBER) {
        const double v = lua_tonumber(state, idx);
        if (!std::isfinite(v) || std::floor(v) != v || v < 0.0 || v > 2.0)
            luaL_error(state, "plot mouse button number must be 0, 1, or 2");
        return static_cast<int>(v);
    }
    luaL_error(state, "plot mouse button must be 'left', 'right', 'middle', 0..2, or nil");
    return 0;
}

int parse_plot_drag_id(lua_State* state, int idx) {
    const int t = lua_type(state, idx);
    if (t == LUA_TNUMBER) {
        const double v = lua_tonumber(state, idx);
        if (!std::isfinite(v))
            luaL_error(state, "plot drag tool id must be a finite number or string");
        constexpr double kMinInt = static_cast<double>(std::numeric_limits<int>::min());
        constexpr double kMaxInt = static_cast<double>(std::numeric_limits<int>::max());
        const double clamped = std::max(kMinInt, std::min(kMaxInt, std::trunc(v)));
        return static_cast<int>(clamped);
    }
    if (t == LUA_TSTRING) {
        std::size_t len = 0;
        const char* s = lua_tolstring(state, idx, &len);
        std::uint32_t h = 2166136261u;
        for (std::size_t i = 0; i < len; ++i) {
            h ^= static_cast<unsigned char>(s[i]);
            h *= 16777619u;
        }
        return static_cast<int>(h);
    }
    luaL_error(state, "plot drag tool id must be a finite number or string");
    return 0;
}

UiPlotDragOptions parse_plot_drag_opts(lua_State* state, int idx) {
    UiPlotDragOptions opts;
    if (lua_isnoneornil(state, idx))
        return opts;
    luaL_checktype(state, idx, LUA_TTABLE);
    const int abs_idx = lua_absindex(state, idx);

    lua_pushstring(state, "color");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !std::isfinite(v))
            luaL_error(state, "plot drag option 'color' must be a finite number");
        opts.color = double_to_color_u32(v);
    } else {
        lua_pop(state, 1);
    }

    auto read_pos_float = [&](const char* key, float& target) {
        lua_pushstring(state, key);
        lua_rawget(state, abs_idx);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(v) || v <= 0.0)
                luaL_error(state, "plot drag option '%s' must be a finite positive number", key);
            target = static_cast<float>(v);
            return;
        }
        lua_pop(state, 1);
    };

    auto read_bool = [&](const char* key, bool& target) {
        lua_pushstring(state, key);
        lua_rawget(state, abs_idx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "plot drag option '%s' must be a boolean", key);
            }
            target = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);
    };

    read_pos_float("thickness", opts.thickness);
    read_pos_float("size", opts.size);
    read_bool("no_fit", opts.no_fit);
    read_bool("no_inputs", opts.no_inputs);
    read_bool("delayed", opts.delayed);
    return opts;
}

UiHeatmapOptions parse_heatmap_opts(lua_State* state, int idx) {
    UiHeatmapOptions opts;
    if (lua_isnoneornil(state, idx))
        return opts;
    luaL_checktype(state, idx, LUA_TTABLE);
    const int abs_idx = lua_absindex(state, idx);

    lua_pushstring(state, "colormap");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "plot.heatmap option 'colormap' must be a string");
        }
        std::size_t clen = 0;
        const char* cs = lua_tolstring(state, -1, &clen);
        opts.colormap.assign(cs, clen);
    }
    lua_pop(state, 1);

    if (lookup_ui_colormap_lut(opts.colormap) == nullptr)
        luaL_error(state, "unknown colormap '%s'", opts.colormap.c_str());

    auto read_double = [&](const char* key, double& target) {
        lua_pushstring(state, key);
        lua_rawget(state, abs_idx);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(v))
                luaL_error(state, "plot.heatmap option '%s' must be a finite number", key);
            target = v;
            return;
        }
        lua_pop(state, 1);
    };

    auto read_opt_double = [&](const char* key, std::optional<double>& target) {
        lua_pushstring(state, key);
        lua_rawget(state, abs_idx);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(v))
                luaL_error(state, "plot.heatmap option '%s' must be a finite number", key);
            target = v;
            return;
        }
        lua_pop(state, 1);
    };

    read_double("scale_min", opts.scale_min);
    read_double("scale_max", opts.scale_max);
    read_opt_double("x_min", opts.x_min);
    read_opt_double("x_max", opts.x_max);
    read_opt_double("y_min", opts.y_min);
    read_opt_double("y_max", opts.y_max);

    lua_pushstring(state, "label_format");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "plot.heatmap option 'label_format' must be a string");
        }
        std::size_t flen = 0;
        const char* fs = lua_tolstring(state, -1, &flen);
        const std::string_view fv(fs, flen);
        if (!fv.empty() && !validate_ui_numeric_format(fv)) {
            lua_pop(state, 1);
            luaL_error(state, "plot.heatmap label_format must be a simple float format such as '%%.2f'");
        }
        opts.label_format.assign(fv.data(), fv.size());
    }
    lua_pop(state, 1);

    lua_pushstring(state, "col_major");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "plot.heatmap option 'col_major' must be a boolean");
        }
        opts.col_major = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    return opts;
}

int l_plot_heatmap(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);

    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    luaL_checktype(state, 2, LUA_TTABLE);

    int rows = 0;
    int cols = 0;
    int values_idx = 2;
    int opts_idx = 3;
    bool pushed_values = false;

    if (lua_type(state, 3) == LUA_TNUMBER) {
        // Array overload: plot.heatmap(label, values, rows, cols, opts?)
        rows = check_pos_int(state, luaL_checknumber(state, 3), "plot.heatmap rows");
        cols = check_pos_int(state, luaL_checknumber(state, 4), "plot.heatmap cols");
        values_idx = 2;
        opts_idx = 5;
    } else {
        // TensorData overload: plot.heatmap(label, tensor, opts?)
        lua_pushstring(state, "shape");
        lua_rawget(state, 2);
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "plot.heatmap tensor must have a 'shape' table");
        }
        const int shape_idx = lua_absindex(state, -1);
        const int ndim = lua_objlen(state, shape_idx);
        if (ndim != 2 && ndim != 3) {
            lua_pop(state, 1);
            luaL_error(
                state,
                "plot.heatmap tensor shape must be 2-D {rows, cols} or 3-D {1, rows, cols} / {rows, cols, 1}");
        }
        int dims[3] = {0, 0, 0};
        for (int i = 0; i < ndim; ++i) {
            lua_rawgeti(state, shape_idx, i + 1);
            int isnum = 0;
            const double dv = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum) {
                lua_pop(state, 1);
                luaL_error(state, "plot.heatmap tensor shape dimension %d must be a positive integer", i + 1);
            }
            dims[i] = check_pos_int(state, dv, "plot.heatmap tensor shape dimension");
        }
        lua_pop(state, 1);

        if (ndim == 2) {
            rows = dims[0];
            cols = dims[1];
        } else if (dims[0] == 1) {
            rows = dims[1];
            cols = dims[2];
        } else if (dims[2] == 1) {
            rows = dims[0];
            cols = dims[1];
        } else {
            luaL_error(
                state,
                "plot.heatmap 3-D tensor shape must be {1, rows, cols} or {rows, cols, 1}");
        }

        lua_pushstring(state, "values");
        lua_rawget(state, 2);
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "plot.heatmap tensor must have a 'values' table");
        }
        values_idx = lua_absindex(state, -1);
        pushed_values = true;
        opts_idx = 3;
    }

    UiHeatmapOptions opts = parse_heatmap_opts(state, opts_idx);

    const std::size_t urows = static_cast<std::size_t>(rows);
    const std::size_t ucols = static_cast<std::size_t>(cols);
    const std::size_t cells =
        (ucols != 0 && urows > std::numeric_limits<std::size_t>::max() / ucols)
            ? std::numeric_limits<std::size_t>::max()
            : (urows * ucols);

    self->consume_heatmap_cells(state, cells);
    self->consume_plot_points(state, cells);

    const int avail = lua_objlen(state, values_idx);
    if (avail < 0 || static_cast<std::size_t>(avail) < cells) {
        luaL_error(
            state,
            "plot.heatmap values array must contain at least %zu elements (got %d)",
            cells,
            avail);
    }

    std::vector<double> values;
    read_number_array(state, values_idx, cells, values, "plot.heatmap values");
    if (pushed_values)
        lua_pop(state, 1);

    const double x_min = opts.x_min.value_or(0.0);
    const double x_max = opts.x_max.value_or(static_cast<double>(cols));
    const double y_min = opts.y_min.value_or(0.0);
    const double y_max = opts.y_max.value_or(static_cast<double>(rows));
    opts.x_min = x_min;
    opts.x_max = x_max;
    opts.y_min = y_min;
    opts.y_max = y_max;

    const std::string_view label_sv(label, len);
    if (!self->plot_open) {
        self->consume_widget(state);
        UiPlotOptions default_opts;
        default_opts.x_min = x_min;
        default_opts.x_max = x_max;
        default_opts.y_min = y_min;
        default_opts.y_max = y_max;
        if (self->active_backend->plot_begin(label_sv, default_opts)) {
            self->active_backend->plot_heatmap(label_sv, values.data(), rows, cols, opts);
            self->active_backend->plot_finish();
        }
    } else {
        self->active_backend->plot_heatmap(label_sv, values.data(), rows, cols, opts);
    }
    return 0;
}

int l_plot_hovered(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const bool hovered = self->plot_open ? self->active_backend->plot_hovered() : false;
    lua_pushboolean(state, hovered ? 1 : 0);
    return 1;
}

int l_plot_mouse_pos(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const std::pair<double, double> pos =
        self->plot_open ? self->active_backend->plot_mouse_pos() : std::pair<double, double>{0.0, 0.0};
    lua_pushnumber(state, pos.first);
    lua_pushnumber(state, pos.second);
    return 2;
}

int l_plot_clicked(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const int btn = parse_plot_mouse_button(state, 1);
    const std::tuple<bool, double, double> res = self->plot_open
        ? self->active_backend->plot_clicked(btn)
        : std::tuple<bool, double, double>{false, 0.0, 0.0};
    lua_pushboolean(state, std::get<0>(res) ? 1 : 0);
    lua_pushnumber(state, std::get<1>(res));
    lua_pushnumber(state, std::get<2>(res));
    return 3;
}

int l_plot_double_clicked(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const int btn = parse_plot_mouse_button(state, 1);
    const std::tuple<bool, double, double> res = self->plot_open
        ? self->active_backend->plot_double_clicked(btn)
        : std::tuple<bool, double, double>{false, 0.0, 0.0};
    lua_pushboolean(state, std::get<0>(res) ? 1 : 0);
    lua_pushnumber(state, std::get<1>(res));
    lua_pushnumber(state, std::get<2>(res));
    return 3;
}

int l_plot_drag_line_x(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    if (!self->plot_open)
        luaL_error(state, "plot.drag_line_x must be called inside plot.begin/plot.finish");
    self->consume_widget(state);

    const int id = parse_plot_drag_id(state, 1);
    const double x = check_finite_number(state, 2, "plot drag_line_x coordinate");
    const UiPlotDragOptions opts = parse_plot_drag_opts(state, 3);

    const auto [next_x, changed] = self->active_backend->plot_drag_line_x(id, x, opts);
    lua_pushnumber(state, next_x);
    lua_pushboolean(state, changed ? 1 : 0);
    return 2;
}

int l_plot_drag_line_y(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    if (!self->plot_open)
        luaL_error(state, "plot.drag_line_y must be called inside plot.begin/plot.finish");
    self->consume_widget(state);

    const int id = parse_plot_drag_id(state, 1);
    const double y = check_finite_number(state, 2, "plot drag_line_y coordinate");
    const UiPlotDragOptions opts = parse_plot_drag_opts(state, 3);

    const auto [next_y, changed] = self->active_backend->plot_drag_line_y(id, y, opts);
    lua_pushnumber(state, next_y);
    lua_pushboolean(state, changed ? 1 : 0);
    return 2;
}

int l_plot_drag_point(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    if (!self->plot_open)
        luaL_error(state, "plot.drag_point must be called inside plot.begin/plot.finish");
    self->consume_widget(state);

    const int id = parse_plot_drag_id(state, 1);
    const double x = check_finite_number(state, 2, "plot drag_point x");
    const double y = check_finite_number(state, 3, "plot drag_point y");
    const UiPlotDragOptions opts = parse_plot_drag_opts(state, 4);

    const auto [next_x, next_y, changed] = self->active_backend->plot_drag_point(id, x, y, opts);
    lua_pushnumber(state, next_x);
    lua_pushnumber(state, next_y);
    lua_pushboolean(state, changed ? 1 : 0);
    return 3;
}

int l_plot_drag_rect(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    if (!self->plot_open)
        luaL_error(state, "plot.drag_rect must be called inside plot.begin/plot.finish");
    self->consume_widget(state);

    const int id = parse_plot_drag_id(state, 1);
    const double x1 = check_finite_number(state, 2, "plot drag_rect x1");
    const double y1 = check_finite_number(state, 3, "plot drag_rect y1");
    const double x2 = check_finite_number(state, 4, "plot drag_rect x2");
    const double y2 = check_finite_number(state, 5, "plot drag_rect y2");
    const UiPlotDragOptions opts = parse_plot_drag_opts(state, 6);

    const auto [nx1, ny1, nx2, ny2, changed] =
        self->active_backend->plot_drag_rect(id, x1, y1, x2, y2, opts);
    lua_pushnumber(state, nx1);
    lua_pushnumber(state, ny1);
    lua_pushnumber(state, nx2);
    lua_pushnumber(state, ny2);
    lua_pushboolean(state, changed ? 1 : 0);
    return 5;
}

int l_plot_plot_to_pixels(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const double x = check_finite_number(state, 1, "plot plot_to_pixels x");
    const double y = check_finite_number(state, 2, "plot plot_to_pixels y");
    const std::pair<float, float> px = self->plot_open
        ? self->active_backend->plot_to_pixels(x, y)
        : std::pair<float, float>{0.0f, 0.0f};
    lua_pushnumber(state, static_cast<double>(px.first));
    lua_pushnumber(state, static_cast<double>(px.second));
    return 2;
}

int l_plot_pixels_to_plot(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const float px = static_cast<float>(check_finite_number(state, 1, "plot pixels_to_plot px"));
    const float py = static_cast<float>(check_finite_number(state, 2, "plot pixels_to_plot py"));
    const std::pair<double, double> pt = self->plot_open
        ? self->active_backend->pixels_to_plot(px, py)
        : std::pair<double, double>{0.0, 0.0};
    lua_pushnumber(state, pt.first);
    lua_pushnumber(state, pt.second);
    return 2;
}

int l_plot_limits(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const UiPlotLimits lim = self->plot_open ? self->active_backend->plot_limits() : UiPlotLimits{};

    lua_createtable(state, 0, 4);
    lua_pushnumber(state, lim.x_min);
    lua_setfield(state, -2, "x_min");
    lua_pushnumber(state, lim.x_max);
    lua_setfield(state, -2, "x_max");
    lua_pushnumber(state, lim.y_min);
    lua_setfield(state, -2, "y_min");
    lua_pushnumber(state, lim.y_max);
    lua_setfield(state, -2, "y_max");
    lua_setreadonly(state, -1, 1);
    return 1;
}

void require_plot_draw(lua_State* state, UiVm::Impl* self, const char* fn_name) {
    self->require_frame(state);
    if (!self->plot_open)
        luaL_error(state, "plot.%s must be called inside plot.begin/plot.finish", fn_name);
    self->consume_canvas_primitives(state, 1);
}

int l_plot_draw_line(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_plot_draw(state, self, "draw_line");

    const float x1 = static_cast<float>(check_finite_number(state, 1, "plot draw_line x1"));
    const float y1 = static_cast<float>(check_finite_number(state, 2, "plot draw_line y1"));
    const float x2 = static_cast<float>(check_finite_number(state, 3, "plot draw_line x2"));
    const float y2 = static_cast<float>(check_finite_number(state, 4, "plot draw_line y2"));
    const std::uint32_t color = check_color_u32(state, 5);
    const float thickness =
        std::max(0.0f, static_cast<float>(opt_finite_number(state, 6, 1.0, "plot draw_line thickness")));

    self->active_backend->plot_draw_line(x1, y1, x2, y2, color, thickness);
    return 0;
}

int l_plot_draw_rect(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_plot_draw(state, self, "draw_rect");

    const float x = static_cast<float>(check_finite_number(state, 1, "plot draw_rect x"));
    const float y = static_cast<float>(check_finite_number(state, 2, "plot draw_rect y"));
    const float w = static_cast<float>(check_finite_number(state, 3, "plot draw_rect w"));
    const float h = static_cast<float>(check_finite_number(state, 4, "plot draw_rect h"));
    const std::uint32_t color = check_color_u32(state, 5);
    const float thickness =
        std::max(0.0f, static_cast<float>(opt_finite_number(state, 6, 1.0, "plot draw_rect thickness")));

    self->active_backend->plot_draw_rect(x, y, w, h, color, thickness);
    return 0;
}

int l_plot_draw_rect_filled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_plot_draw(state, self, "draw_rect_filled");

    const float x = static_cast<float>(check_finite_number(state, 1, "plot draw_rect_filled x"));
    const float y = static_cast<float>(check_finite_number(state, 2, "plot draw_rect_filled y"));
    const float w = static_cast<float>(check_finite_number(state, 3, "plot draw_rect_filled w"));
    const float h = static_cast<float>(check_finite_number(state, 4, "plot draw_rect_filled h"));
    const std::uint32_t color = check_color_u32(state, 5);

    self->active_backend->plot_draw_rect_filled(x, y, w, h, color);
    return 0;
}

int l_plot_draw_circle(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_plot_draw(state, self, "draw_circle");

    const float cx = static_cast<float>(check_finite_number(state, 1, "plot draw_circle cx"));
    const float cy = static_cast<float>(check_finite_number(state, 2, "plot draw_circle cy"));
    const float r = static_cast<float>(check_finite_number(state, 3, "plot draw_circle r"));
    const std::uint32_t color = check_color_u32(state, 4);
    const float thickness =
        std::max(0.0f, static_cast<float>(opt_finite_number(state, 5, 1.0, "plot draw_circle thickness")));

    self->active_backend->plot_draw_circle(cx, cy, r, color, thickness);
    return 0;
}

int l_plot_draw_circle_filled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_plot_draw(state, self, "draw_circle_filled");

    const float cx = static_cast<float>(check_finite_number(state, 1, "plot draw_circle_filled cx"));
    const float cy = static_cast<float>(check_finite_number(state, 2, "plot draw_circle_filled cy"));
    const float r = static_cast<float>(check_finite_number(state, 3, "plot draw_circle_filled r"));
    const std::uint32_t color = check_color_u32(state, 4);

    self->active_backend->plot_draw_circle_filled(cx, cy, r, color);
    return 0;
}

int l_plot_draw_text(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_plot_draw(state, self, "draw_text");

    const float x = static_cast<float>(check_finite_number(state, 1, "plot draw_text x"));
    const float y = static_cast<float>(check_finite_number(state, 2, "plot draw_text y"));
    std::size_t len = 0;
    const char* text = luaL_checklstring(state, 3, &len);
    const std::uint32_t color = check_color_u32(state, 4);

    bool mono = false;
    if (!lua_isnoneornil(state, 5)) {
        luaL_checktype(state, 5, LUA_TBOOLEAN);
        mono = (lua_toboolean(state, 5) != 0);
    }

    self->active_backend->plot_draw_text(x, y, std::string_view(text, len), color, mono);
    return 0;
}

int l_plot_finish(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    if (self->plot_open) {
        self->active_backend->plot_finish();
        self->plot_open = false;
    }
    return 0;
}

// ---- canvas module ---------------------------------------------------------

void require_canvas_outside_plot(lua_State* state, UiVm::Impl* self) {
    if (self->plot_open)
        luaL_error(state, "canvas cannot be used inside plot.begin/plot.finish; use plot interaction tools");
}

void require_canvas_draw(lua_State* state, UiVm::Impl* self) {
    self->require_frame(state);
    require_canvas_outside_plot(state, self);
    if (!self->canvas_reserved)
        luaL_error(state, "canvas.reserve must be called before drawing on canvas");
    self->consume_canvas_primitives(state, 1);
}

int l_canvas_reserve(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    require_canvas_outside_plot(state, self);
    self->consume_widget(state);

    std::size_t len = 0;
    const char* id = luaL_checklstring(state, 1, &len);
    const float w = static_cast<float>(check_finite_number(state, 2, "canvas width"));
    const float h = static_cast<float>(check_finite_number(state, 3, "canvas height"));

    const UiCanvasRect r = self->active_backend->canvas_reserve(std::string_view(id, len), w, h);
    self->canvas_reserved = true;

    lua_createtable(state, 0, 4);
    lua_pushnumber(state, static_cast<double>(r.x));
    lua_setfield(state, -2, "x");
    lua_pushnumber(state, static_cast<double>(r.y));
    lua_setfield(state, -2, "y");
    lua_pushnumber(state, static_cast<double>(r.w));
    lua_setfield(state, -2, "w");
    lua_pushnumber(state, static_cast<double>(r.h));
    lua_setfield(state, -2, "h");
    lua_setreadonly(state, -1, 1);

    push_canvas_input_table(state, self->active_backend->canvas_input(), /*include_tex=*/false);
    return 2;
}

int l_canvas_input(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    require_canvas_outside_plot(state, self);
    if (!self->canvas_reserved)
        luaL_error(state, "canvas.reserve must be called before canvas.input");

    push_canvas_input_table(state, self->active_backend->canvas_input(), /*include_tex=*/false);
    return 1;
}

int l_canvas_line(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const float x1 = static_cast<float>(check_finite_number(state, 1, "canvas line x1"));
    const float y1 = static_cast<float>(check_finite_number(state, 2, "canvas line y1"));
    const float x2 = static_cast<float>(check_finite_number(state, 3, "canvas line x2"));
    const float y2 = static_cast<float>(check_finite_number(state, 4, "canvas line y2"));
    const std::uint32_t color = check_color_u32(state, 5);
    const float thickness =
        std::max(0.0f, static_cast<float>(opt_finite_number(state, 6, 1.0, "canvas line thickness")));

    self->active_backend->canvas_line(x1, y1, x2, y2, color, thickness);
    return 0;
}

int l_canvas_rect(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const float x = static_cast<float>(check_finite_number(state, 1, "canvas rect x"));
    const float y = static_cast<float>(check_finite_number(state, 2, "canvas rect y"));
    const float w = static_cast<float>(check_finite_number(state, 3, "canvas rect w"));
    const float h = static_cast<float>(check_finite_number(state, 4, "canvas rect h"));
    const std::uint32_t color = check_color_u32(state, 5);
    const float thickness =
        std::max(0.0f, static_cast<float>(opt_finite_number(state, 6, 1.0, "canvas rect thickness")));

    self->active_backend->canvas_rect(x, y, w, h, color, thickness);
    return 0;
}

int l_canvas_rect_filled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const float x = static_cast<float>(check_finite_number(state, 1, "canvas rect_filled x"));
    const float y = static_cast<float>(check_finite_number(state, 2, "canvas rect_filled y"));
    const float w = static_cast<float>(check_finite_number(state, 3, "canvas rect_filled w"));
    const float h = static_cast<float>(check_finite_number(state, 4, "canvas rect_filled h"));
    const std::uint32_t color = check_color_u32(state, 5);

    self->active_backend->canvas_rect_filled(x, y, w, h, color);
    return 0;
}

int l_canvas_circle(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const float cx = static_cast<float>(check_finite_number(state, 1, "canvas circle cx"));
    const float cy = static_cast<float>(check_finite_number(state, 2, "canvas circle cy"));
    const float r = static_cast<float>(check_finite_number(state, 3, "canvas circle r"));
    const std::uint32_t color = check_color_u32(state, 4);
    const float thickness =
        std::max(0.0f, static_cast<float>(opt_finite_number(state, 5, 1.0, "canvas circle thickness")));

    self->active_backend->canvas_circle(cx, cy, r, color, thickness);
    return 0;
}

int l_canvas_circle_filled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const float cx = static_cast<float>(check_finite_number(state, 1, "canvas circle_filled cx"));
    const float cy = static_cast<float>(check_finite_number(state, 2, "canvas circle_filled cy"));
    const float r = static_cast<float>(check_finite_number(state, 3, "canvas circle_filled r"));
    const std::uint32_t color = check_color_u32(state, 4);

    self->active_backend->canvas_circle_filled(cx, cy, r, color);
    return 0;
}

int l_canvas_polyline(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    luaL_checktype(state, 1, LUA_TTABLE);
    const std::uint32_t color = check_color_u32(state, 2);

    bool closed = false;
    if (!lua_isnoneornil(state, 3)) {
        luaL_checktype(state, 3, LUA_TBOOLEAN);
        closed = (lua_toboolean(state, 3) != 0);
    }

    const float thickness =
        std::max(0.0f, static_cast<float>(opt_finite_number(state, 4, 1.0, "canvas polyline thickness")));

    const int n = lua_objlen(state, 1);
    if (n <= 0) {
        self->active_backend->canvas_polyline(nullptr, 0, color, closed, thickness);
        return 0;
    }

    lua_rawgeti(state, 1, 1);
    const int elem1_type = lua_type(state, -1);
    lua_pop(state, 1);

    std::vector<std::pair<float, float>> pts;
    if (elem1_type == LUA_TTABLE) {
        const std::size_t pair_count = static_cast<std::size_t>(n);
        self->consume_plot_points(state, pair_count);
        pts.reserve(pair_count);
        for (int i = 1; i <= n; ++i) {
            lua_rawgeti(state, 1, i);
            if (!lua_istable(state, -1)) {
                lua_pop(state, 1);
                luaL_error(state, "canvas polyline point %d must be a {x, y} table", i);
            }
            lua_rawgeti(state, -1, 1);
            int isnum_x = 0;
            const double x = lua_tonumberx(state, -1, &isnum_x);
            lua_pop(state, 1);

            lua_rawgeti(state, -1, 2);
            int isnum_y = 0;
            const double y = lua_tonumberx(state, -1, &isnum_y);
            lua_pop(state, 1);

            lua_pop(state, 1);
            if (!isnum_x || !std::isfinite(x) || !isnum_y || !std::isfinite(y))
                luaL_error(state, "canvas polyline point %d coordinates must be finite numbers", i);
            pts.emplace_back(static_cast<float>(x), static_cast<float>(y));
        }
    } else if (elem1_type == LUA_TNUMBER) {
        const std::size_t pair_count = static_cast<std::size_t>(n / 2);
        self->consume_plot_points(state, pair_count);
        pts.reserve(pair_count);
        for (std::size_t k = 0; k < pair_count; ++k) {
            const int ix = static_cast<int>(2 * k + 1);
            const int iy = static_cast<int>(2 * k + 2);

            lua_rawgeti(state, 1, ix);
            int isnum_x = 0;
            const double x = lua_tonumberx(state, -1, &isnum_x);
            lua_pop(state, 1);

            lua_rawgeti(state, 1, iy);
            int isnum_y = 0;
            const double y = lua_tonumberx(state, -1, &isnum_y);
            lua_pop(state, 1);

            if (!isnum_x || !std::isfinite(x) || !isnum_y || !std::isfinite(y))
                luaL_error(state, "canvas polyline coordinates must be finite numbers");
            pts.emplace_back(static_cast<float>(x), static_cast<float>(y));
        }
    } else {
        luaL_error(state, "canvas polyline points must be a table of {x, y} pairs or flat numbers");
    }

    self->active_backend->canvas_polyline(pts.data(), pts.size(), color, closed, thickness);
    return 0;
}

int l_canvas_text(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const float x = static_cast<float>(check_finite_number(state, 1, "canvas text x"));
    const float y = static_cast<float>(check_finite_number(state, 2, "canvas text y"));
    std::size_t len = 0;
    const char* text = luaL_checklstring(state, 3, &len);
    const std::uint32_t color = check_color_u32(state, 4);

    bool mono = false;
    if (!lua_isnoneornil(state, 5)) {
        luaL_checktype(state, 5, LUA_TBOOLEAN);
        mono = (lua_toboolean(state, 5) != 0);
    }

    self->active_backend->canvas_text(x, y, std::string_view(text, len), color, mono);
    return 0;
}

int l_canvas_image(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const float x = static_cast<float>(check_finite_number(state, 1, "canvas image x"));
    const float y = static_cast<float>(check_finite_number(state, 2, "canvas image y"));
    const float w = static_cast<float>(check_finite_number(state, 3, "canvas image w"));
    const float h = static_cast<float>(check_finite_number(state, 4, "canvas image h"));

    DecodedUiImage img = parse_and_rasterize_ui_image(state, self, 5, "canvas.image");
    self->active_backend->canvas_image(
        x,
        y,
        w,
        h,
        img.width,
        img.height,
        img.rgba.data(),
        img.opts.border);
    return 0;
}

// ---- theme module ----------------------------------------------------------

int l_theme_colormap(lua_State* state) {
    std::size_t len = 0;
    const char* name = luaL_checklstring(state, 1, &len);
    const double t = luaL_checknumber(state, 2);

    UiVm::Impl* self = UiVm::Impl::from_state(state);
    std::uint32_t rgba = 0;
    const std::string_view name_sv(name, len);
    const bool ok = (self && self->active_backend)
        ? self->active_backend->theme_colormap(name_sv, t, &rgba)
        : evaluate_ui_colormap(name_sv, t, &rgba);
    if (!ok) {
        const std::string bad_name(name_sv);
        luaL_error(state, "unknown colormap '%s'", bad_name.c_str());
    }

    lua_pushnumber(state, static_cast<double>(rgba));
    return 1;
}

int l_theme_rgba(lua_State* state) {
    const double r = check_finite_number(state, 1, "rgba r");
    const double g = check_finite_number(state, 2, "rgba g");
    const double b = check_finite_number(state, 3, "rgba b");
    const double a = opt_finite_number(state, 4, 255.0, "rgba a");

    const std::uint32_t packed =
        clamp_u8(r) |
        (clamp_u8(g) << 8) |
        (clamp_u8(b) << 16) |
        (clamp_u8(a) << 24);
    lua_pushnumber(state, static_cast<double>(packed));
    return 1;
}

int l_theme_with_alpha(lua_State* state) {
    const std::uint32_t c = check_color_u32(state, 1);
    const double alpha = check_finite_number(state, 2, "alpha");
    const std::uint32_t a = clamp_u8(alpha);
    const std::uint32_t out = (c & 0x00ffffffu) | (a << 24);
    lua_pushnumber(state, static_cast<double>(out));
    return 1;
}

int l_theme_index(lua_State* state) {
    if (lua_type(state, 2) != LUA_TSTRING) {
        lua_pushnil(state);
        return 1;
    }

    std::size_t len = 0;
    const char* key_ptr = lua_tolstring(state, 2, &len);
    const std::string_view key(key_ptr, len);

    if (key == "colormap") {
        lua_pushvalue(state, lua_upvalueindex(1));
        return 1;
    }
    if (key == "rgba") {
        lua_pushvalue(state, lua_upvalueindex(2));
        return 1;
    }
    if (key == "with_alpha") {
        lua_pushvalue(state, lua_upvalueindex(3));
        return 1;
    }

    UiVm::Impl* self = UiVm::Impl::from_state(state);
    const UiThemeTokens tok =
        (self && self->active_backend) ? self->active_backend->theme_tokens() : UiThemeTokens{};

    if (key == "ground") { lua_pushnumber(state, static_cast<double>(tok.ground)); return 1; }
    if (key == "deep") { lua_pushnumber(state, static_cast<double>(tok.deep)); return 1; }
    if (key == "plate") { lua_pushnumber(state, static_cast<double>(tok.plate)); return 1; }
    if (key == "plate_hover") { lua_pushnumber(state, static_cast<double>(tok.plate_hover)); return 1; }
    if (key == "rule") { lua_pushnumber(state, static_cast<double>(tok.rule)); return 1; }
    if (key == "rule_faint") { lua_pushnumber(state, static_cast<double>(tok.rule_faint)); return 1; }
    if (key == "text") { lua_pushnumber(state, static_cast<double>(tok.text)); return 1; }
    if (key == "secondary") { lua_pushnumber(state, static_cast<double>(tok.secondary)); return 1; }
    if (key == "faint") { lua_pushnumber(state, static_cast<double>(tok.faint)); return 1; }
    if (key == "accent") { lua_pushnumber(state, static_cast<double>(tok.accent)); return 1; }
    if (key == "line") { lua_pushnumber(state, static_cast<double>(tok.line)); return 1; }
    if (key == "flat_point") { lua_pushnumber(state, static_cast<double>(tok.flat_point)); return 1; }
    if (key == "warning") { lua_pushnumber(state, static_cast<double>(tok.warning)); return 1; }
    if (key == "status_error") { lua_pushnumber(state, static_cast<double>(tok.status_error)); return 1; }
    if (key == "error_text") { lua_pushnumber(state, static_cast<double>(tok.error_text)); return 1; }
    if (key == "status_run") { lua_pushnumber(state, static_cast<double>(tok.status_run)); return 1; }
    if (key == "status_wait") { lua_pushnumber(state, static_cast<double>(tok.status_wait)); return 1; }

    if (key == "ui_size") { lua_pushnumber(state, static_cast<double>(tok.ui_size)); return 1; }
    if (key == "small_size") { lua_pushnumber(state, static_cast<double>(tok.small_size)); return 1; }
    if (key == "mono_size") { lua_pushnumber(state, static_cast<double>(tok.mono_size)); return 1; }
    if (key == "text_scale") { lua_pushnumber(state, static_cast<double>(tok.text_scale)); return 1; }
    if (key == "row_height") { lua_pushnumber(state, static_cast<double>(tok.row_height)); return 1; }
    if (key == "pad") { lua_pushnumber(state, static_cast<double>(tok.pad)); return 1; }
    if (key == "gap") { lua_pushnumber(state, static_cast<double>(tok.gap)); return 1; }

    lua_pushnil(state);
    return 1;
}

}  // namespace

void register_plot_canvas_theme_modules(lua_State* L) {
    static const luaL_Reg kPlotFuncs[] = {
        {"begin", &l_plot_begin},
        {"line", &l_plot_line},
        {"scatter", &l_plot_scatter},
        {"bars", &l_plot_bars},
        {"shaded", &l_plot_shaded},
        {"vline", &l_plot_vline},
        {"hline", &l_plot_hline},
        {"heatmap", &l_plot_heatmap},
        {"hovered", &l_plot_hovered},
        {"mouse_pos", &l_plot_mouse_pos},
        {"clicked", &l_plot_clicked},
        {"double_clicked", &l_plot_double_clicked},
        {"drag_line_x", &l_plot_drag_line_x},
        {"drag_line_y", &l_plot_drag_line_y},
        {"drag_point", &l_plot_drag_point},
        {"drag_rect", &l_plot_drag_rect},
        {"plot_to_pixels", &l_plot_plot_to_pixels},
        {"pixels_to_plot", &l_plot_pixels_to_plot},
        {"limits", &l_plot_limits},
        {"draw_line", &l_plot_draw_line},
        {"draw_rect", &l_plot_draw_rect},
        {"draw_rect_filled", &l_plot_draw_rect_filled},
        {"draw_circle", &l_plot_draw_circle},
        {"draw_circle_filled", &l_plot_draw_circle_filled},
        {"draw_text", &l_plot_draw_text},
        {"finish", &l_plot_finish},
        {nullptr, nullptr},
    };
    static const luaL_Reg kCanvasFuncs[] = {
        {"reserve", &l_canvas_reserve},
        {"input", &l_canvas_input},
        {"line", &l_canvas_line},
        {"rect", &l_canvas_rect},
        {"rect_filled", &l_canvas_rect_filled},
        {"circle", &l_canvas_circle},
        {"circle_filled", &l_canvas_circle_filled},
        {"polyline", &l_canvas_polyline},
        {"text", &l_canvas_text},
        {"image", &l_canvas_image},
        {nullptr, nullptr},
    };

    register_table_funcs(L, "plot", kPlotFuncs);
    register_table_funcs(L, "canvas", kCanvasFuncs);

    lua_newtable(L);
    lua_newtable(L);
    lua_pushcfunction(L, &l_theme_colormap, "theme.colormap");
    lua_pushcfunction(L, &l_theme_rgba, "theme.rgba");
    lua_pushcfunction(L, &l_theme_with_alpha, "theme.with_alpha");
    lua_pushcclosure(L, &l_theme_index, "theme.__index", 3);
    lua_setfield(L, -2, "__index");
    lua_pushstring(L, "locked");
    lua_setfield(L, -2, "__metatable");
    lua_setreadonly(L, -1, 1);
    lua_setmetatable(L, -2);
    lua_setreadonly(L, -1, 1);
    lua_setglobal(L, "theme");
}

}  // namespace caliper_ui
