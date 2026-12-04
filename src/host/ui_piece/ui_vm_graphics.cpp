#include "ui_piece/ui_clock.h"
#include "ui_piece/ui_vm_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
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
    if (!std::isfinite(v)) {
        if (UiVm::Impl* self = UiVm::Impl::from_state(state))
            self->record_nan_source(what);
        luaL_error(state, "%s must be a finite number", what);
    }
    return v;
}

double opt_finite_number(lua_State* state, int idx, double def, const char* what) {
    if (lua_isnoneornil(state, idx))
        return def;
    return check_finite_number(state, idx, what);
}

bool is_finite_float_double(double v) {
    if (!std::isfinite(v))
        return false;
    constexpr double kMaxFloat = static_cast<double>(std::numeric_limits<float>::max());
    if (std::fabs(v) > kMaxFloat)
        return false;
    return std::isfinite(static_cast<float>(v));
}

float check_finite_float(lua_State* state, int idx, const char* what) {
    const double v = luaL_checknumber(state, idx);
    if (!is_finite_float_double(v)) {
        if (UiVm::Impl* self = UiVm::Impl::from_state(state))
            self->record_nan_source(what);
        luaL_error(state, "%s must be a finite number in 32-bit float range", what);
    }
    return static_cast<float>(v);
}

float opt_finite_float(lua_State* state, int idx, float def, const char* what) {
    if (lua_isnoneornil(state, idx))
        return def;
    return check_finite_float(state, idx, what);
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

UiMarkKey check_mark_key_at(lua_State* state, int idx, const char* what) {
    const int abs_idx = lua_absindex(state, idx);
    const int kt = lua_type(state, abs_idx);
    if (kt == LUA_TNUMBER) {
        const double v = lua_tonumber(state, abs_idx);
        if (!std::isfinite(v))
            luaL_error(state, "%s must be a finite number or string", what);
        return UiMarkKey::from_number(v);
    }
    if (kt == LUA_TSTRING) {
        std::size_t klen = 0;
        const char* ks = lua_tolstring(state, abs_idx, &klen);
        if (klen > limits::kInputTextBytesMax)
            luaL_error(state, "%s string exceeds maximum byte length", what);
        return UiMarkKey::from_string(std::string(ks, klen));
    }
    luaL_error(state, "%s must be a finite number or string", what);
    return UiMarkKey{};
}

void read_opt_key_space_field(
    lua_State* state,
    int abs_idx,
    const char* field,
    const char* what,
    std::optional<std::string>& out) {
    lua_pushstring(state, field);
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "%s must be a string", what);
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        if (slen > limits::kInputTextBytesMax) {
            lua_pop(state, 1);
            luaL_error(state, "%s exceeds maximum byte length", what);
        }
        out = std::string(s, slen);
    }
    lua_pop(state, 1);
}

void push_mark_key(lua_State* state, const UiMarkKey& key) {
    if (key.is_string)
        lua_pushlstring(state, key.text.data(), key.text.size());
    else
        lua_pushnumber(state, key.number);
}

void register_mark_surface_px(
    UiVm::Impl* self,
    const UiMarkKey& key,
    std::string_view key_space,
    float px,
    float py) {
    if (!self || !self->has_active_vector_surface())
        return;
    if (!std::isfinite(px) || !std::isfinite(py))
        return;
    const std::string scope_key = self->active_surface_scope_key();
    if (scope_key.empty())
        return;
    UiRegisteredMark mark;
    mark.key = key;
    mark.px = px;
    mark.py = py;
    mark.key_space = self->resolve_key_space(key_space, "default");
    self->gestures.add_mark(scope_key, std::move(mark));
}

void register_mark_local_px(
    UiVm::Impl* self,
    const std::optional<UiMarkKey>& key,
    std::string_view key_space,
    float lx,
    float ly) {
    if (!key.has_value() || !self || !self->has_active_vector_surface() || !self->active_backend)
        return;
    const auto [spx, spy] = self->active_backend->canvas_to_surface_pixels(lx, ly);
    register_mark_surface_px(self, *key, key_space, spx, spy);
}

void register_mark_local_px(
    UiVm::Impl* self,
    const std::optional<UiPickKey>& key,
    std::string_view key_space,
    float lx,
    float ly) {
    if (!key.has_value())
        return;
    const UiMarkKey mark_key = key->is_string()
        ? UiMarkKey::from_string(key->str_value)
        : UiMarkKey::from_number(key->num_value);
    register_mark_local_px(self, std::optional<UiMarkKey>{mark_key}, key_space, lx, ly);
}

void register_plot_series_marks(
    UiVm::Impl* self,
    const std::vector<double>& xs,
    const std::vector<double>& ys,
    std::size_t count,
    const UiPlotSpec& style) {
    if (!self || !self->plot_open || !self->active_backend || count == 0)
        return;
    if (!style.keys.empty()) {
        const std::size_t n = std::min(count, style.keys.size());
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(xs[i]) || !std::isfinite(ys[i]))
                continue;
            const auto [px, py] = self->active_backend->plot_to_local_pixels(xs[i], ys[i]);
            register_mark_surface_px(self, style.keys[i].is_string() ? UiMarkKey::from_string(style.keys[i].str_value) : UiMarkKey::from_number(style.keys[i].num_value), style.key_space, px, py);
        }
    } else if (style.key.has_value()) {
        double sum_x = 0.0;
        double sum_y = 0.0;
        std::size_t valid = 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(xs[i]) || !std::isfinite(ys[i]))
                continue;
            sum_x += xs[i];
            sum_y += ys[i];
            ++valid;
        }
        if (valid > 0) {
            const auto [px, py] = self->active_backend->plot_to_local_pixels(
                sum_x / static_cast<double>(valid),
                sum_y / static_cast<double>(valid));
            register_mark_surface_px(self, style.key->is_string() ? UiMarkKey::from_string(style.key->str_value) : UiMarkKey::from_number(style.key->num_value), style.key_space, px, py);
        }
    }
}

UiColumnRef parse_optional_column_ref(
    lua_State* state,
    int tbl,
    const char* key,
    const char* fn_name) {
    UiColumnRef out;
    lua_pushstring(state, key);
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        const int t = lua_type(state, -1);
        if (t == LUA_TNUMBER) {
            const double d = lua_tonumber(state, -1);
            lua_pop(state, 1);
            if (!std::isfinite(d) || std::floor(d) != d || d < 1.0 || d > static_cast<double>(limits::kTableColumnsMax))
                luaL_error(state, "%s '%s' column index must be an integer in 1..%zu", fn_name, key, limits::kTableColumnsMax);
            out.index_1based = static_cast<int>(d);
            return out;
        }
        if (t == LUA_TSTRING) {
            std::size_t slen = 0;
            const char* s = lua_tolstring(state, -1, &slen);
            if (slen == 0 || slen > 256) {
                lua_pop(state, 1);
                luaL_error(state, "%s '%s' column name must be 1..256 bytes", fn_name, key);
            }
            out.name.assign(s, slen);
            lua_pop(state, 1);
            return out;
        }
        lua_pop(state, 1);
        luaL_error(state, "%s '%s' must be a column name or 1-based column index", fn_name, key);
    }
    lua_pop(state, 1);
    return out;
}

bool read_source_plot_table_dims(const UiRawSource& src, std::size_t* out_rows, std::size_t* out_cols, bool allow_1d) {
    if (!out_rows || !out_cols)
        return false;
    if (src.table_rows && src.table_rows->is_array()) {
        const std::size_t rows = src.table_rows->size();
        std::size_t cols = src.column_names.size();
        if (cols == 0 && rows > 0 && (*src.table_rows)[0].is_array())
            cols = (*src.table_rows)[0].size();
        *out_rows = rows;
        *out_cols = cols;
        return rows > 0 && cols > 0;
    }
    if (!src.data || src.byte_len == 0)
        return false;
    if (src.row_stride > 0 && !src.field_offsets.empty()) {
        const std::size_t max_rows = src.byte_len / src.row_stride;
        const std::size_t shape_rows = (!src.shape.empty() && src.shape[0] > 0)
            ? static_cast<std::size_t>(src.shape[0])
            : max_rows;
        *out_rows = std::min(shape_rows, max_rows);
        *out_cols = src.field_offsets.size();
        return *out_rows > 0 && *out_cols > 0;
    }
    if (src.shape.size() == 2 && src.shape[0] > 0 && src.shape[1] > 0) {
        const std::size_t rows = static_cast<std::size_t>(src.shape[0]);
        const std::size_t cols = static_cast<std::size_t>(src.shape[1]);
        const std::size_t esz = ui_raw_dtype_size(src.dtype);
        if (esz == 0)
            return false;
        const std::size_t stride = src.row_stride > 0 ? static_cast<std::size_t>(src.row_stride) : (cols * esz);
        if (stride < cols * esz)
            return false;
        const std::size_t max_rows = src.byte_len / stride;
        *out_rows = std::min(rows, max_rows);
        *out_cols = cols;
        return *out_rows > 0 && *out_cols > 0;
    }
    if (allow_1d && src.shape.size() == 1 && src.shape[0] > 0) {
        const std::size_t rows = static_cast<std::size_t>(src.shape[0]);
        const std::size_t esz = ui_raw_dtype_size(src.dtype);
        if (esz == 0)
            return false;
        const std::size_t max_rows = src.byte_len / esz;
        *out_rows = std::min(rows, max_rows);
        *out_cols = 1;
        return *out_rows > 0;
    }
    return false;
}

bool resolve_plot_source_col(
    const UiRawSource& src,
    const UiColumnRef& ref,
    std::size_t ncols,
    std::size_t* out_idx) {
    if (!out_idx || ncols == 0)
        return false;
    if (ref.index_1based.has_value()) {
        const int idx = *ref.index_1based;
        if (idx < 1 || static_cast<std::size_t>(idx) > ncols)
            return false;
        *out_idx = static_cast<std::size_t>(idx - 1);
        return true;
    }
    if (!ref.name.empty()) {
        for (std::size_t i = 0; i < src.column_names.size() && i < ncols; ++i) {
            if (src.column_names[i] == ref.name) {
                *out_idx = i;
                return true;
            }
        }
        if (src.column_names.empty()) {
            if (ref.name == "x" && ncols >= 1) { *out_idx = 0; return true; }
            if (ref.name == "y" && ncols >= 2) { *out_idx = 1; return true; }
        }
    }
    return false;
}

double read_plot_source_cell(const UiRawSource& src, std::size_t row, std::size_t col, std::size_t ncols) {
    if (src.table_rows && src.table_rows->is_array()) {
        const nlohmann::json& r = (*src.table_rows)[row];
        if (!r.is_array() || col >= r.size())
            return std::numeric_limits<double>::quiet_NaN();
        const nlohmann::json& c = r[col];
        if (c.is_number())
            return c.get<double>();
        if (c.is_boolean())
            return c.get<bool>() ? 1.0 : 0.0;
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (!src.data)
        return std::numeric_limits<double>::quiet_NaN();
    if (src.row_stride > 0 && col < src.field_offsets.size()) {
        const UiRawDType dt = col < src.field_dtypes.size() ? src.field_dtypes[col] : src.dtype;
        const std::size_t esz = ui_raw_dtype_size(dt);
        const std::size_t off = row * static_cast<std::size_t>(src.row_stride) + src.field_offsets[col];
        if (esz == 0 || off + esz > src.byte_len)
            return std::numeric_limits<double>::quiet_NaN();
        return ui_raw_read_scalar(src.data + off, dt);
    }
    const std::size_t esz = ui_raw_dtype_size(src.dtype);
    if (esz == 0)
        return std::numeric_limits<double>::quiet_NaN();
    const std::size_t off = src.row_stride > 0
        ? (row * static_cast<std::size_t>(src.row_stride) + col * esz)
        : ((row * ncols + col) * esz);
    if (off + esz > src.byte_len)
        return std::numeric_limits<double>::quiet_NaN();
    return ui_raw_read_scalar(src.data + off, src.dtype);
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

    auto read_opt_bool = [&](const char* key, bool& target) {
        lua_pushstring(state, key);
        lua_rawget(state, abs_idx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "plot style '%s' must be a boolean", key);
            }
            target = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);
    };

    auto read_opt_str = [&](const char* key, std::string& target) {
        lua_pushstring(state, key);
        lua_rawget(state, abs_idx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TSTRING) {
                lua_pop(state, 1);
                luaL_error(state, "plot style '%s' must be a string", key);
            }
            std::size_t slen = 0;
            const char* s = lua_tolstring(state, -1, &slen);
            target.assign(s, slen);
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

    read_opt_bool("horizontal", out.horizontal);

    lua_pushstring(state, "key");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        UiPickKey pk;
        if (!parse_lua_pick_key(state, -1, &pk, "plot style 'key'")) {
            lua_pop(state, 1);
            luaL_error(state, "plot style 'key' must be a finite number or non-empty string");
        }
        out.key = std::move(pk);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "keys");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        out.keys = parse_lua_pick_keys_array(state, -1, "plot style 'keys'");
    }
    lua_pop(state, 1);

    read_opt_str("key_space", out.key_space);
    read_opt_str("source", out.source);
    out.x = parse_optional_column_ref(state, abs_idx, "x", "plot style");
    out.y = parse_optional_column_ref(state, abs_idx, "y", "plot style");
    read_opt_bool("auto_highlight", out.auto_highlight);
    read_opt_bool("selectable", out.selectable);

    return out;
}

void read_number_array(
    lua_State* state,
    int idx,
    std::size_t count,
    std::vector<double>& out,
    const char* what,
    bool require_finite = false,
    UiVm::Impl* self = nullptr,
    std::string_view nan_source = {}) {
    out.resize(count);
    bool saw_nonfinite = false;
    for (std::size_t i = 0; i < count; ++i) {
        lua_rawgeti(state, idx, static_cast<int>(i) + 1);
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (isnum && !std::isfinite(v))
            saw_nonfinite = true;
        if (!isnum || (require_finite && !std::isfinite(v))) {
            if (saw_nonfinite && self)
                self->record_nan_source(nan_source.empty() ? std::string(what) : std::string(nan_source));
            luaL_error(
                state,
                require_finite ? "%s element %d must be a finite number" : "%s element %d must be a number",
                what,
                static_cast<int>(i) + 1);
        }
        out[i] = v;
    }
    if (saw_nonfinite && self)
        self->record_nan_source(nan_source.empty() ? std::string(what) : std::string(nan_source));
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
    self->before_ui_or_plot_call(state);
    if (self->plot_open)
        luaL_error(state, "nested plot begin is not allowed");
    if (self->scene_open)
        luaL_error(state, "plot.begin cannot be called inside scene.begin");
    self->consume_widget(state);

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
        read_opt_bool("panel_style", opts.panel_style);
        read_opt_bool("no_inputs", opts.no_inputs);
        read_opt_bool("auto_fit_x", opts.auto_fit_x);
        read_opt_bool("auto_fit_y", opts.auto_fit_y);
        read_opt_bool("log_ticks_x", opts.log_ticks_x);
        read_opt_bool("log_ticks_y", opts.log_ticks_y);
        read_opt_double("log_x_min", opts.log_x_min);
        read_opt_double("log_x_max", opts.log_x_max);
        read_opt_double("log_y_min", opts.log_y_min);
        read_opt_double("log_y_max", opts.log_y_max);
    }

    const std::string plot_hit_key = "plot:" + std::string(title, len);
    self->active_backend->set_next_plot_suppress_pan(
        self->gestures.scope_suppresses_navigation(plot_hit_key));
    self->active_backend->set_next_plot_capture_active(
        self->gestures.scope_has_active_capture(plot_hit_key));

    const bool opened = self->active_backend->plot_begin(std::string_view(title, len), opts);
    self->plot_open = opened;
    if (opened) {
        self->active_coord_space = UiCoordSpace::Pixels;
        self->canvas_transform_depth = 0;
        self->active_plot_hit_key = plot_hit_key;
        self->gestures.begin_scope(self->active_plot_hit_key);
        const auto it = self->last_canvas_hits.find(self->active_plot_hit_key);
        if (it != self->last_canvas_hits.end()) {
            self->active_canvas_cached_hit = it->second.id;
            self->active_canvas_cached_hit_x = it->second.local_x;
            self->active_canvas_cached_hit_y = it->second.local_y;
            self->active_canvas_cached_hit_has_pos = it->second.has_pos;
        } else {
            self->active_canvas_cached_hit.clear();
            self->active_canvas_cached_hit_x = 0.0f;
            self->active_canvas_cached_hit_y = 0.0f;
            self->active_canvas_cached_hit_has_pos = false;
        }
        self->reset_path_recording();
    }
    lua_pushboolean(state, opened ? 1 : 0);
    return 1;
}

int l_plot_line(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    if (lua_type(state, 2) == LUA_TSTRING) {
        const std::string slot = luaL_checkstring(state, 2);
        const auto it = self->active_input->series.find(slot);
        if (it == self->active_input->series.end()) {
            self->record_missing_source(slot, "plot.line(" + slot + ")");
            return 0;
        }
        const UiSeriesData& series = it->second;
        const std::size_t count = std::min(series.x.size(), series.y.size());
        if (count == 0) self->record_empty_source("plot.line(" + slot + ")");
        const UiPlotSpec style = lua_isnoneornil(state, 3) ? UiPlotSpec{} : parse_plot_style(state, 3);
        self->consume_plot_points(state, count);
        const bool standalone = !self->plot_open;
        if (standalone) self->consume_widget(state);
        if (!standalone || self->active_backend->plot_begin(std::string_view(label, len), {})) {
            self->active_backend->plot_line_ex(std::string_view(label, len), series.x.data(), series.y.data(), count, style);
            if (standalone)
                self->active_backend->plot_finish();
            else
                register_plot_series_marks(self, series.x, series.y, count, style);
        }
        return 0;
    }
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

    const std::string nan_tag = "plot.line(" + std::string(label, len) + ")";
    std::vector<double> xs;
    std::vector<double> ys;
    if (has_two_arrays) {
        const int nx = lua_objlen(state, 2);
        const int ny = lua_objlen(state, 3);
        const std::size_t count = static_cast<std::size_t>(std::max(0, std::min(nx, ny)));
        self->consume_plot_points(state, count);
        read_number_array(state, 2, count, xs, "plot line x array", false, self, nan_tag);
        read_number_array(state, 3, count, ys, "plot line y array", false, self, nan_tag);
    } else {
        const int ny = lua_objlen(state, 2);
        const std::size_t count = static_cast<std::size_t>(std::max(0, ny));
        self->consume_plot_points(state, count);
        fill_index_xs(count, xs);
        read_number_array(state, 2, count, ys, "plot line y array", false, self, nan_tag);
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
        if (has_style)
            register_plot_series_marks(self, xs, ys, ys.size(), style);
    }
    return 0;
}

int plot_scatter_impl(lua_State* state, bool three_d) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    const std::string_view label_sv(label, len);

    if (three_d) {
        if (self->plot_open || self->scene_open) luaL_error(state, "plot.scatter3d cannot nest inside a plot or scene");
        luaL_checktype(state, 2, LUA_TSTRING);
    }
    // Keep PlotSpec calls on the linked-pick path. Stock panels supply native marker options.
    bool native_markers = three_d;
    if (!native_markers && lua_istable(state, 3)) {
        for (const char* field : {"color_col", "size_col", "size"}) {
            lua_getfield(state, 3, field);
            native_markers = native_markers || !lua_isnil(state, -1);
            lua_pop(state, 1);
        }
    }
    if (native_markers && lua_type(state, 2) == LUA_TSTRING) {
        std::size_t slen = 0;
        const char* slot = lua_tolstring(state, 2, &slen);
        UiPlotSourcePoints req;
        self->active_backend->area_link_read(UiLinkReadKind::source, std::string_view(slot, slen));
        if (!self->active_input || !resolve_ui_raw_source(*self->active_input, std::string_view(slot, slen), &req.source))
            return 0;
        const auto rows = req.source.shape.empty() ? 0 : std::max<std::int64_t>(0, req.source.shape[0]);
        self->consume_plot_points(state, static_cast<std::size_t>(std::min<std::uint64_t>(
            rows, std::numeric_limits<std::size_t>::max())));
        if (!lua_isnoneornil(state, 3)) {
            luaL_checktype(state, 3, LUA_TTABLE);
            auto read_col = [&](const char* key, UiColumnRef& dst) {
                lua_pushstring(state, key);
                lua_rawget(state, 3);
                if (!lua_isnil(state, -1)) {
                    if (lua_type(state, -1) == LUA_TNUMBER) {
                        const double d = lua_tonumber(state, -1);
                        if (std::isfinite(d) && d >= 1.0)
                            dst.index_1based = static_cast<int>(d);
                    } else if (lua_type(state, -1) == LUA_TSTRING) {
                        std::size_t clen = 0;
                        const char* cs = lua_tolstring(state, -1, &clen);
                        dst.name.assign(cs, clen);
                    }
                }
                lua_pop(state, 1);
            };
            read_col("x", req.x);
            read_col("y", req.y);
            if (three_d) read_col("z", req.z);
            read_col("color_col", req.color_col);
            read_col("size_col", req.size_col);

            lua_pushstring(state, "color");
            lua_rawget(state, 3);
            if (!lua_isnil(state, -1)) {
                int isnum = 0;
                const double v = lua_tonumberx(state, -1, &isnum);
                if (isnum && std::isfinite(v) && v >= 0.0)
                    req.color = static_cast<std::uint32_t>(v);
            }
            lua_pop(state, 1);

            lua_pushstring(state, "size");
            lua_rawget(state, 3);
            if (!lua_isnil(state, -1)) {
                int isnum = 0;
                const double v = lua_tonumberx(state, -1, &isnum);
                if (isnum && std::isfinite(v) && v > 0.0)
                    req.size = static_cast<float>(v);
            }
            lua_pop(state, 1);
        }
        if (three_d) {
            self->consume_widget(state);
            UiPlot3DOptions opts;
            if (lua_istable(state, 3)) {
                auto number = [&](const char* key, float& value) {
                    lua_getfield(state, 3, key);
                    if (!lua_isnil(state, -1)) value = check_finite_float(state, -1, key);
                    lua_pop(state, 1);
                };
                auto label = [&](const char* key, std::string& value) {
                    lua_getfield(state, 3, key);
                    if (!lua_isnil(state, -1)) value = luaL_checkstring(state, -1);
                    lua_pop(state, 1);
                };
                number("width", opts.width); number("height", opts.height);
                label("x_label", opts.x_label); label("y_label", opts.y_label); label("z_label", opts.z_label);
                lua_getfield(state, 3, "fit");
                if (!lua_isnil(state, -1)) opts.fit = lua_toboolean(state, -1);
                lua_pop(state, 1);
            }
            self->active_backend->plot_scatter3d_source(label_sv, req, opts);
            return 0;
        }
        if (!self->plot_open) {
            self->consume_widget(state);
            UiPlotOptions default_opts;
            if (self->active_backend->plot_begin(label_sv, default_opts)) {
                self->active_backend->plot_scatter_source(label_sv, req);
                self->active_backend->plot_finish();
            }
        } else {
            self->active_backend->plot_scatter_source(label_sv, req);
        }
        return 0;
    }

    UiPlotSpec style;
    std::vector<double> xs;
    std::vector<double> ys;
    std::size_t count = 0;

    std::string source_slot;
    if (lua_type(state, 2) == LUA_TSTRING) {
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, 2, &slen);
        source_slot.assign(s, slen);
        if (!lua_isnoneornil(state, 3))
            style = parse_plot_style(state, 3);
    } else if (is_plot_style_table(state, 2)) {
        style = parse_plot_style(state, 2);
        source_slot = style.source;
        if (source_slot.empty())
            luaL_error(state, "plot.scatter options table requires 'source'");
    }

    if (!source_slot.empty()) {
        UiRawSource raw;
        self->active_backend->area_link_read(UiLinkReadKind::source, source_slot);
        if (!resolve_ui_raw_source(*self->active_input, source_slot, &raw)) {
            self->record_missing_source(source_slot);
            return 0;
        }
        std::size_t rows = 0;
        std::size_t ncols = 0;
        if (!read_source_plot_table_dims(raw, &rows, &ncols, /*allow_1d=*/false) || ncols < 2) {
            if (rows == 0) {
                self->record_empty_source(source_slot);
                return 0;
            }
            luaL_error(state, "plot.scatter source '%s' must have at least 2 columns", source_slot.c_str());
        }

        std::size_t x_col = 0;
        std::size_t y_col = 1;
        if (style.x.present()) {
            if (!resolve_plot_source_col(raw, style.x, ncols, &x_col))
                luaL_error(state, "plot.scatter 'x' column not found in source '%s'", source_slot.c_str());
        } else {
            UiColumnRef def_x;
            def_x.name = "x";
            if (!resolve_plot_source_col(raw, def_x, ncols, &x_col))
                x_col = 0;
        }
        if (style.y.present()) {
            if (!resolve_plot_source_col(raw, style.y, ncols, &y_col))
                luaL_error(state, "plot.scatter 'y' column not found in source '%s'", source_slot.c_str());
        } else {
            UiColumnRef def_y;
            def_y.name = "y";
            if (!resolve_plot_source_col(raw, def_y, ncols, &y_col))
                y_col = (x_col == 0 && ncols >= 2) ? 1 : 0;
        }

        count = std::min(rows, limits::kPlotPointsMax);
        self->consume_plot_points(state, count);
        xs.resize(count);
        ys.resize(count);
        bool saw_nan = false;
        for (std::size_t i = 0; i < count; ++i) {
            xs[i] = read_plot_source_cell(raw, i, x_col, ncols);
            ys[i] = read_plot_source_cell(raw, i, y_col, ncols);
            if (!std::isfinite(xs[i]) || !std::isfinite(ys[i]))
                saw_nan = true;
        }
        if (saw_nan)
            self->record_nan_source("plot.scatter(" + std::string(label, len) + ")");

        const std::string def_space = !raw.source_id.empty()
            ? self->resolve_key_space(raw.source_id, raw.source_id)
            : self->resolve_key_space(source_slot, source_slot);
        style.key_space = self->resolve_key_space(style.key_space, def_space);
    } else {
        luaL_checktype(state, 2, LUA_TTABLE);
        luaL_checktype(state, 3, LUA_TTABLE);
        if (!lua_isnoneornil(state, 4))
            style = parse_plot_style(state, 4);

        const int nx = lua_objlen(state, 2);
        const int ny = lua_objlen(state, 3);
        count = static_cast<std::size_t>(std::max(0, std::min(nx, ny)));
        self->consume_plot_points(state, count);

        const std::string nan_tag = "plot.scatter(" + std::string(label, len) + ")";
        read_number_array(state, 2, count, xs, "plot scatter x array", false, self, nan_tag);
        read_number_array(state, 3, count, ys, "plot scatter y array", false, self, nan_tag);

        if (!style.key_space.empty()) {
            style.key_space = self->resolve_key_space(style.key_space, "default");
        } else if (style.key.has_value() || !style.keys.empty()) {
            style.key_space = "default";
        }
    }

    if (!style.keys.empty() && style.keys.size() != count)
        luaL_error(state, "plot.scatter 'keys' length must match point count");

    if (!self->plot_open) {
        self->consume_widget(state);
        UiPlotOptions default_opts;
        if (self->active_backend->plot_begin(label_sv, default_opts)) {
            self->active_backend->plot_scatter(label_sv, xs.data(), ys.data(), count, style);
            self->ingest_backend_mark_pick(style.selectable);
            self->active_backend->plot_finish();
        }
    } else {
        self->active_backend->plot_scatter(label_sv, xs.data(), ys.data(), count, style);
        register_plot_series_marks(self, xs, ys, count, style);
        self->ingest_backend_mark_pick(style.selectable);
    }
    return 0;
}

int l_plot_scatter(lua_State* state) { return plot_scatter_impl(state, false); }
int l_plot_scatter3d(lua_State* state) { return plot_scatter_impl(state, true); }

int l_plot_bars(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);

    UiPlotSpec style;
    std::vector<double> xs;
    std::vector<double> ys;
    std::size_t count = 0;

    std::string source_slot;
    if (lua_type(state, 2) == LUA_TSTRING) {
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, 2, &slen);
        source_slot.assign(s, slen);
        if (!lua_isnoneornil(state, 3))
            style = parse_plot_style(state, 3);
    } else if (is_plot_style_table(state, 2)) {
        style = parse_plot_style(state, 2);
        source_slot = style.source;
        if (source_slot.empty())
            luaL_error(state, "plot.bars options table requires 'source'");
    }

    if (!source_slot.empty()) {
        UiRawSource raw;
        self->active_backend->area_link_read(UiLinkReadKind::source, source_slot);
        if (!resolve_ui_raw_source(*self->active_input, source_slot, &raw)) {
            self->record_missing_source(source_slot);
            return 0;
        }
        std::size_t rows = 0;
        std::size_t ncols = 0;
        if (!read_source_plot_table_dims(raw, &rows, &ncols, /*allow_1d=*/true)) {
            self->record_empty_source(source_slot);
            return 0;
        }

        bool use_index_x = false;
        std::size_t x_col = 0;
        std::size_t y_col = 0;
        if (style.x.present()) {
            if (!resolve_plot_source_col(raw, style.x, ncols, &x_col))
                luaL_error(state, "plot.bars 'x' column not found in source '%s'", source_slot.c_str());
        } else if (style.y.present() || ncols == 1) {
            use_index_x = true;
        } else {
            UiColumnRef def_x;
            def_x.name = "x";
            if (!resolve_plot_source_col(raw, def_x, ncols, &x_col))
                x_col = 0;
            if (!std::isfinite(read_plot_source_cell(raw, 0, x_col, ncols)))
                use_index_x = true;
        }

        if (style.y.present()) {
            if (!resolve_plot_source_col(raw, style.y, ncols, &y_col))
                luaL_error(state, "plot.bars 'y' column not found in source '%s'", source_slot.c_str());
        } else if (ncols == 1) {
            y_col = 0;
        } else {
            UiColumnRef def_y;
            def_y.name = "y";
            if (!resolve_plot_source_col(raw, def_y, ncols, &y_col))
                y_col = (!use_index_x && x_col == 0) ? 1 : (ncols >= 2 ? 1 : 0);
        }

        count = std::min(rows, limits::kPlotPointsMax);
        self->consume_plot_points(state, count);
        xs.resize(count);
        ys.resize(count);
        bool saw_nan = false;
        for (std::size_t i = 0; i < count; ++i) {
            xs[i] = use_index_x ? static_cast<double>(i) : read_plot_source_cell(raw, i, x_col, ncols);
            ys[i] = read_plot_source_cell(raw, i, y_col, ncols);
            if (!std::isfinite(xs[i]) || !std::isfinite(ys[i]))
                saw_nan = true;
        }
        if (saw_nan)
            self->record_nan_source("plot.bars(" + std::string(label, len) + ")");

        const std::string def_space = !raw.source_id.empty()
            ? self->resolve_key_space(raw.source_id, raw.source_id)
            : self->resolve_key_space(source_slot, source_slot);
        style.key_space = self->resolve_key_space(style.key_space, def_space);
    } else {
        luaL_checktype(state, 2, LUA_TTABLE);
        bool has_two_arrays = false;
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

        const std::string nan_tag = "plot.bars(" + std::string(label, len) + ")";
        if (has_two_arrays) {
            const int nx = lua_objlen(state, 2);
            const int ny = lua_objlen(state, 3);
            count = static_cast<std::size_t>(std::max(0, std::min(nx, ny)));
            self->consume_plot_points(state, count);
            read_number_array(state, 2, count, xs, "plot bars x array", false, self, nan_tag);
            read_number_array(state, 3, count, ys, "plot bars y array", false, self, nan_tag);
        } else {
            const int ny = lua_objlen(state, 2);
            count = static_cast<std::size_t>(std::max(0, ny));
            self->consume_plot_points(state, count);
            fill_index_xs(count, xs);
            read_number_array(state, 2, count, ys, "plot bars value array", false, self, nan_tag);
        }

        if (!style.key_space.empty()) {
            style.key_space = self->resolve_key_space(style.key_space, "default");
        } else if (style.key.has_value() || !style.keys.empty()) {
            style.key_space = "default";
        }
    }

    if (!style.keys.empty() && style.keys.size() != count)
        luaL_error(state, "plot.bars 'keys' length must match bar count");

    const std::string_view label_sv(label, len);
    if (!self->plot_open) {
        self->consume_widget(state);
        UiPlotOptions default_opts;
        if (self->active_backend->plot_begin(label_sv, default_opts)) {
            self->active_backend->plot_bars(label_sv, xs.data(), ys.data(), count, style);
            self->ingest_backend_mark_pick(style.selectable);
            self->active_backend->plot_finish();
        }
    } else {
        self->active_backend->plot_bars(label_sv, xs.data(), ys.data(), count, style);
        self->ingest_backend_mark_pick(style.selectable);
        register_plot_series_marks(self, xs, ys, count, style);
    }
    return 0;
}

int l_plot_shaded(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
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

    const std::string nan_tag = "plot.shaded(" + std::string(label, len) + ")";
    std::vector<double> xs;
    std::vector<double> ys1;
    std::vector<double> ys2;
    read_number_array(state, 2, count, xs, "plot shaded x array", false, self, nan_tag);
    read_number_array(state, 3, count, ys1, "plot shaded y1 array", false, self, nan_tag);
    if (has_y2_array)
        read_number_array(state, 4, count, ys2, "plot shaded y2 array", false, self, nan_tag);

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
    self->before_ui_or_plot_call(state);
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
        const std::string nan_tag =
            std::string(horizontal ? "plot.hline(" : "plot.vline(") + std::string(label, len) + ")";
        read_number_array(
            state,
            2,
            count,
            coords,
            horizontal ? "plot hline coordinate array" : "plot vline coordinate array",
            /*require_finite=*/true,
            self,
            nan_tag);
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
        luaL_error(state, "unknown colormap '%s'. Valid names: %s", opts.colormap.c_str(), ui_colormap_names_text());

    bool has_scale_min = false;
    bool has_scale_max = false;
    auto read_double = [&](const char* key, double& target, bool& flag) {
        lua_pushstring(state, key);
        lua_rawget(state, abs_idx);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(v))
                luaL_error(state, "plot.heatmap option '%s' must be a finite number", key);
            target = v;
            flag = true;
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

    read_double("scale_min", opts.scale_min, has_scale_min);
    read_double("scale_max", opts.scale_max, has_scale_max);
    read_opt_double("min", opts.min_val);
    read_opt_double("max", opts.max_val);
    if (!opts.min_val.has_value() && !opts.max_val.has_value() &&
        (has_scale_min || has_scale_max) &&
        !(opts.scale_min == 0.0 && opts.scale_max == 0.0)) {
        if (has_scale_min)
            opts.min_val = opts.scale_min;
        if (has_scale_max)
            opts.max_val = opts.scale_max;
    } else if (opts.min_val.has_value() && !has_scale_min && opts.max_val.has_value() && !has_scale_max) {
        opts.scale_min = *opts.min_val;
        opts.scale_max = *opts.max_val;
    }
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

    lua_pushstring(state, "selectable");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "plot.heatmap option 'selectable' must be a boolean");
        }
        opts.selectable = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "key_space");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "plot.heatmap option 'key_space' must be a string");
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        opts.key_space.assign(s, slen);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "auto_highlight");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "plot.heatmap option 'auto_highlight' must be a boolean");
        }
        opts.auto_highlight = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    return opts;
}

int l_plot_heatmap(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);

    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);

    if (lua_type(state, 2) == LUA_TSTRING) {
        std::size_t slot_len = 0;
        const char* slot_raw = lua_tolstring(state, 2, &slot_len);
        const std::string_view slot(slot_raw, slot_len);
        UiHeatmapOptions opts = parse_heatmap_opts(state, 3);

        UiRawSource raw;
        self->active_backend->area_link_read(UiLinkReadKind::source, slot);
        if (!resolve_ui_raw_source(*self->active_input, slot, &raw)) {
            self->record_missing_source(std::string(slot));
            return 0;
        }
        bool has_zero = raw.shape.empty() || raw.byte_len == 0;
        for (std::int64_t d : raw.shape) {
            if (d <= 0)
                has_zero = true;
        }
        if (has_zero) {
            self->record_empty_source(std::string(slot));
            return 0;
        }

        int img_w = 0;
        int img_h = 0;
        int channels = 1;
        bool chw = false;
        self->source_image_dims(state, raw, true, &img_w, &img_h, &channels, &chw, "plot.heatmap");

        if (raw.source_id.empty())
            raw.source_id = self->resolve_key_space(slot, slot);

        UiSourceImageRequest req;
        req.source = std::move(raw);
        req.colormap = opts.colormap;
        req.min_val = opts.min_val;
        req.max_val = opts.max_val;
        req.col_major = opts.col_major;
        req.border = false;
        req.selectable = opts.selectable;
        req.key_space = self->resolve_key_space(opts.key_space, req.source.source_id);
        req.auto_highlight = opts.auto_highlight;

        const std::string_view label_sv(label, len);
        UiSourceMarkPick mark_pick;
        if (!self->plot_open) {
            self->consume_widget(state);
            UiPlotOptions default_opts;
            default_opts.x_min = opts.x_min.value_or(0.0);
            default_opts.x_max = opts.x_max.value_or(static_cast<double>(img_w));
            default_opts.y_min = opts.y_min.value_or(0.0);
            default_opts.y_max = opts.y_max.value_or(static_cast<double>(img_h));
            if (self->active_backend->plot_begin(label_sv, default_opts)) {
                mark_pick = self->active_backend->plot_heatmap_source(label_sv, req, opts);
                self->active_backend->plot_finish();
            }
        } else {
            mark_pick = self->active_backend->plot_heatmap_source(label_sv, req, opts);
        }
        self->ingest_mark_pick(mark_pick, req.selectable);
        return 0;
    }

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

    const std::string nan_tag = "plot.heatmap(" + std::string(label, len) + ")";
    std::vector<double> values;
    read_number_array(state, values_idx, cells, values, "plot.heatmap values", false, self, nan_tag);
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
    self->require_outside_explicit_canvas(state);
    const bool hovered = self->plot_open ? self->active_backend->plot_hovered() : false;
    lua_pushboolean(state, hovered ? 1 : 0);
    return 1;
}

int l_plot_mouse_pos(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->require_outside_explicit_canvas(state);
    const std::pair<double, double> pos =
        self->plot_open ? self->active_backend->plot_mouse_pos() : std::pair<double, double>{0.0, 0.0};
    lua_pushnumber(state, pos.first);
    lua_pushnumber(state, pos.second);
    return 2;
}

int l_plot_clicked(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->require_outside_explicit_canvas(state);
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
    self->require_outside_explicit_canvas(state);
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
    self->require_outside_explicit_canvas(state);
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
    self->require_outside_explicit_canvas(state);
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
    self->require_outside_explicit_canvas(state);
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
    self->require_outside_explicit_canvas(state);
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
    self->require_outside_explicit_canvas(state);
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
    self->require_outside_explicit_canvas(state);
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
    self->require_outside_explicit_canvas(state);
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
    self->require_outside_explicit_canvas(state);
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
    self->require_outside_explicit_canvas(state);
    if (self->plot_open) {
        const UiGesturePointer ptr = self->active_backend->gesture_pointer();
        const std::string hit = self->active_backend->canvas_hit();
        if (!self->active_plot_hit_key.empty()) {
            self->staged_canvas_hits[self->active_plot_hit_key] = UiVm::Impl::CachedCanvasHit{
                hit, ptr.local_x, ptr.local_y, ptr.valid};
            self->gestures.end_scope(self->active_plot_hit_key);
        }
        self->active_backend->plot_finish();
        self->plot_open = false;
        self->active_plot_hit_key.clear();
        self->active_canvas_cached_hit.clear();
        self->active_canvas_cached_hit_x = 0.0f;
        self->active_canvas_cached_hit_y = 0.0f;
        self->active_canvas_cached_hit_has_pos = false;
        self->active_coord_space = UiCoordSpace::Pixels;
        self->canvas_transform_depth = 0;
        self->reset_path_recording();
    }
    return 0;
}

// ---- canvas module ---------------------------------------------------------

constexpr float kCanvasMaxDimension = 16384.0f;

void require_canvas_scope_creatable(lua_State* state, UiVm::Impl* self, const char* fn_name) {
    if (self->plot_open) {
        luaL_error(
            state,
            "canvas.%s cannot be called inside plot.begin/plot.finish; the plot scope already owns the active vector surface",
            fn_name);
    }
    if (self->scene_open) {
        luaL_error(
            state,
            "canvas.%s cannot be called inside scene.begin/scene.finish; the scene scope already owns the active vector surface",
            fn_name);
    }
}

void require_canvas_open(lua_State* state, UiVm::Impl* self, const char* fn_name) {
    self->require_frame(state);
    if (!self->has_active_vector_surface()) {
        luaL_error(
            state,
            "canvas.begin or canvas.reserve (or plot.begin / scene.begin) must be called before %s",
            fn_name);
    }
}

void require_canvas_draw(lua_State* state, UiVm::Impl* self) {
    self->require_frame(state);
    if (!self->has_active_vector_surface()) {
        luaL_error(
            state,
            "canvas.begin or canvas.reserve must be called before drawing on canvas (or call inside plot.begin / scene.begin)");
    }
    self->consume_canvas_primitives(state, 1);
}

const char* coord_space_name(UiCoordSpace space) {
    switch (space) {
        case UiCoordSpace::Plot: return "plot";
        case UiCoordSpace::World: return "world";
        case UiCoordSpace::Pixels:
        default: return "pixels";
    }
}

UiCoordSpace parse_coord_space_sv(lua_State* state, std::string_view sv, const char* what) {
    if (sv == "pixels")
        return UiCoordSpace::Pixels;
    if (sv == "plot")
        return UiCoordSpace::Plot;
    if (sv == "world")
        return UiCoordSpace::World;
    const std::string bad(sv);
    luaL_error(state, "unknown %s '%s' (expected 'pixels', 'plot', or 'world')", what, bad.c_str());
    return UiCoordSpace::Pixels;
}

void validate_coord_space_for_scope(lua_State* state, UiVm::Impl* self, UiCoordSpace space) {
    if (space == UiCoordSpace::Plot && !self->plot_open)
        luaL_error(state, "canvas coordinate space 'plot' requires an active plot.begin/plot.finish scope");
    if (space == UiCoordSpace::World && !self->scene_open)
        luaL_error(state, "canvas coordinate space 'world' requires an active scene.begin/scene.finish scope");
}

UiCoordSpace resolve_effective_space(
    lua_State* state,
    UiVm::Impl* self,
    std::optional<UiCoordSpace> opt_space) {
    const UiCoordSpace space = opt_space.value_or(self->active_coord_space);
    validate_coord_space_for_scope(state, self, space);
    return space;
}

std::pair<float, float> map_point_to_local(
    lua_State* state,
    UiVm::Impl* self,
    UiCoordSpace space,
    double x,
    double y,
    double z,
    const char* what) {
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(x) || !is_finite_float_double(y))
            luaL_error(state, "%s must be a finite number in 32-bit float range", what);
        return {static_cast<float>(x), static_cast<float>(y)};
    }
    std::pair<float, float> px{0.0f, 0.0f};
    if (space == UiCoordSpace::Plot) {
        px = self->active_backend->plot_to_local_pixels(x, y);
    } else {
        px = self->active_backend->scene_world_to_pixels(x, y, z);
    }
    if (!std::isfinite(px.first) || !std::isfinite(px.second))
        luaL_error(state, "%s projected to non-finite pixel coordinates", what);
    return px;
}

void finish_previous_canvas_if_open(UiVm::Impl* self) {
    if (!self->canvas_reserved)
        return;
    const UiGesturePointer ptr = self->active_backend->gesture_pointer();
    const std::string scope_key = self->active_surface_scope_key();
    const std::string prev_hit = self->active_backend->canvas_finish();
    if (!self->active_canvas_id.empty()) {
        self->staged_canvas_hits[self->active_canvas_id] = UiVm::Impl::CachedCanvasHit{
            prev_hit, ptr.local_x, ptr.local_y, ptr.valid};
    }
    if (!scope_key.empty())
        self->gestures.end_scope(scope_key);
    self->canvas_reserved = false;
    self->canvas_explicit_scope = false;
    self->active_canvas_id.clear();
    self->active_canvas_cached_hit.clear();
    self->active_canvas_cached_hit_x = 0.0f;
    self->active_canvas_cached_hit_y = 0.0f;
    self->active_canvas_cached_hit_has_pos = false;
    self->active_coord_space = UiCoordSpace::Pixels;
    self->canvas_transform_depth = 0;
    self->reset_path_recording();
}

void open_canvas_tracking(UiVm::Impl* self, std::string_view id, bool explicit_scope) {
    self->canvas_reserved = true;
    self->canvas_explicit_scope = explicit_scope;
    self->active_canvas_id.assign(id.data(), id.size());
    self->active_coord_space = UiCoordSpace::Pixels;
    self->canvas_transform_depth = 0;
    const std::string scope_key = self->active_surface_scope_key();
    if (!scope_key.empty())
        self->gestures.begin_scope(scope_key);
    const auto it = self->last_canvas_hits.find(self->active_canvas_id);
    if (it != self->last_canvas_hits.end()) {
        self->active_canvas_cached_hit = it->second.id;
        self->active_canvas_cached_hit_x = it->second.local_x;
        self->active_canvas_cached_hit_y = it->second.local_y;
        self->active_canvas_cached_hit_has_pos = it->second.has_pos;
    } else {
        self->active_canvas_cached_hit.clear();
        self->active_canvas_cached_hit_x = 0.0f;
        self->active_canvas_cached_hit_y = 0.0f;
        self->active_canvas_cached_hit_has_pos = false;
    }
    self->reset_path_recording();
}

void check_canvas_backend_ok(lua_State* state, bool ok, const std::string& err, const char* fallback) {
    auto* self = UiVm::Impl::from_state(state);
    if (!ok && self && self->active_backend && self->active_backend->vector_guard_exceeded())
        self->fail_guard(state, err.empty() ? fallback : err);
    if (!ok)
        luaL_error(state, "%s", err.empty() ? fallback : err.c_str());
}

void check_allowed_opts_keys(
    lua_State* state,
    int abs_idx,
    const char* opts_name,
    std::initializer_list<std::string_view> allowed) {
    lua_pushnil(state);
    while (lua_next(state, abs_idx) != 0) {
        if (lua_type(state, -2) != LUA_TSTRING) {
            lua_pop(state, 2);
            luaL_error(state, "canvas %s keys must be strings", opts_name);
        }
        std::size_t klen = 0;
        const char* kstr = lua_tolstring(state, -2, &klen);
        const std::string_view key(kstr, klen);
        bool ok = false;
        for (std::string_view a : allowed) {
            if (key == a) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            const std::string bad(key);
            lua_pop(state, 2);
            luaL_error(state, "unknown canvas %s key '%s'", opts_name, bad.c_str());
        }
        lua_pop(state, 1);
    }
}

void read_opt_space_and_z(
    lua_State* state,
    int abs_idx,
    const char* opts_name,
    std::optional<UiCoordSpace>& space_out,
    std::optional<double>& z_out) {
    lua_pushstring(state, "space");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "canvas %s.space must be a string ('pixels', 'plot', or 'world')", opts_name);
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        const std::string sp(s, slen);
        lua_pop(state, 1);
        const std::string what = std::string("canvas ") + opts_name + ".space";
        space_out = parse_coord_space_sv(state, sp, what.c_str());
    } else {
        lua_pop(state, 1);
    }

    lua_pushstring(state, "z");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !std::isfinite(v))
            luaL_error(state, "canvas %s.z must be a finite number", opts_name);
        z_out = v;
    } else {
        lua_pop(state, 1);
    }
}

void read_opt_mark_fields(
    lua_State* state,
    UiVm::Impl* self,
    int abs_idx,
    const char* opts_name,
    std::optional<UiPickKey>& key_out,
    std::string& key_space_out,
    bool& auto_highlight_out,
    bool& selectable_out) {
    lua_pushstring(state, "key");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        const std::string ctx = std::string("canvas ") + opts_name + ".key";
        UiPickKey pk;
        if (!parse_lua_pick_key(state, -1, &pk, ctx.c_str())) {
            lua_pop(state, 1);
            luaL_error(state, "%s must be a finite number or non-empty string", ctx.c_str());
        }
        key_out = std::move(pk);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "key_space");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "canvas %s.key_space must be a string", opts_name);
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        key_space_out.assign(s, slen);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "auto_highlight");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "canvas %s.auto_highlight must be a boolean", opts_name);
        }
        auto_highlight_out = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "selectable");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "canvas %s.selectable must be a boolean", opts_name);
        }
        selectable_out = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    if (key_out.has_value() || !key_space_out.empty()) {
        key_space_out = self ? self->resolve_key_space(key_space_out, "default")
                             : (key_space_out.empty() ? std::string("default") : key_space_out);
    }
}

void parse_canvas_fill_opts(
    lua_State* state,
    int idx,
    UiCanvasFillOptions* out,
    bool* has_opts) {
    *out = UiCanvasFillOptions{};
    if (lua_isnoneornil(state, idx)) {
        *has_opts = false;
        return;
    }
    luaL_checktype(state, idx, LUA_TTABLE);
    *has_opts = true;
    const int abs_idx = lua_absindex(state, idx);
    check_allowed_opts_keys(
        state,
        abs_idx,
        "FillOpts",
        {"rule", "id", "hit_padding", "space", "z", "screen_space",
         "key", "key_space", "auto_highlight", "selectable"});

    lua_pushstring(state, "rule");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "canvas FillOpts.rule must be a string ('nonzero' or 'evenodd')");
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        const std::string rule_str(s, slen);
        lua_pop(state, 1);
        if (rule_str == "nonzero") {
            out->rule = UiCanvasFillRule::NonZero;
        } else if (rule_str == "evenodd") {
            out->rule = UiCanvasFillRule::EvenOdd;
        } else {
            luaL_error(state, "unknown canvas FillOpts.rule '%s' (expected 'nonzero' or 'evenodd')", rule_str.c_str());
        }
    } else {
        lua_pop(state, 1);
    }

    lua_pushstring(state, "id");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "canvas FillOpts.id must be a string");
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        out->id.assign(s, slen);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "hit_padding");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !is_finite_float_double(v) || v < 0.0)
            luaL_error(state, "canvas FillOpts.hit_padding must be a finite non-negative number in 32-bit float range");
        out->hit_padding = static_cast<float>(v);
    } else {
        lua_pop(state, 1);
    }

    lua_pushstring(state, "screen_space");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "canvas FillOpts.screen_space must be a boolean");
        }
        out->screen_space = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    read_opt_space_and_z(state, abs_idx, "FillOpts", out->space, out->z);
    read_opt_mark_fields(
        state, UiVm::Impl::from_state(state), abs_idx, "FillOpts",
        out->key, out->key_space, out->auto_highlight, out->selectable);
}

void parse_canvas_stroke_opts(
    lua_State* state,
    int idx,
    UiCanvasStrokeOptions* out,
    bool* has_opts) {
    *out = UiCanvasStrokeOptions{};
    if (lua_isnoneornil(state, idx)) {
        *has_opts = false;
        return;
    }
    luaL_checktype(state, idx, LUA_TTABLE);
    *has_opts = true;
    const int abs_idx = lua_absindex(state, idx);
    check_allowed_opts_keys(
        state,
        abs_idx,
        "StrokeOpts",
        {"join", "cap", "miter_limit", "screen_space", "id", "hit_padding", "space", "z",
         "key", "key_space", "auto_highlight", "selectable"});

    lua_pushstring(state, "join");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "canvas StrokeOpts.join must be a string ('miter', 'round', or 'bevel')");
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        const std::string join_str(s, slen);
        lua_pop(state, 1);
        if (join_str == "miter") {
            out->join = UiCanvasLineJoin::Miter;
        } else if (join_str == "round") {
            out->join = UiCanvasLineJoin::Round;
        } else if (join_str == "bevel") {
            out->join = UiCanvasLineJoin::Bevel;
        } else {
            luaL_error(
                state,
                "unknown canvas StrokeOpts.join '%s' (expected 'miter', 'round', or 'bevel')",
                join_str.c_str());
        }
    } else {
        lua_pop(state, 1);
    }

    lua_pushstring(state, "cap");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "canvas StrokeOpts.cap must be a string ('butt', 'round', or 'square')");
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        const std::string cap_str(s, slen);
        lua_pop(state, 1);
        if (cap_str == "butt") {
            out->cap = UiCanvasLineCap::Butt;
        } else if (cap_str == "round") {
            out->cap = UiCanvasLineCap::Round;
        } else if (cap_str == "square") {
            out->cap = UiCanvasLineCap::Square;
        } else {
            luaL_error(
                state,
                "unknown canvas StrokeOpts.cap '%s' (expected 'butt', 'round', or 'square')",
                cap_str.c_str());
        }
    } else {
        lua_pop(state, 1);
    }

    lua_pushstring(state, "miter_limit");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !is_finite_float_double(v) || v <= 0.0)
            luaL_error(state, "canvas StrokeOpts.miter_limit must be a finite positive number in 32-bit float range");
        out->miter_limit = static_cast<float>(v);
    } else {
        lua_pop(state, 1);
    }

    lua_pushstring(state, "screen_space");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "canvas StrokeOpts.screen_space must be a boolean");
        }
        out->screen_space = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "id");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "canvas StrokeOpts.id must be a string");
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        out->id.assign(s, slen);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "hit_padding");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !is_finite_float_double(v) || v < 0.0)
            luaL_error(state, "canvas StrokeOpts.hit_padding must be a finite non-negative number in 32-bit float range");
        out->hit_padding = static_cast<float>(v);
    } else {
        lua_pop(state, 1);
    }

    read_opt_space_and_z(state, abs_idx, "StrokeOpts", out->space, out->z);
    read_opt_mark_fields(
        state, UiVm::Impl::from_state(state), abs_idx, "StrokeOpts",
        out->key, out->key_space, out->auto_highlight, out->selectable);
}

void parse_canvas_text_opts(
    lua_State* state,
    int idx,
    UiCanvasTextOptions* out,
    bool* has_table_opts) {
    *out = UiCanvasTextOptions{};
    *has_table_opts = false;
    if (lua_isnoneornil(state, idx))
        return;

    const int t = lua_type(state, idx);
    if (t == LUA_TBOOLEAN) {
        out->mono = (lua_toboolean(state, idx) != 0);
        return;
    }
    if (t != LUA_TTABLE) {
        luaL_error(state, "canvas text options must be a boolean or CanvasTextOpts table");
    }

    *has_table_opts = true;
    const int abs_idx = lua_absindex(state, idx);
    check_allowed_opts_keys(
        state,
        abs_idx,
        "CanvasTextOpts",
        {"mono", "size", "align_x", "align_y", "id", "space", "z",
         "key", "key_space", "auto_highlight", "selectable"});

    lua_pushstring(state, "mono");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "canvas CanvasTextOpts.mono must be a boolean");
        }
        out->mono = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "size");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !is_finite_float_double(v) || v < 0.0)
            luaL_error(state, "canvas CanvasTextOpts.size must be a finite non-negative number in 32-bit float range");
        out->size = static_cast<float>(v);
    } else {
        lua_pop(state, 1);
    }

    lua_pushstring(state, "align_x");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !is_finite_float_double(v))
            luaL_error(state, "canvas CanvasTextOpts.align_x must be a finite number in 32-bit float range");
        out->align_x = static_cast<float>(v);
    } else {
        lua_pop(state, 1);
    }

    lua_pushstring(state, "align_y");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !is_finite_float_double(v))
            luaL_error(state, "canvas CanvasTextOpts.align_y must be a finite number in 32-bit float range");
        out->align_y = static_cast<float>(v);
    } else {
        lua_pop(state, 1);
    }

    lua_pushstring(state, "id");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "canvas CanvasTextOpts.id must be a string");
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        out->id.assign(s, slen);
    }
    lua_pop(state, 1);

    read_opt_space_and_z(state, abs_idx, "CanvasTextOpts", out->space, out->z);
    read_opt_mark_fields(
        state, UiVm::Impl::from_state(state), abs_idx, "CanvasTextOpts",
        out->key, out->key_space, out->auto_highlight, out->selectable);
}

struct CanvasPoint3D {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    bool has_z = false;
};

std::vector<CanvasPoint3D> parse_canvas_points(
    lua_State* state,
    int idx,
    const char* fn_name) {
    luaL_checktype(state, idx, LUA_TTABLE);
    const int abs_idx = lua_absindex(state, idx);
    const int n = lua_objlen(state, abs_idx);
    std::vector<CanvasPoint3D> pts;
    if (n <= 0) {
        lua_pushnil(state);
        if (lua_next(state, abs_idx) != 0) {
            lua_pop(state, 2);
            luaL_error(state, "%s points must be a table of {x, y} pairs or flat numbers", fn_name);
        }
        return pts;
    }

    lua_rawgeti(state, abs_idx, 1);
    const int elem1_type = lua_type(state, -1);
    lua_pop(state, 1);

    if (elem1_type == LUA_TTABLE) {
        UiVm::Impl* self = UiVm::Impl::from_state(state);
        const std::size_t max_pts = self ? self->limits.max_vector_path_points : limits::kCanvasPathPointsMax;
        const std::size_t pair_count = static_cast<std::size_t>(n);
        if (self)
            self->check_guard(state, self->decoded_path_points_used + pair_count, max_pts,
                              self->decoded_path_points_used, "vector path points");
        pts.reserve(pair_count);
        for (int i = 1; i <= n; ++i) {
            lua_rawgeti(state, abs_idx, i);
            if (!lua_istable(state, -1)) {
                lua_pop(state, 1);
                luaL_error(state, "%s point %d must be a {x, y} or {x, y, z} table", fn_name, i);
            }
            lua_rawgeti(state, -1, 1);
            int isnum_x = 0;
            const double x = lua_tonumberx(state, -1, &isnum_x);
            lua_pop(state, 1);

            lua_rawgeti(state, -1, 2);
            int isnum_y = 0;
            const double y = lua_tonumberx(state, -1, &isnum_y);
            lua_pop(state, 1);

            double z = 0.0;
            bool has_z = false;
            lua_rawgeti(state, -1, 3);
            if (!lua_isnil(state, -1)) {
                int isnum_z = 0;
                z = lua_tonumberx(state, -1, &isnum_z);
                lua_pop(state, 1);
                if (!isnum_z || !std::isfinite(z)) {
                    lua_pop(state, 1);
                    luaL_error(state, "%s point %d z coordinate must be a finite number", fn_name, i);
                }
                has_z = true;
            } else {
                lua_pop(state, 1);
            }

            lua_pop(state, 1);
            if (!isnum_x || !std::isfinite(x) || !isnum_y || !std::isfinite(y))
                luaL_error(state, "%s point %d coordinates must be finite numbers", fn_name, i);
            pts.push_back(CanvasPoint3D{x, y, z, has_z});
        }
    } else if (elem1_type == LUA_TNUMBER) {
        if ((n % 2) != 0) {
            luaL_error(
                state,
                "%s flat coordinate array must contain an even number of elements (got %d)",
                fn_name,
                n);
        }
        UiVm::Impl* self = UiVm::Impl::from_state(state);
        const std::size_t max_pts = self ? self->limits.max_vector_path_points : limits::kCanvasPathPointsMax;
        const std::size_t pair_count = static_cast<std::size_t>(n / 2);
        if (self)
            self->check_guard(state, self->decoded_path_points_used + pair_count, max_pts,
                              self->decoded_path_points_used, "vector path points");
        pts.reserve(pair_count);
        for (std::size_t k = 0; k < pair_count; ++k) {
            const int ix = static_cast<int>(2 * k + 1);
            const int iy = static_cast<int>(2 * k + 2);

            lua_rawgeti(state, abs_idx, ix);
            int isnum_x = 0;
            const double x = lua_tonumberx(state, -1, &isnum_x);
            lua_pop(state, 1);

            lua_rawgeti(state, abs_idx, iy);
            int isnum_y = 0;
            const double y = lua_tonumberx(state, -1, &isnum_y);
            lua_pop(state, 1);

            if (!isnum_x || !std::isfinite(x) || !isnum_y || !std::isfinite(y))
                luaL_error(state, "%s coordinates must be finite numbers", fn_name);
            pts.push_back(CanvasPoint3D{x, y, 0.0, false});
        }
    } else {
        luaL_error(state, "%s points must be a table of {x, y} pairs or flat numbers", fn_name);
    }

    return pts;
}

std::vector<std::pair<float, float>> map_canvas_points_to_local(
    lua_State* state,
    UiVm::Impl* self,
    UiCoordSpace space,
    const std::vector<CanvasPoint3D>& raw,
    double default_z,
    const char* fn_name) {
    std::vector<std::pair<float, float>> out;
    out.reserve(raw.size());
    for (const CanvasPoint3D& pt : raw) {
        const double z = pt.has_z ? pt.z : default_z;
        out.push_back(map_point_to_local(state, self, space, pt.x, pt.y, z, fn_name));
    }
    return out;
}

bool emit_mapped_arc_to_backend(
    lua_State* state,
    UiVm::Impl* self,
    UiCoordSpace space,
    double cx,
    double cy,
    double z,
    double r,
    double a0,
    double a1,
    bool ccw,
    bool* has_open_subpath,
    std::string* err) {
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(cx) || !is_finite_float_double(cy) || !is_finite_float_double(r) ||
            !is_finite_float_double(a0) || !is_finite_float_double(a1)) {
            luaL_error(state, "canvas arc arguments must be finite numbers in 32-bit float range");
        }
        *has_open_subpath = true;
        const float fcx = static_cast<float>(cx);
        const float fcy = static_cast<float>(cy);
        const float fr = static_cast<float>(r);
        self->expand_path_bounds(fcx - fr, fcy - fr);
        self->expand_path_bounds(fcx + fr, fcy + fr);
        return self->active_backend->canvas_arc(
            fcx,
            fcy,
            fr,
            static_cast<float>(a0),
            static_cast<float>(a1),
            ccw,
            err);
    }

    constexpr double kTwoPiD = 6.28318530717958647692;
    if (r == 0.0) {
        const auto [px, py] = map_point_to_local(state, self, space, cx, cy, z, "canvas arc center");
        self->expand_path_bounds(px, py);
        const bool ok = *has_open_subpath
            ? self->active_backend->canvas_line_to(px, py, err)
            : self->active_backend->canvas_move_to(px, py, err);
        *has_open_subpath = true;
        return ok;
    }

    double delta_d = a1 - a0;
    if (!std::isfinite(delta_d)) {
        if (err) *err = "vector arc angle delta must be finite";
        return false;
    }
    if (std::fabs(delta_d) >= kTwoPiD) {
        delta_d = ccw ? -kTwoPiD : kTwoPiD;
    } else if (!ccw) {
        if (delta_d < 0.0) {
            delta_d = std::fmod(delta_d, kTwoPiD);
            if (delta_d <= 0.0)
                delta_d += kTwoPiD;
        }
    } else {
        if (delta_d > 0.0) {
            delta_d = std::fmod(delta_d, kTwoPiD);
            if (delta_d >= 0.0)
                delta_d -= kTwoPiD;
        }
    }
    const double a0_mod = std::fmod(a0, kTwoPiD);
    const auto [pcx, pcy] = map_point_to_local(state, self, space, cx, cy, z, "canvas arc center");
    const auto [pxr, pyr] = map_point_to_local(state, self, space, cx + r, cy, z, "canvas arc rx");
    const auto [pxu, pyu] = map_point_to_local(state, self, space, cx, cy + r, z, "canvas arc ry");
    const double px_r = std::max(
        std::hypot(static_cast<double>(pxr - pcx), static_cast<double>(pyr - pcy)),
        std::hypot(static_cast<double>(pxu - pcx), static_cast<double>(pyu - pcy)));
    const double abs_sweep = std::fabs(delta_d);
    int steps = 0;
    if (abs_sweep > 0.0) {
        const double est = std::ceil(abs_sweep * std::max(8.0, std::sqrt(std::max(1.0, px_r)) * 2.5) / kTwoPiD);
        steps = static_cast<int>(std::clamp(est, 4.0, 256.0));
    }

    const auto [fx, fy] = map_point_to_local(
        state, self, space, cx + r * std::cos(a0_mod), cy + r * std::sin(a0_mod), z, "canvas arc start");
    self->expand_path_bounds(fx, fy);
    const bool first_ok = *has_open_subpath
        ? self->active_backend->canvas_line_to(fx, fy, err)
        : self->active_backend->canvas_move_to(fx, fy, err);
    if (!first_ok)
        return false;
    *has_open_subpath = true;

    for (int i = 1; i <= steps; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(steps);
        const double ang = a0_mod + delta_d * t;
        const auto [sx, sy] = map_point_to_local(
            state, self, space, cx + r * std::cos(ang), cy + r * std::sin(ang), z, "canvas arc point");
        self->expand_path_bounds(sx, sy);
        if (!self->active_backend->canvas_line_to(sx, sy, err))
            return false;
    }
    return true;
}

bool emit_recorded_path_cmd(
    lua_State* state,
    UiVm::Impl* self,
    const UiVm::Impl::RecordedPathCmd& cmd,
    UiCoordSpace space,
    double default_z,
    bool* has_open_subpath,
    std::string* err) {
    using Kind = UiVm::Impl::RecordedPathCmd::Kind;
    switch (cmd.kind) {
        case Kind::MoveTo: {
            const auto [px, py] = map_point_to_local(
                state, self, space, cmd.x0, cmd.y0, cmd.has_z0 ? cmd.z0 : default_z, "canvas move_to");
            self->expand_path_bounds(px, py);
            *has_open_subpath = true;
            return self->active_backend->canvas_move_to(px, py, err);
        }
        case Kind::LineTo: {
            const auto [px, py] = map_point_to_local(
                state, self, space, cmd.x0, cmd.y0, cmd.has_z0 ? cmd.z0 : default_z, "canvas line_to");
            self->expand_path_bounds(px, py);
            *has_open_subpath = true;
            return self->active_backend->canvas_line_to(px, py, err);
        }
        case Kind::QuadTo: {
            const auto [pcx, pcy] = map_point_to_local(
                state, self, space, cmd.x0, cmd.y0, cmd.has_z0 ? cmd.z0 : default_z, "canvas quad_to control");
            const auto [px, py] = map_point_to_local(
                state, self, space, cmd.x1, cmd.y1, cmd.has_z1 ? cmd.z1 : default_z, "canvas quad_to end");
            self->expand_path_bounds(pcx, pcy);
            self->expand_path_bounds(px, py);
            *has_open_subpath = true;
            return self->active_backend->canvas_quad_to(pcx, pcy, px, py, err);
        }
        case Kind::CubicTo: {
            const auto [pc1x, pc1y] = map_point_to_local(
                state, self, space, cmd.x0, cmd.y0, cmd.has_z0 ? cmd.z0 : default_z, "canvas cubic_to c1");
            const auto [pc2x, pc2y] = map_point_to_local(
                state, self, space, cmd.x1, cmd.y1, cmd.has_z1 ? cmd.z1 : default_z, "canvas cubic_to c2");
            const auto [px, py] = map_point_to_local(
                state, self, space, cmd.x2, cmd.y2, cmd.has_z2 ? cmd.z2 : default_z, "canvas cubic_to end");
            self->expand_path_bounds(pc1x, pc1y);
            self->expand_path_bounds(pc2x, pc2y);
            self->expand_path_bounds(px, py);
            *has_open_subpath = true;
            return self->active_backend->canvas_cubic_to(pc1x, pc1y, pc2x, pc2y, px, py, err);
        }
        case Kind::Arc:
            return emit_mapped_arc_to_backend(
                state,
                self,
                space,
                cmd.x0,
                cmd.y0,
                cmd.has_z0 ? cmd.z0 : default_z,
                cmd.x1,
                cmd.y1,
                cmd.z1,
                cmd.ccw,
                has_open_subpath,
                err);
        case Kind::ClosePath:
            self->active_backend->canvas_close_path();
            *has_open_subpath = false;
            return true;
    }
    return true;
}

void ensure_path_materialized(
    lua_State* state,
    UiVm::Impl* self,
    std::optional<UiCoordSpace> opt_space,
    std::optional<double> opt_z,
    const char* fn_name) {
    UiCoordSpace target_space = UiCoordSpace::Pixels;
    if (opt_space.has_value()) {
        target_space = *opt_space;
        validate_coord_space_for_scope(state, self, target_space);
    } else if (self->path_explicit_space.has_value()) {
        target_space = *self->path_explicit_space;
        validate_coord_space_for_scope(state, self, target_space);
    } else {
        target_space = self->active_coord_space;
        validate_coord_space_for_scope(state, self, target_space);
    }

    if (!self->plot_open && !self->scene_open)
        return;

    const double target_z = opt_z.value_or(
        self->path_explicit_space.has_value() ? self->path_explicit_z : 0.0);
    const bool need_remat =
        self->path_has_geometry &&
        (!self->path_materialized_space.has_value() ||
         target_space != *self->path_materialized_space ||
         (target_space == UiCoordSpace::World && target_z != self->path_materialized_z));
    if (need_remat) {
        self->active_backend->canvas_begin_path();
        self->path_has_bounds = false;
        self->path_min_x = self->path_max_x = self->path_min_y = self->path_max_y = 0.0f;
        bool has_open_sub = false;
        std::string err;
        for (const auto& cmd : self->recorded_path) {
            if (!emit_recorded_path_cmd(state, self, cmd, target_space, target_z, &has_open_sub, &err))
                check_canvas_backend_ok(state, false, err, fn_name);
        }
        self->path_materialized_space = target_space;
        self->path_materialized_z = target_z;
    }
    if (opt_space.has_value() || opt_z.has_value()) {
        self->path_explicit_space = target_space;
        self->path_explicit_z = target_z;
    }
}

void append_recorded_path_cmd(
    lua_State* state,
    UiVm::Impl* self,
    UiVm::Impl::RecordedPathCmd cmd,
    const char* fn_name) {
    if (!self->plot_open && !self->scene_open)
        return;
    self->check_guard(state, self->recorded_path_points_max_used + 1, self->limits.max_vector_path_points,
                      self->recorded_path_points_max_used, "recorded path points");
    cmd.space = self->active_coord_space;
    if (cmd.kind != UiVm::Impl::RecordedPathCmd::Kind::ClosePath) {
        if (!self->path_has_geometry) {
            self->path_has_geometry = true;
            self->path_materialized_space = cmd.space;
            self->path_materialized_z = 0.0;
        } else if (!self->path_materialized_space.has_value() ||
                   *self->path_materialized_space != cmd.space ||
                   (cmd.space == UiCoordSpace::World && self->path_materialized_z != 0.0)) {
            self->path_materialized_space.reset();
        }
    }
    self->recorded_path.push_back(cmd);
}

int l_canvas_begin(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    require_canvas_scope_creatable(state, self, "begin");
    self->consume_widget(state);

    std::size_t len = 0;
    const char* id = luaL_checklstring(state, 1, &len);
    const float w = check_finite_float(state, 2, "canvas width");
    const float h = check_finite_float(state, 3, "canvas height");
    if (w <= 0.0f || h <= 0.0f || w > kCanvasMaxDimension || h > kCanvasMaxDimension) {
        luaL_error(
            state,
            "canvas dimensions must be in (0, %.0f] (got %.1f x %.1f)",
            static_cast<double>(kCanvasMaxDimension),
            static_cast<double>(w),
            static_cast<double>(h));
    }

    finish_previous_canvas_if_open(self);

    const std::string_view id_sv(id, len);
    UiCanvasInput inp = self->active_backend->canvas_begin(id_sv, w, h);
    open_canvas_tracking(self, id_sv, /*explicit_scope=*/true);
    inp.hit = self->active_canvas_cached_hit;

    push_canvas_input_table(state, inp, /*include_tex=*/false);
    return 1;
}

int l_canvas_finish(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    require_canvas_scope_creatable(state, self, "finish");

    if (!self->canvas_reserved) {
        lua_pushnil(state);
        return 1;
    }

    const UiGesturePointer ptr = self->active_backend->gesture_pointer();
    const std::string scope_key = self->active_surface_scope_key();
    const std::string hit = self->active_backend->canvas_finish();
    if (!self->active_canvas_id.empty()) {
        self->staged_canvas_hits[self->active_canvas_id] = UiVm::Impl::CachedCanvasHit{
            hit, ptr.local_x, ptr.local_y, ptr.valid};
    }
    if (!scope_key.empty())
        self->gestures.end_scope(scope_key);
    self->canvas_reserved = false;
    self->canvas_explicit_scope = false;
    self->active_canvas_id.clear();
    self->active_canvas_cached_hit.clear();
    self->active_canvas_cached_hit_x = 0.0f;
    self->active_canvas_cached_hit_y = 0.0f;
    self->active_canvas_cached_hit_has_pos = false;
    self->active_coord_space = UiCoordSpace::Pixels;
    self->canvas_transform_depth = 0;
    self->reset_path_recording();

    if (!hit.empty())
        lua_pushlstring(state, hit.data(), hit.size());
    else
        lua_pushnil(state);
    return 1;
}

int l_canvas_hit(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.hit");

    const std::string hit = self->active_backend->canvas_hit();
    if (!hit.empty())
        lua_pushlstring(state, hit.data(), hit.size());
    else
        lua_pushnil(state);
    return 1;
}

int l_canvas_reserve(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    require_canvas_scope_creatable(state, self, "reserve");
    self->consume_widget(state);

    std::size_t len = 0;
    const char* id = luaL_checklstring(state, 1, &len);
    const float w = check_finite_float(state, 2, "canvas width");
    const float h = check_finite_float(state, 3, "canvas height");
    if (w <= 0.0f || h <= 0.0f || w > kCanvasMaxDimension || h > kCanvasMaxDimension) {
        luaL_error(
            state,
            "canvas dimensions must be in (0, %.0f] (got %.1f x %.1f)",
            static_cast<double>(kCanvasMaxDimension),
            static_cast<double>(w),
            static_cast<double>(h));
    }

    finish_previous_canvas_if_open(self);

    const std::string_view id_sv(id, len);
    const UiCanvasRect r = self->active_backend->canvas_reserve(id_sv, w, h);
    open_canvas_tracking(self, id_sv, /*explicit_scope=*/false);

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

    UiCanvasInput inp = self->active_backend->canvas_input();
    inp.hit = self->active_canvas_cached_hit;
    push_canvas_input_table(state, inp, /*include_tex=*/false);
    return 2;
}

int l_canvas_input(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.input");

    UiCanvasInput inp = self->active_backend->canvas_input();
    inp.hit = self->active_canvas_cached_hit;
    push_canvas_input_table(state, inp, /*include_tex=*/false);
    return 1;
}

int l_canvas_local_pointer(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.local_pointer");

    push_canvas_local_pointer_table(state, self->active_backend->canvas_local_pointer());
    return 1;
}

int l_canvas_set_space(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.set_space");

    std::size_t len = 0;
    const char* s = luaL_checklstring(state, 1, &len);
    const UiCoordSpace next_space =
        parse_coord_space_sv(state, std::string_view(s, len), "canvas coordinate space");
    validate_coord_space_for_scope(state, self, next_space);
    self->active_coord_space = next_space;
    return 0;
}

int l_canvas_get_space(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.get_space");

    lua_pushstring(state, coord_space_name(self->active_coord_space));
    return 1;
}

int l_canvas_with_space(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.with_space");

    std::size_t len = 0;
    const char* s = luaL_checklstring(state, 1, &len);
    const UiCoordSpace next_space =
        parse_coord_space_sv(state, std::string_view(s, len), "canvas coordinate space");
    validate_coord_space_for_scope(state, self, next_space);
    luaL_checktype(state, 2, LUA_TFUNCTION);

    struct SpaceScopeGuard {
        UiVm::Impl* impl;
        UiCoordSpace prev;
        bool saved_plot;
        bool saved_scene;
        bool saved_canvas;
        ~SpaceScopeGuard() {
            if (!impl)
                return;
            if (impl->plot_open == saved_plot &&
                impl->scene_open == saved_scene &&
                impl->canvas_reserved == saved_canvas) {
                impl->active_coord_space = prev;
            } else {
                impl->active_coord_space = UiCoordSpace::Pixels;
            }
        }
    } guard{self, self->active_coord_space, self->plot_open, self->scene_open, self->canvas_reserved};

    self->active_coord_space = next_space;
    lua_pushvalue(state, 2);
    lua_call(state, 0, 0);
    return 0;
}

int l_canvas_push_transform(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.push_transform");
    if (self->canvas_transform_depth >= self->limits.max_vector_transform_depth) {
        self->fail_guard(state, "vector transform stack limit exceeded (max " +
            std::to_string(self->limits.max_vector_transform_depth) + ")");
    }

    std::string err;
    const bool ok = self->active_backend->canvas_push_transform(&err);
    check_canvas_backend_ok(state, ok, err, "vector transform stack limit exceeded");
    ++self->canvas_transform_depth;
    return 0;
}

int l_canvas_pop_transform(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.pop_transform");
    if (self->canvas_transform_depth == 0)
        luaL_error(state, "vector transform stack underflow");

    std::string err;
    const bool ok = self->active_backend->canvas_pop_transform(&err);
    check_canvas_backend_ok(state, ok, err, "vector transform stack underflow");
    --self->canvas_transform_depth;
    return 0;
}

int l_canvas_reset_transform(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.reset_transform");
    self->active_backend->canvas_reset_transform();
    return 0;
}

int l_canvas_translate(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.translate");

    const float dx = check_finite_float(state, 1, "canvas translate dx");
    const float dy = check_finite_float(state, 2, "canvas translate dy");
    std::string err;
    const bool ok = self->active_backend->canvas_translate(dx, dy, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.translate failed");
    return 0;
}

int l_canvas_rotate(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.rotate");

    const float radians = check_finite_float(state, 1, "canvas rotate radians");
    std::string err;
    const bool ok = self->active_backend->canvas_rotate(radians, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.rotate failed");
    return 0;
}

int l_canvas_scale(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.scale");

    const float sx = check_finite_float(state, 1, "canvas scale sx");
    const float sy = opt_finite_float(state, 2, sx, "canvas scale sy");
    std::string err;
    const bool ok = self->active_backend->canvas_scale(sx, sy, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.scale failed");
    return 0;
}

int l_canvas_to_local(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.to_local");

    const float sx = check_finite_float(state, 1, "canvas to_local sx");
    const float sy = check_finite_float(state, 2, "canvas to_local sy");
    const auto [lx, ly] = self->active_backend->canvas_to_local(sx, sy);
    lua_pushnumber(state, static_cast<double>(lx));
    lua_pushnumber(state, static_cast<double>(ly));
    return 2;
}

int l_canvas_to_screen(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.to_screen");

    const float lx = check_finite_float(state, 1, "canvas to_screen lx");
    const float ly = check_finite_float(state, 2, "canvas to_screen ly");
    const auto [sx, sy] = self->active_backend->canvas_to_screen(lx, ly);
    lua_pushnumber(state, static_cast<double>(sx));
    lua_pushnumber(state, static_cast<double>(sy));
    return 2;
}

int l_canvas_begin_path(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.begin_path");
    self->active_backend->canvas_begin_path();
    self->reset_path_recording();
    return 0;
}

int l_canvas_move_to(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.move_to");

    const double x = check_finite_number(state, 1, "canvas move_to x");
    const double y = check_finite_number(state, 2, "canvas move_to y");
    const bool has_z = !lua_isnoneornil(state, 3);
    const double z = has_z ? check_finite_number(state, 3, "canvas move_to z") : 0.0;

    UiVm::Impl::RecordedPathCmd cmd;
    cmd.kind = UiVm::Impl::RecordedPathCmd::Kind::MoveTo;
    cmd.x0 = x;
    cmd.y0 = y;
    cmd.z0 = z;
    cmd.has_z0 = has_z;
    append_recorded_path_cmd(state, self, cmd, "canvas.move_to");

    std::string err;
    const bool ok = emit_recorded_path_cmd(
        state, self, cmd, self->active_coord_space, 0.0, &self->recorded_path_has_open_subpath, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.move_to failed");
    return 0;
}

int l_canvas_line_to(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.line_to");

    const double x = check_finite_number(state, 1, "canvas line_to x");
    const double y = check_finite_number(state, 2, "canvas line_to y");
    const bool has_z = !lua_isnoneornil(state, 3);
    const double z = has_z ? check_finite_number(state, 3, "canvas line_to z") : 0.0;

    UiVm::Impl::RecordedPathCmd cmd;
    cmd.kind = UiVm::Impl::RecordedPathCmd::Kind::LineTo;
    cmd.x0 = x;
    cmd.y0 = y;
    cmd.z0 = z;
    cmd.has_z0 = has_z;
    append_recorded_path_cmd(state, self, cmd, "canvas.line_to");

    std::string err;
    const bool ok = emit_recorded_path_cmd(
        state, self, cmd, self->active_coord_space, 0.0, &self->recorded_path_has_open_subpath, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.line_to failed");
    return 0;
}

int l_canvas_quad_to(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.quad_to");

    const double cx = check_finite_number(state, 1, "canvas quad_to cx");
    const double cy = check_finite_number(state, 2, "canvas quad_to cy");
    const double x = check_finite_number(state, 3, "canvas quad_to x");
    const double y = check_finite_number(state, 4, "canvas quad_to y");
    const bool has_cz = !lua_isnoneornil(state, 5);
    const double cz = has_cz ? check_finite_number(state, 5, "canvas quad_to cz") : 0.0;
    const bool has_z_arg = !lua_isnoneornil(state, 6);
    const double z = has_z_arg ? check_finite_number(state, 6, "canvas quad_to z") : cz;
    const bool has_z = has_z_arg || has_cz;

    UiVm::Impl::RecordedPathCmd cmd;
    cmd.kind = UiVm::Impl::RecordedPathCmd::Kind::QuadTo;
    cmd.x0 = cx;
    cmd.y0 = cy;
    cmd.z0 = cz;
    cmd.has_z0 = has_cz;
    cmd.x1 = x;
    cmd.y1 = y;
    cmd.z1 = z;
    cmd.has_z1 = has_z;
    append_recorded_path_cmd(state, self, cmd, "canvas.quad_to");

    std::string err;
    const bool ok = emit_recorded_path_cmd(
        state, self, cmd, self->active_coord_space, 0.0, &self->recorded_path_has_open_subpath, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.quad_to failed");
    return 0;
}

int l_canvas_cubic_to(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.cubic_to");

    const double c1x = check_finite_number(state, 1, "canvas cubic_to c1x");
    const double c1y = check_finite_number(state, 2, "canvas cubic_to c1y");
    const double c2x = check_finite_number(state, 3, "canvas cubic_to c2x");
    const double c2y = check_finite_number(state, 4, "canvas cubic_to c2y");
    const double x = check_finite_number(state, 5, "canvas cubic_to x");
    const double y = check_finite_number(state, 6, "canvas cubic_to y");
    const bool has_c1z = !lua_isnoneornil(state, 7);
    const double c1z = has_c1z ? check_finite_number(state, 7, "canvas cubic_to c1z") : 0.0;
    const bool has_c2z_arg = !lua_isnoneornil(state, 8);
    const double c2z = has_c2z_arg ? check_finite_number(state, 8, "canvas cubic_to c2z") : c1z;
    const bool has_c2z = has_c2z_arg || has_c1z;
    const bool has_z_arg = !lua_isnoneornil(state, 9);
    const double z = has_z_arg ? check_finite_number(state, 9, "canvas cubic_to z") : c2z;
    const bool has_z = has_z_arg || has_c2z;

    UiVm::Impl::RecordedPathCmd cmd;
    cmd.kind = UiVm::Impl::RecordedPathCmd::Kind::CubicTo;
    cmd.x0 = c1x;
    cmd.y0 = c1y;
    cmd.z0 = c1z;
    cmd.has_z0 = has_c1z;
    cmd.x1 = c2x;
    cmd.y1 = c2y;
    cmd.z1 = c2z;
    cmd.has_z1 = has_c2z;
    cmd.x2 = x;
    cmd.y2 = y;
    cmd.z2 = z;
    cmd.has_z2 = has_z;
    append_recorded_path_cmd(state, self, cmd, "canvas.cubic_to");

    std::string err;
    const bool ok = emit_recorded_path_cmd(
        state, self, cmd, self->active_coord_space, 0.0, &self->recorded_path_has_open_subpath, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.cubic_to failed");
    return 0;
}

int l_canvas_arc(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.arc");

    const double cx = check_finite_number(state, 1, "canvas arc cx");
    const double cy = check_finite_number(state, 2, "canvas arc cy");
    const double r = check_finite_number(state, 3, "canvas arc r");
    if (r < 0.0)
        luaL_error(state, "canvas arc radius must be non-negative");
    const double a0 = check_finite_number(state, 4, "canvas arc a0");
    const double a1 = check_finite_number(state, 5, "canvas arc a1");
    bool ccw = false;
    if (!lua_isnoneornil(state, 6)) {
        luaL_checktype(state, 6, LUA_TBOOLEAN);
        ccw = (lua_toboolean(state, 6) != 0);
    }
    const bool has_z = !lua_isnoneornil(state, 7);
    const double z = has_z ? check_finite_number(state, 7, "canvas arc z") : 0.0;

    UiVm::Impl::RecordedPathCmd cmd;
    cmd.kind = UiVm::Impl::RecordedPathCmd::Kind::Arc;
    cmd.x0 = cx;
    cmd.y0 = cy;
    cmd.z0 = z;
    cmd.has_z0 = has_z;
    cmd.x1 = r;
    cmd.y1 = a0;
    cmd.z1 = a1;
    cmd.ccw = ccw;
    append_recorded_path_cmd(state, self, cmd, "canvas.arc");

    std::string err;
    const bool ok = emit_recorded_path_cmd(
        state, self, cmd, self->active_coord_space, 0.0, &self->recorded_path_has_open_subpath, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.arc failed");
    return 0;
}

int l_canvas_close_path(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.close_path");

    UiVm::Impl::RecordedPathCmd cmd;
    cmd.kind = UiVm::Impl::RecordedPathCmd::Kind::ClosePath;
    append_recorded_path_cmd(state, self, cmd, "canvas.close_path");
    self->recorded_path_has_open_subpath = false;
    self->active_backend->canvas_close_path();
    return 0;
}

int l_canvas_fill(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const std::uint32_t color = check_color_u32(state, 1);
    UiCanvasFillOptions opts;
    bool has_opts = false;
    parse_canvas_fill_opts(state, 2, &opts, &has_opts);
    ensure_path_materialized(state, self, opts.space, opts.z, "canvas.fill failed");

    std::string err;
    const bool ok = self->active_backend->canvas_fill(color, opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.fill failed");
    if (opts.key.has_value() && self->path_has_bounds) {
        register_mark_local_px(
            self,
            opts.key,
            opts.key_space,
            0.5f * (self->path_min_x + self->path_max_x),
            0.5f * (self->path_min_y + self->path_max_y));
    }
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_stroke(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const std::uint32_t color = check_color_u32(state, 1);
    const float thickness =
        std::max(0.0f, opt_finite_float(state, 2, 1.0f, "canvas stroke thickness"));
    UiCanvasStrokeOptions opts;
    bool has_opts = false;
    parse_canvas_stroke_opts(state, 3, &opts, &has_opts);
    ensure_path_materialized(state, self, opts.space, opts.z, "canvas.stroke failed");

    std::string err;
    const bool ok = self->active_backend->canvas_stroke(color, thickness, opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.stroke failed");
    if (opts.key.has_value() && self->path_has_bounds) {
        register_mark_local_px(
            self,
            opts.key,
            opts.key_space,
            0.5f * (self->path_min_x + self->path_max_x),
            0.5f * (self->path_min_y + self->path_max_y));
    }
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_polygon(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const std::vector<CanvasPoint3D> raw_pts = parse_canvas_points(state, 1, "canvas polygon");
    const std::uint32_t color = check_color_u32(state, 2);
    UiCanvasFillOptions opts;
    bool has_opts = false;
    parse_canvas_fill_opts(state, 3, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    const std::vector<std::pair<float, float>> pts =
        map_canvas_points_to_local(state, self, space, raw_pts, opts.z.value_or(0.0), "canvas polygon");

    std::string err;
    const bool ok = self->active_backend->canvas_polygon(pts.data(), pts.size(), color, opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.polygon failed");
    if (opts.key.has_value() && !pts.empty()) {
        float min_x = pts[0].first, max_x = pts[0].first;
        float min_y = pts[0].second, max_y = pts[0].second;
        for (std::size_t i = 1; i < pts.size(); ++i) {
            min_x = std::min(min_x, pts[i].first);
            max_x = std::max(max_x, pts[i].first);
            min_y = std::min(min_y, pts[i].second);
            max_y = std::max(max_y, pts[i].second);
        }
        register_mark_local_px(self, opts.key, opts.key_space, 0.5f * (min_x + max_x), 0.5f * (min_y + max_y));
    }
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_polyline(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const std::vector<CanvasPoint3D> raw_pts = parse_canvas_points(state, 1, "canvas polyline");
    const std::uint32_t color = check_color_u32(state, 2);

    bool closed = false;
    if (!lua_isnoneornil(state, 3)) {
        luaL_checktype(state, 3, LUA_TBOOLEAN);
        closed = (lua_toboolean(state, 3) != 0);
    }

    const float thickness =
        std::max(0.0f, opt_finite_float(state, 4, 1.0f, "canvas polyline thickness"));
    UiCanvasStrokeOptions opts;
    bool has_opts = false;
    parse_canvas_stroke_opts(state, 5, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    const std::vector<std::pair<float, float>> pts =
        map_canvas_points_to_local(state, self, space, raw_pts, opts.z.value_or(0.0), "canvas polyline");

    std::string err;
    const bool ok = self->active_backend->canvas_polyline_ex(
        pts.data(), pts.size(), color, closed, thickness, opts, has_opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.polyline failed");
    if (opts.key.has_value() && !pts.empty()) {
        float min_x = pts[0].first, max_x = pts[0].first;
        float min_y = pts[0].second, max_y = pts[0].second;
        for (std::size_t i = 1; i < pts.size(); ++i) {
            min_x = std::min(min_x, pts[i].first);
            max_x = std::max(max_x, pts[i].first);
            min_y = std::min(min_y, pts[i].second);
            max_y = std::max(max_y, pts[i].second);
        }
        register_mark_local_px(self, opts.key, opts.key_space, 0.5f * (min_x + max_x), 0.5f * (min_y + max_y));
    }
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_line(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double x1 = check_finite_number(state, 1, "canvas line x1");
    const double y1 = check_finite_number(state, 2, "canvas line y1");
    const double x2 = check_finite_number(state, 3, "canvas line x2");
    const double y2 = check_finite_number(state, 4, "canvas line y2");
    const std::uint32_t color = check_color_u32(state, 5);
    const float thickness =
        std::max(0.0f, opt_finite_float(state, 6, 1.0f, "canvas line thickness"));
    UiCanvasStrokeOptions opts;
    bool has_opts = false;
    parse_canvas_stroke_opts(state, 7, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    const double z = opts.z.value_or(0.0);
    const auto [px1, py1] = map_point_to_local(state, self, space, x1, y1, z, "canvas line p1");
    const auto [px2, py2] = map_point_to_local(state, self, space, x2, y2, z, "canvas line p2");

    std::string err;
    const bool ok = self->active_backend->canvas_line_ex(
        px1, py1, px2, py2, color, thickness, opts, has_opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.line failed");
    register_mark_local_px(self, opts.key, opts.key_space, 0.5f * (px1 + px2), 0.5f * (py1 + py2));
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_bezier_cubic(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double x0 = check_finite_number(state, 1, "canvas bezier_cubic x0");
    const double y0 = check_finite_number(state, 2, "canvas bezier_cubic y0");
    const double c1x = check_finite_number(state, 3, "canvas bezier_cubic c1x");
    const double c1y = check_finite_number(state, 4, "canvas bezier_cubic c1y");
    const double c2x = check_finite_number(state, 5, "canvas bezier_cubic c2x");
    const double c2y = check_finite_number(state, 6, "canvas bezier_cubic c2y");
    const double x3 = check_finite_number(state, 7, "canvas bezier_cubic x3");
    const double y3 = check_finite_number(state, 8, "canvas bezier_cubic y3");
    const std::uint32_t color = check_color_u32(state, 9);
    const float thickness =
        std::max(0.0f, opt_finite_float(state, 10, 1.0f, "canvas bezier_cubic thickness"));
    UiCanvasStrokeOptions opts;
    bool has_opts = false;
    parse_canvas_stroke_opts(state, 11, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    const double z = opts.z.value_or(0.0);
    const auto [px0, py0] = map_point_to_local(state, self, space, x0, y0, z, "canvas bezier_cubic p0");
    const auto [pc1x, pc1y] = map_point_to_local(state, self, space, c1x, c1y, z, "canvas bezier_cubic c1");
    const auto [pc2x, pc2y] = map_point_to_local(state, self, space, c2x, c2y, z, "canvas bezier_cubic c2");
    const auto [px3, py3] = map_point_to_local(state, self, space, x3, y3, z, "canvas bezier_cubic p3");

    std::string err;
    const bool ok = self->active_backend->canvas_bezier_cubic(
        px0, py0, pc1x, pc1y, pc2x, pc2y, px3, py3, color, thickness, opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.bezier_cubic failed");
    register_mark_local_px(
        self,
        opts.key,
        opts.key_space,
        0.125f * px0 + 0.375f * pc1x + 0.375f * pc2x + 0.125f * px3,
        0.125f * py0 + 0.375f * pc1y + 0.375f * pc2y + 0.125f * py3);
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_bezier_quad(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double x0 = check_finite_number(state, 1, "canvas bezier_quad x0");
    const double y0 = check_finite_number(state, 2, "canvas bezier_quad y0");
    const double cx = check_finite_number(state, 3, "canvas bezier_quad cx");
    const double cy = check_finite_number(state, 4, "canvas bezier_quad cy");
    const double x2 = check_finite_number(state, 5, "canvas bezier_quad x2");
    const double y2 = check_finite_number(state, 6, "canvas bezier_quad y2");
    const std::uint32_t color = check_color_u32(state, 7);
    const float thickness =
        std::max(0.0f, opt_finite_float(state, 8, 1.0f, "canvas bezier_quad thickness"));
    UiCanvasStrokeOptions opts;
    bool has_opts = false;
    parse_canvas_stroke_opts(state, 9, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    const double z = opts.z.value_or(0.0);
    const auto [px0, py0] = map_point_to_local(state, self, space, x0, y0, z, "canvas bezier_quad p0");
    const auto [pcx, pcy] = map_point_to_local(state, self, space, cx, cy, z, "canvas bezier_quad c");
    const auto [px2, py2] = map_point_to_local(state, self, space, x2, y2, z, "canvas bezier_quad p2");

    std::string err;
    const bool ok = self->active_backend->canvas_bezier_quad(
        px0, py0, pcx, pcy, px2, py2, color, thickness, opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.bezier_quad failed");
    register_mark_local_px(
        self,
        opts.key,
        opts.key_space,
        0.25f * px0 + 0.5f * pcx + 0.25f * px2,
        0.25f * py0 + 0.5f * pcy + 0.25f * py2);
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_rect(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double x = check_finite_number(state, 1, "canvas rect x");
    const double y = check_finite_number(state, 2, "canvas rect y");
    const double w = check_finite_number(state, 3, "canvas rect w");
    const double h = check_finite_number(state, 4, "canvas rect h");
    const std::uint32_t color = check_color_u32(state, 5);
    const float thickness =
        std::max(0.0f, opt_finite_float(state, 6, 1.0f, "canvas rect thickness"));
    UiCanvasStrokeOptions opts;
    bool has_opts = false;
    parse_canvas_stroke_opts(state, 7, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    std::string err;
    bool ok = true;
    float mark_cx = 0.0f;
    float mark_cy = 0.0f;
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(x) || !is_finite_float_double(y) ||
            !is_finite_float_double(w) || !is_finite_float_double(h)) {
            luaL_error(state, "canvas rect coordinates must be finite numbers in 32-bit float range");
        }
        const float fx = static_cast<float>(x);
        const float fy = static_cast<float>(y);
        const float fw = static_cast<float>(w);
        const float fh = static_cast<float>(h);
        mark_cx = fx + 0.5f * fw;
        mark_cy = fy + 0.5f * fh;
        ok = self->active_backend->canvas_rect_ex(
            fx, fy, fw, fh, color, thickness, opts, has_opts, &err);
    } else if (space == UiCoordSpace::Plot) {
        const auto [p0x, p0y] = map_point_to_local(state, self, space, x, y, 0.0, "canvas rect p0");
        const auto [p1x, p1y] = map_point_to_local(state, self, space, x + w, y + h, 0.0, "canvas rect p1");
        mark_cx = 0.5f * (p0x + p1x);
        mark_cy = 0.5f * (p0y + p1y);
        ok = self->active_backend->canvas_rect_ex(
            std::min(p0x, p1x),
            std::min(p0y, p1y),
            std::fabs(p1x - p0x),
            std::fabs(p1y - p0y),
            color,
            thickness,
            opts,
            true,
            &err);
    } else {
        const double z = opts.z.value_or(0.0);
        const std::pair<float, float> corners[4] = {
            map_point_to_local(state, self, space, x, y, z, "canvas rect c0"),
            map_point_to_local(state, self, space, x + w, y, z, "canvas rect c1"),
            map_point_to_local(state, self, space, x + w, y + h, z, "canvas rect c2"),
            map_point_to_local(state, self, space, x, y + h, z, "canvas rect c3"),
        };
        mark_cx = 0.25f * (corners[0].first + corners[1].first + corners[2].first + corners[3].first);
        mark_cy = 0.25f * (corners[0].second + corners[1].second + corners[2].second + corners[3].second);
        const bool axis_aligned =
            std::fabs(corners[0].second - corners[1].second) < 1e-3f &&
            std::fabs(corners[1].first - corners[2].first) < 1e-3f &&
            std::fabs(corners[2].second - corners[3].second) < 1e-3f &&
            std::fabs(corners[3].first - corners[0].first) < 1e-3f;
        if (axis_aligned) {
            const float rx = std::min(corners[0].first, corners[2].first);
            const float ry = std::min(corners[0].second, corners[2].second);
            const float rw = std::fabs(corners[2].first - corners[0].first);
            const float rh = std::fabs(corners[2].second - corners[0].second);
            ok = self->active_backend->canvas_rect_ex(rx, ry, rw, rh, color, thickness, opts, true, &err);
        } else {
            ok = self->active_backend->canvas_polyline_ex(
                corners, 4, color, /*closed=*/true, thickness, opts, true, &err);
        }
    }
    check_canvas_backend_ok(state, ok, err, "canvas.rect failed");
    register_mark_local_px(self, opts.key, opts.key_space, mark_cx, mark_cy);
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_rect_filled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double x = check_finite_number(state, 1, "canvas rect_filled x");
    const double y = check_finite_number(state, 2, "canvas rect_filled y");
    const double w = check_finite_number(state, 3, "canvas rect_filled w");
    const double h = check_finite_number(state, 4, "canvas rect_filled h");
    const std::uint32_t color = check_color_u32(state, 5);
    UiCanvasFillOptions opts;
    bool has_opts = false;
    parse_canvas_fill_opts(state, 6, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    std::string err;
    bool ok = true;
    float mark_cx = 0.0f;
    float mark_cy = 0.0f;
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(x) || !is_finite_float_double(y) ||
            !is_finite_float_double(w) || !is_finite_float_double(h)) {
            luaL_error(state, "canvas rect_filled coordinates must be finite numbers in 32-bit float range");
        }
        const float fx = static_cast<float>(x);
        const float fy = static_cast<float>(y);
        const float fw = static_cast<float>(w);
        const float fh = static_cast<float>(h);
        mark_cx = fx + 0.5f * fw;
        mark_cy = fy + 0.5f * fh;
        ok = self->active_backend->canvas_rect_filled_ex(
            fx, fy, fw, fh, color, opts, has_opts, &err);
    } else if (space == UiCoordSpace::Plot) {
        const auto [p0x, p0y] = map_point_to_local(state, self, space, x, y, 0.0, "canvas rect_filled p0");
        const auto [p1x, p1y] = map_point_to_local(state, self, space, x + w, y + h, 0.0, "canvas rect_filled p1");
        mark_cx = 0.5f * (p0x + p1x);
        mark_cy = 0.5f * (p0y + p1y);
        ok = self->active_backend->canvas_rect_filled_ex(
            std::min(p0x, p1x),
            std::min(p0y, p1y),
            std::fabs(p1x - p0x),
            std::fabs(p1y - p0y),
            color,
            opts,
            true,
            &err);
    } else {
        const double z = opts.z.value_or(0.0);
        const std::pair<float, float> corners[4] = {
            map_point_to_local(state, self, space, x, y, z, "canvas rect_filled c0"),
            map_point_to_local(state, self, space, x + w, y, z, "canvas rect_filled c1"),
            map_point_to_local(state, self, space, x + w, y + h, z, "canvas rect_filled c2"),
            map_point_to_local(state, self, space, x, y + h, z, "canvas rect_filled c3"),
        };
        mark_cx = 0.25f * (corners[0].first + corners[1].first + corners[2].first + corners[3].first);
        mark_cy = 0.25f * (corners[0].second + corners[1].second + corners[2].second + corners[3].second);
        const bool axis_aligned =
            std::fabs(corners[0].second - corners[1].second) < 1e-3f &&
            std::fabs(corners[1].first - corners[2].first) < 1e-3f &&
            std::fabs(corners[2].second - corners[3].second) < 1e-3f &&
            std::fabs(corners[3].first - corners[0].first) < 1e-3f;
        if (axis_aligned) {
            const float rx = std::min(corners[0].first, corners[2].first);
            const float ry = std::min(corners[0].second, corners[2].second);
            const float rw = std::fabs(corners[2].first - corners[0].first);
            const float rh = std::fabs(corners[2].second - corners[0].second);
            ok = self->active_backend->canvas_rect_filled_ex(rx, ry, rw, rh, color, opts, true, &err);
        } else {
            ok = self->active_backend->canvas_polygon(corners, 4, color, opts, &err);
        }
    }
    check_canvas_backend_ok(state, ok, err, "canvas.rect_filled failed");
    register_mark_local_px(self, opts.key, opts.key_space, mark_cx, mark_cy);
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_rounded_rect(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double x = check_finite_number(state, 1, "canvas rounded_rect x");
    const double y = check_finite_number(state, 2, "canvas rounded_rect y");
    const double w = check_finite_number(state, 3, "canvas rounded_rect w");
    const double h = check_finite_number(state, 4, "canvas rounded_rect h");
    const float r = check_finite_float(state, 5, "canvas rounded_rect r");
    const std::uint32_t color = check_color_u32(state, 6);
    const float thickness =
        std::max(0.0f, opt_finite_float(state, 7, 1.0f, "canvas rounded_rect thickness"));
    UiCanvasStrokeOptions opts;
    bool has_opts = false;
    parse_canvas_stroke_opts(state, 8, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    float rx = 0.0f;
    float ry = 0.0f;
    float rw = 0.0f;
    float rh = 0.0f;
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(x) || !is_finite_float_double(y) ||
            !is_finite_float_double(w) || !is_finite_float_double(h)) {
            luaL_error(state, "canvas rounded_rect coordinates must be finite numbers in 32-bit float range");
        }
        rx = static_cast<float>(x);
        ry = static_cast<float>(y);
        rw = static_cast<float>(w);
        rh = static_cast<float>(h);
    } else {
        const double z = opts.z.value_or(0.0);
        const auto [p0x, p0y] = map_point_to_local(state, self, space, x, y, z, "canvas rounded_rect p0");
        const auto [p1x, p1y] = map_point_to_local(state, self, space, x + w, y + h, z, "canvas rounded_rect p1");
        rx = std::min(p0x, p1x);
        ry = std::min(p0y, p1y);
        rw = std::fabs(p1x - p0x);
        rh = std::fabs(p1y - p0y);
    }

    std::string err;
    const bool ok = self->active_backend->canvas_rounded_rect(
        rx, ry, rw, rh, r, color, thickness, opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.rounded_rect failed");
    register_mark_local_px(self, opts.key, opts.key_space, rx + 0.5f * rw, ry + 0.5f * rh);
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_rounded_rect_filled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double x = check_finite_number(state, 1, "canvas rounded_rect_filled x");
    const double y = check_finite_number(state, 2, "canvas rounded_rect_filled y");
    const double w = check_finite_number(state, 3, "canvas rounded_rect_filled w");
    const double h = check_finite_number(state, 4, "canvas rounded_rect_filled h");
    const float r = check_finite_float(state, 5, "canvas rounded_rect_filled r");
    const std::uint32_t color = check_color_u32(state, 6);
    UiCanvasFillOptions opts;
    bool has_opts = false;
    parse_canvas_fill_opts(state, 7, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    float rx = 0.0f;
    float ry = 0.0f;
    float rw = 0.0f;
    float rh = 0.0f;
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(x) || !is_finite_float_double(y) ||
            !is_finite_float_double(w) || !is_finite_float_double(h)) {
            luaL_error(state, "canvas rounded_rect_filled coordinates must be finite numbers in 32-bit float range");
        }
        rx = static_cast<float>(x);
        ry = static_cast<float>(y);
        rw = static_cast<float>(w);
        rh = static_cast<float>(h);
    } else {
        const double z = opts.z.value_or(0.0);
        const auto [p0x, p0y] = map_point_to_local(state, self, space, x, y, z, "canvas rounded_rect_filled p0");
        const auto [p1x, p1y] = map_point_to_local(state, self, space, x + w, y + h, z, "canvas rounded_rect_filled p1");
        rx = std::min(p0x, p1x);
        ry = std::min(p0y, p1y);
        rw = std::fabs(p1x - p0x);
        rh = std::fabs(p1y - p0y);
    }

    std::string err;
    const bool ok = self->active_backend->canvas_rounded_rect_filled(
        rx, ry, rw, rh, r, color, opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.rounded_rect_filled failed");
    register_mark_local_px(self, opts.key, opts.key_space, rx + 0.5f * rw, ry + 0.5f * rh);
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_circle(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double cx = check_finite_number(state, 1, "canvas circle cx");
    const double cy = check_finite_number(state, 2, "canvas circle cy");
    const double r = check_finite_number(state, 3, "canvas circle r");
    const std::uint32_t color = check_color_u32(state, 4);
    const float thickness =
        std::max(0.0f, opt_finite_float(state, 5, 1.0f, "canvas circle thickness"));
    UiCanvasStrokeOptions opts;
    bool has_opts = false;
    parse_canvas_stroke_opts(state, 6, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    std::string err;
    bool ok = true;
    float mark_cx = 0.0f;
    float mark_cy = 0.0f;
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(cx) || !is_finite_float_double(cy) || !is_finite_float_double(r))
            luaL_error(state, "canvas circle coordinates must be finite numbers in 32-bit float range");
        mark_cx = static_cast<float>(cx);
        mark_cy = static_cast<float>(cy);
        ok = self->active_backend->canvas_circle_ex(
            mark_cx,
            mark_cy,
            static_cast<float>(r),
            color,
            thickness,
            opts,
            has_opts,
            &err);
    } else {
        const double z = opts.z.value_or(0.0);
        const auto [pcx, pcy] = map_point_to_local(state, self, space, cx, cy, z, "canvas circle center");
        mark_cx = pcx;
        mark_cy = pcy;
        if (opts.screen_space || r <= 0.0) {
            if (!is_finite_float_double(r))
                luaL_error(state, "canvas circle r must be a finite number in 32-bit float range");
            ok = self->active_backend->canvas_circle_ex(
                pcx, pcy, static_cast<float>(r), color, thickness, opts, true, &err);
        } else {
            const auto [px, py] = map_point_to_local(state, self, space, cx + r, cy, z, "canvas circle rx");
            const auto [ux, uy] = map_point_to_local(state, self, space, cx, cy + r, z, "canvas circle ry");
            const float prx = std::hypot(px - pcx, py - pcy);
            const float pry = std::hypot(ux - pcx, uy - pcy);
            ok = self->active_backend->canvas_ellipse(pcx, pcy, prx, pry, color, thickness, opts, &err);
        }
    }
    check_canvas_backend_ok(state, ok, err, "canvas.circle failed");
    register_mark_local_px(self, opts.key, opts.key_space, mark_cx, mark_cy);
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_circle_filled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double cx = check_finite_number(state, 1, "canvas circle_filled cx");
    const double cy = check_finite_number(state, 2, "canvas circle_filled cy");
    const double r = check_finite_number(state, 3, "canvas circle_filled r");
    const std::uint32_t color = check_color_u32(state, 4);
    UiCanvasFillOptions opts;
    bool has_opts = false;
    parse_canvas_fill_opts(state, 5, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    std::string err;
    bool ok = true;
    float mark_cx = 0.0f;
    float mark_cy = 0.0f;
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(cx) || !is_finite_float_double(cy) || !is_finite_float_double(r))
            luaL_error(state, "canvas circle_filled coordinates must be finite numbers in 32-bit float range");
        mark_cx = static_cast<float>(cx);
        mark_cy = static_cast<float>(cy);
        ok = self->active_backend->canvas_circle_filled_ex(
            mark_cx,
            mark_cy,
            static_cast<float>(r),
            color,
            opts,
            has_opts,
            &err);
    } else {
        const double z = opts.z.value_or(0.0);
        const auto [pcx, pcy] = map_point_to_local(state, self, space, cx, cy, z, "canvas circle_filled center");
        mark_cx = pcx;
        mark_cy = pcy;
        if (opts.screen_space || r <= 0.0) {
            if (!is_finite_float_double(r))
                luaL_error(state, "canvas circle_filled r must be a finite number in 32-bit float range");
            ok = self->active_backend->canvas_circle_filled_ex(
                pcx, pcy, static_cast<float>(r), color, opts, true, &err);
        } else {
            const auto [px, py] = map_point_to_local(state, self, space, cx + r, cy, z, "canvas circle_filled rx");
            const auto [ux, uy] = map_point_to_local(state, self, space, cx, cy + r, z, "canvas circle_filled ry");
            const float prx = std::hypot(px - pcx, py - pcy);
            const float pry = std::hypot(ux - pcx, uy - pcy);
            ok = self->active_backend->canvas_ellipse_filled(pcx, pcy, prx, pry, color, opts, &err);
        }
    }
    check_canvas_backend_ok(state, ok, err, "canvas.circle_filled failed");
    register_mark_local_px(self, opts.key, opts.key_space, mark_cx, mark_cy);
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_ellipse(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double cx = check_finite_number(state, 1, "canvas ellipse cx");
    const double cy = check_finite_number(state, 2, "canvas ellipse cy");
    const double rx = check_finite_number(state, 3, "canvas ellipse rx");
    const double ry = check_finite_number(state, 4, "canvas ellipse ry");
    const std::uint32_t color = check_color_u32(state, 5);
    const float thickness =
        std::max(0.0f, opt_finite_float(state, 6, 1.0f, "canvas ellipse thickness"));
    UiCanvasStrokeOptions opts;
    bool has_opts = false;
    parse_canvas_stroke_opts(state, 7, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    float pcx = 0.0f;
    float pcy = 0.0f;
    float prx = 0.0f;
    float pry = 0.0f;
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(cx) || !is_finite_float_double(cy) ||
            !is_finite_float_double(rx) || !is_finite_float_double(ry)) {
            luaL_error(state, "canvas ellipse coordinates must be finite numbers in 32-bit float range");
        }
        pcx = static_cast<float>(cx);
        pcy = static_cast<float>(cy);
        prx = static_cast<float>(rx);
        pry = static_cast<float>(ry);
    } else {
        const double z = opts.z.value_or(0.0);
        const auto c = map_point_to_local(state, self, space, cx, cy, z, "canvas ellipse center");
        pcx = c.first;
        pcy = c.second;
        if (opts.screen_space) {
            if (!is_finite_float_double(rx) || !is_finite_float_double(ry))
                luaL_error(state, "canvas ellipse radii must be finite numbers in 32-bit float range");
            prx = static_cast<float>(rx);
            pry = static_cast<float>(ry);
        } else {
            if (rx > 0.0) {
                const auto [px, py] = map_point_to_local(state, self, space, cx + rx, cy, z, "canvas ellipse rx");
                prx = std::hypot(px - pcx, py - pcy);
            } else {
                prx = static_cast<float>(rx);
            }
            if (ry > 0.0) {
                const auto [ux, uy] = map_point_to_local(state, self, space, cx, cy + ry, z, "canvas ellipse ry");
                pry = std::hypot(ux - pcx, uy - pcy);
            } else {
                pry = static_cast<float>(ry);
            }
        }
    }

    std::string err;
    const bool ok = self->active_backend->canvas_ellipse(
        pcx, pcy, prx, pry, color, thickness, opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.ellipse failed");
    register_mark_local_px(self, opts.key, opts.key_space, pcx, pcy);
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_ellipse_filled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double cx = check_finite_number(state, 1, "canvas ellipse_filled cx");
    const double cy = check_finite_number(state, 2, "canvas ellipse_filled cy");
    const double rx = check_finite_number(state, 3, "canvas ellipse_filled rx");
    const double ry = check_finite_number(state, 4, "canvas ellipse_filled ry");
    const std::uint32_t color = check_color_u32(state, 5);
    UiCanvasFillOptions opts;
    bool has_opts = false;
    parse_canvas_fill_opts(state, 6, &opts, &has_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    float pcx = 0.0f;
    float pcy = 0.0f;
    float prx = 0.0f;
    float pry = 0.0f;
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(cx) || !is_finite_float_double(cy) ||
            !is_finite_float_double(rx) || !is_finite_float_double(ry)) {
            luaL_error(state, "canvas ellipse_filled coordinates must be finite numbers in 32-bit float range");
        }
        pcx = static_cast<float>(cx);
        pcy = static_cast<float>(cy);
        prx = static_cast<float>(rx);
        pry = static_cast<float>(ry);
    } else {
        const double z = opts.z.value_or(0.0);
        const auto c = map_point_to_local(state, self, space, cx, cy, z, "canvas ellipse_filled center");
        pcx = c.first;
        pcy = c.second;
        if (opts.screen_space) {
            if (!is_finite_float_double(rx) || !is_finite_float_double(ry))
                luaL_error(state, "canvas ellipse_filled radii must be finite numbers in 32-bit float range");
            prx = static_cast<float>(rx);
            pry = static_cast<float>(ry);
        } else {
            if (rx > 0.0) {
                const auto [px, py] = map_point_to_local(state, self, space, cx + rx, cy, z, "canvas ellipse_filled rx");
                prx = std::hypot(px - pcx, py - pcy);
            } else {
                prx = static_cast<float>(rx);
            }
            if (ry > 0.0) {
                const auto [ux, uy] = map_point_to_local(state, self, space, cx, cy + ry, z, "canvas ellipse_filled ry");
                pry = std::hypot(ux - pcx, uy - pcy);
            } else {
                pry = static_cast<float>(ry);
            }
        }
    }

    std::string err;
    const bool ok = self->active_backend->canvas_ellipse_filled(
        pcx, pcy, prx, pry, color, opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.ellipse_filled failed");
    register_mark_local_px(self, opts.key, opts.key_space, pcx, pcy);
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_text(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double x = check_finite_number(state, 1, "canvas text x");
    const double y = check_finite_number(state, 2, "canvas text y");
    std::size_t len = 0;
    const char* text = luaL_checklstring(state, 3, &len);
    const std::uint32_t color = check_color_u32(state, 4);
    UiCanvasTextOptions opts;
    bool has_table_opts = false;
    parse_canvas_text_opts(state, 5, &opts, &has_table_opts);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    const auto [px, py] = map_point_to_local(state, self, space, x, y, opts.z.value_or(0.0), "canvas text");

    std::string err;
    const bool ok = self->active_backend->canvas_text_ex(
        px, py, std::string_view(text, len), color, opts, has_table_opts, &err);
    check_canvas_backend_ok(state, ok, err, "canvas.text failed");
    register_mark_local_px(self, opts.key, opts.key_space, px, py);
    if (opts.key.has_value())
        self->ingest_backend_mark_pick(opts.selectable);
    return 0;
}

int l_canvas_text_size(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);

    std::size_t len = 0;
    const char* text = luaL_checklstring(state, 1, &len);
    UiCanvasTextOptions opts;
    bool has_table_opts = false;
    parse_canvas_text_opts(state, 2, &opts, &has_table_opts);

    const auto [w, h] = self->active_backend->canvas_text_size(std::string_view(text, len), opts);
    lua_pushnumber(state, static_cast<double>(w));
    lua_pushnumber(state, static_cast<double>(h));
    return 2;
}

int l_canvas_image(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double x = check_finite_number(state, 1, "canvas image x");
    const double y = check_finite_number(state, 2, "canvas image y");
    const double w = check_finite_number(state, 3, "canvas image w");
    const double h = check_finite_number(state, 4, "canvas image h");

    if (lua_type(state, 5) == LUA_TSTRING) {
        std::size_t slot_len = 0;
        const char* slot_raw = lua_tolstring(state, 5, &slot_len);
        const std::string_view slot(slot_raw, slot_len);
        const UiImageOptions opts = parse_ui_image_opts(state, 6, "canvas.image", "greys");

        UiRawSource raw;
        self->active_backend->area_link_read(UiLinkReadKind::source, slot);
        if (!resolve_ui_raw_source(*self->active_input, slot, &raw)) {
            self->record_missing_source(std::string(slot));
            return 0;
        }
        bool has_zero = raw.shape.empty() || raw.byte_len == 0;
        for (std::int64_t d : raw.shape) {
            if (d <= 0)
                has_zero = true;
        }
        if (has_zero) {
            self->record_empty_source(std::string(slot));
            return 0;
        }

        int img_w = 0;
        int img_h = 0;
        int channels = 1;
        bool chw = false;
        self->source_image_dims(state, raw, false, &img_w, &img_h, &channels, &chw, "canvas.image");

        if (raw.source_id.empty())
            raw.source_id = self->resolve_key_space(slot, slot);

        UiSourceImageRequest req;
        req.source = std::move(raw);
        req.colormap = opts.colormap;
        req.min_val = opts.min_val;
        req.max_val = opts.max_val;
        req.border = opts.border;
        req.selectable = opts.selectable;
        req.key = opts.key;
        req.key_space = self->resolve_key_space(opts.key_space, req.source.source_id);
        req.auto_highlight = opts.auto_highlight;

        const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
        double rx = x;
        double ry = y;
        double rw = w;
        double rh = h;
        if (space == UiCoordSpace::Pixels) {
            if (!is_finite_float_double(x) || !is_finite_float_double(y) ||
                !is_finite_float_double(w) || !is_finite_float_double(h)) {
                luaL_error(state, "canvas image coordinates must be finite numbers in 32-bit float range");
            }
        } else {
            const double z = opts.z.value_or(0.0);
            const auto [p0x, p0y] = map_point_to_local(state, self, space, x, y, z, "canvas image p0");
            const auto [p1x, p1y] = map_point_to_local(state, self, space, x + w, y + h, z, "canvas image p1");
            rx = static_cast<double>(std::min(p0x, p1x));
            ry = static_cast<double>(std::min(p0y, p1y));
            rw = static_cast<double>(std::fabs(p1x - p0x));
            rh = static_cast<double>(std::fabs(p1y - p0y));
        }

        const UiSourceMarkPick mark_pick = self->active_backend->canvas_image_source(rx, ry, rw, rh, req);
        self->ingest_mark_pick(mark_pick, req.selectable);
        return 0;
    }

    DecodedUiImage img = parse_and_rasterize_ui_image(state, self, 5, "canvas.image");
    if (img.opts.key.has_value() || !img.opts.key_space.empty())
        img.opts.key_space = self->resolve_key_space(img.opts.key_space, "default");
    const UiCoordSpace space = resolve_effective_space(state, self, img.opts.space);
    float rx = 0.0f;
    float ry = 0.0f;
    float rw = 0.0f;
    float rh = 0.0f;
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(x) || !is_finite_float_double(y) ||
            !is_finite_float_double(w) || !is_finite_float_double(h)) {
            luaL_error(state, "canvas image coordinates must be finite numbers in 32-bit float range");
        }
        rx = static_cast<float>(x);
        ry = static_cast<float>(y);
        rw = static_cast<float>(w);
        rh = static_cast<float>(h);
    } else {
        const double z = img.opts.z.value_or(0.0);
        const auto [p0x, p0y] = map_point_to_local(state, self, space, x, y, z, "canvas image p0");
        const auto [p1x, p1y] = map_point_to_local(state, self, space, x + w, y + h, z, "canvas image p1");
        rx = std::min(p0x, p1x);
        ry = std::min(p0y, p1y);
        rw = std::fabs(p1x - p0x);
        rh = std::fabs(p1y - p0y);
    }

    self->active_backend->canvas_image_ex(
        rx,
        ry,
        rw,
        rh,
        img.width,
        img.height,
        img.rgba.data(),
        img.opts);
    if (img.opts.key.has_value())
        self->ingest_backend_mark_pick(img.opts.selectable);
    register_mark_local_px(self, img.opts.key, img.opts.key_space, rx + 0.5f * rw, ry + 0.5f * rh);
    return 0;
}

// ---- Host-owned gestures: canvas.mark, canvas.drag, canvas.brush, canvas.lasso

void draw_brush_overlay(UiVm::Impl* self, float x0, float y0, float x1, float y1) {
    if (!self || !self->active_backend)
        return;
    const float w = x1 - x0;
    const float h = y1 - y0;
    if (w < 1.0f && h < 1.0f)
        return;

    const UiThemeTokens tok = self->active_backend->theme_tokens();
    const std::uint32_t fill_col = (tok.accent & 0x00ffffffu) | (36u << 24);
    const std::uint32_t border_col = tok.accent;

    std::string err;
    bool pushed = false;
    if (self->canvas_transform_depth < limits::kCanvasTransformDepthMax) {
        pushed = self->active_backend->canvas_push_transform(&err);
        if (pushed)
            self->active_backend->canvas_reset_transform();
    }

    UiCanvasFillOptions fill_opts;
    self->active_backend->canvas_rect_filled_ex(x0, y0, w, h, fill_col, fill_opts, /*has_opts=*/true, &err);

    UiCanvasStrokeOptions stroke_opts;
    stroke_opts.screen_space = true;
    self->active_backend->canvas_rect_ex(x0, y0, w, h, border_col, 1.0f, stroke_opts, /*has_opts=*/true, &err);

    if (pushed)
        self->active_backend->canvas_pop_transform(&err);
}

void draw_lasso_overlay(UiVm::Impl* self, const std::vector<std::pair<float, float>>& pts) {
    if (!self || !self->active_backend || pts.size() < 2)
        return;

    const UiThemeTokens tok = self->active_backend->theme_tokens();
    const std::uint32_t fill_col = (tok.accent & 0x00ffffffu) | (36u << 24);
    const std::uint32_t halo_col = (tok.ground & 0x00ffffffu) | (216u << 24);
    const std::uint32_t stroke_col = tok.accent;

    std::string err;
    bool pushed = false;
    if (self->canvas_transform_depth < limits::kCanvasTransformDepthMax) {
        pushed = self->active_backend->canvas_push_transform(&err);
        if (pushed)
            self->active_backend->canvas_reset_transform();
    }

    const bool closed = pts.size() >= 3;
    if (closed) {
        UiCanvasFillOptions fill_opts;
        fill_opts.rule = UiCanvasFillRule::EvenOdd;
        self->active_backend->canvas_polygon(pts.data(), pts.size(), fill_col, fill_opts, &err);
    }

    UiCanvasStrokeOptions stroke_opts;
    stroke_opts.join = UiCanvasLineJoin::Round;
    stroke_opts.cap = UiCanvasLineCap::Round;
    stroke_opts.screen_space = true;
    self->active_backend->canvas_polyline_ex(
        pts.data(), pts.size(), halo_col, closed, 3.5f, stroke_opts, /*has_opts=*/true, &err);
    self->active_backend->canvas_polyline_ex(
        pts.data(), pts.size(), stroke_col, closed, 1.5f, stroke_opts, /*has_opts=*/true, &err);

    if (pushed)
        self->active_backend->canvas_pop_transform(&err);
}

int l_canvas_mark_center(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.mark");

    const UiMarkKey key = check_mark_key_at(state, 1, "canvas.mark key");
    const double x = check_finite_number(state, 2, "canvas.mark x");
    const double y = check_finite_number(state, 3, "canvas.mark y");

    std::optional<UiCoordSpace> opt_space;
    std::optional<double> opt_z;
    std::optional<std::string> opt_key_space;
    if (!lua_isnoneornil(state, 4)) {
        luaL_checktype(state, 4, LUA_TTABLE);
        const int abs_idx = lua_absindex(state, 4);
        check_allowed_opts_keys(state, abs_idx, "CanvasMarkOpts", {"space", "z", "key_space"});
        read_opt_space_and_z(state, abs_idx, "CanvasMarkOpts", opt_space, opt_z);
        read_opt_key_space_field(state, abs_idx, "key_space", "canvas CanvasMarkOpts.key_space", opt_key_space);
    }

    const UiCoordSpace space = resolve_effective_space(state, self, opt_space);
    const auto [lx, ly] = map_point_to_local(state, self, space, x, y, opt_z.value_or(0.0), "canvas.mark");
    register_mark_local_px(self, key, opt_key_space.value_or(std::string{}), lx, ly);
    return 0;
}

UiDragOptions parse_drag_opts(lua_State* state, int idx) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    UiDragOptions opts;
    if (lua_isnoneornil(state, idx))
        return opts;
    luaL_checktype(state, idx, LUA_TTABLE);
    const int abs_idx = lua_absindex(state, idx);
    check_allowed_opts_keys(
        state,
        abs_idx,
        "DragOpts",
        {"space", "z", "axis", "path", "min_x", "max_x", "min_y", "max_y",
         "snap_x", "snap_y", "snap_values", "radius", "button"});

    lua_getfield(state, abs_idx, "button");
    if (!lua_isnil(state, -1)) {
        const std::string button(luaL_checkstring(state, -1));
        if (button != "left" && button != "right")
            luaL_error(state, "canvas DragOpts.button must be 'left' or 'right'");
        opts.right_button = button == "right";
    }
    lua_pop(state, 1);

    std::optional<double> opt_z;
    read_opt_space_and_z(state, abs_idx, "DragOpts", opts.space, opt_z);
    if (opt_z.has_value())
        opts.z = *opt_z;

    lua_pushstring(state, "axis");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "canvas DragOpts.axis must be 'x' or 'y'");
        }
        std::size_t alen = 0;
        const char* astr = lua_tolstring(state, -1, &alen);
        const std::string axis_str(astr, alen);
        lua_pop(state, 1);
        if (axis_str == "x") {
            opts.axis = UiDragAxis::X;
        } else if (axis_str == "y") {
            opts.axis = UiDragAxis::Y;
        } else {
            luaL_error(state, "unknown canvas DragOpts.axis '%s' (expected 'x' or 'y')", axis_str.c_str());
        }
    } else {
        lua_pop(state, 1);
    }

    auto read_opt_double = [&](const char* key, std::optional<double>& target, bool must_be_pos, bool must_be_nonneg) {
        lua_pushstring(state, key);
        lua_rawget(state, abs_idx);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(v) || (must_be_pos && v <= 0.0) || (must_be_nonneg && v < 0.0)) {
                luaL_error(
                    state,
                    must_be_pos
                        ? "canvas DragOpts.%s must be a finite positive number"
                        : (must_be_nonneg
                               ? "canvas DragOpts.%s must be a finite non-negative number"
                               : "canvas DragOpts.%s must be a finite number"),
                    key);
            }
            target = v;
            return;
        }
        lua_pop(state, 1);
    };

    read_opt_double("min_x", opts.min_x, false, false);
    read_opt_double("max_x", opts.max_x, false, false);
    read_opt_double("min_y", opts.min_y, false, false);
    read_opt_double("max_y", opts.max_y, false, false);
    read_opt_double("snap_x", opts.snap_x, true, false);
    read_opt_double("snap_y", opts.snap_y, true, false);
    read_opt_double("radius", opts.radius, false, true);

    lua_pushstring(state, "path");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "canvas DragOpts.path must be an array of {x, y} points");
        }
        const int pidx = lua_absindex(state, -1);
        const int pn = lua_objlen(state, pidx);
        self->check_guard(state, self->gesture_path_points_max_used + static_cast<std::uint64_t>(std::max(0, pn)), self->limits.max_vector_path_points,
                          self->gesture_path_points_max_used, "gesture path points");
        if (pn < 2) {
            lua_pop(state, 1);
            luaL_error(
                state,
                "canvas DragOpts.path must contain between 2 and %zu {x, y} points",
                limits::kCanvasPathPointsMax);
        }
        opts.path.reserve(static_cast<std::size_t>(pn));
        for (int i = 1; i <= pn; ++i) {
            lua_rawgeti(state, pidx, i);
            if (!lua_istable(state, -1)) {
                lua_pop(state, 2);
                luaL_error(state, "canvas DragOpts.path point %d must be a {x, y} table", i);
            }
            lua_rawgeti(state, -1, 1);
            int isnum_x = 0;
            const double px = lua_tonumberx(state, -1, &isnum_x);
            lua_pop(state, 1);
            lua_rawgeti(state, -1, 2);
            int isnum_y = 0;
            const double py = lua_tonumberx(state, -1, &isnum_y);
            lua_pop(state, 1);
            lua_pop(state, 1);
            if (!isnum_x || !std::isfinite(px) || !isnum_y || !std::isfinite(py)) {
                lua_pop(state, 1);
                luaL_error(state, "canvas DragOpts.path point %d coordinates must be finite numbers", i);
            }
            opts.path.emplace_back(px, py);
        }
    }
    lua_pop(state, 1);

    lua_pushstring(state, "snap_values");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "canvas DragOpts.snap_values must be an array of finite numbers");
        }
        const int sidx = lua_absindex(state, -1);
        const int sn = lua_objlen(state, sidx);
        self->check_guard(state, self->gesture_path_points_max_used + static_cast<std::uint64_t>(std::max(0, sn)), self->limits.max_vector_path_points,
                          self->gesture_path_points_max_used, "gesture snap values");
        if (sn < 0) {
            lua_pop(state, 1);
            luaL_error(state, "canvas DragOpts.snap_values exceeds maximum length");
        }
        opts.snap_values.reserve(static_cast<std::size_t>(sn));
        for (int i = 1; i <= sn; ++i) {
            lua_rawgeti(state, sidx, i);
            int isnum = 0;
            const double sv = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(sv)) {
                lua_pop(state, 1);
                luaL_error(state, "canvas DragOpts.snap_values element %d must be a finite number", i);
            }
            opts.snap_values.push_back(sv);
        }
    }
    lua_pop(state, 1);

    return opts;
}

int l_canvas_drag(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.drag");

    std::size_t id_len = 0;
    const char* id_raw = luaL_checklstring(state, 1, &id_len);
    if (id_len == 0 || id_len > limits::kInputTextBytesMax)
        luaL_error(state, "canvas.drag id must be a non-empty string within length limits");
    const std::string_view id_sv(id_raw, id_len);

    const double x = check_finite_number(state, 2, "canvas.drag x");
    const double y = check_finite_number(state, 3, "canvas.drag y");
    const UiDragOptions opts = parse_drag_opts(state, 4);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    const std::string scope_key = self->active_surface_scope_key();
    const UiGesturePointer ptr = self->active_backend->gesture_pointer();

    auto compute_ptr_in_space = [&]() -> std::pair<double, double> {
        if (!ptr.valid)
            return {x, y};
        if (space == UiCoordSpace::Pixels) {
            const auto [lx, ly] = self->active_backend->canvas_to_local(ptr.screen_x, ptr.screen_y);
            return {static_cast<double>(lx), static_cast<double>(ly)};
        }
        if (space == UiCoordSpace::Plot) {
            return self->active_backend->local_pixels_to_plot(ptr.local_x, ptr.local_y);
        }
        const auto [wx, wy, wz] = self->active_backend->scene_pixels_to_world(ptr.local_x, ptr.local_y, opts.z);
        (void)wz;
        return {wx, wy};
    };

    const auto [ptr_space_x, ptr_space_y] = compute_ptr_in_space();
    const auto [hlx, hly] = map_point_to_local(state, self, space, x, y, opts.z, "canvas.drag");
    const auto [hsx, hsy] = self->active_backend->canvas_to_screen(hlx, hly);

    const std::string live_hit = self->active_backend->canvas_hit();
    bool id_hit = (!live_hit.empty() && live_hit == id_sv);
    if (!id_hit && live_hit.empty() && !self->active_canvas_cached_hit.empty() &&
        self->active_canvas_cached_hit == id_sv) {
        if (!self->active_canvas_cached_hit_has_pos || !ptr.valid) {
            id_hit = true;
        } else {
            const float dxh = ptr.local_x - self->active_canvas_cached_hit_x;
            const float dyh = ptr.local_y - self->active_canvas_cached_hit_y;
            if (dxh * dxh + dyh * dyh <= 4.0f)
                id_hit = true;
        }
    }

    auto on_capture = [&](double* rx, double* ry) {
        self->active_backend->suppress_surface_navigation();
        const auto refreshed = compute_ptr_in_space();
        if (rx) *rx = refreshed.first;
        if (ry) *ry = refreshed.second;
    };

    const UiDragResult res = self->gestures.step_drag(
        scope_key,
        id_sv,
        x,
        y,
        opts,
        ptr,
        ptr_space_x,
        ptr_space_y,
        hsx,
        hsy,
        id_hit,
        on_capture);

    if (res.suppress_navigation)
        self->active_backend->suppress_surface_navigation();

    lua_pushnumber(state, res.x);
    lua_pushnumber(state, res.y);

    lua_createtable(state, 0, 9);
    lua_pushboolean(state, res.state.active ? 1 : 0);
    lua_setfield(state, -2, "active");
    lua_pushboolean(state, res.state.started ? 1 : 0);
    lua_setfield(state, -2, "started");
    lua_pushboolean(state, res.state.changed ? 1 : 0);
    lua_setfield(state, -2, "changed");
    lua_pushboolean(state, res.state.released ? 1 : 0);
    lua_setfield(state, -2, "released");
    lua_pushboolean(state, res.state.cancelled ? 1 : 0);
    lua_setfield(state, -2, "cancelled");
    lua_pushboolean(state, res.state.hovered ? 1 : 0);
    lua_setfield(state, -2, "hovered");
    lua_pushnumber(state, res.state.dx);
    lua_setfield(state, -2, "dx");
    lua_pushnumber(state, res.state.dy);
    lua_setfield(state, -2, "dy");
    if (res.state.t.has_value()) {
        lua_pushnumber(state, *res.state.t);
        lua_setfield(state, -2, "t");
    }
    lua_setreadonly(state, -1, 1);
    return 3;
}

UiRegionOptions parse_region_opts(
    lua_State* state,
    UiVm::Impl* self,
    int idx,
    const char* opts_name) {
    UiRegionOptions opts;
    if (lua_isnoneornil(state, idx))
        return opts;
    luaL_checktype(state, idx, LUA_TTABLE);
    const int abs_idx = lua_absindex(state, idx);
    check_allowed_opts_keys(
        state,
        abs_idx,
        opts_name,
        {"space", "z", "key_space", "draw", "clear_on_click", "marks"});

    std::optional<double> opt_z;
    read_opt_space_and_z(state, abs_idx, opts_name, opts.space, opt_z);
    if (opt_z.has_value())
        opts.z = *opt_z;

    const std::string key_space_what = std::string("canvas ") + opts_name + ".key_space";
    read_opt_key_space_field(state, abs_idx, "key_space", key_space_what.c_str(), opts.key_space);
    if (opts.key_space.has_value())
        opts.key_space = self->resolve_key_space(*opts.key_space, "default");

    auto read_opt_bool = [&](const char* key, bool& target) {
        lua_pushstring(state, key);
        lua_rawget(state, abs_idx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "canvas %s.%s must be a boolean", opts_name, key);
            }
            target = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);
    };

    read_opt_bool("draw", opts.draw);
    read_opt_bool("clear_on_click", opts.clear_on_click);

    lua_pushstring(state, "marks");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "canvas %s.marks must be an array of { key, x, y } tables", opts_name);
        }
        const int midx = lua_absindex(state, -1);
        const int mn = lua_objlen(state, midx);
        if (mn < 0 || static_cast<std::size_t>(mn) > limits::kCanvasPrimitivesMax) {
            lua_pop(state, 1);
            luaL_error(state, "canvas %s.marks exceeds maximum mark count", opts_name);
        }
        const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
        opts.has_explicit_marks = true;
        opts.explicit_marks.reserve(static_cast<std::size_t>(mn));
        for (int i = 1; i <= mn; ++i) {
            lua_rawgeti(state, midx, i);
            if (!lua_istable(state, -1)) {
                lua_pop(state, 2);
                luaL_error(state, "canvas %s.marks[%d] must be a table", opts_name, i);
            }
            const int item_idx = lua_absindex(state, -1);
            lua_pushstring(state, "key");
            lua_rawget(state, item_idx);
            if (lua_isnil(state, -1)) {
                lua_pop(state, 3);
                luaL_error(state, "canvas %s.marks[%d] requires 'key'", opts_name, i);
            }
            const UiMarkKey mk = check_mark_key_at(state, -1, "gesture mark key");
            lua_pop(state, 1);

            lua_pushstring(state, "x");
            lua_rawget(state, item_idx);
            int isnum_x = 0;
            const double mx = lua_tonumberx(state, -1, &isnum_x);
            lua_pop(state, 1);

            lua_pushstring(state, "y");
            lua_rawget(state, item_idx);
            int isnum_y = 0;
            const double my = lua_tonumberx(state, -1, &isnum_y);
            lua_pop(state, 1);

            if (!isnum_x || !std::isfinite(mx) || !isnum_y || !std::isfinite(my)) {
                lua_pop(state, 2);
                luaL_error(state, "canvas %s.marks[%d] x and y must be finite numbers", opts_name, i);
            }

            double mz = opts.z;
            lua_pushstring(state, "z");
            lua_rawget(state, item_idx);
            if (!lua_isnil(state, -1)) {
                int isnum_z = 0;
                mz = lua_tonumberx(state, -1, &isnum_z);
                lua_pop(state, 1);
                if (!isnum_z || !std::isfinite(mz)) {
                    lua_pop(state, 2);
                    luaL_error(state, "canvas %s.marks[%d].z must be a finite number", opts_name, i);
                }
            } else {
                lua_pop(state, 1);
            }

            std::optional<std::string> mspace;
            read_opt_key_space_field(state, item_idx, "key_space", "gesture mark key_space", mspace);
            lua_pop(state, 1);

            const auto [lx, ly] = map_point_to_local(state, self, space, mx, my, mz, "gesture mark");
            const auto [spx, spy] = self->active_backend->canvas_to_surface_pixels(lx, ly);
            UiRegisteredMark rm;
            rm.key = mk;
            rm.px = spx;
            rm.py = spy;
            if (mspace.has_value())
                rm.key_space = self->resolve_key_space(*mspace, "default");
            else
                rm.key_space = opts.key_space.value_or("default");
            opts.explicit_marks.push_back(std::move(rm));
        }
    }
    lua_pop(state, 1);

    return opts;
}

int push_region_result(lua_State* state, UiVm::Impl* self, UiRegionResult& res, bool is_lasso) {
    self->consume_guard(state, res.keys.size() + (is_lasso ? 2 * res.state.points.size() : 0),
                        self->limits.max_resource_elements, self->resource_elements_max_used,
                        "gesture result elements");
    if (self->plot_open && (res.state.has_selection || res.state.active)) {
        const auto [px0, py0] = self->active_backend->local_pixels_to_plot(res.state.x0, res.state.y0);
        const auto [px1, py1] = self->active_backend->local_pixels_to_plot(res.state.x1, res.state.y1);
        res.state.plot_bounds = UiRegionBounds{
            std::min(px0, px1),
            std::min(py0, py1),
            std::max(px0, px1),
            std::max(py0, py1)};
    }

    lua_createtable(state, static_cast<int>(res.keys.size()), 0);
    for (std::size_t i = 0; i < res.keys.size(); ++i) {
        push_mark_key(state, res.keys[i]);
        lua_rawseti(state, -2, static_cast<int>(i) + 1);
    }
    lua_setreadonly(state, -1, 1);

    lua_createtable(state, 0, is_lasso ? 13 : 12);
    lua_pushboolean(state, res.state.active ? 1 : 0);
    lua_setfield(state, -2, "active");
    lua_pushboolean(state, res.state.started ? 1 : 0);
    lua_setfield(state, -2, "started");
    lua_pushboolean(state, res.state.changed ? 1 : 0);
    lua_setfield(state, -2, "changed");
    lua_pushboolean(state, res.state.released ? 1 : 0);
    lua_setfield(state, -2, "released");
    lua_pushboolean(state, res.state.cancelled ? 1 : 0);
    lua_setfield(state, -2, "cancelled");
    lua_pushboolean(state, res.state.cleared ? 1 : 0);
    lua_setfield(state, -2, "cleared");
    lua_pushboolean(state, res.state.has_selection ? 1 : 0);
    lua_setfield(state, -2, "has_selection");
    lua_pushnumber(state, static_cast<double>(res.state.x0));
    lua_setfield(state, -2, "x0");
    lua_pushnumber(state, static_cast<double>(res.state.y0));
    lua_setfield(state, -2, "y0");
    lua_pushnumber(state, static_cast<double>(res.state.x1));
    lua_setfield(state, -2, "x1");
    lua_pushnumber(state, static_cast<double>(res.state.y1));
    lua_setfield(state, -2, "y1");
    if (res.state.plot_bounds.has_value()) {
        lua_createtable(state, 0, 4);
        lua_pushnumber(state, res.state.plot_bounds->x0);
        lua_setfield(state, -2, "x0");
        lua_pushnumber(state, res.state.plot_bounds->y0);
        lua_setfield(state, -2, "y0");
        lua_pushnumber(state, res.state.plot_bounds->x1);
        lua_setfield(state, -2, "x1");
        lua_pushnumber(state, res.state.plot_bounds->y1);
        lua_setfield(state, -2, "y1");
        lua_setreadonly(state, -1, 1);
        lua_setfield(state, -2, "plot_bounds");
    }
    if (is_lasso) {
        lua_createtable(state, static_cast<int>(res.state.points.size()), 0);
        for (std::size_t i = 0; i < res.state.points.size(); ++i) {
            lua_createtable(state, 2, 0);
            lua_pushnumber(state, static_cast<double>(res.state.points[i].first));
            lua_rawseti(state, -2, 1);
            lua_pushnumber(state, static_cast<double>(res.state.points[i].second));
            lua_rawseti(state, -2, 2);
            lua_setreadonly(state, -1, 1);
            lua_rawseti(state, -2, static_cast<int>(i) + 1);
        }
        lua_setreadonly(state, -1, 1);
        lua_setfield(state, -2, "points");
    }
    lua_setreadonly(state, -1, 1);
    return 2;
}

int l_canvas_brush(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.brush");

    std::size_t id_len = 0;
    const char* id_raw = luaL_checklstring(state, 1, &id_len);
    if (id_len == 0 || id_len > limits::kInputTextBytesMax)
        luaL_error(state, "canvas.brush id must be a non-empty string within length limits");

    const UiRegionOptions opts = parse_region_opts(state, self, 2, "BrushOpts");
    const std::string scope_key = self->active_surface_scope_key();
    const UiGesturePointer ptr = self->active_backend->gesture_pointer();

    UiRegionResult res = self->gestures.step_brush(
        scope_key,
        std::string_view(id_raw, id_len),
        opts,
        ptr,
        self->scene_open);

    if (res.suppress_navigation)
        self->active_backend->suppress_surface_navigation();
    if (res.scene_gesture.has_value())
        self->active_backend->stage_scene_region_gesture(*res.scene_gesture);
    if (opts.draw && (res.state.active || res.state.has_selection))
        draw_brush_overlay(self, res.state.x0, res.state.y0, res.state.x1, res.state.y1);

    return push_region_result(state, self, res, /*is_lasso=*/false);
}

int l_canvas_lasso(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_open(state, self, "canvas.lasso");

    std::size_t id_len = 0;
    const char* id_raw = luaL_checklstring(state, 1, &id_len);
    if (id_len == 0 || id_len > limits::kInputTextBytesMax)
        luaL_error(state, "canvas.lasso id must be a non-empty string within length limits");

    const UiRegionOptions opts = parse_region_opts(state, self, 2, "LassoOpts");
    const std::string scope_key = self->active_surface_scope_key();
    const UiGesturePointer ptr = self->active_backend->gesture_pointer();

    UiRegionResult res = self->gestures.step_lasso(
        scope_key,
        std::string_view(id_raw, id_len),
        opts,
        ptr,
        self->scene_open);

    self->check_guard(state, std::max(res.state.points.size(), res.lasso_vertices_attempted), limits::kGestureLassoVerticesMax,
                      self->gesture_lasso_vertices_max_used, "gesture lasso vertices");
    if (res.suppress_navigation)
        self->active_backend->suppress_surface_navigation();
    if (res.scene_gesture.has_value())
        self->active_backend->stage_scene_region_gesture(*res.scene_gesture);
    if (opts.draw && (res.state.active || res.state.has_selection))
        draw_lasso_overlay(self, res.state.points);

    return push_region_result(state, self, res, /*is_lasso=*/true);
}

int l_canvas_mark(lua_State* state) {
    if (lua_gettop(state) < 5)
        return l_canvas_mark_center(state);
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_canvas_draw(state, self);

    const double x = check_finite_number(state, 1, "canvas mark x");
    const double y = check_finite_number(state, 2, "canvas mark y");
    const double w = check_finite_number(state, 3, "canvas mark w");
    const double h = check_finite_number(state, 4, "canvas mark h");
    luaL_checktype(state, 5, LUA_TTABLE);
    const int abs_idx = lua_absindex(state, 5);
    check_allowed_opts_keys(
        state,
        abs_idx,
        "CanvasMarkOpts",
        {"key", "key_space", "id", "hit_padding", "space", "z", "auto_highlight", "selectable"});

    UiCanvasMarkOptions opts;
    std::optional<UiPickKey> key_opt;
    read_opt_mark_fields(
        state, self, abs_idx, "CanvasMarkOpts",
        key_opt, opts.key_space, opts.auto_highlight, opts.selectable);
    if (!key_opt.has_value())
        luaL_error(state, "canvas.mark requires 'key'");
    opts.key = std::move(*key_opt);

    lua_pushstring(state, "id");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "canvas CanvasMarkOpts.id must be a string");
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        opts.id.assign(s, slen);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "hit_padding");
    lua_rawget(state, abs_idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !is_finite_float_double(v) || v < 0.0)
            luaL_error(state, "canvas CanvasMarkOpts.hit_padding must be a finite non-negative number in 32-bit float range");
        opts.hit_padding = static_cast<float>(v);
    } else {
        lua_pop(state, 1);
    }

    read_opt_space_and_z(state, abs_idx, "CanvasMarkOpts", opts.space, opts.z);

    const UiCoordSpace space = resolve_effective_space(state, self, opts.space);
    float rx = 0.0f;
    float ry = 0.0f;
    float rw = 0.0f;
    float rh = 0.0f;
    if (space == UiCoordSpace::Pixels) {
        if (!is_finite_float_double(x) || !is_finite_float_double(y) ||
            !is_finite_float_double(w) || !is_finite_float_double(h)) {
            luaL_error(state, "canvas mark coordinates must be finite numbers in 32-bit float range");
        }
        rx = static_cast<float>(x);
        ry = static_cast<float>(y);
        rw = static_cast<float>(w);
        rh = static_cast<float>(h);
    } else {
        const double z = opts.z.value_or(0.0);
        const auto [p0x, p0y] = map_point_to_local(state, self, space, x, y, z, "canvas mark p0");
        const auto [p1x, p1y] = map_point_to_local(state, self, space, x + w, y + h, z, "canvas mark p1");
        rx = std::min(p0x, p1x);
        ry = std::min(p0y, p1y);
        rw = std::fabs(p1x - p0x);
        rh = std::fabs(p1y - p0y);
    }

    std::string err;
    const bool hit = self->active_backend->canvas_mark(rx, ry, rw, rh, opts, &err);
    check_canvas_backend_ok(state, err.empty(), err, "canvas.mark failed");
    register_mark_local_px(self, opts.key, opts.key_space, rx + 0.5f * rw, ry + 0.5f * rh);
    self->ingest_backend_mark_pick(opts.selectable);
    lua_pushboolean(state, hit ? 1 : 0);
    return 1;
}

// ---- scene module ----------------------------------------------------------

void require_scene_open(lua_State* state, UiVm::Impl* self, const char* fn_name) {
    self->require_frame(state);
    if (!self->scene_open)
        luaL_error(state, "scene.%s may only be called between scene.begin and scene.finish", fn_name);
}

void read_finite_float_array(
    lua_State* state,
    int tbl_idx,
    std::size_t count,
    std::vector<float>& out,
    const char* what) {
    out.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        lua_rawgeti(state, tbl_idx, static_cast<int>(i) + 1);
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !std::isfinite(v)) {
            if (isnum && !std::isfinite(v)) {
                if (UiVm::Impl* self = UiVm::Impl::from_state(state))
                    self->record_nan_source(what);
            }
            luaL_error(state, "%s element %d must be a finite number", what, static_cast<int>(i) + 1);
        }
        out[i] = static_cast<float>(v);
    }
}

void read_finite_nonneg_float_array(
    lua_State* state,
    int tbl_idx,
    std::size_t count,
    std::vector<float>& out,
    const char* what) {
    out.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        lua_rawgeti(state, tbl_idx, static_cast<int>(i) + 1);
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !std::isfinite(v) || v < 0.0) {
            if (isnum && !std::isfinite(v)) {
                if (UiVm::Impl* self = UiVm::Impl::from_state(state))
                    self->record_nan_source(what);
            }
            luaL_error(state, "%s element %d must be a finite non-negative number", what, static_cast<int>(i) + 1);
        }
        out[i] = static_cast<float>(v);
    }
}

void read_color_u32_array(
    lua_State* state,
    int tbl_idx,
    std::size_t count,
    std::vector<std::uint32_t>& out,
    const char* what) {
    out.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        lua_rawgeti(state, tbl_idx, static_cast<int>(i) + 1);
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !std::isfinite(v))
            luaL_error(state, "%s element %d must be a finite number", what, static_cast<int>(i) + 1);
        out[i] = double_to_color_u32(v);
    }
}

UiSceneOpts parse_scene_opts(lua_State* state, int idx) {
    UiSceneOpts opts;
    if (lua_isnoneornil(state, idx))
        return opts;
    luaL_checktype(state, idx, LUA_TTABLE);
    const int tbl = lua_absindex(state, idx);

    auto read_opt_string = [&](const char* key, std::string& target) {
        lua_pushstring(state, key);
        lua_rawget(state, tbl);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TSTRING) {
                lua_pop(state, 1);
                luaL_error(state, "scene.begin option '%s' must be a string", key);
            }
            std::size_t slen = 0;
            const char* s = lua_tolstring(state, -1, &slen);
            if (slen > limits::kInputTextBytesMax) {
                lua_pop(state, 1);
                luaL_error(state, "scene.begin option '%s' exceeds maximum length", key);
            }
            target.assign(s, slen);
        }
        lua_pop(state, 1);
    };

    auto read_opt_bool = [&](const char* key, std::optional<bool>& target) {
        lua_pushstring(state, key);
        lua_rawget(state, tbl);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "scene.begin option '%s' must be a boolean", key);
            }
            target = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);
    };

    auto read_opt_double = [&](const char* key, std::optional<double>& target, bool require_positive) {
        lua_pushstring(state, key);
        lua_rawget(state, tbl);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(v) || (require_positive && v <= 0.0)) {
                luaL_error(
                    state,
                    require_positive
                        ? "scene.begin option '%s' must be a finite positive number"
                        : "scene.begin option '%s' must be a finite number",
                    key);
            }
            target = v;
            return;
        }
        lua_pop(state, 1);
    };

    read_opt_string("camera", opts.camera);
    if (!opts.camera.empty() && opts.camera != "pan_zoom" && opts.camera != "orbit")
        luaL_error(state, "scene.begin option 'camera' must be 'pan_zoom' or 'orbit'");

    read_opt_bool("interactive", opts.interactive);
    read_opt_bool("y_down", opts.y_down);
    read_opt_double("center_x", opts.center_x, false);
    read_opt_double("center_y", opts.center_y, false);
    read_opt_double("half_height", opts.half_height, true);

    std::optional<bool> lock_view;
    read_opt_bool("lock_view", lock_view);
    if (lock_view.has_value())
        opts.lock_view = *lock_view;

    lua_pushstring(state, "target");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "scene.begin option 'target' must be a 3-element array");
        }
        const int t_idx = lua_absindex(state, -1);
        if (lua_objlen(state, t_idx) != 3) {
            lua_pop(state, 1);
            luaL_error(state, "scene.begin option 'target' must contain exactly 3 finite numbers");
        }
        std::array<double, 3> target{};
        for (int i = 0; i < 3; ++i) {
            lua_rawgeti(state, t_idx, i + 1);
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(v)) {
                lua_pop(state, 1);
                luaL_error(state, "scene.begin option 'target' elements must be finite numbers");
            }
            target[static_cast<std::size_t>(i)] = v;
        }
        opts.target = target;
    }
    lua_pop(state, 1);

    read_opt_double("distance", opts.distance, true);
    read_opt_double("azimuth", opts.azimuth, false);
    read_opt_double("elevation", opts.elevation, false);

    read_opt_string("up", opts.up);
    if (!opts.up.empty() && opts.up != "y" && opts.up != "z")
        luaL_error(state, "scene.begin option 'up' must be 'y' or 'z'");

    read_opt_bool("axes", opts.axes);
    read_opt_bool("labels", opts.labels);
    read_opt_bool("scale_bar", opts.scale_bar);
    read_opt_string("program", opts.program);
    read_opt_string("key_space", opts.key_space);
    read_opt_string("panel", opts.panel);
    read_opt_string("live_scene", opts.live_scene);
    std::optional<bool> delegate_opt;
    read_opt_bool("delegate", delegate_opt);
    if (delegate_opt.has_value())
        opts.delegate = *delegate_opt;
    return opts;
}

int l_scene_begin(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    if (self->scene_open)
        luaL_error(state, "nested scene.begin is not allowed");
    if (self->plot_open)
        luaL_error(state, "scene.begin cannot be called inside plot.begin");

    std::size_t id_len = 0;
    const char* id_raw = luaL_checklstring(state, 1, &id_len);
    if (id_len > limits::kInputTextBytesMax)
        luaL_error(state, "scene.begin id exceeds maximum length");
    const float w = static_cast<float>(check_finite_number(state, 2, "scene width"));
    const float h = static_cast<float>(check_finite_number(state, 3, "scene height"));
    UiSceneOpts opts = parse_scene_opts(state, 4);
    if (!opts.key_space.empty()) opts.key_space = self->resolve_key_space(opts.key_space, opts.key_space);

    self->consume_widget(state);
    self->consume_scene_view(state);

    const std::string scene_hit_key = "scene:" + std::string(id_raw, id_len);
    self->active_backend->set_next_scene_suppress_left_drag(
        self->gestures.scope_suppresses_navigation(scene_hit_key));

    const bool opened = self->active_backend->scene_begin(std::string_view(id_raw, id_len), w, h, opts);
    self->scene_open = opened;
    if (opened) {
        self->active_coord_space = UiCoordSpace::Pixels;
        self->canvas_transform_depth = 0;
        self->active_scene_hit_key = scene_hit_key;
        self->gestures.begin_scope(self->active_scene_hit_key);
        const auto it = self->last_canvas_hits.find(self->active_scene_hit_key);
        if (it != self->last_canvas_hits.end()) {
            self->active_canvas_cached_hit = it->second.id;
            self->active_canvas_cached_hit_x = it->second.local_x;
            self->active_canvas_cached_hit_y = it->second.local_y;
            self->active_canvas_cached_hit_has_pos = it->second.has_pos;
        } else {
            self->active_canvas_cached_hit.clear();
            self->active_canvas_cached_hit_x = 0.0f;
            self->active_canvas_cached_hit_y = 0.0f;
            self->active_canvas_cached_hit_has_pos = false;
        }
        self->reset_path_recording();
    }
    lua_pushboolean(state, opened ? 1 : 0);
    return 1;
}

void read_scene_mark_fields(
    lua_State* state,
    UiVm::Impl* self,
    int tbl,
    const char* fn_name,
    std::optional<UiPickKey>& key_out,
    std::vector<UiPickKey>* keys_out,
    std::string& key_space_out,
    bool& auto_highlight_out,
    bool& selectable_out,
    std::string_view default_space) {
    lua_pushstring(state, "key");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        const std::string ctx = std::string(fn_name) + " 'key'";
        UiPickKey pk;
        if (!parse_lua_pick_key(state, -1, &pk, ctx.c_str())) {
            lua_pop(state, 1);
            luaL_error(state, "%s must be a finite number or non-empty string", ctx.c_str());
        }
        key_out = std::move(pk);
    }
    lua_pop(state, 1);

    if (keys_out) {
        lua_pushstring(state, "keys");
        lua_rawget(state, tbl);
        if (!lua_isnil(state, -1)) {
            const std::string ctx = std::string(fn_name) + " 'keys'";
            *keys_out = parse_lua_pick_keys_array(state, -1, ctx.c_str());
        }
        lua_pop(state, 1);
    }

    lua_pushstring(state, "key_space");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "%s 'key_space' must be a string", fn_name);
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        key_space_out.assign(s, slen);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "auto_highlight");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "%s 'auto_highlight' must be a boolean", fn_name);
        }
        auto_highlight_out = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "selectable");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "%s 'selectable' must be a boolean", fn_name);
        }
        selectable_out = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    const bool has_keys = (keys_out != nullptr && !keys_out->empty());
    if (!default_space.empty()) {
        key_space_out = self ? self->resolve_key_space(key_space_out, default_space)
                             : (key_space_out.empty() ? std::string(default_space) : key_space_out);
    } else if (!key_space_out.empty() || key_out.has_value() || has_keys) {
        key_space_out = self ? self->resolve_key_space(key_space_out, "default")
                             : (key_space_out.empty() ? std::string("default") : key_space_out);
    }
    if (self && self->active_backend && auto_highlight_out && !key_space_out.empty()) {
        self->active_backend->area_link_read(UiLinkReadKind::hover, key_space_out);
        self->active_backend->area_link_read(UiLinkReadKind::selection, key_space_out);
    }
}

std::int64_t validate_scene_source_rows_and_cols(
    lua_State* state,
    const UiRawSource& raw,
    const UiColumnRef& x,
    const UiColumnRef& y,
    const UiColumnRef& z,
    const UiColumnRef& color_col,
    const UiColumnRef& size_col,
    const char* fn_name) {
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    if (raw.table_rows != nullptr) {
        rows = static_cast<std::int64_t>(raw.table_rows->size());
        cols = static_cast<std::int64_t>(raw.column_names.size());
        if (cols == 0 && rows > 0 && (*raw.table_rows)[0].is_array())
            cols = static_cast<std::int64_t>((*raw.table_rows)[0].size());
    } else if (raw.row_stride > 0) {
        rows = raw.shape.empty() ? 0 : raw.shape[0];
        cols = !raw.field_offsets.empty()
            ? static_cast<std::int64_t>(raw.field_offsets.size())
            : static_cast<std::int64_t>(raw.row_stride / 4u);
    } else {
        if (raw.shape.size() != 2)
            luaL_error(state, "%s source tensor must be 2-D (N, C)", fn_name);
        rows = raw.shape[0];
        cols = raw.shape[1];
        if (rows < 0 || cols < 2)
            luaL_error(state, "%s source tensor must have shape (N, C) with C >= 2", fn_name);
        const std::uint64_t need =
            static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(cols) * ui_raw_dtype_size(raw.dtype);
        if (rows > 0 && (!raw.data || raw.byte_len < need))
            luaL_error(state, "%s source tensor buffer is shorter than its declared shape", fn_name);
    }

    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->check_guard(state, self->source_scene_points_max_used + static_cast<std::uint64_t>(std::max<std::int64_t>(0, rows)),
                      self->limits.max_source_scene_points, self->source_scene_points_max_used, "source scene points");
    if (rows == 0)
        return 0;

    auto check_col = [&](const UiColumnRef& ref, const char* field_label) {
        if (!ref.present())
            return;
        if (ref.index_1based.has_value()) {
            if (*ref.index_1based < 1 || *ref.index_1based > cols) {
                luaL_error(
                    state,
                    "%s '%s' column index %d is out of range 1..%lld",
                    fn_name,
                    field_label,
                    *ref.index_1based,
                    static_cast<long long>(cols));
            }
            return;
        }
        for (const std::string& nm : raw.column_names) {
            if (nm == ref.name)
                return;
        }
        if (raw.column_names.empty()) {
            if ((ref.name == "x" && cols >= 1) ||
                (ref.name == "y" && cols >= 2) ||
                (ref.name == "z" && cols >= 3))
                return;
        }
        luaL_error(state, "%s '%s' column '%s' not found in source", fn_name, field_label, ref.name.c_str());
    };

    check_col(x, "x");
    check_col(y, "y");
    check_col(z, "z");
    check_col(color_col, "color_col");
    check_col(size_col, "size_col");
    return rows;
}

int l_scene_points(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "points");

    std::size_t id_len = 0;
    const char* id_raw = luaL_checklstring(state, 1, &id_len);
    if (id_len == 0 || id_len > 256)
        luaL_error(state, "scene.points id must be 1..256 bytes");
    luaL_checktype(state, 2, LUA_TTABLE);
    const int tbl = lua_absindex(state, 2);

    lua_pushstring(state, "source");
    lua_rawget(state, tbl);
    const bool has_source = !lua_isnil(state, -1);
    if (has_source) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "scene.points 'source' must be a string");
        }
        std::size_t src_len = 0;
        const char* src_raw = lua_tolstring(state, -1, &src_len);
        const std::string slot(src_raw, src_len);
        lua_pop(state, 1);
        if (slot.empty() || slot.size() > 256)
            luaL_error(state, "scene.points 'source' must be 1..256 bytes");

        lua_pushstring(state, "xs");
        lua_rawget(state, tbl);
        const bool has_xs = !lua_isnil(state, -1);
        lua_pop(state, 1);
        lua_pushstring(state, "ys");
        lua_rawget(state, tbl);
        const bool has_ys = !lua_isnil(state, -1);
        lua_pop(state, 1);
        if (has_xs || has_ys)
            luaL_error(state, "scene.points cannot specify both 'source' and 'xs'/'ys'");

        UiSceneSourcePoints pts;
        pts.x = parse_optional_column_ref(state, tbl, "x", "scene.points");
        pts.y = parse_optional_column_ref(state, tbl, "y", "scene.points");
        pts.z = parse_optional_column_ref(state, tbl, "z", "scene.points");
        pts.color_col = parse_optional_column_ref(state, tbl, "color_col", "scene.points");
        pts.size_col = parse_optional_column_ref(state, tbl, "size_col", "scene.points");

        lua_pushstring(state, "color");
        lua_rawget(state, tbl);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(v))
                luaL_error(state, "scene.points 'color' must be a finite number");
            pts.color = double_to_color_u32(v);
        } else {
            lua_pop(state, 1);
        }

        lua_pushstring(state, "colormap");
        lua_rawget(state, tbl);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TSTRING) {
                lua_pop(state, 1);
                luaL_error(state, "scene.points 'colormap' must be a string");
            }
            std::size_t clen = 0;
            const char* cs = lua_tolstring(state, -1, &clen);
            pts.colormap.assign(cs, clen);
            lua_pop(state, 1);
            if (lookup_ui_colormap_id(pts.colormap) < 0)
                luaL_error(state, "unknown colormap '%s'. Valid names: %s", pts.colormap.c_str(), ui_colormap_names_text());
        } else {
            lua_pop(state, 1);
        }

        auto read_opt_float = [&](const char* key, std::optional<float>& target, bool require_positive) {
            lua_pushstring(state, key);
            lua_rawget(state, tbl);
            if (!lua_isnil(state, -1)) {
                int isnum = 0;
                const double v = lua_tonumberx(state, -1, &isnum);
                lua_pop(state, 1);
                if (!isnum || !std::isfinite(v) || (require_positive && v <= 0.0)) {
                    luaL_error(
                        state,
                        require_positive
                            ? "scene.points '%s' must be a finite positive number"
                            : "scene.points '%s' must be a finite number",
                        key);
                }
                target = static_cast<float>(v);
                return;
            }
            lua_pop(state, 1);
        };
        read_opt_float("vmin", pts.vmin, false);
        read_opt_float("vmax", pts.vmax, false);
        read_opt_float("size", pts.size, true);

        self->active_backend->area_link_read(UiLinkReadKind::source, slot);
        if (!resolve_ui_raw_source(*self->active_input, slot, &pts.source)) {
            self->record_missing_source(slot);
            return 0;
        }
        if (pts.source.source_id.empty())
            pts.source.source_id = self->resolve_key_space(slot, slot);

        read_scene_mark_fields(
            state, self, tbl, "scene.points",
            pts.key, nullptr, pts.key_space, pts.auto_highlight, pts.selectable,
            pts.source.source_id);

        const std::int64_t rows = validate_scene_source_rows_and_cols(
            state, pts.source, pts.x, pts.y, pts.z, pts.color_col, pts.size_col, "scene.points");
        if (rows == 0) {
            self->record_empty_source(slot);
            return 0;
        }

        self->active_backend->scene_points_source(std::string_view(id_raw, id_len), pts);
        return 0;
    }
    lua_pop(state, 1);

    lua_pushstring(state, "xs");
    lua_rawget(state, tbl);
    if (!lua_istable(state, -1)) {
        lua_pop(state, 1);
        luaL_error(state, "scene.points requires 'xs' array");
    }
    const int xs_idx = lua_absindex(state, -1);

    lua_pushstring(state, "ys");
    lua_rawget(state, tbl);
    if (!lua_istable(state, -1)) {
        lua_pop(state, 2);
        luaL_error(state, "scene.points requires 'ys' array");
    }
    const int ys_idx = lua_absindex(state, -1);

    const std::size_t n = static_cast<std::size_t>(lua_objlen(state, xs_idx));
    const std::size_t ny = static_cast<std::size_t>(lua_objlen(state, ys_idx));
    if (ny != n) {
        lua_pop(state, 2);
        luaL_error(state, "scene.points 'xs' and 'ys' must have equal length");
    }
    self->consume_scene_points(state, n);

    std::vector<float> xs;
    std::vector<float> ys;
    read_finite_float_array(state, xs_idx, n, xs, "scene.points xs");
    read_finite_float_array(state, ys_idx, n, ys, "scene.points ys");
    lua_pop(state, 2);

    std::vector<float> zs;
    bool has_zs = false;
    lua_pushstring(state, "zs");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "scene.points 'zs' must be an array");
        }
        const int zs_idx = lua_absindex(state, -1);
        if (static_cast<std::size_t>(lua_objlen(state, zs_idx)) != n) {
            lua_pop(state, 1);
            luaL_error(state, "scene.points 'zs' length must match 'xs'");
        }
        read_finite_float_array(state, zs_idx, n, zs, "scene.points zs");
        has_zs = true;
    }
    lua_pop(state, 1);

    std::vector<std::uint32_t> colors;
    bool has_colors = false;
    lua_pushstring(state, "colors");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "scene.points 'colors' must be an array");
        }
        const int c_idx = lua_absindex(state, -1);
        if (static_cast<std::size_t>(lua_objlen(state, c_idx)) != n) {
            lua_pop(state, 1);
            luaL_error(state, "scene.points 'colors' length must match 'xs'");
        }
        read_color_u32_array(state, c_idx, n, colors, "scene.points colors");
        has_colors = true;
    }
    lua_pop(state, 1);

    std::optional<std::uint32_t> uniform_color;
    lua_pushstring(state, "color");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !std::isfinite(v))
            luaL_error(state, "scene.points 'color' must be a finite number");
        uniform_color = double_to_color_u32(v);
    } else {
        lua_pop(state, 1);
    }

    std::vector<float> radii;
    bool has_radii = false;
    lua_pushstring(state, "radii");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "scene.points 'radii' must be an array");
        }
        const int r_idx = lua_absindex(state, -1);
        if (static_cast<std::size_t>(lua_objlen(state, r_idx)) != n) {
            lua_pop(state, 1);
            luaL_error(state, "scene.points 'radii' length must match 'xs'");
        }
        read_finite_nonneg_float_array(state, r_idx, n, radii, "scene.points radii");
        has_radii = true;
    }
    lua_pop(state, 1);

    std::optional<float> size;
    lua_pushstring(state, "size");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !std::isfinite(v) || v <= 0.0)
            luaL_error(state, "scene.points 'size' must be a finite positive number");
        size = static_cast<float>(v);
    } else {
        lua_pop(state, 1);
    }

    UiScenePoints pts;
    pts.xs = xs.data();
    pts.ys = ys.data();
    pts.zs = has_zs ? zs.data() : nullptr;
    pts.count = n;
    pts.colors = has_colors ? colors.data() : nullptr;
    pts.color = uniform_color;
    pts.radii = has_radii ? radii.data() : nullptr;
    pts.size = size;
    read_scene_mark_fields(
        state, self, tbl, "scene.points",
        pts.key, &pts.keys, pts.key_space, pts.auto_highlight, pts.selectable, "");
    if (!pts.keys.empty() && pts.keys.size() != n)
        luaL_error(state, "scene.points 'keys' length must match 'xs'");
    self->active_backend->scene_points(std::string_view(id_raw, id_len), pts);
    return 0;
}

int l_scene_lines(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "lines");

    std::size_t id_len = 0;
    const char* id_raw = luaL_checklstring(state, 1, &id_len);
    if (id_len == 0 || id_len > 256)
        luaL_error(state, "scene.lines id must be 1..256 bytes");
    luaL_checktype(state, 2, LUA_TTABLE);
    const int tbl = lua_absindex(state, 2);

    lua_pushstring(state, "source");
    lua_rawget(state, tbl);
    const bool has_source = !lua_isnil(state, -1);
    if (has_source) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "scene.lines 'source' must be a string");
        }
        std::size_t src_len = 0;
        const char* src_raw = lua_tolstring(state, -1, &src_len);
        const std::string slot(src_raw, src_len);
        lua_pop(state, 1);
        if (slot.empty() || slot.size() > 256)
            luaL_error(state, "scene.lines 'source' must be 1..256 bytes");

        lua_pushstring(state, "xs");
        lua_rawget(state, tbl);
        const bool has_xs = !lua_isnil(state, -1);
        lua_pop(state, 1);
        lua_pushstring(state, "ys");
        lua_rawget(state, tbl);
        const bool has_ys = !lua_isnil(state, -1);
        lua_pop(state, 1);
        if (has_xs || has_ys)
            luaL_error(state, "scene.lines cannot specify both 'source' and 'xs'/'ys'");

        UiSceneSourceLines lines;
        lines.x = parse_optional_column_ref(state, tbl, "x", "scene.lines");
        lines.y = parse_optional_column_ref(state, tbl, "y", "scene.lines");
        lines.z = parse_optional_column_ref(state, tbl, "z", "scene.lines");
        lines.color_col = parse_optional_column_ref(state, tbl, "color_col", "scene.lines");

        lua_pushstring(state, "color");
        lua_rawget(state, tbl);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum || !std::isfinite(v))
                luaL_error(state, "scene.lines 'color' must be a finite number");
            lines.color = double_to_color_u32(v);
        } else {
            lua_pop(state, 1);
        }

        lua_pushstring(state, "colormap");
        lua_rawget(state, tbl);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TSTRING) {
                lua_pop(state, 1);
                luaL_error(state, "scene.lines 'colormap' must be a string");
            }
            std::size_t clen = 0;
            const char* cs = lua_tolstring(state, -1, &clen);
            lines.colormap.assign(cs, clen);
            lua_pop(state, 1);
            if (lookup_ui_colormap_id(lines.colormap) < 0)
                luaL_error(state, "unknown colormap '%s'. Valid names: %s", lines.colormap.c_str(), ui_colormap_names_text());
        } else {
            lua_pop(state, 1);
        }

        auto read_opt_float = [&](const char* key, std::optional<float>& target, bool require_positive) {
            lua_pushstring(state, key);
            lua_rawget(state, tbl);
            if (!lua_isnil(state, -1)) {
                int isnum = 0;
                const double v = lua_tonumberx(state, -1, &isnum);
                lua_pop(state, 1);
                if (!isnum || !std::isfinite(v) || (require_positive && v <= 0.0)) {
                    luaL_error(
                        state,
                        require_positive
                            ? "scene.lines '%s' must be a finite positive number"
                            : "scene.lines '%s' must be a finite number",
                        key);
                }
                target = static_cast<float>(v);
                return;
            }
            lua_pop(state, 1);
        };
        read_opt_float("vmin", lines.vmin, false);
        read_opt_float("vmax", lines.vmax, false);
        read_opt_float("width", lines.width, true);

        lua_pushstring(state, "strip");
        lua_rawget(state, tbl);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "scene.lines 'strip' must be a boolean");
            }
            lines.strip = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);

        self->active_backend->area_link_read(UiLinkReadKind::source, slot);
        if (!resolve_ui_raw_source(*self->active_input, slot, &lines.source)) {
            self->record_missing_source(slot);
            return 0;
        }
        if (lines.source.source_id.empty())
            lines.source.source_id = self->resolve_key_space(slot, slot);

        read_scene_mark_fields(
            state, self, tbl, "scene.lines",
            lines.key, nullptr, lines.key_space, lines.auto_highlight, lines.selectable,
            lines.source.source_id);

        const std::int64_t rows = validate_scene_source_rows_and_cols(
            state, lines.source, lines.x, lines.y, lines.z, lines.color_col, UiColumnRef{}, "scene.lines");
        if (rows == 0) {
            self->record_empty_source(slot);
            return 0;
        }

        self->active_backend->scene_lines_source(std::string_view(id_raw, id_len), lines);
        return 0;
    }
    lua_pop(state, 1);

    lua_pushstring(state, "xs");
    lua_rawget(state, tbl);
    if (!lua_istable(state, -1)) {
        lua_pop(state, 1);
        luaL_error(state, "scene.lines requires 'xs' array");
    }
    const int xs_idx = lua_absindex(state, -1);

    lua_pushstring(state, "ys");
    lua_rawget(state, tbl);
    if (!lua_istable(state, -1)) {
        lua_pop(state, 2);
        luaL_error(state, "scene.lines requires 'ys' array");
    }
    const int ys_idx = lua_absindex(state, -1);

    const std::size_t n = static_cast<std::size_t>(lua_objlen(state, xs_idx));
    const std::size_t ny = static_cast<std::size_t>(lua_objlen(state, ys_idx));
    if (ny != n) {
        lua_pop(state, 2);
        luaL_error(state, "scene.lines 'xs' and 'ys' must have equal length");
    }
    self->consume_scene_points(state, n);

    std::vector<float> xs;
    std::vector<float> ys;
    read_finite_float_array(state, xs_idx, n, xs, "scene.lines xs");
    read_finite_float_array(state, ys_idx, n, ys, "scene.lines ys");
    lua_pop(state, 2);

    std::vector<float> zs;
    bool has_zs = false;
    lua_pushstring(state, "zs");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "scene.lines 'zs' must be an array");
        }
        const int zs_idx = lua_absindex(state, -1);
        if (static_cast<std::size_t>(lua_objlen(state, zs_idx)) != n) {
            lua_pop(state, 1);
            luaL_error(state, "scene.lines 'zs' length must match 'xs'");
        }
        read_finite_float_array(state, zs_idx, n, zs, "scene.lines zs");
        has_zs = true;
    }
    lua_pop(state, 1);

    std::vector<std::uint32_t> colors;
    bool has_colors = false;
    lua_pushstring(state, "colors");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "scene.lines 'colors' must be an array");
        }
        const int c_idx = lua_absindex(state, -1);
        if (static_cast<std::size_t>(lua_objlen(state, c_idx)) != n) {
            lua_pop(state, 1);
            luaL_error(state, "scene.lines 'colors' length must match 'xs'");
        }
        read_color_u32_array(state, c_idx, n, colors, "scene.lines colors");
        has_colors = true;
    }
    lua_pop(state, 1);

    std::optional<std::uint32_t> uniform_color;
    lua_pushstring(state, "color");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !std::isfinite(v))
            luaL_error(state, "scene.lines 'color' must be a finite number");
        uniform_color = double_to_color_u32(v);
    } else {
        lua_pop(state, 1);
    }

    std::optional<float> width;
    lua_pushstring(state, "width");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum || !std::isfinite(v) || v <= 0.0)
            luaL_error(state, "scene.lines 'width' must be a finite positive number");
        width = static_cast<float>(v);
    } else {
        lua_pop(state, 1);
    }

    bool strip = false;
    lua_pushstring(state, "strip");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "scene.lines 'strip' must be a boolean");
        }
        strip = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    UiSceneLines lines;
    lines.xs = xs.data();
    lines.ys = ys.data();
    lines.zs = has_zs ? zs.data() : nullptr;
    lines.count = n;
    lines.colors = has_colors ? colors.data() : nullptr;
    lines.color = uniform_color;
    lines.width = width;
    lines.strip = strip;
    read_scene_mark_fields(
        state, self, tbl, "scene.lines",
        lines.key, &lines.keys, lines.key_space, lines.auto_highlight, lines.selectable, "");
    if (!lines.keys.empty()) {
        const bool valid_len =
            (lines.keys.size() == n) || (!strip && n >= 2 && lines.keys.size() == (n / 2));
        if (!valid_len) {
            if (strip)
                luaL_error(state, "scene.lines 'keys' length must match 'xs'");
            else
                luaL_error(state, "scene.lines 'keys' length must match 'xs' or segment count (#xs / 2)");
        }
    }
    self->active_backend->scene_lines(std::string_view(id_raw, id_len), lines);
    return 0;
}

int l_scene_rect(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "rect");

    const UiCanvasRect r = self->active_backend->scene_rect();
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
    return 1;
}

int l_scene_input(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "input");

    push_scene_input_table(state, self->active_backend->scene_input());
    return 1;
}

int l_scene_world_to_pixels(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "world_to_pixels");

    const double x = check_finite_number(state, 1, "scene.world_to_pixels x");
    const double y = check_finite_number(state, 2, "scene.world_to_pixels y");
    const double z = opt_finite_number(state, 3, 0.0, "scene.world_to_pixels z");
    const auto [px, py] = self->active_backend->scene_world_to_pixels(x, y, z);
    lua_pushnumber(state, static_cast<double>(px));
    lua_pushnumber(state, static_cast<double>(py));
    return 2;
}

int l_scene_pixels_to_world(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "pixels_to_world");

    const float px = static_cast<float>(check_finite_number(state, 1, "scene.pixels_to_world px"));
    const float py = static_cast<float>(check_finite_number(state, 2, "scene.pixels_to_world py"));
    const double z = opt_finite_number(state, 3, 0.0, "scene.pixels_to_world z");
    const auto [wx, wy, wz] = self->active_backend->scene_pixels_to_world(px, py, z);
    lua_pushnumber(state, wx);
    lua_pushnumber(state, wy);
    lua_pushnumber(state, wz);
    return 3;
}

int l_scene_draw_line(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "draw_line");
    self->consume_canvas_primitives(state, 1);

    const float x1 = static_cast<float>(check_finite_number(state, 1, "scene draw_line x1"));
    const float y1 = static_cast<float>(check_finite_number(state, 2, "scene draw_line y1"));
    const float x2 = static_cast<float>(check_finite_number(state, 3, "scene draw_line x2"));
    const float y2 = static_cast<float>(check_finite_number(state, 4, "scene draw_line y2"));
    const std::uint32_t color = check_color_u32(state, 5);
    const float thickness =
        std::max(0.0f, static_cast<float>(opt_finite_number(state, 6, 1.0, "scene draw_line thickness")));
    self->active_backend->scene_draw_line(x1, y1, x2, y2, color, thickness);
    return 0;
}

int l_scene_draw_rect(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "draw_rect");
    self->consume_canvas_primitives(state, 1);

    const float x = static_cast<float>(check_finite_number(state, 1, "scene draw_rect x"));
    const float y = static_cast<float>(check_finite_number(state, 2, "scene draw_rect y"));
    const float w = static_cast<float>(check_finite_number(state, 3, "scene draw_rect w"));
    const float h = static_cast<float>(check_finite_number(state, 4, "scene draw_rect h"));
    const std::uint32_t color = check_color_u32(state, 5);
    const float thickness =
        std::max(0.0f, static_cast<float>(opt_finite_number(state, 6, 1.0, "scene draw_rect thickness")));
    self->active_backend->scene_draw_rect(x, y, w, h, color, thickness);
    return 0;
}

int l_scene_draw_rect_filled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "draw_rect_filled");
    self->consume_canvas_primitives(state, 1);

    const float x = static_cast<float>(check_finite_number(state, 1, "scene draw_rect_filled x"));
    const float y = static_cast<float>(check_finite_number(state, 2, "scene draw_rect_filled y"));
    const float w = static_cast<float>(check_finite_number(state, 3, "scene draw_rect_filled w"));
    const float h = static_cast<float>(check_finite_number(state, 4, "scene draw_rect_filled h"));
    const std::uint32_t color = check_color_u32(state, 5);
    self->active_backend->scene_draw_rect_filled(x, y, w, h, color);
    return 0;
}

int l_scene_draw_circle(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "draw_circle");
    self->consume_canvas_primitives(state, 1);

    const float cx = static_cast<float>(check_finite_number(state, 1, "scene draw_circle cx"));
    const float cy = static_cast<float>(check_finite_number(state, 2, "scene draw_circle cy"));
    const float r = static_cast<float>(check_finite_number(state, 3, "scene draw_circle r"));
    const std::uint32_t color = check_color_u32(state, 4);
    const float thickness =
        std::max(0.0f, static_cast<float>(opt_finite_number(state, 5, 1.0, "scene draw_circle thickness")));
    self->active_backend->scene_draw_circle(cx, cy, r, color, thickness);
    return 0;
}

int l_scene_draw_circle_filled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "draw_circle_filled");
    self->consume_canvas_primitives(state, 1);

    const float cx = static_cast<float>(check_finite_number(state, 1, "scene draw_circle_filled cx"));
    const float cy = static_cast<float>(check_finite_number(state, 2, "scene draw_circle_filled cy"));
    const float r = static_cast<float>(check_finite_number(state, 3, "scene draw_circle_filled r"));
    const std::uint32_t color = check_color_u32(state, 4);
    self->active_backend->scene_draw_circle_filled(cx, cy, r, color);
    return 0;
}

int l_scene_draw_text(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "draw_text");
    self->consume_canvas_primitives(state, 1);

    const float x = static_cast<float>(check_finite_number(state, 1, "scene draw_text x"));
    const float y = static_cast<float>(check_finite_number(state, 2, "scene draw_text y"));
    std::size_t len = 0;
    const char* text = luaL_checklstring(state, 3, &len);
    const std::uint32_t color = check_color_u32(state, 4);
    bool mono = false;
    if (!lua_isnoneornil(state, 5)) {
        luaL_checktype(state, 5, LUA_TBOOLEAN);
        mono = (lua_toboolean(state, 5) != 0);
    }
    self->active_backend->scene_draw_text(x, y, std::string_view(text, len), color, mono);
    return 0;
}

int l_scene_finish(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    require_scene_open(state, self, "finish");

    const auto gpu_t0 = caliper_ui::UiClock::now();
    self->notify_scene_pre_render();
    const UiGesturePointer ptr = self->active_backend->gesture_pointer();
    const std::string hit = self->active_backend->canvas_hit();
    if (!self->active_scene_hit_key.empty()) {
        self->staged_canvas_hits[self->active_scene_hit_key] = UiVm::Impl::CachedCanvasHit{
            hit, ptr.local_x, ptr.local_y, ptr.valid};
        self->gestures.end_scope(self->active_scene_hit_key);
    }
    self->scene_open = false;
    self->active_scene_hit_key.clear();
    self->active_canvas_cached_hit.clear();
    self->active_canvas_cached_hit_x = 0.0f;
    self->active_canvas_cached_hit_y = 0.0f;
    self->active_canvas_cached_hit_has_pos = false;
    self->active_coord_space = UiCoordSpace::Pixels;
    self->canvas_transform_depth = 0;
    self->reset_path_recording();
    UiSceneInput inp = self->active_backend->scene_finish();
    self->host_gpu_duration += (caliper_ui::UiClock::now() - gpu_t0);
    if (inp.hover_pick.has_value() || inp.pick.has_value()) {
        UiSourceMarkPick mp;
        mp.hover_pick = inp.hover_pick;
        mp.click_pick = inp.pick;
        self->ingest_mark_pick(mp, /*selectable=*/true);
        if (inp.hover_pick.has_value()) {
            const std::string sp = self->resolve_key_space(inp.hover_pick->space.value_or(""), "default");
            auto it = self->working_key_spaces.find(sp);
            if (it != self->working_key_spaces.end() && it->second.hovered.has_value())
                inp.hover_pick = it->second.hovered;
        }
        if (inp.pick.has_value()) {
            const std::string sp = self->resolve_key_space(inp.pick->space.value_or(""), "default");
            auto it = self->working_key_spaces.find(sp);
            if (it != self->working_key_spaces.end() && it->second.selection.has_value())
                inp.pick = it->second.selection;
        }
    }
    push_scene_input_table(state, inp);
    return 1;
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
        luaL_error(state, "unknown colormap '%s'. Valid names: %s", bad_name.c_str(), ui_colormap_names_text());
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

int l_theme_series_color(lua_State* state) {
    const double raw = check_finite_number(state, 1, "series_color index");
    std::size_t idx = 1;
    if (raw > 1.0) {
        const double fl = std::floor(raw);
        if (fl <= 5.0) {
            idx = static_cast<std::size_t>(fl);
        } else {
            double rem = std::fmod(fl - 6.0, 16.0);
            if (rem < 0.0) rem += 16.0;
            idx = 6u + static_cast<std::size_t>(rem);
        }
    }
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    const std::uint32_t col = (self && self->active_backend)
        ? self->active_backend->theme_series_color(idx)
        : evaluate_ui_series_color(idx);
    lua_pushnumber(state, static_cast<double>(col));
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
    if (key == "series_color") {
        lua_pushvalue(state, lua_upvalueindex(4));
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
    if (key == "focus") { lua_pushnumber(state, static_cast<double>(tok.focus)); return 1; }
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
    if (key == "space_1") { lua_pushnumber(state, static_cast<double>(tok.space_1)); return 1; }
    if (key == "space_2") { lua_pushnumber(state, static_cast<double>(tok.space_2)); return 1; }
    if (key == "space_3") { lua_pushnumber(state, static_cast<double>(tok.space_3)); return 1; }
    if (key == "rule_width") { lua_pushnumber(state, static_cast<double>(tok.rule_width)); return 1; }

    lua_pushnil(state);
    return 1;
}

}  // namespace

void register_plot_canvas_theme_modules(lua_State* L) {
    static const luaL_Reg kPlotFuncs[] = {
        {"begin", &l_plot_begin},
        {"line", &l_plot_line},
        {"scatter", &l_plot_scatter},
        {"scatter3d", &l_plot_scatter3d},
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
        {"begin", &l_canvas_begin},
        {"finish", &l_canvas_finish},
        {"hit", &l_canvas_hit},
        {"reserve", &l_canvas_reserve},
        {"input", &l_canvas_input},
        {"local_pointer", &l_canvas_local_pointer},
        {"set_space", &l_canvas_set_space},
        {"get_space", &l_canvas_get_space},
        {"with_space", &l_canvas_with_space},
        {"push_transform", &l_canvas_push_transform},
        {"pop_transform", &l_canvas_pop_transform},
        {"reset_transform", &l_canvas_reset_transform},
        {"translate", &l_canvas_translate},
        {"rotate", &l_canvas_rotate},
        {"scale", &l_canvas_scale},
        {"to_local", &l_canvas_to_local},
        {"to_screen", &l_canvas_to_screen},
        {"begin_path", &l_canvas_begin_path},
        {"move_to", &l_canvas_move_to},
        {"line_to", &l_canvas_line_to},
        {"quad_to", &l_canvas_quad_to},
        {"cubic_to", &l_canvas_cubic_to},
        {"arc", &l_canvas_arc},
        {"close_path", &l_canvas_close_path},
        {"fill", &l_canvas_fill},
        {"stroke", &l_canvas_stroke},
        {"polygon", &l_canvas_polygon},
        {"polyline", &l_canvas_polyline},
        {"line", &l_canvas_line},
        {"bezier_cubic", &l_canvas_bezier_cubic},
        {"bezier_quad", &l_canvas_bezier_quad},
        {"rect", &l_canvas_rect},
        {"rect_filled", &l_canvas_rect_filled},
        {"rounded_rect", &l_canvas_rounded_rect},
        {"rounded_rect_filled", &l_canvas_rounded_rect_filled},
        {"circle", &l_canvas_circle},
        {"circle_filled", &l_canvas_circle_filled},
        {"ellipse", &l_canvas_ellipse},
        {"ellipse_filled", &l_canvas_ellipse_filled},
        {"text", &l_canvas_text},
        {"text_size", &l_canvas_text_size},
        {"image", &l_canvas_image},
        {"drag", &l_canvas_drag},
        {"brush", &l_canvas_brush},
        {"lasso", &l_canvas_lasso},
        {"mark", &l_canvas_mark},
        {nullptr, nullptr},
    };

    static const luaL_Reg kSceneFuncs[] = {
        {"begin", &l_scene_begin},
        {"points", &l_scene_points},
        {"lines", &l_scene_lines},
        {"rect", &l_scene_rect},
        {"input", &l_scene_input},
        {"world_to_pixels", &l_scene_world_to_pixels},
        {"pixels_to_world", &l_scene_pixels_to_world},
        {"draw_line", &l_scene_draw_line},
        {"draw_rect", &l_scene_draw_rect},
        {"draw_rect_filled", &l_scene_draw_rect_filled},
        {"draw_circle", &l_scene_draw_circle},
        {"draw_circle_filled", &l_scene_draw_circle_filled},
        {"draw_text", &l_scene_draw_text},
        {"finish", &l_scene_finish},
        {nullptr, nullptr},
    };

    register_table_funcs(L, "plot", kPlotFuncs);
    register_table_funcs(L, "canvas", kCanvasFuncs);
    register_table_funcs(L, "scene", kSceneFuncs);

    lua_newtable(L);
    lua_newtable(L);
    lua_pushcfunction(L, &l_theme_colormap, "theme.colormap");
    lua_pushcfunction(L, &l_theme_rgba, "theme.rgba");
    lua_pushcfunction(L, &l_theme_with_alpha, "theme.with_alpha");
    lua_pushcfunction(L, &l_theme_series_color, "theme.series_color");
    lua_pushcclosure(L, &l_theme_index, "theme.__index", 4);
    lua_setfield(L, -2, "__index");
    lua_pushstring(L, "locked");
    lua_setfield(L, -2, "__metatable");
    lua_setreadonly(L, -1, 1);
    lua_setmetatable(L, -2);
    lua_setreadonly(L, -1, 1);
    lua_setglobal(L, "theme");
}

}  // namespace caliper_ui
