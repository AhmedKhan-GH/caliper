#include "ui_piece/ui_vm_internal.h"
#include "ui_piece/ui_limits.h"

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
#include <vector>

namespace caliper_ui {
namespace {

constexpr int kMaxLayoutDepth = 32;
constexpr int kMaxTableDepth = 4;
constexpr int kMaxTabBarDepth = 4;
constexpr std::size_t kMaxHintBytes = 256;

thread_local int g_layout_depth = 0;

double check_finite_number(lua_State* state, int idx, const char* what) {
    const double v = luaL_checknumber(state, idx);
    if (!std::isfinite(v))
        luaL_error(state, "%s must be a finite number", what);
    return v;
}

double opt_finite_number(lua_State* state, int idx, double def, const char* what) {
    if (lua_isnoneornil(state, idx))
        return def;
    const double v = luaL_checknumber(state, idx);
    if (!std::isfinite(v))
        luaL_error(state, "%s must be a finite number", what);
    return v;
}

int clamp_to_int(double v) {
    constexpr double kMinInt = static_cast<double>(std::numeric_limits<int>::min());
    constexpr double kMaxInt = static_cast<double>(std::numeric_limits<int>::max());
    const double clamped = std::max(kMinInt, std::min(kMaxInt, std::round(v)));
    return static_cast<int>(clamped);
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

void parse_area_opts(lua_State* state, int idx, UiAreaOptions& opts) {
    luaL_checktype(state, idx, LUA_TTABLE);
    const int abs_idx = lua_absindex(state, idx);
    lua_pushnil(state);
    while (lua_next(state, abs_idx) != 0) {
        if (lua_type(state, -2) != LUA_TSTRING) {
            lua_pop(state, 2);
            luaL_error(state, "area options table keys must be strings");
        }
        std::size_t klen = 0;
        const char* ks = lua_tolstring(state, -2, &klen);
        const std::string_view key(ks, klen);
        if (key == "order") {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            if (!isnum || !std::isfinite(v)) {
                lua_pop(state, 2);
                luaL_error(state, "area option 'order' must be a finite number");
            }
            opts.order = std::clamp(v, -1e6, 1e6);
        } else if (key == "bg") {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            if (!isnum || !std::isfinite(v)) {
                lua_pop(state, 2);
                luaL_error(state, "area option 'bg' must be a finite color number");
            }
            opts.bg = double_to_color_u32(v);
        } else if (key == "border") {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 2);
                luaL_error(state, "area option 'border' must be a boolean");
            }
            opts.border = (lua_toboolean(state, -1) != 0);
        } else if (key == "padding") {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            if (!isnum || !std::isfinite(v) || v < 0.0) {
                lua_pop(state, 2);
                luaL_error(state, "area option 'padding' must be a non-negative finite number");
            }
            opts.padding = static_cast<float>(std::clamp(v, 0.0, 1024.0));
        } else if (key == "scroll") {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 2);
                luaL_error(state, "area option 'scroll' must be a boolean");
            }
            opts.scroll = (lua_toboolean(state, -1) != 0);
        } else if (key == "interactive") {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 2);
                luaL_error(state, "area option 'interactive' must be a boolean");
            }
            opts.interactive = (lua_toboolean(state, -1) != 0);
        } else {
            const std::string bad_key(key);
            lua_pop(state, 2);
            luaL_error(state, "unknown area option '%s'", bad_key.c_str());
        }
        lua_pop(state, 1);
    }
}

void parse_slider_opts(lua_State* state, int idx, UiSliderOptions& opts, bool is_int = false) {
    luaL_checktype(state, idx, LUA_TTABLE);

    lua_pushstring(state, "logarithmic");
    lua_rawget(state, idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "slider option 'logarithmic' must be a boolean");
        }
        opts.logarithmic = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "format");
    lua_rawget(state, idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "slider option 'format' must be a string");
        }
        std::size_t flen = 0;
        const char* fs = lua_tolstring(state, -1, &flen);
        const std::string_view fv(fs, flen);
        const bool ok = is_int ? validate_ui_int_format(fv) : validate_ui_numeric_format(fv);
        if (!ok) {
            lua_pop(state, 1);
            luaL_error(
                state,
                is_int
                    ? "slider_int format must be a simple integer format such as '%%d'"
                    : "slider format must be a simple float format such as '%%.3f'");
        }
        opts.format.assign(fv.data(), fv.size());
    }
    lua_pop(state, 1);
}

void parse_table_opts(lua_State* state, int idx, UiTableOptions& opts) {
    luaL_checktype(state, idx, LUA_TTABLE);

    auto read_bool = [&](const char* key, bool& target) {
        lua_pushstring(state, key);
        lua_rawget(state, idx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "table option '%s' must be a boolean", key);
            }
            target = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);
    };

    auto read_float = [&](const char* key, float& target) {
        lua_pushstring(state, key);
        lua_rawget(state, idx);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            if (!isnum || !std::isfinite(v)) {
                lua_pop(state, 1);
                luaL_error(state, "table option '%s' must be a finite number", key);
            }
            target = static_cast<float>(v);
        }
        lua_pop(state, 1);
    };

    read_bool("borders", opts.borders);
    read_bool("row_bg", opts.row_bg);
    read_bool("resizable", opts.resizable);
    read_bool("scroll_y", opts.scroll_y);
    read_bool("fixed_fit", opts.fixed_fit);
    read_bool("booktabs", opts.booktabs);
    read_float("width", opts.width);
    read_float("height", opts.height);
    read_float("row_height", opts.row_height);
}

void parse_input_text_opts(lua_State* state, int idx, UiInputTextOptions& opts) {
    luaL_checktype(state, idx, LUA_TTABLE);

    lua_pushstring(state, "hint");
    lua_rawget(state, idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "input_text option 'hint' must be a string");
        }
        std::size_t hlen = 0;
        const char* hs = lua_tolstring(state, -1, &hlen);
        if (hlen > kMaxHintBytes) {
            lua_pop(state, 1);
            luaL_error(state, "input_text option 'hint' exceeds maximum byte length (%zu)", kMaxHintBytes);
        }
        opts.hint.assign(hs, hlen);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "max_length");
    lua_rawget(state, idx);
    if (!lua_isnil(state, -1)) {
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        if (!isnum || !std::isfinite(v) || std::floor(v) != v ||
            v < 1.0 || v > static_cast<double>(limits::kInputTextBytesMax)) {
            lua_pop(state, 1);
            luaL_error(
                state,
                "input_text option 'max_length' must be an integer between 1 and %zu",
                limits::kInputTextBytesMax);
        }
        opts.max_length = static_cast<std::size_t>(v);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "enter_only");
    lua_rawget(state, idx);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "input_text option 'enter_only' must be a boolean");
        }
        opts.enter_only = (lua_toboolean(state, -1) != 0);
    }
    lua_pop(state, 1);
}

std::vector<std::string> read_string_array(lua_State* state, int idx, const char* what) {
    luaL_checktype(state, idx, LUA_TTABLE);
    const int n = lua_objlen(state, idx);
    if (n <= 0)
        luaL_error(state, "%s must be a non-empty array of strings", what);
    if (static_cast<std::size_t>(n) > limits::kChoiceItemsMax)
        luaL_error(state, "%s exceeds maximum item count (%zu)", what, limits::kChoiceItemsMax);

    std::vector<std::string> items;
    items.reserve(static_cast<std::size_t>(n));
    for (int i = 1; i <= n; ++i) {
        lua_rawgeti(state, idx, i);
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "%s element %d must be a string", what, i);
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        items.emplace_back(s, slen);
        lua_pop(state, 1);
    }
    return items;
}

template <typename EndFn>
struct LayoutScopeGuard {
    UiVm::Impl* self;
    bool saved_plot_open;
    bool saved_scene_open;
    bool saved_canvas_explicit_scope;
    int saved_table_depth;
    int saved_tab_bar_depth;
    int saved_tab_item_depth;
    int saved_disabled_depth;
    int saved_area_depth;
    EndFn end_fn;

    LayoutScopeGuard(UiVm::Impl* impl, EndFn fn)
        : self(impl),
          saved_plot_open(impl->plot_open),
          saved_scene_open(impl->scene_open),
          saved_canvas_explicit_scope(impl->canvas_explicit_scope),
          saved_table_depth(impl->table_depth),
          saved_tab_bar_depth(impl->tab_bar_depth),
          saved_tab_item_depth(impl->tab_item_depth),
          saved_disabled_depth(impl->disabled_depth),
          saved_area_depth(impl->area_depth),
          end_fn(std::move(fn)) {
        ++g_layout_depth;
    }

    ~LayoutScopeGuard() {
        --g_layout_depth;
        if (!self || !self->active_backend)
            return;

        // Only close the enclosing layout scope when inner immediate-mode scopes
        // remain balanced; on an uncaught mid-plot or mid-table fault, UiPanelHost
        // unwinds all open ImGui/ImPlot stacks in LIFO order via UiCheckpoint.
        if (self->plot_open == saved_plot_open &&
            self->scene_open == saved_scene_open &&
            self->canvas_explicit_scope == saved_canvas_explicit_scope &&
            self->table_depth == saved_table_depth &&
            self->tab_bar_depth == saved_tab_bar_depth &&
            self->tab_item_depth == saved_tab_item_depth &&
            self->disabled_depth == saved_disabled_depth &&
            self->area_depth == saved_area_depth) {
            end_fn();
        }
    }
};

template <typename EndFn>
LayoutScopeGuard<EndFn> make_layout_guard(UiVm::Impl* impl, EndFn fn) {
    return LayoutScopeGuard<EndFn>(impl, std::move(fn));
}

// ---- Layout helpers ---------------------------------------------------------

int l_ui_row(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    luaL_checktype(state, 1, LUA_TFUNCTION);
    if (g_layout_depth >= kMaxLayoutDepth)
        luaL_error(state, "UI layout nesting depth exceeds maximum (%d)", kMaxLayoutDepth);

    self->active_backend->row_begin();
    auto guard = make_layout_guard(self, [self]() { self->active_backend->row_end(); });
    lua_pushvalue(state, 1);
    lua_call(state, 0, 0);
    return 0;
}

int l_ui_same_line(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    const double offset = opt_finite_number(state, 1, 0.0, "same_line offset");
    const double spacing = opt_finite_number(state, 2, -1.0, "same_line spacing");
    self->active_backend->same_line(static_cast<float>(offset), static_cast<float>(spacing));
    return 0;
}

int l_ui_column(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    luaL_checktype(state, 1, LUA_TFUNCTION);
    if (g_layout_depth >= kMaxLayoutDepth)
        luaL_error(state, "UI layout nesting depth exceeds maximum (%d)", kMaxLayoutDepth);

    self->active_backend->column_begin();
    auto guard = make_layout_guard(self, [self]() { self->active_backend->column_end(); });
    lua_pushvalue(state, 1);
    lua_call(state, 0, 0);
    return 0;
}

int l_ui_group(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    luaL_checktype(state, 1, LUA_TFUNCTION);
    if (g_layout_depth >= kMaxLayoutDepth)
        luaL_error(state, "UI layout nesting depth exceeds maximum (%d)", kMaxLayoutDepth);

    self->active_backend->group_begin();
    auto guard = make_layout_guard(self, [self]() { self->active_backend->group_end(); });
    lua_pushvalue(state, 1);
    lua_call(state, 0, 0);
    return 0;
}

int l_ui_field_row(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t llen = 0;
    const char* label = luaL_checklstring(state, 1, &llen);

    std::optional<std::string_view> value_opt;
    int fn_idx = 3;
    if (lua_isfunction(state, 2) && lua_isnoneornil(state, 3)) {
        fn_idx = 2;
    } else {
        if (!lua_isnoneornil(state, 2)) {
            std::size_t vlen = 0;
            const char* vs = luaL_checklstring(state, 2, &vlen);
            value_opt = std::string_view(vs, vlen);
        }
        luaL_checktype(state, 3, LUA_TFUNCTION);
    }

    if (g_layout_depth >= kMaxLayoutDepth)
        luaL_error(state, "UI layout nesting depth exceeds maximum (%d)", kMaxLayoutDepth);

    self->active_backend->field_row_begin(std::string_view(label, llen), value_opt);
    auto guard = make_layout_guard(self, [self]() { self->active_backend->field_row_end(); });
    lua_pushvalue(state, fn_idx);
    lua_call(state, 0, 0);
    self->before_ui_or_plot_call(state);
    return 0;
}

int l_ui_separator(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    self->active_backend->separator();
    return 0;
}

int l_ui_spacing(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->active_backend->spacing();
    return 0;
}

int l_ui_dummy(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    const double w = check_finite_number(state, 1, "dummy width");
    const double h = check_finite_number(state, 2, "dummy height");
    if (w < 0.0 || h < 0.0)
        luaL_error(state, "dummy dimensions must be non-negative");
    self->active_backend->dummy(static_cast<float>(w), static_cast<float>(h));
    return 0;
}

int l_ui_indent(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    const double w = check_finite_number(state, 1, "indent width");
    luaL_checktype(state, 2, LUA_TFUNCTION);
    if (g_layout_depth >= kMaxLayoutDepth)
        luaL_error(state, "UI layout nesting depth exceeds maximum (%d)", kMaxLayoutDepth);

    const float wf = static_cast<float>(w);
    self->active_backend->indent_begin(wf);
    auto guard = make_layout_guard(self, [self, wf]() { self->active_backend->indent_end(wf); });
    lua_pushvalue(state, 2);
    lua_call(state, 0, 0);
    return 0;
}

int l_ui_disabled(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    luaL_checktype(state, 1, LUA_TBOOLEAN);
    luaL_checktype(state, 2, LUA_TFUNCTION);
    if (g_layout_depth >= kMaxLayoutDepth)
        luaL_error(state, "UI layout nesting depth exceeds maximum (%d)", kMaxLayoutDepth);

    const bool disabled = (lua_toboolean(state, 1) != 0);
    self->active_backend->disabled_begin(disabled);
    ++self->disabled_depth;
    auto guard = make_layout_guard(self, [self]() {
        if (self->disabled_depth > 0) {
            --self->disabled_depth;
            self->active_backend->disabled_end();
        }
    });
    lua_pushvalue(state, 2);
    lua_call(state, 0, 0);
    return 0;
}

int l_ui_cursor_pos(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const auto [x, y] = self->active_backend->cursor_pos();
    lua_pushnumber(state, x);
    lua_pushnumber(state, y);
    return 2;
}

int l_ui_set_cursor_pos(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    const double x = check_finite_number(state, 1, "set_cursor_pos x");
    const double y = check_finite_number(state, 2, "set_cursor_pos y");
    self->active_backend->set_cursor_pos(static_cast<float>(x), static_cast<float>(y));
    return 0;
}

int l_ui_set_next_width(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    const double w = check_finite_number(state, 1, "set_next_width");
    self->active_backend->set_next_width(static_cast<float>(w));
    return 0;
}

int l_ui_text_width(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* s = luaL_checklstring(state, 1, &len);
    bool mono = false;
    if (!lua_isnoneornil(state, 2)) {
        luaL_checktype(state, 2, LUA_TBOOLEAN);
        mono = (lua_toboolean(state, 2) != 0);
    }
    const float w = self->active_backend->text_width(std::string_view(s, len), mono);
    lua_pushnumber(state, static_cast<double>(w));
    return 1;
}

int l_ui_frame_height(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    lua_pushnumber(state, static_cast<double>(self->active_backend->frame_height()));
    return 1;
}

int l_ui_text_line_height(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    lua_pushnumber(state, static_cast<double>(self->active_backend->text_line_height()));
    return 1;
}

int l_ui_item_hovered(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    bool allow_disabled = false;
    if (!lua_isnoneornil(state, 1)) {
        luaL_checktype(state, 1, LUA_TBOOLEAN);
        allow_disabled = (lua_toboolean(state, 1) != 0);
    }
    lua_pushboolean(state, self->active_backend->item_hovered(allow_disabled) ? 1 : 0);
    return 1;
}

int l_ui_item_deactivated_after_edit(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    lua_pushboolean(state, self->active_backend->item_deactivated_after_edit() ? 1 : 0);
    return 1;
}

int l_ui_scroll(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* id = luaL_checklstring(state, 1, &len);
    const double w = check_finite_number(state, 2, "scroll width");
    const double h = check_finite_number(state, 3, "scroll height");
    luaL_checktype(state, 4, LUA_TFUNCTION);
    if (g_layout_depth >= kMaxLayoutDepth)
        luaL_error(state, "UI layout nesting depth exceeds maximum (%d)", kMaxLayoutDepth);

    const bool vis = self->active_backend->scroll_begin(
        std::string_view(id, len),
        static_cast<float>(w),
        static_cast<float>(h));
    auto guard = make_layout_guard(self, [self]() { self->active_backend->scroll_end(); });
    if (vis) {
        lua_pushvalue(state, 4);
        lua_call(state, 0, 0);
        self->before_ui_or_plot_call(state);
    }
    return 0;
}

int l_ui_area(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    if (self->canvas_reserved && self->canvas_explicit_scope)
        luaL_error(state, "ui.area cannot be called inside canvas.begin");
    if (self->plot_open)
        luaL_error(state, "ui.area cannot be called inside plot.begin");
    if (self->scene_open)
        luaL_error(state, "ui.area cannot be called inside scene.begin");
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);

    std::size_t len = 0;
    const char* id = luaL_checklstring(state, 1, &len);
    const double x = check_finite_number(state, 2, "area x");
    const double y = check_finite_number(state, 3, "area y");
    const double w = check_finite_number(state, 4, "area width");
    const double h = check_finite_number(state, 5, "area height");
    if (w < 0.0 || h < 0.0)
        luaL_error(state, "area width and height must be non-negative");

    UiAreaOptions opts;
    int fn_idx = 6;
    const int arg6_type = lua_type(state, 6);
    if (arg6_type == LUA_TFUNCTION) {
        fn_idx = 6;
    } else if (arg6_type == LUA_TTABLE) {
        parse_area_opts(state, 6, opts);
        luaL_checktype(state, 7, LUA_TFUNCTION);
        fn_idx = 7;
    } else if (arg6_type == LUA_TNIL) {
        luaL_checktype(state, 7, LUA_TFUNCTION);
        fn_idx = 7;
    } else {
        luaL_error(state, "ui.area expects a callback function or options table as argument 6");
    }

    self->check_guard(state, static_cast<std::uint64_t>(self->area_depth) + 1,
                      self->limits.max_area_depth, self->area_depth_max_used, "ui.area nesting depth");
    if (g_layout_depth >= kMaxLayoutDepth)
        luaL_error(state, "UI layout nesting depth exceeds maximum (%d)", kMaxLayoutDepth);

    const bool vis = self->active_backend->area_begin(
        std::string_view(id, len),
        static_cast<float>(std::clamp(x, 0.0, 1.0)),
        static_cast<float>(std::clamp(y, 0.0, 1.0)),
        static_cast<float>(std::clamp(w, 0.0, 1.0)),
        static_cast<float>(std::clamp(h, 0.0, 1.0)),
        opts);
    ++self->area_depth;
    const int entry_table_depth = self->table_depth;
    const int entry_tab_bar_depth = self->tab_bar_depth;
    const int entry_tab_item_depth = self->tab_item_depth;
    const int entry_disabled_depth = self->disabled_depth;
    auto guard = make_layout_guard(self, [self]() {
        if (self->area_depth > 0)
            --self->area_depth;
        self->active_backend->area_end();
    });
    if (vis) {
        lua_pushvalue(state, fn_idx);
        lua_call(state, 0, 0);
        self->before_ui_or_plot_call(state);
        if (self->plot_open)
            luaL_error(state, "call plot.finish() before exiting ui.area");
        if (self->scene_open)
            luaL_error(state, "call scene.finish() before exiting ui.area");
        if (self->table_depth != entry_table_depth ||
            self->tab_bar_depth != entry_tab_bar_depth ||
            self->tab_item_depth != entry_tab_item_depth ||
            self->disabled_depth != entry_disabled_depth) {
            luaL_error(state, "unclosed table, tab, or disabled scope inside ui.area");
        }
    }
    return 0;
}

int l_ui_begin_table(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    if (self->scene_open)
        luaL_error(state, "ui.begin_table cannot be called inside scene.begin");
    self->consume_widget(state);
    if (self->table_depth >= kMaxTableDepth)
        luaL_error(state, "table nesting depth exceeds maximum (%d)", kMaxTableDepth);

    std::size_t len = 0;
    const char* id = luaL_checklstring(state, 1, &len);
    const double raw_cols = check_finite_number(state, 2, "table column count");
    if (std::floor(raw_cols) != raw_cols ||
        raw_cols < 1.0 ||
        raw_cols > static_cast<double>(limits::kTableColumnsMax)) {
        luaL_error(
            state,
            "table column count must be an integer between 1 and %zu",
            limits::kTableColumnsMax);
    }
    const int cols = static_cast<int>(raw_cols);

    UiTableOptions opts;
    if (!lua_isnoneornil(state, 3))
        parse_table_opts(state, 3, opts);

    const bool open = self->active_backend->begin_table(std::string_view(id, len), cols, opts);
    if (open)
        ++self->table_depth;
    lua_pushboolean(state, open ? 1 : 0);
    return 1;
}

int l_ui_table_setup_column(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    if (self->table_depth <= 0)
        luaL_error(state, "table_setup_column requires an open table");

    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    const double width = opt_finite_number(state, 2, 0.0, "table column width");
    self->active_backend->table_setup_column(std::string_view(label, len), static_cast<float>(width));
    return 0;
}

int l_ui_table_headers_row(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    if (self->table_depth <= 0)
        luaL_error(state, "table_headers_row requires an open table");

    if (lua_isnoneornil(state, 1)) {
        self->active_backend->table_headers_row();
        return 0;
    }
    luaL_checktype(state, 1, LUA_TTABLE);
    const int n = lua_objlen(state, 1);
    std::vector<UiTableHeaderSwatch> swatches;
    swatches.reserve(static_cast<std::size_t>(std::max(0, n)));
    for (int i = 1; i <= n; ++i) {
        lua_rawgeti(state, 1, i);
        if (lua_istable(state, -1)) {
            const int item = lua_absindex(state, -1);
            UiTableHeaderSwatch sw;
            lua_pushstring(state, "col");
            lua_rawget(state, item);
            const double col1 = lua_tonumber(state, -1);
            lua_pop(state, 1);
            lua_pushstring(state, "color");
            lua_rawget(state, item);
            const double col_u32 = lua_tonumber(state, -1);
            lua_pop(state, 1);
            lua_pushstring(state, "right");
            lua_rawget(state, item);
            const bool right = lua_toboolean(state, -1) != 0;
            lua_pop(state, 1);
            if (std::isfinite(col1) && col1 >= 1.0 && std::isfinite(col_u32) && col_u32 >= 0.0) {
                sw.col_0based = static_cast<int>(col1) - 1;
                sw.color = static_cast<std::uint32_t>(col_u32);
                sw.right_aligned = right;
                swatches.push_back(sw);
            }
        }
        lua_pop(state, 1);
    }
    self->active_backend->table_headers_row_swatches(swatches);
    return 0;
}

int l_ui_table_source_rows(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    if (self->table_depth <= 0)
        luaL_error(state, "table_source_rows requires an open table");

    std::size_t slen = 0;
    const char* slot = luaL_checklstring(state, 1, &slen);
    UiTableSourceRows req;
    if (!self->active_input || !resolve_ui_raw_source(*self->active_input, std::string_view(slot, slen), &req.source))
        return 0;
    const std::size_t rows = req.source.table_rows && req.source.table_rows->is_array()
        ? req.source.table_rows->size() : 0;
    self->consume_guard(state, rows, self->limits.max_table_rows, self->table_rows_max_used, "table rows");
    if (!lua_isnoneornil(state, 2)) {
        luaL_checktype(state, 2, LUA_TTABLE);
        lua_pushstring(state, "row_height");
        lua_rawget(state, 2);
        if (!lua_isnil(state, -1)) {
            int isnum = 0;
            const double v = lua_tonumberx(state, -1, &isnum);
            if (isnum && std::isfinite(v) && v >= 0.0)
                req.row_height = static_cast<float>(v);
        }
        lua_pop(state, 1);

        lua_pushstring(state, "numeric");
        lua_rawget(state, 2);
        if (lua_istable(state, -1)) {
            const int tbl = lua_absindex(state, -1);
            const int nn = lua_objlen(state, tbl);
            req.numeric.reserve(static_cast<std::size_t>(std::max(0, nn)));
            for (int i = 1; i <= nn; ++i) {
                lua_rawgeti(state, tbl, i);
                req.numeric.push_back(lua_toboolean(state, -1) != 0);
                lua_pop(state, 1);
            }
        }
        lua_pop(state, 1);
    }
    self->active_backend->table_source_rows(req);
    return 0;
}

int l_ui_table_next_row(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    if (self->table_depth <= 0)
        luaL_error(state, "table_next_row requires an open table");

    self->active_backend->table_next_row();
    return 0;
}

int l_ui_table_next_column(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    if (self->table_depth <= 0)
        luaL_error(state, "table_next_column requires an open table");

    const bool vis = self->active_backend->table_next_column();
    lua_pushboolean(state, vis ? 1 : 0);
    return 1;
}

int l_ui_end_table(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    if (self->table_depth > 0) {
        --self->table_depth;
        self->active_backend->end_table();
    }
    return 0;
}

int l_ui_tabs(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);

    std::size_t len = 0;
    const char* id = luaL_checklstring(state, 1, &len);
    const std::vector<std::string> items = read_string_array(state, 2, "tabs items");

    std::optional<int> current_opt;
    if (!lua_isnoneornil(state, 3)) {
        const double raw_cur = check_finite_number(state, 3, "tabs current index");
        current_opt = clamp_to_int(raw_cur);
    }

    const auto [idx, changed] =
        self->active_backend->tabs(std::string_view(id, len), items, current_opt);
    lua_pushnumber(state, static_cast<double>(idx));
    lua_pushboolean(state, changed ? 1 : 0);
    return 2;
}

int l_ui_begin_tab_bar(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    if (self->tab_bar_depth >= kMaxTabBarDepth)
        luaL_error(state, "tab bar nesting depth exceeds maximum (%d)", kMaxTabBarDepth);

    std::size_t len = 0;
    const char* id = luaL_checklstring(state, 1, &len);
    const bool open = self->active_backend->begin_tab_bar(std::string_view(id, len));
    if (open)
        ++self->tab_bar_depth;
    lua_pushboolean(state, open ? 1 : 0);
    return 1;
}

int l_ui_begin_tab_item(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    if (self->tab_bar_depth <= 0)
        luaL_error(state, "begin_tab_item requires an open tab bar");
    if (self->tab_item_depth != 0)
        luaL_error(state, "nested begin_tab_item is not allowed");

    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    const bool open = self->active_backend->begin_tab_item(std::string_view(label, len));
    if (open)
        ++self->tab_item_depth;
    lua_pushboolean(state, open ? 1 : 0);
    return 1;
}

int l_ui_end_tab_item(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    if (self->tab_item_depth > 0) {
        --self->tab_item_depth;
        self->active_backend->end_tab_item();
    }
    return 0;
}

int l_ui_end_tab_bar(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    while (self->tab_item_depth > 0) {
        --self->tab_item_depth;
        self->active_backend->end_tab_item();
    }
    if (self->tab_bar_depth > 0) {
        --self->tab_bar_depth;
        self->active_backend->end_tab_bar();
    }
    return 0;
}

int l_ui_collapsing_header(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);

    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    bool default_open = false;
    if (!lua_isnoneornil(state, 2)) {
        luaL_checktype(state, 2, LUA_TBOOLEAN);
        default_open = (lua_toboolean(state, 2) != 0);
    }

    const bool open = self->active_backend->collapsing_header(std::string_view(label, len), default_open);
    lua_pushboolean(state, open ? 1 : 0);
    return 1;
}

int l_ui_avail_size(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    const auto [w, h] = self->active_backend->avail_size();
    lua_pushnumber(state, static_cast<double>(w));
    lua_pushnumber(state, static_cast<double>(h));
    return 2;
}

// ---- Widgets & controls -----------------------------------------------------

int l_ui_text_impl(lua_State* state, bool muted, bool mono) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state, /*reserve_text=*/false);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* s = luaL_checklstring(state, 1, &len);
    // A long text without wrapping draws only its visible lines, as Dear ImGui does, thus it reserves
    // only those; a wrapped text reserves every byte.
    self->reserve_host_bytes(state, self->active_backend->text_bytes(std::string_view(s, len), mono));
    self->active_backend->text(std::string_view(s, len), muted, mono);
    return 0;
}

int l_ui_text(lua_State* state) { return l_ui_text_impl(state, false, false); }
int l_ui_text_muted(lua_State* state) { return l_ui_text_impl(state, true, false); }
int l_ui_text_mono(lua_State* state) { return l_ui_text_impl(state, false, true); }

int l_ui_button(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    const double raw_w = luaL_optnumber(state, 2, 0.0);
    const double raw_h = luaL_optnumber(state, 3, 0.0);
    const float w = std::isfinite(raw_w) ? static_cast<float>(raw_w) : 0.0f;
    const float h = std::isfinite(raw_h) ? static_cast<float>(raw_h) : 0.0f;
    const bool clicked = self->active_backend->button(std::string_view(label, len), w, h);
    lua_pushboolean(state, clicked ? 1 : 0);
    return 1;
}

int l_ui_small_button(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    const bool clicked = self->active_backend->small_button(std::string_view(label, len));
    lua_pushboolean(state, clicked ? 1 : 0);
    return 1;
}

int l_ui_checkbox(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    luaL_checktype(state, 2, LUA_TBOOLEAN);
    const bool value = (lua_toboolean(state, 2) != 0);
    const auto [next_v, changed] =
        self->active_backend->checkbox(std::string_view(label, len), value);
    lua_pushboolean(state, next_v ? 1 : 0);
    lua_pushboolean(state, changed ? 1 : 0);
    return 2;
}

int l_ui_toggle(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    luaL_checktype(state, 2, LUA_TBOOLEAN);
    const bool value = (lua_toboolean(state, 2) != 0);
    const auto [next_v, changed] =
        self->active_backend->toggle(std::string_view(label, len), value);
    lua_pushboolean(state, next_v ? 1 : 0);
    lua_pushboolean(state, changed ? 1 : 0);
    return 2;
}

int l_ui_slider(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    const double value = check_finite_number(state, 2, "slider value");
    const double min_v = check_finite_number(state, 3, "slider min");
    const double max_v = check_finite_number(state, 4, "slider max");

    std::pair<double, bool> res;
    if (lua_isnoneornil(state, 5)) {
        res = self->active_backend->slider(std::string_view(label, len), value, min_v, max_v);
    } else {
        UiSliderOptions opts;
        parse_slider_opts(state, 5, opts);
        res = self->active_backend->slider_ex(std::string_view(label, len), value, min_v, max_v, opts);
    }
    lua_pushnumber(state, res.first);
    lua_pushboolean(state, res.second ? 1 : 0);
    return 2;
}

int l_ui_slider_int(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    const int value = clamp_to_int(check_finite_number(state, 2, "slider_int value"));
    const int min_v = clamp_to_int(check_finite_number(state, 3, "slider_int min"));
    const int max_v = clamp_to_int(check_finite_number(state, 4, "slider_int max"));

    std::pair<int, bool> res;
    if (lua_isnoneornil(state, 5)) {
        res = self->active_backend->slider_int(std::string_view(label, len), value, min_v, max_v);
    } else {
        UiSliderOptions opts;
        parse_slider_opts(state, 5, opts, /*is_int=*/true);
        res = self->active_backend->slider_int_ex(std::string_view(label, len), value, min_v, max_v, opts);
    }
    lua_pushnumber(state, static_cast<double>(res.first));
    lua_pushboolean(state, res.second ? 1 : 0);
    return 2;
}

int l_ui_range(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    const double lo = check_finite_number(state, 2, "range lo");
    const double hi = check_finite_number(state, 3, "range hi");
    const double min_v = check_finite_number(state, 4, "range min");
    const double max_v = check_finite_number(state, 5, "range max");

    UiSliderOptions opts;
    if (!lua_isnoneornil(state, 6))
        parse_slider_opts(state, 6, opts);

    const auto [next_lo, next_hi, changed] =
        self->active_backend->range(std::string_view(label, len), lo, hi, min_v, max_v, opts);
    lua_pushnumber(state, next_lo);
    lua_pushnumber(state, next_hi);
    lua_pushboolean(state, changed ? 1 : 0);
    return 3;
}

int l_ui_input_text(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t llen = 0;
    const char* label = luaL_checklstring(state, 1, &llen);
    std::size_t vlen = 0;
    const char* value = luaL_checklstring(state, 2, &vlen);
    if (vlen > limits::kInputTextBytesMax) {
        luaL_error(
            state,
            "input_text value exceeds maximum byte length (%zu)",
            limits::kInputTextBytesMax);
    }

    UiInputTextOptions opts;
    if (!lua_isnoneornil(state, 3))
        parse_input_text_opts(state, 3, opts);

    const auto [next_str, changed] = self->active_backend->input_text(
        std::string_view(label, llen),
        std::string_view(value, vlen),
        opts);
    lua_pushlstring(state, next_str.data(), next_str.size());
    lua_pushboolean(state, changed ? 1 : 0);
    return 2;
}

int l_ui_combo(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    const int current = clamp_to_int(check_finite_number(state, 2, "combo current index"));
    const std::vector<std::string> items = read_string_array(state, 3, "combo items");

    const auto [next_idx, changed] =
        self->active_backend->combo(std::string_view(label, len), current, items);
    lua_pushnumber(state, static_cast<double>(next_idx));
    lua_pushboolean(state, changed ? 1 : 0);
    return 2;
}

int l_ui_segmented(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    const int current = clamp_to_int(check_finite_number(state, 2, "segmented current index"));
    const std::vector<std::string> items = read_string_array(state, 3, "segmented items");

    const auto [next_idx, changed] =
        self->active_backend->segmented(std::string_view(label, len), current, items);
    lua_pushnumber(state, static_cast<double>(next_idx));
    lua_pushboolean(state, changed ? 1 : 0);
    return 2;
}

int l_ui_selectable(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    std::size_t len = 0;
    const char* label = luaL_checklstring(state, 1, &len);
    luaL_checktype(state, 2, LUA_TBOOLEAN);
    const bool selected = (lua_toboolean(state, 2) != 0);

    const bool clicked = self->active_backend->selectable(std::string_view(label, len), selected);
    lua_pushboolean(state, clicked ? 1 : 0);
    return 1;
}

int l_ui_scan_progress(lua_State* state) {
    auto* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    caliper::LoadStage scan{caliper::LoadStageId::scan, "Scanning"};
    if (lua_gettop(state) != 0) {
        const double done = luaL_checknumber(state, 1);
        const double total = luaL_checknumber(state, 2);
        if (!std::isfinite(total) || total <= 0 || total >= double(INT64_MAX) ||
            !(done >= 0 && done <= total) || done != std::floor(done) || total != std::floor(total))
            luaL_error(state, "scan counts must be whole numbers from zero through a positive total");
        if (done == total) return 0;
        scan.units = caliper::LoadUnits{static_cast<int64_t>(done), static_cast<int64_t>(total)};
    }
    self->pending_scan = std::move(scan);
    return 0;
}

int l_ui_progress_bar(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);
    const double raw_frac = luaL_checknumber(state, 1);
    float frac = 0.0f;
    if (!std::isfinite(raw_frac))
        self->record_nan_source("ui.progress_bar");
    if (!std::isnan(raw_frac)) {
        if (raw_frac <= 0.0) {
            frac = 0.0f;
        } else if (raw_frac >= 1.0) {
            frac = 1.0f;
        } else {
            frac = static_cast<float>(raw_frac);
        }
    }

    std::optional<std::string_view> label_opt;
    if (!lua_isnoneornil(state, 2)) {
        std::size_t llen = 0;
        const char* ls = luaL_checklstring(state, 2, &llen);
        label_opt = std::string_view(ls, llen);
    }

    self->active_backend->progress_bar(frac, label_opt);
    return 0;
}

int l_ui_tooltip(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* text = luaL_checklstring(state, 1, &len);
    self->active_backend->tooltip(std::string_view(text, len));
    return 0;
}

int l_ui_image(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    self->before_ui_or_plot_call(state);
    self->consume_widget(state);

    std::size_t len = 0;
    const char* id = luaL_checklstring(state, 1, &len);

    if (lua_type(state, 2) == LUA_TSTRING) {
        std::size_t slot_len = 0;
        const char* slot_raw = lua_tolstring(state, 2, &slot_len);
        const std::string_view slot(slot_raw, slot_len);
        const UiImageOptions opts = parse_ui_image_opts(state, 3, "ui.image", "greys");

        UiRawSource raw;
        if (!resolve_ui_raw_source(*self->active_input, slot, &raw)) {
            self->record_missing_source(std::string(slot));
            UiCanvasInput empty;
            push_canvas_input_table(state, empty, /*include_tex=*/true);
            return 1;
        }
        bool has_zero = raw.shape.empty() || raw.byte_len == 0;
        for (std::int64_t d : raw.shape) {
            if (d <= 0)
                has_zero = true;
        }
        if (has_zero) {
            self->record_empty_source(std::string(slot));
            UiCanvasInput empty;
            push_canvas_input_table(state, empty, /*include_tex=*/true);
            return 1;
        }

        int img_w = 0;
        int img_h = 0;
        int channels = 1;
        bool chw = false;
        self->source_image_dims(state, raw, false, &img_w, &img_h, &channels, &chw, "ui.image");

        if (raw.source_id.empty())
            raw.source_id = self->resolve_key_space(slot, slot);
        else
            raw.source_id = self->resolve_key_space(raw.source_id, raw.source_id);

        const float default_w = img_w <= 128 ? static_cast<float>(img_w) * 4.0f : static_cast<float>(img_w);
        const float default_h = img_h <= 128 ? static_cast<float>(img_h) * 4.0f : static_cast<float>(img_h);
        const float disp_w = std::max(1.0f, opts.width > 0.0f ? opts.width : default_w);
        const float disp_h = std::max(1.0f, opts.height > 0.0f ? opts.height : default_h);

        UiSourceImageRequest req;
        req.source = std::move(raw);
        req.colormap = opts.colormap;
        req.min_val = opts.min_val;
        req.max_val = opts.max_val;
        req.border = opts.border;
        req.selectable = opts.selectable;
        req.key = opts.key;
        req.key_space = opts.key_space.empty()
            ? req.source.source_id
            : self->resolve_key_space(opts.key_space, req.source.source_id);
        req.auto_highlight = opts.auto_highlight;

        UiCanvasInput inp = self->active_backend->image_source(
            std::string_view(id, len),
            req,
            disp_w,
            disp_h);
        if (inp.hover_pick.has_value() || inp.pick.has_value()) {
            self->ingest_mark_pick(UiSourceMarkPick{inp.hover_pick, inp.pick}, req.selectable);
            if (const auto it = self->working_key_spaces.find(req.key_space);
                it != self->working_key_spaces.end()) {
                if (inp.hover_pick.has_value() && it->second.hovered.has_value())
                    inp.hover_pick = it->second.hovered;
                if (inp.pick.has_value() && req.selectable && it->second.selection.has_value())
                    inp.pick = it->second.selection;
            }
        }
        push_canvas_input_table(state, inp, /*include_tex=*/true);
        return 1;
    }

    DecodedUiImage img = parse_and_rasterize_ui_image(state, self, 2, "ui.image");
    if (img.opts.space.has_value() && *img.opts.space != UiCoordSpace::Pixels)
        luaL_error(state, "ui.image only supports 'pixels' coordinate space");
    if (img.opts.key.has_value() || !img.opts.key_space.empty()) {
        img.opts.key_space = self->resolve_key_space(img.opts.key_space, "default");
    }
    const float disp_w = std::max(
        1.0f,
        img.opts.width > 0.0f ? img.opts.width : static_cast<float>(img.width) * 4.0f);
    const float disp_h = std::max(
        1.0f,
        img.opts.height > 0.0f ? img.opts.height : static_cast<float>(img.height) * 4.0f);

    UiCanvasInput inp = self->active_backend->image_ex(
        std::string_view(id, len),
        img.width,
        img.height,
        img.rgba.data(),
        disp_w,
        disp_h,
        img.opts);
    if (inp.hover_pick.has_value() || inp.pick.has_value()) {
        self->ingest_mark_pick(UiSourceMarkPick{inp.hover_pick, inp.pick}, img.opts.selectable);
        const std::string sp = img.opts.key_space.empty() ? std::string("default") : img.opts.key_space;
        if (const auto it = self->working_key_spaces.find(sp); it != self->working_key_spaces.end()) {
            if (inp.hover_pick.has_value() && it->second.hovered.has_value())
                inp.hover_pick = it->second.hovered;
            if (inp.pick.has_value() && img.opts.selectable && it->second.selection.has_value())
                inp.pick = it->second.selection;
        }
    } else {
        self->ingest_backend_mark_pick(img.opts.selectable);
    }
    push_canvas_input_table(state, inp, /*include_tex=*/true);
    return 1;
}

}  // namespace

void register_ui_module(lua_State* L) {
    static const luaL_Reg kUiFuncs[] = {
        {"row", &l_ui_row},
        {"same_line", &l_ui_same_line},
        {"column", &l_ui_column},
        {"group", &l_ui_group},
        {"field_row", &l_ui_field_row},
        {"separator", &l_ui_separator},
        {"spacing", &l_ui_spacing},
        {"dummy", &l_ui_dummy},
        {"indent", &l_ui_indent},
        {"disabled", &l_ui_disabled},
        {"set_cursor_pos", &l_ui_set_cursor_pos},
        {"cursor_pos", &l_ui_cursor_pos},
        {"set_next_width", &l_ui_set_next_width},
        {"text_width", &l_ui_text_width},
        {"frame_height", &l_ui_frame_height},
        {"text_line_height", &l_ui_text_line_height},
        {"item_hovered", &l_ui_item_hovered},
        {"item_deactivated_after_edit", &l_ui_item_deactivated_after_edit},
        {"scroll", &l_ui_scroll},
        {"area", &l_ui_area},
        {"begin_table", &l_ui_begin_table},
        {"table_setup_column", &l_ui_table_setup_column},
        {"table_headers_row", &l_ui_table_headers_row},
        {"table_source_rows", &l_ui_table_source_rows},
        {"table_next_row", &l_ui_table_next_row},
        {"table_next_column", &l_ui_table_next_column},
        {"end_table", &l_ui_end_table},
        {"tabs", &l_ui_tabs},
        {"begin_tab_bar", &l_ui_begin_tab_bar},
        {"begin_tab_item", &l_ui_begin_tab_item},
        {"end_tab_item", &l_ui_end_tab_item},
        {"end_tab_bar", &l_ui_end_tab_bar},
        {"collapsing_header", &l_ui_collapsing_header},
        {"avail_size", &l_ui_avail_size},
        {"text", &l_ui_text},
        {"text_muted", &l_ui_text_muted},
        {"text_mono", &l_ui_text_mono},
        {"button", &l_ui_button},
        {"small_button", &l_ui_small_button},
        {"checkbox", &l_ui_checkbox},
        {"toggle", &l_ui_toggle},
        {"slider", &l_ui_slider},
        {"slider_int", &l_ui_slider_int},
        {"range", &l_ui_range},
        {"input_text", &l_ui_input_text},
        {"combo", &l_ui_combo},
        {"segmented", &l_ui_segmented},
        {"selectable", &l_ui_selectable},
        {"progress_bar", &l_ui_progress_bar},
        {"scan_progress", &l_ui_scan_progress},
        {"tooltip", &l_ui_tooltip},
        {"image", &l_ui_image},
        {nullptr, nullptr},
    };
    register_table_funcs(L, "ui", kUiFuncs);
}

}  // namespace caliper_ui
