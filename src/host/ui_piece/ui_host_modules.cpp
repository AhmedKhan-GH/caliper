#include "ui_piece/ui_host_modules.h"

#include "Luau/BytecodeBuilder.h"
#include "Luau/Compiler.h"
#include "lua.h"
#include "lualib.h"

#include <mutex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace caliper_ui {
namespace {

constexpr std::string_view kStateTypedSource = R"luau(--!strict
local function is_finite(v: number): boolean
    return v == v and math.abs(v) < math.huge
end

local function clamp_bounds(v: number, min_v: number?, max_v: number?): number
    local lo: number? = if min_v ~= nil and is_finite(min_v) then min_v else nil
    local hi: number? = if max_v ~= nil and is_finite(max_v) then max_v else nil
    if lo ~= nil and hi ~= nil and lo > hi then
        lo, hi = hi, lo
    end
    local out = v
    if lo ~= nil and out < lo then
        out = lo
    end
    if hi ~= nil and out > hi then
        out = hi
    end
    return out
end

local function truncate_utf8_bytes(s: string, max_bytes: number): string
    local lim = math.max(0, math.floor(max_bytes))
    if #s <= lim then
        return s
    end
    if lim == 0 then
        return ""
    end
    local cut = lim
    while cut > 0 do
        local next_b = string.byte(s, cut + 1)
        if next_b == nil or bit32.band(next_b, 192) ~= 128 then
            break
        end
        cut -= 1
    end
    return string.sub(s, 1, cut)
end

local function read_number(id: string, fallback: number, min_v: number?, max_v: number?): number
    local fb = if is_finite(fallback) then fallback else 0.0
    local raw: any = state.get(id)
    local v = if type(raw) == "number" and is_finite(raw) then raw else fb
    return clamp_bounds(v, min_v, max_v)
end

local function read_int(id: string, fallback: number, min_v: number?, max_v: number?): number
    local fb = if is_finite(fallback) then math.round(fallback) else 0
    local raw: any = state.get(id)
    local v = if type(raw) == "number" and is_finite(raw) then math.round(raw) else fb
    local lo: number? = if min_v ~= nil and is_finite(min_v) then math.round(min_v) else nil
    local hi: number? = if max_v ~= nil and is_finite(max_v) then math.round(max_v) else nil
    return math.round(clamp_bounds(v, lo, hi))
end

local function read_bool(id: string, fallback: boolean): boolean
    local raw: any = state.get(id)
    if type(raw) == "boolean" then
        return raw
    end
    return fallback
end

local function read_str(id: string, fallback: string, max_len: number?): string
    local raw: any = state.get(id)
    local s = if type(raw) == "string" then raw else fallback
    if max_len ~= nil and is_finite(max_len) then
        return truncate_utf8_bytes(s, max_len)
    end
    return s
end

local function sanitize_numbers(src: any, limit: number?): ({ number }, boolean)
    local out: { number } = {}
    if type(src) ~= "table" then
        return out, false
    end
    local n = #src
    if n == 0 then
        return out, next(src) == nil
    end
    local cap = if limit ~= nil then math.min(n, limit) else n
    local found_valid = false
    for i = 1, cap do
        local v = src[i]
        if type(v) == "number" and is_finite(v) then
            table.insert(out, v)
            found_valid = true
        end
    end
    return out, found_valid
end

local function read_numbers(id: string, fallback: { read [number]: number }, max_len: number?): { number }
    local lim: number? = if max_len ~= nil and is_finite(max_len) then math.max(0, math.floor(max_len)) else nil
    local raw: any = state.get(id)
    if type(raw) == "table" then
        local out, valid = sanitize_numbers(raw, lim)
        if valid then
            return out
        end
    end
    local fb_out, _ = sanitize_numbers(fallback, lim)
    return fb_out
end

local M: StateTypedModule = table.freeze({
    number = read_number,
    int = read_int,
    bool = read_bool,
    str = read_str,
    numbers = read_numbers,
})

return M
)luau";

constexpr std::string_view kAxisSource = R"luau(--!strict
local DEFAULTS: AxisDefaults = table.freeze({
    max_ticks = 5,
    min_ticks = 2,
    max_ticks_cap = 16,
})

local function is_finite(v: number): boolean
    return v == v and math.abs(v) < math.huge
end

local function is_constant_span(lo: number, hi: number): boolean
    local span = hi - lo
    if not is_finite(span) then
        return false
    end
    local scale = math.max(1.0, math.max(math.abs(lo), math.abs(hi)))
    return math.abs(span) <= 1e-12 * scale
end

local function norm_in_span(v: number, lo: number, hi: number): number
    local span = hi - lo
    local u: number
    if is_finite(span) and span ~= 0 then
        local dv = v - lo
        if is_finite(dv) then
            u = dv / span
        else
            u = (0.5 * v - 0.5 * lo) / (0.5 * span)
        end
    else
        local half_lo = 0.5 * lo
        local half_hi = 0.5 * hi
        local half_span = half_hi - half_lo
        if not is_finite(half_span) or half_span == 0 then
            return 0.5
        end
        u = (0.5 * v - half_lo) / half_span
    end
    if not is_finite(u) then
        return 0.5
    end
    return math.clamp(u, 0.0, 1.0)
end

local function fit_text(text: string, max_w: number, mono: boolean, sz: number): string
    if text == "" or max_w <= 1 then
        return ""
    end
    local opts: CanvasTextOpts = { mono = mono, size = sz }
    local tw, _ = canvas.text_size(text, opts)
    if tw <= max_w + 0.5 then
        return text
    end
    local ew, _ = canvas.text_size("...", opts)
    if ew > max_w + 0.5 then
        return ""
    end
    local cuts: { number } = {}
    local n = #text
    for i = 1, n - 1 do
        local nb = string.byte(text, i + 1)
        local cb = string.byte(text, i)
        if nb ~= nil and bit32.band(nb, 192) ~= 128 and cb ~= 32 then
            table.insert(cuts, i)
        end
    end
    local lo = 0
    local hi = #cuts
    while lo < hi do
        local mid = math.floor((lo + hi + 1) / 2)
        local cand = string.sub(text, 1, cuts[mid]) .. "..."
        local cw, _ = canvas.text_size(cand, opts)
        if cw <= max_w + 0.5 then
            lo = mid
        else
            hi = mid - 1
        end
    end
    if lo == 0 then
        return "..."
    end
    return string.sub(text, 1, cuts[lo]) .. "..."
end

local function format_tick(v: number): string
    if v ~= v then
        return "NaN"
    end
    if v == math.huge then
        return "+Inf"
    end
    if v == -math.huge then
        return "-Inf"
    end
    if v == 0 or math.abs(v) < 1e-12 then
        return "0"
    end
    local av = math.abs(v)
    if av >= 1e4 or av < 1e-3 then
        local s = string.format("%.2e", v)
        s = string.gsub(s, "0+e", "e")
        s = string.gsub(s, "%.e", "e")
        s = string.gsub(s, "e%+0*", "e")
        s = string.gsub(s, "e%-0*", "e-")
        return s
    end
    local rounded = math.round(v)
    if math.abs(v - rounded) <= 1e-9 * math.max(1.0, av) then
        return string.format("%.0f", rounded)
    end
    return string.format("%.4g", v)
end

local function ticks(lo: number, hi: number, max_ticks: number?): { number }
    if not is_finite(lo) or not is_finite(hi) then
        return {}
    end
    local count = DEFAULTS.max_ticks
    if max_ticks ~= nil and is_finite(max_ticks) then
        count = math.clamp(math.floor(max_ticks), DEFAULTS.min_ticks, DEFAULTS.max_ticks_cap)
    end
    local reverse = lo > hi
    local a = if reverse then hi else lo
    local b = if reverse then lo else hi
    if is_constant_span(a, b) then
        return { a }
    end

    local span = b - a
    local raw_step = span / math.max(1, count - 1)
    if not is_finite(raw_step) or raw_step <= 0 then
        return if reverse then { b, a } else { a, b }
    end
    local exp = math.floor(math.log10(raw_step))
    local pow10 = 10 ^ exp
    local frac = raw_step / pow10
    local nice_frac = if frac <= 1.5
        then 1
        elseif frac <= 2.25 then 2
        elseif frac <= 3.5 then 2.5
        elseif frac <= 7.0 then 5
        else 10
    local step = nice_frac * pow10
    if not is_finite(step) or step <= 0 then
        return if reverse then { b, a } else { a, b }
    end

    local eps = step * 1e-9
    local lower_lim = a - eps
    if not is_finite(lower_lim) then
        lower_lim = a
    end
    local upper_lim = b + eps
    if not is_finite(upper_lim) then
        upper_lim = b
    end
    local first = math.ceil(lower_lim / step) * step
    local out: { number } = {}
    local guard = 0
    local cur = first
    while is_finite(cur) and cur <= upper_lim and guard < DEFAULTS.max_ticks_cap + 2 do
        local cleaned = if math.abs(cur) < eps then 0.0 else cur
        table.insert(out, cleaned)
        cur += step
        guard += 1
    end
    if #out < 2 then
        out = { a, b }
    end
    if reverse then
        local rev: { number } = {}
        for i = #out, 1, -1 do
            table.insert(rev, out[i])
        end
        return rev
    end
    return out
end

local function draw_badge(bx: number, by: number, max_w: number, text: string, fg: number, border_col: number): number
    local sz = theme.small_size
    local pad_x = theme.space_1
    local avail = max_w - 2 * pad_x
    local shown = fit_text(text, avail, true, sz)
    if shown == "" then
        return 0
    end
    local tw, th = canvas.text_size(shown, { mono = true, size = sz })
    local bw = math.min(max_w, math.ceil(tw + 2 * pad_x))
    local bh = math.ceil(th + 2)
    canvas.rect_filled(bx, by, bw, bh, theme.plate)
    canvas.rect(bx, by, bw, bh, border_col, theme.rule_width)
    canvas.text(bx + pad_x, by + 1, shown, fg, { mono = true, size = sz })
    return bw
end

local function draw_x(x: number, y: number, w: number, lo: number, hi: number, opts: AxisOpts?): ()
    if not is_finite(x) or not is_finite(y) or not is_finite(w) or w <= 1 then
        return
    end
    local line_col = if opts ~= nil and opts.color ~= nil then opts.color else theme.rule
    local text_col = if opts ~= nil and opts.text_color ~= nil then opts.text_color else theme.secondary
    local tick_len = if opts ~= nil and opts.tick_len ~= nil and is_finite(opts.tick_len)
        then math.max(0, opts.tick_len)
        else theme.space_1
    local show_line = if opts ~= nil and opts.show_line ~= nil then opts.show_line else true
    local top_side = opts ~= nil and opts.side == "top"
    local dir = if top_side then -1 else 1
    local sz = theme.small_size
    local _, line_h = canvas.text_size("0", { mono = true, size = sz })
    local lbl_y = if top_side then (y - tick_len - 2 - line_h) else (y + tick_len + 2)

    if show_line then
        canvas.line(x, y, x + w, y, line_col, theme.rule_width)
    end

    if opts ~= nil and opts.empty == true then
        local shown = fit_text("No range", w, false, sz)
        if shown ~= "" then
            local tw, _ = canvas.text_size(shown, { mono = false, size = sz })
            local lx = x + math.max(0, math.floor((w - tw) * 0.5))
            canvas.text(lx, lbl_y, shown, theme.secondary, { mono = false, size = sz })
        end
        return
    end

    if not is_finite(lo) or not is_finite(hi) then
        local badge_w_est = math.min(w, 44)
        local bx = x + math.max(0, math.floor((w - badge_w_est) * 0.5))
        draw_badge(bx, lbl_y, w, "NaN", theme.warning, theme.warning)
        return
    end

    local is_trunc = opts ~= nil and opts.truncated == true
    local right_limit = x + w
    if is_trunc and w >= 88 then
        local tw_b, _ = canvas.text_size("Trunc", { mono = true, size = sz })
        local need_w = math.ceil(tw_b + 2 * theme.space_1)
        if need_w < w * 0.45 then
            local drawn_w = draw_badge(x + w - need_w, lbl_y, need_w, "Trunc", theme.accent, theme.rule)
            if drawn_w > 0 then
                right_limit = x + w - drawn_w - theme.space_1
            end
        end
    end

    local usable_w = math.max(0, right_limit - x)
    if is_constant_span(lo, hi) then
        local cx = x + w * 0.5
        canvas.line(cx, y, cx, y + dir * tick_len, line_col, theme.rule_width)
        local raw_txt = "Const " .. format_tick(lo)
        local tw_raw, _ = canvas.text_size(raw_txt, { mono = true, size = sz })
        local txt = if tw_raw <= usable_w then raw_txt else fit_text(format_tick(lo), usable_w, true, sz)
        if txt ~= "" then
            local tw, _ = canvas.text_size(txt, { mono = true, size = sz })
            local lx = math.clamp(math.floor(cx - tw * 0.5), x, math.max(x, right_limit - tw))
            canvas.text(lx, lbl_y, txt, text_col, { mono = true, size = sz })
        end
    else
        local max_t = if opts ~= nil and opts.max_ticks ~= nil then opts.max_ticks else DEFAULTS.max_ticks
        local vals = ticks(lo, hi, max_t)
        local last_right = x - theme.space_2 - 1
        local min_gap = theme.space_2
        for i = 1, #vals do
            local v = vals[i]
            local u = norm_in_span(v, lo, hi)
            local px = x + u * w
            canvas.line(px, y, px, y + dir * tick_len, line_col, theme.rule_width)
            local txt = fit_text(format_tick(v), usable_w, true, sz)
            if txt ~= "" then
                local tw, _ = canvas.text_size(txt, { mono = true, size = sz })
                local lx = math.clamp(math.floor(px - tw * 0.5), x, math.max(x, right_limit - tw))
                if lx >= last_right + min_gap and lx + tw <= right_limit + 0.5 then
                    canvas.text(lx, lbl_y, txt, text_col, { mono = true, size = sz })
                    last_right = lx + tw
                end
            end
        end
    end

    if opts ~= nil and opts.label ~= nil and opts.label ~= "" then
        local title = fit_text(opts.label, w, false, sz)
        if title ~= "" then
            local tw, th = canvas.text_size(title, { mono = false, size = sz })
            local tx = x + math.max(0, math.floor((w - tw) * 0.5))
            local ty = if top_side then (lbl_y - th - 2) else (lbl_y + line_h + 2)
            canvas.text(tx, ty, title, text_col, { mono = false, size = sz })
        end
    end
end

local function draw_y(x: number, y: number, h: number, lo: number, hi: number, opts: AxisOpts?): ()
    if not is_finite(x) or not is_finite(y) or not is_finite(h) or h <= 1 then
        return
    end
    local line_col = if opts ~= nil and opts.color ~= nil then opts.color else theme.rule
    local text_col = if opts ~= nil and opts.text_color ~= nil then opts.text_color else theme.secondary
    local tick_len = if opts ~= nil and opts.tick_len ~= nil and is_finite(opts.tick_len)
        then math.max(0, opts.tick_len)
        else theme.space_1
    local show_line = if opts ~= nil and opts.show_line ~= nil then opts.show_line else true
    local right_side = opts ~= nil and opts.side == "right"
    local dir = if right_side then 1 else -1
    local sz = theme.small_size

    local default_max_w = if right_side then 64 else math.max(0, x - tick_len - theme.space_2)
    local max_lbl_w = if opts ~= nil and opts.max_label_width ~= nil and is_finite(opts.max_label_width)
        then math.max(0, opts.max_label_width)
        else default_max_w

    if show_line then
        canvas.line(x, y, x, y + h, line_col, theme.rule_width)
    end

    local function draw_side_text(py: number, text: string, mono: boolean, col: number): ()
        local shown = fit_text(text, max_lbl_w, mono, sz)
        if shown == "" then
            return
        end
        local tw, th = canvas.text_size(shown, { mono = mono, size = sz })
        local ty = math.clamp(math.floor(py - th * 0.5), y, math.max(y, y + h - th))
        local tx = if right_side
            then (x + tick_len + theme.space_1)
            else math.max(0, x - tick_len - theme.space_1 - tw)
        canvas.text(tx, ty, shown, col, { mono = mono, size = sz })
    end

    if opts ~= nil and opts.empty == true then
        draw_side_text(y + h * 0.5, "No range", false, theme.secondary)
        return
    end

    if not is_finite(lo) or not is_finite(hi) then
        draw_side_text(y + h * 0.5, "NaN", true, theme.warning)
        return
    end

    if is_constant_span(lo, hi) then
        local cy = y + h * 0.5
        canvas.line(x, cy, x + dir * tick_len, cy, line_col, theme.rule_width)
        draw_side_text(cy, format_tick(lo), true, text_col)
        return
    end

    local max_t = if opts ~= nil and opts.max_ticks ~= nil then opts.max_ticks else DEFAULTS.max_ticks
    local vals = ticks(lo, hi, max_t)
    local _, line_h = canvas.text_size("0", { mono = true, size = sz })
    local min_vgap = line_h + 2
    local placed_ys: { number } = {}

    for i = 1, #vals do
        local v = vals[i]
        local u = norm_in_span(v, lo, hi)
        local py = y + (1.0 - u) * h
        canvas.line(x, py, x + dir * tick_len, py, line_col, theme.rule_width)
        local shown = fit_text(format_tick(v), max_lbl_w, true, sz)
        if shown ~= "" then
            local tw, th = canvas.text_size(shown, { mono = true, size = sz })
            local ty = math.clamp(math.floor(py - th * 0.5), y, math.max(y, y + h - th))
            local collides = false
            for j = 1, #placed_ys do
                if math.abs(ty - placed_ys[j]) < min_vgap then
                    collides = true
                    break
                end
            end
            if not collides then
                local tx = if right_side
                    then (x + tick_len + theme.space_1)
                    else math.max(0, x - tick_len - theme.space_1 - tw)
                canvas.text(tx, ty, shown, text_col, { mono = true, size = sz })
                table.insert(placed_ys, ty)
            end
        end
    end
end

local M: AxisModule = table.freeze({
    DEFAULTS = DEFAULTS,
    ticks = ticks,
    format_tick = format_tick,
    draw_x = draw_x,
    draw_y = draw_y,
})

return M
)luau";

constexpr std::string_view kColorbarSource = R"luau(--!strict
local DEFAULTS: ColorbarDefaults = table.freeze({
    steps = 32,
    max_ticks = 4,
    default_colormap = "viridis",
})

local VALID_COLORMAPS: { read [string]: boolean } = table.freeze({
    viridis = true,
    magma = true,
    rdbu = true,
    greys = true,
    cividis = true,
    inferno = true,
    plasma = true,
    turbo = true,
    twilight = true,
    coolwarm = true,
    batlow = true,
    vik = true,
    roma = true,
    oslo = true,
    lajolla = true,
    berlin = true,
} :: { [string]: boolean })

local function is_finite(v: number): boolean
    return v == v and math.abs(v) < math.huge
end

local function is_constant_span(lo: number, hi: number): boolean
    local span = hi - lo
    if not is_finite(span) then
        return false
    end
    local scale = math.max(1.0, math.max(math.abs(lo), math.abs(hi)))
    return math.abs(span) <= 1e-12 * scale
end

local function norm_in_span(v: number, lo: number, hi: number): number
    local span = hi - lo
    local u: number
    if is_finite(span) and span ~= 0 then
        local dv = v - lo
        if is_finite(dv) then
            u = dv / span
        else
            u = (0.5 * v - 0.5 * lo) / (0.5 * span)
        end
    else
        local half_lo = 0.5 * lo
        local half_hi = 0.5 * hi
        local half_span = half_hi - half_lo
        if not is_finite(half_span) or half_span == 0 then
            return 0.5
        end
        u = (0.5 * v - half_lo) / half_span
    end
    if not is_finite(u) then
        return 0.5
    end
    return math.clamp(u, 0.0, 1.0)
end

local function resolve_cmap(name: string?): string
    if name ~= nil and VALID_COLORMAPS[name] == true then
        return name
    end
    return DEFAULTS.default_colormap
end

local function fit_text(text: string, max_w: number, mono: boolean, sz: number): string
    if text == "" or max_w <= 1 then
        return ""
    end
    local opts: CanvasTextOpts = { mono = mono, size = sz }
    local tw, _ = canvas.text_size(text, opts)
    if tw <= max_w + 0.5 then
        return text
    end
    local ew, _ = canvas.text_size("...", opts)
    if ew > max_w + 0.5 then
        return ""
    end
    local cuts: { number } = {}
    local n = #text
    for i = 1, n - 1 do
        local nb = string.byte(text, i + 1)
        local cb = string.byte(text, i)
        if nb ~= nil and bit32.band(nb, 192) ~= 128 and cb ~= 32 then
            table.insert(cuts, i)
        end
    end
    local lo = 0
    local hi = #cuts
    while lo < hi do
        local mid = math.floor((lo + hi + 1) / 2)
        local cand = string.sub(text, 1, cuts[mid]) .. "..."
        local cw, _ = canvas.text_size(cand, opts)
        if cw <= max_w + 0.5 then
            lo = mid
        else
            hi = mid - 1
        end
    end
    if lo == 0 then
        return "..."
    end
    return string.sub(text, 1, cuts[lo]) .. "..."
end

local function draw_hatch(x: number, y: number, w: number, h: number, col: number): ()
    if w <= 2 or h <= 2 then
        return
    end
    local step = 8
    local d = -h
    while d < w + h do
        local x0 = x + d
        local y0 = y
        local x1 = x + d + h
        local y1 = y + h
        if x0 < x then
            y0 += (x - x0)
            x0 = x
        end
        if x1 > x + w then
            y1 -= (x1 - (x + w))
            x1 = x + w
        end
        if x1 > x0 and y1 > y0 then
            canvas.line(x0, y0, x1, y1, col, theme.rule_width)
        end
        d += step
    end
end

local function draw_pill(px: number, py: number, max_w: number, text: string, fg: number, border_col: number): number
    local sz = theme.small_size
    local pad_x = theme.space_1
    local shown = fit_text(text, max_w - 2 * pad_x, true, sz)
    if shown == "" then
        return 0
    end
    local tw, th = canvas.text_size(shown, { mono = true, size = sz })
    local bw = math.min(max_w, math.ceil(tw + 2 * pad_x))
    local bh = math.ceil(th + 2)
    canvas.rect_filled(px, py, bw, bh, theme.plate)
    canvas.rect(px, py, bw, bh, border_col, theme.rule_width)
    canvas.text(px + pad_x, py + 1, shown, fg, { mono = true, size = sz })
    return bw
end

local function draw(
    x: number,
    y: number,
    w: number,
    h: number,
    cmap: string,
    lo: number,
    hi: number,
    opts: ColorbarOpts?
): ()
    if not is_finite(x) or not is_finite(y) or not is_finite(w) or not is_finite(h) or w <= 2 or h <= 2 then
        return
    end

    local sz = theme.small_size
    local _, line_h = canvas.text_size("0", { mono = true, size = sz })
    local badge_h = math.ceil(line_h + 2)
    local horiz = if opts ~= nil and opts.orientation == "horizontal"
        then true
        elseif opts ~= nil and opts.orientation == "vertical" then false
        else (w > h * 1.4)
    local show_labels = if opts ~= nil and opts.show_labels ~= nil then opts.show_labels else true
    local steps = if opts ~= nil and opts.steps ~= nil and is_finite(opts.steps)
        then math.clamp(math.floor(opts.steps), 4, 64)
        else DEFAULTS.steps
    local max_ticks = if opts ~= nil and opts.max_ticks ~= nil and is_finite(opts.max_ticks)
        then math.clamp(math.floor(opts.max_ticks), 2, 8)
        else DEFAULTS.max_ticks

    local is_empty = opts ~= nil and opts.empty == true
    local is_nan = (not is_empty) and ((not is_finite(lo)) or (not is_finite(hi)))
    local has_nan_badge = is_nan or (opts ~= nil and opts.has_nan == true)
    local is_const = (not is_empty) and (not is_nan) and is_constant_span(lo, hi)
    local is_trunc = opts ~= nil and opts.truncated == true
    local safe_cmap = resolve_cmap(cmap)

    local ix = x
    local iy = y
    local iw = w
    local ih = h

    -- Optional top header for title (and right-aligned badges when horizontal)
    local has_title = opts ~= nil and opts.label ~= nil and opts.label ~= ""
    local badges_in_header = horiz and (has_nan_badge or is_trunc)
    if (has_title or badges_in_header) and ih >= badge_h + 12 then
        local right_cursor = ix + iw
        if badges_in_header then
            if is_trunc then
                local tw_t, _ = canvas.text_size("Truncated", { mono = true, size = sz })
                local pill_w = math.min(math.floor(iw * 0.48), math.ceil(tw_t + 2 * theme.space_1))
                local drawn = draw_pill(right_cursor - pill_w, iy, pill_w, "Truncated", theme.accent, theme.rule)
                if drawn > 0 then
                    right_cursor -= (drawn + theme.space_1)
                end
            end
            if has_nan_badge then
                local tw_n, _ = canvas.text_size("NaN", { mono = true, size = sz })
                local pill_w = math.min(math.max(0, right_cursor - ix), math.ceil(tw_n + 2 * theme.space_1))
                local drawn = draw_pill(right_cursor - pill_w, iy, pill_w, "NaN", theme.warning, theme.warning)
                if drawn > 0 then
                    right_cursor -= (drawn + theme.space_1)
                end
            end
        end
        if has_title and opts ~= nil and opts.label ~= nil then
            local title_w = math.max(0, right_cursor - ix)
            local shown = fit_text(opts.label, title_w, false, sz)
            if shown ~= "" then
                canvas.text(ix, iy + 1, shown, theme.secondary, { mono = false, size = sz })
            end
        end
        iy += badge_h + theme.space_1
        ih = math.max(1, ih - badge_h - theme.space_1)
    end

    -- For vertical orientation, reserve bottom badge strip if needed so badges never collide with ticks
    if (not horiz) and (has_nan_badge or is_trunc) and ih >= badge_h + 14 then
        local footer_y = iy + ih - badge_h
        local bx = ix
        local rem = iw
        if has_nan_badge and rem >= 24 then
            local drawn = draw_pill(bx, footer_y, rem, "NaN", theme.warning, theme.warning)
            if drawn > 0 then
                bx += drawn + theme.space_1
                rem = math.max(0, rem - drawn - theme.space_1)
            end
        end
        if is_trunc and rem >= 24 then
            local lbl = if rem >= 66 then "Truncated" else "Trunc"
            draw_pill(bx, footer_y, rem, lbl, theme.accent, theme.rule)
        end
        ih = math.max(1, ih - badge_h - theme.space_1)
    end

    -- Empty state
    if is_empty then
        local bar_h: number
        local bar_w: number
        if horiz then
            local hi_h = math.min(20, ih)
            local lo_h = math.min(8, hi_h)
            bar_h = math.clamp(math.floor(ih * 0.55), lo_h, hi_h)
            bar_w = iw
        else
            local hi_w = math.min(18, iw)
            local lo_w = math.min(10, hi_w)
            bar_w = math.clamp(math.floor(iw * 0.28), lo_w, hi_w)
            bar_h = ih
        end
        canvas.rect_filled(ix, iy, bar_w, bar_h, theme.deep)
        draw_hatch(ix, iy, bar_w, bar_h, theme.rule_faint)
        canvas.rect(ix, iy, bar_w, bar_h, theme.rule, theme.rule_width)
        if show_labels then
            if horiz then
                local lbl_y = if ih >= bar_h + line_h + 3 then (iy + bar_h + 3) else (iy + math.floor((bar_h - line_h) * 0.5))
                local shown = fit_text("No data", iw - 4, false, sz)
                if shown ~= "" then
                    local tw, _ = canvas.text_size(shown, { mono = false, size = sz })
                    canvas.text(ix + math.max(2, math.floor((iw - tw) * 0.5)), lbl_y, shown, theme.secondary, { mono = false, size = sz })
                end
            else
                local tx = ix + bar_w + theme.space_1
                local max_lw = math.max(0, ix + iw - tx)
                local shown = fit_text("No data", max_lw, false, sz)
                if shown ~= "" then
                    local ty = iy + math.max(0, math.floor((ih - line_h) * 0.5))
                    canvas.text(tx, ty, shown, theme.secondary, { mono = false, size = sz })
                end
            end
        end
        return
    end

    -- Determine strip geometry inside (ix, iy, iw, ih)
    local bar_x = ix
    local bar_y = iy
    local bar_w = iw
    local bar_h = ih
    if horiz then
        if show_labels and ih >= line_h + 12 then
            bar_h = math.clamp(math.floor(ih - line_h - theme.space_1 - 2), 8, math.min(20, math.max(8, ih - line_h - 4)))
        else
            bar_h = math.min(ih, 20)
        end
    else
        if show_labels and iw >= 36 then
            bar_w = math.clamp(math.floor(iw * 0.28), 10, 18)
        else
            bar_w = math.min(iw, 18)
        end
    end

    -- Fill strip according to data state
    if is_nan then
        canvas.rect_filled(bar_x, bar_y, bar_w, bar_h, theme.plate)
        draw_hatch(bar_x, bar_y, bar_w, bar_h, theme.rule)
        canvas.rect(bar_x, bar_y, bar_w, bar_h, theme.warning, theme.rule_width)
    elseif is_const then
        canvas.rect_filled(bar_x, bar_y, bar_w, bar_h, theme.colormap(safe_cmap, 0.5))
        canvas.rect(bar_x, bar_y, bar_w, bar_h, theme.rule, theme.rule_width)
    else
        if horiz then
            for i = 0, steps - 1 do
                local x0 = math.floor(bar_x + (i * bar_w) / steps)
                local x1 = math.floor(bar_x + ((i + 1) * bar_w) / steps)
                if x1 > x0 then
                    local t = if steps > 1 then (i / (steps - 1)) else 0.5
                    canvas.rect_filled(x0, bar_y, x1 - x0, bar_h, theme.colormap(safe_cmap, t))
                end
            end
        else
            for i = 0, steps - 1 do
                local y0 = math.floor(bar_y + (i * bar_h) / steps)
                local y1 = math.floor(bar_y + ((i + 1) * bar_h) / steps)
                if y1 > y0 then
                    local t = if steps > 1 then (1.0 - i / (steps - 1)) else 0.5
                    canvas.rect_filled(bar_x, y0, bar_w, y1 - y0, theme.colormap(safe_cmap, t))
                end
            end
        end
        canvas.rect(bar_x, bar_y, bar_w, bar_h, theme.rule, theme.rule_width)
    end

    if not show_labels then
        return
    end

    -- Draw ticks / labels using axis.ticks and axis.format_tick strictly inside remaining box
    if horiz then
        local tick_y = bar_y + bar_h
        local lbl_y = tick_y + 3
        if lbl_y + line_h > iy + ih + 1 then
            return
        end
        if is_nan then
            local shown = fit_text("Non-finite", iw, false, sz)
            if shown ~= "" then
                local tw, _ = canvas.text_size(shown, { mono = false, size = sz })
                canvas.text(ix + math.max(0, math.floor((iw - tw) * 0.5)), lbl_y, shown, theme.warning, { mono = false, size = sz })
            end
        elseif is_const then
            local cx = bar_x + bar_w * 0.5
            canvas.line(cx, tick_y, cx, tick_y + 2, theme.rule, theme.rule_width)
            local txt = fit_text(axis.format_tick(lo), iw, true, sz)
            if txt ~= "" then
                local tw, _ = canvas.text_size(txt, { mono = true, size = sz })
                local lx = math.clamp(math.floor(cx - tw * 0.5), ix, math.max(ix, ix + iw - tw))
                canvas.text(lx, lbl_y, txt, theme.secondary, { mono = true, size = sz })
            end
        else
            local tvals = axis.ticks(lo, hi, max_ticks)
            local last_right = ix - theme.space_2 - 1
            for i = 1, #tvals do
                local v = tvals[i]
                local u = norm_in_span(v, lo, hi)
                local px = bar_x + u * bar_w
                canvas.line(px, tick_y, px, tick_y + 2, theme.rule, theme.rule_width)
                local txt = fit_text(axis.format_tick(v), iw, true, sz)
                if txt ~= "" then
                    local tw, _ = canvas.text_size(txt, { mono = true, size = sz })
                    local lx = math.clamp(math.floor(px - tw * 0.5), ix, math.max(ix, ix + iw - tw))
                    if lx >= last_right + theme.space_2 and lx + tw <= ix + iw + 0.5 then
                        canvas.text(lx, lbl_y, txt, theme.secondary, { mono = true, size = sz })
                        last_right = lx + tw
                    end
                end
            end
        end
    else
        local tick_x = bar_x + bar_w
        local lbl_x = tick_x + theme.space_1 + 2
        local max_lw = math.max(0, ix + iw - lbl_x)
        if max_lw <= 4 then
            return
        end
        if is_nan then
            local shown = fit_text("NaN", max_lw, true, sz)
            if shown ~= "" then
                local ty = bar_y + math.max(0, math.floor((bar_h - line_h) * 0.5))
                canvas.text(lbl_x, ty, shown, theme.warning, { mono = true, size = sz })
            end
        elseif is_const then
            local cy = bar_y + bar_h * 0.5
            canvas.line(tick_x, cy, tick_x + theme.space_1, cy, theme.rule, theme.rule_width)
            local shown = fit_text(axis.format_tick(lo), max_lw, true, sz)
            if shown ~= "" then
                local ty = math.clamp(math.floor(cy - line_h * 0.5), bar_y, math.max(bar_y, bar_y + bar_h - line_h))
                canvas.text(lbl_x, ty, shown, theme.secondary, { mono = true, size = sz })
            end
        else
            local tvals = axis.ticks(lo, hi, max_ticks)
            local min_vgap = line_h + 2
            local placed_ys: { number } = {}
            for i = 1, #tvals do
                local v = tvals[i]
                local u = norm_in_span(v, lo, hi)
                local py = bar_y + (1.0 - u) * bar_h
                canvas.line(tick_x, py, tick_x + theme.space_1, py, theme.rule, theme.rule_width)
                local shown = fit_text(axis.format_tick(v), max_lw, true, sz)
                if shown ~= "" then
                    local ty = math.clamp(math.floor(py - line_h * 0.5), bar_y, math.max(bar_y, bar_y + bar_h - line_h))
                    local collides = false
                    for j = 1, #placed_ys do
                        if math.abs(ty - placed_ys[j]) < min_vgap then
                            collides = true
                            break
                        end
                    end
                    if not collides then
                        canvas.text(lbl_x, ty, shown, theme.secondary, { mono = true, size = sz })
                        table.insert(placed_ys, ty)
                    end
                end
            end
        end
    end
end

local M: ColorbarModule = table.freeze({
    DEFAULTS = DEFAULTS,
    draw = draw,
})

return M
)luau";

constexpr std::string_view kLegendSource = R"luau(--!strict
local DEFAULTS: LegendDefaults = table.freeze({
    max_items = 10,
    swatch_size = 8,
    empty_text = "No series",
})

local function is_finite(v: number): boolean
    return v == v and math.abs(v) < math.huge
end

local function fit_text(text: string, max_w: number, mono: boolean, sz: number): string
    if text == "" or max_w <= 1 then
        return ""
    end
    local opts: CanvasTextOpts = { mono = mono, size = sz }
    local tw, _ = canvas.text_size(text, opts)
    if tw <= max_w + 0.5 then
        return text
    end
    local ew, _ = canvas.text_size("...", opts)
    if ew > max_w + 0.5 then
        return ""
    end
    local cuts: { number } = {}
    local n = #text
    for i = 1, n - 1 do
        local nb = string.byte(text, i + 1)
        local cb = string.byte(text, i)
        if nb ~= nil and bit32.band(nb, 192) ~= 128 and cb ~= 32 then
            table.insert(cuts, i)
        end
    end
    local lo = 0
    local hi = #cuts
    while lo < hi do
        local mid = math.floor((lo + hi + 1) / 2)
        local cand = string.sub(text, 1, cuts[mid]) .. "..."
        local cw, _ = canvas.text_size(cand, opts)
        if cw <= max_w + 0.5 then
            lo = mid
        else
            hi = mid - 1
        end
    end
    if lo == 0 then
        return "..."
    end
    return string.sub(text, 1, cuts[lo]) .. "..."
end

local function draw(
    x: number,
    y: number,
    w: number,
    items: { read [number]: LegendItem }?,
    opts: LegendOpts?
): string?
    if not is_finite(x) or not is_finite(y) or not is_finite(w) or w <= 4 then
        return nil
    end

    local sz = theme.small_size
    local _, line_h = canvas.text_size("Ag", { mono = false, size = sz })
    local row_h = math.max(math.ceil(line_h + 6), 18)
    local empty_text = if opts ~= nil and opts.empty_text ~= nil and opts.empty_text ~= ""
        then opts.empty_text
        else DEFAULTS.empty_text

    if items == nil or #items == 0 then
        local shown = fit_text(empty_text, w - 2 * theme.space_2, false, sz)
        local tw, _ = canvas.text_size(shown, { mono = false, size = sz })
        local pill_w = math.min(w, math.max(48, math.ceil(tw + 2 * theme.space_2)))
        canvas.rect_filled(x, y, pill_w, row_h, theme.deep)
        canvas.rect(x, y, pill_w, row_h, theme.rule_faint, theme.rule_width)
        if shown ~= "" then
            canvas.text(
                x + theme.space_2,
                y + math.floor((row_h - line_h) * 0.5),
                shown,
                theme.secondary,
                { mono = false, size = sz }
            )
        end
        return nil
    end

    local total = #items
    local vertical = opts ~= nil and opts.orientation == "vertical"
    local max_items = if opts ~= nil and opts.max_items ~= nil and is_finite(opts.max_items)
        then math.clamp(math.floor(opts.max_items), 1, 64)
        else DEFAULTS.max_items
    local sw = if opts ~= nil and opts.swatch_size ~= nil and is_finite(opts.swatch_size)
        then math.clamp(math.floor(opts.swatch_size), 5, 14)
        else DEFAULTS.swatch_size
    local active_key = if opts ~= nil then opts.active_key else nil
    local on_click_only = opts ~= nil and opts.on_click_only == true
    local max_h: number? = if opts ~= nil and opts.max_height ~= nil and is_finite(opts.max_height)
        then math.max(row_h, opts.max_height)
        else nil

    local lp = canvas.local_pointer()
    local pad_x = theme.space_1 + 2
    local gap = theme.space_1
    local result_key: string? = nil

    if vertical then
        local max_rows = max_items
        if max_h ~= nil then
            local fit_rows = math.max(1, math.floor((max_h + 2) / (row_h + 2)))
            max_rows = math.min(max_rows, fit_rows)
        end
        local overflow = total > max_rows
        local shown_count = if overflow then math.max(0, max_rows - 1) else total
        if overflow and shown_count == 0 and total > 0 then
            shown_count = 0
        end

        local cy = y
        for i = 1, shown_count do
            local item = items[i]
            local raw_label = if type(item.label) == "string" and item.label ~= "" then item.label else "(unnamed)"
            local item_key = if item.key ~= nil and item.key ~= "" then item.key else raw_label
            local base_col = if item.color ~= nil and is_finite(item.color) then item.color else theme.series_color(i)
            local sw_col = if item.muted == true then theme.with_alpha(base_col, 110) else base_col

            local hovered = lp.hovered and lp.x >= x and lp.x < x + w and lp.y >= cy and lp.y < cy + row_h
            local is_active = item.active == true or (active_key ~= nil and active_key == item_key)
            if hovered then
                canvas.rect_filled(x, cy, w, row_h, theme.plate_hover)
                canvas.rect(x, cy, w, row_h, theme.rule, theme.rule_width)
                if (not on_click_only) or lp.clicked then
                    result_key = item_key
                end
            elseif is_active then
                canvas.rect_filled(x, cy, w, row_h, theme.plate)
                canvas.rect(x, cy, w, row_h, theme.rule_faint, theme.rule_width)
            end

            local sw_y = cy + math.floor((row_h - sw) * 0.5)
            canvas.rect_filled(x + pad_x, sw_y, sw, sw, sw_col)

            local val_str = if item.value ~= nil then item.value else ""
            local val_w = 0
            local shown_val = ""
            if val_str ~= "" then
                local max_vw = math.floor(w * 0.36)
                shown_val = fit_text(val_str, max_vw, true, sz)
                if shown_val ~= "" then
                    local vw, _ = canvas.text_size(shown_val, { mono = true, size = sz })
                    val_w = math.ceil(vw) + theme.space_2
                end
            end

            local lbl_x = x + pad_x + sw + theme.space_1 + 2
            local lbl_max_w = math.max(0, x + w - pad_x - val_w - lbl_x)
            local shown_lbl = fit_text(raw_label, lbl_max_w, false, sz)
            local txt_y = cy + math.floor((row_h - line_h) * 0.5)
            local lbl_col = if hovered or is_active then theme.text elseif item.muted == true then theme.faint else theme.secondary
            if shown_lbl ~= "" then
                canvas.text(lbl_x, txt_y, shown_lbl, lbl_col, { mono = false, size = sz })
            end
            if shown_val ~= "" then
                local vw, _ = canvas.text_size(shown_val, { mono = true, size = sz })
                canvas.text(x + w - pad_x - vw, txt_y, shown_val, theme.text, { mono = true, size = sz })
            end
            cy += row_h + 2
        end

        local hidden = total - shown_count
        if hidden > 0 then
            local more_txt = fit_text(string.format("+%d more", hidden), w - 2 * pad_x, true, sz)
            if more_txt ~= "" then
                local tw, _ = canvas.text_size(more_txt, { mono = true, size = sz })
                local pill_w = math.min(w, math.ceil(tw + 2 * pad_x))
                canvas.rect_filled(x, cy, pill_w, row_h, theme.plate)
                canvas.rect(x, cy, pill_w, row_h, theme.rule_faint, theme.rule_width)
                canvas.text(x + pad_x, cy + math.floor((row_h - line_h) * 0.5), more_txt, theme.secondary, { mono = true, size = sz })
            end
        end
        return result_key
    end

    -- Horizontal flowing chips with strict right-edge and max_height bounds + "+N more" badge
    local limit_count = math.min(total, max_items)
    local cx = x
    local cy = y
    local drawn_count = 0
    local max_chip_w = math.min(w, math.max(76, math.floor(w * 0.45)))

    local function more_badge_width(rem: number): number
        local txt = string.format("+%d more", rem)
        local tw, _ = canvas.text_size(txt, { mono = true, size = sz })
        return math.min(w, math.ceil(tw + 2 * pad_x))
    end

    for i = 1, limit_count do
        local item = items[i]
        local raw_label = if type(item.label) == "string" and item.label ~= "" then item.label else "(unnamed)"
        local item_key = if item.key ~= nil and item.key ~= "" then item.key else raw_label
        local text_disp = if item.value ~= nil and item.value ~= "" then (raw_label .. " " .. item.value) else raw_label
        local inner_budget = math.max(12, max_chip_w - 2 * pad_x - sw - theme.space_1 - 2)
        local shown_lbl = fit_text(text_disp, inner_budget, false, sz)
        local tw, _ = canvas.text_size(shown_lbl, { mono = false, size = sz })
        local chip_w = math.min(w, math.ceil(2 * pad_x + sw + theme.space_1 + 2 + tw))

        local remaining_after = total - i
        local need_more_here = remaining_after > 0 and i == limit_count
        local reserve_w = if need_more_here then (more_badge_width(remaining_after) + gap) else 0

        if cx > x and cx + chip_w + reserve_w > x + w then
            local next_y = cy + row_h + 4
            if max_h ~= nil and next_y + row_h > y + max_h then
                break
            end
            cx = x
            cy = next_y
        end

        -- Check if placing this chip leaves room for "+N more" on the last permitted line
        if max_h ~= nil and remaining_after > 0 then
            local on_last_row = (cy + row_h + 4 + row_h > y + max_h)
            if on_last_row then
                local need_w = more_badge_width(remaining_after) + gap
                if cx + chip_w + need_w > x + w then
                    break
                end
            end
        end

        local base_col = if item.color ~= nil and is_finite(item.color) then item.color else theme.series_color(i)
        local sw_col = if item.muted == true then theme.with_alpha(base_col, 110) else base_col
        local hovered = lp.hovered and lp.x >= cx and lp.x < cx + chip_w and lp.y >= cy and lp.y < cy + row_h
        local is_active = item.active == true or (active_key ~= nil and active_key == item_key)

        if hovered then
            canvas.rect_filled(cx, cy, chip_w, row_h, theme.plate_hover)
            canvas.rect(cx, cy, chip_w, row_h, theme.rule, theme.rule_width)
            if (not on_click_only) or lp.clicked then
                result_key = item_key
            end
        elseif is_active then
            canvas.rect_filled(cx, cy, chip_w, row_h, theme.plate)
            canvas.rect(cx, cy, chip_w, row_h, theme.rule_faint, theme.rule_width)
        else
            canvas.rect_filled(cx, cy, chip_w, row_h, theme.deep)
            canvas.rect(cx, cy, chip_w, row_h, theme.rule_faint, theme.rule_width)
        end

        canvas.rect_filled(cx + pad_x, cy + math.floor((row_h - sw) * 0.5), sw, sw, sw_col)
        if shown_lbl ~= "" then
            local lbl_col = if hovered or is_active then theme.text elseif item.muted == true then theme.faint else theme.secondary
            canvas.text(
                cx + pad_x + sw + theme.space_1 + 2,
                cy + math.floor((row_h - line_h) * 0.5),
                shown_lbl,
                lbl_col,
                { mono = false, size = sz }
            )
        end

        cx += chip_w + gap
        drawn_count += 1
    end

    local hidden = total - drawn_count
    if hidden > 0 then
        local more_raw = string.format("+%d more", hidden)
        local bw = more_badge_width(hidden)
        if cx > x and cx + bw > x + w then
            local next_y = cy + row_h + 4
            if max_h == nil or next_y + row_h <= y + max_h then
                cx = x
                cy = next_y
            else
                bw = math.max(0, x + w - cx)
            end
        end
        local shown = fit_text(more_raw, bw - 2 * pad_x, true, sz)
        if shown ~= "" and bw >= 20 then
            canvas.rect_filled(cx, cy, bw, row_h, theme.plate)
            canvas.rect(cx, cy, bw, row_h, theme.rule_faint, theme.rule_width)
            canvas.text(cx + pad_x, cy + math.floor((row_h - line_h) * 0.5), shown, theme.secondary, { mono = true, size = sz })
        end
    end

    return result_key
end

local M: LegendModule = table.freeze({
    DEFAULTS = DEFAULTS,
    draw = draw,
})

return M
)luau";

constexpr std::string_view kClassBarsSource = R"luau(--!strict
local DEFAULTS: ClassBarsDefaults = table.freeze({
    max_bars = 10,
    empty_text = "Waiting for scores",
})

local function is_finite(v: number): boolean
    return v == v and math.abs(v) < math.huge
end

local function fit_text(text: string, max_w: number, mono: boolean, sz: number): string
    if text == "" or max_w <= 1 then
        return ""
    end
    local opts: CanvasTextOpts = { mono = mono, size = sz }
    local tw, _ = canvas.text_size(text, opts)
    if tw <= max_w + 0.5 then
        return text
    end
    local ew, _ = canvas.text_size("...", opts)
    if ew > max_w + 0.5 then
        return ""
    end
    local cuts: { number } = {}
    local n = #text
    for i = 1, n - 1 do
        local nb = string.byte(text, i + 1)
        local cb = string.byte(text, i)
        if nb ~= nil and bit32.band(nb, 192) ~= 128 and cb ~= 32 then
            table.insert(cuts, i)
        end
    end
    local lo = 0
    local hi = #cuts
    while lo < hi do
        local mid = math.floor((lo + hi + 1) / 2)
        local cand = string.sub(text, 1, cuts[mid]) .. "..."
        local cw, _ = canvas.text_size(cand, opts)
        if cw <= max_w + 0.5 then
            lo = mid
        else
            hi = mid - 1
        end
    end
    if lo == 0 then
        return "..."
    end
    return string.sub(text, 1, cuts[lo]) .. "..."
end

local function extract_values(src: any): ({ number }?, boolean)
    if type(src) ~= "table" then
        return nil, false
    end
    if src.values ~= nil and type(src.values) == "table" then
        return src.values :: { number }, src.truncated == true
    end
    return src :: { number }, false
end

local function draw_badge_right(right_x: number, py: number, max_w: number, text: string, fg: number, border_col: number): number
    local sz = theme.small_size
    local pad_x = theme.space_1
    local shown = fit_text(text, max_w - 2 * pad_x, true, sz)
    if shown == "" then
        return 0
    end
    local tw, th = canvas.text_size(shown, { mono = true, size = sz })
    local bw = math.min(max_w, math.ceil(tw + 2 * pad_x))
    local bh = math.ceil(th + 2)
    local bx = right_x - bw
    canvas.rect_filled(bx, py, bw, bh, theme.plate)
    canvas.rect(bx, py, bw, bh, border_col, theme.rule_width)
    canvas.text(bx + pad_x, py + 1, shown, fg, { mono = true, size = sz })
    return bw
end

local function draw(
    x: number,
    y: number,
    w: number,
    h: number,
    probs_or_logits: (TensorData | { read [number]: number })?,
    opts: ClassBarsOpts?
): number?
    if not is_finite(x) or not is_finite(y) or not is_finite(w) or not is_finite(h) or w <= 4 or h <= 4 then
        return nil
    end

    local pad = theme.space_2
    local sz = theme.small_size
    local _, line_h = canvas.text_size("0", { mono = true, size = sz })
    local badge_h = math.ceil(line_h + 2)

    canvas.rect_filled(x, y, w, h, theme.deep)
    canvas.rect(x, y, w, h, theme.rule_faint, theme.rule_width)

    local vals, src_trunc = extract_values(probs_or_logits)
    local empty_text = if opts ~= nil and opts.empty_text ~= nil and opts.empty_text ~= ""
        then opts.empty_text
        else DEFAULTS.empty_text
    local retained = opts ~= nil and opts.retained == true
    local index_base = if opts ~= nil and opts.index_base == 0 then 0 else 1

    local ix = x + pad
    local iy = y + pad
    local iw = math.max(1, w - 2 * pad)
    local ih = math.max(1, h - 2 * pad)

    if vals == nil or #vals == 0 then
        if opts ~= nil and opts.title ~= nil and opts.title ~= "" and ih >= badge_h + line_h + 6 then
            local shown_t = fit_text(opts.title, iw, false, sz)
            if shown_t ~= "" then
                canvas.text(ix, iy, shown_t, theme.secondary, { mono = false, size = sz })
            end
            iy += badge_h + 2
            ih = math.max(1, ih - badge_h - 2)
        end
        local shown = fit_text(empty_text, iw, false, sz)
        if shown ~= "" then
            local tw, th = canvas.text_size(shown, { mono = false, size = sz })
            canvas.text(
                ix + math.max(0, math.floor((iw - tw) * 0.5)),
                iy + math.max(0, math.floor((ih - th) * 0.5)),
                shown,
                theme.secondary,
                { mono = false, size = sz }
            )
        end
        return nil
    end

    local total_n = #vals
    local scan_n = math.min(total_n, 4096)
    local is_trunc = src_trunc or (opts ~= nil and opts.truncated == true) or (total_n > scan_n)

    local finite_count = 0
    local nan_count = 0
    local min_v = math.huge
    local max_v = -math.huge
    local sum_v = 0.0
    local argmax_idx = 0
    local any_outside_unit = false

    for i = 1, scan_n do
        local v = vals[i]
        if type(v) == "number" and is_finite(v) then
            finite_count += 1
            sum_v += v
            if v < min_v then
                min_v = v
            end
            if v > max_v then
                max_v = v
                argmax_idx = i
            end
            if v < -1e-6 or v > 1.0 + 1e-6 then
                any_outside_unit = true
            end
        else
            nan_count += 1
        end
    end

    local is_constant = finite_count > 1 and math.abs(max_v - min_v) <= 1e-12 * math.max(1.0, math.abs(max_v))
    local use_softmax = (opts ~= nil and opts.is_logits == true)
        or (opts ~= nil and opts.is_logits == nil and (any_outside_unit or (finite_count > 1 and sum_v > 1.05)))
        or (opts == nil and (any_outside_unit or (finite_count > 1 and sum_v > 1.05)))

    local has_title = opts ~= nil and opts.title ~= nil and opts.title ~= ""
    local vertical = opts ~= nil and opts.orientation == "vertical"
    local row_h = math.max(math.ceil(line_h + 4), 16)
    local row_step = row_h + 3

    -- Reserve header row whenever title or any status badge is active
    local max_bars_opt = if opts ~= nil and opts.max_bars ~= nil and is_finite(opts.max_bars)
        then math.clamp(math.floor(opts.max_bars), 1, 24)
        else DEFAULTS.max_bars
    local tentative_body_h = ih - (badge_h + 4)
    local column_width = if opts and opts.min_bar_width and is_finite(opts.min_bar_width)
        then math.max(1, opts.min_bar_width) else line_h + theme.space_1
    local max_fit = if vertical then math.max(1, math.floor(iw / column_width))
        else math.max(1, math.floor((math.max(row_h, tentative_body_h) + 3) / row_step))
    local k_bars = math.min(total_n, max_bars_opt, max_fit)
    local oversized = total_n > k_bars or is_trunc
    local need_header = has_title or retained or (nan_count > 0) or is_constant or oversized

    if need_header and ih >= badge_h + row_h + 4 then
        local right_x = ix + iw
        if retained then
            local dw = draw_badge_right(right_x, iy, math.max(0, right_x - ix), "Retained", theme.status_wait, theme.rule)
            if dw > 0 then
                right_x -= (dw + theme.space_1)
            end
        end
        if nan_count > 0 then
            local dw = draw_badge_right(right_x, iy, math.max(0, right_x - ix), "NaN", theme.warning, theme.warning)
            if dw > 0 then
                right_x -= (dw + theme.space_1)
            end
        end
        if oversized then
            local tag = string.format("Top %d of %d", k_bars, total_n)
            local dw = draw_badge_right(right_x, iy, math.max(0, right_x - ix), tag, theme.secondary, theme.rule)
            if dw > 0 then
                right_x -= (dw + theme.space_1)
            end
        elseif is_constant then
            local dw = draw_badge_right(right_x, iy, math.max(0, right_x - ix), "Uniform", theme.secondary, theme.rule)
            if dw > 0 then
                right_x -= (dw + theme.space_1)
            end
        end
        if has_title and opts ~= nil and opts.title ~= nil then
            local title_w = math.max(0, right_x - ix)
            local shown = fit_text(opts.title, title_w, false, sz)
            if shown ~= "" then
                canvas.text(ix, iy + 1, shown, theme.secondary, { mono = false, size = sz })
            end
        end
        iy += badge_h + 4
        ih = math.max(1, ih - badge_h - 4)
    end

    if finite_count == 0 then
        local shown = fit_text("Non-finite scores", iw, false, sz)
        if shown ~= "" then
            local tw, th = canvas.text_size(shown, { mono = false, size = sz })
            canvas.text(
                ix + math.max(0, math.floor((iw - tw) * 0.5)),
                iy + math.max(0, math.floor((ih - th) * 0.5)),
                shown,
                theme.warning,
                { mono = false, size = sz }
            )
        end
        return nil
    end

    local softmax_denom = 1.0
    if use_softmax then
        local denom = 0.0
        for i = 1, scan_n do
            local v = vals[i]
            if type(v) == "number" and is_finite(v) then
                denom += math.exp(math.clamp(v - max_v, -60.0, 0.0))
            end
        end
        softmax_denom = if denom > 0 and is_finite(denom) then denom else 1.0
    end

    local function score_of(raw_v: any): (number, boolean)
        if type(raw_v) ~= "number" or not is_finite(raw_v) then
            return 0.0, true
        end
        if use_softmax then
            return math.exp(math.clamp(raw_v - max_v, -60.0, 0.0)) / softmax_denom, false
        end
        return math.clamp(raw_v, 0.0, 1.0), false
    end

    -- Choose indices to render (direct order if all fit; Top-K descending if oversized)
    local indices: { number } = {}
    local body_fit = if vertical then max_fit else math.max(1, math.floor((ih + 3) / row_step))
    local show_k = math.min(scan_n, max_bars_opt, body_fit)

    if total_n <= show_k then
        for i = 1, scan_n do
            table.insert(indices, i)
        end
    else
        local top_scores: { number } = {}
        for i = 1, scan_n do
            local sc, is_n = score_of(vals[i])
            local sort_sc = if is_n then -1.0 else sc
            local cur_len = #indices
            if cur_len < show_k or sort_sc > top_scores[cur_len] then
                local pos = cur_len + 1
                while pos > 1 and sort_sc > top_scores[pos - 1] do
                    pos -= 1
                end
                table.insert(indices, pos, i)
                table.insert(top_scores, pos, sort_sc)
                if #indices > show_k then
                    table.remove(indices)
                    table.remove(top_scores)
                end
            end
        end
    end

    local true_idx: number? = if opts ~= nil and opts.true_class ~= nil and is_finite(opts.true_class)
        then (math.round(opts.true_class) + (if index_base == 0 then 1 else 0))
        else nil
    local pred_idx: number? = if opts ~= nil and opts.pred_class ~= nil and is_finite(opts.pred_class)
        then (math.round(opts.pred_class) + (if index_base == 0 then 1 else 0))
        else (if argmax_idx > 0 and not is_constant then argmax_idx else nil)

    local show_values = if opts ~= nil and opts.show_values ~= nil then opts.show_values else true
    local label_w = math.clamp(math.floor(iw * 0.26), 34, 96)
    local val_w = if show_values then math.clamp(math.floor(iw * 0.22), 44, 62) else 0
    local gap = theme.space_1 + 2
    local bar_w = math.max(12, iw - label_w - gap - (if show_values then (gap + val_w) else 0))

    local lp = canvas.local_pointer()
    local hovered_result: number? = nil
    local cy = iy

    if vertical then
        local step = iw / math.max(1, #indices)
        local chart_h = math.max(1, ih - line_h - theme.space_1)
        for col, idx in indices do
            local bx = ix + (col - 1) * step
            local bw = math.max(1, step - theme.space_1)
            local sc, is_n = score_of(vals[idx])
            local hovered = lp.hovered and lp.x >= bx and lp.x < bx + step and lp.y >= iy and lp.y < iy + ih
            local color = if idx == pred_idx then theme.accent else theme.series_color(idx)
            if idx == true_idx then color = theme.status_run
            elseif idx == pred_idx and true_idx ~= nil then color = theme.warning end
            if retained then color = theme.with_alpha(color, 150) end
            canvas.rect_filled(bx, iy, bw, chart_h, theme.plate)
            if is_n then canvas.rect(bx, iy, bw, chart_h, theme.warning, theme.rule_width)
            else canvas.rect_filled(bx, iy + chart_h * (1 - sc), bw, chart_h * sc, color) end
            local label = if opts and opts.labels and opts.labels[idx] then opts.labels[idx]
                else tostring(if index_base == 0 then idx - 1 else idx)
            local shown = fit_text(label, bw, false, sz)
            canvas.text(bx + bw / 2, iy + chart_h + theme.space_1, shown, theme.secondary, { size = sz, align_x = 0.5 })
            if hovered then
                hovered_result = if index_base == 0 then idx - 1 else idx
                ui.tooltip(label .. ": " .. (if is_n then "NaN" else string.format("%.1f%%", sc * 100)))
            end
        end
        return hovered_result
    end

    for r = 1, #indices do
        local idx = indices[r]
        if cy + row_h > iy + ih + 1 then
            break
        end
        local sc, is_n = score_of(vals[idx])
        local is_true = true_idx ~= nil and idx == true_idx
        local is_pred = pred_idx ~= nil and idx == pred_idx

        local hovered = lp.hovered and lp.x >= ix and lp.x < ix + iw and lp.y >= cy and lp.y < cy + row_h
        if hovered then
            canvas.rect_filled(ix, cy, iw, row_h, theme.plate_hover)
            hovered_result = if index_base == 0 then (idx - 1) else idx
        end

        local lbl_raw = if opts ~= nil and opts.labels ~= nil and opts.labels[idx] ~= nil
            then opts.labels[idx]
            else tostring(if index_base == 0 then (idx - 1) else idx)
        local lbl_x = ix + (if is_true then 5 else 1)
        if is_true then
            canvas.rect_filled(ix, cy + 2, 3, row_h - 4, theme.status_run)
        end
        local shown_lbl = fit_text(lbl_raw, math.max(0, label_w - (lbl_x - ix)), false, sz)
        local txt_y = cy + math.floor((row_h - line_h) * 0.5)
        local lbl_col = if is_true or is_pred or hovered then theme.text else theme.secondary
        if shown_lbl ~= "" then
            canvas.text(lbl_x, txt_y, shown_lbl, lbl_col, { mono = false, size = sz })
        end

        local bx = ix + label_w + gap
        local by = cy + 2
        local bh = math.max(4, row_h - 4)
        canvas.rect_filled(bx, by, bar_w, bh, theme.plate)
        if is_n then
            canvas.rect(bx, by, bar_w, bh, theme.warning, theme.rule_width)
        else
            local fill_w = math.floor(bar_w * math.clamp(sc, 0.0, 1.0))
            if fill_w > 0 then
                local bar_col = theme.with_alpha(theme.line, 130)
                if is_pred and is_true then
                    bar_col = theme.status_run
                elseif is_pred and true_idx ~= nil then
                    bar_col = theme.warning
                elseif is_pred then
                    bar_col = theme.accent
                elseif is_true then
                    bar_col = theme.status_run
                end
                if retained then
                    bar_col = theme.with_alpha(bar_col, 150)
                end
                canvas.rect_filled(bx, by, fill_w, bh, bar_col)
            end
            canvas.rect(bx, by, bar_w, bh, theme.rule_faint, theme.rule_width)
        end

        if show_values then
            local vx = bx + bar_w + gap
            local v_txt = if is_n then "NaN" else string.format("%.1f%%", sc * 100.0)
            local shown_v = fit_text(v_txt, val_w, true, sz)
            if shown_v ~= "" then
                local tw, _ = canvas.text_size(shown_v, { mono = true, size = sz })
                local v_col = if is_n then theme.warning elseif is_pred or hovered then theme.text else theme.secondary
                canvas.text(vx + math.max(0, val_w - tw), txt_y, shown_v, v_col, { mono = true, size = sz })
            end
        end

        cy += row_step
    end

    return hovered_result
end

local M: ClassBarsModule = table.freeze({
    DEFAULTS = DEFAULTS,
    draw = draw,
})

return M
)luau";

constexpr std::string_view kTensorViewSource = R"luau(--!strict
local DEFAULTS: TensorViewDefaults = table.freeze({
    colormap = "viridis",
    max_side = 48,
    max_cells = 2304,
})

local VALID_COLORMAPS: { read [string]: boolean } = table.freeze({
    viridis = true,
    magma = true,
    rdbu = true,
    greys = true,
    cividis = true,
    inferno = true,
    plasma = true,
    turbo = true,
    twilight = true,
    coolwarm = true,
    batlow = true,
    vik = true,
    roma = true,
    oslo = true,
    lajolla = true,
    berlin = true,
} :: { [string]: boolean })

local function is_finite(v: number): boolean
    return v == v and math.abs(v) < math.huge
end

local function is_constant_span(lo: number, hi: number): boolean
    local span = hi - lo
    if not is_finite(span) then
        return false
    end
    local scale = math.max(1.0, math.max(math.abs(lo), math.abs(hi)))
    return math.abs(span) <= 1e-12 * scale
end

local function norm_in_span(v: number, lo: number, hi: number): number
    local span = hi - lo
    local u: number
    if is_finite(span) and span ~= 0 then
        local dv = v - lo
        if is_finite(dv) then
            u = dv / span
        else
            u = (0.5 * v - 0.5 * lo) / (0.5 * span)
        end
    else
        local half_lo = 0.5 * lo
        local half_hi = 0.5 * hi
        local half_span = half_hi - half_lo
        if not is_finite(half_span) or half_span == 0 then
            return 0.5
        end
        u = (0.5 * v - half_lo) / half_span
    end
    if not is_finite(u) then
        return 0.5
    end
    return math.clamp(u, 0.0, 1.0)
end

local function resolve_cmap(name: string?): string
    if name ~= nil and VALID_COLORMAPS[name] == true then
        return name
    end
    return DEFAULTS.colormap
end

local function fit_text(text: string, max_w: number, mono: boolean, sz: number): string
    if text == "" or max_w <= 1 then
        return ""
    end
    local opts: CanvasTextOpts = { mono = mono, size = sz }
    local tw, _ = canvas.text_size(text, opts)
    if tw <= max_w + 0.5 then
        return text
    end
    local ew, _ = canvas.text_size("...", opts)
    if ew > max_w + 0.5 then
        return ""
    end
    local cuts: { number } = {}
    local n = #text
    for i = 1, n - 1 do
        local nb = string.byte(text, i + 1)
        local cb = string.byte(text, i)
        if nb ~= nil and bit32.band(nb, 192) ~= 128 and cb ~= 32 then
            table.insert(cuts, i)
        end
    end
    local lo = 0
    local hi = #cuts
    while lo < hi do
        local mid = math.floor((lo + hi + 1) / 2)
        local cand = string.sub(text, 1, cuts[mid]) .. "..."
        local cw, _ = canvas.text_size(cand, opts)
        if cw <= max_w + 0.5 then
            lo = mid
        else
            hi = mid - 1
        end
    end
    if lo == 0 then
        return "..."
    end
    return string.sub(text, 1, cuts[lo]) .. "..."
end

local function draw_hatch(x: number, y: number, w: number, h: number, col: number): ()
    if w <= 2 or h <= 2 then
        return
    end
    local step = 10
    local d = -h
    while d < w + h do
        local x0 = x + d
        local y0 = y
        local x1 = x + d + h
        local y1 = y + h
        if x0 < x then
            y0 += (x - x0)
            x0 = x
        end
        if x1 > x + w then
            y1 -= (x1 - (x + w))
            x1 = x + w
        end
        if x1 > x0 and y1 > y0 then
            canvas.line(x0, y0, x1, y1, col, theme.rule_width)
        end
        d += step
    end
end

local function draw_badge_right(right_x: number, py: number, max_w: number, text: string, fg: number, border_col: number): number
    local sz = theme.small_size
    local pad_x = theme.space_1
    local shown = fit_text(text, max_w - 2 * pad_x, true, sz)
    if shown == "" then
        return 0
    end
    local tw, th = canvas.text_size(shown, { mono = true, size = sz })
    local bw = math.min(max_w, math.ceil(tw + 2 * pad_x))
    local bh = math.ceil(th + 2)
    local bx = right_x - bw
    canvas.rect_filled(bx, py, bw, bh, theme.plate)
    canvas.rect(bx, py, bw, bh, border_col, theme.rule_width)
    canvas.text(bx + pad_x, py + 1, shown, fg, { mono = true, size = sz })
    return bw
end

local function read_dim(raw: any): number
    if type(raw) ~= "number" or not is_finite(raw) then
        return 0
    end
    local d = math.floor(raw)
    if d <= 0 then
        return 0
    end
    return d
end

local function decode_tensor(src: any, opts: TensorViewOpts?): ({ number }, number, number, boolean)
    if type(src) ~= "table" then
        return {}, 0, 0, false
    end
    if src.shape ~= nil and src.values ~= nil and type(src.shape) == "table" and type(src.values) == "table" then
        local shape = src.shape :: { number }
        local vals = src.values :: { number }
        local trunc = src.truncated == true
        local nd = #shape
        local gw = 0
        local gh = 0
        if nd == 2 then
            gh = read_dim(shape[1])
            gw = read_dim(shape[2])
        elseif nd == 3 then
            local d0 = read_dim(shape[1])
            local d1 = read_dim(shape[2])
            local d2 = read_dim(shape[3])
            if d0 > 0 and d1 > 0 and d2 > 0 then
                if d0 == 1 then
                    gh = d1
                    gw = d2
                elseif d2 == 1 then
                    gh = d0
                    gw = d1
                else
                    gh = d1
                    gw = d2
                    trunc = true
                end
            end
        elseif nd == 1 then
            local n0 = read_dim(shape[1])
            if n0 > 0 then
                if opts ~= nil and opts.width ~= nil and opts.height ~= nil then
                    gw = read_dim(opts.width)
                    gh = read_dim(opts.height)
                else
                    gh = 1
                    gw = n0
                end
            end
        end
        if not is_finite(gw) or not is_finite(gh) or gw <= 0 or gh <= 0 or #vals == 0 then
            return {}, 0, 0, trunc
        end
        if gw * gh > #vals then
            trunc = true
        end
        return vals, gw, gh, trunc
    end

    local vals = src :: { number }
    if #vals == 0 then
        return {}, 0, 0, false
    end
    local gw = if opts ~= nil and opts.width ~= nil then read_dim(opts.width) else 0
    local gh = if opts ~= nil and opts.height ~= nil then read_dim(opts.height) else 0
    if gw <= 0 or gh <= 0 then
        local side = math.max(1, math.floor(math.sqrt(#vals)))
        gw = side
        gh = math.max(1, math.floor(#vals / side))
    end
    local trunc = gw * gh > #vals
    return vals, gw, gh, trunc
end

local function make_state(
    hovered: boolean,
    clicked: boolean,
    row: number?,
    col: number?,
    value: number?,
    is_nan_cell: boolean,
    min_v: number?,
    max_v: number?,
    width: number,
    height: number,
    nan_count: number,
    empty: boolean,
    constant: boolean,
    truncated: boolean
): TensorViewState
    return table.freeze({
        hovered = hovered,
        clicked = clicked,
        row = row,
        col = col,
        value = value,
        is_nan_cell = is_nan_cell,
        min = min_v,
        max = max_v,
        width = width,
        height = height,
        nan_count = nan_count,
        empty = empty,
        constant = constant,
        truncated = truncated,
    })
end

local function draw(
    _id: string,
    x: number,
    y: number,
    w: number,
    h: number,
    tensor_or_values: (TensorData | { read [number]: number })?,
    opts: TensorViewOpts?
): TensorViewState
    if not is_finite(x) or not is_finite(y) or not is_finite(w) or not is_finite(h) or w <= 4 or h <= 4 then
        return make_state(false, false, nil, nil, nil, false, nil, nil, 0, 0, 0, true, false, false)
    end

    local pad = theme.space_2
    local sz = theme.small_size
    local _, line_h = canvas.text_size("0", { mono = true, size = sz })
    local badge_h = math.ceil(line_h + 2)
    local cmap = resolve_cmap(if opts ~= nil then opts.colormap else nil)
    local border = if opts ~= nil and opts.border ~= nil then opts.border else true
    local show_caption = if opts ~= nil and opts.show_caption ~= nil then opts.show_caption else true
    local want_cb = (opts == nil or opts.colorbar ~= false) and w >= 150 and h >= 72

    canvas.rect_filled(x, y, w, h, theme.deep)
    canvas.rect(x, y, w, h, theme.rule_faint, theme.rule_width)

    local vals, gw, gh, src_trunc = decode_tensor(tensor_or_values, opts)
    local truncated = src_trunc or (opts ~= nil and opts.truncated == true)
    local has_title = opts ~= nil and opts.title ~= nil and opts.title ~= ""

    local ix = x + pad
    local iy = y + pad
    local iw = math.max(1, w - 2 * pad)
    local ih = math.max(1, h - 2 * pad)

    -- Empty state
    if gw <= 0 or gh <= 0 or #vals == 0 then
        if has_title and opts ~= nil and opts.title ~= nil and ih >= badge_h + 24 then
            local shown = fit_text(opts.title, iw, false, sz)
            if shown ~= "" then
                canvas.text(ix, iy + 1, shown, theme.secondary, { mono = false, size = sz })
            end
            iy += badge_h + 4
            ih = math.max(1, ih - badge_h - 4)
        end
        local cb_w = if want_cb then math.clamp(math.floor(iw * 0.26), 54, 72) else 0
        local img_w = math.max(8, iw - (if want_cb then (cb_w + pad) else 0))
        local img_h = math.max(8, ih - (if show_caption and ih >= line_h + 24 then (line_h + 6) else 0))
        canvas.rect_filled(ix, iy, img_w, img_h, theme.plate)
        draw_hatch(ix, iy, img_w, img_h, theme.rule_faint)
        canvas.rect(ix, iy, img_w, img_h, theme.rule, theme.rule_width)
        local empty_lbl = fit_text("Empty tensor", img_w - 8, false, sz)
        if empty_lbl ~= "" then
            local tw, th = canvas.text_size(empty_lbl, { mono = false, size = sz })
            canvas.text(
                ix + math.max(4, math.floor((img_w - tw) * 0.5)),
                iy + math.max(2, math.floor((img_h - th) * 0.5)),
                empty_lbl,
                theme.secondary,
                { mono = false, size = sz }
            )
        end
        if want_cb then
            colorbar.draw(ix + img_w + pad, iy, cb_w, img_h, cmap, 0, 1, {
                orientation = "vertical",
                empty = true,
            })
        end
        return make_state(false, false, nil, nil, nil, false, nil, nil, 0, 0, 0, true, false, truncated)
    end

    -- Downsample grid dimensions before value loop so even oversized tensors stay fast and within step limits
    local max_cells_cap = if opts ~= nil and opts.max_cells ~= nil and is_finite(opts.max_cells)
        then math.clamp(math.floor(opts.max_cells), 16, 4096)
        else DEFAULTS.max_cells
    local dw = gw
    local dh = gh
    if dw > DEFAULTS.max_side or dh > DEFAULTS.max_side or dw * dh > max_cells_cap then
        truncated = true
        local scale_side = DEFAULTS.max_side / math.max(dw, dh)
        local area = dw * dh
        local scale_cells = if is_finite(area) and area > 0 then math.sqrt(max_cells_cap / area) else scale_side
        local sc = math.min(scale_cells, scale_side)
        dw = math.max(1, math.min(DEFAULTS.max_side, math.floor(gw * sc)))
        dh = math.max(1, math.min(DEFAULTS.max_side, math.floor(gh * sc)))
    end

    local disp_n = dw * dh
    local disp_vals: { number } = table.create(disp_n, 0.0)
    local nan_mask: { boolean } = table.create(disp_n, false)
    local trunc_mask: { boolean } = table.create(disp_n, false)
    local val_count = #vals
    local finite_count = 0
    local nan_count = 0
    local trunc_cell_count = 0
    local data_min = math.huge
    local data_max = -math.huge

    for r = 0, dh - 1 do
        local sr = math.min(gh - 1, math.floor(((r + 0.5) * gh) / dh))
        local src_row_off = sr * gw
        local dst_row_off = r * dw
        for c = 0, dw - 1 do
            local sc = math.min(gw - 1, math.floor(((c + 0.5) * gw) / dw))
            local src_idx = src_row_off + sc + 1
            local dst_idx = dst_row_off + c + 1
            if src_idx > val_count then
                trunc_cell_count += 1
                trunc_mask[dst_idx] = true
                disp_vals[dst_idx] = 0.0
            else
                local raw_v = vals[src_idx]
                if type(raw_v) == "number" and is_finite(raw_v) then
                    finite_count += 1
                    disp_vals[dst_idx] = raw_v
                    if raw_v < data_min then
                        data_min = raw_v
                    end
                    if raw_v > data_max then
                        data_max = raw_v
                    end
                else
                    nan_count += 1
                    nan_mask[dst_idx] = true
                    disp_vals[dst_idx] = 0.0
                end
            end
        end
    end

    local has_nan = nan_count > 0
    local has_trunc_cells = trunc_cell_count > 0
    local all_nan = finite_count == 0 and nan_count > 0
    local all_missing = finite_count == 0 and nan_count == 0
    local lo: number = if opts ~= nil and opts.min ~= nil and is_finite(opts.min)
        then opts.min
        elseif finite_count > 0 then data_min
        else 0.0
    local hi: number = if opts ~= nil and opts.max ~= nil and is_finite(opts.max)
        then opts.max
        elseif finite_count > 0 then data_max
        else 1.0
    if lo > hi then
        lo, hi = hi, lo
    end
    local is_const = (finite_count > 0) and is_constant_span(lo, hi)

    -- Header row (title on left, NaN / Truncated badges on right)
    local need_header = has_title or has_nan or truncated
    if need_header and ih >= badge_h + 24 then
        local right_x = ix + iw
        if truncated then
            local dw_b = draw_badge_right(right_x, iy, math.max(0, right_x - ix), "Truncated", theme.accent, theme.rule)
            if dw_b > 0 then
                right_x -= (dw_b + theme.space_1)
            end
        end
        if has_nan then
            local dw_n = draw_badge_right(right_x, iy, math.max(0, right_x - ix), "NaN", theme.warning, theme.warning)
            if dw_n > 0 then
                right_x -= (dw_n + theme.space_1)
            end
        end
        if has_title and opts ~= nil and opts.title ~= nil then
            local shown = fit_text(opts.title, math.max(0, right_x - ix), false, sz)
            if shown ~= "" then
                canvas.text(ix, iy + 1, shown, theme.secondary, { mono = false, size = sz })
            end
        end
        iy += badge_h + 4
        ih = math.max(1, ih - badge_h - 4)
    end

    -- Reserve bottom caption row
    local caption_h = if show_caption and ih >= line_h + 20 then (line_h + 4) else 0
    local body_h = math.max(8, ih - caption_h)
    local cb_w = if want_cb then math.clamp(math.floor(iw * 0.25), 54, 72) else 0
    local img_area_w = math.max(8, iw - (if want_cb then (cb_w + pad) else 0))

    -- Aspect-preserving fit inside (img_area_w, body_h)
    local aspect = gw / gh
    local draw_w = img_area_w
    local draw_h = body_h
    if img_area_w / body_h > aspect then
        draw_h = body_h
        draw_w = math.max(4, math.floor(draw_h * aspect))
    else
        draw_w = img_area_w
        draw_h = math.max(4, math.floor(draw_w / aspect))
    end
    local dx = math.floor(ix + (img_area_w - draw_w) * 0.5)
    local dy = math.floor(iy + (body_h - draw_h) * 0.5)

    -- Render tensor image + NaN / truncated cell masks
    if all_nan then
        canvas.rect_filled(dx, dy, draw_w, draw_h, theme.plate)
        draw_hatch(dx, dy, draw_w, draw_h, theme.rule)
        canvas.rect(dx, dy, draw_w, draw_h, theme.warning, theme.rule_width)
    elseif all_missing then
        canvas.rect_filled(dx, dy, draw_w, draw_h, theme.deep)
        draw_hatch(dx, dy, draw_w, draw_h, theme.rule_faint)
        canvas.rect(dx, dy, draw_w, draw_h, theme.rule, theme.rule_width)
    else
        local img_min = lo
        local img_max = hi
        if is_const then
            for i = 1, disp_n do
                disp_vals[i] = 0.5
            end
            img_min = 0.0
            img_max = 1.0
        elseif not is_finite(hi - lo) then
            for i = 1, disp_n do
                disp_vals[i] = norm_in_span(disp_vals[i], lo, hi)
            end
            img_min = 0.0
            img_max = 1.0
        end
        canvas.image(dx, dy, draw_w, draw_h, disp_vals, dw, dh, {
            colormap = cmap,
            min = img_min,
            max = img_max,
            border = border,
        })
        if has_nan or has_trunc_cells then
            local cw = draw_w / dw
            local ch = draw_h / dh
            if has_trunc_cells then
                local trunc_rects = 0
                for r = 0, dh - 1 do
                    local y0 = math.floor(dy + r * ch)
                    local y1 = math.max(y0 + 1, math.floor(dy + (r + 1) * ch))
                    local c = 0
                    while c < dw do
                        if trunc_mask[r * dw + c + 1] then
                            local c_end = c + 1
                            while c_end < dw and trunc_mask[r * dw + c_end + 1] do
                                c_end += 1
                            end
                            local x0 = math.floor(dx + c * cw)
                            local x1 = math.max(x0 + 1, math.floor(dx + c_end * cw))
                            canvas.rect_filled(x0, y0, x1 - x0, y1 - y0, theme.deep)
                            if (x1 - x0) >= 3 and (y1 - y0) >= 3 and trunc_rects < 192 then
                                canvas.rect(x0, y0, x1 - x0, y1 - y0, theme.rule_faint, theme.rule_width)
                            end
                            trunc_rects += 1
                            c = c_end
                        else
                            c += 1
                        end
                    end
                end
            end
            if has_nan then
                local mask_rects = 0
                for r = 0, dh - 1 do
                    local y0 = math.floor(dy + r * ch)
                    local y1 = math.max(y0 + 1, math.floor(dy + (r + 1) * ch))
                    local c = 0
                    while c < dw do
                        if nan_mask[r * dw + c + 1] then
                            local c_end = c + 1
                            while c_end < dw and nan_mask[r * dw + c_end + 1] do
                                c_end += 1
                            end
                            local x0 = math.floor(dx + c * cw)
                            local x1 = math.max(x0 + 1, math.floor(dx + c_end * cw))
                            canvas.rect_filled(x0, y0, x1 - x0, y1 - y0, theme.plate)
                            if (x1 - x0) >= 3 and (y1 - y0) >= 3 and mask_rects < 192 then
                                canvas.line(x0, y0, x1, y1, theme.warning, theme.rule_width)
                                canvas.rect(x0, y0, x1 - x0, y1 - y0, theme.warning, theme.rule_width)
                            end
                            mask_rects += 1
                            c = c_end
                        else
                            c += 1
                        end
                    end
                end
            end
        end
    end

    -- Integrated vertical colorbar
    if want_cb then
        local cb_lo = if all_nan then (0 / 0) else lo
        local cb_hi = if all_nan then (0 / 0) else hi
        colorbar.draw(ix + img_area_w + pad, dy, cb_w, draw_h, cmap, cb_lo, cb_hi, {
            orientation = "vertical",
            empty = all_missing,
            has_nan = has_nan,
            truncated = truncated,
        })
    end

    -- Cell hover hit-test and highlight
    local lp = canvas.local_pointer()
    local hovered = lp.hovered and lp.x >= dx and lp.x < dx + draw_w and lp.y >= dy and lp.y < dy + draw_h
    local clicked = hovered and lp.clicked
    local h_row: number? = nil
    local h_col: number? = nil
    local h_val: number? = nil
    local h_is_nan = false
    local h_is_trunc = false

    if hovered then
        local c = math.clamp(math.floor(((lp.x - dx) / draw_w) * gw), 0, gw - 1)
        local r = math.clamp(math.floor(((lp.y - dy) / draw_h) * gh), 0, gh - 1)
        h_row = r
        h_col = c
        local src_idx = r * gw + c + 1
        if src_idx > val_count then
            h_is_trunc = true
        else
            local raw_v = vals[src_idx]
            if type(raw_v) == "number" and is_finite(raw_v) then
                h_val = raw_v
            else
                h_is_nan = true
            end
        end
        local cell_x0 = math.floor(dx + (c * draw_w) / gw)
        local cell_y0 = math.floor(dy + (r * draw_h) / gh)
        local cell_w = math.max(2, math.floor(dx + ((c + 1) * draw_w) / gw) - cell_x0)
        local cell_h = math.max(2, math.floor(dy + ((r + 1) * draw_h) / gh) - cell_y0)
        canvas.rect(cell_x0, cell_y0, cell_w, cell_h, theme.line, 1.5)
    end

    -- Footer caption
    if caption_h > 0 then
        local cap_y = iy + body_h + 4
        local cap_txt: string
        local cap_col = theme.secondary
        if hovered and h_row ~= nil and h_col ~= nil then
            if h_is_trunc then
                cap_txt = string.format("[%d,%d] = (truncated)", h_row, h_col)
                cap_col = theme.secondary
            else
                local v_str = if h_val ~= nil then axis.format_tick(h_val) else "NaN"
                cap_txt = string.format("[%d,%d] = %s", h_row, h_col, v_str)
                cap_col = if h_is_nan then theme.warning else theme.text
            end
        elseif all_nan then
            cap_txt = string.format("%dx%d  All NaN", gh, gw)
            cap_col = theme.warning
        elseif all_missing then
            cap_txt = string.format("%dx%d  Truncated", gh, gw)
            cap_col = theme.secondary
        elseif is_const then
            cap_txt = "Constant " .. axis.format_tick(lo)
            cap_col = theme.secondary
        elseif has_nan then
            cap_txt = string.format("%dx%d  [%s, %s]  %d NaN", gh, gw, axis.format_tick(lo), axis.format_tick(hi), nan_count)
        else
            cap_txt = string.format("%dx%d  [%s, %s]", gh, gw, axis.format_tick(lo), axis.format_tick(hi))
        end
        local shown = fit_text(cap_txt, iw, true, sz)
        if shown ~= "" then
            canvas.text(ix, cap_y, shown, cap_col, { mono = true, size = sz })
        end
    end

    return make_state(
        hovered,
        clicked,
        h_row,
        h_col,
        h_val,
        h_is_nan,
        if all_nan or all_missing then nil else lo,
        if all_nan or all_missing then nil else hi,
        gw,
        gh,
        nan_count,
        false,
        is_const,
        truncated
    )
end

local M: TensorViewModule = table.freeze({
    DEFAULTS = DEFAULTS,
    draw = draw,
})

return M
)luau";

void deep_freeze_table(lua_State* L, int idx, std::unordered_set<const void*>& seen) {
    const int abs_idx = lua_absindex(L, idx);
    if (!lua_istable(L, abs_idx))
        return;

    const void* ptr = lua_topointer(L, abs_idx);
    if (ptr != nullptr && !seen.insert(ptr).second)
        return;

    luaL_checkstack(L, 4, "deep_freeze_table");

    if (lua_getmetatable(L, abs_idx) != 0) {
        deep_freeze_table(L, -1, seen);
        lua_pop(L, 1);
    }

    lua_pushnil(L);
    while (lua_next(L, abs_idx) != 0) {
        if (lua_istable(L, -2))
            deep_freeze_table(L, -2, seen);
        if (lua_istable(L, -1))
            deep_freeze_table(L, -1, seen);
        lua_pop(L, 1);
    }

    lua_setreadonly(L, abs_idx, 1);
}

}  // namespace

const std::vector<UiHostModuleSource>& builtin_host_module_sources() {
    static const std::vector<UiHostModuleSource> kSources = {
        {"state_typed", kStateTypedSource},
        {"axis", kAxisSource},
        {"colorbar", kColorbarSource},
        {"legend", kLegendSource},
        {"class_bars", kClassBarsSource},
        {"tensor_view", kTensorViewSource},
    };
    return kSources;
}

const std::vector<UiHostModuleBytecode>& cached_host_modules() {
    static std::once_flag s_once;
    static std::vector<UiHostModuleBytecode> s_compiled;
    std::call_once(s_once, []() {
        const auto& sources = builtin_host_module_sources();
        s_compiled.reserve(sources.size());
        Luau::CompileOptions compile_opts;
        compile_opts.optimizationLevel = 1;
        compile_opts.debugLevel = 1;
        Luau::ParseOptions parse_opts;
        for (const UiHostModuleSource& src : sources) {
            Luau::BytecodeBuilder builder;
            Luau::compileOrThrow(builder, std::string(src.source), compile_opts, parse_opts);
            s_compiled.push_back(UiHostModuleBytecode{
                std::string(src.name),
                builder.getBytecode(),
            });
        }
    });
    return s_compiled;
}

void install_host_modules(lua_State* L) {
    for (const UiHostModuleBytecode& mod : cached_host_modules()) {
        const std::string chunk = "@" + mod.name + ".luau";
        if (luau_load(L, chunk.c_str(), mod.bytecode.data(), mod.bytecode.size(), 0) != 0)
            lua_error(L);
        lua_call(L, 0, 1);
        if (!lua_istable(L, -1))
            luaL_error(L, "host module '%s' must return a table", mod.name.c_str());
        std::unordered_set<const void*> seen;
        deep_freeze_table(L, -1, seen);
        lua_setglobal(L, mod.name.c_str());
    }
}

}  // namespace caliper_ui
