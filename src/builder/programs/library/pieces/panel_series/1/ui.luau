--!strict
-- Library component panel_series@1: Sternbild 2-D series plot panel.

local selecting: boolean = false
local select_from_x: number = 0
local x_ext_lo: number = 0
local x_ext_hi: number = 0
local y_ext_lo: number = 0
local y_ext_hi: number = 0

local function is_finite(v: number): boolean
    return v == v and math.abs(v) < math.huge
end

local function fmt4(v: number): string
    if not is_finite(v) then
        return "nan"
    end
    if v == 0 then
        return "0"
    end
    return string.format("%.4g", v)
end

local function prop_string(props: { [string]: any }?, key: string, fallback: string): string
    if props == nil then
        return fallback
    end
    local v = props[key]
    if type(v) == "string" then
        return v
    end
    return fallback
end

local function prop_bool(props: { [string]: any }?, key: string, fallback: boolean): boolean
    if props == nil then
        return fallback
    end
    local v = props[key]
    if type(v) == "boolean" then
        return v
    end
    return fallback
end

local function prop_number(props: { [string]: any }?, key: string, fallback: number): number
    if props == nil then
        return fallback
    end
    local v = props[key]
    if type(v) == "number" and is_finite(v) then
        return v
    end
    return fallback
end

local function fit_limits(vals: { number }, log_axis: boolean, pad: number): (boolean, number, number)
    local a = math.huge
    local b = -math.huge
    for _, x in ipairs(vals) do
        if is_finite(x) and (not log_axis or x > 0) then
            if x < a then
                a = x
            end
            if x > b then
                b = x
            end
        end
    end
    if not (b >= a) then
        return false, 0, 0
    end
    if log_axis then
        local l = math.log10(a)
        local h = math.log10(b)
        local p = math.max(0.05, (h - l) * pad)
        return true, math.pow(10, l - p), math.pow(10, h + p)
    elseif b == a then
        return true, a - 0.5, b + 0.5
    else
        local span = b - a
        return true, a - span * pad, b + span * pad
    end
end

local function nearest_index(xs: { number }, target: number): number
    local n = #xs
    if n <= 1 then
        return 1
    end
    local lo = 1
    local hi = n
    while lo < hi do
        local mid = math.floor((lo + hi) * 0.5)
        if xs[mid] < target then
            lo = mid + 1
        else
            hi = mid
        end
    end
    if lo > 1 and math.abs(xs[lo - 1] - target) < math.abs(xs[lo] - target) then
        return lo - 1
    end
    return lo
end

local function draw_standalone(ctx: UiContext): ()
    local xs: { number } = {}
    local ys: { number } = {}
    for i = 0, 48 do
        table.insert(xs, i)
        table.insert(ys, 1.0 / (1.0 + 0.08 * i))
    end
    if plot.begin("##panel.series.demo", {
        width = ctx.width,
        height = ctx.height,
        panel_style = true,
        legend = false,
        x_label = "step",
        y_label = "value",
        x_min = 0,
        x_max = 48,
        y_min = 0,
        y_max = 1.05,
        auto_fit_x = false,
        auto_fit_y = false,
    }) then
        plot.line("loss", xs, ys, {
            color = theme.series_color(1),
            line_weight = 1.25 * theme.text_scale,
        })
        plot.finish()
    end
end

local function draw(ctx: UiContext): ()
    if ctx.width <= 1 or ctx.height <= 1 then
        return
    end
    local props = ctx.props
    if props == nil then
        draw_standalone(ctx)
        return
    end

    local x_label = prop_string(props, "x_label", "")
    local y_label = prop_string(props, "y_label", "")
    local x_name = prop_string(props, "x_name", "x")
    local x_log = prop_bool(props, "x_log", false)
    local y_log = prop_bool(props, "y_log", false)
    local has_x_range = prop_bool(props, "has_x_range", false)
    local has_y_range = prop_bool(props, "has_y_range", false)
    local xr0 = prop_number(props, "x_range_0", 0)
    local xr1 = prop_number(props, "x_range_1", 1)
    local yr0 = prop_number(props, "y_range_0", 0)
    local yr1 = prop_number(props, "y_range_1", 1)
    local fit = prop_bool(props, "fit", true)
    local allow_select = prop_bool(props, "allow_select", false)
    local shift_down = prop_bool(props, "shift_down", false)
    local mouse_hover_content = prop_bool(props, "hover_content", false)
    local mouse_left_clicked = prop_bool(props, "mouse_left_clicked", false)
    local mouse_left_down = prop_bool(props, "mouse_left_down", false)
    local sel_active = prop_bool(props, "sel_active", false)
    local sel_x0 = prop_number(props, "sel_x0", 0)
    local sel_x1 = prop_number(props, "sel_x1", 0)

    local line_specs: { any } = {}
    if type(props["lines"]) == "table" then
        line_specs = props["lines"]
    end

    local loaded: { { name: string, color_idx: number, x: { number }, y: { number } } } = {}
    for i, spec in ipairs(line_specs) do
        if type(spec) == "table" then
            local slot = if type(spec.slot) == "string" then spec.slot else ""
            local name = if type(spec.name) == "string" then spec.name else slot
            local cidx = if type(spec.color_idx) == "number" then spec.color_idx else i
            local sd = sources.series(slot)
            if sd ~= nil and #sd.y > 0 then
                table.insert(loaded, {
                    name = name,
                    color_idx = cidx,
                    x = sd.x,
                    y = sd.y,
                })
            end
        end
    end

    local legend = #line_specs > 1
    if fit then
        local all_x: { number } = {}
        local all_y: { number } = {}
        for _, l in ipairs(loaded) do
            for _, v in ipairs(l.x) do
                table.insert(all_x, v)
            end
            for _, v in ipairs(l.y) do
                table.insert(all_y, v)
            end
        end
        local ok_x, lx0, lx1 = fit_limits(all_x, x_log, 0.0)
        if ok_x then
            x_ext_lo = lx0
            x_ext_hi = lx1
        else
            x_ext_lo = 0
            x_ext_hi = 0
        end
        local ok_y, ly0, ly1 = fit_limits(all_y, y_log, 0.05)
        if ok_y then
            y_ext_lo = ly0
            y_ext_hi = ly1
        else
            y_ext_lo = 0
            y_ext_hi = 0
        end
    end

    if x_log and has_x_range and xr0 <= 0 then
        xr0 = if x_ext_lo > 0 then x_ext_lo else xr1 * 1e-3
    end
    if y_log and has_y_range and yr0 <= 0 then
        yr0 = if y_ext_lo > 0 then y_ext_lo else yr1 * 1e-3
    end
    local x_fixed = has_x_range and xr1 > xr0 and (not x_log or xr0 > 0)
    local y_fixed = has_y_range and yr1 > yr0 and (not y_log or yr0 > 0)

    local x_min: number? = nil
    local x_max: number? = nil
    if x_fixed then
        x_min = xr0
        x_max = xr1
    elseif fit and x_ext_hi > x_ext_lo then
        x_min = x_ext_lo
        x_max = x_ext_hi
    end

    local y_min: number? = nil
    local y_max: number? = nil
    if y_fixed then
        y_min = yr0
        y_max = yr1
    elseif fit and y_ext_hi > y_ext_lo then
        y_min = y_ext_lo
        y_max = y_ext_hi
    end

    local no_inputs = allow_select and (selecting or (shift_down and mouse_hover_content))
    local opts: PlotOpts = {
        width = ctx.width,
        height = ctx.height,
        panel_style = true,
        no_inputs = no_inputs,
        legend = legend,
        x_label = if x_label ~= "" then x_label else nil,
        y_label = if y_label ~= "" then y_label else nil,
        x_log = x_log,
        y_log = y_log,
        x_min = x_min,
        x_max = x_max,
        y_min = y_min,
        y_max = y_max,
        auto_fit_x = false,
        auto_fit_y = false,
        log_ticks_x = x_log,
        log_ticks_y = y_log,
        log_x_min = if x_fixed then xr0 else x_ext_lo,
        log_x_max = if x_fixed then xr1 else x_ext_hi,
        log_y_min = if y_fixed then yr0 else y_ext_lo,
        log_y_max = if y_fixed then yr1 else y_ext_hi,
    }

    if plot.begin("##blueprint.series", opts) then
        local th = theme
        local weight = 1.25 * th.text_scale
        for _, l in ipairs(loaded) do
            plot.line(l.name, l.x, l.y, {
                color = th.series_color(l.color_idx),
                line_weight = weight,
            })
        end

        if plot.hovered() and #loaded > 0 then
            local mx, _ = plot.mouse_pos()
            local tip = ""
            for _, l in ipairs(loaded) do
                if #l.x > 0 then
                    local idx = nearest_index(l.x, mx)
                    if tip == "" then
                        tip = x_name .. " " .. fmt4(l.x[idx])
                    end
                    tip = tip .. "\n" .. l.name .. " " .. fmt4(l.y[idx])
                end
            end
            if tip ~= "" then
                ui.tooltip(tip)
            end
        end

        if allow_select then
            local over = plot.hovered()
            local mx, _ = plot.mouse_pos()
            if not selecting and over and shift_down and mouse_left_clicked then
                selecting = true
                select_from_x = mx
            end
            local lim = plot.limits()
            local show = false
            local sx0 = 0
            local sx1 = 0
            if selecting then
                sx0 = math.min(select_from_x, mx)
                sx1 = math.max(select_from_x, mx)
                show = true
                if not mouse_left_down then
                    selecting = false
                    local ax, _ = plot.plot_to_pixels(select_from_x, lim.y_max)
                    local bx, _ = plot.plot_to_pixels(mx, lim.y_min)
                    if math.abs(ax - bx) < 3.0 then
                        cmd.run("kit_panel_selection", { clear = true })
                        show = false
                    else
                        cmd.run("kit_panel_selection", {
                            kind = "range",
                            x0 = sx0,
                            x1 = sx1,
                        })
                    end
                end
            elseif sel_active then
                sx0 = sel_x0
                sx1 = sel_x1
                show = true
            end
            if show then
                local ax, ay = plot.plot_to_pixels(sx0, lim.y_max)
                local bx, by = plot.plot_to_pixels(sx1, lim.y_min)
                ax = math.round(ax)
                ay = math.round(ay)
                bx = math.round(bx)
                by = math.round(by)
                plot.draw_rect_filled(ax, ay, bx - ax, by - ay, th.with_alpha(th.accent, 46))
                plot.draw_rect_filled(ax, ay, 1, by - ay, th.accent)
                plot.draw_rect_filled(bx - 1, ay, 1, by - ay, th.accent)
            end
        end

        plot.finish()
    end
end

return {
    draw = draw,
}
