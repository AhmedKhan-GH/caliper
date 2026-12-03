--!strict
-- Library component panel_histogram@1: Sternbild histogram plot panel.

local y_ext_lo: number = 1.0
local y_ext_hi: number = 10.0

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

local function draw_standalone(ctx: UiContext): ()
    local th = theme
    local xs = { 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5 }
    local ys = { 2, 5, 11, 18, 14, 9, 4, 1 }
    if plot.begin("##panel.histogram.demo", {
        width = ctx.width,
        height = ctx.height,
        panel_style = true,
        legend = false,
        x_label = "value",
        y_label = "count",
        x_min = 0,
        x_max = 8,
        y_min = 0,
        y_max = 19,
        auto_fit_x = false,
        auto_fit_y = false,
    }) then
        plot.bars("count", xs, ys, {
            color = th.line,
            fill_color = th.line,
            bar_size = 0.92,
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
    local y_log = prop_bool(props, "y_log", false)
    local lo = prop_number(props, "lo", 0)
    local hi = prop_number(props, "hi", 1)
    local fit = prop_bool(props, "fit", true)

    local sd = sources.series("hist")
    local xs: { number } = if sd ~= nil then sd.x else {}
    local ys: { number } = if sd ~= nil then sd.y else {}
    local bins = #ys
    local bin_w = if bins > 0 then (hi - lo) / bins else 1.0

    local x_min: number? = nil
    local x_max: number? = nil
    local y_min: number? = nil
    local y_max: number? = nil
    if fit then
        x_min = lo
        x_max = hi
        if y_log then
            local top = 1.0
            for _, c in ipairs(ys) do
                if is_finite(c) and c > top then
                    top = c
                end
            end
            y_min = 0.5
            local ltop = math.log10(top)
            local llo = math.log10(0.5)
            y_max = math.pow(10, ltop + math.max(0.05, (ltop - llo) * 0.05))
            y_ext_lo = 1.0
            y_ext_hi = y_max
        else
            local top = 0.0
            for _, c in ipairs(ys) do
                if is_finite(c) and c > top then
                    top = c
                end
            end
            y_min = 0.0
            y_max = if top > 0 then top * 1.05 else 1.0
        end
    end

    if plot.begin("##blueprint.histogram", {
        width = ctx.width,
        height = ctx.height,
        panel_style = true,
        legend = false,
        x_label = if x_label ~= "" then x_label else nil,
        y_label = if y_label ~= "" then y_label else nil,
        y_log = y_log,
        x_min = x_min,
        x_max = x_max,
        y_min = y_min,
        y_max = y_max,
        auto_fit_x = false,
        auto_fit_y = false,
        log_ticks_y = y_log,
        log_y_min = y_ext_lo,
        log_y_max = y_ext_hi,
    }) then
        if bins > 0 then
            local th = theme
            plot.bars("count", xs, ys, {
                color = th.line,
                fill_color = th.line,
                bar_size = bin_w * 0.92,
            })
        end
        if plot.hovered() and bins > 0 and bin_w > 0 then
            local mx, _ = plot.mouse_pos()
            local fi = math.floor((mx - lo) / bin_w)
            if fi >= 0 and fi < bins then
                local idx = fi + 1
                ui.tooltip(x_label .. " " .. fmt4(xs[idx]) .. "\ncount " .. fmt4(ys[idx]))
            end
        end
        plot.finish()
    end
end

return {
    draw = draw,
}
