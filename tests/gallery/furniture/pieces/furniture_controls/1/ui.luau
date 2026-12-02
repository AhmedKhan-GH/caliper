--!strict
-- Furniture gallery controls panel: stacked aligned field rows + Sternbild token-styled ImPlot chart.

local function draw(_ctx: UiContext): ()
    local mode = state_typed.str("fixture_mode", "empty", 24)
    local gain = state_typed.number("gain", 1.25, 0.0, 4.0)
    local buckets = state_typed.int("buckets", 16, 4, 64)
    local win_lo = state_typed.number("win_lo", 0.20, 0.0, 1.0)
    local win_hi = state_typed.number("win_hi", 0.80, 0.0, 1.0)
    local retained = state_typed.bool("retained", false)
    local weights = state_typed.numbers("weights", { 0.25, 0.50, 0.75 }, 8)

    ui.text_muted("Aligned Field Rows")
    local next_gain, gain_changed = ui.slider("Gain", gain, 0.0, 4.0, { format = "%.2f" })
    if gain_changed then
        gain = next_gain
        state.set("gain", gain)
    end

    local next_buckets, buckets_changed = ui.slider_int("Buckets", buckets, 4, 64)
    if buckets_changed then
        buckets = next_buckets
        state.set("buckets", buckets)
    end

    local next_lo, next_hi, range_changed = ui.range("Window", win_lo, win_hi, 0.0, 1.0, { format = "%.2f" })
    if range_changed then
        win_lo = next_lo
        win_hi = next_hi
        state.set("win_lo", win_lo)
        state.set("win_hi", win_hi)
    end

    local fill_frac = math.clamp(gain / 4.0, 0.0, 1.0)
    ui.field_row("Long Truncated Parameter Label", string.format("%.0f%%", fill_frac * 100.0), function(): ()
        ui.progress_bar(fill_frac, "")
    end)

    local weight_sum = 0.0
    for i = 1, #weights do
        weight_sum += weights[i]
    end
    ui.field_row("Fixture State", mode, function(): ()
        ui.text_mono(string.format("n=%d sum=%.2f %s", #weights, weight_sum, if retained then "hold" else "live"))
    end)

    ui.separator()

    local _aw, ah = ui.avail_size()
    local plot_h = math.max(180, ah - 8)
    local plot_opts: PlotOpts = {
        height = plot_h,
        x_label = "step",
        y_label = "response",
        legend = true,
    }
    if mode == "empty" then
        plot_opts.x_min = 0
        plot_opts.x_max = 10
        plot_opts.y_min = 0
        plot_opts.y_max = 1
    elseif mode == "constant" then
        plot_opts.x_min = 0
        plot_opts.x_max = 32
        plot_opts.y_min = 2.0
        plot_opts.y_max = 4.5
    end

    if plot.begin("Token Styled Response", plot_opts) then
        if mode == "empty" then
            plot.hline("baseline", 0.5, { color = theme.rule })
        elseif mode == "nan" then
            local xs: { number } = {}
            local ys: { number } = {}
            local nan = 0 / 0
            for i = 0, 24 do
                table.insert(xs, i)
                if i % 6 == 3 then
                    table.insert(ys, nan)
                else
                    table.insert(ys, math.sin(i * 0.35) * gain)
                end
            end
            plot.line("signal (NaN gaps)", xs, ys)
            plot.hline("zero", 0.0, { color = theme.rule })
        elseif mode == "constant" then
            local xs: { number } = {}
            local ys: { number } = {}
            for i = 0, 32 do
                table.insert(xs, i)
                table.insert(ys, 3.25)
            end
            plot.line("constant 3.25", xs, ys)
        else
            local xs: { number } = {}
            local y1: { number } = {}
            local y2: { number } = {}
            for i = 0, 64 do
                table.insert(xs, i * 1000)
                local t = i * 0.22
                table.insert(y1, math.sin(t) * 5e5 * gain)
                table.insert(y2, math.cos(t * 0.7) * 3.5e5 * gain)
            end
            plot.line("primary", xs, y1)
            plot.line("secondary", xs, y2)
        end
        plot.finish()
    end
end

return {
    draw = draw,
}
