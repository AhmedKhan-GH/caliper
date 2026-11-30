--!strict

local function fallback_series(count: number, scale: number, phase: number): ({ number }, { number })
    local xs: { number } = {}
    local ys: { number } = {}
    for i = 0, count - 1 do
        local t = i * 0.25
        table.insert(xs, i)
        table.insert(ys, scale * (math.sin(t + phase) + 0.3 * math.cos(t * 2.8)))
    end
    return xs, ys
end

local overlay_mode: number = 2

local function draw(ctx: UiContext): ()
    local default_gain: number = params.get("default_gain") or 1.5
    local raw_gain: any = state.get("gain")
    local gain: number = if type(raw_gain) == "number" then raw_gain else default_gain

    local raw_show: any = state.get("show_baseline")
    local show_baseline: boolean = if type(raw_show) == "boolean" then raw_show else true

    local raw_clicks: any = state.get("boost_clicks")
    local clicks: number = if type(raw_clicks) == "number" then raw_clicks else 0

    ui.text("Signal Gain Explorer")
    ui.text_muted(string.format("Frame %d  |  %.0f x %.0f px", ctx.frame, ctx.width, ctx.height))

    local next_gain, gain_changed = ui.slider("Gain", gain, 0.1, 4.0)
    if gain_changed then
        gain = next_gain
        state.set("gain", gain)
    end

    ui.row(function(): ()
        local next_show, show_changed = ui.checkbox("Show baseline", show_baseline)
        if show_changed then
            show_baseline = next_show
            state.set("show_baseline", show_baseline)
        end

        if ui.button("Boost +0.5") then
            gain = math.min(4.0, gain + 0.5)
            clicks = clicks + 1
            state.set("gain", gain)
            state.set("boost_clicks", clicks)
        end

        if ui.button("Reset") then
            gain = default_gain
            clicks = 0
            state.set("gain", gain)
            state.set("boost_clicks", clicks)
        end
    end)

    local next_mode, mode_changed = ui.segmented("Overlay", overlay_mode, { "Line", "Band" })
    if mode_changed then
        overlay_mode = next_mode
    end

    ui.progress_bar(gain / 4.0, string.format("Gain %.0f%%", (gain / 4.0) * 100.0))

    local raw_series = sources.series("raw")
    local xs: { number }
    local raw_ys: { number }
    if raw_series ~= nil and #raw_series.y > 0 then
        xs = raw_series.x
        raw_ys = raw_series.y
    else
        xs, raw_ys = fallback_series(64, 1.0, 0.0)
    end

    local scaled: { number } = {}
    local peak: number = 0.0
    for i = 1, #raw_ys do
        local v = raw_ys[i] * gain
        table.insert(scaled, v)
        local a = math.abs(v)
        if a > peak then
            peak = a
        end
    end

    ui.text_mono(string.format("gain=%.2f  peak=%.3f  boosts=%d", gain, peak, clicks))

    local strip = canvas.reserve("viridis_strip", 256, 18)
    local sx0 = math.floor(strip.x)
    local sy0 = math.floor(strip.y)
    for i = 0, 15 do
        canvas.rect_filled(sx0 + i * 16, sy0, 16, 18, theme.colormap("viridis", i / 15))
    end
    canvas.rect(sx0, sy0, 256, 18, theme.rule, 1.0)

    local plot_height: number = math.max(160, ctx.height - 230)
    if plot.begin("Scaled Signal", { height = plot_height, x_label = "step", y_label = "amplitude" }) then
        plot.hline("zero", 0.0, { color = theme.rule })
        if overlay_mode == 2 and #xs > 0 then
            plot.shaded("envelope", xs, scaled, 0.0, { fill_color = theme.accent, fill_alpha = 0.18 })
        end
        plot.line("scaled", xs, scaled, { color = theme.accent, line_weight = 2.0 })
        if show_baseline then
            local base_series = sources.series("baseline")
            if base_series ~= nil and #base_series.y > 0 then
                plot.line("baseline", base_series.x, base_series.y, { color = theme.secondary })
            else
                local bxs, bys = fallback_series(#xs, 0.5, 0.0)
                plot.line("baseline", bxs, bys, { color = theme.secondary })
            end
        end
        plot.finish()
    end
end

return {
    draw = draw,
}
