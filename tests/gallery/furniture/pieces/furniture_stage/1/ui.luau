--!strict
-- Furniture gallery stage: exercises axis, colorbar, legend, class_bars, tensor_view, and state_typed
-- across empty, NaN, constant, and oversized/truncated data fixtures.

local function draw(_ctx: UiContext): ()
    local mode = state_typed.str("fixture_mode", "empty", 24)
    local gain = state_typed.number("gain", 1.25, 0.0, 4.0)
    local buckets = state_typed.int("buckets", 16, 4, 64)
    local win_lo = state_typed.number("win_lo", 0.20, 0.0, 1.0)
    local win_hi = state_typed.number("win_hi", 0.80, 0.0, 1.0)
    local retained = state_typed.bool("retained", false)

    local aw, ah = ui.avail_size()
    local cw = math.max(360, math.floor(aw))
    local ch = math.max(360, math.floor(ah))
    canvas.begin("furniture_stage", cw, ch)
    canvas.rect_filled(0, 0, cw, ch, theme.ground)

    local pad = theme.space_2
    local gap = theme.space_2 + 2
    local sz = theme.small_size

    -- 1. Top legend strip
    local leg_y = pad
    local leg_h = 26
    local leg_items: { LegendItem } = {}
    if mode == "empty" then
        leg_items = {}
    elseif mode == "nan" then
        leg_items = {
            { key = "nan_s", label = "Corrupted", value = "NaN", color = 0 / 0 },
            { key = "ok_s", label = "Reference", value = string.format("%.2f", gain), active = true },
        }
    elseif mode == "constant" then
        leg_items = {
            { key = "const_s", label = "Uniform Signal", value = "3.25", active = true },
        }
    else
        for i = 1, 36 do
            table.insert(leg_items, {
                key = "series_" .. tostring(i),
                label = "Channel " .. tostring(i),
                active = i == 1,
            })
        end
    end
    legend.draw(pad, leg_y, cw - 2 * pad, leg_items, {
        orientation = "horizontal",
        max_items = 5,
        max_height = leg_h,
    })

    -- Grid below legend: 2 columns x 2 rows
    local grid_y = leg_y + leg_h + gap
    local grid_h = math.max(120, ch - grid_y - pad)
    local col_w = math.floor((cw - 2 * pad - gap) * 0.5)
    local right_x = pad + col_w + gap
    local top_h = math.floor((grid_h - gap) * 0.48)
    local bot_y = grid_y + top_h + gap
    local bot_h = math.max(80, grid_h - top_h - gap)

    -- 2. Top-left card: axis.draw_x + axis.draw_y around a crisp coordinate box
    canvas.rect_filled(pad, grid_y, col_w, top_h, theme.deep)
    canvas.rect(pad, grid_y, col_w, top_h, theme.rule_faint, theme.rule_width)
    canvas.text(pad + pad, grid_y + 6, "Axes (X / Y)", theme.secondary, { mono = false, size = sz })

    local ax_left = pad + 56
    local ax_top = grid_y + 28
    local ax_w = math.max(40, col_w - 68)
    local ax_h = math.max(40, top_h - 74)
    canvas.rect(ax_left, ax_top, ax_w, ax_h, theme.rule_faint, theme.rule_width)

    -- Window band indicator tied to state_typed win_lo/win_hi (links controls_plot -> furniture_stage)
    local wx0 = ax_left + math.floor(win_lo * ax_w)
    local wx1 = ax_left + math.floor(win_hi * ax_w)
    if wx1 > wx0 then
        canvas.rect_filled(wx0, ax_top + 1, wx1 - wx0, ax_h - 2, theme.with_alpha(theme.accent, 36))
    end

    if mode == "empty" then
        axis.draw_x(ax_left, ax_top + ax_h, ax_w, 0, 1, { empty = true, label = "Domain" })
        axis.draw_y(ax_left, ax_top, ax_h, 0, 1, { empty = true, max_label_width = 48 })
    elseif mode == "nan" then
        local nan = 0 / 0
        axis.draw_x(ax_left, ax_top + ax_h, ax_w, nan, 1, { label = "Domain" })
        axis.draw_y(ax_left, ax_top, ax_h, 0, nan, { max_label_width = 48 })
    elseif mode == "constant" then
        axis.draw_x(ax_left, ax_top + ax_h, ax_w, 3.25, 3.25, { label = "Constant Domain" })
        axis.draw_y(ax_left, ax_top, ax_h, 3.25, 3.25, { max_label_width = 48 })
        canvas.line(ax_left, ax_top + ax_h * 0.5, ax_left + ax_w, ax_top + ax_h * 0.5, theme.accent, 1.5)
    else
        axis.draw_x(ax_left, ax_top + ax_h, ax_w, -1e9, 1e9, {
            truncated = true,
            max_ticks = 4,
            label = string.format("Wide Range (%d bins)", buckets),
        })
        axis.draw_y(ax_left, ax_top, ax_h, -1e6, 1e6, { max_ticks = 4, max_label_width = 48 })
    end

    -- 3. Bottom-left card: horizontal & vertical colorbars
    canvas.rect_filled(pad, bot_y, col_w, bot_h, theme.deep)
    canvas.rect(pad, bot_y, col_w, bot_h, theme.rule_faint, theme.rule_width)
    local cb_pad = pad
    local cb_ix = pad + cb_pad
    local cb_iw = math.max(40, col_w - 2 * cb_pad)
    local cb_h_top = math.floor((bot_h - 3 * cb_pad) * 0.44)
    local cb_y2 = bot_y + cb_pad + cb_h_top + cb_pad
    local cb_h_bot = math.max(40, bot_h - 3 * cb_pad - cb_h_top)

    if mode == "empty" then
        colorbar.draw(cb_ix, bot_y + cb_pad, cb_iw, cb_h_top, "viridis", 0, 1, {
            orientation = "horizontal",
            empty = true,
            label = "Horizontal Colorbar",
        })
        colorbar.draw(cb_ix, cb_y2, cb_iw, cb_h_bot, "magma", 0, 1, {
            orientation = "vertical",
            empty = true,
            label = "Vertical",
        })
    elseif mode == "nan" then
        local nan = 0 / 0
        colorbar.draw(cb_ix, bot_y + cb_pad, cb_iw, cb_h_top, "plasma", nan, nan, {
            orientation = "horizontal",
            label = "Horizontal Colorbar",
        })
        colorbar.draw(cb_ix, cb_y2, cb_iw, cb_h_bot, "rdbu", -1.0, 1.0, {
            orientation = "vertical",
            has_nan = true,
            label = "Partial NaN",
        })
    elseif mode == "constant" then
        colorbar.draw(cb_ix, bot_y + cb_pad, cb_iw, cb_h_top, "magma", 3.25, 3.25, {
            orientation = "horizontal",
            label = "Constant Scale",
        })
        colorbar.draw(cb_ix, cb_y2, cb_iw, cb_h_bot, "viridis", 3.25, 3.25, {
            orientation = "vertical",
            label = "Midpoint",
        })
    else
        colorbar.draw(cb_ix, bot_y + cb_pad, cb_iw, cb_h_top, "turbo", -1e6, 1e6, {
            orientation = "horizontal",
            truncated = true,
            label = "Oversized Scale",
        })
        colorbar.draw(cb_ix, cb_y2, cb_iw, cb_h_bot, "viridis", 0.0, 1e9, {
            orientation = "vertical",
            truncated = true,
            label = "Clipped",
        })
    end

    -- 4. Top-right card: class_bars.draw
    local scores_tensor = sources.tensor("scores")
    local bar_labels = { "Class 0", "Class 1", "Class 2", "Class 3", "Class 4", "Class 5" }
    if mode == "empty" then
        class_bars.draw(right_x, grid_y, col_w, top_h, scores_tensor, {
            title = "Class Scores",
            labels = bar_labels,
        })
    elseif mode == "nan" then
        class_bars.draw(right_x, grid_y, col_w, top_h, scores_tensor, {
            title = "Class Scores",
            labels = bar_labels,
            true_class = 2,
            pred_class = 2,
            retained = retained,
        })
    elseif mode == "constant" then
        class_bars.draw(right_x, grid_y, col_w, top_h, scores_tensor, {
            title = "Class Scores",
            labels = bar_labels,
            true_class = 1,
        })
    else
        class_bars.draw(right_x, grid_y, col_w, top_h, scores_tensor, {
            title = "Class Scores",
            max_bars = 6,
            true_class = 17,
            pred_class = 17,
        })
    end

    -- 5. Bottom-right card: tensor_view.draw with integrated colorbar
    local grid_tensor = sources.tensor("tensor")
    local tv_cmap = if mode == "constant" then "magma" elseif mode == "nan" then "plasma" else "viridis"
    tensor_view.draw("fixture_tensor", right_x, bot_y, col_w, bot_h, grid_tensor, {
        title = "Tensor View",
        colormap = tv_cmap,
        colorbar = true,
        show_caption = true,
    })

    canvas.finish()
end

return {
    draw = draw,
}
