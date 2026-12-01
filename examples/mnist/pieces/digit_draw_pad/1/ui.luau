--!strict

local MNIST_MEAN = 0.1307
local MNIST_STD = 0.3081

local pixels: { number } = table.create(784, 0.0)
local normalized: { number } = table.create(784, -MNIST_MEAN / MNIST_STD)
local img_data: TensorData = {
    shape = { 28, 28 },
    dtype = "f32",
    values = pixels,
}

local tool_mode = 1
local brush_radius = 1.95
local is_stroke = false
local prev_gx = 0.0
local prev_gy = 0.0
local eval_count = 0
local adopted_initial = false
local awaiting_own_eval = false
local last_seen_sig = ""
local idle_time = 0.0

local function submit_eval(): ()
    for i = 1, 784 do
        normalized[i] = (pixels[i] - MNIST_MEAN) / MNIST_STD
    end
    cmd.run("run.eval", { shape = { 1, 1, 28, 28 }, values = normalized })
    eval_count += 1
    adopted_initial = true
    awaiting_own_eval = true
    idle_time = 0.0
end

local function clear_pixels(): ()
    for i = 1, 784 do
        pixels[i] = 0.0
    end
end

local function paint_dab(gx: number, gy: number, radius: number, erase: boolean): boolean
    local changed = false
    local r2 = radius * radius
    local inv_r2 = 1.0 / r2
    local r_ceil = math.ceil(radius + 0.5)
    local x0 = math.max(0, math.floor(gx - r_ceil))
    local x1 = math.min(27, math.ceil(gx + r_ceil))
    local y0 = math.max(0, math.floor(gy - r_ceil))
    local y1 = math.min(27, math.ceil(gy + r_ceil))
    for py = y0, y1 do
        local dy = (py + 0.5) - gy
        local row_off = py * 28
        for px = x0, x1 do
            local dx = (px + 0.5) - gx
            local d2 = dx * dx + dy * dy
            if d2 < r2 then
                local t = 1.0 - d2 * inv_r2
                local falloff = t * t * (3.0 - 2.0 * t)
                local idx = row_off + px + 1
                local cur = pixels[idx]
                local nxt = cur
                if erase then
                    nxt = math.max(0.0, cur - falloff * 0.92)
                else
                    local strength = math.min(1.0, falloff * 1.18)
                    if strength > cur then
                        nxt = strength
                    end
                end
                if math.abs(nxt - cur) > 1e-4 then
                    pixels[idx] = nxt
                    changed = true
                end
            end
        end
    end
    return changed
end

local function paint_segment(x0: number, y0: number, x1: number, y1: number, radius: number, erase: boolean): boolean
    local dx = x1 - x0
    local dy = y1 - y0
    local dist = math.sqrt(dx * dx + dy * dy)
    local steps = math.max(1, math.ceil(dist / 0.35))
    local changed = false
    for s = 0, steps do
        local f = s / steps
        if paint_dab(x0 + dx * f, y0 + dy * f, radius, erase) then
            changed = true
        end
    end
    return changed
end

local function stroke_polyline(pts: { { number } }, radius: number): ()
    for i = 1, #pts - 1 do
        local a = pts[i]
        local b = pts[i + 1]
        paint_segment(a[1], a[2], b[1], b[2], radius, false)
    end
end

local function stroke_arc(cx: number, cy: number, rx: number, ry: number, a0: number, a1: number, segs: number, radius: number): ()
    local prev_x = cx + math.cos(a0) * rx
    local prev_y = cy + math.sin(a0) * ry
    for i = 1, segs do
        local a = a0 + (a1 - a0) * (i / segs)
        local nx = cx + math.cos(a) * rx
        local ny = cy + math.sin(a) * ry
        paint_segment(prev_x, prev_y, nx, ny, radius, false)
        prev_x = nx
        prev_y = ny
    end
end

local function stamp_digit_strokes(digit: number): ()
    clear_pixels()
    local r = 2.05
    if digit == 0 then
        stroke_arc(14.0, 14.0, 5.8, 8.2, 0.0, math.pi * 2.0, 28, r)
    elseif digit == 1 then
        stroke_polyline({ { 11.5, 7.5 }, { 14.5, 5.0 }, { 14.0, 23.0 } }, r)
    elseif digit == 2 then
        stroke_arc(14.0, 9.5, 5.5, 4.5, math.pi * 1.12, math.pi * 2.08, 16, r)
        stroke_polyline({ { 19.3, 10.5 }, { 15.0, 16.5 }, { 8.5, 22.5 }, { 20.5, 22.5 } }, r)
    elseif digit == 3 then
        stroke_arc(13.5, 9.2, 5.2, 4.2, -math.pi * 0.85, math.pi * 0.52, 16, r)
        stroke_arc(13.5, 18.2, 5.6, 4.8, -math.pi * 0.52, math.pi * 0.85, 16, r)
    elseif digit == 4 then
        stroke_polyline({ { 17.0, 5.5 }, { 8.5, 16.0 }, { 20.5, 16.0 } }, r)
        stroke_polyline({ { 17.0, 5.5 }, { 17.0, 23.0 } }, r)
    elseif digit == 5 then
        stroke_polyline({ { 19.5, 5.5 }, { 10.5, 5.5 }, { 9.5, 13.0 }, { 14.0, 12.2 } }, r)
        stroke_arc(13.8, 17.5, 5.8, 5.2, -math.pi * 0.45, math.pi * 0.85, 18, r)
    elseif digit == 6 then
        stroke_arc(14.8, 13.5, 6.2, 8.2, -math.pi * 0.35, -math.pi * 1.15, 14, r)
        stroke_arc(13.8, 17.8, 5.2, 4.9, 0.0, math.pi * 2.0, 22, r)
    elseif digit == 7 then
        stroke_polyline({ { 8.0, 6.0 }, { 20.5, 6.0 }, { 12.5, 23.0 } }, r)
    elseif digit == 8 then
        stroke_arc(14.0, 9.5, 4.8, 4.2, 0.0, math.pi * 2.0, 20, r)
        stroke_arc(14.0, 18.2, 5.6, 4.9, 0.0, math.pi * 2.0, 22, r)
    elseif digit == 9 then
        stroke_arc(13.8, 10.0, 5.2, 4.6, 0.0, math.pi * 2.0, 22, r)
        stroke_polyline({ { 19.0, 10.2 }, { 16.5, 23.0 } }, r)
    end
    submit_eval()
end

local function center_mass(): ()
    local sum_w = 0.0
    local sum_x = 0.0
    local sum_y = 0.0
    for y = 0, 27 do
        local row_off = y * 28
        for x = 0, 27 do
            local v = pixels[row_off + x + 1]
            if v > 0.01 then
                sum_w += v
                sum_x += v * x
                sum_y += v * y
            end
        end
    end
    if sum_w < 1e-3 then
        return
    end
    local dx = math.floor(13.5 - (sum_x / sum_w) + 0.5)
    local dy = math.floor(13.5 - (sum_y / sum_w) + 0.5)
    if dx == 0 and dy == 0 then
        return
    end
    local shifted: { number } = table.create(784, 0.0)
    for y = 0, 27 do
        local sy = y - dy
        if sy >= 0 and sy <= 27 then
            for x = 0, 27 do
                local sx = x - dx
                if sx >= 0 and sx <= 27 then
                    shifted[y * 28 + x + 1] = pixels[sy * 28 + sx + 1]
                end
            end
        end
    end
    for i = 1, 784 do
        pixels[i] = shifted[i]
    end
    submit_eval()
end

local function compute_sig(vals: { number }): string
    if #vals < 784 then
        return ""
    end
    return string.format(
        "%.4f|%.4f|%.4f|%.4f|%.4f|%.4f|%.4f|%.4f",
        vals[1],
        vals[155],
        vals[323],
        vals[406],
        vals[463],
        vals[547],
        vals[631],
        vals[784]
    )
end

local function adopt_input(vals: { number }): ()
    if #vals < 784 then
        return
    end
    for i = 1, 784 do
        pixels[i] = math.clamp(vals[i] * MNIST_STD + MNIST_MEAN, 0.0, 1.0)
    end
end

return {
    draw = function(ctx: UiContext): ()
        idle_time += (ctx.dt or 0.016)

        local stamp_raw = state.get("stamp_digit")
        if type(stamp_raw) == "number" and stamp_raw >= 0 and stamp_raw <= 9 then
            local d = math.floor(stamp_raw + 0.5)
            state.set("stamp_digit", -1)
            stamp_digit_strokes(d)
        end

        local ev_in = sources.tensor("eval_input")
        if ev_in and ev_in.values and #ev_in.values >= 784 then
            local sig = compute_sig(ev_in.values)
            if not adopted_initial and eval_count == 0 and not is_stroke then
                adopt_input(ev_in.values)
                last_seen_sig = sig
                adopted_initial = true
            elseif sig ~= last_seen_sig then
                last_seen_sig = sig
                if awaiting_own_eval then
                    awaiting_own_eval = false
                elseif not is_stroke and idle_time > 0.45 then
                    adopt_input(ev_in.values)
                end
            end
        end

        local probs_t = sources.tensor("eval_probs")
        local has_probs = probs_t ~= nil and probs_t.values ~= nil and #probs_t.values >= 10
        local top_digit = -1
        local top_prob = 0.0
        local second_prob = 0.0
        if has_probs and probs_t then
            local pv = probs_t.values
            for d = 0, 9 do
                local p = pv[d + 1] or 0.0
                if p > top_prob then
                    second_prob = top_prob
                    top_prob = p
                    top_digit = d
                elseif p > second_prob then
                    second_prob = p
                end
            end
        end

        local avail_w, avail_h = ui.avail_size()
        local w = math.max(120, math.floor(avail_w))
        local h = math.max(240, math.floor(avail_h))

        local banner_h = 46
        canvas.begin("pred_banner", w, banner_h)
        canvas.rect_filled(0, 0, w, banner_h, theme.plate)
        canvas.rect(0, 0, w, banner_h, theme.rule, 1.0)
        if has_probs and top_digit >= 0 then
            canvas.circle_filled(12, 23, 4.0, theme.status_run)
            canvas.text(24, 14, "PREDICTION", theme.secondary, { size = theme.small_size, align_y = 0.5 })
            canvas.text(24, 33, string.format("margin +%.1f%%", (top_prob - second_prob) * 100.0), theme.faint, { mono = true, size = theme.small_size, align_y = 0.5 })
            canvas.text(w - 94, 23, string.format("%d", top_digit), theme.accent, { mono = true, size = 28, align_x = 1.0, align_y = 0.5 })
            canvas.text(w - 10, 23, string.format("%5.1f%%", top_prob * 100.0), theme.text, { mono = true, size = 18, align_x = 1.0, align_y = 0.5 })
        else
            canvas.circle_filled(12, 23, 4.0, theme.status_wait)
            canvas.text(24, 23, "Awaiting eval", theme.secondary, { align_y = 0.5 })
        end
        canvas.finish()

        ui.spacing()

        local reserved_below = 296
        local pad_size = math.clamp(math.min(w, h - banner_h - reserved_below), 140, 326)
        local pad_x_offset = math.max(0, math.floor((w - pad_size) * 0.5))
        if pad_x_offset > 0 then
            ui.dummy(pad_x_offset, 1)
            ui.same_line(0, 0)
        end

        local inp = canvas.begin("digit_pad", pad_size, pad_size)
        local lp = canvas.local_pointer()
        local left_down = lp.down or lp.pressed or lp.dragging
        local right_down = inp.buttons_down.right
        local active_btn = left_down or right_down
        local erase_now = right_down or (tool_mode == 2)

        if active_btn and (is_stroke or lp.hovered) then
            local gx = math.clamp(lp.x * 28.0 / pad_size, 0.0, 27.999)
            local gy = math.clamp(lp.y * 28.0 / pad_size, 0.0, 27.999)
            local changed = false
            if not is_stroke then
                is_stroke = true
                changed = paint_dab(gx, gy, brush_radius, erase_now)
            else
                changed = paint_segment(prev_gx, prev_gy, gx, gy, brush_radius, erase_now)
            end
            prev_gx = gx
            prev_gy = gy
            if changed then
                submit_eval()
            end
        elseif not active_btn then
            is_stroke = false
        end

        canvas.rect_filled(0, 0, pad_size, pad_size, theme.deep)
        canvas.image(0, 0, pad_size, pad_size, img_data, {
            colormap = "greys",
            min = 0.0,
            max = 1.0,
        })

        local grid_col = theme.with_alpha(theme.rule, 46)
        local cell_px = pad_size / 28.0
        for g = 4, 24, 4 do
            local pos = g * cell_px
            canvas.line(pos, 0, pos, pad_size, grid_col, 1.0)
            canvas.line(0, pos, pad_size, pos, grid_col, 1.0)
        end
        local mid = pad_size * 0.5
        local mid_col = theme.with_alpha(theme.secondary, 65)
        canvas.line(mid - 6, mid, mid + 6, mid, mid_col, 1.0)
        canvas.line(mid, mid - 6, mid, mid + 6, mid_col, 1.0)

        if lp.hovered or is_stroke then
            local br_px = brush_radius * cell_px
            local ring_col = if erase_now then theme.warning else theme.accent
            canvas.circle(lp.x, lp.y, br_px, theme.with_alpha(ring_col, 220), 1.4)
        end

        local border_col = if is_stroke then theme.accent else theme.rule
        canvas.rect(0, 0, pad_size, pad_size, border_col, if is_stroke then 1.5 else 1.0)
        canvas.finish()

        ui.spacing()

        local next_mode, mode_changed = ui.segmented("##tool", tool_mode, { "Draw", "Erase" })
        if mode_changed then
            tool_mode = next_mode
        end
        ui.same_line()
        if ui.button("Clear") then
            clear_pixels()
            submit_eval()
        end
        ui.same_line()
        if ui.button("Center") then
            center_mass()
        end

        local next_brush, brush_changed = ui.slider("Brush", brush_radius, 1.1, 3.2, { format = "%.2f px" })
        if brush_changed then
            brush_radius = next_brush
        end

        ui.text_muted("Stamps")
        local single_row = (w >= 290)
        if single_row then
            ui.same_line()
        end
        for d = 0, 9 do
            if not single_row and d == 5 then
                -- start second row cleanly aligned at left margin
            elseif d > 0 then
                ui.same_line(0, 4)
            end
            if ui.small_button(string.format("%d", d)) then
                stamp_digit_strokes(d)
            end
        end

        ui.separator()

        ui.text("Probabilities")
        ui.same_line()
        ui.text_muted(string.format("evals %d", eval_count))

        local _, rem_h = ui.avail_size()
        local bars_h = math.max(150, math.min(230, math.floor(rem_h) - 2))
        canvas.begin("probs_bars", w, bars_h)
        canvas.rect_filled(0, 0, w, bars_h, theme.ground)
        local row_h = bars_h / 10.0
        local label_w = 22
        local val_w = 54
        local bar_x = label_w
        local bar_max_w = math.max(20, w - label_w - val_w - 6)

        for d = 0, 9 do
            local ry = d * row_h
            local cy = ry + row_h * 0.5
            local p = 0.0
            if has_probs and probs_t then
                p = math.clamp(probs_t.values[d + 1] or 0.0, 0.0, 1.0)
            end
            local is_top = (d == top_digit) and has_probs

            local num_col = if is_top then theme.accent else theme.secondary
            canvas.text(4, cy, string.format("%d", d), num_col, { mono = true, size = theme.mono_size, align_y = 0.5 })

            local bh = math.max(4.0, row_h - 5.0)
            local by = cy - bh * 0.5
            canvas.rect_filled(bar_x, by, bar_max_w, bh, theme.deep)

            local fill_w = bar_max_w * p
            if fill_w > 0.5 then
                local fill_col = if is_top then theme.accent else theme.with_alpha(theme.line, 150)
                canvas.rect_filled(bar_x, by, fill_w, bh, fill_col)
            end
            canvas.rect(bar_x, by, bar_max_w, bh, theme.rule_faint, 1.0)

            local pct_col = if is_top then theme.text else theme.secondary
            canvas.text(w - 4, cy, string.format("%4.1f%%", p * 100.0), pct_col, { mono = true, size = theme.small_size, align_x = 1.0, align_y = 0.5 })
        end
        canvas.finish()
    end,
}
