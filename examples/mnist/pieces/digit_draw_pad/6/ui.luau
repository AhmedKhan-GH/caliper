--!strict

local MNIST_MEAN = 0.1307
local MNIST_STD = 0.3081
local SQUARE_SIZES = { 1, 3, 5, 6 }
local PRESENTERS: { [string]: string } = {
    conv_layers = "conv_layer_maps@3",
    pool_inspector = "pool_and_channel_detail@3",
    dense_layers = "dense_layer_response@3",
    evidence = "stroke_evidence@3",
}

local pixels: { number } = table.create(784, 0.0)
local normalized = buffer.create(784 * 4)
local stroke_pixels = table.clone(pixels)
local img_data: TensorData = {
    shape = { 28, 28 },
    dtype = "f32",
    values = pixels,
}

local tool_mode = 1
local brush_radius = 1.95
local eval_count = 0
local was_held = false
local live_pixels = table.create(784, 0.0)
local run: string? = nil
local accepted_id: string? = nil
local accepted_scores: { number }? = nil
local pending_id: string? = nil
local input_epoch = 0
local pending_epoch = 0
local pending_size = 6
local requested_size = 6
local size_dirty = false
local queued = false
local retry_queued = false
local pending_retry = false
local refused = false
local READ_ONLY = "Read-only view: model evaluation is unavailable."

local function invalidate(): ()
    accepted_id, accepted_scores = nil, nil
    retry_queued, refused = false, false
    input_epoch += 1
end

local function canvas_is_empty(): boolean
    for i = 1, 784 do
        if pixels[i] > 0.0 then return false end
    end
    return true
end

local function center_offset(): (number, number)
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
        return 0, 0
    end
    local dx = math.floor(13.5 - (sum_x / sum_w) + 0.5)
    local dy = math.floor(13.5 - (sum_y / sum_w) + 0.5)
    return dx, dy
end

local centered = table.create(784, 0.0)

local function normalize_ink(center_pad: boolean): ()
    local dx, dy = center_offset()
    for y = 0, 27 do
        for x = 0, 27 do
            local sx, sy = x - dx, y - dy
            local index = y * 28 + x + 1
            local v = if sx >= 0 and sx < 28 and sy >= 0 and sy < 28 then pixels[sy * 28 + sx + 1] else 0
            if center_pad then
                centered[index] = v
            else
                buffer.writef32(normalized, (index - 1) * 4, (v - MNIST_MEAN) / MNIST_STD)
            end
        end
    end
    if center_pad then table.move(centered, 1, 784, 1, pixels) end
end

local function queue_eval(center_pad: boolean?): ()
    if canvas_is_empty() then
        invalidate()
        queued = false
        return
    end
    if center_pad then normalize_ink(true) end
    queued = true
    retry_queued, refused = false, false
end

local function dispatch(): ()
    normalize_ink(false)
    pending_id = cmd.run("run.eval", {
        shape = { 1, 1, 28, 28 }, values = normalized,
        expand = { occlude = { size = requested_size, stride = 1, fill = 0 } },
    })
    queued = false
    if pending_id then
        pending_epoch = input_epoch
        pending_size = requested_size
        pending_retry = retry_queued
        eval_count += 1
    end
    retry_queued = false
end

local function reply_presented(ctx: UiContext): boolean
    local visible = ctx.props and ctx.props.visible_ui_pieces
    if not accepted_id or not visible or not state_typed.bool("draw_barrier_enabled", false) then return true end
    for panel, piece in PRESENTERS do
        if visible[panel] == piece and state_typed.str("draw_presented_" .. panel, "") ~= accepted_id then
            return false
        end
    end
    return true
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
    -- A stamp starts a new input epoch while keeping the previous accepted result visible until its reply arrives.
    input_epoch += 1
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
    queue_eval(true)
end

-- The classification row contains the model step, the normalized input, and ten scores.
local function result_scores(result: TensorData?): { number }?
    if not result or result.truncated or #result.shape ~= 2 or result.shape[1] ~= 1
        or result.shape[2] ~= 795 or #result.values ~= 795 then return nil end
    local scores = table.create(10, 0)
    for c = 1, 10 do
        local prob = result.values[785 + c]
        if prob ~= prob or prob < 0 or prob > 1 then return nil end
        scores[c] = prob
    end
    return scores
end

local function show_ink(result: TensorData?): ()
    if not result then return end
    for i = 1, 784 do
        pixels[i] = math.clamp(result.values[i + 1] * MNIST_STD + MNIST_MEAN, 0.0, 1.0)
    end
end

local function begin_live_edit(): ()
    if was_held then
        cursor.follow()
        table.move(live_pixels, 1, 784, 1, pixels)
        was_held = false
        if size_dirty and not canvas_is_empty() then queue_eval() end
        size_dirty = false
    end
end

return {
    draw = function(ctx: UiContext): ()
        local can_eval = ctx.can_evaluate
        if ctx.run ~= run then
            invalidate()
            eval_count = 0
            pending_id, queued, size_dirty = nil, false, false
            clear_pixels()
            table.move(pixels, 1, 784, 1, live_pixels)
            was_held = false
            run = ctx.run
        end
        local result = sources.tensor("eval_result")
        local reply_id = sources.evaluation_id("eval_result")
        local scored = result_scores(result)
        local size = state_typed.int("square_size", 6, 1, 6)
        if not table.find(SQUARE_SIZES, size) then size = 6 end
        local held = not cursor.get().live
        if size ~= requested_size then
            requested_size = size
            if held or was_held then
                size_dirty = true
            elseif can_eval and not canvas_is_empty() then
                queue_eval()
            end
        end
        local occlusion = sources.tensor("eval_reply")
        local occlusion_id = sources.evaluation_id("eval_reply")
        local side = 29 - pending_size
        local complete = occlusion and not occlusion.truncated and #occlusion.shape == 2
            and occlusion.shape[1] == 1 + side * side and occlusion.shape[2] == 12
            and #occlusion.values == (1 + side * side) * 12
        if held ~= was_held then
            if held then
                table.move(pixels, 1, 784, 1, live_pixels)
            else
                table.move(live_pixels, 1, 784, 1, pixels)
                if size_dirty and can_eval and not canvas_is_empty() then queue_eval() end
                size_dirty = false
            end
            was_held = held
        end
        if held or not can_eval then
            if scored then show_ink(result) else clear_pixels() end
        end

        local stamp = state_typed.int("stamp_digit", -1, -1, 9)
        if stamp >= 0 and can_eval then
            state.set("stamp_digit", -1)
            begin_live_edit()
            stamp_digit_strokes(stamp)
        end

        local avail_w, avail_h = ui.avail_size()
        local w = math.max(120, math.floor(avail_w))
        local h = math.max(240, math.floor(avail_h))
        local banner_h = 46
        local pad_size = math.clamp(math.min(w, h - banner_h - 250), 140, 326)
        local pad_x_offset = math.max(0, math.floor((w - pad_size) * 0.5))

        -- Reserve the original layout. Process the controls and ink before painting the result.
        local banner_x, banner_y = ui.cursor_pos()
        ui.dummy(w, banner_h)
        if not can_eval and scored then ui.dummy(w, ui.text_line_height()) end
        ui.spacing()
        local pad_x, pad_y = ui.cursor_pos()
        ui.dummy(pad_size, pad_size)
        ui.spacing()
        local next_mode, mode_changed = ui.segmented("##tool", tool_mode, { "Draw", "Erase" })
        if mode_changed then
            tool_mode = next_mode
        end
        ui.same_line()
        if ui.button("Clear") and can_eval then
            begin_live_edit()
            clear_pixels()
            queue_eval()
        end
        ui.same_line()
        if ui.button("Center") and can_eval then
            begin_live_edit()
            queue_eval(true)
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
                ui.same_line(0, theme.space_1)
            end
            if ui.small_button(string.format("%d", d)) and can_eval then
                begin_live_edit()
                stamp_digit_strokes(d)
            end
        end

        local bars_x, bars_y = ui.cursor_pos()
        ui.set_cursor_pos(pad_x + pad_x_offset, pad_y)
        canvas.begin("digit_pad", pad_size, pad_size)
        local lp = canvas.local_pointer()
        local x, y, stroke = canvas.drag("ink", lp.x, lp.y, {
            radius = 0, min_x = 0, min_y = 0, max_x = pad_size, max_y = pad_size,
        })
        local ex, ey, erase = canvas.drag("eraser", lp.x, lp.y, {
            button = "right", radius = 0, min_x = 0, min_y = 0, max_x = pad_size, max_y = pad_size,
        })
        local gesture = if erase.active or erase.released or erase.cancelled then erase else stroke
        local erase_now = erase.active or erase.released or tool_mode == 2
        if erase.active or erase.released then x, y = ex, ey end
        local is_stroke = gesture.active or gesture.released
        if can_eval and gesture.started then
            begin_live_edit()
            table.move(pixels, 1, 784, 1, stroke_pixels)
        end
        if can_eval and gesture.cancelled then
            table.move(stroke_pixels, 1, 784, 1, pixels)
            input_epoch += 1
            queue_eval()
        end
        if can_eval and is_stroke then
            local scale = 28 / pad_size
            local changed = if gesture.started
                then paint_dab(x * scale, y * scale, brush_radius, erase_now)
                else paint_segment((x - gesture.dx) * scale, (y - gesture.dy) * scale,
                    x * scale, y * scale, brush_radius, erase_now)
            if changed then queue_eval() end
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

        if can_eval and not was_held then
            if pending_id and reply_id == pending_id and occlusion_id == pending_id and scored and complete then
                if pending_epoch == input_epoch and not canvas_is_empty() then
                    accepted_id, accepted_scores = pending_id, scored
                end
                pending_id = nil
            elseif pending_id and ctx.failed_evaluation == pending_id then
                pending_id = nil
                if not queued and pending_epoch == input_epoch and not canvas_is_empty() then
                    -- Keep the final ink for a retry after a terminal failure. A second refusal needs new ink.
                    if pending_retry then
                        refused = true
                    else
                        queued, retry_queued = true, true
                    end
                end
            end
            if not pending_id and queued and reply_presented(ctx) then dispatch() end
        end
        local replay = was_held or not can_eval
        local probs = if replay then scored else accepted_scores
        local updating = not replay and probs ~= nil and (pending_id ~= nil or queued)
        local status = if updating then "Updating" elseif not replay and refused then "Update failed" else nil
        if can_eval then
            local visible_id = if was_held then reply_id else accepted_id
            if state_typed.str("draw_evaluation", "") ~= (visible_id or "") then
                state.set("draw_evaluation", visible_id or "")
            end
            if state_typed.bool("draw_updating", false) ~= updating then state.set("draw_updating", updating) end
        end
        local top_digit = -1
        local top_prob = 0.0
        local second_prob = 0.0
        if probs then
            for d = 0, 9 do
                local p = probs[d + 1]
                if p > top_prob then
                    second_prob = top_prob
                    top_prob = p
                    top_digit = d
                elseif p > second_prob then
                    second_prob = p
                end
            end
        end

        ui.set_cursor_pos(banner_x, banner_y)
        canvas.begin("pred_banner", w, banner_h)
        canvas.rect_filled(0, 0, w, banner_h, theme.plate)
        canvas.rect(0, 0, w, banner_h, theme.rule, 1.0)
        if probs and top_digit >= 0 then
            canvas.circle_filled(12, 23, 4.0, theme.status_run)
            canvas.text(24, 14, "PREDICTION", theme.secondary, { size = theme.small_size, align_y = 0.5 })
            local pred_w = canvas.text_size("PREDICTION", { size = theme.small_size })
            local top_left_w = pred_w
            if status then
                local upd_w = canvas.text_size(status, { size = theme.small_size })
                canvas.text(24 + pred_w + theme.space_2, 14, status, theme.secondary, { size = theme.small_size, align_y = 0.5 })
                top_left_w = pred_w + theme.space_2 + upd_w
            end
            local margin_text = string.format("margin +%.1f%%", (top_prob - second_prob) * 100.0)
            canvas.text(24, 33, margin_text, theme.faint, { mono = true, size = theme.small_size, align_y = 0.5 })
            -- The digit and the percentage keep their place right of the margin text at every width: they shrink
            -- together if the measured widths do not fit.
            local digit_text = string.format("%d", top_digit)
            local pct_text = string.format("%5.1f%%", top_prob * 100.0)
            local margin_w = canvas.text_size(margin_text, { mono = true, size = theme.small_size })
            local left_w = math.max(margin_w, top_left_w)
            local room = math.max(24, w - 24 - left_w - 8 - 10)
            local digit_w = canvas.text_size(digit_text, { mono = true, size = 28 })
            local pct_w = canvas.text_size(pct_text, { mono = true, size = 18 })
            local scale = math.min(1.0, room / (digit_w + 8 + pct_w))
            local digit_size = math.max(10, math.floor(28 * scale))
            local pct_size = math.max(10, math.floor(18 * scale))
            local pct_right = w - 10
            local digit_right = pct_right - canvas.text_size(pct_text, { mono = true, size = pct_size }) - 8
            canvas.text(digit_right, 23, digit_text, theme.accent, { mono = true, size = digit_size, align_x = 1.0, align_y = 0.5 })
            canvas.text(pct_right, 23, pct_text, theme.text, { mono = true, size = pct_size, align_x = 1.0, align_y = 0.5 })
        elseif can_eval then
            canvas.circle_filled(12, 23, 4.0, theme.status_wait)
            canvas.text(24, 23, status or "Awaiting eval", theme.secondary, { align_y = 0.5 })
        end
        canvas.finish()
        if not can_eval and probs then ui.text_muted(READ_ONLY) end

        ui.set_cursor_pos(bars_x, bars_y)
        ui.separator()

        ui.text("Probabilities")
        ui.same_line()
        ui.text_muted(string.format("evals %d", eval_count))

        local _, rem_h = ui.avail_size()
        local bars_h = math.max(32, math.floor(rem_h) - 2)
        if probs then
            canvas.begin("probs_bars", w, bars_h)
            local digit_width = canvas.text_size("8", { size = theme.small_size })
            class_bars.draw(0, 0, w, bars_h, probs, { index_base = 0, pred_class = top_digit, orientation = "vertical", max_bars = 10, min_bar_width = digit_width + theme.space_1 })
            canvas.finish()
        elseif not can_eval then
            ui.text_muted(READ_ONLY)
        else
            ui.progress_bar(0, "Waiting for probabilities")
        end
    end,
}
