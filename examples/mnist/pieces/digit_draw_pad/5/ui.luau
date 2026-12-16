--!strict

local MNIST_MEAN = 0.1307
local MNIST_STD = 0.3081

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
local queued = false
local age, retry = 0.0, 1.0
local raw = buffer.create(784 * 4)
local gesture_number = 0
local epoch: number? = nil
local dragging = false
local READ_ONLY = "Read-only view: model evaluation is unavailable."
local NO_RESULT = "No result at this step"

local function invalidate(): ()
    accepted_id, accepted_scores = nil, nil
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

local function normalize_ink(center_pad: boolean?): boolean
    if canvas_is_empty() then return false end
    local dx, dy = center_offset()
    for y = 0, 27 do
        for x = 0, 27 do
            local sx, sy = x - dx, y - dy
            local index = y * 28 + x + 1
            local v = if sx >= 0 and sx < 28 and sy >= 0 and sy < 28 then pixels[sy * 28 + sx + 1] else 0
            centered[index] = v
            buffer.writef32(normalized, (index - 1) * 4, (v - MNIST_MEAN) / MNIST_STD)
        end
    end
    if center_pad then table.move(centered, 1, 784, 1, pixels) end
    return true
end

local function queue_eval(center_pad: boolean?): ()
    queued = normalize_ink(center_pad)
    if not queued then invalidate() end
end

local function dispatch(): ()
    pending_id = cmd.run("run.eval", { shape = { 1, 1, 28, 28 }, values = normalized })
    queued = false
    age = 0.0
    if pending_id then eval_count += 1 end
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
    end
end

return {
    draw = function(ctx: UiContext): ()
        local can_eval = ctx.can_evaluate
        local pen = ctx.props and ctx.props.stroke
        if ctx.run ~= run then
            invalidate()
            eval_count = 0
            pending_id, queued = nil, false
            clear_pixels()
            table.move(pixels, 1, 784, 1, live_pixels)
            was_held = false
            dragging, epoch = false, nil
            run = ctx.run
        end
        local result = sources.tensor("eval_result")
        local reply_id = sources.evaluation_id("eval_result")
        local scored = result_scores(result)
        local held = not cursor.get().live
        if pen then
            table.move(pen.pixels, 1, 784, 1, pixels)
            if epoch ~= pen.epoch then
                dragging = false
                epoch = pen.epoch
            end
        else
            if held ~= was_held then
                if held then
                    table.move(pixels, 1, 784, 1, live_pixels)
                else
                    table.move(live_pixels, 1, 784, 1, pixels)
                end
                was_held = held
            end
            if held or not can_eval then
                if scored then show_ink(result) else clear_pixels() end
            end
        end

        local action: string? = nil
        local edit_gesture = 0
        local center_edit = false
        local function finish_button(label: string, center: boolean?): ()
            if pen then
                action, edit_gesture, center_edit = label, 0, center == true
                dragging = false
            else
                if label == "stamp" then invalidate() end
                queue_eval(center)
            end
        end
        local function stamp_ink(digit: number): ()
            if not pen then begin_live_edit() end
            stamp_digit_strokes(digit)
            finish_button("stamp", true)
        end

        local stamp = state_typed.int("stamp_digit", -1, -1, 9)
        if stamp >= 0 and can_eval then
            state.set("stamp_digit", -1)
            stamp_ink(stamp)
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
            if not pen then begin_live_edit() end
            clear_pixels()
            finish_button("clear")
        end
        ui.same_line()
        if ui.button("Center") and can_eval then
            if not pen then begin_live_edit() end
            finish_button("center", true)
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
                stamp_ink(d)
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
        local scale = 28 / pad_size
        if can_eval and gesture.started then
            if pen then
                gesture_number += 1
                dragging = true
            else
                begin_live_edit()
            end
            table.move(pixels, 1, 784, 1, stroke_pixels)
        end
        local use_gesture = can_eval and (not pen or dragging)
        local is_stroke = (gesture.active or gesture.released) and (not pen or use_gesture)
        if use_gesture and gesture.cancelled then
            table.move(stroke_pixels, 1, 784, 1, pixels)
            if pen then
                action, edit_gesture, center_edit = "cancel", gesture_number, false
                dragging = false
            else
                queue_eval()
            end
        end
        if use_gesture and is_stroke then
            local changed = false
            if gesture.started then
                changed = paint_dab(x * scale, y * scale, brush_radius, erase_now)
            elseif not pen or gesture.dx ~= 0 or gesture.dy ~= 0 then
                changed = paint_segment((x - gesture.dx) * scale, (y - gesture.dy) * scale,
                    x * scale, y * scale, brush_radius, erase_now)
            end
            if pen then
                if gesture.released or changed then
                    action, edit_gesture, center_edit = if gesture.released then "release" else "ink", gesture_number, false
                end
                if gesture.released then dragging = false end
            elseif changed then
                queue_eval()
            end
        end
        if pen and can_eval then
            local has_input = (action ~= nil or (not held and pen.request_full == true)) and normalize_ink(center_edit)
            if action then
                for i = 1, 784 do buffer.writef32(raw, (i - 1) * 4, pixels[i]) end
                cmd.run("stroke.edit", { revision = pen.revision + 1, gesture = edit_gesture, action = action, raw = raw })
                if held then cursor.follow() end
            end
            if not held and has_input then
                if cmd.run("run.eval", { shape = { 1, 1, 28, 28 }, values = normalized }) then eval_count += 1 end
            end
        end
        local cell_px = pad_size / 28.0
        if pen and can_eval and (not held or action) then
            canvas.rect_filled(0, 0, pad_size, pad_size, theme.colormap("greys", 0.0))
            for i = 1, 784 do
                local v = pixels[i]
                if v > 0.0 then
                    local px = ((i - 1) % 28) * cell_px
                    local py = math.floor((i - 1) / 28) * cell_px
                    canvas.rect_filled(px, py, cell_px, cell_px, theme.colormap("greys", v))
                end
            end
        else
            if pen then
                if scored then show_ink(result) else clear_pixels() end
            end
            canvas.rect_filled(0, 0, pad_size, pad_size, theme.deep)
            canvas.image(0, 0, pad_size, pad_size, img_data, {
                colormap = "greys",
                min = 0.0,
                max = 1.0,
            })
        end

        local grid_col = theme.with_alpha(theme.rule, 46)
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

        if not pen and can_eval and not was_held then
            if pending_id and reply_id == pending_id and scored then
                if not queued and not canvas_is_empty() then
                    accepted_id, accepted_scores = pending_id, scored
                end
                pending_id = nil
                retry = 1.0
            elseif pending_id then
                age += ctx.dt
                if age >= retry then
                    pending_id = nil
                    queued = not canvas_is_empty()
                    retry = math.min(30.0, retry * 2.0)
                end
            end
            if not pending_id and queued then dispatch() end
        end
        local replay = was_held or not can_eval
        local probs = if pen or replay then scored else accepted_scores
        local updating = probs ~= nil and (if pen then pen.updating else not replay and (pending_id ~= nil or queued))
        local missing = pen and pen.missing
        if not pen and can_eval then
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
            if missing or updating then
                local status = if missing then "Previous" else "Updating"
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
        elseif missing or can_eval then
            canvas.circle_filled(12, 23, 4.0, theme.status_wait)
            canvas.text(24, 23, if missing then NO_RESULT else "Awaiting eval", theme.secondary, { align_y = 0.5 })
        end
        if pen and updating then canvas.rect_filled(1, banner_h - 3, w - 2, 2, theme.status_wait) end
        canvas.finish()
        if not can_eval and probs then ui.text_muted(READ_ONLY) end

        ui.set_cursor_pos(bars_x, bars_y)
        ui.separator()

        ui.text("Probabilities")
        ui.same_line()
        local step = if pen and probs then sources.tensor_step("eval_result") else nil
        ui.text_muted(if step then string.format("evals %d   Step %d", eval_count, step) else string.format("evals %d", eval_count))
        if missing and probs then ui.text_muted(NO_RESULT) end

        local _, rem_h = ui.avail_size()
        local bars_h = math.max(32, math.floor(rem_h) - 2)
        if probs then
            canvas.begin("probs_bars", w, bars_h)
            local digit_width = canvas.text_size("8", { size = theme.small_size })
            class_bars.draw(0, 0, w, bars_h, probs, { index_base = 0, pred_class = top_digit, orientation = "vertical", max_bars = 10, min_bar_width = digit_width + theme.space_1 })
            canvas.finish()
        elseif not can_eval then
            ui.text_muted(READ_ONLY)
        elseif not missing then
            ui.progress_bar(0, "Waiting for probabilities")
        end
    end,
}
