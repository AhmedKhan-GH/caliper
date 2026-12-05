--!strict

type EvalResult = {
    request_id: number,
    step: number,
    tensors: { [string]: TensorData },
}

local function decode_result(result: TensorData?): EvalResult?
    if not result or result.truncated or (#result.shape ~= 1 and #result.shape ~= 2) or #result.values < 3 then return nil end
    local v = result.values :: { number }
    if v[1] ~= 1 or v[2] < 0 or v[2] > 4294967295 or v[2] % 1 ~= 0 then return nil end
    if v[3] < -1 or v[3] % 1 ~= 0 then return nil end
    local tensors: { [string]: TensorData } = {}
    local pos: number = 4
    while pos <= #v do
        local name_len: number = v[pos] :: number
        -- The record is served in rows; a zero name length ends it and the rest is padding.
        if name_len == 0 then break end
        if name_len < 1 or name_len > 128 or name_len % 1 ~= 0 or pos + name_len >= #v then return nil end
        local bytes: { number } = table.create(name_len, 0.0)
        for i = 1, name_len do
            local byte: number = v[pos + i] :: number
            if byte < 0 or byte > 255 or byte % 1 ~= 0 then return nil end
            bytes[i] = byte
        end
        local name = string.char(table.unpack(bytes))
        if tensors[name] then return nil end
        pos += name_len + 1
        local rank: number = v[pos] :: number
        if rank < 0 or rank > 8 or rank % 1 ~= 0 or pos + rank >= #v then return nil end
        pos += 1
        local shape: { number } = table.create(rank, 0.0)
        local elements: number = 1
        for i = 1, rank do
            local dim: number = v[pos + i - 1] :: number
            if dim < 1 or dim % 1 ~= 0 then return nil end
            shape[i] = dim
            elements *= dim
            if elements > #v then return nil end
        end
        pos += rank
        local count: number = v[pos] :: number
        if count ~= elements or count < 1 or pos + count > #v then return nil end
        pos += 1
        local values: { number } = table.create(count, 0.0)
        for i = 1, count do values[i] = v[pos + i - 1] :: number end
        pos += count
        tensors[name] = { shape = shape, dtype = "f32", values = values }
    end
    return { request_id = v[2], step = v[3], tensors = tensors }
end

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
local latest_request = 0
local result_generation = 0
local generation_at_request = 0
local step_at_request = 0
local shown_step = -1
local was_held = false
local live_pixels = table.create(784, 0.0)
local shown_probs: { number }? = nil
local awaiting_reply = false
-- The newest ink has no prediction yet. A refresh of the same ink at a newer step leaves it false.
local ink_pending = false
local pending_age, retry_delay = 0.0, 1.0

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

local function submit_eval(center_pad: boolean?, request_tag: number?): ()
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
    local tag = request_tag or 0
    if tag == 0 then
        latest_request += 1
        tag = latest_request
        ink_pending = true
    end
    cmd.run("run.eval", { shape = { 1, 1, 28, 28 }, values = normalized, request_tag = tag })
    eval_count += 1
    generation_at_request = result_generation
    step_at_request = cursor.get().latest
    awaiting_reply = true
    pending_age, retry_delay = 0.0, 1.0
end

local function retry_eval(dt: number, can_evaluate: boolean): ()
    if not awaiting_reply then return end
    pending_age += dt
    if pending_age < retry_delay or not can_evaluate then return end
    submit_eval(false, latest_request)
    pending_age, retry_delay = 0.0, math.min(retry_delay * 2, 30)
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
    submit_eval(true)
end

local function scores_for_pad(result: EvalResult?): { number }?
    if not result then return nil end
    local input = result.tensors["input"]
    local probabilities = result.tensors["probabilities"]
    if not input or not probabilities or #input.values ~= 784 or #probabilities.values ~= 10 then return nil end
    local held = not cursor.get().live
    if latest_request > 0 and not held then
        if result.request_id ~= latest_request or result_generation <= generation_at_request
            or result.step < step_at_request then return nil end
        for i = 1, 784 do
            if input.values[i] ~= buffer.readf32(normalized, (i - 1) * 4) then return nil end
        end
    end
    local scores = table.create(10, 0)
    for c = 1, 10 do
        local prob = probabilities.values[c]
        if prob ~= prob or prob < 0 or prob > 1 then return nil end
        scores[c] = prob
    end
    if held or latest_request == 0 then
        for i = 1, 784 do
            pixels[i] = math.clamp(input.values[i] * MNIST_STD + MNIST_MEAN, 0.0, 1.0)
        end
    end
    return scores
end

return {
    draw = function(ctx: UiContext): ()
        local held = not cursor.get().live
        local hold_changed = held ~= was_held
        if hold_changed then
            if held then
                table.move(pixels, 1, 784, 1, live_pixels)
            else
                table.move(live_pixels, 1, 784, 1, pixels)
            end
            was_held = held
        end
        if latest_request == 0 and not awaiting_reply then submit_eval(false) end
        local result = sources.tensor("eval_result")
        result_generation = if result then result.generation or 0 else 0
        local decoded = decode_result(result)
        local received: { number }? = if awaiting_reply or held or hold_changed or latest_request == 0
            then scores_for_pad(decoded) else nil
        if received and decoded then
            shown_probs = received
            shown_step = decoded.step
            awaiting_reply = false
            ink_pending = false
            pending_age, retry_delay = 0.0, 1.0
        end
        if not awaiting_reply and latest_request > 0 and cursor.get().latest > shown_step and ctx.can_evaluate then
            submit_eval(false, latest_request)
        end
        retry_eval(ctx.dt, ctx.can_evaluate)
        state.set("draw_updating", ink_pending)
        state.set("draw_latest_request", latest_request)
        if decoded then
            state.set("draw_result_request", decoded.request_id)
            state.set("draw_result_step", decoded.step)
        end
        local stamp = state_typed.int("stamp_digit", -1, -1, 9)
        if stamp >= 0 then
            state.set("stamp_digit", -1)
            stamp_digit_strokes(stamp)
        end

        local probs: { number }? = shown_probs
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

        local avail_w, avail_h = ui.avail_size()
        local w = math.max(120, math.floor(avail_w))
        local h = math.max(240, math.floor(avail_h))

        local banner_h = 46
        canvas.begin("pred_banner", w, banner_h)
        canvas.rect_filled(0, 0, w, banner_h, theme.plate)
        canvas.rect(0, 0, w, banner_h, theme.rule, 1.0)
        if ink_pending then
            canvas.circle_filled(12, 23, 4.0, theme.status_wait)
            canvas.text(24, 23, if ctx.can_evaluate then "Scoring" else "Run ended", theme.status_wait, { align_y = 0.5 })
        elseif probs and top_digit >= 0 then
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

        local reserved_below = 250
        local pad_size = math.clamp(math.min(w, h - banner_h - reserved_below), 140, 326)
        local pad_x_offset = math.max(0, math.floor((w - pad_size) * 0.5))
        if pad_x_offset > 0 then
            ui.dummy(pad_x_offset, 1)
            ui.same_line(0, 0)
        end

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

        -- The banner and pad above show the same frame. Apply edits to the next one.
        if gesture.started then
            cursor.follow()
            if was_held then
                table.move(live_pixels, 1, 784, 1, pixels)
                was_held = false
            end
            table.move(pixels, 1, 784, 1, stroke_pixels)
        end
        if gesture.cancelled then
            table.move(stroke_pixels, 1, 784, 1, pixels)
            submit_eval()
        end
        if gesture.active or gesture.released then
            local scale = 28 / pad_size
            local changed = if gesture.started
                then paint_dab(x * scale, y * scale, brush_radius, erase_now)
                else paint_segment((x - gesture.dx) * scale, (y - gesture.dy) * scale,
                    x * scale, y * scale, brush_radius, erase_now)
            if changed then submit_eval() end
        end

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
            submit_eval(true)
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
            if ui.small_button(string.format("%d", d)) then
                stamp_digit_strokes(d)
            end
        end

        ui.separator()

        ui.text("Probabilities")
        ui.same_line()
        ui.text_muted(string.format("evals %d", eval_count))

        local _, rem_h = ui.avail_size()
        local bars_h = math.max(32, math.floor(rem_h) - 2)
        if probs then
            canvas.begin("probs_bars", w, bars_h)
            class_bars.draw(0, 0, w, bars_h, probs, { index_base = 0, pred_class = top_digit, orientation = "vertical", retained = ink_pending })
            canvas.finish()
        else
            ui.text_muted(if eval_count == 0 then "Draw a digit or select a stamp." else "Scores pending.")
        end
    end,
}
