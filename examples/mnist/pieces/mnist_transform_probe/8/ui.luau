--!strict

-- Zeiler and Fergus, ECCV 2014, Section 4.2 & Figure 7, and Captum Occlusion
-- (sliding_window_shapes, strides): correct-class probability and categorical top class.
local MEAN, STD = 0.1307, 0.3081
-- Receptive fields of conv1, conv2, and pool1 in this MNIST model.
local PRESETS = { 3, 5, 6 }
local COVER_ITEMS = { "3 px: conv1", "5 px: conv2", "6 px: pool", "Free" }
local MAP_ITEMS = { "True-Class P", "Top Class" }
local PALETTES = { "Viridis", "Cividis", "Magma", "Greys" }
local DIGIT_LABELS: { string } = { "0", "1", "2", "3", "4", "5", "6", "7", "8", "9" }
local PX_FORMAT: SliderOpts = { format = "%d px" }
local BATCH = 32 -- Transport batch size. It does not change the measurement grid.
local PAGE_DIGITS = 64
-- Muted class alphas from host legend.draw (110) and Class Separation mnist_class_axes@4 (34).
local MUTED_CLASS_ALPHA = 110
local ABSENT_SWATCH_ALPHA = 34

type ShownMap = {
    scores: { { number } },
    map_w: number,
    map_h: number,
    cover_w: number,
    cover_h: number,
    lo_x: number,
    lo_y: number,
    label: number,
    digit: number,
    step: number,
}

local bank: { TensorData } = {}
local labels: TensorData? = nil
local epoch = ""
local scores: { { number } } = {}
local scores_steps: { number } = {}
local shown_map: ShownMap? = nil
local pending: buffer? = nil
local pending_ids: { number } = {}
-- Retry transport loss after one second, with backoff to limit slow-run traffic.
local pending_age, retry_delay = 0.0, 1.0
local result_version = 0
local next_case, completed = 1, 0
local scan_min_step = -1
local scan_step_lo = math.huge
local scan_step_hi = -1
local rescan_seq = 0
local last_scan_model_step = -1
local last_latest = -1
local last_run_state: string? = nil
local detached = false
local last_scores: { number } = {}
local last_case = -1
local last_step = -1
local map_mode = 1
local palette = 1
local last_seen_index = 3
local last_seen_w = 6
local last_seen_h = 6
local size_anchor_x = -1
local size_anchor_y = -1
-- Preallocated scratch tables for the categorical predicted-class map (at most 28 x 28 cells).
local cat_preds: { number } = table.create(784, 0)
local cat_counts: { number } = table.create(10, 0)
local cat_present: { string } = {}

local function preset_index(w: number, h: number): number
    if w == h then
        for i, side in PRESETS do
            if side == w then return i end
        end
    end
    return 0
end

local function top_class(p: { number }): number
    local best = 1
    for c = 2, 10 do if p[c] > p[best] then best = c end end
    return best - 1
end

local function image_values(digit: number, x: number, y: number, cover_w: number, cover_h: number): { number }
    local values = table.create(784, 0.0)
    local src = bank[math.floor(digit / PAGE_DIGITS) + 1]
    if not src then return values end
    for row = 0, 27 do
        for col = 0, 27 do
            local v = src.values[(digit % PAGE_DIGITS) * 784 + row * 28 + col + 1]
            if col >= x and col < x + cover_w and row >= y and row < y + cover_h then v = MEAN end
            values[row * 28 + col + 1] = v
        end
    end
    return values
end

local function coordinates(id: number, map_w: number, map_h: number): (number, number)
    local cell = (id - 1) % (map_w * map_h)
    return cell % map_w, math.floor(cell / map_w)
end

local function receive(): ()
    local request = pending
    if not request then return end
    local result = sources.tensor("eval_result")
    if not result or (result.generation or 0) <= result_version or result.truncated then return end
    if #result.shape ~= 2 or result.shape[1] ~= #pending_ids or result.shape[2] ~= 795 then return end
    if #result.values ~= #pending_ids * 795 then return end
    local batch_step = result.values[1]
    if batch_step ~= batch_step or batch_step == math.huge or batch_step == -math.huge or batch_step < scan_min_step then
        return
    end
    for row = 1, #pending_ids do
        local base = (row - 1) * 795
        if result.values[base + 1] ~= batch_step then return end
        for i = 1, 784 do
            if result.values[base + i + 1] ~= buffer.readf32(request, ((row - 1) * 784 + i - 1) * 4) then return end
        end
        for c = 1, 10 do
            local v = result.values[base + 785 + c]
            if v ~= v or v < 0 or v > 1 then return end
        end
    end
    for row, id in pending_ids do
        local p = table.create(10, 0.0)
        for c = 1, 10 do p[c] = result.values[(row - 1) * 795 + 785 + c] end
        if not scores[id] then completed += 1 end
        scores[id] = p
        scores_steps[id] = batch_step
    end
    scan_step_lo = math.min(scan_step_lo, batch_step)
    scan_step_hi = math.max(scan_step_hi, batch_step)
    pending = nil
end

local function send(
    dt: number,
    digit: number,
    cover_w: number,
    cover_h: number,
    map_w: number,
    map_h: number,
    total: number,
    selected: number
): ()
    if pending then
        pending_age += dt
        if pending_age >= retry_delay then
            cmd.run("run.eval", { shape = { #pending_ids, 1, 28, 28 }, values = pending })
            pending_age, retry_delay = 0, math.min(retry_delay * 2, 30)
        end
        return
    end
    local ids: { number } = {}
    if not scores[selected] then table.insert(ids, selected) end
    while #ids < BATCH and next_case <= total do
        if next_case ~= selected and not scores[next_case] then table.insert(ids, next_case) end
        next_case += 1
    end
    if #ids == 0 then return end
    local request = buffer.create(#ids * 784 * 4)
    for row, id in ids do
        local x, y = coordinates(id, map_w, map_h)
        local values = image_values(digit, x, y, cover_w, cover_h)
        for i, v in values do buffer.writef32(request, ((row - 1) * 784 + i - 1) * 4, (v - MEAN) / STD) end
    end
    local result = sources.tensor("eval_result")
    result_version = if result then result.generation or 0 else 0
    pending, pending_ids, pending_age, retry_delay = request, ids, 0, 1
    cmd.run("run.eval", { shape = { #ids, 1, 28, 28 }, values = request })
end

local function publish(selected: number, label: number, digit: number, cover_w: number, cover_h: number): ()
    local p = scores[selected]
    if p then
        local actual_step = scores_steps[selected] or state_typed.int("scan_step", 0)
        last_scores, last_case, last_step = p, selected, actual_step
        state.set("score_label", label)
        state.set("score_origin", string.format("Probe %d / Class %d / %dx%d px / Step %d",
            digit, label, cover_w, cover_h, last_step))
    end
    state.set("retained", p == nil and #last_scores == 10)
    state.set("score_case", last_case)
    state.set("score_step", last_step)
    state.set("completed", completed)
    for c = 0, 9 do state.set("score_" .. c, last_scores[c + 1] or -1) end
end

local function probability_map(map: { number }): (number, number)
    -- The reply checks admit only finite probabilities before a scan can complete.
    local low, high = map[1], map[1]
    for _, value in map do
        low, high = math.min(low, value), math.max(high, value)
    end
    local span = high - low
    for i, value in map do map[i] = if span == 0 then 0.5 else (value - low) / span end
    return low, high
end

local function draw_probability_scale(x: number, y: number, width: number, cmap: string, low: number, high: number): ()
    colorbar.draw(x, y, width, theme.row_height, cmap, 0, if low == high then 0 else 1,
        { orientation = "horizontal", show_labels = false })
    local label_y = y + theme.row_height
    canvas.text(x, label_y, string.format("%.9g", low), theme.secondary, { mono = true, size = theme.small_size })
    canvas.text(x + width, label_y, string.format("%.9g", high), theme.secondary,
        { mono = true, size = theme.small_size, align_x = 1 })
end

local function draw_categorical_map(
    x: number,
    y: number,
    size: number,
    shown: ShownMap,
    ptr: CanvasInput
): (number, number?, number?)
    canvas.rect_filled(x, y, size, size, theme.deep)
    canvas.rect(x, y, size, size, theme.rule_faint, theme.rule_width)
    local pad = theme.space_2
    local ix, iy = x + pad, y + pad
    local iw, ih = math.max(1, size - 2 * pad), math.max(1, size - 2 * pad)
    local gw, gh = shown.map_w, shown.map_h
    local aspect = gw / gh
    local draw_w, draw_h = iw, ih
    if iw / ih > aspect then
        draw_h = ih
        draw_w = math.max(1, math.floor(draw_h * aspect))
    else
        draw_w = iw
        draw_h = math.max(1, math.floor(draw_w / aspect))
    end
    local dx = math.floor(ix + (iw - draw_w) * 0.5)
    local dy = math.floor(iy + (ih - draw_h) * 0.5)

    for c = 1, 10 do cat_counts[c] = 0 end
    local flip_count = 0
    local true_label = shown.label
    for r = 0, gh - 1 do
        local row_off = r * gw
        for c = 0, gw - 1 do
            local idx = row_off + c + 1
            local pred = top_class(shown.scores[idx])
            cat_preds[idx] = pred
            cat_counts[pred + 1] += 1
            if pred ~= true_label then flip_count += 1 end
        end
    end

    local true_muted = theme.with_alpha(theme.series_color(true_label + 1), MUTED_CLASS_ALPHA)
    for r = 0, gh - 1 do
        local y0 = math.floor(dy + (r * draw_h) / gh)
        local y1 = math.max(y0 + 1, math.floor(dy + ((r + 1) * draw_h) / gh))
        local ch = y1 - y0
        local row_off = r * gw
        for c = 0, gw - 1 do
            local x0 = math.floor(dx + (c * draw_w) / gw)
            local x1 = math.max(x0 + 1, math.floor(dx + ((c + 1) * draw_w) / gw))
            local pred = cat_preds[row_off + c + 1]
            local fill_col = if pred == true_label then true_muted else theme.series_color(pred + 1)
            canvas.rect_filled(x0, y0, x1 - x0, ch, fill_col)
        end
    end

    canvas.rect(dx, dy, draw_w, draw_h, theme.rule_faint, theme.rule_width)

    if flip_count > 0 then
        local outline_col = theme.text
        local lw = theme.rule_width
        for r = 0, gh - 1 do
            local y0 = math.floor(dy + (r * draw_h) / gh)
            local y1 = math.max(y0 + 1, math.floor(dy + ((r + 1) * draw_h) / gh))
            local row_off = r * gw
            for c = 0, gw - 1 do
                local pred = cat_preds[row_off + c + 1]
                if pred ~= true_label then
                    local x0 = math.floor(dx + (c * draw_w) / gw)
                    local x1 = math.max(x0 + 1, math.floor(dx + ((c + 1) * draw_w) / gw))
                    if c == 0 or cat_preds[row_off + c] == true_label then
                        canvas.line(x0, y0, x0, y1, outline_col, lw)
                    end
                    if c == gw - 1 or cat_preds[row_off + c + 2] ~= pred then
                        canvas.line(x1, y0, x1, y1, outline_col, lw)
                    end
                    if r == 0 or cat_preds[(r - 1) * gw + c + 1] == true_label then
                        canvas.line(x0, y0, x1, y0, outline_col, lw)
                    end
                    if r == gh - 1 or cat_preds[(r + 1) * gw + c + 1] ~= pred then
                        canvas.line(x0, y1, x1, y1, outline_col, lw)
                    end
                end
            end
        end
    end

    local clicked_col: number? = nil
    local clicked_row: number? = nil
    if ptr.hovered and ptr.x >= dx and ptr.x < dx + draw_w and ptr.y >= dy and ptr.y < dy + draw_h then
        local col = math.clamp(math.floor(((ptr.x - dx) / draw_w) * gw), 0, gw - 1)
        local row_idx = math.clamp(math.floor(((ptr.y - dy) / draw_h) * gh), 0, gh - 1)
        local hx0 = math.floor(dx + (col * draw_w) / gw)
        local hx1 = math.max(hx0 + 1, math.floor(dx + ((col + 1) * draw_w) / gw))
        local hy0 = math.floor(dy + (row_idx * draw_h) / gh)
        local hy1 = math.max(hy0 + 1, math.floor(dy + ((row_idx + 1) * draw_h) / gh))
        canvas.rect(hx0, hy0, hx1 - hx0, hy1 - hy0, theme.line, theme.rule_width)
        local idx = row_idx * gw + col + 1
        local s_row = shown.scores[idx]
        if s_row then
            local pred = cat_preds[idx]
            ui.tooltip(string.format("(%+d, %+d)  P(%d)=%.3f  top=%d%s",
                col + shown.lo_x, row_idx + shown.lo_y, true_label, s_row[true_label + 1], pred,
                if pred ~= true_label then " (flip)" else ""))
        end
        if ptr.clicked then
            clicked_col = col
            clicked_row = row_idx
        end
    end

    return flip_count, clicked_col, clicked_row
end

local function draw_class_key(
    x: number,
    y: number,
    width: number,
    avail_h: number,
    true_label: number,
    flip_count: number
): ()
    local small_opts: CanvasTextOpts = { mono = true, size = theme.small_size }
    local slot_opts: CanvasTextOpts = { mono = true, size = theme.small_size, align_y = 0.5 }
    local center_opts: CanvasTextOpts = { mono = true, size = theme.small_size, align_x = 0.5 }
    local right_opts: CanvasTextOpts = { mono = true, size = theme.small_size, align_x = 1 }
    local digit_w, digit_h = canvas.text_size("0", small_opts)
    local slot_w = width / 10
    local sw = theme.space_2
    local side_by_side = slot_w >= sw + theme.space_1 + digit_w + theme.rule_width * 2
    local sw_y = y + math.floor((theme.row_height - sw) * 0.5)
    local mid_y = y + theme.row_height * 0.5
    local bar_h = theme.space_1
    local bar_w = math.max(theme.rule_width * 2, math.floor(slot_w - theme.rule_width * 2))
    local row1_h = if side_by_side
        then theme.row_height
        else math.max(theme.row_height, bar_h + theme.rule_width * 2 + digit_h)

    table.clear(cat_present)
    for c = 0, 9 do
        local present = cat_counts[c + 1] > 0
        local base_col = theme.series_color(c + 1)
        local fill_col = if present then base_col else theme.with_alpha(base_col, ABSENT_SWATCH_ALPHA)
        local border_col = if present
            then (if c == true_label then theme.text else theme.rule)
            else theme.rule_faint
        local text_col = if present then theme.text else theme.faint
        if present then
            table.insert(cat_present, DIGIT_LABELS[c + 1])
        end
        if side_by_side then
            local sx = math.floor(x + c * slot_w)
            canvas.rect_filled(sx, sw_y, sw, sw, fill_col)
            canvas.rect(sx, sw_y, sw, sw, border_col, theme.rule_width)
            canvas.text(sx + sw + theme.space_1, mid_y, DIGIT_LABELS[c + 1], text_col, slot_opts)
        else
            local cx = x + (c + 0.5) * slot_w
            local bx = math.floor(cx - bar_w * 0.5)
            canvas.rect_filled(bx, y, bar_w, bar_h, fill_col)
            canvas.rect(bx, y, bar_w, bar_h, border_col, theme.rule_width)
            canvas.text(cx, y + bar_h + theme.rule_width, DIGIT_LABELS[c + 1], text_col, center_opts)
        end
    end

    local row2_y = y + row1_h
    local flip_col = if flip_count > 0 then theme.text else theme.secondary
    local right_full = string.format("Flips: %d", flip_count)
    local right_full_w, _ = canvas.text_size(right_full, small_opts)
    local digits_compact = table.concat(cat_present, "")
    local left_candidates: { string } = {
        "Present: " .. table.concat(cat_present, ", "),
        "Present: " .. table.concat(cat_present, ","),
        "Present: " .. digits_compact,
    }
    for _, cand in left_candidates do
        local cand_w, _ = canvas.text_size(cand, small_opts)
        if cand_w + theme.space_2 + right_full_w <= width then
            canvas.text(x, row2_y, cand, theme.secondary, small_opts)
            canvas.text(x + width, row2_y, right_full, flip_col, right_opts)
            return
        end
    end

    local left_min = "Present: " .. digits_compact
    local left_min_w, _ = canvas.text_size(left_min, small_opts)
    local row3_y = row2_y + digit_h + theme.rule_width * 2
    if left_min_w <= width and right_full_w <= width and (row3_y - y) + digit_h <= avail_h then
        canvas.text(x, row2_y, left_min, theme.secondary, small_opts)
        canvas.text(x, row3_y, right_full, flip_col, small_opts)
        return
    end

    local compact_pairs: { { string } } = {
        { "P: " .. digits_compact, right_full },
        { "P: " .. digits_compact, string.format("F: %d", flip_count) },
        { "P:" .. digits_compact, string.format("F:%d", flip_count) },
    }
    for _, pair in compact_pairs do
        local lw, _ = canvas.text_size(pair[1], small_opts)
        local rw, _ = canvas.text_size(pair[2], small_opts)
        if lw + theme.space_1 + rw <= width then
            canvas.text(x, row2_y, pair[1], theme.secondary, small_opts)
            canvas.text(x + width, row2_y, pair[2], flip_col, right_opts)
            return
        end
    end

    for _, solo in { left_min, "P:" .. digits_compact, digits_compact } do
        local sw_txt, _ = canvas.text_size(solo, small_opts)
        if sw_txt <= width then
            canvas.text(x, row2_y, solo, theme.secondary, small_opts)
            return
        end
    end
end

return {
    draw = function(ctx: UiContext): ()
        -- MNIST publishes loss before it enters the next optimizer checkpoint.
        local loss = sources.series_bounds("loss")
        local cursor_info = cursor.get()
        -- A held cursor's latest step is authoritative. The final loss has no next checkpoint.
        local model_step = if cursor_info.live
            then math.max(ctx.step or -1, cursor_info.latest, if loss and loss.x_max then loss.x_max + 1 else -1)
            else cursor_info.latest
        local run_state = ctx.run_state
        if run_state ~= last_run_state then
            if run_state == nil or run_state == "none" then
                pending = nil
                next_case = 1
                if shown_map == nil or shown_map.scores ~= scores then
                    scores, scores_steps = {}, {}
                    completed = 0
                    scan_min_step = -1
                    scan_step_lo, scan_step_hi = math.huge, -1
                end
            end
            if run_state == nil and last_run_state ~= nil then
                detached = true
                last_latest = -1
            elseif run_state ~= nil then
                if detached then
                    epoch = ""
                end
                detached = false
            end
            if run_state == "none" then
                shown_map = nil
                epoch = ""
                scores, scores_steps = {}, {}
                pending = nil
                next_case, completed = 1, 0
                scan_min_step = -1
                scan_step_lo, scan_step_hi = math.huge, -1
                last_scores = {}
                last_case, last_step = -1, -1
                last_scan_model_step = -1
                last_latest = -1
            end
            last_run_state = run_state
        end
        if run_state ~= "none" and cursor_info.latest >= 0 then
            if last_latest >= 0 and cursor_info.latest < last_latest then
                epoch = ""
            end
            last_latest = cursor_info.latest
        end
        local can_eval = not ctx.viewer_only and ctx.can_evaluate and not detached and run_state ~= "none"
        if not labels then labels = sources.tensor("labels") end
        local truth = labels
        local ready = truth ~= nil and not truth.truncated
        for page = 0, 7 do
            if not bank[page + 1] then
                local data = sources.tensor("images_" .. page)
                if data and not data.truncated then bank[page + 1] = data end
            end
            if not bank[page + 1] then ready = false end
        end
        if not ready or not truth then
            ui.text("Probe Data")
            ui.text_muted("Start the MNIST run to load test digits.")
            return
        end
        local count = math.min(#bank * PAGE_DIGITS, #truth.values)
        if count < 1 then ui.text_muted("No probe digits.") return end
        local digit = state_typed.int("probe_digit", 0, 0, count - 1)
        local raw_index = state_typed.int("cover_index", 3, 0, #PRESETS)
        local fallback_size = if raw_index >= 1 and raw_index <= #PRESETS then PRESETS[raw_index] else 6
        local raw_w = state_typed.int("cover_width", fallback_size, 1, 27)
        local raw_h = state_typed.int("cover_height", fallback_size, 1, 27)
        local cover_w, cover_h, choice = raw_w, raw_h, raw_index
        if raw_index ~= last_seen_index and raw_index >= 1
            and raw_w == last_seen_w and raw_h == last_seen_h then
            cover_w = PRESETS[raw_index]
            cover_h = PRESETS[raw_index]
        else
            choice = preset_index(cover_w, cover_h)
        end

        local _, avail_h = ui.avail_size()
        local panel_h = math.max(1, avail_h)
        local controls_h = (theme.row_height * 4 + theme.space_2 * 3 + theme.space_1) / panel_h
        local method_h = (theme.row_height * 3 + theme.space_2) / panel_h
        ui.area("controls", 0, 0, 1, controls_h, function()
            local d, changed = ui.slider_int("Probe Digit", digit, 0, count - 1)
            if changed then digit = d state.set("probe_digit", d) end

            local seg_idx = if choice >= 1 and choice <= #PRESETS then choice else #PRESETS + 1
            local next_seg, changed_seg = ui.segmented("Cover", seg_idx, COVER_ITEMS)
            if changed_seg and next_seg >= 1 and next_seg <= #PRESETS then
                cover_w = PRESETS[next_seg]
                cover_h = PRESETS[next_seg]
                choice = next_seg
            end

            local ctrl_w = ui.avail_size()
            local half_w = math.max(1, math.floor((ctrl_w - theme.space_3) / 2))
            ui.set_next_width(half_w)
            local next_w, changed_w = ui.slider_int("Width", cover_w, 1, 27, PX_FORMAT)
            if changed_w then
                cover_w = next_w
                choice = preset_index(cover_w, cover_h)
            end
            ui.same_line(0, theme.space_3)
            ui.set_next_width(math.max(1, ctrl_w - half_w - theme.space_3))
            local next_h, changed_h = ui.slider_int("Height", cover_h, 1, 27, PX_FORMAT)
            if changed_h then
                cover_h = next_h
                choice = preset_index(cover_w, cover_h)
            end

            map_mode = ui.segmented("Map", map_mode, MAP_ITEMS)
            ui.same_line(0, theme.space_2)
            if ui.small_button("Rescan") then rescan_seq += 1 end
            if map_mode == 1 then
                ui.same_line(0, theme.space_3)
                local rem_w = ui.avail_size()
                local label_w = ui.text_width("Colormap")
                local combo_w = math.clamp(
                    rem_w - label_w - theme.space_2,
                    math.max(1, theme.row_height * 2),
                    theme.row_height * 6
                )
                ui.set_next_width(combo_w)
                palette = ui.combo("Colormap", palette, PALETTES)
            end
        end)

        local map_w, map_h = 29 - cover_w, 29 - cover_h
        local total = map_w * map_h
        local lo_x, hi_x = 0, 28 - cover_w
        local lo_y, hi_y = 0, 28 - cover_h
        local x = state_typed.int("probe_x", 11, lo_x, hi_x)
        local y = state_typed.int("probe_y", 11, lo_y, hi_y)
        local key = string.format("occlusion:%d:%d:%d:%d", digit, cover_w, cover_h, rescan_seq)
        if run_state ~= "none" and key ~= epoch then
            epoch, scores, scores_steps, pending, next_case, completed = key, {}, {}, nil, 1, 0
            scan_min_step = if cursor_info.live then cursor_info.latest else -1
            scan_step_lo, scan_step_hi = math.huge, -1
            last_scan_model_step = model_step
        end
        receive()
        local active_step = if scan_step_hi >= 0 then scan_step_hi else model_step
        state.set("scan_step", active_step)
        local label = truth.values[digit + 1]
        if label ~= label or label < 0 or label > 9 or label % 1 ~= 0 then ui.text("Invalid probe label.") return end
        state.set("true_class", label)
        state.set("probe_count", count)
        local just_completed = false
        if completed == total and (shown_map == nil or shown_map.scores ~= scores) then
            shown_map = {
                scores = scores,
                map_w = map_w,
                map_h = map_h,
                cover_w = cover_w,
                cover_h = cover_h,
                lo_x = lo_x,
                lo_y = lo_y,
                label = label,
                digit = digit,
                step = active_step,
            }
            just_completed = true
        end
        if not just_completed and completed == total and pending == nil and cursor_info.live
            and can_eval
            and scan_step_lo < model_step and model_step > last_scan_model_step then
            scores, scores_steps, pending, next_case, completed = {}, {}, nil, 1, 0
            scan_min_step = cursor_info.latest
            scan_step_lo, scan_step_hi = math.huge, -1
            last_scan_model_step = model_step
        end

        ui.area("geometry", 0, controls_h, 1, 1 - controls_h - method_h, function()
            local w, h = ui.avail_size()
            local gap = theme.space_3
            local size = math.max(1, math.min((w - gap) / 2, h - theme.row_height * 3 - theme.space_2))
            local second = size + gap
            local shown = shown_map
            local ptr = canvas.begin("probe_surface", if shown ~= nil then w else size, h)
            local left_title = "Covered Digit"
            local left_title_w, _ = canvas.text_size(left_title)
            if left_title_w > size then
                left_title = "Digit"
            end
            canvas.text(0, 0, left_title, theme.text)
            local top = theme.row_height
            local cell = size / 28

            local ax = if size_anchor_x >= 0 then size_anchor_x else x
            local ay = if size_anchor_y >= 0 then size_anchor_y else y
            canvas.push_transform()
            canvas.translate(ax * cell, top + ay * cell)
            canvas.scale(cell)
            local rw, rh, size_drag = canvas.drag("cover_size", cover_w, cover_h, {
                radius = math.max(theme.rule_width * 2, cell * 0.4),
                min_x = 1, max_x = 27,
                min_y = 1, max_y = 27,
                snap_x = 1, snap_y = 1,
            })
            canvas.pop_transform()
            if size_drag.active then
                if size_anchor_x < 0 then size_anchor_x, size_anchor_y = x, y end
            else
                size_anchor_x, size_anchor_y = -1, -1
            end
            if size_drag.changed then
                cover_w = math.clamp(math.floor(rw + 0.5), 1, 27)
                cover_h = math.clamp(math.floor(rh + 0.5), 1, 27)
                choice = preset_index(cover_w, cover_h)
                map_w, map_h = 29 - cover_w, 29 - cover_h
                total = map_w * map_h
                lo_x, hi_x = 0, 28 - cover_w
                lo_y, hi_y = 0, 28 - cover_h
                x = math.clamp(ax, lo_x, hi_x)
                y = math.clamp(ay, lo_y, hi_y)
                local resized_key = string.format("occlusion:%d:%d:%d:%d", digit, cover_w, cover_h, rescan_seq)
                if run_state ~= "none" and resized_key ~= epoch then
                    epoch, scores, scores_steps, pending, next_case, completed = resized_key, {}, {}, nil, 1, 0
                    scan_min_step = if cursor_info.live then cursor_info.latest else -1
                    scan_step_lo, scan_step_hi = math.huge, -1
                    last_scan_model_step = model_step
                end
            end

            local in_cover = ptr.x >= x * cell and ptr.x <= (x + cover_w) * cell
                and ptr.y >= top + y * cell and ptr.y <= top + (y + cover_h) * cell
            local cover_radius: number? = if in_cover
                then math.sqrt(cover_w * cover_w + cover_h * cover_h) * cell
                else nil
            canvas.push_transform()
            canvas.translate((cover_w / 2) * cell, top + (cover_h / 2) * cell)
            canvas.scale(cell)
            local hx, hy, drag = canvas.drag("object", x, y, {
                radius = cover_radius,
                min_x = lo_x, max_x = hi_x, min_y = lo_y, max_y = hi_y,
                snap_x = 1, snap_y = 1,
            })
            canvas.pop_transform()
            if drag.changed then
                x = math.clamp(math.floor(hx + 0.5), lo_x, hi_x)
                y = math.clamp(math.floor(hy + 0.5), lo_y, hi_y)
            end

            local data: TensorData = { shape = { 28, 28 }, dtype = "f32", values = image_values(digit, x, y, cover_w, cover_h) }
            canvas.image(0, top, size, size, data, { colormap = "greys", min = 0, max = 1 })
            canvas.rect(x * cell, top + y * cell, cover_w * cell, cover_h * cell, theme.accent, theme.rule_width)
            local grip = math.max(theme.space_1, cell * 0.35)
            canvas.rect_filled(
                (x + cover_w) * cell - grip / 2,
                top + (y + cover_h) * cell - grip / 2,
                grip,
                grip,
                if size_drag.active or size_drag.hovered then theme.focus else theme.accent
            )

            if shown == nil then
                canvas.finish()
                ui.same_line(0, gap)
                ui.progress_bar(completed / total, string.format("%d / %d positions", completed, total))
                return
            end

            local prog_opts: CanvasTextOpts = { mono = true, size = theme.small_size, align_x = 1 }
            local prog_txt = ""
            local title_budget = w - second
            if completed < total and can_eval then
                prog_txt = string.format("%d/%d", completed, total)
                local prog_w, _ = canvas.text_size(prog_txt, prog_opts)
                title_budget = math.min(w - second, size - prog_w - theme.space_1)
            end
            local title_candidates: { string } = if map_mode == 1
                then { "Correct-Class Probability", "True-Class P", "Prob." }
                else { "Predicted Class", "Top Class", "Class" }
            local map_title = ""
            for _, cand in title_candidates do
                local cw, _ = canvas.text_size(cand)
                if cw <= title_budget then
                    map_title = cand
                    break
                end
            end
            if #map_title > 0 then
                canvas.text(second, 0, map_title, theme.text)
            end
            if completed < total and can_eval then
                canvas.text(second + size, 0, prog_txt, theme.status_wait, prog_opts)
                local bar_y = top - theme.space_1
                local frac = if total > 0 then math.clamp(completed, 0, total) / total else 0
                local fill_w = math.min(size, math.max(size * frac, theme.space_3))
                canvas.rect_filled(second, bar_y, size, theme.space_1, theme.plate)
                canvas.rect_filled(second, bar_y, fill_w, theme.space_1, theme.status_wait)
            end

            local scale_y = top + size + theme.space_2
            if map_mode == 1 then
                local shown_n = shown.map_w * shown.map_h
                local map = table.create(shown_n, 0)
                for i = 1, shown_n do
                    map[i] = shown.scores[i][shown.label + 1]
                end
                local cmap = string.lower(PALETTES[palette])
                local low, high = probability_map(map)
                local hit = tensor_view.draw("response_map", second, top, size, size, map, {
                    width = shown.map_w, height = shown.map_h, colormap = cmap,
                    min = 0, max = 1, colorbar = false, show_caption = false,
                })
                if hit.clicked and hit.col and hit.row then
                    x = math.clamp(hit.col + shown.lo_x, lo_x, hi_x)
                    y = math.clamp(hit.row + shown.lo_y, lo_y, hi_y)
                end
                if hit.hovered and hit.col and hit.row then
                    local row = shown.scores[hit.row * shown.map_w + hit.col + 1]
                    if row then
                        ui.tooltip(string.format("(%+d, %+d)  P(%d)=%.3f  top=%d",
                            hit.col + shown.lo_x, hit.row + shown.lo_y, shown.label, row[shown.label + 1], top_class(row)))
                    end
                end
                draw_probability_scale(second, scale_y, size, cmap, low, high)
            else
                local flip_count, clicked_col, clicked_row = draw_categorical_map(second, top, size, shown, ptr)
                if clicked_col and clicked_row then
                    x = math.clamp(clicked_col + shown.lo_x, lo_x, hi_x)
                    y = math.clamp(clicked_row + shown.lo_y, lo_y, hi_y)
                end
                draw_class_key(second, scale_y, size, h - scale_y, shown.label, flip_count)
            end
            canvas.finish()
        end)

        state.set("cover_width", cover_w)
        state.set("cover_height", cover_h)
        state.set("cover_index", choice)
        state.set("probe_x", x)
        state.set("probe_y", y)
        last_seen_index, last_seen_w, last_seen_h = choice, cover_w, cover_h

        local selected = (y - lo_y) * map_w + (x - lo_x) + 1
        publish(selected, label, digit, cover_w, cover_h)
        ui.area("method", 0, 1 - method_h, 1, method_h, function()
            local mw = ui.avail_size()
            local line1 = "Zeiler & Fergus (ECCV 2014), Sec. 4.2, Captum Occlusion"
            if ui.text_width(line1) > mw then
                line1 = "Zeiler & Fergus (2014), Captum Occlusion"
            end
            local line2 = string.format("%d x %d px, %d / %d positions. Pause for a full scan.", cover_w, cover_h, completed, total)
            if ui.text_width(line2) > mw then
                line2 = string.format("%d x %d px, %d / %d positions.", cover_w, cover_h, completed, total)
            end
            local line3 = if ctx.viewer_only
                then "Read-only view: model evaluation is unavailable."
                else "Drag cover or corner, or select a map cell."
            if ui.text_width(line3) > mw then
                line3 = if ctx.viewer_only then "Read-only view." else "Drag cover or select a map cell."
            end
            ui.text_muted(line1)
            ui.text_muted(line2)
            ui.text_muted(line3)
        end)
        if can_eval then send(ctx.dt, digit, cover_w, cover_h, map_w, map_h, total, selected) end
    end,
}
