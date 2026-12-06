--!strict

-- Zeiler and Fergus, ECCV 2014, Section 4.2: correct-class probability and top class.
-- Azulay and Weiss, JMLR 2019, Section 2: top-1 change under a one-pixel shift.
-- Zhang, ICML 2019, Section 4.2: classification consistency over pairs of shifts.
-- The shift scan sends scores requests (run.eval with reply = "scores"), each with whole digits (nine shifts
-- each), so that each digit's measures come from one model state. The shown scan, its step label and its
-- measures stay until a newer scan is complete.
local MEAN, STD = 0.1307, 0.3081
-- Receptive fields of conv1, conv2, pool1, and the dense layer in this MNIST model.
local COVERS = { 3, 5, 6, 28 }
local COVER_NAMES = { "3 px: conv1", "5 px: conv2", "6 px: pool", "28 px: dense" }
local BATCH = 32 -- Transport batch size. It does not change the measurement grid.
local bank: { TensorData } = {}
local PAGE_DIGITS = 64
local labels: TensorData? = nil
local epoch = ""
local scores: { { number } } = {}
local pending: buffer? = nil
local pending_ids: { number } = {}
-- Retry transport loss after one second, with backoff to limit slow-run traffic.
local pending_age, retry_delay = 0.0, 1.0
local result_version = 0
-- Rows of one scores reply, registry/limits.toml eval_reply_rows_max. A piece cannot read the registry, thus the
-- registry lists this line as a copy of the limit and checks that the two stay equal.
local REPLY_ROWS_MAX = 4096
local REPLY_COLS = 12 -- the tag, the model step, then 10 log-probabilities

type ScanRequest = { first: number, last: number }
type Scan = { reqs: { ScanRequest }, rows: number, nextreq: number, scores: { { number } }, done: number, step_lo: number, step_hi: number }
type Shown = { scores: { { number } }, step_lo: number, step_hi: number, digits: number, top1: number, consistency: number }
type Pending = { tag: number, first: number, last: number, generation: number, values: buffer }
local scan: Scan? = nil
local shown: Shown? = nil
local shift_key = ""
local shift_pending: Pending? = nil
local shift_age, shift_delay = 0.0, 1.0
local next_tag = math.random(1, 16777215)
local rescan_wanted = false
local next_case, completed = 1, 0
local last_scores: { number } = {}
local last_case = -1
local last_step = -1
local map_mode = 1

local function top_class(p: { number }): number
    local best = 1
    for c = 2, 10 do if p[c] > p[best] then best = c end end
    return best - 1
end

local function image_values(digit: number, x: number, y: number, cover: number, shift: boolean): { number }
    local values = table.create(784, 0.0)
    local src = bank[math.floor(digit / PAGE_DIGITS) + 1]
    if not src then return values end
    for row = 0, 27 do
        for col = 0, 27 do
            local sx, sy = col, row
            if shift then sx, sy = col - x, row - y end
            local v = 0.0
            if sx >= 0 and sx < 28 and sy >= 0 and sy < 28 then
                v = src.values[(digit % PAGE_DIGITS) * 784 + sy * 28 + sx + 1]
            end
            if not shift and col >= x and col < x + cover and row >= y and row < y + cover then v = MEAN end
            values[row * 28 + col + 1] = v
        end
    end
    return values
end

local function coordinates(id: number, digit: number, side: number, shift: boolean): (number, number, number)
    local cell = (id - 1) % (side * side)
    local d = if shift then math.floor((id - 1) / 9) else digit
    local offset = if shift then -1 else 0
    return d, cell % side + offset, math.floor(cell / side) + offset
end

local function receive(model_step: number): ()
    local request = pending
    if not request then return end
    local result = sources.tensor("eval_result")
    if not result or (result.generation or 0) <= result_version or result.truncated then return end
    if #result.shape ~= 2 or result.shape[1] ~= #pending_ids or result.shape[2] ~= 795 then return end
    if #result.values ~= #pending_ids * 795 then return end
    for row = 1, #pending_ids do
        local base = (row - 1) * 795
        if result.values[base + 1] ~= model_step then return end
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
    end
    pending = nil
end

local function send(dt: number, digit: number, cover: number, side: number, shift: boolean, total: number, selected: number): ()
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
        local d, x, y = coordinates(id, digit, side, shift)
        local values = image_values(d, x, y, cover, shift)
        for i, v in values do buffer.writef32(request, ((row - 1) * 784 + i - 1) * 4, (v - MEAN) / STD) end
    end
    local result = sources.tensor("eval_result")
    result_version = if result then result.generation or 0 else 0
    pending, pending_ids, pending_age, retry_delay = request, ids, 0, 1
    cmd.run("run.eval", { shape = { #ids, 1, 28, 28 }, values = request })
end

-- One scan holds every digit by nine shifts. Each request holds whole digits, and their number follows from
-- the largest scores reply, thus a larger limit gives fewer requests and one request gives one model step.
local function new_scan(count: number): Scan
    local requests = math.max(1, math.ceil(count * 9 / REPLY_ROWS_MAX))
    local per = math.ceil(count / requests)
    local reqs: { ScanRequest } = {}
    local d = 0
    while d < count do
        local last = math.min(d + per, count)
        table.insert(reqs, { first = d * 9 + 1, last = last * 9 })
        d = last
    end
    return { reqs = reqs, rows = count * 9, nextreq = 1, scores = {}, done = 0, step_lo = math.huge, step_hi = -1 }
end

-- A normalized probe digit, 784 float32 values. The request copies rows of it with buffer.copy: a loop that wrote
-- each value would not fit in the time budget of a frame for 2,304 rows.
local normalized_digits: { [number]: buffer } = {}
local fill_image: buffer? = nil

local function normalized_digit(digit: number): buffer?
    local cached = normalized_digits[digit]
    if cached then return cached end
    local page = bank[math.floor(digit / PAGE_DIGITS) + 1]
    if not page then return nil end
    local image = buffer.create(784 * 4)
    local base = (digit % PAGE_DIGITS) * 784
    for k = 0, 783 do buffer.writef32(image, k * 4, ((page.values[base + k + 1] or 0.0) - MEAN) / STD) end
    normalized_digits[digit] = image
    return image
end

-- The 28 by 28 image of one digit moved by (dx, dy) pixels, with the empty pixels at the value of a black pixel.
local function write_shifted(request: buffer, offset: number, image: buffer, dx: number, dy: number): ()
    local blank = fill_image
    if not blank then
        blank = buffer.create(784 * 4)
        for k = 0, 783 do buffer.writef32(blank, k * 4, (0.0 - MEAN) / STD) end
        fill_image = blank
    end
    buffer.copy(request, offset, blank :: buffer, 0, 784 * 4)
    local width = 28 - math.abs(dx)
    local from_x = math.max(0, -dx)
    local to_x = math.max(0, dx)
    for y = 0, 27 do
        local source_y = y - dy
        if source_y >= 0 and source_y < 28 then
            buffer.copy(request, offset + (y * 28 + to_x) * 4, image, (source_y * 28 + from_x) * 4, width * 4)
        end
    end
end

local function shift_send(): ()
    local current = scan
    if not current then return end
    local req = current.reqs[current.nextreq]
    local rows = req.last - req.first + 1
    local request = buffer.create(rows * 784 * 4)
    for row = 0, rows - 1 do
        local d, x, y = coordinates(req.first + row, 0, 3, true)
        local image = normalized_digit(d)
        if image then write_shifted(request, row * 784 * 4, image, x, y) end
    end
    local tag = next_tag
    next_tag = if next_tag >= 16777215 then 1 else next_tag + 1
    local reply = sources.tensor("eval_reply")
    shift_pending = { tag = tag, first = req.first, last = req.last, generation = if reply then reply.generation or 0 else 0, values = request }
    shift_age, shift_delay = 0.0, 1.0
    cmd.run("run.eval", { shape = { rows, 1, 28, 28 }, values = request, reply = "scores", key = "scan", tag = tag })
end

local function shift_receive(): ()
    local pend, current = shift_pending, scan
    if not pend or not current then return end
    local reply = sources.tensor("eval_reply")
    if not reply or reply.truncated or (reply.generation or 0) <= pend.generation then return end
    local rows = pend.last - pend.first + 1
    local v = reply.values
    if #reply.shape ~= 2 or reply.shape[1] ~= rows or reply.shape[2] ~= REPLY_COLS or #v ~= rows * REPLY_COLS then return end
    if v[1] ~= pend.tag then return end
    for k = 1, #v do
        local x = v[k]
        if x ~= x or x == math.huge or x == -math.huge then return end
    end
    for row = 0, rows - 1 do
        local p = table.create(10, 0.0)
        for c = 1, 10 do p[c] = math.exp(v[row * REPLY_COLS + 2 + c]) end
        current.scores[pend.first + row] = p
    end
    current.done += rows
    current.step_lo = math.min(current.step_lo, v[2])
    current.step_hi = math.max(current.step_hi, v[2])
    current.nextreq += 1
    shift_pending = nil
end

-- The measures of a complete scan, computed once when the scan is complete (not in the draw): the digits with
-- all nine shifts, Top-1 Change (center against one pixel down, Azulay and Weiss) and Consistency (all 81
-- pairs of the nine shifts, Zhang).
local function measure_scan(all_scores: { { number } }, count: number): (number, number, number)
    local n, changed, consistency = 0, 0, 0.0
    for d = 0, count - 1 do
        local votes = table.create(10, 0)
        for cell = 1, 9 do votes[top_class(all_scores[d * 9 + cell]) + 1] += 1 end
        n += 1
        for _, v in votes do consistency += v * v / 81 end
        if top_class(all_scores[d * 9 + 5]) ~= top_class(all_scores[d * 9 + 8]) then changed += 1 end
    end
    return n, if n > 0 then changed / n else -1, if n > 0 then consistency / n else -1
end

-- One scan is in flight at a time. A scan starts when the model has a newer step than the shown scan, with
-- the newest step at that moment, and it never clears the shown scan.
local function shift_update(dt: number, count: number, model_step: number, viewer_only: boolean): ()
    shift_receive()
    local current = scan
    if current and current.nextreq > #current.reqs then
        local n, top1, consistency = measure_scan(current.scores, count)
        shown = { scores = current.scores, step_lo = current.step_lo, step_hi = current.step_hi, digits = n, top1 = top1, consistency = consistency }
        scan = nil
    end
    if viewer_only then return end
    if scan == nil and shift_pending == nil then
        local held = shown
        if held == nil or model_step > held.step_hi or rescan_wanted then
            scan = new_scan(count)
        end
        rescan_wanted = false
    end
    if scan and not shift_pending then
        shift_send()
    elseif shift_pending then
        shift_age += dt
        if shift_age >= shift_delay then
            local pend = shift_pending
            cmd.run("run.eval", { shape = { pend.last - pend.first + 1, 1, 28, 28 }, values = pend.values, reply = "scores", key = "scan", tag = pend.tag })
            shift_age, shift_delay = 0, math.min(shift_delay * 2, 30)
        end
    end
end

local function scan_label(): string
    local held = shown
    local text = ""
    if held then
        text = if held.step_lo == held.step_hi then string.format("Shown scan: step %d.", held.step_hi)
            else string.format("Shown scan: steps %d to %d.", held.step_lo, held.step_hi)
    end
    local current = scan
    if current then
        local next_text = string.format("Next scan: %d / %d positions.", current.done, current.rows)
        text = if held then text .. " " .. next_text else next_text
    end
    return text
end

local function publish(selected: number, count: number, shift: boolean, label: number, digit: number): ()
    local p = scores[selected]
    if p then
        last_scores, last_case, last_step = p, selected, state_typed.int("scan_step", 0)
        state.set("score_label", label)
        state.set("score_origin", string.format("Probe %d / Class %d / Step %d", digit, label, last_step))
    end
    state.set("retained", p == nil and #last_scores == 10)
    state.set("score_case", last_case)
    state.set("score_step", last_step)
    state.set("completed", completed)
    for c = 0, 9 do state.set("score_" .. c, last_scores[c + 1] or -1) end
    if not shift then return end
    -- The measures come from the scan that is shown, computed when that scan was complete.
    local held = shown
    state.set("complete_digits", if held then held.digits else 0)
    state.set("top1_change", if held then held.top1 else -1)
    state.set("consistency", if held then held.consistency else -1)
end

return {
    draw = function(ctx: UiContext): ()
        local shift = state_typed.str("probe_method", "occlusion") == "shift"
        -- MNIST publishes loss before it enters the next optimizer checkpoint.
        local loss = sources.series_bounds("loss")
        local cursor_info = cursor.get()
        -- A held cursor's latest step is authoritative. The final loss has no next checkpoint.
        local model_step = if cursor_info.live
            then math.max(ctx.step or -1, cursor_info.latest, if loss and loss.x_max then loss.x_max + 1 else -1)
            else cursor_info.latest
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
        local choice = state_typed.int("cover_index", 3, 1, #COVERS)
        local _, panel_h = ui.avail_size()
        local controls_h = (theme.row_height * 3 + theme.space_2 * 2 + theme.space_1) / panel_h
        local method_h = (theme.row_height * 3 + theme.space_2) / panel_h
        ui.area("controls", 0, 0, 1, controls_h, function()
            local d, changed = ui.slider_int("Probe Digit", digit, 0, count - 1)
            if changed then digit = d state.set("probe_digit", d) end
            if not shift then
                local c, changed_cover = ui.combo("Cover", choice, COVER_NAMES)
                if changed_cover then choice = c state.set("cover_index", c) end
            else
                ui.text_muted("Integer shifts: dx, dy in {-1, 0, +1} px")
            end
            map_mode = ui.segmented("Map", map_mode, { "True-Class P", "Top Class" })
            ui.same_line()
            if ui.small_button("Rescan") then
                if shift then rescan_wanted = true else epoch = "" end
            end
        end)
        local cover = COVERS[choice]
        local side = if shift then 3 else 29 - cover
        local total = if shift then count * 9 else side * side
        local lo, hi = if shift then -1 else 0, if shift then 1 else 28 - cover
        local x = state_typed.int("probe_x", if shift then 0 else 11, lo, hi)
        local y = state_typed.int("probe_y", if shift then 0 else 11, lo, hi)
        if shift then
            -- Another probe set or method is a new input. A new model step is not.
            local input_key = "shift:" .. count
            if input_key ~= shift_key then
                shift_key, scan, shown, shift_pending, rescan_wanted = input_key, nil, nil, nil, false
            end
            epoch, pending = "", nil
            shift_update(ctx.dt, count, model_step, ctx.viewer_only)
            local held, running = shown, scan
            scores = if held then held.scores else {}
            completed = if held then total elseif running then running.done else 0
            state.set("scan_step", if held then held.step_hi else model_step)
        else
            shift_key, scan, shown, shift_pending = "", nil, nil, nil
            local key = string.format("occlusion:%d:%d:%d", model_step, digit, cover)
            if key ~= epoch then
                epoch, scores, pending, next_case, completed = key, {}, nil, 1, 0
            end
            receive(model_step)
            state.set("scan_step", model_step)
        end
        local label = truth.values[digit + 1]
        if label ~= label or label < 0 or label > 9 or label % 1 ~= 0 then ui.text("Invalid probe label.") return end
        state.set("true_class", label)
        state.set("probe_count", count)
        ui.area("geometry", 0, controls_h, 1, 1 - controls_h - method_h, function()
            local w, h = ui.avail_size()
            local gap = theme.space_3
            local size = math.min((w - gap) / 2, h - theme.row_height * 3 - theme.space_2)
            local second = size + gap
            canvas.begin("probe_surface", if completed == total then w else size, h)
            canvas.text(0, 0, if shift then "Translated Digit" else "Covered Digit", theme.text)
            local top = theme.row_height
            local cell = size / 28
            local base = if shift then 14 else cover / 2
            canvas.push_transform()
            canvas.translate(base * cell, top + base * cell)
            canvas.scale(cell)
            local hx, hy, drag = canvas.drag("object", x, y, {
                radius = if shift then size / 3 else cover * cell / 2,
                min_x = lo, max_x = hi, min_y = lo, max_y = hi, snap_x = 1, snap_y = 1,
            })
            canvas.pop_transform()
            if drag.changed then x, y = hx, hy end
            local data: TensorData = { shape = {28, 28}, dtype = "f32", values = image_values(digit, x, y, cover, shift) }
            canvas.image(0, top, size, size, data, { colormap = "greys", min = 0, max = 1 })
            local rx, ry = (if shift then 14 + x else x) * cell, top + (if shift then 14 + y else y) * cell
            if shift then canvas.circle(rx, ry, theme.space_3, theme.accent, theme.rule_width)
            else canvas.rect(rx, ry, cover * cell, cover * cell, theme.accent, theme.rule_width) end
            if completed < total then
                canvas.finish()
                ui.same_line(0, gap)
                ui.progress_bar(completed / total, string.format("%d / %d positions", completed, total))
                return
            end

            canvas.text(second, 0, if map_mode == 1 then "Correct-Class Probability" else "Predicted Class", theme.text)
            local map = table.create(side * side, 0)
            for i = 1, side * side do
                local row = scores[(if shift then digit * 9 else 0) + i]
                map[i] = if map_mode == 1 then row[label + 1] else top_class(row)
            end
            local hit = tensor_view.draw("response_map", second, top, size, size, map, {
                width = side, height = side, colormap = if map_mode == 1 then "viridis" else "turbo",
                min = 0, max = if map_mode == 1 then 1 else 9, colorbar = false, show_caption = false,
            })
            if hit.clicked and hit.col and hit.row then x, y = hit.col + lo, hit.row + lo end
            if hit.hovered and hit.col and hit.row then
                local row = scores[(if shift then digit * 9 else 0) + hit.row * side + hit.col + 1]
                ui.tooltip(string.format("(%+d, %+d)  P(%d)=%.3f  top=%d", hit.col + lo, hit.row + lo, label, row[label + 1], top_class(row)))
            end
            colorbar.draw(second, top + size + theme.space_2, size, theme.row_height * 2, if map_mode == 1 then "viridis" else "turbo", 0, if map_mode == 1 then 1 else 9)
            canvas.finish()
        end)
        state.set("probe_x", x)
        state.set("probe_y", y)
        local selected = (if shift then digit * 9 else 0) + (y - lo) * side + x - lo + 1
        publish(selected, count, shift, label, digit)
        ui.area("method", 0, 1 - method_h, 1, method_h, function()
            ui.text_muted(if shift then "Azulay & Weiss (JMLR 2019); Zhang (ICML 2019)" else "Zeiler & Fergus (ECCV 2014), Section 4.2")
            ui.text_muted(if shift then (if shown or scan then scan_label() else "Waiting for the first scan.") else string.format("%d / %d positions. Pause training for a full scan.", completed, total))
            ui.text_muted(if ctx.viewer_only then "Read-only view: model evaluation is unavailable." else "Drag the object, or select a map cell.")
        end)
        if not ctx.viewer_only and not shift then send(ctx.dt, digit, cover, side, shift, total, selected) end
    end,
}
