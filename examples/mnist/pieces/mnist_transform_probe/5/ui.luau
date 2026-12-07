--!strict

-- Zeiler and Fergus, ECCV 2014, Section 4.2: correct-class probability and top class.
-- The one-pixel shift probe moved into the Scores And Measures piece of Spatial Robustness; this piece keeps the
-- occlusion probe that Digit Occlusion still uses.
local MEAN, STD = 0.1307, 0.3081
-- Receptive fields of conv1, conv2, pool1, and the dense layer in this MNIST model.
local COVERS = { 3, 5, 6, 28 }
local COVER_NAMES = { "3 px: conv1", "5 px: conv2", "6 px: pool", "28 px: dense" }
local PALETTES = { "Viridis", "Cividis", "Magma", "Greys" }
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
local next_case, completed = 1, 0
local last_scores: { number } = {}
local last_case = -1
local last_step = -1
local map_mode = 1
local palette = 1

local function top_class(p: { number }): number
    local best = 1
    for c = 2, 10 do if p[c] > p[best] then best = c end end
    return best - 1
end

local function image_values(digit: number, x: number, y: number, cover: number): { number }
    local values = table.create(784, 0.0)
    local src = bank[math.floor(digit / PAGE_DIGITS) + 1]
    if not src then return values end
    for row = 0, 27 do
        for col = 0, 27 do
            local v = src.values[(digit % PAGE_DIGITS) * 784 + row * 28 + col + 1]
            if col >= x and col < x + cover and row >= y and row < y + cover then v = MEAN end
            values[row * 28 + col + 1] = v
        end
    end
    return values
end

local function coordinates(id: number, side: number): (number, number)
    local cell = (id - 1) % (side * side)
    return cell % side, math.floor(cell / side)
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

local function send(dt: number, digit: number, cover: number, side: number, total: number, selected: number): ()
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
        local x, y = coordinates(id, side)
        local values = image_values(digit, x, y, cover)
        for i, v in values do buffer.writef32(request, ((row - 1) * 784 + i - 1) * 4, (v - MEAN) / STD) end
    end
    local result = sources.tensor("eval_result")
    result_version = if result then result.generation or 0 else 0
    pending, pending_ids, pending_age, retry_delay = request, ids, 0, 1
    cmd.run("run.eval", { shape = { #ids, 1, 28, 28 }, values = request })
end

local function publish(selected: number, label: number, digit: number): ()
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

return {
    draw = function(ctx: UiContext): ()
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
        local controls_h = (theme.row_height * 4 + theme.space_2 * 3 + theme.space_1) / panel_h
        local method_h = (theme.row_height * 3 + theme.space_2) / panel_h
        ui.area("controls", 0, 0, 1, controls_h, function()
            local d, changed = ui.slider_int("Probe Digit", digit, 0, count - 1)
            if changed then digit = d state.set("probe_digit", d) end
            local c, changed_cover = ui.combo("Cover", choice, COVER_NAMES)
            if changed_cover then choice = c state.set("cover_index", c) end
            map_mode = ui.segmented("Map", map_mode, { "True-Class P", "Top Class" })
            ui.same_line()
            if ui.small_button("Rescan") then epoch = "" end
            if map_mode == 1 then palette = ui.combo("Colormap", palette, PALETTES) end
        end)
        local cover = COVERS[choice]
        local side = 29 - cover
        local total = side * side
        local lo, hi = 0, 28 - cover
        local x = state_typed.int("probe_x", 11, lo, hi)
        local y = state_typed.int("probe_y", 11, lo, hi)
        local key = string.format("occlusion:%d:%d:%d", model_step, digit, cover)
        if key ~= epoch then
            epoch, scores, pending, next_case, completed = key, {}, nil, 1, 0
        end
        receive(model_step)
        state.set("scan_step", model_step)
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
            canvas.text(0, 0, "Covered Digit", theme.text)
            local top = theme.row_height
            local cell = size / 28
            local base = cover / 2
            canvas.push_transform()
            canvas.translate(base * cell, top + base * cell)
            canvas.scale(cell)
            local hx, hy, drag = canvas.drag("object", x, y, {
                radius = cover * cell / 2,
                min_x = lo, max_x = hi, min_y = lo, max_y = hi, snap_x = 1, snap_y = 1,
            })
            canvas.pop_transform()
            if drag.changed then x, y = hx, hy end
            local data: TensorData = { shape = {28, 28}, dtype = "f32", values = image_values(digit, x, y, cover) }
            canvas.image(0, top, size, size, data, { colormap = "greys", min = 0, max = 1 })
            canvas.rect(x * cell, top + y * cell, cover * cell, cover * cell, theme.accent, theme.rule_width)
            if completed < total then
                canvas.finish()
                ui.same_line(0, gap)
                ui.progress_bar(completed / total, string.format("%d / %d positions", completed, total))
                return
            end

            canvas.text(second, 0, if map_mode == 1 then "Correct-Class Probability" else "Predicted Class", theme.text)
            local map = table.create(side * side, 0)
            for i = 1, side * side do
                local row = scores[i]
                map[i] = if map_mode == 1 then row[label + 1] else top_class(row)
            end
            local probability = map_mode == 1
            local cmap = if probability then string.lower(PALETTES[palette]) else "turbo"
            local low, high = 0, 9
            if probability then low, high = probability_map(map) end
            local hit = tensor_view.draw("response_map", second, top, size, size, map, {
                width = side, height = side, colormap = cmap,
                min = 0, max = if probability then 1 else 9, colorbar = false, show_caption = false,
            })
            if hit.clicked and hit.col and hit.row then x, y = hit.col + lo, hit.row + lo end
            if hit.hovered and hit.col and hit.row then
                local row = scores[hit.row * side + hit.col + 1]
                ui.tooltip(string.format("(%+d, %+d)  P(%d)=%.3f  top=%d", hit.col + lo, hit.row + lo, label, row[label + 1], top_class(row)))
            end
            local scale_y = top + size + theme.space_2
            if probability then
                draw_probability_scale(second, scale_y, size, cmap, low, high)
            else
                colorbar.draw(second, scale_y, size, theme.row_height * 2, cmap, 0, 9)
            end
            canvas.finish()
        end)
        state.set("probe_x", x)
        state.set("probe_y", y)
        local selected = (y - lo) * side + x - lo + 1
        publish(selected, label, digit)
        ui.area("method", 0, 1 - method_h, 1, method_h, function()
            ui.text_muted("Zeiler & Fergus (ECCV 2014), Section 4.2")
            ui.text_muted(string.format("%d / %d positions. Pause training for a full scan.", completed, total))
            ui.text_muted(if ctx.viewer_only then "Read-only view: model evaluation is unavailable." else "Drag the object, or select a map cell.")
        end)
        if not ctx.viewer_only then send(ctx.dt, digit, cover, side, total, selected) end
    end,
}
