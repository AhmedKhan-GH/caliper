--!strict

-- Zeiler and Fergus, ECCV 2014, Section 4.2 and Figure 7(d): a grey square moves over the image, and the
-- map shows the probability of the class as a function of the square position. The paper gives no square
-- size, fill or stride. Stride 1 and the fill at the mean pixel (0 in normalized input) are the zero
-- baseline of Ancona and others (ICLR 2018, Section 2.1). The square sizes are the receptive fields of the
-- input, conv1, conv2 and the pool of this model. Figure 7(d) draws each map from its own lowest to its own
-- highest value, with a colour bar for each row. The text states no scale, colour map or occluder size.
-- This panel takes the input from the full evaluation that the layer panels show, and it keeps one scores request
-- of its own in flight, under the key "evidence". The newest input wins. The Digit Canvas panel publishes the
-- inputs that count in `draw_inputs`, and this panel shows a reply only for them.

-- Two values count as the same when they differ by less than 4 units of float32 epsilon (2^-23), the
-- precision of the log-probabilities in the reply.
local SAME_VALUE = 4 * 2 ^ -23
-- The colour bar prints three decimals. A range under 0.001 prints one digit more than the first digit at
-- which the two ends differ, up to seven, the digits that a float32 value holds.
local BAR_STEPS = 32
local BAR_LABEL = "0.0000000"
local MEAN, STD = 0.1307, 0.3081
local SIZES = { 1, 3, 5, 6 }
local SIZE_NAMES = { "1 px", "3 px", "5 px", "6 px" }
local DEFAULT_SIZE = 6
local COLS = 12 -- tag, model step, then ten log-probabilities
local CLASSES = 10
local INPUTS_KEPT = 16
local TAG_MAX = 16777215
local KEY = "evidence"
-- The retry for a lost transport follows mnist_transform_probe@3: one second, doubled up to thirty seconds.
local RETRY_START, RETRY_MAX = 1.0, 30.0

type Flight = { tag: number, hash: number, size: number, generation: number }

type Shown = {
    hash: number,
    size: number,
    step: number,
    values: { number },
    probs: { number },
    pred: number,
}

local thumb_data: TensorData = { shape = { 28, 28 }, dtype = "f32", values = table.create(784, 0.0) }
local map_data: TensorData = { shape = { 1, 1 }, dtype = "f32", values = { 0.0 } }
local map_raw: { number } = {}
local map_lo, map_hi = 0.0, 1.0
local map_flat = false
local bar_data: TensorData = { shape = { BAR_STEPS, 1 }, dtype = "f32", values = table.create(BAR_STEPS, 0.0) }
local bar_flat: TensorData = { shape = { BAR_STEPS, 1 }, dtype = "f32", values = table.create(BAR_STEPS, 1.0) }
for i = 1, BAR_STEPS do bar_data.values[i] = 1.0 - (i - 1) / (BAR_STEPS - 1) end

local shown: Shown? = nil
local shown_count = 0
local seen_generation = -1
local frozen_seen = -1
local map_key = ""
local hover_col, hover_row = -1, -1
-- The evaluated inputs of the full evaluations, by hash, for the thumbnail.
local inputs: { [number]: { number } } = {}
local input_order: { number } = {}
local seen_result_generation = -1
local next_tag = math.random(1, TAG_MAX)
local inflight: Flight? = nil
local sent_hash, sent_size, sent_latest = -1, 0, -1
local flight_age, retry_delay = 0.0, RETRY_START

local function input_hash_of(values: { number }): number
    local h = 7
    for i = 2, 785 do h = (h * 31 + math.floor(values[i] * 1000 + 0.5)) % 2147483629 end
    return h
end

local function remember_input(result: TensorData?): ()
    if not result or result.truncated or #result.values < 795 then return end
    local generation = result.generation or 0
    if generation == seen_result_generation then return end
    seen_result_generation = generation
    local h = input_hash_of(result.values)
    if inputs[h] then return end
    local pixels = table.create(784, 0.0)
    for i = 1, 784 do pixels[i] = math.clamp(result.values[i + 1] * STD + MEAN, 0.0, 1.0) end
    inputs[h] = pixels
    table.insert(input_order, h)
    if #input_order > INPUTS_KEPT then inputs[table.remove(input_order, 1) :: number] = nil end
end

local function in_list(list: string, value: number): boolean
    return list ~= "" and string.find("," .. list .. ",", "," .. string.format("%d", value) .. ",", 1, true) ~= nil
end

local function newest_hash(list: string): number
    local last = string.match(list, "(%d+)$")
    return if last then tonumber(last) :: number else -1
end

local function send(result: TensorData, hash: number, size: number, latest: number, generation: number): ()
    local input = buffer.create(784 * 4)
    for i = 1, 784 do buffer.writef32(input, (i - 1) * 4, result.values[i + 1]) end
    local tag = next_tag
    next_tag = if next_tag >= TAG_MAX then 1 else next_tag + 1
    cmd.run("run.eval", {
        shape = { 1, 1, 28, 28 },
        values = input,
        reply = "scores",
        key = KEY,
        tag = tag,
        expand = { occlude = { size = size, stride = 1, fill = 0 } },
    })
    inflight = { tag = tag, hash = hash, size = size, generation = generation }
    sent_hash, sent_size, sent_latest = hash, size, latest
    flight_age = 0.0
end

-- A reply counts only when it carries the tag of the request in flight, has a newer generation than at the
-- send, and has the shape and finite values of that request.
local function receive(reply: TensorData?): ()
    if not reply or reply.truncated then return end
    local generation = reply.generation or 0
    if generation == seen_generation then return end
    seen_generation = generation
    local flight = inflight
    if not flight or #reply.shape ~= 2 or reply.shape[2] ~= COLS then return end
    local v = reply.values
    local tag = v[1]
    if tag ~= flight.tag or generation <= flight.generation then return end
    local side = 29 - flight.size
    local rows = 1 + side * side
    if reply.shape[1] ~= rows or #v ~= rows * COLS then return end
    for r = 0, rows - 1 do
        local base = r * COLS
        if v[base + 1] ~= tag then return end
        for c = 2, COLS do
            local x = v[base + c]
            if x ~= x or math.abs(x) == math.huge then return end
        end
    end
    local probs: { number } = table.create(CLASSES, 0.0)
    local pred = 0
    for c = 1, CLASSES do
        probs[c] = math.exp(v[2 + c])
        if probs[c] > probs[pred + 1] then pred = c - 1 end
    end
    shown = { hash = flight.hash, size = flight.size, step = v[2], values = v, probs = probs, pred = pred }
    shown_count += 1
    map_key = ""
    inflight = nil
    flight_age, retry_delay = 0.0, RETRY_START
end

local function decimals_for(range: number): number
    if range >= 0.001 then return 3 end
    return math.min(7, math.max(3, math.ceil(-math.log10(range)) + 1))
end

local function scale_width(): number
    local label_w = canvas.text_size(BAR_LABEL, { mono = true, size = theme.small_size })
    return theme.space_3 + theme.space_2 + label_w + theme.space_1
end

local function draw_header(w: number, record: Shown?, target: number, pinned: boolean, updating: boolean, note: string): ()
    local h = theme.row_height * 2
    canvas.begin("header", w, h)
    canvas.rect_filled(0, 0, w, h, theme.plate)
    canvas.rect(0, 0, w, h, theme.rule, 1.0)
    if not record then
        canvas.text(theme.space_2, h * 0.5, note, theme.secondary, { size = theme.ui_size, align_y = 0.5 })
        canvas.finish()
        return
    end
    canvas.text(theme.space_2, h * 0.28, "PREDICTION", theme.secondary, { size = theme.small_size, align_y = 0.5 })
    canvas.text(theme.space_2, h * 0.72,
        string.format("%d   %.1f%%", record.pred, record.probs[record.pred + 1] * 100.0),
        theme.accent, { mono = true, size = theme.ui_size, align_y = 0.5 })
    local step_text = if record.step >= 0 then string.format("Step %d", record.step) else "Step unknown"
    canvas.text(w - theme.space_2, h * 0.28,
        string.format("Target %d%s", target, if pinned then " pinned" else ""),
        theme.text, { mono = true, size = theme.small_size, align_x = 1.0, align_y = 0.5 })
    canvas.text(w - theme.space_2, h * 0.72, step_text,
        theme.faint, { mono = true, size = theme.small_size, align_x = 1.0, align_y = 0.5 })
    if updating then
        local step_w = canvas.text_size(step_text, { mono = true, size = theme.small_size })
        canvas.text(w - theme.space_2 - step_w - theme.space_3, h * 0.72, "Updating", theme.status_wait,
            { size = theme.small_size, align_x = 1.0, align_y = 0.5 })
    end
    canvas.finish()
end

local function draw_bars(w: number, h: number, record: Shown?, target: number, pinned: boolean): ()
    canvas.begin("bars", w, h)
    local pointer = canvas.local_pointer()
    local slot = w / CLASSES
    local label_h = theme.row_height
    local top_h = theme.row_height
    local bar_max = math.max(1, h - label_h - top_h)
    for c = 0, CLASSES - 1 do
        local x = c * slot
        local is_pred = record ~= nil and c == record.pred
        if record then
            local p = record.probs[c + 1]
            local bar_h = math.max(1, p * bar_max)
            canvas.rect_filled(x + slot * 0.2, top_h + bar_max - bar_h, slot * 0.6, bar_h,
                if is_pred then theme.accent else theme.secondary)
            if p >= 0.005 then
                canvas.text(x + slot * 0.5, top_h + bar_max - bar_h - top_h * 0.5, string.format("%.0f", p * 100.0),
                    theme.faint, { mono = true, size = theme.small_size, align_x = 0.5, align_y = 0.5 })
            end
        end
        if c == target and pinned then
            canvas.rect(x + slot * 0.1, 1, slot * 0.8, h - 2, theme.text, 1.0)
        end
        canvas.text(x + slot * 0.5, top_h + bar_max + label_h * 0.5, string.format("%d", c),
            if is_pred then theme.text else theme.secondary,
            { mono = true, size = theme.small_size, align_x = 0.5, align_y = 0.5 })
    end
    canvas.finish()
    if pointer.clicked and record then
        local c = math.floor(pointer.x / slot)
        if c >= 0 and c < CLASSES then state.set("target_class", if pinned and c == target then -1 else c) end
    end
end

-- The colour bar of the map, and under it the thumbnail of the evaluated input with the hovered square.
-- Their place stays reserved, and they hold nothing without a map.
local function draw_scale(width: number, size: number, record: Shown?): ()
    canvas.begin("scale", width, size)
    if record then
        local cell = size / 28
        local offset = (record.size - 1) / 2
        local top = offset * cell
        local thumb = math.min(size * 0.3, width)
        local thumb_y = size - thumb
        local bottom = math.min(top + (29 - record.size) * cell, thumb_y - theme.space_2)
        local strip = theme.space_3
        canvas.rect_filled(0, thumb_y, thumb, thumb, theme.deep)
        canvas.image(0, thumb_y, thumb, thumb, thumb_data, { colormap = "greys", min = 0.0, max = 1.0 })
        if hover_col >= 0 then
            local unit = thumb / 28
            canvas.rect((hover_col + 0.0) * unit, thumb_y + (hover_row + 0.0) * unit, record.size * unit, record.size * unit,
                theme.accent, 1.2)
        end
        canvas.rect(0, thumb_y, thumb, thumb, theme.rule, 1.0)
        canvas.image(0, top, strip, bottom - top, if map_flat then bar_flat else bar_data,
            { colormap = "viridis", min = 0.0, max = 1.0 })
        canvas.rect(0, top, strip, bottom - top, theme.rule, 1.0)
        local x = strip + theme.space_2
        local opts = { mono = true, size = theme.small_size, align_y = 0.5 }
        local _, label_h = canvas.text_size("0", { mono = true, size = theme.small_size })
        local half_h = label_h * 0.5
        local y_min = half_h
        local y_max = math.max(half_h, size - half_h)
        if map_flat then
            canvas.text(x, math.clamp((top + bottom) * 0.5, y_min, y_max), string.format("%.3f", map_hi), theme.text, opts)
        else
            local d = decimals_for(map_hi - map_lo)
            local format = "%." .. d .. "f"
            local top_y = math.clamp(top, y_min, y_max)
            local bot_y = math.clamp(bottom, math.min(y_max, top_y + label_h), y_max)
            canvas.text(x, top_y, string.format(format, map_hi), theme.text, opts)
            canvas.text(x, bot_y, string.format(format, map_lo), theme.text, opts)
        end
    end
    canvas.finish()
end

local function draw_map(size: number, record: Shown?, target: number, note: string): ()
    local cell = size / 28
    canvas.begin("evidence", size, size)
    canvas.rect_filled(0, 0, size, size, theme.deep)
    if record then
        local side = 29 - record.size
        local offset = (record.size - 1) / 2
        local hover = canvas.local_pointer()
        local key = string.format("%d:%d", shown_count, target)
        if key ~= map_key then
            map_key = key
            local raw: { number } = table.create(side * side, 0.0)
            local lo: number = math.huge
            local hi: number = -math.huge
            for i = 1, side * side do
                local p = math.clamp(math.exp(record.values[i * COLS + 3 + target]), 0.0, 1.0)
                raw[i] = p
                lo = math.min(lo, p)
                hi = math.max(hi, p)
            end
            local range: number = hi - lo
            local flat = range < SAME_VALUE
            local values: { number } = table.create(side * side, 1.0)
            if not flat then
                for i = 1, side * side do values[i] = ((raw[i] :: number) - lo) / range end
            end
            local fresh: TensorData = { shape = { side, side }, dtype = "f32", values = values }
            map_raw, map_lo, map_hi, map_flat = raw, lo, hi, flat
            map_data = fresh
            local ink = inputs[record.hash]
            if ink then thumb_data.values = ink end
        end
        canvas.image(offset * cell, offset * cell, side * cell, side * cell, map_data, { colormap = "viridis", min = 0.0, max = 1.0 })
        local col, row = -1, -1
        if hover.hovered then
            local c = math.floor(hover.x / cell - offset)
            local r = math.floor(hover.y / cell - offset)
            if c >= 0 and c < side and r >= 0 and r < side then col, row = c, r end
        end
        if col >= 0 then
            canvas.rect((offset + col) * cell, (offset + row) * cell, cell, cell, theme.accent, 1.4)
        end
        hover_col, hover_row = col, row
        canvas.rect(0, 0, size, size, theme.rule, 1.0)
        canvas.finish()
        if col >= 0 then
            ui.tooltip(string.format("P(%d) = %.3f with the square at (%d, %d)", target, map_raw[row * side + col + 1], col, row))
        end
    else
        hover_col, hover_row = -1, -1
        -- The note wraps at word breaks to the width of the square.
        local lines: { string } = {}
        local line = ""
        for word in string.gmatch(note, "%S+") do
            local trial = if line == "" then word else line .. " " .. word
            if line ~= "" and canvas.text_size(trial, { size = theme.small_size }) > size - theme.space_3 then
                table.insert(lines, line)
                line = word
            else
                line = trial
            end
        end
        table.insert(lines, line)
        local line_h = theme.row_height
        local top = size * 0.5 - (#lines * line_h) * 0.5 + line_h * 0.5
        for i, text in lines do
            canvas.text(size * 0.5, top + (i - 1) * line_h, text, theme.secondary, { size = theme.small_size, align_x = 0.5, align_y = 0.5 })
        end
        canvas.rect(0, 0, size, size, theme.rule, 1.0)
        canvas.finish()
    end
end

return {
    draw = function(ctx: UiContext): ()
        local list = state_typed.str("draw_inputs", "")
        local size_now = state_typed.int("square_size", DEFAULT_SIZE, 1, 6)
        if not table.find(SIZES, size_now) then size_now = DEFAULT_SIZE end
        local target_state = state_typed.int("target_class", -1, -1, 9)

        -- Two modes. A live session shows the map only for an input that the pad counts and sends its own request.
        -- A frozen view (`ctx.can_evaluate` false) sends nothing and shows the stored reply as it is.
        local frozen = not ctx.can_evaluate
        local result = sources.tensor("eval_result")
        remember_input(result)
        local reply = sources.tensor("eval_reply")
        local reply_generation = if reply then reply.generation or 0 else 0
        if frozen and reply and not reply.truncated and #reply.shape == 2 and reply.shape[2] == COLS
            and reply_generation ~= frozen_seen then
            frozen_seen = reply_generation
            local side = math.floor(math.sqrt(reply.shape[1] - 1) + 0.5)
            local stored_hash = if result and not result.truncated and #result.values >= 795 then input_hash_of(result.values) else -1
            if side >= 23 and side <= 28 then
                inflight = { tag = reply.values[1], hash = stored_hash, size = 29 - side, generation = -1 }
                seen_generation = -1
            end
        end
        receive(reply)

        -- The input is the one in the full evaluation that the layer panels show, if the pad counts it.
        local input_hash = -1
        if result and not result.truncated and #result.values >= 795 then
            local h = input_hash_of(result.values)
            if in_list(list, h) then input_hash = h end
        end
        if list == "" and not frozen then inflight = nil end
        local latest = cursor.get().latest
        if inflight then
            flight_age += ctx.dt
            if flight_age >= retry_delay then
                retry_delay = math.min(retry_delay * 2, RETRY_MAX)
                inflight = nil
                sent_hash = -1
            end
        end
        if not inflight and result and input_hash >= 0 and not frozen
            and (input_hash ~= sent_hash or size_now ~= sent_size or latest ~= sent_latest) then
            send(result, input_hash, size_now, latest, reply_generation)
        end

        -- The map shows only for an input that the pad still counts and for the square that is chosen.
        local record = shown
        if record and not frozen and not (in_list(list, record.hash) and record.size == size_now) then record = nil end
        local note = if frozen then "Read-only view: model evaluation is unavailable." elseif list == "" then "Draw a digit" else "Waiting for evidence"
        local pinned = target_state >= 0
        local target = if pinned then target_state elseif record then record.pred else -1
        local updating = record ~= nil and not frozen and record.hash ~= newest_hash(list)

        local avail_w, avail_h = ui.avail_size()
        local w = math.max(160, math.floor(avail_w))
        local header_h = theme.row_height * 2
        local controls_h = theme.row_height + theme.space_2
        local bars_min = theme.row_height * 5
        local gap = theme.space_3
        local scale_w = scale_width()
        local size = math.floor(math.clamp(math.min(w - scale_w - gap, avail_h - header_h - controls_h - bars_min - theme.row_height * 2), 100, 360))

        local choice, choice_changed = ui.segmented("Square", table.find(SIZES, size_now) or 4, SIZE_NAMES)
        if choice_changed then state.set("square_size", SIZES[choice]) end
        ui.spacing()
        draw_header(w, record, target, pinned, updating, note)
        ui.spacing()
        draw_map(size, record, target, note)
        ui.same_line(0, gap)
        draw_scale(scale_w, size, record)
        ui.separator()
        local _, rem_h = ui.avail_size()
        draw_bars(w, math.max(theme.row_height * 3, math.floor(rem_h) - 2), record, target, pinned)
    end,
}
