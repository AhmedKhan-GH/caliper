--!strict

-- Zeiler and Fergus, ECCV 2014, Section 4.2 and Figure 7(d): a grey square moves over the image, and the
-- map shows the probability of the class as a function of the square position. The paper gives no square
-- size, fill or stride. Stride 1 and the fill at the mean pixel (0 in normalized input) are the zero
-- baseline of Ancona and others (ICLR 2018, Section 2.1). The square sizes are the receptive fields of the
-- input, conv1, conv2 and the pool of this model. Figure 7(d) draws each map from its own lowest to its own
-- highest value, with a colour bar for each row. The text states no scale, colour map or occluder size.
-- The scores request uses the exact input of its working full reply.
-- Its reply carries that full request ID as well as its own ID.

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
local TAG_MAX = 16777215
local KEY = "evidence"
local NO_RESULT = "No result at this step"
-- The retry for a lost transport follows mnist_transform_probe@3: one second, doubled up to thirty seconds.
local RETRY_START, RETRY_MAX = 1.0, 30.0

type Flight = { id: string, input_id: string, size: number, latest: number, ink: { number } }

type Shown = {
    id: string,
    input_id: string,
    ink: { number },
    latest: number,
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
local map_key = ""
local hover_col, hover_row = -1, -1
local next_tag = 1
local inflight: Flight? = nil
local sent_id, sent_size, sent_latest = "", 0, -1
local flight_age, retry_delay = 0.0, RETRY_START
local replay: Shown? = nil
local local_target: number? = nil
local target_run: string? = nil

local function input_pixels(result: TensorData): { number }
    local ink = table.create(784, 0.0)
    for i = 1, 784 do ink[i] = math.clamp(result.values[i + 1] * STD + MEAN, 0.0, 1.0) end
    return ink
end

local function request_scores(values: { number }, offset: number, input_id: string, size: number): string?
    local input = buffer.create(784 * 4)
    for i = 1, 784 do buffer.writef32(input, (i - 1) * 4, values[i + offset]) end
    local tag = next_tag
    next_tag = if next_tag >= TAG_MAX then 1 else next_tag + 1
    return cmd.run("run.eval", {
        shape = { 1, 1, 28, 28 },
        values = input,
        reply = "scores",
        key = KEY,
        tag = tag,
        expand = { occlude = { size = size, stride = 1, fill = 0 } },
    }, input_id)
end

local function send(result: TensorData, input_id: string, size: number, latest: number): ()
    local id = request_scores(result.values, 1, input_id, size)
    if not id then return end
    inflight = { id = id, input_id = input_id, size = size, latest = latest, ink = input_pixels(result) }
    sent_id, sent_size, sent_latest = input_id, size, latest
    flight_age = 0.0
end

local function decode(reply: TensorData?, flight: Flight, step: number?): Shown?
    if not reply or reply.truncated or #reply.shape ~= 2 or reply.shape[2] ~= COLS then return nil end
    local v = reply.values
    local tag = v[1]
    local side = 29 - flight.size
    local rows = 1 + side * side
    if reply.shape[1] ~= rows or #v ~= rows * COLS then return nil end
    for r = 0, rows - 1 do
        local base = r * COLS
        if v[base + 1] ~= tag then return nil end
        for c = 2, COLS do
            local x = v[base + c]
            if x ~= x or math.abs(x) == math.huge then return nil end
        end
    end
    local probs: { number } = table.create(CLASSES, 0.0)
    local pred = 0
    for c = 1, CLASSES do
        probs[c] = math.exp(v[2 + c])
        if probs[c] > probs[pred + 1] then pred = c - 1 end
    end
    return { id = flight.id, input_id = flight.input_id, ink = flight.ink, latest = flight.latest,
        size = flight.size, step = step or v[2], values = v, probs = probs, pred = pred }
end

local function decimals_for(range: number): number
    if range >= 0.001 then return 3 end
    return math.min(7, math.max(3, math.ceil(-math.log10(range)) + 1))
end

local function scale_width(): number
    local label_w = canvas.text_size(BAR_LABEL, { mono = true, size = theme.small_size })
    return theme.space_3 + theme.space_2 + label_w + theme.space_1
end

local function draw_header(w: number, record: Shown?, target: number, pinned: boolean, updating: boolean, note: string, native: boolean): ()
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
    if native then step_text ..= string.format("   %d px", record.size) end
    canvas.text(w - theme.space_2, h * 0.28,
        string.format("Target %d%s", target, if pinned then " pinned" else ""),
        theme.text, { mono = true, size = theme.small_size, align_x = 1.0, align_y = 0.5 })
    canvas.text(w - theme.space_2, h * 0.72, step_text,
        theme.faint, { mono = true, size = theme.small_size, align_x = 1.0, align_y = 0.5 })
    if updating and native then
        canvas.rect_filled(1, h - 3, w - 2, 2, theme.status_wait)
    elseif updating then
        local step_w = canvas.text_size(step_text, { mono = true, size = theme.small_size })
        canvas.text(w - theme.space_2 - step_w - theme.space_3, h * 0.72, "Updating", theme.status_wait,
            { size = theme.small_size, align_x = 1.0, align_y = 0.5 })
    end
    canvas.finish()
end

local function draw_bars(w: number, h: number, record: Shown?, target: number, pinned: boolean): (number, boolean, number?)
    canvas.begin("bars", w, h)
    local pointer = canvas.local_pointer()
    local slot = w / CLASSES
    local changed: number? = nil
    if pointer.clicked and record then
        local c = math.floor(pointer.x / slot)
        if c >= 0 and c < CLASSES then
            pinned = not pinned or c ~= target
            target = if pinned then c else record.pred
            changed = if pinned then c else -1
        end
    end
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
    return target, pinned, changed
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
        local opts: CanvasTextOpts = { mono = true, size = theme.small_size, align_y = 0.5 }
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
        local key = record.input_id .. ":" .. record.id .. ":" .. tostring(target)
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
            thumb_data.values = record.ink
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
        local pen = ctx.props and ctx.props.stroke
        local size_now = state_typed.int("square_size", DEFAULT_SIZE, 1, 6)
        if not table.find(SIZES, size_now) then size_now = DEFAULT_SIZE end
        local target_state = state_typed.int("target_class", -1, -1, 9)
        local frozen = not ctx.can_evaluate
        local held = not cursor.get().live
        local writable = not frozen and not held
        if target_run ~= ctx.run then
            target_run, local_target = ctx.run, nil
        end
        if frozen and not pen then target_state = local_target or target_state end
        local result = sources.tensor("eval_result")
        local result_id = sources.evaluation_id("eval_result")
        local reply = sources.tensor("eval_reply")
        local reply_id, parent_id = sources.evaluation_id("eval_reply")
        local reply_step = sources.tensor_step("eval_reply")
        local accepted = if pen then "" else state_typed.str("draw_evaluation", "")
        local pending = if pen then pen.updating else state_typed.bool("draw_updating", false)
        local latest = cursor.get().latest

        local result_ready = result and not result.truncated and #result.values == 795
        local record: Shown? = nil
        if pen or not writable then
            if result_ready and result and result_id and parent_id == result_id and reply_id and reply
                and not reply.truncated and #reply.shape == 2 and reply.shape[2] == COLS then
                if not replay or replay.id ~= reply_id or replay.input_id ~= result_id then
                    local side = math.floor(math.sqrt(math.max(0, reply.shape[1] - 1)) + 0.5)
                    if side >= 23 and side <= 28 then
                        replay = decode(reply, { id = reply_id, input_id = result_id, size = 29 - side,
                            latest = latest, ink = input_pixels(result) }, reply_step)
                    end
                end
                if replay and replay.id == reply_id and replay.input_id == result_id then record = replay end
            end
        else
            if accepted == "" then
                shown, inflight = nil, nil
                sent_id = ""
            end
            local flight = inflight
            if flight then
                if flight.id == reply_id and flight.input_id == parent_id then
                    if flight.input_id == accepted and flight.size == size_now then
                        local next_record = decode(reply, flight, reply_step)
                        if next_record then shown = next_record end
                    end
                    inflight = nil
                    flight_age, retry_delay = 0.0, RETRY_START
                else
                    flight_age += ctx.dt
                    if flight_age >= retry_delay then
                        retry_delay = math.min(retry_delay * 2, RETRY_MAX)
                        inflight = nil
                        sent_id = ""
                    end
                end
            end
            if shown and shown.input_id == accepted and shown.size == size_now then record = shown end
        end
        local missing = pen and pen.missing
        local note = if missing then NO_RESULT
            elseif frozen then "Read-only view: model evaluation is unavailable."
            elseif accepted == "" and not pending then "Draw a digit" else "Waiting for evidence"
        local pinned = target_state >= 0
        local target = if pinned then target_state elseif record then record.pred else -1
        local updating = record ~= nil and (if pen then pending else writable and (pending or record.latest ~= latest))

        local avail_w, avail_h = ui.avail_size()
        local w = math.max(160, math.floor(avail_w))
        local header_h = theme.row_height * 2
        local previous_note = missing and record ~= nil
        local controls_h = theme.row_height + theme.space_2 + (if previous_note then ui.text_line_height() else 0)
        local bars_min = theme.row_height * 5
        local gap = theme.space_3
        local scale_w = scale_width()
        local size = math.floor(math.clamp(math.min(w - scale_w - gap, avail_h - header_h - controls_h - bars_min - theme.row_height * 2), 100, 360))

        local control_size = if not writable and record then record.size else size_now
        local choice, changed = 4, false
        ui.disabled(not writable, function()
            choice, changed = ui.segmented("Square", table.find(SIZES, control_size) or 4, SIZE_NAMES)
        end)
        local choice_changed = writable and changed and SIZES[choice] ~= size_now
        if choice_changed then
            state.set("square_size", SIZES[choice])
            if not pen then record = nil end
        elseif writable then
            if pen then
                local work = pen.work
                if work then request_scores(work.values, 0, work.id, work.size) end
            elseif not inflight and result_ready and result and result_id and result_id == accepted
                and (result_id ~= sent_id or size_now ~= sent_size or latest ~= sent_latest) then
                send(result, result_id, size_now, latest)
            end
        end
        if previous_note then ui.text_muted("Previous result. " .. NO_RESULT) end
        ui.spacing()
        local header_x, header_y = ui.cursor_pos()
        ui.dummy(w, header_h)
        ui.spacing()
        local map_x, map_y = ui.cursor_pos()
        ui.dummy(size, size)
        ui.separator()
        local _, rem_h = ui.avail_size()
        local target_changed: number?
        target, pinned, target_changed = draw_bars(w, math.max(theme.row_height * 3, math.floor(rem_h) - 2), record, target, pinned)
        if target_changed ~= nil then
            if frozen and not pen then
                local_target = target_changed
            else
                state.set("target_class", target_changed)
            end
        end
        ui.set_cursor_pos(header_x, header_y)
        draw_header(w, record, target, pinned, updating, note, pen ~= nil)
        ui.set_cursor_pos(map_x, map_y)
        draw_map(size, record, target, note)
        ui.same_line(0, gap)
        draw_scale(scale_w, size, record)
    end,
}
