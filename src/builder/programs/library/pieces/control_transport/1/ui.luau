--!strict
-- Library component control_transport@1: Sternbild time-cursor transport bar.
-- Renders optional left title, step back, hold/play, step forward, live button,
-- playback speed selector, step status readout, and paused-run indicator chip.

local ELLIPSIS = utf8.char(8230)
local DEFAULT_SPEEDS: { number } = { 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000 }

local standalone_step: number = 40
local standalone_latest: number = 100
local standalone_live: boolean = true
local standalone_playing: boolean = false
local standalone_speed: number = 10

local function is_finite(v: number): boolean
    return v == v and math.abs(v) < math.huge
end

local function prop_string(props: { [string]: any }?, key: string, fallback: string): string
    if props == nil then
        return fallback
    end
    local v = props[key]
    if type(v) == "string" then
        return v
    end
    return fallback
end

local function prop_number(props: { [string]: any }?, key: string, fallback: number): number
    if props == nil then
        return fallback
    end
    local v = props[key]
    if type(v) == "number" and is_finite(v) then
        return v
    end
    return fallback
end

local function prop_bool(props: { [string]: any }?, key: string, fallback: boolean): boolean
    if props == nil then
        return fallback
    end
    local v = props[key]
    if type(v) == "boolean" then
        return v
    end
    return fallback
end

local function format_speed(speed: number): string
    if speed >= 10 or math.abs(speed - math.round(speed)) < 1e-9 then
        return string.format("%.0f/s", speed)
    end
    return string.format("%.1f/s", speed)
end

local function fit_with_ellipsis(text: string, max_width: number): string
    if text == "" or max_width <= 0 then
        return ""
    end
    if ui.text_width(text) <= max_width then
        return text
    end
    if ui.text_width(ELLIPSIS) > max_width then
        return ""
    end
    local cuts: { number } = {}
    local n = #text
    for i = 1, n - 1 do
        local next_byte = string.byte(text, i + 1)
        local cur_byte = string.byte(text, i)
        if bit32.band(next_byte, 192) ~= 128 and cur_byte ~= 32 then
            table.insert(cuts, i)
        end
    end
    local lo = 0
    local hi = #cuts
    while lo < hi do
        local mid = math.floor((lo + hi + 1) / 2)
        local candidate = string.sub(text, 1, cuts[mid]) .. ELLIPSIS
        if ui.text_width(candidate) <= max_width then
            lo = mid
        else
            hi = mid - 1
        end
    end
    if lo == 0 then
        return ELLIPSIS
    end
    return string.sub(text, 1, cuts[lo]) .. ELLIPSIS
end

local function draw(ctx: UiContext): ()
    if ctx.width <= 1 or ctx.height <= 1 then
        return
    end

    local props = ctx.props
    local has_props = props ~= nil

    local show_title = prop_bool(props, "show_title", true)
    local title = prop_string(props, "title", "Time")
    local has_history_host = prop_bool(props, "has_history_host", true)
    local has_kept = prop_bool(props, "has_kept", true)
    local live = prop_bool(props, "live", standalone_live)
    local playing = prop_bool(props, "playing", standalone_playing)
    local step = prop_number(props, "step", standalone_step)
    local latest = prop_number(props, "latest", standalone_latest)
    local speed = prop_number(props, "speed", standalone_speed)
    local run_paused = prop_bool(props, "run_paused", false)

    local pad = math.round((theme.space_1 + theme.space_2) * 0.5)
    local gap = math.round(theme.space_1)
    local frame_h = ui.frame_height()
    local line_h = ui.text_line_height()

    local x = 0
    local row_y = 0
    local row_h = ctx.height
    local right_edge = ctx.width

    if show_title then
        row_h = frame_h
        row_y = math.round(math.max(0, (ctx.height - frame_h) * 0.5))
        local title_want = ui.text_width(title) + 2 * pad
        local title_w = math.min(title_want, math.max(0, ctx.width * 0.35))
        if title_w > 0 and title ~= "" then
            local avail_title = math.max(0, title_w - pad)
            local shown_title = fit_with_ellipsis(title, avail_title)
            if shown_title ~= "" then
                local title_y = row_y + (row_h - line_h) * 0.5
                ui.set_cursor_pos(pad, title_y)
                ui.text_muted(shown_title)
                if shown_title ~= title and ui.item_hovered(true) then
                    ui.tooltip(title)
                end
            end
        end
        x = pad + title_w
        right_edge = ctx.width - pad
    end

    if not has_history_host then
        local rem_w = math.max(1, right_edge - x)
        ui.set_cursor_pos(x, row_y)
        canvas.begin("##no_history", rem_w, math.max(1, row_h))
        local msg = fit_with_ellipsis("No kept steps in this view", rem_w)
        if msg ~= "" then
            local _, mh = canvas.text_size(msg)
            canvas.text(0, (row_h - mh) * 0.5, msg, theme.faint)
        end
        canvas.finish()
        return
    end

    local function draw_btn(label: string, id_suffix: string, w: number, enabled: boolean, tip: string): boolean
        ui.set_cursor_pos(x, row_y)
        local pressed = false
        ui.disabled(not enabled, function()
            pressed = ui.button(label .. "###" .. id_suffix, w, row_h)
        end)
        if ui.item_hovered(true) then
            ui.tooltip(tip)
        end
        x = x + w + gap
        return pressed and enabled
    end

    local function text_button_w(text: string): number
        return ui.text_width(text) + 2 * pad
    end

    local square = row_h
    if draw_btn("<", "back", square, has_kept, "Step back") then
        if has_props then
            cmd.run("transport.act", { op = "back" })
        else
            standalone_live = false
            standalone_playing = false
            standalone_step = math.max(0, standalone_step - 1)
        end
    end

    local holding = live or playing
    local hold_label = if holding then "Hold" else "Play"
    local hold_tip = if holding then "Hold view" else "Play the kept steps toward the newest step"
    local hold_w = math.max(text_button_w("Hold"), text_button_w("Play"))
    if draw_btn(hold_label, "play", hold_w, has_kept, hold_tip) then
        if has_props then
            cmd.run("transport.act", { op = "play_hold" })
        elseif holding then
            standalone_live = false
            standalone_playing = false
        else
            standalone_playing = true
        end
    end

    if draw_btn(">", "forward", square, has_kept, "Step forward") then
        if has_props then
            cmd.run("transport.act", { op = "forward" })
        else
            standalone_live = false
            standalone_playing = false
            standalone_step = math.min(standalone_latest, standalone_step + 1)
        end
    end

    if draw_btn("Live", "live", text_button_w("Live"), not live, "Follow the newest step") then
        if has_props then
            cmd.run("transport.act", { op = "live" })
        else
            standalone_live = true
            standalone_playing = false
            standalone_step = standalone_latest
        end
    end

    -- Speed selector combo.
    local speeds: { number } = {}
    local labels: { string } = {}
    local cur_idx = 0
    for _, s in ipairs(DEFAULT_SPEEDS) do
        if cur_idx == 0 and math.abs(s - speed) < 1e-9 then
            cur_idx = #speeds + 1
        elseif cur_idx == 0 and speed > 0 and speed < s then
            table.insert(speeds, speed)
            table.insert(labels, format_speed(speed))
            cur_idx = #speeds
        end
        table.insert(speeds, s)
        table.insert(labels, format_speed(s))
    end
    if cur_idx == 0 then
        if speed > 0 then
            table.insert(speeds, speed)
            table.insert(labels, format_speed(speed))
            cur_idx = #speeds
        else
            cur_idx = 4
        end
    end

    -- The speed menu shows only while a placed cursor is held or replays. While the view follows the live
    -- run it is not drawn, and its width stays reserved so that the status readout does not move.
    local speed_w = text_button_w("1000/s") + row_h
    if not live then
        local combo_y = math.round(row_y + math.max(0, (row_h - frame_h) * 0.5))
        ui.set_cursor_pos(x, combo_y)
        ui.set_next_width(speed_w)
        local next_idx, speed_changed = ui.combo("###speed", cur_idx, labels)
        if ui.item_hovered(false) then
            ui.tooltip("Play speed in steps a second")
        end
        if speed_changed and next_idx >= 1 and next_idx <= #speeds then
            local chosen = speeds[next_idx]
            if has_props then
                cmd.run("transport.speed", { speed = chosen })
            else
                standalone_speed = chosen
            end
        end
    end
    x = x + speed_w + gap * 2

    local rem_w = right_edge - x
    if rem_w <= 4 then
        return
    end

    local status_text: string
    if not has_kept then
        status_text = "No kept steps yet"
    elseif live then
        status_text = "Live " .. tostring(math.round(step))
    else
        local prefix = if playing then "Playing " else "Held "
        status_text = prefix .. tostring(math.round(step)) .. " / " .. tostring(math.round(latest))
    end

    local shown_status = fit_with_ellipsis(status_text, rem_w)
    ui.set_cursor_pos(x, row_y)
    canvas.begin("##transport_status", rem_w, math.max(1, row_h))
    if shown_status ~= "" then
        local sw, sh = canvas.text_size(shown_status)
        local ty = (row_h - sh) * 0.5
        local status_col = if live then theme.text else theme.accent
        canvas.text(0, ty, shown_status, status_col)

        if run_paused and shown_status == status_text then
            local chip = "Run Paused"
            local cw, ch = canvas.text_size(chip)
            local chip_x = sw + gap * 3
            local chip_w = cw + 2 * gap
            if chip_x + chip_w <= rem_w then
                local chip_y = math.max(0, ty - 2)
                local chip_h = math.min(row_h - chip_y, ch + 4)
                canvas.rounded_rect_filled(chip_x, chip_y, chip_w, chip_h, 3, theme.plate)
                canvas.rounded_rect(chip_x, chip_y, chip_w, chip_h, 3, theme.rule, theme.rule_width)
                canvas.text(chip_x + gap, ty, chip, theme.secondary)
            end
        end
    end
    canvas.finish()
end

return {
    draw = draw,
}
