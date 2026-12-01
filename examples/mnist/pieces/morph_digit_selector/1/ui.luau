--!strict
local CLASS_LABELS: { string } = { "0", "1", "2", "3", "4", "5", "6", "7", "8", "9" }
local MODE_LABELS: { string } = { "Linear", "Aligned", "Sharp" }
local MODE_VALUES: { string } = { "linear", "aligned", "sharp" }

type PresetPair = { label: string, a: number, b: number }
local PRESETS: { PresetPair } = {
    { label = "4 -> 9", a = 4 * 8, b = 9 * 8 },
    { label = "3 -> 8", a = 3 * 8, b = 8 * 8 },
    { label = "7 -> 1", a = 7 * 8, b = 1 * 8 },
    { label = "5 -> 6", a = 5 * 8, b = 6 * 8 },
    { label = "0 -> 8", a = 0 * 8, b = 8 * 8 },
    { label = "2 -> 7", a = 2 * 8, b = 7 * 8 },
}

local CLASS_COLORS: { number } = {
    theme.rgba(92, 168, 240, 255),  -- 0
    theme.rgba(82, 206, 148, 255),  -- 1
    theme.rgba(235, 108, 102, 255), -- 2
    theme.rgba(176, 132, 242, 255), -- 3
    theme.rgba(74, 206, 224, 255),  -- 4
    theme.rgba(238, 186, 78, 255),  -- 5
    theme.rgba(236, 120, 178, 255), -- 6
    theme.rgba(164, 214, 92, 255),  -- 7
    theme.rgba(128, 152, 248, 255), -- 8
    theme.rgba(242, 142, 82, 255),  -- 9
}

local cached_bank: { number }? = nil
local cached_class_a = -1
local cached_class_b = -1
local tiles_a: { TensorData } = {}
local tiles_b: { TensorData } = {}
local last_hit_a: string? = nil
local last_hit_b: string? = nil

local function get_int_state(id: string, fallback: number): number
    local v = state.get(id)
    if type(v) == "number" then
        return math.floor(v + 0.5)
    end
    return fallback
end

local function get_num_state(id: string, fallback: number): number
    local v = state.get(id)
    if type(v) == "number" then
        return v
    end
    return fallback
end

local function get_str_state(id: string, fallback: string): string
    local v = state.get(id)
    if type(v) == "string" then
        return v
    end
    return fallback
end

local function extract_class_tiles(bank_vals: { number }, digit_cls: number): { TensorData }
    local out: { TensorData } = {}
    local row0 = digit_cls * 28
    for ex = 0, 7 do
        local col0 = ex * 28
        local pix: { number } = table.create(784, 0.0)
        for py = 0, 27 do
            local src_row = (row0 + py) * 224 + col0
            local dst_row = py * 28
            for px = 0, 27 do
                pix[dst_row + px + 1] = bank_vals[src_row + px + 1]
            end
        end
        out[ex + 1] = { shape = { 28, 28 }, dtype = "f32", values = pix }
    end
    return out
end

local function read_meta(meta_vals: { number }?, slot: number): (number, number, number, number)
    if not meta_vals or #meta_vals < 320 then
        return math.floor(slot / 8), math.floor(slot / 8), 0.0, slot
    end
    local base = slot * 4
    return math.floor(meta_vals[base + 1] + 0.5),
        math.floor(meta_vals[base + 2] + 0.5),
        meta_vals[base + 3],
        math.floor(meta_vals[base + 4] + 0.5)
end

local function draw_digit_grid(
    canvas_id: string,
    prefix: string,
    digit_cls: number,
    selected_ex: number,
    tiles: { TensorData },
    meta_vals: { number }?,
    avail_w: number
): (number?, number?)
    local gap = 5.0
    local pad = 3.0
    local cw = math.max(avail_w, 180.0)
    local cell = math.clamp(math.floor((cw - pad * 2.0 - gap * 3.0) / 4.0), 40, 68)
    local label_h = 14.0
    local row_h = cell + label_h
    local ch = pad * 2.0 + row_h * 2.0 + gap
    local total_w = cell * 4.0 + gap * 3.0
    local start_x = math.floor((cw - total_w) * 0.5)
    local cls_color = CLASS_COLORS[digit_cls + 1] or theme.accent

    local inp = canvas.begin(canvas_id, cw, ch)
    canvas.rect_filled(0, 0, cw, ch, theme.deep)
    canvas.rect(0.5, 0.5, cw - 1.0, ch - 1.0, theme.rule_faint, 1.0)

    local clicked_ex: number? = nil
    local hovered_ex: number? = nil

    for ex = 0, 7 do
        local col = ex % 4
        local row = math.floor(ex / 4)
        local x = start_x + col * (cell + gap)
        local y = pad + row * (row_h + gap)
        local hit_key = prefix .. tostring(ex)
        local is_sel = (ex == selected_ex)
        local is_hov = (inp.hit == hit_key)
        if is_hov then
            hovered_ex = ex
        end

        canvas.rect_filled(x, y, cell, cell, theme.ground, { id = hit_key })
        local td = tiles[ex + 1]
        if td then
            canvas.image(x + 2, y + 2, cell - 4, cell - 4, td, {
                colormap = "greys",
                min = 0.0,
                max = 1.0,
            })
        end

        local slot = digit_cls * 8 + ex
        local t_lbl, p_lbl, _conf, test_idx = read_meta(meta_vals, slot)
        local wrong = (p_lbl >= 0 and p_lbl ~= t_lbl)

        if is_sel then
            canvas.rect(x + 1.0, y + 1.0, cell - 2.0, cell - 2.0, cls_color, 2.5)
        elseif is_hov then
            canvas.rect(x + 0.5, y + 0.5, cell - 1.0, cell - 1.0, theme.text, 1.5)
        else
            canvas.rect(x + 0.5, y + 0.5, cell - 1.0, cell - 1.0, theme.rule, 1.0)
        end

        if wrong then
            canvas.circle_filled(x + cell - 6.0, y + 6.0, 3.5, theme.status_error)
        end

        local caption = if wrong
            then string.format("#%d ->%d", test_idx, p_lbl)
            else string.format("#%d", test_idx)
        local cap_col = if is_sel
            then cls_color
            elseif wrong then theme.error_text
            else theme.secondary
        canvas.text(x + cell * 0.5, y + cell + 1.0, caption, cap_col, {
            mono = true,
            size = 11,
            align_x = 0.5,
            align_y = 0.0,
        })

        if inp.clicked and is_hov then
            clicked_ex = ex
        end
    end

    local final_hit = canvas.finish()
    if prefix == "a_" then
        last_hit_a = final_hit
    else
        last_hit_b = final_hit
    end
    return clicked_ex, hovered_ex
end

return {
    draw = function(ctx: UiContext): ()
        local avail_w, _avail_h = ui.avail_size()

        -- Cache the fixed 80-digit probe atlas once to avoid re-decoding 62,720 floats every frame.
        if not cached_bank then
            local bank = sources.tensor("bank")
            if bank and #bank.values >= 62720 then
                cached_bank = bank.values
            end
        end

        local meta = sources.tensor("meta")
        local meta_vals: { number }? = if meta and #meta.values >= 320 then meta.values else nil

        local slot_a = math.clamp(get_int_state("digit_a", 32), 0, 79)
        local slot_b = math.clamp(get_int_state("digit_b", 72), 0, 79)
        local cls_a = math.floor(slot_a / 8)
        local ex_a = slot_a % 8
        local cls_b = math.floor(slot_b / 8)
        local ex_b = slot_b % 8
        local mode_str = get_str_state("morph_mode", "linear")

        if cached_bank then
            if cached_class_a ~= cls_a then
                tiles_a = extract_class_tiles(cached_bank, cls_a)
                cached_class_a = cls_a
            end
            if cached_class_b ~= cls_b then
                tiles_b = extract_class_tiles(cached_bank, cls_b)
                cached_class_b = cls_b
            end
        end

        -- Section 1: Quick Pairs & Morph Mode
        ui.text_muted("Presets")
        local btn_w = math.max(math.floor((avail_w - 16.0) / 3.0), 52)
        for i = 1, 6 do
            local p = PRESETS[i]
            if i ~= 1 and i ~= 4 then
                ui.same_line()
            end
            if ui.button(p.label, btn_w, 22) then
                state.set("digit_a", p.a)
                state.set("digit_b", p.b)
            end
        end

        local act_w = math.max(math.floor((avail_w - 8.0) / 2.0), 68)
        if ui.button("Swap A <-> B", act_w, 22) then
            state.set("digit_a", slot_b)
            state.set("digit_b", slot_a)
            local cur_a = get_num_state("morph_alpha", 0.5)
            state.set("morph_alpha", 1.0 - cur_a)
        end
        ui.same_line()
        if ui.button("Re-scan", act_w, 22) then
            local seq = get_int_state("rescan_seq", 0)
            state.set("rescan_seq", seq + 1)
        end

        local cur_mode_idx = 1
        for i = 1, 3 do
            if MODE_VALUES[i] == mode_str then
                cur_mode_idx = i
                break
            end
        end
        local next_mode_idx, mode_changed = ui.segmented("Morph", cur_mode_idx, MODE_LABELS)
        if mode_changed and MODE_VALUES[next_mode_idx] then
            state.set("morph_mode", MODE_VALUES[next_mode_idx])
        end

        ui.separator()

        -- Section 2: Start Digit A
        local inspect_a_slot = slot_a
        if last_hit_a and string.sub(last_hit_a, 1, 2) == "a_" then
            local hx = tonumber(string.sub(last_hit_a, 3))
            if hx and hx >= 0 and hx <= 7 then
                inspect_a_slot = cls_a * 8 + math.floor(hx)
            end
        end
        local ta, pa, ca, ia = read_meta(meta_vals, inspect_a_slot)
        ui.text("Start A")
        ui.same_line()
        ui.text_mono(string.format("digit %d  #%d  pred %d (%.1f%%)", ta, ia, pa, ca * 100.0))

        local next_ca, ca_changed = ui.segmented("##cls_a", cls_a + 1, CLASS_LABELS)
        if ca_changed then
            state.set("digit_a", (next_ca - 1) * 8 + ex_a)
        end

        if #tiles_a == 8 then
            local picked_a, _hov_a = draw_digit_grid("grid_a", "a_", cls_a, ex_a, tiles_a, meta_vals, avail_w)
            if picked_a ~= nil then
                state.set("digit_a", cls_a * 8 + picked_a)
            end
        else
            ui.text_muted("Waiting for probe bank...")
        end

        ui.separator()

        -- Section 3: Target Digit B
        local inspect_b_slot = slot_b
        if last_hit_b and string.sub(last_hit_b, 1, 2) == "b_" then
            local hx = tonumber(string.sub(last_hit_b, 3))
            if hx and hx >= 0 and hx <= 7 then
                inspect_b_slot = cls_b * 8 + math.floor(hx)
            end
        end
        local tb, pb, cb, ib = read_meta(meta_vals, inspect_b_slot)
        ui.text("Target B")
        ui.same_line()
        ui.text_mono(string.format("digit %d  #%d  pred %d (%.1f%%)", tb, ib, pb, cb * 100.0))

        local next_cb, cb_changed = ui.segmented("##cls_b", cls_b + 1, CLASS_LABELS)
        if cb_changed then
            state.set("digit_b", (next_cb - 1) * 8 + ex_b)
        end

        if #tiles_b == 8 then
            local picked_b, _hov_b = draw_digit_grid("grid_b", "b_", cls_b, ex_b, tiles_b, meta_vals, avail_w)
            if picked_b ~= nil then
                state.set("digit_b", cls_b * 8 + picked_b)
            end
        else
            ui.text_muted("Waiting for probe bank...")
        end

        ui.separator()

        -- Section 4: Boundary Summary & Live Run Telemetry
        local flip_a = get_num_state("flip_alpha", -1.0)
        local flip_f = get_int_state("flip_from", -1)
        local flip_t = get_int_state("flip_to", -1)
        local flip_p = get_num_state("flip_prob", 0.0)
        local flip_s = get_num_state("flip_slope", 0.0)
        local flip_n = get_int_state("flip_count", 0)

        ui.text("Boundary")
        if flip_n > 0 and flip_a >= 0.0 then
            ui.same_line()
            ui.text_mono(string.format("alpha* %.4f  (%d -> %d)", flip_a, flip_f, flip_t))
            ui.text_mono(string.format("p* %.1f%%   |dp/da| %.2f   flips %d", flip_p * 100.0, flip_s, flip_n))
            if ui.button("Jump to Flip alpha*", math.max(avail_w, 120), 22) then
                state.set("morph_alpha", flip_a)
            end
        elseif flip_n == 0 and flip_a < -0.5 then
            ui.same_line()
            ui.text_muted("Scanning...")
        else
            ui.same_line()
            ui.text_mono("No flip across [0, 1]")
        end

        ui.separator()

        local acc_s = sources.series("acc")
        local loss_s = sources.series("loss")
        local acc_txt = "--"
        local loss_txt = "--"
        if acc_s and #acc_s.y > 0 then
            local last_acc = acc_s.y[#acc_s.y]
            local pct = if last_acc <= 1.01 then last_acc * 100.0 else last_acc
            acc_txt = string.format("%.1f%%", pct)
        end
        if loss_s and #loss_s.y > 0 then
            loss_txt = string.format("%.3f", loss_s.y[#loss_s.y])
        end
        ui.text_muted("Run")
        ui.same_line()
        ui.text_mono(string.format("step %d   acc %s   loss %s", ctx.step or 0, acc_txt, loss_txt))
    end,
}
