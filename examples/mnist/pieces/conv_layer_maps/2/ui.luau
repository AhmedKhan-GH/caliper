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

local PALETTES: { string } = { "magma", "viridis", "inferno", "greys" }

-- conv1: 32 channels pooled 2x2 to 13x13, laid out 16x2 = 208x26 (5,408 px)
local c1_buf: { number } = table.create(208 * 26, 0.0)
local c1_img: TensorData = { shape = { 26, 208 }, dtype = "f32", values = c1_buf }
local c1_order: { number } = table.create(32, 0)
local c1_energy: { number } = table.create(32, 0.0)
local c1_max: { number } = table.create(32, 0.0)
local c1_global_max = 1.0
local c1_active_pct = 0.0

-- conv2: 64 channels pooled 2x2 to 12x12, laid out 16x4 = 192x48 (9,216 px)
-- Total image pixels per frame: 5,408 + 9,216 = 14,624 <= 16,384
local c2_buf: { number } = table.create(192 * 48, 0.0)
local c2_img: TensorData = { shape = { 48, 192 }, dtype = "f32", values = c2_buf }
local c2_order: { number } = table.create(64, 0)
local c2_energy: { number } = table.create(64, 0.0)
local c2_max: { number } = table.create(64, 0.0)
local c2_global_max = 1.0
local c2_active_pct = 0.0

for i = 1, 32 do
    c1_order[i] = i - 1
end
for i = 1, 64 do
    c2_order[i] = i - 1
end

local last_sig = ""

local function build_sig(c1: TensorData?, c2: TensorData?, probs: TensorData?, act_mode: string, sort_mode: string): string
    local p0 = 0.0
    local p3 = 0.0
    local p7 = 0.0
    local p9 = 0.0
    if probs and probs.values and #probs.values >= 10 then
        p0 = probs.values[1]
        p3 = probs.values[4]
        p7 = probs.values[8]
        p9 = probs.values[10]
    end
    local a1 = 0.0
    local a2 = 0.0
    if c1 and c1.values and #c1.values >= 21632 then
        a1 = c1.values[351] + c1.values[10800] + c1.values[21000]
    end
    if c2 and c2.values and #c2.values >= 36864 then
        a2 = c2.values[300] + c2.values[18400] + c2.values[36000]
    end
    return string.format("%s|%s|%.6f|%.6f|%.6f|%.6f|%.5f|%.5f", act_mode, sort_mode, p0, p3, p7, p9, a1, a2)
end

local function rebuild_mosaic(
    vals: { number },
    channels: number,
    src_h: number,
    src_w: number,
    grid_cols: number,
    out_buf: { number },
    order: { number },
    energies: { number },
    ch_maxes: { number },
    signed_mode: boolean,
    sort_energy: boolean
): (number, number)
    local dst_h = math.floor(src_h / 2)
    local dst_w = math.floor(src_w / 2)
    local ch_stride = src_h * src_w
    local pooled_n = dst_h * dst_w
    local temp_grid: { number } = table.create(channels * pooled_n, 0.0)

    local gmax = 1e-5
    local raw_pos = 0
    local total_raw = channels * ch_stride

    for c = 0, channels - 1 do
        local c_base = c * ch_stride
        local t_base = c * pooled_n
        local sum_e = 0.0
        local local_max = 0.0
        for dy = 0, dst_h - 1 do
            local r0 = c_base + (dy * 2) * src_w
            local r1 = r0 + src_w
            local tr = t_base + dy * dst_w
            for dx = 0, dst_w - 1 do
                local x0 = dx * 2
                local v0 = vals[r0 + x0 + 1]
                local v1 = vals[r0 + x0 + 2]
                local v2 = vals[r1 + x0 + 1]
                local v3 = vals[r1 + x0 + 2]
                if v0 > 1e-5 then raw_pos += 1 end
                if v1 > 1e-5 then raw_pos += 1 end
                if v2 > 1e-5 then raw_pos += 1 end
                if v3 > 1e-5 then raw_pos += 1 end
                local out_v = 0.0
                if signed_mode then
                    local best = v0
                    local best_a = if v0 < 0 then -v0 else v0
                    local a1 = if v1 < 0 then -v1 else v1
                    if a1 > best_a then
                        best = v1
                        best_a = a1
                    end
                    local a2 = if v2 < 0 then -v2 else v2
                    if a2 > best_a then
                        best = v2
                        best_a = a2
                    end
                    local a3 = if v3 < 0 then -v3 else v3
                    if a3 > best_a then
                        best = v3
                        best_a = a3
                    end
                    out_v = best
                    if best_a > local_max then
                        local_max = best_a
                    end
                    sum_e += best_a
                else
                    local m = 0.0
                    if v0 > m then m = v0 end
                    if v1 > m then m = v1 end
                    if v2 > m then m = v2 end
                    if v3 > m then m = v3 end
                    out_v = m
                    if m > local_max then
                        local_max = m
                    end
                    sum_e += m
                end
                temp_grid[tr + dx + 1] = out_v
            end
        end
        energies[c + 1] = sum_e / pooled_n
        ch_maxes[c + 1] = local_max
        if local_max > gmax then
            gmax = local_max
        end
        order[c + 1] = c
    end

    if sort_energy then
        table.sort(order, function(a: number, b: number): boolean
            local ea = energies[a + 1]
            local eb = energies[b + 1]
            if ea == eb then
                return a < b
            end
            return ea > eb
        end)
    end

    local out_w = grid_cols * dst_w
    for slot = 0, channels - 1 do
        local ch = order[slot + 1]
        local gx = slot % grid_cols
        local gy = math.floor(slot / grid_cols)
        local t_base = ch * pooled_n
        local ox = gx * dst_w
        local oy = gy * dst_h
        for dy = 0, dst_h - 1 do
            local dst_row = (oy + dy) * out_w + ox
            local src_row = t_base + dy * dst_w
            for dx = 0, dst_w - 1 do
                out_buf[dst_row + dx + 1] = temp_grid[src_row + dx + 1]
            end
        end
    end

    return gmax, (raw_pos / total_raw) * 100.0
end

local function draw_mosaic_band(
    layer_id: string,
    title_shape: string,
    img: TensorData,
    cols: number,
    rows: number,
    tile_s: number,
    order: { number },
    ch_maxes: { number },
    gmax: number,
    active_pct: number,
    has_data: boolean,
    signed_mode: boolean,
    cmap: string,
    sel_layer: string,
    sel_ch: number
): ()
    ui.text(layer_id)
    ui.same_line()
    if has_data then
        local sel_note = if sel_layer == layer_id then string.format("  selected #%02d", sel_ch) else ""
        ui.text_muted(string.format("%s  max %.2f  active %.0f%%%s", title_shape, gmax, active_pct, sel_note))
    else
        ui.text_muted(string.format("%s  waiting", title_shape))
    end

    local cw = math.max(64, cols * tile_s)
    local ch_px = math.max(32, rows * tile_s)
    local mosaic_cmap = if signed_mode then "rdbu" else cmap
    local vmin = if signed_mode then -gmax else 0.0
    local vmax = gmax

    local inp = canvas.begin(layer_id .. "_mosaic", cw, ch_px)
    local lp = canvas.local_pointer()
    local _sx, _sy, selection = canvas.drag(layer_id .. "_select", lp.x, lp.y, { radius = 0 })
    canvas.rect_filled(0, 0, cw, ch_px, theme.deep)
    if has_data then
        canvas.image(0, 0, cw, ch_px, img, {
            colormap = mosaic_cmap,
            min = vmin,
            max = vmax,
        })
    end

    local grid_col = theme.with_alpha(theme.ground, 200)
    for gx = 1, cols - 1 do
        local x = gx * tile_s
        canvas.line(x, 0, x, ch_px, grid_col, 1.0)
    end
    for gy = 1, rows - 1 do
        local y = gy * tile_s
        canvas.line(0, y, cw, y, grid_col, 1.0)
    end

    if sel_layer == layer_id then
        for slot = 0, cols * rows - 1 do
            if order[slot + 1] == sel_ch then
                local gx = slot % cols
                local gy = math.floor(slot / cols)
                canvas.rect(gx * tile_s + 1, gy * tile_s + 1, tile_s - 2, tile_s - 2, theme.accent, 2.0)
                break
            end
        end
    end

    if lp.hovered and has_data then
        local gx = math.clamp(math.floor(lp.x / tile_s), 0, cols - 1)
        local gy = math.clamp(math.floor(lp.y / tile_s), 0, rows - 1)
        local slot = gy * cols + gx
        if slot >= 0 and slot < #order then
            local hch = order[slot + 1]
            canvas.rect(gx * tile_s + 1, gy * tile_s + 1, tile_s - 2, tile_s - 2, theme.text, 1.4)
            local badge = string.format("%s #%02d  max %.2f", layer_id, hch, ch_maxes[hch + 1] or 0.0)
            local bw, bh = canvas.text_size(badge, { mono = true, size = theme.small_size })
            local bx = math.clamp(gx * tile_s + 4, 2, math.max(2, cw - bw - 10))
            local by = math.clamp(gy * tile_s - bh - 6, 2, math.max(2, ch_px - bh - 6))
            canvas.rect_filled(bx, by, bw + 8, bh + 4, theme.with_alpha(theme.plate, 238))
            canvas.rect(bx, by, bw + 8, bh + 4, theme.rule, 1.0)
            canvas.text(bx + 4, by + 2, badge, theme.text, { mono = true, size = theme.small_size })
            if selection.active or selection.released then
                state.set("selected_layer", layer_id)
                state.set("selected_channel", hch)
            end
        end
    end

    canvas.rect(0, 0, cw, ch_px, theme.rule, 1.0)
    canvas.finish()
end

return {
    draw = function(_ctx: UiContext): ()
        local act_mode = state_typed.str("act_mode", "relu")
        local sort_mode = state_typed.str("sort_mode", "index")
        local cmap = state_typed.str("colormap", "magma")
        local sel_layer = state_typed.str("selected_layer", "conv1")
        local sel_ch = state_typed.int("selected_channel", 0)

        local act_idx = if act_mode == "signed" then 2 else 1
        local next_act, act_ch = ui.segmented("##act", act_idx, { "ReLU", "Signed" })
        if act_ch then
            act_mode = if next_act == 2 then "signed" else "relu"
            state.set("act_mode", act_mode)
        end

        ui.same_line()
        local sort_idx = if sort_mode == "energy" then 2 else 1
        local next_sort, sort_ch = ui.segmented("##order", sort_idx, { "Index", "Active" })
        if sort_ch then
            sort_mode = if next_sort == 2 then "energy" else "index"
            state.set("sort_mode", sort_mode)
        end

        ui.same_line()
        local pal_idx = 1
        for i = 1, #PALETTES do
            if PALETTES[i] == cmap then
                pal_idx = i
                break
            end
        end
        local next_pal, pal_ch = ui.segmented("##palette", pal_idx, PALETTES)
        if pal_ch then
            cmap = PALETTES[next_pal] or "magma"
            state.set("colormap", cmap)
        end

        ui.separator()

        local decoded = decode_result(sources.tensor("eval_result"))
        local empty: { [string]: TensorData } = {}
        local tensors = if decoded then decoded.tensors else empty
        local c1 = tensors["conv1"]
        local c2 = tensors["conv2"]
        local probs = tensors["probabilities"]
        if decoded then
            state.set("conv_result_request", decoded.request_id)
            state.set("conv_result_step", decoded.step)
        end
        if state_typed.bool("draw_updating", false) then ui.text_muted("Updating") end
        local has_c1 = c1 ~= nil and c1.values ~= nil and #c1.values >= 21632
        local has_c2 = c2 ~= nil and c2.values ~= nil and #c2.values >= 36864

        local signed_mode = (act_mode == "signed")
        local sort_energy = (sort_mode == "energy")

        local sig = build_sig(c1, c2, probs, act_mode, sort_mode)
        if sig ~= last_sig then
            last_sig = sig
            if has_c1 and c1 then
                c1_global_max, c1_active_pct = rebuild_mosaic(
                    c1.values, 32, 26, 26, 16, c1_buf, c1_order, c1_energy, c1_max, signed_mode, sort_energy
                )
            end
            if has_c2 and c2 then
                c2_global_max, c2_active_pct = rebuild_mosaic(
                    c2.values, 64, 24, 24, 16, c2_buf, c2_order, c2_energy, c2_max, signed_mode, sort_energy
                )
            end
        end

        local aw, ah = ui.avail_size()
        local overhead_h = 56
        local tile_s = math.max(16, math.floor(math.min((aw - 4) / 16.0, math.max(96, ah - overhead_h) / 6.0)))

        draw_mosaic_band(
            "conv1",
            "32x26x26",
            c1_img,
            16,
            2,
            tile_s,
            c1_order,
            c1_max,
            c1_global_max,
            c1_active_pct,
            has_c1,
            signed_mode,
            cmap,
            sel_layer,
            sel_ch
        )

        ui.spacing()

        draw_mosaic_band(
            "conv2",
            "64x24x24",
            c2_img,
            16,
            4,
            tile_s,
            c2_order,
            c2_max,
            c2_global_max,
            c2_active_pct,
            has_c2,
            signed_mode,
            cmap,
            sel_layer,
            sel_ch
        )
    end,
}
