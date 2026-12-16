--!strict

local p1_buf: { number } = table.create(96 * 96, 0.0)
local p1_img: TensorData = { shape = { 96, 96 }, dtype = "f32", values = p1_buf }
local p1_order: { number } = table.create(64, 0)
local p1_energy: { number } = table.create(64, 0.0)
local p1_max: { number } = table.create(64, 0.0)
local p1_gmax = 1.0
local p1_active_pct = 0.0
for i = 1, 64 do
    p1_order[i] = i - 1
end

local zoom26_buf: { number } = table.create(26 * 26, 0.0)
local zoom26_img: TensorData = { shape = { 26, 26 }, dtype = "f32", values = zoom26_buf }
local zoom24_buf: { number } = table.create(24 * 24, 0.0)
local zoom24_img: TensorData = { shape = { 24, 24 }, dtype = "f32", values = zoom24_buf }
local zoom12_buf: { number } = table.create(12 * 12, 0.0)
local zoom12_img: TensorData = { shape = { 12, 12 }, dtype = "f32", values = zoom12_buf }

local filt_buf: { number } = table.create(9, 0.0)
local filt_img: TensorData = { shape = { 3, 3 }, dtype = "f32", values = filt_buf }

local last_p1_sig = ""

local function rebuild_pool1(vals: { number }, sort_energy: boolean): (number, number)
    local gmax = 1e-5
    local active = 0
    for c = 0, 63 do
        local base = c * 144
        local sum_v = 0.0
        local lmax = 0.0
        for i = 1, 144 do
            local v = vals[base + i]
            if v > 1e-5 then
                active += 1
            end
            if v > lmax then
                lmax = v
            end
            sum_v += v
        end
        p1_energy[c + 1] = sum_v / 144.0
        p1_max[c + 1] = lmax
        if lmax > gmax then
            gmax = lmax
        end
        p1_order[c + 1] = c
    end

    if sort_energy then
        table.sort(p1_order, function(a: number, b: number): boolean
            local ea = p1_energy[a + 1]
            local eb = p1_energy[b + 1]
            if ea == eb then
                return a < b
            end
            return ea > eb
        end)
    end

    for slot = 0, 63 do
        local ch = p1_order[slot + 1]
        local gx = slot % 8
        local gy = math.floor(slot / 8)
        local src_base = ch * 144
        local ox = gx * 12
        local oy = gy * 12
        for y = 0, 11 do
            local dst_row = (oy + y) * 96 + ox
            local src_row = src_base + y * 12
            for x = 0, 11 do
                p1_buf[dst_row + x + 1] = vals[src_row + x + 1]
            end
        end
    end
    return gmax, (active / 9216.0) * 100.0
end

-- Keep the complete accepted result while a newer stroke awaits its own reply.
local cached_id = ""
local cached: { [string]: TensorData } = {}

local function draw_status(accepted: string, updating: boolean, missing: boolean): ()
    local step = if accepted ~= "" then sources.tensor_step("eval_result") else nil
    local label = if accepted == "" then "No result at this step"
        elseif step then string.format("Step %d", step) else "Step unknown"
    if missing and accepted ~= "" then label = "Previous result. " .. label end
    local w = ui.avail_size()
    local h = ui.text_line_height() + 2
    canvas.begin("result_status", w, h)
    canvas.text(0, 0, label, theme.secondary, { size = theme.small_size })
    if updating and accepted ~= "" then canvas.rect_filled(0, h - 2, w, 2, theme.status_wait) end
    canvas.finish()
    if missing and accepted ~= "" then ui.text_muted("No result at this step") end
end

return {
    draw = function(ctx: UiContext): ()
        local pen = ctx.props and ctx.props.stroke
        local replay = not ctx.can_evaluate or not cursor.get().live
        local reply_id = sources.evaluation_id("eval_result")
        local accepted = if pen or replay then reply_id or "" else state_typed.str("draw_evaluation", "")
        if not pen and not replay and cached_id ~= accepted then
            cached_id = accepted
            table.clear(cached)
        end
        local function pick(id: string): TensorData?
            if pen then
                if reply_id and sources.evaluation_id(id) == reply_id then return sources.tensor(id) end
                return nil
            end
            if replay then
                if sources.evaluation_id(id) == reply_id then return sources.tensor(id) end
                return nil
            end
            if accepted == "" then return nil end
            if not cached[id] and sources.evaluation_id(id) == accepted then
                local tensor = sources.tensor(id)
                if tensor then cached[id] = tensor end
            end
            return cached[id]
        end
        local sel_layer = state_typed.str("selected_layer", "conv1")
        local sel_ch = state_typed.int("selected_channel", 0)
        local act_mode = state_typed.str("act_mode", "relu")
        local sort_mode = state_typed.str("sort_mode", "index")
        local cmap = state_typed.str("colormap", "magma")

        if pen and (accepted ~= "" or pen.missing) then
            draw_status(accepted, pen.updating, pen.missing)
        end

        local p1 = pick("eval_pool1")
        local c1 = pick("eval_conv1")
        local c2 = pick("eval_conv2")
        local filters = if pen and not pen.filter then nil else sources.tensor("conv1_filters")
        local probs = pick("eval_probs")

        local has_p1 = p1 ~= nil and p1.values ~= nil and #p1.values >= 9216
        local p_sig = accepted .. "|" .. sort_mode
        if probs and probs.values and #probs.values >= 10 then
            p_sig = string.format("%s|%.6f|%.6f|%.6f", if pen then p_sig else sort_mode,
                probs.values[1], probs.values[5], probs.values[9])
        end
        if has_p1 and p1 then
            local pv = p1.values
            p_sig = p_sig .. string.format("|%.5f|%.5f", pv[72], pv[4600])
            if p_sig ~= last_p1_sig then
                last_p1_sig = p_sig
                p1_gmax, p1_active_pct = rebuild_pool1(pv, sort_mode == "energy")
            end
        end

        if ui.begin_table("pool_split", 2, { borders = false, row_bg = false, resizable = false }) then
            local width, _ = ui.avail_size()
            ui.table_setup_column("Pool", width * 0.40)
            ui.table_setup_column("Detail")
            ui.table_next_row()
            ui.table_next_column()
            ui.text("pool1  64x12x12")
            if has_p1 then
                ui.text_muted(string.format("max %.2f  active %.0f%%", p1_gmax, p1_active_pct))
            else
                ui.text_muted(if ctx.can_evaluate then "64x12x12  waiting" else "Read-only view: model evaluation is unavailable.")
            end

            local aw1, ah1 = ui.avail_size()
            local side = math.clamp(math.min(math.floor(aw1) - 4, math.floor(ah1) - 4), 80, 340)

            local inp = canvas.begin("pool1_mosaic", side, side)
            local lp = canvas.local_pointer()
            local _sx, _sy, selection = canvas.drag("pool_select", lp.x, lp.y, { radius = 0 })
            canvas.rect_filled(0, 0, side, side, theme.deep)
            if has_p1 then
                canvas.image(0, 0, side, side, p1_img, {
                    colormap = cmap,
                    min = 0.0,
                    max = p1_gmax,
                })
            end

            local tile = side / 8.0
            local gcol = theme.with_alpha(theme.ground, 200)
            for i = 1, 7 do
                local pos = i * tile
                canvas.line(pos, 0, pos, side, gcol, 1.0)
                canvas.line(0, pos, side, pos, gcol, 1.0)
            end

            if sel_layer == "pool1" then
                for slot = 0, 63 do
                    if p1_order[slot + 1] == sel_ch then
                        local gx = slot % 8
                        local gy = math.floor(slot / 8)
                        canvas.rect(gx * tile + 1, gy * tile + 1, tile - 2, tile - 2, theme.accent, 2.0)
                        break
                    end
                end
            end

            if lp.hovered and has_p1 then
                local gx = math.clamp(math.floor(lp.x / tile), 0, 7)
                local gy = math.clamp(math.floor(lp.y / tile), 0, 7)
                local slot = gy * 8 + gx
                local hch = p1_order[slot + 1]
                canvas.rect(gx * tile + 1, gy * tile + 1, tile - 2, tile - 2, theme.text, 1.4)
                local badge = string.format("#%02d  max %.2f", hch, p1_max[hch + 1] or 0.0)
                local bw, bh = canvas.text_size(badge, { mono = true, size = theme.small_size })
                local bx = math.clamp(gx * tile + 4, 2, math.max(2, side - bw - 10))
                local by = math.clamp(gy * tile - bh - 6, 2, math.max(2, side - bh - 6))
                canvas.rect_filled(bx, by, bw + 8, bh + 4, theme.with_alpha(theme.plate, 235))
                canvas.rect(bx, by, bw + 8, bh + 4, theme.rule, 1.0)
                canvas.text(bx + 4, by + 2, badge, theme.text, { mono = true, size = theme.small_size })
                if selection.active or selection.released then
                    state.set("selected_layer", "pool1")
                    state.set("selected_channel", hch)
                end
            end
            canvas.rect(0, 0, side, side, theme.rule, 1.0)
            canvas.finish()

            ui.table_next_column()
            local layer_idx = if sel_layer == "conv2" then 2 elseif sel_layer == "pool1" then 3 else 1
            local next_li, li_ch = ui.segmented("##layer", layer_idx, { "conv1", "conv2", "pool1" })
            if li_ch then
                sel_layer = if next_li == 2 then "conv2" elseif next_li == 3 then "pool1" else "conv1"
                state.set("selected_layer", sel_layer)
            end

            local max_ch = if sel_layer == "conv1" then 31 else 63
            local ch = math.clamp(sel_ch, 0, max_ch)
            if ch ~= sel_ch then
                state.set("selected_channel", ch)
            end

            if ui.small_button("-") then
                local nc = if ch <= 0 then max_ch else ch - 1
                state.set("selected_channel", nc)
                ch = nc
            end
            ui.same_line(0, theme.space_1)
            if ui.small_button("+") then
                local nc = if ch >= max_ch then 0 else ch + 1
                state.set("selected_channel", nc)
                ch = nc
            end
            ui.same_line()
            ui.text_mono(string.format("#%02d/%02d", ch, max_ch))

            local z_side = 26
            local z_img = zoom26_img
            local z_buf = zoom26_buf
            local src_t: TensorData? = c1
            local signed_this = (act_mode == "signed") and (sel_layer ~= "pool1")

            if sel_layer == "conv2" then
                z_side = 24
                z_img = zoom24_img
                z_buf = zoom24_buf
                src_t = c2
            elseif sel_layer == "pool1" then
                z_side = 12
                z_img = zoom12_img
                z_buf = zoom12_buf
                src_t = p1
            end

            local slice_len = z_side * z_side
            local has_zoom = src_t ~= nil and src_t.values ~= nil and #src_t.values >= (ch + 1) * slice_len
            local z_min = 0.0
            local z_max = 1e-5
            local z_sum = 0.0
            local z_l2 = 0.0
            local z_active = 0

            if has_zoom and src_t then
                local sv = src_t.values
                local base = ch * slice_len
                z_min = 1e9
                local abs_max = 1e-5
                local pos_max = 1e-5
                for i = 1, slice_len do
                    local raw = sv[base + i]
                    local v = if signed_this then raw else (if raw > 0.0 then raw else 0.0)
                    z_buf[i] = v
                    if v < z_min then z_min = v end
                    if v > pos_max then pos_max = v end
                    local av = if v < 0 then -v else v
                    if av > abs_max then abs_max = av end
                    if raw > 1e-5 then z_active += 1 end
                    z_sum += v
                    z_l2 += v * v
                end
                z_max = if signed_this then abs_max else pos_max
            end

            local aw2, ah2 = ui.avail_size()
            local stats_h = 100
            local z_px = math.clamp(math.min(math.floor(aw2) - 4, math.floor(ah2) - stats_h), 48, 230)

            local z_cmap = if signed_this then "rdbu" else cmap
            local z_vmin = if signed_this then -z_max else 0.0

            canvas.begin("zoom_channel", z_px, z_px)
            local zlp = canvas.local_pointer()
            canvas.rect_filled(0, 0, z_px, z_px, theme.deep)
            if has_zoom then
                canvas.image(0, 0, z_px, z_px, z_img, {
                    colormap = z_cmap,
                    min = z_vmin,
                    max = z_max,
                })
                if zlp.hovered then
                    local tx = math.clamp(math.floor(zlp.x * z_side / z_px), 0, z_side - 1)
                    local ty = math.clamp(math.floor(zlp.y * z_side / z_px), 0, z_side - 1)
                    local tval = z_buf[ty * z_side + tx + 1] or 0.0
                    local px_step = z_px / z_side
                    canvas.rect(tx * px_step, ty * px_step, px_step, px_step, theme.accent, 1.5)
                    local tip = string.format("(%d,%d) %.3f", ty, tx, tval)
                    local bw, bh = canvas.text_size(tip, { mono = true, size = theme.small_size })
                    local bx = math.clamp(zlp.x + 8, 2, math.max(2, z_px - bw - 10))
                    local by = math.clamp(zlp.y - bh - 8, 2, math.max(2, z_px - bh - 6))
                    canvas.rect_filled(bx, by, bw + 8, bh + 4, theme.with_alpha(theme.plate, 235))
                    canvas.rect(bx, by, bw + 8, bh + 4, theme.rule, 1.0)
                    canvas.text(bx + 4, by + 2, tip, theme.text, { mono = true, size = theme.small_size })
                end
            end
            canvas.rect(0, 0, z_px, z_px, theme.accent, 1.0)
            canvas.finish()

            local info_w = math.max(80, math.floor(aw2) - 4)
            canvas.begin("ch_meta", info_w, if pen and sel_layer == "conv1" then 98 else 84)
            canvas.text(0, 0, string.format("%s #%02d (%dx%d)", sel_layer, ch, z_side, z_side), theme.text, { mono = true, size = theme.small_size })
            local text_x, stat_y = 0, 20
            if sel_layer == "conv1" and filters and #filters.values >= (ch + 1) * 9 then
                local fmax = 1e-4
                for i = 1, 9 do filt_buf[i] = filters.values[ch * 9 + i] fmax = math.max(fmax, math.abs(filt_buf[i])) end
                tensor_view.draw("filter", 0, 20, 48, 48, filt_img, { colormap = "rdbu", min = -fmax, max = fmax, colorbar = false, show_caption = false })
                text_x = 56
                if pen then
                    local filter_step = sources.tensor_step("conv1_filters")
                    canvas.text(0, 84, if filter_step then string.format("Filter step %d", filter_step) else "Filter step unknown",
                        theme.secondary, { mono = true, size = theme.small_size })
                end
            elseif pen and sel_layer == "conv1" then
                canvas.text(0, 20, "Filter unavailable", theme.secondary, { size = theme.small_size })
                stat_y = 36
            end
            if has_zoom then
                canvas.text(text_x, stat_y, string.format("max %.3f", z_max), theme.secondary, { mono = true, size = theme.small_size })
                canvas.text(text_x, stat_y + 14, string.format("mean %.3f", z_sum / slice_len), theme.secondary, { mono = true, size = theme.small_size })
                canvas.text(text_x, stat_y + 28, string.format("L2 %.3f", math.sqrt(z_l2)), theme.secondary, { mono = true, size = theme.small_size })
                canvas.text(text_x, stat_y + 42, string.format("active %.1f%%", z_active / slice_len * 100), theme.secondary, { mono = true, size = theme.small_size })
            end
            canvas.finish()

            ui.end_table()
        end
    end,
}
