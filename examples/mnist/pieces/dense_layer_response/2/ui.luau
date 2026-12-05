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

type LayerStats = {
    name: string,
    shape: string,
    mean_pos: number,
    peak: number,
    active_pct: number,
    selectable: boolean,
}

local stats: { LayerStats } = {
    { name = "conv1", shape = "32x26x26", mean_pos = 0.0, peak = 0.0, active_pct = 0.0, selectable = true },
    { name = "conv2", shape = "64x24x24", mean_pos = 0.0, peak = 0.0, active_pct = 0.0, selectable = true },
    { name = "pool1", shape = "64x12x12", mean_pos = 0.0, peak = 0.0, active_pct = 0.0, selectable = true },
    { name = "fc1", shape = "128", mean_pos = 0.0, peak = 0.0, active_pct = 0.0, selectable = false },
    { name = "fc2", shape = "10", mean_pos = 0.0, peak = 0.0, active_pct = 0.0, selectable = false },
}

local last_sig = ""
local fc1_active_cnt = 0
local fc1_max_val = 1.0
local fc1_abs_max = 1.0

local function sample_layer(vals: { number }?, stride: number): (number, number, number)
    if not vals or #vals == 0 then
        return 0.0, 0.0, 0.0
    end
    local n = #vals
    local count = 0
    local active = 0
    local sum_pos = 0.0
    local peak = 0.0
    for i = 1, n, stride do
        local v = vals[i]
        count += 1
        if v > 1e-5 then
            active += 1
            sum_pos += v
            if v > peak then
                peak = v
            end
        end
    end
    if count == 0 then
        return 0.0, 0.0, 0.0
    end
    return sum_pos / count, peak, (active / count) * 100.0
end

local function tensor_sig(t: TensorData?, min_len: number): string
    if not t or not t.values or #t.values < min_len then
        return "0"
    end
    local v = t.values
    local n = #v
    local i1 = math.floor(n * 0.17) + 1
    local i2 = math.floor(n * 0.43) + 1
    local i3 = math.floor(n * 0.71) + 1
    return string.format("1:%d:%.5f:%.5f:%.5f:%.5f:%.5f", n, v[1], v[i1], v[i2], v[i3], v[n])
end

return {
    draw = function(_ctx: UiContext): ()
        local act_mode = state_typed.str("act_mode", "relu")
        local cmap = state_typed.str("colormap", "magma")
        local sel_layer = state_typed.str("selected_layer", "conv1")

        local decoded = decode_result(sources.tensor("eval_result"))
        local empty: { [string]: TensorData } = {}
        local tensors = if decoded then decoded.tensors else empty
        local c1 = tensors["conv1"]
        local c2 = tensors["conv2"]
        local p1 = tensors["dropout1"]
        local fc1_post = tensors["dropout2"]
        local fc1_pre = tensors["fc1"]
        local fc2 = tensors["fc2"]
        local probs = tensors["probabilities"]
        if decoded then
            state.set("dense_result_request", decoded.request_id)
            state.set("dense_result_step", decoded.step)
        end
        if state_typed.bool("draw_updating", false) then ui.text_muted("Updating") end

        local has_fc1 = fc1_post ~= nil and fc1_post.values ~= nil and #fc1_post.values >= 128
        local has_fc1_pre = fc1_pre ~= nil and fc1_pre.values ~= nil and #fc1_pre.values >= 128
        local has_fc2 = fc2 ~= nil and fc2.values ~= nil and #fc2.values >= 10
        local has_probs = probs ~= nil and probs.values ~= nil and #probs.values >= 10

        local sig = act_mode
        if has_probs and probs then
            sig = string.format("%s|p:%.6f:%.6f:%.6f", sig, probs.values[1], probs.values[4], probs.values[8])
        else
            sig = sig .. "|p:0"
        end
        if has_fc2 and fc2 then
            sig = sig .. string.format("|f2:%.5f:%.5f", fc2.values[2], fc2.values[10])
        else
            sig = sig .. "|f2:0"
        end
        sig = sig
            .. "|c1:" .. tensor_sig(c1, 1)
            .. "|c2:" .. tensor_sig(c2, 1)
            .. "|p1:" .. tensor_sig(p1, 1)
            .. "|f1:" .. tensor_sig(fc1_post, 128)
            .. "|fp:" .. tensor_sig(fc1_pre, 128)

        if sig ~= last_sig then
            last_sig = sig
            local m1, pk1, a1 = sample_layer(if c1 then c1.values else nil, 4)
            stats[1].mean_pos = m1
            stats[1].peak = pk1
            stats[1].active_pct = a1

            local m2, pk2, a2 = sample_layer(if c2 then c2.values else nil, 4)
            stats[2].mean_pos = m2
            stats[2].peak = pk2
            stats[2].active_pct = a2

            local m3, pk3, a3 = sample_layer(if p1 then p1.values else nil, 2)
            stats[3].mean_pos = m3
            stats[3].peak = pk3
            stats[3].active_pct = a3

            local m4, pk4, a4 = sample_layer(if fc1_post then fc1_post.values else nil, 1)
            stats[4].mean_pos = m4
            stats[4].peak = pk4
            stats[4].active_pct = a4

            fc1_active_cnt = 0
            fc1_max_val = 1e-4
            fc1_abs_max = 1e-4
            if has_fc1 and fc1_post then
                for i = 1, 128 do
                    local v = fc1_post.values[i]
                    if v > 1e-5 then
                        fc1_active_cnt += 1
                    end
                    if v > fc1_max_val then
                        fc1_max_val = v
                    end
                end
            end
            if has_fc1_pre and fc1_pre then
                for i = 1, 128 do
                    local v = fc1_pre.values[i]
                    local av = if v < 0 then -v else v
                    if av > fc1_abs_max then
                        fc1_abs_max = av
                    end
                end
            end

            if has_fc2 and fc2 and has_probs and probs then
                local top_p = 0.0
                local peak_l = -1e9
                for i = 1, 10 do
                    local p = probs.values[i]
                    if p > top_p then top_p = p end
                    local lv = fc2.values[i]
                    if lv > peak_l then peak_l = lv end
                end
                stats[5].mean_pos = top_p
                stats[5].peak = peak_l
                stats[5].active_pct = top_p * 100.0
            end
        end

        local aw, ah = ui.avail_size()
        local w = math.max(180, math.floor(aw) - 2)
        local h = math.max(200, math.floor(ah))

        local flow_h = 68
        local f_inp = canvas.begin("layer_flow", w, flow_h)
        canvas.rect_filled(0, 0, w, flow_h, theme.ground)

        local arrow_w = 14
        local card_w = math.max(28, (w - arrow_w * 4) / 5.0)
        for i = 1, 5 do
            local st = stats[i]
            local x = (i - 1) * (card_w + arrow_w)
            local is_sel = st.selectable and (sel_layer == st.name)
            local card_id = "card_" .. st.name
            local is_hov = (f_inp.hit == card_id)
            local bg = if is_hov then theme.plate_hover else theme.plate
            local border = if is_sel then theme.accent elseif is_hov then theme.text else theme.rule

            canvas.rect_filled(x, 0, card_w, flow_h, bg, { id = card_id })
            canvas.rect(x, 0, card_w, flow_h, border, if is_sel then 1.5 else 1.0)

            local name_col = if is_sel then theme.accent else theme.text
            canvas.text(x + 6, 6, st.name, name_col, { mono = true, size = theme.small_size })
            canvas.text(x + 6, 20, st.shape, theme.faint, { mono = true, size = theme.small_size })

            local metric_str = if i == 5 then string.format("p %.0f%%", st.active_pct) else string.format("act %.0f%%", st.active_pct)
            canvas.text(x + 6, 36, metric_str, theme.secondary, { mono = true, size = theme.small_size })

            local bar_x = x + 6
            local bar_w = math.max(8, card_w - 12)
            local bar_y = flow_h - 12
            canvas.rect_filled(bar_x, bar_y, bar_w, 6, theme.deep)
            local fill_frac = math.clamp(st.active_pct / 100.0, 0.0, 1.0)
            local fill_col = if is_sel or i == 5 then theme.accent else theme.line
            canvas.rect_filled(bar_x, bar_y, bar_w * fill_frac, 6, fill_col)

            if i < 5 then
                local ax0 = x + card_w + 2
                local ax1 = x + card_w + arrow_w - 3
                local ay = flow_h * 0.5
                canvas.line(ax0, ay, ax1, ay, theme.secondary, 1.2)
                canvas.line(ax1 - 3, ay - 3, ax1, ay, theme.secondary, 1.2)
                canvas.line(ax1 - 3, ay + 3, ax1, ay, theme.secondary, 1.2)
            end

            if st.selectable and is_hov and f_inp.clicked then
                state.set("selected_layer", st.name)
            end
        end
        canvas.finish()

        ui.spacing()

        local signed_mode = (act_mode == "signed")
        local fc1_h = math.clamp(math.floor(h * 0.22), 40, 96)

        ui.text("fc1")
        ui.same_line()
        if has_fc1 then
            ui.text_muted(string.format("128 units  active %d/128 (%.0f%%)  max %.2f", fc1_active_cnt, (fc1_active_cnt / 128.0) * 100.0, fc1_max_val))
        else
            ui.text_muted("128 units  waiting")
        end

        canvas.begin("fc1_grid", w, fc1_h)
        local data = if signed_mode and has_fc1_pre then fc1_pre else fc1_post
        local grid = tensor_view.draw("fc1", 0, 0, w, fc1_h, if data then data.values else nil, {
            width = 16, height = 8, colormap = if signed_mode then "rdbu" else cmap,
            min = if signed_mode then -fc1_abs_max else 0,
            max = if signed_mode then fc1_abs_max else fc1_max_val,
            show_caption = false, colorbar = false,
        })
        canvas.finish()
        if grid.hovered and grid.row and grid.col then
            local unit = grid.row * 16 + grid.col
            local post = if has_fc1 and fc1_post then fc1_post.values[unit + 1] or 0 else 0
            local pre = if has_fc1_pre and fc1_pre then fc1_pre.values[unit + 1] or post else post
            ui.tooltip(string.format("fc1 #%03d  relu %.3f  raw %.3f", unit, post, pre))
        end

        ui.spacing()

        local top_d = -1
        local max_l = -1e9
        local second_l = -1e9
        local pos_max = 0.5
        local neg_max = 0.5
        local entropy = 0.0
        if has_fc2 and fc2 then
            for d = 0, 9 do
                local lv = fc2.values[d + 1] or 0.0
                if lv > max_l then
                    second_l = max_l
                    max_l = lv
                    top_d = d
                elseif lv > second_l then
                    second_l = lv
                end
                if lv > pos_max then pos_max = lv end
                if -lv > neg_max then neg_max = -lv end
            end
        end
        if has_probs and probs then
            for d = 0, 9 do
                local p = probs.values[d + 1] or 0.0
                if p > 1e-7 then
                    entropy -= p * math.log(p)
                end
            end
        end

        ui.text("fc2 logits")
        ui.same_line()
        if has_fc2 and top_d >= 0 then
            ui.text_muted(string.format("pred %d  margin %+.2f  H %.2f", top_d, max_l - second_l, entropy))
        else
            ui.text_muted("10 classes  waiting")
        end

        local _, rem_h = ui.avail_size()
        local fc2_h = math.max(32, math.floor(rem_h) - 2)
        canvas.begin("fc2_logits", w, fc2_h)
        canvas.rect_filled(0, 0, w, fc2_h, theme.deep)

        local top_m = theme.space_2
        local bot_m = theme.row_height
        local plot_h = math.max(1, fc2_h - top_m - bot_m)
        local pos_frac = math.clamp(pos_max / (pos_max + neg_max), 0.28, 0.72)
        local zero_y = top_m + plot_h * pos_frac
        local pos_space = math.max(8, zero_y - top_m)
        local neg_space = math.max(8, fc2_h - bot_m - zero_y)
        canvas.line(6, zero_y, w - 6, zero_y, theme.rule, 1.0)

        local slot_w = (w - 12) / 10.0
        local bar_w = math.max(8, slot_w - 8)
        local neg_col = theme.with_alpha(theme.series_color(1), 210)
        local pos_col = theme.with_alpha(theme.line, 195)

        if has_fc2 and fc2 then
            for d = 0, 9 do
                local lv = fc2.values[d + 1] or 0.0
                local cx = 6 + (d + 0.5) * slot_w
                local bx = cx - bar_w * 0.5
                local is_top = (d == top_d)

                if lv >= 0.0 then
                    local bh = (lv / pos_max) * pos_space
                    local col = if is_top then theme.accent else pos_col
                    canvas.rect_filled(bx, zero_y - bh, bar_w, math.max(1.5, bh), col)
                else
                    local bh = (-lv / neg_max) * neg_space
                    canvas.rect_filled(bx, zero_y, bar_w, math.max(1.5, bh), neg_col)
                end

                local lp = canvas.local_pointer()
                if lp.hovered and math.abs(lp.x - cx) < slot_w / 2 then ui.tooltip(string.format("Class %d: %+.3f", d, lv)) end
                local lbl_col = if is_top then theme.accent else theme.secondary
                canvas.text(cx, fc2_h - 14, string.format("%d", d), lbl_col, { mono = true, size = theme.mono_size, align_x = 0.5 })
            end
        end
        canvas.rect(0, 0, w, fc2_h, theme.rule, 1.0)
        canvas.finish()
    end,
}
