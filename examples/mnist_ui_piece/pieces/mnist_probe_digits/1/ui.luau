--!strict

type SampleEntry = {
    slot: number,
    sample_idx: number,
    true_cls: number,
    pred_cls: number,
    pred_conf: number,
    true_conf: number,
}

type CachedTile = {
    slot: number,
    td: TensorData,
}

local tile_cache_sig = ""
local tile_cache: { CachedTile } = {}

local function get_num_state(id: string, fallback: number): number
    local v = state.get(id)
    if type(v) == "number" then
        return v
    end
    return fallback
end

local function clamp_int(v: number, lo: number, hi: number): number
    local r = math.floor(v + 0.5)
    if r < lo then
        return lo
    end
    if r > hi then
        return hi
    end
    return r
end

local function extract_tile(bank_vals: { number }, slot: number): TensorData
    local tr = math.floor(slot / 10)
    local tc = slot % 10
    local pixels: { number } = table.create(784, 0.0)
    local dst = 1
    for py = 0, 27 do
        local row_base = (tr * 28 + py) * 280 + tc * 28
        for px = 0, 27 do
            pixels[dst] = bank_vals[row_base + px + 1] or 0.0
            dst += 1
        end
    end
    return {
        dtype = "f32",
        shape = { 28, 28 },
        values = pixels,
    }
end

return {
    draw = function(ctx: UiContext): ()
        local avail_w, _avail_h = ui.avail_size()

        local sel_true = clamp_int(get_num_state("selected_true", 0), 0, 9)
        local sel_pred = clamp_int(get_num_state("selected_pred", -1), -1, 9)
        local linked = picks.selection("mnist_ctrl")
        if linked ~= nil and linked.fields ~= nil then
            local ft: number? = linked.fields.true_class
            local fp: number? = linked.fields.pred_class
            if ft ~= nil and sel_true == 0 and get_num_state("selected_true", -99) == -99 then
                sel_true = clamp_int(ft, 0, 9)
            end
            if fp ~= nil and sel_pred == -1 and get_num_state("selected_pred", -99) == -99 then
                sel_pred = clamp_int(fp, -1, 9)
            end
        end

        local cm = sources.tensor("confusion")
        local bank = sources.tensor("digit_bank")
        local meta = sources.tensor("digit_meta")

        local row_counts: { number } = table.create(10, 0)
        local row_total = 0
        local has_cm = false
        if cm and #cm.values >= 100 then
            has_cm = true
            for c = 0, 9 do
                local v = cm.values[sel_true * 10 + c + 1] or 0
                row_counts[c + 1] = v
                row_total += v
            end
        end

        local matched: { SampleEntry } = {}
        local bank_total = 0
        if meta and #meta.values >= 5 then
            local mvals = meta.values
            local slots = math.min(80, math.floor(#mvals / 5))
            for s = 0, slots - 1 do
                local b = s * 5
                local sidx = mvals[b + 1] or -1
                if sidx >= 0 then
                    bank_total += 1
                    local t_cls = clamp_int(mvals[b + 2] or -1, -1, 9)
                    local p_cls = clamp_int(mvals[b + 3] or -1, -1, 9)
                    local p_conf = math.clamp(mvals[b + 4] or 0.0, 0.0, 1.0)
                    local t_conf = math.clamp(mvals[b + 5] or 0.0, 0.0, 1.0)
                    if t_cls == sel_true and (sel_pred < 0 or p_cls == sel_pred) then
                        table.insert(matched, {
                            slot = s,
                            sample_idx = math.floor(sidx + 0.5),
                            true_cls = t_cls,
                            pred_cls = p_cls,
                            pred_conf = p_conf,
                            true_conf = t_conf,
                        })
                    end
                end
            end
        end

        if sel_pred >= 0 then
            local status = if sel_pred == sel_true then "Correct" else "Misclassified"
            ui.row(function(): ()
                ui.text(string.format("True %d -> Pred %d (%s)", sel_true, sel_pred, status))
                ui.dummy(8, 1)
                if ui.small_button("Show All Preds") then
                    sel_pred = -1
                    state.set("selected_pred", -1)
                    picks.select({
                        entity = "digit_samples",
                        row = sel_true,
                        column = -1,
                        index = sel_true,
                        fields = { true_class = sel_true, pred_class = -1 },
                    })
                end
            end)
        else
            ui.text(string.format("True %d (All Predictions)", sel_true))
        end

        if has_cm then
            if sel_pred >= 0 then
                local c_cnt = row_counts[sel_pred + 1] or 0
                local c_pct = if row_total > 0 then (100.0 * c_cnt) / row_total else 0.0
                ui.text_mono(string.format(
                    "Probe 512: %d of %d (%.1f%%)  |  Bank matches: %d",
                    math.floor(c_cnt + 0.5),
                    math.floor(row_total + 0.5),
                    c_pct,
                    #matched
                ))
            else
                local diag = row_counts[sel_true + 1] or 0
                local errs = row_total - diag
                local acc = if row_total > 0 then (100.0 * diag) / row_total else 0.0
                ui.text_mono(string.format(
                    "Correct: %d/%d (%.1f%%)  |  Errors: %d  |  Bank: %d",
                    math.floor(diag + 0.5),
                    math.floor(row_total + 0.5),
                    acc,
                    math.floor(errs + 0.5),
                    #matched
                ))
            end
        else
            ui.text_muted("Waiting for probe summary...")
        end

        ui.separator()

        if has_cm and row_total > 0 then
            ui.text_muted(string.format("Prediction breakdown for True %d (click a row to filter):", sel_true))
            if ui.begin_table("pred_breakdown", 4) then
                ui.table_setup_column("Predicted", 84)
                ui.table_setup_column("Count", 74)
                ui.table_setup_column("Share", 74)
                ui.table_setup_column("Outcome", 104)
                ui.table_headers_row()

                for c = 0, 9 do
                    local cnt = row_counts[c + 1] or 0
                    if cnt > 0.5 or c == sel_pred then
                        local pct = (100.0 * cnt) / row_total
                        local outcome = if c == sel_true then "Correct" else "Misclassified"
                        ui.table_next_row()
                        ui.table_next_column()
                        local is_sel = (sel_pred == c)
                        if ui.selectable(string.format("Pred %d##br_%d", c, c), is_sel) then
                            local next_p = if is_sel then -1 else c
                            sel_pred = next_p
                            state.set("selected_pred", next_p)
                            picks.select({
                                entity = "pred_breakdown",
                                row = sel_true,
                                column = next_p,
                                index = if next_p >= 0 then sel_true * 10 + next_p else sel_true,
                                value = cnt,
                                fields = { true_class = sel_true, pred_class = next_p },
                            })
                        end
                        ui.table_next_column()
                        ui.text_mono(string.format("%d/%d", math.floor(cnt + 0.5), math.floor(row_total + 0.5)))
                        ui.table_next_column()
                        ui.text_mono(string.format("%.1f%%", pct))
                        ui.table_next_column()
                        ui.text(outcome)
                    end
                end
                ui.end_table()
            end
            ui.separator()
        end

        local max_show = math.min(#matched, 12)
        if not bank or #bank.values < 62720 then
            ui.text_muted("Waiting for 28x28 probe digit bank...")
            return
        end

        if max_show == 0 then
            local cell_cnt = if has_cm and sel_pred >= 0 then (row_counts[sel_pred + 1] or 0) else 0
            if sel_pred >= 0 and cell_cnt < 0.5 then
                ui.text_muted(string.format("Zero probe samples match True %d -> Pred %d.", sel_true, sel_pred))
                ui.text_muted("Click a non-zero matrix cell or an accuracy bar to view digits.")
            else
                ui.text_muted(string.format("No matching examples in the %d-sample bank.", bank_total))
            end
            return
        end

        ui.text_muted(string.format("Showing %d of %d matching 28x28 probe digits:", max_show, #matched))
        ui.spacing()

        local sig_parts: { string } = {
            tostring(ctx.step or -1),
            tostring(sel_true),
            tostring(sel_pred),
            tostring(max_show),
        }
        for i = 1, max_show do
            local m = matched[i]
            table.insert(sig_parts, string.format("%d:%d:%.3f", m.slot, m.sample_idx, m.pred_conf))
        end
        local sig = table.concat(sig_parts, "|")
        if sig ~= tile_cache_sig then
            tile_cache = {}
            local bvals = bank.values
            for i = 1, max_show do
                local m = matched[i]
                table.insert(tile_cache, {
                    slot = m.slot,
                    td = extract_tile(bvals, m.slot),
                })
            end
            tile_cache_sig = sig
        end

        local cols = clamp_int(math.floor((avail_w + 8) / 148), 2, 4)
        local card_gap = 12
        local card_w = math.max(124, math.floor((avail_w - card_gap * (cols - 1)) / cols))
        local img_px = math.clamp(card_w - 28, 72, 108)

        for i = 1, max_show do
            local m = matched[i]
            local cached = tile_cache[i]
            local col_idx = (i - 1) % cols
            if col_idx > 0 then
                ui.same_line(col_idx * (card_w + card_gap), 0)
            elseif i > 1 then
                ui.spacing()
            end

            ui.group(function(): ()
                local img_in = ui.image("probe_tile_" .. tostring(i), cached.td, {
                    width = img_px,
                    height = img_px,
                    colormap = "greys",
                    min = 0.0,
                    max = 1.0,
                })
                local is_ok = (m.true_cls == m.pred_cls)
                if img_in.hovered then
                    ui.tooltip(string.format(
                        "Probe #%d\nTrue: %d  Pred: %d (%s)\nPred Conf: %.1f%%\nTrue Prob: %.1f%%",
                        m.sample_idx,
                        m.true_cls,
                        m.pred_cls,
                        if is_ok then "Correct" else "Misclassified",
                        m.pred_conf * 100.0,
                        m.true_conf * 100.0
                    ))
                end
                if img_in.clicked.left then
                    state.set("selected_true", m.true_cls)
                    state.set("selected_pred", m.pred_cls)
                    picks.select({
                        entity = "digit_tile",
                        row = m.true_cls,
                        column = m.pred_cls,
                        index = m.sample_idx,
                        value = m.pred_conf,
                        fields = { true_class = m.true_cls, pred_class = m.pred_cls },
                    })
                end

                ui.text_mono(string.format("#%d  T:%d P:%d", m.sample_idx, m.true_cls, m.pred_cls))
                if is_ok then
                    ui.text_muted(string.format("OK %.1f%%", m.pred_conf * 100.0))
                else
                    ui.text_mono(string.format("ERR %.0f%% (T %.0f%%)", m.pred_conf * 100.0, m.true_conf * 100.0))
                end
            end)
        end
    end,
}
