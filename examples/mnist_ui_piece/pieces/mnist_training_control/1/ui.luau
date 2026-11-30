--!strict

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

local function draw_plot_box(x1: number, y1: number, x2: number, y2: number, color: number, thickness: number): ()
    local px1, py1 = plot.plot_to_pixels(x1, y1)
    local px2, py2 = plot.plot_to_pixels(x2, y2)
    local rx = math.min(px1, px2)
    local ry = math.min(py1, py2)
    local rw = math.abs(px2 - px1)
    local rh = math.abs(py2 - py1)
    if rw > 0.5 and rh > 0.5 then
        plot.draw_rect(rx, ry, rw, rh, color, thickness)
    end
end

local function draw_plot_filled_box(x1: number, y1: number, x2: number, y2: number, color: number): ()
    local px1, py1 = plot.plot_to_pixels(x1, y1)
    local px2, py2 = plot.plot_to_pixels(x2, y2)
    local rx = math.min(px1, px2)
    local ry = math.min(py1, py2)
    local rw = math.abs(px2 - px1)
    local rh = math.abs(py2 - py1)
    if rw > 0.5 and rh > 0.5 then
        plot.draw_rect_filled(rx, ry, rw, rh, color)
    end
end

return {
    draw = function(ctx: UiContext): ()
        local avail_w, avail_h = ui.avail_size()

        local lr = math.clamp(get_num_state("lr", 1.0), 0.005, 2.0)
        local sel_true = clamp_int(get_num_state("selected_true", 0), 0, 9)
        local sel_pred = clamp_int(get_num_state("selected_pred", -1), -1, 9)

        local loss_s = sources.series("loss")
        local lr_s = sources.series("lr_series")
        local cm = sources.tensor("confusion")

        local last_loss_str = "--"
        local last_step_num = ctx.step or 0
        if loss_s and #loss_s.y > 0 then
            local n = #loss_s.y
            last_loss_str = string.format("%.4f", loss_s.y[n])
            if #loss_s.x >= n and loss_s.x[n] > last_step_num then
                last_step_num = math.floor(loss_s.x[n] + 0.5)
            end
        end

        local applied_lr_str = "--"
        if lr_s and #lr_s.y > 0 then
            applied_lr_str = string.format("%.4f", lr_s.y[#lr_s.y])
        end

        local row_totals: { number } = table.create(10, 0)
        local diag_counts: { number } = table.create(10, 0)
        local acc_xs: { number } = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }
        local acc_ys: { number } = table.create(10, 0)
        local total_probe = 0
        local total_correct = 0
        local cm_max = 1.0
        local has_cm = false

        if cm and #cm.values >= 100 then
            has_cm = true
            local vals = cm.values
            for r = 0, 9 do
                local rt = 0
                for c = 0, 9 do
                    local v = vals[r * 10 + c + 1] or 0
                    rt += v
                    if v > cm_max then
                        cm_max = v
                    end
                    if r == c then
                        diag_counts[r + 1] = v
                        total_correct += v
                    end
                end
                row_totals[r + 1] = rt
                total_probe += rt
                if rt > 0 then
                    acc_ys[r + 1] = (100.0 * diag_counts[r + 1]) / rt
                else
                    acc_ys[r + 1] = 0.0
                end
            end
        end

        local probe_acc_str = "--"
        if total_probe > 0 then
            probe_acc_str = string.format(
                "%.1f%% (%d/%d)",
                (100.0 * total_correct) / total_probe,
                math.floor(total_correct + 0.5),
                math.floor(total_probe + 0.5)
            )
        end

        ui.text_mono(string.format(
            "Step %d  |  Loss %s  |  Applied LR %s  |  Probe Acc %s",
            last_step_num,
            last_loss_str,
            applied_lr_str,
            probe_acc_str
        ))

        local next_lr, lr_changed = ui.slider("Learning Rate", lr, 0.005, 2.0, {
            logarithmic = true,
            format = "%.4f",
        })
        if lr_changed then
            lr = math.clamp(next_lr, 0.005, 2.0)
            state.set("lr", lr)
        end

        local function draw_lr_buttons(): ()
            if ui.small_button("LR 0.10") then
                lr = 0.10
                state.set("lr", lr)
            end
            if ui.small_button("LR 0.25") then
                lr = 0.25
                state.set("lr", lr)
            end
            if ui.small_button("LR 1.00") then
                lr = 1.00
                state.set("lr", lr)
            end
            if ui.button("Apply LR") then
                cmd.run("run.set_param", { name = "lr", value = lr })
            end
        end

        local function draw_run_buttons(): ()
            if ui.button("Pause") then
                cmd.run("run.pause", { op = "pause" })
            end
            if ui.button("Step") then
                cmd.run("run.pause", { op = "step", count = 1 })
            end
            if ui.button("Resume") then
                cmd.run("run.pause", { op = "resume" })
            end
        end

        if avail_w >= 500 then
            ui.row(function(): ()
                draw_lr_buttons()
                ui.dummy(8, 1)
                draw_run_buttons()
            end)
        else
            ui.row(draw_lr_buttons)
            ui.row(draw_run_buttons)
        end

        ui.separator()

        local loss_h = math.clamp(math.floor(avail_h * 0.24), 130, 185)
        if plot.begin("Training NLL Loss", {
            height = loss_h,
            x_label = "Step",
            y_label = "NLL Loss",
            legend = false,
        }) then
            if loss_s and #loss_s.y > 0 then
                plot.line("NLL Loss", loss_s.x, loss_s.y, {
                    color = theme.accent,
                    line_weight = 1.75,
                })
            end
            plot.finish()
        end

        ui.spacing()

        local side_by_side = avail_w >= 580
        local gap = 18
        local cm_w = side_by_side and math.floor((avail_w - gap) * 0.51) or avail_w
        local bar_w = side_by_side and math.max(215, avail_w - cm_w - gap) or avail_w
        local rem_h = avail_h - loss_h - 150
        local chart_h = side_by_side and math.clamp(rem_h, 255, 375) or 255

        local cm_hover_text: string? = nil
        local bar_hover_text: string? = nil

        local function draw_confusion_section(): ()
            if plot.begin("Probe Confusion Matrix (512)", {
                width = cm_w,
                height = chart_h,
                x_label = "Predicted Digit",
                y_label = "True Digit",
                x_min = -0.8,
                x_max = 10.0,
                y_min = -0.85,
                y_max = 10.8,
                legend = false,
            }) then
                if cm and has_cm then
                    plot.heatmap("cm", cm, {
                        colormap = "magma",
                        scale_min = 0.0,
                        scale_max = cm_max,
                        x_min = 0.0,
                        y_min = 0.0,
                        x_max = 10.0,
                        y_max = 10.0,
                    })

                    local label_color = theme.secondary
                    for d = 0, 9 do
                        local lx, ly = plot.plot_to_pixels(-0.48, 9.5 - d)
                        local row_col = (d == sel_true) and theme.accent or label_color
                        plot.draw_text(lx - 4, ly - 6, tostring(d), row_col, true)

                        local cx, cy = plot.plot_to_pixels(d + 0.5, 10.42)
                        local col_col = (d == sel_pred) and theme.accent or label_color
                        plot.draw_text(cx - 4, cy - 6, tostring(d), col_col, true)
                    end

                    local vals = cm.values
                    local err_border = theme.with_alpha(theme.warning, 210)
                    for r = 0, 9 do
                        for c = 0, 9 do
                            local v = vals[r * 10 + c + 1] or 0
                            if v > 0.5 then
                                local iv = math.floor(v + 0.5)
                                local cx, cy = plot.plot_to_pixels(c + 0.5, 9.5 - r)
                                local s = tostring(iv)
                                local tx = cx - (#s * 3.5)
                                local ty = cy - 6
                                local norm = v / cm_max
                                local txt_col = if r ~= c
                                    then theme.warning
                                    elseif norm > 0.55 then theme.deep
                                    else theme.text
                                plot.draw_text(tx, ty, s, txt_col, true)
                                if r ~= c then
                                    draw_plot_box(c + 0.04, 9 - r + 0.04, c + 0.96, 10 - r - 0.04, err_border, 1.5)
                                end
                            end
                        end
                    end

                    local sel_outline = theme.accent
                    local sel_inner = theme.rgba(255, 255, 255, 220)
                    if sel_pred >= 0 then
                        draw_plot_box(sel_pred, 9 - sel_true, sel_pred + 1, 10 - sel_true, sel_outline, 2.5)
                        draw_plot_box(
                            sel_pred + 0.06,
                            9 - sel_true + 0.06,
                            sel_pred + 0.94,
                            10 - sel_true - 0.06,
                            sel_inner,
                            1.0
                        )
                    else
                        draw_plot_box(0, 9 - sel_true, 10, 10 - sel_true, sel_outline, 2.5)
                    end

                    if plot.hovered() then
                        local mx, my = plot.mouse_pos()
                        if mx >= 0.0 and mx < 10.0 and my >= 0.0 and my < 10.0 then
                            local hc = clamp_int(math.floor(mx), 0, 9)
                            local hr = clamp_int(9 - math.floor(my), 0, 9)
                            local hv = vals[hr * 10 + hc + 1] or 0
                            local hrt = row_totals[hr + 1] or 0
                            local hpct = if hrt > 0 then (100.0 * hv) / hrt else 0.0
                            local hov_col = theme.with_alpha(theme.text, 200)
                            draw_plot_box(hc + 0.02, 9 - hr + 0.02, hc + 0.98, 10 - hr - 0.02, hov_col, 1.5)
                            cm_hover_text = string.format(
                                "Hover: T%d -> P%d | %d/%d (%.1f%%)",
                                hr,
                                hc,
                                math.floor(hv + 0.5),
                                math.floor(hrt + 0.5),
                                hpct
                            )
                        end
                    end

                    local clicked, px, py = plot.clicked()
                    if clicked then
                        if px >= 0.0 and px < 10.0 and py >= 0.0 and py < 10.0 then
                            local cc = clamp_int(math.floor(px), 0, 9)
                            local cr = clamp_int(9 - math.floor(py), 0, 9)
                            local cv = vals[cr * 10 + cc + 1] or 0
                            sel_true = cr
                            sel_pred = cc
                            state.set("selected_true", cr)
                            state.set("selected_pred", cc)
                            picks.select({
                                entity = "confusion_matrix",
                                row = cr,
                                column = cc,
                                index = cr * 10 + cc,
                                value = cv,
                                fields = { true_class = cr, pred_class = cc },
                            })
                        elseif px >= -0.8 and px < 0.0 and py >= 0.0 and py < 10.0 then
                            local cr = clamp_int(9 - math.floor(py), 0, 9)
                            sel_true = cr
                            sel_pred = -1
                            state.set("selected_true", cr)
                            state.set("selected_pred", -1)
                            picks.select({
                                entity = "confusion_matrix",
                                row = cr,
                                column = -1,
                                index = cr,
                                value = acc_ys[cr + 1],
                                fields = { true_class = cr, pred_class = -1 },
                            })
                        end
                    end
                end
                plot.finish()
            end

            if cm_hover_text then
                ui.tooltip(cm_hover_text)
                ui.text_mono(cm_hover_text)
            elseif has_cm and cm then
                local rt = row_totals[sel_true + 1] or 0
                if sel_pred >= 0 then
                    local cv = cm.values[sel_true * 10 + sel_pred + 1] or 0
                    local pct = if rt > 0 then (100.0 * cv) / rt else 0.0
                    ui.text_mono(string.format(
                        "Selected: T%d -> P%d | %d/%d (%.1f%%)",
                        sel_true,
                        sel_pred,
                        math.floor(cv + 0.5),
                        math.floor(rt + 0.5),
                        pct
                    ))
                else
                    local dg = diag_counts[sel_true + 1] or 0
                    local pct = if rt > 0 then (100.0 * dg) / rt else 0.0
                    ui.text_mono(string.format(
                        "Selected: T%d all | %d/%d (%.1f%%)",
                        sel_true,
                        math.floor(dg + 0.5),
                        math.floor(rt + 0.5),
                        pct
                    ))
                end
            else
                ui.text_muted("Waiting for probe confusion matrix...")
            end
        end

        local function draw_accuracy_section(): ()
            if plot.begin("Per-Class Probe Accuracy (%)", {
                width = bar_w,
                height = chart_h,
                x_label = "True Digit",
                y_label = "Accuracy (%)",
                x_min = -0.8,
                x_max = 9.8,
                y_min = 0.0,
                y_max = 109.0,
                legend = false,
            }) then
                if has_cm then
                    plot.hline("100%", { 100.0 }, { color = theme.rule, line_weight = 1.0 })
                    plot.bars("Class Accuracy", acc_xs, acc_ys, {
                        color = theme.accent,
                        bar_size = 0.65,
                    })

                    local sel_val = acc_ys[sel_true + 1] or 0.0
                    draw_plot_filled_box(
                        sel_true - 0.36,
                        0.0,
                        sel_true + 0.36,
                        107.0,
                        theme.with_alpha(theme.accent, 34)
                    )
                    draw_plot_box(
                        sel_true - 0.36,
                        0.0,
                        sel_true + 0.36,
                        math.max(sel_val, 3.0),
                        theme.rgba(255, 255, 255, 235),
                        2.0
                    )

                    local sx, sy = plot.plot_to_pixels(sel_true, math.min(sel_val + 4.5, 105.0))
                    local lim = plot.limits()
                    local left_px, _ = plot.plot_to_pixels(lim.x_min, 0.0)
                    local right_px, _ = plot.plot_to_pixels(lim.x_max, 0.0)
                    local sel_lbl = string.format("%.0f%%", sel_val)
                    local half_w = #sel_lbl * 3.5
                    local lbl_x = math.clamp(sx - half_w, left_px + 4.0, right_px - half_w * 2.0 - 4.0)
                    plot.draw_text(lbl_x, sy - 6, sel_lbl, theme.text, true)

                    if plot.hovered() then
                        local mx, my = plot.mouse_pos()
                        if mx >= -0.5 and mx <= 9.5 and my >= 0.0 and my <= 109.0 then
                            local hd = clamp_int(mx, 0, 9)
                            local hdg = diag_counts[hd + 1] or 0
                            local hrt = row_totals[hd + 1] or 0
                            local hacc = acc_ys[hd + 1] or 0.0
                            draw_plot_box(
                                hd - 0.38,
                                0.0,
                                hd + 0.38,
                                math.max(hacc, 3.0),
                                theme.with_alpha(theme.warning, 210),
                                1.5
                            )
                            bar_hover_text = string.format(
                                "Hover: Digit %d | %d/%d (%.1f%%)",
                                hd,
                                math.floor(hdg + 0.5),
                                math.floor(hrt + 0.5),
                                hacc
                            )
                        end
                    end

                    local clicked, px, py = plot.clicked()
                    if clicked and px >= -0.5 and px <= 9.5 and py >= 0.0 and py <= 109.0 then
                        local d = clamp_int(px, 0, 9)
                        sel_true = d
                        sel_pred = -1
                        state.set("selected_true", d)
                        state.set("selected_pred", -1)
                        picks.select({
                            entity = "class_accuracy",
                            row = d,
                            column = -1,
                            index = d,
                            value = acc_ys[d + 1],
                            fields = { true_class = d, pred_class = -1 },
                        })
                    end
                end
                plot.finish()
            end

            if bar_hover_text then
                ui.tooltip(bar_hover_text)
                ui.text_mono(bar_hover_text)
            elseif has_cm then
                local dg = diag_counts[sel_true + 1] or 0
                local rt = row_totals[sel_true + 1] or 0
                local acc = acc_ys[sel_true + 1] or 0.0
                ui.text_mono(string.format(
                    "Digit %d: %d/%d correct (%.1f%%)",
                    sel_true,
                    math.floor(dg + 0.5),
                    math.floor(rt + 0.5),
                    acc
                ))
            else
                ui.text_muted("Waiting for per-class accuracy...")
            end
        end

        if side_by_side then
            ui.group(draw_confusion_section)
            ui.same_line(0, gap)
            ui.group(draw_accuracy_section)
        else
            draw_confusion_section()
            ui.spacing()
            draw_accuracy_section()
        end

        ui.text_muted("Click a confusion cell for (True -> Pred) or an accuracy bar for all predictions of a digit.")
    end,
}
