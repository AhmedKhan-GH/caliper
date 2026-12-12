--!strict

return {
    draw = function(_ctx: UiContext): ()
        local digit = state_typed.int("probe_digit", 0)
        local x, y = state_typed.int("probe_x", 0), state_typed.int("probe_y", 0)
        local cw = state_typed.int("cover_width", 6, 1, 27)
        local ch = state_typed.int("cover_height", 6, 1, 27)
        local label = state_typed.int("true_class", 0, 0, 9)
        local shift = state_typed.str("probe_method", "occlusion") == "shift"
        local _, avail_h = ui.avail_size()
        local panel_h = math.max(1, avail_h)
        local position_h = (theme.row_height * 3 + theme.space_2) / panel_h
        local summary_h = (theme.row_height * 5 + theme.space_2) / panel_h
        local gap = theme.space_2 / panel_h
        ui.area("position", 0, 0, 1, position_h, function()
            ui.text(string.format("Probe %d  /  True Class %d", digit, label))
            if shift then
                ui.text(string.format("Shift (%+d, %+d) px", x, y))
            else
                ui.text(string.format("Cover %d x %d px  /  Origin (%+d, %+d)", cw, ch, x, y))
            end
            if state_typed.bool("retained", false) then
                ui.text_muted("Prior: " .. state_typed.str("score_origin", "No Result"))
            else ui.text_muted("Selected Position Scores") end
        end)
        ui.area("probabilities", 0, position_h, 1, 1 - position_h - summary_h - gap, function()
            local p: { number } = {}
            for c = 0, 9 do
                local value = state_typed.number("score_" .. c, -1)
                if value >= 0 then table.insert(p, value) end
            end
            local w, h = ui.avail_size()
            canvas.begin("scores", w, h)
            class_bars.draw(0, 0, w, h, p, { orientation = "vertical", index_base = 0, true_class = state_typed.int("score_label", label), retained = state_typed.bool("retained", false) })
            canvas.finish()
        end)
        ui.area("summary", 0, 1 - summary_h, 1, summary_h, function()
            if shift then
                local n = state_typed.int("complete_digits", 0)
                ui.text(string.format("%d / %d Complete Digits", n, state_typed.int("probe_count", 0)))
                if n > 0 then
                    ui.text(string.format("Top-1 Change: %.1f%%", state_typed.number("top1_change", 0) * 100))
                    ui.text(string.format("Consistency: %.1f%%", state_typed.number("consistency", 0) * 100))
                else ui.text_muted("Awaiting all nine shifts per digit.") end
                ui.text_muted("Change: center to one pixel down.")
                ui.text_muted("Consistency: all 81 shift pairs.")
            else
                ui.text("Occlusion Method")
                ui.text_muted("Grey fill: training mean 0.1307.")
                ui.text_muted("Stride: one pixel, valid origins.")
                ui.text_muted("Window: 3, 5, 6 px or free W x H.")
                ui.text_muted("Map: true-label score or top class.")
            end
        end)
    end,
}
