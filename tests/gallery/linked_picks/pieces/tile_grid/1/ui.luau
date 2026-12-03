--!strict

local function draw_digit(cx: number, cy: number, s: number, digit: number, col: number): ()
    local w = s * 0.56
    local h = s * 0.88
    local x0 = cx - w * 0.5
    local x1 = cx + w * 0.5
    local y0 = cy - h * 0.5
    local ym = cy
    local y1 = cy + h * 0.5
    local t = 2.6

    local d = digit % 10
    if d == 0 then
        canvas.rounded_rect(x0, y0, w, h, w * 0.35, col, t)
    elseif d == 1 then
        canvas.line(cx, y0, cx, y1, col, t)
        canvas.line(cx - w * 0.28, y0 + h * 0.22, cx, y0, col, t)
        canvas.line(x0 + w * 0.12, y1, x1 - w * 0.12, y1, col, t)
    elseif d == 2 then
        canvas.polyline({ { x0, y0 + h * 0.18 }, { cx, y0 }, { x1, y0 + h * 0.20 }, { x0, y1 }, { x1, y1 } }, col, false, t)
    elseif d == 3 then
        canvas.polyline({ { x0, y0 }, { x1, y0 }, { x1, ym }, { x0 + w * 0.15, ym } }, col, false, t)
        canvas.polyline({ { x0 + w * 0.15, ym }, { x1, ym }, { x1, y1 }, { x0, y1 } }, col, false, t)
    elseif d == 4 then
        canvas.polyline({ { x0, y0 }, { x0, ym }, { x1, ym } }, col, false, t)
        canvas.line(x1, y0, x1, y1, col, t)
    elseif d == 5 then
        canvas.polyline({ { x1, y0 }, { x0, y0 }, { x0, ym }, { x1, ym }, { x1, y1 }, { x0, y1 } }, col, false, t)
    elseif d == 6 then
        canvas.polyline({ { x1, y0 }, { x0, y0 }, { x0, y1 }, { x1, y1 }, { x1, ym }, { x0, ym } }, col, false, t)
    elseif d == 7 then
        canvas.polyline({ { x0, y0 }, { x1, y0 }, { cx - w * 0.1, y1 } }, col, false, t)
    elseif d == 8 then
        canvas.rounded_rect(x0, y0, w, h * 0.5, w * 0.22, col, t)
        canvas.rounded_rect(x0, ym, w, h * 0.5, w * 0.22, col, t)
    else
        canvas.polyline({ { x1, ym }, { x0, ym }, { x0, y0 }, { x1, y0 }, { x1, y1 }, { x0, y1 } }, col, false, t)
    end
end

return {
    draw = function(_ctx: UiContext): ()
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local footer_h = 26
        local ch = math.max(120, ah - footer_h)

        canvas.begin("tiles", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)

        local cols = 4
        local rows = 4
        local gap = 8
        local pad = 8
        local cell_w = (cw - pad * 2 - gap * (cols - 1)) / cols
        local cell_h = (ch - pad * 2 - gap * (rows - 1)) / rows

        for i = 0, 15 do
            local c = i % cols
            local r = math.floor(i / cols)
            local tx = pad + c * (cell_w + gap)
            local ty = pad + r * (cell_h + gap)
            local u = i / 15.0
            local accent_col = theme.colormap("viridis", u)

            canvas.rect_filled(tx, ty, cell_w, cell_h, theme.deep)
            canvas.rect(tx, ty, cell_w, cell_h, theme.rule, 1.0)
            canvas.text(tx + 6, ty + 4, string.format("%02d", i), theme.faint, { mono = true, size = 10 })
            draw_digit(tx + cell_w * 0.5, ty + cell_h * 0.54, math.min(cell_w, cell_h) * 0.56, i % 10, accent_col)
            canvas.mark(tx, ty, cell_w, cell_h, {
                key = i,
                key_space = "probe",
                auto_highlight = true,
                selectable = true,
            })
        end

        canvas.finish()

        local h = picks.hovered("probe")
        local sel = picks.selection("probe")
        local ver = picks.version("probe")
        local status = string.format("hover none  |  v%d  |  space probe", ver)
        if h and typeof(h.key) == "number" then
            status = string.format("hover row %d  |  v%d  |  space probe", h.key, h.version)
        end
        if sel and typeof(sel.key) == "number" then
            status = status .. string.format("  |  sel %d", sel.key)
        end
        ui.text_mono(status)
    end,
}
