--!strict
-- Library component panel_points@1: Sternbild 2-D and 3-D point cloud panel.

local selecting: boolean = false
local select_from_x: number = 0
local select_from_y: number = 0
local last_vp_w: number = 0
local last_vp_h: number = 0

local function is_finite(v: number): boolean
    return v == v and math.abs(v) < math.huge
end

local function fmt3g(v: number): string
    if not is_finite(v) then
        return "nan"
    end
    if v == 0 then
        return "0"
    end
    return string.format("%.3g", v)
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

local function nice_ticks(lo: number, hi: number, n: number): { number }
    local out: { number } = {}
    if not (hi > lo) or not is_finite(lo) or not is_finite(hi) then
        return out
    end
    local raw = (hi - lo) / math.max(1, n)
    local mag = math.pow(10, math.floor(math.log10(raw)))
    local r = raw / mag
    local mult = if r < 1.5 then 1 elseif r < 3 then 2 elseif r < 7 then 5 else 10
    local step = mult * mag
    local t = math.ceil(lo / step - 1e-9) * step
    while t <= hi + step * 1e-9 and #out < 32 do
        table.insert(out, if math.abs(t) < step * 1e-9 then 0.0 else t)
        t += step
    end
    return out
end

local function class_color(label: number): number
    local k = if label < 0 then 0 else math.floor(label)
    return theme.series_color(6 + (k % 16))
end

local function draw_standalone(ctx: UiContext): ()
    local xs: { number } = {}
    local ys: { number } = {}
    for i = 0, 63 do
        local a = i * 0.2
        table.insert(xs, math.cos(a) * (0.2 + i * 0.012))
        table.insert(ys, math.sin(a) * (0.2 + i * 0.012))
    end
    if plot.begin("##panel.points.demo", {
        width = ctx.width,
        height = ctx.height,
        panel_style = true,
        legend = false,
        x_label = "x",
        y_label = "y",
        x_min = -1.1,
        x_max = 1.1,
        y_min = -1.1,
        y_max = 1.1,
        auto_fit_x = false,
        auto_fit_y = false,
    }) then
        plot.scatter("points", xs, ys, {
            color = theme.flat_point,
            fill_color = theme.flat_point,
            marker = "square",
            marker_size = 3.0,
        })
        plot.finish()
    end
end

local function draw_color_key(
    x: number,
    w: number,
    h: number,
    cmap: string,
    cmin: number,
    cmax: number,
    color_name: string
): ()
    if w < 16 or h < 24 then
        return
    end
    local th = theme
    local afs = math.max(8, th.mono_size - 1)
    local text_opts: CanvasTextOpts = { mono = true, size = afs }
    local s = th.text_scale
    local pad = math.round(6 * s)
    local top_y = pad
    if color_name ~= "" then
        top_y = top_y + math.round(afs + 4 * s)
    end
    local bot_y = h - pad
    local bh = bot_y - top_y
    if bh < 8 then
        return
    end

    ui.set_cursor_pos(x, 0)
    canvas.begin("##points.key", w, h)
    if color_name ~= "" then
        local nw, _ = canvas.text_size(color_name, text_opts)
        if nw <= w then
            canvas.text(0, pad, color_name, th.faint, text_opts)
        end
    end
    local bw = math.max(6, math.round(10 * s))
    local steps = math.clamp(math.floor(bh), 2, 256)
    for i = 0, steps - 1 do
        local t = 1.0 - i / (steps - 1)
        local y0 = top_y + i * bh / steps
        local y1 = top_y + (i + 1) * bh / steps
        canvas.rect_filled(1, y0, bw, math.max(1, y1 - y0), th.colormap(cmap, t))
    end
    canvas.rect(0, top_y - 1, bw + 2, bh + 2, th.rule, th.rule_width)

    local span = cmax - cmin
    local ticks = nice_ticks(cmin, cmax, math.max(2, math.floor(bh / (42 * s))))
    if #ticks == 0 then
        ticks = { cmin, cmax }
    end
    local last_y = 1e9
    for _, tv in ipairs(ticks) do
        local frac = if span > 0 then math.clamp((tv - cmin) / span, 0, 1) else 0.5
        local ty = top_y + bh * (1.0 - frac)
        local lbl = fmt3g(tv)
        local lw, lh = canvas.text_size(lbl, text_opts)
        local lx = bw + math.round(5 * s)
        local ly = math.clamp(math.round(ty - lh * 0.5), top_y, math.max(top_y, bot_y - lh))
        if lx + lw <= w and ly + lh <= last_y - 2 then
            canvas.text(lx, ly, lbl, th.faint, text_opts)
            last_y = ly
        end
    end
    canvas.finish()
end

local function draw(ctx: UiContext): ()
    if ctx.width <= 1 or ctx.height <= 1 then
        return
    end
    local props = ctx.props
    if props == nil then
        draw_standalone(ctx)
        return
    end

    local three_d = prop_bool(props, "three_d", false)
    local has_rgba = prop_bool(props, "has_rgba", false)
    local has_scale = prop_bool(props, "has_scale", false)
    local x_label = prop_string(props, "x_label", "")
    local y_label = prop_string(props, "y_label", "")
    local color_name = prop_string(props, "color_name", "")
    local cmap = prop_string(props, "colormap", "viridis")
    local cmin = prop_number(props, "cmin", 0.0)
    local cmax = prop_number(props, "cmax", 1.0)
    local base_px = prop_number(props, "point_size", 5.0)
    local fit = prop_bool(props, "fit", true)

    local x0 = prop_number(props, "x_min", -1.0)
    local x1 = prop_number(props, "x_max", 1.0)
    local y0 = prop_number(props, "y_min", -1.0)
    local y1 = prop_number(props, "y_max", 1.0)
    local z0 = prop_number(props, "z_min", -1.0)
    local z1 = prop_number(props, "z_max", 1.0)

    local classes: { number } = {}
    if type(props["classes"]) == "table" then
        for _, v in ipairs(props["classes"]) do
            if type(v) == "number" and is_finite(v) then
                table.insert(classes, math.floor(v))
            end
        end
    end

    local th = theme
    local s = th.text_scale
    local key_w = 0
    if has_rgba and #classes == 0 then
        local sample_w = ui.text_width("-0.000e-0", true)
        key_w = math.round(math.max(60, sample_w + 26) * s)
    end
    local plot_w = math.max(1, ctx.width - key_w)

    if three_d then
        local cx = (x0 + x1) * 0.5
        local cy = (y0 + y1) * 0.5
        local cz = (z0 + z1) * 0.5
        local ex = math.max(1e-6, (x1 - x0) * 0.5)
        local ey = math.max(1e-6, (y1 - y0) * 0.5)
        local ez = math.max(1e-6, (z1 - z0) * 0.5)
        local radius = math.sqrt(ex * ex + ey * ey + ez * ez)
        local aspect = math.max(0.1, plot_w / math.max(1, ctx.height))
        local half_fovy = math.rad(22.5)
        local half_fovx = math.atan(math.tan(half_fovy) * aspect)
        local dist = (radius / math.sin(math.min(half_fovy, half_fovx))) * 1.08

        local refit = (plot_w ~= last_vp_w or ctx.height ~= last_vp_h)
        last_vp_w = plot_w
        last_vp_h = ctx.height

        ui.set_cursor_pos(0, 0)
        if scene.begin("points3d", plot_w, ctx.height, {
            camera = "orbit",
            lock_view = refit,
            target = { cx, cy, cz },
            distance = dist,
            azimuth = 35.0,
            elevation = 25.0,
            axes = true,
            labels = false,
        }) then
            scene.points("cloud", {
                source = "points",
                x = 1,
                y = 2,
                z = 3,
                color_col = if has_rgba then 4 else nil,
                size_col = if has_scale then 5 else nil,
                color = th.flat_point,
                size = base_px,
            })

            if #classes > 0 then
                local sw = math.round(7 * s)
                local gap = math.round(5 * s)
                local pad = math.round(6 * s)
                local line_h = math.round(th.mono_size + 5 * s)
                local lw = ui.text_width(color_name, true)
                for _, c in ipairs(classes) do
                    local cw = sw + gap + ui.text_width(tostring(c), true)
                    if cw > lw then
                        lw = cw
                    end
                end
                local max_rows = math.max(0, math.floor((ctx.height - 2 * pad) / line_h - 1))
                local rows = math.min(#classes, max_rows)
                local box_w = math.round(lw + 2 * pad)
                local box_h = math.round(2 * pad + line_h * (rows + 1))
                local bx = plot_w - math.round(8 * s) - box_w
                local by = math.round(8 * s)
                scene.draw_rect_filled(bx, by, box_w, box_h, th.with_alpha(th.ground, 230))
                scene.draw_rect(bx, by, box_w, box_h, th.rule, th.rule_width)
                local y = by + pad
                if color_name ~= "" then
                    scene.draw_text(bx + pad, y, color_name, th.faint, true)
                end
                y = y + line_h
                for i = 1, rows do
                    local t = tostring(classes[i])
                    local cy_sw = math.round(y + th.mono_size * 0.5)
                    scene.draw_rect_filled(bx + pad, cy_sw - sw * 0.5, sw, sw, class_color(classes[i]))
                    scene.draw_text(bx + pad + sw + gap, y, t, th.secondary, true)
                    y = y + line_h
                end
            end

            scene.finish()
        end
    else
        local allow_select = prop_bool(props, "allow_select", false)
        local shift_down = prop_bool(props, "shift_down", false)
        local mouse_hover_content = prop_bool(props, "hover_content", false)
        local mouse_left_clicked = prop_bool(props, "mouse_left_clicked", false)
        local mouse_left_down = prop_bool(props, "mouse_left_down", false)
        local sel_active = prop_bool(props, "sel_active", false)
        local sel_x0 = prop_number(props, "sel_x0", 0)
        local sel_x1 = prop_number(props, "sel_x1", 0)
        local sel_y0 = prop_number(props, "sel_y0", 0)
        local sel_y1 = prop_number(props, "sel_y1", 0)

        local no_inputs = allow_select and (selecting or (shift_down and mouse_hover_content))
        local pad_x = (x1 - x0) * 0.04
        local pad_y = (y1 - y0) * 0.04
        if x1 == x0 then
            pad_x = 0.5
        end
        if y1 == y0 then
            pad_y = 0.5
        end

        ui.set_cursor_pos(0, 0)
        if plot.begin("##blueprint.points", {
            width = plot_w,
            height = ctx.height,
            panel_style = true,
            no_inputs = no_inputs,
            legend = false,
            x_label = if x_label ~= "" then x_label else nil,
            y_label = if y_label ~= "" then y_label else nil,
            x_min = if fit then x0 - pad_x else nil,
            x_max = if fit then x1 + pad_x else nil,
            y_min = if fit then y0 - pad_y else nil,
            y_max = if fit then y1 + pad_y else nil,
            auto_fit_x = false,
            auto_fit_y = false,
        }) then
            local scatter_opts: PlotScatterSourceOpts = {
                x = 1,
                y = 2,
                color_col = if has_rgba then 4 else nil,
                size_col = if has_scale then 5 else nil,
                color = th.flat_point,
                size = base_px,
            }
            plot.scatter("##points", "points", scatter_opts)

            if allow_select then
                local over = plot.hovered()
                local mx, my = plot.mouse_pos()
                if not selecting and over and shift_down and mouse_left_clicked then
                    selecting = true
                    select_from_x = mx
                    select_from_y = my
                end
                local show = false
                local sx0 = 0
                local sx1 = 0
                local sy0 = 0
                local sy1 = 0
                if selecting then
                    sx0 = math.min(select_from_x, mx)
                    sx1 = math.max(select_from_x, mx)
                    sy0 = math.min(select_from_y, my)
                    sy1 = math.max(select_from_y, my)
                    show = true
                    if not mouse_left_down then
                        selecting = false
                        local ax, ay = plot.plot_to_pixels(select_from_x, select_from_y)
                        local bx, by = plot.plot_to_pixels(mx, my)
                        if math.abs(ax - bx) < 3.0 and math.abs(ay - by) < 3.0 then
                            cmd.run("kit_panel_selection", { clear = true })
                            show = false
                        else
                            cmd.run("kit_panel_selection", {
                                kind = "points",
                                x0 = sx0,
                                x1 = sx1,
                                y0 = sy0,
                                y1 = sy1,
                            })
                        end
                    end
                elseif sel_active then
                    sx0 = sel_x0
                    sx1 = sel_x1
                    sy0 = sel_y0
                    sy1 = sel_y1
                    show = true
                end
                if show then
                    local ax, ay = plot.plot_to_pixels(sx0, sy1)
                    local bx, by = plot.plot_to_pixels(sx1, sy0)
                    ax = math.round(ax)
                    ay = math.round(ay)
                    bx = math.round(bx)
                    by = math.round(by)
                    plot.draw_rect_filled(ax, ay, bx - ax, by - ay, th.with_alpha(th.accent, 46))
                    plot.draw_rect(ax, ay, bx - ax, by - ay, th.accent, th.rule_width)
                end
            end

            if #classes > 0 then
                local lim = plot.limits()
                local rx, ty = plot.plot_to_pixels(lim.x_max, lim.y_max)
                local sw = math.round(7 * s)
                local gap = math.round(5 * s)
                local pad = math.round(6 * s)
                local line_h = math.round(th.mono_size + 5 * s)
                local lw = ui.text_width(color_name, true)
                for _, c in ipairs(classes) do
                    local cw = sw + gap + ui.text_width(tostring(c), true)
                    if cw > lw then
                        lw = cw
                    end
                end
                local max_rows = math.max(0, math.floor((ctx.height - 2 * pad) / line_h - 1))
                local rows = math.min(#classes, max_rows)
                local box_w = math.round(lw + 2 * pad)
                local box_h = math.round(2 * pad + line_h * (rows + 1))
                local bx = rx - math.round(8 * s) - box_w
                local by = ty + math.round(8 * s)
                plot.draw_rect_filled(bx, by, box_w, box_h, th.with_alpha(th.ground, 230))
                plot.draw_rect(bx, by, box_w, box_h, th.rule, th.rule_width)
                local y = by + pad
                if color_name ~= "" then
                    plot.draw_text(bx + pad, y, color_name, th.faint, true)
                end
                y = y + line_h
                for i = 1, rows do
                    local t = tostring(classes[i])
                    local cy_sw = math.round(y + th.mono_size * 0.5)
                    plot.draw_rect_filled(bx + pad, cy_sw - sw * 0.5, sw, sw, class_color(classes[i]))
                    plot.draw_text(bx + pad + sw + gap, y, t, th.secondary, true)
                    y = y + line_h
                end
            end

            plot.finish()
        end
    end

    if key_w > 0 then
        draw_color_key(plot_w + 4, math.max(0, key_w - 4), ctx.height, cmap, cmin, cmax, color_name)
    end
end

return {
    draw = draw,
}
