--!strict
-- Library component panel_image@1: Sternbild aspect-preserving image panel.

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

local function index_ticks(lo: number, hi: number, n: number): { number }
    local out: { number } = {}
    if not (hi >= lo) or not is_finite(lo) or not is_finite(hi) then
        return out
    end
    local raw = math.max(hi - lo, 1e-9) / math.max(1, n)
    local mag = math.pow(10, math.floor(math.log10(raw)))
    local r = raw / mag
    local mult = if r < 1.5 then 1 elseif r < 3 then 2 elseif r < 7 then 5 else 10
    local step = math.max(1, math.round(mult * mag))
    local t = math.ceil(lo / step) * step
    while t <= hi + step * 1e-9 and #out < 64 do
        table.insert(out, math.round(t))
        t += step
    end
    return out
end

local function draw(ctx: UiContext): ()
    if ctx.width <= 1 or ctx.height <= 1 then
        return
    end

    local props = ctx.props
    local standalone = props == nil

    local rows = math.max(1, math.floor(prop_number(props, "rows", 4)))
    local cols = math.max(1, math.floor(prop_number(props, "cols", 4)))
    local src_rows = math.max(1, math.floor(prop_number(props, "source_rows", rows)))
    local src_cols = math.max(1, math.floor(prop_number(props, "source_cols", cols)))
    local x_label = prop_string(props, "x_label", "")
    local y_label = prop_string(props, "y_label", "")
    local hover_text = prop_string(props, "hover_text", "")

    local th = theme
    local afs = math.max(8, th.mono_size - 1)
    local k = afs / 10.5
    local text_opts: CanvasTextOpts = { mono = true, size = afs }

    local ml = 46 * k
    local mt = 16 * k
    local mb = 32 * k
    local mr = 10 * k
    local ax = ml
    local ay = mt
    local aw = ctx.width - ml - mr
    local ah = ctx.height - mt - mb
    if aw < 4 or ah < 4 then
        return
    end

    -- Equal units, centred in the area.
    local kf = math.min(aw / src_cols, ah / src_rows)
    local iw = src_cols * kf
    local ih = src_rows * kf
    ax = math.round(ax + math.floor((aw - iw) * 0.5))
    ay = math.round(ay + math.floor((ah - ih) * 0.5))
    aw = math.round(iw)
    ah = math.round(ih)
    if aw < 2 or ah < 2 then
        return
    end

    local inp = canvas.begin("##panel.image", ctx.width, ctx.height)

    if standalone then
        local demo: { number } = {
            0.15, 0.35, 0.65, 0.85,
            0.35, 0.65, 0.85, 0.65,
            0.65, 0.85, 0.65, 0.35,
            0.85, 0.65, 0.35, 0.15,
        }
        canvas.image(ax, ay, aw, ah, demo, 4, 4, {
            colormap = "greys",
            min = 0.0,
            max = 1.0,
            border = false,
        })
    else
        canvas.image(ax, ay, aw, ah, "grid", {
            border = false,
        })
    end

    canvas.rect(ax - 1, ay - 1, aw + 2, ah + 2, th.rule, th.rule_width)

    local sx = aw / src_cols
    local sy = ah / src_rows

    local last_x_end = -1e9
    for _, col in ipairs(index_ticks(0, src_cols - 1, math.max(2, math.floor(aw / (70 * k))))) do
        local x = math.round(ax + (col + 0.5) * sx) + 0.5
        canvas.line(x, ay + ah + 0.5, x, ay + ah + 4.5, th.rule, th.rule_width)
        local t = tostring(col)
        local tw, th_sz = canvas.text_size(t, text_opts)
        local tx = math.clamp(math.round(x - tw * 0.5), 0, math.max(0, ctx.width - tw))
        local ty = math.round(ay + ah + 6 * k)
        if tx > last_x_end + 2 and ty + th_sz <= ctx.height then
            canvas.text(tx, ty, t, th.faint, text_opts)
            last_x_end = tx + tw
        end
    end

    local last_y_end = -1e9
    for _, row in ipairs(index_ticks(0, src_rows - 1, math.max(2, math.floor(ah / (36 * k))))) do
        local y = math.round(ay + (row + 0.5) * sy) + 0.5
        canvas.line(ax - 0.5, y, ax - 4.5, y, th.rule, th.rule_width)
        local t = tostring(row)
        local tw, th_sz = canvas.text_size(t, text_opts)
        local tx = math.max(0, math.round(ax - 6 * k - tw))
        local ty = math.clamp(math.round(y - th_sz * 0.5), 0, math.max(0, ctx.height - th_sz))
        if ty > last_y_end + 2 and tx + tw <= ax - 4 then
            canvas.text(tx, ty, t, th.faint, text_opts)
            last_y_end = ty + th_sz
        end
    end

    if x_label ~= "" then
        local lw, lh = canvas.text_size(x_label, text_opts)
        local lx = math.clamp(math.round(ax + aw - lw), 0, math.max(0, ctx.width - lw))
        local ly = math.round(ay + ah + 19 * k)
        if ly + lh <= ctx.height then
            canvas.text(lx, ly, x_label, th.faint, text_opts)
        end
    end
    if y_label ~= "" then
        local lw, lh = canvas.text_size(y_label, text_opts)
        local lx = math.clamp(math.round(ax - 6 * k - lw), 0, math.max(0, ctx.width - lw))
        local ly = math.max(0, math.round(ay - 4 * k - lh))
        if ly + lh <= ay - 1 then
            canvas.text(lx, ly, y_label, th.faint, text_opts)
        end
    end

    canvas.finish()

    if inp.hovered and hover_text ~= "" and inp.x >= ax and inp.y >= ay and inp.x < ax + aw and inp.y < ay + ah then
        ui.tooltip(hover_text)
    end
end

return {
    draw = draw,
}
