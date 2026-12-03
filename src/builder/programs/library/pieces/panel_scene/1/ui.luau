--!strict
-- Library component panel_scene@1: Sternbild GPU scene viewport panel.

local ELLIPSIS = utf8.char(8230)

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

local function fit_with_ellipsis(text: string, max_width: number, opts: CanvasTextOpts): string
    if text == "" or max_width <= 0 then
        return ""
    end
    local w, _ = canvas.text_size(text, opts)
    if w <= max_width then
        return text
    end
    local ew, _ = canvas.text_size(ELLIPSIS, opts)
    if ew > max_width then
        return ""
    end
    local lo = 0
    local hi = #text - 1
    while lo < hi do
        local mid = math.floor((lo + hi + 1) / 2)
        local cand = string.sub(text, 1, mid) .. ELLIPSIS
        local cw, _ = canvas.text_size(cand, opts)
        if cw <= max_width then
            lo = mid
        else
            hi = mid - 1
        end
    end
    if lo == 0 then
        return ELLIPSIS
    end
    return string.sub(text, 1, lo) .. ELLIPSIS
end

local function draw_offline(ctx: UiContext, label: string, detail: string): ()
    local th = theme
    local s = th.text_scale
    local ui_opts: CanvasTextOpts = { mono = false, size = th.ui_size }
    local mono_opts: CanvasTextOpts = { mono = true, size = math.max(8, th.mono_size - 1) }

    canvas.begin("##panel.scene.offline", ctx.width, ctx.height)
    local shown_label = fit_with_ellipsis(label, ctx.width, ui_opts)
    local shown_detail = fit_with_ellipsis(detail, ctx.width, mono_opts)
    local lw, lh = canvas.text_size(shown_label, ui_opts)
    local dw = 0
    local dh = 0
    if shown_detail ~= "" then
        dw, dh = canvas.text_size(shown_detail, mono_opts)
    end
    local gap = if shown_detail ~= "" then 4 * s else 0
    local top = math.max(0, (ctx.height - lh - gap - dh) * 0.5)
    local cx = ctx.width * 0.5
    if shown_label ~= "" then
        canvas.text(math.round(cx - lw * 0.5), math.round(top), shown_label, th.secondary, ui_opts)
    end
    if shown_detail ~= "" then
        canvas.text(math.round(cx - dw * 0.5), math.round(top + lh + gap), shown_detail, th.faint, mono_opts)
    end
    canvas.finish()
end

local function draw_standalone(ctx: UiContext): ()
    if scene.begin("scene", ctx.width, ctx.height, {
        camera = "orbit",
        target = { 0, 0, 0 },
        distance = 3.6,
        azimuth = 35,
        elevation = 25,
        axes = true,
        labels = false,
    }) then
        local xs: { number } = {}
        local ys: { number } = {}
        local zs: { number } = {}
        for i = 0, 31 do
            local a = i * 0.25
            table.insert(xs, math.cos(a))
            table.insert(ys, math.sin(a))
            table.insert(zs, (i - 16) * 0.05)
        end
        scene.points("demo", {
            xs = xs,
            ys = ys,
            zs = zs,
            color = theme.flat_point,
            size = theme.space_1,
        })
        scene.finish()
    end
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

    local has_scene = prop_bool(props, "has_scene", false)
    local has_progress = prop_bool(props, "has_progress", false)
    local scene_name = prop_string(props, "scene_name", "")

    if has_scene then
        if scene.begin("scene", ctx.width, ctx.height, { delegate = true }) then
            scene.finish()
            return
        end
    end

    if not has_progress then
        local detail = if scene_name ~= "" then ("live:" .. scene_name) else ""
        draw_offline(ctx, "Source offline", detail)
    end
end

return {
    draw = draw,
}
