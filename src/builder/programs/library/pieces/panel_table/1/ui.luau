--!strict
-- Library component panel_table@1: Sternbild booktabs data table panel.

local function is_finite(v: number): boolean
    return v == v and math.abs(v) < math.huge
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

local function draw_standalone(ctx: UiContext): ()
    local row_h = theme.row_height
    local cols = { "step", "loss", "acc" }
    local numeric = { true, true, true }
    local widths = { 68, 84, 84 }
    local rows = {
        { "100", "0.4821", "0.841" },
        { "200", "0.3104", "0.902" },
        { "300", "0.2190", "0.935" },
    }
    local total_w = 0
    for _, w in ipairs(widths) do
        total_w += w + 12
    end
    local fit = math.max(0, math.floor((ctx.height - row_h) / row_h))
    local h = math.min(ctx.height, row_h * (1 + math.min(fit, #rows)) + 1)
    local w = math.min(ctx.width, total_w)

    if ui.begin_table("##panel.table.demo", #cols, {
        fixed_fit = true,
        booktabs = true,
        width = w,
        height = h,
        row_height = row_h,
    }) then
        for i, name in ipairs(cols) do
            ui.table_setup_column((if numeric[i] then ">" else "") .. name, widths[i])
        end
        ui.table_headers_row()
        for _, r in ipairs(rows) do
            ui.table_next_row()
            for _, cell in ipairs(r) do
                ui.table_next_column()
                ui.text_mono(cell)
            end
        end
        ui.end_table()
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

    local cols_raw = props["columns"]
    if type(cols_raw) ~= "table" then
        return
    end
    local ncols = math.min(#cols_raw, 64)
    if ncols <= 0 then
        return
    end

    local cols: { string } = {}
    local numeric: { boolean } = {}
    local widths: { number } = {}
    local swatches: { TableHeaderSwatch } = {}

    local th = theme
    local num_raw = props["numeric"]
    local w_raw = props["widths"]
    local sw_raw = props["swatches"]
    local cell_pad_x = prop_number(props, "cell_pad_x", 6.0)
    local scrollbar_w = prop_number(props, "scrollbar_w", 14.0)
    local row_count = math.max(0, math.floor(prop_number(props, "row_count", 0)))
    local row_h = prop_number(props, "row_height", th.row_height)

    local total_w = 0
    for i = 1, ncols do
        local name = if type(cols_raw[i]) == "string" then cols_raw[i] else ""
        local is_num = type(num_raw) == "table" and num_raw[i] == true
        local cw = if type(w_raw) == "table" and type(w_raw[i]) == "number" and is_finite(w_raw[i])
            then w_raw[i]
            else math.round(ui.text_width(name) * 1.25 + 28 * th.text_scale)
        table.insert(cols, name)
        table.insert(numeric, is_num)
        table.insert(widths, cw)
        total_w += cw + 2 * cell_pad_x
    end

    if type(sw_raw) == "table" then
        for _, item in ipairs(sw_raw) do
            if type(item) == "table" then
                local raw: any = item
                if type(raw.col) == "number" and type(raw.color_idx) == "number" then
                    table.insert(swatches, {
                        col = math.floor(raw.col),
                        color = theme.series_color(math.floor(raw.color_idx)),
                        right = raw.right == true,
                    })
                end
            end
        end
    end

    local fit = math.max(0, math.floor((ctx.height - row_h) / row_h))
    local scrolls = row_count > fit
    local table_h = math.min(ctx.height, row_h * (1 + math.min(fit, row_count)) + 1)
    local table_w = math.min(ctx.width, total_w + (if scrolls then scrollbar_w else 0))

    if ui.begin_table("##blueprint.table", ncols, {
        fixed_fit = true,
        booktabs = true,
        width = table_w,
        height = table_h,
        row_height = row_h,
    }) then
        for i = 1, ncols do
            ui.table_setup_column((if numeric[i] then ">" else "") .. cols[i], widths[i])
        end
        if #swatches > 0 then
            ui.table_headers_row(swatches)
        else
            ui.table_headers_row()
        end
        ui.table_source_rows("rows", {
            numeric = numeric,
            row_height = row_h,
        })
        ui.end_table()
    end
end

return {
    draw = draw,
}
