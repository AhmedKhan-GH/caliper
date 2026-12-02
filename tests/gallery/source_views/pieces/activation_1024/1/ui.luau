--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw_min = state.get("vmin")
        local raw_max = state.get("vmax")
        local vmin: number = if type(raw_min) == "number" then raw_min else 0.0
        local vmax: number = if type(raw_max) == "number" then raw_max else 1.0

        local aw, ah = ui.avail_size()
        ui.text_mono(string.format(
            "1024x1024 activation tensor (1,048,576 texels) | range [%.2f, %.2f] | GPU shader colormap",
            vmin,
            vmax
        ))

        local body_h = math.max(120, ah - 32)
        local gap = theme.gap
        local left_w = math.max(160, math.floor((aw - gap) * 0.58))
        local right_w = math.max(120, aw - left_w - gap)
        local inset_h = math.max(96, math.floor((body_h - gap) * 0.62))
        local preview_h = math.max(64, body_h - inset_h - gap)

        ui.row(function()
            if plot.begin("Activation Map (1024x1024)", {
                width = left_w,
                height = body_h,
                x_label = "col",
                y_label = "row",
                x_min = 0,
                x_max = 1024,
                y_min = 0,
                y_max = 1024,
                legend = false,
            }) then
                plot.heatmap("conv_map", "conv_map", {
                    colormap = "viridis",
                    min = vmin,
                    max = vmax,
                    x_min = 0,
                    x_max = 1024,
                    y_min = 0,
                    y_max = 1024,
                })
                local rx0, ry0 = plot.plot_to_pixels(384, 640)
                local rx1, ry1 = plot.plot_to_pixels(640, 384)
                plot.draw_rect(rx0, ry0, rx1 - rx0, ry1 - ry0, theme.accent, 2.0)
                plot.finish()
            end

            ui.column(function()
                if plot.begin("Zoomed Detail Inset (4x)", {
                    width = right_w,
                    height = inset_h,
                    x_label = "col",
                    y_label = "row",
                    x_min = 384,
                    x_max = 640,
                    y_min = 384,
                    y_max = 640,
                    legend = false,
                }) then
                    plot.heatmap("detail_inset", "conv_map", {
                        colormap = "magma",
                        min = vmin,
                        max = vmax,
                        x_min = 0,
                        x_max = 1024,
                        y_min = 0,
                        y_max = 1024,
                    })
                    plot.finish()
                end

                canvas.begin("preview_strip", right_w, preview_h)
                canvas.image(0, 0, right_w, preview_h, "conv_map", {
                    colormap = "inferno",
                    min = vmin,
                    max = vmax,
                    border = true,
                })
                canvas.rect_filled(8, 8, 218, 24, theme.with_alpha(theme.plate, 215))
                canvas.rect(8, 8, 218, 24, theme.rule, 1.0)
                canvas.text(16, 13, "canvas.image · inferno · GPU", theme.text, true)
                canvas.finish()
            end)
        end)
    end,
}
