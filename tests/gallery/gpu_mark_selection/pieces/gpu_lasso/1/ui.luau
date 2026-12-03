--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("cpu_area", 0.0, 0.74, 0.24, 0.26, {}, function()
            ui.text("Canvas Key 5050")
            local w, h = ui.avail_size()
            canvas.begin("cpu_mark", w, h)
            canvas.rect_filled(12, 12, w - 24, h - 24, theme.series_color(1))
            canvas.mark(12, 12, w - 24, h - 24, {key = 5050, key_space = "manifold"})
            canvas.finish()
        end)
        ui.area("cpu_plot_area", 0.26, 0.74, 0.34, 0.26, {}, function()
            ui.text("Plot Key 5050")
            local w, h = ui.avail_size()
            if plot.begin("cpu_plot", {width = w, height = h, x_min = -1, x_max = 1,
                y_min = -1, y_max = 1, legend = false}) then
                plot.scatter("center", {0}, {0}, {keys = {5050}, key_space = "manifold",
                    color = theme.series_color(1), marker_size = 5})
                plot.finish()
            end
        end)
        ui.area("front_area", 0.0, 0.0, 0.5, 0.71, {}, function()
            local w, h = ui.avail_size()
            if scene.begin("front", w, h, {
                camera = "orbit", azimuth = 0, elevation = 0, distance = 3.2,
                target = {0, 0, 0}, lock_view = true, axes = false, labels = false,
            }) then
                scene.points("cloud", {source = "manifold", x = 1, y = 2, z = 3,
                    color = theme.series_color(1), size = 2})
                canvas.lasso("select_cloud", {key_space = "manifold"})
                scene.finish()
            end
        end)
        ui.area("side_area", 0.5, 0.0, 0.5, 0.71, {}, function()
            local w, h = ui.avail_size()
            if scene.begin("side", w, h, {
                camera = "orbit", azimuth = 48, elevation = 24, distance = 3.2,
                target = {0, 0, 0}, lock_view = true, axes = false, labels = false,
            }) then
                scene.points("cloud", {source = "manifold", x = 1, y = 2, z = 3,
                    color = theme.series_color(1), size = 2})
                scene.finish()
            end
        end)
        ui.area("count_area", 0.63, 0.74, 0.37, 0.26, {}, function()
            local count, version = picks.count("manifold")
            local mask, mask_version = picks.mask("manifold")
            assert(mask == nil or mask_version == version)
            ui.text("Selection Readout")
            ui.text(string.format("Selected: %d", count))
            ui.text(string.format("CPU reference: %d", state.get("reference_count") or 0))
            ui.text(string.format("Version: %d", version))
        end)
    end,
}
