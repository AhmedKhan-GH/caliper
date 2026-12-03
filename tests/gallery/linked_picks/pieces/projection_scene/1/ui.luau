--!strict
return {
    draw = function(_ctx: UiContext): ()
        local aw, ah = ui.avail_size()
        if scene.begin("proj", math.max(120, aw), math.max(120, ah), {
            camera = "orbit",
            azimuth = 36.0,
            elevation = 24.0,
            distance = 3.1,
            target = { 0.0, 0.0, 0.0 },
            lock_view = true,
            axes = true,
            labels = false,
        }) then
            scene.points("probe_pts", {
                source = "probe",
                x = 1,
                y = 2,
                z = 3,
                color_col = 4,
                colormap = "viridis",
                vmin = 0.0,
                vmax = 1.0,
                size = 18.0,
            })
            scene.draw_rect_filled(12, 12, 268, 26, theme.with_alpha(theme.plate, 215))
            scene.draw_rect(12, 12, 268, 26, theme.rule, 1.0)
            scene.draw_text(20, 18, "16 probe points · source key space", theme.text, true)
            scene.finish()
        end
    end,
}
