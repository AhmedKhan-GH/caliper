--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw_az = state.get("azimuth")
        local raw_el = state.get("elevation")
        local raw_dist = state.get("distance")
        local az: number = if type(raw_az) == "number" then raw_az else 34.0
        local el: number = if type(raw_el) == "number" then raw_el else 22.0
        local dist: number = if type(raw_dist) == "number" then raw_dist else 3.2

        local aw, ah = ui.avail_size()
        if scene.begin("manifold_vp", aw, ah, {
            camera = "orbit",
            azimuth = az,
            elevation = el,
            distance = dist,
            target = { 0.0, 0.0, 0.0 },
            lock_view = true,
            axes = true,
            labels = false,
        }) then
            scene.points("cloud", {
                source = "manifold",
                x = 1,
                y = 2,
                z = 3,
                color_col = 4,
                colormap = "turbo",
                vmin = 0.0,
                vmax = 1.0,
                size = 2.0,
            })
            scene.draw_rect_filled(12, 12, 290, 28, theme.with_alpha(theme.plate, 215))
            scene.draw_rect(12, 12, 290, 28, theme.rule, 1.0)
            scene.draw_text(
                20,
                19,
                string.format("1,000,000 points · turbo · az %.0f deg", az),
                theme.text,
                true
            )
            scene.finish()
        end
    end,
}
