--!strict

local hit_canvas = false
local hit_plot = false
local hit_scene = false

local function draw_bezier_mark(
	cx: number,
	cy: number,
	rx: number,
	ry: number,
	space: CoordSpace,
	fill_col: number,
	stroke_col: number
): ()
	canvas.begin_path()
	canvas.move_to(cx - rx, cy)
	canvas.cubic_to(cx - rx * 0.55, cy + ry * 1.35, cx + rx * 0.55, cy + ry * 1.35, cx + rx, cy)
	canvas.cubic_to(cx + rx * 0.55, cy - ry * 1.35, cx - rx * 0.55, cy - ry * 1.35, cx - rx, cy)
	canvas.close_path()
	canvas.fill(fill_col, { id = "bezier_mark", space = space })
	canvas.stroke(stroke_col, 2.2, { space = space })
end

return {
	draw = function(_ctx: UiContext): ()
		local raw_surf = state.get("active_surface")
		local active_surface = if type(raw_surf) == "string" then raw_surf else "none"
		local raw_hit = state.get("active_hit")
		local active_hit = if type(raw_hit) == "string" then raw_hit else "none"
		local raw_count = state.get("hit_count")
		local hit_count = if type(raw_count) == "number" then math.floor(raw_count) else 0

		local avail_w, avail_h = ui.avail_size()
		local gap = theme.gap
		local col_w = math.max(140.0, math.floor((avail_w - gap * 2.0) / 3.0))
		local surf_h = math.max(180.0, math.floor(avail_h - 26.0))

		local next_surface = active_surface
		local next_hit = active_hit
		local next_count = hit_count
		local state_dirty = false

		local function register_hit(surface_name: string, hit_id: string?, clicked: boolean): ()
			if hit_id == "bezier_mark" then
				if surface_name == "canvas" then
					hit_canvas = true
				elseif surface_name == "plot" then
					hit_plot = true
				elseif surface_name == "scene" then
					hit_scene = true
				end
				if clicked or next_surface ~= surface_name or next_hit ~= "bezier_mark" then
					next_surface = surface_name
					next_hit = "bezier_mark"
					if clicked then
						next_count = hit_count + 1
					end
					state_dirty = true
				end
			end
		end

		local accent_fill = theme.with_alpha(theme.accent, 195)
		local idle_fill = theme.with_alpha(theme.series_color(1), 150)
		local visited_fill = theme.with_alpha(theme.series_color(3), 175)

		-- Column 1: Canvas surface ("pixels")
		ui.group(function(): ()
			ui.text_mono("Canvas  |  space = \"pixels\"")
			local inp = canvas.begin("unified_canvas", col_w, surf_h)
			local _lp = canvas.local_pointer()
			local is_active = active_surface == "canvas" or inp.hit == "bezier_mark"

			canvas.rect_filled(0, 0, col_w, surf_h, theme.deep)
			for i = 1, 5 do
				local gx = (col_w / 6.0) * i
				local gy = (surf_h / 6.0) * i
				canvas.line(gx, 0, gx, surf_h, theme.rule_faint, 1.0)
				canvas.line(0, gy, col_w, gy, theme.rule_faint, 1.0)
			end
			canvas.line(col_w * 0.5, 10, col_w * 0.5, surf_h - 10, theme.rule, 1.0)
			canvas.line(10, surf_h * 0.5, col_w - 10, surf_h * 0.5, theme.rule, 1.0)

			local fill_col: number = if is_active then accent_fill elseif hit_canvas then visited_fill else idle_fill
			local stroke_col: number = if is_active then theme.text else theme.line
			draw_bezier_mark(col_w * 0.5, surf_h * 0.5, col_w * 0.30, surf_h * 0.24, "pixels", fill_col, stroke_col)
			canvas.circle_filled(col_w * 0.5, surf_h * 0.5, 4.0, stroke_col)

			local hit = canvas.hit()
			register_hit("canvas", hit, inp.clicked)
			local border_col: number = if next_surface == "canvas" then theme.accent else theme.rule
			local border_w: number = if next_surface == "canvas" then 2.0 else 1.0
			canvas.rect(1, 1, col_w - 2, surf_h - 2, border_col, border_w)
			canvas.text(10, 8, "id: bezier_mark", theme.secondary, { mono = true })
			canvas.finish()
		end)

		ui.same_line(0, gap)

		-- Column 2: Plot surface ("plot")
		ui.group(function(): ()
			ui.text_mono("Plot    |  space = \"plot\"")
			if plot.begin("##UnifiedPlot", {
				x_min = -1.5,
				x_max = 1.5,
				y_min = -1.5,
				y_max = 1.5,
				width = col_w,
				height = surf_h,
				legend = false,
			}) then
				local xs: { number } = {}
				local ys: { number } = {}
				for i = 0, 24 do
					local t = -1.4 + (2.8 * i) / 24.0
					table.insert(xs, t)
					table.insert(ys, 0.22 * math.sin(t * 2.4))
				end
				plot.line("ref", xs, ys, { color = theme.rule, line_weight = 1.2 })
				local lx1, ly1 = plot.plot_to_pixels(-1.5, 0.0)
				local lx2, ly2 = plot.plot_to_pixels(1.5, 0.0)
				plot.draw_line(lx1, ly1, lx2, ly2, theme.rule_faint, 1.0)

				local inp = canvas.input()
				local _lp = canvas.local_pointer()
				local is_active = active_surface == "plot" or inp.hit == "bezier_mark"
				local fill_col: number = if is_active then accent_fill elseif hit_plot then visited_fill else idle_fill
				local stroke_col: number = if is_active then theme.text else theme.line

				draw_bezier_mark(0.0, 0.0, 0.92, 0.72, "plot", fill_col, stroke_col)
				canvas.circle_filled(0.0, 0.0, 4.0, stroke_col, { space = "plot", screen_space = true })

				local hit = canvas.hit()
				register_hit("plot", hit, inp.clicked)
				if next_surface == "plot" then
					canvas.rect(-1.46, -1.46, 2.92, 2.92, theme.accent, 2.0, { space = "plot" })
				end
				canvas.text(10, 8, "id: bezier_mark", theme.secondary, { mono = true })
				plot.finish()
			end
		end)

		ui.same_line(0, gap)

		-- Column 3: Scene surface ("world")
		ui.group(function(): ()
			ui.text_mono("Scene   |  space = \"world\"")
			if scene.begin("unified_scene", col_w, surf_h, {
				camera = "pan_zoom",
				center_x = 0.0,
				center_y = 0.0,
				half_height = 1.5,
				interactive = false,
				axes = false,
			}) then
				local rxs: { number } = {}
				local rys: { number } = {}
				for i = 0, 23 do
					local ang = (2.0 * math.pi * i) / 24.0
					table.insert(rxs, 1.18 * math.cos(ang))
					table.insert(rys, 1.18 * math.sin(ang))
				end
				scene.points("orbit_ring", { xs = rxs, ys = rys, color = theme.rule, size = 4.5 })
				scene.draw_line(col_w * 0.5, 10, col_w * 0.5, surf_h - 10, theme.rule_faint, 1.0)
				scene.draw_line(10, surf_h * 0.5, col_w - 10, surf_h * 0.5, theme.rule_faint, 1.0)

				local inp = canvas.input()
				local _lp = canvas.local_pointer()
				local is_active = active_surface == "scene" or inp.hit == "bezier_mark"
				local fill_col: number = if is_active then accent_fill elseif hit_scene then visited_fill else idle_fill
				local stroke_col: number = if is_active then theme.text else theme.line

				draw_bezier_mark(0.0, 0.0, 0.92, 0.72, "world", fill_col, stroke_col)
				canvas.with_space("world", function(): ()
					canvas.circle_filled(0.0, 0.0, 4.0, stroke_col, { screen_space = true })
				end)

				local hit = canvas.hit()
				register_hit("scene", hit, inp.clicked)
				local border_col: number = if next_surface == "scene" then theme.accent else theme.rule
				local border_w: number = if next_surface == "scene" then 2.0 else 1.0
				canvas.rect(1, 1, col_w - 2, surf_h - 2, border_col, border_w)
				canvas.text(10, 8, "id: bezier_mark", theme.secondary, { mono = true })
				scene.finish()
			end
		end)

		if state_dirty then
			state.set("active_surface", next_surface)
			state.set("active_hit", next_hit)
			state.set("hit_count", next_count)
		end
	end,
}
