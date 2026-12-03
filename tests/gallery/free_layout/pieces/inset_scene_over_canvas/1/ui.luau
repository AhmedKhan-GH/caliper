--!strict

type ZoneSpec = {
	id: string,
	name: string,
	cx_frac: number,
	cy_frac: number,
	r_frac: number,
	center3d: { number },
	peak_x: number,
	spread: number,
	color_idx: number,
}

local ZONES: { ZoneSpec } = {
	{
		id = "zone_a",
		name = "Cluster A",
		cx_frac = 0.25,
		cy_frac = 0.34,
		r_frac = 0.14,
		center3d = { -0.58, 0.36, 0.22 },
		peak_x = 0.26,
		spread = 0.12,
		color_idx = 1,
	},
	{
		id = "zone_b",
		name = "Cluster B",
		cx_frac = 0.17,
		cy_frac = 0.72,
		r_frac = 0.13,
		center3d = { 0.56, 0.24, -0.34 },
		peak_x = 0.52,
		spread = 0.14,
		color_idx = 2,
	},
	{
		id = "zone_c",
		name = "Cluster C",
		cx_frac = 0.40,
		cy_frac = 0.70,
		r_frac = 0.13,
		center3d = { 0.04, -0.54, 0.42 },
		peak_x = 0.76,
		spread = 0.13,
		color_idx = 3,
	},
}

local function zone_label(zone_id: string): string
	for _, z in ipairs(ZONES) do
		if z.id == zone_id then
			return z.name
		end
	end
	return zone_id
end

return {
	draw = function(_ctx: UiContext): ()
		local raw_zone = state.get("selected_zone")
		local active_zone = if type(raw_zone) == "string" and #raw_zone > 0 then raw_zone else "zone_a"

		local raw_mode = state.get("inset_mode")
		local inset_mode = if type(raw_mode) == "number" and raw_mode >= 0.5 then 1 else 0

		-- Full-panel vector canvas layer (order = 0)
		ui.area("bg", 0.0, 0.0, 1.0, 1.0, { order = 0 }, function()
			local aw, ah = ui.avail_size()
			local cw = math.max(120.0, aw)
			local ch = math.max(120.0, ah)

			local inp = canvas.begin("field_canvas", cw, ch)
			canvas.rect_filled(0.0, 0.0, cw, ch, theme.deep)

			-- Subtle coordinate grid across the full panel
			local grid_step = math.max(36.0, math.floor(math.min(cw, ch) / 10.0))
			local gx = grid_step
			while gx < cw do
				canvas.line(gx, 0.0, gx, ch, theme.rule_faint, 1.0)
				gx += grid_step
			end
			local gy = grid_step
			while gy < ch do
				canvas.line(0.0, gy, cw, gy, theme.rule_faint, 1.0)
				gy += grid_step
			end

			-- Underlying hit-tested zone directly behind inset_scene to prove pointer occlusion
			canvas.rect_filled(
				cw * 0.56,
				ch * 0.04,
				cw * 0.41,
				ch * 0.46,
				theme.ground,
				{ id = "zone_under_inset" }
			)
			canvas.rect(cw * 0.56, ch * 0.04, cw * 0.41, ch * 0.46, theme.rule_faint, 1.0)

			-- Header caption in top-left clear of the right-hand inset stack
			local pad = math.max(16.0, theme.pad * 1.5)
			local mode_tag = if inset_mode == 1 then "Rear" else "Front"
			canvas.text(pad, 14.0, "Manifold Field", theme.text, { size = theme.ui_size + 2.0 })
			canvas.text(
				pad,
				38.0,
				string.format("Selected: %s  |  Angle: %s", zone_label(active_zone), mode_tag),
				theme.secondary,
				{ mono = true }
			)

			-- Connecting cubic Bezier bridges between clusters on the left stage
			local min_dim = math.min(cw, ch)
			local ax, ay = ZONES[1].cx_frac * cw, ZONES[1].cy_frac * ch
			local bx, by = ZONES[2].cx_frac * cw, ZONES[2].cy_frac * ch
			local cx_pt, cy_pt = ZONES[3].cx_frac * cw, ZONES[3].cy_frac * ch

			canvas.bezier_cubic(ax, ay, ax - 36.0, (ay + by) * 0.5, bx - 10.0, by - 30.0, bx, by, theme.rule, 2.0)
			canvas.bezier_cubic(ax, ay, ax + 50.0, (ay + cy_pt) * 0.5, cx_pt + 16.0, cy_pt - 34.0, cx_pt, cy_pt, theme.rule, 2.0)
			canvas.bezier_cubic(bx, by, (bx + cx_pt) * 0.5, by + 32.0, (bx + cx_pt) * 0.5, cy_pt + 32.0, cx_pt, cy_pt, theme.rule, 2.0)

			-- Hit-tested cluster regions
			for _, z in ipairs(ZONES) do
				local zx = z.cx_frac * cw
				local zy = z.cy_frac * ch
				local r = math.max(36.0, z.r_frac * min_dim)
				local is_active = (active_zone == z.id)
				local col = if is_active then theme.accent else theme.series_color(z.color_idx)
				local fill_col = theme.with_alpha(col, if is_active then 64 else 32)
				local ring_w = if is_active then 2.6 else 1.4

				canvas.circle_filled(zx, zy, r, fill_col, { id = z.id, hit_padding = 4.0 })
				canvas.circle(zx, zy, r, col, ring_w)
				canvas.circle(zx, zy, r * 0.58, theme.with_alpha(col, 130), 1.0)

				-- Procedural satellite glyphs inside each cluster
				for k = 1, 7 do
					local ang = (k / 7.0) * math.pi * 2.0 + z.color_idx * 0.6
					local dist = r * (0.28 + 0.36 * ((k * 3) % 5) / 4.0)
					local px = zx + math.cos(ang) * dist
					local py = zy + math.sin(ang) * dist
					canvas.circle_filled(px, py, if is_active then 4.0 else 3.0, col)
				end

				canvas.text(zx, zy + r + 14.0, z.name, if is_active then theme.text else theme.secondary, {
					mono = true,
					align_x = 0.5,
					align_y = 0.5,
				})
			end

			local hit_id = canvas.finish()
			if inp.hovered and inp.clicked and hit_id ~= nil then
				active_zone = hit_id
				state.set("selected_zone", hit_id)
			end
		end)

		-- Top-right overlapping inset 3-D scene (order = 10)
		ui.area("inset_scene", 0.56, 0.04, 0.41, 0.46, {
			order = 10,
			bg = theme.with_alpha(theme.plate, 235),
			border = true,
			padding = theme.space_2,
		}, function()
			ui.row(function()
				ui.text("3D Cluster Inset")
				ui.same_line(0.0, theme.space_3)
				if ui.small_button(if inset_mode == 1 then "Angle: Rear" else "Angle: Front") then
					inset_mode = if inset_mode == 1 then 0 else 1
					state.set("inset_mode", inset_mode)
				end
			end)

			local sw, sh = ui.avail_size()
			local vw = math.max(80.0, sw)
			local vh = math.max(80.0, sh)
			local az = if inset_mode == 1 then 142.0 else 38.0
			if
				scene.begin("inset_3d", vw, vh, {
					camera = "orbit",
					distance = 2.45,
					azimuth = az,
					elevation = 24.0,
					axes = true,
					labels = false,
					lock_view = true,
				})
			then
				local xs: { number } = {}
				local ys: { number } = {}
				local zs: { number } = {}
				local cols: { number } = {}

				for _, z in ipairs(ZONES) do
					local is_active = (active_zone == z.id)
					local col = if is_active then theme.accent else theme.series_color(z.color_idx)
					local c3 = z.center3d
					for k = 1, 14 do
						local theta = k * 2.39996 + z.color_idx
						local phi = (k / 15.0 - 0.5) * 1.4
						local rad = 0.14 + 0.18 * ((k * 5) % 7) / 6.0
						table.insert(xs, c3[1] + math.cos(theta) * math.cos(phi) * rad)
						table.insert(ys, c3[2] + math.sin(phi) * rad)
						table.insert(zs, c3[3] + math.sin(theta) * math.cos(phi) * rad)
						table.insert(cols, col)
					end
				end

				scene.points("clusters", {
					xs = xs,
					ys = ys,
					zs = zs,
					colors = cols,
					size = 7.0,
				})

				local c1 = ZONES[1].center3d
				local c2 = ZONES[2].center3d
				local c3 = ZONES[3].center3d
				scene.lines("simplex_links", {
					xs = { c1[1], c2[1], c2[1], c3[1], c3[1], c1[1] },
					ys = { c1[2], c2[2], c2[2], c3[2], c3[2], c1[2] },
					zs = { c1[3], c2[3], c2[3], c3[3], c3[3], c1[3] },
					color = theme.line,
					width = 1.6,
					strip = false,
				})

				local sinp = scene.finish()
				if sinp.clicked then
					inset_mode = if inset_mode == 1 then 0 else 1
					state.set("inset_mode", inset_mode)
				end
			end
		end)

		-- Bottom-right overlapping inset ImPlot chart (order = 10)
		ui.area("inset_plot", 0.56, 0.54, 0.41, 0.42, {
			order = 10,
			bg = theme.with_alpha(theme.plate, 235),
			border = true,
			padding = theme.space_2,
		}, function()
			local pw, ph = ui.avail_size()
			if
				plot.begin("Radial Density", {
					width = math.max(100.0, pw),
					height = math.max(80.0, ph),
					x_min = 0.0,
					x_max = 1.0,
					y_min = 0.0,
					y_max = 1.15,
					legend = true,
				})
			then
				local n = 41
				local xs: { number } = table.create(n, 0.0)
				for i = 1, n do
					xs[i] = (i - 1) / (n - 1)
				end
				for _, z in ipairs(ZONES) do
					local ys: { number } = table.create(n, 0.0)
					local amp = if active_zone == z.id then 1.0 else 0.58
					local shift = if inset_mode == 1 then 0.04 else 0.0
					for i = 1, n do
						local d = (xs[i] - (z.peak_x + shift)) / z.spread
						ys[i] = amp * math.exp(-0.5 * d * d)
					end
					local is_active = (active_zone == z.id)
					local col = if is_active then theme.accent else theme.series_color(z.color_idx)
					plot.line(z.name, xs, ys, {
						color = col,
						line_weight = if is_active then 2.6 else 1.3,
					})
				end
				plot.finish()
			end
		end)
	end,
}
