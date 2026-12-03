--!strict

local function eval_polyline(pts: { { number } }, t: number): (number, number)
	local n = #pts
	if n == 0 then
		return 0.0, 0.0
	end
	if n == 1 then
		return pts[1][1], pts[1][2]
	end
	local cum: { number } = { 0.0 }
	local total = 0.0
	for i = 2, n do
		local dx = pts[i][1] - pts[i - 1][1]
		local dy = pts[i][2] - pts[i - 1][2]
		total += math.sqrt(dx * dx + dy * dy)
		table.insert(cum, total)
	end
	local tc = math.clamp(t, 0.0, 1.0)
	if total <= 1e-9 or tc <= 0.0 then
		return pts[1][1], pts[1][2]
	end
	if tc >= 1.0 then
		return pts[n][1], pts[n][2]
	end
	local target = tc * total
	for i = 1, n - 1 do
		if target <= cum[i + 1] or i == n - 1 then
			local seg = cum[i + 1] - cum[i]
			local u = if seg > 1e-9 then math.clamp((target - cum[i]) / seg, 0.0, 1.0) else 0.0
			return pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u, pts[i][2] + (pts[i + 1][2] - pts[i][2]) * u
		end
	end
	return pts[n][1], pts[n][2]
end

local function format_keys(keys: { MarkKey }): string
	if #keys == 0 then
		return "none"
	end
	local parts: { string } = {}
	for i = 1, math.min(#keys, 6) do
		table.insert(parts, tostring(keys[i]))
	end
	local joined = table.concat(parts, " ")
	if #keys > 6 then
		joined ..= " +" .. tostring(#keys - 6)
	end
	return joined
end

local function make_key_set(keys: { MarkKey }): { [string]: boolean }
	local set: { [string]: boolean } = {}
	for _, k in ipairs(keys) do
		set[tostring(k)] = true
	end
	return set
end

return {
	draw = function(_ctx: UiContext): ()
		local raw_t = state.get("path_t")
		local path_t = if type(raw_t) == "number" then math.clamp(raw_t, 0.0, 1.0) else 0.125
		local raw_last = state.get("last_gesture")
		local last_gesture = if type(raw_last) == "string" then raw_last else "idle"
		local raw_pk = state.get("plot_keys")
		local prev_plot_keys = if type(raw_pk) == "string" then raw_pk else "none"
		local raw_sk = state.get("scene_keys")
		local prev_scene_keys = if type(raw_sk) == "string" then raw_sk else "none"

		local avail_w, avail_h = ui.avail_size()
		local gap = theme.gap
		local col_w = math.max(160.0, math.floor((avail_w - gap * 2.0) / 3.0))
		local surf_h = math.max(200.0, math.floor(avail_h - 26.0))

		local snap_ticks: { number } = { 0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0 }

		-- Column 1: Canvas surface with constrained polyline path canvas.drag
		ui.group(function(): ()
			ui.text_mono("Canvas  |  canvas.drag (path)")
			canvas.begin("gesture_drag_canvas", col_w, surf_h)
			canvas.rect_filled(0, 0, col_w, surf_h, theme.deep)

			for i = 1, 5 do
				local gx = (col_w / 6.0) * i
				local gy = (surf_h / 6.0) * i
				canvas.line(gx, 0, gx, surf_h, theme.rule_faint, 1.0)
				canvas.line(0, gy, col_w, gy, theme.rule_faint, 1.0)
			end

			local track: { { number } } = {
				{ col_w * 0.14, surf_h * 0.78 },
				{ col_w * 0.40, surf_h * 0.30 },
				{ col_w * 0.62, surf_h * 0.68 },
				{ col_w * 0.86, surf_h * 0.22 },
			}

			local hx, hy = eval_polyline(track, path_t)
			local drag: DragState
			hx, hy, drag = canvas.drag("path_knob", hx, hy, {
				path = track,
				snap_values = snap_ticks,
				radius = 22.0,
			})
			local next_t = if drag.t ~= nil then drag.t else path_t
			if drag.changed and math.abs(next_t - path_t) > 1e-6 then
				path_t = next_t
				last_gesture = "drag"
				state.set("path_t", path_t)
				state.set("last_gesture", "drag")
			end

			-- Draw full polyline guide + snapped ticks + progress highlight up to path_t
			canvas.polyline(track, theme.rule, false, 3.0, { cap = "round", join = "round" })
			local prog_pts: { { number } } = {}
			local seg_steps = 24
			for s = 0, seg_steps do
				local st = path_t * (s / seg_steps)
				local px, py = eval_polyline(track, st)
				table.insert(prog_pts, { px, py })
			end
			if #prog_pts >= 2 then
				canvas.polyline(prog_pts, theme.accent, false, 3.5, { cap = "round", join = "round" })
			end

			for _, tick_t in ipairs(snap_ticks) do
				local tx, ty = eval_polyline(track, tick_t)
				local tick_col: number = if tick_t <= path_t + 1e-4 then theme.accent else theme.secondary
				canvas.circle_filled(tx, ty, 3.0, tick_col)
			end

			local knob_fill: number = if drag.active then theme.warning else theme.accent
			canvas.circle_filled(hx, hy, 11.0, theme.with_alpha(knob_fill, 64))
			canvas.circle_filled(hx, hy, 7.5, knob_fill, { id = "path_knob", hit_padding = 8.0 })
			canvas.circle(hx, hy, 7.5, theme.text, 1.5)

			local border_col: number = if last_gesture == "drag" or drag.active then theme.accent else theme.rule
			local border_w: number = if last_gesture == "drag" or drag.active then 2.0 else 1.0
			canvas.rect(1, 1, col_w - 2, surf_h - 2, border_col, border_w)
			canvas.text(10, 8, string.format("t = %.3f  snap = 1/8", path_t), theme.secondary, { mono = true })
			canvas.finish()
		end)

		ui.same_line(0, gap)

		-- Column 2: Plot surface with keyed scatter marks and canvas.brush
		ui.group(function(): ()
			ui.text_mono("Plot    |  canvas.brush (keys)")
			if plot.begin("##HostGesturePlot", {
				x_min = 0.0,
				x_max = 10.0,
				y_min = 0.0,
				y_max = 10.0,
				width = col_w,
				height = surf_h,
				legend = false,
			}) then
				local pxs: { number } = {}
				local pys: { number } = {}
				local pkeys: { string } = {}
				for i = 1, 6 do
					local ang = (i - 1) * 1.04719755
					table.insert(pxs, 2.6 + 0.85 * math.cos(ang))
					table.insert(pys, 2.7 + 0.85 * math.sin(ang))
					table.insert(pkeys, "p" .. tostring(i))
				end
				for i = 1, 6 do
					local ang = (i - 1) * 1.04719755 + 0.4
					table.insert(pxs, 7.4 + 0.85 * math.cos(ang))
					table.insert(pys, 7.3 + 0.85 * math.sin(ang))
					table.insert(pkeys, "p" .. tostring(i + 6))
				end

				plot.scatter("clusters", pxs, pys, {
					color = theme.series_color(1),
					marker_size = 5.5,
					keys = pkeys,
					key_space = "plot_marks",
				})

				local bkeys, bstate = canvas.brush("plot_brush", { key_space = "plot_marks" })
				local bset = make_key_set(bkeys)
				for i = 1, #pkeys do
					if bset[pkeys[i]] then
						canvas.circle(pxs[i], pys[i], 8.5, theme.accent, 2.0, {
							space = "plot",
							screen_space = true,
						})
					end
				end

				if bstate.changed then
					local joined = format_keys(bkeys)
					if joined ~= prev_plot_keys or last_gesture ~= "brush" then
						last_gesture = "brush"
						state.set("plot_count", #bkeys)
						state.set("plot_keys", joined)
						state.set("last_gesture", "brush")
					end
				end

				canvas.text(10, 8, string.format("brushed = %d / %d", #bkeys, #pkeys), theme.secondary, { mono = true })
				plot.finish()
			end
		end)

		ui.same_line(0, gap)

		-- Column 3: Scene surface with world-space marks and canvas.lasso
		ui.group(function(): ()
			ui.text_mono("Scene   |  canvas.lasso (world)")
			if scene.begin("gesture_scene_vp", col_w, surf_h, {
				half_height = 1.6,
				axes = true,
				labels = false,
			}) then
				local sxs: { number } = {}
				local sys: { number } = {}
				local skeys: { string } = {}
				for i = 1, 5 do
					local ang = (i - 1) * 1.25663706
					table.insert(sxs, -0.45 + 0.30 * math.cos(ang))
					table.insert(sys, 0.55 + 0.30 * math.sin(ang))
					table.insert(skeys, "s" .. tostring(i))
				end
				for i = 1, 5 do
					local ang = (i - 1) * 1.25663706 + 0.3
					table.insert(sxs, 0.45 + 0.30 * math.cos(ang))
					table.insert(sys, -0.55 + 0.30 * math.sin(ang))
					table.insert(skeys, "s" .. tostring(i + 5))
				end

				scene.points("world_cloud", {
					xs = sxs,
					ys = sys,
					color = theme.series_color(2),
					size = 7.0,
				})

				for i = 1, #skeys do
					canvas.circle_filled(sxs[i], sys[i], 4.5, theme.series_color(2), {
						space = "world",
						screen_space = true,
						key = skeys[i],
						key_space = "scene_marks",
					})
				end

				local lkeys, lstate = canvas.lasso("scene_lasso", { key_space = "scene_marks" })
				local lset = make_key_set(lkeys)
				for i = 1, #skeys do
					if lset[skeys[i]] then
						canvas.circle(sxs[i], sys[i], 9.0, theme.accent, 2.0, {
							space = "world",
							screen_space = true,
						})
					end
				end

				if lstate.changed then
					local joined = format_keys(lkeys)
					if joined ~= prev_scene_keys or last_gesture ~= "lasso" then
						last_gesture = "lasso"
						state.set("scene_count", #lkeys)
						state.set("scene_keys", joined)
						state.set("last_gesture", "lasso")
					end
				end

				local border_col: number = if last_gesture == "lasso" or lstate.active then theme.accent else theme.rule
				local border_w: number = if last_gesture == "lasso" or lstate.active then 2.0 else 1.0
				canvas.rect(1, 1, col_w - 2, surf_h - 2, border_col, border_w)
				canvas.text(10, 8, string.format("lassoed = %d / %d", #lkeys, #skeys), theme.secondary, { mono = true })
				scene.finish()
			end
		end)
	end,
}
