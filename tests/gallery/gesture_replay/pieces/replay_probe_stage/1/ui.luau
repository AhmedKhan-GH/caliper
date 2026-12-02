--!strict
local dragging = false

return {
	draw = function(_ctx: UiContext): ()
		local raw = state.get("probe_pos")
		local pos = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.25

		local avail_w, avail_h = ui.avail_size()
		local cw = math.max(160.0, avail_w)
		local ch = math.max(140.0, avail_h)

		local inp = canvas.begin("probe_stage_canvas", cw, ch)
		canvas.rect_filled(0, 0, cw, ch, theme.deep)

		local pad_x = math.max(24.0, theme.pad * 3.0)
		local track_x0 = pad_x
		local track_x1 = math.max(track_x0 + 40.0, cw - pad_x)
		local track_w = track_x1 - track_x0
		local curve_top = 48.0
		local curve_bot = math.max(curve_top + 40.0, ch - 88.0)
		local track_y = math.min(ch - 36.0, curve_bot + 36.0)

		local lp = canvas.local_pointer()
		if lp.pressed then
			local hx_now = track_x0 + pos * track_w
			local on_handle = inp.hit == "probe_handle"
				or (math.abs(lp.x - hx_now) <= 22.0 and math.abs(lp.y - track_y) <= 26.0)
			local on_track = lp.x >= track_x0 - 12.0
				and lp.x <= track_x1 + 12.0
				and lp.y >= curve_top
				and lp.y <= track_y + 26.0
			if on_handle or on_track then
				dragging = true
				local next_pos = math.clamp((lp.x - track_x0) / track_w, 0.0, 1.0)
				if math.abs(next_pos - pos) > 1e-4 then
					pos = next_pos
					state.set("probe_pos", pos)
				end
			end
		end

		if dragging and lp.down then
			local next_pos = math.clamp((lp.x - track_x0) / track_w, 0.0, 1.0)
			if math.abs(next_pos - pos) > 1e-4 then
				pos = next_pos
				state.set("probe_pos", pos)
			end
		elseif not lp.down then
			dragging = false
		end

		-- Header caption
		canvas.text(
			pad_x,
			14.0,
			string.format("Drag handle across track  |  probe_pos = %.2f", pos),
			theme.text,
			{ mono = true }
		)

		-- Reference grid and wave curve
		local curve_h = curve_bot - curve_top
		canvas.rect_filled(track_x0, curve_top, track_w, curve_h, theme.ground)
		canvas.rect(track_x0, curve_top, track_w, curve_h, theme.rule, 1.0)

		local segs = 48
		local prev_x = track_x0
		local prev_y = curve_bot - (0.5 + 0.38 * math.cos(0.0)) * curve_h
		for s = 1, segs do
			local f = s / segs
			local nx = track_x0 + f * track_w
			local val = 0.5 + 0.38 * math.cos(2.0 * math.pi * f)
			local ny = curve_bot - val * curve_h
			canvas.line(prev_x, prev_y, nx, ny, theme.line, 2.0)
			prev_x = nx
			prev_y = ny
		end

		-- Active probe vertical cursor and sample dot
		local hx = track_x0 + pos * track_w
		local sample_val = 0.5 + 0.38 * math.cos(2.0 * math.pi * pos)
		local sample_y = curve_bot - sample_val * curve_h
		canvas.line(hx, curve_top, hx, curve_bot, theme.accent, 2.0)
		canvas.circle_filled(hx, sample_y, 6.0, theme.accent)
		canvas.circle(hx, sample_y, 8.5, theme.text, 1.5)

		-- Track rail and ticks
		canvas.line(track_x0, track_y, track_x1, track_y, theme.rule, 4.0)
		canvas.line(track_x0, track_y, hx, track_y, theme.accent, 4.0)
		for k = 0, 4 do
			local tx = track_x0 + (k / 4.0) * track_w
			canvas.line(tx, track_y - 7.0, tx, track_y + 7.0, theme.secondary, 1.2)
		end

		-- Draggable handle
		local handle_r = if dragging then 13.0 else 11.0
		canvas.circle_filled(hx, track_y, handle_r, theme.accent, { id = "probe_handle", hit_padding = 10.0 })
		canvas.circle(hx, track_y, handle_r, theme.text, 2.0)

		canvas.finish()
	end,
}
