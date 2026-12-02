--!strict
return {
	draw = function(_ctx: UiContext): ()
		local raw = state.get("probe_pos")
		local pos = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.25
		local angle = 2.0 * math.pi * pos
		local response = 0.5 + 0.38 * math.cos(angle)
		local phase = if pos < 0.33 then "Early" elseif pos < 0.67 then "Mid" else "Late"

		local avail_w, avail_h = ui.avail_size()
		local cw = math.max(140.0, avail_w)
		local ch = math.max(140.0, avail_h)

		canvas.begin("probe_readout_canvas", cw, ch)
		canvas.rect_filled(0, 0, cw, ch, theme.ground)

		local pad = math.max(16.0, theme.pad * 2.0)
		local inner_w = math.max(40.0, cw - pad * 2.0)

		canvas.text(pad, 14.0, string.format("Position  %.2f  (%s)", pos, phase), theme.text, { mono = true })
		canvas.text(pad, 36.0, string.format("Response  %.3f", response), theme.secondary, { mono = true })

		-- Horizontal position meter
		local bar_y = 68.0
		local bar_h = 22.0
		canvas.rect_filled(pad, bar_y, inner_w, bar_h, theme.deep)
		canvas.rect_filled(pad, bar_y, inner_w * pos, bar_h, theme.accent)
		canvas.rect(pad, bar_y, inner_w, bar_h, theme.rule, 1.0)

		-- Horizontal response meter
		local resp_y = 104.0
		canvas.rect_filled(pad, resp_y, inner_w, bar_h, theme.deep)
		canvas.rect_filled(pad, resp_y, inner_w * response, bar_h, theme.line)
		canvas.rect(pad, resp_y, inner_w, bar_h, theme.rule, 1.0)

		-- Linked phase dial in lower region
		local dial_top = 152.0
		local dial_space = math.max(60.0, ch - dial_top - pad)
		local radius = math.max(24.0, math.min(inner_w, dial_space) * 0.42)
		local cx = cw * 0.5
		local cy = dial_top + dial_space * 0.5
		canvas.circle_filled(cx, cy, radius, theme.deep)
		canvas.circle(cx, cy, radius, theme.rule, 1.5)
		local px = cx + math.cos(angle - math.pi * 0.5) * (radius - 8.0)
		local py = cy + math.sin(angle - math.pi * 0.5) * (radius - 8.0)
		canvas.line(cx, cy, px, py, theme.accent, 3.0)
		canvas.circle_filled(px, py, 7.0, theme.accent)
		canvas.circle_filled(cx, cy, 4.0, theme.text)

		canvas.finish()
	end,
}
