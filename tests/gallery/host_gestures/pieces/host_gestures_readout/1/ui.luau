--!strict
return {
	draw = function(_ctx: UiContext): ()
		local raw_t = state.get("path_t")
		local path_t = if type(raw_t) == "number" then math.clamp(raw_t, 0.0, 1.0) else 0.125
		local raw_pc = state.get("plot_count")
		local plot_count = if type(raw_pc) == "number" then math.floor(raw_pc) else 0
		local raw_pk = state.get("plot_keys")
		local plot_keys = if type(raw_pk) == "string" then raw_pk else "none"
		local raw_sc = state.get("scene_count")
		local scene_count = if type(raw_sc) == "number" then math.floor(raw_sc) else 0
		local raw_sk = state.get("scene_keys")
		local scene_keys = if type(raw_sk) == "string" then raw_sk else "none"
		local raw_last = state.get("last_gesture")
		local last_gesture = if type(raw_last) == "string" then raw_last else "idle"

		local avail_w, avail_h = ui.avail_size()
		local cw = math.max(240.0, avail_w)
		local ch = math.max(96.0, avail_h)

		canvas.begin("host_gestures_readout_canvas", cw, ch)
		canvas.rect_filled(0, 0, cw, ch, theme.ground)

		local pad = 10.0
		local gap = 10.0
		local card_w = math.floor((cw - pad * 2.0 - gap * 2.0) / 3.0)
		local card_h = math.max(72.0, ch - pad * 2.0)

		-- Card 1: Path Drag
		do
			local cx = pad
			local active = last_gesture == "drag"
			local bg: number = if active then theme.with_alpha(theme.accent, 38) else theme.deep
			local border: number = if active then theme.accent else theme.rule
			local bw: number = if active then 2.0 else 1.0
			canvas.rounded_rect_filled(cx, pad, card_w, card_h, 4.0, bg)
			canvas.rounded_rect(cx, pad, card_w, card_h, 4.0, border, bw)
			canvas.circle_filled(cx + 15.0, pad + 18.0, 4.5, if active then theme.accent else theme.rule)
			canvas.text(cx + 26.0, pad + 11.0, string.format("Path Drag   t = %.3f", path_t), theme.text, { mono = true })
			local bar_x = cx + 12.0
			local bar_y = pad + 44.0
			local bar_w = math.max(40.0, card_w - 24.0)
			canvas.rounded_rect_filled(bar_x, bar_y, bar_w, 10.0, 3.0, theme.plate)
			if path_t > 0.0 then
				canvas.rounded_rect_filled(bar_x, bar_y, math.max(6.0, bar_w * path_t), 10.0, 3.0, theme.accent)
			end
		end

		-- Card 2: Plot Brush
		do
			local cx = pad + card_w + gap
			local active = last_gesture == "brush"
			local has_sel = plot_count > 0
			local bg: number = if active then theme.with_alpha(theme.accent, 38) else theme.deep
			local border: number = if active then theme.accent else theme.rule
			local bw: number = if active then 2.0 else 1.0
			canvas.rounded_rect_filled(cx, pad, card_w, card_h, 4.0, bg)
			canvas.rounded_rect(cx, pad, card_w, card_h, 4.0, border, bw)
			canvas.circle_filled(cx + 15.0, pad + 18.0, 4.5, if has_sel then theme.accent else theme.rule)
			canvas.text(
				cx + 26.0,
				pad + 11.0,
				string.format("Plot Brush  n = %d", plot_count),
				theme.text,
				{ mono = true }
			)
			canvas.text(
				cx + 12.0,
				pad + 42.0,
				"keys: " .. plot_keys,
				if has_sel then theme.accent else theme.secondary,
				{ mono = true }
			)
		end

		-- Card 3: Scene Lasso
		do
			local cx = pad + (card_w + gap) * 2.0
			local active = last_gesture == "lasso"
			local has_sel = scene_count > 0
			local bg: number = if active then theme.with_alpha(theme.accent, 38) else theme.deep
			local border: number = if active then theme.accent else theme.rule
			local bw: number = if active then 2.0 else 1.0
			canvas.rounded_rect_filled(cx, pad, card_w, card_h, 4.0, bg)
			canvas.rounded_rect(cx, pad, card_w, card_h, 4.0, border, bw)
			canvas.circle_filled(cx + 15.0, pad + 18.0, 4.5, if has_sel then theme.accent else theme.rule)
			canvas.text(
				cx + 26.0,
				pad + 11.0,
				string.format("Scene Lasso n = %d", scene_count),
				theme.text,
				{ mono = true }
			)
			canvas.text(
				cx + 12.0,
				pad + 42.0,
				"keys: " .. scene_keys,
				if has_sel then theme.accent else theme.secondary,
				{ mono = true }
			)
		end

		canvas.finish()
	end,
}
