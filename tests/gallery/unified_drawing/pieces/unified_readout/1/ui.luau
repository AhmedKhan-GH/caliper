--!strict
return {
	draw = function(_ctx: UiContext): ()
		local raw_surf = state.get("active_surface")
		local active_surface = if type(raw_surf) == "string" then raw_surf else "none"
		local raw_hit = state.get("active_hit")
		local active_hit = if type(raw_hit) == "string" then raw_hit else "none"
		local raw_count = state.get("hit_count")
		local hit_count = if type(raw_count) == "number" then math.clamp(math.floor(raw_count), 0, 999) else 0
		local count_str = tostring(hit_count)

		local avail_w, avail_h = ui.avail_size()
		local cw = math.max(240.0, avail_w)
		local ch = math.max(96.0, avail_h)

		canvas.begin("unified_readout_canvas", cw, ch)
		canvas.rect_filled(0, 0, cw, ch, theme.ground)

		local pad = 12.0
		local gap = 10.0
		local summary_w = math.max(220.0, math.floor(cw * 0.31))
		local cards_x = pad + summary_w + gap
		local cards_total_w = math.max(240.0, cw - cards_x - pad)
		local card_w = math.floor((cards_total_w - gap * 2.0) / 3.0)
		local card_h = math.max(56.0, ch - pad * 2.0)

		-- Left summary badge
		canvas.rounded_rect_filled(pad, pad, summary_w, card_h, 4.0, theme.deep)
		local summary_border: number = if active_hit == "bezier_mark" then theme.accent else theme.rule
		canvas.rounded_rect(pad, pad, summary_w, card_h, 4.0, summary_border, 1.5)
		canvas.text(
			pad + 12.0,
			pad + 14.0,
			"surface: " .. active_surface,
			theme.text,
			{ mono = true }
		)
		local hit_text_col: number = if active_hit == "bezier_mark" then theme.accent else theme.secondary
		canvas.text(
			pad + 12.0,
			pad + 42.0,
			"hit: " .. active_hit .. "   hits: " .. count_str,
			hit_text_col,
			{ mono = true }
		)

		-- Three surface indicator cards
		local specs: { { id: string, title: string, space: string } } = {
			{ id = "canvas", title = "Canvas", space = "pixels" },
			{ id = "plot", title = "Plot", space = "plot" },
			{ id = "scene", title = "Scene", space = "world" },
		}

		for idx, item in ipairs(specs) do
			local cx = cards_x + (idx - 1) * (card_w + gap)
			local is_on = active_surface == item.id and active_hit == "bezier_mark"
			local bg: number = if is_on then theme.with_alpha(theme.accent, 55) else theme.deep
			local border: number = if is_on then theme.accent else theme.rule
			local bw: number = if is_on then 2.0 else 1.0

			canvas.rounded_rect_filled(cx, pad, card_w, card_h, 4.0, bg)
			canvas.rounded_rect(cx, pad, card_w, card_h, 4.0, border, bw)

			local dot_col: number = if is_on then theme.accent else theme.rule
			canvas.circle_filled(cx + 16.0, pad + 21.0, 5.0, dot_col)
			canvas.text(cx + 28.0, pad + 14.0, item.title, theme.text, { mono = true })
			local sub_col: number = if is_on then theme.text else theme.secondary
			local status_label: string = if is_on then "HIT" else "idle"
			canvas.text(
				cx + 12.0,
				pad + 42.0,
				"space=" .. item.space .. "  " .. status_label,
				sub_col,
				{ mono = true }
			)
		end

		canvas.finish()
	end,
}
