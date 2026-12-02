--!strict
local NUM_TILES = 24
local GRID_COLS = 4
local GRID_ROWS = 6
local DURATION_S = 0.36

return {
	draw = function(_ctx: UiContext): ()
		local raw_mode = state.get("arrange_grid")
		local in_grid = raw_mode == true

		local avail_w, avail_h = ui.avail_size()
		local cw = math.max(320.0, avail_w)
		local ch = math.max(240.0, avail_h)

		canvas.begin("motion_stage_canvas", cw, ch)
		canvas.rect_filled(0.0, 0.0, cw, ch, theme.deep)

		-- Header bar controls
		local pad = 20.0
		local btn_w = 164.0
		local btn_h = 28.0
		local btn_x = cw - pad - btn_w
		local btn_y = 10.0

		local lp = canvas.local_pointer()
		if
			lp.clicked
			and lp.x >= btn_x
			and lp.x <= btn_x + btn_w
			and lp.y >= btn_y
			and lp.y <= btn_y + btn_h
		then
			in_grid = not in_grid
			state.set("arrange_grid", in_grid)
		end

		-- Stage layout: left scatter cloud, right sorted margin grid
		local top_y = 52.0
		local stage_h = math.max(120.0, ch - top_y - pad)
		local gap = 20.0
		local scatter_x = pad
		local scatter_w = math.floor((cw - 2.0 * pad - gap) * 0.52)
		local grid_x = scatter_x + scatter_w + gap
		local grid_w = math.max(120.0, cw - grid_x - pad)

		-- Scatter frame and class-border diagonal guide
		canvas.rect_filled(scatter_x, top_y, scatter_w, stage_h, theme.ground)
		canvas.rect(scatter_x, top_y, scatter_w, stage_h, theme.rule, 1.0)
		canvas.text(scatter_x + 12.0, top_y + 10.0, "Projection Space (Scatter)", theme.secondary, { mono = true })

		local plot_x0 = scatter_x + 28.0
		local plot_y0 = top_y + 40.0
		local plot_w = math.max(60.0, scatter_w - 56.0)
		local plot_h = math.max(60.0, stage_h - 60.0)
		canvas.line(plot_x0, plot_y0 + plot_h * 0.5, plot_x0 + plot_w, plot_y0 + plot_h * 0.5, theme.rule_faint, 1.0)
		canvas.line(plot_x0 + plot_w * 0.5, plot_y0, plot_x0 + plot_w * 0.5, plot_y0 + plot_h, theme.rule_faint, 1.0)
		canvas.line(plot_x0, plot_y0 + plot_h, plot_x0 + plot_w, plot_y0, theme.rule, 1.2)

		-- Sorted margin grid frame and faint target slots
		canvas.rect_filled(grid_x, top_y, grid_w, stage_h, theme.ground)
		canvas.rect(grid_x, top_y, grid_w, stage_h, theme.rule, 1.0)
		canvas.text(grid_x + 12.0, top_y + 10.0, "Sorted Margin Grid (Low -> High)", theme.secondary, { mono = true })

		local g_pad = 12.0
		local g_top = top_y + 38.0
		local g_inner_w = math.max(80.0, grid_w - 2.0 * g_pad)
		local g_inner_h = math.max(80.0, stage_h - 50.0)
		local cell_gap = 8.0
		local cell_w = (g_inner_w - cell_gap * (GRID_COLS - 1)) / GRID_COLS
		local cell_h = (g_inner_h - cell_gap * (GRID_ROWS - 1)) / GRID_ROWS

		for idx = 1, NUM_TILES do
			local zero = idx - 1
			local col_i = zero % GRID_COLS
			local row_i = math.floor(zero / GRID_COLS)
			local sx = grid_x + g_pad + col_i * (cell_w + cell_gap)
			local sy = g_top + row_i * (cell_h + cell_gap)
			canvas.rounded_rect(sx, sy, cell_w, cell_h, 4.0, theme.rule_faint, 1.0)
		end

		-- Precompute deterministic scatter origins and grid targets, then ease each tile
		local origins_x: { number } = {}
		local origins_y: { number } = {}
		local curr_x: { number } = {}
		local curr_y: { number } = {}
		local curr_hw: { number } = {}
		local curr_hh: { number } = {}
		local tile_cols: { number } = {}
		local margins: { number } = {}

		local target_hw = if in_grid then math.max(14.0, cell_w * 0.46) else 11.0
		local target_hh = if in_grid then math.max(12.0, cell_h * 0.44) else 11.0

		for idx = 1, NUM_TILES do
			local margin = (idx - 0.5) / NUM_TILES
			local cls = ((idx * 7 + 3) % 4) + 1
			local col = theme.series_color(cls)

			local angle = idx * 2.399963229728653
			local spread = 0.14 + 0.34 * margin
			local u = math.clamp(0.5 + math.cos(angle) * spread, 0.08, 0.92)
			local v = math.clamp(0.5 + math.sin(angle) * spread, 0.08, 0.92)
			local ox = plot_x0 + u * plot_w
			local oy = plot_y0 + v * plot_h

			local zero = idx - 1
			local col_i = zero % GRID_COLS
			local row_i = math.floor(zero / GRID_COLS)
			local gx = grid_x + g_pad + col_i * (cell_w + cell_gap) + cell_w * 0.5
			local gy = g_top + row_i * (cell_h + cell_gap) + cell_h * 0.5

			local tx = if in_grid then gx else ox
			local ty = if in_grid then gy else oy

			local px, py = anim.vec2("tile_" .. tostring(idx), tx, ty, {
				duration = DURATION_S,
				curve = "out_cubic",
			})
			local hw, hh = anim.vec2("size_" .. tostring(idx), target_hw, target_hh, {
				duration = DURATION_S,
				curve = "smooth",
			})

			origins_x[idx] = ox
			origins_y[idx] = oy
			curr_x[idx] = px
			curr_y[idx] = py
			curr_hw[idx] = hw
			curr_hh[idx] = hh
			tile_cols[idx] = col
			margins[idx] = margin
		end

		-- Pass 1: scatter anchors and eased flight trails
		for idx = 1, NUM_TILES do
			local ox = origins_x[idx]
			local oy = origins_y[idx]
			local px = curr_x[idx]
			local py = curr_y[idx]
			local col = tile_cols[idx]

			canvas.circle(ox, oy, 4.5, theme.with_alpha(col, 110), 1.0)
			local dx = px - ox
			local dy = py - oy
			if (dx * dx + dy * dy) > 4.0 then
				local mx = (ox + px) * 0.5
				local my = (oy + py) * 0.5 - 24.0
				canvas.bezier_quad(ox, oy, mx, my, px, py, theme.with_alpha(col, 95), 1.4)
			end
		end

		-- Pass 2: animated tiles with class stripe and margin bar
		for idx = 1, NUM_TILES do
			local px = curr_x[idx]
			local py = curr_y[idx]
			local hw = curr_hw[idx]
			local hh = curr_hh[idx]
			local col = tile_cols[idx]
			local margin = margins[idx]
			local rx = px - hw
			local ry = py - hh
			local rw = hw * 2.0
			local rh = hh * 2.0
			local corner = math.min(6.0, math.min(hw, hh) * 0.45)

			canvas.rounded_rect_filled(rx, ry, rw, rh, corner, theme.plate)
			canvas.rounded_rect(rx, ry, rw, rh, corner, col, 1.6)

			-- Class badge dot
			local dot_r = math.max(2.5, math.min(4.5, rh * 0.16))
			canvas.circle_filled(rx + dot_r + 5.0, ry + dot_r + 5.0, dot_r, col)

			-- Margin bar at bottom of tile
			local bar_pad = 5.0
			local bar_w = math.max(4.0, rw - 2.0 * bar_pad)
			local bar_h = math.max(3.0, math.min(6.0, rh * 0.18))
			local bar_y = ry + rh - bar_pad - bar_h
			canvas.rect_filled(rx + bar_pad, bar_y, bar_w, bar_h, theme.rule_faint)
			canvas.rect_filled(rx + bar_pad, bar_y, math.max(2.0, bar_w * margin), bar_h, col)
		end

		-- Header title, live motion status badge, and toggle pill
		local is_settled = anim.settled()
		local mode_tag = if in_grid then "grid" else "scatter"
		canvas.text(
			pad,
			15.0,
			string.format("Host Motion  |  mode=%s  |  out_cubic + smooth (%.2fs)", mode_tag, DURATION_S),
			theme.text,
			{ mono = true }
		)

		local badge_w = 104.0
		local badge_x = btn_x - badge_w - 12.0
		local badge_col = if is_settled then theme.status_run else theme.warning
		local badge_label = if is_settled then "SETTLED" else "MOVING"
		canvas.rounded_rect_filled(badge_x, btn_y, badge_w, btn_h, 4.0, theme.plate)
		canvas.rounded_rect(badge_x, btn_y, badge_w, btn_h, 4.0, badge_col, 1.5)
		canvas.text(badge_x + badge_w * 0.5, btn_y + btn_h * 0.5, badge_label, badge_col, {
			mono = true,
			align_x = 0.5,
			align_y = 0.5,
		})

		local btn_fill = if in_grid then theme.plate_hover else theme.plate
		local btn_label = if in_grid then "Return Scatter" else "Arrange Grid"
		canvas.rounded_rect_filled(btn_x, btn_y, btn_w, btn_h, 4.0, btn_fill, { id = "toggle_grid" })
		canvas.rounded_rect(btn_x, btn_y, btn_w, btn_h, 4.0, theme.accent, 1.5)
		canvas.text(btn_x + btn_w * 0.5, btn_y + btn_h * 0.5, btn_label, theme.text, {
			mono = true,
			align_x = 0.5,
			align_y = 0.5,
		})

		canvas.finish()
	end,
}
