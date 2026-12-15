--!strict

local MAX_DIGITS = 512

local function class_color(c: number, alpha: number): number
	return theme.with_alpha(theme.series_color(c + 1), alpha)
end

-- Preallocated module-local caches (zero GC churn on steady frames)
local labels_loaded = false
local cached_labels: { number } = table.create(MAX_DIGITS, 0)
local last_logits_step = -1
local cached_n = 0
local cached_logits: { number } = table.create(MAX_DIGITS * 10, 0.0)
local cached_preds: { number } = table.create(MAX_DIGITS, 0)
local cached_errors: { number } = {}
local cached_cm_counts: { number } = table.create(100, 0)
local cached_row_totals: { number } = table.create(10, 0)
local cached_cm_norm: { number } = table.create(100, 0.0)
local cached_cm_tensor: TensorData = {
	shape = { 10, 10 },
	dtype = "f32",
	values = cached_cm_norm,
}
local sel_logits: { number } = table.create(10, 0.0)
local sel_probs: { number } = table.create(10, 0.1)

-- Cached stitched 28x28 digit image
local label_count = 0
local cached_img_vals: { number } = table.create(784, 0.0)
local cached_img_tensor: TensorData = {
	shape = { 28, 28 },
	dtype = "f32",
	values = cached_img_vals,
}

-- Cached selected digit trajectory
local last_traj_generation: number? = nil
local cached_traj_vals: { number } = {}
local cached_traj_xs: { number } = {}
local cached_traj_steps = 0
local traj_ver = 0
local trace_cache_key = ""
local last_latest_step = 0
local refreshing_traj = false
local traj_digit = -1
local traj_true = 0
local traj_pred = 0
local traj_step = -1

local cached_trace_xs: { number } = {}
local cached_trace_ys_true: { number } = {}
local cached_trace_ys_pred: { number } = {}

local curve_tab = 1
local CURVE_TABS: { string } = { "Accuracy", "Loss", "Digit Trace" }
local cell_cursor_idx = 0
type BatchCurve = { step: number, generation: number?, data: SeriesData }
local batch_curves: { [string]: BatchCurve } = {}
local refresh_phase = 0

local function recorded_batch_curve(slot: string, step: number): (SeriesData?, boolean)
	local cached = batch_curves[slot]
	local read_generation = sources.tensor_generation
	local generation = if read_generation ~= nil then read_generation(slot) else nil
	if generation ~= nil then
		if cached and cached.step == step and cached.generation == generation then
			return cached.data, false
		end
		local tensor = sources.tensor(slot)
		local steps = if tensor ~= nil then tensor.steps else nil
		if tensor and not tensor.truncated and steps and #steps > 0 and #steps == #tensor.values then
			local data = { x = steps, y = tensor.values }
			batch_curves[slot] = { step = step, generation = generation, data = data }
			return data, false
		end
	end
	if cached then
		-- After a gap the resolver can reuse the generation of the last complete window.
		cached.generation = nil
		return cached.data, true
	end
	return sources.series(slot), false
end

local function recompute_confusion(logits: { number }, n: number): ()
	cached_n = n
	table.clear(cached_errors)
	for k = 1, 100 do
		cached_cm_counts[k] = 0
	end
	for c = 1, 10 do
		cached_row_totals[c] = 0
	end

	for i = 0, n - 1 do
		local base = i * 10
		local z1 = logits[base + 1] or 0.0
		local mz = z1
		local pred = 0
		cached_logits[base + 1] = z1
		for c = 1, 9 do
			local v = logits[base + c + 1] or 0.0
			cached_logits[base + c + 1] = v
			if v > mz then
				mz = v
				pred = c
			end
		end
		local lbl = cached_labels[i + 1]
		cached_preds[i + 1] = pred
		if pred ~= lbl then
			table.insert(cached_errors, i)
		end
		cached_row_totals[lbl + 1] += 1
		cached_cm_counts[lbl * 10 + pred + 1] += 1
	end

	for r = 0, 9 do
		local tot = cached_row_totals[r + 1]
		local inv = if tot > 0 then 1.0 / tot else 0.0
		for c = 0, 9 do
			cached_cm_norm[r * 10 + c + 1] = cached_cm_counts[r * 10 + c + 1] * inv
		end
	end
end

return {
	draw = function(ctx: UiContext): ()
		local sel_idx = state_typed.int("selected_digit", 0, 0, 511)
		local use_logits = state_typed.str("projection_space", "") == "logits"

		local cur_info = cursor.get()

		local probe_step = sources.tensor_step("logits")
		-- Reset every result of the old run when the step numbers restart in the same session.
		if (cur_info.latest > 0 or probe_step == 0) and cur_info.latest < last_latest_step then
			labels_loaded = false
			cached_n = 0
			last_logits_step = -1
			label_count = 0
			table.clear(batch_curves)
			refreshing_traj = false
			traj_digit = -1
			last_traj_generation = nil
			cached_traj_vals = {}
			cached_traj_xs = {}
			cached_traj_steps = 0
			traj_ver += 1
			trace_cache_key = ""
		end
		if cur_info.latest > 0 or probe_step == 0 then
			last_latest_step = cur_info.latest
		end

		-- Lazy load static labels once
		if not labels_loaded then
			local labels_t = sources.tensor("labels")
			if labels_t ~= nil and #labels_t.values >= 1 then
				label_count = #labels_t.values
				local n_lbl = math.min(label_count, MAX_DIGITS)
				for i = 1, n_lbl do
					cached_labels[i] = math.clamp(math.floor((labels_t.values[i] or 0) + 0.5), 0, 9)
				end
				labels_loaded = true
			end
		end

		-- Probe snapshots have their own cadence. Held cursors use the latest kept probe at or before them.
		local shown = probe_step or ctx.step or cur_info.step
		local matches_cursor = if probe_step ~= nil then cur_info.live or shown <= cur_info.step else shown == cur_info.step
		local frame_loaded = false
		if labels_loaded and matches_cursor and (cached_n == 0 or shown ~= last_logits_step) then
			local logits_t = sources.tensor("logits")
			if logits_t ~= nil and #logits_t.values >= 10 then
				local n = math.min(math.floor(#logits_t.values / 10), MAX_DIGITS)
				recompute_confusion(logits_t.values, n)
				last_logits_step = shown
				frame_loaded = true
			end
		end

		-- The controls can already point to a new digit while the host holds the
		-- previous tensors. The label suffix, image and trace resolve together.
		local read_generation = sources.tensor_generation
		local generation = if read_generation ~= nil then read_generation("trajectory") else nil
		local read_trace = frame_loaded or refreshing_traj or sel_idx ~= traj_digit or generation ~= last_traj_generation
		if read_trace then
			refreshing_traj = true
			local labels = sources.tensor("selected_labels")
			local resolved = if labels and not labels.truncated and #labels.values > 0
				then label_count - #labels.values else -1
			if resolved == sel_idx and sel_idx < cached_n then
				local trace = sources.tensor("trajectory")
				local steps = if trace then trace.steps else nil
				local top = sources.tensor("image_top")
				local bottom = sources.tensor("image_bot")
				-- Commit the entire selection only after both image halves and the stamped trace arrive.
				if trace and not trace.truncated and steps and #steps > 0 and #trace.values == #steps * 10
					and top and bottom and not top.truncated and not bottom.truncated
					and #top.values == 392 and #bottom.values == 392 then
					for k = 1, 392 do
						cached_img_vals[k] = top.values[k]
						cached_img_vals[392 + k] = bottom.values[k]
					end
					refreshing_traj = false
					last_traj_generation = generation
					cached_traj_vals = trace.values
					traj_digit = sel_idx
					cached_traj_steps = #steps
					cached_traj_xs = steps
					traj_ver += 1
				end
			end
		end

		local requested = sel_idx
		if traj_digit >= 0 then
			sel_idx = traj_digit
		end
		local max_digit = math.max(0, cached_n - 1)
		if cached_n > 0 and sel_idx > max_digit then
			sel_idx = max_digit
		end

		local true_lbl = if cached_n > 0 then cached_labels[sel_idx + 1] else 0
		local pred_lbl = if cached_n > 0 then cached_preds[sel_idx + 1] else 0
		if not refreshing_traj and traj_digit >= 0 and traj_digit < cached_n then
			traj_true = cached_labels[traj_digit + 1]
			traj_pred = cached_preds[traj_digit + 1]
			traj_step = last_logits_step
		end
		local conf = 0.0
		local margin = 0.0
		local has_digit = cached_n > 0 and sel_idx < cached_n

		if has_digit then
			local base = sel_idx * 10
			local top1 = -math.huge
			local top2 = -math.huge
			for c = 1, 10 do
				local v = cached_logits[base + c]
				sel_logits[c] = v
				if v > top1 then
					top2 = top1
					top1 = v
				elseif v > top2 then
					top2 = v
				end
			end
			margin = top1 - top2
			local sum_e = 0.0
			for c = 1, 10 do
				local e = math.exp(sel_logits[c] - top1)
				sel_probs[c] = e
				sum_e += e
			end
			local inv = if sum_e > 0.0 then 1.0 / sum_e else 0.1
			for c = 1, 10 do
				sel_probs[c] *= inv
			end
			conf = sel_probs[pred_lbl + 1]
		else
			for c = 1, 10 do
				sel_logits[c] = 0.0
				sel_probs[c] = 0.1
			end
		end

		-- Section 1: Selected Test Digit Header & Navigation
		ui.row(function()
			ui.text_mono(string.format("Digit #%d", sel_idx))
			if ui.small_button("<") and cached_n > 0 then
				local prev_i = (requested - 1 + cached_n) % cached_n
				state.set("selected_digit", prev_i)
			end
			if ui.small_button(">") and cached_n > 0 then
				local next_i = (requested + 1) % cached_n
				state.set("selected_digit", next_i)
			end
			if ui.small_button("Next Error") and #cached_errors > 0 then
				local chosen = cached_errors[1]
				for _, ei in cached_errors do
					if ei > requested then
						chosen = ei
						break
					end
				end
				state.set("selected_digit", chosen)
			end
		end)

		-- Image + Metadata
		ui.row(function()
			if traj_digit >= 0 then
				ui.image("selected_digit_img", cached_img_tensor, {
					width = 72,
					height = 72,
					colormap = "greys",
					min = 0.0,
					max = 1.0,
					border = true,
				})
			else
				ui.dummy(72, 72)
			end

			ui.column(function()
				if has_digit then
					local status = if pred_lbl == true_lbl then "Correct" else "Misclassified"
					ui.row(function()
						local r1, _i1 = canvas.reserve("sw_true", 10, 14)
						canvas.rect_filled(r1.x + 1, r1.y + 3, 8, 8, class_color(true_lbl, 255))
						ui.text_mono(string.format("True  %d", true_lbl))
					end)
					ui.row(function()
						local r2, _i2 = canvas.reserve("sw_pred", 10, 14)
						canvas.rect_filled(r2.x + 1, r2.y + 3, 8, 8, class_color(pred_lbl, 255))
						ui.text_mono(string.format("Pred  %d  (%s)", pred_lbl, status))
					end)
					ui.text_mono(string.format("Conf  %.1f%%", conf * 100.0))
					ui.text_mono(string.format("Margin  %.2f", margin))
					if sel_idx == traj_digit then
						ui.text_muted(string.format("Trail  %d steps", cached_traj_steps))
					end
				else
					ui.text_muted("Waiting for probe batch")
				end
			end)
		end)

		-- Section 2: 10-Class Output Bars
		local bar_title = if use_logits then string.format("Digit #%d Logits###bars", sel_idx) else string.format("Digit #%d Probabilities###bars", sel_idx)
		local bar_opts: PlotOpts = if use_logits
			then { height = 84, x_label = "Class", y_label = "Logit", x_min = -0.6, x_max = 9.6, legend = false }
			else { height = 84, x_label = "Class", y_label = "Prob", x_min = -0.6, x_max = 9.6, y_min = 0.0, y_max = 1.05, legend = false }

		if not use_logits then
			local bw, _ = ui.avail_size()
			canvas.begin("class_probabilities", bw, 84)
			class_bars.draw(0, 0, bw, 84, sel_probs, { index_base = 0, true_class = true_lbl, pred_class = pred_lbl, orientation = "vertical" })
			canvas.finish()
		elseif plot.begin(bar_title, bar_opts) then
			if use_logits then
				plot.hline("zero", { 0.0 }, { color = theme.rule, line_weight = 1.0 })
			end
			for c = 0, 9 do
				local val = if use_logits then sel_logits[c + 1] else sel_probs[c + 1]
				local alpha = if c == true_lbl or c == pred_lbl then 245 else 175
				plot.bars(string.format("c%d", c), { c }, { val }, {
					color = class_color(c, alpha),
					bar_size = 0.72,
				})
			end
			plot.finish()
		end

		ui.separator()

		-- Section 3: Confusion Matrix at Active Cursor Step
		local cm_title = string.format("Confusion  step %d  [T:%d P:%d]###confusion", last_logits_step, true_lbl, pred_lbl)
		local _, charts_h = ui.avail_size()
		-- Share the space below the class scores with the curve and its tabs.
		local cm_h = math.min(math.clamp(ctx.height * 0.26, 132, 195), (charts_h - theme.row_height - theme.space_3) / 2)
		if plot.begin(cm_title, {
			height = cm_h,
			x_label = "Predicted (0..9)",
			y_label = "True (0 top..9)",
			x_min = 0.0,
			x_max = 10.0,
			y_min = 0.0,
			y_max = 10.0,
			legend = false,
		}) then
			plot.heatmap("cm", cached_cm_tensor, {
				colormap = "viridis",
				scale_min = 0.0,
				scale_max = 1.0,
				x_min = 0.0,
				x_max = 10.0,
				y_min = 0.0,
				y_max = 10.0,
			})

            local _, top_y = plot.plot_to_pixels(0, 10)
            local _, next_y = plot.plot_to_pixels(0, 9)
            local _, label_h = canvas.text_size("0", { size = theme.small_size })
            if math.abs(next_y - top_y) >= label_h then
                for d = 0, 9 do
                    local dx, dy = plot.plot_to_pixels(d + 0.5, 9.5 - d)
                    local color = if cached_cm_norm[d * 10 + d + 1] > 0.45 then theme.ground else theme.text
                    canvas.text(dx, dy, tostring(d), color, { size = theme.small_size, align_x = 0.5, align_y = 0.5 })
                end
            end

			if has_digit then
				local rx1, ry1 = plot.plot_to_pixels(pred_lbl, 10 - true_lbl)
				local rx2, ry2 = plot.plot_to_pixels(pred_lbl + 1, 9 - true_lbl)
				canvas.rect(rx1, ry1, rx2 - rx1, ry2 - ry1, theme.accent, 2.0)
			end

			local clicked, cx, cy = plot.clicked(0)
			if clicked and cached_n > 0 then
				local p_col = math.floor(cx)
				local t_row = 9 - math.floor(cy)
				if p_col >= 0 and p_col <= 9 and t_row >= 0 and t_row <= 9 then
					local matches: { number } = {}
					for i = 0, cached_n - 1 do
						if cached_labels[i + 1] == t_row and cached_preds[i + 1] == p_col then
							table.insert(matches, i)
						end
					end
					if #matches > 0 then
						cell_cursor_idx = (cell_cursor_idx % #matches) + 1
						state.set("selected_digit", matches[cell_cursor_idx])
					end
				end
			end

			if plot.hovered() then
				local mx, my = plot.mouse_pos()
				local p_col = math.floor(mx)
				local t_row = 9 - math.floor(my)
				if p_col >= 0 and p_col <= 9 and t_row >= 0 and t_row <= 9 then
					local cnt = cached_cm_counts[t_row * 10 + p_col + 1]
					local tot = cached_row_totals[t_row + 1]
					local pct = if tot > 0 then (cnt / tot) * 100.0 else 0.0
					ui.tooltip(string.format("True %d  Pred %d  %d/%d (%.1f%%)", t_row, p_col, cnt, tot, pct))
				end
			end

			plot.finish()
		end

		ui.separator()

		-- Section 4: Training Curves & Selected Digit Evolution
		local next_tab, tab_changed = ui.tabs("train_tabs", CURVE_TABS, curve_tab)
		if tab_changed then
			curve_tab = next_tab
		end

		local batch: SeriesData? = nil
		local refreshing = refreshing_traj and cached_traj_steps > 0
		if curve_tab ~= 3 then
			batch, refreshing = recorded_batch_curve(if curve_tab == 1 then "accuracy" else "loss", cur_info.step)
		end
		local first = if curve_tab == 3 then cached_traj_xs[1] else if batch then batch.x[1] else nil
		if first and first > 0 then
			ui.text_muted(string.format("History before step %d is unavailable.", first))
		end
		if refreshing or (traj_digit >= 0 and requested ~= traj_digit) then
			-- The resolver has no completion count. Move a short bar across the panel.
			local width = ui.avail_size()
			local bar = canvas.reserve("chart_refresh", math.max(width, 1), theme.rule_width * 2)
			refresh_phase = (refresh_phase + ctx.dt) % 1
			local offset = (bar.w * 0.75) * (1 - math.abs(2 * refresh_phase - 1))
			canvas.rect_filled(bar.x + offset, bar.y, bar.w * 0.25, bar.h, theme.status_wait)
		end
		local _aw, rem_h = ui.avail_size()
		local plot_h = math.max(64, rem_h - 6)

		if curve_tab == 1 then
			local acc_s = batch
			if acc_s ~= nil and #acc_s.x > 0 then
				if plot.begin("Batch Accuracy###acc_plot", {
					height = plot_h,
					x_label = "Step",
					y_label = "Accuracy",
					y_min = 0.0,
					y_max = 1.02,
					legend = false,
				}) then
					if #acc_s.x == 1 then
						plot.scatter("accuracy", acc_s.x, acc_s.y, { color = theme.line })
					else
						plot.line("accuracy", acc_s.x, acc_s.y, { color = theme.line, line_weight = 1.6 })
					end
					if cur_info.has_history then
						plot.vline("cursor", { last_logits_step }, { color = theme.accent, line_weight = 1.8 })
					end
					local clicked, cx, _cy = plot.clicked(0)
					if clicked and cur_info.has_history then
						cursor.set(math.max(0, math.floor(cx + 0.5)))
					end
					plot.finish()
				end
			else
				ui.text_muted("Waiting for accuracy series")
			end
		elseif curve_tab == 2 then
			local loss_s = batch
			if loss_s ~= nil and #loss_s.x > 0 then
				if plot.begin("Training Loss###loss_plot", {
					height = plot_h,
					x_label = "Step",
					y_label = "NLL Loss",
					legend = false,
				}) then
					if #loss_s.x == 1 then
						plot.scatter("loss", loss_s.x, loss_s.y, { color = theme.line })
					else
						plot.line("loss", loss_s.x, loss_s.y, { color = theme.line, line_weight = 1.6 })
					end
					if cur_info.has_history then
						plot.vline("cursor", { last_logits_step }, { color = theme.accent, line_weight = 1.8 })
					end
					local clicked, cx, _cy = plot.clicked(0)
					if clicked and cur_info.has_history then
						cursor.set(math.max(0, math.floor(cx + 0.5)))
					end
					plot.finish()
				end
			else
				ui.text_muted("Waiting for loss series")
			end
		else
			if cached_traj_steps >= 1 then
				local trace_key = string.format("%d:%d:%d", traj_ver, traj_true, traj_pred)
				if trace_key ~= trace_cache_key then
					trace_cache_key = trace_key
					local w_steps = cached_traj_steps
					local xs: { number } = table.create(w_steps, 0.0)
					local ys_true: { number } = table.create(w_steps, 0.0)
					local ys_pred: { number } = table.create(w_steps, 0.0)
					local vals = cached_traj_vals
					for s = 0, w_steps - 1 do
						local base = s * 10
						local mz = -math.huge
						for c = 1, 10 do
							local v = vals[base + c] or 0.0
							if v > mz then
								mz = v
							end
						end
						local sum_e = 0.0
						for c = 1, 10 do
							sum_e += math.exp((vals[base + c] or 0.0) - mz)
						end
						local inv = if sum_e > 0.0 then 1.0 / sum_e else 0.1
						xs[s + 1] = cached_traj_xs[s + 1]
						ys_true[s + 1] = math.exp((vals[base + traj_true + 1] or 0.0) - mz) * inv
						ys_pred[s + 1] = math.exp((vals[base + traj_pred + 1] or 0.0) - mz) * inv
					end
					cached_trace_xs = xs
					cached_trace_ys_true = ys_true
					cached_trace_ys_pred = ys_pred
				end

				local title = string.format("Digit #%d Probability", traj_digit)
				if #cached_traj_xs > 0 and cached_traj_xs[1] > 0 then
					title ..= string.format(" (Retained From Step %d)", cached_traj_xs[1])
				end
				if plot.begin(title .. "###trace_plot", {
					height = plot_h,
					x_label = "Step",
					y_label = "Prob",
					y_min = 0.0,
					y_max = 1.05,
					legend = true,
				}) then
					local true_label = string.format("True %d", traj_true)
					if #cached_trace_xs == 1 then
						plot.scatter(true_label, cached_trace_xs, cached_trace_ys_true, {
							color = class_color(traj_true, 240),
						})
					else
						plot.line(true_label, cached_trace_xs, cached_trace_ys_true, {
							color = class_color(traj_true, 240),
							line_weight = 2.0,
						})
					end
					if traj_pred ~= traj_true then
						local pred_label = string.format("Pred %d", traj_pred)
						if #cached_trace_xs == 1 then
							plot.scatter(pred_label, cached_trace_xs, cached_trace_ys_pred, {
								color = class_color(traj_pred, 220),
							})
						else
							plot.line(pred_label, cached_trace_xs, cached_trace_ys_pred, {
								color = class_color(traj_pred, 220),
								line_weight = 1.6,
							})
						end
					end
					if cur_info.has_history then
						plot.vline("cursor", { traj_step }, { color = theme.accent, line_weight = 1.8 })
					end
					local clicked, cx, _cy = plot.clicked(0)
					if clicked and cur_info.has_history then
						cursor.set(math.max(0, math.floor(cx + 0.5)))
					end
					plot.finish()
				end
			else
				ui.text_muted("Waiting for training history")
			end
		end
	end,
}
