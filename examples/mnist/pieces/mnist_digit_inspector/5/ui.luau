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
local last_img_sel = -1
local cached_img_vals: { number } = table.create(784, 0.0)
local cached_img_tensor: TensorData = {
	shape = { 28, 28 },
	dtype = "f32",
	values = cached_img_vals,
}
local has_stitched_img = false

-- Cached selected digit trajectory
local last_traj_sel = -1
local last_traj_generation: number? = nil
local cached_traj_vals: { number } = {}
local cached_traj_xs: { number } = {}
local cached_traj_steps = 0
local traj_ver = 0
local trace_cache_key = ""
local last_latest_step = 0
-- The image and the trail of a new digit are taken only when their tensors differ from those of the old digit.
local img_signature = ""
local old_img_signature = ""
local traj_signature = ""
local old_traj_signature = ""
local awaiting_img = false
local awaiting_traj = false
-- The digit that the kept image and the kept trail belong to. A selection that returns to that digit shows them again
-- at once, because no tensor that differs from them will arrive.
local img_digit = -1
local traj_digit = -1
local kept_traj_vals: { number } = {}
local kept_traj_xs: { number } = {}

local function tensor_signature(values: { number }): string
	local sum = 0.0
	for k = 1, #values do
		sum += values[k] * ((k % 7) + 1)
	end
	return string.format("%d:%.9g", #values, sum)
end
local cached_trace_xs: { number } = {}
local cached_trace_ys_true: { number } = {}
local cached_trace_ys_pred: { number } = {}

local curve_tab = 1
local CURVE_TABS: { string } = { "Accuracy", "Loss", "Digit Trace" }
local cell_cursor_idx = 0
local batch_slot = ""
local batch_step = -1
local batch_generation: number? = nil
local batch_curve: SeriesData? = nil

local function recorded_batch_curve(slot: string, step: number): SeriesData?
	local read_generation = sources.tensor_generation
	local generation = if read_generation ~= nil then read_generation(slot) else nil
	if generation == nil then
		batch_curve = nil
		batch_generation = nil
		return sources.series(slot)
	end
	if batch_slot ~= slot or batch_step ~= step or batch_generation ~= generation then
		batch_slot = slot
		batch_step = step
		batch_generation = generation
		local tensor = sources.tensor(slot)
		local steps = if tensor ~= nil then tensor.steps else nil
		if tensor ~= nil and steps ~= nil and #steps == #tensor.values then
			batch_curve = { x = steps, y = tensor.values }
		else
			batch_curve = nil
		end
	end
	return batch_curve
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
			last_img_sel = -1
			has_stitched_img = false
			awaiting_img = false
			awaiting_traj = false
			img_digit = -1
			traj_digit = -1
			kept_traj_vals = {}
			kept_traj_xs = {}
			last_traj_sel = -1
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
				local n_lbl = math.min(#labels_t.values, MAX_DIGITS)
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

		-- Another digit replaces the input: the image and trace of the old digit go in this frame.
		local returned_to_kept = false
		if sel_idx ~= last_img_sel then
			last_img_sel = sel_idx
			-- The kept image stays in cached_img_vals, and shows again only for the digit that it belongs to.
			has_stitched_img = sel_idx == img_digit
			old_img_signature = img_signature
			awaiting_img = not has_stitched_img
			if sel_idx == traj_digit then
				cached_traj_vals = kept_traj_vals
				cached_traj_xs = kept_traj_xs
				cached_traj_steps = math.floor(#kept_traj_vals / 10)
				awaiting_traj = false
				returned_to_kept = true
			else
				old_traj_signature = traj_signature
				awaiting_traj = true
				cached_traj_vals = {}
				cached_traj_xs = {}
				cached_traj_steps = 0
			end
			traj_ver += 1
			-- A return to the digit of the kept trail does not read the served tensor in this frame: it may be the
			-- tensor of the digit that was selected in between.
			last_traj_sel = if returned_to_kept then sel_idx else -1
		end
		if not has_stitched_img then
			local img_top_t = sources.tensor("image_top")
			local img_bot_t = sources.tensor("image_bot")
			if img_top_t ~= nil and img_bot_t ~= nil and #img_top_t.values >= 392 and #img_bot_t.values >= 392 then
				local top_v = img_top_t.values
				local bot_v = img_bot_t.values
				local signature = tensor_signature(top_v) .. tensor_signature(bot_v)
				-- The tensors of the old digit may still be served for a frame or two after the selection changed.
				if not awaiting_img or signature ~= old_img_signature then
					awaiting_img = false
					img_signature = signature
					for k = 1, 392 do
						cached_img_vals[k] = top_v[k] or 0.0
						cached_img_vals[392 + k] = bot_v[k] or 0.0
					end
					has_stitched_img = true
					img_digit = sel_idx
				end
			end
		end

		-- The trajectory of the selected digit follows each new frame and each new selection.
		local sel_changed = sel_idx ~= last_traj_sel
		-- A refill can add earlier rows while the latest probe step stays the same.
		local read_generation = sources.tensor_generation
		local generation = if read_generation ~= nil then read_generation("trajectory") else nil
		local history_changed = generation ~= last_traj_generation
		if not returned_to_kept and (frame_loaded or sel_changed or awaiting_traj or history_changed) then
			last_traj_sel = sel_idx
			last_traj_generation = generation
			local traj_t = sources.tensor("trajectory")
			local traj_steps = if traj_t ~= nil then traj_t.steps else nil
			if traj_t ~= nil and traj_steps ~= nil and #traj_steps > 0 and #traj_t.values == #traj_steps * 10 then
				local signature = tensor_signature(traj_t.values)
				if not awaiting_traj or signature ~= old_traj_signature then
					awaiting_traj = false
					traj_signature = signature
					cached_traj_vals = traj_t.values
					kept_traj_vals = traj_t.values
					traj_digit = sel_idx
					cached_traj_steps = #traj_steps
					cached_traj_xs = traj_steps
					kept_traj_xs = traj_steps
					traj_ver += 1
				end
			elseif sel_changed or history_changed then
				cached_traj_vals = {}
				cached_traj_xs = {}
				cached_traj_steps = 0
				traj_ver += 1
			end
		end

		local max_digit = math.max(0, cached_n - 1)
		if cached_n > 0 and sel_idx > max_digit then
			sel_idx = max_digit
		end

		local true_lbl = if cached_n > 0 then cached_labels[sel_idx + 1] else 0
		local pred_lbl = if cached_n > 0 then cached_preds[sel_idx + 1] else 0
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
				local prev_i = (sel_idx - 1 + cached_n) % cached_n
				state.set("selected_digit", prev_i)
			end
			if ui.small_button(">") and cached_n > 0 then
				local next_i = (sel_idx + 1) % cached_n
				state.set("selected_digit", next_i)
			end
			if ui.small_button("Next Error") and #cached_errors > 0 then
				local chosen = cached_errors[1]
				for _, ei in cached_errors do
					if ei > sel_idx then
						chosen = ei
						break
					end
				end
				state.set("selected_digit", chosen)
			end
		end)

		-- Image + Metadata
		ui.row(function()
			if has_stitched_img then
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
					ui.text_muted(string.format("Trail  %d steps", cached_traj_steps))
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

		local _aw, rem_h = ui.avail_size()
		local plot_h = math.max(64, rem_h - 6)

		if curve_tab == 1 then
			local acc_s = recorded_batch_curve("accuracy", cur_info.step)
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
			local loss_s = recorded_batch_curve("loss", cur_info.step)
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
				local first_x = if #cached_traj_xs >= 1 then cached_traj_xs[1] else -1
				local last_x = if #cached_traj_xs >= 1 then cached_traj_xs[#cached_traj_xs] else -1
				local trace_key = string.format(
					"%d:%d:%d:%d:%d:%d:%d:%.17g:%.17g",
					sel_idx,
					cur_info.latest,
					last_logits_step,
					#cached_traj_vals,
					traj_ver,
					true_lbl,
					pred_lbl,
					first_x,
					last_x
				)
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
						ys_true[s + 1] = math.exp((vals[base + true_lbl + 1] or 0.0) - mz) * inv
						ys_pred[s + 1] = math.exp((vals[base + pred_lbl + 1] or 0.0) - mz) * inv
					end
					cached_trace_xs = xs
					cached_trace_ys_true = ys_true
					cached_trace_ys_pred = ys_pred
				end

				local title = string.format("Digit #%d Probability", sel_idx)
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
					local true_label = string.format("True %d", true_lbl)
					if #cached_trace_xs == 1 then
						plot.scatter(true_label, cached_trace_xs, cached_trace_ys_true, {
							color = class_color(true_lbl, 240),
						})
					else
						plot.line(true_label, cached_trace_xs, cached_trace_ys_true, {
							color = class_color(true_lbl, 240),
							line_weight = 2.0,
						})
					end
					if pred_lbl ~= true_lbl then
						local pred_label = string.format("Pred %d", pred_lbl)
						if #cached_trace_xs == 1 then
							plot.scatter(pred_label, cached_trace_xs, cached_trace_ys_pred, {
								color = class_color(pred_lbl, 220),
							})
						else
							plot.line(pred_label, cached_trace_xs, cached_trace_ys_pred, {
								color = class_color(pred_lbl, 220),
								line_weight = 1.6,
							})
						end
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
				ui.text_muted("Waiting for training history")
			end
		end
	end,
}
