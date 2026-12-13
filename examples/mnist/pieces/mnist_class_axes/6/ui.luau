--!strict

-- Consistent 10-digit class palette (distinct on Sternbild dark ground and separate from bronze accent)
local DIGIT_LABELS: { string } = { "0", "1", "2", "3", "4", "5", "6", "7", "8", "9" }
local SPACE_ITEMS: { string } = { "Probabilities", "Logits" }
local FILTER_ITEMS: { string } = { "All", "Errors" }
local CLASS_SEG_ITEMS: { string } = { "All", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9" }

-- Display scale of the Logits space, carried over from the first version of this piece. The centered logits are
-- divided by it, so that the Logits picture has a size near the Probabilities picture. It bounds nothing. Measured on
-- the stock demo (seed 1, 400 steps, probe every 2 steps) over the 512 probe digits: the longest centered logit vector
-- is 20.20 at step 390 (19.15 at step 400), and the largest single component is 15.46. After the division the longest
-- vector is 1.44. With the start basis the longest projected distance is 0.79 at step 206.
local LOGIT_SCALE = 14.0
local LOGIT_DETAIL_RADIUS = 0.79
local LOGIT_FULL_RADIUS = 20.20 / LOGIT_SCALE
local MAX_DIGITS = 512

type StepSummary = {
	step: number,
	acc: number,
	center_pct: number,
	commit_pct: number,
	class_acc: { number },
	d49: number,
	d58: number,
	d35: number,
	min_d: number,
	min_a: number,
	min_b: number,
}

type OutlierChip = {
	idx: number,
	true_lbl: number,
	other_lbl: number,
	is_boundary: boolean,
	label: string,
}

local R_EQ = math.sqrt(0.2)
local POINT_SIZE = 7.5

local function class_color(c: number, alpha: number): number
	return theme.with_alpha(theme.series_color(c + 1), alpha)
end

local function append_segment(xs: { number }, ys: { number }, colors: { number },
	x0: number, y0: number, x1: number, y1: number, color: number)
	local i = #xs + 1
	xs[i], xs[i + 1] = x0, x1
	ys[i], ys[i + 1] = y0, y1
	colors[i], colors[i + 1] = color, color
end

-- Build initial 10x10 real orthogonal DFT basis (rows and columns orthonormal)
local function make_initial_basis(): { { number } }
	local q: { { number } } = {}
	local s2 = R_EQ
	local s1 = math.sqrt(0.1)
	for r = 1, 10 do
		local c = r - 1
		local theta = math.pi * 0.5 - (2.0 * math.pi * c) / 10.0
		local row: { number } = table.create(10, 0.0)
		row[1] = s2 * math.cos(theta)
		row[2] = s2 * math.sin(theta)
		row[3] = s2 * math.cos(2.0 * theta)
		row[4] = s2 * math.sin(2.0 * theta)
		row[5] = s2 * math.cos(3.0 * theta)
		row[6] = s2 * math.sin(3.0 * theta)
		row[7] = s2 * math.cos(4.0 * theta)
		row[8] = s2 * math.sin(4.0 * theta)
		row[9] = if (c % 2 == 0) then s1 else -s1
		row[10] = s1
		q[r] = row
	end
	return q
end

-- Rotate the 10x10 orthonormal basis by moving dragged_row's 2-D projection to (tx, ty),
-- placing dragged_row first, orthonormalizing all 10 rows via Modified Gram-Schmidt,
-- and restoring row order (https://distill.pub/2020/grand-tour/).
local gs_order: { number } = table.create(10, 0)
local gs_tmp: { number } = table.create(10, 0.0)

local function rotate_basis_for_drag(q: { { number } }, dragged_row: number, tx: number, ty: number): boolean
	if tx ~= tx or ty ~= ty or math.abs(tx) == math.huge or math.abs(ty) == math.huge then
		return false
	end
	local r2 = tx * tx + ty * ty
	if r2 ~= r2 or r2 == math.huge then
		return false
	end
	local max_r = 0.992
	if r2 > max_r * max_r then
		local inv = max_r / math.sqrt(r2)
		tx = tx * inv
		ty = ty * inv
		r2 = max_r * max_r
	end

	local row_k = q[dragged_row]
	row_k[1] = tx
	row_k[2] = ty
	local rem_target = math.sqrt(math.max(0.0, 1.0 - r2))
	local tail_sq = 0.0
	for j = 3, 10 do
		tail_sq += row_k[j] * row_k[j]
	end
	if tail_sq > 1e-10 then
		local scale = rem_target / math.sqrt(tail_sq)
		for j = 3, 10 do
			row_k[j] *= scale
		end
	else
		for j = 3, 10 do
			row_k[j] = 0.0
		end
		row_k[3] = rem_target
	end

	gs_order[1] = dragged_row
	local pos = 2
	for r = 1, 10 do
		if r ~= dragged_row then
			gs_order[pos] = r
			pos += 1
		end
	end

	for i = 1, 10 do
		local ri = q[gs_order[i]]
		for prev = 1, i - 1 do
			local rp = q[gs_order[prev]]
			local dot = 0.0
			for j = 1, 10 do
				dot += ri[j] * rp[j]
			end
			for j = 1, 10 do
				ri[j] -= dot * rp[j]
			end
		end

		local norm_sq = 0.0
		for j = 1, 10 do
			norm_sq += ri[j] * ri[j]
		end

		if norm_sq < 1e-8 then
			local best_e = 1
			local best_rem = -1.0
			for cand = 1, 10 do
				for j = 1, 10 do
					gs_tmp[j] = if j == cand then 1.0 else 0.0
				end
				for prev = 1, i - 1 do
					local rp = q[gs_order[prev]]
					local d = rp[cand]
					for j = 1, 10 do
						gs_tmp[j] -= d * rp[j]
					end
				end
				local rem_sq = 0.0
				for j = 1, 10 do
					rem_sq += gs_tmp[j] * gs_tmp[j]
				end
				if rem_sq > best_rem then
					best_rem = rem_sq
					best_e = cand
				end
			end
			for j = 1, 10 do
				ri[j] = if j == best_e then 1.0 else 0.0
			end
			for prev = 1, i - 1 do
				local rp = q[gs_order[prev]]
				local dot = 0.0
				for j = 1, 10 do
					dot += ri[j] * rp[j]
				end
				for j = 1, 10 do
					ri[j] -= dot * rp[j]
				end
			end
			norm_sq = 0.0
			for j = 1, 10 do
				norm_sq += ri[j] * ri[j]
			end
		end

		local inv_norm = 1.0 / math.sqrt(math.max(norm_sq, 1e-12))
		for j = 1, 10 do
			ri[j] *= inv_norm
		end
	end
	return true
end

-- Grand Tour motion of Li, Zhao and Scheidegger, Distill 2020 (distillpub/post--grand-tour).
local STEP_SIZE = 0.02 -- GrandTour.js:5
local HOVER_RATE = 0.2 -- TeaserOverlay.js:445-450, the step size on a hovered handle
local TRANSITION_SECONDS = 0.5 -- TeaserRenderer.js:6, framesPerTransition = 30, at 60 Hz
local TOUR_LABEL = "Grand Tour Rotation"

-- GrandTour.js:11-13, one angle factor for each of the 10 x 10 entries: (random + 0.5) * pi. The reference draws
-- them at random. This piece draws them from a fixed linear congruential sequence, so that a capture, a test and a
-- replay show the same motion. The seed is a decision of this piece, not a value of the reference.
local thetas: { number } = table.create(100, 0.0)
do
	local seed = 20201
	for k = 1, 100 do
		seed = (seed * 1103515245 + 12345) % 2147483648
		thetas[k] = (seed / 2147483648 + 0.5) * math.pi
	end
end

-- GrandTour.js:84-99, multiplyRotationMatrix: rotate columns i and j of the matrix.
local function rotate_columns(m: { { number } }, i: number, j: number, theta: number): ()
	local sn = math.sin(theta)
	local cs = math.cos(theta)
	for r = 1, 10 do
		local row = m[r]
		local ci = row[i]
		local cj = row[j]
		row[i] = ci * cs + cj * -sn
		row[j] = ci * sn + cj * cs
	end
end

-- GrandTour.js:34-67, getMatrix: one rotation for each ordered pair i ~= j, in row order.
local function tour_step(m: { { number } }, dt: number, step_size: number): ()
	local k = 0
	for i = 1, 10 do
		for j = 1, 10 do
			if i ~= j then
				k += 1
				rotate_columns(m, i, j, thetas[k] * dt * step_size)
			end
		end
	end
end

-- Module-local interactive state
local basis: { { number } } = make_initial_basis()
local basis_ver = 1
local basis_before_drag = make_initial_basis()

local filter_mode = 1
local class_filter = 1
local show_trail = false
local show_centroids = true
local full_view = false
local dragged_axis: number? = nil
local amplify_on_release = false

-- Keep the starting detail scale unless a transformed handle needs more space.
-- The capture basis fixes the scale until release. Probe values never set the camera.
local function projection_scale(w: number, h: number, pad: number, use_logits: boolean): number
	local radius = if use_logits then (if full_view then LOGIT_FULL_RADIUS else LOGIT_DETAIL_RADIUS)
		else (if full_view then 1.0 else R_EQ)
	local rx, ry = radius, radius
	local axes = if dragged_axis ~= nil then basis_before_drag else basis
	for c = 1, 10 do
		rx = math.max(rx, math.abs(axes[c][1]))
		ry = math.max(ry, math.abs(axes[c][2]))
	end
	return math.min((w * 0.5 - pad) / rx, (h * 0.5 - pad) / ry)
end

-- Preallocated module-local caches (zero GC churn on steady frames)
local labels_loaded = false
local cached_labels: { number } = table.create(MAX_DIGITS, 0)
local last_logits_step = -1
local cached_probe_label = ""
local cached_n = 0
local cached_probs: { number } = table.create(MAX_DIGITS * 10, 0.0)
local cached_clogits: { number } = table.create(MAX_DIGITS * 10, 0.0)
local from_probs: { number } = table.create(MAX_DIGITS * 10, 0.0)
local from_clogits: { number } = table.create(MAX_DIGITS * 10, 0.0)
local to_probs: { number } = table.create(MAX_DIGITS * 10, 0.0)
local to_clogits: { number } = table.create(MAX_DIGITS * 10, 0.0)
local transition = 1.0
local transition_seconds = TRANSITION_SECONDS
local probe_elapsed = 0.0
local was_live = false
local was_playing = false
local motion_armed = false
local have_frame = false
local last_latest_step = 0
-- The trail of a new digit is taken only when its tensor differs from the one of the old digit.
local old_traj_signature = ""
local traj_signature = ""
local awaiting_traj = false
-- The digit that the kept trail belongs to. A selection that returns to that digit shows the trail again at once,
-- because no tensor that differs from it will arrive.
local traj_digit = -1
local traj_visible = false
local cent_x: { number } = table.create(10, 0.0)
local cent_y: { number } = table.create(10, 0.0)
local cent_n: { number } = table.create(10, 0)

local function tensor_signature(values: { number }): string
	local sum = 0.0
	for k = 1, #values do
		sum += values[k] * ((k % 7) + 1)
	end
	return string.format("%d:%.9g", #values, sum)
end
local cached_preds: { number } = table.create(MAX_DIGITS, 0)
local cached_confs: { number } = table.create(MAX_DIGITS, 0.0)
local cached_second_cls: { number } = table.create(MAX_DIGITS, 0)
local cached_second_prob: { number } = table.create(MAX_DIGITS, 0.0)
local cached_margins: { number } = table.create(MAX_DIGITS, 0.0)
local cached_errors: { boolean } = table.create(MAX_DIGITS, false)
local cached_error_count = 0
local cached_acc = 0.0
local cached_centroid_probs: { { number } } = {}
local cached_centroid_logits: { { number } } = {}
local cached_class_counts: { number } = table.create(10, 0)
local cached_class_correct: { number } = table.create(10, 0)
for c = 1, 10 do
	cached_centroid_probs[c] = table.create(10, 0.0)
	cached_centroid_logits[c] = table.create(10, 0.0)
end
local data_ver = 0

-- Lightweight per-step empirical separation history (keyed by cur_info.step)
local step_summaries: { [number]: StepSummary } = {}
local observed_steps: { number } = {}
local cached_caption_line1 = "Waiting for MNIST probe batch..."
local cached_outlier_chips: { OutlierChip } = {}

-- Cached selected digit trajectory
local last_traj_sel = -1
local cached_traj_probs: { number } = {}
local cached_traj_clogits: { number } = {}
local cached_traj_steps = 0
local traj_proj_key = ""
local traj_xs: { number } = {}
local traj_ys: { number } = {}
local traj_colors: { number } = {}
local traj_ver = 0

-- Preallocated projected GPU point arrays
local proj_key = ""
local proj_xs: { number } = table.create(MAX_DIGITS, 0.0)
local proj_ys: { number } = table.create(MAX_DIGITS, 0.0)
local proj_colors: { number } = table.create(MAX_DIGITS, 0)
local proj_err_indices: { number } = {}
local handle_px: { number } = table.create(10, 0.0)
local handle_py: { number } = table.create(10, 0.0)

local function centroid_dist(a: number, b: number): number
	local ca = cached_centroid_probs[a]
	local cb = cached_centroid_probs[b]
	local sq = 0.0
	for j = 1, 10 do
		local d = ca[j] - cb[j]
		sq += d * d
	end
	return math.sqrt(sq)
end

local function record_step_summary(step: number, summary: StepSummary): ()
	if step <= 0 then
		return
	end
	local existed = step_summaries[step] ~= nil
	step_summaries[step] = summary
	if not existed then
		local n = #observed_steps
		local ins = n + 1
		while ins > 1 and observed_steps[ins - 1] > step do
			observed_steps[ins] = observed_steps[ins - 1]
			ins -= 1
		end
		observed_steps[ins] = step
	end
end

local function sustained_step_up_to(cur_step: number, pred: (StepSummary) -> boolean): number?
	local end_idx = 0
	for k = 1, #observed_steps do
		if observed_steps[k] <= cur_step then
			end_idx = k
		else
			break
		end
	end
	if end_idx < 4 or observed_steps[1] > 20 then
		return nil
	end
	local latest = step_summaries[observed_steps[end_idx]]
	if latest == nil or not pred(latest) then
		return nil
	end
	local first_ok = latest.step
	for k = end_idx - 1, 1, -1 do
		local s = step_summaries[observed_steps[k]]
		if s ~= nil and pred(s) then
			first_ok = s.step
		else
			break
		end
	end
	return first_ok
end

local function format_pair_status(name: string, dist: number, sep_step: number?): string
	if dist >= 0.80 then
		if sep_step ~= nil then
			return string.format("%s@s%d", name, sep_step)
		end
		return string.format("%s(%.2f)", name, dist)
	end
	return string.format("%s:%.2f", name, dist)
end

local function rebuild_caption(cur_step: number, summary: StepSummary, n: number): ()
	local s_d49 = sustained_step_up_to(cur_step, function(s: StepSummary): boolean
		return s.d49 >= 0.80
	end)
	local s_d58 = sustained_step_up_to(cur_step, function(s: StepSummary): boolean
		return s.d58 >= 0.80
	end)
	local s_d35 = sustained_step_up_to(cur_step, function(s: StepSummary): boolean
		return s.d35 >= 0.80
	end)

	local s_c1 = sustained_step_up_to(cur_step, function(s: StepSummary): boolean
		return s.class_acc[2] >= 0.80
	end)
	local s_c0 = sustained_step_up_to(cur_step, function(s: StepSummary): boolean
		return s.class_acc[1] >= 0.80
	end)
	local s_c7 = sustained_step_up_to(cur_step, function(s: StepSummary): boolean
		return s.class_acc[8] >= 0.80
	end)

	local phase_str: string
	if summary.center_pct >= 50.0 then
		phase_str = string.format("Uncommitted (%.0f%% p<0.5)", summary.center_pct)
	elseif summary.d49 < 0.80 or summary.d58 < 0.80 or summary.d35 < 0.80 then
		phase_str = string.format("Separating (%.0f%% ctr, %.0f%% >0.85)", summary.center_pct, summary.commit_pct)
	else
		phase_str = string.format("Separated (%.0f%% >0.85)", summary.commit_pct)
	end

	local breakout_parts: { string } = {}
	if s_c1 ~= nil then
		table.insert(breakout_parts, string.format("1@s%d", s_c1))
	end
	if s_c0 ~= nil then
		table.insert(breakout_parts, string.format("0@s%d", s_c0))
	end
	if s_c7 ~= nil then
		table.insert(breakout_parts, string.format("7@s%d", s_c7))
	end

	local sep_pairs: { string } = {}
	local mix_pairs: { string } = {}
	if summary.d49 >= 0.80 then
		table.insert(sep_pairs, format_pair_status("4-9", summary.d49, s_d49))
	else
		table.insert(mix_pairs, format_pair_status("4-9", summary.d49, nil))
	end
	if summary.d58 >= 0.80 then
		table.insert(sep_pairs, format_pair_status("5-8", summary.d58, s_d58))
	else
		table.insert(mix_pairs, format_pair_status("5-8", summary.d58, nil))
	end
	if summary.d35 >= 0.80 then
		table.insert(sep_pairs, format_pair_status("3-5", summary.d35, s_d35))
	else
		table.insert(mix_pairs, format_pair_status("3-5", summary.d35, nil))
	end

	local segs: { string } = { phase_str }
	if #breakout_parts > 0 then
		table.insert(segs, "Early: " .. table.concat(breakout_parts, " "))
	end
	if #sep_pairs > 0 then
		table.insert(segs, "Sep(d>=.8): " .. table.concat(sep_pairs, " "))
	end
	if #mix_pairs > 0 then
		table.insert(segs, "Mix: " .. table.concat(mix_pairs, " "))
	end
	table.insert(segs, string.format("Min %d-%d:%.2f", summary.min_a, summary.min_b, summary.min_d))
	cached_caption_line1 = table.concat(segs, " | ")

	-- Build top confident misclassifications (up to 3) + tightest true-vs-rival boundary splits (up to 2)
	table.clear(cached_outlier_chips)
	local picked_set: { [number]: boolean } = {}

	for _slot = 1, 3 do
		local best_i = -1
		local best_conf = -1.0
		for i = 0, n - 1 do
			if cached_errors[i + 1] and not picked_set[i] then
				local c = cached_confs[i + 1]
				if c > best_conf then
					best_conf = c
					best_i = i
				end
			end
		end
		if best_i >= 0 then
			picked_set[best_i] = true
			local tl = cached_labels[best_i + 1]
			local pl = cached_preds[best_i + 1]
			table.insert(cached_outlier_chips, {
				idx = best_i,
				true_lbl = tl,
				other_lbl = pl,
				is_boundary = false,
				label = string.format("#%d (%d->%d)", best_i, tl, pl),
			})
		end
	end

	for _slot = 1, 2 do
		local best_i = -1
		local best_score = math.huge
		for i = 0, n - 1 do
			if cached_errors[i + 1] and not picked_set[i] then
				local tl = cached_labels[i + 1]
				local sc = cached_second_cls[i + 1]
				local margin = cached_margins[i + 1]
				-- Prioritize boundary splits where the true label is the runner-up class
				local score = if sc == tl then margin else (margin + 1.0)
				if score < best_score then
					best_score = score
					best_i = i
				end
			end
		end
		if best_i >= 0 then
			picked_set[best_i] = true
			local tl = cached_labels[best_i + 1]
			local pl = cached_preds[best_i + 1]
			table.insert(cached_outlier_chips, {
				idx = best_i,
				true_lbl = tl,
				other_lbl = pl,
				is_boundary = true,
				label = string.format("#%d (%d/%d)", best_i, tl, pl),
			})
		end
	end
end

local function recompute_step_cache(logits: { number }, n: number, cur_step: number): ()
	cached_n = n
	for c = 1, 10 do
		cached_class_counts[c] = 0
		cached_class_correct[c] = 0
		local cp = cached_centroid_probs[c]
		local cl = cached_centroid_logits[c]
		for j = 1, 10 do
			cp[j] = 0.0
			cl[j] = 0.0
		end
	end

	local inv_s = 1.0 / LOGIT_SCALE
	local err_cnt = 0
	local center_cnt = 0
	local commit_cnt = 0

	for i = 0, n - 1 do
		local base = i * 10
		local z1 = logits[base + 1] or 0.0
		local z2 = logits[base + 2] or 0.0
		local z3 = logits[base + 3] or 0.0
		local z4 = logits[base + 4] or 0.0
		local z5 = logits[base + 5] or 0.0
		local z6 = logits[base + 6] or 0.0
		local z7 = logits[base + 7] or 0.0
		local z8 = logits[base + 8] or 0.0
		local z9 = logits[base + 9] or 0.0
		local z10 = logits[base + 10] or 0.0

		local mz = z1
		local pred = 0
		if z2 > mz then mz = z2; pred = 1 end
		if z3 > mz then mz = z3; pred = 2 end
		if z4 > mz then mz = z4; pred = 3 end
		if z5 > mz then mz = z5; pred = 4 end
		if z6 > mz then mz = z6; pred = 5 end
		if z7 > mz then mz = z7; pred = 6 end
		if z8 > mz then mz = z8; pred = 7 end
		if z9 > mz then mz = z9; pred = 8 end
		if z10 > mz then mz = z10; pred = 9 end

		local mean_z = (z1 + z2 + z3 + z4 + z5 + z6 + z7 + z8 + z9 + z10) * 0.1
		local cl1 = (z1 - mean_z) * inv_s
		local cl2 = (z2 - mean_z) * inv_s
		local cl3 = (z3 - mean_z) * inv_s
		local cl4 = (z4 - mean_z) * inv_s
		local cl5 = (z5 - mean_z) * inv_s
		local cl6 = (z6 - mean_z) * inv_s
		local cl7 = (z7 - mean_z) * inv_s
		local cl8 = (z8 - mean_z) * inv_s
		local cl9 = (z9 - mean_z) * inv_s
		local cl10 = (z10 - mean_z) * inv_s

		cached_clogits[base + 1] = cl1
		cached_clogits[base + 2] = cl2
		cached_clogits[base + 3] = cl3
		cached_clogits[base + 4] = cl4
		cached_clogits[base + 5] = cl5
		cached_clogits[base + 6] = cl6
		cached_clogits[base + 7] = cl7
		cached_clogits[base + 8] = cl8
		cached_clogits[base + 9] = cl9
		cached_clogits[base + 10] = cl10

		local e1 = math.exp(z1 - mz)
		local e2 = math.exp(z2 - mz)
		local e3 = math.exp(z3 - mz)
		local e4 = math.exp(z4 - mz)
		local e5 = math.exp(z5 - mz)
		local e6 = math.exp(z6 - mz)
		local e7 = math.exp(z7 - mz)
		local e8 = math.exp(z8 - mz)
		local e9 = math.exp(z9 - mz)
		local e10 = math.exp(z10 - mz)
		local inv_sum = 1.0 / (e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8 + e9 + e10)

		local p1 = e1 * inv_sum
		local p2 = e2 * inv_sum
		local p3 = e3 * inv_sum
		local p4 = e4 * inv_sum
		local p5 = e5 * inv_sum
		local p6 = e6 * inv_sum
		local p7 = e7 * inv_sum
		local p8 = e8 * inv_sum
		local p9 = e9 * inv_sum
		local p10 = e10 * inv_sum

		cached_probs[base + 1] = p1
		cached_probs[base + 2] = p2
		cached_probs[base + 3] = p3
		cached_probs[base + 4] = p4
		cached_probs[base + 5] = p5
		cached_probs[base + 6] = p6
		cached_probs[base + 7] = p7
		cached_probs[base + 8] = p8
		cached_probs[base + 9] = p9
		cached_probs[base + 10] = p10

		local sec_p = -1.0
		local sec_c = 0
		for c = 0, 9 do
			if c ~= pred then
				local pc = cached_probs[base + c + 1]
				if pc > sec_p then
					sec_p = pc
					sec_c = c
				end
			end
		end

		local lbl = cached_labels[i + 1]
		cached_preds[i + 1] = pred
		cached_confs[i + 1] = inv_sum
		cached_second_cls[i + 1] = sec_c
		cached_second_prob[i + 1] = sec_p
		cached_margins[i + 1] = inv_sum - sec_p

		if inv_sum < 0.5 then
			center_cnt += 1
		elseif inv_sum > 0.85 then
			commit_cnt += 1
		end

		local is_err = pred ~= lbl
		cached_errors[i + 1] = is_err
		local ci = lbl + 1
		cached_class_counts[ci] += 1
		if is_err then
			err_cnt += 1
		else
			cached_class_correct[ci] += 1
		end

		local cp = cached_centroid_probs[ci]
		cp[1] += p1; cp[2] += p2; cp[3] += p3; cp[4] += p4; cp[5] += p5
		cp[6] += p6; cp[7] += p7; cp[8] += p8; cp[9] += p9; cp[10] += p10
		local cl = cached_centroid_logits[ci]
		cl[1] += cl1; cl[2] += cl2; cl[3] += cl3; cl[4] += cl4; cl[5] += cl5
		cl[6] += cl6; cl[7] += cl7; cl[8] += cl8; cl[9] += cl9; cl[10] += cl10
	end

	local class_acc: { number } = table.create(10, 0.0)
	for c = 1, 10 do
		local cnt = cached_class_counts[c]
		if cnt > 0 then
			local inv = 1.0 / cnt
			class_acc[c] = cached_class_correct[c] * inv
			local cp = cached_centroid_probs[c]
			local cl = cached_centroid_logits[c]
			for j = 1, 10 do
				cp[j] *= inv
				cl[j] *= inv
			end
		end
	end

	cached_error_count = err_cnt
	cached_acc = if n > 0 then (n - err_cnt) / n else 0.0

	local d49 = centroid_dist(5, 10)
	local d58 = centroid_dist(6, 9)
	local d35 = centroid_dist(4, 6)
	local min_d = math.huge
	local min_a = 0
	local min_b = 1
	for a = 1, 9 do
		if cached_class_counts[a] > 0 then
			for b = a + 1, 10 do
				if cached_class_counts[b] > 0 then
					local d = centroid_dist(a, b)
					if d < min_d then
						min_d = d
						min_a = a - 1
						min_b = b - 1
					end
				end
			end
		end
	end
	if min_d == math.huge then
		min_d = 0.0
	end

	local summary: StepSummary = {
		step = cur_step,
		acc = cached_acc,
		center_pct = if n > 0 then (center_cnt * 100.0) / n else 100.0,
		commit_pct = if n > 0 then (commit_cnt * 100.0) / n else 0.0,
		class_acc = class_acc,
		d49 = d49,
		d58 = d58,
		d35 = d35,
		min_d = min_d,
		min_a = min_a,
		min_b = min_b,
	}
	record_step_summary(cur_step, summary)
	rebuild_caption(cur_step, summary, n)
	data_ver += 1
end

local function recompute_traj_cache(vals: { number }): ()
	local w_steps = math.floor(#vals / 10)
	cached_traj_steps = w_steps
	cached_traj_probs = table.create(w_steps * 10, 0.0)
	cached_traj_clogits = table.create(w_steps * 10, 0.0)
	local inv_s = 1.0 / LOGIT_SCALE
	for s = 0, w_steps - 1 do
		local base = s * 10
		local z1 = vals[base + 1] or 0.0
		local z2 = vals[base + 2] or 0.0
		local z3 = vals[base + 3] or 0.0
		local z4 = vals[base + 4] or 0.0
		local z5 = vals[base + 5] or 0.0
		local z6 = vals[base + 6] or 0.0
		local z7 = vals[base + 7] or 0.0
		local z8 = vals[base + 8] or 0.0
		local z9 = vals[base + 9] or 0.0
		local z10 = vals[base + 10] or 0.0

		local mean_z = (z1 + z2 + z3 + z4 + z5 + z6 + z7 + z8 + z9 + z10) * 0.1
		cached_traj_clogits[base + 1] = (z1 - mean_z) * inv_s
		cached_traj_clogits[base + 2] = (z2 - mean_z) * inv_s
		cached_traj_clogits[base + 3] = (z3 - mean_z) * inv_s
		cached_traj_clogits[base + 4] = (z4 - mean_z) * inv_s
		cached_traj_clogits[base + 5] = (z5 - mean_z) * inv_s
		cached_traj_clogits[base + 6] = (z6 - mean_z) * inv_s
		cached_traj_clogits[base + 7] = (z7 - mean_z) * inv_s
		cached_traj_clogits[base + 8] = (z8 - mean_z) * inv_s
		cached_traj_clogits[base + 9] = (z9 - mean_z) * inv_s
		cached_traj_clogits[base + 10] = (z10 - mean_z) * inv_s

		local mz = math.max(z1, z2, z3, z4, z5, z6, z7, z8, z9, z10)
		local e1 = math.exp(z1 - mz)
		local e2 = math.exp(z2 - mz)
		local e3 = math.exp(z3 - mz)
		local e4 = math.exp(z4 - mz)
		local e5 = math.exp(z5 - mz)
		local e6 = math.exp(z6 - mz)
		local e7 = math.exp(z7 - mz)
		local e8 = math.exp(z8 - mz)
		local e9 = math.exp(z9 - mz)
		local e10 = math.exp(z10 - mz)
		local inv = 1.0 / (e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8 + e9 + e10)
		cached_traj_probs[base + 1] = e1 * inv
		cached_traj_probs[base + 2] = e2 * inv
		cached_traj_probs[base + 3] = e3 * inv
		cached_traj_probs[base + 4] = e4 * inv
		cached_traj_probs[base + 5] = e5 * inv
		cached_traj_probs[base + 6] = e6 * inv
		cached_traj_probs[base + 7] = e7 * inv
		cached_traj_probs[base + 8] = e8 * inv
		cached_traj_probs[base + 9] = e9 * inv
		cached_traj_probs[base + 10] = e10 * inv
	end
	traj_ver += 1
end

local function recompute_projection(use_logits: boolean, sel_idx: number): ()
	local n = cached_n
	if #proj_xs ~= n then
		proj_xs = table.create(n, 0.0)
		proj_ys = table.create(n, 0.0)
		proj_colors = table.create(n, 0)
	end
	local vecs = if use_logits then cached_clogits else cached_probs
	local u1 = basis[1][1]; local v1 = basis[1][2]
	local u2 = basis[2][1]; local v2 = basis[2][2]
	local u3 = basis[3][1]; local v3 = basis[3][2]
	local u4 = basis[4][1]; local v4 = basis[4][2]
	local u5 = basis[5][1]; local v5 = basis[5][2]
	local u6 = basis[6][1]; local v6 = basis[6][2]
	local u7 = basis[7][1]; local v7 = basis[7][2]
	local u8 = basis[8][1]; local v8 = basis[8][2]
	local u9 = basis[9][1]; local v9 = basis[9][2]
	local u10 = basis[10][1]; local v10 = basis[10][2]

	table.clear(proj_err_indices)
	local want_errors = filter_mode == 2
	local want_class = class_filter - 2
	for c = 1, 10 do
		cent_x[c] = 0.0
		cent_y[c] = 0.0
		cent_n[c] = 0
	end

	for i = 0, n - 1 do
		local base = i * 10
		local x1 = vecs[base + 1]
		local x2 = vecs[base + 2]
		local x3 = vecs[base + 3]
		local x4 = vecs[base + 4]
		local x5 = vecs[base + 5]
		local x6 = vecs[base + 6]
		local x7 = vecs[base + 7]
		local x8 = vecs[base + 8]
		local x9 = vecs[base + 9]
		local x10 = vecs[base + 10]

		proj_xs[i + 1] = x1*u1 + x2*u2 + x3*u3 + x4*u4 + x5*u5 + x6*u6 + x7*u7 + x8*u8 + x9*u9 + x10*u10
		proj_ys[i + 1] = x1*v1 + x2*v2 + x3*v3 + x4*v4 + x5*v5 + x6*v6 + x7*v7 + x8*v8 + x9*v9 + x10*v10

		local lbl = cached_labels[i + 1]
		-- The position blends between probes. The error flag comes from the shown probe.
		local is_err = cached_errors[i + 1]
		local match = (not want_errors or is_err) and (want_class < 0 or lbl == want_class)
		local px = proj_xs[i + 1]
		local py = proj_ys[i + 1]
		cent_x[lbl + 1] += px
		cent_y[lbl + 1] += py
		cent_n[lbl + 1] += 1

		if i == sel_idx then
			proj_colors[i + 1] = class_color(lbl, 255)
		elseif match then
			proj_colors[i + 1] = class_color(lbl, 232)
		else
			proj_colors[i + 1] = class_color(lbl, 34)
		end

		if is_err and match then
			table.insert(proj_err_indices, i + 1)
		end
	end
	for c = 1, 10 do
		if cent_n[c] > 0 then
			cent_x[c] /= cent_n[c]
			cent_y[c] /= cent_n[c]
		end
	end
end

local function recompute_traj_projection(use_logits: boolean): ()
	local w = cached_traj_steps
	if w < 2 then
		traj_xs = {}
		traj_ys = {}
		traj_colors = {}
		return
	end
	local vecs = if use_logits then cached_traj_clogits else cached_traj_probs
	local u1 = basis[1][1]; local v1 = basis[1][2]
	local u2 = basis[2][1]; local v2 = basis[2][2]
	local u3 = basis[3][1]; local v3 = basis[3][2]
	local u4 = basis[4][1]; local v4 = basis[4][2]
	local u5 = basis[5][1]; local v5 = basis[5][2]
	local u6 = basis[6][1]; local v6 = basis[6][2]
	local u7 = basis[7][1]; local v7 = basis[7][2]
	local u8 = basis[8][1]; local v8 = basis[8][2]
	local u9 = basis[9][1]; local v9 = basis[9][2]
	local u10 = basis[10][1]; local v10 = basis[10][2]

	traj_xs = table.create(w, 0.0)
	traj_ys = table.create(w, 0.0)
	traj_colors = table.create(w, 0)
	local denom = w - 1
	for s = 0, w - 1 do
		local base = s * 10
		local x1 = vecs[base + 1]; local x2 = vecs[base + 2]; local x3 = vecs[base + 3]
		local x4 = vecs[base + 4]; local x5 = vecs[base + 5]; local x6 = vecs[base + 6]
		local x7 = vecs[base + 7]; local x8 = vecs[base + 8]; local x9 = vecs[base + 9]
		local x10 = vecs[base + 10]
		traj_xs[s + 1] = x1*u1 + x2*u2 + x3*u3 + x4*u4 + x5*u5 + x6*u6 + x7*u7 + x8*u8 + x9*u9 + x10*u10
		traj_ys[s + 1] = x1*v1 + x2*v2 + x3*v3 + x4*v4 + x5*v5 + x6*v6 + x7*v7 + x8*v8 + x9*v9 + x10*v10
		local alpha = math.floor(80 + (s / denom) * 175)
		traj_colors[s + 1] = theme.with_alpha(theme.accent, alpha)
	end
end

return {
	draw = function(ctx: UiContext): ()
		local raw_space = state_typed.str("projection_space", "probs")
		local space_idx = if raw_space == "logits" then 2 else 1
		local use_logits = space_idx == 2

		local sel_idx = state_typed.int("selected_digit", 0, 0, 511)
		local tour_on = state_typed.bool("grand_tour_rotation", false)

		local cur_info = cursor.get()
		local continuous = (cur_info.live and was_live) or (cur_info.playing and was_playing)
		was_live, was_playing = cur_info.live, cur_info.playing
		if not continuous then motion_armed = false end
		local dt = if ctx.dt > 0 then math.min(ctx.dt, TRANSITION_SECONDS) else 0.0
		probe_elapsed = math.min(probe_elapsed + dt, TRANSITION_SECONDS)

		local probe_step = sources.tensor_step("logits")
		-- Reset every result of the old run when the step numbers restart in the same session.
		if (cur_info.latest > 0 or probe_step == 0) and cur_info.latest < last_latest_step then
			labels_loaded = false
			cached_n = 0
			have_frame = false
			transition = 1.0
			probe_elapsed = 0.0
			motion_armed = false
			last_logits_step = -1
			last_traj_sel = -1
			cached_traj_steps = 0
			traj_xs = {}
			traj_ys = {}
			awaiting_traj = false
			traj_digit = -1
			traj_visible = false
			table.clear(step_summaries)
			table.clear(observed_steps)
			cached_caption_line1 = "Waiting for MNIST probe batch..."
			table.clear(cached_outlier_chips)
			table.clear(proj_err_indices)
			proj_key = ""
			traj_proj_key = ""
			data_ver += 1
			traj_ver += 1
		end
		if cur_info.latest > 0 or probe_step == 0 then
			last_latest_step = cur_info.latest
		end

		-- Lazy fetch static labels ONCE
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
				local animate = have_frame and motion_armed and shown > last_logits_step
					and n == cached_n and probe_elapsed > 0
				if animate then
					for k = 1, n * 10 do
						from_probs[k] = to_probs[k]
						from_clogits[k] = to_clogits[k]
					end
				end
				recompute_step_cache(logits_t.values, n, shown)
				for k = 1, n * 10 do
					to_probs[k] = cached_probs[k]
					to_clogits[k] = cached_clogits[k]
				end
				if animate then
					transition = 0.0
					transition_seconds = probe_elapsed
				else
					transition = 1.0
				end
				probe_elapsed = 0.0
				motion_armed = cur_info.live or cur_info.playing
				have_frame = true
				data_ver += 1
				last_logits_step = shown
				-- Only the tensor stamp identifies the probe. The cache key can fall back to the cursor.
				cached_probe_label = if probe_step ~= nil then "Probe " .. tostring(probe_step) else "Probe —"
				frame_loaded = true
			end
		end

		-- Use the observed probe interval up to the half-second blend of the Grand Tour reference.
		-- A held cursor uses the exact probe values.
		if transition < 1.0 then
			transition = if continuous then math.min(transition + dt / transition_seconds, 1.0) else 1.0
			for k = 1, cached_n * 10 do
				cached_probs[k] = if transition == 1.0 then to_probs[k]
					else from_probs[k] + (to_probs[k] - from_probs[k]) * transition
				cached_clogits[k] = if transition == 1.0 then to_clogits[k]
					else from_clogits[k] + (to_clogits[k] - from_clogits[k]) * transition
			end
			data_ver += 1
		end

		-- Another digit replaces the input: the trail of the old digit goes in this frame.
		local sel_changed = sel_idx ~= last_traj_sel
		if sel_changed then
			if sel_idx == traj_digit then
				-- The kept trail shows again, and the served tensor is not read in this frame: while the host still
				-- serves the tensor of the digit that was selected in between, it would be kept under this digit.
				awaiting_traj = false
				traj_visible = true
				last_traj_sel = sel_idx
				sel_changed = false
			else
				old_traj_signature = traj_signature
				awaiting_traj = true
				traj_visible = false
			end
			traj_ver += 1
		end
		if show_trail and (frame_loaded or sel_changed or awaiting_traj or cached_traj_steps == 0) then
			last_traj_sel = sel_idx
			local traj_t = sources.tensor("trajectory")
			if traj_t ~= nil and #traj_t.values >= 10 then
				-- The tensor of the old digit may still be served for a frame or two after the selection changed.
				local signature = tensor_signature(traj_t.values)
				if not awaiting_traj or signature ~= old_traj_signature then
					awaiting_traj = false
					traj_signature = signature
					traj_digit = sel_idx
					traj_visible = true
					recompute_traj_cache(traj_t.values)
				end
			end
		elseif sel_changed then
			last_traj_sel = sel_idx
		end

		local toolbar_w, panel_h = ui.avail_size()
		if toolbar_w <= 0 or panel_h <= 0 then return end
		local handle_text_w, handle_text_h = canvas.text_size("0", { mono = true })
		local handle_r = math.max(10.5, handle_text_h * 0.5 + theme.space_1)
		local handle_margin = handle_r + 2.5 + 1.25
		local edge_pad = math.max(16.0, handle_margin + theme.space_1)
		-- Adjacent handles on the starting decagon need one diameter between centers.
		local plot_span = 2 * (edge_pad + handle_r / math.sin(math.pi / #DIGIT_LABELS))

		local function reset_axes()
			basis = make_initial_basis()
			basis_ver += 1
			dragged_axis = nil
			full_view = false
			state.set("grand_tour_rotation", false)
			tour_on = false
		end

		local frame_h = ui.frame_height()
		local line_h = ui.text_line_height()
		-- Measure the host's vertical item spacing without reserving another row.
		local x, y = ui.cursor_pos()
		ui.spacing()
		local _, after_gap = ui.cursor_pos()
		ui.set_cursor_pos(x, y)
		local gap = after_gap - y
		local toggles_w = ui.text_width("TrailCentroids" .. TOUR_LABEL .. "Reset Axes")
			+ 3 * frame_h + 7 * theme.space_2
		local control_labels = "ProbabilitiesLogitsAllErrorsTrailCentroids" .. TOUR_LABEL .. "Reset Axes"
		-- Each segment has 20 logical pixels of padding. Three checkboxes use a frame square.
		local compact = toolbar_w < ui.text_width(control_labels)
			+ 20 * (#SPACE_ITEMS + #FILTER_ITEMS) + 3 * frame_h + 9 * theme.gap
		-- Controls, one mono probe line and the class row. Narrow panels split the controls.
		local toolbar_h = (if compact then 3 else 2) * (frame_h + gap) + handle_text_h + gap
		local menu_only = panel_h < toolbar_h + plot_span or toolbar_w < toggles_w
		if menu_only then
			-- The cloud can still show an earlier probe while the cursor advances.
			local waiting = "Waiting for probe batch"
			local probe = if cached_n > 0 then cached_probe_label else "Waiting"
			local accuracy = string.format("acc %.1f%%", cached_acc * 100.0)
			local summary = if cached_n > 0 then probe .. "  " .. accuracy else waiting
			-- Put controls beside the plot only in the space beyond its shorter dimension.
			local menu_w = math.ceil(ui.text_width("View")) + 2 * frame_h
			local side_w = toolbar_w - panel_h - theme.space_2
			local above_h = panel_h - plot_span - gap
			local menu = toolbar_w >= menu_w and panel_h >= frame_h and (side_w >= menu_w or above_h >= frame_h)
			local beside = if menu then side_w >= menu_w else above_h < line_h
			local room_w = if beside then side_w else toolbar_w
			local room_h = if beside then panel_h else above_h
			local stack = menu and room_h >= frame_h + gap + line_h
				and (beside or room_w < menu_w * 2 + theme.space_2)
			local offset = if menu and not stack then menu_w + theme.space_2 else 0
			-- Keep the column width independent of the current step and accuracy.
			local width = room_w - offset
			if beside then
				local summary_w = math.ceil(ui.text_width(waiting))
				width = if stack or width < summary_w then math.min(width, menu_w) else summary_w
			end
			local label = if math.ceil(ui.text_width(summary)) <= width then summary
				elseif math.ceil(ui.text_width(probe)) <= width then probe else nil
			if menu then
				local actions = {
					"View", if tour_on then "Stop Tour" else TOUR_LABEL,
					if tour_on or full_view then "Detail View" else "Full View",
					"Reset Axes", if use_logits then "Probabilities" else "Logits",
				}
				if label ~= summary then table.insert(actions, summary) end
				ui.set_next_width(menu_w)
				local action, changed = ui.combo("##axes_view", 1, actions)
				if changed then
					if action == 2 then
						tour_on = not tour_on
						state.set("grand_tour_rotation", tour_on)
					elseif action == 3 then
						full_view = not (tour_on or full_view)
						if tour_on then state.set("grand_tour_rotation", false) end
						tour_on = false
					elseif action == 4 then
						reset_axes()
					elseif action == 5 then
						use_logits = not use_logits
						state.set("projection_space", if use_logits then "logits" else "probs")
					end
				end
			end
			local show_line = room_h >= line_h and width >= math.ceil(ui.text_width("Probe 0"))
			if show_line and label then
				if menu and not stack then ui.same_line(0, theme.space_2) end
				ui.text(label)
				if stack and beside and cached_n > 0 and panel_h >= frame_h + 2 * (gap + line_h)
					and math.ceil(ui.text_width(accuracy)) <= width then
					ui.text(accuracy)
				end
			elseif show_line and (stack or not menu) then
				ui.dummy(1, line_h)
			end
			if beside and (menu or show_line) then
				local used_w = if show_line then offset + width else menu_w
				ui.set_cursor_pos(x + used_w + theme.space_2, y)
			end
		else
			ui.row(function()
				local next_space, space_changed = ui.segmented("##space", space_idx, SPACE_ITEMS)
				if space_changed then
					state.set("projection_space", if next_space == 2 then "logits" else "probs")
					use_logits = next_space == 2
				end

				local next_filter, filter_changed = ui.segmented("##filter", filter_mode, FILTER_ITEMS)
				if filter_changed then
					filter_mode = next_filter
				end
			end)
			if not compact then ui.same_line() end

			ui.row(function()
				local next_trail, trail_changed = ui.checkbox("Trail", show_trail)
				if trail_changed then
					show_trail = next_trail
					if show_trail then
						cached_traj_steps = 0
					end
				end

				local next_cent, cent_changed = ui.checkbox("Centroids", show_centroids)
				if cent_changed then
					show_centroids = next_cent
				end

				local next_tour, tour_changed = ui.checkbox(TOUR_LABEL, tour_on)
				if tour_changed then
					state.set("grand_tour_rotation", next_tour)
					tour_on = next_tour
				end

				if ui.small_button("Reset Axes") then
					reset_axes()
				end
			end)

			ui.text_mono(if cached_n > 0
				then string.format("step %d  acc %.1f%%  err %d/%d", last_logits_step, cached_acc * 100.0, cached_error_count, cached_n)
				else "Waiting for probe batch")

			ui.row(function()
				ui.text_muted("Class")
				local next_cls, cls_changed
				local class_strip_w = ui.text_width("ClassAll0123456789Full View")
					+ 20 * #CLASS_SEG_ITEMS + ui.frame_height() + 5 * theme.gap
				if toolbar_w < class_strip_w then
					ui.set_next_width(ui.text_width("All") + 2 * ui.frame_height())
					next_cls, cls_changed = ui.combo("##cls_seg", class_filter, CLASS_SEG_ITEMS)
				else
					next_cls, cls_changed = ui.segmented("##cls_seg", class_filter, CLASS_SEG_ITEMS)
				end
				if cls_changed then
					class_filter = next_cls
				end

				ui.disabled(tour_on, function()
					local next_full, full_changed = ui.checkbox("Full View", tour_on or full_view)
					if full_changed then full_view = next_full end
				end)
			end)
		end
		if tour_on then full_view = true end

		-- History, caption, confused digits and separator have fixed heights at each width.
		local _, remaining_h = ui.avail_size()
		local details_h = frame_h + line_h + (if compact then frame_h else line_h) + 4 * gap
		if not menu_only and remaining_h >= plot_span + details_h then
			ui.row(function()
				if cur_info.has_history and #cur_info.steps > 1 then
					local steps = cur_info.steps
					local step_count = #steps
					local active_pos = step_count
					local best_dist = math.huge
					for k = 1, step_count do
						local d = math.abs(steps[k] - cur_info.step)
						if d < best_dist then
							best_dist = d
							active_pos = k
						end
					end

					ui.text_muted("Step")
					if ui.small_button("<##step_prev") then
						cursor.step(-1)
					end
					if ui.small_button(">##step_next") then
						cursor.step(1)
					end

					if compact then
						local controls_w = ui.text_width("Step<>Live") + 2 * ui.frame_height() + 5 * theme.gap
						ui.set_next_width(math.max(ui.frame_height(), toolbar_w - controls_w))
					end
					local next_pos, changed = ui.slider_int("##step", active_pos, 1, step_count, { format = tostring(cur_info.step) })
					if changed then cursor.set(steps[next_pos]) end
					if not cur_info.live and ui.small_button("Live") then cursor.follow() end
				else
					ui.dummy(1, ui.frame_height())
				end
			end)

			ui.row(function()
				if cached_n == 0 then
					ui.dummy(1, ui.text_line_height())
				elseif ui.text_width(cached_caption_line1) > toolbar_w then
					ui.text(string.match(cached_caption_line1, "^[^|]+") or cached_caption_line1)
					ui.tooltip(cached_caption_line1)
				else
					ui.text(cached_caption_line1)
				end
			end)
			local chosen_chip: OutlierChip? = nil
			ui.row(function()
				local chip_count = #cached_outlier_chips
				if compact then
					if cached_n == 0 then
						ui.dummy(1, ui.frame_height())
					else
						local outliers = { string.format("Confused (%d)", cached_error_count) }
						for _, chip in cached_outlier_chips do table.insert(outliers, chip.label) end
						ui.disabled(chip_count == 0, function()
							ui.set_next_width(ui.text_width("Confused (512)") + 2 * ui.frame_height())
							local next_chip, changed = ui.combo("##confused", 1, outliers)
							if changed and next_chip > 1 then chosen_chip = cached_outlier_chips[next_chip - 1] end
						end)
					end
				elseif cached_n == 0 then
					ui.dummy(1, ui.text_line_height())
				else
					ui.text_muted(string.format("Confused (%d):", cached_error_count))
					for _, chip in cached_outlier_chips do
						if ui.small_button(chip.label) then chosen_chip = chip end
					end
					if chip_count == 0 then ui.text_muted("None at this step") end
				end
			end)
			if chosen_chip ~= nil then
				state.set("selected_digit", chosen_chip.idx)
				picks.select({ entity = "digits", index = chosen_chip.idx })
			end

			ui.separator()
		end

		local avail_w, avail_h = ui.avail_size()
		local legend_items: { LegendItem } = {
			{ label = "Test digit", color = theme.series_color(1) },
			{ label = "Misclassified", color = theme.text },
			{ label = "Class centroid", color = theme.series_color(3) },
			{ label = "Digit trajectory", color = theme.accent },
			{ label = "Class axis", color = theme.series_color(5) },
		}
		-- Read the frame metrics through the table. Luau can cache direct theme fields at load time.
		local legend_theme = theme
		local legend_font = { size = legend_theme.small_size }
		local _, legend_text_h = canvas.text_size("Ag", legend_font)
		local row_h = math.max(18, math.ceil(legend_text_h + 6))
		-- legend.draw allows half a pixel for text fit before it rounds the chip width.
		local max_chip_w = math.max(76, math.floor(avail_w * 0.45))
		local chip_padding = legend.DEFAULTS.swatch_size + 3 * legend_theme.space_1 + 6
		local labels_fit = true
		local legend_h, row_w = row_h, 0
		for _, item in legend_items do
			local text_w = canvas.text_size(item.label, legend_font)
			local chip_w = math.ceil(text_w + chip_padding)
			if chip_w > avail_w or text_w + chip_padding > max_chip_w + 0.5 then
				labels_fit = false
				break
			end
			if row_w > 0 and row_w + chip_w > avail_w then
				legend_h += row_h + 4
				row_w = 0
			end
			row_w += chip_w + legend_theme.space_1
		end
		-- Keep the last rule's antialias fringe inside the canvas at fractional display scales.
		local legend_canvas_h = legend_h + legend_theme.rule_width
		local show_legend = labels_fit and avail_h >= plot_span + gap + legend_canvas_h
		local view_h = if show_legend then avail_h - legend_canvas_h - gap else avail_h
		if math.min(avail_w, view_h) <= 0 then return end

		-- Scale the marks with the plot when even the unadorned panel is too small for labels.
		local mark_scale = math.min(1, math.min(avail_w, view_h) / plot_span)
		handle_r *= mark_scale
		handle_margin *= mark_scale
		edge_pad *= mark_scale
		local pixels_per_unit = projection_scale(avail_w, view_h, edge_pad, use_logits)
		if scene.begin("class_axes_scene", avail_w, view_h, {
			camera = "pan_zoom",
			interactive = true,
			lock_view = true,
			half_height = view_h * 0.5 / pixels_per_unit,
			center_x = 0.0,
			center_y = 0.0,
		}) then
			local scene_rect = scene.rect()
			local cur = scene.input()
			-- Hit regions can overlap after rotation. Give capture to the closest handle.
			local nearest_axis: number? = nil
			if cur.hovered then
				local best = edge_pad * edge_pad
				for c = 1, 10 do
					local px, py = scene.world_to_pixels(basis[c][1], basis[c][2], 0)
					local d2 = (px - cur.x)^2 + (py - cur.y)^2
					if d2 <= best then
						nearest_axis, best = c, d2
					end
				end
			end
			local gesture_axis = dragged_axis or nearest_axis
			local amplify = false
			if gesture_axis ~= nil then
				local c = gesture_axis
				local wx, wy, drag = canvas.drag("axis_" .. tostring(c), basis[c][1], basis[c][2], {
					space = "world", radius = edge_pad,
				})
				dragged_axis = if drag.active then c else nil
				if drag.started then
					amplify_on_release = cur.double_clicked
					for row = 1, 10 do basis_before_drag[row] = table.clone(basis[row]) end
				end
				if drag.cancelled then
					for row = 1, 10 do basis[row] = table.clone(basis_before_drag[row]) end
					basis_ver += 1
				elseif amplify_on_release then
					amplify = drag.released
				elseif drag.changed then
					local limit_x = (scene_rect.w * 0.5 - edge_pad) / pixels_per_unit
					local limit_y = (scene_rect.h * 0.5 - edge_pad) / pixels_per_unit
					local x = math.clamp(wx, -limit_x, limit_x)
					local y = math.clamp(wy, -limit_y, limit_y)
					if rotate_basis_for_drag(basis, c, x, y) then basis_ver += 1 end
				end
			end
			local active_axis = dragged_axis
			local tour_dt = ctx.dt
			if tour_on and active_axis == nil and not amplify and tour_dt == tour_dt and tour_dt > 0 then
				local rate = if nearest_axis ~= nil then STEP_SIZE * HOVER_RATE else STEP_SIZE
				tour_step(basis, tour_dt, rate)
				basis_ver += 1
			end
			for c = 1, 10 do
				local x, y = basis[c][1], basis[c][2]
				handle_px[c], handle_py[c] = scene.world_to_pixels(x, y, 0)
			end

			if cached_n > 0 then
				local key = string.format("%d:%d:%d:%d:%d:%d", data_ver, basis_ver, if use_logits then 1 else 0, filter_mode, class_filter, sel_idx)
				if key ~= proj_key then
					proj_key = key
					recompute_projection(use_logits, sel_idx)
				end
			end

			if show_trail then
				local tkey = string.format("%d:%d:%d", traj_ver, basis_ver, if use_logits then 1 else 0)
				if tkey ~= traj_proj_key then
					traj_proj_key = tkey
					recompute_traj_projection(use_logits)
				end
			end

			-- The scene draws these batches in path order. The canvas overlays draw above the scene.
			local axes_x, axes_y, axes_colors = {}, {}, {}
			local emphasized_axis = active_axis or nearest_axis
			for c = 1, 10 do
				if c ~= emphasized_axis then
					local col = class_color(c - 1, 135)
					append_segment(axes_x, axes_y, axes_colors, 0.0, 0.0, basis[c][1], basis[c][2], col)
				end
			end
			scene.lines("axes", { xs = axes_x, ys = axes_y, colors = axes_colors, width = 1.3 })
			if emphasized_axis ~= nil then
				local col = class_color(emphasized_axis - 1, 240)
				scene.lines("axes_active", {
					xs = { 0.0, basis[emphasized_axis][1] },
					ys = { 0.0, basis[emphasized_axis][2] },
					colors = { col, col },
					width = if active_axis ~= nil then 2.6 else 2.1,
				})
			end

			if show_centroids and cached_n > 0 then
				local xs, ys, colors = {}, {}, {}
				-- Convert the diamond's existing pixel radius to world units.
				local d = 5.5 * mark_scale / pixels_per_unit
				for c = 1, 10 do
					if cent_n[c] > 0 then
						local x, y = cent_x[c], cent_y[c]
						local col = class_color(c - 1, 245)
						append_segment(xs, ys, colors, x, y + d, x + d, y, col)
						append_segment(xs, ys, colors, x + d, y, x, y - d, col)
						append_segment(xs, ys, colors, x, y - d, x - d, y, col)
						append_segment(xs, ys, colors, x - d, y, x, y + d, col)
					end
				end
				scene.lines("centroids", { xs = xs, ys = ys, colors = colors, width = 1.6 })
			end

			-- Probe points (points@1)
			if cached_n > 0 and #proj_xs == cached_n then
				scene.points("digits", {
					xs = proj_xs,
					ys = proj_ys,
					colors = proj_colors,
					size = POINT_SIZE * mark_scale,
					key_space = "digits",
					auto_highlight = false,
				})
			end

			-- Selected digit trajectory (lines@1)
			if show_trail and traj_visible and #traj_xs >= 2 then
				scene.lines("trajectory", {
					xs = traj_xs,
					ys = traj_ys,
					colors = traj_colors,
					width = 2.6 * mark_scale,
					strip = true,
				})
			end

			-- Reference unit circle (r = 1.0) and equal-weight circle (r = sqrt(2/10))
			local ox, oy = scene.world_to_pixels(0.0, 0.0, 0.0)
			local unit_x = scene.world_to_pixels(1.0, 0.0, 0.0)
			local unit_r = math.abs(unit_x - ox)
			local unit_col = theme.with_alpha(theme.rule, 155)
			local inner_col = theme.with_alpha(theme.rule_faint, 115)
			if unit_r > 0 then
				if unit_r <= math.min(ox, scene_rect.w - ox, oy, scene_rect.h - oy) then
					canvas.circle(ox, oy, unit_r, unit_col, 1.0)
					if mark_scale == 1 then
						canvas.text(ox + theme.space_2, oy - unit_r + theme.space_2, "r=1.0", theme.faint, true)
					end
				end
				canvas.circle(ox, oy, R_EQ * unit_r, inner_col, 1.0)
			end
			local tick = 5 * mark_scale
			canvas.line(ox - tick, oy, ox + tick, oy, unit_col, 1.0)
			canvas.line(ox, oy - tick, ox, oy + tick, unit_col, 1.0)

			-- Hollow error rings over misclassified test digits
			local err_ring_col = theme.with_alpha(theme.text, 210)
			for _, idx1 in proj_err_indices do
				local ex, ey = scene.world_to_pixels(proj_xs[idx1], proj_ys[idx1], 0.0)
				canvas.circle(ex, ey, 6.2 * mark_scale, err_ring_col, 1.2 * mark_scale)
			end

			if show_trail and traj_visible and #traj_xs >= 2 then
				local sx, sy = scene.world_to_pixels(traj_xs[1], traj_ys[1], 0.0)
				canvas.circle_filled(sx, sy, 3.8 * mark_scale, theme.with_alpha(theme.accent, 220))
				canvas.circle(sx, sy, 5.8 * mark_scale, theme.with_alpha(theme.text, 170), 1.0)
			end

			local function draw_handle(c: number)
				local hx, hy = handle_px[c], handle_py[c]
				local is_drag = active_axis == c
				local is_hov = nearest_axis == c
				local r = handle_r + (if is_drag then 2.5 elseif is_hov then 1.3 else 0.0) * mark_scale
				local fill_col = if is_drag then class_color(c - 1, 240) else theme.with_alpha(theme.plate, 242)
				local ring_col = if is_drag then theme.text else class_color(c - 1, 250)
				local txt_col = if is_drag then theme.ground else theme.text

				canvas.circle_filled(hx, hy, r, fill_col)
				canvas.circle(hx, hy, r, ring_col, (if is_drag or is_hov then 2.5 else 1.8) * mark_scale)
				if handle_r * 2 >= handle_text_h + 2 * theme.rule_width then
					canvas.text(hx - handle_text_w * 0.5, hy - handle_text_h * 0.5, DIGIT_LABELS[c], txt_col, true)
				end
			end

			for c = 1, 10 do
				if c ~= active_axis then draw_handle(c) end
			end
			if active_axis ~= nil then draw_handle(active_axis) end

			-- Highlight the selected digit and its tag above the handles.
			local spx, spy = -1.0, -1.0
			if sel_idx >= 0 and sel_idx < cached_n then
				spx, spy = scene.world_to_pixels(proj_xs[sel_idx + 1], proj_ys[sel_idx + 1], 0.0)
			end
			local selected_visible = spx >= 0 and spx <= scene_rect.w and spy >= 0 and spy <= scene_rect.h
			if selected_visible then
				canvas.circle_filled(spx, spy, POINT_SIZE * 0.5 * mark_scale, proj_colors[sel_idx + 1])
				canvas.circle(spx, spy, 10.0 * mark_scale, theme.accent, 2.2 * mark_scale)
				canvas.circle(spx, spy, 12.5 * mark_scale, theme.with_alpha(theme.text, 215), mark_scale)
			end
			if selected_visible and mark_scale == 1 then
				local slbl = cached_labels[sel_idx + 1]
				local spred = cached_preds[sel_idx + 1]
				local tag = string.format("#%d T:%d P:%d", sel_idx, slbl, spred)
				local dx_o = spx - ox
				local dy_o = spy - oy
				local d_o = math.sqrt(dx_o * dx_o + dy_o * dy_o)
				local dir_x = if d_o > 1.0 then dx_o / d_o else 0.707
				local dir_y = if d_o > 1.0 then dy_o / d_o else -0.707
				local tag_w, tag_h = canvas.text_size(tag, { mono = true })
				local tag_pad_x, tag_pad_y = theme.space_2, theme.space_1
				local pill_w = tag_w + 2 * tag_pad_x
				local pill_h = tag_h + 2 * tag_pad_y
				local lx = spx + dir_x * 22.0 - (if dir_x < 0.0 then pill_w else 0.0)
				local ly = spy + dir_y * 22.0 - pill_h * 0.5
				local axis_clearance = handle_margin + theme.space_1
				local overlaps_axis = false
				for c = 1, 10 do
					if lx < handle_px[c] + axis_clearance and lx + pill_w > handle_px[c] - axis_clearance
						and ly < handle_py[c] + axis_clearance and ly + pill_h > handle_py[c] - axis_clearance then
						overlaps_axis = true
					end
				end
				if overlaps_axis then
					for c = 1, 10 do
						if lx < handle_px[c] + axis_clearance and lx + pill_w > handle_px[c] - axis_clearance then
							ly = math.min(ly, handle_py[c] - axis_clearance - pill_h)
						end
					end
				end
				-- The tag stays inside the scene area, also for a digit near its edge: it moves to the other side of
				-- the digit when it would leave the area, and then its leader goes to the nearest point of the tag.
				-- A flipped tag that sits on a handle moves below or above the digit.
				local moved = false
				if ly < 2.0 then
					ly = spy + 22.0
					moved = true
				elseif ly + pill_h > scene_rect.h - 2.0 then
					ly = spy - 22.0 - pill_h
					moved = true
				end
				if lx < 2.0 then
					lx = spx + 22.0
					moved = true
				elseif lx + pill_w > scene_rect.w - 2.0 then
					lx = spx - 22.0 - pill_w
					moved = true
				end
				if moved then
					local function on_handle(x: number, y: number): boolean
						for c = 1, 10 do
							if x < handle_px[c] + axis_clearance and x + pill_w > handle_px[c] - axis_clearance
								and y < handle_py[c] + axis_clearance and y + pill_h > handle_py[c] - axis_clearance then
								return true
							end
						end
						return false
					end
					if on_handle(lx, ly) then
						local found = false
						for _, ty in { ly, spy + 22.0, spy - 22.0 - pill_h, spy + 22.0 + axis_clearance * 2.0, spy - 22.0 - pill_h - axis_clearance * 2.0 } do
							for _, tx in { lx, spx - 22.0 - pill_w, spx + 22.0 } do
								if not found and tx >= 2.0 and tx + pill_w <= scene_rect.w - 2.0
									and ty >= 2.0 and ty + pill_h <= scene_rect.h - 2.0 and not on_handle(tx, ty) then
									lx = tx
									ly = ty
									found = true
								end
							end
						end
					end
				end
				lx = math.clamp(lx, 2.0, math.max(2.0, scene_rect.w - pill_w - 2.0))
				ly = math.clamp(ly, 2.0, math.max(2.0, scene_rect.h - pill_h - 2.0))
				local leader_x = if overlaps_axis or moved then math.clamp(spx, lx, lx + pill_w) else spx + dir_x * 21.0
				local leader_y = if overlaps_axis or moved then math.clamp(spy, ly, ly + pill_h) else spy + dir_y * 21.0
				canvas.line(spx + dir_x * 12.5, spy + dir_y * 12.5, leader_x, leader_y, theme.accent, 1.2)
				canvas.rect_filled(lx, ly, pill_w, pill_h, theme.with_alpha(theme.plate, 238))
				canvas.rect(lx, ly, pill_w, pill_h, theme.accent, 1.0)
				canvas.text(lx + tag_pad_x, ly + tag_pad_y, tag, theme.text, true)
			end

			local inp = scene.finish()

			-- Apply the double-click and Full View together, after the host releases its grab offset.
			if amplify and gesture_axis ~= nil then
				local ax = basis[gesture_axis]
				local len = math.sqrt(ax[1] * ax[1] + ax[2] * ax[2])
				local ux = if len > 1e-4 then ax[1] / len else 1
				local uy = if len > 1e-4 then ax[2] / len else 0
				if rotate_basis_for_drag(basis, gesture_axis, ux * 0.92, uy * 0.92) then
					basis_ver += 1
					full_view = true
				end
			elseif gesture_axis == nil and inp.pick ~= nil and inp.pick.entity == "digits" and inp.pick.index ~= nil then
				local picked = math.clamp(math.floor(inp.pick.index), 0, math.max(0, cached_n - 1))
				state.set("selected_digit", picked)
				picks.select({ entity = "digits", index = picked })
			end

			if active_axis ~= nil then
				local ax = basis[active_axis]
				local norm2 = math.sqrt(ax[1] * ax[1] + ax[2] * ax[2])
				ui.tooltip(string.format("Class %d Axis  ||proj|| %.2f", active_axis - 1, norm2))
			elseif nearest_axis ~= nil then
				local ax = basis[nearest_axis]
				local norm2 = math.sqrt(ax[1] * ax[1] + ax[2] * ax[2])
				ui.tooltip(string.format("Class %d Axis  ||proj|| %.2f", nearest_axis - 1, norm2))
			elseif inp.hover_pick ~= nil and inp.hover_pick.entity == "digits" and inp.hover_pick.index ~= nil then
				local hi = math.floor(inp.hover_pick.index)
				if hi >= 0 and hi < cached_n then
					ui.tooltip(
						string.format(
							"Digit #%d  True %d  Pred %d  %.1f%%",
							hi,
							cached_labels[hi + 1],
							cached_preds[hi + 1],
							cached_confs[hi + 1] * 100.0
						)
					)
				end
			end
		end

		if show_legend then
			local lrect = canvas.reserve("legend_bar", avail_w, legend_canvas_h)
			legend.draw(lrect.x, lrect.y, lrect.w, legend_items, { max_height = legend_h })
		end
	end,
}
