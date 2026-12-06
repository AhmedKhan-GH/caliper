--!strict

-- Scores And Measures of Spatial Robustness. It shows what the landscape panel and the training chart publish and
-- measures the one-pixel shifts of the probe digits:
--   the class scores at the transform on screen, the wrong grid points of the paper and the worst point
--     (Engstrom, Tran, Tsipras, Schmidt and Madry, ICML 2019, Section 5);
--   natural, random and worst-of-10 accuracy over the 512 digits at the step of the cursor, from the demo script;
--   Top-1 Change (Azulay and Weiss, JMLR 2019, Section 2) and Consistency (Zhang, ICML 2019, Section 4.2) over
--     the nine one-pixel shifts of all 512 digits, from a scan of this panel.
-- The scan sends scores requests (key scan), each with whole digits (nine shifts each), so that each digit's
-- measures come from one model state. The shown scan, its step label and its measures stay until a newer scan is
-- complete, and the measures are computed once when a scan is complete.

local MEAN, STD = 0.1307, 0.3081
-- Rows of one scores reply, registry/limits.toml eval_reply_rows_max. A piece cannot read the registry, thus the
-- registry lists this line as a copy of the limit and checks that the two stay equal.
local REPLY_ROWS_MAX = 4096
local REPLY_COLS = 12 -- the tag, the model step, then 10 log-probabilities
local PAGE_DIGITS = 64
local TAG_MAX = 16777215

type ScanRequest = { first: number, last: number }
type Scan = { reqs: { ScanRequest }, rows: number, nextreq: number, scores: { { number } }, done: number, step_lo: number, step_hi: number }
type Shown = { step_lo: number, step_hi: number, digits: number, top1: number, consistency: number }
type Pending = { tag: number, first: number, last: number, generation: number, values: buffer }

local bank: { TensorData } = {}
local scan: Scan? = nil
local shown: Shown? = nil
local pending: Pending? = nil
local age, delay = 0.0, 1.0
local next_tag = math.random(1, TAG_MAX)
local rescan_wanted = false
local normalized_digits: { [number]: buffer } = {}
local fill_image: buffer? = nil
local last_digits = 0

local function top_class(p: { number }): number
	local best = 1
	for c = 2, 10 do
		if p[c] > p[best] then
			best = c
		end
	end
	return best - 1
end

-- A normalized probe digit, 784 float32 values. The request copies rows of it with buffer.copy.
local function normalized_digit(digit: number): buffer?
	local cached = normalized_digits[digit]
	if cached then
		return cached
	end
	local page = bank[math.floor(digit / PAGE_DIGITS) + 1]
	if not page then
		return nil
	end
	local image = buffer.create(784 * 4)
	local base = (digit % PAGE_DIGITS) * 784
	for k = 0, 783 do
		buffer.writef32(image, k * 4, ((page.values[base + k + 1] or 0.0) - MEAN) / STD)
	end
	normalized_digits[digit] = image
	return image
end

-- The 28 by 28 image of one digit moved by (dx, dy) pixels, with the empty pixels at the value of a black pixel.
local function write_shifted(request: buffer, offset: number, image: buffer, dx: number, dy: number): ()
	local blank = fill_image
	if not blank then
		blank = buffer.create(784 * 4)
		for k = 0, 783 do
			buffer.writef32(blank, k * 4, (0.0 - MEAN) / STD)
		end
		fill_image = blank
	end
	buffer.copy(request, offset, blank :: buffer, 0, 784 * 4)
	local width = 28 - math.abs(dx)
	local from_x = math.max(0, -dx)
	local to_x = math.max(0, dx)
	for y = 0, 27 do
		local source_y = y - dy
		if source_y >= 0 and source_y < 28 then
			buffer.copy(request, offset + (y * 28 + to_x) * 4, image, (source_y * 28 + from_x) * 4, width * 4)
		end
	end
end

-- One scan holds every digit by nine shifts. Each request holds whole digits, and their number follows from the
-- largest scores reply, thus a larger limit gives fewer requests and one request gives one model step.
local function new_scan(count: number): Scan
	local requests = math.max(1, math.ceil(count * 9 / REPLY_ROWS_MAX))
	local per = math.ceil(count / requests)
	local reqs: { ScanRequest } = {}
	local d = 0
	while d < count do
		local last = math.min(d + per, count)
		table.insert(reqs, { first = d * 9 + 1, last = last * 9 })
		d = last
	end
	return { reqs = reqs, rows = count * 9, nextreq = 1, scores = {}, done = 0, step_lo = math.huge, step_hi = -1 }
end

local function send_request(pend: Pending): ()
	cmd.run("run.eval", { shape = { pend.last - pend.first + 1, 1, 28, 28 }, values = pend.values, reply = "scores", key = "scan", tag = pend.tag })
end

local function scan_send(): ()
	local current = scan
	if not current then
		return
	end
	local req = current.reqs[current.nextreq]
	local rows = req.last - req.first + 1
	local request = buffer.create(rows * 784 * 4)
	for row = 0, rows - 1 do
		local id = req.first + row
		local cell = (id - 1) % 9
		local image = normalized_digit(math.floor((id - 1) / 9))
		if image then
			write_shifted(request, row * 784 * 4, image, cell % 3 - 1, math.floor(cell / 3) - 1)
		end
	end
	local reply = sources.tensor("eval_reply")
	local pend: Pending = { tag = next_tag, first = req.first, last = req.last, generation = if reply then reply.generation or 0 else 0, values = request }
	next_tag = if next_tag >= TAG_MAX then 1 else next_tag + 1
	pending = pend
	age, delay = 0.0, 1.0
	send_request(pend)
end

local function scan_receive(): ()
	local pend, current = pending, scan
	if not pend or not current then
		return
	end
	local reply = sources.tensor("eval_reply")
	if not reply or reply.truncated or (reply.generation or 0) <= pend.generation then
		return
	end
	local rows = pend.last - pend.first + 1
	local v = reply.values
	if #reply.shape ~= 2 or reply.shape[1] ~= rows or reply.shape[2] ~= REPLY_COLS or #v ~= rows * REPLY_COLS then
		return
	end
	if v[1] ~= pend.tag then
		return
	end
	for k = 1, #v do
		local x = v[k]
		if x ~= x or x == math.huge or x == -math.huge then
			return
		end
	end
	for row = 0, rows - 1 do
		local p = table.create(10, 0.0)
		for c = 1, 10 do
			p[c] = math.exp(v[row * REPLY_COLS + 2 + c])
		end
		current.scores[pend.first + row] = p
	end
	current.done += rows
	current.step_lo = math.min(current.step_lo, v[2])
	current.step_hi = math.max(current.step_hi, v[2])
	current.nextreq += 1
	pending = nil
end

-- The measures of a complete scan, computed once when the scan is complete, not in the draw: Top-1 Change (the
-- center against one pixel down) and Consistency (all 81 pairs of the nine shifts).
local function measure_scan(all_scores: { { number } }, count: number): (number, number, number)
	local n, changed, consistency = 0, 0, 0.0
	for d = 0, count - 1 do
		local votes = table.create(10, 0)
		for cell = 1, 9 do
			votes[top_class(all_scores[d * 9 + cell]) + 1] += 1
		end
		n += 1
		for _, v in votes do
			consistency += v * v / 81
		end
		if top_class(all_scores[d * 9 + 5]) ~= top_class(all_scores[d * 9 + 8]) then
			changed += 1
		end
	end
	return n, if n > 0 then changed / n else -1, if n > 0 then consistency / n else -1
end

-- One scan is in flight at a time. A scan starts when the model has a newer step than the shown scan, with the
-- newest step at that moment, and it never clears the shown scan.
local function scan_update(dt: number, count: number, model_step: number, viewer_only: boolean): ()
	scan_receive()
	local current = scan
	if current and current.nextreq > #current.reqs then
		local n, top1, consistency = measure_scan(current.scores, count)
		shown = { step_lo = current.step_lo, step_hi = current.step_hi, digits = n, top1 = top1, consistency = consistency }
		scan = nil
	end
	if viewer_only then
		return
	end
	if scan == nil and pending == nil then
		local held = shown
		if held == nil or model_step > held.step_hi or rescan_wanted then
			scan = new_scan(count)
		end
		rescan_wanted = false
	end
	if scan and not pending then
		scan_send()
	elseif pending then
		age += dt
		if age >= delay then
			send_request(pending)
			age, delay = 0, math.min(delay * 2, 30)
		end
	end
end

-- A stored scan: a panel that cannot evaluate measures the reply that its source holds, when that reply is one
-- whole scan (every digit with its nine shifts). It is read once for each reply.
local stored_key = ""
local function take_stored_scan(count: number): ()
	local reply = sources.tensor("eval_reply")
	if reply == nil or reply.truncated then
		return
	end
	local key = string.format("%d:%d", count, reply.generation or 0)
	if key == stored_key then
		return
	end
	stored_key = key
	local rows = count * 9
	local v = reply.values
	if #reply.shape ~= 2 or reply.shape[1] ~= rows or reply.shape[2] ~= REPLY_COLS or #v ~= rows * REPLY_COLS then
		return
	end
	local all_scores: { { number } } = {}
	for row = 0, rows - 1 do
		local p = table.create(10, 0.0)
		for c = 1, 10 do
			local logp = v[row * REPLY_COLS + 2 + c]
			if logp ~= logp or logp == math.huge or logp == -math.huge then
				return
			end
			p[c] = math.exp(logp)
		end
		all_scores[row + 1] = p
	end
	local n, top1, consistency = measure_scan(all_scores, count)
	shown = { step_lo = v[2], step_hi = v[2], digits = n, top1 = top1, consistency = consistency }
end

-- A value that does not exist yet shows as a dash, as a table cell without a value does.
local function accuracy_line(label: string, value: number): string
	if value < 0 then
		return label .. ": —"
	end
	return string.format("%s: %.1f%%", label, value * 100)
end

-- The standard progress bar with the real fraction and one line with the counts.
local function progress(done: number, total: number, unit: string): ()
	ui.progress_bar(if total > 0 then done / total else 0.0)
	ui.text_muted(string.format("Scanning %d of %d %s", done, total, unit))
end

return {
	draw = function(ctx: UiContext): ()
		-- The probe pages and the labels come from the bound sources, once.
		local labels = sources.tensor("labels")
		local ready = labels ~= nil and not labels.truncated
		for page = 0, 7 do
			if not bank[page + 1] then
				local data = sources.tensor("images_" .. page)
				if data and not data.truncated then
					bank[page + 1] = data
				end
			end
			if not bank[page + 1] then
				ready = false
			end
		end
		if not ready or not labels then
			ui.text("Probe Data")
			ui.text_muted("Start the MNIST run to load test digits.")
			return
		end
		local count = math.min(#bank * PAGE_DIGITS, #labels.values)
		local cur = cursor.get()
		local model_step = if cur.live then math.max(ctx.step or -1, cur.latest) else cur.latest
		if count ~= last_digits then
			last_digits, scan, shown, pending, rescan_wanted = count, nil, nil, nil, false
		end
		scan_update(ctx.dt, count, model_step, not ctx.can_evaluate)
		if shown == nil and not ctx.can_evaluate then
			take_stored_scan(count)
		end
		-- The size of the probe set and the digits of the shown scan, for checks that the whole scan completed.
		local held_scan = shown
		state.set("sr_scan_total", count)
		state.set("sr_scan_digits", if held_scan then held_scan.digits else 0)
		-- The steps of the shown scan, the same numbers as its label.
		state.set("sr_scan_step_lo", if held_scan then held_scan.step_lo else -1)
		state.set("sr_scan_step_hi", if held_scan then held_scan.step_hi else -1)

		local digit = state_typed.int("probe_digit", 0)
		-- The true class comes from the labels, and the scores, the wrong count and the worst point only when the
		-- landscape published them for this digit, so that no value of another digit shows after a change.
		local label_value = labels.values[digit + 1]
		local label = if label_value ~= nil and label_value == label_value then math.floor(label_value + 0.5) else 0
		local scored = state_typed.int("sr_digit", -1) == digit
		local wrong = if scored then state_typed.int("sr_wrong", -1) else -1
		local _, panel_h = ui.avail_size()
		-- A small panel keeps the three areas inside it: the head and the tail take what they need, and the
		-- probabilities take what is left, which may be nothing. The tail holds 14 rows: two for this digit, five
		-- for the accuracy, three for the shift scan, two notes, the citation and Rescan.
		local head_h = math.min(1, (theme.row_height * 3 + theme.space_2) / panel_h)
		local tail_h = math.min(1 - head_h, (theme.row_height * 14 + theme.space_2 * 2) / panel_h)
		local gap = theme.space_2 / panel_h
		ui.area("transform", 0, 0, 1, head_h, function()
			ui.text(string.format("Probe %d  /  True Class %d", digit, label))
			ui.text(string.format("dx %+.1f  dy %+.1f  angle %+d", state_typed.number("sr_dx", 0.0), state_typed.number("sr_dy", 0.0), state_typed.int("sr_angle", 0)))
			if scored then
				ui.text_muted(string.format("Predicted %d  loss %.2f", state_typed.int("sr_pred", 0), state_typed.number("sr_loss", 0.0)))
			else
				ui.text_muted("Predicted —  loss —")
			end
		end)
		ui.area("probabilities", 0, head_h, 1, math.max(0, 1 - head_h - tail_h - gap), function()
			if not scored then
				-- The scores of this digit come with its landscape: the same progress as the landscape panel.
				if ctx.can_evaluate then
					progress(state_typed.int("sr_land_done", 0), state_typed.int("sr_land_total", 0), "up-down shifts")
				end
				return
			end
			local p: { number } = {}
			for c = 0, 9 do
				local value = state_typed.number("sr_score_" .. c, -1)
				if value >= 0 then
					table.insert(p, value)
				end
			end
			local w, h = ui.avail_size()
			canvas.begin("scores", w, h)
			class_bars.draw(0, 0, w, h, p, { orientation = "vertical", index_base = 0, true_class = label })
			canvas.finish()
		end)
		ui.area("measures", 0, 1 - tail_h, 1, tail_h, function()
			if wrong >= 0 then
				ui.text(string.format("Wrong grid points: %d of 775", wrong))
				ui.text_muted(string.format("Worst point: dx %+.1f  dy %+.1f  angle %+d", state_typed.number("sr_worst_dx", 0.0), state_typed.number("sr_worst_dy", 0.0), state_typed.int("sr_worst_angle", 0)))
			else
				ui.text("Wrong grid points: —")
				ui.text_muted("Worst point: —")
			end
			local step = state_typed.int("sr_acc_step", -1)
			ui.text(if step >= 0 then string.format("512 digits at step %d", step) else "512 digits")
			ui.text(accuracy_line("Natural", state_typed.number("sr_acc_natural", -1)))
			ui.text(accuracy_line("Random", state_typed.number("sr_acc_random", -1)))
			ui.text(accuracy_line("Worst of 10", state_typed.number("sr_acc_worst", -1)))
			local grid = state_typed.number("sr_acc_grid", -1)
			if grid >= 0 then
				ui.text(string.format("Grid: %.1f%%  (%d of %d digits wrong at some point)", grid * 100, math.floor((1 - grid) * last_digits + 0.5), last_digits))
			else
				ui.text(accuracy_line("Grid", -1))
			end
			local held = shown
			local building = scan
			if held then
				ui.text(string.format("Top-1 Change: %.1f%%", held.top1 * 100))
				ui.text(string.format("Consistency: %.1f%%", held.consistency * 100))
				local label_text = if held.step_lo == held.step_hi then string.format("Shifts scanned at step %d.", held.step_hi) else string.format("Shifts scanned at steps %d to %d.", held.step_lo, held.step_hi)
				ui.text_muted(label_text)
			elseif not ctx.can_evaluate then
				ui.text_muted("Read-only view: model evaluation is unavailable.")
			else
				-- The first scan of the one-pixel shifts: its real progress in whole digits.
				progress(if building then math.floor(building.done / 9) else 0, count, "digits")
			end
			ui.text_muted("Change: center to one pixel down.")
			ui.text_muted("Consistency: all 81 shift pairs.")
			ui.text_muted("Azulay & Weiss (JMLR 2019); Zhang (ICML 2019)")
			if ui.small_button("Rescan") then
				rescan_wanted = true
			end
		end)
	end,
}
