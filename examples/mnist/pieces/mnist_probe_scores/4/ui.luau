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
-- The grid pass measures grid accuracy (Engstrom and others, Section 3): a digit counts as right only when it is
-- right at every one of the 775 grid points of Section 5 (5 left-right shifts and 5 up-down shifts of at most 3
-- pixels, 31 angles of at most 30 degrees, equally spaced). It sends one scores request for each digit, with the
-- affine expansion of the grid, on its own key (grid). It runs only while the run is paused or finished
-- (ctx.run_state), because only then does one model state answer every request, and a change of the run state or of
-- the step drops it. Its newest result goes to the states sr_grid_step and sr_grid_value, which the chart marks.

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
local last_run_state: string? = nil
local detached = false -- a run was attached and is gone (run state nil after it was not)
local next_tag = math.random(1, TAG_MAX)
local rescan_wanted = false
local normalized_digits: { [number]: buffer } = {}
local fill_image: buffer? = nil
local last_digits = 0

local FILL = (0.0 - MEAN) / STD -- a black pixel in the normalized input of the model
local GRID_SHIFTS: { number } = { -3.0, -1.5, 0.0, 1.5, 3.0 }
local GRID_ANGLES: { number } = {}
for k = 0, 30 do
	table.insert(GRID_ANGLES, -30 + 2 * k)
end
local GRID_ROWS = 1 + #GRID_SHIFTS * #GRID_SHIFTS * #GRID_ANGLES -- the natural digit, then the 775 grid points
type GridPass = { step: number, digit: number, right: number, tag: number, generation: number, reply_step: number }
local grid_pass: GridPass? = nil
local grid_step, grid_value = -1, -1.0 -- the newest complete pass: the step of its replies and its accuracy
local grid_done_step = -1 -- the model step at which that pass started
local grid_published = false -- true from the first complete pass on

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
local function scan_update(count: number, model_step: number, viewer_only: boolean): ()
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

-- One request of the grid pass: the digit of the pass with the affine expansion of the grid. The request gets its
-- own copy of the cached digit.
local function grid_send(pass: GridPass): ()
	local image = normalized_digit(pass.digit)
	if not image then
		return
	end
	local request = buffer.create(784 * 4)
	buffer.copy(request, 0, image, 0, 784 * 4)
	local reply = sources.tensor("grid_reply")
	pass.generation = if reply then reply.generation or 0 else 0
	pass.tag = next_tag
	next_tag = if next_tag >= TAG_MAX then 1 else next_tag + 1
	cmd.run("run.eval", {
		shape = { 1, 1, 28, 28 },
		values = request,
		reply = "scores",
		key = "grid",
		tag = pass.tag,
		expand = { affine = { dx = GRID_SHIFTS, dy = GRID_SHIFTS, angles = GRID_ANGLES, fill = FILL } },
	})
end

-- Takes the reply of the digit in flight when its tag, shape and values are right: the digit is right when every
-- grid point (every row after the natural digit) predicts its label.
local function grid_receive(pass: GridPass, labels: TensorData): boolean
	local t = sources.tensor("grid_reply")
	if t == nil or t.truncated or (t.generation or 0) <= pass.generation then
		return false
	end
	local v = t.values
	if #t.shape ~= 2 or t.shape[1] ~= GRID_ROWS or t.shape[2] ~= REPLY_COLS or #v ~= GRID_ROWS * REPLY_COLS or v[1] ~= pass.tag then
		return false
	end
	for k = 1, #v do
		local x = v[k]
		if x ~= x or x == math.huge or x == -math.huge then
			return false
		end
	end
	-- A pass must contain replies from one actual model step. Discard a mixed pass and start again.
	for row = 1, GRID_ROWS - 1 do
		if v[row * REPLY_COLS + 1] ~= pass.tag or v[row * REPLY_COLS + 2] ~= v[2] then
			pass.step = -1
			return false
		end
	end
	if pass.digit > 0 and v[2] ~= pass.reply_step then
		pass.step = -1
		return false
	end
	local label = math.floor((labels.values[pass.digit + 1] or -1) + 0.5)
	local right = true
	for row = 1, GRID_ROWS - 1 do
		local base = row * REPLY_COLS + 2
		local best = 0
		for c = 1, 9 do
			if v[base + c + 1] > v[base + best + 1] then
				best = c
			end
		end
		if best ~= label then
			right = false
			break
		end
	end
	if right then
		pass.right += 1
	end
	pass.reply_step = v[2]
	pass.digit += 1
	return true
end

-- The grid pass of the present step while the run is paused or finished; nothing in any other run state.
local function grid_update(run_state: string?, can_evaluate: boolean, count: number, model_step: number, labels: TensorData): ()
	if not can_evaluate or (run_state ~= "paused" and run_state ~= "finished") then
		grid_pass = nil
		return
	end
	local pass = grid_pass
	if pass ~= nil and pass.step ~= model_step then
		grid_pass = nil
		pass = nil
	end
	if pass == nil then
		if grid_done_step == model_step then
			return
		end
		local fresh: GridPass = { step = model_step, digit = 0, right = 0, tag = 0, generation = 0, reply_step = model_step }
		grid_pass = fresh
		grid_send(fresh)
		return
	end
	if grid_receive(pass, labels) then
		if pass.digit >= count then
			grid_step, grid_value, grid_done_step = pass.reply_step, pass.right / count, pass.step
			grid_pass = nil
			grid_published = true
		else
			grid_send(pass)
		end
	end
end

-- A value that does not exist yet shows as a dash, as a table cell without a value does.
-- The text bands scroll when a small panel is shorter than their rows, so that no line is cut off.
local SCROLL: AreaOpts = { scroll = true }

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
		-- A request gets no reply when the run detaches (run state nil) or a new run starts (run state none, before
		-- its first step). Those facts end the scan in flight, as a front end of the Jupyter kernel protocol drops
		-- its pending requests when the kernel restarts. A new run is also a new input, so its measures go too. No
		-- request is sent again because of time alone.
		local run_state = ctx.run_state
		if run_state ~= last_run_state then
			if run_state == nil or run_state == "none" then
				scan, pending = nil, nil
			end
			if run_state == nil and last_run_state ~= nil then
				detached = true
			elseif run_state ~= nil then
				detached = false
			end
			if run_state == "none" then
				shown = nil
				grid_step, grid_value, grid_done_step = -1, -1.0, -1
			end
			last_run_state = run_state
		end
		-- After a run detaches nothing can answer, so nothing is sent until a run attaches again. A host that
		-- evaluates with no run at all never had a run state and sends as usual.
		scan_update(count, model_step, not ctx.can_evaluate or detached)
		grid_update(ctx.run_state, ctx.can_evaluate, count, cur.latest, labels)
		-- From the first complete pass on, every frame writes the newest result (or -1 after a new run), so that a
		-- frame whose writes the host drops while it holds the panel loses nothing. Before it, nothing is written.
		if grid_published then
			state.set("sr_grid_step", grid_step)
			state.set("sr_grid_value", grid_value)
		end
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
		-- Keep the last complete digit scores and measures on screen while a new digit or step recomputes.
		local label_value = labels.values[digit + 1]
		local label = if label_value ~= nil and label_value == label_value then math.floor(label_value + 0.5) else 0
		local sr_digit = state_typed.int("sr_digit", -1)
		local has_scores = sr_digit >= 0
		local same_digit = sr_digit == digit
		local land_done = state_typed.int("sr_land_done", 0)
		local land_total = state_typed.int("sr_land_total", 13)
		local land_busy = ctx.can_evaluate and not detached and (not same_digit or (land_total > 0 and land_done < land_total))
		local wrong = if has_scores then state_typed.int("sr_wrong", -1) else -1
		local _, panel_h = ui.avail_size()
		-- The layout of the sketch and the old panel: the probe line and the class bars at the top, then three groups
		-- with a muted heading each in two columns. "This Digit" and "All 512 Digits" share the first band (six
		-- rows and the grid's second row), "Shift Measures" fills the second band (five rows).
		-- Leave enough room for the bars and their class labels. The text bands scroll when they have less room.
		local row = theme.row_height
		panel_h = math.max(1, panel_h)
		local head_h = math.min(1, (row + theme.space_2) / panel_h)
		local _, label_h = canvas.text_size("0", { mono = true, size = theme.small_size })
		local bars_min = (row + label_h + theme.space_1 + 2 * theme.space_2) / panel_h
		local band1_wanted = row * 7 + theme.space_1
		local band2_wanted = row * 5 + theme.space_1
		local bands_h = math.clamp(1 - head_h - bars_min, 0, (band1_wanted + band2_wanted) / panel_h)
		local band1_h = bands_h * band1_wanted / (band1_wanted + band2_wanted)
		local band2_h = bands_h - band1_h
		local bars_h = math.max(0, 1 - head_h - band1_h - band2_h)
		local band1_y = head_h + bars_h
		local band2_y = band1_y + band1_h
		ui.area("probe", 0, 0, 1, head_h, function()
			local base_probe = string.format("Probe %d  /  True Class %d", digit, label)
			if has_scores and not same_digit then
				local with_prior = string.format("%s  (prior #%d)", base_probe, sr_digit)
				local aw_probe = ui.avail_size()
				ui.text(if ui.text_width(with_prior) <= aw_probe then with_prior else base_probe)
			else
				ui.text(base_probe)
			end
		end)
		ui.area("probabilities", 0, head_h, 1, bars_h, function()
			local p: { number } = {}
			if has_scores then
				for c = 0, 9 do
					local value = state_typed.number("sr_score_" .. c, -1)
					if value >= 0 then
						table.insert(p, value)
					end
				end
			end
			if #p < 10 then
				-- Before the first complete digit scores exist, show the initial scan progress bar.
				if ctx.can_evaluate then
					progress(land_done, land_total, "up-down shifts")
				end
				return
			end
			local w, h = ui.avail_size()
			if w <= 0 or h <= 0 then
				return
			end
			canvas.begin("scores", w, h)
			if land_busy and w > 0 and h > theme.space_2 then
				local bar_h = theme.rule_width * 2
				local eff_done = if not same_digit and land_done >= land_total
					then 0
					else math.clamp(land_done, 0, math.max(0, land_total))
				local frac = if land_total > 0 then eff_done / land_total else 0
				local fill_w = math.min(w, math.max(w * frac, theme.space_3))
				canvas.rect_filled(0, 0, w, bar_h, theme.plate)
				canvas.rect_filled(0, 0, fill_w, bar_h, theme.status_wait)
				local top_off = bar_h + theme.space_1
				class_bars.draw(0, top_off, w, math.max(1, h - top_off), p, {
					orientation = "vertical",
					index_base = 0,
					true_class = state_typed.int("sr_true", label),
					retained = not same_digit,
				})
			else
				class_bars.draw(0, 0, w, h, p, {
					orientation = "vertical",
					index_base = 0,
					true_class = if same_digit then label else state_typed.int("sr_true", label),
					retained = not same_digit,
				})
			end
			canvas.finish()
		end)
		ui.area("this_digit", 0, band1_y, 0.5, band1_h, SCROLL, function()
			ui.text_muted("This Digit")
			ui.text(string.format("dx %+.1f  dy %+.1f  angle %+d", state_typed.number("sr_dx", 0.0), state_typed.number("sr_dy", 0.0), state_typed.int("sr_angle", 0)))
			if has_scores then
				ui.text(string.format("Predicted %d  loss %.2f", state_typed.int("sr_pred", 0), state_typed.number("sr_loss", 0.0)))
			else
				ui.text("Predicted —  loss —")
			end
			if wrong >= 0 then
				ui.text(string.format("Wrong grid points: %d of 775", wrong))
				ui.text(string.format("Worst point: dx %+.1f dy %+.1f angle %+d", state_typed.number("sr_worst_dx", 0.0), state_typed.number("sr_worst_dy", 0.0), state_typed.int("sr_worst_angle", 0)))
			else
				ui.text("Wrong grid points: —")
				ui.text("Worst point: —")
			end
		end)
		ui.area("all_digits", 0.5, band1_y, 0.5, band1_h, SCROLL, function()
			ui.text_muted("All 512 Digits")
			local step = state_typed.int("sr_acc_step", -1)
			ui.text(if step >= 0 then string.format("At step %d", step) else "At step —")
			ui.text(accuracy_line("Natural", state_typed.number("sr_acc_natural", -1)))
			ui.text(accuracy_line("Random", state_typed.number("sr_acc_random", -1)))
			ui.text(accuracy_line("Worst of 10", state_typed.number("sr_acc_worst", -1)))
			-- The grid takes two rows in every state, so that nothing moves when its pass starts or ends.
			local grid: number
			local shown_grid_step: number
			if grid_value >= 0 and grid_step >= 0 then
				grid = if not cur.has_history or cur.step >= grid_step then grid_value else -1
				shown_grid_step = grid_step
			else
				grid = state_typed.number("sr_acc_grid", -1)
				shown_grid_step = state_typed.int("sr_grid_step", -1)
			end
			local shown_grid_digits = if last_digits > 0 then last_digits else count
			local running_grid = grid_pass
			if grid >= 0 then
				ui.text(if shown_grid_step >= 0
					then string.format("Grid: %.1f%% at step %d", grid * 100, shown_grid_step)
					else string.format("Grid: %.1f%%", grid * 100))
				if running_grid ~= nil then
					ui.text_muted(string.format("Updating: %d of %d digits", running_grid.digit, count))
				else
					ui.text_muted(string.format("%d of %d digits wrong at some point", math.floor((1 - grid) * shown_grid_digits + 0.5), shown_grid_digits))
				end
			elseif running_grid ~= nil then
				-- The first grid pass before any complete grid accuracy exists: its real progress in whole digits.
				progress(running_grid.digit, count, "digits on the grid")
			else
				-- Before the first pass the grid's second row says when the value comes.
				ui.text(accuracy_line("Grid", -1))
				ui.text_muted("Measured when the run pauses or ends.")
			end
		end)
		ui.area("shift_left", 0, band2_y, 0.5, band2_h, SCROLL, function()
			ui.text_muted("Shift Measures")
			local held = shown
			local building = scan
			if held then
				ui.text(string.format("Top-1 Change: %.1f%%", held.top1 * 100))
				ui.text(string.format("Consistency: %.1f%%", held.consistency * 100))
				local label_text = if held.step_lo == held.step_hi then string.format("Shifts scanned at step %d.", held.step_hi) else string.format("Shifts scanned at steps %d to %d.", held.step_lo, held.step_hi)
				if building ~= nil and ctx.can_evaluate then
					label_text = string.format("%s (%d/%d)", label_text, math.floor(building.done / 9), count)
				end
				ui.text_muted(label_text)
			elseif not ctx.can_evaluate then
				ui.text_muted("Read-only view: model evaluation is unavailable.")
			else
				-- The first scan of the one-pixel shifts: its real progress in whole digits.
				progress(if building then math.floor(building.done / 9) else 0, count, "digits")
			end
		end)
		ui.area("shift_right", 0.5, band2_y, 0.5, band2_h, SCROLL, function()
			ui.text_muted("Change: center to one pixel down.")
			ui.text_muted("Consistency: all 81 shift pairs.")
			ui.text_muted("Azulay & Weiss (JMLR 2019);")
			ui.text_muted("Zhang (ICML 2019)")
			if ui.small_button("Rescan") then
				rescan_wanted = true
			end
		end)
	end,
}
