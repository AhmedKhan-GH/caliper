--!strict

-- Spatial Robustness: how far a digit can turn and shift before the network gets it wrong.
-- Source: Engstrom, Tran, Tsipras, Schmidt and Madry, "Exploring the Landscape of Spatial Robustness",
-- ICML 2019, arXiv:1712.02779. Section 5 (Attack Space) gives the MNIST grid: rotations of at most 30
-- degrees, translations of 3 pixels in each direction, zero fill, and 5 values for each translation and 31
-- for the rotation, equally spaced, which makes 775 transformed images. Section 6 and Figure 2 give the
-- cross-entropy loss over rotation and translation. The paper does not give the resampling, thus the
-- run follows the reference code (MadryLab/adversarial_spatial, commit a1c9e36, resnet.py lines 40 to 49)
-- in expand.affine. The natural digit is a separate row, not a grid point.
--
-- The shift axis has a step of half a pixel, from -3 to +3 (13 values). Half a pixel is the largest step that
-- holds both the grid of the paper (-3, -1.5, 0, +1.5, +3) and the one-pixel shifts (-1, 0, +1) of the
-- measures of Azulay and Weiss. The landscape and the digit are one linked view.

local MEAN, STD = 0.1307, 0.3081
local FILL = (0.0 - MEAN) / STD -- a black pixel in the normalized input of the model
local SHIFT_STEP = 0.5
local SHIFT_COUNT = 13 -- from -3 to +3 pixels
local ANGLE_MAX = 30
local ANGLE_STEP = 2
local ANGLE_COUNT = 31
local CLASSES = 10
local REPLY_COLS = 12 -- the tag, the model step, then 10 log-probabilities
-- Rows of one scores reply, registry/limits.toml eval_reply_rows_max. A piece cannot read the registry, thus the
-- registry lists this line as a copy of the limit and checks that the two stay equal.
local REPLY_ROWS_MAX = 4096
-- The columns of the grid of the paper among the 13 shifts: -3, -1.5, 0, +1.5, +3 pixels.
local PAPER_SHIFTS: { number } = { 0, 3, 6, 9, 12 }
local PAPER_GRID_POINTS = 5 * 5 * ANGLE_COUNT -- 775
-- The one-pixel shifts of the old probe are the shifts -1, 0 and +1 pixels, the indices 4, 6 and 8 of the 13 shifts.
local ONE_PIXEL: { number } = { 4, 6, 8 }
local ANGLE_ZERO = 15 -- the index of 0 degrees
local RING_HANDLE_R = 7 -- the radius of the ring's handle
local COS_MAX = math.cos(math.rad(ANGLE_MAX))
local SIN_MAX = math.sin(math.rad(ANGLE_MAX))
local TAG_MAX = 16777215
local MAX_DIGITS = 512
local PAGE_DIGITS = 64
local COLOR_ITEMS: { string } = { "Loss", "True-Class P", "Top Class" }
-- The hint of the sketch and the key of the landscape's marks, under the digit. Each mark has one color, and the
-- colors tie the marks to the chart: the shown transform is the only bronze (accent) mark, a wrong random draw of
-- worst-of-10 takes the teal of the chart's Random series, and the worst grid point the color of its Grid series.
local HINT = "drag: shift   ring: rotate"
local KEY: { string } = {
	"right draw (any dy)",
	"wrong draw (any dy)",
	"kept draw",
	"worst grid point",
	"wrong-cell boundary",
	"one-pixel shift",
	"shown transform",
}
local DRAW_WRONG_SERIES = 2 -- theme.series_color index of the chart's Random series
local GRID_SERIES = 4 -- theme.series_color index of the chart's Grid mark
local DRAW_COUNT = 10 -- worst-of-10 of the paper: ten uniform draws for each digit
local DRAW_COLS = 5 -- dx, dy, angle, loss and the wrong flag for each draw, as the demo script publishes them
local DRAWS_WIDTH = DRAW_COUNT * DRAW_COLS

local SHIFTS: { number } = {}
for k = 0, SHIFT_COUNT - 1 do
	table.insert(SHIFTS, -3.0 + k * SHIFT_STEP)
end
local ANGLES: { number } = {}
for k = 0, ANGLE_COUNT - 1 do
	table.insert(ANGLES, -ANGLE_MAX + k * ANGLE_STEP)
end

type Chunk = { first: number, last: number } -- the shift indices (0 based) of the up-down values in one request
type Job = {
	digit: number,
	label: number,
	image: { number },
	chunk: number,
	tag: number,
	generation: number,
	waiting: boolean,
	loss: { number },
	ptrue: { number },
	probs: { number }, -- all ten class probabilities for each cell, cell * 10 + class + 1
	pred: { number },
	step_lo: number,
	step_hi: number,
	sent_latest: number,
}
type Frame = {
	digit: number,
	label: number,
	image: { number },
	loss: { number },
	ptrue: { number },
	probs: { number },
	pred: { number },
	loss_max: number,
	wrong_total: number, -- the wrong grid points of the 775 of the paper
	worst: number, -- the index (dxi, dyi, ai flattened) of the worst grid point of the 775
	strip: { number }, -- the worst loss for each up-down shift
	step_lo: number,
	step_hi: number,
}

-- Module state.
local job: Job? = nil
local frame_shown: Frame? = nil
local next_tag = math.random(1, TAG_MAX)
local last_latest_sent = -1
local last_run_state: string? = nil
local detached = false -- a run was attached and is gone (run state nil after it was not)

local pages: { TensorData } = {}
local image_digit = -1
local image_values: { number } = table.create(784, 0.0)

local shown_key = ""
local shown_values: { number } = table.create(784, 0.0)
local shown_tensor: TensorData = { shape = { 28, 28 }, dtype = "f32", values = shown_values }

local grab = ""

type Draw = { dx: number, dy: number, angle: number, loss: number, wrong: boolean }
local draws_key = ""
local draws_step = -1
local draws_shown: { Draw } = {}
local draws_worst = 0

local function clamp(v: number, lo: number, hi: number): number
	return math.max(lo, math.min(hi, v))
end

local function shift_index(v: number): number
	return clamp(math.floor((v + 3.0) / SHIFT_STEP + 0.5), 0, SHIFT_COUNT - 1)
end

local function angle_index(a: number): number
	return clamp(math.floor((a + ANGLE_MAX) / ANGLE_STEP + 0.5), 0, ANGLE_COUNT - 1)
end

-- The index of one grid point in the cached arrays: dx outer, dy middle and the angle inner.
local function cell(dxi: number, dyi: number, ai: number): number
	return (dxi * SHIFT_COUNT + dyi) * ANGLE_COUNT + ai + 1
end

-- The requests: the up-down values go in groups, and each request holds the natural digit and the product of the
-- 13 left-right shifts, the group, and the 31 angles. Whole up-down values stay in one request, thus the number of
-- requests follows from the largest scores reply, and one request gives one model step.
local function plan_chunks(): { Chunk }
	local rows = SHIFT_COUNT * SHIFT_COUNT * ANGLE_COUNT + 1
	local requests = math.max(1, math.ceil(rows / REPLY_ROWS_MAX))
	local per = math.ceil(SHIFT_COUNT / requests)
	local chunks: { Chunk } = {}
	local first = 0
	while first < SHIFT_COUNT do
		local last = math.min(first + per, SHIFT_COUNT) - 1
		table.insert(chunks, { first = first, last = last })
		first = last + 1
	end
	return chunks
end
local CHUNKS = plan_chunks()

-- Draws the digit as the affine expansion of the run builds it, with the order of the reference code of the
-- paper: the digit is padded by half its size on each side, rotated about its center with bilinear samples,
-- translated with a second bilinear resample, and cropped to the center, with zero fill. Positive angles turn
-- counterclockwise as displayed, and positive shifts move the digit right and down.
local PAD = 14
local CANVAS = 28 + 2 * PAD
local canvas_values: { number } = table.create(CANVAS * CANVAS, 0.0)
local turned_values: { number } = table.create(CANVAS * CANVAS, 0.0)

local function sample(src: { number }, ix: number, iy: number): number
	local x0 = math.floor(ix)
	local y0 = math.floor(iy)
	local fx = ix - x0
	local fy = iy - y0
	local function pixel(x: number, y: number): number
		if x < 0 or x >= CANVAS or y < 0 or y >= CANVAS then
			return 0.0
		end
		return src[y * CANVAS + x + 1]
	end
	return pixel(x0, y0) * (1 - fx) * (1 - fy)
		+ pixel(x0 + 1, y0) * fx * (1 - fy)
		+ pixel(x0, y0 + 1) * (1 - fx) * fy
		+ pixel(x0 + 1, y0 + 1) * fx * fy
end

local function transform_image(src: { number }, dx: number, dy: number, degrees: number, out: { number }): ()
	local rad = math.rad(degrees)
	local c = math.cos(rad)
	local s = math.sin(rad)
	local mid = (CANVAS - 1) / 2
	for y = 0, CANVAS - 1 do
		for x = 0, CANVAS - 1 do
			local inside = x >= PAD and x < PAD + 28 and y >= PAD and y < PAD + 28
			canvas_values[y * CANVAS + x + 1] = if inside then (src[(y - PAD) * 28 + (x - PAD) + 1] or 0.0) else 0.0
		end
	end
	for y = 0, CANVAS - 1 do
		for x = 0, CANVAS - 1 do
			local u = x - mid
			local v = y - mid
			turned_values[y * CANVAS + x + 1] = sample(canvas_values, c * u - s * v + mid, s * u + c * v + mid)
		end
	end
	for oy = 0, 27 do
		for ox = 0, 27 do
			out[oy * 28 + ox + 1] = sample(turned_values, ox + PAD - dx, oy + PAD - dy)
		end
	end
end

-- Takes the image of the selected digit from the bound probe pages: eight pages of 64 digits, 784 values each.
local function load_image(sel: number): ()
	if sel == image_digit then
		return
	end
	local index = math.floor(sel / PAGE_DIGITS) + 1
	if pages[index] == nil then
		local t = sources.tensor("images_" .. (index - 1))
		if t ~= nil and not t.truncated and #t.values >= PAGE_DIGITS * 784 then
			pages[index] = t
		end
	end
	local page = pages[index]
	if page == nil then
		return
	end
	local base = (sel % PAGE_DIGITS) * 784
	for k = 1, 784 do
		image_values[k] = page.values[base + k] or 0.0
	end
	image_digit = sel
end

local function label_of(digit: number): number?
	local t = sources.tensor("labels")
	if t == nil or #t.values < digit + 1 then
		return nil
	end
	local v = t.values[digit + 1]
	if v == nil or v ~= v or v < 0 or v > 9 then
		return nil
	end
	return math.floor(v + 0.5)
end

local function reply_generation(): number
	local t = sources.tensor("eval_reply")
	if t == nil then
		return 0
	end
	return t.generation or 0
end

-- The one place that sends a request of this panel. The key gives the panel its own request and its own reply
-- view beside the scan of Digit Probe.
local function send_chunk(current: Job): ()
	local chunk = CHUNKS[current.chunk]
	local request = buffer.create(784 * 4)
	for k = 1, 784 do
		buffer.writef32(request, (k - 1) * 4, (current.image[k] - MEAN) / STD)
	end
	local dy: { number } = {}
	for k = chunk.first, chunk.last do
		table.insert(dy, SHIFTS[k + 1])
	end
	current.tag = next_tag
	next_tag = if next_tag >= TAG_MAX then 1 else next_tag + 1
	current.generation = reply_generation()
	current.waiting = true
	cmd.run("run.eval", {
		shape = { 1, 1, 28, 28 },
		values = request,
		reply = "scores",
		key = "landscape",
		tag = current.tag,
		expand = { affine = { dx = SHIFTS, dy = dy, angles = ANGLES, fill = FILL } },
	})
end

-- Takes the reply of the request in flight when its tag, shape and values are right, and writes its rows into
-- the arrays of the job.
-- Writes the rows of one reply into the arrays of a job: the natural digit is row 0, then dx outer, the up-down
-- shifts from `first` (dy_count of them) in the middle, and the angle inner.
local function store_rows(current: Job, v: { number }, first: number, dy_count: number): ()
	for dxi = 0, SHIFT_COUNT - 1 do
		for local_dy = 0, dy_count - 1 do
			for ai = 0, ANGLE_COUNT - 1 do
				local row = 1 + (dxi * dy_count + local_dy) * ANGLE_COUNT + ai
				local base = row * REPLY_COLS + 2
				local best = 0
				for c = 1, CLASSES - 1 do
					if v[base + c + 1] > v[base + best + 1] then
						best = c
					end
				end
				local index = cell(dxi, first + local_dy, ai)
				current.pred[index] = best
				current.loss[index] = -v[base + current.label + 1]
				current.ptrue[index] = math.exp(v[base + current.label + 1])
				for c = 0, CLASSES - 1 do
					current.probs[(index - 1) * CLASSES + c + 1] = math.exp(v[base + c + 1])
				end
			end
		end
	end
	current.step_lo = math.min(current.step_lo, v[2])
	current.step_hi = math.max(current.step_hi, v[2])
end

-- True when the reply has the shape of `rows` rows of the scores reply and only finite values.
local function reply_fits(t: TensorData, rows: number): boolean
	local v = t.values
	if #t.shape ~= 2 or t.shape[1] ~= rows or t.shape[2] ~= REPLY_COLS or #v ~= rows * REPLY_COLS then
		return false
	end
	for k = 1, #v do
		local x = v[k]
		if x ~= x or x == math.huge or x == -math.huge then
			return false
		end
	end
	return true
end

-- Takes the reply of the request in flight when its tag, shape and values are right.
local function receive_chunk(current: Job): ()
	if not current.waiting then
		return
	end
	local t = sources.tensor("eval_reply")
	if t == nil or t.truncated or (t.generation or 0) <= current.generation then
		return
	end
	local chunk = CHUNKS[current.chunk]
	local dy_count = chunk.last - chunk.first + 1
	if not reply_fits(t, 1 + SHIFT_COUNT * dy_count * ANGLE_COUNT) or t.values[1] ~= current.tag then
		return
	end
	store_rows(current, t.values, chunk.first, dy_count)
	current.waiting = false
end

-- The transform that the attack keeps, by the update rule of perturb_grid in spatial_attack.py of Engstrom and
-- others, over transforms 0 to count - 1 in their order: a transform replaces the kept one when it is wrong and every
-- transform before it was right, or when its loss is above every loss so far and it is as right as all transforms so
-- far. A wrong transform thus wins over a right one. The result is -1 when none replaced the start, which is the
-- natural digit (the reference starts from a zero transform and a zero loss). The demo script keeps its worst-of-10
-- draw with the same rule (kept_transform in caliper/examples/mnist.py).
local function kept_index(count: number, loss_of: (number) -> number, wrong_of: (number) -> boolean): number
	local kept, max_loss, all_right = -1, 0.0, true
	for i = 0, count - 1 do
		local loss, right = loss_of(i), not wrong_of(i)
		if (loss > max_loss and right == all_right) or (not right and all_right) then
			kept = i
		end
		max_loss = math.max(max_loss, loss)
		all_right = all_right and right
	end
	return kept
end

-- Computed once when the last reply of a job is taken: the loss scale, the wrong grid points of the paper, the
-- worst grid point of the paper, and the worst loss for each up-down shift. The draw reads these values.
local function finish_job(current: Job): Frame
	local loss_max = 0.0
	local strip: { number } = table.create(SHIFT_COUNT, 0.0)
	for dxi = 0, SHIFT_COUNT - 1 do
		for dyi = 0, SHIFT_COUNT - 1 do
			for ai = 0, ANGLE_COUNT - 1 do
				local value = current.loss[cell(dxi, dyi, ai)]
				loss_max = math.max(loss_max, value)
				strip[dyi + 1] = math.max(strip[dyi + 1], value)
			end
		end
	end
	-- The 775 grid points in the order of the reference grid (product of the left-right shifts, the up-down shifts
	-- and the angles), so that the worst point is the one that its grid attack keeps.
	local grid: { number } = {}
	local wrong_total = 0
	for _, dxi in PAPER_SHIFTS do
		for _, dyi in PAPER_SHIFTS do
			for ai = 0, ANGLE_COUNT - 1 do
				local index = cell(dxi, dyi, ai)
				table.insert(grid, index)
				if current.pred[index] ~= current.label then
					wrong_total += 1
				end
			end
		end
	end
	local kept = kept_index(#grid, function(k: number): number
		return current.loss[grid[k + 1]]
	end, function(k: number): boolean
		return current.pred[grid[k + 1]] ~= current.label
	end)
	local worst = if kept >= 0 then grid[kept + 1] else cell(PAPER_SHIFTS[3], PAPER_SHIFTS[3], ANGLE_ZERO)
	return {
		digit = current.digit,
		label = current.label,
		image = current.image,
		loss = current.loss,
		ptrue = current.ptrue,
		probs = current.probs,
		pred = current.pred,
		loss_max = math.max(loss_max, 1e-6),
		wrong_total = wrong_total,
		worst = worst,
		strip = strip,
		step_lo = current.step_lo,
		step_hi = current.step_hi,
	}
end

local function new_job(digit: number, label: number, sent_latest: number): Job
	local copy: { number } = table.create(784, 0.0)
	for k = 1, 784 do
		copy[k] = image_values[k]
	end
	return {
		digit = digit,
		label = label,
		image = copy,
		chunk = 1,
		tag = 0,
		generation = 0,
		waiting = false,
		loss = table.create(SHIFT_COUNT * SHIFT_COUNT * ANGLE_COUNT, 0.0),
		ptrue = table.create(SHIFT_COUNT * SHIFT_COUNT * ANGLE_COUNT, 0.0),
		probs = table.create(SHIFT_COUNT * SHIFT_COUNT * ANGLE_COUNT * CLASSES, 0.0),
		pred = table.create(SHIFT_COUNT * SHIFT_COUNT * ANGLE_COUNT, 0),
		step_lo = math.huge,
		step_hi = -1,
		sent_latest = sent_latest,
	}
end

-- A stored result: a panel that cannot evaluate shows the reply that its source holds, when that reply is one
-- whole volume (the natural digit and the 13 by 13 by 31 transforms). It carries no tag, thus it belongs to the
-- digit on screen, and it is read once for each reply.
local stored_key = ""
local function take_stored(sel: number, label: number): Frame?
	local t = sources.tensor("eval_reply")
	if t == nil or t.truncated then
		return nil
	end
	local key = string.format("%d:%d", sel, t.generation or 0)
	if key == stored_key then
		return nil
	end
	stored_key = key
	if not reply_fits(t, 1 + SHIFT_COUNT * SHIFT_COUNT * ANGLE_COUNT) then
		return nil
	end
	local current = new_job(sel, label, -1)
	store_rows(current, t.values, 0, SHIFT_COUNT)
	return finish_job(current)
end

-- The flattened index of a cell back to its three parts.
local function parts(index: number): (number, number, number)
	local zero = index - 1
	local ai = zero % ANGLE_COUNT
	local rest = math.floor(zero / ANGLE_COUNT)
	return math.floor(rest / SHIFT_COUNT), rest % SHIFT_COUNT, ai
end

local function step_label(frame: Frame): string
	if frame.step_lo == frame.step_hi then
		return string.format("step %d", frame.step_hi)
	end
	return string.format("steps %d to %d", frame.step_lo, frame.step_hi)
end

-- The ten draws of the script for the digit at the step: read when the digit or the step changes, not every frame.
-- The kept draw of one digit in a draws tensor, 1 based, or 0 when the natural digit stays kept.
local function kept_draw(values: { number }, digit: number, stride: number): number
	local base = digit * stride
	return kept_index(DRAW_COUNT, function(k: number): number
		return values[base + k * DRAW_COLS + 4]
	end, function(k: number): boolean
		return values[base + k * DRAW_COLS + 5] > 0.5
	end) + 1
end

local function draws_fit(t: TensorData?): boolean
	return t ~= nil and #t.shape == 2 and (t.shape[2] == DRAWS_WIDTH or t.shape[2] == DRAWS_WIDTH + 1) and #t.values == t.shape[1] * t.shape[2]
end

-- The ten draws of the script for the digit at the step: read when the digit, the step or the draws change, not
-- every frame.
local function load_draws(sel: number, step: number): ()
	local t = sources.tensor("draws")
	local key = string.format("%d:%d:%d", sel, step, if t ~= nil then t.generation or 0 else -1)
	if key == draws_key then
		return
	end
	draws_key = key
	draws_shown = {}
	draws_worst = 0
	draws_step = -1
	if t == nil or not draws_fit(t) or #t.values < (sel + 1) * t.shape[2] then
		return
	end
	local stride = t.shape[2]
	if stride > DRAWS_WIDTH then
		local stamped = t.values[sel * stride + stride]
		if stamped == stamped and stamped >= 0 and stamped < math.huge then draws_step = stamped end
	end
	for k = 0, DRAW_COUNT - 1 do
		local base = sel * stride + k * DRAW_COLS
		local values = t.values
		if values[base + 1] == values[base + 1] then
			table.insert(draws_shown, { dx = values[base + 1], dy = values[base + 2], angle = values[base + 3], loss = values[base + 4], wrong = values[base + 5] > 0.5 })
		end
	end
	if #draws_shown == DRAW_COUNT then
		draws_worst = kept_draw(t.values, sel, stride)
	end
end

-- The next digit after this one whose worst-of-10 draw is wrong, or nil when there is none. The kept draw is wrong
-- exactly when one of the ten draws is wrong, because the reference rule keeps a wrong draw first.
local function next_fragile(sel: number): number?
	local t = sources.tensor("draws")
	if t == nil or not draws_fit(t) then
		return nil
	end
	local digits = math.min(t.shape[1], MAX_DIGITS)
	local stride = t.shape[2]
	for offset = 1, digits - 1 do
		local digit = (sel + offset) % digits
		local kept = kept_draw(t.values, digit, stride)
		if kept > 0 and t.values[digit * stride + (kept - 1) * DRAW_COLS + 5] > 0.5 then
			return digit
		end
	end
	return nil
end

return {
	draw = function(ctx: UiContext): ()
		local sel = state_typed.int("probe_digit", 0, 0, MAX_DIGITS - 1)
		local cur = cursor.get()
		-- The panel height before the controls, so that a widget drawn over the canvas finds the canvas origin.
		local _, panel_h = ui.avail_size()

		load_image(sel)
		-- Another test digit starts a new job while keeping the last complete frame on screen until the new
		-- complete volume arrives. Any in-flight job of the old digit ends so its reply is refused by its tag.
		local running: Job? = job
		if running ~= nil and running.digit ~= sel then
			job = nil
		end

		-- A request gets no reply when the run detaches (run state nil) or a new run starts (run state none, before
		-- its first step). Those facts end the job, as a front end of the Jupyter kernel protocol drops its pending
		-- requests when the kernel restarts; a new run is also a new input, so the frame of the old run goes too.
		-- No request is sent again because of time alone.
		-- After a run detaches (run state nil after it was not), nothing can answer, so nothing is sent until a run
		-- attaches again, and then the shown frame is refreshed on its model. A host that evaluates with no run at
		-- all (the offscreen check with an evaluation of its own) never had a run state and sends as usual.
		local run_state = ctx.run_state
		if run_state ~= last_run_state then
			if run_state == nil or run_state == "none" then
				job = nil
			end
			if run_state == nil and last_run_state ~= nil then
				detached = true
			elseif run_state ~= nil then
				if detached then
					last_latest_sent = -1
				end
				detached = false
			end
			if run_state == "none" then
				frame_shown = nil
				last_latest_sent = -1
			end
			last_run_state = run_state
		end
		local can_send = ctx.can_evaluate and not detached

		running = job
		if running ~= nil then
			receive_chunk(running)
			if not running.waiting and running.chunk >= #CHUNKS then
				frame_shown = finish_job(running)
				last_latest_sent = running.sent_latest
				job = nil
			end
		end

		local label = label_of(sel)
		-- Without evaluation the panel shows the stored result of its source, when it holds one.
		local current_shown = frame_shown
		if (current_shown == nil or current_shown.digit ~= sel) and not ctx.can_evaluate and image_digit == sel and label ~= nil then
			local stored = take_stored(sel, label)
			if stored ~= nil then
				frame_shown = stored
			end
		end

		-- From the first frame the digit, its ring and the controls draw, because they belong to the input; until
		-- the first complete frame of this digit the landscape area shows the progress of its job.
		local frame_for_controls = frame_shown

		local state_dx = shift_index(state_typed.number("sr_dx", 0.0, -3.0, 3.0))
		local state_dy = shift_index(state_typed.number("sr_dy", 0.0, -3.0, 3.0))
		local state_angle = angle_index(state_typed.number("sr_angle", 0.0, -ANGLE_MAX, ANGLE_MAX))
		local dx_index, dy_index, angle_index_now = state_dx, state_dy, state_angle
		local color_mode = state_typed.int("sr_color", 1, 1, #COLOR_ITEMS)

		-- A control whose effect needs a new evaluation is disabled when the panel cannot evaluate.
		local next_sel = sel
		ui.disabled(not ctx.can_evaluate, function()
			next_sel = ui.slider_int("Test Digit", sel, 0, MAX_DIGITS - 1)
		end)
		ui.row(function()
			local next_color, color_changed = ui.segmented("##sr_color", color_mode, COLOR_ITEMS)
			if color_changed then
				state.set("sr_color", next_color)
				color_mode = next_color
			end
			ui.disabled(not ctx.can_evaluate, function()
				-- The previous and the next test digit, as the sketch's "< >" beside the slider.
				if ui.small_button("<") then
					next_sel = (sel - 1) % MAX_DIGITS
				end
				if ui.small_button(">") then
					next_sel = (sel + 1) % MAX_DIGITS
				end
				if ui.small_button("Next Fragile") then
					local found = next_fragile(sel)
					if found ~= nil then
						next_sel = found
					end
				end
			end)
			if frame_for_controls ~= nil and ui.small_button("Worst") then
				local wx, wy, wa = parts(frame_for_controls.worst)
				dx_index, dy_index, angle_index_now = wx, wy, wa
			end
			if ui.small_button("Reset") then
				dx_index, dy_index, angle_index_now = 6, 6, ANGLE_ZERO
			end
		end)

		-- Apply a pointer selection before drawing or sending the next request, keeping frame_shown whole.
		if next_sel ~= sel then
			sel = next_sel
			state.set("probe_digit", sel)
			job = nil
			load_image(sel)
			label = label_of(sel)
		end
		running = job
		if running ~= nil and not running.waiting then
			if can_send then
				running.chunk += 1
				send_chunk(running)
			else
				job = nil
			end
		end
		-- One job is in flight. Refresh when the digit has no result, the selected digit changed, or the live cursor reaches a newer step.
		-- A held cursor retains the shown frame. A replacement digit uses the current model.
		local frame = frame_shown
		load_draws(if frame ~= nil then frame.digit else sel, ctx.step or cur.step)
		if job == nil and can_send and image_digit == sel and label ~= nil then
			if frame == nil or frame.digit ~= sel or (cur.live and cur.latest ~= last_latest_sent) then
				local fresh = new_job(sel, label, cur.latest)
				job = fresh
				send_chunk(fresh)
			end
		end

		local aw, ah = ui.avail_size()
		local pad = theme.pad
		local gap = theme.gap
		local _, th = canvas.text_size("Ag", true)
		local head_h = th * 2 + gap
		local top = head_h + gap
		-- No part has a minimum size: in a small panel every part shrinks, and nothing is drawn outside the panel.
		-- The left column holds the ring and the digit, then the hint and the key, which take their rows first; the
		-- digit takes the rest, as large as the room allows. Only a column too short for the text and a digit of one
		-- pixel for each of its 28 pixels drops the text.
		local body_h = math.max(0, ah - top)
		local lw = math.floor(aw * 0.36)
		-- The key takes two columns when the column holds two entries side by side, and one column otherwise.
		local entry_w = 0
		for _, name in KEY do
			entry_w = math.max(entry_w, canvas.text_size(name, false))
		end
		entry_w += 20 + gap -- the glyph, its space and the gap to the next column
		local key_cols = if lw - pad >= 2 * entry_w then 2 else 1
		local key_rows = math.ceil(#KEY / key_cols)
		local _, ui_th = canvas.text_size("Ag", false)
		local text_h = (key_rows + 1) * ui_th + gap
		-- The ring is the arc of the angle range over the digit, centred on the digit. Its radius puts the arc's ends,
		-- with the handle, one gap above the digit's top edge, so the digit, the arc and the handle take a block of
		-- RING_HANDLE_R + ring_r + s / 2 for a digit of side s, as wide as the digit or the arc's span with the handle.
		local function ring_for(side: number): number
			return (side / 2 + RING_HANDLE_R + gap) / COS_MAX
		end
		local function block_for(side: number): number
			return RING_HANDLE_R + ring_for(side) + side / 2
		end
		local show_text = body_h - text_h >= block_for(28)
		local digit_h = if show_text then body_h - text_h else body_h
		local col_w = math.max(0, lw - 2 * pad)
		local side_h = (digit_h - RING_HANDLE_R - (RING_HANDLE_R + gap) / COS_MAX) / (0.5 / COS_MAX + 0.5)
		local side_w = 2 * ((col_w / 2 - RING_HANDLE_R) * COS_MAX / SIN_MAX - RING_HANDLE_R - gap)
		local img_s = math.max(0, math.floor(math.min(side_h, side_w, col_w)))
		-- A column too small for the arc and its handle shows neither.
		local ring_shown = img_s > 0
		local ring_r = ring_for(img_s)
		local img_cx = lw / 2
		local img_cy = top + math.max(0, (digit_h - block_for(img_s)) / 2) + RING_HANDLE_R + ring_r
		local cell_px = img_s / 28

		local axis_w = canvas.text_size("-30", true) + 6
		local rx = lw + gap * 2
		local map_x = rx + axis_w
		local map_w = math.max(0, aw - map_x)
		local cell_w = map_w / SHIFT_COUNT
		local strip_h = th + 6
		local strip_y = ah - strip_h
		local scale_y = strip_y - gap - th
		local legend_y = scale_y - th -- the digits of the top class legend
		local map_y = top + th * 2 + 8
		local map_h = math.max(0, legend_y - gap - map_y)
		local cell_h = map_h / ANGLE_COUNT
		-- The map draws at any size it has, so that a small panel shows the whole view, smaller; its rows blend when
		-- the panel gives a row less than a pixel.
		local map_shown = map_w > 0 and map_h > 0

		local inp = canvas.begin("spatial_robustness", aw, ah)

		-- A press on the landscape or the strip sets the transform, and the grab stays until release.
		if inp.pressed and frame ~= nil and map_shown then
			if inp.x >= map_x and inp.x < map_x + map_w and inp.y >= map_y and inp.y < map_y + map_h then
				grab = "land"
			elseif inp.x >= map_x and inp.x < map_x + map_w and inp.y >= strip_y and inp.y < strip_y + strip_h then
				grab = "strip"
			else
				grab = ""
			end
		end
		if not inp.down then
			grab = ""
		end
		local next_dx, next_dy, next_angle = dx_index, dy_index, angle_index_now
		if grab == "land" then
			next_dx = clamp(math.floor((inp.x - map_x) / cell_w), 0, SHIFT_COUNT - 1)
			next_angle = clamp(ANGLE_COUNT - 1 - math.floor((inp.y - map_y) / cell_h), 0, ANGLE_COUNT - 1)
		elseif grab == "strip" then
			next_dy = clamp(math.floor((inp.x - map_x) / cell_w), 0, SHIFT_COUNT - 1)
		end

		-- A drag on the digit moves the shift in snaps of half a pixel. A digit too small for a pixel has no drag.
		if img_s >= 28 then
			canvas.push_transform()
			canvas.translate(img_cx, img_cy)
			canvas.scale(cell_px)
			local hx, hy, shift_drag = canvas.drag("shift", SHIFTS[next_dx + 1], SHIFTS[next_dy + 1], {
				radius = img_s * 0.4,
				min_x = -3.0,
				max_x = 3.0,
				min_y = -3.0,
				max_y = 3.0,
				snap_x = SHIFT_STEP,
				snap_y = SHIFT_STEP,
			})
			canvas.pop_transform()
			if shift_drag.changed then
				next_dx = shift_index(hx)
				next_dy = shift_index(hy)
			end
		end

		-- A drag on the ring sets the angle in snaps of 2 degrees, positive counterclockwise from the top.
		local rad = math.rad(ANGLES[next_angle + 1])
		if ring_shown then
			local gx, gy, ring_drag = canvas.drag("angle", img_cx - ring_r * math.sin(rad), img_cy - ring_r * math.cos(rad), {
				radius = 16,
			})
			if ring_drag.changed then
				next_angle = angle_index(math.deg(math.atan2(img_cx - gx, img_cy - gy)))
			end
		end

		if next_dx ~= state_dx or next_dy ~= state_dy or next_angle ~= state_angle then
			state.set("sr_dx", SHIFTS[next_dx + 1])
			state.set("sr_dy", SHIFTS[next_dy + 1])
			state.set("sr_angle", ANGLES[next_angle + 1])
		end
		dx_index, dy_index, angle_index_now = next_dx, next_dy, next_angle
		local dx, dy, angle = SHIFTS[dx_index + 1], SHIFTS[dy_index + 1], ANGLES[angle_index_now + 1]

		-- The digit as the cursor transform moves it, drawn with the rule of the request.
		local source_image = if image_digit == sel then image_values elseif frame ~= nil then frame.image else image_values
		local image_known = image_digit == sel or frame ~= nil
		local shown_img_digit = if image_digit == sel then sel elseif frame ~= nil then frame.digit else sel
		local key = string.format("%d:%s:%g:%g:%g", shown_img_digit, if image_known then "known" else "none", dx, dy, angle)
		if key ~= shown_key then
			transform_image(source_image, dx, dy, angle, shown_values)
			shown_key = key
		end

		local here = cell(dx_index, dy_index, angle_index_now)
		local same_digit = frame ~= nil and frame.digit == sel
		local wrong_here = frame ~= nil and same_digit and frame.pred[here] ~= frame.label
		-- Header.
		if frame ~= nil and same_digit then
			canvas.text(0, 0, string.format("Digit %d  label %d  wrong %d of %d grid points  %s", frame.digit, frame.label, frame.wrong_total, PAPER_GRID_POINTS, step_label(frame)), theme.text, true)
			local draw_label = if #draws_shown == 0 then "" elseif draws_step < 0 then "  draws: step unknown" elseif draws_step ~= frame.step_lo or draws_step ~= frame.step_hi then string.format("  draws: step %d", draws_step) else ""
			canvas.text(0, th + 2, string.format("dx %+.1f  dy %+.1f  angle %+d  loss %.2f  predicted %d%s%s", dx, dy, angle, frame.loss[here], frame.pred[here], if wrong_here then " (wrong)" else "", draw_label), theme.secondary, true)
		elseif frame ~= nil then
			local base_head = if label ~= nil then string.format("Digit %d  label %d", sel, label) else string.format("Digit %d", sel)
			local full_head = string.format("%s  (map: digit %d, wrong %d of %d, %s)", base_head, frame.digit, frame.wrong_total, PAPER_GRID_POINTS, step_label(frame))
			local mid_head = string.format("%s  (map: #%d, %s)", base_head, frame.digit, step_label(frame))
			local chosen_head = if canvas.text_size(full_head, true) <= aw then full_head elseif canvas.text_size(mid_head, true) <= aw then mid_head else base_head
			canvas.text(0, 0, chosen_head, theme.text, true)
			local base_sub = string.format("dx %+.1f  dy %+.1f  angle %+d", dx, dy, angle)
			local full_sub = string.format("%s  (map loss %.2f  predicted %d)", base_sub, frame.loss[here], frame.pred[here])
			canvas.text(0, th + 2, if canvas.text_size(full_sub, true) <= aw then full_sub else base_sub, theme.secondary, true)
		else
			canvas.text(0, 0, if label ~= nil then string.format("Digit %d  label %d", sel, label) else string.format("Digit %d", sel), theme.text, true)
			canvas.text(0, th + 2, string.format("dx %+.1f  dy %+.1f  angle %+d", dx, dy, angle), theme.secondary, true)
		end

		-- The digit with its rotation ring.
		local ring_color = theme.with_alpha(theme.secondary, 150)
		if ring_shown then
			local previous_x, previous_y = 0.0, 0.0
			for k = -ANGLE_MAX, ANGLE_MAX do
				local r = math.rad(k)
				local px = img_cx - ring_r * math.sin(r)
				local py = img_cy - ring_r * math.cos(r)
				if k > -ANGLE_MAX then
					canvas.line(previous_x, previous_y, px, py, ring_color, 1.5)
				end
				previous_x, previous_y = px, py
			end
			for k = -ANGLE_MAX, ANGLE_MAX, 10 do
				local r = math.rad(k)
				local sn, cs = math.sin(r), math.cos(r)
				canvas.line(img_cx - (ring_r - 4) * sn, img_cy - (ring_r - 4) * cs, img_cx - (ring_r + 4) * sn, img_cy - (ring_r + 4) * cs, ring_color, 1.5)
			end
		end
		canvas.rect_filled(img_cx - img_s / 2, img_cy - img_s / 2, img_s, img_s, theme.ground)
		if image_known then
			canvas.image(img_cx - img_s / 2, img_cy - img_s / 2, img_s, img_s, shown_tensor, { colormap = "greys", min = 0.0, max = 1.0 })
		end
		canvas.rect(img_cx - img_s / 2, img_cy - img_s / 2, img_s, img_s, if wrong_here then theme.text else theme.rule, 1.0)
		if ring_shown then
			canvas.circle_filled(img_cx - ring_r * math.sin(rad), img_cy - ring_r * math.cos(rad), RING_HANDLE_R, theme.accent)
		end
		-- The hint and the key of the marks under the digit, each mark drawn as it is on the landscape.
		if show_text then
			local text_y = top + digit_h + gap
			canvas.text(pad, text_y, HINT, theme.secondary, false)
			local row_h = ui_th
			for k, name in KEY do
				local col = (k - 1) % key_cols
				local y = text_y + (math.floor((k - 1) / key_cols) + 1) * row_h
				local x0 = pad + col * entry_w
				local sx, sy = x0 + 6, y + row_h / 2
				if k == 1 then
					canvas.circle(sx, sy, 5, theme.text, 1.2)
				elseif k == 2 then
					canvas.circle(sx, sy, 5, theme.series_color(DRAW_WRONG_SERIES), 1.2)
				elseif k == 3 then
					canvas.circle(sx, sy, 5, theme.text, 2.5)
				elseif k == 4 then
					canvas.line(sx - 5, sy - 5, sx + 5, sy + 5, theme.series_color(GRID_SERIES), 2.0)
					canvas.line(sx + 5, sy - 5, sx - 5, sy + 5, theme.series_color(GRID_SERIES), 2.0)
				elseif k == 5 then
					canvas.line(sx - 6, sy - 5, sx - 6, sy + 5, theme.text, 1.5)
					canvas.line(sx - 6, sy + 5, sx + 6, sy + 5, theme.text, 1.5)
				elseif k == 6 then
					canvas.rect(sx - 6, sy - 3, 12, 6, theme.secondary, 2.0)
				else
					canvas.rect(sx - 6, sy - 3, 12, 6, theme.accent, 2.5)
				end
				canvas.text(x0 + 20, y, name, theme.secondary, false)
			end
		end

		if not ctx.can_evaluate then
			-- The words that the old probe showed for a view that cannot evaluate the model, in place of a result
			-- when there is none, and once as a small note beside a stored result.
			canvas.text(if frame == nil then rx else rx + 170, top, "Read-only view: model evaluation is unavailable.", theme.secondary, true)
		end
		if frame ~= nil and map_shown then
			-- The loss landscape at the up-down shift of the cursor: rotation down the rows, left-right shift
			-- across the columns. While a newer job computes, keep the complete map visible with a thin progress bar.
			local map_title = string.format("%s at dy %+.1f", COLOR_ITEMS[color_mode], dy)
			local in_flight: Job? = job
			if in_flight ~= nil and ctx.can_evaluate then
				local job_done = CHUNKS[in_flight.chunk].first
				local prog_txt = string.format("%d/%d", job_done, SHIFT_COUNT)
				local prog_w = canvas.text_size(prog_txt, true)
				local title_w = canvas.text_size(map_title, true)
				local right_edge = map_x + map_w
				if rx + title_w + gap + prog_w <= right_edge then
					canvas.text(rx, top, map_title, theme.text, true)
					canvas.text(right_edge - prog_w, top, prog_txt, theme.status_wait, true)
				elseif right_edge - rx >= title_w then
					canvas.text(rx, top, map_title, theme.text, true)
				elseif right_edge - rx >= prog_w then
					canvas.text(right_edge - prog_w, top, prog_txt, theme.status_wait, true)
				end
				local bar_h = math.min(theme.rule_width * 2, map_y)
				if bar_h > 0 and map_w > 0 then
					local frac = clamp(job_done, 0, SHIFT_COUNT) / SHIFT_COUNT
					local fill_w = math.min(map_w, math.max(map_w * frac, theme.space_3))
					canvas.rect_filled(map_x, map_y - bar_h, map_w, bar_h, theme.plate)
					canvas.rect_filled(map_x, map_y - bar_h, fill_w, bar_h, theme.status_wait)
				end
			else
				canvas.text(rx, top, map_title, theme.text, true)
			end
			for dxi = 0, SHIFT_COUNT - 1 do
				local tick = false
				for _, paper in PAPER_SHIFTS do
					tick = tick or paper == dxi
				end
				if tick then
					-- The columns of the paper's grid: their shift and a tick mark down to the map.
					-- The label is centred on its column and stays inside the map's width, so the last one ends at the
					-- map's right edge.
					local cx = map_x + dxi * cell_w + cell_w / 2
					local label = string.format("%+.1f", SHIFTS[dxi + 1])
					local label_w = canvas.text_size(label, true)
					local label_x = math.max(map_x, math.min(cx - label_w / 2, map_x + map_w - label_w))
					canvas.text(label_x, top + th + 1, label, theme.secondary, true)
					canvas.line(cx - 3, map_y - 7, cx, map_y - 2, theme.secondary, 1.5)
					canvas.line(cx + 3, map_y - 7, cx, map_y - 2, theme.secondary, 1.5)
				end
			end
			-- The angle labels +30, -30, +10 and -10, the two ends first: a label shows only where it has its own line
			-- height free of the labels already placed.
			local placed: { number } = {}
			for _, a in { ANGLE_COUNT - 1, 0, 20, 10 } do
				local y = map_y + (ANGLE_COUNT - 1 - a) * cell_h + cell_h / 2 - th / 2
				local free = true
				for _, other in placed do
					if math.abs(other - y) < th then
						free = false
					end
				end
				if free then
					table.insert(placed, y)
					canvas.text(rx, y, string.format("%+d", ANGLES[a + 1]), theme.secondary, true)
				end
			end
			for dxi = 0, SHIFT_COUNT - 1 do
				for a = 0, ANGLE_COUNT - 1 do
					local index = cell(dxi, dy_index, a)
					local color = 0
					if color_mode == 1 then
						color = theme.colormap("viridis", clamp(frame.loss[index] / frame.loss_max, 0.0, 1.0))
					elseif color_mode == 2 then
						color = theme.colormap("viridis", clamp(frame.ptrue[index], 0.0, 1.0))
					else
						color = theme.series_color(frame.pred[index] + 1)
					end
					canvas.rect_filled(map_x + dxi * cell_w, map_y + (ANGLE_COUNT - 1 - a) * cell_h, cell_w, cell_h, color)
				end
			end
			-- The boundary of the wrong region: an edge between a wrong cell and a right cell, and the map's border
			-- beside a wrong cell, so that each wrong region is closed. The loss colors stay visible inside it.
			local function wrong_at(dxi: number, a: number): boolean
				if dxi < 0 or dxi >= SHIFT_COUNT or a < 0 or a >= ANGLE_COUNT then
					return false
				end
				return frame.pred[cell(dxi, dy_index, a)] ~= frame.label
			end
			for dxi = 0, SHIFT_COUNT - 1 do
				for a = 0, ANGLE_COUNT - 1 do
					if wrong_at(dxi, a) then
						local x0 = map_x + dxi * cell_w
						local y0 = map_y + (ANGLE_COUNT - 1 - a) * cell_h
						local x1, y1 = x0 + cell_w, y0 + cell_h
						if not wrong_at(dxi - 1, a) then
							canvas.line(x0, y0, x0, y1, theme.text, 1.5)
						end
						if not wrong_at(dxi + 1, a) then
							canvas.line(x1, y0, x1, y1, theme.text, 1.5)
						end
						if not wrong_at(dxi, a + 1) then -- the larger angle is the row above
							canvas.line(x0, y0, x1, y0, theme.text, 1.5)
						end
						if not wrong_at(dxi, a - 1) then
							canvas.line(x0, y1, x1, y1, theme.text, 1.5)
						end
					end
				end
			end
			-- The one-pixel shifts of the old probe are exactly three cells of the landscape: dx -1, 0 and +1 at 0
			-- degrees, on the slices dy -1, 0 and +1. They are boxed only there, in the muted color, so that they do
			-- not read as the boundary of the wrong region.
			if table.find(ONE_PIXEL, dy_index) ~= nil then
				for _, dxi in ONE_PIXEL do
					canvas.rect(map_x + dxi * cell_w + 2, map_y + (ANGLE_COUNT - 1 - ANGLE_ZERO) * cell_h + 1, math.max(0, cell_w - 4), math.max(0, cell_h - 2), theme.secondary, 2.0)
				end
			end
			-- The worst grid point of the paper, as a cross when it lies on this slice.
			local worst_dx, worst_dy, worst_a = parts(frame.worst)
			if worst_dy == dy_index then
				local wx = map_x + worst_dx * cell_w
				local wy = map_y + (ANGLE_COUNT - 1 - worst_a) * cell_h
				canvas.line(wx, wy, wx + cell_w, wy + cell_h, theme.series_color(GRID_SERIES), 2.0)
				canvas.line(wx + cell_w, wy, wx, wy + cell_h, theme.series_color(GRID_SERIES), 2.0)
			end
			-- The marker: the cell of the transform that the digit shows.
			canvas.rect(map_x + dx_index * cell_w, map_y + (ANGLE_COUNT - 1 - angle_index_now) * cell_h, cell_w, cell_h, theme.accent, 2.5)

			-- The scale: a color bar for the loss and for the true-class probability, ten class colors with
			-- their digits for the top class.
			if color_mode == 3 then
				local swatch = map_w / CLASSES
				for c = 0, CLASSES - 1 do
					canvas.rect_filled(map_x + c * swatch, scale_y + 2, math.max(0, swatch - 2), th - 4, theme.series_color(c + 1))
					canvas.text(map_x + c * swatch + swatch / 2 - 4, legend_y, tostring(c), theme.text, true)
				end
			else
				local steps = 32
				local scale_x = map_x + 24
				local scale_w = math.max(0, map_w - 48)
				for k = 0, steps - 1 do
					canvas.rect_filled(scale_x + k * scale_w / steps, scale_y + 2, scale_w / steps + 1, th - 4, theme.colormap("viridis", (k + 0.5) / steps))
				end
				canvas.text(map_x, scale_y, "0", theme.secondary, true)
				canvas.text(scale_x + scale_w + 4, scale_y, if color_mode == 1 then string.format("%.1f", frame.loss_max) else "1", theme.secondary, true)
			end

			-- The worst loss for each up-down shift. A click chooses the slice.
			for dyi = 0, SHIFT_COUNT - 1 do
				local sx = map_x + dyi * cell_w
				canvas.rect_filled(sx + 1, strip_y, math.max(0, cell_w - 2), strip_h, theme.colormap("viridis", clamp(frame.strip[dyi + 1] / frame.loss_max, 0.0, 1.0)))
				if dyi == dy_index then
					canvas.rect(sx + 1, strip_y, math.max(0, cell_w - 2), strip_h, theme.accent, 2.0)
				end
			end
			canvas.text(rx, strip_y + 2, "dy", theme.secondary, true)

			-- The ten random transforms of worst-of-10 for this digit, from the demo script, at their left-right
			-- shift and angle. The worst of the ten, which worst-of-10 keeps, has the thicker outline, and a wrong
			-- draw has the teal of the Random series. The circles show why random draws miss the worst point.
			for k, draw in draws_shown do
				local cx = map_x + ((draw.dx + 3.0) / SHIFT_STEP + 0.5) * cell_w
				local cy = map_y + (ANGLE_COUNT - 0.5 - (draw.angle + ANGLE_MAX) / ANGLE_STEP) * cell_h
				canvas.circle(cx, cy, math.max(3, cell_w * 0.3), if draw.wrong then theme.series_color(DRAW_WRONG_SERIES) else theme.text, if k == draws_worst then 2.5 else 1.2)
			end
		end
		if frame ~= nil then
			-- The values that the measures panel shows for the transform on screen, with the digit they belong to.
			state.set("sr_digit", frame.digit)
			for c = 0, CLASSES - 1 do
				state.set("sr_score_" .. c, frame.probs[(here - 1) * CLASSES + c + 1])
			end
			state.set("sr_true", frame.label)
			state.set("sr_pred", frame.pred[here])
			state.set("sr_loss", frame.loss[here])
			state.set("sr_wrong", frame.wrong_total)
			local wdx, wdy, wa = parts(frame.worst)
			state.set("sr_worst_dx", SHIFTS[wdx + 1])
			state.set("sr_worst_dy", SHIFTS[wdy + 1])
			state.set("sr_worst_angle", ANGLES[wa + 1])
			state.set("sr_step_lo", frame.step_lo)
			state.set("sr_step_hi", frame.step_hi)
		else
			-- No result of this digit yet: the measures panel shows none of the old digit's values.
			state.set("sr_digit", -1)
			state.set("sr_wrong", -1)
		end
		-- The up-down shifts of this digit's volume that have their scores, for the progress here and in the
		-- measures panel. A job only moves on to its next request, thus the count never moves back within one job.
		local pending: Job? = job
		local done = if pending ~= nil then CHUNKS[pending.chunk].first elseif frame ~= nil and frame.digit == sel then SHIFT_COUNT else 0
		state.set("sr_land_done", done)
		state.set("sr_land_total", SHIFT_COUNT)
		canvas.finish()
		-- Until the first complete frame of this digit, the landscape area shows the standard progress bar with the
		-- real fraction and one line with the counts. The canvas starts below the controls, thus its origin is the
		-- height that the controls took.
		if frame == nil and ctx.can_evaluate and map_shown then
			local origin_y = panel_h - ah
			ui.set_cursor_pos(map_x, origin_y + map_y)
			ui.set_next_width(map_w)
			ui.progress_bar(done / SHIFT_COUNT)
			ui.set_cursor_pos(map_x, origin_y + map_y + th + gap)
			ui.text_muted(string.format("Scanning %d of %d up-down shifts", done, SHIFT_COUNT))
		end
	end,
}
