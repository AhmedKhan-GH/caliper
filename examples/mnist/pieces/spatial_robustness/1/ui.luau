--!strict

-- Spatial Robustness: how small a rotation and shift turns a correct digit into a wrong one.
-- Source: Engstrom, Tran, Tsipras, Schmidt and Madry, "Exploring the Landscape of Spatial Robustness",
-- ICML 2019, arXiv:1712.02779. Section 5 gives the MNIST grid (shifts up to 3 px, rotations up to
-- 30 degrees, 5 values per shift direction and 31 rotations, equally spaced with the end points, zero
-- fill), which makes 775 transformed images, and Section 6 the cross-entropy loss. The paper does not
-- give the resampling, thus the run follows the reference code (MadryLab/adversarial_spatial, commit
-- a1c9e36, resnet.py lines 40 to 49) in expand.affine. The natural digit is a separate row, not a grid point.

local MEAN, STD = 0.1307, 0.3081
local FILL = (0.0 - MEAN) / STD -- a black pixel in the normalized input of the model
local SHIFTS: { number } = { -3.0, -1.5, 0.0, 1.5, 3.0 } -- the reference np.linspace(-3, 3, 5)
local SHIFT_STEP = 1.5
local SHIFT_COUNT = 5
local ANGLE_MAX = 30
local ANGLE_STEP = 2
local ANGLE_COUNT = 31
local GRID_POINTS = SHIFT_COUNT * SHIFT_COUNT * ANGLE_COUNT -- 775
local REPLY_ROWS = GRID_POINTS + 1 -- row 0 is the digit as it is
local REPLY_COLS = 12 -- the tag, the model step, then 10 log-probabilities
local CLASSES = 10
local TAG_MAX = 16777215
local SENDS_KEPT = 16
-- Last hang guard only. A request that no reply answers (a dropped command) would hold the single request in
-- flight for good. The run answers a request at once while it is paused or finished and at the next checkpoint
-- while it trains, thus 10 s is far above any normal wait. The value is an estimate, with no published source.
-- The runtime gives a piece no run identity, thus a new run is left to this guard.
local HANG_GUARD_SECONDS = 10.0
local MAX_DIGITS = 512

local ANGLES: { number } = {}
for k = 0, ANGLE_COUNT - 1 do
	table.insert(ANGLES, -ANGLE_MAX + k * ANGLE_STEP)
end

type Send = { seq: number, tag: number, digit: number, generation: number, image: { number } }
type Frame = {
	seq: number,
	tag: number,
	digit: number,
	label: number,
	step: number,
	image: { number },
	loss: { number },
	prob: { number },
	pred: { number },
	loss_max: number,
	wrong_total: number,
	wrong_by_dy: { number },
}

-- Module state.
local sends: { Send } = {}
local send_seq = 0
local next_tag = math.random(1, TAG_MAX)
local waiting_age = 0.0
local last_latest_sent = -1
local ever_shown = false
local resolved_seq = 0 -- the newest request that a reply answered or that a replacement ended
local frame_shown: Frame? = nil

local image_digit = -1
local image_values: { number } = table.create(784, 0.0)

local shown_key = ""
local shown_values: { number } = table.create(784, 0.0)
local shown_tensor: TensorData = { shape = { 28, 28 }, dtype = "f32", values = shown_values }

local grab = ""

local function clamp(v: number, lo: number, hi: number): number
	return math.max(lo, math.min(hi, v))
end

local function shift_index(v: number): number
	return clamp(math.floor((v + 3.0) / SHIFT_STEP + 0.5), 0, SHIFT_COUNT - 1)
end

local function angle_index(a: number): number
	return clamp(math.floor((a + ANGLE_MAX) / ANGLE_STEP + 0.5), 0, ANGLE_COUNT - 1)
end

-- The row of the reply for one grid point: dx outer, dy middle and the angle inner, after row 0.
local function reply_row(dxi: number, dyi: number, ai: number): number
	return 1 + (dxi * SHIFT_COUNT + dyi) * ANGLE_COUNT + ai
end

-- Draws the digit as the affine expansion of the run builds it, with the order of the reference code of the
-- paper (MadryLab/adversarial_spatial, resnet.py lines 40 to 49): the digit is padded by half its size on
-- each side, rotated about its center with bilinear samples, translated with a second bilinear resample,
-- and cropped to the center, with zero fill. Positive angles turn counterclockwise as displayed, and
-- positive shifts move the digit right and down.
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
local PAGE_DIGITS = 64
local pages: { TensorData } = {}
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

local function send_request(digit: number): ()
	local request = buffer.create(784 * 4)
	for k = 1, 784 do
		buffer.writef32(request, (k - 1) * 4, (image_values[k] - MEAN) / STD)
	end
	local tag = next_tag
	next_tag = if next_tag >= TAG_MAX then 1 else next_tag + 1
	send_seq += 1
	local copy: { number } = table.create(784, 0.0)
	for k = 1, 784 do
		copy[k] = image_values[k]
	end
	table.insert(sends, { seq = send_seq, tag = tag, digit = digit, generation = reply_generation(), image = copy })
	if #sends > SENDS_KEPT then
		table.remove(sends, 1)
	end
	waiting_age = 0.0
	cmd.run("run.eval", {
		shape = { 1, 1, 28, 28 },
		values = request,
		reply = "scores",
		key = "landscape",
		tag = tag,
		expand = { affine = { dx = SHIFTS, dy = SHIFTS, angles = ANGLES, fill = FILL } },
	})
end

-- Takes a reply when it answers a kept request that is newer than the shown frame, with the right
-- shape and finite values.
local function accept_reply(): ()
	local t = sources.tensor("eval_reply")
	if t == nil or #t.shape ~= 2 or t.shape[1] ~= REPLY_ROWS or t.shape[2] ~= REPLY_COLS then
		return
	end
	local v = t.values
	if #v ~= REPLY_ROWS * REPLY_COLS or t.truncated then
		return
	end
	local tag = v[1]
	local request: Send? = nil
	for _, s in sends do
		if s.tag == tag then
			request = s
		end
	end
	if request == nil then
		return
	end
	-- A reply to another digit than the selected one, or to a request that a reply or a replacement
	-- already closed, is refused.
	if request.seq <= resolved_seq or request.digit ~= state_typed.int("probe_digit", 0, 0, MAX_DIGITS - 1) then
		return
	end
	if (t.generation or 0) <= request.generation then
		return
	end
	local label = label_of(request.digit)
	if label == nil then
		return
	end
	for k = 1, #v do
		local x = v[k]
		if x ~= x or x == math.huge or x == -math.huge then
			return
		end
	end
	local loss: { number } = table.create(REPLY_ROWS, 0.0)
	local prob: { number } = table.create(REPLY_ROWS * CLASSES, 0.0)
	local pred: { number } = table.create(REPLY_ROWS, 0)
	local loss_max = 0.0
	for r = 0, REPLY_ROWS - 1 do
		local base = r * REPLY_COLS + 2
		local best = 0
		for k = 0, CLASSES - 1 do
			if v[base + k + 1] > v[base + best + 1] then
				best = k
			end
			prob[r * CLASSES + k + 1] = math.exp(v[base + k + 1])
		end
		pred[r + 1] = best
		loss[r + 1] = -v[base + label + 1]
		loss_max = math.max(loss_max, loss[r + 1])
	end
	local wrong_by_dy: { number } = table.create(SHIFT_COUNT, 0)
	local wrong_total = 0
	for dxi = 0, SHIFT_COUNT - 1 do
		for dyi = 0, SHIFT_COUNT - 1 do
			for ai = 0, ANGLE_COUNT - 1 do
				if pred[reply_row(dxi, dyi, ai) + 1] ~= label then
					wrong_total += 1
					wrong_by_dy[dyi + 1] += 1
				end
			end
		end
	end
	frame_shown = {
		seq = request.seq,
		tag = request.tag,
		digit = request.digit,
		label = label,
		step = v[2],
		image = request.image,
		loss = loss,
		prob = prob,
		pred = pred,
		loss_max = math.max(loss_max, 1e-6),
		wrong_total = wrong_total,
		wrong_by_dy = wrong_by_dy,
	}
	waiting_age = 0.0
	resolved_seq = request.seq
	ever_shown = true
end

local function draw_loading(): ()
	ui.text_muted("View Loading")
end

return {
	draw = function(ctx: UiContext): ()
		local sel = state_typed.int("probe_digit", 0, 0, MAX_DIGITS - 1)
		local cur = cursor.get()

		load_image(sel)
		-- Another test digit replaces the input: the result of the old digit goes in this frame, and the
		-- request of the old digit is closed, so that its reply is refused by its tag.
		local held: Frame? = frame_shown
		local open_request: Send? = sends[#sends]
		if (held ~= nil and held.digit ~= sel)
			or (open_request ~= nil and open_request.seq > resolved_seq and open_request.digit ~= sel) then
			frame_shown = nil
			resolved_seq = send_seq
		end
		accept_reply()

		-- One request is in flight, and the latest input wins. When a reply has come and the digit or the
		-- newest step changed after the send, the newest input goes out in the same frame. The step is a
		-- trigger only and is never compared with the step of a reply. The key gives this panel its own
		-- request and reply beside the shift scan of Digit Probe.
		local newest: Send? = sends[#sends]
		local answered = newest == nil or newest.seq <= resolved_seq
		if not ctx.viewer_only and image_digit == sel and label_of(sel) ~= nil then
			if answered then
				if newest == nil or newest.digit ~= sel or cur.latest ~= last_latest_sent then
					send_request(sel)
					last_latest_sent = cur.latest
				end
			else
				waiting_age += ctx.dt
				if waiting_age >= HANG_GUARD_SECONDS then
					send_request(sel)
				end
			end
		end

		local frame = frame_shown
		if frame == nil and not ever_shown then
			draw_loading()
			return
		end
		if frame == nil and (image_digit ~= sel or label_of(sel) == nil) then
			ui.text_muted("Waiting for scores")
			return
		end

		local dx = SHIFTS[shift_index(state_typed.number("sr_dx", 0.0, -3.0, 3.0)) + 1]
		local dy = SHIFTS[shift_index(state_typed.number("sr_dy", 0.0, -3.0, 3.0)) + 1]
		local angle = ANGLES[angle_index(state_typed.number("sr_angle", 0.0, -ANGLE_MAX, ANGLE_MAX)) + 1]

		local aw, ah = ui.avail_size()
		local pad = theme.pad
		local gap = theme.gap
		local _, th = canvas.text_size("Ag", true)
		local head_h = th * 2 + gap
		local top = head_h + gap
		local body_h = math.max(60, ah - top)
		local lw = math.floor(aw * 0.42)
		local bars_h = math.max(th * 3, math.floor(body_h * 0.26))
		local dig_h = math.max(40, body_h - bars_h - gap)
		local ring_r = math.max(20, math.min(lw, dig_h) / 2 - pad)
		local img_s = math.max(28, math.floor((ring_r - 8) * 1.4142))
		local img_cx = lw / 2
		local img_cy = top + dig_h / 2
		local cell_px = img_s / 28

		local axis_w = canvas.text_size("-30", true) + 6
		local rx = lw + gap * 2
		local map_x = rx + axis_w
		local map_w = math.max(50, aw - map_x)
		local cell_w = map_w / SHIFT_COUNT
		local strip_h = th * 2 + 6
		local strip_y = ah - strip_h
		local bar_y = strip_y - gap - th
		local map_y = top + th * 2 + 4
		local map_h = math.max(60, bar_y - gap - map_y)
		local cell_h = map_h / ANGLE_COUNT

		local inp = canvas.begin("spatial_robustness", aw, ah)

		-- Pointer on the landscape and on the strip sets the cursor, and the grab stays until release.
		if inp.pressed and frame ~= nil then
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
		local next_dx, next_dy, next_angle = dx, dy, angle
		if grab == "land" then
			local dxi = clamp(math.floor((inp.x - map_x) / cell_w), 0, SHIFT_COUNT - 1)
			local ai = clamp(ANGLE_COUNT - 1 - math.floor((inp.y - map_y) / cell_h), 0, ANGLE_COUNT - 1)
			next_dx = SHIFTS[dxi + 1]
			next_angle = ANGLES[ai + 1]
		elseif grab == "strip" then
			local dyi = clamp(math.floor((inp.x - map_x) / cell_w), 0, SHIFT_COUNT - 1)
			next_dy = SHIFTS[dyi + 1]
		end

		-- A drag on the digit moves the shift in snaps of 1.5 px.
		canvas.push_transform()
		canvas.translate(img_cx, img_cy)
		canvas.scale(cell_px)
		local hx, hy, shift_drag = canvas.drag("shift", next_dx, next_dy, {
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
			next_dx = SHIFTS[shift_index(hx) + 1]
			next_dy = SHIFTS[shift_index(hy) + 1]
		end

		-- A drag on the ring sets the angle in snaps of 2 degrees, positive counterclockwise from the top.
		local rad = math.rad(next_angle)
		local gx, gy, ring_drag = canvas.drag("angle", img_cx - ring_r * math.sin(rad), img_cy - ring_r * math.cos(rad), {
			radius = 16,
		})
		if ring_drag.changed then
			local deg = math.deg(math.atan2(img_cx - gx, img_cy - gy))
			next_angle = ANGLES[angle_index(deg) + 1]
		end

		if next_dx ~= dx then
			state.set("sr_dx", next_dx)
		end
		if next_dy ~= dy then
			state.set("sr_dy", next_dy)
		end
		if next_angle ~= angle then
			state.set("sr_angle", next_angle)
		end
		dx, dy, angle = next_dx, next_dy, next_angle

		local dxi = shift_index(dx)
		local dyi = shift_index(dy)
		local ai = angle_index(angle)
		local row = reply_row(dxi, dyi, ai)

		-- The digit as the cursor transform moves it, drawn with the rule of the request.
		local source_image = if frame ~= nil then frame.image else image_values
		local key = string.format("%d:%d:%g:%g:%g", if frame ~= nil then frame.seq else -1, sel, dx, dy, angle)
		if key ~= shown_key then
			transform_image(source_image, dx, dy, angle, shown_values)
			shown_key = key
		end

		-- Header.
		local row_wrong = false
		if frame ~= nil then
			row_wrong = frame.pred[row + 1] ~= frame.label
			canvas.text(0, 0, string.format("Digit %d  label %d  wrong %d of %d grid points  step %d", frame.digit, frame.label, frame.wrong_total, GRID_POINTS, frame.step), theme.text, true)
			canvas.text(0, th + 2, string.format("dx %+.1f  dy %+.1f  angle %+d  loss %.2f  predicted %d%s", dx, dy, angle, frame.loss[row + 1], frame.pred[row + 1], if row_wrong then " (wrong)" else ""), theme.secondary, true)
		else
			canvas.text(0, 0, string.format("Digit %d  label %d", sel, label_of(sel) or 0), theme.text, true)
			canvas.text(0, th + 2, string.format("dx %+.1f  dy %+.1f  angle %+d", dx, dy, angle), theme.secondary, true)
		end

		-- The digit with its rotation ring.
		local ring_color = theme.with_alpha(theme.secondary, 150)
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
		canvas.rect_filled(img_cx - img_s / 2, img_cy - img_s / 2, img_s, img_s, theme.ground)
		canvas.image(img_cx - img_s / 2, img_cy - img_s / 2, img_s, img_s, shown_tensor, { colormap = "greys", min = 0.0, max = 1.0 })
		canvas.rect(img_cx - img_s / 2, img_cy - img_s / 2, img_s, img_s, if row_wrong then theme.text else theme.rule, 1.0)
		canvas.circle_filled(img_cx - ring_r * math.sin(rad), img_cy - ring_r * math.cos(rad), 7, theme.accent)

		if frame ~= nil then
		-- Ten bars for the cursor transform, with the true class outlined.
		local slot = lw / CLASSES
		local bars_top = top + dig_h + gap
		local bar_base = bars_top + bars_h - th - 2
		local bar_max = math.max(8, bars_h - th * 2 - 4)
		for k = 0, CLASSES - 1 do
			local p = frame.prob[row * CLASSES + k + 1]
			local h = math.max(1, p * bar_max)
			local bx = k * slot + slot * 0.15
			local bw = slot * 0.7
			local fill = if k == frame.pred[row + 1] then theme.accent else theme.secondary
			canvas.rect_filled(bx, bar_base - h, bw, h, fill)
			if k == frame.label then
				canvas.rect(bx - 1, bar_base - bar_max - 1, bw + 2, bar_max + 2, theme.text, 1.0)
			end
			canvas.text(k * slot + slot / 2 - 4, bar_base + 2, tostring(k), theme.text, true)
		end

		-- The loss landscape at the vertical shift of the cursor, as a heat map.
		canvas.text(rx, top, string.format("Loss at dy %+.1f", dy), theme.text, true)
		for c = 0, SHIFT_COUNT - 1 do
			canvas.text(map_x + c * cell_w + cell_w / 2 - 12, top + th + 1, string.format("%+.1f", SHIFTS[c + 1]), theme.secondary, true)
		end
		for a = 0, ANGLE_COUNT - 1, 10 do
			canvas.text(rx, map_y + (ANGLE_COUNT - 1 - a) * cell_h + cell_h / 2 - th / 2, string.format("%+d", ANGLES[a + 1]), theme.secondary, true)
		end
		for c = 0, SHIFT_COUNT - 1 do
			for a = 0, ANGLE_COUNT - 1 do
				local r = reply_row(c, dyi, a)
				local cx = map_x + c * cell_w
				local cy = map_y + (ANGLE_COUNT - 1 - a) * cell_h
				canvas.rect_filled(cx, cy, cell_w, cell_h, theme.colormap("viridis", clamp(frame.loss[r + 1] / frame.loss_max, 0.0, 1.0)))
			end
		end
		for c = 0, SHIFT_COUNT - 1 do
			for a = 0, ANGLE_COUNT - 1 do
				if frame.pred[reply_row(c, dyi, a) + 1] ~= frame.label then
					canvas.rect(map_x + c * cell_w + 1, map_y + (ANGLE_COUNT - 1 - a) * cell_h + 1, cell_w - 2, cell_h - 2, theme.text, 1.0)
				end
			end
		end
		canvas.rect(map_x + dxi * cell_w, map_y + (ANGLE_COUNT - 1 - ai) * cell_h, cell_w, cell_h, theme.accent, 2.5)

		-- The color scale from 0 to the largest loss of the reply.
		local steps = 32
		local scale_x = map_x + 24
		local scale_w = math.max(20, map_w - 48)
		for k = 0, steps - 1 do
			canvas.rect_filled(scale_x + k * scale_w / steps, bar_y + 2, scale_w / steps + 1, th - 4, theme.colormap("viridis", (k + 0.5) / steps))
		end
		canvas.text(map_x, bar_y, "0", theme.secondary, true)
		canvas.text(scale_x + scale_w + 4, bar_y, string.format("%.1f", frame.loss_max), theme.secondary, true)

		-- Wrong points for each vertical shift. A click selects the shift.
		for c = 0, SHIFT_COUNT - 1 do
			local sx = map_x + c * cell_w
			canvas.rect_filled(sx + 1, strip_y, cell_w - 2, strip_h, theme.plate)
			canvas.text(sx + cell_w / 2 - 12, strip_y + 2, string.format("%d", frame.wrong_by_dy[c + 1]), theme.text, true)
			canvas.text(sx + cell_w / 2 - 14, strip_y + 2 + th, string.format("%+.1f", SHIFTS[c + 1]), theme.secondary, true)
			if c == dyi then
				canvas.rect(sx + 1, strip_y, cell_w - 2, strip_h, theme.accent, 2.0)
			end
		end
		canvas.text(rx, strip_y + 2, "wrong", theme.secondary, true)
		canvas.text(rx, strip_y + 2 + th, "dy", theme.secondary, true)

		else
			canvas.text(rx, top, "Waiting for scores", theme.secondary, true)
		end
		canvas.finish()
	end,
}
