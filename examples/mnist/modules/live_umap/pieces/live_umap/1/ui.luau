--!strict

-- Live UMAP of the probe logits. The module "umap" (examples/mnist/modules/umap) follows McInnes, Healy and Melville
-- (2018) with umap-learn's defaults. Each frame runs a few epochs, and a dragged point stays pinned to the pointer.
local MAX_DIGITS = 512
local DIMS = 10
local SEED = 1
local PICK_RADIUS = 16.0
local POINT_RADIUS = 3.5

local umap = wasm.open("umap")
local features = buffer.create(0)
local positions = buffer.create(0)
local labels: { number } = {}
local n = 0
local fitted_generation = -1
local epoch = 0
local have_layout = false

-- Bounds of the layout, frozen while a point is dragged so the pinned point stays under the pointer.
local min_x: number, max_x: number = -1.0, 1.0
local min_y: number, max_y: number = -1.0, 1.0
local pinned = -1

local function class_color(c: number, alpha: number): number
	return theme.with_alpha(theme.series_color(c + 1), alpha)
end

local function update_bounds()
	local lx: number, hx: number = 3.0e38, -3.0e38
	local ly: number, hy: number = 3.0e38, -3.0e38
	for i = 0, n - 1 do
		local x = buffer.readf32(positions, i * 8)
		local y = buffer.readf32(positions, i * 8 + 4)
		if x < lx then lx = x end
		if x > hx then hx = x end
		if y < ly then ly = y end
		if y > hy then hy = y end
	end
	if hx - lx < 1e-6 then lx, hx = lx - 1.0, hx + 1.0 end
	if hy - ly < 1e-6 then ly, hy = ly - 1.0, hy + 1.0 end
	min_x, max_x, min_y, max_y = lx, hx, ly, hy
end

return {
	draw = function(_ctx: UiContext): ()
		local per_frame = math.clamp(math.floor((params.get("epochs_per_frame") or 5) + 0.5), 1, 10)

		-- Labels arrive once, and a new generation of the logits starts a fit.
		if #labels == 0 then
			local labels_t = sources.tensor("labels")
			if labels_t ~= nil then
				for i = 1, math.min(#labels_t.values, MAX_DIGITS) do
					labels[i] = math.clamp(math.floor(labels_t.values[i] + 0.5), 0, 9)
				end
			end
		end
		local logits_t = sources.tensor("logits")
		if logits_t ~= nil and #logits_t.values >= DIMS then
			local count = math.min(math.floor(#logits_t.values / DIMS), MAX_DIGITS)
			local generation = logits_t.generation or 0
			-- A new probe step starts a fit only after the current one finishes its 500 epochs, so every
			-- fit runs umap-learn's full schedule from the previous layout and the picture does not churn.
			if count ~= n or (generation ~= fitted_generation and (epoch >= 500 or fitted_generation < 0)) then
				-- The module wants buffers of exactly n * d and n * 2 floats.
				if count ~= n then
					features = buffer.create(count * DIMS * 4)
					positions = buffer.create(count * 2 * 4)
					have_layout = false
					pinned = -1
				end
				for k = 1, count * DIMS do
					buffer.writef32(features, (k - 1) * 4, logits_t.values[k])
				end
				n = count
				fitted_generation = generation
				umap:call("umap_fit", features, n, DIMS, SEED)
			end
		end

		if n == 0 or #labels < n then
			ui.text_muted("Waiting for probe logits and labels")
			return
		end

		local avail_w, avail_h = ui.avail_size()
		local view_w = math.max(avail_w, 64)
		local view_h = math.max(avail_h - theme.row_height - theme.gap, 64)
		local margin = theme.pad * 2
		local inner_w = math.max(view_w - margin * 2, 1)
		local inner_h = math.max(view_h - margin * 2, 1)

		local input = canvas.begin("live_umap_canvas", view_w, view_h)

		-- Layout to pixels with equal scale on both axes, centered in the panel.
		local span_x = math.max(max_x - min_x, 1e-6)
		local span_y = math.max(max_y - min_y, 1e-6)
		local scale = math.min(inner_w / span_x, inner_h / span_y)
		local off_x = margin + (inner_w - span_x * scale) * 0.5
		local off_y = margin + (inner_h - span_y * scale) * 0.5

		-- The handle waits at the point nearest the pointer, and a press on it starts the drag.
		local handle_x, handle_y = -1000.0, -1000.0
		local nearest = -1
		if pinned >= 0 then
			nearest = pinned
		elseif input.hovered then
			local best = PICK_RADIUS * PICK_RADIUS
			for i = 0, n - 1 do
				local px = off_x + (buffer.readf32(positions, i * 8) - min_x) * scale
				local py = off_y + (buffer.readf32(positions, i * 8 + 4) - min_y) * scale
				local d = (px - input.x) ^ 2 + (py - input.y) ^ 2
				if d < best then
					best, nearest = d, i
				end
			end
		end
		if nearest >= 0 then
			handle_x = off_x + (buffer.readf32(positions, nearest * 8) - min_x) * scale
			handle_y = off_y + (buffer.readf32(positions, nearest * 8 + 4) - min_y) * scale
		end

		local gx, gy, drag = canvas.drag("pin", handle_x, handle_y, { radius = PICK_RADIUS })
		local pin = -1
		local pin_x, pin_y = 0.0, 0.0
		if drag.started and nearest >= 0 then
			pinned = nearest
		end
		if pinned >= 0 and (drag.active or drag.started or drag.cancelled) and not drag.released then
			-- On Escape, canvas.drag gives the drag origin, so the point goes back there and is released.
			pin = pinned
			pin_x = min_x + (gx - off_x) / scale
			pin_y = min_y + (gy - off_y) / scale
			if drag.cancelled then
				pinned = -1
			end
		else
			pinned = -1
		end

		-- The step runs in the frame of the drag, so the pinned point follows the pointer at once.
		epoch = umap:call("umap_step", positions, per_frame, pin, pin_x, pin_y)
		if epoch >= 0 then
			have_layout = true
			if pin < 0 then
				update_bounds()
			end
		end

		canvas.rect_filled(0, 0, view_w, view_h, theme.deep)
		if have_layout then
			for i = 0, n - 1 do
				local px = off_x + (buffer.readf32(positions, i * 8) - min_x) * scale
				local py = off_y + (buffer.readf32(positions, i * 8 + 4) - min_y) * scale
				canvas.circle_filled(px, py, POINT_RADIUS, class_color(labels[i + 1], 235))
			end
			if pin >= 0 then
				local px = off_x + (buffer.readf32(positions, pin * 8) - min_x) * scale
				local py = off_y + (buffer.readf32(positions, pin * 8 + 4) - min_y) * scale
				canvas.circle(px, py, POINT_RADIUS + 4.0, theme.accent, 2.0)
			elseif nearest >= 0 then
				canvas.circle(handle_x, handle_y, POINT_RADIUS + 3.0, theme.with_alpha(theme.text, 190), 1.0)
			end
		end
		canvas.finish()

		ui.text_muted(string.format("UMAP epoch %d of 500, %d digits. Drag a point to pin it.", math.clamp(epoch, 0, 500), n))
	end,
}
