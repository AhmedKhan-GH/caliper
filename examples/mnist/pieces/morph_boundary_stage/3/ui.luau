--!strict
local PLOT_MODES: { string } = { "Probabilities", "Logits & Margin", "fc1 Drift" }

local FP_IDX: { number } = {
    5 * 28 + 10, 5 * 28 + 15, 5 * 28 + 20,
    9 * 28 + 8,  9 * 28 + 14, 9 * 28 + 20,
    13 * 28 + 8, 13 * 28 + 13, 13 * 28 + 16, 13 * 28 + 21,
    17 * 28 + 9, 17 * 28 + 14, 17 * 28 + 19,
    21 * 28 + 10, 21 * 28 + 15, 21 * 28 + 20,
}

type MorphSample = {
    a: number,
    probs: { number },
    logits: { number },
    pred: number,
    fc1_cos_a: number,
    fc1_cos_b: number,
    fc1_vec: { number }?,
}

type LiveRequest = {
    serial: number,
    alpha: number,
    input: buffer,
}

type FlipPoint = {
    alpha: number,
    from_c: number,
    to_c: number,
    prob: number,
    slope: number,
    lo: number,
    hi: number,
}

-- Fixed probe atlas cached once (avoids decoding 62,720 floats every frame)
local cached_bank: { number }? = nil

local active_slot_a = -1
local active_slot_b = -1
local active_mode = ""
local active_rescan = -1

local img_a: { number } = table.create(784, 0.0)
local img_b: { number } = table.create(784, 0.0)
local img_diff: { number } = table.create(784, 0.0)
local img_cur: { number } = table.create(784, 0.0)
local img_flip: { number } = table.create(784, 0.0)
local cx_a = 13.5
local cy_a = 13.5
local cx_b = 13.5
local cy_b = 13.5

local td_a: TensorData = { shape = { 28, 28 }, dtype = "f32", values = img_a }
local td_b: TensorData = { shape = { 28, 28 }, dtype = "f32", values = img_b }
local td_diff: TensorData = { shape = { 28, 28 }, dtype = "f32", values = img_diff }
local td_cur: TensorData = { shape = { 28, 28 }, dtype = "f32", values = img_cur }
local td_flip: TensorData = { shape = { 28, 28 }, dtype = "f32", values = img_flip }

local FILM_COUNT = 9
local film_alphas: { number } = {}
local film_tds: { TensorData } = {}
for i = 1, FILM_COUNT do
    film_alphas[i] = (i - 1) / (FILM_COUNT - 1)
    film_tds[i] = { shape = { 28, 28 }, dtype = "f32", values = table.create(784, 0.0) }
end
local filmstrip_dirty = false

-- Staggered 3-pass adaptive sweep (unique batch sizes: 16 -> 13 -> 12 -> 1)
-- Never mixes heavy decode/ingest with batch dispatch on the same frame.
local sweep_stage = "idle" -- "idle" | "need_coarse" | "wait_coarse" | "need_fine1" | "wait_fine1" | "need_fine2" | "wait_fine2" | "done"
local pending_batch = 0
local pending_alphas: { number } = {}
local next_sweep_alphas: { number } = {}
local pending_fp: { number } = table.create(48, 0.0)
local pending_wait_frames = 0
local last_sent_live_alpha = -1.0
local flip_img_alpha = -1.0

local samples: { MorphSample } = {}
local flips: { FlipPoint } = {}
local selected_flip_idx = 1
local min_conf_alpha = 0.5
local fc1_a_vec: { number }? = nil
local fc1_b_vec: { number }? = nil

local live_probs: { number } = table.create(10, 0.0)
local live_logits: { number } = table.create(10, 0.0)
local live_requests: { LiveRequest } = {}
local LIVE_REQUEST_CAP = 1024
local next_request_serial = 0
local scored_serial = 0
local scored_alpha = -1.0

local playing = false
local rail_start_alpha = 0.48
local play_dir = 1.0

local function class_color(c: number): number
    return theme.series_color(c + 1)
end

local function read_meta(meta_vals: { number }?, slot: number): (number, number, number, number)
    if not meta_vals or #meta_vals < 320 then
        return math.floor(slot / 8), math.floor(slot / 8), 0.0, slot
    end
    local base = slot * 4
    return math.floor(meta_vals[base + 1] + 0.5),
        math.floor(meta_vals[base + 2] + 0.5),
        meta_vals[base + 3],
        math.floor(meta_vals[base + 4] + 0.5)
end

local function extract_digit(bank_vals: { number }, slot: number, dst: { number }): (number, number)
    local digit = math.floor(slot / 8)
    local ex = slot % 8
    local row0 = digit * 28
    local col0 = ex * 28
    local wsum = 0.0
    local sx = 0.0
    local sy = 0.0
    for py = 0, 27 do
        local src_row = (row0 + py) * 224 + col0
        local dst_row = py * 28
        for px = 0, 27 do
            local v = bank_vals[src_row + px + 1]
            dst[dst_row + px + 1] = v
            if v > 0.05 then
                wsum += v
                sx += px * v
                sy += py * v
            end
        end
    end
    if wsum > 1e-4 then
        return sx / wsum, sy / wsum
    end
    return 13.5, 13.5
end

local function write_morphed(
    alpha: number,
    mode: string,
    dst: { number },
    offset: number,
    normalize: boolean
): ()
    local a = math.clamp(alpha, 0.0, 1.0)
    local ia = 1.0 - a
    local inv_std = 1.0 / 0.3081

    if mode == "linear" then
        if normalize then
            for p = 1, 784 do
                local v = img_a[p] * ia + img_b[p] * a
                dst[offset + p] = (v - 0.1307) * inv_std
            end
        else
            for p = 1, 784 do
                dst[offset + p] = img_a[p] * ia + img_b[p] * a
            end
        end
    elseif mode == "sharp" then
        local boost = 1.0 + 0.55 * 4.0 * a * ia
        if normalize then
            for p = 1, 784 do
                local v = (img_a[p] * ia + img_b[p] * a) * boost
                if v > 1.0 then
                    v = 1.0
                elseif v < 0.0 then
                    v = 0.0
                end
                dst[offset + p] = (v - 0.1307) * inv_std
            end
        else
            for p = 1, 784 do
                local v = (img_a[p] * ia + img_b[p] * a) * boost
                if v > 1.0 then
                    v = 1.0
                elseif v < 0.0 then
                    v = 0.0
                end
                dst[offset + p] = v
            end
        end
    else
        local dxa = (cx_a - cx_b) * a
        local dya = (cy_a - cy_b) * a
        local dxb = (cx_b - cx_a) * ia
        local dyb = (cy_b - cy_a) * ia
        for py = 0, 27 do
            local row_off = offset + py * 28
            local sya = py + dya
            local syb = py + dyb
            local ya0 = math.floor(sya)
            local fya = sya - ya0
            local ya1 = ya0 + 1
            local yb0 = math.floor(syb)
            local fyb = syb - yb0
            local yb1 = yb0 + 1
            local row_a0 = ya0 * 28
            local row_a1 = ya1 * 28
            local row_b0 = yb0 * 28
            local row_b1 = yb1 * 28
            for px = 0, 27 do
                local va = 0.0
                local sxa = px + dxa
                local xa0 = math.floor(sxa)
                local fxa = sxa - xa0
                local xa1 = xa0 + 1
                if ya0 >= 0 and ya0 <= 27 then
                    if xa0 >= 0 and xa0 <= 27 then
                        va += img_a[row_a0 + xa0 + 1] * (1.0 - fxa) * (1.0 - fya)
                    end
                    if xa1 >= 0 and xa1 <= 27 then
                        va += img_a[row_a0 + xa1 + 1] * fxa * (1.0 - fya)
                    end
                end
                if ya1 >= 0 and ya1 <= 27 then
                    if xa0 >= 0 and xa0 <= 27 then
                        va += img_a[row_a1 + xa0 + 1] * (1.0 - fxa) * fya
                    end
                    if xa1 >= 0 and xa1 <= 27 then
                        va += img_a[row_a1 + xa1 + 1] * fxa * fya
                    end
                end

                local vb = 0.0
                local sxb = px + dxb
                local xb0 = math.floor(sxb)
                local fxb = sxb - xb0
                local xb1 = xb0 + 1
                if yb0 >= 0 and yb0 <= 27 then
                    if xb0 >= 0 and xb0 <= 27 then
                        vb += img_b[row_b0 + xb0 + 1] * (1.0 - fxb) * (1.0 - fyb)
                    end
                    if xb1 >= 0 and xb1 <= 27 then
                        vb += img_b[row_b0 + xb1 + 1] * fxb * (1.0 - fyb)
                    end
                end
                if yb1 >= 0 and yb1 <= 27 then
                    if xb0 >= 0 and xb0 <= 27 then
                        vb += img_b[row_b1 + xb0 + 1] * (1.0 - fxb) * fyb
                    end
                    if xb1 >= 0 and xb1 <= 27 then
                        vb += img_b[row_b1 + xb1 + 1] * fxb * fyb
                    end
                end

                local v = va * ia + vb * a
                if v > 1.0 then
                    v = 1.0
                elseif v < 0.0 then
                    v = 0.0
                end
                if normalize then
                    dst[row_off + px + 1] = (v - 0.1307) * inv_std
                else
                    dst[row_off + px + 1] = v
                end
            end
        end
    end
end

-- eval.classification returns the f32 input and its probabilities in one row.
local function remember_input(values: { number }, alpha: number): buffer
    local input = buffer.create(784 * 4)
    for i = 1, 784 do buffer.writef32(input, (i - 1) * 4, values[i]) end
    next_request_serial += 1
    table.insert(live_requests, { serial = next_request_serial, alpha = alpha, input = input })
    if #live_requests > LIVE_REQUEST_CAP then table.remove(live_requests, 1) end
    return input
end

local function accept_scores(result: TensorData): ()
    if result.truncated or #result.shape ~= 2 or result.shape[2] ~= 795 or #result.values < 795 then return end
    local matched: LiveRequest? = nil
    for i = #live_requests, 1, -1 do
        local request = live_requests[i]
        local matches = request.serial > scored_serial
        if matches then
            for p = 1, 784 do
                if result.values[p + 1] ~= buffer.readf32(request.input, (p - 1) * 4) then
                    matches = false
                    break
                end
            end
        end
        if matches then
            matched = request
            break
        end
    end
    local request = matched
    if not request then return end
    for c = 1, 10 do
        local p = result.values[785 + c]
        if p ~= p or p < 0 or p > 1 then return end
    end
    for c = 1, 10 do
        local p = result.values[785 + c]
        live_probs[c] = p
        -- For a softmax, log probability differences equal logit differences.
        live_logits[c] = math.log(p)
    end
    scored_serial = request.serial
    scored_alpha = request.alpha
    write_morphed(scored_alpha, active_mode, img_cur, 0, false)
    local newer: { LiveRequest } = {}
    for _, queued in live_requests do
        if queued.serial > request.serial then table.insert(newer, queued) end
    end
    live_requests = newer
end

local function submit_batch_eval(live_alpha: number, sweep_alphas: { number }, mode: string): ()
    local n_sweep = #sweep_alphas
    local total_b = 1 + n_sweep
    local buf: { number } = table.create(total_b * 784, 0.0)
    write_morphed(live_alpha, mode, buf, 0, true)
    for k = 1, n_sweep do
        write_morphed(sweep_alphas[k], mode, buf, k * 784, true)
    end
    local mid_off = math.floor(total_b / 2) * 784
    local last_off = (total_b - 1) * 784
    for i = 1, 16 do
        local idx = FP_IDX[i]
        pending_fp[i] = buf[idx]
        pending_fp[16 + i] = buf[mid_off + idx]
        pending_fp[32 + i] = buf[last_off + idx]
    end
    remember_input(buf, live_alpha)
    pending_batch = total_b
    pending_alphas = sweep_alphas
    pending_wait_frames = 0
    cmd.run("run.eval", { shape = { total_b, 1, 28, 28 }, values = buf })
end

local function submit_live_eval(live_alpha: number, mode: string): ()
    local buf: { number } = table.create(784, 0.0)
    write_morphed(live_alpha, mode, buf, 0, true)
    local input = remember_input(buf, live_alpha)
    cmd.run("run.eval", { shape = { 1, 1, 28, 28 }, values = input })
    pending_wait_frames = 0
    last_sent_live_alpha = live_alpha
end

local function fp_matches(eval_result: { number }): boolean
    if pending_batch < 1 or #eval_result ~= pending_batch * 795 then
        return false
    end
    local mid_off = math.floor(pending_batch / 2) * 795
    local last_off = (pending_batch - 1) * 795
    for i = 1, 16 do
        local idx = FP_IDX[i] + 1 -- Each snapshot row starts with the model step.
        if math.abs(eval_result[idx] - pending_fp[i]) > 0.03 then
            return false
        end
        if math.abs(eval_result[mid_off + idx] - pending_fp[16 + i]) > 0.03 then
            return false
        end
        if math.abs(eval_result[last_off + idx] - pending_fp[32 + i]) > 0.03 then
            return false
        end
    end
    return true
end

local function cosine_sim(u: { number }?, v: { number }?): number
    if not u or not v then
        return 0.0
    end
    local n = math.min(#u, #v)
    local dot = 0.0
    local nu = 0.0
    local nv = 0.0
    for i = 1, n do
        local ui = u[i]
        local vi = v[i]
        dot += ui * vi
        nu += ui * ui
        nv += vi * vi
    end
    local denom = math.sqrt(nu * nv)
    if denom < 1e-8 then
        return 0.0
    end
    return math.clamp(dot / denom, -1.0, 1.0)
end

local function recompute_cosines_and_flips(): ()
    table.sort(samples, function(x: MorphSample, y: MorphSample): boolean
        return x.a < y.a
    end)

    local dedup: { MorphSample } = {}
    for i = 1, #samples do
        local s = samples[i]
        if #dedup == 0 or math.abs(s.a - dedup[#dedup].a) > 1e-6 then
            dedup[#dedup + 1] = s
        else
            dedup[#dedup] = s
        end
    end
    samples = dedup

    if #samples > 0 then
        if samples[1].a <= 1e-4 and samples[1].fc1_vec then
            fc1_a_vec = samples[1].fc1_vec
        end
        if samples[#samples].a >= 1.0 - 1e-4 and samples[#samples].fc1_vec then
            fc1_b_vec = samples[#samples].fc1_vec
        end
    end

    local lowest_p = 2.0
    min_conf_alpha = 0.5
    for i = 1, #samples do
        local s = samples[i]
        if s.fc1_vec and fc1_a_vec and fc1_b_vec then
            s.fc1_cos_a = cosine_sim(s.fc1_vec, fc1_a_vec)
            s.fc1_cos_b = cosine_sim(s.fc1_vec, fc1_b_vec)
        end
        local top_p = s.probs[s.pred + 1] or 0.0
        if top_p < lowest_p then
            lowest_p = top_p
            min_conf_alpha = s.a
        end
    end

    local found: { FlipPoint } = {}
    for i = 1, #samples - 1 do
        local s0 = samples[i]
        local s1 = samples[i + 1]
        if s0.pred ~= s1.pred then
            local c0 = s0.pred
            local c1 = s1.pred
            local d0 = (s0.logits[c0 + 1] or 0.0) - (s0.logits[c1 + 1] or 0.0)
            local d1 = (s1.logits[c0 + 1] or 0.0) - (s1.logits[c1 + 1] or 0.0)
            local frac = 0.5
            local denom = d0 - d1
            if math.abs(denom) > 1e-9 then
                frac = math.clamp(d0 / denom, 0.0, 1.0)
            end
            local da = s1.a - s0.a
            local alpha_star = s0.a + frac * da
            local p0_a = s0.probs[c0 + 1] or 0.0
            local p1_a = s1.probs[c0 + 1] or 0.0
            local p0_b = s0.probs[c1 + 1] or 0.0
            local p1_b = s1.probs[c1 + 1] or 0.0
            local p_star = 0.5 * ((p0_a + frac * (p1_a - p0_a)) + (p0_b + frac * (p1_b - p0_b)))
            local slope = if da > 1e-6 then math.abs(p1_b - p0_b) / da else 0.0
            found[#found + 1] = {
                alpha = alpha_star,
                from_c = c0,
                to_c = c1,
                prob = math.clamp(p_star, 0.0, 1.0),
                slope = math.min(slope, 999.0),
                lo = s0.a,
                hi = s1.a,
            }
        end
    end
    flips = found
    if selected_flip_idx > #flips then
        selected_flip_idx = 1
    end
end

local function publish_flip_states(): ()
    state.set("flip_count", #flips)
    if #flips > 0 then
        local f = flips[selected_flip_idx] or flips[1]
        state.set("flip_alpha", f.alpha)
        state.set("flip_from", f.from_c)
        state.set("flip_to", f.to_c)
        state.set("flip_prob", f.prob)
        state.set("flip_slope", f.slope)
    else
        state.set("flip_alpha", -0.25)
        state.set("flip_from", -1)
        state.set("flip_to", -1)
        state.set("flip_prob", 0.0)
        state.set("flip_slope", 0.0)
    end
end

local function build_refinement_alphas(n_points: number): { number }
    local out: { number } = {}
    local n_flips = #flips
    if n_flips == 0 then
        return out
    end
    local per = math.max(2, math.floor(n_points / n_flips))
    for fi = 1, n_flips do
        local f = flips[fi]
        local cnt = if fi == n_flips then math.max(2, n_points - #out) else per
        local span = f.hi - f.lo
        local lo = math.max(0.0, f.lo - span * 0.08)
        local hi = math.min(1.0, f.hi + span * 0.08)
        for k = 1, cnt do
            if #out < n_points then
                local u = k / (cnt + 1)
                out[#out + 1] = lo + u * (hi - lo)
            end
        end
    end
    return out
end

local function ingest_batch_results(
    ep_vals: { number },
    eo_vals: { number },
    ef_vals: { number }?,
    total_b: number
): ()
    local has_fc1 = (ef_vals ~= nil and #ef_vals >= total_b * 128)
    for k = 1, #pending_alphas do
        local row_p = k * 10
        local probs: { number } = table.create(10, 0.0)
        local logits: { number } = table.create(10, 0.0)
        local best_c = 0
        local best_p = -1.0
        for c = 0, 9 do
            local pv = ep_vals[row_p + c + 1]
            probs[c + 1] = pv
            logits[c + 1] = eo_vals[row_p + c + 1]
            if pv > best_p then
                best_p = pv
                best_c = c
            end
        end
        local fc1_v: { number }? = nil
        if has_fc1 and ef_vals then
            local fbase = k * 128
            local v: { number } = table.create(128, 0.0)
            for j = 1, 128 do
                v[j] = ef_vals[fbase + j]
            end
            fc1_v = v
        end
        samples[#samples + 1] = {
            a = pending_alphas[k],
            probs = probs,
            logits = logits,
            pred = best_c,
            fc1_cos_a = 0.0,
            fc1_cos_b = 0.0,
            fc1_vec = fc1_v,
        }
    end
end

local function sample_pred_at(a: number): (number, number)
    if #samples == 0 then
        return -1, 0.0
    end
    local best_i = 1
    local best_d = math.abs(samples[1].a - a)
    for i = 2, #samples do
        local d = math.abs(samples[i].a - a)
        if d < best_d then
            best_d = d
            best_i = i
        end
    end
    local s = samples[best_i]
    return s.pred, s.probs[s.pred + 1] or 0.0
end

local function compute_top2(probs: { number }, logits: { number }): (number, number, number, number, number, number)
    local c1 = 0
    local p1 = -1.0
    local c2 = 1
    local p2 = -1.0
    local ent = 0.0
    for c = 0, 9 do
        local p = probs[c + 1] or 0.0
        if p > 1e-12 then
            ent -= p * math.log(p)
        end
        if p > p1 then
            c2 = c1
            p2 = p1
            c1 = c
            p1 = p
        elseif p > p2 then
            c2 = c
            p2 = p
        end
    end
    local l1 = logits[c1 + 1] or 0.0
    local l2 = logits[c2 + 1] or 0.0
    return c1, p1, c2, p2, l1 - l2, ent
end

local function rebuild_filmstrip(mode: string): ()
    for i = 1, FILM_COUNT do
        write_morphed(film_alphas[i], mode, film_tds[i].values, 0, false)
    end
end

return {
    draw = function(ctx: UiContext): ()
        local avail_w, _avail_h = ui.avail_size()

        -- Cache the fixed 80-digit probe atlas once (never decode 62,720 floats on later frames).
        if not cached_bank then
            local bank = sources.tensor("bank")
            if bank and #bank.values >= 62720 then
                cached_bank = bank.values
            end
        end

        if not cached_bank then
            ui.text_muted("Waiting for MNIST probe digit bank...")
            return
        end

        local meta = sources.tensor("meta")
        local meta_vals: { number }? = if meta and #meta.values >= 320 then meta.values else nil
        local slot_a = state_typed.int("digit_a", 32, 0, 79)
        local slot_b = state_typed.int("digit_b", 72, 0, 79)
        local mode = state_typed.str("morph_mode", "linear")
        local rescan = state_typed.int("rescan_seq", 0)
        -- Each frame shows either one scored blend or a new blend with pending scores.
        local cur_alpha = state_typed.number("morph_alpha", 0.48, 0.0, 1.0)
        local plot_mode = state_typed.int("plot_mode", 1, 1, 3)
        local zoom_flip = state_typed.bool("zoom_flip", false)

        if playing then
            local target = if play_dir > 0 then 1 else 0
            cur_alpha = anim.value("morph_play", target, { duration = math.abs(target - cur_alpha) / 0.22, curve = "linear", from = cur_alpha })
            if anim.settled("morph_play") then play_dir = -play_dir end
            state.set("morph_alpha", cur_alpha)
        else
            anim.value("morph_play", cur_alpha, { duration = 0 })
        end

        local pair_changed = (slot_a ~= active_slot_a)
            or (slot_b ~= active_slot_b)
            or (mode ~= active_mode)
            or (rescan ~= active_rescan)

        if pair_changed then
            active_slot_a = slot_a
            active_slot_b = slot_b
            active_mode = mode
            active_rescan = rescan

            cx_a, cy_a = extract_digit(cached_bank, slot_a, img_a)
            cx_b, cy_b = extract_digit(cached_bank, slot_b, img_b)
            for p = 1, 784 do
                img_diff[p] = img_b[p] - img_a[p]
            end
            write_morphed(cur_alpha, mode, img_cur, 0, false)
            filmstrip_dirty = true

            samples = {}
            flips = {}
            selected_flip_idx = 1
            fc1_a_vec = nil
            fc1_b_vec = nil
            flip_img_alpha = -1.0
            last_sent_live_alpha = -1.0
            live_requests = {}
            scored_serial = next_request_serial
            scored_alpha = -1.0
            state.set("flip_alpha", -1.0)
            state.set("flip_count", 0)

            -- Stage coarse sweep for next frame so heavy work never stacks on one frame.
            local coarse_a: { number } = {}
            for k = 0, 14 do
                coarse_a[k + 1] = k / 14.0
            end
            next_sweep_alphas = coarse_a
            sweep_stage = if ctx.can_evaluate then "need_coarse" else "idle"
        else
            if not ctx.can_evaluate then write_morphed(cur_alpha, mode, img_cur, 0, false) end
            -- Advance staggered sweep state machine (at most one heavy operation per frame)
            if sweep_stage == "need_coarse" then
                sweep_stage = "wait_coarse"
                submit_batch_eval(cur_alpha, next_sweep_alphas, mode)
            elseif sweep_stage == "need_fine1" then
                sweep_stage = "wait_fine1"
                submit_batch_eval(cur_alpha, next_sweep_alphas, mode)
            elseif sweep_stage == "need_fine2" then
                sweep_stage = "wait_fine2"
                submit_batch_eval(cur_alpha, next_sweep_alphas, mode)
            elseif filmstrip_dirty then
                rebuild_filmstrip(mode)
                filmstrip_dirty = false
            elseif sweep_stage == "wait_coarse" then
                pending_wait_frames += 1
                local ep = sources.tensor("eval_probs")
                local eo = sources.tensor("eval_output")
                local ei = sources.tensor("eval_result")
                if ep and eo and ei and #ep.values == 160 and #eo.values == 160 and fp_matches(ei.values) then
                    local ef = sources.tensor("eval_fc1")
                    accept_scores(ei)
                    ingest_batch_results(ep.values, eo.values, if ef then ef.values else nil, 16)
                    recompute_cosines_and_flips()
                    publish_flip_states()
                    if #flips > 0 then
                        next_sweep_alphas = build_refinement_alphas(12)
                        sweep_stage = "need_fine1"
                    else
                        write_morphed(min_conf_alpha, mode, img_flip, 0, false)
                        flip_img_alpha = min_conf_alpha
                        sweep_stage = "done"
                        submit_live_eval(cur_alpha, mode)
                    end
                elseif pending_wait_frames > 90 then
                    submit_batch_eval(cur_alpha, pending_alphas, mode)
                end
            elseif sweep_stage == "wait_fine1" then
                pending_wait_frames += 1
                local ep = sources.tensor("eval_probs")
                local eo = sources.tensor("eval_output")
                local ei = sources.tensor("eval_result")
                if ep and eo and ei and #ep.values == 130 and #eo.values == 130 and fp_matches(ei.values) then
                    local ef = sources.tensor("eval_fc1")
                    accept_scores(ei)
                    ingest_batch_results(ep.values, eo.values, if ef then ef.values else nil, 13)
                    recompute_cosines_and_flips()
                    publish_flip_states()
                    if #flips > 0 then
                        next_sweep_alphas = build_refinement_alphas(11)
                        sweep_stage = "need_fine2"
                    else
                        write_morphed(min_conf_alpha, mode, img_flip, 0, false)
                        flip_img_alpha = min_conf_alpha
                        sweep_stage = "done"
                        submit_live_eval(cur_alpha, mode)
                    end
                elseif pending_wait_frames > 90 then
                    submit_batch_eval(cur_alpha, pending_alphas, mode)
                end
            elseif sweep_stage == "wait_fine2" then
                pending_wait_frames += 1
                local ep = sources.tensor("eval_probs")
                local eo = sources.tensor("eval_output")
                local ei = sources.tensor("eval_result")
                if ep and eo and ei and #ep.values == 120 and #eo.values == 120 and fp_matches(ei.values) then
                    local ef = sources.tensor("eval_fc1")
                    accept_scores(ei)
                    ingest_batch_results(ep.values, eo.values, if ef then ef.values else nil, 12)
                    recompute_cosines_and_flips()
                    publish_flip_states()
                    local target_fa = if #flips > 0 then (flips[selected_flip_idx] or flips[1]).alpha else min_conf_alpha
                    write_morphed(target_fa, mode, img_flip, 0, false)
                    flip_img_alpha = target_fa
                    sweep_stage = "done"
                    submit_live_eval(cur_alpha, mode)
                elseif pending_wait_frames > 90 then
                    submit_batch_eval(cur_alpha, pending_alphas, mode)
                end
            elseif sweep_stage == "done" then
                if cur_alpha ~= last_sent_live_alpha then
                    submit_live_eval(cur_alpha, mode)
                end
                if scored_alpha ~= cur_alpha then
                    local result = sources.tensor("eval_result")
                    if result and result.shape[1] == 1 then accept_scores(result) end
                    pending_wait_frames += 1
                    if scored_alpha ~= cur_alpha and pending_wait_frames > 90 then
                        submit_live_eval(cur_alpha, mode)
                    end
                end
            end
        end

        if sweep_stage ~= "done" then
            if ctx.viewer_only then
                ui.text_muted("Connect the run to scan the digit pair.")
                return
            end
            -- Each refinement depends on the boundaries found in the previous pass.
            if ctx.can_evaluate then ui.scan_progress() end
        end

        local active_flip: FlipPoint? = if #flips > 0 then (flips[selected_flip_idx] or flips[1]) else nil
        if active_flip and math.abs(active_flip.alpha - flip_img_alpha) > 1e-5 then
            write_morphed(active_flip.alpha, mode, img_flip, 0, false)
            flip_img_alpha = active_flip.alpha
        end

        local ta, _pa, _ca, idx_a = read_meta(meta_vals, slot_a)
        local tb, _pb, _cb, idx_b = read_meta(meta_vals, slot_b)

        -- ROW 1: Top Controls Strip & Exact Flip Readout
        if ui.small_button("A 0.0") then
            playing = false
            state.set("morph_alpha", 0.0)
        end
        ui.same_line()
        if ui.small_button("-0.01") then
            playing = false
            state.set("morph_alpha", math.clamp(cur_alpha - 0.01, 0.0, 1.0))
        end
        ui.same_line()
        if ui.small_button("-0.001") then
            playing = false
            state.set("morph_alpha", math.clamp(cur_alpha - 0.001, 0.0, 1.0))
        end
        ui.same_line()
        local jump_lbl = if active_flip
            then string.format("Jump Flip %.4f", active_flip.alpha)
            else "Jump Flip --"
        if ui.small_button(jump_lbl) and active_flip then
            playing = false
            state.set("morph_alpha", active_flip.alpha)
        end
        ui.same_line()
        if ui.small_button("+0.001") then
            playing = false
            state.set("morph_alpha", math.clamp(cur_alpha + 0.001, 0.0, 1.0))
        end
        ui.same_line()
        if ui.small_button("+0.01") then
            playing = false
            state.set("morph_alpha", math.clamp(cur_alpha + 0.01, 0.0, 1.0))
        end
        ui.same_line()
        if ui.small_button("B 1.0") then
            playing = false
            state.set("morph_alpha", 1.0)
        end
        ui.same_line()
        if ui.small_button(if playing then "Pause" else "Play") then
            playing = not playing
        end
        ui.same_line()
        local status_txt = if not ctx.can_evaluate then "  Snapshot"
            elseif sweep_stage == "done"
            then string.format("  Exact (%d evals)", #samples)
            elseif sweep_stage == "wait_fine2" or sweep_stage == "need_fine2" then "  Refining 2/2..."
            elseif sweep_stage == "wait_fine1" or sweep_stage == "need_fine1" then "  Refining 1/2..."
            else "  Scanning..."
        ui.text_muted(status_txt)

        local next_alpha, alpha_changed = ui.slider("Morph alpha", cur_alpha, 0.0, 1.0, { format = "%.4f" })
        if alpha_changed then
            playing = false
            state.set("morph_alpha", math.clamp(next_alpha, 0.0, 1.0))
        end

        -- ROW 2: Hero Digit Comparison Canvas + Class-Domain Progress Rail
        local cw = math.max(avail_w, 320.0)
        local hero_h = 158.0
        local box_s = math.clamp(math.floor(cw * 0.088), 62, 84)
        local live_s = math.clamp(math.floor(cw * 0.104), 74, 96)
        local metric_w = math.clamp(math.floor(cw * 0.21), 138, 198)

        local h_inp = canvas.begin("hero_stage", cw, hero_h)
        canvas.rect_filled(0, 0, cw, hero_h, theme.deep)
        canvas.rect(0.5, 0.5, cw - 1.0, hero_h - 1.0, theme.rule_faint, 1.0)

        local top_y = 22.0
        local live_y = 20.0
        local total_cards_w = box_s + live_s + metric_w + box_s + box_s + box_s
        local gap_x = math.max(8.0, (cw - 24.0 - total_cards_w) / 4.0)
        local x_a = 12.0
        local x_cur = x_a + box_s + gap_x
        local x_met = x_cur + live_s + 10.0
        local x_flip = x_met + metric_w + gap_x - 10.0
        local x_diff = x_flip + box_s + gap_x
        local x_b = x_diff + box_s + gap_x

        local has_scores = scored_alpha >= 0.0 and
            (scored_alpha == cur_alpha or (playing and ctx.can_evaluate))
        if not playing and scored_alpha ~= cur_alpha then write_morphed(cur_alpha, mode, img_cur, 0, false) end
        local shown_alpha = if has_scores then scored_alpha else cur_alpha
        local pred_c, pred_p, sec_c, sec_p, logit_margin, ent = compute_top2(live_probs, live_logits)
        local pred_col = if has_scores then class_color(pred_c) else theme.secondary

        -- Card 1: Start A
        canvas.text(x_a + box_s * 0.5, 5.0, string.format("A  digit %d (#%d)", ta, idx_a), class_color(ta), {
            mono = true, size = 11, align_x = 0.5, align_y = 0.0,
        })
        canvas.rect_filled(x_a, top_y, box_s, box_s, theme.ground, { id = "card_a" })
        canvas.image(x_a + 2, top_y + 2, box_s - 4, box_s - 4, td_a, { colormap = "greys", min = 0.0, max = 1.0 })
        canvas.rect(x_a + 0.5, top_y + 0.5, box_s - 1.0, box_s - 1.0, class_color(ta), 2.0)
        canvas.text(x_a + box_s * 0.5, top_y + box_s + 3.0, "alpha = 0.000", theme.secondary, {
            mono = true, size = 10, align_x = 0.5, align_y = 0.0,
        })
        if h_inp.clicked and h_inp.hit == "card_a" then
            playing = false
            state.set("morph_alpha", 0.0)
        end

        -- Arrow A -> Live
        local mid_y = top_y + box_s * 0.5
        canvas.line(x_a + box_s + 4.0, mid_y, x_cur - 6.0, mid_y, theme.rule, 1.5)
        canvas.line(x_cur - 10.0, mid_y - 4.0, x_cur - 5.0, mid_y, theme.rule, 1.5)
        canvas.line(x_cur - 10.0, mid_y + 4.0, x_cur - 5.0, mid_y, theme.rule, 1.5)

        -- Card 2: Live Morphed x(alpha)
        canvas.text(x_cur + live_s * 0.5, 5.0, string.format("Morphed x(%.4f)", shown_alpha), pred_col, {
            mono = true, size = 11, align_x = 0.5, align_y = 0.0,
        })
        canvas.rect_filled(x_cur, live_y, live_s, live_s, theme.ground)
        canvas.image(x_cur + 2, live_y + 2, live_s - 4, live_s - 4, td_cur, { colormap = "greys", min = 0.0, max = 1.0 })
        canvas.rect(x_cur + 1.0, live_y + 1.0, live_s - 2.0, live_s - 2.0, pred_col, 2.5)

        -- Live Prediction Metrics Block beside x(alpha)
        local my = live_y + 1.0
        if has_scores then
            canvas.text(x_met, my, string.format("Pred %d", pred_c), pred_col, {
                mono = true, size = 18, align_x = 0.0, align_y = 0.0,
            })
            canvas.text(x_met + 76.0, my + 3.0, string.format("%.1f%%", pred_p * 100.0), theme.text, {
                mono = true, size = 14, align_x = 0.0, align_y = 0.0,
            })
            canvas.text(x_met, my + 23.0, string.format("2nd  %d   %.1f%%", sec_c, sec_p * 100.0), class_color(sec_c), {
                mono = true, size = 11, align_x = 0.0, align_y = 0.0,
            })
            canvas.text(x_met, my + 38.0, string.format("Margin  +%.1f%%", (pred_p - sec_p) * 100.0), theme.secondary, {
                mono = true, size = 11, align_x = 0.0, align_y = 0.0,
            })
            canvas.text(x_met, my + 53.0, if sec_p > 0 then string.format("Logit dZ +%.2f", logit_margin) else "Logit dZ unavailable", theme.secondary, {
                mono = true, size = 11, align_x = 0.0, align_y = 0.0,
            })
            canvas.text(x_met, my + 68.0, string.format("Entropy  %.2f nats", ent), theme.faint, {
                mono = true, size = 11, align_x = 0.0, align_y = 0.0,
            })
            if active_flip and math.abs(shown_alpha - active_flip.alpha) <= 0.005 then
                canvas.rect_filled(x_met, my + 83.0, 92.0, 15.0, theme.accent)
                canvas.text(x_met + 46.0, my + 90.5, "AT FLIP", theme.ground, {
                    mono = true, size = 10, align_x = 0.5, align_y = 0.5,
                })
            end
        else
            canvas.text(x_met, my + 12.0, "Evaluating...", theme.secondary, {
                mono = true, size = 12, align_x = 0.0, align_y = 0.0,
            })
        end

        -- Card 3: Exact Flip Chimera x(alpha*)
        local flip_hdr = if active_flip
            then string.format("Flip %d->%d", active_flip.from_c, active_flip.to_c)
            else "Min Conf"
        canvas.text(x_flip + box_s * 0.5, 5.0, flip_hdr, theme.accent, {
            mono = true, size = 11, align_x = 0.5, align_y = 0.0,
        })
        canvas.rect_filled(x_flip, top_y, box_s, box_s, theme.ground, { id = "card_flip" })
        if flip_img_alpha >= 0.0 then
            canvas.image(x_flip + 2, top_y + 2, box_s - 4, box_s - 4, td_flip, {
                colormap = "greys", min = 0.0, max = 1.0,
            })
        end
        local flip_border = if h_inp.hit == "card_flip" then theme.text else theme.accent
        canvas.rect(x_flip + 0.5, top_y + 0.5, box_s - 1.0, box_s - 1.0, flip_border, 2.0)
        local flip_sub = if active_flip
            then string.format("a* = %.4f", active_flip.alpha)
            elseif flip_img_alpha >= 0.0 then string.format("a = %.3f", flip_img_alpha)
            elseif ctx.can_evaluate then "scanning" else "No evaluation"
        canvas.text(x_flip + box_s * 0.5, top_y + box_s + 3.0, flip_sub, theme.accent, {
            mono = true, size = 10, align_x = 0.5, align_y = 0.0,
        })
        if h_inp.clicked and h_inp.hit == "card_flip" and active_flip then
            playing = false
            state.set("morph_alpha", active_flip.alpha)
        end

        -- Card 4: Pixel Delta (B - A) in dark-centered diverging berlin colormap
        canvas.text(x_diff + box_s * 0.5, 5.0, "Delta B - A", theme.secondary, {
            mono = true, size = 11, align_x = 0.5, align_y = 0.0,
        })
        canvas.rect_filled(x_diff, top_y, box_s, box_s, theme.ground)
        canvas.image(x_diff + 2, top_y + 2, box_s - 4, box_s - 4, td_diff, {
            colormap = "berlin", min = -1.0, max = 1.0,
        })
        canvas.rect(x_diff + 0.5, top_y + 0.5, box_s - 1.0, box_s - 1.0, theme.rule, 1.0)
        canvas.text(x_diff + box_s * 0.5, top_y + box_s + 3.0, "-A  /  +B", theme.secondary, {
            mono = true, size = 10, align_x = 0.5, align_y = 0.0,
        })

        -- Card 5: Target B
        canvas.text(x_b + box_s * 0.5, 5.0, string.format("B  digit %d (#%d)", tb, idx_b), class_color(tb), {
            mono = true, size = 11, align_x = 0.5, align_y = 0.0,
        })
        canvas.rect_filled(x_b, top_y, box_s, box_s, theme.ground, { id = "card_b" })
        canvas.image(x_b + 2, top_y + 2, box_s - 4, box_s - 4, td_b, { colormap = "greys", min = 0.0, max = 1.0 })
        canvas.rect(x_b + 0.5, top_y + 0.5, box_s - 1.0, box_s - 1.0, class_color(tb), 2.0)
        canvas.text(x_b + box_s * 0.5, top_y + box_s + 3.0, "alpha = 1.000", theme.secondary, {
            mono = true, size = 10, align_x = 0.5, align_y = 0.0,
        })
        if h_inp.clicked and h_inp.hit == "card_b" then
            playing = false
            state.set("morph_alpha", 1.0)
        end

        -- Interactive Class-Domain Progress Rail along bottom of hero canvas
        local rail_x0 = 26.0
        local rail_w = math.max(cw - 52.0, 120.0)
        local rail_y = hero_h - 22.0
        local rail_h = 12.0

        canvas.text(rail_x0 - 6.0, rail_y + rail_h * 0.5, "0", theme.faint, {
            mono = true, size = 10, align_x = 1.0, align_y = 0.5,
        })
        canvas.text(rail_x0 + rail_w + 6.0, rail_y + rail_h * 0.5, "1", theme.faint, {
            mono = true, size = 10, align_x = 0.0, align_y = 0.5,
        })

        canvas.rect_filled(rail_x0, rail_y, rail_w, rail_h, theme.plate, { id = "morph_rail", hit_padding = 6.0 })
        if #samples >= 2 then
            for i = 1, #samples - 1 do
                local s0 = samples[i]
                local s1 = samples[i + 1]
                local sx0 = rail_x0 + s0.a * rail_w
                local sx1 = rail_x0 + s1.a * rail_w
                local seg_w = math.max(sx1 - sx0, 1.0)
                canvas.rect_filled(sx0, rail_y, seg_w, rail_h, theme.with_alpha(class_color(s0.pred), 205))
            end
        end
        canvas.rect(rail_x0, rail_y, rail_w, rail_h, theme.rule, 1.0)

        for fi = 1, #flips do
            local f = flips[fi]
            local fx = rail_x0 + f.alpha * rail_w
            canvas.line(fx, rail_y - 3.0, fx, rail_y + rail_h + 3.0, theme.accent, 2.0)
            canvas.circle_filled(fx, rail_y + rail_h * 0.5, 4.0, theme.accent)
        end

        local cur_rx = rail_x0 + cur_alpha * rail_w
        canvas.line(cur_rx, rail_y - 5.0, cur_rx, rail_y + rail_h + 5.0, theme.text, 2.0)
        canvas.circle_filled(cur_rx, rail_y - 5.0, 3.0, theme.text)

        local lp = canvas.local_pointer()
        local rx, _ry, rail = canvas.drag("morph_rail", math.clamp(lp.x, rail_x0, rail_x0 + rail_w), rail_y + rail_h / 2, {
            radius = rail_h, axis = "x", min_x = rail_x0, max_x = rail_x0 + rail_w,
        })
        if rail.started then rail_start_alpha = cur_alpha end
        if rail.active or rail.changed or rail.cancelled then
            playing = false
            state.set("morph_alpha", if rail.cancelled then rail_start_alpha else (rx - rail_x0) / rail_w)
        end

        canvas.finish()

        -- ROW 3: 9-Frame Interactive Morph Filmstrip with Flip Boundary Marker
        local strip_gap = 6.0
        local strip_pad = 10.0
        local tile_s = math.clamp(math.floor((cw - strip_pad * 2.0 - strip_gap * (FILM_COUNT - 1)) / FILM_COUNT), 40, 60)
        local strip_h = tile_s + 24.0
        local strip_total_w = tile_s * FILM_COUNT + strip_gap * (FILM_COUNT - 1)
        local strip_x0 = math.floor((cw - strip_total_w) * 0.5)

        local f_inp = canvas.begin("filmstrip", cw, strip_h)
        canvas.rect_filled(0, 0, cw, strip_h, theme.deep)
        canvas.rect(0.5, 0.5, cw - 1.0, strip_h - 1.0, theme.rule_faint, 1.0)

        for i = 1, FILM_COUNT do
            local fa = film_alphas[i]
            local tx = strip_x0 + (i - 1) * (tile_s + strip_gap)
            local ty = 4.0
            local hit_id = "film_" .. tostring(i)
            local fp_cls, _fp_prob = sample_pred_at(fa)
            local fcol = if fp_cls >= 0 then class_color(fp_cls) else theme.rule
            local is_near = math.abs(cur_alpha - fa) <= 0.045
            local is_hov = (f_inp.hit == hit_id)

            canvas.rect_filled(tx, ty, tile_s, tile_s, theme.ground, { id = hit_id })
            canvas.image(tx + 1, ty + 1, tile_s - 2, tile_s - 2, film_tds[i], {
                colormap = "greys", min = 0.0, max = 1.0,
            })

            if is_near then
                canvas.rect(tx + 0.5, ty + 0.5, tile_s - 1.0, tile_s - 1.0, theme.text, 2.0)
            elseif is_hov then
                canvas.rect(tx + 0.5, ty + 0.5, tile_s - 1.0, tile_s - 1.0, theme.accent, 1.5)
            else
                canvas.rect(tx + 0.5, ty + 0.5, tile_s - 1.0, tile_s - 1.0, theme.with_alpha(fcol, 160), 1.0)
            end

            canvas.rect_filled(tx, ty + tile_s + 2.0, tile_s, 3.0, fcol)
            local cap = if fp_cls >= 0
                then string.format("%.2f · %d", fa, fp_cls)
                else string.format("%.2f", fa)
            canvas.text(tx + tile_s * 0.5, ty + tile_s + 7.0, cap, if is_near then theme.text else theme.secondary, {
                mono = true, size = 10, align_x = 0.5, align_y = 0.0,
            })

            if f_inp.clicked and is_hov then
                playing = false
                state.set("morph_alpha", fa)
            end
        end

        local center_x0 = strip_x0 + tile_s * 0.5
        local center_span = (FILM_COUNT - 1) * (tile_s + strip_gap)
        for fi = 1, #flips do
            local fx = center_x0 + flips[fi].alpha * center_span
            canvas.line(fx, 1.0, fx, strip_h - 1.0, theme.accent, 2.0)
            canvas.circle_filled(fx, 5.0, 3.5, theme.accent)
        end

        canvas.finish()

        -- ROW 4: Plot Toolbar + Interactive Trajectory Plot
        local next_pm, pm_changed = ui.segmented("##plot_mode", plot_mode, PLOT_MODES)
        if pm_changed then
            plot_mode = next_pm
            state.set("plot_mode", next_pm)
        end
        ui.same_line()
        local next_zoom, z_changed = ui.checkbox("Zoom Flip", zoom_flip)
        if z_changed then
            zoom_flip = next_zoom
            state.set("zoom_flip", next_zoom)
        end

        if #flips > 1 then
            for fi = 1, math.min(#flips, 4) do
                local f = flips[fi]
                ui.same_line()
                local flbl = string.format("Flip %d: %.3f (%d->%d)", fi, f.alpha, f.from_c, f.to_c)
                if ui.small_button(flbl) then
                    selected_flip_idx = fi
                    publish_flip_states()
                    playing = false
                    state.set("morph_alpha", f.alpha)
                end
            end
        elseif active_flip then
            ui.same_line()
            ui.text_mono(string.format("  FLIP %d -> %d @ alpha* = %.4f (p* = %.1f%%)",
                active_flip.from_c, active_flip.to_c, active_flip.alpha, active_flip.prob * 100.0))
        end

        local _, rem_h = ui.avail_size()
        local bars_h = 104.0
        local plot_h = math.clamp(rem_h - bars_h - 8.0, 92.0, 420.0)

        local x_lo = 0.0
        local x_hi = 1.0
        if zoom_flip and active_flip then
            local half_win = 0.04
            x_lo = math.max(0.0, active_flip.alpha - half_win)
            x_hi = math.min(1.0, active_flip.alpha + half_win)
            if x_hi - x_lo < 0.01 then
                x_lo = 0.0
                x_hi = 1.0
            end
        end

        local y_lo = -0.04
        local y_hi = 1.06
        local y_lbl = "Probability"
        local plot_title = "Class Probabilities Across Morph"
        if plot_mode == 2 then
            y_lo = -14.0
            y_hi = 14.0
            y_lbl = "Log-Prob / Margin"
            plot_title = "Log-Probabilities & Decision Margin"
        elseif plot_mode == 3 then
            y_lo = -0.1
            y_hi = 1.15
            y_lbl = "Cosine Sim / Speed"
            plot_title = "Hidden Layer (fc1) Representation Drift"
        end

        if plot.begin(plot_title, {
            width = cw,
            height = plot_h,
            x_label = "Morph alpha (0 = Start A, 1 = Target B)",
            y_label = y_lbl,
            x_min = x_lo,
            x_max = x_hi,
            y_min = y_lo,
            y_max = y_hi,
            legend = true,
        }) then
            if #samples >= 2 then
                local xs: { number } = table.create(#samples, 0.0)
                for i = 1, #samples do
                    xs[i] = samples[i].a
                end

                if plot_mode == 1 then
                    plot.hline("50%", { 0.5 }, { color = theme.rule, line_weight = 1.0 })

                    local active_cls: { boolean } = table.create(10, false)
                    active_cls[ta + 1] = true
                    active_cls[tb + 1] = true
                    for fi = 1, #flips do
                        active_cls[flips[fi].from_c + 1] = true
                        active_cls[flips[fi].to_c + 1] = true
                    end
                    for i = 1, #samples do
                        local s = samples[i]
                        for c = 0, 9 do
                            if (s.probs[c + 1] or 0.0) >= 0.03 then
                                active_cls[c + 1] = true
                            end
                        end
                    end

                    for c = 0, 9 do
                        if active_cls[c + 1] then
                            local ys: { number } = table.create(#samples, 0.0)
                            for i = 1, #samples do
                                ys[i] = samples[i].probs[c + 1] or 0.0
                            end
                            local is_end = (c == ta or c == tb)
                            plot.line(string.format("digit %d", c), xs, ys, {
                                color = class_color(c),
                                line_weight = if is_end then 2.6 else 1.8,
                            })
                        end
                    end
                elseif plot_mode == 2 then
                    plot.hline("margin = 0", { 0.0 }, { color = theme.rule, line_weight = 1.2 })
                    local c_from = if active_flip then active_flip.from_c else ta
                    local c_to = if active_flip then active_flip.to_c else tb

                    local y_from: { number } = table.create(#samples, 0.0)
                    local y_to: { number } = table.create(#samples, 0.0)
                    local y_margin: { number } = table.create(#samples, 0.0)
                    for i = 1, #samples do
                        local lf = samples[i].logits[c_from + 1] or 0.0
                        local lt = samples[i].logits[c_to + 1] or 0.0
                        y_from[i] = math.clamp(lf, -20.0, 2.0)
                        y_to[i] = math.clamp(lt, -20.0, 2.0)
                        y_margin[i] = math.clamp(lf - lt, -13.5, 13.5)
                    end
                    plot.line(string.format("log p(%d)", c_from), xs, y_from, {
                        color = class_color(c_from), line_weight = 1.8,
                    })
                    plot.line(string.format("log p(%d)", c_to), xs, y_to, {
                        color = class_color(c_to), line_weight = 1.8,
                    })
                    plot.line(string.format("margin %d - %d", c_from, c_to), xs, y_margin, {
                        color = theme.accent, line_weight = 2.6,
                    })
                else
                    local y_ca: { number } = table.create(#samples, 0.0)
                    local y_cb: { number } = table.create(#samples, 0.0)
                    local y_spd: { number } = table.create(#samples, 0.0)
                    local max_spd = 1e-6
                    for i = 1, #samples do
                        y_ca[i] = samples[i].fc1_cos_a
                        y_cb[i] = samples[i].fc1_cos_b
                        if i > 1 then
                            local v0 = samples[i - 1].fc1_vec
                            local v1 = samples[i].fc1_vec
                            local da = samples[i].a - samples[i - 1].a
                            if v0 and v1 and da > 1e-5 then
                                local sq = 0.0
                                for j = 1, 128 do
                                    local d = v1[j] - v0[j]
                                    sq += d * d
                                end
                                local spd = math.sqrt(sq) / da
                                y_spd[i] = spd
                                if spd > max_spd then
                                    max_spd = spd
                                end
                            end
                        end
                    end
                    y_spd[1] = y_spd[2] or 0.0
                    for i = 1, #samples do
                        y_spd[i] = y_spd[i] / max_spd
                    end
                    plot.line(string.format("cos(fc1, A:%d)", ta), xs, y_ca, {
                        color = class_color(ta), line_weight = 2.4,
                    })
                    plot.line(string.format("cos(fc1, B:%d)", tb), xs, y_cb, {
                        color = class_color(tb), line_weight = 2.4,
                    })
                    plot.line("norm ||d(fc1)/da||", xs, y_spd, {
                        color = theme.secondary, line_weight = 1.6,
                    })
                end

                local lim = plot.limits()
                local flip_xs: { number } = {}
                for fi = 1, #flips do
                    flip_xs[fi] = flips[fi].alpha
                end
                if #flip_xs > 0 then
                    plot.vline("Flip alpha*", flip_xs, { color = theme.accent, line_weight = 2.0 })
                end

                for fi = 1, #flips do
                    local f = flips[fi]
                    if f.alpha >= lim.x_min and f.alpha <= lim.x_max then
                        local mark_y = if plot_mode == 1 then f.prob elseif plot_mode == 2 then 0.0 else 0.5
                        local px, py = plot.plot_to_pixels(f.alpha, mark_y)
                        canvas.circle_filled(px, py, 5.0, theme.accent)
                        canvas.circle(px, py, 7.5, theme.text, 1.5)

                        local lbl = string.format("FLIP %d->%d @ %.4f", f.from_c, f.to_c, f.alpha)
                        local box_w = math.max(146.0, #lbl * 7.4 + 12.0)
                        local top_px, top_py = plot.plot_to_pixels(f.alpha, lim.y_max)
                        local on_right = f.alpha < (lim.x_min + lim.x_max) * 0.58
                        local tx = if on_right then top_px + 6.0 else top_px - box_w - 6.0
                        local ty = top_py + 6.0 + (fi - 1) * 19.0
                        canvas.rect_filled(tx - 3.0, ty - 2.0, box_w, 16.0, theme.with_alpha(theme.ground, 225))
                        canvas.rect(tx - 3.0, ty - 2.0, box_w, 16.0, theme.accent, 1.0)
                        canvas.text(tx, ty, lbl, theme.accent, true)
                    end
                end

                if has_scores and shown_alpha >= lim.x_min and shown_alpha <= lim.x_max then
                    if plot_mode == 1 then
                        local lx, ly = plot.plot_to_pixels(shown_alpha, pred_p)
                        canvas.circle_filled(lx, ly, 4.5, pred_col)
                        canvas.circle(lx, ly, 6.0, theme.text, 1.5)
                    elseif plot_mode == 2 then
                        local c_from = if active_flip then active_flip.from_c else ta
                        local c_to = if active_flip then active_flip.to_c else tb
                        if live_probs[c_from + 1] > 0 and live_probs[c_to + 1] > 0 then
                            local cur_m = math.clamp((live_logits[c_from + 1] or 0.0) - (live_logits[c_to + 1] or 0.0), -13.5, 13.5)
                            local lx, ly = plot.plot_to_pixels(shown_alpha, cur_m)
                            canvas.circle_filled(lx, ly, 4.5, theme.accent)
                            canvas.circle(lx, ly, 6.0, theme.text, 1.5)
                        end
                    end
                end
            end

            local drag_a, dragged = plot.drag_line_x(1, shown_alpha, { color = theme.text, thickness = 2.0 })
            if dragged then
                playing = false
                state.set("morph_alpha", math.clamp(drag_a, 0.0, 1.0))
            end

            local clicked, click_x, _click_y = plot.clicked(0)
            if clicked and not dragged then
                playing = false
                state.set("morph_alpha", math.clamp(click_x, 0.0, 1.0))
            end

            plot.finish()
        end

        if has_scores then
            canvas.begin("prob_bars", cw, bars_h)
            class_bars.draw(0, 0, cw, bars_h, live_probs, {
                index_base = 0, true_class = if shown_alpha == 0 then ta elseif shown_alpha == 1 then tb else nil,
                pred_class = pred_c, title = "Live Probabilities", orientation = "vertical",
            })
            canvas.finish()
        else
            ui.text_muted(if ctx.can_evaluate then "Scores pending." else "No model scores")
        end
    end,
}
