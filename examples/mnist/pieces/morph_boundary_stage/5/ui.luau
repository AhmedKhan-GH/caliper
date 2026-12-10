--!strict
-- Linear mode: the blend of mixup, x = lambda * x_i + (1 - lambda) * x_j with lambda = 1 - alpha, Zhang, Cisse, Dauphin and Lopez-Paz, ICLR 2018.
local PLOT_MODES: { string } = { "Probabilities", "Logits & Margin", "fc1 Drift" }

type MorphSample = {
    a: number,
    probs: { number },
    logits: { number },
    pred: number,
    fc1_cos_a: number,
    fc1_cos_b: number,
    fc1_vec: { number }?,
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

-- Double-buffered filmstrip tiles keep the previous complete 9-frame strip on screen while a new input
-- rebuilds FILM_PER_FRAME tiles per frame, then swap all 9 tiles in one frame.
local film_alphas: { number } = {}
local shown_film_tds: { TensorData } = {}
local staging_film_tds: { TensorData } = {}
for i = 1, FILM_COUNT do
    film_alphas[i] = (i - 1) / (FILM_COUNT - 1)
    shown_film_tds[i] = { shape = { 28, 28 }, dtype = "f32", values = table.create(784, 0.0) }
    staging_film_tds[i] = { shape = { 28, 28 }, dtype = "f32", values = table.create(784, 0.0) }
end
local shown_has_film = false
local staging_film_ready = false
local filmstrip_next = FILM_COUNT + 1 -- next tile to rebuild, above FILM_COUNT when the strip is current
local FILM_PER_FRAME = 3
local film_pred: { number } = {}
local film_pred_version = -1

-- Rows of the current input, normalized and rounded to float32 once, by alpha.
local row_cache: { [string]: buffer } = {}
local row_scratch: { number } = table.create(784, 0.0)
local ROWS_PER_FRAME = 15 -- the largest number of new rows of one stage, as the old sweep computed in one frame

-- The scan. Each request holds every alpha of the curve so far, so each reply is one curve at one model step.
-- Once a complete curve is on screen, subsequent pair/mode/rescan or live-step scans build into work_* and
-- replace the shown curve in one frame when the scan completes.
local COARSE_COUNT = 15
local FINE_ONE_COUNT = 12
local FINE_TWO_COUNT = 11
local SCAN_ROWS_MAX = 1 + COARSE_COUNT + FINE_ONE_COUNT + FINE_TWO_COUNT
local scan_stage = 1 -- stage of the next request: 1 coarse, 2 first refinement, 3 second refinement, 4 complete
local scan_alphas: { number } = {}
local scan_brackets: { { number } } = {}
local curve_step = -1
local work_curve_step = -1
local curve_version = 0
local curve_exact = false
local recomputing_curve = false
local last_run_state: string? = nil
local detached = false
local shown_slot_a = -1
local shown_slot_b = -1
local shown_mode = ""
local adopt_generation = -1
local adopt_result: TensorData? = nil

type Request = {
    kind: string,
    stage: number,
    alphas: { number },
    rows: number,
    sent: buffer,
    live_alpha: number,
    result_generation: number,
    step: number,
    waited: number,
    matched: boolean,
    matched_generation: number,
    retired: boolean,
}
type Job = { kind: string, stage: number, alphas: { number } }
local live_due = false
local observed_generation = 0
local request: Request? = nil
local prep: Job? = nil

local last_cur_alpha = -1.0
local flip_img_alpha = -1.0

local samples: { MorphSample } = {}
local flips: { FlipPoint } = {}
local selected_flip_idx = 1
local min_conf_alpha = 0.5

local work_samples: { MorphSample } = {}
local work_flips: { FlipPoint } = {}
local work_min_conf_alpha = 0.5
local work_fc1_a_vec: { number }? = nil
local work_fc1_b_vec: { number }? = nil

-- The last scored image: its probabilities, logits, alpha and model step. It stays until the next score replaces it.
local live_probs: { number } = table.create(10, 0.0)
local live_logits: { number } = table.create(10, 0.0)
local scored_alpha = -1.0
local scored_step = -1
local scored_matches_active = false
local top_c, top_p, second_c, second_p, logit_gap, entropy = 0, 0.0, 1, 0.0, 0.0, 0.0

local playing = false
local rail_start_alpha = 0.48
local play_dir = 1.0

-- Plot arrays of the shown curve, built once per curve, plot mode and flip choice.
type PlotCache = {
    key: string,
    xs: { number },
    class_ys: { { number }? },
    from_c: number,
    to_c: number,
    y_from: { number },
    y_to: { number },
    y_margin: { number },
    y_ca: { number },
    y_cb: { number },
    y_spd: { number },
}
local plot_cache: PlotCache? = nil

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


local function alpha_key(alpha: number): string
    return string.format("%.9f", alpha)
end

local function coarse_alphas(): { number }
    local out: { number } = {}
    for k = 0, COARSE_COUNT - 1 do
        out[k + 1] = k / (COARSE_COUNT - 1)
    end
    return out
end

-- The normalized float32 row of one alpha of the current input, computed once.
local function row_for(alpha: number): buffer
    local key = alpha_key(alpha)
    local cached = row_cache[key]
    if cached then
        return cached
    end
    write_morphed(alpha, active_mode, row_scratch, 0, true)
    local row = buffer.create(784 * 4)
    for p = 1, 784 do
        buffer.writef32(row, (p - 1) * 4, row_scratch[p])
    end
    row_cache[key] = row
    return row
end

-- Computes at most ROWS_PER_FRAME missing rows, so that no frame carries a whole sweep.
local function prepare_rows(alphas: { number }): boolean
    local budget = ROWS_PER_FRAME
    for i = 1, #alphas do
        if not row_cache[alpha_key(alphas[i])] then
            if budget == 0 then
                return false
            end
            row_for(alphas[i])
            budget -= 1
        end
    end
    return true
end

-- The request holds the live image in row 0 and the alphas of the job after it, as float32 values.
local function send_request(job: Job, live_alpha: number, result_generation: number, step: number): ()
    local rows = #job.alphas + 1
    local sent = buffer.create(rows * 784 * 4)
    write_morphed(live_alpha, active_mode, row_scratch, 0, true)
    for p = 1, 784 do
        buffer.writef32(sent, (p - 1) * 4, row_scratch[p])
    end
    for k = 1, #job.alphas do
        buffer.copy(sent, k * 784 * 4, row_cache[alpha_key(job.alphas[k])] :: buffer, 0, 784 * 4)
    end
    local values: { number } = table.create(rows * 784, 0.0)
    for i = 1, rows * 784 do
        values[i] = buffer.readf32(sent, (i - 1) * 4)
    end
    cmd.run("run.eval", { shape = { rows, 1, 28, 28 }, values = values })
    request = {
        kind = job.kind,
        stage = job.stage,
        alphas = job.alphas,
        rows = rows,
        sent = sent,
        live_alpha = live_alpha,
        result_generation = result_generation,
        step = step,
        waited = 0,
        matched = false,
        matched_generation = 0,
        retired = false,
    }
end

-- A reply belongs to a request only when every echoed input row equals the sent row bit for bit, and every
-- row holds the same model step.
local function reply_matches(result: TensorData, req: Request): boolean
    local rows = req.rows
    if result.truncated or #result.shape ~= 2 or result.shape[1] ~= rows or result.shape[2] ~= 795
        or #result.values ~= rows * 795 then
        return false
    end
    local v = result.values
    local step = v[1]
    if step ~= step or step < req.step then
        return false
    end
    for r = 0, rows - 1 do
        local base = r * 795
        if v[base + 1] ~= step then
            return false
        end
        local offset = r * 784 * 4
        for i = 1, 784 do
            if v[base + 1 + i] ~= buffer.readf32(req.sent, offset + (i - 1) * 4) then
                return false
            end
        end
        for c = 1, 10 do
            local p = v[base + 785 + c]
            if p ~= p or p < 0 or p > 1 then
                return false
            end
        end
    end
    return true
end

local function score_live(result: TensorData, alpha: number): ()
    local top1, p1, top2, p2 = 0, -1.0, 1, -1.0
    local ent = 0.0
    for c = 1, 10 do
        local p = result.values[785 + c]
        live_probs[c] = p
        -- For a softmax, log probability differences equal logit differences.
        live_logits[c] = math.log(math.max(p, 1e-38))
        if p > 1e-12 then
            ent -= p * math.log(p)
        end
        if p > p1 then
            top2, p2 = top1, p1
            top1, p1 = c - 1, p
        elseif p > p2 then
            top2, p2 = c - 1, p
        end
    end
    top_c, top_p, second_c, second_p = top1, p1, top2, p2
    logit_gap = live_logits[top1 + 1] - live_logits[top2 + 1]
    entropy = ent
    scored_alpha = alpha
    scored_step = result.values[1]
    scored_matches_active = true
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

local function recompute_work_cosines_and_flips(): ()
    table.sort(work_samples, function(x: MorphSample, y: MorphSample): boolean
        return x.a < y.a
    end)

    local dedup: { MorphSample } = {}
    for i = 1, #work_samples do
        local s = work_samples[i]
        if #dedup == 0 or math.abs(s.a - dedup[#dedup].a) > 1e-6 then
            dedup[#dedup + 1] = s
        else
            dedup[#dedup] = s
        end
    end
    work_samples = dedup

    if #work_samples > 0 then
        if work_samples[1].a <= 1e-4 and work_samples[1].fc1_vec then
            work_fc1_a_vec = work_samples[1].fc1_vec
        end
        if work_samples[#work_samples].a >= 1.0 - 1e-4 and work_samples[#work_samples].fc1_vec then
            work_fc1_b_vec = work_samples[#work_samples].fc1_vec
        end
    end

    local lowest_p = 2.0
    work_min_conf_alpha = 0.5
    for i = 1, #work_samples do
        local s = work_samples[i]
        if s.fc1_vec and work_fc1_a_vec and work_fc1_b_vec then
            s.fc1_cos_a = cosine_sim(s.fc1_vec, work_fc1_a_vec)
            s.fc1_cos_b = cosine_sim(s.fc1_vec, work_fc1_b_vec)
        end
        local sp = s.probs[s.pred + 1] or 0.0
        if sp < lowest_p then
            lowest_p = sp
            work_min_conf_alpha = s.a
        end
    end

    local found: { FlipPoint } = {}
    for i = 1, #work_samples - 1 do
        local s0 = work_samples[i]
        local s1 = work_samples[i + 1]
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
    work_flips = found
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
    local n_flips = #work_flips
    if n_flips == 0 then
        return out
    end
    local per = math.max(2, math.floor(n_points / n_flips))
    for fi = 1, n_flips do
        local f = work_flips[fi]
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

-- Takes the rows of one reply into the working curve. The probabilities, the logits and the fc1 values of a row
-- belong to the alpha of that row, and the model step is the step of the reply.
local function take_work_curve(result: TensorData, req: Request, ep: TensorData, eo: TensorData, ef: TensorData?): ()
    local has_fc1 = (ef ~= nil and #ef.values >= req.rows * 128)
    local fresh: { MorphSample } = {}
    for k = 1, req.rows - 1 do
        local row_p = k * 10
        local probs: { number } = table.create(10, 0.0)
        local logits: { number } = table.create(10, 0.0)
        local best_c = 0
        local best_p = -1.0
        for c = 0, 9 do
            local pv = ep.values[row_p + c + 1]
            probs[c + 1] = pv
            logits[c + 1] = eo.values[row_p + c + 1]
            if pv > best_p then
                best_p = pv
                best_c = c
            end
        end
        local fc1_v: { number }? = nil
        if has_fc1 and ef then
            local fbase = k * 128
            local v: { number } = table.create(128, 0.0)
            for j = 1, 128 do
                v[j] = ef.values[fbase + j]
            end
            fc1_v = v
        end
        fresh[#fresh + 1] = {
            a = req.alphas[k],
            probs = probs,
            logits = logits,
            pred = best_c,
            fc1_cos_a = 0.0,
            fc1_cos_b = 0.0,
            fc1_vec = fc1_v,
        }
    end
    work_samples = fresh
    work_fc1_a_vec = nil
    work_fc1_b_vec = nil
    recompute_work_cosines_and_flips()
    work_curve_step = result.values[1]
end

-- Each bracket that an earlier reply chose must still hold a change of the predicted class.
local function brackets_hold(): boolean
    for _, bracket in scan_brackets do
        local changed = false
        local previous = -1
        for i = 1, #work_samples do
            local s = work_samples[i]
            if s.a >= bracket[1] - 1e-9 and s.a <= bracket[2] + 1e-9 then
                if previous >= 0 and s.pred ~= previous then
                    changed = true
                end
                previous = s.pred
            end
        end
        if not changed then
            return false
        end
    end
    return true
end

local function flip_brackets(): { { number } }
    local out: { { number } } = {}
    for i = 1, #work_flips do
        out[i] = { work_flips[i].lo, work_flips[i].hi }
    end
    return out
end

local function restart_scan(): ()
    scan_stage = 1
    scan_alphas = coarse_alphas()
    scan_brackets = {}
end

local function show_flip_image(mode: string): ()
    local target = if #flips > 0 then (flips[selected_flip_idx] or flips[1]).alpha else min_conf_alpha
    write_morphed(target, mode, img_flip, 0, false)
    flip_img_alpha = target
end

local function promote_staged_filmstrip(): ()
    for i = 1, FILM_COUNT do
        table.move(staging_film_tds[i].values, 1, 784, 1, shown_film_tds[i].values)
    end
    shown_has_film = true
    staging_film_ready = false
end

local function commit_work_curve(): ()
    samples = work_samples
    flips = work_flips
    min_conf_alpha = work_min_conf_alpha
    if shown_slot_a ~= active_slot_a or shown_slot_b ~= active_slot_b or shown_mode ~= active_mode or selected_flip_idx > #flips then
        selected_flip_idx = 1
    end
    curve_step = work_curve_step
    curve_version += 1
    curve_exact = (scan_stage == 4)
    shown_slot_a = active_slot_a
    shown_slot_b = active_slot_b
    shown_mode = active_mode
    recomputing_curve = false
    if filmstrip_next <= FILM_COUNT then
        for i = filmstrip_next, FILM_COUNT do
            write_morphed(film_alphas[i], active_mode, staging_film_tds[i].values, 0, false)
        end
        filmstrip_next = FILM_COUNT + 1
        staging_film_ready = true
    end
    if staging_film_ready then
        promote_staged_filmstrip()
    end
    publish_flip_states()
    show_flip_image(active_mode)
end

local function finish_scan(): ()
    scan_stage = 4
    live_due = true
    scan_brackets = {}
end

-- The next stage after a reply. The place to refine comes from the reply before.
local function advance_scan(stage: number): ()
    if stage >= 2 and not brackets_hold() then
        restart_scan()
        return
    end
    if stage == 1 then
        if #work_flips > 0 then
            scan_brackets = flip_brackets()
            for _, a in build_refinement_alphas(FINE_ONE_COUNT) do
                scan_alphas[#scan_alphas + 1] = a
            end
            scan_stage = 2
        else
            finish_scan()
        end
    elseif stage == 2 then
        scan_brackets = flip_brackets()
        for _, a in build_refinement_alphas(FINE_TWO_COUNT) do
            scan_alphas[#scan_alphas + 1] = a
        end
        scan_stage = 3
    else
        finish_scan()
    end
end

-- Returns false while a companion view of the reply has not arrived.
local function accept_reply(result: TensorData, req: Request): boolean
    if req.rows == 1 then
        if not recomputing_curve then
            score_live(result, req.live_alpha)
        end
        return true
    end
    local ep = sources.tensor("eval_probs")
    local eo = sources.tensor("eval_output")
    if not ep or not eo or #ep.values ~= req.rows * 10 or #eo.values ~= req.rows * 10 then
        return false
    end
    local ef = sources.tensor("eval_fc1")
    take_work_curve(result, req, ep, eo, ef)
    advance_scan(req.stage)
    if not recomputing_curve or scan_stage == 4 then
        score_live(result, req.live_alpha)
        commit_work_curve()
    end
    return true
end

-- A stored reply of this input: one row at the live alpha, or a coarse sweep. It is read, never requested.
local function adopt_stored(result: TensorData): boolean
    local rows = result.shape[1]
    if result.truncated or #result.shape ~= 2 or result.shape[2] ~= 795 or rows == nil or rows < 1
        or #result.values ~= rows * 795 then
        return true
    end
    local coarse = coarse_alphas()
    if rows >= COARSE_COUNT + 1 and not prepare_rows(coarse) then
        return false
    end
    local v = result.values
    local step = v[1]
    local function row_equals(r: number, row: buffer): boolean
        if v[r * 795 + 1] ~= step then
            return false
        end
        for i = 1, 784 do
            if v[r * 795 + 1 + i] ~= buffer.readf32(row, (i - 1) * 4) then
                return false
            end
        end
        return true
    end
    local live_row = buffer.create(784 * 4)
    write_morphed(last_cur_alpha, active_mode, row_scratch, 0, true)
    for p = 1, 784 do
        buffer.writef32(live_row, (p - 1) * 4, row_scratch[p])
    end
    local live_ok = row_equals(0, live_row)
    local curve_ok = rows >= COARSE_COUNT + 1
    if curve_ok then
        for k = 1, COARSE_COUNT do
            if not row_equals(k, row_cache[alpha_key(coarse[k])] :: buffer) then
                curve_ok = false
                break
            end
        end
    end
    if live_ok then
        score_live(result, last_cur_alpha)
    end
    if curve_ok then
        local ep = sources.tensor("eval_probs")
        local eo = sources.tensor("eval_output")
        if ep and eo and #ep.values == rows * 10 and #eo.values == rows * 10 then
            local ef = sources.tensor("eval_fc1")
            local req_like: Request = {
                kind = "stored", stage = 1, alphas = coarse, rows = COARSE_COUNT + 1, sent = live_row, live_alpha = last_cur_alpha,
                result_generation = 0, step = step, waited = 0, matched = true, matched_generation = 0, retired = false,
            }
            take_work_curve(result, req_like, ep, eo, ef)
            commit_work_curve()
        end
    end
    return true
end

local function build_film_pred(): ()
    for i = 1, FILM_COUNT do
        local cls = sample_pred_at(film_alphas[i])
        film_pred[i] = cls
    end
    film_pred_version = curve_version
end

local function rebuild_filmstrip_step(mode: string): ()
    local last = math.min(filmstrip_next + FILM_PER_FRAME - 1, FILM_COUNT)
    for i = filmstrip_next, last do
        write_morphed(film_alphas[i], mode, staging_film_tds[i].values, 0, false)
    end
    filmstrip_next = last + 1
    if filmstrip_next > FILM_COUNT then
        staging_film_ready = true
        if not recomputing_curve then
            promote_staged_filmstrip()
        end
    end
end

-- The arrays of the trajectory plot are built once per curve, plot mode and flip choice, not per frame.
local function plot_cache_for(plot_mode: number, active_flip: FlipPoint?, ta: number, tb: number): PlotCache
    local from_c = if active_flip then active_flip.from_c else ta
    local to_c = if active_flip then active_flip.to_c else tb
    local key = string.format("%d:%d:%d:%d:%d", curve_version, plot_mode, from_c, to_c, selected_flip_idx)
    local cached = plot_cache
    if cached and cached.key == key then
        return cached
    end
    local n = #samples
    local built: PlotCache = {
        key = key,
        xs = table.create(n, 0.0),
        class_ys = {},
        from_c = from_c,
        to_c = to_c,
        y_from = {},
        y_to = {},
        y_margin = {},
        y_ca = {},
        y_cb = {},
        y_spd = {},
    }
    for i = 1, n do
        built.xs[i] = samples[i].a
    end
    if plot_mode == 1 then
        local active_cls: { boolean } = table.create(10, false)
        active_cls[ta + 1] = true
        active_cls[tb + 1] = true
        for fi = 1, #flips do
            active_cls[flips[fi].from_c + 1] = true
            active_cls[flips[fi].to_c + 1] = true
        end
        for i = 1, n do
            for c = 0, 9 do
                if (samples[i].probs[c + 1] or 0.0) >= 0.03 then
                    active_cls[c + 1] = true
                end
            end
        end
        for c = 0, 9 do
            if active_cls[c + 1] then
                local ys: { number } = table.create(n, 0.0)
                for i = 1, n do
                    ys[i] = samples[i].probs[c + 1] or 0.0
                end
                built.class_ys[c + 1] = ys
            end
        end
    elseif plot_mode == 2 then
        for i = 1, n do
            local lf = samples[i].logits[from_c + 1] or 0.0
            local lt = samples[i].logits[to_c + 1] or 0.0
            built.y_from[i] = math.clamp(lf, -20.0, 2.0)
            built.y_to[i] = math.clamp(lt, -20.0, 2.0)
            built.y_margin[i] = math.clamp(lf - lt, -13.5, 13.5)
        end
    else
        local max_spd = 1e-6
        for i = 1, n do
            built.y_ca[i] = samples[i].fc1_cos_a
            built.y_cb[i] = samples[i].fc1_cos_b
            built.y_spd[i] = 0.0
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
                    built.y_spd[i] = spd
                    if spd > max_spd then
                        max_spd = spd
                    end
                end
            end
        end
        built.y_spd[1] = built.y_spd[2] or 0.0
        for i = 1, n do
            built.y_spd[i] = built.y_spd[i] / max_spd
        end
    end
    plot_cache = built
    return built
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

        -- The host shows its loading surface until the bank is there.
        if not cached_bank then
            return
        end

        local meta = sources.tensor("meta")
        local meta_vals: { number }? = if meta and #meta.values >= 320 then meta.values else nil
        local slot_a = state_typed.int("digit_a", 32, 0, 79)
        local slot_b = state_typed.int("digit_b", 72, 0, 79)
        local mode = state_typed.str("morph_mode", "linear")
        local rescan = state_typed.int("rescan_seq", 0)
        -- Gestures write the next frame. This frame uses one blend for its image and scores.
        local cur_alpha = state_typed.number("morph_alpha", 0.48, 0.0, 1.0)
        local plot_mode = state_typed.int("plot_mode", 1, 1, 3)
        local zoom_flip = state_typed.bool("zoom_flip", false)
        local live_cursor = cursor.get()
        -- A read-only view and a held cursor ask for nothing. They show the stored replies.
        local evaluable = ctx.can_evaluate

        local run_state = ctx.run_state
        if run_state ~= last_run_state then
            if run_state == nil or run_state == "none" then
                request = nil
                prep = nil
            end
            if run_state == nil and last_run_state ~= nil then
                detached = true
            elseif run_state ~= nil then
                if detached then
                    work_curve_step = -1
                end
                detached = false
            end
            if run_state == "none" then
                samples = {}
                flips = {}
                work_samples = {}
                work_flips = {}
                selected_flip_idx = 1
                flip_img_alpha = -1.0
                scored_alpha = -1.0
                scored_step = -1
                scored_matches_active = false
                curve_step = -1
                work_curve_step = -1
                curve_version += 1
                curve_exact = false
                recomputing_curve = false
                shown_has_film = false
                staging_film_ready = false
                shown_slot_a = -1
                shown_slot_b = -1
                shown_mode = ""
                active_slot_a = -1
                active_slot_b = -1
                active_mode = ""
                active_rescan = -1
            end
            last_run_state = run_state
        end
        local can_send = evaluable and not detached and live_cursor.live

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
            -- Keep the previous complete curve, flip chimera, filmstrip and probability bars on screen while
            -- the new input prepares and scans, then replace them in one frame when the scan finishes.
            local has_prior = (#samples >= 2) or (scored_alpha >= 0)
            local input_altered = (slot_a ~= active_slot_a) or (slot_b ~= active_slot_b) or (mode ~= active_mode)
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
            last_cur_alpha = cur_alpha
            filmstrip_next = 1
            staging_film_ready = false

            work_samples = {}
            work_flips = {}
            work_fc1_a_vec = nil
            work_fc1_b_vec = nil
            work_curve_step = -1
            recomputing_curve = (#samples >= 2)
            if input_altered then
                scored_matches_active = false
            end
            row_cache = {}
            -- A previous request can still answer with the same pixels at the same step.
            -- Read its reply before starting the new scan.
            if request and not request.matched then
                request.retired = true
            else
                request = nil
            end
            if prep and prep.kind ~= "drain" then
                prep = nil
            end
            adopt_generation = -1
            adopt_result = nil
            restart_scan()
            if not has_prior then
                state.set("flip_alpha", -1.0)
                state.set("flip_count", 0)
                state.set("flip_from", -1)
                state.set("flip_to", -1)
                state.set("flip_prob", 0.0)
                state.set("flip_slope", 0.0)
            end
        else
            if cur_alpha ~= last_cur_alpha then
                write_morphed(cur_alpha, mode, img_cur, 0, false)
                last_cur_alpha = cur_alpha
                adopt_generation = -1
            end

            local retry_next_frame = false
            local waiting = request
            if waiting then
                -- One request is in flight. Its reply is the one that echoes its input exactly.
                waiting.waited += 1
                local result = sources.tensor("eval_result")
                local generation = if result then (result.generation or 0) else 0
                observed_generation = math.max(observed_generation, generation)
                if result and (generation == 0 or generation > waiting.result_generation) then
                    if waiting.matched and generation ~= waiting.matched_generation then
                        waiting.matched = false
                    end
                    if not waiting.matched then
                        if reply_matches(result, waiting) then
                            waiting.matched = true
                            waiting.matched_generation = generation
                        else
                            waiting.result_generation = generation
                        end
                    end
                    if waiting.matched then
                        if waiting.retired or waiting.kind == "drain" then
                            request = nil
                            adopt_generation = generation
                        elseif accept_reply(result, waiting) then
                            request = nil
                        end
                    end
                end
                if request and waiting.waited > 90 then
                    -- A single-row reply follows the unanswered sweep on the same full-evaluation lane.
                    -- Wait for it before sending another sweep that the old reply could match.
                    local drain_needed = waiting.rows > 1 or waiting.kind == "drain"
                    if can_send or not drain_needed then
                        if drain_needed then
                            prep = { kind = "drain", stage = 0, alphas = {} }
                        end
                        request = nil
                        -- Reading an absent source makes this frame partial. Send from the next frame.
                        retry_next_frame = true
                    end
                end
            end

            if request == nil and can_send and not retry_next_frame then
                -- The newest input goes out in the frame in which the reply before it is shown.
                local job = prep
                if not job then
                    local live_stale = scored_alpha < 0 or not scored_matches_active or scored_alpha ~= cur_alpha or live_due
                    if scan_stage <= 3 and (recomputing_curve or not (live_stale and scan_stage > 1)) then
                        job = { kind = "scan", stage = scan_stage, alphas = table.clone(scan_alphas) }
                    elseif live_stale then
                        job = { kind = "live", stage = 0, alphas = {} }
                    elseif live_cursor.latest > work_curve_step then
                        -- A newer model step: keep the previous complete curve on screen until the new scan finishes.
                        recomputing_curve = (#samples >= 2)
                        restart_scan()
                        job = { kind = "scan", stage = 1, alphas = table.clone(scan_alphas) }
                    end
                    prep = job
                end
                if job and prepare_rows(job.alphas) then
                    send_request(job, cur_alpha, observed_generation, live_cursor.latest)
                    prep = nil
                    if job.kind == "live" or job.stage == 1 then
                        live_due = false
                    end
                end
            elseif request == nil and not retry_next_frame then
                -- Stored replies of this input, when the sources hold one.
                local result = sources.tensor("eval_result")
                local generation = if result then (result.generation or 0) else 0
                observed_generation = math.max(observed_generation, generation)
                if result and generation ~= adopt_generation then
                    adopt_result = result
                    adopt_generation = generation
                end
                local stored = adopt_result
                if stored and adopt_stored(stored) then
                    adopt_result = nil
                end
            end

            if filmstrip_next <= FILM_COUNT then
                rebuild_filmstrip_step(mode)
            end
        end

        local active_flip: FlipPoint? = if #flips > 0 then (flips[selected_flip_idx] or flips[1]) else nil
        if not recomputing_curve and active_flip and math.abs(active_flip.alpha - flip_img_alpha) > 1e-5 then
            write_morphed(active_flip.alpha, mode, img_flip, 0, false)
            flip_img_alpha = active_flip.alpha
        end
        if film_pred_version ~= curve_version then
            build_film_pred()
        end

        local ta, _pa, _ca, idx_a = read_meta(meta_vals, slot_a)
        local tb, _pb, _cb, idx_b = read_meta(meta_vals, slot_b)
        local plot_ta, _, _, _ = read_meta(meta_vals, if shown_slot_a >= 0 then shown_slot_a else slot_a)
        local plot_tb, _, _, _ = read_meta(meta_vals, if shown_slot_b >= 0 then shown_slot_b else slot_b)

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
        local status_txt = if not evaluable then "  Read-only view: model evaluation is unavailable."
            elseif recomputing_curve and scan_stage == 3 then "  Refining 2/2..."
            elseif recomputing_curve and scan_stage == 2 then "  Refining 1/2..."
            elseif recomputing_curve then "  Scanning..."
            elseif curve_exact then string.format("  Exact (%d evals) at step %d", #samples, curve_step)
            elseif scan_stage == 3 then "  Refining 2/2..."
            elseif scan_stage == 2 then "  Refining 1/2..."
            else "  Scanning..."
        ui.text_muted(status_txt)

        local next_alpha, alpha_changed = ui.slider("Blend alpha", cur_alpha, 0.0, 1.0, { format = "%.4f" })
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
        local busy_recompute = can_send
            and (recomputing_curve or (scored_alpha >= 0 and (scan_stage <= 3 or request ~= nil or not scored_matches_active or scored_alpha ~= cur_alpha)))
        if busy_recompute then
            local bar_w = math.max(1.0, cw - 2.0)
            local bar_h = theme.rule_width * 2
            local prog_rows = if request and not request.retired and request.kind == "scan"
                then request.rows
                elseif prep and prep.kind == "scan" then #prep.alphas + 1
                elseif scan_stage <= 3 then #scan_alphas + 1
                else 0
            local fill_w = if prog_rows > 0
                then math.clamp(bar_w * (prog_rows / SCAN_ROWS_MAX), theme.space_3, bar_w)
                else math.min(bar_w, theme.space_3 * 2)
            canvas.rect_filled(1.0, 1.0, bar_w, bar_h, theme.plate)
            canvas.rect_filled(1.0, 1.0, fill_w, bar_h, theme.status_wait)
        end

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

        local pred_c, pred_p, sec_c, sec_p, logit_margin, ent = top_c, top_p, second_c, second_p, logit_gap, entropy
        local pred_col = if scored_alpha >= 0 then class_color(pred_c) else theme.secondary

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

        -- Card 2: Live Blended x(alpha)
        canvas.text(x_cur + live_s * 0.5, 5.0, string.format("Blended x(%.4f)", cur_alpha), pred_col, {
            mono = true, size = 11, align_x = 0.5, align_y = 0.0,
        })
        canvas.rect_filled(x_cur, live_y, live_s, live_s, theme.ground)
        canvas.image(x_cur + 2, live_y + 2, live_s - 4, live_s - 4, td_cur, { colormap = "greys", min = 0.0, max = 1.0 })
        canvas.rect(x_cur + 1.0, live_y + 1.0, live_s - 2.0, live_s - 2.0, pred_col, 2.5)

        -- Live Prediction Metrics Block beside x(alpha)
        local my = live_y + 1.0
        if scored_alpha >= 0 then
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
            if not scored_matches_active or scored_alpha ~= cur_alpha or (curve_step >= 0 and scored_step ~= curve_step) then
                -- The block names the alpha and the model step that it belongs to.
                canvas.text(x_met, my + 83.0, string.format("alpha %.4f  step %d", scored_alpha, scored_step), theme.faint, {
                    mono = true, size = 10, align_x = 0.0, align_y = 0.0,
                })
            elseif active_flip and math.abs(cur_alpha - active_flip.alpha) <= 0.005 then
                canvas.rect_filled(x_met, my + 83.0, 92.0, 15.0, theme.accent)
                canvas.text(x_met + 46.0, my + 90.5, "AT FLIP", theme.ground, {
                    mono = true, size = 10, align_x = 0.5, align_y = 0.5,
                })
            end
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
            elseif not evaluable then "--"
            else "--"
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

        -- ROW 3: 9-Frame Interactive Blend Filmstrip with Flip Boundary Marker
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
            local fp_cls = film_pred[i] or -1
            local fcol = if fp_cls >= 0 then class_color(fp_cls) else theme.rule
            local is_near = math.abs(cur_alpha - fa) <= 0.045
            local is_hov = (f_inp.hit == hit_id)

            canvas.rect_filled(tx, ty, tile_s, tile_s, theme.ground, { id = hit_id })
            if shown_has_film then
                canvas.image(tx + 1, ty + 1, tile_s - 2, tile_s - 2, shown_film_tds[i], {
                    colormap = "greys", min = 0.0, max = 1.0,
                })
            end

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
        local bars_h = 84.0
        local plot_h = math.clamp(rem_h - bars_h - 28.0, 92.0, 420.0)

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
        local plot_title = "Class Probabilities Across Blend"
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

        -- Plot furniture (frame, axes, alpha cursor) stays visible during the scan; curves appear only when a whole sweep is in.
        if plot.begin(plot_title, {
            width = cw,
            height = plot_h,
            x_label = "Blend alpha (0 = Start A, 1 = Target B)",
            y_label = y_lbl,
            x_min = x_lo,
            x_max = x_hi,
            y_min = y_lo,
            y_max = y_hi,
            legend = true,
        }) then
            if #samples >= 2 then
                local pc = plot_cache_for(plot_mode, active_flip, plot_ta, plot_tb)
                local xs = pc.xs

                if plot_mode == 1 then
                    plot.hline("50%", { 0.5 }, { color = theme.rule, line_weight = 1.0 })
                    for c = 0, 9 do
                        local ys = pc.class_ys[c + 1]
                        if ys then
                            local is_end = (c == plot_ta or c == plot_tb)
                            plot.line(string.format("digit %d", c), xs, ys, {
                                color = class_color(c),
                                line_weight = if is_end then 2.6 else 1.8,
                            })
                        end
                    end
                elseif plot_mode == 2 then
                    plot.hline("margin = 0", { 0.0 }, { color = theme.rule, line_weight = 1.2 })
                    plot.line(string.format("log p(%d)", pc.from_c), xs, pc.y_from, {
                        color = class_color(pc.from_c), line_weight = 1.8,
                    })
                    plot.line(string.format("log p(%d)", pc.to_c), xs, pc.y_to, {
                        color = class_color(pc.to_c), line_weight = 1.8,
                    })
                    plot.line(string.format("margin %d - %d", pc.from_c, pc.to_c), xs, pc.y_margin, {
                        color = theme.accent, line_weight = 2.6,
                    })
                else
                    plot.line(string.format("cos(fc1, A:%d)", plot_ta), xs, pc.y_ca, {
                        color = class_color(plot_ta), line_weight = 2.4,
                    })
                    plot.line(string.format("cos(fc1, B:%d)", plot_tb), xs, pc.y_cb, {
                        color = class_color(plot_tb), line_weight = 2.4,
                    })
                    plot.line("norm ||d(fc1)/da||", xs, pc.y_spd, {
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

                if scored_alpha >= 0 and scored_alpha >= lim.x_min and scored_alpha <= lim.x_max then
                    if plot_mode == 1 then
                        local lx, ly = plot.plot_to_pixels(scored_alpha, pred_p)
                        canvas.circle_filled(lx, ly, 4.5, pred_col)
                        canvas.circle(lx, ly, 6.0, theme.text, 1.5)
                    elseif plot_mode == 2 then
                        local c_from = if active_flip then active_flip.from_c else plot_ta
                        local c_to = if active_flip then active_flip.to_c else plot_tb
                        if live_probs[c_from + 1] > 0 and live_probs[c_to + 1] > 0 then
                            local cur_m = math.clamp((live_logits[c_from + 1] or 0.0) - (live_logits[c_to + 1] or 0.0), -13.5, 13.5)
                            local lx, ly = plot.plot_to_pixels(scored_alpha, cur_m)
                            canvas.circle_filled(lx, ly, 4.5, theme.accent)
                            canvas.circle(lx, ly, 6.0, theme.text, 1.5)
                        end
                    end
                end
            end

            local drag_a, dragged = plot.drag_line_x(1, cur_alpha, { color = theme.text, thickness = 2.0 })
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

        -- The bars belong to the last scored image. Before the first score, the same height holds the scan progress bar.
        local label_alpha = if scored_alpha >= 0 then scored_alpha else cur_alpha
        local true_cls_bar = if not scored_matches_active
            then (if label_alpha == 0 then plot_ta elseif label_alpha == 1 then plot_tb else nil)
            else (if label_alpha == 0 then ta elseif label_alpha == 1 then tb else nil)
        if scored_alpha >= 0 then
            canvas.begin("prob_bars", cw, bars_h)
            class_bars.draw(0, 0, cw, bars_h, live_probs, {
                index_base = 0, true_class = true_cls_bar,
                pred_class = pred_c, title = "Live Probabilities", orientation = "vertical",
            })
            canvas.finish()
        elseif evaluable and live_cursor.live then
            local rows = if request and not request.retired and request.kind ~= "drain"
                then request.rows elseif prep and prep.kind ~= "drain" then #prep.alphas + 1 else COARSE_COUNT + 1
            local _, before_h = ui.avail_size()
            local bar_h = ui.frame_height()
            local pad_top = math.floor(math.max(0.0, (bars_h - bar_h) * 0.5 - 6.0))
            if pad_top > 0.0 then
                ui.dummy(cw, pad_top)
            end
            ui.progress_bar(rows / SCAN_ROWS_MAX, string.format("Scanning %d of %d", rows, SCAN_ROWS_MAX))
            local _, after_h = ui.avail_size()
            local used = if before_h > 0.0 and after_h > 0.0
                then (before_h - after_h)
                else ((if pad_top > 0.0 then (pad_top + 6.0) else 0.0) + bar_h + 6.0)
            if used <= bars_h then
                ui.dummy(cw, bars_h - used)
            end
        else
            ui.dummy(cw, bars_h)
        end
        if mode == "linear" then
            ui.text_muted("Linear blend: mixup, Zhang et al. (ICLR 2018)")
        end
    end,
}
