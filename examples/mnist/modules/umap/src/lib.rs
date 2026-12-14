//! Live UMAP for a UI piece (docs/development/ui-pieces.md "Compiled Modules").
//!
//! This follows the reference algorithm of McInnes, Healy and Melville (2018) as umap-learn
//! implements it, with umap-learn's defaults: exact Euclidean k-nearest neighbours with
//! `n_neighbors = 15` (the point itself counts as the first neighbour), `smooth_knn_dist` with 64
//! bisection steps and `local_connectivity = 1`, the fuzzy union of the two directed graphs,
//! pruning of edges below `max weight / n_epochs`, `min_dist = 0.1` and `spread = 1.0` (thus the
//! curve parameters `a` and `b` below, from umap-learn's `find_ab_params`), negative sample rate
//! 5, repulsion strength 1, learning rate 1 with linear decay, gradient clip 4, and 500 epochs for
//! fewer than 10,000 points. With 15 or fewer points it uses n - 1 neighbours, as umap-learn does.
//! It differs in these ways:
//! - The first layout starts from uniform random positions in [0, 10] (umap-learn's
//!   `init="random"` after its rescale to [0, 10]), not from a spectral layout.
//! - A new fit keeps the current positions when the point count is the same, like umap-learn's
//!   `init=<previous embedding>`, but without umap-learn's rescale of that embedding to [0, 10], so
//!   the picture continues from where it is.
//! - The attractive gradient computes pow(d, b - 1) as pow(d, b) / d, with one powf.
//! - A pinned point (a drag) stays where the pointer puts it while the others move. While a point
//!   is pinned, the edges of the pinned point and of its graph neighbours learn at a rate of at
//!   least 0.3, and after the release that floor decays by d3-force's default alpha decay per epoch
//!   (1 - 0.001^(1/300)), as in d3-force's drag pattern (`alphaTarget(0.3)` while dragging). The
//!   floor is local because UMAP's random negative samples have no resting state at a nonzero rate:
//!   a global floor makes the whole layout jitter, while d3-force's forces vanish at rest.
//!
//! The module imports only its memory. It uses no clock and no host random source: its random
//! numbers come from a seeded xorshift generator, so the same inputs give the same layout in
//! Caliper App and in Caliper Web.

use std::alloc::{alloc, dealloc, Layout};

const N_NEIGHBORS: usize = 15;
const N_EPOCHS: u32 = 500;
const NEGATIVE_SAMPLE_RATE: f32 = 5.0;
const REPULSION: f32 = 1.0;
const LEARNING_RATE: f32 = 1.0;
const CLIP: f32 = 4.0;
// find_ab_params(spread = 1.0, min_dist = 0.1) in umap-learn.
const A: f32 = 1.576_943_5;
const B: f32 = 0.895_060_9;
const SMOOTH_K_TOLERANCE: f32 = 1e-5;
const MIN_K_DIST_SCALE: f32 = 1e-3;
const DRAG_HEAT: f32 = 0.3;
const HEAT_DECAY: f32 = 0.022_762_8; // 1 - 0.001^(1/300)

#[derive(Default)]
struct Edge {
    head: u32,
    tail: u32,
    epochs_per_sample: f32,
    next_sample: f32,
    epochs_per_negative: f32,
    next_negative: f32,
}

#[derive(Default)]
struct Umap {
    n: usize,
    embedding: Vec<f32>, // n * 2
    edges: Vec<Edge>,
    epoch: u32,
    heat: f32,
    hot: Vec<bool>, // the pinned point and its graph neighbours, which learn at the drag floor
    hot_pin: i64,
    rng: u64,
}

static mut STATE: Option<Umap> = None;

fn state() -> &'static mut Umap {
    // The module runs single-threaded: one guest call at a time.
    unsafe {
        let s = &mut *std::ptr::addr_of_mut!(STATE);
        s.get_or_insert_with(Umap::default)
    }
}

fn next_u64(rng: &mut u64) -> u64 {
    // xorshift64*
    let mut x = *rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

fn next_f32(rng: &mut u64) -> f32 {
    (next_u64(rng) >> 40) as f32 / (1u64 << 24) as f32
}

#[no_mangle]
pub extern "C" fn caliper_alloc(size: i32) -> i32 {
    if size <= 0 {
        return 0;
    }
    match Layout::from_size_align(size as usize, 16) {
        Ok(layout) => unsafe { alloc(layout) as i32 },
        Err(_) => 0,
    }
}

#[no_mangle]
pub extern "C" fn caliper_free(ptr: i32, size: i32) {
    if ptr == 0 || size <= 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(size as usize, 16) {
        unsafe { dealloc(ptr as *mut u8, layout) }
    }
}

/// Builds the fuzzy graph of `n` points of `d` f32 values each (row-major) and starts a new
/// optimisation schedule. Keeps the current positions when `n` is unchanged. Returns the number of
/// directed edges, or -1 when the sizes do not match.
#[no_mangle]
pub extern "C" fn umap_fit(data: i32, len: i32, n: i32, d: i32, seed: i32) -> i32 {
    let (Ok(n), Ok(d), Ok(len)) = (usize::try_from(n), usize::try_from(d), usize::try_from(len)) else {
        return -1;
    };
    if n < 2 || d == 0 || n.checked_mul(d).and_then(|v| v.checked_mul(4)) != Some(len) {
        return -1;
    }
    let x = unsafe { std::slice::from_raw_parts(data as *const f32, n * d) };
    let s = state();
    if s.n != n {
        s.n = n;
        s.rng = 0x9E37_79B9_7F4A_7C15 ^ (seed as u32 as u64);
        s.embedding = (0..n * 2).map(|_| next_f32(&mut s.rng) * 10.0).collect();
    }
    let k = if n <= N_NEIGHBORS { n - 1 } else { N_NEIGHBORS };
    if k < 2 {
        s.edges.clear();
        s.epoch = 0;
        s.hot = vec![false; n];
        s.hot_pin = -1;
        return 0;
    }

    // Exact k nearest neighbours; the point itself has distance 0 and comes first.
    let mut knn_idx = vec![0u32; n * k];
    let mut knn_dist = vec![0f32; n * k];
    let mut row: Vec<(f32, u32)> = Vec::with_capacity(n);
    for i in 0..n {
        row.clear();
        let xi = &x[i * d..(i + 1) * d];
        for j in 0..n {
            let xj = &x[j * d..(j + 1) * d];
            let mut sum = 0f32;
            for t in 0..d {
                let diff = xi[t] - xj[t];
                sum += diff * diff;
            }
            // A non-finite distance (NaN input) sorts last in every engine.
            let dist = if i == j { -1.0 } else if sum.is_finite() { sum.sqrt() } else { f32::INFINITY };
            row.push((dist, j as u32));
        }
        row.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        row[..k].sort_by(|a, b| a.0.total_cmp(&b.0));
        for (slot, &(dist, j)) in row[..k].iter().enumerate() {
            knn_idx[i * k + slot] = j;
            knn_dist[i * k + slot] = dist.max(0.0);
        }
    }

    // smooth_knn_dist with local_connectivity = 1 and bandwidth = 1.
    let target = (k as f32).log2();
    let mean_all = knn_dist.iter().sum::<f32>() / knn_dist.len() as f32;
    let mut weights = vec![0f32; n * k];
    for i in 0..n {
        let dists = &knn_dist[i * k..(i + 1) * k];
        let rho = dists.iter().copied().find(|&v| v > 0.0).unwrap_or(0.0);
        let (mut lo, mut hi, mut mid) = (0f32, f32::INFINITY, 1f32);
        for _ in 0..64 {
            let mut psum = 0f32;
            for &v in &dists[1..] {
                let dd = v - rho;
                psum += if dd > 0.0 { (-dd / mid).exp() } else { 1.0 };
            }
            if (psum - target).abs() < SMOOTH_K_TOLERANCE {
                break;
            }
            if psum > target {
                hi = mid;
                mid = (lo + hi) / 2.0;
            } else {
                lo = mid;
                mid = if hi.is_infinite() { mid * 2.0 } else { (lo + hi) / 2.0 };
            }
        }
        let mean_i = dists.iter().sum::<f32>() / k as f32;
        let floor = if rho > 0.0 { MIN_K_DIST_SCALE * mean_i } else { MIN_K_DIST_SCALE * mean_all };
        let sigma = mid.max(floor);
        for slot in 0..k {
            let j = knn_idx[i * k + slot] as usize;
            let dd = dists[slot] - rho;
            weights[i * k + slot] = if j == i {
                0.0
            } else if dd <= 0.0 || sigma == 0.0 {
                1.0
            } else {
                (-dd / sigma).exp()
            };
        }
    }

    // Fuzzy union: w = a + b - a * b over the directed weights, kept for both directions.
    let mut directed = std::collections::BTreeMap::<(u32, u32), f32>::new();
    for i in 0..n {
        for slot in 0..k {
            let w = weights[i * k + slot];
            if w > 0.0 {
                directed.insert((i as u32, knn_idx[i * k + slot]), w);
            }
        }
    }
    let mut union = Vec::with_capacity(directed.len() * 2);
    for (&(i, j), &a) in &directed {
        let b = directed.get(&(j, i)).copied().unwrap_or(0.0);
        let w = a + b - a * b;
        union.push((i, j, w));
        if b == 0.0 {
            union.push((j, i, w)); // the reverse edge exists only through the union
        }
    }
    let w_max = union.iter().fold(0f32, |m, e| m.max(e.2));
    let cut = w_max / N_EPOCHS as f32;
    s.edges = union
        .into_iter()
        .filter(|e| e.2 >= cut && e.2 > 0.0)
        .map(|(head, tail, w)| {
            let eps = w_max / w;
            let neg = eps / NEGATIVE_SAMPLE_RATE;
            Edge { head, tail, epochs_per_sample: eps, next_sample: eps, epochs_per_negative: neg, next_negative: neg }
        })
        .collect();
    s.epoch = 0;
    s.hot = vec![false; n];
    s.hot_pin = -1;
    s.edges.len() as i32
}

fn clip(v: f32) -> f32 {
    v.clamp(-CLIP, CLIP)
}

fn run_epoch(s: &mut Umap, pin: Option<usize>) {
    let n_epoch = s.epoch as f32;
    let schedule = (LEARNING_RATE * (1.0 - n_epoch / N_EPOCHS as f32)).max(0.0);
    let n = s.n;
    let emb = &mut s.embedding;
    for e in s.edges.iter_mut() {
        if e.next_sample > n_epoch {
            continue;
        }
        let (j, k) = (e.head as usize, e.tail as usize);
        let alpha = if s.hot[j] || s.hot[k] { schedule.max(s.heat) } else { schedule };
        let dx = emb[j * 2] - emb[k * 2];
        let dy = emb[j * 2 + 1] - emb[k * 2 + 1];
        let dist_sq = dx * dx + dy * dy;
        let coeff = if dist_sq > 0.0 {
            // pow(d, b - 1) = pow(d, b) / d: one powf instead of umap-learn's two.
            let pb = dist_sq.powf(B);
            -2.0 * A * B * (pb / dist_sq) / (A * pb + 1.0)
        } else {
            0.0
        };
        let (gx, gy) = (clip(coeff * dx), clip(coeff * dy));
        if pin != Some(j) {
            emb[j * 2] += gx * alpha;
            emb[j * 2 + 1] += gy * alpha;
        }
        if pin != Some(k) {
            emb[k * 2] -= gx * alpha;
            emb[k * 2 + 1] -= gy * alpha;
        }
        e.next_sample += e.epochs_per_sample;

        let n_neg = ((n_epoch - e.next_negative) / e.epochs_per_negative) as i64;
        for _ in 0..n_neg.max(0) {
            let other = (next_u64(&mut s.rng) % n as u64) as usize;
            let dx = emb[j * 2] - emb[other * 2];
            let dy = emb[j * 2 + 1] - emb[other * 2 + 1];
            let dist_sq = dx * dx + dy * dy;
            let coeff = if dist_sq > 0.0 {
                2.0 * REPULSION * B / ((0.001 + dist_sq) * (A * dist_sq.powf(B) + 1.0))
            } else {
                0.0
            };
            if coeff > 0.0 && pin != Some(j) {
                emb[j * 2] += clip(coeff * dx) * alpha;
                emb[j * 2 + 1] += clip(coeff * dy) * alpha;
            }
        }
        e.next_negative += n_neg.max(0) as f32 * e.epochs_per_negative;
    }
    s.epoch += 1;
    s.heat = if pin.is_some() { s.heat.max(DRAG_HEAT) } else { s.heat * (1.0 - HEAT_DECAY) };
}

/// Runs up to `epochs` epochs and writes the positions (n * 2 f32 values) into `positions`. A
/// `pin` of 0..n holds that point at (`pin_x`, `pin_y`); -1 pins nothing. The schedule stops after
/// 500 epochs unless a point is pinned or the drag floor is still above zero. Returns the epoch.
#[no_mangle]
pub extern "C" fn umap_step(positions: i32, len: i32, epochs: i32, pin: i32, pin_x: f32, pin_y: f32) -> i32 {
    let s = state();
    if s.n == 0 || usize::try_from(len).ok() != s.n.checked_mul(8) {
        return -1;
    }
    let pin = if pin >= 0 && (pin as usize) < s.n { Some(pin as usize) } else { None };
    if let Some(p) = pin {
        s.embedding[p * 2] = pin_x;
        s.embedding[p * 2 + 1] = pin_y;
        s.heat = s.heat.max(DRAG_HEAT);
        if s.hot_pin != p as i64 {
            // A new drag: the pinned point and its neighbours in the fuzzy graph.
            s.hot.iter_mut().for_each(|h| *h = false);
            s.hot[p] = true;
            for e in &s.edges {
                if e.head as usize == p {
                    s.hot[e.tail as usize] = true;
                }
            }
            s.hot_pin = p as i64;
        }
    }
    for _ in 0..epochs.max(0) {
        if s.epoch >= N_EPOCHS && s.heat < 1e-3 && pin.is_none() {
            break;
        }
        run_epoch(s, pin);
    }
    let out = unsafe { std::slice::from_raw_parts_mut(positions as *mut f32, s.n * 2) };
    out.copy_from_slice(&s.embedding);
    s.epoch as i32
}
