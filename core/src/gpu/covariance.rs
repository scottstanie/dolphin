//! Construct a Hermitian scatter matrix from each spatial window.
use cubecl::prelude::*;

pub(super) const TILE: usize = 16;
// CUDA assigns one warp to a tile, accumulating a 4 by 2 patch per
// lane in registers. Metal benefits from a larger threadgroup with
// one accumulator per thread. Both visit samples in row-major order.
pub(super) const THREADS_X: usize = if cfg!(target_os = "macos") { 16 } else { 8 };
pub(super) const THREADS_Y: usize = if cfg!(target_os = "macos") { 16 } else { 4 };
const PATCH_ROWS: usize = TILE / THREADS_Y;
const PATCH_COLS: usize = TILE / THREADS_X;
const ENTRIES: usize = PATCH_ROWS * PATCH_COLS;

// Pad the transposed tile to avoid bank conflicts when adjacent
// threads read the same column from consecutive rows of shared memory.
const PITCH: usize = THREADS_X + 1;
const AREA: usize = TILE * PITCH;

#[cube]
fn window_origin(params: &Array<u32>, p: usize, h: usize, w: usize) -> usize {
    let rows = params[0] as usize;
    let cols = params[1] as usize;
    let sy = params[2] as usize;
    let sx = params[3] as usize;
    let out_cols = params[6] as usize;
    let pixel = p + params[8] as usize;
    let y = pixel / out_cols * sy + sy / 2;
    let x = pixel % out_cols * sx + sx / 2;
    let top = usize::min(usize::max(y, h / 2) - h / 2, rows - h);
    let left = usize::min(usize::max(x, w / 2) - w / 2, cols - w);
    top * cols + left
}

#[cube]
fn store_pair(out: &mut Array<f32>, p: usize, n: usize, a: usize, b: usize, re: f32, im: f32) {
    let lower = 2 * ((p * n + a) * n + b);
    let upper = 2 * ((p * n + b) * n + a);
    out[lower] = re;
    out[lower + 1] = im;
    out[upper] = re;
    out[upper + 1] = -im;
}

// With 17 to 31 dates a single Metal workgroup can load each sample
// once. Assign a date to each row and the circular offsets j and j + 8
// to lane j. The two possible orientations of a pair have complementary
// distances. Only one is within half a turn, except for opposite dates.
pub(super) const SHORT_LANES: usize = TILE / 2;
const SHORT_PITCH: usize = TILE + 1;

#[cube(launch)]
#[allow(clippy::manual_div_ceil)]
pub fn short_scatter(
    slcs: &Array<f32>,
    weights: &Array<f32>,
    params: &Array<u32>,
    out: &mut Array<f32>,
    #[comptime] weighted: bool,
    #[comptime] height: usize,
    #[comptime] width: usize,
) {
    let p = CUBE_POS_X as usize;
    let date = UNIT_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let rows = params[0] as usize;
    let cols = params[1] as usize;
    let n = params[7] as usize;
    let origin = window_origin(params, p, height, width);
    let size = height * width;
    let mut re = SharedMemory::<f32>::new(2 * TILE * SHORT_PITCH);
    let mut im = SharedMemory::<f32>::new(2 * TILE * SHORT_PITCH);
    let mut real = Array::<f32>::new(2usize);
    let mut imag = Array::<f32>::new(2usize);
    let mut first = Array::<u32>::new(2usize);
    let mut second = Array::<u32>::new(2usize);
    #[unroll]
    for q in 0usize..2usize {
        let other = (date + lane + q * SHORT_LANES) % n;
        real[q] = 0.0f32;
        imag[q] = 0.0f32;
        // Use the same orientation and summation order as the tiled path.
        first[q] = usize::max(date, other) as u32;
        second[q] = usize::min(date, other) as u32;
    }
    let mut sample = lane;
    for _ in 0..(size + TILE - 1) / TILE {
        #[unroll]
        for q in 0usize..2usize {
            let k = sample + q * SHORT_LANES;
            let t = date * SHORT_PITCH + lane + q * SHORT_LANES;
            let mut xr = 0.0f32;
            let mut xi = 0.0f32;
            if k < size {
                let idx = origin + k / width * cols + k % width;
                let a = 2 * (date * rows * cols + idx);
                let mut weight = 1.0f32;
                if weighted {
                    weight = f32::sqrt(weights[p * size + k]);
                }
                xr = slcs[a] * weight;
                xi = slcs[a + 1] * weight;
            }
            re[t] = xr;
            im[t] = xi;
        }
        sync_cube();
        #[unroll]
        for k in 0..TILE {
            #[unroll]
            for q in 0usize..2usize {
                let a = first[q] as usize * SHORT_PITCH + k;
                let b = second[q] as usize * SHORT_PITCH + k;
                real[q] += re[a] * re[b] + im[a] * im[b];
                imag[q] += im[a] * re[b] - re[a] * im[b];
            }
        }
        sync_cube();
        sample += TILE;
    }
    #[unroll]
    for q in 0usize..2usize {
        let step = lane + q * SHORT_LANES;
        // At exactly half a turn the earlier date owns the output.
        if 2 * step < n || (2 * step == n && date < step) {
            let a = first[q] as usize;
            let b = second[q] as usize;
            store_pair(out, p, n, a, b, real[q], imag[q]);
        }
    }
}

// Load two input tiles cooperatively and form a 16 by 16 tile of the matrix.
#[cube(launch)]
#[allow(clippy::manual_div_ceil)] // CubeCL scalar integers lack div_ceil.
pub fn scatter(
    slcs: &Array<f32>,
    weights: &Array<f32>,
    params: &Array<u32>,
    out: &mut Array<f32>,
    #[comptime] weighted: bool,
    #[comptime] height: usize,
    #[comptime] width: usize,
) {
    let p = CUBE_POS_X as usize;
    let i = UNIT_POS_Y as usize;
    let j = UNIT_POS_X as usize;
    let row_tile = CUBE_POS_Y as usize;
    let col_tile = CUBE_POS_Z as usize;
    if row_tile >= col_tile {
        let rows = params[0] as usize;
        let cols = params[1] as usize;
        let h = height;
        let w = width;
        let n = params[7] as usize;
        let origin = window_origin(params, p, h, w);
        let mut ar = SharedMemory::<f32>::new(AREA);
        let mut ai = SharedMemory::<f32>::new(AREA);
        let mut br = SharedMemory::<f32>::new(AREA);
        let mut bi = SharedMemory::<f32>::new(AREA);
        let mut real = Array::<f32>::new(ENTRIES);
        let mut imag = Array::<f32>::new(ENTRIES);
        #[unroll]
        for l in 0usize..ENTRIES {
            real[l] = 0.0f32;
            imag[l] = 0.0f32;
        }
        let mut sample = j;
        for _ in 0..(h * w + THREADS_X - 1) / THREADS_X {
            let idx = origin + sample / w * cols + sample % w;
            let mut weight = 1.0f32;
            if weighted && sample < h * w {
                weight = f32::sqrt(weights[p * h * w + sample]);
            }
            #[unroll]
            for r in 0usize..PATCH_ROWS {
                let a = row_tile * TILE + i + r * THREADS_Y;
                let b = col_tile * TILE + i + r * THREADS_Y;
                let t = (i + r * THREADS_Y) * PITCH + j;
                let mut xr = 0.0f32;
                let mut xi = 0.0f32;
                let mut yr = 0.0f32;
                let mut yi = 0.0f32;
                if sample < h * w && a < n {
                    let k = 2 * (a * rows * cols + idx);
                    xr = slcs[k] * weight;
                    xi = slcs[k + 1] * weight;
                }
                if row_tile == col_tile {
                    yr = xr;
                    yi = xi;
                } else if sample < h * w && b < n {
                    let k = 2 * (b * rows * cols + idx);
                    yr = slcs[k] * weight;
                    yi = slcs[k + 1] * weight;
                }
                ar[t] = xr;
                ai[t] = xi;
                br[t] = yr;
                bi[t] = yi;
            }
            sync_cube();
            #[unroll]
            for k in 0..THREADS_X {
                #[unroll]
                for r in 0usize..PATCH_ROWS {
                    let u = (i + r * THREADS_Y) * PITCH + k;
                    #[unroll]
                    for s in 0usize..PATCH_COLS {
                        let v = (j + s * THREADS_X) * PITCH + k;
                        let q = r * PATCH_COLS + s;
                        real[q] += ar[u] * br[v] + ai[u] * bi[v];
                        imag[q] += ai[u] * br[v] - ar[u] * bi[v];
                    }
                }
            }
            sync_cube();
            sample += THREADS_X;
        }
        #[unroll]
        for r in 0usize..PATCH_ROWS {
            let a = row_tile * TILE + i + r * THREADS_Y;
            #[unroll]
            for s in 0usize..PATCH_COLS {
                let col = col_tile * TILE + j + s * THREADS_X;
                let q = r * PATCH_COLS + s;
                if a < n && col <= a {
                    store_pair(out, p, n, a, col, real[q], imag[q]);
                }
            }
        }
    }
}

// Read all date powers from a separate buffer so the normalization
// can proceed independently for each matrix entry.
#[cube(launch)]
pub fn normalize(
    scatter: &Array<f32>,
    original: &Array<f32>,
    normalized: &mut Array<f32>,
    params: &Array<u32>,
    #[comptime] flattened: bool,
) {
    let p = CUBE_POS_X as usize;
    let n = params[7] as usize;
    let lag = params[9] as usize;
    let base = p * n * n;
    let mut t = UNIT_POS as usize;
    while t < n * n {
        let i = t / n;
        let j = t % n;
        let scale =
            f32::sqrt(scatter[2 * (base + i * (n + 1))] * scatter[2 * (base + j * (n + 1))]);
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        if scale > 1e-6 && i + lag > j && j + lag > i {
            re = scatter[2 * (base + t)] / scale;
            im = scatter[2 * (base + t) + 1] / scale;
            if flattened {
                let a = original[2 * (base + t)];
                let b = original[2 * (base + t) + 1];
                let m = f32::sqrt(a * a + b * b);
                let mag = f32::sqrt(re * re + im * im);
                if m > 0.0 {
                    re = a * mag / m;
                    im = b * mag / m;
                } else {
                    re = mag;
                    im = 0.0;
                }
            }
        }
        normalized[2 * (base + t)] = re;
        normalized[2 * (base + t) + 1] = im;
        t += CUBE_DIM as usize;
    }
}

/// Apply the nearest preliminary eigenvector including its amplitude.
/// The unmatched right/bottom fringe is zero, as in upsample_nearest.
#[cube(launch)]
pub fn flatten(
    slcs: &Array<f32>,
    preliminary: &Array<f32>,
    out: &mut Array<f32>,
    params: &Array<u32>,
) {
    let x = ABSOLUTE_POS_X as usize;
    let y = CUBE_POS_Y as usize;
    let date = CUBE_POS_Z as usize;
    let rows = params[0] as usize;
    let cols = params[1] as usize;
    if x < cols {
        let height = rows / params[2] as usize;
        let width = params[6] as usize;
        let n = params[7] as usize;
        let r = y / (rows / height);
        let c = x / (cols / width);
        let k = 2 * ((date * rows + y) * cols + x);
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        if r < height && c < width {
            let q = 2 * ((r * width + c) * n + date);
            let a = preliminary[q];
            let b = preliminary[q + 1];
            re = slcs[k] * a + slcs[k + 1] * b;
            im = slcs[k + 1] * a - slcs[k] * b;
        }
        out[k] = re;
        out[k + 1] = im;
    }
}
