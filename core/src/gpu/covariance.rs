//! Cooperatively load two tiles of SLCs, then form one 16 by 16 tile of
//! the Hermitian scatter matrix per workgroup. Each input is reused 16 times.
use cubecl::prelude::*;

const TILE: usize = 16;
// Pad the transposed tile to avoid bank conflicts when adjacent
// threads read the same column from consecutive rows of shared memory.
const PITCH: usize = TILE + 1;
const AREA: usize = TILE * PITCH;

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
        let sy = params[2] as usize;
        let sx = params[3] as usize;
        let h = height;
        let w = width;
        let out_cols = params[6] as usize;
        let n = params[7] as usize;
        let pixel = p + params[8] as usize;
        let y = pixel / out_cols * sy + sy / 2;
        let x = pixel % out_cols * sx + sx / 2;
        let top = usize::min(usize::max(y, h / 2) - h / 2, rows - h);
        let left = usize::min(usize::max(x, w / 2) - w / 2, cols - w);
        let mut ar = SharedMemory::<f32>::new(AREA);
        let mut ai = SharedMemory::<f32>::new(AREA);
        let mut br = SharedMemory::<f32>::new(AREA);
        let mut bi = SharedMemory::<f32>::new(AREA);
        let mut real = 0.0f32;
        let mut imag = 0.0f32;
        let a = row_tile * TILE + i;
        let b = col_tile * TILE + i;
        let t = i * PITCH + j;
        let mut sample = j;
        for _ in 0..(h * w + TILE - 1) / TILE {
            let idx = (top + sample / w) * cols + left + sample % w;
            let mut weight = 1.0f32;
            if weighted && sample < h * w {
                weight = f32::sqrt(weights[p * h * w + sample]);
            }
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
            sync_cube();
            #[unroll]
            for k in 0..TILE {
                let u = i * PITCH + k;
                let v = j * PITCH + k;
                real += ar[u] * br[v] + ai[u] * bi[v];
                imag += ai[u] * br[v] - ar[u] * bi[v];
            }
            sync_cube();
            sample += TILE;
        }
        let col = col_tile * TILE + j;
        if a < n && col <= a {
            let lower = 2 * ((p * n + a) * n + col);
            let upper = 2 * ((p * n + col) * n + a);
            out[lower] = real;
            out[lower + 1] = imag;
            out[upper] = real;
            out[upper + 1] = -imag;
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
