//! Batched positive-definite solves for at most 48 acquisitions. A rejected
//! pivot sends just that pixel to the double-precision CPU solver.
use cubecl::prelude::*;

/// Three f32 matrices must fit in 32 KiB of threadgroup memory.
pub(super) const MAX_DATES: usize = 48;
/// The ordinary estimator values are zero (EVD) and one (EMI). Positive
/// values above one are internal to the GPU and never escape the batch.
pub(super) const RETRY: f32 = 2.0;

/// Invert a Hermitian matrix using successive scalar Schur complements.
/// Within a sweep only the pivot row and column are shared between threads.
/// Their updates must wait until every other entry has consumed the old data.
#[cube]
fn invert(
    a: &mut SharedMemory<f32>,
    b: &mut SharedMemory<f32>,
    n: usize,
    #[comptime] complex: bool,
) -> bool {
    let id = UNIT_POS as usize;
    let mut valid = true;
    for k in 0..n {
        let p = a[k * (n + 1)];
        // A bad pivot is a request for the CPU factorization, never a
        // scientific decision to switch estimators or regularize the data.
        if p < 1e-3 || p > 1e3 {
            valid = false;
            break;
        }
        let inv = 1.0f32 / p;
        let mut t = id;
        while t < n * n {
            let i = t / n;
            let j = t % n;
            if i != k && j != k {
                let u = i * n + k;
                let v = k * n + j;
                let x = a[u] * inv;
                let y = a[v];
                let mut re = x * y;
                if complex {
                    let w = b[u] * inv;
                    let z = b[v];
                    re -= w * z;
                    b[t] -= x * z + w * y;
                }
                a[t] -= re;
            }
            t += CUBE_DIM as usize;
        }
        sync_cube();
        if id < n {
            if id == k {
                a[k * (n + 1)] = inv;
                if complex {
                    b[k * (n + 1)] = 0.0;
                }
            } else {
                let i = id * n + k;
                let j = k * n + id;
                a[i] *= -inv;
                a[j] *= inv;
                if complex {
                    b[i] *= -inv;
                    b[j] *= inv;
                }
            }
        }
        sync_cube();
    }
    valid
}

/// Prepare the operator for either weighted power iteration or shifted
/// inverse iteration, and optionally compute the reduced Fisher covariance.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn prepare(
    c: &Array<f32>,
    params: &Array<u32>,
    config: &Array<f32>,
    matrix: &mut Array<f32>,
    op: &mut Array<f32>,
    out: &mut Array<f32>,
    #[comptime] emi: bool,
    #[comptime] bound: bool,
    #[comptime] area: usize,
) {
    let id = UNIT_POS as usize;
    let pixel = CUBE_POS_X as usize;
    let n = params[7] as usize;
    let reference = params[10] as usize;
    let base = 2 * pixel * n * n;
    let first = pixel * params[11] as usize;
    let beta = config[0];
    let cutoff = config[1];
    let mut a = SharedMemory::<f32>::new(area);
    let mut b = SharedMemory::<f32>::new(area);
    let mut fisher = SharedMemory::<f32>::new(area);
    let mut t = id;
    while t < n * n {
        let pos = base + 2 * t;
        let x = c[pos];
        let y = c[pos + 1];
        let mag = f32::sqrt(x * x + y * y);
        let mut g = mag * (1.0 - beta);
        let diagonal = t / n == t % n;
        if diagonal {
            g += beta;
        }
        if g < cutoff {
            g = 0.0;
        }
        if diagonal {
            g += config[3];
            // Send empty dates through the CPU's no-support and gauge logic.
            if mag == 0.0 {
                g = 0.0;
            }
        }
        a[t] = g;
        fisher[t] = g;
        t += CUBE_DIM as usize;
    }
    sync_cube();
    let mut valid = invert(&mut a, &mut b, n, false);
    if valid {
        let mut t = id;
        while t < n * n {
            let pos = base + 2 * t;
            let x = c[pos];
            let y = c[pos + 1];
            let inv = a[t];
            if bound {
                fisher[t] *= inv;
            }
            let mut weight = f32::sqrt(x * x + y * y);
            if emi {
                weight = inv;
            }
            let mut re = x * weight;
            let im = y * weight;
            matrix[pos] = re;
            matrix[pos + 1] = im;
            if emi && t / n == t % n {
                re -= config[4];
            }
            a[t] = re;
            b[t] = im;
            t += CUBE_DIM as usize;
        }
        sync_cube();
        if bound {
            // Evaluate row sums before deleting the reference row and column.
            // No ridge is added to the phase information matrix.
            if id < n {
                let mut diag = 0.0f32;
                for j in 0..n {
                    if j != id {
                        diag -= fisher[id * n + j];
                    }
                }
                fisher[id * (n + 1)] = diag;
            }
            sync_cube();
            if id < n {
                if id == reference {
                    fisher[id * (n + 1)] = 1.0;
                } else {
                    fisher[id * n + reference] = 0.0;
                    fisher[reference * n + id] = 0.0;
                }
            }
            sync_cube();
            valid = invert(&mut fisher, &mut b, n, false);
        }
        if emi && valid {
            valid = invert(&mut a, &mut b, n, true);
        }
    }
    if valid {
        let mut t = id;
        while t < n * n {
            let pos = base + 2 * t;
            op[pos] = a[t];
            op[pos + 1] = b[t];
            t += CUBE_DIM as usize;
        }
        if id < n {
            let mut std = 0.0f32;
            if bound && id != reference {
                std = f32::sqrt(fisher[id * (n + 1)] / (2.0 * config[2]));
            }
            out[first + 2 * n + id] = std;
        }
    }
    if id == 0 {
        let mut flag = 0.0f32;
        if emi {
            flag = 1.0;
        }
        if !valid {
            flag = RETRY;
        }
        out[first + 3 * n + 2] = flag;
    }
}

/// Compact sparse retries on the device to avoid downloading the entire
/// coherence tensor when only a few pixels need a CPU solve.
#[cube(launch)]
pub fn gather(c: &Array<f32>, indices: &Array<u32>, dst: &mut Array<f32>, width: u32) {
    let p = CUBE_POS_X as usize;
    let width = width as usize;
    let start = indices[p] as usize * width;
    let mut t = UNIT_POS as usize;
    while t < width {
        dst[p * width + t] = c[start + t];
        t += CUBE_DIM as usize;
    }
}
