//! Each 32-lane plane owns one power iteration. Lanes read adjacent columns
//! of the Hermitian operator for EVD or shifted inverse iteration.
//! The Rayleigh quotient always uses the original weighted matrix.
use super::small::RETRY;
use cubecl::prelude::*;

const LANES: usize = 32;

#[cube]
fn length(x: f32, y: f32) -> f32 {
    f32::sqrt(x * x + y * y)
}

#[cube(launch)]
pub fn power(
    c: &Array<f32>,
    matrix: &Array<f32>,
    params: &Array<u32>,
    out: &mut Array<f32>,
    evd_max_updates: u32,
    evd_tol_squared: f32,
    #[comptime] chunks: usize,
    #[comptime] preliminary: bool,
    #[comptime] prepared: bool,
) {
    let p = CUBE_POS_X as usize;
    let n = params[7] as usize;
    let reference = params[10] as usize;
    let mut first = p * params[11] as usize;
    if preliminary {
        first = 2 * (p + params[8] as usize) * n;
    }
    let mut emi = false;
    if prepared {
        let flag = out[first + 3 * n + 2];
        if flag == RETRY {
            terminate!();
        }
        emi = flag == 1.0;
    }
    let lane = UNIT_POS as usize;
    let mut vr = SharedMemory::<f32>::new(chunks * LANES);
    let mut vi = SharedMemory::<f32>::new(chunks * LANES);
    let mut xr = Array::<f32>::new(chunks);
    let mut xi = Array::<f32>::new(chunks);
    let mut missing: f32 = 0.0f32;
    #[unroll]
    for r in 0..chunks {
        let i = lane + r * LANES;
        vr[i] = 1.0 / f32::sqrt(n as f32);
        vi[i] = 0.0;
        if i < n && c[2 * (p * n * n + i * (n + 1))] == 0.0 {
            missing += 1.0f32;
        }
    }
    let unsupported = plane_sum::<f32>(missing) > 0.0;
    sync_cube();
    let mut diff: f32 = 1.0f32;
    let mut value: f32 = 0.0f32;
    let mut updates: u32 = 0u32;
    let mut limit = evd_max_updates;
    let mut tolerance = evd_tol_squared;
    if emi {
        limit = 49u32;
        tolerance = 1e-10f32;
    }
    let mut zero_norm = false;
    // The final matrix product computes the Rayleigh quotient.
    while updates <= limit {
        let mut norm: f32 = 0.0f32;
        let mut quotient: f32 = 0.0f32;
        #[unroll]
        for r in 0..chunks {
            let i = lane + r * LANES;
            let mut re: f32 = 0.0f32;
            let mut im: f32 = 0.0f32;
            if i < n {
                for j in 0..n {
                    let pos = 2 * ((p * n + j) * n + i);
                    let mut a = c[pos];
                    let mut b = c[pos + 1];
                    if emi && (diff <= tolerance || updates >= limit) {
                        a = matrix[pos];
                        b = matrix[pos + 1];
                    }
                    re += a * vr[j] + b * vi[j];
                    im += a * vi[j] - b * vr[j];
                }
                norm += re * re + im * im;
                quotient += re * vr[i] + im * vi[i];
            }
            xr[r] = re;
            xi[r] = im;
        }
        sync_cube();
        if diff <= tolerance || updates >= limit {
            value = plane_sum::<f32>(quotient);
            break;
        }
        let total = plane_sum::<f32>(norm);
        if total == 0.0 {
            zero_norm = true;
            break;
        }
        let scale = 1.0 / f32::sqrt(total);
        let mut change: f32 = 0.0f32;
        #[unroll]
        for r in 0..chunks {
            let i = lane + r * LANES;
            if i < n {
                let re = xr[r] * scale;
                let im = xi[r] * scale;
                let dr = re - vr[i];
                let di = im - vi[i];
                change += dr * dr + di * di;
                vr[i] = re;
                vi[i] = im;
            }
        }
        sync_cube();
        diff = plane_sum::<f32>(change);
        updates += 1u32;
    }
    let a = vr[reference];
    let b = vi[reference];
    let m = length(a, b);
    let mut rr: f32 = 1.0f32;
    let mut ri: f32 = 0.0f32;
    if m > 0.0 {
        rr = a / m;
        ri = b / m;
    }
    if emi {
        let scale = f32::sqrt(n as f32);
        rr *= scale;
        ri *= scale;
    }
    if zero_norm {
        rr = 0.0;
        ri = 0.0;
    }
    #[unroll]
    for r in 0..chunks {
        let i = lane + r * LANES;
        if i < n {
            out[first + 2 * i] = vr[i] * rr + vi[i] * ri;
            out[first + 2 * i + 1] = vi[i] * rr - vr[i] * ri;
            if !preliminary && !prepared {
                out[first + 2 * n + i] = 0.0;
            }
        }
    }
    if !preliminary && lane == 0 {
        out[first + 3 * n + 1] = value;
        if !prepared {
            out[first + 3 * n + 2] = 0.0;
        }
        // A sentinel avoids relying on nonfinite arithmetic under Metal.
        if unsupported {
            out[first + 3 * n + 2] = -1.0;
        }
        if zero_norm {
            out[first + 3 * n + 2] = -2.0;
            if unsupported {
                out[first + 3 * n + 2] = -3.0;
            }
        }
    }
}

// Accumulate all temporal and closure residuals without materializing an
// n-by-n-by-n tensor. Each thread reduces a subset of (i,j) pairs.
#[cube(launch)]
pub fn metrics(c: &Array<f32>, params: &Array<u32>, out: &mut Array<f32>) {
    let p = CUBE_POS_X as usize;
    let n = params[7] as usize;
    let first = p * params[11] as usize;
    if out[first + 3 * n + 2] == RETRY {
        terminate!();
    }
    let nearest = params[12] as usize;
    let base = 2 * p * n * n;
    let lane = UNIT_POS as usize;
    let mut tr: f32 = 0.0f32;
    let mut ti: f32 = 0.0f32;
    let mut numerator: f32 = 0.0f32;
    let mut denominator: f32 = 0.0f32;
    let mut t = lane;
    while t < n * n {
        // Assign consecutive lanes to the same middle date. The inner
        // loop then reads a broadcast element and contiguous columns,
        // and adjacent lanes process the same number of triples.
        let j = t / n;
        let i = t % n;
        let pair = base + 2 * (i * n + j);
        let a = c[pair];
        let b = c[pair + 1];
        if i == j && a == 0.0 {
            numerator += 1.0 / 3.0;
            denominator += 1.0 / 3.0;
        }
        if i < j {
            let lag = j - i;
            let mag = length(a, b);
            if lag <= nearest {
                let offset = (lag - 1) * n - lag * (lag - 1) / 2;
                out[first + 4 * n + 2 + offset + i] = mag;
            }
            let xr = out[first + 2 * i];
            let xi = out[first + 2 * i + 1];
            let yr = out[first + 2 * j];
            let yi = out[first + 2 * j + 1];
            let re = xr * yr + xi * yi;
            let im = xr * yi - xi * yr;
            let norm = length(re, im);
            let mut ur: f32 = 1.0f32;
            let mut ui: f32 = 0.0f32;
            if mag > 0.0 {
                ur = a / mag;
                ui = b / mag;
            }
            if norm > 0.0 {
                tr += (ur * re - ui * im) / norm;
                ti += (ur * im + ui * re) / norm;
            } else {
                tr += ur;
                ti += ui;
            }
            for k in j + 1..n {
                let s = base + 2 * (k * n + j);
                let u = base + 2 * (k * n + i);
                let cr = c[s];
                let ci = c[s + 1];
                let dr = c[u];
                let di = c[u + 1];
                let pr = a * cr + b * ci;
                let pi = b * cr - a * ci;
                let real = pr * dr - pi * di;
                numerator += real;
                denominator += mag * length(cr, ci) * length(dr, di);
                if j == i + 1 && k == j + 1 {
                    let imaginary = pr * di + pi * dr;
                    // Metal can produce NaN for atan2(0, 0).
                    let mut angle = 0.0f32;
                    if imaginary != 0.0 || real != 0.0 {
                        angle = f32::atan2(imaginary, real);
                    }
                    out[first + 3 * n + 4 + i] = angle;
                }
            }
        }
        t += CUBE_DIM as usize;
    }
    let mut partial = SharedMemory::<f32>::new(16usize);
    let sum_r = plane_sum::<f32>(tr);
    let sum_i = plane_sum::<f32>(ti);
    let sum_n = plane_sum::<f32>(numerator);
    let sum_d = plane_sum::<f32>(denominator);
    if UNIT_POS_PLANE == 0 {
        let k = lane / LANES * 4;
        partial[k] = sum_r;
        partial[k + 1] = sum_i;
        partial[k + 2] = sum_n;
        partial[k + 3] = sum_d;
    }
    sync_cube();
    if lane == 0 {
        let real = partial[0] + partial[4] + partial[8] + partial[12];
        let imag = partial[1] + partial[5] + partial[9] + partial[13];
        let num = partial[2] + partial[6] + partial[10] + partial[14];
        let den = partial[3] + partial[7] + partial[11] + partial[15];
        out[first + 3 * n] = length(real, imag) / ((n * (n - 1) / 2) as f32);
        let mut closure: f32 = 0.0f32;
        if den > 0.0 && params[9] >= 3u32 {
            closure = f32::max(num / den, 0.0);
        }
        out[first + 3 * n + 3] = closure;
    }
}

// Apply the EVD weights once per matrix element, outside the iterative solve.
// Keep the original coherence matrix available for the diagnostics kernel.
#[cube(launch)]
pub fn weight(c: &Array<f32>, weighted: &mut Array<f32>, params: &Array<u32>) {
    let p = CUBE_POS_X as usize;
    let n = params[7] as usize;
    let mut t = UNIT_POS as usize;
    while t < n * n {
        let k = 2 * (p * n * n + t);
        let a = c[k];
        let b = c[k + 1];
        let w = length(a, b);
        weighted[k] = a * w;
        weighted[k + 1] = b * w;
        t += CUBE_DIM as usize;
    }
}
