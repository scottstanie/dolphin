//! Normalize phases or difference nearby dates, then reduce temporal
//! cosine similarities. Each workgroup owns one pixel's small order statistic.
use cubecl::prelude::*;

const INVALID: f32 = -2.0;

#[cube(launch)]
pub fn prepare(slcs: &Array<f32>, pairs: &Array<u32>, output: &mut Array<f32>, pixels: u32) {
    let p = ABSOLUTE_POS_X as usize;
    let k = CUBE_POS_Y as usize;
    let total = pixels as usize;
    if p < total {
        let mut re = 1.0f32;
        let mut im = 0.0f32;
        #[unroll]
        for side in 0..2usize {
            // Acquisition zero is the fixed unit reference.
            let date = pairs[2 * k + side] as usize;
            if date > 0 {
                let q = 2 * ((date - 1) * total + p);
                let a = slcs[q];
                let b = slcs[q + 1];
                let m = f32::sqrt(a * a + b * b);
                if m > 0.0 {
                    let x = re;
                    let y = im;
                    re = (a * x + b * y) / m;
                    im = (b * x - a * y) / m;
                } else {
                    im = -im;
                }
            }
        }
        let out = 2 * (k * total + p);
        output[out] = re;
        output[out + 1] = im;
    }
}

#[cube(launch)]
pub fn reduce(
    phases: &Array<f32>,
    offsets: &Array<i32>,
    mask: &Array<u32>,
    params: &Array<u32>,
    output: &mut Array<f32>,
    #[comptime] padded: usize,
    #[comptime] median: bool,
) {
    let y = CUBE_POS_Y as usize;
    let x = CUBE_POS_X as usize;
    let rows = params[0] as usize;
    let cols = params[1] as usize;
    let count = params[2] as usize;
    let dates = params[3] as usize;
    let p = y * cols + x;
    let lane = UNIT_POS as usize;
    if mask[p] == 0u32 {
        if lane == 0 {
            output[p] = -2.0;
        }
    } else {
        let mut scratch = SharedMemory::<f32>::new(padded);
        let mut k = lane;
        while k < padded {
            let mut value = INVALID.runtime();
            if k < count {
                let r = i32::clamp(y as i32 + offsets[2 * k], 0i32, rows as i32 - 1i32);
                let c = i32::clamp(x as i32 + offsets[2 * k + 1], 0i32, cols as i32 - 1i32);
                let q = r as usize * cols + c as usize;
                if q != p && mask[q] != 0u32 {
                    let mut dot = 0.0f32;
                    for t in 0..dates {
                        let i = 2 * (t * rows * cols + p);
                        let j = 2 * (t * rows * cols + q);
                        dot += phases[i] * phases[j] + phases[i + 1] * phases[j + 1];
                    }
                    value = dot / dates as f32;
                }
            }
            scratch[k] = value;
            k += CUBE_DIM as usize;
        }
        sync_cube();
        if median {
            // Bitonic sort. Each pair belongs to one thread per pass.
            // Invalid samples (-2) precede all valid cosines.
            let mut span: usize = 2usize;
            while span <= padded {
                let mut step: usize = span / 2;
                while step > 0 {
                    let mut pair = lane;
                    while pair < padded / 2 {
                        let a = 2 * pair - pair % step;
                        let b = a + step;
                        let l = scratch[a];
                        let r = scratch[b];
                        if (a / span) & 1 == 0 {
                            scratch[a] = f32::min(l, r);
                            scratch[b] = f32::max(l, r);
                        } else {
                            scratch[a] = f32::max(l, r);
                            scratch[b] = f32::min(l, r);
                        }
                        pair += CUBE_DIM as usize;
                    }
                    sync_cube();
                    step /= 2;
                }
                span *= 2;
            }
            if lane == 0 {
                let mut lo: usize = 0usize;
                let mut hi = padded.runtime();
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if scratch[mid] < -1.5 {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let mut result = INVALID.runtime();
                if lo < padded {
                    result = 0.5 * (scratch[(lo + padded - 1) / 2] + scratch[(lo + padded) / 2]);
                }
                output[p] = result;
            }
        } else {
            let mut step = padded.runtime() / 2;
            while step > 0 {
                let mut a = lane;
                while a < step {
                    scratch[a] = f32::max(scratch[a], scratch[a + step]);
                    a += CUBE_DIM as usize;
                }
                sync_cube();
                step /= 2;
            }
            if lane == 0 {
                output[p] = scratch[0];
            }
        }
    }
}
