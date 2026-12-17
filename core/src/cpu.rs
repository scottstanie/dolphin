//! Rayon backend. Workers keep just one window and its small matrices.
use num_complex::Complex32 as C;
use rayon::prelude::*;

use crate::{
    Grid, Options,
    solver::{Solver, magnitude, unit},
};

pub(crate) fn link(g: Grid, slcs: &[C], weights: Option<&[f32]>) -> Vec<f32> {
    let flat = g.opt.flatten.then(|| flatten(g, slcs, weights));
    let mut data = vec![0.; g.width() * g.pixels()];
    data.par_chunks_mut(g.width()).enumerate().for_each_init(
        || Window::new(g),
        |win, (p, dst)| {
            win.covariance(g, slcs, weights, p);
            if let Some(flat) = &flat {
                std::mem::swap(&mut win.c, &mut win.raw);
                win.covariance(g, flat, weights, p);
                for (c, &raw) in win.c.iter_mut().zip(&win.raw) {
                    *c = unit(raw) * magnitude(*c);
                }
            }
            finish(&mut win.c, &mut win.solver, g.opt, dst);
        },
    );
    data
}

// The first pass uses the EVD vector itself, including its component amplitudes.
// Dolphin repeats it to the input grid, leaving a zero fringe for odd sizes.
pub(crate) fn flatten(g: Grid, slcs: &[C], weights: Option<&[f32]>) -> Vec<C> {
    let mut v = vec![C::ZERO; g.pixels() * g.n];
    let evd = Options {
        use_evd: true,
        ..Default::default()
    };
    v.par_chunks_mut(g.n).enumerate().for_each_init(
        || Window::new(g),
        |win, (p, dst)| {
            win.covariance(g, slcs, weights, p);
            win.solver.solve(&win.c, evd, &mut []);
            dst.copy_from_slice(&win.solver.vector);
        },
    );
    let sy = g.rows / g.out_rows;
    let sx = g.cols / g.out_cols;
    let mut flat = vec![C::ZERO; slcs.len()];
    flat.par_chunks_mut(g.cols)
        .enumerate()
        .for_each(|(r, row)| {
            let y = (r % g.rows) / sy;
            let date = r / g.rows;
            if y >= g.out_rows {
                return;
            }
            for (x, z) in row[..g.out_cols * sx].iter_mut().enumerate() {
                let p = y * g.out_cols + x / sx;
                *z = slcs[r * g.cols + x] * v[p * g.n + date].conj();
            }
        });
    flat
}

// Fixed-width partial sums let LLVM vectorize on both arm64 and x86_64,
// without reassociating an unbounded float reduction.
const LANES: usize = 8;
type Lanes = [f32; LANES];

struct Window {
    real: Vec<Lanes>,
    imag: Vec<Lanes>,
    power: Vec<f32>,
    c: Vec<C>,
    raw: Vec<C>,
    solver: Solver,
}

impl Window {
    fn new(g: Grid) -> Self {
        let chunks = (g.h * g.w).div_ceil(LANES) * g.n;
        Self {
            real: vec![[0.; LANES]; chunks],
            imag: vec![[0.; LANES]; chunks],
            power: vec![0.; g.n],
            c: vec![C::ZERO; g.n * g.n],
            raw: vec![C::ZERO; if g.opt.flatten { g.n * g.n } else { 0 }],
            solver: Solver::new(g.n),
        }
    }

    fn covariance(&mut self, g: Grid, slcs: &[C], weights: Option<&[f32]>, p: usize) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: checked once per window, outside the date-pair loop.
            return unsafe { self.covariance_avx2(g, slcs, weights, p) };
        }
        self.covariance_inner(g, slcs, weights, p);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn covariance_avx2(&mut self, g: Grid, slcs: &[C], weights: Option<&[f32]>, p: usize) {
        self.covariance_inner(g, slcs, weights, p);
    }

    // Compile both a portable implementation and a vectorized x86 variant
    // without imposing a target-cpu requirement on the rest of the wheel.
    #[inline(always)]
    fn covariance_inner(&mut self, g: Grid, slcs: &[C], weights: Option<&[f32]>, p: usize) {
        let origin = g.origin(p);
        let samples = g.h * g.w;
        let chunks = samples.div_ceil(LANES);
        let weights = weights.map(|w| &w[p * samples..(p + 1) * samples]);
        for date in 0..g.n {
            let offset = date * g.rows * g.cols + origin;
            let start = date * chunks * LANES;
            let re = &mut self.real.as_flattened_mut()[start..start + samples];
            let im = &mut self.imag.as_flattened_mut()[start..start + samples];
            for r in 0..g.h {
                let base = offset + r * g.cols;
                for (j, &z) in slcs[base..base + g.w].iter().enumerate() {
                    let k = r * g.w + j;
                    let z = if z.is_nan() { C::ZERO } else { z };
                    let w = weights.map_or(1., |w| w[k].sqrt());
                    re[k] = z.re * w;
                    im[k] = z.im * w;
                }
            }
        }
        for i in 0..g.n {
            let range = i * chunks..(i + 1) * chunks;
            let (ar, ai) = (&self.real[range.clone()], &self.imag[range]);
            for j in 0..=i {
                let other = j * chunks..(j + 1) * chunks;
                let cross = dot(ar, ai, &self.real[other.clone()], &self.imag[other]);
                if i == j {
                    self.power[i] = cross.re;
                }
                self.c[i * g.n + j] = cross;
            }
        }
        for i in 0..g.n {
            for j in 0..=i {
                let scale = (self.power[i] * self.power[j]).sqrt();
                let z = if scale > 1e-6 {
                    self.c[i * g.n + j] / scale
                } else {
                    C::ZERO
                };
                self.c[i * g.n + j] = z;
                self.c[j * g.n + i] = z.conj();
            }
        }
    }
}

#[inline(always)]
fn dot(ar: &[Lanes], ai: &[Lanes], br: &[Lanes], bi: &[Lanes]) -> C {
    let mut re = [0.; LANES];
    let mut im = [0.; LANES];
    for ((a, b), (c, d)) in ar.iter().zip(ai).zip(br.iter().zip(bi)) {
        for i in 0..LANES {
            re[i] += a[i] * c[i] + b[i] * d[i];
            im[i] += b[i] * c[i] - a[i] * d[i];
        }
    }
    C::new(re.iter().sum(), im.iter().sum())
}

pub(crate) fn finish(c: &mut [C], solver: &mut Solver, opt: Options, dst: &mut [f32]) {
    let n = solver.vector.len();
    if let Some(lag) = opt.lag {
        for (i, row) in c.chunks_mut(n).enumerate() {
            for (j, z) in row.iter_mut().enumerate() {
                if i.abs_diff(j) >= lag {
                    *z = C::ZERO;
                }
            }
        }
    }
    let (value, emi) = solver.solve(c, opt, &mut dst[2 * n..3 * n]);
    let no_support = (0..n).any(|i| c[i * (n + 1)].re == 0.);
    for (pair, z) in dst[..2 * n]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(&mut solver.vector)
    {
        pair.copy_from_slice(&[z.re, z.im]);
        *z = unit(*z);
    }
    let v = &solver.vector;
    let mag = &solver.mag;
    let mut diff = C::ZERO;
    for i in 0..n {
        for j in i + 1..n {
            diff += unit(c[i * n + j]) * (v[i].conj() * v[j]);
        }
    }
    dst[3 * n] = magnitude(diff) / (n * (n - 1) / 2) as f32;
    if no_support {
        dst[..=3 * n].fill(f32::NAN);
    }
    dst[3 * n + 1] = value;
    dst[3 * n + 2] = f32::from(emi);
    if opt.lag.unwrap_or(n) >= 3 {
        dst[3 * n + 3] = closure_coherence(c, mag, n);
        for i in 0..n - 2 {
            let a = i * (n + 1) + 1;
            let z = c[a] * c[a + n + 1] * c[a + 1].conj();
            dst[3 * n + 4 + i] = if z == C::ZERO { 0. } else { z.arg() };
        }
    }
    let mut k = 4 * n + 2;
    for lag in 1..=opt.nearest {
        for i in 0..n - lag {
            dst[k] = mag[i * (n + 1) + lag];
            k += 1;
        }
    }
}

// Sum each unordered triangle once. The extra term preserves Dolphin's
// trace formula when an unsupported date has a zero diagonal.
fn closure_coherence(c: &[C], mag: &[f32], n: usize) -> f32 {
    let missing = (0..n).filter(|i| c[i * (n + 1)].re == 0.).count();
    let mut num = missing as f64 / 3.;
    let mut den = num;
    for i in 0..n {
        for j in i + 1..n {
            let z = c[i * n + j];
            let mut sum = 0.;
            let mut weight = 0.;
            for k in j + 1..n {
                let product = c[j * n + k] * c[i * n + k].conj();
                sum += z.re * product.re - z.im * product.im;
                weight += mag[j * n + k] * mag[i * n + k];
            }
            num += sum as f64;
            den += (mag[i * n + j] * weight) as f64;
        }
    }
    if den > 0. {
        (num / den).max(0.) as f32
    } else {
        0.
    }
}
