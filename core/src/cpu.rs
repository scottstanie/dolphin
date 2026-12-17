//! Rayon backend. Workers keep just one window and its small matrices.
use num_complex::Complex32 as C;
use rayon::prelude::*;

use crate::{
    Grid, Options,
    solver::{Solver, magnitude, unit},
};

pub(crate) fn link(g: Grid, slcs: &[C], weights: Option<&[f32]>) -> Vec<f32> {
    link_with_budget(g, slcs, weights, FLATTEN_CACHE_BYTES)
}

fn link_with_budget(g: Grid, slcs: &[C], weights: Option<&[f32]>, budget: usize) -> Vec<f32> {
    // On long, sparse stacks, removing unsupported samples saves work for
    // every date pair. Preserve the existing IEEE behavior for infinities.
    let packed = g.n >= 32
        && weights.is_some_and(|w| w.iter().filter(|&&x| x == 0.).count() > w.len() / 3)
        && !crate::any_sample(slcs, |z| z.is_infinite());
    let flat = g
        .opt
        .flatten
        .then(|| flatten(g, slcs, weights, packed, budget));
    let mut data = vec![0.; g.width() * g.pixels()];
    data.par_chunks_mut(g.width()).enumerate().for_each_init(
        || Window::new(g, packed),
        |win, (p, dst)| {
            if let Some(Flattened { data, original }) = &flat {
                if original.is_none() {
                    win.covariance(g, slcs, weights, p);
                    std::mem::swap(&mut win.c, &mut win.raw);
                }
                win.covariance(g, data, weights, p);
                let len = g.n * g.n;
                let raw = match original {
                    Some(all) => &all[p * len..(p + 1) * len],
                    None => win.raw.as_slice(),
                };
                for (c, &z) in win.c.iter_mut().zip(raw) {
                    *c = unit(z) * magnitude(*c);
                }
            } else {
                win.covariance(g, slcs, weights, p);
            }
            finish(&mut win.c, &mut win.solver, g.opt, dst);
        },
    );
    data
}

// Keep the first covariance matrices when a whole block fits the budget.
// Recompute them for larger blocks to bound memory per phase worker.
const FLATTEN_CACHE_BYTES: usize = 64 * 1024 * 1024;

struct Flattened {
    data: Vec<C>,
    original: Option<Vec<C>>,
}

// The first pass uses the EVD vector itself, including its component amplitudes.
// Dolphin repeats it to the input grid, leaving a zero fringe for odd sizes.
fn flatten(g: Grid, slcs: &[C], weights: Option<&[f32]>, packed: bool, budget: usize) -> Flattened {
    let size = g.pixels().saturating_mul(g.n).saturating_mul(g.n);
    let mut raw = (size <= budget / size_of::<C>()).then(|| vec![C::ZERO; size]);
    let mut v = vec![C::ZERO; g.pixels() * g.n];
    let evd = Options {
        use_evd: true,
        evd_max_updates: g.opt.evd_max_updates,
        evd_tolerance: g.opt.evd_tolerance,
        ..Default::default()
    };
    let matrices = match &mut raw {
        Some(all) => rayon::iter::Either::Left(all.par_chunks_mut(g.n * g.n).map(Some)),
        None => rayon::iter::Either::Right((0..g.pixels()).into_par_iter().map(|_| None)),
    };
    v.par_chunks_mut(g.n)
        .zip(matrices)
        .enumerate()
        .for_each_init(
            || Window::new(g, packed),
            |win, (p, (dst, cached))| {
                win.covariance(g, slcs, weights, p);
                win.solver.solve(&win.c, evd, &mut []);
                dst.copy_from_slice(&win.solver.vector);
                if let Some(c) = cached {
                    c.copy_from_slice(&win.c);
                }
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
    Flattened {
        data: flat,
        original: raw,
    }
}

// Preserve the same eight partial sums and final order on both architectures.
const LANES: usize = 8;
type Lanes = [f32; LANES];

struct Window {
    slots: Vec<(usize, f32)>,
    real: Vec<Lanes>,
    imag: Vec<Lanes>,
    power: Vec<f32>,
    c: Vec<C>,
    raw: Vec<C>,
    solver: Solver,
}

impl Window {
    fn new(g: Grid, packed: bool) -> Self {
        let chunks = (g.h * g.w).div_ceil(LANES) * g.n;
        Self {
            slots: if packed {
                vec![(0, 0.); (g.h * g.w).next_multiple_of(LANES)]
            } else {
                Vec::new()
            },
            real: vec![[0.; LANES]; chunks],
            imag: vec![[0.; LANES]; chunks],
            power: vec![0.; g.n],
            c: vec![C::ZERO; g.n * g.n],
            raw: vec![C::ZERO; if g.opt.flatten { g.n * g.n } else { 0 }],
            solver: Solver::new(g.n),
        }
    }

    // Preserve the eight reduction lanes. Compact each independently so
    // every nonzero product keeps its original accumulation order.
    fn gather_sparse(&mut self, g: Grid, slcs: &[C], origin: usize, weights: &[f32]) -> usize {
        let mut counts = [0usize; LANES];
        for (row_idx, row) in weights.chunks_exact(g.w).enumerate() {
            for (col, &weight) in row.iter().enumerate() {
                if weight > 0. {
                    let lane = (row_idx * g.w + col) % LANES;
                    self.slots[counts[lane] * LANES + lane] =
                        (row_idx * g.cols + col, weight.sqrt());
                    counts[lane] += 1;
                }
            }
        }
        let chunks = *counts.iter().max().unwrap();
        for (lane, &count) in counts.iter().enumerate() {
            for pos in count..chunks {
                self.slots[pos * LANES + lane] = (0, 0.);
            }
        }
        let slots = &self.slots[..chunks * LANES];
        for date in 0..g.n {
            let offset = date * g.rows * g.cols + origin;
            let start = date * chunks * LANES;
            let re = &mut self.real.as_flattened_mut()[start..start + slots.len()];
            let im = &mut self.imag.as_flattened_mut()[start..start + slots.len()];
            for ((a, b), &(i, weight)) in re.iter_mut().zip(im).zip(slots) {
                let z = slcs[offset + i];
                let z = if z.is_nan() { C::ZERO } else { z };
                *a = z.re * weight;
                *b = z.im * weight;
            }
        }
        chunks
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
        let weights = weights.map(|w| &w[p * samples..(p + 1) * samples]);
        let chunks = if let Some(w) = weights
            && !self.slots.is_empty()
        {
            self.gather_sparse(g, slcs, origin, w)
        } else {
            let chunks = samples.div_ceil(LANES);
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
            chunks
        };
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

#[cfg(not(target_arch = "aarch64"))]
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

// With scalar arrays LLVM packs the real and imaginary parts of each
// sample into two lanes on arm64. Use all four lanes of each NEON vector
// for independent samples, without changing the order of the sums.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot(ar: &[Lanes], ai: &[Lanes], br: &[Lanes], bi: &[Lanes]) -> C {
    use wide::f32x8;

    let mut re = f32x8::ZERO;
    let mut im = f32x8::ZERO;
    for ((a, b), (c, d)) in ar.iter().zip(ai).zip(br.iter().zip(bi)) {
        let [a, b, c, d] = [*a, *b, *c, *d].map(f32x8::from);
        re += a * c + b * d;
        im += b * c - a * d;
    }
    C::new(re.to_array().iter().sum(), im.to_array().iter().sum())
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
        dst[3 * n + 3] = closure_coherence(c, mag, &mut solver.triangle_sums);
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
fn closure_coherence(c: &[C], mag: &[f32], sums: &mut [[f32; 2]]) -> f32 {
    let n = sums.len();
    let missing = (0..n).filter(|i| c[i * (n + 1)].re == 0.).count();
    let mut num = missing as f64 / 3.;
    let mut den = num;
    for i in 0..n {
        let row = &c[i * n..(i + 1) * n];
        let weights = &mag[i * n..(i + 1) * n];
        sums[i + 1..].fill([0.; 2]);
        // C is Hermitian. Read row k contiguously and vectorize across
        // independent j, retaining increasing k order within each triangle sum.
        for k in i + 2..n {
            let other = &c[k * n..(k + 1) * n];
            let other_weights = &mag[k * n..(k + 1) * n];
            let z = row[k].conj();
            for j in i + 1..k {
                let product = other[j].conj() * z;
                sums[j][0] += row[j].re * product.re - row[j].im * product.im;
                sums[j][1] += other_weights[j] * weights[k];
            }
        }
        for j in i + 1..n {
            num += sums[j][0] as f64;
            den += (weights[j] * sums[j][1]) as f64;
        }
    }
    if den > 0. {
        (num / den).max(0.) as f32
    } else {
        0.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weighted_stack() -> (Grid, Vec<C>, Vec<f32>) {
        let opt = Options {
            half_window: [2, 3],
            strides: [2, 3],
            use_evd: true,
            flatten: true,
            ..Default::default()
        };
        let g = Grid::new([34, 9, 15], opt).unwrap();
        let mut slcs: Vec<_> = (0..g.n * g.rows * g.cols)
            .map(|i| C::from_polar(1. + (i % 7) as f32, (i as f32 * 0.017).sin()))
            .collect();
        slcs[g.rows * g.cols + 8].re = f32::NAN;
        let weights = (0..g.pixels())
            .flat_map(|p| {
                (0..g.h * g.w).map(move |j| match p % 5 {
                    0 | 4 => 1.,
                    1 if j % LANES == 0 => 0.7,
                    2 if j % 3 == 1 => (j + 1) as f32 / 21.,
                    _ => 0.,
                })
            })
            .collect();
        (g, slcs, weights)
    }

    #[test]
    fn sparse_weights_keep_ieee_behavior_at_infinite_samples() {
        let (mut g, mut slcs, mut weights) = weighted_stack();
        g.opt.flatten = false;
        weights.fill(0.);
        for w in weights.chunks_mut(g.h * g.w) {
            w[0] = 1.;
        }
        // Dropping the second location would turn infinity times zero into
        // a finite observation. A missing complex sample is treated as zero.
        slcs[1].im = f32::INFINITY;
        let mut dense = Window::new(g, false);
        dense.covariance(g, &slcs, Some(&weights), 0);
        let mut expected = vec![0.; g.width()];
        finish(&mut dense.c, &mut dense.solver, g.opt, &mut expected);
        let actual = link(g, &slcs, Some(&weights));
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        slcs[1].re = f32::NAN;
        let missing = link(g, &slcs, Some(&weights));
        assert_ne!(actual[0].to_bits(), missing[0].to_bits());
    }

    #[test]
    fn sparse_gather_preserves_dense_sums_across_reused_windows() {
        let (g, slcs, weights) = weighted_stack();
        let mut dense = Window::new(g, false);
        let mut sparse = Window::new(g, true);
        for p in 0..g.pixels() {
            dense.covariance(g, &slcs, Some(&weights), p);
            sparse.covariance(g, &slcs, Some(&weights), p);
            for (a, b) in dense.c.iter().zip(&sparse.c) {
                assert_eq!(a.re.to_bits(), b.re.to_bits());
                assert_eq!(a.im.to_bits(), b.im.to_bits());
            }
        }
    }

    #[test]
    fn flatten_cache_and_recomputation_match_including_missing_samples() {
        let (g, slcs, weights) = weighted_stack();
        let bytes = g.pixels() * g.n * g.n * size_of::<C>();
        assert!(
            flatten(g, &slcs, Some(&weights), true, bytes)
                .original
                .is_some()
        );
        assert!(
            flatten(g, &slcs, Some(&weights), true, bytes - 1)
                .original
                .is_none()
        );
        let stored = link(g, &slcs, Some(&weights));
        let computed = link_with_budget(g, &slcs, Some(&weights), 0);
        assert!(stored.iter().any(|x| x.is_nan()));
        assert!(stored.iter().any(|x| x.is_finite() && *x != 0.));
        for (a, b) in stored.iter().zip(computed) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn covariance_preserves_lane_order() {
        let samples = |offset: f32| -> Vec<Lanes> {
            (0..32)
                .map(|k| std::array::from_fn(|i| (offset + (k * LANES + i) as f32).sin()))
                .collect()
        };
        let [a, b, c, d] = [0.0, 1.4, 2.1, 0.1].map(samples);
        let expected: C = (0..LANES)
            .map(|i| {
                (0..a.len())
                    .map(|k| C::new(a[k][i], b[k][i]) * C::new(c[k][i], -d[k][i]))
                    .sum::<C>()
            })
            .sum();
        assert_eq!(dot(&a, &b, &c, &d), expected);
    }

    #[test]
    fn closure_matches_ordered_triangles() {
        for n in [2, 3, 7, 25, 45, 78] {
            let mut c = vec![C::ZERO; n * n];
            for i in 1..n {
                c[i * n + i] = C::ONE;
                for j in i + 1..n {
                    let t = (i * n + j) as f32;
                    let z = C::from_polar(0.6 + 0.3 * t.sin(), 0.5 * t.cos());
                    c[i * n + j] = z;
                    c[j * n + i] = z.conj();
                }
            }
            let mag: Vec<_> = c.iter().copied().map(magnitude).collect();
            // The unsupported first acquisition contributes one third to each sum.
            let (mut num, mut den) = (1.0_f64 / 3., 1.0_f64 / 3.);
            for i in 0..n {
                for j in i + 1..n {
                    let mut top = 0.;
                    let mut bottom = 0.;
                    for k in j + 1..n {
                        let pair = c[j * n + k] * c[i * n + k].conj();
                        top += (c[i * n + j] * pair).re;
                        bottom += mag[j * n + k] * mag[i * n + k];
                    }
                    num += f64::from(top);
                    den += f64::from(mag[i * n + j] * bottom);
                }
            }
            let mut scratch = vec![[f32::NAN; 2]; n];
            assert_eq!(
                closure_coherence(&c, &mag, &mut scratch),
                (num / den) as f32
            );
        }
    }
}
