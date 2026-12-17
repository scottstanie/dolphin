//! Spatial searches for Dolphin. Keep the GLRT and KS border conventions
//! separate: a dynamic slice wraps negative starts, KS skips incomplete windows.
use crate::{Backend, Error, Grid, Options, solver::unit};
use num_complex::Complex32 as C;
use rayon::prelude::*;

/// Select homogeneous neighbors from a row-major grid of squared Rayleigh
/// scales. Threshold is the critical value per acquisition. Output axes are
/// (looked rows, looked cols, window rows, window cols). Exclude the center.
pub fn glrt(
    scale: &[f32],
    [rows, cols]: [usize; 2],
    half_window: [usize; 2],
    strides: [usize; 2],
    threshold: f64,
) -> Result<Vec<bool>, Error> {
    if rows.checked_mul(cols) != Some(scale.len()) || !threshold.is_finite() || threshold < 0. {
        return Err(Error::Invalid("invalid scale dimensions or GLRT threshold"));
    }
    let g = Grid::new(
        [2, rows, cols],
        Options {
            half_window,
            strides,
            ..Default::default()
        },
    )?;
    let [sy, sx] = g.opt.strides;
    let [hy, hx] = g.opt.half_window;
    // log((a+b)^2/(4ab)) < t is equivalent for positive a,b. Moving
    // expm1(t) outside the search avoids three rounded logarithms per
    // comparison. Use f64 so squaring any finite f32 scale stays finite.
    let limit = 4. * threshold.exp_m1();
    let mut mask = vec![false; g.pixels() * g.h * g.w];
    mask.par_chunks_mut(g.h * g.w)
        .enumerate()
        .for_each(|(p, window)| {
            let y = p / g.out_cols * sy + sy / 2;
            let x = p % g.out_cols * sx + sx / 2;
            let a = f64::from(scale[y * g.cols + x]);
            if !a.is_finite() || a <= 0. {
                return;
            }
            let bound = limit * a;
            let top = y.checked_sub(hy).unwrap_or(g.rows).min(g.rows - g.h);
            let left = x.checked_sub(hx).unwrap_or(g.cols).min(g.cols - g.w);
            // Clip the output mask separately from the wrapped slice above.
            let row_start = hy.saturating_sub(y);
            let row_end = g.h.min(g.rows + hy - y);
            let col_start = hx.saturating_sub(x);
            let col_end = g.w.min(g.cols + hx - x);
            let target = &mut window[row_start * g.w..row_end * g.w];
            let start = (top + row_start) * g.cols;
            for (out, src) in target
                .chunks_exact_mut(g.w)
                .zip(scale[start..].chunks_exact(g.cols))
            {
                let values = &src[left + col_start..left + col_end];
                for (v, &b) in out[col_start..col_end].iter_mut().zip(values) {
                    let b = f64::from(b);
                    *v = (a - b).powi(2) < bound * b;
                }
            }
            window[hy * g.w + hx] = false;
        });
    Ok(mask)
}

/// Select neighbors by two-sample Kolmogorov-Smirnov distance. Input
/// amplitudes are sorted along the final axis (rows, cols, dates).
/// Return the same mask layout as [`glrt`] with incomplete windows excluded.
pub fn ks(
    sorted: &[f32],
    shape: [usize; 3],
    half_window: [usize; 2],
    strides: [usize; 2],
    cutoff: f64,
) -> Result<Vec<bool>, Error> {
    if shape.into_iter().try_fold(1usize, usize::checked_mul) != Some(sorted.len())
        || !cutoff.is_finite()
        || cutoff < 0.
    {
        return Err(Error::Invalid("invalid amplitude dimensions or KS cutoff"));
    }
    let [rows, cols, n] = shape;
    let g = Grid::new(
        [n, rows, cols],
        Options {
            half_window,
            strides,
            ..Default::default()
        },
    )?;
    let [sy, sx] = g.opt.strides;
    let [hy, hx] = g.opt.half_window;
    let mut mask = vec![false; g.pixels() * g.h * g.w];
    mask.par_chunks_mut(g.h * g.w)
        .enumerate()
        .for_each(|(p, window)| {
            let y = p / g.out_cols * sy + sy / 2;
            let x = p % g.out_cols * sx + sx / 2;
            if y < hy || x < hx || y + hy >= g.rows || x + hx >= g.cols {
                return;
            }
            let pixel = |q: usize| &sorted[q * g.n..(q + 1) * g.n];
            let center = pixel(y * g.cols + x);
            for (k, value) in window.iter_mut().enumerate() {
                let q = (y - hy + k / g.w) * g.cols + x - hx + k % g.w;
                *value = q != y * g.cols + x && similar(center, pixel(q), cutoff);
            }
        });
    Ok(mask)
}

fn similar(x: &[f32], y: &[f32], cutoff: f64) -> bool {
    let step = 1. / x.len() as f64;
    let (mut i, mut j) = (0, 0);
    let (mut a, mut b) = (0., 0.);
    while i < x.len() || j < y.len() {
        if j == y.len() || (i < x.len() && x[i] < y[j]) {
            i += 1;
            a += step;
        } else if i == x.len() || x[i] > y[j] {
            j += 1;
            b += step;
        } else {
            i += 1;
            j += 1;
            a += step;
            b += step;
        }
        if (a - b).abs() >= cutoff {
            return false;
        }
    }
    true
}

/// Return the first maximum in each nonempty, complete look cell.
/// Supply NaNs for excluded samples. Coordinates are on the original grid.
pub fn brightest(
    mag: &[f32],
    [rows, cols]: [usize; 2],
    [sy, sx]: [usize; 2],
) -> Result<(Vec<usize>, Vec<usize>), Error> {
    if sy == 0 || sx == 0 || rows.checked_mul(cols) != Some(mag.len()) {
        return Err(Error::Invalid(
            "expected positive strides and matching magnitude grid",
        ));
    }
    let mut row_ids = Vec::new();
    let mut col_ids = Vec::new();
    for y in 0..rows / sy {
        for x in 0..cols / sx {
            let mut best = f32::NEG_INFINITY;
            let mut winner = None;
            for r in y * sy..(y + 1) * sy {
                for c in x * sx..(x + 1) * sx {
                    let value = mag[r * cols + c];
                    if value > best {
                        best = value;
                        winner = Some((r, c));
                    }
                }
            }
            if let Some((i, j)) = winner {
                row_ids.push(i);
                col_ids.push(j);
            }
        }
    }
    Ok((row_ids, col_ids))
}

/// Reduce temporal cosine similarity over clipped spatial offsets on either
/// backend. The input has shape (dates, rows, cols) with a matching spatial
/// mask. A nonzero `nearest` uses pairwise differences up to that separation,
/// including a unit reference epoch at index zero. Otherwise use each input
/// directly. Choose the median or the maximum over valid neighbors.
pub fn similarity(
    phases: &[C],
    shape: [usize; 3],
    mask: &[bool],
    offsets: &[[i32; 2]],
    median: bool,
    nearest: usize,
    backend: Backend,
) -> Result<Vec<f32>, Error> {
    let [dates, rows, cols] = shape;
    if shape.contains(&0)
        || dates > u32::MAX as usize
        || rows.checked_mul(cols) != Some(mask.len())
        || mask.len().checked_mul(dates) != Some(phases.len())
    {
        return Err(Error::Invalid("invalid phase dimensions or mask"));
    }
    let pairs = if nearest == 0 {
        (1..=dates).map(|i| [0, i as u32]).collect()
    } else {
        (0..dates)
            .flat_map(|i| {
                (i + 1..=dates.min(i.saturating_add(nearest))).map(move |j| [i as u32, j as u32])
            })
            .collect()
    };
    Similarity {
        phases,
        mask,
        cols,
        pairs,
        offsets,
        median,
    }
    .run(backend)
}

pub(crate) struct Similarity<'a> {
    pub phases: &'a [C],
    pub mask: &'a [bool],
    pub cols: usize,
    pub pairs: Vec<[u32; 2]>,
    pub offsets: &'a [[i32; 2]],
    pub median: bool,
}

impl Similarity<'_> {
    /// Clip neighbors at edges (including repetitions) as in Dolphin.
    pub fn run(&self, backend: Backend) -> Result<Vec<f32>, Error> {
        if self.offsets.is_empty() {
            return Ok(vec![f32::NAN; self.mask.len()]);
        }
        match backend {
            Backend::Cpu => Ok(self.cpu()),
            #[cfg(feature = "gpu")]
            Backend::CubeCl { device } => crate::gpu::similarities(self, device),
            #[cfg(not(feature = "gpu"))]
            Backend::CubeCl { .. } => Err(Error::Device("compiled without the gpu feature".into())),
        }
    }

    fn cpu(&self) -> Vec<f32> {
        let dates = self.pairs.len();
        let cols = self.cols;
        let mask = self.mask;
        let rows = mask.len() / cols;
        let offsets = self.offsets;
        let median = self.median;
        let mut phases = vec![C::ZERO; dates * mask.len()];
        // Construct only the requested differences. A unit first epoch
        // represents the deleted reference column of the incidence matrix.
        phases.par_chunks_mut(dates).enumerate().for_each_init(
            || vec![C::ONE; 1 + self.phases.len() / mask.len()],
            |input, (p, dst)| {
                if !mask[p] {
                    return;
                }
                for (t, src) in self.phases.chunks_exact(mask.len()).enumerate() {
                    input[t + 1] = unit(src[p]);
                }
                for (z, &[a, b]) in dst.iter_mut().zip(&self.pairs) {
                    *z = input[b as usize] * input[a as usize].conj();
                }
            },
        );
        let pixel = |p: usize| &phases[p * dates..(p + 1) * dates];
        let mut out = vec![f32::NAN; mask.len()];
        out.par_iter_mut().enumerate().for_each_init(
            || Vec::with_capacity(offsets.len()),
            |values, (p, dst)| {
                if !mask[p] {
                    return;
                }
                values.clear();
                let x = pixel(p);
                for &[dr, dc] in offsets {
                    let r = (p / cols).saturating_add_signed(dr as isize).min(rows - 1);
                    let c = (p % cols).saturating_add_signed(dc as isize).min(cols - 1);
                    let q = r * cols + c;
                    if q == p || !mask[q] {
                        continue;
                    }
                    let dot: f64 = x
                        .iter()
                        .zip(pixel(q))
                        .map(|(a, b)| (a.re * b.re + a.im * b.im) as f64)
                        .sum();
                    if dot.is_finite() {
                        values.push(dot / dates as f64);
                    }
                }
                let n = values.len();
                if n > 0 {
                    *dst = if median {
                        let (lo, mid, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
                        if n.is_multiple_of(2) {
                            (lo.iter().copied().fold(f64::NEG_INFINITY, f64::max) + *mid) * 0.5
                        } else {
                            *mid
                        }
                    } else {
                        values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    } as f32;
                }
            },
        );
        out
    }
}
