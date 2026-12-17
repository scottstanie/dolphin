//! Spatial correlation of an interferogram of linked phases.
use crate::Error;
use num_complex::{Complex32 as C, Complex64 as Z};
use rayon::prelude::*;

// Match SciPy's 4-sigma truncation and Dolphin's width / 3 convention.
// Keep the nonnegative half of the even filter.
fn weights(width: u16) -> Vec<f64> {
    let sigma = f64::from(width) / 3.;
    let radius = (4. * sigma).round() as usize;
    let mut w: Vec<_> = (0..=radius)
        .map(|k| (-0.5 * (k as f64 / sigma).powi(2)).exp())
        .collect();
    let scale = 1. + 2. * w[1..].iter().sum::<f64>();
    w.iter_mut().for_each(|x| *x /= scale);
    w
}

// Legacy correlation converts missing phases to zero radians before
// averaging, then restores the original zero/NaN mask at the center.
fn phasor(z: C) -> C {
    let power = z.norm_sqr();
    if power.is_normal() {
        z / power.sqrt()
    } else if z.is_nan() || (z == C::ZERO && z.re.is_sign_positive()) {
        C::ONE
    } else {
        C::from_polar(1., z.arg())
    }
}

/// Estimate phase-only correlation with a separable Gaussian, clamping
/// out-of-bounds samples to the nearest edge. The input is row-major.
pub fn phase_correlation(
    ifg: &[C],
    shape: [usize; 2],
    window: [u16; 2],
) -> Result<Vec<f32>, Error> {
    let [rows, cols] = shape;
    if shape.contains(&0) || window.contains(&0) || rows.checked_mul(cols) != Some(ifg.len()) {
        return Err(Error::Invalid(
            "expected a nonempty interferogram and positive correlation window",
        ));
    }
    let [wy, wx] = window.map(weights);
    // Bound working memory. Each stripe includes a halo for the vertical pass.
    let stripe = (262144 / cols).clamp(16, 256).min(rows);
    let mut result = vec![0.; ifg.len()];
    result
        .par_chunks_mut(cols * stripe)
        .enumerate()
        .for_each(|(idx, dst)| {
            let first = idx * stripe;
            let start = first.saturating_sub(wy.len() - 1);
            let end = (first + dst.len() / cols + wy.len() - 1).min(rows);
            let phase: Vec<_> = ifg[start * cols..end * cols]
                .iter()
                .copied()
                .map(phasor)
                .collect();
            let rx = wx.len() - 1;
            let mut padded = vec![C::ZERO; cols + 2 * rx];
            let mut buf = vec![Z::ZERO; cols];
            for (r, row) in dst.chunks_exact_mut(cols).enumerate() {
                let y = first + r;
                let sample = |k: usize| &phase[(k - start) * cols..(k - start + 1) * cols];
                filter(
                    sample(y),
                    &wy,
                    |k| (sample(y.saturating_sub(k)), sample((y + k).min(rows - 1))),
                    &mut buf,
                );
                for (value, z) in padded[rx..rx + cols].iter_mut().zip(&buf) {
                    *value = C::new(z.re as f32, z.im as f32);
                }
                let (left, right) = (padded[rx], padded[rx + cols - 1]);
                padded[..rx].fill(left);
                padded[rx + cols..].fill(right);
                let offset = |x: usize| &padded[x..x + cols];
                filter(
                    offset(rx),
                    &wx,
                    |k| (offset(rx - k), offset(rx + k)),
                    &mut buf,
                );
                for ((v, &z), &p) in row.iter_mut().zip(&ifg[y * cols..]).zip(&buf) {
                    *v = if z.is_nan() {
                        f32::NAN
                    } else if z == C::ZERO {
                        0.
                    } else {
                        C::new(p.re as f32, p.im as f32).norm_sqr().sqrt().min(1.)
                    };
                }
            }
        });
    Ok(result)
}

fn filter<'a>(
    center: &[C],
    weights: &[f64],
    pair: impl Fn(usize) -> (&'a [C], &'a [C]),
    out: &mut [Z],
) {
    for (v, z) in out.iter_mut().zip(center) {
        *v = Z::new(z.re as f64, z.im as f64) * weights[0];
    }
    // Accumulate along contiguous columns so LLVM can vectorize both axes.
    for (k, &w) in weights.iter().enumerate().skip(1) {
        let (a, b) = pair(k);
        for ((v, x), y) in out.iter_mut().zip(a).zip(b) {
            v.re += (x.re as f64 + y.re as f64) * w;
            v.im += (x.im as f64 + y.im as f64) * w;
        }
    }
}
