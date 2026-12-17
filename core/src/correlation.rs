//! Spatial correlation of an interferogram of linked phases.
use crate::Error;
use num_complex::{Complex32 as C, Complex64 as Z};
use rayon::prelude::*;
use std::ops::Range;

/// Form an interferogram from two aligned SLCs, matching GDAL's `cmul`.
///
/// Round only once, after accumulating each pair of products in f64.
/// The caller can parallelize over date pairs without nested Rayon work.
pub fn conjugate_product(reference: &[C], secondary: &[C]) -> Result<Vec<C>, Error> {
    if reference.len() != secondary.len() || reference.is_empty() {
        return Err(Error::Invalid("expected two equally sized nonempty SLCs"));
    }
    Ok(reference
        .iter()
        .zip(secondary)
        .map(|(x, y)| {
            let (a, b) = (f64::from(x.re), f64::from(x.im));
            let (c, d) = (f64::from(y.re), f64::from(y.im));
            C::new((a * c + b * d) as f32, (b * c - a * d) as f32)
        })
        .collect())
}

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

// The corner triangles in a burst mosaic can be much wider than the
// filter. Exclude them only where no output in this stripe is valid. Keep
// the horizontal halo so edge pixels use the original missing phasors.
fn active_columns(data: &[C], cols: usize, radius: usize) -> Range<usize> {
    let valid = |z: &C| *z != C::ZERO && !z.is_nan();
    let (mut left, mut right) = (cols, 0);
    for row in data.chunks_exact(cols) {
        if let Some(x) = row[..left].iter().position(valid) {
            left = x;
        }
        if let Some(x) = row[right..].iter().rposition(valid) {
            right += x + 1;
        }
        if left == 0 && right == cols {
            break;
        }
    }
    if right == 0 {
        return 0..0;
    }
    left.saturating_sub(radius)..(right + radius).min(cols)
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
            let rx = wx.len() - 1;
            let output_area = &ifg[first * cols..first * cols + dst.len()];
            let span = active_columns(output_area, cols, rx);
            let n = span.len();
            if n != cols {
                for (row, input) in dst
                    .chunks_exact_mut(cols)
                    .zip(output_area.chunks_exact(cols))
                {
                    for x in (0..span.start).chain(span.end..cols) {
                        if input[x].is_nan() {
                            row[x] = f32::NAN;
                        }
                    }
                }
                if n == 0 {
                    return;
                }
            }
            let mut phase = Vec::with_capacity((end - start) * n);
            for row in ifg[start * cols..end * cols].chunks_exact(cols) {
                phase.extend(row[span.clone()].iter().copied().map(phasor));
            }
            let mut padded = vec![C::ZERO; n + 2 * rx];
            let mut buf = vec![Z::ZERO; n];
            for (r, row) in dst.chunks_exact_mut(cols).enumerate() {
                let y = first + r;
                let sample = |k: usize| &phase[(k - start) * n..(k - start + 1) * n];
                filter(
                    sample(y),
                    &wy,
                    |k| (sample(y.saturating_sub(k)), sample((y + k).min(rows - 1))),
                    &mut buf,
                );
                for (value, z) in padded[rx..rx + n].iter_mut().zip(&buf) {
                    *value = C::new(z.re as f32, z.im as f32);
                }
                let (left, right) = (padded[rx], padded[rx + n - 1]);
                padded[..rx].fill(left);
                padded[rx + n..].fill(right);
                let offset = |x: usize| &padded[x..x + n];
                filter(
                    offset(rx),
                    &wx,
                    |k| (offset(rx - k), offset(rx + k)),
                    &mut buf,
                );
                let input = &ifg[y * cols + span.start..];
                for ((v, &z), &p) in row[span.clone()].iter_mut().zip(input).zip(&buf) {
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
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime check guards the AVX2 specialization.
        return unsafe { filter_avx2(center, weights, pair, out) };
    }
    filter_inner(center, weights, pair, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn filter_avx2<'a>(
    center: &[C],
    weights: &[f64],
    pair: impl Fn(usize) -> (&'a [C], &'a [C]),
    out: &mut [Z],
) {
    filter_inner(center, weights, pair, out)
}

#[inline(always)]
fn filter_inner<'a>(
    center: &[C],
    weights: &[f64],
    pair: impl Fn(usize) -> (&'a [C], &'a [C]),
    out: &mut [Z],
) {
    // Accumulate eight adjacent pixels in registers. Streaming the entire
    // output row once per tap repeatedly evicts the wider f64 intermediates.
    const WIDTH: usize = 8;
    let (tiles, tail) = out.as_chunks_mut::<WIDTH>();
    let (centers, rest) = center.as_chunks::<WIDTH>();
    let neighbors: Vec<_> = weights
        .iter()
        .enumerate()
        .skip(1)
        .map(|(k, &w)| {
            let (a, b) = pair(k);
            (a.as_chunks::<WIDTH>(), b.as_chunks::<WIDTH>(), w)
        })
        .collect();
    for (i, (tile, values)) in tiles.iter_mut().zip(centers).enumerate() {
        let mut sum = values.map(|z| Z::new(z.re as f64, z.im as f64) * weights[0]);
        for &((a, _), (b, _), w) in &neighbors {
            let (x, y) = (&a[i], &b[i]);
            for j in 0..WIDTH {
                sum[j].re += (x[j].re as f64 + y[j].re as f64) * w;
                sum[j].im += (x[j].im as f64 + y[j].im as f64) * w;
            }
        }
        *tile = sum;
    }
    for (v, z) in tail.iter_mut().zip(rest) {
        *v = Z::new(z.re as f64, z.im as f64) * weights[0];
    }
    for &((_, a), (_, b), w) in &neighbors {
        for ((v, x), y) in tail.iter_mut().zip(a).zip(b) {
            v.re += (x.re as f64 + y.re as f64) * w;
            v.im += (x.im as f64 + y.im as f64) * w;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conjugate_product_preserves_the_phase_convention() {
        let a = [C::new(2., 3.), C::ONE];
        let b = [C::new(4., -5.), C::I];
        assert_eq!(
            conjugate_product(&a, &b).unwrap(),
            [C::new(-7., 22.), -C::I]
        );
        assert!(conjugate_product(&a, &b[..1]).is_err());
        assert!(conjugate_product(&[], &[]).is_err());
    }

    #[test]
    fn filter_accumulates_full_tiles_and_remainders_in_the_same_order() {
        let row: Vec<_> = (1..=32)
            .map(|i| C::new((i as f32).sin(), (i as f32).cos()))
            .collect();
        let w = weights(3);
        let center = w.len() - 1;
        for n in 1..=24 {
            let sample = |i: usize| &row[i..i + n];
            let mut result = vec![Z::ZERO; n];
            filter(
                sample(center),
                &w,
                |k| (sample(center - k), sample(center + k)),
                &mut result,
            );
            for (i, &z) in result.iter().enumerate() {
                let p = i + center;
                let wide = |j: usize| Z::new(row[j].re as f64, row[j].im as f64);
                let mut expected = wide(p) * w[0];
                for (k, &weight) in w.iter().enumerate().skip(1) {
                    expected += (wide(p - k) + wide(p + k)) * weight;
                }
                assert_eq!(z, expected);
            }
        }
    }
}
