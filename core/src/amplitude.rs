//! Full-stack amplitude statistics for persistent scatterer selection.

use crate::Error;
use rayon::prelude::*;

/// Compute the mean amplitude and normalized population standard deviation.
///
/// Input is a date-major stack of amplitudes, already rounded to float32.
/// Missing dates are ignored for the mean but invalidate the dispersion.
/// Represent missing or nonfinite outputs by zero as in Dolphin PS rasters.
pub fn amplitude_statistics(
    amplitudes: &[f32],
    shape: [usize; 3],
) -> Result<(Vec<f32>, Vec<f32>), Error> {
    if shape.contains(&0)
        || shape.into_iter().try_fold(1usize, usize::checked_mul) != Some(amplitudes.len())
    {
        return Err(Error::Invalid("expected a nonempty stack of amplitudes"));
    }
    let [dates, rows, cols] = shape;
    let pixels = rows * cols;
    let mut mean = vec![0_f32; pixels];
    let mut dispersion = vec![0_f32; pixels];

    // Accumulate in date order like NumPy's reduction on the slow axis.
    // Two passes keep the low-variance PS case stable. No full-stack
    // temporaries are needed for validity or deviations from the mean.
    const TILE: usize = 2048;
    mean.par_chunks_mut(TILE)
        .zip(dispersion.par_chunks_mut(TILE))
        .enumerate()
        .for_each_init(
            || vec![0_u32; TILE],
            |count, (k, (m, d))| {
                let start = k * TILE;
                let end = start + m.len();
                count.fill(0);
                for a in amplitudes.chunks_exact(pixels) {
                    for ((v, n), &x) in m.iter_mut().zip(&mut *count).zip(&a[start..end]) {
                        *v += if x.is_nan() { 0. } else { x };
                        *n += u32::from(!x.is_nan());
                    }
                }
                for (v, &n) in m.iter_mut().zip(&*count) {
                    *v /= n as f32;
                }
                for a in amplitudes.chunks_exact(pixels) {
                    for ((v, &avg), &x) in d.iter_mut().zip(&*m).zip(&a[start..end]) {
                        let diff = x - avg;
                        *v += diff * diff;
                    }
                }
                for (avg, v) in m.iter_mut().zip(d) {
                    // A NaN anywhere in the second pass invalidates this PS.
                    *v = (*v / dates as f32).sqrt() / *avg;
                    if !v.is_finite() {
                        *v = 0.;
                    }
                    if !avg.is_finite() {
                        *avg = 0.;
                    }
                }
            },
        );
    Ok((mean, dispersion))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_amplitudes_only_contribute_to_mean_when_present() {
        let values = [1., 5., 0., f32::NAN, 3., f32::NAN, 0., f32::NAN];
        let (mean, dispersion) = amplitude_statistics(&values, [2, 2, 2]).unwrap();
        assert_eq!(mean, [2., 5., 0., 0.]);
        assert_eq!(dispersion, [0.5, 0., 0., 0.]);
        assert!(amplitude_statistics(&values, [1, 2, 2]).is_err());
        assert!(amplitude_statistics(&[], [1, 0, 2]).is_err());
    }
}
