//! Project each SLC onto the linked estimate without expanding the looked
//! phase cube to the input grid. Compute dispersion for the same real dates.
use num_complex::{Complex32 as C, Complex64};
use rayon::prelude::*;

use crate::{
    Error,
    solver::{magnitude, unit},
};

/// Output bands of a compressed SLC on the original raster grid.
pub struct Compression {
    pub slc: Vec<C>,
    pub amplitude_dispersion: Vec<f32>,
}

/// Distinguish a zero angle from a small residual lost to f32 cancellation.
#[cold]
fn reproject(samples: impl Iterator<Item = (C, C)>, reference: Option<C>) -> C {
    let wide = |z: C| Complex64::new(z.re.into(), z.im.into());
    let mut dot = Complex64::ZERO;
    for (sample, phase) in samples {
        if !sample.is_nan() && !phase.is_nan() {
            dot += wide(sample) * wide(phase).conj();
        }
    }
    if let Some(r) = reference {
        dot *= wide(r);
    }
    C::new(dot.re as f32, dot.im as f32)
}

/// Compress the real dates and calculate the amplitude dispersion.
///
/// `slcs` and `linked` are date-major and C-contiguous. Re-reference before
/// dropping older compressed layers. A missing or exactly zero output angle
/// gets the same NaN sentinel as `dolphin.phase_link.compress`. Recheck
/// positive real projections in f64 before declaring the angle zero. The dispersion
/// requires at least 90% of dates (rounded down), as in `calc_ps_block`.
pub fn compress(
    slcs: &[C],
    shape: [usize; 3],
    linked: &[C],
    [height, width]: [usize; 2],
    first_real: usize,
    reference: Option<usize>,
) -> Result<Compression, Error> {
    let [n, rows, cols] = shape;
    if height == 0
        || width == 0
        || height > rows
        || width > cols
        || first_real >= n
        || reference.is_some_and(|r| r >= n)
        || shape.into_iter().try_fold(1usize, usize::checked_mul) != Some(slcs.len())
        || linked.len() != n * height * width
    {
        return Err(Error::Invalid(
            "invalid SLC or phase shape, date range or reference",
        ));
    }
    let mut slc = vec![C::ZERO; rows * cols];
    let mut dispersion = vec![0.; rows * cols];
    let (sy, sx) = (rows / height, cols / width);
    let min_count = (n - first_real) * 9 / 10;
    slc.par_chunks_mut(cols)
        .zip(dispersion.par_chunks_mut(cols))
        .enumerate()
        .for_each_init(
            || (vec![0.0f32; cols], vec![0usize; cols]),
            |(mean, count), (y, (sum, disp))| {
                mean.fill(0.);
                count.fill(0);
                let slc_row = |date: usize| {
                    let start = (date * rows + y) * cols;
                    &slcs[start..start + cols]
                };
                let phase_row = |layer: usize| {
                    let start = (layer * height + y / sy) * width;
                    &linked[start..start + width]
                };
                for date in first_real..n {
                    let row = slc_row(date);
                    // Slice iterators let LLVM vectorize the valid counts and means together.
                    for ((avg, valid), &z) in mean.iter_mut().zip(count.iter_mut()).zip(row) {
                        let amplitude = magnitude(z);
                        *avg += if amplitude.is_nan() { 0. } else { amplitude };
                        *valid += usize::from(!amplitude.is_nan());
                    }
                    if y / sy >= height {
                        continue;
                    }
                    // The last looked row and column may leave a partial stride.
                    for (x, ((dst, samples), &phase)) in sum
                        .chunks_exact_mut(sx)
                        .zip(row.chunks_exact(sx))
                        .zip(phase_row(date))
                        .enumerate()
                    {
                        let mut value = phase;
                        if let Some(r) = reference {
                            value *= phase_row(r)[x].conj();
                        }
                        if value.is_nan() {
                            continue;
                        }
                        let weight = value.conj();
                        for (total, &sample) in dst.iter_mut().zip(samples) {
                            *total = if sample.is_nan() {
                                *total
                            } else {
                                *total + sample * weight
                            };
                        }
                    }
                }
                for x in 0..cols {
                    let m = &mut mean[x];
                    *m /= count[x].max(1) as f32;
                    let mut z = sum[x];
                    if z.re > 0. && z.im == 0. {
                        // Only covered pixels can have a nonzero projection.
                        let samples =
                            (first_real..n).map(|i| (slc_row(i)[x], phase_row(i)[x / sx]));
                        z = reproject(samples, reference.map(|r| phase_row(r)[x / sx]));
                    }
                    sum[x] = if z.im == 0. && z.re >= 0. {
                        C::new(f32::NAN, f32::NAN)
                    } else {
                        unit(z) * *m
                    };
                }
                // A second pass avoids cancellation close to a persistent scatterer.
                for date in first_real..n {
                    for ((var, &avg), &z) in disp.iter_mut().zip(mean.iter()).zip(slc_row(date)) {
                        let amplitude = magnitude(z);
                        let d = amplitude - avg;
                        *var += if amplitude.is_nan() { 0. } else { d * d };
                    }
                }
                for x in 0..cols {
                    disp[x] = if count[x] >= min_count && mean[x] > 0. {
                        (disp[x] / count[x] as f32).sqrt() / mean[x]
                    } else {
                        0.
                    };
                }
            },
        );
    Ok(Compression {
        slc,
        amplitude_dispersion: dispersion,
    })
}
