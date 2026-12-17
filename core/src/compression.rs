//! Project each SLC onto the linked estimate without expanding the looked
//! phase cube to the input grid. Compute dispersion for the same real dates.
use num_complex::Complex32 as C;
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

/// Compress the real dates and calculate the amplitude dispersion.
///
/// `slcs` and `linked` are date-major and C-contiguous. Re-reference before
/// dropping older compressed layers. A missing or exactly zero output angle
/// gets the same NaN sentinel as `dolphin.phase_link.compress`. The dispersion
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
                for date in first_real..n {
                    let row = slc_row(date);
                    for (x, &z) in row.iter().enumerate() {
                        if !z.is_nan() {
                            mean[x] += magnitude(z);
                            count[x] += 1;
                        }
                    }
                    if y / sy >= height {
                        continue;
                    }
                    for x in 0..width {
                        let p = (y / sy) * width + x;
                        let phase = |i: usize| linked[i * width * height + p];
                        let mut v = phase(date);
                        if let Some(r) = reference {
                            v *= phase(r).conj();
                        }
                        if v.is_nan() {
                            continue;
                        }
                        for t in x * sx..(x + 1) * sx {
                            if !row[t].is_nan() {
                                sum[t] += row[t] * v.conj();
                            }
                        }
                    }
                }
                for x in 0..cols {
                    let m = &mut mean[x];
                    *m /= count[x].max(1) as f32;
                    let z = sum[x];
                    sum[x] = if z.im == 0. && z.re >= 0. {
                        C::new(f32::NAN, f32::NAN)
                    } else {
                        unit(z) * *m
                    };
                }
                // A second pass avoids cancellation close to a persistent scatterer.
                for date in first_real..n {
                    for (x, &z) in slc_row(date).iter().enumerate() {
                        if !z.is_nan() {
                            let d = magnitude(z) - mean[x];
                            disp[x] += d * d;
                        }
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
