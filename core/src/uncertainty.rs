//! Clustered influence functions for the converged, unflattened estimator.
//!
//! Work in f64 even when the linked phases came from an f32 GPU. Keep the
//! same checks as Dolphin's phase_link_sandwich, including the spectral gap,
//! the clipping boundary and the agreement of the iterative phase estimate.
use crate::{
    Error, Grid, Options,
    solver::{JITTER, SHIFT, invert_spd},
};
use nalgebra::{DMatrix, SymmetricEigen};
use num_complex::{Complex32 as C, Complex64 as Z};
use rayon::prelude::*;

const TOL: f64 = 1e-7;
const PHASE_TOL: f64 = 1e-3;

/// Phase angles in radians (rows, cols, dates) and per-cell branch and PS/nodata flags.
pub struct Observations<'a> {
    pub phase: &'a [f32],
    pub estimator: &'a [u8],
    pub excluded: &'a [bool],
}

/// Low-rank covariance factors in radians. The last two axes are dates and
/// row-major spatial blocks. Unsupported factors are NaN.
pub struct SamplingFactors {
    pub factor: Vec<f32>,
    pub count: Vec<i32>,
}

/// Compute the finite-cluster corrected factor for a fixed set of neighbors.
/// A phase from a different estimator or eigenmode never receives a factor.
pub fn sandwich(
    slcs: &[C],
    shape: [usize; 3],
    weights: Option<&[f32]>,
    options: Options,
    observed: Observations<'_>,
    [ny, nx]: [usize; 2],
) -> Result<SamplingFactors, Error> {
    let g = Grid::for_input(slcs, shape, weights, options)?;
    if options.flatten {
        return Err(Error::Invalid("sandwich requires unflattened SLCs"));
    }
    if ny == 0 || nx == 0 || ny > g.h || nx > g.w || ny * nx < 2 {
        return Err(Error::Invalid(
            "need at least two spatial blocks within the window",
        ));
    }
    let groups = ny * nx;
    if observed.phase.len() != g.pixels() * g.n
        || observed.estimator.len() != g.pixels()
        || observed.excluded.len() != g.pixels()
    {
        return Err(Error::Invalid(
            "observations must match the strided output grid",
        ));
    }
    let length = observed
        .phase
        .len()
        .checked_mul(groups)
        .filter(|v| *v <= isize::MAX as usize / size_of::<f32>())
        .ok_or(Error::Invalid("factor dimensions overflow"))?;
    let mut factor = vec![f32::NAN; length];
    let mut count = vec![0; g.pixels()];
    // Match numpy.array_split, whose first remainder blocks are one wider.
    let split = |length: usize, pieces: usize| {
        (0..pieces).flat_map(move |i| {
            std::iter::repeat_n(i, length / pieces + usize::from(i < length % pieces))
        })
    };
    let labels: Vec<_> = split(g.h, ny)
        .flat_map(|y| split(g.w, nx).map(move |x| y * nx + x))
        .collect();
    let positions = cluster_positions(g, &labels, groups);
    factor
        .par_chunks_mut(g.n * groups)
        .zip(count.par_iter_mut())
        .enumerate()
        .for_each_init(
            || Scatter::new(g.n, groups),
            |scratch, (p, (dst, count))| {
                let phase = &observed.phase[p * g.n..(p + 1) * g.n];
                if observed.excluded[p] || phase.iter().any(|v| !v.is_finite()) {
                    return;
                }
                *count = scratch.accumulate(g, slcs, weights, &positions, p);
                if *count > 1 {
                    scratch.differentiate(g.opt, phase, observed.estimator[p], *count, dst);
                }
            },
        );
    Ok(SamplingFactors { factor, count })
}

// All windows share the same cluster map. Keep the row-major order of
// samples inside each cluster, even when downweighting or dropping samples.
fn cluster_positions(g: Grid, labels: &[usize], groups: usize) -> Vec<Vec<(usize, usize)>> {
    let mut positions = vec![Vec::new(); groups];
    for (k, &group) in labels.iter().enumerate() {
        positions[group].push((k, (k / g.w) * g.cols + k % g.w));
    }
    positions
}

struct Scatter {
    blocks: Vec<DMatrix<Z>>,
    sample: Vec<[Z; 4]>,
    total: DMatrix<Z>,
}

impl Scatter {
    fn new(n: usize, groups: usize) -> Self {
        Self {
            blocks: vec![DMatrix::zeros(n, n); groups],
            sample: vec![[Z::ZERO; 4]; n],
            total: DMatrix::zeros(n, n),
        }
    }

    fn accumulate(
        &mut self,
        g: Grid,
        slcs: &[C],
        weights: Option<&[f32]>,
        positions: &[Vec<(usize, usize)>],
        p: usize,
    ) -> i32 {
        let origin = g.origin(p);
        for (block, entries) in self.blocks.iter_mut().zip(positions) {
            block.fill(Z::ZERO);
            let mut used = 0;
            let mut scales = [0.; 4];
            'sample: for &(k, offset) in entries {
                let a = weights.map_or(1., |w| w[p * g.h * g.w + k] as f64);
                if a == 0. {
                    continue;
                }
                let index = origin + offset;
                for (d, row) in self.sample.iter_mut().enumerate() {
                    let z = slcs[d * g.rows * g.cols + index];
                    if !z.is_finite() {
                        continue 'sample;
                    }
                    row[used] = Z::new(z.re as f64, z.im as f64);
                }
                scales[used] = a;
                used += 1;
                if used == 4 {
                    // Load and store each lower-triangular entry once per
                    // four samples. Separate additions preserve the sum order.
                    for (j, col) in block.as_mut_slice().chunks_exact_mut(g.n).enumerate() {
                        let s0 = self.sample[j][0].conj() * scales[0];
                        let s1 = self.sample[j][1].conj() * scales[1];
                        let s2 = self.sample[j][2].conj() * scales[2];
                        let s3 = self.sample[j][3].conj() * scales[3];
                        for (z, x) in col[j..].iter_mut().zip(&self.sample[j..]) {
                            *z += x[0] * s0;
                            *z += x[1] * s1;
                            *z += x[2] * s2;
                            *z += x[3] * s3;
                        }
                    }
                    used = 0;
                }
            }
            // A rejected sample may have filled only the first few dates
            // of the next slot. Read only complete samples in the tail.
            for (k, &weight) in scales[..used].iter().enumerate() {
                for (j, col) in block.as_mut_slice().chunks_exact_mut(g.n).enumerate() {
                    let s = self.sample[j][k].conj() * weight;
                    for (z, x) in col[j..].iter_mut().zip(&self.sample[j..]) {
                        *z += x[k] * s;
                    }
                }
            }
        }
        let mut count = 0;
        self.total.fill(Z::ZERO);
        for block in &mut self.blocks {
            if (0..g.n).any(|i| block[(i, i)].re > 0.) {
                count += 1;
            }
            for i in 0..g.n {
                block[(i, i)].im = 0.;
                for j in 0..i {
                    block[(j, i)] = block[(i, j)].conj();
                }
            }
            self.total += &*block;
        }
        count
    }

    fn differentiate(
        &self,
        opt: Options,
        phase: &[f32],
        estimator: u8,
        count: i32,
        dst: &mut [f32],
    ) {
        let n = phase.len();
        let power = self.total.diagonal().map(|z| z.re);
        if power.iter().any(|&x| x <= 1e-6) {
            return;
        }
        let structural = |i: usize, j: usize| i.abs_diff(j) >= opt.lag.unwrap_or(n);
        let scale = DMatrix::from_fn(n, n, |i, j| {
            if structural(i, j) {
                0.
            } else {
                1. / (power[i] * power[j]).sqrt()
            }
        });
        let c = DMatrix::from_fn(n, n, |i, j| self.total[(i, j)] * scale[(i, j)]);
        let magnitude = c.map(|z| z.norm());
        let Some(weights) = weights(&magnitude, opt, estimator) else {
            return;
        };
        let emi = estimator == 1;
        let active = |i: usize, j: usize| {
            i == j || (1. - opt.beta as f64) * magnitude[(i, j)] >= opt.threshold as f64
        };
        if emi
            && (0..n).any(|i| {
                (0..i).any(|j| !structural(i, j) && active(i, j) && magnitude[(i, j)] <= TOL)
            })
        {
            return;
        }
        let m = DMatrix::from_fn(n, n, |i, j| c[(i, j)] * weights[(i, j)]);
        let Some(eigen) = SymmetricEigen::try_new(m, f64::EPSILON, 100 * n) else {
            return;
        };
        let values = eigen.eigenvalues;
        let vectors = eigen.eigenvectors;
        let scores = values.map(|x| if emi { -(x - SHIFT).abs() } else { x.abs() });
        let (selected, best) = scores.argmax();
        let runner_up = (0..n)
            .filter(|&k| k != selected)
            .map(|k| scores[k])
            .fold(f64::NEG_INFINITY, f64::max);
        if best - runner_up <= TOL * best.abs().max(1.) {
            return;
        }
        let v = vectors.column(selected);
        for (x, &angle) in v.iter().zip(phase) {
            let delta = (x * v[opt.reference].conj()).arg() - angle as f64;
            if x.norm() <= TOL / (n as f64).sqrt()
                || delta.sin().atan2(delta.cos()).abs() > PHASE_TOL
            {
                return;
            }
        }
        // Form the reduced resolvent action on every spatial direction.
        let mut rhs = DMatrix::zeros(n, self.blocks.len());
        // Only EMI propagates a full matrix differential through an inverse.
        let side = if emi { n } else { 0 };
        let mut dc = DMatrix::zeros(side, side);
        let mut dr = DMatrix::zeros(side, side);
        for (k, block) in self.blocks.iter().enumerate() {
            let dp = block.diagonal().map(|z| z.re).component_div(&power);
            if !emi {
                // Apply the Hermitian differential of C * |C| directly to v.
                // The lower triangle also gives the upper triangle by conjugation.
                // Visiting columns in order preserves the sum order for each row.
                let mut out = rhs.column_mut(k);
                for j in 0..n {
                    let mut sum = out[j];
                    for i in j..n {
                        let z = c[(i, j)];
                        let d = block[(i, j)] * scale[(i, j)] - z * (0.5 * (dp[i] + dp[j]));
                        let mag = magnitude[(i, j)];
                        let dw = if mag > 0. {
                            (z.conj() * d).re / mag
                        } else {
                            0.
                        };
                        let dm = d * mag + z * dw;
                        if i == j {
                            sum += dm * v[j];
                        } else {
                            out[i] += dm * v[j];
                            sum += dm.conj() * v[i];
                        }
                    }
                    out[j] = sum;
                }
                continue;
            }
            for j in 0..n {
                for i in 0..n {
                    let z = c[(i, j)];
                    let d = block[(i, j)] * scale[(i, j)] - z * (0.5 * (dp[i] + dp[j]));
                    let mag = magnitude[(i, j)];
                    dc[(i, j)] = d;
                    dr[(i, j)] = if mag > 0. && active(i, j) {
                        (z.conj() * d).re / mag
                    } else {
                        0.
                    };
                }
            }
            // d(G^-1) = -G^-1 dG G^-1 on the fixed clipping branch.
            dr = (&weights * &dr * &weights) * (opt.beta as f64 - 1.);
            for j in 0..n {
                for i in 0..n {
                    let dm = dc[(i, j)] * weights[(i, j)] + c[(i, j)] * dr[(i, j)];
                    rhs[(i, k)] += dm * v[j];
                }
            }
        }
        let mut projected = vectors.ad_mul(&rhs);
        for i in 0..n {
            let a = if i == selected {
                0.
            } else {
                1. / (values[selected] - values[i])
            };
            projected.row_mut(i).scale_mut(a);
        }
        let dv = &vectors * projected;
        let correction = (count as f64 / (count - 1) as f64).sqrt();
        for (k, col) in dv.column_iter().enumerate() {
            let reference = col[opt.reference] / v[opt.reference];
            for i in 0..n {
                dst[i * self.blocks.len() + k] =
                    ((col[i] / v[i] - reference).im * correction) as f32;
            }
        }
    }
}

// Two shifted Cholesky tests distinguish a positive, negative or unresolved
// smallest eigenvalue without computing all eigenvalues of the real matrix.
fn weights(mag: &DMatrix<f64>, opt: Options, estimator: u8) -> Option<DMatrix<f64>> {
    if opt.use_evd {
        return (estimator == 0).then(|| mag.clone());
    }
    let n = mag.nrows();
    let mut gamma = mag * (1. - opt.beta as f64);
    let cutoff = opt.threshold as f64;
    for j in 0..n {
        for i in 0..n {
            let x = &mut gamma[(i, j)];
            if i == j {
                *x += opt.beta as f64;
            } else if cutoff > 0. && (*x - cutoff).abs() <= TOL {
                return None;
            }
            if *x < cutoff {
                *x = 0.;
            }
            if i == j {
                *x += JITTER;
            }
        }
    }
    let mut probe = gamma.clone();
    if estimator == 1 {
        for i in 0..n {
            probe[(i, i)] -= TOL;
        }
        if probe.cholesky().is_none() || !invert_spd(gamma.as_mut_slice(), n) {
            return None;
        }
        Some(gamma)
    } else {
        for i in 0..n {
            probe[(i, i)] += TOL;
        }
        probe.cholesky().is_none().then(|| mag.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_sample_updates_preserve_weighted_sums_and_all_tail_lengths() {
        let opt = Options {
            half_window: [1, 5],
            strides: [2, 6],
            ..Options::default()
        };
        let shape = [5, 5, 15];
        let g = Grid::new(shape, opt).unwrap();
        let labels: Vec<_> = (0..33).map(|k| (k / 8).min(3)).collect();
        let positions = cluster_positions(g, &labels, 4);
        let mut slcs: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|i| C::new((i % 17) as f32 / 13. - 0.7, (i % 19) as f32 / 11. - 0.8))
            .collect();
        // The second window ends with an incomplete last sample.
        slcs.last_mut().unwrap().re = f32::NAN;
        let mut weights: Vec<_> = (0..g.pixels() * 33)
            .map(|i| (i % 7 + 1) as f32 / 3.)
            .collect();
        for k in [9, 11, 14, 18, 21, 27, 30] {
            weights[k] = 0.;
        }

        let mut scatter = Scatter::new(g.n, 4);
        for p in [0, 3, 0] {
            assert_eq!(
                scatter.accumulate(g, &slcs, Some(&weights), &positions, p),
                4
            );
            let mut expected = vec![DMatrix::from_element(g.n, g.n, Z::ZERO); 4];
            let mut used = [0; 4];
            for (k, &cluster) in labels.iter().enumerate() {
                let a = weights[33 * p + k] as f64;
                let offset = g.origin(p) + (k / 11) * 15 + k % 11;
                let sample: Vec<_> = (0..g.n)
                    .map(|i| {
                        let x = slcs[i * 75 + offset];
                        Z::new(x.re.into(), x.im.into())
                    })
                    .collect();
                if a == 0. || sample.iter().any(|z| !z.is_finite()) {
                    continue;
                }
                used[cluster] += 1;
                for j in 0..g.n {
                    for i in j..g.n {
                        expected[cluster][(i, j)] += sample[i] * (sample[j].conj() * a);
                    }
                }
            }
            if p == 0 {
                assert_eq!(used, [8, 5, 6, 7]);
            }
            for (got, want) in scatter.blocks.iter().zip(&expected) {
                for j in 0..g.n {
                    assert_eq!(got[(j, j)], Z::new(want[(j, j)].re, 0.));
                    for i in j + 1..g.n {
                        assert_eq!(got[(i, j)], want[(i, j)]);
                        assert_eq!(got[(j, i)], want[(i, j)].conj());
                    }
                }
            }
        }
    }

    #[test]
    fn weighted_scatter_skips_incomplete_samples_and_resets_each_cell() {
        let opt = Options {
            half_window: [0, 2],
            strides: [1, 5],
            ..Options::default()
        };
        let grid = Grid::new([3, 1, 5], opt).unwrap();
        let mut slcs: [C; 15] = std::array::from_fn(|i| C::new(i as f32, 4. - i as f32));
        slcs[8] = C::new(f32::NAN, 0.);
        let labels = cluster_positions(grid, &[0, 0, 1, 1, 2], 3);
        let w = [1., 0., 0.5, 2., 1.];
        let mut scatter = Scatter::new(3, 3);
        assert_eq!(scatter.accumulate(grid, &slcs, Some(&w), &labels, 0), 3);
        // One occupied sample in each cluster after removing columns 1 and 3.
        for (block, k) in scatter.blocks.iter().zip([0, 2, 4]) {
            for j in 0..3 {
                for i in 0..3 {
                    let a = slcs[5 * i + k];
                    let b = slcs[5 * j + k];
                    let expected = a * b.conj() * w[k];
                    assert_eq!(
                        block[(i, j)],
                        Z::new(expected.re.into(), expected.im.into())
                    );
                }
            }
        }
        assert_eq!(
            scatter.accumulate(grid, &slcs, Some(&[0.; 5]), &labels, 0),
            0
        );
        assert!(scatter.total.iter().all(|&z| z == Z::ZERO));
    }
}
