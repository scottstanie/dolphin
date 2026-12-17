//! Date-network inversion. The incidence matrix is common to all pixels.
//! Factor once and apply only the nonzeros of the two triangular solves.
use crate::Error;
use nalgebra::DMatrix;
use rayon::prelude::*;

const LANES: usize = 8;
type Batch = [f64; LANES];
const ZERO: Batch = [0.; LANES];

/// A connected interferogram network with the reference column removed.
pub struct Network {
    edges: Vec<(usize, usize)>,
    lower: Vec<Vec<(usize, f64)>>,
    inv_diag: Vec<f64>,
}

/// Inverted phases, absolute residuals incident on each non-reference date,
/// and the sum of absolute residuals across all edges.
pub struct Inversion {
    pub phase: Vec<f32>,
    pub residuals: Vec<f32>,
    pub total: Vec<f32>,
}

impl Network {
    /// Parse a row-major matrix of oriented edges. Each row has one +1 and
    /// one -1, except that an endpoint at the reference has no entry.
    pub fn new(incidence: &[f32], [m, n]: [usize; 2]) -> Result<Self, Error> {
        if n == 0 || m < n || m.checked_mul(n) != Some(incidence.len()) {
            return Err(Error::Invalid(
                "expected incidence shape (interferograms, non-reference dates)",
            ));
        }
        let mut normal = DMatrix::<f64>::zeros(n, n);
        let mut edges = Vec::with_capacity(m);
        for row in incidence.chunks_exact(n) {
            // Column n is the omitted date, whose fitted phase is zero.
            let (mut a, mut b) = (n, n);
            for (j, &v) in row.iter().enumerate() {
                match v {
                    -1. if a == n => a = j,
                    1. if b == n => b = j,
                    0. => {}
                    _ => return Err(Error::Invalid("invalid incidence row")),
                }
            }
            if a == b {
                return Err(Error::Invalid("empty incidence row"));
            }
            edges.push((a, b));
            for j in [a, b] {
                if j < n {
                    normal[(j, j)] += 1.;
                }
            }
            if a < n && b < n {
                normal[(a, b)] -= 1.;
                normal[(b, a)] -= 1.;
            }
        }
        let disconnected = || Error::Invalid("network is disconnected from the reference");
        let l = normal.cholesky().ok_or_else(disconnected)?.l();
        let mut lower = Vec::with_capacity(n);
        let mut inv_diag = Vec::with_capacity(n);
        for i in 0..n {
            if l[(i, i)] < 1e-7 {
                return Err(disconnected());
            }
            inv_diag.push(1. / l[(i, i)]);
            lower.push(
                (0..i)
                    .filter_map(|j| {
                        let x = l[(i, j)];
                        (x != 0.).then_some((j, x))
                    })
                    .collect(),
            );
        }
        Ok(Self {
            edges,
            lower,
            inv_diag,
        })
    }

    fn solve(&self, rhs: &mut [Batch]) {
        for (i, row) in self.lower.iter().enumerate() {
            let mut x = rhs[i];
            for &(j, c) in row {
                for (v, y) in x.iter_mut().zip(rhs[j]) {
                    *v -= c * y;
                }
            }
            rhs[i] = x.map(|v| v * self.inv_diag[i]);
        }
        for (i, row) in self.lower.iter().enumerate().rev() {
            let x = rhs[i].map(|v| v * self.inv_diag[i]);
            rhs[i] = x;
            for &(j, c) in row {
                for (v, y) in rhs[j].iter_mut().zip(x) {
                    *v -= c * y;
                }
            }
        }
        rhs[self.lower.len()] = ZERO;
    }

    /// Solve Dolphin's unweighted L1 problem for date-major flattened
    /// images. Use its fixed ADMM iteration count (normally 20), rho=0.4
    /// and relaxation=1. The caller applies masks and the spatial reference.
    pub fn invert_l1(&self, data: &[f32], iterations: usize) -> Result<Inversion, Error> {
        let m = self.edges.len();
        let n = self.lower.len();
        if iterations == 0 || data.is_empty() || !data.len().is_multiple_of(m) {
            return Err(Error::Invalid(
                "expected a nonempty stack and positive iteration count",
            ));
        }
        let pixels = data.len() / m;
        let planes = 2 * n + 1;
        let batches = pixels.div_ceil(LANES);
        let mut tiles = vec![[0f32; LANES]; batches * planes];
        tiles.par_chunks_mut(planes).enumerate().for_each_init(
            || {
                (
                    vec![ZERO; m],
                    vec![ZERO; m],
                    vec![ZERO; n + 1],
                    vec![ZERO; n + 1],
                )
            },
            |(obs, dual, phase, rhs), (tile, out)| {
                let p = tile * LANES;
                let size = (pixels - p).min(LANES);
                let mut valid = [true; LANES];
                dual.fill(ZERO);
                rhs.fill(ZERO);
                for (e, &(a, b)) in self.edges.iter().enumerate() {
                    let start = e * pixels + p;
                    for (k, &sample) in data[start..start + size].iter().enumerate() {
                        valid[k] &= sample.is_finite();
                        obs[e][k] = sample as f64;
                        rhs[a][k] -= sample as f64;
                        rhs[b][k] += sample as f64;
                    }
                }
                self.solve(rhs);
                for _ in 1..iterations {
                    std::mem::swap(rhs, phase);
                    rhs.fill(ZERO);
                    for (e, &(a, b)) in self.edges.iter().enumerate() {
                        for k in 0..LANES {
                            let prediction = phase[b][k] - phase[a][k];
                            let prev = dual[e][k];
                            // For alpha=1 the scaled dual is the residual
                            // clipped to +/-1/rho after adding the old dual.
                            let next = (prediction - obs[e][k] + prev).clamp(-2.5, 2.5);
                            dual[e][k] = next;
                            let value = prediction + prev - 2. * next;
                            rhs[a][k] -= value;
                            rhs[b][k] += value;
                        }
                    }
                    self.solve(rhs);
                }
                phase.fill(ZERO);
                let mut total = ZERO;
                for (e, &(a, b)) in self.edges.iter().enumerate() {
                    for (k, t) in total.iter_mut().enumerate() {
                        let residual = (rhs[b][k] - rhs[a][k] - obs[e][k]).abs();
                        phase[a][k] += residual;
                        phase[b][k] += residual;
                        *t += residual;
                    }
                }
                for i in 0..n {
                    out[i] = rhs[i].map(|v| v as f32);
                    out[n + i] = phase[i].map(|v| v as f32);
                }
                out[2 * n] = total.map(|v| v as f32);
                for (k, good) in valid.iter().enumerate() {
                    if !good {
                        for plane in out.iter_mut() {
                            plane[k] = f32::NAN;
                        }
                    }
                }
            },
        );
        // Transpose batches into the final date-major arrays directly.
        let unpack = |start: usize, count: usize| {
            let mut dst = vec![0.; count * pixels];
            dst.par_chunks_mut(pixels)
                .enumerate()
                .for_each(|(i, plane)| {
                    for (j, row) in plane.chunks_mut(LANES).enumerate() {
                        row.copy_from_slice(&tiles[j * planes + start + i][..row.len()]);
                    }
                });
            dst
        };
        Ok(Inversion {
            phase: unpack(0, n),
            residuals: unpack(n, n),
            total: unpack(2 * n, 1),
        })
    }
}

/// Fit a linear velocity per pixel, in input units per 365.25 days.
/// Optional weights multiply unsquared residuals, as in polyfit. Report
/// NaN if a pixel lacks two distinct times with positive weight.
pub fn velocity(days: &[f64], data: &[f32], weights: Option<&[f32]>) -> Result<Vec<f32>, Error> {
    let n = days.len();
    if n < 2
        || !days.iter().all(|x| x.is_finite())
        || data.is_empty()
        || !data.len().is_multiple_of(n)
        || weights.is_some_and(|w| w.len() != data.len())
    {
        return Err(Error::Invalid(
            "expected matching stacks and at least two finite dates",
        ));
    }
    let size = data.len() / n;
    let t: Vec<_> = days.iter().map(|d| d - days[0]).collect();
    let center = t.iter().sum::<f64>() / n as f64;
    let energy = t.iter().map(|x| (x - center).powi(2)).sum::<f64>();
    if energy == 0. {
        return Err(Error::Invalid("velocity requires distinct dates"));
    }
    let mut out = vec![0f32; size];
    out.par_chunks_mut(512).enumerate().for_each(|(j, block)| {
        let p = j * 512;
        if let Some(w) = weights {
            for (i, result) in block.iter_mut().enumerate() {
                let mut sum = 0.;
                let mut mean = 0.;
                let mut first = f64::INFINITY;
                let mut last = f64::NEG_INFINITY;
                for (k, &x) in t.iter().enumerate() {
                    let weight = (w[k * size + p + i] as f64).powi(2);
                    if weight > 0. {
                        first = first.min(x);
                        last = last.max(x);
                    }
                    mean += weight * x;
                    sum += weight;
                }
                if first >= last {
                    *result = f32::NAN;
                    continue;
                }
                mean /= sum;
                let mut cross = 0.;
                let mut power = 0.;
                for (k, &x) in t.iter().enumerate() {
                    let idx = k * size + p + i;
                    let d = x - mean;
                    let weight = (w[idx] as f64).powi(2);
                    cross += d * weight * data[idx] as f64;
                    power += d * d * weight;
                }
                *result = if power > 0. {
                    (cross * 365.25 / power) as f32
                } else {
                    f32::NAN
                };
            }
        } else {
            let mut slope = [0.; 512];
            for (k, &x) in t.iter().enumerate() {
                let start = k * size + p;
                for (s, &v) in slope.iter_mut().zip(&data[start..start + block.len()]) {
                    *s += (x - center) * v as f64;
                }
            }
            for (dst, d) in block.iter_mut().zip(slope) {
                *dst = (d * 365.25 / energy) as f32;
            }
        }
    });
    Ok(out)
}
