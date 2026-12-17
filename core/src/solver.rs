//! Small dense solves. Reuse one scratch area per worker across windows.
use num_complex::{Complex32 as C, Complex64 as Z};

use crate::Options;

// Match dolphin.phase_link._eigenvalues, including the initial iteration counter.
pub(crate) const SHIFT: f64 = 0.99;
pub(crate) const JITTER: f64 = 1e-6;

pub(crate) fn magnitude(z: C) -> f32 {
    z.norm_sqr().sqrt()
}

pub(crate) fn unit(z: C) -> C {
    let m = magnitude(z);
    if m == 0. { C::ONE } else { z / m }
}

// Store strips of eight columns contiguously. Each lane accumulates one
// output of A^H x in increasing row order, including the last short strip.
// For a Hermitian matrix this computes A x without reordering the sums.
const WIDTH: usize = 8;

#[derive(Clone, Copy, Default)]
struct Panel {
    re: [f32; WIDTH],
    im: [f32; WIDTH],
}

pub(crate) struct Solver {
    pub vector: Vec<C>,
    pub mag: Vec<f32>,
    pub triangle_sums: Vec<[f32; 2]>,
    matrix: Vec<Panel>,
    next: Vec<C>,
    gamma: Vec<f64>,
    inverse: Vec<f64>,
    lu: Vec<Z>,
    pivots: Vec<usize>,
    rhs: Vec<Z>,
    seen: Vec<bool>,
}

impl Solver {
    pub fn new(n: usize) -> Self {
        Self {
            vector: vec![C::ZERO; n],
            mag: vec![0.; n * n],
            triangle_sums: vec![[0.; 2]; n],
            matrix: vec![Panel::default(); n.div_ceil(WIDTH) * n],
            next: vec![C::ZERO; n],
            gamma: vec![0.; n * n],
            inverse: vec![0.; n * n],
            lu: vec![Z::ZERO; n * n],
            pivots: vec![0; n],
            rhs: vec![Z::ZERO; n],
            seen: vec![false; n],
        }
    }

    /// Return the Rayleigh quotient and branch, leaving the referenced vector
    /// in scratch. A failed magnitude factorization selects weighted EVD.
    pub fn solve(&mut self, c: &[C], opt: Options, crlb: &mut [f32]) -> (f32, bool) {
        let n = self.vector.len();
        for (mag, z) in self.mag.iter_mut().zip(c) {
            *mag = magnitude(*z);
        }
        let need_inverse = !opt.use_evd || opt.crlb_looks.is_some();
        let invertible = need_inverse && self.invert_gamma(opt);
        let emi = !opt.use_evd && invertible;
        for (strip, panels) in self.matrix.chunks_exact_mut(n).enumerate() {
            let col = strip * WIDTH;
            let len = WIDTH.min(n - col);
            for (row, panel) in panels.iter_mut().enumerate() {
                let start = row * n + col;
                for k in 0..len {
                    let i = start + k;
                    let weight = if emi {
                        self.inverse[i] as f32
                    } else {
                        self.mag[i]
                    };
                    panel.re[k] = c[i].re * weight;
                    panel.im[k] = c[i].im * weight;
                }
            }
        }
        if let Some(looks) = opt.crlb_looks {
            crlb.fill(f32::NAN);
            if invertible {
                self.fisher(opt.reference, looks as f64, crlb);
            }
        }
        if emi {
            self.factor_shifted();
        }
        self.vector.fill(C::new(1. / (n as f32).sqrt(), 0.));
        // EMI uses shifted inverse iteration and retains its own stopping rule.
        let (limit, tolerance) = if emi {
            (49, 1e-10)
        } else {
            (opt.evd_max_updates, opt.evd_tolerance_squared())
        };
        for _ in 0..limit {
            if emi {
                self.solve_shifted();
            } else {
                matvec(&self.matrix, &self.vector, &mut self.next);
            }
            let norm = self.next.iter().map(C::norm_sqr).sum::<f32>().sqrt();
            let mut delta = 0.;
            for (v, x) in self.vector.iter_mut().zip(&self.next) {
                let next = *x / norm;
                delta += (next - *v).norm_sqr();
                *v = next;
            }
            if delta <= tolerance || !delta.is_finite() {
                break;
            }
        }
        matvec(&self.matrix, &self.vector, &mut self.next);
        let value = self
            .vector
            .iter()
            .zip(&self.next)
            .map(|(v, x)| (v.conj() * x).re)
            .sum();
        let mut scale = unit(self.vector[opt.reference]).conj();
        if emi {
            scale *= (n as f32).sqrt();
        }
        self.vector.iter_mut().for_each(|v| *v *= scale);
        (value, emi)
    }

    fn invert_gamma(&mut self, opt: Options) -> bool {
        let n = self.vector.len();
        for (i, (g, &mag)) in self.gamma.iter_mut().zip(&self.mag).enumerate() {
            let diagonal = i % (n + 1) == 0;
            let m = (1. - opt.beta) * mag + if diagonal { opt.beta } else { 0. };
            *g = if m < opt.threshold { 0. } else { m as f64 };
            if diagonal {
                *g += JITTER;
            }
        }
        self.inverse.copy_from_slice(&self.gamma);
        invert_spd(&mut self.inverse, n)
    }

    // Form the reduced Fisher matrix in the LU work buffer's real counterpart.
    // Do not add a ridge. A disconnected phase gauge has no finite bound.
    fn fisher(&mut self, reference: usize, looks: f64, crlb: &mut [f32]) {
        let n = self.vector.len();
        let m = n - 1;
        self.seen.fill(false);
        self.seen[reference] = true;
        for _ in 0..n {
            let mut changed = false;
            for i in 0..n {
                if !self.seen[i] {
                    continue;
                }
                for j in 0..n {
                    if !self.seen[j] && self.gamma[i * n + j] * self.inverse[i * n + j] != 0. {
                        self.seen[j] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        if self.seen.contains(&false) {
            return;
        }
        // The leading (n-1)^2 entries can overwrite gamma in row order.
        let reduced = |i: usize| if i > reference { i - 1 } else { i };
        for i in 0..n {
            if i == reference {
                continue;
            }
            let mut sum = 0.;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let value = 2. * looks * self.gamma[i * n + j] * self.inverse[i * n + j];
                sum += value;
                if j != reference {
                    self.gamma[reduced(i) * m + reduced(j)] = value;
                }
            }
            self.gamma[reduced(i) * m + reduced(i)] = -sum;
        }
        if invert_spd(&mut self.gamma[..m * m], m) {
            for (i, std) in crlb.iter_mut().enumerate() {
                *std = if i == reference {
                    0.
                } else {
                    self.gamma[reduced(i) * (m + 1)].sqrt() as f32
                };
            }
        }
    }

    // The shift may be above an eigenvalue after thresholding. Partial pivoting
    // handles that case without assuming a positive definite shifted system.
    fn factor_shifted(&mut self) {
        let n = self.vector.len();
        for (i, row) in self.lu.chunks_exact_mut(n).enumerate() {
            for (dst, panel) in row
                .chunks_mut(WIDTH)
                .zip(self.matrix[i..].iter().step_by(n))
            {
                for (k, z) in dst.iter_mut().enumerate() {
                    *z = Z::new(panel.re[k] as f64, panel.im[k] as f64);
                }
            }
            row[i].re -= SHIFT;
        }
        let a = &mut self.lu;
        for k in 0..n {
            let mut p = k;
            for i in k + 1..n {
                if a[i * n + k].norm_sqr() > a[p * n + k].norm_sqr() {
                    p = i;
                }
            }
            self.pivots[k] = p;
            if p != k {
                for j in 0..n {
                    a.swap(k * n + j, p * n + j);
                }
            }
            let (prev, rows) = a.split_at_mut((k + 1) * n);
            let row = &prev[k * n..];
            let pivot = row[k];
            for r in rows.chunks_exact_mut(n) {
                let l = r[k] / pivot;
                r[k] = l;
                for (x, &u) in r[k + 1..].iter_mut().zip(&row[k + 1..]) {
                    *x -= l * u;
                }
            }
        }
    }

    fn solve_shifted(&mut self) {
        let n = self.vector.len();
        let b = &mut self.rhs;
        for (x, v) in b.iter_mut().zip(&self.vector) {
            *x = Z::new(v.re as f64, v.im as f64);
        }
        for (i, &p) in self.pivots.iter().enumerate() {
            b.swap(i, p);
        }
        for i in 0..n {
            let mut x = b[i];
            for (j, &v) in b[..i].iter().enumerate() {
                x -= self.lu[i * n + j] * v;
            }
            b[i] = x;
        }
        for i in (0..n).rev() {
            let mut x = b[i];
            for (j, &v) in b.iter().enumerate().skip(i + 1) {
                x -= self.lu[i * n + j] * v;
            }
            b[i] = x / self.lu[i * n + i];
            self.next[i] = C::new(b[i].re as f32, b[i].im as f32);
        }
    }
}

fn matvec(a: &[Panel], v: &[C], out: &mut [C]) {
    use wide::f32x8;
    for (dst, strip) in out.chunks_mut(WIDTH).zip(a.chunks_exact(v.len())) {
        let mut re = f32x8::ZERO;
        let mut im = f32x8::ZERO;
        for (p, x) in strip.iter().zip(v) {
            let (a, b) = (f32x8::from(p.re), f32x8::from(p.im));
            let (r, i) = (f32x8::splat(x.re), f32x8::splat(x.im));
            re += a * r + b * i;
            im += a * i - b * r;
        }
        let (real, imag) = (re.to_array(), im.to_array());
        for (k, z) in dst.iter_mut().enumerate() {
            *z = C::new(real[k], imag[k]);
        }
    }
}

// Store L below the diagonal, then L^-1 in place. The upper triangle is
// available for the off-diagonal entries of (L^-1)^T L^-1.
pub(crate) fn invert_spd(a: &mut [f64], n: usize) -> bool {
    // Cholesky, updating independent columns of each row together. Store
    // a copy of each new column across the corresponding upper row.
    for k in 0..n {
        let (head, rest) = a.split_at_mut((k + 1) * n);
        let row = &mut head[k * n..];
        let pivot = row[k];
        if pivot <= 0. || !pivot.is_finite() {
            return false;
        }
        let d = pivot.sqrt();
        row[k] = d;
        for (x, r) in row[k + 1..].iter_mut().zip(rest.chunks_exact_mut(n)) {
            r[k] /= d;
            *x = r[k];
        }
        for (i, r) in rest.chunks_exact_mut(n).enumerate() {
            let l = r[k];
            for (x, &v) in r[k + 1..=k + 1 + i].iter_mut().zip(&row[k + 1..]) {
                *x -= l * v;
            }
        }
        row[k + 1..].fill(0.);
    }
    // Replace L by its inverse, accumulating each output in k order.
    for i in 0..n {
        let (prev, rest) = a.split_at_mut(i * n);
        let row = &mut rest[..n];
        let d = 1. / row[i];
        for (k, r) in prev.chunks_exact(n).enumerate() {
            let l = std::mem::take(&mut row[k]);
            for (x, &v) in row[..=k].iter_mut().zip(r) {
                *x += l * v;
            }
        }
        for x in &mut row[..i] {
            *x *= -d;
        }
        row[i] = d;
    }
    // Accumulate (L^-1)^T L^-1 in the unused upper triangle.
    for k in 0..n {
        let (prev, rest) = a.split_at_mut(k * n);
        let row = &mut rest[..=k];
        for (i, r) in prev.chunks_exact_mut(n).enumerate() {
            let l = row[i];
            for (x, &v) in r[i..=k].iter_mut().zip(&row[i..]) {
                *x += l * v;
            }
        }
        row[k] *= row[k];
    }
    for i in 0..n {
        for j in 0..i {
            a[i * n + j] = a[j * n + i];
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_place_inverse_matches_cholesky_and_rejects_bad_pivots() {
        for n in [1, 2, 3, 8, 25, 45, 78] {
            let a = nalgebra::DMatrix::from_fn(n, n, |i, j| 0.9_f64.powi(i.abs_diff(j) as i32));
            let mut actual = a.clone();
            let expected = a.cholesky().unwrap().inverse();
            assert!(invert_spd(actual.as_mut_slice(), n));
            assert!((&actual - expected).amax() < 1e-12);
            assert_eq!(actual, actual.transpose());
        }
        for diagonal in [1., 0., f64::NAN, f64::INFINITY] {
            assert!(!invert_spd(&mut [1., 1., 1., diagonal], 2));
        }
    }

    #[test]
    fn shifted_solve_preserves_the_rhs_after_a_row_swap() {
        let mut solver = Solver::new(3);
        let matrix = [[1., 0.8, 0.1], [0.8, 1., 0.7], [0.1, 0.7, 1.]];
        for (r, row) in matrix.iter().enumerate() {
            solver.matrix[r].re[..3].copy_from_slice(row);
            solver.vector[r] = C::new(r as f32 + 1., -0.25);
        }
        solver.factor_shifted();
        assert_ne!(solver.pivots[0], 0);
        solver.solve_shifted();
        for (i, row) in matrix.iter().enumerate() {
            let result: Z = row
                .iter()
                .zip(&solver.rhs)
                .map(|(&w, x)| x * f64::from(w))
                .sum();
            let error = result - solver.rhs[i] * SHIFT - Z::new((i + 1) as f64, -0.25);
            assert!(error.norm() < 1e-12);
        }
    }

    #[test]
    fn packed_matvec_keeps_scalar_order_and_ignores_padding() {
        for n in [2, 7, 8, 9, 15, 16, 17, 25, 45, 78] {
            let c: Vec<C> = (0..n * n)
                .map(|i| {
                    let angle = (i / n) as f32 - (i % n) as f32;
                    C::new(angle.cos(), angle.sin()) / (1. + angle.abs())
                })
                .collect();
            let x: Vec<_> = (0..n)
                .map(|j| C::new((j as f32).cos(), 0.3 - j as f32))
                .collect();
            let mut solver = Solver::new(n);
            let mut result = vec![C::ZERO; n];
            for use_evd in [true, false, true] {
                let options = Options {
                    use_evd,
                    beta: 0.2,
                    ..Default::default()
                };
                let (_, emi) = solver.solve(&c, options, &mut []);
                assert_eq!(emi, !use_evd);
                // Poison the unused lanes to check that a partial panel never
                // contributes a sample to the dot product of another column.
                let rem = n % WIDTH;
                if rem != 0 {
                    let start = solver.matrix.len() - n;
                    for p in &mut solver.matrix[start..] {
                        p.re[rem..].fill(f32::NAN);
                        p.im[rem..].fill(f32::NAN);
                    }
                }
                matvec(&solver.matrix, &x, &mut result);
                for (j, &actual) in result.iter().enumerate() {
                    let mut expected = C::ZERO;
                    for (i, &v) in x.iter().enumerate() {
                        let k = i * n + j;
                        let weight = if emi {
                            solver.inverse[k] as f32
                        } else {
                            magnitude(c[k])
                        };
                        expected += (c[k] * weight).conj() * v;
                    }
                    assert_eq!(actual, expected, "n={n}, column {j}, EMI={emi}");
                }
            }
        }
    }
}
