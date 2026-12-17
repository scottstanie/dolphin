//! Small dense solves. Reuse one scratch area per worker across windows.
use num_complex::{Complex32 as C, Complex64 as Z};

use crate::Options;

// Match dolphin.phase_link._eigenvalues, including the initial iteration counter.
pub(crate) const SHIFT: f64 = 0.99;
pub(crate) const JITTER: f64 = 1e-6;
const TOL_SQUARED: f32 = 1e-10;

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
        for _ in 1..50 {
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
            if delta <= TOL_SQUARED || !delta.is_finite() {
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
            let pivot = a[k * n + k];
            for i in k + 1..n {
                let l = a[i * n + k] / pivot;
                a[i * n + k] = l;
                for j in k + 1..n {
                    let u = a[k * n + j];
                    a[i * n + j] -= l * u;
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
    for i in 0..n {
        for j in 0..=i {
            let mut x = a[i * n + j];
            for k in 0..j {
                x -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if x <= 0. || !x.is_finite() {
                    return false;
                }
                a[i * n + i] = x.sqrt();
            } else {
                a[i * n + j] = x / a[j * n + j];
            }
        }
    }
    for i in 0..n {
        let d = 1. / a[i * n + i];
        for j in 0..i {
            let mut x = 0.;
            for k in j..i {
                x += a[i * n + k] * a[k * n + j];
            }
            a[i * n + j] = -d * x;
        }
        a[i * n + i] = d;
    }
    for i in 0..n {
        for j in i..n {
            let mut x = 0.;
            for k in j..n {
                x += a[k * n + i] * a[k * n + j];
            }
            a[i * n + j] = x;
        }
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
