//! In-memory phase linking for a block of coregistered SLCs.
//!
//! The caller owns the raster grid, halos, PS mask and the temporal plan.
//! This crate never opens datasets or initializes a Python interpreter.
mod amplitude;
pub use amplitude::amplitude_statistics;
mod chunks;
mod compression;
pub use chunks::{decode_h5_chunks, decode_h5_strip};
mod correlation;
pub use correlation::{conjugate_product, phase_correlation};
mod cpu;
mod inversion;
pub use inversion::{Inversion, Network, velocity};

pub use compression::{Compression, compress};
#[cfg(feature = "gpu")]
mod gpu;
/// Name of the compiled CubeCL backend. Device selection happens at launch.
#[cfg(feature = "gpu")]
pub use gpu::NAME as GPU_BACKEND;
#[cfg(feature = "python")]
mod python;
mod solver;
mod uncertainty;
pub use uncertainty::{Observations, SamplingFactors, sandwich};
pub mod spatial;

use num_complex::Complex32;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(&'static str),
    #[error("CubeCL: {0}")]
    Device(String),
}

/// Select an explicit execution path. Device errors never change the choice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Backend {
    Cpu,
    CubeCl { device: usize },
}

/// Options for a single ministack. Axis pairs are in row, column order.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub half_window: [usize; 2],
    pub strides: [usize; 2],
    pub reference: usize,
    pub use_evd: bool,
    pub beta: f32,
    pub threshold: f32,
    /// Exclude separations >= lag, or keep all separations when None.
    pub lag: Option<usize>,
    pub nearest: usize,
    /// Request a Fisher bound with this effective number of looks.
    pub crlb_looks: Option<f32>,
    pub flatten: bool,
    /// Maximum number of power updates, including the preliminary EVD pass.
    /// Dolphin initializes the counter at one and stops before 50.
    pub evd_max_updates: u32,
    /// Stop power iteration at this Euclidean change of the unit vector.
    pub evd_tolerance: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            half_window: [7, 14],
            strides: [1, 1],
            reference: 0,
            use_evd: false,
            beta: 0.,
            threshold: 0.,
            lag: None,
            nearest: 0,
            crlb_looks: None,
            flatten: false,
            evd_max_updates: 49,
            evd_tolerance: 1e-5,
        }
    }
}

impl Options {
    fn evd_tolerance_squared(self) -> f32 {
        (self.evd_tolerance * self.evd_tolerance) as f32
    }
}

#[derive(Clone, Copy)]
struct Grid {
    n: usize,
    rows: usize,
    cols: usize,
    h: usize,
    w: usize,
    out_rows: usize,
    out_cols: usize,
    opt: Options,
}

/// Scan contiguous batches so the inner predicate can be vectorized.
/// A match still short-circuits the rest of a large raster.
fn any_sample<T: Sync>(data: &[T], predicate: impl Fn(&T) -> bool + Sync) -> bool {
    use rayon::prelude::*;
    data.par_chunks(64 * 1024).any(|batch| {
        let mut found = false;
        for value in batch {
            found |= predicate(value);
        }
        found
    })
}

/// Return true for a block of all zero samples or all missing samples.
/// Mixing zeros and NaNs keeps the block eligible for phase linking.
pub fn is_blank(slcs: &[Complex32]) -> bool {
    match slcs.first() {
        None => true,
        Some(z) if *z == Complex32::ZERO => !any_sample(slcs, |v| *v != Complex32::ZERO),
        Some(z) if z.is_nan() => !any_sample(slcs, |v| !v.is_nan()),
        _ => false,
    }
}

impl Grid {
    fn for_input(
        slcs: &[Complex32],
        shape: [usize; 3],
        weights: Option<&[f32]>,
        options: Options,
    ) -> Result<Self, Error> {
        let grid = Grid::new(shape, options)?;
        if shape.into_iter().try_fold(1usize, usize::checked_mul) != Some(slcs.len()) {
            return Err(Error::Invalid("SLC data have the wrong size"));
        }
        if let Some(w) = weights
            && (grid.pixels().checked_mul(grid.h * grid.w) != Some(w.len())
                || any_sample(w, |x| !x.is_finite() || *x < 0.))
        {
            return Err(Error::Invalid(
                "expected finite nonnegative weights on the output grid",
            ));
        }
        Ok(grid)
    }
    fn new([n, rows, cols]: [usize; 3], mut opt: Options) -> Result<Self, Error> {
        let [hy, hx] = opt.half_window;
        let [sy, sx] = opt.strides;
        if n < 2 || opt.reference >= n {
            return Err(Error::Invalid(
                "need at least two dates and a valid reference",
            ));
        }
        if sy == 0
            || sx == 0
            || sy > rows
            || sx > cols
            || hy >= rows.div_ceil(2)
            || hx >= cols.div_ceil(2)
        {
            return Err(Error::Invalid(
                "window and positive strides must fit the input",
            ));
        }
        if !(0.0..=1.0).contains(&opt.beta)
            || !(0.0..=1.0).contains(&opt.threshold)
            || opt.lag == Some(0)
        {
            return Err(Error::Invalid(
                "beta and threshold must be in [0, 1] and lag positive",
            ));
        }
        if opt.crlb_looks.is_some_and(|l| !l.is_finite() || l <= 0.) {
            return Err(Error::Invalid("crlb_num_looks must be finite and positive"));
        }
        if !(1..i32::MAX as u32).contains(&opt.evd_max_updates) {
            return Err(Error::Invalid("evd_max_updates must be in [1, 2147483646]"));
        }
        if !(0.0..1.0).contains(&opt.evd_tolerance) {
            return Err(Error::Invalid("evd_tolerance must be in [0, 1)"));
        }
        opt.nearest = opt.nearest.min(n - 1);
        Ok(Self {
            n,
            rows,
            cols,
            h: 2 * hy + 1,
            w: 2 * hx + 1,
            out_rows: rows / sy,
            out_cols: cols / sx,
            opt,
        })
    }

    fn pixels(self) -> usize {
        self.out_rows * self.out_cols
    }

    fn origin(self, pixel: usize) -> usize {
        let [sy, sx] = self.opt.strides;
        let y = sy / 2 + (pixel / self.out_cols) * sy;
        let x = sx / 2 + (pixel % self.out_cols) * sx;
        let row = y.saturating_sub(self.h / 2).min(self.rows - self.h);
        let col = x.saturating_sub(self.w / 2).min(self.cols - self.w);
        row * self.cols + col
    }

    // Each pixel contains n interleaved complex components, n Fisher standard
    // deviations, four scalars, n-2 closure angles and the requested diagonals.
    fn width(self) -> usize {
        let k = self.opt.nearest;
        4 * self.n + 2 + k * self.n - k * (k + 1) / 2
    }
}

/// Output on the strided grid. Iterate using [`Output::pixels`].
pub struct Output {
    pub shape: [usize; 2],
    grid: Grid,
    data: Vec<f32>,
}

pub struct Pixel<'a> {
    pub phase: &'a [[f32; 2]],
    pub crlb: &'a [f32],
    pub temporal_coherence: f32,
    pub eigenvalue: f32,
    pub used_emi: bool,
    pub closure_coherence: f32,
    pub closure_phases: &'a [f32],
    pub nearest: &'a [f32],
}

impl Output {
    /// Compute clustered sampling factors for this solution.
    ///
    /// Pass the same SLCs and weights used by [`link`]. Set `excluded` for
    /// masked or substituted pixels on the output grid. Use [`sandwich`]
    /// directly for phase observations supplied outside the Rust solver.
    pub fn sampling_factors(
        &self,
        slcs: &[Complex32],
        weights: Option<&[f32]>,
        excluded: &[bool],
        blocks: [usize; 2],
    ) -> Result<SamplingFactors, Error> {
        let g = self.grid;
        let mut angle = Vec::with_capacity(g.pixels() * g.n);
        let mut branch = Vec::with_capacity(g.pixels());
        for pixel in self.pixels() {
            angle.extend(pixel.phase.iter().map(|[re, im]| im.atan2(*re)));
            branch.push(u8::from(pixel.used_emi));
        }
        let observed = Observations {
            phase: &angle,
            estimator: &branch,
            excluded,
        };
        sandwich(
            slcs,
            [g.n, g.rows, g.cols],
            weights,
            g.opt,
            observed,
            blocks,
        )
    }

    /// Iterate over the results in row-major order.
    pub fn pixels(&self) -> impl Iterator<Item = Pixel<'_>> {
        let n = self.grid.n;
        self.data
            .chunks_exact(self.grid.width())
            .map(move |v| Pixel {
                phase: v[..2 * n].as_chunks().0,
                crlb: &v[2 * n..3 * n],
                temporal_coherence: v[3 * n],
                eigenvalue: v[3 * n + 1],
                used_emi: v[3 * n + 2] == 1.,
                closure_coherence: v[3 * n + 3],
                closure_phases: &v[3 * n + 4..4 * n + 2],
                nearest: &v[4 * n + 2..],
            })
    }
}

/// Link a row-major `(dates, rows, cols)` block. Missing samples are NaNs.
/// Optional weights have shape `(out_rows, out_cols, window_rows, window_cols)`.
pub fn link(
    slcs: &[Complex32],
    shape: [usize; 3],
    weights: Option<&[f32]>,
    options: Options,
    backend: Backend,
) -> Result<Output, Error> {
    let grid = Grid::for_input(slcs, shape, weights, options)?;
    let data = match backend {
        Backend::Cpu => cpu::link(grid, slcs, weights),
        #[cfg(feature = "gpu")]
        Backend::CubeCl { device } => gpu::link(grid, slcs, weights, device)?,
        #[cfg(not(feature = "gpu"))]
        Backend::CubeCl { .. } => {
            return Err(Error::Device("compiled without the gpu feature".into()));
        }
    };
    Ok(Output {
        shape: [grid.out_rows, grid.out_cols],
        grid,
        data,
    })
}
