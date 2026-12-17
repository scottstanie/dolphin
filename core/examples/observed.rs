//! Link a small, dense, date-major stack of little-endian complex64 samples.
//! Run from the crate directory with:
//! cargo run --release --example observed -- chip.c8 25 144 180 [--gpu]

use dolphin_core::{Backend, Options, amplitude_statistics, link, spatial::glrt};
use num_complex::Complex32 as C;
use std::error::Error;
use std::time::Instant;

fn read_stack(file: &str, shape: [usize; 3]) -> Result<Vec<C>, Box<dyn Error>> {
    let bytes = std::fs::read(file)?;
    if shape.into_iter().try_fold(8usize, usize::checked_mul) != Some(bytes.len()) {
        return Err("input size does not match dates × rows × columns × 8 bytes".into());
    }
    let values = bytes.as_chunks::<8>().0.iter().map(|sample| {
        let [a, b, c, d, e, f, g, h] = *sample;
        C::new(
            f32::from_le_bytes([a, b, c, d]),
            f32::from_le_bytes([e, f, g, h]),
        )
    });
    Ok(values.collect())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [file, dates, height, width, rest @ ..] = args.as_slice() else {
        return Err("expected a .c8 file, dates, rows, columns and optional --gpu".into());
    };
    let backend = match rest {
        [] => Backend::Cpu,
        [arg] if arg == "--gpu" => Backend::CubeCl { device: 0 },
        _ => return Err("only --gpu is supported after the dimensions".into()),
    };
    let shape = [dates.parse()?, height.parse()?, width.parse()?];
    let [n, rows, cols] = shape;
    let slcs = read_stack(file, shape)?;
    let options = Options {
        half_window: [5, 11],
        strides: [3, 6],
        use_evd: true,
        nearest: 2,
        ..Options::default()
    };

    // Keep support fixed for the estimator and its uncertainty calculation.
    let amplitude: Vec<_> = slcs.iter().map(|z| z.norm()).collect();
    let (mean, dispersion) = amplitude_statistics(&amplitude, shape)?;
    let scale: Vec<_> = mean
        .iter()
        .zip(&dispersion)
        .map(|(m, d)| (m * m + (m * d).powi(2)) * 0.5)
        .collect();
    let chi2 = 10.827_566_170_662_733; // Upper 0.001 quantile with one degree of freedom.
    let neighbors = glrt(
        &scale,
        [rows, cols],
        options.half_window,
        options.strides,
        chi2 / n as f64,
    )?;
    let weights: Vec<_> = neighbors
        .into_iter()
        .map(|x| if x { 1. } else { 0. })
        .collect();
    let start = Instant::now();
    let result = link(&slcs, shape, Some(&weights), options, backend)?;
    println!(
        "{backend:?} linked {shape:?} to {:?} in {:.1} ms including startup",
        result.shape,
        start.elapsed().as_secs_f64() * 1000.
    );

    // This example does not substitute any persistent scatterer phases.
    let pixels = result.shape.iter().product();
    let excluded = vec![false; pixels];
    let factors = result.sampling_factors(&slcs, Some(&weights), &excluded, [3, 3])?;
    let mut sigma: Vec<_> = factors
        .factor
        .chunks_exact(n * 9)
        .map(|cell| {
            cell[(n - 1) * 9..]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
        })
        .filter(|v| v.is_finite())
        .collect();
    if sigma.is_empty() {
        return Err("no valid last-date sampling factors".into());
    }
    sigma.sort_unstable_by(f32::total_cmp);
    let median = (sigma[(sigma.len() - 1) / 2] + sigma[sigma.len() / 2]) * 0.5;
    println!(
        "Valid sampling factors for {} of {pixels} cells. Median last-date standard deviation {median:.6} rad.",
        sigma.len()
    );
    Ok(())
}
