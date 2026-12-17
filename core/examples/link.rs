//! Link a known phase ramp with the Rust API. No Python runtime is required.
use dolphin_core::{Backend, Options, link};
use num_complex::Complex32 as C;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = if std::env::args().nth(1).as_deref() == Some("--gpu") {
        Backend::CubeCl { device: 0 }
    } else {
        Backend::Cpu
    };

    let shape = [16, 64, 64];
    let mut slcs = Vec::with_capacity(shape.iter().product());
    for date in 0..shape[0] {
        for i in 0..shape[1] * shape[2] {
            let spatial = i as f32 * 0.01;
            slcs.push(C::from_polar(1.0, spatial + 0.15 * date as f32));
        }
    }
    let options = Options {
        half_window: [5, 5],
        strides: [4, 4],
        use_evd: true,
        ..Options::default()
    };
    let result = link(&slcs, shape, None, options, backend)?;
    let mut max_error = 0.0_f32;
    for pixel in result.pixels() {
        for (date, [re, im]) in pixel.phase.iter().enumerate() {
            let delta = im.atan2(*re) - 0.15 * date as f32;
            if !delta.is_finite() {
                return Err("non-finite phase".into());
            }
            max_error = max_error.max(delta.abs());
        }
    }
    println!(
        "{backend:?} output {:?}, max error {max_error:.3e} rad",
        result.shape
    );
    if max_error > 1e-4 {
        return Err("phase ramp mismatch".into());
    }
    Ok(())
}
