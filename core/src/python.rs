//! Python owns the blocks while Rayon or CubeCL computes with the GIL released.
use super::*;
use numpy::{PyArray1, PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

type Pair<'py, A, B> = (Bound<'py, PyArray1<A>>, Bound<'py, PyArray1<B>>);

fn exception(e: Error) -> PyErr {
    match e {
        Error::Invalid(msg) => PyValueError::new_err(msg),
        Error::Device(_) => PyRuntimeError::new_err(e.to_string()),
    }
}

/// Initialize the process-wide Rayon pool once. Return its actual size if a
/// previous operation already initialized it.
#[pyfunction]
fn set_num_threads(n: usize) -> PyResult<usize> {
    if n == 0 {
        return Err(PyValueError::new_err("n must be positive"));
    }
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global();
    Ok(rayon::current_num_threads())
}

#[pyfunction]
fn gpu_backend() -> PyResult<&'static str> {
    #[cfg(feature = "gpu")]
    {
        Ok(gpu::NAME)
    }
    #[cfg(not(feature = "gpu"))]
    {
        Err(PyRuntimeError::new_err("compiled without the gpu feature"))
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (slcs, half_window, strides, reference, use_evd, beta, threshold, nearest, flatten, gpu, device, lag, crlb_looks, weights, evd_max_updates=49, evd_tolerance=1e-5))]
fn _link<'py>(
    py: Python<'py>,
    slcs: PyReadonlyArray3<'py, Complex32>,
    half_window: [usize; 2],
    strides: [usize; 2],
    reference: usize,
    use_evd: bool,
    beta: f32,
    threshold: f32,
    nearest: usize,
    flatten: bool,
    gpu: bool,
    device: usize,
    lag: Option<usize>,
    crlb_looks: Option<f32>,
    weights: Option<PyReadonlyArray4<'py, f32>>,
    evd_max_updates: u32,
    evd_tolerance: f64,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let shape = [slcs.shape()[0], slcs.shape()[1], slcs.shape()[2]];
    let options = Options {
        half_window,
        strides,
        reference,
        use_evd,
        beta,
        threshold,
        lag,
        nearest,
        crlb_looks,
        flatten,
        evd_max_updates,
        evd_tolerance,
    };
    let grid = Grid::new(shape, options).map_err(exception)?;
    if let Some(w) = &weights
        && (w.shape() != [grid.out_rows, grid.out_cols, grid.h, grid.w] || !w.is_c_contiguous())
    {
        return Err(PyValueError::new_err(
            "neighbor_arrays must have shape (out_rows, out_cols, window_rows, window_cols) in C order",
        ));
    }
    if !slcs.is_c_contiguous() {
        return Err(PyValueError::new_err("expected a C-contiguous SLC stack"));
    }
    let input = slcs.as_slice()?;
    let neighbors = weights.as_ref().map(|w| w.as_slice()).transpose()?;
    let backend = if gpu {
        Backend::CubeCl { device }
    } else {
        Backend::Cpu
    };
    let out = py
        .allow_threads(|| link(input, shape, neighbors, options, backend))
        .map_err(exception)?;
    Ok(PyArray1::from_vec(py, out.data))
}

#[pymodule]
fn _dolphin_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_function(wrap_pyfunction!(_decode_h5_chunks, module)?)?;
    module.add_function(wrap_pyfunction!(_decode_h5_strip, module)?)?;
    module.add_function(wrap_pyfunction!(_amplitude_statistics, module)?)?;
    module.add_function(wrap_pyfunction!(_link, module)?)?;
    module.add_function(wrap_pyfunction!(_invert_network, module)?)?;
    module.add_function(wrap_pyfunction!(_velocity, module)?)?;
    module.add_function(wrap_pyfunction!(_unit_phases, module)?)?;
    module.add_function(wrap_pyfunction!(_sandwich, module)?)?;
    module.add_function(wrap_pyfunction!(_compress, module)?)?;
    module.add_function(wrap_pyfunction!(_similarity, module)?)?;
    module.add_function(wrap_pyfunction!(_conjugate_product, module)?)?;
    module.add_function(wrap_pyfunction!(_correlation, module)?)?;
    module.add_function(wrap_pyfunction!(_glrt, module)?)?;
    module.add_function(wrap_pyfunction!(_ks, module)?)?;
    module.add_function(wrap_pyfunction!(_brightest, module)?)?;
    module.add_function(wrap_pyfunction!(_has_nan, module)?)?;
    module.add_function(wrap_pyfunction!(_is_blank, module)?)?;
    module.add_function(wrap_pyfunction!(gpu_backend, module)?)?;
    module.add_function(wrap_pyfunction!(set_num_threads, module)?)?;
    Ok(())
}

#[pyfunction]
fn _amplitude_statistics<'py>(
    py: Python<'py>,
    amplitudes: PyReadonlyArray3<'py, f32>,
) -> PyResult<Pair<'py, f32, f32>> {
    if !amplitudes.is_c_contiguous() {
        return Err(PyValueError::new_err("expected contiguous amplitudes"));
    }
    let s = amplitudes.shape();
    let shape = [s[0], s[1], s[2]];
    let data = amplitudes.as_slice()?;
    let (mean, dispersion) = py
        .allow_threads(|| amplitude_statistics(data, shape))
        .map_err(exception)?;
    Ok((
        PyArray1::from_vec(py, mean),
        PyArray1::from_vec(py, dispersion),
    ))
}

#[pyfunction]
fn _decode_h5_chunks<'py>(
    py: Python<'py>,
    chunks: Vec<Bound<'py, pyo3::types::PyBytes>>,
    shape: [usize; 3],
    chunk_shape: [usize; 2],
    offset: [usize; 2],
) -> PyResult<Bound<'py, PyArray1<Complex32>>> {
    let data: Vec<_> = chunks.iter().map(|b| b.as_bytes()).collect();
    let out = py
        .allow_threads(|| decode_h5_chunks(&data, shape, chunk_shape, offset))
        .map_err(exception)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[pyo3(signature = (chunks, shape, chunk_shape, row_offset, prefix=None))]
fn _decode_h5_strip<'py>(
    py: Python<'py>,
    chunks: Vec<Bound<'py, pyo3::types::PyBytes>>,
    shape: [usize; 3],
    chunk_shape: [usize; 2],
    row_offset: usize,
    prefix: Option<PyReadonlyArray3<'py, Complex32>>,
) -> PyResult<Pair<'py, Complex32, Complex32>> {
    let data: Vec<_> = chunks.iter().map(|b| b.as_bytes()).collect();
    let first = if let Some(ref array) = prefix {
        if !array.is_c_contiguous() || array.shape() != [shape[0], shape[1], chunk_shape[1]] {
            return Err(PyValueError::new_err(
                "invalid HDF5 boundary column shape or layout",
            ));
        }
        array.as_slice()?
    } else {
        &[]
    };
    let (out, column) = py
        .allow_threads(|| decode_h5_strip(&data, shape, chunk_shape, row_offset, first))
        .map_err(exception)?;
    Ok((PyArray1::from_vec(py, out), PyArray1::from_vec(py, column)))
}

#[pyfunction]
fn _glrt<'py>(
    py: Python<'py>,
    scale: numpy::PyReadonlyArray2<'py, f32>,
    half_window: [usize; 2],
    strides: [usize; 2],
    threshold: f64,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let shape = [scale.shape()[0], scale.shape()[1]];
    if !scale.is_c_contiguous() {
        return Err(PyValueError::new_err("expected a C-contiguous array"));
    }
    let data = scale.as_slice()?;
    Ok(PyArray1::from_vec(
        py,
        py.allow_threads(|| spatial::glrt(data, shape, half_window, strides, threshold))
            .map_err(exception)?,
    ))
}

#[pyfunction]
fn _ks<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray3<'py, f32>,
    half_window: [usize; 2],
    strides: [usize; 2],
    cutoff: f64,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let shape = [samples.shape()[0], samples.shape()[1], samples.shape()[2]];
    if !samples.is_c_contiguous() {
        return Err(PyValueError::new_err("expected a C-contiguous array"));
    }
    let data = samples.as_slice()?;
    Ok(PyArray1::from_vec(
        py,
        py.allow_threads(|| spatial::ks(data, shape, half_window, strides, cutoff))
            .map_err(exception)?,
    ))
}

#[pyfunction]
fn _brightest<'py>(
    py: Python<'py>,
    magnitude: numpy::PyReadonlyArray2<'py, f32>,
    strides: [usize; 2],
) -> PyResult<Pair<'py, usize, usize>> {
    if strides.contains(&0) {
        return Err(PyValueError::new_err("strides must be positive"));
    }
    let rows = magnitude.shape()[0];
    let cols = magnitude.shape()[1];
    if !magnitude.is_c_contiguous() {
        return Err(PyValueError::new_err("expected a C-contiguous array"));
    }
    let data = magnitude.as_slice()?;
    let (r, c) = py
        .allow_threads(|| spatial::brightest(data, [rows, cols], strides))
        .map_err(exception)?;
    Ok((PyArray1::from_vec(py, r), PyArray1::from_vec(py, c)))
}

#[pyfunction]
fn _is_blank(py: Python<'_>, slcs: PyReadonlyArray3<'_, Complex32>) -> PyResult<bool> {
    let input = slcs.as_slice()?;
    Ok(py.allow_threads(|| crate::is_blank(input)))
}

#[pyfunction]
fn _has_nan(py: Python<'_>, slcs: PyReadonlyArray3<'_, Complex32>) -> PyResult<bool> {
    let input = slcs.as_slice()?;
    Ok(py.allow_threads(|| crate::any_sample(input, |z| z.is_nan())))
}

#[pyfunction]
#[pyo3(signature = (phases,mask,offsets,median,nearest,device))]
fn _similarity<'py>(
    py: Python<'py>,
    phases: PyReadonlyArray3<'py, Complex32>,
    mask: numpy::PyReadonlyArray2<'py, bool>,
    offsets: numpy::PyReadonlyArray2<'py, i32>,
    median: bool,
    nearest: usize,
    device: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    if phases.shape().contains(&0)
        || phases.shape()[1..] != *mask.shape()
        || offsets.shape()[1] != 2
        || !phases.is_c_contiguous()
        || !mask.is_c_contiguous()
        || !offsets.is_c_contiguous()
    {
        return Err(PyValueError::new_err(
            "expected contiguous phases (dates,rows,cols), mask (rows,cols) and offsets (pairs,2)",
        ));
    }
    let shape = [phases.shape()[0], phases.shape()[1], phases.shape()[2]];
    let phases = phases.as_slice()?;
    let mask = mask.as_slice()?;
    let offsets = offsets.as_slice()?.as_chunks::<2>().0;
    let backend = device.map_or(Backend::Cpu, |device| Backend::CubeCl { device });
    let sim = py
        .allow_threads(|| {
            spatial::similarity(phases, shape, mask, offsets, median, nearest, backend)
        })
        .map_err(exception)?;
    Ok(PyArray1::from_vec(py, sim))
}

#[pyfunction]
#[pyo3(signature = (slcs, linked, first_real, reference))]
fn _compress<'py>(
    py: Python<'py>,
    slcs: PyReadonlyArray3<'py, Complex32>,
    linked: PyReadonlyArray3<'py, Complex32>,
    first_real: usize,
    reference: Option<usize>,
) -> PyResult<Pair<'py, Complex32, f32>> {
    if slcs.shape()[0] != linked.shape()[0] || !slcs.is_c_contiguous() || !linked.is_c_contiguous()
    {
        return Err(PyValueError::new_err(
            "expected C order stacks with matching date counts",
        ));
    }
    let shape = [slcs.shape()[0], slcs.shape()[1], slcs.shape()[2]];
    let looked = [linked.shape()[1], linked.shape()[2]];
    let z = slcs.as_slice()?;
    let phase = linked.as_slice()?;
    let out = py
        .allow_threads(|| compress(z, shape, phase, looked, first_real, reference))
        .map_err(exception)?;
    Ok((
        PyArray1::from_vec(py, out.slc),
        PyArray1::from_vec(py, out.amplitude_dispersion),
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (slcs, phase, estimator, excluded, half_window, strides, block_grid, reference, use_evd, beta, threshold, lag, weights))]
fn _sandwich<'py>(
    py: Python<'py>,
    slcs: PyReadonlyArray3<'py, Complex32>,
    phase: PyReadonlyArray3<'py, f32>,
    estimator: numpy::PyReadonlyArray2<'py, u8>,
    excluded: numpy::PyReadonlyArray2<'py, bool>,
    half_window: [usize; 2],
    strides: [usize; 2],
    block_grid: [usize; 2],
    reference: usize,
    use_evd: bool,
    beta: f32,
    threshold: f32,
    lag: Option<usize>,
    weights: Option<PyReadonlyArray4<'py, f32>>,
) -> PyResult<Pair<'py, f32, i32>> {
    let shape = [slcs.shape()[0], slcs.shape()[1], slcs.shape()[2]];
    let options = Options {
        half_window,
        strides,
        reference,
        use_evd,
        beta,
        threshold,
        lag,
        ..Options::default()
    };
    let g = Grid::new(shape, options).map_err(exception)?;
    if !slcs.is_c_contiguous()
        || !phase.is_c_contiguous()
        || !estimator.is_c_contiguous()
        || !excluded.is_c_contiguous()
        || phase.shape() != [g.out_rows, g.out_cols, g.n]
        || estimator.shape() != [g.out_rows, g.out_cols]
        || excluded.shape() != estimator.shape()
        || weights.as_ref().is_some_and(|w| {
            !w.is_c_contiguous() || w.shape() != [g.out_rows, g.out_cols, g.h, g.w]
        })
    {
        return Err(PyValueError::new_err(
            "expected C order observations and weights on the strided grid",
        ));
    }
    let observations = Observations {
        phase: phase.as_slice()?,
        estimator: estimator.as_slice()?,
        excluded: excluded.as_slice()?,
    };
    let input = slcs.as_slice()?;
    let neighbors = weights.as_ref().map(|w| w.as_slice()).transpose()?;
    let out = py
        .allow_threads(|| sandwich(input, shape, neighbors, options, observations, block_grid))
        .map_err(exception)?;
    Ok((
        PyArray1::from_vec(py, out.factor),
        PyArray1::from_vec(py, out.count),
    ))
}

/// Normalize the strided output view while packing dates for compression.
/// Avoid the full-size angle and complex exponential temporaries.
#[pyfunction]
fn _unit_phases<'py>(
    py: Python<'py>,
    phases: PyReadonlyArray3<'py, Complex32>,
) -> PyResult<Bound<'py, PyArray1<Complex32>>> {
    use rayon::prelude::*;
    if phases
        .strides()
        .iter()
        .any(|s| s % size_of::<Complex32>() as isize != 0)
    {
        return Err(PyValueError::new_err("expected whole-complex strides"));
    }
    let a = phases.as_array();
    let plane = a.shape()[1] * a.shape()[2];
    if plane == 0 {
        return Err(PyValueError::new_err("expected nonempty phase grid"));
    }
    let data = py.allow_threads(|| {
        let mut data = vec![Complex32::ZERO; a.len()];
        data.par_chunks_mut(plane).enumerate().for_each(|(i, dst)| {
            let src = a.index_axis(numpy::ndarray::Axis(0), i);
            for (z, &x) in dst.iter_mut().zip(src) {
                *z = solver::unit(x);
            }
        });
        data
    });
    Ok(PyArray1::from_vec(py, data))
}

#[pyfunction]
fn _conjugate_product<'py>(
    py: Python<'py>,
    reference: numpy::PyReadonlyArray2<'py, Complex32>,
    secondary: numpy::PyReadonlyArray2<'py, Complex32>,
) -> PyResult<Bound<'py, PyArray1<Complex32>>> {
    if reference.shape() != secondary.shape()
        || !reference.is_c_contiguous()
        || !secondary.is_c_contiguous()
    {
        return Err(PyValueError::new_err("expected aligned contiguous SLCs"));
    }
    let a = reference.as_slice()?;
    let b = secondary.as_slice()?;
    let out = py
        .allow_threads(|| conjugate_product(a, b))
        .map_err(exception)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn _correlation<'py>(
    py: Python<'py>,
    ifg: numpy::PyReadonlyArray2<'py, Complex32>,
    window: [u16; 2],
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    if !ifg.is_c_contiguous() {
        return Err(PyValueError::new_err("expected a contiguous interferogram"));
    }
    let shape = [ifg.shape()[0], ifg.shape()[1]];
    let data = ifg.as_slice()?;
    let out = py
        .allow_threads(|| phase_correlation(data, shape, window))
        .map_err(exception)?;
    Ok(PyArray1::from_vec(py, out))
}

type FloatArray<'py> = Bound<'py, PyArray1<f32>>;

#[pyfunction]
#[pyo3(signature=(incidence, values, l1_iterations, weights))]
fn _invert_network<'py>(
    py: Python<'py>,
    incidence: numpy::PyReadonlyArray2<'py, f32>,
    values: PyReadonlyArray3<'py, f32>,
    l1_iterations: Option<usize>,
    weights: Option<PyReadonlyArray3<'py, f32>>,
) -> PyResult<(FloatArray<'py>, FloatArray<'py>, FloatArray<'py>)> {
    let shape = [incidence.shape()[0], incidence.shape()[1]];
    if shape[0] != values.shape()[0] || !incidence.is_c_contiguous() || !values.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "expected contiguous incidence and matching stack",
        ));
    }
    if weights.as_ref().is_some_and(|w| {
        l1_iterations.is_some() || w.shape() != values.shape() || !w.is_c_contiguous()
    }) {
        return Err(PyValueError::new_err(
            "expected L2 weights matching the contiguous stack",
        ));
    }
    let a = incidence.as_slice()?;
    let data = values.as_slice()?;
    let w = weights.as_ref().map(|v| v.as_slice()).transpose()?;
    let out = py
        .allow_threads(|| {
            let network = Network::new(a, shape)?;
            match l1_iterations {
                Some(iterations) => network.invert_l1(data, iterations),
                None => network.invert_l2(data, w),
            }
        })
        .map_err(exception)?;
    Ok((
        PyArray1::from_vec(py, out.phase),
        PyArray1::from_vec(py, out.residuals),
        PyArray1::from_vec(py, out.total),
    ))
}

#[pyfunction]
#[pyo3(signature=(times, values, weights))]
fn _velocity<'py>(
    py: Python<'py>,
    times: numpy::PyReadonlyArray1<'py, f64>,
    values: PyReadonlyArray3<'py, f32>,
    weights: Option<PyReadonlyArray3<'py, f32>>,
) -> PyResult<FloatArray<'py>> {
    if times.shape()[0] != values.shape()[0]
        || !values.is_c_contiguous()
        || weights
            .as_ref()
            .is_some_and(|w| w.shape() != values.shape() || !w.is_c_contiguous())
    {
        return Err(PyValueError::new_err(
            "expected a time per image and matching contiguous weights",
        ));
    }
    let t = times.as_slice()?;
    let data = values.as_slice()?;
    let w = weights.as_ref().map(|v| v.as_slice()).transpose()?;
    let out = py
        .allow_threads(|| velocity(t, data, w))
        .map_err(exception)?;
    Ok(PyArray1::from_vec(py, out))
}
