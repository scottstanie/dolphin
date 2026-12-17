# dolphin-core

Link a block of coregistered complex SAR images on a Rust CPU thread pool or
with CubeCL on Metal and CUDA. This experimental library has a Rust API and
an optional Python wheel whose only Python dependency is NumPy. The parent
Dolphin project supplies the tiled raster workflow, masking, PS substitution,
temporal segmentation, unwrapping and inversion orchestration. The crate
also exposes compressed chunk decoding, amplitude statistics, spatial searches,
compression, interferogram formation and correlation, network inversion
and velocity fitting.

## Try the Rust library

Run these commands from the `core` directory with Rust 1.92 or newer. The
lockfile pins the same CubeCL fork as Sarlet. The first dependency fetch
requires access to GitHub and crates.io. A C compiler builds libdeflate.

```sh
cargo run --release --locked --no-default-features --example link
cargo run --release --locked --example link -- --gpu
cargo test --release --locked
```

For an application in a sibling directory, add this to its `Cargo.toml`.
Replace the path with your checkout. The GPU feature is on by default.
Set `default-features = false` for a CPU-only application.

```toml
[dependencies]
dolphin-core = { path = "../dolphin/core" }
num-complex = "0.4"
```

Use `examples/link.rs` as a minimal `src/main.rs`. The path dependency
pins Sarlet's CubeCL revision directly. This keeps the CUDA code that
loads CUBIN when the application's workspace owns the lockfile.

The example links a synthetic phase ramp and checks every output pixel.
`link` takes a contiguous `Complex32` slice in acquisition, row, column
order. Use NaNs for missing samples. Optional nonnegative window weights
have shape `(rows / sy, cols / sx, 2*hy+1, 2*hx+1)` using integer division.
`Options` uses row, column pairs and a zero-based reference. The center of
each complete stride cell sets the window location. Windows shift inward at
the edges. Add halos before processing adjacent tiles.

`Output::pixels()` yields referenced eigenvector components as `[re, im]`,
temporal coherence, a Rayleigh quotient, estimator choice, optional Fisher
standard deviations, closure diagnostics and requested coherence diagonals.
The library also exposes `spatial` for GLRT and KS neighbor selection,
PS searches and similarity, `compress` for projections, and
`Output::sampling_factors` for clustered phase-error factors. Supply the
original samples and weights to this method. Use `sandwich` for observations
from another solver.

`compress` projects the real dates onto the linked phases and uses the
mean amplitude for the compressed SLC. As in Dolphin, an exactly zero
projected angle is missing. When a positive real projection has a zero
imaginary component in single precision, the Rust implementation repeats
that pixel's dot product in double precision. This can recover a small
nonzero angle lost to cancellation. Validity can still differ from NumPy
at this boundary.

For aligned linked SLCs, `conjugate_product(reference, secondary)` computes
the reference times the complex conjugate of the secondary. The Rust
function accepts equally sized slices. The Python function takes two
arrays of the same two-dimensional shape. Both use double-precision
intermediates and round the result once to complex64, matching GDAL's
`cmul`. Pass the result to `phase_correlation` to estimate local coherence.

### Try a real chip

The `observed` example accepts a small, dense stack as little-endian
complex64 in date, row, column order without a header. For an existing
NumPy stack use `np.asarray(slcs, dtype="<c8", order="C").tofile("chip.c8")`.
Pass the three dimensions to the Rust binary. For example, for 25 dates
with 144 rows and 180 columns per date, run

```sh
cargo run --release --locked --example observed -- chip.c8 25 144 180
cargo run --release --locked --example observed -- chip.c8 25 144 180 --gpu
```

This example computes amplitude statistics, selects GLRT neighbors in
11 by 23 windows with strides 3 by 6, links with weighted EVD and computes
3 by 3 sampling factors. It prints the number of supported cells and the
median last-date standard deviation. The single timed call includes solver
startup. File loading, support selection and uncertainty run outside the
timer. Use the raster workflow for georeferencing, masks and PS substitution.

### Decode adjacent HDF5 windows

Use `decode_h5_chunks` for arbitrary rectangular windows cut from matching
datasets of shuffled, zlib-compressed little-endian complex64 samples.
Use HDF5 to read the raw chunks, validate the filter order and check that
each chunk used both filters. Supply the byte strings in date, chunk row,
chunk column order. The output contains only the requested samples.

With `decode_h5_strip` a window starts on a chunk column boundary and spans
at least two columns of chunks. The result includes a second array with
the same dates and rows and the full final chunk width, including any
padding. Pass an empty slice in Rust or `None` in Python on the first call.
If the next window starts at the last chunk column and covers exactly the
same dates and rows, pass this array as `prefix` and omit those chunks from
the input. The column can occupy up to 24 MiB. Otherwise use the regular
decoder. Neither function opens files or keeps a global cache.

After reading a block, `is_blank` checks whether every sample is zero
or every sample has a NaN component. A mixture of zeros and missing
samples returns false. For the Python function pass a three-dimensional
complex64 array, including any unlooked edge needed for PS statistics.

## Try the Python wheel

Use a fresh standard CPython 3.11 through 3.15 environment with a compatible
NumPy release. Building from source requires Rust. The `cp310-abi3` wheel
tag records the oldest compatible CPython binary interface. The same wheel
works across the tested Python versions for a given platform, architecture
and device backend. The CPU and GPU builds have the same distribution name.
Install one per environment.

```sh
python -m pip install .
python examples/standalone.py
python examples/standalone.py --gpu
```

```python
import numpy as np
import dolphin_core as core

phase = 0.15 * np.arange(16, dtype="f4")
z = np.broadcast_to(np.exp(1j * phase[:, None, None]), (16, 64, 64))
out = core.run_cpl(z, (5, 5), (4, 4), backend="rust", use_evd=True,
                   flatten=False, compute_crlb=False)
np.testing.assert_allclose(np.angle(out.cpx_phase[:, 0, 0]), phase, atol=1e-5)
```

Pass `backend="cubecl"` to run on a GPU. macOS uses the default Metal
device. On Linux, set `CUDA_PATH` to the toolkit directory containing
`include/cuda_runtime.h` and make a driver-compatible `libnvrtc` and the
corresponding `libnvrtc-builtins.so` visible
to the dynamic loader. `cubecl_device` indexes the GPUs visible to the
process. `gpu_backend()` reports the compiled backend. Device initialization
takes place on first use and failures raise an error. Use
`python -m pip install . -Cbuild-args=--no-default-features` for a CPU
wheel. Set `RAYON_NUM_THREADS` before importing for a fixed CPU budget.

`run_cpl` returns eigenvectors with their fitted magnitudes. Dolphin's
`run_phase_linking` performs additional nodata and persistent scatterer
handling and returns unit phases by default. Set all options explicitly
when comparing the Rust and Python APIs. Python defaults to EMI with
flattening and a Fisher bound. The Rust defaults leave flattening and the
bound disabled.

## Check power iteration

Each EVD pass uses up to 49 matrix-vector updates. It stops when the
Euclidean change in the normalized vector is at most `1e-5`. These defaults
match the uncertainty workflow. Two close leading eigenvalues can slow
convergence. A small component can also have a large phase error after the
vector as a whole has almost stopped changing.

Try a longer run with a tighter tolerance on the same block.

```python
refined = core.run_cpl(
    z, (5, 5), (4, 4), backend="rust", use_evd=True,
    flatten=False, compute_crlb=False, evd_max_updates=1000, evd_tolerance=1e-7,
)
change = np.angle(refined.cpx_phase * out.cpx_phase.conj())
```

The Rust `Options` fields have the same names. The settings apply to the
preliminary EVD for flattening and to the EVD fallback when EMI fails.
Inverse iteration for EMI keeps its original stopping rule. A larger limit
can increase runtime. Reaching it does not certify convergence. From the
Dolphin checkout, `benchmarks/phase_link_core.py --check-evd` compares
unflattened EVD against a direct double-precision solve outside the timer.

## Execution details

* The CPU path uses Rayon for spatial work, with double-precision
  factorizations for EMI and Fisher calculations. For stacks of at least
  32 dates with more than one third zero weights, the CPU compacts each
  reduction lane independently to preserve accumulation order. Flattening
  retains the original coherence matrices when they fit in 64 MiB per
  call. Above that limit it recomputes them one window at a time.
* CubeCL computes local covariance, optional flattening, weighted EVD
  and coherence diagnostics. On Metal the covariance kernel shares a
  window across all pairs for 17 through 31 dates. The CUDA kernel
  computes 16 by 16 tiles of the same matrix. CubeCL solves EMI and Fisher systems for
  up to 48 dates in workgroup memory. Larger systems and poorly conditioned
  pivots use the CPU factorization after GPU covariance. A failed magnitude
  factorization selects EVD following Dolphin's estimator convention.
* The clustered uncertainty calculation uses a separate double-precision
  spectral solve on CPU. Use `flatten=False` with sampling factors.
  An unavailable bound or unsupported factor is represented by NaN.
* `Network::new` prepares a connected reduced incidence matrix for repeated
  L1 and L2 solves. `invert_l1`, `invert_l2` and `velocity` run on Rayon.
  In `invert_l2` the weights multiply squared residuals. If removing edges
  disconnects a pixel, the minimum-norm solution does not establish a
  physical reference for the detached dates. Inspect the weights before
  interpreting that result.
  The example below removes the reference column for date zero and fits
  three interferograms on a one-pixel spatial grid.
* Arrays stay borrowed during native calls that release the GIL. Do not
  modify inputs concurrently. The Python bridge converts to contiguous
  complex64 or float32 buffers as needed.

```python
import numpy as np
from dolphin_core import invert_l1, invert_l2, velocity

a = np.array([[1, 0], [0, 1], [-1, 1]], dtype=np.float32)
b = np.array([1, 2, 1], dtype=np.float32)[:, None, None]
fit = invert_l1(a, b)
np.testing.assert_allclose(fit.phase[:, 0, 0], [1, 2], atol=1e-5)
weights = np.array([1, 1, 0], dtype=np.float32)[:, None, None]
filtered = invert_l2(a, b, weights)
np.testing.assert_allclose(filtered.phase, fit.phase, atol=1e-5)
rate = velocity([0, 12, 24], np.concatenate((np.zeros_like(b[:1]), fit.phase)))
np.testing.assert_allclose(rate, 365.25 / 12, atol=1e-4)
```

See the parent checkout's `docs/dolphin-core.md` for workflow configuration
and `docs/dolphin-core-benchmarks.md` for timing and numerical comparisons.
