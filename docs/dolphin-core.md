# Try Dolphin Core

Dolphin Core is an experimental Rust implementation of blockwise phase
linking. Choose `rust` for Rayon on CPU or `cubecl` for Metal on macOS and
CUDA on Linux. The default remains `jax`. The [benchmark report](dolphin-core-benchmarks.md)
compares the same input stacks on all available backends.

The earlier `claude/rust-phase-linking-demo-kiV7K` branch demonstrates the
notebook EVD algorithm in standalone Rust and Go. This experiment starts
from the uncertainty workflow snapshot `6d125ea` and targets the current
Dolphin estimators. The Rust crate accepts in-memory blocks. Python plans
the raster windows, manages validity masks, builds the interferogram network
and runs the segmented workflow. The NumPy bridge lets both paths use the
same input data and downstream Whirlwind settings. The native phase and
inversion backends can be selected independently.

## Build the extension

The `core` directory contains a Rust crate and an optional Python package
named `dolphin-core`. Building from source requires Rust 1.92 or newer
and a C compiler for the bundled libdeflate codec.
The GPU build pins the same CubeCL revision as Sarlet. Cargo needs access to
GitHub and crates.io for the first build.

From the Dolphin repository root, in the Python environment that runs
Dolphin, install the extension and try the standalone example.

```sh
python -m pip install ./core
python core/examples/standalone.py
python core/examples/standalone.py --gpu
```

The standalone wheel imports only NumPy. The demo uses the CPython stable
ABI starting at 3.10. We tested the same CPU wheel and the same Metal
wheel on standard CPython 3.10 through 3.14 on the Mac. The full Dolphin
and Sarlet workflows use their own dependencies and were tested on 3.13.
These commands exercise the Rust API directly without Python.

```sh
cd core
cargo run --release --locked --no-default-features --example link
cargo run --release --locked --example link -- --gpu
```

For a CPU-only Python wheel, build with
`python -m pip install ./core -Cbuild-args=--no-default-features` from
the repository root. A CPU-only installation raises an error if a GPU is
requested. A missing device or incompatible driver also raises an error.

For workflows, use the Dolphin Python package from this checkout alongside
the extension. For example, in an existing Dolphin environment set
`PYTHONPATH="$PWD/src:$PYTHONPATH"` from the repository root or install the
checkout in editable mode. Dolphin's installation dependencies are unchanged.
The native block API below works with the extension, this checkout's
`src` directory and NumPy alone. The complete workflow also needs the
geospatial, workflow and unwrapping dependencies.

## Try an isolated workflow without JAX or Numba

The optional `benchmarks/native/pixi.toml` environment builds the Rust
extension from this checkout. Its lockfile covers Apple Silicon and Linux
x86-64. It includes GDAL, the compressed HDF5 driver, Whirlwind and the
Python raster dependencies. It runs Dolphin directly from `src`. The
`version` task generates the ignored version module from the Git checkout.
The normal Dolphin installation and its defaults are unchanged.

From the repository root, use Pixi for the synthetic standalone check.
The first run needs the build tools described above and downloads the
dependencies.

```sh
manifest=benchmarks/native/pixi.toml
pixi run --locked --manifest-path "$manifest" standalone
pixi run --locked --manifest-path "$manifest" standalone --gpu
pixi run --locked --manifest-path "$manifest" dolphin --version
```

For 25 dated, coregistered single-band complex GeoTIFFs in `$SLCS`, use
the same native neighbor search on both backends. The benchmark reads
a 144 by 180 pixel chip from the center of the rasters.

```sh
for backend in rust cubecl
do
    pixi run --locked --manifest-path "$manifest" block "$backend" \
        --slcs "$SLCS" --dates 25 --shape 144 180 --half 5 11 --strides 3 6 \
        --glrt --shp-backend rust --ps .25 --repeats 5
done
```

Use `pixi run --locked --manifest-path "$manifest" dolphin run "$CONFIG"`
with the native workflow settings below. Use absolute paths to the YAML
and inputs. The `bursts` task takes the arguments of
`benchmarks/parallel_bursts.py`. See the [parallel examples](dolphin-core-benchmarks.md#reproducing-the-measurements).

Choose a native phase backend and Rust inversion in this environment.
Use GLRT, KS, rectangular or Gaussian support, amplitude-dispersion PS
selection and Whirlwind. Options such as JAX neighbor selection,
SCR-based PS selection or integer-ambiguity inversion still require
their original dependencies. Use a full Dolphin environment for those.

## Run a block

```python
import numpy as np
from dolphin import HalfWindow, Strides
from dolphin.phase_link import run_phase_linking

rng = np.random.default_rng(42)
samples = rng.standard_normal((16, 64, 64, 2), dtype="f4").view("c8")[..., 0]
phase = np.linspace(0, 2.5, len(samples), dtype="f4")
stack = (samples[:1] + 0.25 * samples) * np.exp(1j * phase[:, None, None])
result = run_phase_linking(
    stack,
    half_window=HalfWindow(5, 5),
    strides=Strides(4, 4),
    use_evd=True,
    flatten=False,
    compute_crlb=False,
    uncertainty_block_grid=(3, 3),
    backend="rust",
)
assert result.cpx_phase.shape == (16, 16, 16)
assert result.uncertainty.factor.shape == (16, 16, 16, 9)
```

Switch to `backend="cubecl", cubecl_device=0` to run on a GPU. When
comparing results, keep the reference date, SHP weights, masks, flattening,
solver, effective looks, strides and window identical. Compare wrapped phase
via `np.angle(first * second.conj())`. Inspect masks and estimator choices
separately. A finite phase near a zero eigenvector component can be unstable.

To measure the public call, pass the same chip and options to
`benchmarks/phase_link_core.py` in separate processes. Its JSON separates
the first call from the warm median. `median_cpu_s` sums CPU time across
threads in the process. It excludes work on the GPU. With `--compare`, each
field reports both numerical errors and `bitwise_equal`, which includes the
dtype and the stored bits at invalid pixels. Use this last check for two
builds of the same backend. See the [wheel comparison](dolphin-core-benchmarks.md#current-wheels-on-the-same-phase-blocks).

## Run a workflow

Edit these fields in an existing Dolphin YAML and choose a fresh output
directory. Reusing a finished work directory can skip phase linking.

```yaml
phase_linking:
  backend: cubecl
  cubecl_device: 0
  ministack_size: 25
  half_window: {y: 5, x: 11}
  use_evd: true
  flatten: false
  shp_method: glrt
  write_crlb: false
  uncertainty_block_grid: [3, 3]
worker_settings:
  n_parallel_bursts: 4
  threads_per_worker: 2
  block_shape: [384, 384]
output_options:
  strides: {y: 3, x: 6}
unwrap_options:
  unwrap_method: whirlwind
timeseries_options:
  method: L1
  backend: rust
```

Run `python -m dolphin run config.yaml`. The example requests local phase
sampling factors. Omit `uncertainty_block_grid` to skip that extra solve.
Use `use_evd: false` for EMI and `write_crlb: true` for the model-based
bound. Set `crlb_num_looks` only when the effective number of independent
looks is known. See [phase-linking uncertainty](phase-link-uncertainty.md)
for the meaning and limitations of each output.

The two backend choices are independent. Leave `timeseries_options.backend`
at its default `jax` to isolate a phase solver change. Select `rust` for
the CPU network inversion, residual images and velocity fit. The native
L1 solver uses Dolphin's 20-step ADMM iteration with a shared factorization of
the connected network. A single-reference network can use Dolphin's
existing direct conversion without a network solve.
The native GLRT, EVD, Whirlwind and Rust L1 example ran through velocity,
including the optional ensemble and jackknife, with JAX and Numba imports
disabled. We also ran those configurations in the isolated Pixi environment.

With `timeseries_options.method: L2`, both backends use least squares and
honor zero connected-component labels. The earlier JAX branch ignored those
labels in the absence of separate weights. The demo branch fixes that behavior
and preserves input band order when the supplied pairs are unsorted. These
changes can affect comparisons to older results. The main
[case studies](dolphin-core-benchmarks.md) use L1. In the saved runs we
checked that band order agreed with the input network.

For direct calls, `dolphin_core.invert_l2` accepts optional per-pixel weights
on the squared residuals. The total cost is in squared radians. Incident
residual images report absolute misfits in radians across all edges.
The raster workflow masks cells with too few usable observations. Zero
weights can also disconnect a network with enough edges. Its minimum-norm
fit does not recover the missing reference. Inspect connectivity before
interpreting those dates.

### Match the input mask before comparing backends

The default uses GDAL's scalar nodata mask when resampling a zero-masked
complex mosaic and preparing the unwrapping masks. On the tested builds
this drops samples with zero real part, even if the imaginary part is
nonzero. To retain these valid samples at ±π/2, opt in on both backends.

```yaml
unwrap_options:
  keep_pure_imaginary: true
```

The same switch is available as `--keep-pure-imaginary` in the study and
parallel burst benchmarks. It applies to the bilinear resampling of
single-band complex GeoTIFF mosaics with zero nodata and to the implicit
unwrapping mask. Explicit unwrapping masks still apply. A change before
resampling can alter adjacent phasors and subsequent unwrapped cycles.
Start a fresh work directory when changing the mask. Compare mask counts
and referenced displacement before interpreting a change in backend.

### Keep exact zero phases

Ordinary displacement workflows use zero as the unwrapped nodata value.
A valid phase can also be exactly zero. This can change which observations
L2 includes and affect the fit. The segmented workflows already use NaN.
For a single ordinary workflow you can opt into the same sentinel with the
existing Python API. Use a fresh output directory so old pairs are not
reused.

```python
import numpy as np
from dolphin.workflows import displacement
from dolphin.workflows.config import load_workflow

cfg = load_workflow("config.yaml")
result = displacement.run(cfg, unw_nodata=np.nan)
```

Check the downstream reader's support for NaN nodata. The
[25-date comparison](dolphin-core-benchmarks.md#isolated-workflow-checks)
shows the effect of the choice on a Gaussian-weighted run.

### Match a previous neighbor search

For a controlled migration, `phase_linking.shp_backend: jax` retains
the original neighbor selection while the native solver links phases.
Set `JAX_PLATFORMS=cpu` to match the JAX CPU GLRT calculation. Omitting the
override uses Rust searches with either native solver. The Rust test compares
`(a - b)² < 4ab expm1(t)` in double precision for positive squared Rayleigh
scales `a` and `b` and per-date threshold `t`. This avoids subtracting rounded
logarithms. Close to the threshold, the two tests can include different
neighbors. This can affect the phase, a subsequent unwrap cycle and the final
displacement. Check these effects on a representative crop before changing
an operational time series.

### Share the observed stack between simulation workers

When generating many synthetic members, small overlapping windows can
decompress the same SLC tiles repeatedly. This is especially costly when
the VRT has hundreds of source files. On a machine with fast local scratch,
add `cache_input: true` to the existing ensemble settings. For example,
the 434-date study uses these settings.

```yaml
ensemble_options:
  n_members: 20
  batch_size: 5
  seed: 2638
  half_window: {y: 2, x: 1}
  noise: shared
  amplitude: matched
  cache_input: true
jackknife_options:
  n_groups: 5
```

The first unfinished batch reads each observed acquisition in strips and
writes a temporary complex64 stack. All batches map that file read-only.
They keep the original 64 by 64 simulation windows, random streams,
masks and amplitudes. This works with any phase backend. It has no effect
on observed phase linking, jackknife input or the choice of sampler.

The simulation now applies a separate matrix-vector product to each
member. With a fixed environment and seed, the same member can be
requested by itself or in a group without changing its low bits. This
matches the single-member calls that the parallel workflow already used.
Older direct calls that produced several members together could change
the accumulation order in BLAS.

Allow eight additional bytes per full-resolution pixel per date in the
work directory. The 434 by 786 by 1,140 example needs 3.11 GB. The file
can also occupy system page cache shared between workers. The workflow
removes it after the last batch and on ordinary exceptions. A completed
run resumes without building the file. This setting defaults to false.
Use a new work directory when changing it. The study replay accepts
`--cache-ensemble-input` with `--members`. See the [single-member I/O
measurements](dolphin-core-benchmarks.md#sharing-the-observed-slcs-across-simulations).

## Devices and resource use

- Metal uses device zero. CUDA indices are relative to `CUDA_VISIBLE_DEVICES`.
  Check that `CUDA_PATH/include/cuda_runtime.h` exists and that the dynamic
  loader can find a driver-compatible `libnvrtc` and its matching
  `libnvrtc-builtins.so`. Include the toolkit library directory in
  `LD_LIBRARY_PATH` even when `libnvrtc.so` is a symlink. The pinned CubeCL build
  loads a CUBIN. Select a compatible CUDA toolkit if the runtime compiler is
  from a newer major version than the driver.
- `phase_linking.backend` controls the phase solver. Set `JAX_PLATFORMS=cpu`
  before starting Python to reserve GPU memory for CubeCL when other parts
  of the workflow use JAX. `dolphin_core.gpu_backend()` reports the build
  target. Running the example tests the selected device.
- Each worker process owns its own thread pool and GPU context. Workers
  use `threads_per_worker` for Rayon unless `RAYON_NUM_THREADS` is set.
  Set this variable before the first computation to override the pool size.
  Four burst workers on one GPU share that device's memory and bandwidth.
  Reduce the block shape or worker count when memory is limited.
- After stitching, `unwrap_options.n_parallel_jobs` limits the number
  of simultaneous unwrapping jobs. Whirlwind shares its own
  `unwrap_options.whirlwind_options.num_threads` pool across these jobs
  in each process. For three T077 bursts on six logical CPUs we tested
  three concurrent pairs sharing six threads. Use fewer pairs on large
  mosaics if memory is limited. The wrapper restores the input nodata
  mask on the phase and component arrays before writing them. Explicitly
  zeroed side products retain the separate mask pass.
- The in-memory API expects a stack in date, row, column order. The wrapper
  packs contiguous complex64 data and float32 weights as needed. Avoid
  changing arrays from another thread while a native call is running.
  Raster workflows continue to use GDAL, with one reusable VRT handle per
  reader thread and bounded reuse of output TIFF handles per writer.
- The covariance kernel produces 16 × 16 tiles of acquisition pairs.
  CUDA assigns eight entries to each thread in a 32-thread workgroup.
  Metal uses 256 threads with one entry each. The implementations visit
  samples in the same order. The speedup depends on the number of dates
  and on the spatial window.

## Compressed HDF5 input

For a new single ministack using amplitude-dispersion PS selection on a
native backend, Dolphin reuses the phase-linking tile for the PS statistics.
Opting into direct HDF5 input also enables this for JAX phase linking.
The saved statistics still have their original precision. Existing PS
products, supplied amplitude data, SCR selection, compressed references
and multiple ministacks keep the separate PS workflow.

For a stack of local OPERA-style HDF5 files, optionally set
`worker_settings.h5_chunk_reader: true` and `input_options.subdataset: /data/VV`.
This uses h5py for HDF5 metadata and raw chunk reads. Rayon uses libdeflate
for parallel decompression, reverses the byte shuffle and clips the halo.
If two adjacent chunks in the same band have byte-identical compressed
payloads, it can reuse the previous decoded tile. This often happens
in padded areas of a burst.
GDAL still defines the grid, masks, stacking order and output products.
This path is independent of the solver and off by default.

Use one ministack of unscaled little-endian complex64 files, with matching
chunks, explicit eastward and north-to-south dimension coordinates, and
the shuffle and gzip filters in that order. Sparse chunks, other filters,
mixed formats and chunks larger than 64 MiB are unsupported. The reader
checks a small sample from each input against GDAL. Incompatible input
raises an error. Leave the option off for general VRTs or subsetting.

## Lossless output compression

On a GDAL installation with Zstandard support you can also set

```yaml
output_options:
  gtiff_creation_options: [COMPRESS=ZSTD, ZSTD_LEVEL=1]
```

This reads the ZSTD settings from the existing GeoTIFF option list for
linked phases and ancillary bands, compressed SLCs, single-pass PS rasters,
stitched interferograms and their correlations. Other stages such as
unwrapping keep their own creation options. The workflow still sets the tile
layout, nodata, mantissa rounding and half-precision storage by product.
Changing the codec is lossless relative to those choices. Check that other
software that reads your rasters supports ZSTD before enabling it. Keep the
default LZW settings for wider compatibility.

Use the same GDAL build for an exact comparison of 16-bit floating-point
products. In the Palos Verdes replay, GDAL 3.10.3 truncated the float32
coherences when writing `NBITS=16`. GDAL 3.12.4 rounded them to the
nearest half-precision value. This step precedes lossless compression.
Use `benchmarks/compare_workflows.py left/products right/products
--audit-bits` to locate differences across all bands and masks.

## Stitching multiple bursts

For a network of neighboring dates, the same linked phase raster can
appear in several interferograms. With `rust` or `cubecl` the stitching
step keeps recently decoded tiles in memory and forms the reference
times the conjugate of the secondary in Rust. This applies to aligned,
zero-masked mosaics using Dolphin's two-source `cmul` VRTs with absolute
paths to linked complex64 GeoTIFFs. Other VRTs are read through GDAL.
GDAL continues to handle projection, final resampling and output.

The default `worker_settings.interferogram_cache_mib` is 1024. Merge
threads share a single cache for the duration of the interferogram merge.
The limit applies to retained source tiles. In-flight tiles, output
mosaics and GDAL's own cache use additional memory. Set this option to
zero to evaluate every VRT in GDAL. The JAX workflow already does so.
Use `--ifg-cache-mib 0` in `benchmarks/parallel_bursts.py` for that
control with a native solver.

## What runs where

| Stage | Rust CPU | CubeCL |
| --- | --- | --- |
| Local covariance and optional flattening | Rayon | Metal or CUDA |
| Weighted EVD, phase and closure diagnostics | Rust | Metal or CUDA |
| EMI and Fisher bounds | Double-precision factorization | GPU through 48 dates, CPU for larger systems and rejected pivots |
| GLRT, KS, strongest PS, compression | Rust | Rust CPU |
| Spatial similarity | Rayon | Metal or CUDA for supported neighborhoods |
| Eligible stitched interferograms | Rust conjugate product | Rust CPU |
| Gaussian interferogram correlation | Rayon | Rust CPU |
| Clustered uncertainty factors | Double-precision spectral solve | Same Rust CPU solve |
| Optional L1 or L2 inversion and velocity | Rayon | Rust CPU |
| Raster products, segment plans, unwrapping | Dolphin workflow | Dolphin workflow |

The solver uses the existing weighted EVD convention and the shifted
inverse iteration for EMI. Rejecting a small GPU pivot retries that pixel
with the CPU factorization. Failure of the magnitude factorization selects
EVD. Disconnected phase gauges have no finite Fisher bound. The sampling
calculation checks estimator agreement, spectral separation and convergence,
and excludes PS substitutions. Workflow factor files retain the same layout
for Sarlet and the existing downstream analysis.

The production iterations in this experiment keep Dolphin's stopping rule
of at most 49 updates and a vector change tolerance of `1e-5`. Very similar
answers can still be far from the converged eigenvector. To check large
solver differences on an unflattened block, add `--diagnose` to
`benchmarks/phase_link_core.py --compare ref.npz`. It reports the two
errors against a direct solution and also repeats the iteration in double
precision. See the [convergence example](dolphin-core-benchmarks.md#do-the-iterations-converge).

## Verify an installation

To check an output directory after timing, run
`python benchmarks/verify_products.py "$OUT/products"`. It reads each
TIFF band and mask one storage block at a time. On failure, the JSON
identifies the file and, when available, its band and the zero-based
block row and column. The command exits with a nonzero status for a
failed read or an empty inventory. For numerical agreement between runs,
use `benchmarks/compare_workflows.py` as described in the
[benchmark report](dolphin-core-benchmarks.md#reproducing-the-measurements).

From the repository root, run the comparison tests in a Dolphin test
environment with the wheel installed.

```sh
python -m pytest tests/test_dolphin_core.py tests/test_phase_tiles.py
DOLPHIN_TEST_GPU=1 JAX_PLATFORMS=cpu python -m pytest tests/test_dolphin_core.py
cd core
cargo test --release --locked
cargo test --release --locked --no-default-features
```

For further details see `core/README.md` in the source tree. The Rust
examples include a synthetic ramp (`core/examples/link.rs`) and a real
complex64 input with GLRT and uncertainty (`core/examples/observed.rs`).
`core/examples/standalone.py` runs with only NumPy and the wheel.
