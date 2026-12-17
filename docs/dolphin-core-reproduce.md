# Reproducing the measurements

[Benchmark summary](dolphin-core-benchmarks.md) · [Backend guide](dolphin-core.md)

Start in the Dolphin checkout with the wheel installed. Set `SLCS` to a
folder of sorted, dated, single-band complex GeoTIFFs. For a quick comparison, run the command below in a Bash shell. Use an
environment with JAX and the native wheel. Set `REFERENCE` to the root of
the Dolphin uncertainty checkout. Use `--jax-cuda` before the double dash
to include JAX on CUDA, or `--cpu-only` to skip GPU runs. Omitting
`--jax-source` compares against JAX on the demo branch.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export RAYON_NUM_THREADS=4
python benchmarks/compare_phase_linking.py \
    --jax-source "$REFERENCE/src" --rounds 4 --report comparison.json -- \
    --slcs "$SLCS" --dates 25 --shape 144 180 --half 5 11 \
    --strides 3 6 --glrt --ps .25 --repeats 5
```

Each process verifies the imported Dolphin source. The first JAX CPU call
supplies the arrays for comparison. The JSON includes input hashes, device,
versions, each synchronized timing and numerical checks. Use a fresh output
name. The S1 example uses the center of each raster.

To collect the same individual runs yourself, save the reference once and use a new
process per solver. Set `JAX_PLATFORMS=cpu` for the CPU comparison. On a
CUDA machine, repeat with `JAX_PLATFORMS=cuda,cpu` and verify `device` in
the resulting JSON. Set `RAYON_NUM_THREADS` to the intended CPU budget.
For a standalone native GLRT add `--shp-backend rust`. Use the same
support method across all runs.

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cpu
args=(--slcs "$SLCS" --dates 25 --shape 144 180 --half 5 11
      --strides 3 6 --glrt --ps .25 --repeats 5)
python benchmarks/phase_link_core.py jax "${args[@]}" --save ref.npz > jax.json
python benchmarks/phase_link_core.py rust "${args[@]}" --compare ref.npz > rust.json
python benchmarks/phase_link_core.py cubecl "${args[@]}" --compare ref.npz --diagnose > gpu.json
python benchmarks/invert_core.py jax --save inv-ref > inv-jax.json
python benchmarks/invert_core.py rust --compare inv-ref > inv-rust.json
```

For a direct numerical reference at every supported non-PS window use
`--check-evd` with unflattened EVD. The following command changes both
controls for the same set of acquisitions and neighbors.

```bash
python benchmarks/phase_link_core.py rust "${args[@]}" --check-evd \
    --evd-max-updates 1000 --evd-tolerance 1e-7 > refined.json
```

`--diagnose` replays finite wrapped phase differences above 1 mrad after
timing. It compares against a double precision eigensolve and a longer
iteration. Use it with EVD or EMI on unflattened blocks.

Use `--lossless` with the workflow comparison to stop on the first
difference in decoded TIFF samples or masks. To keep scanning and report
each affected band, use `--audit-bits`. It returns exit status 1 for a
mismatch and includes zero-based row and column indices for the first
different sample or mask in each band. Compressed file sizes and timestamps
may differ even when both checks pass.

The full case studies use the original uncertainty YAMLs from the December
15 analysis, with input globs resolved relative to the configuration.
`observed_workflow.py` keeps the segment plan and disables replicates
unless counts are supplied. This times the CLI including imports. For the
Sarlet timing with imports outside the timer use the companion checkout's
`scripts/bench_dolphin_core.py`. The comparison command works on either
pair of product directories.

```bash
export NUMPY_MADVISE_HUGEPAGE=0 GDAL_CACHEMAX=192
python benchmarks/observed_workflow.py "$CASE_YAML" run-ref jaxcpu
python benchmarks/observed_workflow.py "$CASE_YAML" run-native cubecl \
    --timeseries-backend rust
python benchmarks/verify_products.py run-native/products --require-checksums --check-ps --check-linked
python benchmarks/compare_workflows.py run-ref/products run-native/products
```

For a small observed study with connected-component masks, an explicit
reference pixel, no external mask and wavelength in the YAML, check the
actual L2 solution independently. This diagnostic reads the full stack
and verifies the VRT band order. It reports differences in millimeters.
An isolated date with a nonzero solution or an error above 1 mm sets a
nonzero exit status.

```bash
python benchmarks/observed_workflow.py "$CASE_YAML" run-l2 rust \
    --method L2 --timeseries-backend rust
OPENBLAS_NUM_THREADS=1 python benchmarks/verify_l2.py run-l2
```

For the 434-date case on canis we use the same S1 YAML for each backend.
This version creates a private cache for each run and includes its cost.
Omit `--cache-ensemble-input` for the streamed control. Choose a fresh
JAX cache directory for each timed invocation.

```bash
export OMP_NUM_THREADS=2 WHIRLWIND_NUM_THREADS=3 RAYON_NUM_THREADS=3
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.5
for backend in cubecl rust jaxcpu
do
    inversion=rust
    if [[ "$backend" = jaxcpu ]]; then inversion=jax; fi
    export JAX_COMPILATION_CACHE_DIR="$PWD/jax-cache-$backend"
    taskset -c 2-19 python benchmarks/observed_workflow.py "$S1_YAML" "study-$backend" "$backend" \
        --timeseries-backend "$inversion" --members 20 --groups 5 --workers 6 --cache-ensemble-input
done
python benchmarks/compare_workflows.py study-jaxcpu/products study-cubecl/products \
    --percentile-step 8
```

For a segmented S1 study with a single ministack per segment, add
`--grid 3 3 --crlb` and run both commands in fresh output folders. Keep
the same JAX platform, thread counts and CPU affinity during the replay.
The following example uses six logical CPUs and three threads per worker.

```bash
export RAYON_NUM_THREADS=3 JAX_PLATFORMS=cpu
taskset -c 10-15 python benchmarks/observed_workflow.py "$S1_YAML" grid-ref jaxcpu --grid 3 3 --crlb
taskset -c 10-15 python benchmarks/observed_workflow.py "$S1_YAML" grid-native cubecl \
    --timeseries-backend rust --grid 3 3 --crlb
taskset -c 10-15 python benchmarks/replay_uncertainty.py \
    grid-ref/products grid-native/products
```

For Sydney use `ARCHIVE` pointing to the local OPERA VV files. The crop
utility creates a new directory and leaves the source products intact.
Set `CUDA_VISIBLE_DEVICES` to one available GPU. Use a separate destination
for every run. On the full archive, `--profile` records process-level JSON
files, with nested intervals reported separately. `--h5-chunks` opts in to
the direct HDF5 reader for compatible stacks.

```bash
python benchmarks/sydney_crops.py "$ARCHIVE" sydney
for backend in jaxcpu jaxgpu rust cubecl
do
    taskset -c 2-9 python benchmarks/parallel_bursts.py "$backend" "crops/$backend" \
        sydney/t147* --threads 2 --workers 4 --dates 25 --stitch --block 384 384
done
ids=(t147_314879_iw1 t147_314879_iw2 t147_314880_iw1 t147_314880_iw2)
taskset -c 2-9 python benchmarks/parallel_bursts.py cubecl full/cubecl "${ids[@]}" \
    --archive "$ARCHIVE" --dates 25 --stitch --block 384 384 --profile
rustc --edition=2024 -O benchmarks/gdal_windows.rs -L "$(gdal-config --prefix)/lib"
python benchmarks/raster_io.py "$VRT" ./gdal_windows --step 384 --repeats 4
```

For the last command `VRT` is a single burst's `slc_stack.vrt`. Ensure both
binaries load the same GDAL. For the parallel scaling check repeat with
`--workers 1`. The T077 command uses the three full HDF5 burst folders,
`--half 3 3 --strides 3 3 --block 512 576` and CPUs 2 through 7. To compare
large mosaics with a bounded percentile sample use
`benchmarks/compare_workflows.py --percentile-step 256`.

On native runs use `--ifg-cache-mib 0` to measure the GDAL VRT path.
For the full workflow with Whirlwind use the corresponding reference pixel
on the stitched output grid. These indices are specific to the Sydney
overlap crops generated above. Use a different point for the full archive.

```bash
for backend in jaxcpu cubecl
do
    taskset -c 2-9 python benchmarks/parallel_bursts.py "$backend" "vel/$backend" \
        sydney/t147* --stitch --block 384 384 --through-velocity 663 521
done
python benchmarks/compare_workflows.py vel/jaxcpu/products vel/cubecl/products
python benchmarks/unwrap_cycles.py vel/jaxcpu/products vel/cubecl/products \
    --reference-pixel 663 521 --spatial
```

For the Mac run, crop the four 480 by 1,056 pixel windows from the same
100 OPERA products. The indices below refer to this smaller mosaic. To compare
to the original JAX CPU results, point `REFERENCE` at the worktree for
`6d125ea`. Use an environment with JAX and Numba available for the snapshot
and for the shared neighbor control. The driver uses the Dolphin module on
`PYTHONPATH`. The shell array assumes Bash.

```bash
python benchmarks/sydney_crops.py "$ARCHIVE" small --small
opts=(small/t147* --dates 25 --stitch --block 384 384 --workers 4 --threads 2
      --through-velocity 93 432 --unwrap-workers 4 --whirlwind-threads 8)
export JAX_PLATFORMS=cpu
export PYTHONPATH="$PWD/src:$PYTHONPATH"
PYTHONPATH="$REFERENCE/src:$PYTHONPATH" python benchmarks/parallel_bursts.py \
    jaxcpu local/original "${opts[@]}"
for backend in jaxcpu rust cubecl
do
    python benchmarks/parallel_bursts.py "$backend" "local/$backend" "${opts[@]}"
done
python benchmarks/parallel_bursts.py cubecl local/shared "${opts[@]}" --shp-backend jax
python benchmarks/replay_glrt.py local/original/products --bursts \
    --candidate local/cubecl/products --control local/shared/products
file=products/unwrapped/20240706_20240718.unw.tif
python benchmarks/unwrap_cycles.py "local/original/$file" "local/shared/$file" \
    --reference-pixel 93 432 --trace-pixel 160 289 --swap-at-query \
    --looks 253 --interp-cutoff .3
```

Use one worker with eight threads or two workers with four threads for
the other allocations. Change only the burst workers and threads, keeping
the same unwrapping concurrency and reference pixel. The swap test reruns
the unwrap after replacing the phase at a single queried pixel. It writes
a JSON diagnostic to standard output and leaves the pair files unchanged.

To trace the Tule Pond cycle change, use the 434-date runs with the same
two-component mask. The first directory uses JAX CPU support and the second
uses native support. The reference and target indices are on the looked grid.

```bash
file=products/observed/segment_0089_0164/unwrapped/20200122_20200203.unw.tif
python benchmarks/unwrap_cycles.py "fixed-support/$file" "native/$file" \
    --reference-pixel 135 70 --trace-pixel 25 29 --looks 253 --interp-cutoff .3
```

For the original four full Sydney bursts, the grid is 2,910 rows by
6,361 columns. Use a fresh destination and the reference below. These
runs use eight logical CPUs, two threads per burst worker and four
unwrapping jobs sharing a separate pool of eight Whirlwind threads.
Reserve space for the unwrapped pairs and time series in addition to
the phase products. The comparison samples percentiles and still checks
all masks, threshold exceedances and extreme differences.

```bash
for backend in cubecl jaxgpu
do
    taskset -c 2-9 python benchmarks/parallel_bursts.py "$backend" "archive/$backend" \
        "${ids[@]}" --archive "$ARCHIVE" --dates 25 --stitch --block 384 384 \
        --workers 4 --threads 2 --through-velocity 905 2850 \
        --unwrap-workers 4 --whirlwind-threads 8
done
python benchmarks/compare_workflows.py archive/jaxgpu/products archive/cubecl/products \
    --percentile-step 256
python benchmarks/unwrap_cycles.py archive/jaxgpu/products archive/cubecl/products \
    --reference-pixel 905 2850 --spatial
```

To isolate the effect of the neighbor test on that same stack, run the
three jobs below in turn. The first two keep the input reader, output
codec and thread budget fixed and let each solver select neighbors. The
third runs CubeCL with JAX CUDA neighbor selection. Use **one** visible
CUDA device for each run. Install both backends in the same environment.
Each output directory must be new.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false GDAL_NUM_THREADS=1 GDAL_CACHEMAX=192
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
options=("${ids[@]}" --archive "$ARCHIVE" --dates 25 --stitch --block 384 384
         --workers 4 --threads 2 --through-velocity 905 2850 --h5-chunks --zstd
         --unwrap-workers 4 --whirlwind-threads 8)
for backend in jaxgpu cubecl
do
    taskset -c 2-9 python benchmarks/parallel_bursts.py "$backend" "repeat/$backend" \
        "${options[@]}"
done
taskset -c 2-9 python benchmarks/parallel_bursts.py cubecl repeat/shared \
    "${options[@]}" --shp-backend jaxgpu
for trial in jaxgpu cubecl shared
do
    python benchmarks/verify_products.py "repeat/$trial/products" \
        --check-linked --check-ps --require-checksums
done
for trial in cubecl shared
do
    python benchmarks/compare_workflows.py repeat/jaxgpu/products "repeat/$trial/products" \
        --percentile-step 257
done
```

Use `jaxcpu`, `rust` and `--shp-backend jax` for the equivalent CPU
experiment. For the full-grid cycle example, pass two unwrapped
`20240108_20240201.unw.tif` files to `unwrap_cycles.py` with
`--reference-pixel 905 2850 --trace-pixel 1427 5127 --swap-at-query`
and `--looks 253 --interp-cutoff .3`. Each swap reruns Whirlwind on the
entire grid. The fixed reference and query belong to this date range
and mosaic.
