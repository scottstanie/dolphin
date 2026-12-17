# Setups

[Benchmark summary](dolphin-core-benchmarks.md) · [Backend guide](dolphin-core.md)

The benchmark code and machine names below identify which experiments can be compared directly.

* Apple M1 Pro, 8 CPU cores and Metal. The input is a 144 by 180 pixel crop
  of 25 real Sentinel-1 acquisitions at Tule Pond, July 2016 to May 2017.
  The date, row, column order is the same on all machines.
* canis, AMD Threadripper 3960X and RTX A4500, JAX 0.11.1. The case studies
  are the 22-date New Zealand NISAR HH stack and the Sentinel-1 Tule Pond
  time series from T042-088917-IW3. The separate multi-burst case uses
  three T077 bursts.
* DNN25, Intel i9-10940X and Quadro RTX 5000, JAX 0.9.0. The Palos Verdes
  Capella stack has 45 dates. The multi-burst case uses the four Sydney
  T147 neighbors in IW1 and IW2 at burst IDs 314879 and 314880 on the
  same 25 dates from January 8 to October 22, 2024.

The code snapshots identify the stages of the experiment. The CSV trial
names are provided for checking the measurements. Where several revisions
implemented the same experiment, the main tables use the latest completed
comparison.

| Snapshot | Use in the experiment | CSV trial or run |
| --- | --- | --- |
| `6d125ea` | Original uncertainty branch including work in progress | original, originalFull, originalVelocity |
| `d74248f` | Initial native workflow and GDAL controls | clean, full, native, factors, grid |
| `41eff76` | Shared PS pass with direct HDF5 reads and initial 30-member study | wave, segmented |
| `06655f0` | Revised GLRT and controls with JAX CPU support | precision, stable, inherited, strict-grid |
| `c7c9587` | CUDA tile optimization, CPU filter and phase-tile cache | kit, block7 |
| `80b0d76` | Adjacent HDF5 chunk reuse and phase diagnostics | current, reuse |
| `d5a42ee` | Stitched workflow through Whirlwind and velocity | velocity, velocityShared |
| `3600b68` | CPython stable ABI wheel with the same Rust kernels | release, throughFull |
| `de005f1` | Incomplete acquisition mask for Numba similarity | release, throughFull |
| `107b8be` | Concurrent pairs and a shared Whirlwind pool | throughFull |
| `583230e` | Benchmark process monitoring by stage | velocity, release, throughFull |
| `5330201` | Mask changes and spatial comparisons against the snapshot | mask-replay, migration |
| `c4bae1a` | Replay single phasor swaps | tule-pair |
| `3706b51` | Restore the original scalar nodata mask by default | modes, replayDefault, replayShared, replayQuadrature |
| `5a687ed` | Apply the mask on first write from Whirlwind | ww |
| `3ae8f79` | Report all bands in an exact pixel check | strict-audits |
| `bc86eff` | Share observed inputs across ensemble workers | cache1, tule-cached, tule-pass |
| `b79bbb0` | Preserve individual draws when simulating members together | cache2 |
| `b589e66` | Arm SIMD and vectorized CPU closure calculation | vector |
| `ce15f22` | Measure CPU time and verify exact phase outputs | vector-blocks, vector-gains |
| `695cb9c` | Decode all TIFF bands and masks after timing | readback |
| `ef96a30` | Correct the solution of disconnected L2 networks | graphL2, graphDefaultL2, graphSharedL2 |
| `870b1ef` | Audit each stored L2 solution against a dense solve | l2-audit |
| `aa99d3f` | Check complex compressed samples and their paired NaN sentinel | compressed-readback |
| `c29a407` | Group matrix columns in eights during CPU phase linking | panel-blocks, panel-gains, panel |
| `45d0516` | Align inline PS tiles to the processing step and check writes | aligned, ps-readback |
| `b787fdd` | Identify a damaged HDF5 payload from the original batch | input-chunks, input-readback |
| `e59b9cf` | Propagate reader failures and publish the PS mask last | checked |
| `5f924e7` | Wake idle writers at shutdown | worker-close, worker-waits |
| `6d1a252` | Propagate stack and velocity write errors | stripes |
| `30d7b38` | Assemble complete compressed SLC tiles and verify both bands | stripes, stripe4ChunksFull, stripe4GdalFull |
| `ad62e72` | Reuse covariance for flattening and optimize sparse stacks | fast-blocks |
| `812d7c9` | Make power iteration configurable and check the direct solution | fast, fast-gains, evd-convergence, sydney-refined |
| `eab2ccd` | Identify a high-error phase and inspect the eigengap | evd-detail |
| `d27c50a` | Vectorize GLRT and stack projection and overlap HDF5 decoding with a single worker thread | slices, host-loops, tile-pipeline |
| `57a5088` | Use fixed references for cycle checks | evd-cycles |
| `284c8f4` | Evaluate phase and dispersion only at selected scatterers | persistent-scatterers |
| `bcd2229` | Vectorize validity checks on the input stack | current-blocks |
| `3846dc4` | Share a covariance window on Metal for short stacks | current-blocks, metal-short-stacks, circles |
| `443a183` | Provide one command for the rotating comparison | compare_phase_linking.py |
| `953d82a` | Store pre-write checksums and verify both bands after the run | delayed-verification, proof |
| `16d5a8c` | Retain creation handles and write complete tile rows for linked phases | phase-stripes, one-burst-io, packed |
| `c8df2c5` | Crop the four small overlapping Sydney bursts | mac-burst-inputs |
| `59f9b61` | Replay neighbor selection on four separate grids | mac-spatial-glrt |
| `3060e21` | Swap one queried interferogram pixel and rerun the unwrap | mac-spatial-swaps |
| `ff43ddb` | Retain a decoded HDF5 column at the read boundary | column |
| `ae32e62` | Detect blank blocks before computing PS statistics | column, mac-spatial |
| `2d7dc0c` | Identify damaged packed phases after a later read | linked-integrity, linked-inspection |
| `c2302d1` | Recompute an ambiguous zero projection angle in double precision | projection-boundary |
| `499ca32` | Include the spatial reference in the cycle comparison | full-replays, prior, through-velocity replay |
| `f8a764e` | Select JAX CUDA neighbors with a native solver in the burst benchmark | full-neighbors, parallel_bursts.py |
| `9ac715f` | Measure complete factor coverage and changes in pixel validity | factor-coverage |
| `45f2aeb` | Batch weighted samples and use a Hermitian differential for EVD | factor-timing, release-blocks, release-gains, python-phase |
| `914bd99` | Reject nonfinite or oversized normalized interferograms | interferogram snapshots and recovery |
| `953981b` | Call Rasterio directly from Whirlwind and add Python 3.15 | geospatial-python |
| `49af562` | Test a four-burst synthetic velocity ramp | simulate_bursts.py |

The checked timings include the changes in `e59b9cf` up to a final adjustment
that clears traceback locals after a failed read. This adjustment affects the
error path only. The independent canis replay uses that same checked build.

The versions above refer to Dolphin. The Mac adapter uses Sarlet
`9dc206f` based on the uncertainty snapshot `a81c315`. Sarlet commit
`d3a382a` adds the displacement and rate covariance check outside the timer.
Sarlet `02aada1` exposes both mask choices in its demo. Commit `72cc036`
adds optional shared simulation input. Sarlet `0aa1ad0` accepts the two
EVD stopping controls in the demonstration driver. Sarlet `812acd4`
reads a fixed reference from the workflow configuration.

The original snapshot uses GDAL's scalar nodata mask. Runs of the demo
before `3706b51` used the two-component mask. The demo now uses the
original mask by default. To reproduce the earlier demo trials, pass
`--keep-pure-imaginary` to the study or burst driver on **both** solvers.
The `keep_pure_imaginary` column in the workflow and burst CSVs identifies
the policy. We [isolated the effect of this change](dolphin-core-accuracy.md#when-a-zero-real-component-changes-the-time-series)
and [repeated comparisons with the original mask](dolphin-core-accuracy.md#replaying-the-original-mask-with-the-new-default).

## Python installations

For standalone use, choose standard CPython 3.11 through 3.15. We checked all
20 exported functions and a synthetic phase example for 36 [wheel and Python
combinations](dolphin-core-data/wheel-checks.csv). The extra Python 3.10 check
covers the binary minimum. We did not test free-threaded builds. The main
geospatial benchmarks ran on Python 3.13.

Using the public native block API, we ran the same 25-date Tule chip on CPython
3.11 through 3.15 with NumPy and the wheel. We checked 15 arrays including Rust
GLRT support, persistent-scatterer masks, linked phase and 3 by 3 sampling
factors. Against Python 3.13 on each host and backend, 24 of 24 [other
interpreter runs](dolphin-core-data/python-phase.csv) matched every bit. We ran
this check without GDAL, JAX, Numba or SciPy.

At `953981b` we changed the Whirlwind adapter to read and write with Rasterio
directly. In the optional `py315` Pixi environment we used CPython 3.15.3,
NumPy 2.5.5, GDAL 3.13.4, Rasterio 1.5.2 and Whirlwind 0.10.0. We verified that
`snaphu`, JAX and Numba were absent. Each [workflow
comparison](dolphin-core-data/geospatial-python.csv) used the same backend with
the 3.13 environment at `45f2aeb` as control. They compare different geospatial
library versions as well as Python.

All 8 runs matched. Together they covered 18,296 TIFFs and 326,435,136 decoded
samples. We compared the grid, data types, mask flags, nodata, units, offsets,
scales, every stored sample and every pixel mask. The checks do not require
identical compressed bytes. The 25-date Tule runs use the Sarlet adapter on the
Mac and the one-burst workflow on Linux. Replicate studies include three
ensemble members and four date jackknife groups.

| Host | Input | Run | Backends | TIFFs | Samples | Changed | Masks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mac | Tule | single | 2 | 1,124 | 2,442,240 | 0 | 0 |
| Mac | Tule | replicates | 2 | 10,014 | 22,953,600 | 0 | 0 |
| canis | Tule | single | 2 | 738 | 1,310,400 | 0 | 0 |
| canis | NISAR | replicates | 2 | 6,420 | 299,728,896 | 0 | 0 |

On the Mac we also isolated the adapter change by keeping the 3.13 environment
fixed. All four CPU and Metal runs matched the old reader in all 11,138 TIFFs.
These are compatibility checks and do not enter the timing distributions.
