# Small Sarlet workflow

[Benchmark summary](dolphin-core-benchmarks.md) · [Backend guide](dolphin-core.md)

The same 25 SLCs go through the Sarlet adapter, PS selection at 0.25, GLRT
at 0.001, weighted EVD, two coherence diagonals, 3 by 3 sampling factors,
69 interferograms, Whirlwind, L1 inversion and velocity. The window is
11 by 23 with strides 3 by 6. Timings start at `run_dolphin` after script
imports and config generation. Each trial uses a fresh interpreter and
directory. Three rounds change the order and allow file cache reuse.

| Phase linking | GLRT | L1 | Trial 1 (s) | Trial 2 (s) | Trial 3 (s) | Median (s) | Gain vs snapshot |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| JAX CPU, snapshot | JAX | JAX | 13.53 | 12.84 | 13.60 | 13.53 | 1.00× |
| JAX CPU | JAX | JAX | 12.27 | 13.31 | 13.97 | 13.31 | 1.02× |
| Rust | Rust | JAX | 5.50 | 4.95 | 5.15 | 5.15 | 2.63× |
| Metal | Rust | JAX | 5.15 | 5.21 | 5.76 | 5.21 | 2.60× |
| Rust | Rust | Rust | 4.45 | 4.64 | 5.25 | 4.64 | 2.91× |
| Metal | Rust | Rust | 4.09 | 4.12 | 4.61 | 4.12 | 3.29× |
| Rust | JAX | Rust | 5.09 | 5.16 | 5.48 | 5.16 | 2.62× |
| Metal | JAX | Rust | 5.29 | 5.19 | 5.01 | 5.19 | 2.61× |

The reference is the Dolphin uncertainty snapshot (`6d125ea`). The second
JAX row includes the shared I/O changes. We also ran separate Rust and
Metal checks with Rust inversion and Rust GLRT where an import hook rejects
JAX, jaxlib, Numba and llvmlite in the parent and workers. Installed package
requirements are unchanged. GLRT selects the neighbors for each output cell.
The last two rows use `shp_backend: jax` with `JAX_PLATFORMS=cpu` to hold
that support fixed.

The first round compares the saved products from each run with the JAX CPU run.
Valid masks agreed across 456 products per comparison. One neighbor decision in
the Rust GLRT changed the support for a looked cell, including 216 of 180,900
valid factor samples. Sharing the JAX CPU support brings the largest
displacement difference down to 0.461 µm. Holding phase linking and GLRT fixed
and switching only the L1 solver changed displacement by at most 3.73e-09 m.

| Run | Changed SHP counts | Changed factors | Max phase (mrad) | Max displacement (µm) | Max velocity (µm/yr) |
| --- | ---: | ---: | ---: | ---: | ---: |
| JAX snapshot | 0 | 0 | 0.000 | 0.000 | 0.000 |
| Rust | 1 | 216 | 66.732 | 294.545 | 185.745 |
| Metal | 1 | 216 | 66.732 | 294.545 | 185.745 |
| Rust with JAX GLRT | 0 | 0 | 0.099 | 0.438 | 0.134 |
| Metal with JAX GLRT | 0 | 0 | 0.104 | 0.461 | 0.110 |

## Propagating phase uncertainty in Sarlet

We passed every supported 25-date factor to Sarlet's
`propagate_phase_uncertainty` using a wavelength of 0.05546576 m. The two
contrasts give the last displacement relative to the first and an annual rate
from a fixed intercept and slope fit on dates 2 through 25. The reference
snapshot had median sampling standard deviations of 0.828 mm and 1.043 mm/year.
These are conditional errors before spatial referencing and unwrapping. They
exclude screen errors and cycle changes.

Exactly one of 804 supported pixels differed for either native solver. Maximum
absolute changes in the standard deviations were 0.00458 mm and 0.00542
mm/year. Their cross-covariance changed by up to 0.00747 mm²/year. Sharing JAX
CPU neighbor selection reproduced all three statistics at every pixel. The two
15-date segments separately matched at all 677 and 747 supported pixels. No
support mask changed. The rate reconstructed from each factor matched the
independently written rate standard deviation within 6.5e-07 mm/year. See
[conditional contrasts](dolphin-core-data/contrasts.csv).

## Replicate and segment checks

Two 15-date segments share five dates. This adds 30 Fisher-bound rasters,
three ensemble members (shared noise, matched amplitude, seed 2638) and
a four-group interleaved date jackknife. There are two workers with two
threads each and a common looked reference pixel at row 24, column 15.
These small replicate counts are for testing the plumbing and file
contracts. They are insufficient to characterize sampling uncertainty.

| Phase linking and L1 | Seconds | Max displacement (µm) | Max ensemble σ (µm) | Max jackknife velocity σ (µm/yr) |
| --- | ---: | ---: | ---: | ---: |
| JAX CPU | 47.45 | – | – | – |
| Rust | 19.40 | 0.452 | 0.266 | 0.311 |
| Metal and Rust | 19.79 | 0.460 | 0.256 | 0.466 |

One run per backend. The last three columns give absolute differences from JAX
CPU. Across 611 rasters per comparison, the masks and 192,240 common-valid
factors matched exactly. Stored Fisher standard deviations differed by at most
0.000977 rad. Ensemble and jackknife counts agreed for all 1,144 velocity
pixels.

## Isolated workflow checks

We tested the default JAX path at `ae32e62` in a process where Python could
not find `dolphin_core`. The Sarlet adapter used JAX CPU for phase linking
and time series. All 562 TIFFs, 763 bands and 1,221,120 decoded samples,
including the masks, matched the original uncertainty snapshot on the
25-date Tule Pond crop. See `column-default-original` in the [strict
comparisons](dolphin-core-data/strict-audits.csv). An explicit request for
the missing extension produced installation instructions.

The [isolated Pixi
environment](dolphin-core.md#try-an-isolated-workflow-without-jax-or-numba) at
`f60c477` builds Dolphin Core from source. Python 3.13 could not find JAX,
jaxlib, Numba or llvmlite. With the Sarlet adapter we repeated two
single-ministack workflows and the segmented Metal study on the Mac. All
13,919,040 decoded samples across 6,131 TIFFs, all bands and stored masks
matched the regular environment. The [installation
checks](dolphin-core-data/native-install.csv) compare the regular environment
with a separate installation of the stable ABI wheel, then that installation
with the Pixi build.

On the same 25-date S1 chip we ran the Dolphin CLI on Rust CPU and CubeCL with
two threads per phase worker, two simultaneous Whirlwind pairs and three shared
Whirlwind threads. The GLRT / EVD / L1 runs use reference pixel (24, 15), one
burst worker, 69 pairs and 24 displacement rasters. The Mac-to-Linux
comparisons hold the backend fixed. The five additional Mac tests use Fisher
bounds, two nearest coherence diagonals and 3 × 3 sampling factors. All of
their stored factors matched between CPU and Metal. Mask counts include the
products selected by `compare_workflows.py`. The last three columns show
maximum absolute differences. See [isolated workflow
data](dolphin-core-data/native-checks.csv).

| Host | Comparison | Support and methods | Nodata | Mask changes | Phase (mrad) | Disp. (µm) | Rate (µm/yr) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Mac | CPU vs GPU | GLRT · EVD · L1 | 0 | 0 | 0.1044 | 0.461 | 0.134 |
| canis | CPU vs GPU | GLRT · EVD · L1 | 0 | 0 | 0.1044 | 0.461 | 0.134 |
| canis | Mac vs Linux CPU | GLRT · EVD · L1 | 0 | 0 | 0.1010 | 0.446 | 0.090 |
| canis | Mac vs Linux GPU | GLRT · EVD · L1 | 0 | 0 | 0.1010 | 0.446 | 0.134 |
| DNN25 | CPU vs GPU | GLRT · EVD · L1 | 0 | 0 | 0.1044 | 0.461 | 0.134 |
| DNN25 | Mac vs Linux CPU | GLRT · EVD · L1 | 0 | 0 | 0.1010 | 0.446 | 0.089 |
| DNN25 | Mac vs Linux GPU | GLRT · EVD · L1 | 0 | 0 | 0.1010 | 0.446 | 0.134 |
| Mac | CPU vs GPU | KS · EVD · L1 | 0 | 0 | 0.1049 | 0.464 | 0.159 |
| Mac | CPU vs GPU | Rectangle · EMI · L2 | 0 | 0 | 0.1054 | 0.577 | 0.210 |
| Mac | CPU vs GPU | GLRT · EMI · L1 | 0 | 0 | 0.1697 | 0.749 | 0.132 |
| Mac | CPU vs GPU | Gaussian · EVD · L2 | 0 | 1 | 0.1028 | 516.552 | 555.143 |
| Mac | CPU vs GPU | Gaussian · EVD · L2 | NaN | 0 | 0.1028 | 0.454 | 0.104 |

**Why one mask changed.** The January 25 to March 2, 2017 interferogram at row
7, column 18 had an unwrapped phase of exactly zero on Rust CPU and −7.62 µrad
on Metal. Both input phasors were valid. Both connected-component labels were
1. Zero is the default missing-phase sentinel in the ordinary workflow, so L2
discarded one valid observation on the CPU side. The maximum rate difference
was 0.555 mm/year. We repeated both solves with [NaN as
nodata](dolphin-core.md#keep-exact-zero-phases) and the difference fell to
0.000104 mm/year. The phase inputs were unchanged. The primary timings keep
each workflow's existing nodata choice.

## Changing the GDAL version

We ran each of the two short Linux studies with three synthetic members, four
jackknife groups, sampling factors and Fisher standard deviations. The
installed CUDA wheel in the regular environment and the source build in the
isolated environment used the same backend and mask. These are within-backend
checks. The [decoded TIFF comparison](dolphin-core-data/isolated-study.csv)
includes intermediate member products and reports every changed band.

| Input | Backend | Files | Samples | Bands changed | Samples changed | Mask changes | Max absolute |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | CubeCL | 3,210 | 149,864,448 | 0 | 0 | 0 | 0 |
| NISAR, 22 | Rust | 3,210 | 149,864,448 | 0 | 0 | 0 | 0 |
| Palos Verdes, 45 | CubeCL | 3,770 | 249,004,032 | 483 | 11,425,871 | 0 | 0.001953 |
| Palos Verdes, 45 | Rust | 3,770 | 249,004,032 | 483 | 11,425,887 | 0 | 0.001953 |

The two NISAR runs on each backend matched exactly. The [Palos Verdes
differences](dolphin-core-data/half-bands.csv) were confined to CRLB, temporal
coherence, closure-phase coherence and the minimum coherence image used for
reference selection. Linked phases, interferograms, unwrapped data,
displacement, velocity and ensemble and jackknife summaries all matched. The
maximum absolute change was 0.001953125 rad in the stored Fisher standard
deviation and 0.00048828125 in coherence.

We took the same unrounded float32 coherence arrays from the first observed
CubeCL segment on each host and rewrote them using `GDAL CreateCopy` with
`NBITS=16` in each environment. The last four columns count differing pixels
against truncation toward zero, rounding to nearest, the regular environment's
saved TIFF and the isolated TIFF. GDAL 3.10.3 reproduced truncation and both
newer builds reproduced rounding on these samples. All three reproduced their
own stored outputs. See [round-trip checks and input
hashes](dolphin-core-data/half-steps.csv).

| Input | GDAL | Field | Samples | Truncated | Nearest | Regular | Isolated |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | 3.13.3 | temporal_coherence | 16,384 | 7,603 | 0 | 0 | 0 |
| NISAR, 22 | 3.13.3 | closure_phase_coh | 16,384 | 7,702 | 0 | 0 | 0 |
| NISAR, 22 | 3.12.4 | temporal_coherence | 16,384 | 7,603 | 0 | 0 | 0 |
| NISAR, 22 | 3.12.4 | closure_phase_coh | 16,384 | 7,702 | 0 | 0 | 0 |
| Palos Verdes, 45 | 3.10.3 | temporal_coherence | 49,152 | 0 | 23,689 | 0 | 23,689 |
| Palos Verdes, 45 | 3.10.3 | closure_phase_coh | 49,152 | 0 | 23,793 | 0 | 23,793 |
| Palos Verdes, 45 | 3.12.4 | temporal_coherence | 49,152 | 23,689 | 0 | 23,689 | 0 |
| Palos Verdes, 45 | 3.12.4 | closure_phase_coh | 49,152 | 23,793 | 0 | 23,793 | 0 |

## Rerunning with the snapshot mask

We repeated the three process rounds after restoring the GDAL mask by default
and after removing the redundant Whirlwind I/O. Each column gives median
seconds from a separate series, with new runs of the snapshot in each series.
These are checks under variable system load. Use the [alternating pair
measurements](dolphin-core-io.md#removing-duplicate-reads-around-whirlwind) to isolate the I/O
change.

| Run | Earlier demo | Default mask | Single write |
| --- | ---: | ---: | ---: |
| Snapshot | 13.53 | 14.55 | 15.86 |
| JAX CPU | 13.31 | 15.94 | 13.11 |
| Rust | 4.64 | 4.91 | 4.40 |
| Metal and Rust | 4.12 | 4.40 | 4.94 |

In the first round of these checks, applying the original mask to all eight
configurations gave the same product values and masks as the earlier ordinary
25-date workflow. In the segmented replicate comparison four unwrapped mask
samples changed with the mask convention. The single-write change itself
reproduced the previous default across all 4,496 ordinary and 15,021 replicate
TIFFs, including both bands of compressed SLCs, uncertainty products and
explicit masks. The default JAX replay also matched the snapshot bit for bit on
this chip. The single-write replicate runs took 52.39 s for JAX CPU, 18.33 s
for Rust and 19.92 s for Metal. Across both native comparisons with JAX CPU,
the maximum difference in the ensemble displacement standard deviations was
0.266 µm. The maximum difference in jackknife velocity standard deviations was
0.466 µm/year.

## With the demo wheels and default mask

We timed the same 25-date study in four more rounds. Each backend ran once at
each position in the order. To see the cost of a fresh Python process, compare
the duration of the workflow call with the whole command, including imports,
argument parsing, configuration and checks on the output files. CPU seconds and
peak RSS (MiB) come from the system time utility for the command. These are
medians on a shared Mac. Every run used its own output directory. The native
paths include Rust GLRT and L1. See the [per-run
measurements](dolphin-core-data/sarlet-cli.csv).

| Backend | Workflow s | CLI s | CPU-s | Mean cores | RSS MiB | Workflow gain | CLI gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JAX CPU snapshot | 15.54 | 20.24 | 16.07 | 0.79 | 1,049.15 | 1.00× | 1.00× |
| JAX CPU demo | 14.76 | 19.30 | 15.25 | 0.79 | 1,036.65 | 1.05× | 1.05× |
| Rust CPU | 3.68 | 8.21 | 8.18 | 1.02 | 411.98 | 4.22× | 2.47× |
| CubeCL Metal | 4.61 | 9.91 | 8.60 | 0.87 | 424.45 | 3.37× | 2.04× |

Within each backend, 8,992 TIFFs and 19,537,920 decoded samples from all 16
runs were identical to the prior run using the same nodata mask.

## Isolating the inversion

These Mac CPU tests use synthetic noisy phases with sparse cycle slips and
three forward neighbors. The timings include the solve and both residual
products. L1 sums absolute residuals. L2 sums squared residuals and applies
observation weights where supplied. Weighted runs drop some edges and vary the
weights by pixel. Each time is the median of five warm calls. The last columns
give absolute phase differences. See [inversion trials and residual
errors](dolphin-core-data/inversion.csv).

| Method | Dates | Pixels | JAX (ms) | Rust (ms) | Gain | p99 (µrad) | Max (µrad) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| L1 | 22 | 64 × 128 | 67.78 | 7.55 | 8.97× | 4.89 | 9.06 |
| L1 | 25 | 128 × 128 | 154.25 | 17.73 | 8.70× | 6.20 | 15.26 |
| L1 | 45 | 160 × 192 | 598.17 | 67.07 | 8.92× | 14.07 | 34.33 |
| L1 | 78 | 254 × 181 | 2,526.27 | 158.84 | 15.90× | 31.23 | 108.72 |
| L2 | 22 | 64 × 128 | 1.86 | 0.94 | 1.99× | 4.77 | 13.35 |
| L2 | 25 | 128 × 128 | 3.15 | 3.00 | 1.05× | 8.11 | 18.12 |
| L2 | 45 | 160 × 192 | 9.48 | 8.12 | 1.17× | 12.16 | 30.52 |
| L2 | 78 | 254 × 181 | 40.47 | 18.21 | 2.22× | 41.96 | 103.00 |
| Weighted L2 | 22 | 32 × 24 | 11.39 | 0.66 | 17.26× | 10.01 | 21.93 |
| Weighted L2 | 25 | 32 × 24 | 13.98 | 0.82 | 17.03× | 13.35 | 28.61 |
| Weighted L2 | 45 | 32 × 24 | 64.72 | 2.61 | 24.82× | 17.53 | 60.08 |
| Weighted L2 | 78 | 32 × 24 | 131.47 | 6.04 | 21.78× | 36.24 | 66.76 |

On the observed 25-date chip, holding Rust phase linking fixed, a run through
velocity took 7.93 s with ordinary JAX L2 and 5.11 s with Rust L2. The maximum
displacement difference was 3.73 nm. The Metal phase and Rust L2 run took 5.21
s and differed by at most 0.461 µm. Each is one run. The main studies below use
L1.

Two independent fixes in the demo branch honor connected-component masks in
ordinary L2 and preserve input edge order when building inversion rasters. We
compared the date pairs recorded during stitching with [band order in 244 saved
VRT stacks](dolphin-core-data/edge-order.csv) across the three hosts. All
16,917 edges were already aligned in these runs.
