# Numerical checks

[Benchmark summary](dolphin-core-benchmarks.md) · [Backend guide](dolphin-core.md)

The largest effects occur when a change in a wrapped phase, input mask or neighbor choice [shifts an unwrap cycle](#whirlwind-cycle-differences).

The reference for product comparisons is JAX CPU. Comparisons use matching
file inventories, CRS, transform, shape, band count and units. Complex data
are compared using the wrapped difference on the common, nonzero, finite
footprint. Masks are counted separately. A compressed SLC comparison uses
band one. Phase-factor comparisons include all bands. Threshold counts
and maxima use every valid sample even when percentiles are subsampled.

## From linked phase to displacement

Each row compares CubeCL to JAX CPU. The native runs use Rust inversion. The
JAX controls keep JAX inversion. Shared GLRT uses JAX CPU neighbor selection on
both sides. Errors are absolute. A p99 near zero can coexist with a large local
error, particularly after unwrapping.

| Scene | Phase p99 (µrad) | Disp. p99 (µm) | Max (mm) | Over 1 mm | Max rate (mm/yr) | Over 1 mm/yr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 EVD | 0.07 | 0.063 | 0.0021 | 0 | 0.0011 | 0 |
| NISAR, 22 EMI | 1.91 | 0.091 | 0.0033 | 0 | 0.0010 | 0 |
| NISAR, 22 L2 | 0.07 | 0.061 | 0.0021 | 0 | 0.0011 | 0 |
| NISAR, 22 3 members | 0.12 | 0.216 | 0.0032 | 0 | 0.0019 | 0 |
| NISAR, 22 30 members | 0.12 | 0.216 | 0.0032 | 0 | 0.0019 | 0 |
| Palos Verdes, 45 EVD | 0.08 | 0.170 | 0.4698 | 0 | 1.3258 | 1 |
| Palos Verdes, 45 EMI | 54.87 | 0.207 | 15.5299 | 62 | 57.8865 | 2 |
| Palos Verdes, 45 L2 | 0.08 | 0.104 | 16.9742 | 1,062 | 9.3991 | 63 |
| Palos Verdes, 45 3 members | 0.10 | 0.253 | 0.0008 | 0 | 0.0024 | 0 |
| Palos Verdes, 45 30 members | 0.10 | 0.253 | 0.0008 | 0 | 0.0024 | 0 |
| Tule, 434 EVD | 0.12 | 1.579 | 28.0307 | 13,751 | 2.2902 | 17 |
| Tule, 434 shared GLRT | 0.12 | 1.457 | 24.0334 | 2,506 | 2.2902 | 4 |
| Tule, 434 grid | 0.12 | 1.575 | 28.0307 | 13,651 | 2.2902 | 17 |

## Independent check of censored L2 fits

Connected-component labels and masked unwrapped samples determine which edges
survive at each pixel. Even when enough edges remain, a group of dates can have
no path to the reference. The first Rust implementation used an SVD fallback on
the entire rank-deficient design. In a four-date example with only one useful
measurement, a difference of 2 radians, it returned a fitted difference of 4/3
radians. We excluded the affected earlier L2 runs from the workflow comparison.
The phase-linking and L1 paths are independent of this code.

From `ef96a30` the Rust solver uses one temporary reference per disconnected
group, solves for the phase differences and subtracts the mean in each
unanchored group. This gives the minimum-norm fit. It does not recover a
physical offset for disconnected dates. Both backends now give an isolated date
exactly zero, avoiding accidental changes to the zero-nodata mask.

We independently reconstructed each run's own design and spatial reference from
the two VRTs and the study YAML. For each unique support pattern we used NumPy
double-precision least squares and compared raw stored displacement values,
including zeros. The Disconnected column counts pixels with enough usable edges
but incomplete rank. Nonzero counts isolated dates with a nonzero coefficient.
The next two columns count samples beyond each tolerance. The units of the last
column are millimeters. Both uses the two-component mask. GDAL uses the
original scalar mask. CubeCL uses Rust for the inversion.

| Scene | Run | Linker | Samples | Disconnected | Nonzero | > 1 µm | > 1 mm | Max (mm) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | Before · both | JAX | 322,812 | 0 | 0 | 0 | 0 | 0.0003360 |
| NISAR, 22 | Before · both | Rust | 322,812 | 0 | 0 | 0 | 0 | 0.0000142 |
| NISAR, 22 | Before · both | CubeCL | 322,812 | 0 | 0 | 0 | 0 | 0.0000142 |
| NISAR, 22 | Fixed · both | JAX | 322,812 | 0 | 0 | 0 | 0 | 0.0003360 |
| NISAR, 22 | Fixed · both | Rust | 322,812 | 0 | 0 | 0 | 0 | 0.0000142 |
| NISAR, 22 | Fixed · both | CubeCL | 322,812 | 0 | 0 | 0 | 0 | 0.0000142 |
| NISAR, 22 | Fixed · GDAL | JAX | 322,812 | 0 | 0 | 0 | 0 | 0.0003360 |
| NISAR, 22 | Fixed · GDAL | Rust | 322,812 | 0 | 0 | 0 | 0 | 0.0000142 |
| NISAR, 22 | Fixed · GDAL | CubeCL | 322,812 | 0 | 0 | 0 | 0 | 0.0000142 |
| NISAR, 22 | Same inputs · GDAL | JAX + Rust L2 | 322,812 | 0 | 0 | 0 | 0 | 0.0000142 |
| Palos Verdes, 45 | Before · both | JAX | 2,080,364 | 26,445 | 8,508 | 0 | 0 | 0.0008055 |
| Palos Verdes, 45 | Before · both | Rust | 2,080,364 | 26,445 | 10,211 | 132,872 | 333 | 3.8290437 |
| Palos Verdes, 45 | Before · both | CubeCL | 2,080,364 | 26,445 | 10,206 | 132,894 | 333 | 3.8290437 |
| Palos Verdes, 45 | Fixed · both | JAX | 2,080,364 | 26,445 | 0 | 0 | 0 | 0.0004877 |
| Palos Verdes, 45 | Fixed · both | Rust | 2,080,364 | 26,445 | 0 | 0 | 0 | 0.0000172 |
| Palos Verdes, 45 | Fixed · both | CubeCL | 2,080,364 | 26,445 | 0 | 0 | 0 | 0.0000165 |
| Palos Verdes, 45 | Fixed · GDAL | JAX | 2,080,364 | 26,447 | 0 | 0 | 0 | 0.0004877 |
| Palos Verdes, 45 | Fixed · GDAL | Rust | 2,080,364 | 26,447 | 0 | 0 | 0 | 0.0000172 |
| Palos Verdes, 45 | Fixed · GDAL | CubeCL | 2,080,364 | 26,447 | 0 | 0 | 0 | 0.0000165 |
| Palos Verdes, 45 | Same inputs · GDAL | JAX + Rust L2 | 2,080,364 | 26,447 | 0 | 0 | 0 | 0.0000165 |

This second check compares each corrected run to JAX CPU with the same mask
policy. The same-pairs control keeps JAX phase linking and changes just the
inversion and velocity solver. We verified exact unwrapped inputs in that
control. Mask counts refer to displacement. The error columns use 1 mm and 1
mm/year, including the maxima in the same units. This comparison includes any
earlier changes in unwrapping and labels when using a different linker.

| Scene | Mask | Candidate | Masks | Disp. > 1 | Rate > 1 | Max disp. | Max rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | Both | Rust | 0 | 0 | 0 | 0.002073 | 0.001265 |
| NISAR, 22 | Both | CubeCL | 0 | 0 | 0 | 0.002140 | 0.001132 |
| NISAR, 22 | GDAL | Rust | 0 | 0 | 0 | 0.002073 | 0.001265 |
| NISAR, 22 | GDAL | CubeCL | 0 | 0 | 0 | 0.002140 | 0.001132 |
| NISAR, 22 | GDAL · same pairs | JAX + Rust L2 | 0 | 0 | 0 | 0.000335 | 0.000350 |
| Palos Verdes, 45 | Both | Rust | 0 | 21 | 1 | 9.595525 | 23.434877 |
| Palos Verdes, 45 | Both | CubeCL | 5 | 1,062 | 63 | 16.974172 | 9.399056 |
| Palos Verdes, 45 | GDAL | Rust | 0 | 21 | 1 | 9.595525 | 23.434877 |
| Palos Verdes, 45 | GDAL | CubeCL | 5 | 1,062 | 63 | 16.974172 | 9.399056 |
| Palos Verdes, 45 | GDAL · same pairs | JAX + Rust L2 | 0 | 0 | 0 | 0.000488 | 0.000805 |

See [all independent checks](dolphin-core-data/l2-audit.csv) and [backend
comparisons](dolphin-core-data/quality.csv). Use `benchmarks/verify_l2.py` to
repeat this check on a small unsegmented study.

| Uncertainty | Valid factors | Mask changes | Changed factors | Max error (rad) | Changed rate masks |
| --- | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 EMI | 3,044,250 | 0 | 2 | 5.82e-11 | 0 |
| NISAR, 22 3 members | 4,097,250 | 0 | 1 | 1.11e-16 | 0 |
| Palos Verdes, 45 EMI | 5,824,710 | 12,960 | 11 | 1.53e-05 | 32 |
| Palos Verdes, 45 3 members | 7,052,211 | 342 | 3 | 9.31e-10 | 2 |
| Tule, 434 grid | 182,969,424 | 11,457 | 20,842 | 1.58 | 25 |

## Ensemble and jackknife uncertainty

Compare the final ensemble displacement and velocity standard deviations and
the date jackknife velocity standard deviation against JAX CPU. The three sigma
columns give maximum absolute changes in mm or mm/year. The last column counts
changes over 1 mm or 1 mm/year in these three products combined. Count changes
refer to replicate counts at common-valid samples. The mask column includes
count and uncertainty rasters.

| Scene | Members | Phase | Count changes | Mask changes | Ensemble σ mm | Ensemble σ mm/yr | Jackknife σ mm/yr | Over 1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | 3 | Rust | 0 | 0 | 0.0019 | 0.0015 | 0.0015 | 0 |
| NISAR, 22 | 3 | CubeCL | 0 | 0 | 0.0019 | 0.0017 | 0.0013 | 0 |
| NISAR, 22 | 30 | Rust | 0 | 0 | 0.0006 | 0.0002 | 0.0019 | 0 |
| NISAR, 22 | 30 | CubeCL | 0 | 0 | 0.0004 | 0.0003 | 0.0019 | 0 |
| Palos Verdes, 45 | 3 | Rust | 0 | 0 | 8.9611 | 35.4017 | 36.9661 | 313 |
| Palos Verdes, 45 | 3 | CubeCL | 0 | 0 | 8.9611 | 21.9521 | 36.9661 | 264 |
| Palos Verdes, 45 | 30 | Rust | 0 | 0 | 1.2544 | 4.7386 | 23.1818 | 120 |
| Palos Verdes, 45 | 30 | CubeCL | 0 | 0 | 1.3548 | 4.7386 | 25.1321 | 141 |

## Palos Verdes EMI guard

For Palos Verdes EMI the 12,960 differing factor masks correspond to 32 spatial
cells × 45 dates × 9 factors. The existing convergence guard requires agreement
with the double-precision eigenvector to within 1 mrad. We extracted those 32
input windows and reproduced both stored phases and both validity decisions.
JAX CPU accepted 12 cells and CubeCL the other 20. The estimators agreed. Given
the same phase, both guard implementations agreed for all 32. We kept the guard
unchanged. See the [per-cell errors](dolphin-core-data/emi-guard.csv).

## Whirlwind cycle differences

This replay counts common-valid unwrapped pixels differing by more than π
before and after removal of the difference at the shared reference pixel,
separately for each pair. The last columns count how many of the original large
differences the two mixed-input replays reproduced. A pixel can appear in both
columns. We first require the two original replays to reproduce their own saved
unwrapped phases within 10 microradians.

| Case vs JAX CPU | Pairs affected | Mask changes | Before | After | Phase only | Corr. only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| clean-s1-cubecl | 45 / 1584 | 0 | 196 | 196 | 78 | 120 |
| clean-s1-jaxgpu | 40 / 1584 | 0 | 47,848 | 109 | 47,799 | 49 |
| clean-s1-rust | 37 / 1584 | 0 | 191 | 191 | 67 | 126 |
| inherited-s1-cubecl | 16 / 1584 | 0 | 32 | 32 | 23 | 9 |
| inherited-s1-rust | 8 / 1584 | 0 | 27 | 27 | 12 | 15 |
| precision-s1-cubecl | 53 / 1584 | 0 | 47,881 | 173 | 89 | 47,794 |
| precision-s1-rust | 47 / 1584 | 0 | 47,876 | 168 | 78 | 47,800 |
| support-s1-cubecl | 16 / 1584 | 0 | 32 | 32 | 23 | 9 |
| capella-cubecl | 1 / 87 | 0 | 47,366 | 10 | 0 | 47,366 |
| factors-capella-cubecl | 6 / 87 | 1 | 8 | 8 | 4 | 4 |
| factors-capella-jaxgpu | 8 / 87 | 1 | 34 | 34 | 2 | 32 |
| factors-capella-rust | 12 / 87 | 1 | 24 | 24 | 3 | 21 |

For the Palos Verdes EVD pair `20260107_20260110`, 47,366 of 47,376 valid
values moved by an integer cycle. After referencing to row 79 and column 102,
ten pixels retained that difference. Swapping only the correlation raster
reproduced the change. The correlation products differed at 46 pixels. A
separate [filter replay](dolphin-core-data/phase-replay.csv) using SciPy on the
CubeCL phases gave the same cycle differences. Running the Rust filter on the
JAX phases left the cycles unchanged. This is sensitivity to small input
changes. It is a reason to check individual unwrapped pairs and velocity
outliers before using a new backend in production.

See [all replay counts](dolphin-core-data/cycle-summary.csv) and [affected
pairs](dolphin-core-data/cycle-replay.csv). The `clean-s1` rows use the
original study settings. The `support-s1` control selects neighbors using JAX
CPU before linking on CubeCL. The analysis compares phase and correlation
inputs on the same grid. It cannot identify the correct integer ambiguity.

## Where the largest differences occur

For the 434 acquisitions, the merged time series has 433 displacement rasters
and 47,650 common-valid velocity pixels. Each comparison uses JAX CPU for the
reference. The first count below gives distinct spatial locations with a
referenced cycle difference in at least one pair. The next two give distinct
locations with a displacement difference above 1 mm on any date and the total
number of pixel-date samples above that threshold. The last count uses 1 mm per
year.

| Linker | GLRT | L1 | Cycle pixels | Disp. pixels | Disp. samples | Max (mm) | Rate pixels |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| JAX CUDA | JAX CUDA | JAX | 107 | 67 | 10,995 | 28.043 | 12 |
| Rust | Initial Rust | JAX | 184 | 76 | 9,582 | 27.748 | 31 |
| CubeCL | Initial Rust | JAX | 189 | 86 | 11,348 | 24.035 | 35 |
| CubeCL | JAX CPU | JAX | 32 | 16 | 2,506 | 24.035 | 4 |
| Rust | Current Rust | Rust | 165 | 70 | 11,985 | 28.031 | 13 |
| CubeCL | Current Rust | Rust | 170 | 80 | 13,751 | 28.031 | 17 |
| Rust | JAX CPU | Rust | 27 | 6 | 740 | 27.747 | 0 |
| CubeCL | JAX CPU | Rust | 32 | 16 | 2,506 | 24.033 | 4 |

With CubeCL and current Rust selection, 13,741 of the 13,751 displacement
outliers occurred at pixels with a cycle change. The largest difference away
from those pixels was 1.5473 mm.

With CubeCL and shared JAX CPU selection, 2,506 of the 2,506 displacement
outliers occurred at pixels with a cycle change. The largest difference away
from those pixels was 0.1761 mm.

A changed cycle early in a segment can persist over many dates at the same
pixel. Spatial coincidence alone does not identify a cause. The controlled
input swaps above help isolate sensitivity to the correlation raster. See
[distinct-pixel counts](dolphin-core-data/s1-spatial.csv).

## Sensitivity to homogeneous-pixel selection

We replayed GLRT at α = 0.001 on the stored amplitude means and dispersions for
523,713 valid output windows over 11 overlapping segments. These counts include
the same spatial locations on different segments. JAX evaluates a difference of
logarithms. The first Rust version also used single-precision logarithms. The
current Rust comparison avoids cancellation using the algebra in the [backend
guide](dolphin-core.md).

The earlier Rust test differed from JAX CPU on 10 individual neighbor decisions
and agreed with the double-precision score on 6 of them. The current test
differs on 50 decisions. Of these, 50 agree with double precision. All were
within 0.000111 of the χ² cutoff. Here double precision means evaluating the
statistic directly from the stored moments. It does not establish which
selection gives a better displacement estimate. For comparisons against a prior
JAX CPU run, set `shp_backend: jax` and `JAX_PLATFORMS=cpu` to hold support
fixed.

See [current counts by segment](dolphin-core-data/glrt-counts.csv), [current
decisions](dolphin-core-data/glrt-changes.csv), [earlier
decisions](dolphin-core-data/support-replay.csv) and [support timing
probes](dolphin-core-data/glrt-timing.csv).

## Why the uncertainty masks changed

We replayed all 45 changed segment windows in the 434-date JAX CPU and CubeCL
grid comparison with the revised GLRT. The two solvers selected exactly the
same neighbors in all but one window. The [window-level
replay](dolphin-core-data/sampling-replay.csv) recovered both sets of stored
decisions at the original block size, CPU affinity size and host device count.
A smaller replay can tip a borderline float32 iteration across the cutoff.

The sampling model withholds factors when the returned phase differs from the
double-precision spectral solution by more than 1 mrad on any date. The
spectral solution was supported in all 25 changed rate windows. JAX alone
passed the test in 14, CubeCL alone in 11. One such decision affects nine
factor bands per acquisition. Both backends keep the same cutoff.

At row 117, column 176 of the last segment, the GLRT selected 198 neighbors for
JAX CPU and 197 for CubeCL. The worst phase residual relative to each solver's
own spectral target was 1.146 mrad and 0.812 mrad respectively. The factor mask
changed for 78 dates × 9 bands. This explains the extra 702 changed masks over
the earlier run with the initial Rust neighbor test.

All 1,433 changed Fisher masks came from 20 windows with just one accepted
sample. The magnitude matrix is rank one in exact arithmetic. With the existing
diagonal jitter its smallest eigenvalue is about 10⁻⁶. The native
double-precision factorization returned bounds and JAX returned missing values.
A finite result on one sample is weak evidence. Examine support counts before
interpreting these bounds.

## Stitched interferograms

| Input | Backend | Valid | Mask changes | p99 (µrad) | Max (rad) | Over 1 mrad | SHP changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T077 full | Rust | 27,866,064 | 0 | 19.68 | 0.26306 | 750 | 3 |
| T077 full | JAX CUDA | 27,866,064 | 0 | 34.32 | 0.02605 | 447 | 0 |
| T077 full | CubeCL | 27,866,064 | 0 | 24.55 | 0.26306 | 804 | 3 |
| Sydney crops | Rust | 39,600,549 | 0 | 30.17 | 0.21919 | 704 | 27 |
| Sydney crops | JAX CUDA | 39,600,549 | 0 | 57.10 | 0.04939 | 331 | 6 |
| Sydney crops | CubeCL | 39,600,549 | 0 | 37.88 | 0.21919 | 689 | 27 |
| Sydney full | Rust | 525,493,857 | 0 | 78.02 | 2.63489 | 10,675 | 196 |
| Sydney full | JAX CUDA | 525,493,857 | 0 | 98.35 | 1.91121 | 13,371 | 34 |
| Sydney full | CubeCL | 525,493,857 | 0 | 81.20 | 2.63489 | 10,747 | 196 |

SHP changes count differences in stored homogeneous-neighbor counts. A count
can stay fixed when two neighbors swap. The comparison of the large Sydney
mosaic takes every 256th common-valid sample per file for percentiles. It
evaluates mask changes, exceedances and maxima everywhere. Very small errors in
two complex inputs can grow near destructive interference when the mosaic is
resampled.

## Effect of shared changes

These rows compare the demo branch running JAX against the original uncertainty
snapshot running JAX on the same device. The mask column counts changes in the
linked phases, stitched interferograms, displacement and velocity combined. We
check the intermediate unwrapped masks separately below. These runs use the
opt-in two-component test for zero masks. This affects purely imaginary samples
where a scalar nodata test can invalidate them. A dash indicates a run ending
at correlations.

| Input | Backend | Masks in listed products | Changed phases | Changed IFGs | Max disp. (mm) |
| --- | --- | ---: | ---: | ---: | ---: |
| NISAR, 22 | JAX CPU | 0 | 0 | 0 | 1.3021 |
| NISAR, 22 | JAX CUDA | 0 | 0 | 0 | 1.2989 |
| Palos Verdes, 45 | JAX CPU | 0 | 0 | 0 | 14.6988 |
| Palos Verdes, 45 | JAX CUDA | 0 | 0 | 0 | 14.6987 |
| Tule, 434 | JAX CPU | 0 | 0 | 0 | 16.7563 |
| Tule, 434 | JAX CUDA | 0 | 0 | 0 | 12.8256 |
| Sydney crops | JAX CPU | 0 | 0 | 0 | – |
| Sydney crops | JAX CUDA | 0 | 0 | 0 | – |
| Sydney full | JAX CPU | 0 | 0 | 0 | – |
| Sydney full | JAX CUDA | 0 | 0 | 0 | – |
| T077 full | JAX CPU | 609 | 0 | 1825 | – |
| T077 full | JAX CUDA | 607 | 0 | 1819 | – |

## When a zero real component changes the time series

In the JAX-to-JAX checks below, the only change of software is the Dolphin
branch. An interferogram with zero real part and nonzero imaginary part is
still a valid complex signal. GDAL's implicit nodata mask for these inputs can
reject that sample. The two-component runs enable
`unwrap_options.keep_pure_imaginary` on zero-masked complex rasters. A supplied
explicit mask still takes precedence. L1 inserts zero for a masked, referenced
observation, so restoring even one sample can change a fitted time series.

Gained and lost count individual unwrapped pixel-pair observations relative to
the original snapshot. The Pure column counts gains for which the snapshot GDAL
mask rejected a purely imaginary value and **both** interferograms stored that
same complex number. The next three columns count distinct locations with a
mask change, any displacement change above 1 mm, and a velocity change above 1
mm/year. Maxima use mm and mm/year.

| Input | JAX | Gained | Pure | Lost | Locations | Disp. > 1 | Rate > 1 | Max disp. | Max rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | JAX CPU | 13 | 13 | 0 | 13 | 2 | 3 | 1.302 | 1.140 |
| NISAR, 22 | JAX CUDA | 14 | 14 | 0 | 14 | 3 | 4 | 1.299 | 1.138 |
| Palos Verdes, 45 | JAX CPU | 102 | 102 | 0 | 101 | 37 | 24 | 14.699 | 50.438 |
| Palos Verdes, 45 | JAX CUDA | 104 | 104 | 0 | 103 | 38 | 25 | 14.699 | 50.437 |
| Tule, 434 | JAX CPU | 1,528 | 1,528 | 0 | 1,498 | 46 | 4 | 16.756 | 1.811 |
| Tule, 434 | JAX CUDA | 1,531 | 1,531 | 0 | 1,501 | 40 | 4 | 12.826 | 1.815 |
| Sydney crops | JAX CPU | 780 | 780 | 0 | 780 | 35 | 31 | 27.866 | 18.637 |
| Sydney crops | JAX CUDA | 784 | 784 | 0 | 784 | 40 | 36 | 27.866 | 18.637 |
| T077 full | JAX CPU | 609 | 0 | 0 | 609 | 8,235 | 7,243 | 35.996 | 55.045 |
| T077 full | JAX CUDA | 607 | 0 | 0 | 607 | 8,224 | 7,238 | 36.003 | 55.042 |

On the NISAR, Palos Verdes and Tule Pond stacks, every gain satisfied that
quadrature check. We saw no cycle differences on common support. Away from the
mask changes, displacement and rate matched exactly in five of the six runs. On
the 434-date JAX CUDA run the largest remaining differences were 0.0311 mm and
0.00184 mm/year, rounded up. For example, the Palos Verdes JAX CPU workflow
gained 102 observations at 101 locations. All 37 pixels with a displacement
discrepancy above 1 mm and all 24 with a rate difference above 1 mm/year were
in that set.

## Switching both solver and mask

Here we change the masking behavior, solver and inversion together. The
reference is the unmodified JAX snapshot. Each count is a distinct pixel. Mask
and cycle columns count locations affected in at least one unwrapped pair, with
cycles evaluated after spatial referencing. The subset column counts locations
over 1 mm that also had an unwrapped mask change. These events may coincide
with other differences at the same pixel. For the effect of changing backends
with masking held fixed, see the [same-branch
comparison](#from-linked-phase-to-displacement).

| Input | Original | Native | Valid rates | Masks | Cycles | Disp. > 1 | Subset | Rate > 1 | Max disp. (mm) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | JAX CPU | Rust | 15,375 | 13 | 0 | 2 | 2 | 3 | 1.302 |
| NISAR, 22 | JAX CPU | CubeCL | 15,375 | 13 | 0 | 2 | 2 | 3 | 1.302 |
| NISAR, 22 | JAX CUDA | CubeCL | 15,375 | 14 | 0 | 3 | 3 | 4 | 1.305 |
| Palos Verdes, 45 | JAX CPU | Rust | 47,375 | 101 | 0 | 37 | 37 | 24 | 14.699 |
| Palos Verdes, 45 | JAX CPU | CubeCL | 47,375 | 101 | 10 | 37 | 37 | 25 | 14.699 |
| Palos Verdes, 45 | JAX CUDA | CubeCL | 47,375 | 103 | 10 | 38 | 38 | 26 | 14.699 |
| Tule, 434 | JAX CPU | Rust | 47,650 | 1,498 | 165 | 115 | 47 | 17 | 28.031 |
| Tule, 434 | JAX CPU | CubeCL | 47,650 | 1,498 | 170 | 124 | 48 | 21 | 28.031 |
| Tule, 434 | JAX CPU | CubeCL + JAX CPU GLRT | 47,650 | 1,498 | 32 | 61 | 47 | 8 | 24.033 |
| Tule, 434 | JAX CUDA | CubeCL | 47,650 | 1,501 | 200 | 132 | 45 | 29 | 19.821 |
| Sydney crops | JAX CPU | Rust | 573,920 | 781 | 17 | 38 | 35 | 34 | 27.866 |
| Sydney crops | JAX CPU | CubeCL | 573,920 | 781 | 12 | 37 | 35 | 33 | 27.866 |
| Sydney crops | JAX CUDA | CubeCL | 573,920 | 789 | 22 | 46 | 40 | 42 | 27.866 |
| T077 full | JAX CPU | Rust | 403,855 | 609 | 12,033 | 8,278 | 222 | 7,279 | 35.996 |
| T077 full | JAX CPU | CubeCL | 403,855 | 609 | 12,139 | 8,363 | 222 | 7,360 | 35.996 |
| T077 full | JAX CUDA | CubeCL | 403,855 | 607 | 12,246 | 8,448 | 223 | 7,426 | 35.981 |

See the [mask replay](dolphin-core-data/mask-replay.csv) for dates, reference
pixels, mask changes, cycle counts and errors away from mask changes. Run
`benchmarks/unwrap_cycles.py` on the original and candidate products with
`--spatial --audit-masks --reference-pixel ROW COL`. Use the same reference on
both runs.

## Before resampling on T077

For T077 the relevant samples occur in the input mosaic **before** bilinear
resampling, so the preceding check on the stored interferograms alone misses
them. We reconstructed all 69 mosaics from the three VRTs per pair. On the same
complex array, the scalar GDAL mask rejected every purely imaginary sample.
Repeating the translation with that mask reproduced the snapshot. Requiring
both components to be zero reproduced the opt-in results. Both reconstructions
used the original output grid and GeoTIFF options.

| JAX | Pairs | Pure inputs | Changed neighbors | Cycle pixels | Disp. > 1 mm | Scalar misses | Two-component misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JAX CPU | 69 | 609 | 1,825 | 11,986 | 8,235 | 0 | 0 |
| JAX CUDA | 69 | 607 | 1,819 | 11,953 | 8,224 | 0 | 0 |

The neighbors column counts changed complex outputs on common valid support.
Cycles count locations with at least one changed cycle after spatial
referencing. The final columns count mismatched complex output samples against
the corresponding saved product. See the [resampling
checks](dolphin-core-data/resample-masks.csv).

## Replaying the original mask with the new default

The workflow defaults to the same GDAL nodata behavior as the snapshot. We
repeated these comparisons without an override in a fresh work directory. The
reference is the original snapshot on the device shown. All counts are distinct
pixels, and thresholds are 1 mm in displacement on any date or 1 mm/year in
velocity. See [default mask comparisons](dolphin-core-data/default-masks.csv).

| Input | Original | Candidate | Valid rates | Masks | Cycles | Disp. > 1 | Rate > 1 | Max disp. (mm) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | JAX CPU | CubeCL | 15,375 | 0 | 0 | 0 | 0 | 0.0021 |
| NISAR, 22 | JAX CPU | JAX CPU | 15,375 | 0 | 0 | 0 | 0 | 0.0000 |
| NISAR, 22 | JAX CPU | Rust | 15,375 | 0 | 0 | 0 | 0 | 0.0021 |
| NISAR, 22 | JAX CUDA | CubeCL | 15,375 | 1 | 0 | 1 | 1 | 1.2984 |
| NISAR, 22 | JAX CUDA | JAX CUDA | 15,375 | 0 | 0 | 0 | 0 | 0.0000 |
| Tule, 434 | JAX CPU | CubeCL | 47,650 | 22 | 170 | 83 | 17 | 28.0307 |
| Tule, 434 | JAX CPU | JAX CPU | 47,650 | 0 | 0 | 0 | 0 | 0.0000 |
| Tule, 434 | JAX CPU | Rust | 47,650 | 24 | 165 | 72 | 13 | 28.0307 |
| Tule, 434 | JAX CPU | CubeCL + JAX CPU GLRT | 47,650 | 22 | 32 | 19 | 4 | 24.0334 |
| Tule, 434 | JAX CUDA | CubeCL | 47,650 | 45 | 200 | 100 | 25 | 19.8212 |
| Tule, 434 | JAX CUDA | JAX CUDA | 47,650 | 0 | 0 | 0 | 0 | 0.0310 |
| T077 full | JAX CPU | CubeCL | 403,855 | 8 | 178 | 155 | 141 | 26.8148 |
| T077 full | JAX CPU | JAX CPU | 403,855 | 0 | 0 | 0 | 0 | 0.0000 |
| T077 full | JAX CPU | Rust | 403,855 | 6 | 58 | 53 | 45 | 26.8148 |
| T077 full | JAX CPU | CubeCL + JAX CPU GLRT | 403,855 | 8 | 178 | 155 | 141 | 26.8148 |
| T077 full | JAX CUDA | CubeCL | 403,855 | 12 | 361 | 282 | 240 | 27.9143 |
| T077 full | JAX CUDA | JAX CUDA | 403,855 | 0 | 0 | 0 | 0 | 0.0000 |
| Palos Verdes, 45 | JAX CPU | CubeCL | 47,375 | 0 | 10 | 0 | 1 | 0.4698 |
| Palos Verdes, 45 | JAX CPU | JAX CPU | 47,375 | 0 | 0 | 0 | 0 | 0.0000 |
| Palos Verdes, 45 | JAX CPU | Rust | 47,375 | 0 | 0 | 0 | 0 | 0.0007 |
| Palos Verdes, 45 | JAX CUDA | CubeCL | 47,375 | 2 | 10 | 1 | 2 | 2.7813 |
| Palos Verdes, 45 | JAX CUDA | JAX CUDA | 47,375 | 0 | 0 | 0 | 0 | 0.0000 |
| Sydney crops | JAX CPU | CubeCL | 573,920 | 34 | 12 | 6 | 6 | 20.3048 |
| Sydney crops | JAX CPU | JAX CPU | 573,920 | 0 | 0 | 0 | 0 | 0.0000 |
| Sydney crops | JAX CPU | Rust | 573,920 | 26 | 17 | 7 | 7 | 20.3048 |
| Sydney crops | JAX CPU | CubeCL + JAX CPU GLRT | 573,920 | 34 | 8 | 6 | 6 | 20.3048 |
| Sydney crops | JAX CUDA | CubeCL | 573,920 | 42 | 22 | 17 | 17 | 18.6572 |
| Sydney crops | JAX CUDA | JAX CUDA | 573,920 | 0 | 0 | 0 | 0 | 0.0000 |

Separate reruns with `--keep-pure-imaginary` reproduced the earlier
two-component runs across 4 controls and 1,678 GeoTIFFs. All decoded bands and
masks matched. See the [lossless checks](dolphin-core-data/lossless.csv).

## Effect on the Tule Pond crossing estimates

We reran the original crossing analysis using its 434 dates, profiles and five
event times. Pixels need complete histories and minimum temporal coherence of
at least 0.5. Each crossing subtracts the west median from the east median,
with at least five admitted pixels on each side. A zone averages the crossing
contrasts. We reproduced the archived analysis on its original rasters and
verified each reimplementation of the zone series before changing samples.
Admitted pixels matched for all five comparisons.

The reference is JAX CPU with the two-component mask. The table entries give
the largest absolute changes in the **acquisition series / fitted event steps**
in mm. They compare the observed solutions. The number of crossings is in
parentheses. Crossings can reuse pixels. Each entry takes the maximum over the
available dates or five fitted steps, respectively.

| Compared to JAX CPU | Peak (20) | Main section (58) | North (9) | South (9) |
| --- | ---: | ---: | ---: | ---: |
| JAX CPU, snapshot | 0.00849/0.00083 | 0.00750/0.00056 | 0.00340/0.00061 | 0.00729/0.00162 |
| JAX CUDA | 0.00278/0.00046 | 0.00276/0.00036 | 0.10021/0.00295 | 0.00960/0.00152 |
| Rust | 0.00044/0.00003 | 0.00172/0.00010 | 3.00467/1.11713 | 0.00013/0.00004 |
| CubeCL | 0.00044/0.00002 | 0.00171/0.00010 | 3.00467/1.11713 | 0.00013/0.00004 |
| CubeCL + JAX CPU GLRT | 0.00013/0.00001 | 0.00006/0.00001 | 0.00026/0.00013 | 0.00013/0.00004 |

In the north, a single pixel at (25, 29) participates in 4 of the nine
crossings. Its temporal coherence was 0.6226 on both sides. Displacement
differed by over 1 mm on 316 dates, reaching 17.51 mm. Restoring only this
pixel to the JAX CPU series reduced the largest change in the zone series from
3.0047 to 0.0108 mm. The event-step discrepancy fell from 1.1171 to 0.0035 mm.
Sharing JAX CPU neighbor selection brought the largest step change down to
0.000130 mm. See the [crossing
comparisons](dolphin-core-data/tule-influence.csv) and [single-pixel
replacements](dolphin-core-data/tule-swaps.csv).

The affected pixel had unchanged GLRT support. Comparing the two CubeCL runs,
one January 22 to February 3, 2020 interferogram differed there by one
referenced cycle. In this pair 11 complex samples and 273 correlations differed
across the image. Taking only the phasor at (3, 113) from the native run, a
0.194281 rad change, reproduced the extra cycle. Restoring just that phasor
removed the cycle. Both tests held with either correlation raster. No other
single swap did this. At this source location the double-precision GLRT
statistic exceeded the cutoff by 0.0000400. JAX kept the neighbor and the
native test rejected it. See the [individual pair
swaps](dolphin-core-data/tule-pair.csv). This experiment identifies a sensitive
input to Whirlwind. It cannot determine which cycle is correct.

## Missing acquisitions and similarity

When some dates at a pixel are NaN and others are finite, the old Numba CUDA
path could include the pixel in a neighborhood and count it toward a median or
maximum. The new CPU and CUDA paths mask it before the reduction. This also
keeps the caller's input mask intact. We tested the case with partial histories
on both GPUs. To check previous results we read the saved phase stacks entering
similarity and reconstructed the eligibility masks before and after this
change. Repeated runs count separately. A history is one pixel across dates in
a linked stack. See [the individual
audits](dolphin-core-data/similarity-inputs.csv).

| Host | Stacks | Histories | Complex values | Incomplete | Mask changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mac | 10 | 14,400 | 273,600 | 0 | 0 |
| canis | 37 | 4,791,124 | 146,862,188 | 0 | 0 |
| DNN25 | 19 | 50,224,390 | 1,258,558,870 | 0 | 0 |

## Installed wheel replay

We repeated the 25-date GDAL and LZW burst workflows through correlation on the
updated branch. JAX uses the revised Numba mask. Rust and CubeCL use the
installed stable ABI wheel. The original timing column here is the median of
the three preceding demo runs at the same settings. Each replay is one
additional run. Every listed [comparison](dolphin-core-data/lossless.csv)
matched the first of those three trials on all decoded samples, including
nodata and all bands, and all masks.

| Scene | Backend | Prior median (s) | Replay (s) | Replay CPU-s | Files | Samples |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sydney crops | JAX CPU | 85.34 | 86.62 | 434.7 | 292 | 199,089,216 |
| Sydney crops | Rust | 25.91 | 25.59 | 104.5 | 292 | 199,089,216 |
| Sydney crops | JAX CUDA | 59.63 | 60.69 | 218.9 | 292 | 199,089,216 |
| Sydney crops | CubeCL | 20.13 | 21.83 | 70.6 | 292 | 199,089,216 |
| T077 full | JAX CPU | 89.45 | 90.06 | 258.3 | 261 | 173,963,492 |
| T077 full | Rust | 28.18 | 27.61 | 95.1 | 261 | 173,963,492 |
| T077 full | JAX CUDA | 51.03 | 51.58 | 145.1 | 261 | 173,963,492 |
| T077 full | CubeCL | 25.63 | 26.22 | 80.7 | 261 | 173,963,492 |

See [workflow timings](dolphin-core-data/workflows.csv) and
[per-family comparisons](dolphin-core-data/quality.csv). The `1e-3` column
means one milliradian for phases, one millimetre for displacement in metres,
or one millimetre per year for velocity in metres per year. A difference
between two implementations does not establish which estimate is true.
