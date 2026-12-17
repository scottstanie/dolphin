# Parallel spatial bursts

[Benchmark summary](dolphin-core-benchmarks.md) · [Backend guide](dolphin-core.md)

Use the [four-CPU comparison](#four-bursts-on-four-logical-cpus) to compare CPU work and [the full Sydney grid](#full-sydney-archive-through-velocity) to see how much time remains in unwrapping.

The first set of timings covers a fresh Dolphin CLI invocation through
stitching 69 interferograms and correlations. It stops before unwrapping
and inversion. It includes imports, compilation, PS, support selection,
phase linking, compression, similarity and all file I/O. Each process has
two threads for Rayon or Numba. On Linux the shared CPU set contains eight
logical CPUs for Sydney and six for T077. There is one shared GPU per run.
JAX upfront GPU preallocation is disabled. We select 25 common acquisition
dates by burst, rejecting duplicates. We tested both the full Sydney bursts
and georeferenced crops in their overlap area. The T077 input is a three-burst
set. The serial controls use the same CPU set with one burst worker.

## Four bursts on four logical CPUs

We ran the four complete Sydney bursts for 25 dates on DNN25. Four burst
processes shared one GPU and four logical CPUs. These runs end after stitching.
They include writing and the immediate PS and compressed SLC checks. Both paths
use the new branch and the same input reader and output codec within each row.
The JAX path uses JAX CUDA and the native path uses CubeCL CUDA with the
phase-tile cache. CPU-s is the sum over the sampled process tree. Dividing it
by wall time gives the average number of busy logical CPUs.

| I/O | JAX s | CubeCL s | Gain | JAX CPU-s | CubeCL CPU-s | CPU saved | JAX cores | CubeCL cores |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GDAL + LZW | 562.4 | 290.8 | 1.93× | 1,920.2 | 982.6 | 49% | 3.41 | 3.38 |
| Direct HDF5 + ZSTD | 442.5 | 204.5 | 2.16× | 1,492.2 | 673.9 | 55% | 3.37 | 3.30 |

The native path saved CPU seconds mostly by finishing sooner. Average CPU
occupancy during the job was similar. Each timing here is one run. The two rows
use the same 25 dates, mask convention and number of workers. The [full
protocol](#full-sydney-runs-with-checks-during-writing) includes the checks at
eight CPUs and the [same-code scaling runs](#holding-four-cpus-fixed) vary the
number of simultaneous burst processes.

| Input | I/O | Backend | Runs | Wall (s) | CPU (s) | Mean cores | Peak RSS (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sydney crops | Snapshot | JAX CPU | 1 | 95.12 | 462.7 | 4.86 | 8.56 |
| Sydney crops | Snapshot | JAX CUDA | 1 | 67.17 | 246.6 | 3.67 | 7.69 |
| Sydney crops | GDAL + LZW | JAX CPU | 3 | 85.34 | 429.6 | 5.06 | 9.36 |
| Sydney crops | GDAL + LZW | Rust | 3 | 25.91 | 108.0 | 4.17 | 2.57 |
| Sydney crops | GDAL + LZW | JAX CUDA | 3 | 59.63 | 214.1 | 3.60 | 8.91 |
| Sydney crops | GDAL + LZW | CubeCL | 3 | 20.13 | 64.4 | 3.21 | 3.42 |
| Sydney crops | GDAL + ZSTD | JAX CUDA | 3 | 59.59 | 214.5 | 3.60 | 9.16 |
| Sydney crops | GDAL + ZSTD | CubeCL | 3 | 19.02 | 67.5 | 3.49 | 4.36 |
| T077 full | Snapshot | JAX CPU | 1 | 113.18 | 308.6 | 2.73 | 7.95 |
| T077 full | Snapshot | JAX CUDA | 1 | 72.87 | 193.6 | 2.66 | 8.61 |
| T077 full | GDAL + LZW | JAX CPU | 3 | 89.45 | 257.5 | 2.88 | 8.95 |
| T077 full | GDAL + LZW | Rust | 3 | 28.18 | 94.4 | 3.37 | 5.38 |
| T077 full | GDAL + LZW | JAX CUDA | 3 | 51.03 | 144.9 | 2.84 | 9.28 |
| T077 full | GDAL + LZW | CubeCL | 3 | 25.63 | 79.5 | 3.10 | 6.56 |
| T077 full | Chunks + ZSTD | JAX CUDA | 3 | 41.40 | 109.6 | 2.64 | 7.76 |
| T077 full | Chunks + ZSTD | CubeCL | 3 | 21.23 | 64.2 | 3.02 | 5.51 |
| Sydney full | Snapshot | JAX CPU | 1 | 1,638.51 | 7,762.5 | 4.74 | 11.68 |
| Sydney full | Snapshot | JAX CUDA | 1 | 1,206.04 | 4,717.3 | 3.91 | 10.88 |
| Sydney full | GDAL + LZW | JAX CPU | 1 | 1,016.32 | 5,178.2 | 5.10 | 14.00 |
| Sydney full | GDAL + LZW | Rust | 1 | 303.35 | 1,724.1 | 5.68 | 6.87 |
| Sydney full | GDAL + LZW | JAX CUDA | 1 | 454.39 | 2,056.9 | 4.53 | 12.29 |
| Sydney full | GDAL + LZW | CubeCL | 1 | 220.22 | 1,039.0 | 4.72 | 9.20 |
| Sydney full | Chunks + ZSTD | JAX CUDA | 1 | 389.09 | 1,697.1 | 4.36 | 10.42 |
| Sydney full | Chunks + ZSTD | CubeCL | 1 | 289.43 | 1,140.9 | 3.94 | 6.65 |

Each column shows its own median. CPU time includes sampled descendants
including fork servers. An average of 3 cores means 3 CPU-seconds per elapsed
second across all workers. The snapshot uses the original GDAL and LZW
settings. The ZSTD runs use level 1. Chunks means direct HDF5 reads. Full
Sydney rows read 100 OPERA HDF5 datasets of 5,361–5,391 rows and 19,956–20,652
columns, about 87 GB of complex samples before masking. The crop controls read
1,536 × 2,304 pixels per image.

## What parallelism saved

| Input | Backend | One worker (s) | All workers (s) | Gain |
| --- | --- | ---: | ---: | ---: |
| Sydney crops | JAX CUDA | 98.86 | 59.63 | 1.66× |
| Sydney crops | CubeCL | 32.39 | 20.13 | 1.61× |
| T077 full | JAX CUDA | 85.45 | 51.03 | 1.67× |
| T077 full | CubeCL | 42.86 | 25.63 | 1.67× |

The following changes use JAX CUDA with the same input and compression as the
denominator. Negative values mean the CubeCL run used less of that resource. A
job can use less total CPU time and still demand more cores while running.

| Input | I/O | Speed ratio | Wall time | CPU time | Mean cores | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sydney crops | Default | 2.96× | -66.3% | -69.9% | -10.9% | -61.6% |
| Sydney crops | ZSTD | 3.13× | -68.1% | -68.5% | -3.1% | -52.4% |
| Sydney full | Default | 2.06× | -51.5% | -49.5% | +4.2% | -25.1% |
| Sydney full | ZSTD | 1.34× | -25.6% | -32.8% | -9.6% | -36.2% |
| T077 full | Default | 1.99× | -49.8% | -45.2% | +9.2% | -29.3% |
| T077 full | ZSTD | 1.95× | -48.7% | -41.5% | +14.6% | -29.0% |

## Four bursts on four or eight logical CPUs

Both runs start four simultaneous workers sharing one GPU when enabled, using
GDAL and LZW. We changed the process affinity set from four to eight logical
CPUs and the thread budget from one to two per worker. This tests a practical
resource budget. The two changes are coupled. The gain column divides the
four-CPU time by the eight-CPU time.

| Input | Backend | Runs on 4 | 4 CPUs (s) | 8 CPUs (s) | Gain | CPU-s on 4 | CPU-s on 8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sydney crops | JAX CPU | 3 | 122.58 | 85.34 | 1.44× | 420.9 | 429.6 |
| Sydney crops | Rust | 3 | 35.94 | 25.91 | 1.39× | 103.9 | 108.0 |
| Sydney crops | JAX CUDA | 3 | 69.93 | 59.63 | 1.17× | 209.1 | 214.1 |
| Sydney crops | CubeCL | 3 | 21.90 | 20.13 | 1.09× | 59.4 | 64.4 |
| Sydney full | JAX CUDA | 1 | 602.26 | 454.39 | 1.33× | 1,952.6 | 2,056.9 |
| Sydney full | CubeCL | 1 | 336.42 | 220.22 | 1.53× | 1,097.2 | 1,039.0 |

Sydney crops on four logical CPUs had a JAX CUDA to CubeCL time ratio of 3.19×.
The change in CPU-seconds was -71.6%. On eight logical CPUs the corresponding
time ratio was 2.96×.

Sydney full on four logical CPUs had a JAX CUDA to CubeCL time ratio of 1.79×.
The change in CPU-seconds was -43.8%. On eight logical CPUs the corresponding
time ratio was 2.06×.

## Full Sydney runs with checks during writing

These DNN25 runs use the `c29a407` wheel on four burst processes sharing one
Quadro RTX 5000. Each process has one thread on four logical CPUs and two on
eight. PS indicates the revised inline PS writer when active. PS and SLC also
includes the compressed SLC writer in `30d7b38`. GDAL uses the default LZW
output. Direct reads use HDF5 chunks and ZSTD level 1. The timings include any
checks inside the workflow and end after stitching and correlation.

| Checks | I/O | CPUs | JAX CUDA s | CubeCL s | Gain | JAX CPU-s | CubeCL CPU-s | CPU change | JAX cores | CubeCL cores |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PS | GDAL + LZW | 4 | 548.4 | 283.9 | 1.93× | 1,865.2 | 962.9 | -48.4% | 3.40 | 3.39 |
| PS and SLC | GDAL + LZW | 4 | 562.4 | 290.8 | 1.93× | 1,920.2 | 982.6 | -48.8% | 3.41 | 3.38 |
| PS and SLC | Direct + ZSTD | 4 | 442.5 | 204.5 | 2.16× | 1,492.2 | 673.9 | -54.8% | 3.37 | 3.30 |

Only pairs where both solvers independently matched their eight-CPU GDAL
controls appear here. Each [control
comparison](dolphin-core-data/control-inputs.csv) covers every mask and all
6,521,587,005 decoded samples across 300 TIFFs, including full-resolution
rasters. We ran these comparisons separately from the timer. A single timing
per configuration can include contention with other jobs.

For the first four-CPU GDAL pair, the average number of busy cores stayed close
to 3.4. Finishing 264 seconds sooner saved 902 CPU-seconds. This leaves more
CPU time for other bursts over the whole run, with similar demand while both
methods are active.

## Repeating all four Sydney bursts on canis

We copied the same 100 OPERA files to a private memory-backed directory on
canis, checked the file digests and independently decoded all 675,600 VV
chunks. Both inputs and outputs used tmpfs. Each run had four logical CPUs, one
thread per burst, and one RTX A4500 when applicable. These timings exclude the
copy. Compare backends within a row. Hardware, concurrent load and storage
differ from DNN25.

| Device | I/O | JAX s | Native s | Gain | JAX CPU-s | Native CPU-s | CPU change | JAX cores | Native cores |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Revised · GDAL + LZW | 1,152.7 | 340.2 | 3.39× | 4,041.8 | 1,154.9 | -71.4% | 3.51 | 3.39 |
| CPU | Revised · Direct + ZSTD | 1,073.8 | 274.3 | 3.92× | 3,582.0 | 899.4 | -74.9% | 3.34 | 3.28 |

The [canis replays](dolphin-core-data/sydney-replicas.csv) identify the earlier
checked writer and the revised one at `812d7c9`. Native means Rayon on CPU and
CubeCL on CUDA. For each backend the two I/O paths must agree across all 300
TIFFs before their times enter this table. See [replay
checks](dolphin-core-data/replica-audits.csv).

On canis, CubeCL took 297.03 seconds with GDAL and LZW and 179.05 seconds with
direct HDF5 and ZSTD. That is 1.66× with both changes. The same four bursts and
25 dates ran from tmpfs on four logical CPUs. Every decoded sample and mask
matched. See the [separate burst and stitching
timers](dolphin-core-data/sydney-replicas.csv).

We excluded the original JAX CUDA replay on canis from the exact comparison.
The two I/O paths matched in the 100 linked phases, 69 interferograms, every
mask and all remaining bands except three closure-coherence rasters. These
three had 4,662,328 changed values. The largest absolute difference was
0.00048828. The differing outputs are recorded in the [band
comparisons](dolphin-core-data/strict-audits.csv).

We [replayed two affected blocks](dolphin-core-data/closure-replica.csv) in
eight new processes each, including two trials per block with XLA GPU
autotuning disabled. Each process used both readers in alternating order and
repeated the first. For each block the input, phase and closure digests were
identical across all 24 calls. One block matched the GDAL workflow and the
other matched the direct workflow. The discrepancy in the original full JAX
runs remains unexplained.

The earlier checked Rust CPU trial failed on band two of a compressed SLC for
burst 314880 IW1. Six rows of a 256-pixel tile starting at (1536, 8192)
contained zeros on the direct read and ZSTD path. The GDAL and LZW path
retained the dispersion values. The [window
audit](dolphin-core-data/sydney-auxiliary-band.csv) found the same six rows
present in all six other trials. These data were in memory on canis. The error
also occurred on DNN25 with the earlier writer. Both results are excluded from
the paired timings. The subsequent writer assembles complete tile rows and
checks both bands on readback.

With the revised writer, CubeCL, JAX CPU, Rust passed [full
comparisons](dolphin-core-data/replica-audits.csv) across storage paths on
canis. Each comparison covers 300 TIFFs with 304 bands, including the four
dispersion bands. We also repeated the individual [decode
checks](dolphin-core-data/readback.csv).

## Same stack and solver on different hosts

We used the 100 verified Sydney inputs from DNN25 on canis, where the files
were stored in memory. The comparisons below are for GDAL with LZW through
stitching. For each solver we matched the two hosts by product path and band,
checked the grids and metadata, and hashed all data and mask bits
independently. For bands with a different digest we compared the decoded
samples directly. These are portability tests across different processors,
software versions and CPU budgets. They do not isolate one hardware change.

| Backend | Product | Valid on both | Changed | Mask changes | Above 0.001 | Max. abs. |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CubeCL | Linked phases | 199,074,725 | 248,935 | 0 | 0 | 0.000172633 |
| CubeCL | Interferograms | 525,483,269 | 397,135 | 4 | 0 | 0.000241279 |
| CubeCL | Compressed SLC | 179,896,320 | 6,679,403 | 0 | 1,036 | 0.00727569 |
| CubeCL | Correlation | 525,493,857 | 3,950 | 0 | 0 | 0.000488281 |
| JAX CUDA | Linked phases | 199,074,725 | 34,656,127 | 0 | 12,662 | 0.425973 |
| JAX CUDA | Interferograms | 525,481,993 | 141,578,567 | 2,648 | 36,259 | 0.425993 |
| JAX CUDA | Compressed SLC | 179,896,320 | 132,515,550 | 0 | 17,868,522 | 117.487 |
| JAX CUDA | Correlation | 525,493,857 | 6,290,064 | 0 | 543 | 0.00500488 |
| Rust | Linked phases | 199,074,724 | 248,778 | 0 | 0 | 0.000136479 |
| Rust | Interferograms | 525,483,278 | 396,347 | 5 | 0 | 0.000241279 |
| Rust | Compressed SLC | 179,896,319 | 6,679,192 | 0 | 1,051 | 0.0103181 |
| Rust | Correlation | 525,493,857 | 3,818 | 0 | 0 | 0.000488281 |
| JAX CPU | Linked phases | 199,074,725 | 14,193,682 | 0 | 217 | 0.120142 |
| JAX CPU | Interferograms | 525,483,017 | 47,741,366 | 542 | 663 | 0.120147 |
| JAX CPU | Compressed SLC | 179,896,320 | 117,599,319 | 0 | 904,395 | 9.60852 |
| JAX CPU | Correlation | 525,493,857 | 1,811,566 | 0 | 80 | 0.00146484 |

Changed counts are exact bit changes among common valid samples at the same
precision. The maximum is the absolute complex difference for SLCs and
interferograms, and the absolute scalar difference for correlation. An
unnormalized SLC amplitude has different units from a linked phasor. DNN25
reports 71 half-precision rasters as float32. Canis reports those as float16.
Before comparing these, we verified round-trip representability in float16 on
DNN25. See [decoded types](dolphin-core-data/sydney-decoded.csv), [all
families](dolphin-core-data/sydney-host-summary.csv) and [all 304 bands per
solver](dolphin-core-data/sydney-host-bands.csv).

CubeCL matched all linked-phase masks. Four interferogram masks changed, one
sample each. At all four positions the real part was exactly zero on one host
and nonzero on the other, while the imaginary magnitude was close to one. We
located the same value on the corresponding burst grid before interpolation.
See [the original phase pairs and grid
coordinates](dolphin-core-data/sydney-host-traces.csv).

We ran the unwrapping mask calculation on all 69 saved CubeCL interferograms.
With `keep_pure_imaginary: true`, all 69 masks agreed between hosts, including
525,493,857 valid samples. This recovered 10,585 samples on DNN25 and 10,587 on
canis. This particular test changes the mask calculation on stored rasters and
leaves both the original stitching and the subsequent unwrapping untested under
that change. See [all mask digests](dolphin-core-data/sydney-host-masks.csv).

The same test on JAX CUDA accounts for all 2,648 differences in the stitched
masks. Keeping both components restored 10,554 samples on DNN25 and 10,526 on
canis. Across all 69 pairs the new masks matched between hosts, with
525,493,857 valid samples each. Changing the mask policy leaves the differences
in complex values in place.

On Rust the GDAL mask differed at 5 interferogram samples between machines.
Including pure imaginary data restored 10,576 samples on DNN25 and 10,577 on
canis. The 69 masks then agreed byte for byte.

On JAX CPU the GDAL mask differed at 542 interferogram samples between
machines. Including pure imaginary data restored 10,545 samples on DNN25 and
10,593 on canis. The 69 masks then agreed byte for byte.

### Why a few linked phases disagree

For each Sydney burst we picked the linked date and location with the largest
valid cross-host difference for JAX CUDA. We replayed that whole processing
block on each host. The two readers produced identical SLC samples. Between
hosts, the SLCs, mean, variance, PS mask, data mask and JAX neighbor selection
all matched byte for byte. On each card JAX CUDA with its default precision
reproduced every stored phase in the four blocks after rounding to 12 mantissa
bits.

For the following check, all six solvers used that same neighbor selection. We
compared the unit phasors before storage rounding. The maximum is the largest
absolute complex difference over the four blocks. A threshold of 0.001 is
approximately one milliradian for a unit phasor. These blocks deliberately
contain outliers.

| Solver on both hosts | Values | Above 0.001 | Maximum |
| --- | ---: | ---: | ---: |
| JAX CUDA, default | 819,200 | 98 | 0.425982 |
| JAX CUDA, high | 819,200 | 98 | 0.425982 |
| JAX CUDA, highest | 819,200 | 16 | 0.213642 |
| JAX CPU | 819,200 | 4 | 0.120168 |
| Rust CPU | 819,200 | 0 | 5.49528e-07 |
| CubeCL CUDA | 819,200 | 0 | 5.49528e-07 |

The highest JAX precision reduced the disagreement. The stopping rule
contributed a second source of sensitivity. We rebuilt each weighted coherence
matrix from its selected neighbors in complex128. Using a direct Hermitian
eigensolve as the numerical reference, we compared the double-precision power
iteration at the normal stopping point and after 1,000 updates without early
stopping. Amplitudes below are components of the normalized eigenvector, before
extracting the angle. No selected pixel was a persistent scatterer.

| Burst | Date | Updates | Last change | Amplitude | Direct amplitude | Error (rad) | At 1,000 (rad) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 314879_iw1 | 20240425 | 49 | 0.0154 | 3.26e-06 | 0.0755 | 1.3206 | 2.68e-07 |
| 314879_iw2 | 20240201 | 41 | 9.98e-06 | 4.52e-05 | 4.94e-05 | 0.1202 | 8.91e-12 |
| 314880_iw1 | 20240401 | 49 | 0.00985 | 4.57e-05 | 0.0809 | 1.6282 | 5.22e-12 |
| 314880_iw2 | 20240320 | 49 | 0.00147 | 1.32e-05 | 0.0026 | 1.6235 | 1.47e-13 |

In the first row, the estimated amplitude for that date was about 0.0000033
when the solver reached its update limit. A tiny complex perturbation can then
rotate the reported phase substantially. The second row stopped early. The
overall vector had stabilized to within the default tolerance, while the phase
of a small component was still changing. Raising the iteration limit alone
leaves that case unchanged. The direct solve tests numerical convergence. It
does not determine the true physical phase.

See the [individual solver replays](dolphin-core-data/sydney-precision.csv),
[paired comparisons](dolphin-core-data/sydney-precision-pairs.csv) and
[iteration histories](dolphin-core-data/sydney-iterations.csv).

### Changing the stopping rule on the same four Sydney targets

The default EVD solve uses at most 49 updates. It stops when the Euclidean
change of the unit vector reaches 1e-5. We replayed the same blocks on each
machine with three additional settings. Each entry is the largest absolute
phase error in radians against the direct complex128 solve at the four selected
samples. The columns give the update limit and tolerance. Zero tolerance
permits an early stop only for a stationary vector. Values depend on the
arithmetic used for the covariance matrix as well as the iteration.

| Host | Backend | 49, 1e-5 | 1,000, 1e-5 | 1,000, 1e-7 | 1,000, 0 |
| --- | --- | ---: | ---: | ---: | ---: |
| canis | JAX CUDA | 1.72087 | 0.0947382 | 0.000476648 | 0.000931257 |
| canis | Rust CPU | 1.62851 | 0.120119 | 0.000762627 | 1.71986e-05 |
| canis | CubeCL | 1.62901 | 0.120223 | 0.000862081 | 9.94164e-05 |
| DNN25 | JAX CUDA | 1.646 | 0.120499 | 0.00128144 | 0.000233271 |
| DNN25 | Rust CPU | 1.62851 | 0.120119 | 0.000762627 | 1.71986e-05 |
| DNN25 | CubeCL | 1.62901 | 0.120223 | 0.000862081 | 9.94164e-05 |

The [96 measurements](dolphin-core-data/sydney-refined.csv) include changes
across all linked phases in these selected blocks. Every default replay
reproduced the prior phase hash, and changing the stopping rule preserved every
mask. These locations were selected for disagreement between machines. The
independent [whole-block check](dolphin-core-phase.md#how-many-phase-estimates-converge) uses every
supported date outside the phase reference.

## Cache control for the whole burst job

These controls use CubeCL with default GDAL input and LZW output. A single run
with the phase-tile cache disabled is compared with the median of three runs
using the 1 GiB limit. The isolated stitching replay below provides a paired
check.

| Input | Off (s) | On (s) | CPU-s off | CPU-s on |
| --- | ---: | ---: | ---: | ---: |
| Sydney crops | 21.98 | 20.13 | 68.8 | 64.4 |
| T077 full | 28.30 | 25.63 | 84.3 | 79.5 |

## Through velocity on the stitched grid

Each run below repeats the burst processing and adds Whirlwind, L1 inversion
and velocity. Whirlwind processes the 69 pairs one at a time with two threads,
interpolation and a 0.3 cutoff. All runs use GDAL input and LZW output. We use
one reference pixel per scene, selected once from the first JAX CPU control.
Take the minimum correlation across the 69 pairs at each pixel. Maximize its 7
× 7 local mean, counting invalid and out-of-bounds values as zero. This gives
zero-based row and column (663, 521) on the Sydney overlap crops and (122, 28)
on T077. Each entry is one fresh invocation.

| Input | Version | Backend | Wall (s) | CPU (s) | Mean cores | Peak RSS (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Sydney crops | Snapshot | JAX CPU | 290.49 | 807.8 | 2.78 | 8.46 |
| Sydney crops | Snapshot | JAX CUDA | 250.95 | 487.0 | 1.94 | 7.84 |
| Sydney crops | Default | JAX CPU | 276.27 | 751.6 | 2.72 | 9.59 |
| Sydney crops | Default | Rust | 196.95 | 334.0 | 1.70 | 2.65 |
| Sydney crops | Default | JAX CUDA | 241.70 | 447.7 | 1.85 | 9.16 |
| Sydney crops | Default | CubeCL | 191.61 | 292.6 | 1.53 | 3.54 |
| Sydney crops | JAX CPU GLRT | CubeCL | 188.35 | 291.6 | 1.55 | 4.86 |
| T077 full | Snapshot | JAX CPU | 200.50 | 453.0 | 2.26 | 7.75 |
| T077 full | Snapshot | JAX CUDA | 169.63 | 348.6 | 2.05 | 8.61 |
| T077 full | Default | JAX CPU | 180.38 | 405.8 | 2.25 | 8.66 |
| T077 full | Default | Rust | 110.56 | 211.8 | 1.92 | 5.54 |
| T077 full | Default | JAX CUDA | 150.03 | 302.4 | 2.02 | 9.04 |
| T077 full | Default | CubeCL | 107.94 | 198.2 | 1.84 | 7.22 |
| T077 full | JAX CPU GLRT | CubeCL | 107.41 | 199.5 | 1.86 | 7.49 |

Sydney crops on the demo branch sped up by 1.40× from JAX CPU to Rust, with
-55.6% CPU time. Switching from JAX CUDA to CubeCL gave 1.26× through velocity
and -34.7% CPU time. The corresponding GPU speedup through stitching was 2.96×.

T077 full on the demo branch sped up by 1.63× from JAX CPU to Rust, with -47.8%
CPU time. Switching from JAX CUDA to CubeCL gave 1.39× through velocity and
-34.5% CPU time. The corresponding GPU speedup through stitching was 1.99×.

These comparisons use the demo branch's JAX CPU control. Cycle, displacement
and rate counts are distinct pixel locations after spatial referencing. The
displacement threshold is 1 mm on any of 24 dates. The rate threshold is 1 mm
per year. Maxima are in mm and mm per year on the common valid support. Mask
changes count individual pixel-date differences for displacement and pixels for
rate. The [spatial audit](dolphin-core-data/burst-spatial.csv) also counts
repeated differences at the same pixel.

| Input | Candidate | Valid rates | Cycle pixels | Disp. > 1 | Rate > 1 | Max disp. | Max rate | Masks D / V |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T077 full | CubeCL | 403,855 | 154 | 127 | 116 | 26.223 | 33.586 | 0 / 0 |
| T077 full | JAX CUDA | 403,855 | 205 | 148 | 118 | 27.914 | 31.828 | 0 / 0 |
| T077 full | Rust | 403,855 | 48 | 42 | 35 | 26.223 | 20.873 | 0 / 0 |
| T077 full | CubeCL + JAX CPU GLRT | 403,855 | 154 | 127 | 116 | 26.223 | 33.586 | 0 / 0 |
| Sydney crops | CubeCL | 573,920 | 12 | 2 | 2 | 20.305 | 24.783 | 0 / 0 |
| Sydney crops | JAX CUDA | 573,920 | 22 | 8 | 8 | 20.305 | 24.783 | 0 / 0 |
| Sydney crops | Rust | 573,920 | 17 | 3 | 3 | 20.305 | 24.783 | 0 / 0 |
| Sydney crops | CubeCL + JAX CPU GLRT | 573,920 | 8 | 2 | 2 | 20.305 | 24.783 | 0 / 0 |

## Full Sydney archive through velocity

This comparison runs the 100 original HDF5 datasets through the final velocity
fit. We used the same eight logical CPUs as the through-stitching controls. The
snapshot and default runs use the original nodata mask. Both denotes the
two-component mask. The standard input and output settings are GDAL and LZW.
After stitching, four Whirlwind pairs can run concurrently with one shared
eight-thread pool. Two individual pair probes on two CPUs took 75 and 80
seconds. The stitched grid has 2,910 rows and 6,361 columns. Applying the same
reference selection procedure across all 69 pilot JAX CPU correlations selected
row 905, column 2850. The minimum pair correlation there was 0.9404.

| Version | Backend | Wall (s) | CPU (s) | Mean cores | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Snapshot | JAX CUDA | 3,137.3 | 14,025.3 | 4.47 | 11.71 |
| Default | Rust | 2,007.5 | 9,714.5 | 4.84 | 6.89 |
| Default | JAX CUDA | 2,166.2 | 10,255.0 | 4.73 | 11.87 |
| Default | CubeCL | 1,886.7 | 8,948.5 | 4.74 | 9.39 |
| Direct I/O | JAX CUDA | 1,980.0 | 9,139.7 | 4.62 | 9.59 |
| Direct I/O | CubeCL | 1,918.7 | 9,027.8 | 4.71 | 8.02 |
| Both | JAX CUDA | 2,043.5 | 9,486.9 | 4.64 | 12.17 |
| Both | CubeCL | 1,750.4 | 8,298.4 | 4.74 | 8.71 |

Two-component mask on GPU gave a full-workflow speedup of 1.17× from JAX CUDA
to CubeCL. Total CPU time changed by -12.5% and mean CPU use by +2.1%.

Default mask on GPU gave a full-workflow speedup of 1.15× from JAX CUDA to
CubeCL. Total CPU time changed by -12.7% and mean CPU use by +0.2%.

Default mask with direct I/O on GPU gave a full-workflow speedup of 1.03× from
JAX CUDA to CubeCL. Total CPU time changed by -1.2% and mean CPU use by +1.9%.

Going directly from the original JAX CUDA workflow to the current CubeCL
workflow with GDAL masks gave **1.66×** overall, with a -36.2% change in total
CPU time.

Each count is a distinct pixel location. We computed mask changes and maxima
over every sample. Only the median and p99 columns in the CSV use a stride of
256. Displacement and rate thresholds are 1 mm and 1 mm/year, and maxima use
those units. See the [pixel counts](dolphin-core-data/full-spatial.csv) and
[all products](dolphin-core-data/quality.csv).

| Run | Control | Candidate | Valid rates | Cycles | Disp. > 1 | Rate > 1 | Max disp. | Max rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | JAX CUDA | CubeCL | 7,615,852 | 20,954 | 13,045 | 9,934 | 55.612 | 47.076 |
| Default | JAX CUDA | CubeCL | 7,615,852 | 20,953 | 13,663 | 10,471 | 55.612 | 47.076 |
| Direct I/O | JAX CUDA | CubeCL | 7,615,852 | 20,953 | 13,663 | 10,471 | 55.612 | 47.076 |
| JAX control | Original JAX CUDA | JAX CUDA | 7,615,852 | 0 | 0 | 0 | 0.000 | 0.000 |
| Default | Original JAX CUDA | CubeCL | 7,615,852 | 20,953 | 13,663 | 10,471 | 55.612 | 47.076 |

## Where the full Sydney results diverged

The DNN25 comparison uses the original JAX CUDA workflow and CubeCL with native
neighbor selection, four workers, GDAL input and the same reference pixel. Of
13,663 locations with a displacement difference above 1 mm on at least one
date, 13,649 also had a referenced cycle change or a missing pair in one run.
All 14 remaining locations had different neighbor counts. The old and new JAX
CUDA workflows agree at every valid displacement and velocity sample.

| Original temporal coherence | Valid pixels | >1 mm | >1 mm/year | Max mm | Max mm/year |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 to < 0.3 | 1,300,510 | 6,062 | 4,663 | 55.61 | 44.04 |
| 0.3 to < 0.5 | 3,498,584 | 7,503 | 5,743 | 37.51 | 47.08 |
| 0.5 to < 0.7 | 1,132,323 | 95 | 64 | 27.92 | 38.71 |
| 0.7 to < 0.9 | 542,941 | 2 | 1 | 27.68 | 16.77 |
| 0.9 and above | 1,141,494 | 1 | 0 | 27.75 | 0.38 |

These bins describe sensitivity to the implementation. We kept every valid
output, including low coherence. Above or at 0.7, 3 of 1,684,435 locations
exceed 1 mm. The largest of these still reaches 27.75 mm. Agreement between
solvers cannot establish absolute accuracy. See the
[strata](dolphin-core-data/full-tails.csv) and [extreme
locations](dolphin-core-data/full-extremes.csv).

### Whirlwind input swaps

At row 1,427, column 5,127, the largest displacement difference was 55.61 mm.
The January 8 to February 1 pair shifted by two cycles. The wrapped angle there
changed by only 54 µrad. The saved correlation at that location was 0.168335 in
both runs. The nearest changed correlation was 10.77 output pixels away. A
second point, row 1,816 and column 4,346, had the largest velocity difference,
47.08 mm/year.

Each replay used the full 2,910 × 6,361 grid with 253 looks and interpolation
cutoff 0.3. Before mixing inputs, the replays reproduced both sets of saved
unwrapped phases at every valid sample within 0.00001 rad. The table gives
signed cycles at the query relative to JAX CUDA after subtracting the wrapped
changes at the query and reference. Δ phase is in microradians.

| Pair | Row, column | Δ phase | Both inputs | Phase only | Correlation only | Only this pixel | Everywhere else |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20240108–20240201 | 1427, 5127 | -54.3 | -2 | 0 | -2 | 0 | -2 |
| 20240531–20240612 | 1816, 4346 | 0.0 | 1 | 1 | 0 | 0 | 1 |
| 20240718–20240823 | 1816, 4346 | 0.0 | 1 | 0 | 1 | 0 | 1 |

For the last two columns we replaced both inputs at one location or at every
other location. Changing the query alone reproduced none of the three cycle
changes. On the first pair, swapping the entire correlation raster reproduced
the change at 1,780 of 1,787 affected locations. The phase image alone
reproduced the other seven. On the May 31 to June 12 pair, swapping the phase
image was sufficient for the change at the velocity maximum. See the [input
differences](dolphin-core-data/full-replay-inputs.csv) and
[replays](dolphin-core-data/full-replays.csv).

We also recomputed the correlation images, confirming that each implementation
reproduced its own saved raster exactly. Original plus Rust uses the original
interferogram with its correlation recomputed in Rust. CubeCL plus SciPy uses
the new interferogram with the old filter. For the other two runs we exchanged
correlation values only at the pixels that crossed 0.3. Add starts from the
original pair, restore from the new pair.

| Pair | Crossings | Original plus Rust | CubeCL plus SciPy | Add | Restore |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20240108–20240201 | 10 | 0 | -2 | -2 | 0 |
| 20240531–20240612 | 5 | 0 | 1 | 0 | 1 |
| 20240718–20240823 | 13 | 0 | 1 | 1 | 0 |

Changing the filter implementation alone left the query cycle unchanged for all
three pairs. Substituting just the correlation values that crossed the
interpolation cutoff reproduced the change at the January and July queries. In
January this moved 1,780 of the 1,787 affected locations and one additional
location outside that set. In July it moved 62 of 76. The change at the May
query followed the interferogram phase.

For the January pair we exchanged a single correlation value at a time, holding
every interferogram pixel and all other correlations fixed. We reran the whole
grid for [each of the ten crossings](dolphin-core-data/full-cutoff-sites.csv).
Changing one value moved the query in 1 of ten tests. We measured this response
at row 1,427, column 5,127.

Add starts from the original arrays. Restore starts from the candidate arrays
and restores this one original correlation. Both columns report the signed
query cycle relative to the original result. Matches counts the originally
affected locations that agreed with the candidate to within half a cycle in the
Add run.

| Row | Column | Distance in pixels | Original | Candidate | Add | Restore | Matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1441 | 5132 | 14.9 | 0.30004883 | 0.29980469 | -2 | 0 | 1,763 |

At row 1,441, column 5,132, the original and candidate unrounded correlations
were **0.299931914** and **0.299925655**. Both are below 0.3. Rounding to ten
mantissa bits put one above that cutoff. The choice of filter left the stored
values unchanged on both inputs. We reproduced the full raster values from the
local 31 × 31 window. The Gaussian filter has σ = 11/3 pixels and radius 15.
The neighbor count was unchanged throughout this window. The largest wrapped
change at an interferogram pixel there was 0.7073 mrad. See [all 28 cutoff
locations](dolphin-core-data/correlation-windows.csv) and [one-pixel
substitutions within the
filter](dolphin-core-data/correlation-perturbations.csv).

### What rounding changes before interpolation

We recomputed both correlations on all 69 full-grid pairs using the saved
interferograms. Reapplying the ten-bit mantissa rounding and half-precision
TIFF encoding reproduced all 138 saved arrays by SHA-256. For 21 small positive
values, the reduced precision of half-precision subnormal numbers required a
further rounding step. The denominator is 525,493,857 common positive, finite
pair samples. The count is the number of different interpolation decisions at
the 0.3 cutoff. Each comparison uses the same threshold.

| Compared classifications | Pair samples |
| --- | ---: |
| Original vs CubeCL, saved | 802 |
| Original vs CubeCL, before rounding | 798 |
| Different both ways | 287 |
| Different only with rounding | 515 |
| Different only before rounding | 511 |
| Original, before vs after rounding | 33,946 |
| CubeCL, before vs after rounding | 33,944 |

The change in precision can remove a crossing at one location and introduce one
elsewhere. These are [classification
counts](dolphin-core-data/correlation-classification.csv) before unwrapping.
All measured workflows kept Dolphin’s original storage precision.

We reran Whirlwind with unrounded float32 correlations on these three pairs
only. The first two columns give the signed cycle change at the same query as
above. The next two count locations differing by more than π after spatial
referencing across the two solvers. The last two apply the same check to saved
versus unrounded correlation on each solver separately. These comparisons hold
each previously packed interferogram fixed. Counts include only common valid
pixels. In May and July the two solvers differed in validity at 20 and 19
locations with the saved correlations, respectively. They agreed everywhere on
validity with unrounded correlations. See the [full-grid
replays](dolphin-core-data/correlation-precision.csv).

| Pair | Saved cycle | Raw cycle | Saved locations | Raw locations | Original input | CubeCL input |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20240108–20240201 | -2 | 0 | 1,787 | 99 | 17,260 | 15,554 |
| 20240531–20240612 | 1 | 1 | 71 | 107 | 2,827 | 2,789 |
| 20240718–20240823 | 1 | 1 | 76 | 118 | 3,497 | 3,509 |

The January outlier disappeared when we used unrounded correlations on both
inputs, but the number of differences grew on the other two pairs. Precision
alone changed thousands of locations within each backend. We also restored just
the original complex interferogram value at row 1,441, column 5,132 in the
CubeCL result and recomputed the entire correlation image with the native
filter and normal rounding. This changed exactly one cutoff decision. The
two-cycle jump at the January query vanished and **24 of 7,615,853** common
pixels remained more than half a cycle from the original unwrapped phase, down
from 1,787. This isolates sensitivity to that input value on this pair. It does
not assign either solution greater physical accuracy.

### One extra neighbor

The largest displacement difference with neither a cycle nor a mask change was
8.8695 mm at row 1,816, column 4,354. We replayed all 25 acquisitions at the
corresponding location in burst `t147_314880_iw1`. JAX CUDA accepted 217
neighbors, while both Rust and JAX CPU accepted 216. Just one decision differed
across the whole tile. With native neighbors, the largest packed phase
difference between CubeCL and JAX CUDA was 2.00948 rad. Passing the JAX CUDA
selection to CubeCL reduced it to 0.000198 rad, about 0.00087 mm as a
phase-equivalent range difference. The [nine
combinations](dolphin-core-data/full-neighbors.csv) include both native solvers
and JAX CUDA on each support. The projected range difference uses the wrapped
phase alone.

For a controlled comparison against JAX CUDA, pass `--shp-backend jaxgpu` to
the native burst benchmark. The ordinary `--shp-backend jax` option on a native
run selects JAX CPU. Those choices can disagree at the GLRT cutoff. Neither
switch changes the phase solver.

### Compressed SLC validity

One compressed sample changed validity across the four bursts, at native row
3,529 and column 10,259 of `t147_314880_iw1`. This sample was in the compressed
product for a future stack. The single-stack displacement workflow used the
linked dates directly. We reproduced all 25 packed phases and the entire
compressed tile from the original unrounded inputs for the snapshot, demo JAX
CUDA and CubeCL.

The original Rust projection summed to 228.34236 + 0i in single precision,
triggering Dolphin’s zero-angle missing-value rule. The imaginary part was
nonzero in double precision. Since `c2302d1`, a positive real projection is
rechecked in double precision before declaring an angle missing. The [tile
replay](dolphin-core-data/projection-boundary.csv) recovered exactly one of
147,456 samples. Dispersion was unchanged. Exact zero angles and absent data
remain missing. This change does not address Whirlwind’s cycle choices.

## Time spent unwrapping

Dolphin's own log records the elapsed time inside unwrapping. The earlier
stages include wrapped phase and stitching. Later stages include network
inversion and velocity. Other time includes Python startup and shutdown. The
[stage measurements](dolphin-core-data/velocity-stages.csv) use the timestamp
at the end of unwrapping and Dolphin's rounded workflow timers. All times are
in seconds.

| Scene | Version | Backend | Before | Whirlwind | After | Other | Total |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| T077 full | Snapshot | JAX CPU | 107.57 | 79.16 | 10.69 | 3.08 | 200.50 |
| T077 full | Snapshot | JAX CUDA | 69.07 | 78.94 | 18.36 | 3.27 | 169.63 |
| T077 full | Both | CubeCL | 24.18 | 78.87 | 2.78 | 2.11 | 107.94 |
| T077 full | Both | JAX CPU | 88.85 | 79.04 | 10.06 | 2.43 | 180.38 |
| T077 full | Both | JAX CUDA | 49.49 | 79.37 | 18.65 | 2.52 | 150.03 |
| T077 full | Both | Rust | 26.47 | 79.16 | 2.76 | 2.17 | 110.56 |
| Sydney full | Snapshot | JAX CUDA | 1,256.90 | 1,732.32 | 142.15 | 5.88 | 3,137.25 |
| Sydney crops | Snapshot | JAX CPU | 97.31 | 153.00 | 35.91 | 4.27 | 290.49 |
| Sydney crops | Snapshot | JAX CUDA | 66.00 | 161.94 | 18.22 | 4.79 | 250.95 |
| Sydney full | Both | CubeCL | 214.39 | 1,387.13 | 146.03 | 2.85 | 1,750.40 |
| Sydney full | Both | JAX CUDA | 444.55 | 1,466.99 | 127.34 | 4.67 | 2,043.55 |
| Sydney full | Direct I/O | CubeCL | 155.34 | 1,612.80 | 146.95 | 3.60 | 1,918.69 |
| Sydney full | Direct I/O | JAX CUDA | 344.99 | 1,500.89 | 129.15 | 4.97 | 1,980.00 |
| Sydney full | Default | CubeCL | 204.47 | 1,536.49 | 142.82 | 2.94 | 1,886.72 |
| Sydney full | Default | JAX CUDA | 487.18 | 1,548.35 | 125.51 | 5.16 | 2,166.20 |
| Sydney crops | Both | CubeCL | 17.97 | 163.83 | 6.74 | 3.07 | 191.61 |
| Sydney crops | Both | JAX CPU | 85.53 | 155.32 | 31.78 | 3.64 | 276.27 |
| Sydney crops | Both | JAX CUDA | 58.73 | 161.09 | 18.13 | 3.75 | 241.70 |
| Sydney crops | Both | Rust | 23.71 | 162.75 | 7.30 | 3.19 | 196.95 |

## CPU use while bursts run together

Each row compares the two demo-branch backends on the same inputs, affinity and
GDAL settings. Times are seconds. The first stage covers startup, all
simultaneous burst jobs and the handoff to stitching. The last stage includes
shutdown. Polling at approximately 0.1 s intervals records cumulative user and
system time for each observed process. We interpolate those totals at the
boundaries in the Dolphin log. Short-lived processes and the last fraction of a
poll can be missed. Stages sum to the full sampled totals. Peak resident memory
is a sum over processes and can count shared mappings more than once. The
[stage data](dolphin-core-data/burst-stages.csv) include the installed wheel
replay and additional controls.

| Input | Comparison | Stage | JAX s | Native s | Gain | JAX CPU-s | Native CPU-s | Change | JAX cores | Native cores |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sydney crops | JAX CUDA → CubeCL | Burst workers | 51.37 | 13.53 | 3.80× | 196.6 | 52.7 | -73.2% | 3.83 | 3.90 |
| Sydney crops | JAX CUDA → CubeCL | Stitch and correlate | 9.62 | 6.79 | 1.42× | 23.3 | 15.3 | -34.6% | 2.42 | 2.25 |
| Sydney crops | JAX CUDA → CubeCL | Whirlwind | 161.09 | 163.83 | 0.98× | 208.6 | 212.0 | +1.6% | 1.30 | 1.29 |
| Sydney crops | JAX CUDA → CubeCL | Inversion and velocity | 19.62 | 7.47 | 2.63× | 19.1 | 12.6 | -34.4% | 0.97 | 1.68 |
| Sydney crops | JAX CPU → Rust | Burst workers | 78.59 | 19.28 | 4.08× | 420.0 | 95.4 | -77.3% | 5.34 | 4.95 |
| Sydney crops | JAX CPU → Rust | Stitch and correlate | 9.45 | 6.87 | 1.38× | 23.0 | 15.4 | -33.1% | 2.44 | 2.24 |
| Sydney crops | JAX CPU → Rust | Whirlwind | 155.32 | 162.75 | 0.95× | 202.4 | 210.2 | +3.9% | 1.30 | 1.29 |
| Sydney crops | JAX CPU → Rust | Inversion and velocity | 32.92 | 8.05 | 4.09× | 106.2 | 13.0 | -87.7% | 3.23 | 1.62 |
| T077 full | JAX CUDA → CubeCL | Burst workers | 44.80 | 21.55 | 2.08× | 130.0 | 71.5 | -45.0% | 2.90 | 3.32 |
| T077 full | JAX CUDA → CubeCL | Stitch and correlate | 6.37 | 4.33 | 1.47× | 15.5 | 8.9 | -42.4% | 2.43 | 2.06 |
| T077 full | JAX CUDA → CubeCL | Whirlwind | 79.37 | 78.87 | 1.01× | 113.6 | 112.7 | -0.8% | 1.43 | 1.43 |
| T077 full | JAX CUDA → CubeCL | Inversion and velocity | 19.49 | 3.18 | 6.12× | 43.3 | 5.0 | -88.4% | 2.22 | 1.58 |
| T077 full | JAX CPU → Rust | Burst workers | 84.05 | 23.98 | 3.50× | 244.5 | 85.3 | -65.1% | 2.91 | 3.55 |
| T077 full | JAX CPU → Rust | Stitch and correlate | 6.48 | 4.16 | 1.56× | 16.0 | 8.5 | -46.8% | 2.47 | 2.05 |
| T077 full | JAX CPU → Rust | Whirlwind | 79.04 | 79.16 | 1.00× | 113.0 | 113.0 | +0.0% | 1.43 | 1.43 |
| T077 full | JAX CPU → Rust | Inversion and velocity | 10.81 | 3.26 | 3.31× | 32.3 | 5.0 | -84.5% | 2.99 | 1.54 |
| Sydney full | JAX CUDA → CubeCL | Burst workers | 323.25 | 131.40 | 2.46× | 1,810.7 | 824.6 | -54.5% | 5.60 | 6.28 |
| Sydney full | JAX CUDA → CubeCL | Stitch and correlate | 166.63 | 75.30 | 2.21× | 465.9 | 202.7 | -56.5% | 2.80 | 2.69 |
| Sydney full | JAX CUDA → CubeCL | Whirlwind | 1,548.35 | 1,536.49 | 1.01× | 7,823.7 | 7,665.5 | -2.0% | 5.05 | 4.99 |
| Sydney full | JAX CUDA → CubeCL | Inversion and velocity | 127.96 | 143.53 | 0.89× | 154.7 | 255.7 | +65.3% | 1.21 | 1.78 |

## Sharing CPUs across Whirlwind pairs on T077 full

These are end-to-end runs through velocity with the installed wheel, on the
same 6 logical CPUs. Each burst worker has two threads. Pairs limits the number
of simultaneous unwrapping jobs after stitching. Threads is the size of
Whirlwind's shared pool for all pairs. Burst time includes startup. Unwrap
columns show elapsed time, mean CPU use and peak summed resident memory during
that stage. The total columns cover the entire CLI run. Each column uses its
own median. HDF5 + ZSTD uses direct compressed input, including a shared PS
pass on JAX. The default GDAL and LZW runs use each backend's regular PS path.

| Input | Backend | I/O | Pairs | Threads | Runs | Burst s | Unwrap s | Cores | Total s | CPU-s | Unwrap GiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T077 full | JAX CUDA | GDAL + LZW | 1 | 2 | 1 | 43.34 | 77.88 | 1.43 | 145.68 | 297.1 | 0.43 |
| T077 full | CubeCL | GDAL + LZW | 1 | 2 | 1 | 20.06 | 77.52 | 1.43 | 104.92 | 195.0 | 0.40 |
| T077 full | CubeCL | GDAL + LZW | 1 | 6 | 1 | 20.89 | 54.57 | 2.08 | 83.04 | 197.5 | 0.39 |
| T077 full | CubeCL | GDAL + LZW | 3 | 2 | 1 | 20.45 | 40.44 | 2.59 | 68.30 | 188.9 | 0.50 |
| T077 full | JAX CUDA | GDAL + LZW | 3 | 6 | 3 | 44.32 | 25.16 | 4.08 | 95.35 | 293.6 | 0.54 |
| T077 full | CubeCL | GDAL + LZW | 3 | 6 | 3 | 22.06 | 24.82 | 4.09 | 54.90 | 188.4 | 0.50 |
| T077 full | CubeCL | GDAL + LZW | 6 | 6 | 1 | 20.97 | 20.31 | 5.11 | 48.76 | 188.2 | 0.65 |
| T077 full | JAX CUDA | HDF5 + ZSTD | 3 | 6 | 3 | 37.43 | 24.30 | 4.08 | 87.67 | 258.4 | 0.55 |
| T077 full | CubeCL | HDF5 + ZSTD | 3 | 6 | 3 | 18.48 | 24.18 | 4.12 | 48.95 | 169.7 | 0.51 |

For CubeCL on T077 full, moving from one pair and two threads to 3 pairs and 6
threads sped up Whirlwind by 3.12× and the entire run by 1.91×. Total sampled
CPU time changed by -3.4%. These changes come from scheduling the same
Whirlwind work.

With the same 3 concurrent pairs and GDAL and LZW, the median end-to-end gain
from JAX CUDA to CubeCL was 1.74×. The change in CPU-seconds was -35.8%.

With the same 3 concurrent pairs and direct HDF5 and ZSTD, the median
end-to-end gain from JAX CUDA to CubeCL was 1.79×. The change in CPU-seconds
was -34.3%.

For 17 same-backend comparisons we checked all 7,633 output TIFFs, including
4,260,356,604 decoded samples. Stored masks and every decoded value agreed byte
for byte. See [the lossless checks](dolphin-core-data/lossless.csv) under
`pool-`. The `serial` rows also compare the earlier Python-specific build to
the stable ABI wheel.

## Parallel bursts with the current default mask

These fresh runs use the demo wheels and carry 25 dates through Whirlwind,
inversion and velocity. We kept two logical CPUs per burst, one parallel unwrap
job per burst and a shared Whirlwind thread pool spanning all allocated CPUs.
Each snapshot row uses the original JAX solver path. Demo rows isolate the
solver choice on the new branch. The GPU comparison uses JAX CUDA and CubeCL
CUDA, the CPU comparison uses JAX CPU and Rayon. Each GPU time on the demo
branch is the median of three runs. The snapshot and CPU comparisons each use
one run per backend. CPU-s sums the process tree and cores is the median of
each run's CPU time divided by wall time.

| Scene | I/O | JAX run | Device | JAX s | Native s | Gain | JAX CPU-s | Native CPU-s | Change | JAX cores | Native cores |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sydney crops | GDAL + LZW | Snapshot | GPU | 153.07 | 67.44 | 2.27× | 560.7 | 280.2 | -50.0% | 3.66 | 4.15 |
| Sydney crops | GDAL + LZW | Snapshot | CPU | 177.46 | 75.47 | 2.35× | 794.3 | 311.6 | -60.8% | 4.48 | 4.13 |
| Sydney crops | GDAL + LZW | Demo | GPU | 124.36 | 67.44 | 1.84× | 451.2 | 280.2 | -37.9% | 3.64 | 4.15 |
| Sydney crops | GDAL + LZW | Demo | CPU | 206.40 | 75.47 | 2.73× | 905.6 | 311.6 | -65.6% | 4.39 | 4.13 |
| Sydney crops | GDAL + ZSTD | Demo | GPU | 124.88 | 67.42 | 1.85× | 448.2 | 275.9 | -38.4% | 3.59 | 4.15 |
| T077 full | GDAL + LZW | Snapshot | GPU | 120.46 | 55.10 | 2.19× | 350.5 | 191.1 | -45.5% | 2.91 | 3.52 |
| T077 full | GDAL + LZW | Snapshot | CPU | 157.95 | 55.78 | 2.83× | 474.2 | 202.7 | -57.3% | 3.00 | 3.63 |
| T077 full | GDAL + LZW | Demo | GPU | 97.24 | 55.10 | 1.76× | 305.4 | 191.1 | -37.4% | 3.13 | 3.52 |
| T077 full | GDAL + LZW | Demo | CPU | 132.99 | 55.78 | 2.38× | 421.6 | 202.7 | -51.9% | 3.17 | 3.63 |
| T077 full | Direct + ZSTD | Demo | GPU | 86.82 | 52.54 | 1.65× | 264.1 | 179.8 | -31.9% | 3.02 | 3.51 |

Splitting the GPU comparisons by stage separates the work of the burst
processes from stitching and unwrapping. These are independent medians. Startup
and teardown are included only in the totals above. The full [stage
timings](dolphin-core-data/burst-stages.csv) also include peak memory.

| Scene | I/O | Stage | JAX s | CubeCL s | Gain | JAX CPU-s | CubeCL CPU-s | Change |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sydney crops | GDAL + LZW | Burst workers | 53.34 | 13.60 | 3.92× | 202.9 | 51.5 | -74.6% |
| Sydney crops | GDAL + LZW | Stitch | 9.84 | 6.77 | 1.45× | 24.0 | 15.1 | -37.1% |
| Sydney crops | GDAL + LZW | Whirlwind | 41.14 | 40.07 | 1.03× | 205.0 | 201.2 | -1.8% |
| Sydney crops | GDAL + LZW | Velocity | 20.27 | 8.02 | 2.53× | 19.9 | 13.3 | -33.0% |
| Sydney crops | GDAL + ZSTD | Burst workers | 55.00 | 14.91 | 3.69× | 209.0 | 58.7 | -71.9% |
| Sydney crops | GDAL + ZSTD | Stitch | 6.75 | 4.34 | 1.56× | 15.0 | 7.8 | -48.0% |
| Sydney crops | GDAL + ZSTD | Whirlwind | 43.98 | 40.83 | 1.08× | 204.1 | 198.2 | -2.9% |
| Sydney crops | GDAL + ZSTD | Velocity | 19.37 | 8.10 | 2.39× | 19.1 | 13.5 | -29.4% |
| T077 full | GDAL + LZW | Burst workers | 46.05 | 22.57 | 2.04× | 137.0 | 75.9 | -44.6% |
| T077 full | GDAL + LZW | Stitch | 6.64 | 4.43 | 1.50× | 16.3 | 9.3 | -42.8% |
| T077 full | GDAL + LZW | Whirlwind | 24.44 | 23.39 | 1.04× | 104.5 | 99.8 | -4.5% |
| T077 full | GDAL + LZW | Velocity | 20.26 | 3.37 | 6.02× | 47.2 | 5.2 | -88.9% |
| T077 full | Direct + ZSTD | Burst workers | 38.76 | 20.87 | 1.86× | 104.9 | 67.1 | -36.0% |
| T077 full | Direct + ZSTD | Stitch | 4.88 | 3.45 | 1.41× | 11.0 | 5.7 | -48.5% |
| T077 full | Direct + ZSTD | Whirlwind | 23.68 | 24.06 | 0.98× | 101.1 | 101.6 | +0.5% |
| T077 full | Direct + ZSTD | Velocity | 19.37 | 3.61 | 5.37× | 46.3 | 5.4 | -88.3% |

First-run [spatial checks](dolphin-core-data/vector-spatial.csv) count distinct
pixel locations with a referenced cycle difference, displacement difference
above 1 mm on any date, or rate difference above 1 mm/year. Maxima are in those
units. Masks are differing sample counts for displacements and velocities.

| Scene | Reference | Candidate | Valid rates | Cycles | Disp. > 1 | Rate > 1 | Max disp. | Max rate | Masks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T077 full | JAX CUDA | CubeCL + ZSTD | 403,855 | 361 | 282 | 240 | 27.914 | 33.566 | 0 / 0 |
| T077 full | Snapshot JAX CPU | JAX CPU | 403,855 | 0 | 0 | 0 | 0.000 | 0.000 | 0 / 0 |
| T077 full | Snapshot JAX CPU | Rust | 403,855 | 58 | 53 | 45 | 26.815 | 20.873 | 0 / 0 |
| T077 full | Snapshot JAX CUDA | CubeCL | 403,855 | 361 | 282 | 240 | 27.914 | 33.566 | 0 / 0 |
| T077 full | Snapshot JAX CUDA | JAX CUDA | 403,855 | 0 | 0 | 0 | 0.000 | 0.000 | 0 / 0 |
| Sydney crops | JAX CUDA | CubeCL + ZSTD | 573,920 | 22 | 17 | 17 | 18.657 | 16.014 | 0 / 0 |
| Sydney crops | Snapshot JAX CPU | JAX CPU | 573,920 | 0 | 0 | 0 | 0.000 | 0.000 | 0 / 0 |
| Sydney crops | Snapshot JAX CPU | Rust | 573,920 | 17 | 7 | 7 | 20.305 | 24.783 | 0 / 0 |
| Sydney crops | Snapshot JAX CUDA | CubeCL | 573,920 | 22 | 17 | 17 | 18.657 | 16.014 | 0 / 0 |
| Sydney crops | Snapshot JAX CUDA | JAX CUDA | 573,920 | 0 | 0 | 0 | 0.000 | 0.000 | 0 / 0 |

We also checked 8 same-backend replays, with 2,333,330,352 decoded samples over
3,716 TIFFs. The [exact comparisons](dolphin-core-data/lossless.csv) cover the
wheel change and alternate readers or codecs separately.

## Sharing the CPU with input decoding

A pass on 18 nonempty Sydney blocks and eight T077 blocks compared three builds
on each available host. Old uses `812d7c9`. Rows processes neighboring pixels
together in the GLRT and SLC projection loops. Prefetch adds decoding on the
HDF5 prefetch thread when the Rayon pool has just one worker. Two Rayon workers
use the ordinary pool. The median is over four passes. Input decoding and
computation overlap. CPU affinity limits the whole process, including the input
thread. Each run returned the same digest for that stack on that host.

| Host | S1 | CPUs | Rayon | Old s | Rows s | Prefetch s | Gain | Old CPU-s | New CPU-s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN25 | Sydney | 1 | 1 | 3.671 | 3.427 | 3.416 | 1.07× | 3.670 | 3.416 |
| DNN25 | Sydney | 2 | 1 | 4.061 | 3.642 | 2.134 | 1.90× | 4.396 | 3.614 |
| DNN25 | Sydney | 2 | 2 | 2.748 | 2.752 | 2.538 | 1.08× | 4.194 | 3.831 |
| canis | Sydney | 1 | 1 | 3.076 | 2.931 | 2.867 | 1.07× | 3.074 | 2.866 |
| canis | Sydney | 2 | 1 | 2.964 | 2.759 | 1.739 | 1.70× | 3.247 | 2.876 |
| canis | Sydney | 2 | 2 | 2.103 | 1.996 | 2.091 | 1.01× | 3.366 | 3.146 |
| canis | T077 | 1 | 1 | 2.152 | 2.191 | 2.152 | 1.00× | 2.150 | 2.151 |
| canis | T077 | 2 | 1 | 1.720 | 1.723 | 1.521 | 1.13× | 2.161 | 2.195 |
| canis | T077 | 2 | 2 | 1.386 | 1.442 | 1.377 | 1.01× | 2.133 | 2.089 |

These [tile checks](dolphin-core-data/tile-pipeline.csv) exclude the stitch and
output writes. The next measurements include both.

## Repeating full Sydney jobs with different thread counts

Four worker processes read the same 100 Sydney files using direct HDF5 access
and write ZSTD to a private memory-backed directory. DNN25 reads its original
local archive. On canis the inputs also reside in memory. We instrumented both
builds, checked every decoded band and mask after each timed run and excluded
the [damaged DNN25 run](dolphin-core-integrity.md#what-the-delayed-read-caught). The comparison is
within a machine. Different CPU generations, input storage and GDAL versions
limit cross-host comparisons.

For CubeCL we alternate the older build at `812d7c9` with the new host loops
and prefetch at `d27c50a`. Each value is the median of three runs. The two
right-hand columns use `d27c50a` for one additional run with each other
backend. A blank entry means the comparison was still incomplete.

| Host | CPUs | Threads per worker | Old s | New s | Gain | Old CPU-s | New CPU-s | JAX CUDA s | Rust s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN25 | 4 | 1 | 223.7 | 224.1 | 1.00× | 729.5 | 738.9 | 371.9 | 429.7 |
| DNN25 | 8 | 1 | 170.1 | 159.2 | 1.07× | 759.1 | 778.6 | 358.7 | 334.7 |
| DNN25 | 8 | 2 | 159.3 | 157.0 | 1.01× | 792.8 | 781.6 | 347.7 | 287.2 |
| canis | 4 | 1 | 233.7 | 254.6 | 0.92× | 643.6 | 626.8 | 465.6 | 343.2 |
| canis | 8 | 1 | 142.2 | 141.3 | 1.01× | 569.7 | 636.5 | 272.9 | 213.7 |
| canis | 8 | 2 | 143.3 | 137.0 | 1.05× | 672.2 | 619.4 | 308.2 | 170.6 |

| Host | CPUs | Threads | CubeCL build | Bursts s | Stitch s | Bursts CPU-s | Stitch CPU-s | Peak RSS GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN25 | 4 | 1 | 812d7c9 | 174.6 | 49.1 | 625.1 | 104.3 | 7.2 |
| DNN25 | 4 | 1 | d27c50a | 172.4 | 51.7 | 630.4 | 108.5 | 7.6 |
| DNN25 | 8 | 1 | 812d7c9 | 123.6 | 48.5 | 659.8 | 103.0 | 7.2 |
| DNN25 | 8 | 1 | d27c50a | 112.3 | 46.9 | 676.0 | 102.6 | 8.2 |
| DNN25 | 8 | 2 | 812d7c9 | 115.5 | 43.8 | 680.5 | 105.7 | 7.7 |
| DNN25 | 8 | 2 | d27c50a | 113.6 | 43.4 | 678.5 | 102.3 | 7.6 |
| canis | 4 | 1 | 812d7c9 | 186.7 | 45.9 | 553.4 | 90.2 | 9.1 |
| canis | 4 | 1 | d27c50a | 168.7 | 42.4 | 535.3 | 91.5 | 8.6 |
| canis | 8 | 1 | 812d7c9 | 104.1 | 38.1 | 488.0 | 81.7 | 10.1 |
| canis | 8 | 1 | d27c50a | 99.3 | 40.9 | 549.0 | 87.4 | 8.7 |
| canis | 8 | 2 | 812d7c9 | 103.1 | 38.5 | 579.7 | 92.5 | 9.0 |
| canis | 8 | 2 | d27c50a | 96.5 | 46.4 | 531.2 | 88.2 | 10.2 |

The [per-run table](dolphin-core-data/sydney-pipeline.csv) includes memory, GPU
use, CPU allocation and audit results. The
[profiles](dolphin-core-data/sydney-pipeline-stages.csv) give inclusive times
inside each process. Parallel calls can overlap.

## Holding four CPUs fixed

Each run processes all four full bursts and stitches the result. We held the
affinity mask at four logical CPUs while splitting the budget among one, two
and four workers. Each worker received four, two and one nominal threads
respectively. The entire process tree shares that mask. Both solvers use the
demo branch at `3846dc4`, direct HDF5 reads and ZSTD. We rotated the order of
JAX CUDA and CubeCL CUDA. We took the median of the completed trials per
backend, retaining only rounds available on both sides of each comparison. The
[trial records](dolphin-core-data/sydney-pipeline.csv) include the extra
unpaired JAX CUDA trial on DNN25.

| Host | Device | Workers | Threads | Rounds | JAX s | Native s | Gain | JAX CPU-s | Native CPU-s | CPU saved | JAX cores | Native cores |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN25 | CUDA | 1 | 4 | 2 | 839.2 | 370.9 | 2.26× | 1,384.4 | 750.7 | 45.8% | 1.65 | 2.02 |
| DNN25 | CUDA | 2 | 2 | 2 | 539.2 | 251.5 | 2.14× | 1,374.4 | 708.4 | 48.5% | 2.55 | 2.82 |
| DNN25 | CUDA | 4 | 1 | 3 | 408.4 | 240.7 | 1.70× | 1,352.7 | 654.5 | 51.6% | 3.36 | 3.03 |
| canis | CUDA | 1 | 4 | 2 | 643.7 | 336.5 | 1.91× | 1,041.6 | 514.5 | 50.6% | 1.62 | 1.65 |
| canis | CUDA | 2 | 2 | 2 | 553.4 | 267.0 | 2.07× | 1,038.4 | 526.9 | 49.3% | 1.88 | 2.08 |
| canis | CUDA | 4 | 1 | 3 | 380.4 | 236.2 | 1.61× | 1,066.8 | 609.1 | 42.9% | 2.84 | 2.40 |

For a direct test of concurrency, restrict to the two rounds completed at every
allocation. On canis, going from one worker to four cut CubeCL time from 336.5
to 274.6 seconds and increased CPU use from 514.5 to 622.1 CPU-seconds. On
DNN25, time dropped from 370.9 to 215.7 seconds and CPU use fell from 750.7 to
641.1 CPU-seconds. More workers helped elapsed time on both hosts. The saving
in CPU time was consistent when changing solvers at a fixed worker count.

## Four Sydney crops on Metal

We extracted the same four burst windows independently on DNN25 and canis. All
100 input arrays had matching SHA-256 digests. Each crop has 480 rows and 1,056
columns. Every date has overlap across both subswaths and between consecutive
bursts. The [inputs](dolphin-core-data/mac-burst-inputs.csv) contain 41,878,468
valid complex samples. The Mac wrote 100 linked phases, stitched to 373 rows by
452 columns, unwrapped 69 pairs with Whirlwind and solved for 24 L1
displacements and velocity. The reference at row 93, column 432 maximized a 7
by 7 average of minimum pair correlation in a Rust pilot. Its minimum
correlation was 0.9204.

Four rounds used one, two and four simultaneous workers on the M1 Pro. Each
worker gets a nominal share of eight threads. macOS controls placement and JAX
can create more threads. All variants use GDAL and LZW with the default mask.
Each fresh CLI process can reuse warm compilation caches. We rotated the
backend order so each appeared once in each position. All timed runs include
four unwrapping jobs sharing eight threads. The table gives separate medians.
GPU startup and transfers are included. Velocity includes L1 inversion.

| Jobs | Threads | Backend | Total s | Gain | CPU-s | RSS GiB | Bursts s | Stitch s | Unwrap s | Velocity s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | Snapshot JAX CPU | 57.60 | 1.00× | 186.4 | 6.72 | 39.1 | 8.5 | 4.8 | 5.2 |
| 4 | 2 | Demo JAX CPU | 38.87 | 1.48× | 116.4 | 6.75 | 26.5 | 2.6 | 4.2 | 5.5 |
| 4 | 2 | Rust | 16.85 | 3.42× | 45.4 | 2.94 | 8.7 | 2.2 | 4.2 | 1.6 |
| 4 | 2 | Metal | 16.99 | 3.39× | 41.9 | 2.84 | 9.2 | 2.2 | 4.0 | 1.6 |
| 2 | 4 | Snapshot JAX CPU | 58.03 | 1.00× | 156.4 | 4.78 | 38.9 | 8.8 | 4.8 | 5.3 |
| 2 | 4 | Demo JAX CPU | 36.19 | 1.60× | 86.2 | 4.36 | 24.0 | 2.9 | 4.2 | 5.2 |
| 2 | 4 | Rust | 16.47 | 3.52× | 38.3 | 1.77 | 8.7 | 2.3 | 4.0 | 1.5 |
| 2 | 4 | Metal | 16.11 | 3.60× | 34.6 | 1.71 | 8.5 | 2.2 | 3.8 | 1.4 |
| 1 | 8 | Snapshot JAX CPU | 61.57 | 1.00× | 129.8 | 2.74 | 42.7 | 8.8 | 4.6 | 5.5 |
| 1 | 8 | Demo JAX CPU | 37.09 | 1.66× | 66.3 | 2.71 | 25.6 | 2.7 | 4.0 | 4.8 |
| 1 | 8 | Rust | 14.41 | 4.27× | 32.3 | 0.89 | 6.5 | 2.3 | 4.1 | 1.4 |
| 1 | 8 | Metal | 13.89 | 4.43× | 28.1 | 0.88 | 6.1 | 2.3 | 3.9 | 1.5 |

At four jobs Metal saved 77.5% of the snapshot CPU time. Rust saved 75.6%. The
[individual runs](dolphin-core-data/mac-spatial.csv) use sampled process-tree
CPU time. Each run matched the corresponding pilot in all 69,828,592 decoded
samples and their masks across 480 TIFFs. Verification ran outside the timer.

We repeated the four-worker run on `499ca32` and `45f2aeb`. JAX CPU, Rust and
Metal each matched their own controls bit for bit across 69,828,592 samples and
the corresponding masks in 480 TIFFs. These
[checks](dolphin-core-data/mac-release.csv) are separate from the timed series.

### Which outputs changed?

The snapshot is the unmodified JAX CPU workflow. Shared GLRT runs use JAX CPU
to choose neighbors for a native solve. The last two rows treat purely
imaginary inputs as valid on both sides. Phase p99 is in microradians and the
maximum is in milliradians. Cycles counts pair samples after referencing. Mask
counts distinct pixels with a change in unwrapped support. Displacement and
rate count pixels exceeding 1 mm on any date and 1 mm/year respectively. All
rows have 78,805 common velocity pixels.

| Reference | Candidate | Phase p99 µrad | Max mrad | Cycles | Mask | Disp. | Max mm | Rate | Max mm/yr |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Snapshot | Demo JAX CPU | 0.00 | 0.000 | 0 | 0 | 0 | 0.000 | 0 | 0.000 |
| Snapshot | Rust | 7.61 | 176.516 | 15 | 1 | 5 | 27.745 | 6 | 17.880 |
| Snapshot | Metal | 15.21 | 176.516 | 15 | 4 | 5 | 27.745 | 6 | 17.880 |
| Snapshot | Rust, shared GLRT | 7.61 | 2.331 | 3 | 1 | 1 | 10.875 | 2 | 15.015 |
| Snapshot | Metal, shared GLRT | 15.20 | 1.220 | 3 | 4 | 1 | 10.875 | 2 | 15.015 |
| Rust | Metal | 7.62 | 2.159 | 0 | 3 | 0 | 0.120 | 0 | 0.079 |
| JAX CPU, complex mask | Rust, complex mask | 7.61 | 176.516 | 15 | 0 | 5 | 27.745 | 5 | 17.880 |
| JAX CPU, complex mask | Metal, complex mask | 15.21 | 176.516 | 15 | 1 | 5 | 27.745 | 5 | 17.880 |

The native solvers changed only one [GLRT
decision](dolphin-core-data/mac-spatial-glrt.csv) relative to JAX CPU in 85,749
supported windows. At output row 9, column 96 in T147-314879-IW1, JAX included
the sample three rows north and eight columns west. Rust excluded it. The
double-precision statistic using the stored moments was 0.000022 above the
cutoff, which also excludes it. This check describes the statistic. It cannot
determine the correct unwrap cycle.

We held the solver fixed and toggled that decision by using JAX CPU neighbors.
On each of three affected interferograms the only changed phasor was at
stitched row 9, column 372. The correlation changed at 249, 245 and 127 pixels
respectively. Replaying Whirlwind with only the changed correlations reproduced
all 12 altered cycles. Replacing the phasor alone reproduced none. Four
displacement pixels crossed 1 mm.

The remaining three cycles came from three other pairs. With the same JAX CPU
neighbors, changing just the phasor at the affected pixel added a cycle in July
and in the July to September pair, and removed one in the August to September
pair. Reverting the single sample reversed the change for either correlation
raster. The local phase changes were 57 to 106 microradians in magnitude. The
[swap records](dolphin-core-data/mac-spatial-swaps.csv) give the pairs, signs
and locations for both native solvers. All unmodified replays first had to
reproduce the saved phase on the valid footprint within 0.00001 radians.

Writing unrounded complex64 phases did not improve agreement across this grid.
With both sides at full precision and sharing JAX CPU neighbors, Rust and Metal
differed from JAX CPU at 5 and 14 unwrapped pair samples, respectively. With
the usual 12 mantissa bits, both differed at 3 samples. In a separate trial we
changed only the three 12-bit phase write sites in `single.py` and
`_phase_stripes.py` to 23 bits. Rounding the 500 full-precision linked phases
back to 12 bits reproduced every original sample. See [sizes and
errors](dolphin-core-data/mac-spatial-precision.csv) and [all
comparisons](dolphin-core-data/mac-spatial-checks.csv). This result supports
retaining the current default for this migration. Numerical agreement between
solvers cannot establish accuracy against ground truth.

## Completing linked phase tiles before writing

On the same full Sydney archive we compared the original repacking pass at
`953d82a` with complete tile rows written through the original GDAL creation
handles at `16d5a8c`. Both include pre-write compressed SLC checksums. Four
CubeCL workers share four logical CPUs, one GPU and a RAM-backed output
directory. Times are medians of three runs. Linked MB counts the 100 linked
phases. Total GB includes all 300 TIFFs. See [byte counts and
verification](dolphin-core-data/sydney-storage.csv).

| Host | Build | Wall s | Gain | CPU-s | RSS GiB | Linked MB | Total GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN25 | 953d82a | 227.8 | 1.00× | 753.4 | 8.21 | 1,034.0 | 7.954 |
| DNN25 | 16d5a8c | 174.5 | 1.31× | 558.4 | 6.29 | 1,034.0 | 7.964 |
| canis | 953d82a | 266.9 | 1.00× | 568.3 | 10.28 | 1,034.0 | 7.954 |
| canis | 16d5a8c | 168.1 | 1.59× | 406.9 | 6.58 | 1,034.0 | 7.964 |

These controls use `16d5a8c` for both backends. The benchmark fixes CPU
affinity within each row. Other work can share the same physical cores. Only
CubeCL with four CPUs is a three-run median here. Every other cell uses a
single run.

| Host | CPUs | Threads | JAX CUDA s | CubeCL s | JAX CPU-s | CubeCL CPU-s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN25 | 4 | 1 | 397.3 | 174.5 | 1,306.4 | 558.4 |
| canis | 4 | 1 | 313.1 | 168.1 | 1,025.7 | 406.9 |
| canis | 8 | 1 | 244.5 | 105.6 | 964.6 | 454.9 |
| canis | 8 | 2 | 245.7 | 103.9 | 973.1 | 445.3 |

Of 98 retained [full-scene runs](dolphin-core-data/sydney-pipeline.csv), 87
matched the individual solver controls bit for bit on all 6,521,587,005 samples
and masks per run. The other 11 had 48067399 sample differences confined to JAX
CUDA closure coherence. The maximum absolute change was 0.000488281. There were
no mask changes. See [the locations](dolphin-core-data/strict-audits.csv).

In the CSV, `cpu_s` and `mean_cores` use user plus system time for
waited-for children. This can miss a fork server that outlives its caller.
The table uses `sampled_mean_cores` and `sampled_tree_cpu_s`, summing the last seen cumulative
CPU time of each descendant sampled every 100 ms. This can miss short
processes and the final fraction of a second. Sampled peak RSS sums process memory and
can count shared pages more than once. GPU memory is total use on the
selected device sampled by `nvidia-smi` every 500 ms, including context
and allocator reservations. See [individual burst runs](dolphin-core-data/bursts.csv).
