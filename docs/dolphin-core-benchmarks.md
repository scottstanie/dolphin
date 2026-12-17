# Dolphin Core performance and numerical checks

The largest gains came from replacing JAX on **CPU** for the phase-linking
kernel. Comparing two GPU implementations is a different question. Full
runs also spend time reading, stitching, unwrapping and writing the products.
The reference is the Dolphin uncertainty branch, including its
uncommitted uncertainty work at the time of branching. See the [installation and backend guide](dolphin-core.md).

**DNN25 caution.** Repeated reads sometimes returned different bytes from
the same source file. We excluded failed runs, compared decoded outputs
and repeated the four-burst experiment on canis. Treat the DNN25 results
as provisional. See the [independent reads](dolphin-core-integrity.md#independent-hdf5-input-reads).

## What I would use

Keep the existing JAX default for production. For a new stack, try the
native backend with the current nodata convention and a fixed reference
pixel. Compare unwrap cycles and the estimated displacement before changing
neighbor selection. Start with the [four-burst example](dolphin-core.md#run-four-synthetic-bursts-through-velocity)
or follow the [configuration guide](dolphin-core.md) for real data.

* **CPU.** Rust passed the 10× phase-linking target on the median of every
  Linux case. The gains through velocity are smaller. The 45-date
  Palos Verdes case fell from 59.3 to 23.1 seconds.
* **GPU.** CubeCL ran on both Metal and CUDA. Against JAX CUDA the median
  Linux phase gain was 3.31×. On the small Mac scene, Rust CPU was faster
  through velocity than Metal with the same workflow.
* **Four full Sentinel-1 bursts on canis.** With four workers sharing four
  logical CPUs, the median through stitching was 380.4 s on JAX CUDA
  and 236.2 s on CubeCL. The [paired runs](dolphin-core-bursts.md#holding-four-cpus-fixed)
  used 1,067 and 609 CPU-seconds respectively. Four workers improved
  elapsed time over one, but used more CPU time on canis.
* **Scope.** Whirlwind dominated the full Sydney run through velocity. We
  left its solver unchanged. The comparison stops at Dolphin and excludes
  ISCE2. Further Whirlwind work would be a separate project.

The main phase comparison uses the same tested build (`3846dc4`) across
machines. The packaged core (`45f2aeb`) adds sampling optimizations. Its
[Mac replay](dolphin-core-data/release-gains.csv) gave median gains over
JAX CPU of 13.19× on Rust and 15.90× on Metal. The packaged build passed
the standalone and workflow checks on Linux. The full timing series for
that build was only repeated on the Mac. The [revision list](dolphin-core-setup.md)
identifies the builds for the other experiments.

## At a glance

**Did phase linking clear 10×?** We timed the public phase-linking call on the
same real input blocks with four fresh processes per backend and five
synchronized warm calls per process. A case is one host, stack and estimator
setup. The distribution below weights each case equally. The first count uses
the ratio of the two four-round medians. The last requires a gain above 10× in
every individual round. Ratios include the NumPy bridge and device transfers.
They exclude file I/O and downstream processing. See the
[rounds](dolphin-core-data/current-gains.csv) and [case
timings](dolphin-core-phase.md#phase-linking-on-identical-blocks).

| Host | Comparison | Cases | Low | Median | High | Above 10× | All rounds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux | JAX CPU to Rust | 13 | 10.28× | 23.09× | 36.61× | 13 | 12 |
| Linux | JAX CPU to CubeCL | 13 | 11.33× | 64.32× | 129.59× | 13 | 13 |
| Linux | JAX CUDA to CubeCL | 13 | 2.17× | 3.31× | 18.42× | 5 | 5 |
| Mac | JAX CPU to Rust | 7 | 10.43× | 12.05× | 15.60× | 7 | 6 |
| Mac | JAX CPU to CubeCL | 7 | 10.58× | 15.73× | 17.33× | 7 | 6 |

### Selected timings

| Run | Unit | JAX CPU | Rust CPU | CPU gain | JAX CUDA | CubeCL | GPU gain | CPU to CubeCL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tule 25 · Mac · EVD | ms | 89.89 | 8.47 | 10.61× | – | 8.08 | – | 11.13× |
| Tule 36 · canis · EVD | ms | 4,095.03 | 220.92 | 18.54× | 155.21 | 59.45 | 2.61× | 68.88× |
| Palos Verdes 45 · DNN25 · EVD | ms | 10,696.38 | 759.95 | 14.08× | 307.10 | 141.63 | 2.17× | 75.52× |
| Tule 25 · Mac · through velocity | s | 15.54 | 3.68 | 4.22× | – | 4.61 | – | 3.37× |
| NISAR 22 · canis · through velocity | s | 19.41 | 7.84 | 2.48× | 20.89 | 9.64 | 2.17× | 2.01× |
| Palos Verdes 45 · DNN25 · through velocity | s | 59.31 | 23.06 | 2.57× | 41.87 | 21.79 | 1.92× | 2.72× |
| Tule 434 · canis · through velocity | s | 616.69 | 247.24 | 2.49× | 515.49 | 226.75 | 2.27× | 2.72× |
| Sydney small · Mac · 4 × 25 · through velocity | s | 57.60 | 16.85 | 3.42× | – | 16.99 | – | 3.39× |
| Sydney crops · 4 × 25 · through stitching | s | 95.12 | 25.91 | 3.67× | 67.17 | 20.13 | 3.34× | 4.73× |
| Sydney full · 4 × 25 · through stitching | s | 1,638.51 | 303.35 | 5.40× | 1,206.04 | 220.22 | 5.48× | 7.44× |
| Sydney crops · 4 × 25 · through velocity | s | 177.46 | 75.47 | 2.35× | 153.07 | 67.44 | 2.27× | 2.63× |
| T077 · 3 × 25 · through velocity | s | 157.95 | 55.78 | 2.83× | 120.46 | 55.10 | 2.19× | 2.87× |
| Sydney full · 4 × 25 · through velocity | s | – | 2,007.46 | – | 3,137.25 | 1,886.72 | 1.66× | – |
| Tule 434 · 20 members + 5 groups · with cache on native paths | min | 88.29 | 31.26 | 2.82× | – | 32.56 | – | 2.71× |

The JAX columns here use the original snapshot. CPU gain compares JAX CPU with
Rayon. GPU gain compares JAX CUDA with CubeCL CUDA. The last column compares
JAX CPU to CubeCL on the available GPU, including Metal on Mac. The first three
rows isolate phase linking. Each of these rows combines four process medians
from the [cross-host replay](dolphin-core-phase.md#phase-linking-on-identical-blocks). Workflow rows
include the pipeline up to the named product and use Rust inversion when
applicable. The Mac workflow also writes sampling factors. The short NISAR and
Palos Verdes through-velocity results are medians of [six CLI
runs](dolphin-core-linux.md#six-cli-runs-per-backend-with-the-original-mask). Sydney uses the
default GDAL reader and LZW output. See the controlled runs below to separate
shared I/O changes from the solver choice.

**For a migration check**, keep JAX CPU neighbor selection first. With the
default GDAL mask on the 434-date stack, CubeCL differed from original JAX CPU
by more than 1 mm on at least one date at 83 of 47,650 velocity-valid pixels.
Using the JAX CPU neighbor test reduced this to 19, with a maximum difference
of 24.03 mm. Rust CPU had 72 such pixels with native selection. Against
original JAX CUDA, CubeCL had 100. A change on an early pair can persist across
hundreds of dates. See the [default-mask
results](dolphin-core-data/default-masks.csv), the [cycle
replay](dolphin-core-accuracy.md#whirlwind-cycle-differences) and [uncertainty
checks](dolphin-core-accuracy.md#why-the-uncertainty-masks-changed). The [mask
replay](dolphin-core-accuracy.md#when-a-zero-real-component-changes-the-time-series) isolates the
effect of the optional change in nodata handling.

### Parallel bursts

**Four full bursts, 25 dates, one GPU.** With four logical CPUs on DNN25, both
implementations averaged just over three busy cores. The shorter CubeCL run
saved roughly half the CPU seconds through stitching. The two rows below
compare solvers using the same reader and output codec within each row, with
the new checks on writes. They include shared workflow changes on both sides.
See [the burst study](dolphin-core-bursts.md#four-bursts-on-four-logical-cpus).

| I/O | JAX CUDA s | CubeCL s | Gain | JAX CPU-s | CubeCL CPU-s | CPU saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GDAL + LZW | 562.4 | 290.8 | 1.93× | 1,920.2 | 982.6 | 49% |
| Direct HDF5 + ZSTD | 442.5 | 204.5 | 2.16× | 1,492.2 | 673.9 | 55% |

**Through velocity on eight logical CPUs.** On the full Sydney grid, GDAL and
LZW took 1,259.9 s through stitching with snapshot JAX CUDA, 489.9 s with demo
JAX CUDA and 206.7 s with CubeCL. That is 6.10× from the snapshot and 2.37×
between demo backends. Whirlwind used 25.6 of the 31.4 minutes on CubeCL. Total
speedups from the same two controls were 1.66× and 1.15×. These are [single
runs through
velocity](dolphin-core-bursts.md#full-sydney-archive-through-velocity)
including four concurrent unwrapping jobs across 69 pairs.

**Small Sydney crops on the Mac.** With four workers, the full run through
velocity took 186.4 CPU-seconds on the original JAX CPU code, 116.4 on demo JAX
CPU, 45.4 on Rust and 41.9 on Metal. Both native paths ran fastest with 1
worker. These medians use 480 by 1,056 pixels per burst. See the [Mac controls
and reference differences](dolphin-core-bursts.md#four-sydney-crops-on-metal).

## I/O and validation

The Python call into GDAL was a small cost in the [window-read profile](dolphin-core-io.md).
Reusing the dataset reduced the time for the T077 HDF5 test from 14.60 s
to 5.36 s in Python. The corresponding Rust times were 14.24 s and 5.74 s.
On the full Sydney burst, [reusing the last chunk column](dolphin-core-io.md#reuse-one-hdf5-chunk-column)
saved 1.70 GB of compressed reads. [Packing complete tile rows](dolphin-core-io.md#write-the-linked-phases-once)
also avoided a separate rewrite. The direct reader stays optional.

We excluded damaged output from the timings. On DNN25 we observed eight
bytes change after the initial read-back of a RAM-backed TIFF. The cause
is unresolved. [Check the saved files](dolphin-core.md#verify-an-installation)
before using them, and confirm important DNN25 results independently. See
[the repeated checks](dolphin-core-integrity.md#what-the-delayed-read-caught).

## Find the measurements

| Section | What it covers |
| --- | --- |
| [Phase linking](dolphin-core-phase.md) | Synchronized block timings, CPU use and convergence |
| [Sarlet on the Mac](dolphin-core-mac.md) | 25 dates, sampling factors, ensembles and the native-only environment |
| [Linux workflows](dolphin-core-linux.md) | New Zealand NISAR, Palos Verdes and 434-date Tule Pond |
| [Parallel Sentinel-1](dolphin-core-bursts.md) | Fixed CPU budgets, spatial stitching and Whirlwind |
| [Numerical checks](dolphin-core-accuracy.md) | Phase outliers, displacement, rate and uncertainty |
| [I/O profile](dolphin-core-io.md) | GDAL reuse, HDF5 chunks, compression and caching |
| [Read-back checks](dolphin-core-integrity.md) | Excluded runs, controls and delayed verification |
| [Experimental setup](dolphin-core-setup.md) | Hardware, input stacks and code snapshots |
| [Reproduction commands](dolphin-core-reproduce.md) | Scripts, arguments and comparisons |
