# Real Linux workflows

[Benchmark summary](dolphin-core-benchmarks.md) · [Backend guide](dolphin-core.md)

Jump to the [CLI comparison](#six-cli-runs-per-backend-with-the-original-mask) or the [434-date uncertainty study](#tule-pond-with-434-dates-and-20-ensemble-members).

Times are seconds for one fresh CLI run on each backend through velocity. The
short stacks use rectangular support and two forward neighbors. NISAR uses a 25
× 13 window with 8 × 4 strides. Palos Verdes uses a 9 × 23 window with 2 × 6
strides. The 434-date Tule Pond stack uses 11 overlapping segments, GLRT, an 11
× 23 window, 3 × 6 strides and three forward neighbors.

| Scene, dates | Run | JAX CPU | Rust CPU | JAX CUDA | CubeCL CUDA |
| --- | --- | ---: | ---: | ---: | ---: |
| NISAR, 22 | JAX snapshot | 20.95 | – | 20.39 | – |
| NISAR, 22 | EVD | 19.42 | 8.11 | 20.24 | 9.53 |
| NISAR, 22 | EMI + bounds + grid | 28.30 | 9.40 | 31.05 | 11.48 |
| NISAR, 22 | EVD + L2 | 21.28 | 8.18 | – | 9.68 |
| NISAR, 22 | 3 members + grid | 136.11 | 30.26 | – | 31.06 |
| NISAR, 22 | 30 members | 167.79 | 51.58 | – | 55.00 |
| NISAR, 22 | EVD with JAX L1 | – | 8.72 | – | 10.97 |
| Palos Verdes, 45 | JAX snapshot | 55.37 | – | 39.16 | – |
| Palos Verdes, 45 | EVD | 54.53 | 23.44 | 39.50 | 21.84 |
| Palos Verdes, 45 | EMI + bounds + grid | 199.60 | 42.44 | 165.59 | 43.39 |
| Palos Verdes, 45 | EVD + L2 | 78.62 | 23.74 | – | 21.81 |
| Palos Verdes, 45 | 3 members + grid | 351.62 | 125.54 | – | 122.22 |
| Palos Verdes, 45 | 30 members | 614.51 | 260.83 | – | 237.75 |
| Palos Verdes, 45 | EVD with JAX L1 | – | 25.95 | – | 23.64 |
| Tule, 434 | JAX snapshot | 616.69 | – | 515.49 | – |
| Tule, 434 | EVD | 591.68 | 247.24 | 495.66 | 226.75 |
| Tule, 434 | EVD + JAX CPU GLRT | – | 256.95 | – | 232.74 |
| Tule, 434 | EVD + bounds + grid | 1,321.57 | – | – | 480.05 |
| Tule, 434 | EVD with JAX L1 | – | – | – | 249.12 |

The snapshot runs use the original uncertainty code. EVD and EMI use Whirlwind,
then Rust L1 with native linking and JAX L1 with JAX linking. L2 changes the
inversion method. The separate JAX L1 rows keep the old inversion with native
phase linking. JAX GPU runs can also use CUDA for inversion. Bounds refers to
the Fisher CRLB. Grid adds nine sampling factors per date. Each case uses six
logical CPUs, three threads per worker and one worker unless replicates are
enabled. The small replicate tests use three ensemble members, four jackknife
groups, two workers, Fisher bounds and the grid.

Linux runs set `NUMPY_MADVISE_HUGEPAGE=0` for every backend. On DNN25 an
earlier 45-date JAX CUDA control took 1.91 s with 1,220 additional system-wide
compaction stalls versus 0.30 s and no additional stalls with this process
option. CubeCL was about 0.16 s in both cases. No host-wide memory setting was
changed. These measurements use shared machines, local file caches and separate
GPU processes. In particular, longer workflow timings are single observations,
so small differences need replication.

## Six CLI runs per backend with the original mask

Each variant runs once in each position of the six rounds. Each invocation
starts a new process and writes fresh products through velocity. The two
snapshot controls use the uncertainty branch at `6d125ea`. The other four runs
use the same current Python source and default GDAL mask. Rust CPU and CubeCL
use the current wheels for phase linking and L1 inversion. Each invocation is
pinned to six logical CPUs and has one three-thread worker and three Whirlwind
threads. The measurement shares storage and memory bandwidth with larger
studies on separate CPU and GPU devices. We did not clear the system file
cache.

Elapsed time covers the Dolphin subprocess. GNU time also measures the small
harness in the CPU and memory columns. Peak RSS is the largest single-process
high-water mark across all six trials, in GiB. CPU seconds include children.
Mean cores is the median ratio of CPU seconds to elapsed time. See [every
run](dolphin-core-data/observed-rounds.csv).

| Scene, dates | Backend | Median (s) | Min | Max | CPU (s) | Mean cores | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | Snapshot CPU | 19.41 | 19.34 | 20.52 | 30.05 | 1.54 | 2.22 |
| NISAR, 22 | JAX CPU | 19.24 | 18.98 | 19.68 | 29.30 | 1.53 | 2.32 |
| NISAR, 22 | Rust CPU | 7.84 | 7.63 | 8.19 | 12.37 | 1.58 | 0.57 |
| NISAR, 22 | Snapshot CUDA | 20.89 | 20.32 | 23.16 | 35.41 | 1.69 | 1.54 |
| NISAR, 22 | JAX CUDA | 20.22 | 20.07 | 21.04 | 34.61 | 1.71 | 1.64 |
| NISAR, 22 | CubeCL CUDA | 9.64 | 9.43 | 11.24 | 14.04 | 1.44 | 0.82 |
| Palos Verdes, 45 | Snapshot CPU | 59.31 | 57.56 | 62.40 | 110.53 | 1.88 | 5.94 |
| Palos Verdes, 45 | JAX CPU | 59.99 | 54.68 | 65.77 | 112.82 | 1.87 | 6.23 |
| Palos Verdes, 45 | Rust CPU | 23.06 | 22.10 | 23.98 | 50.38 | 2.19 | 0.78 |
| Palos Verdes, 45 | Snapshot CUDA | 41.87 | 39.84 | 43.70 | 63.30 | 1.52 | 1.96 |
| Palos Verdes, 45 | JAX CUDA | 41.81 | 39.91 | 45.16 | 62.01 | 1.47 | 2.21 |
| Palos Verdes, 45 | CubeCL CUDA | 21.79 | 20.56 | 22.21 | 44.19 | 2.03 | 1.02 |

The first gain compares the two elapsed medians. Low and high are the smallest
and largest gains pairing runs from the same round. CPU saving compares the
medians of user plus system CPU time.

| Scene, dates | Comparison | Gain | Low | High | CPU saving |
| --- | --- | ---: | ---: | ---: | ---: |
| NISAR, 22 | Snapshot CPU to Rust | 2.48× | 2.46× | 2.55× | 58.8% |
| NISAR, 22 | Snapshot CUDA to CubeCL | 2.17× | 2.06× | 2.28× | 60.3% |
| NISAR, 22 | JAX CPU to Rust | 2.45× | 2.36× | 2.58× | 57.8% |
| NISAR, 22 | JAX CUDA to CubeCL | 2.10× | 1.81× | 2.16× | 59.4% |
| Palos Verdes, 45 | Snapshot CPU to Rust | 2.57× | 2.43× | 2.69× | 54.4% |
| Palos Verdes, 45 | Snapshot CUDA to CubeCL | 1.92× | 1.87× | 2.13× | 30.2% |
| Palos Verdes, 45 | JAX CPU to Rust | 2.60× | 2.47× | 2.77× | 55.3% |
| Palos Verdes, 45 | JAX CUDA to CubeCL | 1.92× | 1.87× | 2.20× | 28.7% |

Dolphin's log gives these stage medians in seconds. Outside covers startup and
shutdown. Wrapped includes reads, scatterer selection, phase linking and
compression. Finish includes inversion and velocity. Timers are rounded to 0.01
s. Independent medians need not add to the median elapsed time.

| Scene, dates | Backend | Outside | Wrapped | Stitch | Unwrap | Finish |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | Snapshot CPU | 3.26 | 10.80 | 0.37 | 3.73 | 1.27 |
| NISAR, 22 | JAX CPU | 2.62 | 11.60 | 0.33 | 3.52 | 1.13 |
| NISAR, 22 | Rust CPU | 2.14 | 1.44 | 0.30 | 3.53 | 0.40 |
| NISAR, 22 | Snapshot CUDA | 3.47 | 9.39 | 0.36 | 3.87 | 3.62 |
| NISAR, 22 | JAX CUDA | 2.81 | 9.75 | 0.33 | 3.50 | 3.79 |
| NISAR, 22 | CubeCL CUDA | 2.31 | 3.03 | 0.31 | 3.56 | 0.40 |
| Palos Verdes, 45 | Snapshot CPU | 4.71 | 35.39 | 1.23 | 13.24 | 4.54 |
| Palos Verdes, 45 | JAX CPU | 4.19 | 36.80 | 1.06 | 12.54 | 4.79 |
| Palos Verdes, 45 | Rust CPU | 3.09 | 5.54 | 0.89 | 12.16 | 1.31 |
| Palos Verdes, 45 | Snapshot CUDA | 4.74 | 19.12 | 1.19 | 13.20 | 3.52 |
| Palos Verdes, 45 | JAX CUDA | 4.21 | 20.25 | 1.04 | 12.63 | 3.71 |
| Palos Verdes, 45 | CubeCL CUDA | 3.24 | 4.04 | 0.88 | 12.29 | 1.28 |

For the first round we compared all common valid samples after spatial
referencing. These columns count displacements differing by more than 1 mm and
rates differing by more than 1 mm/year. Maxima use the same units. Masks count
validity changes across both outputs. The [full
comparison](dolphin-core-data/quality.csv) includes the controls from the same
source tree under `vector-observed`.

| Scene, dates | Comparison | Disp. > 1 | Rate > 1 | Max disp. | Max rate | Masks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | Snapshot CPU to Rust | 0 | 0 | 0.0021 | 0.0013 | 0 |
| NISAR, 22 | Snapshot CUDA to CubeCL | 2 | 1 | 1.2984 | 1.0289 | 0 |
| NISAR, 22 | JAX CPU to Rust | 0 | 0 | 0.0021 | 0.0013 | 0 |
| NISAR, 22 | JAX CUDA to CubeCL | 2 | 1 | 1.2984 | 1.0289 | 0 |
| Palos Verdes, 45 | Snapshot CPU to Rust | 0 | 0 | 0.0007 | 0.0005 | 0 |
| Palos Verdes, 45 | Snapshot CUDA to CubeCL | 27 | 2 | 2.7813 | 9.9633 | 0 |
| Palos Verdes, 45 | JAX CPU to Rust | 0 | 0 | 0.0007 | 0.0005 | 0 |
| Palos Verdes, 45 | JAX CUDA to CubeCL | 27 | 2 | 2.7813 | 9.9633 | 0 |

We also decoded every TIFF in rounds 2–6 against the same variant's first run.
Equal is the number of exact replays out of five. The remaining columns count
files compared, bands with changes, pixels with different bits and pixels with
different masks, summed over the five comparisons. This includes nodata
payloads and all intermediate products. See
[repeatability](dolphin-core-data/observed-stability.csv).

| Scene, dates | Backend | Equal | Files | Bands changed | Pixels changed | Masks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | Snapshot CPU | 5 | 1,240 | 0 | 0 | 0 |
| NISAR, 22 | JAX CPU | 5 | 1,240 | 0 | 0 | 0 |
| NISAR, 22 | Rust CPU | 5 | 1,240 | 0 | 0 | 0 |
| NISAR, 22 | Snapshot CUDA | 4 | 1,240 | 2 | 8,454 | 0 |
| NISAR, 22 | JAX CUDA | 4 | 1,240 | 2 | 8,454 | 0 |
| NISAR, 22 | CubeCL CUDA | 5 | 1,240 | 0 | 0 | 0 |
| Palos Verdes, 45 | Snapshot CPU | 5 | 2,505 | 0 | 0 | 0 |
| Palos Verdes, 45 | JAX CPU | 5 | 2,505 | 0 | 0 | 0 |
| Palos Verdes, 45 | Rust CPU | 5 | 2,505 | 0 | 0 | 0 |
| Palos Verdes, 45 | Snapshot CUDA | 5 | 2,505 | 0 | 0 | 0 |
| Palos Verdes, 45 | JAX CUDA | 5 | 2,505 | 0 | 0 | 0 |
| Palos Verdes, 45 | CubeCL CUDA | 5 | 2,505 | 0 | 0 | 0 |

These were the only changing outputs among the repeated invocations. The [band
audit](dolphin-core-data/observed-variation.csv) records each affected band and
the largest absolute finite difference. Separate copies of a diagnostic at
different stages are counted separately.

| Scene | Variant | Round | Product | Bands | Samples | Max |
| --- | --- | --- | --- | ---: | ---: | ---: |
| NISAR, 22 | jaxgpu | 3 | closure_phase_coh | 2 | 8,454 | 0.0004882812 |
| NISAR, 22 | origjaxgpu | 5 | closure_phase_coh | 2 | 8,454 | 0.0004882812 |

### Where displacements changed

Cycles counts pixel locations with an unwrapped difference over π after spatial
referencing. Masks counts locations with a change in unwrapped validity. Pixels
counts locations differing in displacement by over 1 mm on at least one date.
Samples counts every such pixel and date. At masks counts how many of those
samples are at locations where an unwrapped mask changed. Rate uses a threshold
of 1 mm/year. Max outside is the largest displacement difference in mm away
from mask changes.

| Scene | Comparison | Mask | Cycles | Masks | Pixels | Samples | At masks | Rate | Max outside |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | Snapshot CPU to Rust | GDAL | 0 | 0 | 0 | 0 | 0 | 0 | 0.0021 |
| NISAR, 22 | Snapshot CUDA to CubeCL | GDAL | 0 | 1 | 1 | 2 | 2 | 1 | 0.1603 |
| NISAR, 22 | Snapshot CPU to CubeCL | GDAL | 0 | 0 | 0 | 0 | 0 | 0 | 0.0021 |
| NISAR, 22 | JAX CPU to Rust | Both | 0 | 0 | 0 | 0 | 0 | 0 | 0.0021 |
| NISAR, 22 | JAX CUDA to CubeCL | Both | 0 | 0 | 0 | 0 | 0 | 0 | 0.1603 |
| NISAR, 22 | JAX CPU to CubeCL | Both | 0 | 0 | 0 | 0 | 0 | 0 | 0.0021 |
| Palos Verdes, 45 | Snapshot CPU to Rust | GDAL | 0 | 0 | 0 | 0 | 0 | 0 | 0.0007 |
| Palos Verdes, 45 | Snapshot CUDA to CubeCL | GDAL | 10 | 2 | 1 | 27 | 27 | 2 | 0.4700 |
| Palos Verdes, 45 | Snapshot CPU to CubeCL | GDAL | 10 | 0 | 0 | 0 | 0 | 1 | 0.4698 |
| Palos Verdes, 45 | JAX CPU to Rust | Both | 0 | 0 | 0 | 0 | 0 | 0 | 0.0007 |
| Palos Verdes, 45 | JAX CUDA to CubeCL | Both | 10 | 0 | 0 | 0 | 0 | 1 | 0.4700 |
| Palos Verdes, 45 | JAX CPU to CubeCL | Both | 10 | 0 | 0 | 0 | 0 | 1 | 0.4698 |

In the two snapshot CUDA comparisons all 29 displacement differences above 1 mm
were concentrated at 2 pixel locations with changed unwrapped validity. All 3
newly valid unwrapped samples had an imaginary-only input on the masked side.
Even with a common nodata policy, one backend can produce an exactly zero real
component where another gives a tiny nonzero value. See the [per-case
counts](dolphin-core-data/observed-cycles.csv) and the [mask
experiment](dolphin-core-accuracy.md#when-a-zero-real-component-changes-the-time-series).

With both GPU solvers using `--keep-pure-imaginary`, we found 0 mask changes, 0
displacement samples above 1 mm and 1 rate pixels above 1 mm/year on these two
scenes. This option changes the original convention, which can affect long time
series at other locations.

## Original 30-member case studies

These segmented studies restore the original replicate counts. The New Zealand
NISAR case uses six workers on 18 logical CPUs. Palos Verdes uses four on 12
logical CPUs. Each worker has three Rayon threads. The snapshot comparison
paired JAX on `6d125ea` with the earlier native implementation at `41eff76`.
The current comparison uses the same demo branch for all methods. Times in
seconds include the observed stack, 30 ensemble members and date jackknife
groups. The gain compares JAX CPU with CubeCL.

| Scene | Comparison | Groups | JAX CPU | Rust CPU | CubeCL | Gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | Snapshot control | 7 | 155.17 | 55.18 | 51.26 | 3.03× |
| NISAR, 22 | Current control | 7 | 167.79 | 51.58 | 55.00 | 3.05× |
| Palos Verdes, 45 | Snapshot control | 9 | 653.68 | 264.26 | 304.11 | 2.15× |
| Palos Verdes, 45 | Current control | 9 | 614.51 | 260.83 | 237.75 | 2.58× |

## Two workers and 30 members on the demo branch

We ran the same 30-member and date-jackknife plans on the original mask with
two workers sharing six logical CPUs and one GPU. The original snapshot uses
streaming reads. Each current backend ran twice, with streamed and cached
simulation inputs. Each trial used its own JAX cache directory and seed 2638.
Times include observed processing, simulations, member solves, jackknife
groups, writing and process startup. CPU times also include the timing harness.
These are single runs on shared hosts. See [individual
timings](dolphin-core-data/observed-ensemble.csv).

Cache gain compares elapsed time within a row. Overall gain compares the
original streaming snapshot to the cached run. The last column counts TIFFs
across both sets of products after confirming all decoded bands and masks agree
between streamed and cached runs on the same backend.

| Scene | Backend | Stream (s) | CPU (s) | Cache (s) | CPU (s) | Cache gain | Overall gain | Exact files |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | Snapshot CPU | 429.9 | 820.9 | – | – | – | – | – |
| NISAR, 22 | JAX CPU | 415.7 | 786.7 | 415.8 | 801.3 | 1.00× | 1.03× | 13,922 |
| NISAR, 22 | Rust | 118.8 | 347.6 | 120.0 | 348.9 | 0.99× | 3.58× | 13,922 |
| NISAR, 22 | CubeCL | 109.5 | 338.5 | 109.9 | 322.7 | 1.00× | 3.91× | 13,922 |
| Palos Verdes, 45 | Snapshot CPU | 1,224.7 | 3,620.7 | – | – | – | – | – |
| Palos Verdes, 45 | JAX CPU | 1,249.9 | 3,651.4 | 1,185.5 | 3,417.7 | 1.05× | 1.03× | 7,946 |
| Palos Verdes, 45 | Rust | 463.6 | 1,775.8 | 473.2 | 1,780.6 | 0.98× | 2.59× | 7,946 |
| Palos Verdes, 45 | CubeCL | 417.3 | 1,528.4 | 402.6 | 1,471.5 | 1.04× | 3.04× | 7,946 |

The first group of comparisons uses the same streaming input as the snapshot.
Current JAX comparisons use the cache on both sides. Counts measure sample
differences exceeding 1 mm for displacement or 1 mm/year for velocity. SD
columns use the same respective thresholds for standard deviations. Masks count
changes in validity across those five outputs. Counts refers to changes in the
number of contributing ensemble members per date or velocity pixel.

| Scene | Control | Candidate | Disp. | Rate | Disp. SD | Rate SD | Jackknife SD | Masks | Counts |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 | Snapshot | JAX CPU | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| NISAR, 22 | Snapshot | Rust | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| NISAR, 22 | Current JAX | Rust | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| NISAR, 22 | Snapshot | CubeCL | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| NISAR, 22 | Current JAX | CubeCL | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Palos Verdes, 45 | Snapshot | JAX CPU | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Palos Verdes, 45 | Snapshot | Rust | 2 | 2 | 57 | 63 | 10 | 0 | 0 |
| Palos Verdes, 45 | Current JAX | Rust | 2 | 2 | 57 | 63 | 10 | 0 | 0 |
| Palos Verdes, 45 | Snapshot | CubeCL | 0 | 0 | 92 | 60 | 10 | 0 | 0 |
| Palos Verdes, 45 | Current JAX | CubeCL | 0 | 0 | 92 | 60 | 10 | 0 | 0 |

## Tule Pond with 434 dates and 20 ensemble members

We used the 11 overlapping segments of the original canis study with five
delete-group jackknife runs and 20 ensemble members. Each run processed the
observations and all 25 replicates through velocity on 18 logical CPUs, with
six workers, EVD, Whirlwind and L1. Every run used the same reference at row
135, column 70. The 20 simulations used seed 2638 with shared noise, matched
amplitude and four batches of five. Each completed run produced 8,660 member
displacement maps plus the observed, jackknife and uncertainty products.

Times in the following table are minutes. Total includes setup and
summarization. Log boundaries separate preparing the input cache, simulating
observations and processing members, with about one second resolution per
batch. CPU sums user and system time for the command and its children. Both
means that a zero sample must have both complex components zero. GDAL is the
default snapshot mask. See the [stage and batch times in
seconds](dolphin-core-data/tule-stages.csv).

| Backend | Mask | Cache | Total | Observed | Setup cache | Simulate | Members | Jackknife | Other | CPU |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original JAX CPU | GDAL | No | 88.29 | 2.71 | 0.00 | 40.88 | 36.50 | 7.38 | 0.81 | 660.4 |
| JAX CPU | GDAL | Yes | 55.34 | 2.63 | 0.20 | 5.67 | 38.98 | 7.14 | 0.72 | 475.9 |
| Rust CPU | GDAL | Yes | 35.35 | 1.20 | 0.22 | 7.23 | 22.25 | 3.75 | 0.71 | 196.9 |
| CubeCL | GDAL | Yes | 24.80 | 1.04 | 0.20 | 5.99 | 14.38 | 2.59 | 0.60 | 154.7 |
| JAX CPU | Both | No | 84.73 | 2.60 | 0.00 | 40.49 | 34.17 | 6.85 | 0.61 | 632.6 |
| Rust CPU | Both | No | 63.15 | 1.24 | 0.00 | 41.86 | 16.53 | 2.97 | 0.56 | 388.8 |
| CubeCL | Both | No | 57.69 | 1.11 | 0.00 | 40.61 | 12.69 | 2.71 | 0.57 | 353.0 |
| CubeCL + JAX GLRT | Both | No | 58.30 | 1.14 | 0.00 | 40.89 | 12.95 | 2.74 | 0.58 | 358.9 |
| CubeCL | Both | Yes | 26.91 | 1.02 | 0.20 | 8.35 | 13.99 | 2.76 | 0.58 | 154.1 |
| Rust · ce15f22 | GDAL | Yes | 31.26 | 1.13 | 0.20 | 5.89 | 19.85 | 3.54 | 0.64 | 193.0 |
| CubeCL · ce15f22 | GDAL | Yes | 32.56 | 1.13 | 0.23 | 9.52 | 17.89 | 3.19 | 0.59 | 164.0 |
| CubeCL + JAX GLRT · ce15f22 | GDAL | Yes | 28.93 | 1.22 | 0.20 | 7.28 | 16.76 | 2.87 | 0.59 | 161.2 |

With GDAL masks the combined gain from original JAX CPU to cached CubeCL was
**3.56×**. When both paths shared decoded inputs the gain was **2.23×**. The
cache setup cost is included once in each cached time.

We repeated the cached native studies with the `ce15f22` checkout. Within each
backend we checked the updated build against the earlier cached workflow. All
5,833,817,760 decoded samples across 106,012 files matched exactly.

With the two-component mask held fixed on CubeCL, the observed input cache cut
preparation of all four batches from 40.61 to 8.55 minutes including initial
decode. The whole study sped up by 2.14×. The two runs matched exactly on
2,916,908,880 decoded samples in 53,006 TIFFs.

### Fitted steps at the fault crossings

This comparison uses the archived December 15 JAX CPU analysis as the common
reference. It used ten workers and the same input files, segment plan,
reference and simulation settings. We repeated the original crossing analysis
and compared the estimates before rounding. Each zone column gives the largest
change in any of the five fitted steps, in mm. The last three columns give the
maximum absolute change over all four zones in ensemble step standard
deviation, jackknife step standard deviation and pointwise ensemble standard
deviation, also in mm. The counts in parentheses are crossings.

| Run | Peak (20) | Section (58) | North (9) | South (9) | Step SD | Jackknife SD | Series SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original JAX CPU · GDAL | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00176 | 0.00000 | 0.01510 |
| JAX CPU · GDAL · cached | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00176 | 0.00000 | 0.01510 |
| Rust CPU · GDAL · cached | 0.00002 | 0.00010 | 1.11715 | 0.00003 | 0.00174 | 0.00032 | 0.01510 |
| CubeCL · GDAL · cached | 0.00002 | 0.00010 | 1.11715 | 0.00003 | 0.00174 | 0.00032 | 0.01509 |
| JAX CPU · both | 0.00083 | 0.00056 | 0.00061 | 0.00163 | 0.00168 | 0.00811 | 0.01519 |
| Rust CPU · both | 0.00085 | 0.00059 | 1.11697 | 0.00160 | 0.00166 | 0.00794 | 0.01519 |
| CubeCL · both | 0.00084 | 0.00059 | 1.11697 | 0.00160 | 0.00166 | 0.00793 | 0.01518 |
| CubeCL + JAX GLRT · both | 0.00083 | 0.00056 | 0.00066 | 0.00160 | 0.00167 | 0.00807 | 0.01518 |
| CubeCL · both · cached | 0.00084 | 0.00059 | 1.11697 | 0.00160 | 0.00166 | 0.00793 | 0.01518 |
| Rust · ce15f22 · GDAL · cached | 0.00002 | 0.00010 | 1.11715 | 0.00003 | 0.00174 | 0.00032 | 0.01510 |
| CubeCL · ce15f22 · GDAL · cached | 0.00002 | 0.00010 | 1.11715 | 0.00003 | 0.00174 | 0.00032 | 0.01509 |
| CubeCL + JAX GLRT · ce15f22 · GDAL · cached | 0.00001 | 0.00001 | 0.00015 | 0.00003 | 0.00176 | 0.00005 | 0.01509 |

The [full comparisons](dolphin-core-data/tule-zones.csv) include root mean
square changes, individual members and step estimates. The [single-pixel
replay](dolphin-core-accuracy.md#effect-on-the-tule-pond-crossing-estimates) traces the larger northern
change in the two-component run.

### Uncertainty across the full grid

The counts below are sample differences exceeding 1 mm for displacement and its
ensemble standard deviation, or 1 mm/year for velocity and its standard
deviations. A pixel can contribute once per date. The Masks column counts
samples with a different validity mask over those five products. The Counts
column records changes in the number of finite ensemble members over all dates
and velocity. The [product comparisons](dolphin-core-data/quality.csv) include
maxima over all valid samples and percentiles from every eighth sample.

| Comparison | Disp. | Rate | Disp. SD | Rate SD | Jackknife SD | Masks | Counts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Archive to CubeCL · both | 21,897 | 21 | 63,929 | 0 | 17 | 0 | 0 |
| Archive to snapshot | 0 | 0 | 15,046 | 0 | 0 | 0 | 0 |
| Snapshot to cached JAX | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Snapshot to Rust | 12,717 | 13 | 47,805 | 0 | 12 | 0 | 0 |
| Snapshot to CubeCL | 14,862 | 17 | 46,744 | 0 | 17 | 0 | 0 |
| Cached JAX to CubeCL | 14,862 | 17 | 46,744 | 0 | 17 | 0 | 0 |
| Both · JAX to CubeCL | 13,731 | 17 | 46,676 | 0 | 17 | 0 | 0 |
| Both · JAX to shared GLRT | 2,486 | 4 | 2,263 | 0 | 5 | 0 | 0 |
| Archive to CubeCL · ce15f22 | 14,862 | 17 | 60,688 | 0 | 17 | 0 | 0 |
| Archive to CubeCL + JAX GLRT · ce15f22 | 3,617 | 4 | 15,603 | 0 | 5 | 0 | 0 |
| Snapshot to CubeCL + JAX GLRT | 3,617 | 4 | 2,344 | 0 | 5 | 0 | 0 |
| Only neighbor selection | 11,245 | 13 | 45,066 | 0 | 12 | 0 | 0 |
