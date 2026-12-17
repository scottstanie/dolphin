# Dolphin Core performance and numerical checks

The largest gains came from replacing JAX on **CPU** for the phase-linking
kernel. Comparing two GPU implementations is a different question. Full
runs also spend time reading, stitching, unwrapping and writing the products.
The reference is the Dolphin uncertainty branch, including its
uncommitted uncertainty work at the time of branching. See the [installation and backend guide](dolphin-core.md).

## At a glance

**Did phase linking clear 10×?** We timed the public phase-linking call on the
same real input blocks with four fresh processes per backend and five
synchronized warm calls per process. A case is one host, stack and estimator
setup. The distribution below weights each case equally. The first count uses
the ratio of the two four-round medians. The last requires a gain above 10× in
every individual round. Ratios include the NumPy bridge and device transfers.
They exclude file I/O and downstream processing. See the
[rounds](dolphin-core-data/vector-gains.csv) and [case
timings](#current-wheels-on-the-same-phase-blocks).

| Host | Comparison | Cases | Low | Median | High | Above 10× | All rounds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux | JAX CPU to Rust | 13 | 12.53× | 20.67× | 35.83× | 13 | 13 |
| Linux | JAX CPU to CubeCL | 13 | 13.39× | 44.34× | 129.41× | 13 | 13 |
| Linux | JAX CUDA to CubeCL | 13 | 1.68× | 3.11× | 18.43× | 4 | 4 |
| Mac | JAX CPU to Rust | 7 | 5.44× | 6.61× | 8.52× | 0 | 0 |
| Mac | JAX CPU to CubeCL | 7 | 6.31× | 8.71× | 16.37× | 3 | 3 |

### Selected timings

| Run | Unit | JAX CPU | Rust CPU | CPU gain | JAX CUDA | CubeCL | GPU gain | CPU to CubeCL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tule 25 · Mac · EVD | ms | 125.39 | 23.04 | 5.44× | – | 19.86 | – | 6.31× |
| Tule 36 · canis · EVD | ms | 4,388.85 | 189.72 | 23.13× | 162.52 | 60.33 | 2.69× | 72.74× |
| Palos Verdes 45 · DNN25 · EVD | ms | 10,531.86 | 622.87 | 16.91× | 303.12 | 148.71 | 2.04× | 70.82× |
| Tule 25 · Mac · through velocity | s | 15.54 | 3.68 | 4.22× | – | 4.61 | – | 3.37× |
| NISAR 22 · canis · through velocity | s | 20.95 | 8.11 | 2.58× | 20.39 | 9.53 | 2.14× | 2.20× |
| Palos Verdes 45 · DNN25 · through velocity | s | 55.37 | 22.85 | 2.42× | 39.16 | 21.02 | 1.86× | 2.63× |
| Tule 434 · canis · through velocity | s | 616.69 | 247.24 | 2.49× | 515.49 | 226.75 | 2.27× | 2.72× |
| Sydney crops · 4 × 25 · through stitching | s | 95.12 | 25.91 | 3.67× | 67.17 | 20.13 | 3.34× | 4.73× |
| Sydney full · 4 × 25 · through stitching | s | 1,638.51 | 452.62 | 3.62× | 1,206.04 | 346.47 | 3.48× | 4.73× |
| T077 · 3 × 25 · through velocity | s | 200.50 | 110.56 | 1.81× | 169.63 | 107.94 | 1.57× | 1.86× |

The JAX columns here use the original snapshot. CPU gain compares JAX CPU with
Rayon. GPU gain compares JAX CUDA with CubeCL CUDA. The last column compares
JAX CPU to CubeCL on the available GPU, including Metal on Mac. The first three
rows isolate phase linking. Each of these rows combines four process medians
from the [current wheel replay](#current-wheels-on-the-same-phase-blocks).
Workflow rows include the pipeline up to the named product and use Rust
inversion when applicable. The Mac workflow also writes sampling factors.
Sydney uses the default GDAL reader and LZW output. See the controlled runs
below to separate shared I/O changes from the solver choice.

**For a migration check**, keep JAX CPU neighbor selection first. On the
434-date stack, 80 of 47,650 velocity-valid pixels exceeded a 1 mm displacement
difference at least once using native selection. Sharing the JAX CPU neighbor
test reduced this to 16 in a controlled replay. A change on an early pair can
persist across hundreds of dates. See the [cycle
replay](#whirlwind-cycle-differences) and [uncertainty
checks](#why-the-uncertainty-masks-changed). The [mask
replay](#when-a-zero-real-component-changes-the-time-series) isolates the
effect of the optional change in nodata handling.

## Setups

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

The versions above refer to Dolphin. The Mac adapter uses Sarlet
`9dc206f` based on the uncertainty snapshot `a81c315`. Sarlet commit
`d3a382a` adds the displacement and rate covariance check outside the timer.
Sarlet `02aada1` exposes both mask choices in its demo. Commit `72cc036`
adds optional shared simulation input.

The original snapshot uses GDAL's scalar nodata mask. Runs of the demo
before `3706b51` used the two-component mask. The demo now uses the
original mask by default. To reproduce the earlier demo trials, pass
`--keep-pure-imaginary` to the study or burst driver on **both** solvers.
The `keep_pure_imaginary` column in the workflow and burst CSVs identifies
the policy. We [isolated the effect of this change](#when-a-zero-real-component-changes-the-time-series)
and [repeated comparisons with the original mask](#replaying-the-original-mask-with-the-new-default).


## Phase linking alone

The first series below uses the earlier Rust build. The [current wheels](#current-wheels-on-the-same-phase-blocks) use the same inputs. Each entry in the first series is the median of five warm calls in milliseconds. Each backend
gets a separate process. We record the first call separately. The timer
covers the public `run_phase_linking` call through materializing all returned
arrays, including transfers. Input I/O and support selection are outside
this timer. The inputs, options and, where enabled, JAX CPU GLRT masks
and PS data have matching SHA-256 digests. Linux runs use six logical CPUs
with process affinity. The Mac uses eight Rayon threads. Ratios compare
CPU to CPU and GPU to GPU. The last column compares JAX CPU with the native GPU. A dash marks an unavailable backend.

| Host | Stack and method | Pixels | JAX CPU | Rust CPU | CPU gain | JAX CUDA | CubeCL | GPU gain | CPU to CubeCL |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | NISAR 22, EVD | 512 × 512 | 509.8 | 124.1 | 4.11× | – | 35.6 | – | 14.33× |
| Mac | S1 36, EVD | 510 × 576 | 2,054.4 | 624.5 | 3.29× | – | 133.8 | – | 15.35× |
| Mac | S1 78, EVD | 252 × 288 | 1,684.6 | 664.7 | 2.53× | – | 108.2 | – | 15.57× |
| Mac | Tule 25, EVD | 144 × 180 | 94.0 | 23.4 | 4.02× | – | 11.3 | – | 8.29× |
| Mac | Tule 25, EMI + CRLB | 144 × 180 | 223.9 | 37.9 | 5.91× | – | 22.0 | – | 10.19× |
| Mac | Tule 25, EVD + flattening | 144 × 180 | 190.4 | 69.7 | 2.73× | – | 15.6 | – | 12.21× |
| Mac | Tule 25, EVD + grid | 144 × 180 | 545.7 | 60.1 | 9.08× | – | 49.0 | – | 11.15× |
| canis | NISAR 22, EVD | 512 × 512 | 1,452.8 | 45.6 | 31.83× | 72.5 | 18.2 | 3.98× | 79.75× |
| canis | NISAR 22, EMI + CRLB + NN | 256 × 256 | 604.4 | 25.6 | 23.65× | 94.6 | 4.6 | 20.49× | 130.91× |
| canis | S1 36, EVD | 510 × 576 | 4,336.2 | 220.9 | 19.63× | 159.7 | 59.5 | 2.69× | 72.93× |
| canis | S1 25, EVD | 144 × 180 | 246.9 | 15.4 | 16.08× | 11.3 | 6.1 | 1.85× | 40.51× |
| canis | S1 25, EMI + CRLB + NN | 144 × 180 | 430.3 | 25.1 | 17.14× | 81.2 | 18.2 | 4.45× | 23.59× |
| canis | S1 25, EVD + grid | 144 × 180 | 909.8 | 58.0 | 15.70× | 803.1 | 55.1 | 14.57× | 16.50× |
| canis | S1 78, EVD | 252 × 288 | 3,334.6 | 246.2 | 13.54× | 99.9 | 42.9 | 2.33× | 77.78× |
| DNN25 | Capella 45, EVD | 504 × 576 | 10,681.6 | 760.0 | 14.06× | 280.7 | 141.6 | 1.98× | 75.42× |
| DNN25 | Capella 45, EMI + CRLB + NN | 144 × 192 | 2,938.2 | 112.9 | 26.03× | 152.5 | 80.3 | 1.90× | 36.58× |
| DNN25 | Capella 45, EVD + grid | 84 × 96 | 1,425.1 | 129.0 | 11.05× | 1,540.4 | 127.4 | 12.09× | 11.19× |
| DNN25 | S1 25, EVD | 144 × 180 | 381.1 | 16.6 | 22.92× | 21.7 | 10.3 | 2.11× | 37.09× |
| DNN25 | S1 25, EVD + grid | 144 × 180 | 1,271.7 | 89.5 | 14.20× | 1,118.4 | 67.4 | 16.59× | 18.86× |
| DNN25 | Sydney 25, EVD | 384 × 384 | 1,820.6 | 96.6 | 18.86× | 92.7 | 38.4 | 2.41× | 47.39× |

The [block data](dolphin-core-data/blocks.csv) include every repetition,
first-call time, input hash, settings, device, phase errors and counts.
First calls can include compilation and device setup. One small chip often
finishes sooner on Rust CPU because it avoids the GPU startup cost.
The EVD rows disable flattening, Fisher bounds, nearest-neighbor diagonals
and sampling factors unless indicated. The Tule and S1 grid rows include
two nearest coherence diagonals. EMI rows include Fisher bounds.
The grid runs compute nine sampling factors per date on CPU.

On the Mac, first-call EVD took 1,875.8 ms on JAX CPU, 21.1 ms on Rust CPU and
226.1 ms on Metal. The warm Metal versus JAX CPU ratio was 8.29×. JAX CUDA was
available only on Linux. NN denotes two nearest coherence diagonals.

### Unmodified phase-linking baseline

These runs import the unmodified uncertainty snapshot into the same harness.
They use the same hashed inputs and devices as the first table. Numbers are
warm medians in milliseconds.

| Host | Stack and method | Earlier CPU | Rust CPU | Gain | Earlier CUDA | CubeCL | Gain | CPU to CubeCL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | NISAR 22, EVD | 501.1 | 124.1 | 4.04× | – | 35.6 | – | 14.08× |
| Mac | S1 36, EVD | 1,975.1 | 624.5 | 3.16× | – | 133.8 | – | 14.76× |
| Mac | S1 78, EVD | 1,708.6 | 664.7 | 2.57× | – | 108.2 | – | 15.79× |
| Mac | Tule 25, EVD | 99.4 | 23.4 | 4.25× | – | 11.3 | – | 8.77× |
| Mac | Tule 25, EMI + CRLB | 295.5 | 37.9 | 7.80× | – | 22.0 | – | 13.45× |
| Mac | Tule 25, EVD + flattening | 189.9 | 69.7 | 2.72× | – | 15.6 | – | 12.17× |
| Mac | Tule 25, EVD + grid | 511.9 | 60.1 | 8.52× | – | 49.0 | – | 10.45× |
| canis | NISAR 22, EVD | 1,479.8 | 45.6 | 32.42× | 67.5 | 18.2 | 3.71× | 81.24× |
| canis | S1 36, EVD | 4,095.0 | 220.9 | 18.54× | 155.2 | 59.5 | 2.61× | 68.88× |
| canis | S1 78, EVD | 3,212.2 | 246.2 | 13.04× | 99.1 | 42.9 | 2.31× | 74.92× |
| DNN25 | Capella 45, EVD | 10,696.4 | 760.0 | 14.08× | 307.1 | 141.6 | 2.17× | 75.52× |

### Repeatability on the small Mac chip

We repeated the 25-date, 144 by 180 Tule EVD test in fresh interpreters on AC
power. Each round used a different one of the six orders of JAX CPU, Rust CPU
and Metal. The snapshot followed those three in every round. Round one is the
measurement used above. Each cell is a median of five warm calls in
milliseconds.

| Backend | 1 | 2 | 3 | 4 | 5 | 6 | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JAX snapshot | 99.42 | 104.43 | 102.58 | 99.96 | 98.36 | 106.27 | 101.27 |
| JAX CPU | 94.00 | 100.25 | 95.51 | 97.19 | 94.59 | 115.98 | 96.35 |
| Rust CPU | 23.41 | 70.48 | 30.34 | 22.28 | 23.03 | 27.33 | 25.37 |
| Metal | 11.34 | 15.91 | 12.67 | 9.47 | 10.25 | 14.52 | 12.01 |

Using the medians of the six process medians, Rust on CPU ran 3.80× as fast as
JAX CPU. Metal ran 8.02× as fast. Short GPU calls include transfer, dispatch
and synchronization. See the [individual calls and execution
order](dolphin-core-data/process-timing.csv).

### Current wheels on the same phase blocks

We replayed the earlier phase blocks after improving the Arm covariance loop
and the CPU closure calculation. JAX here runs on the original uncertainty
snapshot. The Rust CPU and CubeCL wheels were built from `b589e66`. For each
chip and backend we timed four processes, changing their order each round.
Entries are the median of four process medians, each from five warm,
synchronized calls. Wall time is in milliseconds.

| Host | Stack and method | JAX CPU | Rust CPU | CPU gain | JAX CUDA | CubeCL | GPU gain | CPU to CubeCL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | NISAR 22, EVD | 650.65 | 76.35 | 8.52× | – | 46.34 | – | 14.04× |
| Mac | S1 36, EVD | 2,410.08 | 338.10 | 7.13× | – | 148.38 | – | 16.24× |
| Mac | S1 78, EVD | 2,226.80 | 337.07 | 6.61× | – | 136.03 | – | 16.37× |
| Mac | Tule 25, EVD | 125.39 | 23.04 | 5.44× | – | 19.86 | – | 6.31× |
| Mac | Tule 25, EMI + CRLB | 252.96 | 38.04 | 6.65× | – | 32.29 | – | 7.83× |
| Mac | Tule 25, EVD + flattening | 234.93 | 39.50 | 5.95× | – | 26.96 | – | 8.71× |
| Mac | Tule 25, EVD + grid | 580.61 | 93.16 | 6.23× | – | 69.48 | – | 8.36× |
| canis | NISAR 22, EVD | 1,467.70 | 46.70 | 31.43× | 74.79 | 15.68 | 4.77× | 93.58× |
| canis | NISAR 22, EMI + CRLB + NN | 650.31 | 18.15 | 35.83× | 92.63 | 5.03 | 18.43× | 129.41× |
| canis | S1 36, EVD | 4,388.85 | 189.72 | 23.13× | 162.52 | 60.33 | 2.69× | 72.74× |
| canis | S1 25, EVD | 275.20 | 10.91 | 25.23× | 11.16 | 6.38 | 1.75× | 43.12× |
| canis | S1 25, EMI + CRLB + NN | 474.27 | 24.77 | 19.15× | 92.08 | 15.57 | 5.91× | 30.46× |
| canis | S1 25, EVD + grid | 936.62 | 53.65 | 17.46× | 812.88 | 52.76 | 15.41× | 17.75× |
| canis | S1 78, EVD | 3,397.20 | 217.38 | 15.63× | 103.33 | 41.87 | 2.47× | 81.14× |
| DNN25 | Capella 45, EVD | 10,531.86 | 622.87 | 16.91× | 303.12 | 148.71 | 2.04× | 70.82× |
| DNN25 | Capella 45, EMI + CRLB + NN | 2,974.44 | 100.52 | 29.59× | 174.44 | 56.01 | 3.11× | 53.10× |
| DNN25 | Capella 45, EVD + grid | 1,441.59 | 115.06 | 12.53× | 1,506.62 | 107.68 | 13.99× | 13.39× |
| DNN25 | S1 25, EVD | 367.98 | 16.60 | 22.16× | 18.85 | 11.24 | 1.68× | 32.73× |
| DNN25 | S1 25, EVD + grid | 1,329.82 | 74.37 | 17.88× | 1,090.85 | 67.22 | 16.23× | 19.78× |
| DNN25 | Sydney 25, EVD | 1,830.80 | 88.55 | 20.67× | 79.43 | 41.29 | 1.92× | 44.34× |

In the covariance calculation, eight separate sums now use both four-lane
registers on Apple Silicon. The x86-64 path keeps the AVX2 implementation. A
second change uses Hermitian symmetry to process independent closure triangles
together on both architectures. Both changes preserve the summation order. In
the next table, earlier and current refer to the Rust CPU builds. CPU ms sums
time across the threads of one process. For GPU runs it measures work on the
host.

| Host | Stack and method | Earlier ms | Current ms | Gain | Earlier CPU ms | Current CPU ms | CPU gain | JAX CUDA CPU ms | CubeCL CPU ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | NISAR 22, EVD | 187.66 | 76.35 | 2.46× | 683.50 | 261.57 | 2.61× | – | 26.42 |
| Mac | S1 36, EVD | 686.83 | 338.10 | 2.03× | 2,817.37 | 1,095.96 | 2.57× | – | 70.93 |
| Mac | S1 78, EVD | 886.77 | 337.07 | 2.63× | 3,237.79 | 1,221.45 | 2.65× | – | 42.98 |
| Mac | Tule 25, EVD | 39.36 | 23.04 | 1.71× | 127.92 | 52.76 | 2.42× | – | 8.18 |
| Mac | Tule 25, EMI + CRLB | 44.36 | 38.04 | 1.17× | 163.27 | 90.70 | 1.80× | – | 15.88 |
| Mac | Tule 25, EVD + flattening | 111.23 | 39.50 | 2.82× | 344.79 | 131.05 | 2.63× | – | 9.97 |
| Mac | Tule 25, EVD + grid | 92.62 | 93.16 | 0.99× | 322.75 | 245.23 | 1.32× | – | 201.45 |
| canis | NISAR 22, EVD | 44.60 | 46.70 | 0.96× | 251.17 | 243.24 | 1.03× | 76.75 | 32.59 |
| canis | NISAR 22, EMI + CRLB + NN | 17.67 | 18.15 | 0.97× | 100.45 | 97.72 | 1.03× | 86.54 | 10.22 |
| canis | S1 36, EVD | 206.91 | 189.72 | 1.09× | 1,098.90 | 1,005.47 | 1.09× | 164.44 | 91.65 |
| canis | S1 25, EVD | 11.25 | 10.91 | 1.03× | 51.13 | 48.23 | 1.06× | 13.12 | 9.59 |
| canis | S1 25, EMI + CRLB + NN | 22.89 | 24.77 | 0.92× | 95.80 | 95.20 | 1.01× | 88.37 | 21.65 |
| canis | S1 25, EVD + grid | 57.53 | 53.65 | 1.07× | 291.12 | 287.91 | 1.01× | 811.64 | 251.96 |
| canis | S1 78, EVD | 244.03 | 217.38 | 1.12× | 1,377.50 | 1,078.54 | 1.28× | 104.97 | 59.50 |
| DNN25 | Capella 45, EVD | 760.48 | 622.87 | 1.22× | 4,431.97 | 3,654.13 | 1.21× | 302.38 | 243.01 |
| DNN25 | Capella 45, EMI + CRLB + NN | 119.26 | 100.52 | 1.19× | 666.18 | 589.78 | 1.13× | 167.09 | 247.35 |
| DNN25 | Capella 45, EVD + grid | 118.92 | 115.06 | 1.03× | 702.81 | 680.19 | 1.03× | 1,510.23 | 592.67 |
| DNN25 | S1 25, EVD | 18.20 | 16.60 | 1.10× | 81.91 | 73.23 | 1.12× | 21.92 | 18.11 |
| DNN25 | S1 25, EVD + grid | 78.03 | 74.37 | 1.05× | 424.92 | 409.22 | 1.04× | 1,088.62 | 355.01 |
| DNN25 | Sydney 25, EVD | 94.30 | 88.55 | 1.06× | 509.85 | 469.72 | 1.09× | 82.75 | 70.37 |

All 1,504 returned fields from the final calls of these timed Rust and CubeCL
processes matched the respective earlier build byte for byte, including NaNs.
Different solvers can still produce different results. Both series used shared
machines. The Linux repeats ran on six logical CPUs disjoint from the workflow
jobs and a separate GPU. See the [per-call
timings](dolphin-core-data/vector-blocks.csv). Round zero checks old and new
outputs on Linux before timing. The earlier tables describe the original
series, which used different levels of host load.

### Block accuracy

Against JAX CPU, across 53 comparisons the largest per-case phase p99 was 42.93
microradians. A total of 22 of 10,654,003 phase comparisons exceeded 1 mrad.
These comparisons include JAX CUDA. The largest individual difference was
21.487 mrad. The test counts 0 mask differences across all returned fields. For
estimator choices, block counts and sampling factors the largest common-valid
difference was 0. See [all block errors](dolphin-core-data/block-errors.csv).

### Do the iterations converge?

For the samples over 1 mrad we rebuilt each coherence matrix from the input
block in complex128 and solved the eigenproblem directly using Dolphin's
uncertainty model. We also ran the same power or shifted inverse iteration in
complex128 with Dolphin's stopping rule, then continued to 1,000 updates. The
table gives per-column maxima against the direct eigenvector in radians. The
solver-to-solver difference is in milliradians. Distinct counts collapse the
same date and output pixel across devices.

| Input | Comparisons | Distinct | Difference (mrad) | JAX CPU (rad) | Candidate (rad) | Limited (rad) | 1,000 steps (rad) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1, 36 | 4 | 1 | 5.764 | 2.27630 | 2.27515 | 2.27500 | 7.22e-15 |
| Palos Verdes, 45 EMI | 13 | 5 | 3.297 | 0.02746 | 0.02599 | 0.02595 | 6.44e-12 |
| Sydney, 25 | 5 | 3 | 21.487 | 2.74286 | 2.74404 | 2.74302 | 1.25e-07 |

For example, on the Mac the last date of the 36-date S1 chip at zero-based
output row 39, column 22 uses 166 neighbors. JAX CPU and Rust differed by only
1.33 mrad. Both were about 2.28 rad from the direct eigenvector. The
double-precision iteration still had a 2.275 rad error after 49 steps, falling
below 1e-12 rad after 1,000. Both implementations start the counter at one and
stop before 50, or earlier at a vector change of 1e-5. We kept this rule for
timing and parity. Agreement between solvers alone cannot establish
convergence. The direct eigenvector is a numerical target. The true physical
phase is unknown.

See [individual phase outliers](dolphin-core-data/phase-outliers.csv). The
date, row and column indices are zero-based within each block. The `ref` fields
denote JAX CPU. `other` denotes the named backend. Add `--diagnose` to a
`--compare` invocation on an unflattened block to repeat this analysis after
timing.

## Small Sarlet workflow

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

### Propagating phase uncertainty in Sarlet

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

### Replicate and segment checks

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

### Isolated workflow checks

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

### Changing the GDAL version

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

### Rerunning with the snapshot mask

We repeated the three process rounds after restoring the GDAL mask by default
and after removing the redundant Whirlwind I/O. Each column gives median
seconds from a separate series, with new runs of the snapshot in each series.
These are checks under variable system load. Use the [alternating pair
measurements](#removing-duplicate-reads-around-whirlwind) to isolate the I/O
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

### With the current wheels and default mask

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

### Isolating the inversion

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

## Real Linux workflows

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
| NISAR, 22 | EVD + L2 | 20.46 | 7.93 | – | 9.67 |
| NISAR, 22 | 3 members + grid | 136.11 | 30.26 | – | 31.06 |
| NISAR, 22 | 30 members | 167.79 | 51.58 | – | 55.00 |
| NISAR, 22 | EVD with JAX L1 | – | 8.72 | – | 10.97 |
| Palos Verdes, 45 | JAX snapshot | 55.37 | – | 39.16 | – |
| Palos Verdes, 45 | EVD | 57.42 | 22.85 | 39.50 | 21.02 |
| Palos Verdes, 45 | EMI + bounds + grid | 199.44 | 75.54 | 177.44 | 68.44 |
| Palos Verdes, 45 | EVD + L2 | – | 26.94 | – | – |
| Palos Verdes, 45 | 3 members + grid | 351.62 | 125.54 | – | 122.22 |
| Palos Verdes, 45 | 30 members | 653.68 | 264.26 | – | 304.11 |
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

### Original 30-member case studies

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

### Tule Pond with 434 dates and 20 ensemble members

We used the 11 overlapping segments of the original canis study with five
delete-group jackknife runs and 20 ensemble members. Each run processed the
observations and all 25 replicates through velocity on 18 logical CPUs, with
six workers, EVD, Whirlwind and L1. Every run used the same reference at row
135, column 70. The 20 simulations used seed 2638 with shared noise, matched
amplitude and four batches of five. Each completed run produced 8,660 member
displacement maps plus the observed, jackknife and uncertainty products.

Times are minutes. Total includes setup and summarization. Log boundaries
separate preparing the input cache, simulating observations and processing
members, with about one second resolution per batch. CPU sums user and system
time for the command and its children. Both means that a zero sample must have
both complex components zero. GDAL is the default snapshot mask. See the [stage
and batch times in seconds](dolphin-core-data/tule-stages.csv).

| Backend | Mask | Cache | Total | Observed | Setup cache | Simulate | Members | Jackknife | Other | CPU |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CubeCL | Both | No | 57.69 | 1.11 | 0.00 | 40.61 | 12.69 | 2.71 | 0.57 | 353.0 |

#### Fitted steps at the fault crossings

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
| CubeCL · both | 0.00084 | 0.00059 | 1.11697 | 0.00160 | 0.00166 | 0.00793 | 0.01518 |

The [full comparisons](dolphin-core-data/tule-zones.csv) include root mean
square changes, individual members and step estimates. The [single-pixel
replay](#effect-on-the-tule-pond-crossing-estimates) traces the larger northern
change in the two-component run.

#### Uncertainty across the full grid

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

## Parallel spatial bursts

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
| Sydney full | GDAL + LZW | JAX CPU | 1 | 1,102.65 | 5,272.6 | 4.78 | 13.88 |
| Sydney full | GDAL + LZW | Rust | 1 | 452.62 | 2,202.6 | 4.87 | 7.33 |
| Sydney full | GDAL + LZW | JAX CUDA | 1 | 775.04 | 2,199.4 | 2.84 | 11.05 |
| Sydney full | GDAL + LZW | CubeCL | 1 | 346.47 | 1,516.5 | 4.38 | 8.20 |
| Sydney full | Chunks + ZSTD | JAX CUDA | 1 | 389.09 | 1,697.1 | 4.36 | 10.42 |
| Sydney full | Chunks + ZSTD | CubeCL | 1 | 289.43 | 1,140.9 | 3.94 | 6.65 |

Each column shows its own median. CPU time includes sampled descendants
including fork servers. An average of 3 cores means 3 CPU-seconds per elapsed
second across all workers. The snapshot uses the original GDAL and LZW
settings. The ZSTD runs use level 1. Chunks means direct HDF5 reads. Full
Sydney rows read 100 OPERA HDF5 datasets of 5,361–5,391 rows and 19,956–20,652
columns, about 87 GB of complex samples before masking. The crop controls read
1,536 × 2,304 pixels per image.

### What parallelism saved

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
| Sydney full | Default | 2.24× | -55.3% | -31.1% | +54.2% | -25.8% |
| Sydney full | ZSTD | 1.34× | -25.6% | -32.8% | -9.6% | -36.2% |
| T077 full | Default | 1.99× | -49.8% | -45.2% | +9.2% | -29.3% |
| T077 full | ZSTD | 1.95× | -48.7% | -41.5% | +14.6% | -29.0% |

### Four bursts on four or eight logical CPUs

Both runs start four simultaneous workers sharing one GPU when enabled, using
GDAL and LZW. We changed the process affinity set from four to eight logical
CPUs and the thread budget from one to two per worker. This tests a practical
resource budget. The two changes are coupled. The gain column divides the
four-CPU time by the eight-CPU time.

| Input | Backend | Runs on 4 | 4 CPUs (s) | 8 CPUs (s) | Gain | CPU-s on 4 | CPU-s on 8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sydney crops | JAX CPU | 3 | 112.46 | 85.34 | 1.32× | 381.2 | 429.6 |
| Sydney crops | Rust | 3 | 34.68 | 25.91 | 1.34× | 102.2 | 108.0 |
| Sydney crops | JAX CUDA | 3 | 64.84 | 59.63 | 1.09× | 190.5 | 214.1 |
| Sydney crops | CubeCL | 3 | 23.96 | 20.13 | 1.19× | 64.7 | 64.4 |
| Sydney full | JAX CUDA | 1 | 602.26 | 775.04 | 0.78× | 1,952.6 | 2,199.4 |
| Sydney full | CubeCL | 1 | 336.42 | 346.47 | 0.97× | 1,097.2 | 1,516.5 |

Sydney crops on four logical CPUs had a JAX CUDA to CubeCL time ratio of 2.71×.
The change in CPU-seconds was -66.0%. On eight logical CPUs the corresponding
time ratio was 2.96×.

Sydney full on four logical CPUs had a JAX CUDA to CubeCL time ratio of 1.79×.
The change in CPU-seconds was -43.8%. On eight logical CPUs the corresponding
time ratio was 2.24×.

### Cache control for the whole burst job

These controls use CubeCL with default GDAL input and LZW output. A single run
with the phase-tile cache disabled is compared with the median of three runs
using the 1 GiB limit. The isolated stitching replay below provides a paired
check.

| Input | Off (s) | On (s) | CPU-s off | CPU-s on |
| --- | ---: | ---: | ---: | ---: |
| Sydney crops | 21.98 | 20.13 | 68.8 | 64.4 |
| T077 full | 28.30 | 25.63 | 84.3 | 79.5 |

### Through velocity on the stitched grid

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
| T077 full | Snapshot | JAX CPU | 200.50 | 453.0 | 2.26 | 7.75 |
| T077 full | Snapshot | JAX CUDA | 169.63 | 348.6 | 2.05 | 8.61 |
| T077 full | Default | JAX CPU | 180.38 | 405.8 | 2.25 | 8.66 |
| T077 full | Default | Rust | 110.56 | 211.8 | 1.92 | 5.54 |
| T077 full | Default | JAX CUDA | 150.03 | 302.4 | 2.02 | 9.04 |
| T077 full | Default | CubeCL | 107.94 | 198.2 | 1.84 | 7.22 |
| T077 full | JAX CPU GLRT | CubeCL | 107.41 | 199.5 | 1.86 | 7.49 |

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

### Time spent unwrapping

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

### CPU use while bursts run together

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
| T077 full | JAX CUDA → CubeCL | Burst workers | 44.80 | 21.55 | 2.08× | 130.0 | 71.5 | -45.0% | 2.90 | 3.32 |
| T077 full | JAX CUDA → CubeCL | Stitch and correlate | 6.37 | 4.33 | 1.47× | 15.5 | 8.9 | -42.4% | 2.43 | 2.06 |
| T077 full | JAX CUDA → CubeCL | Whirlwind | 79.37 | 78.87 | 1.01× | 113.6 | 112.7 | -0.8% | 1.43 | 1.43 |
| T077 full | JAX CUDA → CubeCL | Inversion and velocity | 19.49 | 3.18 | 6.12× | 43.3 | 5.0 | -88.4% | 2.22 | 1.58 |
| T077 full | JAX CPU → Rust | Burst workers | 84.05 | 23.98 | 3.50× | 244.5 | 85.3 | -65.1% | 2.91 | 3.55 |
| T077 full | JAX CPU → Rust | Stitch and correlate | 6.48 | 4.16 | 1.56× | 16.0 | 8.5 | -46.8% | 2.47 | 2.05 |
| T077 full | JAX CPU → Rust | Whirlwind | 79.04 | 79.16 | 1.00× | 113.0 | 113.0 | +0.0% | 1.43 | 1.43 |
| T077 full | JAX CPU → Rust | Inversion and velocity | 10.81 | 3.26 | 3.31× | 32.3 | 5.0 | -84.5% | 2.99 | 1.54 |

### Sharing CPUs across Whirlwind pairs on T077 full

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

In the CSV, `cpu_s` and `mean_cores` use user plus system time for
waited-for children. This can miss a fork server that outlives its caller.
The table uses `sampled_mean_cores` and `sampled_tree_cpu_s`, summing the last seen cumulative
CPU time of each descendant sampled every 100 ms. This can miss short
processes and the final fraction of a second. Sampled peak RSS sums process memory and
can count shared pages more than once. GPU memory is total use on the
selected device sampled by `nvidia-smi` every 500 ms, including context
and allocator reservations. See [individual burst runs](dolphin-core-data/bursts.csv).

## Numerical checks

The reference for product comparisons is JAX CPU. Comparisons use matching
file inventories, CRS, transform, shape, band count and units. Complex data
are compared using the wrapped difference on the common, nonzero, finite
footprint. Masks are counted separately. A compressed SLC comparison uses
band one. Phase-factor comparisons include all bands. Threshold counts
and maxima use every valid sample even when percentiles are subsampled.

### From linked phase to displacement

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
| Palos Verdes, 45 EMI + JAX L1 | 54.87 | 0.141 | 15.5299 | 62 | 57.8865 | 2 |
| Palos Verdes, 45 3 members | 0.10 | 0.253 | 0.0008 | 0 | 0.0024 | 0 |
| Palos Verdes, 45 30 members | 0.10 | 0.255 | 8.5143 | 310 | 25.8457 | 23 |
| Tule, 434 EVD | 0.12 | 1.579 | 28.0307 | 13,751 | 2.2902 | 17 |
| Tule, 434 shared GLRT | 0.12 | 1.457 | 24.0334 | 2,506 | 2.2902 | 4 |
| Tule, 434 grid | 0.12 | 1.575 | 28.0307 | 13,651 | 2.2902 | 17 |

| Uncertainty | Valid factors | Mask changes | Changed factors | Max error (rad) | Changed rate masks |
| --- | ---: | ---: | ---: | ---: | ---: |
| NISAR, 22 EMI | 3,044,250 | 0 | 2 | 5.82e-11 | 0 |
| NISAR, 22 3 members | 4,097,250 | 0 | 1 | 1.11e-16 | 0 |
| Palos Verdes, 45 EMI + JAX L1 | 5,824,710 | 12,960 | 11 | 1.53e-05 | 32 |
| Palos Verdes, 45 3 members | 7,052,211 | 342 | 3 | 9.31e-10 | 2 |
| Tule, 434 grid | 182,969,424 | 11,457 | 20,842 | 1.58 | 25 |

### Ensemble and jackknife uncertainty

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
| Palos Verdes, 45 | 30 | Rust | 0 | 0 | 1.7235 | 4.7386 | 31.3159 | 369 |
| Palos Verdes, 45 | 30 | CubeCL | 0 | 0 | 1.7235 | 4.7386 | 31.3161 | 393 |

### Palos Verdes EMI guard

For Palos Verdes EMI the 12,960 differing factor masks correspond to 32 spatial
cells × 45 dates × 9 factors. The existing convergence guard requires agreement
with the double-precision eigenvector to within 1 mrad. We extracted those 32
input windows and reproduced both stored phases and both validity decisions.
JAX CPU accepted 12 cells and CubeCL the other 20. The estimators agreed. Given
the same phase, both guard implementations agreed for all 32. We kept the guard
unchanged. See the [per-cell errors](dolphin-core-data/emi-guard.csv).

### Whirlwind cycle differences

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

### Where the largest differences occur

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

### Sensitivity to homogeneous-pixel selection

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

### Why the uncertainty masks changed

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

### Stitched interferograms

| Input | Backend | Valid | Mask changes | p99 (µrad) | Max (rad) | Over 1 mrad | SHP changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T077 full | Rust | 27,866,064 | 0 | 19.68 | 0.26306 | 750 | 3 |
| T077 full | JAX CUDA | 27,866,064 | 0 | 34.32 | 0.02605 | 447 | 0 |
| T077 full | CubeCL | 27,866,064 | 0 | 24.55 | 0.26306 | 804 | 3 |
| Sydney crops | Rust | 39,600,549 | 0 | 30.16 | 0.21919 | 704 | 27 |
| Sydney crops | JAX CUDA | 39,600,549 | 0 | 57.01 | 0.04939 | 331 | 6 |
| Sydney crops | CubeCL | 39,600,549 | 0 | 36.74 | 0.21919 | 689 | 27 |
| Sydney full | Rust | 525,493,857 | 0 | 78.02 | 2.63489 | 10,675 | 196 |
| Sydney full | JAX CUDA | 525,493,857 | 0 | 98.35 | 1.91121 | 13,371 | 34 |
| Sydney full | CubeCL | 525,493,857 | 0 | 81.20 | 2.63489 | 10,747 | 196 |

SHP changes count differences in stored homogeneous-neighbor counts. A count
can stay fixed when two neighbors swap. The comparison of the large Sydney
mosaic takes every 256th common-valid sample per file for percentiles. It
evaluates mask changes, exceedances and maxima everywhere. Very small errors in
two complex inputs can grow near destructive interference when the mosaic is
resampled.

### Effect of shared changes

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

### When a zero real component changes the time series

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

### Switching both solver and mask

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
| Tule, 434 | JAX CPU | Rust | 47,650 | 1,498 | 165 | 115 | 47 | 17 | 28.031 |
| Tule, 434 | JAX CPU | CubeCL | 47,650 | 1,498 | 170 | 124 | 48 | 21 | 28.031 |
| Tule, 434 | JAX CPU | CubeCL + JAX CPU GLRT | 47,650 | 1,498 | 32 | 61 | 47 | 8 | 24.033 |
| Tule, 434 | JAX CUDA | CubeCL | 47,650 | 1,501 | 200 | 132 | 45 | 29 | 19.821 |
| T077 full | JAX CPU | Rust | 403,855 | 609 | 12,033 | 8,278 | 222 | 7,279 | 35.996 |
| T077 full | JAX CPU | CubeCL | 403,855 | 609 | 12,139 | 8,363 | 222 | 7,360 | 35.996 |
| T077 full | JAX CUDA | CubeCL | 403,855 | 607 | 12,246 | 8,448 | 223 | 7,426 | 35.981 |

See the [mask replay](dolphin-core-data/mask-replay.csv) for dates, reference
pixels, mask changes, cycle counts and errors away from mask changes. Run
`benchmarks/unwrap_cycles.py` on the original and candidate products with
`--spatial --audit-masks --reference-pixel ROW COL`. Use the same reference on
both runs.

### Before resampling on T077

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

### Replaying the original mask with the new default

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
| T077 full | JAX CPU | CubeCL | 403,855 | 8 | 178 | 155 | 141 | 26.8148 |
| T077 full | JAX CPU | JAX CPU | 403,855 | 0 | 0 | 0 | 0 | 0.0000 |
| T077 full | JAX CPU | Rust | 403,855 | 6 | 58 | 53 | 45 | 26.8148 |
| T077 full | JAX CPU | CubeCL + JAX CPU GLRT | 403,855 | 8 | 178 | 155 | 141 | 26.8148 |
| T077 full | JAX CUDA | CubeCL | 403,855 | 12 | 361 | 282 | 240 | 27.9143 |
| T077 full | JAX CUDA | JAX CUDA | 403,855 | 0 | 0 | 0 | 0 | 0.0000 |

Separate reruns with `--keep-pure-imaginary` reproduced the earlier
two-component runs across 2 controls and 697 GeoTIFFs. All decoded bands and
masks matched. See the [lossless checks](dolphin-core-data/lossless.csv).

### Effect on the Tule Pond crossing estimates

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

### Missing acquisitions and similarity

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

### Installed wheel replay

We repeated the 25-date GDAL and LZW burst workflows through correlation on the
updated branch. JAX uses the revised Numba mask. Rust and CubeCL use the
installed stable ABI wheel. The original timing column here is the median of
the three preceding demo runs at the same settings. Each replay is one
additional run. Every listed [comparison](dolphin-core-data/lossless.csv)
matched the first of those three trials on all decoded samples, including
nodata and all bands, and all masks.

| Scene | Backend | Prior median (s) | Replay (s) | Replay CPU-s | Files | Samples |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T077 full | JAX CPU | 89.45 | 90.06 | 258.3 | 261 | 173,963,492 |
| T077 full | Rust | 28.18 | 27.61 | 95.1 | 261 | 173,963,492 |
| T077 full | JAX CUDA | 51.03 | 51.58 | 145.1 | 261 | 173,963,492 |
| T077 full | CubeCL | 25.63 | 26.22 | 80.7 | 261 | 173,963,492 |

See [workflow timings](dolphin-core-data/workflows.csv) and
[per-family comparisons](dolphin-core-data/quality.csv). The `1e-3` column
means one milliradian for phases, one millimetre for displacement in metres,
or one millimetre per year for velocity in metres per year. A difference
between two implementations does not establish which estimate is true.

## Is the Python call to GDAL expensive?

These are full VRT reads in 384-pixel windows, with 25 complex64 bands per
window. Each cell is the median in seconds of four alternating trials after
one warm-up. The Rust control uses GDAL's C API and the Python control uses
`ReadAsArray`. They compare the real and imaginary bit patterns of three
samples per band per window. Both sides use the same GDAL installation
on each host. See [all four reads](dolphin-core-data/reads.csv).

| Input | Python reopen | Rust reopen | Python reuse | Rust reuse |
| --- | ---: | ---: | ---: | ---: |
| Sydney GeoTIFF crops, 1536 by 2304 | 0.813 | 0.853 | 0.429 | 0.442 |
| T077 HDF5, 2072 by 1768 | 14.602 | 14.236 | 5.360 | 5.736 |

Reusing a dataset saved 47% and 63% of the respective Python read times.
Switching languages alone saved little. The branch reuses GDAL handles,
uses bounded TIFF writer caches, shares the PS read with phase linking when
eligible, and avoids a second packing pass on small native products.
Overlapping timed calls are inclusive and cannot be added to obtain wall time.

### Active time on the full Sydney inputs

The first five columns of times below are medians across burst processes, in
seconds. The last two are active seconds in the stitching process. Each
duration is the union of its timed intervals in one process. VRT reads include
PS and other stack reads. Payload reads fetch compressed data with h5py. Decode
reverses the filters and crops the window. Link covers the phase-linking call
inside the tiled workflow. JAX can defer device work until subsequent array
conversion, so use the synchronized phase-only tests above for kernel
comparisons.

| Backend | Input and output | VRT | Payload | Decode | Link | Similarity | Merge | Correlate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JAX CUDA | Pilot GDAL | 464.9 | – | – | 38.8 | 67.0 | 80.1 | 86.8 |
| JAX CPU | Pilot GDAL | 322.0 | – | – | 552.7 | 110.6 | 79.0 | 89.6 |
| Rust | Pilot GDAL | 188.3 | – | – | 109.6 | 24.1 | 78.5 | 55.6 |
| CubeCL | Pilot GDAL | 153.8 | – | – | 19.5 | 8.5 | 79.4 | 54.9 |
| CubeCL | Pilot chunks | 7.7 | 39.5 | 29.6 | 20.5 | 8.4 | 77.3 | 52.6 |
| CubeCL | Pilot chunks + ZSTD | 3.8 | 42.8 | 29.6 | 19.4 | 4.7 | 46.4 | 46.3 |
| JAX CUDA | Pilot chunks + ZSTD | 51.7 | 6.0 | – | 42.1 | 70.5 | 46.1 | 72.0 |
| JAX CUDA | Inline PS + ZSTD | 3.9 | 31.5 | – | 41.7 | 76.0 | 48.0 | 74.1 |

The [stage timings](dolphin-core-data/stage-times.csv) have an arbitrary worker
index within each run. The [call overhead
probes](dolphin-core-data/dispatch.csv) time simple version and backend
queries. An empty binding call cannot explain seconds of decompression. The
first JAX CUDA pilot needed a separate PS read and did not time the native
decoder. The inline PS and current trials collect amplitude statistics from the
same input windows as phase linking. Reader lifetime, skipped blocks,
compression and the number of dataset passes matter here.

On the seven HDF5 stacks we compared raw complex64 components, including nodata
bits, for windows spanning 33,359,200 Sydney pixels and 25,019,400 T077 pixels.
These [sample checks](dolphin-core-data/h5-checks.csv) matched GDAL exactly.
The reader is restricted to dense, shuffled, gzip-compressed inputs with
compatible axes. It is opt-in.

### Adjacent HDF5 chunks

On the first spatial burst of each 25-date stack we isolated the input loop
with two logical CPUs. The T077 run covers all 20 windows with 32 by 32 chunks.
The Sydney sample uses the middle 72 windows with 128 by 128 chunks. The
decoder compares each compressed payload with its predecessor in the same image
and window. A byte match lets it copy from the already decoded tile. This case
is common in burst padding. It applied to 74,497 of 104,725 T077 chunks and
9,480 of 28,600 Sydney chunks.

| Input | Decoder | Windows | Chunks | Read (s) | Decode (s) | Combined (s) | CPU (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T077 | Decode each | 20 | 104,725 | 0.425 | 1.270 | 1.694 | 2.503 |
| T077 | Reuse adjacent | 20 | 104,725 | 0.420 | 0.714 | 1.134 | 1.434 |
| Sydney | Decode each | 72 | 28,600 | 0.407 | 2.891 | 3.285 | 5.666 |
| Sydney | Reuse adjacent | 72 | 28,600 | 0.402 | 2.373 | 2.775 | 4.712 |

The table gives the median of four runs with reversed order in alternating
rounds. Reads include the h5py calls. Combined time excludes dataset opening,
indexing the files for a separate raw-read experiment, hashing and phase
linking. The first Sydney read had colder caches. Every decoded byte
contributed to the SHA-256 check and matched the previous implementation on
that stack. See [read and decode trials](dolphin-core-data/decode.csv).

### Reusing phase tiles during stitching

For each row we merged the first 12 date pairs with three threads on the
existing full burst grids. GDAL evaluates each virtual interferogram in the
control. The cached path reads source phases through GDAL, shares up to 1 GiB
across the workers and forms the conjugate product in Rust. Both paths use the
same final GDAL resampling and output options. The timer includes writing each
interferogram and excludes the correlation pass.

| Input | Codec | GDAL s | Cached s | Gain | GDAL CPU s | Cached CPU s | GDAL GiB | Cached GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sydney | LZW | 11.609 | 8.024 | 1.45× | 34.23 | 20.27 | 1.21 | 1.68 |
| Sydney | ZSTD | 6.480 | 3.231 | 2.01× | 19.08 | 7.80 | 1.24 | 1.69 |
| T077 | LZW | 0.672 | 0.416 | 1.61× | 1.87 | 1.03 | 0.42 | 0.38 |
| T077 | ZSTD | 0.437 | 0.264 | 1.66× | 1.21 | 0.61 | 0.43 | 0.37 |

Wall time, process CPU time and peak RSS are medians across two runs in
alternating order after a two-pair warm-up. The outputs agreed byte for byte
after decoding. The digest also includes the shape, type, dates, geotransform,
projection and nodata. See [the stitching
measurements](dolphin-core-data/stitching.csv). On native workflows, set
`worker_settings.interferogram_cache_mib` to zero for the GDAL control.

For [lossless checks](dolphin-core-data/lossless.csv) we also compare every
decoded sample of every TIFF band, including invalid samples, second bands of
compressed SLCs and stored masks. The local `mock-hdf5-zstd` control uses a
synthetic tiled 25-date HDF5 stack. All 30,758,400 samples in 181 output TIFFs
matched across GDAL with LZW and the direct chunk reader with ZSTD.

### Output size

| CubeCL | LZW (MB) | ZSTD level 1 (MB) | Change |
| --- | ---: | ---: | ---: |
| Sydney crops | 766.4 | 599.5 | -21.8% |
| T077 full | 505.5 | 403.0 | -20.3% |
| Sydney full | 10,419.6 | 8,296.8 | -20.4% |

These are sums of file sizes for output TIFFs. Hard links are counted once. See
the [per-family sizes](dolphin-core-data/size.csv). The option changes
compression for phase products and stitched pairs. Check downstream support for
ZSTD.

### Correlation in isolation

Two CPU threads applied the same 11 × 11 correlation setting to a full array in
memory. The revised filter excludes empty margins outside the required Gaussian
halo and uses AVX2 when available. We used synthetic 2,910 × 6,361 mosaics on
the Mac. Linux case numbers index date-sorted observed interferograms from
zero. Each row shows the median of five warm calls in ms. The [output
hashes](dolphin-core-data/correlation.csv) agree for each before and after
comparison.

| Host | Input | Valid | Earlier Rust | Revised Rust | Gain |
| --- | --- | ---: | ---: | ---: | ---: |
| canis | 0 | 99.1% | 8.7 | 9.5 | 0.91× |
| canis | 31 | 99.1% | 8.2 | 9.2 | 0.89× |
| canis | 68 | 99.1% | 8.1 | 9.2 | 0.89× |
| DNN25 | 0 | 41.1% | 597.4 | 280.9 | 2.13× |
| DNN25 | 31 | 41.1% | 612.2 | 242.8 | 2.52× |
| DNN25 | 68 | 41.1% | 570.8 | 235.4 | 2.42× |
| Mac | full | 100.0% | 267.4 | 263.3 | 1.02× |
| Mac | sparse | 32.4% | 260.3 | 108.0 | 2.41× |
| Mac | empty | 0.0% | 292.5 | 25.2 | 11.62× |

### Removing duplicate reads around Whirlwind

The wrapper used to load an interferogram even when Whirlwind read it again.
Restoring the input mask then reopened both result files, read them back and
rewrote their blocks. The updated wrapper uses the input already open in the
Whirlwind adapter and applies that mask to the phase and component labels
**after** solving and before their first write. It preserves both nodata
conventions. Other unwrappers and the separate zeroed-output path keep the
original mask pass.

| Host | IFGs | Removed calls | Solver | Before | After | Gain | CPU before | CPU after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| canis | Tule, 25 | 5.18 | 2.23 | 12.12 | 6.80 | 1.78× | 13.74 | 8.45 |
| DNN25 | Tule, 25 | 8.33 | 3.53 | 20.23 | 13.51 | 1.50× | 22.12 | 14.46 |
| canis | NISAR, 22 | 7.13 | 14.72 | 28.13 | 20.32 | 1.38× | 36.21 | 27.83 |
| DNN25 | Palos Verdes, 45 | 18.01 | 153.41 | 188.16 | 166.82 | 1.13× | 243.96 | 230.20 |
| canis | T077 full | 74.70 | 895.45 | 1,089.34 | 1,045.16 | 1.04× | 1,409.68 | 1,334.68 |

Times are milliseconds per stitched pair on two logical CPUs. We measured four
rounds, reversing the order each round, and report the median of the eight-pair
means after a separate first pair per process. Removed calls times the
redundant read and the two previous mask passes. Solver is the new time inside
Whirlwind alone. Both wall times include file I/O. We checked the full decoded
bytes and masks of both outputs by SHA-256 after timing. See the [individual
measurements](dolphin-core-data/whirlwind-io.csv).

On two full 2,910 by 6,361 Sydney pairs the removed calls took 5.20 of 187.01
seconds, or 2.8%. The solver took 178.70 seconds. Both new results matched
exactly. These two cold probes were run separately and are excluded from the
alternating comparison. The remaining solver time limits what faster raster I/O
can save at this scale.

### Sharing the observed SLCs across simulations

On canis, simulating **one** member of the 434-date Tule Pond stack took 588.4
seconds. Decoding the stack once and mapping it read-only took 37.0 seconds
including the simulation, a **15.91×** gain. The noise calculation itself
stayed close to 22 seconds. The difference was in repeatedly reading
overlapping windows across the compressed inputs. This measurement excludes
phase linking, unwrapping and inversion.

| Step | Wall s | CPU s | Draw s | Read GB | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Read each window | 588.38 | 585.63 | 21.67 | 133.9328 | 0.88 |
| Build the cache | 11.92 | 11.93 | – | 2.1783 | 0.55 |
| Use the cache | 25.07 | 25.06 | 21.48 | 0.0013 | 3.61 |
| Repeat the same draw | 34.28 | 25.12 | 21.54 | 0.0013 | 3.61 |

Each run wrote a 434-band stack and its band VRTs using the same seed and the
same 234 windows on the 786 by 1,140 grid. We hashed every decoded complex
sample and GDAL mask after timing. The [three
hashes](dolphin-core-data/ensemble-cache.csv) matched. Read GB measures Linux
`rchar`, which counts data returned by read calls including cached data. It
excludes memory-mapped access and does not measure bytes fetched from physical
media. Peak resident memory includes the mapped pages and is cumulative within
a process.

Set `ensemble_options.cache_input: true` or pass `--cache-ensemble-input` to
the study driver. Allow eight bytes per pixel per date in addition to the
active simulations, 3.11 GB here. The file is shared by workers across batches
and removed when the simulations finish. Caching is off by default.

We also compared the full output trees from matched short studies with and
without the cache. Within each backend and software environment, all stored
samples and masks were identical. The Mac checks include JAX CPU. All three
hosts include Rust CPU and CubeCL in both the regular and isolated
environments. The last column sums decoded samples across the comparisons.

| Host | Study | Checks | TIFFs per check | Samples |
| --- | --- | ---: | ---: | ---: |
| Mac | Tule 25 | 5 | 5,007 | 57,384,000 |
| canis | NISAR 22 | 4 | 3,210 | 599,457,792 |
| DNN25 | Palos Verdes 45 | 4 | 3,770 | 996,016,128 |

We then compared these cached runs with the current wheels. Across 13 checks,
52,955 TIFFs and 1,652,857,920 decoded samples matched exactly. These short
studies cover the isolated and regular Python environments, including the
Sarlet replay on the Mac.

The single-member reference also exposed an order-of-operations issue in the
original simulator. Computing several draws together could choose a different
matrix multiplication kernel. The current version multiplies one member at a
time within each batch. On each host all 7,695,840 complex samples matched the
snapshot's single-member control bit for bit. This check varied batch position
and size, shared and independent noise, amplitude mode and spatial weights
across six shapes spanning 3 to 434 dates. The 434-date workflow already
assigns one member per simulation job.

### TIFF read-back checks

After timing, `benchmarks/verify_products.py` reads every TIFF band and mask
one storage block at a time. Across 2 successful runs it decoded 2,928,385,680
samples from 58,013 files. A successful decode alone does not establish
numerical agreement. See the [read checks](dolphin-core-data/readback.csv).

We excluded the first `stableFull` CubeCL result for Sydney. Two decoders
failed on one 256 × 256 LZW tile at block row 9, column 30 in band 1 of a
compressed SLC. Its payload differed from an independent four-CPU run in eight
consecutive bytes. The cause is unknown. Outside that tile all 6,521,521,469
decoded samples matched the four-CPU run exactly. We kept the failed output
separate. See the [error record](dolphin-core-data/sydney-read-error.csv).

A separate check of LZW and ZSTD payloads in 76 full-size compressed SLCs from
the first 19 trials found one failed tile in 259,692 nonsparse tiles. This
included both bands across all four bursts. See the [payload
counts](dolphin-core-data/sydney-payloads.csv).

We repeated the eight-CPU run in a new directory with the same settings. All
6,521,587,005 decoded samples across 300 TIFFs now matched both the four-CPU
check and the independent run with direct HDF5 and ZSTD. This rerun used
another card of the same model and a separate eight-CPU allocation.

### A strict mismatch on JAX CUDA

In the first full Sydney JAX CUDA trial, switching from GDAL and LZW to direct
chunks, a shared PS pass and ZSTD **failed** the exact check. We read all
6,521,587,005 decoded samples across 300 GeoTIFFs, including invalid samples.
Only closure-phase coherence differed, first in one of four bursts and then in
the half-precision stitched raster. All masks, phases and interferograms
matched bit for bit. The table gives the affected bands in [strict
audits](dolphin-core-data/strict-audits.csv).

| Trial | Location | Field | Samples | Changed | Mask changes | Max absolute |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| direct | stitched | closure_phase_coh | 18,510,510 | 194 | 0 | 0.0004883 |
| direct | burst | closure_phase_coh | 5,976,822 | 445,655 | 0 | 4.768e-07 |

We replayed one affected block in six fresh JAX processes with the compilation
cache disabled. All 4,039,200 input complex samples matched across GDAL and the
direct reader. Within each process both readers and a repeated GDAL call
produced identical phase and closure arrays. With default XLA autotuning, five
independent compilations matched the first saved raster. With
`XLA_FLAGS=--xla_gpu_autotune_level=0` both readers matched the second saved
raster, including all 197 changed values out of 8,192. The maximum difference
was 2.98 × 10⁻⁷ on that block. The phase hashes also agreed across all
compilations. This reproduces both results by changing GPU compilation alone.
We did not record the original autotuner decisions. See the [input and output
hashes](dolphin-core-data/closure-replay.csv).

RustGIS was evaluated for format compatibility at commit `bc291f6`.
Its [native TIFF path](https://github.com/opengeos/RustGIS/blob/bc291f6e01dc109c602712ef13ba5a2f55b96485/crates/data/src/raster/geotiff.rs#L848-L881)
converts scalar samples to float32. Its
[GDAL bridge](https://github.com/opengeos/RustGIS/blob/bc291f6e01dc109c602712ef13ba5a2f55b96485/crates/data/src/raster/gdal.rs#L1-L20)
uses `gdal_translate` for HDF5 and excludes VRT files. It would require
adaptation for the complex VRT window reads here. The table tests GDAL
via two languages and contains no RustGIS timings.


## Reproducing the measurements

Start in the Dolphin checkout with the wheel installed. Set `SLCS` to a
folder of sorted, dated, single-band complex GeoTIFFs. The S1 example
uses the center of each raster. Save the reference once and use a new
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
python benchmarks/verify_products.py run-native/products
python benchmarks/compare_workflows.py run-ref/products run-native/products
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
