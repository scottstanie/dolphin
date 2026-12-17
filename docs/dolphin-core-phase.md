# Phase linking alone

[Benchmark summary](dolphin-core-benchmarks.md) · [Backend guide](dolphin-core.md)

The [matched runs](#phase-linking-on-identical-blocks) isolate the cost of phase linking. The [convergence check](#how-many-phase-estimates-converge) compares the power iteration with a direct eigensolve.

Each backend gets a separate process. We record the first call separately.
The timer covers the public `run_phase_linking` call through materializing all returned
arrays, including transfers. Input I/O and support selection are outside
this timer. The inputs, options and, where enabled, JAX CPU GLRT masks
and PS data have matching SHA-256 digests. Linux runs use six logical CPUs
with process affinity. The Mac uses eight Rayon threads. Ratios compare
CPU to CPU and GPU to GPU. The last column compares JAX CPU with the native GPU. A dash marks an unavailable backend.

## Phase linking on identical blocks

The cross-host timing series uses `3846dc4`. The packaged build `45f2aeb`
includes later changes to phase uncertainty. The [Mac
replay](dolphin-core-data/release-gains.csv) covers the packaged build. Reading
and writing sit outside this timer. Each backend ran in four fresh processes in
a rotating order. An entry is the median of those four process medians, in
milliseconds. Each process measured five synchronized calls after an untimed
warm-up. All solvers use the original stopping rule. JAX here uses the
unmodified uncertainty snapshot. We separately [compared JAX on this
branch](#how-much-of-the-gain-also-applies-to-jax).

| Host | Stack and method | JAX CPU | Rust CPU | CPU gain | JAX CUDA | CubeCL | GPU gain | CPU to CubeCL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | NISAR 22, EVD | 502.55 | 40.81 | 12.31× | – | 28.99 | – | 17.33× |
| Mac | S1 36, EVD | 2,067.35 | 171.58 | 12.05× | – | 125.38 | – | 16.49× |
| Mac | S1 78, EVD | 1,728.65 | 151.55 | 11.41× | – | 102.95 | – | 16.79× |
| Mac | Tule 25, EVD | 93.55 | 8.97 | 10.43× | – | 8.12 | – | 11.52× |
| Mac | Tule 25, EMI + CRLB | 217.77 | 13.96 | 15.60× | – | 14.72 | – | 14.79× |
| Mac | Tule 25, EVD + flattening | 187.16 | 17.40 | 10.76× | – | 11.90 | – | 15.73× |
| Mac | Tule 25, EVD + grid | 509.41 | 39.90 | 12.77× | – | 48.15 | – | 10.58× |
| canis | NISAR 22, EVD | 1,809.20 | 61.02 | 29.65× | 88.37 | 19.49 | 4.53× | 92.85× |
| canis | NISAR 22, EMI + CRLB + NN | 699.34 | 19.10 | 36.61× | 99.41 | 5.40 | 18.42× | 129.59× |
| canis | S1 36, EVD | 4,865.59 | 196.96 | 24.70× | 194.08 | 58.67 | 3.31× | 82.93× |
| canis | S1 25, EVD | 288.36 | 12.49 | 23.09× | 12.72 | 5.77 | 2.20× | 49.94× |
| canis | S1 25, EMI + CRLB + NN | 497.51 | 16.29 | 30.55× | 100.52 | 7.27 | 13.82× | 68.41× |
| canis | S1 25, EVD + grid | 983.11 | 56.43 | 17.42× | 902.00 | 49.25 | 18.31× | 19.96× |
| canis | S1 78, EVD | 3,790.67 | 184.60 | 20.53× | 111.75 | 44.33 | 2.52× | 85.50× |
| DNN25 | Capella 45, EVD | 11,653.38 | 611.65 | 19.05× | 306.21 | 140.84 | 2.17× | 82.74× |
| DNN25 | Capella 45, EMI + CRLB + NN | 2,970.97 | 108.58 | 27.36× | 167.16 | 55.21 | 3.03× | 53.82× |
| DNN25 | Capella 45, EVD + grid | 1,538.61 | 149.69 | 10.28× | 1,718.87 | 135.77 | 12.66× | 11.33× |
| DNN25 | S1 25, EVD | 379.65 | 16.20 | 23.44× | 18.68 | 7.61 | 2.46× | 49.91× |
| DNN25 | S1 25, EVD + grid | 1,367.15 | 80.05 | 17.08× | 1,159.38 | 74.75 | 15.51× | 18.29× |
| DNN25 | Sydney 25, EVD | 1,843.62 | 98.10 | 18.79× | 78.24 | 28.66 | 2.73× | 64.32× |

Earlier is the Rust CPU solver at `812d7c9`. Since then we vectorized the input
checks and reduced the work done at persistent scatterers. We also changed
covariance on Metal for short stacks. The two rightmost columns show host CPU
time for GPU runs. See [every
observation](dolphin-core-data/current-blocks.csv) and [ratios in each
round](dolphin-core-data/current-gains.csv).

| Host | Stack and method | Earlier ms | Current ms | Gain | Earlier CPU ms | Current CPU ms | CPU gain | JAX CUDA CPU ms | CubeCL CPU ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | NISAR 22, EVD | 47.46 | 40.81 | 1.16× | 229.08 | 223.87 | 1.02× | – | 21.59 |
| Mac | S1 36, EVD | 184.46 | 171.58 | 1.08× | 982.61 | 988.41 | 0.99× | – | 52.26 |
| Mac | S1 78, EVD | 155.08 | 151.55 | 1.02× | 879.48 | 874.77 | 1.01× | – | 29.96 |
| Mac | Tule 25, EVD | 9.26 | 8.97 | 1.03× | 48.11 | 46.42 | 1.04× | – | 6.22 |
| Mac | Tule 25, EMI + CRLB | 18.13 | 13.96 | 1.30× | 84.85 | 79.20 | 1.07× | – | 9.84 |
| Mac | Tule 25, EVD + flattening | 20.18 | 17.40 | 1.16× | 91.03 | 90.56 | 1.01× | – | 7.42 |
| Mac | Tule 25, EVD + grid | 42.46 | 39.90 | 1.06× | 238.50 | 240.99 | 0.99× | – | 202.20 |
| canis | NISAR 22, EVD | 47.40 | 61.02 | 0.78× | 269.41 | 262.82 | 1.03× | 90.70 | 30.58 |
| canis | NISAR 22, EMI + CRLB + NN | 19.62 | 19.10 | 1.03× | 97.90 | 97.12 | 1.01× | 95.06 | 7.75 |
| canis | S1 36, EVD | 208.30 | 196.96 | 1.06× | 1,032.57 | 1,044.68 | 0.99× | 196.26 | 98.31 |
| canis | S1 25, EVD | 19.15 | 12.49 | 1.53× | 52.14 | 53.92 | 0.97× | 15.18 | 9.08 |
| canis | S1 25, EMI + CRLB + NN | 26.58 | 16.29 | 1.63× | 95.05 | 86.45 | 1.10× | 95.78 | 11.67 |
| canis | S1 25, EVD + grid | 69.58 | 56.43 | 1.23× | 322.49 | 318.23 | 1.01× | 899.71 | 266.96 |
| canis | S1 78, EVD | 216.28 | 184.60 | 1.17× | 1,014.44 | 1,040.44 | 0.98× | 113.82 | 59.68 |
| DNN25 | Capella 45, EVD | 628.78 | 611.65 | 1.03× | 3,657.13 | 3,575.02 | 1.02× | 301.04 | 201.56 |
| DNN25 | Capella 45, EMI + CRLB + NN | 110.43 | 108.58 | 1.02× | 609.94 | 584.14 | 1.04× | 155.44 | 225.79 |
| DNN25 | Capella 45, EVD + grid | 151.51 | 149.69 | 1.01× | 853.31 | 820.54 | 1.04× | 1,721.55 | 742.81 |
| DNN25 | S1 25, EVD | 18.55 | 16.20 | 1.15× | 87.31 | 80.43 | 1.09× | 21.75 | 11.73 |
| DNN25 | S1 25, EVD + grid | 82.69 | 80.05 | 1.03× | 460.19 | 457.38 | 1.01× | 1,150.95 | 405.06 |
| DNN25 | Sydney 25, EVD | 103.00 | 98.10 | 1.05× | 515.83 | 496.39 | 1.04× | 80.90 | 49.35 |

All 1,504 returned fields from the final calls of these timed Rust and CubeCL
processes matched the respective earlier build byte for byte, including NaNs.
Different solvers can still produce different results. Both series used shared
machines. The Linux repeats ran on six logical CPUs disjoint from the workflow
jobs and a separate GPU. See the [per-call
timings](dolphin-core-data/current-blocks.csv). The earlier series at `b589e66`
includes [the first vectorization
comparison](dolphin-core-data/vector-blocks.csv) and
[speedups](dolphin-core-data/vector-gains.csv). Linux round zero in that series
checks old and new outputs before timing. Host load varied between series.

## How much of the gain also applies to JAX?

One change speeds up every backend. For each cell with several persistent
scatterers, compute the phase and uncertainty proxy only at the winning sample.
JAX uses its original selection routine. The native paths select the winner in
Rust. The first and fourth numeric columns show JAX on this branch in
milliseconds. JAX gain divides the snapshot time by that JAX time. Solver gain
compares the two implementations on this branch, with the shared optimization
in both. Earlier GPU compares CubeCL at `812d7c9` with CubeCL at `3846dc4` on
the same device.

| Host | Stack and method | JAX CPU ms | JAX CPU gain | CPU solver gain | JAX CUDA ms | JAX CUDA gain | GPU solver gain | Earlier GPU / current |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | NISAR 22, EVD | 505.94 | 0.99× | 12.40× | – | – | – | 1.22× |
| Mac | S1 36, EVD | 2,028.49 | 1.02× | 11.82× | – | – | – | 1.06× |
| Mac | S1 78, EVD | 1,695.25 | 1.02× | 11.19× | – | – | – | 1.04× |
| Mac | Tule 25, EVD | 94.23 | 0.99× | 10.51× | – | – | – | 1.19× |
| Mac | Tule 25, EMI + CRLB | 215.34 | 1.01× | 15.43× | – | – | – | 1.37× |
| Mac | Tule 25, EVD + flattening | 187.08 | 1.00× | 10.75× | – | – | – | 1.29× |
| Mac | Tule 25, EVD + grid | 511.79 | 1.00× | 12.83× | – | – | – | 1.03× |
| canis | NISAR 22, EVD | 1,669.71 | 1.08× | 27.36× | 90.12 | 0.98× | 4.62× | 1.00× |
| canis | NISAR 22, EMI + CRLB + NN | 682.44 | 1.02× | 35.72× | 97.72 | 1.02× | 18.11× | 1.17× |
| canis | S1 36, EVD | 4,717.00 | 1.03× | 23.95× | 178.82 | 1.09× | 3.05× | 1.16× |
| canis | S1 25, EVD | 289.87 | 0.99× | 23.21× | 12.49 | 1.02× | 2.16× | 1.22× |
| canis | S1 25, EMI + CRLB + NN | 511.67 | 0.97× | 31.42× | 84.49 | 1.19× | 11.62× | 2.24× |
| canis | S1 25, EVD + grid | 1,004.64 | 0.98× | 17.80× | 874.89 | 1.03× | 17.76× | 1.03× |
| canis | S1 78, EVD | 4,153.10 | 0.91× | 22.50× | 105.94 | 1.05× | 2.39× | 1.02× |
| DNN25 | Capella 45, EVD | 11,199.93 | 1.04× | 18.31× | 302.81 | 1.01× | 2.15× | 1.09× |
| DNN25 | Capella 45, EMI + CRLB + NN | 3,036.16 | 0.98× | 27.96× | 163.90 | 1.02× | 2.97× | 1.06× |
| DNN25 | Capella 45, EVD + grid | 1,536.09 | 1.00× | 10.26× | 1,731.80 | 0.99× | 12.76× | 1.01× |
| DNN25 | S1 25, EVD | 370.98 | 1.02× | 22.91× | 19.07 | 0.98× | 2.51× | 1.17× |
| DNN25 | S1 25, EVD + grid | 1,355.89 | 1.01× | 16.94× | 1,150.91 | 1.01× | 15.40× | 1.10× |
| DNN25 | Sydney 25, EVD | 1,776.38 | 1.04× | 18.11× | 79.22 | 0.99× | 2.76× | 1.32× |

All comparisons use the same input, masks and convergence settings. The JAX
columns on the summary page use the original uncertainty snapshot. See [all
paired ratios](dolphin-core-data/current-gains.csv).

The next table weights each stack and estimator setup equally. Host CPU time
sums process time across all threads.

| Host | Device | Cases | Median wall gain | Median host CPU gain | Above 10× |
| --- | --- | ---: | ---: | ---: | ---: |
| Mac | CPU | 7 | 11.82× | 3.20× | 7 |
| canis | CPU | 7 | 23.95× | 8.72× | 7 |
| canis | CUDA | 7 | 4.62× | 3.00× | 3 |
| DNN25 | CPU | 6 | 18.21× | 5.36× | 6 |
| DNN25 | CUDA | 6 | 2.87× | 1.78× | 2 |

## Earlier implementation

We also kept the first set of measurements to show what changed during
optimization. Each entry below is a median of five warm calls in
milliseconds. These runs use the same inputs as the current solver.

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

## Unmodified phase-linking baseline

These runs import the unmodified uncertainty snapshot into the same harness.
They use the same hashed inputs and devices as the earlier implementation.
Numbers are warm medians in milliseconds.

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

## Repeatability on the small Mac chip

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

## Filling persistent scatterers

We timed selection and replacement in isolation, both with and without the
dispersion proxy for uncertainty. Times are medians in milliseconds over 11
calls per configuration. These are real input stacks. For NISAR and Capella we
sampled a mask to stress this code path. The remaining masks come from the
amplitude cut. Compare the proxy columns only when estimating that specific
step. The gain does not apply to the whole workflow. See [all calls and output
hashes](dolphin-core-data/persistent-scatterers.csv).

| Host | Stack | Mask | Points | Old ms | New ms | Old + proxy | New + proxy | Gain with proxy |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN25 | Capella 45 | sampled | 5,748 | 30.07 | 21.20 | 1,497.34 | 28.79 | 52.01× |
| DNN25 | S1 25 | measured | 788 | 2.01 | 0.87 | 10.88 | 1.37 | 7.92× |
| DNN25 | Sydney 25 | measured | 2,662 | 4.56 | 2.35 | 58.32 | 2.91 | 20.04× |
| Mac | NISAR 22 | sampled | 5,237 | 8.69 | 7.20 | 57.05 | 6.84 | 8.34× |
| Mac | S1 36 | measured | 4,187 | 6.61 | 4.10 | 79.82 | 5.15 | 15.51× |
| Mac | S1 78 | measured | 2,100 | 4.97 | 3.07 | 49.76 | 4.03 | 12.34× |
| Mac | Tule 25 | measured | 788 | 0.69 | 0.37 | 5.67 | 0.62 | 9.20× |
| canis | NISAR 22 | sampled | 5,237 | 11.66 | 10.15 | 52.27 | 12.45 | 4.20× |
| canis | S1 36 | measured | 4,187 | 10.46 | 6.52 | 81.09 | 7.15 | 11.34× |
| canis | S1 25 | measured | 788 | 1.22 | 0.70 | 3.96 | 0.94 | 4.24× |
| canis | S1 78 | measured | 2,100 | 8.15 | 5.17 | 43.40 | 6.60 | 6.58× |

## Metal covariance on 17 to 31 dates

The Metal kernel now loads a window once per workgroup. It assigns each date
pair by circular separation, with a single owner for pairs exactly half a turn
apart. This keeps the accumulation order while reducing repeated loads. CUDA
keeps the tiled kernel. In a separate Mac replay, we alternated the two
implementations in random order. Each entry is a median of three medians of 20
calls to the complete phase function. See [the trial
timings](dolphin-core-data/metal-short-stacks.csv).

| Stack and method | Tiled ms | Shared window ms | Gain |
| --- | ---: | ---: | ---: |
| NISAR 22, EVD | 32.82 | 27.39 | 1.20× |
| Tule 25, EVD | 8.05 | 7.29 | 1.10× |
| Tule 25, EMI + CRLB | 14.14 | 12.86 | 1.10× |
| Tule 25, EVD + flattening | 13.27 | 11.23 | 1.18× |
| Tule 25, EVD + grid | 46.00 | 45.01 | 1.02× |

## Phase linking with one to six CPUs

We also tested the public phase-linking call at `ef96a30` with CPU affinity
restricted to one, two, four or six logical CPUs on separate physical cores.
The Rayon pool used the same number of threads. Each result is a median of four
fresh processes, each with five synchronized warm calls. We rotated the
ordering of the backends and CPU allocations each round. The inputs and PS and
GLRT masks have the same SHA-256 digest at every size on each stack. The grid
case includes nine sampling factors per date and two coherence diagonals.

| Host | Stack | CPUs | JAX CPU | Rust | Gain | CPU ratio | JAX CUDA | CubeCL | Gain | CPU ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN25 | Tule 25 | 1 | 310.1 | 64.1 | 4.83× | 4.83× | 15.1 | 8.0 | 1.90× | 1.89× |
| DNN25 | Tule 25 | 2 | 329.7 | 35.7 | 9.24× | 6.12× | 18.2 | 9.6 | 1.90× | 2.10× |
| DNN25 | Tule 25 | 4 | 360.6 | 18.8 | 19.23× | 7.81× | 21.1 | 11.2 | 1.89× | 1.62× |
| DNN25 | Tule 25 | 6 | 365.2 | 16.2 | 22.59× | 7.50× | 21.2 | 10.1 | 2.10× | 1.62× |
| DNN25 | Tule 25 + grid | 1 | 1,310.7 | 412.4 | 3.18× | 3.17× | 1,095.4 | 348.3 | 3.14× | 3.10× |
| DNN25 | Tule 25 + grid | 2 | 1,318.7 | 221.2 | 5.96× | 3.57× | 1,143.8 | 179.9 | 6.36× | 3.32× |
| DNN25 | Tule 25 + grid | 4 | 1,333.0 | 121.5 | 10.97× | 3.80× | 1,108.1 | 112.5 | 9.85× | 2.95× |
| DNN25 | Tule 25 + grid | 6 | 1,313.6 | 84.1 | 15.62× | 3.63× | 1,117.6 | 81.3 | 13.75× | 2.76× |
| DNN25 | Sydney 25 | 1 | 1,967.0 | 441.3 | 4.46× | 4.46× | 70.0 | 36.8 | 1.90× | 1.89× |
| DNN25 | Sydney 25 | 2 | 1,783.0 | 252.2 | 7.07× | 4.72× | 71.1 | 36.3 | 1.96× | 1.66× |
| DNN25 | Sydney 25 | 4 | 1,885.0 | 132.8 | 14.19× | 5.33× | 80.4 | 38.2 | 2.10× | 1.48× |
| DNN25 | Sydney 25 | 6 | 1,796.8 | 97.8 | 18.36× | 5.49× | 72.6 | 37.2 | 1.95× | 1.35× |
| canis | NISAR 22 | 1 | 1,812.0 | 236.5 | 7.66× | 7.66× | 73.1 | 22.9 | 3.19× | 3.20× |
| canis | NISAR 22 | 2 | 1,374.3 | 122.2 | 11.25× | 8.08× | 72.7 | 17.3 | 4.21× | 3.09× |
| canis | NISAR 22 | 4 | 1,566.7 | 62.0 | 25.26× | 9.24× | 73.3 | 15.6 | 4.70× | 2.64× |
| canis | NISAR 22 | 6 | 1,460.6 | 42.8 | 34.14× | 9.60× | 74.7 | 16.9 | 4.42× | 2.34× |
| canis | Tule 25 | 1 | 272.3 | 44.2 | 6.16× | 6.16× | 11.8 | 5.4 | 2.19× | 2.21× |
| canis | Tule 25 | 2 | 192.6 | 23.7 | 8.12× | 6.33× | 10.9 | 6.7 | 1.62× | 1.61× |
| canis | Tule 25 | 4 | 264.6 | 13.0 | 20.31× | 8.80× | 11.0 | 6.6 | 1.67× | 1.47× |
| canis | Tule 25 | 6 | 252.8 | 11.3 | 22.31× | 9.69× | 11.7 | 6.5 | 1.81× | 1.50× |
| canis | Tule 25 + grid | 1 | 1,037.7 | 281.5 | 3.69× | 3.69× | 824.5 | 250.9 | 3.29× | 3.17× |
| canis | Tule 25 + grid | 2 | 921.5 | 149.0 | 6.18× | 3.64× | 819.3 | 127.8 | 6.41× | 3.28× |
| canis | Tule 25 + grid | 4 | 958.4 | 74.6 | 12.85× | 4.07× | 813.8 | 66.4 | 12.25× | 3.27× |
| canis | Tule 25 + grid | 6 | 919.9 | 51.3 | 17.92× | 4.15× | 819.6 | 49.5 | 16.55× | 3.28× |

Wall times are in ms. Gain divides JAX elapsed time by native elapsed time on
the same device. CPU ratio divides JAX process CPU time by native process CPU
time, including all threads. Values below one mean the native call used more
CPU time. The GPU columns include transfers and CPU work, including the
uncertainty solve in the grid case. The [per-call
measurements](dolphin-core-data/phase-scaling.csv) include CPU times,
affinities, input hashes and comparisons against the earlier builds.

## Block accuracy

Against JAX CPU, across 53 comparisons the largest per-case phase p99 was 42.93
microradians. A total of 22 of 10,654,003 phase comparisons exceeded 1 mrad.
These comparisons include JAX CUDA. The largest individual difference was
21.487 mrad. The test counts 0 mask differences across all returned fields. For
estimator choices, block counts and sampling factors the largest common-valid
difference was 0. See [all block errors](dolphin-core-data/block-errors.csv).

## Do the iterations converge?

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

## How many phase estimates converge?

For each valid window we independently formed the normalized coherence matrix
from the input SLCs in complex128, multiplied it elementwise by its magnitude,
took the leading Hermitian eigenvector and referenced it to the configured
acquisition. We compared the wrapped angle at every other date. The test omits
PS substitutions, missing support, nonunique or undefined phases and the
reference date. Each solver used identical input samples and support at a given
setting. Direct solutions run outside the timers. They check the numerical
method and do not establish physical truth.

The three policies are **A** (49 updates, tolerance 1e-5, the unchanged
default), **B** (1,000 updates, 1e-5), and **C** (1,000 updates, 1e-7). In the
first table, counts include all dates and windows in the tested blocks for each
host. A time ratio above one means more wall time. Each ratio is the median of
the separate case ratios. We used one process with three warm calls per case,
backend and setting. JAX here uses the configurable demo implementation.

| Host | Backend | Phases | A >1 mrad | B >1 mrad | C >1 mrad | A >0.1 rad | C >0.1 rad | B/A time | C/A time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | Rust | 954,796 | 59,238 | 4,104 | 350 | 18,240 | 45 | 1.11× | 1.06× |
| Mac | CubeCL | 954,796 | 59,238 | 4,100 | 351 | 18,240 | 45 | 1.09× | 1.22× |
| Mac | JAX CPU | 954,796 | 59,240 | 4,102 | 350 | 18,240 | 45 | 4.34× | 6.90× |
| canis | Rust | 954,796 | 59,238 | 4,104 | 350 | 18,240 | 45 | 0.94× | 1.02× |
| canis | CubeCL | 954,796 | 59,239 | 4,092 | 350 | 18,240 | 45 | 1.02× | 1.15× |
| canis | JAX CPU | 954,796 | 59,240 | 4,102 | 355 | 18,240 | 45 | 4.29× | 7.51× |
| canis | JAX CUDA | 954,796 | 59,256 | 4,099 | 348 | 18,240 | 45 | 2.46× | 4.12× |
| DNN25 | Rust | 1,273,344 | 800,239 | 30,899 | 1,204 | 192,283 | 77 | 1.33× | 1.36× |
| DNN25 | CubeCL | 1,273,344 | 800,242 | 30,894 | 1,205 | 192,283 | 77 | 1.16× | 1.36× |
| DNN25 | JAX CPU | 1,273,344 | 800,240 | 30,871 | 1,204 | 192,283 | 77 | 9.16× | 8.88× |
| DNN25 | JAX CUDA | 1,273,344 | 800,236 | 30,901 | 1,205 | 192,283 | 77 | 4.26× | 4.31× |

The second table breaks out the native implementations. Errors are maxima in
radians. The final column counts windows with at least one phase error above
0.1 radians under C. Extra iterations can change downstream unwrapping. Keep
the default for a direct migration comparison and evaluate the alternatives
with a fixed reference pixel.

| Host | Case | Solver | Windows | A ms | B ms | C ms | A error | B error | C error | C >0.1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | NISAR 22 | Rust | 8,192 | 39.97 | 44.77 | 38.67 | 0.1127 | 0.009551 | 6.653e-05 | 0 |
| Mac | Tule 36 | Rust | 14,490 | 183.65 | 185.74 | 191.27 | 3.14 | 1.29 | 1.29 | 2 |
| Mac | Tule 78 | Rust | 3,230 | 146.20 | 161.89 | 183.07 | 3.041 | 0.05173 | 0.0005328 | 0 |
| Mac | Tule 25 | Rust | 1,121 | 8.45 | 9.76 | 9.11 | 2.955 | 0.006498 | 5.7e-05 | 0 |
| Mac | NISAR 22 | CubeCL | 8,192 | 33.80 | 34.57 | 38.40 | 0.1127 | 0.009552 | 3.997e-05 | 0 |
| Mac | Tule 36 | CubeCL | 14,490 | 131.15 | 153.76 | 170.92 | 3.14 | 1.29 | 1.29 | 2 |
| Mac | Tule 78 | CubeCL | 3,230 | 107.15 | 123.90 | 167.39 | 3.041 | 0.05178 | 0.0003079 | 0 |
| Mac | Tule 25 | CubeCL | 1,121 | 16.62 | 12.31 | 13.43 | 2.955 | 0.006505 | 6.187e-05 | 0 |
| canis | NISAR 22 | Rust | 8,192 | 48.52 | 42.03 | 45.69 | 0.1127 | 0.009551 | 6.653e-05 | 0 |
| canis | Tule 36 | Rust | 14,490 | 187.58 | 201.45 | 229.80 | 3.14 | 1.29 | 1.29 | 2 |
| canis | Tule 25 | Rust | 1,121 | 17.66 | 9.71 | 10.79 | 2.955 | 0.006498 | 5.7e-05 | 0 |
| canis | Tule 78 | Rust | 3,230 | 165.26 | 165.87 | 181.52 | 3.041 | 0.05173 | 0.0005328 | 0 |
| canis | NISAR 22 | CubeCL | 8,192 | 17.61 | 17.07 | 16.15 | 0.1127 | 0.009553 | 6.837e-05 | 0 |
| canis | Tule 36 | CubeCL | 14,490 | 71.50 | 75.96 | 80.22 | 3.14 | 1.29 | 1.29 | 2 |
| canis | Tule 25 | CubeCL | 1,121 | 6.81 | 4.81 | 7.98 | 2.955 | 0.00636 | 4.565e-05 | 0 |
| canis | Tule 78 | CubeCL | 3,230 | 42.76 | 46.26 | 59.90 | 3.041 | 0.05186 | 0.0005631 | 0 |
| DNN25 | Palos Verdes 45 | Rust | 24,192 | 665.68 | 886.96 | 903.80 | 3.141 | 1.358 | 1.358 | 2 |
| DNN25 | Tule 25 | Rust | 1,121 | 20.47 | 19.86 | 21.14 | 2.955 | 0.006498 | 5.7e-05 | 0 |
| DNN25 | Sydney 25 | Rust | 7,583 | 119.85 | 185.14 | 239.28 | 3.141 | 0.4998 | 0.4998 | 8 |
| DNN25 | Palos Verdes 45 | CubeCL | 24,192 | 154.19 | 220.69 | 293.37 | 3.141 | 1.358 | 1.358 | 2 |
| DNN25 | Tule 25 | CubeCL | 1,121 | 11.38 | 12.11 | 13.10 | 2.955 | 0.00636 | 4.565e-05 | 0 |
| DNN25 | Sydney 25 | CubeCL | 7,583 | 38.07 | 44.08 | 51.78 | 3.141 | 0.4998 | 0.4998 | 8 |

The [full numerical checks and timers](dolphin-core-data/evd-convergence.csv)
include quantiles, CPU time and all warm calls. Digests cover the SLCs and
solver options, so the digest changes when the tolerance changes. Increasing
the cap cannot guarantee convergence in a fixed number of steps. A small change
of the full vector can still rotate a component of very small magnitude.

### Longer iterations and the remaining outliers

We replayed every supported native window with the same inputs. The four center
columns count phase errors above 1 mrad against the direct solve. Labels give
the maximum updates and Euclidean tolerance. The last two columns use 4,096
updates at 1e-7. Each row counts the same phase once for each policy. These
numbers measure convergence to a model whose input includes noise.

| Host | Solver | Phases | 49 · 1e-5 | 1,000 · 1e-7 | 4,096 · 1e-6 | 4,096 · 1e-7 | >0.1 rad | Max rad |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | Rust | 954,796 | 59,238 | 350 | 55 | 1 | 0 | 0.004593 |
| Mac | CubeCL | 954,796 | 59,238 | 351 | 54 | 1 | 0 | 0.003277 |
| canis | Rust | 954,796 | 59,238 | 350 | 55 | 1 | 0 | 0.004593 |
| canis | CubeCL | 954,796 | 59,239 | 350 | 54 | 1 | 0 | 0.004343 |
| DNN25 | Rust | 1,273,344 | 800,239 | 1,204 | 296 | 1 | 0 | 0.001115 |
| DNN25 | CubeCL | 1,273,344 | 800,242 | 1,205 | 295 | 2 | 0 | 0.001336 |

For the Mac 36-date Sentinel-1 block, the largest Rust error with 1,000 updates
was 1.290 rad at row 118, column 79, date 14. The second eigenvalue there was
0.99664 times the first. At 4,096 updates the worst location changed to (32, 4,
23). Its component magnitude in the unit direct eigenvector was only 6.44e-05.
Increasing the cap again to 16,384 left that maximum at 0.00459 rad. The
indices are zero-based. See [worst windows and solver
settings](dolphin-core-data/evd-detail.csv) and the [two-thread limit
check](dolphin-core-data/evd-limits.csv).

## Sampling uncertainty coverage

Passing a phase comparison between backends does not guarantee a usable
uncertainty estimate. We applied a 3 × 3 spatial grid to five real EVD blocks.
A factor is complete only when all dates and all nine columns are finite. A
window with any phase more than 1 mrad from the direct solution fails the
convergence check. The estimator, spectral gap, component magnitudes and number
of populated clusters must also pass. The masks include every pixel, including
pixels without a phase estimate.

The timing includes phase linking and the clustered sampling calculation, which
runs on the CPU for both native backends. We repeated the public call three
times after warming up in each process and rotated three processes per backend
on the Mac and four on Linux. For this stopping-rule comparison we used JAX
from the demo branch, which accepts the same settings as the native backends.
The final two columns give the range of **complete** factor counts across
processes and the largest number of pixel validity changes against JAX CPU. See
[the process results](dolphin-core-data/factor-coverage.csv).

| Host | Scene | Updates | JAX CPU ms | Rust ms | JAX CUDA ms | CubeCL ms | Checked | Over 1 mrad | Complete | Changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | Tule 25 | 49 | 453.9 | 35.0 | – | 37.4 | 1,121 | 80 | 1,040 | 0 |
| Mac | Tule 25 | 1,000 | 1,042.1 | 33.0 | – | 41.7 | 1,121 | 0 | 1,120 | 0 |
| Mac | Tule 78 | 49 | 2,079.6 | 234.2 | – | 234.5 | 626 | 18 | 608 | 0 |
| Mac | Tule 78 | 1,000 | 3,621.5 | 224.9 | – | 237.6 | 626 | 0 | 626 | 0 |
| Mac | Capella 45 | 49 | 716.0 | 61.0 | – | 67.1 | 672 | 596 | 76 | 0 |
| Mac | Capella 45 | 1,000 | 1,514.8 | 79.3 | – | 86.8 | 672 | 0 | 672 | 0 |
| Mac | Sydney 25 | 49 | 545.1 | 42.5 | – | 50.5 | 1,428 | 1,165 | 263 | 0 |
| Mac | Sydney 25 | 1,000 | 1,117.1 | 59.5 | – | 48.9 | 1,428 | 19 | 1,409 | 0 |
| Mac | Sydney 25 | 4,096 | 2,728.8 | 80.3 | – | 60.4 | 1,428 | 0 | 1,428 | 0 |
| Mac | NISAR 22 | 49 | 697.8 | 68.7 | – | 60.1 | 2,048 | 0 | 2,048 | 0 |
| Mac | NISAR 22 | 1,000 | 696.8 | 71.3 | – | 59.1 | 2,048 | 0 | 2,048 | 0 |
| canis | Tule 25 | 49 | 824.5 | 81.5 | 664.9 | 62.7 | 1,121 | 80 | 1,040 | 0 |
| canis | Tule 25 | 1,000 | 1,700.6 | 71.9 | 685.6 | 66.3 | 1,121 | 0 | 1,120 | 0 |
| canis | Tule 78 | 49 | 3,174.8 | 472.6 | 2,455.8 | 447.9 | 626 | 18 | 608 | 0 |
| canis | Tule 78 | 1,000 | 10,138.2 | 501.6 | 2,492.5 | 459.4 | 626 | 0 | 626 | 0 |
| canis | NISAR 22 | 49 | 1,145.8 | 155.5 | 811.8 | 127.6 | 2,048 | 0 | 2,048 | 0 |
| canis | NISAR 22 | 1,000 | 1,206.8 | 132.8 | 886.6 | 150.6 | 2,048 | 0 | 2,048 | 0 |

Checked counts valid windows compared to a direct complex128 solution. Over 1
mrad counts windows with at least one offending date. We used the default
vector tolerance of 1e-5 at 49 updates and 1e-7 at both longer limits. On
common valid entries the largest absolute factor difference from JAX CPU was
9.54e-07 rad. The maximum number of pixels with different block counts was 0.

On the Mac, the tighter stopping rule raised coverage on the 45-date Palos
Verdes block from **76 to 672 of 672 pixels**. In Sydney it raised coverage
from 263 to 1,409 of 1,428 directly checked windows. One of the 1,121 directly
checked Tule 25 windows had just one populated cluster, at output row 28,
column 9. Even after all phases passed, only 1,120 windows could supply a
sampling covariance. This experiment measures numerical convergence. Tightening
the stopping rule also changes the input to unwrapping.

For reproduction use the same source checkout on every backend. Add `--grid 3 3
--check-evd --repeats 3` to the unflattened block benchmark. The center crops
are 144 × 180 on Tule 25 and Sydney, 108 × 144 on Tule 78, 84 × 96 on Capella
and 256 × 256 on NISAR. Use `--nearest 2` on Tule 25. The two Sentinel-1 stacks
use JAX CPU GLRT support with the 0.25 PS threshold, including the 78-date
subset starting at index 352 in the full Tule stack. Capella and NISAR use
rectangular windows.

### CPU cost of the sampling factors

The sampling kernel groups samples by cluster, then adds four weighted outer
products per matrix traversal in their original order. For EVD it applies the
Hermitian differential to the selected vector directly. The timings below cover
just `sampling_factors` with the same saved phases and support. We ran eight
pairs of fresh processes per case, reversing the order each round. Each process
used one Rayon thread, checked its result against the saved output, timed five
calls and checked again. Factors and block counts matched byte for byte.
Medians are CPU milliseconds per call. Wins count rounds with lower CPU time.
See [timings and combined hashes](dolphin-core-data/factor-timing.csv).

| Host | Case | Solver | Before | After | CPU saved | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Mac | NISAR 22 | EMI | 176.5 | 163.8 | 7.2% | 8/8 |
| Mac | Tule 25 | EMI | 206.1 | 191.6 | 7.0% | 8/8 |
| Mac | Tule 25 | EVD | 165.1 | 143.7 | 12.9% | 8/8 |
| Mac | Tule 45 | EVD | 473.5 | 425.0 | 10.3% | 8/8 |
| Mac | Tule 78 | EVD | 1,232.0 | 1,150.5 | 6.6% | 8/8 |
| canis | NISAR 22 | EMI | 680.5 | 634.3 | 6.8% | 8/8 |
| canis | Tule 25 | EMI | 369.6 | 348.2 | 5.8% | 6/8 |
| canis | Tule 25 | EVD | 280.9 | 265.6 | 5.4% | 6/8 |
| canis | Tule 78 | EVD | 2,147.8 | 2,073.5 | 3.5% | 6/8 |
| DNN25 | Capella 45 | EMI | 636.0 | 591.6 | 7.0% | 8/8 |
| DNN25 | Capella 45 | EVD | 586.8 | 541.2 | 7.8% | 8/8 |
| DNN25 | Sydney 25 | EVD | 384.1 | 341.0 | 11.2% | 8/8 |
| DNN25 | Tule 25 | EVD | 332.4 | 293.4 | 11.7% | 8/8 |

### How the stopping rule affects displacement

We changed the maximum from 49 to 1,000 updates and tightened the tolerance
from 1e-5 to 1e-7 on **each backend separately**. All runs use a fixed
reference and the original nodata convention. Times include the workflow
through velocity. The Mac runs use Sarlet's timer after imports. The Linux CLI
timer includes startup. Each Mac and JAX setting ran once. The Linux native
columns use the median of two trials when available. These small samples
illustrate cost and sensitivity.

Valid counts are displacement observations. Above 1 mm counts observations with
an absolute difference over 1 mm. At cycles counts how many were at pixels
where at least one unwrapped pair changed by more than π after referencing.
These counts establish overlap only. Pixels counts distinct locations above the
displacement threshold. Rates counts velocity pixels above 1 mm/year. Maxima
are absolute differences in mm or mm/year.

| Stack | Solver | Default s | Tighter s | Valid | Above 1 mm | At cycles | Pixels | Max mm | Rates | Max mm/y |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tule 25 | JAX CPU | 12.81 | 11.84 | 27,432 | 351 | 348 | 33 | 37.05 | 29 | 49.70 |
| Tule 25 | Rust | 3.62 | 3.55 | 27,432 | 351 | 348 | 33 | 37.05 | 29 | 49.70 |
| Tule 25 | CubeCL | 3.42 | 3.50 | 27,432 | 351 | 348 | 33 | 37.05 | 29 | 49.70 |
| Tule 25 segmented | JAX CPU | 40.29 | 42.10 | 27,456 | 569 | 527 | 43 | 41.74 | 36 | 58.29 |
| Tule 25 segmented | Rust | 16.07 | 16.98 | 27,456 | 569 | 527 | 43 | 41.74 | 36 | 58.29 |
| Tule 25 segmented | CubeCL | 16.12 | 16.67 | 27,456 | 569 | 527 | 43 | 41.74 | 36 | 58.29 |
| NISAR 22 | JAX CPU | 18.15 | 37.28 | 322,875 | 206 | 14 | 18 | 16.76 | 14 | 9.67 |
| NISAR 22 | Rust | 7.40 | 7.33 | 322,875 | 206 | 14 | 18 | 16.76 | 14 | 9.67 |
| NISAR 22 | CubeCL | 8.99 | 8.96 | 322,875 | 206 | 14 | 18 | 16.76 | 14 | 9.67 |
| NISAR 22 | JAX CUDA | 20.03 | 19.69 | 322,875 | 203 | 14 | 17 | 16.76 | 13 | 9.68 |
| Palos Verdes 45 | JAX CPU | 67.41 | 263.32 | 2,084,500 | 869,728 | 869,724 | 42,757 | 109.95 | 39,352 | 342.65 |
| Palos Verdes 45 | Rust | 25.22 | 26.09 | 2,084,500 | 869,722 | 869,718 | 42,756 | 109.95 | 39,351 | 342.65 |
| Palos Verdes 45 | CubeCL | 23.75 | 23.34 | 2,084,500 | 869,728 | 869,724 | 42,757 | 109.95 | 39,352 | 342.65 |
| Palos Verdes 45 | JAX CUDA | 45.09 | 42.95 | 2,084,500 | 869,753 | 869,749 | 42,757 | 109.95 | 39,353 | 342.65 |

Holding each stopping rule fixed gives a different result. The following
comparisons change the phase solver, native support search where applicable,
and the inversion backend together. Δ mask counts displacement observations
valid on only one side. Errors and counts use common valid samples. D denotes
the default and T denotes the tighter setting.

| Stack | Backends | D Δ mask | D >1 mm | D max mm | D max mm/y | T Δ mask | T >1 mm | T max mm | T max mm/y |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tule 25 | JAX CPU to Rust | 0 | 0 | 0.2945 | 0.1857 | 0 | 0 | 0.2948 | 0.1858 |
| Tule 25 | JAX CPU to Metal | 0 | 0 | 0.2945 | 0.1857 | 0 | 0 | 0.2948 | 0.1858 |
| Tule 25 segmented | JAX CPU to Rust | 0 | 0 | 0.0005 | 0.0005 | 0 | 0 | 0.0005 | 0.0008 |
| Tule 25 segmented | JAX CPU to Metal | 0 | 0 | 0.0005 | 0.0005 | 0 | 0 | 0.0008 | 0.0014 |
| NISAR 22 | JAX CPU to Rust | 0 | 0 | 0.0021 | 0.0013 | 0 | 0 | 0.0033 | 0.0008 |
| NISAR 22 | JAX CUDA to CubeCL | 0 | 2 | 1.2984 | 1.0289 | 0 | 0 | 0.1908 | 0.0885 |
| Palos Verdes 45 | JAX CPU to Rust | 0 | 0 | 0.0007 | 0.0005 | 0 | 5 | 7.6975 | 12.1304 |
| Palos Verdes 45 | JAX CUDA to CubeCL | 0 | 27 | 2.7813 | 9.9633 | 0 | 37 | 15.7674 | 34.7753 |

On segmented Tule data, Rust changed 569 of 27,456 displacement observations by
more than 1 mm. Of these, 527 were at pixels with changed unwrap cycles. 707
ensemble standard deviations moved by over 1 mm, with a maximum change of 20.71
mm. Keeping purely imaginary samples in both runs still gave 569 displacement
changes above 1 mm. Moving from 1,000 to 4,096 updates at 1e-7 on the original
mask changed the Rust displacements by at most 0.071 mm. The default remains
unchanged. Treat a different stopping rule as a scientific change and rerun
from fresh outputs.

Inspect [per-run settings](dolphin-core-data/evd-workflows.csv), [product
comparisons](dolphin-core-data/evd-products.csv) and [cycle and mask
locations](dolphin-core-data/evd-cycles.csv). The CSV policies are `fast` for
the default, `refined` for 1,000 updates at 1e-7 and `extended` for 4,096 at
1e-7. `both` and `alt` repeat the first two policies with the two-component
mask. The latter two are sensitivity checks.
