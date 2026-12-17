# Is the Python call to GDAL expensive?

[Benchmark summary](dolphin-core-benchmarks.md) · [Backend guide](dolphin-core.md)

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
eligible, and assembles complete TIFF tile rows before writing linked
phases when they fit the memory budget.
Overlapping timed calls are inclusive and cannot be added to obtain wall time.

RustGIS was evaluated for format compatibility at commit `bc291f6`.
Its [native TIFF path](https://github.com/opengeos/RustGIS/blob/bc291f6e01dc109c602712ef13ba5a2f55b96485/crates/data/src/raster/geotiff.rs#L848-L881)
converts scalar samples to float32. Its
[GDAL bridge](https://github.com/opengeos/RustGIS/blob/bc291f6e01dc109c602712ef13ba5a2f55b96485/crates/data/src/raster/gdal.rs#L1-L20)
uses `gdal_translate` for HDF5 and excludes VRT files. It would require
adaptation for the complex VRT window reads here. The table tests GDAL
via two languages and contains no RustGIS timings.

## Active time on the full Sydney inputs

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
| JAX CPU | GDAL | 171.5 | – | – | 552.4 | 118.2 | 78.0 | 83.2 |
| Rust | GDAL | 95.4 | – | – | 116.0 | 22.7 | 50.3 | 26.0 |
| JAX CUDA | GDAL | 132.4 | – | – | 44.6 | 72.3 | 77.8 | 82.7 |
| CubeCL | GDAL | 98.6 | – | – | 18.4 | 8.6 | 50.8 | 26.6 |
| CubeCL | Chunks + ZSTD | 4.4 | 5.8 | 25.2 | 23.7 | 5.6 | 25.4 | 16.8 |
| JAX CUDA | Reuse + ZSTD | 3.9 | 24.7 | – | 43.0 | 70.7 | 47.4 | 75.1 |
| CubeCL | Direct + ZSTD + checked PS, 4 CPUs | 6.4 | 6.9 | 47.8 | 30.1 | 8.1 | 23.4 | 20.0 |
| JAX CUDA | GDAL + staged PS, 4 CPUs | 226.0 | – | – | 58.4 | 68.8 | 75.5 | 80.5 |
| CubeCL | GDAL + staged PS, 4 CPUs | 151.7 | – | – | 40.5 | 11.3 | 46.4 | 28.6 |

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

## Adjacent HDF5 chunks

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

## Reusing phase tiles during stitching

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

## Waking idle writers

After a writer finished its last block it could spend up to another half second
waiting for work. Commit `5f924e7` wakes that worker immediately. A writer with
a full queue still drains its work. We alternated the fix and its parent in
four fresh runs each, using Rust CPU through velocity. The seven replays of
each scene matched the first control in every TIFF sample and mask. There was
other work on these machines during the test.

| Scene | Before s | After s | Idle runs before | Idle runs after | Before ms | After ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tule Pond · Mac | 4.06 | 3.88 | 1 | 1 | 503.70 | 1.04 |
| Palos Verdes · DNN25 | 23.03 | 22.42 | 4 | 4 | 483.70 | 0.29 |
| NISAR · canis | 8.57 | 8.16 | 4 | 4 | 489.31 | 0.07 |

Seconds are medians of the workflow timers. The Mac used the Sarlet driver, and
the Linux trials include Dolphin process startup. Idle counts show how many of
four runs called shutdown with no unfinished work. Milliseconds are the median
time spent in those calls **only in runs where they occurred**. Queued writes
can still take longer. See [individual
runs](dolphin-core-data/worker-close.csv) and [per-worker
times](dolphin-core-data/worker-waits.csv).

## How many threads help after the bursts finish?

We ran two stages on six logical CPUs in one process. The first merges a fixed
prefix of real interferograms. The second reads each merged image and writes
the Gaussian correlation. We varied the number of workers processing
independent images and the size of the shared Rust pool. All configurations use
cached phase tiles and ZSTD level 1. These replays exclude phase linking, other
stitched rasters and unwrapping.

| Input | Pairs | Workers | Rayon | Merge s | Correlation s | Wall s | CPU s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sydney | 12 | 3 | 2 | 3.510 | 3.484 | 6.791 | 17.741 | 1.632 |
| Sydney | 12 | 3 | 6 | 3.528 | 2.987 | 6.514 | 19.514 | 1.639 |
| Sydney | 12 | 6 | 2 | 2.233 | 3.041 | 5.274 | 20.423 | 1.980 |
| Sydney | 12 | 6 | 6 | 2.341 | 2.345 | 4.687 | 21.584 | 1.983 |
| T077 | 24 | 3 | 2 | 0.463 | 0.226 | 0.688 | 1.713 | 0.422 |
| T077 | 24 | 3 | 6 | 0.446 | 0.167 | 0.618 | 1.618 | 0.425 |
| T077 | 24 | 6 | 2 | 0.328 | 0.216 | 0.537 | 1.979 | 0.455 |
| T077 | 24 | 6 | 6 | 0.323 | 0.178 | 0.510 | 1.927 | 0.457 |

On Sydney, using six workers and six Rayon threads changed elapsed time by
-31.0% and CPU time by +21.7% compared with three workers and two Rayon
threads. On T077, using six workers and six Rayon threads changed elapsed time
by -26.0% and CPU time by +12.5% compared with three workers and two Rayon
threads.

The columns are separate medians of four runs in balanced order, each in a new
process after warming the files with two pairs. After timing we hashed every
decoded sample, mask, grid, nodata value and filename. The digests matched for
all 16 runs within each input. See the [individual
timings](dolphin-core-data/stitch-budget.csv).

## Output size

| CubeCL | LZW (MB) | ZSTD level 1 (MB) | Change |
| --- | ---: | ---: | ---: |
| Sydney crops | 766.4 | 599.5 | -21.8% |
| T077 full | 505.5 | 403.0 | -20.3% |
| Sydney full | 10,419.6 | 8,296.8 | -20.4% |

These are sums of file sizes for output TIFFs. Hard links are counted once. See
the [per-family sizes](dolphin-core-data/size.csv). The option changes
compression for phase products and stitched pairs. Check downstream support for
ZSTD.

## Correlation in isolation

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

## Removing duplicate reads around Whirlwind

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

## Sharing the observed SLCs across simulations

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

We then compared these cached runs with the timed wheels at `b589e66`. Across
13 checks, 52,955 TIFFs and 1,652,857,920 decoded samples matched exactly.
These short studies cover the isolated and regular Python environments,
including the Sarlet replay on the Mac.

The single-member reference also exposed an order-of-operations issue in the
original simulator. Computing several draws together could choose a different
matrix multiplication kernel. The current version multiplies one member at a
time within each batch. On each host all 7,695,840 complex samples matched the
snapshot's single-member control bit for bit. This check varied batch position
and size, shared and independent noise, amplitude mode and spatial weights
across six shapes spanning 3 to 434 dates. The 434-date workflow already
assigns one member per simulation job.

We tested the disconnected L2 fix at `ef96a30`. Its phase, L1 and velocity code
is unchanged from the timed wheels at `b589e66`. The new wheels reproduced all
52,955 TIFFs and 1,652,857,920 samples in 13 cached trials. Another 6 ordinary
L1 reruns reproduced 2,247 TIFFs and 101,990,400 samples on the Linux systems.
See [decoded comparisons](dolphin-core-data/lossless.csv).

We reran both the standard and isolated study launchers with the `812d7c9`
wheels. Default convergence settings matched the earlier `30d7b38` workflow in
all 1,641,381,120 decoded samples across 12 completed comparisons (47,948
TIFFs). The [strict results](dolphin-core-data/lossless.csv) identify the
replays with the prefix `fast-`.

The CPU layout at `c29a407` preserved all decoded samples and masks in the
cached study replays. The 13 runs checked 52,955 TIFFs and 1,652,857,920
samples, including both native CPU and GPU configurations and the Mac JAX
control where available.

### Study replays after each change

We repeated the small uncertainty studies in the ordinary environment and in an
environment without JAX or Numba. Each entry counts exact comparisons within
the same backend against previously verified outputs. See the [comparison
records](dolphin-core-data/lossless.csv) for the case prefixes.

| Change | Prefix | Hosts | Runs | TIFFs | Samples |
| --- | --- | --- | ---: | ---: | ---: |
| Host loops and prefetch | slices | DNN25, Mac, canis | 12 | 47,948 | 1,641,381,120 |
| Metal covariance and PS | circles | DNN25, Mac, canis | 12 | 47,948 | 1,641,381,120 |
| Stored checksums | proof | DNN25, Mac, canis | 12 | 47,948 | 1,641,381,120 |
| TIFF tile rows | packed | DNN25, Mac, canis | 12 | 47,948 | 1,641,381,120 |
| Shared HDF5 column | column | DNN25, Mac, canis | 12 | 47,948 | 1,641,381,120 |
| Projection phase recheck | rescue | DNN25, Mac, canis | 12 | 47,948 | 1,641,381,120 |
| Grouped sampling factors | cluster | DNN25, Mac, canis | 12 | 47,948 | 1,641,381,120 |

With the packaged build at `45f2aeb`, we also reran the 25-date Sarlet workflow
on Rust and Metal, once with each Python environment. Each output matched the
corresponding earlier run on all 562 TIFFs. This comparison covers 1,221,120
samples per run, including the sampling factors, unwrapped interferograms and
velocity.

## Write the linked phases once

The previous writer placed small windows in each TIFF and reopened the files
for a separate packing pass. We compared that approach with retaining the GDAL
creation handles, completing whole tile rows in memory, and doing both. The
same creation options did not give the same compressed size when the files were
reopened for updates. Keeping the original handles and finishing a tile row at
a time reproduced the old packed size with both codecs.

| Host | Codec | Write pattern and handle | Runs | Median s | Gain | MB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| DNN25 | ZSTD | Second pass | 3 | 24.98 | 1.00× | 267.9 |
| DNN25 | ZSTD | Rows, reopened | 3 | 18.39 | 1.36× | 209.3 |
| DNN25 | ZSTD | Partial, original | 3 | 3.61 | 6.92× | 289.6 |
| DNN25 | ZSTD | Rows, original | 3 | 4.83 | 5.17× | 267.9 |
| DNN25 | LZW | Second pass | 2 | 37.18 | 1.00× | 290.9 |
| DNN25 | LZW | Rows, original | 2 | 12.88 | 2.89× | 290.9 |
| canis | ZSTD | Second pass | 3 | 16.11 | 1.00× | 264.5 |
| canis | ZSTD | Rows, reopened | 3 | 11.01 | 1.46× | 205.8 |
| canis | ZSTD | Partial, original | 3 | 2.37 | 6.79× | 286.1 |
| canis | ZSTD | Rows, original | 3 | 2.29 | 7.04× | 264.5 |
| canis | LZW | Second pass | 2 | 24.77 | 1.00× | 287.2 |
| canis | LZW | Rows, original | 2 | 7.15 | 3.46× | 287.2 |

Each [replay](dolphin-core-data/phase-stripes.csv) used 25 linked phases of
size 1,787 × 3,442 from Sydney burst 314880 IW2. We drew ten low mantissa bits
for each nonzero component with NumPy seed 71. This mimics extra precision
while requiring rounding to recover the original. We replayed 308 nonempty
windows of up to 128 × 64 inside a two-pixel border. Every decoded SHA-256 and
nodata mask matched the starting raster on its own host. We used CubeCL outputs
on DNN25 and Rust CPU on canis.

Timings include creation, rounding, the writer closing and any repack. Input
preparation and verification run separately. Each process had one logical CPU,
a 192 MiB GDAL cache and memory-backed storage. The ZSTD runs requested level
1. A lower time for the partial writes on DNN25 came with a larger file. The
implementation at `16d5a8c` stages whole rows of 256-pixel tiles, keeps at most
eight images queued and skips the second pass. It falls back to the earlier
approach above 48 real dates or a 384 MiB row assembly budget per worker. That
limit excludes the writer queue, GDAL cache, compressed SLC and other arrays.

### One full burst on canis

We then ran Rust CPU with two threads from the original 25 source files through
the phase and PS products. Wall time went from 172.7 to 124.8 s, sampled CPU
from 234.2 to 198.2 CPU-s and peak summed RSS from 2.18 to 1.34 GiB. All
977,985,786 decoded samples in 39 TIFFs matched, and both compressed SLCs
passed the stored checksums. This [single
trial](dolphin-core-data/one-burst-io.csv) ran on a shared host, with
compilation during part of the older run. Use the repeated four-burst timings
to judge the total gain.

## Reuse one HDF5 chunk column

The Sydney phase windows advance by 384 input pixels. With the neighborhood on
both sides, adjacent windows need part of the same 128-pixel chunk column. The
reader can keep the full last column during decompression and use it as the
next prefix for the same dates and row range. It limits each column to 24 MiB.
Unaligned requests, wide windows and single-column reads use the regular chunk
decoder.

| Host | Threads | Direct s | Reuse s | Direct CPU-s | Reuse CPU-s | CPU saved | Column MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN25 | 1 | 6.67 | 5.50 | 6.67 | 5.50 | 17.6% | 9.7 |
| DNN25 | 2 | 4.25 | 3.61 | 7.13 | 5.90 | 17.3% | 9.7 |
| canis | 1 | 5.57 | 4.64 | 5.57 | 4.64 | 16.7% | 9.7 |
| canis | 2 | 3.46 | 2.93 | 6.02 | 4.97 | 17.3% | 9.7 |

We replayed the middle 80 windows of the same Sydney burst four times in
balanced order after warmup. Both decoders produced the same byte sequence.
Reuse avoided 7,800 of 31,900 chunk reads and inflations. These [reader
timings](dolphin-core-data/shared-chunks.csv) cover compressed reads,
decompression, unshuffling and cropping. The shared rows use the same Rust
routine for both paths. The prototype rows measured an earlier separate
decoder.

The [complete grid](dolphin-core-data/shared-grid.csv) checks used the workflow
reader and alternated which implementation ran first on each of 756 windows.
Each host compared 3,023,867,700 complex samples bit for bit, including overlap
and the partially padded edges.

| Host | Chunks | Reused | MB saved | Direct s | Reuse s | Direct CPU-s | Reuse CPU-s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| canis | 295,625 | 72,875 | 1,701.5 | 31.6 | 25.5 | 29.0 | 24.5 |
| DNN25 | 295,625 | 72,875 | 1,701.5 | 33.8 | 30.1 | 32.4 | 28.5 |

### One burst through PS and phase output

The integration test used the same 25 dates of Sydney burst 314880 IW2 with
Rust CPU, two threads, direct HDF5 reads, ZSTD and the new TIFF writer. Column
reuse measures adding the shared HDF5 boundary. The blank check avoids the
amplitude pass for windows that consist entirely of zeros or entirely of
missing data, with column reuse active on both sides. The two hosts ran
opposite orders. Timing excludes read-back, stitching and later stages.

| Host | Change | Runs each | Before s | After s | Gain | Before CPU-s | After CPU-s | CPU saved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN25 | Column reuse | 2 | 187.1 | 193.4 | 0.97× | 284.6 | 291.0 | -2.3% |
| DNN25 | Blank check | 2 | 200.0 | 191.5 | 1.04× | 298.9 | 287.3 | 3.9% |
| canis | Column reuse | 2 | 116.1 | 125.4 | 0.93× | 188.2 | 199.0 | -5.7% |
| canis | Blank check | 2 | 119.0 | 133.1 | 0.89× | 190.7 | 212.4 | -11.4% |

These are medians on shared machines. Competing work can obscure a small reader
gain. The [individual runs](dolphin-core-data/one-burst-replays.csv) also
record CPU time, memory and compressed size. Each comparison passed the PS and
compressed SLC checks and matched 977,985,786 samples and their masks across 39
TIFFs.

### Separate the two changes on four cores

We replayed the same full burst on four cores at once. Each process handled all
25 dates on one logical CPU. We rotated direct reads, column reuse, the early
blank check and both changes so each variant ran on every core once. This
[rotation](dolphin-core-data/four-readers.csv) measures CPU work under
concurrent load on one set of inputs. The four spatial bursts in the [parallel
benchmark](dolphin-core-bursts.md) use different data.

| Host | Change | Median s | Median CPU-s | Peak RSS GiB | TIFF MB |
| --- | --- | ---: | ---: | ---: | ---: |
| DNN25 | Direct | 380.0 | 296.5 | 1.30 | 842.3 |
| DNN25 | Column | 371.7 | 290.0 | 1.34 | 842.3 |
| DNN25 | Blank | 363.9 | 284.5 | 1.28 | 842.2 |
| DNN25 | Both | 365.2 | 284.1 | 1.29 | 842.2 |
| canis | Direct | 256.1 | 219.8 | 1.34 | 842.3 |
| canis | Column | 250.7 | 214.5 | 1.39 | 842.3 |
| canis | Blank | 248.0 | 212.7 | 1.37 | 842.2 |
| canis | Both | 245.0 | 210.0 | 1.37 | 842.2 |

For each change we took the geometric mean of the four ratios within rounds. A
positive percentage means less process-tree CPU time. The final column counts
rounds with lower CPU time. Every trial passed the PS and compressed SLC
checks. Each of the three alternatives matched all 39 files of the concurrent
direct run at the decoded sample and mask level.

| Host | Change | Wall gain | CPU saved | CPU wins |
| --- | --- | ---: | ---: | ---: |
| DNN25 | Column alone | 1.018× | 1.88% | 4/4 |
| DNN25 | Blank alone | 1.036× | 3.42% | 4/4 |
| DNN25 | Blank after reuse | 1.023× | 2.36% | 3/4 |
| DNN25 | Reuse after blank | 1.005× | 0.79% | 2/4 |
| DNN25 | Both | 1.041× | 4.19% | 4/4 |
| canis | Column alone | 1.020× | 2.06% | 4/4 |
| canis | Blank alone | 1.034× | 3.32% | 4/4 |
| canis | Blank after reuse | 1.025× | 2.42% | 4/4 |
| canis | Reuse after blank | 1.011× | 1.16% | 4/4 |
| canis | Both | 1.045× | 4.44% | 4/4 |

## CPU work between reading and writing

GLRT neighbor selection and compressed SLC projection run on the CPU even when
phase linking uses CubeCL. We vectorized independent neighboring pixels across
rows. This comparison isolates the host kernels on the Mac. It reports median
milliseconds for 15 calls. The [measurements](dolphin-core-data/host-loops.csv)
also include runs with a separate reference phase and missing samples. The
input and output hashes make it possible to check the pairs.

| Stack | Rayon | GLRT old | GLRT new | Gain | Projection old | Projection new | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NISAR 22 | 1 | 2.532 | 1.169 | 2.17× | 18.703 | 10.915 | 1.71× |
| NISAR 22 | 4 | 0.916 | 0.541 | 1.69× | 5.130 | 3.127 | 1.64× |
| NISAR 22 | 8 | 0.799 | 0.571 | 1.40× | 3.814 | 2.508 | 1.52× |
| S1 36 | 1 | 3.959 | 1.758 | 2.25× | 33.464 | 18.783 | 1.78× |
| S1 36 | 4 | 1.422 | 0.825 | 1.72× | 9.058 | 5.394 | 1.68× |
| S1 36 | 8 | 1.146 | 0.735 | 1.56× | 6.919 | 4.421 | 1.57× |
| S1 78 | 1 | 0.904 | 0.368 | 2.46× | 18.443 | 10.822 | 1.70× |
| S1 78 | 4 | 0.338 | 0.183 | 1.85× | 6.442 | 3.751 | 1.72× |
| S1 78 | 8 | 0.336 | 0.239 | 1.41× | 4.372 | 3.141 | 1.39× |
| Tule 25 | 1 | 0.327 | 0.135 | 2.43× | 2.290 | 1.319 | 1.74× |
| Tule 25 | 4 | 0.206 | 0.115 | 1.79× | 0.654 | 0.402 | 1.63× |
| Tule 25 | 8 | 0.309 | 0.176 | 1.76× | 0.875 | 0.691 | 1.27× |
