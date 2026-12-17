# TIFF read-back checks

[Benchmark summary](dolphin-core-benchmarks.md) · [Backend guide](dolphin-core.md)

See [the delayed check](#what-the-delayed-read-caught) for the reason the new writer keeps strip checksums inside each compressed SLC. See [how to verify a run](dolphin-core.md#verify-an-installation).

After timing, `benchmarks/verify_products.py` reads every TIFF band and mask
one storage block at a time. Across 144 successful runs it decoded
158,223,545,208 samples from 931,585 files. A successful decode alone does not
establish numerical agreement. See the [read
checks](dolphin-core-data/readback.csv).

The additional full Sydney Rust CPU run at `ef96a30` took 2,007.46 s through
velocity. The [read-back](dolphin-core-data/sydney-legacy-rust.csv) decoded all
10,001,562,885 samples in 488 files. The strict verifier reported four missing
compressed-SLC checksums. This writer predates the checksums. No other checks
failed. We kept this run separate from the successful verification counts and
did not complete a paired full JAX CPU timing through velocity. The full GPU
comparison and the CPU comparison through stitching are available.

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

Later we reread the excluded LZW output in place, without rewriting it. Its
tile matched the control's compressed bytes and the full set of 6,521,587,005
samples matched the four-CPU run. The failed read remains in the record.

## A decodable tile with changed values

We also excluded the initial JAX CUDA `kitZstdFull` timing for Sydney. On a
direct HDF5 read with ZSTD output, all 300 TIFFs decoded. A comparison with the
GDAL and LZW run found 230 different complex samples in one tile of a
compressed SLC. The largest change was 2.91 × 10³⁸. On the first read two
unmasked samples had a single NaN component. A later read found three. The
eight affected bytes had changed while the file size and recorded modification
time stayed the same. The control hash stayed constant. Rasterio and a separate
imagecodecs decode agreed on each read. `verify_products.py --check-compressed`
flags unmasked infinities and single-component NaNs in the SLC. It accepts
paired NaNs because Dolphin uses them for missing complex samples.

This time the changed tile was at block row 10, column 27. The compressed
payload differed from two controls in eight consecutive bytes. The first
changed byte of each incident was at position 55,896 within a 128 KiB
filesystem record, at different absolute positions in the two files. The trials
used different solvers and codecs. These observations do not establish the
cause. See the [payload checks](dolphin-core-data/sydney-records.csv) and [band
audit](dolphin-core-data/strict-audits.csv).

The ZSTD tile also matched its control on a later read without a rewrite. A
further read of every TIFF matched all 6,521,587,005 samples and masks. The
original failed trial remains excluded.

We ran the optional [nonfinite
check](dolphin-core-data/compressed-readback.csv) on full outputs from both
readers after timing.

## A missing half-tile in the PS output

A fresh eight-CPU JAX CUDA run with direct reads and ZSTD reproduced the linked
phases and interferograms. The only difference across 300 TIFFs was in
`amp_mean.tif` for `t147_314879_iw1`. The top 128 rows of a single 256 × 256
tile were nodata, starting at row 2,560 and column 16,384. The 32,768 affected
mean amplitudes had positive dispersions. The standalone `--check-ps` test
found exactly those pixels. We excluded this timing as well. This failure has a
different signature from the eight changed bytes in the compressed SLCs. See
the [paired checks](dolphin-core-data/control-inputs.csv) and [post-run PS
checks](dolphin-core-data/ps-readback.csv).

The missing half ended at row 2,688, a boundary between 384-row processing
blocks. A synthetic write test used three rasters of 1,536 × 6,144 pixels, ten
repetitions per configuration and the same 384-pixel step. It varied GDAL cache
size, tile size, compression and simultaneous reads in the same process. Both
hosts reproduced the input bytes for every block. This test did not establish
the cause of the missing amplitudes.

Elapsed seconds for ten writes and checks of the three rasters using ZSTD, 8
MiB of cache and concurrent reads. Each configuration ran once. See [the full
test matrix](dolphin-core-data/ps-writes.csv).

| Host | 256-pixel tiles | 128-pixel tiles | 384-pixel tiles |
| --- | ---: | ---: | ---: |
| canis | 6.66 | 2.94 | 1.98 |
| DNN25 | 24.47 | 17.63 | 21.86 |

With `45d0516`, the inline PS path uses full tiles when possible and verifies
all written windows before publishing any of the three products. This replaces
a separate repacking pass. A regression test zeros half a tile after the writer
closes it. The new code fails before publication. Earlier case studies used the
prior writer.

The standalone PS check found a second occurrence with the older writer. The
eight-CPU CubeCL run using adjacent-chunk reuse was missing 32,768 mean
amplitudes at each of two tiles on T147-314880-IW1, block row 7 and columns 34
and 40. These accounted for every discrepancy in the 300-file comparison. We
excluded this timing as well. The [per-burst
readback](dolphin-core-data/ps-readback.csv) records the number of affected
blocks and samples.

The new writer reproduced all decoded samples and masks across 47,948 TIFFs in
12 separate short study replays with native CPU and GPU backends.

## Six rows lost in the dispersion band

A four-CPU JAX CUDA run with direct input and ZSTD lost the first six rows of
one 256 by 256 tile in band two of a compressed SLC. We excluded the timing.
Band one and the other 299 TIFFs matched. The 1,536 affected samples occupy
zero-based rows 1,536 through 1,541 and columns 7,680 through 7,935. All were
zero, with changed nodata masks. Buffered and direct reads agreed on the
encoded bytes. An independent decoder agreed with Rasterio. Three control runs
retained the original values. See [tile
hashes](dolphin-core-data/compressed-seam.csv).

The next write started at row 1,542 because the half-window adds a six-row
margin. The former writer modified that tile twice. The boundary is a clue and
does not establish which operation lost the rows. Starting at `30d7b38`, the
writer combines blocks into complete rows of TIFF tiles, writes each band once
per tile and checks decoded values against CRC32 computed in memory. Tests that
remove these six rows from either band now fail the run before publication.

The short studies compared with their earlier runs matched in all 47,948 TIFF
files across 12 pairs. This includes both the values and masks.

## Independent HDF5 input reads

One eight-CPU Sydney run stopped on a zlib decompression error before
completing the last burst. We excluded the partial run and checked all 100
`/data/VV` datasets in separate passes. Python zlib and the Rust decoder each
accepted all 675,600 chunks and the expected decoded lengths, including edge
padding. SHA-256 digests of the 14,900,906,716 compressed bytes agreed per file
across the two reads. These checks do not recover the original failing bytes.
The cause remains unknown. See the [input
hashes](dolphin-core-data/input-chunks.csv).

As of `b787fdd` the HDF5 reader isolates a bad payload in memory after a decode
error, without reading the file again. It reports the file, dataset, chunk
origin, compressed length and SHA-256, then raises the error. A regression test
injects one truncated chunk into a three-date batch and checks the precise
location and hash.

A second attempt stopped on the 22 October 2024 image of T147-314879-IW2 at row
2,560, column 10,368. The failing 65,832-byte payload had SHA-256 starting
`1e58d6990fe5`. Two Linux `O_DIRECT` reads of the same byte range agreed and
passed Python zlib. Two ordinary file reads and one HDF5 read agreed with one
another and failed zlib. Those buffered reads differed from the direct reads at
**eight consecutive bytes** starting at file offset 79,558,232. Both digests
also differed from the failed workflow's original digest. See the [individual
reads](dolphin-core-data/input-readback.csv).

Discarding just the corresponding 4 KiB page from the file cache using a
read-only descriptor restored agreement on five more reads. Both paths then
reproduced the original digest of all 6,804 compressed VV chunks in this file.
The file size and modification time were unchanged. We never wrote the source
file. Both stopped trials are excluded. The evidence establishes inconsistent
reads on this host, including outside Dolphin. It cannot distinguish a hardware
issue from a software fault or establish that the TIFF anomalies had the same
cause. We recommend verifying important results on an independent system.

Another stopped trial, this time on CubeCL with four CPUs, identified the 4
September 2024 image of T147-314880-IW1. At row 2,560 and column 7,808 the same
check found eight different bytes starting at file offset 72,095,320. Both
cases involved locations 1,624 through 1,631 within a 4 KiB page. The direct
reads passed zlib and the buffered reads failed. All five subsequent reads
agreed after discarding this one cached page. This trial is also excluded.

The regular GDAL trial encountered a netCDF read error at the same chunk
coordinates, X 61 and Y 20. That error stopped the background reader and the
burst waited indefinitely for a result. We terminated the affected worker and
excluded this partial trial. The new reader at `e59b9cf` delivers errors to the
caller in block order and releases the datasets held by the traceback. Both PS
selection methods finish queued writes and publish the mask last. In tests we
damaged one compressed chunk in a temporary three-date stack, checked that the
failed pass published no files, restored the source and reran the PS step in
the same Python process. These tests passed on all three hosts with both
transient and persistent handles.

We also bypassed the page cache for the compressed data in all 100 files using
`O_DIRECT` on Linux, retaining HDF5 only for the chunk index. All 675,600
chunks together reproduced the earlier per-file hashes. A subsequent buffered
HDF5 pass also reproduced every hash and decoded length.

For an independent check on canis we transferred the 100 source files (27.16
GB) using direct reads on DNN25. We verified each whole file against its
transfer digest and then decoded every VV chunk on canis. All per-file VV
digests matched both DNN25 reference passes.

In the 6 July 2024 image of T147-314879-IW2, the CubeCL workflow stopped at row
640, column 2,048. We excluded the trial. All four ordinary HDF5 rereads failed
zlib and returned a different hash from the original failed decode. The direct
read matched all four canis reads. Comparing the buffered reread with that
control located exactly eight changed bytes at file offset 1,164,888, again
positions 1,624 through 1,631 in a page. Direct reads of the entire
282,660,029-byte file matched the earlier copy verified on canis. See the [July
digests](dolphin-core-data/input-july.csv).

On a later [scan](dolphin-core-data/sydney-buffered.csv) all 100 source files
again agreed with canis on ordinary reads. The disagreement was intermittent.

For the remaining DNN25 Sydney replays, we staged a private copy of all 100
files on the same filesystem using direct reads. We checked both buffered and
direct whole-file SHA-256 hashes against canis before starting. The [staging
records](dolphin-core-data/sydney-staged.csv) cover 27.16 GB. These copies
reduce exposure to a previously damaged page. They cannot prevent a later read
error.

The completed eight-CPU JAX CUDA run with the added chunk diagnostics matched
its GDAL control across all 300 TIFFs and 6,521,587,005 samples. We excluded
the earlier CubeCL trial with the two missing half-tiles. See the [pair
inventory](dolphin-core-data/control-inputs.csv).

## A strict mismatch on JAX CUDA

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

## What the delayed read caught

One direct HDF5 and ZSTD CubeCL run on DNN25 passed immediate read-back and
then failed the independent comparison. It wrote to a private RAM-backed
directory. The first mismatch in the first band of the compressed SLC was at
row 2,476 and column 6,100. We counted 812 different samples and zero mask
changes. The stored ZSTD tile had the same length as its counterpart in the
control. Eight bytes differed starting at file offset 165,652,056, or 1,624
bytes into a 4 KiB page. On a later read those bytes had changed again. The
file modification time had stayed the same.

We saved the differing payloads and excluded that timing. For a retrospective
check, we calculated CRC32 independently on the decoded complex samples of
three control files. All 21 strips of both bands matched across the three
files. We placed those checksums on private copies containing each observed
payload. The ordinary decoder accepted both versions. A nonfinite test alone
missed one. The CRC32 comparison detected both at the same strip.

| Read | Band | Strip starts at row | Unexpected nonfinite | Expected CRC32 | Actual CRC32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 1 | 2304 | 12 | `57f6ff5b` | `608a6169` |
| second | 1 | 2304 | 0 | `57f6ff5b` | `091ff0e3` |

Starting at `953d82a`, the writer persists the input checksums before immediate
read-back. Run `benchmarks/verify_products.py` with `--require-checksums` to
repeat the check later. See [the archived
observations](dolphin-core-data/delayed-verification.csv). The repeated
location in a page also occurred in independent HDF5 input reads, but we have
no diagnosis for the host. Recheck important DNN25 results on a separate
machine before using them for science.

## Additional DNN25 exclusions

The checksum inventory covered 507 archived files (52.84 GB). A later read
differed from the stored SHA-256 for one earlier CubeCL compressed SLC. Both
buffered and direct reads showed the same damage in band two. Eight changed
bytes in one ZSTD tile produced three different finite samples. The largest
absolute change was 0.5755. We saved the affected file and reconstructed a
separate copy from the common payload in 5 controls. Its full hash matched the
original. The recovered copy is in the archive, and this trial is excluded from
the speed results. See [the archive
check](dolphin-core-data/archived-compressed.csv).

An independent JAX CUDA repeat in RAM differed from its control in one
amplitude tile. The 8 changed bytes began 1,624 bytes into a page. They changed
57,217 samples with no mask changes. All 5 control paths agreed on the samples.
Replacing just the differing bytes on a copy recovered the file hash of two
same-layout controls. We kept the damaged payload and excluded the run. The
`--check-ps` test caught 6,183 invalid means with positive dispersion in the
damaged tile and none after reconstruction. A passing PS check alone cannot
rule out changes between two plausible values. See [the amplitude
check](dolphin-core-data/amplitude-integrity.csv).

A separate CubeCL worker-count trial failed its full comparison in the March 20
linked phase of burst 314879 IW1. Eight consecutive encoded bytes differed
starting at offset 2,648 within a 4 KiB page. Replacing that tile on a copy
yielded the same file SHA-256 as five controls. The original comparison flagged
2,476 samples. Subsequent reads of the damaged payload differed at 2,470,
including 139 nonfinite values. We excluded that timing. See the [linked phase
incident](dolphin-core-data/linked-integrity.csv).

The optional `--check-linked` test detects invalid packed linked phases even
when GDAL can decode the file. It caught 2,418 invalid values in the damaged
tile, accepted the reconstructed copy, and found no failures in 900 [full-burst
controls](dolphin-core-data/linked-inspection.csv) on both hosts. It cannot
detect changes that preserve plausible phase magnitudes. Run a full sample
comparison when a control is available.

## A decoded interferogram that failed the comparison

The excluded four-worker JAX CPU trial in RAM matched its control except in the
April 1 to April 25, 2024 interferogram. One tile differed at 1,790 samples,
including 4 nonfinite values. The validity mask changed at 1,282 locations. All
TIFF bands had decoded without errors. This was a comparison of the same solver
against a saved run.

The earlier LZW control retained its recorded SHA-256. We re-encoded its
samples using the trial's ZSTD level and tile dimensions. Of the 300 tile
payloads, 299 matched exactly. Eight consecutive bytes differed in the
remaining tile, starting at offset 1,624 within a 4 KiB page. Replacing those
bytes in a separate diagnostic copy recovered every sample. This comparison
cannot establish when the payload changed. See the [incident
record](dolphin-core-data/interferogram-integrity.csv).

The optional `--check-interferograms` test identified the affected tile and
caught 1,493 of the 1,790 changed samples. The other 297 still had plausible
magnitudes. The reconstructed copy passed, as did all 611 [control
interferograms](dolphin-core-data/interferogram-inspection.csv) on the three
hosts. Use this test only for normalized products with a known magnitude bound.
Two rounded unit phasors can yield a product slightly above one. The check
allows 1.001 and accepts smaller values after interpolation.

We also compared this 256 by 256 tile with an independent JAX CPU run on canis.
After reconstruction, all 65,536 mask values matched. The largest absolute
complex difference on 49,676 common valid pixels was 0.000175. The two hosts
had 1,703 distinct sample bit patterns at corresponding locations. This
[independent comparison](dolphin-core-data/interferogram-tile.csv) supports the
identification of a damaged tile without assuming that the CPU solvers are
bit-identical across machines.
