"""Estimate wrapped phase for one ministack of SLCs."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path
from threading import Lock
from typing import Optional

import numpy as np
from numpy.typing import DTypeLike
from tqdm.auto import tqdm

from dolphin import io, shp, similarity
from dolphin._decorators import atomic_output
from dolphin._native import dolphin_core
from dolphin._types import Filename, HalfWindow, PhaseLinkBackend, ShpBackend, Strides
from dolphin.io import BlockIndices, StridedBlockManager, VRTStack
from dolphin.io._core import FileInfo
from dolphin.io._h5_chunks import open_h5_windows
from dolphin.phase_link import PhaseLinkRuntimeError, compress, run_phase_linking
from dolphin.ps import calc_ps_block
from dolphin.stack import MiniStackInfo
from dolphin.utils import DummyProcessPoolExecutor, grow_nodata_region

from ._compressed import CompressedBlock, write_compressed_slc
from ._inline_ps import InlinePS
from ._phase_stripes import PhaseStripes, can_stream
from ._phase_uncertainty import PhaseUncertaintyFiles
from .config import ShpMethod

logger = logging.getLogger("dolphin")

__all__ = ["run_wrapped_phase_single"]


_Result = tuple[CompressedBlock, np.ndarray]
_Block = tuple[BlockIndices, BlockIndices, BlockIndices, BlockIndices, BlockIndices]


def _read_blocks(
    reader: VRTStack,
    blocks: list[_Block],
    block_shape: tuple[int, int],
    inline_ps: InlinePS | None = None,
    h5_read: Callable[[slice, slice], np.ndarray] | None = None,
) -> Iterator[tuple[_Block, np.ndarray]]:
    """Read at most one haloed block ahead on a single reader thread."""

    def read(block: _Block) -> np.ndarray:
        rows, cols = block[2]
        if inline_ps is not None:
            rows, cols = inline_ps.read_slices(rows, cols)
        return reader[..., rows, cols] if h5_read is None else h5_read(rows, cols)

    # Avoid an extra large allocation per burst for unusually deep stacks.
    size = reader.shape[0] * block_shape[0] * block_shape[1] * np.dtype("c8").itemsize
    if len(blocks) < 2 or size > 192 * 1024**2:
        for block in blocks:
            yield block, read(block)
        return
    with ThreadPoolExecutor(1, thread_name_prefix="slc-reader") as pool:
        pending = pool.submit(read, blocks[0])
        for block, following in pairwise(blocks):
            data = pending.result()
            pending = pool.submit(read, following)
            yield block, data
        yield blocks[-1], pending.result()


@dataclass
class OutputFile:
    filename: Path
    dtype: DTypeLike
    strides: Optional[dict[str, int]] = None
    nbands: int = 1
    nodata: float = 0


@atomic_output(output_arg="output_folder", is_dir=True)
def run_wrapped_phase_single(
    *,
    vrt_stack: VRTStack,
    ministack: MiniStackInfo,
    output_folder: Filename,
    half_window: dict,
    strides: Optional[dict] = None,
    beta: float = 0.00,
    zero_correlation_threshold: float = 0.0,
    use_evd: bool = False,
    mask_file: Optional[Filename] = None,
    ps_mask_file: Optional[Filename] = None,
    amp_mean_file: Optional[Filename] = None,
    amp_dispersion_file: Optional[Filename] = None,
    shp_method: ShpMethod = ShpMethod.NONE,
    shp_alpha: float = 0.05,
    shp_nslc: Optional[int] = None,
    similarity_nearest_n: int | None = None,
    write_closure_phase: bool = True,
    write_crlb: bool = True,
    crlb_num_looks: float | None = None,
    uncertainty_block_grid: tuple[int, int] | None = None,
    mask_input_ps: bool = False,
    nearest_n_coherence: int = 0,
    block_shape: tuple[int, int] = (512, 512),
    baseline_lag: Optional[int] = None,
    flatten: bool = True,
    max_workers: int = 1,
    backend: PhaseLinkBackend = "jax",
    cubecl_device: int = 0,
    shp_backend: ShpBackend | None = None,
    inline_ps: InlinePS | None = None,
    h5_chunk_reader: bool = False,
    zstd_level: int | None = None,
    evd_max_updates: int = 49,
    evd_tolerance: float = 1e-5,
    **tqdm_kwargs,
):
    """Estimate wrapped phase for one ministack.

    Output files will all be placed in the provided `output_folder`.
    """
    # Resolve the optional module before starting the background writer.
    core = dolphin_core() if backend != "jax" else None
    if strides is None:
        strides = {"x": 1, "y": 1}
    # TODO: extract common stuff between here and sequential
    strides_tup = Strides(y=strides["y"], x=strides["x"])
    half_window_tup = HalfWindow(y=half_window["y"], x=half_window["x"])
    output_folder = Path(output_folder)
    input_slc_files = ministack.file_list
    if len(input_slc_files) != vrt_stack.shape[0]:
        raise ValueError(f"{len(ministack.file_list) = }, but {vrt_stack.shape = }")

    # If we are using a different number of SLCs for the amplitude data,
    # we should note that for the SHP finding algorithms
    if shp_nslc is None:
        shp_nslc = len(input_slc_files)

    logger.info(f"{vrt_stack}: from {ministack.dates[0]} to {ministack.dates[-1]}")

    nrows, ncols = vrt_stack.shape[-2:]

    nodata_mask = _get_nodata_mask(mask_file, nrows, ncols)
    planned: dict[Path, FileInfo] = {}
    if inline_ps is None:
        ps_mask = _get_ps_mask(ps_mask_file, nrows, ncols)
        amp_mean, amp_variance = _get_amp_mean_variance(
            amp_mean_file, amp_dispersion_file
        )
    else:
        inline_ps.setup(output_folder, vrt_stack.outfile, create=planned)

    xhalf, yhalf = half_window["x"], half_window["y"]

    # If we were passed any compressed SLCs in `input_slc_files`,
    # then we want that index for when we create new compressed SLCs.
    # We skip the old compressed SLCs to create new ones
    first_real_slc_idx = ministack.first_real_slc_idx

    msg = (
        f"Processing {len(input_slc_files) - first_real_slc_idx} SLCs +"
        f" {first_real_slc_idx} compressed SLCs. "
    )
    logger.info(msg)

    logger.info(f"Total stack size (in pixels): {vrt_stack.shape}")
    # Set up the output folder with empty files to write into
    like_filename = vrt_stack.outfile
    out_shape = nrows // strides_tup.y, ncols // strides_tup.x
    linked_bytes = (
        len(input_slc_files) * out_shape[0] * out_shape[1] * np.dtype("c8").itemsize
    )
    # Retain creation handles to preserve the requested compression level.
    # Auxiliary bands still use the existing direct path on small jobs.
    stream = can_stream(
        len(input_slc_files) - first_real_slc_idx,
        out_shape,
        block_shape[0] // strides_tup.y,
    )
    pack_on_write = core is not None and linked_bytes <= 64 * 1024**2
    codec = "zstd" if zstd_level is not None else "lzw"
    repack = partial(io.repack_rasters, compression_type=codec, zlevel=zstd_level or 1)

    def tiff_options(
        half: bool = False, *, direct: bool = pack_on_write
    ) -> list[str] | None:
        if not direct:
            return io.zstd_options(zstd_level) if zstd_level else None
        opts = io.get_gtiff_options(
            use_16_bits=half, compression_type=codec, zlevel=zstd_level
        )
        return [f"{k.upper()}={v}" for k, v in opts.items()]

    phase_stripes: PhaseStripes | None = None
    if stream:
        phase_linked_slc_files = [
            output_folder / name for name in _name_slcs(ministack)
        ]
        phase_stripes = PhaseStripes(phase_linked_slc_files, out_shape)
        for path in phase_linked_slc_files:
            planned[path] = FileInfo.from_user_inputs(
                arr=None,
                output_name=path,
                like_filename=like_filename,
                nbands=1,
                options=tiff_options(direct=True),
                strides=strides,
                dtype=np.complex64,
                nodata=0,
            )
    else:
        phase_linked_slc_files = setup_output_folder(
            ministack=ministack,
            name_generator=_name_slcs,
            options=tiff_options(),
            strides=strides,
            output_folder=output_folder,
            like_filename=like_filename,
        )

    uncertainty_files = None
    if uncertainty_block_grid is not None:
        uncertainty_files = PhaseUncertaintyFiles.create(
            ministack,
            output_folder / "phase_uncertainty",
            like_filename,
            strides,
            uncertainty_block_grid,
        )

    crlb_output_folder = output_folder / "crlb"
    crlb_output_folder.mkdir(exist_ok=True)
    phase_linked_crlb_files: list[Path] = []
    closure_phase_files: list[Path] = []
    closure_phase_band_indices: list[int] = []
    if write_crlb:
        phase_linked_crlb_files = setup_output_folder(
            ministack=ministack,
            name_generator=_name_crlbs,
            options=tiff_options(half=True),
            strides=strides,
            dtype="float32",
            output_folder=crlb_output_folder,
            like_filename=like_filename,
        )

    if write_closure_phase:
        closure_phases_output_folder = output_folder / "closure_phases"
        closure_phases_output_folder.mkdir(exist_ok=True)
        (
            closure_phase_filenames,
            closure_phase_band_indices,
        ) = _get_closure_phase_output_info(ministack)
        closure_phase_files = setup_output_folder(
            ministack=ministack,
            name_generator=lambda _ms: closure_phase_filenames,
            options=tiff_options(),
            strides=strides,
            dtype="float32",
            output_folder=closure_phases_output_folder,
            like_filename=like_filename,
        )

    multilooked_coherence_files: list[Path] = []
    multilooked_coherence_band_indices: list[int] = []
    if nearest_n_coherence > 0:
        multilooked_coh_output_folder = output_folder / "multilooked_coherence"
        multilooked_coh_output_folder.mkdir(exist_ok=True)
        (
            multilooked_coherence_filenames,
            multilooked_coherence_band_indices,
        ) = _get_multilooked_coherence_output_info(ministack, nearest_n_coherence)
        multilooked_coherence_files = setup_output_folder(
            ministack=ministack,
            name_generator=lambda _ms: multilooked_coherence_filenames,
            options=tiff_options(half=True),
            strides=strides,
            dtype="float32",
            output_folder=multilooked_coh_output_folder,
            like_filename=like_filename,
        )

    comp_slc_info = ministack.get_compressed_slc_info()

    # Use the real-SLC date range for output file naming
    start_end = ministack.real_slc_date_range_str
    output_files: dict[str, OutputFile] = {
        # The compressed SLC does not used strides, but has extra band for dispersion
        "compressed_slc": OutputFile(
            output_folder / comp_slc_info.filename, np.complex64, nbands=2
        ),
        # but all the rest do:
        "temporal_coherence": OutputFile(
            output_folder / f"temporal_coherence_{start_end}.tif", np.float32, strides
        ),
        "closure_phase_coh": OutputFile(
            output_folder / f"closure_phase_coh_{start_end}.tif", np.float32, strides
        ),
        "shp_counts": OutputFile(
            output_folder / f"shp_counts_{start_end}.tif", np.uint16, strides
        ),
        "eigenvalues": OutputFile(
            output_folder / f"eigenvalues_{start_end}.tif", np.float32, strides
        ),
        "estimator": OutputFile(
            output_folder / f"estimator_{start_end}.tif",
            np.int8,
            strides,
            nodata=255,
        ),
    }

    for op in output_files.values():
        planned[op.filename] = FileInfo.from_user_inputs(
            arr=None,
            like_filename=like_filename,
            output_name=op.filename,
            dtype=op.dtype,
            strides=op.strides,
            nbands=op.nbands,
            nodata=op.nodata,
            options=io.zstd_options(zstd_level) if zstd_level else None,
        )

    compressed_path = output_files["compressed_slc"].filename
    compressed_info = planned.pop(compressed_path)
    # Iterate over the output grid
    block_manager = StridedBlockManager(
        arr_shape=(nrows, ncols),
        block_shape=block_shape,
        strides=strides_tup,
        half_window=half_window_tup,
    )
    blocks: list[_Block] = []
    for b in block_manager.iter_blocks():
        in_rows, in_cols = b[2]
        # nodata_mask is numpy convention: True for bad (masked).
        if inline_ps is not None:
            if inline_ps.can_skip(in_rows, in_cols):
                continue
        elif nodata_mask[in_rows, in_cols].all():
            continue
        blocks.append(b)
    write_lock = Lock()

    Executor = ThreadPoolExecutor if max_workers > 1 else DummyProcessPoolExecutor
    pbar = tqdm(total=len(blocks), **tqdm_kwargs)

    # The optional HDF5 reader shares PS work even with the JAX solver.
    reader_core = dolphin_core() if inline_ps is not None else core

    def is_blank(data: np.ndarray) -> bool:
        if reader_core is not None and data.dtype == np.complex64:
            return reader_core.is_blank(data)
        return bool(np.all(data == 0) or np.isnan(data).all())

    def _process_block(block: _Block, cur_data: np.ndarray) -> _Result | None:
        (
            (out_rows, out_cols),
            (out_trim_rows, out_trim_cols),
            (in_rows, in_cols),
            (in_no_pad_rows, in_no_pad_cols),
            (in_trim_rows, in_trim_cols),
        ) = block
        window = (in_rows, in_cols)
        # Untouched PS tiles already have the required nodata values. Check
        # the full read including any trailing partial stride needed by PS.
        if is_blank(cur_data):
            return None
        if inline_ps is not None:
            selected, mean, variance = inline_ps.process(
                cur_data, in_rows, in_cols, writer
            )
            if nodata_mask[window].all():
                return None
            # Drop the unlooked edge used only in the full-resolution PS files.
            if cur_data.shape[1:] != selected.shape:
                cur_data = cur_data[:, : selected.shape[0], : selected.shape[1]]
                if is_blank(cur_data):
                    return None

        cur_data = cur_data.astype(np.complex64, copy=False)

        # Only actually compute if we need this one
        amp_stack = np.abs(cur_data) if shp_method == "ks" else None

        if inline_ps is None:
            selected = ps_mask[window]
            mean = amp_mean[window] if amp_mean is not None else None
            variance = amp_variance[window] if amp_variance is not None else None

        # Compute the neighbor_arrays for this block
        neighbor_arrays = shp.estimate_neighbors(
            halfwin_rowcol=(yhalf, xhalf),
            alpha=shp_alpha,
            strides=Strides(y=strides_tup[0], x=strides_tup[1]),
            mean=mean,
            var=variance,
            nslc=shp_nslc,
            amp_stack=amp_stack,
            method=shp_method,
            backend=shp_backend or backend,
        )
        try:
            pl_output = run_phase_linking(
                cur_data,
                half_window=half_window_tup,
                strides=strides_tup,
                use_evd=use_evd,
                beta=beta,
                zero_correlation_threshold=zero_correlation_threshold,
                reference_idx=ministack.output_reference_idx,
                nodata_mask=nodata_mask[in_rows, in_cols],
                ps_mask=selected,
                neighbor_arrays=neighbor_arrays,
                baseline_lag=baseline_lag,
                avg_mag=mean,
                first_real_slc_idx=ministack.first_real_slc_idx,
                compute_crlb=write_crlb,
                crlb_num_looks=crlb_num_looks,
                uncertainty_block_grid=uncertainty_block_grid,
                mask_input_ps=mask_input_ps,
                nearest_n_coherence=nearest_n_coherence,
                backend=backend,
                cubecl_device=cubecl_device,
                flatten=flatten,
                evd_max_updates=evd_max_updates,
                evd_tolerance=evd_tolerance,
            )
        except PhaseLinkRuntimeError as e:
            # note: this is a warning instead of info, since it should
            # get caught at the "skip_empty" step
            msg = f"At block {in_rows.start}, {in_cols.start}: {e}"
            if "are all NaNs" in e.args[0]:
                # Some SLCs in the ministack are all NaNs
                # This happens from a shifting burst window near the edges,
                # and seems to cause no issues
                logger.debug(msg)
            else:
                logger.warning(msg)
            return None

        # Fill in the nan values with 0
        np.nan_to_num(pl_output.cpx_phase, copy=False)
        np.nan_to_num(pl_output.crlb_std_dev, copy=False)
        np.nan_to_num(pl_output.temp_coh, copy=False)
        np.nan_to_num(pl_output.closure_phase_coh, copy=False)

        # Compress the ministack using only the non-compressed SLCs
        inner = cur_data[:, in_trim_rows, in_trim_cols]
        phase = pl_output.cpx_phase[:, out_trim_rows, out_trim_cols]
        if core is None:
            cur_data_mean, cur_amp_dispersion, _ = calc_ps_block(
                np.abs(inner[first_real_slc_idx:])
            )
            cur_comp_slc = compress(
                inner,
                phase,
                first_real_slc_idx=first_real_slc_idx,
                slc_mean=cur_data_mean,
                reference_idx=ministack.compressed_reference_idx,
            )
        else:
            cur_comp_slc, cur_amp_dispersion = core.compress_block(
                inner, phase, first_real_slc_idx, ministack.compressed_reference_idx
            )

        # Link the whole stack, but store only the real (uncompressed) dates.
        linked = phase[first_real_slc_idx:]
        with write_lock:
            if phase_stripes is None:
                for img, f in zip(linked, phase_linked_slc_files, strict=True):
                    data = img.copy() if pack_on_write else img
                    if pack_on_write:
                        io.round_mantissa(data, keep_bits=12)
                    writer.queue_write(data, f, out_rows.start, out_cols.start)

            if uncertainty_files is not None:
                assert pl_output.uncertainty is not None
                uncertainty_files.queue(
                    writer,
                    pl_output.uncertainty,
                    (out_trim_rows, out_trim_cols),
                    (out_rows.start, out_cols.start),
                    first_real_slc_idx,
                )
            if write_crlb:
                for img, f in zip(
                    pl_output.crlb_std_dev[
                        first_real_slc_idx:, out_trim_rows, out_trim_cols
                    ],
                    phase_linked_crlb_files,
                    strict=True,
                ):
                    writer.queue_write(img, f, out_rows.start, out_cols.start)

            if write_closure_phase:
                # Save closure phases, skipping triplets that don't form a valid
                # closure triangle (e.g. duplicate base dates across compressed
                # SLCs collapsing two of the three positions to the same date).
                for closure_file, band_idx in zip(
                    closure_phase_files,
                    closure_phase_band_indices,
                    strict=True,
                ):
                    closure_img = pl_output.closure_phases[
                        out_trim_rows, out_trim_cols, band_idx
                    ]
                    if pack_on_write:
                        closure_img = closure_img.copy()
                        io.round_mantissa(closure_img, keep_bits=10)
                    writer.queue_write(
                        closure_img, closure_file, out_rows.start, out_cols.start
                    )

            if nearest_n_coherence > 0:
                # Save nearest coherence magnitudes, skipping bands whose date
                # pair has duplicate dates (from multiple compressed SLCs that
                # share a reference/base date).
                for coh_file, band_idx in zip(
                    multilooked_coherence_files,
                    multilooked_coherence_band_indices,
                    strict=True,
                ):
                    coh_img = pl_output.multilooked_coherence[
                        out_trim_rows, out_trim_cols, band_idx
                    ]
                    writer.queue_write(
                        coh_img, coh_file, out_rows.start, out_cols.start
                    )

            # All other outputs are strided (smaller in size)
            out_datas: dict[str, np.ndarray] = {
                "temporal_coherence": pl_output.temp_coh,
                "closure_phase_coh": pl_output.closure_phase_coh,
                "shp_counts": pl_output.shp_counts,
                "eigenvalues": pl_output.eigenvalues,
                "estimator": pl_output.estimator,
            }
            for key, data in out_datas.items():
                output_file = output_files[key]
                trimmed_data = data[out_trim_rows, out_trim_cols]

                writer.queue_write(
                    # Erode the edge pixels before writing:
                    grow_nodata_region(
                        trimmed_data, nodata=output_file.nodata, n_pixels=2, copy=True
                    ),
                    output_file.filename,
                    out_rows.start,
                    out_cols.start,
                )
            pbar.update()
        return (
            CompressedBlock(
                in_no_pad_rows.start,
                in_no_pad_cols.start,
                cur_comp_slc,
                cur_amp_dispersion,
            ),
            linked,
        )

    windows = open_h5_windows(vrt_stack) if h5_chunk_reader else nullcontext()

    def process_blocks() -> Iterator[_Result]:
        # Consume in submission order so completed tile rows can be released
        # even if phase workers finish in a different order.
        with windows as h5_read, Executor(max_workers) as exc:
            # Executor.map eagerly schedules the entire iterable on Python
            # <= 3.13. Limit the number of live SLC blocks to the worker count.
            active: deque[Future[_Result | None]] = deque()
            for block, data in _read_blocks(
                vrt_stack, blocks, block_shape, inline_ps, h5_read
            ):
                active.append(exc.submit(_process_block, block, data))
                if len(active) >= max_workers:
                    result = active.popleft().result()
                    if result is not None:
                        yield result
            for job in active:
                result = job.result()
                if result is not None:
                    yield result

    def compressed_blocks() -> Iterator[CompressedBlock]:
        for block, linked in process_blocks():
            if phase_stripes is not None:
                phase_stripes.add(
                    writer,
                    block.row // strides_tup.y,
                    block.col // strides_tup.x,
                    linked,
                )
            yield block
        if phase_stripes is not None:
            phase_stripes.finish(writer)

    # Each queued image can span the full width of a tile row. Limit the
    # queue to at most one stripe's worth of phase bands, even on short stacks.
    queue_limit = max(1, min(8, len(phase_linked_slc_files)))
    writer = io.BackgroundBlockWriter(
        max_open_files=64, max_queue=queue_limit, create=planned
    )
    try:
        write_compressed_slc(
            compressed_path,
            (nrows, ncols),
            compressed_blocks(),
            create=compressed_info,
        )
    finally:
        pbar.close()
        logger.info(f"Waiting to write {writer.num_queued} blocks of data.")
        writer.notify_finished()
    if inline_ps is not None:
        inline_ps.finish()
    logger.info(f"Finished ministack of size {vrt_stack.shape}.")

    if not pack_on_write and phase_stripes is None:
        logger.info("Repacking phase linking outputs for more compression")
        repack(phase_linked_slc_files, keep_bits=12)

    logger.info("Creating similarity raster on outputs")
    similarity.create_similarities(
        phase_linked_slc_files,
        output_file=output_folder / f"similarity_{start_end}.tif",
        num_threads=1,
        add_overviews=False,
        nearest_n=similarity_nearest_n,
        backend=backend,
        cubecl_device=cubecl_device,
        block_shape=block_shape,
    )

    if not pack_on_write and write_crlb:
        logger.info("Repacking CRLB files for more compression")
        # CRLB needs only low precision output
        repack(phase_linked_crlb_files, use_16_bits=True)
    if not pack_on_write and write_closure_phase:
        logger.info("Repacking closure phase files for more compression")
        repack(closure_phase_files, keep_bits=10)
    if not pack_on_write and nearest_n_coherence > 0:
        logger.info("Repacking nearest coherence files for more compression")
        # Coherence is ~100 possible values (0.00 to 1.00), so 16 bits is plenty
        repack(multilooked_coherence_files, use_16_bits=True)

    written_comp_slc = output_files["compressed_slc"]
    ccslc_info = ministack.get_compressed_slc_info()
    ccslc_info.write_metadata(output_file=written_comp_slc.filename)
    # TODO: Does it make sense to return anything from this?
    # or just allow user to search through the `output_folder` they provided?


class _MappedRaster:
    """Thin wrapper around RasterReader with optional post-processing on read.

    Delegates all GDAL reading and nodata detection to RasterReader (which uses
    rasterio.windows.Window.from_slices and handles open-ended slices correctly),
    then optionally fills nodata, casts, or inverts the result.
    """

    def __init__(
        self,
        filename: Filename,
        *,
        nodata_fill=None,
        out_dtype: Optional[np.dtype] = None,
        invert: bool = False,
    ):
        self._reader = io.RasterReader.from_file(filename)
        self.shape = self._reader.shape
        self._nodata_fill = nodata_fill
        self._out_dtype = out_dtype
        self._invert = invert

    def __getitem__(self, key):
        block = self._reader[key]
        # RasterReader returns np.ma.MaskedArray when nodata is set.
        if self._nodata_fill is not None and isinstance(block, np.ma.MaskedArray):
            block = block.filled(self._nodata_fill)
        if self._out_dtype is not None:
            block = block.astype(self._out_dtype)
        if self._invert:
            block = ~block
        return block


class _LazyAmpVariance:
    """Lazily computes amplitude variance from mean and dispersion files."""

    def __init__(self, amp_mean_file: Filename, amp_dispersion_file: Filename):
        self._mean = _MappedRaster(
            amp_mean_file, nodata_fill=np.nan, out_dtype=np.float32
        )
        self._disp = _MappedRaster(
            amp_dispersion_file, nodata_fill=np.nan, out_dtype=np.float32
        )
        self.shape = self._mean.shape

    def __getitem__(self, key):
        mean_block = self._mean[key]
        disp_block = self._disp[key]
        return (disp_block * mean_block) ** 2


def _get_nodata_mask(
    mask_file: Optional[Filename],
    nrows: int,
    ncols: int,
) -> _MappedRaster | np.ndarray:
    if mask_file is not None:
        # Return a lazy reader: loads blocks on demand and inverts
        # (mask file has 1=good, 0=bad; numpy convention is True=bad).
        return _MappedRaster(mask_file, nodata_fill=0, out_dtype=bool, invert=True)
    else:
        return np.zeros((nrows, ncols), dtype=bool)


def _get_ps_mask(
    ps_mask_file: Optional[Filename], nrows: int, ncols: int
) -> _MappedRaster | np.ndarray:
    if ps_mask_file is not None:
        return _MappedRaster(ps_mask_file, nodata_fill=0, out_dtype=bool)
    else:
        return np.zeros((nrows, ncols), dtype=bool)


def _get_amp_mean_variance(
    amp_mean_file: Optional[Filename],
    amp_dispersion_file: Optional[Filename],
) -> tuple[Optional[_MappedRaster], Optional[_LazyAmpVariance]]:
    if amp_mean_file is not None and amp_dispersion_file is not None:
        return (
            _MappedRaster(amp_mean_file, nodata_fill=np.nan, out_dtype=np.float32),
            _LazyAmpVariance(amp_mean_file, amp_dispersion_file),
        )
    return None, None


def _name_slcs(ministack: MiniStackInfo) -> list[str]:
    """Generate SLC filenames for the ministack."""
    start_idx = ministack.first_real_slc_idx
    date_strs = ministack.get_date_str_list()[start_idx:]
    return [f"{Path(d).stem}.slc.tif" for d in date_strs]


def _name_crlbs(ministack: MiniStackInfo) -> list[str]:
    """Generate CRLB filenames for the ministack."""
    start_idx = ministack.first_real_slc_idx
    date_strs = ministack.get_date_str_list()[start_idx:]
    return [f"crlb_{Path(d).stem}.tif" for d in date_strs]


def _get_closure_phase_output_info(
    ministack: MiniStackInfo,
) -> tuple[list[str], list[int]]:
    """Get filenames and band indices for the nearest-neighbor closure phases.

    The closure phase tensor is computed on sliding triplets ``(i, i+1, i+2)``
    for ``i`` in ``[0, N-3]`` and stored in the last axis of
    ``pl_output.closure_phases``. When a ministack contains multiple compressed
    SLCs that share the same base (reference) date, some triplets degenerate to
    only two distinct dates and stop forming a valid closure triangle, e.g.
    ``closure_phase_20200101_20200101_20200103.tif``. Those triplets are
    skipped here so the corresponding band is not written to disk. We also
    de-dupe by filename defensively in case two triplets ever project to the
    same label.

    Returns
    -------
    filenames : list[str]
        Output filenames for triplets with three distinct dates.
    band_indices : list[int]
        Indices into the last axis of ``pl_output.closure_phases`` matching
        each returned filename.

    """
    date_strs = ministack.get_date_str_list()
    # Get only the first date in case of compressed
    date_strs = [d.split("_")[0] for d in date_strs]
    num_triplets = len(date_strs) - 2
    filenames: list[str] = []
    band_indices: list[int] = []
    seen: set[str] = set()
    for i in range(num_triplets):
        d0, d1, d2 = date_strs[i], date_strs[i + 1], date_strs[i + 2]
        if d0 in (d1, d2) or d1 == d2:
            continue
        filename = f"closure_phase_{d0}_{d1}_{d2}.tif"
        if filename in seen:
            continue
        seen.add(filename)
        filenames.append(filename)
        band_indices.append(i)
    return filenames, band_indices


def _get_multilooked_coherence_output_info(
    ministack: MiniStackInfo, n: int
) -> tuple[list[str], list[int]]:
    """Get filenames and band indices for the nearest-N coherence outputs.

    Skips pairs that would produce invalid or colliding output filenames when a
    ministack contains multiple compressed SLCs sharing the same base (reference)
    date. Two cases are dropped:

    * ``date_strs[ref] == date_strs[sec]``: e.g. a pair between two compressed SLCs
      sharing a base date would yield ``multilooked_coherence_20200101_20200101.tif``.
    * a date-pair label that has already been emitted by an earlier pair: e.g. both
      ``(ccslc_base=20200101, real=20200102)`` and
      ``(ccslc_base=20200101, real=20200102)`` would collide on disk, and the
      duplicate rasters break downstream stitching in radar coordinates (which has
      no geotransform for GDAL to align on).

    Parameters
    ----------
    ministack : MiniStackInfo
        The ministack whose SLC dates define the pair labels.
    n : int
        Number of diagonals to extract (bandwidth).

    Returns
    -------
    filenames : list[str]
        Output filenames for the pairs that have distinct dates.
    band_indices : list[int]
        Indices into the flat nearest-N coherence output (the last axis of
        ``pl_output.multilooked_coherence``) matching each returned filename.

    """
    from dolphin.phase_link._multilooked_coherence import (
        get_multilooked_coherence_ifg_pairs,
    )

    date_strs = ministack.get_date_str_list()
    # Get only the first date in case of compressed
    date_strs = [d.split("_")[0] for d in date_strs]
    num_slcs = len(date_strs)
    pairs = get_multilooked_coherence_ifg_pairs(num_slcs, n)
    filenames: list[str] = []
    band_indices: list[int] = []
    seen: set[str] = set()
    for flat_idx, (ref_idx, sec_idx) in enumerate(pairs):
        if date_strs[ref_idx] == date_strs[sec_idx]:
            continue
        filename = (
            f"multilooked_coherence_{date_strs[ref_idx]}_{date_strs[sec_idx]}.tif"
        )
        if filename in seen:
            continue
        seen.add(filename)
        filenames.append(filename)
        band_indices.append(flat_idx)
    return filenames, band_indices


def setup_output_folder(
    ministack: MiniStackInfo,
    name_generator: Callable[[MiniStackInfo], list[str]],
    driver: str = "GTiff",
    dtype="complex64",
    like_filename: Optional[Filename] = None,
    strides: Optional[dict[str, int]] = None,
    nodata: Optional[float] = 0,
    output_folder: Optional[Path] = None,
    options: list[str] | None = None,
) -> list[Path]:
    """Create empty raster files in the output folder.

    Used to prepare outputs for phase linking, CRLB estimates,
    and closure phase triplets.

    Parameters
    ----------
    ministack : MiniStackInfo
        [dolphin.stack.MiniStackInfo][] object for the current batch of SLCs
    name_generator : Callable[[MiniStackInfo], list[str]]
        Function that generates the names of the output files for a given
        ministack.
    driver : str, optional
        Name of GDAL driver, by default "GTiff"
    dtype : str, optional
        Numpy datatype of output files, by default "complex64"
    like_filename : Filename, optional
        Filename to use for getting the shape/GDAL metadata of the output files.
        If None, will use the first SLC in `vrt_stack`
    strides : dict[str, int], optional
        Strides to use when creating the empty files, by default {"y": 1, "x": 1}
        Larger strides will create smaller output files, computed using
        [dolphin.io.compute_out_shape][]
    nodata : float, optional
        Nodata value to use for the output files, by default 0.
    output_folder : Path, optional
        Path to output folder, by default None
        If None, will use the same folder as the first SLC in `vrt_stack`
    options : list[str], optional
        GDAL creation options for each raster.

    Returns
    -------
    list[Path]
        list of saved empty files for the outputs of phase linking

    """
    """Create empty output files using custom filename generation logic."""
    if strides is None:
        strides = {"y": 1, "x": 1}
    if output_folder is None:
        output_folder = ministack.output_folder
    # Note: during the workflow, the ministack.output_folder is different than
    # the `run_wrapped_phase_single` argument `output_folder`.
    # The latter is the tempdir made by @atomic_output
    output_folder.mkdir(exist_ok=True, parents=True)

    filenames = name_generator(ministack)
    output_files = []
    for filename in filenames:
        output_path = output_folder / filename

        io.write_arr(
            arr=None,
            like_filename=like_filename,
            output_name=output_path,
            driver=driver,
            options=options,
            nbands=1,
            dtype=dtype,
            strides=strides,
            nodata=nodata,
        )
        output_files.append(output_path)

    return output_files
