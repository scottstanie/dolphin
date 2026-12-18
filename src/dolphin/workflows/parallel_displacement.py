"""Process a stack of SLCs as overlapping time segments."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike
from opera_utils import get_dates

from dolphin import io, timeseries, utils
from dolphin._log import setup_logging
from dolphin._types import ReferencePoint

from . import displacement
from .config import DisplacementWorkflow, ParallelDisplacementWorkflow
from .config._displacement import PARALLEL_KEYS
from .segment import SegmentInfo, merge_timeseries, plan_segments

__all__ = [
    "MissingReferenceError",
    "ParallelOutputPaths",
    "run",
    "run_workflow",
]

logger = logging.getLogger("dolphin")

MANIFEST_NAME = "parallel_config.json"
OBSERVED_DIRNAME = "observed"
REFERENCE_DIRNAME = "reference"
MERGED_DIRNAME = "merged_timeseries"


class MissingReferenceError(ValueError):
    """A raster of a segment has no valid value at the reference point."""


@dataclass
class ParallelOutputPaths:
    """Output files of the `ParallelDisplacementWorkflow`.

    Attributes
    ----------
    segments : list[SegmentInfo]
        Segments of the stack, in time order.
    segment_outputs : list[displacement.OutputPaths]
        Output files of the displacement workflow of each segment.
    reference_point : ReferencePoint
        (row, column) of the spatial reference of all segments.
    merged_timeseries_paths : list[Path]
        Merged displacement rasters, one for each date after the first date.
    velocity_path : Path | None
        Velocity raster. None if `timeseries_options.run_velocity` is False.
    join_tie_count_paths : list[Path]
        Number of ties of each segment after the first segment.
        See [dolphin.workflows.segment.merge_timeseries][].
    join_residual_paths : list[Path]
        Largest tie residual of each segment after the first segment.

    """

    segments: list[SegmentInfo]
    segment_outputs: list[displacement.OutputPaths]
    reference_point: ReferencePoint
    merged_timeseries_paths: list[Path]
    velocity_path: Path | None
    join_tie_count_paths: list[Path]
    join_residual_paths: list[Path]


def run_workflow(
    cfg: DisplacementWorkflow, debug: bool = False
) -> displacement.OutputPaths | ParallelOutputPaths:
    """Run the workflow that the type of `cfg` selects.

    Parameters
    ----------
    cfg : DisplacementWorkflow
        Configuration from [dolphin.workflows.config.load_workflow][].
    debug : bool, optional
        Enable debug logging, by default False.

    Returns
    -------
    displacement.OutputPaths | ParallelOutputPaths
        Output of `run` for a `ParallelDisplacementWorkflow`.
        Output of [dolphin.workflows.displacement.run][] for all other
        configurations.

    """
    if isinstance(cfg, ParallelDisplacementWorkflow):
        return run(cfg, debug=debug)
    return displacement.run(cfg, debug=debug)


def run(cfg: ParallelDisplacementWorkflow, debug: bool = False) -> ParallelOutputPaths:
    """Process a stack of SLCs as overlapping time segments.

    The function does these steps:

    1. Divide the acquisition dates into segments with
       [dolphin.workflows.segment.plan_segments][].
    2. If `cfg.timeseries_options.reference_point` is None, run the
       displacement workflow of each segment through the unwrapping step.
       Then select one reference point: a pixel that is in the connected
       components of all interferograms of all segments, with a high minimum
       temporal coherence.
    3. Run the displacement workflow of each segment through the time series
       inversion, with the one reference point. Each segment is one ministack.
       A segment does not use a compressed SLC of a different segment.
    4. Merge the time series of the segments with
       [dolphin.workflows.segment.merge_timeseries][].
    5. If `cfg.timeseries_options.run_velocity` is True, fit the velocity to
       the merged time series.

    The function processes up to `cfg.n_workers` segments at the same time.

    Parameters
    ----------
    cfg : ParallelDisplacementWorkflow
        Configuration of the workflow.
        All SLCs must have the same grid.
    debug : bool, optional
        Enable debug logging, by default False.

    Returns
    -------
    ParallelOutputPaths
        Output files of the workflow.

    Raises
    ------
    ValueError
        If the SLCs do not have the same grid.
        If `cfg.work_directory` has the results of a different configuration.
    MissingReferenceError
        If an unwrapped interferogram or a displacement raster of a segment
        has no valid value at the reference point.
    dolphin.timeseries.ReferencePointError
        If no pixel is in the connected components of all interferograms.

    """
    if not cfg.worker_settings.gpu_enabled:
        utils.disable_gpu()
    utils.set_num_threads(cfg.worker_settings.threads_per_worker)

    fmt = cfg.input_options.cslc_date_fmt
    dates = [get_dates(p, fmt=fmt)[0] for p in cfg.cslc_file_list]
    segments = plan_segments(dates, cfg.segment_options)
    _check_input_grid(cfg)

    root = cfg.work_directory
    root.mkdir(parents=True, exist_ok=True)
    _write_manifest(cfg, root / MANIFEST_NAME)

    log_file = cfg.log_file or root / "parallel.log"
    setup_logging(debug=debug, filename=log_file)
    logger.info("Processing %d segments with %d workers", len(segments), cfg.n_workers)

    ts_opts = cfg.timeseries_options
    observed_dir = root / OBSERVED_DIRNAME
    executor_class = (
        ProcessPoolExecutor if cfg.n_workers > 1 else utils.DummyProcessPoolExecutor
    )
    with executor_class(
        max_workers=cfg.n_workers, mp_context=mp.get_context("spawn")
    ) as pool:
        reference = ts_opts.reference_point
        if reference is None:
            unwrapped = _run_segments(pool, cfg, segments, observed_dir, None, debug)
            reference = _select_reference(
                quality_files=[out.stitched_temp_coh_file for out in unwrapped],
                conncomp_files=[
                    p for out in unwrapped for p in out.conncomp_paths or []
                ],
                output_dir=observed_dir / REFERENCE_DIRNAME,
                block_shape=ts_opts.block_shape,
                num_threads=ts_opts.num_parallel_blocks,
            )
        # The steps before the inversion find their results and do not run again.
        outputs = _run_segments(pool, cfg, segments, observed_dir, reference, debug)

    # A segment that runs in this process sets the log file of the segment.
    setup_logging(debug=debug, filename=log_file)
    logger.info("Merging the time series of %d segments", len(segments))
    merged = merge_timeseries(
        [out.timeseries_paths or [] for out in outputs],
        segments,
        observed_dir / MERGED_DIRNAME,
        merge_method=cfg.segment_options.merge_method,
        file_date_fmt=fmt,
        block_shape=ts_opts.block_shape,
    )
    velocity_path = None
    if ts_opts.run_velocity:
        velocity_path = observed_dir / MERGED_DIRNAME / "velocity.tif"
        # The merge writes its rasters again in each run. Fit them again.
        timeseries.create_velocity(
            unw_file_list=merged.timeseries,
            output_file=velocity_path,
            block_shape=ts_opts.block_shape,
            num_threads=ts_opts.num_parallel_blocks,
            file_date_fmt=fmt,
            add_overviews=cfg.output_options.add_overviews,
            overwrite=True,
        )

    return ParallelOutputPaths(
        segments=segments,
        segment_outputs=outputs,
        reference_point=ReferencePoint(*reference),
        merged_timeseries_paths=merged.timeseries,
        velocity_path=velocity_path,
        join_tie_count_paths=merged.tie_counts,
        join_residual_paths=merged.residuals,
    )


def _check_input_grid(cfg: ParallelDisplacementWorkflow) -> None:
    """Raise an error if the SLCs do not have the same grid.

    The stack of each segment takes the grid of its first SLC. With different
    grids, the segments are not on the same grid.
    """
    first_grid = None
    for path in cfg.cslc_file_list:
        # `VRTStack` selects the driver and reads the grid of each input format.
        src = io.VRTStack(
            [path],
            subdataset=cfg.input_options.subdataset,
            file_date_fmt=cfg.input_options.cslc_date_fmt,
            write_file=False,
            sort_files=False,
            skip_size_check=True,
        )
        grid = (src.xsize, src.ysize, src.gt, src.proj)
        if first_grid is None:
            first_grid = grid
        elif grid != first_grid:
            msg = f"Input SLC grid differs from the first acquisition: {path}"
            raise ValueError(msg)


def _write_manifest(cfg: ParallelDisplacementWorkflow, manifest: Path) -> None:
    """Write the configuration to the work directory.

    The steps of the displacement workflow use existing results by file name.
    Results of a different configuration must not go into one time series.
    """
    config = cfg.model_dump(mode="json")
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        msg = f"Configuration changed. Use a new work_directory: {manifest.parent}"
        raise ValueError(msg)
    manifest.write_text(json.dumps(config, indent=2))


def _segment_config(
    cfg: ParallelDisplacementWorkflow,
    segment: SegmentInfo,
    directory: Path,
    reference: tuple[int, int] | None,
) -> DisplacementWorkflow:
    """Make the configuration of the displacement workflow of one segment.

    If `reference` is None, the workflow stops after the unwrapping step.
    """
    args = cfg.model_dump(exclude=set(PARALLEL_KEYS))
    args.update(
        work_directory=directory / segment.label,
        log_file=None,
        cslc_file_list=cfg.cslc_file_list[segment.start : segment.stop],
    )
    # One ministack: the phase linking uses all dates of the segment together.
    args["phase_linking"]["ministack_size"] = len(segment.dates)
    args["timeseries_options"].update(
        run_inversion=reference is not None,
        # The workflow fits the velocity to the merged time series.
        run_velocity=False,
        reference_point=reference,
    )
    return DisplacementWorkflow(**args)


def _run_segment(cfg: DisplacementWorkflow, debug: bool) -> displacement.OutputPaths:
    cfg.create_dir_tree()
    # A displacement of zero is valid data: it is the value at the reference
    # point. Thus zero cannot be the nodata value.
    out = displacement.run(cfg, debug=debug, unw_nodata=np.nan)
    if out.reference_point is not None:
        _check_reference(
            out.reference_point,
            phase_paths=[*(out.unwrapped_paths or []), *(out.timeseries_paths or [])],
            conncomp_paths=out.conncomp_paths or [],
        )
    return out


def _run_segments(
    pool: Executor,
    cfg: ParallelDisplacementWorkflow,
    segments: Sequence[SegmentInfo],
    directory: Path,
    reference: tuple[int, int] | None,
    debug: bool,
) -> list[displacement.OutputPaths]:
    jobs = [
        pool.submit(
            _run_segment, _segment_config(cfg, seg, directory, reference), debug
        )
        for seg in segments
    ]
    return [job.result() for job in jobs]


def _check_reference(
    reference: tuple[int, int],
    phase_paths: Sequence[Path],
    conncomp_paths: Sequence[Path],
) -> None:
    """Raise an error if a phase raster has no valid value at `reference`.

    With no valid value at the reference point, the time series inversion does
    not subtract the reference. The segment is then not on the spatial datum
    of the other segments.
    """
    row, col = reference

    def sample(path: Path) -> float:
        value = io.load_gdal(
            path, rows=slice(row, row + 1), cols=slice(col, col + 1), masked=True
        )
        return float(np.ma.filled(value.astype(float), np.nan).item())

    for path in phase_paths:
        if not np.isfinite(sample(path)):
            raise MissingReferenceError(f"No data at reference {row, col} in {path}")

    # An interpolated pixel can have a phase and no connected component.
    n_unlabeled = sum(not sample(p) > 0 for p in conncomp_paths)
    if n_unlabeled:
        logger.warning(
            "Reference %s has no connected component label in %d of %d"
            " interferograms of %s",
            (row, col),
            n_unlabeled,
            len(conncomp_paths),
            Path(conncomp_paths[0]).parent,
        )


def _common_min(arr: ArrayLike, axis: int) -> np.ndarray:
    """Get the minimum, with NaN where one or more of the values is nodata."""
    return np.min(np.ma.filled(arr, np.nan), axis=axis)


def _select_reference(
    quality_files: Sequence[Path],
    conncomp_files: Sequence[Path],
    output_dir: Path,
    block_shape: tuple[int, int],
    num_threads: int,
) -> ReferencePoint:
    """Select one reference point for all segments.

    The point is in the connected components of all interferograms of all
    segments. The quality of a pixel is its minimum quality in all segments.
    A segment has no valid displacement at a reference point that is not in
    its connected components, and the merge cannot correct that.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    quality_file = output_dir / "min_temporal_coherence.tif"
    if not quality_file.exists():
        timeseries.create_temporal_average(
            file_list=quality_files,
            output_file=quality_file,
            block_shape=block_shape,
            num_threads=num_threads,
            average_func=_common_min,
            read_masked=True,
        )
    return timeseries.select_reference_point(
        quality_file=quality_file,
        output_dir=output_dir,
        ccl_file_list=conncomp_files,
        require_common_component=True,
        block_shape=block_shape,
        num_threads=num_threads,
    )
