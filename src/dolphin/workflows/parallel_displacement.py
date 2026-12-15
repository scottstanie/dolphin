"""Compose independent Dolphin runs with temporal merging and simulation."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from opera_utils import get_dates

from dolphin import io, timeseries, utils
from dolphin._log import setup_logging
from dolphin._types import ReferencePoint

from . import displacement, ensemble
from .config import DisplacementWorkflow, ParallelDisplacementWorkflow
from .segment import SegmentInfo, merge_timeseries, plan_segments

logger = logging.getLogger("dolphin")


@dataclass
class ParallelOutputPaths:
    """Real displacement, member products, and conditional sample statistics."""

    segments: list[SegmentInfo]
    segment_outputs: list[displacement.OutputPaths]
    reference_point: ReferencePoint
    merged_timeseries_paths: list[Path]
    velocity_path: Path | None
    member_products: list[list[Path]] = field(default_factory=list)
    std_paths: list[Path] = field(default_factory=list)
    count_paths: list[Path] = field(default_factory=list)


def _check_input_grid(cfg: ParallelDisplacementWorkflow) -> None:
    """Catch shifted acquisitions before a stack VRT adopts the first grid."""
    grid = None
    for path in cfg.cslc_file_list:
        # Use Dolphin's driver selection and NISAR coordinate metadata.
        src = io.VRTStack(
            [path],
            subdataset=cfg.input_options.subdataset,
            file_date_fmt=cfg.input_options.cslc_date_fmt,
            write_file=False,
            sort_files=False,
            skip_size_check=True,
        )
        current = (src.xsize, src.ysize, src.gt, src.proj)
        if grid is not None and current != grid:
            raise ValueError(
                f"Input SLC grid differs from the first acquisition: {path}"
            )
        grid = current


def _segment_config(
    cfg: ParallelDisplacementWorkflow,
    segment: SegmentInfo,
    files: list[Path],
    directory: Path,
    reference: tuple[int, int] | None,
    synthetic: bool,
) -> DisplacementWorkflow:
    """Rebuild private output paths and isolate all intermediate products."""
    args = cfg.model_dump(exclude={"segment_options", "ensemble_options", "n_workers"})
    args.update(
        work_directory=directory / segment.label,
        log_file=None,
        cslc_file_list=files[segment.start : segment.stop],
    )
    if cfg.segment_options is not None:
        args["phase_linking"]["ministack_size"] = len(segment.dates)
    if synthetic:
        args["input_options"]["subdataset"] = None
    args["timeseries_options"].update(run_velocity=False, reference_point=reference)
    return DisplacementWorkflow(**args)


def _run_segment(cfg: DisplacementWorkflow, debug: bool) -> displacement.OutputPaths:
    cfg.create_dir_tree()
    out = displacement.run(cfg, debug=debug, unw_nodata=np.nan)
    if out.reference_point is None or not out.timeseries_paths:
        raise ValueError(f"Missing displacement products in {cfg.work_directory}")
    # The ordinary workflow can fall back to an unreferenced solution if
    # an unwrapped reference sample is missing. Never pool different datums.
    row, col = out.reference_point

    def sample(path: Path) -> float:
        ref = io.load_gdal(
            path, rows=slice(row, row + 1), cols=slice(col, col + 1), masked=True
        )
        return np.nan if np.ma.is_masked(ref) else float(ref.item())

    for p in [*(out.unwrapped_paths or []), *out.timeseries_paths]:
        if not np.isfinite(sample(p)):
            raise ValueError(f"Missing reference pixel {row, col} in {p}")
    # A finite phase at an interpolated pixel can still have no component.
    components = out.conncomp_paths or []
    missing = sum(not (sample(p) > 0) for p in components)
    if missing:
        logger.warning(
            "Reference pixel %s has no component label in %d of %d interferograms "
            "in %s. Check connectivity before interpreting displacement.",
            (row, col),
            missing,
            len(components),
            cfg.work_directory,
        )
    return out


def _submit_segments(
    pool: Executor,
    cfg: ParallelDisplacementWorkflow,
    segments: list[SegmentInfo],
    files: list[Path],
    directory: Path,
    reference: tuple[int, int],
    debug: bool,
    *,
    synthetic: bool,
) -> list[Future[displacement.OutputPaths]]:
    return [
        pool.submit(
            _run_segment,
            _segment_config(cfg, seg, files, directory, reference, synthetic),
            debug,
        )
        for seg in segments
    ]


def _merge(
    cfg: ParallelDisplacementWorkflow,
    segments: list[SegmentInfo],
    results: list[displacement.OutputPaths],
    directory: Path,
) -> list[Path]:
    opts = cfg.timeseries_options
    fmt = cfg.input_options.cslc_date_fmt
    products = merge_timeseries(
        [out.timeseries_paths or [] for out in results],
        segments,
        directory / "merged_timeseries",
        merge_method=cfg.segment_options.merge_method
        if cfg.segment_options
        else "mean",
        file_date_fmt=fmt,
        block_shape=opts.block_shape,
    )
    if opts.run_velocity:
        velocity = products[0].parent / "velocity.tif"
        timeseries.create_velocity(
            unw_file_list=products,
            output_file=velocity,
            block_shape=opts.block_shape,
            num_threads=opts.num_parallel_blocks,
            file_date_fmt=fmt,
            add_overviews=cfg.output_options.add_overviews,
        )
        products.append(velocity)
    return products


def run(cfg: ParallelDisplacementWorkflow, debug: bool = False) -> ParallelOutputPaths:
    """Process one co-registered SLC grid with a common spatial reference.

    If unspecified, select the reference in the first observed segment.
    Use one bounded process pool for all member/segment pairs. Each job
    runs ordinary Dolphin through inversion, without feeding compressed
    SLCs to another segment. Fit velocity only after merging.
    """
    if not cfg.worker_settings.gpu_enabled:
        utils.disable_gpu()
    utils.set_num_threads(cfg.worker_settings.threads_per_worker)
    files = cfg.cslc_file_list
    fmt = cfg.input_options.cslc_date_fmt
    dates = [get_dates(p, fmt=fmt)[0] for p in files]
    segments = plan_segments(dates, cfg.segment_options)
    _check_input_grid(cfg)
    root = cfg.work_directory
    root.mkdir(parents=True, exist_ok=True)
    # Dolphin resumes intermediate products by name. Refuse to combine a
    # previous run's phase estimates with a changed seed or configuration.
    manifest = root / "parallel_config.json"
    config = cfg.model_dump(mode="json")
    if manifest.exists():
        saved = ParallelDisplacementWorkflow.model_validate_json(manifest.read_text())
        if saved.model_dump(mode="json") != config:
            raise ValueError(f"Configuration changed. Use a new work_directory: {root}")
    manifest.write_text(json.dumps(config, indent=2))

    setup_logging(debug=debug, filename=cfg.log_file or root / "parallel.log")
    logger.info(
        "Processing %d independent segments with %d workers",
        len(segments),
        cfg.n_workers,
    )
    reference = cfg.timeseries_options.reference_point
    real_dir = root / "observed"
    executor = (
        ProcessPoolExecutor if cfg.n_workers > 1 else utils.DummyProcessPoolExecutor
    )
    with (
        ExitStack() as scratch,
        executor(max_workers=cfg.n_workers, mp_context=mp.get_context("spawn")) as pool,
    ):
        observed = []
        if reference is None:
            first_cfg = _segment_config(cfg, segments[0], files, real_dir, None, False)
            first = pool.submit(_run_segment, first_cfg, debug).result()
            observed.append(first)
            reference = first.reference_point
        assert reference is not None
        jobs = _submit_segments(
            pool,
            cfg,
            segments[len(observed) :],
            files,
            real_dir,
            reference,
            debug,
            synthetic=False,
        )
        observed.extend(job.result() for job in jobs)
        products = _merge(cfg, segments, observed, real_dir)
        velocity = cfg.timeseries_options.run_velocity
        output = ParallelOutputPaths(
            segments,
            observed,
            ReferencePoint(*reference),
            products[:-1] if velocity else products,
            products[-1] if velocity else None,
        )
        opts = cfg.ensemble_options
        if opts is None:
            return output
        size = opts.batch_size or opts.n_members
        for start in range(0, opts.n_members, size):
            indices = range(start, min(start + size, opts.n_members))
            # Exit the pool before cleaning up on failure. Queued workers
            # may still be reading VRTs from this batch.
            work = root
            if opts.batch_size is not None:
                work = Path(scratch.enter_context(TemporaryDirectory(dir=root)))
            logger.info("Simulating members %d to %d", start, indices.stop - 1)
            stacks = ensemble.simulate_stacks(
                files,
                work / "synthetic_slcs",
                opts,
                subdataset=cfg.input_options.subdataset,
                file_date_fmt=fmt,
                member_indices=indices,
            )
            pending = {
                f"member_{i:03d}": _submit_segments(
                    pool,
                    cfg,
                    segments,
                    stack,
                    work / f"member_{i:03d}",
                    reference,
                    debug,
                    synthetic=True,
                )
                for i, stack in zip(indices, stacks, strict=True)
            }
            for member, futures in pending.items():
                results = [f.result() for f in futures]
                output.member_products.append(
                    _merge(cfg, segments, results, root / member)
                )
            scratch.close()

    output.std_paths, output.count_paths = ensemble.summarize_ensemble(
        products,
        output.member_products,
        root / "uncertainty",
        cfg.timeseries_options.block_shape,
    )
    return output
