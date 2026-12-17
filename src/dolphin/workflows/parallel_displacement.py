"""Compose independent Dolphin runs with temporal merging and replicates."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

import numpy as np
from opera_utils import get_dates

from dolphin import io, timeseries, utils
from dolphin._log import setup_logging
from dolphin._native import configure_native_threads
from dolphin._types import ReferencePoint
from dolphin.utils import format_dates

from . import displacement, ensemble
from .config import (
    DisplacementWorkflow,
    JackknifeOptions,
    ParallelDisplacementWorkflow,
)
from .config._displacement import PARALLEL_KEYS
from .segment import MergedPaths, SegmentInfo, merge_timeseries, plan_segments

logger = logging.getLogger("dolphin")


class MissingReferenceError(ValueError):
    """A solution has no unwrapped phase at the common spatial reference."""


@dataclass
class ParallelOutputPaths:
    """Real displacement, replicate products, and their sample statistics."""

    segments: list[SegmentInfo]
    segment_outputs: list[displacement.OutputPaths]
    reference_point: ReferencePoint
    merged_timeseries_paths: list[Path]
    velocity_path: Path | None
    join_tie_count_paths: list[Path] = field(default_factory=list)
    join_residual_paths: list[Path] = field(default_factory=list)
    member_products: list[list[Path]] = field(default_factory=list)
    std_paths: list[Path] = field(default_factory=list)
    count_paths: list[Path] = field(default_factory=list)
    failed_members: list[int] = field(default_factory=list)
    jackknife_products: list[list[Path]] = field(default_factory=list)
    jackknife_velocity_std_path: Path | None = None
    jackknife_velocity_count_path: Path | None = None


def run_workflow(
    cfg: DisplacementWorkflow, debug: bool = False
) -> displacement.OutputPaths | ParallelOutputPaths:
    """Run whichever workflow `cfg` describes.

    Use with [dolphin.workflows.config.load_workflow][] so that one YAML file
    selects ordinary processing, time segments, or replicates.
    """
    if isinstance(cfg, ParallelDisplacementWorkflow):
        return run(cfg, debug=debug)
    return displacement.run(cfg, debug=debug)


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
    files: Sequence[Path],
    directory: Path,
    reference: tuple[int, int] | None,
    synthetic: bool,
    invert: bool = True,
    replicate: bool = False,
) -> DisplacementWorkflow:
    """Rebuild private output paths and isolate all intermediate products."""
    args = cfg.model_dump(exclude={*PARALLEL_KEYS, "n_workers"})
    args.update(
        work_directory=directory / segment.label,
        log_file=None,
        cslc_file_list=files[segment.start : segment.stop],
    )
    if cfg.segment_options is not None:
        args["phase_linking"]["ministack_size"] = len(segment.dates)
    if synthetic or replicate:
        # The conditional covariance describes the observed solve. Replicate
        # products are used only to estimate the separate end-to-end spread.
        args["phase_linking"]["uncertainty_block_grid"] = None
    if synthetic:
        args["input_options"]["subdataset"] = None
    args["timeseries_options"].update(
        run_inversion=invert, run_velocity=False, reference_point=reference
    )
    return DisplacementWorkflow(**args)


def _run_segment(cfg: DisplacementWorkflow, debug: bool) -> displacement.OutputPaths:
    cfg.create_dir_tree()
    out = displacement.run(cfg, debug=debug, unw_nodata=np.nan)
    if not cfg.timeseries_options.run_inversion:
        return out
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
            raise MissingReferenceError(f"Missing reference pixel {row, col} in {p}")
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
    files: Sequence[Path],
    directory: Path,
    reference: tuple[int, int] | None,
    debug: bool,
    *,
    synthetic: bool = False,
    invert: bool = True,
    replicate: bool = False,
) -> list[Future[displacement.OutputPaths]]:
    jobs: list[Future[displacement.OutputPaths]] = []
    for seg in segments:
        child = _segment_config(
            cfg, seg, files, directory, reference, synthetic, invert, replicate
        )
        try:
            jobs.append(pool.submit(_run_segment, child, debug))
        except MissingReferenceError as e:
            # The single-process pool runs the job during submission.
            failed: Future[displacement.OutputPaths] = Future()
            failed.set_exception(e)
            jobs.append(failed)
    return jobs


def _failure_note(directory: Path) -> Path:
    """File recording why a synthetic member was left out."""
    return directory / "failed.txt"


def _member_results(
    jobs: list[Future[displacement.OutputPaths]],
) -> list[displacement.OutputPaths]:
    """Drain the member and propagate any error unrelated to its reference."""
    results = []
    missing = None
    for job in jobs:
        try:
            results.append(job.result())
        except MissingReferenceError as exc:
            missing = exc
    if missing is not None:
        raise missing
    return results


def _common_min(arr: np.ndarray, axis: int) -> np.ndarray:
    # A good value in one segment must never hide missing data in another.
    return np.min(np.ma.filled(arr, np.nan), axis=axis)


def _select_reference(
    cfg: ParallelDisplacementWorkflow,
    unwrapped: list[displacement.OutputPaths],
    directory: Path,
) -> ReferencePoint:
    """Choose one point that is connected and coherent in every segment.

    A point selected in one segment can fall outside the reference component
    of another, which a constant temporal offset cannot repair.
    """
    directory.mkdir(parents=True, exist_ok=True)
    opts = cfg.timeseries_options
    quality = directory / "min_temporal_coherence.tif"
    if not quality.exists():
        timeseries.create_temporal_average(
            file_list=[out.stitched_temp_coh_file for out in unwrapped],
            output_file=quality,
            block_shape=opts.block_shape,
            num_threads=opts.num_parallel_blocks,
            average_func=_common_min,
            read_masked=True,
        )
    return timeseries.select_reference_point(
        quality_file=quality,
        output_dir=directory,
        ccl_file_list=[p for out in unwrapped for p in out.conncomp_paths or []],
        require_common_component=True,
        closure_networks=(
            [out.unwrapped_paths or [] for out in unwrapped]
            if opts.reference_by_closure
            else None
        ),
        file_date_fmt=cfg.input_options.cslc_date_fmt,
        block_shape=opts.block_shape,
        num_threads=opts.num_parallel_blocks,
    )


def _product_paths(
    cfg: ParallelDisplacementWorkflow, dates: Sequence[datetime], directory: Path
) -> list[Path]:
    """Name the merged series, and velocity last if requested."""
    fmt = cfg.input_options.cslc_date_fmt
    out_dir = directory / "merged_timeseries"
    paths = [out_dir / f"{format_dates(dates[0], d, fmt=fmt)}.tif" for d in dates[1:]]
    if cfg.timeseries_options.run_velocity:
        paths.append(out_dir / "velocity.tif")
    return paths


def _merge(
    cfg: ParallelDisplacementWorkflow,
    segments: list[SegmentInfo],
    results: list[displacement.OutputPaths],
    directory: Path,
) -> tuple[list[Path], MergedPaths]:
    """Merge the segments, then fit velocity to the whole history."""
    opts = cfg.timeseries_options
    fmt = cfg.input_options.cslc_date_fmt
    merged = merge_timeseries(
        [out.timeseries_paths or [] for out in results],
        segments,
        directory / "merged_timeseries",
        merge_method=(
            cfg.segment_options.merge_method if cfg.segment_options else "mean"
        ),
        file_date_fmt=fmt,
        block_shape=opts.block_shape,
    )
    products = list(merged.timeseries)
    if opts.run_velocity:
        velocity = products[0].parent / "velocity.tif"
        timeseries.create_velocity(
            backend=opts.backend,
            unw_file_list=products,
            output_file=velocity,
            block_shape=opts.block_shape,
            num_threads=opts.num_parallel_blocks,
            file_date_fmt=fmt,
            add_overviews=cfg.output_options.add_overviews,
            overwrite=True,
        )
        products.append(velocity)
    return products, merged


def _complete(products: list[Path]) -> bool:
    # The merge creates its files *before* it starts writing blocks.
    return (products[0].parent / ".complete").is_file() and all(
        p.is_file() for p in products
    )


def _merge_replicate(
    cfg: ParallelDisplacementWorkflow,
    segments: list[SegmentInfo],
    results: list[displacement.OutputPaths],
    directory: Path,
) -> None:
    marker = directory / "merged_timeseries" / ".complete"
    marker.unlink(missing_ok=True)
    _merge(cfg, segments, results, directory)
    marker.touch()


def jackknife_subsets(n_dates: int, options: JackknifeOptions) -> list[np.ndarray]:
    """Return the indices kept by each replicate.

    The first acquisition stays in every replicate so that all series share
    one temporal reference.
    """
    idx = np.arange(1, n_dates)
    if options.contiguous:
        label = (idx - 1) * options.n_groups // (n_dates - 1)
    else:
        label = (idx - 1) % options.n_groups
    return [np.r_[0, idx[label != g]] for g in range(options.n_groups)]


def run(cfg: ParallelDisplacementWorkflow, debug: bool = False) -> ParallelOutputPaths:
    """Process one co-registered SLC grid with a common spatial reference.

    Use one bounded process pool for all replicate/segment pairs. Each job
    runs ordinary Dolphin through inversion, without feeding compressed
    SLCs to another segment. Fit velocity only after merging.

    If no reference point is given, unwrap all observed segments first, select
    a point that is valid in every one, then invert. Every replicate reuses
    that point.
    """
    if cfg.timeseries_options.backend == "rust":
        configure_native_threads(cfg.worker_settings.threads_per_worker)
    if not cfg.worker_settings.gpu_enabled:
        # A native solve must preserve visible devices, including for a later
        # CubeCL invocation in the same process.
        utils.disable_gpu(hide_cuda=cfg.phase_linking.backend == "jax")
    utils.set_num_threads(
        cfg.worker_settings.threads_per_worker,
        limit_numba=cfg.phase_linking.backend == "jax",
    )
    files = cfg.cslc_file_list
    fmt = cfg.input_options.cslc_date_fmt
    dates = [get_dates(p, fmt=fmt)[0] for p in files]
    segments = plan_segments(dates, cfg.segment_options)
    # Removing a group may create an unbridgeable temporal gap. Check
    # every plan before running potentially expensive simulations.
    jk_plans = []
    if cfg.jackknife_options is not None:
        for keep in jackknife_subsets(len(files), cfg.jackknife_options):
            segs = plan_segments([dates[i] for i in keep], cfg.segment_options)
            jk_plans.append((keep, segs))
    _check_input_grid(cfg)
    root = cfg.work_directory
    root.mkdir(parents=True, exist_ok=True)
    # Dolphin resumes intermediate products by name. Refuse to combine a
    # previous run's phase estimates with a changed seed or configuration.
    manifest = root / "parallel_config.json"
    config = cfg.model_dump(mode="json")
    if manifest.exists():
        prior = json.loads(manifest.read_text())
        sampler = prior.get("ensemble_options")
        if sampler is not None and not {"noise", "amplitude"}.issubset(sampler):
            raise ValueError(
                "Legacy ensemble has no explicit sampler. "
                f"Use a new work_directory: {root}"
            )
        saved = ParallelDisplacementWorkflow.model_validate(prior)
        if saved.model_dump(mode="json") != config:
            raise ValueError(f"Configuration changed. Use a new work_directory: {root}")
    manifest.write_text(json.dumps(config, indent=2))

    setup_logging(debug=debug, filename=cfg.log_file or root / "parallel.log")
    logger.info(
        "Processing %d independent segments with %d workers",
        len(segments),
        cfg.n_workers,
    )
    real_dir = root / "observed"
    executor = (
        ProcessPoolExecutor if cfg.n_workers > 1 else utils.DummyProcessPoolExecutor
    )
    with (
        ExitStack() as shared_input,
        ExitStack() as scratch,
        executor(max_workers=cfg.n_workers, mp_context=mp.get_context("spawn")) as pool,
    ):

        def solve(
            segs: list[SegmentInfo],
            stack: Sequence[Path],
            directory: Path,
            synthetic: bool = False,
            replicate: bool = False,
        ) -> list[Future[displacement.OutputPaths]]:
            return _submit_segments(
                pool,
                cfg,
                segs,
                stack,
                directory,
                reference,
                debug,
                synthetic=synthetic,
                replicate=replicate,
            )

        reference = cfg.timeseries_options.reference_point
        if reference is None:
            jobs = _submit_segments(
                pool, cfg, segments, files, real_dir, None, debug, invert=False
            )
            reference = _select_reference(
                cfg, [job.result() for job in jobs], real_dir / "reference"
            )
        # After selection this resumes each segment at the inversion.
        observed = [job.result() for job in solve(segments, files, real_dir)]
        products, merged = _merge(cfg, segments, observed, real_dir)
        velocity = cfg.timeseries_options.run_velocity
        output = ParallelOutputPaths(
            segments,
            observed,
            ReferencePoint(*reference),
            products[:-1] if velocity else products,
            products[-1] if velocity else None,
            merged.tie_counts,
            merged.residuals,
        )

        opts = cfg.ensemble_options
        input_cache = None
        size = (opts.batch_size or opts.n_members) if opts else 1
        for start in range(0, opts.n_members if opts else 0, size):
            assert opts is not None
            batch = range(start, min(start + size, opts.n_members))
            expected = {
                i: _product_paths(cfg, dates, root / f"member_{i:03d}") for i in batch
            }
            dropped = {
                i for i in batch if _failure_note(root / f"member_{i:03d}").exists()
            }
            todo = [i for i in batch if i not in dropped and not _complete(expected[i])]
            if todo:
                # Stage lazily so a completed run can resume without any
                # scratch allocation. The shared input outlives all batches.
                if opts.cache_input and input_cache is None:
                    logger.info("Caching %d SLCs for ensemble simulation", len(files))
                    temp = TemporaryDirectory(prefix="ensemble-input-", dir=root)
                    input_cache = ensemble.cache_input_stack(
                        files,
                        Path(shared_input.enter_context(temp)),
                        subdataset=cfg.input_options.subdataset,
                        file_date_fmt=fmt,
                    )
                # Exit the pool before cleaning up on failure. Queued workers
                # may still be reading VRTs from this batch.
                work = root
                if opts.batch_size is not None:
                    work = Path(scratch.enter_context(TemporaryDirectory(dir=root)))
                logger.info("Simulating members %s", todo)
                # One job per member: simulation would otherwise run alone
                # while the pool waits.
                simulations = [
                    pool.submit(
                        ensemble.simulate_stacks,
                        files,
                        work / "synthetic_slcs",
                        opts,
                        subdataset=cfg.input_options.subdataset,
                        file_date_fmt=fmt,
                        member_indices=[i],
                        input_cache=input_cache,
                    )
                    for i in todo
                ]
                stacks = [job.result()[0] for job in simulations]
                pending = {
                    i: solve(segments, stack, work / f"member_{i:03d}", synthetic=True)
                    for i, stack in zip(todo, stacks, strict=True)
                }
                for i, futures in pending.items():
                    member_dir = root / f"member_{i:03d}"
                    try:
                        results = _member_results(futures)
                    except MissingReferenceError as e:
                        # Noise removed this member's reference. Its datum
                        # differs, so leave it out and keep the others.
                        logger.warning("Leaving out member %d: %s", i, e)
                        member_dir.mkdir(parents=True, exist_ok=True)
                        _failure_note(member_dir).write_text(f"{e}\n")
                        dropped.add(i)
                        continue
                    _merge_replicate(cfg, segments, results, member_dir)
                scratch.close()
            output.failed_members.extend(sorted(dropped))
            output.member_products.extend(
                expected[i] for i in batch if i not in dropped
            )
        shared_input.close()
        if opts and len(output.member_products) < 2:
            raise ValueError(
                f"Members {output.failed_members} have no phase at reference "
                f"{tuple(reference)}, leaving fewer than two. Choose a more "
                "coherent reference_point."
            )

        if jk_plans:
            pending_jk = {}
            for g, (keep, segs) in enumerate(jk_plans):
                directory = root / f"jackknife_{g:02d}"
                kept_dates = [dates[i] for i in keep]
                expected_jk = _product_paths(cfg, kept_dates, directory)
                output.jackknife_products.append(expected_jk)
                if _complete(expected_jk):
                    continue
                pending_jk[directory] = (
                    segs,
                    solve(segs, [files[i] for i in keep], directory, replicate=True),
                )
            for directory, (segs, futures) in pending_jk.items():
                _merge_replicate(cfg, segs, [f.result() for f in futures], directory)

    summary_dir = root / "uncertainty"
    block_shape = cfg.timeseries_options.block_shape
    if output.member_products:
        output.std_paths, output.count_paths = ensemble.summarize_ensemble(
            products, output.member_products, summary_dir, block_shape
        )
    if output.jackknife_products:
        [output.jackknife_velocity_std_path], [output.jackknife_velocity_count_path] = (
            ensemble.summarize_ensemble(
                products[-1:],
                [group[-1:] for group in output.jackknife_products],
                summary_dir,
                block_shape,
                jackknife=True,
            )
        )
    return output
