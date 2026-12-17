from __future__ import annotations

import json
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from tqdm.auto import tqdm

from dolphin import io
from dolphin._types import Filename
from dolphin.goldstein import goldstein
from dolphin.utils import DummyProcessPoolExecutor, full_suffix
from dolphin.workflows import UnwrapMethod, UnwrapOptions

from ._constants import (
    CONNCOMP_SUFFIX,
    CONNCOMP_SUFFIX_ZEROED,
    DEFAULT_CCL_NODATA,
    DEFAULT_UNW_NODATA,
    UNW_SUFFIX,
    UNW_SUFFIX_ZEROED,
)
from ._snaphu_py import grow_conncomp_snaphu, unwrap_snaphu_py
from ._tophu import multiscale_unwrap
from ._unwrap_3d import unwrap_spurt
from ._utils import create_combined_mask, set_nodata_values, transfer_ambiguities
from ._whirlwind import unwrap_whirlwind

logger = logging.getLogger("dolphin")

__all__ = ["run", "unwrap"]

DEFAULT_OPTIONS = UnwrapOptions()

PathOrStr = Path | str


def _resolve_n_parallel_jobs(unwrap_options: UnwrapOptions) -> int:
    """Resolve the ``n_parallel_jobs = -1`` sentinel to a concrete value.

    For whirlwind, default to ``max(1, cpu_count // 4)`` because ww's
    MCF Amdahl-saturates around 4 threads per IG — running multiple
    concurrent unwraps sharing a larger pool gives ~2x wall-clock
    speedup over sequential. For snaphu/spurt (which already
    parallelise internally) default to ``1``.
    """
    n = unwrap_options.n_parallel_jobs
    if n >= 1:
        return n
    if unwrap_options.unwrap_method == UnwrapMethod.WHIRLWIND:
        return max(1, (os.cpu_count() or 1) // 4)
    return 1


def _propagate_whirlwind_thread_settings(unwrap_options: UnwrapOptions) -> None:
    """Set ``WHIRLWIND_NUM_THREADS`` so the lazy ww import picks it up.

    Uses ``os.environ.setdefault`` so an externally-set env var (e.g.
    SLURM, ``taskset``) wins. The rayon pool is *shared* across all
    concurrent ww unwraps in this process — see
    :class:`WhirlwindOptions`.
    """
    n = unwrap_options.whirlwind_options.num_threads
    if n is not None:
        os.environ.setdefault("WHIRLWIND_NUM_THREADS", str(n))


def run(
    ifg_filenames: Sequence[PathOrStr],
    cor_filenames: Sequence[PathOrStr],
    output_path: PathOrStr,
    *,
    unwrap_options: UnwrapOptions = DEFAULT_OPTIONS,
    nlooks: float = 5,
    temporal_coherence_filename: PathOrStr | None = None,
    similarity_filename: PathOrStr | None = None,
    mask_filename: PathOrStr | None = None,
    unw_nodata: float | None = DEFAULT_UNW_NODATA,
    ccl_nodata: int | None = DEFAULT_CCL_NODATA,
    scratchdir: PathOrStr | None = None,
    delete_intermediate: bool = True,
    overwrite: bool = False,
    file_date_fmt: str = "%Y%m%d",
) -> tuple[list[Path], list[Path]]:
    """Run snaphu on all interferograms in a directory.

    Parameters
    ----------
    ifg_filenames : Sequence[Filename]
        Paths to input interferograms.
    cor_filenames : Sequence[Filename]
        Paths to input correlation files. Order must match `ifg_filenames`.
    output_path : Filename
        Path to output directory.
    unwrap_options : UnwrapOptions, optional
        [`UnwrapOptions`][dolphin.workflows.config.UnwrapOptions] config object
        with parameters and settings for unwrapping.
    nlooks : int, optional
        Effective number of looks used to form the input correlation data.
    temporal_coherence_filename : Filename, optional
        Path to temporal coherence file from phase linking.
    similarity_filename : Filename, optional
        Path to phase cosine similarity file from phase linking.
    mask_filename : Filename, optional
        Path to binary byte mask file, by default None.
        Assumes that 1s are valid pixels and 0s are invalid.
    unw_nodata : float , optional.
        Requested nodata value for the unwrapped phase.
        Default = 0
    ccl_nodata : float, optional
        Requested nodata value for connected component labels.
        Default = max value of UInt16 (65535)
    scratchdir : Filename, optional
        Path to scratch directory to hold intermediate files.
        If None, uses the unwrapper's default.
    delete_intermediate : bool, default = True
        Delete the temporary files made in the scratchdir after completion.
        If True, will make separate folders inside `scratchdir` for cleaner
        removals (in case `scratchdir`) has other contents.
        Must specify `scratchdir` for this option to be used.
    overwrite : bool, optional, default = False
        Overwrite existing unwrapped files.
    file_date_fmt : str, optional
        The strftime format used to parse acquisition dates from input
        filenames and to write the date portion of output filenames.
        Default is "%Y%m%d".

    Returns
    -------
    unw_paths : list[Path]
        list of unwrapped files names
    conncomp_paths : list[Path]
        list of connected-component-label files names

    """
    if scratchdir is None:
        delete_intermediate = False

    if len(cor_filenames) != len(ifg_filenames):
        msg = (
            "Number of correlation files does not match number of interferograms."
            f" Found {len(cor_filenames)} correlation files and"
            f" {len(ifg_filenames)} interferograms."
        )
        raise ValueError(msg)

    output_path = Path(output_path)
    height_options = unwrap_options.whirlwind_options.height_model
    if (
        height_options is not None
        and unwrap_options.unwrap_method != UnwrapMethod.WHIRLWIND
    ):
        raise ValueError("The wrapped height model requires Whirlwind")
    if unwrap_options.unwrap_method == UnwrapMethod.SPURT:
        if temporal_coherence_filename is None:
            # TODO: we should make this a mask, instead of requiring this.
            # we'll need to change spurt
            raise ValueError("temporal coherence required for spurt unwrapping")
        unw_paths, conncomp_paths = unwrap_spurt(
            ifg_filenames=ifg_filenames,
            output_path=output_path,
            temporal_coherence_filename=temporal_coherence_filename,
            similarity_filename=similarity_filename,
            # cor_filenames=cor_filenames,
            mask_filename=mask_filename,
            options=unwrap_options.spurt_options,
            scratchdir=scratchdir,
            file_date_fmt=file_date_fmt,
        )
        for f in unw_paths:
            io.set_raster_units(f, "radians")
        return unw_paths, conncomp_paths

    ifg_suffixes = [full_suffix(f) for f in ifg_filenames]
    all_out_files = [
        (output_path / Path(f).name.replace(suf, UNW_SUFFIX))
        for f, suf in zip(ifg_filenames, ifg_suffixes, strict=False)
    ]
    in_files, out_files, cor_files = [], [], []
    for inf, outf, cor in zip(ifg_filenames, all_out_files, cor_filenames, strict=True):
        if Path(outf).exists() and not overwrite:
            logger.info(f"{outf} exists. Skipping.")
            continue

        in_files.append(inf)
        out_files.append(outf)
        # Keep the correlation files aligned with the interferograms
        cor_files.append(cor)
    logger.info(f"{len(out_files)} left to unwrap")

    # Estimate from the entire network, including completed pairs on restart.
    # A directory containing a different prior would mix ambiguity conventions.
    height_prior = None
    height_path = output_path / "whirlwind_height_prior.tif"
    record = height_path.with_suffix(".json")
    signature: dict[str, object] | None = None
    if height_options is not None:
        if temporal_coherence_filename is None:
            raise ValueError("Wrapped height estimation requires temporal coherence")
        signature = {
            "options": height_options.model_dump(mode="json"),
            "pairs": sorted(map(str, ifg_filenames)),
            "date_format": file_date_fmt,
            "mask": str(mask_filename),
            "temporal_coherence": str(temporal_coherence_filename),
        }
        if unwrap_options.keep_pure_imaginary:
            signature["keep_pure_imaginary"] = True
    if len(out_files) < len(all_out_files):
        previous = json.loads(record.read_text()) if record.exists() else None
        if signature != previous:
            raise ValueError(
                "Height settings changed. Choose a fresh unwrapping directory."
            )
    if height_options is not None and in_files:
        from ._height import estimate_height

        assert temporal_coherence_filename is not None
        height_prior, sensitivities = estimate_height(
            ifg_filenames,
            temporal_coherence_filename,
            height_options,
            file_date_fmt,
            mask=mask_filename,
        )
        io.write_arr(
            arr=height_prior,
            output_name=height_path,
            like_filename=ifg_filenames[0],
            units="meters",
            description="Local height prior for ambiguity selection",
            nodata=np.nan,
        )
        record.write_text(json.dumps(signature, indent=2))
    elif overwrite and height_options is None:
        record.unlink(missing_ok=True)
        height_path.unlink(missing_ok=True)

    if mask_filename:
        mask_filename = Path(mask_filename).resolve()

    if delete_intermediate:
        assert scratchdir is not None  # can't be none from the previous check
        scratch_dirs: list[Path | None] = [
            Path(scratchdir) / f"scratch-{Path(ifg_file).stem}" for ifg_file in in_files
        ]
    else:
        scratch_dirs = [Path(scratchdir) if scratchdir else None] * len(in_files)
    # This keeps it from spawning a new process for a single job.
    max_jobs = _resolve_n_parallel_jobs(unwrap_options)
    if unwrap_options.unwrap_method == UnwrapMethod.WHIRLWIND:
        _propagate_whirlwind_thread_settings(unwrap_options)

    Executor = ThreadPoolExecutor if max_jobs > 1 else DummyProcessPoolExecutor
    with Executor(max_workers=max_jobs) as exc:
        futures = [
            exc.submit(
                unwrap,
                ifg_filename=ifg_file,
                corr_filename=cor_file,
                unw_filename=out_file,
                nlooks=nlooks,
                mask_filename=mask_filename,
                similarity_filename=similarity_filename,
                unwrap_options=unwrap_options,
                unw_nodata=unw_nodata,
                ccl_nodata=ccl_nodata,
                scratchdir=cur_scratch,
                delete_scratch=delete_intermediate,
                height_correction=(
                    (height_prior, sensitivities[Path(ifg_file)])
                    if height_prior is not None
                    else None
                ),
            )
            for ifg_file, out_file, cor_file, cur_scratch in zip(
                in_files, out_files, cor_files, scratch_dirs, strict=True
            )
        ]
        for fut in tqdm(as_completed(futures)):
            # We're not passing all the unw files in, so we need to tally up below
            _unw_path, _cc_path = fut.result()

    if unwrap_options.zero_where_masked and mask_filename is not None:
        all_out_files = [
            Path(str(outf).replace(UNW_SUFFIX, UNW_SUFFIX_ZEROED))
            for outf in all_out_files
        ]
        conncomp_files = [
            Path(str(outf).replace(UNW_SUFFIX_ZEROED, CONNCOMP_SUFFIX_ZEROED))
            for outf in all_out_files
        ]
    else:
        conncomp_files = [
            Path(str(outf).replace(UNW_SUFFIX, CONNCOMP_SUFFIX))
            for outf in all_out_files
        ]
    for f in all_out_files:
        io.set_raster_units(f, "radians")
    return all_out_files, conncomp_files


def unwrap(
    ifg_filename: Filename,
    corr_filename: Filename,
    unw_filename: Filename,
    nlooks: float,
    mask_filename: Optional[Filename] = None,
    similarity_filename: Optional[Filename] = None,
    unwrap_options: UnwrapOptions = DEFAULT_OPTIONS,
    log_to_file: bool = True,
    unw_nodata: float | None = DEFAULT_UNW_NODATA,
    ccl_nodata: int | None = DEFAULT_CCL_NODATA,
    scratchdir: Optional[Filename] = None,
    delete_scratch: bool = False,
    height_correction: tuple[np.ndarray, float] | None = None,
) -> tuple[Path, Path]:
    """Unwrap a single interferogram.

    Parameters
    ----------
    ifg_filename : Filename
        Path to input interferogram.
    corr_filename : Filename
        Path to input correlation file.
    unw_filename : Filename
        Path to output unwrapped phase file.
    unwrap_options : UnwrapOptions, optional
        [`UnwrapOptions`][dolphin.workflows.config.UnwrapOptions] config object
        with parameters and settings for unwrapping.
    nlooks : float
        Effective number of looks used to form the input correlation data.
    mask_filename : Filename, optional
        Path to binary byte mask file, by default None.
        Assumes that 1s are valid pixels and 0s are invalid.
    similarity_filename : Filename, optional
        Path to phase cosine similarity file from phase linking.
    log_to_file : bool, optional
        Redirect isce3 logging output to file, by default True
    unw_nodata : float , optional.
        Requested nodata value for the unwrapped phase.
        Default = 0
    ccl_nodata : float, optional
        Requested nodata value for connected component labels.
        Default = max value of UInt16 (65535)
    scratchdir : Filename, optional
        Path to scratch directory to hold intermediate files.
        If None, uses `tophu`'s `/tmp/...` default.
    height_correction : tuple of ndarray and float, optional
        Shared spatial prior and this interferogram's sensitivity in radians
        per metre. Supplied by `run` for network-based height estimation.
    delete_scratch : bool, default = False
        After unwrapping, delete the contents inside `scratchdir`.

    Returns
    -------
    unw_path : Path
        Path to output unwrapped phase file.
    conncomp_path : Path
        Path to output connected component label file.

    """
    unwrap_method = unwrap_options.unwrap_method
    preproc_options = unwrap_options.preprocess_options
    # whirlwind applies Goldstein filtering and PS interpolation internally (fast
    # Rust). Running dolphin's slower Python pre-process on the same ifg would
    # double-apply, so for whirlwind we skip it here and route the request through
    # ww's own knobs in the dispatch below instead.
    _ww_handles_preproc = unwrap_method == UnwrapMethod.WHIRLWIND
    run_goldstein = unwrap_options.run_goldstein and not _ww_handles_preproc
    run_interpolation = unwrap_options.run_interpolation and not _ww_handles_preproc
    if scratchdir is None:
        # Let the unwrappers handle the scratch if we don't specify.
        delete_scratch = False
    else:
        Path(scratchdir).mkdir(parents=True, exist_ok=True)

    # Check for a nodata mask
    if mask_filename is None or io.get_raster_nodata(ifg_filename) is None:
        # With no marked `nodata`, just use the passed in mask
        combined_mask_file = mask_filename
    else:
        combined_mask_file = Path(ifg_filename).with_suffix(".mask.tif")
        create_combined_mask(
            mask_filename=mask_filename,
            image_filename=ifg_filename,
            output_filename=combined_mask_file,
            keep_pure_imaginary=unwrap_options.keep_pure_imaginary,
        )

    unwrapper_ifg_filename = Path(ifg_filename)
    unwrapper_unw_filename = Path(unw_filename)
    unwrapper_corr_filename = Path(corr_filename)
    name_change = "."

    # Only external preprocessing needs the original phase for ambiguity
    # transfer. Whirlwind reads the interferogram itself.
    if run_goldstein or run_interpolation:
        ifg = io.load_gdal(ifg_filename, masked=True)
    if run_goldstein:
        suf = Path(unw_filename).suffix
        if suf == ".tif":
            driver = "GTiff"
            opts = list(io.DEFAULT_TIFF_OPTIONS)
        else:
            driver = "ENVI"
            opts = list(io.DEFAULT_ENVI_OPTIONS)

        name_change = ".filt" + name_change
        # If we're running Goldstein filtering, the intermediate
        # filtered/unwrapped rasters are temporary rasters in the scratch dir.
        filt_ifg_filename = Path(scratchdir or ".") / (
            Path(ifg_filename).stem.split(".")[0] + (name_change + "int" + suf)
        )
        filt_unw_filename = Path(
            str(unw_filename).split(".")[0] + (name_change + "unw" + suf)
        )

        logger.info(f"Goldstein filtering {ifg_filename} -> {filt_ifg_filename}")
        modified_ifg = goldstein(ifg.filled(0), alpha=preproc_options.alpha)
        logger.info(f"Writing filtered output to {filt_ifg_filename}")
        io.write_arr(
            arr=modified_ifg,
            output_name=filt_ifg_filename,
            like_filename=ifg_filename,
            driver=driver,
            options=opts,
        )
        unwrapper_ifg_filename = filt_ifg_filename
        unwrapper_unw_filename = filt_unw_filename

    if run_interpolation:
        suf = Path(ifg_filename).suffix
        if suf == ".tif":
            driver = "GTiff"
            opts = list(io.DEFAULT_TIFF_OPTIONS)
        else:
            driver = "ENVI"
            opts = list(io.DEFAULT_ENVI_OPTIONS)

        pre_interp_ifg_filename = unwrapper_ifg_filename
        pre_interp_unw_filename = unwrapper_unw_filename
        name_change = ".interp" + name_change

        # temporarily storing the intermediate interpolated rasters in the scratch dir.
        interp_ifg_filename = Path(scratchdir or ".") / (
            pre_interp_ifg_filename.stem.split(".")[0] + (name_change + "int" + suf)
        )
        interp_unw_filename = Path(
            str(pre_interp_unw_filename).split(".")[0] + (name_change + "unw" + suf)
        )

        pre_interp_ifg = io.load_gdal(pre_interp_ifg_filename, masked=True).filled(0)

        corr = io.load_gdal(corr_filename, masked=True).filled(0)
        cutoff = preproc_options.interpolation_cor_threshold
        logger.info(f"Masking pixels with correlation below {cutoff}")
        coherent_pixel_mask = corr >= cutoff
        if similarity_filename and (
            sim_cutoff := preproc_options.interpolation_similarity_threshold
        ):
            logger.info(f"Masking pixels with similarity below {sim_cutoff}")
            sim = io.load_gdal(similarity_filename, masked=True).filled(0)
            coherent_pixel_mask &= sim >= sim_cutoff

        logger.info(f"Interpolating {pre_interp_ifg_filename} -> {interp_ifg_filename}")
        from dolphin.interpolation import interpolate

        modified_ifg = interpolate(
            ifg=pre_interp_ifg,
            weights=coherent_pixel_mask,
            weight_cutoff=cutoff,
            max_radius=preproc_options.max_radius,
        )
        if preproc_options.zero_correlation_where_interpolating:
            # Set the pixels we masked to have 0 correlation so SNAHPU ignores them
            masked_corr_filename = Path(scratchdir or ".") / (
                Path(corr_filename).stem.split(".")[0] + ".masked.cor.tif"
            )
            io.write_arr(
                arr=np.where(coherent_pixel_mask, corr, 0),
                output_name=masked_corr_filename,
            )
            unwrapper_corr_filename = masked_corr_filename

        logger.info(f"Writing interpolated output to {interp_ifg_filename}")
        io.write_arr(
            arr=modified_ifg,
            output_name=interp_ifg_filename,
            like_filename=ifg_filename,
            driver=driver,
            options=opts,
        )
        unwrapper_ifg_filename = interp_ifg_filename
        unwrapper_unw_filename = interp_unw_filename

    restored_on_write = False
    if unwrap_method == UnwrapMethod.SNAPHU:
        snaphu_opts = unwrap_options.snaphu_options
        # Pass everything to snaphu-py
        _, conncomp_path = unwrap_snaphu_py(
            unwrapper_ifg_filename,
            unwrapper_corr_filename,
            unwrapper_unw_filename,
            nlooks,
            ntiles=snaphu_opts.ntiles,
            tile_overlap=snaphu_opts.tile_overlap,
            mask_file=combined_mask_file,
            nproc=snaphu_opts.n_parallel_tiles,
            zero_where_masked=unwrap_options.zero_where_masked,
            unw_nodata=unw_nodata,
            ccl_nodata=ccl_nodata,
            init_method=snaphu_opts.init_method,
            cost=snaphu_opts.cost,
            single_tile_reoptimize=snaphu_opts.single_tile_reoptimize,
            scratchdir=scratchdir,
        )
    elif unwrap_method == UnwrapMethod.WHIRLWIND:
        ww_opts = unwrap_options.whirlwind_options
        if ww_opts.height_model is not None and height_correction is None:
            raise ValueError("Call unwrap.run with the full network for a height prior")
        # Route dolphin's pre-process request through ww's internal versions
        # (skipped above for whirlwind). `run_goldstein` supplies alpha from the
        # shared `preprocess_options` and takes precedence over ww's own knob.
        ww_interpolate = ww_opts.interpolate or unwrap_options.run_interpolation
        ww_goldstein_alpha = (
            preproc_options.alpha
            if unwrap_options.run_goldstein
            else ww_opts.goldstein_alpha
        )
        # The zeroed-file workflow masks a separate pair of output rasters.
        restored_on_write = (
            not (unwrap_options.zero_where_masked and combined_mask_file is not None)
            and unw_nodata is not None
            and ccl_nodata is not None
        )
        _, conncomp_path = unwrap_whirlwind(
            unwrapper_ifg_filename,
            corr_filename,
            unwrapper_unw_filename,
            nlooks,
            mask_file=combined_mask_file,
            zero_where_masked=unwrap_options.zero_where_masked,
            unw_nodata=unw_nodata,
            ccl_nodata=ccl_nodata,
            interpolate=ww_interpolate,
            interp_cutoff=ww_opts.interp_cutoff,
            interp_num_neighbors=ww_opts.interp_num_neighbors,
            interp_max_radius=ww_opts.interp_max_radius,
            interp_min_radius=ww_opts.interp_min_radius,
            interp_alpha=ww_opts.interp_alpha,
            conncomp_min_coherence=ww_opts.conncomp_min_coherence,
            conncomp_reliability=ww_opts.conncomp_reliability,
            min_size_px=ww_opts.min_size_px,
            max_ncomps=ww_opts.max_ncomps,
            bridge=ww_opts.bridge,
            connect_gaps=ww_opts.connect_gaps,
            connect_gaps_max_px=ww_opts.connect_gaps_max_px,
            goldstein_alpha=ww_goldstein_alpha,
            goldstein_psize=ww_opts.goldstein_psize,
            height_correction=height_correction,
            restore_input_mask=(
                ("complex" if unwrap_options.keep_pure_imaginary else "gdal")
                if restored_on_write
                else None
            ),
        )
    elif (unwrap_method == UnwrapMethod.ICU) or (unwrap_method == UnwrapMethod.PHASS):
        tophu_opts = unwrap_options.tophu_options
        _, conncomp_path = multiscale_unwrap(
            unwrapper_ifg_filename,
            corr_filename,
            unwrapper_unw_filename,
            tophu_opts.downsample_factor,
            ntiles=tophu_opts.ntiles,
            nlooks=nlooks,
            mask_file=combined_mask_file,
            zero_where_masked=unwrap_options.zero_where_masked,
            unw_nodata=unw_nodata,
            ccl_nodata=ccl_nodata,
            init_method=tophu_opts.init_method,
            cost=tophu_opts.cost,
            unwrap_method=unwrap_method,
            scratchdir=scratchdir,
            log_to_file=log_to_file,
        )
    else:
        # Should be unreachable.
        raise AssertionError(f"unexpected unwrap method {unwrap_method}")

    # post-processing steps go here:

    # Transfer ambiguity numbers from filtered/interpolated unwrapped interferogram
    # back to original interferogram
    if run_goldstein or run_interpolation:
        logger.info(
            "Transferring ambiguity numbers from filtered/interpolated"
            f" ifg {unwrapper_unw_filename}"
        )
        unw_arr = io.load_gdal(unwrapper_unw_filename, masked=True).filled(unw_nodata)

        final_arr = transfer_ambiguities(np.angle(ifg), unw_arr)
        final_arr[ifg.mask] = unw_nodata

        io.write_arr(
            arr=final_arr,
            output_name=unw_filename,
            like_filename=unwrapper_unw_filename,
            dtype=np.float32,
            driver=driver,
            options=opts,
        )

        # Regrow connected components after phase modification
        # TODO decide whether we want to have the
        # 'min_conncomp_frac' option in the config
        conncomp_path = grow_conncomp_snaphu(
            unw_filename=unw_filename,
            corr_filename=corr_filename,
            nlooks=nlooks,
            mask_filename=combined_mask_file,
            ccl_nodata=ccl_nodata,
            cost=unwrap_options.snaphu_options.cost,
            scratchdir=scratchdir,
        )

        # Move the intermediate ".interp" or ".goldstein" into the scratch directory
        if scratchdir is not None:
            shutil.move(unwrapper_unw_filename, scratchdir)

    if not restored_on_write:
        for output, nodata in ((unw_filename, unw_nodata), (conncomp_path, ccl_nodata)):
            logger.info(f"Setting nodata values of {output} file")
            set_nodata_values(
                filename=output,
                output_nodata=nodata,
                like_filename=ifg_filename,
                keep_pure_imaginary=unwrap_options.keep_pure_imaginary,
            )

    if delete_scratch:
        assert scratchdir is not None
        shutil.rmtree(scratchdir, ignore_errors=True)

    return Path(unw_filename), conncomp_path
