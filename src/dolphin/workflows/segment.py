"""Plan overlapping time segments and reconcile their displacement datums."""

from __future__ import annotations

import itertools
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np
import rasterio as rio
from numpy.typing import ArrayLike
from opera_utils import get_dates

from dolphin import io
from dolphin.utils import format_dates

from .config import SegmentOptions


@dataclass(frozen=True)
class SegmentInfo:
    """Acquisition indices into every stack, with an exclusive stop."""

    start: int
    stop: int
    dates: tuple[datetime, ...]

    @property
    def label(self) -> str:
        """Use indices to support multiple acquisitions on the same day."""
        return f"segment_{self.start:04d}_{self.stop:04d}"


class MergedPaths(NamedTuple):
    """Merged series and, for each join, how well a single offset aligned it."""

    timeseries: list[Path]
    tie_counts: list[Path]
    residuals: list[Path]


class MergedUncertainty(NamedTuple):
    """Aligned histories, local covariance factors and median stability."""

    timeseries: np.ndarray
    factor: np.ndarray
    median_margin: np.ndarray


def plan_segments(
    dates: Sequence[datetime], options: SegmentOptions | None
) -> list[SegmentInfo]:
    """Plan consecutive overlapping segments on a strictly ordered time axis.

    Day windows include their end date. Keep at least one tie acquisition
    across irregular sampling and require each segment to add a new date.
    """
    if len(dates) < 2 or any(a >= b for a, b in itertools.pairwise(dates)):
        raise ValueError("Need at least two strictly increasing, unique acquisitions")
    if options is None:
        return [SegmentInfo(0, len(dates), tuple(dates))]

    segments: list[SegmentInfo] = []
    start = 0
    while True:
        if options.segment_size is not None:
            stop = min(start + options.segment_size, len(dates))
        else:
            span = timedelta(days=options.segment_days)
            stop = bisect_right(dates, dates[start] + span)
            if segments and stop <= segments[-1].stop:
                # A large gap can consume the entire target overlap.
                start = segments[-1].stop - 1
                stop = bisect_right(dates, dates[start] + span)
            if stop <= start + 1:
                raise ValueError(f"Gap after {dates[start]} exceeds segment_days")
        segments.append(SegmentInfo(start, stop, tuple(dates[start:stop])))
        if stop == len(dates):
            return segments
        if options.overlap_size is not None:
            start = stop - options.overlap_size
        else:
            cutoff = dates[stop - 1] - timedelta(days=options.overlap_days)
            start = bisect_left(dates, cutoff, lo=start + 1, hi=stop)


def _blend_weight(
    counts: np.ndarray, index: int, overlap: int, method: str
) -> np.ndarray | float:
    if method == "mean":
        return 1.0 / (1 + counts)
    return (index + 1) / (overlap + 1)


def _merge_block(
    merged: np.ndarray,
    counts: np.ndarray,
    segment: SegmentInfo,
    data: np.ndarray,
    overlap: int,
    method: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Align a segment with the global series, then blend finite observations.

    For a join, return the number of finite ties per pixel and the largest
    absolute deviation of any tie from the fitted offset. A deviation near a
    phase cycle means the two segments unwrapped a shared date differently.
    """
    target = merged[segment.start : segment.stop]
    n = counts[segment.start : segment.stop]
    # The first date has no file. Its local displacement is exactly zero
    # wherever this pixel has at least one valid observation in the segment.
    local_ref = np.where(np.any(np.isfinite(data), axis=0), 0.0, np.nan)
    if not overlap:
        target[0] = local_ref
        target[1:] = data
        n[:] = np.isfinite(target)
        return None

    # Use the *already aligned* history, so offsets accumulate through all
    # earlier segments. With no tie at a pixel its new dates stay missing.
    diff = target[:overlap].copy()
    diff[0] -= local_ref
    diff[1:] -= data[: overlap - 1]
    ties = np.ma.masked_invalid(diff)
    offset = np.ma.median(ties, axis=0).filled(np.nan)
    residual = np.abs(ties - offset).max(axis=0).filled(np.nan)
    data += offset
    for idx in range(overlap):
        new = offset if idx == 0 else data[idx - 1]
        valid = np.isfinite(new)
        weight = _blend_weight(n[idx], idx, overlap, method)
        old = target[idx]
        blend = np.where(n[idx] == 0, new, old + weight * (new - old))
        old[valid] = blend[valid]
        n[idx] += valid

    target[overlap:] = data[overlap - 1 :]
    n[overlap:] = np.isfinite(target[overlap:])
    return ties.count(axis=0), residual


def _median_response(
    ties: np.ndarray, directions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate a median where the membership of its middle set is fixed."""
    n = ties.shape[-1]
    order = np.argsort(ties, axis=-1)
    lo, hi = (n - 1) // 2, n // 2 + 1
    middle = order[:, lo:hi]
    selected = np.take_along_axis(directions, middle[..., None], axis=1)
    derivative = selected.mean(axis=1)
    margin = np.full(len(ties), np.inf)
    if n <= 2:
        return derivative, margin  # one tie or an ordinary average

    # A permutation within the middle pair does not change an even median.
    # Check each selected-versus-unselected comparison using the estimated
    # spread of the *difference*, including its shared error.
    outer = np.concatenate([order[:, :lo], order[:, hi:]], axis=1)
    offset = np.take_along_axis(ties, outer, axis=1)
    other = np.take_along_axis(directions, outer[..., None], axis=1)
    for j in range(hi - lo):
        gap = np.abs(offset - np.take_along_axis(ties, middle[:, j : j + 1], axis=1))
        sd = np.linalg.norm(other - selected[:, j : j + 1], axis=-1)
        separation = np.divide(gap, sd, out=np.full_like(gap, np.inf), where=sd > 0)
        separation[gap == 0] = 0
        margin = np.minimum(margin, separation.min(axis=1))
    derivative[margin == 0] = np.nan
    return derivative, margin


def merge_segment_factors(
    segments: Sequence[SegmentInfo],
    timeseries: Sequence[ArrayLike],
    factors: Sequence[ArrayLike],
    merge_method: str = "linear_blend",
) -> MergedUncertainty:
    """Propagate common perturbations through the median offsets and blends.

    Parameters
    ----------
    segments : sequence of SegmentInfo
        Plan from `plan_segments`, in acquisition order.
    timeseries : sequence of array_like
        Complete, unwrapped histories shaped (..., dates_in_segment),
        including the initial zero. Use the same spatial reference throughout.
    factors : sequence of array_like
        Covariance factors in the same units, shaped (..., dates_in_segment,
        directions), with the initial row zero. Each column must perturb the
        same physical samples in every segment. For spatial block scores use
        a common native footprint, partition, support and finite-block scaling.
        Arbitrary square roots of marginal covariances do not encode this.
    merge_method : str
        "linear_blend" or "mean", as in merge_timeseries.

    Returns
    -------
    MergedUncertainty
        History and factor including the first zero. The last axis of
        median_margin lists the smallest separation between a selected and an
        unselected overlap difference per join, in estimated standard deviations.
        Infinity means there is no competing tie or no differential error.
        An exact tie across the selection boundary yields an undefined derivative.

    Notes
    -----
    This is a local sensitivity at the observed median ordering. A small
    margin warns that sampling can change that ordering. When the true
    overlap offsets coincide, the population median is generally nonsmooth.
    Use perturbation reruns to assess that case. The derivative assumes
    fixed unwrapping, inversion, reference and support, with no missing dates.

    """
    if not segments or merge_method not in ("linear_blend", "mean"):
        raise ValueError("Expected a nonempty plan and a known merge_method")
    if len(segments) != len(timeseries) or len(segments) != len(factors):
        raise ValueError("Need one history and factor per segment")
    shape = np.shape(timeseries[0])[:-1]
    if np.ndim(factors[0]) != len(shape) + 2:
        raise ValueError("Expected a factor with dates and directions")
    groups = np.shape(factors[0])[-1]
    size = segments[-1].stop
    pixels = int(np.prod(shape))
    if groups < 1 or pixels < 1 or size < 2:
        raise ValueError("Empty segment inputs")
    history = np.full((size, pixels), np.nan)
    counts = np.zeros(history.shape, dtype=np.uint32)
    result = np.zeros((pixels, size, groups))
    margins = np.empty((pixels, len(segments) - 1))
    dates: list[datetime] = []
    for i, seg in enumerate(segments):
        n = seg.stop - seg.start
        overlap = len(dates) - seg.start
        if (
            len(seg.dates) != n
            or n < 2
            or seg.stop > size
            or (i == 0 and seg.start != 0)
            or (
                i > 0
                and not (segments[i - 1].start < seg.start < len(dates) < seg.stop)
            )
            or tuple(dates[seg.start :]) != seg.dates[:overlap]
            or any(a >= b for a, b in itertools.pairwise(seg.dates))
        ):
            raise ValueError("Segments must overlap on the same increasing time axis")
        dates.extend(seg.dates[overlap:])
        series, factor = np.asarray(timeseries[i]), np.asarray(factors[i])
        if (
            series.shape != (*shape, n)
            or factor.shape != (*shape, n, groups)
            or np.iscomplexobj(series)
            or np.iscomplexobj(factor)
            or not np.isfinite(series).all()
            or not np.isfinite(factor).all()
            or np.any(series[..., 0] != 0)
            or np.any(factor[..., 0, :] != 0)
        ):
            raise ValueError("Expected complete, aligned, zero-referenced inputs")
        data = series.astype(float).reshape(pixels, n)
        local = factor.astype(float).reshape(pixels, n, groups)
        target = result[:, seg.start : seg.stop]
        if overlap:
            ties = history[seg.start : seg.start + overlap].T - data[:, :overlap]
            diff = target[:, :overlap] - local[:, :overlap]
            offset, margins[:, i - 1] = _median_response(ties, diff)
            local += offset[:, None, :]
            for j in range(overlap):
                w = _blend_weight(
                    counts[seg.start + j, :, None], j, overlap, merge_method
                )
                target[:, j] += w * (local[:, j] - target[:, j])
        target[:, overlap:] = local[:, overlap:]
        _merge_block(history, counts, seg, data[:, 1:].T, overlap, merge_method)
    return MergedUncertainty(
        history.T.reshape(*shape, size),
        result.reshape(*shape, size, groups),
        margins.reshape(*shape, len(segments) - 1),
    )


def check_grid(paths: Sequence[Path]) -> None:
    """Require identical grids and units before differencing rasters."""
    with rio.open(paths[0]) as first:
        for path in paths[1:]:
            with rio.open(path) as src:
                if (
                    src.shape != first.shape
                    or src.transform != first.transform
                    or src.crs != first.crs
                    or src.units != first.units
                ):
                    raise ValueError(
                        f"Inconsistent grid or units: {path} vs {paths[0]}"
                    )


def merge_timeseries(
    segment_ts_paths: Sequence[Sequence[Path]],
    segments: Sequence[SegmentInfo],
    output_dir: Path,
    merge_method: str = "linear_blend",
    file_date_fmt: str = "%Y%m%d",
    block_shape: tuple[int, int] = (256, 256),
) -> MergedPaths:
    """Merge local first-date-referenced time series on one spatial grid.

    Inputs must share a spatial reference. Estimate the temporal offset per
    pixel by the median of all finite overlap differences. Feather duplicate
    estimates in acquisition order, falling back to a sole valid estimate.
    For each join, write the tie count and the largest tie residual to
    `output_dir / "joins"`.
    """
    if merge_method not in ("mean", "linear_blend"):
        raise ValueError(f"Unknown merge method {merge_method}")
    dates: list[datetime] = []
    ordered = []
    for seg, paths in zip(segments, segment_ts_paths, strict=True):
        overlap = len(dates) - seg.start
        if (dates and overlap < 1) or tuple(dates[seg.start :]) != seg.dates[:overlap]:
            raise ValueError("Segments must overlap on the same time axis")
        dates.extend(seg.dates[overlap:])
        by_date = {}
        for path in paths:
            pair = get_dates(path, fmt=file_date_fmt)
            if len(pair) != 2 or pair[0] != seg.dates[0] or pair[1] in by_date:
                raise ValueError(f"Unexpected or duplicate time series file: {path}")
            by_date[pair[1]] = path
        if sorted(by_date) != list(seg.dates[1:]):
            raise ValueError(f"Incomplete or unexpected dates in {seg.label}")
        ordered.append([by_date[d] for d in seg.dates[1:]])

    check_grid([p for group in ordered for p in group])
    template = ordered[0][0]
    width, height = io.get_raster_xysize(template)
    units = io.get_raster_units(template)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for date in dates[1:]:
        name = format_dates(dates[0], date, fmt=file_date_fmt)
        path = output_dir / f"{name}.tif"
        io.write_arr(
            arr=None,
            output_name=path,
            like_filename=template,
            dtype=np.float32,
            units=units,
            nodata=np.nan,
        )
        outputs.append(path)

    tie_paths, residual_paths = [], []
    for seg in segments[1:]:
        join_dir = output_dir / "joins"
        join_dir.mkdir(exist_ok=True)
        tie_paths.append(join_dir / f"{seg.label}_tie_count.tif")
        residual_paths.append(join_dir / f"{seg.label}_residual.tif")
        io.write_arr(
            arr=None,
            output_name=tie_paths[-1],
            like_filename=template,
            dtype=np.uint16,
            nodata=65535,
        )
        io.write_arr(
            arr=None,
            output_name=residual_paths[-1],
            like_filename=template,
            dtype=np.float32,
            units=units,
            nodata=np.nan,
        )

    for rows, cols in io.iter_blocks((height, width), block_shape):
        shape = (len(dates), rows.stop - rows.start, cols.stop - cols.start)
        merged = np.full(shape, np.nan, dtype=np.float32)
        counts = np.zeros(shape, dtype=np.uint32)
        stop = 0
        join = 0
        for seg, files in zip(segments, ordered, strict=True):
            data = np.stack(
                [
                    np.ma.filled(
                        io.load_gdal(p, rows=rows, cols=cols, masked=True), np.nan
                    )
                    for p in files
                ]
            )
            diagnostics = _merge_block(
                merged, counts, seg, data, stop - seg.start, merge_method
            )
            if diagnostics is not None:
                n_ties, residual = diagnostics
                io.write_block(
                    n_ties.astype(np.uint16), tie_paths[join], rows.start, cols.start
                )
                io.write_block(residual, residual_paths[join], rows.start, cols.start)
                join += 1
            stop = seg.stop
        for path, arr in zip(outputs, merged[1:], strict=True):
            io.write_block(arr, path, rows.start, cols.start)
    return MergedPaths(outputs, tie_paths, residual_paths)
