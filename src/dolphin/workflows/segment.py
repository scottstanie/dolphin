"""Divide a stack into overlapping time segments and merge their time series."""

from __future__ import annotations

import itertools
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, NamedTuple, Sequence

import numpy as np
import rasterio as rio
from numpy.typing import NDArray
from opera_utils import get_dates

from dolphin import io
from dolphin.utils import format_dates

from .config import SegmentOptions

__all__ = [
    "MergedPaths",
    "SegmentInfo",
    "merge_timeseries",
    "plan_segments",
]

JOIN_DIRNAME = "joins"
# 0 is a valid tie count: the two segments share no finite value at the pixel.
TIE_COUNT_NODATA = 65535


@dataclass(frozen=True)
class SegmentInfo:
    """Consecutive acquisitions of a stack that are processed together.

    Attributes
    ----------
    start : int
        Index into the acquisitions of the stack of the first acquisition.
    stop : int
        Index of the last acquisition plus one.
    dates : tuple[datetime, ...]
        Dates of the acquisitions `start` to `stop - 1`.

    """

    start: int
    stop: int
    dates: tuple[datetime, ...]

    @property
    def label(self) -> str:
        """Name of the segment, made from `start` and `stop`.

        The name has indices and not dates, so that the names of two segments
        which start on the same day are different.
        """
        return f"segment_{self.start:04d}_{self.stop:04d}"


class MergedPaths(NamedTuple):
    """Rasters that `merge_timeseries` writes.

    Attributes
    ----------
    timeseries : list[Path]
        One raster for each date after the first date of the first segment.
    tie_counts : list[Path]
        One raster for each segment after the first segment.
    residuals : list[Path]
        One raster for each segment after the first segment.

    """

    timeseries: list[Path]
    tie_counts: list[Path]
    residuals: list[Path]


def plan_segments(
    dates: Sequence[datetime], options: SegmentOptions | None
) -> list[SegmentInfo]:
    """Divide the acquisition dates into consecutive, overlapping segments.

    Two consecutive segments share one or more dates. Each segment has one or
    more dates that are not in the segment before it.

    If `options` gives the size in acquisitions, each segment has
    `options.segment_size` dates and shares `options.overlap_size` dates with
    the segment before it. The last segment can have fewer dates.

    If `options` gives the size in days, the time between the first date and
    the last date of a segment is not more than `options.segment_days`. The
    next segment starts at the first date that is not more than
    `options.overlap_days` before the last date of the segment. If a segment
    from that start has no new date, the next segment starts at the last date
    of the segment.

    Parameters
    ----------
    dates : Sequence[datetime]
        Acquisition dates of the stack, in increasing order.
    options : SegmentOptions, optional
        Size and overlap of the segments.
        If None, all dates are in one segment.

    Returns
    -------
    list[SegmentInfo]
        Segments in time order.

    Raises
    ------
    ValueError
        If `dates` has less than two dates, or is not strictly increasing.
        If the time between two consecutive dates is more than
        `options.segment_days`.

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
            assert options.segment_days is not None
            span = timedelta(days=options.segment_days)
            stop = bisect_right(dates, dates[start] + span)
            if segments and stop <= segments[-1].stop:
                # A segment from this start adds no date, because the gap
                # after the last date is too long. Start at the last date,
                # which gives the longest time for new dates.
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
            assert options.overlap_days is not None
            cutoff = dates[stop - 1] - timedelta(days=options.overlap_days)
            start = bisect_left(dates, cutoff, lo=start + 1, hi=stop)


def merge_timeseries(
    segment_ts_paths: Sequence[Sequence[Path]],
    segments: Sequence[SegmentInfo],
    output_dir: Path,
    merge_method: Literal["linear_blend", "mean"] = "linear_blend",
    file_date_fmt: str = "%Y%m%d",
    block_shape: tuple[int, int] = (256, 256),
) -> MergedPaths:
    """Merge the time series of overlapping segments into one time series.

    Each input raster is the displacement of one date of a segment with
    respect to the first date of that segment. All input rasters must have
    the same grid, the same units and the same spatial reference. The merged
    rasters are the displacement with respect to the first date of the first
    segment.

    The function processes the segments in time order. For each pixel of a
    segment after the first segment:

    1. At each shared date, a tie is the merged value minus the value of the
       segment. Only finite values give a tie.
    2. The offset of the segment is the median of the ties. The function adds
       the offset to all values of the segment.
    3. At each shared date, the result is a weighted mean of the merged value
       and the value of the segment (see `merge_method`). If only one of the
       two is finite, the result is that value.
    4. If the pixel has no tie, the dates that the segment adds are NaN.

    Parameters
    ----------
    segment_ts_paths : Sequence[Sequence[Path]]
        For each segment, the time series rasters of the segment.
        The name of each raster has the first date of the segment and then the
        date of the raster. The order of the rasters of one segment has no
        effect.
    segments : Sequence[SegmentInfo]
        Segments in time order, from `plan_segments`.
    output_dir : Path
        Directory for the merged rasters.
    merge_method : {"linear_blend", "mean"}
        Weights at a shared date.
        "linear_blend": the weight of the segment increases linearly through
        the shared dates, from `1 / (n + 1)` to `n / (n + 1)` for `n` shared
        dates.
        "mean": all segments that have the date have equal weight.
    file_date_fmt : str
        Format of the dates in the file names.
    block_shape : tuple[int, int]
        Size (rows, columns) of the blocks to load at one time.

    Returns
    -------
    MergedPaths
        `timeseries`: `<output_dir>/<first date>_<date>.tif` for each date
        after the first date. float32, nodata NaN, units of the inputs.
        `tie_counts`: `<output_dir>/joins/<segment label>_tie_count.tif` for
        each segment after the first. uint16, nodata 65535. Number of ties.
        `residuals`: `<output_dir>/joins/<segment label>_residual.tif` for
        each segment after the first. float32, nodata NaN, units of the inputs.
        Largest absolute difference between a tie and the offset. NaN where
        the pixel has no tie. A residual of one half of a phase cycle or more
        shows that the two segments have different unwrapping results at a
        shared date.

    Raises
    ------
    ValueError
        If two consecutive segments do not share a date.
        If the rasters of a segment do not have the dates of the segment.
        If the rasters do not have the same grid and units.

    """
    if merge_method not in ("linear_blend", "mean"):
        raise ValueError(f"Unknown merge method {merge_method}")

    dates: list[datetime] = []
    ordered: list[list[Path]] = []
    for seg, paths in zip(segments, segment_ts_paths, strict=True):
        overlap = len(dates) - seg.start
        if (dates and overlap < 1) or tuple(dates[seg.start :]) != seg.dates[:overlap]:
            raise ValueError("Segments must overlap on the same time axis")
        dates.extend(seg.dates[overlap:])
        ordered.append(_sort_by_date(paths, seg, file_date_fmt))

    _check_grid([p for group in ordered for p in group])
    template = ordered[0][0]
    width, height = io.get_raster_xysize(template)
    units = io.get_raster_units(template)
    output_dir.mkdir(parents=True, exist_ok=True)

    def create(path: Path, dtype: type, nodata: float, units: str | None) -> Path:
        io.write_arr(
            arr=None,
            output_name=path,
            like_filename=template,
            dtype=dtype,
            units=units,
            nodata=nodata,
        )
        return path

    outputs = []
    for date in dates[1:]:
        name = format_dates(dates[0], date, fmt=file_date_fmt)
        outputs.append(create(output_dir / f"{name}.tif", np.float32, np.nan, units))

    join_dir = output_dir / JOIN_DIRNAME
    tie_paths, residual_paths = [], []
    for seg in segments[1:]:
        join_dir.mkdir(exist_ok=True)
        tie_path = join_dir / f"{seg.label}_tie_count.tif"
        tie_paths.append(create(tie_path, np.uint16, TIE_COUNT_NODATA, None))
        residual_path = join_dir / f"{seg.label}_residual.tif"
        residual_paths.append(create(residual_path, np.float32, np.nan, units))

    for rows, cols in io.iter_blocks((height, width), block_shape):
        shape = (len(dates), rows.stop - rows.start, cols.stop - cols.start)
        merged = np.full(shape, np.nan, dtype=np.float32)
        counts = np.zeros(shape, dtype=np.uint32)
        _start_block(merged, counts, segments[0], _load(ordered[0], rows, cols))
        joins = zip(segments[1:], ordered[1:], tie_paths, residual_paths, strict=True)
        n_merged = segments[0].stop
        for seg, files, tie_path, residual_path in joins:
            tie_count, residual = _join_block(
                merged,
                counts,
                seg,
                _load(files, rows, cols),
                overlap=n_merged - seg.start,
                merge_method=merge_method,
            )
            io.write_block(
                tie_count.astype(np.uint16), tie_path, rows.start, cols.start
            )
            io.write_block(residual, residual_path, rows.start, cols.start)
            n_merged = seg.stop
        for path, arr in zip(outputs, merged[1:], strict=True):
            io.write_block(arr, path, rows.start, cols.start)

    return MergedPaths(outputs, tie_paths, residual_paths)


def _sort_by_date(
    paths: Sequence[Path], segment: SegmentInfo, file_date_fmt: str
) -> list[Path]:
    """Order the time series rasters of one segment by date."""
    by_date: dict[datetime, Path] = {}
    for path in paths:
        pair = get_dates(path, fmt=file_date_fmt)
        if len(pair) != 2 or pair[0] != segment.dates[0] or pair[1] in by_date:
            raise ValueError(f"Unexpected or duplicate time series file: {path}")
        by_date[pair[1]] = path
    if sorted(by_date) != list(segment.dates[1:]):
        raise ValueError(f"Incomplete or unexpected dates in {segment.label}")
    return [by_date[d] for d in segment.dates[1:]]


def _check_grid(paths: Sequence[Path]) -> None:
    """Raise an error if the rasters do not have the same grid and units."""
    with rio.open(paths[0]) as first:
        for path in paths[1:]:
            with rio.open(path) as src:
                if (
                    src.shape != first.shape
                    or src.transform != first.transform
                    or src.crs != first.crs
                    or src.units != first.units
                ):
                    msg = f"Inconsistent grid or units: {path} vs {paths[0]}"
                    raise ValueError(msg)


def _load(paths: Sequence[Path], rows: slice, cols: slice) -> NDArray[np.float32]:
    """Load one block of each raster, with NaN at the nodata pixels."""
    return np.stack(
        [
            np.ma.filled(io.load_gdal(p, rows=rows, cols=cols, masked=True), np.nan)
            for p in paths
        ]
    )


def _local_reference(data: NDArray[np.float32]) -> NDArray[np.float32]:
    """Get the displacement at the first date of a segment.

    No raster has the first date. Its displacement is zero at each pixel that
    has a finite value at one or more other dates of the segment.
    """
    return np.where(np.any(np.isfinite(data), axis=0), 0.0, np.nan)


def _start_block(
    merged: NDArray[np.float32],
    counts: NDArray[np.uint32],
    segment: SegmentInfo,
    data: NDArray[np.float32],
) -> None:
    """Copy the first segment into the merged time series."""
    target = merged[segment.start : segment.stop]
    target[0] = _local_reference(data)
    target[1:] = data
    counts[segment.start : segment.stop] = np.isfinite(target)


def _join_block(
    merged: NDArray[np.float32],
    counts: NDArray[np.uint32],
    segment: SegmentInfo,
    data: NDArray[np.float32],
    overlap: int,
    merge_method: str,
) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
    """Add one segment to the merged time series of one block.

    Parameters
    ----------
    merged : NDArray[np.float32]
        Merged time series, shape (dates of the stack, rows, columns).
        The function changes the dates of `segment` in place.
    counts : NDArray[np.uint32]
        Number of segments that gave a finite value to `merged`, same shape.
        The function changes the dates of `segment` in place.
    segment : SegmentInfo
        Segment to add.
    data : NDArray[np.float32]
        Time series of the segment, shape (dates of the segment - 1, rows,
        columns). The function changes it in place.
    overlap : int
        Number of dates of `segment` that `merged` has from earlier segments.
    merge_method : str
        "linear_blend" or "mean".

    Returns
    -------
    tie_count : NDArray[np.intp]
        Number of ties at each pixel.
    residual : NDArray[np.float32]
        Largest absolute difference between a tie and the offset.

    """
    target = merged[segment.start : segment.stop]
    n = counts[segment.start : segment.stop]

    # The ties use the merged values, which have the offsets of all earlier
    # segments. The offsets thus add up from the first segment.
    diff = target[:overlap].copy()
    diff[0] -= _local_reference(data)
    diff[1:] -= data[: overlap - 1]
    ties = np.ma.masked_invalid(diff)
    offset = np.ma.median(ties, axis=0).filled(np.nan)
    residual = np.abs(ties - offset).max(axis=0).filled(np.nan)

    data += offset
    for idx in range(overlap):
        new = offset if idx == 0 else data[idx - 1]
        valid = np.isfinite(new)
        if merge_method == "mean":
            weight = 1.0 / (1 + n[idx])
        else:
            weight = (idx + 1) / (overlap + 1)
        old = target[idx]
        blend = np.where(n[idx] == 0, new, old + weight * (new - old))
        old[valid] = blend[valid]
        n[idx] += valid

    target[overlap:] = data[overlap - 1 :]
    n[overlap:] = np.isfinite(target[overlap:])
    return ties.count(axis=0), residual.astype(np.float32)
