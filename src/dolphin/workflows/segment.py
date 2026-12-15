"""Plan overlapping time segments and reconcile their displacement datums."""

from __future__ import annotations

import itertools
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio as rio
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


def _merge_block(
    merged: np.ndarray,
    counts: np.ndarray,
    segment: SegmentInfo,
    data: np.ndarray,
    overlap: int,
    method: str,
) -> None:
    """Align a segment with the global series, then blend finite observations."""
    target = merged[segment.start : segment.stop]
    n = counts[segment.start : segment.stop]
    # The first date has no file. Its local displacement is exactly zero
    # wherever this pixel has at least one valid observation in the segment.
    local_ref = np.where(np.any(np.isfinite(data), axis=0), 0.0, np.nan)
    if not overlap:
        target[0] = local_ref
        target[1:] = data
        n[:] = np.isfinite(target)
        return

    # Use the *already aligned* history, so offsets accumulate through all
    # earlier segments. With no tie at a pixel its new dates stay missing.
    diff = target[:overlap].copy()
    diff[0] -= local_ref
    diff[1:] -= data[: overlap - 1]
    offset = np.ma.median(np.ma.masked_invalid(diff), axis=0).filled(np.nan)
    data += offset
    for idx in range(overlap):
        new = offset if idx == 0 else data[idx - 1]
        valid = np.isfinite(new)
        weight = 1.0 / (1 + n[idx]) if method == "mean" else (idx + 1) / (overlap + 1)
        old = target[idx]
        blend = np.where(n[idx] == 0, new, old + weight * (new - old))
        old[valid] = blend[valid]
        n[idx] += valid

    target[overlap:] = data[overlap - 1 :]
    n[overlap:] = np.isfinite(target[overlap:])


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
) -> list[Path]:
    """Merge local first-date-referenced time series on one spatial grid.

    Inputs must share a spatial reference. Estimate the temporal offset per
    pixel by the median of all finite overlap differences. Feather duplicate
    estimates in acquisition order, falling back to a sole valid estimate.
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

    for rows, cols in io.iter_blocks((height, width), block_shape):
        shape = (len(dates), rows.stop - rows.start, cols.stop - cols.start)
        merged = np.full(shape, np.nan, dtype=np.float32)
        counts = np.zeros(shape, dtype=np.uint32)
        stop = 0
        for seg, files in zip(segments, ordered, strict=True):
            data = np.stack(
                [
                    np.ma.filled(
                        io.load_gdal(p, rows=rows, cols=cols, masked=True), np.nan
                    )
                    for p in files
                ]
            )
            _merge_block(merged, counts, seg, data, stop - seg.start, merge_method)
            stop = seg.stop
        for path, arr in zip(outputs, merged[1:], strict=True):
            io.write_block(arr, path, rows.start, cols.start)
    return outputs
