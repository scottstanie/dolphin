"""Estimate a height for each pixel from wrapped repeat-pass interferograms.

The phase of a height error in an interferogram is the height multiplied by a
coefficient in radians per meter. The coefficient is proportional to the
perpendicular baseline of the interferogram. A height step between adjacent
pixels can add several cycles of phase, which a spatial unwrapper cannot follow.

Interferograms with almost equal temporal baselines (lags) make a lag group. A
constant velocity adds the same phase to each interferogram of a lag group. The
length of the sum of the phasors of a lag group does not change when all the
phasors rotate by the same angle. The search finds the height that gives the
longest sums after removal of the height phase, so it does not need the
velocity.

The height is only an aid for the selection of 2 pi ambiguities. It is relative
to a moving local reference and has no vertical datum.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
from opera_utils import get_dates
from scipy.ndimage import gaussian_filter, uniform_filter

from dolphin import io
from dolphin._types import Filename
from dolphin.workflows import WhirlwindHeightOptions

logger = logging.getLogger("dolphin")

__all__ = ["estimate_height"]

# --- Network ------------------------------------------------------------------

# Smallest number of acquisition dates. Empirical.
MIN_DATES = 8

# Largest range of lags, in seconds, in one lag group. Orbit drift changes the
# lags of one repeat interval by seconds. The lags of different repeat
# intervals differ by one repeat cycle or more, which is much longer than half
# an hour. Change this value only if the lags of one repeat interval have a
# larger range.
LAG_GROUP_TOLERANCE_S = 1800.0

# Smallest number of interferograms in a lag group. The search removes one
# unknown phase from each lag group, so n interferograms give n - 1 phase
# differences that constrain the height. Empirical.
MIN_IFGS_PER_LAG_GROUP = 4

# Smallest total number of interferograms in the kept lag groups. It is the
# number of nearest-neighbor interferograms of `MIN_DATES` dates. Empirical.
MIN_IFGS = 7

# --- Height search --------------------------------------------------------------
#
# The search constants are differential phases in radians. The differential
# phase of a height offset is the offset multiplied by the largest range of
# coefficients in one lag group. It is the angle between the two phasors of
# that group which rotate most differently for the height offset.

# Smallest differential phase at the search limit. Two phasors cancel at a
# differential phase of pi, which is the first null of their sum. A narrower
# search cannot contain the main lobe of the score, so the height is not
# identifiable.
MIN_SEARCH_PHASE = np.pi

# Largest differential phase between adjacent trial heights. The main lobe of
# the score is at least 2 pi wide, so it contains at least eight trial heights.
# That is sufficient for the parabolic refinement of the peak.
GRID_PHASE_STEP = 0.75

# Largest number of trial heights on each side of zero. This limits the run
# time and the memory of the search.
MAX_GRID_STEPS = 2048

# The score array has one row for each trial height and one column for each
# pixel of a batch. These two limits keep it small (2**21 float32 values use
# 8 MiB).
MAX_BATCH_PIXELS = 8192
MAX_SCORE_ELEMENTS = 2**21

# Trial heights nearer to the peak than this differential phase are part of the
# main lobe. They are not aliases. In the lag group with the largest range of
# coefficients, the first null is at pi for two interferograms. It approaches
# 2 pi for many interferograms with evenly spaced coefficients. The value
# between the two is empirical.
ALIAS_EXCLUSION_PHASE = 1.75 * np.pi

# Smallest difference between the coherence at the peak and the coherence of
# the best alias. A smaller difference means that the peak can be an alias,
# which is wrong by one or more cycles. Empirical.
MIN_ALIAS_MARGIN = 0.06

# --- Local reference ------------------------------------------------------------

# Range of temporal coherence above `min_temporal_coherence` in which the
# weight of a pixel in the local reference increases linearly from 0 to 1.
# Empirical.
COHERENCE_WEIGHT_RAMP = 0.35

# --- Spatial checks and fill ------------------------------------------------------

# Smallest number of pixels in a 3 x 3 neighborhood, center included, with
# heights that agree with the center. The pixel at the corner of a square step
# has three adjacent pixels on its side of the step, so four keeps the step
# corner. A median filter needs five and removes the corner.
MIN_AGREEING_PIXELS = 4

# Side, in pixels, of the square window that votes on the sign of heights
# larger than one fringe. Empirical.
VOTE_WINDOW_PX = 31

# Smallest mean vote in the window for a height larger than one fringe. A
# supported pixel with a height larger than one fringe votes +1 or -1, the sign
# of its height. All other pixels vote 0. Empirical.
MIN_VOTE_FRACTION = 0.25

# Standard deviations, in pixels, of the Gaussian kernels that fill unsupported
# pixels. The order is from small to large, so a pixel gets its height from the
# nearest supported pixels. The largest value sets the largest hole that the
# fill can close. Empirical.
FILL_SCALES_PX = (1.0, 2.5, 6.0, 12.0)

# Smallest Gaussian-weighted fraction of supported pixels around an unsupported
# pixel for a fill. At a straight edge of a supported area, the fill extends
# approximately 1.1 standard deviations. Empirical.
MIN_FILL_WEIGHT = 0.13


def _network(
    files: Sequence[Filename], options: WhirlwindHeightOptions, date_format: str
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Get the coefficient of each interferogram and the lag groups.

    Returns
    -------
    coef : np.ndarray
        Phase of each interferogram in radians per meter of height.
    groups : list[np.ndarray]
        Indices into `files` of the interferograms of each kept lag group.

    Raises
    ------
    ValueError
        If a file name does not contain a reference date before a secondary
        date, if a date has no value in `options.phase_per_meter`, or if the
        network has too few dates or too few interferograms with equal lags.

    """
    coef = np.empty(len(files))
    lags = np.empty(len(files))
    dates = set()
    phase = options.phase_per_meter
    for k, path in enumerate(files):
        times = get_dates(Path(path).name, fmt=date_format)
        if len(times) != 2 or times[0] >= times[1]:
            raise ValueError(f"Expected a chronological date pair in {path}")
        dates.update(times)
        ref, sec = (t.strftime(date_format) for t in times)
        if ref not in phase or sec not in phase:
            raise ValueError(f"`phase_per_meter` has no value for {ref} or {sec}")
        coef[k] = phase[ref] - phase[sec]
        lags[k] = (times[1] - times[0]).total_seconds()

    if len(dates) < MIN_DATES:
        raise ValueError(
            f"The height model needs at least {MIN_DATES} dates, found {len(dates)}"
        )
    groups: list[list[int]] = []
    for index in np.argsort(lags):
        if not groups or lags[index] - lags[groups[-1][0]] > LAG_GROUP_TOLERANCE_S:
            groups.append([])
        groups[-1].append(int(index))
    keep = [np.array(g) for g in groups if len(g) >= MIN_IFGS_PER_LAG_GROUP]
    if not keep or sum(map(len, keep)) < MIN_IFGS:
        raise ValueError(
            "The height model needs interferograms with equal lags: at least"
            f" {MIN_IFGS_PER_LAG_GROUP} in one lag group and {MIN_IFGS} in total"
        )
    return coef, keep


def _search(
    phasors: np.ndarray,
    coef: np.ndarray,
    groups: list[np.ndarray],
    options: WhirlwindHeightOptions,
) -> tuple[np.ndarray, np.ndarray]:
    """Search for the height of each pixel that gives the longest phasor sums.

    The score of a trial height is the sum, over the lag groups, of the squared
    length of the phasor sum of the group divided by the number of phasors in
    the group, all divided by the total number of phasors. The score is 1 when
    the trial height removes all phase differences in each lag group. Its
    square root is the coherence that `options.min_coherence` limits.

    Parameters
    ----------
    phasors : np.ndarray
        Unit phasors with shape (interferograms, pixels).
    coef : np.ndarray
        Phase of each interferogram in radians per meter of height.
    groups : list[np.ndarray]
        Row indices of `phasors` for each lag group.
    options : WhirlwindHeightOptions
        Search limit and coherence threshold.

    Returns
    -------
    height : np.ndarray
        Height at the peak of the score for each pixel, in meters.
    supported : np.ndarray
        True where the peak is inside the search interval, is coherent and is
        not ambiguous with an alias.

    Raises
    ------
    ValueError
        If the coefficients in each lag group are too similar to identify a
        height in the search interval, or if the search needs too many trial
        heights.

    """
    limit = options.max_height
    spread = max(float(np.ptp(coef[g])) for g in groups)
    if limit * spread < MIN_SEARCH_PHASE:
        raise ValueError(
            "The height is not identifiable: the values of `phase_per_meter`"
            " change too little between interferograms with equal lags for a"
            f" search of {limit} m"
        )
    steps = int(np.ceil(limit * spread / GRID_PHASE_STEP))
    if steps > MAX_GRID_STEPS:
        raise ValueError(
            f"A search of {limit} m needs {2 * steps + 1} trial heights. Decrease"
            f" `max_height` to need {2 * MAX_GRID_STEPS + 1} or fewer"
        )
    heights = np.linspace(-limit, limit, 2 * steps + 1, dtype=np.float32)
    steering = [
        np.exp(-1j * heights[:, None] * coef[g]).astype(np.complex64) for g in groups
    ]
    n = phasors.shape[1]
    height = np.zeros(n, dtype=np.float32)
    supported = np.zeros(n, dtype=bool)
    batch = min(MAX_BATCH_PIXELS, MAX_SCORE_ELEMENTS // len(heights))
    for start in range(0, n, batch):
        slot = slice(start, min(n, start + batch))
        z = phasors[:, slot]
        score = np.zeros((len(heights), z.shape[1]), dtype=np.float32)
        for group, matrix in zip(groups, steering, strict=True):
            score += np.abs(matrix @ z[group]) ** 2 / len(group)
        score /= sum(map(len, groups))
        peak = score.argmax(axis=0)
        col = np.arange(len(peak))
        # Refine the peak with a parabola through it and its two neighbors.
        left = score[np.maximum(peak - 1, 0), col]
        mid = score[peak, col]
        right = score[np.minimum(peak + 1, len(heights) - 1), col]
        den = 2 * (left + right - 2 * mid)
        offset = np.divide(left - right, den, out=np.zeros_like(mid), where=den < 0)
        height[slot] = heights[peak] + offset * (limit / steps)
        # An alias with almost the same score as the peak can add whole cycles.
        # Compare the peak with the best score outside the main lobe.
        in_main_lobe = (
            np.abs(heights[:, None] - heights[peak]) < ALIAS_EXCLUSION_PHASE / spread
        )
        score[in_main_lobe] = 0
        coherence = np.sqrt(mid)
        supported[slot] = (
            (peak > 0)
            & (peak < len(heights) - 1)
            & (coherence >= options.min_coherence)
            & (coherence - np.sqrt(score.max(axis=0)) >= MIN_ALIAS_MARGIN)
        )
    return height, supported


def _regularize(
    height: np.ndarray,
    supported: np.ndarray,
    coef: np.ndarray,
    neighbor_height_tolerance: float,
) -> np.ndarray:
    """Reject isolated heights and fill small holes from supported pixels.

    Parameters
    ----------
    height : np.ndarray
        Height of each pixel in meters, 2-D.
    supported : np.ndarray
        True where the search supports the height.
    coef : np.ndarray
        Phase of each interferogram in radians per meter of height.
    neighbor_height_tolerance : float
        Largest difference in meters between two heights that agree.

    Returns
    -------
    np.ndarray
        Height in meters. It is 0 where no supported pixel is near.

    """
    padded = np.pad(height, 1, constant_values=np.nan)
    rows, cols = height.shape
    count = np.zeros_like(height, dtype=np.uint8)
    for dy in range(3):
        for dx in range(3):
            neighbors = padded[dy : dy + rows, dx : dx + cols]
            count += np.abs(height - neighbors) < neighbor_height_tolerance
    supported = supported & (count >= MIN_AGREEING_PIXELS)
    # One fringe is the height that gives 2 pi in the most sensitive
    # interferogram. A larger height changes the ambiguity that the unwrapper
    # selects, so it must agree in sign with the heights around it. Isolated
    # aliases with a high score are common on surfaces that change.
    fringe = 2 * np.pi / np.max(np.abs(coef))
    large = np.abs(height) > fringe
    votes = np.where(supported & large, np.sign(height), 0.0)
    mean_vote = uniform_filter(votes, VOTE_WINDOW_PX)
    supported &= ~large | (np.sign(height) * mean_vote > MIN_VOTE_FRACTION)
    result = np.where(supported, height, 0.0)
    for scale in FILL_SCALES_PX:
        weight = gaussian_filter(supported.astype(np.float32), scale)
        fill = ~supported & (weight > MIN_FILL_WEIGHT)
        result[fill] = gaussian_filter(result, scale)[fill] / weight[fill]
        supported |= fill
    return result


def _expand(s: slice, size: int, halo: int) -> tuple[slice, slice]:
    """Return the slice to read and the part of it that is the original slice."""
    start = max(0, s.start - halo)
    stop = min(size, s.stop + halo)
    return slice(start, stop), slice(s.start - start, s.stop - start)


def estimate_height(
    files: Sequence[Filename],
    temporal_coherence: Filename,
    options: WhirlwindHeightOptions,
    date_format: str,
    *,
    mask: Filename | None = None,
    block_size: int = 512,
) -> tuple[np.ndarray, dict[Path, float]]:
    """Estimate a height for each pixel from a network of wrapped interferograms.

    The phase of each interferogram is first referenced to a weighted moving
    average, which removes ramps and phase that changes slowly in space. The
    height is thus relative to the mean height in the averaging window. It has
    no vertical datum, and it does not replace a height estimate from the
    unwrapped time series.

    Parameters
    ----------
    files : Sequence[Filename]
        Complex interferograms on one grid. Each file name contains the
        reference date and then the secondary date.
    temporal_coherence : Filename
        Temporal coherence from phase linking, on the grid of `files`.
    options : WhirlwindHeightOptions
        Phase per meter of each date, search limit and thresholds.
    date_format : str
        The strftime format of the dates in the file names and of the keys of
        `options.phase_per_meter`.
    mask : Filename, optional
        Mask on the grid of `files`. Pixels with a value of 0 get no estimate.
    block_size : int, optional
        Side in pixels of the square blocks that the function reads. The result
        does not depend on it. Default 512.

    Returns
    -------
    height : np.ndarray
        Height in meters relative to the local reference, with dtype float32.
        It is 0 where no height is supported.
    coefficients : dict[Path, float]
        Phase in radians per meter of height for each file of `files`.

    Raises
    ------
    ValueError
        If the network cannot identify a height (see `_network` and `_search`),
        if the inputs are not on one grid, or if an interferogram is not
        complex.

    """
    coef, groups = _network(files, options, date_format)
    selected = np.concatenate(groups)
    coherence = np.asarray(io.load_gdal(temporal_coherence), dtype=np.float32)
    if mask is not None:
        coherence = np.where(io.load_gdal(mask) > 0, coherence, 0)
    shape = coherence.shape
    if any(io.get_raster_xysize(f) != shape[::-1] for f in files):
        raise ValueError("Height model inputs must be on one grid")
    radius = options.reference_radius
    window = 2 * radius + 1
    # The average runs two times and each pass reaches `radius` pixels.
    halo = 2 * radius
    threshold = options.min_temporal_coherence
    height = np.zeros(shape, dtype=np.float32)
    supported = np.zeros(shape, dtype=bool)
    logger.info("Estimating heights from %d wrapped interferograms", len(selected))
    for rs, cs in io.iter_blocks(shape, (block_size, block_size)):
        rows, part_y = _expand(rs, shape[0], halo)
        cols, part_x = _expand(cs, shape[1], halo)
        valid = coherence[rs, cs] > threshold
        if not valid.any():
            continue
        weights = np.nan_to_num(
            np.clip((coherence[rows, cols] - threshold) / COHERENCE_WEIGHT_RAMP, 0, 1)
        )
        z = np.zeros((len(files), int(valid.sum())), dtype=np.complex64)
        for idx in selected:
            image = np.asarray(io.load_gdal(files[idx], rows=rows, cols=cols))
            if not np.iscomplexobj(image):
                raise ValueError(f"Expected a complex interferogram in {files[idx]}")
            magnitude = np.abs(image)
            unit = np.divide(
                image,
                magnitude,
                out=np.zeros_like(image),
                where=np.isfinite(magnitude) & (magnitude > 0),
            )
            reference = uniform_filter(uniform_filter(unit * weights, window), window)
            z[idx] = (
                unit[part_y, part_x] * np.exp(-1j * np.angle(reference[part_y, part_x]))
            )[valid]
        h, ok = _search(z, coef, groups, options)
        height[rs, cs][valid] = h
        supported[rs, cs][valid] = ok & np.all(z[selected] != 0, axis=0)

    height = _regularize(height, supported, coef, options.neighbor_height_tolerance)
    return height, {Path(f): float(v) for f, v in zip(files, coef, strict=True)}
