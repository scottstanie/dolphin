"""Estimate relative height from wrapped repeat-pass interferograms.

An adjacent pair of scenes can have several cycles of phase from a static
height error alone. Within a group of equal repeat intervals, a constant
velocity rotates every phasor by the same amount. Maximizing the resultant
*length* after a trial height correction therefore removes the unknown rate
from the search. The prior is only used for selecting spatial ambiguities.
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
from dolphin.workflows.config._unwrap_options import WhirlwindHeightOptions

logger = logging.getLogger("dolphin")


def _network(
    files: Sequence[Filename], options: WhirlwindHeightOptions, date_format: str
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Get the height coefficient for each edge and group comparable lags."""
    coef = np.empty(len(files))
    lags = np.empty(len(files))
    dates = set()
    for k, path in enumerate(files):
        times = get_dates(Path(path).name, fmt=date_format)
        if len(times) != 2 or times[0] >= times[1]:
            raise ValueError(f"Expected a chronological date pair in {path}")
        dates.update(times)
        ref, sec = (t.strftime(date_format) for t in times)
        phase = options.phase_per_meter
        if ref not in phase or sec not in phase:
            raise ValueError(f"Missing height coefficient for {ref} or {sec}")
        coef[k] = phase[ref] - phase[sec]
        lags[k] = (times[1] - times[0]).total_seconds()

    if len(dates) < 8:
        raise ValueError("Wrapped height estimation needs at least eight dates")
    # Orbit drift changes repeat intervals by seconds. Bound the range of
    # a group to half an hour and omit lags with too few independent pairs.
    groups: list[list[int]] = []
    for index in np.argsort(lags):
        if not groups or lags[index] - lags[groups[-1][0]] > 1800:
            groups.append([])
        groups[-1].append(int(index))
    keep = [np.array(g) for g in groups if len(g) >= 4]
    if not keep or sum(map(len, keep)) < 7:
        raise ValueError("Too few pairs at repeated lags for wrapped height estimation")
    return coef, keep


def _search(
    phasors: np.ndarray,
    coef: np.ndarray,
    groups: list[np.ndarray],
    options: WhirlwindHeightOptions,
) -> tuple[np.ndarray, np.ndarray]:
    """Search for a common height, profiling out one phase offset per lag.

    For a group of n phasors the score is the squared norm of their sum
    divided by n. This gives each observation equal weight and is equivalent
    to summing the wrapped phase differences between equal-lag pairs.
    """
    limit = options.max_height
    spread = max(float(np.ptp(coef[g])) for g in groups)
    if limit * spread < np.pi:
        raise ValueError("Insufficient baseline diversity within repeated lags")
    # Sample each main lobe at least eight times, then refine its maximum.
    steps = int(np.ceil(limit * spread / 0.75))
    if steps > 2048:
        raise ValueError("Reduce max_height to keep the phase grid below 4097 trials")
    heights = np.linspace(-limit, limit, 2 * steps + 1, dtype=np.float32)
    steering = [
        np.exp(-1j * heights[:, None] * coef[g]).astype(np.complex64) for g in groups
    ]
    n = phasors.shape[1]
    height = np.zeros(n, dtype=np.float32)
    supported = np.zeros(n, dtype=bool)
    # Bound the grid-by-pixel arrays even for very large baseline spans.
    batch = min(8192, 2**21 // len(heights))
    for start in range(0, n, batch):
        slot = slice(start, min(n, start + batch))
        z = phasors[:, slot]
        score = np.zeros((len(heights), z.shape[1]), dtype=np.float32)
        for group, matrix in zip(groups, steering, strict=True):
            score += np.abs(matrix @ z[group]) ** 2 / len(group)
        score /= sum(map(len, groups))
        peak = score.argmax(axis=0)
        col = np.arange(len(peak))
        left = score[np.maximum(peak - 1, 0), col]
        mid = score[peak, col]
        right = score[np.minimum(peak + 1, len(heights) - 1), col]
        den = 2 * (left + right - 2 * mid)
        offset = np.divide(left - right, den, out=np.zeros_like(mid), where=den < 0)
        height[slot] = heights[peak] + offset * (limit / steps)
        # A nearly tied alias can insert whole additional cycles. Compare
        # the peak to the best score outside the main lobe.
        score[np.abs(heights[:, None] - heights[peak]) < 1.75 * np.pi / spread] = 0
        coherence = np.sqrt(mid)
        supported[slot] = (
            (peak > 0)
            & (peak < len(heights) - 1)
            & (coherence >= options.min_coherence)
            & (coherence - np.sqrt(score.max(axis=0)) >= 0.06)
        )
    return height, supported


def _regularize(
    height: np.ndarray, supported: np.ndarray, coef: np.ndarray
) -> np.ndarray:
    """Reject isolated aliases and continue the prior across small holes."""
    # A median filter erodes the corners of real steps. Three comparable
    # neighbors (four including the center) retain a square bench corner.
    padded = np.pad(height, 1, constant_values=np.nan)
    rows, cols = height.shape
    count = np.zeros_like(height, dtype=np.uint8)
    for dy in range(3):
        for dx in range(3):
            neighbors = padded[dy : dy + rows, dx : dx + cols]
            count += np.abs(height - neighbors) < 3.5
    supported = supported & (count >= 4)
    # A shift larger than one fringe needs support from the surrounding
    # terrain. Isolated high-scoring aliases are common on changing surfaces.
    fringe = 2 * np.pi / np.max(np.abs(coef))
    large = np.abs(height) > fringe
    votes = np.where(supported & large, np.sign(height), 0.0)
    support = uniform_filter(votes, 31)
    supported &= ~large | (np.sign(height) * support > 0.25)
    result = np.where(supported, height, 0.0)
    for scale in (1.0, 2.5, 6.0, 12.0):
        weight = gaussian_filter(supported.astype(np.float32), scale)
        fill = ~supported & (weight > 0.13)
        result[fill] = gaussian_filter(result, scale)[fill] / weight[fill]
        supported |= fill
    return result


def _expand(s: slice, size: int, halo: int) -> tuple[slice, slice]:
    """Return the read window and the central part to retain."""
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
    """Estimate a Whirlwind preconditioning surface and per-pair sensitivities.

    The local reference suppresses scene ramps and slowly changing phase.
    Heights are in metres relative to that reference. They have no absolute
    vertical datum and must not replace a post-unwrapping DEM error fit.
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
    height = np.zeros(shape, dtype=np.float32)
    supported = np.zeros(shape, dtype=bool)
    logger.info("Estimating a wrapped height prior from %d pairs", len(selected))
    for rs, cs in io.iter_blocks(shape, (block_size, block_size)):
        rows, part_y = _expand(rs, shape[0], 2 * radius)
        cols, part_x = _expand(cs, shape[1], 2 * radius)
        valid = coherence[rs, cs] > 0.55
        if not valid.any():
            continue
        weights = np.nan_to_num(np.clip((coherence[rows, cols] - 0.55) / 0.35, 0, 1))
        z = np.zeros((len(files), int(valid.sum())), dtype=np.complex64)
        for idx in selected:
            image = np.asarray(io.load_gdal(files[idx], rows=rows, cols=cols))
            if not np.iscomplexobj(image):
                raise ValueError(
                    "Expected complex interferograms for height estimation"
                )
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

    model = _regularize(height, supported, coef)
    return model, {Path(f): float(v) for f, v in zip(files, coef, strict=True)}
