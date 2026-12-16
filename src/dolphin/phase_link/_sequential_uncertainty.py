"""Reference propagation through sequential phase linking on small image chips."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._eigenvalues import GAMMA_JITTER
from .uncertainty import PhaseUncertainty, _block_labels, _differentiate


def _compress_with_derivative(
    slcs: np.ndarray,
    phase: np.ndarray,
    scores: np.ndarray,
    strides: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate Dolphin's normalized projection on the current real dates."""
    sy, sx = strides
    # The mean amplitude at a pixel is independent of the spatial weights.
    aligned = slcs.transpose(1, 2, 0) * np.exp(
        -1j * phase.repeat(sy, axis=0).repeat(sx, axis=1)
    )
    projection = aligned.sum(axis=-1)
    amplitude = np.abs(slcs).mean(axis=0)
    if np.any(np.abs(projection) <= 1e-7 * amplitude * len(slcs)) or np.any(
        np.angle(projection) == 0
    ):
        # compress() treats exact zero phases as missing.
        raise ValueError("Undefined or masked compressed phase")
    compressed = amplitude * (projection / np.abs(projection))
    # Im(du/u) with du = -i sum_t aligned_t dphi_t. Contract the real
    # dates before expanding the gradient across the full-resolution chip.
    h, w, n = aligned.shape
    ratio = -(aligned / projection[..., None]).real
    dphase = np.einsum(
        "iajbt,ijtg->iajbg",
        ratio.reshape(h // sy, sy, w // sx, sx, n),
        scores,
    ).reshape(h, w, -1)
    return compressed, 1j * compressed[..., None] * dphase


def _scatter_derivatives(
    samples: np.ndarray, labels: np.ndarray, inherited: list[np.ndarray], groups: int
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate both the look weights and all previous compressed values."""
    z = samples.reshape(len(samples), -1)
    ids = labels.ravel()
    active = np.unique(ids)
    if len(active) < 2:
        raise ValueError("Each window must intersect at least two spatial blocks")
    directions = np.zeros((groups, len(z), len(z)), dtype=z.dtype)
    for g in active:
        part = z[:, ids == g]
        directions[g] = part @ part.conj().T
    scatter = directions.sum(axis=0)
    if inherited:
        k = len(inherited)
        dz = np.stack(inherited).reshape(k, -1, groups).transpose(2, 0, 1)
        term = dz @ z.conj().T
        directions[:, :k, :] += term
        directions[:, :, :k] += term.conj().swapaxes(-1, -2)
    return scatter, directions


def sequential_phase_link_sandwich(
    slc_stack: ArrayLike,
    *,
    ministack_size: int,
    half_window: tuple[int, int],
    strides: tuple[int, int] = (1, 1),
    block_grid: tuple[int, int] = (3, 3),
    max_num_compressed: int = 10,
    use_evd: bool = False,
    beta: float = 0.0,
    zero_correlation_threshold: float = 0.0,
    baseline_lag: int | None = None,
) -> PhaseUncertainty:
    """Propagate joint block influences through compression on a small chip.

    Parameters
    ----------
    slc_stack : ArrayLike
        Complex array (dates, rows, columns) of complete original SLCs.
        Use a chip large enough to include the spatial support of all
        preceding solves. Window origins are clamped at chip edges.
    ministack_size, max_num_compressed : int
        Real dates per solve and maximum retained compressed SLCs. Uses
        Dolphin's ALWAYS_FIRST plan with the default reference indices.
    half_window, strides : tuple[int, int]
        Rectangular half window and decimation in rows and columns.
        Both full-resolution dimensions must be multiples of their strides.
    block_grid : tuple[int, int]
        Spatial blocks along each axis of the entire chip. The same group
        multipliers perturb every window at every solve. Each window must
        include at least two groups. As in phase_link_sandwich, unequal
        group sizes make the finite-sample correction approximate.
    use_evd, beta, zero_correlation_threshold, baseline_lag
        Estimator options as in phase_link_sandwich.

    Returns
    -------
    PhaseUncertainty
        Phase shaped (rows_out, cols_out, dates). Factor adds a final axis
        of shared spatial blocks. Estimator codes have one entry per solve.
        Subtract two factor rows at different pixels *of this same result*
        before forming the covariance of a spatial difference.

    Notes
    -----
    CPU reference for small chips, uniform weights, full support, no PS,
    flattening or adaptive selection. It differentiates converged eigenpairs
    and unquantized compressed SLCs. It does not replay file rounding,
    iterative stopping or unwrapping. Memory grows with the product of
    chip area, group count and number of retained compressed SLCs.
    The finite-block correction uses the chip's total group count once.
    Unlike independently computed local factors, group columns align
    across both dates and pixels in this calculation.

    """
    z = np.asarray(slc_stack)
    if z.ndim != 3 or not np.iscomplexobj(z) or not np.isfinite(z).all():
        raise ValueError("Expected a complete complex (dates, rows, columns) stack")
    z = z.astype(np.complex128, copy=False)
    n, height, width = z.shape
    if n < 2 or ministack_size < 2 or max_num_compressed < 1:
        raise ValueError(
            "Invalid number of dates, ministack_size or max_num_compressed"
        )
    sy, sx = strides
    hy, hx = half_window
    if min(sy, sx) < 1 or height % sy or width % sx:
        raise ValueError("Chip dimensions must be multiples of positive strides")
    h, w = 2 * hy + 1, 2 * hx + 1
    if min(hy, hx) < 0 or h > height or w > width:
        raise ValueError("Window must fit within the chip")
    labels = _block_labels(height, width, block_grid)
    groups = block_grid[0] * block_grid[1]

    shape = height // sy, width // sx
    phase = np.empty((*shape, n))
    scores = np.empty((*shape, n, groups))
    starts = range(0, n, ministack_size)
    estimators = np.empty((*shape, len(starts)), dtype=np.uint8)
    compressed: list[np.ndarray] = []
    derivatives: list[np.ndarray] = []
    for step, start in enumerate(starts):
        real = slice(start, min(start + ministack_size, n))
        k = len(compressed)
        stack = np.stack([*compressed, *z[real]])
        for i, j in np.ndindex(shape):
            y = min(max(i * sy + sy // 2 - hy, 0), height - h)
            x = min(max(j * sx + sx // 2 - hx, 0), width - w)
            roi = slice(y, y + h), slice(x, x + w)
            scatter, directions = _scatter_derivatives(
                stack[:, roi[0], roi[1]],
                labels[roi],
                [d[roi] for d in derivatives],
                groups,
            )
            p, d, estimator = _differentiate(
                scatter,
                directions,
                reference_idx=max(k - 1, 0),
                use_evd=use_evd,
                beta=beta,
                gamma_jitter=GAMMA_JITTER,
                zero_correlation_threshold=zero_correlation_threshold,
                baseline_lag=baseline_lag,
            )
            if not np.isfinite(d).all():
                raise ValueError(
                    f"Unresolved derivative at step {step}, pixel {(i, j)}"
                )
            phase[i, j, real] = p[k:]
            scores[i, j, real, :] = d[k:]
            estimators[i, j, step] = estimator
        if step + 1 < len(starts):
            value, jacobian = _compress_with_derivative(
                z[real], phase[..., real], scores[..., real, :], strides
            )
            compressed = [*compressed, value][-max_num_compressed:]
            derivatives = [*derivatives, jacobian][-max_num_compressed:]
    return PhaseUncertainty(
        phase,
        scores * np.sqrt(groups / (groups - 1)),
        np.full(shape, groups),
        estimators,
    )
