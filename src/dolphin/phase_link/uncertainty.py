"""First-order sampling covariance of Dolphin's phase-linking estimators.

All derivatives are real directional derivatives on Hermitian matrices.
The last two axes of a covariance are dates. In a factor they are dates
and spatial blocks, respectively. No spatial independence between output
pixels or between ministacks is implied.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ._eigenvalues import EMI_SHIFT, GAMMA_JITTER

# Numerical resolution of the complex64 solver. These checks only detect
# singularities. They do not certify the adequacy of a linear approximation.
_TOL = 1e-7


class PhaseUncertainty(NamedTuple):
    """Return phase in radians and a low-rank factor for its sampling covariance."""

    phase: np.ndarray  # (..., dates), relative to reference_idx
    factor: np.ndarray  # (..., dates, blocks), NaN for unsupported estimates
    block_count: np.ndarray  # (...) nonempty blocks
    estimator: np.ndarray  # (...) same codes as EstimatorType

    @property
    def covariance(self) -> np.ndarray:
        """Return the full temporal covariance in radians squared."""
        return self.factor @ self.factor.swapaxes(-1, -2)

    @property
    def std(self) -> np.ndarray:
        """Return the temporal marginals in radians."""
        return np.linalg.norm(self.factor, axis=-1)

    def contrast_std(self, coefficients: ArrayLike) -> np.ndarray:
        """Propagate a fixed linear contrast, e.g. slope weights in inverse years."""
        if np.iscomplexobj(coefficients):
            raise ValueError("Expected real contrast coefficients")
        a = np.asarray(coefficients, dtype=float)
        if a.shape != (self.factor.shape[-2],) or not np.isfinite(a).all():
            raise ValueError("Expected one finite coefficient per acquisition")
        return np.linalg.norm(a @ self.factor, axis=-1)


class _Solution(NamedTuple):
    weights: np.ndarray
    active: np.ndarray
    emi: np.ndarray
    vector: np.ndarray
    response: np.ndarray
    valid: np.ndarray


def _solve(
    coherence: np.ndarray,
    use_evd: bool,
    beta: float,
    zero_correlation_threshold: float,
    reference_idx: int,
    gamma_jitter: float,
) -> _Solution:
    """Solve the same spectral problem targeted by Dolphin's iterations."""
    n = coherence.shape[-1]
    if n < 2 or not -n <= reference_idx < n:
        raise ValueError("Need at least two dates and a valid reference_idx")
    if not 0 <= beta <= 1 or not 0 <= zero_correlation_threshold <= 1:
        raise ValueError("Expected beta and zero_correlation_threshold in [0, 1]")
    if not np.isfinite(gamma_jitter) or gamma_jitter < 0:
        raise ValueError("gamma_jitter must be finite and nonnegative")
    ref = reference_idx % n
    magnitude = np.abs(coherence)
    eye = np.eye(n)
    emi = np.zeros(coherence.shape[:-2], dtype=bool)
    valid = np.ones_like(emi)
    active = np.zeros_like(magnitude, dtype=bool)
    weights = magnitude
    if not use_evd:
        gamma = (1 - beta) * magnitude + beta * eye
        active = gamma >= zero_correlation_threshold
        regularized = np.where(active, gamma, 0) + gamma_jitter * eye
        # A failed Cholesky in Dolphin selects weighted EVD. Avoid a bad
        # matrix poisoning an entire batched inverse.
        smallest = np.linalg.eigvalsh(regularized)[..., 0]
        emi = smallest > 0
        inverse = np.linalg.inv(np.where(emi[..., None, None], regularized, eye))
        weights = np.where(emi[..., None, None], inverse, magnitude)
        valid &= np.abs(smallest) > _TOL
        if zero_correlation_threshold:
            boundary = np.abs(gamma - zero_correlation_threshold) <= _TOL
            valid &= ~np.any(boundary & (eye == 0), axis=(-2, -1))

    values, vectors = np.linalg.eigh(weights * coherence)
    # Power iteration selects largest modulus. Inverse iteration selects
    # closest to the shift, which can differ from the minimum after clipping.
    scores = np.where(emi[..., None], -np.abs(values - EMI_SHIFT), np.abs(values))
    idx = np.argmax(scores, axis=-1)
    selected = np.arange(n) == idx[..., None]
    v = np.take_along_axis(vectors, idx[..., None, None], axis=-1)[..., 0]
    best = np.max(scores, axis=-1)
    gap = best - np.partition(scores, -2, axis=-1)[..., -2]
    valid &= gap > _TOL * np.maximum(1, np.abs(best))
    valid &= np.min(np.abs(v), axis=-1) > _TOL / np.sqrt(n)

    # Reduced resolvent, followed by componentwise phase extraction
    # (take the imaginary part after applying to dM v) and referencing.
    delta = np.take_along_axis(values, idx[..., None], axis=-1) - values
    factors = np.divide(
        1.0, delta, out=np.zeros_like(delta), where=~selected & (delta != 0)
    )
    resolvent = (vectors * factors[..., None, :]) @ vectors.conj().swapaxes(-1, -2)
    response = resolvent / np.where(valid[..., None, None], v[..., :, None], 1)
    response = response - response[..., ref : ref + 1, :]
    return _Solution(weights, active, emi, v, response, valid)


def _differentiate(
    scatter: np.ndarray,
    directions: np.ndarray,
    *,
    use_evd: bool,
    beta: float,
    zero_correlation_threshold: float,
    reference_idx: int,
    baseline_lag: int | None,
    gamma_jitter: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the analytic derivative to (..., directions, dates, dates)."""
    n = scatter.shape[-1]
    power = np.diagonal(scatter, axis1=-2, axis2=-1).real
    supported = np.all(power > 1e-6, axis=-1)  # coh_mat_single's diagonal cutoff
    power = np.where(supported[..., None], power, 1)
    scale = np.sqrt(power[..., :, None] * power[..., None, :])
    coherence = scatter / scale
    dp = np.diagonal(directions, axis1=-2, axis2=-1).real / power[..., None, :]
    dc = directions / scale[..., None, :, :] - 0.5 * coherence[..., None, :, :] * (
        dp[..., :, None] + dp[..., None, :]
    )
    structural = np.zeros((n, n), dtype=bool)
    if baseline_lag is not None:
        if baseline_lag < 1:
            raise ValueError("baseline_lag must be positive")
        structural = (
            np.abs(np.subtract.outer(np.arange(n), np.arange(n))) >= baseline_lag
        )
        coherence = np.where(structural, 0, coherence)
        dc = np.where(structural, 0, dc)

    sol = _solve(
        coherence,
        use_evd,
        beta,
        zero_correlation_threshold,
        reference_idx,
        gamma_jitter,
    )
    valid = sol.valid & supported
    magnitude = np.abs(coherence)
    # C |C| has derivative zero at zero. For EMI the modulus alone has a
    # cusp unless the entry is structurally absent or on a clipped plateau.
    cusp = (magnitude <= _TOL) & sol.active & ~structural
    valid &= ~(sol.emi & np.any(cusp, axis=(-2, -1)))
    unit = coherence / np.where(magnitude == 0, 1, magnitude)
    dr = (unit.conj()[..., None, :, :] * dc).real
    w = sol.weights[..., None, :, :]
    dw = dr
    if np.any(sol.emi):
        dgamma = (1 - beta) * dr * sol.active[..., None, :, :]
        dw = np.where(sol.emi[..., None, None, None], -w @ dgamma @ w, dr)
    dm = w * dc + dw * coherence[..., None, :, :]
    rhs = (dm @ sol.vector[..., None, :, None])[..., 0]
    derivative = (sol.response @ rhs.swapaxes(-1, -2)).imag
    phase = np.angle(sol.vector * sol.vector[..., reference_idx, None].conj())
    return (
        np.where(valid[..., None], phase, np.nan),
        np.where(valid[..., None, None], derivative, np.nan),
        sol.emi.astype(np.uint8),
    )


def _check_grid(h: int, w: int, block_grid: tuple[int, int]) -> None:
    ny, nx = block_grid
    if not (
        all(isinstance(i, (int, np.integer)) for i in (ny, nx))
        and 1 <= ny <= h
        and 1 <= nx <= w
        and ny * nx >= 2
    ):
        raise ValueError(
            "block_grid must fit the window and contain at least two blocks"
        )


def _block_labels(h: int, w: int, block_grid: tuple[int, int]) -> np.ndarray:
    """Return row-major block labels with the same uneven edges as the scatter."""
    _check_grid(h, w, block_grid)
    ny, nx = block_grid
    labels = np.empty((h, w), dtype=int)
    for i, row in enumerate(np.array_split(labels, ny)):
        for j, block in enumerate(np.array_split(row, nx, axis=1)):
            block[:] = i * nx + j
    return labels


def _block_scatter(
    samples: np.ndarray, weights: ArrayLike | None, block_grid: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate weighted outer products in nonoverlapping spatial blocks."""
    h, w = samples.shape[-2:]
    _check_grid(h, w, block_grid)
    ny, nx = block_grid
    # run_phase_linking removes the whole spatial sample if any date is missing.
    samples = np.where(np.all(np.isfinite(samples), axis=-3, keepdims=True), samples, 0)
    if weights is not None:
        if np.iscomplexobj(weights):
            raise ValueError("Expected real spatial weights")
        weights = np.broadcast_to(
            np.asarray(weights, dtype=float), (*samples.shape[:-3], h, w)
        )
        if not np.all(np.isfinite(weights) & (weights >= 0)):
            raise ValueError("weights must be finite and nonnegative")
        samples = samples * np.sqrt(weights)[..., None, :, :]
    blocks = []
    for rows in np.array_split(samples, ny, axis=-2):
        for block in np.array_split(rows, nx, axis=-1):
            z = block.reshape(*block.shape[:-2], -1)
            blocks.append(z @ z.conj().swapaxes(-1, -2))
    matrices = np.stack(blocks, axis=-3)
    count = np.sum(np.trace(matrices, axis1=-2, axis2=-1).real > 0, axis=-1)
    return matrices, count


def phase_link_sandwich(
    slc_window: ArrayLike,
    *,
    block_grid: tuple[int, int] = (3, 3),
    weights: ArrayLike | None = None,
    use_evd: bool = False,
    beta: float = 0.0,
    zero_correlation_threshold: float = 0.0,
    reference_idx: int = 0,
    baseline_lag: int | None = None,
    gamma_jitter: float = GAMMA_JITTER,
) -> PhaseUncertainty:
    """Estimate the temporal covariance by spatially clustered influences.

    Parameters
    ----------
    slc_window : ArrayLike
        Complex SLCs shaped (..., dates, rows, columns). Each leading index
        is a separate analysis window. Use bounded batches for large images.
    block_grid : tuple[int, int]
        Number of contiguous blocks along each spatial axis. Choose blocks
        wider than the speckle dependence length. Use one per pixel for
        independent samples. Uneven edges are split with numpy.array_split.
    weights : ArrayLike, optional
        Fixed weights or mask broadcastable to (..., rows, columns).
        Selection variability is excluded.
    use_evd, beta, zero_correlation_threshold, reference_idx, baseline_lag
        Match run_phase_linking with flatten=False. The derivative uses the
        converged spectral solution on a fixed estimator and clipping branch.
    gamma_jitter : float
        Diagonal jitter for EMI, matching the production solver by default.

    Returns
    -------
    PhaseUncertainty
        Referenced phase, covariance factor, populated block count and branch.
        The factor includes sqrt(G/(G-1)) with G populated blocks. It is NaN
        for fewer than two blocks, unsupported dates or unresolved eigenpairs.
        This is local sampling uncertainty. Unwrapping, PS substitution,
        inherited compression errors and spatial referencing are separate.

    """
    samples = np.asarray(slc_window)
    if samples.ndim < 3 or not np.iscomplexobj(samples):
        raise ValueError("Expected complex SLCs shaped (..., dates, rows, columns)")
    blocks, count = _block_scatter(
        samples.astype(np.complex128, copy=False), weights, block_grid
    )
    # The phase map is scale invariant: Df(S)[S] = 0. Each block sum can
    # therefore be used directly, without explicitly subtracting its share
    # of the total. Scores sum to zero even with unequal fixed weights.
    phase, scores, estimator = _differentiate(
        blocks.sum(axis=-3),
        blocks,
        use_evd=use_evd,
        beta=beta,
        zero_correlation_threshold=zero_correlation_threshold,
        reference_idx=reference_idx,
        baseline_lag=baseline_lag,
        gamma_jitter=gamma_jitter,
    )
    scale = np.sqrt(count / np.where(count > 1, count - 1, np.nan))
    return PhaseUncertainty(phase, scores * scale[..., None, None], count, estimator)


class SpatialSamplingModel(NamedTuple):
    """Model-dependent look count and adjustment to the empirical block scale."""

    effective_looks: float
    block_std_scale: float
    effective_df: float


def spatial_sampling_model(
    spatial_correlation: ArrayLike,
    window_shape: tuple[int, int],
    *,
    block_grid: tuple[int, int] = (3, 3),
    weights: ArrayLike | None = None,
    texture_variance: float = 0.0,
) -> SpatialSamplingModel:
    """Account for spatial correlation in one fixed neighborhood design.

    Parameters
    ----------
    spatial_correlation : array_like
        Population correlation of the complex speckle between pixels in
        row-major order. Shape (pixels, pixels), Hermitian positive
        semidefinite, unit diagonal. Assumes separable space/time covariance.
    window_shape : tuple[int, int]
        Full-resolution rows and columns in the window.
    block_grid : tuple[int, int]
        Same spatial partition as in phase_link_sandwich.
    weights : array_like, optional
        Fixed pixel weights with shape window_shape. Include the support
        mask, with zero weight for every unavailable spatial sample.
    texture_variance : float, optional
        Variance of mean-one intensity texture, independent between pixels,
        independent of the speckle and fixed across dates. Zero by default.

    Returns
    -------
    SpatialSamplingModel
        effective_looks can be passed to gaussian_phase_covariance. For a
        separate, model-assisted block estimate, multiply the *existing*
        phase_link_sandwich factor by block_std_scale. Do not apply both
        adjustments to one estimate. effective_df is the moment-matched
        degrees of freedom of the centered Gaussian quadratic form.

    Notes
    -----
    For proper Gaussian speckle with separable correlation the covariance
    of two linearized look contributions is proportional to the squared
    magnitude of the spatial correlation. The block derivatives are centered
    by their share of the mass. If K is the covariance of the uncentered
    block sums and H performs this centering, the variance of the sum is
    proportional to sum(K), but the expected sum of squared derivatives is
    proportional to trace(H K H.T). Their ratio replaces G/(G-1).

    This calculation uses a supplied spatial model, not an estimated count
    of neighbors. It is intended for modest windows and can be reused across
    identical designs. Neither the model nor effective_df guarantees
    interval coverage. Score and error need not be independent.

    """
    h, w = window_shape
    labels = _block_labels(h, w, block_grid)
    ny, nx = block_grid
    rho = np.asarray(spatial_correlation, dtype=np.complex128)
    if (
        rho.shape != (h * w, h * w)
        or not np.isfinite(rho).all()
        or not np.allclose(rho, rho.conj().T)
        or not np.allclose(np.diag(rho), 1)
        or np.linalg.eigvalsh(rho)[0] < -_TOL
    ):
        raise ValueError("Expected a positive semidefinite spatial correlation")
    if not np.isfinite(texture_variance) or texture_variance < 0:
        raise ValueError("texture_variance must be finite and nonnegative")
    if weights is not None and np.iscomplexobj(weights):
        raise ValueError("Expected real spatial weights")
    weight = np.ones((h, w)) if weights is None else np.asarray(weights, dtype=float)
    if weight.shape != (h, w) or not np.all(np.isfinite(weight) & (weight >= 0)):
        raise ValueError("Expected finite nonnegative weights on the window")

    design = np.eye(ny * nx)[labels.ravel()].T * weight.ravel()
    design = design[design.sum(axis=1) > 0]
    g = len(design)
    if g < 2:
        raise ValueError("Need at least two populated blocks")
    design /= design.sum()
    kernel = np.abs(rho) ** 2
    np.fill_diagonal(kernel, 1 + texture_variance)
    k = design @ kernel @ design.T
    center = np.eye(g) - design.sum(axis=1, keepdims=True)
    centered = center @ k @ center.T
    trace = np.trace(centered)
    total = k.sum()
    if trace <= np.finfo(float).eps * g * total:
        raise ValueError("No variation between blocks under this spatial model")
    return SpatialSamplingModel(
        effective_looks=float(1 / total),
        block_std_scale=float(np.sqrt((g - 1) / g * total / trace)),
        effective_df=float(trace**2 / np.sum(centered**2)),
    )


def gaussian_phase_covariance(
    coherence: ArrayLike,
    num_looks: float,
    *,
    use_evd: bool = False,
    beta: float = 0.0,
    zero_correlation_threshold: float = 0.0,
    reference_idx: int = 0,
    gamma_jitter: float = GAMMA_JITTER,
) -> np.ndarray:
    """Compute the first-order covariance under a closing proper Gaussian model.

    Parameters
    ----------
    coherence : ArrayLike
        Real, symmetric, positive definite phase-aligned population correlation
        matrix (or batch) with strictly positive entries and unit diagonal.
    num_looks : float
        Independent looks or an externally justified equivalent count.
    use_evd, beta, zero_correlation_threshold, reference_idx, gamma_jitter
        Same as phase_link_sandwich. Set gamma_jitter=0 for ideal EMI.

    Returns
    -------
    np.ndarray
        Full referenced covariance in radians squared, including a zero
        reference row and column. NaN for unresolved eigenpairs. This is
        an analytic model comparison, not a correction for noisy magnitudes.

    """
    r = np.asarray(coherence)
    if r.ndim < 2 or r.shape[-2] != r.shape[-1] or np.iscomplexobj(r):
        raise ValueError("Expected a real square phase-aligned correlation matrix")
    r = r.astype(float)
    if (
        not np.all(np.isfinite(r) & (r > 0))
        or not np.allclose(r, r.swapaxes(-1, -2))
        or not np.allclose(np.diagonal(r, axis1=-2, axis2=-1), 1)
    ):
        raise ValueError("Expected positive symmetric correlations with unit diagonal")
    np.linalg.cholesky(r)
    if not np.isfinite(num_looks) or num_looks <= 0:
        raise ValueError("num_looks must be finite and positive")
    sol = _solve(
        r, use_evd, beta, zero_correlation_threshold, reference_idx, gamma_jitter
    )
    # At real R the derivatives of normalization and all weights are real,
    # leaving u_i = sum_j B_ij Im(dS_ij) with B_ij = W_ij v_j.
    # Cov(Im dS_ij, Im dS_kl) = (R_ik R_jl - R_il R_jk) / (2L).
    b = sol.weights * sol.vector[..., None, :]
    br = b @ r
    meat = r * (br @ b.swapaxes(-1, -2)) - br * br.swapaxes(-1, -2)
    cov = sol.response @ meat @ sol.response.swapaxes(-1, -2) / (2 * num_looks)
    return np.where(sol.valid[..., None, None], cov, np.nan)


def _stack_sandwich(
    stack: np.ndarray,
    half_window: tuple[int, int],
    strides: tuple[int, int],
    neighbor_arrays: np.ndarray | None,
    linked: np.ndarray,
    estimator: np.ndarray,
    excluded: np.ndarray,
    block_grid: tuple[int, int],
    *,
    use_evd: bool,
    beta: float,
    zero_correlation_threshold: float,
    reference_idx: int,
    baseline_lag: int | None,
    native: bool = False,
) -> PhaseUncertainty:
    """Apply the analytic derivative in Rust or in bounded NumPy batches."""
    phase = np.moveaxis(np.angle(linked), 0, -1)
    if native:
        from dolphin._native import dolphin_core

        factor, count = dolphin_core().sampling_factors(
            stack,
            phase,
            estimator,
            excluded,
            half_window,
            strides,
            block_grid,
            neighbor_arrays=neighbor_arrays,
            use_evd=use_evd,
            beta=beta,
            zero_correlation_threshold=zero_correlation_threshold,
            reference_idx=reference_idx,
            baseline_lag=baseline_lag,
        )
        return PhaseUncertainty(phase, factor, count, estimator)

    n, rows, cols = linked.shape
    hy, hx = half_window
    sy, sx = strides
    h, w = 2 * hy + 1, 2 * hx + 1
    # Like covariance._get_stack_window, clamp window origins at both edges.
    windows = np.lib.stride_tricks.sliding_window_view(stack, (h, w), axis=(1, 2))
    origins_y = np.clip(sy // 2 + np.arange(rows) * sy - hy, 0, windows.shape[1] - 1)
    origins_x = np.clip(sx // 2 + np.arange(cols) * sx - hx, 0, windows.shape[2] - 1)
    groups = block_grid[0] * block_grid[1]
    factor = np.full((rows, cols, n, groups), np.nan, dtype=np.float32)
    count = np.zeros((rows, cols), dtype=np.int32)
    candidates = np.argwhere(~excluded & np.all(np.isfinite(phase), axis=-1))
    # Peak allocation is dominated by complex128 block matrices, not the
    # final factor. Avoid materializing all overlapping windows at once.
    batch = max(
        1, min(1024, 64 * 1024**2 // (16 * (3 * n * h * w + 10 * groups * n * n)))
    )
    for start in range(0, len(candidates), batch):
        i, j = candidates[start : start + batch].T
        samples = windows[:, origins_y[i], origins_x[j]].swapaxes(0, 1)
        cur_weights = None if neighbor_arrays is None else neighbor_arrays[i, j]
        result = phase_link_sandwich(
            samples,
            block_grid=block_grid,
            weights=cur_weights,
            use_evd=use_evd,
            beta=beta,
            zero_correlation_threshold=zero_correlation_threshold,
            reference_idx=reference_idx,
            baseline_lag=baseline_lag,
        )
        # An iterative solve may stop early or select a different eigenmode.
        # Never attach a covariance to a demonstrably different phase map.
        error = np.abs(np.angle(np.exp(1j * (phase[i, j] - result.phase))))
        ok = (estimator[i, j] == result.estimator) & (error.max(axis=-1) <= 1e-3)
        factor[i[ok], j[ok]] = result.factor[ok]
        count[i, j] = result.block_count
    return PhaseUncertainty(phase, factor, count, estimator)
