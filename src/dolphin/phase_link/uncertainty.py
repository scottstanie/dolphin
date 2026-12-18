"""Estimate the sampling covariance of the linked phase between dates.

The estimate is a first-order (delta method) propagation of the speckle
sampling error through the EVD and EMI phase linking estimators. All
derivatives are real directional derivatives on Hermitian matrices.

The estimate is for one pixel. It contains no covariance between two output
pixels or between two ministacks.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from dolphin._types import HalfWindow, Strides
from dolphin.utils import take_looks

from ._core import DEFAULT_STRIDES, _mask_stack
from ._eigenvalues import EMI_SHIFT, GAMMA_JITTER

__all__ = ["PhaseUncertainty", "estimate_phase_uncertainty", "phase_link_sandwich"]

# Relative resolution of the complex64 phase linking solver. The checks which
# use it find singular cases only: a result that passes them can still be
# outside the range where a linear approximation is accurate.
_TOL = 1e-7

# Largest difference in radians between the linked phase and the phase from
# `numpy.linalg.eigh` for which the factor is given. The phase linking step
# uses float32 and stops its iteration at a tolerance, so a small difference
# is usual. A larger difference shows that the iteration did not converge, or
# that it found a different eigenvector: the factor is then not the
# uncertainty of the linked phase.
_PHASE_AGREEMENT = 1e-3

# Limits for one batch of windows: the approximate memory of the complex128
# temporary arrays, and the number of windows.
_BATCH_BYTES = 64 * 1024**2
_MAX_BATCH = 1024


class PhaseUncertainty(NamedTuple):
    """Linked phase and a factor of its sampling covariance between dates."""

    phase: np.ndarray
    """Linked phase in radians relative to the reference date, shape (..., dates)."""

    factor: np.ndarray
    """Covariance factor `F` in radians, shape (..., dates, blocks).

    The covariance of the phase between dates is `F @ F.T`.
    NaN where there is no estimate.
    """

    block_count: np.ndarray
    """Number of spatial blocks which contain data, shape (...)."""

    estimator: np.ndarray
    """Estimator at each pixel (0 = EVD, 1 = EMI), shape (...)."""

    @property
    def covariance(self) -> np.ndarray:
        """Covariance between dates in radians squared, shape (..., dates, dates)."""
        return self.factor @ self.factor.swapaxes(-1, -2)

    @property
    def std(self) -> np.ndarray:
        """Standard deviation at each date in radians, shape (..., dates)."""
        return np.linalg.norm(self.factor, axis=-1)

    def contrast_std(self, coefficients: ArrayLike) -> np.ndarray:
        """Compute the standard deviation of a linear combination of the dates.

        Parameters
        ----------
        coefficients : ArrayLike
            Real coefficients `a`, shape (dates,). For example, the weights of
            a rate fit in units of 1 / year.

        Returns
        -------
        np.ndarray
            Standard deviation of `a @ phase`, shape (...). The units are
            radians times the units of `coefficients`.

        """
        if np.iscomplexobj(coefficients):
            raise ValueError("Expected real contrast coefficients")
        a = np.asarray(coefficients, dtype=float)
        if a.shape != (self.factor.shape[-2],) or not np.isfinite(a).all():
            raise ValueError("Expected one finite coefficient per acquisition")
        return np.linalg.norm(a @ self.factor, axis=-1)


class _Solution(NamedTuple):
    """Eigenvector solution for a batch of coherence matrices."""

    weights: np.ndarray
    """Real matrix `W` in the eigenproblem for `W * C`, shape (..., n, n)."""
    active: np.ndarray
    """True where a magnitude is at or above the correlation threshold (EMI)."""
    emi: np.ndarray
    """True where the EMI estimator is used, shape (...)."""
    vector: np.ndarray
    """Selected eigenvector, shape (..., n)."""
    response: np.ndarray
    """Matrix `B`: the phase derivative is `imag(B @ dM @ vector)`."""
    valid: np.ndarray
    """False where the eigenvector or its phase is not resolved, shape (...)."""


def _solve(
    coherence: np.ndarray,
    use_evd: bool,
    beta: float,
    zero_correlation_threshold: float,
    reference_idx: int,
    gamma_jitter: float,
) -> _Solution:
    """Solve the eigenproblem of `process_coherence_matrices` with `eigh`.

    The iterations in `process_coherence_matrices` converge to this solution.
    """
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
        # `process_coherence_matrices` uses EVD where the Cholesky factorization
        # fails. Replace these matrices before the batched inverse: one
        # singular matrix makes `inv` raise for the full batch.
        smallest = np.linalg.eigvalsh(regularized)[..., 0]
        emi = smallest > 0
        inverse = np.linalg.inv(np.where(emi[..., None, None], regularized, eye))
        weights = np.where(emi[..., None, None], inverse, magnitude)
        valid &= np.abs(smallest) > _TOL
        if zero_correlation_threshold:
            boundary = np.abs(gamma - zero_correlation_threshold) <= _TOL
            valid &= ~np.any(boundary & (eye == 0), axis=(-2, -1))

    values, vectors = np.linalg.eigh(weights * coherence)
    # Power iteration converges to the eigenvalue of largest magnitude.
    # Inverse iteration converges to the eigenvalue closest to the shift. After
    # clipping, that eigenvalue is not always the smallest one.
    scores = np.where(emi[..., None], -np.abs(values - EMI_SHIFT), np.abs(values))
    idx = np.argmax(scores, axis=-1)
    selected = np.arange(n) == idx[..., None]
    v = np.take_along_axis(vectors, idx[..., None, None], axis=-1)[..., 0]
    best = np.max(scores, axis=-1)
    gap = best - np.partition(scores, -2, axis=-1)[..., -2]
    valid &= gap > _TOL * np.maximum(1, np.abs(best))
    valid &= np.min(np.abs(v), axis=-1) > _TOL / np.sqrt(n)

    # First-order change of the eigenvector: dv = R @ dM @ v, where R is the
    # reduced resolvent sum_k v_k v_k^H / (lambda - lambda_k) over the other
    # eigenpairs. The phase change at date i is imag(dv_i / v_i).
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
    """Differentiate the linked phase with respect to the scatter matrix.

    Parameters
    ----------
    scatter : np.ndarray
        Hermitian scatter matrices `S`, shape (..., dates, dates).
    directions : np.ndarray
        Hermitian perturbations `dS`, shape (..., directions, dates, dates).
    use_evd, beta, zero_correlation_threshold, reference_idx, baseline_lag
        Estimator options, as in `phase_link_sandwich`.
    gamma_jitter : float
        Value added to the diagonal of the magnitude matrix for EMI.

    Returns
    -------
    phase : np.ndarray
        Linked phase relative to the reference, shape (..., dates).
    derivative : np.ndarray
        Directional derivatives of the phase, shape (..., dates, directions).
    estimator : np.ndarray
        Estimator used (0 = EVD, 1 = EMI), shape (...).

    """
    n = scatter.shape[-1]
    power = np.diagonal(scatter, axis1=-2, axis2=-1).real
    # `coh_mat_single` sets the coherence to zero below this power
    supported = np.all(power > 1e-6, axis=-1)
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
    # The derivative of C * |C| is zero where C is zero. For EMI, |C| is not
    # differentiable at zero, unless the entry is removed by `baseline_lag`
    # or is below the correlation threshold.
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


def _check_grid(rows: int, cols: int, block_grid: tuple[int, int]) -> None:
    ny, nx = block_grid
    if not (
        all(isinstance(i, (int, np.integer)) for i in (ny, nx))
        and 1 <= ny <= rows
        and 1 <= nx <= cols
        and ny * nx >= 2
    ):
        raise ValueError(
            "block_grid must fit the window and contain at least two blocks"
        )


def _block_scatter(
    samples: np.ndarray, weights: ArrayLike | None, block_grid: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Sum the weighted outer products `z z^H` in each spatial block.

    Returns
    -------
    matrices : np.ndarray
        Scatter matrix of each block, shape (..., blocks, dates, dates), with
        the blocks in row-major order.
    count : np.ndarray
        Number of blocks which contain data, shape (...).

    """
    rows, cols = samples.shape[-2:]
    _check_grid(rows, cols, block_grid)
    ny, nx = block_grid
    # A pixel with one missing date gives no sample at any date
    samples = np.where(np.all(np.isfinite(samples), axis=-3, keepdims=True), samples, 0)
    if weights is not None:
        if np.iscomplexobj(weights):
            raise ValueError("Expected real spatial weights")
        weights = np.broadcast_to(
            np.asarray(weights, dtype=float), (*samples.shape[:-3], rows, cols)
        )
        if not np.all(np.isfinite(weights) & (weights >= 0)):
            raise ValueError("weights must be finite and nonnegative")
        samples = samples * np.sqrt(weights)[..., None, :, :]
    blocks = []
    for row_group in np.array_split(samples, ny, axis=-2):
        for block in np.array_split(row_group, nx, axis=-1):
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
    r"""Estimate the sampling covariance of the linked phase for one window.

    Divide the window into spatial blocks. The scatter matrix of the window
    is the sum of the block scatter matrices, $S = \sum_g S_g$. With $f$ the
    function from $S$ to the linked phase, column $g$ of the output factor is

    \begin{equation}
        F_{:g} = \sqrt{\frac{G}{G-1}} \, Df(S)[S_g]
    \end{equation}

    where $G$ is the number of blocks which contain data. The covariance
    estimate is $F F^T$ (a block "sandwich" estimator).

    Parameters
    ----------
    slc_window : ArrayLike
        Complex SLC samples, shape (..., dates, rows, columns). Each leading
        index is a separate window. A pixel with a non-finite value at one
        date is not used at any date.
    block_grid : tuple[int, int]
        Number of blocks along the rows and the columns. `numpy.array_split`
        makes the blocks. The estimate assumes independent blocks: make each
        block larger than the correlation length of the speckle.
    weights : ArrayLike, optional
        Real, nonnegative pixel weights (or a boolean mask) which broadcast to
        (..., rows, columns). The weights are constants: the estimate
        contains no variance from their selection.
    use_evd : bool
        Use the EVD estimator. Default is False (EMI).
    beta : float
        Regularization of the coherence magnitude for EMI, in [0, 1].
    zero_correlation_threshold : float
        Coherence magnitudes below this value are set to zero for EMI.
    reference_idx : int
        Index of the reference date. The phase and all factors are zero there.
    baseline_lag : int, optional
        If given, use only the coherence between dates with an index
        difference smaller than `baseline_lag`.
    gamma_jitter : float
        Value added to the diagonal of the magnitude matrix for EMI. The
        default is the value that phase linking uses.

    Returns
    -------
    PhaseUncertainty
        The linked phase, the covariance factor, the number of blocks with
        data and the estimator. The factor is NaN for a window with fewer
        than two blocks with data, with a date that has no data, or with an
        eigenvector that is not resolved.

    Notes
    -----
    The estimator options have the same meaning as in `run_phase_linking`
    with `flatten=False`. The derivative uses the eigenvector from
    `numpy.linalg.eigh`, with the estimator (EVD or EMI) and the set of
    clipped correlations held constant.

    The estimate is the sampling uncertainty of the phase in one window. It
    contains no uncertainty from unwrapping, the spatial reference, the
    atmosphere, or the compressed SLCs of earlier ministacks.

    """
    samples = np.asarray(slc_window)
    if samples.ndim < 3 or not np.iscomplexobj(samples):
        raise ValueError("Expected complex SLCs shaped (..., dates, rows, columns)")
    blocks, count = _block_scatter(
        samples.astype(np.complex128, copy=False), weights, block_grid
    )
    # The phase does not change with the scale of S, so Df(S)[S] = 0: the
    # block derivatives sum to zero with no explicit centering.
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


def estimate_phase_uncertainty(
    slc_stack: ArrayLike,
    cpx_phase: ArrayLike,
    estimator: ArrayLike,
    half_window: HalfWindow,
    strides: Strides = DEFAULT_STRIDES,
    block_grid: tuple[int, int] = (3, 3),
    *,
    use_evd: bool = False,
    beta: float = 0.0,
    zero_correlation_threshold: float = 0.0,
    reference_idx: int = 0,
    nodata_mask: ArrayLike | None = None,
    mask_input_ps: bool = False,
    ps_mask: ArrayLike | None = None,
    neighbor_arrays: ArrayLike | None = None,
    baseline_lag: int | None = None,
) -> PhaseUncertainty:
    """Estimate the sampling covariance of the linked phase for a stack of SLCs.

    Apply `phase_link_sandwich` to the window of each output pixel of
    `run_phase_linking`. Call `run_phase_linking` with `flatten=False` first.
    Then call this function with the same SLC stack, masks and options.

    Parameters
    ----------
    slc_stack : ArrayLike
        The SLC stack, with shape (dates, rows, cols).
    cpx_phase : ArrayLike
        The `cpx_phase` output of `run_phase_linking`, with shape
        (dates, rows_out, cols_out).
    estimator : ArrayLike
        The `estimator` output of `run_phase_linking`, with shape
        (rows_out, cols_out).
    half_window : HalfWindow, or tuple[int, int]
        The (y, x) half window of `run_phase_linking`.
    strides : tuple[int, int], optional
        The (y, x) strides of `run_phase_linking`. By default (1, 1).
    block_grid : tuple[int, int]
        Number of blocks along the rows and the columns of each window.
    use_evd, beta, zero_correlation_threshold, reference_idx, baseline_lag
        The estimator options of `run_phase_linking`.
    nodata_mask, mask_input_ps, ps_mask, neighbor_arrays
        The mask and neighbor inputs of `run_phase_linking`.

    Returns
    -------
    PhaseUncertainty
        `phase` is the angle of `cpx_phase`, with shape
        (rows_out, cols_out, dates). `factor` is a float32 array with shape
        (rows_out, cols_out, dates, blocks). `block_count` and `estimator`
        have the shape (rows_out, cols_out).

    Notes
    -----
    The factor is NaN at an output pixel in these conditions:

    - The linked phase is not finite.
    - The pixel contains a PS: its phase is the phase of the PS, not the
      linked phase.
    - `phase_link_sandwich` gives NaN for the window.
    - The estimator of `phase_link_sandwich` is different from `estimator`,
      or its phase is different from the linked phase by more than 0.001
      radians.

    `block_count` is zero where the function makes no estimate (the first two
    conditions).

    """
    linked = np.asarray(cpx_phase)
    estimator = np.asarray(estimator)
    num_dates, rows, cols = linked.shape
    half_y, half_x = half_window
    stride_y, stride_x = strides
    window_shape = (2 * half_y + 1, 2 * half_x + 1)
    _check_grid(*window_shape, block_grid)

    slc_stack_masked, nodata, ps = _mask_stack(
        np.asarray(slc_stack), nodata_mask, ps_mask, mask_input_ps
    )
    excluded = take_looks(nodata, stride_y, stride_x, func_type="all") | take_looks(
        ps, stride_y, stride_x, func_type="any"
    )
    phase = np.moveaxis(np.angle(linked), 0, -1)
    candidates = np.argwhere(~excluded & np.all(np.isfinite(phase), axis=-1))

    windows = np.lib.stride_tricks.sliding_window_view(
        slc_stack_masked, window_shape, axis=(1, 2)
    )
    # The window origins of `covariance.estimate_stack_covariance`: a window
    # at the edge of the stack moves inward to stay inside the stack.
    origins_y = np.clip(
        stride_y // 2 + np.arange(rows) * stride_y - half_y, 0, windows.shape[1] - 1
    )
    origins_x = np.clip(
        stride_x // 2 + np.arange(cols) * stride_x - half_x, 0, windows.shape[2] - 1
    )

    num_blocks = block_grid[0] * block_grid[1]
    factor = np.full((rows, cols, num_dates, num_blocks), np.nan, dtype=np.float32)
    block_count = np.zeros((rows, cols), dtype=np.int32)
    # Bytes of complex128 for one window: about three copies of the samples,
    # and ten arrays with one (dates, dates) matrix for each block.
    window_bytes = 16 * (
        3 * num_dates * window_shape[0] * window_shape[1]
        + 10 * num_blocks * num_dates**2
    )
    batch_size = max(1, min(_MAX_BATCH, _BATCH_BYTES // window_bytes))
    weights = None if neighbor_arrays is None else np.asarray(neighbor_arrays)
    for start in range(0, len(candidates), batch_size):
        i, j = candidates[start : start + batch_size].T
        result = phase_link_sandwich(
            windows[:, origins_y[i], origins_x[j]].swapaxes(0, 1),
            block_grid=block_grid,
            weights=None if weights is None else weights[i, j],
            use_evd=use_evd,
            beta=beta,
            zero_correlation_threshold=zero_correlation_threshold,
            reference_idx=reference_idx,
            baseline_lag=baseline_lag,
        )
        difference = np.abs(np.angle(np.exp(1j * (phase[i, j] - result.phase))))
        agree = (estimator[i, j] == result.estimator) & (
            difference.max(axis=-1) <= _PHASE_AGREEMENT
        )
        factor[i[agree], j[agree]] = result.factor[agree]
        block_count[i, j] = result.block_count
    return PhaseUncertainty(phase, factor, block_count, estimator)
