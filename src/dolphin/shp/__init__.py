from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from numpy.typing import ArrayLike

from dolphin import Strides
from dolphin._native import dolphin_core
from dolphin._types import PhaseLinkBackend, ShpMethod

from ._thresholds import critical_distance

logger = logging.getLogger("dolphin")

__all__ = ["estimate_neighbors"]


def estimate_neighbors(
    *,
    halfwin_rowcol: tuple[int, int],
    alpha: float,
    strides: Optional[Strides] = None,
    mean: Optional[ArrayLike] = None,
    var: Optional[ArrayLike] = None,
    nslc: Optional[int] = None,
    amp_stack: Optional[ArrayLike] = None,
    is_sorted: bool = False,
    method: ShpMethod = ShpMethod.GLRT,
    prune_disconnected: bool = False,
    input_shape: Optional[tuple[int, int]] = None,
    backend: PhaseLinkBackend = "jax",
) -> np.ndarray:
    """Estimate the statistically similar neighbors of each pixel.

    GLRT method on the [@Parizzi2011AdaptiveInSARStack].
    Assumes Rayleigh distributed amplitudes ([@Siddiqui1962ProblemsConnectedRayleigh]).

    Parameters
    ----------
    halfwin_rowcol : Tuple[int, int]
        Half window dimensions as a tuple (rows, columns).
    alpha : float
        Significance level (0 < alpha < 1).
    strides : dict[str, int], optional
        Strides for the x and y dimensions, by default {"x": 1, "y": 1}.
    mean : Optional[ArrayLike], optional
        Mean of the amplitude stack, by default None.
    var : Optional[ArrayLike], optional
        Variance of the amplitude stack, by default None.
    nslc : Optional[int], optional
        Number of samples, by default None.
    amp_stack : Optional[ArrayLike], optional
        Amplitude stack, by default None.
    is_sorted : bool, optional
        Whether the amplitude stack is sorted (if passed), by default False.
    method : ShpMethod, optional
        Method used for estimation, by default ShpMethod.GLRT.
    prune_disconnected : bool, default=False
        If True, keeps only SHPs that are 8-connected to the current pixel.
        Otherwise, any pixel within the window may be considered an SHP, even
        if it is not directly connected.
    input_shape : tuple[int, int], optional
        Shape of the input image (rows, cols). Required for GAUSSIAN method
        if mean/var/amp_stack are not provided.

    backend : str, optional
        Use Rust spatial searches for the native phase-linking backends.

    Returns
    -------
    Optional[np.ndarray]
        Array of estimated statistically similar neighbors.
        For GLRT/KS methods, this is a boolean array.
        For GAUSSIAN method, this is a float array of weights.

    Raises
    ------
    ValueError
        - nslc is not provided for GLRT method
        - amp_stack is not provided for the KS method.
        - input_shape cannot be inferred for GAUSSIAN method.
        - `method` not a valid `ShpMethod`

    """
    if backend not in ("jax", "rust", "cubecl"):
        raise ValueError(f"Unknown phase-linking backend {backend!r}")
    if strides is None:
        strides = Strides(x=1, y=1)
    if prune_disconnected:
        logger.warning("`prune_disconnected` is deprecated: ignoring")

    if method == ShpMethod.RECT:
        # No estimation needed
        neighbor_arrays = None
    elif method.lower() == ShpMethod.GLRT:
        logger.debug("Estimating SHP neighbors using GLRT")
        if nslc is None:
            msg = "`nslc` must be provided for GLRT method"
            raise ValueError(msg)
        if mean is None:
            mean = np.mean(amp_stack, axis=0)
        if var is None:
            var = np.var(amp_stack, axis=0)
        if backend != "jax":
            from statistics import NormalDist

            # A chi-squared variate with one degree of freedom is a squared
            # standard normal. Use the lower tail to avoid cancellation.
            cutoff = NormalDist().inv_cdf(alpha / 2) ** 2
            scale = (np.asarray(var) + np.asarray(mean) ** 2) / 2
            return dolphin_core().glrt_neighbors(
                scale, halfwin_rowcol, tuple(strides), cutoff / nslc
            )
        from . import _glrt

        neighbor_arrays = _glrt.estimate_neighbors(
            mean=mean,
            var=var,
            halfwin_rowcol=halfwin_rowcol,
            strides=tuple(strides),
            nslc=nslc,
            alpha=alpha,
        )
    elif method.lower() == ShpMethod.KS:
        if amp_stack is None:
            msg = "amp_stack must be provided for KS method"
            raise ValueError(msg)
        logger.debug("Estimating SHP neighbors using KS test")
        if backend != "jax":
            return dolphin_core().ks_neighbors(
                amp_stack,
                halfwin_rowcol,
                tuple(strides),
                critical_distance(len(amp_stack), alpha),
                is_sorted,
            )
        from . import _ks

        neighbor_arrays = _ks.estimate_neighbors(
            amp_stack=amp_stack,
            halfwin_rowcol=halfwin_rowcol,
            strides=strides,
            alpha=alpha,
            is_sorted=is_sorted,
        )
    elif method.lower() == ShpMethod.GAUSSIAN:
        logger.debug("Using Gaussian weighting for multilooking")
        # Infer input_shape if not provided
        if input_shape is None:
            if mean is not None:
                input_shape = np.asarray(mean).shape
            elif var is not None:
                input_shape = np.asarray(var).shape
            elif amp_stack is not None:
                input_shape = np.asarray(amp_stack).shape[1:]
            else:
                msg = "input_shape must be provided for GAUSSIAN method"
                raise ValueError(msg)
        if backend != "jax":
            hy, hx = halfwin_rowcol
            y, x = np.ogrid[-hy : hy + 1, -hx : hx + 1]
            kernel = np.exp(-2 * ((y / max(hy, 1)) ** 2 + (x / max(hx, 1)) ** 2))
            kernel[hy, hx] = 0
            kernel /= kernel.sum()
            rows, cols = input_shape
            return np.broadcast_to(
                kernel.astype(np.float32),
                (rows // strides[0], cols // strides[1], *kernel.shape),
            )
        from . import _gaussian

        neighbor_arrays = _gaussian.estimate_neighbors(
            halfwin_rowcol=halfwin_rowcol,
            input_shape=input_shape,
            strides=tuple(strides),
        )
    else:
        msg = f"SHP method {method} is not implemented"
        raise ValueError(msg)

    return neighbor_arrays
