from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike

from dolphin._native import dolphin_core
from dolphin._types import PhaseLinkBackend, Strides
from dolphin.utils import take_looks

_PS_BATCH_SAMPLES = 512 * 1024


def fill_ps_pixels(
    cpx_phase: np.ndarray,
    temp_coh: np.ndarray,
    slc_stack: ArrayLike,
    ps_mask: ArrayLike,
    strides: Strides,
    avg_mag: ArrayLike | None,
    reference_idx: int = 0,
    use_max_ps: bool = True,
    crlb_std_dev: np.ndarray | None = None,
    backend: PhaseLinkBackend = "jax",
) -> None:
    """Fill in the PS locations in the MLE estimate with the original SLC data.

    Overwrites `cpx_phase`, `temp_coh`, and optionally `crlb_std_dev` in place.

    Parameters
    ----------
    cpx_phase : ndarray, shape = (nslc, rows, cols)
        The complex valued-MLE estimate of the phase.
        PS pixels retain its magnitude, or use unit magnitude where it is NaN.
    temp_coh : ndarray, shape = (rows, cols)
        The temporal coherence of the estimate.
    slc_stack : ArrayLike
        The original SLC stack, with shape (n_images, n_rows, n_cols)
    ps_mask : ndarray, shape = (rows, cols)
        Boolean mask of pixels marking persistent scatterers (PS).
    strides : Strides
        The decimation (y, x) factors
    avg_mag : ArrayLike, optional
        The average magnitude of the SLC stack, used to find the brightest
        PS pixels to fill within each look window.
    reference_idx : int, default = 0
        SLC to use as reference for PS pixels. All pixel values are multiplied
        by the conjugate of this index
    use_max_ps : bool, optional, default = True
        If True, use the brightest PS pixel in each look window to fill in the
        MLE estimate. If False, use the average of all PS pixels in each look window.
    crlb_std_dev : ndarray, shape = (nslc, rows, cols), optional
        The CRLB standard deviation array. If provided, PS pixel locations are
        filled with the amplitude dispersion as a proxy for phase std deviation.
    backend : str, optional
        Use the native brightest-pixel search for either Rust backend.

    """
    slc_stack = np.asarray(slc_stack)
    ps_mask = np.asarray(ps_mask, dtype=bool)
    if use_max_ps:
        if avg_mag is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                avg_mag = np.nanmean(np.abs(slc_stack), axis=0)
        mag = np.array(avg_mag, copy=True)
        mag[~ps_mask] = np.nan
        brightest = get_max_idxs if backend == "jax" else dolphin_core().brightest
        rows, cols = brightest(mag, *strides)
        _fill_brightest(
            cpx_phase,
            temp_coh,
            slc_stack,
            rows,
            cols,
            strides,
            reference_idx,
            crlb_std_dev,
        )
        return

    # The mean uses all PS samples in each complete output cell.
    looked = take_looks(ps_mask, *strides, func_type="any", edge_strategy="pad")
    height, width = cpx_phase.shape[1:]
    mask = looked[:height, :width]
    avg_ps = _get_avg_ps(slc_stack, ps_mask, strides, reference_idx)
    phase = np.angle(avg_ps[:, :height, :width][:, mask])
    cpx_phase[:, mask] = _amp_or_one(cpx_phase[:, mask]) * np.exp(1j * phase)
    temp_coh[mask] = 1
    if crlb_std_dev is not None:
        dispersion = _amplitude_dispersion(slc_stack)
        dispersion[~ps_mask] = np.nan
        proxy = take_looks(
            dispersion, *strides, func_type="nanmin", edge_strategy="pad"
        )
        crlb_std_dev[:, mask] = proxy[:height, :width][mask]
        crlb_std_dev[reference_idx, mask] = 0


def _amplitude_dispersion(samples: np.ndarray) -> np.ndarray:
    """Estimate high-SNR phase standard deviation at persistent scatterers."""
    amplitude = np.abs(samples)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanstd(amplitude, axis=0) / np.nanmean(amplitude, axis=0)


def _fill_brightest(
    cpx_phase: np.ndarray,
    temp_coh: np.ndarray,
    slc_stack: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    strides: Strides,
    reference_idx: int,
    crlb_std_dev: np.ndarray | None,
) -> None:
    """Use each winning sample for both its phase and uncertainty proxy."""
    if not len(rows):
        return
    # Nonstandard input strides can change NumPy's temporal reduction order.
    full_proxy = None
    if crlb_std_dev is not None and not slc_stack.flags.c_contiguous:
        full_proxy = _amplitude_dispersion(slc_stack)

    # Bound the temporary date-by-sample arrays even with unit strides.
    batch = max(1, _PS_BATCH_SAMPLES // len(slc_stack))
    for start in range(0, len(rows), batch):
        r = rows[start : start + batch]
        c = cols[start : start + batch]
        y, x = r // strides[0], c // strides[1]
        samples = np.ascontiguousarray(slc_stack[:, r, c])
        phase = np.angle(samples)
        ref = np.exp(-1j * phase[reference_idx])
        phasor = np.exp(1j * phase) * ref
        cpx_phase[:, y, x] = _amp_or_one(cpx_phase[:, y, x]) * phasor
        temp_coh[y, x] = 1
        if crlb_std_dev is not None:
            if full_proxy is not None:
                proxy = full_proxy[r, c]
            else:
                # A single column would make the date axis contiguous and
                # switch NumPy from linear to pairwise summation.
                if len(r) == 1 and slc_stack.shape[1:] != (1, 1):
                    samples = np.repeat(samples, 2, axis=1)
                proxy = _amplitude_dispersion(samples)[: len(r)]
            crlb_std_dev[:, y, x] = proxy
            crlb_std_dev[reference_idx, y, x] = 0


def _amp_or_one(cpx: np.ndarray) -> np.ndarray:
    """Return unit magnitude where the estimate is NaN."""
    amp = np.abs(cpx)
    return np.where(np.isnan(amp), 1.0, amp)


def _get_avg_ps(
    slc_stack: np.ndarray, ps_mask: np.ndarray, strides: Strides, reference_idx: int = 0
) -> np.ndarray:
    # First, set all non-PS pixels to NaN
    slc_stack_nanned = slc_stack.copy()
    slc_stack_nanned[:, ~ps_mask] = np.nan
    # Use the same reference as the linked pixels.
    slc_stack_nanned[:, ps_mask] *= np.exp(
        -1j * np.angle(slc_stack_nanned[reference_idx, ps_mask])
    )[None]
    # Then, take the average of all PS pixels within each look window
    return take_looks(
        slc_stack_nanned,
        *strides,
        func_type="nanmean",
        edge_strategy="pad",
    )


def get_max_idxs(
    arr: np.ndarray, row_looks: int, col_looks: int
) -> tuple[np.ndarray, np.ndarray]:
    """Locate the brightest valid sample per window with the reference search."""
    from ._numba import get_max_idxs as search

    return search(arr, row_looks, col_looks)
