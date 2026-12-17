"""Link one in-memory SLC block on Rayon or CubeCL, with only NumPy required."""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ._dolphin_core import (
    __version__,
    _amplitude_statistics,
    _brightest,
    _compress,
    _conjugate_product,
    _correlation,
    _glrt,
    _has_nan,
    _invert_network,
    _ks,
    _link,
    _sandwich,
    _similarity,
    _unit_phases,
    _velocity,
)
from ._dolphin_core import (
    gpu_backend as _gpu_backend,
)
from ._dolphin_core import (
    set_num_threads as _set_num_threads,
)

__all__ = [
    "Inversion",
    "LinkOutput",
    "__version__",
    "brightest",
    "calc_ps_block",
    "compress_block",
    "conjugate_product",
    "decode_h5_chunks",
    "decode_h5_strip",
    "glrt_neighbors",
    "gpu_backend",
    "has_nan",
    "invert_l1",
    "invert_l2",
    "is_blank",
    "ks_neighbors",
    "phase_correlation",
    "run_cpl",
    "sampling_factors",
    "set_num_threads",
    "similarity",
    "unit_phases",
    "velocity",
]


def decode_h5_chunks(
    chunks: list[bytes],
    shape: tuple[int, int, int],
    chunk_shape: tuple[int, int],
    offset: tuple[int, int],
) -> np.ndarray:
    """Decode a window from shuffled, zlib-compressed complex64 HDF5 chunks.

    Supply raw little-endian chunks in date, chunk row, chunk column order.
    The output `shape` gives the number of dates, rows and columns. `offset`
    locates the window's first sample within its top-left chunk. The caller
    checks filter masks and metadata before passing HDF5 payloads.
    """
    from ._dolphin_core import _decode_h5_chunks

    return _decode_h5_chunks(chunks, shape, chunk_shape, offset).reshape(shape)


def decode_h5_strip(
    chunks: list[bytes],
    shape: tuple[int, int, int],
    chunk_shape: tuple[int, int],
    row_offset: int,
    prefix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode an aligned HDF5 window and retain the last chunk column.

    Use the chunk order and filters of `decode_h5_chunks`. Start on a chunk
    column boundary and cover at least two chunk columns. The second result
    includes padding to the full chunk width and can occupy at most 24 MiB.
    Pass it as `prefix` and omit the first column from `chunks` only if the
    same dates and rows start at the previous window's last chunk column.
    """
    from ._dolphin_core import _decode_h5_strip

    data, edge = _decode_h5_strip(chunks, shape, chunk_shape, row_offset, prefix)
    return data.reshape(shape), edge.reshape(shape[0], shape[1], chunk_shape[1])


def gpu_backend() -> Literal["cuda", "metal"]:
    """Report the compiled GPU backend or raise for a CPU-only build.

    This query does not allocate a device or test its availability.
    """
    return _gpu_backend()


def set_num_threads(n: int) -> int:
    """Initialize the process-wide Rayon pool and return its actual size.

    Call before the first computation. An existing pool retains its size.
    """
    return _set_num_threads(n)


class LinkOutput(NamedTuple):
    """Return the nine numerical fields of a Dolphin phase-linking solve."""

    cpx_phase: np.ndarray
    temp_coh: np.ndarray
    shp_counts: np.ndarray
    eigenvalues: np.ndarray
    estimator: np.ndarray
    crlb_std_dev: np.ndarray
    closure_phases: np.ndarray
    closure_phase_coh: np.ndarray
    multilooked_coherence: np.ndarray


def run_cpl(
    slc_stack: ArrayLike,
    half_window: tuple[int, int],
    strides: tuple[int, int] = (1, 1),
    *,
    use_evd: bool = False,
    beta: float = 0.0,
    zero_correlation_threshold: float = 0.0,
    reference_idx: int = 0,
    neighbor_arrays: ArrayLike | None = None,
    baseline_lag: int | None = None,
    flatten: bool = True,
    compute_crlb: bool = True,
    nearest_n_coherence: int = 0,
    crlb_num_looks: float | None = None,
    backend: Literal["rust", "cubecl"] = "rust",
    cubecl_device: int = 0,
    evd_max_updates: int = 49,
    evd_tolerance: float = 1e-5,
) -> LinkOutput:
    """Link a complex (dates, rows, columns) block using Dolphin conventions.

    Windows are clamped at both edges. Spatial pairs are in row, column
    order. Supply boolean neighbors or nonnegative weights on the strided
    output grid with two trailing window axes. Missing samples are NaNs.
    Select `rust` for CPU or `cubecl` for the compiled GPU backend. A missing
    device raises an error. Components retain their eigenvector magnitude.
    Use Dolphin's `run_phase_linking` for unit phases, mask handling, PS
    replacement and optional sandwich uncertainty.

    `evd_max_updates` counts matrix-vector updates. `evd_tolerance` is the
    Euclidean change in the unit vector. Both apply to all power iterations,
    including flattening and EVD fallback. EMI inverse iteration is unchanged.
    """
    if backend not in ("rust", "cubecl"):
        raise ValueError(f"Unknown dolphin-core backend {backend!r}")
    stack = np.asarray(slc_stack)
    if stack.ndim != 3 or not np.iscomplexobj(stack):
        raise ValueError("Expected complex SLCs shaped (dates, rows, columns)")
    n, rows, cols = stack.shape
    if not -n <= reference_idx < n:
        raise ValueError("reference_idx out of range")
    if min(strides) < 1 or min(half_window) < 0 or nearest_n_coherence < 0:
        raise ValueError("Expected positive strides and nonnegative widths")
    if baseline_lag is not None and baseline_lag < 1:
        raise ValueError("baseline_lag must be positive")
    if not 1 <= evd_max_updates <= 2**31 - 2:
        raise ValueError("evd_max_updates must be in [1, 2147483646]")
    if crlb_num_looks is not None and (
        not math.isfinite(crlb_num_looks) or crlb_num_looks <= 0
    ):
        raise ValueError("crlb_num_looks must be finite and positive")
    looks = (
        crlb_num_looks
        if crlb_num_looks is not None
        else math.sqrt(math.prod(half_window))
    )
    out_shape = (rows // strides[0], cols // strides[1])
    weights = None
    if neighbor_arrays is not None:
        neighbors = np.asarray(neighbor_arrays)
        if np.iscomplexobj(neighbors):
            raise ValueError("Expected real neighbor weights")
        weights = np.ascontiguousarray(neighbors, dtype=np.float32)
    data = _link(
        np.ascontiguousarray(stack, dtype=np.complex64),
        half_window,
        strides,
        reference_idx % n,
        use_evd,
        beta,
        zero_correlation_threshold,
        nearest_n_coherence,
        flatten,
        backend == "cubecl",
        cubecl_device,
        baseline_lag,
        looks if compute_crlb else None,
        weights,
        evd_max_updates,
        evd_tolerance,
    ).reshape(*out_shape, -1)

    if weights is None:
        counts = np.zeros(out_shape, np.int16)
    elif neighbors.dtype == np.bool_:
        counts = neighbors.sum(axis=(-2, -1), dtype=np.int32)
    else:
        total = weights.sum(axis=(-2, -1))
        squares = np.square(weights).sum(axis=(-2, -1))
        effective = np.divide(
            total**2, squares, out=np.zeros_like(total), where=squares > 0
        )
        counts = np.rint(effective).astype(np.int16)

    # The extension returns a single allocation shared by these NumPy views.
    phase = data[..., : 2 * n].view(np.complex64)
    return LinkOutput(
        cpx_phase=np.moveaxis(phase, -1, 0),
        temp_coh=data[..., 3 * n],
        shp_counts=counts,
        eigenvalues=data[..., 3 * n + 1],
        estimator=data[..., 3 * n + 2].astype(np.uint8),
        crlb_std_dev=np.moveaxis(data[..., 2 * n : 3 * n], -1, 0),
        closure_phases=data[..., 3 * n + 4 : 4 * n + 2],
        closure_phase_coh=data[..., 3 * n + 3],
        multilooked_coherence=data[..., 4 * n + 2 :],
    )


def unit_phases(phases: np.ndarray) -> np.ndarray:
    """Pack phased eigenvectors into a date-major stack of unit phasors."""
    if not np.iscomplexobj(phases):
        raise ValueError("Expected complex eigenvectors")
    vectors = np.asarray(phases, dtype=np.complex64)
    # An odd number of nearest-pair outputs puts alternate records on
    # half-complex boundaries. ndarray represents strides in whole elements.
    if any(s % vectors.itemsize for s in vectors.strides):
        vectors = np.ascontiguousarray(vectors)
    return _unit_phases(vectors).reshape(phases.shape)


def is_blank(stack: np.ndarray) -> bool:
    """Check whether all complex64 samples are zero or all contain NaN."""
    from ._dolphin_core import _is_blank

    return _is_blank(np.ascontiguousarray(stack))


def has_nan(stack: np.ndarray) -> bool:
    """Check a complex64 stack for missing samples without allocating a mask."""
    return _has_nan(np.ascontiguousarray(stack, dtype=np.complex64))


def brightest(
    mag: np.ndarray, row_looks: int, col_looks: int
) -> tuple[np.ndarray, np.ndarray]:
    """Find the first brightest finite PS per complete looked cell."""
    return _brightest(
        np.ascontiguousarray(mag, dtype=np.float32), (row_looks, col_looks)
    )


def glrt_neighbors(
    scale: np.ndarray,
    half_window: tuple[int, int],
    strides: tuple[int, int],
    threshold: float,
) -> np.ndarray:
    """Compare squared Rayleigh scales to a per-acquisition GLRT threshold."""
    out = _glrt(
        np.ascontiguousarray(scale, dtype=np.float32), half_window, strides, threshold
    )
    return out.reshape(
        scale.shape[0] // strides[0],
        scale.shape[1] // strides[1],
        2 * half_window[0] + 1,
        2 * half_window[1] + 1,
    )


def ks_neighbors(
    amplitudes: ArrayLike,
    half_window: tuple[int, int],
    strides: tuple[int, int],
    cutoff: float,
    is_sorted: bool = False,
) -> np.ndarray:
    """Compare empirical amplitude distributions within complete windows."""
    stack = np.ascontiguousarray(np.moveaxis(amplitudes, 0, -1), dtype=np.float32)
    if not is_sorted:
        stack = np.sort(stack, axis=-1)
    out = _ks(stack, half_window, strides, cutoff)
    return out.reshape(
        stack.shape[0] // strides[0],
        stack.shape[1] // strides[1],
        2 * half_window[0] + 1,
        2 * half_window[1] + 1,
    )


def calc_ps_block(
    amplitudes: ArrayLike, amp_dispersion_threshold: float = 0.25
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select persistent scatterers from a stack of real amplitudes.

    Accept float32 (date, row, column) magnitudes. Return mean amplitude,
    population standard deviation divided by the mean, and a boolean mask.
    The mean ignores NaNs. Dispersion requires all dates. Zero dispersion
    indicates missing data and never selects a scatterer.
    """
    values = np.asarray(amplitudes)
    if values.ndim != 3 or np.iscomplexobj(values):
        raise ValueError("Expected real amplitudes with shape (dates, rows, cols)")
    values = np.ascontiguousarray(values, dtype=np.float32)
    shape = values.shape[1:]
    if shape == (1, 1) and len(values):
        # NumPy uses a pairwise reduction when time is contiguous.
        # Keep that ordering for the last pixel of a ragged tile.
        count = np.count_nonzero(~np.isnan(values), axis=0)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            mean = np.nansum(values, axis=0)
            np.divide(mean, count, out=mean)
            dispersion = np.std(values, axis=0) / mean
        mean[~np.isfinite(mean)] = 0
        dispersion[~np.isfinite(dispersion)] = 0
    else:
        mean, dispersion = _amplitude_statistics(values)
        dispersion = dispersion.reshape(shape)
    selected = (dispersion != 0) & (dispersion < amp_dispersion_threshold)
    return mean.reshape(shape), dispersion, selected


def conjugate_product(reference: ArrayLike, secondary: ArrayLike) -> np.ndarray:
    """Return `reference * conj(secondary)` for two aligned complex SLCs.

    Convert inputs to complex64. Accumulate in double precision before
    rounding to complex64 as GDAL does for the `cmul` pixel function.
    """
    a, b = np.asarray(reference), np.asarray(secondary)
    if (
        a.ndim != 2
        or a.shape != b.shape
        or not np.iscomplexobj(a)
        or not np.iscomplexobj(b)
    ):
        raise ValueError("Expected two aligned 2D complex SLCs")
    return _conjugate_product(
        np.ascontiguousarray(a, dtype=np.complex64),
        np.ascontiguousarray(b, dtype=np.complex64),
    ).reshape(a.shape)


def phase_correlation(
    ifg: ArrayLike,
    window_size: tuple[int, int] = (11, 11),
) -> np.ndarray:
    """Estimate correlation from a 2D complex interferogram on the CPU.

    Use a separable Gaussian with sigma equal to one third of each window
    dimension. Match Dolphin's nearest-edge padding and treatment of missing
    phases. A zero or NaN input has the same value in the output.
    """
    values = np.asarray(ifg)
    if values.ndim != 2 or not np.iscomplexobj(values):
        raise ValueError("Expected a two-dimensional complex interferogram")
    if len(window_size) != 2 or min(window_size) < 1:
        raise ValueError("Expected two positive window dimensions")
    data = np.ascontiguousarray(values, dtype=np.complex64)
    return _correlation(data, window_size).reshape(values.shape)


def similarity(
    phases: np.ndarray,
    offsets: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    median: bool = True,
    nearest_n: int | None = None,
    backend: Literal["rust", "cubecl"] = "rust",
    cubecl_device: int = 0,
) -> np.ndarray:
    """Reduce temporal cosine similarity over a list of spatial offsets.

    Accept complex interferograms or real phase angles in radians. Supply
    `nearest_n` to form nearby phase differences, treating the missing
    reference epoch as zero phase before the first input date.
    """
    if backend not in ("rust", "cubecl"):
        raise ValueError(f"Unknown dolphin-core backend {backend!r}")
    if phases.ndim != 3 or (mask is not None and mask.shape != phases.shape[1:]):
        raise ValueError("Expected (dates, rows, cols) phases and a matching mask")
    if nearest_n is not None and nearest_n < 1:
        raise ValueError("nearest_n must be positive")
    total = np.sum(phases, axis=0)
    valid = np.isfinite(total) & (total != 0)
    if mask is not None:
        valid &= mask
    if not np.iscomplexobj(phases):
        phases = np.exp(1j * phases)
    return _similarity(
        np.ascontiguousarray(phases, dtype=np.complex64),
        np.ascontiguousarray(valid, dtype=bool),
        np.ascontiguousarray(offsets, dtype=np.int32).reshape(-1, 2),
        median,
        nearest_n or 0,
        cubecl_device if backend == "cubecl" else None,
    ).reshape(phases.shape[1:])


def compress_block(
    slcs: np.ndarray,
    linked: np.ndarray,
    first_real_slc_idx: int = 0,
    reference_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a compressed SLC and amplitude dispersion on the input grid.

    Use linked phases at the nearest looked cell, optionally referenced to
    `reference_idx`. Older compressed layers can supply the reference but
    never enter the real-date mean, dispersion or projection.
    """
    if not np.iscomplexobj(slcs) or not np.iscomplexobj(linked):
        raise ValueError("Expected complex SLCs and linked phases")
    n = slcs.shape[0]
    if not 0 <= first_real_slc_idx < n:
        raise ValueError("first_real_slc_idx out of range")
    if reference_idx is not None:
        if not -n <= reference_idx < n:
            raise ValueError("reference_idx out of range")
        reference_idx %= n
    compressed, dispersion = _compress(
        np.ascontiguousarray(slcs, dtype=np.complex64),
        np.ascontiguousarray(linked, dtype=np.complex64),
        first_real_slc_idx,
        reference_idx,
    )
    return compressed.reshape(slcs.shape[1:]), dispersion.reshape(slcs.shape[1:])


def sampling_factors(
    stack: np.ndarray,
    phase: np.ndarray,
    estimator: np.ndarray,
    excluded: np.ndarray,
    half_window: tuple[int, int],
    strides: tuple[int, int],
    block_grid: tuple[int, int],
    *,
    neighbor_arrays: np.ndarray | None = None,
    reference_idx: int = 0,
    use_evd: bool = False,
    beta: float = 0.0,
    zero_correlation_threshold: float = 0.0,
    baseline_lag: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a clustered sandwich factor for unflattened phase estimates.

    Supply the input SLCs in date-major order and referenced phase angles
    in radians in (row, column, date) order. The estimator and exclusion
    masks use the strided grid. Factors are NaN at excluded cells and when
    the converged solution disagrees with the linked phase or estimator.

    Return the factor in radians (rows, columns, dates, clusters) and the
    number of occupied spatial clusters at each candidate cell.
    """
    if stack.ndim != 3 or not np.iscomplexobj(stack) or np.iscomplexobj(phase):
        raise ValueError("Expected complex SLCs and real phase angles")
    if not -len(stack) <= reference_idx < len(stack):
        raise ValueError("reference_idx out of range")
    if np.iscomplexobj(neighbor_arrays):
        raise ValueError("Expected real neighbor weights")
    weights = None
    if neighbor_arrays is not None:
        weights = np.ascontiguousarray(neighbor_arrays, dtype=np.float32)
    factor, count = _sandwich(
        np.ascontiguousarray(stack, dtype=np.complex64),
        np.ascontiguousarray(phase, dtype=np.float32),
        np.ascontiguousarray(estimator, dtype=np.uint8),
        np.ascontiguousarray(excluded, dtype=bool),
        half_window,
        strides,
        block_grid,
        reference_idx % len(stack),
        use_evd,
        beta,
        zero_correlation_threshold,
        baseline_lag,
        weights,
    )
    return factor.reshape(*phase.shape, math.prod(block_grid)), count.reshape(
        estimator.shape
    )


class Inversion(NamedTuple):
    """Return the fit, absolute incident misfits per date and cost per pixel."""

    phase: np.ndarray
    residuals: np.ndarray
    total: np.ndarray


def invert_l1(incidence: ArrayLike, stack: ArrayLike, max_iter: int = 20) -> Inversion:
    """Fit an unweighted interferogram network over one block on CPU.

    Pass the reduced incidence matrix with the reference column removed.
    Stack axes are ordered as interferograms, rows, columns. Use spatially
    referenced samples and apply the workflow's missing-data policy before
    solving. The solver uses the same fixed ADMM budget as Dolphin.
    """
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    return _fit_network(incidence, stack, max_iter, None)


def invert_l2(
    incidence: ArrayLike, stack: ArrayLike, weights: ArrayLike | None = None
) -> Inversion:
    """Fit a reduced incidence matrix by least squares on CPU.

    Pass one spatially referenced image per edge as in `invert_l1`. Optional
    finite, nonnegative weights must match the stack and multiply the squared
    residuals. The objective sums these terms, while the per-date diagnostics
    sum absolute misfits on all incident edges. The input network must be
    connected. If zero weights disconnect the network at one pixel, the fit
    there is the minimum-norm solution. Check support before interpreting it.
    """
    return _fit_network(incidence, stack, None, weights)


def _fit_network(
    incidence: ArrayLike,
    stack: ArrayLike,
    iterations: int | None,
    weights: ArrayLike | None,
) -> Inversion:
    a = np.ascontiguousarray(incidence, dtype=np.float32)
    b = np.ascontiguousarray(stack, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 3 or a.shape[0] != b.shape[0]:
        raise ValueError("Expected a matrix and a stack with one image per row")
    w = None if weights is None else np.ascontiguousarray(weights, dtype=np.float32)
    phase, residuals, total = _invert_network(a, b, iterations, w)
    shape = (a.shape[1], *b.shape[1:])
    return Inversion(
        phase.reshape(shape), residuals.reshape(shape), total.reshape(b.shape[1:])
    )


def velocity(
    days: ArrayLike, stack: ArrayLike, weights: ArrayLike | None = None
) -> np.ndarray:
    """Fit velocities per 365.25 days to a stack of displacement images on CPU.

    Weights multiply the unsquared residual as in `numpy.polyfit`. Return
    NaN for a pixel with fewer than two distinct weighted dates.
    """
    t = np.ascontiguousarray(days, dtype=np.float64)
    values = np.ascontiguousarray(stack, dtype=np.float32)
    if t.ndim != 1 or values.ndim != 3 or len(t) != values.shape[0]:
        raise ValueError("Expected one time per displacement image")
    w = None if weights is None else np.ascontiguousarray(weights, dtype=np.float32)
    return _velocity(t, values, w).reshape(values.shape[1:])
