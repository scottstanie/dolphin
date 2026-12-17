"""Module for computing phase similarity between complex interferogram pixels.

Uses metric from [@Wang2022AccuratePersistentScatterer] for similarity.
"""

from __future__ import annotations

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike

from dolphin._native import dolphin_core
from dolphin._types import PathOrStr, PhaseLinkBackend

logger = logging.getLogger("dolphin")


def phase_similarity(x1: ArrayLike, x2: ArrayLike) -> float:
    """Compute the mean phase similarity of two complex vectors."""
    from dolphin._similarity_numba import phase_similarity as compute

    return compute(x1, x2)


def median_similarity(
    ifg_stack: ArrayLike,
    search_radius: int,
    mask: ArrayLike | None = None,
    *,
    backend: PhaseLinkBackend = "jax",
    cubecl_device: int = 0,
):
    """Compute the median similarity of each pixel and its neighbors.

    Resulting similarity matches Equation (5) of [@Wang2022AccuratePersistentScatterer]

    Parameters
    ----------
    ifg_stack : ArrayLike
        3D stack of complex interferograms, or floating point phase.
        Shape is (n_ifg, rows, cols)
    search_radius: int
        maximum radius (in pixels) to search for neighbors when comparing each pixel.
    mask: ArrayLike (optional)
        Array of mask from True/False indicating whether to include the pixel (True)
        or ignore it (False).
    backend : str, optional
        Choose Dolphin's existing implementation, Rust CPU, or CubeCL.
    cubecl_device : int, optional
        Index among visible CUDA devices. Metal uses zero.

    Returns
    -------
    np.ndarray
        2D array (shape (rows, cols)) of the median similarity at each pixel.

    """
    return _create_loop_and_run(
        ifg_stack=ifg_stack,
        search_radius=search_radius,
        mask=mask,
        backend=backend,
        cubecl_device=cubecl_device,
        func=np.nanmedian,
    )


def max_similarity(
    ifg_stack: ArrayLike,
    search_radius: int,
    mask: ArrayLike | None = None,
    *,
    backend: PhaseLinkBackend = "jax",
    cubecl_device: int = 0,
):
    """Compute the maximum similarity of each pixel and its neighbors.

    Resulting similarity matches Equation (6) of [@Wang2022AccuratePersistentScatterer]

    Parameters
    ----------
    ifg_stack : ArrayLike
        3D stack of complex interferograms, or floating point phase.
        Shape is (n_ifg, rows, cols)
    search_radius: int
        maximum radius (in pixels) to search for neighbors when comparing each pixel.
    mask: ArrayLike (optional)
        Array of mask from True/False indicating whether to include the pixel (True)
        or ignore it (False).
    backend : str, optional
        Choose Dolphin's existing implementation, Rust CPU, or CubeCL.
    cubecl_device : int, optional
        Index among visible CUDA devices. Metal uses zero.

    Returns
    -------
    np.ndarray
        2D array (shape (rows, cols)) of the maximum similarity for any neighbor
        at a pixel.

    """
    return _create_loop_and_run(
        ifg_stack=ifg_stack,
        search_radius=search_radius,
        mask=mask,
        backend=backend,
        cubecl_device=cubecl_device,
        func=np.nanmax,
    )


def _create_loop_and_run(
    ifg_stack: ArrayLike,
    search_radius: int,
    mask: ArrayLike | None,
    func: Callable[[ArrayLike], np.ndarray],
    backend: PhaseLinkBackend = "jax",
    cubecl_device: int = 0,
):
    if backend != "jax":
        return dolphin_core().similarity(
            ifg_stack,
            get_circle_idxs(search_radius),
            mask,
            median=func is np.nanmedian,
            backend=backend,
            cubecl_device=cubecl_device,
        )
    _n_ifg, rows, cols = ifg_stack.shape
    # A missing acquisition makes every comparison to this history NaN.
    # Exclude it before CUDA counts neighbors for its median or maximum.
    total = np.sum(ifg_stack, axis=0)
    valid = np.isfinite(total) & (total != 0)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (rows, cols):
            raise ValueError(f"{ifg_stack.shape = }, but {mask.shape = }")
        valid &= mask
    if not np.iscomplexobj(ifg_stack):
        unit_ifgs = np.exp(1j * ifg_stack)
    else:
        unit_ifgs = np.exp(1j * np.angle(ifg_stack))
    out_similarity = np.full((rows, cols), fill_value=np.nan, dtype="float32")

    idxs = get_circle_idxs(search_radius)

    from dolphin._similarity_numba import _make_loop_function, _run_gpu
    from dolphin.utils import gpu_is_available

    if gpu_is_available():
        return _run_gpu(unit_ifgs, idxs, valid, out_similarity, func)
    loop_func = _make_loop_function(func)
    return loop_func(unit_ifgs, idxs, valid, out_similarity)


def get_circle_idxs(
    max_radius: int, min_radius: int = 0, sort_output: bool = True
) -> np.ndarray:
    """Get the relative indices of neighboring pixels in a circle.

    Adapted from c++ version of `psps` package:
    https://github.com/UT-Radar-Interferometry-Group/psps/blob/a15d458817fe7d06a6edaa0b3208ea78bc4782e7/src/cpp/similarity.cpp#L16
    """
    # using the mid-point circle drawing algorithm to search for neighboring PS pixels
    # # code adapted from "https://www.geeksforgeeks.org/mid-point-circle-drawing-algorithm/"
    visited = np.zeros((max_radius, max_radius), dtype=bool)
    visited[0][0] = True

    indices = []
    for r in range(1, max_radius):
        x = r
        y = 0
        p = 1 - r
        if r > min_radius:
            indices.append([r, 0])
            indices.append([-r, 0])
            indices.append([0, r])
            indices.append([0, -r])

        visited[r][0] = True
        visited[0][r] = True
        # flag > 0 means there are holes between concentric circles
        flag = 0
        while x > y:
            # do not need to fill holes
            if flag == 0:
                y += 1
                if p <= 0:
                    # Mid-point is inside or on the perimeter
                    p += 2 * y + 1
                else:
                    # Mid-point is outside the perimeter
                    x -= 1
                    p += 2 * y - 2 * x + 1

            else:
                flag -= 1

            # All the perimeter points have already been visited
            if x < y:
                break

            while not visited[x - 1][y]:
                x -= 1
                flag += 1

            visited[x][y] = True
            visited[y][x] = True
            if r > min_radius:
                indices.append([x, y])
                indices.append([-x, -y])
                indices.append([x, -y])
                indices.append([-x, y])

                if x != y:
                    indices.append([y, x])
                    indices.append([-y, -x])
                    indices.append([y, -x])
                    indices.append([-y, x])

            if flag > 0:
                x += 1

    if sort_output:
        # Sorting makes it run faster, better data access patterns
        return np.array(sorted(indices))
    else:
        # Indices run from middle outward
        return np.array(indices)


def create_similarities(
    ifg_file_list: Sequence[PathOrStr],
    output_file: PathOrStr,
    search_radius: int = 7,
    sim_type: Literal["median", "max"] = "median",
    block_shape: tuple[int, int] = (512, 512),
    num_threads: int = 5,
    add_overviews: bool = True,
    nearest_n: int | None = None,
    backend: PhaseLinkBackend = "jax",
    cubecl_device: int = 0,
) -> None:
    """Create a similarity raster from a stack of interferograms.

    Parameters
    ----------
    ifg_file_list : Sequence[PathOrStr]
        Paths to input interferograms
    output_file : PathOrStr
        Output raster path
    search_radius : int, optional
        Maximum radius to search for pixels, by default 7
    sim_type : str, optional
        Type of similarity function to run, by default "median"
        Choices: "median", "max"
    block_shape : tuple[int, int], optional
        Size of blocks to process at one time from `ifg_file_list`
        by default (512, 512)
    num_threads : int, optional
        Number of parallel blocks to process, by default 5
    add_overviews : bool, optional
        Whether to create overviews in `output_file` by default True
    nearest_n : int, optional
        If provided, reform the nearest N interferograms before computing similarity.
    backend : str, optional
        Choose Dolphin's existing implementation, Rust CPU, or CubeCL.
    cubecl_device : int, optional
        Index among visible CUDA devices. Metal uses zero.

    """
    from dolphin._overviews import Resampling, create_image_overviews
    from dolphin.io import BackgroundRasterWriter, VRTStack, process_blocks
    from dolphin.timeseries import get_incidence_matrix

    if Path(output_file).exists():
        logger.info(f"{output_file} exists, skipping")
        return

    if sim_type == "median":
        sim_function = median_similarity
    elif sim_type == "max":
        sim_function = max_similarity
    else:
        raise ValueError(f"Unrecognized {sim_type = }")

    if backend == "jax" and nearest_n is not None:
        incidence_matrix = get_incidence_matrix(
            _create_nearest_n_pairs(len(ifg_file_list) + 1, n=nearest_n)
        )
        assert incidence_matrix.shape[1] == len(ifg_file_list)
    else:
        incidence_matrix = None

    def calc_sim(readers, rows, cols):
        block = readers[0][:, rows, cols]
        if not np.any(block) or np.isnan(block).all():
            return np.full(block.shape[-2:], np.nan, dtype=np.float32), rows, cols

        if incidence_matrix is not None:
            block = _calc_nearest_diffs(block, incidence_matrix)

        if backend == "jax":
            out_avg = sim_function(ifg_stack=block, search_radius=search_radius)
        else:
            out_avg = dolphin_core().similarity(
                block,
                get_circle_idxs(search_radius),
                median=sim_type == "median",
                nearest_n=nearest_n,
                backend=backend,
                cubecl_device=cubecl_device,
            )
        logger.debug(f"{rows = }, {cols = }, {block.shape = }, {out_avg.shape = }")
        return out_avg, rows, cols

    # The linked phases move when a ministack is published. Keep their index
    # private and only publish the similarity TIFF once all tiles are on disk.
    output = Path(output_file)
    with TemporaryDirectory(dir=output.parent) as tmp:
        reader = VRTStack(ifg_file_list, outfile=Path(tmp) / "sim_inputs.vrt")
        result = Path(tmp) / "similarity.tif"
        with BackgroundRasterWriter(
            result,
            like_filename=ifg_file_list[0],
            dtype="float32",
            driver="GTiff",
            nodata=np.nan,
        ) as writer:
            process_blocks(
                [reader],
                writer,
                func=calc_sim,
                block_shape=block_shape,
                overlaps=(search_radius, search_radius),
                num_threads=num_threads,
            )
        if add_overviews:
            create_image_overviews(result, resampling=Resampling.AVERAGE)
        result.replace(output)


def _calc_nearest_diffs(block, incidence_matrix) -> np.ndarray:
    # Multiply the single-ref data by tall and skinny A matrix
    # to give the nearest-n differences
    num_imgs, rows, cols = block.shape
    block_mask = np.nan_to_num(block).sum(axis=0) == 0
    m, num_imgs = incidence_matrix.shape
    phase = np.angle(block) if np.iscomplexobj(block) else block
    columns = np.dot(incidence_matrix, phase.reshape(num_imgs, -1))
    block = columns.reshape(m, rows, cols)
    block[:, block_mask] = np.nan
    return np.exp(1j * block)


def _create_nearest_n_pairs(num_files: int, n: int = 3) -> list[tuple[int, int]]:
    """Create nearest-n interferogram pair indices for a list of `num_files` inputs."""
    ijs = []
    for i in range(num_files):
        for j in range(i + 1, i + n + 1):
            if j >= num_files:
                continue
            ijs.append((i, j))
    return ijs
