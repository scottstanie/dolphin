"""Conditional decorrelation uncertainty following Olsen et al. (2023), §3."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio as rio
from numpy.lib.stride_tricks import sliding_window_view
from osgeo import gdal
from rasterio.windows import Window

from dolphin import io

from .config import EnsembleOptions
from .segment import check_grid


def _sample_block(
    padded: np.ndarray,
    half_window: tuple[int, int],
    generators: Sequence[np.random.Generator],
    gaussian_sigma: tuple[float, float] | None = None,
) -> np.ndarray:
    """Draw (member, date, row, column) SLCs from a halo-padded stack.

    At each pixel let B contain one row of neighboring complex SLC values
    per acquisition, weighted by the square root of the spatial kernel.
    The local SCM is (D B)(D B)^H, where D
    scales each row to unit norm. Thus D B z has the desired covariance
    for circular complex Gaussian z, even for rank-deficient SCMs. Both D
    and the common Gaussian scale cancel on phase normalization. Use the
    original amplitude at the center, including zero for missing samples.
    """
    y, x = half_window
    samples = np.where(np.isfinite(padded), padded, 0).astype(np.complex64)
    patches = sliding_window_view(samples, (2 * y + 1, 2 * x + 1), axis=(1, 2))
    nt, height, width = patches.shape[:3]
    factor = np.ascontiguousarray(patches.transpose(1, 2, 0, 3, 4)).reshape(
        height * width, nt, -1
    )
    noise = np.stack(
        [
            rng.standard_normal(
                (height * width, factor.shape[-1], 2), dtype=np.float32
            ).view(np.complex64)[..., 0]
            for rng in generators
        ],
        axis=-1,
    )
    if gaussian_sigma is not None:
        # Scale the noise by sqrt(kernel), giving B diag(kernel) B^H
        # before row normalization. Kernel mass cancels along with D.
        sy, sx = gaussian_sigma
        dy, dx = np.ogrid[-y : y + 1, -x : x + 1]
        weights = np.exp(-0.25 * ((dy / sy) ** 2 + (dx / sx) ** 2))
        noise *= weights.astype(np.float32).reshape(1, -1, 1)
    draws = (
        (factor @ noise).transpose(2, 1, 0).reshape(len(generators), nt, height, width)
    )
    modulus = np.abs(draws)
    np.divide(draws, modulus, out=draws, where=modulus > 0)
    draws *= np.abs(samples[:, y : y + height, x : x + width])
    return draws


def simulate_stacks(
    files: Sequence[Path],
    output_dir: Path,
    options: EnsembleOptions,
    *,
    subdataset: str | None = None,
    file_date_fmt: str = "%Y%m%d",
    member_indices: range | None = None,
) -> list[list[Path]]:
    """Sample all members once, before slicing the stack into time segments.

    Keep one multiband GeoTIFF open per member, then expose each date via a
    single-band VRT. The read halo avoids seams and is zero-padded outside
    the input grid. Each member has its own deterministic random stream.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    reader = io.VRTStack(
        files,
        outfile=output_dir / "observed.vrt",
        sort_files=False,
        subdataset=subdataset,
        file_date_fmt=file_date_fmt,
    )
    if member_indices is None:
        member_indices = range(options.n_members)
    generators = [np.random.default_rng([options.seed, i]) for i in member_indices]
    stacks = [output_dir / f"member_{i:03d}" / "stack.tif" for i in member_indices]
    y, x = options.half_window.y, options.half_window.x
    with ExitStack() as context:
        src = context.enter_context(rio.open(reader.outfile))
        if not src.dtypes[0].startswith("complex"):
            raise ValueError("Simulation requires complex SLCs")
        writers = []
        for p in stacks:
            p.parent.mkdir(exist_ok=True)
            writers.append(
                context.enter_context(
                    rio.open(
                        p,
                        "w",
                        driver="GTiff",
                        width=src.width,
                        height=src.height,
                        count=src.count,
                        dtype="complex64",
                        crs=src.crs,
                        transform=src.transform,
                        tiled=True,
                        blockxsize=64,
                        blockysize=64,
                        interleave="band",
                        nodata=0,
                        BIGTIFF="IF_SAFER",
                    )
                )
            )
        for rows, cols in io.iter_blocks(src.shape, (64, 64)):
            block = Window.from_slices(rows, cols)
            expanded = Window(
                block.col_off - x,
                block.row_off - y,
                block.width + 2 * x,
                block.height + 2 * y,
            )
            window = expanded.crop(src.height, src.width)
            data = src.read(window=window, masked=True, out_dtype="complex64").filled(0)
            padded = np.zeros(
                (src.count, int(expanded.height), int(expanded.width)), np.complex64
            )
            r, c = (
                int(window.row_off - expanded.row_off),
                int(window.col_off - expanded.col_off),
            )
            padded[:, r : r + data.shape[1], c : c + data.shape[2]] = data
            draws = _sample_block(padded, (y, x), generators, options.gaussian_sigma)
            for dst, draw in zip(writers, draws, strict=True):
                dst.write(draw, window=block)

    result = []
    for stack in stacks:
        paths = []
        ds = gdal.Open(str(stack))
        for band, original in enumerate(files, start=1):
            path = stack.parent / original.with_suffix(".vrt").name
            gdal.Translate(str(path), ds, format="VRT", bandList=[band])
            paths.append(path)
        ds = None
        result.append(paths)
    return result


def summarize_ensemble(
    observed: Sequence[Path],
    members: Sequence[Sequence[Path]],
    output_dir: Path,
    block_shape: tuple[int, int] = (256, 256),
) -> tuple[list[Path], list[Path]]:
    """Write sample deviations and valid-member counts, excluding the real run."""
    if len(members) < 2:
        raise ValueError("Sample standard deviation needs at least two members")
    output_dir.mkdir(exist_ok=True, parents=True)
    std_paths, count_paths = [], []
    for template, *paths in zip(observed, *members, strict=True):
        if any(p.name != template.name for p in paths):
            raise ValueError("Mismatched ensemble products")
        check_grid([template, *paths])
        std_path = output_dir / f"{template.stem}_std.tif"
        count_path = output_dir / f"{template.stem}_count.tif"
        with ExitStack() as context:
            sources = [context.enter_context(rio.open(p)) for p in paths]
            src = sources[0]
            profile = {
                "driver": "GTiff",
                "count": 1,
                "crs": src.crs,
                "transform": src.transform,
                "height": src.height,
                "width": src.width,
                "tiled": True,
                "compress": "deflate",
            }
            std = context.enter_context(
                rio.open(std_path, "w", dtype="float32", nodata=np.nan, **profile)
            )
            count = context.enter_context(
                rio.open(count_path, "w", dtype="uint32", nodata=0, **profile)
            )
            if src.units[0]:
                std.set_band_unit(1, src.units[0])
            for rows, cols in io.iter_blocks(src.shape, block_shape):
                win = Window.from_slices(rows, cols)
                values = np.ma.masked_invalid(
                    np.ma.stack([s.read(1, window=win, masked=True) for s in sources])
                )
                n = values.count(axis=0)
                spread = values.std(axis=0, ddof=1, dtype=np.float64).filled(np.nan)
                std.write(
                    np.where(n >= 2, spread, np.nan).astype(np.float32), 1, window=win
                )
                count.write(n.astype(np.uint32), 1, window=win)
        std_paths.append(std_path)
        count_paths.append(count_path)
    return std_paths, count_paths
