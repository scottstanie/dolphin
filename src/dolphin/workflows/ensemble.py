"""Conditional decorrelation uncertainty following Olsen et al. (2023), §3."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple, Sequence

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
    noise: Sequence[np.random.Generator] | np.ndarray,
    gaussian_sigma: tuple[float, float] | None = None,
    amplitude: str = "matched",
) -> np.ndarray:
    """Draw (member, date, row, column) SLCs from a halo-padded stack.

    At each pixel let B contain one row of neighboring complex SLC values
    per acquisition, weighted by the square root of the spatial kernel.
    The local SCM is (D B)(D B)^H, where D scales each row to unit norm.
    Before amplitude adjustment, B z has covariance proportional to B B^H
    for zero-mean z with covariance proportional to I. The scalar and D
    cancel on phase normalization.

    `noise` selects how z varies in space.

    - Generators, one per member, draw an independent Gaussian z at every
      pixel as in Olsen et al. (2023). Every pixel then counts as an
      independent look, which oversampled data do not provide.
    - An array (member, kernel size) uses the same z everywhere, making the
      draw a convolution of the input with a random kernel. The resulting
      lagged products can carry spatial dependence into the simulation.
      Sharing a kernel also couples distant pixels in the same member.

    `amplitude="observed"` keeps the phase of each draw and the measured
    amplitude on every date. Separating the two lowers coherence, by a factor
    of pi/4 to 1 for the phase alone. `amplitude="matched"` instead applies
    one scale per pixel, restoring its mean observed power. Missing samples
    stay zero in both cases.
    """
    y, x = half_window
    samples = np.where(np.isfinite(padded), padded, 0).astype(np.complex64)
    patches = sliding_window_view(samples, (2 * y + 1, 2 * x + 1), axis=(1, 2))
    nt, height, width = patches.shape[:3]
    size = patches.shape[3] * patches.shape[4]
    weights = None
    if gaussian_sigma is not None:
        # Scale the noise by sqrt(kernel), giving B diag(kernel) B^H
        # before row normalization. Kernel mass cancels along with D.
        sy, sx = gaussian_sigma
        dy, dx = np.ogrid[-y : y + 1, -x : x + 1]
        weights = np.exp(-0.25 * ((dy / sy) ** 2 + (dx / sx) ** 2))
        weights = weights.astype(np.float32).ravel()

    # Always multiply one kernel at a time. BLAS can round a matrix product
    # differently from the matrix-vector product used in a one-member worker.
    # Near zero, normalizing the result can amplify this into a phase change.
    if isinstance(noise, np.ndarray):
        kernels = noise if weights is None else noise * weights
        flat = np.ascontiguousarray(patches).reshape(nt * height * width, size)
        draws = np.empty((len(noise), nt, height, width), dtype=np.complex64)
        for draw, kernel in zip(draws, kernels.astype(np.complex64), strict=True):
            np.matmul(flat, kernel, out=draw.ravel())
    else:
        factor = np.ascontiguousarray(patches.transpose(1, 2, 0, 3, 4)).reshape(
            height * width, nt, size
        )
        values = np.empty((len(noise), height * width, nt), dtype=np.complex64)
        for value, rng in zip(values, noise, strict=True):
            z = rng.standard_normal((height * width, size, 2), dtype=np.float32)
            vector = z.view(np.complex64)
            if weights is not None:
                vector *= weights.reshape(1, -1, 1)
            np.matmul(factor, vector, out=value[..., None])
        draws = values.transpose(0, 2, 1).reshape(len(noise), nt, height, width)

    center = np.abs(samples[:, y : y + height, x : x + width])
    if amplitude == "observed":
        modulus = np.abs(draws)
        np.divide(draws, modulus, out=draws, where=modulus > 0)
        draws *= center
    elif amplitude == "matched":
        draws *= center > 0
        drawn = (draws.real**2 + draws.imag**2).sum(axis=1)
        scale = np.zeros_like(drawn)
        np.divide((center**2).sum(axis=0), drawn, out=scale, where=drawn > 0)
        draws *= np.sqrt(scale)[:, None]
    else:
        raise ValueError(f"Unknown amplitude mode {amplitude}")
    return draws


def shared_noise(
    generators: Sequence[np.random.Generator], half_window: tuple[int, int]
) -> np.ndarray:
    """Draw one unit-modulus noise vector per member for `_sample_block`.

    Random phases with fixed modulus keep the kernel energy constant.
    """
    size = (2 * half_window[0] + 1) * (2 * half_window[1] + 1)
    phase = np.stack([rng.random(size, dtype=np.float32) for rng in generators])
    return np.exp(2j * np.pi * phase).astype(np.complex64)


class InputCache(NamedTuple):
    """Describe one workflow's read-only simulation input and grid."""

    files: tuple[Path, ...]
    subdataset: str | None
    vrt: Path
    samples: Path


def cache_input_stack(
    files: Sequence[Path],
    directory: Path,
    *,
    subdataset: str | None = None,
    file_date_fmt: str = "%Y%m%d",
) -> InputCache:
    """Decode observed SLCs once for simulation workers sharing a scratch directory.

    Read each date in strips, using the same VRT mask and complex64 conversion as
    `simulate_stacks`. This avoids repeatedly opening every input and decoding
    overlapping tiles for every 64 by 64 simulation block. The caller owns the
    private directory and must keep it until the last worker has finished.
    """
    reader = io.VRTStack(
        files,
        outfile=directory / "observed_stack.vrt",
        sort_files=False,
        subdataset=subdataset,
        file_date_fmt=file_date_fmt,
    )
    path = directory / "observed.c8"
    with rio.open(reader.outfile) as src, path.open("xb") as dst:
        if not src.dtypes[0].startswith("complex"):
            raise ValueError("Simulation requires complex SLCs")
        # Bound the temporary array to roughly 32 MiB or a single wide row.
        rows = max(1, (32 * 1024**2) // (8 * src.width))
        for band in src.indexes:
            for row in range(0, src.height, rows):
                window = Window(0, row, src.width, min(rows, src.height - row))
                data = src.read(band, window=window, masked=True, out_dtype="complex64")
                data.filled(0).tofile(dst)
    return InputCache(tuple(files), subdataset, reader.outfile, path)


def simulate_stacks(
    files: Sequence[Path],
    output_dir: Path,
    options: EnsembleOptions,
    *,
    subdataset: str | None = None,
    file_date_fmt: str = "%Y%m%d",
    member_indices: Sequence[int] | None = None,
    input_cache: InputCache | None = None,
) -> list[list[Path]]:
    """Sample all members once, before slicing the stack into time segments.

    Keep one multiband GeoTIFF open per member, then expose each date via a
    single-band VRT. The read halo avoids seams and is zero-padded outside
    the input grid. Each member has its own deterministic random stream, so
    calls for disjoint `member_indices` can run at the same time and give
    the same stacks as one call for all of them.
    Pass the same `input_cache` from `cache_input_stack` to each worker to
    share decoded input. The draw order, padding and masks are unchanged.
    """
    if member_indices is None:
        member_indices = range(options.n_members)
    generators = [np.random.default_rng([options.seed, i]) for i in member_indices]
    stacks = [output_dir / f"member_{i:03d}" / "stack.tif" for i in member_indices]
    for p in stacks:
        p.parent.mkdir(parents=True, exist_ok=True)
    if input_cache is None:
        # Concurrent calls share `output_dir`, so keep the input VRT private.
        source = io.VRTStack(
            files,
            outfile=stacks[0].parent / "observed_stack.vrt",
            sort_files=False,
            subdataset=subdataset,
            file_date_fmt=file_date_fmt,
        ).outfile
    else:
        if input_cache.files != tuple(files) or input_cache.subdataset != subdataset:
            raise ValueError("Cached simulation inputs must match the ordered SLCs")
        source = input_cache.vrt
    y, x = options.half_window.y, options.half_window.x
    noise: Sequence[np.random.Generator] | np.ndarray = generators
    if options.noise == "shared":
        noise = shared_noise(generators, (y, x))
    with ExitStack() as context:
        src = context.enter_context(rio.open(source))
        if not src.dtypes[0].startswith("complex"):
            raise ValueError("Simulation requires complex SLCs")
        cached = None
        if input_cache is not None:
            cached = np.memmap(
                input_cache.samples,
                mode="r",
                dtype=np.complex64,
                shape=(src.count, src.height, src.width),
            )
        writers = []
        for p in stacks:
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
            if cached is None:
                data = src.read(
                    window=window, masked=True, out_dtype="complex64"
                ).filled(0)
            else:
                row_slice, col_slice = window.toslices()
                data = cached[:, row_slice, col_slice]
            padded = np.zeros(
                (src.count, int(expanded.height), int(expanded.width)), np.complex64
            )
            r, c = (
                int(window.row_off - expanded.row_off),
                int(window.col_off - expanded.col_off),
            )
            padded[:, r : r + data.shape[1], c : c + data.shape[2]] = data
            draws = _sample_block(
                padded, (y, x), noise, options.gaussian_sigma, options.amplitude
            )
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
    *,
    jackknife: bool = False,
) -> tuple[list[Path], list[Path]]:
    """Write sample deviations and valid-member counts, excluding the real run.

    With `jackknife`, report the conventional delete-a-group spread
    `sqrt((G - 1) / G * sum((x - mean) ** 2))` only where all G groups
    contribute. Serial dependence and unequal groups can affect calibration.
    """
    if len(members) < 2:
        raise ValueError("Sample standard deviation needs at least two members")
    suffix = "jackknife_std" if jackknife else "std"
    output_dir.mkdir(exist_ok=True, parents=True)
    std_paths, count_paths = [], []
    for template, *paths in zip(observed, *members, strict=True):
        if any(p.name != template.name for p in paths):
            raise ValueError("Mismatched ensemble products")
        check_grid([template, *paths])
        std_path = output_dir / f"{template.stem}_{suffix}.tif"
        count_path = std_path.with_name(std_path.name.replace("std", "count"))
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
                valid = n >= 2
                if jackknife:
                    groups = len(members)
                    valid = n == groups
                    spread = spread * (groups - 1) / np.sqrt(groups)
                std.write(
                    np.where(valid, spread, np.nan).astype(np.float32), 1, window=win
                )
                count.write(n.astype(np.uint32), 1, window=win)
        std_paths.append(std_path)
        count_paths.append(count_path)
    return std_paths, count_paths
