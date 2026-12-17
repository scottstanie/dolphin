"""Write both bands of a compressed SLC without revisiting partial TIFF tiles."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple
from zlib import crc32

import numpy as np
import rasterio
from rasterio.windows import Window

from dolphin import io
from dolphin.io._core import FileInfo


class CompressedBlock(NamedTuple):
    """Hold the unpadded full-resolution outputs for one linking block."""

    row: int
    col: int
    slc: np.ndarray
    dispersion: np.ndarray


def _tile_rows(
    blocks: Iterable[CompressedBlock],
    shape: tuple[int, int],
) -> Iterator[tuple[int, np.ndarray]]:
    """Assemble full-width rows of tiles from blocks in processing order.

    Phase windows start after the rounded half-window margin. For example,
    384-row blocks with a six-row margin split a 256-row TIFF tile only six
    rows from its edge. Keep those rows until the next block has filled the
    rest. Unprocessed pixels and margins retain the SLC nodata value of zero.
    """
    height, width = shape
    step = io.DEFAULT_TILE_SHAPE[0]
    pending: dict[int, np.ndarray] = {}
    previous = 0
    for y, x, slc, dispersion in blocks:
        rows, cols = slc.shape
        if y < previous:
            raise ValueError("Compressed SLC blocks must be ordered by row")
        if (
            x < 0
            or y + rows > height
            or x + cols > width
            or slc.shape != dispersion.shape
        ):
            raise ValueError(f"Invalid compressed SLC block at {(y, x)}")
        previous = y
        for start in list(pending):
            if start + step <= y:
                yield start, pending.pop(start)
        for start in range(y // step * step, y + rows, step):
            if start not in pending:
                n = min(height - start, step)
                pending[start] = np.zeros((2, n, width), dtype=np.complex64)
            a = max(start, y)
            b = min(start + step, y + rows)
            dest = pending[start][:, a - start : b - start, x : x + cols]
            dest[0] = slc[a - y : b - y]
            dest[1] = dispersion[a - y : b - y]
    yield from pending.items()


def write_compressed_slc(
    path: Path,
    shape: tuple[int, int],
    blocks: Iterable[CompressedBlock],
    *,
    create: FileInfo | None = None,
) -> None:
    """Write complete tiles and verify both bands before publishing a ministack."""
    checks: dict[tuple[int, int], int] = {}
    with io.BackgroundBlockWriter(
        max_open_files=1,
        max_queue=1,
        create={path: create} if create is not None else None,
    ) as writer:
        for row, images in _tile_rows(blocks, shape):
            for band, image in enumerate(images, start=1):
                checks[band, row] = crc32(image.astype("<c8", copy=False))
                writer.queue_write(image, path, row, 0, band=band)

    height, width = shape
    step = io.DEFAULT_TILE_SHAPE[0]
    # A later read can differ even after the immediate check. Keep the
    # pre-write values with the compressed SLC, separate from its stack plan.
    stripes = range(0, height, step)
    tags = {"STRIPE_ROWS": str(step)}
    blank: dict[int, int] = {}
    for band in (1, 2):
        values = []
        for start in stripes:
            expected = checks.get((band, start))
            if expected is None:
                # Completely skipped tile rows retain their initial zeros.
                rows = min(height - start, step)
                if rows not in blank:
                    blank[rows] = crc32(np.zeros((rows, width), dtype="<c8"))
                expected = blank[rows]
            values.append(f"{expected:08x}")
        tags[f"CRC32_LE_{band}"] = " ".join(values)
    io.set_raster_metadata(path, tags, domain="DOLPHIN_INTEGRITY")

    # A tile with lost rows can still be valid compressed data. Check the
    # decoded pixels independently after closing the GDAL update handle.
    with rasterio.open(path) as src:
        if src.tags(ns="DOLPHIN_INTEGRITY") != tags:
            raise RuntimeError(f"Compressed SLC checksum metadata mismatch in {path}")
        for (band, row), expected in checks.items():
            window = Window(0, row, width, min(height - row, step))
            data = src.read(band, window=window)
            if crc32(data.astype("<c8", copy=False)) != expected:
                raise RuntimeError(
                    f"Compressed SLC read-back mismatch in {path}, band {band},"
                    f" {window}"
                )
