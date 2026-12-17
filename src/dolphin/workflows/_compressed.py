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
) -> None:
    """Write complete tiles and verify both bands before publishing a ministack."""
    checks = []
    with io.BackgroundBlockWriter(max_open_files=1, max_queue=1) as writer:
        for row, images in _tile_rows(blocks, shape):
            window = Window(0, row, images.shape[2], images.shape[1])
            for band, image in enumerate(images, start=1):
                checks.append((band, window, crc32(image)))
                writer.queue_write(image, path, row, 0, band=band)

    # A tile with lost rows can still be valid compressed data. Check the
    # decoded pixels independently after closing the GDAL update handle.
    with rasterio.open(path) as src:
        for band, window, expected in checks:
            if crc32(src.read(band, window=window)) != expected:
                raise RuntimeError(
                    f"Compressed SLC read-back mismatch in {path}, band {band},"
                    f" {window}"
                )
