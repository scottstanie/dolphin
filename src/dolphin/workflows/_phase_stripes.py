"""Assemble packed linked phases without partial TIFF updates."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dolphin import io

# One full tile row of 25 dates across 3,442 columns is about 168 MiB.
# Bound live assembly memory independently of GDAL's cache and worker queues.
_MAX_BYTES = 384 * 1024**2


def can_stream(n: int, shape: tuple[int, int], block_rows: int) -> bool:
    """Check the maximum number of tile rows touched by an unaligned step."""
    height, width = shape
    step = io.DEFAULT_TILE_SHAPE[0]
    # The first sample may lie in the final row of a TIFF tile.
    rows = min(height, ((block_rows + step - 2) // step + 1) * step)
    # Keep room among the 64 handles for PS rasters and diagnostics.
    return 0 < n <= 48 and n * rows * width * np.dtype("c8").itemsize <= _MAX_BYTES


class PhaseStripes:
    """Stage full-width tile rows of linked phases in submission order."""

    def __init__(self, files: list[Path], shape: tuple[int, int]) -> None:
        self.files = files
        self.height, self.width = shape
        self.pending: dict[int, list[np.ndarray]] = {}
        self.last_row = 0

    def add(
        self, writer: io.BackgroundBlockWriter, y: int, x: int, phases: np.ndarray
    ) -> None:
        """Fold the unpadded output into the pending rows and release completed ones."""
        n, rows, cols = phases.shape
        if y < self.last_row:
            raise ValueError("Linked phase blocks must be ordered by row")
        if (
            n != len(self.files)
            or x < 0
            or x + cols > self.width
            or y + rows > self.height
        ):
            raise ValueError("Invalid linked phase block")
        self.last_row = y
        step = io.DEFAULT_TILE_SHAPE[0]
        for start in list(self.pending):
            if start + step <= y:
                self._emit(writer, start)
        for start in range(y // step * step, y + rows, step):
            if start not in self.pending:
                shape = (min(self.height - start, step), self.width)
                # Separate allocations let the writer release each date independently.
                self.pending[start] = [np.zeros(shape, "c8") for _ in self.files]
            a = max(start, y)
            b = min(start + step, y + rows)
            for dest, plane in zip(self.pending[start], phases, strict=True):
                dest[a - start : b - start, x : x + cols] = plane[a - y : b - y]

    def _emit(self, writer: io.BackgroundBlockWriter, start: int) -> None:
        for image, path in zip(self.pending.pop(start), self.files, strict=True):
            # Real and imaginary parts use the same rounding rule. A float
            # view lets both pass through the same contiguous operation.
            io.round_mantissa(image.view(np.float32), keep_bits=12)
            writer.queue_write(image, path, start, 0)

    def finish(self, writer: io.BackgroundBlockWriter) -> None:
        """Write the last rows, including a partial row at the bottom edge."""
        for start in list(self.pending):
            self._emit(writer, start)
