"""Share a single SLC read between PS selection and phase linking."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product
from math import gcd
from pathlib import Path
from typing import TYPE_CHECKING
from zlib import crc32

import numpy as np
import rasterio
from rasterio.windows import Window

from dolphin import io, ps
from dolphin._native import dolphin_core
from dolphin.io._core import FileInfo, _create_dataset
from dolphin.ps._amp_dispersion import FILE_DTYPES, REPACK_OPTIONS

if TYPE_CHECKING:
    from .config import DisplacementWorkflow


class InlinePS:
    """Produce the same PS files and rounded GLRT inputs in a single tile pass.

    This only applies when the PS and phase stacks contain the same dates.
    A haloed phase block starts at the previous block's start plus the
    stride-aligned block size. Write that many rows and columns once, and
    include trailing partial stride cells in the final PS block.
    """

    def __init__(
        self,
        cfg: DisplacementWorkflow,
        shape: tuple[int, int],
        nodata: np.ndarray | None,
    ) -> None:
        opts = cfg.ps_options
        self.threshold = opts.amp_dispersion_threshold
        self.zstd_level = cfg.output_options.phase_zstd_level
        self.outputs = {
            "ps": opts._output_file,
            "amp_dispersion": opts._amp_dispersion_file,
            "amp_mean": opts._amp_mean_file,
        }
        self.shape = shape
        stride = cfg.output_options.strides
        self.block = cfg.worker_settings.block_shape
        self.steps = tuple(
            b // s * s for b, s in zip(self.block, (stride.y, stride.x), strict=True)
        )
        self.covered = (
            shape[0] // stride.y * stride.y,
            shape[1] // stride.x * stride.x,
        )
        # EagerLoader skips entire PS tiles outside the footprint. The phase
        # grid has different boundaries, so retain this decision in the halos.
        self.skipped = {
            (rows.start, cols.start)
            for rows, cols in io.iter_blocks(shape, self.block)
            if nodata is not None and nodata[rows, cols].all()
        }

    def setup(
        self, folder: Path, like: Path, *, create: dict[Path, FileInfo] | None = None
    ) -> None:
        """Stage all three files in the atomic ministack workspace."""
        self.files = {k: folder / p.name for k, p in self.outputs.items()}
        self._checks: dict[str, list[tuple[Window, int]]] = {k: [] for k in self.files}
        # A 384-row update otherwise replaces half of a 256-row tile a second
        # time. Use complete tiles when the step admits a practical TIFF size.
        tile = gcd(*self.steps)
        if tile % 16 or not 64 <= tile <= 512:
            tile = 256
        for k, path in self.files.items():
            options = io.get_gtiff_options(
                chunk_size=tile,
                compression_type="zstd" if self.zstd_level is not None else "lzw",
                zlevel=self.zstd_level,
                predictor=REPACK_OPTIONS[k].get("predictor"),
            )
            info = FileInfo.from_user_inputs(
                arr=None,
                like_filename=like,
                output_name=path,
                nbands=1,
                dtype=FILE_DTYPES[k],
                nodata=ps.NODATA_VALUES[k],
                options=[f"{key.upper()}={value}" for key, value in options.items()],
            )
            if create is None:
                _create_dataset(path, info).FlushCache()
            else:
                create[path] = info

    def read_slices(self, rows: slice, cols: slice) -> tuple[slice, slice]:
        """Include any trailing partial stride once, for PS output only."""
        if rows.stop == self.covered[0]:
            rows = slice(rows.start, self.shape[0])
        if cols.stop == self.covered[1]:
            cols = slice(cols.start, self.shape[1])
        return rows, cols

    def _ps_tiles(self, rows: slice, cols: slice) -> Iterator[tuple[int, int]]:
        h, w = self.block
        return product(
            range(rows.start // h * h, rows.stop, h),
            range(cols.start // w * w, cols.stop, w),
        )

    def can_skip(self, rows: slice, cols: slice) -> bool:
        """Skip SLC I/O only when the full window intersects skipped PS tiles alone."""
        # A phase mask can end partway through an original PS tile. Its
        # remaining amplitude samples must still be published, even at the
        # unlooked edges. Untouched GTiff pixels default to the band nodata.
        return bool(self.skipped) and all(
            tile in self.skipped
            for tile in self._ps_tiles(*self.read_slices(rows, cols))
        )

    def process(
        self,
        data: np.ndarray,
        rows: slice,
        cols: slice,
        writer: io.BackgroundBlockWriter,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Write non-overlapping PS tiles and return the haloed phase inputs."""
        mean, dispersion, selected = dolphin_core().calc_ps_block(
            np.abs(data), self.threshold
        )
        y, x = rows.start, cols.start
        ny, nx = data.shape[1:]
        if self.skipped:
            h, w = self.block
            for i, j in self._ps_tiles(*self.read_slices(rows, cols)):
                if (i, j) in self.skipped:
                    key = (
                        slice(max(i - y, 0), i + h - y),
                        slice(max(j - x, 0), j + w - x),
                    )
                    mean[key] = dispersion[key] = 0
                    selected[key] = False

        # Preserve the original selection before rounding. The next stage
        # normally reads both amplitude rasters after TIFF mantissa rounding.
        mask = selected.astype(np.uint8)
        mask[dispersion == 0] = ps.NODATA_VALUES["ps"]
        core = (
            slice(None, ny if rows.stop == self.covered[0] else self.steps[0]),
            slice(None, nx if cols.stop == self.covered[1] else self.steps[1]),
        )

        def queue(name: str, values: np.ndarray) -> None:
            # Detach the block before replacing zeros by NaNs for the GLRT.
            block = values[core].copy()
            window = Window(x, y, block.shape[1], block.shape[0])
            self._checks[name].append((window, crc32(block)))
            writer.queue_write(block, self.files[name], y, x)

        queue("ps", mask)
        for name, values in (("amp_mean", mean), ("amp_dispersion", dispersion)):
            io.round_mantissa(values, keep_bits=REPACK_OPTIONS[name]["keep_bits"])
            queue(name, values)
            values[values == 0] = np.nan
        trim = (slice(None, rows.stop - y), slice(None, cols.stop - x))
        return selected[trim], mean[trim], (dispersion[trim] * mean[trim]) ** 2

    def finish(self) -> None:
        """Verify each written window before publishing any of the three rasters."""
        # The queued samples already have their final precision and compression.
        # A partially lost tile can still decode, so check its values as well.
        for name, path in self.files.items():
            with rasterio.open(path) as src:
                for window, expected in self._checks[name]:
                    if crc32(src.read(1, window=window)) != expected:
                        raise RuntimeError(f"PS read-back mismatch in {path}, {window}")
        # The mask signals a finished PS pass and must be published last.
        for name in ("amp_mean", "amp_dispersion", "ps"):
            self.files[name].replace(self.outputs[name])
