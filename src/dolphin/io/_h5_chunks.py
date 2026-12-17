"""Read compressed HDF5 chunks with h5py and decode a phase-linking tile in Rust."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from itertools import product
from math import ceil
from pathlib import Path

import h5py
import numpy as np

from dolphin._native import dolphin_core

from ._readers import VRTStack


def _validate(dataset: h5py.Dataset, shape: tuple[int, int]) -> None:
    """Require the exact filter chain, layout and axis order used by this decoder."""
    props = dataset.id.get_create_plist()
    filters = [props.get_filter(i)[0] for i in range(props.get_nfilters())]
    if (
        dataset.shape != shape
        or dataset.dtype != np.dtype("<c8")
        or not dataset.chunks
        or filters != [h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE]
        or "scale_factor" in dataset.attrs
        or "add_offset" in dataset.attrs
    ):
        raise ValueError(
            "HDF5 chunk reading requires unscaled little-endian complex64 "
            "with shuffle followed by gzip. Use the default GDAL reader."
        )
    h, w = dataset.chunks
    if dataset.id.get_num_chunks() != ceil(shape[0] / h) * ceil(shape[1] / w):
        raise ValueError("Use the default GDAL reader for sparse HDF5 datasets")
    if any(len(dim) != 1 for dim in dataset.dims):
        raise ValueError("HDF5 chunk reading requires explicit x and y coordinates")
    y, x = (dim[0] for dim in dataset.dims)
    if not (y[0] > y[-1] and x[0] < x[-1]):
        raise ValueError("Use the default GDAL reader for a flipped axis")


def _read_payloads(datasets: list[h5py.Dataset], ys: range, xs: range) -> list[bytes]:
    """Fetch raw chunks in date-major order before parallel decompression."""
    chunks = []
    for ds in datasets:
        for y in ys:
            for x in xs:
                mask, chunk = ds.id.read_direct_chunk((y, x))
                if mask:
                    raise ValueError(
                        f"HDF5 chunk skipped a required filter in {ds.file.filename} "
                        f"{ds.name} at row {y}, column {x}"
                    )
                chunks.append(chunk)
    return chunks


@contextmanager
def open_h5_windows(
    vrt: VRTStack,
) -> Iterator[Callable[[slice, slice], np.ndarray]]:
    """Yield a reader for one complete, local HDF5 ministack.

    The VRT remains authoritative for georeferencing. HDF5 reads and indexes
    the raw chunks, including their padding. Rayon handles only decompression,
    byte unshuffling and cropping to the requested window.
    """
    if not vrt.subdataset or not all(
        Path(path).suffix.lower() in (".h5", ".nc") for path in vrt.file_list
    ):
        raise ValueError("HDF5 chunk reading needs a stack of local HDF5 subdatasets")
    core = dolphin_core()
    decode = core.decode_h5_chunks
    n, height, width = vrt.shape
    with ExitStack() as handles:
        datasets: list[h5py.Dataset] = []
        for path in vrt.file_list:
            f = handles.enter_context(h5py.File(path, "r"))
            data = f[vrt.subdataset]
            _validate(data, (height, width))
            if datasets and datasets[0].chunks != data.chunks:
                raise ValueError("All dates must have the same HDF5 chunk shape")
            datasets.append(data)
        h, w = datasets[0].chunks

        # The right halo of one window commonly shares a whole compressed
        # chunk column with the next read. Scope reuse to this open stack.
        edge: tuple[int, int, int, np.ndarray] | None = None

        def read(rows: slice, cols: slice) -> np.ndarray:
            nonlocal edge
            y0, y1, sy = rows.indices(height)
            x0, x1, sx = cols.indices(width)
            if sy != 1 or sx != 1 or y1 <= y0 or x1 <= x0:
                raise ValueError("A nonempty contiguous HDF5 window is required")
            dy, dx = y0 % h, x0 % w
            ys, xs = range(y0 - dy, y1, h), range(x0 - dx, x1, w)
            shape = (n, y1 - y0, x1 - x0)
            # Limit the live column and avoid copying one for wide reads.
            reuse = (
                dx == 0 and 2 <= len(xs) <= 8 and n * shape[1] * w * 8 <= 24 * 1024**2
            )
            previous, edge = edge, None
            prefix = None
            if reuse and previous is not None and previous[:3] == (y0, y1, x0):
                prefix = previous[3]
                xs = xs[1:]
            chunks = _read_payloads(datasets, ys, xs)
            try:
                if not reuse:
                    return decode(chunks, shape, (h, w), (dy, dx))
                data, column = core.decode_h5_strip(chunks, shape, (h, w), dy, prefix)
            except ValueError:
                # A later read can return different bytes. Isolate the failure
                # in the original batch, requesting only one output sample.
                origins = product(datasets, ys, xs)
                for (ds, y, x), payload in zip(origins, chunks, strict=True):
                    try:
                        decode([payload], (1, 1, 1), (h, w), (0, 0))
                    except ValueError as exc:
                        raise ValueError(
                            f"{exc} in {ds.file.filename} {ds.name} at row {y}, "
                            f"column {x} ({len(payload)} bytes, "
                            f"SHA-256 {sha256(payload).hexdigest()})"
                        ) from exc
                raise
            else:
                edge = (y0, y1, xs[-1], column)
                return data

        # Detect a different GDAL band interpretation or an axis reversal
        # before writing products. Check each date away from the nodata rim.
        rows = slice(height // 3, height // 3 + 8)
        cols = slice(width // 2, width // 2 + 8)
        if not np.array_equal(read(rows, cols), vrt[..., rows, cols], equal_nan=True):
            raise ValueError("HDF5 window differs from GDAL. Disable h5_chunk_reader.")
        yield read
