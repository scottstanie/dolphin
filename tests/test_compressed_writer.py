"""Exercise the compressed SLC writer on unaligned full-resolution windows."""

from pathlib import Path

import numpy as np
import pytest
import rasterio

from dolphin import io
from dolphin.workflows._compressed import (
    CompressedBlock,
    _tile_rows,
    write_compressed_slc,
)


def _create(path: Path, shape: tuple[int, int], zstd: int | None) -> None:
    io.write_arr(
        arr=None,
        output_name=path,
        shape=shape,
        dtype=np.complex64,
        nbands=2,
        nodata=0,
        options=io.zstd_options(zstd),
    )


@pytest.mark.parametrize("zstd", [None, 1])
def test_compressed_slc_matches_every_window(tmp_path, zstd):
    """Keep both sides of the six-row seam and the skipped cells between blocks."""
    shape = (1873, 849)
    path = tmp_path / "compressed.tif"
    _create(path, shape, zstd)
    expected = np.zeros((2, *shape), dtype="complex64")
    rng = np.random.default_rng(25)
    blocks = []
    for y in range(6, shape[0] - 6, 384):
        for x in range(12, shape[1] - 12, 384):
            if (y, x) == (390, 396):
                continue
            dest = expected[
                :, y : min(y + 384, shape[0] - 6), x : min(x + 384, shape[1] - 12)
            ]
            dest[0] = rng.normal(size=dest[0].shape) + 1j * rng.normal(
                size=dest[0].shape
            )
            dest[1] = rng.random(dest[0].shape)
            blocks.append(CompressedBlock(y, x, dest[0].copy(), dest[1].real.copy()))
    starts = [i for i, _ in _tile_rows(blocks, shape)]
    assert starts == list(range(0, shape[0], 256))
    write_compressed_slc(path, shape, blocks)
    with rasterio.open(path) as src:
        assert src.block_shapes == [(256, 256)] * 2
        np.testing.assert_array_equal(src.read().view("u8"), expected.view("u8"))


@pytest.mark.parametrize("band", [1, 2])
def test_compressed_slc_rejects_lost_rows(tmp_path, monkeypatch, band):
    """Fail before publication even if a damaged TIFF tile still decodes."""
    path = tmp_path / "compressed.tif"
    shape = (513, 270)
    _create(path, shape, 1)
    write = io.BackgroundBlockWriter.write

    def lose_rows(self, data, path, y, x, **kwargs):
        if y == 256 and kwargs["band"] == band:
            data = data.copy()
            data[:6] = 0
        return write(self, data, path, y, x, **kwargs)

    monkeypatch.setattr(io.BackgroundBlockWriter, "write", lose_rows)
    values = np.ones((384, 256), dtype="float32")
    block = CompressedBlock(6, 12, values * 1j, values)
    with pytest.raises(RuntimeError, match=f"read-back mismatch .* band {band}"):
        write_compressed_slc(path, shape, [block])


def test_compressed_slc_skips_blank_rows():
    """Keep the original zeros in completely untouched rows without staging them."""
    values = np.ones((16, 1), dtype="float32")
    a = CompressedBlock(1, 0, values * 1j, values)
    b = a._replace(row=1024)
    shape = (1040, 10)
    assert [i for i, _ in _tile_rows([a, b], shape)] == [0, 1024]
    with pytest.raises(ValueError, match="ordered"):
        list(_tile_rows([b, a], shape))
    with pytest.raises(ValueError, match="Invalid"):
        list(_tile_rows([a._replace(col=10)], shape))
