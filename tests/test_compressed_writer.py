"""Exercise the compressed SLC writer on unaligned full-resolution windows."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

from dolphin import io
from dolphin.stack import CompressedSlcInfo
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


@pytest.mark.parametrize("band", [1, 2])
@pytest.mark.parametrize("zstd", [None, 1])
def test_delayed_integrity_check(tmp_path, monkeypatch, band, zstd):
    """Find changes to finite values after the initial read-back passed."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.verify_products import verify_products

    shape = (541, 339)
    path = tmp_path / "compressed_20240101_20240101_20240113.tif"
    _create(path, shape, zstd)
    data = np.ones((528, 311), "f4")
    data[47, 31] = np.nan
    block = CompressedBlock(6, 12, data * 1j, data)
    write_compressed_slc(path, shape, [block])
    info = CompressedSlcInfo.from_filename(path)
    info.real_slc_dates = [info.start_date, info.end_date]
    info.real_slc_file_list = ["20240101.tif", "20240113.tif"]
    info.compressed_slc_file_list = []
    info.write_metadata()
    assert CompressedSlcInfo.from_file_metadata(path).dates == info.dates
    assert not path.with_suffix(".tif.aux.xml").exists()
    before = verify_products(tmp_path, check_compressed=True)
    assert not before["failures"]
    with rasterio.open(path, "r+") as ds:
        pixel = rasterio.windows.Window(82, 277, 1, 1)
        ds.write(np.array([[3 + 1j]], "c8"), band, window=pixel)
    assert not verify_products(tmp_path)["failures"]
    report = verify_products(tmp_path, check_compressed=True)
    (error,) = report["failures"]
    assert error["path"] == path.name
    assert error["band"] == band
    assert error["row"] == 256
    assert "CRC32" in error["error"]


def test_skipped_rows_and_malformed_checksum(tmp_path, monkeypatch):
    """Cover unprocessed stripes and reject an incomplete checksum list."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.verify_products import verify_products

    shape = (780, 51)
    path = tmp_path / "compressed_20240101_20240101_20240113.tif"
    _create(path, shape, 1)
    data = np.full((8, 17), 0.5, "f4")
    block = CompressedBlock(772, 5, data * 1j, data)
    write_compressed_slc(path, shape, [block])
    assert not verify_products(tmp_path, require_checksums=True)["failures"]
    with rasterio.open(path, "r+") as ds:
        ds.write(np.ones((1, 1), "c8"), 1, window=rasterio.windows.Window(0, 0, 1, 1))
    (error,) = verify_products(tmp_path, require_checksums=True)["failures"]
    assert error["row"] == 0 and error["band"] == 1
    io.set_raster_metadata(
        path, {"CRC32_LE_1": "truncated"}, domain="DOLPHIN_INTEGRITY"
    )
    (error,) = verify_products(tmp_path, check_compressed=True)["failures"]
    assert "Invalid" in error["error"]


def test_legacy_compressed_file_without_checksums(tmp_path, monkeypatch):
    """Permit legacy SLCs unless the caller explicitly requires checksums."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.verify_products import verify_products

    path = tmp_path / "compressed_20240101_20240101_20240113.tif"
    _create(path, (33, 37), None)
    assert not verify_products(tmp_path, check_compressed=True)["failures"]
    (error,) = verify_products(tmp_path, require_checksums=True)["failures"]
    assert "Missing" in error["error"]


def test_required_checksum_inventory(tmp_path, monkeypatch, capsys):
    """Reject a results directory that contains no compressed SLCs."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.verify_products import main

    _create(tmp_path / "other.tif", (21, 25), None)
    monkeypatch.setattr(
        sys, "argv", ["verify_products.py", str(tmp_path), "--require-checksums"]
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    (error,) = json.loads(capsys.readouterr().out)["failures"]
    assert "No compressed SLCs" in error["error"]


def test_checksum_read_error(monkeypatch):
    """Remember a transient read failure even if another read succeeded."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.verify_products import _check_stripes

    class FlakyReader:
        dtypes = ("complex64", "complex64")
        width = height = 1

        def tags(self, ns):
            assert ns == "DOLPHIN_INTEGRITY"
            return {
                "STRIPE_ROWS": "256",
                "CRC32_LE_1": "6522df69",
                "CRC32_LE_2": "6522df69",
            }

        def read(self, band, window):
            assert window == rasterio.windows.Window(0, 0, 1, 1)
            if band == 1:
                raise rasterio.errors.RasterioIOError("read failed")
            return np.zeros((1, 1), dtype="complex64")

    (error,) = _check_stripes(FlakyReader(), "compressed.tif", required=True)
    assert "read failed" in error["error"]
    assert error["row"] == 0 and error["band"] == 1
