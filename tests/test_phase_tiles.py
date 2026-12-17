"""Check the shared SLC cache against GDAL's derived VRT pixel function."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from osgeo import gdal

from dolphin import io, stitching
from dolphin.interferogram import VRTInterferogram
from dolphin.io._phase_tiles import PhaseTileCache

core = pytest.importorskip("dolphin_core")


def _pairs(root: Path, column: int = 0) -> list[Path]:
    root.mkdir()
    rng = np.random.default_rng(column)
    files = []
    for day in range(1, 4):
        name = root / f"202401{day:02d}.slc.tif"
        values = rng.standard_normal((12, 10, 2), dtype="f4").view("c8")[..., 0]
        values[1, 1] = 0
        values[6, 3] = 1j if day == 1 else 1
        io.write_arr(
            arr=values,
            output_name=name,
            nodata=0,
            geotransform=(303000 + column * 30, 30, 0, 6230000, 0, -30),
            projection="EPSG:32756",
        )
        files.append(name)
    pairs = []
    for a, b in combinations(files, 2):
        path = VRTInterferogram(ref_slc=a, sec_slc=b, outdir=root).path
        assert path is not None
        pairs.append(path)
    return pairs


def test_threaded_phase_tiles(tmp_path):
    """Read each shared source once and keep the conjugate convention."""
    files = _pairs(tmp_path / "burst")
    size = 12 * 10 * np.dtype("complex64").itemsize
    cache = PhaseTileCache(3 * size)
    expected = [gdal.Open(str(f)).ReadAsArray() for f in files]
    open_ds = gdal.Open

    def read(path):
        return cache.read(open_ds(str(path)))

    with patch.object(gdal, "Open", wraps=open_ds) as opened:
        with ThreadPoolExecutor(max_workers=3) as pool:
            actual = list(pool.map(read, files))
        assert opened.call_count == 3
    np.testing.assert_array_equal(actual, expected)
    assert actual[0][6, 3] == 1j

    small = PhaseTileCache(2 * size)
    with patch.object(gdal, "Open", wraps=open_ds) as opened:
        for i in (0, 1, 0):
            values = small.read(open_ds(str(files[i])))
            np.testing.assert_array_equal(values, expected[i])
        # Keep the common reference. Read the evicted secondary again.
        assert opened.call_count == 4


def test_read_original_vrt(tmp_path):
    """Defer to GDAL when the source or the VRT is not a supported cmul."""
    path = _pairs(tmp_path / "burst")[0]
    xml = path.read_text()
    cache = PhaseTileCache(4096)
    with patch.object(core, "conjugate_product", side_effect=AssertionError):
        ds = gdal.Open(str(path))
        np.testing.assert_equal(PhaseTileCache(1).read(ds), ds.ReadAsArray())
        for text in [
            xml.replace("cmul", "mul"),
            xml.replace("<SimpleSource>", '<SimpleSource resampling="bilinear">'),
            xml.replace(
                "</SimpleSource>",
                '<SrcRect xOff="1" yOff="0" xSize="8" ySize="10"/>'
                '<DstRect xOff="0" yOff="0" xSize="9" ySize="10"/>'
                "</SimpleSource>",
            ),
            xml.replace('rasterXSize="10"', 'rasterXSize="8"'),
        ]:
            ds = gdal.Open(text)
            np.testing.assert_equal(cache.read(ds), ds.ReadAsArray())


def test_parallel_stitch_matches_gdal(tmp_path):
    """Merge pairs using both paths and compare every output pixel."""
    files = _pairs(tmp_path / "a") + _pairs(tmp_path / "b", column=6)

    def merge(label, size):
        return stitching.merge_by_date(
            files,
            output_dir=tmp_path / label,
            num_workers=3,
            output_suffix=".int.tif",
            interferogram_cache_mib=size,
        )

    expected = merge("gdal", 0)
    with patch.object(
        core, "conjugate_product", wraps=core.conjugate_product
    ) as product:
        actual = merge("native", 1)
        assert product.call_count == 6
    assert len(expected) == len(actual) == 3
    for key, path in expected.items():
        left, right = [gdal.Open(str(f)) for f in (path, actual[key])]
        np.testing.assert_array_equal(left.ReadAsArray(), right.ReadAsArray())
        assert left.GetGeoTransform() == right.GetGeoTransform()
        assert left.GetProjection() == right.GetProjection()
