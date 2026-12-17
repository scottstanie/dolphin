"""Check the single-pass, strided linked-phase outputs."""

import numpy as np
import pytest
import rasterio
from osgeo import gdal

from dolphin import io, stack
from dolphin.io._core import FileInfo
from dolphin.workflows import single
from dolphin.workflows._phase_stripes import PhaseStripes, can_stream


@pytest.mark.parametrize("codec", ["lzw", "zstd"])
def test_stream_phase_tiles(tmp_path, monkeypatch, codec):
    """Keep skipped tiles blank, retain creation options and write each strip once."""
    shape = (809, 515)
    n = 3
    rng = np.random.default_rng(741)
    paths = [tmp_path / f"{j}.tif" for j in range(n)]
    gt = (500, 10, 0, 1000, 0, -10)
    options = io.get_gtiff_options(
        compression_type=codec, zlevel=1 if codec == "zstd" else None
    )
    new = {
        p: FileInfo.from_user_inputs(
            arr=None,
            output_name=p,
            shape=shape,
            dtype=np.complex64,
            geotransform=gt,
            nodata=0,
            options=[f"{k.upper()}={v}" for k, v in options.items()],
        )
        for p in paths
    }
    stripes = PhaseStripes(paths, shape)
    expected = np.zeros((n, *shape), "c8")
    writes = []

    def reject_update(*args, **kwargs):
        pytest.fail("The writer should retain its creation handle")

    with monkeypatch.context() as m:
        m.setattr(gdal, "Open", reject_update)
        with io.BackgroundBlockWriter(
            max_open_files=n, max_queue=1, create=new
        ) as writer:
            queue = writer.queue_write

            def track(image, path, y, x):
                writes.append((path, y, x, image.shape))
                return queue(image, path, y, x)

            m.setattr(writer, "queue_write", track)
            for y in range(2, shape[0] - 2, 128):
                for x in range(2, shape[1] - 2, 64):
                    if x == 130 or (y == 258 and x < 200):
                        continue
                    block = expected[
                        :, y : min(y + 128, shape[0] - 2), x : min(x + 64, shape[1] - 2)
                    ]
                    block[:] = rng.normal(size=block.shape) + 1j * rng.normal(
                        size=block.shape
                    )
                    stripes.add(writer, y, x, block.copy())
            stripes.finish(writer)
    assert writes == [
        (p, y, 0, (min(shape[0] - y, 256), shape[1]))
        for y in range(0, shape[0], 256)
        for p in paths
    ]
    assert not stripes.pending
    io.round_mantissa(expected, keep_bits=12)
    for path, data in zip(paths, expected, strict=True):
        with rasterio.open(path) as src:
            assert src.transform.to_gdal() == gt
            assert src.nodata == 0
            assert src.compression.value.lower() == codec
            assert src.block_shapes == [(256, 256)]
            np.testing.assert_array_equal(src.read(1).view("u8"), data.view("u8"))
            np.testing.assert_array_equal(src.read_masks(1) == 0, data == 0)


def test_unaligned_rows_and_handle_budget(tmp_path):
    """Include the extra strip at the boundary of a processing step."""
    assert can_stream(25, (1787, 3442), 128)
    assert not can_stream(25, (1787, 3442), 512)
    assert not can_stream(49, (40, 45), 10)
    assert not can_stream(25, (3000, 99999), 128)
    p = tmp_path / "not-created.tif"
    info = FileInfo.from_user_inputs(arr=None, output_name=p, shape=(3, 3), dtype="c8")
    with pytest.raises(ValueError, match="open files"):
        io.BackgroundBlockWriter(max_open_files=0, create={p: info})
    assert not p.exists()
    stripes = PhaseStripes([p], (7, 11))
    part = np.ones((1, 2, 3), "c8")
    with io.BackgroundBlockWriter(max_open_files=0) as writer:
        stripes.add(writer, 3, 5, part)
        with pytest.raises(ValueError, match="ordered"):
            stripes.add(writer, 1, 0, part)
        with pytest.raises(ValueError, match="Invalid"):
            stripes.add(writer, 5, 10, part)
        with pytest.raises(ValueError, match="Invalid"):
            stripes.add(writer, 5, 0, np.ones((2, 1, 1), "c8"))


def test_multiple_workers_match_existing_phase_output(tmp_path, monkeypatch):
    """Check all output grids, masks and samples against the earlier packing path."""
    pytest.importorskip("dolphin_core")
    rng = np.random.default_rng(21)
    slcs = [tmp_path / f"2024010{i}.slc.tif" for i in range(1, 6)]
    for path in slcs:
        data = rng.standard_normal((531, 105, 2), dtype="f4").view("c8")[..., 0]
        io.write_arr(
            arr=data,
            output_name=path,
            nodata=0,
            projection=32611,
            geotransform=(500000, 10, 0, 4000000, 0, -10),
        )
    vrt = io.VRTStack(slcs, outfile=tmp_path / "stack.vrt")
    info = stack.MiniStackInfo(
        file_list=vrt.file_list, dates=vrt.dates, is_compressed=[False] * vrt.shape[0]
    )

    def run(name):
        root = tmp_path / name
        single.run_wrapped_phase_single(
            vrt_stack=vrt,
            ministack=info,
            half_window={"y": 2, "x": 3},
            strides={"y": 1, "x": 2},
            use_evd=True,
            flatten=False,
            write_crlb=False,
            block_shape=(87, 40),
            backend="rust",
            max_workers=3,
            output_folder=root,
            zstd_level=1,
        )
        return {p.relative_to(root): p for p in root.rglob("*.tif")}

    current = run("stripes")
    monkeypatch.setattr(single, "can_stream", lambda *a: False)
    other = run("direct")
    assert len(current) > 5 and set(current) == set(other)
    for name, path in current.items():
        with rasterio.open(path) as a, rasterio.open(other[name]) as b:
            assert a.crs == b.crs and a.dtypes == b.dtypes
            assert a.transform == b.transform
            np.testing.assert_equal(a.nodatavals, b.nodatavals)
            np.testing.assert_array_equal(a.read().view("u1"), b.read().view("u1"))
            np.testing.assert_array_equal(a.read_masks(), b.read_masks())
