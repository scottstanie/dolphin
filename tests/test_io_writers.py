import warnings
from pathlib import Path
from queue import Queue
from threading import Event

import numpy as np
import pytest
import rasterio as rio
from rasterio.errors import NotGeoreferencedWarning

from dolphin.io._background import BackgroundWriter
from dolphin.io._core import get_raster_units, load_gdal
from dolphin.io._writers import (
    BackgroundBlockWriter,
    BackgroundRasterWriter,
    BackgroundStackWriter,
    RasterWriter,
)

# Note: uses the fixtures from conftest.py

# Get combinations of slices
slices_to_test = [slice(None), 1, slice(0, 10, 2)]


def test_idle_writer_wakes_on_finish(monkeypatch):
    """Wake an idle worker without waiting for its polling interval."""
    waiting = Event()

    class ObservedQueue(Queue):
        def get(self, *args, **kwargs):
            waiting.set()
            return super().get(*args, **kwargs)

    class Writer(BackgroundWriter):
        def write(self, _item):
            pytest.fail("No work submitted")

    monkeypatch.setattr("dolphin.io._background.Queue", ObservedQueue)
    writer = Writer(timeout=5)
    assert waiting.wait(timeout=2)
    writer.notify_finished(timeout=1)
    assert not writer._thread.is_alive()
    assert writer.num_queued == 0
    writer.notify_finished()
    assert writer.num_queued == 0


def test_finish_drains_full_write_queue():
    """A notification must work even if the work queue has no free slot."""
    writing = Event()
    proceed = Event()
    completed = []

    class Writer(BackgroundWriter):
        def write(self, item):
            writing.set()
            proceed.wait(timeout=5)
            completed.append(item)

    writer = Writer(nq=1)
    writer.queue_write(1)
    try:
        assert writing.wait(timeout=2)
        writer.queue_write(2)
        writer.notify_finished(timeout=0)
        assert not completed
    finally:
        proceed.set()
        writer.notify_finished(timeout=2)
    assert completed == [1, 2]
    assert not writer._thread.is_alive()
    assert not writer.num_queued


@pytest.mark.parametrize("stack", [False, True])
def test_background_write_failure_reaches_owner(tmp_path, monkeypatch, stack):
    """Report the original error if the inversion or velocity writer fails."""
    path = tmp_path / "velocity.tif"
    image = np.ones((5, 7), dtype="float32")
    if stack:
        writer = BackgroundStackWriter([path], shape=image.shape, dtype=image.dtype)
    else:
        writer = BackgroundRasterWriter(
            path, width=7, height=5, dtype=image.dtype, driver="GTiff"
        )

    def fail(*args, **kwargs):
        raise OSError("failed output block")

    monkeypatch.setattr(writer, "write", fail)
    if stack:
        writer[:, :5, :7] = image[None, ...]
    else:
        writer[:5, :7] = image
    with pytest.raises(OSError, match="failed output block"):
        writer.close()
    assert writer.closed
    writer.close()


@pytest.mark.parametrize("stack", [False, True])
def test_failed_raster_creation_starts_no_worker(tmp_path, monkeypatch, stack):
    """Avoid leaking a live thread when creation fails during initialization."""

    def fail(*args, **kwargs):
        raise OSError("failed raster creation")

    def start(*args, **kwargs):
        pytest.fail("Started a worker for an unavailable output")

    monkeypatch.setattr(BackgroundWriter, "__init__", start)
    monkeypatch.setattr("dolphin.io.write_arr", fail)
    monkeypatch.setattr(RasterWriter, "create", fail)
    with pytest.raises(OSError, match="failed raster creation"):
        if stack:
            BackgroundStackWriter([tmp_path / "stack.tif"])
        else:
            BackgroundRasterWriter(tmp_path / "velocity.tif")


# Filter rasterio georeferencing warnings
@pytest.fixture(autouse=True)
def suppress_not_georeferenced_warning():
    """
    Pytest fixture to suppress NotGeoreferencedWarning in tests.

    This fixture automatically applies to all test functions in the module
    where it's defined, suppressing the specified warning.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=NotGeoreferencedWarning)
        yield


@pytest.fixture
def output_file_list(slc_file_list):
    suffix = Path(slc_file_list[0]).suffix
    return [f"{f}_out{suffix}" for f in slc_file_list]


def test_background_block_writer(output_file_list, slc_file_list):
    from dolphin.io import write_arr

    write_arr(arr=None, output_name=output_file_list[0], like_filename=slc_file_list[0])
    data = np.random.randn(5, 10)
    w = BackgroundBlockWriter()
    rows, cols = slice(0, 5), slice(0, 10)
    w.queue_write(data, output_file_list[0], 0, 0)
    # Make sure we dont write too late
    w.notify_finished()
    assert w._thread.is_alive() is False

    assert np.allclose(load_gdal(output_file_list[0], rows=rows, cols=cols), data)


# #### RasterReader Tests ####
class TestRasterWriter:
    def raster_init(self, slc_file_list, slc_stack):
        # ignore georeferencing warnings
        with pytest.warns(rio.errors.NotGeoreferencedWarning):
            w = RasterWriter(slc_file_list[0])
        assert w.shape == slc_stack[0].shape
        assert w.dtype == slc_stack[0].dtype
        assert w.ndim == 2
        assert w.dtype == np.complex64
        assert w.filename == slc_file_list[0]
        assert w.band == 1
        assert w.closed is False
        w.close()

    def test_write(self, slc_file_list):
        data = np.random.randn(5, 10)
        w = RasterWriter(slc_file_list[0])
        rows, cols = slice(0, 5), slice(0, 10)
        w[rows, cols] = data
        w.close()

        assert np.allclose(load_gdal(slc_file_list[0], rows=rows, cols=cols), data)

    def test_context_manager(self, slc_file_list):
        rows, cols = slice(0, 5), slice(0, 10)
        data = np.random.randn(5, 10)
        with RasterWriter(slc_file_list[0]) as w:
            w[rows, cols] = data
            assert w.closed is False

        assert w.closed is True
        assert np.allclose(load_gdal(slc_file_list[0], rows=rows, cols=cols), data)


class TestBackgroundRasterWriter:
    def test_init(self, slc_file_list):
        brw = BackgroundRasterWriter(slc_file_list[0])
        with rio.open(slc_file_list[0]) as src:
            assert brw.shape == src.shape
            assert brw.dtype == src.dtypes[0]
        assert brw.ndim == 2
        assert brw.closed is False
        brw.close()
        assert brw.closed is True

    def test_setitem(self, slc_file_list):
        data = np.random.randn(5, 10)
        w = BackgroundRasterWriter(slc_file_list[0])
        rows, cols = slice(0, 5), slice(0, 10)
        w[rows, cols] = data
        # Make sure we dont write too late
        w.close()
        assert w._thread.is_alive() is False

        assert np.allclose(load_gdal(slc_file_list[0], rows=rows, cols=cols), data)

    def test_context_manager(self, slc_file_list):
        rows, cols = slice(0, 5), slice(0, 10)
        data = np.random.randn(5, 10)
        with BackgroundRasterWriter(slc_file_list[0]) as w:
            w[rows, cols] = data
            assert w.closed is False

        assert w.closed is True
        assert w._thread.is_alive() is False
        assert np.allclose(load_gdal(slc_file_list[0], rows=rows, cols=cols), data)


class TestBackgroundStackWriter:
    def test_stack(self, slc_file_list, output_file_list):
        w = BackgroundStackWriter(output_file_list, like_filename=slc_file_list[0])
        with rio.open(output_file_list[0]) as src:
            shape_3d = (len(slc_file_list), *src.shape)
            assert w.shape == shape_3d
            assert w.dtype == src.dtypes[0]

        assert w.ndim == 3
        assert w.closed is False
        w.close()
        assert w.closed is True

    def test_setitem(self, output_file_list, slc_file_list):
        data = np.random.randn(len(output_file_list), 5, 10)
        w = BackgroundStackWriter(output_file_list, like_filename=slc_file_list[0])
        rows, cols = slice(0, 5), slice(0, 10)
        w[:, rows, cols] = data
        # Make sure we dont write too late
        w.close()
        assert w._thread.is_alive() is False

        for i in range(len(output_file_list)):
            assert np.allclose(
                load_gdal(output_file_list[i], rows=rows, cols=cols), data[i]
            )

    def test_file_kwargs(self, output_file_list, slc_file_list):
        w = BackgroundStackWriter(
            output_file_list, like_filename=slc_file_list[0], units="custom units"
        )
        w.close()
        for f in output_file_list:
            assert get_raster_units(f) == "custom units"

    def test_stack_keepbits(self, slc_file_list, output_file_list):
        data = np.random.randn(len(output_file_list), 5, 10)
        rows, cols = slice(0, 5), slice(0, 10)

        w = BackgroundStackWriter(output_file_list, like_filename=slc_file_list[0])
        w[:, rows, cols] = data
        w.close()

        data2 = data.copy()
        w5 = BackgroundStackWriter(
            output_file_list, like_filename=slc_file_list[0], keep_bits=5
        )
        w5[:, rows, cols] = data2
        w5.close()
        written = load_gdal(output_file_list[0], rows=rows, cols=cols)
        # Check for the small floating point differences
        assert np.abs(written - data).max() > 1e-6


def test_retained_block_writer_limits_handles(tmp_path, monkeypatch):
    from osgeo import gdal

    from dolphin.io import write_arr

    paths = [tmp_path / f"dst_{i}.tif" for i in range(2)]
    data = np.zeros((2, 5, 8), dtype="complex64")
    for path in paths:
        write_arr(arr=data, output_name=path)
    opens = []
    original = gdal.Open

    def count_opens(filename, *args, **kwargs):
        opens.append(filename)
        return original(filename, *args, **kwargs)

    monkeypatch.setattr(gdal, "Open", count_opens)
    writer = BackgroundBlockWriter(max_open_files=1)
    for path in paths:
        for band in (1, 2):
            writer.queue_write(np.full((3, 2), band * 1j, "c8"), path, 1, 4, band)
    writer.notify_finished()
    assert opens.count(str(paths[0])) == 1
    assert opens.count(str(paths[1])) == 2
    data[0, 1:4, 4:6] = 1j
    data[1, 1:4, 4:6] = 2j
    for path in paths:
        np.testing.assert_equal(load_gdal(path), data)


def test_retained_writer_reports_failure(tmp_path, monkeypatch):
    """Finish a bounded queue and surface the first GDAL failure to the owner."""
    from osgeo import gdal

    from dolphin.io import write_arr

    def fail(*args):
        raise RuntimeError("test block write failed")

    path = tmp_path / "image.tif"
    data = np.zeros((5, 8), dtype=np.float32)
    write_arr(arr=data, output_name=path)
    monkeypatch.setattr(gdal.Band, "WriteArray", fail)
    writer = BackgroundBlockWriter(max_open_files=1, max_queue=1)
    for _ in range(3):
        writer.queue_write(data, path, 0, 0)
    with pytest.raises(RuntimeError, match="test block write failed"):
        writer.notify_finished()
    assert not writer._datasets
    writer.notify_finished()
