import shutil
from datetime import datetime

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from dolphin import io
from dolphin.phase_link import phase_link_sandwich
from dolphin.timeseries import datetime_to_float
from dolphin.workflows import sequential
from dolphin.workflows._phase_uncertainty import get_phase_uncertainty_files

BLOCK_GRID = (2, 3)
HALF_WINDOW = {"x": 3, "y": 3}
STRIDES = {"x": 3, "y": 2}
# Shape of the rasters on the phase-linking grid, for the 54 x 60 input
OUT_SHAPE = (27, 20)


@pytest.fixture(scope="module")
def slcs():
    """Simulate six coherent SLCs. The columns from 40 are nodata."""
    rng = np.random.default_rng(42)
    shape = (54, 60)
    common = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    noise = rng.normal(size=(6, *shape))
    stack = (common * np.exp(0.25j * noise)).astype("complex64")
    stack[:, :, 40:] = np.nan
    return stack


@pytest.fixture(scope="module")
def linked_phase_dir(tmp_path_factory, slcs):
    """Run phase linking with two ministacks of three dates."""
    tmp_path = tmp_path_factory.mktemp("uncertainty")
    files = []
    for i, slc in enumerate(slcs):
        files.append(tmp_path / f"2024010{i + 1}.tif")
        io.write_arr(
            arr=slc,
            output_name=files[-1],
            nodata=0,
            geotransform=(500000, 5, 0, 3500000, 0, -5),
            projection=32611,
        )
    folder = tmp_path / "linked_phase"
    sequential.run_wrapped_phase_sequential(
        slc_vrt_stack=io.VRTStack(files, outfile=tmp_path / "stack.vrt"),
        output_folder=folder,
        ministack_size=3,
        half_window=HALF_WINDOW,
        strides=STRIDES,
        shp_method="rect",
        use_evd=True,
        write_crlb=False,
        write_closure_phase=False,
        flatten=False,
        uncertainty_block_grid=BLOCK_GRID,
        # More than one block, and blocks with no valid data
        block_shape=(16, 16),
    )
    return folder


def _load_factor(linked_phase_dir, ministack, dates):
    """Load the factor of one ministack, shape (dates, blocks, rows, cols)."""
    folder = linked_phase_dir / ministack / "phase_uncertainty"
    return np.stack(
        [io.load_gdal(folder / f"phase_factor_{d}.tif", band=None) for d in dates]
    )


def test_files_and_tags(linked_phase_dir):
    files = get_phase_uncertainty_files(linked_phase_dir, BLOCK_GRID)
    names = [str(p.relative_to(linked_phase_dir)) for p in files]
    expected = []
    for span, days in [
        ("20240101_20240103", (1, 2, 3)),
        ("20240104_20240106", (4, 5, 6)),
    ]:
        folder = f"{span}/phase_uncertainty"
        expected.append(f"{folder}/block_count_{span}.tif")
        expected.extend(f"{folder}/phase_factor_2024010{d}.tif" for d in days)
        if span == "20240101_20240103":
            # Only the ministack with no compressed SLC has a rate
            expected.append(f"{folder}/phase_rate_std_{span}.tif")
        expected.extend(f"{folder}/phase_std_2024010{d}.tif" for d in days)
    assert names == expected

    for path in files:
        tags = io.get_raster_metadata(path)
        span = path.parent.parent.name
        second_ministack = span == "20240104_20240106"
        assert tags["method"] == "phase_link_sandwich"
        assert tags["block_grid"] == "2 3"
        assert tags["block_order"] == "row major"
        assert tags["ministack"] == span
        assert tags["compressed_inputs"] == ("1" if second_ministack else "0")
        assert tags["real_acquisitions"] == "3"
        # The second ministack is relative to its compressed SLC, which has
        # the phase of the first date
        assert datetime.fromisoformat(tags["temporal_reference"]) == datetime(
            2024, 1, 1
        )
        if path.name.startswith(("phase_factor_", "phase_std_")):
            date = datetime.strptime(path.stem.split("_")[-1], "%Y%m%d")
            assert datetime.fromisoformat(tags["acquisition"]) == date
        else:
            assert "acquisition" not in tags

        is_count = path.name.startswith("block_count_")
        if path.name.startswith("phase_factor_"):
            arr = io.load_gdal(path, band=None)
            assert arr.shape == (6, *OUT_SHAPE)
        else:
            arr = io.load_gdal(path)
            assert arr.shape == OUT_SHAPE
        assert arr.dtype == (np.uint16 if is_count else np.float32)
        nodata = io.get_raster_nodata(path)
        if is_count:
            assert nodata == 0
            assert io.get_raster_units(path) == "blocks"
        elif path.name.startswith("phase_rate_std_"):
            assert np.isnan(nodata)
            assert io.get_raster_units(path) == "radians / year"
        else:
            assert np.isnan(nodata)
            assert io.get_raster_units(path) == "radians"


@pytest.mark.parametrize(
    "ministack, dates",
    [
        ("20240101_20240103", ("20240101", "20240102", "20240103")),
        ("20240104_20240106", ("20240104", "20240105", "20240106")),
    ],
)
def test_std_and_valid_pixels(linked_phase_dir, ministack, dates):
    folder = linked_phase_dir / ministack / "phase_uncertainty"
    factor = _load_factor(linked_phase_dir, ministack, dates)
    count = io.load_gdal(folder / f"block_count_{ministack}.tif")
    for i, date in enumerate(dates):
        std = io.load_gdal(folder / f"phase_std_{date}.tif")
        assert_allclose(std, np.linalg.norm(factor[i], axis=0), rtol=1e-6)
        # There is an estimate at each pixel with a linked phase
        linked = io.load_gdal(linked_phase_dir / f"{date}.slc.tif")
        assert_array_equal(np.isfinite(std), linked != 0)
        assert_array_equal(count > 0, linked != 0)
    # The first two rows and the first column are the border of the
    # phase-linking grid. Input columns from 40 are nodata.
    valid = np.isfinite(factor).all(axis=(0, 1))
    assert valid[2:-2, 1:13].all()
    assert not valid[:2].any()
    assert not valid[:, 14:].any()
    assert (count[2:-2, 1:13] == 6).all()


def test_factor_is_zero_at_temporal_reference(linked_phase_dir):
    dates = ("20240101", "20240102", "20240103")
    factor = _load_factor(linked_phase_dir, "20240101_20240103", dates)
    valid = np.isfinite(factor[0])
    assert valid.any()
    assert (factor[0][valid] == 0).all()
    assert (factor[1][valid] != 0).any()


def test_factor_matches_window_estimate(linked_phase_dir, slcs):
    dates = ("20240101", "20240102", "20240103")
    factor = _load_factor(linked_phase_dir, "20240101_20240103", dates)
    # Output pixel (12, 9) has its window center at input pixel (25, 28)
    row, col = 12, 9
    window = slcs[:3, 25 - 3 : 25 + 4, 28 - 3 : 28 + 4]
    expected = phase_link_sandwich(window, block_grid=BLOCK_GRID, use_evd=True)
    assert_allclose(factor[:, :, row, col], expected.factor, atol=1e-6)


def test_rate_std(linked_phase_dir):
    dates = ("20240101", "20240102", "20240103")
    span = "20240101_20240103"
    factor = _load_factor(linked_phase_dir, span, dates)
    rate_std = io.load_gdal(
        linked_phase_dir / span / "phase_uncertainty" / f"phase_rate_std_{span}.tif"
    )
    # Slope of a line fit to the dates after the first one, as in
    # `timeseries.estimate_velocity`
    days = datetime_to_float([datetime(2024, 1, 2), datetime(2024, 1, 3)])
    line_fit = np.linalg.pinv(np.stack([days / 365.25, np.ones(2)], axis=1))
    coefficients = np.r_[0.0, line_fit[0]]
    expected = np.linalg.norm(np.einsum("d,dbrc->brc", coefficients, factor), axis=0)
    assert_allclose(rate_std, expected, rtol=1e-5)
    assert np.isfinite(rate_std).any()


def test_get_phase_uncertainty_files_checks_the_cache(tmp_path, linked_phase_dir):
    assert get_phase_uncertainty_files(linked_phase_dir, None) == []
    # The factors are from a run with a different block grid
    with pytest.raises(ValueError, match="fresh work directory"):
        get_phase_uncertainty_files(linked_phase_dir, (3, 2))

    # One linked phase raster has no factor
    folder = tmp_path / "linked_phase"
    shutil.copytree(linked_phase_dir, folder)
    factor_file = "20240104_20240106/phase_uncertainty/phase_factor_20240105.tif"
    (folder / factor_file).unlink()
    with pytest.raises(ValueError, match="fresh work directory"):
        get_phase_uncertainty_files(folder, BLOCK_GRID)


def test_flatten_is_rejected(tmp_path, slc_file_list):
    with pytest.raises(ValueError, match="flatten"):
        sequential.run_wrapped_phase_sequential(
            slc_vrt_stack=io.VRTStack(slc_file_list, outfile=tmp_path / "stack.vrt"),
            output_folder=tmp_path / "linked_phase",
            ministack_size=10,
            half_window={"x": 1, "y": 1},
            flatten=True,
            uncertainty_block_grid=(1, 3),
        )
