import pytest

# from dolphin._types import HalfWindow, Strides
from dolphin.io import _readers
from dolphin.phase_link import simulate
from dolphin.utils import compute_out_shape, gpu_is_available
from dolphin.workflows import sequential

GPU_AVAILABLE = gpu_is_available()
simulate._seed(1234)


def test_sequential_gtiff(tmp_path, slc_file_list):
    """Run through the sequential estimation with a GeoTIFF stack."""
    vrt_file = tmp_path / "slc_stack.vrt"
    vrt_stack = _readers.VRTStack(slc_file_list, outfile=vrt_file)
    _, rows, cols = vrt_stack.shape

    half_window = {"x": cols // 2, "y": rows // 2}
    strides = {"x": 1, "y": 1}
    out_shape = compute_out_shape((rows, cols), strides=(strides["y"], strides["x"]))
    if not all(out_shape):
        pytest.skip(f"Output shape = {out_shape}")
    output_folder = tmp_path / "sequential"
    ms_size = 10

    sequential.run_wrapped_phase_sequential(
        slc_vrt_stack=vrt_stack,
        output_folder=output_folder,
        ministack_size=ms_size,
        half_window=half_window,
        strides=strides,
        ps_mask_file=None,
        amp_mean_file=None,
        amp_dispersion_file=None,
        shp_method="rect",
        shp_alpha=None,
        shp_nslc=None,
    )

    assert len(list(output_folder.glob("2*.slc.tif"))) == vrt_stack.shape[0]


# Input is only (5, 10) so we can't use a larger window.
@pytest.mark.parametrize(
    "half_window, strides",
    [
        ({"x": 1, "y": 1}, {"x": 1, "y": 1}),
        ({"x": 2, "y": 1}, {"x": 3, "y": 2}),
        ({"x": 3, "y": 1}, {"x": 2, "y": 1}),
        # (HalfWindow(1, 1), Strides(1, 1)),
        # (HalfWindow(1, 2), Strides(2, 3)),
        # (HalfWindow(1, 2), Strides(1, 3)),
    ],
)
def test_sequential_nc(tmp_path, slc_file_list_nc, half_window, strides):
    """Check various strides/windows/ministacks with a NetCDF input stack."""
    vrt_file = tmp_path / "slc_stack.vrt"
    v = _readers.VRTStack(slc_file_list_nc, outfile=vrt_file, subdataset="data")

    _, rows, cols = v.shape
    out_shape = compute_out_shape((rows, cols), strides=(strides["y"], strides["x"]))
    if not all(out_shape):
        pytest.skip(f"Output shape = {out_shape}")

    sequential.run_wrapped_phase_sequential(
        slc_vrt_stack=v,
        output_folder=tmp_path / "sequential",
        ministack_size=10,
        half_window=half_window,
        strides=strides,
        ps_mask_file=None,
        amp_mean_file=None,
        amp_dispersion_file=None,
        shp_method="rect",
        shp_alpha=None,
        shp_nslc=None,
    )


@pytest.mark.parametrize("ministack_size", [5, 9, 20])
def test_sequential_ministack_sizes(tmp_path, slc_file_list_nc, ministack_size):
    """Check various strides/windows/ministacks with a NetCDF input stack."""
    vrt_file = tmp_path / "slc_stack.vrt"
    # Make it not a round number to test
    vrt_stack = _readers.VRTStack(
        slc_file_list_nc[:21], outfile=vrt_file, subdataset="data"
    )
    _, rows, cols = vrt_stack.shape

    # Record the warning, check after if it's thrown
    sequential.run_wrapped_phase_sequential(
        slc_vrt_stack=vrt_stack,
        ministack_size=ministack_size,
        output_folder=tmp_path / "sequential",
        half_window={"x": cols // 2, "y": rows // 2},
        strides={"x": 1, "y": 1},
        ps_mask_file=None,
        amp_mean_file=None,
        amp_dispersion_file=None,
        shp_method="rect",
        shp_alpha=None,
        shp_nslc=None,
    )


def test_native_uncertainty_products_per_ministack(tmp_path):
    import numpy as np

    from dolphin import io
    from dolphin.workflows._phase_uncertainty import get_phase_uncertainty_files

    rng = np.random.default_rng(42)
    shape = (54, 60)
    z = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    files = []
    for i in range(6):
        f = tmp_path / f"2024010{i + 1}.tif"
        io.write_arr(
            arr=(z * np.exp(0.25j * rng.normal(size=shape))).astype("complex64"),
            output_name=f,
            nodata=0,
            geotransform=(500000, 5, 0, 3500000, 0, -5),
            projection=32611,
        )
        files.append(f)
    v = _readers.VRTStack(files, outfile=tmp_path / "stack.vrt")
    folder = tmp_path / "linked_phase"
    sequential.run_wrapped_phase_sequential(
        slc_vrt_stack=v,
        output_folder=folder,
        ministack_size=3,
        half_window={"x": 3, "y": 3},
        strides={"x": 3, "y": 2},
        shp_method="rect",
        use_evd=True,
        write_crlb=False,
        write_closure_phase=False,
        flatten=False,
        uncertainty_block_grid=(2, 3),
    )
    outputs = get_phase_uncertainty_files(folder, (2, 3))
    assert get_phase_uncertainty_files(folder, None) == []
    factors = [p for p in outputs if p.name.startswith("phase_factor_")]
    assert len(factors) == 6
    assert len([p for p in outputs if p.name.startswith("phase_rate_std")]) == 1
    for i, p in enumerate(factors):
        tags = io.get_raster_metadata(p)
        assert tags["compressed_inputs"] == str(i // 3)
        assert tags["temporal_reference"].startswith("2024-01-01")
        assert tags["acquisition"].startswith(f"2024-01-0{i + 1}")
        arr = io.load_gdal(p, band=None)
        assert arr.shape == (6, 27, 20)
        assert np.isfinite(arr[:, 12, 9]).all()
        assert io.get_raster_units(p) == "radians"
    with pytest.raises(ValueError, match="fresh work directory"):
        get_phase_uncertainty_files(folder, (3, 2))
    factors[-1].unlink()
    with pytest.raises(ValueError, match="fresh work directory"):
        get_phase_uncertainty_files(folder, (2, 3))


def test_published_ministacks(tmp_path, slc_file_list, monkeypatch):
    """Use every date in full similarity and retain readable input VRTs."""
    from shutil import copyfile

    import rasterio

    def make_ministack(ministack, output_folder, **kwargs):
        output_folder.mkdir()
        for path in ministack.real_slc_file_list:
            copyfile(path, output_folder / path.name)
        copyfile(slc_file_list[0], ministack.get_compressed_slc_info().path)
        for prefix in (
            "temporal_coherence",
            "closure_phase_coh",
            "similarity",
            "shp_counts",
        ):
            (output_folder / f"{prefix}_{output_folder.name}.tif").touch()

    used = []

    def record(ifg_file_list, output_file, **kwargs):
        used.extend(p.name for p in ifg_file_list)
        output_file.touch()

    monkeypatch.setattr(sequential, "run_wrapped_phase_single", make_ministack)
    monkeypatch.setattr(sequential, "_average_or_rename", lambda *args: None)
    monkeypatch.setattr(sequential, "create_similarities", record)
    stack = _readers.VRTStack(slc_file_list, outfile=tmp_path / "stack.vrt")
    folder = tmp_path / "linked"
    sequential.run_wrapped_phase_sequential(
        slc_vrt_stack=stack,
        output_folder=folder,
        ministack_size=10,
        half_window={"x": 1, "y": 1},
    )
    indexes = sorted(folder.glob("*.vrt"))
    assert len(indexes) == 3
    for i, path in enumerate(indexes):
        with rasterio.open(path) as src:
            assert src.read().shape == (10 + i, *stack.shape[1:])
    assert used == [p.name for p in slc_file_list]
