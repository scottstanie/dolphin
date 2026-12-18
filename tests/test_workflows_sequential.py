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


def test_full_similarity_uses_all_ministacks(tmp_path, slc_file_list, monkeypatch):
    """Build the full-span similarity from the linked phase of every ministack."""
    used: list[str] = []

    def record(ifg_file_list, output_file, **kwargs):
        used.extend(p.name for p in ifg_file_list)
        output_file.touch()

    monkeypatch.setattr(sequential, "create_similarities", record)
    vrt_stack = _readers.VRTStack(slc_file_list, outfile=tmp_path / "slc_stack.vrt")
    out_files, *_ = sequential.run_wrapped_phase_sequential(
        slc_vrt_stack=vrt_stack,
        output_folder=tmp_path / "sequential",
        ministack_size=10,
        half_window={"x": 1, "y": 1},
    )
    assert len(out_files) == len(slc_file_list) > 10
    assert used == [p.name for p in out_files]


def test_ministack_vrts_name_moved_compressed_slcs(tmp_path, slc_file_list):
    """Read each ministack VRT after the compressed SLCs move to the output folder."""
    import rasterio

    vrt_stack = _readers.VRTStack(slc_file_list, outfile=tmp_path / "slc_stack.vrt")
    output_folder = tmp_path / "sequential"
    sequential.run_wrapped_phase_sequential(
        slc_vrt_stack=vrt_stack,
        output_folder=output_folder,
        ministack_size=10,
        half_window={"x": 1, "y": 1},
    )
    ministack_vrts = sorted(output_folder.glob("2*.vrt"))
    assert len(ministack_vrts) == 3
    # Each ministack reads one more compressed SLC than the one before it.
    for num_compressed, vrt_file in enumerate(ministack_vrts):
        with rasterio.open(vrt_file) as src:
            assert src.read().shape == (10 + num_compressed, *vrt_stack.shape[1:])
