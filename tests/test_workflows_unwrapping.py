import numpy as np
import pytest
from numpy.testing import assert_array_equal

from dolphin import io
from dolphin.workflows import UnwrapOptions, unwrapping

pytestmark = pytest.mark.filterwarnings(
    "ignore::rasterio.errors.NotGeoreferencedWarning",
    "ignore:.*io.FileIO.*:pytest.PytestUnraisableExceptionWarning",
)


@pytest.mark.parametrize("unw_nodata", [None, np.nan])
def test_unw_nodata(tmp_path, unw_nodata):
    """Write `unw_nodata` at the nodata pixels of the interferogram."""
    x, y = np.meshgrid(np.arange(200), np.arange(100))
    ifg = np.exp(1j * (0.03 * x + 0.02 * y)).astype("complex64")
    is_nodata = np.zeros(ifg.shape, dtype=bool)
    is_nodata[60:, 150:] = True
    ifg[is_nodata] = 0
    ifg_file = tmp_path / "20220101_20220102.int.tif"
    io.write_arr(arr=ifg, output_name=ifg_file, nodata=0)
    cor_file = tmp_path / "20220101_20220102.int.cor.tif"
    io.write_arr(arr=np.ones(ifg.shape, dtype="float32"), output_name=cor_file)

    unwrap_options = UnwrapOptions()
    unwrap_options._directory = tmp_path / "unwrapped"
    kwargs = {} if unw_nodata is None else {"unw_nodata": unw_nodata}
    [unw_file], _ = unwrapping.run(
        ifg_file_list=[ifg_file],
        cor_file_list=[cor_file],
        nlooks=10,
        unwrap_options=unwrap_options,
        add_overviews=False,
        **kwargs,
    )

    unw = io.load_gdal(unw_file)
    if unw_nodata is None:
        assert io.get_raster_nodata(unw_file) == 0
        assert (unw[is_nodata] == 0).all()
    else:
        assert np.isnan(io.get_raster_nodata(unw_file))
        # Only the nodata pixels of the interferogram are nodata
        assert_array_equal(np.isnan(unw), is_nodata)
