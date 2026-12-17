from pathlib import Path

import pytest
from make_netcdf import create_test_nc
from pyproj import CRS

from dolphin import io, stitching
from dolphin._types import Bbox


@pytest.fixture()
def shifted_slc_files(tmp_path):
    """Make series of files offset in lat/lon."""
    shape = (5, 10, 10)

    start_date = 20220101
    name_template = tmp_path / "shifted_{date}.nc"
    file_list = []
    for i in range(shape[0]):
        fname = str(name_template).format(date=str(start_date + i))
        create_test_nc(fname, epsg=4326, subdir="/", shape=shape[1:], xoff=i, yoff=i)
        file_list.append(Path(fname))

    return file_list


@pytest.fixture()
def shifted_slc_bounds():
    return Bbox(-5.5, -4.5, 8.5, 9.5)


def test_get_combined_bounds_gt(shifted_slc_files, shifted_slc_bounds):
    # Use the created WGS84 SLC
    bnds = io.get_raster_bounds(shifted_slc_files[0])
    expected_bnds = (-5.5, -4.5, 4.5, 5.5)
    assert bnds == expected_bnds

    bnds = io.get_raster_bounds(shifted_slc_files[1])
    expected_bnds = (-4.5, -3.5, 5.5, 6.5)
    assert bnds == expected_bnds

    bnds = io.get_raster_bounds(shifted_slc_files[-1])
    expected_bnds = (-1.5, -0.5, 8.5, 9.5)
    assert bnds == expected_bnds

    # should be same as test #1 above
    bnds, nd = stitching.get_combined_bounds_nodata(
        shifted_slc_files[0],
    )
    expected_bnds = (-5.5, -4.5, 4.5, 5.5)
    expected_nd = None
    assert bnds == expected_bnds
    assert nd == expected_nd

    # check same file twice
    bnds, nd = stitching.get_combined_bounds_nodata(
        shifted_slc_files[0], shifted_slc_files[0]
    )
    assert bnds == expected_bnds

    # Now combined one: should have the mins as the first two values,
    # and the last two values should be the idx=-1 file
    bnds, nd = stitching.get_combined_bounds_nodata(*shifted_slc_files)
    assert bnds == shifted_slc_bounds


def test_get_combined_bounds_gt_different_proj(
    slc_file_list_nc, slc_file_list_nc_wgs84
):
    bnds, _gt = stitching.get_combined_bounds_nodata(*slc_file_list_nc)
    assert bnds == (-5.5, -2.0, 4.5, 3.0)

    with pytest.raises(ValueError):
        stitching.get_combined_bounds_nodata(
            slc_file_list_nc_wgs84[0], slc_file_list_nc[0]
        )


def test_get_mode_projection(slc_file_list_nc, slc_file_list_nc_wgs84):
    p = stitching._get_mode_projection(slc_file_list_nc_wgs84[0:1])

    epsg4326 = CRS.from_epsg(4326)
    assert CRS.from_user_input(p) == epsg4326

    p = stitching._get_mode_projection(
        slc_file_list_nc[0:1],
    )
    epsg32615 = CRS.from_epsg(32615)
    assert CRS.from_user_input(p) == epsg32615

    p = stitching._get_mode_projection(
        slc_file_list_nc[0:2] + slc_file_list_nc_wgs84[0:1],
    )
    assert CRS.from_user_input(p) == epsg32615

    p = stitching._get_mode_projection(
        slc_file_list_nc[0:1] + slc_file_list_nc_wgs84[0:2],
    )
    assert CRS.from_user_input(p) == epsg4326


def test_merge_images(tmp_path, shifted_slc_files, shifted_slc_bounds):
    outfile = tmp_path / "stitched.tif"
    stitching.merge_images(shifted_slc_files, outfile, target_aligned_pixels=False)

    b = io.get_raster_bounds(outfile)
    assert b == shifted_slc_bounds

    # The target aligned pixels option makes the bounds a multiple of dx/dy
    # which is 1.0/1.0 here
    outfile = tmp_path / "stitched_tap.tif"
    # Now the top/bottom must divide by 3, and left/right divide by 2
    stitching.merge_images(shifted_slc_files, outfile, target_aligned_pixels=True)

    b = io.get_raster_bounds(outfile)
    expected_bounds_tap = Bbox(-6.0, -5.0, 9.0, 10.0)
    assert b == expected_bounds_tap


def test_merge_images_strided(tmp_path, shifted_slc_files, shifted_slc_bounds):
    strides = {"x": 2, "y": 3}
    outfile = tmp_path / "stitched.tif"
    stitching.merge_images(
        shifted_slc_files,
        outfile,
        target_aligned_pixels=False,
        out_bounds=shifted_slc_bounds,
        strides=strides,
    )

    b = io.get_raster_bounds(outfile)
    assert b == shifted_slc_bounds

    # The target aligned pixels option makes the bounds a multiple of dx/dy
    # which is 1.0/1.0 here
    outfile = tmp_path / "stitched_tap.tif"
    expected_bounds_tap = Bbox(-6.0, -6.0, 10.0, 12.0)
    stitching.merge_images(
        shifted_slc_files, outfile, target_aligned_pixels=True, strides=strides
    )

    b = io.get_raster_bounds(outfile)
    assert b == expected_bounds_tap


@pytest.mark.parametrize("buffer", [0, 1.5])
@pytest.mark.parametrize("strides", [{"x": 1, "y": 1}, {"x": 3, "y": 2}])
def test_merge_images_specify_bounds(
    tmp_path, strides, buffer, shifted_slc_files, shifted_slc_bounds
):
    from shapely.geometry import box

    outfile = tmp_path / "stitched.tif"

    buffered_box = box(*shifted_slc_bounds).buffer(buffer)
    buffered_bounds = buffered_box.bounds
    stitching.merge_images(
        shifted_slc_files,
        outfile,
        target_aligned_pixels=False,
        out_bounds=buffered_bounds,
        strides=strides,
    )

    b = io.get_raster_bounds(outfile)
    assert b == buffered_bounds


def test_merge_images_one_image_out_bounds_specified(
    tmp_path, shifted_slc_files, shifted_slc_bounds
):
    from shapely.geometry import box

    outfile = tmp_path / "stitched.tif"

    buffered_box = box(*shifted_slc_bounds).buffer(1.5)
    buffered_bounds = buffered_box.bounds

    # only grab the first image
    # without specifying bounds, this should not work
    stitching.merge_images(shifted_slc_files[:1], outfile)

    b = io.get_raster_bounds(outfile)
    assert b != buffered_bounds

    outfile2 = tmp_path / "stitched_with_bounds.tif"
    # after specifying bounds, this should work
    stitching.merge_images(
        shifted_slc_files[:1],
        outfile2,
        target_aligned_pixels=False,
        out_bounds=buffered_bounds,
    )

    b = io.get_raster_bounds(outfile2)
    assert b == buffered_bounds


def test_merge_images_dest_epsg(tmp_path, shifted_slc_files):
    """Test that dest_epsg parameter forces output to specified projection."""
    # Test with EPSG:4326 (WGS84) - the input files are already in 4326
    outfile_4326 = tmp_path / "stitched_4326.tif"
    stitching.merge_images(shifted_slc_files, outfile_4326, dest_epsg=4326)

    crs_4326 = io.get_raster_crs(outfile_4326)
    assert crs_4326.to_epsg() == 4326


def test_merge_images_dest_epsg_none_default_behavior(tmp_path, shifted_slc_files):
    """Test that dest_epsg=None uses default behavior (most common projection)."""
    # Test without dest_epsg (default behavior)
    outfile_default = tmp_path / "stitched_default.tif"
    stitching.merge_images(shifted_slc_files, outfile_default)

    # Test with dest_epsg=None (explicit None)
    outfile_none = tmp_path / "stitched_none.tif"
    stitching.merge_images(shifted_slc_files, outfile_none, dest_epsg=None)

    # Both should have the same projection (most common from inputs)
    crs_default = io.get_raster_crs(outfile_default)
    crs_none = io.get_raster_crs(outfile_none)
    assert crs_default.to_epsg() == crs_none.to_epsg()


def test_merge_by_date_dest_epsg(tmp_path, shifted_slc_files):
    """Test that dest_epsg parameter works with merge_by_date function."""
    result_dict = stitching.merge_by_date(
        shifted_slc_files, output_dir=tmp_path, dest_epsg=4326
    )

    # Check that all output files have the correct projection
    for outfile_path in result_dict.values():
        crs = io.get_raster_crs(outfile_path)
        assert crs.to_epsg() == 4326


@pytest.mark.parametrize("aligned", [True, False])
def test_merge_complex_tiles(tmp_path, aligned, monkeypatch):
    """Check nodata, imaginary-only pixels, last-wins and shifted output grids."""
    import numpy as np
    from osgeo import gdal

    files = []
    for i in range(2):
        path = tmp_path / f"in_{i}.tif"
        data = np.full((12, 10), i + 1, dtype="complex64")
        data[1, 1] = 0
        # The old bilinear path misclassifies purely imaginary samples.
        # Cover that case against an analytic reference separately.
        data[2, 2] = 1 + 2j if aligned else 2j
        x = 303000 + 5 + i * 4 * 30
        io.write_arr(
            arr=data,
            output_name=path,
            geotransform=(x, 30, 0, 6230000, 0, -30),
            projection="EPSG:32756",
            nodata=0,
        )
        files.append(path)
    new, old = tmp_path / "fast.tif", tmp_path / "reference.tif"
    with monkeypatch.context() as mp:
        mp.setattr(stitching, "_merge_files", lambda *a: pytest.fail("used subprocess"))
        stitching.merge_images(files, new, target_aligned_pixels=aligned)
    monkeypatch.setattr(stitching, "_merge_complex_tiles", lambda *_: None)
    stitching.merge_images(files, old, target_aligned_pixels=aligned)
    before, after = gdal.Open(str(old)), gdal.Open(str(new))
    assert after.GetGeoTransform() == before.GetGeoTransform()
    assert after.GetProjection() == before.GetProjection()
    assert after.GetRasterBand(1).GetNoDataValue() == 0
    np.testing.assert_array_equal(after.ReadAsArray(), before.ReadAsArray())
    if not aligned:
        assert after.ReadAsArray()[1, 5] == 1
        assert after.ReadAsArray()[2, 6] == 2j


def test_complex_mosaic_rejects_fractional_offsets(tmp_path):
    import numpy as np

    files = [tmp_path / "a.tif", tmp_path / "b.tif"]
    for i, path in enumerate(files):
        io.write_arr(
            arr=np.ones((3, 5), "c8"),
            output_name=path,
            geotransform=(i * 0.5, 1, 0, 10, 0, -1),
            projection="EPSG:4326",
            nodata=0,
        )
    assert stitching._merge_complex_tiles(files) is None


@pytest.mark.parametrize("disk", [False, True])
def test_complex_resample_preserves_imaginary_sample(tmp_path, monkeypatch, disk):
    """Keep quadrature on request and otherwise reproduce the original GDAL path."""
    import numpy as np
    from osgeo import gdal

    paths = []
    data = np.full((10, 10), -0.6 + 0.8j, dtype="c8")
    data[:2] = 0
    data[4, 4] = 1j
    for i in range(2):
        path = tmp_path / f"source{i}.tif"
        io.write_arr(
            arr=data,
            output_name=path,
            geotransform=(5 + i * 150, 15, 0, 6230005, 0, -15),
            projection="EPSG:32756",
            nodata=0,
        )
        paths.append(path)

    if disk:
        monkeypatch.setattr(stitching, "_merge_complex_tiles", lambda *_: None)
    out = tmp_path / "aligned.tif"
    stitching.merge_images(paths, out, keep_pure_imaginary=True)
    ds = gdal.Open(str(out))
    assert ds.GetRasterBand(1).GetNoDataValue() == 0
    assert ds.GetRasterBand(1).GetMaskFlags() == gdal.GMF_NODATA
    values = ds.ReadAsArray()
    # Both axes are shifted by one third of a pixel. The central sample
    # contributes four ninths of the bilinear result.
    expected = (4 * 1j + 5 * (-0.6 + 0.8j)) / 9
    np.testing.assert_allclose(values[4, 4], expected, atol=1e-6)
    np.testing.assert_equal(values[1, 4], 0)
    np.testing.assert_allclose(values[2, 4], -0.6 + 0.8j, atol=1e-6)

    default = tmp_path / "default.tif"
    stitching.merge_images(paths, default)
    monkeypatch.setattr(stitching, "_merge_complex_tiles", lambda *_: None)
    reference = tmp_path / "reference.tif"
    stitching.merge_images(paths, reference)
    np.testing.assert_array_equal(io.load_gdal(default), io.load_gdal(reference))


def test_copy_float16_does_not_request_nbits(tmp_path):
    """Keep half-precision coherence without reapplying the Float32 NBITS option."""
    import numpy as np
    from osgeo import gdal

    if not hasattr(gdal, "GDT_Float16"):
        pytest.skip("Requires a GDAL with native Float16 support")
    source = tmp_path / "half.tif"
    copy = tmp_path / "copy.tif"
    values = np.array([[0.5, 1.0, -1.0], [0.25, np.nan, 0.0]], dtype="f4")
    ds = gdal.GetDriverByName("GTiff").Create(str(source), 3, 2, 1, gdal.GDT_Float16)
    ds.GetRasterBand(1).WriteArray(values)
    ds.GetRasterBand(1).SetNoDataValue(-1)
    ds = None
    messages = []
    gdal.PushErrorHandler(lambda _level, _code, text: messages.append(text))
    try:
        stitching.merge_images(
            [source], copy, out_nodata=0, options=["NBITS=16", "COMPRESS=DEFLATE"]
        )
    finally:
        gdal.PopErrorHandler()
    assert not any("NBITS" in msg for msg in messages)
    out = gdal.Open(str(copy))
    assert out.GetRasterBand(1).DataType == gdal.GDT_Float16
    assert out.GetRasterBand(1).GetNoDataValue() == 0
    np.testing.assert_array_equal(out.ReadAsArray(), [[0.5, 1, 0], [0.25, 0, 0]])
